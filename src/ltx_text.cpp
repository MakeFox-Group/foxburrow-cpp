#include "foxburrow/ltx_text.hpp"

#include <spdlog/spdlog.h>

#include <c10/cuda/CUDAGuard.h>

#include <chrono>
#include <cmath>
#include <numeric>
#include <fstream>
#include <stdexcept>

namespace foxburrow {

namespace {
// The two aggregate-embed heads are 1.44 GiB (video) and 0.72 GiB (audio) and
// each is used exactly ONCE per generation. Holding them on the card alongside
// Gemma's 10.9 GiB does not fit on 16 GiB, so they stay host-resident and are
// streamed in for their single matmul. At ~5 GB/s that is ~0.3 s, against 2.2
// GiB of VRAM that the DiT needs far more than we do.
torch::Tensor linear_streamed(nn::Linear& l, const torch::Tensor& x) {
    auto w = l->weight, b = l->bias;
    if (w.device() == x.device())
        return torch::nn::functional::linear(x, w.to(x.scalar_type()), b.to(x.scalar_type()));

    // Uploading the head whole would need a 1.44 GiB contiguous block, which is
    // not there once Gemma is resident. Stream it in column slices instead and
    // accumulate: peak is one slice (~200 MiB) regardless of head size.
    const int64_t in_f = w.size(1);
    const int64_t chunk = 16384;
    auto out = b.to(x.device()).to(x.scalar_type()).expand({x.size(0), x.size(1), b.size(0)})
                   .clone();
    for (int64_t o = 0; o < in_f; o += chunk) {
        const int64_t n = std::min(chunk, in_f - o);
        auto ws = w.narrow(1, o, n).contiguous().to(x.device()).to(x.scalar_type());
        out += torch::matmul(x.narrow(2, o, n), ws.transpose(0, 1));
    }
    return out;
}
}  // namespace


LtxTextEncoderImpl::LtxTextEncoderImpl() = default;

void LtxTextEncoderImpl::load(SafetensorsFile& gemma_f, SafetensorsFile& proj_f,
                              torch::Device device, c10::ScalarType dtype) {
    torch::NoGradGuard ng;

    auto cfg = Gemma3EncoderImpl::config_from(gemma_f);
    gemma = register_module("gemma", Gemma3Encoder(cfg));
    gemma->load(gemma_f, device, dtype);

    auto sp = gemma_f.get("spiece_model");
    if (!sp) throw std::runtime_error("ltx-text: no spiece_model in the text encoder file");
    tok_ = Gemma3Tokenizer::from_spiece_proto(
        reinterpret_cast<const uint8_t*>(sp->data), sp->bytes);

    const std::string base = "text_embedding_projection.video_aggregate_embed";
    auto we = proj_f.get(base + ".weight");
    if (!we || we->shape.size() != 2)
        throw std::runtime_error("ltx-text: missing " + base + ".weight");
    const int64_t out_f = we->shape[0], in_f = we->shape[1];
    if (in_f != cfg.hidden * (cfg.layers + 1))
        throw std::runtime_error("ltx-text: projection expects " + std::to_string(in_f) +
                                 " inputs but the encoder produces " +
                                 std::to_string(cfg.hidden * (cfg.layers + 1)));

    video_aggregate_embed = register_module("video_aggregate_embed",
                                            nn::Linear(in_f, out_f, true));
    video_aggregate_embed->weight.set_data(proj_f.materialize(base + ".weight").to(dtype));
    video_aggregate_embed->bias.set_data(proj_f.materialize(base + ".bias").to(dtype));

    const std::string abase = "text_embedding_projection.audio_aggregate_embed";
    if (auto ae = proj_f.get(abase + ".weight"); ae && ae->shape.size() == 2) {
        audio_aggregate_embed = nn::Linear(ae->shape[1], ae->shape[0], true);
        audio_aggregate_embed->weight.set_data(
            proj_f.materialize(abase + ".weight").to(dtype));
        audio_aggregate_embed->bias.set_data(
            proj_f.materialize(abase + ".bias").to(dtype));
        spdlog::info("[ltx-text] audio projection {} -> {} loaded",
                     ae->shape[1], ae->shape[0]);
    }

    spdlog::info("[ltx-text] projection {} -> {} loaded ({} states x {})",
                 in_f, out_f, cfg.layers + 1, cfg.hidden);
}

torch::Tensor LtxTextEncoderImpl::project(const torch::Tensor& hidden,
                                          const torch::Tensor& mask) {
    TORCH_CHECK(hidden.dim() == 4, "ltx-text: expected [B,states,T,H]");
    const int64_t source_dim = hidden.size(3);
    const auto dt = hidden.scalar_type();

    // [B,states,T,H] -> [B,T,H,states]: the concatenation is HIDDEN-major and
    // state-minor, so feature index = h * states + state. Flattening the other
    // way round runs and produces garbage the DiT will happily denoise.
    auto x = hidden.movedim(1, -1).to(torch::kFloat32);

    // RMS-normalise each state's own 3840-vector independently (dim 2 is H).
    auto r = torch::rsqrt(x.pow(2).mean(2, /*keepdim=*/true) + 1e-6);
    x = (x * r).flatten(2);                       // [B, T, H*states]

    // Zero the PADDING positions. Left padding means the pad block is the
    // PREFIX, so without this the first ~1000 context tokens carry real
    // activations instead of zeros.
    if (mask.defined() && mask.numel() > 0) {
        auto m = mask.to(x.device()).to(torch::kBool).unsqueeze(-1);   // [B,T,1]
        x = torch::where(m, x, torch::zeros_like(x));
    }

    // sqrt(out_features / source_dim) — source_dim is ONE state's width.
    const double scale = std::sqrt(static_cast<double>(kContextDim) /
                                   static_cast<double>(source_dim));
    return linear_streamed(video_aggregate_embed, (x * scale).to(dt));
}

torch::Tensor LtxTextEncoderImpl::encode_audio(const std::string& prompt, torch::Device device,
                                               c10::ScalarType dtype) {
    torch::NoGradGuard ng;
    TORCH_CHECK(audio_aggregate_embed, "ltx-text: no audio_aggregate_embed loaded");
    TORCH_CHECK(last_hidden_.defined(), "ltx-text: encode() must run first");
    auto x = last_hidden_.movedim(1, -1).to(torch::kFloat32);
    auto r = torch::rsqrt(x.pow(2).mean(2, true) + 1e-6);
    x = (x * r).flatten(2);
    const double sc = std::sqrt(2048.0 / static_cast<double>(last_hidden_.size(3)));
    auto out = linear_streamed(audio_aggregate_embed, (x * sc).to(dtype));
    last_hidden_.reset();
    return out;
}

torch::Tensor LtxTextEncoderImpl::encode(const std::string& prompt, torch::Device device,
                                         c10::ScalarType dtype) {
    torch::NoGradGuard ng;
    if (!tok_) throw std::runtime_error("ltx-text: encode() before load()");

    auto e = tok_->encode(prompt, /*add_bos=*/true, /*min_length=*/kMinTokens);
    const int64_t T = static_cast<int64_t>(e.ids.size());
    auto ids  = torch::from_blob(e.ids.data(),  {1, T}, torch::kInt64).clone();
    auto mask = torch::from_blob(e.mask.data(), {1, T}, torch::kInt64).clone();

    auto hidden = gemma->encode_all_hidden(ids, mask, device, dtype);

    // TRIM the padding off before projecting (comfy/text_encoders/lt.py:167:
    //   out = out[:, :, -sum(attention_mask):]
    // ). Padding is on the LEFT, so the real tokens are the suffix.
    //
    // This is not cosmetic. Keeping all 1024 tokens hands the DiT ~1000 context
    // vectors derived from PAD positions; trimming lets the connector pad back
    // out to 1024 with its LEARNED REGISTERS instead, which is what the model
    // was trained to attend to.
    const int64_t n_real = static_cast<int64_t>(
        std::accumulate(e.mask.begin(), e.mask.end(), int64_t{0}));
    if (n_real > 0 && n_real < hidden.size(2))
        hidden = hidden.narrow(2, hidden.size(2) - n_real, n_real).contiguous();
    spdlog::info("[ltx-text] {} real tokens of {} (trimmed)", n_real, T);

    last_hidden_ = hidden;
    return project(hidden);
}


// Diff the 49-state aggregation against ComfyUI's DualLinearProjection. The
// scale is sqrt(out_features / source_dim) where source_dim is ONE state's
// width (3840), not the 188160 concatenated width — reading it the other way
// shrinks the conditioning ~7x and still produces a plausible-looking video.
int ltx_proj_check(const std::string& proj_ckpt, const std::string& dir, int device_index) {
    torch::NoGradGuard ng;
    const torch::Device dev(torch::kCUDA, device_index);
    c10::cuda::CUDAGuard guard(device_index);
    auto rd = [&](const std::string& n, std::vector<int64_t> sh) {
        std::ifstream f(dir + "/" + n + ".bin", std::ios::binary);
        int64_t c = 1; for (auto d : sh) c *= d;
        std::vector<float> buf(static_cast<size_t>(c));
        f.read(reinterpret_cast<char*>(buf.data()), c * 4);
        return torch::from_blob(buf.data(), sh, torch::kFloat32).clone().to(dev);
    };

    auto pf = SafetensorsFile::open(proj_ckpt);
    LtxTextEncoder te;
    const std::string base = "text_embedding_projection.video_aggregate_embed";
    auto we = pf->get(base + ".weight");
    te->video_aggregate_embed = nn::Linear(we->shape[1], we->shape[0], true);
    te->video_aggregate_embed->weight.set_data(
        pf->materialize(base + ".weight").to(torch::kFloat32).to(dev));
    te->video_aggregate_embed->bias.set_data(
        pf->materialize(base + ".bias").to(torch::kFloat32).to(dev));

    const int64_t T = 32;
    auto in   = rd("proj_in",  {1, 49, T, 3840});
    auto want = rd("proj_out", {1, T, 4096});
    auto got  = te->project(in);

    auto a = got.to(torch::kFloat32).flatten(), b = want.flatten();
    const double cosine = (a.dot(b) / (a.norm()*b.norm()+1e-12)).item<double>();
    const double rel    = ((a-b).norm()/(b.norm()+1e-12)).item<double>();
    spdlog::info("[ltx-proj] mine mean {:.6f} std {:.5f} | ref mean {:.6f} std {:.5f}",
                 a.mean().item<float>(), a.std().item<float>(),
                 b.mean().item<float>(), b.std().item<float>());
    spdlog::info("[ltx-proj] cosine {:.8f}  rel {:.6f}", cosine, rel);
    const bool pass = cosine > 0.9999 && rel < 0.01;
    spdlog::info("[ltx-proj] {}", pass ? "MATCH" : "MISMATCH");
    return pass ? 0 : 1;
}

int ltx_text_selftest(const std::string& gemma_ckpt, const std::string& proj_ckpt,
                      int device_index, const std::string& prompt) {
    torch::NoGradGuard ng;
    const torch::Device dev(torch::kCUDA, device_index);
    c10::cuda::CUDAGuard guard(device_index);

    auto gf = SafetensorsFile::open(gemma_ckpt);
    auto pf = SafetensorsFile::open(proj_ckpt);

    LtxTextEncoder te;
    te->load(*gf, *pf, dev, torch::kBFloat16);

    const std::string p = prompt.empty()
        ? "A red fox leaps over a mossy log; sunlight flickers through the trees."
        : prompt;

    auto t0 = std::chrono::steady_clock::now();
    auto ctx = te->encode(p, dev, torch::kBFloat16);
    torch::cuda::synchronize();
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    auto c32 = ctx.to(torch::kFloat32);
    spdlog::info("[ltx-text] context -> [{},{},{}] in {:.0f} ms — mean {:.4f} std {:.4f} absmax {:.3f}",
                 ctx.size(0), ctx.size(1), ctx.size(2), ms,
                 c32.mean().item<float>(), c32.std().item<float>(),
                 c32.abs().max().item<float>());

    const bool shape_ok = ctx.dim() == 3 && ctx.size(2) == LtxTextEncoderImpl::kContextDim &&
                          ctx.size(1) >= LtxTextEncoderImpl::kMinTokens;
    const bool finite = torch::isfinite(c32).all().item<bool>();
    const float sd = c32.std().item<float>();
    const bool sane = sd > 0.01f && sd < 100.0f;

    // A prompt change must actually move the conditioning — this catches an
    // aggregation that accidentally collapses to a constant.
    auto other = te->encode("An empty parking garage at night, static camera.", dev, torch::kBFloat16)
                     .to(torch::kFloat32);
    const float delta = (other - c32).norm().item<float>() / (c32.norm().item<float>() + 1e-6f);
    spdlog::info("[ltx-text] relative change for a different prompt: {:.4f}", delta);
    const bool responsive = delta > 0.05f;

    if (!shape_ok)    spdlog::error("[ltx-text] unexpected context shape");
    if (!finite)      spdlog::error("[ltx-text] non-finite context");
    if (!sane)        spdlog::error("[ltx-text] implausible context scale ({})", sd);
    if (!responsive)  spdlog::error("[ltx-text] context barely changes with the prompt");

    const bool pass = shape_ok && finite && sane && responsive;
    spdlog::info("[ltx-text] selftest {}", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace foxburrow
