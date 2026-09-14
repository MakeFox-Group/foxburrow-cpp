#include "foxburrow/ltx_text.hpp"

#include "foxburrow/cuda_arena.hpp"   // LifetimeScope -- weights are not Transient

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

void LtxTextEncoderImpl::load(const WeightSource& gemma_f, const WeightSource& proj_f,
                              torch::Device device, c10::ScalarType dtype) {
    torch::NoGradGuard ng;
    // WEIGHTS, not Transient (section 0.1). The nested gemma->load() carries its
    // own scope, but the aggregate-embedding projections loaded further down do
    // not -- they allocate here, directly, and without this they inherit the
    // stage's Transient bracket. Declaring it at the top covers both.
    fb::LifetimeScope _fb_weights(fb::Lifetime::Weights);

    auto cfg = Gemma3EncoderImpl::config_from(gemma_f);
    gemma = register_module("gemma", Gemma3Encoder(cfg));
    gemma->load(gemma_f, device, dtype);

    auto sp = gemma_f.get("spiece_model");
    if (!sp) throw std::runtime_error("ltx-text: no spiece_model in the text encoder file");
    // The tokenizer proto is a U8 blob in the file; it rides in the master
    // like any other tensor (capture_file_to_host takes the whole file), so
    // this works from either source. Contiguous CPU bytes either way.
    auto sp_t = gemma_f.materialize("spiece_model").contiguous();
    tok_ = Gemma3Tokenizer::from_spiece_proto(
        reinterpret_cast<const uint8_t*>(sp_t.data_ptr()), static_cast<std::size_t>(sp_t.nbytes()));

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
    video_aggregate_embed->weight.set_data(proj_f.materialize_ready(base + ".weight", dtype));
    video_aggregate_embed->bias.set_data(proj_f.materialize_ready(base + ".bias", dtype));

    const std::string abase = "text_embedding_projection.audio_aggregate_embed";
    if (auto ae = proj_f.get(abase + ".weight"); ae && ae->shape.size() == 2) {
        audio_aggregate_embed = nn::Linear(ae->shape[1], ae->shape[0], true);
        audio_aggregate_embed->weight.set_data(
            proj_f.materialize_ready(abase + ".weight", dtype));
        audio_aggregate_embed->bias.set_data(
            proj_f.materialize_ready(abase + ".bias", dtype));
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

// Takes the hidden stack EXPLICITLY rather than reading it back off the module.
//
// It used to consume a `last_hidden_` member that encode() left behind, with the
// "call me right after encode() with the same prompt" precondition enforced by
// nothing at all — the prompt and device parameters were ignored, and the only
// check was `last_hidden_.defined()`. That module is a per-CARD shared
// ComponentStore copy, so with parallel_stages > 1 two lanes running
// stage_text_encode concurrently would interleave: lane A's encode() stores its
// stack, lane B's encode() overwrites it, and lane A's encode_audio() then
// builds an audio context from B'S PROMPT. Silently — same shapes, no error, a
// video whose audio branch was conditioned on someone else's text.
//
// Passing it as an argument makes the handoff a data dependency the compiler
// enforces, which no amount of commenting could.
torch::Tensor LtxTextEncoderImpl::encode_audio(const torch::Tensor& hidden,
                                               c10::ScalarType dtype) {
    torch::NoGradGuard ng;
    TORCH_CHECK(audio_aggregate_embed, "ltx-text: no audio_aggregate_embed loaded");
    TORCH_CHECK(hidden.defined(), "ltx-text: encode_audio needs encode()'s hidden stack");
    auto x = hidden.movedim(1, -1).to(torch::kFloat32);
    auto r = torch::rsqrt(x.pow(2).mean(2, true) + 1e-6);
    x = (x * r).flatten(2);
    const double sc = std::sqrt(2048.0 / static_cast<double>(hidden.size(3)));
    return linear_streamed(audio_aggregate_embed, (x * sc).to(dtype));
}

std::pair<torch::Tensor, torch::Tensor>
LtxTextEncoderImpl::encode(const std::string& prompt, torch::Device device,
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

    // Return the hidden stack ALONGSIDE the projected context. It used to be
    // stashed in a member for encode_audio() to pick up; see there for why that
    // was unsafe on a shared per-card module. `.second` is empty when the caller
    // does not need it — the audio branch is the only consumer.
    return {project(hidden), hidden};
}




}  // namespace foxburrow
