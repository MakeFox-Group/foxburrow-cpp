#include <ATen/cuda/CUDAContext.h>   // getCurrentCUDAStream — lane sync, not device sync
#include "foxburrow/qwen25_vl_caption.hpp"
#include "foxburrow/content_digest.hpp"

#include "foxburrow/image_io.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <unordered_set>

namespace foxburrow {

namespace {
namespace fs = std::filesystem;

// Qwen2VLImageProcessor.smart_resize: round each edge to a multiple of `factor`,
// then scale so the pixel count lands within [min_pixels, max_pixels].
void smart_resize(int64_t h, int64_t w, int factor, int min_px, int max_px,
                  int64_t& out_h, int64_t& out_w) {
    auto round_by = [factor](double v) {
        return std::max<int64_t>(factor,
                                 (int64_t)std::llround(v / factor) * factor);
    };
    int64_t hb = round_by((double)h), wb = round_by((double)w);
    if (hb * wb > max_px) {
        double beta = std::sqrt((double)h * (double)w / (double)max_px);
        hb = std::max<int64_t>(factor, (int64_t)std::floor(h / beta / factor) * factor);
        wb = std::max<int64_t>(factor, (int64_t)std::floor(w / beta / factor) * factor);
    } else if (hb * wb < min_px) {
        double beta = std::sqrt((double)min_px / ((double)h * (double)w));
        hb = (int64_t)std::ceil(h * beta / factor) * factor;
        wb = (int64_t)std::ceil(w * beta / factor) * factor;
    }
    out_h = hb;
    out_w = wb;
}

// Nucleus sample from CPU float logits [vocab]. rep_penalty applied over ctx ids.
// temperature <= 1e-5 → greedy argmax. Uses the provided CPU generator.
int64_t sample_token(torch::Tensor logits, double temperature, double top_p,
                     double rep_penalty, const std::vector<int64_t>& ctx,
                     at::Generator& gen) {
    logits = logits.to(at::kFloat).contiguous();
    if (rep_penalty != 1.0 && !ctx.empty()) {
        auto acc = logits.accessor<float, 1>();
        const int64_t V = logits.size(0);
        // Penalize each token value ONCE, not once per occurrence. HF's
        // RepetitionPenaltyLogitsProcessor gathers/scatters so a token repeated K
        // times is still divided by `penalty` a single time. Applying it per
        // occurrence divides by penalty^K, which over a long context crushes
        // high-frequency tokens (spaces, common words) into impossibility —
        // dropping spaces ("furwith") and spiraling into degenerate repetition.
        std::unordered_set<int64_t> seen;
        seen.reserve(ctx.size());
        for (int64_t id : ctx) {
            if (id < 0 || id >= V) continue;
            if (!seen.insert(id).second) continue;
            float& l = acc[id];
            l = (l > 0.f) ? (float)(l / rep_penalty) : (float)(l * rep_penalty);
        }
    }
    if (temperature <= 1e-5) return logits.argmax(-1).item<int64_t>();

    logits = logits / temperature;
    auto probs = torch::softmax(logits, -1);
    // nucleus: sort desc, keep the smallest prefix whose cumsum >= top_p.
    auto sorted = torch::sort(probs, /*dim=*/-1, /*descending=*/true);
    auto sp = std::get<0>(sorted);
    auto si = std::get<1>(sorted);
    auto csum = torch::cumsum(sp, -1);
    // keep tokens up to and including the one crossing top_p (mask the rest).
    auto keep = csum - sp <= top_p;            // shift: always keeps the first.
    sp = torch::where(keep, sp, torch::zeros_like(sp));
    sp = sp / sp.sum();
    auto choice = torch::multinomial(sp, 1, false, gen);   // index into sorted
    return si.index({choice.item<int64_t>()}).item<int64_t>();
}

}  // namespace

Qwen25VLCaptioner::Qwen25VLCaptioner(Qwen25Model llm, Qwen25VLVision vision,
                                     Qwen3Tokenizer tok, torch::Device dev)
    : llm_(std::move(llm)), vision_(std::move(vision)), tok_(std::move(tok)),
      device_(dev) {}

Qwen25VLCaptioner::ShardSet
Qwen25VLCaptioner::open_shards(const fs::path& model_dir, const DirectoryContentIdentity* source) {
    ShardSet out;
    out.dir = model_dir;
    out.tok = Qwen3Tokenizer::load(model_dir / "tokenizer.json",
        source ? std::optional<FileVersion>{source->member_version(model_dir / "tokenizer.json")}
               : std::nullopt);

    std::vector<fs::path> shard_paths;
    for (auto& entry : fs::directory_iterator(model_dir)) {
        const auto& p = entry.path();
        const auto name = p.filename().string();
        if (name.rfind("model-", 0) == 0 &&
            name.find(".safetensors") != std::string::npos)
            shard_paths.push_back(p);
    }
    std::sort(shard_paths.begin(), shard_paths.end());
    if (shard_paths.empty())
        throw std::runtime_error("Qwen25VL: no model-*.safetensors in " + model_dir.string());
    for (const auto& p : shard_paths) {
        out.shards.push_back(SafetensorsFile::open(p,
            source ? std::optional<FileVersion>{source->member_version(p)} : std::nullopt));
        spdlog::info("Qwen25VL: opened shard {} ({} tensors, {} MiB)",
                     p.filename().string(), out.shards.back()->tensor_count(),
                     out.shards.back()->file_size() / (1024 * 1024));
    }
    return out;
}

std::unique_ptr<Qwen25VLCaptioner>
Qwen25VLCaptioner::build_from_shards(ShardSet&& ss, torch::Device device) {
    Qwen25Config cfg;
    Qwen25VLVisionConfig vcfg;

    Qwen25Model    llm(cfg);
    Qwen25VLVision vision(vcfg);

    c10::cuda::OptionalCUDAGuard g(device.is_cuda()
        ? c10::optional<c10::Device>(device) : c10::nullopt);
    llm->load_from(ss.shards, device, at::kBFloat16);
    vision->load_from(ss.shards, device, at::kBFloat16);
    if (device.is_cuda()) at::cuda::getCurrentCUDAStream(device.index()).synchronize();

    return std::unique_ptr<Qwen25VLCaptioner>(
        new Qwen25VLCaptioner(std::move(llm), std::move(vision),
                              std::move(ss.tok), device));
}

std::unique_ptr<Qwen25VLCaptioner>
Qwen25VLCaptioner::load(const fs::path& model_dir, torch::Device device) {
    return build_from_shards(open_shards(model_dir), device);
}

torch::Tensor
Qwen25VLCaptioner::preprocess_image_(const std::vector<std::uint8_t>& bytes,
                                     int64_t& grid_h, int64_t& grid_w) const {
    auto hwc = decode_image_bytes(bytes, /*prefer_rgba=*/false);   // [H,W,C] u8 CPU
    // 1/2/3/4 channels -> RGB. This handled ONLY C==4, so a greyscale (C==1) or
    // grey+alpha (C==2) upload reached the patch embedder as a non-3-channel
    // buffer that it reads H*W*3 bytes from.
    hwc = foxburrow::to_rgb_hwc(hwc);
    const int64_t H = hwc.size(0), W = hwc.size(1);

    const int factor = patch_size_ * merge_size_;   // 28
    int64_t rh, rw;
    smart_resize(H, W, factor, min_pixels_, max_pixels_, rh, rw);

    auto resized = lanczos_resize_u8(hwc, (int)rh, (int)rw);       // [rh,rw,3] u8
    auto f = resized.to(at::kFloat).div_(255.0);                  // [rh,rw,3]
    auto mean = torch::tensor({image_mean_[0], image_mean_[1], image_mean_[2]},
                              torch::kFloat).view({1, 1, 3});
    auto std = torch::tensor({image_std_[0], image_std_[1], image_std_[2]},
                             torch::kFloat).view({1, 1, 3});
    f = (f - mean) / std;                                         // normalize
    auto chw = f.permute({2, 0, 1}).contiguous();                // [3,rh,rw]

    grid_h = rh / patch_size_;
    grid_w = rw / patch_size_;
    const int m = merge_size_, p = patch_size_, tp = temporal_patch_;
    // temporal tile → [1, tp, 3, rh, rw]
    auto t2 = chw.unsqueeze(0).repeat({tp, 1, 1, 1}).unsqueeze(0);
    // → [1, tp, 3, gh/m, m, p, gw/m, m, p]
    auto pv = t2.view({1, tp, 3, grid_h / m, m, p, grid_w / m, m, p});
    pv = pv.permute({0, 3, 6, 4, 7, 2, 1, 5, 8}).contiguous();
    // rows in merge-block order; cols = [channel, temporal, patch_h, patch_w]
    auto flat = pv.reshape({grid_h * grid_w, 3 * tp * p * p});    // [N,1176]
    return flat.to(device_, dt_);
}

std::string Qwen25VLCaptioner::caption(const std::vector<std::uint8_t>& image_bytes,
                                       const std::string& system_prompt,
                                       const std::string& user_prompt,
                                       const JoyCaptionOptions& opts) const {
    torch::NoGradGuard ng;
    c10::cuda::OptionalCUDAGuard g(device_.is_cuda()
                                       ? c10::optional<c10::Device>(device_)
                                       : c10::nullopt);

    // 1. Vision: preprocess → tower → merged embeddings [num_merged, hidden].
    int64_t grid_h = 0, grid_w = 0;
    auto pixel_values = preprocess_image_(image_bytes, grid_h, grid_w);
    auto image_embeds = vision_->forward(pixel_values, /*t=*/1, grid_h, grid_w);
    const int64_t llm_h = grid_h / merge_size_, llm_w = grid_w / merge_size_;
    const int64_t num_img = llm_h * llm_w;                 // == image_embeds.size(0)

    // 2. Build the chat-templated prompt with a SINGLE image_pad placeholder,
    //    then expand it to num_img copies in the id stream.
    const std::string img_pad = "<|image_pad|>";
    std::string prompt;
    prompt += "<|im_start|>system\n" + system_prompt + "<|im_end|>\n";
    prompt += "<|im_start|>user\n<|vision_start|>" + img_pad +
              "<|vision_end|>" + user_prompt + "<|im_end|>\n";
    prompt += "<|im_start|>assistant\n";

    auto enc = tok_.encode(prompt);                       // ids with ONE image_pad
    std::vector<int64_t> ids;
    ids.reserve(enc.size() + num_img);
    int64_t img_start = -1;
    for (int64_t id : enc) {
        if (id == cfg_.image_token_id) {
            img_start = (int64_t)ids.size();
            for (int64_t k = 0; k < num_img; ++k) ids.push_back(cfg_.image_token_id);
        } else {
            ids.push_back(id);
        }
    }
    if (img_start < 0)
        throw std::runtime_error("Qwen25VL: image_pad token not found in prompt");
    const int64_t T = (int64_t)ids.size();
    // CLAMPED, not just floored — the same clamp joycaption.cpp applies, under a
    // comment naming this exact failure: the KV cache AND the generation loop are
    // sized from this value while admission reserves a FLAT budget, so an
    // unclamped caller value OOMs the card. The wire value is only floored at all
    // three parse sites and carried verbatim through JobParams, so a request
    // asking for 500000 tokens reached alloc_kv_cache on this path.
    // 4096 covers any real caption.
    const int max_new = static_cast<int>(std::clamp<int64_t>(opts.max_new_tokens, 1, 4096));
    const int64_t Tfull = T + max_new;

    // 3. get_rope_index → [3, Tfull] positions (text=sequential; image=t/h/w grid).
    auto pos = torch::zeros({3, Tfull}, torch::TensorOptions().dtype(at::kLong));
    auto pa = pos.accessor<int64_t, 2>();
    // text before image: 0..img_start-1
    for (int64_t i = 0; i < img_start; ++i) pa[0][i] = pa[1][i] = pa[2][i] = i;
    // image tokens: t = img_start; h,w = img_start + merged-grid index
    const int64_t base = img_start;
    for (int64_t r = 0; r < llm_h; ++r)
        for (int64_t c = 0; c < llm_w; ++c) {
            int64_t i = img_start + r * llm_w + c;
            pa[0][i] = base;             // t (single frame)
            pa[1][i] = base + r;         // h
            pa[2][i] = base + c;         // w
        }
    // text after image + the decode slots: sequential from max(image pos)+1
    int64_t next = base + std::max(llm_h, llm_w);   // = base + (max-1) + 1
    for (int64_t i = img_start + num_img; i < Tfull; ++i) {
        pa[0][i] = pa[1][i] = pa[2][i] = next++;
    }
    pos = pos.to(device_);
    auto [cos, sin] = llm_->build_mrope_tables(pos, device_, dt_);

    // 4. Embed + splice vision features at the image_pad positions.
    auto id_tensor = torch::from_blob(ids.data(), {1, T}, at::kLong).clone().to(device_);
    auto emb = llm_->embed(id_tensor);                    // [1,T,hidden]
    emb.slice(1, img_start, img_start + num_img)
        .copy_(image_embeds.unsqueeze(0).to(emb.dtype()));

    // 5. Prefill.
    auto caches = llm_->alloc_kv_cache(1, Tfull, device_, dt_);
    auto logits = llm_->forward(emb, cos, sin, /*pos_offset=*/0, caches, {});
    auto last = logits.index({0, T - 1}).to(at::kCPU, at::kFloat);

    // 6. Decode loop.
    std::vector<int64_t> eos = opts.eos_ids.empty()
                                   ? std::vector<int64_t>{151645, 151643}
                                   : opts.eos_ids;
    auto is_eos = [&](int64_t t) {
        return std::find(eos.begin(), eos.end(), t) != eos.end();
    };
    at::Generator gen = at::detail::createCPUGenerator(
        opts.seed < 0 ? 0xC0FFEEu : (uint64_t)opts.seed);

    std::vector<int64_t> ctx = ids;      // running context for rep-penalty
    std::vector<int64_t> generated;
    generated.reserve(max_new);
    for (int step = 0; step < max_new; ++step) {
        int64_t tok = sample_token(last, opts.temperature, opts.top_p,
                                   repetition_penalty_, ctx, gen);
        if (is_eos(tok)) break;
        generated.push_back(tok);
        ctx.push_back(tok);
        int64_t one = tok;
        auto tt = torch::from_blob(&one, {1, 1}, at::kLong).clone().to(device_);
        auto te = llm_->embed(tt);
        int64_t off = T + step;          // cache->seen at this point
        auto lg = llm_->forward(te, cos, sin, off, caches, {});
        last = lg.index({0, 0}).to(at::kCPU, at::kFloat);
    }

    // The model emits a leading newline after "<|im_start|>assistant\n"; trim
    // surrounding whitespace so the caller gets a clean caption.
    auto text = tok_.decode(generated, /*skip_special=*/true);
    const auto b = text.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    const auto e = text.find_last_not_of(" \t\r\n");
    return text.substr(b, e - b + 1);
}

}  // namespace foxburrow
