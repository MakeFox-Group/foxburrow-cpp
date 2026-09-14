#include <ATen/cuda/CUDAContext.h>   // getCurrentCUDAStream — lane sync, not device sync
#include "foxburrow/qwen25_vl_caption.hpp"
#include "foxburrow/content_digest.hpp"
#include "foxburrow/module_bytes.hpp"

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

std::unique_ptr<Qwen25VLCaptioner>
Qwen25VLCaptioner::build_from_shards(const ShardSet& ss, torch::Device device) {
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
                              ss.tok, device));
}

std::array<std::int64_t, 2> Qwen25VLCaptioner::image_grid(std::int64_t height, std::int64_t width) {
    if (height <= 0 || width <= 0) throw std::invalid_argument("Qwen25VL: invalid image geometry");
    std::int64_t resized_h, resized_w;
    smart_resize(height, width, patch_size_ * merge_size_, min_pixels_, max_pixels_, resized_h, resized_w);
    return {resized_h / patch_size_, resized_w / patch_size_};
}

CaptionSequencePlan Qwen25VLCaptioner::sequence_plan(const Qwen3Tokenizer& tokenizer,
    std::int64_t image_tokens, const std::string& system_prompt,
    const std::string& user_prompt, int max_new_tokens) {
    if (image_tokens <= 0) throw std::invalid_argument("Qwen25VL: empty image token sequence");
    const Qwen25Config cfg;
    const auto encoded = tokenizer.encode("<|im_start|>system\n" + system_prompt +
        "<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>" +
        user_prompt + "<|im_end|>\n<|im_start|>assistant\n");
    CaptionSequencePlan plan;
    plan.qwen = true;
    plan.image_position = -1;
    for (const auto token : encoded) {
        if (token == cfg.image_token_id) {
            if (plan.image_position >= 0) throw std::runtime_error("Qwen25VL: multiple image placeholders");
            plan.image_position = static_cast<std::int64_t>(plan.prompt_ids.size());
            plan.prompt_ids.insert(plan.prompt_ids.end(), static_cast<std::size_t>(image_tokens), token);
        } else plan.prompt_ids.push_back(token);
    }
    if (plan.image_position < 0) throw std::runtime_error("Qwen25VL: image token missing");
    plan.image_tokens = image_tokens;
    plan.prefill_tokens = static_cast<std::int64_t>(plan.prompt_ids.size());
    plan.max_new_tokens = std::max(1, max_new_tokens);
    plan.kv_tokens = plan.prefill_tokens + plan.max_new_tokens;
    plan.hidden_size = cfg.hidden_size; plan.vocab_size = cfg.vocab_size;
    plan.layers = cfg.num_layers; plan.heads = cfg.num_heads;
    plan.kv_heads = cfg.num_kv_heads; plan.head_dim = cfg.head_dim;
    const std::size_t per_token = std::size_t{2} * cfg.num_layers * cfg.num_kv_heads * cfg.head_dim * 2;
    if (plan.kv_tokens < 0 || static_cast<std::uint64_t>(plan.kv_tokens) > SIZE_MAX / per_token)
        throw std::overflow_error("Qwen25VL: KV storage size overflow");
    plan.kv_bytes = static_cast<std::size_t>(plan.kv_tokens) * per_token;
    return plan;
}

std::size_t Qwen25VLCaptioner::resident_bytes() const {
    return resident_module_bytes(*llm_, device_) +
           resident_module_bytes(*vision_, device_);
}

torch::Tensor
Qwen25VLCaptioner::prepare_image(const torch::Tensor& image_hwc_u8) {
    TORCH_CHECK(image_hwc_u8.device().is_cpu(), "Qwen caption image preparation requires CPU storage");
    auto hwc = image_hwc_u8;
    // 1/2/3/4 channels -> RGB. This handled ONLY C==4, so a greyscale (C==1) or
    // grey+alpha (C==2) upload reached the patch embedder as a non-3-channel
    // buffer that it reads H*W*3 bytes from.
    hwc = foxburrow::to_rgb_hwc(hwc);
    const int64_t H = hwc.size(0), W = hwc.size(1);

    const auto grid = image_grid(H, W);
    const auto rh = grid[0] * patch_size_, rw = grid[1] * patch_size_;

    auto resized = lanczos_resize_u8(hwc, (int)rh, (int)rw);       // [rh,rw,3] u8
    auto f = resized.to(at::kFloat).div_(255.0);                  // [rh,rw,3]
    auto mean = torch::tensor({image_mean_[0], image_mean_[1], image_mean_[2]},
                              torch::kFloat).view({1, 1, 3});
    auto std = torch::tensor({image_std_[0], image_std_[1], image_std_[2]},
                             torch::kFloat).view({1, 1, 3});
    f = (f - mean) / std;                                         // normalize
    auto chw = f.permute({2, 0, 1}).contiguous();                // [3,rh,rw]

    const auto grid_h = rh / patch_size_;
    const auto grid_w = rw / patch_size_;
    const int m = merge_size_, p = patch_size_, tp = temporal_patch_;
    // temporal tile → [1, tp, 3, rh, rw]
    auto t2 = chw.unsqueeze(0).repeat({tp, 1, 1, 1}).unsqueeze(0);
    // → [1, tp, 3, gh/m, m, p, gw/m, m, p]
    auto pv = t2.view({1, tp, 3, grid_h / m, m, p, grid_w / m, m, p});
    pv = pv.permute({0, 3, 6, 4, 7, 2, 1, 5, 8}).contiguous();
    // rows in merge-block order; cols = [channel, temporal, patch_h, patch_w]
    auto flat = pv.reshape({grid_h * grid_w, 3 * tp * p * p});    // [N,1176]
    return flat.to(at::kBFloat16);
}

std::string Qwen25VLCaptioner::caption_prepared(const torch::Tensor& pixel_values,
                                       const CaptionSequencePlan& sequence,
                                       const JoyCaptionOptions& opts) const {
    torch::NoGradGuard ng;
    c10::cuda::OptionalCUDAGuard g(device_.is_cuda()
                                       ? c10::optional<c10::Device>(device_)
                                       : c10::nullopt);

    TORCH_CHECK(pixel_values.device() == device_ && pixel_values.scalar_type() == dt_,
                "Qwen caption requires prepared pixels on its selected device");
    TORCH_CHECK(sequence.qwen, "Qwen caption received another captioner's prepared sequence");
    const auto grid_h = sequence.vision_grid_h, grid_w = sequence.vision_grid_w;
    auto image_embeds = vision_->forward(pixel_values, /*t=*/1, grid_h, grid_w);
    const int64_t llm_h = grid_h / merge_size_, llm_w = grid_w / merge_size_;
    const int64_t num_img = llm_h * llm_w;                 // == image_embeds.size(0)

    TORCH_CHECK(num_img == sequence.image_tokens, "Qwen caption prepared image geometry changed");
    const auto& ids = sequence.prompt_ids;
    const auto img_start = sequence.image_position;
    const auto T = sequence.prefill_tokens;
    const auto Tfull = sequence.kv_tokens;
    const auto max_new = sequence.max_new_tokens;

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
    auto id_tensor = torch::from_blob(const_cast<std::int64_t*>(ids.data()), {1, T}, at::kLong).clone().to(device_);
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
