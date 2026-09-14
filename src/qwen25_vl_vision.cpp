#include "foxburrow/attention_plan.hpp"
#include "foxburrow/qwen25_vl_vision.hpp"

#include "foxburrow/cuda_arena.hpp"   // LifetimeScope -- weights are not Transient

#include <spdlog/spdlog.h>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace foxburrow {

namespace {

// rotate_half RoPE for the vision tower. q: [N, heads, D]; cos/sin: [N, D].
torch::Tensor apply_rope_vision(const torch::Tensor& x,
                                const torch::Tensor& cos, const torch::Tensor& sin) {
    auto cos_b = cos.unsqueeze(1);   // [N,1,D] -> broadcast over heads
    auto sin_b = sin.unsqueeze(1);
    const auto D = x.size(-1);
    auto x_a = x.slice(-1, 0, D / 2);
    auto x_b = x.slice(-1, D / 2, D);
    auto rot = torch::cat({-x_b, x_a}, -1);
    return x * cos_b + rot * sin_b;
}

torch::Tensor find_and_load(const std::vector<std::shared_ptr<SafetensorsFile>>& shards,
                            const std::string& key, torch::Device device,
                            c10::ScalarType dt, bool required = true) {
    for (auto& s : shards)
        if (s->get(key)) return s->materialize(key).to(device, dt).contiguous();
    if (required) throw std::runtime_error("qwen25-vit: key not found: " + key);
    return {};
}

}  // namespace

Qwen25VLVisionImpl::Qwen25VLVisionImpl(const Qwen25VLVisionConfig& cfg) : cfg_(cfg) {
    blocks_.resize(cfg_.depth);
}

void Qwen25VLVisionImpl::load_from(const std::vector<std::shared_ptr<SafetensorsFile>>& shards,
                                   torch::Device device, c10::ScalarType dt) {
    torch::NoGradGuard ng;
    // WEIGHTS, not Transient (section 0.1) -- the vision tower loads through the
    // same per-tensor find_and_load path as the text model beside it.
    fb::LifetimeScope _fb_weights(fb::Lifetime::Weights);
    device_ = device;
    dt_ = dt;
    if (!named_buffers(false).is_empty())
        throw std::logic_error("qwen25-vit: construct a new module for a new device copy");
    std::size_t source_index = 0;
    auto L = [&](const std::string& key, bool required = true) {
        auto value = find_and_load(shards, key, device, dt, required);
        if (value.defined()) value = register_buffer("source_" + std::to_string(source_index++), value);
        return value;
    };

    // patch_embed: Conv3d [1280,3,2,14,14] → flatten to [1280, 1176] matmul weight.
    auto pw = L("visual.patch_embed.proj.weight");   // [1280,3,2,14,14]
    patch_w_ = pw.reshape({cfg_.hidden_size, -1}).contiguous();   // [1280,1176]

    for (int i = 0; i < cfg_.depth; ++i) {
        const std::string p = "visual.blocks." + std::to_string(i) + ".";
        auto& b = blocks_[i];
        b.norm1_w = L(p + "norm1.weight");
        b.norm2_w = L(p + "norm2.weight");
        b.qkv_w   = L(p + "attn.qkv.weight");
        b.qkv_b   = L(p + "attn.qkv.bias");
        b.proj_w  = L(p + "attn.proj.weight");
        b.proj_b  = L(p + "attn.proj.bias");
        b.gate_w  = L(p + "mlp.gate_proj.weight");
        b.gate_b  = L(p + "mlp.gate_proj.bias");
        b.up_w    = L(p + "mlp.up_proj.weight");
        b.up_b    = L(p + "mlp.up_proj.bias");
        b.down_w  = L(p + "mlp.down_proj.weight");
        b.down_b  = L(p + "mlp.down_proj.bias");
    }

    merger_ln_w_ = L("visual.merger.ln_q.weight");
    m0_w_ = L("visual.merger.mlp.0.weight");
    m0_b_ = L("visual.merger.mlp.0.bias");
    m2_w_ = L("visual.merger.mlp.2.weight");
    m2_b_ = L("visual.merger.mlp.2.bias");

    spdlog::info("qwen25-vit loaded: {} blocks, hidden={}, out={}, dev={}",
                 cfg_.depth, cfg_.hidden_size, cfg_.out_hidden, device.str());
}

torch::Tensor Qwen25VLVisionImpl::rms_(const torch::Tensor& x, const torch::Tensor& w) const {
    auto od = x.scalar_type();
    auto x32 = x.to(at::kFloat);
    auto rms = torch::rsqrt(x32.pow(2).mean(-1, true) + cfg_.rms_norm_eps);
    return (x32 * rms).to(od) * w;
}

// 2D vision RoPE in MERGE-BLOCK patch order (matches the preprocessor layout).
// Returns cos,sin each [num_patches(one frame), head_dim=80].
std::pair<torch::Tensor, torch::Tensor>
Qwen25VLVisionImpl::rope_(int64_t h, int64_t w) const {
    const int m = cfg_.spatial_merge;
    auto opts = torch::TensorOptions().dtype(at::kLong).device(device_);
    // hpos/wpos reordered exactly as HF's rot_pos_emb (merge-block grouping).
    auto hpos = torch::arange(h, opts).unsqueeze(1).expand({h, w})
                    .reshape({h / m, m, w / m, m}).permute({0, 2, 1, 3}).flatten();
    auto wpos = torch::arange(w, opts).unsqueeze(0).expand({h, w})
                    .reshape({h / m, m, w / m, m}).permute({0, 2, 1, 3}).flatten();

    const int rdim = cfg_.head_dim / 2;         // 40
    auto idx = torch::arange(0, rdim, 2, torch::TensorOptions().dtype(at::kFloat).device(device_));
    auto inv_freq = 1.0 / torch::pow(cfg_.rope_theta, idx / (double)rdim);   // [20]
    int64_t maxg = std::max(h, w);
    auto seq = torch::arange(maxg, torch::TensorOptions().dtype(at::kFloat).device(device_));
    auto freqs_full = torch::outer(seq, inv_freq);                          // [maxg, 20]

    auto rope_h = freqs_full.index_select(0, hpos);   // [N,20]
    auto rope_w = freqs_full.index_select(0, wpos);   // [N,20]
    auto rotary = torch::cat({rope_h, rope_w}, -1);   // [N,40]
    auto emb = torch::cat({rotary, rotary}, -1);      // [N,80]
    return {emb.cos().to(dt_), emb.sin().to(dt_)};
}

// Block-diagonal window mask in merge-block order. [1,1,N,N] additive, or {} full.
torch::Tensor Qwen25VLVisionImpl::window_mask_(int64_t h, int64_t w) const {
    const int m = cfg_.spatial_merge;
    const int64_t llm_h = h / m, llm_w = w / m;
    const int win = cfg_.window_size / cfg_.patch_size / m;   // 4 merged patches
    const int64_t nwin_w = (llm_w + win - 1) / win;
    const int64_t num_merged = llm_h * llm_w;
    // window id per merge-group (raster over the merged grid).
    std::vector<int64_t> gid(num_merged);
    for (int64_t g = 0; g < num_merged; ++g) {
        int64_t mr = g / llm_w, mc = g % llm_w;
        gid[g] = (mr / win) * nwin_w + (mc / win);
    }
    // expand to per-patch (m*m sub-patches per group, contiguous in this order).
    const int msq = m * m;
    const int64_t N = num_merged * msq;
    auto wid_cpu = torch::empty({N}, torch::TensorOptions().dtype(at::kLong));
    auto acc = wid_cpu.accessor<int64_t, 1>();
    for (int64_t g = 0; g < num_merged; ++g)
        for (int s = 0; s < msq; ++s) acc[g * msq + s] = gid[g];
    auto wid = wid_cpu.to(device_);                             // [N]
    auto same = wid.unsqueeze(0).eq(wid.unsqueeze(1));          // [N,N] bool
    auto mask = torch::zeros({N, N}, torch::TensorOptions().dtype(dt_).device(device_));
    mask.masked_fill_(same.logical_not(), -std::numeric_limits<float>::infinity());
    return mask.unsqueeze(0).unsqueeze(0);                      // [1,1,N,N]
}

torch::Tensor Qwen25VLVisionImpl::forward(const torch::Tensor& pixel_values,
                                          int64_t t, int64_t h, int64_t w) {
    torch::NoGradGuard ng;
    const int m = cfg_.spatial_merge;
    if (h % m != 0 || w % m != 0)
        throw std::runtime_error("qwen25-vit: grid h,w must be divisible by spatial_merge");

    auto x = pixel_values.to(device_, dt_);                    // [N,1176]
    x = torch::matmul(x, patch_w_.t());                        // patch_embed → [N,1280]
    const int64_t N = x.size(0);

    // RoPE + window mask are per-frame; for t>1 tile the frame pattern.
    auto [cos1, sin1] = rope_(h, w);                           // [h*w, 80]
    torch::Tensor cos = cos1, sin = sin1, wmask = window_mask_(h, w);
    if (t > 1) {
        std::vector<torch::Tensor> cs(t, cos1), ss(t, sin1);
        cos = torch::cat(cs, 0);
        sin = torch::cat(ss, 0);
        // block-diag replicate the mask t times (windows don't cross frames).
        auto big = torch::full({N, N}, -std::numeric_limits<float>::infinity(),
                               torch::TensorOptions().dtype(dt_).device(device_));
        const int64_t fn = h * w;
        for (int64_t f = 0; f < t; ++f)
            big.slice(0, f * fn, (f + 1) * fn).slice(1, f * fn, (f + 1) * fn)
                .copy_(wmask.squeeze(0).squeeze(0));
        wmask = big.unsqueeze(0).unsqueeze(0);
    }

    const int H = cfg_.num_heads, D = cfg_.head_dim;
    for (int i = 0; i < cfg_.depth; ++i) {
        auto& b = blocks_[i];
        // --- attention ---
        auto xn = rms_(x, b.norm1_w);
        auto qkv = torch::matmul(xn, b.qkv_w.t()) + b.qkv_b;    // [N,3840]
        auto qkv3 = qkv.view({N, 3, H, D});
        auto q = qkv3.select(1, 0);                            // [N,H,D]
        auto k = qkv3.select(1, 1);
        auto v = qkv3.select(1, 2);
        q = apply_rope_vision(q, cos, sin);
        k = apply_rope_vision(k, cos, sin);
        // [N,H,D] -> [1,H,N,D]
        auto qh = q.permute({1, 0, 2}).unsqueeze(0);
        auto kh = k.permute({1, 0, 2}).unsqueeze(0);
        auto vh = v.permute({1, 0, 2}).unsqueeze(0);
        bool full = false;
        for (int fb : cfg_.fullatt_blocks) if (fb == i) full = true;
        torch::Tensor att;
        if (full)
            att = foxburrow::managed_attention(qh, kh, vh, {}, 0.0, false);
        else
            att = foxburrow::managed_attention(qh, kh, vh, wmask, 0.0, false);
        att = att.squeeze(0).permute({1, 0, 2}).contiguous().view({N, H * D});
        auto attn_out = torch::matmul(att, b.proj_w.t()) + b.proj_b;
        x = x + attn_out;
        // --- SwiGLU MLP ---
        auto yn = rms_(x, b.norm2_w);
        auto g = torch::matmul(yn, b.gate_w.t()) + b.gate_b;
        auto u = torch::matmul(yn, b.up_w.t()) + b.up_b;
        auto mlp = torch::matmul(torch::silu(g) * u, b.down_w.t()) + b.down_b;
        x = x + mlp;
    }

    // --- merger: RMSNorm → 2×2 merge (view, order already grouped) → MLP → 3584
    auto xm = rms_(x, merger_ln_w_);                          // [N,1280]
    xm = xm.view({N / (m * m), cfg_.hidden_size * m * m});    // [N/4, 5120]
    xm = torch::matmul(xm, m0_w_.t()) + m0_b_;                // [N/4,5120]
    xm = torch::gelu(xm);
    xm = torch::matmul(xm, m2_w_.t()) + m2_b_;                // [N/4,3584]
    return xm.contiguous();
}

}  // namespace foxburrow
