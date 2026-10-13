#include "foxburrow/attention_plan.hpp"
// cosmos_dit.cpp — Anima (Cosmos-Predict2-2B MiniTrainDIT + llm_adapter). See cosmos_dit.hpp.
//
// Faithful port of comfy/ldm/cosmos/predict2.py + comfy/ldm/anima/model.py.
// Image-only (temporal patch T=1). Runs in bf16; returns fp32 velocity.

#include "foxburrow/cosmos_dit.hpp"

#include "foxburrow/anima_fused.hpp"
#include "foxburrow/dit_common.hpp"
#include "foxburrow/regional.hpp"    // RegionalAttnState + current_regional_state (attn-mode regional)
#include "foxburrow/sage_attention.hpp"  // SageAttention2++ INT8-QK/FP8-PV self-attn kernel
#include "foxburrow/fbcache.hpp"     // First-Block-Cache — skip blocks 1..N-1 on slow-change steps
#include "foxburrow/runtime_tuning.hpp"  // INI [anima] toggles (Sage, fp8, cfg-interval, FBCache)
#include "foxburrow/fp8_calib_cache.hpp" // L2 disk cache for the activation scales
#include "foxburrow/train_autograd.hpp"

#include <spdlog/spdlog.h>
#include <torch/csrc/autograd/autograd.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace foxburrow {

// SageAttention2++ for the Anima self-attention core — toggled by the INI [anima] sage key.
static bool anima_sage_enabled() { return runtime_tuning().anima.sage_enabled; }

// ----------------------------------------------------------------------------
// Free helpers
// ----------------------------------------------------------------------------

// (cosmos_timestep_sincos moved to dit_common.hpp as sinusoidal_timestep_embedding.
// Cosmos' `Timesteps` is the same cos-first sinusoid at max_period=10000, time_factor=1;
// its t.flatten() was a no-op for the [B] sigma the only call site passes. The shared body
// folds the scalar as -log(P)*arange/half rather than arange*(-log(P)/half), a <=1 ULP
// op-order shift on a family that is non-deterministic by design, and it gains the
// frequency cache Cosmos never had — the table was rebuilt every denoise step.)

// Split-half (NeoX) rotary: out = x*cos + rotate_half(x)*sin, rotate_half([a,b])=[-b,a].
// x: [B, L, H, Dh]; cos/sin: [L, Dh] (already duplicated across the two halves).
torch::Tensor cosmos_apply_rope_split_half(const torch::Tensor& x,
                                           const torch::Tensor& cos,
                                           const torch::Tensor& sin) {
    const auto orig = x.scalar_type();
    auto xf = x.to(torch::kFloat32);
    const int64_t Dh = xf.size(-1);
    auto x1 = xf.narrow(-1, 0, Dh / 2);
    auto x2 = xf.narrow(-1, Dh / 2, Dh / 2);
    auto rot = torch::cat({-x2, x1}, -1);                 // rotate_half
    auto c = cos.to(torch::kFloat32).unsqueeze(0).unsqueeze(2);   // [1, L, 1, Dh]
    auto s = sin.to(torch::kFloat32).unsqueeze(0).unsqueeze(2);
    return (xf * c + rot * s).to(orig);
}

// Affine-free LayerNorm — shared with the Z-Image S3 DiT via dit_common. The unused
// dim arg the old local took is dropped (the reduction is always over the last dim).
static inline torch::Tensor ln_noaffine(const torch::Tensor& x, int64_t D) {
    (void)D;
    return layer_norm_no_affine(x);
}

// The block's region kernels (anima_fused.hpp), INI [anima] fused_kernels.
static bool anima_fused_enabled() { return runtime_tuning().anima.fused_kernels; }

constexpr double kLayerNormEps = 1e-6;   // layer_norm_no_affine's

// [anima] fused_kernels_check: whether this call is one of the checked ones.
static bool take_fused_check(const torch::Tensor& sample) {
    static std::atomic<int> remaining{-1};
    if (sample.is_meta()) return false;
    int left = remaining.load(std::memory_order_relaxed);
    if (left < 0) {
        int expected = -1;
        remaining.compare_exchange_strong(expected, runtime_tuning().anima.fused_kernels_check);
        left = remaining.load(std::memory_order_relaxed);
    }
    while (left > 0)
        if (remaining.compare_exchange_weak(left, left - 1)) return true;
    return false;
}

// One line per checked tensor: the largest difference, the reference's largest
// magnitude, and how many elements differ at all.
static void report_fused_check(const char* what, const torch::Tensor& got, const torch::Tensor& want) {
    at::AutoGradMode no_grad(false);
    const auto a = got.detach().to(torch::kFloat32), b = want.detach().to(torch::kFloat32);
    const auto difference = (a - b).abs();
    spdlog::info("[anima-fused-check] {} shape={} max_abs_diff={:.3e} reference_max={:.3e} "
                 "mean_abs_diff={:.3e} differing={:.4f}%",
                 what, c10::str(got.sizes()), difference.max().item<float>(), b.abs().max().item<float>(),
                 difference.mean().item<float>(),
                 100.0 * (a != b).sum().item<double>() / static_cast<double>(std::max<int64_t>(1, a.numel())));
}

// The operator chains the kernels replace, for the check.
static torch::Tensor chain_norm_modulate(const torch::Tensor& x, const torch::Tensor& scale,
                                         const torch::Tensor& shift) {
    return layer_norm_no_affine(x) * (scale + 1.0) + shift;
}
static torch::Tensor chain_qk(const torch::Tensor& x, RMSNormImpl& norm,
                              const torch::Tensor& cos, const torch::Tensor& sin) {
    auto value = norm.forward(x);
    if (cos.defined()) value = cosmos_apply_rope_split_half(value, cos, sin);
    return value.transpose(1, 2);
}

// LayerNorm(x) * (1 + scale) + shift as one kernel. In a training step the
// analytic backward is recorded: d/dx by one kernel, d/dscale and d/dshift
// (they come from the adaLN linears, which may carry adapters) by another.
static torch::Tensor norm_modulate(const torch::Tensor& x, const torch::Tensor& scale,
                                   const torch::Tensor& shift) {
    if (!train::needs_grad({x, scale, shift})) {
        auto out = fused::layer_norm_mod(x, scale, shift, kLayerNormEps);
        if (take_fused_check(x))
            report_fused_check("layer_norm_mod", out, chain_norm_modulate(x, scale, shift));
        return out;
    }
    struct Saved {
        torch::Tensor x, scale, shift, stats;
        bool input = false, modulate = false;
    };
    const auto saved = std::make_shared<Saved>();
    saved->x = x.detach();
    saved->scale = scale.detach();
    saved->shift = shift.detach();
    saved->input = x.requires_grad();
    saved->modulate = scale.requires_grad() || shift.requires_grad();
    return train::differentiable("anima_norm_modulate", {x, scale, shift},
        [&]() -> std::vector<at::Tensor> {
            return {fused::layer_norm_mod(saved->x, saved->scale, saved->shift, kLayerNormEps,
                                          &saved->stats)};
        },
        [saved](const std::vector<at::Tensor>&) -> train::Backward {
            return [saved](const std::vector<at::Tensor>& grads) -> std::vector<at::Tensor> {
                std::vector<at::Tensor> result(3);
                if (saved->input)
                    result[0] = fused::layer_norm_mod_backward_input(saved->x, saved->scale,
                                                                     saved->stats, grads.at(0));
                if (saved->modulate) {
                    auto [by_scale, by_shift] = fused::layer_norm_mod_backward_mod(
                        saved->x, saved->stats, grads.at(0));
                    result[1] = std::move(by_scale);
                    result[2] = std::move(by_shift);
                }
                if (saved->input && saved->modulate && take_fused_check(saved->x)) {
                    // The same gradients from autograd over the operator chain.
                    at::AutoGradMode record(true);
                    const auto xl = saved->x.detach().requires_grad_(true);
                    const auto scale_leaf = saved->scale.detach().requires_grad_(true);
                    const auto shift_leaf = saved->shift.detach().requires_grad_(true);
                    const auto reference = torch::autograd::grad(
                        {chain_norm_modulate(xl, scale_leaf, shift_leaf)}, {xl, scale_leaf, shift_leaf},
                        {grads.at(0)});
                    report_fused_check("layer_norm_mod d/dx", result[0], reference.at(0));
                    report_fused_check("layer_norm_mod d/dscale", result[1], reference.at(1));
                    report_fused_check("layer_norm_mod d/dshift", result[2], reference.at(2));
                }
                return result;
            };
        }).at(0);
}

// q or k ready for attention, [B, L, H, Dh] -> [B, H, L, Dh]: RMSNorm, weight
// and (when cos is defined) the rotation as one kernel, with its backward
// recorded in a training step.
static torch::Tensor qk_normalise(const torch::Tensor& x, RMSNormImpl& norm,
                                  const torch::Tensor& cos, const torch::Tensor& sin) {
    if (!train::needs_grad({x})) {
        auto out = fused::qk_norm_rope(x, norm.weight, cos, sin, norm.eps_);
        if (take_fused_check(x))
            report_fused_check(cos.defined() ? "qk_norm_rope" : "qk_norm", out, chain_qk(x, norm, cos, sin));
        return out;
    }
    const auto input = x.detach();
    const auto weight = norm.weight;
    const double eps = norm.eps_;
    auto* module = &norm;
    return train::differentiable("anima_qk_norm_rope", {x},
        [&]() -> std::vector<at::Tensor> {
            return {fused::qk_norm_rope(input, weight, cos, sin, eps)};
        },
        [input, weight, cos, sin, eps, module](const std::vector<at::Tensor>&) -> train::Backward {
            return [input, weight, cos, sin, eps, module](const std::vector<at::Tensor>& grads)
                       -> std::vector<at::Tensor> {
                auto result = fused::qk_norm_rope_backward(input, weight, cos, sin, grads.at(0), eps);
                if (take_fused_check(input)) {
                    // The module outlives the step's graph: it is the frozen
                    // denoiser's, and backward runs inside the stage.
                    at::AutoGradMode record(true);
                    const auto leaf = input.detach().requires_grad_(true);
                    const auto reference = torch::autograd::grad(
                        {chain_qk(leaf, *module, cos, sin)}, {leaf}, {grads.at(0)});
                    report_fused_check(cos.defined() ? "qk_norm_rope d/dx" : "qk_norm d/dx",
                                       result, reference.at(0));
                }
                return {result};
            };
        }).at(0);
}

// ----------------------------------------------------------------------------
// Attention
// ----------------------------------------------------------------------------

CosmosAttentionImpl::CosmosAttentionImpl(int query_dim, int context_dim, int n_heads,
                                         int head_dim, const std::string& out_name)
    : n_heads_(n_heads), head_dim_(head_dim) {
    const int inner = n_heads * head_dim;
    q_proj   = register_module("q_proj", foxburrow::nn::Linear(query_dim, inner, /*bias=*/false));
    k_proj   = register_module("k_proj", foxburrow::nn::Linear(context_dim, inner, /*bias=*/false));
    v_proj   = register_module("v_proj", foxburrow::nn::Linear(context_dim, inner, /*bias=*/false));
    out_proj = register_module(out_name, foxburrow::nn::Linear(inner, query_dim, /*bias=*/false));
    q_norm   = register_module("q_norm", RMSNorm(head_dim));
    k_norm   = register_module("k_norm", RMSNorm(head_dim));
}

torch::Tensor CosmosAttentionImpl::forward(const torch::Tensor& x,
                                           const torch::Tensor& context,
                                           const torch::Tensor& q_cos, const torch::Tensor& q_sin,
                                           const torch::Tensor& k_cos, const torch::Tensor& k_sin) {
    // ── Regional prompting (ATTENTION mode) ─────────────────────────────────────────
    // When a regional state is ACTIVE and this is a CROSS-attention (context defined —
    // self-attention passes undef and so is never regional), attend the image queries to
    // EACH region's text context and composite the per-region outputs by the spatial mask
    // (Σ mask = 1 per query token). One batched SDPA over N regions (the cross-attn is a
    // small share of the block), so the perf cost is modest. The cross-attn has NO RoPE,
    // which keeps this a plain masked SDPA. Self-attention is untouched.
    if (context.defined()) {
        // Regional applies ONLY to the DiT's IMAGE cross-attn, whose query length equals the
        // published patch grid (grid_h*grid_w). The in-DiT LLM adapter ALSO cross-attends
        // (T5 stream → Qwen context) through this SAME CosmosAttention, and it runs BEFORE the
        // grid is published (llm_adapter->forward precedes set_grid) with a TEXT-length query
        // (e.g. 8 or 138). Without this gate the adapter wrongly enters the regional branch and
        // tries to fit its text tokens to an image-grid mask → "can't fit seq_len". Gate on
        // grid==Lq so only the image cross-attn composites region masks.
        if (auto* rs = foxburrow::current_regional_state();
            rs && rs->active && rs->region_embeds.defined()
            && rs->grid_h > 0 && rs->grid_h * rs->grid_w == x.size(1)) {
            const int64_t B = x.size(0), Lq = x.size(1);
            const auto& re = rs->region_embeds;                 // [N, Lk, dim]
            const int64_t N = re.size(0), Lk = re.size(1);
            // The normalized query over the FULL image is identical for the regional
            // branch and the ADDBASE branch below, so compute it ONCE and keep the
            // pre-expand tensor. expand() returns a non-mutating broadcast view, so
            // q_pre survives intact for qb — this is bit-identical, and it drops one
            // redundant full-image q_proj GEMM + q_norm per block per step.
            auto q_pre = q_norm->forward(
                q_proj->forward(x).view({B, Lq, n_heads_, head_dim_}));               // [B,Lq,H,Dh]
            auto k = k_norm->forward(k_proj->forward(re).view({N, Lk, n_heads_, head_dim_}));
            auto v = v_proj->forward(re).view({N, Lk, n_heads_, head_dim_});
            auto q = q_pre.expand({N, Lq, n_heads_, head_dim_})
                          .transpose(1, 2).contiguous();                              // [N,H,Lq,Dh]
            k = k.transpose(1, 2).contiguous();
            v = v.transpose(1, 2).contiguous();
            auto o = foxburrow::managed_attention(q, k, v);                       // [N,H,Lq,Dh]
            // Merge heads BEFORE compositing so the shared regional_composite (which the
            // SDXL UNet also uses) can do the mask blend + ADDBASE. Bit-identical: the
            // reduction is over dim 0 across the same N values, so the head layout can't
            // change the summation order — it just moves this transpose earlier.
            const int64_t inner = static_cast<int64_t>(n_heads_) * head_dim_;
            auto o_m = o.transpose(1, 2).contiguous().reshape({N, Lq, inner});         // [N,Lq,inner]
            auto mask = rs->mask_for_seq_len(Lq).reshape({N, Lq}).to(o.dtype());
            // ADDBASE: a FULL-IMAGE (unmasked) SDPA against the base context, blended into
            // the mask-composited regional output at base_ratio (NOT a masked region).
            torch::Tensor ob_m;   // [1,Lq,inner] ADDBASE output, heads merged
            if (rs->base_embeds.defined() && rs->base_ratio > 0.0f) {
                const int64_t Lb = rs->base_embeds.size(1);
                // Reuse the pre-expand query from above (B==1 on this path, so it is
                // exactly what the base SDPA needs) rather than re-running q_proj+q_norm.
                auto qb = q_pre.transpose(1, 2).contiguous();                         // [1,H,Lq,Dh]
                auto kb = k_norm->forward(
                              k_proj->forward(rs->base_embeds).view({1, Lb, n_heads_, head_dim_}))
                              .transpose(1, 2).contiguous();
                auto vb = v_proj->forward(rs->base_embeds).view({1, Lb, n_heads_, head_dim_})
                              .transpose(1, 2).contiguous();
                auto ob = foxburrow::managed_attention(qb, kb, vb);               // [1,H,Lq,Dh]
                ob_m = ob.transpose(1, 2).contiguous().reshape({1, Lq, inner});       // [1,Lq,inner]
            }
            // Mask composite + ADDBASE blend, shared with the SDXL UNet.
            auto composed = regional_composite(o_m, mask, ob_m, rs->base_ratio);      // [1,Lq,inner]
            return out_proj->forward(composed);
        }
    }
    const auto& kv = context.defined() ? context : x;
    const int64_t B = x.size(0), Lq = x.size(1), Lk = kv.size(1);
    const std::size_t probe_bytes = static_cast<std::size_t>(Lk) * n_heads_ * head_dim_ * x.element_size();
    const bool probe = context.defined() && at::GradMode::is_enabled();
    if (probe) train::probe_live_blocks("cross:enter", x, probe_bytes);
    auto q = q_proj->forward(x).view({B, Lq, n_heads_, head_dim_});
    if (probe) train::probe_live_blocks("cross:q_proj", x, probe_bytes);
    auto k = k_proj->forward(kv).view({B, Lk, n_heads_, head_dim_});
    if (probe) train::probe_live_blocks("cross:k_proj", x, probe_bytes);
    auto v = v_proj->forward(kv).view({B, Lk, n_heads_, head_dim_});
    if (probe) train::probe_live_blocks("cross:v_proj", x, probe_bytes);
    if (anima_fused_enabled() && fused::qk_norm_rope_supported(q)
        && q_norm->weight.scalar_type() == q.scalar_type()) {
        // Per-head RMSNorm, weight and RoPE in one kernel each, written
        // directly as [B, H, L, Dh].
        q = qk_normalise(q, *q_norm, q_cos, q_sin);
        k = qk_normalise(k, *k_norm, k_cos, k_sin);
    } else {
        q = q_norm->forward(q);   // per-head RMSNorm over head_dim
        k = k_norm->forward(k);
        if (q_cos.defined()) q = cosmos_apply_rope_split_half(q, q_cos, q_sin);
        if (k_cos.defined()) k = cosmos_apply_rope_split_half(k, k_cos, k_sin);
        // [B, L, H, Dh] -> [B, H, L, Dh] for SDPA
        q = q.transpose(1, 2);
        k = k.transpose(1, 2);
    }
    v = v.transpose(1, 2);
    if (probe) train::probe_live_blocks("cross:qk_norm", x, probe_bytes);
    // SageAttention2++ for SELF-attention only: it's the large-sequence, unmasked half where the
    // INT8-QK/FP8-PV kernel pays off (~15% @1024² rising to ~50% @2048² as attention's FLOP share
    // grows). Cross-attn (short text kv, quality-sensitive) and the fp32 precision-safe path stay
    // on bf16 SDPA; RoPE + QK-RMSNorm are already applied above so the kernel sees final q/k/v.
    torch::Tensor o;
    const bool self_attn = !context.defined();
    // (The quantised kernel records no backward, so a training step takes the
    // differentiable managed attention everywhere -- also in a checkpointed
    // block's first pass, which records nothing but must produce the values
    // its recorded re-run differentiates.)
    if (self_attn && anima_sage_enabled()
        && !train::StageThreadAutograd::active()
        && !(at::GradMode::is_enabled() && q.requires_grad())
        && foxburrow::sage_fp8_supported(q.device())
        && (q.scalar_type() == torch::kBFloat16 || q.scalar_type() == torch::kHalf)
        && (head_dim_ == 64 || head_dim_ == 128)) {
        o = foxburrow::sage_attn_fp8(q, k, v, /*is_causal=*/false);   // [B, H, Lq, Dh]
    } else {
        o = foxburrow::managed_attention(q, k, v);   // [B, H, Lq, Dh]
    }
    if (probe) train::probe_live_blocks("cross:attention", x, probe_bytes);
    o = o.transpose(1, 2).reshape({B, Lq, static_cast<int64_t>(n_heads_) * head_dim_});
    auto result = out_proj->forward(o);
    if (probe) train::probe_live_blocks("cross:out_proj", x, probe_bytes);
    return result;
}

// ----------------------------------------------------------------------------
// Small modules
// ----------------------------------------------------------------------------

CosmosMlpImpl::CosmosMlpImpl(int dim, int ffn) {
    layer1 = register_module("layer1", foxburrow::nn::Linear(dim, ffn, /*bias=*/false));
    layer2 = register_module("layer2", foxburrow::nn::Linear(ffn, dim, /*bias=*/false));
}
torch::Tensor CosmosMlpImpl::forward(const torch::Tensor& x) {
    return layer2->forward(torch::gelu(layer1->forward(x)));
}

CosmosAdalnImpl::CosmosAdalnImpl(int dim, int lora_dim, int out_dim) {
    l1 = register_module("1", foxburrow::nn::Linear(dim, lora_dim, /*bias=*/false));
    l2 = register_module("2", foxburrow::nn::Linear(lora_dim, out_dim, /*bias=*/false));
}
torch::Tensor CosmosAdalnImpl::forward(const torch::Tensor& x) {
    // Reference: nn.Sequential(SiLU, Linear1, Linear2) => Linear2(Linear1(SiLU(x))).
    // The SiLU is applied to the conditioning FIRST (not between the two Linears — that
    // is the TimestepEmbedding pattern, which is a different module).
    return l2->forward(l1->forward(torch::silu(x)));
}

CosmosTimeEmbedImpl::CosmosTimeEmbedImpl(int dim) {
    linear_1 = register_module("linear_1", foxburrow::nn::Linear(dim, dim, /*bias=*/false));
    linear_2 = register_module("linear_2", foxburrow::nn::Linear(dim, 3 * dim, /*bias=*/false));
}
torch::Tensor CosmosTimeEmbedImpl::forward(const torch::Tensor& sincos) {
    return linear_2->forward(torch::silu(linear_1->forward(sincos)));
}

CosmosTEmbedImpl::CosmosTEmbedImpl(int dim) {
    one = register_module("1", CosmosTimeEmbed(dim));
}

CosmosProjImpl::CosmosProjImpl(int in_features, int out_features) {
    one = register_module("1", foxburrow::nn::Linear(in_features, out_features, /*bias=*/false));
}

// ----------------------------------------------------------------------------
// Patch embed
// ----------------------------------------------------------------------------

CosmosPatchEmbedImpl::CosmosPatchEmbedImpl(int in_channels_patched, int dim, int patch_spatial)
    : patch_spatial_(patch_spatial) {
    proj = register_module("proj", CosmosProj(in_channels_patched, dim));
}

// Rearrange "b c (t r)(h m)(w n) -> b t h w (c r m n)" (r=1) then Linear.
torch::Tensor CosmosPatchEmbedImpl::forward(const torch::Tensor& x,
                                            int64_t& out_Hp, int64_t& out_Wp) {
    const int64_t B = x.size(0), C = x.size(1), T = x.size(2), H = x.size(3), W = x.size(4);
    const int64_t ps = patch_spatial_;
    const int64_t Hp = H / ps, Wp = W / ps;
    out_Hp = Hp; out_Wp = Wp;
    // [B, C, T, Hp, ps, Wp, ps]  (dims b0 c1 t2 hp3 m4 wp5 n6)
    auto v = x.view({B, C, T, Hp, ps, Wp, ps});
    // -> [B, T, Hp, Wp, C, m, n]  (gather order c,r(=t),m,n)
    v = v.permute({0, 2, 3, 5, 1, 4, 6}).contiguous();
    auto tokens = v.view({B, T * Hp * Wp, C * ps * ps});   // [B, L, 68]
    return proj->forward(tokens);
}

// ----------------------------------------------------------------------------
// DiT block
// ----------------------------------------------------------------------------

CosmosBlockImpl::CosmosBlockImpl(int dim, int context_dim, int num_heads, int ffn, int adaln_lora_dim)
    : dim_(dim) {
    const int head_dim = dim / num_heads;
    self_attn  = register_module("self_attn",
        CosmosAttention(dim, dim, num_heads, head_dim, "output_proj"));
    cross_attn = register_module("cross_attn",
        CosmosAttention(dim, context_dim, num_heads, head_dim, "output_proj"));
    mlp = register_module("mlp", CosmosMlp(dim, ffn));
    adaln_modulation_self_attn  = register_module("adaln_modulation_self_attn",
        CosmosAdaln(dim, adaln_lora_dim, 3 * dim));
    adaln_modulation_cross_attn = register_module("adaln_modulation_cross_attn",
        CosmosAdaln(dim, adaln_lora_dim, 3 * dim));
    adaln_modulation_mlp = register_module("adaln_modulation_mlp",
        CosmosAdaln(dim, adaln_lora_dim, 3 * dim));
}

torch::Tensor CosmosBlockImpl::forward(const torch::Tensor& x_in,
                                       const torch::Tensor& emb,
                                       const torch::Tensor& adaln_lora,
                                       const torch::Tensor& context,
                                       const torch::Tensor& rope_cos,
                                       const torch::Tensor& rope_sin) {
    const int64_t D = dim_;
    torch::Tensor x = x_in;
    torch::Tensor undef;

    if (anima_fused_enabled() && fused::anima_fused_supported(x) && x.dim() == 3
        && emb.scalar_type() == x.scalar_type()) {
        // mod = {shift, scale, gate}, each [B, 1, D].
        const auto self_mod = (adaln_modulation_self_attn->forward(emb) + adaln_lora).chunk(3, -1);
        const auto cross_mod = (adaln_modulation_cross_attn->forward(emb) + adaln_lora).chunk(3, -1);
        const auto mlp_mod = (adaln_modulation_mlp->forward(emb) + adaln_lora).chunk(3, -1);
        // (A recorded step records here whatever requires a gradient on the
        // way in: the attentions' adapters make `update` require one even
        // when nothing before the block does, and the generation kernels
        // below would drop it.)
        const bool recording = (train::StageThreadAutograd::active() && at::GradMode::is_enabled())
            || train::needs_grad({x, self_mod[0], cross_mod[0], mlp_mod[0], context});
        auto y = norm_modulate(x, self_mod[1], self_mod[0]);
        auto update = self_attn->forward(y, undef, rope_cos, rope_sin, rope_cos, rope_sin);
        if (recording) {
            // A training step keeps the residual as its own differentiable
            // operator; only the norm and modulate are one kernel. The
            // residual and the norm as one recorded operator
            // (train::residual_norm_recorded, which SDXL's block takes) was
            // measured here and is slower: 302-309 ms/step against 291-297 on
            // an RTX 5090, in four alternating runs, although it launches
            // 280 kernels fewer and its kernels time faster by themselves.
            // The same held with its forward and backward launched as the
            // separate kernels inside the one node, so it is not the kernels;
            // what it is was not found (LORA-TRAINING-TODO.md 8.1.74).
            x = at::addcmul(x, self_mod[2], update);
            y = norm_modulate(x, cross_mod[1], cross_mod[0]);
            update = cross_attn->forward(y, context, undef, undef, undef, undef);
            x = at::addcmul(x, cross_mod[2], update);
            y = norm_modulate(x, mlp_mod[1], mlp_mod[0]);
            return at::addcmul(x, mlp_mod[2], mlp->forward(y));
        }
        // Generation: each gated residual rides the next sub-block's norm.
        if (take_fused_check(x)) {
            const auto want_x = at::addcmul(x, self_mod[2], update);
            const auto got = fused::residual_layer_norm_mod(x, self_mod[2], update,
                                                            cross_mod[1], cross_mod[0], kLayerNormEps);
            report_fused_check("residual_layer_norm_mod x", got.first, want_x);
            report_fused_check("residual_layer_norm_mod y", got.second,
                               chain_norm_modulate(want_x, cross_mod[1], cross_mod[0]));
        }
        std::tie(x, y) = fused::residual_layer_norm_mod(x, self_mod[2], update,
                                                        cross_mod[1], cross_mod[0], kLayerNormEps);
        update = cross_attn->forward(y, context, undef, undef, undef, undef);
        std::tie(x, y) = fused::residual_layer_norm_mod(x, cross_mod[2], update,
                                                        mlp_mod[1], mlp_mod[0], kLayerNormEps);
        return at::addcmul(x, mlp_mod[2], mlp->forward(y));
    }

    // self-attention
    {
        auto mod = (adaln_modulation_self_attn->forward(emb) + adaln_lora).chunk(3, -1);
        auto y = ln_noaffine(x, D) * (mod[1] + 1.0) + mod[0];
        auto attn = self_attn->forward(y, undef, rope_cos, rope_sin, rope_cos, rope_sin);
        x = at::addcmul(x, mod[2], attn);
    }
    // cross-attention (no RoPE)
    {
        auto mod = (adaln_modulation_cross_attn->forward(emb) + adaln_lora).chunk(3, -1);
        auto y = ln_noaffine(x, D) * (mod[1] + 1.0) + mod[0];
        auto attn = cross_attn->forward(y, context, undef, undef, undef, undef);
        x = at::addcmul(x, mod[2], attn);
    }
    // MLP
    {
        auto mod = (adaln_modulation_mlp->forward(emb) + adaln_lora).chunk(3, -1);
        auto y = ln_noaffine(x, D) * (mod[1] + 1.0) + mod[0];
        x = at::addcmul(x, mod[2], mlp->forward(y));
    }
    return x;
}

// ----------------------------------------------------------------------------
// Final layer
// ----------------------------------------------------------------------------

CosmosFinalLayerImpl::CosmosFinalLayerImpl(int dim, int adaln_lora_dim, int out_features)
    : dim_(dim) {
    adaln_modulation = register_module("adaln_modulation",
        CosmosAdaln(dim, adaln_lora_dim, 2 * dim));
    linear = register_module("linear", foxburrow::nn::Linear(dim, out_features, /*bias=*/false));
}

torch::Tensor CosmosFinalLayerImpl::forward(const torch::Tensor& x,
                                            const torch::Tensor& emb,
                                            const torch::Tensor& adaln_lora) {
    auto lora2 = adaln_lora.narrow(-1, 0, 2 * dim_);
    auto mod = (adaln_modulation->forward(emb) + lora2).chunk(2, -1);   // shift, scale
    auto y = ln_noaffine(x, dim_) * (mod[1] + 1.0) + mod[0];
    return linear->forward(y);
}

// ----------------------------------------------------------------------------
// llm_adapter
// ----------------------------------------------------------------------------

AdapterMlpImpl::AdapterMlpImpl(int dim, int ffn) {
    l0 = register_module("0", foxburrow::nn::Linear(dim, ffn, /*bias=*/true));
    l2 = register_module("2", foxburrow::nn::Linear(ffn, dim, /*bias=*/true));
}
torch::Tensor AdapterMlpImpl::forward(const torch::Tensor& x) {
    return l2->forward(torch::gelu(l0->forward(x)));
}

AdapterBlockImpl::AdapterBlockImpl(int model_dim, int source_dim, int num_heads, int head_dim) {
    norm_self_attn  = register_module("norm_self_attn", RMSNorm(model_dim));
    self_attn  = register_module("self_attn",
        CosmosAttention(model_dim, model_dim, num_heads, head_dim, "o_proj"));
    norm_cross_attn = register_module("norm_cross_attn", RMSNorm(model_dim));
    cross_attn = register_module("cross_attn",
        CosmosAttention(model_dim, source_dim, num_heads, head_dim, "o_proj"));
    norm_mlp = register_module("norm_mlp", RMSNorm(model_dim));
    mlp = register_module("mlp", AdapterMlp(model_dim, model_dim * 4));
}

torch::Tensor AdapterBlockImpl::forward(const torch::Tensor& x_in, const torch::Tensor& context,
                                        const torch::Tensor& t_cos, const torch::Tensor& t_sin,
                                        const torch::Tensor& s_cos, const torch::Tensor& s_sin) {
    torch::Tensor x = x_in;
    // self-attn: q & k both on target grid
    x = x + self_attn->forward(norm_self_attn->forward(x), torch::Tensor{},
                               t_cos, t_sin, t_cos, t_sin);
    // cross-attn: q on target grid, k on source grid
    x = x + cross_attn->forward(norm_cross_attn->forward(x), context,
                                t_cos, t_sin, s_cos, s_sin);
    x = x + mlp->forward(norm_mlp->forward(x));
    return x;
}

LLMAdapterImpl::LLMAdapterImpl(int source_dim, int target_dim, int model_dim,
                               int num_layers, int num_heads, double rope_theta, int pad_to)
    : model_dim_(model_dim), num_heads_(num_heads),
      head_dim_(model_dim / num_heads), pad_to_(pad_to), rope_theta_(rope_theta) {
    embed  = register_module("embed", foxburrow::nn::Embedding(32128, target_dim));
    blocks = register_module("blocks", torch::nn::ModuleList());
    for (int i = 0; i < num_layers; ++i)
        blocks->push_back(AdapterBlock(model_dim, source_dim, num_heads, head_dim_));
    out_proj = register_module("out_proj", foxburrow::nn::Linear(model_dim, target_dim, /*bias=*/true));
    norm = register_module("norm", RMSNorm(target_dim));
}

// 1-D rotate_half RoPE (theta 1e4), duplicated -> [L, head_dim].
void LLMAdapterImpl::build_rope(int64_t L, torch::Device device,
                                torch::Tensor& cos, torch::Tensor& sin) const {
    const int Dh = head_dim_;
    auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(device);
    auto inv = torch::arange(0, Dh, 2, opts).div(static_cast<double>(Dh));   // [Dh/2]
    inv = torch::pow(rope_theta_, inv).reciprocal();
    auto pos = torch::arange(L, opts);
    auto freqs = pos.unsqueeze(1) * inv.unsqueeze(0);    // [L, Dh/2]
    auto emb = torch::cat({freqs, freqs}, -1);           // [L, Dh]
    cos = torch::cos(emb).to(torch::kFloat32);
    sin = torch::sin(emb).to(torch::kFloat32);
}

torch::Tensor LLMAdapterImpl::forward(const torch::Tensor& qwen_hidden,
                                      const torch::Tensor& t5_ids,
                                      const torch::Tensor& t5_weights) {
    auto context = qwen_hidden;                          // [B, Nq, source_dim]
    auto x = embed->forward(t5_ids);                     // [B, Nt, model_dim]
    const int64_t Nt = x.size(1), Nq = context.size(1);
    torch::Tensor tc, ts, sc, ss;
    build_rope(Nt, x.device(), tc, ts);
    build_rope(Nq, x.device(), sc, ss);
    for (int64_t i = 0; i < static_cast<int64_t>(blocks->size()); ++i) {
        auto blk = blocks->ptr<AdapterBlockImpl>(i);
        x = blk->forward(x, context, tc, ts, sc, ss);
    }
    x = norm->forward(out_proj->forward(x));             // [B, Nt, target_dim]
    if (t5_weights.defined()) {
        // OWNER RULE (2026-08-31): extreme emphasis weights must be INVISIBLE
        // to the user — cap below the failure threshold, never a non-finite
        // tensor. The old `.to(x.dtype())` cast quantised the fp32 weights to
        // fp16 BEFORE the multiply, so ~117 nesting levels (1.1^117 > 65504)
        // turned the weight itself inf and poisoned the adapter context —
        // the same foxburrow-only deviation apply_emphasis carried (fixed
        // cca21e3), but with NO renorm here the absolute scale is
        // load-bearing, so the cure is different: multiply in fp32 (exact,
        // scale preserved for every sane weight) and SATURATE the cast back
        // at the fp16 physical maximum. Depth >117 now clamps instead of
        // producing inf/NaN — a garbage-free image from absurd input, which
        // is what the ruling asks for. 65504 is a hardware bound, not a
        // tuning constant.
        auto xw = x.to(torch::kFloat32)
                * t5_weights.unsqueeze(-1).to(torch::kFloat32);
        if (x.scalar_type() == torch::kHalf)
            xw = xw.clamp(-65504.0f, 65504.0f);
        else if (x.scalar_type() == torch::kBFloat16)
            xw = xw.clamp(-3.3895314e38f, 3.3895314e38f);   // bf16 finite max
        x = xw.to(x.scalar_type());
    }
    if (Nt < pad_to_) {
        auto pad = torch::zeros({x.size(0), pad_to_ - Nt, x.size(2)}, x.options());
        x = torch::cat({x, pad}, 1);                     // pad tokens up to 512
    }
    return x;
}

// ----------------------------------------------------------------------------
// Full Anima DiT
// ----------------------------------------------------------------------------

AnimaDiTImpl::AnimaDiTImpl(int model_channels, int num_blocks, int num_heads,
                           int in_channels, int out_channels, int patch_spatial,
                           int crossattn_emb_channels, double mlp_ratio, int adaln_lora_dim,
                           bool concat_padding_mask, double rope_h_ratio, double rope_w_ratio)
    : model_channels_(model_channels), num_heads_(num_heads),
      head_dim_(model_channels / num_heads), in_channels_(in_channels),
      out_channels_(out_channels), patch_spatial_(patch_spatial),
      adaln_lora_dim_(adaln_lora_dim), concat_padding_mask_(concat_padding_mask),
      rope_h_ratio_(rope_h_ratio), rope_w_ratio_(rope_w_ratio) {
    const int patch_in = (in_channels + (concat_padding_mask ? 1 : 0))
                         * patch_spatial * patch_spatial;   // 17*2*2 = 68
    const int ffn = static_cast<int>(model_channels * mlp_ratio);
    const int out_features = patch_spatial * patch_spatial * out_channels;   // 2*2*16 = 64

    x_embedder = register_module("x_embedder",
        CosmosPatchEmbed(patch_in, model_channels, patch_spatial));
    t_embedder = register_module("t_embedder", CosmosTEmbed(model_channels));
    t_embedding_norm = register_module("t_embedding_norm", RMSNorm(model_channels));
    blocks = register_module("blocks", torch::nn::ModuleList());
    for (int i = 0; i < num_blocks; ++i)
        blocks->push_back(CosmosBlock(model_channels, crossattn_emb_channels,
                                      num_heads, ffn, adaln_lora_dim));
    final_layer = register_module("final_layer",
        CosmosFinalLayer(model_channels, adaln_lora_dim, out_features));
    llm_adapter = register_module("llm_adapter", LLMAdapter(crossattn_emb_channels));
}

// 3-D RoPE (VideoRopePosition3DEmb) for a single frame (T=1). Freq order [t,h,w];
// t angles are 0 (identity) for T=1. Returns duplicated [L, head_dim] cos/sin in fp32.
void AnimaDiTImpl::build_rope(int64_t Hp, int64_t Wp, torch::Device device,
                              torch::Tensor& cos, torch::Tensor& sin) const {
    const int dim = head_dim_;               // 128
    const int dim_h = dim / 6 * 2;           // 42
    const int dim_w = dim_h;                 // 42
    const int dim_t = dim - 2 * dim_h;       // 44
    auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(device);

    auto sp_range = torch::arange(0, dim_h, 2, opts).slice(0, 0, dim_h / 2)
                        .div(static_cast<double>(dim_h));            // [21]
    auto tp_range = torch::arange(0, dim_t, 2, opts).slice(0, 0, dim_t / 2)
                        .div(static_cast<double>(dim_t));            // [22]

    const double h_ntk = std::pow(rope_h_ratio_, static_cast<double>(dim_h) / (dim_h - 2));
    const double w_ntk = std::pow(rope_w_ratio_, static_cast<double>(dim_w) / (dim_w - 2));
    const double h_theta = 10000.0 * h_ntk;
    const double w_theta = 10000.0 * w_ntk;
    // t_theta = 10000 * (1.0 ** ...) = 10000; t angles are 0 for T=1 anyway.

    auto h_freqs = torch::pow(h_theta, sp_range).reciprocal();       // [21]
    auto w_freqs = torch::pow(w_theta, sp_range).reciprocal();       // [21]

    auto h_pos = torch::arange(Hp, opts);
    auto w_pos = torch::arange(Wp, opts);
    auto h_ang = h_pos.unsqueeze(1) * h_freqs.unsqueeze(0);          // [Hp, 21]
    auto w_ang = w_pos.unsqueeze(1) * w_freqs.unsqueeze(0);          // [Wp, 21]

    auto tt = torch::zeros({Hp, Wp, dim_t / 2}, opts);              // t=0 -> 0
    auto hh = h_ang.unsqueeze(1).expand({Hp, Wp, dim_h / 2});
    auto ww = w_ang.unsqueeze(0).expand({Hp, Wp, dim_w / 2});
    auto ang = torch::cat({tt, hh, ww}, -1).reshape({Hp * Wp, dim / 2});   // [L, 64], order [t,h,w]
    auto emb = torch::cat({ang, ang}, -1);                          // [L, 128] duplicated
    cos = torch::cos(emb).to(torch::kFloat32);
    sin = torch::sin(emb).to(torch::kFloat32);
}

torch::Tensor AnimaDiTImpl::compute_context(const torch::Tensor& qwen_hidden,
                                            const torch::Tensor& t5_ids,
                                            const torch::Tensor& t5_weights) {
    // Just the in-DiT adapter (Qwen hidden + T5 ids → cross-attn context), matching the
    // forward() path below. Used to pre-build per-region contexts for regional attn mode.
    const auto cdt = final_layer->linear->weight.scalar_type();
    return llm_adapter->forward(qwen_hidden.to(cdt), t5_ids,
                                t5_weights.defined() ? t5_weights : torch::Tensor{});
}

torch::Tensor AnimaDiTImpl::forward(const torch::Tensor& x,
                                    const torch::Tensor& sigma,
                                    const torch::Tensor& qwen_hidden,
                                    const torch::Tensor& t5_ids,
                                    const torch::Tensor& t5_weights) {
    // Convenience overload: build the context, then run the shared body. compute_context()
    // is byte-identical to the adapter call this used to make inline, so callers that
    // precompute their context via compute_context() get exactly the same result.
    return forward_with_context(x, sigma,
                                compute_context(qwen_hidden, t5_ids, t5_weights));
}

void AnimaDiTImpl::set_streaming_source(std::shared_ptr<const Weights> host,
    torch::Device device, c10::ScalarType dtype, std::string tenant) {
    stream_host_ = std::move(host);
    stream_device_ = device;
    stream_dtype_ = dtype;
    stream_tenant_ = std::move(tenant);
}

void AnimaDiTImpl::begin_stream_session() {
    if (!stream_host_ || streamed_blocks_)
        throw std::logic_error("Anima streaming session requires an idle prepared representation");
    std::vector<StreamedBlockSequence::Block> sequence;
    for (std::size_t index = 0; index < blocks->size(); ++index)
        sequence.push_back({"blocks." + std::to_string(index) + ".", blocks->ptr(index), {}, {}, {}});
    streamed_blocks_ = std::make_unique<StreamedBlockSequence>(stream_host_, stream_device_,
        stream_dtype_, stream_tenant_, std::move(sequence));
}

torch::Tensor AnimaDiTImpl::forward_with_context(const torch::Tensor& x,
                                                 const torch::Tensor& sigma,
                                                 const torch::Tensor& context) {
    const auto device = x.device();
    if (stream_host_ && !streamed_blocks_)
        throw std::logic_error("streamed Anima forward has no execution session");
    if (device.is_meta()) ++metadata_forward_count;
    const int64_t B = x.size(0), H = x.size(2), W = x.size(3);
    const auto cdt = final_layer->linear->weight.scalar_type();

    // patchify: [B,16,H,W] -> [B,17,1,H,W] (concat padding-mask channel) -> tokens
    auto x5 = x.unsqueeze(2);                                        // [B,16,1,H,W]
    if (concat_padding_mask_) {
        auto mask = torch::zeros({B, 1, 1, H, W}, x5.options());
        x5 = torch::cat({x5, mask}, 1);                             // [B,17,1,H,W]
    }
    x5 = x5.to(cdt);
    int64_t Hp = 0, Wp = 0;
    auto tokens = x_embedder->forward(x5, Hp, Wp);                  // [B, Hp*Wp, D]
    // Publish the true patch grid so regional attn resizes its masks to this exact [Hp, Wp]
    // (a non-square grid can't be recovered from the scalar seq_len). No-op when not regional.
    if (auto* rs = foxburrow::current_regional_state()) rs->set_grid(Hp, Wp);

    // timestep embedding (fed sigma directly): normed sincos + adaLN-LoRA
    auto sincos = sinusoidal_timestep_embedding(sigma, model_channels_).to(cdt);   // [B, D]
    auto emb = t_embedding_norm->forward(sincos).unsqueeze(1);      // [B,1,D]
    auto adaln_lora = t_embedder->forward(sincos).unsqueeze(1);     // [B,1,3D]

    // 3-D RoPE tables for the latent grid
    torch::Tensor rc, rs;
    build_rope(Hp, Wp, device, rc, rs);                            // [L, head_dim] fp32

    const int64_t n_blocks = static_cast<int64_t>(blocks->size());
    const auto forward_blocks = [&](std::size_t begin, std::size_t end) {
        const auto forward = [&](std::size_t index) {
            const auto block = blocks->ptr<CosmosBlockImpl>(index);
            // A training step whose plan checkpoints its blocks keeps only each
            // block's input alive and re-runs the block during backward. The
            // context is an input of every block too: it carries a gradient
            // when the request trains the LLM adapter that produced it.
            if (train::CheckpointingScope::applies(index) && at::GradMode::is_enabled()) {
                tokens = train::checkpoint_block("anima_block", *block, {tokens, context},
                    [block, emb, adaln_lora, rc, rs](const std::vector<at::Tensor>& inputs) {
                        return block->forward(inputs[0], emb, adaln_lora, inputs[1], rc, rs);
                    });
                return;
            }
            tokens = block->forward(tokens, emb, adaln_lora, context, rc, rs);
        };
        if (streamed_blocks_) streamed_blocks_->run(begin, end, forward);
        else for (std::size_t index = begin; index < end; ++index) forward(index);
    };
    auto* fb = foxburrow::current_fbcache();
    if (fb && fb->active && n_blocks > 1) {
        // First-Block-Cache: run block 0, then decide from its residual whether the rest of the
        // stack will change enough to be worth recomputing. On a skip, reuse the cached blocks-1..N
        // contribution; the block-0 output still evolves every step, so the reused image keeps moving.
        auto in0 = tokens;
        forward_blocks(0, 1);
        auto first_residual = tokens - in0;         // block-0 residual (change indicator)
        auto after0 = tokens;
        const bool skip = fb->decide_skip(first_residual);
        if (skip) {
            // TaylorSeer: forecast the rest-of-stack residual at this step from recent computed
            // steps (order 0 = freeze = plain FBCache). Tracks the trajectory instead of holding.
            tokens = after0 + fb->cur().forecast(fb->step, fb->taylor_order);
        } else {
            forward_blocks(1, n_blocks);
            fb->cur().push_computed(tokens - after0, fb->step, fb->taylor_order);   // record blocks-1..N-1 contribution
        }
    } else {
        forward_blocks(0, n_blocks);
    }

    auto out = final_layer->forward(tokens, emb, adaln_lora);       // [B, L, 64]

    // unpatchify: [B, Hp*Wp, (p1 p2 t C)] -> [B, C, H, W]
    const int64_t ps = patch_spatial_;
    auto v = out.view({B, Hp, Wp, ps, ps, 1, static_cast<int64_t>(out_channels_)});
    // -> [B, C, t, Hp, p1, Wp, p2]
    v = v.permute({0, 6, 5, 1, 3, 2, 4}).contiguous();
    v = v.reshape({B, static_cast<int64_t>(out_channels_), H, W});
    return v.to(torch::kFloat32);
}

namespace {
// L1: RAM calibration store: (payload | arch) → per-layer activation scales. Survives
// DiT eviction/reload (a re-loaded fp8 DiT reuses its scales, no re-calibration); keyed by arch
// so the 4070S (sm_89) and 5080 (sm_120) instances never cross-use scales.
//
// L2 is now the SAME ON-DISK CACHE SDXL USES. RAM alone meant anima recalibrated on
// every daemon start -- 1024 forwards on the dynamic path, which is measurably slower
// than steady state -- and threw the result away again at shutdown. SDXL has persisted
// its scales since the fp8calib cache landed; anima simply never got wired to it.
std::mutex& fp8_calib_mu() { static std::mutex m; return m; }
std::unordered_map<std::string, std::vector<float>>& fp8_calib_store() {
    static std::unordered_map<std::string, std::vector<float>> s; return s;
}
std::string fp8_calib_key(const std::string& payload, int arch) {
    return payload + "|" + std::to_string(arch);
}

// The promotion policy that OWNS a set of scales. Deliberately NOT the headroom and NOT
// the dynamic flag: headroom is applied at USE and never baked into the stored value, so
// keying on it would discard every calibration on the fleet for a change that cannot
// alter one of them; and with dynamic on, no calibration is read at all. Only the two
// settings that change WHICH layers are promoted and HOW they are scaled belong here.
std::string anima_calib_policy(const foxburrow::AnimaTuning& t) {
    return std::string("pc=") + (t.fp8_per_channel ? "1" : "0")
         + ",ffn=" + (t.fp8_protect_ffn_down ? "1" : "0");
}

// Structural names for the promoted set, in fp8_layers() ORDER. The digest they produce
// is what stops a cached vector being applied off-by-one to a different layer set --
// flipping fp8_protect_ffn_down changes both the count and these names, so it lands on a
// different file instead of silently misaligning by one projection per block.
std::vector<std::string> anima_layer_names(int n_blocks, bool protect_down) {
    std::vector<std::string> v;
    v.reserve(static_cast<std::size_t>(n_blocks) * 8);
    for (int i = 0; i < n_blocks; ++i) {
        const std::string b = "blk" + std::to_string(i) + ".";
        v.push_back(b + "self_attn.q_proj");
        v.push_back(b + "self_attn.k_proj");
        v.push_back(b + "self_attn.v_proj");
        v.push_back(b + "self_attn.out_proj");
        v.push_back(b + "cross_attn.q_proj");
        v.push_back(b + "cross_attn.out_proj");
        v.push_back(b + "mlp.layer1");
        if (!protect_down) v.push_back(b + "mlp.layer2");
    }
    return v;
}
}  // namespace

// THE QUANTISED SET. Order matters and must be STABLE: quantize_fp8 and
// finalize_fp8_calibration index the RAM calibration vector by position in this list, and
// the store is only reused when its length still matches (so flipping
// fp8_protect_ffn_down correctly invalidates a cached calibration rather than
// misapplying it off-by-one).
std::vector<foxburrow::nn::LinearImpl*> AnimaDiTImpl::fp8_layers(bool protect_down) {
    // mlp.layer2 is the FFN DOWN-projection (ffn -> dim). Published post-training W8A8
    // recipes for diffusion transformers rank the down-projections as the dominant
    // high-fragility layer class -- they see the widest activation distributions in the
    // block, so they are where 8-bit hurts first. Holding them in bf16 costs ~12% of the
    // fp8 weight saving and removes the layer most likely to be the one degrading output.
    std::vector<foxburrow::nn::LinearImpl*> v;
    v.reserve(static_cast<size_t>(blocks->size()) * 8);
    for (int64_t i = 0; i < static_cast<int64_t>(blocks->size()); ++i) {
        auto blk = blocks->ptr<CosmosBlockImpl>(i);
        v.push_back(blk->self_attn->q_proj.get());
        v.push_back(blk->self_attn->k_proj.get());
        v.push_back(blk->self_attn->v_proj.get());
        v.push_back(blk->self_attn->out_proj.get());
        v.push_back(blk->cross_attn->q_proj.get());   // cross Q + out run on image tokens (large M)
        v.push_back(blk->cross_attn->out_proj.get()); // cross K,V are small-M context → left bf16
        v.push_back(blk->mlp->layer1.get());
        if (!protect_down) v.push_back(blk->mlp->layer2.get());
    }
    return v;
}

void AnimaDiTImpl::quantize_fp8(const std::string& payload, int arch) {
    fp8_active_  = true;
    fp8_payload_ = payload;
    fp8_arch_    = arch;
    // BY VALUE, not by reference. Settings reload live, and every later read in
    // this function -- the layer list, the policy fingerprint, the layout digest
    // -- has to describe the same configuration or the cache key describes a
    // model that was never quantised.
    const auto at_ = foxburrow::runtime_tuning().anima;
    fp8_pol_protect_ffn_down_ = at_.fp8_protect_ffn_down;   // snapshot for finalize_fp8_calibration
    fp8_pol_per_channel_      = at_.fp8_per_channel;
    auto layers = fp8_layers(at_.fp8_protect_ffn_down);
    std::vector<float> scales;
    {
        std::lock_guard<std::mutex> lk(fp8_calib_mu());
        auto it = fp8_calib_store().find(fp8_calib_key(payload, arch));
        if (it != fp8_calib_store().end() && it->second.size() == layers.size())
            scales = it->second;
    }
    // L2: the on-disk cache, so a restart does not throw the calibration away.
    // Only consulted on a RAM miss, and a hit repopulates RAM so the next reload of
    // this DiT costs nothing at all. calib_load re-checks count, arch, layout and
    // rejects any file holding an unusable scale, so a bad entry recalibrates rather
    // than poisoning the model.
    if (scales.empty() && !at_.fp8_dynamic_act && !payload.empty()) {
        const auto names = anima_layer_names(static_cast<int>(blocks->size()),
                                             at_.fp8_protect_ffn_down);
        const foxburrow::fp8::CalibId id{payload, /*variant=*/"", arch,
                                         anima_calib_policy(at_)};
        if (auto got = foxburrow::fp8::calib_load(
                id, foxburrow::fp8::layout_digest_of(names), layers.size())) {
            scales = std::move(*got);
            std::lock_guard<std::mutex> lk(fp8_calib_mu());
            fp8_calib_store()[fp8_calib_key(payload, arch)] = scales;
            spdlog::info("[anima] fp8 calibration restored from DISK ({} layers, "
                         "arch sm_{}) — no calibration pass", scales.size(), arch);
        }
    }
    // DYNAMIC activation scaling makes the whole calibration apparatus moot: there is no
    // frozen number to reuse, so nothing to preload and nothing to freeze. Skip the RAM
    // store entirely rather than maintain a value no forward will read.
    const bool have = !at_.fp8_dynamic_act && !scales.empty();
    for (size_t i = 0; i < layers.size(); ++i) {
        if (have) layers[i]->set_fp8_act_scale(scales[i]);   // preload → skip calibration
        layers[i]->set_fp8_act_headroom(at_.fp8_act_headroom);
        layers[i]->set_fp8_calib_forwards(at_.fp8_calib_forwards);
        layers[i]->quantize_to_fp8(at_.fp8_per_channel);     // weight→fp8 (calibrating iff no preload)
        if (at_.fp8_dynamic_act) layers[i]->set_fp8_dynamic_act(true);
    }
    fp8_needs_calib_ = !at_.fp8_dynamic_act && !have;
    spdlog::info("[anima] fp8 promoted {} projections (arch sm_{}) — {} weight scales, "
                 "FFN down-proj {}, activation scale {} — {}",
                 layers.size(), arch,
                 at_.fp8_per_channel ? "PER-CHANNEL" : "per-tensor",
                 at_.fp8_protect_ffn_down ? "PROTECTED (bf16)" : "quantised",
                 at_.fp8_dynamic_act ? "DYNAMIC (per call)" : "frozen + headroom",
                 at_.fp8_dynamic_act ? "no calibration needed"
                                     : (have ? "reused RAM calibration"
                                             : "calibrating on first gen"));
}

void AnimaDiTImpl::finalize_fp8_calibration() {
    if (!fp8_active_ || !fp8_needs_calib_) return;
    // The policy THIS instance was quantised under (snapshotted in
    // quantize_fp8), not runtime_tuning() again: a live reload between the two
    // would have this function saving N scales under a digest naming a
    // different N.
    auto layers = fp8_layers(fp8_pol_protect_ffn_down_);
    std::vector<float> scales; scales.reserve(layers.size());
    for (auto* l : layers) scales.push_back(l->finalize_fp8_calibration());
    {
        std::lock_guard<std::mutex> lk(fp8_calib_mu());
        fp8_calib_store()[fp8_calib_key(fp8_payload_, fp8_arch_)] = scales;
    }
    // AND TO DISK, so the next daemon start does not pay for this again. calib_save
    // refuses to write a set containing an unusable scale, so a bad calibration stays
    // a one-run problem instead of becoming a permanent, restart-surviving one.
    if (!fp8_payload_.empty()) {
        const auto names = anima_layer_names(static_cast<int>(blocks->size()),
                                             fp8_pol_protect_ffn_down_);
        foxburrow::AnimaTuning pol{};   // only the two policy fields feed the fingerprint
        pol.fp8_per_channel      = fp8_pol_per_channel_;
        pol.fp8_protect_ffn_down = fp8_pol_protect_ffn_down_;
        const foxburrow::fp8::CalibId id{fp8_payload_, /*variant=*/"", fp8_arch_,
                                         anima_calib_policy(pol)};
        foxburrow::fp8::calib_save(id, foxburrow::fp8::layout_digest_of(names), scales);
    }
    fp8_needs_calib_ = false;
    spdlog::info("[anima] fp8 calibration frozen + persisted (RAM + disk) "
                 "({} layers, arch sm_{})", scales.size(), fp8_arch_);
}

}  // namespace foxburrow
