#include "foxburrow/anima_fused.hpp"
#include "foxburrow/attention_plan.hpp"
#include <ATen/cuda/CUDAContext.h>   // getCurrentCUDAStream — lane sync, not device sync
#include "foxburrow/unet.hpp"
#include "foxburrow/block_prefetcher.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/stage_resource_plan.hpp"
#include <atomic>

#include "foxburrow/fp8_quant.hpp"   // nan_flag_first — upstream NaN bisect
#include "foxburrow/fused_norm.hpp"
#include "foxburrow/kernel_tuning.hpp"

#include "foxburrow/dit_common.hpp"

#include "foxburrow/regional.hpp"
#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/sage_attention.hpp"
#include "foxburrow/state_dict_loader.hpp"
#include "foxburrow/weights.hpp"
#include "foxburrow/train_autograd.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <chrono>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace foxburrow {


namespace {

constexpr int kModelChannels      = 320;
constexpr int kInChannels         = 4;
constexpr int kOutChannels        = 4;
constexpr int kNumResBlocks       = 2;
constexpr int kNumHeadChannels    = 64;
constexpr int kContextDim         = 2048;
constexpr int kAdmInChannels      = 2816;
constexpr int kGroupNormGroups    = 32;
constexpr double kGroupNormEps    = 1e-5;

// Per-stage (level) channel multipliers and transformer depths.
const std::vector<int> kChannelMult{1, 2, 4};
const std::vector<int> kTransformerDepth{0, 2, 10};   // level 0 has no attention

foxburrow::nn::GroupNorm make_gn(int channels) {
    return foxburrow::nn::GroupNorm(kGroupNormGroups, channels, kGroupNormEps, /*affine=*/true);
}

foxburrow::nn::Conv2d make_conv3x3(int in_ch, int out_ch) {
    return foxburrow::nn::Conv2d(in_ch, out_ch, /*kernel=*/3, /*stride=*/1, /*padding=*/1);
}

foxburrow::nn::Linear make_linear(int in_features, int out_features, bool bias = true) {
    return foxburrow::nn::Linear(in_features, out_features, bias);
}

// Linear without bias — used inside CrossAttention's q/k/v projections.
foxburrow::nn::Linear make_linear_no_bias(int in_features, int out_features) {
    return make_linear(in_features, out_features, /*bias=*/false);
}

// SequentialImpl subclass with a concrete (non-templated) forward, so it
// can be stored inside another torch::nn::Sequential. See the static_assert
// in libtorch's container/any.h for the reasoning, and torchvision's
// mnasnet.cpp for the original pattern.
struct LabelEmbInnerImpl : torch::nn::SequentialImpl {
    using SequentialImpl::SequentialImpl;
    torch::Tensor forward(torch::Tensor x) {
        return SequentialImpl::forward(std::move(x));
    }
};
TORCH_MODULE(LabelEmbInner);

// ---------- ResBlock (model_channels-conditioned via timestep emb) ----------

struct ResBlockImpl : torch::nn::Module {
    ResBlockImpl(int in_ch, int out_ch, int emb_ch);
    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& emb);

    torch::nn::Sequential in_layers{nullptr};      // [GN, SiLU, Conv3x3]
    torch::nn::Sequential emb_layers{nullptr};     // [SiLU, Linear]
    torch::nn::Sequential out_layers{nullptr};     // [GN, SiLU, Identity (Dropout placeholder), Conv3x3]
    foxburrow::nn::Conv2d skip_connection{nullptr};    // present only if in != out
    bool has_skip_;
};
TORCH_MODULE(ResBlock);

ResBlockImpl::ResBlockImpl(int in_ch, int out_ch, int emb_ch) : has_skip_(in_ch != out_ch) {
    in_layers = register_module("in_layers", torch::nn::Sequential(
        make_gn(in_ch),                    // .0
        torch::nn::SiLU(),                 // .1
        make_conv3x3(in_ch, out_ch)        // .2
    ));
    emb_layers = register_module("emb_layers", torch::nn::Sequential(
        torch::nn::SiLU(),                 // .0
        make_linear(emb_ch, out_ch)        // .1
    ));
    // Match ldm: out_layers = [GN, SiLU, Dropout, Conv3x3]. Dropout has no params.
    out_layers = register_module("out_layers", torch::nn::Sequential(
        make_gn(out_ch),                   // .0
        torch::nn::SiLU(),                 // .1
        torch::nn::Dropout(0.0),           // .2 (no params)
        make_conv3x3(out_ch, out_ch)       // .3
    ));
    if (has_skip_) {
        skip_connection = register_module("skip_connection",
            foxburrow::nn::Conv2d(in_ch, out_ch, /*kernel=*/1));
    }
}

torch::Tensor ResBlockImpl::forward(const torch::Tensor& x, const torch::Tensor& emb) {
    auto& norm1 = in_layers->at<nn::GroupNormImpl>(0);
    auto& conv1 = in_layers->at<nn::Conv2dImpl>(2);
    auto& norm2 = out_layers->at<nn::GroupNormImpl>(0);
    auto& conv2 = out_layers->at<nn::Conv2dImpl>(3);
    // [sdxl] fp8_conv: GroupNorm+SiLU writes e4m3 (or s8) straight into the convolution, and the
    // second convolution adds the skip in its epilogue (in fp32, rounded once: the bytes
    // of the separate fp16 add).
    const auto fp8 = [](nn::GroupNormImpl& norm, nn::Conv2dImpl& conv, const torch::Tensor& input) {
        return conv.fp8_forward_eligible(input) && norm.uses_nhwc(input);
    };
    // [sdxl] fp8_conv_probe (diagnostic): the same input through the fp16 path -- the norm in
    // fp16, the convolution on its 8-bit weight expanded to fp16 -- so the difference is the
    // activation's quantisation, the kernel's accumulation and the expanded weight's fp16
    // rounding; conv2's reference adds the skip in fp16 as the epilogue does, so the skip's
    // rounding is not counted. With the activation's range. Every tenth call of each
    // convolution is logged (ids by module address: not stable across reloads; test only).
    const auto probe = [&](int which, nn::GroupNormImpl& norm, nn::Conv2dImpl& conv, const torch::Tensor& input,
                           const torch::Tensor& got, const torch::Tensor& scale, const torch::Tensor& skip) {
        if (!runtime_tuning().sdxl.fp8_conv_probe) return;
        // (The metadata replay runs the reference too, so the stage plan declares its
        // convolutions and storage; it logs nothing.)
        int call = 0, id = 0;
        if (!input.is_meta()) {
            static std::mutex mu;
            static std::map<const void*, int> calls, ids;
            std::lock_guard lock(mu);
            call = calls[&conv]++;
            id = ids.emplace(&conv, static_cast<int>(ids.size())).first->second;
            if (call % 10) return;
        }
        torch::NoGradGuard no_grad;
        const auto activation_device = norm.forward_silu(input);
        // (at::conv2d on the expanded weight, not conv.forward: that path's once-only
        // fallback warning is for real fallbacks.)
        const auto reference_device = at::conv2d(activation_device, conv.fp8_dense_weight(input.scalar_type()),
                                                 conv.bias, {conv.stride_, conv.stride_},
                                                 {conv.padding_, conv.padding_});
        if (input.is_meta()) return;
        // (The statistics on the host: no device storage the plan did not declare.)
        const auto activation = activation_device.to(torch::kCPU).to(torch::kFloat);
        auto reference = reference_device.to(torch::kCPU).to(torch::kFloat);
        const auto magnitude = reference.abs();
        auto produced = got.to(torch::kCPU).to(torch::kFloat);
        if (skip.defined())   // (fp16 conv + fp16 skip, summed and rounded once, as the epilogue does)
            reference = (reference + skip.to(torch::kCPU).to(torch::kFloat)).to(torch::kHalf).to(torch::kFloat);
        const auto diff = (produced - reference).abs();
        // The activation: its bound (the tensor's quantisation range), its rms, and the
        // median over channels of each channel's own largest magnitude.
        const float top = conv.fp8_int8() ? 127.0f : 448.0f;
        const auto per_channel = activation.abs().amax({0, 2, 3});
        spdlog::info("[fp8-conv-probe] conv{} id={} call={} {}->{} {}x{}x{} rel_mean={:.4f} rel_max={:.4f} "
                     "act_bound={:.3f} act_rms={:.4f} act_chan_max_median={:.3f}",
                     which, id, call, conv.in_channels_, conv.out_channels_, input.size(0), input.size(2),
                     input.size(3), (diff.mean() / magnitude.mean()).item<float>(),
                     (diff.max() / magnitude.max()).item<float>(), scale.item<float>() * top,
                     activation.pow(2).mean().sqrt().item<float>(), per_channel.median().item<float>());
    };
    torch::Tensor h;
    auto e = emb_layers->forward(emb);                 // [B, out_ch]
    if (fp8(norm1, conv1, x)) {
        const auto [values, scale] = norm1.forward_silu_fp8(x, conv1.fp8_int8());
        // The time embedding rides in the epilogue as a per-sample residual (the same bytes
        // as the separate fp16 broadcast add) where its form allows.
        const bool fold = e.dim() == 2 && e.scalar_type() == at::kHalf && e.size(0) == x.size(0)
            && e.size(1) == conv1.out_channels_ && e.is_contiguous() && !runtime_tuning().sdxl.fp8_conv_probe
            && (e.is_meta() || reinterpret_cast<std::uintptr_t>(e.const_data_ptr()) % 16 == 0);
        h = conv1.forward_fp8(values, scale, fold ? e : torch::Tensor{});
        probe(1, norm1, conv1, x, h, scale, {});
        if (!fold) h = h + e.unsqueeze(-1).unsqueeze(-1);
    } else {
        h = conv1.forward(norm1.forward_silu(x));
        h = h + e.unsqueeze(-1).unsqueeze(-1);         // broadcast over spatial
    }
    // The registered dropout has probability zero during inference.
    if (fp8(norm2, conv2, h) && x.scalar_type() == at::kHalf) {
        const auto skip = (has_skip_ ? skip_connection->forward(x) : x).contiguous(at::MemoryFormat::ChannelsLast);
        const auto [values, scale] = norm2.forward_silu_fp8(h, conv2.fp8_int8());
        auto out = conv2.forward_fp8(values, scale, skip);
        probe(2, norm2, conv2, h, out, scale, skip);
        return out;
    }
    h = conv2.forward(norm2.forward_silu(h));
    if (has_skip_) return skip_connection->forward(x) + h;
    return x + h;
}

// ---------- CrossAttention (used as self-attn when context is null, cross-attn otherwise) ----------

// [sdxl] fp8_conv_probe for the linears' inputs (defined with BasicTransformerBlock).
void probe_linear_input(const char* site, const torch::Tensor& activation);

struct CrossAttentionImpl : torch::nn::Module {
    CrossAttentionImpl(int query_dim, int context_dim, int num_heads, int head_dim);
    // context: empty optional treats as self-attn (kv from x). residual, when defined, is
    // added to to_out's result (the block's skip; LinearImpl::forward_fused).
    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& context, const torch::Tensor& residual = {});
    // forward with x already quantised by its producer (LayerNormImpl::forward_fp8): the
    // standard path only -- where takes_quantized holds.
    bool takes_quantized(const torch::Tensor& context) const;
    torch::Tensor forward_quantized(const foxburrow::nn::LinearImpl::QuantAct& qx, const torch::Tensor& context,
                                    const torch::Tensor& residual);
    // The attention after the projections, and to_out (with the skip).
    torch::Tensor attend_(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v, int64_t B,
                          int64_t Tq, bool cross, const torch::Tensor& residual);

    // Per-region attention for a single CFG half. Returns pre-to_out output
    // [1, seq_len, inner_dim] composited across regions via the spatial
    // mask cached on `state`. Caller wraps with to_out (the Linear in
    // to_out is shared between the regional and standard paths, so the
    // batched-CFG variant defers to_out until after concat).
    torch::Tensor forward_regional_single_(
        const torch::Tensor& x,
        const torch::Tensor& region_embeds,
        RegionalAttnState* state);

    foxburrow::nn::Linear to_q{nullptr};
    foxburrow::nn::Linear to_k{nullptr};
    foxburrow::nn::Linear to_v{nullptr};
    torch::nn::Sequential to_out{nullptr};   // [Linear(bias), Dropout(no params)]

    int num_heads_;
    int head_dim_;
};
TORCH_MODULE(CrossAttention);

CrossAttentionImpl::CrossAttentionImpl(int query_dim, int context_dim, int num_heads, int head_dim)
    : num_heads_(num_heads), head_dim_(head_dim)
{
    const int inner = num_heads * head_dim;
    to_q = register_module("to_q", make_linear_no_bias(query_dim, inner));
    to_k = register_module("to_k", make_linear_no_bias(context_dim, inner));
    to_v = register_module("to_v", make_linear_no_bias(context_dim, inner));
    to_out = register_module("to_out", torch::nn::Sequential(
        make_linear(inner, query_dim, /*bias=*/true),   // .0
        torch::nn::Dropout(0.0)                          // .1
    ));
}

// Helper for the regional cross-attention path. `x` is [1, seq_len, inner]
// from the UNet (Q source) and `region_embeds` is [N, 77, embed_dim] (K/V).
// We expand Q for N regions, run batched SDPA, and composite with the
// spatially-resized region masks. Returns [1, seq_len, inner] (pre-to_out).
torch::Tensor CrossAttentionImpl::forward_regional_single_(
    const torch::Tensor& x,
    const torch::Tensor& region_embeds,
    RegionalAttnState* state)
{
    const auto seq_len = x.size(1);
    const auto inner   = x.size(2);
    const auto N       = region_embeds.size(0);
    const auto H       = num_heads_;
    const auto D       = head_dim_;
    TORCH_CHECK(inner == H * D,
                "CrossAttention: inner_dim mismatch (", inner, " vs ", H * D, ")");

    // Q once: every region attends from the same UNet features.
    const auto q = to_q->forward(x).view({1, seq_len, H, D}).transpose(1, 2);     // [1, H, seq, D]

    // K/V from per-region text embeddings (N x 77 rows: small).
    const auto k = to_k->forward(region_embeds).view({N, -1, H, D}).transpose(1, 2);   // [N, H, 77, D]
    const auto v = to_v->forward(region_embeds).view({N, -1, H, D}).transpose(1, 2);

    // Spatial masks at this query grid (mask: [N,1,lh,lw], lh*lw == seq_len).
    const auto mask = state->mask_for_seq_len(seq_len).reshape({N, seq_len, 1});

    // ONE REGION AT A TIME, summed as it goes.
    //
    // The regions were attended as one batch: the query copied N times, an
    // [N, H, seq, D] result, its merged copy and its masked copy, all alive
    // together. Every one of those is N times the size of anything else the
    // UNet allocates at that grid, and at a 2048 hires pass (seq 16384) three
    // regions put some 335 MiB on the denoise stage's plan -- the difference
    // between a plan that a 12 GB card admits and one that no card on maltose
    // ever did (jobs 34483739.., 2026-11-17: the stage waited until cancelled).
    // Nothing needs the regions side by side: each one's attention reads only
    // its own K/V, and the composite is a sum over regions.
    //
    // The same arithmetic as regional_composite: each region's masked output is
    // formed at the working precision, the sum over regions is carried in fp32
    // in region order, and it is rounded once at the end. (Byte for byte what
    // the batched reduction gave for up to four regions, which is as many
    // partial sums as that kernel keeps; from five up it may have added them
    // in another order, and the last bit of the sum can differ from it.)
    // ADDBASE is applied by the caller (forward), which owns the base K/V, so no base here.
    torch::Tensor sum;
    for (int64_t region = 0; region < N; ++region) {
        auto attn = foxburrow::managed_attention(
            q, k.narrow(0, region, 1), v.narrow(0, region, 1),
            /*attn_mask=*/{}, /*dropout_p=*/0.0, /*is_causal=*/false);
        // [1, H, seq, D] → [1, seq, H*D]
        attn = attn.transpose(1, 2).contiguous().view({1, seq_len, inner});
        const auto masked = (attn * mask.narrow(0, region, 1).to(attn.dtype())).to(torch::kFloat);
        if (region == 0) sum = masked;
        else sum += masked;
    }
    return sum.to(x.scalar_type());
}

torch::Tensor CrossAttentionImpl::forward(const torch::Tensor& x, const torch::Tensor& context,
                                          const torch::Tensor& residual) {
    // The regional paths keep to_out and the skip as separate operations.
    const auto with_residual = [&](torch::Tensor out) { return residual.defined() ? residual + out : out; };
    // Regional cross-attention only kicks in when (a) we're a cross-attn
    // call (context provided), (b) regional state is set up by the
    // pipeline. Self-attn (context empty) always falls through.
    if (context.defined()) {
        if (auto* state = current_regional_state(); state && state->active) {
            // Batched CFG: [uncond, cond]. Process each half separately.
            // - cond half: regional with state->region_embeds
            // - uncond half: regional with uncond_region_embeds (per-region
            //   negatives), or standard SDPA with uncond_text_embeds
            //   (shared negative)
            const auto B = x.size(0);
            // Run an extra non-regional SDPA on `qsrc` using the base
            // prompt's K/V (state->base_embeds). Returns [1, seq, inner]
            // pre-to_out. Used only when ADDBASE is active.
            auto base_attn_for = [&](const torch::Tensor& qsrc) -> torch::Tensor {
                const auto H = num_heads_;
                const auto D = head_dim_;
                const auto Tq = qsrc.size(1);
                const auto& bex = state->base_embeds;
                const auto Tk = bex.size(1);
                auto q = to_q->forward(qsrc).view({1, Tq, H, D}).transpose(1, 2);
                auto k = to_k->forward(bex).view({1, Tk, H, D}).transpose(1, 2);
                auto v = to_v->forward(bex).view({1, Tk, H, D}).transpose(1, 2);
                auto a = foxburrow::managed_attention(
                    q, k, v, /*attn_mask=*/{}, 0.0, /*is_causal=*/false);
                return a.transpose(1, 2).contiguous().view({1, Tq, H * D});
            };
            if (B == 2) {
                auto uncond_hs = x.slice(0, 0, 1);
                auto cond_hs   = x.slice(0, 1, 2);
                auto cond_out  = forward_regional_single_(cond_hs,
                                                          state->region_embeds,
                                                          state);
                // ADDBASE blend on the cond side only (the uncond side
                // uses the shared negative which the base shouldn't
                // override). One extra SDPA against base_embeds, then
                //   cond_out = cond_out*(1-r) + base_out*r
                if (state->base_embeds.defined() && state->base_ratio > 0.0f) {
                    auto base_out = base_attn_for(cond_hs);
                    const float r = state->base_ratio;
                    cond_out = cond_out * (1.0f - r) + base_out * r;
                }
                torch::Tensor uncond_out;
                if (state->uncond_region_embeds.defined()) {
                    uncond_out = forward_regional_single_(uncond_hs,
                                                          state->uncond_region_embeds,
                                                          state);
                } else {
                    TORCH_CHECK(state->uncond_text_embeds.defined(),
                                "Regional: no uncond text embeds and no uncond region embeds");
                    auto& utx = state->uncond_text_embeds;
                    const auto H = num_heads_;
                    const auto D = head_dim_;
                    const auto Tq = uncond_hs.size(1);
                    const auto Tk = utx.size(1);
                    auto q = to_q->forward(uncond_hs).view({1, Tq, H, D}).transpose(1, 2);
                    auto k = to_k->forward(utx).view({1, Tk, H, D}).transpose(1, 2);
                    auto v = to_v->forward(utx).view({1, Tk, H, D}).transpose(1, 2);
                    auto a = foxburrow::managed_attention(
                        q, k, v, /*attn_mask=*/{}, 0.0, /*is_causal=*/false);
                    uncond_out = a.transpose(1, 2).contiguous()
                                   .view({1, Tq, H * D});
                }
                auto merged = torch::cat({uncond_out, cond_out}, /*dim=*/0);
                return with_residual(to_out->forward(merged));
            }
            // Single-sample fallback (no CFG batching).
            if (B == 1) {
                auto out = forward_regional_single_(x, state->region_embeds, state);
                if (state->base_embeds.defined() && state->base_ratio > 0.0f) {
                    auto base_out = base_attn_for(x);
                    const float r = state->base_ratio;
                    out = out * (1.0f - r) + base_out * r;
                }
                return with_residual(to_out->forward(out));
            }
            // Anything else (B>2) doesn't happen in this pipeline; fall
            // through to the standard path rather than misbehave silently.
        }
    }

    // Standard path (self-attention or non-regional cross-attention).
    const auto ctx = context.defined() ? context : x;
    const auto B = x.size(0);
    const auto Tq = x.size(1);
    const auto Tk = ctx.size(1);
    const auto H = num_heads_;
    const auto D = head_dim_;

    // QUANTISE ONCE, PROJECT THREE TIMES.
    //
    // to_q/to_k/to_v are three GEMMs over at most TWO distinct inputs: in self-attention
    // ctx IS x, so all three read the same tensor; in cross-attention q reads x while
    // k and v both read the context. Letting each layer quantise inside its own forward
    // therefore built two or three BYTE-IDENTICAL fp8 copies per attention block, each
    // from its own kernel launch.
    //
    // That is worth removing because SDXL's fp8 path is launch-bound, not compute-bound:
    // measured 47% mean GPU utilisation (75% peak) against bf16's 65% (100%) -- the card
    // is idle waiting for the CPU to issue work, and a 20-step CFG job issues ~25k linear
    // calls. Sharing the quantised activation deletes one launch per attention block in
    // cross-attention and two in self-attention, without touching the arithmetic: the
    // scale only ever undoes itself inside the GEMM, so any consistent scale is exact
    // (see LinearImpl::QuantAct).
    //
    // Skipped when at-output LoRAs are live -- those add their delta inside
    // LinearImpl::forward, and routing around it would drop them. Baked LoRAs merge into
    // the weights and leave `loras` empty, so they still take the fast path.
    torch::Tensor q, k, v;
    const bool fp8_share = to_q->fp8_ready() && to_k->fp8_ready() && to_v->fp8_ready()
                        // (shared activations are in one format: s8 rows or e4m3)
                        && to_q->fp8_int8() == to_k->fp8_int8() && to_k->fp8_int8() == to_v->fp8_int8()
                        && to_q->loras.empty() && to_k->loras.empty() && to_v->loras.empty()
                        // A training adapter adds its delta inside forward(), like an
                        // at-output record, so an adapted projection takes that branch.
                        && !train::AdapterScope::find(to_q.get())
                        && !train::AdapterScope::find(to_k.get())
                        && !train::AdapterScope::find(to_v.get())
                        // A training step differentiates through every projection,
                        // adapted or not: forward() records the frozen GEMM's backward.
                        && !train::StageThreadAutograd::active();
    if (fp8_share) {
        auto qx = to_q->fp8_prequantize(x);
        // Same storage => same bytes => reuse rather than re-quantise. Self-attention
        // hits this; cross-attention does not and pays one extra quantise for the context.
        const bool same = ctx.is_same(x) || (!ctx.is_meta() && ctx.const_data_ptr() == x.const_data_ptr());
        auto qc = same ? qx : to_k->fp8_prequantize(ctx);
        q = to_q->fp8_gemm_pre(qx).view({B, Tq, H, D}).transpose(1, 2);
        k = to_k->fp8_gemm_pre(qc).view({B, Tk, H, D}).transpose(1, 2);
        v = to_v->fp8_gemm_pre(qc).view({B, Tk, H, D}).transpose(1, 2);
    } else {
        q = to_q->forward(x).view({B, Tq, H, D}).transpose(1, 2);
        k = to_k->forward(ctx).view({B, Tk, H, D}).transpose(1, 2);
        v = to_v->forward(ctx).view({B, Tk, H, D}).transpose(1, 2);
    }
    return attend_(q, k, v, B, Tq, context.defined(), residual);
}

bool CrossAttentionImpl::takes_quantized(const torch::Tensor& context) const {
    // The shared-quantise conditions of forward, with dynamic scales; never under regional
    // prompting (its paths project x more than once, per region).
    if (context.defined())
        if (auto* state = current_regional_state(); state && state->active) return false;
    // (One activation feeds q, k and v in self-attention: one format for all three.)
    return to_q->takes_quantized() && to_k->takes_quantized() && to_v->takes_quantized()
        && to_q->fp8_int8() == to_k->fp8_int8() && to_k->fp8_int8() == to_v->fp8_int8()
        && !train::AdapterScope::find(to_q.get()) && !train::AdapterScope::find(to_k.get())
        && !train::AdapterScope::find(to_v.get()) && !train::StageThreadAutograd::active();
}

torch::Tensor CrossAttentionImpl::forward_quantized(const foxburrow::nn::LinearImpl::QuantAct& qx,
                                                    const torch::Tensor& context, const torch::Tensor& residual) {
    const int64_t B = qx.sizes.at(0), Tq = qx.sizes.at(1), H = num_heads_, D = head_dim_;
    const auto q = to_q->fp8_gemm_pre(qx).view({B, Tq, H, D}).transpose(1, 2);
    torch::Tensor k, v;
    if (!context.defined()) {   // self-attention: k and v from the same quantised x
        k = to_k->fp8_gemm_pre(qx).view({B, Tq, H, D}).transpose(1, 2);
        v = to_v->fp8_gemm_pre(qx).view({B, Tq, H, D}).transpose(1, 2);
    } else {
        const auto qc = to_k->fp8_prequantize(context);
        const auto Tk = context.size(1);
        k = to_k->fp8_gemm_pre(qc).view({B, Tk, H, D}).transpose(1, 2);
        v = to_v->fp8_gemm_pre(qc).view({B, Tk, H, D}).transpose(1, 2);
    }
    return attend_(q, k, v, B, Tq, context.defined(), residual);
}

torch::Tensor CrossAttentionImpl::attend_(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                                          int64_t B, int64_t Tq, bool cross, const torch::Tensor& residual) {
    const auto H = num_heads_;
    const auto D = head_dim_;
    // [sdxl] sage: self-attention on SageAttention2++ where the card has e4m3 tensor cores,
    // as Anima runs it (cosmos_dit.cpp). Never inside a training step: the quantised kernel
    // records no backward. Cross-attention keeps fp16 flash.
    const bool sage = !cross && foxburrow::runtime_tuning().sdxl.sage_enabled
        && !train::StageThreadAutograd::active() && !(at::GradMode::is_enabled() && q.requires_grad())
        && foxburrow::sage_fp8_supported(q.device())
        && (q.scalar_type() == torch::kHalf || q.scalar_type() == torch::kBFloat16) && (D == 64 || D == 128);
    torch::Tensor out;
    if (sage) {
        // Token-major in and out ([B, T, H, D], the projections' own layout): the
        // kernels read by stride, so no transposed copies either way.
        out = foxburrow::sage_attn_fp8_nhd(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                           /*is_causal=*/false)
                  .view({B, Tq, H * D});
    } else {
        out = foxburrow::managed_attention(q, k, v, /*attn_mask=*/{}, /*dropout_p=*/0.0, /*is_causal=*/false);
        out = out.transpose(1, 2).contiguous().view({B, Tq, H * D});
    }
    probe_linear_input(cross ? "attn2->out" : "attn1->out", out);
    // to_out = [Linear, Dropout(0)]: the linear alone, with the skip in its epilogue
    // where the hand-written kernels take it (otherwise linear + add, as before).
    if (residual.defined())
        return to_out[0]->as<foxburrow::nn::LinearImpl>()->forward_fused(out, residual, /*geglu=*/false);
    return to_out->forward(out);
}

// ---------- FeedForward with GEGLU ----------

struct GEGLUImpl : torch::nn::Module {
    GEGLUImpl(int dim_in, int dim_out);
    torch::Tensor forward(const torch::Tensor& x);
    foxburrow::nn::Linear proj{nullptr};
    int dim_out_;
};
TORCH_MODULE(GEGLU);

GEGLUImpl::GEGLUImpl(int dim_in, int dim_out) : dim_out_(dim_out) {
    proj = register_module("proj", make_linear(dim_in, dim_out * 2));
}

torch::Tensor GEGLUImpl::forward(const torch::Tensor& x) {
    // A promoted projection with interleaved rows: the GEGLU in the GEMM's epilogue
    // (LinearImpl::forward_fused), or after it in the uninterleaved order.
    if (proj->geglu_rows_interleaved()) return proj->forward_fused(x, torch::Tensor{}, /*geglu=*/true);
    auto h = proj->forward(x);                         // [..., 2*dim_out]
    // One kernel; a training step records its backward kernel.
    return train::geglu_recorded(h, dim_out_);
}

struct FeedForwardImpl : torch::nn::Module {
    FeedForwardImpl(int dim, int mult = 4);
    // residual, when defined, is added to the down projection's result (the block's skip).
    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& residual = {});
    // forward with x already quantised by its producer (LayerNormImpl::forward_fp8) -- where
    // takes_quantized holds -- and the skip in the down projection.
    bool takes_quantized();
    // Whether the GEGLU projection's weight is s8 (its input must be s8 rows).
    bool proj_int8() { return net[0]->as<GEGLUImpl>()->proj->fp8_int8(); }
    torch::Tensor forward_quantized(const foxburrow::nn::LinearImpl::QuantAct& qx, const torch::Tensor& residual);
    torch::nn::Sequential net{nullptr};
};
TORCH_MODULE(FeedForward);

FeedForwardImpl::FeedForwardImpl(int dim, int mult) {
    const int inner = dim * mult;
    net = register_module("net", torch::nn::Sequential(
        GEGLU(dim, inner),                 // .0
        torch::nn::Dropout(0.0),           // .1
        make_linear(inner, dim)            // .2
    ));
}

torch::Tensor FeedForwardImpl::forward(const torch::Tensor& x, const torch::Tensor& residual) {
    if (!residual.defined()) return net->forward(x);
    // net = [GEGLU, Dropout(0), Linear]: the down projection takes the skip in its epilogue,
    // and quantises its input with the |max| the GEGLU epilogue found (when it ran there).
    auto& geglu = *net[0]->as<GEGLUImpl>();
    auto& down = *net[2]->as<foxburrow::nn::LinearImpl>();
    at::Tensor hidden_amax;
    // (Only when the down projection would use it: its fused, dynamic-scale path.)
    const auto hidden = geglu.proj->geglu_rows_interleaved()
        ? geglu.proj->forward_fused(x, torch::Tensor{}, /*geglu=*/true,
                                    // (the hidden activation's dtype: x's, or bf16 for fp32 x)
                                    down.takes_input_amax(x.scalar_type() == at::kHalf ? at::kHalf : at::kBFloat16)
                                        ? &hidden_amax : nullptr)
        : geglu.forward(x);
    probe_linear_input("geglu->ff_down", hidden);
    return down.forward_fused(hidden, residual, /*geglu=*/false, nullptr, hidden_amax);
}

bool FeedForwardImpl::takes_quantized() {
    const auto& proj = *net[0]->as<GEGLUImpl>()->proj;
    return proj.geglu_rows_interleaved() && proj.takes_quantized()
        && !train::AdapterScope::find(&proj) && !train::StageThreadAutograd::active();
}

torch::Tensor FeedForwardImpl::forward_quantized(const foxburrow::nn::LinearImpl::QuantAct& qx,
                                                 const torch::Tensor& residual) {
    auto& proj = *net[0]->as<GEGLUImpl>()->proj;
    auto& down = *net[2]->as<foxburrow::nn::LinearImpl>();
    at::Tensor hidden_amax;
    const auto hidden = proj.forward_quantized(qx, torch::Tensor{}, /*geglu=*/true,
                                               down.takes_input_amax(at::kHalf) ? &hidden_amax : nullptr);
    return down.forward_fused(hidden, residual, /*geglu=*/false, nullptr, hidden_amax);
}

// ---------- BasicTransformerBlock (self-attn → cross-attn → FFN, all with norms) ----------

struct BasicTransformerBlockImpl : torch::nn::Module {
    BasicTransformerBlockImpl(int dim, int context_dim, int num_heads, int head_dim);
    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& context);

    CrossAttention attn1{nullptr};      // self-attn
    CrossAttention attn2{nullptr};      // cross-attn
    FeedForward ff{nullptr};
    foxburrow::nn::LayerNorm norm1{nullptr};
    foxburrow::nn::LayerNorm norm2{nullptr};
    foxburrow::nn::LayerNorm norm3{nullptr};
};
TORCH_MODULE(BasicTransformerBlock);

// [sdxl] fp8_conv_probe, for the linears (diagnostic): the quantisation error, on this real
// activation [rows, C], of the formats a linear's input could take -- e4m3 per tensor (what
// runs), s8 per tensor, s8 per token, and s8 per token after an oracle per-channel smoothing
// (each channel divided by the square root of its own peak over the tensor's) -- as rms
// error relative to the activation's rms. Host-side, every tenth call per site.
void probe_linear_input(const char* site, const torch::Tensor& activation) {
    if (!runtime_tuning().sdxl.fp8_conv_probe || activation.is_meta()) return;
    static std::mutex mu;
    static std::map<std::string, int> calls;
    int call = 0;
    {
        std::lock_guard lock(mu);
        call = calls[site]++;
    }
    if (call % 10) return;
    torch::NoGradGuard no_grad;
    const auto x = activation.to(torch::kCPU).to(torch::kFloat).reshape({-1, activation.size(-1)});
    const auto rms = x.pow(2).mean().sqrt().item<float>();
    const auto err = [&](const torch::Tensor& deq) { return ((deq - x).pow(2).mean().sqrt() / rms).item<float>(); };
    const auto amax = x.abs().max().clamp_min(1e-12);
    const auto e4m3 = (x / (amax / 448)).clamp(-448, 448).to(torch::kFloat8_e4m3fn).to(torch::kFloat) * (amax / 448);
    const auto s8 = [](const torch::Tensor& v, const torch::Tensor& scale) {
        return (v / scale).round().clamp(-127, 127) * scale;
    };
    const auto tensor_i8 = s8(x, amax / 127);
    const auto row_i8 = s8(x, x.abs().amax(1, true).clamp_min(1e-12) / 127);
    const auto col_peak = x.abs().amax(0, true).clamp_min(1e-12);
    const auto smooth = (col_peak / col_peak.mean()).sqrt();
    const auto xs = x / smooth;
    const auto smooth_i8 = s8(xs, xs.abs().amax(1, true).clamp_min(1e-12) / 127) * smooth;
    spdlog::info("[fp8-linear-probe] {} call={} {}x{} rel_rms e4m3_tensor={:.4f} s8_tensor={:.4f} s8_token={:.4f} "
                 "s8_token_smoothed={:.4f} col_peak_max/median={:.1f}",
                 site, call, x.size(0), x.size(1), err(e4m3), err(tensor_i8), err(row_i8), err(smooth_i8),
                 (col_peak.max() / col_peak.median()).item<float>());
}

BasicTransformerBlockImpl::BasicTransformerBlockImpl(int dim, int context_dim, int num_heads, int head_dim) {
    attn1 = register_module("attn1", CrossAttention(dim, dim, num_heads, head_dim));
    attn2 = register_module("attn2", CrossAttention(dim, context_dim, num_heads, head_dim));
    ff    = register_module("ff", FeedForward(dim));
    norm1 = register_module("norm1", foxburrow::nn::LayerNorm(static_cast<int64_t>(dim)));
    norm2 = register_module("norm2", foxburrow::nn::LayerNorm(static_cast<int64_t>(dim)));
    norm3 = register_module("norm3", foxburrow::nn::LayerNorm(static_cast<int64_t>(dim)));
}

torch::Tensor BasicTransformerBlockImpl::forward(const torch::Tensor& x, const torch::Tensor& context) {
    // A training step takes each residual and the LayerNorm after it as one
    // kernel, with one kernel for their backward (K-5): the whole step, a
    // checkpointed block's unrecorded first pass included, so that pass and
    // its recorded re-run compute the same values. Generation keeps the
    // stock operators.
    const auto fusable = [&](foxburrow::nn::LayerNormImpl& norm) {
        return norm.loras.empty() && norm.weight.defined() && norm.bias.defined()
            && norm.weight.dim() == 1 && norm.weight.scalar_type() == x.scalar_type()
            && norm.bias.scalar_type() == x.scalar_type();
    };
    if (foxburrow::train::StageThreadAutograd::active() && foxburrow::train::fused_residual() && x.dim() == 3
        && foxburrow::fused::anima_fused_supported(x)
        && fusable(*norm2) && fusable(*norm3)) {
        auto update = attn1->forward(norm1->forward(x), torch::Tensor{});
        auto [h, normalised] = foxburrow::train::residual_norm_recorded(
            x, {}, update, norm2->weight, norm2->bias, norm2->eps_, /*affine=*/true);
        update = attn2->forward(normalised, context);
        std::tie(h, normalised) = foxburrow::train::residual_norm_recorded(
            h, {}, update, norm3->weight, norm3->bias, norm3->eps_, /*affine=*/true);
        return h + ff->forward(normalised);
    }
    // Each skip rides into the GEMM that produces its update (forward_fused): the same
    // bytes as `h + update`, one kernel fewer where the hand-written kernels run.
    // With the hand-written kernels, each LayerNorm feeding fp8 linears with dynamic scales
    // writes their quantised input itself (fp8::layer_norm_dynamic): no fp16 output, no
    // separate quantise passes. Its row statistics and arithmetic order are its own, so a
    // value can differ from at::layer_norm's by an fp16 ulp. ([B, T, C] tokens only.)
    const bool linear_probe = runtime_tuning().sdxl.fp8_conv_probe;
    const bool fused_norm = foxburrow::sdxl_fp8::enabled() && !foxburrow::train::StageThreadAutograd::active()
        && x.dim() == 3 && !linear_probe;
    if (linear_probe) {
        // (Diagnostic: the unfused path, its fp16 activations measured.)
        const auto n1 = norm1->forward(x);
        probe_linear_input("ln1->qkv", n1);
        auto h = attn1->forward(n1, torch::Tensor{}, x);
        const auto n2 = norm2->forward(h);
        probe_linear_input("ln2->q", n2);
        h = attn2->forward(n2, context, h);
        const auto n3 = norm3->forward(h);
        probe_linear_input("ln3->ff_proj", n3);
        return ff->forward(n3, h);
    }
    // (Each norm writes the format its consumer's weight is in: s8 rows or e4m3.)
    auto h = fused_norm && norm1->fp8_eligible(x) && attn1->takes_quantized(torch::Tensor{})
        ? attn1->forward_quantized(norm1->forward_fp8(x, attn1->to_q->fp8_int8()), torch::Tensor{}, x)
        : attn1->forward(norm1->forward(x), torch::Tensor{}, x);
    h = fused_norm && norm2->fp8_eligible(h) && attn2->takes_quantized(context)
        ? attn2->forward_quantized(norm2->forward_fp8(h, attn2->to_q->fp8_int8()), context, h)
        : attn2->forward(norm2->forward(h), context, h);
    h = fused_norm && norm3->fp8_eligible(h) && ff->takes_quantized()
        ? ff->forward_quantized(norm3->forward_fp8(h, ff->proj_int8()), h)
        : ff->forward(norm3->forward(h), h);
    return h;
}

// ---------- SpatialTransformer (proj_in → N BasicTransformerBlock → proj_out) ----------

struct SpatialTransformerImpl : torch::nn::Module {
    SpatialTransformerImpl(int channels, int context_dim, int num_heads, int head_dim, int depth);
    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& context);

    foxburrow::nn::GroupNorm norm{nullptr};
    foxburrow::nn::Linear proj_in{nullptr};
    foxburrow::nn::Linear proj_out{nullptr};
    torch::nn::ModuleList transformer_blocks{nullptr};
};
TORCH_MODULE(SpatialTransformer);

SpatialTransformerImpl::SpatialTransformerImpl(int channels, int context_dim, int num_heads, int head_dim, int depth) {
    norm     = register_module("norm",     make_gn(channels));
    proj_in  = register_module("proj_in",  make_linear(channels, channels));
    proj_out = register_module("proj_out", make_linear(channels, channels));
    transformer_blocks = register_module("transformer_blocks", torch::nn::ModuleList());
    for (int i = 0; i < depth; ++i) {
        transformer_blocks->push_back(BasicTransformerBlock(channels, context_dim, num_heads, head_dim));
    }
}

torch::Tensor SpatialTransformerImpl::forward(const torch::Tensor& x, const torch::Tensor& context) {
    const auto B = x.size(0);
    const auto C = x.size(1);
    const auto H = x.size(2);
    const auto W = x.size(3);

    auto x_in = x;
    auto h = norm->forward(x);
    // [B,C,H,W] -> [B,H*W,C] for Linear-form transformer
    h = h.permute({0, 2, 3, 1}).contiguous().view({B, H * W, C});
    h = proj_in->forward(h);

    for (auto& tb : *transformer_blocks) {
        h = tb->as<BasicTransformerBlockImpl>()->forward(h, context);
    }
    h = proj_out->forward(h);
    // The linear output already has NHWC storage. Keep that layout through
    // the residual addition and the next normalization/convolution.
    h = h.view({B, H, W, C}).permute({0, 3, 1, 2});
    return x_in + h;
}

// ---------- Downsample / Upsample ----------

// [sdxl] fp8_conv (e4m3): an fp16 channels-last activation quantised for an 8-bit
// convolution, as fp8::quantize_dynamic does a linear's input -- through its NHWC view, so
// no copy and a channels-last result.
std::pair<torch::Tensor, torch::Tensor> quantize_nhwc(const torch::Tensor& x) {
    const auto q = foxburrow::fp8::quantize_dynamic(x.permute({0, 2, 3, 1}));
    return {q.x_fp8.permute({0, 3, 1, 2}), q.scale};
}
bool quantizable_nhwc(const torch::Tensor& x) {
    return x.dim() == 4 && x.is_contiguous(at::MemoryFormat::ChannelsLast) && !foxburrow::train::needs_grad({x})
        && !foxburrow::train::StageThreadAutograd::active();
}

struct DownsampleImpl : torch::nn::Module {
    DownsampleImpl(int channels) {
        op = register_module("op",
            foxburrow::nn::Conv2d(channels, channels, /*kernel=*/3, /*stride=*/2, /*padding=*/1));
    }
    torch::Tensor forward(const torch::Tensor& x) {
        // An e4m3 shell (the promote's, fp8_conv): the input quantised, then the 8-bit kernel.
        if (!op->fp8_int8() && quantizable_nhwc(x) && op->fp8_forward_eligible(x)) {
            const auto [values, scale] = quantize_nhwc(x);
            return op->forward_fp8(values, scale);
        }
        return op->forward(x);
    }
    foxburrow::nn::Conv2d op{nullptr};
};
TORCH_MODULE(Downsample);

struct UpsampleImpl : torch::nn::Module {
    UpsampleImpl(int channels) {
        conv = register_module("conv", make_conv3x3(channels, channels));
    }
    // When `target_hw` is given, interpolate to that EXACT spatial size
    // rather than a blind 2×. The SDXL UNet downsamples the latent 3× with
    // stride-2 convs (floor division), so for a latent dim not divisible by
    // 8 the up path's blind 2× overshoots the corresponding skip by one
    // (e.g. 45→90 down, 23→46 up → cat mismatch). Targeting the next skip's
    // size — diffusers' `upsample_size` mechanism — keeps every output_block
    // concat aligned for any image divisible by 8 (not just 64).
    torch::Tensor forward(const torch::Tensor& x,
                          const c10::optional<std::vector<int64_t>>& target_hw = c10::nullopt) {
        // A training step records the upsample with its own backward (one
        // launch on the channels-last gradient the convolution hands back).
        if (foxburrow::train::needs_grad({x}) && x.dim() == 4) {
            const std::int64_t out_h = target_hw.has_value() ? target_hw->at(0) : 2 * x.size(2);
            const std::int64_t out_w = target_hw.has_value() ? target_hw->at(1) : 2 * x.size(3);
            return conv->forward(foxburrow::train::nearest_upsample_recorded(x, out_h, out_w));
        }
        // An e4m3 shell (fp8_conv): the convolution reads x through the nearest mapping,
        // and the upsampled tensor never exists. (Its quantise scale is x's maximum, which
        // the upsampled tensor shares: nearest only repeats values.)
        if (x.dim() == 4) {
            const std::int64_t up_h = target_hw.has_value() ? target_hw->at(0) : 2 * x.size(2);
            const std::int64_t up_w = target_hw.has_value() ? target_hw->at(1) : 2 * x.size(3);
            if (!conv->fp8_int8() && quantizable_nhwc(x) && conv->fp8_forward_eligible(x, up_h, up_w)) {
                const auto [values, scale] = quantize_nhwc(x);
                return conv->forward_fp8(values, scale, {}, up_h, up_w);
            }
        }
        auto opts = torch::nn::functional::InterpolateFuncOptions().mode(torch::kNearest);
        if (target_hw.has_value()) opts = opts.size(*target_hw);
        else                       opts = opts.scale_factor(std::vector<double>{2.0, 2.0});
        auto h = torch::nn::functional::interpolate(x, opts);
        return conv->forward(h);
    }
    foxburrow::nn::Conv2d conv{nullptr};
};
TORCH_MODULE(Upsample);

// ---------- timestep_embedding helper ----------

}  // anonymous namespace

// (timestep_embedding moved to dit_common.{hpp,cpp} as sinusoidal_timestep_embedding —
// this implementation was the canonical one and became the shared body verbatim,
// including its frequency cache, so SDXL stays bit-identical.)

torch::Tensor make_size_cond(
    const torch::Device& device,
    int64_t orig_h, int64_t orig_w,
    int64_t crop_top, int64_t crop_left,
    int64_t target_h, int64_t target_w)
{
    auto host_ids = torch::tensor(
        {(double)orig_h, (double)orig_w, (double)crop_top, (double)crop_left, (double)target_h, (double)target_w},
        torch::TensorOptions().dtype(torch::kFloat32));
    auto ids = transfer_prepared_tensor(host_ids, device);
    // Each id -> 256-dim sincos.
    auto emb = sinusoidal_timestep_embedding(ids, 256);   // [6, 256]
    return emb.view({1, 6 * 256});
}

torch::Tensor make_added_cond(
    const torch::Tensor& pooled,
    int64_t orig_h, int64_t orig_w,
    int64_t crop_top, int64_t crop_left,
    int64_t target_h, int64_t target_w)
{
    const auto B = pooled.size(0);
    auto flat = make_size_cond(pooled.device(), orig_h, orig_w, crop_top, crop_left, target_h, target_w)
        .expand({B, -1});
    // SDXL expects pooled in front: [pooled (1280), sincos (1536)] = 2816.
    auto pooled_f = pooled.to(torch::kFloat32);
    return torch::cat({pooled_f, flat}, /*dim=*/-1);
}

namespace {

// ---------- TimestepEmbedSequential ----------
//
// Wraps a ModuleList of heterogeneous children. We use it for input/middle/output
// blocks so the child indices in safetensors match. The forward dispatches on
// runtime type: ResBlock takes emb, SpatialTransformer takes context, others
// just take x.
struct TimestepEmbedSequentialImpl : torch::nn::Module {
    TimestepEmbedSequentialImpl();
    void push_resblock(int in_ch, int out_ch, int emb_ch);
    void push_spatial_transformer(int channels, int context_dim, int num_heads, int head_dim, int depth);
    void push_downsample(int channels);
    void push_upsample(int channels);

    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& emb, const torch::Tensor& context,
                          const c10::optional<std::vector<int64_t>>& upsample_hw = c10::nullopt);

    torch::nn::ModuleList children_{nullptr};
};
TORCH_MODULE(TimestepEmbedSequential);

TimestepEmbedSequentialImpl::TimestepEmbedSequentialImpl() {
    // No name on ModuleList so children are registered as ".0", ".1", ... of *us*.
    // We do this by manually maintaining the ModuleList and registering it without a prefix.
    // Trick: register_module returns a shared_ptr; we use an unnamed ModuleList and
    // forward our register_module calls one-by-one for child indices.
    // Simpler: just keep a private ModuleList and re-register children as we push.
    children_ = torch::nn::ModuleList();
}

// Note: we register children directly on *this* module so their names are ".0", ".1", ...
// matching the file (rather than "children_.0.", "children_.1.", ...).
void TimestepEmbedSequentialImpl::push_resblock(int in_ch, int out_ch, int emb_ch) {
    auto idx = std::to_string(children_->size());
    auto m = ResBlock(in_ch, out_ch, emb_ch);
    register_module(idx, m);
    children_->push_back(m);
}
void TimestepEmbedSequentialImpl::push_spatial_transformer(
    int channels, int context_dim, int num_heads, int head_dim, int depth)
{
    auto idx = std::to_string(children_->size());
    auto m = SpatialTransformer(channels, context_dim, num_heads, head_dim, depth);
    register_module(idx, m);
    children_->push_back(m);
}
void TimestepEmbedSequentialImpl::push_downsample(int channels) {
    auto idx = std::to_string(children_->size());
    auto m = Downsample(channels);
    register_module(idx, m);
    children_->push_back(m);
}
void TimestepEmbedSequentialImpl::push_upsample(int channels) {
    auto idx = std::to_string(children_->size());
    auto m = Upsample(channels);
    register_module(idx, m);
    children_->push_back(m);
}

torch::Tensor TimestepEmbedSequentialImpl::forward(
    const torch::Tensor& x_in, const torch::Tensor& emb, const torch::Tensor& context,
    const c10::optional<std::vector<int64_t>>& upsample_hw)
{
    auto h = x_in;
    for (auto& c : *children_) {
        if (auto* rb = c->as<ResBlockImpl>())                  h = rb->forward(h, emb);
        else if (auto* st = c->as<SpatialTransformerImpl>())   h = st->forward(h, context);
        else if (auto* ds = c->as<DownsampleImpl>())           h = ds->forward(h);
        else if (auto* us = c->as<UpsampleImpl>())             h = us->forward(h, upsample_hw);
        else throw std::logic_error("TimestepEmbedSequential: unknown child type");
    }
    return h;
}

}  // anonymous namespace

// ---------- SDXLUNet top-level ----------

SDXLUNetImpl::SDXLUNetImpl() {
    const int emb_ch = kModelChannels * 4;   // 1280

    // ---- time_embed: [Linear, SiLU, Linear]  (.0 and .2 carry params) ----
    time_embed = register_module("time_embed", torch::nn::Sequential(
        make_linear(kModelChannels, emb_ch),    // .0
        torch::nn::SiLU(),                       // .1 (no params)
        make_linear(emb_ch, emb_ch)              // .2
    ));

    // ---- label_emb ----
    //
    // File keys: label_emb.0.0.{w,b} and label_emb.0.2.{w,b}. Two-level
    // Sequential nesting needed (the inner sequential at named index "0",
    // its Linear/SiLU/Linear at 0/1/2).
    //
    // Naive `Sequential(Sequential(...))` won't compile (libtorch refuses
    // to type-erase a Sequential into AnyModule because its forward is
    // templatized). The fix is the torchvision idiom: subclass Sequential
    // with a non-templated forward.
    label_emb = torch::nn::Sequential();
    label_emb->push_back("0", LabelEmbInner(
        make_linear(kAdmInChannels, emb_ch),
        torch::nn::SiLU(),
        make_linear(emb_ch, emb_ch)));
    register_module("label_emb", label_emb);

    // ---- input_blocks ----
    input_blocks = register_module("input_blocks", torch::nn::ModuleList());

    // input_blocks.0 = Sequential([Conv2d(in_channels -> model_channels)]) -- key .0.0.*
    {
        auto block0 = torch::nn::Sequential(make_conv3x3(kInChannels, kModelChannels));
        input_blocks->push_back(block0);
    }

    int cur_ch = kModelChannels;
    input_block_channels_.clear();
    input_block_channels_.push_back(cur_ch);

    const int n_levels = static_cast<int>(kChannelMult.size());
    for (int level = 0; level < n_levels; ++level) {
        const int out_ch = kModelChannels * kChannelMult[level];
        const int td = kTransformerDepth[level];
        for (int i = 0; i < kNumResBlocks; ++i) {
            auto seq = TimestepEmbedSequential();
            seq->push_resblock(cur_ch, out_ch, emb_ch);
            cur_ch = out_ch;
            if (td > 0) {
                const int num_heads = cur_ch / kNumHeadChannels;
                seq->push_spatial_transformer(cur_ch, kContextDim, num_heads, kNumHeadChannels, td);
            }
            input_blocks->push_back(seq);
            input_block_channels_.push_back(cur_ch);
        }
        if (level != n_levels - 1) {
            auto seq = TimestepEmbedSequential();
            seq->push_downsample(cur_ch);
            input_blocks->push_back(seq);
            input_block_channels_.push_back(cur_ch);
        }
    }

    // ---- middle_block: [ResBlock, SpatialTransformer, ResBlock] ----
    middle_block = register_module("middle_block", torch::nn::ModuleList());
    {
        const int td = kTransformerDepth.back();
        const int num_heads = cur_ch / kNumHeadChannels;

        auto rb1 = ResBlock(cur_ch, cur_ch, emb_ch);
        middle_block->push_back(rb1);

        auto st  = SpatialTransformer(cur_ch, kContextDim, num_heads, kNumHeadChannels, td);
        middle_block->push_back(st);

        auto rb2 = ResBlock(cur_ch, cur_ch, emb_ch);
        middle_block->push_back(rb2);
    }

    // ---- output_blocks: mirrors input_blocks, with skip-concat ----
    output_blocks = register_module("output_blocks", torch::nn::ModuleList());
    auto chans_for_skip = input_block_channels_;
    for (int level = n_levels - 1; level >= 0; --level) {
        const int out_ch = kModelChannels * kChannelMult[level];
        const int td = kTransformerDepth[level];
        for (int i = 0; i < kNumResBlocks + 1; ++i) {
            const int skip_ch = chans_for_skip.back(); chans_for_skip.pop_back();
            auto seq = TimestepEmbedSequential();
            seq->push_resblock(cur_ch + skip_ch, out_ch, emb_ch);
            cur_ch = out_ch;
            if (td > 0) {
                const int num_heads = cur_ch / kNumHeadChannels;
                seq->push_spatial_transformer(cur_ch, kContextDim, num_heads, kNumHeadChannels, td);
            }
            if (level > 0 && i == kNumResBlocks) {
                seq->push_upsample(cur_ch);
            }
            output_blocks->push_back(seq);
        }
    }

    // ---- final out: [GroupNorm, SiLU, Conv2d] (.0 and .2 carry params) ----
    out = register_module("out", torch::nn::Sequential(
        make_gn(kModelChannels),                                   // .0
        torch::nn::SiLU(),                                          // .1 (no params)
        make_conv3x3(kModelChannels, kOutChannels)                  // .2
    ));
}

std::vector<SDXLUNetImpl::StreamBlock> SDXLUNetImpl::stream_blocks() {
    std::vector<StreamBlock> blocks{{"time_embed.", time_embed.ptr()},
                                  {"label_emb.", label_emb.ptr()}};
    const auto add = [&](const char* prefix, torch::nn::ModuleList& list) {
        for (std::size_t i = 0; i < list->size(); ++i)
            blocks.emplace_back(std::string(prefix) + std::to_string(i) + ".", list[i]);
    };
    add("input_blocks.", input_blocks);
    add("middle_block.", middle_block);
    add("output_blocks.", output_blocks);
    blocks.emplace_back("out.", out.ptr());
    return blocks;
}

void SDXLUNetImpl::begin_stream_session(torch::Device device, c10::ScalarType dtype,
    std::shared_ptr<HostBlockSource> source) {
    if (!streaming() || stream_session)
        throw std::logic_error("UNet streaming session requires an idle prepared representation");
    std::vector<StreamedBlockSequence::Block> blocks;
    for (auto& [prefix, module] : stream_blocks()) {
        std::vector<std::pair<torch::Tensor, std::string>> tensors;
        const auto collect = [&](auto entries) {
            for (const auto& entry : entries) {
                const auto& target = entry.value();
                if (!target.defined() || !target.numel()) continue;
                const auto* resident = stream_host ? stream_host->get(prefix + entry.key()) : nullptr;
                if (stream_host && (!resident || resident->sizes() != target.sizes() || resident->scalar_type() != target.scalar_type()))
                    throw std::logic_error("UNet streaming source differs: " + prefix + entry.key());
                tensors.emplace_back(target, prefix + entry.key());
            }
        };
        collect(module->named_parameters(true));
        collect(module->named_buffers(true));
        blocks.push_back({prefix, module, "sdxl-unet-block",
            [tensors, device](const Weights& weights) {
                for (const auto& [target, key] : tensors) {
                    const auto* source = weights.get(key);
                    if (!source || source->sizes() != target.sizes() || source->scalar_type() != target.scalar_type())
                        throw std::logic_error("stream block lease differs from its exact representation: " + key);
                    bind_inference_tensor(target, transfer_prepared_tensor(*source, device));
                }
            },
            [tensors] {
                for (const auto& [target, key] : tensors) {
                    (void)key;
                    bind_inference_tensor(target, at::empty_strided(target.sizes(), target.strides(),
                        target.options().device(at::kMeta)));
                }
            }});
    }
    if (stream_blocks_manifest) {
        if (!source || source->manifest().identity() != stream_blocks_manifest->identity())
            throw std::logic_error("UNet streaming source belongs to another representation");
        stream_session = std::make_shared<StreamedBlockSequence>(std::move(source), device, dtype,
            stream_tenant, std::move(blocks));
    } else stream_session = std::make_shared<StreamedBlockSequence>(stream_host, device, dtype,
        stream_tenant, std::move(blocks));
}

torch::Tensor SDXLUNetImpl::forward(
    const torch::Tensor& x,
    const torch::Tensor& timesteps,
    const torch::Tensor& context,
    const torch::Tensor& y)
{
    return forward(x, timesteps, context, y, /*cache=*/nullptr);
}

torch::Tensor SDXLUNetImpl::forward(
    const torch::Tensor& x,
    const torch::Tensor& timesteps,
    const torch::Tensor& context,
    const torch::Tensor& y,
    UNetCache* cache)
{
    // Measured kernels for the UNet's linears (kernel_tuning.hpp): the shapes
    // the gains were measured on, and only these.
    kernel_tuning::Scope tuned_kernels;
    const auto run = [&](std::size_t begin, std::size_t end, const auto& fn) {
        if (!planned_block_uploads.empty())
            for (auto i = begin; i < end; ++i)
                planned_upload_bytes = checked_resource_add(planned_upload_bytes, planned_block_uploads.at(i));
        if (streaming() && !stream_session)
            throw std::logic_error("streamed UNet forward has no execution session");
        if (stream_session) stream_session->run(begin, end, fn);
        else for (auto i = begin; i < end; ++i) fn(i);
    };
    // ---- Embedding (always runs) ----
    auto t_emb = sinusoidal_timestep_embedding(timesteps, kModelChannels);   // [B, 320]
    t_emb = t_emb.to(x.dtype());
    torch::Tensor emb, y_emb;
    run(0, 2, [&](std::size_t i) {
        if (i == 0) emb = time_embed->forward(t_emb);
        else y_emb = label_emb->forward(y.to(x.dtype()));
    });
    emb = emb + y_emb;

    // ---- DeepCache plan ----
    // SDXL SGM has 9 input_blocks and 9 output_blocks across 3 resolution
    // levels of 3 sub-blocks each. branch_id ∈ {0, 1, 2} maps to "how many
    // diffusers-style up_blocks to run fresh"; multiplied by 3 gives the
    // SGM output_block count K. Save the cached feature AFTER output_block
    // index (N-K-1) on full steps; reuse it on cached steps to skip the
    // first (N-K) output_blocks and the entire middle_block / deep input
    // path.
    const std::size_t N = input_blocks->size();   // 9 for SDXL
    const bool cache_on = cache != nullptr &&
                          cache->interval > 1 &&
                          cache->branch_id >= 0 &&
                          cache->branch_id < 3;
    const int K = cache_on ? 3 * (cache->branch_id + 1) : static_cast<int>(N);
    const int save_after_output = cache_on ? (static_cast<int>(N) - K - 1) : -1;
    const bool full_step = !cache_on ||
                           cache->step_idx == 0 ||
                           (cache->step_idx % cache->interval == 0) ||
                           !cache->cached_feature.defined();

    auto h = x;
    std::vector<torch::Tensor> skips;
    skips.reserve(N);

    // A training step whose plan checkpoints its blocks keeps only each
    // block's input alive and re-runs the block during backward. The time
    // embedding and the context are inputs of every block too: they carry a
    // gradient when the request trains the text encoders.
    // The checkpointable blocks are numbered in forward order: input blocks
    // 1.., then the three middle blocks, then the output blocks.
    const bool recording = train::CheckpointingScope::enabled() && at::GradMode::is_enabled();
    const auto checkpointed = [recording](std::size_t block) {
        return recording && train::CheckpointingScope::applies(block);
    };
    const std::size_t middle_first = input_blocks->size() - 1;
    const std::size_t output_first = middle_first + middle_block->size();

    auto run_input_block = [&](std::size_t i) {
        auto child = input_blocks[i];
        if (i == 0) {
            // input_blocks.0 is a plain Sequential containing the initial conv.
            h = child->as<torch::nn::SequentialImpl>()->forward(h);
        } else if (checkpointed(i - 1)) {
            h = train::checkpoint_block("sdxl_input_block", *child, {h, emb, context},
                [child](const std::vector<at::Tensor>& inputs) {
                    return child->as<TimestepEmbedSequentialImpl>()->forward(inputs[0], inputs[1], inputs[2]);
                });
        } else {
            h = child->as<TimestepEmbedSequentialImpl>()->forward(h, emb, context);
        }
    };

    auto run_output_block = [&](std::size_t i) {
        auto skip = skips.back(); skips.pop_back();
        h = torch::cat({h, skip}, /*dim=*/1);
        // If this block ends in an Upsample, it must land on the spatial
        // size of the NEXT skip (now at the top of the stack) so the
        // following output_block's concat aligns even for latents whose
        // dims aren't divisible by 8. The last block has no further skip
        // (and no upsample) → leave the target unset.
        c10::optional<std::vector<int64_t>> up_hw;
        if (!skips.empty())
            up_hw = std::vector<int64_t>{skips.back().size(2), skips.back().size(3)};
        if (checkpointed(output_first + i)) {
            auto child = output_blocks[i];
            h = train::checkpoint_block("sdxl_output_block", *child, {h, emb, context},
                [child, up_hw](const std::vector<at::Tensor>& inputs) {
                    return child->as<TimestepEmbedSequentialImpl>()->forward(inputs[0], inputs[1], inputs[2],
                                                                            up_hw);
                });
            return;
        }
        h = output_blocks[i]->as<TimestepEmbedSequentialImpl>()->forward(h, emb, context, up_hw);
    };

    if (full_step) {
        // ---- Normal full forward (also stashes cache on the way out) ----
        run(2, 2 + N, [&](std::size_t i) {
            run_input_block(i - 2);
            skips.push_back(h);
        });

        run(2 + N, 5 + N, [&](std::size_t i) {
            const auto mid = i - 2 - N;
            if (checkpointed(middle_first + mid)) {
                auto child = middle_block[mid];
                h = train::checkpoint_block("sdxl_middle_block", *child, {h, emb, context},
                    [child, mid](const std::vector<at::Tensor>& inputs) {
                        return mid == 1 ? child->as<SpatialTransformerImpl>()->forward(inputs[0], inputs[2])
                                        : child->as<ResBlockImpl>()->forward(inputs[0], inputs[1]);
                    });
                return;
            }
            if (mid == 1) h = middle_block[mid]->as<SpatialTransformerImpl>()->forward(h, context);
            else h = middle_block[mid]->as<ResBlockImpl>()->forward(h, emb);
        });

        run(5 + N, 5 + 2 * N, [&](std::size_t index) {
            const auto i = index - 5 - N;
            run_output_block(i);
            if (cache_on && static_cast<int>(i) == save_after_output) {
                // Detach + clone so the cache outlives the autograd graph
                // (we run under NoGradGuard upstream anyway, but be explicit).
                cache->cached_feature = h.detach().clone();
            }
        });
    } else {
        // ---- Cached step ----
        // Run only the outer K input_blocks (their outputs feed the outer
        // K output_blocks that survive). Skip deeper input_blocks + the
        // entire middle_block. Replace h with the cached deep feature, then
        // run the outer K output_blocks.
        run(2, 2 + K, [&](std::size_t i) {
            run_input_block(i - 2);
            skips.push_back(h);
        });

        h = cache->cached_feature;

        run(5 + 2 * N - K, 5 + 2 * N, [&](std::size_t i) { run_output_block(i - 5 - N); });
    }

    if (cache != nullptr) {
        cache->step_idx += 1;
    }

    torch::Tensor result;
    run(5 + 2 * N, 6 + 2 * N, [&](std::size_t) {
        result = out->at<nn::Conv2dImpl>(2).forward(
            out->at<nn::GroupNormImpl>(0).forward_silu(h));
    });
    return result;
}

SDXLUNet build_unet_from_safetensors(SafetensorsFile& weights, torch::Device device, c10::ScalarType dtype) {
    auto t_ctor = std::chrono::steady_clock::now();
    auto m = SDXLUNet();
    auto t_to = std::chrono::steady_clock::now();
    m->to(device, dtype);
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard g(device);
        at::cuda::getCurrentCUDAStream(device.index()).synchronize();
    }
    auto t_load = std::chrono::steady_clock::now();
    auto stats = load_state_dict_with_prefix(
        *m, weights,
        "model.diffusion_model.",
        device, dtype);
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard g(device);
        at::cuda::getCurrentCUDAStream(device.index()).synchronize();
    }
    auto t_done = std::chrono::steady_clock::now();

    auto ms = [](auto a, auto b) {
        return std::chrono::duration_cast<std::chrono::milliseconds>(b - a).count();
    };
    spdlog::info("UNet build breakdown: ctor={}ms, to_device={}ms, load_sd={}ms (params={}, buffers={}, MB={:.1f})",
                 ms(t_ctor, t_to), ms(t_to, t_load), ms(t_load, t_done),
                 stats.params_loaded, stats.buffers_loaded,
                 stats.bytes_copied / (1024.0 * 1024.0));
    return m;
}

}  // namespace foxburrow
