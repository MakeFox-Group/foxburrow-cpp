#include <ATen/cuda/CUDAContext.h>   // getCurrentCUDAStream — lane sync, not device sync
#include "foxburrow/unet.hpp"
#include <atomic>

#include "foxburrow/fp8_quant.hpp"   // nan_flag_first — upstream NaN bisect

#include "foxburrow/dit_common.hpp"

#include "foxburrow/regional.hpp"
#include "foxburrow/state_dict_loader.hpp"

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
    auto h = in_layers->forward(x);
    auto e = emb_layers->forward(emb);                 // [B, out_ch]
    h = h + e.unsqueeze(-1).unsqueeze(-1);             // broadcast over spatial
    h = out_layers->forward(h);
    if (has_skip_) return skip_connection->forward(x) + h;
    return x + h;
}

// ---------- CrossAttention (used as self-attn when context is null, cross-attn otherwise) ----------

struct CrossAttentionImpl : torch::nn::Module {
    CrossAttentionImpl(int query_dim, int context_dim, int num_heads, int head_dim);
    // context: empty optional treats as self-attn (kv from x).
    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& context);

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

    // Q from the single UNet feature batch, expanded N times (contiguous so
    // the head-split reshape works without a transpose+copy bouncing through
    // the strided layout).
    auto q = to_q->forward(x);                            // [1, seq, inner]
    q = q.expand({N, -1, -1}).contiguous();               // [N, seq, inner]

    // K/V from per-region text embeddings.
    auto k = to_k->forward(region_embeds);                // [N, 77, inner]
    auto v = to_v->forward(region_embeds);                // [N, 77, inner]

    q = q.view({N, seq_len, H, D}).transpose(1, 2);       // [N, H, seq, D]
    k = k.view({N, -1,      H, D}).transpose(1, 2);       // [N, H, 77, D]
    v = v.view({N, -1,      H, D}).transpose(1, 2);

    auto attn = at::scaled_dot_product_attention(
        q, k, v, /*attn_mask=*/{}, /*dropout_p=*/0.0, /*is_causal=*/false);
    // [N, H, seq, D] → [N, seq, H*D]
    attn = attn.transpose(1, 2).contiguous().view({N, seq_len, inner});

    // Spatial composite via the shared helper (mask: [N,1,lh,lw], lh*lw == seq_len).
    // Reshaping the mask to [N,seq] and compositing in [N,seq,inner] is bit-identical to
    // the old [N,lh,lw,inner] form: same elements, same memory order, same dim-0 reduction.
    // ADDBASE is applied by the caller (forward), which owns the base K/V, so no base here.
    return regional_composite(attn, state->mask_for_seq_len(seq_len).reshape({N, seq_len}));
}

torch::Tensor CrossAttentionImpl::forward(const torch::Tensor& x, const torch::Tensor& context) {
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
                auto a = at::scaled_dot_product_attention(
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
                    auto a = at::scaled_dot_product_attention(
                        q, k, v, /*attn_mask=*/{}, 0.0, /*is_causal=*/false);
                    uncond_out = a.transpose(1, 2).contiguous()
                                   .view({1, Tq, H * D});
                }
                auto merged = torch::cat({uncond_out, cond_out}, /*dim=*/0);
                return to_out->forward(merged);
            }
            // Single-sample fallback (no CFG batching).
            if (B == 1) {
                auto out = forward_regional_single_(x, state->region_embeds, state);
                if (state->base_embeds.defined() && state->base_ratio > 0.0f) {
                    auto base_out = base_attn_for(x);
                    const float r = state->base_ratio;
                    out = out * (1.0f - r) + base_out * r;
                }
                return to_out->forward(out);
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
                        && to_q->loras.empty() && to_k->loras.empty() && to_v->loras.empty();
    if (fp8_share) {
        auto qx = to_q->fp8_prequantize(x);
        // Same storage => same bytes => reuse rather than re-quantise. Self-attention
        // hits this; cross-attention does not and pays one extra quantise for the context.
        const bool same = ctx.is_same(x) || ctx.const_data_ptr() == x.const_data_ptr();
        auto qc = same ? qx : to_k->fp8_prequantize(ctx);
        q = to_q->fp8_gemm_pre(qx).view({B, Tq, H, D}).transpose(1, 2);
        k = to_k->fp8_gemm_pre(qc).view({B, Tk, H, D}).transpose(1, 2);
        v = to_v->fp8_gemm_pre(qc).view({B, Tk, H, D}).transpose(1, 2);
    } else {
        q = to_q->forward(x).view({B, Tq, H, D}).transpose(1, 2);
        k = to_k->forward(ctx).view({B, Tk, H, D}).transpose(1, 2);
        v = to_v->forward(ctx).view({B, Tk, H, D}).transpose(1, 2);
    }

    // WHICH BACKEND IS SDPA ACTUALLY CHOOSING?
    //
    // The NaN was born here: the trace named attn1.to_out with an already-NaN
    // input while to_q/to_k/to_v came through the same detector clean, so SDPA
    // turned finite q/k/v into NaN. The mechanism is the MATH fallback
    // accumulating the softmax in fp16 (see setAllowFP16BF16ReductionMathSDP in
    // main.cpp) -- but that only holds if the math backend is ever selected.
    //
    // A clean run cannot show that; it looks identical whether the fix works or
    // the fallback simply never fires. So count the choice. _fused_sdp_choice is
    // a host-side shape inspection, negligible against the attention it
    // precedes, and the counters are plain statics read on a slow path.
    //
    // This is the same discipline that caught the fp16 saturation clamp being
    // dead: measure the mechanism, not the absence of the symptom.
    // MEASURE q, k, v AND THE OUTPUT DIRECTLY.
    //
    // The claim "q/k/v were finite and SDPA produced the NaN" was INFERRED from
    // to_q/to_k/to_v going unflagged through the promoted-linear detector. That
    // is not the same as checking them, and the backend census has already shown
    // one inference from this bug to be wrong (the math fallback is never
    // selected -- flash is, 100% of calls). So check the tensors themselves.
    {
        auto& tr = foxburrow::fp8::nan_trace();
        if (tr.armed.load(std::memory_order_relaxed) && tr.attn_bad_dev.defined()) {
            foxburrow::fp8::count_nonfinite(q, tr.attn_bad_dev, 0);
            foxburrow::fp8::count_nonfinite(k, tr.attn_bad_dev, 1);
            foxburrow::fp8::count_nonfinite(v, tr.attn_bad_dev, 2);
            // AND HOW BIG. The census has pinned the NaN to attn1's output with
            // a clean norm1 input, so SDPA makes it from finite q/k/v. Whether
            // those are ordinary (~1-10) or enormous (~1e4) decides the fix:
            // enormous means fp16 magnitude and a scale is the answer; ordinary
            // means the flash kernel itself is wrong for this shape.
            if (tr.attn_mag_dev.defined()) {
                foxburrow::fp8::amax_into(q, tr.attn_mag_dev, 0);
                foxburrow::fp8::amax_into(k, tr.attn_mag_dev, 1);
                foxburrow::fp8::amax_into(v, tr.attn_mag_dev, 2);
            }
        }
    }

    {
        static std::atomic<long> sdp_choice[8]{};
        static std::atomic<long> sdp_calls{0};
        int which = -1;
        try {
            which = static_cast<int>(at::_fused_sdp_choice(
                q, k, v, {}, 0.0, /*is_causal=*/false));
        } catch (...) {}
        if (which >= 0 && which < 8) sdp_choice[which].fetch_add(1, std::memory_order_relaxed);
        const long n = sdp_calls.fetch_add(1, std::memory_order_relaxed) + 1;
        if ((n % 20000) == 0) {
            spdlog::info("[sdp-backend] {} calls — flash={} memEff={} math={} cuDNN={} "
                         "(math is the one that accumulated softmax in fp16)",
                         n,
                         sdp_choice[1].load(), sdp_choice[2].load(),
                         sdp_choice[0].load(), sdp_choice[3].load());
        }
    }

    // PRE-SCALE q BY 1/sqrt(D), AND TELL SDPA THE SCALE IS ALREADY APPLIED.
    //
    // Measured at the failure, in transformer block #34, on the forward the
    // block-op census pinned to 'attn1 output':
    //
    //     |q| = 5.728e+04   |k| = 47.81   |v| = 28.47
    //
    // fp16 tops out at 65504. q is at 87% of the maximum representable value,
    // so anything multiplied by it overflows -- and q.k here is ~2.7e6. That is
    // why scaled_dot_product_attention returned NaN from inputs that were, by
    // every check, finite: they were finite and enormous.
    //
    // softmax(q.k / sqrt(D)) == softmax((q / sqrt(D)) . k), so folding the scale
    // into q before the kernel is EXACT -- not an approximation, not a clamp,
    // and it changes no output that was already correct. It just means the
    // kernel never sees the 8x-too-large operand: 57280 / 8 = 7160, with room
    // to spare.
    //
    // Why q alone is huge is a separate question (to_q is fp8-promoted and k/v
    // come through the same path at ordinary magnitudes), but it does not need
    // answering to make the arithmetic safe.
    const double sdp_scale = 1.0 / std::sqrt(static_cast<double>(D));
    auto out = at::scaled_dot_product_attention(
        q * sdp_scale, k, v, /*attn_mask=*/{}, /*dropout_p=*/0.0,
        /*is_causal=*/false, /*scale=*/1.0);

    {
        auto& tr = foxburrow::fp8::nan_trace();
        if (tr.armed.load(std::memory_order_relaxed) && tr.attn_bad_dev.defined())
            foxburrow::fp8::count_nonfinite(out, tr.attn_bad_dev, 3);
        if (tr.armed.load(std::memory_order_relaxed) && tr.attn_mag_dev.defined())
            foxburrow::fp8::amax_into(out, tr.attn_mag_dev, 3);
    }

    out = out.transpose(1, 2).contiguous().view({B, Tq, H * D});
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
    auto h = proj->forward(x);                         // [..., 2*dim_out]
    auto parts = h.chunk(2, /*dim=*/-1);
    return parts[0] * torch::gelu(parts[1]);
}

struct FeedForwardImpl : torch::nn::Module {
    FeedForwardImpl(int dim, int mult = 4);
    torch::Tensor forward(const torch::Tensor& x);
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

torch::Tensor FeedForwardImpl::forward(const torch::Tensor& x) {
    return net->forward(x);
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

BasicTransformerBlockImpl::BasicTransformerBlockImpl(int dim, int context_dim, int num_heads, int head_dim) {
    attn1 = register_module("attn1", CrossAttention(dim, dim, num_heads, head_dim));
    attn2 = register_module("attn2", CrossAttention(dim, context_dim, num_heads, head_dim));
    ff    = register_module("ff", FeedForward(dim));
    norm1 = register_module("norm1", foxburrow::nn::LayerNorm(static_cast<int64_t>(dim)));
    norm2 = register_module("norm2", foxburrow::nn::LayerNorm(static_cast<int64_t>(dim)));
    norm3 = register_module("norm3", foxburrow::nn::LayerNorm(static_cast<int64_t>(dim)));
}

torch::Tensor BasicTransformerBlockImpl::forward(const torch::Tensor& x, const torch::Tensor& context) {
    // PER-OP NaN CENSUS INSIDE THE BLOCK.
    //
    // The origin reading landed on attn1.to_q with an ALREADY-NaN input --
    // to_q's input is this block's hidden state, so the NaN exists before
    // attention runs, and the promoted-linear detector can only say "between
    // execution #386 and #387". What sits between two adjacent promoted linears
    // is exactly this function: three LayerNorms, three residual adds, and the
    // GEGLU inside ff. Block-level flags are too coarse to see any of them, and
    // the retired saturation counter looked only at block boundaries, by which
    // point an inside-block overflow has already become NaN rather than inf.
    //
    // Nine slots, one per intermediate, counting NON-FINITE (inf or NaN) so an
    // overflow is caught at the step that produces it rather than one step later
    // when a subtraction turns it into NaN. Device-side, no sync, and only while
    // the trace is armed.
    auto& tr = foxburrow::fp8::nan_trace();
    const bool census = tr.armed.load(std::memory_order_relaxed)
                     && tr.block_op_dev.defined();
    // ORDERED, not counted. (block_seq * 16 + slot) under atomicMin gives the
    // earliest bad op in execution order across the whole forward; a plain count
    // per slot cannot, because every block after the first bad one inherits a
    // bad input and lights every slot.
    const int bseq = census ? tr.block_seq.fetch_add(1, std::memory_order_relaxed) : 0;
    const auto op = [&](const torch::Tensor& t, int slot) {
        if (!census) return;
        foxburrow::fp8::count_nonfinite(t, tr.block_op_dev, slot);
        foxburrow::fp8::nan_flag_first(t, bseq * 16 + slot, tr.first_op_dev);
    };

    op(x, 0);                                              // block input
    auto n1 = norm1->forward(x);              op(n1, 1);   // LayerNorm 1
    auto a1 = attn1->forward(n1, torch::Tensor{}); op(a1, 2);  // self-attn out
    auto h  = x + a1;                         op(h,  3);   // residual 1
    auto n2 = norm2->forward(h);              op(n2, 4);   // LayerNorm 2
    auto a2 = attn2->forward(n2, context);    op(a2, 5);   // cross-attn out
    h       = h + a2;                         op(h,  6);   // residual 2
    auto n3 = norm3->forward(h);              op(n3, 7);   // LayerNorm 3
    auto f3 = ff->forward(n3);                op(f3, 8);   // GEGLU feed-forward
    h       = h + f3;                         op(h,  9);   // residual 3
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
    h = h.view({B, H, W, C}).permute({0, 3, 1, 2}).contiguous();
    return x_in + h;
}

// ---------- Downsample / Upsample ----------

struct DownsampleImpl : torch::nn::Module {
    DownsampleImpl(int channels) {
        op = register_module("op",
            foxburrow::nn::Conv2d(channels, channels, /*kernel=*/3, /*stride=*/2, /*padding=*/1));
    }
    torch::Tensor forward(const torch::Tensor& x) { return op->forward(x); }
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

torch::Tensor make_added_cond(
    const torch::Tensor& pooled,
    int64_t orig_h, int64_t orig_w,
    int64_t crop_top, int64_t crop_left,
    int64_t target_h, int64_t target_w)
{
    const auto B = pooled.size(0);
    auto device = pooled.device();
    auto ids = torch::tensor(
        {(double)orig_h, (double)orig_w, (double)crop_top, (double)crop_left, (double)target_h, (double)target_w},
        torch::TensorOptions().dtype(torch::kFloat32).device(device));
    // Each id -> 256-dim sincos.
    auto emb = sinusoidal_timestep_embedding(ids, 256);   // [6, 256]
    auto flat = emb.view({1, 6 * 256}).expand({B, -1});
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
    // ---- Embedding (always runs) ----
    auto t_emb = sinusoidal_timestep_embedding(timesteps, kModelChannels);   // [B, 320]
    t_emb = t_emb.to(x.dtype());
    auto emb = time_embed->forward(t_emb);                         // [B, 1280]
    auto y_emb = label_emb->forward(y.to(x.dtype()));              // [B, 1280]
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

    // UPSTREAM BISECT. The birthplace trace localised the NaN to "already NaN
    // when the first promoted linear is reached" -- and the promoted linears
    // start at input_blocks.4.1, so everything before that was invisible. This
    // flags `h` after each block with the SAME device-side, no-sync kernel, so
    // the report can name the block that produced it rather than the first one
    // that noticed.
    //
    // Indices are offset by a large negative base so a block always sorts BEFORE
    // any linear's index under the atomicMin, and the two numbering schemes
    // cannot be confused in the log.
    // The fp16 saturation clamp that stood here is GONE. It was added on the
    // theory that a conv overflowed to inf and inf + (-inf) became NaN -- and
    // the counter added to prove it reported "none, no inf was produced in the
    // block stack" on all ten firings. The theory was wrong, the clamp never
    // fired, and a clamp on every block output is real bandwidth. The NaN is
    // born in scaled_dot_product_attention; see setAllowFP16BF16ReductionMathSDP
    // in main.cpp.

    constexpr int kBlockIdxBase = -10000;
    const auto flag_block = [&](int slot) {
        auto& tr = foxburrow::fp8::nan_trace();
        if (tr.armed.load(std::memory_order_relaxed))
            foxburrow::fp8::nan_flag_first(h, kBlockIdxBase + slot, tr.first_bad_dev);
    };
    // `emb` feeds every ResBlock, so a NaN there poisons the whole stack while
    // x itself reads clean -- and the INPUT SCAN only ever checked x, t,
    // context and added_cond, never emb.
    {
        auto& tr = foxburrow::fp8::nan_trace();
        if (tr.armed.load(std::memory_order_relaxed))
            foxburrow::fp8::nan_flag_first(emb, kBlockIdxBase - 1, tr.first_bad_dev);
    }
    flag_block(0);   // the latent as it enters, before any block

    auto run_input_block = [&](std::size_t i) {
        auto child = input_blocks[i];
        if (i == 0) {
            // input_blocks.0 is a plain Sequential containing the initial conv.
            h = child->as<torch::nn::SequentialImpl>()->forward(h);
        } else {
            h = child->as<TimestepEmbedSequentialImpl>()->forward(h, emb, context);
        }
        flag_block(static_cast<int>(i) + 1);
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
        h = output_blocks[i]->as<TimestepEmbedSequentialImpl>()->forward(h, emb, context, up_hw);
    };

    if (full_step) {
        // ---- Normal full forward (also stashes cache on the way out) ----
        for (std::size_t i = 0; i < N; ++i) {
            run_input_block(i);
            skips.push_back(h);
        }

        h = middle_block[0]->as<ResBlockImpl>()->forward(h, emb);
        h = middle_block[1]->as<SpatialTransformerImpl>()->forward(h, context);
        h = middle_block[2]->as<ResBlockImpl>()->forward(h, emb);

        for (std::size_t i = 0; i < N; ++i) {
            run_output_block(i);
            if (cache_on && static_cast<int>(i) == save_after_output) {
                // Detach + clone so the cache outlives the autograd graph
                // (we run under NoGradGuard upstream anyway, but be explicit).
                cache->cached_feature = h.detach().clone();
            }
        }
    } else {
        // ---- Cached step ----
        // Run only the outer K input_blocks (their outputs feed the outer
        // K output_blocks that survive). Skip deeper input_blocks + the
        // entire middle_block. Replace h with the cached deep feature, then
        // run the outer K output_blocks.
        for (int i = 0; i < K; ++i) {
            run_input_block(static_cast<std::size_t>(i));
            skips.push_back(h);
        }

        h = cache->cached_feature;

        for (int i = static_cast<int>(N) - K; i < static_cast<int>(N); ++i) {
            run_output_block(static_cast<std::size_t>(i));
        }
    }

    if (cache != nullptr) {
        cache->step_idx += 1;
    }

    return out->forward(h);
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
