#pragma once

// SageAttention2++ (INT8-QK / FP8-PV) attention for the Anima Cosmos DiT.
//
// Replaces at::scaled_dot_product_attention for the UNMASKED self/cross attention
// with a quantized FlashAttention-style kernel: Q,K → INT8 (per-warp, with K-mean
// smoothing), P·V → FP8 (E4M3) with the fp32+fp16 two-level "++" accumulate. The
// softmax is FP32-online inside the kernel. Ported 1:1 from thu-ml/SageAttention's
// sm89 fp8 path (sm_89 Ada + sm_120 Blackwell share this kernel).
//
// Scope: the attention CORE only — RoPE / QK-RMSNorm are applied by the caller
// BEFORE this, and the linear projections keep our existing static-fp8 GEMM. The
// masked regional path stays on bf16 SDPA (this kernel is maskless/causal-only).

#include "foxburrow/plan_dim.hpp"

#include <torch/torch.h>

namespace foxburrow {

// ---------------------------------------------------------------------------
// HARDWARE GATE
// ---------------------------------------------------------------------------
// True iff `device` can actually EXECUTE this kernel. FP8 (E4M3) tensor-core
// instructions were introduced with sm_89 (Ada); Ampere and older have no such
// hardware, so on those cards the kernel is unrunnable no matter what the INI
// says and no matter which architectures the binary was compiled for.
//
// This matters because getting it wrong does not degrade gracefully. Dispatching
// FP8 work to an Ampere card raises a sticky CUDA context fault, which takes the
// whole GPU out of rotation until foxburrowd restarts — one job costs a card for
// hours. Maltose lost its 3090 Ti that way.
//
// Result is cached per device, so this is a relaxed atomic load on the hot path.
bool sage_fp8_supported(const torch::Device& device);

// Registers the "sage" operator use (plan_operator.hpp): called once by install_meta_operator_planning.
void register_sage_use();

// Quantized attention. q,k,v are [B, H, L, D] in fp16/bf16, HND layout, with a
// contiguous last dim; head_dim D must be 64 or 128 (Anima = 128). Returns [B,H,L,D]
// in the SAME dtype as the inputs. sm_scale <= 0 ⇒ 1/sqrt(D). is_causal=false for
// the (bidirectional) image DiT. Not for masked/regional attention.
//
// SAFE BY CONSTRUCTION: if the device cannot run FP8 (see sage_fp8_supported)
// this transparently returns bf16/fp16 SDPA instead of launching. Callers should
// still check the predicate so the fast path is chosen deliberately, but a caller
// that forgets loses speed rather than a GPU. That asymmetry is the point: the
// previous design put the gate entirely on the caller, no caller ever called it,
// and the guard was later pruned as dead code — leaving nothing at all.
torch::Tensor sage_attn_fp8(const torch::Tensor& q,
                            const torch::Tensor& k,
                            const torch::Tensor& v,
                            bool   is_causal = false,
                            double sm_scale  = 0.0);

// The same attention token-major: q, k, v and the result are [B, L, H, D] (contiguous
// last dim), the layout a projection's [B, L, H*D] output already has, so no transposes or
// copies are made either way. No log-sum-exp. Falls back to SDPA as sage_attn_fp8 does.
torch::Tensor sage_attn_fp8_nhd(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                                bool is_causal = false, double sm_scale = 0.0);

// The same attention for inputs the caller hands over: q, k and v ([B, H, L, D],
// contiguous) are RESET here as soon as each has been quantised, so the kernel
// runs beside the int8/fp8 copies alone rather than the three originals too
// (ComfyUI's int8 attention takes single-owner inputs the same way). On a card
// without FP8 the inputs are left as they are and the SDPA result is returned.
torch::Tensor sage_attn_fp8_owned(torch::Tensor& q, torch::Tensor& k, torch::Tensor& v,
                                  bool is_causal = false, double sm_scale = 0.0);

// The same attention, ALSO returning each query row's log-sum-exp of the scaled
// scores in NATURAL-log units, [B, H, L] fp32. Two partial attentions of one
// query over disjoint key sets (o1, l1) and (o2, l2) combine exactly as
//   m = max(l1, l2);  w_i = exp(l_i - m);  o = (o1 w1 + o2 w2) / (w1 + w2)
// which is what lets a windowed attention attend its global keys once for all
// queries and its window keys per chunk (h3_vdn.cpp) instead of re-quantising
// the globals with every chunk. Falls back to the flash SDPA on cards without
// FP8, whose logsumexp is natural-log already.
std::pair<torch::Tensor, torch::Tensor>
sage_attn_fp8_lse(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                  bool is_causal = false, double sm_scale = 0.0);

// Block-sparse SageAttention2++ for the VDN windowed softmax (h3_vdn.hpp):
// q, k, v [S, H, D] (token-major) over the WHOLE packed sequence, quantised
// once; returns [S, H, D]. Row i's
// key set is: everything, if i is a global row (outside the video), in frame 0
// or in frame F-1; otherwise the globals + frame 0 + frame F-1 + the rows of
// its chunk window [(c-R)K, (c+R+1)K-1] frames, c = chunk of i's frame. One
// exact single-pass softmax per row -- no partial merge. Each 128-row query
// block visits only the 64-row key blocks its rows' key sets touch. REQUIRES
// sage_fp8_supported(): throws otherwise (the caller has a dense fallback).
// The row counts are Dims (a plan trace's formulas, design B11); the frames and the window are plain.
struct SageWindowSpec {
    plan::Dim video_start, tokens_per_frame;
    int64_t num_frames, chunk, radius;
};
torch::Tensor sage_attn_fp8_vdn_window(const torch::Tensor& q, const torch::Tensor& k,
                                       const torch::Tensor& v, const SageWindowSpec& spec,
                                       double sm_scale = 0.0);

// Block-sparse SageAttention2++ for Veda (h3_veda.hpp): q, k, v [N, H, D] in
// TILE ORDER (N whole 128-row tiles: num_video_tiles video tiles, then the
// global tiles; a tile's real rows are a prefix), quantised once; returns
// [N, H, D]. A video query tile attends the key tiles listed for it plus every
// global tile; a global query tile attends everything. tile_index / tile_count
// / block_valid / seg1_width are as src/sage/qattn/veda_attn.h describes them.
// One exact single-pass softmax per row. REQUIRES sage_fp8_supported().
torch::Tensor sage_attn_fp8_veda(const torch::Tensor& q, const torch::Tensor& k,
                                 const torch::Tensor& v, const torch::Tensor& tile_index,
                                 const torch::Tensor& tile_count, const torch::Tensor& block_valid,
                                 int64_t num_video_tiles, int64_t seg1_width,
                                 double sm_scale = 0.0);

// Merge two partial attentions over disjoint key sets (see sage_attn_fp8_lse).
// o1, o2 [B,H,L,D] (same dtype); l1, l2 [B,H,L] fp32 natural-log. Returns
// [B,H,L,D] in o1's dtype.
torch::Tensor merge_attention_partials(const torch::Tensor& o1, const torch::Tensor& l1,
                                       const torch::Tensor& o2, const torch::Tensor& l2);

}  // namespace foxburrow
