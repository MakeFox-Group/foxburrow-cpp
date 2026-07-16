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

#include <torch/torch.h>

namespace foxburrow {

// True iff the Sage kernels were compiled in (always true in this build; kept as a
// hook so the caller can fall back to SDPA without an #ifdef).
// (sage_available REMOVED — declared and defined, zero call sites.)

// Quantized attention. q,k,v are [B, H, L, D] in fp16/bf16, HND layout, with a
// contiguous last dim; head_dim D must be 64 or 128 (Anima = 128). Returns [B,H,L,D]
// in the SAME dtype as the inputs. sm_scale <= 0 ⇒ 1/sqrt(D). is_causal=false for
// the (bidirectional) image DiT. Not for masked/regional attention.
torch::Tensor sage_attn_fp8(const torch::Tensor& q,
                            const torch::Tensor& k,
                            const torch::Tensor& v,
                            bool   is_causal = false,
                            double sm_scale  = 0.0);

}  // namespace foxburrow
