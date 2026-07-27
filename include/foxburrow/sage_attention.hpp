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

}  // namespace foxburrow
