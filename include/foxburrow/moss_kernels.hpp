#pragma once

// Fused kernels for the MOSS-Image family: the Qwen3.5 text encoder's Gated
// DeltaNet layers and the DiT's per-token chains. Every function takes CUDA or
// Meta tensors; on Meta it allocates exactly the tensors the CUDA path
// allocates, so a metadata replay prices the same storage.

#include <torch/torch.h>

namespace foxburrow::moss {

// Causal depthwise conv1d (kernel width K, left zero padding K-1) followed by
// SiLU, over the first `channels` columns of `x` [T, row_stride] (bf16, rows
// may be a column slice of a wider projection). `weight` [channels, 1, K] or
// [channels, K], any float dtype. fp32 math, bf16 output [T, channels]
// contiguous.
torch::Tensor causal_conv_silu(const torch::Tensor& x, const torch::Tensor& weight);

// The whole Gated DeltaNet core for one prompt, prefill, one launch:
//
//   q, k = l2norm(conv[:, :Hk*Dk]), l2norm(conv[:, Hk*Dk:2*Hk*Dk])   (eps 1e-6)
//   q *= Dk^-0.5 ; value head h reads key head h / (Hv / Hk)
//   beta = sigmoid(b),  g = -exp(A_log) * softplus(a + dt_bias)
//   S <- S * exp(g);  delta = (v - S^T k) * beta;  S <- S + k delta^T;  o = S^T q
//   out = rmsnorm(o) * norm_weight * silu(z)                              (eps)
//
// `conv` [T, 2*Hk*Dk + Hv*Dv] bf16 (causal_conv_silu's output), `ab` [T, 2*Hv]
// = [a | b] bf16, `z` [T, Hv*Dv] (any row stride), A_log/dt_bias/norm_weight
// any float dtype. The recurrent state is fp32 and never leaves registers.
// Returns bf16 [T, Hv*Dv]. Dk == Dv == 128 is the only supported width.
torch::Tensor gated_delta_prefill(const torch::Tensor& conv, const torch::Tensor& ab,
                                  const torch::Tensor& z, const torch::Tensor& A_log,
                                  const torch::Tensor& dt_bias, const torch::Tensor& norm_weight,
                                  int64_t key_heads, int64_t value_heads, double eps);

// SITU, the DiT's soft-capped gated activation, on the fused [hidden | gate]
// projection `hg` [..., 2F]:
//   out = 4 tanh(gate / 4) sigmoid(gate) * 25 tanh(hidden / 25)
// fp32 math, output in hg's dtype, [..., F].
torch::Tensor situ(const torch::Tensor& hg);

// q or k of one attention, ready for SDPA: per-head RMSNorm (weight [D]) and the
// split-half rotary embedding, transposed to [1, H, N, D] contiguous.
//
// `x` [N, >= col + H*D] is a row-major view whose columns [col, col + H*D) hold
// this projection (a slice of a fused qkv output). `cos`/`sin` [N, D/2] fp32:
// rotated = x * cos + rotate_half(x) * sin, pairs (i, i + D/2). D == 128.
torch::Tensor qk_norm_rope(const torch::Tensor& x, int64_t col, int64_t heads,
                           const torch::Tensor& weight, const torch::Tensor& cos,
                           const torch::Tensor& sin, double eps);

// Modulated RMSNorm, the DiT's adaLN: out = rmsnorm(x) * weight * (1 + scale) + shift,
// one row per token. `x` [N, C] fp32 or bf16 (the residual stream is fp32),
// `weight` [C], `scale`/`shift` [C] (one modulation for every token), any float
// dtype. fp32 math; the normalised value is rounded to x's dtype before the
// weight, as the reference's norm returns x's dtype. Output `out_dtype` [N, C].
// `round_normed_bf16`: the release's bf16 RMSNorm even when x is fp32 (its
// first block, whose residual is still bf16): the normalised value and its
// product with the weight each rounded to bf16 before the modulation.
torch::Tensor rms_norm_modulate(const torch::Tensor& x, const torch::Tensor& weight,
                                const torch::Tensor& scale, const torch::Tensor& shift,
                                double eps, c10::ScalarType out_dtype, bool round_normed_bf16 = false);

}  // namespace foxburrow::moss
