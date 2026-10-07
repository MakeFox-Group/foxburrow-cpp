#pragma once
// Region kernels for the Anima (Cosmos) DiT block: every chain of small
// operators between two library calls as one launch.
//
// A block runs three "LayerNorm, then adaLN modulate" chains and, per
// attention, a "q/k RMSNorm, weight, RoPE, transpose" chain on each of q and
// k. As stock operators those are an fp32 upcast, the norm, a downcast and
// three elementwise passes for the first, and about sixteen launches with
// several fp32 temporaries twice the activation's size for the second. Each
// kernel here reads its input once, keeps the fp32 arithmetic in registers
// and writes once, rounding to the activation dtype at exactly the points the
// operator chain rounds, so the result differs from the chain only by the
// summation order of the fp32 reductions.
//
// These functions launch kernels and nothing else: no autograd. The backward
// kernels are the analytic derivatives of the forward ones (the rounding
// steps are treated as identity); cosmos_dit.cpp records them.
//
// CUDA tensors run; Meta tensors return outputs of the right shape and
// allocate exactly what the CUDA path allocates, so a planning replay sees
// the same storage.

#include <torch/torch.h>

#include <utility>

namespace foxburrow::fused {

// Whether x can take the kernels at all (CUDA or Meta; bf16, fp16 or fp32).
bool anima_fused_supported(const torch::Tensor& x);
// q/k rows are one warp each: the head width must be a multiple of 64, at
// most 256.
bool qk_norm_rope_supported(const torch::Tensor& x);

// y = LayerNorm(x) * (1 + scale) + shift, LayerNorm without affine over the
// last dimension. x [B, L, D]; scale and shift [B, 1, D] in x's dtype.
// `stats`, when given, receives fp32 [B*L, 2]: each row's mean and
// reciprocal standard deviation, which the backward kernels read.
torch::Tensor layer_norm_mod(const torch::Tensor& x, const torch::Tensor& scale,
                             const torch::Tensor& shift, double eps,
                             torch::Tensor* stats = nullptr);

// The gated residual ahead of the next sub-block fused into its norm:
// x' = x + gate * update (gate [B, 1, D]), then y as above from x'. Returns
// {x', y}. One read of x and update, two writes. `stats` as above, of x'.
std::pair<torch::Tensor, torch::Tensor> residual_layer_norm_mod(
    const torch::Tensor& x, const torch::Tensor& gate, const torch::Tensor& update,
    const torch::Tensor& scale, const torch::Tensor& shift, double eps,
    torch::Tensor* stats = nullptr);

// The same for a plain residual ahead of an affine LayerNorm (SDXL's
// transformer block): x' = x + update, y = LayerNorm(x') * weight + bias,
// weight and bias [D] in x's dtype, applied in fp32 with one store as the
// stock operator applies them.
std::pair<torch::Tensor, torch::Tensor> residual_layer_norm_affine(
    const torch::Tensor& x, const torch::Tensor& update, const torch::Tensor& weight,
    const torch::Tensor& bias, double eps, torch::Tensor* stats = nullptr);

// The backward of either residual form, one kernel. x is the sum x', `grad`
// the gradient of y, `carry` (may be undefined) the gradient x' receives from
// its other reader; `scale` is the modulate scale, or with `affine` the
// LayerNorm weight. Returns {d/dx, d/dupdate}: the norm's input gradient plus
// carry, and that times gate. Without a gate the two are the same and the
// second is undefined.
std::pair<torch::Tensor, torch::Tensor> residual_layer_norm_backward(
    const torch::Tensor& x, const torch::Tensor& scale, bool affine, const torch::Tensor& stats,
    const torch::Tensor& grad, const torch::Tensor& carry, const torch::Tensor& gate);

// d/dx of layer_norm_mod, given the gradient of y.
torch::Tensor layer_norm_mod_backward_input(const torch::Tensor& x, const torch::Tensor& scale,
                                            const torch::Tensor& stats, const torch::Tensor& grad);
// d/dscale and d/dshift of layer_norm_mod, each [B, 1, D] in x's dtype,
// reduced over the L rows in fp32 in a fixed order.
std::pair<torch::Tensor, torch::Tensor> layer_norm_mod_backward_mod(
    const torch::Tensor& x, const torch::Tensor& stats, const torch::Tensor& grad);

// q or k for attention: RMSNorm over the head width, times `weight` [Dh],
// then the split-half rotation with cos/sin [L, Dh] (fp32) when they are
// defined, written directly as [B, H, L, Dh]. x is [B, L, H, Dh].
torch::Tensor qk_norm_rope(const torch::Tensor& x, const torch::Tensor& weight,
                           const torch::Tensor& cos, const torch::Tensor& sin, double eps);
// d/dx of qk_norm_rope: grad is [B, H, L, Dh], the result [B, L, H, Dh].
torch::Tensor qk_norm_rope_backward(const torch::Tensor& x, const torch::Tensor& weight,
                                    const torch::Tensor& cos, const torch::Tensor& sin,
                                    const torch::Tensor& grad, double eps);

}  // namespace foxburrow::fused
