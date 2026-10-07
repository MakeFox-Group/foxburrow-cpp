#pragma once
// Fused RMSNorm(+weight): y = x * rsqrt(mean(x^2) + eps) [* w], fp32
// accumulation, one kernel. Drop-in for the DiT's rms_norm_w() torch-op chain
// -- see src/fused_norm.cu for why (the elementwise soup was ~27% of GPU time).

#include <torch/torch.h>

namespace foxburrow::fused {

// Which kernel form normalises the rows. Automatic takes the narrow form (one
// warp per row, eight rows per block) for rows of at most 256 elements and
// the wide form (one block per row) otherwise; the two give the same bits.
// The others force a form, for comparing them.
enum class RmsNormRows { Automatic, Wide, Narrow };

// `w` may be undefined/empty (no elementwise affine). Any float dtype in
// {bf16, f16, f32} for x and, independently, for w, which is read as stored;
// output matches input dtype. CUDA only.
torch::Tensor rms_norm_w_fused(const torch::Tensor& x, const torch::Tensor& w,
                               double eps, RmsNormRows form = RmsNormRows::Automatic);

// Norm + adaLN modulate in one pass: y = rmsnorm(x)[*w] * (1 + scale[m]) +
// shift[m], m = row_map[row]. scale/shift are [M, cols] (any float dtype,
// read as stored when they share one), row_map int32 [rows] on device.
torch::Tensor rms_norm_mod_fused(const torch::Tensor& x, const torch::Tensor& w,
                                 double eps, const torch::Tensor& scale_rows,
                                 const torch::Tensor& shift_rows,
                                 const torch::Tensor& row_map);

// d/dx of either norm given the gradient of its output, in x's dtype: the
// plain norm with `scale_rows` undefined, the modulated one with the scale
// and row map its forward read (the shift has no part in it). The weight,
// scale and shift are frozen: no gradient for them. One kernel; launches
// only, the caller records it.
torch::Tensor rms_norm_backward(const torch::Tensor& x, const torch::Tensor& w, double eps,
                                const torch::Tensor& grad, const torch::Tensor& scale_rows = {},
                                const torch::Tensor& row_map = {});

// SwiGLU: out = silu(h[..., :ffn]) * h[..., ffn:]. One kernel, one read of
// h, one write. bf16/f16/f32, fp32 math.
torch::Tensor swiglu_fused(const torch::Tensor& h, int64_t ffn);
// d/dh of swiglu_fused given the gradient of its output: [..., 2*ffn], one
// kernel. Launches only; the caller records it.
torch::Tensor swiglu_fused_backward(const torch::Tensor& h, const torch::Tensor& grad, int64_t ffn);

// GEGLU: h[..., :ffn] * gelu(h[..., ffn:]), using exact erf GELU.
// Preserve the GELU intermediate's input-dtype rounding before multiplying.
// Metadata planning and execution both allocate only the final output.
torch::Tensor geglu_fused(const torch::Tensor& h, int64_t ffn);
// d/dh of geglu_fused given the gradient of its output: [..., 2*ffn], one
// kernel. Launches only; the caller records it.
torch::Tensor geglu_fused_backward(const torch::Tensor& h, const torch::Tensor& grad, int64_t ffn);

}  // namespace foxburrow::fused
