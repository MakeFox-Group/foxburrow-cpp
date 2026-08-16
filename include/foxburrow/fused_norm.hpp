#pragma once
// Fused RMSNorm(+weight): y = x * rsqrt(mean(x^2) + eps) [* w], fp32
// accumulation, one kernel. Drop-in for the DiT's rms_norm_w() torch-op chain
// -- see src/fused_norm.cu for why (the elementwise soup was ~27% of GPU time).

#include <torch/torch.h>

namespace foxburrow::fused {

// `w` may be undefined/empty (no elementwise affine). Any float dtype in
// {bf16, f16, f32}; output matches input dtype. CUDA only.
torch::Tensor rms_norm_w_fused(const torch::Tensor& x, const torch::Tensor& w,
                               double eps);

}  // namespace foxburrow::fused
