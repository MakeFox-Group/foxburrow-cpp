#pragma once
#include <ATen/core/Tensor.h>

namespace foxburrow::fused {
// CUDA and metadata use the same three storage allocations. Input/output are
// NHWC physical storage with logical N,C,H,W dimensions. FP32 Welford moments;
// an optional SiLU preserves normalization's input-dtype rounding first.
// `statistics`, when given, receives the forward's fp32 [N, groups, 2] (mean
// and reciprocal deviation per sample and group), which the backward reads.
at::Tensor group_norm_nhwc(const at::Tensor& input, const at::Tensor& weight,
    const at::Tensor& bias, int64_t groups, double eps, bool silu,
    at::Tensor* statistics = nullptr);
// The input gradient of group_norm_nhwc (its affine parameters are frozen),
// given the gradient of its output. Three launches and two small fp32
// scratch tensors, as the forward; the forward's activation is recomputed
// from the input and `statistics`, so nothing else is kept. Launches only;
// the caller records it.
at::Tensor group_norm_nhwc_backward(const at::Tensor& input, const at::Tensor& weight,
    const at::Tensor& bias, const at::Tensor& statistics, const at::Tensor& grad,
    int64_t groups, bool silu);
}
