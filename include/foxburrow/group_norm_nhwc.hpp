#pragma once
#include <ATen/core/Tensor.h>

namespace foxburrow::fused {
// CUDA and metadata use the same three storage allocations. Input/output are
// NHWC physical storage with logical N,C,H,W dimensions. FP32 Welford moments;
// an optional SiLU preserves normalization's input-dtype rounding first.
at::Tensor group_norm_nhwc(const at::Tensor& input, const at::Tensor& weight,
    const at::Tensor& bias, int64_t groups, double eps, bool silu);
}
