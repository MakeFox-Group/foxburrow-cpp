#pragma once
#include <ATen/core/Tensor.h>

#include <utility>

namespace foxburrow::fused {
// How a call's three phases (per-tile sums, the tiles of a group combined,
// the elementwise pass) are launched. They give the same bits in every form.
//   Tiles        three launches;
//   Block        one launch, one block per (sample, group); only for groups
//                of at most one tile (4096 elements);
//   Cooperative  one launch whose blocks meet between phases; needs its grid
//                co-resident on the card.
// Automatic takes Block where it applies, else Tiles; Cooperative only when
// asked for.
enum class GroupNormLaunch { Automatic, Tiles, Block, Cooperative };

// CUDA and metadata use the same three storage allocations. Input/output are
// NHWC physical storage with logical N,C,H,W dimensions. FP32 Welford moments;
// an optional SiLU preserves normalization's input-dtype rounding first.
// `statistics`, when given, receives the forward's fp32 [N, groups, 2] (mean
// and reciprocal deviation per sample and group), which the backward reads.
at::Tensor group_norm_nhwc(const at::Tensor& input, const at::Tensor& weight,
    const at::Tensor& bias, int64_t groups, double eps, bool silu,
    at::Tensor* statistics = nullptr, GroupNormLaunch form = GroupNormLaunch::Automatic);
// The input gradient of group_norm_nhwc (its affine parameters are frozen),
// given the gradient of its output. The forward's phases and two small fp32
// scratch tensors; the forward's activation is recomputed from the input and
// `statistics`, so nothing else is kept. Launches only; the caller records
// it.
// group_norm_nhwc with SiLU, written as e4m3 for a convolution that reads e4m3
// (sdxl_fp8::conv): returns {output, scale}, the output NHWC like the input,
// kFloat8_e4m3fn, holding value / scale, and scale one fp32 on the device. The
// values are group_norm_nhwc's (each rounded to the input dtype first); the
// scale is a bound on their magnitude / 448 found from each group's input
// range, so nothing saturates. Inference only: no statistics, no backward.
// CUDA and metadata allocate the same tensors. int8: kChar output instead,
// value / scale rounded to nearest even, scale = bound / 127.
std::pair<at::Tensor, at::Tensor> group_norm_silu_nhwc_fp8(const at::Tensor& input,
    const at::Tensor& weight, const at::Tensor& bias, int64_t groups, double eps, bool int8 = false);
at::Tensor group_norm_nhwc_backward(const at::Tensor& input, const at::Tensor& weight,
    const at::Tensor& bias, const at::Tensor& statistics, const at::Tensor& grad,
    int64_t groups, bool silu, GroupNormLaunch form = GroupNormLaunch::Automatic);
}
