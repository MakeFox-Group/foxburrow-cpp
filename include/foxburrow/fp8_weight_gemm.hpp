#pragma once

// foxburrow::fp8_weight_gemm
//
// Hand-rolled CUDA GEMM:
//   Y[M, N] = X[M, K] @ W[N, K].T + bias[N]
//
// Weight is fp8_e4m3 in HBM, activation/output are bf16. Cast happens
// in shared memory just before the bf16 tensor-core MMA — HBM weight
// bandwidth halved, no scratch bf16 weight tensor ever materialised.
//
// Shape constraints:
//   • M ≥ 1 (any, tail handled with zero-pad)
//   • N % 64 == 0
//   • K % 32 == 0
//   • All SDXL UNet Linears satisfy these (K ∈ {640,1280,2048,2560,5120},
//     N ∈ {640,1280,2560,5120,10240}).
//
// Per-tensor `scale` is multiplied into the dequanted weight; pass 1.0f
// when the weight file stores e4m3 with no explicit scale (Z-Image DiT,
// and our SDXL fp8 conversion).

#include <torch/types.h>

namespace foxburrow {

// Launch the kernel. All tensors must be CUDA, contiguous, row-major.
// `x` and `bias` (if defined) are bf16; `w_fp8` is Float8_E4M3FN; output
// `y` is bf16. Returns synchronously after enqueueing the kernel.
void fp8_weight_gemm(
    const at::Tensor& x,        // [M, K] bf16
    const at::Tensor& w_fp8,    // [N, K] fp8_e4m3
    const at::Tensor& bias,     // [N] bf16, may be undefined
    at::Tensor& y,              // [M, N] bf16 (must be pre-allocated)
    float scale);

}  // namespace foxburrow
