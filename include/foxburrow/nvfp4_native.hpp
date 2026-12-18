#pragma once

// Native NVFP4 GEMM on Blackwell. Packed operands use per-16-element e4m3
// block scales and one fp32 global scale. Block scales use the hardware's
// (32,4,4) swizzle. The direct cuBLASLt boundary owns its device scalars per
// invocation, so concurrent streams and different GPUs share no mutable scalar.

#include <torch/torch.h>

#include "foxburrow/plan_dim.hpp"

namespace foxburrow::nvfp4 {

struct LinearPlan {
    int cuda_index = -1;
    std::int64_t m = 0, n = 0, k = 0;
    bool with_bias = false;
    std::size_t workspace_bytes = 0;
    std::shared_ptr<const void> algorithm;
};

// Select an algorithm from tensor metadata before quantizing activations or
// allocating its output. The algorithm owns no GPU pointers or mutable scalars.
std::shared_ptr<const LinearPlan> prepare_linear(int cuda_index,
    std::int64_t m, std::int64_t n, std::int64_t k, bool with_bias,
    std::size_t workspace_limit);

// Registers the "nvfp4_linear" operator use (plan_operator.hpp): called once by install_meta_operator_planning.
void register_nvfp4_use();

// True iff the device has NVFP4 tensor cores
// (compute capability >= 10.0: sm_100 datacentre, sm_120 consumer Blackwell).
bool has_nvfp4_tensorcores(torch::Device device);

// WEIGHT-ONLY NVFP4 GEMM (W4A16): y = x @ dequant(W)^T + bias, activations kept
// at bf16 and the 4-bit weights unpacked IN-REGISTER.
//
// This is the path for a checkpoint tagged full_precision_matrix_mult — the
// quantiser saying it was not calibrated for 4-bit activations, so the fp4
// tensor cores are off the table. The alternative that honours that,
// dequantise-then-cuBLAS, moves ~36 bits of memory traffic per parameter
// (read 4.5 packed + write 16 bf16 + read 16 back) where this moves ~4.5, and a
// once-per-job encoder is entirely weight-bandwidth-bound.
//
// `w_scale_plain` must be the UNSWIZZLED [N, K/16] e4m3 scale — see
// nvfp4_unswizzle_scale(), which callers do once at load rather than making the
// kernel walk a cuBLAS tile layout on every element.
//
// Intended for SKINNY M (tokens << N,K). Above a few hundred rows the
// arithmetic starts to dominate and dequant + cuBLAS is faster.
at::Tensor nvfp4_w4a16_linear(const at::Tensor& x_bf16,
                              const at::Tensor& w_fp4,
                              const at::Tensor& w_scale_plain,
                              float global_scale,
                              const at::Tensor& bias);

// y = x @ W^T + bias, with W held as packed NVFP4.
//
//   x                  [..., K]  bf16
//   w_fp4              [N, K/2]  uint8 / Float4_e2m1fn_x2, packed
//   w_block_scale      fp8_e4m3, SWIZZLED (32,4,4) exactly as stored
//   w_global_scale     fp32 scalar (weight_scale_2)
//
// Returns bf16 [..., N].
at::Tensor nvfp4_linear(const at::Tensor& x_bf16,
                        const at::Tensor& w_fp4,
                        const at::Tensor& w_block_scale,
                        const at::Tensor& w_global_scale,
                        const at::Tensor& bias);


// Fused device dequantization; CPU/Meta conversion remains in nvfp4.cpp.
at::Tensor dequantize_cuda(const at::Tensor& packed, const at::Tensor& scale,
                          float global_scale, std::int64_t input_width, bool blocked_scale);

// The hardware's block-scale tiles (128 rows by 4 columns) a block-scale tensor fills: how many there are
// each way. The tensor is [row_tiles * 128, column_tiles * 4].
struct ScaleTiles {
    plan::Dim row_tiles, column_tiles;
};

// Fused activation quantisation (nvfp4_quant.cu). Returns
//   {packed [M,K/2] u8, block_scale [M,NB] e4m3 UNswizzled, global_scale [1] f32}
// -- the block scale is NOT yet in the hardware's blocked layout; the caller
// swizzles it (cheap; it is the small scale tensor, not the
// activation). Bit-identical target to the reference ATen path.
// With `tiles`, the block scale is made at whole tiles, [ceil(M/128)*128, ceil(NB/4)*4], its rows and
// columns past [M, NB] zeros, and `tiles` says how many: what the GEMM's swizzle wants, for every M
// alike (an aligned M and an unaligned one allocate the same things, so a plan has no "is M a multiple
// of 128" branch to split on: plan design E20).
std::tuple<at::Tensor, at::Tensor, at::Tensor>
quant_activation_cuda(const at::Tensor& x_bf16, ScaleTiles* tiles = nullptr);

}  // namespace foxburrow::nvfp4
