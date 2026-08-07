#pragma once

// Native NVFP4 GEMM via at::_scaled_mm_v2, for Blackwell (sm_100 / sm_120).
//
// NVFP4 is TWO-LEVEL scaling, which is why _scaled_mm_v2 takes scale LISTS
// rather than one tensor per operand:
//   1. a per-16-element block scale in fp8_e4m3   -> ScalingType::BlockWise1x16
//   2. a per-tensor global scale in fp32          -> ScalingType::TensorWise
//
// The block scales are stored SWIZZLED into (32,4,4) tiles -- ComfyUI writes
// them that way via float.to_blocked(), and SwizzleType::SWIZZLE_32_4_4 is
// exactly that layout. So on this path the swizzle is handed to the hardware
// as-is: the software un-swizzle in nvfp4.hpp exists only for the DEQUANT path,
// which has to read scales positionally.
//
// Weights stay PACKED at 4 bits (two values per byte, Float4_e2m1fn_x2), so a
// 12B-parameter encoder is ~6 GiB resident instead of the ~24 GiB it would be
// dequantised to bf16 -- which is the whole point. Dequantising NVFP4 to bf16
// makes a model BIGGER than the fp8 copy of it, not smaller.
//
// Activations are quantised to NVFP4 per call. That is what "native" costs:
// the hardware GEMM needs BOTH operands in fp4, so weight-only fp4 is not a
// thing here -- it would be a dequant, not a native multiply.

#include <torch/torch.h>

namespace foxburrow::nvfp4 {

// True iff the device has NVFP4 tensor cores reachable through _scaled_mm_v2
// (compute capability >= 10.0: sm_100 datacentre, sm_120 consumer Blackwell).
bool has_nvfp4_tensorcores(torch::Device device);

// False once the first call has found the hardware GEMM disagreeing with
// the software dequant; nvfp4_linear then uses the dequant path.
bool native_gemm_trusted();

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


// Fused activation quantisation (nvfp4_quant.cu). Returns
//   {packed [M,K/2] u8, block_scale [M,NB] e4m3 UNswizzled, global_scale [1] f32}
// -- the block scale is NOT yet in the hardware's blocked layout; the caller
// runs to_blocked() on it (cheap; it is the small scale tensor, not the
// activation). Bit-identical target to the reference ATen path.
std::tuple<at::Tensor, at::Tensor, at::Tensor>
quant_activation_cuda(const at::Tensor& x_bf16);

}  // namespace foxburrow::nvfp4
