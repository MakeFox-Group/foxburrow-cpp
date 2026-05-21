#pragma once

// foxburrow::fp8 — native FP8 GEMM helpers backed by libtorch's
// at::_scaled_mm. Used by foxburrow::nn::Linear when a streamed model
// keeps its weight in F8_E4M3 (instead of dequantising fp8 → bf16 on
// load, which incurs ~2× GEMM cost and forfeits the Blackwell /
// Ada-Lovelace fp8 tensor-core path).
//
// Layout / dtype contract (per-tensor scaled fp8, the case the
// Comfy-Org / Tongyi-MAI fp8_mixed files emit):
//
//   weight:        (N, K)  Float8_E4M3 row-major  — the stored weight
//   weight_scale:  ()      Float32                — single per-tensor scale
//   bias:          (N,)    BFloat16 or undefined
//   input:         (..., K) BFloat16               — caller's activation
//
// fp8_scaled_linear() does:
//
//   1. Dynamic per-row activation quant: bf16 → fp8 e4m3.
//      Each row r of the flattened input gets its own scale
//      x_scale[r] = max(|x[r]|) / 448.0   (e4m3 max representable)
//   2. at::_scaled_mm( x_fp8, weight.T_fp8, x_scale, weight_scale,
//                       bias, /*out_dtype=*/bf16 )
//      → cuBLASLt fp8 GEMM with bf16 accumulator + bias add
//   3. Reshape result back to caller's leading dims.
//
// has_fp8_tensorcores(device): cudaDeviceProp lookup. Returns true
// for sm_89 (Ada), sm_90 (Hopper), sm_100/120 (Blackwell). Older
// archs MUST stay on the dequant-to-bf16 path.

#include <torch/torch.h>

#include <ATen/ops/_scaled_mm.h>

namespace foxburrow::fp8 {

// E4M3 max representable value. Used to scale activations so that the
// quantised tensor fits the e4m3 dynamic range without saturation.
inline constexpr double kE4M3Max = 448.0;

// True iff the device has fp8 tensor cores reachable via _scaled_mm.
// Cached per-device after first call to avoid repeated cudaGetDeviceProperties.
bool has_fp8_tensorcores(torch::Device device);

// Dynamic per-row activation quantisation. Given a contiguous BF16
// tensor of shape (..., K), returns:
//   .x_fp8   — same leading dims, dtype Float8_E4M3FN
//   .x_scale — shape (M, 1) Float32 where M = prod(leading dims)
//
// Per-row (not per-tensor) because activations in transformer layers
// can have very different magnitudes across tokens, and a single per-
// tensor scale would clip the high-magnitude rows or under-utilise
// the e4m3 range for low-magnitude ones.
struct QuantizedInput {
    at::Tensor x_fp8;
    at::Tensor x_scale;
};
QuantizedInput dynamic_quant_bf16_to_fp8(const at::Tensor& x_bf16);

// Native fp8 linear forward — replacement for at::linear when the
// weight is stored as fp8 + per-tensor scale.
//
// w_fp8:       (N, K) Float8_E4M3FN row-major
// w_scale:     scalar or (1,) Float32 (per-tensor scale)
// bias:        (N,) BFloat16, or undefined / empty
//
// Returns: BFloat16 (..., N)
at::Tensor fp8_scaled_linear(const at::Tensor& x_bf16,
                             const at::Tensor& w_fp8,
                             const at::Tensor& w_scale,
                             const at::Tensor& bias);

// ============================================================
// MXFP8 — Microscaling FP8 per-block (32-element groups)
// ============================================================
//
// Native MXFP8 GEMM via at::_scaled_mm_v2 with the BlockWise1x32
// recipe. Each 32-element block along K shares a single E8M0
// (fp8_e8m0fnu) scale — finer-grained than per-tensor, better
// accuracy than per-row.
//
// HARDWARE: MXFP8 GEMM requires Blackwell tensor cores
// (sm_100 datacenter / sm_120 consumer e.g. 5080). On Ada (sm_89)
// has_mxfp8_tensorcores() returns false and callers must fall
// back to dequant-to-bf16 + at::linear.
//
// has_mxfp8_tensorcores(device) — cached cudaDeviceProp lookup.
bool has_mxfp8_tensorcores(torch::Device device);

// Per-block (32 elements along last dim) dynamic activation quant.
// Returns:
//   x_fp8        (M, K)        Float8_E4M3FN   (M = product of leading dims)
//   x_scale_e8m0 (M, K/32)     Float8_E8M0FNU  (one byte per 32-elem block)
//
// K MUST be a multiple of 32. The MXFP8 spec mandates 32-element
// groups along the contraction axis; non-multiples have to be padded
// (caller's responsibility — every transformer weight matrix we care
// about has K ∈ {2560, 3840, 10240}, all multiples of 32).
struct QuantizedMXFP8Input {
    at::Tensor x_fp8;
    at::Tensor x_scale_e8m0;
};
QuantizedMXFP8Input dynamic_quant_bf16_to_mxfp8(const at::Tensor& x_bf16);

// Native MXFP8 linear forward. Like fp8_scaled_linear but uses
// per-block E8M0 scales on BOTH sides:
//
//   w_fp8:           (N, K) Float8_E4M3FN row-major
//   w_scale_e8m0:    (N, K/32) Float8_E8M0FNU per-block scales (from file)
//   bias:            (N,) BFloat16 or undefined / empty
//
// Returns BFloat16 (..., N). Only valid on devices where
// has_mxfp8_tensorcores() == true; caller MUST gate the dispatch.
at::Tensor mxfp8_scaled_linear(const at::Tensor& x_bf16,
                               const at::Tensor& w_fp8,
                               const at::Tensor& w_scale_e8m0,
                               const at::Tensor& bias);

// Convert a bf16 weight tensor (N, K) to fp8_e4m3 + per-tensor scale.
// Returns {fp8_weight, fp32_scale_scalar}. Scale is chosen so that the
// fp8 representation covers the full dynamic range of the weight:
//   scale = max(abs(w)) / 448.0  (448 = fp8_e4m3 max finite value)
// w_fp8 = round_to_fp8(w / scale)
// Reconstruct: w_bf16 ≈ w_fp8.to(bf16) * scale  (matches kernel math).
struct WeightQuantResult {
    at::Tensor w_fp8;   // (N, K) Float8_E4M3FN, on the SAME device as input
    at::Tensor scale;   // (1,) float32, on the SAME device
};
WeightQuantResult quantize_weight_to_fp8(const at::Tensor& w_bf16);

// Walk a Module and convert every 2-D LinearImpl weight (matmul-only) to
// fp8 + per-tensor scale. Stored on lin->weight_fp8 / lin->weight_scale;
// the bf16 lin->weight is replaced with a 1-element placeholder so the
// big bf16 buffer is freed (the Parameter still exists for Module
// machinery, but holds only 2 bytes of storage).
// Returns the number of Linear modules promoted.
int promote_linears_to_fp8(torch::nn::Module& root);

// Process-wide toggle for "promote SDXL UNet Linears to fp8 at load".
// Set from FoxburrowConfig::defaults::sdxl_unet_fp8 by main() once at
// startup. Defaults to false (SDXL stays bf16). The kernel is in tree
// but only fires when this is on AND the device supports fp8 (sm_89+).
void set_sdxl_unet_fp8_enabled(bool enabled);
bool sdxl_unet_fp8_enabled();

}  // namespace foxburrow::fp8
