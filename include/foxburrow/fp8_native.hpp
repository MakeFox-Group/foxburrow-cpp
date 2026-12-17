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

// fp8 GEMM ACCUMULATION MODE.
//
// use_fast_accum=false selects cuBLASLt's higher-precision fp8 accumulation,
// which is a DIFFERENT kernel family from the fast path. The residual SDXL NaN
// is now bracketed to exactly this call: it needs fp8 AND more than one lane on
// the card, both measured at matched sample sizes on one build —
//
//     fp8 ON,  3 lanes   192 generations   14 retries
//     fp8 OFF, 3 lanes   193 generations    0 retries
//     fp8 ON,  1 lane    214 generations    0 retries
//
// with weights, activation scales, inputs, pins, calibration state, the arena's
// deferred-free discipline and the cuBLASLt handle/workspace all eliminated by
// direct measurement. What is left is the GEMM itself under concurrent streams,
// The accumulation mode was tested against that bracket and is NOT the cause:
// fast_accum=true gave 12 retries in 122 generations against 14 in 192 with it
// off — no improvement, and it costs accuracy. Left false.
inline constexpr bool kFp8FastAccum = false;
// (One mode for every fp8 GEMM, scaled_gemm's: the H3 VDN out-projection follows it too; tools/vdn_bench
// times both modes for that layer.)

// The one fp8 GEMM every native fp8 linear runs (LinearImpl's promoted and recorded paths, fp8_scaled_linear):
// out[M, N] = (x_fp8 * x_scale) @ (w_fp8 * w_scale)^T (+ bias) in out_dtype, through _scaled_mm (w_fp8 (N, K)
// row-major: its .t() is the column-major second operand, no copy). On a Meta x (a plan's trace) the same
// [M, N] result is made and nothing runs (_scaled_mm has no Meta kernel). w_scale: (1,) fp32.
at::Tensor scaled_gemm(const at::Tensor& x_fp8, const at::Tensor& x_scale, const at::Tensor& w_fp8,
                       const at::Tensor& w_scale, const std::optional<at::Tensor>& bias,
                       c10::ScalarType out_dtype);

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

// MXFP8 support was removed 2026-05-22 — never produced correct output
// in production. The Blackwell sm_120 (5080) path hit a `_scaled_mxfp8_mxfp8`
// scale_a dimension mismatch and the sm_89 (4070-Super) fallback silently
// produced solid-black outputs because the BlockPrefetcher's generic
// per-tensor dequant couldn't apply per-block E8M0 scales correctly.
// Per-tensor fp8 (above) stays — Qwen3 and Z-Image fp8 files work via
// the BlockPrefetcher's dequant-to-bf16 path.
//
// Weight-only fp8 (quantize_weight_to_fp8 etc.) was removed earlier
// per docs/redesign/PLAN.md §8 Q10. The remaining fp8 surface is
// fp8_scaled_linear above + the BlockPrefetcher's dequant path.

}  // namespace foxburrow::fp8
