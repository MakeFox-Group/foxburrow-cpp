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

#include <mutex>

namespace foxburrow::fp8 {

// ONE LOCK FOR EVERY cuBLASLt fp8/fp4 MATMUL ON A DEVICE.
//
// Measured on glucose 2026-08-21: SDXL fp8 forwards return all-NaN in ~13% of
// jobs, but ONLY with fp8 and more than one lane on the card. Weights, inputs,
// activation scales, arena memory and the cuBLASLt workspace (which is
// per-stream) were each cleared at the moment of failure. Serialising just the
// HOST-side _scaled_mm call — kernels still overlap on their own streams — took
// NaN forwards from 90 per 122 jobs to 12 per 115, and job losses to zero. That
// isolates it to host-side state inside the cuBLASLt call path being entered
// concurrently by two lanes.
//
// The residual 12 were the OTHER caller: SDXL goes through LinearImpl while
// Anima/LTX/H3 come through fp8_native, and on this card those run at the same
// time. A lock that only one of them takes is not a lock, so both take THIS
// one, keyed by device.
//
// WHAT IT ACTUALLY BUYS (controlled A/B, 1536x1536, concurrency 3, two
// replicates per arm, flood paused so the load is identical):
//
//     serialised OFF   88 gens   123 retries   1.40 per gen
//     serialised ON    96 gens    27 retries   0.28 per gen
//
// About a 5x reduction in the fault rate. It does NOT eliminate it, and the
// earlier claim that it did came from single windows that happened to be quiet.
// Per-window variance is enormous (OFF measured 0.195 and 2.447 per gen; ON
// 0.000 and 0.551), so ANY conclusion from one window here is noise — that
// mistake was made three times before the controlled test above was run.
//
// Note also what does NOT drive it: three concurrent SDXL lanes at 1024x1024
// give 0.015 retries/gen with or without video running alongside. The rate
// tracks ACTIVATION SIZE, not lane count — 1536x1536 is ~13x worse than
// 1024x1024 at identical concurrency.
//
// So the retry in pipeline.cpp, not this lock, is what keeps jobs alive; both
// arms above lost ~0 jobs. This lock only makes the underlying fault rarer.
//
// WHAT THIS LOCK IS AND IS NOT.
//
// It reliably removes the failures and costs no measured throughput, so it
// stays. But it is NOT established that it fixes a host-side race, and the
// first version of this comment said it did. Measured afterwards, per lane on
// one card: the cuBLASLt/cuBLAS handle is PER-THREAD (three lanes, three
// different handles) and the workspace is PER-STREAM (three different
// pointers). There is no shared host-side state here for two lanes to corrupt.
//
// A mutex is also just a scheduling perturbation, and so were the diagnostic
// probe kernels that suppressed the fault just as completely while serialising
// nothing on the host. The consistent reading of both results is a DEVICE-side
// concurrency fault — concurrent fp8 tensor-core matmuls from several streams
// on sm_120 — that either perturbation masks. Treat this as a workaround whose
// mechanism is not proven, and do not report it upstream as a host-side race.
//
// Held across the call only. Scope it tightly — everything else, including the
// quantise and the epilogue, stays concurrent.
[[nodiscard]] std::unique_lock<std::mutex> lt_launch_guard(int device);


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
