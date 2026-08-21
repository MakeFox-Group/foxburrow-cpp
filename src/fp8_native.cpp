#include "foxburrow/fp8_native.hpp"

#include "foxburrow/no_init_layers.hpp"

#include <ATen/BlasBackend.h>
#include <ATen/ops/_scaled_mm_v2.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <atomic>
#include <mutex>
#include <unordered_map>

#include <array>

namespace foxburrow::fp8 {

// See fp8_native.hpp for why this exists and what it measured.
std::unique_lock<std::mutex> lt_launch_guard(int device) {
    static std::array<std::mutex, 16> mu;
    if (device < 0 || device >= static_cast<int>(mu.size()))
        return {};
    return std::unique_lock<std::mutex>(mu[device]);
}


namespace {

// Cache of per-device fp8 support. cudaGetDeviceProperties isn't
// free — it queries the driver and walks an internal table — so cache
// it after the first lookup. Compute capability check:
//   sm_89  (Ada / 4090, 4070-series): fp8 e4m3 supported
//   sm_90  (Hopper / H100):           fp8 + native MXFP8
//   sm_100 (Blackwell datacenter):    fp8 + MXFP8 + NVFP4
//   sm_120 (Blackwell consumer / 5080/5090): same
std::mutex g_caps_mu;
std::unordered_map<int, bool> g_caps_cache;

bool device_supports_fp8(int device_idx) {
    {
        std::lock_guard lk(g_caps_mu);
        auto it = g_caps_cache.find(device_idx);
        if (it != g_caps_cache.end()) return it->second;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device_idx) != cudaSuccess) {
        std::lock_guard lk(g_caps_mu);
        g_caps_cache[device_idx] = false;
        return false;
    }
    const int sm = prop.major * 10 + prop.minor;
    const bool supported = (sm >= 89);
    std::lock_guard lk(g_caps_mu);
    g_caps_cache[device_idx] = supported;
    return supported;
}

}  // namespace

bool has_fp8_tensorcores(torch::Device device) {
    if (!device.is_cuda()) return false;
    return device_supports_fp8(device.index());
}

QuantizedInput dynamic_quant_bf16_to_fp8(const at::Tensor& x_bf16) {
    // Per-tensor activation quant. The libtorch _scaled_mm wants
    // scale_a as either a scalar or a 1-D tensor matching M; per-tensor
    // (single value) is the simplest path and works on every backend.
    // Per-row would give slightly better accuracy on outlier rows but
    // some libtorch backends only accept (1,) here — start with the
    // universal path.
    const int64_t K = x_bf16.size(-1);
    auto x_flat = x_bf16.reshape({-1, K});             // (M, K) bf16
    auto x_fp32 = x_flat.to(torch::kFloat32);           // (M, K) fp32

    auto amax = x_fp32.abs().amax().clamp_min(1e-12);   // scalar
    auto x_scale = (amax / kE4M3Max).reshape({1});      // (1,) fp32

    auto x_normed = (x_fp32 / x_scale).clamp(-kE4M3Max, kE4M3Max);
    auto x_fp8 = x_normed.to(c10::kFloat8_e4m3fn);      // (M, K) fp8

    return { x_fp8, x_scale };
}

at::Tensor fp8_scaled_linear(const at::Tensor& x_bf16,
                             const at::Tensor& w_fp8,
                             const at::Tensor& w_scale,
                             const at::Tensor& bias)
{
    TORCH_CHECK(x_bf16.dim() >= 2,
                "fp8_scaled_linear: input must have rank ≥ 2 (..., K)");
    TORCH_CHECK(w_fp8.dim() == 2,
                "fp8_scaled_linear: weight must be 2-D (N, K)");
    TORCH_CHECK(w_scale.defined() && w_scale.numel() == 1,
                "fp8_scaled_linear: weight_scale must be scalar per-tensor");

    const auto orig_sizes = x_bf16.sizes().vec();
    const int64_t K = orig_sizes.back();
    const int64_t N = w_fp8.size(0);
    TORCH_CHECK(w_fp8.size(1) == K,
                "fp8_scaled_linear: weight in-dim must match input last dim");

    auto quant = dynamic_quant_bf16_to_fp8(x_bf16);  // (M, K) fp8, (M, 1) fp32

    // _scaled_mm expects the SECOND operand in column-major layout.
    // weight is stored as (N, K) row-major → weight.t() is (K, N) with
    // strides (1, K), which IS column-major. No copy.
    auto w_t = w_fp8.t();

    // Per-tensor weight scale fed as a 1-element fp32 tensor.
    auto w_scale_f32 = w_scale.to(torch::kFloat32).reshape({1});

    // bias may be undefined (no-bias projection) or empty (libtorch's
    // "registered but unset" sentinel for our LinearImpl). Treat both
    // as no-bias.
    std::optional<at::Tensor> bias_opt;
    if (bias.defined() && bias.numel() > 0) {
        bias_opt = bias.scalar_type() == torch::kBFloat16
            ? bias : bias.to(torch::kBFloat16);
    }

    // NOT taken here, and that is a measurement, not an oversight.
    //
    // Serialising the SDXL side alone removed every NaN job loss for ~6%
    // throughput (115 gens/9min against 122 unserialised, 12 retries against
    // 90). Adding this call site — which the video families come through, so
    // image and video then contend for one lock — dropped throughput to 38
    // gens in the same window and did NOT reduce the residual retries. So the
    // cost is real and the benefit is not. The retry in pipeline.cpp covers
    // what is left.
    auto out = at::_scaled_mm(
        quant.x_fp8,                       // (M, K) fp8 row-major
        w_t,                               // (K, N) fp8 col-major
        quant.x_scale,                     // (1,) fp32 per-tensor activation scale
        w_scale_f32,                       // (1,) fp32 per-tensor weight scale
        bias_opt,
        /*scale_result=*/std::nullopt,
        /*out_dtype=*/torch::kBFloat16,
        /*use_fast_accum=*/false);

    // Restore original leading dims.
    auto out_sizes = orig_sizes;
    out_sizes.back() = N;
    return out.reshape(out_sizes);
}

// MXFP8 helpers were removed 2026-05-22 — see fp8_native.hpp for the
// rationale. The per-tensor fp8 surface above is what remains.

}  // namespace foxburrow::fp8
