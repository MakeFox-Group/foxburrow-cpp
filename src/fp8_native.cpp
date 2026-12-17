#include "foxburrow/fp8_native.hpp"
#include "foxburrow/meta_operator_plan.hpp"

#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/fp8_quant.hpp"
#include "foxburrow/plan_access.hpp"

#include <ATen/BlasBackend.h>
#include <ATen/ops/_scaled_mm_v2.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <atomic>
#include <mutex>
#include <unordered_map>

namespace foxburrow::fp8 {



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
    if (device.is_meta()) {
        const auto* scope = MetaOperatorPlanningScope::current();
        TORCH_CHECK(scope, "FP8 metadata hardware query requires a native planning scope");
        return has_fp8_tensorcores(torch::Device(torch::kCUDA, scope->cuda_index()));
    }

    if (!device.is_cuda()) return false;
    return device_supports_fp8(device.index());
}

at::Tensor scaled_gemm(const at::Tensor& x_fp8, const at::Tensor& x_scale, const at::Tensor& w_fp8,
                       const at::Tensor& w_scale, const std::optional<at::Tensor>& bias,
                       c10::ScalarType out_dtype) {
    if (x_fp8.is_meta())
        return fb::empty({fb::dim(x_fp8, 0), fb::weight_sizes(w_fp8)[0]}, x_fp8.options().dtype(out_dtype));
    return at::_scaled_mm(x_fp8, w_fp8.t(), x_scale, w_scale, bias, /*scale_result=*/std::nullopt, out_dtype,
                          /*use_fast_accum=*/kFp8FastAccum);
}

at::Tensor fp8_scaled_linear(const at::Tensor& x_bf16,
                             const at::Tensor& w_fp8,
                             const at::Tensor& w_scale,
                             const at::Tensor& bias)
{
    TORCH_CHECK(x_bf16.dim() >= 2, "fp8_scaled_linear: input must have rank >= 2 (..., K)");
    TORCH_CHECK(w_fp8.dim() == 2, "fp8_scaled_linear: weight must be 2-D (N, K)");
    TORCH_CHECK(w_scale.defined() && w_scale.numel() == 1,
                "fp8_scaled_linear: weight_scale must be scalar per-tensor");
    const auto w_sizes = fb::weight_sizes(w_fp8);
    const int64_t K = fb::raw_size(x_bf16, -1);   // (the layer's width: a constant)
    TORCH_CHECK(w_sizes[1] == K, "fp8_scaled_linear: weight in-dim must match input last dim");
    // Per-tensor activation quant on the fused device kernels (fp8_quant.cu: one abs-max reduction, one
    // quantise pass, scale on device, no host sync).
    const auto quant = quantize_dynamic(fb::gemm_rows(x_bf16, K));
    // bias may be undefined (no-bias projection) or empty (LinearImpl's "registered but unset"): no bias.
    std::optional<at::Tensor> bias_opt;
    if (bias.defined() && fb::weight_bytes(bias) > 0)
        bias_opt = bias.scalar_type() == torch::kBFloat16 ? bias : bias.to(torch::kBFloat16);
    const auto out = scaled_gemm(quant.x_fp8, quant.scale, w_fp8, w_scale.to(torch::kFloat32).reshape({1}),
                                 bias_opt, torch::kBFloat16);
    auto out_sizes = fb::shape(x_bf16);
    out_sizes.back() = w_sizes[0];
    return fb::reshape(out, out_sizes);
}

// MXFP8 helpers were removed 2026-05-22 — see fp8_native.hpp for the
// rationale. The per-tensor fp8 surface above is what remains.

}  // namespace foxburrow::fp8
