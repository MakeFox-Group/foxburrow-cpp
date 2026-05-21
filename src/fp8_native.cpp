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

// ============================================================
// MXFP8 helpers
// ============================================================

namespace {

// Per-device cache of MXFP8 capability (sm_100+ datacenter or
// sm_120+ consumer Blackwell). Same shape as device_supports_fp8
// but a different bar.
std::mutex g_mxcaps_mu;
std::unordered_map<int, bool> g_mxcaps_cache;

bool device_supports_mxfp8(int device_idx) {
    {
        std::lock_guard lk(g_mxcaps_mu);
        auto it = g_mxcaps_cache.find(device_idx);
        if (it != g_mxcaps_cache.end()) return it->second;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device_idx) != cudaSuccess) {
        std::lock_guard lk(g_mxcaps_mu);
        g_mxcaps_cache[device_idx] = false;
        return false;
    }
    const int sm = prop.major * 10 + prop.minor;
    // Blackwell: sm_100 (datacenter B100/B200) and sm_120 (consumer
    // 5080/5090) both have hardware MXFP8 tensor cores. Hopper
    // (sm_90) and earlier do NOT — cuBLAS will either error or
    // silently fall back to dequant-bf16 which is slower than the
    // native fp8 + per-tensor scale path on those archs.
    const bool supported = (sm >= 100);
    std::lock_guard lk(g_mxcaps_mu);
    g_mxcaps_cache[device_idx] = supported;
    return supported;
}

}  // namespace

bool has_mxfp8_tensorcores(torch::Device device) {
    if (!device.is_cuda()) return false;
    return device_supports_mxfp8(device.index());
}

QuantizedMXFP8Input dynamic_quant_bf16_to_mxfp8(const at::Tensor& x_bf16) {
    constexpr int kBlock = 32;
    const int64_t K = x_bf16.size(-1);
    TORCH_CHECK(K % kBlock == 0,
                "MXFP8 activation quant requires K % 32 == 0, got K=", K);

    // Flatten leading dims so we work with (M, K) blocks. The caller
    // reshapes back to (..., K_out) after the GEMM.
    auto x_flat = x_bf16.reshape({-1, K});                 // (M, K) bf16
    const int64_t M = x_flat.size(0);
    const int64_t n_blocks = K / kBlock;

    auto x_fp32 = x_flat.to(torch::kFloat32);              // (M, K)
    auto x_blocks = x_fp32.view({M, n_blocks, kBlock});    // (M, nb, 32)

    // Per-block absolute max. clamp_min so a strict-zero block
    // doesn't crash on log2 (will yield E8M0 = 0, i.e. 2^-127, fine).
    auto amax = x_blocks.abs().amax({-1}).clamp_min(1e-30); // (M, nb)

    // E8M0 spec: byte = floor(log2(amax)) - log2(fp8_max) + 127.
    // Equivalently: shared_exp = ceil(log2(amax / fp8_max)),
    // byte = shared_exp + 127. Ceil so scaling never overflows fp8.
    constexpr double kE4M3Max = 448.0;
    auto shared_exp = (amax / kE4M3Max).log2().ceil();      // (M, nb)
    shared_exp = shared_exp.clamp(-127.0, 127.0);

    // Pack as Float8_E8M0FNU bytes via uint8 view (the bit layout
    // IS the biased exponent — no separate conversion kernel needed).
    auto e8m0_byte = (shared_exp + 127.0).to(torch::kUInt8); // (M, nb)
    auto e8m0_scale = e8m0_byte.view(c10::kFloat8_e8m0fnu);  // reinterpret

    // x_fp8 = clamp(x / 2^shared_exp, -448, 448).cast(fp8 e4m3)
    auto scale_factor = shared_exp.exp2().unsqueeze(-1);     // (M, nb, 1)
    auto x_normed = (x_blocks / scale_factor).clamp(-kE4M3Max, kE4M3Max);
    auto x_fp8 = x_normed.to(c10::kFloat8_e4m3fn).reshape({M, K});

    return { x_fp8, e8m0_scale };
}

// Dequant a MXFP8 weight back to bf16 on GPU (used as a debug
// reference path and as the fallback when the device lacks MXFP8
// tensor-core support). The fp8 weight is (N, K), scale is
// (N, K/32) E8M0. Result is (N, K) bf16.
static at::Tensor mxfp8_dequant_to_bf16(const at::Tensor& w_fp8,
                                        const at::Tensor& w_scale_e8m0)
{
    constexpr int kBlock = 32;
    const int64_t N = w_fp8.size(0);
    const int64_t K = w_fp8.size(1);
    TORCH_CHECK(K % kBlock == 0, "MXFP8 K must be multiple of 32");

    // E8M0 byte → fp32 scale via 2^(byte - 127). We avoid the special
    // `.to(fp32)` semantics of fp8_e8m0fnu (which would convert the
    // already-floating value) and instead reinterpret the bytes as
    // uint8 then do the math directly.
    at::Tensor sc_u8 = w_scale_e8m0.scalar_type() == torch::kByte
        ? w_scale_e8m0
        : w_scale_e8m0.view(torch::kByte);
    auto sc_fp32 = (sc_u8.to(torch::kFloat32) - 127.0).exp2();   // (N, K/32)

    auto w_fp32 = w_fp8.to(torch::kFloat32)
                       .view({N, K / kBlock, kBlock});           // (N, nb, 32)
    auto scaled = w_fp32 * sc_fp32.unsqueeze(-1);                // broadcast over 32
    return scaled.view({N, K}).to(torch::kBFloat16);
}

at::Tensor mxfp8_scaled_linear(const at::Tensor& x_bf16,
                               const at::Tensor& w_fp8,
                               const at::Tensor& w_scale_e8m0,
                               const at::Tensor& bias)
{
    TORCH_CHECK(x_bf16.dim() >= 2,
                "mxfp8_scaled_linear: input must have rank ≥ 2");
    TORCH_CHECK(w_fp8.dim() == 2,
                "mxfp8_scaled_linear: weight must be 2-D (N, K)");
    TORCH_CHECK(w_fp8.scalar_type() == c10::kFloat8_e4m3fn,
                "mxfp8_scaled_linear: weight must be Float8_E4M3FN");
    TORCH_CHECK(w_scale_e8m0.defined() && w_scale_e8m0.dim() == 2,
                "mxfp8_scaled_linear: weight_scale_e8m0 must be 2-D (N, K/32)");

    // Two paths:
    //   (a) Native MXFP8 GEMM via at::_scaled_mm_v2 — only on Blackwell
    //       sm_100+/sm_120 (has_mxfp8_tensorcores). This is the "real"
    //       fast path.
    //   (b) Software dequant fp8 + E8M0 block scales → bf16, then
    //       at::linear. Fallback for non-Blackwell devices and the
    //       universal reference / correctness check.
    if (!has_mxfp8_tensorcores(w_fp8.device())) {
        auto w_bf16 = mxfp8_dequant_to_bf16(w_fp8, w_scale_e8m0);
        return at::linear(x_bf16, w_bf16,
            bias.defined() && bias.numel() > 0 ? bias : at::Tensor{});
    }

    auto quant = dynamic_quant_bf16_to_mxfp8(x_bf16);
    const auto recipe_block32 = static_cast<int64_t>(at::blas::ScalingType::BlockWise1x32);
    const auto swizzle_none   = static_cast<int64_t>(at::blas::SwizzleType::NO_SWIZZLE);
    const std::vector<int64_t> recipe_vec  {recipe_block32};
    const std::vector<int64_t> swizzle_vec {swizzle_none};

    std::optional<at::Tensor> bias_opt;
    if (bias.defined() && bias.numel() > 0) {
        bias_opt = bias.scalar_type() == torch::kBFloat16
            ? bias : bias.to(torch::kBFloat16);
    }

    at::Tensor w_scale = w_scale_e8m0.scalar_type() == c10::kFloat8_e8m0fnu
        ? w_scale_e8m0
        : w_scale_e8m0.view(c10::kFloat8_e8m0fnu);
    auto w_t = w_fp8.t();

    auto out = at::_scaled_mm_v2(
        quant.x_fp8, w_t,
        at::TensorList{quant.x_scale_e8m0}, recipe_vec, swizzle_vec,
        at::TensorList{w_scale},            recipe_vec, swizzle_vec,
        bias_opt, torch::kBFloat16, at::IntArrayRef{}, /*use_fast_accum=*/false);

    auto out_sizes = x_bf16.sizes().vec();
    out_sizes.back() = w_fp8.size(0);
    return out.reshape(out_sizes);
}

// ---------------------------------------------------------------------------
// Weight-only fp8 promotion (SDXL UNet + similar).
// ---------------------------------------------------------------------------

WeightQuantResult quantize_weight_to_fp8(const at::Tensor& w_bf16) {
    TORCH_CHECK(w_bf16.is_cuda(), "quantize_weight_to_fp8: weight must be CUDA");
    TORCH_CHECK(w_bf16.dim() == 2, "quantize_weight_to_fp8: weight must be 2-D");

    // Scale = max(abs(w)) / 448. Use fp32 amax for stability; bf16 amax
    // can underflow to zero on rows that happen to all be sub-normal.
    auto w_fp32 = w_bf16.to(torch::kFloat32);
    const auto amax = w_fp32.abs().amax().clamp_min(1e-12);
    auto scale = (amax / kE4M3Max).reshape({1}).to(torch::kFloat32);

    // Quantize: clamp(w / scale, [-448, 448]) → fp8_e4m3.
    auto normed = (w_fp32 / scale).clamp(-kE4M3Max, kE4M3Max);
    auto w_fp8 = normed.to(c10::kFloat8_e4m3fn).contiguous();

    WeightQuantResult r;
    r.w_fp8 = std::move(w_fp8);
    r.scale = std::move(scale);
    return r;
}

// Process-wide enable flag for SDXL UNet fp8 promote.
// Plain std::atomic — set once by main() at startup, read by
// ComponentManager::get_unet at every UNet load. No locking needed.
namespace {
    std::atomic<bool> g_sdxl_unet_fp8{false};
}
void set_sdxl_unet_fp8_enabled(bool enabled) {
    g_sdxl_unet_fp8.store(enabled, std::memory_order_relaxed);
}
bool sdxl_unet_fp8_enabled() {
    return g_sdxl_unet_fp8.load(std::memory_order_relaxed);
}

int promote_linears_to_fp8(torch::nn::Module& root) {
    torch::NoGradGuard ng;
    int promoted = 0;
    for (auto& mk : root.named_modules()) {
        auto* lin = mk.value()->as<foxburrow::nn::LinearImpl>();
        if (!lin) continue;
        if (!lin->weight.defined() || lin->weight.numel() == 0) continue;
        if (lin->weight.dim() != 2) continue;  // matmul-only
        if (!lin->weight.is_cuda()) continue;
        if (lin->weight.scalar_type() != torch::kBFloat16
            && lin->weight.scalar_type() != torch::kHalf
            && lin->weight.scalar_type() != torch::kFloat32) {
            continue;  // already fp8 or unsupported
        }
        // Quantize.
        auto src = lin->weight.scalar_type() == torch::kBFloat16
            ? lin->weight
            : lin->weight.to(torch::kBFloat16);
        auto qr = quantize_weight_to_fp8(src);
        lin->weight_fp8 = std::move(qr.w_fp8);
        // Host-side cache of the per-tensor scale BEFORE we move qr.scale
        // onto the LinearImpl (one D→H sync at promote, never again).
        lin->weight_scale_host = qr.scale.item<float>();
        lin->weight_scale = std::move(qr.scale);
        // Free the bf16 weight buffer. We keep the Parameter so the
        // Module structure is intact, but shrink its storage to 1
        // element (≤ 4 bytes) so VRAM is actually freed. The forward
        // dispatch picks the fp8 path when weight_fp8 is populated;
        // the bf16 weight is never read again.
        //
        // NOTE: set_data with a different shape is legal on a leaf
        // Variable as long as no autograd graph references it — we're
        // under NoGradGuard, so it's safe.
        const auto orig_dtype = lin->weight.scalar_type();
        lin->weight.set_data(at::empty(
            {1}, at::TensorOptions().device(lin->weight.device()).dtype(orig_dtype)));
        ++promoted;
    }
    return promoted;
}

}  // namespace foxburrow::fp8
