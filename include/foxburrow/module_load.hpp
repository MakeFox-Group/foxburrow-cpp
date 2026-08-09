#pragma once

// Shared module materialisation helpers.
//
// These were duplicated verbatim in component_manager.cpp and vae_cache.cpp;
// every Model<Module>::materialise() needs the same two steps, so they live in
// one place now. Behaviour is unchanged from either copy.

#include <algorithm>
#include <chrono>

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>
#include <torch/torch.h>

#include "foxburrow/cuda_arena.hpp"
#include "foxburrow/weights.hpp"

namespace foxburrow {

// Point every parameter/buffer at freshly-allocated device storage of the
// target dtype. Integral tensors keep their own dtype -- only floating-point
// storage is converted.
inline void allocate_storage_on(torch::nn::Module& m,
                                torch::Device dev,
                                c10::ScalarType float_dtype)
{
    torch::NoGradGuard no_grad;

    // THE weight-allocation site. Components load lazily, inside whatever stage
    // first needs them, so without this every model's weights inherit the
    // stage's Transient lifetime and would be reset out from under it at the
    // next stage boundary. Lifetime is a property of the ALLOCATION, not of the
    // scope that happens to enclose it -- this is that rule's first and largest
    // instance, and the shadow trace showed it immediately: 6.4 GiB of SDXL
    // weights reported as `transient` residual at the stage boundary.
    fb::LifetimeScope _fb_weights(fb::Lifetime::Weights);

    for (auto& kv : m.named_parameters(/*recurse=*/true)) {
        auto& t = kv.value();
        if (!t.defined() || t.numel() == 0) continue;
        auto target_dtype = at::isFloatingType(t.scalar_type()) ? float_dtype : t.scalar_type();
        t.set_data(at::empty(t.sizes(),
                             at::TensorOptions().device(dev).dtype(target_dtype)));
    }
    for (auto& kv : m.named_buffers(/*recurse=*/true)) {
        auto& t = kv.value();
        if (!t.defined() || t.numel() == 0) continue;
        auto target_dtype = at::isFloatingType(t.scalar_type()) ? float_dtype : t.scalar_type();
        t.set_data(at::empty(t.sizes(),
                             at::TensorOptions().device(dev).dtype(target_dtype)));
    }
}

template <typename Module>
void load_module_from_weights(Module& m,
                              const Weights& weights,
                              torch::Device device,
                              c10::ScalarType dtype,
                              const char* name)
{
    auto t0 = std::chrono::steady_clock::now();
    allocate_storage_on(*m, device, dtype);
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard g(device);
        torch::cuda::synchronize(device.index());
    }
    auto t1 = std::chrono::steady_clock::now();
    auto stats = weights.load_into(*m, device, dtype);
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard g(device);
        torch::cuda::synchronize(device.index());
    }
    auto t2 = std::chrono::steady_clock::now();
    auto ms = [](auto a, auto b) {
        return std::chrono::duration_cast<std::chrono::milliseconds>(b - a).count();
    };
    spdlog::info("  [{}] alloc={}ms, load={}ms (params={} buffers={} MB={:.1f} missing={} mismatched={})",
                 name, ms(t0, t1), ms(t1, t2),
                 stats.params_loaded, stats.buffers_loaded,
                 stats.bytes_copied / (1024.0 * 1024.0),
                 stats.missing.size(), stats.shape_mismatches.size());
    if (!stats.missing.empty()) {
        for (std::size_t i = 0; i < std::min<std::size_t>(5, stats.missing.size()); ++i) {
            spdlog::warn("    MISSING: {}", stats.missing[i]);
        }
        if (stats.missing.size() > 5) {
            spdlog::warn("    ... and {} more", stats.missing.size() - 5);
        }
    }
    if (!stats.shape_mismatches.empty()) {
        for (std::size_t i = 0; i < std::min<std::size_t>(5, stats.shape_mismatches.size()); ++i) {
            spdlog::warn("    MISMATCH: {}", stats.shape_mismatches[i]);
        }
    }
}

}  // namespace foxburrow
