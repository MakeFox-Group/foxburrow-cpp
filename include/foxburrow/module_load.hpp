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

#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/cuda_arena.hpp"
#include "foxburrow/size_class.hpp"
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

    // Claim this module's SLOT before allocating anything into it.
    //
    // The layout hash is computed from the very module we are about to fill, so
    // two checkpoints of the same component hash identically and land in the
    // same slot. begin_fill resets that slot's cursor, so the walk below hands
    // every tensor back the address it had last time: a swap becomes a memcpy
    // over live bytes with no cudaMalloc, no cudaFree, and no second copy
    // resident while the first is still referenced.
    struct FillScope {
        fb::Arena* a = nullptr;
        ~FillScope() { if (a != nullptr) a->end_fill(); }
    } _fb_fill;

    if (dev.is_cuda() && fb::FbCudaAllocator::use_slots()) {
        if (auto* arena = fb::FbCudaAllocator::instance().arena(dev.index())) {
            const auto lay = module_layout(m, float_dtype);
            const auto& tenant = fb::WeightTenantScope::current();
            if (auto rep = arena->begin_fill(lay.hash, lay.bytes,
                                             lay.tensor_count, tenant)) {
                _fb_fill.a = arena;
                spdlog::debug("[fb-slot] dev={} key=0x{:x} base=+0x{:x} cap={}MiB "
                              "n={} tenant={}{}",
                              dev.index(), rep->key, rep->base, rep->slot_bytes >> 20,
                              lay.tensor_count, tenant,
                              rep->same_tenant ? " (already resident)" : "");

                // MAKE THE LEDGER AGREE. A slot refill physically overwrites the
                // previous tenant, but GpuLedger owns residency and never saw an
                // eviction -- so it would keep reporting the displaced checkpoint
                // as resident, skip its next load, and run the job against
                // whatever now occupies those bytes. That is a fully black
                // render, and it hashes identically every time.
                //
                // Retiring the displaced label here is the bridge that keeps the
                // two views one fact. It goes away entirely when the ledger does:
                // then the slot IS residency and there is nothing to reconcile.
                if (!rep->evicted.empty()) {
                    fb::notify_slot_evicted(dev.index(), rep->evicted);
                }
                if (rep->refill) {
                    spdlog::info("[fb-slot] dev={} key=0x{:x} REFILL {} -> {} "
                                  "({} MiB, no allocation)",
                                  dev.index(), rep->key, rep->evicted, tenant,
                                  rep->slot_bytes >> 20);
                }
            }
        }
    }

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
    // The tenant must identify the CHECKPOINT, not the component. `name` is the
    // component label ("UNet"), so every SDXL checkpoint would look like the
    // same tenant and a swap would be reported as already-resident.
    // Weights::label() is "<checkpoint>.<component>", which is exactly the
    // identity a slot's occupancy is about.
    fb::WeightTenantScope _fb_tenant(
        !weights.label().empty() ? weights.label()
                                 : std::string(name != nullptr ? name : ""));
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
