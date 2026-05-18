#pragma once

// with_oom_recovery — wraps a GPU forward in an automatic eviction-and-retry
// loop. When `body()` throws c10::OutOfMemoryError, asks the registry to
// release the lowest-scored non-active non-pinned entry, calls empty_cache,
// and retries. Loops until body() succeeds or the registry has nothing left
// to evict.
//
// `active` is the set of tokens the caller currently NEEDS resident (e.g.
// the UNet during a denoise step). The recovery loop will never unload
// these. Pass an empty set if all resident entries are evictable.
//
// Usage:
//
//   const auto active = std::unordered_set<VRAMRegistry::Token>{unet_token};
//   auto result = with_oom_recovery(device, registry, active, [&]{
//       return unet->forward(x, t, ctx);
//   });

#include "foxburrow/vram_registry.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/util/Exception.h>
#include <spdlog/spdlog.h>

#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_set>

namespace foxburrow {

// Detect whether an exception is a CUDA-OOM. libtorch raises
// c10::OutOfMemoryError but in practice many places throw c10::Error
// with the OOM string in the .what(). Match on both.
inline bool is_cuda_oom(const std::exception& e) {
    const std::string what = e.what();
    return what.find("CUDA out of memory") != std::string::npos ||
           what.find("cudaErrorMemoryAllocation") != std::string::npos ||
           what.find("CUDACachingAllocator") != std::string::npos;
}

template <typename F>
auto with_oom_recovery(torch::Device device,
                       VRAMRegistry& registry,
                       const std::unordered_set<VRAMRegistry::Token>& active,
                       F&& body) -> decltype(body())
{
    constexpr int kMaxRetries = 16;  // upper bound, broken by has_evictable

    for (int attempt = 0; attempt < kMaxRetries; ++attempt) {
        try {
            return body();
        } catch (const c10::OutOfMemoryError& e) {
            if (!registry.has_evictable(active)) {
                spdlog::error("[{}] OOM with nothing left to evict — propagating",
                              device.str());
                throw;
            }
            const auto freed = registry.recover_one_oom(active);
            if (freed == 0) {
                spdlog::error("[{}] OOM recovery failed to free anything — propagating",
                              device.str());
                throw;
            }
            spdlog::warn("[{}] OOM caught (attempt {}); freed {:.1f} MiB, retrying",
                         device.str(), attempt + 1, freed / (1024.0 * 1024.0));
            // empty_cache is also called inside recover_one_oom; one more
            // here for the caching allocator that just released a chunk.
            c10::cuda::CUDAGuard g(device);
            c10::cuda::CUDACachingAllocator::emptyCache();
            continue;
        } catch (const c10::Error& e) {
            if (is_cuda_oom(e)) {
                if (!registry.has_evictable(active)) throw;
                const auto freed = registry.recover_one_oom(active);
                if (freed == 0) throw;
                spdlog::warn("[{}] OOM (c10::Error) caught (attempt {}); freed {:.1f} MiB, retrying",
                             device.str(), attempt + 1, freed / (1024.0 * 1024.0));
                c10::cuda::CUDAGuard g(device);
                c10::cuda::CUDACachingAllocator::emptyCache();
                continue;
            }
            throw;
        } catch (const std::runtime_error& e) {
            if (is_cuda_oom(e)) {
                if (!registry.has_evictable(active)) throw;
                const auto freed = registry.recover_one_oom(active);
                if (freed == 0) throw;
                spdlog::warn("[{}] OOM (std::runtime_error) caught (attempt {}); freed {:.1f} MiB, retrying",
                             device.str(), attempt + 1, freed / (1024.0 * 1024.0));
                c10::cuda::CUDAGuard g(device);
                c10::cuda::CUDACachingAllocator::emptyCache();
                continue;
            }
            throw;
        }
    }
    // Loop exhausted — try once more without catching so the exception
    // propagates and the worker reports it as Failed via JobStore.
    return body();
}

}  // namespace foxburrow
