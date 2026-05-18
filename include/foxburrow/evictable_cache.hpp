#pragma once

// Cross-cache eviction protocol.
//
// ComponentManager already evicts the four bound SDXL components (CLIP_L,
// CLIP_G, VAE, UNet) when a stage requests more VRAM than is currently
// available. But the daemon also holds caches the manager doesn't know
// about — upscalers (libtorch + TRT engines + shared scratch), taggers,
// bgremovers — and they can each occupy multiple gigabytes per GPU.
//
// EvictableCache is the contract those caches implement so the manager
// can ask them to release device memory when a heavy stage is about to
// run. Symmetric and bidirectional: loading a UNet evicts upscalers if
// VRAM is tight; loading a big TRT upscaler engine evicts CLIPs / VAE /
// UNet through the same path.

#include <torch/torch.h>

#include <cstddef>
#include <string>

namespace foxburrow {

class EvictableCache {
public:
    virtual ~EvictableCache() = default;

    // Short identifier shown in eviction log lines. e.g. "upscaler", "tagger".
    virtual std::string cache_name() const = 0;

    // Lower priority = evicted first. Recommended scale:
    //    10  background remover (rare, easy to reload)
    //    20  tagger (rare, easy to reload)
    //    30  upscaler (used during hires-fix; per-slot reload ~150ms)
    //   100  CLIP_L, CLIP_G (managed inside ComponentManager)
    //   200  VAE             (managed inside ComponentManager)
    //   300  UNet            (managed inside ComponentManager — most expensive
    //                         to reload, evicted absolutely last)
    virtual int eviction_priority() const = 0;

    // Total bytes this cache holds on `device`. 0 if nothing is resident.
    virtual std::size_t bytes_on_device(torch::Device device) const = 0;

    // Drop ALL state on `device`. Returns the byte count that was freed
    // (best-effort — actual VRAM release happens at libtorch caching
    // allocator scope, which empty_cache() forces).
    virtual std::size_t evict_from(torch::Device device) = 0;
};

}  // namespace foxburrow
