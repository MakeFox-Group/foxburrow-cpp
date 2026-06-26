#pragma once

#include "foxburrow/device_module_cache.hpp"
#include "foxburrow/evictable_cache.hpp"
#include "foxburrow/realesrgan.hpp"
#include "foxburrow/vram_registry.hpp"

#include <torch/torch.h>

#include <atomic>
#include <filesystem>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_set>
#include <vector>

namespace foxburrow {

// One slot in the cache — holds the libtorch RRDBNet for an upscaler
// model on a specific device. All upscale forwards go through
// `rrdbnet_tiled_forward` against `slot.net`. The RRDBNet forward is read-only
// on its weights (NoGradGuard, no parameter mutation), so concurrent forwards
// against one shared net are safe — no per-slot mutex needed.
struct UpscalerSlot {
    RRDBNet net{nullptr};                       // libtorch model
    VRAMRegistry::Token registry_token = VRAMRegistry::kInvalidToken;
};

// Process-wide cache of loaded RRDBNet upscalers, indexed by stem-name
// (e.g. "RealESRGAN_x2plus") and device. Lazily loads on first request.
class UpscalerCache : public EvictableCache {
public:
    std::string cache_name() const override     { return "upscaler"; }
    int         eviction_priority() const override { return 30; }
    std::size_t bytes_on_device(torch::Device device) const override;
    std::size_t evict_from(torch::Device device) override;

    void set_dirs(std::vector<std::filesystem::path> dirs);
    std::vector<std::filesystem::path> dirs() const;

    // Per-device pinning — pinned slots survive evict_from().
    void pin_model(const std::string& name, torch::Device device);
    bool is_pinned(const std::string& name, torch::Device device) const;

    // True if a slot for (name, device) currently exists.
    bool has(const std::string& name, torch::Device device) const;

    // List the *.pth / *.safetensors files visible in the configured dirs,
    // by stem.
    std::vector<std::string> available_names() const;

    // Find the on-disk path for `name`. Returns empty path if not found.
    std::filesystem::path resolve(const std::string& name) const;

    // Get (loading on first use) the RRDBNet for `name` placed on `device`.
    // Per-(device,name) caching; thread-safe.
    RRDBNet get(const std::string& name, torch::Device device);

    // Get the slot (libtorch RRDBNet + mutex). First call on this
    // (device, name) loads from disk; subsequent calls return the
    // cached slot.
    UpscalerSlot get_slot(const std::string& name, torch::Device device);

private:
    // GPU-resident load/register/evict bookkeeping (single-flight + register-
    // before-publish DECLINE). Value = UpscalerSlot ⇒ get_slot() hands back a
    // value-copy out of the cache's shared_ptr<UpscalerSlot>. The STEP-0 per-key
    // cold-load lock now lives inside the template.
    DeviceModuleCache<std::string, UpscalerSlot> cache_;

    mutable std::shared_mutex meta_mu_;
    std::vector<std::filesystem::path> dirs_;
    // Set of pinned "name|device" keys.
    std::unordered_set<std::string> pinned_;
};

// Process-global singleton accessor.
UpscalerCache& global_upscaler_cache();

}  // namespace foxburrow
