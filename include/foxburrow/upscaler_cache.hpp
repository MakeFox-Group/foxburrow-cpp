#pragma once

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
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace foxburrow {

// One slot in the cache — holds the libtorch RRDBNet for an upscaler
// model on a specific device. All upscale forwards go through
// `rrdbnet_tiled_forward` against `slot.net`.
struct UpscalerSlot {
    RRDBNet net{nullptr};                       // libtorch model
    std::shared_ptr<std::mutex> mu = std::make_shared<std::mutex>();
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
    mutable std::shared_mutex mu_;
    std::vector<std::filesystem::path> dirs_;
    // Key: name|device-string.
    std::unordered_map<std::string, UpscalerSlot> by_key_;
    // Set of pinned "name|device" keys.
    std::unordered_set<std::string> pinned_;

    // Per-key single-flight: serializes concurrent COLD loads of the same
    // (name|device) key so two callers don't both build_rrdbnet + register_entry
    // (two registry tokens for one model; the 2nd emplace no-ops, leaking the
    // slot's GPU net + token). by_key_ stays the source of truth — this only
    // bounds duplicate cold builds; the key space (models × devices) is small.
    mutable std::mutex load_mu_;
    std::unordered_map<std::string, std::shared_ptr<std::mutex>> load_locks_;
};

// Process-global singleton accessor.
UpscalerCache& global_upscaler_cache();

}  // namespace foxburrow
