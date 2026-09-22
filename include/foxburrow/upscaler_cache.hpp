#pragma once

#include "foxburrow/residency.hpp"
#include "foxburrow/realesrgan.hpp"
#include "foxburrow/stage_resource_plan.hpp"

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

class ModelBase;
class Gpu;

// One slot in the cache — holds the libtorch RRDBNet for an upscaler
// model on a specific device. All upscale forwards go through
// `rrdbnet_tiled_forward` against `slot.net`. The RRDBNet forward is read-only
// on its weights (NoGradGuard, no parameter mutation), so concurrent forwards
// against one shared net are safe — no per-slot mutex needed.
struct UpscalerSlot {
    RRDBNet net{nullptr};                       // libtorch model
    TenantId registry_token = kNoTenant;
    // Registry tenant name (component_tenant(name, "rrdbnet")) so the tiled
    // forward can retire a copy whose output proves it corrupt — the same
    // self-heal bgremove got after the torn-slab incident; without it a
    // degraded ESRGAN ships silently at HTTP 200.
    std::string tenant;
};

// Process-wide cache of loaded RRDBNet upscalers, indexed by stem-name
// (e.g. "RealESRGAN_x2plus") and device. Lazily loads on first request.
class UpscalerCache {
public:
    void set_dirs(std::vector<std::filesystem::path> dirs);
    std::vector<std::filesystem::path> dirs() const;

    // Per-device pinning — pinned slots are marked non-evictable in the
    // GpuLedger so the registry's LRU eviction never drops them.
    void pin_model(const std::string& name, torch::Device device);
    bool is_pinned(const std::string& name, torch::Device device) const;

    // True if a slot for (name, device) currently exists.
    bool has(const std::string& name, torch::Device device) const;

    // List the *.pth / *.safetensors files visible in the configured dirs,
    // by stem.
    std::vector<std::string> available_names() const;

    // Find the on-disk path for `name`. Returns empty path if not found.
    std::filesystem::path resolve(const std::string& name) const;

    // CPU preparation owns the immutable, converted source before GPU placement.
    std::shared_ptr<ModelBase> prepare(const std::string& name);
    // True when prepare(name) would be a warm pool hit (no disk read). Reads
    // no tensor bytes; resolves the name and stats the file like prepare().
    bool is_warm(const std::string& name);

    // Get (loading on first use) the RRDBNet for `name` placed on `device`.
    // Per-(device,name) caching; thread-safe.
    RRDBNet get(const std::string& name, torch::Device device);

    // Get the slot (libtorch RRDBNet + mutex). First call on this
    // (device, name) loads from disk; subsequent calls return the
    // cached slot.
    UpscalerSlot get_slot(const std::string& name, torch::Device device);

private:
    // Residency and single-flight now belong to ModelPool + Model<RRDBNet>
    // (model_cache.hpp / model_base.hpp), so the DeviceModuleCache member is
    // gone. What is left here is DISK INVENTORY -- which files exist, under
    // which names, and which are pinned -- which is a genuinely different
    // concern and stays.
    mutable std::shared_mutex meta_mu_;
    std::vector<std::filesystem::path> dirs_;
    // Set of pinned "name|device" keys.
    std::unordered_set<std::string> pinned_;
};

// Process-global singleton accessor.
UpscalerCache& global_upscaler_cache();

std::vector<StageResourcePlan> upscaler_resource_plans(
    const std::shared_ptr<ModelBase>& prepared, const Gpu& card,
    const std::vector<std::int64_t>& input_shape, c10::ScalarType input_dtype,
    int tile_pad, int max_tile_batch, int tile_override = 0,
    bool channels_last = true);

}  // namespace foxburrow
