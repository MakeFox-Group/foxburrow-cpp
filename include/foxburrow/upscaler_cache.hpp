#pragma once

#include "foxburrow/evictable_cache.hpp"
#include "foxburrow/realesrgan.hpp"
#include "foxburrow/trt_rrdbnet.hpp"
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

// One TRT engine entry — lazy-loaded. `engine` is null until the picker
// selects this handle for the first time, at which point the plan is
// deserialized from disk (~30 ms) and scratch is allocated.
struct EngineHandle {
    EngineCatalogEntry catalog;          // kind, use, profile
    std::filesystem::path plan_path;     // .plan file on disk (after warmup)
    std::filesystem::path weights_path;  // .pth for the libtorch net (needed
                                         //   on first load to seed TRT weights
                                         //   if the plan was somehow lost)
    std::shared_ptr<TrtRrdbnet> engine;  // null until lazy-loaded
    std::shared_ptr<std::mutex> load_mu = std::make_shared<std::mutex>();
    // LRU bookkeeping — bumped on every successful forward() through this
    // engine. Used by evict_lru_until to free oldest engines first.
    std::atomic<std::uint64_t> last_used_seq{0};
};

// One slot in the cache — holds the libtorch RRDBNet (always present, used
// as fallback) plus zero or more LAZY TRT engine handles. Each engine
// loads on demand the first time the picker selects it for a request,
// keeping idle engines off the GPU entirely. Most slots end up with only
// 1–2 engines actually loaded (the shapes the user's traffic exercises).
//
// Mutex on the slot serializes forwards across DIFFERENT engines in the
// same slot — only one /upscale request runs on this (gpu, model) at a
// time, which is fine because they'd contend for SM time anyway.
struct UpscalerSlot {
    RRDBNet net{nullptr};                                  // libtorch fallback
    std::vector<std::shared_ptr<EngineHandle>> engines;    // lazy handles
    std::shared_ptr<std::mutex> mu = std::make_shared<std::mutex>();
    VRAMRegistry::Token registry_token = VRAMRegistry::kInvalidToken;
};

// Dispatch helper: walk an UpscalerSlot's engine handles and pick the best
// one for a (h, w) input given `budget_bytes` of free VRAM for the forward.
//   Selection order (first match wins):
//     1. `static` engine whose (opt_h, opt_w) exactly equals (h, w)
//     2. `notile` engine whose profile accepts (h, w) AND whose predicted
//        peak activation bytes ≤ budget
//     3. `tile`   engine (always accepts; the tiling path handles its own
//        memory via pick_rrdbnet_tile_size).
//
// If the selected handle hasn't been loaded yet, this call deserializes
// its plan from disk + allocates scratch (~30–50 ms). Subsequent calls to
// the same handle reuse the loaded engine.
//
// Returns null if no engine is compatible OR if the lazy load failed —
// caller falls back to the libtorch RRDBNet.
//
// `forced_kind`: if non-empty, the picker bypasses its priority/shape
// tiers and tries to load the engine whose `catalog.kind` matches this
// string (useful for benchmarking specific engines). Still does LRU
// eviction + lazy-load gating internally so callers can't accidentally
// blow VRAM by forcing the biggest engine.
TrtRrdbnet* pick_upscale_engine(UpscalerSlot& slot, int h, int w,
                                std::size_t budget_bytes,
                                const std::string& forced_kind = "");

// Process-wide cache of loaded RRDBNet upscalers. Indexed by stem-name (e.g.
// "RealESRGAN_x2plus") and device. Lazily loads on first request; subsequent
// calls return the cached net.
class UpscalerCache : public EvictableCache {
public:
    std::string cache_name() const override     { return "upscaler"; }
    int         eviction_priority() const override { return 30; }
    std::size_t bytes_on_device(torch::Device device) const override;
    std::size_t evict_from(torch::Device device) override;

    void set_dirs(std::vector<std::filesystem::path> dirs);
    std::vector<std::filesystem::path> dirs() const;

    // Toggle whether new cache entries should attempt to build a TRT engine.
    // Defaults to true. Set to false at startup if TRT is undesirable on
    // this host (e.g. for debugging the libtorch path in isolation).
    void set_trt_enabled(bool on) { trt_enabled_ = on; }
    bool trt_enabled() const      { return trt_enabled_; }

    // Per-device pinning: a (name, device) pair listed here is treated as
    // never-evictable. evict_lru_until skips its loaded engines; evict_from
    // skips its slot entirely. Wired at startup from each GpuConfig's
    // `pinned_models` list.
    void pin_model(const std::string& name, torch::Device device);
    bool is_pinned(const std::string& name, torch::Device device) const;

    // True if a slot for (name, device) currently exists in the cache —
    // i.e. the libtorch RRDBNet is loaded on that device (TRT engines may
    // or may not be loaded; they have their own lazy lifecycle). Used by
    // the unified placement picker to find cards where the upscaler is
    // already warm.
    bool has(const std::string& name, torch::Device device) const;

    // List the *.pth / *.safetensors files visible in the configured dirs,
    // by stem.
    std::vector<std::string> available_names() const;

    // Find the on-disk path for `name`. Returns empty path if not found.
    std::filesystem::path resolve(const std::string& name) const;

    // Get (loading on first use) the RRDBNet for `name` placed on `device`.
    // Per-(device,name) caching; thread-safe.
    RRDBNet get(const std::string& name, torch::Device device);

    // Get both the libtorch RRDBNet and the (optional) TRT engine.
    // If the TRT engine hasn't been built yet for this slot, this call WILL
    // block while it builds (~30-60 s first time, ~30 ms from disk cache).
    UpscalerSlot get_slot(const std::string& name, torch::Device device);

    // Build-only warmup: walks the engine catalog and writes any missing
    // plan files to disk WITHOUT loading the engines onto the GPU. Used by
    // the dispatcher at startup so consecutive builds don't run out of VRAM
    // (each loaded engine reserves 0.5–6.4 GiB of scratch). Returns the
    // number of plans actually built (0 if all were already cached).
    std::size_t warmup_to_disk(const std::string& name, torch::Device device);

    // Drop only the LEAST-recently-used loaded engine in any slot on `device`
    // until at least `bytes_needed` bytes have been freed (best-effort).
    // Used internally by ensure_engine_loaded when it's about to allocate
    // a big scratch buffer and free VRAM is short. Returns bytes freed.
    std::size_t evict_lru_until(torch::Device device, std::size_t bytes_needed);

private:
    mutable std::shared_mutex mu_;
    std::vector<std::filesystem::path> dirs_;
    bool trt_enabled_ = true;
    // Key: name|device-string.
    std::unordered_map<std::string, UpscalerSlot> by_key_;
    // Set of pinned "name|device" keys (same format as by_key_).
    std::unordered_set<std::string> pinned_;
};

// Process-global singleton accessor.
UpscalerCache& global_upscaler_cache();

}  // namespace foxburrow
