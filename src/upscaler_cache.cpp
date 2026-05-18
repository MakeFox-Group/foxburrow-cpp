#include "foxburrow/upscaler_cache.hpp"

#include "foxburrow/realesrgan.hpp"

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <set>

namespace foxburrow {

namespace {

bool is_upscaler_file(const std::filesystem::path& p) {
    const auto ext = p.extension().string();
    return ext == ".pth" || ext == ".pt" || ext == ".safetensors";
}

std::string key_of(const std::string& name, torch::Device device) {
    return name + "|" + device.str();
}

}  // namespace

void UpscalerCache::set_dirs(std::vector<std::filesystem::path> dirs) {
    std::unique_lock lk(mu_);
    dirs_ = std::move(dirs);
}

std::vector<std::filesystem::path> UpscalerCache::dirs() const {
    std::shared_lock lk(mu_);
    return dirs_;
}

std::vector<std::string> UpscalerCache::available_names() const {
    std::shared_lock lk(mu_);
    std::set<std::string> uniq;
    for (const auto& d : dirs_) {
        std::error_code ec;
        if (!std::filesystem::exists(d, ec) || !std::filesystem::is_directory(d, ec)) continue;
        for (auto& de : std::filesystem::directory_iterator(d, ec)) {
            if (!de.is_regular_file() && !de.is_symlink()) continue;
            if (!is_upscaler_file(de.path())) continue;
            uniq.insert(de.path().stem().string());
        }
    }
    return {uniq.begin(), uniq.end()};
}

std::filesystem::path UpscalerCache::resolve(const std::string& name) const {
    std::shared_lock lk(mu_);
    for (const auto& d : dirs_) {
        for (const char* ext : {".pth", ".pt", ".safetensors"}) {
            auto cand = d / (name + ext);
            std::error_code ec;
            if (std::filesystem::exists(cand, ec)) return cand;
        }
    }
    return {};
}

UpscalerSlot UpscalerCache::get_slot(const std::string& name, torch::Device device) {
    const std::string k = key_of(name, device);
    {
        std::shared_lock rl(mu_);
        auto it = by_key_.find(k);
        if (it != by_key_.end()) return it->second;
    }
    auto path = resolve(name);
    if (path.empty()) {
        throw std::runtime_error("upscaler not found: " + name +
            " (checked " + std::to_string(dirs_.size()) + " dir(s))");
    }
    if (path.extension() != ".pth" && path.extension() != ".pt") {
        throw std::runtime_error("upscaler '" + name + "': only .pth/.pt supported "
            "(got " + path.extension().string() + ")");
    }

    UpscalerSlot slot;
    slot.net = build_rrdbnet_from_pth(path);
    slot.net->to(device);
    slot.net->eval();
    if (device.is_cuda()) {
        slot.net->to(torch::kHalf);
        for (auto& kv : slot.net->named_parameters()) {
            if (kv.value().dim() == 4) {
                kv.value().set_data(
                    kv.value().contiguous(at::MemoryFormat::ChannelsLast));
            }
        }
    }
    spdlog::info("UpscalerCache: loaded {} on {} (fp16, channels_last)",
                 name, device.str());

    // Register the libtorch RRDBNet with the per-device VRAMRegistry so it
    // shows up in /vram and participates in cross-cache LRU + smart-
    // placement decisions. Bytes = parameter+buffer sum. TRT engines have
    // their own lazy-loading and per-handle accounting; we register the
    // libtorch "slot" residency as one unit. The unload hook drops the
    // map entry (and via shared_ptr the slot's modules).
    if (auto* reg = vram_registry_for(device)) {
        std::size_t bytes = 0;
        for (const auto& kv : slot.net->named_parameters(/*recurse=*/true)) {
            if (kv.value().defined()) bytes += kv.value().nbytes();
        }
        for (const auto& kv : slot.net->named_buffers(/*recurse=*/true)) {
            if (kv.value().defined()) bytes += kv.value().nbytes();
        }
        const bool is_pinned = pinned_.count(k) > 0;
        VRAMRegistry::Entry re;
        re.family  = "upscaler";
        re.subkind = "rrdbnet";
        re.label   = name;
        re.bytes   = bytes;
        re.pinned  = is_pinned;
        re.unload  = [this, k]() {
            std::unique_lock wl(mu_);
            auto it = by_key_.find(k);
            if (it == by_key_.end()) return;
            spdlog::info("UpscalerCache: registry-unload '{}'",
                         k.substr(0, k.find('|')));
            // Drop TRT engines first so their scratch returns to the
            // allocator before we release the libtorch net.
            for (auto& h : it->second.engines) {
                if (h) h->engine.reset();
            }
            by_key_.erase(it);
        };
        slot.registry_token = reg->register_entry(std::move(re));
    }

    // Lazily build / load the TRT engine. The plan cache lives next to the
    // .pth files so artists can just delete the trt_cache/ dir to force a
    // rebuild after a driver / TRT upgrade.
    if (trt_enabled_ && device.is_cuda()) {
        // Populate engine HANDLES only — actual TRT engine loads happen
        // on demand in pick_upscale_engine() when a request first selects
        // that handle. This keeps idle engines off the GPU entirely.
        auto plan_dir = path.parent_path() / "trt_cache";
        auto catalog_path = path.parent_path() / "engines.jsonl";
        auto catalog = load_engine_catalog(catalog_path);
        for (const auto& entry : catalog) {
            auto h = std::make_shared<EngineHandle>();
            h->catalog       = entry;
            h->weights_path  = path;
            h->plan_path     = plan_dir / std::filesystem::path(
                "PLACEHOLDER");  // real path computed inside build_or_load
            slot.engines.push_back(std::move(h));
        }
        spdlog::info("UpscalerCache: {} engine handle(s) registered for {} on {} "
                     "(loaded lazily on first use)",
                     slot.engines.size(), name, device.str());
    }

    {
        std::unique_lock wl(mu_);
        auto [it, _] = by_key_.emplace(k, std::move(slot));
        return it->second;
    }
}

RRDBNet UpscalerCache::get(const std::string& name, torch::Device device) {
    return get_slot(name, device).net;
}

std::size_t UpscalerCache::warmup_to_disk(const std::string& name, torch::Device device) {
    if (!trt_enabled_ || !device.is_cuda()) return 0;
    auto path = resolve(name);
    if (path.empty()) {
        spdlog::warn("warmup_to_disk: upscaler not found: {}", name);
        return 0;
    }
    if (path.extension() != ".pth" && path.extension() != ".pt") {
        spdlog::warn("warmup_to_disk: only .pth/.pt supported, got {}", path.extension().string());
        return 0;
    }

    // Load the libtorch net just long enough to feed weights into the TRT
    // builder. The net goes out of scope at the end of this function — no
    // GPU memory is retained.
    auto net = build_rrdbnet_from_pth(path);
    net->to(device);
    net->eval();
    net->to(torch::kHalf);

    auto plan_dir = path.parent_path() / "trt_cache";
    auto catalog = load_engine_catalog(path.parent_path() / "engines.jsonl");
    std::size_t built = 0;
    for (const auto& entry : catalog) {
        try {
            auto opts = catalog_to_options(entry);
            TrtRrdbnet::ensure_plan_on_disk(net, path, device, plan_dir, opts);
            ++built;   // counts both newly-built AND already-cached (uniform success)
        } catch (const std::exception& e) {
            spdlog::warn("warmup_to_disk: engine '{}' skipped for {} on {}: {}",
                         entry.kind, name, device.str(), e.what());
        }
    }
    return built;
}

// ---------------------------------------------------------------------------
// EvictableCache hooks + LRU eviction helper.
// ---------------------------------------------------------------------------

namespace {

bool slot_on_device(const std::string& key, torch::Device device) {
    // Slot keys are formatted by key_of(name, device) → "<name>|<dev.str()>".
    auto suffix = "|" + device.str();
    return key.size() >= suffix.size() &&
           key.compare(key.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::size_t slot_bytes(const UpscalerSlot& s) {
    std::size_t b = 0;
    // libtorch RRDBNet weight bytes (fp16 params + ChannelsLast metadata).
    if (s.net) {
        for (const auto& kv : s.net->named_parameters()) {
            b += kv.value().numel() * kv.value().element_size();
        }
    }
    for (const auto& h : s.engines) {
        if (h->engine) {
            b += h->engine->weight_bytes();
            b += h->engine->device_memory_bytes();
        }
    }
    return b;
}

}  // namespace

std::size_t UpscalerCache::bytes_on_device(torch::Device device) const {
    std::shared_lock rl(mu_);
    std::size_t total = 0;
    for (const auto& [key, slot] : by_key_) {
        if (!slot_on_device(key, device)) continue;
        total += slot_bytes(slot);
    }
    return total;
}

std::size_t UpscalerCache::evict_from(torch::Device device) {
    std::unique_lock wl(mu_);
    std::size_t freed = 0;
    std::size_t skipped_pinned = 0;
    for (auto& [key, slot] : by_key_) {
        if (!slot_on_device(key, device)) continue;
        if (pinned_.count(key)) {
            skipped_pinned += slot_bytes(slot);
            continue;   // pinned slot — never evict
        }
        freed += slot_bytes(slot);
        for (auto& h : slot.engines) {
            h->engine.reset();
        }
        slot.net = RRDBNet{nullptr};
    }
    {
        c10::cuda::CUDAGuard g(device);
        c10::cuda::CUDACachingAllocator::emptyCache();
    }
    if (skipped_pinned > 0) {
        spdlog::info("UpscalerCache: evicted {:.1f} MiB from {} ({:.1f} MiB pinned, kept)",
                     freed / (1024.0 * 1024.0), device.str(),
                     skipped_pinned / (1024.0 * 1024.0));
    } else {
        spdlog::info("UpscalerCache: evicted {:.1f} MiB from {}",
                     freed / (1024.0 * 1024.0), device.str());
    }
    return freed;
}

std::size_t UpscalerCache::evict_lru_until(torch::Device device,
                                           std::size_t bytes_needed)
{
    if (bytes_needed == 0) return 0;
    std::unique_lock wl(mu_);
    // Collect all loaded engines on `device` with their last_used + size,
    // EXCEPT engines belonging to a pinned slot.
    struct LRUItem {
        std::shared_ptr<EngineHandle> h;
        std::uint64_t seq;
        std::size_t bytes;
    };
    std::vector<LRUItem> items;
    for (auto& [key, slot] : by_key_) {
        if (!slot_on_device(key, device)) continue;
        if (pinned_.count(key)) continue;   // pinned — engines stay
        for (auto& h : slot.engines) {
            if (!h->engine) continue;
            items.push_back({h, h->last_used_seq.load(),
                             h->engine->weight_bytes() + h->engine->device_memory_bytes()});
        }
    }
    // Oldest first.
    std::sort(items.begin(), items.end(),
              [](const LRUItem& a, const LRUItem& b){ return a.seq < b.seq; });
    std::size_t freed = 0;
    for (auto& it : items) {
        if (freed >= bytes_needed) break;
        spdlog::info("UpscalerCache: LRU-evicting engine '{}' ({:.1f} MiB) — last_used_seq={}",
                     it.h->catalog.kind, it.bytes / (1024.0 * 1024.0), it.seq);
        it.h->engine.reset();
        freed += it.bytes;
    }
    if (freed > 0) {
        c10::cuda::CUDAGuard g(device);
        c10::cuda::CUDACachingAllocator::emptyCache();
    }
    return freed;
}

void UpscalerCache::pin_model(const std::string& name, torch::Device device) {
    std::unique_lock wl(mu_);
    pinned_.insert(key_of(name, device));
}

bool UpscalerCache::is_pinned(const std::string& name, torch::Device device) const {
    std::shared_lock rl(mu_);
    return pinned_.count(key_of(name, device)) > 0;
}

bool UpscalerCache::has(const std::string& name, torch::Device device) const {
    std::shared_lock rl(mu_);
    return by_key_.find(key_of(name, device)) != by_key_.end();
}

UpscalerCache& global_upscaler_cache() {
    static UpscalerCache inst;
    return inst;
}

namespace {

bool handle_matches_shape(const EngineHandle& h, int img_h, int img_w) {
    const auto& p = h.catalog.profile;
    if (h.catalog.use == "static") {
        return p.opt_h == img_h && p.opt_w == img_w;
    }
    if (h.catalog.use == "notile") {
        return img_h >= p.min_h && img_h <= p.max_h
            && img_w >= p.min_w && img_w <= p.max_w;
    }
    if (h.catalog.use == "tile") return true;
    return false;
}

// Monotonic counter for LRU "last used" stamping.
std::atomic<std::uint64_t> g_lru_clock{1};

// Estimate the scratch this engine will need so we can pre-evict before
// trying the allocation. Conservative: uses the catalog max profile.
std::size_t estimate_engine_bytes(const EngineCatalogEntry& e, int scale) {
    const int tile_in = std::max(e.profile.max_h, e.profile.max_w);
    // Reuses the same RRDBNet activation formula the tile picker uses.
    return estimate_rrdbnet_peak_bytes(tile_in, e.profile.max_batch, scale);
}

// Pre-flight: ask the upscaler cache to LRU-evict enough loaded engines so
// that `bytes_needed` of free device memory is available BEFORE we try to
// allocate the new engine's scratch. Returns true if we already have room
// (or freed enough); false if even after evicting everything we can't fit.
bool ensure_device_room(torch::Device device, std::size_t bytes_needed) {
    if (!device.is_cuda()) return true;
    c10::cuda::CUDAGuard g(device);
    std::size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    // Leave a 256 MiB safety pad for cuDNN workspace + transient allocs
    // (matches the daemon's default cudnn_workspace_mib).
    constexpr std::size_t kSafetyPad = 256ULL * 1024 * 1024;
    if (free_b > bytes_needed + kSafetyPad) return true;
    std::size_t shortfall = bytes_needed + kSafetyPad - free_b;
    spdlog::info("UpscalerCache: scratch alloc needs {:.1f} MiB, only {:.1f} MiB free "
                 "— evicting LRU engines to free {:.1f} MiB",
                 bytes_needed / (1024.0 * 1024.0),
                 free_b / (1024.0 * 1024.0),
                 shortfall / (1024.0 * 1024.0));
    global_upscaler_cache().evict_lru_until(device, shortfall);
    // Re-check after eviction.
    cudaMemGetInfo(&free_b, &total_b);
    return free_b > bytes_needed + kSafetyPad;
}

// Lazy-load helper: if `h.engine` is null, deserialize the plan from disk
// and allocate scratch. Returns the (now-non-null) engine pointer, or
// throws on failure. Thread-safe via per-handle mutex.
TrtRrdbnet* ensure_engine_loaded(EngineHandle& h, RRDBNet& libtorch_net,
                                 torch::Device device)
{
    if (h.engine) {
        h.last_used_seq.store(g_lru_clock.fetch_add(1, std::memory_order_relaxed));
        return h.engine.get();
    }
    std::lock_guard<std::mutex> lk(*h.load_mu);
    if (h.engine) {
        h.last_used_seq.store(g_lru_clock.fetch_add(1, std::memory_order_relaxed));
        return h.engine.get();
    }

    // Pre-evict: predict the engine's scratch and free room if needed.
    const int scale = libtorch_net->scale_;
    const std::size_t need = estimate_engine_bytes(h.catalog, scale);
    if (!ensure_device_room(device, need)) {
        // Last-ditch: drop ALL other loaded engines and retry.
        spdlog::warn("UpscalerCache: LRU eviction insufficient; dropping all "
                     "other slots on {} before loading '{}'",
                     device.str(), h.catalog.kind);
        global_upscaler_cache().evict_from(device);
    }

    auto t0 = std::chrono::steady_clock::now();
    auto opts = catalog_to_options(h.catalog);
    auto plan_dir = h.weights_path.parent_path() / "trt_cache";
    h.engine = TrtRrdbnet::build_or_load(libtorch_net, h.weights_path, device, plan_dir, opts);
    h.last_used_seq.store(g_lru_clock.fetch_add(1, std::memory_order_relaxed));
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    spdlog::info("UpscalerCache: lazy-loaded TRT engine '{}' on {} in {} ms",
                 h.catalog.kind, device.str(), ms);
    return h.engine.get();
}

}  // namespace

TrtRrdbnet* pick_upscale_engine(UpscalerSlot& slot, int h, int w,
                                std::size_t budget_bytes,
                                const std::string& forced_kind)
{
    if (slot.engines.empty()) return nullptr;
    const int scale = slot.net->scale_;
    const auto pred_bytes = estimate_rrdbnet_peak_bytes(
        std::max(h, w), /*batch=*/1, scale);
    auto dev = slot.net->parameters()[0].device();

    // Forced path: skip tier priority + shape gating, but still go through
    // ensure_engine_loaded so LRU eviction kicks in for big engines.
    if (!forced_kind.empty()) {
        for (auto& handle : slot.engines) {
            if (handle->catalog.kind != forced_kind) continue;
            try {
                return ensure_engine_loaded(*handle, slot.net, dev);
            } catch (const std::exception& e) {
                spdlog::warn("pick_upscale_engine: forced engine '{}' failed: {}",
                             forced_kind, e.what());
                return nullptr;
            }
        }
        spdlog::warn("pick_upscale_engine: forced engine '{}' not in catalog", forced_kind);
        return nullptr;
    }

    // Try each "use" tier in priority order. Within a tier, first match wins.
    for (const char* use_kind : {"static", "notile", "tile"}) {
        for (auto& handle : slot.engines) {
            if (handle->catalog.use != use_kind) continue;
            if (!handle_matches_shape(*handle, h, w)) continue;
            // For notile, also gate on budget — static & tile are exempt
            // (static is exact-size; tile handles its own budget via the
            // tile-size picker).
            if (use_kind == std::string("notile") && pred_bytes > budget_bytes) continue;
            try {
                return ensure_engine_loaded(*handle, slot.net, dev);
            } catch (const std::exception& e) {
                spdlog::warn("pick_upscale_engine: lazy load of '{}' failed: {} "
                             "— trying next candidate", handle->catalog.kind, e.what());
            }
        }
    }
    return nullptr;
}

}  // namespace foxburrow
