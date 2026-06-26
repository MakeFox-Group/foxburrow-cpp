#include "foxburrow/upscaler_cache.hpp"

#include "foxburrow/module_bytes.hpp"
#include "foxburrow/realesrgan.hpp"
#include "foxburrow/stage_bus.hpp"   // ComponentLoadScope (LOAD_ESRGAN timing)

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>

#include <algorithm>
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

bool slot_on_device(const std::string& key, torch::Device device) {
    auto suffix = "|" + device.str();
    return key.size() >= suffix.size() &&
           key.compare(key.size() - suffix.size(), suffix.size(), suffix) == 0;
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

UpscalerSlot UpscalerCache::get_slot(const std::string& requested, torch::Device device) {
    // Fast path: already loaded under the requested name.
    {
        std::shared_lock rl(mu_);
        auto it = by_key_.find(key_of(requested, device));
        if (it != by_key_.end()) return it->second;
    }

    // Resolve to an installed, loadable (.pth/.pt) file.
    std::string name = requested;
    auto path = resolve(name);
    if (path.empty() || (path.extension() != ".pth" && path.extension() != ".pt")) {
        // Requested upscaler is missing or an unsupported format — fall back to
        // the first installed, loadable upscaler so /upscale degrades
        // gracefully instead of failing the whole job.
        std::string fb;
        std::filesystem::path fb_path;
        for (const auto& cand : available_names()) {
            auto cp = resolve(cand);
            if (!cp.empty() && (cp.extension() == ".pth" || cp.extension() == ".pt")) {
                fb = cand;
                fb_path = cp;
                break;
            }
        }
        if (fb.empty()) {
            throw std::runtime_error("upscaler not found: " + requested +
                " (checked " + std::to_string(dirs_.size()) + " dir(s)); no "
                "installed .pth/.pt upscaler to fall back to");
        }
        if (fb != requested) {
            spdlog::warn("UpscalerCache: upscaler '{}' unavailable — falling back "
                         "to installed '{}'", requested, fb);
        }
        name = fb;
        path = fb_path;

        // The fallback may already be loaded under its own key.
        std::shared_lock rl(mu_);
        auto it = by_key_.find(key_of(name, device));
        if (it != by_key_.end()) return it->second;
    }

    const std::string k = key_of(name, device);

    // Single-flight: serialize concurrent cold loads of THIS key, then re-check
    // by_key_ (another thread may have published while we waited for the lock).
    // Without this, two cold get_slot(name,dev) both build + both register_entry
    // (double token) and the 2nd emplace below no-ops, leaking a GPU net + token.
    std::shared_ptr<std::mutex> load_lock;
    {
        std::lock_guard llg(load_mu_);
        auto& m = load_locks_[k];
        if (!m) m = std::make_shared<std::mutex>();
        load_lock = m;
    }
    std::lock_guard load_guard(*load_lock);
    {
        std::shared_lock rl(mu_);
        auto it = by_key_.find(k);
        if (it != by_key_.end()) return it->second;
    }

    // Time the cold ESRGAN load as its own LOAD_ESRGAN row so it's not folded into the ESRGAN stage.
    // No-op outside a stage run (e.g. prewarm); on the stage thread when the op_esrgan stage loads it.
    ComponentLoadScope load_scope(StageKind::LOAD_ESRGAN, name);
    UpscalerSlot slot;
    slot.net = build_rrdbnet_from_pth(path);
    // Bracket the on-device materialisation with the allocator's per-process
    // allocated_bytes counter; floor with the exact storage footprint.
    const auto before_bytes = allocated_bytes_on(device);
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
        c10::cuda::CUDAGuard g(device);
        torch::cuda::synchronize(device.index());
    }
    const auto after_bytes = allocated_bytes_on(device);
    const std::size_t measured = std::max(
        (after_bytes > before_bytes) ? (after_bytes - before_bytes) : std::size_t{0},
        resident_module_bytes(*slot.net, device));
    spdlog::info("UpscalerCache: loaded {} on {} (fp16, channels_last, {:.1f} MiB)",
                 name, device.str(), measured / (1024.0 * 1024.0));

    // Register the libtorch RRDBNet with the per-device VRAMRegistry so it
    // shows up in /vram and participates in cross-cache LRU + placement.
    if (auto* reg = vram_registry_for(device)) {
        const bool is_pinned = pinned_.count(k) > 0;
        VRAMRegistry::Entry re;
        re.family  = "upscaler";
        re.subkind = "rrdbnet";
        re.label   = name;
        re.bytes   = measured;
        re.pinned  = is_pinned;
        re.unload  = [this, k]() -> bool {
            std::unique_lock wl(mu_);
            auto it = by_key_.find(k);
            // audit: slot not yet published into by_key_ (register_entry ran before the emplace
            // below) — the model IS still resident, so DECLINE (false) and let the registry keep
            // tracking it. Returning true here debited the bytes + erased the token mid-window,
            // leaving the about-to-be-inserted slot holding a dead token (orphan + under-count).
            if (it == by_key_.end()) return false;
            spdlog::info("UpscalerCache: registry-unload '{}'",
                         k.substr(0, k.find('|')));
            by_key_.erase(it);
            return true;
        };
        slot.registry_token = reg->register_entry(std::move(re));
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

// ---------------------------------------------------------------------------
// EvictableCache hooks.
// ---------------------------------------------------------------------------

std::size_t UpscalerCache::bytes_on_device(torch::Device device) const {
    std::shared_lock rl(mu_);
    std::size_t total = 0;
    for (const auto& [key, slot] : by_key_) {
        if (!slot_on_device(key, device)) continue;
        total += (slot.net ? resident_module_bytes(*slot.net, device) : std::size_t{0});
    }
    return total;
}

std::size_t UpscalerCache::evict_from(torch::Device device) {
    std::unique_lock wl(mu_);
    std::size_t freed = 0;
    std::size_t skipped_pinned = 0;
    for (auto& [key, slot] : by_key_) {
        if (!slot_on_device(key, device)) continue;
        const bool slot_pinned = pinned_.count(key) > 0;
        if (slot_pinned) {
            skipped_pinned += (slot.net ? resident_module_bytes(*slot.net, device) : std::size_t{0});
            continue;
        }
        freed += (slot.net ? resident_module_bytes(*slot.net, device) : std::size_t{0});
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

}  // namespace foxburrow
