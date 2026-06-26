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
    std::unique_lock lk(meta_mu_);
    dirs_ = std::move(dirs);
}

std::vector<std::filesystem::path> UpscalerCache::dirs() const {
    std::shared_lock lk(meta_mu_);
    return dirs_;
}

std::vector<std::string> UpscalerCache::available_names() const {
    std::shared_lock lk(meta_mu_);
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
    std::shared_lock lk(meta_mu_);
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
    // Graceful-fallback resolve runs IN FRONT of the cache get: resolve the
    // requested name to an installed, loadable (.pth/.pt) file, degrading to the
    // first installed upscaler if the requested one is missing/unsupported. Only
    // then does the load/register/publish bookkeeping run (in the template).
    std::string name = requested;
    auto path = resolve(name);
    if (path.empty() || (path.extension() != ".pth" && path.extension() != ".pt")) {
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
            std::size_t ndirs;
            { std::shared_lock lk(meta_mu_); ndirs = dirs_.size(); }
            throw std::runtime_error("upscaler not found: " + requested +
                " (checked " + std::to_string(ndirs) + " dir(s)); no "
                "installed .pth/.pt upscaler to fall back to");
        }
        if (fb != requested) {
            spdlog::warn("UpscalerCache: upscaler '{}' unavailable — falling back "
                         "to installed '{}'", requested, fb);
        }
        name = fb;
        path = fb_path;
    }

    const std::string k = key_of(name, device);
    bool is_pinned = false;
    { std::shared_lock lk(meta_mu_); is_pinned = pinned_.count(k) > 0; }

    auto meta = [&]() -> VRAMRegistry::Entry {
        VRAMRegistry::Entry re;
        re.family  = "upscaler";
        re.subkind = "rrdbnet";
        re.label   = name;
        re.pinned  = is_pinned;
        return re;
    };

    auto load = [&](torch::Device dev, std::size_t& footprint)
        -> std::shared_ptr<UpscalerSlot>
    {
        // Time the cold ESRGAN load as its own LOAD_ESRGAN row so it's not folded
        // into the ESRGAN stage. No-op outside a stage run (e.g. prewarm); on the
        // stage thread when the op_esrgan stage loads it.
        ComponentLoadScope load_scope(StageKind::LOAD_ESRGAN, name);
        auto slot = std::make_shared<UpscalerSlot>();
        slot->net = build_rrdbnet_from_pth(path);
        slot->net->to(dev);
        slot->net->eval();
        if (dev.is_cuda()) {
            slot->net->to(torch::kHalf);
            for (auto& kv : slot->net->named_parameters()) {
                if (kv.value().dim() == 4) {
                    kv.value().set_data(
                        kv.value().contiguous(at::MemoryFormat::ChannelsLast));
                }
            }
        }
        footprint = resident_module_bytes(*slot->net, dev);
        spdlog::info("UpscalerCache: loaded {} on {} (fp16, channels_last, {:.1f} MiB)",
                     name, dev.str(), footprint / (1024.0 * 1024.0));
        return slot;
    };

    auto slot_ptr = cache_.get(k, device, meta, load);
    // Return a COPY with the registry token stamped on, so callers (upscale_op /
    // sdxl_helpers / op_esrgan) keep their reserve_aux/keep-set wiring working.
    // (The shared cached instance is never mutated — the token is read off the
    // template's published Entry.)
    UpscalerSlot out = *slot_ptr;
    out.registry_token = cache_.token_of(k);
    return out;
}

RRDBNet UpscalerCache::get(const std::string& name, torch::Device device) {
    return get_slot(name, device).net;
}

// ---------------------------------------------------------------------------
// EvictableCache hooks.
// ---------------------------------------------------------------------------

std::size_t UpscalerCache::bytes_on_device(torch::Device device) const {
    auto on_dev   = [](const std::string& key, torch::Device d) {
        return slot_on_device(key, d);
    };
    auto bytes_of = [](const UpscalerSlot& s, torch::Device d) {
        return s.net ? resident_module_bytes(*s.net, d) : std::size_t{0};
    };
    return cache_.bytes_on_device(device, bytes_of, on_dev);
}

std::size_t UpscalerCache::evict_from(torch::Device device) {
    auto on_dev   = [](const std::string& key, torch::Device d) {
        return slot_on_device(key, d);
    };
    auto bytes_of = [](const UpscalerSlot& s, torch::Device d) {
        return s.net ? resident_module_bytes(*s.net, d) : std::size_t{0};
    };
    auto pinned   = [&](const std::string& key) {
        std::shared_lock lk(meta_mu_);
        return pinned_.count(key) > 0;
    };

    std::size_t skipped_pinned = 0;
    auto to_unload = cache_.evictable_tokens(device, bytes_of, on_dev, pinned,
                                             skipped_pinned);
    std::size_t freed = 0;
    if (auto* reg = vram_registry_for(device)) {
        for (auto t : to_unload) freed += reg->unload(t);
    } else {
        freed = cache_.erase_on_device(device, bytes_of, on_dev, pinned);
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
    const std::string k = key_of(name, device);
    {
        std::unique_lock wl(meta_mu_);
        pinned_.insert(k);
    }
    VRAMRegistry::Token token = cache_.token_of(k);
    if (token != VRAMRegistry::kInvalidToken) {
        if (auto* reg = vram_registry_for(device)) reg->pin(token, true);
    }
}

bool UpscalerCache::is_pinned(const std::string& name, torch::Device device) const {
    std::shared_lock rl(meta_mu_);
    return pinned_.count(key_of(name, device)) > 0;
}

bool UpscalerCache::has(const std::string& name, torch::Device device) const {
    return cache_.has(key_of(name, device));
}

UpscalerCache& global_upscaler_cache() {
    static UpscalerCache inst;
    return inst;
}

}  // namespace foxburrow
