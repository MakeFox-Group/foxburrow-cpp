#include "foxburrow/bgremover_cache.hpp"
#include "foxburrow/stage_bus.hpp"   // ComponentLoadScope / stage_model_or (LOAD_BGREMOVE timing)

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <spdlog/spdlog.h>

#include <set>

namespace foxburrow {

namespace {

std::string make_key(const std::string& name, torch::Device device) {
    return name + "|" + device.str();
}

// Resolve <root>/<name>/model.safetensors. Returns empty path if not found.
std::filesystem::path resolve(const std::vector<std::filesystem::path>& dirs,
                              const std::string& name)
{
    namespace fs = std::filesystem;
    for (const auto& d : dirs) {
        std::error_code ec;
        if (!fs::is_directory(d, ec)) continue;
        auto cand = d / name / "model.safetensors";
        if (fs::exists(cand, ec)) return cand;
    }
    return {};
}

}  // namespace

void BgremoverCache::set_dirs(std::vector<std::filesystem::path> dirs) {
    std::unique_lock lk(meta_mu_);
    dirs_ = std::move(dirs);
}

std::vector<std::filesystem::path> BgremoverCache::dirs() const {
    std::shared_lock lk(meta_mu_);
    return dirs_;
}

std::vector<std::string> BgremoverCache::available_names() const {
    namespace fs = std::filesystem;
    std::shared_lock lk(meta_mu_);
    std::set<std::string> uniq;
    for (const auto& d : dirs_) {
        std::error_code ec;
        if (!fs::is_directory(d, ec)) continue;
        for (auto& de : fs::directory_iterator(d, ec)) {
            std::error_code ec2;
            if (!de.is_directory(ec2)) continue;
            auto w = de.path() / "model.safetensors";
            if (fs::exists(w, ec2)) {
                uniq.insert(de.path().filename().string());
            }
        }
    }
    return {uniq.begin(), uniq.end()};
}

LoadedBiRefNet BgremoverCache::get(const std::string& name, torch::Device device,
                                   c10::ScalarType dtype)
{
    const std::string k = make_key(name, device);

    // Snapshot discovery dirs + pin state for this load (the template runs the
    // loader out of its own lock; dirs_/pinned_ are our state under meta_mu_).
    std::vector<std::filesystem::path> dirs_snapshot;
    bool is_pinned = false;
    {
        std::shared_lock lk(meta_mu_);
        dirs_snapshot = dirs_;
        is_pinned     = pinned_.count(k) > 0;
    }

    // Resolve up front so a missing model throws before we touch the load lock.
    auto path = resolve(dirs_snapshot, name);
    if (path.empty()) {
        throw std::runtime_error("bgremover not found: '" + name +
            "' (checked " + std::to_string(dirs_snapshot.size()) + " dir(s))");
    }

    auto meta = [&]() -> VRAMRegistry::Entry {
        VRAMRegistry::Entry re;
        re.family  = "bgremover";
        re.subkind = "birefnet";
        re.label   = name;
        re.pinned  = is_pinned;
        return re;
    };

    auto load = [&](torch::Device dev, std::size_t& footprint)
        -> std::shared_ptr<LoadedBiRefNet>
    {
        spdlog::info("BgremoverCache: loading '{}' on {}", name, dev.str());
        ComponentLoadScope load_scope(StageKind::LOAD_BGREMOVE, stage_model_or(name));
        auto loaded = build_birefnet(path, dev, dtype);
        footprint = loaded.bytes;
        return std::make_shared<LoadedBiRefNet>(std::move(loaded));
    };

    return *cache_.get(k, device, meta, load);
}

// ---------- EvictableCache surface ----------

namespace {
std::string device_of_key(const std::string& key) {
    auto bar = key.find('|');
    return bar == std::string::npos ? "" : key.substr(bar + 1);
}
}  // namespace

std::size_t BgremoverCache::bytes_on_device(torch::Device device) const {
    const std::string dev_str = device.str();
    auto on_dev   = [&](const std::string& key, torch::Device) {
        return device_of_key(key) == dev_str;
    };
    auto bytes_of = [](const LoadedBiRefNet& l, torch::Device) { return l.bytes; };
    return cache_.bytes_on_device(device, bytes_of, on_dev);
}

std::size_t BgremoverCache::evict_from(torch::Device device) {
    const std::string dev_str = device.str();
    auto on_dev   = [&](const std::string& key, torch::Device) {
        return device_of_key(key) == dev_str;
    };
    auto bytes_of = [](const LoadedBiRefNet& l, torch::Device) { return l.bytes; };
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
    }
    if (skipped_pinned > 0) {
        spdlog::info("BgremoverCache: evicted {:.1f} MiB from {} ({:.1f} MiB pinned, kept)",
                     freed / (1024.0 * 1024.0), device.str(),
                     skipped_pinned / (1024.0 * 1024.0));
    } else {
        spdlog::info("BgremoverCache: evicted {:.1f} MiB from {}",
                     freed / (1024.0 * 1024.0), device.str());
    }
    return freed;
}

void BgremoverCache::pin_model(const std::string& name, torch::Device device) {
    const std::string k = make_key(name, device);
    {
        std::unique_lock wl(meta_mu_);
        pinned_.insert(k);
    }
    VRAMRegistry::Token token = cache_.token_of(k);
    if (token != VRAMRegistry::kInvalidToken) {
        if (auto* reg = vram_registry_for(device)) reg->pin(token, true);
    }
}

bool BgremoverCache::is_pinned(const std::string& name, torch::Device device) const {
    std::shared_lock rl(meta_mu_);
    return pinned_.count(make_key(name, device)) > 0;
}

BgremoverCache& global_bgremover_cache() {
    static BgremoverCache inst;
    return inst;
}

}  // namespace foxburrow
