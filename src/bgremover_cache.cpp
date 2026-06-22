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
    std::unique_lock lk(mu_);
    dirs_ = std::move(dirs);
}

std::vector<std::filesystem::path> BgremoverCache::dirs() const {
    std::shared_lock lk(mu_);
    return dirs_;
}

std::vector<std::string> BgremoverCache::available_names() const {
    namespace fs = std::filesystem;
    std::shared_lock lk(mu_);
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
    {
        std::shared_lock rl(mu_);
        auto it = by_key_.find(k);
        if (it != by_key_.end()) {
            if (auto* reg = vram_registry_for(device); reg && it->second.token) {
                reg->touch(it->second.token);
            }
            return it->second.loaded;
        }
    }
    std::shared_ptr<std::mutex> lock_ptr;
    {
        std::unique_lock wl(mu_);
        auto& slot = load_locks_[k];
        if (!slot) slot = std::make_shared<std::mutex>();
        lock_ptr = slot;
    }
    std::lock_guard load_guard(*lock_ptr);

    // Bound load_locks_ WITHOUT breaking per-key serialization. `name` is
    // request-controlled (unknown ?model= throws below), so the error path
    // must erase to stay bounded; the SUCCESS path erases inside the by_key_
    // publish critical section so a concurrent waiter / new entrant's fast
    // path never re-creates the lock and two loads can't race. This guard
    // covers only the throw / early-return paths.
    bool load_published = false;
    struct LoadLockGuard {
        BgremoverCache* self; const std::string& key; const bool& published;
        ~LoadLockGuard() {
            if (published) return;
            std::unique_lock wl(self->mu_);
            self->load_locks_.erase(key);
        }
    } load_lock_guard{this, k, load_published};

    {
        std::shared_lock rl(mu_);
        auto it = by_key_.find(k);
        if (it != by_key_.end()) {
            if (auto* reg = vram_registry_for(device); reg && it->second.token) {
                reg->touch(it->second.token);
            }
            return it->second.loaded;
        }
    }

    auto path = resolve(dirs_, name);
    if (path.empty()) {
        throw std::runtime_error("bgremover not found: '" + name +
            "' (checked " + std::to_string(dirs_.size()) + " dir(s))");
    }
    spdlog::info("BgremoverCache: loading '{}' on {}", name, device.str());
    ComponentLoadScope load_scope(StageKind::LOAD_BGREMOVE, stage_model_or(name));
    auto loaded = build_birefnet(path, device, dtype);

    VRAMRegistry::Token token = VRAMRegistry::kInvalidToken;
    if (auto* reg = vram_registry_for(device)) {
        const bool is_pinned = pinned_.count(k) > 0;
        VRAMRegistry::Entry re;
        re.family  = "bgremover";
        re.subkind = "birefnet";
        re.label   = name;
        re.bytes   = loaded.bytes;
        re.pinned  = is_pinned;
        re.unload  = [this, k]() -> bool {
            std::unique_lock wl(mu_);
            auto it = by_key_.find(k);
            // audit: slot not yet published into by_key_ (register_entry runs before the emplace) —
            // DECLINE so the registry keeps tracking the still-resident model instead of orphaning it.
            if (it == by_key_.end()) return false;
            spdlog::info("BgremoverCache: registry-unload '{}' on {}",
                         k.substr(0, k.find('|')), k.substr(k.find('|') + 1));
            by_key_.erase(it);
            return true;
        };
        token = reg->register_entry(std::move(re));
    }
    {
        std::unique_lock wl(mu_);
        Entry ent;
        ent.loaded = loaded;
        ent.token  = token;
        by_key_[k] = std::move(ent);
        load_locks_.erase(k);   // erase atomically with publish
        load_published = true;
        return loaded;
    }
}

// ---------- EvictableCache surface ----------

namespace {
std::string device_of_key(const std::string& key) {
    auto bar = key.find('|');
    return bar == std::string::npos ? "" : key.substr(bar + 1);
}
}  // namespace

std::size_t BgremoverCache::bytes_on_device(torch::Device device) const {
    std::shared_lock rl(mu_);
    const std::string dev_str = device.str();
    std::size_t total = 0;
    for (const auto& [key, ent] : by_key_) {
        if (device_of_key(key) != dev_str) continue;
        total += ent.loaded.bytes;
    }
    return total;
}

std::size_t BgremoverCache::evict_from(torch::Device device) {
    std::vector<VRAMRegistry::Token> to_unload;
    std::size_t skipped_pinned = 0;
    {
        std::shared_lock rl(mu_);
        const std::string dev_str = device.str();
        for (const auto& [key, ent] : by_key_) {
            if (device_of_key(key) != dev_str) continue;
            if (pinned_.count(key)) { skipped_pinned += ent.loaded.bytes; continue; }
            if (ent.token) to_unload.push_back(ent.token);
        }
    }
    std::size_t freed = 0;
    if (auto* reg = vram_registry_for(device)) {
        for (auto t : to_unload) freed += reg->unload(t);
    } else {
        std::unique_lock wl(mu_);
        const std::string dev_str = device.str();
        for (auto it = by_key_.begin(); it != by_key_.end(); ) {
            if (device_of_key(it->first) != dev_str) { ++it; continue; }
            if (pinned_.count(it->first)) { ++it; continue; }
            freed += it->second.loaded.bytes;
            it = by_key_.erase(it);
        }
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
    VRAMRegistry::Token token = VRAMRegistry::kInvalidToken;
    {
        std::unique_lock wl(mu_);
        pinned_.insert(k);
        auto it = by_key_.find(k);
        if (it != by_key_.end()) token = it->second.token;
    }
    if (token != VRAMRegistry::kInvalidToken) {
        if (auto* reg = vram_registry_for(device)) reg->pin(token, true);
    }
}

bool BgremoverCache::is_pinned(const std::string& name, torch::Device device) const {
    std::shared_lock rl(mu_);
    return pinned_.count(make_key(name, device)) > 0;
}

BgremoverCache& global_bgremover_cache() {
    static BgremoverCache inst;
    return inst;
}

}  // namespace foxburrow
