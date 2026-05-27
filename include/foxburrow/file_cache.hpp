#pragma once

#include "foxburrow/safetensors.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace foxburrow {

// LRU cache of SafetensorsFile instances, keyed by canonical path.
//
// Each SafetensorsFile holds a pinned host buffer (~6.5 GB for SDXL,
// ~150 MB for a typical LoRA), so the cache's `max_bytes` budget controls
// total RAM use. When inserting would exceed the budget, the least-recently-
// used entries are dropped from the cache — BUT external shared_ptr holders
// keep them alive until their last reference dies, so in-flight requests are
// never broken by eviction.
//
// Thread-safe.
class FileCache {
public:
    explicit FileCache(std::size_t max_bytes);

    // Get-or-load. If the file is already cached, refresh its LRU position
    // and return the existing handle. Otherwise open it (which pins the host
    // buffer), add to the cache, and evict LRU entries if needed.
    std::shared_ptr<SafetensorsFile> get(const std::filesystem::path& path);

    // Eviction policy: drop entries from the cache (the SafetensorsFile only
    // disappears once no one else holds a shared_ptr to it). LRU first.
    // Called automatically when inserting; can also be called manually.
    void trim_to_budget();

    // Snapshot for /status: total resident bytes (cached + held externally).
    std::size_t resident_bytes() const;
    std::size_t entry_count() const;

    // Filename stems of every cached file (e.g. "novaFurryXL_V160"). This is
    // the "warm" set — checkpoints resident in pinned host RAM, reloadable to
    // VRAM without a disk read. Matches the checkpoint `label` convention used
    // in the /status loaded_models entries, so the bot can score warm vs cold.
    std::vector<std::string> resident_labels() const;
    std::size_t max_bytes() const { return max_bytes_; }
    void set_max_bytes(std::size_t b);

    // Called when an entry is evicted from the cache map. External holders
    // (e.g. SDXLPipeline::weights_) prevent the file from destructing — so
    // the callback lets the dispatcher drop those holders too, releasing
    // the pinned-host slot back to the pool promptly. Invoked OUT OF LOCK
    // so the callback can re-enter FileCache or take other locks safely.
    using OnEvict = std::function<void(const std::filesystem::path& path)>;
    void set_on_evict(OnEvict cb);

private:
    struct Entry {
        std::filesystem::path path;
        std::shared_ptr<SafetensorsFile> file;
        std::size_t size_bytes;
        std::list<std::string>::iterator lru_it;  // points into lru_
    };

    mutable std::mutex mu_;
    std::unordered_map<std::string, Entry> entries_;
    std::list<std::string> lru_;     // front = most recent, back = oldest
    std::size_t resident_bytes_ = 0;
    std::size_t max_bytes_;
    OnEvict on_evict_;
};

}  // namespace foxburrow
