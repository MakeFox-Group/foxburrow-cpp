#include "foxburrow/file_cache.hpp"

#include <spdlog/spdlog.h>

namespace foxburrow {

FileCache::FileCache(std::size_t max_bytes) : max_bytes_(max_bytes) {}

std::shared_ptr<SafetensorsFile> FileCache::get(const std::filesystem::path& path) {
    const auto key = std::filesystem::weakly_canonical(path).string();

    std::unique_lock lock(mu_);
    auto it = entries_.find(key);
    if (it != entries_.end()) {
        // Move to front of LRU.
        lru_.erase(it->second.lru_it);
        lru_.push_front(key);
        it->second.lru_it = lru_.begin();
        return it->second.file;
    }

    // Not cached — load now. Release the lock during the slow open (mmap +
    // pinned alloc + memcpy) so other threads can hit the cache concurrently.
    lock.unlock();
    auto file = SafetensorsFile::open(path);
    const std::size_t size = file->file_size();
    lock.lock();

    // Recheck for race: another thread may have inserted while we were opening.
    it = entries_.find(key);
    if (it != entries_.end()) {
        lru_.erase(it->second.lru_it);
        lru_.push_front(key);
        it->second.lru_it = lru_.begin();
        return it->second.file;
    }

    lru_.push_front(key);
    Entry e;
    e.path = path;
    e.file = file;
    e.size_bytes = size;
    e.lru_it = lru_.begin();
    entries_[key] = std::move(e);
    resident_bytes_ += size;

    spdlog::info("file_cache: loaded {} ({:.2f} MiB) [resident: {:.2f} GiB / {:.2f} GiB max]",
                 path.filename().string(),
                 size / (1024.0 * 1024.0),
                 resident_bytes_ / (1024.0 * 1024.0 * 1024.0),
                 max_bytes_ / (1024.0 * 1024.0 * 1024.0));

    // Evict if over budget.
    while (resident_bytes_ > max_bytes_ && lru_.size() > 1) {
        const std::string victim = lru_.back();
        auto vit = entries_.find(victim);
        if (vit == entries_.end()) { lru_.pop_back(); continue; }
        spdlog::info("file_cache: evicting {} ({:.2f} MiB)",
                     vit->second.path.filename().string(),
                     vit->second.size_bytes / (1024.0 * 1024.0));
        resident_bytes_ -= vit->second.size_bytes;
        lru_.pop_back();
        entries_.erase(vit);
    }
    return file;
}

void FileCache::trim_to_budget() {
    std::unique_lock lock(mu_);
    while (resident_bytes_ > max_bytes_ && !lru_.empty()) {
        const std::string victim = lru_.back();
        auto vit = entries_.find(victim);
        if (vit == entries_.end()) { lru_.pop_back(); continue; }
        resident_bytes_ -= vit->second.size_bytes;
        lru_.pop_back();
        entries_.erase(vit);
    }
}

std::size_t FileCache::resident_bytes() const {
    std::lock_guard lock(mu_);
    return resident_bytes_;
}

std::size_t FileCache::entry_count() const {
    std::lock_guard lock(mu_);
    return entries_.size();
}

void FileCache::set_max_bytes(std::size_t b) {
    {
        std::lock_guard lock(mu_);
        max_bytes_ = b;
    }
    trim_to_budget();
}

}  // namespace foxburrow
