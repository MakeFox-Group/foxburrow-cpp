#include "foxburrow/file_cache.hpp"

#include <spdlog/spdlog.h>

namespace foxburrow {

FileCache::FileCache(std::size_t max_bytes) : max_bytes_(max_bytes) {}

void FileCache::set_on_evict(OnEvict cb) {
    std::lock_guard lg(mu_);
    on_evict_ = std::move(cb);
}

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

    // Not cached. Pre-evict to budget BEFORE we open the new file so any
    // pinned slot the LRU file is holding gets returned to the pool first —
    // otherwise the new SafetensorsFile::open blocks waiting for a slot
    // that won't free until the old SafetensorsFile destructs (which
    // happens AFTER the new one's load completes).
    //
    // Stat the file outside the lock so we know its size; then evict
    // under-lock until making room would still fit it.
    std::size_t new_size = 0;
    try {
        new_size = static_cast<std::size_t>(std::filesystem::file_size(path));
    } catch (...) {
        // Best-effort: if stat fails, fall through with new_size=0; the
        // post-open eviction below will still trim once we know the real size.
    }
    if (new_size > 0) {
        while (resident_bytes_ + new_size > max_bytes_ && !lru_.empty()) {
            const std::string victim = lru_.back();
            auto vit = entries_.find(victim);
            if (vit == entries_.end()) { lru_.pop_back(); continue; }
            spdlog::info("file_cache: pre-evicting {} ({:.2f} MiB) to make room for {} ({:.2f} MiB)",
                         vit->second.path.filename().string(),
                         vit->second.size_bytes / (1024.0 * 1024.0),
                         path.filename().string(),
                         new_size / (1024.0 * 1024.0));
            const auto victim_path = vit->second.path;
            resident_bytes_ -= vit->second.size_bytes;
            lru_.pop_back();
            entries_.erase(vit);
            // Drop external holders (SDXL pipeline mgr_, etc.) OUT OF LOCK
            // so the callback can re-enter FileCache or take other locks.
            if (on_evict_) {
                lock.unlock();
                on_evict_(victim_path);
                lock.lock();
                // entries_ may have changed; if we're done with budget, exit.
                if (resident_bytes_ + new_size <= max_bytes_) break;
            }
        }
    }

    // Release the lock during the slow open (mmap + pinned alloc + memcpy)
    // so other threads can hit the cache concurrently.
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

    // Belt-and-suspenders: if stat() didn't match the real file_size() (rare —
    // e.g. file was truncated under us), trim again now that we know real size.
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

std::vector<std::string> FileCache::resident_labels() const {
    std::lock_guard lock(mu_);
    std::vector<std::string> out;
    out.reserve(entries_.size());
    for (const auto& [key, e] : entries_) {
        // key is the canonical path; the checkpoint label is its filename stem
        // (matches the loaded_models[].label convention).
        out.push_back(e.path.stem().string());
    }
    return out;
}

void FileCache::set_max_bytes(std::size_t b) {
    {
        std::lock_guard lock(mu_);
        max_bytes_ = b;
    }
    trim_to_budget();
}

}  // namespace foxburrow
