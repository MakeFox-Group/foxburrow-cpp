#include "foxburrow/file_cache.hpp"

#include "foxburrow/event_bus.hpp"
#include "foxburrow/events.hpp"
#include "foxburrow/model_loader_gate.hpp"

#include <spdlog/spdlog.h>

namespace foxburrow {

namespace {
// Publish HostModelDropped for each evicted label. Always called OUT OF LOCK.
void publish_dropped(EventBus* bus, const std::vector<std::string>& labels) {
    if (!bus) return;
    for (const auto& l : labels) bus->publish(HostModelDropped{l});
}
}  // namespace

FileCache::FileCache(std::size_t max_bytes) : max_bytes_(max_bytes) {}

void FileCache::set_on_evict(OnEvict cb) {
    std::lock_guard lg(mu_);
    on_evict_ = std::move(cb);
}

void FileCache::set_event_bus(EventBus* bus) {
    std::lock_guard lg(mu_);
    bus_ = bus;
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

    // Single-flight: if another thread is already building this exact file,
    // park on its latch instead of redundantly reading the same file from disk.
    if (auto fit = inflight_.find(key); fit != inflight_.end()) {
        auto latch = fit->second;
        lock.unlock();
        std::unique_lock llk(latch->m);
        latch->cv.wait(llk, [&] { return latch->done; });
        if (latch->error) std::rethrow_exception(latch->error);
        return latch->file;
    }

    // We are the winner. Register the latch so concurrent same-key callers park.
    auto latch = std::make_shared<InFlight>();
    inflight_.emplace(key, latch);

    std::vector<std::string> dropped;   // evicted labels (HostModelDropped, out of lock)

    // Pre-evict to budget BEFORE we open the new file so any pinned slot the LRU
    // file is holding gets returned to the pool first — otherwise the new
    // SafetensorsFile::open blocks waiting for a slot that won't free until the
    // old SafetensorsFile destructs (which happens AFTER the new one's load).
    std::size_t new_size = 0;
    try {
        new_size = static_cast<std::size_t>(std::filesystem::file_size(path));
    } catch (...) {
        // Best-effort: post-open trim below still runs once the real size is known.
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
            dropped.push_back(victim_path.stem().string());
            resident_bytes_ -= vit->second.size_bytes;
            lru_.pop_back();
            entries_.erase(vit);
            // Drop external holders (SDXL pipeline mgr_, etc.) OUT OF LOCK
            // so the callback can re-enter FileCache or take other locks.
            if (on_evict_) {
                lock.unlock();
                on_evict_(victim_path);
                lock.lock();
                if (resident_bytes_ + new_size <= max_bytes_) break;
            }
        }
    }

    // Release the lock during the slow open (mmap + resident pread + post-math)
    // so callers for OTHER files hit the cache / open in parallel; callers for
    // THIS file park on `latch` above.
    lock.unlock();
    std::shared_ptr<SafetensorsFile> file;
    std::exception_ptr build_err;
    // Global disk-loader concurrency gate (default 3 permits). Caps total
    // concurrent cold reads system-wide across this cache and the typed
    // Cache<T>. Token releases on scope exit.
    {
        auto load_token = model_loader_gate().acquire();
        try {
            file = SafetensorsFile::open(path);
        } catch (...) {
            build_err = std::current_exception();
        }
    }
    lock.lock();
    inflight_.erase(key);   // marker gone regardless of outcome

    // On failure: publish the drops we already made, fail the latch (so parked
    // waiters get the error rather than hanging or seeing null), and rethrow.
    if (build_err) {
        EventBus* bus = bus_;
        lock.unlock();
        publish_dropped(bus, dropped);
        { std::lock_guard llk(latch->m); latch->error = build_err; latch->done = true; }
        latch->cv.notify_all();
        std::rethrow_exception(build_err);
    }

    const std::size_t size = file->file_size();
    const int         home = file->home_node();
    const std::string stem = path.stem().string();

    try {
        lru_.push_front(key);
        Entry e;
        e.path = path;
        e.file = file;
        e.size_bytes = size;
        e.lru_it = lru_.begin();
        entries_[key] = std::move(e);
        resident_bytes_ += size;
    } catch (...) {
        if (!lru_.empty() && lru_.front() == key) lru_.pop_front();
        auto insert_err = std::current_exception();
        EventBus* bus = bus_;
        lock.unlock();
        publish_dropped(bus, dropped);
        { std::lock_guard llk(latch->m); latch->error = insert_err; latch->done = true; }
        latch->cv.notify_all();
        std::rethrow_exception(insert_err);
    }

    spdlog::info("file_cache: loaded {} ({:.2f} MiB, home node {}) [resident: {:.2f} GiB / {:.2f} GiB max]",
                 path.filename().string(),
                 size / (1024.0 * 1024.0), home,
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
        dropped.push_back(vit->second.path.stem().string());
        resident_bytes_ -= vit->second.size_bytes;
        lru_.pop_back();
        entries_.erase(vit);
    }

    EventBus* bus = bus_;
    lock.unlock();

    // Wake parked same-key callers with the result, then publish events.
    { std::lock_guard llk(latch->m); latch->file = file; latch->done = true; }
    latch->cv.notify_all();
    publish_dropped(bus, dropped);
    if (bus) bus->publish(HostModelHomed{stem, home, size});
    return file;
}

void FileCache::trim_to_budget() {
    std::vector<std::string> dropped;
    EventBus* bus = nullptr;
    {
        std::unique_lock lock(mu_);
        bus = bus_;
        while (resident_bytes_ > max_bytes_ && !lru_.empty()) {
            const std::string victim = lru_.back();
            auto vit = entries_.find(victim);
            if (vit == entries_.end()) { lru_.pop_back(); continue; }
            dropped.push_back(vit->second.path.stem().string());
            resident_bytes_ -= vit->second.size_bytes;
            lru_.pop_back();
            entries_.erase(vit);
        }
    }
    publish_dropped(bus, dropped);
}

std::size_t FileCache::resident_bytes() const {
    std::lock_guard lock(mu_);
    return resident_bytes_;
}

std::size_t FileCache::entry_count() const {
    std::lock_guard lock(mu_);
    return entries_.size();
}

std::vector<FileCache::EntryInfo> FileCache::resident_entries() const {
    std::lock_guard lock(mu_);
    std::vector<EntryInfo> out;
    out.reserve(entries_.size());
    std::size_t pos = 0;
    for (const auto& k : lru_) {
        auto it = entries_.find(k);
        if (it == entries_.end()) { ++pos; continue; }
        out.push_back({it->second.path, it->second.size_bytes, pos});
        ++pos;
    }
    return out;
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
