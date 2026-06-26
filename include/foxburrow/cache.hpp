#pragma once

#include "foxburrow/model_loader_gate.hpp"

#include <spdlog/spdlog.h>

#include <condition_variable>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace foxburrow {

// Generic LRU cache of immutable typed objects, keyed by canonical path.
//
// Built directly from `FileCache` — same single-flight + LRU + on_evict
// semantics — but templated so the cache can hold typed values (e.g.
// `SDXLCheckpoint`) instead of `SafetensorsFile`. Two key shape changes:
//
//   1. Values are read-only after construction: `get_or_load` returns
//      `shared_ptr<const T>`. Once the loader returns, no API on the cached
//      object can mutate it. This is what lets N GpuRunner threads read
//      from the same cached value in parallel with NO locking — there is
//      no writer to race against.
//
//   2. The loader is a caller-supplied closure (rather than a hard-coded
//      `SafetensorsFile::open`). The closure runs ONCE per cold key, OUT
//      OF LOCK. Concurrent same-key callers park on a per-key latch (its
//      own `mutex` + `condition_variable`), not the cache mutex — so a
//      slow cold load on key A never blocks fast hits on key B.
//
// Eviction policy is byte-budgeted LRU. The cached value reports its size
// via a member `bytes() const noexcept` (i.e. the type T must implement
// `std::size_t bytes() const noexcept`). When inserting would exceed the
// budget, the least-recently-used entries are dropped from the cache map.
// External shared_ptr holders keep dropped values alive until their last
// reference dies — so in-flight workers are NEVER torn down by an eviction
// they're racing with.
//
// Thread-safe.
template <typename T>
class Cache {
public:
    using OnEvict = std::function<void(const std::filesystem::path&)>;

    // The loader receives an early-release callback for the disk-loader
    // gate. Loaders whose work splits into a serial disk-read phase and a
    // parallel CPU phase can call `release_gate()` between the two so the
    // gate doesn't keep other cold loads waiting through the (parallel-
    // safe) CPU phase. Idempotent — calling release_gate() multiple times
    // or never calling it are both fine; the cache always releases at the
    // end of the loader's scope as a safety net.
    using GateRelease = std::function<void()>;
    using Loader      = std::function<std::shared_ptr<const T>(GateRelease)>;

    explicit Cache(std::size_t max_bytes) : max_bytes_(max_bytes) {}

    void set_on_evict(OnEvict cb) {
        std::lock_guard lg(mu_);
        on_evict_ = std::move(cb);
    }

    // Cache hit: refresh LRU, return existing handle.
    // Cache miss: register a per-key single-flight latch, release the
    // cache mutex, invoke `loader()` out of lock to build the value (this
    // is the slow path — disk reads, dtype conversion, etc.), then re-take
    // the cache mutex, insert into the map, pre-evict to budget, drop
    // external holders for evicted entries via `on_evict_`, and finally
    // wake every parked same-key caller. Concurrent same-key callers see
    // exactly ONE loader invocation; everyone else returns the cached
    // value.
    std::shared_ptr<const T> get_or_load(
        const std::filesystem::path& path, const Loader& loader,
        bool ephemeral = false)
    {
        const auto key = std::filesystem::weakly_canonical(path).string();

        std::unique_lock lock(mu_);
        if (auto it = entries_.find(key); it != entries_.end()) {
            lru_.erase(it->second.lru_it);
            lru_.push_front(key);
            it->second.lru_it = lru_.begin();
            return it->second.value;
        }

        // Single-flight: park if another thread is already building the value.
        if (auto fit = inflight_.find(key); fit != inflight_.end()) {
            auto latch = fit->second;
            lock.unlock();
            std::unique_lock llk(latch->m);
            latch->cv.wait(llk, [&] { return latch->done; });
            if (latch->error) std::rethrow_exception(latch->error);
            return latch->value;
        }

        // We're the winner. Register the latch so concurrent same-key callers park.
        auto latch = std::make_shared<InFlight>();
        inflight_.emplace(key, latch);

        // Release the lock during the slow loader. Callers for OTHER keys
        // run in parallel against the cache; same-key callers park on the
        // latch above.
        lock.unlock();

        std::shared_ptr<const T> value;
        std::exception_ptr build_err;
        // Global disk-loader concurrency gate. At most N (default 3) cold
        // loaders run from disk system-wide; further callers park here.
        // Same-key callers are already parked on the inflight latch above,
        // so this only bounds DIFFERENT-key concurrent loads.
        //
        // The loader can call the `release_gate` callback early to release
        // the permit after its serial-disk-read phase, so its parallel-safe
        // CPU phase (dtype conversion, etc.) doesn't keep other cold loads
        // waiting. The cache also releases at scope exit as a safety net
        // (idempotent via the shared_ptr<Token>).
        const auto t_gate_begin = std::chrono::steady_clock::now();
        auto load_token = std::make_shared<ModelLoaderGate::Token>(
            model_loader_gate().acquire());
        const auto t_loader_begin = std::chrono::steady_clock::now();
        {
            const auto gate_wait_ms = std::chrono::duration_cast<
                std::chrono::milliseconds>(t_loader_begin - t_gate_begin).count();
            if (gate_wait_ms >= 5) {
                spdlog::info("cache: {} waited {} ms on disk-loader gate (permits={}, inflight={})",
                             path.filename().string(), gate_wait_ms,
                             model_loader_gate().permits(),
                             model_loader_gate().inflight());
            } else {
                spdlog::info("cache: {} acquired gate permit (permits={}, inflight={})",
                             path.filename().string(),
                             model_loader_gate().permits(),
                             model_loader_gate().inflight());
            }
            // Capture the shared_ptr<Token> by value so the loader can
            // squirrel the callback away if it wants to. Token::release is
            // idempotent (no-op after the first call), so spurious extra
            // calls and the safety-net reset below are both fine.
            GateRelease release_gate = [load_token,
                                        path = path]() mutable {
                load_token->release();
                spdlog::info("cache: {} released gate permit early "
                             "(parallel-safe CPU phase begins)",
                             path.filename().string());
            };
            try {
                value = loader(release_gate);
            } catch (...) {
                build_err = std::current_exception();
            }
            const auto loader_ms = std::chrono::duration_cast<
                std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t_loader_begin).count();
            spdlog::info("cache: {} loader returned in {} ms",
                         path.filename().string(), loader_ms);
        }
        // Safety net — token released here regardless of whether the loader
        // called release_gate(). Token's destructor is no-op if already released.
        load_token.reset();
        if (!value && !build_err) {
            build_err = std::make_exception_ptr(
                std::runtime_error("Cache: loader returned null without throwing"));
        }

        lock.lock();
        inflight_.erase(key);

        if (build_err) {
            lock.unlock();
            { std::lock_guard llk(latch->m); latch->error = build_err; latch->done = true; }
            latch->cv.notify_all();
            std::rethrow_exception(build_err);
        }

        const std::size_t size = value->bytes();
        const std::string stem = path.stem().string();

        // Pre-evict to fit the new entry, then publish it. The WHOLE critical section is wrapped
        // so a throw in the eviction loop (realistically bad_alloc in evicted.push_back) still wakes
        // parked same-key callers — otherwise they wait on the latch forever and no new winner can
        // take over (audit deadlock). on_evict fires OUT OF LOCK so it can re-enter the cache.
        std::vector<std::filesystem::path> evicted;
        try {
            while (resident_bytes_ + size > max_bytes_ && !lru_.empty()) {
                auto victim_it = pick_evict_victim_();          // baked (ephemeral) first
                if (victim_it == lru_.end()) break;
                auto vit = entries_.find(*victim_it);
                if (vit == entries_.end()) { lru_.erase(victim_it); continue; }
                spdlog::info("cache: pre-evicting {} ({:.2f} MiB)[{}] to make room for {} ({:.2f} MiB)",
                             vit->second.path.filename().string(),
                             vit->second.size_bytes / (1024.0 * 1024.0),
                             vit->second.ephemeral ? "baked" : "clean",
                             path.filename().string(),
                             size / (1024.0 * 1024.0));
                evicted.push_back(vit->second.path);
                resident_bytes_ -= vit->second.size_bytes;
                lru_.erase(victim_it);
                entries_.erase(vit);
            }

            lru_.push_front(key);
            Entry e;
            e.path       = path;
            e.value      = value;
            e.size_bytes = size;
            e.lru_it     = lru_.begin();
            e.ephemeral  = ephemeral;
            entries_[key] = std::move(e);
            resident_bytes_ += size;
        } catch (...) {
            if (!lru_.empty() && lru_.front() == key) lru_.pop_front();
            auto insert_err = std::current_exception();
            lock.unlock();
            fire_on_evict_out_of_lock(evicted);
            { std::lock_guard llk(latch->m); latch->error = insert_err; latch->done = true; }
            latch->cv.notify_all();
            std::rethrow_exception(insert_err);
        }

        spdlog::info("cache: loaded {} ({:.2f} MiB) [resident: {:.2f} GiB / {:.2f} GiB max]",
                     path.filename().string(),
                     size / (1024.0 * 1024.0),
                     resident_bytes_ / (1024.0 * 1024.0 * 1024.0),
                     max_bytes_ / (1024.0 * 1024.0 * 1024.0));

        lock.unlock();

        fire_on_evict_out_of_lock(evicted);

        // Publish to parked same-key callers AFTER on_evict has fired, so they
        // see a fully-consistent cache state if they immediately re-check it.
        { std::lock_guard llk(latch->m); latch->value = value; latch->done = true; }
        latch->cv.notify_all();
        return value;
    }

    // Lookup-only. Does NOT bump LRU. Returns nullptr on miss.
    std::shared_ptr<const T> get_if_present(const std::filesystem::path& path) const {
        const auto key = std::filesystem::weakly_canonical(path).string();
        std::lock_guard lock(mu_);
        if (auto it = entries_.find(key); it != entries_.end()) return it->second.value;
        return nullptr;
    }

    // Drop a single entry by key — symmetric with get_if_present. Fires on_evict
    // out-of-lock for the erased path; no-op if absent. External shared_ptr
    // holders keep the value alive until their last reference dies. For an
    // authoritative external owner (e.g. a VRAMRegistry unload hook that has
    // freed the underlying GPU module) that must also drop the cache's handle.
    void erase(const std::filesystem::path& path) {
        const auto key = std::filesystem::weakly_canonical(path).string();
        std::filesystem::path evicted;
        {
            std::lock_guard lock(mu_);
            auto it = entries_.find(key);
            if (it == entries_.end()) return;
            evicted = it->second.path;
            resident_bytes_ -= it->second.size_bytes;
            lru_.erase(it->second.lru_it);
            entries_.erase(it);
        }
        fire_on_evict_out_of_lock({evicted});
    }

    // Drop entries down to budget. Useful for `set_max_bytes` and any
    // external pressure-driven eviction.
    void trim_to_budget() {
        std::vector<std::filesystem::path> evicted;
        {
            std::lock_guard lock(mu_);
            while (resident_bytes_ > max_bytes_ && !lru_.empty()) {
                auto victim_it = pick_evict_victim_();       // baked (ephemeral) first
                if (victim_it == lru_.end()) break;
                auto vit = entries_.find(*victim_it);
                if (vit == entries_.end()) { lru_.erase(victim_it); continue; }
                evicted.push_back(vit->second.path);
                resident_bytes_ -= vit->second.size_bytes;
                lru_.erase(victim_it);
                entries_.erase(vit);
            }
        }
        fire_on_evict_out_of_lock(evicted);
    }

    // Reservoir snapshots for /status & sizing.
    std::size_t resident_bytes() const {
        std::lock_guard lock(mu_);
        return resident_bytes_;
    }
    std::size_t entry_count() const {
        std::lock_guard lock(mu_);
        return entries_.size();
    }
    std::vector<std::filesystem::path> resident_paths() const {
        std::lock_guard lock(mu_);
        std::vector<std::filesystem::path> out;
        out.reserve(entries_.size());
        for (const auto& [_, e] : entries_) out.push_back(e.path);
        return out;
    }
    // Filename stems (matches the `loaded_models[].label` convention).
    std::vector<std::string> resident_labels() const {
        std::lock_guard lock(mu_);
        std::vector<std::string> out;
        out.reserve(entries_.size());
        for (const auto& [_, e] : entries_) out.push_back(e.path.stem().string());
        return out;
    }

    // Snapshot a tiny per-entry projection under the lock — for status/advertise
    // builders that must NOT hold a cached value (potentially GB-large) across a
    // wire build. `fn(const T& value, const std::filesystem::path& key_path)` is
    // invoked per resident entry while mu_ is held; copy out only small fields
    // (stems/sigs) inside fn — never stash the value or the shared_ptr.
    template <class Fn>
    void snapshot_values(Fn&& fn) const {
        std::lock_guard lock(mu_);
        for (const auto& [_, e] : entries_) {
            if (e.value) fn(*e.value, e.path);
        }
    }

    // Per-entry detail snapshot for diagnostic endpoints
    // (e.g. /api/v1/host_cache). LRU position 0 = most recently used,
    // entries.size()-1 = next eviction candidate.
    struct EntryInfo {
        std::filesystem::path path;
        std::size_t           size_bytes;
        std::size_t           lru_position;   // 0 = MRU, N-1 = LRU
    };
    std::vector<EntryInfo> resident_entries() const {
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

    std::size_t max_bytes() const {
        std::lock_guard lock(mu_);
        return max_bytes_;
    }
    void set_max_bytes(std::size_t b) {
        {
            std::lock_guard lock(mu_);
            max_bytes_ = b;
        }
        trim_to_budget();
    }

private:
    struct Entry {
        std::filesystem::path                  path;
        std::shared_ptr<const T>               value;
        std::size_t                            size_bytes;
        typename std::list<std::string>::iterator lru_it;
        // EPHEMERAL entries (baked LoRA checkpoint variants — single-user/
        // single-prompt, low reuse value) are evicted BEFORE any non-ephemeral
        // (clean checkpoint), regardless of LRU age. VITAL: a baked variant must
        // never out-survive a clean checkpoint in the host cache.
        bool                                   ephemeral = false;
    };

    struct InFlight {
        std::mutex                m;
        std::condition_variable   cv;
        bool                      done = false;
        std::shared_ptr<const T>  value;
        std::exception_ptr        error;
    };

    // Next eviction victim (caller holds mu_): the OLDEST ephemeral entry if any
    // exists (baked variants always go before clean checkpoints), else the oldest
    // entry overall. lru_ is front=MRU … back=LRU, so scanning front→back the last
    // ephemeral seen is the one closest to the LRU tail. Returns lru_.end() only
    // when lru_ is empty.
    typename std::list<std::string>::iterator pick_evict_victim_() {
        if (lru_.empty()) return lru_.end();
        // Identical selection to the old front→back scan that kept the LAST
        // ephemeral seen (i.e. the ephemeral closest to the LRU tail), falling
        // back to the tail when none are ephemeral — but walk back→front and
        // return on the FIRST ephemeral hit. The first ephemeral encountered
        // from the tail IS the last one in front→back order, so the chosen
        // victim (and thus eviction order) is byte-identical; this just lets the
        // common case (ephemeral near the tail) stop early instead of always
        // scanning the whole list, cutting the pre-evict loop from O(k·n).
        for (auto it = lru_.end(); it != lru_.begin();) {
            --it;
            auto e = entries_.find(*it);
            if (e != entries_.end() && e->second.ephemeral) return it;
        }
        return std::prev(lru_.end());   // no ephemeral → oldest overall (LRU tail)
    }

    void fire_on_evict_out_of_lock(const std::vector<std::filesystem::path>& evicted) {
        OnEvict cb;
        {
            std::lock_guard lock(mu_);
            cb = on_evict_;
        }
        if (!cb) return;
        for (const auto& p : evicted) cb(p);
    }

    mutable std::mutex                                  mu_;
    std::unordered_map<std::string, Entry>              entries_;
    std::unordered_map<std::string, std::shared_ptr<InFlight>> inflight_;
    std::list<std::string>                              lru_;       // front = most recent
    std::size_t                                         resident_bytes_ = 0;
    std::size_t                                         max_bytes_;
    OnEvict                                             on_evict_;
};

}  // namespace foxburrow
