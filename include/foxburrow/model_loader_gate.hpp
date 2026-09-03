#pragma once

// Global disk-loader concurrency gate.
//
// ZFS-on-SAS-SSDs hardware (and most spinning-rust or SSD pools) wants a
// small, bounded number of concurrent large sequential reads. Past 3-4
// streams the ARC churn and queue-depth interactions degrade per-load
// latency sharply and starve other workloads on the same pool (mariadb,
// logs, scheduler IO).
//
// This gate caps how many model-file loaders can hold the disk in parallel
// across the WHOLE daemon. Permit count is configured at startup from
// `[caches] max_parallel_loads`; default 2 (the fleet's storage tops out
// ~440 MiB/s — 2 concurrent cold reads keep each moving without thrash).
//
// Acquire sites, and they must stay exhaustive:
//   - ModelPool::get_or_produce_gated  — the SDXL checkpoint pool
//   - Dispatcher's VLM shard load
//   - ComponentModel::materialise      — EVERY other family (Z-Image, Flux2,
//     Anima, Wan, LTX, the VAEs)
//   - DeviceModuleCache::get           — taggers
//
// The last two were added after an audit found the header advertising coverage
// the code no longer had: the gate originally wrapped `FileCache::get`, which
// served all the non-SDXL families, and when FileCache was deleted the permit
// went with it. `Cache<T>::get_or_load`, also named here once, no longer exists
// either. Both are gone from this comment because a stale acquire-site list is
// exactly how the coverage was lost unnoticed.
//
// Model::on()'s per-(model, card) latch is NOT a substitute: it serialises the
// same model on the same card, so N cards cold-loading one DiT issued N
// unbounded concurrent reads.
//
// IMPORTANT: this is SEPARATE from each cache's per-key single-flight
// latch. Same-key dedup ensures one disk read per checkpoint; this gate
// ensures the SYSTEM doesn't issue too many cold reads from DIFFERENT keys
// at once. Both invariants compose: at most `permits` distinct cold loads
// run concurrently, each one feeds an unbounded number of parked same-key
// waiters once it publishes.
//
// Use `LoaderToken` (RAII): `auto t = model_loader_gate().acquire();`
// at the top of a loader callback; release on scope exit.

#include <condition_variable>
#include <mutex>

namespace foxburrow {

class ModelLoaderGate {
public:
    // RAII permit handle. Acquire one before reading a model file from
    // disk; release on destruction. Move-only.
    class Token {
    public:
        Token() noexcept : gate_(nullptr) {}
        // `counted` false = a nested acquire on a thread that already holds a
        // permit; it decrements the per-thread depth but not the global count.
        explicit Token(ModelLoaderGate* g, bool counted = true) noexcept
            : gate_(g), counted_(counted) {}
        Token(const Token&) = delete;
        Token& operator=(const Token&) = delete;
        Token(Token&& other) noexcept : gate_(other.gate_), counted_(other.counted_) {
            other.gate_ = nullptr;
        }
        Token& operator=(Token&& other) noexcept {
            if (this != &other) {
                release();
                gate_ = other.gate_; counted_ = other.counted_;
                other.gate_ = nullptr;
            }
            return *this;
        }
        ~Token() { release(); }

        void release() noexcept {
            if (!gate_) return;
            if (held_by_this_thread() > 0) --held_by_this_thread();
            if (counted_) gate_->release_one();
            gate_ = nullptr;
        }

    private:
        ModelLoaderGate* gate_;
        bool             counted_ = true;
    };

    // Per-thread permit depth. A thread-local rather than a set of thread ids so
    // release is O(1) and cannot be confused by a recycled id.
    static int& held_by_this_thread() noexcept {
        thread_local int depth = 0;
        return depth;
    }

    // Block until a permit is available, then return an RAII token. While
    // the token is alive it counts against the cap.
    //
    // RE-ENTRANT PER THREAD. A thread that already holds a permit gets an inert
    // token instead of blocking for a second one. This is a hard requirement,
    // not an optimisation: with the default 2 permits, two threads each holding
    // one and each waiting for a second deadlock the whole daemon, and nesting
    // is reachable the moment any gated producer calls another gated load. The
    // SDXL bake path already had to hand its loader a GateRelease to drop its
    // permit before re-entering the store; making the gate itself re-entrant
    // means a future nested path cannot recreate that hazard by omission.
    //
    // The cap still means what it says: the OUTER acquire is what counts, and a
    // nested read is part of that same logical load.
    [[nodiscard]] Token acquire() {
        if (held_by_this_thread() > 0) {
            ++held_by_this_thread();
            return Token(this, /*counted=*/false);
        }
        std::unique_lock lk(mu_);
        cv_.wait(lk, [&]{ return inflight_ < permits_; });
        ++inflight_;
        ++held_by_this_thread();
        return Token(this, /*counted=*/true);
    }

    // Configure permit count. Safe to call at startup before any loaders
    // run; calling while loads are in flight is allowed but may briefly
    // over- or under-shoot the new cap until in-flight loads finish.
    // `n` is clamped to [1, 64].
    void set_permits(int n) {
        if (n < 1) n = 1;
        if (n > 64) n = 64;
        std::lock_guard lg(mu_);
        permits_ = n;
        cv_.notify_all();   // waiters re-check the predicate: a grow admits them, a shrink is a harmless spurious wakeup
    }

    int permits() const {
        std::lock_guard lg(mu_);
        return permits_;
    }

    int inflight() const {
        std::lock_guard lg(mu_);
        return inflight_;
    }

private:
    friend class Token;
    void release_one() noexcept {
        {
            std::lock_guard lg(mu_);
            if (inflight_ > 0) --inflight_;
        }
        cv_.notify_one();
    }

    mutable std::mutex      mu_;
    std::condition_variable cv_;
    int                     permits_  = 3;   // default for 7-vdev ZFS
    int                     inflight_ = 0;
};

inline ModelLoaderGate& model_loader_gate() {
    static ModelLoaderGate inst;
    return inst;
}

}  // namespace foxburrow
