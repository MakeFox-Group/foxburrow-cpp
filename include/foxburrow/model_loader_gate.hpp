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
// across the WHOLE daemon — both the new `Cache<T>::get_or_load` (typed
// SDXLCheckpoint cache) and the legacy `FileCache::get` (ZImage/Flux2/
// LoRA/standalone VAE/aux). Permit count is configured at startup from
// `[caches] max_parallel_loads`; default 2 (the fleet's storage tops out
// ~440 MiB/s — 2 concurrent cold reads keep each moving without thrash).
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
        explicit Token(ModelLoaderGate* g) noexcept : gate_(g) {}
        Token(const Token&) = delete;
        Token& operator=(const Token&) = delete;
        Token(Token&& other) noexcept : gate_(other.gate_) { other.gate_ = nullptr; }
        Token& operator=(Token&& other) noexcept {
            if (this != &other) { release(); gate_ = other.gate_; other.gate_ = nullptr; }
            return *this;
        }
        ~Token() { release(); }

        void release() noexcept {
            if (gate_) { gate_->release_one(); gate_ = nullptr; }
        }

    private:
        ModelLoaderGate* gate_;
    };

    // Block until a permit is available, then return an RAII token. While
    // the token is alive it counts against the cap.
    [[nodiscard]] Token acquire() {
        std::unique_lock lk(mu_);
        cv_.wait(lk, [&]{ return inflight_ < permits_; });
        ++inflight_;
        return Token(this);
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
        cv_.notify_all();   // wake waiters if cap grew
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
