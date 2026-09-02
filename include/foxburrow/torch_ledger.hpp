#pragma once
// R2 terminal-rung bookkeeping (owner ruling 2026-08-31: "TORCH A GPU TO THE
// GROUND, reset it, and ACCEPT WORK"). A torch may not loop: two jobs must
// not torch each other's cards forever. NO TIMERS — the guard derives from
// job identity and the stage's own monotonic attempt counters, so it needs
// no tuned constant and cannot be gamed by a clock.
#include <array>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <utility>

#include "foxburrow/job.hpp"   // JobId
#include "foxburrow/stage.hpp" // StageId

namespace foxburrow {

class TorchLedger {
public:
    static TorchLedger& instance() { static TorchLedger t; return t; }
    struct Stamp {
        int oom_attempts = 0;
        int requeues     = 0;
        bool operator==(const Stamp& o) const noexcept {
            return oom_attempts == o.oom_attempts && requeues == o.requeues;
        }
    };
    // Grant iff (a) no LIVE torch owner on dev — the owner's retry is
    // protected until its stage terminates, so mutual torching is
    // structurally impossible — and (b) this (job,stage) advanced since
    // its last torch: the same stamp twice means the previous torch
    // bought nothing, and burning the card again is provably futile.
    bool request(int dev, const JobId& job, const StageId& stage, Stamp now) {
        std::lock_guard lk(mu_);
        if (dev < 0 || dev >= static_cast<int>(owner_.size())) return false;
        if (owner_[dev] && !(owner_[dev]->job == job)) return false;
        const auto key = std::make_pair(job, stage);
        if (auto it = last_.find(key); it != last_.end() && it->second == now)
            return false;
        last_[key] = now;
        owner_[dev] = Owner{job, stage};
        ++torches_;
        return true;
    }
    // A grant whose torch was DENIED downstream (torch_card's per-dev
    // cooldown) must NOT burn the futility stamp: the torch never ran, so
    // "same stamp twice" proves nothing about it — leaving the stamp made a
    // cooldown-denied drain torch un-retryable for the rest of its 300s
    // stall epoch (gate #5 re-check HIGH). Erases the stamp iff it is the
    // one this grant wrote and decrements the torch count; the caller's
    // release() clears ownership as usual.
    void cancel(int /*dev*/, const JobId& job, const StageId& stage,
                Stamp now) {
        std::lock_guard lk(mu_);
        const auto key = std::make_pair(job, stage);
        if (auto it = last_.find(key); it != last_.end() && it->second == now)
            last_.erase(it);
        if (torches_ > 0) --torches_;
    }
    // Ownership ends when the owner's WORK goes terminal — success and
    // failure alike, Stage and atomic Job variants both (wired from the
    // runner's per-work teardown; the driver's drain backstop releases its
    // synthetic card-drain grant inline).
    void release(int dev, const JobId& job) {
        std::lock_guard lk(mu_);
        if (dev >= 0 && dev < static_cast<int>(owner_.size())
            && owner_[dev] && owner_[dev]->job == job)
            owner_[dev].reset();
    }
    bool owner_live(int dev) const {
        std::lock_guard lk(mu_);
        return dev >= 0 && dev < static_cast<int>(owner_.size())
               && owner_[dev].has_value();
    }
    std::uint64_t torches() const {
        std::lock_guard lk(mu_);
        return torches_;
    }
    // Belt-and-braces reconcile (driver tick): clear owners whose job the
    // predicate reports terminal/absent, and prune their stamp history —
    // without this a beneficiary that died OUTSIDE the runner's teardown
    // (bot cancel mid-queue) would hold its card's torch grant forever, and
    // last_ would grow unboundedly.
    template <typename Pred>
    void sweep(Pred job_terminal) {
        std::lock_guard lk(mu_);
        for (auto& o : owner_)
            if (o && job_terminal(o->job)) o.reset();
        for (auto it = last_.begin(); it != last_.end(); )
            it = job_terminal(it->first.first) ? last_.erase(it)
                                               : std::next(it);
    }

private:
    TorchLedger() = default;
    struct Owner { JobId job; StageId stage; };
    mutable std::mutex mu_;
    std::array<std::optional<Owner>, 16> owner_{};
    std::map<std::pair<JobId, StageId>, Stamp> last_;
    std::uint64_t torches_ = 0;
};

}  // namespace foxburrow
