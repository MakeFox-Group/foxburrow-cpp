#pragma once

// ready_pool.hpp — the shared per-burrow READY POOL (§7.2.1, glossary line 100).
// The expensive DENOISE stages feed a burrow-local pool that the scheduler places
// argmin-cost across this burrow's GPUs (and batches same-signature formations,
// §7.10.7); the cheap Head / TailDrain stages stay LOCAL to the executor that
// produced them (no cross-GPU hand-off, no claim CAS). This module is the policy
// over WorkQueue::ready_stages(): which ready stages are poolable, and the key by
// which the scheduler coalesces a poolable formation.

#include "foxburrow/stage_role.hpp"
#include "foxburrow/stage.hpp"   // Stage, StageId, JobId

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

#include <string>
#include <string_view>

namespace foxburrow {

// FUSION-ELIGIBILITY gate (despite the legacy "feeds_ready_pool" name): does this stage COALESCE
// with same-signature siblings into a micro-batch? Only Denoise fuses; Head/TailDrain/Atomic get a
// per-stage key (no coalescing) — see ready_pool_key below, the sole caller. This is NOT pool
// MEMBERSHIP: under all-stage mobility Head + Denoise BOTH enter the ReadyPool (the driver routes via
// the classify_stage switch); they differ only in whether their ready_pool_key coalesces.
[[nodiscard]] inline bool feeds_ready_pool(std::string_view stage_op) {
    return classify_stage(stage_op) == StageRole::Denoise;
}

// Coalescing key for a pooled stage so same-signature denoise formations batch
// (§7.10.7 reads the SAME class the feasibility lattice validated). Non-poolable
// stages get a per-stage key so they never coalesce.
[[nodiscard]] inline std::string ready_pool_key(std::string_view model,
                                                std::string_view stage_op,
                                                int width, int height, int steps) {
    if (!feeds_ready_pool(stage_op))
        return "local:" + std::string(stage_op);
    return std::string(model) + "|" + std::to_string(width) + "x" +
           std::to_string(height) + "|s" + std::to_string(steps);
}


// ===========================================================================
// §S.2.3/§S.2.5 ReadyPool — the SHARED per-burrow pool of denoise-ready stages.
// A denoise stage enters (admit) once its inputs are satisfied AND its job is
// ACCEPTED-and-pinned; any eligible GPU pulls via claimable_for_gpu + try_claim.
// try_claim is the epoch-guarded CAS that realizes the bot's CLAIM as exactly-once
// against burrow-local truth. The pool NEVER learns batch width B (§S.2.5).
// ===========================================================================
enum class ClaimStatus { Pooled, ClaimInFlight, Claimed, Withdrawn };

using ComponentGroupKey = std::string;   // == component_group(model_ref().label)

struct PooledStage {
    std::shared_ptr<Stage> stage;
    JobId             job_id;
    ComponentGroupKey cg;
    int               pinned_gpu     = -1;   // home GPU (latent-locality); -1 = any
    std::uint64_t     enqueued_epoch = 0;
    std::chrono::steady_clock::time_point enqueued_at{};  // admit wall-clock, for the staleness reaper
    ClaimStatus       status         = ClaimStatus::Pooled;
    int               claimed_gpu    = -1;   // set on Claimed — for idempotent replay
    std::uint64_t     claim_epoch    = 0;    // the attempt_epoch that won the CAS
};

// Defense-in-depth telemetry: how long stages have been stuck Pooled (transient-rejecting on every
// place()). A healthy pool drains within a tick or two; a growing stale set is the early signature of
// the eviction/starvation condition (e.g. a leaked VRAM pin making the needed model un-evictable) that
// otherwise silently strands the fleet until the 300s stall watchdog. The driver surfaces this as a
// rate-limited warning so the wedge is visible in seconds, not minutes.
struct StalePoolReport {
    std::size_t       stale     = 0;   // Pooled stages older than the threshold
    std::size_t       pooled    = 0;   // total Pooled stages right now
    std::int64_t      oldest_ms = 0;   // age of the oldest stale stage
    ComponentGroupKey oldest_cg;       // its component group (the model that can't get a card)
    JobId             oldest_job;
};

class ReadyPool {
public:
    void admit(std::shared_ptr<Stage> denoise_stage, JobId job_id,
               ComponentGroupKey cg, int pinned_gpu) {
        std::lock_guard<std::mutex> lk(mu_);
        const StageId sid = denoise_stage->id();
        if (by_stage_.count(sid)) return;   // idempotent admit
        PooledStage ps;
        ps.stage          = std::move(denoise_stage);
        ps.job_id         = std::move(job_id);
        ps.cg             = cg;
        ps.pinned_gpu     = pinned_gpu;
        ps.enqueued_epoch = ++epoch_seq_;
        ps.enqueued_at    = std::chrono::steady_clock::now();
        by_group_[cg].push_back(sid);
        by_stage_.emplace(sid, std::move(ps));
    }

    // §S.2.3 epoch-guarded CLAIM-CAS. The FIRST (gpu,epoch) to claim a Pooled stage wins
    // (Pooled->Claimed). A replay by the SAME winner (same gpu+epoch) is idempotent -> true;
    // any other attempt on a Claimed stage -> already_claimed (false). Withdrawn/absent -> false.
    bool try_claim(const StageId& sid, std::uint64_t attempt_epoch, int gpu_index) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = by_stage_.find(sid);
        if (it == by_stage_.end()) return false;
        auto& ps = it->second;
        if (ps.status == ClaimStatus::Withdrawn) return false;
        if (ps.status == ClaimStatus::Claimed)
            return ps.claimed_gpu == gpu_index && ps.claim_epoch == attempt_epoch;
        ps.status      = ClaimStatus::Claimed;
        ps.claimed_gpu = gpu_index;
        ps.claim_epoch = attempt_epoch;
        return true;
    }

    // Pooled stages this GPU may pull: honor the home-GPU pin (latent-locality, §S.2.1).
    // Caller feasibility-filters + value()-ranks; the pool only lists candidates.
    // OLDEST-FIRST (enqueued_epoch asc): FAIRNESS. Without a deterministic age order the caller
    // drains in arbitrary hash order, so under GPU contention a large/old stage can be starved
    // indefinitely while newer smaller stages keep grabbing the freed card first (observed: a
    // 1280x1536 hires job unplaceable for 300s+ while dozens of others completed). Oldest-first
    // guarantees the longest-waiting stage gets first pick of any freed feasible GPU.
    std::vector<PooledStage> claimable_for_gpu(int gpu_index) const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<PooledStage> out;
        for (const auto& kv : by_stage_) {
            const auto& ps = kv.second;
            if (ps.status != ClaimStatus::Pooled) continue;
            if (ps.pinned_gpu >= 0 && ps.pinned_gpu != gpu_index) continue;
            out.push_back(ps);
        }
        std::sort(out.begin(), out.end(), [](const PooledStage& a, const PooledStage& b) {
            return a.enqueued_epoch < b.enqueued_epoch;
        });
        return out;
    }

    // §S.1.6 all-stage mobility: EVERY Pooled stage (head/denoise/tail), GPU-agnostic. The driver
    // residency-ranks each via the scheduler value()/place() over ALL the burrow's GPUs, so a stage
    // is claimed onto whichever GPU has its model warm (or is argmin eviction cost) — not home-pinned.
    std::vector<PooledStage> all_claimable() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<PooledStage> out;
        for (const auto& kv : by_stage_)
            if (kv.second.status == ClaimStatus::Pooled) out.push_back(kv.second);
        // OLDEST-FIRST (enqueued_epoch asc): the driver's claim-drain iterates this vector and places
        // each stage onto its argmax GPU; processing the longest-waiting stage FIRST gives it first
        // pick of any freed feasible card, so no placeable stage is ever starved behind newer ones
        // (a structurally-unplaceable stage still falls to on_stage_failed — run-or-fail, never hang).
        std::sort(out.begin(), out.end(), [](const PooledStage& a, const PooledStage& b) {
            return a.enqueued_epoch < b.enqueued_epoch;
        });
        return out;
    }

    // Re-float stages that were CLAIMED but have been returned to Ready by
    // WorkQueue::requeue_stage (unrecoverable OOM on one card). try_claim moved them
    // Pooled->Claimed, and all_claimable() only lists Pooled, so without this they'd
    // sit in the pool unreachable forever while their job waits on the stall watchdog.
    //
    // The pool holds the Stage shared_ptr, so it can detect this itself — no event
    // plumbing from the runner. Fresh epoch (the old claim epoch must not win a replay
    // CAS) and pinned_gpu CLEARED so ANY feasible GPU can take it; in particular the
    // card that just OOMed is now non-Online and the scheduler skips it. Idempotent:
    // a stage already Pooled, or Claimed-and-legitimately-Running, is untouched.
    std::size_t refloat_requeued() {
        std::lock_guard<std::mutex> lk(mu_);
        std::size_t n = 0;
        for (auto& kv : by_stage_) {
            auto& ps = kv.second;
            if (ps.status != ClaimStatus::Claimed) continue;
            if (!ps.stage || ps.stage->state() != StageState::Ready) continue;
            ps.status         = ClaimStatus::Pooled;
            ps.claimed_gpu    = -1;
            ps.claim_epoch    = 0;
            ps.pinned_gpu     = -1;
            ps.enqueued_epoch = ++epoch_seq_;
            ps.enqueued_at    = std::chrono::steady_clock::now();
            ++n;
        }
        return n;
    }

    void withdraw(const StageId& sid) {   // cancel / re-float / fail
        std::lock_guard<std::mutex> lk(mu_);
        auto it = by_stage_.find(sid);
        if (it == by_stage_.end()) return;
        auto gi = by_group_.find(it->second.cg);
        if (gi != by_group_.end()) {
            auto& v = gi->second;
            v.erase(std::remove(v.begin(), v.end(), sid), v.end());
            if (v.empty()) by_group_.erase(gi);
        }
        by_stage_.erase(it);
    }

    // §S.2 withdraw-on-terminal support: the distinct jobs with live pooled entries, and a
    // bulk withdraw of one job's entries (called when a job goes terminal so the pool can't leak).
    std::vector<JobId> pooled_jobs() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<JobId> out; out.reserve(by_stage_.size());
        for (const auto& kv : by_stage_) {
            const JobId& j = kv.second.job_id;
            if (std::find(out.begin(), out.end(), j) == out.end()) out.push_back(j);
        }
        return out;
    }
    std::vector<StageId> withdraw_job(const JobId& job_id) {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<StageId> withdrawn;
        for (auto it = by_stage_.begin(); it != by_stage_.end(); ) {
            if (it->second.job_id == job_id) {
                withdrawn.push_back(it->first);
                auto gi = by_group_.find(it->second.cg);
                if (gi != by_group_.end()) {
                    auto& v = gi->second;
                    v.erase(std::remove(v.begin(), v.end(), it->first), v.end());
                    if (v.empty()) by_group_.erase(gi);
                }
                it = by_stage_.erase(it);
            } else ++it;
        }
        return withdrawn;
    }

    std::optional<PooledStage> get(const StageId& sid) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = by_stage_.find(sid);
        if (it == by_stage_.end()) return std::nullopt;
        return it->second;
    }

    // §S.6.2 component groups with live pooled demand (credit-grant builder + pre-warm).
    std::vector<ComponentGroupKey> resident_demand() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<ComponentGroupKey> out;
        for (const auto& kv : by_group_)
            if (!kv.second.empty()) out.push_back(kv.first);
        return out;
    }

    std::size_t size() const { std::lock_guard<std::mutex> lk(mu_); return by_stage_.size(); }
    std::size_t size_for_group(const ComponentGroupKey& cg) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = by_group_.find(cg);
        return it == by_group_.end() ? 0u : it->second.size();
    }

    // Staleness reaper input: count Pooled stages that have been unplaceable for >= older_than, and
    // name the oldest (its component group is the model that can't get a card). Pure read — the driver
    // decides what to do with it (currently: a rate-limited warning so a stall is visible in seconds).
    StalePoolReport stale_report(std::chrono::milliseconds older_than) const {
        std::lock_guard<std::mutex> lk(mu_);
        const auto now = std::chrono::steady_clock::now();
        StalePoolReport r;
        for (const auto& kv : by_stage_) {
            const auto& ps = kv.second;
            if (ps.status != ClaimStatus::Pooled) continue;
            ++r.pooled;
            const std::int64_t age =
                std::chrono::duration_cast<std::chrono::milliseconds>(now - ps.enqueued_at).count();
            if (age >= older_than.count()) {
                ++r.stale;
                if (age > r.oldest_ms) { r.oldest_ms = age; r.oldest_cg = ps.cg; r.oldest_job = ps.job_id; }
            }
        }
        return r;
    }

private:
    mutable std::mutex mu_;
    std::unordered_map<StageId, PooledStage>            by_stage_;
    std::unordered_map<ComponentGroupKey, std::vector<StageId>> by_group_;
    std::uint64_t epoch_seq_ = 0;
};

}  // namespace foxburrow
