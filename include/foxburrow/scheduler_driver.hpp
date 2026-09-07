// SchedulerDriver — event-driven placement loop.
//
// Single thread. Wakes on:
//   - Job submission (a Job entered the queue Queued).
//   - Stage Ready promotion (inputs satisfied; eligible to place).
//   - GpuReady (a runner just freed; may now fit pending work).
//   - GpuOnline (recovery; reconsider pending work).
//
// For each ready item, calls Scheduler::place(). On Placement, pushes
// to the target GpuRunner. On RejectReason, item stays Queued and
// will be reconsidered on the next event.

#pragma once

#include "foxburrow/event_bus.hpp"
#include "foxburrow/gpu_runner.hpp"
#include "foxburrow/scheduler.hpp"
#include "foxburrow/ready_pool.hpp"
#include "foxburrow/accept_gate.hpp"
#include "foxburrow/tail_drain.hpp"
#include "foxburrow/progress_bond.hpp"
#include "foxburrow/owned_tasks.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace foxburrow {

class WorkQueue;

class SchedulerDriver {
public:
    // Constructs a runner per Gpu. `bus` is the shared StageBus used
    // by every runner. `reap_ttl` is how long a terminal Job's metadata
    // is retained before the loop reaps it from the WorkQueue (0 = never).
    // `stall_deadline` is the wall-clock watchdog for non-terminal jobs
    // (WorkQueue::reap_stalled); 0 disables it.
    SchedulerDriver(EventBus& events, foxburrow::StageBus& bus,
                    std::chrono::seconds reap_ttl = std::chrono::seconds(120),
                    std::chrono::seconds stall_deadline = std::chrono::seconds(300),
                    int cpu_bake_slots = 2,
                    int cpu_load_slots = 2);
    ~SchedulerDriver();

    SchedulerDriver(const SchedulerDriver&) = delete;
    SchedulerDriver& operator=(const SchedulerDriver&) = delete;

    void start();
    void stop();
    bool healthy() const { return healthy_.load(std::memory_order_acquire); }

    Scheduler& scheduler() { return scheduler_; }

    ReadyPool& ready_pool() { return ready_pool_; }   // §S.6 demand bridge for the credit-grant builder

    // Jobs that gave up their card to host limbo and are waiting for a specific
    // other card. Their card reads IDLE, so capacity accounting MUST subtract
    // them or the burrow advertises room it does not have: parking a job used to
    // net +1 advertised slot (idle card +1, pooled stage -1), and the bot filled
    // it. See max_concurrent_main_lane.
    std::size_t limbo_count() const {
        std::lock_guard<std::mutex> lk(limbo_mu_);
        return limbo_jobs_.size();
    }

    // Off-GPU CPU bake lane telemetry for the "cpu_bake" slot advertisement (http_server build_slots_json).
    std::size_t bake_in_flight() const { return bake_in_flight_.load(std::memory_order_relaxed); }
    std::size_t bake_limit()     const { return bake_lane_limit_; }
    // Off-GPU CPU clean-checkpoint disk-load lane telemetry (the "cpu_load" slot advertisement).
    std::size_t load_in_flight() const { return load_in_flight_.load(std::memory_order_relaxed); }
    std::size_t load_limit()     const { return load_lane_limit_; }

    // BACKGROUND HOST WARMS (the bot's cache map / hints), on the SAME disk as
    // the cpu_load preps but on their OWN counter. Two classes of read:
    //
    //   job_origin=false — a MAP read (forecast). Never takes the LAST permit of
    //     the cpu_load lane (limit >= 2: loads + warms + 1 < limit; limit 1:
    //     only while nothing loads and no accepted prep waits) AND never the
    //     last permit of the global loader gate (model_loader_gate: the disk
    //     cap every family's cold read shares). Both are snapshots, so the
    //     guarantee is bounded, not absolute: with N gate permits, a forecast
    //     that took permit N-1 followed by TWO accepted preps parks the second
    //     prep at the gate for the remainder of ONE read — exactly what three
    //     accepted preps would do to each other. A forecast never occupies more
    //     than one permit and never one it was not allowed to take.
    //   job_origin=true — a CLAIM/HINT read: a real job the bot is holding waits
    //     on it, so it competes for the LANE like an accepted prep (may take
    //     the last lane permit, never exceeds the limit). Without this a hint
    //     read only ever started on an idle lane, and under cold-heavy load
    //     the read the held job depended on never began.
    //   BOTH classes: never the loader gate's LAST permit. The gate is what an
    //     accepted prep parks in after passing the Prep branch, and it is
    //     shared by every family's cold read — a video DiT included. The job a
    //     hint read serves is NOT accepted here; accepted work never waits
    //     behind it. (A single-permit gate runs no warms at all, and the
    //     welcome frame then omits hint/cold_model so the bot never holds a
    //     job for that burrow.) Every GRANTED warm counts as a gate holder in
    //     that test, not just the ones already holding one: a warm takes its
    //     gate permit on its read thread inside the pool's producer, after
    //     reserve_host's eviction, so the gate's own count lags the grant by
    //     that whole window — long enough for the pump to grant the next.
    //     On the default two permits that makes at most ONE background read
    //     at a time per burrow, granted or holding.
    //
    // The Prep branch keeps reading load_in_flight_ alone, so an accepted
    // job's own sdxl_load is never DEFERRED behind a warm at the lane; the slot
    // advert counts both so the bot sees a saturated disk. try_begin_warm()
    // takes a permit (true) or declines (false); end_warm() releases it.
    // Admission and shutdown share mu_; stop waits for every granted permit.
    bool        try_begin_warm(bool job_origin);
    void        end_warm();
    std::size_t warm_in_flight() const { return warm_in_flight_.load(std::memory_order_relaxed); }

private:
    void loop();
    void run_stage_pool_tick(WorkQueue& wq);   // §S.2 ACCEPT + ReadyPool + TailDrain tick
    void run_prep_on_cpu(const std::shared_ptr<Stage>& s);  // off-GPU CPU bake (no set_busy/bump_pending)
    void wake();

    EventBus&                events_;
    foxburrow::StageBus&     bus_;
    std::chrono::seconds     reap_ttl_;
    std::chrono::seconds     stall_deadline_;
    Scheduler                scheduler_;
    std::vector<std::unique_ptr<GpuRunner>> runners_;

    ReadyPool                ready_pool_;
    // Rate-limiter timestamp for the ready-pool staleness alarm (driver-loop-only access, like accept_pins_).
    std::chrono::steady_clock::time_point last_stale_warn_{};
    // §B2 per-GPU count of jobs ACCEPTED (home pinned) but not yet firmed (first CLAIM). Folded into
    // gpu_load so a burst of VRAM-heavy jobs spreads instead of piling: the pooled-denoise signal lags
    // (a denoise isn't pooled until its head completes), but this is bumped at ACCEPT itself — no gap.
    // Driver-loop-only access (ACCEPT / CLAIM / terminal-reconcile / gpu_load all run on that thread).
    std::vector<int>         accept_pins_;
    // ONE ACTIVE GENERATION JOB PER GPU. A GPU runs stages from exactly one job's
    // pipeline at a time; a card holds its active job's id until that job goes
    // terminal, and no other job's GPU stage may claim it meanwhile. This is what
    // makes overcommit "wait, don't touch the card": extra accepted jobs stay
    // pooled (and may warm RAM via a CPU prep) instead of interleaving their loads/
    // denoise onto a busy card — which on a tight card OOMs both. Empty = free.
    // Driver-loop-only access (same thread as accept_pins_).
    std::vector<JobId>       active_job_;
    // --- video model stickiness (throughput) --- keep a video card batching ONE
    // model (H3/LTX) so it does not reload the ~12 GiB DiT (~3 s) on every
    // H3<->LTX swap. Per physical card (keyed by cuda_index): the video family it
    // is batching (ModelFamily as int, -1 = none), the steady-ms the batch began,
    // and how many of its DiT dispatches have fired. Driver-loop-only access, like
    // active_job_. See runtime_tuning().video_model_sticky_{jobs,ms}.
    struct VideoBatch { int family = -1; std::int64_t start_ms = 0; int count = 0; };
    std::unordered_map<int, VideoBatch> video_batch_;
    // Card video-state machine driver (IMAGE->DRAINING->VIDEO->IMAGE, owner
    // design). Runs at the top of every stage-pool tick, driver-thread only.
    // Replaces the demand/hysteresis apparatus: the state is a latch by
    // construction, so no per-tick demand boolean can flicker (run269 class).
    void reconcile_video_states(WorkQueue& wq);
    // Which video family a card is DRAINING for — the wedge backstop torches
    // with that family's defining stage so scarcity math protects video peers
    // (C2). Driver-thread-only, like active_job_.
    std::unordered_map<int, ModelFamily> drain_for_;
    // Last stall-window epoch the drain backstop torched each card in (SM-2:
    // the ledger sweep erases the synthetic card-drain stamp every tick, so
    // the one-torch-per-window bound must live here). Driver-thread-only.
    std::unordered_map<int, int> last_drain_torch_epoch_;
    // Host-limbo bookkeeping (see limbo_count()). Guarded by its own mutex
    // because capacity is read from the status/WS threads, not the driver loop.
    mutable std::mutex       limbo_mu_;
    std::set<JobId>          limbo_jobs_;

    // --- one-active-job-per-GPU serialization helpers (enforce the invariant
    // documented on active_job_ above at EVERY GPU push site, not just the pooled
    // Head/Denoise claim). A job takes its card on its FIRST GPU-touching stage
    // and holds it until terminal; any other (non-aux) job's GPU stage defers.
    // This is what stops overcommit/claim-ahead jobs from interleaving their
    // loads onto a busy card and evicting the holder's checkpoint (the reload-
    // thrash). Driver-loop-only access, like active_job_ itself. ---
    //
    // The card is available to `job` iff nobody holds it or `job` already does.
    bool card_free_for(int g, const JobId& job) const {
        return g < 0 || g >= static_cast<int>(active_job_.size())
            || active_job_[g].empty() || active_job_[g] == job;
    }
    // Give `job` the EXCLUSIVE hold of card g: first release any OTHER card this
    // job still holds (its mobile stages moved on to g), then mark g. A job owns
    // exactly ONE card at a time — the one it is currently running a stage on — so
    // a card it has moved off of is freed immediately instead of sitting held-but-
    // idle. Without this a job accumulated a hold on every GPU its stages ever
    // touched (pooled claim on one, atomic take on home, tail on a third) and
    // released them only at terminal, so the fleet wedged: every card held by some
    // job that was only actively using one. Callers must have passed card_free_for
    // (g is unheld or already this job's). Driver-loop-only, like active_job_.
    void take_card(int g, const JobId& job) {
        if (g < 0 || g >= static_cast<int>(active_job_.size())) return;
        for (std::size_t o = 0; o < active_job_.size(); ++o)
            if (static_cast<int>(o) != g && active_job_[o] == job)
                active_job_[o].clear();
        active_job_[g] = job;
        recommit_on_take_(g, job);
    }
    // THE CHARGE MOVES WITH THE JOB (gate #3 CL-1 + the 2026-09-01 bounce
    // storm + gate #5 CL-A1). Exactly ONE card holds a live job's
    // accept-book commitment: commit on the taken card FIRST (a moving job
    // is never zero-charged — concurrent readers err conservative), then
    // release the entry on every other card UNCONDITIONALLY (the
    // dst-already-committed early return regenerated the double-charge via
    // the post-terminal same-id resubmit path). Accumulating instead
    // inflated every card's distinct-model byte-gate sum until the accept
    // path bounced 4-5%% of peak jobs "refused everywhere".
    // Driver-thread-only, like take_card itself.
    void recommit_on_take_(int lane, const JobId& job);
    // NOTE: there is deliberately no op-name overlap exemption. Every GPU-touching
    // stage serializes under the one-active-job hold (one task per GPU). The only
    // legitimate overlap — the pinned tagger — runs on a separate direct dispatch
    // path with reserved workspace and never reaches the scheduler stage gate.

    // Cards to hand place() as unavailable for `job`. Base rule: every LANE
    // another job holds (the per-lane one-active-job hold). PLUS whole-PHYSICAL-
    // card exclusion for video: a video job's ~23 GiB peak cannot share a card
    // with image or a second video, and the per-lane rule alone leaves the
    // sibling lanes of the same physical card open for an opposite-class stage
    // to RACE onto in the window before a commit is visible (run250: anima_dit
    // interleaved chunk-for-chunk with the H3 DiT, wedging it in an OOM-retry
    // loop). So also block ALL lanes of any physical card a VIDEO job holds, and
    // — when `job` itself is video — of any card another job holds, EXCEPT a card
    // `job` already owns (blocking that would deadlock its own next stage).
    // place() skips blocked cards before feasibility/forcing, so this binds the
    // urgency forced-ladder too. Driver-loop-only, like active_job_.
    std::set<int> video_aware_blocked(const JobId& job) const;

    BondLedger               bond_ledger_;
    TailDrainGrouper         tail_grouper_;
    std::unique_ptr<FeasibilityPredicate> feasibility_;
    std::unique_ptr<DagAcceptGate>        accept_gate_;

    mutable std::mutex       mu_;
    std::condition_variable  cv_;
    std::atomic<bool>        wake_pending_{false};
    std::atomic<bool>        tail_pending_{false};   // §S.2.4 a tail bucket is coalescing → loop() short-ticks (20ms) not the 5s reap
    // Bounded off-GPU CPU LoRA-bake lane. bake_in_flight_ = bakes currently running on owned bake
    // threads (the lane occupancy); bake_lane_limit_ = cpu_bake_slots (clamped >= 1). A bake-prep stage
    // dispatches only when in_flight < limit; otherwise it stays Ready and prep_pending_ arms a short-tick
    // so it's re-picked the instant a permit frees. in_flight is the source of truth the "cpu_bake" lane
    // advertises (free = limit − in_flight); decremented on the bake thread, checked on the driver thread.
    std::atomic<std::size_t> bake_in_flight_{0};
    std::atomic<bool>        prep_pending_{false};
    std::size_t              bake_lane_limit_{2};
    // Symmetric bounded off-GPU CPU clean-checkpoint disk-load lane (op_tag "*_load"): same dispatch
    // discipline as the bake lane; advertises the "cpu_load" slot (free = limit − in_flight).
    std::atomic<std::size_t> load_in_flight_{0};
    std::size_t              load_lane_limit_{2};
    std::atomic<std::size_t> warm_in_flight_{0};   // see try_begin_warm
    std::atomic<bool>        stop_{false};
    std::atomic<bool>        healthy_{false};
    std::thread              thread_;
    OwnedTasks               prep_tasks_;   // joined before runners and dependencies are destroyed

    // Event subscriptions held so we can unsubscribe at shutdown.
    SubscriberId sub_job_submitted_ = 0;
    SubscriberId sub_stage_ready_   = 0;
    SubscriberId sub_gpu_ready_     = 0;
    SubscriberId sub_gpu_online_    = 0;
};

// §S.6.2 process-lifetime accessor so the credit-grant builder (StatusBroadcaster) can read
// the ReadyPool resident-demand without threading the driver through http_server.
void set_scheduler_driver_instance(SchedulerDriver* d);
SchedulerDriver* scheduler_driver_instance();

}  // namespace foxburrow
