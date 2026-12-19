#include "foxburrow/model.hpp"   // ModelSubkind
#include "foxburrow/failure.hpp"
#include "foxburrow/host_block_source.hpp"
#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/residency.hpp"
#include "foxburrow/scheduler_driver.hpp"
#include "foxburrow/video_encoder.hpp"

#include "foxburrow/demand_tracker.hpp"
#include "foxburrow/events.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/job.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/text_embedder.hpp"   // text_embed_forwards / text_embed_padded_tokens
#include "foxburrow/prepared_sdxl_model.hpp"
#include "foxburrow/stage_decomposer.hpp"
#include "foxburrow/plan_access.hpp"      // fb::phantom_input: a stage planned ahead of its inputs
#include "foxburrow/plan_cache.hpp"       // plan_each's fan-out: the plan workers are its pool
#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/train_job.hpp"         // set_ahead_plan_replay: a training segment replayed ahead
#include "foxburrow/torch.hpp"             // R2 accept-path terminal
#include "foxburrow/torch_ledger.hpp"
#include "foxburrow/video_preemption.hpp"
#include "foxburrow/pipeline.hpp"        // §7.10.7 generate_params_can_batch (fusion predicate)
#include "foxburrow/dispatcher.hpp"      // per-GPU batch_max (INI fuse-width cap)
#include "foxburrow/host_warmer.hpp"     // pump() once per tick: map/hint reads on freed permits
#include "foxburrow/model_loader_gate.hpp"   // try_begin_warm: a forecast never takes the gate's last permit
#include "foxburrow/model_cache.hpp"
#include "foxburrow/cost_model.hpp"      // §7.8.6 kSdxlUnetSeedBpp (per-sample activation)
#include "foxburrow/work_queue.hpp"
#include "foxburrow/lora_bake.hpp"       // set_bake_thread_budget (bounded CPU bake lane)
#include "foxburrow/cpu_meter.hpp"
#include "foxburrow/progress.hpp"        // CancelledSignal
#include "foxburrow/stage_failure.hpp"
#include "foxburrow/stage_bus.hpp"       // stage load-context + publish_stage_timing (run_prep_on_cpu)
#include "foxburrow/sdxl_stage_fusion.hpp"
#include "foxburrow/broker.hpp"          // §7.10 speculation pre-warm decision
#include "foxburrow/ready_pool.hpp"      // §7.2.1 shared-pool vs local stage policy
#include "foxburrow/tagger_kind.hpp"    // the cards' tagger seats

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include "foxburrow/family_traits.hpp"
#include "foxburrow/gpu_class.hpp"       // GpuClass::of — quantisation is per-card

#include <algorithm>
#include <limits>
#include <map>
#include <set>
#include <chrono>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <string>
#include <utility>

namespace foxburrow {

SchedulerDriver::SchedulerDriver(EventBus& events, foxburrow::StageBus& bus,
                                 std::chrono::seconds reap_ttl,
                                 std::chrono::seconds stall_deadline,
                                 int cpu_bake_slots,
                                 int cpu_load_slots)
    : events_(events), bus_(bus), reap_ttl_(reap_ttl),
      stall_deadline_(stall_deadline)
{
    // Bounded off-GPU CPU bake lane width + per-bake thread budget (floor(cores/N) so N concurrent bakes,
    // each spawning up to bake_threads() internal threads, never oversubscribe the dual-socket cores).
    bake_lane_limit_ = std::max<std::size_t>(1, static_cast<std::size_t>(cpu_bake_slots));
    load_lane_limit_ = std::max<std::size_t>(1, static_cast<std::size_t>(cpu_load_slots));
    {
        const unsigned cores = std::max(1u, std::thread::hardware_concurrency());
        set_bake_thread_budget(std::max(1u, static_cast<unsigned>(cores / bake_lane_limit_)));
    }
    if (Gpus::initialised()) {
        for (std::size_t i = 0; i < Gpus::instance().lane_count(); ++i) {
            runners_.push_back(std::make_unique<GpuRunner>(
                Gpus::instance().lane(static_cast<int>(i)), bus_));
        }
        // The tagger lanes, each with a runner of its own: a thread and a
        // CUDA stream beside the card's scheduler slots, for tag jobs alone.
        for (auto* lane : Gpus::instance().tagger_lanes())
            tagger_runners_.emplace(lane->card().cuda_index(), std::make_unique<GpuRunner>(*lane, bus_));
    }
    host_block_executor_ = std::make_shared<HostBlockExecutor>(load_lane_limit_);
    // Every runner initializes before any accepted job can reach an inbox.
    // An initialization failure aborts startup instead of failing the first job.
    for (auto& runner : runners_) runner->wait_ready();
    for (auto& [cuda, runner] : tagger_runners_) {
        (void)cuda;
        runner->wait_ready();
    }

}

SchedulerDriver::~SchedulerDriver() {
    stop();
}

void SchedulerDriver::start() {
    std::lock_guard lk(mu_);
    if (thread_.joinable()) return;
    if (stop_.load(std::memory_order_acquire))
        throw std::logic_error("scheduler driver cannot restart after stop");
    // (a build's requests planned at once on the plan workers: plan::plan_each)
    plan::install_plan_fanout({[this](std::shared_ptr<plan::PlanTaskGroup> group, std::size_t helpers) {
        submit_plan_group(std::move(group), helpers);
    }, [this](const std::shared_ptr<plan::PlanTaskGroup>& group) { retire_plan_group(group); }, this});
    auto wake_now = [this](const auto&) { wake(); };
    sub_job_submitted_ = events_.subscribe<JobSubmitted>(wake_now);
    sub_stage_ready_   = events_.subscribe<StageReady>(wake_now);
    sub_gpu_ready_     = events_.subscribe<GpuReady>(wake_now);
    sub_gpu_online_    = events_.subscribe<GpuOnline>(wake_now);
    sub_gpu_offline_   = events_.subscribe<GpuOffline>(wake_now);
    // (a job's end changes the work: one off every composite's builds never read, so one given up is tried
    // again after jobs end, at most one build per end: build_detached)
    auto job_ended = [this](const auto&) {
        {
            std::lock_guard lock(plan_mu_);
            std::erase_if(composite_misses_, [](auto& entry) { return --entry.second <= 0; });
        }
        wake();
    };
    sub_job_done_      = events_.subscribe<JobDone>(job_ended);
    sub_job_failed_    = events_.subscribe<JobFailed>(job_ended);
    sub_job_cancelled_ = events_.subscribe<JobCancelled>(job_ended);
    sub_config_reloaded_ = events_.subscribe<ConfigReloaded>(wake_now);
    // LAST-RESORT NET on the thread entry, matching GpuRunner's. loop() drives
    // placement, admission and requeue across every card, and an exception
    // escaping the thread entry is an unconditional std::terminate for the whole
    // daemon — the entire fleet's in-flight work destroyed by one bad tick, with
    // nothing logged. There is no useful recovery here (without this loop nothing
    // is ever scheduled again), but there is a very useful difference between
    // dying loudly with a reason and dying silently.
    thread_ = std::thread([this] {
        { std::lock_guard startup(mu_); }  // start() completes admission before any exit path
        try {
            loop();
        } catch (const std::exception& e) {
            WorkQueue::instance().set_accepting(false);
            healthy_.store(false, std::memory_order_release);
            spdlog::critical("scheduler driver: loop died with an unhandled "
                             "exception — NO further work will be scheduled: {}", e.what());
        } catch (...) {
            WorkQueue::instance().set_accepting(false);
            healthy_.store(false, std::memory_order_release);
            spdlog::critical("scheduler driver: loop died with a non-std exception "
                             "— NO further work will be scheduled");
        }
        WorkQueue::instance().set_accepting(false);
        healthy_.store(false, std::memory_order_release);
        if (!stop_.load(std::memory_order_acquire)) {
            // A dead scheduler cannot advance accepted work. Terminate the
            // exact owners now; running stages keep their physical claims
            // until their own completion barriers retire them.
            try {
                for (const auto& job : WorkQueue::instance().list_jobs()) {
                    try { WorkQueue::instance().on_job_failed(*job, {ErrorReason::SchedulerDown,
                        "scheduler unavailable: execution dispatcher stopped"}); } catch (...) {}
                }
            } catch (...) {}
        }
    });
    // The loop begins by taking mu_. It cannot exit and close admission until
    // this startup transaction has made the newly constructed thread visible.
    healthy_.store(true, std::memory_order_release);
    WorkQueue::instance().set_accepting(true);
    spdlog::info("scheduler driver: started ({} runners)", runners_.size());
}

void SchedulerDriver::stop() {
    {
        // Serialize shutdown with granting background warm permits. A warm
        // cannot pass the stop check and increment after the drain sees zero.
        std::lock_guard lk(mu_);
        WorkQueue::instance().set_accepting(false);
        healthy_.store(false, std::memory_order_release);
        stop_.store(true, std::memory_order_release);
        wake_pending_.store(true, std::memory_order_release);
        cv_.notify_all();
    }
    if (thread_.joinable()) thread_.join();
    // The tick was the only thread that queues plan replays or starts their
    // workers. A replay already running finishes; the queued ones are dropped.
    // (Joined like the runners below: a replay cannot be interrupted, and the
    // cards it plans on outlive this join only if it is waited for.)
    {
        // (no build hands the workers a group from here on; one handed over already is finished by its
        // asker, which runs every task no worker took: PlanTaskGroup)
        plan::remove_plan_fanout(this);
        std::array<std::deque<PlanTask>, kPlanTaskClasses> dropped;
        {
            std::lock_guard lock(plan_mu_);
            plan_stop_ = true;
            dropped.swap(plan_queues_);
        }
        plan_cv_.notify_all();
        plan_workers_.join();
    }
    // stop() is also used without an HTTP server, including startup unwind.
    // Accepted stages must not survive a scheduler that can no longer place
    // their successors. In-flight runners still own all asynchronous storage.
    for (const auto& job : WorkQueue::instance().list_jobs())
        WorkQueue::instance().cancel(*job);
    if (sub_job_submitted_) events_.unsubscribe(sub_job_submitted_);
    if (sub_stage_ready_)   events_.unsubscribe(sub_stage_ready_);
    if (sub_gpu_ready_)     events_.unsubscribe(sub_gpu_ready_);
    if (sub_gpu_online_)    events_.unsubscribe(sub_gpu_online_);
    if (sub_gpu_offline_)   events_.unsubscribe(sub_gpu_offline_);
    if (sub_job_done_)      events_.unsubscribe(sub_job_done_);
    if (sub_job_failed_)    events_.unsubscribe(sub_job_failed_);
    if (sub_job_cancelled_) events_.unsubscribe(sub_job_cancelled_);
    if (sub_config_reloaded_) events_.unsubscribe(sub_config_reloaded_);
    // Drain any dispatch already queued with our [this] wake callback so it
    // cannot run after `this` is destroyed (queued lambdas snapshot the
    // callback before unsubscribe and run regardless of later detach).
    events_.flush();
    sub_job_submitted_ = sub_stage_ready_ = sub_gpu_ready_ = sub_gpu_online_ = 0;
    sub_job_failed_ = sub_job_cancelled_ = 0;
    sub_gpu_offline_ = sub_job_done_ = sub_config_reloaded_ = 0;
    // Every prep owns a joinable thread. Never destroy its captured driver,
    // stage bus, or runners merely because a disk read exceeded a deadline.
    prep_tasks_.join();
    {
        std::unique_lock lk(mu_);
        cv_.wait(lk, [this] {
            return warm_in_flight_.load(std::memory_order_acquire) == 0;
        });
    }
    if (host_block_executor_) host_block_executor_->stop();
    runners_.clear();   // joins each runner thread
    tagger_runners_.clear();
}

bool SchedulerDriver::try_begin_warm(bool job_origin) {
    std::lock_guard lk(mu_);
    // The global loader gate is the disk cap EVERY family's cold read shares
    // (ComponentModel materialise, taggers, the SDXL pool). The lane
    // counters alone cannot see those, so both are consulted — see the header.
    auto& gate = model_loader_gate();
    for (;;) {
        // Shutdown closes admission under the same mutex as this grant.
        if (stop_.load(std::memory_order_acquire)) return false;
        std::size_t warms = warm_in_flight_.load(std::memory_order_acquire);
        const std::size_t loads = load_in_flight_.load(std::memory_order_acquire);
        const int gate_permits  = std::max(1, gate.permits());
        const int gate_inflight = gate.inflight();
        // NEVER THE GATE'S LAST PERMIT — for EITHER class. The loader gate is
        // the disk cap every family's cold read shares, and an accepted prep
        // (an old bot's cold claim, a forced job, a VIDEO family's DiT read)
        // passes the Prep branch on the lane counter alone and then parks in
        // model_loader_gate().acquire(). With the default two permits, two
        // hint reads that took both parked every accepted prep behind a full
        // multi-GiB read for jobs this burrow had NOT accepted — accepted work
        // waiting, and for a video family a video-first inversion. One permit
        // stays free for accepted work at all times; a hint read that cannot
        // start is bounded by the bot's force backstop (cold dispatch, whose
        // prep reads at accepted class). A single-permit gate therefore never
        // runs a warm of either class, and such a burrow does not advertise
        // hint/cold_model (http_server welcome.features), so the bot never
        // holds a job for it.
        //
        // GRANTED WARMS COUNT AS GATE HOLDERS. gate.inflight() counts HOLDERS
        // only, and a warm takes its permit on its own read thread INSIDE the
        // pool's winning preparation — after the thread spawn, component
        // selection and host eviction. Large storage releases occur outside
        // the pool mutex. For that whole window the gate cannot see
        // the warm, and pump_once_ tries its next candidate microseconds after
        // granting the first: two job-origin (or map + job) reads both passed
        // `inflight + 1 < permits` against the same stale zero, both took a
        // permit of the two-permit gate, and every accepted prep — the SDXL
        // clean load and every video family's DiT read — parked behind two
        // reads for jobs this burrow had not accepted. `warms` is the snapshot
        // the CAS below grants against, so counting it keeps the check and the
        // increment consistent. Exact for two permits (a warm already holding
        // the gate blocked the next one anyway); with three or more it also
        // counts a warm that already holds the gate, so a burrow runs one
        // background read in the steady state and a second only inside the
        // first's pre-gate window — conservative, never past the invariant.
        // What this does NOT close is the header's "bounded, not absolute"
        // residual: an ACCEPTED read in its own pre-gate window (a load prep
        // between the Prep branch and its acquire, a video DiT read on a runner
        // thread) is just as invisible here, and a warm granted in that window
        // can hold a permit a third accepted reader then waits one file for.
        // That is a race between two independent threads, not a grant the pump
        // makes against itself, and the gate's own count catches it the moment
        // the accepted read acquires.
        const bool gate_ok = gate_inflight + static_cast<int>(warms) + 1 < gate_permits;
        bool ok;
        if (job_origin) {
            // A held job's read: an accepted-prep-class LANE permit (may take
            // the lane's last one, never past the limit) plus gate_ok.
            ok = loads + warms < load_lane_limit_ && gate_ok;
        } else if (load_lane_limit_ >= 2) {
            ok = loads + warms + 1 < load_lane_limit_          // never the lane's last permit
              && gate_ok;
        } else {
            ok = loads == 0 && warms == 0 && !WorkQueue::instance().has_ready_preparation()
              && gate_ok;
        }
        if (!ok) return false;
        if (warm_in_flight_.compare_exchange_weak(warms, warms + 1,
                std::memory_order_acq_rel, std::memory_order_acquire))
            return true;
    }
}

void SchedulerDriver::end_warm() {
    // Keep the final counter decrement and notification under the drain's
    // mutex. stop cannot pass the zero predicate until our last member access.
    std::lock_guard lk(mu_);
    warm_in_flight_.fetch_sub(1, std::memory_order_acq_rel);
    wake_pending_.store(true, std::memory_order_release);
    cv_.notify_all();
}

void SchedulerDriver::wake() {
    // Set the predicate flag UNDER mu_ — the same mutex loop() holds while evaluating
    // its wait predicate. Storing it lock-free (as before) let a notify land in the
    // window between the waiter's predicate check and its sleep, so the wake was lost
    // and scheduling stalled until the 5 s reap tick.
    {
        std::lock_guard<std::mutex> lk(mu_);
        wake_pending_.store(true, std::memory_order_release);
    }
    cv_.notify_one();
}

void SchedulerDriver::loop() {
    while (!stop_.load(std::memory_order_acquire)) {
        auto wake_at = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        // An optimization wait has its own finite deadline. Peer completion
        // normally wakes us first; a slow peer must not stretch that deadline
        // to the maintenance heartbeat or start a polling loop.
        for (const auto& stage : WorkQueue::instance().ready_stages())
            if (const auto deadline = stage->resource_completion_deadline())
                wake_at = std::min(wake_at, *deadline);
        // A tagging card waiting for its tagger's seat is asked again when
        // its pause is over (Gpu::claim_tagger_seat), and it starts nothing
        // else until then: no event says that a pause has ended, so the pass
        // wakes for it. (Only a time still to come: one already past was this
        // last pass's to act on, and waking for it again would spin.)
        if (Gpus::initialised())
            for (auto* lane : Gpus::instance().tagger_lanes())
                if (const auto asked = lane->card().tagger_seat_asked_at();
                    asked && *asked > std::chrono::steady_clock::now())
                    wake_at = std::min(wake_at, *asked);
        // A build made ahead of its job's preparation is asked again at a set time (PlanBuild::ahead_again_at),
        // which no event marks. (Only a time still to come, as above.)
        if (const auto due = ahead_again_wake_.load(std::memory_order_acquire); due > 0) {
            const std::chrono::steady_clock::time_point at{std::chrono::steady_clock::duration{due}};
            if (at > std::chrono::steady_clock::now()) wake_at = std::min(wake_at, at);
        }
        {
            std::unique_lock lk(mu_);
            if (next_cohort_deadline_)
                wake_at = std::min(wake_at, *next_cohort_deadline_);
            cv_.wait_until(lk, wake_at, [this] {
                return wake_pending_.exchange(false, std::memory_order_acq_rel)
                    || stop_.load(std::memory_order_acquire);
            });
            if (stop_.load(std::memory_order_acquire)) break;
        }
        // One thread places everything: a pass that takes long is a pass in
        // which every ready stage waited, and it says where the time went.
        const auto pass_started = std::chrono::steady_clock::now();
        auto pass_mark = pass_started;
        const auto pass_phase = [&pass_mark] {
            const auto at = std::chrono::steady_clock::now();
            const auto took = std::chrono::duration<double, std::milli>(at - pass_mark).count();
            pass_mark = at;
            return took;
        };
        auto& wq = WorkQueue::instance();
        auto undecomposed = wq.jobs_needing_decomposition();
        // Video must establish its drain before a later image job can refill
        // the card in this same tick. Stable ordering preserves FIFO within
        // each class.
        std::stable_partition(undecomposed.begin(), undecomposed.end(), [](const auto& job) {
            const auto* generate = dynamic_cast<const GenerateJob*>(job.get());
            return generate && family_is_video(generate->family());
        });
        for (auto& job : undecomposed) {
            try {
                const auto timing_id = job->id() + "#prepare";
                set_stage_load_context(job->id(), timing_id, -1, job->attempt_id());
                struct ClearContext { ~ClearContext() { clear_stage_load_context(); } } clear_context;
                CpuMeter::Scope cpu(timing_id);
                StageTimingScope accounting(timing_id, job->id(), -1, StageKind::UNKNOWN,
                                             job->primary_model().label);
                StageDecomposerCtx ctx{job->id(), job->sched_class()};
                auto stages = job->decompose(ctx);
                if (wq.admit_stage_dag(*job, std::move(stages)))
                    job->set_state(JobState::Running);
            } catch (const std::exception& e) {
                wq.on_job_failed(*job, with_prefix(failure_of(e), "decompose failed: "));
            }
        }
        const auto decompose_ms = pass_phase();
        reconcile_train_demand(wq);
        reconcile_video_demand(wq);
        reconcile_embed_exclusive(wq);
        // (after the two above: a card they have just given away is not drained)
        reconcile_image_family_demand(wq);
        // (after the training reconcile, which is what stops a tagger being
        // withheld, and before placement: the tagger has its memory back
        // before this pass gives the card to anything else)
        reconcile_taggers();
        const auto reconcile_ms = pass_phase();
        // Placement may find that a training job's card can never hold one of
        // its stages. The job is moved by the next reconcile: run it now, not
        // at the next heartbeat.
        const auto misfits = [] {
            std::size_t count = 0;
            if (Gpus::initialised())
                for (const auto* card : Gpus::instance().all()) count += card->training_misfit_count();
            return count;
        };
        const auto misfits_before = misfits();
        run_stage_pool_tick(wq);
        const auto placement_ms = pass_phase();
        if (misfits() > misfits_before) wake();
        if (auto* d = dispatcher_for_generate()) d->host_warmer().pump();
        wq.reap_terminal(reap_ttl_);
        if (auto n = wq.reap_stalled(stall_deadline_))
            spdlog::warn("scheduler: watchdog failed {} stalled jobs; executing stages retain their resources until completion", n);
        DemandTracker::instance().prune_all();
        const auto upkeep_ms = pass_phase();
        if (pass_mark - pass_started > std::chrono::milliseconds(250))
            spdlog::warn("[tick-slow] a scheduler pass took {:.0f} ms: decompose={:.0f} reconcile={:.0f} "
                         "placement={:.0f} upkeep={:.0f}",
                         std::chrono::duration<double, std::milli>(pass_mark - pass_started).count(),
                         decompose_ms, reconcile_ms, placement_ms, upkeep_ms);
    }
    spdlog::info("scheduler driver: stopped");
}

void SchedulerDriver::reconcile_embed_exclusive(WorkQueue& wq) {
    if (!Gpus::initialised()) return;
    auto& gpus = Gpus::instance();
    std::unordered_set<std::string> live;
    std::unordered_map<int, std::size_t> held;     // exclusive EMBEDs designated to each card
    std::unordered_map<int, std::size_t> pending;  // any EMBED (of any origin) reserved on each card

    auto eligible = [&](Gpu& card) {
        if (card.power_status() != Gpu::Power::Online || card.defragging()) return false;
        if (!card.training_owner().empty()) return false;   // a training card is not taken over
        for (const int lane : card.lane_indices())
            if (gpu_op_allowed(lane, "embed")) return true;
        return false;
    };
    auto resident = [](Gpu& card) {
        for (const auto& e : card.residency_snapshot())
            if (e.kind == ModelSubkind::Gemma4Vision || e.kind == ModelSubkind::Qwen3TextEmbedder) return true;
        return false;
    };

    for (const auto& base : wq.list_jobs()) {
        const auto state = base->state();
        if (state == JobState::Done || state == JobState::Failed || state == JobState::Cancelled) continue;
        const auto* job = dynamic_cast<const EmbedJob*>(base.get());
        if (!job) continue;
        Gpu* reserved = nullptr;
        for (auto* card : gpus.all())
            if (card->has_job_reservation(job->id(), job->attempt_id())) { reserved = card; break; }
        if (reserved) ++pending[reserved->cuda_index()];
        if (!job->exclusive()) continue;

        const auto key = job_attempt_key(job->id(), job->attempt_id());
        live.insert(key);
        // A reservation is the authority: the card running it is the one held.
        if (reserved && eligible(*reserved)) {
            embed_hold_card_[key] = reserved->cuda_index();
            ++held[reserved->cuda_index()];
            continue;
        }
        if (const auto existing = embed_hold_card_.find(key); existing != embed_hold_card_.end()) {
            if (eligible(gpus.card(existing->second))) {
                ++held[existing->second];
                continue;
            }
            embed_hold_card_.erase(existing);
        }
        // A new hold: the card that can start soonest, so the conversation
        // waits least and the fewest jobs are kept off a card: one not draining
        // for video (a hold there holds the video back too), then one with no
        // other job reserved on it, then the one with the tower already on it,
        // then the fewest holds, then the larger card.
        Gpu* best = nullptr;
        for (auto* card : gpus.all()) {
            if (!eligible(*card)) continue;
            if (!best) { best = card; continue; }
            const bool calm = !card->video_demanded(), calm_best = !best->video_demanded();
            if (calm != calm_best) {
                if (calm) best = card;
                continue;
            }
            const bool free = card->job_reservation_count() == 0, free_best = best->job_reservation_count() == 0;
            const bool r = resident(*card), rb = resident(*best);
            const auto load = held[card->cuda_index()], load_best = held[best->cuda_index()];
            if (free != free_best) {
                if (free) best = card;
                continue;
            }
            if ((r && !rb) || (r == rb && load < load_best)
                || (r == rb && load == load_best
                    && card->properties().multiProcessorCount > best->properties().multiProcessorCount))
                best = card;
        }
        if (best) {
            embed_hold_card_[key] = best->cuda_index();
            ++held[best->cuda_index()];
            spdlog::info("[embed-hold] job={} attempt={} cuda={}", job->id(), job->attempt_id(), best->cuda_index());
        }
    }
    std::erase_if(embed_hold_card_, [&](const auto& item) { return !live.count(item.first); });
    // A card stays held while an exclusive EMBED is designated to it, and,
    // once held, until no EMBED of any origin is running on it ("until every
    // pending EMBED is finished"). EMBEDs queued for elsewhere do not keep it:
    // the bot's queue would otherwise hold a card for as long as it is full.
    for (auto* card : gpus.all()) {
        const auto idx = card->cuda_index();
        const bool hold = held[idx] > 0 || (card->embed_exclusive() && pending[idx] > 0);
        if (hold != card->embed_exclusive())
            spdlog::info("[embed-hold] cuda={} {}", idx, hold ? "held for image embedding" : "released");
        card->set_embed_exclusive(hold);
    }
}

void SchedulerDriver::reconcile_video_demand(WorkQueue& wq) {
    if (!Gpus::initialised()) return;
    auto& gpus = Gpus::instance();
    const auto jobs = wq.list_jobs();
    std::unordered_set<std::string> live;
    std::unordered_map<int, std::size_t> assigned;
    std::unordered_set<int> held_cards;   // held for a stream verdict (see below)
    // Cards held for a video until its stream verdict comes, by card, by job
    // id (Gpu::set_video_awaited_by; publish_video_keeps adds the verdicts').
    std::unordered_map<int, std::vector<std::string>> awaited;
    std::unordered_map<int, std::vector<std::pair<int, int>>> video_needs;   // videos by drain card
    std::set<std::string> live_videos;   // every video not ended, its encode included (retain_encode_holds)

    auto eligible = [&](Gpu& card, const GenerateJob& job) {
        if (card.power_status() != Gpu::Power::Online || card.defragging()) return false;
        // Video waits for a training job: its card is not a drain target.
        if (!card.training_owner().empty()) return false;
        const auto pin = job.pinned_gpu();
        if (pin && (*pin < 0 || *pin >= static_cast<int>(gpus.lane_count())
            || gpus.lane(*pin).card().cuda_index() != card.cuda_index())) return false;
        // A card this job's DiT can never fit is no drain target, whatever
        // stage the job is at (dit_fit_record.hpp): draining it would hold image
        // and training work off it for a video that cannot run there.
        const auto shape = dit_shape_for(job.params(), job.family());
        if (shape && dit_never_fits(card.cuda_index(), *shape, card.placeable_vram())) return false;
        const auto stages = wq.stages_of(job.id());
        for (const auto& stage : stages) {
            if (!stage || stage->role() == StageRole::Prep) continue;
            const auto state = stage->state();
            if (state == StageState::Done || state == StageState::Failed ||
                state == StageState::Cancelled) continue;
            // Drain toward the next GPU operation. Requiring every operation
            // to fit one card defeats independently placed stages with distinct
            // device restrictions, and cannot drain their next destination.
            bool policy_allowed = false;
            for (const int lane : card.lane_indices()) {
                if ((!pin || *pin == lane) && gpu_stage_allowed(lane, *stage)) {
                    policy_allowed = true;
                    break;
                }
            }
            if (!policy_allowed) return false;

            // Policy eligibility alone is insufficient once the next stage is
            // ready. A video may denoise on a smaller card and then require a
            // larger card for its exact VAE plan. Keeping the drain attached
            // to the old reservation lets image work continually refill the
            // only card that can execute the tail, leaving the video between
            // stages until the stall watchdog fires. Use the same exact stage
            // alternatives as placement and reject cards whose carved arena
            // cannot ever hold even the smallest complete representation. This
            // is a structural test only: current occupants are precisely what
            // the drain is intended to stop replenishing.
            if (state == StageState::Ready) {
                // The replays are made by the plan workers (start_plan_builds),
                // never first on this thread: once a card's is built, the test
                // below reads its cached plans. Until this card's replay has
                // finished there is nothing to test, which rules no card out;
                // one given up there never places the stage there.
                if (plan_given_up(stage->id(), card.cuda_index())) return false;
                if (!plan_built(stage->id(), card.cuda_index())) return true;
                try {
                    const auto inputs = stage->retained_inputs(bus_);
                    // (the built plans, never a trace on this thread: PlanNoTraceScope)
                    std::vector<StageResourcePlan> alternatives;
                    try {
                        const PlanNoTraceScope no_trace;
                        alternatives = stage->resource_plans_for_inputs(card, inputs);
                    } catch (const PlanNotBuilt&) {
                        return true;   // (nothing to test, as before its build)
                    }
                    const auto capacity = card.placeable_vram();
                    const bool structurally_fits = std::ranges::any_of(
                        alternatives, [&](const StageResourcePlan& plan) {
                            return plan.complete && (capacity == 0 || plan.structural_bytes() <= capacity);
                        });
                    if (!structurally_fits) {
                        if (shape && stage->op_tag() == shape->op_tag && capacity != 0) {
                            std::size_t smallest = 0;
                            for (const auto& plan : alternatives)
                                if (plan.complete && (smallest == 0 || plan.structural_bytes() < smallest))
                                    smallest = plan.structural_bytes();
                            note_dit_never_fits(card.cuda_index(), *shape, smallest);
                        }
                        return false;
                    }
                    // Holding only by a stream the card may use when clearly
                    // best (stream_when_best): no drain target unless it is now,
                    // or the card's own work (training, say) would be held off
                    // for a video that will wait for another card anyway.
                    // (what keeps a card for the stage is the verdict the stage
                    // actually got, recorded by gate_streamed_plans: see
                    // publish_video_keeps. This probe only moves the drain, and
                    // records, keeps and logs nothing.)
                    auto usable = alternatives;
                    gate_streamed_plans(card, job.id(), stage->id(), stage->op_tag(), 0, nullptr, usable,
                                        nullptr, /*record=*/false, stage.get());
                    const bool usable_fits = std::ranges::any_of(usable, [&](const StageResourcePlan& plan) {
                        return plan.complete && (capacity == 0 || plan.structural_bytes() <= capacity);
                    });
                    if (!usable_fits) return false;
                } catch (const std::exception& error) {
                    // Placement owns terminal resource-plan errors. A drain
                    // probe must not fail a job, but it also must not preserve
                    // a stale card choice after exact planning has rejected it.
                    spdlog::debug("[video-drain] exact fit probe deferred job={} stage={} cuda={}: {}",
                                  job.id(), stage->id(), card.cuda_index(), error.what());
                    // (the card the job already holds stays its drain: a probe
                    // that could not answer is no reason to drain, and withhold,
                    // a card it may never use)
                    return card.has_job_reservation(job.id(), job.attempt_id());
                }
            }
            return true;
        }
        const auto* traits = FamilyRegistry::instance().find(job.family());
        if (!traits || !traits->defining_stage) return false;
        for (const int lane : card.lane_indices())
            if ((!pin || *pin == lane) && gpu_op_allowed(lane, traits->defining_stage)
                && gpu_model_allowed(lane, job.params().model)) return true;
        return false;
    };

    for (const auto& base : jobs) {
        const auto* job = dynamic_cast<const GenerateJob*>(base.get());
        if (!job || !family_is_video(job->family())) continue;
        // (an ended video still listed too: its hold is its terminal mark's to let go, which may not have
        // run yet; only a hold whose job is nowhere is a defect)
        live_videos.insert(job_attempt_key(job->id(), job->attempt_id()));
        const auto state = base->state();
        if (state == JobState::Done || state == JobState::Failed
            || state == JobState::Cancelled) continue;
        // A video in its encode (Job::weights_done) needs no card drained or kept. Its encoder session is
        // its hold's (Gpu::reserve_encode): an earmarked session is never marked for closing.
        if (job->weights_done()) continue;
        const auto key = job_attempt_key(job->id(), job->attempt_id());
        live.insert(key);
        // Once execution has established a durable reservation, it is the
        // authority. Follow migrations instead of leaving the old drain card
        // blocked while the job actually owns another card.
        const auto* traits = FamilyRegistry::instance().find(job->family());
        const std::string defining = traits && traits->defining_stage
            ? traits->defining_stage : std::string(family_to_string(job->family())) + "_text_encode";
        const auto pin = job->pinned_gpu();
        // Whether a card runs this job's DiT only by a stream gated by
        // stream_when_best (on a lane that may run it for this job).
        const auto streams_on = [&](const Gpu& card) {
            auto* dispatcher = dispatcher_for_generate();
            if (!dispatcher) return false;
            for (const int lane : card.lane_indices())
                if ((!pin || *pin == lane) && gpu_op_allowed(lane, defining)
                    && dispatcher->gpu_config(lane).stream_when_best.count(defining) > 0) return true;
            return false;
        };
        // Whether the job's DiT is its next GPU operation and that card's
        // verdict on it is still to come: the DiT stage is Ready with no plan
        // there yet, or Pending behind only work that has its card (its text
        // encode, say: Assigned or Running). A DiT behind a stage still Ready,
        // waiting for a card (a job queued behind another video), is not next,
        // and holds nothing.
        const auto dit_unpriced = [&](const Gpu& card) {
            const auto stages = wq.stages_of(job->id());
            for (const auto& stage : stages) {
                if (!stage || stage->op_tag() != defining) continue;
                const auto s = stage->state();
                if (s == StageState::Done || s == StageState::Failed || s == StageState::Cancelled) continue;
                if (s == StageState::Ready)
                    return !plan_built(stage->id(), card.cuda_index()) && !plan_given_up(stage->id(), card.cuda_index());
                if (s != StageState::Pending) return false;
                return std::ranges::none_of(stages, [&](const auto& other) {
                    if (!other || other == stage || other->role() == StageRole::Prep) return false;
                    const auto o = other->state();
                    return o == StageState::Ready;
                });
            }
            return false;
        };
        // The best eligible card: the highest placement preference, the fewest
        // drains, the fewest video capabilities (LTX to its own cards, the H3
        // cards kept for H3), the larger card. `resident_only`: none that only
        // streams the DiT. `skip`: not that one.
        const auto pick = [&](const Gpu* skip, bool resident_only) -> Gpu* {
            Gpu* best = nullptr;
            int best_preference = std::numeric_limits<int>::min();
            std::size_t best_assigned = std::numeric_limits<std::size_t>::max();
            int best_video_caps = std::numeric_limits<int>::max();
            for (auto* card : gpus.all()) {
                if (card == skip || (resident_only && streams_on(*card)) || !eligible(*card, *job)) continue;
                int preference = 0;
                if (auto* dispatcher = dispatcher_for_generate()) {
                    for (const int lane : card->lane_indices())
                        preference = std::max(preference, gpu_placement_preference(
                            dispatcher->gpu_config(lane), defining,
                            std::string(family_to_string(job->family())),
                            job->params().model));
                }
                int video_caps = 0;
                for (const auto family : kVideoFamilies) {
                    const auto* family_traits = FamilyRegistry::instance().find(family);
                    if (!family_traits || !family_traits->defining_stage) continue;
                    for (const int lane : card->lane_indices()) {
                        if (gpu_op_allowed(lane, family_traits->defining_stage)) {
                            ++video_caps;
                            break;
                        }
                    }
                }
                const auto load = assigned[card->cuda_index()];
                if (!best || preference > best_preference
                    || (preference == best_preference && load < best_assigned)
                    || (preference == best_preference && load == best_assigned
                        && video_caps < best_video_caps)
                    || (preference == best_preference && load == best_assigned
                        && video_caps == best_video_caps
                        && card->properties().multiProcessorCount
                           > best->properties().multiProcessorCount)) {
                    best = card;
                    best_preference = preference;
                    best_assigned = load;
                    best_video_caps = video_caps;
                }
            }
            return best;
        };

        Gpu* drain = nullptr;
        bool fresh = false;
        for (auto* card : gpus.all()) {
            if (!card->has_job_reservation(job->id(), job->attempt_id())) continue;
            if (!eligible(*card, *job)) continue;
            drain = card;
            break;
        }
        if (!drain) {
            auto existing = video_drain_card_.find(key);
            if (existing != video_drain_card_.end()) {
                auto& card = gpus.card(existing->second);
                if (eligible(card, *job)) drain = &card;
                else video_drain_card_.erase(existing);
            }
        }
        if (!drain) {
            drain = pick(nullptr, false);
            fresh = drain != nullptr;
        }
        // (a hold that lapses keeps its entry as -1 - card, so it is said once)
        const auto lapse = [&](bool loud) {
            const auto was = video_hold_card_.find(key);
            if (was == video_hold_card_.end() || was->second < 0) return;
            if (loud)
                spdlog::info("[video-drain] job={} attempt={} has no drain card: releases cuda:{}",
                             job->id(), job->attempt_id(), was->second);
            else
                spdlog::debug("[video-drain] job={} attempt={} no longer holds cuda:{}",
                              job->id(), job->attempt_id(), was->second);
            was->second = -1 - was->second;
        };
        if (!drain) {
            lapse(true);
            continue;
        }
        video_drain_card_[key] = drain->cuda_index();
        // (each video to run on the card, at the size it is encoded at -- its
        // request, to even pixels, never larger: idle encoder sessions that fit
        // none of them are closed below, their memory back before its stages)
        video_needs[drain->cuda_index()].emplace_back(job->params().width / 2 * 2, job->params().height / 2 * 2);
        ++assigned[drain->cuda_index()];
        // A drain on a card that runs the DiT only by a gated stream, before
        // its verdict, also holds the best card that runs it resident: if the
        // stream is not clearly best the video goes there, and that card has
        // started nothing new meanwhile (owner, 2026-10-16: yield to video as
        // fast as possible). Dropped as soon as the verdict is in.
        // (apart from `assigned`: a hold is not a drain other jobs should
        // spread away from)
        Gpu* held = nullptr;
        if (streams_on(*drain) && dit_unpriced(*drain)) {
            held = pick(drain, true);
            if (held) {
                held_cards.insert(held->cuda_index());
                // (and no other video starts there before the verdict)
                awaited[held->cuda_index()].push_back(job->id());
            }
        }
        if (fresh)
            spdlog::info("[video-drain] job={} attempt={} family={} cuda={}",
                         job->id(), job->attempt_id(), family_to_string(job->family()), drain->cuda_index());
        // Said once per held card and job (a hold may lapse and return as the
        // job's text encode waits for a card and gets one); its end in debug.
        if (held) {
            const int cuda = held->cuda_index();
            const auto [it, fresh_hold] = video_hold_card_.try_emplace(key, cuda);
            const bool said = !fresh_hold && (it->second == cuda || it->second == -1 - cuda);
            it->second = cuda;
            if (!said)
                spdlog::info("[video-drain] job={} attempt={} holds cuda:{} until cuda:{} has its stream verdict",
                             job->id(), job->attempt_id(), cuda, drain->cuda_index());
        } else {
            lapse(false);
        }
    }
    std::erase_if(video_drain_card_, [&](const auto& item) {
        return !live.count(item.first);
    });
    std::erase_if(video_hold_card_, [&](const auto& item) {
        return !live.count(item.first);
    });
    // Each card's kept-for list: the holds above, plus the cards stages still
    // Ready wait for by the stream verdicts they actually got (gate_streamed_plans),
    // read after the drain work above so a verdict reached during it is kept.
    publish_video_keeps(std::move(awaited), [&](Gpu& card, std::vector<std::string> kept) {
        card.set_video_demanded(assigned[card.cuda_index()] > 0 || held_cards.count(card.cuda_index()) > 0
                                || !kept.empty());
        card.set_video_awaited_by(std::move(kept));
    });
    // An idle NVENC session stays open until the card turns to other work
    // (owner, 2026-12-08: loaded "until such time the scheduler decides it's
    // going to work on jobs of a different type"): the card runs stages, none of
    // them video, and no video wants it. Its memory goes back to the arena.
    for (auto* card : gpus.all())
        if (!card->video_demanded() && !card->video_stages_active() && card->active_stage_count() > 0)
            (void)close_idle_video_encoders(card->cuda_index());
    // Videos to run on a card close its idle sessions that fit none of them
    // now: each would be replaced at an encode, and its memory is the videos'
    // own stages' meanwhile. One that fits any of them is kept, to be reused.
    for (const auto& [cuda, videos] : video_needs)
        (void)close_idle_video_encoders_fitting_none(cuda, videos);
    // An encode hold whose video is no longer live is a defect (every way a job ends lets its hold go):
    // released here and said so, never left to hold a card's encoder.
    for (auto* card : gpus.all()) card->retain_encode_holds(live_videos);
    {
        std::unordered_map<std::string, VideoCards> published;
        for (const auto& [key, card] : video_drain_card_) published[key].drain = card;
        // (a lapsed hold is kept as -1 - card, for its log line only)
        for (const auto& [key, card] : video_hold_card_)
            if (card >= 0) published[key].held = card;
        std::lock_guard lock(video_drain_published_mu_);
        video_cards_published_ = std::move(published);
    }
}

SchedulerDriver::VideoCards SchedulerDriver::video_cards(const std::string& key) const {
    std::lock_guard lock(video_drain_published_mu_);
    const auto found = video_cards_published_.find(key);
    return found == video_cards_published_.end() ? VideoCards{} : found->second;
}

// A card that runs one image family at a time keeps the family it is on for as
// long as jobs of it keep arriving, and a job of another family would wait for
// it to fall idle by chance. Cards are freed for the jobs of an image family
// that wait:
//   - a job this burrow has accepted that no card would start now (two bots,
//     or two claims a moment apart, can each be given the one opening a card
//     showed): a card it may run on (its pin, the lane's models);
//   - the jobs the bot says wait with no opening anywhere and names this
//     burrow for (the `demand` frame; one burrow per job, one whose readiness
//     lists the family in a card's drain_caps), less the ones accepted here
//     since, which the bot's next frame no longer counts.
// A card chosen starts no new job of a lower-priority image family: the ones
// it has finish, the opening for the waiting family appears, and the job is
// placed or the bot sends it. The cards are those Gpu::drains_for_image_family
// allows, the ones already chosen first, then the nearest to free, and each
// is charged as many jobs as it runs of the family at once. A card stays
// chosen, idle, until a job of the family has it or nothing waits any more (the
// bot's count goes stale after ~5 s without news): freed and offered to every
// family again, it would be taken by the family it had just been cleared of
// before the waiting job arrived.
void SchedulerDriver::reconcile_image_family_demand(WorkQueue& wq) {
    auto* dispatcher = dispatcher_for_generate();
    const auto cards = Gpus::instance().all();
    // (what a card is doing, read once: it changes under the sort otherwise)
    struct Seat { Gpu* card; ModelFamily held; std::size_t occupied; int room; };
    std::unordered_map<int, ModelFamily> wanted;
    std::vector<ModelFamily> families(kImageFamilies.begin(), kImageFamilies.end());
    std::erase_if(families, [](ModelFamily family) { return image_family_priority(family) <= 0; });
    std::ranges::stable_sort(families, [](ModelFamily a, ModelFamily b) {
        return image_family_priority(a) > image_family_priority(b);
    });
    const auto jobs = wq.list_jobs();
    for (const ModelFamily family : families) {
        if (!dispatcher) break;
        const auto* traits = FamilyRegistry::instance().find(family);
        if (!traits || !traits->defining_stage) continue;
        const auto name = std::string(family_to_string(family));
        const auto may_run = [&](const Gpu& card, const GenerateJob& job) {
            const auto pin = job.pinned_gpu();
            for (const int lane : card.lane_indices())
                if ((!pin || *pin == lane) && gpu_op_allowed(lane, traits->defining_stage)
                    && gpu_model_allowed(lane, job.primary_model().label)) return true;
            return false;
        };
        std::vector<Seat> seats;
        for (auto* card : cards) {
            if (wanted.count(card->cuda_index()) || !card->drains_for_image_family(family)) continue;
            const int limit = card->max_parallel_for(name);
            seats.push_back({card, card->image_family_demanded(), card->occupied_lane_count(),
                             limit > 0 ? limit : static_cast<int>(card->lane_indices().size())});
        }
        std::ranges::stable_sort(seats, [&](const Seat& a, const Seat& b) {
            if ((a.held == family) != (b.held == family)) return a.held == family;
            return a.occupied < b.occupied;
        });
        const auto take = [&](const GenerateJob* job) {
            for (auto& seat : seats) {
                if (seat.room <= 0 || (job && !may_run(*seat.card, *job))) continue;
                --seat.room;
                wanted[seat.card->cuda_index()] = family;
                return;
            }
        };
        // (no card to clear, none cleared: nothing below can change anything)
        if (seats.empty()) continue;
        int accepted = 0;
        for (const auto& base : jobs) {
            const auto* job = dynamic_cast<const GenerateJob*>(base.get());
            if (!job || job->family() != family) continue;
            const auto state = job->state();
            if (state == JobState::Done || state == JobState::Failed || state == JobState::Cancelled) continue;
            if (std::ranges::any_of(cards, [&](const Gpu* card) {
                    return card->has_job_reservation(job->id(), job->attempt_id());
                })) continue;
            ++accepted;
            // One that a card NOT cleared for the family would start now is not
            // waiting: it has only not reached its first claim. A card cleared
            // for the family would start it too, and is kept for it until it
            // has: let go here, it is taken by the family it was cleared of
            // while this job is still in its CPU preparation.
            if (std::ranges::any_of(cards, [&](const Gpu* card) {
                    return card->image_family_demanded() != family && may_run(*card, *job)
                        && card->accepts_job_family(family, job->id(), job->attempt_id());
                })) continue;
            take(job);
        }
        for (int named = dispatcher->demand_for(family) - accepted; named > 0; --named) take(nullptr);
    }
    for (auto* card : cards) {
        const auto found = wanted.find(card->cuda_index());
        const auto now = found == wanted.end() ? ModelFamily::Unknown : found->second;
        const auto was = card->image_family_demanded();
        if (was == now) continue;
        card->set_image_family_demanded(now);
        if (now != ModelFamily::Unknown)
            spdlog::info("[family-drain] cuda:{} starts no new image job below {}: jobs of it wait for a card",
                         card->cuda_index(), family_to_string(now));
        else
            spdlog::info("[family-drain] cuda:{} no longer drains for {}", card->cuda_index(), family_to_string(was));
    }
}

// Designates one card to every live training job and withdraws the designation
// the moment the job is terminal, so the card returns to generation at once.
// A designated card starts nothing new for other jobs (Gpu::set_training_owner),
// which is what lets a training job acquire a card that is continuously busy.
void SchedulerDriver::reconcile_train_demand(WorkQueue& wq) {
    if (!Gpus::initialised()) return;
    auto& gpus = Gpus::instance();
    std::unordered_map<int, std::string> owners;   // cuda index -> job key
    std::set<std::string> live_keys;
    const auto lane_allows = [&](Gpu& card, const std::string& op, std::optional<int> pin) {
        for (const int lane : card.lane_indices())
            if ((!pin || *pin == lane) && gpu_op_allowed(lane, op)) return true;
        return false;
    };
    const auto jobs = wq.list_jobs();
    const auto live_training = [](const std::shared_ptr<Job>& base) -> const GenerateJob* {
        if (base->kind() != JobKind::Train) return nullptr;
        const auto state = base->state();
        if (state == JobState::Done || state == JobState::Failed || state == JobState::Cancelled) return nullptr;
        return dynamic_cast<const GenerateJob*>(base.get());
    };
    // Every live attempt first: a card still designated to an attempt that
    // has just ended is free in this same pass, not one heartbeat later.
    for (const auto& base : jobs)
        if (const auto* job = live_training(base))
            live_keys.insert(job_attempt_key(job->id(), job->attempt_id()));
    for (const auto& base : jobs) {
        const auto* job = live_training(base);
        if (!job) continue;
        const auto key = job_attempt_key(job->id(), job->attempt_id());
        const auto op = "train_" + std::string(family_to_string(job->family())) + "_segment";
        const auto pin = job->pinned_gpu();
        const auto may_train = [&](Gpu& card) { return lane_allows(card, op, pin); };
        const auto eligible = [&](Gpu& card) {
            return card.power_status() == Gpu::Power::Online && !card.defragging()
                && may_train(card) && !card.training_misfit(key);
        };
        Gpu* chosen = nullptr;
        // Keep the card this job already has, as long as it can still train there.
        for (auto* card : gpus.all())
            if (card->training_owner() == key && eligible(*card) && !owners.count(card->cuda_index()))
                chosen = card;
        if (!chosen) {
            // Otherwise the largest eligible card that is neither another
            // training job's nor a queued video's drain target.
            for (auto* card : gpus.all()) {
                if (!eligible(*card) || owners.count(card->cuda_index())) continue;
                if (const auto owner = card->training_owner(); owner != key && live_keys.count(owner)) continue;
                if (card->video_demanded()) continue;
                // (largest by what the card can give: a tagging card counts
                // without what its tagger holds, so that of two equal cards
                // the one that is not a tagging card trains)
                if (!chosen || card->placeable_vram() > chosen->placeable_vram()) chosen = card;
            }
        }
        if (chosen) {
            owners.emplace(chosen->cuda_index(), key);
            continue;
        }
        // No card. When every card that may train this job has already said
        // that no plan of one of its stages fits, nothing on this burrow will
        // change that: answer now, as a capacity refusal another burrow can
        // serve, instead of leaving the job between stages until the stall
        // watchdog fails it minutes later.
        bool any_allowed = false, all_misfit = true;
        for (auto* card : gpus.all()) {
            if (!may_train(*card)) continue;
            any_allowed = true;
            if (!card->training_misfit(key)) all_misfit = false;
        }
        if (!any_allowed) {
            // No card of this burrow may run the job at all (its family's
            // segments). Answered here, not left to the stall watchdog.
            spdlog::warn("[train-card] job={} attempt={} may run on no card of this burrow", job->id(),
                         job->attempt_id());
            wq.on_job_failed(*base, {ErrorReason::AcceptRefused,
                                     "accept: no card of this burrow may run this training request"});
        } else if (all_misfit) {
            spdlog::warn("[train-card] job={} attempt={} fits no card of this burrow that may train it",
                         job->id(), job->attempt_id());
            wq.on_job_failed(*base, {ErrorReason::AcceptRefused,
                                     "accept: no card of this burrow that may train this request can hold it "
                                     "(no resource plan of one of its stages fits)"});
        }
    }
    for (auto* card : gpus.all()) {
        const auto found = owners.find(card->cuda_index());
        // (A tagger that a training job had taken stops being withheld here,
        // the moment the job has left its card. reconcile_taggers, next in
        // this pass, seats it again, and the bot is told when it is loaded.)
        //
        // TOLD AT ONCE WHEN IT IS A TAGGER AGAIN WITHOUT A LOAD: a tagger that
        // was withheld but had not been unloaded yet (a tag job was still on
        // it when the training job left) is ready from this instant, and no
        // load follows to say so. The bot had it as not ready until the next
        // periodic status.
        if (card->set_training_owner(found == owners.end() ? std::string{} : found->second))
            if (auto* dispatcher = dispatcher_for_generate()) dispatcher->fire_status_dirty();
        card->retain_training_misfits(live_keys);
    }
}

namespace {
bool terminal_job(const std::shared_ptr<Job>& job) {
    if (!job) return true;
    const auto state = job->state();
    return state == JobState::Done || state == JobState::Failed || state == JobState::Cancelled;
}
std::string stage_policy_family(const Job& job, const Stage& stage) {
    // Training is its own whole-card policy family, whatever model it trains.
    if (job.kind() == JobKind::Train) return "train";
    if (auto* generate = dynamic_cast<const GenerateJob*>(&job))
        return std::string(family_to_string(generate->family()));
    switch (job.kind()) {
        // (never claimed under it: a tag stage runs on its card's tagger,
        // see place_tag_stage)
        case JobKind::Tag: return "tag";
        case JobKind::Upscale: return "upscale";
        case JobKind::Bgremove: return "bgremove";
        case JobKind::Embed: return "embed";
        default: return std::string(family_to_string(stage.model_ref().family));
    }
}
}

// THE TICK IS ONE THREAD; THE PLANS ARE NOT. Placement walks the ready pool
// in urgency order and, per stage, builds an exact resource plan on every
// candidate card. A plan's first build for a (stage, card, geometry) is a
// Meta replay that prepares that card's cuDNN convolution plans -- ~720 ms
// for a VAE encode at a new size, ~130 ms for a denoise -- and the later
// stages in the same pass wait for every earlier one's builds. With nine
// cards and a dozen ready stages that was 10-30 s between a job's stages
// while cards sat idle (maltose 2026-09-22 00:44: 32 s from DIT_SAMPLE to a
// 0.4 s VAE decode). Score_and_pick already replays one stage's cards in
// parallel; this replays ALL ready stages' cards in parallel first, so the
// serial decision pass only reads caches.
//
// AND THE TICK DOES NOT WAIT FOR THEM. That parallel replay was joined here,
// and a lone replay was not handed over at all, so the tick still stood inside
// the slowest plan of the pass: 250 ms and more on 15,000 passes of one
// glucose log, and 9.5 s at every boundary of a training job, whose segment
// replays a whole optimiser step (2026-10-08: each tag job of the burrow
// queued for that long behind it). The replays now belong to the plan
// workers. A pass queues what is missing, gives the replays it queued a
// moment (a warm one is a cache read, and its stage is placed in this same
// pass), and places only stages whose replays have all finished; a stage
// still being replayed is placed by the pass its last replay wakes.
namespace {
// What a pass waits for the replays it has just queued. Long enough for a
// replay that only reads caches, far below anything a waiting job notices.
constexpr auto kPlanReplayGrace = std::chrono::milliseconds(20);
// How often in a row a stage's replay may throw on one card before that card
// is given up for the stage. A replay that throws is asked again by the next
// pass (the card was being defragmented, a source was not prepared yet); a
// card that keeps throwing is left out of the stage's placement, and a stage
// with no card left fails with the last error, as it did when placement ran
// the replay itself.
constexpr int kPlanReplayAttempts = 3;
// A worker with nothing to replay for this long ends.
constexpr auto kPlanWorkerIdle = std::chrono::seconds(30);
// How far into a running training segment (percent of its steps) the next
// segment's plan is replayed ahead (see start_plan_builds).
constexpr double kAheadReplayAfterPct = 25.0;
}

SchedulerDriver::PlanStatus SchedulerDriver::start_plan_builds(const std::vector<PooledStage>& pending) {
    PlanStatus status;
    std::vector<PlanTask> tasks;
    std::unordered_set<StageId> pooled;
    auto& wq = WorkQueue::instance();
    auto& gpus = Gpus::instance();
    // Cards on which a stage's replay made ahead of its turn did not succeed.
    std::unordered_map<StageId, std::unordered_set<int>> ahead_failed;
    // (cards waiting to be asked ahead again, PlanBuild::ahead_again_at: a stage ready meanwhile does not wait)
    std::unordered_map<StageId, std::unordered_set<int>> ahead_waiting;
    std::chrono::steady_clock::time_point ahead_again_first = std::chrono::steady_clock::time_point::max();
    // Cards on which a stage's background replay threw (PlanBuild::background_failed), and, filled by `ask`,
    // the cards each pooled stage may run on that refuse it now: replayed in the background, never waited for.
    std::unordered_map<StageId, std::unordered_set<int>> background_failed, refusing, accepting;
    // The cards a stage may still be placed on that `ask` passed over this pass only for a moment (defragging),
    // and the stages whose cards it did not all reach (their inputs not to be had): with `accepting` and
    // `refusing`, what keeps a stage whose background replays threw from failing (the status below).
    std::unordered_map<StageId, std::unordered_set<int>> passing;
    std::unordered_set<StageId> unfinished;
    // Cards that are offline now. A replay still queued or running on one is
    // written off below: on a card that has stopped answering it never
    // returns, and its stage, placed only once every replay has ended, would
    // wait for it for good with its other cards idle (glucose, 2026-11-13).
    // The card is not given up for the stage, only forgotten: it is asked
    // again if it comes back, like a card whose replay was skipped
    // (plan_worker), and a stage whose only replay was on it is asked for on
    // the cards that will take it now.
    std::unordered_set<int> offline;
    for (const auto* card : gpus.all())
        if (card->power_status() == Gpu::Power::Offline) offline.insert(card->cuda_index());
    // (asked before the plan lock, as every question to the work queue: the jobs still live, for the probes
    // queued below)
    std::unordered_set<JobId> live_jobs;
    for (const auto& job : WorkQueue::instance().list_jobs())
        if (job && !terminal_job(job)) live_jobs.insert(job->id());
    std::deque<PlanTask> ended_probes;   // (let go after the lock)
    {
        // Replays that threw since the last pass: asked again below, or the
        // end of the stage.
        std::lock_guard lock(plan_mu_);
        // A probe or a choice of probes still queued when its job ended: dropped here, so the stage and the
        // inputs it holds go with the job and not when a worker next reaches the lowest class.
        std::erase_if(plan_queue(PlanTaskClass::Probe), [&](PlanTask& task) {
            if (task.stage && live_jobs.count(task.stage->job_id())) return false;
            probe_queued_.erase(task.probe_id);
            ended_probes.push_back(std::move(task));
            return true;
        });
        for (auto& [id, build] : plan_builds_) {
            if (!offline.empty()) {
                for (auto card = build.cards.begin(); card != build.cards.end();) {
                    if (card->second || !offline.count(card->first)) {
                        ++card;
                        continue;
                    }
                    build.task_of.erase(card->first);
                    if (const auto asked = plan_asked_.find(id); asked != plan_asked_.end())
                        asked->second.erase(card->first);
                    if (build.outstanding) --build.outstanding;
                    card = build.cards.erase(card);
                }
            }
            if (const auto asked = plan_asked_.find(id); asked != plan_asked_.end())
                for (const int cuda : build.again) asked->second.erase(cuda);
            build.again.clear();
            // (a build made ahead of the job's preparation, due again: forgotten as asked, so this pass asks)
            if (!build.ahead_again_at.empty()) {
                const auto now = std::chrono::steady_clock::now();
                const auto asked = plan_asked_.find(id);
                std::erase_if(build.ahead_again_at, [&](const auto& due) {
                    if (due.second > now) {
                        ahead_waiting[id].insert(due.first);
                        ahead_again_first = std::min(ahead_again_first, due.second);
                        return false;
                    }
                    if (asked != plan_asked_.end()) asked->second.erase(due.first);
                    return true;
                });
            }
            if (!build.ahead_failed.empty()) ahead_failed.emplace(id, build.ahead_failed);
            if (!build.background_failed.empty()) background_failed.emplace(id, build.background_failed);
        }
        ahead_again_wake_.store(ahead_again_first == std::chrono::steady_clock::time_point::max()
                                    ? 0 : ahead_again_first.time_since_epoch().count(), std::memory_order_release);
        // (a composite's build out on an offline card written off the same way: built again if it comes back)
        if (!offline.empty())
            std::erase_if(detached_builds_, [&](const auto& entry) { return offline.count(entry.second.cuda) > 0; });
        // A build from phantoms still queued when its stage became ready (its producers ended first): dropped
        // and forgotten, so the pass below asks for the ordinary build at once. Left queued, placement would
        // wait for a build that only warms, behind every ordinary replay (PlanTaskClass::Ahead).
        std::erase_if(plan_queue(PlanTaskClass::Ahead), [&](const PlanTask& task) {
            if (!task.forecast || !task.detached.empty() || !task.stage ||
                task.stage->state() == StageState::Pending) return false;
            const int cuda = gpus.lane(task.lane).card().cuda_index();
            if (const auto build = plan_builds_.find(task.stage->id()); build != plan_builds_.end()) {
                if (const auto mine = build->second.task_of.find(cuda);
                    mine != build->second.task_of.end() && mine->second == task.id) {
                    build->second.task_of.erase(mine);
                    build->second.cards.erase(cuda);
                    if (build->second.outstanding) --build->second.outstanding;
                }
            }
            if (const auto asked = plan_asked_.find(task.stage->id()); asked != plan_asked_.end())
                asked->second.erase(cuda);
            return true;
        });
    }
    // (counted as a probe whose job ended before a worker reached it; a choice of probes is no probe)
    for (const auto& task : ended_probes)
        if (task.probe && task.stage) plan::count_probe(task.stage->op_tag(), "dropped");
    ended_probes.clear();
    // (stage, card) pairs whose ahead failure has been taken up by an ordinary ask; and whose background
    // failure has (the card takes the job now).
    std::vector<std::pair<StageId, int>> taken_up, background_taken_up, waiting_taken_up;
    // A training segment still capturing its step graphs (its first kAheadReplayAfterPct): a capture cannot
    // begin while any thread holds the driver for a convolution plan (the gate is process-wide), so
    // background replays wait until none is (the rule ahead replays keep, below).
    bool captures_settling = false;
    for (const auto& job : wq.list_jobs()) {
        if (job->kind() != JobKind::Train || terminal_job(job)) continue;
        for (const auto& stage : wq.stages_of(job->id()))
            if (stage && stage->sched_class() == SchedulingClass::Train && stage->op_tag().ends_with("_segment")
                && stage->state() == StageState::Running && stage->progress_pct() < kAheadReplayAfterPct)
                captures_settling = true;
    }
    captures_settling_.store(captures_settling, std::memory_order_relaxed);
    // Queues the replays `stage` still lacks, on the cards it may be placed on.
    // `forecast` (an Ahead ask of a stage whose producers still run): the inputs it is planned from, with
    // `phantoms` when any is a producer's planned output and no tensor (forecast_inputs).
    const auto ask = [&](const std::shared_ptr<Stage>& stage, const std::shared_ptr<Job>& owner,
                         PlanTaskClass klass, const std::vector<torch::Tensor>* forecast = nullptr,
                         bool phantoms = false) {
        const bool ahead = klass == PlanTaskClass::Ahead;
        std::size_t queued_here = 0;
        const auto pin = owner->pinned_gpu();
        // A replay made ahead that did not succeed is not made ahead again;
        // once the stage is ready it is asked for like any other, with the
        // retries and the giving up that an ordinary replay has.
        // (nor does a ready stage wait for the time a build ahead of its job's preparation is asked again)
        if (const auto waiting = ahead_waiting.find(stage->id()); !ahead && waiting != ahead_waiting.end()) {
            auto& asked_cards = plan_asked_[stage->id()];
            for (const int cuda : waiting->second) {
                asked_cards.erase(cuda);
                waiting_taken_up.emplace_back(stage->id(), cuda);
            }
            ahead_waiting.erase(waiting);
        }
        if (const auto failed = ahead_failed.find(stage->id()); failed != ahead_failed.end()) {
            if (ahead) return queued_here;
            auto& asked_cards = plan_asked_[stage->id()];
            for (const int cuda : failed->second) {
                asked_cards.erase(cuda);
                taken_up.emplace_back(stage->id(), cuda);
            }
        }
        // A training stage is placed on its job's designated card and no
        // other (Gpu::accepts_training_job): a segment's replay takes seconds,
        // and on every other card it was built for nothing.
        const auto training = stage->sched_class() == SchedulingClass::Train
            ? job_attempt_key(owner->id(), owner->attempt_id()) : std::string{};
        auto& asked = plan_asked_[stage->id()];   // the caches key on the card, not the lane
        std::optional<std::vector<torch::Tensor>> inputs;
        for (std::size_t lane_index = 0; lane_index < runners_.size(); ++lane_index) {
            const int lane = static_cast<int>(lane_index);
            if (pin && *pin != lane) continue;
            const auto& card = gpus.lane(lane).card();
            if (card.power_status() != Gpu::Power::Online) continue;
            if (stage->oom_devices().count(card.cuda_index())) continue;
            if (!gpu_stage_allowed(lane, *stage)) continue;
            if (!training.empty() && card.training_owner() != training) continue;
            // EVERY CARD THE STAGE MAY RUN ON, not only those taking new work of its kind this moment: a card
            // held by another job's reservation, draining for a video, or seating its tagger frees, and its
            // plan is then ready, and meanwhile placement can tell "won't fit anywhere" (and reroute) from
            // "not plannable yet". A card that refuses the job now is replayed in the BACKGROUND: placement
            // does not wait for it (the gate below), a throw there never gives it up for the stage
            // (PlanBuild::background_failed), and it is queued behind the ordinary replays and not while a
            // training segment captures. A card designated to another job's training starts nothing new for
            // anyone (Gpu::accepts_job_family) until the job ends, and its segments replay there: not asked,
            // but by a job already reserved there (it finishes there).
            if (training.empty()) {
                const auto designated = card.training_owner();
                if (!designated.empty() && designated != job_attempt_key(owner->id(), owner->attempt_id())
                    && !card.has_job_reservation(owner->id(), owner->attempt_id()))
                    continue;
            }
            const int cuda = card.cuda_index();
            // (a card the stage could otherwise use, passed over only while it defragments: `passing`)
            if (card.defragging()) {
                passing[stage->id()].insert(cuda);
                continue;
            }
            const bool accepts = plan_card_accepts(card, *stage, *owner);
            // (a replay ahead is a saving on a card that takes the job; a card that refuses it is asked in
            // the background once the stage is ready, as any)
            if (ahead && !accepts) continue;
            (accepts ? accepting : refusing)[stage->id()].insert(cuda);
            const auto failed_behind = background_failed.find(stage->id());
            const bool failed_in_background = failed_behind != background_failed.end() && failed_behind->second.count(cuda);
            if (!accepts) {
                if (failed_in_background || captures_settling) continue;
            } else if (failed_in_background) {
                asked.erase(cuda);   // (an ordinary replay now, retries and giving up and all)
                background_taken_up.emplace_back(stage->id(), cuda);
            }
            if (asked.count(cuda)) continue;
            if (!inputs) {
                if (forecast) inputs = *forecast;
                else try { inputs = stage->retained_inputs(bus_); } catch (...) { unfinished.insert(stage->id()); break; }
            }
            asked.insert(cuda);
            PlanTask task{stage, lane, *inputs, accepts ? klass : PlanTaskClass::Background};
            task.forecast = phantoms;
            tasks.push_back(std::move(task));
            ++queued_here;
        }
        return queued_here;
    };
    for (const auto& item : pending) {
        const auto& stage = item.stage;
        if (!stage) continue;
        pooled.insert(stage->id());
        if (item.status != ClaimStatus::Pooled || stage->state() != StageState::Ready) continue;
        const auto owner = wq.get_job_for_stage(stage->id());
        if (!owner || terminal_job(owner)) continue;
        ask(stage, owner, PlanTaskClass::Placement);
    }
    // THE NEXT TRAINING SEGMENT IS REPLAYED WHILE THE CURRENT ONE RUNS. A
    // segment's replay is seconds (it replays an optimiser step for every
    // batch shape in the segment's own order, so no two segments share one),
    // and asked for only when the segment became ready it left the job's card
    // idle for that long at every boundary: 8 s after each 23 s of an SDXL
    // job's steps (glucose, 2026-10-08). A segment reads nothing a stage
    // before it publishes (its state is the job's), so its plan can be built
    // as soon as the job's first segment is running; it is then placed the
    // moment it is ready.
    for (const auto& job : wq.list_jobs()) {
        if (job->kind() != JobKind::Train || terminal_job(job)) continue;
        bool underway = false;
        // THE FIRST SEGMENT TOO, while the job's stages before it run (its
        // captions and pictures being encoded, its first preview): none of
        // them leaves anything the segment's plan reads, the job's card is
        // its own by then, and built only when the segment became ready the
        // replay left the card idle for its 3 to 4 s at the start of every
        // run and of every continuation (glucose, 2026-10-09, found by the
        // idle-card check).
        //
        // ONLY ONCE THE JOB'S STATE EXISTS, which its preparation makes at
        // its very end (TrainRun::state.initialised). The segment's plan is
        // replayed on that state: asked for before it, the replay does not
        // fail, it comes back with no plan, and "no plan" is kept as the
        // answer (the stage's plan cache has no notion of "not yet"), so the
        // segment would never be placed. The base model is loaded before the
        // preparation runs, so with the state there is everything the replay
        // reads.
        bool state_exists = false;
        if (const auto training = std::dynamic_pointer_cast<TrainJob>(job)) {
            std::lock_guard held(training->run()->mu);
            state_exists = training->run()->state.initialised;
        }
        bool segments_begun = false;
        std::shared_ptr<Stage> next;
        for (const auto& stage : wq.stages_of(job->id())) {
            if (!stage || stage->sched_class() != SchedulingClass::Train) continue;
            const bool segment = stage->op_tag().ends_with("_segment");
            if (segment && stage->state() != StageState::Pending) segments_begun = true;
            // NOT WHILE THE RUNNING SEGMENT IS STILL SETTLING IN. Its first
            // steps capture its step graphs, and a capture cannot begin while
            // any thread holds the driver for a convolution plan, which a
            // replay does for seconds; and the next segment's plan reads what
            // those captures leave behind (a graph's measured driver memory,
            // the card's count of graphs built, whether capturing failed). A
            // quarter of the way in the captures are made, and three quarters
            // of a segment is longer than a replay.
            if (segment && stage->state() == StageState::Running && stage->progress_pct() >= kAheadReplayAfterPct)
                underway = true;
            if (segment && stage->state() == StageState::Pending && !next) next = stage;
        }
        if (!next) continue;
        // (kept for as long as the job lives: a replay already made is not
        // forgotten in the pass between two segments, when none is running)
        if (plan_asked_.count(next->id())) pooled.insert(next->id());
        if (!underway && !(state_exists && !segments_begun)) continue;
        pooled.insert(next->id());
        ask(next, job, PlanTaskClass::Ahead);
    }
    // THE NEXT STAGE IS PLANNED WHILE ITS PRODUCERS RUN (plan 2.4 B). A stage's plan is keyed on its inputs'
    // layouts, and asked only when the stage became ready a cold plan (a first key, a new size) was traced
    // with the job's card idle: 0.4 to 9 s after every sampling stage. A producer's committed plan says what
    // it will publish (StageResourcePlan::outputs), so the stage is planned from tensors with those
    // properties and no data (fb::phantom_input) as soon as every producer is running or done. That build
    // only warms the plan cache and the stage's book (PlanTask::forecast): when the stage is ready it is
    // built in the ordinary way from its real inputs, a memo hit when the forecast was right, and the trace
    // it would always have been when not (StageBus::publish checks each forecast: plan::check_forecast).
    // And down the job's chain (plan 2.5c): a producer that is not placed yet but was itself planned here
    // says what it will publish by the plan that build recorded (planned_output_of), so the stage
    // after it is planned in the next pass, and the one after that in the pass after: by the time a job's
    // first sampling stage ends, every stage after it whose planner needs no product of the bus is planned.
    // A cohort needs this: one level ahead, the hires denoises of test 2 were seen coming only while their
    // encode ran, 0.49 s before they formed, and the cohort's plan took 0.49 s to build.
    {
        std::unordered_set<StageId> candidates;
        // (the pending SDXL denoises this pass could plan ahead, each with its inputs: the cohorts among them)
        struct CohortForecast {
            std::shared_ptr<Stage> stage;
            std::vector<torch::Tensor> inputs;
            std::optional<int> pin;
            // (per input: the likeness of a producer not placed yet, which card it arrives from not known;
            //  empty: none)
            std::vector<bool> chained{};
        };
        std::vector<CohortForecast> cohort_forecasts;
        for (const auto& job : wq.list_jobs()) {
            if (job->kind() == JobKind::Train || terminal_job(job)) continue;
            const auto stages = wq.stages_of(job->id());
            std::unordered_map<StageId, std::shared_ptr<Stage>> by_id;
            bool running = false;
            int job_cuda = -1;   // (where the job runs now: its later stages' inputs will be there)
            for (const auto& stage : stages) {
                if (!stage) continue;
                by_id.emplace(stage->id(), stage);
                if (stage->state() != StageState::Running) continue;
                running = true;
                if (const auto [plan, cuda] = stage->committed_resource_plan(); plan && cuda >= 0) job_cuda = cuda;
            }
            // (what was asked ahead is kept through the pass between two of the job's stages, when none runs:
            //  the chain's builds are what the stages after them are planned from)
            for (const auto& stage : stages)
                if (stage && stage->state() == StageState::Pending && plan_asked_.count(stage->id())) {
                    pooled.insert(stage->id());
                    if (asked_ahead_.count(stage->id())) candidates.insert(stage->id());
                }
            if (!running) continue;
            for (const auto& stage : stages) {
                if (!stage || stage->state() != StageState::Pending || stage->inputs().empty()) continue;
                // (a tag stage is never planned: it commits its seat's plan)
                if (stage->sched_class() == SchedulingClass::Train || stage->sched_class() == SchedulingClass::Tag)
                    continue;
                // (asked ahead before: nothing of it is worked out again; a cohort's candidate is offered)
                // (its cards are still asked: one that refused the job then, was offline, or whose build ended
                //  ahead of the job's preparation is asked now; a card asked already costs a lookup)
                // (one planned from a producer not placed then, all of whose producers are placed now: worked
                //  out once more, from the cards they were placed on, which a cohort's key depends on)
                // (Only a cohort's candidate: a stage's own cards were asked already and are not asked twice.
                //  What was remembered stays until the new is worked out: `offer_remembered` offers it if it is not.)
                const auto asked_before = asked_ahead_.find(stage->id());
                const bool refresh = asked_before != asked_ahead_.end() && asked_before->second.cohort &&
                    asked_before->second.chained &&
                    std::ranges::all_of(stage->inputs(), [&](const auto& ref) {
                        const auto producer = by_id.find(ref.producer_stage_id);
                        return producer != by_id.end() && (producer->second->state() == StageState::Running ||
                                                           producer->second->state() == StageState::Done);
                    });
                const auto offer_remembered = [&] {
                    if (!refresh) return;
                    // (still the forecast it was: its producers' cards could not be read this pass)
                    cohort_forecasts.push_back({stage, asked_before->second.inputs, job->pinned_gpu(),
                                                asked_before->second.chained_inputs});
                    candidates.insert(stage->id());   // (so the pass's end keeps what is remembered)
                };
                if (const auto asked = asked_before; asked != asked_ahead_.end() && !refresh) {
                    if (asked->second.cohort)
                        cohort_forecasts.push_back({stage, asked->second.inputs, job->pinned_gpu(),
                                                    asked->second.chained_inputs});
                    for (auto queued = ask(stage, job, PlanTaskClass::Ahead, &asked->second.inputs, true); queued; --queued)
                        plan::count_ahead(stage->op_tag(), "asked");
                    continue;
                }
                // Every producer running or done, each input the retained tensor when it is published and
                // its producer's planned output otherwise.
                std::vector<torch::Tensor> inputs;
                try { inputs = stage->retained_inputs(bus_); } catch (...) { offer_remembered(); continue; }
                bool eligible = inputs.size() == stage->inputs().size(), phantoms = false, chained = false;
                std::vector<bool> chained_inputs(inputs.size(), false);
                // (No rule on its control dependencies: a stage's own host preparation, GenerateStageStoragePrep,
                // is itself held until the stage's producers are done, declare_after_target, so "every
                // preparation done" is never true ahead: builds 2 and 3 of 12-18 asked no MOSS, Anima, H3
                // or LTX stage at all. A planner that needs what that preparation publishes says so,
                // PlannedBeforePreparation: `not_prepared`, quiet, and the stage is planned when ready, as
                // always. A planner that needs only what earlier jobs left prepared, a VAE's or an
                // encoder's cached source, is planned ahead: the decode and finalize stages.)
                std::string_view unavailable;
                for (std::size_t index = 0; eligible && index < inputs.size(); ++index) {
                    const auto& ref = stage->inputs()[index];
                    const auto producer = by_id.find(ref.producer_stage_id);
                    if (producer == by_id.end()) { eligible = false; break; }
                    const auto state = producer->second->state();
                    if (state == StageState::Pending || state == StageState::Ready) {
                        // (not placed yet: what its own build, made ahead or just now, planned for the slot)
                        std::string_view why;
                        const auto planned = planned_output_of(*producer->second, ref.slot, job_cuda, why);
                        // (a picture's place is host memory; a device output's card must be known)
                        if (!planned || (!planned->first.host && planned->second < 0)) {
                            // (said once a stage and reason, GET /plan ahead: where a job's chain stops)
                            if (!planned && why != "producer_not_planned") {
                                if (ahead_chain_noted_.size() >= 4096) ahead_chain_noted_.clear();
                                if (ahead_chain_noted_.insert(stage->id() + "|" + std::string(why)).second)
                                    plan::count_ahead(stage->op_tag(), why);
                            }
                            eligible = false;
                            break;
                        }
                        try {
                            inputs[index] = fb::phantom_input(planned->first, planned->first.host ? torch::Device(torch::kCPU)
                                : torch::Device(torch::kCUDA, static_cast<c10::DeviceIndex>(planned->second)));
                        } catch (const std::exception&) { eligible = false; break; }
                        phantoms = chained = true;
                        chained_inputs[index] = true;
                        continue;
                    }
                    if (state != StageState::Running && state != StageState::Done) { eligible = false; break; }
                    if (inputs[index].defined() || bus_.published(ref.producer_stage_id, ref.slot)) continue;
                    const auto [plan, cuda] = producer->second->committed_resource_plan();
                    if (!plan || cuda < 0) { unavailable = "producer_not_placed"; continue; }
                    const auto planned = std::ranges::find(plan->outputs, ref.slot, &PlannedOutput::slot);
                    if (planned == plan->outputs.end()) { unavailable = "producer_outputs_undeclared"; continue; }
                    // (on the producer's card: where the real input will be, so its arrival decides the
                    // layout the stage reads exactly as it will for the real one, fb::input_layout)
                    inputs[index] = fb::phantom_input(*planned, planned->host ? torch::Device(torch::kCPU)
                        : torch::Device(torch::kCUDA, static_cast<c10::DeviceIndex>(cuda)));
                    phantoms = true;
                }
                if (!eligible) { offer_remembered(); continue; }
                candidates.insert(stage->id());
                if (!unavailable.empty()) {
                    offer_remembered();
                    // (said once per stage: the stage is asked when it is ready, as it always was; not of one
                    //  asked already down its job's chain)
                    if (!plan_asked_.count(stage->id()) && ahead_unavailable_noted_.insert(stage->id()).second)
                        plan::count_ahead(stage->op_tag(), unavailable);
                    continue;
                }
                // (a stage whose job has just left the queue is no candidate: nothing here may end the pass)
                bool cohort = false;
                try { cohort = sdxl_denoise_fusion_candidate(stage); } catch (const std::exception&) {}
                // (one worked out again that fuses no longer is offered no more: remembered as no candidate)
                if (cohort) cohort_forecasts.push_back({stage, inputs, job->pinned_gpu(), chained_inputs});
                // (every input published already: the stage is ready by the next pass, and asked there)
                if (!phantoms) continue;
                // (remembered as likenesses, none a tensor of the bus)
                try {
                    AskedAhead remembered;
                    remembered.cohort = cohort;
                    remembered.chained = chained;
                    remembered.chained_inputs = chained_inputs;
                    for (const auto& input : inputs) remembered.inputs.push_back(fb::likeness(input));
                    asked_ahead_.insert_or_assign(stage->id(), std::move(remembered));
                } catch (const std::exception&) {}
                pooled.insert(stage->id());
                // (one "asked" a card, as "built" and the outcomes after it are counted)
                for (auto asked = ask(stage, job, PlanTaskClass::Ahead, &inputs, true); asked; --asked)
                    plan::count_ahead(stage->op_tag(), "asked");
            }
        }
        std::erase_if(ahead_unavailable_noted_, [&](const StageId& id) { return !candidates.count(id); });
        std::erase_if(asked_ahead_, [&](const auto& entry) { return !candidates.count(entry.first); });
        // THE COHORT IS PLANNED WHILE ITS MEMBERS' PRODUCERS RUN (plan 2.5c). A cohort's composite exists only
        // from the pass that forms it, so its plan could never be built before that pass: the first cohort of
        // every key missed, was built by a worker for nobody, and narrowed to single jobs meanwhile (12-18:
        // of 6 hires cohorts 1 was placed as one; round44: 4 of 4 narrowed, their members all ready in one
        // pass, no barrier). The stages that will fuse are known here, pending, with the inputs each will
        // get: every cohort among them is asked now, on each card that batches, at every width.
        if (cohort_forecasts.size() >= 2) {
            if (cohort_pairs_fusing_.size() >= 4096) cohort_pairs_fusing_.clear();
            const auto* dispatcher = dispatcher_for_generate();
            // (a pair is compared once a pass, whichever of the two leads; one that fuses, once for good)
            std::unordered_map<std::string, bool> compared;
            const auto fuses = [&](const CohortForecast& left, const CohortForecast& right) {
                StageId a = left.stage->id(), b = right.stage->id();
                if (b < a) std::swap(a, b);
                auto pair = a + "|" + b;
                if (cohort_pairs_fusing_.count(pair)) return true;
                if (const auto known = compared.find(pair); known != compared.end()) return known->second;
                // (a pair found apart is compared again a tenth of a second on: a peer whose prompt was not
                //  encoded yet may fuse then)
                const auto now = std::chrono::steady_clock::now();
                if (const auto apart = cohort_pairs_apart_.find(pair); apart != cohort_pairs_apart_.end() && now < apart->second) {
                    compared.emplace(std::move(pair), false);
                    return false;
                }
                bool result = false;
                try { result = sdxl_denoise_fusion_compatible(left.stage, right.stage); } catch (const std::exception&) {}
                if (result) { cohort_pairs_fusing_.insert(pair); cohort_pairs_apart_.erase(pair); }
                else {
                    // (grown: the pairs due again are dropped, compared afresh if they are still here)
                    if (cohort_pairs_apart_.size() >= 4096)
                        std::erase_if(cohort_pairs_apart_, [&](const auto& entry) { return entry.second <= now; });
                    if (cohort_pairs_apart_.size() >= 4096) cohort_pairs_apart_.clear();
                    cohort_pairs_apart_[pair] = now + std::chrono::milliseconds(100);
                }
                compared.emplace(std::move(pair), result);
                return result;
            };
            // (a cohort's plan is keyed by its structure and width, never by who its members are: one set
            //  of the stages that fuse is asked at each width, led by the first of them, and a stage already
            //  in a set asked this pass leads none of its own)
            std::unordered_set<StageId> in_a_set;
            for (std::size_t first = 0; dispatcher && first < cohort_forecasts.size(); ++first) {
                const auto& leader = cohort_forecasts[first];
                if (in_a_set.count(leader.stage->id())) continue;
                std::vector<const CohortForecast*> peers;
                for (std::size_t other = first + 1; other < cohort_forecasts.size(); ++other)
                    if (!in_a_set.count(cohort_forecasts[other].stage->id()) && fuses(leader, cohort_forecasts[other]))
                        peers.push_back(&cohort_forecasts[other]);
                if (peers.empty()) continue;
                std::set<int> cards;
                for (std::size_t lane_index = 0; lane_index < runners_.size(); ++lane_index) {
                    const int lane = static_cast<int>(lane_index);
                    if (!gpu_stage_allowed(lane, *leader.stage) || (leader.pin && *leader.pin != lane)) continue;
                    const auto gpu_cfg = dispatcher->gpu_config(lane);
                    auto& card = Gpus::instance().lane(lane).card();
                    // (no wider than the card's lanes: one job a lane, as the pass that forms it trims it; and
                    //  not on a card a member ran out of memory on, which that pass passes over)
                    const auto width = std::min<std::size_t>(
                        static_cast<std::size_t>(std::max(0, eff_batch_max(gpu_cfg, dispatcher->defaults()))),
                        card.lane_indices().size());
                    if (width <= 1 || eff_batch_window_ms(gpu_cfg, dispatcher->defaults()) <= 0) continue;
                    if (card.power_status() != Gpu::Power::Online || cards.count(card.cuda_index())) continue;
                    if (leader.stage->oom_devices().count(card.cuda_index())) continue;
                    std::vector<std::shared_ptr<Stage>> members{leader.stage};
                    // WHERE A CHAINED MEMBER'S INPUTS ARRIVE FROM is not known until its producer is placed, and
                    // is part of the cohort's key. Forecast: from this card, the cohort's own (test 12: the
                    // likeness stood on the card its producer's plan happened to be recorded for, the build
                    // ahead answered a key the cohort never asked, and the correction, possible only from the
                    // producer's placement on, came 180 ms before the cohort formed with 500 ms to build).
                    // A member whose producer is then placed on another card is asked again from there (so a
                    // cohort on another card than its members' jobs run on is built ahead only from the
                    // producers' placement on: a stated gap). Only the inputs chained, each by itself.
                    const torch::Device here(torch::kCUDA, static_cast<c10::DeviceIndex>(card.cuda_index()));
                    const auto arriving = [&](const CohortForecast& member) {
                        auto inputs = member.inputs;
                        for (std::size_t i = 0; i < inputs.size() && i < member.chained.size(); ++i)
                            if (member.chained[i] && inputs[i].defined() && inputs[i].is_cuda())
                                inputs[i] = fb::likeness_on(inputs[i], here);
                        return inputs;
                    };
                    std::vector<std::vector<torch::Tensor>> member_inputs;
                    try {
                        member_inputs.push_back(arriving(leader));
                        for (const auto* peer : peers) {
                            if (members.size() >= width) break;
                            if (gpu_stage_allowed(lane, *peer->stage) && (!peer->pin || *peer->pin == lane) &&
                                !peer->stage->oom_devices().count(card.cuda_index())) {
                                members.push_back(peer->stage);
                                member_inputs.push_back(arriving(*peer));
                            }
                        }
                    } catch (const std::exception&) {
                        // (nothing here may end the pass; counted, GET /plan ahead)
                        try { plan::count_ahead("sdxl_cohort", "failed"); } catch (...) {}
                        continue;
                    }
                    if (members.size() < 2) continue;   // (another lane of the card may take more of them)
                    cards.insert(card.cuda_index());
                    // (in a set only once a card was asked for it: one no card takes may lead its own)
                    for (const auto& member : members) in_a_set.insert(member->id());
                    plan_cohort_ahead(members, lane, member_inputs, true);
                }
            }
        }
    }
    std::erase_if(plan_asked_, [&](const auto& entry) { return !pooled.count(entry.first); });

    // Enough threads to replay a few stages on every card at once, and no
    // more: each thread that has planned on a card keeps that card's library
    // handles for as long as it lives.
    const auto limit = std::max<std::size_t>(2, std::min<std::size_t>(
        std::thread::hardware_concurrency(), 4 * gpus.card_count()));
    std::unique_lock lock(plan_mu_);
    plan_limit_ = limit;
    std::erase_if(plan_builds_, [&](const auto& entry) {
        return !entry.second.outstanding && !pooled.count(entry.first);
    });
    std::vector<StageId> queued;
    auto available = plan_idle_;
    for (std::size_t index = 0; index < tasks.size(); ++index) {
        auto& task = tasks[index];
        const auto id = task.stage->id();
        // A replay never waits for a thread while one may still be started.
        if (waited_for_queued_locked() >= available && plan_threads_ < limit) {
            if (start_plan_worker_locked(limit)) {
                ++available;
            } else {
                if (!plan_threads_) {
                    // Nobody would ever replay these. Forgotten, so the next
                    // pass asks again; until then the stage waits (placement
                    // reads only built plans: plan_built).
                    for (std::size_t rest = index; rest < tasks.size(); ++rest)
                        plan_asked_[tasks[rest].stage->id()].erase(
                            gpus.lane(tasks[rest].lane).card().cuda_index());
                    break;
                }
            }
        }
        auto& build = plan_builds_[id];
        const int task_cuda = gpus.lane(task.lane).card().cuda_index();
        task.id = ++plan_task_serial_;
        // (a replay of this stage still out on the card, asked for before the
        // card was last offline, is replaced: it counts for nothing now, and
        // is not counted twice)
        if (!build.task_of.count(task_cuda)) ++build.outstanding;
        build.task_of[task_cuda] = task.id;
        build.cards[task_cuda] = false;
        // (a replay made ahead takes seconds and nothing is waiting for it:
        // this pass does not give it the moment below)
        if (task.klass == PlanTaskClass::Placement) queued.push_back(id);
        const auto klass = task.klass;
        plan_queue(klass).push_back(std::move(task));
    }
    // A background replay still queued whose card now takes the job: placement waits for it from this pass
    // (waits_for), so it is an ordinary replay now, in the ordinary queue, its throw counted as any.
    std::erase_if(plan_queue(PlanTaskClass::Background), [&](PlanTask& task) {
        const auto found = accepting.find(task.stage->id());
        if (found == accepting.end() || !found->second.count(gpus.lane(task.lane).card().cuda_index())) return false;
        task.klass = PlanTaskClass::Placement;
        queued.push_back(task.stage->id());
        plan_queue(PlanTaskClass::Placement).push_back(std::move(task));
        return true;
    });
    // The same for a replay made ahead (a training segment's) still queued when its stage became ready:
    // placement waits for it now, and as an Ahead task it would start only behind every ordinary replay and
    // never on the last free thread (audit 2.4-1 F6). (A build from phantoms is no stage's plan: dropped
    // above, never promoted.)
    std::erase_if(plan_queue(PlanTaskClass::Ahead), [&](PlanTask& task) {
        // (nor a cohort's composite made ahead: it is no job's stage, and placement waits for none of it)
        if (task.forecast || !task.detached.empty() || !task.stage || task.stage->state() != StageState::Ready)
            return false;
        const auto found = accepting.find(task.stage->id());
        if (found == accepting.end() || !found->second.count(gpus.lane(task.lane).card().cuda_index())) return false;
        task.klass = PlanTaskClass::Placement;
        queued.push_back(task.stage->id());
        plan_queue(PlanTaskClass::Placement).push_back(std::move(task));
        return true;
    });
    for (const auto& [id, cuda] : taken_up)
        if (const auto found = plan_builds_.find(id); found != plan_builds_.end())
            found->second.ahead_failed.erase(cuda);
    for (const auto& [id, cuda] : waiting_taken_up)
        if (const auto found = plan_builds_.find(id); found != plan_builds_.end())
            found->second.ahead_again_at.erase(cuda);
    for (const auto& [id, cuda] : background_taken_up)
        if (const auto found = plan_builds_.find(id); found != plan_builds_.end()) {
            found->second.background_failed.erase(cuda);
            found->second.rebuilds.erase(cuda);   // (its background rebuilds are not counted against it)
        }
    // (a composite's build queued by placement, build_detached, waits for a worker no task above started)
    // (a replay never waits for a thread while one may still be started: the promoted ones too)
    while (waited_for_queued_locked() > available && plan_threads_ < limit && start_plan_worker_locked(limit))
        ++available;
    // (not for tasks the gate holds now: such a worker would only wait out its idle time)
    const bool queued_any = std::ranges::any_of(plan_queues_, [](const auto& queue) { return !queue.empty(); });
    if (runnable_locked() && plan_idle_ == 0 && plan_threads_ < limit)
        (void)start_plan_worker_locked(limit);
    if (!tasks.empty() || queued_any) plan_cv_.notify_all();
    // What placement waits for: a stage's replays on the cards that take it now (a card that refuses it is
    // replayed in the background, `refusing`, and read whenever its plan is there).
    const auto waits_for = [&](const StageId& id, const PlanBuild& build) {
        const auto refused = refusing.find(id);
        const auto counts = [&](int cuda) { return refused == refusing.end() || !refused->second.count(cuda); };
        for (const auto& [cuda, finished] : build.cards)
            if (!finished && counts(cuda)) return true;
        return std::ranges::any_of(build.again, counts);
    };
    if (!queued.empty()) {
        plan_done_cv_.wait_for(lock, kPlanReplayGrace, [&] {
            return std::ranges::none_of(queued, [&](const auto& id) {
                const auto found = plan_builds_.find(id);
                return found != plan_builds_.end() && waits_for(id, found->second);
            });
        });
    }
    bool again = false;
    for (auto& [id, build] : plan_builds_) {
        // (a card back to take it, waited for or built: a later hold is said again. Not a refusing card's
        // background replay, which a rebuild can make and unmake from pass to pass.)
        {
            const auto refused = refusing.find(id);
            if (std::ranges::any_of(build.cards, [&](const auto& entry) {
                    return refused == refusing.end() || !refused->second.count(entry.first);
                }))
                build.held_for_refusing_noted = false;
        }
        if (!waits_for(id, build)) {
            // Every replay of the stage has ended. It is placed on the cards
            // that were replayed; with every card given up it has none.
            if (build.given_up.empty()) continue;
            // (failed only with no card left at all: a card whose background replay threw is asked again,
            // as an ordinary replay, once it takes the job, so it counts while the stage may still go there:
            // reached this pass, or passed over only for a moment. One out of reach -- offline, out of memory
            // for the stage, not allowed it -- does not hold the stage up.)
            const auto may_take = [&](int cuda) {
                if (unfinished.count(id)) return true;
                for (const auto* seen : {&accepting, &refusing, &passing})
                    if (const auto found = seen->find(id); found != seen->end() && found->second.count(cuda)) return true;
                return false;
            };
            if (build.cards.empty() && std::ranges::none_of(build.background_failed, may_take)) {
                status.failed.emplace(id, build.error);
            } else {
                // (held only for cards that refuse the job now and whose background replays threw: said once,
                // so the stage's wait is not silent)
                // (not on a pass whose ask did not reach every card: what holds it is not known then)
                if (build.cards.empty() && !unfinished.count(id)
                    && !std::exchange(build.held_for_refusing_noted, true)) {
                    std::string refusing_cards, defragging_cards, accepting_cards;
                    const auto in = [&](const auto& seen, int cuda) {
                        const auto found = seen.find(id);
                        return found != seen.end() && found->second.count(cuda) > 0;
                    };
                    // (accepting: turned to take it this pass, asked again as an ordinary replay)
                    for (const int cuda : build.background_failed) {
                        std::string* list = in(passing, cuda) ? &defragging_cards
                                          : in(refusing, cuda) ? &refusing_cards
                                          : in(accepting, cuda) ? &accepting_cards : nullptr;
                        if (list) *list += (list->empty() ? "" : ",") + std::to_string(cuda);
                    }
                    spdlog::warn("[plan] stage={}: every card that takes it now is given up ({}); it waits for cards "
                                 "whose background replays threw: refusing it now cuda [{}], defragging cuda [{}], "
                                 "taking it again cuda [{}]",
                                 id, build.error.message, refusing_cards, defragging_cards, accepting_cards);
                }
                status.given_up.emplace(id, build.given_up);
            }
            continue;
        }
        // A replay that threw is asked again by the next pass, and the stage
        // is not placed without it. With none of its replays still running,
        // nothing else would bring that pass about.
        if (build.outstanding) build.wake_on_done = true;
        else again = true;
        status.building.insert(id);
    }
    lock.unlock();
    if (again) wake();
    return status;
}

bool SchedulerDriver::may_run_locked(PlanTaskClass klass) const {
    if (klass <= PlanTaskClass::Placement) return true;
    // (one probe at a time: its trace is CPU beside its own job's host thread, REQUIREMENTS 30)
    if (klass == PlanTaskClass::Probe && probes_running_) return false;
    // (every busy worker counts, whatever it runs, the one asking being idle: one more busy still leaves a
    // thread under the limit for a replay placement waits for)
    return plan_threads_ - plan_idle_ + 1 < plan_limit_;
}

std::optional<SchedulerDriver::PlanTaskClass> SchedulerDriver::runnable_locked() const {
    for (std::size_t index = 0; index < kPlanTaskClasses; ++index) {
        const auto klass = static_cast<PlanTaskClass>(index);
        if (!plan_queues_[index].empty() && may_run_locked(klass)) return klass;
    }
    return std::nullopt;
}

void SchedulerDriver::submit_plan_group(std::shared_ptr<plan::PlanTaskGroup> group, std::size_t helpers) {
    if (!group || !helpers) return;
    bool idle = false;
    {
        std::lock_guard lock(plan_mu_);
        if (plan_stop_) return;   // (its asker runs every task itself)
        for (std::size_t helper = 0; helper < helpers; ++helper) {
            PlanTask task;
            task.klass = PlanTaskClass::Fanout;
            task.group = group;
            plan_queue(PlanTaskClass::Fanout).push_back(std::move(task));
        }
        idle = plan_idle_ > 0;
    }
    plan_cv_.notify_all();
    // (only the tick starts workers: with none idle it is asked for a pass, which starts one for each task
    // a build waits for while the limit allows. The asker has begun on its group meanwhile; a worker that
    // comes to a group with nothing left to start drops it.)
    if (!idle) wake();
}

void SchedulerDriver::retire_plan_group(const std::shared_ptr<plan::PlanTaskGroup>& group) {
    std::deque<PlanTask> dropped;   // (let go outside the lock)
    std::lock_guard lock(plan_mu_);
    auto& queue = plan_queue(PlanTaskClass::Fanout);
    for (auto task = queue.begin(); task != queue.end();) {
        if (task->group == group) {
            dropped.push_back(std::move(*task));
            task = queue.erase(task);
        } else {
            ++task;
        }
    }
}

bool SchedulerDriver::start_plan_worker_locked(std::size_t limit) {
    if (plan_threads_ >= limit) return false;
    try {
        plan_workers_.start([this] { plan_worker(); });
        ++plan_threads_;
        return true;
    } catch (const std::exception& error) {
        spdlog::error("scheduler: cannot start a plan worker ({}); {} alive", error.what(), plan_threads_);
        return false;
    }
}

std::string SchedulerDriver::composite_key(const Stage& composite, int cuda, std::size_t width) {
    return composite.op_tag() + "@" + std::to_string(cuda) + "x" + std::to_string(width);
}

std::optional<std::pair<PlannedOutput, int>> SchedulerDriver::planned_output_of(const Stage& producer, int slot,
                                                                                int first_cuda,
                                                                                std::string_view& why) {
    // (a picture in host memory is the stage's to say, with no plan)
    if (auto declared = producer.declared_output(slot)) return std::pair{std::move(*declared), first_cuda};
    why = "producer_not_planned";
    // (of the plan placement takes when the card has room, recorded by the build of it that ended last on a
    //  card: the SDXL encode's untiled plan publishes its latent row-major where its tiled one publishes it
    //  channels-last, so "what all its plans agree on" is nothing. A forecast that turns out another
    //  alternative is a miss, counted, never a plan run on other sizes.)
    std::lock_guard lock(plan_mu_);
    const auto build = plan_builds_.find(producer.id());
    if (build == plan_builds_.end() || build->second.planned_outputs.empty()) return std::nullopt;
    why = "producer_outputs_undeclared";
    const auto& by_card = build->second.planned_outputs;
    // (on the job's card if a build of it there declares the slot, else on the lowest card whose build does)
    std::optional<std::pair<PlannedOutput, int>> found;
    for (const auto& [cuda, outputs] : by_card) {
        if (cuda != first_cuda && found && found->second < cuda) continue;
        const auto declared = std::ranges::find(outputs, slot, &PlannedOutput::slot);
        if (declared == outputs.end()) continue;
        found = std::pair{*declared, cuda};
        if (cuda == first_cuda) break;
    }
    return found;
}

void SchedulerDriver::plan_cohort_ahead(const std::vector<std::shared_ptr<Stage>>& stages, int lane,
                                        const std::vector<std::vector<torch::Tensor>>& member_inputs, bool forecast) {
    if (stages.size() < 2 || lane < 0 || member_inputs.empty()) return;
    const auto& first_inputs = member_inputs.front();
    const int cuda = Gpus::instance().lane(lane).card().cuda_index();
    // Each member's inputs: its own where it is ready, else what the asker forecast for it, else the first
    // member's (the fusion rules give every member the first's sizes; the only source there is for a peer
    // the asker knows nothing of, and its card then a guess). WHERE each arrives from is part of the key (a
    // latent encoded on the other card is copied across: test 10's cohort, one member's encode on cuda 1,
    // asked another key than the one built ahead from the leader's likeness for all three), so each member's
    // own is used, and the cards they arrive from are part of what was asked. Kept as likenesses (fb::
    // likeness: sizes, strides, offset, storage, element type, device; no latent held, here or in a queued
    // build), exact, so the key is the one the formed cohort asks.
    // (Nothing to plan from yet -- the first member's input not published -- is read again next pass: a
    //  lookup per member, no build.)
    std::vector<std::vector<torch::Tensor>> sources;
    std::vector<std::string> arrivals;
    try {
        for (std::size_t m = 0; m < stages.size(); ++m) {
            auto own = stages[m]->state() == StageState::Ready ? stages[m]->retained_inputs(bus_)
                                                                : std::vector<torch::Tensor>{};
            const auto whole = [&](const std::vector<torch::Tensor>& inputs) {
                return inputs.size() == first_inputs.size() &&
                    std::ranges::all_of(inputs, [](const torch::Tensor& input) { return input.defined(); });
            };
            if (!whole(own)) own = m < member_inputs.size() && whole(member_inputs[m]) ? member_inputs[m] : first_inputs;
            if (!whole(own)) return;
            std::string from;
            for (auto& input : own) {
                const auto device = input.device();
                from += device.is_cuda() ? std::to_string(device.index()) : std::string("h");
                input = fb::likeness(input);
            }
            arrivals.push_back(std::move(from));
            sources.push_back(std::move(own));
        }
    } catch (const std::exception&) {
        return;   // (a member no longer queued: nothing of a build made ahead may end the pass)
    }
    // (every width the pass that forms it may place: all of them, then one fewer each time a card refuses)
    for (auto width = stages.size(); width >= 2; --width) {
        std::vector<std::shared_ptr<Stage>> members(stages.begin(), stages.begin() + static_cast<std::ptrdiff_t>(width));
        // (its members in id order: every ready member's pass asks, each with itself first)
        // (and where each one's inputs arrive from: asked again when one turns out to arrive from another card)
        std::vector<std::string> ids;
        for (std::size_t m = 0; m < width; ++m) ids.push_back(members[m]->id() + "/" + arrivals[m]);
        std::ranges::sort(ids);
        std::string asked = (forecast ? "f" : "b") + std::to_string(cuda) + "@";
        for (const auto& id : ids) asked += ":" + id;
        const auto now = std::chrono::steady_clock::now();
        // (a cohort that could not be queued is tried again after this long, not at every pass)
        constexpr auto retry = std::chrono::milliseconds(50);
        constexpr auto never = std::chrono::steady_clock::time_point::max();
        {
            std::lock_guard lock(plan_mu_);
            if (plan_stop_) return;
            // (grown: the cohorts first asked a minute ago are done with, whatever came of them)
            if (cohort_ahead_asked_.size() >= 4096)
                std::erase_if(cohort_ahead_asked_, [&](const auto& entry) {
                    return now - entry.second.first >= std::chrono::minutes(1);
                });
            if (cohort_ahead_asked_.size() >= 4096) cohort_ahead_asked_.clear();
            const auto [entry, fresh] = cohort_ahead_asked_.try_emplace(asked, CohortAsked{now, never});
            if (!fresh && entry->second.next > now) continue;   // (once a cohort and card)
            entry->second.next = never;
        }
        // (what came of an ask, said when it is not what was said of this cohort last)
        const auto say = [&](const std::string& what, std::string_view outcome) {
            {
                std::lock_guard lock(plan_mu_);
                const auto entry = cohort_ahead_asked_.find(asked);
                if (entry == cohort_ahead_asked_.end() || entry->second.said == outcome) return;
                entry->second.said = outcome;
            }
            spdlog::info("[plan-build] cohort ahead ({}) cuda={} {}: {}", forecast ? "its members pending" : "at its barrier",
                         cuda, what, outcome);
        };
        const auto again = [&](std::chrono::milliseconds after) {
            std::lock_guard lock(plan_mu_);
            if (const auto entry = cohort_ahead_asked_.find(asked); entry != cohort_ahead_asked_.end())
                entry->second.next = now + after;
        };
        try {
            // (a composite reads its members' requests and conditioning, which a peer has from its text
            //  stage on; it changes none of them)
            const auto composite = make_sdxl_denoise_composite(members, std::vector<std::uint64_t>(width, 0));
            std::vector<torch::Tensor> inputs;
            for (std::size_t m = 0; m < width; ++m) inputs.insert(inputs.end(), sources[m].begin(), sources[m].end());
            // (its key being built for another cohort: asked again shortly. Refused, the key given up until a
            //  cohort reads it -- this card has a lane and planning runs, or the pass had ended above: asked
            //  again after a second, by when one may have)
            const auto composite_id = composite->id();
            switch (build_detached(composite, std::move(inputs), cuda, std::move(members), &asked)) {
                case DetachedAsk::Queued: say(composite_id, "queued"); break;
                case DetachedAsk::Busy: say(composite_id, "its key is being built"); again(retry); break;
                case DetachedAsk::Refused: say(composite_id, "its key is given up until read"); again(std::chrono::seconds(1)); break;
            }
        } catch (const SdxlCohortUnavailable& unavailable) {
            // (a peer whose conditioning is not published yet)
            say("width " + std::to_string(width) + " led by " + stages.front()->id(), unavailable.what());
            again(retry);
        } catch (const std::exception& error) {
            // (nothing of a build made ahead may end the pass: said once, this cohort is not asked again)
            spdlog::warn("[plan-build] cohort ahead could not be asked: {}", error.what());
            try { plan::count_ahead("sdxl_cohort", "failed"); } catch (...) {}
        }
    }
}

SchedulerDriver::DetachedAsk SchedulerDriver::build_detached(
    std::shared_ptr<Stage> composite, std::vector<torch::Tensor> inputs, int cuda,
    std::vector<std::shared_ptr<Stage>> members, const std::string* ahead_of) {
    const bool ahead = ahead_of != nullptr;
    int lane = -1;
    for (std::size_t index = 0; index < runners_.size() && lane < 0; ++index)
        if (Gpus::instance().lane(static_cast<int>(index)).card().cuda_index() == cuda) lane = static_cast<int>(index);
    if (lane < 0 || !composite) return DetachedAsk::Refused;
    auto key = composite_key(*composite, cuda, members.size());
    // (both let go outside the lock, whichever way this ends: a task not queued holds the inputs)
    PlanTask superseded, task;
    bool took_place = false;
    {
        std::lock_guard lock(plan_mu_);
        if (plan_stop_) return DetachedAsk::Refused;
        // (none past the row's limit until it is read)
        if (const auto misses = composite_misses_.find(key);
            misses != composite_misses_.end() && misses->second >= kPlanReplayAttempts) return DetachedAsk::Refused;
        task.stage = std::move(composite);
        task.lane = lane;
        task.inputs = std::move(inputs);
        task.members = std::move(members);
        task.cohort_ahead = ahead;
        if (ahead) task.cohort_asked = *ahead_of;
        // (one made ahead waits behind every build a placement waits for)
        task.klass = ahead ? PlanTaskClass::Ahead : PlanTaskClass::Placement;
        // (one build per composite key at a time)
        if (const auto building = detached_builds_.find(key); building != detached_builds_.end()) {
            if (ahead) return DetachedAsk::Busy;
            // (the cohort formed while its build made ahead still waits in the Ahead class: the build is the
            //  formed cohort's from here, of its own members and inputs, in the class placement waits for.
            //  One already running is left to end.)
            auto& waiting = plan_queue(PlanTaskClass::Ahead);
            const auto found = std::ranges::find_if(waiting, [&](const PlanTask& queued) {
                return queued.id == building->second.task && queued.detached == key;
            });
            if (found == waiting.end()) return DetachedAsk::Busy;
            task.id = found->id;   // (detached_builds_ names it)
            task.detached = std::move(key);
            // (queued before the other is taken out: a failure here leaves the key's build as it was)
            plan_queue(task.klass).push_back(std::move(task));
            superseded = std::move(*found);
            waiting.erase(found);
            took_place = true;
            try { plan::count_ahead("sdxl_cohort", "superseded"); } catch (...) {}
        } else {
            const auto id = ++plan_task_serial_;
            task.id = id;
            task.detached = key;
            plan_queue(task.klass).push_back(std::move(task));
            detached_builds_.emplace(std::move(key), DetachedBuild{cuda, id});
            // (counted before a worker can count what came of it)
            if (ahead) try { plan::count_ahead("sdxl_cohort", "asked"); } catch (...) {}
        }
    }
    if (took_place) superseded = {};
    plan_cv_.notify_one();
    wake();   // (the tick starts a worker when none is idle)
    return DetachedAsk::Queued;
}

void SchedulerDriver::read_detached(const std::string& key) {
    std::lock_guard lock(plan_mu_);
    // (the answers a build made ahead left, and no ordinary build of the key since: the cohort formed and
    //  read them)
    if (cohort_ahead_built_.erase(key)) try { plan::count_ahead("sdxl_cohort", "hit"); } catch (...) {}
    composite_misses_.erase(key);
    composite_given_up_.erase(key);
}

void SchedulerDriver::adopt_composite_books(const Stage& composite, std::size_t width) {
    std::vector<std::pair<int, std::shared_ptr<const PlanBook>>> books;
    {
        std::lock_guard lock(plan_mu_);   // (a leaf: the books given after it)
        for (const auto* card : Gpus::instance().all())
            if (const auto book = composite_books_.find(composite_key(composite, card->cuda_index(), width));
                book != composite_books_.end())
                books.emplace_back(card->cuda_index(), book->second);
    }
    for (auto& [cuda, book] : books) composite.adopt_plan_book(cuda, std::move(book));
}

void SchedulerDriver::read_plan(const StageId& stage, int cuda_index) {
    std::lock_guard lock(plan_mu_);
    if (const auto found = plan_builds_.find(stage); found != plan_builds_.end())
        found->second.rebuilds.erase(cuda_index);
}

void SchedulerDriver::plan_worker() {
    std::unique_lock lock(plan_mu_);
    for (;;) {
        ++plan_idle_;
        // (idle again, one busy fewer: a task the gate held may start now. This worker asks itself below; a
        // peer is woken for any more, and asks once this one has taken its own.)
        if (runnable_locked()) plan_cv_.notify_one();
        const bool work = plan_cv_.wait_for(lock, kPlanWorkerIdle,
            [this] { return plan_stop_ || runnable_locked(); });
        // (asked while this worker still counts itself idle, as the wait's predicate asked: may_run_locked.
        // Asked after, one more counted busy, a class after Placement the predicate allowed was refused, and
        // the worker ended with its task queued: audit 2.4-1 F2.)
        const auto klass = plan_stop_ || !work ? std::nullopt : runnable_locked();
        --plan_idle_;
        if (!klass) {
            --plan_threads_;
            return;
        }
        // (the first class with a task that may start: one after Placement only when none before it waits, and
        // never on the last worker free for those; a worker finishing any task asks again itself)
        auto& from = plan_queue(*klass);
        auto task = std::move(from.front());
        from.pop_front();
        if (*klass == PlanTaskClass::Probe) ++probes_running_;
        // (more the gate allows: the next idle worker, so the wakes chain as wide as it allows)
        if (*klass > PlanTaskClass::Placement && runnable_locked()) plan_cv_.notify_one();
        lock.unlock();
        if (task.klass == PlanTaskClass::Fanout) {
            // A build's requests (plan::plan_each): this worker answers those not yet started, each under
            // its asker's context. Nothing to report: the asker waits on the group itself.
            const auto group = std::move(task.group);
            task = {};
            if (group) group->work(true);
            lock.lock();
            continue;
        }
        if (task.select || task.probe) {
            // COVERAGE PROBES (plan 2.4 C), both Probe-class tasks, one running at a time. Only for a stage
            // still live in a live job, on a card still answering, with no training segment capturing (a
            // trace holds the driver for its operator plans, as a background replay does).
            auto& card = Gpus::instance().lane(task.lane).card();
            const int probe_cuda = card.cuda_index();
            const auto probe_op = task.stage->op_tag();
            const auto stage_id = task.stage->id();
            const auto owner = WorkQueue::instance().get_job_for_stage(stage_id);
            const auto state = task.stage->state();
            bool wanted = card.power_status() == Gpu::Power::Online && owner && !terminal_job(owner) &&
                          state != StageState::Failed && state != StageState::Cancelled &&
                          !captures_settling_.load(std::memory_order_relaxed);
            if (wanted) {
                std::lock_guard refused(plan_mu_);
                wanted = !probe_refused_.count(stage_id);
            }
            const auto id_of = [&](const std::string& first_key, const std::vector<std::int64_t>& sizes) {
                auto text = first_key + ";" + std::to_string(probe_cuda);
                for (const auto size : sizes) text += "," + std::to_string(size);
                return text;
            };
            if (task.select) {
                // The choice of a build's probes: the history's sizes of its keys a job would still be
                // traced at, most asked first. Here and not in the build that traced: that build is what
                // placement waits for.
                const auto& choice = *task.select;
                std::vector<PlanTask> chosen;
                // (nothing thrown here may end the worker or leave the count of running probes standing)
                if (wanted) try {
                    for (auto& [sizes, asked_shape] : plan::binding_history(choice.family, choice.op, choice.symbols)) {
                        if (chosen.size() >= kProbesPerBuild) break;
                        if (std::ranges::find(choice.built, sizes) != choice.built.end()) continue;
                        // (only what this job's own shape names: a history entry written when the family's
                        //  shape named more, Anima's steps, moves nothing else)
                        std::erase_if(asked_shape, [&](const auto& named) {
                            return std::ranges::none_of(choice.shape, [&](const auto& own) {
                                return own.first == named.first;
                            });
                        });
                        // (the job's own shape plans the job's own sizes: nothing to probe)
                        if (asked_shape.size() != choice.shape.size() || asked_shape == choice.shape) continue;
                        // (a size that ran, or is queued, takes none of the build's places: the sizes
                        //  after it in the history are reached)
                        {
                            const auto candidate = id_of(choice.keys.front(), sizes);
                            std::lock_guard known(plan_mu_);
                            if (probe_done_.count(candidate) || probe_queued_.count(candidate)) continue;
                        }
                        // (a key the planner does not ask at these sizes stays "uncovered" here: the probe
                        //  runs once and is then done, probe_done_)
                        const bool uncovered = std::ranges::any_of(choice.keys, [&](const std::string& key) {
                            return plan::would_trace(key, sizes);
                        });
                        if (!uncovered) continue;
                        auto probe = std::make_shared<plan::PlanProbe>();
                        probe->keys = choice.keys;
                        probe->symbols = choice.symbols;
                        probe->bindings = std::move(sizes);
                        probe->shape = std::move(asked_shape);
                        probe->own = choice.own;
                        PlanTask probing{task.stage, task.lane, task.inputs, PlanTaskClass::Probe};
                        probing.probe_id = id_of(choice.keys.front(), probe->bindings);
                        probing.probe = std::move(probe);
                        chosen.push_back(std::move(probing));
                    }
                } catch (const std::exception& error) {
                    spdlog::warn("[plan-build] probes of stage={} op={} could not be chosen: {}", stage_id, probe_op,
                                 error.what());
                } catch (...) {
                }
                const auto select_id = std::move(task.probe_id);
                std::vector<PlanTask> unqueued;   // (let go outside the lock)
                std::size_t queued_probes = 0;
                lock.lock();
                probe_queued_.erase(select_id);
                for (auto& probing : chosen) {
                    if (!plan_stop_ && !probe_done_.count(probing.probe_id) &&
                        probe_queued_.insert(probing.probe_id).second) {
                        probing.id = ++plan_task_serial_;
                        plan_queue(PlanTaskClass::Probe).push_back(std::move(probing));
                        ++queued_probes;
                    } else {
                        unqueued.push_back(std::move(probing));
                    }
                }
                lock.unlock();
                unqueued.clear();
                chosen.clear();
                task = {};
                try {
                    for (std::size_t probe = 0; probe < queued_probes; ++probe) plan::count_probe(probe_op, "queued");
                } catch (...) {
                }
                lock.lock();
                --probes_running_;
                continue;
            }
            // One probe: the stage planned at sizes other jobs of its keys have asked, if a job of those
            // sizes would still be traced.
            std::string outcome = "dropped";
            bool stage_refused = false, size_refused = false, unfinished = false;
            if (wanted) {
                const auto& probe = *task.probe;
                bool covered = false;
                try {
                    covered = std::ranges::none_of(probe.keys, [&](const std::string& key) {
                        return plan::would_trace(key, probe.bindings);
                    });
                } catch (...) {   // (not known to be covered: the probe's own build says)
                }
                if (covered) {
                    outcome = "covered";
                } else {
                    const auto started = std::chrono::steady_clock::now();
                    try {
                        const PlanWorkerScope worker;
                        // (a stage with inputs is planned from likenesses of them, fb::phantom_like: no
                        //  device memory, as a stage planned ahead of its inputs)
                        const PlanAheadScope from_phantoms(!task.inputs.empty());
                        (void)task.stage->resource_plans_for_inputs(card, task.inputs, &probe);
                        outcome = "traced";
                    } catch (const plan::PlanProbeRefused& why) {
                        // (the stage's planner cannot make probes: no more are asked of it; any other
                        //  reason is these sizes' alone: another key, another tier)
                        outcome = why.what();
                        // (`exact_tier` is one key's or one size's: counted with the sizes' refusals)
                        stage_refused = outcome == "no_explicit_planner" || outcome == "unknown_symbol" ||
                                        outcome == "not_plannable";
                        size_refused = !stage_refused;
                    } catch (const PlannedBeforePreparation&) {
                        outcome = "not_prepared";   // (its weights are not prepared yet: these sizes again later)
                        unfinished = true;
                    } catch (const AheadAllocationRefused&) {
                        outcome = "allocation_refused";
                        stage_refused = true;
                    } catch (const std::exception& error) {
                        // (said once: the stage's other probes are dropped)
                        outcome = "failed";
                        stage_refused = true;
                        spdlog::warn("[plan-build] probe stage={} op={} cuda={} failed, the stage is probed no "
                                     "more: {}", stage_id, probe_op, probe_cuda, error.what());
                    } catch (...) {
                        outcome = "failed";
                        stage_refused = true;
                    }
                    spdlog::debug("[plan-build] probe stage={} op={} cuda={} {} elapsed_ms={:.0f}", stage_id,
                                  probe_op, probe_cuda, outcome,
                                  std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - started).count());
                }
            }
            try { plan::count_probe(probe_op, outcome); } catch (...) {}
            const auto probe_id = std::move(task.probe_id);
            task = {};   // (the stage and its inputs let go outside the lock)
            lock.lock();
            --probes_running_;
            probe_queued_.erase(probe_id);
            if (outcome != "dropped" && !unfinished) {
                // (these sizes are not asked again of this key on this card; bounded: forgotten whole, each
                //  then asked once more and found covered)
                if (probe_done_.size() >= 8192) probe_done_.clear();
                probe_done_.insert(probe_id);
            }
            // (a stage whose planner plans none of the sizes it is sent, three in a row: its stored sizes
            //  are not the request's, or its key follows the size; it is probed no more)
            if (size_refused) {
                if (probe_misses_.size() >= 4096) probe_misses_.clear();
                if (++probe_misses_[stage_id] >= 3) stage_refused = true;
            } else if (outcome == "traced" || outcome == "covered") {
                probe_misses_.erase(stage_id);
            }
            if (stage_refused) {
                if (probe_refused_.size() >= 256) probe_refused_.clear();   // (as above)
                probe_refused_.insert(stage_id);
            }
            continue;
        }
        if (!task.detached.empty()) {
            // A composite's build (build_detached): its answers into the plan cache, its book kept for the
            // composites of its key, both read by the next placement pass. Only for members all still ready, on
            // a card still answering (as an ordinary replay's `wanted` below: on one that has stopped answering
            // it would never end).
            auto& card = Gpus::instance().lane(task.lane).card();
            const int cuda = card.cuda_index();
            // (one made ahead, plan_cohort_ahead: its peers are still on their way, Pending)
            const bool cohort_ahead = task.cohort_ahead;
            const bool wanted = card.power_status() == Gpu::Power::Online &&
                std::ranges::all_of(task.members, [cohort_ahead](const std::shared_ptr<Stage>& member) {
                    const auto owner = WorkQueue::instance().get_job_for_stage(member->id());
                    const auto state = member->state();
                    return (state == StageState::Ready || (cohort_ahead && state == StageState::Pending)) &&
                           owner && !terminal_job(owner);
                });
            std::shared_ptr<PlanBook> book;
            std::string_view ahead_outcome = "dropped";
            if (wanted) {
                const auto started = std::chrono::steady_clock::now();
                try {
                    const PlanWorkerScope worker;
                    // (likenesses among its inputs: no device memory, as a stage planned ahead of its inputs)
                    const PlanAheadScope from_likenesses(cohort_ahead);
                    // (a planner that returns none read a product not on the bus: nothing was built)
                    ahead_outcome = task.stage->resource_plans_for_inputs(card, task.inputs).empty() ? "no_plan"
                                                                                                       : "built";
                    // (kept for every composite of this key, whatever its members: never an unshared key's
                    // answer, which is its own cohort's trace only)
                    if (const auto built = task.stage->plan_book(cuda)) {
                        book = std::make_shared<PlanBook>();
                        for (const auto& [memo_key, answer] : built->answers)
                            if (!answer.unshared) book->answers.emplace(memo_key, answer);
                    }
                    // (built for a cohort that reads no shared answer: nothing the formed cohort can read)
                    if (cohort_ahead && ahead_outcome == "built" && (!book || book->answers.empty()))
                        ahead_outcome = "unshared";
                    const auto elapsed_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - started).count();
                    // (one made ahead that built nothing may be asked again: not news each time)
                    if (cohort_ahead && ahead_outcome != "built")
                        spdlog::debug("[plan-build] composite {} ahead: {} elapsed_ms={:.0f}", task.detached,
                                      ahead_outcome, elapsed_ms);
                    else
                    {
                        // (the keys it answered, as a missing plan names its own: plan::key_tag)
                        std::string keys;
                        if (book)
                            for (const auto& [memo_key, answer] : book->answers) keys += " " + plan::key_tag(memo_key);
                        spdlog::info("[plan-build] composite {}{} elapsed_ms={:.0f} keys:{}", task.detached,
                                     cohort_ahead ? " ahead" : "", elapsed_ms, keys.empty() ? " none shared" : keys);
                    }
                } catch (const PlannedBeforePreparation& early) {
                    ahead_outcome = "not_prepared";
                    if (!cohort_ahead) spdlog::warn("[plan-build] composite {} failed: {}", task.detached, early.what());
                } catch (const AheadAllocationRefused& refused) {
                    ahead_outcome = "allocation_refused";
                    if (!cohort_ahead) spdlog::warn("[plan-build] composite {} failed: {}", task.detached, refused.what());
                } catch (const std::exception& error) {
                    ahead_outcome = "failed";
                    spdlog::warn("[plan-build] composite {} failed: {}", task.detached, error.what());
                } catch (...) {
                    ahead_outcome = "failed";
                    spdlog::warn("[plan-build] composite {} failed: unknown exception", task.detached);
                }
            }
            if (cohort_ahead) try { plan::count_ahead("sdxl_cohort", ahead_outcome); } catch (...) {}
            const auto key = std::move(task.detached);
            const auto task_id = task.id;
            const auto cohort_asked = std::move(task.cohort_asked);
            task = {};   // (the stage, its members and inputs let go outside the lock)
            std::shared_ptr<const PlanBook> replaced;   // (let go outside the lock)
            // (the key's other answers kept beside this build's: other cohorts' sizes and layouts. Copied
            //  outside the lock from the book the key has; should the key have another by then -- a second
            //  build of it, after a card's builds were written off -- that one is copied too, until the book
            //  last copied is the one this build's replaces. Only the comparison and the exchange are locked.)
            std::shared_ptr<const PlanBook> kept;
            std::vector<std::string> taken;   // (the keys taken from the key's book, not this build's own)
            const auto keep = [&](const PlanBook& other) {
                try {
                    for (const auto& [memo_key, answer] : other.answers) {
                        if (book->answers.size() >= kCompositeBookAnswers) break;
                        if (book->answers.emplace(memo_key, answer).second) taken.push_back(memo_key);
                    }
                } catch (const std::exception& error) {
                    spdlog::warn("[plan-build] composite {}: its key's earlier answers not all kept: {}", key,
                                 error.what());
                }
            };
            // (a book that replaced the one copied holds that one's answers already: the build's own answers
            //  again, then the newer book's, so the newest win a full book. A key whose book changes four
            //  times during one merge is taken as it stands.)
            for (int pass = 0;; ++pass) {
                lock.lock();
                if (!book || book->answers.empty() || pass == 4) break;
                const auto found = composite_books_.find(key);
                auto now_kept = found != composite_books_.end() ? found->second : nullptr;
                if (!now_kept || now_kept == kept) break;
                lock.unlock();
                for (const auto& memo_key : taken) book->answers.erase(memo_key);
                taken.clear();
                keep(*now_kept);
                kept = std::move(now_kept);
            }
            // (one that ended with nothing for a reason that may pass -- a peer not prepared, a product not on
            //  the bus, its card not answering -- is asked again, each time after twice as long, and no more
            //  once that is past the longest wait: a reason that stays is not asked about for the whole barrier)
            if (cohort_ahead && (ahead_outcome == "not_prepared" || ahead_outcome == "no_plan" ||
                                 ahead_outcome == "dropped"))
                if (const auto asked = cohort_ahead_asked_.find(cohort_asked);
                    asked != cohort_ahead_asked_.end() && asked->second.wait <= kCohortAheadLongestWait) {
                    asked->second.next = std::chrono::steady_clock::now() + asked->second.wait;
                    asked->second.wait *= 2;
                }
            // (this build's own entry only: one written off with its card may have been replaced since)
            if (const auto entry = detached_builds_.find(key); entry != detached_builds_.end() &&
                entry->second.task == task_id)
                detached_builds_.erase(entry);
            // (a build that ran, or threw, counts toward the row; one skipped as unwanted does not. Said once
            // per key until it is read: each job end allows the key one more build, which is not news)
            // (nor does one made ahead: its cohort may never form, which is no miss of the key)
            if (book && !book->answers.empty() && cohort_ahead && ahead_outcome == "built") {
                if (cohort_ahead_built_.size() >= 1024) cohort_ahead_built_.clear();
                cohort_ahead_built_.insert(key);
            } else if (wanted && !cohort_ahead) {
                cohort_ahead_built_.erase(key);   // (what the cohort reads next is this build's)
            }
            if (wanted && !cohort_ahead && ++composite_misses_[key] == kPlanReplayAttempts) {
                if (composite_given_up_.insert(key).second)
                    spdlog::warn("[plan-build] composite {}: built {} times without being read; built again "
                                 "once per job end until it is read (its cohort narrows meanwhile)",
                                 key, kPlanReplayAttempts);
                else
                    spdlog::debug("[plan-build] composite {}: still not read after a job end's build", key);
            }
            if (book && !book->answers.empty()) replaced = std::exchange(composite_books_[key], std::move(book));
            lock.unlock();
            replaced.reset();
            kept.reset();   // (the same book, most times: its last holder, let go here)
            wake();
            lock.lock();
            continue;
        }
        const auto id = task.stage->id();
        const auto op = task.stage->op_tag();
        const int cuda = Gpus::instance().lane(task.lane).card().cuda_index();
        const auto started = std::chrono::steady_clock::now();
        std::string failure;   // (its words; `failed` says whether it failed: an empty what() is a failure too)
        bool failed = false;
        ErrorReason failure_reason = ErrorReason::Unclassified;   // (the throw's, for build.error)
        std::vector<PlannedOutput> preferred_outputs;   // (of the plan placement takes with room)
        bool planned = false;
        // (what the traces this build makes look like: [plan-structure] below)
        PlanStructureScope structure;
        // (a stage that was placed, cancelled or withdrawn while its replay
        // was queued has no use for it: seconds of a segment's replay, and the
        // stage's inputs held for as long)
        const auto owner = WorkQueue::instance().get_job_for_stage(id);
        // (a training segment replayed ahead of its turn is still pending)
        const auto state = task.stage->state();
        // (nor is a replay begun on a card that has gone offline since it was
        // queued: on one that has stopped answering it would never end)
        const bool card_online =
            Gpus::instance().lane(task.lane).card().power_status() == Gpu::Power::Online;
        const bool task_ahead = task.klass == PlanTaskClass::Ahead;
        const bool task_background = task.klass == PlanTaskClass::Background;
        const bool task_forecast = task.forecast;   // (planned from phantom inputs: it only warms)
        std::string_view forecast_outcome = "built";
        const bool wanted = (state == StageState::Ready || (task_ahead && state == StageState::Pending))
            && owner && !terminal_job(owner) && card_online;
        // (a shared plan's check due on this replay is made after the stage's
        // build is reported below, not before it: see DeferredPlanChecks)
        DeferredPlanChecks checks;
        if (wanted) {
            // (a replay made ahead decides nothing that lasts: see
            // set_ahead_plan_replay)
            set_ahead_plan_replay(task_ahead);
            // (this thread may spend a rebuild checking a cached plan: see plan_cache.hpp)
            const PlanWorkerScope worker;
            // (from phantoms: no device memory, PlanAheadScope)
            const PlanAheadScope from_forecast(task_forecast);
            try {
                const auto plans = task.stage->resource_plans_for_inputs(
                    Gpus::instance().lane(task.lane).card(), task.inputs);
                // (the plan placement takes when the card has room: it chooses by priced cost, and between
                //  equals the one neither streamed nor tiled, select_stage_resource_plan. What the card
                //  holds when the stage is placed is not known here; a forecast of another alternative is a
                //  miss, counted.)
                if (!plans.empty()) {
                    preferred_outputs = std::ranges::min_element(plans, {}, [](const StageResourcePlan& plan) {
                        return std::pair{plan.streamed, plan.tiled()};
                    })->outputs;
                    planned = true;
                }
                // (A replay made ahead that comes back with no plan was made
                // before the stage could be planned. It is not "built": left
                // so, nothing would ask again at the stage's turn, and the
                // whole replay would run then on the scheduler's own thread.)
                if (task_ahead && plans.empty()) {
                    failed = true;
                    failure = "no plan could be made ahead yet";
                    forecast_outcome = "no_plan";
                }
            } catch (const AheadAllocationRefused& error) {
                failed = true;
                failure = error.what();
                forecast_outcome = "allocation_refused";
            } catch (const PlannedBeforePreparation& error) {
                failed = true;
                failure = error.what();
                forecast_outcome = "not_prepared";
            } catch (const std::exception& error) {
                auto typed = failure_of(error);
                failed = true;
                failure = std::move(typed.message);
                failure_reason = typed.reason;
                forecast_outcome = "failed";
            } catch (...) {
                failed = true;
                failure = "unknown error";
                failure_reason = classify_failure(std::current_exception()).reason;
                forecast_outcome = "failed";
            }
            set_ahead_plan_replay(false);
            if (task_forecast) plan::count_ahead(op, forecast_outcome);
        }
        // COVERAGE PROBES (plan 2.4 C). An ordinary build of a stage whose job has a shape (Job::probe_shape)
        // tells the history the sizes it asked, once a build. When it traced (a new key, a size no variant
        // had verified), the other sizes this burrow's jobs ask of the same keys would be traced too, each
        // on its own job's path: they are traced now instead, at the lowest class, while this job runs. The
        // choice among them is a task of its own (PlanTask::select): not on this build's path.
        std::optional<PlanTask> selecting;
        std::shared_ptr<const ProbeSelection> noting;   // (the sizes this build asked: counted once a stage)
        // (a stage of a job that has a shape, Job::probe_shape; never a preparation, a training segment's
        // or a tag stage)
        auto shape = wanted && !failed && !task_ahead && !task_forecast && owner &&
                     task.stage->role() != StageRole::Prep &&
                     task.stage->sched_class() != SchedulingClass::Train &&
                     task.stage->sched_class() != SchedulingClass::Tag
            ? owner->probe_shape() : std::vector<std::pair<std::string, std::int64_t>>{};
        if (!shape.empty()) {
            auto choice = std::make_shared<ProbeSelection>();
            choice->shape = std::move(shape);
            bool one_kind = true;
            if (const auto book = task.stage->plan_book(cuda)) {
                for (const auto& [memo_key, answer] : book->answers) {
                    if (answer.probe_key.empty()) continue;
                    if (choice->keys.empty()) {
                        choice->symbols = answer.symbols;
                        choice->family = answer.family;
                        choice->op = answer.op;
                    } else if (answer.symbols != choice->symbols || answer.family != choice->family ||
                               answer.op != choice->op) {
                        one_kind = false;   // (keys of several ops or symbol lists: no one probe asks them all)
                        break;
                    }
                    if (std::ranges::find(choice->keys, answer.probe_key) == choice->keys.end())
                        choice->keys.push_back(answer.probe_key);
                    if (std::ranges::find(choice->built, answer.bindings) == choice->built.end())
                        choice->built.push_back(answer.bindings);
                    choice->own.emplace_back(answer.probe_key, answer.bindings);
                }
            }
            if (one_kind && !choice->keys.empty()) {
                std::ranges::sort(choice->keys);   // (a book's answers are in no order: a probe's id is its first key's)
                noting = choice;
                // (this build traced: a book's answer says only whether what it was given was once a trace's)
                if (!structure.empty()) {
                    selecting.emplace(PlanTask{task.stage, task.lane, task.inputs, PlanTaskClass::Probe});
                    selecting->probe_id = "select;" + choice->keys.front() + ";" + std::to_string(cuda);
                    selecting->select = std::move(choice);
                }
            }
        }
        const auto elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - started).count();
        // (not a stage asked ahead of its own preparation: counted, `not_prepared`, and planned at its turn)
        const bool unprepared = task_forecast && forecast_outcome == "not_prepared";
        if (elapsed > 250.0 || (failed && !unprepared))
            spdlog::info("[plan-build] stage={} op={} cuda={} elapsed_ms={:.0f}{}{}", id, op, cuda, elapsed,
                         !failed ? "" : unprepared ? " ahead of its preparation: " : " failed: ", failure);
        structure.log(id, op, cuda, owner ? owner->id() : std::string("-"), task_ahead, elapsed, task.inputs);
        const auto task_id = task.id;
        // (kept for the checks' replay, which repeats this one)
        std::shared_ptr<Stage> check_stage;
        std::vector<torch::Tensor> check_inputs;
        const int check_lane = task.lane;
        // (not a training segment's: its replay also decides whether the
        // card's tagger is withheld, and its plan is never a shared one)
        if (!checks.empty() && !failed && task.stage->sched_class() != SchedulingClass::Train) {
            check_stage = task.stage;
            check_inputs = std::move(task.inputs);
        }
        task = {};   // the stage and its inputs are let go outside the lock
        bool wake_tick = false, wake_again = false;
        // (an ordinary build of a stage planned ahead from phantoms on this card: "hit" when it traced
        // nothing, the forecast having planned the very sizes; "retraced" when it did)
        const bool build_traced = !structure.empty();
        std::string_view ahead_result;
        lock.lock();
        // (a stage is built once a card and again in the background: its sizes are one job's, counted once)
        if (noting) {
            if (bindings_noted_.size() >= 4096) bindings_noted_.clear();
            if (!bindings_noted_.insert(id).second) noting.reset();
        }
        if (selecting) {
            if (!plan_stop_ && !probe_refused_.count(id) && probe_queued_.insert(selecting->probe_id).second) {
                selecting->id = ++plan_task_serial_;
                plan_queue(PlanTaskClass::Probe).push_back(std::move(*selecting));
                selecting.reset();
                plan_cv_.notify_one();
            }
        }
        const auto found = plan_builds_.find(id);
        const auto mine = found == plan_builds_.end() ? decltype(found->second.task_of.end()){}
                                                      : found->second.task_of.find(cuda);
        if (found == plan_builds_.end() || mine == found->second.task_of.end() || mine->second != task_id) {
            // Not the replay its build is waiting for on this card: written
            // off when the card went offline (start_plan_builds), or of a
            // build since replaced. Already off `outstanding`; counts for nothing.
        } else {
            auto& build = found->second;
            build.task_of.erase(mine);
            // (what the stage after it is planned from while this one waits: planned_output_of)
            // (only of a build that made plans: one that made none leaves what an earlier one recorded)
            if (wanted && !failed && planned)
                build.planned_outputs.insert_or_assign(cuda, std::move(preferred_outputs));
            if (task_forecast) {
                if (wanted && !failed) build.forecast_built.insert(cuda);
            } else if (!task_ahead && wanted && !failed && build.forecast_built.erase(cuda)) {
                ahead_result = build_traced ? "retraced" : "hit";
            }
            // (a build from phantoms is never the stage's plan, whatever it ended with: the branch below,
            // where a replay made ahead is asked again, in the ordinary way, once the stage is ready)
            if (wanted && !failed && !task_forecast) {
                build.cards[cuda] = true;
                build.failures.erase(cuda);
            } else {
                // Not built, and never left for placement to replay: asked
                // again by the next pass that still pools the stage, or, after
                // enough throws in a row, the card is given up for the stage
                // (start_plan_builds).
                build.cards.erase(cuda);
                // (a replay made ahead that was only skipped, its card being
                // offline, did not fail: it is asked again, ahead, if the
                // card comes back)
                if (task_forecast && card_online && forecast_outcome == "not_prepared" &&
                    ++build.ahead_unprepared[cuda] < kAheadUnpreparedAsks) {
                    // (ahead of the job's preparation: asked ahead again, 100 ms on, then 200, 400, 800)
                    build.ahead_again_at[cuda] = std::chrono::steady_clock::now() +
                        std::chrono::milliseconds(50) * (1 << build.ahead_unprepared[cuda]);
                    wake_again = true;   // (the pass that tells the loop when: ahead_again_wake_)
                } else if (task_ahead && card_online) {
                    // A replay made ahead of the stage's turn is a saving, not
                    // the stage's fate: not counted, and not made ahead again.
                    // Once the stage is ready the card is asked for in the
                    // ordinary way (start_plan_builds), retries and all.
                    build.ahead_failed.insert(cuda);
                } else if (task_background && failed) {
                    // (a card that refused the job when asked: its throw is not the stage's fate either; asked
                    // again, as an ordinary replay, once the card takes the job: start_plan_builds. Only
                    // skipped -- its card offline, the stage no longer wanted -- it is asked again below, as
                    // any skipped replay.)
                    build.background_failed.insert(cuda);
                } else if (failed && ++build.failures[cuda] >= kPlanReplayAttempts) {
                    build.given_up.insert(cuda);   // (stays asked: not queued again)
                    build.error = {failure_reason, failure};
                } else {
                    build.again.push_back(cuda);
                }
            }
            if (build.outstanding) --build.outstanding;
            if (build.outstanding == 0) {
                wake_tick = std::exchange(build.wake_on_done, false) || failed;
                plan_done_cv_.notify_all();
            }
            if (wake_again) wake_tick = true;
            // (a background replay is never waited for, so nothing else brings about the pass that reads it:
            // the one that can tell "won't fit anywhere")
            if (task_background) {
                wake_tick = true;
                plan_done_cv_.notify_all();
            }
        }
        if (selecting || noting || !ahead_result.empty()) {
            lock.unlock();
            selecting.reset();   // (not queued: its stage and inputs let go outside the lock)
            if (noting) {
                try {
                    for (const auto& sizes : noting->built)
                        plan::note_bindings(noting->family, noting->op, noting->symbols, sizes, noting->shape);
                } catch (const std::exception& error) {
                    spdlog::warn("[plan-build] stage={} op={}: its sizes were not added to the history: {}", id, op,
                                 error.what());
                }
            }
            if (!ahead_result.empty()) plan::count_ahead(op, ahead_result);
            lock.lock();
        }
        if (wake_tick || check_stage) {
            lock.unlock();
            if (wake_tick) wake();
            // Only for a stage still wanted, on a card still answering (as the
            // replay it repeats: on one that has stopped, it would never end).
            // Otherwise the checks end unchecked, and the stage and its
            // inputs are let go at once.
            if (check_stage) {
                const auto still_owner = WorkQueue::instance().get_job_for_stage(check_stage->id());
                if (!still_owner || terminal_job(still_owner)
                    || Gpus::instance().lane(check_lane).card().power_status() != Gpu::Power::Online) {
                    check_stage.reset();
                    check_inputs.clear();
                }
            }
            if (check_stage) {
                // (this thread is not idle meanwhile: a replay queued now
                // starts another worker if the worker limit allows, else waits
                // for this check like any replay before it)
                const PlanWorkerScope worker;
                checks.run([&] {
                    // (as the replay it repeats: one made ahead decides nothing that lasts)
                    set_ahead_plan_replay(task_ahead);
                    struct AheadEnd { ~AheadEnd() { set_ahead_plan_replay(false); } } ahead_end;
                    const PlanAheadScope from_forecast(task_forecast);
                    (void)check_stage->resource_plans_for_inputs(
                        Gpus::instance().lane(check_lane).card(), check_inputs);
                });
                check_stage.reset();
                check_inputs.clear();
            }
            lock.lock();
        }
    }
}

// ---------------------------------------------------------------------------
// THE TAGGERS (see Gpu, "THE CARD'S TAGGER").
// ---------------------------------------------------------------------------
namespace {
// How long startup waits for the cards' taggers to be loaded before it goes
// on without those that are not; the scheduler's passes then seat them.
constexpr auto kTaggerStartupWait = std::chrono::seconds(180);

// The size of a card's tagger seat, worked out from the tagger's source
// (read here when the caller does not have it yet). Nothing when it cannot
// be: said in the log, and the caller decides what waits.
std::optional<fb::VmmSpace::ExecutionBudget> size_tagger_seat(Gpu& card, std::shared_ptr<ModelBase>& prepared) {
    const int cuda = card.cuda_index();
    const auto model = card.tagger_model();
    try {
        if (!prepared) prepared = prepare_tagger(model);
        // (planned like a stage's resources: the card held against a
        // teardown, and the device current on this thread)
        auto* arena = card.arena();
        if (!arena) throw std::runtime_error("the card has no arena");
        auto device_claim = arena->device_claim();
        if (!device_claim) throw JobFailure(ErrorReason::CardUnavailable, "the card is unavailable for planning");
        C10_CUDA_CHECK(cudaSetDevice(cuda));
        const c10::cuda::CUDAGuard device(card.device());
        const auto sizing = std::chrono::steady_clock::now();
        const auto budget = tagger_seat_budget(prepared, card);
        // (every token grid a picture can make is planned for this: said,
        // with its cost, so that a sizing that has grown slow is seen)
        spdlog::info("[tagger] cuda={} seat of tagger '{}' sized in {:.0f} ms: {:.0f} MiB of weights, "
                     "{:.0f} MiB of working memory", cuda, model,
                     std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - sizing).count(),
                     budget.bytes[0] / 1048576.0, (budget.bytes[1] + budget.bytes[2]) / 1048576.0);
        return budget;
    } catch (const std::exception& error) {
        spdlog::error("[tagger] cuda={} tagger '{}' cannot be sized ({}); tried again in a while",
                      cuda, model, error.what());
        return std::nullopt;
    }
}
}

bool SchedulerDriver::seat_tagger(Gpu& card, std::shared_ptr<ModelBase> prepared,
                                  std::shared_ptr<std::promise<void>> done) {
    const int cuda = card.cuda_index();
    const auto runner = tagger_runners_.find(cuda);
    auto* lane = Gpus::instance().tagger_lane(cuda);
    if (runner == tagger_runners_.end() || !lane || !card.tagger_seat_due()) return false;
    auto& busy = tagger_task_[cuda];
    if (!busy) busy = std::make_shared<std::atomic<bool>>(false);
    if (busy->load(std::memory_order_acquire)) return false;
    // A LOAD OF THIS TAGGER FAILED LATELY: the seat is taken all the same,
    // now, with its last size, and held with nothing loaded in it until that
    // load may be tried again (reconcile_taggers, Gpu::tagger_load_due). The
    // tagger's room is no other work's in that time either.
    const bool hold_only = card.tagger_load_deferred();
    // THE RESERVATION IS TAKEN HERE, on the calling thread, before anything
    // else is placed: with the size of the card's last seating when there was
    // one (nothing is read for it), else worked out from the tagger's source
    // first (on the tagger lane's thread once the scheduler runs, below).
    auto budget = card.tagger_seat_size();
    bool sized = budget.total() != 0;
    if (!sized && hold_only) budget = card.tagger_last_size();
    if (!budget.total()) {
        if (!done) {
            // SIZED ON THE TAGGER LANE'S OWN THREAD, never on the scheduler's: the sweep plans every token grid
            // a picture can make (seconds). The seat stays due meanwhile, so the card starts nothing else
            // (Gpu::try_claim_stage), and the pass this task wakes claims it at the size found.
            busy->store(true, std::memory_order_release);
            const bool posted = runner->second->run_task([this, &card, prepared, busy]() mutable {
                if (const auto worked_out = size_tagger_seat(card, prepared)) card.note_tagger_size(*worked_out);
                else card.defer_tagger_seat();
                prepared.reset();
                busy->store(false, std::memory_order_release);
                wake();
            });
            if (!posted) busy->store(false, std::memory_order_release);
            return false;
        }
        // (at startup, before the scheduler runs: sized here, and the cards' loads then run side by side)
        const auto worked_out = size_tagger_seat(card, prepared);
        if (!worked_out) {
            card.defer_tagger_seat();
            return false;
        }
        budget = *worked_out;
        sized = true;
    }
    // THE LANE IS HELD BUSY from before the seat is claimed, not from when
    // its thread picks the load up: it is what the quiesce before a card is
    // abandoned waits for (quiesce_device), exactly as it waits for a running
    // stage, and the claim itself can take seconds (it evicts and settles). A
    // hold, not the runner's own busy flag: a tag stage that finishes
    // meanwhile sets that flag ready.
    auto held = lane->hold();
    // (a card that cannot give it now says so itself, starts nothing else
    // meanwhile, and is asked again by the next pass: Gpu::claim_tagger_seat)
    if (!card.claim_tagger_seat(budget, sized)) return false;
    if (hold_only) {
        spdlog::warn("[tagger] cuda={} seat of tagger '{}' held ({:.0f} MiB) with nothing loaded: its last load "
                     "failed, and the next is tried in a while", cuda, card.tagger_model(),
                     budget.total() / 1048576.0);
        card.hold_tagger_seat();
        return true;
    }
    return load_tagger(card, std::move(prepared), std::move(done), std::move(held));
}

bool SchedulerDriver::load_tagger(Gpu& card, std::shared_ptr<ModelBase> prepared,
                                  std::shared_ptr<std::promise<void>> done,
                                  std::shared_ptr<Lane::BusyHold> held) {
    const int cuda = card.cuda_index();
    const auto runner = tagger_runners_.find(cuda);
    auto* lane = Gpus::instance().tagger_lane(cuda);
    auto& busy = tagger_task_[cuda];
    if (!busy) busy = std::make_shared<std::atomic<bool>>(false);
    if (runner == tagger_runners_.end() || !lane) {
        card.tagger_load_failed();
        return false;
    }
    const auto model = card.tagger_model();
    // (as the card holds it: in whole granules)
    const auto budget = card.tagger_seat_size();
    busy->store(true, std::memory_order_release);
    // The load, on the tagger lane's own thread: its stream, its library
    // handles, and never beside a tag job.
    const bool posted = runner->second->run_task(
        [this, &card, lane, prepared, busy, done, model, cuda, budget, held]() mutable {
            // (held since before the seat was claimed; let go when the load
            // is over, or with this task if it is dropped unrun)
            const auto lane_held = std::move(held);
            bool loaded = false;
            const auto started = std::chrono::steady_clock::now();
            try {
                if (!prepared) prepared = prepare_tagger(model);
                load_seated_tagger(card, prepared, lane->stream());
                card.tagger_seated();
                loaded = true;
                spdlog::info("[tagger] cuda={} tagger '{}' seated in {:.0f} ms: {:.0f} MiB held for good "
                             "({:.0f} MiB of weights, {:.0f} MiB of working memory)",
                             cuda, model,
                             std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - started).count(),
                             budget.total() / 1048576.0, budget.bytes[0] / 1048576.0,
                             (budget.bytes[1] + budget.bytes[2]) / 1048576.0);
            } catch (const std::exception& error) {
                spdlog::error("[tagger] cuda={} tagger '{}' could not be loaded: {}", cuda, model, error.what());
            } catch (...) {
                spdlog::error("[tagger] cuda={} tagger '{}' could not be loaded (unknown error)", cuda, model);
            }
            if (!loaded) {
                // Whatever of it reached the card is taken off again. THE
                // SEAT IS KEPT (Gpu::tagger_load_failed): its room stays the
                // tagger's, weights that decline to go stay paid for by it,
                // and the load is tried again in a while (reconcile_taggers).
                try { (void)unload_seated_tagger(card); } catch (...) {}
                card.tagger_load_failed();
            }
            prepared.reset();
            busy->store(false, std::memory_order_release);
            if (done) done->set_value();
            // The burrow's count of taggers has changed: the bot is told now.
            if (auto* dispatcher = dispatcher_for_generate()) dispatcher->fire_status_dirty();
            wake();
        });
    if (!posted) {
        // (the hold goes with the task that was not taken, and with `held`)
        card.tagger_load_failed();
        busy->store(false, std::memory_order_release);
        return false;
    }
    return true;
}

void SchedulerDriver::seat_taggers() {
    if (!Gpus::initialised()) return;
    std::vector<std::pair<int, std::future<void>>> waiting;
    // THE SEATS ARE SIZED SIDE BY SIDE, one thread per card (each sweep plans every token grid: seconds), then
    // claimed and loaded in turn at the sizes found.
    struct Sizing {
        Gpu* card;
        std::shared_ptr<ModelBase> prepared;
        std::future<std::optional<fb::VmmSpace::ExecutionBudget>> size;
    };
    std::vector<Sizing> sizings;
    for (auto* lane : Gpus::instance().tagger_lanes()) {
        auto& card = lane->card();
        const auto model = card.tagger_model();
        std::shared_ptr<ModelBase> prepared;
        try {
            prepared = prepare_tagger(model);
        } catch (const std::exception& error) {
            spdlog::error("[tagger] cuda={} tagger '{}' cannot be read ({}); the card runs no tagger until it can",
                          card.cuda_index(), model, error.what());
            card.defer_tagger_seat();
            continue;
        }
        auto size = std::async(std::launch::async, [&card, prepared]() mutable {
            return size_tagger_seat(card, prepared);
        });
        sizings.push_back({&card, std::move(prepared), std::move(size)});
    }
    for (auto& sizing : sizings) {
        auto& card = *sizing.card;
        const int cuda = card.cuda_index();
        const auto model = card.tagger_model();
        auto prepared = std::move(sizing.prepared);
        const auto sized = sizing.size.get();
        if (!sized) {
            card.defer_tagger_seat();
            spdlog::error("[tagger] cuda={} tagger '{}' was not seated at startup", cuda, model);
            continue;
        }
        card.note_tagger_size(*sized);
        auto done = std::make_shared<std::promise<void>>();
        auto loaded = done->get_future();
        if (seat_tagger(card, std::move(prepared), std::move(done)))
            waiting.emplace_back(cuda, std::move(loaded));
        else
            spdlog::error("[tagger] cuda={} tagger '{}' was not seated at startup", cuda, model);
    }
    // (one wait for all of them: the cards load side by side, each on its own
    // tagger lane's thread)
    const auto deadline = std::chrono::steady_clock::now() + kTaggerStartupWait;
    for (auto& [cuda, loaded] : waiting)
        if (loaded.wait_until(deadline) != std::future_status::ready)
            spdlog::error("[tagger] cuda={} is still loading its tagger after {} s; starting without it",
                          cuda, kTaggerStartupWait.count());
}

void SchedulerDriver::unload_tagger(Gpu& card, std::shared_ptr<Lane::BusyHold> held, bool loaded, bool resize) {
    const int cuda = card.cuda_index();
    const auto runner = tagger_runners_.find(cuda);
    auto& busy = tagger_task_[cuda];
    if (!busy) busy = std::make_shared<std::atomic<bool>>(false);
    if (runner == tagger_runners_.end()) {
        card.tagger_leave_declined();
        return;
    }
    busy->store(true, std::memory_order_release);
    const bool posted = runner->second->run_task([this, &card, busy, cuda, held, loaded, resize]() mutable {
        // (let go when the unload is over, or with this task if it is dropped
        // unrun)
        const auto lane_held = std::move(held);
        bool unloaded = false;
        try {
            unloaded = unload_seated_tagger(card);
        } catch (const std::exception& error) {
            spdlog::error("[tagger] cuda={} tagger unload failed: {}", cuda, error.what());
        } catch (...) {
            spdlog::error("[tagger] cuda={} tagger unload failed (unknown error)", cuda);
        }
        if (unloaded) {
            // (read before the release: the job may have left while the
            // unload ran, and the seat is then taken again at once)
            const bool still_withheld = card.tagger_withheld();
            card.release_tagger_seat();
            // (what left: a tagger, or a seat with none loaded in it)
            const char* what = loaded ? "tagger unloaded" : "tagger seat with nothing loaded in it given up";
            // (withheld first: a seat that left for another size while a
            // training job took the card is not taken again until that job
            // has gone)
            if (still_withheld)
                spdlog::warn("[tagger] cuda={} {} for the training job on this card", cuda, what);
            else if (resize)
                spdlog::warn("[tagger] cuda={} {}: the tagger's source (its weights or its labels) has changed "
                             "since the seat was sized, and the seat is sized and taken again for it", cuda, what);
            else
                spdlog::warn("[tagger] cuda={} {}; the training job it left for has left the card meanwhile, "
                             "and the seat is taken again now", cuda, what);
        } else {
            // Still on the card: the seat that pays for it is kept, and a
            // later pass asks again.
            card.tagger_leave_declined();
            // (a seat that was leaving for another size is Claimed again and
            // its load is due: put off, or the very next pass would size it
            // once more only to find that it may not leave yet)
            if (resize) card.defer_tagger_load();
        }
        busy->store(false, std::memory_order_release);
        wake();
    });
    if (!posted) {
        // (the lane's runner is gone, and the card with it: nothing can
        // unload the tagger, so its seat stays as it is)
        card.tagger_leave_declined();
        if (resize) card.defer_tagger_load();   // (as when the unload is declined, above)
        busy->store(false, std::memory_order_release);
    }
}

void SchedulerDriver::reconcile_taggers() {
    if (!Gpus::initialised()) return;
    for (auto* lane : Gpus::instance().tagger_lanes()) {
        auto& card = lane->card();
        const int cuda = card.cuda_index();
        const auto runner = tagger_runners_.find(cuda);
        if (runner == tagger_runners_.end()) continue;
        auto& busy = tagger_task_[cuda];
        if (!busy) busy = std::make_shared<std::atomic<bool>>(false);
        if (busy->load(std::memory_order_acquire)) continue;
        // THE ONE EXCEPTION: withheld for the card's training job, and the
        // tag jobs that were already on it are done. Unloaded on the tagger
        // lane's thread; the memory is the training job's when that returns.
        // A seat that holds no loaded tagger (its load failed and waits)
        // leaves the same way: weights that declined to go after that load
        // may still be on the card, and the unload is what takes them off.
        // (the lane held from before the leave begins, as for the load: see
        // seat_tagger; only when there is a seat to leave, not on every pass
        // of a card whose tagger has already gone)
        const auto seat = card.tagger_seat();
        const bool may_leave = card.tagger_withheld()
            && (seat == Gpu::TaggerSeat::Ready || seat == Gpu::TaggerSeat::Claimed);
        auto held = may_leave ? lane->hold() : nullptr;
        if (held && card.begin_tagger_leave()) {
            unload_tagger(card, std::move(held), /*loaded=*/seat == Gpu::TaggerSeat::Ready, /*resize=*/false);
            continue;
        }
        held.reset();
        // A SEAT HELD WITH NOTHING LOADED IN IT (no load is running, or the
        // check above would have passed this card over): its last load
        // failed, and it keeps the tagger's room until the next may be tried.
        // (A withheld one is not loaded into: it leaves, above.)
        if (card.tagger_seat() == Gpu::TaggerSeat::Claimed) {
            if (!card.tagger_load_due()) continue;
            auto load_held = lane->hold();
            std::shared_ptr<ModelBase> prepared;
            try {
                prepared = prepare_tagger(card.tagger_model());
            } catch (const std::exception& error) {
                spdlog::error("[tagger] cuda={} tagger '{}' cannot be read ({}); tried again in a while",
                              card.cuda_index(), card.tagger_model(), error.what());
                card.defer_tagger_load();
                continue;
            }
            // (whether the tagger's file is still what the held seat was sized for: its source's digest
            // against the seat's, never a sweep of every token grid on this thread to compare sizes)
            const auto sized = tagger_seat_sized_for(card, *prepared)
                ? card.tagger_last_size() : fb::VmmSpace::ExecutionBudget{};
            switch (card.keep_tagger_seat(sized)) {
            case Gpu::TaggerSeatCheck::Keep:
                (void)load_tagger(card, std::move(prepared), {}, std::move(load_held));
                break;
            case Gpu::TaggerSeatCheck::Resize:
                // The tagger's file has changed size. The seat leaves as it
                // does for a training job: what an earlier load left on the
                // card is taken off, then the reservation is released, and
                // the next pass takes the seat at the new size and loads.
                // (when it may not leave yet, an unload of it having just
                // been declined, the whole of this is tried again in a while,
                // not sized again by every pass)
                if (card.begin_tagger_leave(/*resize=*/true))
                    unload_tagger(card, std::move(load_held), /*loaded=*/false, /*resize=*/true);
                else
                    card.defer_tagger_load();
                break;
            case Gpu::TaggerSeatCheck::No:
                // (withheld while it was sized: the next pass has it leave)
                break;
            }
            continue;
        }
        // Seated again the moment it may be: at once after the training job
        // has left. (A seat taken while a load that failed lately still
        // waits only holds its room: see seat_tagger.)
        if (card.tagger_seat_due()) (void)seat_tagger(card, {});
    }
}

void SchedulerDriver::place_tag_stage(const std::shared_ptr<Stage>& stage,
                                      const std::shared_ptr<Job>& owner) {
    auto& wq = WorkQueue::instance();
    auto& gpus = Gpus::instance();
    struct Candidate {
        Gpu* card;
        Lane* lane;
        std::size_t queued;   // tag jobs already on this tagger
        std::size_t beside;   // other work running on the same card
    };
    std::vector<Candidate> candidates;
    std::string reason = "no card of this burrow runs a tagger";
    try {
        const auto pin = owner->pinned_gpu();
        for (auto* lane : gpus.tagger_lanes()) {
            auto& card = lane->card();
            if (!tagger_runners_.count(card.cuda_index())) continue;
            // (a request pinned to a GPU names one of its scheduler slots)
            if (pin && (*pin < 0 || *pin >= static_cast<int>(gpus.lane_count())
                || gpus.lane(*pin).card().cuda_index() != card.cuda_index())) continue;
            if (!gpu_stage_allowed(lane->index(), *stage)) {
                reason = "cuda:" + std::to_string(card.cuda_index()) + " denies op tag or this tagger";
                continue;
            }
            if (card.tagger_model() != stage->model_ref().label) {
                reason = "cuda:" + std::to_string(card.cuda_index()) + " runs tagger '" + card.tagger_model() + "'";
                continue;
            }
            // THE SAME TEST AS THE ADVERT (Dispatcher::taggers): a tag job is
            // placed on exactly the taggers the bot is told are ready, so the
            // two can never disagree about a card (quarantined, warming up).
            const auto* dispatcher = dispatcher_for_generate();
            if (!(dispatcher ? dispatcher->tagger_ready_on(card.cuda_index()) : card.tagger_ready())) {
                reason = "cuda:" + std::to_string(card.cuda_index()) + " has no tagger ready now"
                    + (card.tagger_withheld() ? " (withheld for the training job on that card)" : "");
                continue;
            }
            candidates.push_back({&card, lane, card.tag_jobs(), card.active_stage_count()});
        }
        // THE LEAST LOADED TAGGER: the shortest queue, then the card with the
        // least other work running beside its tagger. A tagger this stage has
        // already run out of memory on comes after every one it has not: the
        // stage goes back there only when the burrow has no other.
        const auto failed_here = stage->oom_devices();
        std::stable_sort(candidates.begin(), candidates.end(), [&](const auto& a, const auto& b) {
            return std::tuple{failed_here.count(a.card->cuda_index()), a.queued, a.beside}
                 < std::tuple{failed_here.count(b.card->cuda_index()), b.queued, b.beside};
        });
        const auto inputs = candidates.empty() ? std::vector<torch::Tensor>{} : stage->retained_inputs(bus_);
        for (const auto& candidate : candidates) {
            auto& card = *candidate.card;
            set_stage_load_context(stage->job_id(), stage->id(), candidate.lane->index(), stage->attempt_id());
            try {
                stage->prepare_for_claim(*candidate.lane);
            } catch (...) {
                clear_stage_load_context();
                throw;
            }
            clear_stage_load_context();
            std::string refused;
            if (!card.claim_tag_stage(*stage, inputs, refused)) {
                reason = "cuda:" + std::to_string(card.cuda_index()) + ": " + refused;
                continue;
            }
            stage->bind_execution_inputs(inputs);
            if (tagger_runners_.at(card.cuda_index())->try_push(stage, 0)) return;
            // (the runner is stopping, or the job ended meanwhile)
            card.release_stage_claim(stage->id());
            stage->clear_resource_plan();
            reason = "cuda:" + std::to_string(card.cuda_index()) + ": its tagger did not take the job";
            if (terminal_job(owner) || stage->state() != StageState::Ready) return;
        }
    } catch (const std::exception& error) {
        // Cancellation can release prepared metadata while placement inspects
        // it. It must not end the scheduler thread or overwrite the terminal
        // result of that attempt.
        if (!terminal_job(owner))
            wq.on_stage_failed(stage->id(), with_prefix(failure_of(error), "stage planning failed: "));
        return;
    }
    // NO TAGGER HERE NOW. Never a wait: a tagger that is busy is a tagger
    // (the job queued on it above); this is a burrow with none to give, and
    // saying so at once is what lets the bot ask the next one. ("accept:" is
    // a capacity refusal: nothing is blamed on the request.)
    if (!terminal_job(owner))
        wq.on_stage_failed(stage->id(), {ErrorReason::AcceptRefused,
                                         "accept: no tagger is available on this burrow right now (" + reason + ")"});
}

bool SchedulerDriver::plan_built(const StageId& stage, int cuda_index) {
    std::lock_guard lock(plan_mu_);
    const auto found = plan_builds_.find(stage);
    if (found == plan_builds_.end()) return false;
    const auto card = found->second.cards.find(cuda_index);
    return card != found->second.cards.end() && card->second;
}

bool SchedulerDriver::plan_card_accepts(const Gpu& card, const Stage& stage, const Job& owner) const {
    if (stage.sched_class() == SchedulingClass::Train) return true;
    const auto drain = video_drain_card_.find(job_attempt_key(owner.id(), owner.attempt_id()));
    if (drain != video_drain_card_.end() && drain->second == card.cuda_index()) return true;
    return card.accepts_job_family(stage.model_ref().family, owner.id(), owner.attempt_id(),
                                   owner.kind() == JobKind::Embed, &stage);
}

void SchedulerDriver::rebuild_plan(const StageId& stage, int cuda_index) {
    // (a card that refuses the job now, read only so that placement can tell "won't fit anywhere": its
    // unreadable plan is rebuilt in the background, never counted toward giving the card up, as a background
    // replay's throw is not. Asked before the plan lock: the card and the work queue lock their own.)
    bool refuses = false;
    if (const auto pooled = ready_pool_.get(stage); pooled && pooled->stage) {
        if (const auto owner = WorkQueue::instance().get_job_for_stage(stage); owner && Gpus::initialised())
            for (const auto* card : Gpus::instance().all())
                if (card->cuda_index() == cuda_index) refuses = !plan_card_accepts(*card, *pooled->stage, *owner);
    }
    {
        std::lock_guard lock(plan_mu_);
        const auto found = plan_builds_.find(stage);
        if (found == plan_builds_.end()) return;
        auto& build = found->second;
        // (asked again by the next pass, as a replay that threw is: start_plan_builds' `again`)
        if (const auto card = build.cards.find(cuda_index); card != build.cards.end() && card->second) {
            build.cards.erase(card);
            if (refuses && ++build.rebuilds[cuda_index] >= kPlanReplayAttempts) {
                // (unreadable however often it is rebuilt, on a card that refuses the job: never the stage's
                // fate, and not rebuilt again until the card takes it, then as an ordinary replay with its
                // attempts afresh: start_plan_builds)
                build.background_failed.insert(cuda_index);
            } else if (refuses) {
                build.again.push_back(cuda_index);   // (the gate does not wait for a refusing card's)
            } else if (++build.rebuilds[cuda_index] >= kPlanReplayAttempts) {
                build.given_up.insert(cuda_index);   // (stays asked: not queued again)
                // (the engine's own defect, never the request's: it read param_invalid by the "cuda" in its text)
                build.error = {ErrorReason::Invariant,
                               "its built plans could not be read at placement on cuda " + std::to_string(cuda_index)
                                   + " (rebuilt " + std::to_string(build.rebuilds[cuda_index]) + " times)"};
                spdlog::warn("[placement] stage={} cuda={}: {}; the card is given up for it", stage, cuda_index,
                             build.error.message);
            } else {
                build.again.push_back(cuda_index);
            }
        }
    }
    wake();
}

bool SchedulerDriver::plan_given_up(const StageId& stage, int cuda_index) {
    std::lock_guard lock(plan_mu_);
    const auto found = plan_builds_.find(stage);
    return found != plan_builds_.end() && found->second.given_up.count(cuda_index) > 0;
}


void SchedulerDriver::run_stage_pool_tick(WorkQueue& wq) {
    {
        std::lock_guard lock(mu_);
        next_cohort_deadline_.reset();
        std::erase_if(host_deferred_, [](const auto& entry) {
            const auto stage = entry.second.stage.lock();
            return !stage || stage->state() == StageState::Done ||
                stage->state() == StageState::Failed || stage->state() == StageState::Cancelled;
        });
    }
    for (const auto& jid : ready_pool_.pooled_jobs())
        if (terminal_job(wq.get_job(jid))) ready_pool_.withdraw_job(jid);

    for (auto& stage : wq.ready_stages()) {
        auto owner = wq.get_job_for_stage(stage->id());
        if (terminal_job(owner)) continue;
        if (stage->role() != StageRole::Prep) {
            // A TAG STAGE IS NOT POOLED. It does not compete for a scheduler
            // slot or for memory: it goes to a tagger now and queues there.
            if (stage->sched_class() == SchedulingClass::Tag) {
                place_tag_stage(stage, owner);
                continue;
            }
            ready_pool_.admit(stage, stage->job_id(), component_group(stage->model_ref().label));
            continue;
        }
        std::optional<HostDeferred> deferred;
        {
            std::lock_guard lock(mu_);
            if (const auto blocked = host_deferred_.find(stage->id()); blocked != host_deferred_.end())
                deferred = blocked->second;
        }
        // Only re-enter a refused preparation after its actual owner set can
        // make room. A five-second heartbeat is an observation, not another
        // destructive eviction attempt or another disk read of the same data.
        // (the bound, here as well as where a retry is refused: a preparation
        // whose retry is not attempted, room not being made or its lane staying
        // full, would wait for ever and hold its place in the admission queue
        // against every other; kHostDeferralLimit. One whose retry can be
        // attempted now is attempted, however long it has waited.)
        const auto too_long = [&] {
            if (!deferred || std::chrono::steady_clock::now() - deferred->since <= kHostDeferralLimit) return false;
            {
                std::lock_guard lock(mu_);
                host_deferred_.erase(stage->id());
            }
            lane_full_logged_.erase(stage->id());
            spdlog::warn("[prep] {} had no host RAM in {} s: fails, for another burrow to take", stage->id(),
                         kHostDeferralLimit.count());
            wq.on_stage_failed(stage->id(), {ErrorReason::HostFull,
                "accept: host RAM for this job's models was not granted in "
                + std::to_string(kHostDeferralLimit.count()) + " s on this burrow"});
            return true;
        };
        if (deferred) {
            // A competing producer may already have supplied the missing
            // representation. Requiring its cold peak again would strand a
            // warm hit behind capacity it no longer needs. Keys present at
            // refusal are excluded: an unfinished conversion still needs RAM.
            const bool published = (deferred->missing_key &&
                static_cast<bool>(deferred->pool->get(*deferred->missing_key))) ||
                (deferred->ready_after_publication && deferred->ready_after_publication());
            const bool room = deferred->transaction_can_admit ? deferred->transaction_can_admit()
                : published || deferred->pool->can_admit(deferred->bytes, {}, deferred->ticket);
            if (!room) {
                (void)too_long();
                continue;
            }
        }
        const bool load = stage->op_tag().find("_load") != std::string::npos;
        auto& count = load ? load_in_flight_ : bake_in_flight_;
        const auto limit = load ? load_lane_limit_ : bake_lane_limit_;
        // The lane bounds concurrent DISK reads. A prep whose source is
        // already warm reads nothing, so it takes no slot: gating it behind
        // cold loads only delayed the job (see Stage::prep_is_warm).
        const bool counted = !(deferred == std::nullopt && stage->prep_is_warm());
        if (counted && count.load(std::memory_order_acquire) >= limit) {
            // Once per stage per lane-full episode: which stage waits, on
            // which lane, behind how many. The per-job "waited N ms" line
            // cannot tell a CPU-lane wait from a GPU placement wait.
            if (lane_full_logged_.insert(stage->id()).second)
                spdlog::info("[prep] {} ({}) waits: {} lane full ({}/{} in flight) deferred={} warm={}",
                             stage->id(), stage->op_tag(), to_wire(load ? kLaneCpuLoad : kLaneCpuBake),
                             count.load(), limit, deferred.has_value(), stage->prep_is_warm());
            (void)too_long();
            continue;
        }
        lane_full_logged_.erase(stage->id());
        if (!stage->set_state(StageState::Assigned)) continue;
        if (deferred) {
            std::lock_guard lock(mu_);
            host_deferred_.erase(stage->id());
        }
        if (counted) count.fetch_add(1, std::memory_order_acq_rel);
        try {
            prep_tasks_.start([this, stage, load, counted, ticket = deferred ? deferred->ticket : nullptr,
                               since = deferred ? std::optional{deferred->since} : std::nullopt] {
                try { run_prep_on_cpu(stage, ticket, since); }
                catch (const std::exception& e) {
                    try { WorkQueue::instance().on_stage_failed(stage->id(), failure_of(e)); } catch (...) {}
                } catch (...) {
                    try {
                        WorkQueue::instance().on_stage_failed(stage->id(),
                            classify_failure(std::current_exception()));
                    } catch (...) {}
                }
                if (counted) (load ? load_in_flight_ : bake_in_flight_).fetch_sub(1, std::memory_order_acq_rel);
                wake();
            });
        } catch (const std::exception& e) {
            if (counted) count.fetch_sub(1, std::memory_order_acq_rel);
            if (deferred) {
                std::lock_guard lock(mu_);
                host_deferred_[stage->id()] = *deferred;
            }
            stage->set_state(StageState::Ready);
            spdlog::error("scheduler: cannot start preparation {}: {}", stage->id(), e.what());
        }
    }

    auto pending = ready_pool_.all_claimable();
    const auto plans = start_plan_builds(pending);
    const auto now = std::chrono::steady_clock::now();
    // Urgency is applied to every stage, including tails and auxiliary work.
    // Stable ordering preserves FIFO when urgency ties. A PRIORITY job's
    // stages (Job::priority) come before all others, whatever their urgency.
    // Before those, every encode (a stage that runs no model weights): tenths
    // of a second that hand a user their video, under a hold of its card's
    // encoder session and its memory (Gpu::reserve_encode, or taken at its
    // claim) -- claimed first, the moment it is ready.
    // (a fused stage, a cohort or a text-embed batch, is in no job's list: its job is the one it names, as
    // placement takes it, and stage_urgency then judges it by every member's own job)
    const auto stage_owner = [&](const Stage& stage) {
        auto job = wq.get_job_for_stage(stage.id());
        return job ? job : wq.get_job(stage.job_id());
    };
    // (each item's key is worked out once for the pass, at one `now`, not at every comparison)
    using PendingRank = std::tuple<bool, bool, bool, double>;
    std::unordered_map<const Stage*, PendingRank> pending_rank;
    pending_rank.reserve(pending.size());
    for (const auto& item : pending) {
        const auto job = stage_owner(*item.stage);
        if (!job) { pending_rank.emplace(item.stage.get(), PendingRank{false, false, false, 0.0}); continue; }
        // (held at the mark or not: one whose hold could not be taken then takes it at its claim)
        const bool encode = !item.stage->uses_model_weights();
        const auto urgency = stage_urgency(*item.stage, *job, now);
        pending_rank.emplace(item.stage.get(), PendingRank{encode, job->priority(), urgency.urgency.force,
                                                           urgency.urgency.bonus_ms + urgency.waited_ms});
    }
    std::stable_sort(pending.begin(), pending.end(), [&](const auto& a, const auto& b) {
        return pending_rank.at(a.stage.get()) > pending_rank.at(b.stage.get());
    });
    // A stage that keeps losing says why, once per 20 s in the pool, with its job's wait against its budget.
    const auto log_starving = [&](const auto& item, const Stage& stage, const std::string& what) {
        const auto pooled = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::steady_clock::now() - item.enqueued_at).count();
        if (pooled < 20 || pooled / 20 == stale_logged_[stage.id()]) return;
        stale_logged_[stage.id()] = pooled / 20;
        const auto job = stage_owner(stage);
        const auto urgency = job ? stage_urgency(stage, *job, std::chrono::steady_clock::now()) : StageUrgency{};
        spdlog::warn("[starving] {} ({}) in the pool {} s; job {} waited {:.0f} ms of budget {:.0f} ms; {}",
                     stage.id(), stage.op_tag(), pooled, urgency.job_id, urgency.waited_ms, urgency.budget_ms, what);
    };
    // A priority stage whose plans are still being built is waited for: no
    // other stage is placed this pass on a lane it may run on, so none takes
    // the lane it is about to need (the last replay wakes the next pass).
    // It holds every lane it may run on; placement picks one afterwards.
    // (A finished video's encode, sorted ahead of it, may still take one such
    // lane for the tenths of a second it runs.)
    std::set<int> priority_held;
    for (const auto& item : pending) {
        auto stage = item.stage;
        auto owner = stage_owner(*stage);
        const bool priority = owner && owner->priority();
        if (!priority && !priority_held.empty() && priority_held.size() >= runners_.size()) continue;
        const auto pooled_item = ready_pool_.get(stage->id());
        if (!pooled_item || pooled_item->status != ClaimStatus::Pooled
            || pooled_item->enqueued_epoch != item.enqueued_epoch) continue;
        if (terminal_job(owner) || stage->state() != StageState::Ready) {
            ready_pool_.withdraw(stage->id());
            continue;
        }
        // Its plans are still being replayed (start_plan_builds): placing it
        // now would replay them here, with every other stage waiting. The
        // last replay wakes the pass that places it.
        if (const auto failed = plans.failed.find(stage->id()); failed != plans.failed.end()) {
            // Its replays kept throwing: the stage's own failure, in the words
            // placement used when it ran the replay itself.
            ready_pool_.withdraw(stage->id());
            wq.on_stage_failed(stage->id(), with_prefix(failed->second, "stage planning failed: "));
            continue;
        }
        if (plans.building.count(stage->id())) {
            if (priority) {
                for (std::size_t lane_index = 0; lane_index < runners_.size(); ++lane_index) {
                    const int lane = static_cast<int>(lane_index);
                    if (!gpu_stage_allowed(lane, *stage)) continue;
                    if (const auto pin = owner->pinned_gpu(); pin && *pin != lane) continue;
                    priority_held.insert(lane);
                }
            }
            continue;
        }
        // Whatever still holds this thread is reported: nothing else is
        // placed while one stage's placement runs.
        struct HeldScheduler {
            const Stage& stage;
            std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
            ~HeldScheduler() {
                const auto held = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - started).count();
                if (held > 250.0)
                    spdlog::warn("[tick-slow] placing {} ({}) held the scheduler for {:.0f} ms",
                                 stage.id(), stage.op_tag(), held);
            }
        } held{*item.stage};
        try {
        const auto original_stage = stage;
        const auto original_inputs = stage->retained_inputs(bus_);
        auto inputs = original_inputs;
        std::vector<std::pair<StageId, std::uint64_t>> cohort_claims;
        std::vector<std::shared_ptr<Stage>> cohort_members;
        std::vector<std::uint64_t> cohort_epochs;
        std::set<int> oom_excluded;
        for (const int cuda : stage->oom_devices()) {
            if (cuda < 0 || cuda >= static_cast<int>(Gpus::instance().card_count())) continue;
            for (const int lane : Gpus::instance().card(cuda).lane_indices())
                oom_excluded.insert(lane);
        }
        std::set<int> excluded = oom_excluded;
        std::set<int> claim_excluded;
        // (the lanes a building priority stage holds: never offered to others)
        if (!priority) {
            excluded.insert(priority_held.begin(), priority_held.end());
            claim_excluded.insert(priority_held.begin(), priority_held.end());
        }
        // Cards whose plan replay kept throwing for this stage are not
        // offered to placement, which would run the replay again here.
        // They stay kept back for as long as the stage lives, so placement is
        // told which they are: it counts them as cards that cannot run the
        // stage, where any other lane kept back is one it may be waiting for.
        std::set<int> unplannable;
        if (const auto given_up = plans.given_up.find(stage->id()); given_up != plans.given_up.end()) {
            for (const int cuda : given_up->second) {
                if (cuda < 0 || cuda >= static_cast<int>(Gpus::instance().card_count())) continue;
                for (const int lane : Gpus::instance().card(cuda).lane_indices()) {
                    excluded.insert(lane);
                    claim_excluded.insert(lane);
                    unplannable.insert(lane);
                }
            }
        }
        bool may_retry_oom_card = !oom_excluded.empty();

        // Coalescing precedes placement. Waiting after place() made the first
        // member pay cold template construction before looking for peers; a
        // short cohort deadline was consequently expired before the snapshot
        // was taken. Build one exact ReadyPool scheduling unit first, then ask
        // placement to score its aggregate resource plan.
        const bool fusion_candidate = sdxl_denoise_fusion_candidate(original_stage);
        if (!fusion_candidate && original_stage->op_tag().starts_with("sdxl_denoise"))
            spdlog::info("[sdxl-cohort-plan] stage={} eligible=false", original_stage->id());
        if (fusion_candidate) {
            auto* dispatcher = dispatcher_for_generate();
            if (!dispatcher) throw std::logic_error("SDXL fusion requires dispatcher");
            const auto cohort_pending = ready_pool_.all_claimable();
            const auto cohort_now = std::chrono::steady_clock::now();
            std::vector<std::shared_ptr<Stage>> future_peers;
            for (const auto& live_job : wq.list_jobs()) {
                if (terminal_job(live_job)) continue;
                for (const auto& peer : wq.stages_of(live_job->id())) {
                    const auto peer_state = peer->state();
                    if ((peer_state == StageState::Pending || peer_state == StageState::Ready)
                        && sdxl_denoise_fusion_could_join(
                            original_stage, peer)) {
                        future_peers.push_back(peer);
                    }
                }
            }
            struct LaneCohort {
                int lane = -1;
                int width = 1;
                int window_ms = 0;
                std::size_t potential = 0;
                std::vector<PooledStage> members;
                std::vector<std::shared_ptr<Stage>> future;   // (the peers counted in `potential`, not ready yet)
            } best;
            auto better = [](const LaneCohort& candidate, const LaneCohort& current) {
                const auto candidate_target = std::min(
                    candidate.potential, static_cast<std::size_t>(candidate.width));
                const auto current_target = std::min(
                    current.potential, static_cast<std::size_t>(current.width));
                if (candidate_target != current_target)
                    return candidate_target > current_target;
                if (candidate.members.size() != current.members.size())
                    return candidate.members.size() > current.members.size();
                const bool candidate_full = candidate.members.size() >=
                    static_cast<std::size_t>(candidate.width);
                const bool current_full = current.members.size() >=
                    static_cast<std::size_t>(current.width);
                if (candidate_full != current_full) return candidate_full;
                return candidate.width > current.width;
            };
            for (std::size_t lane_index = 0; lane_index < runners_.size(); ++lane_index) {
                const int lane = static_cast<int>(lane_index);
                if (excluded.count(lane) || !gpu_stage_allowed(lane, *original_stage)) continue;
                auto& card = Gpus::instance().lane(lane).card();
                if (original_stage->oom_devices().count(card.cuda_index())) continue;
                if (const auto pin = owner->pinned_gpu(); pin && *pin != lane) continue;
                const auto gpu_cfg = dispatcher->gpu_config(lane);
                LaneCohort candidate;
                candidate.lane = lane;
                candidate.width = eff_batch_max(gpu_cfg, dispatcher->defaults());
                candidate.window_ms = eff_batch_window_ms(gpu_cfg, dispatcher->defaults());
                if (candidate.width <= 1 || candidate.window_ms <= 0) continue;
                candidate.members.push_back(item);
                for (const auto& peer : cohort_pending) {
                    if (candidate.members.size() >= static_cast<std::size_t>(candidate.width)) break;
                    if (peer.stage->id() == original_stage->id()
                        || peer.stage->state() != StageState::Ready
                        || !sdxl_denoise_fusion_compatible(original_stage, peer.stage)
                        || !gpu_stage_allowed(lane, *peer.stage)) continue;
                    const auto peer_owner = wq.get_job_for_stage(peer.stage->id());
                    if (terminal_job(peer_owner)) continue;
                    if (peer.stage->oom_devices().count(card.cuda_index())) continue;
                    if (const auto pin = peer_owner->pinned_gpu(); pin && *pin != lane) continue;
                    candidate.members.push_back(peer);
                }
                // No wider than this card's lanes allow (one job per lane,
                // Gpu::lanes_admit_locked_): the members already holding a lane
                // here plus the lanes free. A cohort waiting for peers that can
                // get no lane here would wait for them for good, and one wider
                // than the lanes is only refused at the claim.
                {
                    const auto lanes = card.lane_indices().size();
                    const auto occupied = card.occupied_lane_count();
                    std::set<StageId> holders;
                    for (const auto& member : candidate.members) {
                        const auto member_owner = wq.get_job_for_stage(member.stage->id());
                        if (member_owner
                            && card.has_job_reservation(member_owner->id(), member_owner->attempt_id()))
                            holders.insert(member.stage->id());
                    }
                    const auto holds_lane = [&](const PooledStage& member) {
                        return holders.count(member.stage->id()) != 0;
                    };
                    // Peers holding a lane here first (after this stage), so a
                    // trim keeps the members that need no lane of their own.
                    std::stable_partition(candidate.members.begin() + 1, candidate.members.end(), holds_lane);
                    const auto holding = static_cast<std::size_t>(
                        std::count_if(candidate.members.begin(), candidate.members.end(), holds_lane));
                    const auto free = lanes > occupied ? lanes - occupied : 0;
                    // This stage itself needs a lane here when its job holds none.
                    if (!holds_lane(candidate.members.front()) && free == 0) continue;
                    const auto fits = holding + free;
                    candidate.width = static_cast<int>(std::min<std::size_t>(
                        static_cast<std::size_t>(candidate.width), std::max<std::size_t>(1, fits)));
                    if (candidate.width <= 1) continue;
                    if (candidate.members.size() > static_cast<std::size_t>(candidate.width))
                        candidate.members.resize(static_cast<std::size_t>(candidate.width));
                }
                candidate.potential = candidate.members.size();
                for (const auto& peer : future_peers) {
                    if (candidate.potential >= static_cast<std::size_t>(candidate.width)) break;
                    if (peer->id() == original_stage->id()) continue;
                    if (std::ranges::any_of(candidate.members, [&](const auto& ready) {
                            return ready.stage->id() == peer->id();
                        })) continue;
                    // A Ready peer with incompatible encoded chunk counts is
                    // no longer a possible member. A Pending peer has not
                    // published those counts yet; its structural signature is
                    // sufficient to hold this already-admitted cohort barrier.
                    if (peer->state() == StageState::Ready
                        && !sdxl_denoise_fusion_compatible(original_stage, peer)) continue;
                    const auto peer_owner = wq.get_job_for_stage(peer->id());
                    if (terminal_job(peer_owner) || !gpu_stage_allowed(lane, *peer)) continue;
                    if (peer->oom_devices().count(card.cuda_index())) continue;
                    if (const auto pin = peer_owner->pinned_gpu(); pin && *pin != lane) continue;
                    ++candidate.potential;
                    candidate.future.push_back(peer);
                }
                if (better(candidate, best)) best = std::move(candidate);
            }
            if (best.lane >= 0) {
                spdlog::info("[sdxl-cohort-plan] stage={} lane={} ready={} potential={} target={}",
                             original_stage->id(), best.lane, best.members.size(),
                             best.potential, best.width);
                const auto deadline = item.enqueued_at
                    + std::chrono::milliseconds(best.window_ms);
                const bool admitted_barrier = best.potential >=
                    static_cast<std::size_t>(best.width);
                if (best.members.size() < static_cast<std::size_t>(best.width)
                    && (admitted_barrier || cohort_now < deadline)) {
                    // (while it waits: its composites planned, so the pass that forms it reads a built plan)
                    {
                        std::vector<std::shared_ptr<Stage>> waited;
                        for (const auto& member : best.members) waited.push_back(member.stage);
                        for (const auto& peer : best.future) waited.push_back(peer);
                        plan_cohort_ahead(waited, best.lane, {original_inputs}, false);
                    }
                    std::lock_guard lock(mu_);
                    if (!admitted_barrier
                        && (!next_cohort_deadline_ || deadline < *next_cohort_deadline_))
                        next_cohort_deadline_ = deadline;
                    continue;
                }
                if (best.members.size() > 1) {
                    try {
                        cohort_members.reserve(best.members.size());
                        cohort_epochs.reserve(best.members.size());
                        for (const auto& member : best.members) {
                            cohort_members.push_back(member.stage);
                            cohort_epochs.push_back(member.enqueued_epoch);
                            cohort_claims.emplace_back(member.stage->id(), member.enqueued_epoch);
                        }
                        stage = make_sdxl_denoise_composite(cohort_members, cohort_epochs);
                        inputs = stage->retained_inputs(bus_);
                    } catch (const SdxlCohortUnavailable& error) {
                        spdlog::info("scheduler: SDXL cohort skipped before placement: {}",
                                     error.what());
                        stage = original_stage;
                        inputs = original_inputs;
                        cohort_claims.clear();
                        cohort_members.clear();
                        cohort_epochs.clear();
                    }

                    if (!cohort_members.empty()) {
                        // Placement may choose only a lane on which every
                        // member's policy, exact pin, OOM history and configured
                        // batch width permit this physical cohort.
                        for (std::size_t lane_index = 0; lane_index < runners_.size(); ++lane_index) {
                            const int lane = static_cast<int>(lane_index);
                            const auto cfg = dispatcher->gpu_config(lane);
                            bool allowed = eff_batch_window_ms(cfg, dispatcher->defaults()) > 0
                                && eff_batch_max(cfg, dispatcher->defaults()) >=
                                    static_cast<int>(cohort_members.size());
                            auto& card = Gpus::instance().lane(lane).card();
                            for (const auto& member : cohort_members) {
                                const auto member_owner = wq.get_job_for_stage(member->id());
                                allowed = allowed && !terminal_job(member_owner)
                                    && gpu_stage_allowed(lane, *member)
                                    && !member->oom_devices().count(card.cuda_index())
                                    && (!member_owner->pinned_gpu()
                                        || *member_owner->pinned_gpu() == lane);
                            }
                            if (!allowed) excluded.insert(lane);
                        }
                    }
                }
            }
        }
        // Text EMBED fusion: peers ready now on the same embedder run in this
        // stage's forwards. Nothing waits for a peer (no window); a peer joins
        // only if the cohort's texts still take no more forwards than without
        // it, so it rides along at no wait for those already in.
        const bool text_cohort = text_embed_fusion_candidate(original_stage);
        if (text_cohort) {
            const auto pending = ready_pool_.all_claimable();
            std::vector<PooledStage> best_members;
            std::set<int> cards_seen;
            for (std::size_t lane_index = 0; lane_index < runners_.size(); ++lane_index) {
                const int lane = static_cast<int>(lane_index);
                if (excluded.count(lane) || !gpu_stage_allowed(lane, *original_stage)) continue;
                if (const auto pin = owner->pinned_gpu(); pin && *pin != lane) continue;
                auto& card = Gpus::instance().lane(lane).card();
                if (original_stage->oom_devices().count(card.cuda_index())) continue;
                if (!cards_seen.insert(card.cuda_index()).second) continue;
                std::vector<PooledStage> members{item};
                const auto budget = text_embed_card_batch_tokens(card);
                auto tokens = text_embed_token_counts(original_stage);
                const auto forwards = text_embed_forwards(tokens, budget).size();
                // (full: as many padded tokens as its forwards can read)
                const auto capacity = static_cast<std::int64_t>(forwards) * budget;
                std::int64_t taken = 0;
                for (const auto count : tokens) taken += text_embed_padded_tokens(count);
                for (const auto& peer : pending) {
                    if (taken >= capacity) break;
                    if (peer.stage->id() == original_stage->id()
                        || !text_embed_fusion_compatible(original_stage, peer.stage)
                        || !gpu_stage_allowed(lane, *peer.stage)) continue;
                    const auto peer_owner = wq.get_job_for_stage(peer.stage->id());
                    if (terminal_job(peer_owner) || peer.stage->oom_devices().count(card.cuda_index())) continue;
                    if (const auto pin = peer_owner->pinned_gpu(); pin && *pin != lane) continue;
                    const auto own = text_embed_token_counts(peer.stage);
                    tokens.insert(tokens.end(), own.begin(), own.end());
                    if (text_embed_forwards(tokens, budget).size() > forwards) {
                        tokens.resize(tokens.size() - own.size());
                        continue;
                    }
                    for (const auto count : own) taken += text_embed_padded_tokens(count);
                    members.push_back(peer);
                }
                if (members.size() > best_members.size()) best_members = std::move(members);
            }
            if (best_members.size() > 1) {
                for (const auto& member : best_members) {
                    cohort_members.push_back(member.stage);
                    cohort_epochs.push_back(member.enqueued_epoch);
                    cohort_claims.emplace_back(member.stage->id(), member.enqueued_epoch);
                }
                stage = make_text_embed_composite(cohort_members, cohort_epochs);
                inputs = stage->retained_inputs(bus_);
                // Placement may choose only a lane every member may run on.
                for (std::size_t lane_index = 0; lane_index < runners_.size(); ++lane_index) {
                    const int lane = static_cast<int>(lane_index);
                    auto& card = Gpus::instance().lane(lane).card();
                    bool allowed = true;
                    for (const auto& member : cohort_members) {
                        const auto member_owner = wq.get_job_for_stage(member->id());
                        allowed = allowed && !terminal_job(member_owner) && gpu_stage_allowed(lane, *member)
                            && !member->oom_devices().count(card.cuda_index())
                            && (!member_owner->pinned_gpu() || *member_owner->pinned_gpu() == lane);
                    }
                    if (!allowed) excluded.insert(lane);
                }
            }
        }
        // A narrower cohort of the same kind (placement's and the claim's
        // fallbacks below).
        const auto make_cohort = [text_cohort](std::vector<std::shared_ptr<Stage>> members,
                                               std::vector<std::uint64_t> epochs) {
            return text_cohort ? make_text_embed_composite(std::move(members), std::move(epochs))
                               : make_sdxl_denoise_composite(std::move(members), std::move(epochs));
        };

        auto planned_stage = stage;
        auto planned_inputs = inputs;
        auto planned_claims = cohort_claims;
        auto planned_members = cohort_members;
        auto planned_epochs = cohort_epochs;
        auto rebuild_cohort_exclusions = [&] {
            excluded = oom_excluded;
            excluded.insert(claim_excluded.begin(), claim_excluded.end());
            if (planned_members.empty()) return;
            auto* dispatcher = dispatcher_for_generate();
            if (!dispatcher) throw std::logic_error("SDXL fusion requires dispatcher");
            for (std::size_t lane_index = 0; lane_index < runners_.size(); ++lane_index) {
                const int lane = static_cast<int>(lane_index);
                const auto cfg = dispatcher->gpu_config(lane);
                // (a text cohort runs on any card: a narrower one, more forwards)
                bool allowed = text_cohort || (eff_batch_window_ms(cfg, dispatcher->defaults()) > 0
                    && eff_batch_max(cfg, dispatcher->defaults()) >=
                        static_cast<int>(planned_members.size()));
                auto& card = Gpus::instance().lane(lane).card();
                for (const auto& member : planned_members) {
                    const auto member_owner = wq.get_job_for_stage(member->id());
                    allowed = allowed && !terminal_job(member_owner)
                        && gpu_stage_allowed(lane, *member)
                        && !member->oom_devices().count(card.cuda_index())
                        && (!member_owner->pinned_gpu()
                            || *member_owner->pinned_gpu() == lane);
                }
                if (!allowed) excluded.insert(lane);
            }
        };
        while (true) {
            stage = planned_stage;
            inputs = planned_inputs;
            cohort_claims = planned_claims;
            cohort_members = planned_members;
            cohort_epochs = planned_epochs;
            // A single-capable-card family can have every runner excluded by
            // its previous physical OOM. Enter once to clear that advisory set
            // instead of leaving the Ready stage parked forever.
            if (excluded.size() >= runners_.size()) {
                if (may_retry_oom_card) {
                    for (const int lane : oom_excluded) excluded.erase(lane);
                    may_retry_oom_card = false;
                } else {
                    // Every lane kept back, and each because its card cannot
                    // plan the stage: no later pass has a lane to offer. The
                    // burrow cannot run this attempt and says so, for the bot
                    // to take the job elsewhere (not "never here": see
                    // Scheduler::score_and_pick on unplannable cards).
                    if (!unplannable.empty() && std::ranges::all_of(excluded, [&](int lane) {
                            return unplannable.count(lane) > 0;
                        })) {
                        ready_pool_.withdraw(original_stage->id());
                        wq.on_stage_failed(original_stage->id(), {ErrorReason::TooLargeHere,
                            "won't fit on this burrow (resolution too large for this GPU, or its plans "
                            "could not be built): no card could build this stage's plans"});
                    }
                    break;
                }
            }
            // Placement reads only plans the workers built. A card they were not asked for (one designated to
            // another job's training) or whose build is not done is "not plannable yet" to it, never traced here: a trace on this
            // thread stops every placement for its length (an ESRGAN tile trace on lane 0, which held another
            // job's reservation, stalled glucose from 18:05 to its SIGTERM, 2026-12-16). Read without tracing
            // (PlanNoTraceScope): a built plan the cache no longer answers is built again by a worker. A
            // composite made above is read here on cards where every member's plan was built, or where every
            // member was asked, none given up, and the composite's own key has a book (so never on a card the
            // workers passed over). A book that does not answer this cohort's sizes is a miss: built by a worker.
            PlacementPlans plans;
            if (stage->id() == original_stage->id()) {
                const auto pooled_id = original_stage->id();
                plans.ready = [this, pooled_id](int cuda) { return plan_built(pooled_id, cuda); };
                plans.missed = [this, pooled_id](int cuda, const PlanNotBuilt&) { rebuild_plan(pooled_id, cuda); };
                plans.read = [this, pooled_id](int cuda) { read_plan(pooled_id, cuda); };
            } else {
                std::vector<StageId> members;
                for (const auto& member : cohort_members) members.push_back(member->id());
                // (the cards every member was asked for: none the workers passed over. On one of those the
                //  cohort needs no member's own plan once its own is built -- a build made ahead, or an
                //  earlier cohort's -- and a member's own build, asked the moment it became ready, may still
                //  be a worker's: test 6's cohort, its plan built 35 ms before it formed, narrowed to single
                //  jobs for the one member whose own plan was 5 ms from done.)
                std::set<int> asked_of_all;
                for (const auto* card : Gpus::instance().all()) {
                    const int cuda = card->cuda_index();
                    // (nor one a member's own build was given up on: its planner threw there)
                    if (std::ranges::all_of(members, [&](const StageId& id) {
                            const auto asked = plan_asked_.find(id);
                            return asked != plan_asked_.end() && asked->second.count(cuda) > 0 &&
                                   !plan_given_up(id, cuda);
                        }))
                        asked_of_all.insert(cuda);
                }
                plans.ready = [this, members, asked_of_all, composite = stage, wide = cohort_members.size()](int cuda) {
                    if (std::ranges::all_of(members, [&](const StageId& id) { return plan_built(id, cuda); }))
                        return true;
                    if (!asked_of_all.count(cuda)) return false;
                    std::lock_guard lock(plan_mu_);
                    return composite_books_.count(composite_key(*composite, cuda, wide)) > 0;
                };
                // (a key unbuilt: built by a plan worker, never here, and the cohort narrows meanwhile; the book
                // the last build on each card made answers what the plan cache no longer remembers)
                const auto width = cohort_members.size();
                adopt_composite_books(*stage, width);
                // (a key unshared is never answered for a composite at placement: no build, the cohort narrows)
                // (only on a card that takes the job now: a composite exists for the pass that made it, so a
                // build where it cannot be placed reads nothing, and a refusing card's "won't fit" is the
                // members' own plans' to tell, built in the background)
                plans.missed = [this, composite = stage, composite_inputs = inputs, cohort = cohort_members,
                                leader = owner](int cuda, const PlanNotBuilt& missing) {
                    if (missing.unshared || !leader) return;
                    for (const auto* card : Gpus::instance().all())
                        if (card->cuda_index() == cuda && !plan_card_accepts(*card, *composite, *leader)) return;
                    build_detached(composite, composite_inputs, cuda, cohort);
                };
                plans.read = [this, composite = stage, width](int cuda) {
                    read_detached(composite_key(*composite, cuda, width));
                };
            }
            auto decision = scheduler_.place(*stage, excluded, false, inputs, unplannable, plans);
            auto* placement = std::get_if<Placement>(&decision);
            if (!placement) {
                // Avoid a card that already failed this stage, but never turn
                // that preference into a permanent ban for a family with only
                // one capable card.
                if (may_retry_oom_card) {
                    for (const int lane : oom_excluded) excluded.erase(lane);
                    may_retry_oom_card = false;
                    continue;
                }
                const auto& reason = std::get<RejectReason>(decision);
                if (!planned_members.empty()) {
                    // An unavailable wide cohort must not hold ready work
                    // behind a transient placement rejection indefinitely.
                    // Try narrower exact plans against the current card state;
                    // if even width one is unavailable, defer normally below.
                    spdlog::info("[sdxl-cohort-plan] width={} unavailable: {}; narrowing",
                                 planned_members.size(), reason.text);
                    if (planned_members.size() > 2) {
                        planned_members.pop_back();
                        planned_epochs.pop_back();
                        planned_claims.clear();
                        for (std::size_t i = 0; i < planned_members.size(); ++i)
                            planned_claims.emplace_back(
                                planned_members[i]->id(), planned_epochs[i]);
                        planned_stage = make_cohort(planned_members, planned_epochs);
                        planned_inputs = planned_stage->retained_inputs(bus_);
                    } else {
                        planned_stage = original_stage;
                        planned_inputs = original_inputs;
                        planned_claims.clear();
                        planned_members.clear();
                        planned_epochs.clear();
                    }
                    rebuild_cohort_exclusions();
                    continue;
                }
                // (Only with no lane excluded is "won't fit" this stage's own:
                // any excluded lane -- OOM-avoided, given up on by plan replay,
                // refused this pass, outside a cohort's, or held for a building
                // priority stage -- may be the one it fits, so it waits for a
                // later pass rather than failing. A lane kept back because its
                // card cannot plan the stage is not one it may fit: placement
                // has already counted that card as unable to run it.)
                const bool only_unplannable_kept_back = std::ranges::all_of(excluded, [&](int lane) {
                    return unplannable.count(lane) > 0;
                });
                if (!reason.transient && only_unplannable_kept_back) {
                    ready_pool_.withdraw(original_stage->id());
                    wq.on_stage_failed(original_stage->id(), {reason.reason, reason.text});
                }
                // A stage that keeps losing placement says why, once per
                // 20 s of waiting: the stale-pool warning above names the
                // job but not the reason, which is what a starvation needs.
                if (reason.transient) log_starving(item, *original_stage, "placement: " + reason.text);
                break;
            }
            const int lane = placement->gpu_index;
            if (lane < 0 || lane >= static_cast<int>(runners_.size()))
                throw std::logic_error("scheduler selected an invalid runner");
            auto& card = Gpus::instance().lane(lane).card();
            std::string reason;
            const auto prepare = [&](const std::shared_ptr<Stage>& candidate) {
                // Placement preparation runs on the host, before the GPU claim.
                // Its helpers must not bill GPU energy from unrelated running work.
                set_stage_load_context(candidate->job_id(), candidate->id(), -1, candidate->attempt_id());
                struct ClearContext { ~ClearContext() { clear_stage_load_context(); } } clear_context;
                std::vector<std::pair<std::string, std::string>> members;
                for (const auto& member : candidate->composite_members())
                    members.emplace_back(member->id(), member->job_id());
                set_stage_timing_members(std::move(members));
                CpuMeter::Scope cpu(candidate->id());
                StageTimingScope accounting(candidate->id(), candidate->job_id(), -1,
                                             StageKind::UNKNOWN, candidate->model_ref().label);
                candidate->prepare_for_claim(Gpus::instance().lane(lane));
            };
            try {
                prepare(stage);
            } catch (const std::exception& error) {
                if (cohort_claims.empty()) throw;
                spdlog::warn("scheduler: SDXL cohort preparation failed; running width one: {}",
                             error.what());
                stage->clear_resource_plan();
                stage = original_stage;
                inputs = original_inputs;
                cohort_claims.clear();
                cohort_members.clear();
                prepare(stage);
            }
            // Revalidate and commit on the physical card before the runner can
            // observe this item. Every sibling lane sees this same claim.
            bool claimed = false;
            try {
                claimed = card.try_claim_stage(
                    *stage, stage_policy_family(*owner, *stage), inputs,
                    Gpus::instance().lane(lane).split_slot(), reason);
            } catch (const std::exception& error) {
                if (cohort_claims.empty()) throw;
                spdlog::warn("scheduler: SDXL cohort claim failed; running width one: {}",
                             error.what());
                stage->clear_resource_plan();
                stage = original_stage;
                inputs = original_inputs;
                cohort_claims.clear();
                cohort_members.clear();
                prepare(stage);
                claimed = card.try_claim_stage(
                    *stage, stage_policy_family(*owner, *stage), inputs,
                    Gpus::instance().lane(lane).split_slot(), reason);
            }
            while (!claimed && cohort_members.size() > 2) {
                // Retry the largest remaining exact width on this same card.
                // Dropped peers remain untouched in ReadyPool.
                stage->clear_resource_plan();
                cohort_members.pop_back();
                cohort_epochs.pop_back();
                cohort_claims.clear();
                for (std::size_t i = 0; i < cohort_members.size(); ++i)
                    cohort_claims.emplace_back(cohort_members[i]->id(), cohort_epochs[i]);
                try {
                    stage = make_cohort(cohort_members, cohort_epochs);
                } catch (const SdxlCohortUnavailable& error) {
                    spdlog::info("scheduler: narrower SDXL cohort skipped: {}", error.what());
                    cohort_claims.clear();
                    break;
                }
                adopt_composite_books(*stage, cohort_members.size());   // (claimed under PlanNoTraceScope)
                inputs = stage->retained_inputs(bus_);
                try {
                    prepare(stage);
                    claimed = card.try_claim_stage(
                        *stage, stage_policy_family(*owner, *stage), inputs,
                        Gpus::instance().lane(lane).split_slot(), reason);
                } catch (const std::exception& error) {
                    spdlog::warn("scheduler: narrower SDXL cohort failed; running width one: {}",
                                 error.what());
                    stage->clear_resource_plan();
                    cohort_claims.clear();
                    break;
                }
            }
            if (!claimed && !cohort_claims.empty()) {
                // A wider execution is only an optimization. If its aggregate
                // exact plan does not fit, immediately preserve admissibility
                // by claiming the original width-one stage on this card.
                stage->clear_resource_plan();
                stage = original_stage;
                inputs = original_inputs;
                cohort_claims.clear();
                prepare(stage);
                claimed = card.try_claim_stage(*stage, stage_policy_family(*owner, *stage), inputs,
                                               Gpus::instance().lane(lane).split_slot(), reason);
            }
            if (!claimed && cohort_claims.empty() && stage != original_stage) {
                stage = original_stage;
                inputs = original_inputs;
                prepare(stage);
                claimed = card.try_claim_stage(*stage, stage_policy_family(*owner, *stage), inputs,
                                               Gpus::instance().lane(lane).split_slot(), reason);
            }
            if (!claimed) {
                log_starving(item, *original_stage, "claim on " + card.device().str() + " refused: " + reason);
                // Admission and exact memory commitments are physical-card
                // decisions. Retrying sibling lanes repeats the same refusal
                // and can starve a different card behind several useless
                // placement passes. Exclude the whole card for this pass;
                // Scheduler::place still falls back on a later tick when it is
                // the only eligible device.
                for (const int sibling : card.lane_indices()) {
                    excluded.insert(sibling);
                    claim_excluded.insert(sibling);
                }
                if (!planned_claims.empty() && cohort_claims.empty()) {
                    // This card already exhausted every cohort width and the
                    // ordinary member claim. Continue elsewhere as width one;
                    // batch-only lane restrictions no longer apply.
                    planned_stage = original_stage;
                    planned_inputs = original_inputs;
                    planned_claims.clear();
                    planned_members.clear();
                    planned_epochs.clear();
                    rebuild_cohort_exclusions();
                }
                continue;
            }
            stage->bind_execution_inputs(inputs);
            for (const auto& member : stage->execution_members())
                Gpus::instance().move_job_reservation(
                    member.job, member.attempt, card.cuda_index());
            // A finished video's encode is claimed: the lane kept for it
            // (Gpu::try_claim_stage) is free for the stages it refused this
            // pass, so another pass comes at once instead of at the next event.
            if (owner && owner->weights_done()) wake();
            struct ClaimRollback {
                Gpu& card;
                const Stage& stage;
                std::shared_ptr<Job> owner;
                bool transferred = false;
                ~ClaimRollback() {
                    if (!transferred) {
                        // Cancellation may race the expensive physical claim
                        // after WorkQueue's terminal sweep observed no row. Mark
                        // the newly-created row before dropping its last claim
                        // so release_stage_claim retires it rather than leaving
                        // a permanent established reservation.
                        for (const auto& member : stage.execution_members()) {
                            const auto member_owner =
                                WorkQueue::instance().get_job_for_stage(member.stage);
                            if (terminal_job(member_owner))
                                Gpus::instance().mark_job_reservations_terminal(
                                    member.job, member.attempt);
                        }
                        card.release_stage_claim(stage.id());
                        stage.clear_resource_plan();
                    }
                }
            } rollback{card, *stage, owner};
            const bool pooled = cohort_claims.empty()
                ? ready_pool_.try_claim(stage->id(), item.enqueued_epoch, lane)
                : ready_pool_.try_claim_cohort(cohort_claims, lane);
            if (!pooled) break;
            if (!runners_[lane]->try_push(stage, item.enqueued_epoch)) {
                if (!cohort_claims.empty()) {
                    ready_pool_.restore_cohort(cohort_claims, lane);
                } else if (!terminal_job(owner)) {
                    ready_pool_.admit(stage, stage->job_id(),
                                      component_group(stage->model_ref().label));
                    wake();
                }
                break;
            }
            if (cohort_claims.empty()) ready_pool_.withdraw(stage->id());
            else ready_pool_.withdraw_cohort(cohort_claims);
            rollback.transferred = true;
            break;
        }
        } catch (const std::exception& error) {
            ready_pool_.withdraw(item.stage->id());
            // Cancellation can release prepared metadata while placement
            // inspects it. It must not terminate the scheduler thread or
            // overwrite the terminal result of that attempt.
            if (!terminal_job(owner))
                wq.on_stage_failed(item.stage->id(), with_prefix(failure_of(error), "stage planning failed: "));
        }
    }
    const auto stale = ready_pool_.stale_report(std::chrono::seconds(30));
    if (stale.stale && now - last_stale_warn_ >= std::chrono::seconds(30)) {
        last_stale_warn_ = now;
        spdlog::warn("scheduler: {} ready stages waiting; oldest job {} has waited {} ms",
                     stale.stale, stale.oldest_job, stale.oldest_ms);
    }
}

void SchedulerDriver::run_prep_on_cpu(const std::shared_ptr<Stage>& s,
                                     std::shared_ptr<HostAdmissionTicket> ticket,
                                     std::optional<std::chrono::steady_clock::time_point> deferred_since) {
    HostPreparationScope preparation_scope(std::move(ticket));
    auto& wq = WorkQueue::instance();
    int home = 0;
    std::uint64_t attempt_id = 0;
    if (auto pj = wq.get_job_for_stage(s->id())) {
        attempt_id = pj->attempt_id();
        const int h = pj->home_gpu();
        if (h >= 0) home = h;
    }
    torch::NoGradGuard no_grad;
    // gpu_index = -1 (CPU sentinel) on the load-context + StageStarted so the LOAD_* / job_event /
    // queue_stages rows surface this work as "CPU" — a prep touches no card. `home` is used ONLY to
    // hand s->run a valid Gpu& for API symmetry (the bake/load is pure CPU and ignores it) + locality.
    set_stage_load_context(s->job_id(), s->id(), -1, attempt_id);
    set_stage_model(s->model_ref().label);
    // Honour the terminal refusal, as GpuRunner does. A cancel can flip this
    // stage terminal between placement and here; running it anyway burns a
    // scarce CPU bake/load permit for the full duration of a bake nobody is
    // waiting on — and the permit is the whole point of the lane being bounded.
    if (!s->set_state(StageState::Running)) {
        spdlog::info("[prep] stage {} (job {}) went terminal before run-start "
                     "— skipping", s->id(), s->job_id());
        clear_stage_load_context();
        return;
    }
    wq.on_stage_started(s->id(), -1);
    try {
        Lane& g = Gpus::instance().lane(home);   // passed for API symmetry; the prep ignores it (pure CPU)
        // A prep touches no card, so no Gpu::Occupancy -- but it IS CPU work,
        // and the CPU meter needs to know whose thread this is: its LOAD_LORA /
        // BAKE_LORA child rows carry this stage's id and get its CPU energy.
        CpuMeter::Scope _cpu(s->id());
        StageTimingScope accounting(s->id(), s->job_id(), -1,
            stage_kind_from_op_tag(s->op_tag()), s->model_ref().label);
        s->run(g, bus_);
        accounting.finish();
        clear_stage_load_context();
        wq.on_stage_complete(s->id());
    } catch (const HostCapacityUnavailable& e) {
        clear_stage_load_context();
        const auto now = std::chrono::steady_clock::now();
        const auto since = deferred_since.value_or(now);
        if (now - since > kHostDeferralLimit) {
            spdlog::warn("[prep] {} refused host RAM for {} s: fails, for another burrow to take ({})", s->id(),
                         std::chrono::duration_cast<std::chrono::seconds>(now - since).count(), e.what());
            wq.on_stage_failed(s->id(), {ErrorReason::HostFull,
                std::string("accept: host RAM for this job's models was not granted in ")
                + std::to_string(kHostDeferralLimit.count()) + " s on this burrow (" + e.what() + ")"});
            return;
        }
        {
            std::lock_guard lock(mu_);
            host_deferred_[s->id()] = HostDeferred{e.pool, e.requested_bytes, s, e.missing_key, e.ticket,
                                                  e.ready_after_publication, e.transaction_can_admit, since};
        }
        if (s->set_state(StageState::Ready))
            spdlog::info("[prep] {} deferred for physical host capacity: {}", s->id(), e.what());
    } catch (const std::exception& e) {
        clear_stage_load_context();
        // A prep whose job was withdrawn while it ran (its cancel poll threw CancelledSignal, or it failed
        // on what the withdrawal took from under it) is not a failure: a prep touches no card, so there is
        // no card fault to tell apart. Said as what it is; the stage is terminal already. (A cancel signal
        // from a prep whose job is NOT withdrawn is a failure like any other: the stage is failed below.)
        // The queue ends the job before it marks the job's stages (work_queue.cpp cancel), and the prep's
        // cancel poll is not under the queue's lock: a cancel signal whose job has ended is the withdrawal
        // too, though this stage is not marked yet.
        const bool cancel_signal = dynamic_cast<const CancelledSignal*>(&e) != nullptr;
        const auto job = wq.get_job_for_stage(s->id());
        const bool marked = work_withdrawn(*s);
        if (marked || (cancel_signal && job && terminal_job(job))) {
            std::string how = marked ? withdrawn_state(*s)
                                     : std::string(job->state() == JobState::Cancelled ? "Cancelled" : "Failed");
            if (how == "Failed" && job)
                how += ": " + failure_head(job->terminal_snapshot().error);
            spdlog::info("[prep] stage {} ({}, job {}) ended: its job was withdrawn ({}){}", s->id(), s->op_tag(),
                         s->job_id(), how,
                         cancel_signal ? std::string{} : " with \"" + failure_head(e.what()) + "\"");
            return;
        }
        spdlog::error("bake-prep stage {} ({}, job {}) failed: {}", s->op_tag(), s->id(), s->job_id(), e.what());
        wq.on_stage_failed(s->id(), with_prefix(failure_of(e), "bake-prep: "));
    }
}

namespace { std::atomic<SchedulerDriver*> g_sched_driver{nullptr}; }
void set_scheduler_driver_instance(SchedulerDriver* d) { g_sched_driver.store(d, std::memory_order_release); }
SchedulerDriver* scheduler_driver_instance() { return g_sched_driver.load(std::memory_order_acquire); }

}  // namespace foxburrow
