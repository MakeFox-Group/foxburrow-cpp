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

#include "foxburrow/failure.hpp"
#include "foxburrow/event_bus.hpp"
#include "foxburrow/content_key.hpp"
#include "foxburrow/gpu_runner.hpp"
#include "foxburrow/scheduler.hpp"
#include "foxburrow/ready_pool.hpp"
#include "foxburrow/owned_tasks.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace foxburrow {
namespace plan { class PlanTaskGroup; }
class ModelPool;
class ModelBase;
class Job;
struct HostAdmissionTicket;

class WorkQueue;

class HostBlockExecutor;

class SchedulerDriver {
public:
    // The cards this driver keeps for a queued video attempt (key
    // "<job>@<attempt>") as of its last tick: the card it drains for it, and a
    // card it also holds while the drain card runs the DiT only by a stream
    // that has no verdict yet (the video may go there instead). Neither starts
    // new work while kept. Empty where it keeps none. Any thread may ask: the
    // slot advert keeps both out for an accepted, unplaced video.
    struct VideoCards {
        std::optional<int> drain;
        std::optional<int> held;
    };
    VideoCards video_cards(const std::string& key) const;
    // Whether the plan replay for `stage` on card `cuda_index` was given up, so
    // placement never offers it that card (stage_could_run_on). Any thread.
    bool stage_plan_given_up(const StageId& stage, int cuda_index) { return plan_given_up(stage, cuda_index); }
    std::shared_ptr<HostBlockExecutor> host_block_executor() const { return host_block_executor_; }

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

    // THE TAGGERS (see Gpu, "THE CARD'S TAGGER"). Seats the tagger of every
    // tagging card and waits until each is loaded or has failed: startup,
    // after the cards' budgets are sealed and before start(), so the burrow
    // counts its taggers from its first advert. A tagger that could not be
    // seated is tried again by the scheduler's passes.
    void seat_taggers();

    // Has the scheduler make a pass now, for a change no event announces (a
    // card's tagger has just been withheld for its training job, from inside
    // that job's planning).
    void request_pass() { wake(); }

private:
    void loop();
    // Each pass: a tagger withheld for a training job gives up its seat once
    // its tag jobs are done; a tagging card without its tagger is seated
    // again, BEFORE this pass places any other work on the card.
    void reconcile_taggers();
    // Seats one card's tagger: the reservation is claimed here, on the
    // calling thread; the load runs on the tagger lane's thread. `prepared`
    // is the tagger's host source when the caller already has it.
    bool seat_tagger(Gpu& card, std::shared_ptr<ModelBase> prepared,
                     std::shared_ptr<std::promise<void>> done = {});
    // Loads a card's tagger into the seat it holds (Claimed), on the tagger
    // lane's thread. `held` is the hold on that lane, taken by the caller
    // before the seat was claimed.
    bool load_tagger(Gpu& card, std::shared_ptr<ModelBase> prepared,
                     std::shared_ptr<std::promise<void>> done, std::shared_ptr<Lane::BusyHold> held);
    // Takes a card's tagger off it and releases its seat, on the tagger
    // lane's thread, for a seat that has begun to leave
    // (Gpu::begin_tagger_leave). `loaded`: the seat held a loaded tagger;
    // `resize`: it leaves to be taken again at another size. For the log.
    void unload_tagger(Gpu& card, std::shared_ptr<Lane::BusyHold> held, bool loaded, bool resize);
    // A ready tag stage goes to the least loaded tagger that can run it and
    // queues there, or fails at once when the burrow has no tagger for it.
    void place_tag_stage(const std::shared_ptr<Stage>& stage, const std::shared_ptr<Job>& owner);
    void reconcile_video_demand(WorkQueue& wq);
    // Sets each card's image-family drain (Gpu::image_family_demanded) from the
    // bot's count of jobs that wait with no opening anywhere, and the accepted
    // jobs here that have no card yet.
    void reconcile_image_family_demand(WorkQueue& wq);
    // Raw images at the LLM endpoint (owner, 2026-10-16): each exclusive EMBED
    // job is given a card, which finishes the jobs reserved on it and starts
    // nothing else until no EMBED is pending for it.
    void reconcile_embed_exclusive(WorkQueue& wq);
    void reconcile_train_demand(WorkQueue& wq);
    void run_stage_pool_tick(WorkQueue& wq);   // all ready GPU stages use this dispatch path
    void run_prep_on_cpu(const std::shared_ptr<Stage>& s,
                         std::shared_ptr<HostAdmissionTicket> ticket = {},
                         std::optional<std::chrono::steady_clock::time_point> deferred_since = {});  // off-GPU CPU bake (no set_busy/bump_pending)
    void wake();

    EventBus&                events_;
    foxburrow::StageBus&     bus_;
    std::chrono::seconds     reap_ttl_;
    std::chrono::seconds     stall_deadline_;
    Scheduler                scheduler_;
    std::vector<std::unique_ptr<GpuRunner>> runners_;
    // One runner per tagging card, by cuda index, on the card's tagger lane.
    // Not among runners_: nothing that walks the scheduler's lanes sees them.
    std::unordered_map<int, std::unique_ptr<GpuRunner>> tagger_runners_;
    // Cards whose seating or unseating is queued or running on the tagger
    // lane's thread. Set by the tick (or startup) thread, cleared by the task.
    std::unordered_map<int, std::shared_ptr<std::atomic<bool>>> tagger_task_;

    ReadyPool                ready_pool_;
    // Rate-limiter timestamp for the ready-pool staleness alarm (driver-loop-only access, like accept_pins_).
    std::chrono::steady_clock::time_point last_stale_warn_{};
    mutable std::mutex       mu_;
    std::condition_variable  cv_;
    std::atomic<bool>        wake_pending_{false};
    // Earliest outstanding SDXL coalescing deadline. Guarded by mu_; the
    // event loop includes it in its condition-variable wake time.
    std::optional<std::chrono::steady_clock::time_point> next_cohort_deadline_;
    // The earliest time a build made ahead of its job's preparation is asked again (steady clock ticks; 0:
    // none), set by each pass for the loop's wait.
    std::atomic<std::chrono::steady_clock::rep> ahead_again_wake_{0};
    // Owned CPU tasks release their lane permits before waking placement.
    std::atomic<std::size_t> bake_in_flight_{0};
    std::size_t              bake_lane_limit_{2};
    // Symmetric bounded off-GPU CPU clean-checkpoint disk-load lane (op_tag "*_load"): same dispatch
    // discipline as the bake lane; advertises the "cpu_load" slot (free = limit − in_flight).
    std::atomic<std::size_t> load_in_flight_{0};
    std::size_t              load_lane_limit_{2};
    std::atomic<std::size_t> warm_in_flight_{0};   // see try_begin_warm
    std::atomic<bool>        stop_{false};
    std::atomic<bool>        healthy_{false};
    std::thread              thread_;
    std::shared_ptr<HostBlockExecutor> host_block_executor_;
    OwnedTasks               prep_tasks_;   // joined before runners and dependencies are destroyed
    struct HostDeferred {
        ModelPool* pool = nullptr;
        std::size_t bytes = 0;
        std::weak_ptr<Stage> stage;
        std::optional<ContentKey> missing_key;
        std::shared_ptr<HostAdmissionTicket> ticket;
        std::function<bool()> ready_after_publication;
        std::function<bool()> transaction_can_admit;
        // When the preparation was first refused: kept through its retries.
        std::chrono::steady_clock::time_point since{};
    };
    // A preparation refused host RAM is tried again when room can be made. One
    // that is still refused this long after its first refusal fails as a
    // capacity refusal ("accept:"), and the bot gives the job to another
    // burrow: it does not wait here for ever (owner, 2026-11-27).
    static constexpr std::chrono::seconds kHostDeferralLimit{60};
    std::unordered_map<StageId, HostDeferred> host_deferred_;
    // PLAN REPLAYS RUN ON THEIR OWN THREADS. One stage's first plan on a card
    // can take seconds (a training segment replays a whole optimiser step),
    // and nothing else is placed while the tick is inside it: every tag job of
    // the burrow waited 9.5 s at each segment boundary (glucose, 2026-10-08).
    // The tick only queues replays and reads their results.
    struct PlanBuild {
        std::unordered_map<int, bool> cards;   // cuda index -> its replay has finished
        // cards whose build from phantoms ended with plans: the ordinary build that follows says whether the
        // forecast planned the sizes the stage really got (GET /plan ahead: hit, retraced)
        std::unordered_set<int> forecast_built;
        // cuda index -> the outputs of the plan placement takes when the card has room (neither streamed nor
        // tiled, else the first), of the build that ended last with plans, from likenesses or real inputs: what a stage after this one is planned from
        // while this one is not placed (planned_output_of)
        std::unordered_map<int, std::vector<PlannedOutput>> planned_outputs;
        std::size_t outstanding = 0;           // replays queued or running
        bool wake_on_done = false;             // a tick passed over the stage: its last replay wakes the next
        // Cards whose replay threw (or was skipped): asked again by the next
        // pass (a card that was being defragmented, a file not yet prepared).
        // A card whose replay has thrown kPlanReplayAttempts times running is
        // given up for this stage, which is then placed on its other cards;
        // with no card left it fails with the last error.
        std::vector<int> again;
        std::unordered_map<int, int> failures;   // cuda index -> throws in a row
        // cuda index -> times in a row placement found the built plan unreadable (rebuild_plan; a whole read,
        // read_plan, ends the row); given up as a throw is after kPlanReplayAttempts (a key that moves faster
        // than its build would loop for good)
        std::unordered_map<int, int> rebuilds;
        std::unordered_set<int> given_up;        // cuda indices
        // Cards on which a replay made ahead of the stage's turn did not
        // succeed: not made ahead again, and asked for in the ordinary way
        // once the stage is ready.
        std::unordered_set<int> ahead_failed;
        // Cards whose build from likenesses ended ahead of the job's preparation (PlannedBeforePreparation: a
        // job's prepared metadata is published a moment after its first stage starts): asked ahead again at
        // the time given, each time after twice as long, kAheadUnpreparedAsks times in all; then as any
        // replay made ahead that did not succeed. cuda index -> when, and how often it has been so.
        std::unordered_map<int, std::chrono::steady_clock::time_point> ahead_again_at;
        std::unordered_map<int, int> ahead_unprepared;
        // Cards whose replay was a BACKGROUND one (asked while the card refused the job: D2, so that placement
        // can tell "won't fit anywhere" from "not plannable yet") and threw. Never given up for that, never
        // waited for: asked again once the card takes the job, as an ordinary replay.
        std::unordered_set<int> background_failed;
        // The stage's wait for such cards alone, every card that takes it given up, was said (once a hold: reset
        // when a card is back to take it).
        bool held_for_refusing_noted = false;
        // cuda index -> the replay (PlanTask::id) queued or running on that
        // card for this build. A replay that returns and is not the one named
        // here counts for nothing: it was written off when its card went
        // offline (start_plan_builds: a replay on a card that has stopped
        // answering never returns, and its stage would wait for it for good),
        // or it belongs to a build of this stage that has since been replaced.
        std::unordered_map<int, std::uint64_t> task_of;
        Failure error;   // the replay's failure that gave the last card up (its reason and text)
    };
    // What a pass does with each pooled stage's plans.
    struct PlanStatus {
        std::unordered_set<StageId> building;                // not placed by this pass
        std::unordered_map<StageId, Failure> failed;         // fails with this error
        std::unordered_map<StageId, std::unordered_set<int>> given_up;   // cards (cuda) it is not placed on
    };
    // What a plan task is for, in the order the workers take them (each class first in, first out):
    //  Fanout      part of a build a worker is already running (plan::plan_each): its asker waits for it
    //  Placement   a ready stage's replay on a card that takes the job, and a composite's build: placement
    //              waits for these
    //  Ahead       a stage replayed before its turn (a training job's next segment): a saving, nothing waits
    //  Background  a ready stage's replay on a card that refuses the job now (PlanBuild::background_failed)
    //  Probe       a key verified at a size no job has asked yet
    // A class after Placement never takes the last free plan thread (may_run_locked), so a replay placement
    // waits for always finds one. The class is the task's, never the job's: an admin's job has none of its own.
    enum class PlanTaskClass : std::uint8_t { Fanout, Placement, Ahead, Background, Probe };
    static constexpr std::size_t kPlanTaskClasses = 5;
    // What a build that traced asked, for the choice of its probes: the keys and their symbols' names
    // (PlanProbe's), their family and op, and the sizes the build asked itself.
    struct ProbeSelection {
        std::vector<std::string> keys, symbols;
        std::string family, op;
        std::vector<std::pair<std::string, std::int64_t>> shape;   // (the job's: Job::probe_shape)
        std::vector<std::vector<std::int64_t>> built;
        std::vector<std::pair<std::string, std::vector<std::int64_t>>> own;   // (each with its key: PlanProbe::own)
    };
    struct PlanTask {
        std::shared_ptr<Stage> stage;
        int lane = -1;
        std::vector<torch::Tensor> inputs;
        PlanTaskClass klass = PlanTaskClass::Placement;
        // (Fanout: the group this worker helps with; no stage, no PlanBuild)
        std::shared_ptr<plan::PlanTaskGroup> group{};
        std::uint64_t id = 0; // unique; see PlanBuild::task_of
        // A composite's build (build_detached): no PlanBuild; its answers land in the plan cache and its book
        // in composite_books_, where the next placement pass reads them. The key (composite_key) it is
        // deduplicated by while queued or running, and the members it is built for (none ended, or it is not).
        std::string detached{};
        std::vector<std::shared_ptr<Stage>> members{};
        // A composite's build made while its cohort still waits for peers (plan_cohort_ahead): members not
        // ready yet stand in it with likenesses of the first member's inputs, so it runs under PlanAheadScope;
        // one never read is no miss of its key. `cohort_asked`: its entry of cohort_ahead_asked_, so a build
        // that ended ahead of a peer's preparation is asked again.
        bool cohort_ahead = false;
        std::string cohort_asked{};
        // An Ahead build whose inputs hold phantoms (the producers' planned outputs: forecast_inputs): it runs
        // under PlanAheadScope and warms the plan cache and the stage's book only; whatever it ends with, the
        // stage is built again, in the ordinary way, when it is ready and its inputs are real.
        bool forecast = false;
        // A coverage probe (PlanTaskClass::Probe): the stage planned at these sizes for the plan cache alone
        // (Stage::resource_plans_for_inputs' `probe`); no PlanBuild. `probe_id`: what it is deduplicated by
        // while queued or running (probe_queued_).
        std::shared_ptr<const plan::PlanProbe> probe{};
        std::string probe_id{};
        // The choice of a build's probes (also PlanTaskClass::Probe, so off the build's own path): which of
        // the history's sizes would still be traced, most asked first, at most kProbesPerBuild.
        std::shared_ptr<const ProbeSelection> select{};
    };
    static constexpr std::size_t kProbesPerBuild = 64;
    // under plan_mu_: the probes that ran (key, card and sizes: traced, covered or refused for those sizes;
    // not asked again), and the Probe-class tasks running (one at a time: a probe's trace is CPU beside its
    // own job's host thread).
    std::unordered_set<std::string> probe_done_;
    std::unordered_map<StageId, int> probe_misses_;   // (under plan_mu_: a stage's probes refused in a row)
    // under plan_mu_: the stages whose sizes the binding history has counted (once a stage, whatever its cards)
    std::unordered_set<StageId> bindings_noted_;
    std::size_t probes_running_ = 0;
    // under plan_mu_: the probes queued or running (key and sizes), and the stages whose probes were refused
    // (their planner cannot make one: asked no more).
    std::unordered_set<std::string> probe_queued_;
    std::unordered_set<StageId> probe_refused_;
    // A training segment is capturing its step graphs (start_plan_builds, each pass): no probe starts.
    std::atomic<bool> captures_settling_{false};
    // A group whose asker has every answer: its entries still queued are dropped (plan::PlanFanout::retire).
    void retire_plan_group(const std::shared_ptr<plan::PlanTaskGroup>& group);
    // (tick thread only) the pending stages whose reason for not being planned ahead has been counted.
    std::unordered_set<StageId> ahead_unavailable_noted_;
    // A composite's identity for its builds: its op, card and width (a narrower cohort is another composite).
    static std::string composite_key(const Stage& composite, int cuda, std::size_t width);
    // Queues `composite`'s plan build on card `cuda` for a plan worker (placement found a key unbuilt: it never
    // traces on the placing thread). Any thread; the tick starts a worker for it. A composite whose builds
    // ran or threw kPlanReplayAttempts times without it being read (a key moving faster than its build) is not
    // built again until it is read or jobs end (each end takes one off the count): its cohort narrows meanwhile.
    // A miss on an unshared key builds nothing (PlanNotBuilt::unshared: never answered for a composite).
    // `ahead_of`: set for a build made ahead (plan_cohort_ahead: the cohort's entry of cohort_ahead_asked_).
    // An ordinary build whose key has one made ahead still queued takes its place, with the formed cohort's
    // own members and inputs, in the Placement class: what placement waits for never waits behind the Ahead
    // class. What came of it: Queued; Busy (the key is being built: ask again shortly); Refused (given up
    // until it is read, no lane, or planning has stopped: asking again changes nothing).
    enum class DetachedAsk : std::uint8_t { Queued, Busy, Refused };
    DetachedAsk build_detached(std::shared_ptr<Stage> composite, std::vector<torch::Tensor> inputs, int cuda,
                        std::vector<std::shared_ptr<Stage>> members, const std::string* ahead_of = nullptr);
    // A cohort that may form: its composites, at every width from all of `stages` down to two (a cohort
    // narrows to what a card takes), are planned on `lane`'s card before it forms, so the pass that forms
    // it reads a built plan (plan item 2.5c). Asked where a cohort can be seen coming: while its members'
    // producers still run (the pass that plans pending stages ahead), and while it waits for peers at its
    // barrier (`stages` then: the ready members, then the peers it waits for).
    // `forecast`: asked from the pass that plans ahead; each of the two askers keeps its own entry of
    // cohort_ahead_asked_, so what one could not have built yet is still asked by the other.
    // `member_inputs`: per member of `stages`, the inputs the asker knows for it (the first's always; a
    // member with none takes the first's, and a ready member its own from the bus).
    void plan_cohort_ahead(const std::vector<std::shared_ptr<Stage>>& stages, int lane,
                           const std::vector<std::vector<torch::Tensor>>& member_inputs, bool forecast);
    // (tick thread only) Pairs of pending stages found to fuse (sdxl_denoise_fusion_compatible: a pair that
    // fuses stays so), so the pass that plans ahead asks each pair once; and the pairs found not to, each
    // with when it is compared again (a peer's prompt may have been encoded since).
    std::unordered_set<std::string> cohort_pairs_fusing_;
    std::unordered_map<std::string, std::chrono::steady_clock::time_point> cohort_pairs_apart_;
    // (tick thread only) The pending stages asked ahead from likenesses, each with those inputs (likenesses
    // all: no tensor kept) and whether it may fuse into a cohort: a stage asked once is not worked out again
    // at every pass, only kept (and, a cohort candidate, offered to the cohort pass) until it is ready.
    struct AskedAhead {
        std::vector<torch::Tensor> inputs;   // (kept for what asks again: every likeness exact, fb::likeness)
        bool cohort = false;
        bool chained = false;   // (an input the likeness of a producer not placed then: its card was a guess)
        std::vector<bool> chained_inputs{};   // (which of them)
    };
    static constexpr int kAheadUnpreparedAsks = 5;
    std::unordered_map<StageId, AskedAhead> asked_ahead_;
    // What a stage not placed yet will publish in `slot`: the output the stage itself declares
    // (Stage::declared_output), else what the plan placement takes with room declares (PlanBuild::
    // planned_outputs), on `first_cuda` if a build ended there, else on its lowest card. None otherwise, and
    // `why` says which: "producer_not_planned" (no build of it has ended with plans),
    // "producer_outputs_undeclared" (that plan declares no such slot). (tick thread.)
    std::optional<std::pair<PlannedOutput, int>> planned_output_of(const Stage& producer, int slot, int first_cuda,
                                                                   std::string_view& why);
    // (tick thread only) The pending stages whose chain stopped at a producer, said once each with the reason.
    std::unordered_set<std::string> ahead_chain_noted_;
    // Placement read `composite` whole on `cuda`: its builds are no longer in a row. Any thread.
    void read_detached(const std::string& key);
    // Gives `composite` (of `width` members) the book its key's last build on each card made. Any thread.
    void adopt_composite_books(const Stage& composite, std::size_t width);
    struct DetachedBuild { int cuda = -1; std::uint64_t task = 0; };
    std::unordered_map<std::string, DetachedBuild> detached_builds_;   // under plan_mu_: queued or running
    std::unordered_map<std::string, int> composite_misses_;  // under plan_mu_: key -> builds since last read
    // (under plan_mu_) The cohorts asked ahead, by card, width and members (in id order: a cohort is asked
    // once whichever member's pass asks), each with when it may be asked again: never once its build is
    // queued or ended for good; after 50 ms when it could not be queued (a peer's conditioning not published,
    // its key being built for another cohort); after `wait`, doubled each time and never past
    // kCohortAheadLongestWait, when its build ended with nothing for a reason that may pass (a peer not
    // prepared, no plan, its card not answering). An entry is dropped a minute after it was first asked (no
    // barrier lasts that long), when the map has grown. And the keys whose book a build made ahead left, until
    // the cohort reads it or an ordinary build of the key replaces it.
    struct CohortAsked {
        std::chrono::steady_clock::time_point first, next;
        std::chrono::milliseconds wait{100};
        std::string said{};   // (what came of the last ask, said when it changes)
    };
    static constexpr std::chrono::milliseconds kCohortAheadLongestWait{1600};
    std::unordered_map<std::string, CohortAsked> cohort_ahead_asked_;
    std::unordered_set<std::string> cohort_ahead_built_;
    std::unordered_set<std::string> composite_given_up_;  // under plan_mu_: keys whose give-up was said, until read
    // under plan_mu_: key -> the answers its builds made, given to each composite of that key (PlanBook): a
    // build's own, every one, then those the key had before, in no order, to kCompositeBookAnswers in all.
    // One key serves cohorts of many sizes and layouts, so a build does not drop another cohort's answers;
    // one of an older template generation is refused where it is read (unbuilt), never served.
    static constexpr std::size_t kCompositeBookAnswers = 64;
    std::unordered_map<std::string, std::shared_ptr<const PlanBook>> composite_books_;
    // Starts one plan worker if the limit allows (plan_mu_ held; tick thread). False when one cannot start.
    bool start_plan_worker_locked(std::size_t limit);
    // A task of `klass` may start now (plan_mu_ held; asked by a worker that counts itself idle): always for
    // what a build or placement waits for, else only while one more busy worker leaves a thread under plan_limit_.
    bool may_run_locked(PlanTaskClass klass) const;
    // The first class with a task queued that may start now, if any (plan_mu_ held).
    std::optional<PlanTaskClass> runnable_locked() const;
    // The tasks queued that a build or placement waits for (plan_mu_ held): a thread is started for each.
    std::size_t waited_for_queued_locked() const {
        return plan_queue(PlanTaskClass::Fanout).size() + plan_queue(PlanTaskClass::Placement).size();
    }
    std::deque<PlanTask>& plan_queue(PlanTaskClass klass) { return plan_queues_[static_cast<std::size_t>(klass)]; }
    const std::deque<PlanTask>& plan_queue(PlanTaskClass klass) const {
        return plan_queues_[static_cast<std::size_t>(klass)];
    }
    // plan::plan_each's group, queued for up to `helpers` workers (any plan worker thread).
    void submit_plan_group(std::shared_ptr<plan::PlanTaskGroup> group, std::size_t helpers);
    std::uint64_t            plan_task_serial_ = 0;   // under plan_mu_
    std::mutex               plan_mu_;        // a leaf: nothing else is taken under it
    std::condition_variable  plan_cv_;        // the workers: a task is queued, or stop
    std::condition_variable  plan_done_cv_;   // the tick: a stage's last replay has finished
    std::unordered_map<StageId, PlanBuild> plan_builds_;
    // The cards each pooled stage has been queued for (tick thread only), so
    // that a tick decides what to queue without holding plan_mu_.
    std::unordered_map<StageId, std::unordered_set<int>> plan_asked_;
    // One queue ordered by class, then first in first out (PlanTaskClass). A Background replay is moved to
    // Placement by the pass that finds its card taking the job.
    std::array<std::deque<PlanTask>, kPlanTaskClasses> plan_queues_;
    // The thread limit the last pass set (under plan_mu_): may_run_locked.
    std::size_t              plan_limit_ = 2;
    // The workers: started by the tick when a replay would otherwise wait for
    // a thread, gone again after half a minute without work (a thread that
    // has planned on a card keeps that card's library handles while it lives).
    OwnedTasks               plan_workers_;     // tick thread; joined by stop()
    std::size_t              plan_threads_ = 0; // workers alive
    std::size_t              plan_idle_ = 0;    // of those, waiting for a task
    bool                     plan_stop_ = false;
    // Has every ready stage's resource plans replayed on every eligible card
    // by the plan workers, never on this thread, and says which stages this
    // pass leaves alone (their replays are still running: the last one wakes
    // the pass that places them) and which fail.
    PlanStatus start_plan_builds(const std::vector<PooledStage>& pending);
    void plan_worker();
    // Whether a plan worker has replayed this stage on this card.
    bool plan_built(const StageId& stage, int cuda_index);
    // Placement found the stage's built plan for that card no longer remembered (PlacementPlans::missed): the
    // card is asked again by the next pass.
    void rebuild_plan(const StageId& stage, int cuda_index);
    // Whether `card` takes `owner`'s `stage` now, as plan builds read it (tick thread: it reads
    // video_drain_card_). A training stage is taken by its designated card (start_plan_builds asks no other);
    // a video's drain card is taken as accepting, its plan wanted ready by the time it frees (owner,
    // 2026-10-16); otherwise Gpu::accepts_job_family. The one test of start_plan_builds' ask, rebuild_plan and
    // a composite's missed builds, so that what placement waits for and what is rebuilt agree.
    bool plan_card_accepts(const Gpu& card, const Stage& stage, const Job& owner) const;
    // Placement read `stage`'s plans whole on the card: its rebuilds there are no longer in a row. Any thread.
    void read_plan(const StageId& stage, int cuda_index);
    // Whether that card's replay for the stage kept throwing and was given up
    // (the stage is never placed there).
    bool plan_given_up(const StageId& stage, int cuda_index);
    std::unordered_set<StageId> lane_full_logged_;   // tick thread only
    std::unordered_map<StageId, long> stale_logged_;  // tick thread only: last 20 s bucket a [starving] line covered
    // Pre-first-stage card ownership for queued video attempts. The durable
    // Gpu reservation takes over after the first successful physical claim;
    // this map prevents image admission from reopening during decomposition,
    // CPU preparation, or a transient placement refusal before that claim.
    std::unordered_map<std::string, int> video_drain_card_;
    // video_drain_card_ and the live holds of video_hold_card_ as the last
    // tick left them, for other threads (video_cards).
    mutable std::mutex video_drain_published_mu_;
    std::unordered_map<std::string, VideoCards> video_cards_published_;
    // Video attempt -> the last card held for it while its drain card (one
    // that only streams the DiT) had no verdict yet. For the log only: the
    // hold itself is recomputed every tick.
    std::unordered_map<std::string, int> video_hold_card_;
    std::unordered_map<std::string, int> embed_hold_card_;   // exclusive EMBED attempt -> card held for it

    // Event subscriptions held so we can unsubscribe at shutdown.
    SubscriberId sub_job_submitted_ = 0;
    SubscriberId sub_stage_ready_   = 0;
    SubscriberId sub_gpu_ready_     = 0;
    SubscriberId sub_gpu_online_    = 0;
    SubscriberId sub_gpu_offline_   = 0;
    SubscriberId sub_job_done_      = 0;
    SubscriberId sub_job_failed_    = 0;
    SubscriberId sub_job_cancelled_ = 0;
    SubscriberId sub_config_reloaded_ = 0;
};

// §S.6.2 process-lifetime accessor so the credit-grant builder (StatusBroadcaster) can read
// the ReadyPool resident-demand without threading the driver through http_server.
void set_scheduler_driver_instance(SchedulerDriver* d);
SchedulerDriver* scheduler_driver_instance();

}  // namespace foxburrow
