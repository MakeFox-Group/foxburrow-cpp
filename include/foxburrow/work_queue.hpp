// WorkQueue — single queue with two ports (Jobs + Stages).
//
// Per ARCHITECTURE.md §1.7. Replaces foxburrow::JobStore (job_store.hpp)
// + foxburrow::StageScheduler (stage_scheduler.hpp) when consumers
// finish migrating. For now now THE only abstraction.

#pragma once

#include "foxburrow/event_bus.hpp"
#include "foxburrow/events.hpp"
#include "foxburrow/job.hpp"
#include "foxburrow/stage.hpp"
#include "foxburrow/wire_words.hpp"

#include <chrono>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace foxburrow {
class StageBus;
class Lane;
}

namespace foxburrow {

class QueueUnavailable final : public std::runtime_error {
public:
    QueueUnavailable() : std::runtime_error("scheduler unavailable (capacity)") {}
};

// Result of a Stage's output publication, looked up by downstream
// stages via OutputRef. The bus stores actual tensors; this is the
// per-stage state the WorkQueue tracks (which outputs have been
// published).
struct StageBookkeeping {
    std::shared_ptr<Stage> stage;
    std::weak_ptr<Job> owner;   // immutable attempt that admitted this stage
    std::uint32_t admission_generation = 0;
    // Counts of outputs (slot → published count). When a downstream
    // input's referenced slot has count > 0, the input is satisfied.
    std::unordered_map<int, int> published;
    // The logical lane assigned in the inbox transaction; retained after
    // completion for consumer locality. A requeue clears it before placement.
    int exec_gpu = -1;
    // When this stage began executing (set by on_stage_started; epoch until then).
    // The stall watchdog needs a LIVENESS signal, and this is it: a job whose
    // stages keep starting and finishing is progressing, however long it takes
    // in total. Without it the watchdog was a cap on total job wall-clock from
    // DAG admission — which force-fails healthy video renders and, on a busy
    // burrow, ordinary work that merely waited in the pool.
    std::chrono::steady_clock::time_point started_at{};
    // When this stage FINISHED (set by on_stage_complete; epoch until then).
    // The watchdog needs both edges: measuring a between-stages gap from the
    // previous stage's START counts that stage's whole runtime as gap, so a
    // 20 s stage that completed a moment ago reads as a 20 s stall.
    std::chrono::steady_clock::time_point finished_at{};
    std::string op_tag;   // cached for the watchdog's per-op expectation
};

class WorkQueue {
public:
    static WorkQueue& instance();
    static void       reset_for_tests();

    // Wire to the shared EventBus so JobSubmitted / StageReady / etc.
    // are published as state changes happen. Idempotent.
    void attach(EventBus& bus);
    void detach();

    // Wire to the shared StageBus so admit_stage_dag can pre-declare
    // every Stage's output slots (consumer counts come from
    // OutputDecl). Without this, publish() finds refcount=0 and drops
    // the tensor — which then surfaces as "Expected a proper Tensor
    // but got None" in the downstream stage's take().
    void attach_stage_bus(foxburrow::StageBus& bus);
    void detach_stage_bus();

    // ------- Job submission (HTTP / WS / REST handlers) -------
    // The driver owns admission. The check and submit installation share mu_,
    // so a request racing a stopped driver cannot install another queued job.
    // Hold only while publishing request metadata and calling submit. Closing
    // admission waits for this transaction before rejecting later requests.
    [[nodiscard]] std::unique_lock<std::mutex> acquire_admission();
    void set_accepting(bool accepting);
    bool accepting() const;
    void submit(std::shared_ptr<Job> job);
    // A claim for a job that may already be here, asked BEFORE anything of
    // the claim is checked: a job that is running is kept as it is, and a
    // finished one whose result is still held has that result said again
    // (JobDone is published, as submit does for the same case). The caller
    // then only points the job's reports at the claiming session; no new job
    // is made, so nothing of a new job (its payload, its model, room for it)
    // is asked. Nothing: the id is free, or its job ended with nothing kept,
    // and the claim is a claim for new work. Throws QueueUnavailable like
    // submit.
    enum class Reclaimed { Nothing, Running, Result };
    Reclaimed reclaim(const JobId& id);
    // Cancel only the owner observed by the caller. Offline handling also
    // requires a current assignment/pin on the failed logical lane, checked
    // under the same lock as the terminal transition.
    bool cancel(const Job& expected_attempt, std::optional<int> required_lane = std::nullopt);

    // ------- Stage admission (called by StageDecomposer::decompose) -------
    // Returns false without installing anything if the exact attempt went
    // terminal or was replaced while decompose ran outside the queue lock.
    bool admit_stage_dag(const Job& expected_attempt,
                         std::vector<std::shared_ptr<Stage>> stages);

    // ------- Lookups -------
    std::shared_ptr<Job>   get_job(const JobId& id) const;
    // Resolve the admitted owner, never a replacement with the same public ID.
    std::shared_ptr<Job>   get_job_for_stage(const StageId& id) const;
    std::vector<std::shared_ptr<Job>> jobs_on_execution_lane(int lane) const;
    int                    stage_exec_gpu(const StageId& id) const;  // GPU a stage ran on; -1 if unknown
    // The lane a job's currently-RUNNING stage executes on; -1 when none is
    // running (between stages, pooled, not started). The torch victim filter
    // uses it to spare a peer whose progress is physically on ANOTHER card —
    // its book entry here is a charge, not occupancy.
    int                    job_running_exec_gpu(const JobId& job) const;

    // All known jobs (admin / status endpoints). Optional filters: any
    // unset filter matches everything.
    std::vector<std::shared_ptr<Job>> list_jobs(
        std::optional<JobState> state_filter = std::nullopt,
        std::optional<JobKind>  kind_filter  = std::nullopt) const;

    // Scheduler-facing iteration.
    // Jobs waiting for the scheduler to
    // call StageDecomposer::decompose + admit_stage_dag.
    std::vector<std::shared_ptr<Job>>   jobs_needing_decomposition() const;
    std::vector<std::shared_ptr<Stage>> ready_stages() const;
    bool has_ready_preparation() const;
    std::vector<ComponentDemandSnapshot::Entry> unfinished_component_consumers() const;
    // The certain next uses of `card`'s resident components: for each payload, how many
    // unfinished stages of live jobs that have not started yet declare it in their keep-set on
    // that card -- pending or ready ones anywhere, assigned ones only when assigned to this card.
    // Evicting one of these is a reload already owed, not a guess about demand. Not counted:
    // `exclude_stage` (the stage asking), and every stage of `exclude_job` (a job's own later
    // stages cannot start before the asking one finishes). Empty, with no queue walk, when the
    // card holds nothing with a payload.
    UpcomingComponentUses upcoming_component_uses(const Gpu& card, const StageId& exclude_stage = {},
                                                  const JobId& exclude_job = {}) const;
    std::vector<std::shared_ptr<Stage>> stages_of(const JobId& job_id) const;

    // Called with the runner inbox locked, before work becomes observable.
    bool assign_stage(const Stage& expected_stage, const Lane& execution_lane,
                      std::uint64_t claim_epoch);
    bool assign_stage_cohort(const std::vector<std::shared_ptr<Stage>>& stages,
                             const Lane& execution_lane,
                             const std::vector<std::uint64_t>& claim_epochs);

    // Runner calls this just before invoking Stage::run so the
    // StageStarted catalog event fires with the actual execution GPU.
    void on_stage_started(const StageId& id, int gpu_index);
    bool start_stage_cohort(const std::vector<std::shared_ptr<Stage>>& stages,
                            int gpu_index);

    // Called by the runner after Stage::run completes successfully.
    // Marks the stage Done, increments published counts for its
    // declared outputs, promotes downstream stages to Ready when all
    // their inputs have been published, and emits StageDone /
    // StageReady events.
    void on_stage_complete(const StageId& id);

    // Called by the runner on Stage::run failure. Cascades — every
    // remaining un-Done stage of the same job becomes Failed.
    void on_stage_failed(const StageId& id, std::string error);

    // Return a stage to the READY pool instead of cascade-failing its job. Called by
    // the runner when in-place OOM retry is exhausted on ONE card: the card is taken
    // offline locally and the stage is re-placed on a healthy one, so a single bad GPU
    // costs one stage's work rather than the whole job (and, before the announce fix,
    // the whole burrow). Resets Running/Assigned -> Ready and clears exec_gpu so the
    // placer doesn't charge producer-locality to the card we just offlined.
    //
    // Returns FALSE — caller must fall back to on_stage_failed — when the stage is
    // absent, already terminal, or has exhausted Stage::kMaxRequeues. The stage's
    // inputs survive in its take_or_cached cache (the bus slots are consumed), and
    // take_or_cached migrates them to whichever device the re-run lands on.
    bool requeue_stage(const StageId& id);

    // Called by the runner after Job::run completes (atomic jobs) or
    // by the FinalizeStage's promotion path (composite jobs). Sets
    // result + state and emits JobDone. Every callback must retain the original
    // Job; reusable public IDs alone cannot authorize an asynchronous write.
    void on_job_complete(const Job& expected_attempt, JobResult result);
    void on_job_failed(const Job& expected_attempt, std::string error);

    // Bot/REST acknowledges receipt of the result body. The daemon
    // frees `result.bytes` immediately (metadata stays for metadata_ttl
    // so polling /jobs/<id> still works). Returns true only when the exact
    // completed result version was still present and was released.
    bool release_result(const JobId& id, std::uint64_t expected_revision);

    // Reclaim terminal jobs (Done/Failed/Cancelled) whose completion is
    // older than `ttl`: erase the Job + its Stage bookkeeping from all
    // three maps and drain the matching StageBus slots. Old runners may still
    // finish after reaping; immutable stage IDs keep their callbacks stale. Driven
    // periodically by the SchedulerDriver. Returns the number of jobs
    // reaped. ttl <= 0 disables reaping (no-op). Without this the maps grow
    // once per request for the process lifetime.
    std::size_t reap_terminal(std::chrono::seconds ttl);

    // Wall-clock watchdog for jobs wedged in Assigned/Running. A stage that
    // hangs without throwing (a stalled CUDA op, or a consumer parked in
    // StageBus::take() because a sibling was reaped) never reaches the finalize
    // stage that emits the job terminal, so the job's admitted main_lane slot
    // leaks for process life and makefoxsrv waits forever. For every non-
    // terminal job whose effective start (started_at, else assigned_at, else
    // submitted_at) is older than `deadline`, this force-fails it: cascade-
    // cancels its Stages, marks the Job Failed, clear_stages() its DAG (waking
    // any parked take() so the runner unwinds), and publishes JobFailed +
    // StageCancelled — releasing the lane and telling the bot to re-queue.
    // Driven on the SchedulerDriver cadence. Returns the number reaped.
    // deadline <= 0 disables the watchdog (no-op).
    std::size_t reap_stalled(std::chrono::seconds deadline);

    // Stats (for /api/v1/status).
    std::size_t job_count() const;

    // Liveness: the ids of every job the daemon STILL OWNS (non-terminal — Queued/Accepted/Running). The
    // status_update carries this so the bot renews each owned job's lease: a long render the daemon is
    // actively working never falsely lease-expires, while a job the daemon has genuinely lost (absent here
    // AND no result) still expires so the bot reclaims it. The lease thus tracks real daemon ownership.
    std::vector<JobId> active_job_ids() const;

    // The ids of the finished jobs whose result is still held here because
    // nobody has acknowledged receiving it. A bot that lost its connection,
    // or restarted, finds in this list what it can still collect (it claims
    // the job again and the result is delivered again) instead of running
    // the job a second time.
    std::vector<JobId> kept_result_ids() const;

    // Count of NON-TERMINAL jobs (Queued/Assigned/Running) that occupy the shared main GPU lane — i.e.
    // every scheduling class EXCEPT Tag, which runs on the separate tagger thread. This is the burrow's
    // authoritative in-flight occupancy of the physical GPU pool; the claim accept path caps it at
    // (main-lane GPU count + overprovision_slots) so a burrow can never be over-subscribed regardless of
    // any transient skew in the bot's distributed claim-ahead accounting.
    std::size_t main_lane_in_flight() const;

    // Live per-kind occupancy, counted from jobs_ rather than from incremental
    // counters. TrafficStats has on_submit/on_assigned/on_cancelled hooks that
    // NOTHING ever called, so its in_flight/queued — exported on /capacity,
    // /status and every status_update — read a permanent 0.
    //
    // Deriving them here instead of wiring those hooks is deliberate: a job
    // reaches Running from three separate sites, and a single missed increment
    // or a terminal door that forgets to decrement leaks a counter UPWARD
    // forever, which reads as a wedged burrow — strictly worse than an honest
    // zero. Counting the authoritative map cannot drift.
    struct KindOccupancy { std::size_t queued = 0, in_flight = 0; };
    std::unordered_map<JobKind, KindOccupancy> live_kind_counts() const;

    // LIVE LANE OCCUPANCY — how many cards each advertised lane is actually
    // using right now. Keyed by capability (SDXL, Anima, LTX, ...) plus the
    // main lane. This is the `busy` term in the slot table the bot mirrors.
    //
    // Derived from the authoritative stage map for the SAME reason as
    // live_kind_counts above, and it replaces a counter that had rotted the
    // whole way to zero: TrafficStats::lane_occupancy is fed by lane_admit(),
    // and when the WorkQueue moved from PUSH to PULL that bookkeeping was
    // deliberately deleted (see lane_release_job: "Push lane-bookkeeping
    // DELETED"). What survived was ONE call site, `lane_admit({"tag"})`, plus a
    // try_lane_admit() with no callers at all -- so every family lane reported
    // busy=0 forever while build_slots_json's comment still called it "the live
    // admission occupancy".
    //
    // That was not cosmetic. free is min(total - busy, idle), so a permanently
    // zero busy collapses it to min(total, idle) -- and `idle` reads IDLE in the
    // gaps between a running job's stages. A bot polling mid-job saw
    // anima free=1 while an anima job was between its text-encode / DiT / VAE
    // stages and assigned another, repeatedly: measured ~3 concurrent against a
    // lane advertising total=1, on a burrow with overprovision_slots=0.
    //
    // A capability lane counts a card only when that card is running the
    // family's DEFINING stage (FamilyRegistry), which is the same rule
    // total_for_capability uses -- holding `ltx` merely to run the VAE ends does
    // not make a card an LTX slot, and counting it that way is what once
    // advertised ltx=2 where the WS welcome correctly said 1. `main_lane`
    // counts a card running ANY stage, because a card busy on a peripheral
    // stage is still busy.
    // `queued` is the OVERCOMMIT HOLDING AREA, and it had rotted the same way.
    // Dispatcher::lane_queued computed `lane_occupancy(cap) - total`, so with
    // occupancy stuck at 0 it returned 0 for every lane, always -- the Y gate
    // that compares this backlog against the lane's overprovision budget was
    // reading a constant zero. The MECHANISM was never lost: over-provisioned
    // jobs wait in the WorkQueue pre-placement (JobState::Queued), exactly as
    // lane_queued's own comment says. Only the reporting was dead.
    //
    // Counting per JOB also makes this immune to all-stage mobility: a job
    // holds one slot from placement to terminal no matter how many times its
    // stages move between cards, so a migration can neither double-count a
    // slot nor drop one. A per-card or per-running-stage count would have to
    // be re-derived on every move.
    struct LaneOccupancy { std::size_t busy = 0, queued = 0; };
    std::map<Capability, LaneOccupancy> live_lane_counts() const;

private:
    WorkQueue() = default;

    mutable std::mutex mu_;
    std::mutex admission_mu_;
    bool accepting_ = false;
    std::unordered_map<JobId, std::shared_ptr<Job>> jobs_;
    std::unordered_map<StageId, StageBookkeeping>   stages_;
    // job_id → stage_ids in that job (for cascade-fail + cleanup)
    std::unordered_map<JobId, std::vector<StageId>> stages_by_job_;
    // Local admission generation distinguishes repeated DAG admissions. The
    // immutable Job attempt ID is also embedded in every stage ID, so erasing
    // this bounded bookkeeping at reap cannot alias a still-running old stage.
    std::unordered_map<JobId, std::uint32_t> admit_gen_;

    EventBus*               bus_       = nullptr;
    foxburrow::StageBus*    stage_bus_ = nullptr;

    // Internal: check if a stage's inputs are all satisfied (publisher
    // exists + has published the referenced slot).
    bool inputs_satisfied_locked(const Stage& s) const;
    bool job_occupies_lane_locked(const Job& job, int lane) const;
};

}  // namespace foxburrow
