#pragma once

// StageScheduler — the runtime that drives Stages produced by Job
// decomposers (SDXL, Z-Image, …) through the worker pool.
//
// Lifecycle of a Stage in the scheduler:
//   submitted →  pending (deps unsatisfied)
//             OR ready    (deps satisfied; awaiting worker)
//             →  running  (handed to a worker, executing)
//             →  done     (succeeded; downstream stages may become ready)
//             OR failed   (errored; the whole Job is failed)
//
// Workers drive the scheduler by calling `pull_next(worker_index)` from
// their thread. The call blocks (via cv) until a ready stage exists
// that THIS worker can run (capability + has-room). The worker runs
// the stage, then calls `stage_done(stage_id, ok, error)`. The
// scheduler updates downstream readiness and notifies waiting workers.
//
// Job-level completion: the scheduler watches for the kFinalize stage
// (or kind-specific result stage) to publish its output. When the
// graph's `result_stage_id` finishes, the dispatcher's job-completion
// hook fires to encode + deliver the result.

#include "foxburrow/config.hpp"
#include "foxburrow/job_store.hpp"
#include "foxburrow/stage.hpp"

#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <unordered_map>
#include <vector>

namespace foxburrow {

class StageScheduler {
public:
    // Worker → GpuConfig resolver. The scheduler asks for each worker's
    // gates (allow_ops/deny_ops/allow_models/deny_models) to filter
    // stages. Decoupled from the Dispatcher so unit tests can stub it.
    using GpuConfigResolver = std::function<GpuConfig(int worker_index)>;

    // Fit resolver: "can `predicted_bytes` fit on this worker right now,
    // accounting for currently-loaded models and any evictable cached
    // state?" Returns true when the stage can safely run on that worker;
    // false means look elsewhere. Stages with predicted_bytes == 0
    // (e.g. CPU finalize) bypass the check. Optional — when null, the
    // scheduler routes on caps alone (unit-test default).
    using WorkerFitResolver =
        std::function<bool(int worker_index, std::size_t predicted_bytes)>;

    // Worker total count — used by the placement engine to enumerate
    // candidates. Optional — when null, the scheduler assumes a single
    // worker and skips multi-worker scoring (unit-test default).
    using WorkerCountFn = std::function<int()>;

    // Per-(worker, op, model) cost components for the placement engine.
    // The dispatcher implements this by combining:
    //   • residency_of(model) for bytes_to_load
    //   • TrafficStats per-(op, worker) p50 for run_time_ms
    //   • async_queue + stage_pending depth for queue_wait_ms
    // Returning std::nullopt means "this worker cannot run this stage"
    // (gates failed, OR fit check failed). Returning a populated cost
    // means it's a candidate; the scheduler picks the min total.
    struct PlacementCost {
        double bytes_to_load   = 0.0; // bytes of needed_models NOT resident here
        double run_time_ms     = 0.0; // predicted run time on this card
        double queue_wait_ms   = 0.0; // wait until this worker is free
        double input_xfer_ms   = 0.0; // moving upstream tensors here
        // Reload-on-next penalty for components THIS placement would
        // need to evict (sum of bytes/throughput for evicted models).
        // Zero when the stage fits in current free VRAM without any
        // eviction. The scheduler adds this to the score so it prefers
        // a busier card holding the right model over an idle card that
        // would have to evict another model.
        double eviction_cost_ms = 0.0;
        // Composite score the scheduler minimizes. Computed by the
        // resolver itself so the cost-model knob (PCIe bandwidth,
        // weights) stays with the dispatcher that has the constants.
        double score           = 0.0;
    };
    using PlacementCostResolver = std::function<std::optional<PlacementCost>(
        int worker_index, const Stage& stage)>;

    explicit StageScheduler(GpuConfigResolver resolver,
                             WorkerFitResolver fit_resolver = {},
                             WorkerCountFn worker_count = {},
                             PlacementCostResolver cost_resolver = {});
    ~StageScheduler();

    StageScheduler(const StageScheduler&) = delete;
    StageScheduler& operator=(const StageScheduler&) = delete;

    // Accept a fully-built StageGraph for a job. The graph's stages
    // are pulled into the scheduler's pending/ready maps; any stage
    // with no inputs is immediately marked ready and a worker is
    // signaled. Throws if the graph fails validate().
    void submit(StageGraph graph);

    // Cancel a job — any of its stages still in pending/ready/running
    // are marked failed with "cancelled" error. Workers running a
    // cancelled stage check `cancel` and bail at the next checkpoint.
    void cancel(const std::string& job_id);

    // Worker side: block until a stage is available for this worker
    // (matches caps, fits in VRAM). Returns nullopt when the scheduler
    // is stopping (so the worker loop can exit cleanly).
    //
    // The returned StageRun owns a reference to the stage's parent
    // graph (keeps the bus alive) and the stage pointer. The worker
    // calls run(...) on the stage, then `complete(...)` or
    // `fail(...)`.
    struct StageRun {
        std::shared_ptr<StageGraph> graph;
        Stage*                      stage = nullptr;
        // Peer-batched siblings, if any. `peers` is empty for the
        // common single-stage path. When non-empty, the worker must
        // invoke `stage->run_batched` with contexts for {stage, peers}
        // and call complete_stage on all of {stage->id, peer->id}.
        struct Peer {
            std::shared_ptr<StageGraph> graph;
            Stage*                      stage = nullptr;
        };
        std::vector<Peer>           peers;
    };
    std::optional<StageRun> pull_next(int worker_index);

    // Worker reports back. ok=true → mark done; ok=false → fail the
    // whole job (downstream stages of this job get cancelled).
    void complete_stage(const std::string& stage_id);
    void fail_stage(const std::string& stage_id, std::string error);

    // Callback fired (out of lock) when a job's result_stage_id
    // completes successfully. The dispatcher uses this to deliver
    // bytes back to the client.
    using JobDoneCallback = std::function<void(const std::string& job_id,
                                                StageGraph& graph)>;
    void set_job_done_callback(JobDoneCallback cb);

    using JobFailedCallback = std::function<void(const std::string& job_id,
                                                  const std::string& error)>;
    void set_job_failed_callback(JobFailedCallback cb);

    // Wake all workers so they re-check pull_next state. Called by the
    // dispatcher on shutdown.
    void stop();

    // Snapshot of scheduler state for /api/v1/status and the WS
    // status_update frame.
    struct Snapshot {
        std::size_t pending = 0;     // deps unsatisfied
        std::size_t ready   = 0;     // ready, awaiting worker
        std::size_t running = 0;     // currently executing
    };
    Snapshot snapshot() const;

private:
    enum class StageState { Pending, Ready, Running, Done, Failed };

    struct StageEntry {
        Stage*                       stage;
        std::shared_ptr<StageGraph>  graph;
        StageState                   state = StageState::Pending;
        std::size_t                  unsatisfied_deps = 0;
        std::chrono::system_clock::time_point submitted_at;
    };

    // Pick the best ready stage for a worker. Caller must hold mu_.
    // Returns nullptr if none. Scoring: (1) job submitted earlier wins
    // (FIFO), (2) input locality, (3) capability match. Refuses
    // stages whose capability requirements aren't met by this worker.
    StageEntry* pick_for_worker_locked(int worker_index);

    // Mark all downstream stages of `stage_id` whose deps just became
    // satisfied as Ready. Caller must hold mu_.
    void promote_ready_locked(const std::string& finished_stage_id);

    // Fail the whole job — mark every pending/ready/running stage of
    // this job_id as Failed, drop the graph after. Caller must hold mu_.
    void fail_job_locked(const std::string& job_id, const std::string& error);

    GpuConfigResolver                               resolver_;
    WorkerFitResolver                               fit_resolver_;
    WorkerCountFn                                   worker_count_;
    PlacementCostResolver                           cost_resolver_;
    mutable std::mutex                              mu_;
    std::condition_variable                         cv_;
    std::atomic<bool>                               stopping_{false};

    // All stages currently in flight, keyed by stage_id (which is
    // globally unique — built from job_id + kind + seq).
    std::unordered_map<std::string, StageEntry>    entries_;

    // Per-stage downstream map for fast promote_ready: when stage S
    // completes, look up its consumers and decrement their
    // unsatisfied_deps.
    std::unordered_map<std::string,
                       std::vector<std::string>>   downstream_;

    // Live graph handles, keyed by job_id. Kept alive while any of
    // the job's stages is non-terminal.
    std::unordered_map<std::string,
                       std::shared_ptr<StageGraph>> graphs_;

    JobDoneCallback                                 on_done_;
    JobFailedCallback                               on_failed_;
};

}  // namespace foxburrow
