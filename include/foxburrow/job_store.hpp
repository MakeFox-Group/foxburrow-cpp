#pragma once

// JobStore — thread-safe in-memory storage for Foxburrow jobs.
//
// Lifecycle:
//   insert()      → returns a freshly-minted 8-char base62 id; state=Queued
//   get()         → snapshot of the Job (const, copyable atomics)
//   update()      → mutator under lock, also notifies waiters on state change
//   cancel()      → Queued → Cancelled, returns true if it succeeded
//   list()        → optional filter by state/kind
//   purge()       → drops jobs whose final state is older than ttl
//
// Result-bytes memory policy:
//   - Total result bytes across all jobs are bounded by `result_cap_bytes`.
//   - Insertion of a result that would exceed the cap triggers LRU eviction
//     of result bodies from OLDER completed jobs first. The Job metadata
//     stays; only the heavy bytes go.
//   - GET /jobs/<id>/result returns 410 Gone when result_evicted=true.
//
// Notifications:
//   - register_new_job_callback() — fires (out-of-lock) whenever a new job
//     is inserted in Queued state. The Scheduler thread registers here so
//     it wakes immediately on submission.

#include "foxburrow/job.hpp"

#include <c10/core/Device.h>

#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace foxburrow {

class JobStore {
public:
    explicit JobStore(std::size_t result_cap_bytes = 4ULL * 1024 * 1024 * 1024,
                      std::chrono::seconds metadata_ttl = std::chrono::hours(1));

    // Insert a new job. Returns the assigned id. Throws on (vanishingly
    // unlikely) ID-collision retry exhaustion. The Job is moved in; state
    // is forced to Queued; timings.submitted_at is set to now if zero.
    std::string insert(Job&& j);

    // Get a snapshot of the job by id. Returns nullptr if missing.
    // The returned shared_ptr aliases the stored Job — atomics in the Job
    // give thread-safe reads of state/progress; do NOT mutate through it.
    std::shared_ptr<const Job> get(const std::string& id) const;

    // Mutate a Job under the store's write lock. The callback gets a
    // non-const reference. Returns false if the id is missing.
    bool update(const std::string& id, std::function<void(Job&)> mutator);

    // Convenience helpers — all return false on missing id.
    bool set_state(const std::string& id, JobState s);
    bool set_assigned(const std::string& id, int worker_index);
    bool set_started(const std::string& id);
    bool set_result(const std::string& id, JobResult&& result,
                    std::size_t result_bytes);
    bool set_failed(const std::string& id, std::string error);

    // Update the running progress (0..100). Stores atomically AND emits a
    // job_event so WebSocket subscribers can push the new percentage
    // straight through to the user without polling. The event uses
    // old==new==Running and carries the fresh progress_pct in the
    // existing frame schema — no new event type required. Cheap: one
    // atomic store + a snapshot-listener fanout out-of-lock.
    bool set_progress(const std::string& id, int pct);

    // Update the active GPU + user-facing stage label and emit a job_event.
    // Pipelines call this at stage boundaries so the bot can re-edit the
    // Telegram "Assigned to" message when a stage hands off to another card
    // (e.g. hires-fix ESRGAN to an aux GPU). `worker_index` becomes the
    // active worker for subsequent progress events too; `stage` is a short
    // user-friendly label like "Generating", "Upscaling", "Encoding".
    // Skips the emit if both fields match the last-reported values, so
    // pipelines can call this freely without spamming WS frames.
    bool set_active_stage(const std::string& id, int worker_index,
                          std::string stage);

    // Cancel a Queued job. Returns false if missing or already past Queued.
    bool cancel(const std::string& id);

    // List jobs, optionally filtered. Returns oldest-first.
    std::vector<std::shared_ptr<const Job>>
    list(std::optional<JobState> filter_state = std::nullopt,
         std::optional<JobKind>  filter_kind  = std::nullopt) const;

    // Count jobs of `kind` in non-terminal states (Queued / Assigned /
    // Running). Used by the submit path as an admission backstop so a
    // misbehaving client can't over-commit past the dispatcher's
    // max_concurrent ceiling. Cheap: one pass over the table under a
    // shared lock, with state filtering done via atomic loads.
    std::size_t count_active_for_kind(JobKind kind) const;

    // Like count_active_for_kind, but aggregates across all main-lane
    // kinds (Generate, Upscale, Bgremove, Caption). Mirrors the bot's
    // cross-kind clamp: a worker's async_thread serializes those four,
    // so the honest "how many can be in flight" is the sum across them
    // against `max_concurrent_main_lane`. Tag stays out of this bucket
    // — it runs on the separate tagger_thread.
    std::size_t count_active_main_lane() const;

    // Drop terminal jobs whose completed_at is older than `metadata_ttl_`.
    // Returns the number of jobs removed. Called periodically by the
    // dispatcher's housekeeping thread.
    std::size_t purge_expired();

    // Total bytes currently held by result bodies across all jobs.
    std::size_t result_bytes_in_use() const;

    // Scheduler hook: fires (out-of-lock) on every new Queued insertion.
    using NewJobCallback = std::function<void(std::string id)>;
    void register_new_job_callback(NewJobCallback cb);

    // Generic state-change hook. Fires (out-of-lock) on every transition
    // produced by set_assigned/set_started/set_result/set_failed (and on
    // insert with the initial Queued state). The callback receives a deep
    // snapshot of the job rather than a reference, so listeners can outlive
    // any single hold on the store's mutex.
    //
    // Used by the WebSocket layer to push progress + complete events.
    struct JobEvent {
        std::string          id;
        JobKind              kind;
        JobState             old_state;
        JobState             new_state;
        std::optional<int>   worker_index;
        std::string          error;          // populated on Failed
        int                  progress_pct;
        std::chrono::system_clock::time_point ts;
        // User-friendly stage label ("Generating", "Upscaling", "Encoding",
        // …) or empty for events that don't carry stage info. Placed last
        // so existing positional brace-init call sites keep working.
        std::string          stage;
    };
    using EventCallback = std::function<void(const JobEvent&)>;
    void register_event_callback(EventCallback cb);

private:
    // Drop result bodies (LRU by completed_at) until `freed_target` bytes
    // have been released. Called from insert/set_result when result bytes
    // would exceed the cap. Must be called with mu_ held in unique mode.
    void evict_lru_results_locked(std::size_t freed_target);

    mutable std::shared_mutex mu_;
    std::unordered_map<std::string, std::shared_ptr<Job>> by_id_;
    std::size_t result_bytes_total_ = 0;
    const std::size_t result_cap_bytes_;
    const std::chrono::seconds metadata_ttl_;
    std::vector<NewJobCallback> notifiers_;
    std::vector<EventCallback> event_listeners_;
};

// Process-wide instance. Created on first call; later calls return the
// same instance. The Dispatcher owns lifecycle (sets cap from INI).
JobStore& global_job_store();

// ---------------------------------------------------------------------------
// Per-thread progress reporting bridge.
//
// The pipeline's denoise lambda runs once per sampling step; it doesn't
// know which job_id it's serving (request types deliberately avoid the
// coupling). Instead, the dispatcher publishes a thread-local progress
// hook before calling pipe->generate(), and the pipeline calls
// foxburrow::report_step(step, total) inside the inner loop. The hook
// translates (step/total) into a 0..99 percentage and forwards to
// JobStore::set_progress, which fires a job_event so WS subscribers
// get the live percent without polling. Cleared by the dispatcher after
// generate returns; calling report_step with no active hook is a no-op.
// ---------------------------------------------------------------------------

using ProgressHook = std::function<void(int step, int total)>;
void set_thread_progress_hook(ProgressHook hook);
void report_step(int step, int total);

// Pipeline stages reported to the bot via job_event.stage. The enum is the
// canonical source of truth on the daemon side; conversion to the wire
// string (lowercase id, e.g. "generating") happens via stage_to_id below.
// The bot side has a mirror C# enum (PipelineStage) that round-trips the
// same string. Add a new variant here AND in the C# enum together.
enum class PipelineStage {
    None,
    Generating,    // base SDXL/Z-Image sampling loop
    Upscaling,     // ESRGAN pixel-space hires-fix upscale
    Encoding,      // VAE encode (hires-fix, img2img)
    Refining,      // hires-fix denoise loop on the upscaled latent
    Decoding,      // final VAE decode to image
};
const char* stage_to_id(PipelineStage s);

// Per-thread active-stage reporting bridge. Same shape as ProgressHook —
// pipelines call `report_active_stage(device, PipelineStage::Upscaling)`
// at stage boundaries; the dispatcher installs a thread-local hook that
// translates (device, stage) → JobStore::set_active_stage(head_id,
// worker_index, stage_to_id(stage)). Empty hook = silent no-op (e.g.
// legacy direct-submit caller without a job id). Cleared by the
// dispatcher after generate() returns.
using ActiveStageHook = std::function<void(c10::Device, PipelineStage)>;
void set_thread_active_stage_hook(ActiveStageHook hook);
void report_active_stage(c10::Device d, PipelineStage stage);

}  // namespace foxburrow
