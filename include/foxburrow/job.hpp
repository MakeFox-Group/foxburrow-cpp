// Job — the new typed Job hierarchy.
//
// Lives in foxburrow namespace during migration so it coexists with
// the existing variant-based foxburrow::Job (job.hpp / job_store.hpp).
// When the old types are removed (in the consumer-migration commit),
// the namespace was promoted back to foxburrow.
//
// Per ARCHITECTURE.md §1.5 + COMPONENTS.md §C. Atomic kinds (TagJob,
// CaptionJob, BgremoveJob, UpscaleJob) implement run(Lane&) directly;
// composite GenerateJob implements decompose(ctx) to build a Stage DAG.
// The two paths share zero virtual methods between Job and Stage —
// they are deliberately separate hierarchies.

#pragma once

#include "foxburrow/job_params.hpp"   // legacy per-kind Params

#include "foxburrow/gpu.hpp"
#include "foxburrow/lane.hpp"
#include "foxburrow/model_family.hpp"
#include "foxburrow/model.hpp"          // ModelRef + ModelSubkind
#include "foxburrow/pipeline.hpp"       // GenerateParams (canonical request struct)
#include "foxburrow/urgency.hpp"       // ServiceTier (premium/free) for the urgency quad

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace foxburrow {
class Dispatcher;
}

namespace foxburrow {

class Stage;
struct StageDecomposerCtx;

// Set the global Dispatcher pointer that GenerateJob::run dispatches
// into. Called once from main.cpp after Dispatcher init. Nullable —
// when unset, GenerateJob::run throws.
void set_dispatcher_for_generate(foxburrow::Dispatcher* d);
foxburrow::Dispatcher* dispatcher_for_generate();

using JobId = std::string;

// Top-level kind. Atomic kinds map 1:1 to a concrete Job subclass;
// composite kinds (Generate) carry a family that maps to a StageDecomposer.
enum class JobKind : std::uint8_t {
    Unknown        = 0,
    Generate       = 10,    // composite (decompose to Stage DAG)
    Upscale        = 20,    // atomic
    Tag            = 21,    // atomic
    Bgremove       = 22,    // atomic
    Caption        = 23,    // atomic
};

std::string_view to_string(JobKind k);

// Coarse scheduling class — drives priority bias inside the scheduler
// (Tag gets a fast-lane bonus, Hires a separate admission cap, etc.).
enum class SchedulingClass : std::uint8_t {
    Generate      = 0,
    GenerateHires = 1,
    Upscale       = 2,
    Tag           = 3,
    Caption       = 4,
    Bgremove      = 5,
};

enum class JobState : std::uint8_t {
    Queued     = 0,
    Assigned   = 1,
    Running    = 2,
    Done       = 3,
    Failed     = 4,
    Cancelled  = 5,
};

struct JobResult {
    // Final delivery payload. Atomic jobs write here in run(); composite
    // jobs' FinalizeStage writes here. Empty until Done.
    std::vector<std::uint8_t> bytes;
    std::string               content_type;   // "image/png", "application/json"
    std::uint64_t             revision = 0;   // process-unique delivery version of stored nonempty bytes
    // THE CAPABILITY TO FETCH THESE BYTES. Minted with the revision, 128 random
    // bits, carried inside result_token and required back on every GET/DELETE
    // of /jobs/<id>/result. Without it the revision was a small counter, job
    // ids are small sequential integers, and the only gate on the REST result
    // endpoint was the burrow-wide bearer token every bot instance holds -- so
    // any instance could read any other instance's rendered results by
    // enumerating ids. Only the WS session that received result_ready knows
    // this value.
    std::string               secret;
};

struct JobTimings {
    std::chrono::steady_clock::time_point submitted_at{};
    // SLA wait anchor: when the job entered its (bot-side) queue, projected onto THIS daemon's
    // monotonic clock by back-dating submitted_at with the bot's queued_ms_ago. The scheduler measures
    // urgency wait from here so it survives lease-reclaims; submitted_at stays the per-claim submit time
    // for the stall watchdog (back-dating THAT would force-fail a long-queued job the instant it claims).
    std::chrono::steady_clock::time_point enqueued_at{};
    std::chrono::steady_clock::time_point assigned_at{};
    std::chrono::steady_clock::time_point started_at{};
    std::chrono::steady_clock::time_point completed_at{};
};

class Job {
public:
    Job(JobId id, JobKind kind, SchedulingClass sc);
    virtual ~Job();

    Job(const Job&) = delete;
    Job& operator=(const Job&) = delete;

    // Identity
    const JobId&     id()           const { return id_; }
    std::uint64_t    attempt_id()   const { return attempt_id_; }
    JobKind          kind()         const { return kind_; }
    SchedulingClass  sched_class()  const { return sched_class_; }

    // §U.7 service tier (premium/free) — drives the urgency coupled-quad (premium
    // forces @30s, free @300s). Bot sets it from the user access level on submit;
    // defaults Premium (in-memory, no DB). Orthogonal to kind, so settable like pinned_gpu.
    ServiceTier      service_tier() const { return scheduling_snapshot().tier; }

    // The "primary model" the scheduler uses for routing / residency
    // scoring. Atomic jobs return their single model; composite jobs
    // return the family's hero model (e.g. SDXL UNet).
    virtual ModelRef primary_model() const = 0;

    // Cost (true value; for composite jobs derived from the DAG).
    virtual std::size_t expected_vram_cost(const Gpu& g) const = 0;

    // State is observable atomically; transitions and timing snapshots share mu_.
    JobState         state()        const { return state_.load(std::memory_order_acquire); }
    // Returns true if the transition was applied (or is an idempotent no-op onto the same state),
    // false if REFUSED because the job is already terminal (Cancelled/Failed/Done) — a terminal state
    // is final and can never be overwritten by a live one (D#6). Callers moving a job to a LIVE state
    // (Running/Assigned) check the return and skip the now-moot admit/push when it comes back false.
    bool             set_state(JobState s);
    // Publish the failure reason and terminal state together, before dropping holds.
    bool             fail(std::string error);
    struct TerminalSnapshot {
        JobState state;
        std::string error;
        JobTimings timings;
    };
    TerminalSnapshot terminal_snapshot() const;
    double           progress_pct() const { return progress_.load(std::memory_order_acquire); }
    void             set_progress(double pct);
    std::string      error_message() const;
    void             set_error(std::string msg);
    std::optional<int> pinned_gpu() const { return scheduling_snapshot().pinned_gpu; }
    void             set_pinned_gpu(int gpu_index);
    void             set_service_tier(ServiceTier t) { std::lock_guard lk(mu_); service_tier_ = t; }

    // §U.7 per-job forcing budget (ms of wait before this job force-places), sent by the bot as
    // urgency_budget_ms. How long a user may be left queued is a service promise the BOT owns, so
    // it travels with the job rather than being compiled in or set per-host in foxburrow.ini —
    // otherwise the SLA silently differs between burrows. Unset -> fall back to this daemon's
    // per-tier scheduler.urgency_*_budget_ms, so an older bot behaves exactly as before.
    std::optional<double> urgency_budget_ms() const { return scheduling_snapshot().urgency_budget_ms; }
    void set_urgency_budget_ms(double ms) {
        std::lock_guard lk(mu_);
        if (ms > 0.0) urgency_budget_ms_ = ms;
    }

    // §S.2.1 stage-pool-exec ACCEPT state: the home GPU the whole DAG is pinned to
    // (latent-locality; -1 = unpinned), the provisional-pin firm flag (soft at ACCEPT
    // -> hard at CLAIM, §7.2.2), and the arm-gen that keys the one-shot progress bond
    // (bumped on each re-float so a pre-switch reclaim rolls the un-consumed bond back).
    struct SchedulingSnapshot {
        JobState state;
        std::optional<int> pinned_gpu;
        ServiceTier tier;
        std::optional<double> urgency_budget_ms;
        int home_gpu;
        bool pin_firmed;
        std::uint64_t arm_gen;
    };
    SchedulingSnapshot scheduling_snapshot() const;
    int              home_gpu()    const { return scheduling_snapshot().home_gpu; }
    void             set_home_gpu(int g) { std::lock_guard lk(mu_); home_gpu_ = g; }
    bool             pin_firmed()  const { return scheduling_snapshot().pin_firmed; }
    bool             firm_pin()          { std::lock_guard lk(mu_); bool was = pin_firmed_; pin_firmed_ = true; return !was; }
    void             release_pin()       { std::lock_guard lk(mu_); home_gpu_ = -1; pin_firmed_ = false; }
    std::uint64_t    arm_gen()     const { return scheduling_snapshot().arm_gen; }
    void             bump_arm_gen()      { std::lock_guard lk(mu_); ++arm_gen_; }
    JobTimings       timings()      const;
    // SLA wait anchor: the bot sends queued_ms_ago (ms since the job entered its queue, preserved across
    // reclaims). Back-date enqueued_at off submitted_at so the scheduler's wait grows from the ORIGINAL
    // queue time across every reclaim, instead of resetting on each per-claim submit. Negative/garbage
    // clamps to "no wait" (enqueued_at == submitted_at).
    void set_enqueued_ms_ago(std::int64_t ms);

    // HOST-CACHE HOLDS. A job keeps the pool's OWN handle (the SdxlCheckpointModel
    // master, never the inner Checkpoint pointer) to every checkpoint bag it
    // resolved — clean at the load prep / claim probe, baked at the bake prep —
    // from that moment until it goes terminal. The pool's "never evict a master
    // a running job holds" rule tests the master's use_count, and before this
    // hold that count was 1 for every SDXL bag at every moment (the pipeline
    // held only the inner pointer), so the prep-loaded bag was the FIRST victim
    // between prep and text_encode: sucrose re-read a checkpoint for 0.71 of
    // every image job, up to 14.5 GPU-hours/day of the 5090 idle on disk.
    //
    // Released at the single terminal door (set_state into Done/Failed/
    // Cancelled) and by the destructor. Holds are a host-RAM preference for the
    // job's own working set, never a VRAM pin. The pool's eviction paths
    // (evict_to_fit_ AND emergency_release) SKIP a held entry — erasing it would
    // free nothing and buy the holder a second read of the same file — so a held
    // bag is unevictable for the job's lifetime; only an explicit erase drops the
    // map entry, and the bytes then die with the last hold. That is why a hold
    // must be DROPPED the moment the job stops needing the bag (drop_hold): a
    // CPU-baked LoRA job binds only the baked variant after the bake lands, and
    // keeping the clean bag held to terminal doubled that job's unevictable host
    // bytes (~6.5 GiB) for no reader.
    void add_hold(std::shared_ptr<void> h);
    // Release ONE hold early (same identity test as add_hold's dedup). No-op
    // when the job never held it. The last reference, if this was it, dies
    // outside mu_ like the terminal release.
    void drop_hold(const std::shared_ptr<void>& h);

    // Result accessor (for HTTP/WS handler to ship to the client).
    //
    // Returns BY VALUE — a copy taken under the lock. It must not return a
    // reference: release_result() (the bot's result_ack path) move-assigns
    // result_ from a different thread and frees the payload buffer, so a
    // reference handed out here dangles the moment the caller's lock guard
    // goes out of scope, and readers copying the bytes afterwards would read
    // freed heap. Callers that only need to describe the result should use
    // result_meta(), which avoids copying the payload at all.
    JobResult        result()       const;
    void             set_result(JobResult r);
    // Promise another delivery of cached Done bytes. A previous delivery's
    // acknowledgement must not release this newly promised version.
    bool             renew_result_revision();
    // Release only the acknowledged delivery version of a completed job.
    bool             release_result(std::uint64_t expected_revision);

    // Payload-free description of the result, taken under the same lock.
    // Used by listing endpoints that report content type and size for every
    // job — copying each full payload there would be gratuitous.
    struct ResultMeta {
        std::string content_type;
        std::size_t size = 0;
        std::uint64_t revision = 0;
        std::string secret;      // see JobResult::secret
    };
    ResultMeta       result_meta()  const;

    // Decomposition: composite jobs override decomposes()→true and
    // implement decompose(); atomic jobs override and implement run().
    virtual bool decomposes() const = 0;
    virtual std::vector<std::shared_ptr<Stage>>
        decompose(const StageDecomposerCtx& ctx);   // default: throw
    virtual void run(Lane& lane);                // default: throw
    // The runner calls this only after recovery has chosen the final failure
    // class. Transient execution wrappers fan it out to their public members.
    virtual void on_execution_failed(std::string error);

private:
    JobId             id_;
    const std::uint64_t attempt_id_;
    JobKind           kind_;
    SchedulingClass   sched_class_;
    std::atomic<JobState> state_{JobState::Queued};
    std::atomic<double>   progress_{0.0};
    std::optional<int>    pinned_gpu_;
    ServiceTier           service_tier_ = ServiceTier::Premium;
    std::optional<double> urgency_budget_ms_{};   // §U.7 bot-supplied SLA ceiling
    int                   home_gpu_ = -1;
    bool                  pin_firmed_ = false;
    std::uint64_t         arm_gen_ = 0;
    JobTimings            timings_{};
    std::string           error_;
    JobResult             result_;
    std::vector<std::shared_ptr<void>> holds_;   // host-cache holds, see add_hold
    mutable std::mutex    mu_;   // protects transitions, scheduling metadata, timings, error, result, holds
    bool transition_locked_(JobState s, std::vector<std::shared_ptr<void>>& released);
    // Move the holds out under mu_ and drop them after — a multi-GiB host free
    // (when the pool has already forgotten the entry) must not run under mu_.
    void release_holds_();
};

// ============================================================================
// Atomic Job subclasses
// ============================================================================

class TagJob : public Job {
public:
    TagJob(JobId id, ModelRef tagger,
           std::vector<std::uint8_t> image_bytes,
           double threshold = 0.2, int top_k = 250);

    ModelRef primary_model() const override { return tagger_; }
    std::size_t expected_vram_cost(const Gpu& g) const override;

    bool decomposes() const override { return false; }
    void run(Lane& lane) override;

private:
    ModelRef tagger_;
    std::vector<std::uint8_t> image_;
    double threshold_;
    int    top_k_;
};

class CaptionJob : public Job {
public:
    CaptionJob(JobId id, ModelRef vlm,
               std::vector<std::uint8_t> image_bytes,
               std::string system_prompt = {},
               std::string user_prompt   = {},
               int max_new_tokens = 256,
               double temperature = 0.6,
               double top_p       = 0.9,
               std::uint64_t seed = 0);

    ModelRef primary_model() const override { return vlm_; }
    std::size_t expected_vram_cost(const Gpu& g) const override;

    bool decomposes() const override { return true; }
    std::vector<std::shared_ptr<Stage>> decompose(const StageDecomposerCtx& ctx) override;

private:
    ModelRef vlm_;
    std::vector<std::uint8_t> image_;
    std::string system_prompt_, user_prompt_;
    int    max_new_tokens_;
    double temperature_, top_p_;
    std::uint64_t seed_;
};

class BgremoveJob : public Job {
public:
    BgremoveJob(JobId id, ModelRef bgrem,
                std::vector<std::uint8_t> image_bytes,
                std::string output_format = "rgba");

    ModelRef primary_model() const override { return bgrem_; }
    std::size_t expected_vram_cost(const Gpu& g) const override;

    bool decomposes() const override { return true; }
    std::vector<std::shared_ptr<Stage>> decompose(const StageDecomposerCtx& ctx) override;

private:
    ModelRef bgrem_;
    std::vector<std::uint8_t> image_;
    std::string output_format_;
};

class UpscaleJob : public Job {
public:
    UpscaleJob(JobId id, ModelRef upscaler,
               std::vector<std::uint8_t> image_bytes,
               int tile_size_override = 0,
               int tile_pad = 8,
               int tile_batch_override = 0);

    ModelRef primary_model() const override { return upscaler_; }
    std::size_t expected_vram_cost(const Gpu& g) const override;

    bool decomposes() const override { return true; }
    std::vector<std::shared_ptr<Stage>> decompose(const StageDecomposerCtx& ctx) override;

private:
    ModelRef upscaler_;
    std::vector<std::uint8_t> image_;
    int tile_size_override_, tile_pad_, tile_batch_override_;
};

// ============================================================================
// Composite Job (Generate)
// ============================================================================

// Request payload for a Generate job is `GenerateParams`, the single
// canonical request struct defined in pipeline.hpp (included above).
// It is the complete user-facing request, enriched in-place at execution
// by the Dispatcher (resolved_loras, per-card tile/cache defaults). The
// StageDecomposer reads it via GenerateJob::params() in decompose().

class GenerateJob : public Job {
public:
    GenerateJob(JobId id, ModelFamily family, GenerateParams params);

    ModelFamily      family()        const { return family_; }
    const GenerateParams& params()   const { return params_; }

    ModelRef primary_model() const override;
    std::size_t expected_vram_cost(const Gpu& g) const override;

    // Composite Job: families whose StageDecomposer emits REAL Stages
    // (not ScaffoldStage) decompose into a Stage DAG; families still
    // on the scaffold stages keep run()-based execution until their
    // real stages land. The plan's end state is decomposes() == true
    // for every family.
    bool decomposes() const override;
    void run(Lane& lane) override;

    std::vector<std::shared_ptr<Stage>>
        decompose(const StageDecomposerCtx& ctx) override;

private:
    ModelFamily      family_;
    GenerateParams   params_;
};

// §7.10.7 micro-batch: a FUSED group of same-signature GenerateJobs run in ONE
// batched UNet+VAE pass. Atomic (decomposes()==false); run() calls
// Dispatcher::generate_batch_direct and delivers each member's image via
// WorkQueue::on_job_complete (each member keeps its own WS submitter). The fused
// wrapper itself is transient (not registered in the WorkQueue jobs_ map).
class FusedGenerateJob : public Job {
public:
    FusedGenerateJob(JobId id, ModelFamily family,
                     std::vector<std::shared_ptr<GenerateJob>> members);

    ModelFamily family() const { return family_; }
    std::size_t size()   const { return members_.size(); }

    ModelRef primary_model() const override;
    std::size_t expected_vram_cost(const Gpu& g) const override;
    bool decomposes() const override { return false; }
    void run(Lane& lane) override;
    void on_execution_failed(std::string error) override;

private:
    ModelFamily family_;
    std::vector<std::shared_ptr<GenerateJob>> members_;
    bool members_started_ = false;   // runner-thread only, survives local OOM retry
};

}  // namespace foxburrow
