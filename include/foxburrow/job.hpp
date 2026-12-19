// Job request, attempt identity, dependency graph and result ownership.

#pragma once

#include "foxburrow/failure.hpp"
#include "foxburrow/job_params.hpp"   // legacy per-kind Params

#include "foxburrow/gpu.hpp"
#include "foxburrow/lane.hpp"
#include "foxburrow/model_family.hpp"
#include "foxburrow/model.hpp"          // ModelRef + ModelSubkind
#include "foxburrow/pipeline.hpp"       // GenerateParams (canonical request struct)
#include "foxburrow/urgency.hpp"       // ServiceTier (premium/free) for the urgency quad

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <array>
#include <optional>
#include <string>
#include <string_view>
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
    Embed          = 23,    // atomic: an image's vision encoding for the LLM (LLM_DESIGN §6.1)
    Train         = 30,    // composite (LoRA training; see train_job.hpp)
};


// Coarse scheduling class — drives priority bias inside the scheduler
// (Tag gets a fast-lane bonus, Hires a separate admission cap, etc.).
enum class SchedulingClass : std::uint8_t {
    Generate      = 0,
    GenerateHires = 1,
    Upscale       = 2,
    Tag           = 3,
    Bgremove      = 5,
    Train         = 6,
    Embed         = 7,   // 4 was Caption, retired with the VLM captioner
};

enum class JobState : std::uint8_t {
    Queued     = 0,
    Assigned   = 1,
    Running    = 2,
    Done       = 3,
    Failed     = 4,
    Cancelled  = 5,
};

// The words of a job's kind and state, as GET /jobs, job_event and the outbox write them and the ?kind= /
// ?state= filters read them (plan DESIGN 9.2 §3, §5). JobKind::Unknown has no word ("unknown" by word_of).
inline constexpr std::array<WireWord<JobKind>, 6> kJobKindWords{{
    {JobKind::Generate, "generate"},
    {JobKind::Upscale,  "upscale"},
    {JobKind::Tag,      "tag"},
    {JobKind::Bgremove, "bgremove"},
    {JobKind::Embed,    "embed"},
    {JobKind::Train,    "train"},
}};
static_assert(words_unique(kJobKindWords));   // (JobKind is not dense)
inline constexpr std::array<WireWord<JobState>, 6> kJobStateWords{{
    {JobState::Queued,    "queued"},
    {JobState::Assigned,  "assigned"},
    {JobState::Running,   "running"},
    {JobState::Done,      "done"},
    {JobState::Failed,    "failed"},
    {JobState::Cancelled, "cancelled"},
}};
static_assert(words_in_enum_order(kJobStateWords, JobState::Cancelled));
constexpr std::string_view to_wire(JobKind kind) { return word_of(kJobKindWords, kind); }
constexpr std::optional<JobKind> job_kind_from_wire(std::string_view word) { return value_of(kJobKindWords, word); }
constexpr std::string_view to_wire(JobState state) { return word_of(kJobStateWords, state); }
constexpr std::optional<JobState> job_state_from_wire(std::string_view word) {
    return value_of(kJobStateWords, word);
}

struct JobResult {
    // Final delivery payload. Atomic jobs write here in run(); composite
    // jobs' FinalizeStage writes here. Empty until Done.
    std::vector<std::uint8_t> bytes;
    std::string               content_type;   // "image/png", "application/json"
    // A JSON object describing binary bytes the content type cannot (EMBED:
    // shape, dtype, encoder identity, preprocessing); empty for the others.
    std::string               meta;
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

class JobWaitClock;

struct JobTimings {
    std::chrono::steady_clock::time_point submitted_at{};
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

    // §U.7 service tier (premium/free): selects the job's urgency figures and, when the bot sent no budget
    // of its own, this daemon's forcing budget for the tier. The bot sets it from the user's access level
    // on the claim; defaults Premium. Orthogonal to kind, so settable like pinned_gpu.
    ServiceTier      service_tier() const { return scheduling_snapshot().tier; }

    // The "primary model" the scheduler uses for routing / residency
    // scoring. Atomic jobs return their single model; composite jobs
    // return the family's hero model (e.g. SDXL UNet).
    virtual ModelRef primary_model() const = 0;
    // The job's shape for coverage probes (plan_cache.hpp PlanProbe::shape): the request's sizes another job
    // of the same kind could have instead, by name. Empty: the job's stages are not probed.
    virtual std::vector<std::pair<std::string, std::int64_t>> probe_shape() const { return {}; }

    // Admission charges transport-owned encoded inputs to the same physical
    // host ledger as model and preparation storage. Once every preparation
    // stage has published, the queue retires the receive allocations while
    // preserving request-presence metadata used by later GPU stages.
    virtual void fund_request_storage() {}
    virtual void release_request_storage() noexcept {}
    virtual bool stage_consumes_request_storage(std::string_view,
                                                bool preparation_stage) const {
        return preparation_stage;
    }

    // Cost (true value; for composite jobs derived from the DAG).

    // State is observable atomically; transitions and timing snapshots share mu_.
    JobState         state()        const { return state_.load(std::memory_order_acquire); }
    // Returns true if the transition was applied (or is an idempotent no-op onto the same state),
    // false if REFUSED because the job is already terminal (Cancelled/Failed/Done) — a terminal state
    // is final and can never be overwritten by a live one (D#6). Callers moving a job to a LIVE state
    // (Running/Assigned) check the return and skip the now-moot admit/push when it comes back false.
    bool             set_state(JobState s);
    // Publish the failure and terminal state together, before dropping holds.
    bool             fail(Failure failure);
    // Waits until the job is terminal (Done, Failed or Cancelled) or the
    // deadline passes; returns the state then. For in-process submitters (the
    // LLM endpoint's image encodes), which wait without polling.
    JobState         wait_terminal(std::chrono::steady_clock::time_point deadline) const;
    struct TerminalSnapshot {
        JobState state;
        std::string error;                                 // the failure's message (failed only)
        ErrorReason reason = ErrorReason::Unclassified;    // the failure's reason (failed only)
        JobTimings timings;
    };
    TerminalSnapshot terminal_snapshot() const;
    double           progress_pct() const { return progress_.load(std::memory_order_acquire); }
    void             set_progress(double pct);
    std::optional<int> pinned_gpu() const { return scheduling_snapshot().pinned_gpu; }
    void             set_pinned_gpu(int gpu_index);
    void             set_service_tier(ServiceTier t) { std::lock_guard lk(mu_); service_tier_ = t; }

    // PRIORITY (owner, 2026-10-19: Arden's embeds): a claim's `priority`. Its
    // stages go first at the next stage boundary, ahead of every other waiting
    // stage (none running is interrupted), and the claim is admitted past the
    // burrow's main-lane cap rather than refused (kMaxPriorityInFlight such
    // jobs at most). Set before the job is submitted.
    bool             priority() const noexcept { return priority_.load(std::memory_order_acquire); }
    void             set_priority(bool p) noexcept { priority_.store(p, std::memory_order_release); }

    // Whether the job holds one of the burrow's main-lane slots (its hard cap,
    // main_lane_in_flight). A tag runs on the tagger's own thread; a text embed
    // is milliseconds of shared forwards, fused with its peers, whose waiting
    // texts are funded from the host pool: neither holds a slot. Nor does a
    // video in its encode (weights_done below).
    virtual bool     counts_toward_main_lane() const {
        return sched_class() != SchedulingClass::Tag && !weights_done();
    }

    // Every stage of the job still to finish needs no model weights (a video's
    // NVENC encode: Stage::uses_model_weights). The job then holds no card's lane,
    // video slot or main-lane slot, so the next job starts while it encodes
    // (owner, 2026-12-16: start the next job once the weights are no longer in
    // use). Set once, by Gpu::reserve_encode at the mark (WorkQueue::on_stage_complete), only when the
    // encode's session and memory are held; never cleared. Enforced at the claim: Gpu::try_claim_stage
    // refuses, loudly, a weighted stage of such a job.
    bool             weights_done() const noexcept { return weights_done_.load(std::memory_order_acquire); }
    void             mark_weights_done() noexcept { weights_done_.store(true, std::memory_order_release); }
    // One thread at a time takes the job's encode hold at the mark (WorkQueue::on_stage_complete: two of a
    // job's stages can complete together). False: another completion is at it.
    bool             begin_encode_mark() noexcept { return !encode_mark_.exchange(true, std::memory_order_acq_rel); }
    void             end_encode_mark() noexcept { encode_mark_.store(false, std::memory_order_release); }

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

    // The first GPU is telemetry. Only the explicit user pin constrains placement.
    struct SchedulingSnapshot {
        JobState state;
        std::optional<int> pinned_gpu;
        ServiceTier tier;
        std::optional<double> urgency_budget_ms;
        int home_gpu;
    };
    SchedulingSnapshot scheduling_snapshot() const;
    int              home_gpu()    const { return scheduling_snapshot().home_gpu; }
    void             set_home_gpu(int g) { std::lock_guard lk(mu_); home_gpu_ = g; }
    JobTimings       timings()      const;
    // The job's wait clock (job_wait_clock.hpp): its total waiting time, what the force budget is counted
    // against. Made with the job; told the bot's "already waited" at the claim and every stage transition
    // after; frozen at the terminal door.
    JobWaitClock&    wait_clock() const noexcept { return *wait_clock_; }
    const std::shared_ptr<JobWaitClock>& wait_clock_ptr() const noexcept { return wait_clock_; }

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
        std::string meta;        // see JobResult::meta
    };
    ResultMeta       result_meta()  const;
    // The size alone (0: no result is held), for callers that ask it of many
    // jobs at once and want none of the strings copied.
    std::size_t      result_size()  const;

    // Every job declares its complete dependency graph before GPU execution.
    virtual std::vector<std::shared_ptr<Stage>>
        decompose(const StageDecomposerCtx& ctx) = 0;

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
    std::atomic<bool>     priority_{false};       // (priority())
    std::atomic<bool>     weights_done_{false};   // (weights_done())
    std::atomic<bool>     encode_mark_{false};    // (begin_encode_mark())
    int                   home_gpu_ = -1;
    JobTimings            timings_{};
    std::shared_ptr<JobWaitClock> wait_clock_;   // (never null; its own lock)
    Failure               failure_;   // set once, by fail()
    JobResult             result_;
    std::vector<std::shared_ptr<void>> holds_;   // host-cache holds, see add_hold
    mutable std::mutex    mu_;   // protects transitions, scheduling metadata, timings, error, result, holds
    mutable std::condition_variable terminal_cv_;   // notified on the terminal transition (wait_terminal)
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
           EncodedImageBytes image_bytes,
           double threshold = 0.2, int top_k = 250);

    ModelRef primary_model() const override { return tagger_; }
    void fund_request_storage() override;
    void release_request_storage() noexcept override { image_.release_storage(); }
    std::vector<std::shared_ptr<Stage>> decompose(const StageDecomposerCtx& ctx) override;


private:
    ModelRef tagger_;
    EncodedImageBytes image_;
    double threshold_;
    int    top_k_;
};


class BgremoveJob : public Job {
public:
    BgremoveJob(JobId id, ModelRef bgrem,
                EncodedImageBytes image_bytes,
                std::string output_format = "rgba");

    ModelRef primary_model() const override { return bgrem_; }
    void fund_request_storage() override;
    void release_request_storage() noexcept override { image_.release_storage(); }

    std::vector<std::shared_ptr<Stage>> decompose(const StageDecomposerCtx& ctx) override;

private:
    ModelRef bgrem_;
    EncodedImageBytes image_;
    std::string output_format_;
};

// One image's vision encoding (LLM_DESIGN §6.1): a CPU preparation (decode as
// PIL does, resize, patches, RoPE tables) and the tower's encode on a card.
// The result is bf16 [tokens, 1152], little-endian, row-major, with
// JobResult::meta giving its shape and the encoder identity.
class EmbedJob : public Job {
public:
    // `exclusive`: a raw image at the LLM endpoint, whose card is held for
    // EMBED until no EMBED is pending (owner, 2026-10-16; LLM_DESIGN §4.3).
    EmbedJob(JobId id, ModelRef tower, EncodedImageBytes image_bytes,
             int max_soft_tokens, bool exclusive);

    ModelRef primary_model() const override { return tower_; }
    void fund_request_storage() override;
    void release_request_storage() noexcept override { image_.release_storage(); }
    std::vector<std::shared_ptr<Stage>> decompose(const StageDecomposerCtx& ctx) override;
    bool exclusive() const noexcept { return exclusive_; }

private:
    ModelRef tower_;
    EncodedImageBytes image_;
    int max_soft_tokens_;
    bool exclusive_;
};

// An EMBED of text (text_embedder.hpp): each text's vector from a
// Qwen3-Embedding model, fp32 of unit length, little-endian: [width] for a
// request's `text`, [N, width] for its `texts`.
class TextEmbedJob : public Job {
public:
    // The texts' UTF-8 bytes, one after another (`sizes`: each text's), are
    // held as a request's bytes are (an image's container: funded from the host
    // pool while the request holds them). `list`: the request gave `texts`.
    TextEmbedJob(JobId id, ModelRef embedder, EncodedImageBytes texts, std::vector<std::size_t> sizes, bool list);

    ModelRef primary_model() const override { return embedder_; }
    bool counts_toward_main_lane() const override { return false; }
    void fund_request_storage() override;
    void release_request_storage() noexcept override { texts_.release_storage(); }
    std::vector<std::shared_ptr<Stage>> decompose(const StageDecomposerCtx& ctx) override;

private:
    ModelRef embedder_;
    EncodedImageBytes texts_;
    std::vector<std::size_t> sizes_;
    bool list_;
};

// Text EMBED fusion (the scheduler's, as SDXL denoise cohorts): ready text
// embed stages on one prepared embedder run as one stage, their texts in
// shared forwards (text_embed_batch_tokens).
bool text_embed_fusion_candidate(const std::shared_ptr<Stage>& stage);
bool text_embed_fusion_compatible(const std::shared_ptr<Stage>& left, const std::shared_ptr<Stage>& right);
// A text embed stage's texts' token counts (as text_embed_forwards takes them).
std::vector<std::int64_t> text_embed_token_counts(const std::shared_ptr<Stage>& stage);
// The most padded tokens one forward reads on `card` (text_embed_batch_tokens).
std::int64_t text_embed_card_batch_tokens(const Gpu& card);
std::shared_ptr<Stage> make_text_embed_composite(std::vector<std::shared_ptr<Stage>> members,
                                                 std::vector<std::uint64_t> claim_epochs);

class UpscaleJob : public Job {
public:
    UpscaleJob(JobId id, ModelRef upscaler,
               EncodedImageBytes image_bytes,
               int tile_size_override = 0,
               int tile_pad = 8,
               int tile_batch_override = 0);

    ModelRef primary_model() const override { return upscaler_; }
    void fund_request_storage() override;
    void release_request_storage() noexcept override { image_.release_storage(); }

    std::vector<std::shared_ptr<Stage>> decompose(const StageDecomposerCtx& ctx) override;

private:
    ModelRef upscaler_;
    EncodedImageBytes image_;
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

// Under a coverage probe with a shape (plan::PlanProbeScope), gives `request` the probed job's sizes: every
// planner's read of its job's request goes through here (params_copy_for; image_family_resource_plan.cpp).
// A name it does not know: plan::PlanProbeRefused("unknown_symbol").
void apply_probe_shape(GenerateParams& request);

class GenerateJob : public Job {
public:
    GenerateJob(JobId id, ModelFamily family, GenerateParams params);

    ModelFamily      family()        const { return family_; }
    const GenerateParams& params()   const { return params_; }
    int requested_width() const { return requested_width_; }
    int requested_height() const { return requested_height_; }

    ModelRef primary_model() const override;
    // (width, height and steps of a picture made from noise: SDXL; MOSS's and Anima's width and height, their
    // steps being their prepared prompts'. Not a job with a source
    // picture, whose prepared pixels are its own; not the video families, whose plans read the prompt's
    // token runs and the noise their host preparation made.)
    std::vector<std::pair<std::string, std::int64_t>> probe_shape() const override;
    void fund_request_storage() override;
    void release_request_storage() noexcept override;
    bool stage_consumes_request_storage(std::string_view op,
                                        bool preparation_stage) const override;

    std::vector<std::shared_ptr<Stage>>
        decompose(const StageDecomposerCtx& ctx) override;

protected:
    // A job that prepares and plans its model exactly as generation does but
    // runs its own stage graph (training).
    GenerateJob(JobId id, JobKind kind, SchedulingClass scheduling,
                ModelFamily family, GenerateParams params);

private:
    ModelFamily      family_;
    GenerateParams   params_;
    int requested_width_;
    int requested_height_;
};

}  // namespace foxburrow
