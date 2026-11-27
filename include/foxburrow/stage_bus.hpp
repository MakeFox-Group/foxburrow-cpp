#pragma once

// Per-Job tensor bus used by the foxburrow stage scheduler.
//
// Stages publish outputs at (stage_id, slot); downstream stages take
// them, possibly migrating across CUDA devices. Refcount-based: the
// declared `consumer_count` from `declare()` is decremented per take()
// and the underlying tensor is dropped when the count hits zero, so a
// big intermediate (e.g. a hires latent) doesn't pin VRAM after its
// last consumer finishes.

#include <torch/torch.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "foxburrow/stage_kind.hpp"
#include "foxburrow/h2d_transfer_scope.hpp"

namespace foxburrow {

class EventBus;
struct OutputRef;

// Wire StageBus to the global EventBus so cross-GPU handoffs publish
// TransferDone (events.hpp). nullptr = events dropped silently
// (default); main.cpp calls this once with the bus pointer.
void set_stage_bus_event_bus(EventBus* bus);

// ── Stage-load context + timing (the "loading <component>" live events AND the queue_stages rows) ──
// GpuRunner::loop sets the active job_id/stage_id/gpu_index around stage.run() (the component/cache
// layer is itself job-agnostic). Nested loaders open a ComponentLoadScope, which shows "loading
// <component>" live, records a LOAD_* timing row, and whose duration is subtracted from the parent
// stage so the stage reports PURE compute. All are no-ops when no context is set.
void set_stage_load_context(const std::string& job_id, const std::string& stage_id, int gpu_index, std::uint64_t attempt_id);
void clear_stage_load_context();
// The calling thread's load context, for a helper thread to adopt with
// set_stage_load_context so its component rows bill to the same stage.
struct StageLoadContext { std::string job_id, stage_id; int gpu_index = -1; std::uint64_t attempt_id = 0; bool active = false; };
StageLoadContext current_stage_load_context();
// The job the calling thread is running a stage for, "" outside a stage run. Lets a
// job-agnostic path (prepare_pipeline_for_generate's checkpoint produce) attach a
// job-lifetime hold to the master it just resolved without threading the id through
// every signature between the stage and the pool.
std::string stage_load_job_id();
std::string stage_load_stage_id();
// Immutable owner of this execution context; zero outside a stage/job run.
std::uint64_t stage_load_attempt_id();

// UTC epoch milliseconds (system_clock). Wire format for queue_stages timestamps.
std::int64_t now_utc_ms();

// Total component-load time (ms) charged to the active stage so far — the gpu_runner subtracts this
// from the stage's wall time to get pure compute. Reset by set_stage_load_context.
std::int64_t stage_load_total_ms();
double stage_transfer_total_ms();

// Milliseconds the active stage spent BLOCKED waiting for VRAM rather than
// working. Billed out of pure compute alongside component loads: a stage placed
// on a card that looked idle can end up behind another job's pinned components,
// and counting that wait as compute is what makes two identical jobs report
// 12.9s and 27.4s.
std::int64_t stage_vram_wait_ms();
void add_stage_vram_wait_ms(std::int64_t ms);
std::int64_t stage_alloc_ms();
void add_stage_alloc_ms(std::int64_t ms);

// Publish a finished compute stage's timing (the gpu_runner calls this; loads publish via the scope).
void publish_stage_timing(const std::string& stage_id, const std::string& job_id, int gpu_index,
                          StageKind kind, const std::string& model,
                          std::int64_t started_at_ms, std::int64_t ended_at_ms);
// Full-record overload: the gpu_runner uses it to carry the overlays (load/overlap/vram-wait/alloc
// ms + the true wall start) that previously existed only in the [gpu-N] "billed" log line.
struct StageTimingRecord;
void publish_stage_timing(const StageTimingRecord& rec);
std::size_t stage_timing_checkpoint();

// WORK A STAGE HANDS TO THREADS OF ITS OWN (LoRA files read side by side). Each
// such thread sets a load context of its own and its rows are published from
// there; the stage's thread, which only waits for them, knew nothing of it, so
// the stage's own row counted that time again and reported no load (measured
// 2026-11-26, job 990010732: two LoRAs read in 0.7 s and 5.6 s inside a
// checkpoint stage whose row said 6.9 s of its own and load_ms 0).
//
// The worker takes what it timed BEFORE it clears its context; the stage's
// thread adopts the lot after the join: the intervals count as its children
// (exclusive_stage_timing) and the clock they cover, each moment once, as load.
using StageTimedIntervals = std::vector<std::pair<std::int64_t, std::int64_t>>;
StageTimedIntervals take_stage_timed_intervals();
void adopt_stage_timed_intervals(const std::vector<StageTimedIntervals>& from_threads);
StageTimingRecord exclusive_stage_timing(StageTimingRecord rec, std::size_t checkpoint);
void set_stage_timing_members(std::vector<std::pair<std::string, std::string>> members);

// Records an actual execution attempt on success AND exception unwinding.
// Nested load/transfer rows keep their own intervals; this scope owns the rest.
class StageTimingScope {
public:
    StageTimingScope(std::string stage_id, std::string job_id, int gpu_index,
                     StageKind kind, std::string model);
    ~StageTimingScope();
    StageTimingScope(const StageTimingScope&) = delete;
    StageTimingScope& operator=(const StageTimingScope&) = delete;
    void finish();
private:
    std::string stage_id_, job_id_, model_;
    int gpu_index_;
    StageKind kind_;
    std::int64_t began_, load0_, wait0_, alloc0_, contended0_ = 0;
    std::size_t checkpoint_;
    bool finished_ = false;
};
// A running stage's progress within itself (the step hook); a no-op without an
// event bus.
struct StageProgress;
void publish_stage_progress(const StageProgress& progress);
// A running training segment's progress; a no-op without an event bus.
struct TrainProgress;
void publish_train_progress(const TrainProgress& progress);
struct TrainPreview;
void publish_train_preview(const TrainPreview& preview);
struct TrainCheckpoint;
void publish_train_checkpoint(const TrainCheckpoint& checkpoint);
struct TrainValidation;
void publish_train_validation(const TrainValidation& validation);

// A TRAINING RUN'S CARD IS NEVER TO BE HELD IDLE: from the run's first stage
// to its last, some stage of it (on the card, or file work beside it) is to be
// under way at every moment. This is the burrow checking that itself. A run is
// watched from watch_train_cover on; every stage of it lives inside a
// TrainCoverScope; and a scope that opens when none of the run's stages has
// been under way for more than half a second logs a warning that names the
// length of the gap and the stages on either side of it. A job that is not
// watched costs a map lookup and nothing else.
void watch_train_cover(const std::string& job_id);
// The same, at the start of an attempt (the job's preparation): what an
// earlier attempt of the same job left is forgotten, so the time between two
// attempts is not taken for a gap.
void begin_train_cover(const std::string& job_id);
class TrainCoverScope {
public:
    TrainCoverScope(const std::string& job_id, std::string what);
    ~TrainCoverScope();
    TrainCoverScope(const TrainCoverScope&) = delete;
    TrainCoverScope& operator=(const TrainCoverScope&) = delete;

private:
    std::string job_id_, what_;
    bool watched_ = false;
};

// At-output LoRA apply timing (z-image DiT). apply_one_zimage_lora_to_block calls add_lora_apply_us with
// its measured µs (interleaved per-block per-step); the stage calls emit_lora_apply_timing once after the
// forward to flush a SINGLE APPLY_LORA row and bill that time out of the stage's pure compute. Reset by
// set_stage_load_context.
void add_lora_apply_us(std::int64_t us);
void emit_lora_apply_timing(const std::string& model);

// LoRA host-bake read/merge split. Designed for SafetensorsFile::materialize to call
// add_lora_read_us with the µs it spent reading a tensor WHILE the gate is on
// (lora_read_gate_active); LoraBakeScope (below) gates the bake and splits the accrued read out of
// BAKE_LORA as a LOAD_LORA row. CURRENTLY UNFED: nothing in the tree calls add_lora_read_us any
// more (the LoRA deltas are RAM-resident masters by bake time — lora_master read them once, and
// that cold file read now has its own real LOAD_LORA row), so read_us is always 0 and every bake
// bills wholly as BAKE_LORA rows. The gate stays for a future in-bake read path.
// (set_lora_read_gate REMOVED — zero callers. The gate itself is set directly by stage.cpp.)
bool lora_read_gate_active();
void add_lora_read_us(std::int64_t us);

// H2DTransferScope (included above) accounts for staging-ring and direct weight
// upload attempts. ComponentLoadScope snapshots its thread-local byte counter;
// load wall time also includes preparation and waits, not just transfer time.

// Per-stage model override for the timing row; the gpu_runner sets it to the stage's gen model at
// stage start, and single-purpose family stages (LTX/H3 text/VAE/DiT) re-set it inside their own
// stage bodies. Reset by set_stage_load_context.
void set_stage_model(const std::string& model);
std::string stage_model_or(const std::string& fallback);

// VAE-KIND-SCOPED model override. get_vae used to call set_stage_model(vae) so VAE compute rows
// name the VAE — but get_vae also runs inside NON-VAE stages (img2img init encode during a denoise
// stage), and the general override then contaminated everything after it: job 31956731 (lactose)
// logged LOAD_UNET and DENOISE_BASE rows labeled "sdxl-vae-fp16-fix". The VAE name now lives in
// its own slot, applied by stage_compute_model_or ONLY when the row's resolved kind is a VAE kind.
// Reset by set_stage_load_context.
void set_stage_vae_model(const std::string& model);
// Model for a COMPUTE timing row of resolved kind `kind`: the VAE override when kind is
// VAE_ENCODE/VAE_DECODE/VAE_DECODE_TILED and one is set; else the general override; else fallback.
std::string stage_compute_model_or(StageKind kind, const std::string& fallback);

// Per-stage kind override for the timing row: a stage that decides its kind at runtime (the VAE decode
// → VAE_DECODE_TILED only when it actually tiled — VRAM-driven, not base-vs-hires) calls set_stage_kind;
// the gpu_runner uses stage_kind_or(stage_kind_from_op_tag(op_tag)). Reset by set_stage_load_context.
void set_stage_kind(StageKind kind);
StageKind stage_kind_or(StageKind fallback);

// RAII scope around one component load (checkpoint disk read / component H2D). Ctor publishes the
// live ComponentLoadStarted ("loading <component>"); dtor publishes a StageTimingRecord (the LOAD_*
// row) and adds its duration to the active stage's load accumulator. No-op outside a stage run.
//
// NESTED-WORK EXCLUSION: a scope bills its wall MINUS any time a nested timing scope already
// billed on its own row (a LoraBakeScope's bake inside LOAD_UNET, or a nested ComponentLoadScope).
// Without it the GPU-resident SDXL bake was invisible: the whole bake billed as LOAD_UNET
// (job 31955954: 17575 ms of LOAD_UNET that was mostly a 4-LoRA bake, no BAKE_LORA row), and
// wrapping the bake without the exclusion would have DOUBLE-charged t_load_total_ms instead.
class ComponentLoadScope {
public:
    ComponentLoadScope(StageKind kind, std::string model);
    ~ComponentLoadScope();
    ComponentLoadScope(const ComponentLoadScope&) = delete;
    ComponentLoadScope& operator=(const ComponentLoadScope&) = delete;
private:
    bool         active_;
    StageKind    kind_;
    std::string  model_;
    std::int64_t start_ms_;
    std::size_t timing_checkpoint_ = 0;
    std::int64_t excl_snap_  = 0;   // nested-exclusion counter at ctor
    std::uint64_t h2d_snap_  = 0;   // per-thread H2D byte counter at ctor
    std::int64_t alloc_snap_ = 0;   // stage alloc-overlay ms at ctor
    // Nested-exclusion snapshots for the ROW OVERLAYS, same idiom as
    // excl_snap_ for the duration: without them an outer scope's row
    // re-reported a nested scope's alloc_ms/h2d_bytes across its whole wall
    // (a row's alloc_ms could exceed its own net duration, and per-job sums
    // of row overlays double-counted). Benign while nested scopes load
    // host-side only; exact once any nested scope loads CUDA weights.
    // LoraBakeScope feeds the SAME twins (see its note), so a resident
    // bake's window is excluded from the enclosing row's overlays too.
    std::int64_t  excl_alloc_snap_ = 0;   // nested-billed alloc ms at ctor
    std::uint64_t excl_h2d_snap_   = 0;   // nested-billed H2D bytes at ctor
};

// RAII scope around a LoRA bake (SDXL host-bake, and the GPU-resident bakes in
// UnetModel::materialise / the Anima DiT loader). Ctor gates the LoRA delta-read timer (materialize
// accrues into it) + publishes ComponentLoadStarted(BAKE_LORA); dtor splits the bake into LOAD_LORA
// (the accrued read) + BAKE_LORA (the remaining merge) rows and charges the whole bake out of the
// parent stage's compute. The dtor also feeds the nested-exclusion counter, so an ENCLOSING
// ComponentLoadScope (LOAD_UNET around the resident bake) bills only its own load, never the bake
// — and it feeds the OVERLAY TWINS (t_nested_alloc_ms/t_nested_h2d) symmetrically, so the
// enclosing row's alloc_ms/h2d_bytes exclude the bake window too (today's resident bake feeds
// neither counter — bare .to(dev) — so both deltas are zero; the telescoping is the invariant
// that keeps a future ring-fed or alloc-bracketed bake from landing on LOAD_UNET's overlays).
// Replaces a plain ComponentLoadScope(BAKE_LORA). No-op outside a stage run.
class LoraBakeScope {
public:
    // One (name, delta-byte) pair per LoRA in the stack. The dtor emits one short LOAD_LORA + BAKE_LORA
    // row PER LoRA (model = a single name, never the joined stack) so the bot's queue_stages.model
    // varchar(128) can't overflow at any stack size; the read/merge totals are split by byte-share.
    explicit LoraBakeScope(std::vector<std::pair<std::string, std::size_t>> loras);
    ~LoraBakeScope();
    LoraBakeScope(const LoraBakeScope&) = delete;
    LoraBakeScope& operator=(const LoraBakeScope&) = delete;
private:
    bool         active_;
    std::vector<std::pair<std::string, std::size_t>> loras_;
    std::int64_t start_ms_;
    std::size_t timing_checkpoint_ = 0;
    std::int64_t excl_snap_ = 0;   // nested-exclusion counter at ctor (symmetry with ComponentLoadScope)
    // Overlay-twin snapshots, same roles as ComponentLoadScope's four.
    std::uint64_t h2d_snap_        = 0;   // per-thread H2D byte counter at ctor
    std::int64_t  alloc_snap_      = 0;   // stage alloc-overlay ms at ctor
    std::int64_t  excl_alloc_snap_ = 0;   // nested-billed alloc ms at ctor
    std::uint64_t excl_h2d_snap_   = 0;   // nested-billed H2D bytes at ctor
};

class StageBus {
public:
    StageBus() = default;

    // Producer side: declare a slot before consumers go looking. The
    // declared refcount is the number of downstream stages that will
    // read this slot. Once each consumer takes it, the bus drops it.
    void declare(const std::string& stage_id, int slot, int consumer_count);

    // Producer side: publish the actual tensor for a previously-declared slot.
    void publish(const std::string& stage_id, int slot,
                 torch::Tensor tensor, torch::Device device);

    // Consumer side: take (and decrement refcount) the tensor for a
    // slot. If the tensor isn't on `want_device`, it's transferred
    // (cross-GPU copy). Scheduling must satisfy the dependency before dispatch;
    // an unpublished or exhausted slot is an execution error, never a hidden wait.
    torch::Tensor take(const std::string& stage_id, int slot,
                       torch::Device want_device);

    // Producer-side observation: did we already publish this slot?
    bool published(const std::string& stage_id, int slot) const;

    // Non-consuming strong owners for placement/resource planning. The returned
    // vector has the same order as refs; absent/unpublished slots are undefined.
    std::vector<torch::Tensor> retained_inputs(const std::vector<OutputRef>& refs) const;

    // Releases all storage. Called when a Job completes so partial
    // intermediates don't leak.
    void clear();

    // Releases every slot whose producer stage id is in `stage_ids`
    // (i.e. all slots belonging to one Job's stages). Called by the
    // WorkQueue reaper when a terminal job is reclaimed so published-
    // but-untaken intermediates — including live CUDA tensors left by a
    // failed/cancelled job — are freed rather than pinned for process life.
    void clear_stages(const std::vector<std::string>& stage_ids);

private:
    struct Slot {
        torch::Tensor tensor;
        torch::Device device = torch::Device(torch::kCPU);
        int           refcount = 0;
        bool          published = false;
        std::uint64_t generation = 0;
        // CROSS-STREAM FENCE. Recorded on the PRODUCER's stream at publish()
        // and waited on by the consumer in take().
        //
        // The old comment justifying no fence rested on "no stage compute is
        // wrapped in a CUDAStreamGuard". That stopped being true when GPU-split
        // landed: GpuRunner wraps every stage.run() in a CUDAStreamGuard on the
        // LANE's stream, and each split lane draws a distinct non-blocking
        // stream from the pool — so it has no implicit ordering with any other
        // lane's stream or with the legacy default stream. Two lanes on one card
        // therefore let a consumer enqueue against a latent whose producing
        // kernels are still in flight, and the placer actively PREFERS the idle
        // sibling lane because busy_status() is per-lane. Held as an opaque
        // shared_ptr so this widely-included header stays free of CUDA headers;
        // stage.cpp owns the type.
        std::shared_ptr<void> ready_event;
    };
    using Key = std::pair<std::string, int>;
    struct KeyHash {
        std::size_t operator()(const Key& k) const noexcept {
            return std::hash<std::string>{}(k.first)
                 ^ (std::hash<int>{}(k.second) << 1);
        }
    };

    mutable std::shared_mutex mu_;
    std::unordered_map<Key, Slot, KeyHash> slots_;
};

}  // namespace foxburrow
