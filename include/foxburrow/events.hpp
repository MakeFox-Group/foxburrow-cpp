// events.hpp — concrete event-type catalogue for the in-process EventBus.
//
// Every state change in the daemon that another subsystem might want to
// react to gets a typed struct here. Subscribe to a type, publish a value
// — the bus handles the rest (see event_bus.hpp).
//
// Step 0 status: only GPU lifecycle events are defined. The rest land as
// their publishers come online (Models in Step 1; WorkQueue / Scheduler
// in Step 1 / Step 2; pinned mirror in Step 1).

#pragma once

#include "foxburrow/failure.hpp"  // Failure (JobFailed)
#include "foxburrow/model.hpp"  // ModelRef
#include "foxburrow/stage_kind.hpp"  // StageKind (stage-timing records)
#include "foxburrow/stage_op.hpp"  // StageOp (StageStarted, StageProgress)

#include <cstdint>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace foxburrow {

class Job;

// --- GPU lifecycle ----------------------------------------------------------

struct GpuOnline {
    int index;
};

struct GpuOffline {
    int         index;
    std::string reason;
    // Capture the affected attempts at the transition, never at asynchronous
    // delivery: recovery may already have admitted different work by then.
    std::vector<std::weak_ptr<Job>> affected;
};

struct GpuBusy {
    int index;
};

struct GpuReady {
    int index;
};

// Thermal / power telemetry threshold crossing (Step 2 will publish).
struct GpuThrottle {
    int         index;
    int         temperature_c;
    bool        throttling;
    // Specific NVML clock-throttle reason(s), comma-joined (e.g.
    // "hw_thermal", "sw_power_cap", "hw_power_brake"). Empty when clearing
    // (throttling=false) or when no decodable reason is set.
    std::string reason;
};

// --- Pinned host cache (per-NUMA-node) -------------------------------------
// Fires when the cache adds a second copy of a model to its non-primary
// NUMA node (bilateral pinning, per ARCHITECTURE.md §2.6). `bytes` is the
// size of the mirror copy so the controller can track per-node footprint.
struct PinnedMirrorAdded {
    std::string model_label;
    int         numa_node;
    std::size_t bytes;
};

// Fires when a mirror copy is dropped from a node (pressure-driven). The
// last remaining copy is never dropped this way.
struct PinnedMirrorEvicted {
    std::string model_label;
    int         numa_node;
    std::size_t bytes;
};

// Fires when a per-node cache crosses its high-water mark. The cache
// controller reacts by dropping the least-demanded mirror copy on that
// node. Threshold is a runtime INI knob.
struct PinnedHostPressure {
    int         numa_node;
    std::size_t current_bytes;
    std::size_t cap_bytes;
};

// --- Demand signal (echoed from bot, also fired locally on each submit) ---
struct DemandUpdated {
    ModelRef model_ref;
    double   weight;        // decay-weighted requests per 5-min half-life
};

// --- Lookahead signal (bot hints the daemon about upcoming work) ----------
struct LookaheadUpdated {
    ModelRef model_ref;
    int      upcoming_count;
};

// --- Job + Stage lifecycle (published by WorkQueue) -----------------
struct JobSubmitted {
    std::string job_id;
    int         kind;          // JobKind
    std::uint64_t attempt_id = 0;   // immutable local Job identity, not its reusable public ID
};

struct JobAssigned {
    std::string job_id;
    int         gpu_index;
    std::uint64_t attempt_id = 0;   // immutable local Job identity, not its reusable public ID
};

struct JobDone {
    std::string job_id;
    std::size_t result_bytes;
    // What this attempt waited here and how long it was served (JobWaitClock::waited_here and served, the
    // [rtt] line's figures). -1 = not measured (e.g. the reconnect-replay publish, which has no job in
    // hand) — omitted from the wire then.
    double waited_ms = -1.0;
    double served_ms = -1.0;
    std::uint64_t attempt_id = 0;   // immutable local Job identity, not its reusable public ID
};

struct JobFailed {
    std::string job_id;
    Failure failure;                // the reason and the text; the wire class is the reason's (failure.hpp)
    std::uint64_t attempt_id = 0;   // immutable local Job identity, not its reusable public ID
};

// User-initiated cancel between submission and the first Stage placing.
struct JobCancelled {
    std::string job_id;
    std::uint64_t attempt_id = 0;   // immutable local Job identity, not its reusable public ID
};

// Bot acknowledged receipt of a Job's result bytes (or the REST DELETE
// /jobs/<id>/result was hit). Daemon dropped the result body; the job
// metadata stays for the configured ttl.
struct ResultReleased {
    std::string job_id;
    std::uint64_t attempt_id = 0;   // immutable local Job identity, not its reusable public ID
};

struct StageReady {
    std::string stage_id;
    std::string job_id;
};

struct StageAssigned {
    std::string stage_id;
    std::string job_id;
    int         gpu_index;
};

// §S.2 stage-pool-exec events. The driver publishes these from run_stage_pool_tick; the
// credit-grant builder + bot-CLAIM reconcile (sibling units) subscribe. JobAssigned/StageAssigned
// stay published too (the status/result consumers still read those).
struct JobAccepted    { std::string job_id; int home_gpu; std::uint64_t attempt_id = 0; };
struct StageClaimed   { std::string stage_id; std::string job_id; int gpu_index; std::uint64_t attempt_epoch; };
struct StageWithdrawn { std::string stage_id; std::string job_id; };
struct TailDrainReady { std::string component_group; int home_gpu; };

struct StageStarted {
    std::string stage_id;
    std::string job_id;
    int         gpu_index;
    StageOp     op;       // the stage's op — the live "Generating->Decoding" label and the progress
                          // band derive from this, NOT from parsing stage_id ("<job>#<index>")
};

// A running stage's progress within itself: the step its sampler is on. Published
// from the stage's own thread by the step hook (GpuRunner), at most once every
// two seconds a stage, so a sampling stage that runs for half a minute moves the
// job's progress while it runs. (StageStarted alone gives one number per stage:
// a job sat at "20%" for its whole sampling and jumped to 60% at the decode.)
struct StageProgress {
    std::string stage_id;
    std::string job_id;
    std::uint64_t attempt_id = 0;   // the stage's: progress of an attempt the job has left is dropped
    int         gpu_index = -1;
    StageOp     op;
    int         step = 0;     // steps done
    int         total = 0;
};

// Progress of a training job, published by the running segment every few
// optimizer steps and at its end. Surfaced as a `running` job_event carrying
// these fields, so a job that runs for many minutes shows where it is.
struct TrainProgress {
    std::string   stage_id;
    std::string   job_id;
    int           gpu_index = -1;
    std::uint64_t attempt_id = 0;
    std::int64_t  step = 0;           // optimizer steps committed so far in this run
    std::int64_t  total_steps = 0;
    int           epoch = 0;          // 0-based epoch of the last step taken
    double        loss = 0.0;         // last step
    double        loss_ema = 0.0;
    double        lr = 0.0;
    double        samples_per_s = 0.0;   // over the running segment so far
};

// A preview image a training job rendered with its adapters as they stand at
// `step` ("base" is the untrained model). Surfaced as a `train_preview` frame;
// the image itself is read from GET /api/v1/jobs/<job>/previews/<name> until
// the job's files are released.
struct TrainPreview {
    std::string   job_id;
    std::uint64_t attempt_id = 0;
    std::string   tag;                // "base", "epoch<N>", "final"
    int           sample = 0;         // index into the request's samples
    std::string   name;               // file name under the job's previews
    std::int64_t  step = 0;
    std::size_t   bytes = 0;
    int           width = 0, height = 0;
};

// A LoRA saved part-way through a training job (at a preview epoch): it is
// installed among the burrow's private LoRAs, so it is usable by its hash at
// once and the bot is told only which hash it is.
struct TrainCheckpoint {
    std::string   job_id;
    std::uint64_t attempt_id = 0;
    std::string   tag;                // "epoch<N>"
    int           epoch = 0;
    std::int64_t  step = 0;
    std::string   sha256;
    std::size_t   bytes = 0;
};

// The loss a training job measured on its held-out images with its adapters
// as they stand at `step` ("base" is the untrained model): the mean squared
// error over those images at each of `levels` (fixed noise, the same every
// time, so the figures of one job compare), and the mean of those. Surfaced
// as a `train_validation` frame.
struct TrainValidation {
    std::string   job_id;
    std::uint64_t attempt_id = 0;
    std::string   tag;                // "base", "epoch<N>", "final"
    std::int64_t  step = 0;
    int           images = 0;
    double        loss = 0.0;
    std::vector<double> levels, losses;
};

// Emitted when a stage loads a model component onto its GPU — surfaced to the bot/web as a
// "loading <component>" pseudo-stage (e.g. "loading checkpoint" for the cold disk read, "loading
// UNet"/"VAE" for the H2D) so the otherwise-frozen card shows what it's loading instead of a 30-60s
// stall. job_id/stage_id/gpu_index come from the stage's thread-local load context (set in
// GpuRunner::loop, since the component/cache layer is job-agnostic). One event per component load;
// the bot renders the latest until the next stage event supersedes it.
struct ComponentLoadStarted {
    std::string stage_id;
    std::string job_id;
    int         gpu_index;
    StageKind   kind;    // LOAD_* — the live "loading <component>" label is derived from this
    std::uint64_t attempt_id = 0;
};

// Work performed by one stage attempt or component load, including unwind on
// failure/cancellation. Timestamps are actual UTC boundaries; duration and energy
// exclude nested work. The bot stores these in queue_stages without inferring outcome.
struct StageTimingRecord {
    std::string  stage_id;
    std::string  job_id;
    int          gpu_index;
    StageKind    kind;
    std::string  model;          // model/component this stage used (checkpoint stem, VAE label, ...)
    std::int64_t started_at_ms;  // UTC epoch milliseconds
    std::int64_t ended_at_ms;    // UTC epoch milliseconds
    // ── Overlays / provenance, previously visible only in the [gpu-N] "billed" log line. ──
    // All default to "not measured" and are OMITTED from the wire frame then, so every
    // existing brace-init publish site keeps its meaning unchanged.
    std::int64_t wall_started_at_ms = 0;   // TRUE wall start of the stage attempt (compute rows:
                                           // started_at_ms is end−compute, a synthetic start; 0 = same)
    std::int64_t load_ms      = -1;  // component-load ms billed out of this compute row
    std::int64_t overlap_ms   = -1;  // co-resident overlay: ms sharing the card with another job
    std::int64_t vram_wait_ms = -1;  // overlay: ms stalled in the allocator's reclaim/wait paths
                                     // (immediate reclamation, peer-commit naps, capture-gate and
                                     // pending-free event waits; never subtracted)
    std::int64_t alloc_ms     = -1;  // overlay: allocator time inside the loads (never subtracted)
    std::uint64_t h2d_bytes   = 0;   // LOAD rows: bytes this load moved host->device (0 = none/unknown)
    // Real execution intervals belonging to this row, with nested work excluded.
    // The enclosing timestamps remain real; duration and energy use these intervals.
    std::vector<std::pair<std::int64_t, std::int64_t>> intervals{};
    std::int64_t duration_ms = -1;
    // A fused batch or LoRA stack shares one measured interval. Cumulative
    // fractions conserve integer microjoules even when the division has a remainder.
    std::uint64_t share_begin = 0, share_end = 1, share_total = 1;
    std::string cpu_meter_key{};   // composite members share their execution's CPU key
};

// A video job's stages still to run need no model weights (its NVENC encode):
// it holds no lane or slot from here (Job::weights_done). Published once, by
// WorkQueue::on_stage_complete, so the client stops counting it at once.
struct JobWeightsDone {
    std::string   job_id;
    std::uint64_t attempt_id = 0;
};

struct StageDone {
    std::string stage_id;
    std::string job_id;
    double      duration_ms;
};

struct StageFailed {
    std::string stage_id;
    std::string job_id;
    std::string error;
};

struct StageCancelled {
    std::string stage_id;
    std::string job_id;
};

// GpuLedger residency lifecycle. Emitted when a model arrives in
// or leaves a GPU's resident set. Drives the placement scorer's
// residency-bonus calculation and the bot's models_available view.
struct ModelLoaded {
    int         gpu_index;
    std::string family;     // e.g. "sdxl"
    std::string subkind;    // e.g. "unet"
    std::string label;      // checkpoint name
    std::size_t bytes;
    bool        pinned;
};
struct ModelEvicted {
    int         gpu_index;
    std::string family;
    std::string subkind;
    std::string label;
    std::size_t bytes;
};

// Host-side (FileCache) residency lifecycle for the pageable model cache.
// HostModelHomed fires when a model's host data is first built (read+parsed,
// post-math) on a NUMA node; HostModelDropped when the FileCache evicts it.
// Drives the scheduler's model->node affinity (HomeNodeRegistry): prefer
// routing a model's work to GPUs on the node where its host cache lives.
struct HostModelHomed {
    std::string label;   // path stem (matches ModelRef::label convention)
    int         node;    // NUMA node the host data was first-touched on
    std::size_t bytes;
};
struct HostModelDropped {
    std::string label;
};

// --- Inventory ------------------------------------------------------------
// File-system inventory delta — published when the model scanner picks
// up a new file under one of the configured model dirs, or notices one
// has disappeared. Consumers: WorkQueue (wake jobs that referenced the
// label), WS forwarder (emit `models_available` delta to bot).
struct ModelDiscovered {
    std::string family;
    std::string subkind;
    std::string label;
    std::string path;
};

// (`ns` on these three: the namespace the name is in, empty for the default one, which every client
// sees; a namespace's name concerns only that namespace's clients. model_registry.hpp "NAMESPACES".)
struct ModelRemoved {
    std::string family;
    std::string subkind;
    std::string label;
    std::string ns;
};

// Published when a discovered file finishes hashing and reaches Ready
// (sha256 known + classified) — distinct from ModelDiscovered, which fires
// at raw file appearance before the hash exists. The WS layer coalesces
// these into an `inventory_delta` frame so the bot can ingest a hot-dropped
// model/lora (with its hash) without a reconnect.
struct ModelReady {
    std::string name;
    std::string path;
    std::string ns;
};

// THE REGISTRY HAS SETTLED: the discovery walk finished, or a hashing /
// reclassification pass drained. The WS layer answers by re-pushing the FULL
// inventory snapshot to every connected bot as one message set, instead of
// the bot piecing 35,000 LoRAs together from per-model deltas at whatever
// rate the burrow happens to classify them. The old serial startup never
// needed this because a bot could not connect before discovery had finished;
// the background scan made that ordering go away.
struct RegistryInventorySettled {
    std::string reason;     // "discovery" | "hashing" | "sweep"
};

// Published when a name owner moves and also owns its destination name.
// A changed file version clears sha256 until verification. The WS layer uses
// a LoRA re-key only while the old name is unowned and the Ready destination
// still matches a nonempty digest; otherwise it reconciles both current names.
struct ModelRenamed {
    std::string old_name;   // old A1111 stem
    std::string new_name;   // new A1111 stem
    std::string sha256;     // verified full-file hash, empty while verification is pending
    bool        is_lora = true;
    std::string ns;         // (both names are in it: a move into another namespace is no rename)
};

// The set of standalone embeddings this burrow holds ready may have changed (the registry: one hashed,
// one gone). The WS layer sends the set whole in its next inventory_delta when it did.
struct EmbeddingsChanged {};

// --- Config -----------------------------------------------------------------
// foxburrow.ini reloaded — gates and quotas may have changed. Subscribers
// re-evaluate ineligible queued work.
struct ConfigReloaded {
    std::string path;          // typically "foxburrow.ini"
};

// --- Allocator health -------------------------------------------------------
// AllocatorFragmented was REMOVED with the allocator rewrite (G10). It reported
// a trapped-vs-releasable ratio derived from walking the caching allocator's
// segments, and drove a hard_teardown escalation. Under one carved arena that
// walk inverts permanently, and there are no segments to strand in the first
// place. It had a WS forwarder but no consumer in the bot, so removing it is a
// wire-schema removal with zero subscribers rather than a protocol break.

// --- Transfer (StageBus handoff) -------------------------------------------
// Cross-GPU tensor transfer completed. Published by StageBus::take()
// when the requested tensor's source device differs from the consumer's
// device — i.e., a real cross-GPU copy ran. The consumer was already
// woken by the bus's internal condvar; this event is for observers
// (cross-GPU traffic accounting, scheduler insight into transfer cost).
// stage_id (consumer) is left empty — StageBus::take only knows the
// producer's identity.
struct TransferDone {
    std::string stage_id;          // consumer stage (empty: not tracked)
    std::string source_stage_id;   // producer stage
    int         source_gpu;
    int         dest_gpu;
    std::size_t bytes;
};

// --- Job timeout (reserved) ------------------------------------------------
// EXPECTATIONS.md §17 explicitly forbids a poll-based "N minutes silence
// → kill" path; failure detection is event-driven via gpu_offline,
// job_event state=failed, and heartbeat loss. This struct is reserved for
// the case where a stage-level deadline (configurable per kind) is
// exceeded and the runner aborts the stage. Not yet emitted; no consumer
// today. Kept for future per-stage deadlines.
struct JobTimeout {
    std::string job_id;
    std::string reason;
};

// --- Pinned-pool slot returned ---------------------------------------------
// A PinnedSlotPool slot just transitioned in-use → free. Loaders waiting
// on the pool (because every slot was busy) can be woken.
struct PinnedSlotReturned {
    int         numa_node;
    std::size_t slot_bytes;
};

// Published by ~TenancyPins when a stage's transient hold is released (VRAM
// freed on a device). The SchedulerDriver subscribes and re-runs placement so a
// stage that was DEFERRed for transient contention is retried immediately.
struct ReservationReleased {
    int         gpu_index;
    std::size_t freed_bytes;
};

}  // namespace foxburrow
