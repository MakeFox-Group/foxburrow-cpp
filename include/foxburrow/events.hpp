// events.hpp — concrete event-type catalogue for the in-process EventBus.
//
// ErrorClass — classifies failures so the bot can decide between
// re-queue and terminal fail-fast per EXPECTATIONS.md §8 line 332.
//
// Every state change in the daemon that another subsystem might want to
// react to gets a typed struct here. Subscribe to a type, publish a value
// — the bus handles the rest (see event_bus.hpp).
//
// Step 0 status: only GPU lifecycle events are defined. The rest land as
// their publishers come online (Models in Step 1; WorkQueue / Scheduler
// in Step 1 / Step 2; pinned mirror in Step 1).

#pragma once

#include "foxburrow/model.hpp"  // ModelRef
#include "foxburrow/stage_kind.hpp"  // StageKind (stage-timing records)

#include <cstdint>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace foxburrow {

class Job;

// Failure classification for JobFailed / job_event state=failed wire
// frames. Bot dispatch uses this to decide retry vs fail-fast.
//
//   - Retryable:        transient — re-queue with preserveQueuePosition.
//   - ParamInvalid:     bad parameters in the submit (mask wrong size,
//                       unsupported steps, etc) — terminal, fail-fast.
//   - ModelNotFound:    model name doesn't resolve — terminal, fail-fast.
//   - OutOfMemoryHard:  three-tier OOM recovery exhausted on this GPU.
//                       Re-queue (different GPU may succeed).
//   - GpuFault:         CUDA/PCIe error on the GPU. GPU goes offline;
//                       job re-queues.
//   - Cancelled:        user-initiated cancel. Terminal, no retry.
//   - Capacity:         the burrow ACCEPTED the job but could not seat it
//                       within the admission-gate ceiling (~2s). Not a
//                       defect in the job and not this card being broken —
//                       the card is simply full right now. The bot re-routes
//                       to another burrow (or re-queues here after a short
//                       cooldown) with NO retry-count charge, exactly like
//                       OutOfMemoryHard, but distinguished so the burrow's
//                       own slot-learning can see how often it over-promised.
//   - Unknown:          legacy / unclassified — bot treats as Retryable
//                       once with capped backoff.
enum class ErrorClass : std::uint8_t {
    Unknown          = 0,
    Retryable        = 1,
    ParamInvalid     = 2,
    ModelNotFound    = 3,
    OutOfMemoryHard  = 4,
    GpuFault         = 5,
    Cancelled        = 6,
    Capacity         = 7,
    // No card of THIS burrow can ever run the job, whatever else it is doing:
    // every card allowed the work has no execution plan that fits its arena,
    // none was merely busy, none was offline. A burrow with larger cards may
    // still run it, so the bot offers it nowhere it was already refused and
    // ends the job once every capable burrow has refused it.
    WontFitForever   = 8,
};

inline const char* to_string(ErrorClass ec) {
    switch (ec) {
        case ErrorClass::Retryable:        return "retryable";
        case ErrorClass::ParamInvalid:     return "param_invalid";
        case ErrorClass::ModelNotFound:    return "model_not_found";
        case ErrorClass::OutOfMemoryHard:  return "oom_hard";
        case ErrorClass::GpuFault:         return "gpu_fault";
        case ErrorClass::Cancelled:        return "cancelled";
        case ErrorClass::Capacity:         return "capacity";
        case ErrorClass::WontFitForever:   return "wont_fit_forever";
        case ErrorClass::Unknown:
        default:                           return "unknown";
    }
}

// Best-effort classification of an exception's `what()` string. Used
// where the failure call site only has the legacy unstructured error
// string. Producers that know the error class precisely should pass it
// in directly via the JobFailed{...} brace-init.
// Substring classifier over the daemon's actual throw vocabulary. This is
// the interim form of EXPECTATIONS implicit §17 ("replace hardcoded
// substring matching with structured error codes from the burrow") — the
// strings below must track the real messages thrown at the deterministic
// failure sites (dispatcher.cpp resolve, tiled_vae dim checks, etc.) so a
// doomed job fails-fast instead of looping through the bot's retry path.
// A CUDA fault that CORRUPTS the device's primary context — the card is unusable until the process
// is recycled — as opposed to a recoverable bad-arg/bad-shape job error. classify_error() still
// reports these as ParamInvalid on the WIRE (audit B3): the bot fails just the one offending job and
// does NOT down / flap the whole burrow, and crucially does NOT cap-exempt-re-queue it (a GpuFault
// would, and a deterministically-faulting input would then WALK the fleet, offlining card after card).
// But the daemon runner uses THIS predicate to ALSO take the bricked card offline locally — otherwise
// the still-Online card stays idle-preferred and terminally eats every subsequent job (a blackhole).
// Context corruption triggers supervised process recreation. Hardware faults
// receive bounded probes first; an allocation-only probe cannot clear this class.
inline bool is_sticky_gpu_fault(const std::string& s) {
    // "CUDA error: unknown error" is DELIBERATELY NOT here (r-dc F1 +
    // deep-audit H2, 2026-09-02): on this fleet it is a transient KERNEL
    // LAUNCH failure under driver starvation (arena committed ~31 GiB,
    // driver-free in the low hundreds of MiB; the true stock allocator held
    // 32 MiB in 1249/1249 samples — the old forensics line mislabelled the
    // arena as "stock"), and the card keeps serving right through it. Every
    // measured occurrence was that; zero were a poisoned context. Treating
    // it as sticky offlined a healthy card — on a one-card host, the whole
    // burrow.
    // Native library executable loading can fail persistently without a CUDA
    // sticky-context flag. Stop routing work to that card until restart instead
    // of spending every job's retry budget on the same failed executable.
    if (s.find("CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER") != std::string::npos)
        return true;
    return s.find("illegal memory access")     != std::string::npos
        || s.find("device-side assert")        != std::string::npos
        || s.find("misaligned address")        != std::string::npos
        || s.find("unspecified launch failure") != std::string::npos
        || s.find("launch timed out")          != std::string::npos
        || s.find("the launch timed out")      != std::string::npos
        // The remaining device-exception classes cudart documents with the
        // same "process must be terminated and relaunched" contract as 700
        // (driver_types.h: 714 hardware stack error, 715 illegal
        // instruction, 717 invalid address space, 718 invalid PC). Strings
        // verified against libcudart.so (CUDA 13.3). 709 "context is
        // destroyed" is deliberately NOT here: it also means "primary
        // context not yet initialised" and can surface on a healthy card
        // from a driver-API call (round-9 audit).
        || s.find("hardware stack error")      != std::string::npos
        || s.find("an illegal instruction was encountered") != std::string::npos
        || s.find("global/shared address space") != std::string::npos
        || s.find("invalid program counter")   != std::string::npos;
}

inline ErrorClass classify_error(const std::string& s) {
    // ACCEPT BOUNCES ARE CLASSIFIED FIRST, ahead of the cancel rule below.
    //
    // These messages interpolate a MODEL OR LORA NAME, which is operator- and
    // user-controlled text, and the cancel rule is an unanchored substring
    // search. A LoRA called cancel_style.safetensors bouncing off a burrow
    // whose scan has not reached it yet would classify Cancelled: the bot
    // reads that as the user's own doing and drops the job instead of
    // re-routing it. That is the silent permanent failure the background-scan
    // work exists to remove, resurrected through the file's name.
    //
    // Safe in the other direction: a genuine cancellation never starts with
    // "accept: " and never contains "failed: accept: ". Both spellings appear
    // because a stage failure is wrapped as "stage N failed: <error>" before
    // it reaches here, which defeats a prefix anchor on its own.
    //
    // Why these are Capacity at all: a whole-DAG accept refusal is ROUTING
    // information -- this burrow cannot seat the family right now, another
    // one or a later moment can. Left unmatched they fell through to
    // `retryable`, the FAULT path, with user-visible error edits and backstop
    // counting. Prod 2026-08-15: an h3 job bounced off the accept gate 24
    // times in 8 minutes, erroring at the user every cycle, until the
    // backstop forced a healthy job terminal.
    if (s.find("accept: ") == 0
     || s.find("failed: accept: ") != std::string::npos)  return ErrorClass::Capacity;
    // A MODEL FILE THIS BURROW CANNOT OPEN OR READ (model_file_unreadable.hpp's kModelFileUnreadable): not
    // ready here, so the job goes to a burrow that has it, as a part the burrow advertised and lacked. Ahead
    // of the cancel rule: the message names the file's path, which is anyone's text.
    if (s.find("model file unreadable: ") != std::string::npos) return ErrorClass::ModelNotFound;
    // Internal driver-executable failure requires local card quarantine, not
    // a user retry charge. The runner's restart-required gate handles offlining.
    if (s.find("CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER") != std::string::npos)
        return ErrorClass::Capacity;
    if (s.find("cancel") != std::string::npos)            return ErrorClass::Cancelled;
    // ADMISSION-GATE CAPACITY BOUNCE: the job was accepted but the planner
    // could not seat it within the 2s ceiling — the card is full right now,
    // not broken. MUST precede every "cuda"/device rule below (the message
    // names "cuda:N") so a full card never reads as a GpuFault (which would
    // down the whole burrow) or ParamInvalid (which would terminalize a
    // perfectly good job). Distinct token so nothing else can collide.
    if (s.find("gate admission timeout") != std::string::npos)
                                                          return ErrorClass::Capacity;
    // RUNTIME OOM the local recovery ladder could not seat: the admission gate
    // DID admit this job (so it is not structurally over-size — that is caught
    // by the pixel/admission gates and classified oom_hard below), so the OOM
    // is TRANSIENT co-residency/fragmentation on this card at this instant. A
    // roomier or less-contended card serves it fine, so bounce it back as
    // CAPACITY (the bot re-routes fresh) rather than terminalising a job the
    // user would never see finish. Distinct token, MUST precede the OOM rule.
    if (s.find("card could not seat this stage now") != std::string::npos)
                                                          return ErrorClass::Capacity;
    // HOST pool full during a GPU stage (the SDXL GPU bake reserving its baked
    // master): host RAM, not a fault. Same reassignment as the card case.
    if (s.find("host pool could not seat this stage now") != std::string::npos)
                                                          return ErrorClass::Capacity;
    // A stage that outgrew its committed resource plan is a burrow planning
    // defect, never a property of the request. It read as param_invalid
    // (it names "device"), terminal at the user: glucose 2026-09-23, eight
    // waiIllustrious jobs from one user failed this way in 13 min. Reroute.
    if (s.find("exceeds its committed resource plan") != std::string::npos)
                                                          return ErrorClass::Capacity;
    // A committed stage whose streaming ring the card could not fund when the ring was first touched
    // (block_prefetcher: "committed streaming [module] ring could not be materialized"): the card is a few
    // MiB short at that instant, which is the card's state, never the request's. (Not "ring entry is
    // unavailable": that is a guard of the arena's or an abandoned arena, a fault, and stays retryable.)
    // It read as plain `retryable`, charged against the job's few fault retries with an error at the user
    // each time (glucose 2026-11-18 10:08:51, an LTX text encode 12 MiB over a 14,370 MiB
    // budget while an SDXL UNet was still being unmapped; the same job ran on sucrose seconds later).
    // Capacity re-routes it at once to another card or burrow, with the per-burrow cooldown.
    if (s.find("committed streaming ring could not be materialized") != std::string::npos
     || s.find("committed streaming module ring could not be materialized") != std::string::npos)
                                                          return ErrorClass::Capacity;
    // CO-RESIDENCY / per-type-lane-cap reject: the card is FULL of other work
    // right now (another family holds the lanes, or a distinct-pin headroom
    // gate fired), but it will free. Classifying this oom_hard made the bot
    // cap-EXEMPT re-queue it with NO cooldown, so against a single busy burrow
    // it re-offered instantly and the reject/re-queue CHURNED (real-bot soak:
    // 400+ admit-rejects, ~19 completions). Capacity re-routes cross-burrow
    // just the same AND arms the bot's ≥5s per-(job,burrow) cooldown, so it
    // backs off instead of hammering. MUST precede the "won't fit on cuda"
    // oom_hard rule below (this message also contains "cuda:N").
    // A bake that overflowed the model dtype is a deterministic parameter
    // error -- retrying re-bakes the same non-finite weights forever. MUST
    // precede the OOM/cuda rules (the message can mention dtype/device).
    if (s.find("non-finite weights") != std::string::npos)  return ErrorClass::ParamInvalid;
    // Output-edge ceiling refusals REROUTE, they don't terminalize: the
    // ceiling is PER-BURROW POLICY (carbohydrate's idle 4070 allows 8192; the
    // busy generation burrows stay at 4096), and the bot cannot route by size
    // -- the ceilings are not on its wire -- so the only way an oversized
    // upscale reaches the burrow that CAN serve it is to bounce off the ones
    // that can't. Same class as "resolution too large" below, for the same
    // reason. (Was param_invalid for one commit, which would have killed the
    // job at the first small burrow before the big one ever saw it.)
    if (s.find("exceeds max_output_edge") != std::string::npos) return ErrorClass::OutOfMemoryHard;
    if (s.find("co-residency") != std::string::npos)      return ErrorClass::Capacity;
    // A card whose CUDA context died mid-job: the burrow bounces the job as
    // capacity with its true cause named, so the bot re-routes it whole.
    if (s.find("context died") != std::string::npos)      return ErrorClass::Capacity;
    // A bare cold_infeasible with no "accept: " anywhere in it. The two accept
    // spellings that used to share this line are handled at the TOP of the
    // function now, so repeating them here would be unreachable -- and a dead
    // clause invites a future edit that believes it still decides something.
    if (s.find("cold_infeasible") != std::string::npos)   return ErrorClass::Capacity;
    if (s.find("out of memory") != std::string::npos
     || s.find("OOM") != std::string::npos
     || s.find("CUDA out of memory") != std::string::npos
     || s.find("ALLOC_FAILED") != std::string::npos
     || s.find("alloc failed") != std::string::npos)       return ErrorClass::OutOfMemoryHard;
    // A placement CAPACITY reject ("won't fit on cuda:N (resolution too large for this GPU)"):
    // this stage does not fit on ANY card of THIS burrow, but a roomier burrow (e.g. a 32 GiB
    // card) may host it. It is a capacity condition, NOT a permanent bad-input error — so classify
    // it OutOfMemoryHard (cap-exempt re-queue → the bot re-routes to another burrow), NOT
    // ParamInvalid. MUST precede the "cuda" catch-all below, since the reject text names "cuda:N"
    // and would otherwise be mis-read as a fatal device/param error and terminalized here.
    // The placement's PERMANENT form (every allowed card structurally too small, none busy, none
    // offline: Scheduler::place) says so: never re-offered to this burrow (WontFitForever).
    if (s.find("fits any card's arena on this burrow") != std::string::npos) return ErrorClass::WontFitForever;
    // A video larger than this burrow's NVENC envelope ([defaults] nvenc_max_width/height, require_encodable in
    // stage_decomposers.cpp): this burrow can never encode it, another configured larger may. Never re-offered
    // here; the bot ends the job only once every capable burrow has said so. MUST precede the "out of range"
    // ParamInvalid rule below, which the message also matches.
    if (s.find("out of range for the video encoder") != std::string::npos) return ErrorClass::WontFitForever;
    // NVENC refused the video's settings (nv_check, video_encoder.cpp): the same video is refused the same way on
    // every attempt and every card. An invalid request, not retried.
    if (s.find("the video encoder refused a video of") != std::string::npos) return ErrorClass::ParamInvalid;
    if (s.find("won't fit on cuda") != std::string::npos
     || s.find("resolution too large") != std::string::npos) return ErrorClass::OutOfMemoryHard;
    // Deterministic "the named model can't be resolved" — terminal. Covers
    // the dispatcher's resolve throws: "unknown checkpoint: X",
    // "unknown lora: X", "lora failed: X", and the bundle-resolve misses
    // ("no VAE file in registry", "no text encoder in registry").
    if (s.find("unknown checkpoint") != std::string::npos
     || s.find("unknown lora") != std::string::npos
     || s.find("lora failed") != std::string::npos
     || s.find("unknown model") != std::string::npos
     || s.find("no such model") != std::string::npos
     || s.find("not found") != std::string::npos
     || s.find("no VAE") != std::string::npos
     || s.find("no text encoder") != std::string::npos)  return ErrorClass::ModelNotFound;
    // Distinguish a HARDWARE/device fault (whole-burrow-FATAL — the bot takes the burrow
    // down) from a CUDA error provoked by a SPECIFIC JOB's input (JOB-level — failing that
    // one job must NOT down a healthy burrow). Job-attributable kernel faults FIRST →
    // ParamInvalid; then the clear hardware signatures → GpuFault; any other CUDA-tagged
    // string is treated CONSERVATIVELY as job-level, because a wrongful GpuFault kills a
    // healthy burrow (a genuinely-recurring hardware fault is caught by the bot's planned
    // per-job distinct-burrow tracking — a separate hardening). Hardware faults usually
    // carry an explicit device signature (device-lost / ECC / Xid / driver / no device).
    if (s.find("device-side assert") != std::string::npos
     || s.find("illegal memory access") != std::string::npos
     || s.find("misaligned address") != std::string::npos
     || s.find("invalid configuration argument") != std::string::npos
     || s.find("invalid device function") != std::string::npos
     || s.find("invalid argument") != std::string::npos
     || s.find("unspecified launch failure") != std::string::npos) return ErrorClass::ParamInvalid;
    if (s.find("device-lost") != std::string::npos
     || s.find("device lost") != std::string::npos
     || s.find("ECC") != std::string::npos
     || s.find("uncorrectable") != std::string::npos
     || s.find("no CUDA-capable device") != std::string::npos
     || s.find("busy or unavailable") != std::string::npos
     || s.find("not responding") != std::string::npos
     || s.find("Xid") != std::string::npos
     || s.find("driver") != std::string::npos
     || s.find("PCIe") != std::string::npos)              return ErrorClass::GpuFault;
    // "CUDA error: unknown error" — BELOW the GpuFault signatures (r-dc N2:
    // a card falling off the bus can also print it, and the explicit device
    // signature must win). What reaches here is the measured normal case
    // (deep-audit H2): a transient kernel-launch failure under driver
    // starvation while the card keeps serving. That is a CAPACITY condition
    // — the input is innocent and re-routes silently. The old fall-through
    // was the cuda catch-all's terminal ParamInvalid (never Retryable — all
    // failed rows carried retry_count=0), which is exactly how NINE jobs
    // were cancelled at users on 2026-09-02 (ids 31937644..31937687).
    if (s.find("CUDA error: unknown error") != std::string::npos)
        return ErrorClass::Capacity;
    // A library's internal failure does not establish invalid user input.
    // Preserve it as a service execution fault; device loss and allocation
    // errors have their more specific classifications above.
    if (s.find("CUBLAS_STATUS_INTERNAL_ERROR") != std::string::npos
     || s.find("CUDNN_STATUS_INTERNAL_ERROR") != std::string::npos
     || s.find("CUBLAS_STATUS_EXECUTION_FAILED") != std::string::npos
     || s.find("CUDNN_STATUS_EXECUTION_FAILED") != std::string::npos)
        return ErrorClass::Retryable;
    // A between-stages (or never-started) stall reap is the burrow failing
    // to SCHEDULE, never a defect in the job (gate #3 STAPLE-300S-PARK: a
    // parked stage of a healthy job used to fall through to Retryable — a
    // full-job redo billed to the user). Capacity → the bot re-routes it
    // whole. DELIBERATELY NOT the reap's third wording ("has been running >")
    // — a hung RUNNING stage is a wedged kernel / poisoned input (paren-bomb
    // class), and bouncing THAT as capacity would silently burn a card per
    // retry round with a duplicate possible (gate #4 STALL-TOKEN-OVERMATCH);
    // it falls through to the bounded Retryable path.
    if (s.find("job stuck between stages") != std::string::npos
     || s.find("no stage ever started") != std::string::npos)
                                                          return ErrorClass::Capacity;
    // A lane refusing an op it does not run is a ROUTING miss, not a bad
    // request: the advert/claim disagreed for a moment (F5 — "place: lane N
    // (cuda:M) denies op X" used to fall into the cuda catch-all below and
    // terminalise with a user-visible cancel while the emitting comment
    // promised a re-route). Capacity → the bot re-routes.
    if (s.find("denies op") != std::string::npos)         return ErrorClass::Capacity;
    if (s.find("CUDA") != std::string::npos
     || s.find("cuda") != std::string::npos)              return ErrorClass::ParamInvalid;
    // Deterministic bad request — terminal. Re-running won't change the
    // outcome (arch mismatch, malformed dims, out-of-range params).
    if (s.find("invalid") != std::string::npos
     || s.find("required") != std::string::npos
     || s.find("doesn't match") != std::string::npos
     || s.find("arch=") != std::string::npos
     || s.find("must be") != std::string::npos
     || s.find("must match") != std::string::npos
     || s.find("multiple of") != std::string::npos
     || s.find("out of range") != std::string::npos)      return ErrorClass::ParamInvalid;
    return ErrorClass::Retryable;
}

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
    std::string error;
    ErrorClass  error_class = ErrorClass::Unknown;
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
    std::string op_tag;   // the stage's op TYPE — the live "Generating->Decoding" label derives from
                          // this, NOT from parsing stage_id (so positional ids "<job>#<index>" are safe)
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
    std::string op_tag;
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
