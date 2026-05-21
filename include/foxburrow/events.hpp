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

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace foxburrow {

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
};

inline const char* to_string(ErrorClass ec) {
    switch (ec) {
        case ErrorClass::Retryable:        return "retryable";
        case ErrorClass::ParamInvalid:     return "param_invalid";
        case ErrorClass::ModelNotFound:    return "model_not_found";
        case ErrorClass::OutOfMemoryHard:  return "oom_hard";
        case ErrorClass::GpuFault:         return "gpu_fault";
        case ErrorClass::Cancelled:        return "cancelled";
        case ErrorClass::Unknown:
        default:                           return "unknown";
    }
}

// Best-effort classification of an exception's `what()` string. Used
// where the failure call site only has the legacy unstructured error
// string. Producers that know the error class precisely should pass it
// in directly via the JobFailed{...} brace-init.
inline ErrorClass classify_error(const std::string& s) {
    if (s.find("cancel") != std::string::npos)            return ErrorClass::Cancelled;
    if (s.find("out of memory") != std::string::npos
     || s.find("OOM") != std::string::npos)               return ErrorClass::OutOfMemoryHard;
    if (s.find("not found") != std::string::npos
     || s.find("unknown model") != std::string::npos
     || s.find("no such model") != std::string::npos)     return ErrorClass::ModelNotFound;
    if (s.find("invalid") != std::string::npos
     || s.find("required") != std::string::npos)          return ErrorClass::ParamInvalid;
    if (s.find("CUDA") != std::string::npos
     || s.find("cuda") != std::string::npos
     || s.find("driver") != std::string::npos)            return ErrorClass::GpuFault;
    return ErrorClass::Retryable;
}

// --- GPU lifecycle ----------------------------------------------------------

struct GpuOnline {
    int index;
};

struct GpuOffline {
    int         index;
    std::string reason;
};

struct GpuBusy {
    int index;
};

struct GpuReady {
    int index;
};

// Thermal / power telemetry threshold crossing (Step 2 will publish).
struct GpuThrottle {
    int  index;
    int  temperature_c;
    bool throttling;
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

// --- v2 Job + Stage lifecycle (published by v2::WorkQueue) -----------------
struct JobSubmitted {
    std::string job_id;
    int         kind;          // v2::JobKind
};

struct JobAssigned {
    std::string job_id;
    int         gpu_index;
};

struct JobDone {
    std::string job_id;
    std::size_t result_bytes;
};

struct JobFailed {
    std::string job_id;
    std::string error;
    ErrorClass  error_class = ErrorClass::Unknown;
};

// User-initiated cancel between submission and the first Stage placing.
struct JobCancelled {
    std::string job_id;
};

// Bot acknowledged receipt of a Job's result bytes (or the REST DELETE
// /jobs/<id>/result was hit). Daemon dropped the result body; the job
// metadata stays for the configured ttl.
struct ResultReleased {
    std::string job_id;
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

struct StageStarted {
    std::string stage_id;
    std::string job_id;
    int         gpu_index;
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

// VRAMRegistry residency lifecycle. Emitted when a model arrives in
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

struct ModelRemoved {
    std::string family;
    std::string subkind;
    std::string label;
};

// --- Config -----------------------------------------------------------------
// foxburrow.ini reloaded — gates and quotas may have changed. Subscribers
// re-evaluate ineligible queued work.
struct ConfigReloaded {
    std::string path;          // typically "foxburrow.ini"
};

// --- Allocator health -------------------------------------------------------
// Allocator fragmentation crossed configured threshold on a device. The
// runner reacts by scheduling a hard_teardown at the next safe point
// (no in-flight stages on the device).
struct AllocatorFragmented {
    int          gpu_index;
    double       fragmentation_ratio;   // 0.0 = perfectly packed, 1.0 = worst
};

// --- Transfer (StageBus handoff) -------------------------------------------
// Cross-GPU tensor transfer completed and the consumer Stage may proceed.
// Published by StageBus::publish() when the destination tensor is ready
// on the consumer's device.
struct TransferDone {
    std::string stage_id;          // consumer stage
    std::string source_stage_id;   // producer stage
    int         source_gpu;
    int         dest_gpu;
    std::size_t bytes;
};

// --- TRT engine build ------------------------------------------------------
// Published when a TensorRT engine build (background, off the hot path)
// completes. The model is moved out of the warming_up state and becomes
// schedulable again.
struct TrtBuildDone {
    std::string model_label;
    int         gpu_index;
    bool        success;
    std::string error;             // empty when success=true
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

}  // namespace foxburrow
