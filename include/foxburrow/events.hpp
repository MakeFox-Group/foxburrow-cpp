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

#include "foxburrow/model.hpp"  // ModelRef

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace foxburrow {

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
// NUMA node (bilateral pinning, per ARCHITECTURE.md §2.6).
struct PinnedMirrorAdded {
    std::string model_label;
    int         numa_node;
};

// Fires when a mirror copy is dropped from a node (pressure-driven). The
// last remaining copy is never dropped this way.
struct PinnedMirrorEvicted {
    std::string model_label;
    int         numa_node;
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

struct StageDone {
    std::string stage_id;
    std::string job_id;
};

struct StageFailed {
    std::string stage_id;
    std::string job_id;
    std::string error;
};


}  // namespace foxburrow
