#pragma once

// feasibility.hpp — the feasibility LATTICE + forcing (spec §7.8). Feasibility is
// a HARD PREDICATE FILTER, never a score term (§7.8.1). Evaluated in order; a job
// failing any level is excluded there:
//   1. fleet_feasible(DAG)        — ∃ burrow with can_host_dag_bit = 1
//   2. fleet_horizon_feasible      — ∃ burrow horizon-feasible (§7.5)
//   3. per-GPU fit at demotion level D
// Plus: fleet_max admission (§7.8.5), sole_host (§7.8.3), cap1 spill sink
// (§7.8.4), and TARGET-AWARE forcing with heat=0 (§7.8.7).

#include "foxburrow/eviction_horizon.hpp"

#include <cstdint>
#include <limits>
#include <vector>

namespace foxburrow {

// Per-GPU VRAM-fit view for can_host. `evictable_bytes` EXCLUDES keeper-protected
// sole-host residents (§7.8.2) — a large model's admission may NOT be declared
// feasible by evicting the last warm copy of a different sole-host model.
struct GpuFitView {
    double free_bytes = 0.0;
    double evictable_bytes = 0.0;     // evictable residents, keeper-protected EXCLUDED
};

inline bool gpu_can_host(const GpuFitView& g, double peak_resident_bytes) {
    return g.free_bytes + g.evictable_bytes >= peak_resident_bytes;
}

// §7.8.2 can_host_dag_bit_b(M): the whole DAG fits-after-eviction on some GPU of b.
inline bool can_host_dag_bit_b(const std::vector<GpuFitView>& gpus_on_b, double peak_resident_bytes) {
    for (const auto& g : gpus_on_b)
        if (gpu_can_host(g, peak_resident_bytes)) return true;
    return false;
}

// §7.8.3 host_count := Σ can_host_dag_bit over the accepted view; sole_host := (==1).
inline int host_count(const std::vector<std::vector<GpuFitView>>& fleet, double peak_resident_bytes) {
    int n = 0;
    for (const auto& b : fleet) if (can_host_dag_bit_b(b, peak_resident_bytes)) ++n;
    return n;
}
inline bool sole_host(int hc) { return hc == 1; }   // NEVER covers the zero case (§7.8.3)

enum class FeasLevel {
    Feasible,
    ExceedsLargestGpu,        // §7.8.5 fleet_max — terminal-fail at ACCEPT
    FleetInfeasible_DAG,      // level 1 fail: zero hosts
    FleetInfeasible_Horizon,  // level 2 fail
    NoGpuFit,                 // level 3 fail at demotion level D
};

struct FeasInputs {
    double peak_resident_bytes = 0.0;
    double largest_gpu_capacity_bytes = 0.0;
    std::vector<std::vector<GpuFitView>> fleet_fit;        // [burrow][gpu]
    std::vector<std::vector<GpuHorizonView>> fleet_horizon; // [burrow][gpu]
    double now_ms = 0.0;
};

// §7.8.1 the ordered lattice. Returns the FIRST level the job fails (or Feasible).
inline FeasLevel feasibility_lattice(const FeasInputs& in) {
    // §7.8.5 — peak > largest single GPU ⇒ no hardware can ever run it.
    if (in.peak_resident_bytes > in.largest_gpu_capacity_bytes)
        return FeasLevel::ExceedsLargestGpu;
    // Level 1: fleet_feasible(DAG).
    if (host_count(in.fleet_fit, in.peak_resident_bytes) < 1)
        return FeasLevel::FleetInfeasible_DAG;
    // Level 2: fleet_horizon_feasible.
    if (!fleet_horizon_feasible(in.fleet_horizon, in.now_ms))
        return FeasLevel::FleetInfeasible_Horizon;
    // Level 3: per-GPU fit at level D is implied by level-1 can_host (same predicate
    // at this demotion level), so a job passing levels 1+2 is feasible.
    return FeasLevel::Feasible;
}

// A candidate GPU for forcing / cap1-spill: its externality (cost imposed on
// others by forcing here) and whether it carries the horizon-feasible bit.
struct ForceCandidate {
    int gpu_id = -1;
    double externality = 0.0;     // lower = better (argmin-externality)
    // F1 companions (§7.12.1: time_to_progress = D + E_contended + spill_self).
    // Feeding F1 externality ALONE dropped the forced job's OWN cost: forcing
    // went affinity-blind and steered late stages onto max-reload cards — the
    // hour-18 maltose feedback leg. Both are the ms quantities the unforced
    // value() already computed for this candidate; nothing is re-derived.
    double spill_self_ms    = 0.0;  // queue wait on this card (load_penalty)
    double make_resident_ms = 0.0;  // pcie weight load + cross-GPU input xfer
    // The stage's own run on this card: its measured compute there (the card
    // model's fit, stage_compute_cost_ms) and the waits value()'s setup term
    // prices with it. Without it a forced stage went to the card that was
    // cheapest to start, not soonest done: an LTX decode forced off the
    // RTX 5090 (32 s there) onto the RTX 5080, tiled, 84 s (glucose,
    // 2026-12-15 19:28).
    double run_ms = 0.0;
};

struct ForceTarget {
    int gpu_id = -1;
    bool found = false;
};


// (The D0-D3 DEMOTION LADDER is DELETED: DemotionLevel, ReqRole, BlockingTerm,
//  GpuFitViewD, FeasResultD and the predicate over them. Every one had zero
//  references outside this header.
//
//  It could never have fired anyway: the sole try_accept call passes
//  demotion_D = 0 and the live predicate ignores the argument, so no level
//  above D0 was ever evaluated and "fleet_infeasible" was never produced. The
//  work it describes — deciding what is evictable at successive levels of
//  aggression — is done by the eviction-tier escalation in Scheduler and by
//  GpuLedger's admission ladder, both of which are live and tested.)
}  // namespace foxburrow
