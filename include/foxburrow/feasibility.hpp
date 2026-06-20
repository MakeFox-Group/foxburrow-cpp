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
    bool horizon_feasible = false;
};

struct ForceTarget {
    int gpu_id = -1;
    bool found = false;
    bool needs_keeper_hold = false;  // §7.8.4: no horizon-feasible GPU ⇒ urgency→keeper_hold
};

// §7.8.4 / §7.8.7: pick the argmin-externality GPU bearing horizon_feasible_bit=1.
// If none carries the bit, signal keeper_hold (urgency creates horizon where none
// existed, seating exactly one formation). Forcing sets retention-heat to 0 — done
// by the caller; this only selects the target.
inline ForceTarget select_force_target(const std::vector<ForceCandidate>& cands) {
    ForceTarget t;
    double best = std::numeric_limits<double>::infinity();
    bool any_candidate = false;
    for (const auto& c : cands) {
        any_candidate = true;
        if (c.horizon_feasible && c.externality < best) {
            best = c.externality; t.gpu_id = c.gpu_id; t.found = true;
        }
    }
    if (!t.found && any_candidate) {
        // §7.8.4 sink: no horizon-feasible GPU — convert urgency to a keeper_hold
        // on the argmin-externality can_host GPU to CREATE horizon.
        double bestE = std::numeric_limits<double>::infinity();
        for (const auto& c : cands)
            if (c.externality < bestE) { bestE = c.externality; t.gpu_id = c.gpu_id; }
        t.needs_keeper_hold = true;
        t.found = t.gpu_id >= 0;
    }
    return t;
}

// ---- code_design [value-scorer] FeasibilityPredicate: D0-D3 demotion ladder ----
// §F.1.14 ladder: D0=free+speculative; D1=+idle pre-warm; D2=+cold-idle real;
// D3=(forcer-only)+last-warm-copy+active-convoy. §F.2.1 d_place = min feasible D.
// Keeper-protected sole-host residents are EXCLUDED below D3 (§7.8.2) — the caller
// fills evictable_at[] from the eviction-tier classification (eviction_tier.hpp).
enum class DemotionLevel { D0, D1, D2, D3 };
enum class ReqRole { Admission, Forcer, Formation, Child, Probe };
enum class BlockingTerm { None, Capability, Fit, Quarantine, Lease };

struct GpuFitViewD {
    double free_bytes = 0.0;
    double evictable_at[4] = {0, 0, 0, 0};   // CUMULATIVE evictable bytes at [D0],[D1],[D2],[D3]
    bool   capability_ok = true;
    bool   quarantined = false;
    bool   lease_ok = true;
};

struct FeasResultD {
    bool         ok = false;
    BlockingTerm blocking = BlockingTerm::None;
    double       honest_floor_b = 0.0;   // free + evictable_at[D]
    double       working_set_b = 0.0;
};

// §F.1 hard predicate: feasible at demotion level D for role REQ. D3 needs REQ==Forcer (§F.1.14).
inline FeasResultD feasible_at(const GpuFitViewD& g, double working_set_bytes,
                               DemotionLevel D, ReqRole REQ) {
    FeasResultD r; r.working_set_b = working_set_bytes;
    if (!g.capability_ok) { r.blocking = BlockingTerm::Capability; return r; }
    if (g.quarantined)    { r.blocking = BlockingTerm::Quarantine; return r; }
    if (!g.lease_ok)      { r.blocking = BlockingTerm::Lease; return r; }
    if (D == DemotionLevel::D3 && REQ != ReqRole::Forcer) { r.blocking = BlockingTerm::Fit; return r; }
    const int di = static_cast<int>(D);
    r.honest_floor_b = g.free_bytes + g.evictable_at[di];   // §F.1.5
    r.ok = r.honest_floor_b >= working_set_bytes;
    if (!r.ok) r.blocking = BlockingTerm::Fit;
    return r;
}

// §F.2.1 d_place = min feasible D index (0..3), or -1 if infeasible at every level.
inline int d_place(const GpuFitViewD& g, double working_set_bytes, ReqRole REQ) {
    for (int di = 0; di < 4; ++di)
        if (feasible_at(g, working_set_bytes, static_cast<DemotionLevel>(di), REQ).ok) return di;
    return -1;
}

}  // namespace foxburrow
