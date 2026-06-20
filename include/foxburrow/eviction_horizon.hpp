#pragma once

// eviction_horizon.hpp — the eviction-horizon predictor, deadline, and the
// horizon-feasibility bit (spec §7.5). DISTINCT from the can-host (VRAM-fit) bit:
//   can_host  asks "does it FIT after eviction?"  (§7.8.2)
//   horizon   asks "will it COMPLETE before its residency is evicted out from
//              under it?"  (§7.5.4)
// Both must hold for a placement to be feasible.

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace foxburrow {

// §7.5.2: evict_eta_ms := brokered_lease_high_upstream_demand / free_refit_margin.
// Higher demand (more pressure) or thinner refit margin ⇒ sooner eviction.
inline double evict_eta_ms(double lease_high_upstream_demand_bpms,
                           double free_refit_margin_bytes) {
    if (lease_high_upstream_demand_bpms <= 0.0) return std::numeric_limits<double>::infinity();
    if (free_refit_margin_bytes <= 0.0) return 0.0;   // no margin ⇒ evicts immediately
    return free_refit_margin_bytes / lease_high_upstream_demand_bpms;
}

// §7.5.3: evict_deadline_abs(M,gpu) := snapshot + min(lease_TTL, evict_eta_ms).
// A keeper_hold freezes the bytes ⇒ deadline = snapshot + lease_TTL (no
// pressure-driven early eviction).
inline double evict_deadline_abs_ms(double snapshot_walltime_ms,
                                    double lease_ttl_ms,
                                    double eta_ms,
                                    bool keeper_hold_active) {
    if (keeper_hold_active) return snapshot_walltime_ms + lease_ttl_ms;   // §7.1.6 override
    return snapshot_walltime_ms + std::min(lease_ttl_ms, eta_ms);
}

// One GPU's view for the horizon test: its predicted formation runtime for M and
// the sum of senior (already-latched) occupancy reservations on it (§7.7.4).
struct GpuHorizonView {
    double predicted_formation_runtime_ms = 0.0;
    double senior_occupancy_ms = 0.0;        // Σ senior occupancy on this GPU
    double evict_deadline_abs_ms = 0.0;      // for M on this GPU
};

// §7.5.4: a GPU is horizon-feasible for M iff the formation + senior occupancy
// completes before M's residency is evicted.
inline bool gpu_horizon_feasible(const GpuHorizonView& g, double now_ms) {
    return g.predicted_formation_runtime_ms + g.senior_occupancy_ms
           <= g.evict_deadline_abs_ms - now_ms;
}

// §7.5.4: horizon_feasible_bit_b(M) := ∃ GPU on burrow b that is horizon-feasible.
inline bool horizon_feasible_bit_b(const std::vector<GpuHorizonView>& gpus_on_b, double now_ms) {
    for (const auto& g : gpus_on_b)
        if (gpu_horizon_feasible(g, now_ms)) return true;
    return false;
}

// §7.5.5: fleet_horizon_feasible := (Σ_b horizon_feasible_bit_b) ≥ 1.
inline bool fleet_horizon_feasible(const std::vector<std::vector<GpuHorizonView>>& fleet, double now_ms) {
    for (const auto& b : fleet)
        if (horizon_feasible_bit_b(b, now_ms)) return true;
    return false;
}

}  // namespace foxburrow
