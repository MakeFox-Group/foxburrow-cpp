#pragma once

// aoc.hpp — Admission/Occupancy Control, the three caps (spec §7.7).
//   AOC = min(cap1_rivalry, cap2_horizon, cap3_amort).
// cap1 is the bandwidth-overflow SPILL predicate; cap2 is the summed-occupancy /
// undivided-horizon predicate evaluated at denoise-dispatch; cap3 is the
// fusion-blind setup-amortization count. Overflow on cap1/cap2 SPILLS to the
// argmin-externality GPU — it MUST NOT co-carve (§7.7.2/§7.7.4).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace foxburrow {

// §7.7.4 cap2_horizon (summed-occupancy, UNDIVIDED horizon). The formation is
// cap2-feasible iff its measured fused runtime plus already-latched SENIOR
// occupancy completes before the evict deadline. fused_step_ms(B) is the MEASURED
// per-step time at fusion width B — never an estimate that ignores fusion.
inline bool cap2_horizon_feasible(double fused_step_ms_B, int steps,
                                  double senior_occupancy_ms,
                                  double evict_deadline_abs_ms, double now_ms) {
    const double budget = std::max(0.0, evict_deadline_abs_ms - now_ms);
    return static_cast<double>(steps) * fused_step_ms_B + senior_occupancy_ms <= budget;
}

// §7.7.5 cap3_amort (FUSION-BLIND). How many jobs are needed to amortize this
// model's setup cost: cap3 := ceil(setup_ms_self / effSPT_nofusion). Computed
// fusion-blind so the amortization horizon never assumes an unmeasured speedup.
inline int cap3_amort(double setup_ms_self, double eff_spt_nofusion_ms) {
    if (eff_spt_nofusion_ms <= 0.0) return std::numeric_limits<int>::max();
    return static_cast<int>(std::ceil(setup_ms_self / eff_spt_nofusion_ms));
}

// §7.7.5 materialization target. mat_target := max(0.15·median, k_cv·CV·median),
// k_cv := 1.0 (§7.12.10). The number of queued same-class jobs at which a cold
// materialization is worthwhile.
inline double mat_target(double median_ms, double cv, double k_cv = 1.0) {
    return std::max(0.15 * median_ms, k_cv * cv * median_ms);
}

inline constexpr int kColdCeiling = 4;   // §7.12.11

// §7.7.2 cap1_rivalry: the ledger-(i) bandwidth-overflow predicate. cap1 is
// satisfied (no spill) iff the demand-weighted share can seat the job's bytes
// before they are needed. When it CANNOT, cap1 SPILLS (the only bandwidth-
// overflow path; never co-carves with cap2).
inline bool cap1_rivalry_ok(double bytes, double demand_weighted_share_bpms,
                            double bytes_needed_by_ms) {
    if (demand_weighted_share_bpms <= 0.0) return false;
    const double seat_ms = bytes / demand_weighted_share_bpms;
    return seat_ms <= bytes_needed_by_ms;
}

// The AOC admission decision for ONE formation. A formation is AOC-admissible iff
// cap1 (bandwidth) AND cap2 (horizon) both hold AND there are enough queued jobs
// to clear the cap3 amortization (a cold setup is only worthwhile once amortized).
struct AocInputs {
    // cap1
    double bytes = 0.0;
    double demand_weighted_share_bpms = 0.0;
    double bytes_needed_by_ms = 0.0;
    // cap2
    double fused_step_ms_B = 0.0;
    int steps = 0;
    double senior_occupancy_ms = 0.0;
    double evict_deadline_abs_ms = 0.0;
    double now_ms = 0.0;
    // cap3
    double setup_ms_self = 0.0;
    double eff_spt_nofusion_ms = 0.0;
    int queued_same_class = 0;        // jobs available to amortize the setup
    bool model_already_resident = false;  // resident ⇒ no setup to amortize
};

struct AocVerdict {
    bool admissible = false;
    bool cap1_ok = false;
    bool cap2_ok = false;
    bool cap3_ok = false;     // amortization satisfied (or resident ⇒ trivially ok)
    bool spill = false;       // cap1/cap2 overflow ⇒ route to argmin-externality sink
    int cap3_required = 0;
};

inline AocVerdict aoc_admit(const AocInputs& in) {
    AocVerdict v;
    v.cap1_ok = cap1_rivalry_ok(in.bytes, in.demand_weighted_share_bpms, in.bytes_needed_by_ms);
    v.cap2_ok = cap2_horizon_feasible(in.fused_step_ms_B, in.steps, in.senior_occupancy_ms,
                                      in.evict_deadline_abs_ms, in.now_ms);
    v.cap3_required = in.model_already_resident ? 0 : cap3_amort(in.setup_ms_self, in.eff_spt_nofusion_ms);
    v.cap3_ok = in.model_already_resident || in.queued_same_class >= v.cap3_required;
    v.spill = !v.cap1_ok || !v.cap2_ok;               // overflow → spill (never co-carve)
    v.admissible = v.cap1_ok && v.cap2_ok && v.cap3_ok;
    return v;
}

}  // namespace foxburrow
