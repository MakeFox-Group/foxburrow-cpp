// value_scorer.hpp — the value() signed-ms argMAX ranker (spec §7.8.7 / §7.10.1 /
// §7.10.3). Feasibility is a HARD FILTER applied FIRST (feasibility.hpp); value()
// only RANKS the already-feasible candidates. Per-GPU value is the negative
// switch cost plus (unforced) the retention-heat bias; ties break by bridge-
// spread (§7.6.6, least-loaded switch). The per-JOB value adds the two-phase
// urgency bonus and is what cross-job loose-priority orders on.
#pragma once

#include "foxburrow/urgency.hpp"

#include <cmath>
#include <limits>
#include <vector>

namespace foxburrow {

// One feasible (GPU) placement candidate for value().
struct ValueCandidate {
    int gpu_id = -1;
    double switch_cost_ms = 0.0;   // component-delta switch cost; 0 when M is resident
    double heat_bias_ms = 0.0;     // retention-heat bias (already 0 if forced)
    double switch_load = 0.0;      // §7.6.6 bridge-spread tiebreak — lower is less loaded
    bool   fits_free = false;      // effective_cost <= available_bytes: fits WITHOUT eviction
                                   // (and, since effective_cost credits resident components by
                                   // content payload, a card already holding the stage's keep-set
                                   // — e.g. the CLIPs for text_encode — is always fits_free).
                                   // The unforced argmax prefers fits_free candidates so a stage
                                   // never evicts/reloads on a busy card when a free card (or one
                                   // already holding its encoders) exists. LoRA-safe: the payload
                                   // credit is the BASE component (LoRA applied at-output); a baked
                                   // variant carries a distinct payload, so it only credits an
                                   // identical baked stack — never wrong-conditioning reuse.
    int policy_preference = 0;
};

// §7.10.3 per-GPU value: −switch_cost + heat (heat already zeroed on the forced path).
inline double candidate_value_ms(const ValueCandidate& c, bool forced) {
    return -c.switch_cost_ms + (forced ? 0.0 : c.heat_bias_ms);
}

struct ValuePick {
    int gpu_id = -1;
    double value_ms = -std::numeric_limits<double>::infinity();
    bool found = false;
};

// argMAX over feasible candidates, bridge-spread (§7.6.6) breaking value ties.
inline ValuePick argmax_value(const std::vector<ValueCandidate>& cands, bool forced) {
    ValuePick best;
    double best_load = std::numeric_limits<double>::infinity();
    int best_preference = -1;
    for (const auto& c : cands) {
        const double v = candidate_value_ms(c, forced);
        // An explicit INI preference is policy, not a final floating-point
        // tiebreak. Rank permitted cards by it first, then minimize measured
        // execution cost within that policy class.
        const bool preferred = !best.found || c.policy_preference > best_preference;
        const bool same_preference = best.found && c.policy_preference == best_preference;
        const bool strictly_better = same_preference && v > best.value_ms + 1e-6;
        const bool tie_better = same_preference && std::abs(v - best.value_ms) <= 1e-6
                                && c.switch_load < best_load;
        if (preferred || strictly_better || tie_better) {
            best.found = true; best.gpu_id = c.gpu_id; best.value_ms = v; best_load = c.switch_load;
            best_preference = c.policy_preference;
        }
    }
    return best;
}

// Per-JOB value for cross-job LOOSE-priority ordering: the best feasible
// placement value plus the job's two-phase urgency bonus. A job with no feasible
// candidate has −inf value (it is not schedulable this round).
inline double job_value_ms(const std::vector<ValueCandidate>& cands, const Urgency& u) {
    const ValuePick p = argmax_value(cands, u.force);
    if (!p.found) return -std::numeric_limits<double>::infinity();
    return p.value_ms + u.bonus_ms;
}

// ---- code_design [value-scorer] 8-term value() (ValueCoeffs, §7.2.1 canonical) ----
// total = A·urgency + B·affinity + C_eff·speed + protect − D·setup − E·transfer
//         − F·spill_self − H·reload_ext   (signed-ms, higher=better).
// The caller (score_and_pick rewrite) computes the per-(S,G) term inputs from
// EvictionPlanner (setup/reload_ext), MeasurementStore (speed), PCIe (transfer),
// the level-D spill (spill_self), UrgencyModel (urgency), and keeper state (protect).
struct ValueCoeffs {
    double A = 1.0;   // urgency (numeraire, NOT tunable — §7.2.2)
    double B = 0.6;   // affinity
    double C = 0.4;   // speed (C_eff = C·conf_mag, §7.9.2)
    double D = 1.0;   // setup
    double E = 1.0;   // transfer
    double F = 0.8;   // spill_self
    double H = 1.0;   // reload_ext
    double P_last_floor = 30000.0;   // §7.13.2 (loader: keeper_floor>P_last_floor>0, §7.13.6)
    double keeper_floor = 45000.0;
};

struct ValueTerms {
    double urgency = 0, affinity = 0, speed = 0, protect = 0;
    double setup = 0, transfer = 0, spill_self = 0, reload_ext = 0;
    double total = 0;
};

// Per-(S,G) term inputs (signed-ms), supplied by the caller. On the FORCED path the
// caller passes reload_ext_ms=0 + heat=0 (§7.12.1 H×0).
struct ValueInputs {
    double urgency_ms = 0, affinity_ms = 0, speed_ms = 0, protect_ms = 0;
    double setup_ms = 0, transfer_ms = 0, spill_self_ms = 0, reload_ext_ms = 0;
    double conf_mag = 1.0;   // §7.9.2 C_eff scaler
};

// §7.2.1 the canonical signed-ms value() (higher=better) — REPLACES the 3-term reduction.
inline ValueTerms value_8term(const ValueInputs& in, const ValueCoeffs& k) {
    ValueTerms t;
    t.urgency    = k.A * in.urgency_ms;
    t.affinity   = k.B * in.affinity_ms;
    t.speed      = k.C * in.conf_mag * in.speed_ms;   // C_eff = C·conf_mag
    t.protect    = in.protect_ms;                     // signed-ms protection bonus (keeper)
    t.setup      = k.D * in.setup_ms;
    t.transfer   = k.E * in.transfer_ms;
    t.spill_self = k.F * in.spill_self_ms;
    t.reload_ext = k.H * in.reload_ext_ms;
    t.total = t.urgency + t.affinity + t.speed + t.protect
            - t.setup - t.transfer - t.spill_self - t.reload_ext;
    return t;
}

}  // namespace foxburrow
