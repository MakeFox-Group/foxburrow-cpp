#pragma once

// forced_ladder.hpp — FORCING orchestration (§ glossary line 125; §7.8.4;
// §SA.13.3). Forcing is a CLASS-II CONSTRAINT, not a score term: once a job has
// waited into the urgency FORCING phase it MUST run, and the scheduler places it
// by the F0..F4 ladder below (soonest to progress: eviction + bytes to move +
// queue + its own run on the card) rather than rejecting. Only the scheduler's
// forcing phase uses it, so placement otherwise stays the pure cost ranker.

#include "foxburrow/feasibility.hpp"
#include "foxburrow/urgency.hpp"

#include <vector>

namespace foxburrow {

struct ForceDecision {
    bool       active = false;        // true ⇒ urgency compelled a forced placement
    ForceTarget target{};             // the selected GPU (see feasibility.hpp)
};

// ---- code_design [value-scorer] F0-F4 forced ladder (ForcedKey, §7.12.1) ----
// Target-aware forcing ranks feasible-at-D_force GPUs by the ForcedKey lexicographic
// tuple (argmin switch_externality is the F1 driver): F0 hard-deadline class (higher
// urgency first), F1 time_to_progress=D+E_contended+spill_self+run (lower first), F2 ε-band
// = max(2.0, 0.001·max(urgency,ttp)), F3 last-warm custody (prefer NOT last-warm),
// F4 lowest GPU UUID then ascending stage_id. The caller fills the fields from the
// forced-path ValueScorer (switch_externality via reload_ext-on-forced) + keeper state.
struct ForcedCandidateD {
    int gpu_index = -1;
    int d_force = 0;                      // §F.3.1 min D feasible at REQ=Forcer
    double switch_externality_ms = 0;     // reload_ext-on-forced-path
    double hard_deadline_ms = 0;          // F0: true urgency under T_tick (higher = first)
    double time_to_progress_ms = 0;       // F1: D + E_contended + spill_self + run (lower = first)
    bool   last_warm_custody = false;     // F3: holds the last warm copy (deprioritize)
    unsigned long long gpu_uuid_lo = 0;   // F4 tiebreak
    int    stage_id = 0;                  // F4 final tiebreak
};

struct ForcedPickD { int gpu_index = -1; int d_force = 0; double switch_externality_ms = 0; bool found = false; };

// §7.12.1 F0..F4 lexicographic comparator (a strictly better than b).
[[nodiscard]] inline bool forced_better(const ForcedCandidateD& a, const ForcedCandidateD& b) {
    const double eps = std::max(2.0, 0.001 * std::max(std::max(a.hard_deadline_ms, b.hard_deadline_ms),
                                                      std::max(a.time_to_progress_ms, b.time_to_progress_ms)));
    if (std::abs(a.hard_deadline_ms - b.hard_deadline_ms) > eps)        // F0 (desc urgency)
        return a.hard_deadline_ms > b.hard_deadline_ms;
    if (std::abs(a.time_to_progress_ms - b.time_to_progress_ms) > eps)  // F1 (asc ttp)
        return a.time_to_progress_ms < b.time_to_progress_ms;
    if (a.last_warm_custody != b.last_warm_custody)                     // F3 (prefer NOT last-warm)
        return !a.last_warm_custody;
    if (a.gpu_uuid_lo != b.gpu_uuid_lo) return a.gpu_uuid_lo < b.gpu_uuid_lo;  // F4 UUID
    return a.stage_id < b.stage_id;                                            // F4 stage_id
}

// §7.12.1 pick the F0..F4-argmin GPU (genuine-sink ⇒ found=false ⇒ caller FAILs §F.3.9).
[[nodiscard]] inline ForcedPickD forced_ladder_pick(const std::vector<ForcedCandidateD>& cands) {
    ForcedPickD best;
    const ForcedCandidateD* winner = nullptr;
    for (const auto& c : cands)
        if (!winner || forced_better(c, *winner)) winner = &c;
    if (winner) best = {winner->gpu_index, winner->d_force, winner->switch_externality_ms, true};
    return best;
}

}  // namespace foxburrow
