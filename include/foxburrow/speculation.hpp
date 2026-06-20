#pragma once

// speculation.hpp — pre-warm / speculation governance (spec §7.10).
//   • ε floor (§7.10.6): the speculative kind-weight is SIZE-DEPENDENT — it
//     measures whether the model physically fits in the idle window, NOT reuse
//     frequency. REJECT_SPEC fires when it cannot prewarm in time.
//   • payoff prior (§7.10.7): a computable cold-start payoff window so the
//     keeper-hold/spec pre-debit is defined on first sighting.
//   • ski-rental governor (§7.10.2): worst-case-abort is PRE-DEBITED; credit
//     accrues only on REALIZED payoff (touch). Self-disables under bad prediction.
//   • Doctrine: spec is idle-bridge-only, evict-FIRST, real work strictly
//     preempts (§7.10.4/§7.10.9); NEVER a feasibility predicate or value() term.

#include <algorithm>
#include <cstdint>

namespace foxburrow {

struct SpecAdmission {
    double epsilon = 0.0;   // speculative kind-weight for ledger (i)
    bool reject = false;    // REJECT_SPEC: physically can't prewarm in the idle window
    double fit_fraction = 0.0;
};

// §7.10.6. ε_cap is the per-model speculative share ceiling (dimensionless 0.10);
// fit_fraction = bytes_M / (raw_low · idle_bridge_horizon_ms). Because bytes_M is
// in the numerator, ε grows with model size (corrects the size-invariance defect).
inline SpecAdmission spec_epsilon(std::uint64_t bytes_M,
                                  double raw_low_bpms,
                                  double idle_bridge_horizon_ms,
                                  double eps_min,
                                  double eps_cap = 0.10) {
    SpecAdmission a;
    const double denom = raw_low_bpms * idle_bridge_horizon_ms;
    if (denom <= 0.0) { a.reject = true; a.fit_fraction = 1.0; a.epsilon = eps_cap; return a; }
    a.fit_fraction = static_cast<double>(bytes_M) / denom;
    a.reject = a.fit_fraction > eps_cap;           // can't physically prewarm in the window
    a.epsilon = std::clamp(a.fit_fraction, eps_min, eps_cap);
    return a;
}

// §7.10.7: payoff window for the keeper-hold/spec pre-debit on a never-seen
// sole-host M. Scales the family prior by the model's relative size; the prior
// itself defaults to 4·median_interarrival on total cold-start (§7.12.13).
inline double payoff_window_ms(double family_prior_reuse_ms,
                               std::uint64_t bytes_M,
                               std::uint64_t family_median_bytes) {
    if (family_median_bytes == 0) return family_prior_reuse_ms;
    return family_prior_reuse_ms *
           (static_cast<double>(bytes_M) / static_cast<double>(family_median_bytes));
}

inline double family_prior_reuse_ms_coldstart(double median_interarrival_family_ms) {
    return 4.0 * median_interarrival_family_ms;     // §7.12.13 total-cold-start default
}

// §7.10.2 ski-rental governor. The worst-case-abort cost is PRE-DEBITED at
// prewarm-start; a TOUCH (realized payoff) credits the saved cold-load; a wasted
// (evicted-unmatched) prewarm leaves the pre-debit standing. When cumulative
// credit falls below the disable floor the model self-disables from speculation.
class SpecGovernor {
public:
    explicit SpecGovernor(double disable_floor_ms = -3.0e4) : disable_floor_(disable_floor_ms) {}

    void on_prewarm_start(double worst_case_abort_ms) { credit_ms_ -= worst_case_abort_ms; ++started_; }

    // Touch: the spec resident was claimed by real work (§7.6.5) — it saved a
    // cold load. Credit the realized payoff.
    void on_touch(double saved_cold_load_ms) { credit_ms_ += saved_cold_load_ms; ++touched_; }

    // The prewarm was evicted without ever being touched (§S.11.4 reactivation
    // miss): the pre-debit stands and we record the miss for the disable signal.
    void on_evicted_unmatched() { ++wasted_; }

    [[nodiscard]] bool enabled() const { return credit_ms_ > disable_floor_; }
    [[nodiscard]] double credit_ms() const { return credit_ms_; }
    [[nodiscard]] std::uint64_t started() const { return started_; }
    [[nodiscard]] std::uint64_t touched() const { return touched_; }
    [[nodiscard]] std::uint64_t wasted() const { return wasted_; }

    // Should we speculatively prewarm M now? Requires: not rejected by the ε
    // floor, the governor still enabled, and the optimistic prewarm completes
    // within the idle window with room to be useful (ski-rental "buy" decision:
    // the predicted payoff exceeds the worst-case sunk cost).
    [[nodiscard]] bool should_prewarm(const SpecAdmission& adm,
                                      double predicted_payoff_ms,
                                      double worst_case_abort_ms) const {
        return !adm.reject && enabled() && predicted_payoff_ms >= worst_case_abort_ms;
    }

private:
    double credit_ms_ = 0.0;
    double disable_floor_;
    std::uint64_t started_ = 0, touched_ = 0, wasted_ = 0;
};

}  // namespace foxburrow
