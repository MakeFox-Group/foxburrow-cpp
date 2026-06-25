#pragma once

// urgency.hpp — §U two-phase urgency, literal forcing-pressure model.
//
// PRE_START forcing pressure (§U.3):  pressure = urgency0 + k_age·effective_age,
// tier-anchored (§U.7.2 coupled quad) so a job forces EXACTLY at its start budget:
//   premium: urgency0=2000 → forces at 120 000 ms (2 min; INI scheduler.urgency_premium_budget_ms)
//   free:    urgency0=200  → forces at 300 000 ms (5 min; INI scheduler.urgency_free_budget_ms)
//   where k_age := (forcing_floor − urgency0) / start_budget  (loader-derived, §U.7).
//
// Forcing (§U.4) is the HARD stateless-monotone predicate: FORCED iff
// pressure ≥ forcing_floor (9800, Master Defaults Table). Forcing is the
// CORE starvation-freedom carrier — a chronically-waiting job's pressure rises
// monotonically until it forces. Forced placement runs heat=0 (§7.8.7).
//
// The signed-ms value() bonus is the forcing pressure itself (A=1 ms/unit, §U:
// forcing_pressure carries ms-of-deadline-pressure), normalized to the floor and
// scaled to a cross-job bonus ceiling. urgency0 is a FLOOR — every job carries at
// least the base pressure (the spec has no zero-urgency state; the "slop" is the
// pre-forcing budget the start-budget anchor encodes).

#include <algorithm>

namespace foxburrow {

struct UrgencyParams {
    // §U / Master Defaults Table. Premium-tier defaults; use urgency_free() for free tier.
    double urgency0 = 2000.0;        // start-budget anchor (premium 2000 / free 200)
    double k_age = 0.26;             // forcing ramp per ms (premium 0.26 / free 0.0320)
    double forcing_floor = 9800.0;   // §U.4 operator forcing threshold
    double max_bonus_ms = 30000.0;   // value() cross-job bonus ceiling
};

// §U premium tier — forces at the 30 000 ms premium start budget.
inline UrgencyParams urgency_premium() { return UrgencyParams{2000.0, 0.26, 9800.0, 30000.0}; }
// §U free tier — forces at the 300 000 ms free start budget (k_age = (9800−200)/300000).
inline UrgencyParams urgency_free()    { return UrgencyParams{200.0, 0.0320, 9800.0, 30000.0}; }

enum class UrgencyPhase { Slop, Rising, Forcing };

struct Urgency {
    double bonus_ms = 0.0;    // signed-ms value() bonus (cross-job loose-priority weight)
    UrgencyPhase phase = UrgencyPhase::Slop;
    bool force = false;       // pressure ≥ forcing_floor: force placement (displace residents)
};

// wait_ms := effective_age (now − accept_ts; §7.9.6 floor_urgency / glossary admit_epoch).
inline Urgency two_phase_urgency(double wait_ms, const UrgencyParams& p) {
    Urgency u;
    // §U.3 PRE_START forcing pressure (monotone non-decreasing in age).
    const double pressure = p.urgency0 + p.k_age * std::max(0.0, wait_ms);
    // §U.4 hard forcing predicate (stateless, monotone): the starvation-freedom carrier.
    u.force = pressure >= p.forcing_floor;
    // signed-ms value() bonus = pressure toward the floor, scaled to the ceiling.
    u.bonus_ms = std::clamp(pressure / p.forcing_floor, 0.0, 1.0) * p.max_bonus_ms;
    u.phase = u.force ? UrgencyPhase::Forcing
            : (wait_ms > 0.0 ? UrgencyPhase::Rising : UrgencyPhase::Slop);
    return u;
}

// ---- code_design [value-scorer] UrgencyModel: full §U coupled-quad API ----
// The full per-tier two-phase model the score_and_pick rewrite will consume
// (UrgencyInput carries tier/phase/t_admit). The free two_phase_urgency above
// remains the compat entry the broker calls until that rewrite lands.

enum class Lifecycle { PreStart, InFlight, Reclaim };
enum class ServiceTier { Premium, Free };

// §U.7.2 coupled quad per class; k_age DERIVED = (forcing_floor − urgency0)/budget.
struct UrgencyClassConsts {
    double urgency0 = 2000.0;
    double k_soft = 0.26;
    double k_age = 0.26;          // DERIVED (loader-asserted, §U.7.2)
    double forcing_floor = 9800.0;
    double budget = 30000.0;
    static UrgencyClassConsts derive(UrgencyClassConsts c) {
        c.k_age = (c.forcing_floor - c.urgency0) / c.budget;   // §U.7.2
        return c;
    }
    // Budgets = the wait (ms) at which a tier's job forces placement (SLA ceiling). Defaults encode
    // "no premium > 2 min, no free > 5 min"; both are INI-tunable via scheduler.urgency_*_budget_ms,
    // applied once at startup (Broker::set_urgency_budgets re-derives k_age). derive() keeps
    // k_age = (forcing_floor − urgency0)/budget consistent for whatever budget is set.
    static UrgencyClassConsts premium() { return derive({2000.0, 0.26, 0.0, 9800.0, 120000.0}); }
    static UrgencyClassConsts free()    { return derive({200.0, 0.040, 0.0, 9800.0, 300000.0}); }
};

struct UrgencyInput {
    double t_admit_ms = 0.0;      // bot-mono, NEVER reset on rehome (§U.6.9)
    double t_tick_ms = 0.0;       // frozen A-snapshot (§7.3.2)
    Lifecycle phase = Lifecycle::PreStart;
    ServiceTier tier = ServiceTier::Premium;
    double raw_age_inflight_ms = 0.0;
    double remaining_cp_ms = 0.0;
    double sunk_credit_ms = 0.0;  // κ_sunk·completed_cp (κ_sunk default 0, §U.3.5)
    double cutover_T0_ms = 0.0;
    double cutover_warmup_ms = 150000.0;   // §U.6.1
    double eps_prewarm_ms = 600.0;         // §U.8.2 force-imminent band
    double max_bonus_ms = 30000.0;
};

class UrgencyModel {
public:
    UrgencyModel() = default;
    UrgencyModel(UrgencyClassConsts prem, UrgencyClassConsts fr) : prem_(prem), free_(fr) {}
    const UrgencyClassConsts& consts(ServiceTier t) const {
        return t == ServiceTier::Premium ? prem_ : free_;
    }
    // §U.6.1 effective_age cutover ramp.
    static double effective_age(double raw_age, double now, double T0, double warmup) {
        if (warmup <= 0.0) return std::max(0.0, raw_age);
        return std::max(0.0, raw_age) * std::clamp((now - T0) / warmup, 0.0, 1.0);
    }
    // §U.3.2 PRE_START / §U.6.6 IN_FLIGHT pressure, max-carried at the flip (§U.6.5).
    double forcing_pressure(const UrgencyInput& in) const {
        const UrgencyClassConsts& c = consts(in.tier);
        const double raw_age = std::max(0.0, in.t_tick_ms - in.t_admit_ms);
        const double eff = effective_age(raw_age, in.t_tick_ms, in.cutover_T0_ms, in.cutover_warmup_ms);
        const double pre = c.urgency0 + c.k_age * eff - in.sunk_credit_ms;
        if (in.phase == Lifecycle::PreStart) return std::max(0.0, pre);
        const double dyn = c.urgency0 + c.k_age * std::max(0.0, in.raw_age_inflight_ms);
        return std::max(0.0, std::max(pre, dyn));   // §U.6.5 never decreases at flip
    }
    // §U.4.1 forcing predicate (hard, monotone) — the starvation-freedom carrier.
    bool forced(const UrgencyInput& in) const {
        return forcing_pressure(in) >= consts(in.tier).forcing_floor;
    }
    // §U.8.2 force-imminent pre-warm hint.
    bool force_imminent(const UrgencyInput& in) const {
        const UrgencyClassConsts& c = consts(in.tier);
        return !forced(in) && forcing_pressure(in) >= c.forcing_floor - in.eps_prewarm_ms;
    }
    // §7.8.1 signed-ms value() bonus, scaled to the floor.
    double urgency_ms(const UrgencyInput& in) const {
        const double ff = consts(in.tier).forcing_floor;
        return std::clamp(forcing_pressure(in) / ff, 0.0, 1.0) * in.max_bonus_ms;
    }
private:
    UrgencyClassConsts prem_ = UrgencyClassConsts::premium();
    UrgencyClassConsts free_ = UrgencyClassConsts::free();
};

}  // namespace foxburrow
