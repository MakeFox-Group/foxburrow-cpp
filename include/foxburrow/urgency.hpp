#pragma once

// urgency.hpp — a job's urgency from its waiting time (§U; design 1.2: per JOB, total waiting time).
//
// The age it is given is the job's WAITED time (JobWaitClock: what the bot says it had already waited,
// plus every instant here at which a stage of the job was Ready and none was Assigned or Running; running
// never counts, and the clock never runs backward). Readers: scheduler.cpp stage_urgency, through Broker.
//
// Forcing pressure (§U.3) rises linearly from the tier's base (urgency0) to the forcing floor, which it
// reaches exactly when the job has waited its BUDGET:
//   pressure = urgency0 + (forcing_floor − urgency0) · waited / budget
// The budget is the bot's own figure for the job when it sent one (urgency_budget_ms on the claim), else
// this daemon's for the tier ([scheduler] urgency_premium_budget_ms / urgency_free_budget_ms).
//
// Forcing (§U.4) is the hard, stateless, monotone predicate: FORCED iff the job has waited its budget.
// It is the starvation-freedom carrier: a forced stage must be placed if any card is feasible, by the
// forced ladder (the least harm to the residents), with heat = 0 (§7.8.7).
//
// The value() bonus (signed ms, the cross-job loose-priority weight) is the pressure as a share of the
// floor, scaled to a ceiling. urgency0 is a FLOOR: every job carries at least its tier's base pressure.

#include <algorithm>

namespace foxburrow {

enum class UrgencyPhase { Slop, Rising, Forcing };
enum class ServiceTier { Premium, Free };

struct Urgency {
    double bonus_ms = 0.0;    // signed-ms value() bonus (cross-job loose-priority weight)
    UrgencyPhase phase = UrgencyPhase::Slop;
    bool force = false;       // the job has waited its budget: force placement (displace residents)
};

// One tier's figures (§U.7.2).
struct UrgencyClassConsts {
    double urgency0 = 2000.0;        // the tier's base pressure
    double forcing_floor = 9800.0;   // the pressure at which a job is forced (Master Defaults Table)
    double budget = 120000.0;        // the waited time (ms) at which it gets there
    // The daemon's defaults when its INI names none.
    static UrgencyClassConsts premium() { return {2000.0, 9800.0, 120000.0}; }
    static UrgencyClassConsts free()    { return {200.0, 9800.0, 300000.0}; }
};

constexpr double kUrgencyMaxBonusMs = 30000.0;   // the value() bonus ceiling

// The urgency of a job of class `c` that has waited `waited_ms`, against `budget_ms` (the class's own, or
// the job's override: Broker::budget_ms).
inline Urgency urgency_of(double waited_ms, const UrgencyClassConsts& c, double budget_ms) {
    const double waited = std::max(0.0, waited_ms);
    Urgency u;
    u.force = budget_ms <= 0.0 || waited >= budget_ms;
    const double pressure = u.force ? c.forcing_floor
                                    : c.urgency0 + (c.forcing_floor - c.urgency0) * waited / budget_ms;
    u.bonus_ms = std::clamp(pressure / c.forcing_floor, 0.0, 1.0) * kUrgencyMaxBonusMs;
    u.phase = u.force ? UrgencyPhase::Forcing : (waited > 0.0 ? UrgencyPhase::Rising : UrgencyPhase::Slop);
    return u;
}

}  // namespace foxburrow
