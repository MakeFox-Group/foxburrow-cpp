#pragma once
// cutover_deadlines.hpp — design [cutover-automaton] WELD R-AK derived deadlines (§L.16.5/§P.23/§D.0.4-9).
//
// Computes T_cold_wcc(family,k) = bytes(family)/bw_share_wc(k) and the DERIVED-MULTIPLIER products
// genesis_quiesce + cutover_cold_budget. k = GPUs-behind-switch enters EXACTLY ONCE inside bw_share_wc
// (§P.23.2 — guards the former O(k²) genesis_fan_in double-count). No stored absolute-ms literal (§D.0.5).
// Falls to the §P.3.6 cold prior bw_share_wc = 0.55×phys_env when uncalibrated.
//
// NOTE: the design's t_cold_wcc_ms takes (ModelRef, PcieTopology, MeasurementStore); this header-only
// module keeps the FORMULA self-contained and takes (family_bytes, k, phys_env_bpms) — the caller
// supplies the bytes (from the registry) and phys_env (from the bandwidth ledger). The topo/measurement
// plumbing is the caller's, deferred with the cutover-automaton wiring.

#include <cstddef>
#include <optional>
#include <stdexcept>

namespace foxburrow {

// Operator owns ONLY these dimensionless multipliers; NO absolute-ms knob (§D.0.4). Defaults §D.0.6.
struct CutoverMultipliers {
    double                m_ceil    = 2.5;
    double                m_defer   = 4.0;
    double                m_genesis = 1.5;
    std::optional<double> m_genesis_grace;   // k-free strict-separation scalar; absent ⇒ no-op 1.0
};

// Build-/load-time lint (§D.0.7/§D.0.7a): m_defer > m_ceil >= 1, and (if present) m_genesis_grace > m_genesis >= 1.
inline void assert_multiplier_ordering(const CutoverMultipliers& m) {
    if (!(m.m_defer > m.m_ceil && m.m_ceil >= 1.0))
        throw std::runtime_error("cutover multipliers: m_defer > m_ceil >= 1 violated");
    if (!(m.m_genesis >= 1.0))   // audit: was only enforced when m_genesis_grace was present
        throw std::runtime_error("cutover multipliers: m_genesis >= 1 violated");
    if (m.m_genesis_grace.has_value() && !(*m.m_genesis_grace > m.m_genesis))
        throw std::runtime_error("cutover multipliers: m_genesis_grace > m_genesis violated");
}

// bw_share_wc(k): worst-case upstream bandwidth share under k-way demand-weighted division. k enters
// EXACTLY ONCE here (§P.23.2). Cold prior 0.55×phys_env (§P.3.6) when uncalibrated (caller passes phys_env).
inline double bw_share_wc_bpms(int gpus_behind_switch, double phys_env_bpms) {
    const int k = gpus_behind_switch < 1 ? 1 : gpus_behind_switch;
    constexpr double kColdPriorFrac = 0.55;
    return kColdPriorFrac * phys_env_bpms / static_cast<double>(k);
}

// T_cold_wcc = bytes / bw_share_wc(k)  [bytes / (bytes-per-ms) = ms]. No stored ms literal (§D.0.5).
inline double t_cold_wcc_ms(std::size_t family_bytes, int gpus_behind_switch, double phys_env_bpms) {
    const double share = bw_share_wc_bpms(gpus_behind_switch, phys_env_bpms);
    return share > 0.0 ? static_cast<double>(family_bytes) / share : 0.0;
}

// genesis_quiesce = T_cold_wcc · m_genesis (§D.0.4). k is NOT re-multiplied here (§P.23.2 k-once).
inline double genesis_quiesce_ms(double t_cold_wcc, const CutoverMultipliers& m) {
    return t_cold_wcc * m.m_genesis;
}

// cutover_cold_budget = T_cold_wcc · m_genesis · (m_genesis_grace ?: 1) (§D.0.6, R-AK-FIX-1). Scales O(k),
// NEVER O(k²) — there is no second k/fan-in factor (genesis_fan_in retired, §P.23.3a).
inline double cutover_cold_budget_ms(double t_cold_wcc, const CutoverMultipliers& m) {
    const double grace = m.m_genesis_grace.has_value() ? *m.m_genesis_grace : 1.0;
    return t_cold_wcc * m.m_genesis * grace;
}

}  // namespace foxburrow
