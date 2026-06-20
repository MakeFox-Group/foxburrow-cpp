#pragma once

// eviction_tier.hpp — the per-component eviction tier (§S.1.13, §7.12.5): the
// priority CLASS that governs eviction ORDER, dominating the within-tier cost
// score. Two coarse partitions:
//   • evict-LAST tier  — transfer-pins + keeper-leases (§7.9). Never reclaimed by
//                        ordinary pressure; only a force-promote transaction may.
//   • evict-ELIGIBLE   — everything reclaimable, ordered by the carried ladder:
//                        speculative residents FIRST, then cold-idle reals, then
//                        warm, then hot, then the active job's own components.
// A lower evict_order() is reclaimed earlier. The tier is the PRIMARY sort key for
// eviction-candidate selection; the float-ms switch cost is the within-tier
// tiebreak. tier_epoch (§7.12.5) bumps single-writer-per-tick; re-validation is
// (residency ∧ tier_epoch_unchanged).

#include <cstdint>

namespace foxburrow {

enum class EvictTier : int {
    SpecResident = 0,   // speculative warm copy — evict FIRST (pre-exposure spec tier)
    ColdIdleReal = 1,   // cold idle real resident (not used recently, no live job)
    WarmResident = 2,   // warm real resident (moderate heat)
    HotResident  = 3,   // hot real resident (high heat / recent use)
    ActiveJob    = 4,   // a component of a currently-running job on this GPU
    EvictLast    = 5,   // transfer-pin or keeper-lease — reclaim only via force-promote
};

[[nodiscard]] inline int evict_order(EvictTier t) noexcept {
    return static_cast<int>(t);   // ascending = reclaimed earlier
}

[[nodiscard]] inline const char* evict_tier_name(EvictTier t) noexcept {
    switch (t) {
        case EvictTier::SpecResident: return "spec";
        case EvictTier::ColdIdleReal: return "cold";
        case EvictTier::WarmResident: return "warm";
        case EvictTier::HotResident:  return "hot";
        case EvictTier::ActiveJob:    return "active";
        case EvictTier::EvictLast:    return "evict-last";
    }
    return "?";
}

// Inputs the integration layer extracts per resident component.
struct EvictTierInputs {
    bool pinned_or_keeper = false;   // transfer-pin OR keeper-lease holder → evict-LAST
    bool active_job = false;         // component of a running job on this GPU
    bool speculative = false;        // a speculative (un-touched pre-warm) resident
    double heat_bias_ms = 0.0;       // retention heat (0 = cold); higher = hotter
    double hot_threshold_ms = 1000.0;// heat_bias above this ⇒ hot, else warm
};

// Classify a resident component into its eviction tier. The order of checks
// encodes the precedence: pin/keeper dominates everything (never evicted under
// ordinary pressure); a live job's components are next-most protected; then real
// residents by heat; speculative residents are the first reclaimed.
[[nodiscard]] inline EvictTier classify_evict_tier(const EvictTierInputs& in) noexcept {
    if (in.pinned_or_keeper) return EvictTier::EvictLast;
    if (in.speculative)      return EvictTier::SpecResident;  // pre-exposure spec evicts first
    if (in.active_job)       return EvictTier::ActiveJob;
    if (in.heat_bias_ms >= in.hot_threshold_ms) return EvictTier::HotResident;
    if (in.heat_bias_ms > 0.0)                  return EvictTier::WarmResident;
    return EvictTier::ColdIdleReal;
}

}  // namespace foxburrow
