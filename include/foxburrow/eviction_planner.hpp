// eviction_planner — the two-tier eviction algorithm, extracted from
// VRAMRegistry so it can be reused by the new `Gpu` / `Models` wiring
// (per ARCHITECTURE.md §3, COMPONENTS.md §F).
//
// Pure policy, no I/O, no CUDA. Takes a flat list of `Candidate`s and
// returns the IDs to evict. The caller is responsible for actually
// running the per-entry unload hook + calling emptyCache.
//
// The algorithm is unchanged from VRAMRegistry's pre-Step-1.F
// implementation: two-tier (stale → soft-active fallback) min-byte
// subset selection with reload-cost tie-break. For ≤16 candidates per
// tier the subset selection is exhaustively optimal; larger sets fall
// back to bytes-ascending greedy.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace foxburrow::eviction {

// One entry in the eviction pool. The `id` is opaque to the planner —
// the caller passes whatever lookup key it uses (VRAMRegistry passes
// its Token; the future Gpu/Models wiring will pass its own
// residency-token).
struct Candidate {
    std::uint64_t id             = 0;
    std::size_t   bytes          = 0;
    double        reload_cost_ms = 0.0;
    double        score          = 0.0;   // higher = keep; only used by
                                          // pick_single_lru tie-break
    bool          pinned         = false;
    bool          hard_active    = false; // never evictable
    bool          soft_active    = false; // phase-2 only
    int           tier           = 0;     // §S.1.13 eviction tier (evict_order;
                                           // lower = reclaimed earlier). The caller
                                           // exhausts lower tiers before higher.

    // Free-form label (used by callers for logging; planner just
    // shuttles it through in `Selection::picks` for caller's log).
    std::string   label;
};

// One subset of picks. `ids` is in candidate input order.
struct Selection {
    std::vector<std::uint64_t> ids;
    std::size_t total_bytes      = 0;
    double      total_reload_ms  = 0.0;
};

// Composite plan: phase-1 selection (stale only) + phase-2 (soft-active).
// total_*() sums both tiers.
struct PlanResult {
    Selection phase1;
    Selection phase2;
    std::size_t total_freeable_bytes() const {
        return phase1.total_bytes + phase2.total_bytes;
    }
    double total_reload_ms() const {
        return phase1.total_reload_ms + phase2.total_reload_ms;
    }
    std::size_t total_entries() const {
        return phase1.ids.size() + phase2.ids.size();
    }
    bool sufficient(std::size_t bytes_needed) const {
        return total_freeable_bytes() >= bytes_needed;
    }
};

// Plan eviction to free at least `bytes_needed` bytes.
//   - Skips pinned and hard_active candidates.
//   - Phase 1: stale-only (non-pinned, non-active) candidates.
//   - Phase 2: also dips into soft_active if phase 1 was insufficient.
// Returns ids in candidate order; the caller iterates to invoke
// unload hooks.
PlanResult plan(std::size_t bytes_needed,
                const std::vector<Candidate>& candidates);

// Pick a single victim for OOM recovery: lowest-scored non-active
// non-pinned candidate. Returns nullopt if nothing evictable.
std::optional<std::uint64_t> pick_single_lru(
    const std::vector<Candidate>& candidates);

// Every non-active non-pinned id — for hard_teardown.
std::vector<std::uint64_t> all_evictable(
    const std::vector<Candidate>& candidates);

// Min-byte subset helper (exposed for tests + reused inside plan()).
// Returns the IDs whose summed bytes are ≥ need, minimising total
// over-eviction; ties broken by minimum summed reload_cost_ms.
//
// For N ≤ 16 candidates, exhaustively optimal via subset enumeration.
// For N > 16, bytes-ascending greedy — near-optimal in practice, fast.
std::vector<std::uint64_t> pick_min_byte_subset(
    const std::vector<Candidate>& candidates,
    std::size_t need);

// PCIe-Gen3-calibrated reload-time estimator. The same constants used
// by VRAMRegistry's pre-Step-1.F estimate. ~10 GB/s effective +
// 25 ms fixed overhead.
double estimate_reload_ms(std::size_t bytes);

}  // namespace foxburrow::eviction
