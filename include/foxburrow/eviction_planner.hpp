// eviction_planner — the two-tier eviction algorithm, extracted from
// GpuLedger so it can be reused by the new `Gpu` / `Models` wiring
// (per ARCHITECTURE.md §3, COMPONENTS.md §F).
//
// Pure policy, no I/O, no CUDA. Takes a flat list of `Candidate`s and
// returns the IDs to evict. The caller is responsible for actually
// running the per-entry unload hook + calling emptyCache.
//
// The algorithm is unchanged from GpuLedger's pre-Step-1.F
// implementation: two-tier (stale → soft-active fallback) min-byte
// subset selection with reload-cost tie-break. For ≤16 candidates per
// tier the subset selection is exhaustively optimal; larger sets fall
// back to bytes-ascending greedy.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace foxburrow::eviction {

// One entry in the eviction pool. The `id` is opaque to the planner —
// the caller passes whatever lookup key it uses (GpuLedger passes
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

    // SHARED-PAYLOAD IDENTITY. `pick_min_byte_subset` optimises SUMMED DECLARED
    // BYTES, which is the one quantity that lies when several residents are
    // backed by the same payload: releasing all but the last holder frees
    // nothing, so a plan built from the sum over-promises and the caller then
    // discovers the deficit is still there.
    //
    // group_id is ContentKey::digest (0 = ungrouped, treated as unique).
    // holders > 1 means releasing THIS one alone yields 0 bytes.
    //
    // Measured on this fleet, `payload_shared_by` reports no within-card sharing
    // (157 CLIP payloads across 53 stems — SDXL finetunes ship re-serialised text
    // encoders), so today every group is a singleton and the ordering below is a
    // no-op. It is here because the cost of being wrong is a silent permanent
    // placement DEFER, and because nothing stops a future fleet from sharing.
    std::uint64_t group_id       = 0;
    int           holders        = 1;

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

    // The picks re-ordered so that every member of one shared-payload group is
    // released consecutively, LAST HOLDER LAST. A caller that releases in this
    // order and re-polls after each one sees the group's bytes actually appear
    // instead of getting nothing until it happens to reach the final holder.
    //
    // Phase 1 then phase 2, preserving the planner's own tier ordering between
    // groups: the first time a group is seen fixes its position, so this only
    // moves later members of an already-started group forward. Ungrouped
    // candidates (group_id 0) keep their relative order.
    [[nodiscard]] std::vector<std::uint64_t> group_order(
        const std::vector<Candidate>& pool) const {
        std::unordered_map<std::uint64_t, int> holders_of;
        std::unordered_map<std::uint64_t, std::uint64_t> group_of;
        for (const auto& c : pool) {
            group_of[c.id] = c.group_id;
            if (c.group_id) holders_of[c.group_id] = c.holders;
        }
        std::vector<std::uint64_t> out;
        out.reserve(phase1.ids.size() + phase2.ids.size());
        std::vector<std::uint64_t> group_seq;                 // first-seen order
        std::unordered_map<std::uint64_t, std::vector<std::uint64_t>> members;
        for (const auto* sel : {&phase1, &phase2}) {
            for (std::uint64_t id : sel->ids) {
                const std::uint64_t g = group_of.count(id) ? group_of.at(id) : 0;
                if (!g) { out.push_back(id); continue; }
                if (!members.count(g)) group_seq.push_back(g);
                members[g].push_back(id);
            }
        }
        for (std::uint64_t g : group_seq)
            for (std::uint64_t id : members[g]) out.push_back(id);
        return out;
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
// by GpuLedger's pre-Step-1.F estimate. ~10 GB/s effective +
// 25 ms fixed overhead.
double estimate_reload_ms(std::size_t bytes);

}  // namespace foxburrow::eviction
