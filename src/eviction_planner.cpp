#include "foxburrow/eviction_planner.hpp"

#include <algorithm>
#include <limits>

namespace foxburrow::eviction {

namespace {

constexpr double kReloadGbps    = 10.0;
constexpr double kReloadFixedMs = 25.0;

// Helper: subset selection over a list of pointer-references into the
// caller-owned Candidate vector. Mirrors the pre-Step-1.F
// pick_min_subset() but operates on the planner's Candidate type.
struct CandRef {
    const Candidate* c;
};

std::vector<const Candidate*> pick_min_subset_refs(
    const std::vector<const Candidate*>& cands,
    std::size_t need)
{
    if (need == 0 || cands.empty()) return {};

    if (cands.size() <= 16) {
        std::vector<const Candidate*> best;
        std::size_t best_bytes  = std::numeric_limits<std::size_t>::max();
        double      best_reload = std::numeric_limits<double>::infinity();
        const std::size_t N   = cands.size();
        const std::size_t lim = (1u << N);
        for (std::size_t mask = 1; mask < lim; ++mask) {
            std::size_t b = 0;
            double      r = 0.0;
            for (std::size_t i = 0; i < N; ++i) {
                if (mask & (1u << i)) {
                    b += cands[i]->bytes;
                    r += cands[i]->reload_cost_ms;
                }
            }
            if (b < need) continue;
            if (b < best_bytes ||
                (b == best_bytes && r < best_reload))
            {
                best_bytes  = b;
                best_reload = r;
                best.clear();
                for (std::size_t i = 0; i < N; ++i) {
                    if (mask & (1u << i)) best.push_back(cands[i]);
                }
            }
        }
        // No subset reaches `need` — everything evictable together is still
        // short. Report EVERYTHING, exactly as the greedy branch below does and
        // as GpuLedger::pick_min_subset (the same algorithm) has done since the
        // "freed 0.0 MiB while a STALE entry sat right there" fix.
        //
        // Returning {} here made a card holding GiBs of evictable residency
        // price out at total_bytes 0 / total_reload_ms 0. plan() then propagated
        // the emptiness into phase 2, and scheduler.cpp scores `evict_ms =
        // plan.total_reload_ms()` with lower-is-better — so the card that must
        // shed its entire working set out-bid one with a real, costed plan. It
        // also made the DEFER diagnostic report "0.0 MiB freeable", which is the
        // precise ambiguity that log line exists to remove.
        if (best.empty()) return cands;
        return best;
    }

    // Fallback greedy: bytes-ascending to minimise over-eviction.
    auto sorted = cands;
    std::sort(sorted.begin(), sorted.end(),
              [](const Candidate* a, const Candidate* b) {
                  return a->bytes < b->bytes;
              });
    std::vector<const Candidate*> pick;
    std::size_t cum = 0;
    for (const auto* c : sorted) {
        pick.push_back(c);
        cum += c->bytes;
        if (cum >= need) break;
    }
    return pick;
}

Selection to_selection(const std::vector<const Candidate*>& pick) {
    Selection s;
    s.ids.reserve(pick.size());
    for (const auto* c : pick) {
        s.ids.push_back(c->id);
        s.total_bytes     += c->bytes;
        s.total_reload_ms += c->reload_cost_ms;
    }
    return s;
}

}  // namespace

double estimate_reload_ms(std::size_t bytes) {
    const double gb = bytes / (1024.0 * 1024.0 * 1024.0);
    return kReloadFixedMs + gb * 1000.0 / kReloadGbps;
}

PlanResult plan(std::size_t bytes_needed,
                const std::vector<Candidate>& candidates)
{
    PlanResult out;
    if (bytes_needed == 0) return out;

    // Build per-tier pools.
    std::vector<const Candidate*> phase1, phase2;
    phase1.reserve(candidates.size());
    phase2.reserve(candidates.size());
    for (const auto& c : candidates) {
        if (c.pinned || c.hard_active) continue;
        if (c.soft_active) phase2.push_back(&c);
        else               phase1.push_back(&c);
    }

    auto p1_pick = pick_min_subset_refs(phase1, bytes_needed);
    out.phase1 = to_selection(p1_pick);

    if (out.phase1.total_bytes < bytes_needed) {
        const std::size_t still = bytes_needed - out.phase1.total_bytes;
        auto p2_pick = pick_min_subset_refs(phase2, still);
        out.phase2 = to_selection(p2_pick);
    }
    return out;
}

std::optional<std::uint64_t> pick_single_lru(
    const std::vector<Candidate>& candidates)
{
    const Candidate* best = nullptr;
    for (const auto& c : candidates) {
        if (c.pinned || c.hard_active || c.soft_active) continue;
        if (!best || c.score < best->score) best = &c;
    }
    if (!best) return std::nullopt;
    return best->id;
}

std::vector<std::uint64_t> all_evictable(
    const std::vector<Candidate>& candidates)
{
    std::vector<std::uint64_t> out;
    out.reserve(candidates.size());
    for (const auto& c : candidates) {
        if (c.pinned || c.hard_active) continue;
        // hard_teardown also drops soft_active — only hard_active is sacred
        out.push_back(c.id);
    }
    return out;
}

std::vector<std::uint64_t> pick_min_byte_subset(
    const std::vector<Candidate>& candidates,
    std::size_t need)
{
    std::vector<const Candidate*> refs;
    refs.reserve(candidates.size());
    for (const auto& c : candidates) refs.push_back(&c);
    auto pick = pick_min_subset_refs(refs, need);
    std::vector<std::uint64_t> ids;
    ids.reserve(pick.size());
    for (const auto* c : pick) ids.push_back(c->id);
    return ids;
}

}  // namespace foxburrow::eviction
