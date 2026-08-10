// eviction_market.hpp — the one pricing brain for eviction (P3 §5.3).
//
// Both askers of "whom do I displace?" — Ledger::price_eviction over its
// tenant rows, and the daemon's evict_unpinned_for over the residency
// snapshot — answer with THIS function, so the market has exactly one policy
// and one host-tested implementation. The caller maps its candidates to
// {bytes, heat} rows; the picks come back as indices into that same vector.
//
// Pricing model (see ledger.hpp price_eviction contract):
//   price(candidate) = bytes × heat
// Bytes are the reload-cost proxy — every evicted byte is re-bought over the
// link — and heat is the demand weight (measured request rate / recency;
// 1.0 when unknown, never negative).
//
// Selection:
//   1. The cheapest SINGLE candidate that covers the ask wins outright: one
//      displacement, minimal re-buy.
//   2. Otherwise greedy ascending by price-per-byte (== heat) until covered —
//      the set that buys the most room per unit of re-buy cost.
//   3. Cannot cover → empty picks (structurally impossible for this pool);
//      price/covers still report the whole pool's best effort as 0.
//
// Dependency-free and header-only on purpose: ledger_check exercises it on
// the host through Ledger::price_eviction, and the daemon links no new TU.

#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace foxburrow::market {

struct Cand {
    std::uint64_t bytes = 0;   // live bytes released if evicted
    double        heat  = 1.0; // demand weight; caller clamps to >= 0
};

struct Quote {
    std::vector<std::size_t> picks;      // indices into the candidate vector
    double                   price  = 0; // Σ bytes×heat of the picked set
    std::uint64_t            covers = 0; // bytes the picked set releases
};

[[nodiscard]] inline Quote price_cover(std::uint64_t ask,
                                       const std::vector<Cand>& cands) {
    Quote q;
    if (ask == 0) return q;

    const std::size_t none = static_cast<std::size_t>(-1);
    std::size_t single = none;
    for (std::size_t i = 0; i < cands.size(); ++i) {
        if (cands[i].bytes == 0 || cands[i].bytes < ask) continue;
        const double p = static_cast<double>(cands[i].bytes) * cands[i].heat;
        if (single == none ||
            p < static_cast<double>(cands[single].bytes) * cands[single].heat) {
            single = i;
        }
    }
    if (single != none) {
        q.picks  = {single};
        q.price  = static_cast<double>(cands[single].bytes) * cands[single].heat;
        q.covers = cands[single].bytes;
        return q;
    }

    std::vector<std::size_t> order;
    order.reserve(cands.size());
    for (std::size_t i = 0; i < cands.size(); ++i)
        if (cands[i].bytes > 0) order.push_back(i);
    // price-per-byte == heat; stable tie-break by index keeps the caller's
    // presentation order deterministic under equal heat.
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        if (cands[a].heat != cands[b].heat) return cands[a].heat < cands[b].heat;
        return a < b;
    });
    for (const std::size_t i : order) {
        if (q.covers >= ask) break;
        q.picks.push_back(i);
        q.price  += static_cast<double>(cands[i].bytes) * cands[i].heat;
        q.covers += cands[i].bytes;
    }
    if (q.covers < ask) {           // structurally impossible for this pool
        q.picks.clear();
        q.price  = 0;
        q.covers = 0;
    }
    return q;
}

}  // namespace foxburrow::market
