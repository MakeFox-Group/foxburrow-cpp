// ledger_check — acceptance tests for the Ledger core (P1 deliverable 1).
//
// HOST-ONLY, like layout_check: no CUDA context, no files, no daemon. The
// Ledger core is pure address arithmetic over an abstract domain, which is
// exactly why it can be proven here before it ever shadows a real card.
// Built as part of the default target ON PURPOSE so it cannot rot silently.

#include "foxburrow/eviction_market.hpp"
#include "foxburrow/lane_heap.hpp"
#include "foxburrow/ring_model.hpp"
#include "foxburrow/ledger.hpp"
#include "foxburrow/profile_store.hpp"
#include "foxburrow/reservation.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace foxburrow::ledger;

namespace {

int g_pass = 0, g_fail = 0;

void check(bool ok, const std::string& what) {
    if (ok) { ++g_pass; return; }
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

void check_healthy(const Ledger& l, const std::string& where) {
    const auto bad = l.audit();
    for (const auto& b : bad) {
        std::fprintf(stderr, "AUDIT (%s): %s\n", where.c_str(), b.c_str());
    }
    check(bad.empty(), where + ": audit clean");
}

constexpr Bytes MiB = 1024ull * 1024;

void test_alloc_free_coalesce() {
    Ledger l(64 * MiB);
    check(l.free_total() == 64 * MiB, "fresh domain fully free");
    check(l.free_contiguous() == 64 * MiB, "fresh domain one run");

    Tag tag{};
    auto a = l.alloc(10 * MiB, tag);
    auto b = l.alloc(10 * MiB, tag);
    auto c = l.alloc(10 * MiB, tag);
    check(a && b && c, "three allocs succeed");
    check(l.free_total() == 34 * MiB, "free_total after three allocs");

    // Free the middle: total rises but the largest run is still the tail.
    check(l.free(*b), "free middle");
    check(l.free_total() == 44 * MiB, "free_total after middle free");
    check(l.free_contiguous() == 34 * MiB, "contiguous run is the tail");
    // The sum-vs-contiguous divergence the plan calls out, reproduced small:
    check(!l.can_fit(40 * MiB), "40 MiB does not fit though 44 MiB is free");

    // Free a: coalesces with b's hole into 20 MiB.
    check(l.free(*a), "free head");
    check(l.free_contiguous() == 34 * MiB, "tail still largest");
    check(l.free(*c), "free tail");
    check(l.free_total() == 64 * MiB, "all free again");
    check(l.free_contiguous() == 64 * MiB, "single run restored (coalesced)");
    check_healthy(l, "alloc_free_coalesce");

    // Double free is refused.
    check(!l.free(*a), "double free refused");
    // Foreign extent is refused.
    check(!l.free(Extent{1 * MiB, 1 * MiB}), "bogus free refused");
}

void test_alignment() {
    Ledger l(1 * MiB, 4096);
    auto a = l.alloc(100, {});   // rounds to 4096
    check(a && a->len == 4096, "sub-align request rounds up");
    auto b = l.alloc(4097, {});
    check(b && b->len == 8192, "cross-align request rounds up");
    check(b->off % 4096 == 0, "offsets aligned");
    check_healthy(l, "alignment");
}

void test_park_settle() {
    Ledger l(32 * MiB);
    auto a = l.alloc(8 * MiB, {});
    auto b = l.alloc(8 * MiB, {});
    check(a && b, "allocs for park test");

    const EventToken ev = 42;
    check(l.park_free(*a, ev), "park a on event");
    // Parked is neither free nor live.
    check(l.free_total() == 16 * MiB, "parked bytes not free");
    auto p = l.claimable(24 * MiB);
    check(p.now == 16 * MiB, "claimable now = actual free");
    check(p.after.size() == 1 && p.after[0].first == ev &&
              p.after[0].second == 8 * MiB,
          "claimable after names the event and bytes");
    check(p.total() == 24 * MiB, "proof total");

    check(l.settle(ev) == 8 * MiB, "settle releases parked bytes");
    check(l.free_total() == 24 * MiB, "settled bytes are free");
    check(l.settle(ev) == 0, "second settle is empty");
    check(l.free(*b), "free b");
    check(l.free_contiguous() == 32 * MiB, "fully coalesced after settle");
    check_healthy(l, "park_settle");
}

void test_tenants_pins_retire() {
    Ledger l(64 * MiB);
    const TenantId t = l.create_tenant("unet");
    Tag wt{t, 0, 0, Lifetime::Weights};
    auto a = l.alloc(20 * MiB, wt);
    auto b = l.alloc(4 * MiB, wt);
    check(a && b, "tenant allocs");
    check(l.tenant_bytes(t) == 24 * MiB, "tenant byte sum");

    check(l.pin(t, "stage:denoise"), "pin by stage");
    check(!l.retire_tenant(t).has_value(), "pinned tenant refuses retire");
    auto owners = l.pin_owners(t);
    check(owners.size() == 1 && owners[0].first == "stage:denoise" &&
              owners[0].second == 1,
          "pin audit names the owner");

    // The D62 class by construction: rename does not disturb pins.
    check(l.rename_tenant(t, "unet#bake=sig"), "rename tenant");
    check(l.pinned(t), "still pinned after rename");
    check(l.unpin(t, "stage:denoise"), "unpin by the same owner");
    check(!l.unpin(t, "stage:denoise"), "second unpin refused");
    check(!l.unpin(t, "someone-else"), "unpin by non-owner refused");

    auto proof = l.retire_tenant(t);
    check(proof.has_value(), "unpinned tenant retires");
    check(proof->now == 24 * MiB && proof->after.empty(),
          "retire proof: all bytes now");
    check(l.tenant_bytes(t) == 0, "tenant empty after retire");
    check(l.free_total() == 64 * MiB, "domain free after retire");
    check_healthy(l, "tenants_pins_retire");
}

void test_retire_with_event() {
    Ledger l(64 * MiB);
    const TenantId t = l.create_tenant("vae");
    auto a = l.alloc(6 * MiB, {t, 1, 7, Lifetime::Weights});
    check(a.has_value(), "alloc for event retire");
    const EventToken ev = 9;
    auto proof = l.retire_tenant(t, ev);
    check(proof && proof->now == 0 && proof->after.size() == 1 &&
              proof->after[0].second == 6 * MiB,
          "event retire proof: bytes after event");
    check(l.free_total() == 58 * MiB, "parked retire bytes not yet free");
    check(l.settle(ev) == 6 * MiB, "settle retire event");
    check(l.free_total() == 64 * MiB, "free after settle");
    check_healthy(l, "retire_with_event");
}

void test_generations() {
    Ledger l(8 * MiB);
    const TenantId t = l.create_tenant("clip");
    const Generation g0 = l.generation(t);
    check(g0 != 0, "live tenant has nonzero generation");
    l.mark_refilled(t);
    check(l.generation(t) == g0 + 1, "refill bumps generation");
    check(l.generation(999) == 0, "unknown tenant generation is 0");
}

// Deterministic randomized churn: interleave alloc/free/park/settle/retire
// and audit throughout. Fixed LCG seed — reproducible by construction.
void test_price_eviction() {
    Ledger l(64 * MiB);
    const TenantId hot  = l.create_tenant("hot_unet");
    const TenantId cold = l.create_tenant("cold_vae");
    const TenantId tiny = l.create_tenant("tiny_clip");
    (void)l.alloc(20 * MiB, {hot, 0, 0, Lifetime::Weights});
    (void)l.alloc(20 * MiB, {cold, 0, 0, Lifetime::Weights});
    (void)l.alloc(4 * MiB,  {tiny, 0, 0, Lifetime::Weights});

    // Heat steers: same bytes, colder wins.
    auto q = l.price_eviction(16 * MiB, {{hot, 10.0}, {cold, 0.1}, {tiny, 0.1}});
    check(q.tenants.size() == 1 && q.tenants[0] == cold,
          "cold single cover beats hot at equal bytes");
    // Small ask: the tiny tenant covers at least price even if warm-ish.
    auto q2 = l.price_eviction(2 * MiB, {{hot, 1.0}, {cold, 1.0}, {tiny, 1.0}});
    check(q2.tenants.size() == 1 && q2.tenants[0] == tiny,
          "smallest covering tenant wins at equal heat");
    // Pinned is never a candidate.
    check(l.pin(cold, "stage"), "pin cold");
    auto q3 = l.price_eviction(16 * MiB, {{hot, 10.0}});
    check(q3.tenants.size() == 1 && q3.tenants[0] == hot,
          "pinned tenant excluded; hot chosen despite price");
    // Impossible ask returns empty.
    auto q4 = l.price_eviction(60 * MiB, {});
    check(q4.tenants.empty(), "impossible ask returns empty set");
    check(l.unpin(cold, "stage"), "unpin");
}

// Tracer→Ledger step a: tenant rows point at the REAL owning object.
void test_tenant_owner() {
    struct O : fb::AllocOwner {
        std::string alloc_owner_name() const override { return "o"; }
    };
    Ledger l(4 * MiB);
    const TenantId t = l.create_tenant("x");
    check(l.tenant_owner(t).expired(), "no owner until set");
    {
        auto o = std::make_shared<O>();
        l.set_tenant_owner(t, o);
        check(l.tenant_owner(t).lock() == o, "owner readable while alive");
    }
    check(l.tenant_owner(t).expired(),
          "expired owner reads expired (a leak finding, not a dangle)");
    check(l.tenant_owner(999).expired(), "unknown tenant has no owner");
}

// Advertisement's measured term: largest measured bucket that fits, with a
// smaller non-fitting bucket vetoing (advertising N admits everything < N).
void test_max_feasible_pixels() {
    foxburrow::planner::ProfileStore ps;
    auto row = [&](const char* fam, const char* stage, std::size_t px,
                   std::uint64_t peak) {
        ps.ingest_line(std::string("{\"family\":\"") + fam + "\",\"stage\":\"" +
                       stage + "\",\"pixels\":" + std::to_string(px) +
                       ",\"live_peak\":" + std::to_string(peak) +
                       ",\"dur_ms\":100}");
    };
    // sdxl: 1 MP denoise 6 GiB, 4 MP denoise 20 GiB, 4 MP decode 22 GiB.
    row("sdxl", "sdxl_denoise_base", 1048576, 6ull << 30);
    row("sdxl", "sdxl_denoise_base", 4194304, 20ull << 30);
    row("sdxl", "sdxl_vae_decode_final", 4194304, 22ull << 30);
    check(ps.max_feasible_pixels("sdxl", 30ull << 30) == 4194304,
          "roomy budget reaches the largest measured bucket");
    // 10 GiB: 4 MP binds at 22 GiB (worst stage), 1 MP fits.
    check(ps.max_feasible_pixels("sdxl", 10ull << 30) == 1048576,
          "worst stage per bucket binds");
    check(ps.max_feasible_pixels("sdxl", 1ull << 30) == 0,
          "nothing measured fits a tiny budget");
    check(ps.max_feasible_pixels("anima", 30ull << 30) == 0,
          "unmeasured family answers 0 (formula governs)");
    // Monotone veto: a mid bucket that exceeds the budget caps the answer
    // even when a larger bucket measured smaller (noise / different mix).
    row("sdxl", "sdxl_denoise_base", 2097152, 28ull << 30);
    check(ps.max_feasible_pixels("sdxl", 24ull << 30) == 1048576,
          "smaller non-fitting bucket vetoes larger fitting one");
    // Geometry-free rows (bucket 0) never bind.
    row("sdxl", "sdxl_text_encode", 0, 60ull << 30);
    check(ps.max_feasible_pixels("sdxl", 30ull << 30) >= 1048576,
          "bucket-0 stages do not veto");
}

// LaneHeap (P6 §5.5): reuse-first, bump fallback, O(1) reset.
void test_lane_heap() {
    foxburrow::LaneHeap h(8 * MiB);
    auto a = h.alloc(1 * MiB);
    auto b = h.alloc(2 * MiB);
    check(a && *a == 0 && b && *b == 1 * MiB, "bump allocates in order");
    check(h.live() == 3 * MiB && h.extent() == 3 * MiB, "live and extent track");
    check(h.free(*a), "free known offset");
    check(!h.free(*a), "double free refused");
    check(!h.free(12345), "unknown offset refused");
    // Reuse: a 1 MiB request finds the freed 1 MiB block, not the bump tail.
    auto c = h.alloc(1 * MiB);
    check(c && *c == 0 && h.extent() == 3 * MiB, "interior reuse costs no extent");
    // Split: free the 2 MiB block, take 512 KiB from it — remainder reusable.
    check(h.free(*b), "free b");
    auto d = h.alloc(512 * 1024);
    check(d && *d == 1 * MiB, "split serves from the freed block's base");
    auto e = h.alloc(512 * 1024);
    check(e && *e < 3 * MiB, "split remainder is reusable (no extent growth)");
    check(h.extent() == 3 * MiB, "still no bump growth after splits");
    // Peak is high-water live.
    check(h.peak() >= 3 * MiB, "peak recorded the high water");
    // Bucket boundary: a 768 KiB free block must satisfy smaller requests.
    auto f = h.alloc(768 * 1024);
    check(f.has_value(), "768KiB allocates");
    check(h.free(*f), "free 768KiB");
    auto g = h.alloc(512 * 1024);
    check(g.has_value(), "smaller request can reuse an odd-size block");
    // Reset forgets everything in O(1); capacity survives.
    h.reset();
    check(h.live() == 0 && h.extent() == 0 && h.peak() == 0, "reset zeroes");
    auto i = h.alloc(4 * MiB);
    check(i && *i == 0, "post-reset bump starts at the base");
    // Exhaustion answers nullopt (escalation is the caller's move).
    check(!h.alloc(8 * MiB).has_value(), "oversize refused");
    // Region re-grant.
    h.reset_region(16 * MiB);
    check(h.capacity() == 16 * MiB && h.alloc(12 * MiB).has_value(),
          "re-grant grows the region");
}

// RingModel (P6 ring absorption, host-first): FIFO reuse, byte-identical
// offsets per index across cycles — the property that zeroes a streamed
// forward's alloc churn.
void test_ring_model() {
    foxburrow::RingModel r(4, 1 * MiB);
    check(r.capacity() == 4 * MiB && !r.filling(), "geometry and idle state");
    check(!r.bump(1024).has_value(), "bump without an active entry refuses");
    r.begin_block(0);
    auto a0 = r.bump(300 * 1024), b0 = r.bump(300 * 1024);
    check(a0 && *a0 == 0 && b0 && *b0 == 300 * 1024, "in-entry bump order");
    check(!r.bump(600 * 1024).has_value(), "entry overflow refuses (escalation)");
    r.begin_block(1);
    auto a1 = r.bump(300 * 1024);
    check(a1 && *a1 == 1 * MiB, "entry 1 starts at its own base");
    // FIFO reuse: block 4 → entry 0 again, SAME offsets as block 0.
    r.begin_block(4);
    auto a4 = r.bump(300 * 1024), b4 = r.bump(300 * 1024);
    check(a4 && *a4 == *a0 && b4 && *b4 == *b0,
          "same index modulo depth, same bytes, same offsets — zero churn");
    r.end_block();
    check(!r.filling() && !r.bump(64).has_value(), "end_block deactivates");
    // Depth wrap identity across many cycles.
    for (std::uint64_t blk = 0; blk < 32; ++blk) {
        r.begin_block(blk);
        auto o = r.bump(128 * 1024);
        check(o && *o == (blk % 4) * (1 * MiB), "cycle-stable entry bases");
    }
}

// LaneHeap churn: deterministic randomized alloc/free with the invariants a
// binding must be able to trust — no overlapping live offsets, live() equal
// to the sum of outstanding, extent monotone within a stage, reset truly
// forgetting. Fixed LCG seed, reproducible by construction.
void test_lane_heap_churn() {
    foxburrow::LaneHeap h(64 * MiB);
    std::uint64_t rng = 0xF0CC5EED;
    auto next = [&rng]() {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        return rng >> 33;
    };
    std::map<std::uint64_t, std::uint64_t> livemap;   // off -> len
    std::uint64_t live_sum = 0;
    for (int round = 0; round < 6; ++round) {
        for (int i = 0; i < 4000; ++i) {
            if ((next() & 3) != 0 || livemap.empty()) {
                const std::uint64_t want = 512 + next() % (512 * 1024);
                if (auto off = h.alloc(want)) {
                    const std::uint64_t len =
                        (want + foxburrow::LaneHeap::kAlign - 1) &
                        ~(foxburrow::LaneHeap::kAlign - 1);
                    // Overlap check against every outstanding neighbour.
                    auto nxt = livemap.lower_bound(*off);
                    if (nxt != livemap.end())
                        check(*off + len <= nxt->first,
                              "no overlap with the next live block");
                    if (nxt != livemap.begin()) {
                        auto prv = std::prev(nxt);
                        check(prv->first + prv->second <= *off,
                              "no overlap with the previous live block");
                    }
                    livemap[*off] = len;
                    live_sum += len;
                }
            } else {
                auto it = livemap.begin();
                std::advance(it,
                             static_cast<long>(next() % livemap.size()));
                check(h.free(it->first), "churn free succeeds");
                live_sum -= it->second;
                livemap.erase(it);
            }
        }
        check(h.live() == live_sum, "live() equals outstanding sum");
        check(h.extent() <= h.capacity(), "extent within capacity");
        h.reset();
        livemap.clear();
        live_sum = 0;
        check(h.live() == 0 && h.extent() == 0, "reset forgets between rounds");
    }
}

// Placement probes (P6): peek forms answer WITHOUT mutating, and agree with
// what alloc subsequently does where their policies coincide.
void test_peek_alloc() {
    Ledger l(64 * MiB);
    // peek best-fit == the offset alloc then takes.
    auto want = l.peek_alloc(4 * MiB);
    check(want.has_value(), "peek finds room in an empty domain");
    const TenantId t = l.create_tenant("x");
    auto got = l.alloc(4 * MiB, {t, 0, 0, Lifetime::Weights});
    check(got && got->off == *want, "peek matches alloc's best-fit choice");
    // Directional: low = lowest free offset; high = top of the highest run.
    auto lo = l.peek_alloc_directional(1 * MiB, /*low=*/true);
    auto hi = l.peek_alloc_directional(1 * MiB, /*low=*/false);
    check(lo && *lo == 4 * MiB, "low-directional starts after the live extent");
    check(hi && *hi == 63 * MiB, "high-directional sits at the top");
    // Windowed: confined to [lo,hi), straddling runs contribute overlap only.
    auto w = l.peek_alloc_window(1 * MiB, 8 * MiB, 12 * MiB, /*low=*/true);
    check(w && *w == 8 * MiB, "window low placement clamps to window base");
    auto wh = l.peek_alloc_window(1 * MiB, 8 * MiB, 12 * MiB, /*low=*/false);
    check(wh && *wh == 11 * MiB, "window high placement ends at window top");
    check(!l.peek_alloc_window(5 * MiB, 8 * MiB, 12 * MiB, true).has_value(),
          "window smaller than request answers nothing");
    // Peek mutated nothing: alloc still lands where peek said.
    auto lo2 = l.peek_alloc(1 * MiB);
    auto got2 = l.alloc(1 * MiB, {t, 0, 0, Lifetime::Weights});
    check(got2 && lo2 && got2->off == *lo2, "peek is pure — repeatable");
}

// The extracted brain both Ledger::price_eviction and the daemon's
// evict_unpinned_for consult — tested bare, since the daemon path has no
// host harness of its own.
void test_price_cover() {
    using foxburrow::market::Cand;
    using foxburrow::market::price_cover;
    // Single cover: cheapest covering candidate wins even when a cheaper
    // NON-covering one exists.
    {
        auto q = price_cover(10 * MiB, {{20 * MiB, 1.0},     // covers, price 20
                                        {4 * MiB, 0.01},     // cheap, can't cover
                                        {12 * MiB, 0.5}});   // covers, price 6
        check(q.picks == std::vector<std::size_t>{2} && q.covers == 12 * MiB,
              "cheapest covering single wins over cheaper non-cover");
    }
    // Accumulation: no single cover → ascending heat until covered.
    {
        auto q = price_cover(30 * MiB, {{20 * MiB, 5.0},
                                        {16 * MiB, 0.2},
                                        {16 * MiB, 0.1}});
        check((q.picks == std::vector<std::size_t>{2, 1}) &&
                  q.covers == 32 * MiB,
              "greedy accumulates coldest-first until covered");
    }
    // Structural: pool cannot cover → empty picks, zeroed quote.
    {
        auto q = price_cover(64 * MiB, {{8 * MiB, 1.0}, {8 * MiB, 1.0}});
        check(q.picks.empty() && q.covers == 0 && q.price == 0.0,
              "uncoverable ask yields empty zeroed quote");
    }
    // Zero ask and zero-byte candidates are inert.
    {
        auto q = price_cover(0, {{8 * MiB, 1.0}});
        check(q.picks.empty(), "zero ask quotes nothing");
        auto q2 = price_cover(4 * MiB, {{0, 0.001}, {8 * MiB, 1.0}});
        check(q2.picks == std::vector<std::size_t>{1},
              "zero-byte candidate never picked");
    }
}

void test_churn() {
    Ledger l(256 * MiB);
    std::uint64_t rng = 0x5eed5eed;
    auto next = [&rng]() {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        return rng >> 33;
    };
    std::vector<Extent> live;
    std::vector<std::pair<EventToken, Bytes>> parked;
    EventToken next_ev = 1;
    Bytes parked_bytes = 0;

    for (int i = 0; i < 20000; ++i) {
        const auto roll = next() % 100;
        if (roll < 50) {
            const Bytes want = (1 + next() % 4096) * 1024;
            auto e = l.alloc(want, {});
            if (e) live.push_back(*e);
        } else if (roll < 80 && !live.empty()) {
            const auto idx = next() % live.size();
            check(l.free(live[idx]), "churn free");
            live[idx] = live.back();
            live.pop_back();
        } else if (roll < 90 && !live.empty()) {
            const auto idx = next() % live.size();
            const EventToken ev = next_ev++;
            parked_bytes += live[idx].len;
            check(l.park_free(live[idx], ev), "churn park");
            parked.emplace_back(ev, live[idx].len);
            live[idx] = live.back();
            live.pop_back();
        } else if (!parked.empty()) {
            const auto [ev, bytes] = parked.back();
            parked.pop_back();
            check(l.settle(ev) == bytes, "churn settle");
            parked_bytes -= bytes;
        }
        if (i % 2500 == 0) check_healthy(l, "churn step " + std::to_string(i));
    }
    // Drain everything; the domain must return to one free run.
    for (const auto& e : live) check(l.free(e), "churn drain free");
    for (const auto& [ev, bytes] : parked) {
        check(l.settle(ev) == bytes, "churn drain settle");
    }
    check(l.free_total() == l.capacity(), "churn drained to full free");
    check(l.free_contiguous() == l.capacity(), "churn fully coalesced");
    check_healthy(l, "churn end");
}

void test_claim() {
    Ledger l(64 * MiB);
    // Claim mid-domain: splits into head/claim/tail.
    auto a = l.claim(10 * MiB, 4 * MiB, {});
    check(a && a->off == 10 * MiB && a->len == 4 * MiB, "mid-domain claim");
    check(l.free_total() == 60 * MiB, "free_total after claim");
    check(l.free_contiguous() == 50 * MiB, "tail is largest run");
    check_healthy(l, "claim split");

    // Overlap with the live claim is refused — the double-serve alarm.
    check(!l.claim(12 * MiB, 1 * MiB, {}).has_value(), "overlapping claim refused");
    check(!l.claim(9 * MiB, 2 * MiB, {}).has_value(), "straddling claim refused");
    // Adjacent claims are fine.
    auto b = l.claim(14 * MiB, 2 * MiB, {});
    check(b.has_value(), "adjacent claim lands");
    // Out of range refused.
    check(!l.claim(63 * MiB, 2 * MiB, {}).has_value(), "over-capacity claim refused");

    // Unaligned, byte-precise claims are accepted as-is (shadow mirrors the
    // mirrored allocator's arithmetic, it does not round it).
    auto c = l.claim(20 * MiB + 3, 12345, {});
    check(c && c->len == 12345, "byte-precise claim");
    check_healthy(l, "claim unaligned");

    // live_in reports exactly the non-free extents overlapping a range.
    auto in1 = l.live_in(9 * MiB, 8 * MiB);      // covers a (10-14) and b (14-16)
    check(in1.size() == 2 && in1[0].off == 10 * MiB && in1[1].off == 14 * MiB,
          "live_in finds both overlapping claims");
    auto in2 = l.live_in(0, 10 * MiB);           // free head only
    check(in2.empty(), "live_in on free range is empty");
    auto in3 = l.live_in(15 * MiB, 1);           // strictly inside b
    check(in3.size() == 1 && in3[0].off == 14 * MiB, "live_in mid-extent hit");

    check(l.free(*a) && l.free(*b) && l.free(*c), "free claims");
    check(l.free_contiguous() == 64 * MiB, "coalesced after claim frees");
    check_healthy(l, "claim end");
}

void test_exhaustion() {
    Ledger l(16 * MiB);
    auto a = l.alloc(16 * MiB, {});
    check(a.has_value(), "full-domain alloc");
    check(!l.alloc(1, {}).has_value(), "over-capacity alloc refused");
    auto p = l.claimable(1 * MiB);
    check(p.now == 0 && p.after.empty(),
          "claimable on exhausted domain is honest (no eviction guessing)");
    check(l.free(*a), "drain");
}

void test_reservations() {
    using namespace foxburrow::planner;
    ReservationBook book;
    book.set_budget({/*total=*/24 * MiB, /*contiguous=*/16 * MiB});

    // Structural refusal — never queues, names the numbers.
    auto inf = book.request("huge", 40 * MiB, 8 * MiB, Priority::Normal);
    check(inf.kind == Admission::Kind::Infeasible, "over-budget is infeasible");
    auto inf2 = book.request("contig", 8 * MiB, 20 * MiB, Priority::Normal);
    check(inf2.kind == Admission::Kind::Infeasible, "over-contiguous is infeasible");
    check(book.queued_depth() == 0, "infeasible never queues");

    // Grants until the budget is promised out.
    auto a = book.request("denoise-a", 10 * MiB, 8 * MiB, Priority::Normal);
    auto b = book.request("denoise-b", 10 * MiB, 8 * MiB, Priority::Normal);
    check(a.kind == Admission::Kind::Granted && b.kind == Admission::Kind::Granted,
          "two grants fit");
    check(book.granted_bytes() == 20 * MiB, "granted sum");
    auto c = book.request("denoise-c", 10 * MiB, 8 * MiB, Priority::Normal);
    check(c.kind == Admission::Kind::Queued && c.ahead == 2, "third queues behind two");

    // No overtaking within a class: a small request queues behind the big
    // queued peer even though it would fit.
    auto d = book.request("tiny", 2 * MiB, 1 * MiB, Priority::Normal);
    check(d.kind == Admission::Kind::Queued, "small same-class request does not overtake");

    // Higher priority may overtake a LOWER class queue head.
    auto v = book.request("video", 4 * MiB, 4 * MiB, Priority::Video);
    check(v.kind == Admission::Kind::Granted, "video overtakes normal-class queue");
    check(book.granted_bytes() == 24 * MiB, "budget fully promised");

    // Release a (10 MiB back): the queue pumps in order — c (10 MiB) fits and
    // is granted; d (2 MiB) would now exceed the promised budget (24+2) and
    // stays queued BEHIND the class head it must not overtake.
    auto woke = book.release(a.id);
    check(woke.size() == 1 && woke[0] == c.id, "release grants the queue head only");
    check(book.granted_bytes() == 24 * MiB, "granted = b10 + v4 + c10");
    check(book.queued_depth() == 1, "d still queued at full budget");

    // Release v (4 MiB back): d fits now.
    auto woke2 = book.release(v.id);
    check(woke2.size() == 1 && woke2[0] == d.id, "next release grants d");
    check(book.granted_bytes() == 22 * MiB, "granted = b10 + c10 + d2");

    // activate/release lifecycle + idle obligation.
    check(book.activate(b.id), "activate a grant");
    check(!book.activate(b.id), "double activate refused");
    check(book.any_grant_outstanding(), "grants outstanding -> not idle");
    for (auto id : {b.id, c.id, d.id}) (void)book.release(id);
    check(book.granted_bytes() == 0 && !book.any_grant_outstanding(),
          "empty book after releases");
}

void test_profile_store() {
    using foxburrow::planner::ProfileStore;
    ProfileStore ps;
    // Real row shapes, straight from the two journal writers.
    check(ps.ingest_line(
        R"({"ts":"2026-08-10T07:12:58.904","stage":"sdxl_denoise_base","model":"m","family":"sdxl","dev":1,"lane":0,"pixels":1048576,"edge":1024,"dur_ms":2109,"oom":false,"live_peak":9258641340,"extent":168512941576,"trapped_peak":159586569084,"residual":8926372492,"residual_blocks":2277,"allocs":5,"frees":4})"),
        "native row ingests");
    check(!ps.ingest_line(R"({"ts":"x","stage":"host","mem_total":1})"),
          "host row skipped");
    check(!ps.ingest_line("garbage not json"), "garbage skipped");
    check(!ps.ingest_line(""), "empty line skipped");
    check(ps.ingest_line(
        R"({"ts":"t","stage":"sdxl_denoise_base","model":"m","family":"sdxl","dev":0,"lane":0,"pixels":1048576,"edge":1024,"dur_ms":1900,"oom":false,"torch_alloc_peak":9999999999,"torch_reserved_peak":1,"torch_alloc_current":1})"),
        "fleet row ingests");

    // Native lookup sees ONLY the native sample.
    auto st = ps.lookup("sdxl_denoise_base", "sdxl", 1048576);
    check(st.has_value() && st->count == 1 && st->live_peak_max == 9258641340ull,
          "native lookup isolated from fleet rows");
    // A key only the fleet has falls back to fleet data.
    check(ps.ingest_line(
        R"({"ts":"t","stage":"anima_denoise","family":"anima","pixels":1048576,"dur_ms":900,"torch_alloc_peak":7000000000})"),
        "fleet-only row ingests");
    auto fb = ps.lookup("anima_denoise", "anima", 1048576);
    check(fb.has_value() && fb->live_peak_max == 7000000000ull,
          "fleet fallback answers when native is empty");
    // Bucketing groups nearby geometries, splits far ones.
    check(ProfileStore::bucket_of(1048576) == ProfileStore::bucket_of(1000000),
          "nearby pixels share a bucket");
    check(ProfileStore::bucket_of(1048576) != ProfileStore::bucket_of(4194304),
          "1MP and 4MP differ");
}

}  // namespace

int main() {
    test_alloc_free_coalesce();
    test_alignment();
    test_park_settle();
    test_tenants_pins_retire();
    test_retire_with_event();
    test_generations();
    test_claim();
    test_reservations();
    test_profile_store();
    test_price_eviction();
    test_price_cover();
    test_max_feasible_pixels();
    test_tenant_owner();
    test_peek_alloc();
    test_lane_heap();
    test_lane_heap_churn();
    test_ring_model();
    test_churn();
    test_exhaustion();
    std::printf("ledger_check: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
