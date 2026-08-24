// hole_evict_check — acceptance for Arena::plan_hole_evictions. HOST-ONLY:
// the arena is pure address arithmetic, so the whole scenario runs over a
// fabricated span — no CUDA context, no files, default target so it cannot
// rot silently.
//
// The property under test is the one the 2026-08-23 maltose OOMs proved the
// size-ordered ladder lacks: when the middle band's largest free run is a few
// MiB short of an ask, the plan must name the SMALL tenant sitting beside the
// hole — not the big tenant that covers the deficit by size from somewhere
// its bytes can never merge.

#include "foxburrow/cuda_arena.hpp"

#include <cstdio>
#include <iostream>
#include <set>
#include <string>
#include <vector>

using namespace fb;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    std::cout << (ok ? "  PASS  " : "  FAIL  ") << what << '\n';
    if (!ok) ++g_failures;
}

constexpr std::size_t MiB = 1ull << 20;

// One tenanted slot, created through the real fill lifecycle so the arena's
// own bookkeeping (slot table, band excision) is what the plan sees.
void fill(Arena& a, LayoutKey key, std::size_t bytes, const std::string& t) {
    auto p = a.plan_fill(key, bytes, t);
    if (!p) {
        check(false, "plan_fill(" + t + ") returned a plan");
        return;
    }
    a.commit_fill(*p, t);
    a.end_fill();
    // First consumer pin/unpin: a committed fill is fresh_unpinned until its
    // consumer pins, and BOTH eviction planners exclude fresh slots (the
    // load->pin aliasing race). These tenants model IDLE residents, so walk
    // them past that window the way a real stage does.
    a.pin_tenant(t);
    a.unpin_tenant(t);
}

std::set<std::string> as_set(const std::vector<std::string>& v) {
    return {v.begin(), v.end()};
}

void dump(const Arena& a) {
    const auto v = a.layout_view();
    for (const auto& b : v.bands) {
        std::printf("  band %-9s base=%#lx cap=%zuMiB largest_free=%zuMiB\n",
                    b.name.c_str(), b.base, b.capacity >> 20,
                    b.largest_free >> 20);
        for (const auto& line : b.blocks) std::printf("  %s\n", line.c_str());
    }
    for (const auto& s : v.slots)
        std::printf("  slot key=%llu base=%#lx cap=%zuMiB tenant='%s' pins=%u\n",
                    static_cast<unsigned long long>(s.key), s.base,
                    s.capacity >> 20, s.tenant.c_str(), s.pins);
}

}  // namespace

int main() {
    // A fabricated 6 GiB card span. Bands sized so the middle is the whole
    // story: tiny scratch, no explicit weights band (default fraction).
    Arena a;
    a.bind_device(0);
    Arena::CarveRequest req;
    req.lanes        = 1;
    req.lane_band    = 64 * MiB;
    req.job_band     = 32 * MiB;
    req.pool_reserve = 0;
    req.workspace    = 64 * MiB;
    // Pin the weights band to its floor: slots carve from the weights band
    // while anything fits there, and this test's whole point is slots that
    // sit IN THE MIDDLE between free runs. (First run of this check proved
    // the default: the 100 MiB wedge landed in the weights band and the two
    // 1000s merged into one free run — a correct empty plan, wrong scenario.)
    req.weights_band = 64 * MiB;
    const std::size_t span_bytes = 6144 * MiB;
    const std::uintptr_t base = 0x700000000000ull;
    const auto rep = a.carve(req, Span{base, span_bytes});
    check(rep.ok, "carve over the fabricated span (" + rep.error + ")");
    if (!rep.ok) return 1;

    // Three slots filled back to back, then the outer two evicted: the middle
    // holds FREE(1000) | T_wedge(100) | FREE(1000) with the virgin frontier
    // beyond. plan_fill carves at the bump, so creation order is address
    // order.
    fill(a, 1, 1000 * MiB, "T_left");
    fill(a, 2, 100 * MiB, "T_wedge");
    fill(a, 3, 1000 * MiB, "T_right");
    // A big tenant far from the hole — the decoy the size-ordered ladder
    // would pick. Behind it, a live transient pins the frontier so the free
    // runs around the wedge cannot simply borrow virgin space past the decoy.
    fill(a, 4, 1500 * MiB, "T_decoy");
    // Eat the virgin frontier down to scraps with a LIVE transient. Without
    // this the virgin run alone serves every ask below and the plan correctly
    // stays empty — free space is only interesting here once it is
    // fragmented.
    const auto wall = a.allocate(2200 * MiB, Lifetime::Transient, 0);
    check(wall.has_value(), "live transient wall allocated");

    check(a.evict_tenant("T_left"), "evict T_left");
    check(a.evict_tenant("T_right"), "evict T_right");
    (void)a.reap_free_slots();

    std::puts("layout after setup:");
    dump(a);

    // 1. THE CONTIGUITY CASE. Ask for more than either free run alone:
    //    only evicting the 100 MiB wedge merges 1000+100+1000. The plan must
    //    name exactly the wedge — not the 1500 MiB decoy that plan_reclaim's
    //    single-slot rule would choose.
    {
        const auto plan = a.plan_hole_evictions(1600 * MiB);
        check(as_set(plan) == std::set<std::string>{"T_wedge"},
              "1600 MiB ask names exactly T_wedge (got " +
                  std::to_string(plan.size()) + " name(s))");
    }

    // 2. FITS WITHOUT EVICTION. An ask either free run already serves must
    //    plan nothing: it is not a contiguity miss.
    {
        const auto plan = a.plan_hole_evictions(900 * MiB);
        check(plan.empty(), "900 MiB ask (fits a free run) plans no eviction");
    }

    // 3. PINS ARE WALLS. Pin the wedge: the cheap window is gone, and the
    //    plan must fall to the next-cheapest — the decoy beside the second
    //    free run — rather than name the pinned slot or give up.
    {
        a.pin_tenant("T_wedge");
        const auto plan = a.plan_hole_evictions(1600 * MiB);
        check(as_set(plan) == std::set<std::string>{"T_decoy"},
              "pinned wedge falls back to the decoy window");
        a.unpin_tenant("T_wedge");
    }

    // 4. IMPOSSIBLE ASK. Larger than the middle band: empty, never a bogus
    //    victim list.
    {
        const auto plan = a.plan_hole_evictions(span_bytes);
        check(plan.empty(), "over-band ask plans no eviction");
    }

    // 5. CHEAPEST WINDOW. Two candidate windows: wedge (100 MiB) vs decoy
    //    (1500 MiB, beside the virgin remainder). For an ask both could
    //    satisfy, the plan must pay 100, not 1500.
    {
        const auto plan = a.plan_hole_evictions(1200 * MiB);
        const auto got = as_set(plan);
        check(got.count("T_decoy") == 0,
              "1200 MiB ask never evicts the 1500 MiB decoy");
    }

    // 6. FRESH SLOTS ARE WALLS. A committed fill whose consumer has not yet
    //    pinned is mid-race, not idle: neither planner may name it, even as
    //    the only candidate. Constructed WITHOUT the pin/unpin walk fill()
    //    does — that walk exists precisely because this exclusion works.
    {
        auto p = a.plan_fill(9, 100 * MiB, "T_fresh");
        check(p.has_value(), "plan_fill(T_fresh)");
        if (p) { a.commit_fill(*p, "T_fresh"); a.end_fill(); }
        bool named = false;
        for (const auto& v : a.plan_hole_evictions(2000 * MiB))
            if (v == "T_fresh") named = true;
        for (const auto& v : a.plan_reclaim(6144 * MiB))
            if (v == "T_fresh") named = true;
        check(!named, "fresh (never-pinned) slot named by neither planner");
        // Walk it past the window and confirm it becomes reclaimable at all,
        // so this case cannot silently pass by the tenant being invisible.
        a.pin_tenant("T_fresh");
        a.unpin_tenant("T_fresh");
        bool now_named = false;
        for (const auto& v : a.plan_reclaim(6144 * MiB))
            if (v == "T_fresh") now_named = true;
        check(now_named, "same slot IS reclaimable once pinned/unpinned");
    }

    // 7. THE CLASS-AWARE SPLIT. A second arena carved WITH the big/medium
    //    soft partition (middle_class_regions -> low_reserve set), so the
    //    part != 0 pass actually runs: [base, base+part) prefers the >=1 GiB
    //    class, [base+part, end) the rest.
    {
        Arena b;
        b.bind_device(0);
        Arena::CarveRequest r2 = req;
        r2.middle_class_regions = true;
        const auto rep2 = b.carve(r2, Span{base + (8ull << 40), span_bytes});
        check(rep2.ok, "carve with middle_class_regions (" + rep2.error + ")");
        if (rep2.ok) {
            const auto lv = b.layout_view();
            std::size_t low_rsv = 0;
            for (const auto& bd : lv.bands)
                if (bd.name == "middle") low_rsv = bd.low_reserve;
            check(low_rsv != 0, "middle band carries a low_reserve split");

            // The same wedge shape as case 1. Observed placement: the slots
            // carve at the middle's LOW frontier, B_right's reaped span
            // merges into the virgin run, and that virgin run STRADDLES the
            // class split — so the layout is FREE 1000 | wedge 100 | VIRGIN
            // 4.7g with the split falling inside the virgin run.
            fill(b, 11, 1000 * MiB, "B_left");
            fill(b, 12, 100 * MiB, "B_wedge");
            fill(b, 13, 1000 * MiB, "B_right");
            check(b.evict_tenant("B_left"), "evict B_left");
            check(b.evict_tenant("B_right"), "evict B_right");
            (void)b.reap_free_slots();
            std::puts("class-split layout:");
            dump(b);

            // What this layout genuinely proves about the split pass:
            //
            // A big-class ask (>= kBigTransientClass) LARGER than the virgin
            // run alone scans the LOW side first, where the straddling
            // virgin atom is OUT of clip range — so the in-class pass sees
            // only FREE 1000 + wedge 100 = 1100, finds no window, and must
            // FALL BACK to the whole-span scan, which names the wedge
            // (merging FREE 1000 + wedge + virgin = the whole band). A wrong
            // clip bound (off-by-one at the split, or an inverted class
            // side) breaks this into either an empty plan or a scan crash —
            // both caught here.
            const auto big = b.plan_hole_evictions(5000 * MiB);
            check(as_set(big) == std::set<std::string>{"B_wedge"},
                  "big-class ask falls through the clipped in-class pass "
                  "and names the wedge (got " +
                      std::to_string(big.size()) + " name(s))");

            // A medium ask that an existing free run serves must stay a
            // no-plan regardless of which pass looks: zero-cost windows are
            // never evicted for, split or no split.
            const auto med = b.plan_hole_evictions(900 * MiB);
            check(med.empty(),
                  "medium ask fitting a free run plans nothing under the "
                  "split");
            // NOT covered here: an in-class pass-1 WIN (both sides holding
            // fully-in-class fragmented windows) — constructing that needs
            // surgical placement on both sides of the split; the fallback
            // and clip arithmetic above are what a refactor would break
            // first.
        }
    }

    if (g_failures != 0) {
        std::printf("\n%d FAILURE(S)\n", g_failures);
        return 1;
    }
    std::puts("\nall checks passed");
    return 0;
}
