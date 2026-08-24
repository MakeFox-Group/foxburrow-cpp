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

    if (g_failures != 0) {
        std::printf("\n%d FAILURE(S)\n", g_failures);
        return 1;
    }
    std::puts("\nall checks passed");
    return 0;
}
