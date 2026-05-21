// test_eviction_planner — pure-algorithm tests (no CUDA needed).

#include "foxburrow/eviction_planner.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace {

int failures = 0;

#define EXPECT(cond)                                                        \
    do {                                                                    \
        if (!(cond)) {                                                      \
            ++failures;                                                     \
            std::fprintf(stderr, "FAIL %s:%d  %s\n",                        \
                         __FILE__, __LINE__, #cond);                        \
        }                                                                   \
    } while (0)

#define EXPECT_EQ_SZ(a, b)                                                  \
    do {                                                                    \
        std::size_t _a = (a);                                               \
        std::size_t _b = (b);                                               \
        if (_a != _b) {                                                     \
            ++failures;                                                     \
            std::fprintf(stderr, "FAIL %s:%d  %s == %s  (%zu != %zu)\n",    \
                         __FILE__, __LINE__, #a, #b, _a, _b);               \
        }                                                                   \
    } while (0)

using foxburrow::eviction::Candidate;

Candidate mk(std::uint64_t id, std::size_t mib,
             double score = 1.0,
             bool pinned = false, bool hard = false, bool soft = false) {
    Candidate c;
    c.id             = id;
    c.bytes          = mib * 1024 * 1024;
    c.reload_cost_ms = foxburrow::eviction::estimate_reload_ms(c.bytes);
    c.score          = score;
    c.pinned         = pinned;
    c.hard_active    = hard;
    c.soft_active    = soft;
    return c;
}

bool contains(const std::vector<std::uint64_t>& v, std::uint64_t id) {
    return std::find(v.begin(), v.end(), id) != v.end();
}

void test_estimate_reload_ms_monotonic() {
    auto a = foxburrow::eviction::estimate_reload_ms(64 * 1024 * 1024);
    auto b = foxburrow::eviction::estimate_reload_ms(640 * 1024 * 1024);
    EXPECT(b > a);
    EXPECT(a > 0.0);
}

void test_empty_input() {
    auto r = foxburrow::eviction::plan(1024 * 1024, {});
    EXPECT_EQ_SZ(r.total_freeable_bytes(), 0);
    EXPECT(!r.sufficient(1024 * 1024));
    EXPECT(r.sufficient(0));
}

void test_zero_need_returns_empty() {
    std::vector<Candidate> c = { mk(1, 100) };
    auto r = foxburrow::eviction::plan(0, c);
    EXPECT_EQ_SZ(r.total_freeable_bytes(), 0);
    EXPECT(r.sufficient(0));
}

void test_min_subset_picks_smallest_sufficient() {
    // Need 250 MiB. Should pick the 256 MiB candidate (single), NOT
    // 100+200 = 300 MiB (over-evicts by more).
    std::vector<Candidate> c = {
        mk(1, 100),
        mk(2, 200),
        mk(3, 256),
        mk(4, 512),
    };
    auto pick = foxburrow::eviction::pick_min_byte_subset(c, 250 * 1024 * 1024);
    EXPECT_EQ_SZ(pick.size(), 1);
    EXPECT(contains(pick, 3));
}

void test_min_subset_combines_when_no_single_fits() {
    // Need 250 MiB; no single candidate ≥ 250 MiB → combines smallest.
    std::vector<Candidate> c = {
        mk(1, 100),
        mk(2, 200),
        mk(3, 240),
    };
    auto pick = foxburrow::eviction::pick_min_byte_subset(c, 250 * 1024 * 1024);
    EXPECT(pick.size() >= 1);
    // Some valid pick whose total ≥ 250 MiB
    std::size_t total = 0;
    for (auto id : pick) {
        for (const auto& cc : c) if (cc.id == id) total += cc.bytes;
    }
    EXPECT(total >= 250ull * 1024 * 1024);
}

void test_plan_excludes_pinned_and_hard() {
    // 100 + 100 + 100 = 300 MiB total. Need 250 MiB.
    // But two of three are pinned/hard. Only one evictable. Insufficient,
    // and phase-1 picks NOTHING because no subset reaches 250 alone
    // (preserved original VRAMRegistry behaviour — see follow-up note
    // in NOTES.md about possibly evicting partial phase-1 anyway).
    std::vector<Candidate> c = {
        mk(1, 100, 1.0, /*pinned=*/true),
        mk(2, 100, 1.0, false, /*hard=*/true),
        mk(3, 100),  // only this is evictable
    };
    auto r = foxburrow::eviction::plan(250 * 1024 * 1024, c);
    EXPECT(!r.sufficient(250 * 1024 * 1024));
    EXPECT_EQ_SZ(r.phase1.ids.size(), 0);
    EXPECT_EQ_SZ(r.phase2.ids.size(), 0);
}

void test_plan_phase2_kicks_in_for_soft_active() {
    // Need 200 MiB. Phase 1 (non-soft) alone has only 100 MiB → can't
    // satisfy → phase 1 returns nothing. Phase 2 (soft-active) has
    // 200 MiB → covers the entire need. Original VRAMRegistry semantics.
    std::vector<Candidate> c = {
        mk(1, 100),                                  // phase 1
        mk(2, 200, 1.0, false, false, /*soft=*/true),// phase 2
    };
    auto r = foxburrow::eviction::plan(200 * 1024 * 1024, c);
    EXPECT(r.sufficient(200 * 1024 * 1024));
    EXPECT_EQ_SZ(r.phase1.ids.size(), 0);
    EXPECT_EQ_SZ(r.phase2.ids.size(), 1);
    EXPECT(contains(r.phase2.ids, 2));
}

void test_plan_phase1_combines_when_subset_sufficient() {
    // Need 250 MiB. Phase 1 has [100, 200] = 300 → subset {100,200}
    // suffices. Phase 1 picks both; phase 2 untouched.
    std::vector<Candidate> c = {
        mk(1, 100),
        mk(2, 200),
        mk(3, 500, 1.0, false, false, /*soft=*/true),
    };
    auto r = foxburrow::eviction::plan(250 * 1024 * 1024, c);
    EXPECT(r.sufficient(250 * 1024 * 1024));
    EXPECT_EQ_SZ(r.phase1.ids.size(), 2);
    EXPECT_EQ_SZ(r.phase2.ids.size(), 0);
}

void test_plan_prefers_phase1_when_alone_sufficient() {
    // Need 200 MiB. Phase 1 has a single 256 MiB candidate. Phase 2
    // has 1024 MiB. Plan should pick phase-1 only.
    std::vector<Candidate> c = {
        mk(1, 256),
        mk(2, 1024, 1.0, false, false, /*soft=*/true),
    };
    auto r = foxburrow::eviction::plan(200 * 1024 * 1024, c);
    EXPECT(r.sufficient(200 * 1024 * 1024));
    EXPECT_EQ_SZ(r.phase1.ids.size(), 1);
    EXPECT_EQ_SZ(r.phase2.ids.size(), 0);
}

void test_pick_single_lru_picks_lowest_score() {
    std::vector<Candidate> c = {
        mk(1, 100, /*score=*/5.0),
        mk(2, 200, /*score=*/1.0),
        mk(3, 300, /*score=*/3.0),
    };
    auto v = foxburrow::eviction::pick_single_lru(c);
    EXPECT(v.has_value());
    EXPECT(*v == 2);
}

void test_pick_single_lru_skips_pinned_hard_soft() {
    std::vector<Candidate> c = {
        mk(1, 100, 0.1, true),                          // pinned
        mk(2, 100, 0.2, false, true),                   // hard
        mk(3, 100, 0.3, false, false, true),            // soft
    };
    auto v = foxburrow::eviction::pick_single_lru(c);
    EXPECT(!v.has_value());
}

void test_all_evictable_lists_non_pinned_non_hard() {
    std::vector<Candidate> c = {
        mk(1, 100, 1.0, /*pinned=*/true),
        mk(2, 100, 1.0, false, /*hard=*/true),
        mk(3, 100),
        mk(4, 100, 1.0, false, false, /*soft=*/true),  // soft IS evictable in teardown
    };
    auto v = foxburrow::eviction::all_evictable(c);
    EXPECT_EQ_SZ(v.size(), 2);
    EXPECT(contains(v, 3));
    EXPECT(contains(v, 4));
}

void test_large_candidate_set_uses_greedy() {
    // > 16 candidates → greedy path. Still correct.
    std::vector<Candidate> c;
    for (std::uint64_t i = 0; i < 20; ++i) {
        c.push_back(mk(i, 100));
    }
    auto pick = foxburrow::eviction::pick_min_byte_subset(c, 250 * 1024 * 1024);
    std::size_t total = 0;
    for (auto id : pick) total += c[id].bytes;
    EXPECT(total >= 250ull * 1024 * 1024);
    // Bytes-ascending greedy with uniform sizes → picks ≥3 entries.
    EXPECT(pick.size() >= 3);
}

}  // namespace

int main() {
    test_estimate_reload_ms_monotonic();
    test_empty_input();
    test_zero_need_returns_empty();
    test_min_subset_picks_smallest_sufficient();
    test_min_subset_combines_when_no_single_fits();
    test_plan_excludes_pinned_and_hard();
    test_plan_phase2_kicks_in_for_soft_active();
    test_plan_phase1_combines_when_subset_sufficient();
    test_plan_prefers_phase1_when_alone_sufficient();
    test_pick_single_lru_picks_lowest_score();
    test_pick_single_lru_skips_pinned_hard_soft();
    test_all_evictable_lists_non_pinned_non_hard();
    test_large_candidate_set_uses_greedy();

    if (failures == 0) {
        std::printf("test_eviction_planner: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "test_eviction_planner: %d failure(s)\n", failures);
    return 1;
}
