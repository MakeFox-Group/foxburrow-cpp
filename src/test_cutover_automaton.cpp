// test_cutover_automaton.cpp — design [cutover-automaton] daemon-side modules (frozen_card +
// cutover_deadlines). Pure host-local; no GPU.

#include "foxburrow/cutover_deadlines.hpp"
#include "foxburrow/frozen_card.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>

static int g_fail = 0;
#define EXPECT(cond, msg) do { if (!(cond)) { std::printf("  FAIL: %s\n", (msg)); ++g_fail; } \
                               else { std::printf("  ok:   %s\n", (msg)); } } while (0)

using namespace foxburrow;
using clk = std::chrono::steady_clock;

int main() {
    std::printf("=== cutover-automaton (daemon mirror) ===\n");

    // --- frozen_card: suppression + TP-23 per-GPU release ---
    {
        FrozenCardTable t;
        const auto dl = clk::now() + std::chrono::milliseconds(1000);
        t.enter("gpu-A", FrozenTrigger::GenesisPreWarmPending, /*claim*/42, /*ae*/1,
                FrozenWitness::PreWarmEventsComplete, dl);
        EXPECT(t.is_frozen("gpu-A"),            "frozen after enter");
        EXPECT(!t.is_frozen("gpu-B"),           "unrelated card not frozen");
        EXPECT(t.allows_claim("gpu-A", 42),     "bound claim 42 allowed on its frozen card");
        EXPECT(!t.allows_claim("gpu-A", 99),    "competing claim 99 suppressed");
        auto rel = t.on_witness(FrozenWitness::PreWarmEventsComplete, "gpu-A", 42, 1);
        EXPECT(rel.size() == 1 && rel[0] == "gpu-A", "TP-23 per-GPU release on own witness");
        EXPECT(!t.is_frozen("gpu-A"),           "released after witness");
    }

    // --- frozen_card: forward-only advance + deadline sweep ---
    {
        FrozenCardTable t;
        const auto past = clk::now() - std::chrono::milliseconds(1);
        t.enter("gpu-C", FrozenTrigger::PremiumCannotStart, 7, 2, FrozenWitness::BatchStepSetBoundary, past);
        t.advance("gpu-C", FrozenSegment::GraceSuspendedCutoverGenesis, FrozenWitness::ReClaimingWatermark, past);
        auto swept = t.sweep_deadlines(clk::now());
        EXPECT(swept.size() == 1 && swept[0] == "gpu-C", "deadline sweep releases elapsed card");
        EXPECT(!t.is_frozen("gpu-C"),           "swept card no longer frozen");
    }

    // --- cutover_deadlines: lint + k-once + the deadline math ---
    {
        CutoverMultipliers good;                            // 2.5 / 4.0 / 1.5
        assert_multiplier_ordering(good);
        EXPECT(true, "default multipliers pass the ordering lint");

        bool threw = false;
        try { CutoverMultipliers b; b.m_defer = 2.0; b.m_ceil = 3.0; assert_multiplier_ordering(b); }
        catch (...) { threw = true; }
        EXPECT(threw, "m_defer < m_ceil REJECTED (throws)");

        threw = false;
        try { CutoverMultipliers b; b.m_genesis = 1.5; b.m_genesis_grace = 1.0; assert_multiplier_ordering(b); }
        catch (...) { threw = true; }
        EXPECT(threw, "m_genesis_grace <= m_genesis REJECTED");

        const std::size_t bytes = std::size_t(9) << 30;     // 9 GiB
        const double phys = 5700.0;                          // ~5.7 GB/s as bytes/ms (Gen3)
        const double t1 = t_cold_wcc_ms(bytes, 1, phys);
        const double t4 = t_cold_wcc_ms(bytes, 4, phys);
        EXPECT(std::abs(t4 - 4.0 * t1) < 1e-3, "t_cold_wcc scales O(k) (k-once, not k^2)");

        CutoverMultipliers m;                                // m_genesis=1.5, no grace
        EXPECT(std::abs(genesis_quiesce_ms(t1, m) - t1 * 1.5) < 1e-6,        "genesis_quiesce == T*m_genesis");
        EXPECT(std::abs(cutover_cold_budget_ms(t1, m) - t1 * 1.5) < 1e-6,    "cold_budget == T*m_genesis (no grace)");
        m.m_genesis_grace = 2.0;
        EXPECT(std::abs(cutover_cold_budget_ms(t1, m) - t1 * 1.5 * 2.0) < 1e-6, "cold_budget *= grace when present");
        EXPECT(genesis_quiesce_ms(t1, m) <= cutover_cold_budget_ms(t1, m),  "quiesce <= cold_budget");
    }

    if (g_fail) { std::printf("CUTOVER-AUTOMATON: %d CHECK(S) FAILED\n", g_fail); return 1; }
    std::printf("CUTOVER-AUTOMATON: ALL PASS\n");
    return 0;
}
