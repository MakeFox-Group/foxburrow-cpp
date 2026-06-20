// test_harm_ms.cpp — design [cost-eta] §B.17 harm_ms conformance (module-level; the warm-path
// structural-skip is a caller property and lands with the batcher integration).

#include "foxburrow/harm_ms.hpp"

#include <cmath>
#include <cstdio>

static int g_fail = 0;
#define EXPECT(cond, msg) do { if (!(cond)) { std::printf("  FAIL: %s\n", (msg)); ++g_fail; } \
                               else { std::printf("  ok:   %s\n", (msg)); } } while (0)

using namespace foxburrow;

int main() {
    std::printf("=== harm_ms: §B.17 ===\n");

    // clause 2.1 — B<=1 ⇒ 0 (the (B-1) factor).
    EXPECT(harm_ms({1, 20, 50.0, 0.8}) == 0.0, "harm_ms(B=1) == 0");
    EXPECT(harm_ms({0, 20, 50.0, 0.8}) == 0.0, "harm_ms(B=0) == 0");

    // formula exact: (B-1)*steps_remaining*per_step_ms*beff = 3*10*25*0.5 = 375.
    {
        HarmInputs h{4, 10, 25.0, 0.5};
        EXPECT(std::abs(harm_ms(h) - 375.0) < 1e-9, "harm_ms formula exact (B=4 -> 375)");
    }

    // batch_efficiency_factor: COLD floor, then a clean sample lands it in (0,1].
    {
        BeffKey k{"sdxl:unet_denoise", "sdxl", 1, 0};
        EXPECT(std::abs(BatchEfficiencyStore::instance().get(k) - BatchEfficiencyStore::kColdFloor) < 1e-9,
               "beff == COLD floor before any sample");
        BatchEfficiencyStore::instance().record_clean(k, /*fused*/50.0, /*serial*/40.0, /*B*/4);
        const double g = BatchEfficiencyStore::instance().get(k);
        EXPECT(g > 0.0 && g <= 1.0, "beff in (0,1] after a clean sample");
    }

    // clamp: serial>fused (impossible-but-defensive) still clamps the factor to <=1.
    {
        BeffKey k2{"x", "y", 0, 0};
        BatchEfficiencyStore::instance().record_clean(k2, /*fused*/10.0, /*serial*/9999.0, /*B*/2);
        EXPECT(BatchEfficiencyStore::instance().get(k2) <= 1.0, "beff clamped <=1 for serial>fused");
    }

    // clause 3.2a — expected_shatter = P(premium)*harm_ms.
    {
        HarmInputs h{4, 10, 25.0, 0.5};   // harm = 375
        EXPECT(std::abs(expected_shatter_ms(h, 0.5) - 187.5) < 1e-9, "expected_shatter == P*harm (0.5*375)");
        EXPECT(expected_shatter_ms(h, 0.0) == 0.0, "expected_shatter(P=0) == 0");
    }

    if (g_fail) { std::printf("HARM_MS: %d CHECK(S) FAILED\n", g_fail); return 1; }
    std::printf("HARM_MS: ALL PASS\n");
    return 0;
}
