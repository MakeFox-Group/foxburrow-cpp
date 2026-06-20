// test_affine_working_set.cpp — design [cost-eta] §B.W.7 acceptance criteria AC-BW-1..6 (+ clamps),
// made executable. Drives affine_admit_width_point / affine_resolve / affine_W directly with synthetic
// (b, peak) points — no GPU, pure host-local.

#include "foxburrow/affine_working_set.hpp"

#include <cstdio>

static int g_fail = 0;
#undef CHECK   // torch's c10 headers define their own CHECK; shadow it with ours
#define CHECK(cond, msg) do { if (!(cond)) { std::printf("  FAIL: %s\n", (msg)); ++g_fail; } \
                              else { std::printf("  ok:   %s\n", (msg)); } } while (0)

using namespace foxburrow;

int main() {
    std::printf("=== affine_working_set: §B.W.7 AC-BW ===\n");

    // AC-BW-2 — two-point solve exact. Unseeded cell, feed (1,1000),(5,5000):
    //   L=(5000-1000)/(5-1)=1000, c=1000-1000=0 -> W(1)=1000, W(5)=5000.
    {
        AffineCell c;
        affine_admit_width_point(c, 1, 1000);
        affine_admit_width_point(c, 5, 5000);
        CHECK(c.state == AffineCell::State::Solved,   "AC-BW-2 SOLVED after two widths");
        CHECK(c.solved_w_per_sample == 1000,          "AC-BW-2 W_per_sample == (P2-P1)/(B2-1)");
        CHECK(affine_W(c, 1) == 1000,                 "AC-BW-2 W(1) == P1");
        CHECK(affine_W(c, 5) == 5000,                 "AC-BW-2 W(5) == P2");
    }

    // AC-BW-6 — widest second width wins. Feed B=1,2,6,3 -> b2_width==6 (3<6 ignored).
    {
        AffineCell c;
        affine_admit_width_point(c, 1, 1000);
        affine_admit_width_point(c, 2, 2000);
        affine_admit_width_point(c, 6, 6000);
        affine_admit_width_point(c, 3, 3500);
        CHECK(c.b2_width == 6,                        "AC-BW-6 widest second width wins (b2_width==6)");
    }

    // AC-BW-1 — first-occurrence nonzero-base fusion. SEEDED -> seed_w_base>0, W grows with B.
    {
        AffineCell c;
        AffineSeedInputs in;
        in.arch = GpuArch::Unknown; in.family = "sdxl";
        in.static_weight_bytes = std::size_t(2) << 30;   // 2 GiB UNet
        in.per_pixel_seed_bpp  = 1280; in.pixels = 1024 * 1024;
        in.dtype = c10::ScalarType::Half;
        affine_seed_cell(c, in);
        CHECK(c.state == AffineCell::State::Seeded,   "AC-BW-1 SEEDED on first touch");
        CHECK(c.seed_w_base > 0,                      "AC-BW-1 nonzero seed_w_base (no under-fuse)");
        CHECK(c.seed_w_per_sample > 0,                "AC-BW-1 nonzero seed slope");
        CHECK(affine_W(c, 2) > affine_W(c, 1),        "AC-BW-1 W(B) grows with B");
    }

    // AC-BW-3 — one-point intercept truth. Seed, then a single B=1 below the floor -> ONE_POINT,
    // W(1) clamped up to the seed floor (narrows-only).
    {
        AffineCell c;
        AffineSeedInputs in; in.family = "sdxl"; in.per_pixel_seed_bpp = 0; in.pixels = 0;
        affine_seed_cell(c, in);                         // seed_w_base = workspace_floor, slope 0
        affine_admit_width_point(c, 1, 100);             // P1=100 << seed_base
        CHECK(c.state == AffineCell::State::OnePoint, "AC-BW-3 ONE_POINT after single B=1");
        CHECK(affine_W(c, 1) >= c.seed_w_base,        "AC-BW-3 W(1) >= seed floor");
    }

    // AC-BW-4 — narrows-only / no widen below the seed line. A SOLVED fit under the seed is floored.
    {
        AffineCell c;
        AffineSeedInputs in; in.family = "sdxl"; in.per_pixel_seed_bpp = 10; in.pixels = 1000;
        affine_seed_cell(c, in);                         // seed slope = 10*1000*1 = 10000
        const std::size_t seed_w2 = affine_W(c, 2);
        affine_admit_width_point(c, 1, 1);               // tiny measured peaks (below seed)
        affine_admit_width_point(c, 4, 2);
        CHECK(affine_W(c, 2) >= seed_w2,              "AC-BW-4 narrows-only: never below the seed line");
    }

    // Clamp (B.W.4.2) — negative slope (P2<P1) defers to seed slope, ONE_POINT, no crash/underflow.
    {
        AffineCell c;
        affine_admit_width_point(c, 1, 5000);
        affine_admit_width_point(c, 4, 2000);            // P2 < P1
        CHECK(c.state == AffineCell::State::OnePoint, "neg-slope clamp -> ONE_POINT");
        CHECK(affine_W(c, 2) >= affine_W(c, 1),       "neg-slope: W still monotone in B");
    }

    if (g_fail) { std::printf("AFFINE: %d CHECK(S) FAILED\n", g_fail); return 1; }
    std::printf("AFFINE: ALL PASS\n");
    return 0;
}
