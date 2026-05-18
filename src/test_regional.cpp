// Sanity test for the regional prompt parser + mask builder.

#include "foxburrow/regional.hpp"

#include <spdlog/spdlog.h>

#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

using namespace foxburrow;

static int failures = 0;

static void check(bool ok, const std::string& label) {
    if (!ok) { ++failures; std::printf("[FAIL] %s\n", label.c_str()); }
    else      std::printf("[ ok ] %s\n", label.c_str());
}

template <typename T>
static void check_eq(const T& got, const T& want, const std::string& label) {
    if (!(got == want)) {
        ++failures;
        std::cout << "[FAIL] " << label << "  got=" << got << "  want=" << want << "\n";
    } else {
        std::cout << "[ ok ] " << label << "\n";
    }
}

static void dump(const RegionalPromptResult& r, const std::string& label) {
    std::printf("--- %s (%zu region%s, base='%s', per-region-neg=%d) ---\n",
                label.c_str(), r.regions.size(), r.regions.size() == 1 ? "" : "s",
                r.base_prompt.c_str(), int(r.has_per_region_neg));
    for (std::size_t i = 0; i < r.regions.size(); ++i) {
        const auto& g = r.regions[i];
        std::printf("  [%zu] (%.3f,%.3f)–(%.3f,%.3f)  pos='%s'  neg='%s'\n",
                    i, g.x0, g.y0, g.x1, g.y1,
                    g.prompt.c_str(), g.negative.c_str());
    }
}

int main() {
    // 1. No keywords: single region covering the whole frame.
    {
        auto r = parse_regional_prompt("a cat on a mat", "low quality");
        dump(r, "plain");
        check_eq<std::size_t>(r.regions.size(), 1, "plain: 1 region");
        check(r.regions[0].prompt == "a cat on a mat",        "plain: prompt verbatim");
        check(r.regions[0].negative == "low quality",          "plain: neg verbatim");
        check(r.regions[0].x0 == 0.0f && r.regions[0].x1 == 1.0f, "plain: full x");
        check(r.regions[0].y0 == 0.0f && r.regions[0].y1 == 1.0f, "plain: full y");
        check(r.base_prompt.empty(), "plain: no base");
    }

    // 2. ADDCOL with 3 regions, default 1:1:1.
    {
        auto r = parse_regional_prompt("a cat ADDCOL a dog ADDCOL a fish", "bad");
        dump(r, "addcol-3");
        check_eq<std::size_t>(r.regions.size(), 3, "addcol-3: count");
        check(std::abs(r.regions[0].x1 - 1.0f/3) < 1e-4f, "addcol-3: x1[0] ~= 1/3");
        check(std::abs(r.regions[1].x0 - 1.0f/3) < 1e-4f, "addcol-3: x0[1] ~= 1/3");
        check(std::abs(r.regions[2].x0 - 2.0f/3) < 1e-4f, "addcol-3: x0[2] ~= 2/3");
        check(r.regions[0].y0 == 0.0f && r.regions[0].y1 == 1.0f, "addcol-3: full height");
    }

    // 3. ADDCOL ratios.
    {
        auto r = parse_regional_prompt("a cat ADDCOL:2 a dog ADDCOL a fish", "bad");
        dump(r, "addcol-ratio");
        // Ratios: 1, 2, 1 → spans 0/4..1/4, 1/4..3/4, 3/4..4/4
        check(std::abs(r.regions[0].x1 - 0.25f) < 1e-4f, "addcol-ratio: x1[0] = 0.25");
        check(std::abs(r.regions[1].x0 - 0.25f) < 1e-4f, "addcol-ratio: x0[1] = 0.25");
        check(std::abs(r.regions[1].x1 - 0.75f) < 1e-4f, "addcol-ratio: x1[1] = 0.75");
        check(std::abs(r.regions[2].x0 - 0.75f) < 1e-4f, "addcol-ratio: x0[2] = 0.75");
    }

    // 4. ADDROW + ADDCOL grid (2 rows × 2 cols).
    {
        auto r = parse_regional_prompt(
            "top-left ADDCOL top-right ADDROW bottom-left ADDCOL bottom-right",
            "noisy");
        dump(r, "grid-2x2");
        check_eq<std::size_t>(r.regions.size(), 4, "grid-2x2: 4 regions");
        // Row 0: y0=0, y1=0.5
        check(std::abs(r.regions[0].y1 - 0.5f) < 1e-4f, "grid-2x2: row0 y1=0.5");
        check(std::abs(r.regions[2].y0 - 0.5f) < 1e-4f, "grid-2x2: row1 y0=0.5");
        // Col split: 0..0.5, 0.5..1
        check(std::abs(r.regions[0].x1 - 0.5f) < 1e-4f, "grid-2x2: top-left x1=0.5");
        check(std::abs(r.regions[3].x0 - 0.5f) < 1e-4f, "grid-2x2: bottom-right x0=0.5");
    }

    // 5. ADDCOMM appends to every region.
    {
        auto r = parse_regional_prompt("photorealistic ADDCOMM a cat ADDCOL a dog", "");
        dump(r, "addcomm");
        check_eq<std::size_t>(r.regions.size(), 2, "addcomm: 2 regions");
        check(r.regions[0].prompt == "a cat, photorealistic", "addcomm: region 0");
        check(r.regions[1].prompt == "a dog, photorealistic", "addcomm: region 1");
    }

    // 6. ADDBASE prefix preserved separately.
    {
        auto r = parse_regional_prompt("a forest ADDBASE a cat ADDCOL a dog", "");
        dump(r, "addbase");
        check(r.base_prompt == "a forest", "addbase: base captured");
        check_eq<std::size_t>(r.regions.size(), 2, "addbase: 2 regions");
        check(r.regions[0].prompt == "a cat", "addbase: region 0 verbatim");
    }

    // 7. Per-region negatives.
    {
        auto r = parse_regional_prompt("a cat ADDCOL a dog",
                                       "small ADDCOL big");
        dump(r, "per-region-neg");
        check(r.has_per_region_neg, "per-region-neg: detected");
        check(r.regions[0].negative == "small", "per-region-neg: 0=small");
        check(r.regions[1].negative == "big",   "per-region-neg: 1=big");
    }

    // 8. Mask builder shape + sum.
    {
        std::vector<RegionInfo> regs = {
            {"l", "", 0.0f, 0.0f, 0.5f, 1.0f},
            {"r", "", 0.5f, 0.0f, 1.0f, 1.0f},
        };
        auto m = build_region_masks(regs, /*lh=*/64, /*lw=*/64,
                                    torch::kCPU, at::kFloat);
        check(m.sizes() == torch::IntArrayRef({2, 1, 64, 64}), "masks: shape [2,1,64,64]");
        auto s = m.sum(0);  // [1, 64, 64]
        const float minsum = s.min().item<float>();
        const float maxsum = s.max().item<float>();
        std::printf("       mask sum range: [%.4f, %.4f]\n", minsum, maxsum);
        check(std::abs(minsum - 1.0f) < 1e-3f, "masks: min sum ≈ 1");
        check(std::abs(maxsum - 1.0f) < 1e-3f, "masks: max sum ≈ 1");
        // Left mask: x in [0, 0.5) should be ~1, x in [0.5, 1) should be 0
        const float l_left  = m.index({0, 0, 0, 0}).item<float>();
        const float l_right = m.index({0, 0, 0, 50}).item<float>();
        std::printf("       region0 px(0,0)=%.3f px(0,50)=%.3f\n", l_left, l_right);
        check(l_left > 0.9f && l_right < 0.1f, "masks: region 0 covers left");
    }

    // 9. State mask cache + downscale.
    {
        std::vector<RegionInfo> regs = {
            {"l", "", 0.0f, 0.0f, 0.5f, 1.0f},
            {"r", "", 0.5f, 0.0f, 1.0f, 1.0f},
        };
        RegionalAttnState state;
        state.region_masks = build_region_masks(regs, 128, 128, torch::kCPU, at::kFloat);
        auto m1 = state.mask_for_seq_len(128 * 128);
        check(m1.sizes() == torch::IntArrayRef({2, 1, 128, 128}), "state: full mask sizes");
        auto m2 = state.mask_for_seq_len(64 * 64);
        check(m2.sizes() == torch::IntArrayRef({2, 1, 64, 64}), "state: 64×64 downscale");
        auto m3 = state.mask_for_seq_len(32 * 32);
        check(m3.sizes() == torch::IntArrayRef({2, 1, 32, 32}), "state: 32×32 downscale");
        // Cache hit
        auto m4 = state.mask_for_seq_len(64 * 64);
        check(m4.data_ptr() == m2.data_ptr(), "state: cache returns same buffer");
    }

    if (failures == 0) {
        std::printf("\nALL %d ASSERTIONS PASS\n", 9);
        return 0;
    }
    std::printf("\n%d FAILURE(S)\n", failures);
    return 1;
}
