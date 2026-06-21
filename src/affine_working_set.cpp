// affine_working_set.cpp — design [cost-eta] Z-3 implementation (§B.W.3/4).
// Self-contained, advisory, host-local. Unit-testable with synthetic points (no GPU).

#include "foxburrow/affine_working_set.hpp"

#include "foxburrow/cost_model.hpp"   // foxburrow::scalar_type_size (matches the live cost model)

#include <algorithm>

namespace foxburrow {

namespace affine_seed {

std::size_t workspace_floor(GpuArch arch, int res_class) {
    // UPPER-estimate cuDNN/attention workspace floor (B.W.3.2): OOM-safe at first sight, so the
    // first-occurrence cold prior never under-fuses into an OOM. A conservative compile-constant
    // base; the SOLVED two-point fit supersedes it once real (b,peak) points land (narrows-only).
    // Per-arch differentiation is deferred to calibration — the conservative base covers Ada/Blackwell.
    (void)arch;
    constexpr std::size_t kBase = std::size_t(512) << 20;          // 512 MiB
    const std::size_t r = static_cast<std::size_t>(std::max(0, res_class));
    return kBase + (kBase / 2) * r;                                // mild res scaling (more conv/attn scratch)
}

double seed_static_scratch_frac(const std::string& family) {
    // SDXL fixed at 0.04 (B.W.3.2); other families default to the same conservative fraction
    // until per-family calibration lands (UPPER estimate — too-low reintroduces first-occurrence OOM).
    (void)family;
    return kSeedStaticScratchFracSdxl;
}

}  // namespace affine_seed

std::size_t seed_w_base_for(const AffineSeedInputs& in) {
    // B.W.3.2: workspace floor + a family fraction of the EXACT static weight bytes (never guessed).
    const double frac = affine_seed::seed_static_scratch_frac(in.family);
    return affine_seed::workspace_floor(in.arch, in.res_class)
         + static_cast<std::size_t>(frac * static_cast<double>(in.static_weight_bytes));
}

std::size_t seed_w_per_sample_for(const AffineSeedInputs& in) {
    // B.W.3.3, reconciled with the LIVE cost model (cost_model.cpp:236-237): the SeedBpp constants are
    // bytes/pixel calibrated at fp16 (2 bytes); fp32 doubles. So scale by the dtype RATIO to the fp16
    // base = scalar_type_size(dtype)/2 (NOT * scalar_type_size, which would double-count vs the constants).
    const double dtype_ratio = static_cast<double>(scalar_type_size(in.dtype)) / 2.0;
    const double bytes = static_cast<double>(in.per_pixel_seed_bpp)
                       * static_cast<double>(in.pixels) * dtype_ratio;
    return static_cast<std::size_t>(std::max(0.0, bytes));
}

void affine_seed_cell(AffineCell& c, const AffineSeedInputs& in) {
    c.seed_w_base         = seed_w_base_for(in);
    c.seed_w_per_sample   = seed_w_per_sample_for(in);
    c.solved_w_base       = c.seed_w_base;          // SEEDED tracks the seed until a point arrives (B.W.4.4)
    c.solved_w_per_sample = c.seed_w_per_sample;
    c.state               = AffineCell::State::Seeded;
}

void affine_admit_width_point(AffineCell& c, int b_obs, std::size_t peak_obs) {
    // Clean-gate (B.W.1.3) is the CALLER's responsibility: only a resident-clean, realized_W>=1 flush
    // reaches here. We just fold the (b, peak) point and re-solve.
    if (b_obs <= 0) return;
    if (b_obs == 1) {
        if (c.obs_b1 == 0) c.ewma_peak_b1 = peak_obs;             // first B=1 sample
        else c.ewma_peak_b1 = static_cast<std::size_t>(
                 kAffineEwmaAlpha * static_cast<double>(peak_obs)
               + (1.0 - kAffineEwmaAlpha) * static_cast<double>(c.ewma_peak_b1));
        ++c.obs_b1;                                              // B=1 anchor (B.W.1.4)
    } else if (b_obs > c.b2_width) {
        c.b2_width    = b_obs;                                   // a NEW widest second width (B.W.1.5/4.5)
        c.ewma_peak_b2 = peak_obs;
        c.obs_b2      = 1;
    } else if (b_obs == c.b2_width) {
        c.ewma_peak_b2 = static_cast<std::size_t>(               // EWMA into the existing widest slot
                 kAffineEwmaAlpha * static_cast<double>(peak_obs)
               + (1.0 - kAffineEwmaAlpha) * static_cast<double>(c.ewma_peak_b2));
        ++c.obs_b2;
    }
    // b_obs < b2_width (and >1) -> neither replaces the slot nor stored as a third point (B.W.4.5).
    affine_resolve(c);
}

void affine_resolve(AffineCell& c) {
    if (c.ewma_peak_b1 > 0 && c.b2_width > 1 && c.obs_b2 > 0) {
        // Two-point line through (1, P1) and (b2_width, P2) — B.W.4 SOLVED.
        const double P1 = static_cast<double>(c.ewma_peak_b1);
        const double P2 = static_cast<double>(c.ewma_peak_b2);
        const double L  = (P2 - P1) / static_cast<double>(c.b2_width - 1);   // slope = W_per_sample
        const double cc = P1 - L;                                           // intercept = W_base
        if (L < 0.0) {
            // B.W.4.2: negative slope is unphysical -> defer to the seed slope, treat as ONE_POINT.
            c.solved_w_per_sample = c.seed_w_per_sample;
            const std::size_t derived = (c.ewma_peak_b1 > c.solved_w_per_sample)
                                      ? c.ewma_peak_b1 - c.solved_w_per_sample : 0;
            c.solved_w_base = std::max(derived, c.seed_w_base);
            c.state = AffineCell::State::OnePoint;
        } else {
            // B.W.4.2: clamp negative intercept to 0 but RETAIN slope; narrows-only floor (B.W.3.4).
            c.solved_w_per_sample = std::max(static_cast<std::size_t>(std::max(0.0, L)),
                                             c.seed_w_per_sample);
            c.solved_w_base = std::max(static_cast<std::size_t>(std::max(0.0, cc)), c.seed_w_base);
            c.state = AffineCell::State::Solved;
        }
    } else if (c.ewma_peak_b1 > 0) {
        // ONE_POINT (B.W.4.3): only the B=1 anchor. slope = seed slope; intercept = max(P1 - L, seed_base).
        c.solved_w_per_sample = c.seed_w_per_sample;
        const std::size_t derived = (c.ewma_peak_b1 > c.solved_w_per_sample)
                                  ? c.ewma_peak_b1 - c.solved_w_per_sample : 0;
        c.solved_w_base = std::max(derived, c.seed_w_base);
        c.state = AffineCell::State::OnePoint;
    } else {
        // SEEDED: no measured points yet.
        c.solved_w_base       = c.seed_w_base;
        c.solved_w_per_sample = c.seed_w_per_sample;
        c.state               = AffineCell::State::Seeded;
    }
}

std::size_t affine_W(const AffineCell& c, int B) {
    // audit: clamp B from above too — B * W_per_sample (hundreds of MB/sample) would
    // overflow size_t and wrap to a tiny under-reservation at an absurd width. A real
    // fusion width never approaches this cap.
    constexpr int kMaxAffineB = 4096;
    if (B < 1) B = 1;
    if (B > kMaxAffineB) B = kMaxAffineB;
    // W(B) = W_base + B*W_per_sample (B.W.3.4) with the narrows-only floor: never below the physical
    // seed line at this B, so the advisory estimate can shrink the fit but never under-reserve.
    const std::size_t w      = c.solved_w_base + static_cast<std::size_t>(B) * c.solved_w_per_sample;
    const std::size_t seed_w = c.seed_w_base   + static_cast<std::size_t>(B) * c.seed_w_per_sample;
    return std::max(w, seed_w);
}

}  // namespace foxburrow
