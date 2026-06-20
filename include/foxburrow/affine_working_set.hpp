#pragma once
// affine_working_set.hpp — design [cost-eta] Z-3 (§B.W).
//
// Two-point affine activation-VRAM model  W(B) = W_base + B*W_per_sample,
// keyed by a B-STRIPPED AffineKey (the deliberate departure from
// StagePeakMeter::Key, which bakes B — B.W.1.2). Holds one AffineCell per key:
// a B=1 anchor + one widest second-width slot + a physical R-AM seed (B.W.3) +
// cached solved coeffs + a 3-state ladder {SEEDED, ONE_POINT, SOLVED}.
//
// ADVISORY ONLY (off the four-invariant correctness path, §C.1.4): the existing
// scalar StagePeakMeter / vram_cost::resolve path stays the feasibility ratchet;
// this is a NEW parallel estimator the (future) micro-batch executor reads for
// fusion-width. Pure host-local; no torch dependency beyond dtype size. Fully
// unit-testable with synthetic (b, peak) points — no GPU needed (B.W.7).

#include <c10/core/ScalarType.h>   // c10::ScalarType + c10::elementSize (dtype size only)

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

#include "foxburrow/gpu.hpp"       // GpuArch

namespace foxburrow {

// B EXCLUDED from base_shape_hash (B.W.1.2) — the whole point of the affine fit.
struct AffineKey {
    std::string     stage_id;
    std::uint64_t   base_shape_hash = 0;
    GpuArch         arch  = GpuArch::Unknown;
    c10::ScalarType dtype = c10::ScalarType::Half;
    int             vram_tier = 0;
    bool operator==(const AffineKey& o) const {
        return base_shape_hash == o.base_shape_hash && vram_tier == o.vram_tier
            && arch == o.arch && dtype == o.dtype && stage_id == o.stage_id;
    }
};

struct AffineKeyHash {
    std::size_t operator()(const AffineKey& k) const noexcept {
        std::size_t h = std::hash<std::string>{}(k.stage_id);
        h ^= (k.base_shape_hash * 0x9E3779B97F4A7C15ULL);
        h ^= (static_cast<std::size_t>(k.arch)      << 3)
           ^ (static_cast<std::size_t>(k.dtype)     << 7)
           ^ (static_cast<std::size_t>(k.vram_tier) << 11);
        return h;
    }
};

// Exactly the B.W.2.1 field list — no per-width histogram (B.W.2.3).
struct AffineCell {
    std::size_t   ewma_peak_b1 = 0;   std::uint64_t obs_b1 = 0;   // B=1 anchor (B.W.1.4)
    int           b2_width = 0;       std::size_t   ewma_peak_b2 = 0;  std::uint64_t obs_b2 = 0;  // widest 2nd slot (B.W.1.5)
    std::size_t   seed_w_base = 0;    std::size_t   seed_w_per_sample = 0;   // physical seed, latched first touch, never widened (B.W.3)
    std::size_t   solved_w_base = 0;  std::size_t   solved_w_per_sample = 0; // cached, recomputed each point (B.W.4.1)
    enum class State : std::uint8_t { Seeded, OnePoint, Solved } state = State::Seeded;
};

// Physical seed (R-AM / B.W.3): caller supplies the EXACT static weight bytes, never a guess.
struct AffineSeedInputs {
    GpuArch         arch = GpuArch::Unknown;
    std::string     family;
    int             res_class = 0;
    std::size_t     static_weight_bytes = 0;   // exact .safetensors bytes (same source as StageCost::weight_bytes)
    std::size_t     per_pixel_seed_bpp = 0;    // e.g. kSdxlUnetSeedBpp
    std::int64_t    pixels = 0;                // H*W*(hires?1.5:1)
    c10::ScalarType dtype = c10::ScalarType::Half;
};

// EWMA alpha — MUST match StagePeakMeter's (B.W.2.2). Shared constexpr to avoid drift;
// the integration step hoists StagePeakMeter::kEwmaAlpha onto this same value.
inline constexpr double kAffineEwmaAlpha = 0.30;

namespace affine_seed {
// Per-arch worst-case workspace floor (UPPER estimate, COMPILE-CONSTANT — B.W.3.2/W.2.5).
std::size_t workspace_floor(GpuArch arch, int res_class);
// Per-family static-scratch fraction of the static weight bytes (B.W.3.2). SDXL default below.
inline constexpr double kSeedStaticScratchFracSdxl = 0.04;
double      seed_static_scratch_frac(const std::string& family);
}  // namespace affine_seed

// seed_w_base = workspace_floor(arch,res) + seed_static_scratch_frac(family)*static_weight_bytes (B.W.3.2)
std::size_t seed_w_base_for(const AffineSeedInputs&);
// seed_w_per_sample = per_pixel_seed_bpp * pixels * elementSize(dtype) (B.W.3.3)
std::size_t seed_w_per_sample_for(const AffineSeedInputs&);

// Pure functions on a cell (NO locking — caller holds the meter mutex).
void        affine_seed_cell(AffineCell&, const AffineSeedInputs&);                 // -> SEEDED (B.W.4.4)
void        affine_admit_width_point(AffineCell&, int b_obs, std::size_t peak_obs); // EWMA-fold b1 or widest-b2 (B.W.1.5/2.2) then re-solve
void        affine_resolve(AffineCell&);                                            // recompute solved_*+state via the B.W.4 ladder + clamps
std::size_t affine_W(const AffineCell&, int B);                                    // W(B)=clamp(W_base+B*W_per_sample), narrows-only floor (B.W.3.4)

}  // namespace foxburrow
