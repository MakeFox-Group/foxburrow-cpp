#pragma once

// GpuClass — a card's CAPABILITIES as data.
//
// The tree currently decides "can this card do fp8 / nvfp4" by branching on
// architecture at each site that cares, and each site spells it differently:
// `major >= 10`, `cc >= 89`, `arch == GpuArch::Blackwell`. Every new
// architecture means finding all of them. GpuClass makes the question data:
// GpuClass::of() is the ONLY place that reads cudaDeviceProp, and a new card
// slots in by teaching it one line.
//
// THIS IS NOT COSMETIC. Quantization is a PER-CARD FORK OF ONE MASTER, and the
// forks are large enough to flip feasibility:
//
//   anima_dit    2441 MiB fp8 (sm_89+)   vs  4009 MiB bf16 on a 3090 Ti  = 1.64x
//   ltx_gemma    8900 MiB packed NVFP4   vs 24576 MiB dequantised on Ada = 2.76x
//
// A residency estimate that does not take the GpuClass is wrong by those
// factors -- which is exactly what kAnimaStackReserveBytes is today: one 5000
// MiB constant that over-reserves ~1.7x on every fp8-capable card in the fleet.
// So keep_estimate, weight_bytes and every dtype choice take a GpuClass, never
// an architecture enum and never a bare device index.

#include "foxburrow/pcie_topology.hpp"

#include <c10/core/ScalarType.h>

#include <cstddef>
#include <cstdio>
#include <string>

namespace foxburrow {

class Gpu;

struct GpuClass {
    int         cc_major = 0;
    int         cc_minor = 0;

    // Tensor-core support, NOT merely "the type exists". Ampere can hold an fp8
    // tensor but has no fp8 MMA, so a weight-only fp8 kernel there is a
    // pessimisation, not an optimisation.
    bool        fp8_tensorcores = false;    // sm_89+  (Ada, Hopper, Blackwell)
    bool        fp4_tensorcores = false;    // sm_100 / sm_120 (Blackwell)

    std::size_t vram_bytes = 0;

    // Measured one-direction ceiling for the CPU<->GPU path, GB/s, taken from
    // the BOTTLENECK hop (usually a shared switch uplink, not the GPU's own
    // leaf link). Stored as the product rather than as (gen, width): the
    // topology reports the two collapsed, and a card on a private x8 decodes
    // to the wrong pair if you try to factor them back apart.
    double      link_gbps = 0.0;
    // GPUs sharing this card's bottleneck uplink (>=1). A transfer across a
    // shared uplink can expect ~1/N of it under contention, which is why
    // h2d_gbps() is not a constant.
    int         contention_group = 1;

    [[nodiscard]] int cc() const noexcept { return cc_major * 10 + cc_minor; }

    // The ONE place cudaDeviceProp is read.
    [[nodiscard]] static GpuClass of(const Gpu&);

    // Can this card compute in `t` at full rate? Storage-only support does not
    // count -- see the fp8 note above.
    [[nodiscard]] bool supports(c10::ScalarType t) const noexcept {
        switch (t) {
            case c10::kFloat8_e4m3fn:
            case c10::kFloat8_e5m2:
                return fp8_tensorcores;
            case c10::kBFloat16:
                return cc_major >= 8;      // Ampere+
            case c10::kHalf:
            case c10::kFloat:
                return true;
            default:
                return true;
        }
    }

    // What a model of this type should be MATERIALISED as on this card.
    // Replaces the per-pipeline fp8/nvfp4 if-ladders: the family says what it
    // would like via FamilyTraits, the card says what it can execute, and this
    // is where the two meet.
    [[nodiscard]] c10::ScalarType preferred_weight_dtype(
        c10::ScalarType requested) const noexcept {
        if (supports(requested)) return requested;
        // Falling back from fp8/fp4 means DEQUANTISING, which costs VRAM rather
        // than saving it -- the 24576-vs-8900 MiB LTX Gemma case. Callers must
        // re-price with weight_bytes(GpuClass, dtype) after this returns, never
        // assume the quantised figure still holds.
        if (requested == c10::kFloat8_e4m3fn || requested == c10::kFloat8_e5m2)
            return cc_major >= 8 ? c10::kBFloat16 : c10::kHalf;
        return requested;
    }

    // Realistic one-direction host->device bandwidth for THIS card, derived
    // from the measured topology rather than a compiled-in constant, and
    // divided by the number of GPUs contending for the same uplink. Used for
    // reload-cost estimates, where assuming a private x16 link on a fleet of
    // shared Gen3 uplinks under-estimates by up to the group size.
    [[nodiscard]] double h2d_gbps() const noexcept {
        return link_gbps / static_cast<double>(contention_group > 0 ? contention_group : 1);
    }

    [[nodiscard]] std::string describe() const {
        char buf[96];
        std::snprintf(buf, sizeof buf, "sm_%d%s%s %.1f GB/s%s", cc(),
                      fp4_tensorcores ? " fp4" : "",
                      fp8_tensorcores ? " fp8" : "",
                      h2d_gbps(),
                      contention_group > 1 ? " (shared)" : "");
        return buf;
    }
};

}  // namespace foxburrow
