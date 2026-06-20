#pragma once

// tuning_manifest.hpp — the concrete operator-knob INSTANCES + the cross-knob
// ordering lints (§D / §18). tuning.hpp gives the authority-class TYPES; this is
// the single registry of every live tunable, each tagged with its class, plus the
// lint() that rejects jointly-invalid operator settings at startup (a knob may be
// individually in-range yet violate a pairwise ordering, e.g. k_soft >= k_hard).

#include "foxburrow/tuning.hpp"

#include <optional>
#include <string>

namespace foxburrow {

using tuning::ClampEndpoint;
using tuning::Operator;

struct TuningManifest {
    // ---- Operator knobs (operator may set; mis-setting only costs perf) --------
    Operator<bool>   fusion_enabled{true};       // §7.13.4 kill-switch (default ON)
    Operator<bool>   speculation_enabled{true};  // §7.13.4
    Operator<bool>   keeper_enabled{true};       // §7.9
    Operator<int>    keeper_top_n{4};            // §7.9 protected hot set
    Operator<int>    prewarm_top_n{8};           // §7.10 warm band considered for pre-warm
    Operator<int>    max_fused_width{16};        // §7.10.7 MAX_FUSED_WIDTH
    Operator<double> k_soft_ms{2000.0};          // §7.10.1 urgency slop end
    Operator<double> k_hard_ms{8000.0};          // §7.10.1 urgency forcing threshold

    // ---- Clamp-endpoint knobs (fenced to a safe range) -------------------------
    ClampEndpoint<double> eps_min{0.001, 1e-6, 0.5};        // §7.10 ε-floor share
    ClampEndpoint<double> seed_bpms{5.7e6, 1e6, 6.4e10};    // §7.6 Gen3..Gen5 ceiling seed

    // ---- Cross-knob ordering lints (§18) — joint validity ----------------------
    // Returns the first violated constraint, or nullopt if the manifest is valid.
    [[nodiscard]] std::optional<std::string> lint() const {
        if (keeper_top_n.get() < 0)
            return "keeper_top_n must be >= 0";
        if (keeper_top_n.get() > prewarm_top_n.get())
            return "keeper_top_n must be <= prewarm_top_n (keepers are a subset of the "
                   "pre-warm band)";
        if (k_soft_ms.get() >= k_hard_ms.get())
            return "k_soft_ms must be < k_hard_ms (slop ends before forcing begins)";
        if (max_fused_width.get() < 1)
            return "max_fused_width must be >= 1";
        if (!eps_min.in_range())
            return "eps_min out of [1e-6, 0.5]";
        if (!seed_bpms.in_range())
            return "seed_bpms out of PCIe Gen3..Gen5 range";
        return std::nullopt;
    }
};

// Process-global manifest. main() populates it from the INI, runs lint() (fatal on
// violation), then seeds the broker config + scoring weights from it. The broker /
// scheduler read knob values through here so there is ONE source per tunable.
inline TuningManifest& tuning_manifest() {
    static TuningManifest m;
    return m;
}

}  // namespace foxburrow
