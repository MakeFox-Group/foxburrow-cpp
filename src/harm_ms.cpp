// harm_ms.cpp — design [cost-eta] Z-4 / §B.17 implementation.
// Pure host-local advisory. No bot-side computation, no cross-host round-trip (clause 2.6).

#include "foxburrow/harm_ms.hpp"

#include <algorithm>

namespace foxburrow {

double harm_ms(const HarmInputs& in) {
    // clause 2.1: harm = max(0, (B-1)*steps_remaining*per_step_ms*beff). B<=1 ⇒ 0 via the (B-1) factor.
    if (in.B <= 1) return 0.0;
    const double h = static_cast<double>(in.B - 1) * static_cast<double>(in.steps_remaining)
                   * in.per_step_ms * in.batch_efficiency_factor;
    return std::max(0.0, h);
}

BatchEfficiencyStore& BatchEfficiencyStore::instance() {
    static BatchEfficiencyStore s;
    return s;
}

double BatchEfficiencyStore::get(const BeffKey& k) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = beff_.find(k);
    return it != beff_.end() ? it->second : kColdFloor;   // COLD floor when no clean samples yet
}

void BatchEfficiencyStore::record_clean(const BeffKey& k, double fused_step_ms,
                                        double per_sample_serial_step_ms, int B) {
    if (B <= 1 || fused_step_ms <= 0.0) return;
    // clause 2.5: measured fusion efficiency = per-sample-serial / fused, clamped to (0,1].
    double r = per_sample_serial_step_ms / fused_step_ms;
    r = std::clamp(r, 1e-3, 1.0);
    constexpr double kBeffEwmaAlpha = 0.30;   // matches StagePeakMeter::kEwmaAlpha (no drift)
    std::lock_guard<std::mutex> lk(mu_);
    double& cur = beff_[k];
    cur = (cur == 0.0) ? r : (kBeffEwmaAlpha * r + (1.0 - kBeffEwmaAlpha) * cur);
}

double expected_shatter_ms(const HarmInputs& in, double p_premium_arrival) {
    // clause 3.2a: expected shatter = P(premium arrival) * harm_ms(B).
    return std::clamp(p_premium_arrival, 0.0, 1.0) * harm_ms(in);
}

}  // namespace foxburrow
