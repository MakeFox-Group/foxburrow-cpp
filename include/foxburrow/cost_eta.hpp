// cost_eta.hpp — Z-3 (two-point affine working-set) + Z-4 (harm_ms warm-path
// short-circuit). The existing StagePeakMeter is SCALAR — it tracks one peak; Z-3
// upgrades that to a two-point AFFINE model so peak-resident-bytes scales with
// resolution (peak = L·pixels + c) instead of being a single number that
// mispredicts at off-anchor resolutions. Z-4 gives a cheap "is evicting this
// resident harmful?" short-circuit so the warm path doesn't run the full
// eviction-cost analysis when the harm is trivially low.
#pragma once

#include <algorithm>
#include <cmath>

namespace foxburrow {

// Z-3: peak working-set bytes as an affine function of output pixels.
//   peak_bytes(pixels) = L · pixels + c
// L (slope) = marginal bytes per pixel (activations); c (intercept) = the
// resolution-independent fixed footprint. Fit from two anchor measurements at
// distinct resolutions; a single anchor degrades to a proportional model (c=0).
struct AffineWorkingSet {
    double L = 0.0;   // bytes per pixel
    double c = 0.0;   // fixed-overhead bytes
    bool fitted = false;

    void fit_two_point(double px_lo, double bytes_lo, double px_hi, double bytes_hi) {
        if (std::abs(px_hi - px_lo) < 1.0) {           // anchors too close — proportional fallback
            L = px_hi > 0 ? bytes_hi / px_hi : 0.0;
            c = 0.0;
        } else {
            L = (bytes_hi - bytes_lo) / (px_hi - px_lo);
            c = bytes_lo - L * px_lo;
        }
        fitted = true;
    }

    [[nodiscard]] double predict_bytes(double pixels) const {
        const double v = L * pixels + c;
        return v > 0.0 ? v : 0.0;
    }
};

// A running two-anchor estimator: keeps the lowest- and highest-resolution
// samples seen and re-fits the affine model from those two extremes (the widest
// lever arm gives the most robust slope).
class AffineWorkingSetMeter {
public:
    void observe(double pixels, double peak_bytes) {
        if (n_ == 0 || pixels < lo_px_) { lo_px_ = pixels; lo_bytes_ = peak_bytes; }
        if (n_ == 0 || pixels > hi_px_) { hi_px_ = pixels; hi_bytes_ = peak_bytes; }
        ++n_;
        if (hi_px_ > lo_px_) model_.fit_two_point(lo_px_, lo_bytes_, hi_px_, hi_bytes_);
        else model_.fit_two_point(lo_px_, lo_bytes_, lo_px_ + 1.0, lo_bytes_);  // single anchor
    }
    [[nodiscard]] double predict_bytes(double pixels) const { return model_.predict_bytes(pixels); }
    [[nodiscard]] const AffineWorkingSet& model() const { return model_; }
    [[nodiscard]] unsigned long samples() const { return n_; }

private:
    AffineWorkingSet model_;
    double lo_px_ = 0, lo_bytes_ = 0, hi_px_ = 0, hi_bytes_ = 0;
    unsigned long n_ = 0;
};

// Z-4: the harm (ms) of evicting resident M right now := the reload cost it would
// incur, weighted by the probability it's reused before it would otherwise have
// been evicted anyway. Low harm ⇒ evict freely (warm-path short-circuit); high
// harm ⇒ the resident is valuable, prefer evicting something else.
inline double harm_ms(double reload_cost_ms, double reuse_probability) {
    return reload_cost_ms * std::clamp(reuse_probability, 0.0, 1.0);
}

// Warm-path short-circuit: when harm is below the threshold the eviction is cheap
// enough to take without running the full eviction-cost planner.
inline bool warm_path_evict_ok(double harm, double harm_threshold_ms) {
    return harm <= harm_threshold_ms;
}

}  // namespace foxburrow
