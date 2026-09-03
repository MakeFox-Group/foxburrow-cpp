#pragma once
#include "foxburrow/cuda_arena.hpp"

// First-Block-Cache (FBCache) for the Anima Cosmos DiT.
//
// Training-free step acceleration: at each denoise step run only block 0, then use its
// residual (out−in) as a cheap proxy for how much the whole 28-block stack will change.
// If block 0's residual is close to the previous computed step's (relative-L1 < threshold),
// SKIP blocks 1..27 and reuse the cached "rest-of-stack" residual; otherwise compute all
// blocks and refresh the cache. Calibration-free. Speed/quality is governed by `threshold`.
//
// State is per-CFG-branch (cond/uncond trajectories differ) and per-gen (reset each
// run_dit_sampler). The sampler sets step/total_steps/branch before each dit->forward, the
// DiT forward reads the active cache via the thread-local — same wiring as RegionalAttnState.
//
// Safety rails (velocity/flow-match DiTs drift on over-aggressive skipping): always fully
// compute the first `warmup_steps` (high-noise, fast-changing) and the final step, and never
// skip more than `max_consec_skips` in a row (bounds frozen-residual drift accumulation).

#include <torch/torch.h>

namespace foxburrow {

struct FBCacheBranch {
    torch::Tensor prev_first_residual;   // previous step's block-0 residual [B,L,D] (skip indicator)

    // History of the last computed blocks-1..N-1 residuals (most-recent-first) + the step index each
    // was computed at, for the TaylorSeer forecast. Depth 3 supports up to 2nd-order extrapolation.
    // Steps are non-uniform (skips leave gaps) — Newton divided differences handle that.
    torch::Tensor hist_r[3];
    int  hist_s[3] = {-1, -1, -1};
    int  hist_n    = 0;
    int  consec_skips = 0;
    bool has_full  = false;              // ≥1 real compute happened (hist populated)

    void push_computed(const torch::Tensor& r, int step) {
        // Re-home the retained residual into the Weights lifetime: it persists
        // across steps, and keeping the Transient-band original alive pinned
        // the middle's churn space (see minimax_h3_pipeline's setup scope).
        //
        // WHAT THIS TAG NOW MEANS. It was a PLACEMENT BIAS — the band's low
        // edge, one shared free list — and under granule segregation it is
        // TENANCY: Lifetime::Weights routes to the DURABLE band, beside the
        // resident weight slots. This history is per-step and rotating at
        // depth 3, so at H3's shapes it allocates and frees ~535 MiB inside
        // the durable band on every computed step, which is transient churn
        // in the one band that is supposed to have none.
        //
        // NOT retagged here, deliberately: the incident this re-home fixed is
        // real and measured, the alternative regresses it inside the workspace
        // band instead, and the H3 job that reproduces either runs on exactly
        // one host. Arena::durable_unslotted() counts these bytes per device
        // and reports them as dur_ns in [alloc-outcomes] so the retag decision
        // is made against a measurement rather than an argument. Read that
        // counter before changing this line.
        torch::Tensor kept = r;
        if (r.defined() && r.is_cuda()) {
            fb::LifetimeScope _w(fb::Lifetime::Weights);
            kept = r.clone();
        }
        return push_computed_homed(kept, step);
    }
    void push_computed_homed(const torch::Tensor& r, int step) {
        hist_r[2] = hist_r[1]; hist_s[2] = hist_s[1];
        hist_r[1] = hist_r[0]; hist_s[1] = hist_s[0];
        hist_r[0] = r;         hist_s[0] = step;
        if (hist_n < 3) ++hist_n;
        has_full = true;
    }

    // Forecast the blocks-1..N-1 residual at `step` via a Taylor/Newton extrapolation of `order`
    // (0 = freeze the last value = plain FBCache; 1 = linear; 2 = quadratic). Falls back to a lower
    // order when history is too short. The skip horizon is 1-2 steps (capped by max_consec_skips),
    // so low-order extrapolation stays accurate and can't run away.
    torch::Tensor forecast(int step, int order) const {
        if (order < 1 || hist_n < 2) return hist_r[0];
        const double s0 = hist_s[0], s1 = hist_s[1], t = step;
        auto d01 = (hist_r[0] - hist_r[1]) / (s0 - s1);              // 1st divided difference
        auto f   = hist_r[0] + d01 * (t - s0);                       // linear forecast
        if (order >= 2 && hist_n >= 3) {
            const double s2 = hist_s[2];
            auto d12  = (hist_r[1] - hist_r[2]) / (s1 - s2);
            auto d012 = (d01 - d12) / (s0 - s2);                     // 2nd divided difference
            f = f + d012 * ((t - s0) * (t - s1));                    // + quadratic term
        }
        return f;
    }
};

class FBCache {
public:
    FBCache() = default;

    // Config (env-overridable via make_fbcache_from_env). Defaults tuned for the ~20-30-step
    // er_sde workload: this rectified-flow DiT's block-0 rel-L1 floor is ~0.13 at 20 steps, so
    // 0.15 catches the flatter middle steps (~1.3× at 1024², self-regulating — complex content
    // changes more per step ⇒ skips less). Higher step counts have a lower floor ⇒ lower threshold.
    float threshold       = 0.15f;   // relative-L1 skip threshold; higher = more skips = faster/riskier
    int   warmup_steps    = 4;       // always fully compute the first N steps (high-noise, fast-changing)
    int   max_consec_skips = 2;      // never skip more than this many in a row (bounds residual staleness)
    int   taylor_order    = 1;       // TaylorSeer forecast order for skipped steps: 0=freeze, 1=linear, 2=quadratic

    // Per-forward context, set by the sampler before each dit->forward.
    bool active   = false;           // false ⇒ FBCache disabled (composable/regional/unsupported)
    int  step     = 0;
    int  total_steps = 0;
    int  branch   = 0;               // 0 = cond, 1 = uncond

    // How many steps this run actually skipped. A cache that silently never fires
    // and one that is working look identical in wall clock unless something
    // counts, so the caller can report it rather than infer it.
    int  skipped = 0;

    FBCacheBranch& cur() { return branches_[branch & 1]; }

    // Decide whether to SKIP blocks 1..N-1 this forward. Compares first_residual_now to the
    // branch's cached previous first-residual (relative L1), applies the warmup/last/cap rails,
    // then ALWAYS refreshes prev_first_residual to this step's value. Updates consec_skips.
    // Returns true ⇒ caller reuses cur().full_residual; false ⇒ caller computes + refreshes it.
    bool decide_skip(const torch::Tensor& first_residual_now);

    void reset() { branches_[0] = {}; branches_[1] = {}; skipped = 0; }

private:
    FBCacheBranch branches_[2];
};

// Thread-local active cache (nullptr ⇒ no caching). Mirrors current_regional_state().
FBCache* current_fbcache();
void     set_current_fbcache(FBCache* c);

// RAII: install `c` as the active cache for the scope, restore the prior on exit.
class FBCacheScope {
public:
    explicit FBCacheScope(FBCache* c) : prev_(current_fbcache()) { set_current_fbcache(c); }
    ~FBCacheScope() { set_current_fbcache(prev_); }
    FBCacheScope(const FBCacheScope&) = delete;
    FBCacheScope& operator=(const FBCacheScope&) = delete;
private:
    FBCache* prev_;
};

// Build a FBCache configured from the INI [anima] section (via runtime_tuning()).
FBCache make_fbcache();

// Master on/off from the INI [anima] fbcache key.
bool fbcache_enabled();

}  // namespace foxburrow
