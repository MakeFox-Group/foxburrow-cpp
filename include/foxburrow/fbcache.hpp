#pragma once
#include "foxburrow/cuda_arena.hpp"

// First-Block-Cache (FBCache) for the Anima Cosmos DiT.
//
// Training-free step acceleration: at each denoise step run only block 0, then use its
// residual (out−in) as a cheap proxy for how much the whole 28-block stack will change.
// If block 0's residual is close to the last computed step's (relative-L1 < threshold),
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

#include "foxburrow/plan_dim.hpp"

#include <torch/torch.h>

namespace foxburrow {

struct FBCacheBranch {
    // The branch's state, one tensor [1 + kept, n] (n: the elements of a forward's residual), made at the branch's
    // first forward and written in place ever after: row 0 the block-0 residual of the last COMPUTED step (the
    // skip baseline), rows 1.. a ring of the last `kept` computed steps' blocks-1..N-1 residuals, for the
    // TaylorSeer forecast (kept = order + 1, at most 3: up to 2nd order). Fixed buffers, not a list of tensors
    // rotated per computed step (TaylorSeer's and FORA's reference code keep a list): a skipped step makes no
    // residual, so a rotated list lives as long as the skip pattern says -- a lifetime the plan's trace, which
    // takes every step's compute path, cannot know (9.6 (c5b)); the ring lives the sampling whatever the pattern,
    // as a compiled loop's carried state does (XLA aliases a while loop's state in place).
    torch::Tensor state;
    int kept = 0;                        // ring rows
    int newest = 0;                      // ring row of the newest residual
    int hist_s[3] = {-1, -1, -1};        // the step each ring residual was computed at, newest first
    int hist_n = 0;                      // ring rows filled
    int consec_skips = 0;

    // The skip baseline (row 0), flat; undefined before the branch's first forward.
    torch::Tensor baseline() const;
    // The ring row the next computed step's residual goes in (the oldest), flat: the caller writes it whole
    // (at::sub_out of the stack's output and its input), then commit()s it.
    torch::Tensor next_slot() const;
    void commit(int step);

    // target += the forecast of the blocks-1..N-1 residual at `step` (elements [offset, offset + numel(target))
    // of it, in target's shape), by Taylor/Newton extrapolation of `order` (0 = the last value, plain FBCache;
    // 1 linear; 2 quadratic), a lower order while the history is short. Steps are non-uniform (skips leave
    // gaps): the Newton polynomial through the kept steps, applied in its Lagrange form, sum_i L_i(step) * r_i,
    // so the forecast is one in-place add per kept residual with a scalar weight and allocates nothing (the
    // Newton form's divided differences were three temporaries of the whole activation; the price, up to three
    // roundings into a bf16 target where the Newton form rounded its sum once -- at the activation's own precision,
    // on a forecast step, accepted: fp32 scratch would be the allocation this removes). The skip horizon is 1-2
    // steps (max_consec_skips), so low-order extrapolation stays accurate and cannot run away.
    void add_forecast(const torch::Tensor& target, const plan::Dim& offset, int step, int order) const;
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
    // branch's first-residual of the last computed step (relative L1), applies the
    // warmup/last/cap rails, and moves that baseline to this step only when this step is
    // computed (made, with the ring, at the branch's first forward). Updates consec_skips.
    // Returns true ⇒ the caller adds cur().add_forecast and walks no blocks (skip_blocks); false ⇒
    // it computes them and writes their residual into cur().next_slot(), then commit()s. On Meta
    // never true: a plan traces every step's compute path, and the skip path allocates nothing.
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
