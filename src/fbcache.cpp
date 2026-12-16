#include "foxburrow/reduction_plan.hpp"
// First-Block-Cache — see include/foxburrow/fbcache.hpp.

#include "foxburrow/fbcache.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/weights.hpp"
#include <spdlog/spdlog.h>

namespace foxburrow {

namespace {

// mean |a - b| over every element (b undefined: mean |a|), accumulated in
// fp32, as a scalar on a's device.
//
// Taken a slice of the leading dimension at a time when that keeps a slice
// under kMeanAbsElements: the difference, its magnitude and the fp32 copy of
// it are three more tensors of the model's whole activation otherwise (at
// 146k tokens of H3, 2.7 GiB to produce one number). A tensor whose leading
// dimension does not divide that finely -- [B, L, D] -- is reduced whole, as
// it always was.
constexpr int64_t kMeanAbsElements = int64_t{1} << 24;
torch::Tensor mean_abs(const torch::Tensor& a, const torch::Tensor& b) {
    const auto whole = [&](const torch::Tensor& x, const torch::Tensor& y) {
        const auto magnitude = y.defined() ? (x - y).abs() : x.abs();
        return reduce_fp32(magnitude.to(at::kFloat).contiguous(), -1, Fp32Reduction::Mean);
    };
    using plan::Dim;
    const auto rows = fb::rank(a) > 0 ? fb::dim(a, 0) : Dim(1);
    if (rows <= 0) return whole(a, b);
    const auto per_row = plan::floordiv(fb::numel(a), rows);
    if (per_row <= 0) return whole(a, b);
    const auto step = plan::max(Dim(1), plan::floordiv(Dim(kMeanAbsElements), per_row));
    if (rows <= step) return whole(a, b);
    // (accumulated in place into the first piece's result: every later piece frees only its own, so the
    // middle pieces are alike and a template serves every piece count)
    torch::Tensor total;
    fb::plan_chunks("fbcache_mean_abs", rows, step, [&](const Dim& at, const Dim& count) {
        const auto part = whole(fb::narrow(a, 0, at, count), b.defined() ? fb::narrow(b, 0, at, count) : b)
                        * (count.scalar().as_double() / rows.scalar().as_double());
        if (total.defined()) total.add_(part);
        else total = part;
    });
    return total;
}

}  // namespace

bool FBCache::decide_skip(const torch::Tensor& first_now) {
    auto& b = cur();

    // Rails: never skip during warmup, on the final step, before any full compute exists, or
    // once we've skipped max_consec in a row. Each guarantees a fresh full_residual is available
    // / the trajectory endpoints stay exact.
    const bool rail_block = (step < warmup_steps)
                         || (step >= total_steps - 1)
                         || !b.has_full
                         || !b.prev_first_residual.defined()
                         || (b.consec_skips >= max_consec_skips);

    bool skip = false;
    if (!rail_block) {
        // Relative L1 against the last computed step: mean|block0 residual now - then| /
        // mean|block0 residual then|, accumulated in fp32.
        auto diff = mean_abs(first_now, b.prev_first_residual);
        auto mag  = mean_abs(b.prev_first_residual, torch::Tensor{}).clamp_min(1e-8);
        auto relative = diff / mag;
        if (first_now.is_meta()) {
            // Both paths are represented: a computed step is executed after
            // tracing the retained-history forecast at its actual lifetime.
            auto forecast = b.forecast(step, taylor_order);
            auto skipped_output = first_now + forecast;
            (void)skipped_output;
            b.prev_first_residual = first_now;
            b.consec_skips = 0;
            return false;
        }
        const float rel = transfer_prepared_scalar<float>(relative);
        skip = (rel < threshold);
        spdlog::info("[fbcache] step {}/{} rel={:.4f} thr={:.3f} -> {}",
                     step, total_steps, rel, threshold,
                     skip ? "SKIP" : "compute");
    }

    // The baseline is the block-0 residual of the last step that was COMPUTED:
    // a skipped step leaves it where it is, so the next step is measured against
    // the step the reused contribution came from and the change of a run of
    // skipped steps adds up until it crosses the threshold. (As in the First
    // Block Cache this follows, ComfyUI's EasyCache and TeaCache. Moving the
    // baseline on every step measured one step's change only: on a smooth
    // trajectory that is under the threshold at every step, and the cache then
    // skipped every step max_consec_skips allowed, whatever the picture did.)
    if (!skip) b.prev_first_residual = first_now;
    b.consec_skips = skip ? (b.consec_skips + 1) : 0;
    if (skip) ++skipped;
    return skip;
}

namespace {
thread_local FBCache* tls_fbcache = nullptr;
}  // namespace

FBCache* current_fbcache() { return tls_fbcache; }
void     set_current_fbcache(FBCache* c) { tls_fbcache = c; }

FBCache make_fbcache() {
    const auto& a = runtime_tuning().anima;   // INI [anima] section
    FBCache c;
    c.threshold        = a.fbcache_threshold;
    c.warmup_steps     = a.fbcache_warmup;
    c.max_consec_skips = a.fbcache_max_consec_skips;
    c.taylor_order     = a.fbcache_taylor_order;   // 0=freeze, 1=linear, 2=quadratic
    return c;
}

bool fbcache_enabled() { return runtime_tuning().anima.fbcache_enabled; }

}  // namespace foxburrow
