#include "foxburrow/reduction_plan.hpp"
// First-Block-Cache — see include/foxburrow/fbcache.hpp.

#include "foxburrow/fbcache.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/weights.hpp"
#include <spdlog/spdlog.h>

#include <algorithm>
#include <stdexcept>
#include <string>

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

torch::Tensor FBCacheBranch::baseline() const {
    return state.defined() ? state.select(0, 0) : torch::Tensor{};
}

torch::Tensor FBCacheBranch::next_slot() const {
    if (!state.defined()) throw std::logic_error("FBCache: a computed step before the branch's first forward");
    // (the oldest row: the one after the newest, round the ring; the first row before any is filled)
    return state.select(0, 1 + (hist_n == 0 ? 0 : (newest + 1) % kept));
}

void FBCacheBranch::commit(int step) {
    newest = hist_n == 0 ? 0 : (newest + 1) % kept;
    hist_s[2] = hist_s[1];
    hist_s[1] = hist_s[0];
    hist_s[0] = step;
    hist_n = std::min(hist_n + 1, kept);
}

void FBCacheBranch::add_forecast(const torch::Tensor& target, const plan::Dim& offset, int step, int order) const {
    if (hist_n == 0) throw std::logic_error("FBCache: a forecast with no computed step");
    if (target.scalar_type() != state.scalar_type())
        throw std::logic_error(std::string("FBCache: a forecast into ") + c10::toString(target.scalar_type()) +
                               " from a " + c10::toString(state.scalar_type()) + " history");
    // (the nodes: the kept steps, newest first, as many as the order reads and the history holds)
    const int nodes = std::min(std::clamp(order, 0, 2) + 1, hist_n);
    const auto row = [&](int age) {
        const auto r = state.select(0, 1 + ((newest - age) % kept + kept) % kept);
        return fb::view(fb::narrow(r, 0, offset, fb::numel(target)), fb::shape(target));
    };
    const double t = step;
    for (int i = 0; i < nodes; ++i) {
        // L_i(t) = prod_{j != i} (t - s_j) / (s_i - s_j): the Lagrange basis over the nodes (1 for one node)
        double weight = 1.0;
        for (int j = 0; j < nodes; ++j)
            if (j != i) weight *= (t - hist_s[j]) / static_cast<double>(hist_s[i] - hist_s[j]);
        target.add_(row(i), weight);
    }
}

bool FBCache::decide_skip(const torch::Tensor& first_now) {
    auto& b = cur();
    if (!b.state.defined()) {
        // (the branch's first forward: its baseline and ring, one tensor for the sampling)
        b.kept = std::clamp(taylor_order, 0, 2) + 1;
        b.state = fb::empty({plan::Dim(1 + b.kept), fb::numel(first_now)}, first_now.options());
    }
    // (a branch's forwards are alike for its sampling -- one prompt, one size: the pipelines keep the cache off
    //  where they are not -- so the state made at its first fits every later one; the sizes as traced, a check
    //  that decides nothing a plan reads)
    if (fb::numel(first_now).traced_value() != fb::dim(b.state, 1).traced_value() ||
        first_now.scalar_type() != b.state.scalar_type() || first_now.device() != b.state.device())
        throw std::logic_error("FBCache: branch " + std::to_string(branch) + " step " + std::to_string(step) +
                               " is a " + fb::sizes_text(first_now) + " " + c10::toString(first_now.scalar_type()) +
                               " residual, its state was made for " + fb::sizes_text(b.state) + " " +
                               c10::toString(b.state.scalar_type()));

    // Rails: never skip during warmup, on the final step, before any full compute exists, or
    // once we've skipped max_consec in a row. Each guarantees a fresh computed residual is available
    // / the trajectory endpoints stay exact.
    const bool rail_block = (step < warmup_steps)
                         || (step >= total_steps - 1)
                         || b.hist_n == 0
                         || (b.consec_skips >= max_consec_skips);

    bool skip = false;
    const auto baseline = fb::view(b.baseline(), fb::shape(first_now));
    if (!rail_block) {
        // Relative L1 against the last computed step: mean|block0 residual now - then| /
        // mean|block0 residual then|, accumulated in fp32.
        auto diff = mean_abs(first_now, baseline);
        auto mag  = mean_abs(baseline, torch::Tensor{}).clamp_min(1e-8);
        auto relative = diff / mag;
        // (a plan traces the compute path: the skip path allocates nothing)
        if (!first_now.is_meta()) {
            const float rel = transfer_prepared_scalar<float>(relative);
            skip = (rel < threshold);
            spdlog::info("[fbcache] step {}/{} rel={:.4f} thr={:.3f} -> {}",
                         step, total_steps, rel, threshold,
                         skip ? "SKIP" : "compute");
        }
    }

    // The baseline is the block-0 residual of the last step that was COMPUTED:
    // a skipped step leaves it where it is, so the next step is measured against
    // the step the reused contribution came from and the change of a run of
    // skipped steps adds up until it crosses the threshold. (As in the First
    // Block Cache this follows, ComfyUI's EasyCache and TeaCache. Moving the
    // baseline on every step measured one step's change only: on a smooth
    // trajectory that is under the threshold at every step, and the cache then
    // skipped every step max_consec_skips allowed, whatever the picture did.)
    if (!skip) baseline.copy_(first_now);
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
