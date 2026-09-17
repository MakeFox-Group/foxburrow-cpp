#include "foxburrow/reduction_plan.hpp"
// First-Block-Cache — see include/foxburrow/fbcache.hpp.

#include "foxburrow/fbcache.hpp"
#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/weights.hpp"
#include <spdlog/spdlog.h>

namespace foxburrow {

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
        // Relative L1: mean|Δ(block0 residual)| / mean|prev block0 residual|, accumulated in fp32.
        auto diff = reduce_fp32((first_now - b.prev_first_residual).abs().to(at::kFloat).contiguous(),
                                -1, Fp32Reduction::Mean);
        auto mag  = reduce_fp32(b.prev_first_residual.abs().to(at::kFloat).contiguous(),
                                -1, Fp32Reduction::Mean).clamp_min(1e-8);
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

    // Always track the latest block-0 residual as the next step's comparison baseline.
    b.prev_first_residual = first_now;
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
