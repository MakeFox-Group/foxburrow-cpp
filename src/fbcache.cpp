// First-Block-Cache — see include/foxburrow/fbcache.hpp.

#include "foxburrow/fbcache.hpp"

#include <cstdlib>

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
        auto diff = (first_now - b.prev_first_residual).abs().mean(torch::kFloat32);
        auto mag  = b.prev_first_residual.abs().mean(torch::kFloat32).clamp_min(1e-8);
        const float rel = (diff / mag).item<float>();
        skip = (rel < threshold);
    }

    // Always track the latest block-0 residual as the next step's comparison baseline.
    b.prev_first_residual = first_now;
    b.consec_skips = skip ? (b.consec_skips + 1) : 0;
    return skip;
}

namespace {
thread_local FBCache* tls_fbcache = nullptr;

float env_f(const char* k, float dflt) {
    if (const char* v = std::getenv(k)) { char* e = nullptr; float f = std::strtof(v, &e); if (e != v) return f; }
    return dflt;
}
int env_i(const char* k, int dflt) {
    if (const char* v = std::getenv(k)) { char* e = nullptr; long n = std::strtol(v, &e, 10); if (e != v) return (int)n; }
    return dflt;
}
}  // namespace

FBCache* current_fbcache() { return tls_fbcache; }
void     set_current_fbcache(FBCache* c) { tls_fbcache = c; }

FBCache make_fbcache_from_env() {
    FBCache c;
    c.threshold        = env_f("ANIMA_FBCACHE_THRESHOLD", 0.15f);
    c.warmup_steps     = env_i("ANIMA_FBCACHE_WARMUP", 4);
    c.max_consec_skips = env_i("ANIMA_FBCACHE_MAXSKIP", 2);
    return c;
}

bool fbcache_enabled() {
    static const bool on = []{
        const char* e = std::getenv("ANIMA_FBCACHE");
        return !(e && (e[0] == '0' || e[0] == 'f' || e[0] == 'F' || e[0] == 'n' || e[0] == 'N'));
    }();
    return on;
}

}  // namespace foxburrow
