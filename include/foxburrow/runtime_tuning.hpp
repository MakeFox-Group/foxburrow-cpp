#pragma once

// Process-global runtime tuning — populated ONCE by main() from the INI, read by deep modules
// that can't reach the threaded config object (cosmos_dit, fbcache, block_prefetcher, gpu_runner).
// This is the single home for settings that used to be env vars: per the project rule, every
// daemon tunable lives in the INI, never in an environment variable. Mirrors tuning_manifest().

namespace foxburrow {

// Anima (Cosmos DiT) family knobs — INI [anima] section.
struct AnimaTuning {
    bool  sage_enabled          = true;    // SageAttention2++ INT8-QK/FP8-PV self-attention
    bool  fp8_enabled           = true;    // static-calibrated fp8 GEMM (no-LoRA hot path)
    bool  cfg_interval_enabled  = true;    // guidance-interval CFG skip (middle step-fraction only)
    bool  fbcache_enabled       = true;    // First-Block-Cache block-skip
    float fbcache_threshold     = 0.15f;   // FBCache relative-L1 skip threshold
    int   fbcache_warmup        = 4;       // FBCache: always compute the first N steps
    int   fbcache_max_consec_skips = 2;    // FBCache: cap consecutive skips
    int   fbcache_taylor_order  = 1;       // FBCache TaylorSeer forecast order (0=freeze,1=linear,2=quad)
};

// Wan 2.2 (TI2V-5B video) family knobs — INI [wan] section.
struct WanTuning {
    // Quantize the DiT's transformer-block linears to E4M3 on load. Halves the
    // resident DiT (9.6 → 5.2 GiB), which is what lets Wan sample at full
    // geometry on a 12–16 GiB card. Off ⇒ fp16 weights and a much tighter fit.
    bool fp8_enabled = true;
};

struct RuntimeTuning {
    AnimaTuning anima;
    WanTuning   wan;
    int prefetch_depth_override = 0;   // [defaults] prefetch_depth_override: 0 = net-benefit formula, >0 = force lookahead
    int test_fault_inject       = 0;   // [defaults] test_fault_inject: FOX_DEBUG-only fault injection (0 = off)
};

// The one process-global instance. main() writes it at startup from the parsed INI; everything
// else only reads it. Defaults above apply until main() populates it (and for unit-test binaries).
RuntimeTuning& runtime_tuning();

}  // namespace foxburrow
