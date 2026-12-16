#pragma once

#include <set>
#include <string>
#include <vector>

// Process-global runtime tuning — populated ONCE by main() from the INI, read by deep modules
// that can't reach the threaded config object (cosmos_dit, fbcache, block_prefetcher, gpu_runner).
// This is the single home for settings that used to be env vars: per the project rule, every
// daemon tunable lives in the INI, never in an environment variable. Mirrors tuning_manifest().

namespace foxburrow {

// Anima (Cosmos DiT) family knobs — INI [anima] section.
struct AnimaTuning {
    bool  sage_enabled          = true;    // SageAttention2++ INT8-QK/FP8-PV self-attention
    // One kernel per chain of small operators in a block (LayerNorm+modulate
    // with the gated residual, q/k RMSNorm+RoPE): anima_fused.hpp.
    bool  fused_kernels         = true;
    // Diagnostic: this many kernel calls (values, and gradients in a training
    // step) are also computed by the operator chain and the difference logged
    // as [anima-fused-check]. The chain's temporaries are outside the stage's
    // plan, so a checked stage may log an overdraft. 0 = off.
    int   fused_kernels_check   = 0;
    bool  fp8_enabled           = true;    // static-calibrated fp8 GEMM (no-LoRA hot path)
    // Per-OUTPUT-CHANNEL fp8 weight scales. OFF, and both halves of that are measured.
    //
    // NO QUALITY BENEFIT: 1.0x per-tensor on outlier-rowed weights
    // (tools/fp8_scale_check). The per-channel rule comes from INT8 recipes, where
    // fixed point means a row 40x below the tensor max gets 40x fewer levels. e4m3 is
    // FLOATING point -- 4 exponent bits -- so that row keeps all 3 mantissa bits and
    // only suffers once it underflows the exponent range (~10^4 of spread, not 40x).
    //
    // REAL THROUGHPUT COST: +32.7% on an Anima MLP projection, +8.4% on an SDXL
    // attention projection. This was originally shipped ON with a comment claiming it
    // "costs nothing at inference" because the residual folds into the bias add. That
    // was reasoning, not measurement, and it was wrong: EVERY Anima fp8 projection is
    // bias=false, so there is no bias epilogue to fold into and the residual becomes a
    // separate elementwise kernel over the output.
    //
    // Kept as a knob rather than deleted: it is the correct answer for a genuinely
    // pathological weight (~10^4 row spread), and the machinery is tested. It is just
    // not something to pay 33% for by default.
    bool  fp8_per_channel       = false;
    // Keep the FFN down-projection (mlp.layer2, ffn->dim) in bf16. Published W8A8 recipes
    // for diffusion transformers single this layer class out as the dominant "high
    // fragility" set. It is 1 of the 8 projections quantised per block, so protecting it
    // gives up ~12% of the fp8 weight saving on the DiT for the layer most likely to be
    // the one that hurts.
    bool  fp8_protect_ffn_down  = true;
    // Headroom multiplier on the frozen activation scale. THIS is the quality fix.
    // The frozen scale clamps anything above the one calibration generation, costing
    // 7-15x the fp8 noise floor when a job runs 4-8x hotter. Padding the scale removes
    // that cliff for free, because e4m3 is floating point and the padding comes out of
    // unused exponent range, not mantissa bits. Measured flat 1x-8x at headroom 8.
    // 1.0 disables (the old clipping behaviour).
    float fp8_act_headroom      = 8.0f;
    // Per-call activation amax instead of the padded frozen scale. Equivalent quality,
    // but it measured +13% on a large MLP and +85% on a small projection because of the
    // reduction and the extra kernel launches. Left available for A/B, not the default.
    bool  fp8_dynamic_act       = false;
    // Forwards observed before a layer stops calibrating on its own. Independent of
    // the headroom: how long to MEASURE and how much to PAD are unrelated, and tying
    // them together once made headroom=1.0 silently reinstate a perpetual blocking
    // .item() sync for any caller with no explicit finalize hook.
    //
    // Anima sets this HIGH on purpose. It has a real end-of-generation hook
    // (anima_pipeline calls finalize_fp8_calibration), so this bound is only a backstop
    // against a layer that somehow never reaches it -- and a low bound would do harm: at
    // 40 sampling steps x {cond, uncond} a generation issues more than 64 forwards per
    // layer, so a 64 bound would stop calibrating PART WAY THROUGH the very generation
    // it is measuring and freeze on a max taken from the early, and not necessarily
    // largest, steps. SDXL, which has no such hook, carries a much lower bound (see
    // SdxlTuning) because there the bound is the only thing ending the synced path.
    int   fp8_calib_forwards    = 1024;
    bool  cfg_interval_enabled  = true;    // guidance-interval CFG skip (middle step-fraction only)
    bool  fbcache_enabled       = false;   // First-Block-Cache block-skip (off: the same default as config.hpp)
    float fbcache_threshold     = 0.15f;   // FBCache relative-L1 skip threshold
    int   fbcache_warmup        = 4;       // FBCache: always compute the first N steps
    int   fbcache_max_consec_skips = 2;    // FBCache: cap consecutive skips
    int   fbcache_taylor_order  = 1;       // FBCache TaylorSeer forecast order (0=freeze,1=linear,2=quad)
};

// WanTuning / WanFp8Mode are GONE with the Wan family (plan section 0.7).
//
// Worth keeping the finding they encoded, because it generalises: fp8 for that
// DiT was a FITTING decision, not a speed one — measurably SLOWER (5080,
// 1280x704x121f: 4.6 s/step fp16 vs 6.4 s/step fp8) and worth it only because
// 9.6 GiB of fp16 weights plus a ~5.2 GiB activation did not fit a 12 GiB card.
// Any future "just use fp8, it is faster" should be met with a measurement.

// SDXL family knobs — INI [sdxl] section.
//
// fp8 here is EXPERIMENTAL, defaults OFF, and has never been run end to end. SDXL's
// traffic is community merges whose weight distributions nobody has characterised, and
// the published 8-bit quality evidence is all on reference models. Turn it on, generate
// fixed seeds against bf16, and look before trusting it.
//
// The expected win is FOOTPRINT, not arithmetic: the UNet's transformer linears halve,
// which on a 12 GiB card attacks the weight-load and vram-wait that dominate SDXL there.
// Nothing about it has been measured on a real checkpoint.
//
// What it does NOT touch: the UNet is roughly half convolution by work, and fp8 here is
// a GEMM path only. Only the linears inside transformer_blocks are promoted; every
// Conv2d, the time embedding, and the label embedding stay bf16.
struct SdxlTuning {
    bool fp8_enabled          = false;  // promote UNet transformer linears to fp8 E4M3
    bool fp8_per_channel      = false;  // per-output-channel weight scales (1.0x quality, +8-33% cost)
    bool fp8_protect_ffn_down = true;   // keep ff.net.2 (FFN down-proj) in bf16
    float fp8_act_headroom    = 8.0f;   // padding on the frozen activation scale (see AnimaTuning)
    bool fp8_dynamic_act      = false;  // per-call activation amax instead (slower, same quality)
    // LOW on purpose, unlike Anima's: SDXL has no end-of-generation finalize hook, so
    // this bound is the ONLY thing that moves a layer off the blocking .item() path.
    // ~64 forwards is roughly one job; after that the layer is frozen for good.
    int  fp8_calib_forwards   = 64;
    // [sdxl] fp8_kernels = handwritten: the promoted master stores the GEGLU projection's
    // rows interleaved for the fused epilogue (sdxl_fp8::interleave_geglu_rows).
    bool fp8_geglu_interleave = false;
    // [sdxl] sage: the UNet's self-attention on SageAttention2++ (INT8 QK, FP8 PV, fp32
    // online softmax; sage_attention.hpp) where the card has e4m3 tensor cores. Cross-
    // attention (77 text tokens) stays on fp16 flash. Near-exact, not exact: off by default.
    bool sage_enabled = false;
    // [sdxl] fp8_conv: the promoted master also stores the ResBlocks' 3x3 convolutions
    // (in_layers.2, out_layers.3) as e4m3 [Cout, 3, 3, Cin] with per-output-channel scales,
    // and the blocks run them on the hand-written implicit GEMM, fed by GroupNorm+SiLU's
    // e4m3 output (sdxl_fp8::conv, group_norm_silu_nhwc_fp8). A different master (its own
    // cache key). Near-exact, not exact: off by default.
    bool fp8_conv = false;
    // [sdxl] fp8_conv_format = int8: those convolutions as s8 instead ("weight_int8",
    // scale = channel absmax / 127; GroupNorm+SiLU writes s8; exact s32 sums). Its own key.
    bool fp8_conv_int8 = false;
    // [sdxl] fp8_conv_probe: diagnostic only (see SdxlConfig).
    bool fp8_conv_probe = false;
    // [sdxl] linear_int8: those transformer linears (sdxl_linear_int8_selected) promoted as s8
    // per-row ("weight_int8", [N] "weight_scale"), their inputs s8 per token. Its own key.
    bool linear_int8 = false;
};

struct RuntimeTuning {
    // [dirs] checkpoints — needed down in the SDXL loader to resolve a checkpoint's
    // sha256 through its directory's .fpcache, which is the identity the persisted fp8
    // calibration is keyed by. Deep modules cannot reach the threaded config object,
    // which is what this struct exists for.
    std::string checkpoints_dir;
    AnimaTuning anima;
    SdxlTuning  sdxl;
    // [scheduler] cotenancy_trial (config.hpp): the exclusions lifted for a measurement.
    bool cotenancy_images = false;   // image jobs beside video on one card
    bool cotenancy_video = false;    // two video jobs on one card
    int prefetch_depth_override = 0;   // [defaults] prefetch_depth_override: 0 = net-benefit formula, >0 = force lookahead
    // [defaults] safetensors_read_threads / safetensors_read_chunk_mib —
    // the cold-read shape, read by SafetensorsFile::open, which cannot reach
    // the config object. Threads is the lever (1 -> 8 was 4.6x on glucose);
    // chunk barely moves it. See DefaultsConfig for the measurements.
    int safetensors_read_threads   = 8;
    int safetensors_read_chunk_mib = 16;
    // [defaults] block_probe: log the first parameter of the first few streamed
    // DiT blocks right after the prefetcher's load event retires. Off by
    // default -- it costs a device sync per block and a log line.
    //
    // For the one question a streamed family raises when its sampler produces
    // garbage: were the weights ever THERE? Everything else (which stream, which
    // band, which lifetime) is downstream of that answer, and without it the
    // search space is the whole allocator.
    bool block_probe = false;
    // [defaults] arena_verify: check on every arena allocation that the span
    // handed out does not intersect a live block of the same band.
    //
    // The invariant an allocator cannot be allowed to break. Handing the same
    // bytes to two tensors is invisible in the allocator's own accounting --
    // every counter stays consistent -- and shows up only as one tensor's write
    // landing in another's read. In bf16 that reads back as NaN, which is
    // exactly the shape of the streamed-DiT failure. O(log n) per allocation
    // via the address index, but still off by default: it is a diagnostic, and
    // an assertion that costs nothing to state is one nobody checks.
    bool arena_verify = false;
    // Video model stickiness (throughput): keep dispatching the SAME video model
    // (H3/LTX) to a card while its ~12 GiB DiT is warm and same-model work is
    // queued, so the card batches instead of paying a ~3 s DiT reload on every
    // H3<->LTX swap. Fairness cap: swap after this many same-model jobs (primary
    // control), or after _ms of wall-clock on one batch (stall safety, since a
    // video job is ~15 s the count is what actually bounds a batch). 0 jobs
    // disables stickiness (revert to per-job model interleave).
    int video_model_sticky_jobs = 3;
    int video_model_sticky_ms   = 45000;
    int nvenc_max_sessions      = 6;   // [defaults] nvenc_max_sessions: concurrent NVENC encode sessions
    int nvenc_max_width = 2112;    // (set from [defaults] at boot; see config.hpp for why 2112)
    int nvenc_max_height = 2112;
    int nvenc_min_width = 256;     // (set from [defaults] at boot; see config.hpp)
    int nvenc_min_height = 256;
    std::string thermal_trace_path;    // [defaults] thermal_trace: per-GPU thermal CSV ('' = off)
    // [defaults] always_stream: vram-registry labels that stream their blocks
    // regardless of whether the checkpoint would fit resident, e.g. `h3_dit`.
    // Streaming is not only a fallback for oversized models: when a block's H2D
    // transfer is shorter than its compute the prefetcher hides it entirely, so
    // it removes the upfront weight load AND drops resident VRAM to a couple of
    // blocks, which can stop two components evicting each other every job.
    // [minimax_h3] text_encoder — filename inside <models>/minimax_h3/text_encoders/.
    std::string h3_text_encoder = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors";
    // [minimax_h3] dit — filename inside <models>/minimax_h3/.
    //
    // The path used to be a hardcoded "minimax_h3_fl2va_pruned_nvfp4.safetensors"
    // in h3_dit_path(), which prod stopped selecting some time ago (its
    // VideoModelH3 row names the w4a8 build) -- so the SIZE MEASUREMENT that the
    // ledger evicts against was reading a file no job loads. Configurable for the
    // same reason the encoder is: which checkpoint runs is a per-burrow choice,
    // and the daemon should be able to say which one it measured.
    std::string h3_dit = "minimax_h3_fl2va_pruned_w4a8_mixed.safetensors";
    // [minimax_h3] sage — SageAttention2++ for the H3 DiT's packed self-attention.
    bool h3_sage = true;
    // [minimax_h3] sage3 -- FP4 attention on non-edge steps (hybrid recipe).
    bool h3_sage3 = false;
    // [minimax_h3] vdn -- Video DeltaNet hybrid attention (h3_vdn.hpp). Loads
    // the branch weights + default LoRA from <models>/minimax_h3/<vdn_dir> at
    // DiT load and runs every DiT block's attention as windowed softmax + the
    // linear far branch. Default OFF: a different model, frame-validated first.
    bool        h3_vdn     = false;
    std::string h3_vdn_dir = "vdn/stage-b-step-2000";
    // [minimax_h3] vdn_fp8_out — the branch's to_out_linear as fp8 (halves its
    // GEMM). vdn_split_window — window softmax as one global pass + per-chunk
    // window passes merged by log-sum-exp (faster), vs one call per chunk over
    // the full key set (no merge). Both exist so the two can be A/B'd on real
    // renders; defaults are the fast forms.
    bool h3_vdn_fp8_out      = true;
    bool h3_vdn_split_window = true;
    // [minimax_h3] vdn_fused_window -- the block-sparse SageAttention kernel
    // (sage_attn_fp8_vdn_window): Q/K/V quantised once for the sequence, each
    // query block visits only its window's key blocks, exact single-pass
    // softmax. false = the eager forms (split/chunked), for A/B.
    bool h3_vdn_fused_window = true;
    // [minimax_h3] vdn_min_frames — run the hybrid only for clips with at least
    // this many LATENT frames (lat_t); shorter clips take the dense path. The
    // branch's cost is linear in frames while dense attention is quadratic, so
    // there is a clip length below which the hybrid loses (measured on the
    // 5090 at 704x416: slower at 5 s and 15 s, break-even ~20-25 s). 0 = always.
    int  h3_vdn_min_frames   = 0;
    // [minimax_h3] veda_models -- the H3 models whose requests run Veda
    // learned sparse attention (h3_veda.hpp): the predictor at
    // <models>/minimax_h3/<veda_predictor> picks the key tiles every DiT block
    // attends. The request's model decides and nothing else does; empty =
    // Veda nowhere.
    std::vector<std::string> h3_veda_models;
    std::string h3_veda_predictor = "veda/minimax_h3_t2va_veda_8nfe_600step_preview_fp8.safetensors";
    // [minimax_h3] upscaler / refine_steps / refine_sigma -- the two-pass path
    // (config.hpp has the account).
    std::string h3_upscaler = "upscaler/h3_clean_latent_upscaler_film_epoch200.safetensors";
    int    h3_refine_steps = 8;
    double h3_refine_sigma = 0.9;
    double h3_two_pass_above_pixels = 768.0 * 1024.0;
    // Whether a request for `model` runs Veda. A model is named as the request
    // names it; a trailing ".safetensors" on either side is not part of it.
    bool h3_veda_for(const std::string& model) const {
        const auto stem = [](const std::string& name) {
            static const std::string extension = ".safetensors";
            return name.size() > extension.size()
                && name.compare(name.size() - extension.size(), extension.size(), extension) == 0
                ? name.substr(0, name.size() - extension.size()) : name;
        };
        const auto wanted = stem(model);
        for (const auto& listed : h3_veda_models)
            if (stem(listed) == wanted) return true;
        return false;
    }
    // [ltx] sage — SageAttention2++ for the LTX DiT's video self-attention only.
    bool ltx_sage = true;
    // [ltx] LTXVScheduler ladder parameters — distilled and dev checkpoints want
    // different values; see config.hpp.
    double ltx_eta              = 0.0;
    // [ltx] audio -- the audio branch (connector + audio VAE). Default on.
    bool   ltx_audio            = true;
    double ltx_sched_base_shift = 0.95;
    double ltx_sched_max_shift  = 2.05;
    double ltx_sched_terminal   = 0.10;
    bool   ltx_sched_stretch    = true;
    // [ltx] upsampler -- the two-stage path's 2x latent upsampler (config.hpp).
    std::string ltx_upsampler = "ltx-2.3-spatial-upscaler-x2-1.1.safetensors";
    // [minimax_h3] fbcache* — First-Block-Cache step skipping. Default OFF; this
    // is the one H3 knob that trades accuracy for speed. See config.hpp.
    // [minimax_h3] stream_text_encoder — stream the 50 decoder layers so the DiT
    // and VAEs no longer have to be evicted to make room. See config.hpp.
    // [minimax_h3] text_cache_entries — exact-match prompt-embedding cache size.
    // 0 disables. Entries are host-side and ~4 MiB each.
    int    h3_text_cache_entries       = 16;
    bool   h3_stream_text_encoder      = false;
    int    h3_text_prefetch_depth      = 2;
    // [minimax_h3] attn_profile — SVG sparse-attention feasibility probe.
    bool   h3_attn_profile             = false;
    int    h3_attn_profile_block       = 25;
    // [minimax_h3] attn_window — sliding-window sparse-attention SIMULATION.
    int    h3_attn_window              = 0;
    bool   h3_fbcache                  = false;
    double h3_fbcache_threshold        = 0.15;
    int    h3_fbcache_warmup           = 4;
    int    h3_fbcache_max_consec_skips = 2;
    int    h3_fbcache_taylor_order     = 1;
    // LTX First-Block-Cache — engages only for the NON-DISTILLED schedule
    // (the pipeline requires steps > 12, so the distilled 8-step ladder never
    // installs a cache). Defaults-on with the H3-proven parameters; INI
    // plumbing can follow if per-burrow tuning is ever needed.
    bool   ltx_fbcache                  = true;
    double ltx_fbcache_threshold        = 0.15;
    int    ltx_fbcache_warmup           = 4;
    int    ltx_fbcache_max_consec_skips = 2;
    int    ltx_fbcache_taylor_order     = 1;
    std::set<std::string> always_stream;
    bool stream_always(const std::string& label) const {
        return always_stream.count(label) != 0;
    }
};

// The one process-global instance. main() writes it at startup from the parsed INI; everything
// else only reads it. Defaults above apply until main() populates it (and for unit-test binaries).
RuntimeTuning& runtime_tuning();

}  // namespace foxburrow
