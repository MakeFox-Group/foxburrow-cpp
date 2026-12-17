#pragma once

// INI-format daemon config (foxburrow.ini). Layout:
//
//   [server]      address, port, io_threads, hasher_threads, enabled
//   [dirs]        checkpoints, loras, zimage, upscalers, vaes
//   [tokenizers]  clip, qwen3
//   [cache-N]     size_gib, types, default, forever
//   [caches]      max_parallel_loads, materialise_threads, staging_ring_count
//   [defaults]    batch_window_ms, batch_max, vae_tile_batch,
//                 cudnn_workspace_mib, max_input_edge, max_output_edge
//   [vae]         sdxl, sd15, zimage — per-family default VAE override.
//                 Value is either a bare stem (looked up in [dirs].vaes as
//                 "<name>.safetensors") or an absolute path. Empty/missing =
//                 use the checkpoint's embedded VAE.
//   [GPU-<uuid>]  name, enabled, allow_ops, deny_capabilities, vae_tile_batch,
//                 cudnn_workspace_mib, batch_window_ms, batch_max,
//                 max_input_edge, max_output_edge
//
// GPU sections are keyed by the canonical CUDA UUID
// (e.g. `GPU-1a2b3c4d-...`). At startup the daemon discovers all CUDA devices
// via `cudaGetDeviceProperties` and matches each to a [GPU-<uuid>] section. Cards
// without a section are NOT enabled. The master [server] enabled flag must be
// `true` for the daemon to start at all (safety switch).

#include "foxburrow/model_type.hpp"
#include "foxburrow/wire_words.hpp"

#include <cstddef>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace foxburrow {

// Canonical set of operator tags the daemon can run. Every Stage in a
// JobGraph declares a tag from this list; the per-card allow/deny lists
// (foxburrow.ini) accept these names + the group aliases defined in
// op_groups() (e.g. "generate" → all clip/unet/vae ops). Unknown names
// hard-error at config load.
//
// Order matters only for diagnostics — keep grouped by family.
extern const std::set<std::string>& known_op_tags();

// Group aliases for foxburrow.ini ergonomics. Listing a group in
// allow_ops/deny_ops expands to its member ops at config load. The set
// returned is the in-memory expansion (flat — no nested groups).
extern const std::map<std::string, std::set<std::string>>& op_groups();

// True (after a warning naming `where`) when `token` is one of the removed VLM
// captioner's INI names. Callers skip it rather than reject it, so an INI
// written before the removal still boots.
bool retired_config_name(const std::string& token, const std::string& where);

// Canonical model-group aliases for allow_models/deny_models. Expansion
// is dynamic (depends on what the registry has discovered), so this
// function takes a populated registry. Empty registry → empty
// expansions. The runtime path uses these to flatten groups against the
// actual model corpus at config-finalize time, after registry::start().
class ModelRegistry;
ModelGroups
model_groups_for(const ModelRegistry& registry);

struct ServerConfig {
    std::string address = "0.0.0.0";
    std::string log_level = "info";
    // Empty disables activity profiling; otherwise write a TSV on drained shutdown.
    std::string kernel_profile_path;
    bool stage_output_fingerprints = false;
    int  port = 15888;
    int  io_threads     = 4;
    int  hasher_threads = 4;
    // Master switch — daemon refuses to start unless explicitly true.
    bool enabled = false;
    // Shared bearer token for the API. Accepted as `Authorization: Bearer
    // <token>` or `?apikey=<token>`. Empty = auth disabled (dev mode, with
    // a startup warning). Constant-time compare on every request.
    std::string api_token;
};

struct DirsConfig {
    // Derived artefacts we compute once and want back after a restart: fp8 activation
    // calibration today. NOT model inputs -- nothing here is authored by hand, and
    // deleting the whole directory costs only a recalibration.
    //
    // Content-addressed inside (sha256 of the source checkpoint), so a renamed model
    // still hits and an edited one cannot. Defaults to <checkpoints>/../cache.
    std::filesystem::path cache;
    std::filesystem::path checkpoints;
    std::filesystem::path loras;
    // Standalone textual-inversion embeddings (prompt_embeddings.hpp): any
    // tree of .safetensors files; a prompt names one by its content's sha256.
    std::filesystem::path embeddings;
    std::filesystem::path zimage;
    std::filesystem::path flux2;
    std::filesystem::path anima;
    // LTX-2.3: one directory holding the DiT, the Gemma 3 text encoder, the
    // text projection and the TAE. Four files rather than a bundle because the
    // Pipeline::Bundle struct carries only three handles.
    std::filesystem::path ltx;
    // MiniMax-H3: one directory holding the DiT, the Qwen3-VL text encoder, the
    // video and audio VAEs, and the tokenizer. Laid out as the upstream repo
    // ships it (text_encoders/, vae/, tokenizer/) so a fresh download drops in.
    std::filesystem::path h3;
    // MOSS-Image: the DiT checkpoints, plus the Qwen3.5 text encoder, the FLUX.2
    // VAE, the tokenizer and the 8-step distillation that [moss] names.
    std::filesystem::path moss;
    std::filesystem::path upscalers;
    std::filesystem::path taggers;
    std::filesystem::path bgremovers;
    // Vision encoders for EMBED jobs: <dir>/<name>/model.safetensors, the
    // tower of the LLM's checkpoint (tools/llm/extract_vision_tower.py).
    std::filesystem::path embedders;
    // Directory of standalone VAE .safetensors files (e.g. sdxl-vae-fp16-fix).
    // Bare-name overrides in the [vae] section resolve against this dir.
    std::filesystem::path vaes;
    // How often (minutes) to walk the model tree and register anything inotify
    // failed to report. 0 disables it. inotify's kernel queue is bounded and a
    // bulk copy overruns it silently -- maltose lost 1,318 LoRAs that way on
    // 2026-09-06, 1,289 of them from one directory, and nothing in the daemon
    // noticed until the counts were compared by hand.
    int reconcile_minutes = 30;
};

struct TokenizersConfig {
    std::filesystem::path clip;    // dir with vocab.json + merges.txt
    std::filesystem::path qwen3;   // dir with tokenizer.json
    std::filesystem::path t5;      // dir with tokenizer.json (Anima's T5 unigram)
};

// Named host retention targets. Their checked sum is the physical domain
// capacity; accepted work may borrow and reclaim across targets. Forecasts
// stay within their target and preserve more valuable retained masters.
struct PoolConfig {
    std::string            id;
    std::size_t            size_bytes = 0;
    // Strongest retention preference, evicted last when accepted work needs
    // space. It cannot strand usable RAM or veto physical admission.
    bool                   forever = false;
    std::vector<ModelType> types;
    // Catch-all for every type no pool named explicitly.
    //
    // Full coverage stays a real invariant — ModelPool is where a master's host
    // budget and LRU live, so a type with no pool has neither and
    // ModelCache::pool_for throws at load time. And an unclaimed type is NOT
    // unreachable just because the family is denied: deny_capabilities gates on
    // the CANONICALISED op tag (anima_dit_sample collapses to unet_sample), so
    // it is not a residency fence.
    //
    // But requiring every type to be SPELLED OUT is busywork that scales with
    // the build, not with the box. A dedicated LTX burrow had to declare
    // budgets for sd15/zimage/flux2/wan/tag/upscale/bgremove — models it
    // will never load — purely to satisfy the parser, and adding a family to
    // ModelType::all() broke every operator's config at once.
    //
    // This is NOT a silent default. An unknown type name is still fatal, a type
    // in two pools is still fatal, two pools both claiming default is fatal, and
    // whatever the catch-all absorbs is LOGGED at startup. The only thing it
    // removes is having to name types the operator has no opinion about.
    bool                   is_default = false;
};

// [type-<name>] overrides. Aging is per-TYPE and independent of which pool a
// type lives in, so LoRAs can sit beside their checkpoints for locality and
// still age out on their own curve -- which is what you want, since a 200 MiB
// LoRA re-requested thousands of times a week should not be evicted on the same
// schedule as a 6.7 GiB checkpoint.
struct TypePolicy {
    double evict_priority = 1.0;    // <1 = evicted first (matches the LoRA convention)
    // (`max_age_min` DELETED. It was parsed here and shipped in the example —
    //  and set in a live INI — with NO reader anywhere, so the per-type age cap
    //  was a no-op. Deleted rather than implemented: an absolute wall-clock cap
    //  on a HOST RAM cache is the wrong policy. Evicting a 200 MiB LoRA at
    //  2 hours idle while the pool sits well under its size_gib frees bytes
    //  nobody wants and guarantees a disk re-read — the exact cost the pool
    //  exists to avoid. Unused budgeted RAM is not a saved resource; the
    //  priority-weighted recency the pool already uses is the right policy.)
};

struct CachesConfig {
    // Pools declared as [cache-N], with per-type policy from [type-<name>].
    // These are now the ONLY host-cache budgets. checkpoint_gib / lora_gib /
    // vae_gib / ltx_gib are DELETED along with the Cache<CachedSafetensors>
    // stores they bounded: those stores held mmaps rather than materialised
    // bytes, so their budgets described nothing real while double-counting
    // against the pools'. A [cache-N] size_gib now means one thing.
    std::vector<PoolConfig>                     pools;
    std::unordered_map<std::string, TypePolicy> type_policy;

    // [caches] fp8_disk_cache_gib — the on-disk cache of PROMOTED fp8 weights.
    //
    // NO DEFAULT, ON PURPOSE. Absent means OFF. One entry is the whole fp8 UNet
    // (~3.2 GiB) and there is exactly one per checkpoint: measured on glucose,
    // 23 checkpoints came to 65 GB and the 53-checkpoint library would be ~178.
    // That is a per-burrow decision about a host's spare disk, not something a
    // built-in number should make on an operator's behalf -- and a feature that
    // silently eats 178 GB because nobody configured it is the wrong failure.
    //
    //   (absent)  cache disabled, nothing is written
    //   -1        disabled, said explicitly
    //    0        enabled, NO LIMIT (only where the disk is genuinely spare)
    //    N        enabled, capped at N GiB, least-recently-USED evicted first
    //
    // A cache hit touches the entry's mtime, so recency tracks real use: a
    // checkpoint that keeps being served keeps its entry and a one-off ages out.
    int fp8_disk_cache_gib = -1;

    // [caches] moss_bake_disk_cache_gib — the on-disk cache of MOSS DiT masters
    // with a LoRA stack merged in (moss_pipeline.cpp), one entry per (checkpoint,
    // stack with its weights), ~4.4 GiB each. The same cache as the one above
    // (weight_disk_cache.hpp), in the same directory, with the same values:
    // absent or -1 disabled, 0 no limit, N capped at N GiB with the least
    // recently USED evicted first. A stack served from it costs a file read and
    // no merge, and survives a restart.
    int moss_bake_disk_cache_gib = -1;

    // ---- Baked-LoRA (SDXL) — LoRAs are always baked into the checkpoint. ----
    // Evict priority of a resident BAKED checkpoint variant (clean = 1.0). Lower
    // = evicted first; baked variants are single-user/single-prompt, low reuse
    // value. Default 0.10.
    double sdxl_baked_evict_priority = 0.10;

    // Maximum number of model files (checkpoints + LoRAs + VAEs + auxes)
    // that may stream from disk concurrently across the WHOLE daemon.
    // Bounds disk-loader fan-out so the storage pool isn't saturated by
    // GPU workers all faulting in different checkpoints at once. ZFS-on-
    // SAS-SSDs degrades sharply past ~3-4 parallel sequential streams
    // (ARC churn + queue interactions). The fleet's storage tops out at
    // ~440 MiB/s aggregate, so 2 concurrent cold reads (~220 MiB/s each)
    // keep each load moving without thrashing the disk into the ~245 MiB/s
    // 3-way contention we measured; a small cap also keeps the pool
    // responsive for mariadb/logs. Default 2. Range 1–64.
    //
    // This is SEPARATE from each cache's per-key single-flight latch —
    // same-key dedup still pins concurrent same-checkpoint requests to
    // one shared loader. This cap bounds DIFFERENT-key concurrent cold
    // loads.
    int max_parallel_loads = 2;

    // Worker threads used for parallel tensor materialisation (dtype
    // convert + clone) in load_sdxl_checkpoint's PHASE 2. Phase 2 runs
    // OUTSIDE the disk-loader gate, so this can fan out aggressively to
    // saturate CPU without hurting other concurrent disk loads. On a box
    // with many cores, larger values cut per-load wall time at the cost
    // of more memory bandwidth use during the convert. 0 = auto
    // (min(8, hw_threads)). Range 1–64.
    int materialise_threads = 0;
    // Pinned staging ring — the ONLY page-locked host memory in the process
    // off). A small, FIXED set of page-locked buffers PER DEVICE, cudaHostAlloc'd
    // once (lazily on first use of each card) and reused forever — the only
    // pinned host memory in the process. Cached models live in pageable RAM; a
    // copy to a GPU streams through these buffers (memcpy pageable->pinned, then
    // DMA pinned->device), pipelined `count` deep. `count` buffers of `mib` MiB
    // each PER DEVICE (default 8 × 128 = 1 GiB/device). A buffer should comfortably
    // hold the largest single tensor; more buffers deepen the pipeline and keep
    // the DMA engine from starving (measured: 8-deep ≈ 40% faster than 4-deep at
    // equal RAM). Total pinned RAM = count × mib × (#GPUs).
    int staging_ring_count = 8;
    int staging_buffer_mib = 128;
    int staging_copy_threads = 4;
    int staging_copy_chunk_mib = 32;
};

// Per-card knobs that may live in [defaults] (apply to all GPUs unless
// overridden in a [GPU-<uuid>] section).
struct DefaultsConfig {
    // SDXL denoise fusion policy. 0/1 disables formation. These are consumed
    // only by the scheduler's pre-admission cohort builder; execution code may
    // never form a batch after individual stage claims have been committed.
    int batch_window_ms       = 0;
    int batch_max             = 1;
    // Tile-batched VAE forward — applied to BOTH encode and decode paths.
    // The pipeline reads the per-card value and uses it for tiled_vae_decode
    // and tiled_vae_encode_mean. A request can still override per-call via
    // ?tile_batch=N (decode) or ?enc_tile_batch=N (encode-only, mainly for
    // benchmarking).
    int vae_tile_batch        = 2;   // bench: tb=2 optimal on both 4070S+5080;
                                     // tb=4 ~3x slower @2048 tiling, tb=8 OOMs.
    // PER-JOB-TYPE PARALLELISM CAP, on top of parallel_stages.
    //
    //   [GPU-<uuid>]
    //   parallel_stages = 4
    //   max_parallel    = ltx:1, anima:2
    //
    // parallel_stages is the card's TOTAL lane count; this caps how many of
    // those lanes one job type may occupy at once. The example allows any mix
    // up to 4 — SDXL×4, or SDXL×3 + LTX, or ANIMA×2 + SDXL + LTX — but never
    // two LTX, because a second resident LTX working set does not fit next to
    // the first no matter how many lanes are free.
    //
    // A TYPE THAT IS NOT LISTED IS NOT CAPPED: it inherits parallel_stages, so
    // with the config above four bgremove jobs may run in parallel. Absence
    // means "no opinion", never "one".
    //
    // Video is always exclusive by default. An explicit family cap may further
    // restrict one engine, but may not make two video jobs share a card.
    //
    // Keys are family names as they appear in a job: sdxl, anima, ltx, wan,
    // zimage, flux2 — plus the standalone kinds upscale, bgremove, tag.
    std::map<std::string, int> max_parallel;
    // Tile-batched RealESRGAN upscaler (rrdbnet_tiled_forward). Same idea
    // as vae_tile_batch — pack N tiles into one net->forward(). Cards with
    // small L2 / few SMs benefit most because per-launch overhead dominates.
    int upscale_tile_batch    = 1;
    // Text EMBED batching: the most padded tokens one text-embedder forward
    // reads on a card (its texts times its longest text's tokens). Texts
    // waiting together, from one request's `texts` or from several requests on
    // the same embedder, share forwards up to this. At least 3072 (one longest
    // text, kTextEmbedMaxTokens): the default, which already puts ~100 short
    // texts in one forward.
    static constexpr int kTextEmbedBatchTokensMin = 3072;
    int text_embed_batch_tokens = kTextEmbedBatchTokensMin;
    // Headroom reserved on each GPU for cuDNN convolution workspaces.
    // 256 MiB suits typical SDXL/Z-Image conv stacks at fp16; bump higher if
    // you hit OOM during a forward pass.
    int cudnn_workspace_mib   = 256;
    // Safety margin held out of the deterministic VRAM ledger budget per GPU
    // (budget = card_total − this).
    //
    // DEFAULT 256, not 0 -- and the zero was not a neutral choice. The budget
    // rewrite made the formula `card_total − safety`, so safety=0 means
    // budget == card_total and `setMemoryFraction(budget/total)` == 1.0, which
    // is the CUDA default: NO FENCE AT ALL. The fence is armed exactly once and
    // never re-armed, so it can never tighten later either. The startup line
    // still says "memory fence armed", which is how this stayed invisible.
    //
    // The pre-rewrite build anchored to free_post (post-context driver-free) and
    // got a real fraction of ~0.94-0.97. Measured off-pool on this fleet is
    // 259-423 MiB, so 256 MiB restores a fence that is meaningful without being
    // punitive: ~0.992 on a 32 GiB card, ~0.978 on a 12 GiB one.
    //
    // Admission is still the primary defence (it re-polls physical truth); this
    // is the backstop that makes an allocator OOM mean "genuinely full" rather
    // than "the driver got there first". Plan §Budget: "safety needs a real
    // default".
    // --- Honest-Floor admission knobs (see ARCHITECTURE / ledger spec) -------
    // Off-pool cushion per concurrent admitter, scaled ×max(1,inflight) at use:
    // covers cuBLAS/cuDNN handle scratch a just-admitted stage allocates before
    // the next admission can observe it.
    // STEP-1 self-reclaim gate: skip emptyCache when cached-free is below this
    // (anti-churn — don't churn the allocator for a trivial reclaim).
    int  vram_emptycache_min_reclaim_mib = 64;
    // Master A/B: "physical" = the Honest-Floor gate; "reuse" = legacy LIVE
    // commit-and-pray (rollback only). Validated at parse.
    // Enable REJECT (structural: a stage that cannot fit even on a fully idle
    // card → the scheduler reroutes the job). false = best-effort commit.
    bool vram_admission_reject = true;
    // Enable DEFER (transient contention: re-queue the stage at placement time,
    // woken by a ReservationReleased event). false = best-effort commit.
    // Defer attempts before a deferred stage escalates to REJECT (livelock bound).
    // Headroom the Z-Image DiT block-prefetcher leaves free (replaces the old
    // hardcoded 1536 MiB; available_bytes() is now foreign-aware so 512 suffices).
    int  vram_prefetch_reserve_mib = 512;
    // (`vram_offpool_shim` DELETED. It was parsed into this struct and shipped in
    //  the example INI, and NOTHING ever read it — a documented knob that did
    //  nothing. The two comment lines above it were staler still: they described
    //  periodic budget re-anchoring, which was itself deleted when the allocator
    //  fence became set-once. Not added to the retired-key hard-error list: that
    //  list is for knobs whose ABSENCE silently changes sizing, and this one
    //  never changed anything. [defaults] ignores unknown keys, so an operator
    //  file that still sets it keeps starting.)
    // Proactive defrag: at each job boundary the runner probes the caching
    // allocator's inactive-split ratio (free fragments / total reserved); when
    // it reaches this, the allocator's "reserved but unallocated" blocks are
    // returned to the driver so the NEXT job starts unfragmented. This is what
    // keeps fragmentation from accumulating into the safety margin and OOM-ing
    // small allocations under sustained mixed load. 0 disables (rely only on the
    // reactive OOM-recovery emptyCache). Default 0.6 = defrag once ≥60% of the
    // pool is stranded in free fragments (and ≥512 MiB is reclaimable).
    double defrag_fragmentation_threshold = 0.6;
    // Fragmentation teardown-escalation (defrag-design: detect-then-rebuild).
    // When the default-pool fragmentation crosses the threshold above AND the
    // absolute inactive floor below, the probe confirms a real contiguity wall;
    // if it survives the cheap proactive emptyCache, the owning runner tears the
    // whole card down (keeping the in-flight model) and lets it rebuild lazily.
    // frag_enabled=false → cheap proactive-emptyCache only (no teardown).
    bool frag_enabled                  = true;
    int  frag_min_inactive_mib         = 512;   // C2 floor (worthwhile reclaim)
    double frag_min_teardown_interval_s = 90.0; // per-card anti-thrash minimum
    int max_input_edge        = 4096;
    int max_output_edge       = 4096;
    // DeepCache (SDXL UNet block-level feature caching). interval ≤ 1
    // disables. branch_id ∈ {0, 1, 2}. OFF by default; opt in via
    // foxburrow.ini [defaults] cache_interval / hires_cache_interval.
    // The recommended hires-only setting (interval=5, branch=1) gives
    // ~1.8× on the hires denoise pass with no perceptible quality loss —
    // see scripts/bench_hires_quality.
    int cache_interval        = 1;
    int cache_branch_id       = 1;
    int hires_cache_interval  = 1;
    // Z-Image DiT block-streaming prefetch depth: how many block weight
    // loads the prefetcher keeps in flight ahead of the forward loop.
    // 1 = sequential (legacy), 2 = full PCIe/compute overlap (recommended),
    // 3+ = extra slots for variance smoothing — empirically WORSE on this
    // fleet because CUDA caching allocator overhead beats the variance
    // win. Empirical bench (z_image_turbo_bf16 / 1024² / 10-step):
    //   5080: D=1 10.32s, D=2 10.32s, D=3 10.32s, D=4 10.35s
    //   4070S: D=1 17.91s, D=2 17.11s, D=3 17.96s, D=4 18.00s
    // FOXBURROW_PREFETCH_DEPTH env var overrides this for one-off
    // debugging — not for production tuning.
    int prefetch_depth        = 2;

    // Model-aware admission overprovision (burrow-slot RTT-bubble fill).
    // The daemon's per-lane admission ceiling is min(total, idle + ovp),
    // where ovp picks between these two depending on whether the queued
    // job's EXPENSIVE component (per-checkpoint SDXL/SD15 UNet, fixed-label
    // Z-Image/Flux2 DiT) is already resident on some healthy card.
    //   overprovision_resident — extra queued jobs allowed when the UNet/DiT
    //     IS resident; they run instantly on GPU-free, paying no reload, so
    //     we let a few queue on the GpuRunner inbox to hide the dispatch RTT.
    //   overprovision_cold — same when the UNet/DiT is NOT resident; default
    //     0 keeps cold jobs off a busy GPU so they never queue behind a
    //     multi-second PCIe reload (preserves the eviction-rewrite, no thrash).
    // Both are summed over the capable healthy cards in a lane and then
    // hard-capped at gpu_count/2 (2 GPUs → cap 1).
    int overprovision_resident = 2;
    int overprovision_cold     = 0;

    // (sdxl_unet_fp8 was removed in Step 1.J — the custom fp8 weight-only
    //  kernel never worked properly. Per docs/redesign/PLAN.md §8 Q10.)

    // Migrated from env vars (all daemon tunables live in the INI, never env):
    int prefetch_depth_override = 0;   // FOXBURROW_PREFETCH_DEPTH → 0 = net-benefit formula, >0 = force
    // Cold-read shape for safetensors data sections. A single reader cannot
    // keep the device queue deep — it issues one request, waits, copies, then
    // issues the next — so the drive idles through every copy. Parallel
    // readers on disjoint chunks are what actually saturate it.
    //
    // Defaults are the measured pair (16 MiB x 8 threads). THREADS is the
    // lever; chunk barely matters. Measured on glucose against a 6.85 GiB
    // checkpoint with ZFS primarycache=metadata (so every read is a real
    // device read): 1 thread 6.79 s, 8 threads 1.47 s, 64 threads 1.37 s, and
    // 8 threads at a 1 MiB chunk 1.66 s. Set threads to 1 for the old
    // single-reader behaviour without a rebuild.
    //
    // Verified byte-identical to a single-pread ground truth at 1/8/64 threads
    // and 1/7/16 MiB chunks over two checkpoints — tools/st_read_check.
    int safetensors_read_threads   = 8;    // parallel pread workers per data section
    int safetensors_read_chunk_mib = 16;   // per-request granularity
    // [defaults] block_probe — log a streamed DiT block's first parameter right
    // after its load event retires. Diagnostic; off in normal operation.
    bool block_probe = false;
    // [defaults] arena_verify — assert arena spans never overlap a live block.
    bool arena_verify = false;
    // [defaults] fp8_nan_trace — the NaN birthplace instrumentation.
    //
    // This is what names the exact promoted linear a NaN is born in, plus the
    // per-op census inside each transformer block, the attention scan, and the
    // scales each GEMM actually consumed. It is the only reason the fp8
    // multilane NaN is diagnosable at all, and it is NOT free: the birthplace
    // flags alone are two whole-tensor reductions per promoted linear (630 of
    // them, ~28 forwards a job), on a path already measured launch-bound at 47%
    // mean GPU utilisation. Fine for a burrow being used as a reproducer,
    // wrong for one serving real traffic that does not need it.
    //
    // Off leaves the arming, the recorders and the report in place and simply
    // does not run them, so turning it back on is an INI edit and a restart
    // rather than a rebuild.
    bool fp8_nan_trace = false;
    // [defaults] fp8_nan_trace_amax — the per-layer output magnitude, on top of
    // fp8_nan_trace. A THIRD whole-tensor reduction per promoted linear, and
    // separate because it is the expensive half while answering the smaller
    // question: the birthplace flag already says the output went non-finite,
    // this only says how big it got on the way. Requires fp8_nan_trace.
    bool fp8_nan_trace_amax = false;
    // [defaults] video_model_sticky_jobs / video_model_sticky_ms — VIDEO MODEL
    // STICKINESS. H3 and LTX alternating on one card reload the ~12 GiB DiT
    // (~3 s) on every swap. Keep dispatching the warm model while same-model work
    // is queued; swap after this many jobs (primary cap) or _ms on one batch
    // (stall safety). sticky_jobs=0 disables.
    int video_model_sticky_jobs = 3;
    int video_model_sticky_ms   = 45000;
    int gpu_recovery_shutdown_seconds = 120; // bounded teardown before supervisor restart
    int gpu_recovery_probe_attempts = 3;     // failed offline probes before restart
    int gpu_recovery_execution_failures = 3; // consecutive library/launch failures per card
    int gpu_hang_seconds = 30;               // a card silent this long is taken offline (Gpu::start_pulse); 0 = not watched
    // Concurrent NVENC encode sessions. GeForce caps at 8; default 6 leaves room for
    // other processes. Runtime-configurable via the INI (never an env var).
    int nvenc_max_sessions      = 6;   // [defaults] nvenc_max_sessions
    // The retained sessions' geometry, held in VRAM on every video card for the life of the process: the
    // largest edge a video can be ENCODED at, either way round, no more. 4096x4096 took 634 MiB of the 5080's
    // budget on glucose, enough to keep large LTX videos off it (2026-11-23). LTX caps its long edge at
    // kLtxMaxSide (1920), but H3 caps only the area and encodes at the requested size, and the bot asks, for
    // a picture of a long shape, up to 12/11 of its largest preset's 1920 = 2094: 2112, the next multiple
    // of 64, holds every size the bot can send.
    int nvenc_max_width = 2112;
    int nvenc_max_height = 2112;
    // [defaults] nvenc_min_width / nvenc_min_height: the smallest video made. Below NVENC's own minimum the
    // encoder fails only after the whole render (a 112x168 video, prod 2026-12-16, rendered five times); the
    // owner's floor, 256x256, is above it and is refused when the job is taken. makefoxsrv refuses the same
    // floor at admission (FoxGenerate.MinimumVideoSide): raise both together.
    int nvenc_min_width = 256;
    int nvenc_min_height = 256;
    // [defaults] always_stream: components that stream their blocks REGARDLESS
    // of whether the checkpoint would fit resident, e.g. `always_stream = h3_dit`.
    // Honoured: h3_dit (videos over 5 s), ltx_dit, anima_dit, anima_vae, moss_dit,
    // sdxl_vae, sdxl_clip, and diffusion_qwen3 (one name for the Qwen3 text encoder
    // Anima, Z-Image and Flux2 share). Only LTX reads a card's resident_stages, which
    // there wins over ltx_dit; every other label forces streaming outright.
    //
    // Streaming is not only a fallback for models too big to fit. When a block's
    // H2D transfer is shorter than its compute, the prefetcher hides it
    // completely and streaming is strictly better: it removes the upfront weight
    // load and drops resident VRAM to a couple of blocks, which can let two
    // components coexist that would otherwise evict each other every generation.
    //
    // Measured for H3 on a 5090 (4 steps, 73 frames): 240 MiB/block at ~4.4 GB/s
    // = ~55 ms against ~95 ms of compute -- comfortably hidden -- while the
    // resident path pays 3793 ms of load per generation because the 15 GB text
    // encoder and the 12 GB DiT cannot both fit.
    //
    // The size heuristic still applies on top: a component listed here streams,
    // and one that is too big to fit streams anyway.
    std::set<std::string> always_stream;
    // [defaults] thermal_trace: path for the per-GPU thermal/power CSV trace.
    // Empty = disabled. Must be on disk: an Xid 79 node-condemn destroys RAM state.
    std::string thermal_trace;

    // [defaults] cuda_alloc_conf — settings string for libtorch's caching
    // allocator, applied once at startup via setAllocatorSettings (NOT an env
    // var; the env var is only honoured if the operator sets one, in which case
    // this is skipped). Tunable because the right value is workload-dependent:
    // max_split_size_mb suits many-blocks-of-one-size churn like tiled VAE, and
    // hurts the H3 DiT, which allocates several DISTINCT large sizes per block
    // and then cannot reuse a freed block of one size for another.
    //
    // NEVER put expandable_segments:True here — it backs allocations with the
    // CUDA VMM API and corrupts the pinned-host load path.
    // THE DEFAULT KEEPS THE SPLIT CAP, and that is deliberate — the two settings
    // are right for opposite allocation patterns, and the default has to suit
    // the fleet rather than one dev box:
    //
    //   many blocks of ONE size  -> cap ON. A freed block is never carved up, so
    //     the next same-sized request reuses it WHOLE. This is a production
    //     burrow: 12 GiB cards cycling 30+ SDXL UNets of similar size, plus tile
    //     loops. Without the cap an activation-sized allocation can split a
    //     freed ~2.5 GiB UNet block, and the next UNet load then cannot find
    //     2.5 GiB contiguous — an OOM with memory nominally free, on cards with
    //     no slack to absorb it.
    //
    //   a few DISTINCT large sizes -> cap OFF. The H3 DiT allocates fc1 ~2.5
    //     GiB, qkv ~1.9 GiB, rope 635 MiB and hidden 476 MiB per block, and with
    //     the cap none can reuse another's segment: measured reserved 30528 MiB
    //     against live 12174, driver-free down to 806 MiB, a 10 s clip at 99 s
    //     instead of 87.
    //
    // So the cap stays default-ON and a burrow that actually runs H3 turns it
    // off in its own INI. Do not "fix" this by flipping the default.
    std::string cuda_alloc_conf = "max_split_size_mb:512,expandable_segments:False";

    // [defaults] fb_allocator — whether foxburrow installs its own
    // c10::cuda::CUDAAllocator ahead of the stock caching allocator.
    //
    //   off     stock torch owns every byte. The pre-rewrite behaviour.
    //   shadow  installed, but EVERY vtable slot forwards to stock, so
    //           allocation behaviour is byte-for-byte unchanged. What it adds
    //           is visibility: per-lane allocation/free ordering, interior-vs-
    //           edge frees, what is still live at a stage boundary, and the
    //           cuDNN/cuBLAS workspace census. Those four measurements are what
    //           later steps size their bands from, and they cannot be taken
    //           from outside the allocator.
    //
    // The swap happens at process start, before the first device allocation --
    // a mid-run swap would strand allocations stock still believes it owns, so
    // reverting is a restart with this set to shadow rather than a live toggle.
    //
    // DEFAULTS TO own, NOT off. main() refuses to start on "off" -- it leaves
    // every card reporting SIZE_MAX free and the admission gate admitting
    // without bound -- and this is the value that fills in whenever the key is
    // absent, which includes an INI that predates it or was hand-trimmed for a
    // test box, not merely a missing file. Leaving the struct default at the
    // one value that cannot start turned "key not set" into a crash loop under
    // systemd. The default has to be a mode that works.
    std::string fb_allocator = "own";

    // [defaults] fb_simulate_poison_device — TEST HOOK ONLY (design doc
    // ABANDON_DEVICE_QUIESCE.md): at startup, marks this cuda ordinal's arena
    // as carrying quarantined bytes, so the poison→offline announcement path
    // (and later the quiesce sequence) can be exercised on healthy hardware.
    // -1 (default) = off. Never set in production.
    int fb_simulate_poison_device = -1;

    // [defaults] fb_arena_mib — bytes to carve per card when fb_allocator=own.
    //
    // In this step the arena serves Transient/Job/Workspace/Pool while WEIGHTS
    // STILL COME FROM STOCK, so the carve must NOT take the whole card: it
    // takes the scratch side and leaves the rest to stock for weights. Sized
    // from the shadow trace -- SDXL 1024^2 measured a 333 MiB denoise transient
    // peak and a 2,916 MiB VAE-decode peak -- with headroom for 1536^2 and up.
    // 0 = AUTO: a fraction of what the card has free at carve time.
    //
    // Auto is the default because the right number is card-dependent and
    // getting it wrong is not subtle. Carving a fixed 8192 MiB on an 11.6 GiB
    // 4070S left stock with ~3.5 GiB while SDXL's weights alone need 6.6 GiB,
    // and the first denoise died with "CUDA out of memory ... 15.19 MiB is
    // free". Until step 5 moves weights into the arena too, the arena's ceiling
    // is (card - weights), not (card).
    int fb_arena_mib = 0;

    // [defaults] fb_arena_pct — auto-size fraction of free-at-carve, percent.
    //
    // The arena now holds WEIGHTS as well as scratch, so it should take most of
    // the card: bytes left to stock are bytes we cannot place. At 30% (the
    // scratch-only figure) the arena stranded 3.3 GiB away from weights and
    // measurably doubled cold loads -- 12 UNet loads per 6-checkpoint cycle
    // against stock's 6 -- while adding 100 OOM throws stock did not have.
    //
    // Not 100%: some things live outside any torch allocator -- NVENC session
    // buffers, cuBLAS/cuDNN scratch for algorithms the prewarm did not touch.
    //
    // Used ONLY when the arena does not serve weights. When it does, the
    // reserve below replaces it, because what has to stay outside the arena is
    // roughly a constant per process and a percentage of it is not: 15% is
    // 1.9 GiB on a 12 GiB card and 7.2 GiB on a 48 GiB one, for the same
    // handful of allocations.
    // 30: the only carve that reads this is the SCRATCH-ONLY one (stock still
    // holds every checkpoint's weights there); 85 was the weights-serving figure
    // and starves stock -- the documented 24-job churn -> 24 failures.
    int fb_arena_pct = 30;

    // [defaults] fb_arena_reserve_mib — absolute bytes of the CARD left OUTSIDE the arena.
    //
    // arena = TOTAL - reserve, capped by what is actually free. An amount, not a fraction,
    // because the thing being reserved for does not scale with the card. Against TOTAL and
    // not against free, because the reserve has to cover every non-arena holder of this GPU —
    // the boot context, stock, NVENC, and any OTHER PROCESS. Measured against free it floated
    // with whoever booted first: on a 12 GiB card shared with Plex and ardensrv (~3.6 GiB), a
    // 7424 MiB reserve produced an 802 MiB arena instead of the intended 4.4 GiB.
    //
    // 256, because that is what the fleet has always run: it is
    // vram_safety_margin_mib, the margin the ledger held back from free_post,
    // and prod serves 2048x2048 on 12 GiB cards with it.
    //
    // This was 1024 for one session, chosen from an idle-card measurement (786
    // MiB held outside the arena after carving) without checking what the
    // number replaced. It cost 768 MiB, and because worker_generate_pixels
    // divides arena_total_vram() by the gate coefficient, those 768 MiB came
    // straight off the advertised pixel ceiling: 3.83 Mpx instead of 4.46, and
    // 2048x2048 -- 4.19 Mpx, a common and easy request -- started coming back
    // wont_fit on a card that had been serving it.
    //
    // The lesson is not about the value. A reserve is a number the rest of the
    // system divides, so raising it "for safety" silently withdraws capability
    // somewhere else; it is only safe to raise one alongside the ceiling it
    // feeds.
    // 512 with the TOTAL-based meaning (2026-09-03), which is the same real margin the fleet
    // has always run: it used to be measured against FREE, so the boot context (~200 MiB) sat
    // outside it and the true gap was ~455 MiB. Measured against total, 512 keeps that gap and
    // makes the number mean what an operator reads it to mean — "leave this many MiB of the
    // card to everything that is not the arena", including another process on the same GPU.
    int fb_arena_reserve_mib = 512;

    // [defaults] fb_arena_weights — let the arena serve WEIGHTS, not just
    // scratch. OFF by default, and the measurement is why.
    //
    // Serving weights from the arena is step 5, but it only pays off together
    // with steps 6-7, where the arena BECOMES the residency authority. On its
    // own it is strictly worse than either end state, because GpuLedger still
    // decides what to evict using stock's accounting -- and once weights come
    // from us, stock's numbers no longer describe the card. Eviction goes
    // blind and thrashes.
    //
    // Measured on the stress suite, 6-checkpoint cycle, cold UNet loads and
    // allocator OOM throws:
    //     stock only ................. 6 loads,   0 OOM
    //     arena scratch-only (step 4) . 12 loads, 100 OOM
    //     arena + weights (step 5) .... 16 loads, 165 OOM
    //
    // So the honest default WAS scratch-only until the ledger was replaced.
    // Step 6 arrived (2026-08-11): the Ledger owns residency, eviction runs
    // the market, placement is Ledger-hinted, and the fence makes
    // weights-from-stock structurally unservable on fully-carved cards
    // (run187: 32 MiB weights asks dying against a 9 MiB driver leg while
    // the carve held 7.2 GiB). Weights serve from the carve now — the flip
    // this flag existed to make.
    bool fb_arena_weights = true;

    // [defaults] fb_arena_slots — fixed per-layout weight SLOTS with
    // byte-identical refill. A 4,898 MiB UNet swap becomes a memcpy over live
    // bytes: no cudaMalloc, no cudaFree, no second copy resident while the
    // first is still referenced, and a captured CUDA graph survives because the
    // addresses do not move.
    //
    // This first shipped broken. A refill overwrites the previous tenant, but
    // GpuLedger owns residency and never saw an eviction, so it kept reporting
    // the displaced checkpoint as resident, skipped its next load, and ran the
    // job on the wrong weights -- a fully black render that was byte-identical
    // across runs, so an md5 comparison passed it. The fix is the slot-evict
    // hook in main: a displaced tenant is retired from the ledger at the moment
    // it is displaced, so the two views cannot drift.
    bool fb_arena_slots = true;
};

// Anima (Cosmos DiT) family tunables — INI [anima] section. Mirrors AnimaTuning in
// runtime_tuning.hpp, which main() populates from this after parse.
struct AnimaConfig {
    bool   sage            = true;     // SageAttention2++ self-attention
    bool   fused_kernels   = true;     // region kernels for the block's norm/modulate/RoPE chains
    int    fused_kernels_check = 0;    // diagnostic: compare this many kernel calls with the chains
    bool   fp8             = true;     // static-fp8 GEMM (no-LoRA hot path)
    bool   fp8_per_channel = false;    // per-output-channel weight scales (see AnimaTuning)
    bool   fp8_protect_ffn_down = true;// keep mlp.layer2 (FFN down-proj) in bf16
    double fp8_act_headroom = 8.0;     // padding on the frozen activation scale (see AnimaTuning)
    bool   fp8_dynamic_act = false;    // per-call activation amax instead (slower, same quality)
    int    fp8_calib_forwards = 1024;  // backstop only — anima_pipeline finalizes explicitly
    bool   cfg_interval    = true;     // guidance-interval CFG skip
    bool   fbcache         = false;    // First-Block-Cache block-skip. OFF (owner, 2026-12-14): see foxburrow.ini.example
    double fbcache_threshold = 0.15;   // FBCache relative-L1 skip threshold
    int    fbcache_warmup  = 4;        // always compute the first N steps
    int    fbcache_max_consec_skips = 2;  // cap consecutive skips
    int    fbcache_taylor_order = 1;   // TaylorSeer forecast order (0=freeze,1=linear,2=quad)
};

// SDXL family tunables — INI [sdxl] section. Mirrors SdxlTuning in runtime_tuning.hpp.
// fp8 is EXPERIMENTAL and off by default; see SdxlTuning for why.
struct SdxlConfig {
    bool fp8                  = false;  // promote UNet transformer linears to fp8 E4M3
    bool fp8_per_channel      = false;  // per-output-channel weight scales
    bool fp8_protect_ffn_down = true;   // keep ff.net.2 (FFN down-proj) in bf16
    double fp8_act_headroom   = 8.0;    // padding on the frozen activation scale
    bool fp8_dynamic_act      = false;  // per-call activation amax instead
    int  fp8_calib_forwards   = 64;     // forwards observed before auto-leaving calibration
    // fp8_kernels: "cublas" (default) or "handwritten" -- the hand-written GEMMs with the
    // block's residual adds and GEGLU in their epilogues (sdxl_fp8_gemm.hpp). Their choices
    // per card and shape come from fp8_kernel_table (a relative path is the INI's
    // neighbour). Handwritten also stores the GEGLU projection's rows interleaved, a
    // different promoted master (its own cache key).
    bool fp8_handwritten      = false;
    std::filesystem::path fp8_kernel_table;
    bool sage                 = false;  // self-attention on SageAttention2++ (SdxlTuning::sage_enabled)
    // fp8_conv: the ResBlocks' 3x3 convolutions in FP8 as well (SdxlTuning::fp8_conv).
    // Needs fp8 and fp8_kernels = handwritten (there is no cuBLAS form); off by default.
    bool fp8_conv             = false;
    // fp8_conv_format: "e4m3" (default) or "int8" -- the convolutions' operands as s8
    // (per-output-channel weights, per-tensor activations, exact s32 sums).
    bool fp8_conv_int8        = false;
    // fp8_conv_probe: a diagnostic -- every fp8 convolution also runs its fp16 path on the
    // same input and logs the difference and the activation's range (slow; tests only).
    bool fp8_conv_probe       = false;
    // linear_int8: the transformer linears whose inputs measured more accurate as s8 per
    // token than e4m3 per tensor (attn1 q/k/v and out, attn2 out, the GEGLU projection) run
    // as s8 x s8, summed exactly in s32 then scaled in fp32 (SdxlTuning::linear_int8). Needs
    // fp8 and fp8_kernels = handwritten; off by default. (Not for block-streamed UNets,
    // whose e4m3 weights are storage only.)
    bool linear_int8          = false;
};

// Measured kernel choice — INI [kernel_tuning] section (kernel_tuning.hpp).
// The SDXL UNet's linears use the zero-workspace cuBLASLt configuration chosen
// offline for this card model (`table`, a kernel_tuning.tsv made from
// production's sizes on an idle card). Off by default; a host turns it on in
// its INI. `measure` times unseen shapes during their jobs (and tunes
// convolutions), persisted to <dirs.cache>/kernel_tuning.tsv: off by default,
// since it held each new size's first job seconds.
struct KernelTuningConfig {
    bool enabled = false;
    bool measure = false;
    std::filesystem::path table;
};

// LoRA training — INI [training] section. Limits and targets only: nothing is
// reserved for training while no training job exists.
struct TrainingConfig {
    // Datasets and per-job outputs. Empty = <dirs.cache>/train.
    std::filesystem::path dir;
    // Optimizer steps per segment until a per-step time has been observed.
    // A segment also ends wherever a preview is due. Each segment builds its
    // captured steps anew (cuda_graph), so segments are long and commit as
    // they go (commit_seconds) rather than short.
    int segment_steps = 200;
    // Target wall time of one segment. A running stage is reaped after
    // max(5 x its observed p95, 1800 s), so this stays well below that floor.
    int segment_target_seconds = 300;
    // Inside a segment the trained state is committed (to the host master and
    // to disk) whenever this many seconds have passed since the last commit,
    // so a burrow that stops loses at most about this much of a long segment.
    int commit_seconds = 60;
    int max_images = 1000;
    int dataset_max_mib = 4096;
    // A dataset or job directory that was never released (a restart, a result
    // never acknowledged, a failure never resumed) is removed after this.
    int retention_hours = 72;
    // Diagnostic: compare this many backward-kernel calls at the start of
    // every training job with autograd over the operators they replace
    // ([train-kernel-check] lines). 0 = off.
    int kernel_check = 0;
    // Diagnostic: before the first training segment after a start, run the
    // kernels no training path calls yet (RMSNorm and SwiGLU backward, the
    // upsample backward) against autograd, and the narrow RMSNorm forward
    // against the wide one bit for bit ([train-kernel-selftest] lines).
    bool kernel_selftest = false;
    // A training step's group norms (forward and backward) as one cooperative
    // launch each instead of three launches. Same bits. Off: measured, see
    // LORA-TRAINING-TODO.md 8.1.62.
    bool group_norm_cooperative = false;
    // A plain low-rank adapter's two small GEMMs as one owned tensor-core
    // kernel in each direction, and its factor gradients written by the
    // library straight into the flat gradient (K-8): six launches an adapter
    // instead of nine. Off = the library's GEMMs throughout.
    bool adapter_kernel = false;
    // An SDXL training step's transformer residuals fused into the LayerNorm
    // after them, and their backward into one kernel (K-5): 1-2% of the
    // step. Off = the residual as its own operator. Anima's block always
    // keeps it separate (measured slower fused, cosmos_dit.cpp).
    bool fused_residual = true;
    bool optimizer_kernel = true;      // the fused optimizer update; off = stock operators
    int optimizer_check = 0;               // compare this many fused updates with the operator form
    bool step_digest = false;              // log a digest of every step's prediction and gradients
    // One optimizer step per batch shape captured as a CUDA graph and
    // replayed, as plan alternatives beside the operator-by-operator step.
    // Measured 2026-10-09 on an RTX 5090 under production traffic, SDXL LoRA
    // at 1024 in three buckets: 139-144 ms/step against 157 without graphs
    // (115-117 on a quiet card, 2026-10-07; the "157-250" once quoted here
    // for the uncaptured step was the arena's pool leak, f18f1194, not the
    // step). Nothing for Anima (254-258 against 252), whose step is bound by
    // the card.
    //
    // A segment's graphs share one pool with everything else it puts on the
    // card, so the alternative costs what the uncaptured one costs. A graph
    // lives for one segment and is destroyed on the stage's thread before the
    // stage returns (graphs left to deferred retirement starved the driver on
    // 2026-10-06); its driver memory is claimed as the plan's external bytes;
    // and a card stops building graphs after cuda_graph_lifetime of them,
    // because the driver does not give back all of a destroyed graph's
    // memory. Off: only the operator-by-operator alternatives are offered.
    bool cuda_graph = true;
    // How many batch shapes of one segment get a captured graph (the shapes
    // with the most steps in it; the rest run operator by operator). Each
    // adds its graph's fixed inputs and driver memory.
    int cuda_graph_shapes = 3;
    // Step graphs one card may build between burrow restarts. A destroyed
    // graph can leave driver memory behind: 0.55 MiB a graph in the first
    // measurement (128 graphs, 2026-10-07), and over a day of jobs since
    // (2026-10-08, the driver's free memory less the arena's headroom at the
    // end of every captured segment) between nothing and 0.17 MiB for SDXL's
    // and 0.19-0.33 MiB for Anima's. The default is then at most about
    // 80 MiB of a card, and some forty jobs: a job of a kind this burrow has
    // not timed builds about 27, every later one of that kind 6. A card that
    // reaches it runs SDXL steps about 11 % slower (see cuda_graph).
    int cuda_graph_lifetime = 256;
    // Driver memory set aside for a step graph whose size this process has
    // not measured yet (MiB). An instantiated graph holds driver memory
    // outside the arena; a segment's plan declares it as external bytes, from
    // the measured figure once a graph of that request and shape has been
    // built here, and from this until then. A graph that turns out larger
    // than could be funded is destroyed at once and its step runs eagerly.
    // Measured 2026-10-07 on an RTX 5090: 52 MiB for an SDXL step of 19,939
    // nodes.
    int cuda_graph_unmeasured_mib = 128;
    // Diagnostic: offer one segment plan alternative only, to measure it:
    // "whole", "checkpoint" (every block), "checkpoint2" or "checkpoint4"
    // (every second or fourth block), "checkpoint3of4" (three of every
    // four), each optionally followed by "+graph".
    std::string plan_only;
    // Diagnostic: log the block sizes of each segment's workspace pool, from
    // the plan's replay and from the stage ([train-pool] lines).
    bool pool_trace = false;
    int pool_trace_mib = 96;               // with pool_trace: log the call stack of pool growths this large
};

struct MinimaxH3Config_ {
    // [minimax_h3] text_encoder — FILENAME (not a path) inside <models>/minimax_h3/
    // text_encoders/. The encoder was hardcoded, so swapping it meant renaming a
    // file and losing which build was actually running.
    //
    // Any Qwen3-VL-32B H3 conditioning encoder the loader can read works: it
    // reports what it found ("N NVFP4 weight-only, N plain, N AWQ pre-scales"),
    // and a build with no AWQ pre-scales simply reports 0 for them rather than
    // mis-scaling. A TAIL-ONLY file (layers 50-63) is NOT a valid encoder here --
    // it has no tokenizer, embedding or vision tower.
    std::string text_encoder = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors";

    // [minimax_h3] dit — FILENAME (not a path) inside <models>/minimax_h3/.
    //
    std::string dit = "minimax_h3_fl2va_pruned_w4a8_mixed.safetensors";

    // [minimax_h3] sage — SageAttention2++ (INT8-QK/FP8-PV) for the DiT's packed
    // self-attention. This is the single largest lever in the H3 denoise: the
    // stream is ONE unmasked block of ~42k tokens ([text|cond|audio|video]), so
    // attention is quadratic and dominates. At 768²/3s the attn core is ~5.2e13
    // FLOP/block against ~3.3e13 for every linear in that block combined -- and
    // the linears already run NVFP4 W4A4 tensor cores while attention was left on
    // bf16 SDPA, so its share of WALL CLOCK is larger still than its share of
    // FLOPs. head_dim is 128, which is exactly what the kernel wants.
    //
    // Requires sm_89+ (see sage_fp8_supported); on older cards the call falls
    // back to SDPA rather than faulting the context.
    bool sage = true;
    // [minimax_h3] sage3 -- SageAttention3 FP4 attention (Blackwell only) for
    // the NON-edge denoise steps; first/last steps stay on the int8 path per
    // the authors' lossless-hybrid recipe. Default off until frame-validated.
    bool sage3 = false;

    // [minimax_h3] vdn -- Video DeltaNet hybrid attention (OpenVDN/vdn-minimax-h3,
    // see h3_vdn.hpp). Every DiT block's softmax attention is restricted to a
    // chunk-aligned frame window (text/cond/audio and the two anchor frames stay
    // dense) and a frame-wise linear-attention branch summarises everything
    // outside it. The released 50-step checkpoint's branch weights (4.3 GB bf16)
    // and its rank-64 default LoRA load from <models>/minimax_h3/<vdn_dir>/
    // {linear_branch, adapters/default}. The gain grows with clip length:
    // softmax cost per video query stops scaling with frames. Default OFF; this
    // is a different model, not a kernel swap, and must be frame-validated.
    bool        vdn     = false;
    std::string vdn_dir = "vdn/stage-b-step-2000";
    // [minimax_h3] vdn_fp8_out / vdn_split_window — see runtime_tuning.hpp.
    bool vdn_fp8_out      = true;
    bool vdn_split_window = true;
    // [minimax_h3] vdn_fused_window — the block-sparse sage kernel for the
    // window softmax (quantise once, visit only window blocks). false = the
    // eager split/chunked forms above (A/B only).
    bool vdn_fused_window = true;
    // [minimax_h3] vdn_min_frames — latent-frame threshold below which the
    // dense path runs even with vdn = true (0 = always hybrid).
    int  vdn_min_frames   = 0;

    // [minimax_h3] veda_models -- the H3 models whose requests run Veda
    // learned sparse attention (veda-sparse/Veda-on-ComfyUI; see h3_veda.hpp),
    // by model name as a request names it, comma separated. A distilled
    // predictor picks, per DiT block and head, the key tiles of the video each
    // query tile attends, and attention runs over those only. It is an
    // attention override, not a weight patch: the DiT, its LoRAs and every
    // other setting are untouched.
    //
    // THE MODEL DECIDES, NOTHING ELSE (owner, 2026-10-12): a request for a
    // listed model runs sparse at every size, a request for any other model
    // runs exactly as before. There is no size threshold. Selection and
    // gathering cost a fixed share that dense attention does not pay, so a
    // listed model is slower than dense on small clips (measured on the 5090
    // against FP4 attention: slower at 10.6k video tokens, 704x416 5 s; 1.2x
    // faster at 20.6k, 704x416 10 s; 2.2x at 37.3k, 1344x768 5 s); what sizes
    // a Veda model is offered at is the bot's business.
    // Empty = Veda nowhere. The predictor loads from
    // <models>/minimax_h3/<veda_predictor>; the released one is trained at
    // 1344x768-class sizes only.
    std::vector<std::string> veda_models;
    std::string veda_predictor = "veda/minimax_h3_t2va_veda_8nfe_600step_preview_fp8.safetensors";

    // [minimax_h3] upscaler / refine_steps / refine_sigma -- the two-pass path
    // (h3_latent_upscaler.hpp). A two-pass request is sampled in full at half
    // the width and height, its clean video latent is doubled by the upscaler
    // at <models>/minimax_h3/<upscaler>, noise is mixed back in at
    // refine_sigma, and the same DiT finishes it at full size in refine_steps
    // steps with the first pass's sound kept as it is. It is the only way to a
    // size above the single-pass area (768x1344), and the fast way to one near
    // it. The request may give its own refine_steps and refine_sigma.
    // refine_sigma is high because H3's schedule is (shift 12): the upscaler's
    // own recipe, "8 steps at denoise 0.45", starts at sigma 0.90 there.
    // Measured on glucose 2026-10-13 at 1344x768: 0.4 left the picture soft
    // (the resize showing through), 0.9 redraws the detail; 8 steps a little
    // crisper than 4, at about 6 s a step.
    std::string upscaler = "upscaler/h3_clean_latent_upscaler_film_epoch200.safetensors";
    int    refine_steps = 8;
    double refine_sigma = 0.9;
    // [minimax_h3] two_pass_above_pixels -- a request that names no pass count
    // renders in two passes above this many output pixels. Owner 2026-10-16:
    // MEDIUM (about 1.03 MP) two-pass, SMALL (about 0.29 MP) never; a 10 s
    // MEDIUM clip took 311 s one-pass. Above the single-pass area (768x1344)
    // every request is two-pass whatever this says.
    double two_pass_above_pixels = 768.0 * 1024.0;

    // [minimax_h3] fbcache — First-Block-Cache step skipping for the DiT.
    //
    // Worth more here than anywhere else because of the SHAPE of H3's ladder.
    // At shift 12 the schedule is violently top-heavy: at 20 steps the first ten
    // move sigma 1.0 -> 0.923, i.e. 7.7% of the trajectory for half the compute,
    // while the last five cover 0.80 -> 0. Those early steps barely change the
    // latent, which is exactly the condition block 0's residual detects -- so the
    // flat region skips itself without anyone hand-tuning a ladder.
    //
    // DEFAULT OFF. This is the one knob here that trades accuracy for speed:
    // skipped steps reuse (or Taylor-extrapolate) the blocks-1..N-1 residual.
    // Two H3-specific risks, both bounded by warmup/max_consec_skips rather than
    // eliminated: extrapolation can overshoot on a flow-match velocity field and
    // push the final latent past the VAE's clamp (the clipping that reads as
    // noise), and audio rides in the same packed stream -- ~2*audio_t rows
    // against ~42k video tokens -- so it gets essentially no vote in a skip
    // decision made on residual norm. Turn it on deliberately and look at a clip.
    // [minimax_h3] stream_text_encoder — stream the 50 decoder layers instead of
    // landing all ~15.5 GiB at once.
    //
    // The win is NOT the encoder's own stage. That is transfer-bound either way
    // (15.5 GiB at ~4.0 GB/s over this box's Gen3 x16), and streaming only hides
    // the ~0.64 s of actual encode behind the copy. The win is what the smaller
    // footprint STOPS: load_text() currently has to unload_dit() + unload_vvae()
    // to make room, so every job pays LOAD_DIT (~3.4 s) and LOAD_VAE (~1.3 s)
    // again afterwards. Streamed, the DiT and VAEs stay resident across jobs --
    // 11.9 + 5.2 GiB of weights plus ~8 GiB of denoise activations sits inside a
    // 31 GiB card with room to spare.
    // [minimax_h3] text_cache_entries — exact-match prompt-embedding cache.
    // Re-rolling a seed or comparing sampler settings re-encodes conditioning
    // that cannot have changed; for H3 that costs the 0.64 s encode AND the
    // 3.9 s encoder load in front of it, since the encoder is hard-released
    // after every job. Entries are host-side (~4 MiB each) and keyed on the
    // encoder's content tag, so swapping text_encoder invalidates them. 0 off.
    int    text_cache_entries       = 16;
    bool   stream_text_encoder      = false;
    int    text_prefetch_depth      = 2;

    // [minimax_h3] attn_profile — measure how much attention mass SVG-style
    // spatial/temporal masks would capture, per head. Diagnostic only; changes
    // no arithmetic. Profiles one block per step (attn_profile_block) because
    // it computes real softmax weights, which is not free.
    bool   attn_profile             = false;
    int    attn_profile_block       = 25;   // mid-stack: not the outlier ends

    // [minimax_h3] attn_window — SIMULATE sliding-window sparse attention with a
    // half-width of this many frames. 0 = off (dense, normal operation).
    //
    // Exact, and SLOWER than dense: it walks query frames and slices K/V rather
    // than skipping tiles in registers. Its purpose is to answer whether the
    // sparsity a block-sparse kernel would exploit costs visible quality, BEFORE
    // that kernel is written. Judge a real clip at the window you would ship.
    int    attn_window              = 0;

    bool   fbcache                  = false;
    double fbcache_threshold        = 0.15;
    int    fbcache_warmup           = 4;
    int    fbcache_max_consec_skips = 2;
    int    fbcache_taylor_order     = 1;
};

// [ltx] — LTX-2.3 (video) family tunables.
// [moss] — MOSS-Image family settings (files inside [dirs] moss).
struct MossConfig {
    // W4A8 on every card (owner, 2026-11-23): the INT8 encoder's images at
    // 3.7 GB on the card instead of 6.6.
    std::string text_encoder = "qwen3.5_9b_w4a8_gptq.safetensors";
    std::string vae = "flux2-vae.safetensors";
    std::string tokenizer = "tokenizer/tokenizer.json";
    // The run-time data-space DMD variants (<stem><distill_suffix>): off unless
    // set. Distilled models ship baked instead (tools/moss_bake_lora.py).
    std::string distill_dir;
    std::string distill_suffix = "8step";
    // The edit adapter (a LoRA that teaches the DiT to read reference pictures):
    // a file inside [dirs] moss, or an absolute path. Empty: this burrow takes
    // no MOSS reference pictures.
    std::string edit_adapter;
    // The layout that adapter was trained with: "text_start" (Moss-Image-Edit)
    // or "image_frame" (ai-toolkit's edit training).
    std::string edit_layout = "text_start";
    std::vector<int> uncond_skip_layers{22};
    // The same for a request with reference pictures (an edit). Empty: the
    // block skip sharpens texture, and on an edit it paints mottle into the
    // flat areas the picture should keep (measured 2026-11-28).
    std::vector<int> edit_uncond_skip_layers;
    double cfg_interval_low = 0.0, cfg_interval_high = 1.0;
    bool sage = true;
    // [moss] fbcache* -- First-Block-Cache step skipping (fbcache.hpp), the
    // mechanism Anima, LTX and H3 use. OFF unless set: it changes the output.
    bool   fbcache                  = false;
    double fbcache_threshold        = 0.15;
    int    fbcache_warmup           = 4;
    int    fbcache_max_consec_skips = 2;
    int    fbcache_taylor_order     = 1;
    // [moss-full-precision]: each INT8 DiT file's full-precision source, the
    // weights a LoRA stack is merged into before the result is quantised once
    // (MossFullPrecision). Keyed by the DiT's file name in [dirs] moss.
    struct FullPrecision {
        std::string weights;                                // the bf16 file
        std::vector<std::pair<std::string, float>> loras;   // merged into it first (an 8-step file's DMD)
    };
    std::map<std::string, FullPrecision> full_precision;
};

struct LtxConfig {
    // Capture the resident DiT step into a CUDA graph and replay it each sampler
    // step, cutting per-step kernel-launch overhead. Self-verifying (diffed
    // against eager on first replay; disables itself on mismatch/capture failure)
    // so it is safe to leave on. Applies only to the RESIDENT path (a streaming
    // DiT stays eager). Default off. See LtxDiTImpl::forward_av_graphed.
    bool cuda_graph = false;

    // [ltx] sage — SageAttention2++ (INT8-QK / FP8-PV) for the DiT's video
    // SELF-attention. head_dim is 128, unmasked, and the video stream against
    // itself is the long quadratic half of the block, so this is where the
    // kernel pays. Cross-attention keeps bf16 SDPA: its kv is short text and it
    // is quality-sensitive, the same split Anima draws.
    //
    // Requires sm_89+; sage_attn_fp8 falls back to SDPA internally on older
    // cards rather than faulting the context.
    bool sage = true;

    // [ltx] LTXVScheduler parameters — the ladder is generated from these, and
    // the right values depend on WHICH checkpoint is loaded:
    //
    //   distilled 1.1  base_shift 0.95  max_shift 2.05  terminal 0.10
    //   Sulphur-2 dev  base_shift 0.80  max_shift 2.72  terminal 0.00
    //     (from workflows/"ltx23_i2v base.json": LTXVScheduler [50, 2.72, 0.8,
    //      True, 0], where the widget order is steps, max_shift, base_shift,
    //      stretch, terminal)
    //
    // These were hardcoded to the distilled values, which silently gave the
    // dev checkpoint the wrong ladder. There is no per-model config for LTX
    // yet, so a burrow running the dev model sets these in its own INI and
    // reverts them to switch back. The 8-step manual distilled ladder is
    // unaffected: it bypasses this formula entirely.
    // [ltx] eta — ancestral noise re-injected per step. 0.0 is the distilled
    // checkpoint's workflow (SamplerEulerAncestral [eta=0], deterministic Euler);
    // the dev checkpoint uses plain euler_ancestral at ComfyUI's default eta=1,
    // and running it at 0 silently removes noise the model was trained to expect.
    double eta = 0.0;
    // [ltx] audio — DEBUG toggle: skips the audio DENOISE only; the audio
    // connector and audio VAE still run (their outputs are then undenoised).
    // Not a production knob. Default on.
    bool audio = true;

    double sched_base_shift = 0.95;
    double sched_max_shift  = 2.05;
    double sched_terminal   = 0.10;
    bool   sched_stretch    = true;

    // [ltx] upsampler -- the 2x spatial latent upsampler of the two-stage path
    // (ltx_latent_upsampler.hpp), relative to the ltx model directory. A
    // two-stage request is sampled at half the width and height, its latent is
    // doubled by this model, and three more steps finish it at full size
    // (Lightricks' two-stage blueprint).
    std::string upsampler = "ltx-2.3-spatial-upscaler-x2-1.1.safetensors";

    // [ltx] fbcache — First-Block-Cache step skipping for the NON-distilled
    // schedule (the pipeline additionally requires steps > 12, so the 8-step
    // distilled ladder never installs a cache regardless). Same knobs as
    // [minimax_h3]. NOTE: threshold 0.15 was tuned on 20-24-step schedules;
    // on a 50-step dev ladder the per-step rel sits at 0.03-0.07 and 0.15
    // skips 60% of the run — retune (~0.04) before enabling at high steps.
    bool   fbcache                  = true;
    double fbcache_threshold        = 0.15;
    int    fbcache_warmup           = 4;
    int    fbcache_max_consec_skips = 2;
    int    fbcache_taylor_order     = 1;
};

// Scheduler weights — INI knobs surfacing the Scheduler scoring
// formula's coefficients (per ARCHITECTURE.md §4 + COMPONENTS.md §K).
// `[scheduler]` section of foxburrow.ini. (The legacy Σweight scoring knobs are
// gone — placement is now the value()-argmax signed-ms ranker; §7.10.3.)
struct SchedulerConfig {
    // Diagnostic (the plan-paths test, tools/testset/plan_paths): when set,
    // every plan build that traces anything writes its whole trace into this
    // directory -- each operator with its inputs' and outputs' shapes, each
    // allocation's bytes and each free -- one file a build. Empty: off. It
    // makes every trace slower and the files are large; never set on a
    // burrow serving users.
    std::string plan_trace_dir;
    // Terminal jobs (Done/Failed/Cancelled) and their Stages stay resident
    // in the WorkQueue for this long after completion so late /jobs/<id>
    // result polls still resolve; afterwards the SchedulerDriver reaper
    // reclaims the Job, its Stage bookkeeping, and its StageBus slots.
    // 0 disables reaping (NOT recommended — the maps then grow unbounded).
    // Five minutes: a result nobody has collected is kept that long, which
    // covers the four minutes the bot holds a video for a burrow it cannot
    // reach before it gives the job to another (it was two minutes, less
    // than that wait).
    int metadata_ttl_seconds = 300;

    // Wall-clock watchdog for jobs wedged in Assigned/Running. A stage that
    // hangs without throwing (a stalled CUDA op, or a consumer parked in
    // StageBus::take() because a sibling stage was reaped) never reaches the
    // finalize stage that emits the job terminal — so the job's admitted
    // main_lane slot leaks for the life of the process and makefoxsrv waits
    // forever ("stuck Maltose 0%"). When a job has been non-terminal for this
    // long, the SchedulerDriver force-fails it (publishes JobFailed → releases
    // the lane + tells the bot to re-queue) and clear_stages() its DAG so any
    // runner parked in take() wakes and unwinds. Must comfortably exceed the
    // slowest legitimate single job (hires+Enhance on the smallest card).
    // 0 disables the watchdog (NOT recommended).
    int job_stall_deadline_seconds = 300;

    // Bounded PARALLEL CPU LoRA-bake lane width (daemon-global, NOT per-card): at most this many host
    // bakes run concurrently on the off-GPU bake pool; the rest wait. Derives the per-bake thread budget
    // floor(cores/N). 0 → treated as 1 (never deadlock LoRA jobs). The burrow advertises (limit −
    // in-flight − queued) as the "cpu_bake" slot lane so the bot won't over-send bake-needing jobs.
    int cpu_bake_slots = 2;

    // Where SDXL and Anima LoRA stacks are merged: "gpu" (default) merges into
    // the resident components on the card that loads them, declared as that
    // load's transient; "cpu" bakes a host copy on the cpu_bake lane first.
    std::string bake_backend = "gpu";

    // Bounded PARALLEL CPU clean-checkpoint disk-load lane width (daemon-global): at most this many cold
    // checkpoint disk reads run concurrently off-GPU; the rest wait. Symmetric to cpu_bake_slots. A WARM
    // checkpoint hits the cache instantly and barely holds a slot; only genuinely-cold disk loads queue
    // here. Advertised as the "cpu_load" slot lane (free = limit − in-flight). 0 → treated as 1.
    int cpu_load_slots = 2;

    // CLAIM-TIME HOST-CACHE GATE (bot-authored cache map + hints, 2026-09-03).
    //
    // cold_claim_refuse: honour a claim's `cold_ok=false` (the new bot sends it for SDXL jobs while
    // it holds the job in its own queue waiting for a warm burrow): a claim whose checkpoint is not
    // in host RAM is REFUSED with `claim_error code=cold_model retry_after_ms=<measured ETA>` and the
    // read is kicked in the background — nothing accepted, no slot, no accept pin, no fence commit.
    // A claim without cold_ok (an older bot) is accepted and prepped exactly as before, so this key
    // is safe to leave on under any bot. false = always accept (the legacy accept-then-prep path).
    bool cold_claim_refuse = true;
    // There is NO host-full switch (owner ruling 2026-09-03). A burrow always accepts a claim it is
    // structurally capable of; when the host pool is full it evicts in the bot's cache-map order
    // (HostWarmer::wanted_rank) and over-budgets by at most the accepted job's own bag. The bot
    // steers demand with its map and its dispatch, never by being refused.

    // BURROW-LEVEL claim-ahead overprovision — a FLAT per-burrow buffer, NOT per-GPU. This is the extra
    // number of jobs the bot may hold in-flight on this burrow beyond its idle GPUs, so a card never sits
    // idle waiting for the dispatch round-trip to deliver its next job. It is advertised as the
    // "main_lane" lane's ovp_resident (the single honest GPU-pool lane; the per-capability lanes all share
    // the SAME physical cards, so they must never be summed) and the bot caps total in-flight at
    // (gpu_count + overprovision_slots). Default 2. Cold (model-not-resident) jobs get 0 of this buffer so
    // a cold checkpoint is never queued behind a multi-second PCIe reload (preserves the no-thrash
    // eviction design). Set to 0 to disable claim-ahead entirely (idle-GPUs-only dispatch).
    int overprovision_slots = 2;

    // §S.3.1 use predicted_free_ms (real per-GPU remaining = expected op runtime − ms run) for
    // busy-card pricing in value(), instead of the flat 1500 ms guess. DEFAULT FALSE; its benefit
    // (and the look-ahead deferral built on it) is measured on the 8-10 GPU / 8-12 GB fleet.
    bool use_predicted_free_ms = false;

    // §S.3.1 imminent_free look-ahead window (ms, 0 = OFF). When >0, a stage whose best FREE card would
    // evict-to-load its model defers if a BUSY card holds that model and predicted_free_ms < this window
    // — waiting for the warm card instead of evicting. Needs use_predicted_free_ms data; tuned on the fleet.

    // SLA force budgets: the accrued queue-wait (ms) at which a premium/free job forces placement,
    // overriding the burrow's GPU-load optimisation. This is the starvation-freedom ceiling — "no premium
    // waits > 2 min, no free > 5 min" by default. Applied to the urgency broker once at startup
    // (Broker::set_urgency_budgets, which re-derives the ramp). 0 leaves the compiled default in place.
    double urgency_premium_budget_ms = 120000.0;   // 2 min
    double urgency_free_budget_ms    = 300000.0;   // 5 min
};

// DESCRIPTIVE ONLY — this does NOT route anything.
//
// The comment here used to promise endpoint-aware routing ("aux won't be picked
// for /generate unless no primary has capacity"). No code implements that: the
// scheduler's candidate loop never consults the role, and grep finds no reader
// outside the parse and the status echo. An operator who set `role = aux`
// expecting their small card to stay off /generate got no such behaviour.
//
// Deliberately NOT implemented rather than documented away in the other
// direction: a role filter in the placement loop is untested policy that would
// need its own fallback tier for the case where the only card that FITS a stage
// is an Aux one — common on a two-card box — and it would have to interact
// correctly with the fit gate and the deferred-vs-structural reject
// distinction. Getting that wrong terminalizes jobs. Per-card execution policy
// already has real, enforced expressions: allow_ops/deny_ops, deny_stages and
// deny_capabilities.
//
//   primary / aux / mixed — a LABEL, surfaced on /status for operators. mixed
//                           is the default when role is unset.
enum class GpuRole { Primary, Aux, Mixed };

struct GpuConfig {
    std::string uuid;                       // canonical "GPU-1a2b..." form
    std::string name;                       // human label (display only)
    bool enabled = true;
    GpuRole role = GpuRole::Mixed;
    // Model stems (e.g. "RealESRGAN_x2plus", "RMBG-2.0", "JTP_PILOT2") that
    // should NEVER be evicted from this card. SdxlComponentOwner + the caches
    // honor this in their eviction loops. Pinned models are also eager-loaded
    // at dispatcher startup (across upscaler/tagger/bgremover caches), so
    // the first request after boot pays no load cost.
    std::set<std::string> pinned_models;
    // Models to eager-load at startup but allow the LRU to evict under VRAM
    // pressure. Same union of cache kinds as pinned_models. Use this for
    // commonly-used auxiliaries that should be warm but can step aside when a
    // bigger pipeline (e.g. SDXL hires-fix) needs the VRAM.
    std::set<std::string> preload_models;
    // Operator-level allow/deny gates (foxburrow.ini: allow_ops, deny_ops).
    // Empty allow_ops = allow all. deny_ops is always applied. Group names
    // (e.g. "generate", "upscale") are expanded at load time so these sets
    // hold flat op tags only. Combined gate: op O passes iff
    //   (allow_ops empty || O in allow_ops) && (O not in deny_ops)
    std::set<std::string> allow_ops;
    std::set<std::string> deny_ops;
    // Stage-level deny gate (foxburrow.ini: deny_stages). Matches a stage's RAW
    // op_tag (e.g. "wan_dit_sample") BEFORE canonical_gate_op collapses it to a
    // leaf op, which is the whole point: canonicalisation deliberately maps every
    // family's denoise onto "unet_sample", so deny_ops cannot express "this card
    // may not run Wan's DiT" without also disabling SDXL and Anima on it.
    //
    // Use it to keep one oversized stage off a card while still letting that card
    // help with the rest of the same family's DAG — e.g. a 12 GiB card that should
    // not host the 10 GiB video DiT but is perfectly able to run the text encode,
    // the VAE stages and the NVENC stage. Unknown tags are NOT an error here (a
    // stage tag is not a fixed vocabulary the way leaf ops are).
    std::set<std::string> deny_stages;
    // Stages this card runs only with their model's weights RESIDENT
    // (foxburrow.ini: resident_stages, raw stage op_tags like deny_stages). A
    // stage that would have to stream its weights block by block to fit here
    // is not offered that way, so a request too large for the card resident
    // goes to a card that holds it. For a card on a slow bus, where streamed
    // weights cross it on every step: `resident_stages = ltx_dit_sample`.
    // Honoured by the stages that plan a streamed alternative (ltx_dit_sample).
    std::set<std::string> resident_stages;
    // Stages this card may STREAM only when that is clearly the best decision
    // (foxburrow.ini: stream_when_best, raw stage op_tags). Their streamed plans
    // are offered and make the card structurally able to run them, but
    // placement and the claim use one only when stream_clearly_best (scheduler
    // .hpp) says so: no waiting work can run only on this card, and every card
    // that could run the stage is busy for clearly longer than the stream
    // takes. For glucose's 5080 (owner, 2026-10-16): `stream_when_best =
    // ltx_dit_sample`. A tag in both this and resident_stages is an error.
    std::set<std::string> stream_when_best;
    // Advisory tie preferences; these never grant or revoke eligibility.
    std::set<std::string> prefer_stages;
    std::set<std::string> prefer_engines;
    std::set<std::string> prefer_models;
    // Model-level allow/deny gates (foxburrow.ini: allow_models, deny_models).
    // Same logic as ops. Listing a checkpoint label matches the label AND
    // all of its <label>.<subkind> sub-components (clip_l, clip_g, unet,
    // vae). Group names (e.g. "upscalers", "loras") are expanded at
    // config-finalize time, after the model registry has discovered the
    // on-disk corpus.
    std::set<std::string> allow_models;
    std::set<std::string> deny_models;
    // The UN-EXPANDED tokens exactly as the INI spelled them, captured by the
    // first finalize_gpu_model_gates() call. Expansion is destructive — it
    // replaces a group token with its members — so re-expanding from the
    // already-expanded set can only ever lose the alias. Every finalize
    // re-expands from these instead, which is what lets the gates be refreshed
    // when the registry finishes hashing (on a cold box EVERY entry is Pending
    // when the first finalize runs, so every group expanded to nothing) and
    // again whenever a model is hot-dropped in or removed.
    // `models_raw_captured` distinguishes "not captured yet" from "the operator
    // configured no gates at all", which an empty set alone cannot.
    std::set<std::string> allow_models_raw;
    std::set<std::string> deny_models_raw;
    bool                  models_raw_captured = false;
    // Hard-deny list at the capability level (e.g. "flux2", "flux2_hires").
    // Subtracted from capabilities_derived in compute_derived_caps. Use
    // this when allow_ops/deny_ops can't cleanly isolate a family — Flux2
    // and Z-Image share the same op-set as SDXL ("clip_l_encode",
    // "unet_sample", "vae_decode"), so the only way to keep SDXL on a
    // card while denying Flux2 is via this set.
    CapabilitySet deny_capabilities;
    // Opt-in capabilities: ones a card has ONLY when listed here, never by
    // derivation from its ops. Training is the case (sdxl_train, anima_train):
    // not every card trains, and not every card trains every model family.
    CapabilitySet allow_capabilities;
    // Derived from allow_ops/deny_ops after parsing: what the card may do, as
    // capabilities (SDXL, SDXL's hires pass, upscale, tag, bgremove, ...).
    // Computed in compute_derived_caps() immediately after expand_op_gates().
    // Ordered by the capabilities' words, as it is written to the wire.
    CapabilitySet capabilities_derived;

    // The OP-DERIVED capability set, captured before finalize_gpu_model_gates
    // starts subtracting model-availability from it.
    //
    // That subtraction is destructive and finalize runs REPEATEDLY -- once at
    // startup and again on every registry settle. Without a pristine copy the
    // first call decides forever: a finalize that lands while the registry is
    // still scanning sees no H3 DiT, erases "h3", and the later call that could
    // put it back has nothing left to restore from. On a card whose
    // deny_capabilities removes everything else that leaves caps={} and the
    // burrow silently advertises no lanes at all.
    //
    // Same shape, and same reason, as models_raw_captured above.
    CapabilitySet capabilities_op_derived;
    bool                  caps_raw_captured = false;

    // Per-card overrides — std::nullopt = inherit from [defaults]
    std::optional<int> vae_tile_batch;
    std::optional<int> batch_window_ms;
    std::optional<int> batch_max;
    // Per-card `max_parallel = ltx:1, anima:2`. MERGED over [defaults] rather
    // than replacing it, so a card can cap one extra type without restating the
    // fleet-wide ones. An unlisted type stays uncapped (= parallel_stages).
    std::map<std::string, int> max_parallel;
    std::optional<int> upscale_tile_batch;
    std::optional<int> text_embed_batch_tokens;
    std::optional<int> cudnn_workspace_mib;
    std::optional<int> max_input_edge;
    std::optional<int> max_output_edge;
    std::optional<int> prefetch_depth;
    std::optional<int> overprovision_resident;
    std::optional<int> overprovision_cold;
    // GPU-split: run this many stages in PARALLEL on this physical card, as if
    // it were N separate GPUs. Each split is a distinct logical Gpu (own
    // busy/ready state + own CUDA stream) that shares the physical device's
    // VRAM registry — so the per-device VRAM ledger still gates admission and
    // an over-subscribed card evicts/waits rather than OOMing. 1 = no split
    // (one stage at a time, the historical behavior). Only worth >1 on a card
    // whose VRAM comfortably holds N concurrent working sets (e.g. a 32 GB 5090
    // running small SDXL checkpoints) and whose single-stream utilisation is
    // low. Clamped to >= 1 at load.
    int parallel_stages = 1;
    // An LLM card (one that pins the [llm] model): the most tokens one
    // conversation may hold on it, and its sequence slots (LLM_DESIGN §4.4, §5.2).
    std::int64_t llm_context = 65536;
    int llm_slots = 32;
};

// Per-family default VAE overrides. Each entry is either a bare stem
// (resolved against [dirs].vaes as `<name>.safetensors`) or an absolute
// path. Empty string = no override (use the checkpoint's embedded VAE).
struct VAEConfig {
    std::string sdxl;
    std::string sd15;
    std::string zimage;
    // Compute dtype for the SDXL VAE.
    //   standalone_dtype — used for the override/standalone VAE file
    //                      (e.g. sdxl-vae-fp16-fix).
    //   embedded_dtype   — used for the checkpoint's bundled VAE
    //                      (vae_override=embedded).
    // Both default to bf16: the fp16-fix VAE keeps fp16-safe *decode*, but its
    // ENCODER still overflows fp16 at high resolution (hires/img2img re-encode
    // → NaN latents → all-black output, seen at 1728x2048). bf16 has fp32's
    // exponent range (no overflow, encode OR decode) at ~fp16 speed via tensor
    // cores — there's no reason to risk fp16 for the marginal precision.
    // Accepted values: "fp32" | "fp16" | "bf16".
    std::string standalone_dtype = "bf16";
    std::string embedded_dtype   = "bf16";
};

// [llm] — the language model this burrow serves on cards whose GPU section
// pins it (`pinned = <name>`, LLM_DESIGN §4.1). Without an api_key the
// /api/v1/llm routes are not served, and the burrow says so at startup.
struct LlmConfig {
    std::string name;                  // the model id clients send and the card pins
    std::filesystem::path dir;         // checkpoint directory
    std::string api_key;               // required; header only (Authorization: Bearer)
    std::int64_t step_tokens = 2048;   // most new tokens one engine step reads
    // The KV cache's element (LLM_DESIGN §5.2): "bf16", "fp8_e4m3" or
    // "fp8_e5m2"; fp8 holds twice the tokens in the same card memory.
    std::string kv_dtype = "bf16";
    bool speculate = true;             // model-free speculation at a small batch (LLM_DESIGN §5.7)
};

struct Config {
    ServerConfig     server;
    LlmConfig        llm;
    DirsConfig       dirs;
    TokenizersConfig tokenizers;
    CachesConfig     caches;
    SchedulerConfig  scheduler;
    DefaultsConfig   defaults;
    VAEConfig        vae;
    AnimaConfig      anima;                 // [anima] section — Cosmos DiT family tunables
    SdxlConfig       sdxl;                  // [sdxl] section — SDXL family tunables (fp8, experimental)
    KernelTuningConfig kernel_tuning;       // [kernel_tuning] section — measured cuBLASLt choices
    LtxConfig        ltx;                    // [ltx] section — LTX-2.3 video family tunables
    MinimaxH3Config_ minimax_h3;            // [minimax_h3] section — H3 family tunables
    MossConfig       moss;                  // [moss] section — MOSS-Image files and sampling
    TrainingConfig   training;              // [training] section — LoRA training limits
    std::vector<GpuConfig> gpus;            // one per [GPU-...] section
};

// Parse an INI file. Throws std::runtime_error on parse error.
// Returns the populated Config. Missing keys take their struct-default values.
Config load_config_from_ini(const std::filesystem::path& path);

// Runtime hot-reload registry. main.cpp registers a handler that knows
// the INI path and the live PinnedHostCache + Scheduler instances; the
// /admin/reload_config HTTP handler invokes it. The handler returns the
// list of applied key names so the HTTP response can echo them.
//
// Thread-safety: register_reload_handler / trigger_reload acquire an
// internal mutex; the registered handler is called under that mutex so
// it must not block on long I/O (the INI parse is fine — milliseconds).
using ReloadHandler = std::function<std::vector<std::string>()>;
void register_reload_handler(ReloadHandler h);
std::vector<std::string> trigger_reload();

// Check whether this card is permitted to run the named operator.
// `op_tag` must be a canonical op tag from known_op_tags() (groups are
// already expanded by the loader). Returns true unless the card's
// configured gates exclude it.
bool gpu_allows_op(const GpuConfig& g, const std::string& op_tag);

// Check whether this card is permitted to use the named model.
// `model_id` can be a top-level label (e.g. "yiffymix_v61XL",
// "RealESRGAN_x2plus", "sdxl-vae-fp16-fix") or a sub-component
// (e.g. "yiffymix_v61XL.unet"). If a top-level checkpoint label is in
// the gate set, all its sub-components inherit the same answer. The
// allow_models / deny_models sets stored on g are already
// group-expanded at config-finalize time.
bool gpu_allows_model(const GpuConfig& g, const std::string& model_id);
int gpu_placement_preference(const GpuConfig& g, const std::string& op_tag,
                            const std::string& engine, const std::string& model_id);

// Convert raw allow_ops/deny_ops/allow_models/deny_models strings (as
// parsed from the INI, with group names un-expanded) into their flat
// forms. Throws on unknown op tag. Model groups need the registry —
// see finalize_gpu_model_gates().
void expand_op_gates(GpuConfig& g);

// Populate g.capabilities_derived from the expanded allow/deny op
// gates. A legacy capability C is "derived as available" iff every op
// tag implied by C passes the card's gates. Map:
//   sdxl, zimage → {clip_l_encode, clip_g_encode, unet_sample, vae_decode}
//   sd15         → {clip_l_encode, unet_sample, vae_decode}
//   *_hires      → corresponding base + {vae_encode, esrgan, bicubic}
//   upscale      → {esrgan}
//   tag          → {tag}
//   bgremove     → {bgremove}
// This is a back-compat shim and will be removed once every
// gpu_has_capability(...) caller migrates to gpu_allows_op(...).
void compute_derived_caps(GpuConfig& g);

// Compat-only query: does the card declare the legacy capability?
// Returns g.capabilities_derived.count(cap) > 0. Migrate call sites
// to gpu_allows_op() when feasible.
bool gpu_has_capability(const GpuConfig& g, Capability cap);

// Legacy alias used by code that still wants the union of registered
// capability strings (HTTP /capacity, layout planner). Returns a
// pointer to a static set populated lazily on first call.
const CapabilitySet& known_capabilities();

// The capabilities whose LANE totals/caps are published in status and the WS
// handshake. A SUBSET of known_capabilities(): it deliberately omits "tag" /
// "tags", which run on their own direct path rather than a per-family lane, and
// whose presence in the slots map would make SupportsLane("tag") newly true on
// every burrow.
//
// It exists so a new family is added ONCE. This list was copy-pasted at five
// sites in http_server.cpp, and a family missing from any one of them publishes
// no lane there — which the bot reads as "this burrow cannot run it" and routes
// around, with no error anywhere.
const CapabilitySet& slot_capabilities();

// Subset of slot_capabilities() that must NOT be published unless some card
// really has it enabled (which, for h3, also means its weights are installed —
// finalize_gpu_model_gates erases the capability otherwise). See the definition.
const CapabilitySet& conditional_capabilities();

// ── main-lane membership — the SINGLE SOURCE for every capacity/ceiling gate ──
// A generate family that occupies the main GPU lane. Every capacity predicate MUST
// derive from this set: a family missing from a gate contributes 0 to that ceiling,
// so its jobs sit in `queued` forever with no error (this is exactly how `anima`
// wedged on a card that denied the other families). Base families only — a
// "<fam>_hires" capability is meaningless without its base.
const std::vector<ModelFamily>& main_lane_generate_families();

// The non-generate ops that also occupy the main GPU lane.
const CapabilitySet& main_lane_other_capabilities();

// True iff `caps` can run a generate/img2img job at all (any main-lane family).
bool has_main_lane_generate_family(const CapabilitySet& caps);

// True iff `caps` lets a card contribute to the SYNTHETIC "main_lane" — there is no
// literal "main_lane" capability, so a card counts iff it has any main-lane generate
// family OR any main-lane op (upscale/bgremove).
bool has_main_lane_capability(const CapabilitySet& caps);

// Resolve model groups against the discovered registry. Call AFTER
// the registry has populated. Throws on unknown model group name; an
// unknown bare label is allowed (operator might be a name we haven't
// discovered yet — diagnostic warning, not an error).
//
// `extra_groups` carries the groups the ModelRegistry does not know about —
// upscalers / taggers / bgremovers / standalone_vaes live in their own
// caches and directories, not in the registry. model_groups_for()'s comment
// promised this function would "top them up" and it never did, so those
// documented group names always expanded to the literal token: the shipped
// small-card example `allow_models = upscalers, taggers, bgremovers`
// matched no real model and therefore denied EVERY model on that card.
// Dispatcher::finalize_model_gates() is what supplies them.
//
// SAFE TO CALL REPEATEDLY, and it must be: the first call happens before the
// hashers have finished, when every registry entry is still Pending and so every
// group expands EMPTY. Each call re-expands from the tokens captured on the
// first, so a later refresh (hash-queue drained, model hot-dropped in, model
// removed) reflects the live corpus. `warn` gates the "not a known model or
// group" diagnostic — pass false while the registry is still settling, or every
// legitimate token is reported as a typo.
void finalize_gpu_model_gates(
    GpuConfig& g, const ModelRegistry& registry,
    const ModelGroups& extra_groups = {},
    bool warn = true);

// The two halves of finalize_gpu_model_gates, for callers that gate many cards
// at once. model_gate_groups() lists the whole catalog -- on a burrow with tens
// of thousands of LoRAs that is the expensive part -- so build it ONCE, outside
// any lane lock, then apply it to each card. Building it per card under each
// lane's exclusive gpu_mu froze placement for seconds on every registry settle.
ModelGroups model_gate_groups(
    const ModelRegistry& registry,
    const ModelGroups& extra_groups);
void apply_gpu_model_gates(
    GpuConfig& g, const ModelRegistry& registry,
    const ModelGroups& groups, bool warn);

// Helper: resolve effective per-card value (override > defaults).
inline int eff_vae_tile_batch(const GpuConfig& g, const DefaultsConfig& d) {
    return g.vae_tile_batch.value_or(d.vae_tile_batch);
}
inline int eff_batch_window_ms(const GpuConfig& g, const DefaultsConfig& d) {
    return g.batch_window_ms.value_or(d.batch_window_ms);
}
inline int eff_batch_max(const GpuConfig& g, const DefaultsConfig& d) {
    return g.batch_max.value_or(d.batch_max);
}

// MERGE, not replace: [defaults] supplies the fleet-wide caps and the card adds
// or overrides individual types. A type absent from ALL THREE layers is uncapped
// and simply inherits parallel_stages.
//
// H3 DEFAULTS TO 1, IN CODE, rather than relying on every burrow's INI carrying
// an h3:1 line. A resident H3 working set is DiT 11.9 + text-encoder window 4.2
// + video VAE 5.2 + audio VAE 0.6 = ~21.9 GiB, against a single lane's ~3.6 GiB
// of denoise activations and a VAE decode that peaks higher still. Two concurrent
// jobs do not fit on any card in the fleet, so "no opinion" is the wrong default
// for this engine specifically — an operator who omits the line gets four lanes
// of thrash, not a working burrow. Still overridable: an explicit h3:N in
// [defaults] or the card's own section wins.
inline std::map<std::string, int>
eff_max_parallel(const GpuConfig& g, const DefaultsConfig& d) {
    // Built in: one video job and one MOSS-Image job per card. video:1 is
    // required (parse_max_parallel refuses anything else). moss:1 is the
    // default only: a card's own moss:N raises it where N jobs fit (owner,
    // 2026-11-27; two jobs with the same LoRA stack share one merged DiT, two
    // with different stacks hold one each), and moss:0 disables it there.
    std::map<std::string, int> out = { {"video", 1}, {"moss", 1} };
    for (const auto& [k, v] : d.max_parallel) out[k] = v;
    for (const auto& [k, v] : g.max_parallel) out[k] = v;
    return out;
}
inline int eff_upscale_tile_batch(const GpuConfig& g, const DefaultsConfig& d) {
    return g.upscale_tile_batch.value_or(d.upscale_tile_batch);
}
inline int eff_text_embed_batch_tokens(const GpuConfig& g, const DefaultsConfig& d) {
    return g.text_embed_batch_tokens.value_or(d.text_embed_batch_tokens);
}
inline int eff_cudnn_workspace_mib(const GpuConfig& g, const DefaultsConfig& d) {
    return g.cudnn_workspace_mib.value_or(d.cudnn_workspace_mib);
}
inline int eff_prefetch_depth(const GpuConfig& g, const DefaultsConfig& d) {
    return g.prefetch_depth.value_or(d.prefetch_depth);
}
inline int eff_max_input_edge(const GpuConfig& g, const DefaultsConfig& d) {
    return g.max_input_edge.value_or(d.max_input_edge);
}
inline int eff_max_output_edge(const GpuConfig& g, const DefaultsConfig& d) {
    return g.max_output_edge.value_or(d.max_output_edge);
}
inline int eff_overprovision_resident(const GpuConfig& g, const DefaultsConfig& d) {
    return g.overprovision_resident.value_or(d.overprovision_resident);
}
inline int eff_overprovision_cold(const GpuConfig& g, const DefaultsConfig& d) {
    return g.overprovision_cold.value_or(d.overprovision_cold);
}

// CUDA UUID discovery — for an active CUDA device index, returns the canonical
// "GPU-1a2b3c4d-..." form that matches nvidia-smi -L. Throws on cuda failure.
std::string cuda_device_uuid(int device_index);

// Resolve a VAE override string against the configured vaes dir.
//   ""                  → empty path (no override)
//   absolute path       → as-is
//   relative w/ slash   → as-is, interpreted relative to cwd
//   bare stem           → <vaes_dir>/<stem>.safetensors
// Does NOT check existence — caller decides whether to throw / warn.
std::filesystem::path resolve_vae_path(const std::string& name_or_path,
                                       const std::filesystem::path& vaes_dir);

}  // namespace foxburrow
