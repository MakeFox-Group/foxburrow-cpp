#pragma once

#include "foxburrow/cache.hpp"
#include "foxburrow/component_manager.hpp"
#include "foxburrow/cached_safetensors.hpp"
#include "foxburrow/config.hpp"
#include "foxburrow/model_family.hpp"
#include "foxburrow/model_registry.hpp"
#include "foxburrow/pipeline.hpp"
#include "foxburrow/sdxl_checkpoint.hpp"
#include "foxburrow/sdxl_pipeline.hpp"
#include "foxburrow/tokenization.hpp"
#include "foxburrow/vlm_model.hpp"
#include "foxburrow/vram_registry.hpp"

#include <optional>
#include <unordered_map>

#include <torch/torch.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace foxburrow {

// One-job-per-GPU dispatcher.
//
// Architecture:
//   - One `Worker` per GPU device. Each worker owns its `LoadedSDXL` and a
//     dedicated thread that processes jobs sequentially.
//   - Single FIFO job queue. `submit()` returns a future; workers race to
//     pop the next job.
//   - Models are loaded once on construction (long-lived). For the prototype
//     we keep CLIP-L, CLIP-G, UNet, VAE co-resident on each GPU.
//
// Thread-safety: submit() is safe to call from any thread. Workers each own
// their device exclusively; no cross-worker shared state besides the queue.
class Dispatcher {
public:
    struct Config {
        // Directories scanned at startup. SDXL checkpoints live in
        // checkpoint_dirs; LoRAs in lora_dirs; Z-Image bundles in
        // zimage_dirs. Discovery is non-blocking; sha256/fingerprint runs on
        // a background thread pool.
        std::vector<std::filesystem::path> checkpoint_dirs;
        std::vector<std::filesystem::path> lora_dirs;
        std::vector<std::filesystem::path> zimage_dirs;
        std::vector<std::filesystem::path> flux2_dirs;
        std::vector<std::filesystem::path> anima_dirs;
        std::vector<std::filesystem::path> wan_dirs;
        std::vector<std::filesystem::path> ltx_dirs;
        // RealESRGAN-style .pth (or .safetensors) upscalers. Looked up by file
        // stem in the hires-fix path (e.g. `?hires_upscaler=RealESRGAN_x2plus`).
        std::vector<std::filesystem::path> upscaler_dirs;
        // JTP-style tagger dirs. Each subdir is one tagger
        // (model.safetensors + tags.json).
        std::vector<std::filesystem::path> tagger_dirs;
        // BiRefNet-style background-remover dirs. Each subdir is one model
        // (model.safetensors).
        std::vector<std::filesystem::path> bgremover_dirs;
        // JoyCaption VLM model directory (single model). Looks for
        // model-*-of-*.safetensors + tokenizer.json + config.json inside.
        std::filesystem::path vlm_dir;

        // Optional: a single explicit checkpoint to also include (e.g. for
        // backward-compat with the old single-model daemon). May be empty.
        std::filesystem::path default_checkpoint;

        // RAM budgets for the pinned host buffers (cudaHostAlloc'd inside each
        // SafetensorsFile). Checkpoints are big (~6.5 GB each); LoRAs tiny.
        std::size_t checkpoint_cache_bytes = 20ULL * 1024 * 1024 * 1024;  // 20 GiB
        std::size_t lora_cache_bytes       =  4ULL * 1024 * 1024 * 1024;  //  4 GiB
        // Standalone VAE files (~300-700 MB each). Small budget — typical fleet
        // uses one or two override files (sdxl-vae-fp16-fix + maybe a sd15 one).
        std::size_t vae_cache_bytes        =  4ULL * 1024 * 1024 * 1024;  //  4 GiB
        // LTX gets its OWN pool rather than sharing the checkpoint cache.
        // The set is ~39 GiB (DiT 23.5 + Gemma 12 + projection 2.3 + video VAE
        // 1.45) and a burrow doing video wants all of it hot permanently, so
        // sharing an LRU with SDXL checkpoints means image traffic evicts it and
        // every video job pays the cold read back. 48 GiB holds the set with
        // room for a second DiT (dev alongside distilled).
        std::size_t ltx_cache_bytes        = 48ULL * 1024 * 1024 * 1024;  // 48 GiB

        // Directory of standalone VAE .safetensors files, paired with the
        // [vae] family-default map below. Bare-name overrides resolve here.
        std::filesystem::path vaes_dir;
        // Per-family default VAE override (passed through from [vae] section).
        // Each value: empty=no override, bare stem=lookup in vaes_dir,
        // absolute path=load directly.
        std::string vae_sdxl_default;
        std::string vae_sd15_default;
        std::string vae_zimage_default;

        int hasher_threads = 4;

        // Request batching (SDXL only for now). 0 ms / 1 max disables it.
        //   batch_window_ms = max time to wait for compatible peers after a job arrives
        //   batch_max       = upper bound on samples per UNet pass
        int batch_window_ms = 0;
        int batch_max       = 1;

        std::vector<torch::Device> devices;
        // Per-device config (parallel to `devices`; one GpuConfig per entry).
        // Empty entries get a default-constructed GpuConfig with all caps
        // implicitly granted, matching pre-config behaviour.
        std::vector<GpuConfig> per_gpu;
        DefaultsConfig defaults;
        // Flat per-burrow claim-ahead overprovision ([scheduler] overprovision_slots). Advertised as the
        // main_lane overprovision so the bot caps total in-flight at (gpu_count + this). NOT per-GPU.
        int overprovision_slots = 2;
        c10::ScalarType inference_dtype = c10::kHalf;

        // Baked-LoRA (SDXL) knob — mirrored from CachesConfig.
        double sdxl_baked_evict_priority = 0.10;  // baked variant evict priority
        std::filesystem::path tokenizer_vocab;
        std::filesystem::path tokenizer_merges;
        // Z-Image (Qwen3) tokenizer file. Optional — only required when
        // Z-Image generation is requested.
        std::filesystem::path qwen3_tokenizer_json;
        // T5 unigram tokenizer file — Anima tokenizes each prompt with the Qwen3
        // tokenizer AND this one (feeds the DiT's llm_adapter). Optional.
        std::filesystem::path t5_tokenizer_json;
        std::filesystem::path umt5_tokenizer_json;
    };

    explicit Dispatcher(Config config);
    ~Dispatcher();

    Dispatcher(const Dispatcher&) = delete;
    Dispatcher& operator=(const Dispatcher&) = delete;

    // SYNCHRONOUS generate — runs on the CALLER thread. The caller MUST
    // be the unique writer to this GPU (the foxburrow GpuRunner is such
    // a unique writer). Does the same setup the legacy worker_loop used
    // to do: model resolve, pipeline ensure, bundle resolve, LoRA resolve,
    // per-card defaults applied, then invokes pipe->generate(req).
    GeneratedImage generate_direct(int worker_index, GenerateParams req);

    // §7.10.7 micro-batch: N same-signature requests in one batched UNet+VAE pass.
    std::vector<GeneratedImage>
    generate_batch_direct(int worker_index, const std::vector<GenerateParams>& reqs);

    // Setup half of generate_direct, exposed for the Stage hierarchy.
    // Resolves the checkpoint, ensures the per-GPU pipeline exists with
    // its model bundle + LoRAs in place, fills per-card defaults onto
    // req, and returns the Pipeline* the Stage will dispatch into.
    // Idempotent: a second call on the same (worker, checkpoint) is a
    // cheap pointer lookup. Mutates req.resolved_loras + req.*_tile_*
    // defaults + req.cache_interval.
    Pipeline* prepare_pipeline_for_generate(int worker_index,
                                            GenerateParams& req);

    // CPU-only resolve + SDXL LoRA host-bake into the SDXLCheckpoint cache, run by the off-GPU bake prep
    // stage (StageRole::Prep) AHEAD of text_encode so the card isn't held Busy during the bake. Warms the
    // SAME cache key prepare_pipeline_for_generate looks up. No-op for non-SDXL / no-LoRA requests.
    void bake_loras_for(GenerateParams& req);

    // CPU-only resolve + clean-checkpoint disk LOAD into the SDXLCheckpoint cache, run by the off-GPU
    // load prep stage (StageRole::Prep) AHEAD of the bake/text_encode for every SDXL job so a COLD disk
    // read isn't held on a Busy card. Warms the SAME base_path key prepare_pipeline_for_generate +
    // bake_loras_for look up. Instant when the checkpoint is already resident; no-op for non-SDXL.
    void load_checkpoint_for(GenerateParams& req);

    // Per-GPU status snapshot for the /gpus endpoint.
    struct WorkerStatus {
        // One resident model entry — synthesised from the VRAMRegistry.
        struct Resident {
            std::string family;
            std::string subkind;
            std::string label;
            std::size_t bytes = 0;
            double      idle_s = 0.0;
            bool        pinned = false;
        };

        int index;
        std::string device;          // "cuda:0"
        std::string device_name;     // "NVIDIA GeForce RTX 4070 Super"
        std::size_t total_vram_bytes = 0;
        std::size_t free_vram_bytes  = 0;
        bool busy = false;
        bool warming_up = false;
        // EXPECTATIONS §15: explicit `online` boolean for the bot's
        // routing gate (replaces deducing from health string). True
        // iff the GPU's power_status is Online AND not quarantined.
        // Kept alongside health{,_reason,_quarantined_at_ms} for
        // back-compat; existing bot dispatch reads health.
        bool        online = true;
        // Worker::Health stringified ("healthy" or "quarantined").
        // Surfaced in status_update so the bot can mark a card down
        // immediately + the operator can see WHY it's down.
        std::string health = "healthy";
        std::string health_reason;          // empty when healthy
        std::int64_t health_quarantined_at_ms = 0;  // unix-ms or 0
        std::size_t queue_depth = 0;
        std::uint64_t jobs_completed = 0;
        // All resident models on this card — SDXL components, upscalers,
        // taggers, bgremovers, override VAEs. The Dispatcher fills this from
        // the per-worker VRAMRegistry. Sorted most-recently-used first.
        std::vector<Resident> loaded_models;
        // Label of the checkpoint the GPU's current unit of work is on, "" when
        // idle (Gpu::active_model). The bot derives "this GPU is LOADING M" =
        // active_model == M AND M not present in loaded_models — so it can count
        // in-flight cold loads (no redundant load of the same model elsewhere)
        // and estimate the load ETA from active_model_age_s.
        std::string active_model;
        double      active_model_age_s = 0.0;
    };
    std::vector<WorkerStatus> worker_statuses() const;
    std::size_t worker_count() const { return workers_.size(); }

    // Direct access to a worker's per-GPU config (capabilities + tunables).
    // Throws std::out_of_range on bad index. Used by capability gates outside
    // the dispatcher worker loop (e.g. the /tag and /bgremove endpoints).
    GpuConfig gpu_config(int worker_index) const;

    // Expand allow_models / deny_models GROUP ALIASES (e.g. `sdxl_checkpoints`) into
    // concrete model names for every worker. Needs the registry, so it can't run during
    // INI parse — call it once after construction (the directory scan completes in the
    // ctor). Without it finalize_gpu_model_gates() was never called at all and a group
    // alias stayed an opaque literal that matched no model, silently inverting the
    // documented meaning of both gates.
    void finalize_model_gates();
    torch::Device worker_device(int worker_index) const;
    // Read-only view of the [defaults] section. Used by per-call routes
    // (e.g. /upscale) to resolve per-card defaults the same way the
    // generation worker loop does.
    const DefaultsConfig& defaults() const { return config_.defaults; }
    const Config& config() const { return config_; }

    // Find an AUX-or-mixed device that has `model_name` listed in its
    // pinned_models. Returns std::nullopt if no such card exists; caller
    // should run locally on its current device.
    //
    // The hires-fix path uses this to hand ESRGAN off to a card where the
    // upscaler is guaranteed to be warm (and where the small extra forward
    // load doesn't fight with the UNet running on the primary).
    std::optional<torch::Device> find_aux_for_model(const std::string& model_name) const;

    // Unified placement picker. Returns the BEST device to load a model
    // that needs `predicted_bytes` of VRAM at peak (weights + activations
    // + workspace combined). Applies the same rules to any model kind:
    //
    //   Tier 1 — model already resident, idle (queue=0)
    //   Tier 2 — model already resident, busy (still cheaper than reload)
    //   Tier 3 — capability + enough FREE VRAM, no eviction needed
    //   Tier 4 — capability + enough free+evictable to make room
    //   (skip) — can't possibly fit, even after evicting everything
    //
    // `required_capability` filters by [GPU-...] capabilities (e.g.
    // "upscale", "tags", "bgremove", "sdxl"). Empty string = no filter.
    //
    // `is_resident` is supplied by the caller — it knows which cache holds
    // the model. E.g. for an upscaler `RealESRGAN_x2plus`:
    //     [](Device d) { return global_upscaler_cache().has("RealESRGAN_x2plus", d); }
    // For the override VAE:
    //     [](Device d) { return global_vae_cache().has_entry(file, "", d); }
    //
    // `preferred_local` (optional) is the device the caller is already
    // running on. If set, ties between Tier-1 candidates break in favor
    // of the local device (zero PCIe transfer). Pass kCPU/empty to ignore.
    //
    // Returns std::nullopt only when no device meets even Tier 4 —
    // i.e. the model genuinely doesn't fit anywhere in the fleet.
    std::optional<torch::Device> find_placement_for(
        std::size_t predicted_bytes,
        const std::string& required_capability,
        std::function<bool(torch::Device)> is_resident,
        std::optional<torch::Device> preferred_local = std::nullopt) const;

    // Thin wrappers around find_placement_for, supplied for the existing
    // cross-GPU VAE handoff hook (VAEAuxFinder). Returns std::nullopt to
    // stay local; returns a sibling device when handoff is preferable.
    std::optional<torch::Device> find_vae_aux_device(
        torch::Device local_device,
        std::size_t predicted_bytes,
        const void* vae_identity,
        const std::string& vae_qualifier) const;

    // Snapshot for /status.
    ModelRegistry& registry() { return *registry_; }
    const ModelRegistry& registry() const { return *registry_; }
    Cache<CachedSafetensors>& checkpoint_cache() { return *ckpt_cache_; }
    Cache<CachedSafetensors>& lora_cache() { return *lora_cache_; }
    Cache<CachedSafetensors>& vae_cache()  { return *vae_cache_; }
    Cache<CachedSafetensors>& ltx_cache()  { return *ltx_cache_; }
    // Hook the pending-pipeline-drop path onto the checkpoint pools. MUST be
    // called after ModelCache::init(), which runs later than this dispatcher's
    // constructor -- touching the pool before init throws
    // "ModelCache::system() before init()". Without it, a pool eviction leaves
    // the SDXLPipeline holding weights the pool no longer accounts.
    void wire_pool_eviction();

    // sdxl_checkpoint_cache() is GONE. Materialised checkpoints (SDXL clean +
    // baked, and Anima's baked DiT bags) are masters in the [cache-N] pools,
    // reached through load_checkpoint_pooled(). There is no accessor because
    // there is no second store to reach.

    // JoyCaption VLM cache (one immutable VLMModel per device). The caption op
    // resolves via vlm_cache().get_or_load(vlm_key(dir, device), loader).
    Cache<VLMModel>& vlm_cache() { return *vlm_cache_; }
    const Cache<VLMModel>& vlm_cache() const { return *vlm_cache_; }
    const std::filesystem::path& vlm_dir() const { return config_.vlm_dir; }

    // Synthetic, per-device + per-model cache key: keeps the dir in the path
    // (diagnostics) while weakly_canonical yields one stable distinct key per
    // (model, device). `model_name` distinguishes JoyCaption from Qwen2.5-VL etc.
    std::filesystem::path vlm_key(const std::filesystem::path& vlm_dir,
                                  const std::string& model_name,
                                  torch::Device device) const;

    // The Cache<VLMModel> loader for (`device`, `model_name`): opens the shards
    // under the disk gate, releases it, then builds onto the device. Routes to
    // the JoyCaption or Qwen2.5-VL backend by model_name. Registers a single-owner
    // VRAMRegistry Entry (family="vlm") consistent with the cache.
    Cache<VLMModel>::Loader make_vlm_loader(torch::Device device,
                                            const std::string& model_name);

    // Access the per-worker VRAMRegistry (one per CUDA device). Returns
    // nullptr if the index is out of range or the worker is not CUDA-backed.
    VRAMRegistry* vram_registry(int worker_index);

private:
    // sdxl_baked_key_path is GONE. It synthesised a "<stem>#bake=<hex>" sibling
    // path to key baked variants, which existed only because Cache<T>'s key was
    // a path. The pool keys by content -- (base payload, canonical stack sig) --
    // so there is nothing left to fake.
    //
    // Clean-load path is still SHARED by prepare_pipeline_for_generate (inline
    // GPU bake) and bake_loras_for (off-GPU prep bake) so they cannot drift.
    Cache<Checkpoint>::Loader make_clean_sdxl_loader(
        std::filesystem::path base_path, torch::Dtype target_dtype, bool want_embedded_vae);
    std::shared_ptr<const SDXLCheckpoint> bake_sdxl_variant(
        const std::filesystem::path& base_path,
        Cache<Checkpoint>::Loader clean_loader,
        std::vector<std::pair<std::shared_ptr<SafetensorsFile>, float>> stack,
        const std::vector<LoraRequest>& loras,
        torch::Device bake_dev);

    struct Worker {
        // `reg` is the PHYSICAL card's registry. With GPU-split (parallel_stages>1)
        // every logical lane on a cuda_index is handed the SAME registry — one ledger
        // per card, never one per lane (a per-lane ledger split-brains residency,
        // aliases tokens across lanes, and fences the shared allocator at 1/N).
        Worker(int idx, torch::Device d, GpuConfig g, Dispatcher* p,
               std::shared_ptr<VRAMRegistry> reg)
            : index(idx), device(d), gpu(std::move(g)),
              vram(std::move(reg)), parent(p) {}
        int index;
        torch::Device device;
        GpuConfig gpu;

        // Per-PHYSICAL-device VRAM registry — single source of truth for what's
        // resident on this card. SHARED by every split lane of the same card, so
        // w->vram.get() == vram_registry_for(device) for all of them.
        std::shared_ptr<VRAMRegistry> vram;

        // Z-Image / Flux2 pipelines (single-instance per worker).
        std::unordered_map<ModelFamily, std::unique_ptr<Pipeline>> pipelines;
        ModelFamily current_family = ModelFamily::Unknown;

        // SDXL pipelines, one per resident checkpoint. VRAMRegistry's
        // LRU eviction reclaims VRAM from old checkpoints.
        // INVARIANT: mutated ONLY on this worker's runner thread
        // (ensure_pipeline). Other threads must NOT touch this map.
        std::unordered_map<std::string, std::unique_ptr<SDXLPipeline>> sdxl_pipelines;

        // Last time each checkpoint's pipeline was the ACTIVE one, so the
        // model-switch shed can drop the COLDEST first instead of everything.
        // Same threading invariant as sdxl_pipelines: runner thread only.
        std::unordered_map<std::string, std::chrono::steady_clock::time_point>
            sdxl_pipeline_last_used;

        // Same idea one level up: when each FAMILY was last active, so a
        // cross-family switch tears down least-recently-used first and only as
        // far as it must. Runner thread only.
        std::map<ModelFamily, std::chrono::steady_clock::time_point>
            pipeline_family_last_used;

        // Checkpoints whose FileCache entry was evicted while this worker held
        // their SDXL pipeline. The eviction callback runs on an unrelated
        // (loader) thread and must not destroy — or even read — sdxl_pipelines
        // (use-after-free + data race vs. the runner). It records stems here;
        // the runner drops the matching pipelines at its next ensure_pipeline,
        // returning their pinned host slots to the pool. Guarded by its mutex.
        std::mutex pending_sdxl_drop_mu;
        std::set<std::string> pending_sdxl_drops;

        // GPU-split terminal-OOM marker: a PEER lane on this same physical card hit an
        // unrecoverable OOM and needs this lane's pipelines dropped too (they pin VRAM
        // the peer can't reach). Set by the drop_all_pipelines hook, consumed by THIS
        // lane's own runner thread at its next ensure_pipeline — the only thread allowed
        // to touch these pipeline maps.
        std::atomic<bool> pending_drop_all{false};

        // ---- Worker health ----
        // The foxburrow scheduler reads `Quarantined` to mask a card from
        // capacity counts. State is updated externally by the runner /
        // future recovery flow (currently always Healthy).
        enum class Health : int { Healthy = 0, Quarantined = 1 };
        std::atomic<Health> health{Health::Healthy};
        mutable std::mutex health_reason_mu;
        std::string health_reason;
        std::chrono::steady_clock::time_point health_quarantined_at{};

        // Taggers eager-loaded at startup. Used by Tag capacity gating
        // (a "tags"-capable card with no pinned tagger is dark).
        std::set<std::string> tagger_models_loaded;

        // Worker::busy and Worker::async_busy lived here for the legacy
        // generate_direct path. They've been removed — the live busy
        // state is Gpu::busy_status() (set by GpuRunner around each
        // work item) and Gpu::pending_work() (the runner inbox depth).
        // Every consumer now reads those directly via
        //   Gpus::instance()[w->index].busy_status()
        //   Gpus::instance()[w->index].pending_work()
        // so /api/v1/gpus, the placement scorer, and max_concurrent_*
        // all see the same source of truth.

        // Reserved for cards that perform startup warmup work. Always
        // false today; kept because the `warming_up` flag is part of
        // the /status snapshot contract and the foxburrow scheduler
        // reads it to skip not-yet-ready cards.
        std::atomic<bool> warming_up{false};
        std::atomic<std::uint64_t> jobs_completed{0};

        // Protects gpu (role + pinned_models) against concurrent config
        // readers (admin endpoints).
        mutable std::shared_mutex gpu_mu;

        Dispatcher* parent;
    };

    // Static SDXL activation-budget pixel ceiling for ONE worker, gated on the
    // given op tag. Shared by pixel_limits() (max across cards) and
    // worker_generate_pixels() (one card) so there's one coefficient home +
    // one budget formula. Caller must hold w.gpu_mu (shared). Returns 0 if the
    // card can't host SDXL or denies the op.
    static std::size_t worker_pixel_ceiling_locked(const Worker& w,
                                                   const char* op_tag);

public:
    // Install a callback fired whenever something happens that
    // would warrant a status_update push (worker quarantined,
    // worker recovered, etc.). HTTPServer wires this to
    // StatusBroadcaster::notify_dirty at construction. Stays as a
    // hook (not a hard dep) so dispatcher.cpp doesn't pull in the
    // WS layer.
    void set_status_dirty_hook(std::function<void()> hook) {
        std::lock_guard lk(status_dirty_hook_mu_);
        status_dirty_hook_ = std::move(hook);
    }
private:
    mutable std::mutex status_dirty_hook_mu_;
    std::function<void()> status_dirty_hook_;

public:
    // True iff at least one GPU has a pinned tagger model. Cheap.
    bool tagging_available() const;

    // True iff at least one GPU has `tagger_name` pinned. Resolution of
    // an empty tagger_name → "any tagger" requires the caller to use
    // tagging_available() instead.
    bool tagger_model_available(const std::string& tagger_name) const;

    // Resolve the tagger_name a tag request will actually use. If
    // requested is empty, returns the first globally-pinned tagger name
    // (alphabetical for determinism). If requested is non-empty,
    // returns it verbatim (no fallback). Returns "" if no pinned tagger
    // exists anywhere — callers should have already gated on
    // tagging_available().
    std::string resolve_pinned_tagger(const std::string& requested) const;

    // Pick the GPU on which to run a direct (parallel, off-queue) tagger
    // forward for `model`. Round-robins across all online, non-quarantined
    // workers that have the tagger loaded so concurrent tag requests spread
    // over the tagger GPUs. Returns nullopt if none has it. The tagger runs
    // on a dedicated pool concurrently with whatever the GpuRunner is doing,
    // covered by the pinned workspace reservation.
    std::optional<torch::Device> tagger_device(const std::string& model) const;

    // ---- Live capacity, used by /api/v1/status and the WS status_update
    // broadcaster. The bot consumes this to load-balance across burrows;
    // it's the canonical "what can this daemon actually do right now"
    // primitive.

    // Per-kind concurrency ceiling given the current worker pool. Tag
    // counts cards with at least one pinned tagger; upscale/bgremove/
    // caption count cards advertising the corresponding capability;
    // generate/img2img count cards able to host an SDXL or Z-Image
    // pipeline (sdxl or zimage capability). Workers currently `!enabled`
    // are excluded.
    // Kind: "generate" / "upscale" / "tag" / "bgremove" / "caption".
    // Unknown kinds return 0.
    std::size_t max_concurrent(std::string_view kind) const;

    // Total main-lane parallelism for this burrow. A worker's main async
    // thread serializes Generate / Upscale / Bgremove / Caption — only
    // Tag runs on its own lane (separate thread + CUDA stream). So the
    // honest "how many non-tag jobs can run in parallel" is the count of
    // workers with at least one main-lane capability, *not* the sum of
    // per-kind ceilings. The bot uses this single number to gate all
    // non-tag dispatch into the burrow; tag stays on its own counter.
    // Excludes warming-up workers.
    std::size_t max_concurrent_main_lane() const;

    // TOTAL count of healthy, capable main-lane workers — does NOT change
    // with busy/queued state. This is what the bot should use as its
    // capacity ceiling for `BurrowFreeSlots = total - in_flight - local`.
    // The honest max_concurrent_main_lane (idle count, fluctuates) is
    // diagnostic only; using it as the bot's ceiling races with status
    // push timing and produces over-dispatch → hard-reject churn.
    //
    // Only excludes warming_up and quarantined workers; busy ones still
    // count toward total since they CAN take work after their current
    // job completes.
    std::size_t total_main_lane() const;

    // Per-kind total capable workers (same semantics as
    // max_concurrent(kind) but ignoring busy/queued state).
    std::size_t total_for_kind(std::string_view kind) const;

    // Per-capability total capable workers (same semantics as
    // max_concurrent_for_capability but ignoring busy/queued state).
    std::size_t total_for_capability(const std::string& cap) const;

    // Count of workers that declare a specific capability and are
    // ready to take work (excludes warming-up). Lets the
    // bot enforce sub-capability ceilings — e.g. on a 2-GPU burrow
    // where one card lacks sdxl_hires, dispatching 2 hires jobs in
    // parallel still serializes on the one capable card. With this
    // value the bot can stop dispatching the second hires until the
    // first one frees the sdxl_hires-capable worker.
    std::size_t max_concurrent_for_capability(const std::string& cap) const;

    // (unet_resident_anywhere was removed with the push-model admission gate that
    // was its only caller — see the note in dispatcher.cpp.)

    // Per-lane overprovision budget for capability `cap`: sum of the
    // effective per-card overprovision knob (resident vs cold) over the
    // healthy capable cards, hard-capped at worker_count()/2 (2 GPUs →
    // 1) so a parallel-root DAG can never over-provision past half the
    // fleet. The snapshot's advertised ovp_* call this so advertised ==
    // applied.
    std::size_t lane_overprovision_budget(const std::string& cap,
                                          bool resident) const;

    // Per-lane queued depth for capability `cap`: sum of Gpu::pending_work()
    // (the GpuRunner inbox backlog — admitted-but-not-yet-running items) over
    // the lane's healthy capable cards. Mirrors lane_overprovision_budget's
    // capable-card loop (main_lane = the synthetic main-lane cap set; any other
    // cap = capabilities_derived.count(cap); skip warming/quarantined; gpu_mu
    // shared lock). This is the over-provision backlog the Y admission gate
    // compares against the lane's overprovision budget: a lane with no idle GPU
    // may still admit iff its queued depth is below the ovp budget.
    std::size_t lane_queued(const std::string& cap) const;

    // Union of all enabled workers' capability sets. Used on `welcome`
    // and in `status_update` so the bot can immediately filter out
    // burrows that simply can't do a given kind (e.g. routing a
    // bgremove request to a burrow without the `bgremove` capability).
    std::set<std::string> capabilities_union() const;

private:
    Config config_;
    std::unique_ptr<ClipBPE> bpe_;
    std::unique_ptr<struct Qwen3Tokenizer> qwen_tok_;
    std::unique_ptr<struct T5Tokenizer>    t5_tok_;
    // Wan's umT5 unigram vocab is a DIFFERENT file from Anima's T5 (256384 vs
    // 32100 pieces); sharing one would silently mistokenize every Wan prompt.
    std::unique_ptr<struct T5Tokenizer>    umt5_tok_;
    std::unique_ptr<ModelRegistry> registry_;
    std::unique_ptr<Cache<CachedSafetensors>> ckpt_cache_;
    std::unique_ptr<Cache<CachedSafetensors>> lora_cache_;
    std::unique_ptr<Cache<CachedSafetensors>> vae_cache_;
    // Dedicated LTX pool — see ltx_cache_bytes.
    std::unique_ptr<Cache<CachedSafetensors>> ltx_cache_;
    // SDXL primary checkpoints, refactored to the typed-object shape. The
    // old `ckpt_cache_` still holds Z-Image + Flux2 primaries during the
    // transition; SDXL routes through this one. Shares the
    // `checkpoint_cache_bytes` budget — see Dispatcher ctor.

    // Set in the ctor, consumed by wire_pool_eviction() once the pools exist.
    std::function<void(const std::filesystem::path&)> pipeline_drop_;

    // JoyCaption VLM, migrated off the bespoke VLMCache onto the typed cache.
    // One immutable VLMModel per device; LRU-budgeted across the fleet.
    std::unique_ptr<Cache<VLMModel>> vlm_cache_;
    // Split-brain guard: the VRAMRegistry Entry and the cache entry must stay
    // consistent. We record (cache key → registry token + device) at register
    // time; the cache's on_evict (fired by LRU/budget eviction OR by the
    // registry unload hook's erase()) unregisters the matching registry Entry
    // and triggers a deferred emptyCache on the device. Guarded by its own mutex.
    mutable std::mutex vlm_reg_mu_;
    struct VlmRegHandle { VRAMRegistry::Token token; torch::Device device; };
    std::unordered_map<std::string, VlmRegHandle> vlm_reg_;

    std::vector<std::unique_ptr<Worker>> workers_;
    // GPU-split: owning map of PHYSICAL cuda_index -> that card's single VRAMRegistry.
    // Every logical lane's Worker holds a shared_ptr to its card's entry, so the ledger
    // (residency, tokens, budget, allocator fence) is per CARD, never per lane.
    std::map<int, std::shared_ptr<VRAMRegistry>> registries_by_cuda_index_;

    // Round-robin cursor for tagger_device() — spreads direct (parallel)
    // tagger forwards across the tagger-loaded GPUs.
    mutable std::atomic<std::size_t> tagger_rr_{0};

    // Resolved-checkpoint cache — keeps the generation hot path OFF the
    // registry lock. Every gen (LoRA or not) otherwise calls
    // registry_->find_checkpoint(), contending the registry mutex with the
    // hasher's writes. Cache a copy of each Ready checkpoint ModelEntry keyed
    // by lowercased name, behind its OWN mutex (never the registry lock).
    // Validated by a cheap existence check on use; a miss / file-gone entry
    // re-resolves through the registry once and repopulates. Only Ready
    // checkpoints are cached, so a hit needs no status re-check and never
    // touches the registry. (LoRAs are still resolved via the registry, but
    // only for prompts that actually use them.)
    mutable std::mutex ckpt_resolve_mu_;
    std::unordered_map<std::string, ModelEntry> ckpt_resolve_cache_;

    std::atomic<bool> stopping_{false};

public:
    // ----- Capability advertisement for makefoxsrv (phase 7 of the
    // operator-level scheduler rewrite). The bot calls /api/v1/status
    // and reads these fields to decide which burrow can handle which
    // job kind.
    struct OpsAdvertisement {
        // Operator tags that AT LEAST ONE GPU in this burrow allows.
        std::set<std::string> ops_available;
        // Models that AT LEAST ONE GPU has discovered locally AND
        // permits via its allow_models/deny_models gates. Keyed by
        // group name ("sdxl_checkpoints", "upscalers", "taggers",
        // "bgremovers", "vlms", "standalone_vaes", "loras",
        // "sd15_checkpoints", "zimage_components", "flux2_components",
        // "anima_components", "wan_components"). Each value is a
        // sorted set of model labels available on this burrow.
        std::map<std::string, std::set<std::string>> models_available;
        // Convenience derived flags — saves the bot from reimplementing
        // the op-set → job-kind mapping. True iff every op required to
        // run that job kind is in ops_available AND a matching model
        // family is in models_available.
        struct JobKinds {
            bool generate        = false;
            bool generate_hires  = false;
            bool tag             = false;
            bool upscale         = false;
            bool bgremove        = false;
            bool caption         = false;
            // Wan 2.2 text/image-to-video. Its own kind: the ops (NVENC) and the
            // result (MP4) both differ from `generate`.
            bool video           = false;
        };
        JobKinds job_kinds;
    };
    OpsAdvertisement build_ops_advertisement() const;

    // Advertise hard pixel-area limits per job kind. The bot uses
    // these to refuse-before-submit so users get a clean error
    // instead of a 5× retry loop. Computed from each worker's total
    // VRAM minus the SDXL working-set baseline (UNet + CLIPs + VAE
    // + cuDNN workspace + a margin for typical pinned tagger), divided
    // by the empirical bytes-per-pixel of UNet activations
    // (~1280 bytes/pixel, calibrated from 600 MiB at 640×768).
    //
    // Returns the maximum across all workers that allow the
    // corresponding op tag — i.e. "any single card can fit a job
    // up to N pixels".
    struct PixelLimits {
        // Max width × height (= pixel COUNT, not edge) for the
        // BASE unet_sample of an SDXL Generate request. Hires
        // generates additionally need to fit the HIRES sample;
        // that's tracked separately below.
        std::size_t generate_pixels       = 0;
        // Max FINAL hires width × height for an SDXL Generate
        // with hires_upscale > 1. The hires UNet sample at this
        // pixel count must fit on at least one card; bot multiplies
        // (width × height × hires_upscale²) and compares.
        std::size_t generate_hires_pixels = 0;
    };
    PixelLimits pixel_limits() const;

    // Per-card SDXL generate pixel ceiling — the same static activation-budget
    // math pixel_limits() maximises across cards, but for ONE worker (by
    // POSITION in worker_statuses()/worker order, i.e. workers_[i]). Used to
    // enrich the per-GPU snapshot entry with an honest per-card max_pixels
    // (a routing hint), instead of advertising the fleet-wide maximum on every
    // card. Returns 0 if the card can't host SDXL at all, the op is denied, or
    // the index is out of range / the card is warming up.
    std::size_t worker_generate_pixels(int worker_index) const;

    // ----- Model residency tracker (phase 4 of the operator-level
    // scheduler rewrite). The placement engine (phase 5) calls
    // residency_of() per operator to decide which card has the needed
    // models warm.
    struct ModelResidencyEntry {
        int            worker_index = -1;
        torch::Device  device       = torch::Device(torch::kCPU);
        std::size_t    bytes_resident = 0;
        double         idle_seconds   = 0.0;
        bool           pinned         = false;
    };
    // Return every (worker, device) where `model_id` is currently
    // resident. model_id forms:
    //   "RealESRGAN_x2plus"          → upscaler
    //   "JTP-3"                      → tagger
    //   "RMBG-2.0"                   → bgremover
    //   "joycaption-beta-one-nf4"    → vlm
    //   "sdxl-vae-fp16-fix"          → standalone VAE override
    //   "yiffymix_v61XL"             → ANY sub-component of this SDXL
    //                                  checkpoint (bytes summed)
    //   "yiffymix_v61XL.unet"        → just this sub-component
    //   "yiffymix_v61XL.clip_l"      → "
    //   "yiffymix_v61XL.clip_g"      → "
    //   "yiffymix_v61XL.vae"         → "
    // Empty result = nothing resident anywhere.
    std::vector<ModelResidencyEntry>
    residency_of(const std::string& model_id) const;
};

}  // namespace foxburrow
