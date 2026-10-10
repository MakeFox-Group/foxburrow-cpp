#pragma once

#include "foxburrow/sdxl_checkpoint_loader.hpp"

#include "foxburrow/residency.hpp"
#include "foxburrow/sdxl_components.hpp"   // SdxlCheckpointLoader (cache.hpp is gone)
#include "foxburrow/sdxl_component_owner.hpp"
#include "foxburrow/config.hpp"
#include "foxburrow/model_family.hpp"
#include "foxburrow/model_registry.hpp"
#include "foxburrow/pipeline.hpp"
#include "foxburrow/sdxl_checkpoint.hpp"
#include "foxburrow/sdxl_pipeline.hpp"
#include "foxburrow/tokenization.hpp"
#include "foxburrow/vlm_model.hpp"
                                       // HOLDS a shared_ptr to it, which does not
                                       // need the complete type (the deleter is
                                       // type-erased at construction in the .cpp)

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

class Weights;
class HostWarmer;
class Job;
class GenerateJob;
struct PreparedSdxlWeights;
struct LtxTextPreparationPlan;
// Synchronous derived work priced with all source prerequisites. Only output
// metadata enters a deferred admission predicate; publish never survives a try.
struct HostPreparationStep {
    ModelSource::PreparationOutput output;
    std::function<void(PreparedHostStorage&)> publish;
};

struct VlmWeightLayout {
    std::size_t resident_bytes = 0;
    std::size_t largest_upload_conversion_bytes = 0;
    // Qwen's per-row FP8 conversion shapes, in actual loader order. The
    // quantizer operator planner supplies their temporary-workspace peak.
    std::vector<std::pair<std::int64_t, std::int64_t>> quantized_linears;
    std::vector<std::pair<std::int64_t, std::int64_t>> nf4_linears;
};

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
        std::vector<std::filesystem::path> ltx_dirs;
        std::vector<std::filesystem::path> h3_dirs;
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

        // The four file-cache byte budgets are DELETED with their caches. Host
        // budgets live in [cache-N] size_gib, which is the only host store left.
        // LTX keeps its dedicated budget the same way, as a [cache-2] pool.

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
        // [dirs] reconcile_minutes -- see DirsConfig. Passed straight through
        // to ModelRegistry::Config.
        int reconcile_minutes = 30;

        // (`batch_window_ms` / `batch_max` DELETED from this struct — they were
        //  written by main() from the CLI flags and read by NOBODY. The live
        //  values are DefaultsConfig::batch_* and the per-[GPU-<uuid>]
        //  overrides, resolved through eff_batch_max/eff_batch_window_ms in
        //  scheduler_driver. Two fields with one name, only one of them wired,
        //  is how an operator ends up tuning the dead one.)

        std::vector<torch::Device> devices;
        // Per-device config (parallel to `devices`; one GpuConfig per entry).
        // Empty entries get a default-constructed GpuConfig with all caps
        // implicitly granted, matching pre-config behaviour.
        std::vector<GpuConfig> per_gpu;
        DefaultsConfig defaults;
        // Flat per-burrow claim-ahead overprovision ([scheduler] overprovision_slots). Advertised as the
        // main_lane overprovision so the bot caps total in-flight at (gpu_count + this). NOT per-GPU.
        int overprovision_slots = 2;
        // [scheduler] cold_claim_refuse — the claim-time host-cache gate's ONE switch
        // (live-reloadable; see set_cold_policy). Seeded from the INI at construction. There is no
        // host-full switch: a burrow never refuses a claim it is structurally capable of.
        bool cold_claim_refuse = true;
        c10::ScalarType inference_dtype = c10::kHalf;

        // Baked-LoRA (SDXL) knob — mirrored from CachesConfig.
        double sdxl_baked_evict_priority = 0.10;  // baked variant evict priority
        // [type-<name>] evict_priority overrides, by ModelType::name().
        std::unordered_map<std::string, TypePolicy> type_policy;
        std::filesystem::path tokenizer_vocab;
        std::filesystem::path tokenizer_merges;
        // Z-Image (Qwen3) tokenizer file. Optional — only required when
        // Z-Image generation is requested.
        std::filesystem::path qwen3_tokenizer_json;
        // T5 unigram tokenizer file — Anima tokenizes each prompt with the Qwen3
        // tokenizer AND this one (feeds the DiT's llm_adapter). Optional.
        std::filesystem::path t5_tokenizer_json;
    };

    explicit Dispatcher(Config config);
    ~Dispatcher();

    Dispatcher(const Dispatcher&) = delete;
    Dispatcher& operator=(const Dispatcher&) = delete;

    // Prepare the pipeline bound to an admitted GPU stage.
    // Resolves the checkpoint, ensures the per-GPU pipeline exists with
    // its model bundle + LoRAs in place, fills per-card defaults onto
    // req, and returns the Pipeline* the Stage will dispatch into.
    // Idempotent: a second call on the same (worker, checkpoint) is a
    // cheap pointer lookup. Mutates req.resolved_loras + req.*_tile_*
    // defaults + req.cache_interval.
    // Resolve request sentinels before either metadata replay or execution.
    void apply_generate_defaults(GenerateParams& req) const;
    Pipeline* prepare_pipeline_for_generate(int worker_index,
                                            GenerateParams& req);

    // CPU-only resolve + SDXL LoRA host-bake into the SDXLCheckpoint cache, run by the off-GPU bake prep
    // stage (StageRole::Prep) AHEAD of text_encode so the card isn't held Busy during the bake. Warms the
    // SAME cache key prepare_pipeline_for_generate looks up. No-op for non-SDXL / no-LoRA requests.
    // `job_id` (when given) takes a job-lifetime HOLD on the baked bag (Job::add_hold), so the pool
    // cannot evict it between the bake prep and the text_encode that consumes it.
    void bake_loras_for(GenerateParams& req, const std::string& job_id);

    // CPU-only resolve + clean-checkpoint disk LOAD into the SDXLCheckpoint cache, run by the off-GPU
    // load prep stage (StageRole::Prep) AHEAD of the bake/text_encode for every SDXL job so a COLD disk
    // read isn't held on a Busy card. Warms the SAME base_path key prepare_pipeline_for_generate +
    // bake_loras_for look up. Instant when the checkpoint is already resident; no-op for non-SDXL.
    // `job_id` (when given) takes a job-lifetime HOLD on the clean bag — this is what makes the
    // "never evict a master a running job holds" rule true between the prep and the GPU stages.
    void load_checkpoint_for(GenerateParams& req, const std::string& job_id);
    const ClipBPE& clip_tokenizer() const;
    // Anima token preparation of an arbitrary prompt list (a training job's
    // texts). The first `literal` of them are captions, read as literal text;
    // the rest are prompts (previews), prepared exactly as a generation
    // request's prompt is. Entry i of `indices` is the position of prompts[i]
    // in the returned layout.
    std::shared_ptr<const PreparedAnimaText> prepare_anima_prompts(
        const std::vector<std::string>& prompts, std::size_t literal, std::vector<std::size_t>& indices) const;
    void prepare_generate_host(GenerateParams& req, Job& owner);
    std::shared_ptr<PreparedHostStorage> prepare_generate_stage_host(
        const PreparedGenerateHost& prepared, const std::vector<ModelSubkind>& components,
        const LtxTextPreparationPlan* ltx_text_plan = nullptr,
        const HostPreparationStep* additional = nullptr);
    // Scheduler-only warm lookup: no file-content reads, waits or materialisation.
    void try_prepare_sdxl_identity(GenerateJob& job);

    // HOST WARMER — the bot's cache map + readiness hints (host_warmer.hpp).
    HostWarmer& host_warmer() { return *warmer_; }
    const HostWarmer& host_warmer() const { return *warmer_; }
    // Background host-warm of ONE clean SDXL checkpoint, keyed exactly as a job with no VAE override
    // would key it (config_.vae_sdxl_default decides want_embedded_vae) so the produce lands under the
    // key prepare_pipeline_for_generate / load_checkpoint_for look up. Returns the pool's handle.
    ContentKey warm_sdxl_checkpoint_key(const ModelEntry& entry) const;
    std::shared_ptr<ModelBase> warm_sdxl_checkpoint_host(const ModelEntry& entry);
    // Claim-time host-cache gate switch (INI [scheduler], reloadable without a restart).
    void set_cold_policy(bool cold_claim_refuse) {
        cold_claim_refuse_.store(cold_claim_refuse, std::memory_order_relaxed);
    }
    bool cold_claim_refuse() const { return cold_claim_refuse_.load(std::memory_order_relaxed); }
    // Fire the status dirty hook (StatusBroadcaster::notify_dirty) — a landed host load, an
    // eviction, or a warmer state change must be advertised within one frame, not at the 5 s
    // heartbeat. Non-blocking enqueue; safe from any thread, including under the pool mutex.
    void fire_status_dirty();

    // Per-GPU status snapshot for the /gpus endpoint.
    struct WorkerStatus {
        // One resident model entry — synthesised from the GpuLedger.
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
        // the per-worker GpuLedger. Sorted most-recently-used first.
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

    // Atomically replace the runtime-safe placement policy read by workers and
    // refresh the physical-card family caps. Device membership and lane counts
    // remain startup geometry and must match the live dispatcher.
    void reload_gpu_policy(const foxburrow::Config& config);

    // Expand allow_models / deny_models GROUP ALIASES (e.g. `sdxl_checkpoints`) into
    // concrete model names for every worker. Needs the registry, so it can't run during
    // INI parse — call it once after construction (the directory scan completes in the
    // ctor). Without it finalize_gpu_model_gates() was never called at all and a group
    // alias stayed an opaque literal that matched no model, silently inverting the
    // documented meaning of both gates.
    //
    // Re-run on EVERY registry settle (see ModelRegistry::set_on_inventory_settled),
    // because the startup call necessarily precedes hashing: group expansion only
    // sees Ready entries, so on a box with no .fpcache the first call expands every
    // group to nothing and `allow_models = sdxl_checkpoints` would deny every model
    // until restart. `warn` suppresses the "not a known model or group" diagnostic
    // for that first, deliberately-premature pass.
    void finalize_model_gates(bool warn = true);

    // Prepares the host sources of pinned/preload upscalers and background
    // removers. Called once from main, post-carve and post-staging-rings,
    // before the HTTP/WS servers accept work. (A pinned TAGGER is not loaded
    // here: it is seated by SchedulerDriver::seat_taggers, into its card's
    // standing reservation.)
    void warm_pinned_models();

    // THE TAGGING CARDS: CUDA device index -> the tagger its GPU section
    // pins. A card is a tagging card exactly when its section pins a tagger
    // (`pinned = JTP-3`); a card runs one tagger, the first its section names.
    std::map<int, std::string> pinned_taggers() const;
    std::set<int> devices_with_pinned_tagger() const;
    // CUDA devices whose op policy (allow_ops / deny_ops / deny_capabilities)
    // permits `op_tag`.
    std::set<int> devices_allowing_op(const std::string& op_tag) const;

    // The model groups the ModelRegistry does not index — upscalers, taggers,
    // bgremovers, vlms, standalone_vaes. Each is discovered from its own global
    // cache or from a configured directory, so model_groups_for() (which takes
    // only a registry) cannot build them. Public because /status's capability
    // advertisement wants the same roster the gates were expanded against.
    std::map<std::string, std::set<std::string>> non_registry_model_groups() const;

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
        const std::string& vae_identity,
        const std::string& vae_qualifier) const;

    // Snapshot for /status.
    ModelRegistry& registry() { return *registry_; }
    const ModelRegistry& registry() const { return *registry_; }

    // §7.6.2 per-component content payloads for an SDXL checkpoint, read from
    // the .fpcache WITHOUT loading it.
    //
    // This is what Stage::keep_set() needs. A stage must be able to NAME the
    // content it requires while placement is still deciding where to run it —
    // long before the checkpoint is resident anywhere, and possibly on a card
    // that has never seen it. Payloads are persisted at first load, so an
    // as-yet-unloaded checkpoint returns invalid hashes, which correctly match
    // nothing resident.
    // Keyed by config_.inference_dtype internally — the payload cache is
    // dtype-qualified, and a caller passing a different one would silently miss
    // every entry rather than fail.
    SDXLCheckpointPayloads sdxl_payloads_for(std::string_view label) const;
    // checkpoint_cache()/lora_cache()/vae_cache()/ltx_cache() are GONE with the
    // Cache<CachedSafetensors> stores behind them. Open a file with
    // SafetensorsFile::open(); pin it if you need it to outlive the call.
    // Hook the pending-pipeline-drop path onto the checkpoint pools. MUST be
    // called after ModelCache::init(), which runs later than this dispatcher's
    // constructor -- touching the pool before init throws
    // "ModelCache::system() before init()". Without it, a pool eviction leaves
    // the SDXLPipeline holding weights the pool no longer accounts.
    void wire_pool_eviction();

    // sdxl_checkpoint_cache() is GONE. Materialised checkpoints (SDXL clean +
    // baked, and Anima's baked DiT bags) are masters in the [cache-N] pools,
    // reached through load_sdxl_checkpoint_master(). There is no accessor because
    // there is no second store to reach.

    const std::filesystem::path& vlm_dir() const { return config_.vlm_dir; }

    // Resolve and prepare one shared immutable host master on a CPU stage.
    std::shared_ptr<ModelBase> prepare_vlm_host(const std::string& model_name);
    VlmWeightLayout vlm_weight_layout(const std::shared_ptr<ModelBase>& prepared) const;
    CaptionSequencePlan vlm_sequence_plan(const std::shared_ptr<ModelBase>& prepared,
        std::int64_t image_height, std::int64_t image_width, const std::string& system_prompt,
        const std::string& user_prompt, int max_new_tokens) const;
    // GPU binding consumes the prepared master; no source I/O occurs here.
    std::shared_ptr<const VLMModel> load_vlm_pooled(
        torch::Device device, const std::shared_ptr<ModelBase>& prepared);

    // vram_registry(int) is GONE. It handed callers a raw GpuLedger* out of
    // the Dispatcher, which is how /vram, /gpus, /taggers, /upscalers,
    // /bgremovers and main.cpp's ceiling arming all reached past Gpu into the
    // implementation. They go through Gpus::instance().lane(i).card() now, so
    // the card really is the only way to the ledger.

private:
    PreparedGenerateHost resolve_generate_host_(GenerateParams& req);
    std::shared_ptr<const PreparedSdxlWeights> prepare_sdxl_identity(
        const GenerateParams& req, Job& owner, bool cached_only, bool require_bake);
    // Clean loading is shared by preparation and direct execution. Baked pool
    // keys combine verified base content with the exact ordered LoRA identity;
    // no synthetic file path or rounded display signature authorizes reuse.
    SdxlCheckpointLoader make_clean_sdxl_loader(
        std::filesystem::path base_path, torch::Dtype target_dtype, bool want_embedded_vae,
        bool include_unet = true, SdxlHostReadOptions read_options = {},
        std::optional<FileContentIdentity> verified_source = std::nullopt);
    struct Worker {
        // A worker no longer carries a residency handle. It used to take a
        // shared_ptr to the PHYSICAL card's ledger, with a standing warning that
        // every split lane of a cuda_index had to be handed the SAME one -- a
        // per-lane ledger split-brained residency, aliased tokens across lanes,
        // and fenced the shared allocator at 1/N of the card.
        //
        // That whole hazard is gone rather than documented: residency lives in
        // the arena, which is per physical device by construction, and
        // residency_of(cuda_index) is the only way to reach it. There is no
        // handle to pass wrongly.
        Worker(int idx, torch::Device d, GpuConfig g, Dispatcher* p)
            : index(idx), device(d), gpu(std::move(g)), parent(p) {}
        int index;
        torch::Device device;
        GpuConfig gpu;

        // Z-Image / Flux2 pipelines (single-instance per worker).
        std::unordered_map<ModelFamily, std::unique_ptr<Pipeline>> pipelines;

        // SDXL pipelines, one per resident checkpoint. GpuLedger's
        // LRU eviction reclaims VRAM from old checkpoints.
        // INVARIANT: mutated ONLY on this worker's runner thread
        // (ensure_pipeline). Other threads must NOT touch this map.
        std::unordered_map<std::string, std::unique_ptr<SDXLPipeline>> sdxl_pipelines;

        // Checkpoints whose FileCache entry was evicted while this worker held
        // their SDXL pipeline. The eviction callback runs on an unrelated
        // (loader) thread and must not destroy — or even read — sdxl_pipelines
        // (use-after-free + data race vs. the runner). It records stems here;
        // the runner drops the matching pipelines at its next ensure_pipeline,
        // returning their pinned host slots to the pool. Guarded by its mutex.
        std::mutex pending_sdxl_drop_mu;
        std::set<std::string> pending_sdxl_drops;

        // ---- Worker health ----
        // The foxburrow scheduler reads `Quarantined` to mask a card from
        // capacity counts. State is updated externally by the runner /
        // future recovery flow (currently always Healthy).
        enum class Health : int { Healthy = 0, Quarantined = 1 };
        std::atomic<Health> health{Health::Healthy};
        mutable std::mutex health_reason_mu;
        std::string health_reason;
        std::chrono::steady_clock::time_point health_quarantined_at{};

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

    // The family-generic form (D14): the SAME budget formula fed by the
    // family's OWN registered gate coefficient and weights reserve
    // (FamilyTraits), raised to what the fleet's profiles have measured as
    // actually completable within the same budget. Returns 0 for families
    // that advertise no pixels-only ceiling (gate_bpp == 0), cards without
    // residency, or denied ops. Caller must hold w.gpu_mu (shared).
    static std::size_t worker_family_pixel_ceiling_locked(
        const Worker& w, const struct FamilyTraits& t, const char* op_tag);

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
    // One of the burrow's taggers: a tagging card (Gpu, "THE CARD'S TAGGER").
    struct TaggerStatus {
        int gpu = -1;             // the card's first scheduler slot: the index its gpus[] row carries
        int cuda = -1;
        std::string model;
        bool ready = false;       // loaded, and tag jobs placed on it run
        std::size_t queued = 0;   // tag jobs on it now: the one running and those behind it
        std::size_t beside = 0;   // stages of other work running on the same card
    };
    // Every tagging card of the burrow, ready or not.
    std::vector<TaggerStatus> taggers() const;
    // Whether this card's tagger is loaded and takes tag jobs now.
    bool tagger_ready_on(int cuda_index) const;
    // A tagger is loaded somewhere on the burrow (busy or not: tag jobs queue).
    bool tagging_available() const;
    // ... and it is this model (any, when the name is empty).
    bool tagger_model_available(const std::string& tagger_name) const;

    // Empty requests prefer JTP-3, then the first permitted available source.
    // Explicit requests never fall back to a different model.
    std::string resolve_tagger_name(const std::string& requested) const;

    // ---- Live capacity, used by /api/v1/status and the WS status_update
    // broadcaster. The bot consumes this to load-balance across burrows;
    // it's the canonical "what can this daemon actually do right now"
    // primitive.

    // Per-kind concurrency ceiling given the current worker pool. Tag
    // counts lanes permitting an available tagger; upscale/bgremove/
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
    // honest live value is projected from slot_openings(), including durable
    // reservations, policy caps, drain demand and accepted-unplaced work.
    // Tag stays on its own counter.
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
    // Default is the GROSS ceiling (every wire consumer subtracts in-flight
    // itself); pass true only for the accept gate's remaining-slots question.
    std::size_t total_for_capability(const std::string& cap,
                                     bool subtract_running = false) const;
    // Whether every card that could run this work is designated to a training
    // job: of the cards that can run `cap` (as total_for_capability counts
    // them), are allowed `model` (when one is named) and hold lane `pin` (when
    // the job is pinned), at least one exists and all are training. A
    // designated card starts nothing new for other jobs
    // (Gpu::set_training_owner), so such work cannot be placed here for as
    // long as the training runs: it is refused at the door instead of being
    // accepted and left in the pool.
    bool held_by_training(const std::string& cap, const std::string& model, std::optional<int> pin) const;

    // ── Honest Slots (wire v2) ──────────────────────────────────────────
    // One physical admission promise the burrow can back RIGHT NOW. Each
    // group is `count` identical openings, each able to honour exactly one
    // job whose family/kind is in `caps`. A card reveals AT MOST one opening
    // beyond its already-committed work (accept-gated reveal), and the caps
    // are the families whose measured working set still fits the card's book
    // headroom, aren't at a per-type/group cap, and aren't inside a
    // post-bounce hold-down. Identical cap-sets across cards aggregate into
    // one group (maltose idle → "{count:8, caps:[sdxl,anima]}").
    struct SlotGroup {
        std::size_t              count = 0;
        std::vector<std::string> caps;   // sorted, for stable aggregation
    };
    std::vector<SlotGroup> slot_groups() const;

    // The per-CARD form slot_groups() aggregates from: for every physical card
    // with an opening, the caps that opening honours (post fit-filter, post
    // accepted-unplaced trim, post drain rule), its book headroom, and its lane
    // count / free lanes. This is the readiness advert's input (owner directive
    // 5): "GPU ready" = a free lane on a card whose resident set already holds
    // the model, and the caps say whether that lane may run the job's family.
    // Cards with no opening are absent. Keyed by CUDA ordinal.
    struct Opening {
        std::map<std::string, std::size_t> cap_free; // remaining per-family/group seats
        std::vector<std::string> caps;        // empty = card full for every family (or drained)
        std::size_t              headroom_bytes = 0;
        std::size_t              lanes = 0;
        std::size_t              lanes_free = 0;
        // THE TRAINING OPENING. The training capabilities (sdxl_train,
        // anima_train) a run could start on this card NOW, and the lane the
        // bot names in the claim (its `gpu`) to have it there. Not a matter
        // of free lanes: a card is open for training when it is online, has
        // no training job (and none accepted that has no card yet), and
        // neither runs nor holds video. Image jobs on it do not count: the
        // card stops starting new ones the moment it is given to the run, and
        // the ones there finish. Empty: no run can start here now.
        std::vector<std::string> train_caps;
        int                      train_lane = -1;
        // The video families this card may run at all, whatever it is doing
        // now. The bot holds a training run back from a card while a video
        // that was queued before it waits for a card of that kind, and only
        // then: a video this card does not serve is not ahead of the run here.
        std::vector<std::string> video_caps;
    };
    std::map<int, Opening> slot_openings() const;
    // slot_groups() == aggregate_slot_groups(slot_openings()). Exposed so one
    // status frame computes the openings ONCE and derives both slots_v2 and the
    // readiness advert from the same evaluation — slot_openings() runs the
    // planner's fit filter and the drain rule (which logs), and two evaluations
    // per frame both doubled that cost and could disagree within one frame.
    static std::vector<SlotGroup> aggregate_slot_groups(const std::map<int, Opening>& openings);

    // Bot demand hints (wire v2 `demand`): per-family queued-work depths and
    // the top queued model labels. Drives the drain rule in slot_groups() and
    // the learner's additive recovery. Entries older than ~5 s are ignored.
    void set_demand(const std::map<std::string, int>& depths,
                    const std::vector<std::string>& models);
    // Fresh queued depth for a family (0 if none / stale). Thread-safe.
    int demand_for(const std::string& family) const;
    // The top queued model labels the bot last reported (for drain prefetch).
    std::vector<std::string> demand_models() const;

    // Count of authoritative slot_openings that can accept this capability
    // now. Lets the
    // bot enforce sub-capability ceilings — e.g. on a 2-GPU burrow
    // where one card lacks sdxl_hires, dispatching 2 hires jobs in
    // parallel still serializes on the one capable card. With this
    // value the bot can stop dispatching the second hires until the
    // first one frees the sdxl_hires-capable worker.
    std::size_t max_concurrent_for_capability(const std::string& cap) const;
    // Same projection over an openings evaluation the caller already holds
    // (a status frame that also emits slots_v2 from it).
    std::size_t max_concurrent_for_capability(const std::string& cap,
                                              const std::map<int, Opening>& openings) const;

    // Is this capability enabled on ANY card of this burrow, ignoring whether
    // that card is busy right now?
    //
    // The counting accessors above answer "how much capacity is available this
    // instant", which is 0 for a perfectly capable card that happens to be
    // mid-job. That is the wrong question for deciding whether to ADVERTISE a
    // capability at all: a burrow that publishes no h3 lane while its only H3
    // card is busy would read to the bot as a burrow that cannot run H3, and
    // every queued H3 job would be re-classified as structurally unplaceable.
    [[nodiscard]] bool capability_enabled_anywhere(const std::string& cap) const;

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
    std::unique_ptr<ModelRegistry> registry_;

    // Set in the ctor, consumed by wire_pool_eviction() once the pools exist.
    std::function<void(const std::filesystem::path&)> pipeline_drop_;

    // The VLM has no member here any more. It was a Cache<VLMModel> keyed by
    // `<dir>/<name>@<device>` plus a (key -> token+device) side map and its own
    // mutex, because a Cache value has nowhere to keep a registry Token. A
    // DeviceCopy keeps its own, so both are gone rather than relocated.

    std::vector<std::unique_ptr<Worker>> workers_;
    // registries_by_cuda_index_ is GONE. The Dispatcher does not own ledgers any
    // more; each Gpu owns its own and a Worker borrows a handle to its card's.
    // The property that mattered survives and is now structural rather than
    // maintained: the ledger (residency, tokens, budget, allocator fence) is per
    // CARD, never per lane, because one Gpu IS one physical card.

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

    // Bot demand hints (wire v2). Guarded; staleness-expired on read.
    mutable std::mutex demand_mu_;
    std::map<std::string, int> demand_depths_;
    std::vector<std::string>   demand_models_;
    std::chrono::steady_clock::time_point demand_at_{};

    // The bot's cache map / readiness hints (host_warmer.hpp). Process-lifetime,
    // constructed after registry_ (it resolves stems through it).
    std::unique_ptr<HostWarmer> warmer_;
    std::atomic<bool> cold_claim_refuse_{true};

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

    // Per-card, per-FAMILY pixel ceilings (D14): one {capability → pixels}
    // row for every registered family that advertises a gate coefficient and
    // whose capability this worker derives. Same budget arithmetic as
    // worker_generate_pixels but with the family's own coefficient and
    // reserve, raised to the fleet-measured feasible geometry. Empty on
    // out-of-range / warming workers.
    std::vector<std::pair<std::string, std::size_t>>
    worker_family_pixels(int worker_index) const;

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
