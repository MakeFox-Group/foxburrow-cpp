#pragma once

#include "foxburrow/component_manager.hpp"
#include "foxburrow/config.hpp"
#include "foxburrow/file_cache.hpp"
#include "foxburrow/job.hpp"
#include "foxburrow/model_family.hpp"
#include "foxburrow/model_registry.hpp"
#include "foxburrow/pipeline.hpp"
#include "foxburrow/sdxl_pipeline.hpp"
#include "foxburrow/stage_scheduler.hpp"
#include "foxburrow/tokenization.hpp"
#include "foxburrow/vram_registry.hpp"

#include <optional>
#include <unordered_map>

#include <torch/torch.h>

#include <atomic>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <string>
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
        c10::ScalarType inference_dtype = c10::kHalf;
        std::filesystem::path tokenizer_vocab;
        std::filesystem::path tokenizer_merges;
        // Z-Image (Qwen3) tokenizer file. Optional — only required when
        // Z-Image generation is requested.
        std::filesystem::path qwen3_tokenizer_json;
    };

    explicit Dispatcher(Config config);
    ~Dispatcher();

    Dispatcher(const Dispatcher&) = delete;
    Dispatcher& operator=(const Dispatcher&) = delete;

    // Submit a job. worker_index < 0 → pick shortest queue (load-balance).
    // worker_index >= 0 → submit specifically to that GPU. Throws
    // std::out_of_range if index is invalid.
    std::future<GeneratedImage> submit(GenerateRequest req, int worker_index = -1,
                                       std::string job_id = "");

    // Stage-DAG variant of submit. Routes the request to the named worker
    // but tells the worker_loop to invoke `invoke(pipe, req)` instead of
    // the default `pipe->generate(req)`. Used by SDXLStageJobCtx to
    // dispatch stage 1 (generate_base_only) and stage 2
    // (generate_hires_from_image) through the same per-worker setup
    // plumbing (model bundle resolution, LoRA stack, progress hooks,
    // active-stage hooks) without forking the loop's setup logic.
    //
    // Batching is disabled for custom-invoke jobs — each one represents
    // a discrete stage with its own input dependencies. worker_index
    // must be >= 0; we do NOT auto-pick because the StageScheduler has
    // already placed this stage.
    std::future<GeneratedImage> submit_with_invoke(
        GenerateRequest req,
        std::function<GeneratedImage(Pipeline*, const GenerateRequest&)> invoke,
        int worker_index,
        std::string job_id = "");

    // Sum of queue depths across all workers.
    std::size_t queue_size() const;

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
        bool draining = false;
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
    };
    std::vector<WorkerStatus> worker_statuses() const;
    std::size_t worker_count() const { return workers_.size(); }

    // Direct access to a worker's per-GPU config (capabilities + tunables).
    // Throws std::out_of_range on bad index. Used by capability gates outside
    // the dispatcher worker loop (e.g. the /tag and /bgremove endpoints).
    //
    // Returns by value (copy under per-worker shared_lock) so concurrent
    // LayoutTransitioner writes don't race partial-read corruption on
    // role/pinned_models containers.
    GpuConfig gpu_config(int worker_index) const;
    torch::Device worker_device(int worker_index) const;
    // Read-only view of the [defaults] section. Used by per-call routes
    // (e.g. /upscale) to resolve per-card defaults the same way the
    // generation worker loop does.
    const DefaultsConfig& defaults() const { return config_.defaults; }
    const Config& config() const { return config_; }

    // Endpoint-aware best-device picker for cross-GPU handoffs.
    // Returns the device of the least-loaded worker whose role matches the
    // request type, falling back across tiers: aux → mixed → primary (for
    // /upscale and friends), or primary → mixed → aux (for /generate).
    // If `model_name` is non-empty, the picker additionally prefers cards
    // that have it pinned (so the hires-fix handoff lands on a card where
    // the upscaler is guaranteed to be warm).
    //
    // Returns torch::Device(kCUDA, worker_index) and worker_index via
    // `out_worker_index` (so the caller can record activity on that worker).
    enum class EndpointKind { Generate, Upscale, Tag, Bgremove };
    torch::Device pick_device_for(EndpointKind ep,
                                  const std::string& model_name = "",
                                  int* out_worker_index = nullptr) const;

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
        const SafetensorsFile* vae_file,
        const std::string& vae_prefix) const;

    // ---- Async job plumbing ------------------------------------------------
    //
    // The Scheduler routes async (foxburrow::Job) work by:
    //   1. assigned()  → bookkeeping + transition to Assigned
    //   2. enqueue_async(worker_index, job_id) → wakes worker's async thread
    //
    // The worker's async thread drains its queue, looks up the Job in the
    // global JobStore, runs the appropriate op, and writes the result back.
    // This runs in parallel with the legacy worker_loop (which still serves
    // sync /generate). Both threads share the GPU; libtorch's allocator
    // serializes them at the CUDA driver layer.

    void enqueue_async(int worker_index, std::string job_id);

    // True while a layout transition is draining this worker. Scheduler
    // skips draining workers when routing new jobs.
    bool worker_draining(int worker_index) const;

    // Apply a LayoutTemplate at runtime — drains affected workers, updates
    // their role + pinned models, evicts caches for non-pinned models, then
    // brings them back online. Returns the number of workers whose role
    // changed. Logs each transition step.
    //
    // Drain timeout per worker: 60 s. If a worker can't drain in time, it
    // skips the role change for that one (the planner will retry on the
    // next tick if traffic patterns warrant).
    int apply_layout(const std::string& template_name,
                     double primary_ratio,
                     double aux_ratio,
                     const std::set<std::string>& aux_pinned_models);

    // Per-worker async-queue depth (for /capacity).
    std::size_t async_queue_depth(int worker_index) const;
    // Sum across all workers.
    std::size_t async_queue_total() const;

    // Snapshot of one worker's async-queue contents — used by the Router
    // to compute predicted-free-time for placement decisions. Copies the
    // job ids out under the worker's lock so the caller doesn't race
    // mutations.
    struct AsyncQueueInfo {
        std::vector<std::string> queued_job_ids;
        bool busy = false;
    };
    AsyncQueueInfo async_queue_info(int worker_index) const;

    // Snapshot for /status.
    ModelRegistry& registry() { return *registry_; }
    const ModelRegistry& registry() const { return *registry_; }
    FileCache& checkpoint_cache() { return *ckpt_cache_; }
    FileCache& lora_cache() { return *lora_cache_; }
    FileCache& vae_cache()  { return *vae_cache_; }

    // Access the per-worker VRAMRegistry (one per CUDA device). Returns
    // nullptr if the index is out of range or the worker is not CUDA-backed.
    VRAMRegistry* vram_registry(int worker_index);

private:
    struct Job {
        GenerateRequest req;
        std::promise<GeneratedImage> result;
        // Carries the JobStore id when an async caller has one. Worker
        // loop publishes it as the thread-local progress hook target so
        // the pipeline's per-step reports flow to set_progress(id, pct).
        // Empty for legacy direct-submit paths (no live progress).
        std::string job_id;
        // Stage-DAG entry point. When non-null, the worker_loop invokes
        // this callable instead of the default SDXLPipeline::generate(req)
        // so the same job/pipeline plumbing (model bundle resolution, LoRA
        // setup, progress + active-stage hooks) can run base-only,
        // hires-from-image, or any future phase function. nullptr means
        // legacy path: pipe->generate(req).
        //
        // Batching with peers is disabled when custom_invoke is set —
        // the closure represents a specific stage with its own input
        // dependencies, not a fungible Generate request. The worker_loop
        // collapses queue scanning to size-1 batches for these jobs.
        std::function<GeneratedImage(Pipeline*, const GenerateRequest&)> custom_invoke;
    };

    struct Worker {
        Worker(int idx, torch::Device d, GpuConfig g, Dispatcher* p)
            : index(idx), device(d), gpu(std::move(g)),
              vram(std::make_unique<VRAMRegistry>(d)), parent(p) {}
        int index;
        torch::Device device;
        GpuConfig gpu;
        std::thread thread;
        std::thread async_thread;
        std::thread stage_thread;

        // Per-device VRAM registry — single source of truth for what's
        // resident on this card. Created in the constructor; installed in
        // the global registry table at Dispatcher construction so aux
        // caches loading on this device can find it.
        std::unique_ptr<VRAMRegistry> vram;

        // Z-Image pipeline is single-instance per worker (no multi-bundle
        // co-residence in v1). Indexed by family for backwards compat.
        std::unordered_map<ModelFamily, std::unique_ptr<Pipeline>> pipelines;
        ModelFamily current_family = ModelFamily::Unknown;

        // SDXL pipelines, one per resident checkpoint. The VRAMRegistry's
        // LRU eviction reclaims VRAM from old checkpoints when a new one
        // doesn't fit alongside the working set. Keyed by checkpoint
        // short-name (matches ModelEntry::name).
        std::unordered_map<std::string, std::unique_ptr<SDXLPipeline>> sdxl_pipelines;

        // Per-worker legacy job queue + sync. Each worker pops only from its
        // own queue so a /gpu/N/generate request is guaranteed to run on N.
        mutable std::mutex q_mu;
        std::condition_variable q_cv;
        std::deque<Job> queue;

        // Async job queue — drained by async_thread. Stores job_ids; the
        // actual Job lives in the global JobStore. The Scheduler pushes here
        // after routing.
        mutable std::mutex async_mu;
        std::condition_variable async_cv;
        std::deque<std::string> async_queue;
        std::atomic<bool> async_busy{false};

        // ---- Worker health ----
        // Healthy  : default; accepts work
        // Quarantined: an unrecoverable error fired on the last job (OOM
        //              that even hard_teardown couldn't fix, a CUDA driver
        //              error, etc.). Stops accepting new work; every
        //              dequeued job fails immediately with "device down".
        //              Capability advertisement to the bot drops to zero so
        //              the bot stops routing here within one push interval.
        //              ONLY cleared by recover_from_quarantine() after a
        //              successful health-probe forward.
        enum class Health : int { Healthy = 0, Quarantined = 1 };
        std::atomic<Health> health{Health::Healthy};
        // Reason string captured when health flipped to Quarantined.
        // Read-only after the transition; reset on recovery. Guarded by
        // health_reason_mu so concurrent readers (status broadcast)
        // see a consistent string.
        mutable std::mutex health_reason_mu;
        std::string health_reason;
        // When the worker entered Quarantined state — for the bot to
        // surface to operators and for the recovery thread to throttle
        // retries.
        std::chrono::steady_clock::time_point health_quarantined_at{};
        // Recovery thread + its wake condvar. Sleeps until health flips
        // to Quarantined (or 30 s elapse as a fallback); then runs
        // hard_teardown → emptyCache → small-tensor probe. On success,
        // flips Health back to Healthy and pings the status broadcaster.
        std::thread health_recovery_thread;
        mutable std::mutex health_mu;
        std::condition_variable health_cv;

        // ---- Tagger fast-path (moderation pipeline) ----
        // A separate lane just for tag jobs. Runs on its own thread + CUDA
        // stream so it can execute concurrently with the main lane (SDXL /
        // upscale / etc.). The central Dispatcher::tagger_dispatch_thread_
        // assigns one job at a time by writing into `tagger_assigned` and
        // notifying `tagger_cv`. After execution the worker clears
        // `tagger_busy` and wakes the dispatcher.
        std::thread tagger_thread;
        mutable std::mutex tagger_mu;
        std::condition_variable tagger_cv;
        std::optional<std::string> tagger_assigned;     // job_id when work pending
        std::atomic<bool> tagger_busy{false};
        // The set of tagger model names this worker has eagerly loaded
        // (pinned in INI). Static after dispatcher construction; readers
        // hold no lock since it's only mutated at startup.
        std::set<std::string> tagger_models_loaded;

        std::atomic<bool> busy{false};

        // Count of Generate jobs routed to this worker via the stage
        // scheduler. Bumped in submit_generate_via_stages, decremented
        // in on_stage_job_done. The scheduler's route() reads it to
        // balance new dispatches across workers — without this counter
        // the scheduler can't see "load" until the stage_thread actually
        // pulls the stage off the queue (after the previous one
        // completes), so 4 simultaneous /generate calls all routed to
        // the same warm worker before any of them started.
        std::atomic<int> stage_pending{0};
        // True while this worker is the dedicated TRT-builder for its arch
        // (one worker per unique sm_arch × sm_count, picked at startup). The
        // request router skips warming-up workers; queued jobs targeted at
        // them block until the build completes.
        std::atomic<bool> warming_up{false};
        // True while a layout transition is draining this worker — the
        // scheduler skips us for new placements until the flag clears.
        std::atomic<bool> draining{false};
        std::atomic<std::uint64_t> jobs_completed{0};

        // Protects gpu (role + pinned_models) so LayoutTransitioner can
        // update them at runtime without races against config readers.
        mutable std::shared_mutex gpu_mu;

        Dispatcher* parent;
    };

    void worker_loop(Worker* w);
    void async_loop(Worker* w);
    void tagger_worker_loop(Worker* w);
    void tagger_dispatch_loop();

    // Worker-health management. quarantine_worker() flips a worker into
    // a state where it advertises zero capacity (so the bot stops
    // routing here) and immediately fails any further dequeued jobs.
    // worker_recovery_loop() runs on a dedicated thread per worker and
    // is the ONLY path back to Healthy: it tears down all non-pinned
    // resident models, drains the caching allocator, and runs a small
    // probe op; success → Healthy + broadcaster dirty. See Worker::Health.
    void quarantine_worker(Worker* w, const std::string& reason);
    void worker_recovery_loop(Worker* w);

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
    // ---- Tagger fast-path public API ----
    // Submit a tag job to the central tagger queue. Returns the chosen
    // worker index (only for diagnostics; the caller polls JobStore for
    // completion). Throws std::runtime_error with a clear message if no
    // GPU is configured for tagging at all (no taggers in any
    // pinned_models). The actual model is resolved from the request's
    // tagger_name; if empty, the first globally-pinned tagger is picked.
    //
    // The dispatcher routes inside its own thread. Submit just appends
    // to the central queue and wakes the dispatcher.
    void enqueue_tag(std::string job_id);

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

    // ---- Live capacity, used by /api/v1/status and the WS status_update
    // broadcaster. The bot consumes this to load-balance across burrows;
    // it's the canonical "what can this daemon actually do right now"
    // primitive.

    // Per-kind concurrency ceiling given the current worker pool. Tag
    // counts cards with at least one pinned tagger; upscale/bgremove/
    // caption count cards advertising the corresponding capability;
    // generate/img2img count cards able to host an SDXL or Z-Image
    // pipeline (sdxl or zimage capability). Workers currently `draining`
    // or `!enabled` are excluded.
    std::size_t max_concurrent(JobKind k) const;

    // Total main-lane parallelism for this burrow. A worker's main async
    // thread serializes Generate / Upscale / Bgremove / Caption — only
    // Tag runs on its own lane (separate thread + CUDA stream). So the
    // honest "how many non-tag jobs can run in parallel" is the count of
    // workers with at least one main-lane capability, *not* the sum of
    // per-kind ceilings. The bot uses this single number to gate all
    // non-tag dispatch into the burrow; tag stays on its own counter.
    // Excludes warming-up / draining workers.
    std::size_t max_concurrent_main_lane() const;

    // Count of workers that declare a specific capability and are
    // ready to take work (excludes warming-up / draining). Lets the
    // bot enforce sub-capability ceilings — e.g. on a 2-GPU burrow
    // where one card lacks sdxl_hires, dispatching 2 hires jobs in
    // parallel still serializes on the one capable card. With this
    // value the bot can stop dispatching the second hires until the
    // first one frees the sdxl_hires-capable worker.
    std::size_t max_concurrent_for_capability(const std::string& cap) const;

    // Stage-scheduler pending count for a worker. Returns 0 if
    // worker_index is out of range. Used by Scheduler::route to load-
    // balance new Generate dispatches across workers — the legacy
    // async_queue_info ignores stage-routed jobs.
    int stage_pending_for(int worker_index) const;

    // Union of all enabled workers' capability sets. Used on `welcome`
    // and in `status_update` so the bot can immediately filter out
    // burrows that simply can't do a given kind (e.g. routing a
    // bgremove request to a burrow without the `bgremove` capability).
    std::set<std::string> capabilities_union() const;

private:
    int pick_worker_for_submit() const;  // load-balance: shortest queue
    // At construction: pick one worker per unique GPU arch and have it
    // background-compile all missing TRT upscaler engines. Workers stay
    // marked `warming_up=true` until their build finishes.
    void start_trt_warmup();

    // Central tagger queue. The dispatch thread drains this and assigns
    // jobs to worker tagger lanes.
    mutable std::mutex tagger_q_mu_;
    std::condition_variable tagger_q_cv_;
    std::deque<std::string> tagger_queue_;
    std::thread tagger_dispatch_thread_;

    Config config_;
    std::unique_ptr<ClipBPE> bpe_;
    std::unique_ptr<struct Qwen3Tokenizer> qwen_tok_;
    std::unique_ptr<ModelRegistry> registry_;
    std::unique_ptr<FileCache>     ckpt_cache_;
    std::unique_ptr<FileCache>     lora_cache_;
    std::unique_ptr<FileCache>     vae_cache_;
    std::vector<std::unique_ptr<Worker>> workers_;

    // TRT warmup threads (one per unique GPU arch needing builds). Joined in
    // ~Dispatcher after stopping_=true.
    std::vector<std::thread> warmup_threads_;

    // Stage-DAG runtime. Generate jobs decompose into stages that the
    // scheduler dispatches to per-worker stage_threads (separate from
    // worker_loop). Constructed in the Dispatcher ctor after the
    // worker pool exists; stopped before workers are joined.
    std::unique_ptr<StageScheduler> stage_scheduler_;

    // job_id → worker_index. Populated by submit_generate_via_stages,
    // consumed by on_stage_job_done / on_stage_job_failed so they
    // decrement the right worker's stage_pending. Lock-free: writes
    // happen on the scheduler thread, reads on stage_thread callbacks.
    mutable std::mutex stage_owner_mu_;
    // For each stage-routed job: who entered it, when, and what model.
    // Used by on_stage_job_done/on_stage_job_failed to decrement the
    // worker's stage_pending counter AND record the runtime against
    // TrafficStats (so the bot's in_flight view stays consistent —
    // without this, the in_flight counter leaks since per-op stages
    // run through worker_loop with custom_invoke, which bypasses the
    // async_loop's on_complete call).
    struct StageJobBookkeeping {
        int                                    worker_index = -1;
        std::string                            model;
        JobKind                                kind = JobKind::Generate;
        std::chrono::steady_clock::time_point  started_at;
    };
    std::unordered_map<std::string, StageJobBookkeeping> stage_owner_;

    std::atomic<bool> stopping_{false};

    // Stage runner — pulls ready stages out of stage_scheduler_ for
    // worker `w` and executes them. Each Worker has its own
    // stage_thread invoking this method.
    void stage_runner_loop(Worker* w);

    // Wired into stage_scheduler_'s on_job_done callback. Receives
    // the StageGraph after its result_stage_id completes, pulls the
    // result tensor out of the bus, encodes PNG, and writes it back
    // to the JobStore for the WS layer to deliver.
    void on_stage_job_done(const std::string& job_id, StageGraph& graph);
    void on_stage_job_failed(const std::string& job_id, const std::string& error);

public:
    // Submit a Generate job through the stage scheduler instead of the
    // legacy per-worker queue. The Scheduler::route() pick determines
    // which worker the gen stage is pinned to (preserves existing
    // capability + locality scoring). The actual SDXLPipeline used
    // for the call is the one already loaded on that worker for the
    // requested checkpoint — ensure_pipeline() is invoked inside the
    // stage's run() the same way the legacy worker_loop did.
    //
    // Returns false if the job isn't a Generate or has been cancelled.
    bool submit_generate_via_stages(const std::string& job_id, int worker_index);

    // Whether the named SDXL checkpoint can be routed through the
    // stage-DAG path (i.e. it resolves to a SDXL ModelEntry, and the
    // stage builder + worker_loop integration is wired up).
    // Used by Scheduler::route() to pick the entry-point capability —
    // SDXL-with-stages uses base-stage cap (`sdxl`) so the base sample
    // can land on either sdxl-capable card; legacy paths need
    // _hires-promoted caps. Returns false for Z-Image, future
    // families, and unknown models.
    bool has_sdxl_stage_path_for(const std::string& model_name) const;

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
        // "sd15_checkpoints", "zimage_components"). Each value is a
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
