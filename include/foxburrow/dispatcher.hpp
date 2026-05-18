#pragma once

#include "foxburrow/component_manager.hpp"
#include "foxburrow/config.hpp"
#include "foxburrow/file_cache.hpp"
#include "foxburrow/job.hpp"
#include "foxburrow/model_family.hpp"
#include "foxburrow/model_registry.hpp"
#include "foxburrow/pipeline.hpp"
#include "foxburrow/sdxl_pipeline.hpp"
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

    std::atomic<bool> stopping_{false};
};

}  // namespace foxburrow
