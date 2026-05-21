#include "foxburrow/dispatcher.hpp"
#include "foxburrow/sdxl_stages.hpp"
#include "foxburrow/zimage_stages.hpp"

#include "foxburrow/clip_g.hpp"
#include "foxburrow/clip_l.hpp"
#include "foxburrow/image_ops.hpp"
#include "foxburrow/job_store.hpp"
#include "foxburrow/png_writer.hpp"
#include "foxburrow/qwen3_tokenizer.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/sdxl_pipeline.hpp"
#include "foxburrow/traffic_stats.hpp"
#include "foxburrow/unet.hpp"
#include "foxburrow/upscale_op.hpp"
#include "foxburrow/bgremover_cache.hpp"
#include "foxburrow/tagger_cache.hpp"
#include "foxburrow/vlm_cache.hpp"
#include "foxburrow/upscaler_cache.hpp"
#include "foxburrow/vae.hpp"
#include "foxburrow/vae_cache.hpp"
#include "foxburrow/zimage_pipeline.hpp"
#include "foxburrow/flux2_pipeline.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace foxburrow {

Dispatcher::Dispatcher(Config config) : config_(std::move(config)) {
    if (config_.devices.empty()) {
        throw std::invalid_argument("Dispatcher: no devices");
    }

    spdlog::info("dispatcher: loading CLIP BPE tokenizer from {}", config_.tokenizer_vocab.string());
    bpe_ = std::make_unique<ClipBPE>(
        ClipBPE::load(config_.tokenizer_vocab, config_.tokenizer_merges));

    if (!config_.qwen3_tokenizer_json.empty()) {
        spdlog::info("dispatcher: loading Qwen3 tokenizer from {}",
                     config_.qwen3_tokenizer_json.string());
        qwen_tok_ = std::make_unique<Qwen3Tokenizer>(
            Qwen3Tokenizer::load(config_.qwen3_tokenizer_json));
    }

    ckpt_cache_ = std::make_unique<FileCache>(config_.checkpoint_cache_bytes);
    lora_cache_ = std::make_unique<FileCache>(config_.lora_cache_bytes);
    vae_cache_  = std::make_unique<FileCache>(config_.vae_cache_bytes);

    // When the checkpoint FileCache evicts a file, the SDXLPipeline that
    // owns that checkpoint (in worker.sdxl_pipelines) is the long-lived
    // ref keeping the SafetensorsFile alive — which keeps its pinned host
    // slot occupied. Drop those pipelines synchronously so the slot
    // returns to the pool for the next load.
    ckpt_cache_->set_on_evict([this](const std::filesystem::path& path) {
        const std::string stem = path.stem().string();
        for (auto& w : workers_) {
            // Guarded by the same q_mu the worker uses to mutate sdxl_pipelines.
            std::lock_guard lk(w->q_mu);
            auto it = w->sdxl_pipelines.find(stem);
            if (it == w->sdxl_pipelines.end()) continue;
            spdlog::info("worker[{}]: dropping stale SDXL pipeline for '{}' (file evicted from ckpt_cache)",
                         w->index, stem);
            // unique_ptr dtor → ComponentManager dtor → weights_ ref drops →
            // if file_cache already erased its entry, this is the last ref →
            // SafetensorsFile destructor → pinned slot returns to the pool.
            w->sdxl_pipelines.erase(it);
        }
    });

    ModelRegistry::Config rcfg;
    rcfg.checkpoint_dirs = config_.checkpoint_dirs;
    rcfg.lora_dirs       = config_.lora_dirs;
    rcfg.zimage_dirs     = config_.zimage_dirs;
    rcfg.flux2_dirs      = config_.flux2_dirs;
    rcfg.hasher_threads  = config_.hasher_threads;
    registry_ = std::make_unique<ModelRegistry>(std::move(rcfg));
    registry_->start();

    // Publish upscaler dirs to the process-global cache. Lazy-load on demand.
    global_upscaler_cache().set_dirs(config_.upscaler_dirs);
    if (!config_.upscaler_dirs.empty()) {
        auto names = global_upscaler_cache().available_names();
        spdlog::info("dispatcher: {} upscaler(s) discovered: {}",
                     names.size(),
                     [&]{ std::string s; for (auto& n : names) { if (!s.empty()) s += ", "; s += n; } return s; }());
    }
    // Same for taggers.
    global_tagger_cache().set_dirs(config_.tagger_dirs);
    if (!config_.tagger_dirs.empty()) {
        auto names = global_tagger_cache().available_names();
        spdlog::info("dispatcher: {} tagger(s) discovered: {}",
                     names.size(),
                     [&]{ std::string s; for (auto& n : names) { if (!s.empty()) s += ", "; s += n; } return s; }());
    }
    // Same for bgremovers.
    global_bgremover_cache().set_dirs(config_.bgremover_dirs);
    if (!config_.bgremover_dirs.empty()) {
        auto names = global_bgremover_cache().available_names();
        spdlog::info("dispatcher: {} bgremover(s) discovered: {}",
                     names.size(),
                     [&]{ std::string s; for (auto& n : names) { if (!s.empty()) s += ", "; s += n; } return s; }());
    }
    // VLM (JoyCaption) — single hardcoded model under `vlm_dir`.
    if (!config_.vlm_dir.empty()) {
        global_vlm_cache().set_model_dir(config_.vlm_dir);
        spdlog::info("dispatcher: VLM dir set to {}", config_.vlm_dir.string());
    }

    // Apply per-card pinning: foxburrow.ini may list model stems that must
    // stay resident on a specific GPU forever. We pin them in the cache
    // ahead of time so they get protected from LRU/whole-slot evictions.
    for (std::size_t i = 0; i < config_.devices.size(); ++i) {
        const auto& dev = config_.devices[i];
        const auto& gcfg = i < config_.per_gpu.size() ? config_.per_gpu[i] : GpuConfig{};
        for (const auto& m : gcfg.pinned_models) {
            // Route pin to whichever cache owns this model name. A name
            // could in principle exist in multiple caches; we pin in all
            // matching ones so the operator can name freely in INI.
            const auto upscalers = global_upscaler_cache().available_names();
            if (std::find(upscalers.begin(), upscalers.end(), m) != upscalers.end()) {
                global_upscaler_cache().pin_model(m, dev);
                spdlog::info("dispatcher: pinned upscaler '{}' on {}", m, dev.str());
            }
            const auto taggers = global_tagger_cache().available_names();
            if (std::find(taggers.begin(), taggers.end(), m) != taggers.end()) {
                global_tagger_cache().pin_model(m, dev);
                spdlog::info("dispatcher: pinned tagger '{}' on {}", m, dev.str());
            }
            const auto bgrs = global_bgremover_cache().available_names();
            if (std::find(bgrs.begin(), bgrs.end(), m) != bgrs.end()) {
                global_bgremover_cache().pin_model(m, dev);
                spdlog::info("dispatcher: pinned bgremover '{}' on {}", m, dev.str());
            }
        }
    }

    // One worker per CUDA device. Each worker has its own job queue so
    // `submit(req, worker_index)` is binding — the targeted GPU runs the job.
    // Pipelines are lazily created when a request of a given family arrives.
    workers_.reserve(config_.devices.size());
    int idx = 0;
    for (const auto& dev : config_.devices) {
        GpuConfig gcfg;
        if (idx < static_cast<int>(config_.per_gpu.size())) {
            gcfg = config_.per_gpu[idx];
        } else {
            // No config = unrestricted: empty allow_ops means "all ops
            // permitted". compute_derived_caps then advertises every
            // capability the operator catalog supports.
            compute_derived_caps(gcfg);
        }
        spdlog::info("dispatcher: registering worker[{}] on {} ({}); caps={{{}}}",
                     idx, dev.str(),
                     gcfg.name.empty() ? "<unnamed>" : gcfg.name,
                     [&]{ std::string s; for (auto& c : gcfg.capabilities_derived)
                          { if (!s.empty()) s += ","; s += c; } return s; }());
        auto w = std::make_unique<Worker>(idx, dev, std::move(gcfg), this);
        workers_.push_back(std::move(w));
        ++idx;
    }

    // Install each worker's VRAMRegistry in the global table so caches
    // loading on this device (UpscalerCache, TaggerCache, BgremoverCache,
    // vae_cache) can find it from any thread.
    for (auto& w : workers_) {
        install_vram_registry(w->vram.get());
    }

    // Stage-DAG runtime: construct AFTER workers_ is populated (the
    // GpuConfigResolver closure captures workers_ by reference). The
    // scheduler runs as a global pool; per-worker stage_threads pull
    // from it. Hooked up to JobStore via on_stage_job_done /
    // on_stage_job_failed so completion flows back through the same
    // result-delivery path as the legacy async_loop.
    stage_scheduler_ = std::make_unique<StageScheduler>(
        [this](int worker_index) -> GpuConfig {
            if (worker_index < 0 ||
                worker_index >= static_cast<int>(workers_.size()))
                return GpuConfig{};
            std::shared_lock lk(workers_[worker_index]->gpu_mu);
            return workers_[worker_index]->gpu;
        },
        // Fit resolver: can a stage's predicted footprint fit on this
        // worker? Combines live free VRAM with evictable non-pinned
        // cached state (worst case we'd reclaim it on demand). A
        // worker that's warming/draining is excluded.
        //
        // Note: we do NOT gate on busy here. A busy worker still
        // qualifies as a future home for a stage; the stage_thread's
        // pull_next blocks on cv, and the worker will pick the stage
        // up when it's free. Gating on busy would cause pull_next to
        // return null (no candidate) and then NOT get re-notified when
        // busy clears — that's a wakeup gap that strands the stage.
        // Eviction is per-stage at execution time (the pipeline's
        // ensure_vram_for_stage handles it); we just need to confirm
        // it's POSSIBLE for the stage to ever fit.
        [this](int worker_index, std::size_t predicted_bytes) -> bool {
            if (worker_index < 0
                || worker_index >= static_cast<int>(workers_.size()))
                return false;
            auto* w = workers_[worker_index].get();
            if (w->warming_up.load()) return false;
            if (w->draining.load())   return false;
            if (!w->vram) {
                // Non-CUDA worker — we don't track VRAM. Always say yes.
                return true;
            }
            const std::size_t free_now = w->vram->free_vram();
            std::size_t evictable = 0;
            for (const auto& e : w->vram->snapshot()) {
                if (!e.pinned) evictable += e.bytes;
            }
            const bool fits = (free_now + evictable) >= predicted_bytes;
            if (!fits) {
                spdlog::debug("fit[{}]: NO ({} MiB need > free {} + evict {} MiB)",
                              worker_index,
                              predicted_bytes / (1024 * 1024),
                              free_now / (1024 * 1024),
                              evictable / (1024 * 1024));
            }
            return fits;
        },
        // worker_count_fn
        [this]() -> int { return static_cast<int>(workers_.size()); },
        // cost_resolver: combine residency + queue + estimated runtime
        // into a single placement score (the lower, the better).
        [this](int wi, const Stage& stage)
            -> std::optional<StageScheduler::PlacementCost>
        {
            if (wi < 0 || wi >= static_cast<int>(workers_.size()))
                return std::nullopt;
            auto* w = workers_[wi].get();
            if (w->warming_up.load() || w->draining.load()) return std::nullopt;

            // Gates already checked in pick_for_worker_locked; this
            // resolver assumes the worker is a legal candidate and
            // just produces the cost.
            StageScheduler::PlacementCost c;

            // PCIe Gen3 ceiling, in MB/ms. The user's box runs on
            // Gen3 for the foreseeable future (see memory:
            // project-foxburrow-pcie-constraint). 5.7 GB/s = 5.7 MB/ms.
            constexpr double pcie_mb_per_ms = 5.7;

            // bytes_to_load: sum of needed_models that are NOT
            // already resident on this card.
            std::size_t bytes_to_load = 0;
            for (const auto& mid : stage.needed_models) {
                auto residency = this->residency_of(mid);
                bool here = false;
                for (const auto& r : residency) {
                    if (r.worker_index == wi) { here = true; break; }
                }
                if (!here) {
                    // Approximate the load cost using the model's
                    // largest known residency elsewhere; fall back to
                    // a rough per-component default if we've never
                    // seen this model.
                    std::size_t guess = 0;
                    for (const auto& r : residency) {
                        guess = std::max(guess, r.bytes_resident);
                    }
                    if (guess == 0) {
                        // Heuristic guesses (rough): SDXL UNet ~5 GB,
                        // CLIP-L ~250 MB, CLIP-G ~1.3 GB, VAE ~320 MB,
                        // upscaler ~150 MB, tagger ~1 GB.
                        const auto dot = mid.find('.');
                        const std::string subkind = (dot != std::string::npos)
                            ? mid.substr(dot + 1) : "";
                        if      (subkind == "unet")    guess = 5ULL  * 1024 * 1024 * 1024;
                        else if (subkind == "clip_g") guess = 1300ULL * 1024 * 1024;
                        else if (subkind == "clip_l") guess = 250ULL  * 1024 * 1024;
                        else if (subkind == "vae")    guess = 320ULL  * 1024 * 1024;
                        else                          guess = 500ULL  * 1024 * 1024;
                    }
                    bytes_to_load += guess;
                }
            }
            c.bytes_to_load = static_cast<double>(bytes_to_load);

            // run_time_ms: prefer TrafficStats per-(op, model, worker)
            // if we have ≥ 5 samples; else use the stage's static
            // estimate. We approximate by reusing the existing
            // per-JobKind series for now — proper per-op series
            // are a follow-up. The static estimate is what the DAG
            // builder put on the Stage at submit time.
            c.run_time_ms = stage.predicted_ms;

            // queue_wait_ms: time until this worker's stage_thread can
            // actually start the op. We use the busy/async flags, NOT
            // the job-level stage_pending counter — that counter is
            // bumped per-job in submit_generate_via_stages and stays
            // at 1 for the whole duration of the job's DAG even though
            // most of the stages run on OTHER workers. Using it here
            // would penalize the entry worker for the entire job
            // lifetime and starve actual idle workers.
            {
                double wait = 0.0;
                if (w->busy.load() || w->async_busy.load()) {
                    // ~half of one op's remaining time is the
                    // expectation-value heuristic for a stage of
                    // unknown age; tune if we ever get per-stage
                    // start-time tracking.
                    wait += stage.predicted_ms * 0.5;
                }
                {
                    std::lock_guard lk(w->async_mu);
                    wait += static_cast<double>(w->async_queue.size())
                            * stage.predicted_ms;
                }
                c.queue_wait_ms = wait;
            }

            // input_xfer_ms — for inputs from the StageBus, we'd
            // need to know each input's bytes and current device.
            // The StageBus tracks publish device but not bytes (yet).
            // Approximation for v1: 0. A follow-up commit can wire
            // per-input bytes through Stage::inputs.
            c.input_xfer_ms = 0.0;

            // Eviction cost: if running this stage on this worker would
            // require evicting other models, those evictions create future
            // reload work the next time anyone needs the evicted model.
            // We charge that reload cost against this placement's score.
            //
            // Memory accounting: stage.predicted_bytes ALREADY includes
            // the stage's weights (whether resident or not). bytes_to_load
            // counts only the missing-weight PCIe cost — it's a SCORE
            // input, not an additive memory cost. Double-counting them
            // (as the previous version did) made stage.predicted_bytes
            // appear ~2× larger than reality and falsely rejected workers
            // with enough free VRAM. The fit check needs predicted_bytes
            // ONLY, compared against free_now and evictable bytes.
            //
            // estimate_eviction returns sufficient=false when no subset
            // of evictables can cover the deficit. That CAN happen
            // legitimately (e.g. a stage bigger than the whole GPU after
            // unloading everything). In that case we reject the worker
            // so the scheduler doesn't assign-then-OOM.
            double eviction_cost_ms = 0.0;
            if (w->vram) {
                const std::size_t free_now = w->vram->free_vram();
                if (stage.predicted_bytes > free_now) {
                    const std::size_t deficit = stage.predicted_bytes - free_now;
                    auto est = w->vram->estimate_eviction(
                        deficit,
                        /*hard_active=*/{},
                        /*soft_active=*/{});
                    if (!est.sufficient && stage.predicted_bytes > 0) {
                        spdlog::debug("cost[{}]: REJECT — predicted {} MiB > "
                                      "free {} + evictable {} MiB",
                                      wi,
                                      stage.predicted_bytes / (1024 * 1024),
                                      free_now / (1024 * 1024),
                                      est.bytes_freeable / (1024 * 1024));
                        return std::nullopt;
                    }
                    eviction_cost_ms = est.reload_cost_ms;
                }
            }
            c.eviction_cost_ms = eviction_cost_ms;

            // Composite score. Convert bytes_to_load into ms via PCIe
            // bandwidth, then sum everything. eviction_cost_ms is the
            // reload-on-next penalty for components THIS choice would
            // evict; it makes the scheduler prefer:
            //   1. Idle warm cards (load=0, evict=0, queue=0)
            //   2. Busy warm cards if eviction-elsewhere is more
            //      expensive than waiting here
            //   3. Cold cards before evict-thrashing a warm one
            const double load_ms = c.bytes_to_load
                / (pcie_mb_per_ms * 1024.0 * 1024.0);
            c.score = load_ms + c.queue_wait_ms + c.input_xfer_ms
                    + c.run_time_ms + c.eviction_cost_ms;
            spdlog::debug("cost[{}]: stage={} score={:.0f}ms "
                          "(load={:.0f} + wait={:.0f} + xfer={:.0f} "
                          "+ run={:.0f} + evict={:.0f})",
                          wi, stage.id, c.score,
                          load_ms, c.queue_wait_ms, c.input_xfer_ms,
                          c.run_time_ms, c.eviction_cost_ms);
            return c;
        });
    stage_scheduler_->set_job_done_callback(
        [this](const std::string& jid, StageGraph& g) {
            this->on_stage_job_done(jid, g);
        });
    stage_scheduler_->set_job_failed_callback(
        [this](const std::string& jid, const std::string& err) {
            this->on_stage_job_failed(jid, err);
        });

    for (auto& w : workers_) {
        w->thread = std::thread(&Dispatcher::worker_loop, this, w.get());
        w->async_thread = std::thread([this, p = w.get()]{ this->async_loop(p); });
        w->tagger_thread = std::thread([this, p = w.get()]{ this->tagger_worker_loop(p); });
        w->stage_thread = std::thread([this, p = w.get()]{
            this->stage_runner_loop(p);
        });
        // Health recovery thread. Sleeps until a worker goes
        // Quarantined; then attempts teardown+probe. Cheap (just blocks
        // on a condvar when nothing is wrong).
        w->health_recovery_thread = std::thread(
            [this, p = w.get()]{ this->worker_recovery_loop(p); });
    }

    // Eager-load pinned + preload models on each worker. A name is routed
    // to whichever cache claims it (upscaler / tagger / bgremover) — the
    // operator names the model and the dispatcher picks the cache. The two
    // lists differ only in eviction policy: pinned was pin_model()'d above
    // so the LRU treats it as never-evict; preload is evictable when VRAM
    // gets tight. Both share the same load path here.
    //
    // Taggers run a tiny warmup forward to allocate cuDNN/SDPA workspaces
    // before any real request lands (otherwise a workspace alloc can race
    // with an in-flight SDXL step and OOM the card). Upscalers pay their
    // TRT compile cost separately in start_trt_warmup() below. Bgremovers
    // skip warmup — first forward is cheap.
    //
    // Failures are best-effort: the dispatcher logs and continues so a
    // single bad model doesn't keep the daemon from booting.
    for (auto& w : workers_) {
        std::set<std::string> upscalers_avail;
        std::set<std::string> taggers_avail;
        std::set<std::string> bgrs_avail;
        try { for (auto& n : global_upscaler_cache().available_names())  upscalers_avail.insert(n); } catch (...) {}
        try { for (auto& n : global_tagger_cache().available_names())    taggers_avail.insert(n); } catch (...) {}
        try { for (auto& n : global_bgremover_cache().available_names()) bgrs_avail.insert(n); } catch (...) {}

        std::vector<std::pair<std::string, std::string>> to_load;
        for (const auto& m : w->gpu.pinned_models)  to_load.emplace_back(m, "pinned");
        for (const auto& m : w->gpu.preload_models) to_load.emplace_back(m, "preload");

        for (const auto& [m, mode] : to_load) {
            if (taggers_avail.count(m)) {
                spdlog::info("dispatcher: eager-loading tagger '{}' on {} ({})",
                             m, w->device.str(), mode);
                try {
                    {
                        c10::cuda::CUDAGuard g(w->device);
                        auto tagger = global_tagger_cache().get(m, w->device);
                        torch::cuda::synchronize(w->device.index());
                        auto dummy = torch::zeros({64, 64, 4},
                            torch::TensorOptions().dtype(at::kByte).device(torch::kCPU));
                        (void)tagger->forward_image(dummy, w->device, c10::kHalf);
                        torch::cuda::synchronize(w->device.index());
                    }
                    w->tagger_models_loaded.insert(m);
                    spdlog::info("dispatcher: tagger '{}' ready on {} (warmup done)",
                                 m, w->device.str());
                } catch (const std::exception& e) {
                    spdlog::warn("dispatcher: failed to eager-load tagger '{}' on {}: {} — "
                                 "this tagger will NOT be available on this GPU",
                                 m, w->device.str(), e.what());
                    if (w->device.is_cuda()) (void)cudaGetLastError();
                }
                continue;
            }
            if (upscalers_avail.count(m)) {
                spdlog::info("dispatcher: eager-loading upscaler '{}' on {} ({})",
                             m, w->device.str(), mode);
                try {
                    {
                        c10::cuda::CUDAGuard g(w->device);
                        (void)global_upscaler_cache().get(m, w->device);
                        torch::cuda::synchronize(w->device.index());
                    }
                    spdlog::info("dispatcher: upscaler '{}' ready on {}",
                                 m, w->device.str());
                } catch (const std::exception& e) {
                    spdlog::warn("dispatcher: failed to eager-load upscaler '{}' on {}: {} — "
                                 "will retry lazily on first /jobs/upscale",
                                 m, w->device.str(), e.what());
                    if (w->device.is_cuda()) (void)cudaGetLastError();
                }
                continue;
            }
            if (bgrs_avail.count(m)) {
                spdlog::info("dispatcher: eager-loading bgremover '{}' on {} ({})",
                             m, w->device.str(), mode);
                try {
                    {
                        c10::cuda::CUDAGuard g(w->device);
                        (void)global_bgremover_cache().get(m, w->device);
                        torch::cuda::synchronize(w->device.index());
                    }
                    spdlog::info("dispatcher: bgremover '{}' ready on {}",
                                 m, w->device.str());
                } catch (const std::exception& e) {
                    spdlog::warn("dispatcher: failed to eager-load bgremover '{}' on {}: {} — "
                                 "will retry lazily on first /jobs/bgremove",
                                 m, w->device.str(), e.what());
                    if (w->device.is_cuda()) (void)cudaGetLastError();
                }
                continue;
            }
            spdlog::warn("dispatcher: {} model '{}' on {} did not match any "
                         "discovered upscaler / tagger / bgremover — IGNORED",
                         mode, m, w->device.str());
        }
    }

    // Spin up the central tagger dispatch thread after workers + eager
    // loads are settled.
    tagger_dispatch_thread_ = std::thread([this]{ this->tagger_dispatch_loop(); });

    // Kick off the TRT warmup builder threads BEFORE returning so any /upscale
    // request that arrives shortly after startup sees the `warming_up` flag
    // and either waits or routes elsewhere.
    start_trt_warmup();
}

Dispatcher::~Dispatcher() {
    stopping_ = true;
    for (auto& w : workers_) {
        {
            std::lock_guard lock(w->q_mu);
            w->q_cv.notify_all();
        }
        {
            std::lock_guard lock(w->async_mu);
            w->async_cv.notify_all();
        }
        {
            std::lock_guard lock(w->tagger_mu);
            w->tagger_cv.notify_all();
        }
        // Wake the health-recovery thread so it can observe stopping_
        // and exit. The recovery loop predicate checks stopping_ when
        // its cv wakes up.
        {
            std::lock_guard lock(w->health_mu);
            w->health_cv.notify_all();
        }
    }
    // Wake the tagger dispatch thread too.
    {
        std::lock_guard lock(tagger_q_mu_);
        tagger_q_cv_.notify_all();
    }
    // Stop the stage scheduler before joining workers — its pull_next
    // call blocks workers' stage_thread on its cv, and stop() wakes
    // them so they can exit cleanly.
    if (stage_scheduler_) stage_scheduler_->stop();
    for (auto& w : workers_) {
        if (w->thread.joinable())                  w->thread.join();
        if (w->async_thread.joinable())            w->async_thread.join();
        if (w->tagger_thread.joinable())           w->tagger_thread.join();
        if (w->stage_thread.joinable())            w->stage_thread.join();
        if (w->health_recovery_thread.joinable())  w->health_recovery_thread.join();
    }
    if (tagger_dispatch_thread_.joinable()) tagger_dispatch_thread_.join();
    for (auto& t : warmup_threads_) {
        if (t.joinable()) t.join();
    }
    // Drop the registries from the global table BEFORE destroying Workers,
    // so anything still holding the global pointer fails fast instead of
    // racing on dangling memory.
    for (auto& w : workers_) {
        uninstall_vram_registry(w->vram.get());
    }
}

VRAMRegistry* Dispatcher::vram_registry(int worker_index) {
    if (worker_index < 0 || worker_index >= static_cast<int>(workers_.size())) {
        return nullptr;
    }
    return workers_[worker_index]->vram.get();
}

void Dispatcher::start_trt_warmup() {
    // TRT support was removed 2026-05-20. Upscalers run libtorch-only
    // now — no on-disk plan cache, no engine builds, no warmup phase.
    // Function kept as a no-op so the call site in start() doesn't
    // need to drop too.
}

torch::Device Dispatcher::pick_device_for(EndpointKind ep,
                                           const std::string& model_name,
                                           int* out_worker_index) const
{
    // Preference order per endpoint:
    //   Generate            : primary → mixed → aux
    //   Upscale/Tag/Bgremove: aux → mixed → primary
    const bool is_generate = (ep == EndpointKind::Generate);
    auto rank = [&](GpuRole r) {
        if (is_generate) {
            return r == GpuRole::Primary ? 0 : (r == GpuRole::Mixed ? 1 : 2);
        } else {
            return r == GpuRole::Aux ? 0 : (r == GpuRole::Mixed ? 1 : 2);
        }
    };

    int best = -1;
    int best_rank = 99;
    std::size_t best_load = std::numeric_limits<std::size_t>::max();
    bool best_pinned = false;
    for (std::size_t i = 0; i < workers_.size(); ++i) {
        const auto& w = workers_[i];
        if (w->warming_up.load()) continue;

        const int r = rank(w->gpu.role);
        const bool pinned_here = !model_name.empty()
            && w->gpu.pinned_models.count(model_name) > 0;
        std::size_t load;
        {
            std::lock_guard lock(w->q_mu);
            load = w->queue.size() + (w->busy.load() ? 1 : 0);
        }
        // Picking order: pinned-for-this-model first, then preferred tier,
        // then shortest queue.
        const bool better =
            (pinned_here && !best_pinned)
            || (pinned_here == best_pinned && r < best_rank)
            || (pinned_here == best_pinned && r == best_rank && load < best_load);
        if (better) {
            best = static_cast<int>(i);
            best_rank = r;
            best_load = load;
            best_pinned = pinned_here;
        }
    }
    if (best < 0) {
        // All warming up — fall back to worker 0. Caller will queue and wait.
        best = 0;
    }
    if (out_worker_index) *out_worker_index = best;
    return workers_[best]->device;
}

std::optional<torch::Device> Dispatcher::find_aux_for_model(
    const std::string& model_name) const
{
    if (model_name.empty()) return std::nullopt;
    for (const auto& w : workers_) {
        if (w->warming_up.load()) continue;
        if (w->gpu.role != GpuRole::Aux && w->gpu.role != GpuRole::Mixed) continue;
        if (w->gpu.pinned_models.count(model_name) == 0) continue;
        return w->device;
    }
    return std::nullopt;
}

namespace {

// Bytes that COULD be freed on a device by evicting non-pinned entries —
// excludes those marked as the target model so the algo doesn't propose
// evicting what we're trying to use.
std::size_t evictable_bytes_on(const VRAMRegistry* reg,
                               const std::function<bool(torch::Device)>& /*unused*/,
                               torch::Device /*device*/)
{
    if (!reg) return 0;
    std::size_t evictable = 0;
    for (const auto& e : reg->snapshot()) {
        if (e.pinned) continue;
        evictable += e.bytes;
    }
    return evictable;
}

}  // namespace

std::optional<torch::Device> Dispatcher::find_placement_for(
    std::size_t predicted_bytes,
    const std::string& required_capability,
    std::function<bool(torch::Device)> is_resident,
    std::optional<torch::Device> preferred_local) const
{
    auto free_on = [](torch::Device d) -> std::size_t {
        if (!d.is_cuda()) return SIZE_MAX;
        c10::cuda::CUDAGuard guard(d);
        std::size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
        return free_b;
    };

    struct Cand {
        int          tier;          // 1..4, lower is better
        torch::Device device;
        std::size_t  queue;
        std::size_t  free_now;
        std::size_t  evictable;
        std::size_t  eviction_needed;  // bytes we'd have to evict
        bool         is_local;
    };
    std::vector<Cand> cands;
    cands.reserve(workers_.size());

    for (std::size_t i = 0; i < workers_.size(); ++i) {
        const auto& w = workers_[i];
        if (!w->device.is_cuda()) continue;
        if (w->warming_up.load()) continue;
        if (w->draining.load()) continue;
        if (!required_capability.empty() &&
            !gpu_has_capability(w->gpu, required_capability)) continue;

        const std::size_t free_now = free_on(w->device);
        // Evictable bytes are only safely reclaimable if the worker is
        // currently IDLE. A busy worker (async_busy or worker_loop busy)
        // has live tensors in those non-pinned entries — yanking them
        // would crash the in-flight job. So "busy" workers contribute 0
        // evictable bytes from the placement perspective.
        const bool truly_idle = !w->async_busy.load() && !w->busy.load();
        const std::size_t evictable = (w->vram && truly_idle)
            ? evictable_bytes_on(w->vram.get(), is_resident, w->device)
            : 0;
        const std::size_t queue = async_queue_depth(static_cast<int>(i));
        const bool resident = is_resident && is_resident(w->device);
        const bool is_local = preferred_local && *preferred_local == w->device;

        // Tiering for placement. Resident is a HUGE win because it saves
        // a model-load transfer over PCIe (plus engine deserialization,
        // cuDNN init, etc.). We even prefer evicting cached-but-idle
        // state on a resident card over loading the model fresh on a
        // not-resident card — the eviction is cheap (idle cache lines
        // get reloaded later from the host-pinned safetensors, no
        // network round-trip), while a fresh model load on the wrong
        // card means transferring weights AND building a new TRT
        // engine.
        //
        // Tier 1: resident + idle + fits in current free
        // Tier 2: resident + can-evict-idle-to-fit
        // Tier 3: resident + fits but queued/busy (will wait briefly)
        // Tier 4: not resident, fits in current free
        // Tier 5: not resident, needs eviction
        // (busy resident card that can't fit even with eviction → skip)
        const bool fits = free_now >= predicted_bytes;
        const bool can_evict_to_fit = free_now + evictable >= predicted_bytes;
        int tier;
        std::size_t eviction_needed = 0;
        if (resident && fits && truly_idle)         tier = 1;
        else if (resident && truly_idle && can_evict_to_fit) {
            tier = 2;
            eviction_needed = predicted_bytes - free_now;
        }
        else if (resident && fits)                  tier = 3;
        else if (fits)                              tier = 4;
        else if (can_evict_to_fit) {
            tier = 5;
            eviction_needed = predicted_bytes - free_now;
        } else {
            continue;  // can't possibly fit
        }
        cands.push_back({tier, w->device, queue, free_now, evictable,
                         eviction_needed, is_local});
    }

    if (cands.empty()) return std::nullopt;

    // Sort: tier ASC, then within tier:
    //   T1 (resident+idle+fits):           is_local, queue ASC, more free first
    //   T2 (resident+idle+evict-to-fit):   LEAST eviction first, then is_local
    //   T3 (resident+fits+busy):           is_local, queue ASC, more free first
    //   T4 (not resident, fits):           more free first, is_local
    //   T5 (not resident, needs evict):    LEAST eviction first, more free, is_local
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.tier != b.tier) return a.tier < b.tier;
        if (a.tier == 1 || a.tier == 3) {
            if (a.is_local != b.is_local) return a.is_local;
            if (a.queue   != b.queue)     return a.queue < b.queue;
            return a.free_now > b.free_now;
        }
        if (a.tier == 2 || a.tier == 5) {
            if (a.eviction_needed != b.eviction_needed)
                return a.eviction_needed < b.eviction_needed;
            if (a.free_now != b.free_now) return a.free_now > b.free_now;
            return a.is_local;
        }
        // tier 4
        if (a.free_now != b.free_now) return a.free_now > b.free_now;
        if (a.is_local != b.is_local) return a.is_local;
        return a.queue < b.queue;
    });

    const auto& winner = cands.front();
    spdlog::info("placement: pick {} (tier {}, queue {}, free {:.0f} MiB, "
                 "evictable {:.0f} MiB, need-evict {:.0f} MiB) for {:.0f} MiB load",
                 winner.device.str(), winner.tier, winner.queue,
                 winner.free_now / (1024.0 * 1024.0),
                 winner.evictable / (1024.0 * 1024.0),
                 winner.eviction_needed / (1024.0 * 1024.0),
                 predicted_bytes / (1024.0 * 1024.0));
    // If the winner needs eviction to fit, do it NOW — synchronously
    // unload LRU non-pinned cached state on the chosen device, then
    // empty the caching allocator so the freed VRAM is actually
    // returned. The caller's subsequent allocation (TRT engine load,
    // VAE encode activations, …) now has room.
    if (winner.eviction_needed > 0) {
        for (std::size_t i = 0; i < workers_.size(); ++i) {
            if (workers_[i]->device != winner.device) continue;
            if (auto* reg = workers_[i]->vram.get()) {
                std::size_t freed = reg->reserve_for(
                    winner.eviction_needed, /*active=*/{});
                spdlog::info("placement: evicted {:.0f} MiB on {} to make room",
                             freed / (1024.0 * 1024.0), winner.device.str());
            }
            break;
        }
    }
    return winner.device;
}

std::optional<torch::Device> Dispatcher::find_vae_aux_device(
    torch::Device local_device,
    std::size_t predicted_bytes,
    const SafetensorsFile* vae_file,
    const std::string& vae_prefix) const
{
    // Wrap the unified placement picker for the SDXL pipeline's VAE
    // handoff hook. Returns nullopt to keep VAE decode local.
    auto pick = find_placement_for(
        predicted_bytes,
        /*capability=*/"sdxl",   // any SDXL-capable card can decode the override VAE
        [vae_file, vae_prefix](torch::Device d) {
            return vae_file && global_vae_cache().has_entry(
                const_cast<SafetensorsFile*>(vae_file), vae_prefix, d);
        },
        local_device);
    if (!pick) return std::nullopt;
    if (*pick == local_device) return std::nullopt;
    return pick;
}

int Dispatcher::pick_worker_for_submit() const {
    // Shortest queue wins; ties broken by lowest index. Busy workers' counts
    // include the in-flight job so they're naturally deprioritized.
    // Warming-up workers are skipped entirely — if NO worker is available,
    // we fall back to picking the first one (jobs queue + wait for warmup).
    int best = -1;
    std::size_t best_load = std::numeric_limits<std::size_t>::max();
    for (std::size_t i = 0; i < workers_.size(); ++i) {
        auto& w = workers_[i];
        if (w->warming_up.load()) continue;
        std::size_t load;
        {
            std::lock_guard lock(w->q_mu);
            load = w->queue.size() + (w->busy.load() ? 1 : 0);
        }
        if (load < best_load) {
            best_load = load;
            best = static_cast<int>(i);
        }
    }
    if (best < 0) {
        // All workers warming up — pick the one whose warmup is most likely
        // to finish first (lowest index, since they were armed in order).
        best = 0;
    }
    return best;
}

std::future<GeneratedImage> Dispatcher::submit(GenerateRequest req, int worker_index,
                                               std::string job_id)
{
    if (worker_index < 0) {
        worker_index = pick_worker_for_submit();
    }
    if (worker_index < 0 || worker_index >= static_cast<int>(workers_.size())) {
        throw std::out_of_range("worker_index out of range");
    }

    Job j;
    j.req    = std::move(req);
    j.job_id = std::move(job_id);
    auto fut = j.result.get_future();
    auto& w = workers_[worker_index];
    {
        std::lock_guard lock(w->q_mu);
        w->queue.push_back(std::move(j));
    }
    w->q_cv.notify_one();
    return fut;
}

std::future<GeneratedImage> Dispatcher::submit_with_invoke(
    GenerateRequest req,
    std::function<GeneratedImage(Pipeline*, const GenerateRequest&)> invoke,
    int worker_index,
    std::string job_id)
{
    if (worker_index < 0 || worker_index >= static_cast<int>(workers_.size())) {
        throw std::out_of_range("submit_with_invoke: worker_index out of range");
    }
    if (!invoke) {
        throw std::invalid_argument("submit_with_invoke: invoke is null");
    }
    Job j;
    j.req            = std::move(req);
    j.job_id         = std::move(job_id);
    j.custom_invoke  = std::move(invoke);
    auto fut = j.result.get_future();
    auto& w = workers_[worker_index];
    {
        std::lock_guard lock(w->q_mu);
        w->queue.push_back(std::move(j));
    }
    w->q_cv.notify_one();
    return fut;
}

std::size_t Dispatcher::queue_size() const {
    std::size_t total = 0;
    for (auto& w : workers_) {
        std::lock_guard lock(w->q_mu);
        total += w->queue.size();
    }
    return total;
}

std::vector<Dispatcher::WorkerStatus> Dispatcher::worker_statuses() const {
    std::vector<WorkerStatus> out;
    out.reserve(workers_.size());
    for (const auto& w : workers_) {
        WorkerStatus s;
        s.index = w->index;
        s.device = w->device.str();
        s.busy        = w->busy.load();
        s.warming_up  = w->warming_up.load();
        {
            std::lock_guard lock(w->q_mu);
            s.queue_depth = w->queue.size();
        }
        s.jobs_completed = w->jobs_completed.load();

        // Health snapshot — see Worker::Health.
        const auto h = w->health.load(std::memory_order_relaxed);
        s.health = (h == Worker::Health::Quarantined) ? "quarantined" : "healthy";
        if (h == Worker::Health::Quarantined) {
            std::lock_guard rl(w->health_reason_mu);
            s.health_reason = w->health_reason;
            // Steady-clock → wall-clock ms is approximate; close enough
            // for an operator timestamp.
            auto wall_now = std::chrono::system_clock::now();
            auto steady_now = std::chrono::steady_clock::now();
            auto wall_at = wall_now - (steady_now - w->health_quarantined_at);
            s.health_quarantined_at_ms = std::chrono::duration_cast<
                std::chrono::milliseconds>(wall_at.time_since_epoch()).count();
        }

        if (w->device.is_cuda()) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, w->device.index()) == cudaSuccess) {
                // Prefer the operator-supplied display name (e.g. "5080-1"
                // for distinguishing identical SKUs across hosts) — fall
                // back to the nvidia-reported model when no name set.
                s.device_name = w->gpu.name.empty() ? std::string(prop.name) : w->gpu.name;
                s.total_vram_bytes = prop.totalGlobalMem;
            }
            // Querying free VRAM needs the device to be current — but doing
            // cudaSetDevice from the HTTP thread can interfere with workers.
            // We skip free-mem for the status response; queue/busy gives the
            // operational signal the API actually needs.
        }

        // VRAMRegistry snapshot — sorted most-recently-used first.
        if (w->vram) {
            auto snap = w->vram->snapshot();
            s.loaded_models.reserve(snap.size());
            for (const auto& e : snap) {
                WorkerStatus::Resident r;
                r.family  = e.family;
                r.subkind = e.subkind;
                r.label   = e.label;
                r.bytes   = e.bytes;
                r.idle_s  = e.idle_s;
                r.pinned  = e.pinned;
                s.loaded_models.push_back(std::move(r));
            }
            // Also populate live free/total VRAM (registry takes care of the
            // CUDAGuard so cross-thread reads land on the right device).
            s.free_vram_bytes  = w->vram->free_vram();
            s.total_vram_bytes = w->vram->total_vram();
        }
        s.draining = w->draining.load();
        out.push_back(std::move(s));
    }
    return out;
}

namespace {

// Lazily get-or-create the pipeline for `family` on this worker. For SDXL,
// pipelines are per-checkpoint (multi-residency); ZImage stays single-
// instance per worker for now. The VRAMRegistry coordinates eviction across
// all per-checkpoint SDXL pipelines plus the aux caches.
template <typename WorkerT>
Pipeline* ensure_pipeline(WorkerT* w,
                          ModelFamily family,
                          const std::string& checkpoint_label,
                          c10::ScalarType dtype,
                          const ClipBPE* bpe,
                          const Qwen3Tokenizer* qwen_tok,
                          std::size_t cudnn_workspace_bytes,
                          AuxDeviceFinder aux_finder = {})
{
    if (family == ModelFamily::SDXL) {
        if (!bpe) throw std::runtime_error("SDXL requested but CLIP BPE not loaded");
        auto sdit = w->sdxl_pipelines.find(checkpoint_label);
        if (sdit == w->sdxl_pipelines.end()) {
            auto p = std::make_unique<SDXLPipeline>(w->device, dtype, *bpe, w->vram.get());
            p->manager().set_cudnn_workspace_bytes(cudnn_workspace_bytes);
            p->manager().set_label(checkpoint_label);
            if (aux_finder) p->set_aux_finder(std::move(aux_finder));
            // Cross-GPU VAE handoff: route via Dispatcher's smart picker
            // (prefers siblings with the VAE already cached, falls back to
            // most-free-VRAM). Pipeline supplies the per-request VAE file.
            p->set_vae_aux_finder([w](std::size_t predicted_bytes,
                                     const SafetensorsFile* vae_file,
                                     const std::string& vae_prefix) {
                return w->parent->find_vae_aux_device(
                    w->device, predicted_bytes, vae_file, vae_prefix);
            });
            // Smart upscaler placement for hires-fix ESRGAN handoff. Uses
            // the unified placement algorithm: prefers cards with the
            // upscaler ALREADY loaded (even if not pinned), then cards
            // with room, then minimum-eviction. Returns nullopt to stay
            // local.
            p->set_upscaler_aux_finder([w](const std::string& model_name,
                                          std::size_t predicted_bytes) {
                auto pick = w->parent->find_placement_for(
                    predicted_bytes, /*capability=*/"upscale",
                    [model_name](torch::Device d) {
                        return global_upscaler_cache().has(model_name, d);
                    },
                    w->device);
                if (!pick || *pick == w->device) return std::optional<torch::Device>{};
                return pick;
            });
            spdlog::info("worker[{}] created sdxl pipeline for '{}'",
                         w->index, checkpoint_label);
            sdit = w->sdxl_pipelines.emplace(checkpoint_label, std::move(p)).first;
        }
        return sdit->second.get();
    }

    auto it = w->pipelines.find(family);
    if (it == w->pipelines.end()) {
        std::unique_ptr<Pipeline> p;
        switch (family) {
            case ModelFamily::ZImage: {
                if (!qwen_tok) throw std::runtime_error("Z-Image requested but Qwen3 tokenizer not loaded");
                auto zip = std::make_unique<ZImagePipeline>(w->device, c10::kBFloat16, *qwen_tok);
                // Per-card DiT block prefetch depth from INI ([GPU-...]
                // prefetch_depth overrides [defaults] prefetch_depth).
                // Stored on the pipeline so the next load_dit() picks
                // it up when building DiTStreamingSource.
                zip->set_dit_prefetch_depth(
                    eff_prefetch_depth(w->gpu, w->parent->config().defaults));
                p = std::move(zip);
                break;
            }
            case ModelFamily::Flux2: {
                if (!qwen_tok) throw std::runtime_error("Flux2 requested but Qwen3 tokenizer not loaded");
                auto fp = std::make_unique<Flux2Pipeline>(w->device, c10::kBFloat16, *qwen_tok);
                fp->set_dit_prefetch_depth(
                    eff_prefetch_depth(w->gpu, w->parent->config().defaults));
                p = std::move(fp);
                break;
            }
            default:
                throw std::runtime_error("no pipeline for family " +
                                          std::string(family_to_string(family)));
        }
        spdlog::info("worker[{}] created {} pipeline",
                     w->index, family_to_string(family));
        it = w->pipelines.emplace(family, std::move(p)).first;
    }

    // Eviction across families (or across checkpoints within SDXL) is the
    // VRAMRegistry's job — it decides via LRU + decayed-frequency scoring
    // which entries to drop when VRAM gets tight. We do NOT auto-invalidate
    // the other family's pipeline on switch; let it stay warm if it fits.
    w->current_family = family;
    return it->second.get();
}

}  // namespace

void Dispatcher::worker_loop(Worker* w) {
    spdlog::info("worker[{}] ({}) ready", w->index, w->device.str());
    for (;;) {
        Job first_job;
        {
            std::unique_lock lock(w->q_mu);
            // While this worker is warming up (building TRT engines on its
            // GPU), don't dequeue — the warmup thread is using the device
            // and we'd be racing for memory. The warmup thread notifies
            // q_cv when it finishes so we wake up here.
            w->q_cv.wait(lock, [&]{
                return stopping_ ||
                       (!w->queue.empty() && !w->warming_up.load());
            });
            if (stopping_ && w->queue.empty()) break;
            if (w->warming_up.load()) continue;   // notified but still warming
            first_job = std::move(w->queue.front());
            w->queue.pop_front();
        }

        w->busy = true;

        // Resolve checkpoint + pipeline + family + bundle + LoRAs for the
        // first job. Any compatible batch peers will share these.
        std::vector<Job> batch;
        batch.push_back(std::move(first_job));
        Pipeline* pipe = nullptr;
        ModelFamily family = ModelFamily::Unknown;
        std::vector<std::pair<std::shared_ptr<SafetensorsFile>, float>> loras_resolved;
        std::vector<LoraRequest> loras_kept;
        bool setup_ok = false;
        try {
            // Resolve model name.
            std::string model_name = batch[0].req.model;
            if (model_name.empty()) {
                auto names = registry_->checkpoint_names();
                if (names.empty()) {
                    throw std::runtime_error("no checkpoints in registry");
                }
                model_name = names.front();
                spdlog::warn("worker[{}]: no model specified, defaulting to '{}'",
                             w->index, model_name);
            }

            auto entry = registry_->find_checkpoint(model_name);
            if (!entry) {
                // Hard error: the file doesn't exist in any configured
                // checkpoint directory. The registry's initial scan
                // enumerates filenames synchronously (no hashing), so
                // "not found" is authoritative immediately on startup.
                throw std::runtime_error("unknown checkpoint: " + model_name);
            }
            // The file exists but its fingerprint isn't computed yet.
            // Bump it to the front of the hash queue and wait for THIS
            // request only — other in-flight work (already-hashed gens,
            // tag jobs, captures) continues uninterrupted on their own
            // threads.
            if (entry->status == HashStatus::Pending ||
                entry->status == HashStatus::Hashing)
            {
                spdlog::info("worker[{}]: checkpoint '{}' not yet hashed — prioritizing",
                             w->index, entry->name);
                registry_->prioritize(entry->path);
                auto e2 = registry_->await_ready(entry->path,
                                                 std::chrono::minutes(5));
                if (e2) entry = std::move(e2);
                if (entry->status == HashStatus::Pending ||
                    entry->status == HashStatus::Hashing)
                {
                    throw std::runtime_error(
                        "timed out waiting for checkpoint '" + entry->name +
                        "' to finish hashing (5 min); retry");
                }
            }
            if (entry->status == HashStatus::Failed) {
                throw std::runtime_error("checkpoint failed: " + entry->name);
            }

            family = family_of(entry->kind);

            // Capability gate. Reject early if this card doesn't declare
            // the needed cap. Hires-fix uses a separate cap because it
            // asks for way more VRAM (ESRGAN + VAE encoder).
            //
            // Stage-DAG path: when custom_invoke is set, the stage
            // scheduler has already vetted the worker's caps against the
            // STAGE's required_caps (which for a base stage is just
            // `sdxl`, even when the request is hires). The worker_loop
            // gate here would over-reject — a base stage running on a
            // 4060 Ti (sdxl ✓, sdxl_hires ✗) is fine. Trust the stage
            // scheduler's match.
            if (!batch[0].custom_invoke) {
                const bool wants_hires = batch[0].req.hires_upscale > 1.001f;
                std::string need_cap;
                switch (family) {
                    case ModelFamily::SDXL:
                        need_cap = wants_hires ? "sdxl_hires" : "sdxl"; break;
                    case ModelFamily::ZImage:
                        need_cap = wants_hires ? "zimage_hires" : "zimage"; break;
                    case ModelFamily::Flux2:
                        need_cap = wants_hires ? "flux2_hires" : "flux2"; break;
                    default:
                        need_cap = "sdxl";
                }
                if (!gpu_has_capability(w->gpu, need_cap)) {
                    throw std::runtime_error("worker " + std::to_string(w->index) +
                        " (" + (w->gpu.name.empty() ? w->device.str() : w->gpu.name) +
                        ") doesn't declare capability '" + need_cap +
                        "' for this request — check foxburrow.ini");
                }
            }

            // Per-worker cuDNN workspace reserve (config override > default).
            const std::size_t cudnn_ws_bytes = static_cast<std::size_t>(
                w->gpu.cudnn_workspace_mib.value_or(config_.defaults.cudnn_workspace_mib))
                * 1024ULL * 1024ULL;
            AuxDeviceFinder aux = [this](const std::string& m) {
                return this->find_aux_for_model(m);
            };
            pipe = ensure_pipeline(w, family, entry->name,
                                   config_.inference_dtype,
                                   bpe_.get(), qwen_tok_.get(), cudnn_ws_bytes,
                                   std::move(aux));

            // Build the bundle.
            Pipeline::Bundle bundle;
            bundle.primary = ckpt_cache_->get(entry->path);
            if (family == ModelFamily::ZImage) {
                auto vae_e = registry_->first_zimage_vae();
                auto te_pref = ModelRegistry::ZImageTEPref::Smallest;
                {
                    std::string lname = entry->name;
                    std::transform(lname.begin(), lname.end(), lname.begin(),
                                   [](unsigned char c){ return std::tolower(c); });
                    if (lname.find("bf16") != std::string::npos ||
                        lname.find("fp16") != std::string::npos)
                    {
                        te_pref = ModelRegistry::ZImageTEPref::Largest;
                    }
                }
                auto te_e = registry_->first_zimage_text_encoder(te_pref);
                if (!vae_e) throw std::runtime_error("Z-Image: no VAE file in registry");
                if (!te_e)  throw std::runtime_error("Z-Image: no text encoder in registry");
                bundle.vae          = ckpt_cache_->get(vae_e->path);
                bundle.text_encoder = ckpt_cache_->get(te_e->path);
            } else if (family == ModelFamily::Flux2) {
                auto vae_e = registry_->first_flux2_vae();
                auto te_e  = registry_->first_flux2_text_encoder();
                if (!vae_e) throw std::runtime_error("Flux2: no VAE file in registry");
                if (!te_e)  throw std::runtime_error("Flux2: no text encoder in registry");
                bundle.vae          = ckpt_cache_->get(vae_e->path);
                bundle.text_encoder = ckpt_cache_->get(te_e->path);
            } else if (family == ModelFamily::SDXL) {
                // Resolve VAE override for SDXL: request > [vae].sdxl default >
                // none. "embedded" forces no override even if a default exists.
                const std::string& req_vae = batch[0].req.vae_override;
                std::string chosen;
                if (req_vae == "embedded") {
                    chosen.clear();
                } else if (!req_vae.empty()) {
                    chosen = req_vae;
                } else {
                    chosen = config_.vae_sdxl_default;
                }
                if (!chosen.empty()) {
                    auto path = resolve_vae_path(chosen, config_.vaes_dir);
                    if (path.empty()) {
                        spdlog::warn("worker[{}]: SDXL VAE override '{}' could not be resolved "
                                     "(no vaes_dir or bare-name lookup failed); using embedded",
                                     w->index, chosen);
                    } else if (!std::filesystem::exists(path)) {
                        spdlog::warn("worker[{}]: SDXL VAE override '{}' resolved to '{}' but "
                                     "the file does not exist; using embedded",
                                     w->index, chosen, path.string());
                    } else {
                        bundle.vae = vae_cache_->get(path);
                        spdlog::info("worker[{}]: SDXL VAE override '{}' → {}",
                                     w->index, chosen, path.filename().string());
                    }
                }
            }
            pipe->set_bundle(std::move(bundle));

            // Resolve LoRAs once for the first job; all batch peers share them
            // by can_batch contract.
            const std::string want_arch =
                (family == ModelFamily::ZImage) ? "zimage"
              : (family == ModelFamily::Flux2)  ? "flux2"
              : "sdxl";
            for (const auto& lreq : batch[0].req.loras) {
                auto le = registry_->find_lora(lreq.name);
                if (!le) {
                    // Hard error: the LoRA filename doesn't exist in any
                    // configured loras_dir. The registry's initial scan is
                    // synchronous file enumeration (no hashing), so a
                    // negative answer is authoritative right after startup.
                    throw std::runtime_error("unknown lora: " + lreq.name);
                }
                // File exists but fingerprint isn't computed yet — bump
                // to the front of the hash queue and wait for THIS
                // request only.
                if (le->status == HashStatus::Pending ||
                    le->status == HashStatus::Hashing)
                {
                    spdlog::info("worker[{}]: lora '{}' not yet hashed — prioritizing",
                                 w->index, lreq.name);
                    registry_->prioritize(le->path);
                    auto le2 = registry_->await_ready(le->path,
                                                      std::chrono::minutes(2));
                    if (le2) le = std::move(le2);
                    if (le->status == HashStatus::Pending ||
                        le->status == HashStatus::Hashing)
                    {
                        throw std::runtime_error(
                            "timed out waiting for lora '" + lreq.name +
                            "' to finish hashing (2 min); retry");
                    }
                }
                if (le->status == HashStatus::Failed) {
                    throw std::runtime_error("lora failed: " + lreq.name);
                }
                if (!le->lora_arch.empty() && le->lora_arch != want_arch) {
                    throw std::runtime_error("lora '" + lreq.name +
                        "' arch=" + le->lora_arch + " doesn't match " + want_arch);
                }
                auto lsft = lora_cache_->get(le->path);
                loras_resolved.emplace_back(std::move(lsft), lreq.scale);
                loras_kept.push_back(lreq);
            }
            setup_ok = true;
        } catch (...) {
            batch[0].result.set_exception(std::current_exception());
            w->busy = false;
            w->jobs_completed.fetch_add(1);
            continue;
        }

        // Per-worker batch settings — fall back to global Config if per-GPU
        // overrides aren't set.
        const int eff_window_ms = w->gpu.batch_window_ms.value_or(
            (config_.batch_window_ms > 0) ? config_.batch_window_ms
                                          : config_.defaults.batch_window_ms);
        const int eff_max = w->gpu.batch_max.value_or(
            (config_.batch_max > 1) ? config_.batch_max
                                    : config_.defaults.batch_max);

        // Try to coalesce additional compatible peers from the queue.
        // Stage-DAG jobs (custom_invoke set) are not fungible Generate
        // requests — each one is a specific phase with its own input
        // dependencies — so they bypass batching entirely.
        if (setup_ok && pipe && eff_max > 1 && eff_window_ms > 0
            && !batch[0].custom_invoke) {
            const auto deadline = std::chrono::steady_clock::now()
                + std::chrono::milliseconds(eff_window_ms);
            while (static_cast<int>(batch.size()) < eff_max) {
                std::unique_lock lock(w->q_mu);
                if (w->queue.empty()) {
                    if (w->q_cv.wait_until(lock, deadline,
                            [&]{ return stopping_ || !w->queue.empty(); }))
                    {
                        if (stopping_) break;
                    } else {
                        break;  // timed out
                    }
                }
                if (w->queue.empty()) break;
                // Peek at the head and accept iff compatible.
                if (!pipe->can_batch(batch.front().req, w->queue.front().req)) break;
                batch.push_back(std::move(w->queue.front()));
                w->queue.pop_front();
            }
            if (batch.size() > 1) {
                spdlog::info("worker[{}] batched {} compatible jobs", w->index, batch.size());
            }
        }

        try {
            // Apply (now-resolved) LoRAs to every batch member's request,
            // plus per-card defaults for any request-fields the caller left at 0.
            const int eff_tile_batch     = w->gpu.vae_tile_batch.value_or(
                config_.defaults.vae_tile_batch);
            const int eff_upscale_batch  = w->gpu.upscale_tile_batch.value_or(
                config_.defaults.upscale_tile_batch);
            const int def_cache_interval        = config_.defaults.cache_interval;
            const int def_cache_branch_id       = config_.defaults.cache_branch_id;
            const int def_hires_cache_interval  = config_.defaults.hires_cache_interval;
            std::vector<GenerateRequest> reqs;
            reqs.reserve(batch.size());
            for (auto& j : batch) {
                auto req_copy = j.req;
                req_copy.loras = loras_kept;
                req_copy.resolved_loras = loras_resolved;
                if (req_copy.vae_tile_batch <= 1) {
                    req_copy.vae_tile_batch = eff_tile_batch;
                }
                if (req_copy.upscale_tile_batch <= 0) {
                    req_copy.upscale_tile_batch = eff_upscale_batch;
                }
                // DeepCache defaults — only apply if the request didn't set
                // anything explicit (cache_interval > 0). interval ≤ 1 still
                // means "off" downstream; the INI default is 1.
                if (req_copy.cache_interval <= 0) {
                    req_copy.cache_interval = def_cache_interval;
                    req_copy.cache_branch_id = def_cache_branch_id;
                }
                if (req_copy.hires_cache_interval <= 0) {
                    req_copy.hires_cache_interval = def_hires_cache_interval;
                }
                reqs.push_back(std::move(req_copy));
            }
            // Per-step progress for THIS run. Thread-local so the
            // pipeline's denoise lambda stays job-agnostic. Cleared
            // after generate returns so a follow-up batch doesn't
            // inherit a stale hook. Skips silently if the legacy
            // direct-submit caller didn't carry a job_id (job_id "").
            if (!batch[0].job_id.empty()) {
                const std::string head_id = batch[0].job_id;
                set_thread_progress_hook([head_id](int step, int total) {
                    const int pct = total > 0
                        ? std::min(99, (step * 100) / total)
                        : 0;
                    global_job_store().set_progress(head_id, pct);
                });
                // Active-stage hook: pipeline calls report_active_stage at
                // stage boundaries (e.g. "Generating" → "Upscaling" → …).
                // We resolve the device to a worker_index here so the
                // pipeline doesn't have to know about the dispatcher's
                // worker numbering. Dedup happens inside set_active_stage.
                Dispatcher* self = this;
                set_thread_active_stage_hook(
                    [head_id, self](c10::Device d, PipelineStage stage) {
                        for (std::size_t i = 0; i < self->workers_.size(); ++i) {
                            if (self->workers_[i]->device == d) {
                                global_job_store().set_active_stage(
                                    head_id, static_cast<int>(i),
                                    stage_to_id(stage));
                                return;
                            }
                        }
                    });
            }
            if (reqs.size() == 1) {
                // Stage-DAG entry: a closure that calls a specific phase
                // method (generate_base_only / generate_hires_from_image)
                // takes precedence over the default generate(). The
                // closure already has the resolved request + any phase-
                // specific inputs (e.g. base image) captured.
                auto img = batch[0].custom_invoke
                    ? batch[0].custom_invoke(pipe, reqs[0])
                    : pipe->generate(reqs[0]);
                set_thread_progress_hook(nullptr);
                set_thread_active_stage_hook(nullptr);
                batch[0].result.set_value(std::move(img));
            } else {
                // Batched gen: peers share one sampling loop, so
                // progress reports go against the head job's id only.
                // The bot tracks them as parallel jobs that step in
                // lockstep — fine for ETA, and a single hook fan-out
                // keeps event volume manageable on big batches.
                auto imgs = pipe->generate_batch(reqs);
                set_thread_progress_hook(nullptr);
                set_thread_active_stage_hook(nullptr);
                if (imgs.size() != batch.size()) {
                    throw std::runtime_error("generate_batch returned wrong count");
                }
                for (size_t i = 0; i < batch.size(); ++i) {
                    batch[i].result.set_value(std::move(imgs[i]));
                }
            }
        } catch (...) {
            // Clear thread-local hooks so they don't leak into the next
            // job picked up by this worker thread (which would forward
            // its progress / stage events to a stale job_id).
            set_thread_progress_hook(nullptr);
            set_thread_active_stage_hook(nullptr);
            auto ep = std::current_exception();
            for (auto& j : batch) {
                try { j.result.set_exception(ep); } catch (...) {}
            }
        }

        w->busy = false;
        w->jobs_completed.fetch_add(static_cast<int>(batch.size()));
    }
    spdlog::info("worker[{}] exiting", w->index);
}

GpuConfig Dispatcher::gpu_config(int worker_index) const {
    if (worker_index < 0 || worker_index >= static_cast<int>(workers_.size())) {
        throw std::out_of_range("Dispatcher::gpu_config: index " +
                                std::to_string(worker_index) + " out of range");
    }
    const auto* w = workers_[worker_index].get();
    std::shared_lock lk(w->gpu_mu);
    return w->gpu;
}

bool Dispatcher::worker_draining(int worker_index) const {
    if (worker_index < 0 || worker_index >= static_cast<int>(workers_.size())) {
        return false;
    }
    return workers_[worker_index]->draining.load();
}

int Dispatcher::apply_layout(const std::string& template_name,
                             double primary_ratio,
                             double aux_ratio,
                             const std::set<std::string>& aux_pinned_models)
{
    const std::size_t fleet = workers_.size();
    if (fleet == 0) return 0;

    // Compute desired counts; mixed picks up the remainder.
    auto round_int = [](double d){ return static_cast<int>(std::round(d)); };
    int prim = round_int(primary_ratio * fleet);
    int aux  = round_int(aux_ratio     * fleet);
    if (primary_ratio > 0 && prim == 0) prim = 1;
    if (aux_ratio     > 0 && aux  == 0) aux  = 1;
    if (prim + aux > static_cast<int>(fleet)) aux = static_cast<int>(fleet) - prim;

    spdlog::info("apply_layout '{}': fleet={} → primary={} aux={} mixed={} pinned={{{}}}",
                 template_name, fleet, prim, aux,
                 static_cast<int>(fleet) - prim - aux,
                 [&]{ std::string s; for (const auto& m : aux_pinned_models) {
                          if (!s.empty()) s += ",";
                          s += m;
                      } return s; }());

    // Plan per-worker target role.
    std::vector<GpuRole> targets(fleet, GpuRole::Mixed);
    for (std::size_t i = 0; i < fleet; ++i) {
        if (static_cast<int>(i) < prim)             targets[i] = GpuRole::Primary;
        else if (static_cast<int>(i) < prim + aux)  targets[i] = GpuRole::Aux;
        else                                        targets[i] = GpuRole::Mixed;
    }

    int changed = 0;
    for (std::size_t i = 0; i < fleet; ++i) {
        auto* w = workers_[i].get();
        const GpuRole new_role = targets[i];
        std::set<std::string> new_pinned =
            (new_role == GpuRole::Aux || new_role == GpuRole::Mixed)
                ? aux_pinned_models
                : std::set<std::string>{};

        // Check if anything changed.
        GpuRole cur_role;
        std::set<std::string> cur_pinned;
        {
            std::shared_lock lk(w->gpu_mu);
            cur_role   = w->gpu.role;
            cur_pinned = w->gpu.pinned_models;
        }
        if (cur_role == new_role && cur_pinned == new_pinned) continue;

        spdlog::info("apply_layout: worker[{}] {} → {} pinned={{{}}}",
                     i, static_cast<int>(cur_role), static_cast<int>(new_role),
                     [&]{ std::string s; for (const auto& m : new_pinned) {
                              if (!s.empty()) s += ",";
                              s += m;
                          } return s; }());

        // Drain.
        w->draining.store(true);
        const auto drain_start = std::chrono::steady_clock::now();
        const auto drain_deadline = drain_start + std::chrono::seconds(60);
        bool drained = false;
        while (std::chrono::steady_clock::now() < drain_deadline) {
            const std::size_t async_depth = async_queue_depth(static_cast<int>(i));
            bool legacy_idle = false;
            {
                std::lock_guard lock(w->q_mu);
                legacy_idle = w->queue.empty();
            }
            if (async_depth == 0 &&
                legacy_idle &&
                !w->async_busy.load() &&
                !w->busy.load()) {
                drained = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (!drained) {
            spdlog::warn("apply_layout: worker[{}] drain timed out — skipping role change", i);
            w->draining.store(false);
            continue;
        }

        // Apply.
        {
            std::unique_lock lk(w->gpu_mu);
            w->gpu.role = new_role;
            w->gpu.pinned_models = std::move(new_pinned);
        }

        // Repin the new model set across all three aux caches. The cache's
        // pinned_ set is the authority for evict_from's "leave-alone" list,
        // so we have to refresh it before evicting (otherwise the LRU pass
        // would happily drop something we're about to re-warm).
        // We can't easily "unpin everything not in new set" without exposing
        // an API on each cache; instead we add the new pins. Stale pins
        // from a prior layout linger but are harmless — they just prevent
        // a no-longer-used model from being evicted, which is the failure
        // mode that's safest under churn.
        for (const auto& m : new_pinned) {
            global_upscaler_cache().pin_model(m, w->device);
            global_tagger_cache().pin_model(m, w->device);
            global_bgremover_cache().pin_model(m, w->device);
        }

        // Evict caches that hold models no longer needed. On a transition
        // INTO Primary we drop everything aux on that device — generate
        // is the dominant workload and these caches are easy to reload.
        // Pinned models survive because the cache's evict_from honors the
        // pinned set we just refreshed above.
        if (new_role == GpuRole::Primary) {
            try {
                std::size_t fu = global_upscaler_cache().evict_from(w->device);
                std::size_t ft = global_tagger_cache().evict_from(w->device);
                std::size_t fb = global_bgremover_cache().evict_from(w->device);
                spdlog::info("apply_layout: worker[{}] freed upscaler={:.1f}MiB "
                             "tagger={:.1f}MiB bgremover={:.1f}MiB",
                             i,
                             fu / (1024.0 * 1024.0),
                             ft / (1024.0 * 1024.0),
                             fb / (1024.0 * 1024.0));
            } catch (const std::exception& e) {
                spdlog::warn("apply_layout: worker[{}] evict failed: {}", i, e.what());
            }
        }

        w->draining.store(false);
        ++changed;
    }

    spdlog::info("apply_layout '{}': complete, {} worker(s) changed", template_name, changed);
    return changed;
}

torch::Device Dispatcher::worker_device(int worker_index) const {
    if (worker_index < 0 || worker_index >= static_cast<int>(workers_.size())) {
        throw std::out_of_range("Dispatcher::worker_device: index out of range");
    }
    return workers_[worker_index]->device;
}

// ===========================================================================
// Async job path.
// ===========================================================================

void Dispatcher::enqueue_async(int worker_index, std::string job_id) {
    if (worker_index < 0 || worker_index >= static_cast<int>(workers_.size())) {
        throw std::out_of_range("Dispatcher::enqueue_async: bad worker_index");
    }
    auto* w = workers_[worker_index].get();
    {
        std::lock_guard lock(w->async_mu);
        w->async_queue.push_back(std::move(job_id));
    }
    w->async_cv.notify_one();
}

std::size_t Dispatcher::async_queue_depth(int worker_index) const {
    if (worker_index < 0 || worker_index >= static_cast<int>(workers_.size())) {
        return 0;
    }
    const auto* w = workers_[worker_index].get();
    std::lock_guard lock(w->async_mu);
    return w->async_queue.size();
}

std::size_t Dispatcher::async_queue_total() const {
    std::size_t total = 0;
    for (const auto& w : workers_) {
        std::lock_guard lock(w->async_mu);
        total += w->async_queue.size();
    }
    return total;
}

Dispatcher::AsyncQueueInfo Dispatcher::async_queue_info(int worker_index) const {
    AsyncQueueInfo info;
    if (worker_index < 0 || worker_index >= static_cast<int>(workers_.size())) {
        return info;
    }
    const auto* w = workers_[worker_index].get();
    {
        std::lock_guard lock(w->async_mu);
        info.queued_job_ids.assign(w->async_queue.begin(), w->async_queue.end());
    }
    info.busy = w->async_busy.load();
    return info;
}

void Dispatcher::async_loop(Worker* w) {
    spdlog::info("worker[{}] async-loop ready", w->index);
    auto& store = global_job_store();
    auto& stats = global_traffic_stats();

    for (;;) {
        std::string job_id;
        {
            std::unique_lock lock(w->async_mu);
            w->async_cv.wait(lock, [&]{
                return stopping_.load() || !w->async_queue.empty();
            });
            if (stopping_.load() && w->async_queue.empty()) break;
            job_id = std::move(w->async_queue.front());
            w->async_queue.pop_front();
        }

        auto job_view = store.get(job_id);
        if (!job_view) {
            spdlog::warn("worker[{}] async: job {} vanished from store", w->index, job_id);
            continue;
        }
        if (job_view->state.load() == JobState::Cancelled) {
            spdlog::info("worker[{}] async: skipping cancelled job {}", w->index, job_id);
            continue;
        }

        // Fail-fast for jobs that landed on a worker that's gone
        // Quarantined since they were enqueued. The bot's next
        // scheduling tick will route to a healthy peer; meanwhile the
        // job gets a clean error rather than blocking on hardware
        // that's currently down. See Worker::Health.
        if (w->health.load(std::memory_order_acquire)
            == Worker::Health::Quarantined)
        {
            std::string reason;
            { std::lock_guard rl(w->health_reason_mu); reason = w->health_reason; }
            const std::string msg = "device quarantined: " + reason;
            spdlog::warn("worker[{}] async: failing job {} fast — {}",
                         w->index, job_id, msg);
            store.set_failed(job_id, msg);
            continue;
        }

        w->async_busy = true;
        store.set_started(job_id);
        const auto t_start = std::chrono::steady_clock::now();

        // Pin this thread's current CUDA device to the worker's device.
        // Without this, libtorch ops like .to(device) and cuda::synchronize()
        // can target the calling thread's default (cuda:0) instead of the
        // worker's actual device — a recipe for "unspecified launch failure"
        // when activation tensors and model weights end up on different
        // physical GPUs.
        std::unique_ptr<c10::cuda::CUDAGuard> cu_guard;
        if (w->device.is_cuda()) {
            cu_guard = std::make_unique<c10::cuda::CUDAGuard>(w->device);
        }

        try {
            switch (job_view->kind) {
                case JobKind::Upscale: {
                    const auto& p = std::get<UpscaleParams>(job_view->params);
                    auto r = run_upscale(p, w->device, w->gpu, config_.defaults);
                    const std::size_t bytes = r.png.size();
                    store.set_result(job_id, JobResult{std::move(r.png)}, bytes);
                    const auto t_end = std::chrono::steady_clock::now();
                    const double ms = std::chrono::duration<double, std::milli>(
                        t_end - t_start).count();
                    stats.on_complete(JobKind::Upscale, p.upscaler_name, w->index, ms);
                    break;
                }
                case JobKind::Tag: {
                    const auto& p = std::get<TagParams>(job_view->params);
                    auto j = run_tag(p, w->device);
                    // JSON result — payload size = serialized length, as a
                    // proxy for memory accounting in the LRU cap.
                    const std::size_t bytes = j.dump().size();
                    store.set_result(job_id, JobResult{std::move(j)}, bytes);
                    const auto t_end = std::chrono::steady_clock::now();
                    const double ms = std::chrono::duration<double, std::milli>(
                        t_end - t_start).count();
                    stats.on_complete(JobKind::Tag, p.tagger_name, w->index, ms);
                    break;
                }
                case JobKind::Bgremove: {
                    const auto& p = std::get<BgremoveParams>(job_view->params);
                    auto png = run_bgremove(p, w->device);
                    const std::size_t bytes = png.size();
                    store.set_result(job_id, JobResult{std::move(png)}, bytes);
                    const auto t_end = std::chrono::steady_clock::now();
                    const double ms = std::chrono::duration<double, std::milli>(
                        t_end - t_start).count();
                    stats.on_complete(JobKind::Bgremove, p.bgremover_name,
                                      w->index, ms);
                    break;
                }
                case JobKind::Generate: {
                    // Funnel through the existing per-worker legacy queue so
                    // generation runs on the same Pipeline/batch-coalescing
                    // path as POST /generate. This async thread just adapts:
                    // submit → wait → PNG-encode → write back to the store.
                    auto req = std::get<GenerateRequest>(job_view->params);
                    const std::string model = req.model;
                    // Pass the JobStore id through so the worker thread
                    // can publish a per-step progress hook against this
                    // specific job.
                    auto fut = this->submit(std::move(req), w->index, job_id);
                    auto img = fut.get();
                    auto png = encode_png_rgb(img.width, img.height, img.rgb);
                    const std::size_t bytes = png.size();
                    store.set_result(job_id, JobResult{std::move(png)}, bytes);
                    const auto t_end = std::chrono::steady_clock::now();
                    const double ms = std::chrono::duration<double, std::milli>(
                        t_end - t_start).count();
                    stats.on_complete(JobKind::Generate, model, w->index, ms);
                    break;
                }
                case JobKind::Caption: {
                    const auto& p = std::get<CaptionParams>(job_view->params);
                    auto j = run_caption(p, w->device);
                    const std::size_t bytes = j.dump().size();
                    store.set_result(job_id, JobResult{std::move(j)}, bytes);
                    const auto t_end = std::chrono::steady_clock::now();
                    const double ms = std::chrono::duration<double, std::milli>(
                        t_end - t_start).count();
                    stats.on_complete(JobKind::Caption, VLMCache::kModelName,
                                      w->index, ms);
                    break;
                }
            }
        } catch (const std::exception& e) {
            spdlog::error("worker[{}] async: job {} failed: {}", w->index, job_id, e.what());
            store.set_failed(job_id, e.what());
            const auto t_end = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(
                t_end - t_start).count();
            stats.on_complete(job_view->kind,
                              [&]{
                                  switch (job_view->kind) {
                                      case JobKind::Upscale:
                                          return std::get<UpscaleParams>(job_view->params).upscaler_name;
                                      case JobKind::Tag:
                                          return std::get<TagParams>(job_view->params).tagger_name;
                                      case JobKind::Bgremove:
                                          return std::get<BgremoveParams>(job_view->params).bgremover_name;
                                      case JobKind::Caption:
                                          return std::string(VLMCache::kModelName);
                                      default:
                                          return std::string{};
                                  }
                              }(),
                              w->index, ms);

            // Any thrown error means this GPU may be in an undefined
            // state — quarantine it. The recovery thread will probe
            // and clear once the device is responsive again. See
            // Worker::Health and Dispatcher::quarantine_worker for the
            // contract: status_broadcaster dirty bit fires so the bot
            // sees zero capacity on this card within ~debounce ms.
            quarantine_worker(w, e.what());
        }

        w->async_busy = false;
        w->jobs_completed.fetch_add(1);
    }
    spdlog::info("worker[{}] async-loop exiting", w->index);
}

// Quarantine a worker. Idempotent — repeated calls overwrite the reason
// but never re-trigger the recovery thread (it watches health_cv
// state changes). Marks the status broadcaster dirty so the bot sees
// zero capacity on this card immediately. The recovery thread (started
// at Worker construction) will attempt a clean teardown + probe to
// flip Healthy again.
void Dispatcher::quarantine_worker(Worker* w, const std::string& reason) {
    auto prev = w->health.exchange(Worker::Health::Quarantined,
                                    std::memory_order_acq_rel);
    {
        std::lock_guard lk(w->health_reason_mu);
        w->health_reason = reason;
        w->health_quarantined_at = std::chrono::steady_clock::now();
    }
    if (prev != Worker::Health::Quarantined) {
        spdlog::error("worker[{}] QUARANTINED ({}) — capacity drops to 0 "
                      "until recovery probe succeeds",
                      w->index, reason);
        // Kick the recovery thread out of its sleep.
        w->health_cv.notify_all();
    }
    {
        std::lock_guard lk(status_dirty_hook_mu_);
        if (status_dirty_hook_) status_dirty_hook_();
    }
}

void Dispatcher::worker_recovery_loop(Worker* w) {
    spdlog::info("worker[{}] recovery-loop ready", w->index);
    while (true) {
        {
            std::unique_lock<std::mutex> lk(w->health_mu);
            w->health_cv.wait_for(lk, std::chrono::seconds(30), [&]{
                return stopping_.load(std::memory_order_relaxed)
                    || w->health.load(std::memory_order_relaxed)
                       == Worker::Health::Quarantined;
            });
        }
        if (stopping_.load(std::memory_order_relaxed)) break;
        if (w->health.load(std::memory_order_relaxed)
            != Worker::Health::Quarantined) continue;

        // Step 1: drop every non-pinned non-active model on this device.
        // No "active" set here — this worker is quarantined so nothing
        // it touches is in flight; we can free everything.
        spdlog::info("worker[{}] recovery: hard_teardown + drain", w->index);
        if (w->vram) {
            w->vram->hard_teardown({});
        }

        // Step 2: drain caching allocator one more time to be sure.
        if (w->device.is_cuda()) {
            try {
                c10::cuda::CUDAGuard g(w->device);
                torch::cuda::synchronize(w->device.index());
                c10::cuda::CUDACachingAllocator::emptyCache();
            } catch (const std::exception& e) {
                spdlog::error("worker[{}] recovery: drain failed: {} — "
                              "staying quarantined, will retry in 30s",
                              w->index, e.what());
                continue;
            }
        }

        // Step 3: probe. Allocate a small tensor and run a trivial op.
        // If this fails the device is genuinely down (driver fault,
        // ECC error, etc.) — stay quarantined and try again later.
        try {
            c10::cuda::CUDAGuard g(w->device);
            auto probe = torch::ones({64, 64},
                torch::TensorOptions().dtype(torch::kFloat32).device(w->device));
            auto check = (probe * 2.0f).sum().cpu();
            if (check.item<float>() <= 0.0f) {
                throw std::runtime_error("probe op produced unexpected result");
            }
        } catch (const std::exception& e) {
            spdlog::error("worker[{}] recovery: probe failed: {} — "
                          "staying quarantined, will retry in 30s",
                          w->index, e.what());
            continue;
        }

        // Step 4: flip back to Healthy and signal the broadcaster.
        std::string prev_reason;
        {
            std::lock_guard lk(w->health_reason_mu);
            prev_reason = w->health_reason;
            w->health_reason.clear();
        }
        w->health.store(Worker::Health::Healthy, std::memory_order_release);
        spdlog::info("worker[{}] RECOVERED — back to Healthy (prior reason: {})",
                     w->index, prev_reason);
        {
        std::lock_guard lk(status_dirty_hook_mu_);
        if (status_dirty_hook_) status_dirty_hook_();
    }
    }
    spdlog::info("worker[{}] recovery-loop exiting", w->index);
}

// ---------------------------------------------------------------------------
// Tagger fast-path: per-worker executor + central FIFO dispatch.
// ---------------------------------------------------------------------------

namespace {

// True iff `model` is in this worker's eagerly-loaded tagger set.
template <typename W>
bool worker_has_tagger(const W* w, const std::string& model) {
    return w->tagger_models_loaded.count(model) > 0;
}

// Score = main-lane busyness. Lower = preferred. We deliberately do NOT
// include tagger_busy in the score; tagger_busy is a hard gate (eligible
// workers must have tagger_busy=false), not a tiebreaker.
template <typename W>
std::size_t main_lane_busyness(const W* w, std::size_t async_depth) {
    std::size_t score = async_depth;
    if (w->async_busy.load()) score += 1;
    if (w->busy.load())       score += 1;
    return score;
}

}  // namespace

bool Dispatcher::tagger_model_available(const std::string& model) const {
    if (model.empty()) return tagging_available();
    for (const auto& w : workers_) {
        if (worker_has_tagger(w.get(), model)) return true;
    }
    return false;
}

bool Dispatcher::tagging_available() const {
    for (const auto& w : workers_) {
        if (!w->tagger_models_loaded.empty()) return true;
    }
    return false;
}

std::size_t Dispatcher::max_concurrent(JobKind k) const {
    // Walk the worker pool once; a worker contributes 1 slot per kind it
    // can host given its current state. Draining and warming-up workers
    // are excluded — they can't take new work at this instant.
    std::size_t n = 0;
    for (const auto& w : workers_) {
        if (w->draining.load(std::memory_order_relaxed)) continue;
        if (w->warming_up.load(std::memory_order_relaxed)) continue;
        // Quarantined workers must not advertise capacity. They keep
        // their entries in worker_statuses() (so the operator can see
        // them flagged DOWN) but contribute 0 to every kind/cap count,
        // forcing the bot's scheduler to route elsewhere on its next
        // status_update read. See [foxburrow Worker::Health].
        if (w->health.load(std::memory_order_relaxed) == Worker::Health::Quarantined) continue;
        std::shared_lock lk(w->gpu_mu);
        const auto& caps = w->gpu.capabilities_derived;
        switch (k) {
            case JobKind::Generate:
                // SDXL / Z-Image / Flux2 generate paths share the same
                // family discriminator — we don't subdivide further here;
                // the bot's model-arch check on the resident set already
                // routes that decision. img2img reuses this lane.
                if (caps.count("sdxl") || caps.count("zimage") || caps.count("flux2")) ++n;
                break;
            case JobKind::Upscale:
                if (caps.count("upscale")) ++n;
                break;
            case JobKind::Tag:
                // Tagger is gated on a pinned model, not just the cap —
                // a "tags"-capable card with no pinned tagger is dark.
                if (!w->tagger_models_loaded.empty()) ++n;
                break;
            case JobKind::Bgremove:
                if (caps.count("bgremove")) ++n;
                break;
            case JobKind::Caption:
                if (caps.count("vlm")) ++n;
                break;
        }
    }
    return n;
}

int Dispatcher::stage_pending_for(int worker_index) const {
    if (worker_index < 0 || worker_index >= static_cast<int>(workers_.size()))
        return 0;
    return workers_[worker_index]->stage_pending.load(std::memory_order_relaxed);
}

std::size_t Dispatcher::max_concurrent_for_capability(const std::string& cap) const {
    if (cap.empty()) return 0;
    std::size_t n = 0;
    for (const auto& w : workers_) {
        if (w->draining.load(std::memory_order_relaxed)) continue;
        if (w->warming_up.load(std::memory_order_relaxed)) continue;
        // Quarantined workers must not advertise capacity. They keep
        // their entries in worker_statuses() (so the operator can see
        // them flagged DOWN) but contribute 0 to every kind/cap count,
        // forcing the bot's scheduler to route elsewhere on its next
        // status_update read. See [foxburrow Worker::Health].
        if (w->health.load(std::memory_order_relaxed) == Worker::Health::Quarantined) continue;
        std::shared_lock lk(w->gpu_mu);
        if (w->gpu.capabilities_derived.count(cap)) ++n;
    }
    return n;
}

std::size_t Dispatcher::max_concurrent_main_lane() const {
    // Each worker contributes ONE main-lane slot regardless of how many
    // main-lane caps it advertises — its async_thread serializes them
    // (only Tag runs on the separate tagger_thread). Workers
    // warming-up / draining can't accept work this instant, so they
    // don't count toward the burrow's advertised parallelism.
    std::size_t n = 0;
    for (const auto& w : workers_) {
        if (w->draining.load(std::memory_order_relaxed)) continue;
        if (w->warming_up.load(std::memory_order_relaxed)) continue;
        // Quarantined workers must not advertise capacity. They keep
        // their entries in worker_statuses() (so the operator can see
        // them flagged DOWN) but contribute 0 to every kind/cap count,
        // forcing the bot's scheduler to route elsewhere on its next
        // status_update read. See [foxburrow Worker::Health].
        if (w->health.load(std::memory_order_relaxed) == Worker::Health::Quarantined) continue;
        std::shared_lock lk(w->gpu_mu);
        const auto& caps = w->gpu.capabilities_derived;
        if (caps.count("sdxl") || caps.count("zimage") || caps.count("flux2")
         || caps.count("upscale") || caps.count("bgremove")
         || caps.count("vlm")) {
            ++n;
        }
    }
    return n;
}

std::set<std::string> Dispatcher::capabilities_union() const {
    std::set<std::string> out;
    for (const auto& w : workers_) {
        // Quarantined workers must not contribute to the cap union —
        // see [foxburrow Worker::Health] and parallel exclusion in
        // max_concurrent_*.
        if (w->health.load(std::memory_order_relaxed) == Worker::Health::Quarantined) continue;
        std::shared_lock lk(w->gpu_mu);
        for (const auto& c : w->gpu.capabilities_derived) out.insert(c);
        // Surface tagger availability as `tags` even on the union — a
        // pinned-tagger card has the cap by construction, but be defensive.
        if (!w->tagger_models_loaded.empty()) out.insert("tags");
    }
    return out;
}

std::string Dispatcher::resolve_pinned_tagger(const std::string& requested) const {
    if (!requested.empty()) return requested;
    // Union of all pinned taggers, alphabetical for deterministic default.
    std::set<std::string> all;
    for (const auto& w : workers_) {
        for (const auto& m : w->tagger_models_loaded) all.insert(m);
    }
    if (all.empty()) return "";
    return *all.begin();
}

void Dispatcher::enqueue_tag(std::string job_id) {
    {
        std::lock_guard lock(tagger_q_mu_);
        tagger_queue_.push_back(std::move(job_id));
    }
    tagger_q_cv_.notify_all();
}

void Dispatcher::tagger_dispatch_loop() {
    spdlog::info("dispatcher: tagger dispatch loop ready");
    auto& store = global_job_store();

    for (;;) {
        std::unique_lock lock(tagger_q_mu_);
        tagger_q_cv_.wait(lock, [&]{
            return stopping_.load() || !tagger_queue_.empty();
        });
        if (stopping_.load()) break;

        // Strict FIFO: inspect the head job and find the best worker.
        // If no eligible worker is free RIGHT NOW we keep the job at the
        // head and wait — we don't skip ahead.
        const std::string head_id = tagger_queue_.front();
        lock.unlock();

        // Look up the job to learn which model it wants.
        auto job_view = store.get(head_id);
        if (!job_view) {
            // Job vanished (cancelled before assignment, expired, etc.).
            std::lock_guard L(tagger_q_mu_);
            // Defensive: remove if it's still at head (might have been
            // popped already by a parallel path that doesn't exist today).
            if (!tagger_queue_.empty() && tagger_queue_.front() == head_id) {
                tagger_queue_.pop_front();
            }
            continue;
        }
        if (job_view->state.load() == JobState::Cancelled) {
            // Drop from queue without dispatching.
            std::lock_guard L(tagger_q_mu_);
            if (!tagger_queue_.empty() && tagger_queue_.front() == head_id) {
                tagger_queue_.pop_front();
            }
            continue;
        }

        const auto& tp = std::get<TagParams>(job_view->params);
        std::string model = resolve_pinned_tagger(tp.tagger_name);
        if (model.empty()) {
            // Lost the model from under us (eager-load failed, or runtime
            // unload). Fail the job cleanly so callers don't hang.
            store.set_failed(head_id,
                "tagging not available on this server: no GPU has a tagger pinned");
            std::lock_guard L(tagger_q_mu_);
            if (!tagger_queue_.empty() && tagger_queue_.front() == head_id) {
                tagger_queue_.pop_front();
            }
            continue;
        }

        // Find best eligible worker: tagger loaded, lane free, lowest main-
        // lane busyness. We loop with a CV wait until one materialises.
        Worker* best = nullptr;
        for (;;) {
            std::size_t best_score = std::numeric_limits<std::size_t>::max();
            for (const auto& w : workers_) {
                if (!worker_has_tagger(w.get(), model)) continue;
                if (w->tagger_busy.load()) continue;
                const auto depth = async_queue_depth(w->index);
                const auto score = main_lane_busyness(w.get(), depth);
                if (score < best_score) {
                    best_score = score;
                    best = w.get();
                }
            }
            if (best) break;
            if (stopping_.load()) break;
            // Nothing free right now — wait for a worker to finish or for
            // a new job (which doesn't matter; we're still on the same
            // head job until a free worker appears).
            std::unique_lock<std::mutex> ql(tagger_q_mu_);
            tagger_q_cv_.wait(ql);
            if (stopping_.load()) break;
        }
        if (stopping_.load()) break;

        // Claim the worker AND pop the job from the central queue atomically
        // wrt other dispatcher iterations (only this thread pops).
        {
            std::lock_guard L(tagger_q_mu_);
            if (!tagger_queue_.empty() && tagger_queue_.front() == head_id) {
                tagger_queue_.pop_front();
            }
        }
        store.set_assigned(head_id, best->index);
        global_traffic_stats().on_assigned(JobKind::Tag);
        best->tagger_busy.store(true);
        {
            std::lock_guard wl(best->tagger_mu);
            best->tagger_assigned = head_id;
        }
        best->tagger_cv.notify_one();
        spdlog::info("tagger-dispatch: job {} → worker[{}] ({}) using '{}'",
                     head_id, best->index, best->device.str(), model);
    }
    spdlog::info("dispatcher: tagger dispatch loop exiting");
}

void Dispatcher::tagger_worker_loop(Worker* w) {
    spdlog::info("worker[{}] tagger-lane ready", w->index);
    auto& store = global_job_store();
    auto& stats = global_traffic_stats();

    // Each worker's tagger lane uses its own non-default CUDA stream so
    // its kernels can interleave with the main lane on the same device.
    std::optional<c10::cuda::CUDAGuard> cu_guard;
    std::optional<c10::cuda::CUDAStreamGuard> stream_guard;
    if (w->device.is_cuda()) {
        cu_guard.emplace(w->device);
        auto s = c10::cuda::getStreamFromPool(/*isHighPriority=*/true,
                                              w->device.index());
        stream_guard.emplace(s);
    }

    for (;;) {
        std::string job_id;
        {
            std::unique_lock lock(w->tagger_mu);
            w->tagger_cv.wait(lock, [&]{
                return stopping_.load() || w->tagger_assigned.has_value();
            });
            if (stopping_.load() && !w->tagger_assigned.has_value()) break;
            job_id = std::move(*w->tagger_assigned);
            w->tagger_assigned.reset();
        }

        auto job_view = store.get(job_id);
        if (!job_view || job_view->state.load() == JobState::Cancelled) {
            w->tagger_busy.store(false);
            tagger_q_cv_.notify_all();
            continue;
        }

        store.set_started(job_id);
        const auto t_start = std::chrono::steady_clock::now();

        try {
            const auto& p = std::get<TagParams>(job_view->params);
            auto j = run_tag(p, w->device);
            const std::size_t bytes = j.dump().size();
            store.set_result(job_id, JobResult{std::move(j)}, bytes);
            const auto t_end = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(
                t_end - t_start).count();
            stats.on_complete(JobKind::Tag, p.tagger_name, w->index, ms);
        } catch (const std::exception& e) {
            spdlog::error("worker[{}] tagger-lane: job {} failed: {}",
                          w->index, job_id, e.what());
            store.set_failed(job_id, e.what());
            const auto t_end = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(
                t_end - t_start).count();
            stats.on_complete(JobKind::Tag,
                              std::get<TagParams>(job_view->params).tagger_name,
                              w->index, ms);
        }

        w->tagger_busy.store(false);
        w->jobs_completed.fetch_add(1);
        // Wake the central dispatcher: this worker is now free for the
        // next head-of-queue job.
        tagger_q_cv_.notify_all();
    }
    spdlog::info("worker[{}] tagger-lane exiting", w->index);
}

// ---------- Stage-DAG runner ----------
//
// Per-worker thread that pulls stages out of stage_scheduler_ and
// runs them on this worker. Replaces the legacy job-blocking
// worker_loop for Generate jobs (which now flow through stages);
// the legacy worker_loop is still active for batched paths and
// other kinds until those migrate too.
void Dispatcher::stage_runner_loop(Worker* w) {
    spdlog::info("worker[{}] stage-runner ready", w->index);
    while (!stopping_.load()) {
        auto opt = stage_scheduler_->pull_next(w->index);
        if (!opt) break;   // scheduler stopping

        auto build_ctx = [&](Stage* s, StageGraph* g) {
            StageContext ctx;
            ctx.job_id = s->job_id;
            ctx.stage  = s;
            ctx.device = w->device;
            ctx.worker_index = w->index;
            ctx.bus    = g->bus.get();
            ctx.worker = w;
            ctx.on_progress = [head_id = s->job_id](int pct) {
                global_job_store().set_progress(head_id, pct);
            };
            return ctx;
        };

        // Peer-batched path: scheduler grouped multiple compatible
        // stages. Build one StageContext per stage and dispatch the
        // primary's run_batched. The handler scatters outputs back
        // to each context's bus before returning. Completion / failure
        // is collective — either all peers succeed or all peers fail.
        if (!opt->peers.empty()) {
            std::vector<StageContext> ctxs;
            ctxs.reserve(opt->peers.size() + 1);
            ctxs.push_back(build_ctx(opt->stage, opt->graph.get()));
            for (auto& p : opt->peers) {
                ctxs.push_back(build_ctx(p.stage, p.graph.get()));
            }
            try {
                opt->stage->run_batched(ctxs);
                stage_scheduler_->complete_stage(opt->stage->id);
                for (auto& p : opt->peers) {
                    stage_scheduler_->complete_stage(p.stage->id);
                }
            } catch (const std::exception& e) {
                spdlog::error("worker[{}] batched stage '{}' (+{} peers) failed: {}",
                              w->index, opt->stage->id, opt->peers.size(), e.what());
                stage_scheduler_->fail_stage(opt->stage->id, e.what());
                for (auto& p : opt->peers) {
                    stage_scheduler_->fail_stage(p.stage->id, e.what());
                }
            }
            continue;
        }

        // Single-stage path.
        auto ctx = build_ctx(opt->stage, opt->graph.get());
        try {
            opt->stage->run(ctx);
            stage_scheduler_->complete_stage(opt->stage->id);
        } catch (const std::exception& e) {
            spdlog::error("worker[{}] stage '{}' failed: {}",
                          w->index, opt->stage->id, e.what());
            stage_scheduler_->fail_stage(opt->stage->id, e.what());
        }
    }
    spdlog::info("worker[{}] stage-runner exiting", w->index);
}

// Hooked from stage_scheduler_->set_job_done_callback. Called out of
// the scheduler's lock, on the worker thread that completed the
// result_stage_id. We pull the result tensor out of the StageGraph's
// bus, PNG-encode it, and write back through the regular JobStore
// completion path so the WS layer delivers it identically to the
// legacy worker_loop flow.
void Dispatcher::on_stage_job_done(const std::string& job_id, StageGraph& graph)
{
    // Release this job's stage_pending reservation on its entry worker
    // AND record the runtime against TrafficStats. This is the only
    // place on_complete fires for stage-routed jobs — per-stage Job
    // dispatch through worker_loop uses custom_invoke which bypasses
    // the async_loop's per-Job on_complete call.
    {
        std::lock_guard lk(stage_owner_mu_);
        auto it = stage_owner_.find(job_id);
        if (it != stage_owner_.end()) {
            const auto& bk = it->second;
            if (bk.worker_index >= 0
                && bk.worker_index < static_cast<int>(workers_.size())) {
                workers_[bk.worker_index]->stage_pending.fetch_sub(
                    1, std::memory_order_relaxed);
            }
            const auto t_end = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(
                t_end - bk.started_at).count();
            global_traffic_stats().on_complete(
                bk.kind, bk.model, bk.worker_index, ms);
            stage_owner_.erase(it);
        }
    }
    try {
        auto& store = global_job_store();
        auto t = graph.bus->take(graph.result_stage_id, /*slot=*/0, torch::kCPU);
        if (!t.defined()) {
            store.set_failed(job_id, "stage graph produced no result tensor");
            return;
        }
        // Expect [H, W, 3] uint8 (the SDXL stage builder publishes the
        // image in this shape). Convert to a PNG byte vector.
        if (t.dim() != 3 || t.size(2) != 3 || t.scalar_type() != torch::kUInt8) {
            store.set_failed(job_id,
                "stage result tensor is not [H, W, 3] uint8");
            return;
        }
        const int H = static_cast<int>(t.size(0));
        const int W = static_cast<int>(t.size(1));
        std::vector<uint8_t> rgb(static_cast<std::size_t>(H) * W * 3);
        std::memcpy(rgb.data(), t.data_ptr<std::uint8_t>(), rgb.size());
        auto png = encode_png_rgb(W, H, rgb);
        const std::size_t bytes = png.size();
        store.set_result(job_id, JobResult{std::move(png)}, bytes);
    } catch (const std::exception& e) {
        global_job_store().set_failed(job_id,
            std::string("stage result delivery failed: ") + e.what());
    }
}

void Dispatcher::on_stage_job_failed(const std::string& job_id,
                                     const std::string& error)
{
    {
        std::lock_guard lk(stage_owner_mu_);
        auto it = stage_owner_.find(job_id);
        if (it != stage_owner_.end()) {
            const auto& bk = it->second;
            if (bk.worker_index >= 0
                && bk.worker_index < static_cast<int>(workers_.size())) {
                workers_[bk.worker_index]->stage_pending.fetch_sub(
                    1, std::memory_order_relaxed);
            }
            // Record failure latency too — useful for capacity p95.
            const auto t_end = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(
                t_end - bk.started_at).count();
            global_traffic_stats().on_complete(
                bk.kind, bk.model, bk.worker_index, ms);
            stage_owner_.erase(it);
        }
    }
    global_job_store().set_failed(job_id, error);
}

std::vector<Dispatcher::ModelResidencyEntry>
Dispatcher::residency_of(const std::string& model_id) const
{
    // Parse model_id forms. A literal "<label>.<subkind>" requests one
    // specific SDXL sub-component; a bare label requests anything
    // matching that label (family-agnostic) — for SDXL that sums bytes
    // across all sub-components on a card.
    std::string label = model_id;
    std::string subkind_filter;
    auto dot = model_id.find('.');
    if (dot != std::string::npos) {
        label = model_id.substr(0, dot);
        subkind_filter = model_id.substr(dot + 1);
    }

    std::vector<ModelResidencyEntry> out;
    out.reserve(workers_.size());
    for (std::size_t i = 0; i < workers_.size(); ++i) {
        const auto& w = workers_[i];
        if (!w->vram) continue;
        std::size_t total_bytes = 0;
        double      best_idle   = std::numeric_limits<double>::infinity();
        bool        any_pinned  = false;
        bool        any_match   = false;
        for (const auto& e : w->vram->snapshot()) {
            if (e.label != label) continue;
            if (!subkind_filter.empty() && e.subkind != subkind_filter) continue;
            any_match = true;
            total_bytes += e.bytes;
            best_idle = std::min(best_idle, e.idle_s);
            any_pinned = any_pinned || e.pinned;
        }
        if (!any_match) continue;
        ModelResidencyEntry r;
        r.worker_index   = static_cast<int>(i);
        r.device         = w->device;
        r.bytes_resident = total_bytes;
        r.idle_seconds   = std::isinf(best_idle) ? 0.0 : best_idle;
        r.pinned         = any_pinned;
        out.push_back(r);
    }
    return out;
}

bool Dispatcher::has_sdxl_stage_path_for(const std::string& model_name) const
{
    if (!registry_) return false;
    auto entry = registry_->find_checkpoint(model_name);
    if (!entry) return false;
    return family_of(entry->kind) == ModelFamily::SDXL;
}

Dispatcher::PixelLimits Dispatcher::pixel_limits() const
{
    // SDXL working-set baseline: UNet (~5 GiB at fp16) + CLIP-L
    // (~234 MiB) + CLIP-G (~1.3 GiB) + VAE override (~320 MiB) +
    // cuDNN workspace (~256 MiB) + 512 MiB margin for pinned auxiliary
    // models (a tagger, an upscaler engine) that stay resident through
    // the SDXL pass. ~7.5 GiB total.
    constexpr std::size_t kSdxlBaselineBytes =
        5ULL * 1024 * 1024 * 1024     // UNet weights at fp16
        + 1560ULL * 1024 * 1024       // CLIP-L + CLIP-G
        + 320ULL * 1024 * 1024        // VAE override
        + 256ULL * 1024 * 1024        // cuDNN workspace
        + 512ULL * 1024 * 1024;       // pinned aux margin

    // Activation cost per pixel: 600 MiB / (640 × 768) ≈ 1280 bytes/pixel.
    // This is the linear formula sdxl_stages uses for its activation
    // budget hint, but the daemon's predict_sdxl_unet_bytes CAPS the
    // result at 2.5 GiB — sub-linear scaling kicks in well before any
    // real-world resolution because attention/conv intermediates get
    // reused/freed step-to-step under inference_mode.
    //
    // Advertising the un-capped linear figure was wrong: a 12 GiB card
    // has 4.4 GiB activation budget, which says "≤ 3.4 M px" linearly
    // but the daemon will happily fit 2048² (4.2 M px) because the
    // actual UNet activations stay under 2.5 GiB.
    //
    // So: if a worker's activation budget is ≥ kUnetActivationCap,
    // its real pixel limit is governed by something other than UNet
    // activations (it can run any plausible SDXL resolution). Cap at
    // 8 M px (~2828²) as a sanity upper bound. Workers with budgets
    // BELOW kUnetActivationCap still use the linear formula since
    // they'll hit OOM before the cap kicks in.
    constexpr double kBytesPerPixel = 1280.0;
    constexpr std::size_t kUnetActivationCap = 2560ULL * 1024 * 1024;
    constexpr std::size_t kSdxlPixelCeiling  = 8ULL * 1024 * 1024;

    auto max_pixels_for_kind = [&](const char* op_tag) -> std::size_t {
        std::size_t best = 0;
        for (const auto& w : workers_) {
            if (!w->vram) continue;
            if (w->draining.load() || w->warming_up.load()) continue;
            std::shared_lock lk(w->gpu_mu);
            if (!gpu_allows_op(w->gpu, op_tag)) continue;
            const std::size_t total_vram = w->vram->total_vram();
            if (total_vram <= kSdxlBaselineBytes) continue;
            const std::size_t activation_budget = total_vram - kSdxlBaselineBytes;
            std::size_t pixels;
            if (activation_budget >= kUnetActivationCap) {
                pixels = kSdxlPixelCeiling;
            } else {
                pixels = static_cast<std::size_t>(
                    static_cast<double>(activation_budget) / kBytesPerPixel);
            }
            best = std::max(best, pixels);
        }
        return best;
    };

    PixelLimits out;
    out.generate_pixels       = max_pixels_for_kind("unet_sample");
    // For hires we need the SAME unet_sample to fit but at the
    // higher resolution; the limit is the same since the gate
    // applies to whichever pixel count is bigger at runtime.
    out.generate_hires_pixels = out.generate_pixels;
    return out;
}

Dispatcher::OpsAdvertisement Dispatcher::build_ops_advertisement() const
{
    OpsAdvertisement ad;

    // Union of allow_ops gates across LIVE workers — an op is in
    // ops_available iff AT LEAST ONE non-quarantined GPU permits it.
    // A worker that just OOM'd unrecoverably has health=Quarantined;
    // we exclude it so the bot stops believing this burrow can host
    // the op until a clean recovery happens.
    auto is_alive = [](const std::unique_ptr<Worker>& w) {
        return w->health.load(std::memory_order_relaxed)
               != Worker::Health::Quarantined;
    };
    for (const auto& op : known_op_tags()) {
        for (const auto& w : workers_) {
            if (!is_alive(w)) continue;
            if (gpu_allows_op(w->gpu, op)) {
                ad.ops_available.insert(op);
                break;
            }
        }
    }

    auto add_if_allowed = [&](const std::string& group_name,
                               const std::string& model_id) {
        for (const auto& w : workers_) {
            if (!is_alive(w)) continue;
            if (gpu_allows_model(w->gpu, model_id)) {
                ad.models_available[group_name].insert(model_id);
                return;
            }
        }
    };

    if (registry_) {
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::SDXLCheckpoint)) {
            add_if_allowed("sdxl_checkpoints", e.name);
        }
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::SD15Checkpoint)) {
            add_if_allowed("sd15_checkpoints", e.name);
        }
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::ZImageDiT)) {
            add_if_allowed("zimage_components", e.name);
        }
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::ZImageVAE)) {
            add_if_allowed("zimage_components", e.name);
        }
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::ZImageTextEncoder)) {
            add_if_allowed("zimage_components", e.name);
        }
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::Flux2DiT)) {
            add_if_allowed("flux2_components", e.name);
        }
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::Flux2VAE)) {
            add_if_allowed("flux2_components", e.name);
        }
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::Flux2TextEncoder)) {
            add_if_allowed("flux2_components", e.name);
        }
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::LoRA)) {
            add_if_allowed("loras", e.name);
        }
    }
    // Cache-discovered models — walk each global cache.
    try {
        for (const auto& n : global_upscaler_cache().available_names())
            add_if_allowed("upscalers", n);
    } catch (...) {}
    try {
        for (const auto& n : global_tagger_cache().available_names())
            add_if_allowed("taggers", n);
    } catch (...) {}
    try {
        for (const auto& n : global_bgremover_cache().available_names())
            add_if_allowed("bgremovers", n);
    } catch (...) {}
    // VLMs and standalone VAEs don't have an enumerable cache today;
    // they're config-resolved per request. Leave those groups empty
    // for now — the bot uses a request-time probe to confirm.

    // Job-kind derivation: every op a job needs must be in
    // ops_available, AND a matching model family must be present.
    const auto have_op = [&](const char* o) {
        return ad.ops_available.count(o) > 0;
    };
    const bool sdxl_or_sd15 =
        !ad.models_available["sdxl_checkpoints"].empty()
        || !ad.models_available["sd15_checkpoints"].empty()
        || !ad.models_available["zimage_components"].empty()
        || !ad.models_available["flux2_components"].empty();
    ad.job_kinds.generate =
        have_op("clip_l_encode")
        && have_op("unet_sample")
        && have_op("vae_decode")
        && sdxl_or_sd15;
    ad.job_kinds.generate_hires =
        ad.job_kinds.generate
        && have_op("vae_encode")
        && have_op("esrgan")
        && have_op("bicubic")
        && !ad.models_available["upscalers"].empty();
    ad.job_kinds.tag =
        have_op("tag")
        && !ad.models_available["taggers"].empty();
    ad.job_kinds.upscale =
        have_op("esrgan")
        && !ad.models_available["upscalers"].empty();
    ad.job_kinds.bgremove =
        have_op("bgremove")
        && !ad.models_available["bgremovers"].empty();
    ad.job_kinds.caption =
        have_op("vlm_caption");
    return ad;
}

bool Dispatcher::submit_generate_via_stages(const std::string& job_id,
                                            int worker_index)
{
    if (worker_index < 0 || worker_index >= static_cast<int>(workers_.size())) {
        spdlog::warn("submit_generate_via_stages: bad worker_index {}", worker_index);
        return false;
    }
    auto& store = global_job_store();
    auto jv = store.get(job_id);
    if (!jv) return false;
    if (jv->state.load() == JobState::Cancelled) return false;
    if (jv->kind != JobKind::Generate) return false;

    const auto& req = std::get<GenerateRequest>(jv->params);
    // Family-aware dispatch. SDXL and Z-Image both have stage builders.
    // Unknown families (or hires Z-Image, which doesn't yet have a stage
    // decomposition) fall back to the legacy enqueue_async path by
    // returning false here.
    ModelFamily fam = ModelFamily::Unknown;
    if (registry_) {
        if (auto entry = registry_->find_checkpoint(req.model)) {
            fam = family_of(entry->kind);
        }
    }
    if (fam != ModelFamily::SDXL && fam != ModelFamily::ZImage) {
        return false;
    }
    // Hires is SDXL-only territory for now; the Z-Image stage builder
    // doesn't model the upscaler / re-encode / second-pass dance.
    if (fam == ModelFamily::ZImage && req.hires_upscale > 1.001f) {
        return false;
    }

    // Mark the job assigned so the scheduler's main loop doesn't
    // re-route it on the next iteration (Queued-state jobs stay in
    // the scheduler's hot list). The legacy worker_loop's submit()
    // also calls set_assigned internally — idempotent under JobStore.
    store.set_assigned(job_id, worker_index);

    // Reserve a slot on this worker so the scheduler's route() can
    // see "load" before the stage_thread actually pulls the stage.
    // Without this, concurrent submits all see the worker as idle
    // and pile onto the same one. Decremented in on_stage_job_done /
    // on_stage_job_failed via the stage_owner_ map.
    auto* w = workers_[worker_index].get();
    w->stage_pending.fetch_add(1, std::memory_order_relaxed);
    {
        std::lock_guard lk(stage_owner_mu_);
        StageJobBookkeeping bk;
        bk.worker_index = worker_index;
        bk.model        = req.model;
        bk.kind         = JobKind::Generate;
        bk.started_at   = std::chrono::steady_clock::now();
        stage_owner_[job_id] = std::move(bk);
    }

    // Build the per-op DAG. Every leaf gets its own Stage; the stage
    // scheduler places each independently based on allow_ops/allow_models
    // gates, fit, and cost. NO pinning — the scheduler decides per-op.
    // (The user's choice of `?worker=N` already biases stage 1 placement
    // via the scheduler's pinned_worker on the entry Job, which we honor
    // by pinning the FIRST stage of the DAG (text_encode) to that
    // worker. Subsequent stages route freely.)
    // Pre-resolved seed used by both family ctxs (so SDXL + Z-Image
    // have the same seed-derivation policy).
    // Only -1 means "pick a random seed" (A1111 convention). Any other
    // negative value is a valid signed seed — the bot uses GetRandomInt32()
    // which is signed, so ~50% of bot-supplied seeds are negative. The old
    // `< 0` check was substituting a timestamp-derived random for every
    // negative seed, which broke both first-time gens AND the re-roll
    // path (variation seed had nothing to vary against because the base
    // seed was a fresh timestamp on each call).
    int64_t resolved_seed = req.seed;
    if (resolved_seed == -1) {
        const auto t = std::chrono::system_clock::now().time_since_epoch().count();
        resolved_seed = (static_cast<int64_t>(t) ^ (t >> 32));
        if (resolved_seed < 0) resolved_seed = -resolved_seed;
    }

    StageGraph graph;
    if (fam == ModelFamily::SDXL) {
        auto jctx = std::make_shared<SDXLOpJobCtx>();
        jctx->req = req;
        // Propagate the user-pin flag into the request so downstream
        // stage helpers can suppress cross-card aux-finder usage when
        // the caller explicitly pinned the job (see
        // GenerateRequest::hard_pinned). Scheduler-picked workers leave
        // this false.
        jctx->req.hard_pinned = jv->pinned_worker.has_value();
        jctx->job_id = job_id;
        jctx->checkpoint_label = req.model;
        jctx->dispatcher = this;
        jctx->seed = resolved_seed;
        graph = build_sdxl_op_stage_graph(std::move(jctx));
    } else {
        // ModelFamily::ZImage — txt2img only (hires gated above).
        auto jctx = std::make_shared<ZImageOpJobCtx>();
        jctx->req = req;
        jctx->req.hard_pinned = jv->pinned_worker.has_value();
        jctx->job_id = job_id;
        jctx->dispatcher = this;
        jctx->seed = resolved_seed;
        graph = build_zimage_op_stage_graph(std::move(jctx));
    }

    // Submit-time fit validation: every stage's predicted_bytes must
    // fit on at least ONE worker's total VRAM. If a stage's footprint
    // exceeds the largest card in the fleet, no worker will ever
    // accept it and the job would sit in the stage scheduler forever.
    // Fail fast with a clear error so the user gets a useful message
    // (e.g. "hires resolution 2800×2800 needs ~14 GiB; largest card
    // is 12 GiB").
    {
        std::size_t fleet_max_vram = 0;
        for (const auto& w : workers_) {
            if (!w->vram) continue;
            fleet_max_vram = std::max(fleet_max_vram, w->vram->total_vram());
        }
        for (const auto& s : graph.stages) {
            if (s.predicted_bytes == 0) continue;
            if (fleet_max_vram == 0) continue;   // non-CUDA fleet; skip
            if (s.predicted_bytes > fleet_max_vram) {
                const std::string msg =
                    "stage '" + s.id + "' predicted " +
                    std::to_string(s.predicted_bytes / (1024 * 1024)) +
                    " MiB which exceeds largest GPU VRAM (" +
                    std::to_string(fleet_max_vram / (1024 * 1024)) +
                    " MiB). Reduce resolution / hires_upscale.";
                spdlog::warn("submit_generate_via_stages({}): {}", job_id, msg);
                store.set_failed(job_id, msg);
                {
                    std::lock_guard lk(stage_owner_mu_);
                    stage_owner_.erase(job_id);
                }
                w->stage_pending.fetch_sub(1, std::memory_order_relaxed);
                return false;
            }
        }
    }

    // Placement of the stage DAG. Two modes:
    //
    //   • User-pinned (jv->pinned_worker set, e.g. `?worker=N`):
    //     hard-pin EVERY stage to that worker. The user explicitly
    //     asked for the whole job on one card — for benchmarking,
    //     per-card isolation, reproducing a card-specific bug, etc.
    //     Cross-card fan-out (e.g. handing ESRGAN over to the card
    //     that has it pinned) is forfeited; the caller knows what
    //     they asked for. Cold-load cost is the price of the pin.
    //
    //   • Scheduler-picked (jv->pinned_worker empty): pin ONLY the
    //     text_encode entry to the scheduler's worker pick, leaving
    //     downstream stages free to fan out per the operator
    //     scheduler's per-stage scoring. This preserves the
    //     cross-card hires-fix handoff and the cost-based placement
    //     that motivated the whole stage-DAG design.
    if (jv->pinned_worker.has_value()) {
        for (auto& s : graph.stages) {
            s.pinned_worker = worker_index;
        }
    } else {
        // Pin only the entry stage — its kind is family-specific
        // (SDXL = "text_encode_pos", Z-Image = also "text_encode_pos",
        // but stage IDs differ by suffix). Match on kind to stay
        // family-agnostic; the entry stage is the unique kTextEncodePos
        // in either graph.
        for (auto& s : graph.stages) {
            if (std::string(s.kind) == stage_kind::kTextEncodePos) {
                s.pinned_worker = worker_index;
                break;
            }
        }
    }

    try {
        stage_scheduler_->submit(std::move(graph));
        return true;
    } catch (const std::exception& e) {
        spdlog::error("submit_generate_via_stages({}): {}", job_id, e.what());
        store.set_failed(job_id, e.what());
        return false;
    }
}

}  // namespace foxburrow
