#include "foxburrow/dispatcher.hpp"

#include "foxburrow/clip_g.hpp"
#include "foxburrow/cost_model.hpp"
#include "foxburrow/lora_bake.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/clip_l.hpp"
#include "foxburrow/image_ops.hpp"
#include "foxburrow/png_writer.hpp"
#include "foxburrow/qwen3_tokenizer.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/sdxl_checkpoint_loader.hpp"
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
    // New SDXL-primary cache. Holds parsed SDXLCheckpoint values (UNet +
    // CLIPs + optional VAE as Weights bags), file already closed at load
    // time. Shares the budget knob with `ckpt_cache_` during the transition
    // — once Z-Image and Flux2 also move off `ckpt_cache_`, the file-cache
    // shrinks naturally and the budget knob means "checkpoint RAM total"
    // across both caches.
    sdxl_ckpt_cache_ =
        std::make_unique<Cache<SDXLCheckpoint>>(config_.checkpoint_cache_bytes);

    // Eviction → drop the now-stale per-worker SDXLPipeline. Same mechanism
    // as the file-cache callback below — the eviction fires on the loader
    // thread, but the runner thread owns the pipeline map, so we just queue
    // a "drop this stem" marker and the runner cleans it up between stages
    // at its next ensure_pipeline call.
    auto queue_pipeline_drop = [this](const std::filesystem::path& path) {
        const std::string stem = path.stem().string();
        for (auto& w : workers_) {
            std::lock_guard lg(w->pending_sdxl_drop_mu);
            w->pending_sdxl_drops.insert(stem);
        }
    };
    sdxl_ckpt_cache_->set_on_evict(queue_pipeline_drop);

    // When the checkpoint FileCache evicts a file, the SDXLPipeline that
    // owns that checkpoint (in worker.sdxl_pipelines) is the long-lived
    // ref keeping the SafetensorsFile alive — which keeps its pinned host
    // slot occupied. Drop those pipelines synchronously so the slot
    // returns to the pool for the next load.
    ckpt_cache_->set_on_evict([queue_pipeline_drop](const std::filesystem::path& path) {
        // Same queue-only treatment as above — see queue_pipeline_drop.
        queue_pipeline_drop(path);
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

#if 0   // legacy StageScheduler — retired with the foxburrow rewrite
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
        // worker that's warming is excluded.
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
            if (w->warming_up.load()) return std::nullopt;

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
#endif

    // Legacy worker_loop / async_loop / tagger_worker_loop /
    // stage_runner_loop / worker_recovery_loop threads are no longer
    // started. The single foxburrow architecture (WorkQueue +
    // SchedulerDriver + GpuRunner) is the only consumer; atomic jobs
    // call run_tag/run_upscale/run_bgremove/run_caption synchronously
    // on the runner thread, and Generate calls Dispatcher::generate_direct
    // which runs the pipeline on the caller (runner) thread.

    // Eager-load pinned + preload models on each worker. A name is routed
    // to whichever cache claims it (upscaler / tagger / bgremover) — the
    // operator names the model and the dispatcher picks the cache. The two
    // lists differ only in eviction policy: pinned was pin_model()'d above
    // so the LRU treats it as never-evict; preload is evictable when VRAM
    // gets tight. Both share the same load path here.
    //
    // Taggers run a tiny warmup forward to allocate cuDNN/SDPA workspaces
    // before any real request lands (otherwise a workspace alloc can race
    // with an in-flight SDXL step and OOM the card). Upscalers and
    // bgremovers skip warmup — first forward is cheap on libtorch.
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
                        // Measure the tagger forward's transient peak HERE, at
                        // startup on an empty card, and reserve it as pinned
                        // workspace so generation admission leaves room from the
                        // very first WS tag request. Without this, the FIRST tag
                        // on a busy card had no carved-out headroom; run_tag's
                        // recovery is now drain-only (never evicts a peer's live
                        // modules — that was a cross-thread UAF), so leaving room
                        // up front is what keeps the drain-only path from failing.
                        // JTP-3 pads its sequence to a constant max_seq_len, so
                        // even a 64×64 dummy exercises the constant transformer
                        // peak. image_ops.cpp ratchets this further upward later.
                        namespace cca = c10::cuda::CUDACachingAllocator;
                        const int didx = w->device.index();
                        // The forward (tagger_cache.cpp) routes into the device's
                        // RETAINED private MemPool, whose segments persist for
                        // process lifetime and are REUSED by every subsequent tag.
                        // Size the pinned-workspace reservation by the PHYSICAL bytes
                        // the pool holds resident after the forward frees its
                        // tensors (cudaMemGetInfo free-delta) — the ground truth that
                        // is invariant to which caching-allocator stat bucket the
                        // private pool lands in. We also take the reserved-bytes
                        // delta and reserve max(of the two) for robustness. This is
                        // measured here on an EMPTY card (uncontaminated) so the
                        // figure is the pool's true single-forward peak.
                        const std::size_t resv_before = cca::getDeviceStats(didx).reserved_bytes[0].current;
                        cca::resetPeakStats(didx);
                        std::size_t free_before = 0, total_b = 0;
                        cudaMemGetInfo(&free_before, &total_b);
                        (void)tagger->forward_image(dummy, w->device, c10::kHalf);
                        torch::cuda::synchronize(w->device.index());
                        const std::size_t resv_after = cca::getDeviceStats(didx).reserved_bytes[0].current;
                        std::size_t free_after = 0;
                        cudaMemGetInfo(&free_after, &total_b);
                        const double MB = 1024.0 * 1024.0;
                        const std::size_t phys_held = (free_before > free_after) ? (free_before - free_after) : 0;
                        const std::size_t resv_delta = (resv_after > resv_before) ? (resv_after - resv_before) : 0;
                        const std::size_t pool_bytes = std::max(phys_held, resv_delta);
                        if (w->vram && pool_bytes > 0)
                            w->vram->reserve_pinned_workspace(pool_bytes);
                        spdlog::info("dispatcher: tagger '{}' on {} — pinned workspace pool "
                                     "{:.1f} MiB held resident (reused per tag, excluded "
                                     "from generation admission)",
                                     m, w->device.str(), pool_bytes / MB);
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

    // Legacy central tagger dispatch thread retired — TagJob::run
    // calls foxburrow::run_tag directly on the GpuRunner thread.
}

Dispatcher::~Dispatcher() {
    stopping_ = true;
    // No worker threads to join — the foxburrow GpuRunner owns the
    // per-card thread. Drop the registries from the global table
    // BEFORE destroying Workers so anything still holding the global
    // pointer fails fast instead of racing on dangling memory.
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
        // Real busy + queued count from the live runner state.
        const auto& wg = Gpus::instance()[w->index];
        const std::size_t load =
            (wg.busy_status() == Gpu::Busy::Busy ? 1 : 0) + wg.pending_work();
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
        if (!required_capability.empty() &&
            !gpu_has_capability(w->gpu, required_capability)) continue;

        const std::size_t free_now = free_on(w->device);
        // Evictable bytes are only safely reclaimable if the worker is
        // currently IDLE. A busy worker has live tensors in those
        // non-pinned entries — yanking them would crash the in-flight job.
        // Live runner state: fully idle = not running a stage AND nothing
        // queued. A busy worker has live tensors in non-pinned residency
        // that we MUST NOT yank — that would crash the in-flight job.
        const auto& wg2 = Gpus::instance()[w->index];
        const bool truly_idle =
            (wg2.busy_status() == Gpu::Busy::Ready) && (wg2.pending_work() == 0);
        const std::size_t evictable = (w->vram && truly_idle)
            ? evictable_bytes_on(w->vram.get(), is_resident, w->device)
            : 0;
        const std::size_t queue = 0;   // no per-worker queue anymore
        const bool resident = is_resident && is_resident(w->device);
        const bool is_local = preferred_local && *preferred_local == w->device;

        // Tiering for placement. Resident is a HUGE win because it saves
        // a model-load transfer over PCIe (plus cuDNN init etc.). We
        // even prefer evicting cached-but-idle state on a resident card
        // over loading the model fresh on a not-resident card — the
        // eviction is cheap (idle cache lines get reloaded later from
        // the host-pinned safetensors, no network round-trip), while a
        // fresh model load on the wrong card means transferring the
        // full weight tensor over PCIe.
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
    // returned. The caller's subsequent allocation (UNet weights, VAE
    // encode activations, …) now has room.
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
    const void* vae_identity,
    const std::string& vae_qualifier) const
{
    // Wrap the unified placement picker for the SDXL pipeline's VAE
    // handoff hook. Returns nullopt to keep VAE decode local.
    auto pick = find_placement_for(
        predicted_bytes,
        /*capability=*/"sdxl",   // any SDXL-capable card can decode the VAE
        [vae_identity, vae_qualifier](torch::Device d) {
            return vae_identity && global_vae_cache().has_entry(
                vae_identity, vae_qualifier, d);
        },
        local_device);
    if (!pick) return std::nullopt;
    if (*pick == local_device) return std::nullopt;
    return pick;
}





std::vector<Dispatcher::WorkerStatus> Dispatcher::worker_statuses() const {
    std::vector<WorkerStatus> out;
    out.reserve(workers_.size());
    for (const auto& w : workers_) {
        WorkerStatus s;
        s.index = w->index;
        s.device = w->device.str();
        // Live runner state. Reads the same source as
        // max_concurrent_main_lane and the placement scorer's load_penalty
        // (Gpu::busy_status / Gpu::pending_work — set/cleared by
        // GpuRunner around every work item) so the three views agree.
        const auto& g = Gpus::instance()[w->index];
        s.busy        = (g.busy_status() == Gpu::Busy::Busy);
        s.queue_depth = g.pending_work();
        s.warming_up  = w->warming_up.load();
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
        // EXPECTATIONS §15 explicit `online`: gates on power_status AND
        // not-quarantined. Easier for the bot to consume than parsing
        // the health string.
        s.online = (h != Worker::Health::Quarantined)
            && (!Gpus::initialised()
                || w->index >= static_cast<int>(Gpus::instance().count())
                || Gpus::instance()[w->index].power_status() == Gpu::Power::Online);

        // Active-model signal (cold-load visibility): the checkpoint the GPU's
        // current unit of work is on + how long it's been running. The bot
        // crosses this with loaded_models to detect in-flight cold loads.
        if (Gpus::initialised()
            && w->index < static_cast<int>(Gpus::instance().count())) {
            const auto& g = Gpus::instance()[w->index];
            s.active_model       = g.active_model();
            s.active_model_age_s = g.active_model_age_s();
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
                          double baked_evict_priority = 1.0,
                          AuxDeviceFinder aux_finder = {})
{
    // Cross-family pipeline eviction (regardless of which branch
    // below handles the new family). ZImage + Flux2 Pipeline objects
    // retain internal tensor state (block prefetcher buffers, Qwen3
    // weights, S3-DiT cache, …) that VRAMRegistry doesn't see — those
    // orphans starve the new family even when the registry says
    // "545 MiB resident" and cudaMemGetInfo says "9 GiB free."
    if (w->current_family != ModelFamily::Unknown
        && w->current_family != family) {
        for (auto pit = w->pipelines.begin(); pit != w->pipelines.end();) {
            if (pit->first != family) {
                spdlog::warn("worker[{}]: family switch {} → {}; "
                             "destroying prior {} pipeline to release "
                             "tensor state",
                             w->index,
                             family_to_string(w->current_family),
                             family_to_string(family),
                             family_to_string(pit->first));
                pit = w->pipelines.erase(pit);
            } else {
                ++pit;
            }
        }
        // SDXL pipelines live in a separate `sdxl_pipelines` map. When
        // switching AWAY from SDXL, drop those too — they retain a
        // ComponentManager + active component handles that pin VRAM
        // the new family will need.
        if (family != ModelFamily::SDXL && !w->sdxl_pipelines.empty()) {
            spdlog::warn("worker[{}]: family switch {} → {}; "
                         "destroying {} SDXL pipeline(s) to release "
                         "tensor state",
                         w->index,
                         family_to_string(w->current_family),
                         family_to_string(family),
                         w->sdxl_pipelines.size());
            w->sdxl_pipelines.clear();
        }
        c10::cuda::CUDAGuard g(w->device);
        c10::cuda::CUDACachingAllocator::emptyCache();
    }
    // Track the new family BEFORE the SDXL early-return below.
    // Otherwise the *next* family-switch comparison reads a stale
    // current_family and the destruction logic skips a real switch.
    w->current_family = family;

    if (family == ModelFamily::SDXL) {
        if (!bpe) throw std::runtime_error("SDXL requested but CLIP BPE not loaded");

        // Drain deferred pipeline drops: checkpoints evicted from the FileCache
        // while we held their pipeline (recorded by on_evict on another thread).
        // Safe to destroy them HERE — we're on this worker's runner thread,
        // between stages, so nothing is using them. Never drop the checkpoint
        // we're about to use (its pipeline is still valid even though the file
        // left the FileCache — the ComponentManager holds the loaded weights).
        {
            std::set<std::string> drops;
            {
                std::lock_guard lg(w->pending_sdxl_drop_mu);
                drops.swap(w->pending_sdxl_drops);
            }
            for (const auto& stem : drops) {
                if (stem == checkpoint_label) continue;
                auto dit = w->sdxl_pipelines.find(stem);
                if (dit != w->sdxl_pipelines.end()) {
                    spdlog::info("worker[{}]: dropping evicted SDXL pipeline '{}' "
                                 "(deferred from FileCache eviction)", w->index, stem);
                    w->sdxl_pipelines.erase(dit);
                }
            }
        }

        auto sdit = w->sdxl_pipelines.find(checkpoint_label);
        if (sdit == w->sdxl_pipelines.end()) {
            auto p = std::make_unique<SDXLPipeline>(w->device, dtype, *bpe, w->vram.get());
            p->manager().set_cudnn_workspace_bytes(cudnn_workspace_bytes);
            p->manager().set_label(checkpoint_label);
            p->manager().set_baked_evict_priority(baked_evict_priority);
            if (aux_finder) p->set_aux_finder(std::move(aux_finder));
            // Cross-GPU VAE handoff: route via Dispatcher's smart picker
            // (prefers siblings with the VAE already cached, falls back to
            // most-free-VRAM). Pipeline supplies the per-request VAE file.
            p->set_vae_aux_finder([w](std::size_t predicted_bytes,
                                     const void* vae_identity,
                                     const std::string& vae_qualifier) {
                return w->parent->find_vae_aux_device(
                    w->device, predicted_bytes, vae_identity, vae_qualifier);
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

    // Cross-family pipeline eviction. ZImage + Flux2 Pipeline objects
    // hold internal tensor state (block prefetcher buffers, Qwen3
    // weights, S3-DiT cache, …) that VRAMRegistry doesn't see — they
    // live as raw torch::nn::Module members of the Pipeline. When the
    // FAMILY CHANGES (e.g. Z-Image → SDXL on the same card) and the
    // current free VRAM is below a comfortable margin, those orphan
    // tensors will starve the new family even though our registry
    // says "545 MiB resident". Destroy the OTHER families' Pipeline
    // objects so their internal tensors release for real.
    //
    // SDXL pipelines are per-checkpoint and tied to the file_cache for
    // explicit lifecycle — leave those alone.
    // (current_family was set above, before the SDXL early-return.)
    return it->second.get();
}

}  // namespace

Pipeline* Dispatcher::prepare_pipeline_for_generate(int worker_index,
                                                    GenerateParams& req)
{
    if (worker_index < 0 || worker_index >= static_cast<int>(workers_.size())) {
        throw std::out_of_range("prepare_pipeline_for_generate: worker_index out of range");
    }
    auto* w = workers_[worker_index].get();

    // Model resolve. Hot path: consult the resolved-checkpoint cache FIRST so a
    // gen does NOT take the registry lock once a model has been resolved — a
    // no-LoRA prompt then never touches the registry (and the hasher's write
    // storm can't stall it). find_checkpoint is hit only on a cache miss or a
    // stale (file-removed) entry; only Ready checkpoints are cached.
    std::string model_name = req.model;
    if (model_name.empty()) {
        auto names = registry_->checkpoint_names();
        if (names.empty()) throw std::runtime_error("no checkpoints in registry");
        model_name = names.front();
    }
    std::string lname = model_name;
    std::transform(lname.begin(), lname.end(), lname.begin(),
                   [](unsigned char c){ return std::tolower(c); });

    std::optional<ModelEntry> entry;
    {
        std::lock_guard<std::mutex> lk(ckpt_resolve_mu_);
        auto it = ckpt_resolve_cache_.find(lname);
        if (it != ckpt_resolve_cache_.end()) {
            std::error_code ec;
            if (std::filesystem::exists(it->second.path, ec)) {
                entry = it->second;                 // hit — no registry lock taken
            } else {
                ckpt_resolve_cache_.erase(it);       // file gone → re-resolve below
            }
        }
    }
    if (!entry) {
        entry = registry_->find_checkpoint(model_name);
        if (!entry) throw std::runtime_error("unknown checkpoint: " + model_name);
        if (entry->status == HashStatus::Pending ||
            entry->status == HashStatus::Hashing) {
            registry_->prioritize(entry->path);
            auto e2 = registry_->await_ready(entry->path, std::chrono::minutes(5));
            if (e2) entry = std::move(e2);
            if (entry->status == HashStatus::Pending ||
                entry->status == HashStatus::Hashing) {
                throw std::runtime_error(
                    "timed out waiting for checkpoint '" + entry->name + "' (5 min)");
            }
        }
        if (entry->status == HashStatus::Failed) {
            throw std::runtime_error("checkpoint failed: " + entry->name);
        }
        if (entry->status == HashStatus::Ready) {
            std::lock_guard<std::mutex> lk(ckpt_resolve_mu_);
            ckpt_resolve_cache_[lname] = *entry;
        }
    }
    const ModelFamily family = family_of(entry->kind);

    // Pipeline + bundle.
    const std::size_t cudnn_ws_bytes = static_cast<std::size_t>(
        w->gpu.cudnn_workspace_mib.value_or(config_.defaults.cudnn_workspace_mib))
        * 1024ULL * 1024ULL;
    AuxDeviceFinder aux = [this](const std::string& m) {
        return this->find_aux_for_model(m);
    };
    Pipeline* pipe = ensure_pipeline(w, family, entry->name,
                                     config_.inference_dtype,
                                     bpe_.get(), qwen_tok_.get(),
                                     cudnn_ws_bytes,
                                     config_.sdxl_baked_evict_priority,
                                     std::move(aux));

    // LoRA resolve — done BEFORE building the bundle so the SDXL baked-variant
    // cache key + bake loader can use the resolved files. Sets req.resolved_loras
    // (consumed at-output by the pipeline for the non-baked path + fp8 families;
    // CLEARED below for the SDXL baked path since the deltas are pre-merged).
    const std::string want_arch =
        (family == ModelFamily::ZImage) ? "zimage"
      : (family == ModelFamily::Flux2)  ? "flux2"
      : "sdxl";
    {
        std::vector<std::pair<std::shared_ptr<SafetensorsFile>, float>> loras_resolved;
        std::vector<LoraRequest> loras_kept;
        for (const auto& lreq : req.loras) {
            auto le = registry_->find_lora(lreq.name);
            if (!le) throw std::runtime_error("unknown lora: " + lreq.name);
            if (le->status == HashStatus::Pending ||
                le->status == HashStatus::Hashing) {
                registry_->prioritize(le->path);
                auto le2 = registry_->await_ready(le->path, std::chrono::minutes(2));
                if (le2) le = std::move(le2);
                if (le->status == HashStatus::Pending ||
                    le->status == HashStatus::Hashing) {
                    throw std::runtime_error(
                        "timed out waiting for lora '" + lreq.name + "' (2 min)");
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
        req.loras          = std::move(loras_kept);
        req.resolved_loras = std::move(loras_resolved);
    }

    Pipeline::Bundle bundle;
    if (family == ModelFamily::ZImage) {
        bundle.primary = ckpt_cache_->get(entry->path);
        auto vae_e = registry_->first_zimage_vae();
        auto te_pref = ModelRegistry::ZImageTEPref::Smallest;
        {
            std::string lname = entry->name;
            std::transform(lname.begin(), lname.end(), lname.begin(),
                           [](unsigned char c){ return std::tolower(c); });
            if (lname.find("bf16") != std::string::npos ||
                lname.find("fp16") != std::string::npos) {
                te_pref = ModelRegistry::ZImageTEPref::Largest;
            }
        }
        auto te_e = registry_->first_zimage_text_encoder(te_pref);
        if (!vae_e) throw std::runtime_error("Z-Image: no VAE file in registry");
        if (!te_e)  throw std::runtime_error("Z-Image: no text encoder in registry");
        bundle.vae          = ckpt_cache_->get(vae_e->path);
        bundle.text_encoder = ckpt_cache_->get(te_e->path);
    } else if (family == ModelFamily::Flux2) {
        bundle.primary = ckpt_cache_->get(entry->path);
        auto vae_e = registry_->first_flux2_vae();
        auto te_e  = registry_->first_flux2_text_encoder();
        if (!vae_e) throw std::runtime_error("Flux2: no VAE file in registry");
        if (!te_e)  throw std::runtime_error("Flux2: no text encoder in registry");
        bundle.vae          = ckpt_cache_->get(vae_e->path);
        bundle.text_encoder = ckpt_cache_->get(te_e->path);
    } else if (family == ModelFamily::SDXL) {
        // VAE-override decision FIRST — it controls whether the
        // SDXLCheckpoint loader bothers materialising the embedded
        // `first_stage_model.*` Weights bag. If a standalone override
        // applies, we skip ~160 MiB of dead-weight tensors per cached
        // checkpoint.
        const std::string& req_vae = req.vae_override;
        std::string chosen;
        if (req_vae == "embedded") chosen.clear();
        else if (!req_vae.empty()) chosen = req_vae;
        else                       chosen = config_.vae_sdxl_default;
        const bool want_embedded_vae = chosen.empty();

        if (!chosen.empty()) {
            auto path = resolve_vae_path(chosen, config_.vaes_dir);
            if (!path.empty() && std::filesystem::exists(path)) {
                bundle.vae = vae_cache_->get(path);
            }
        }

        // Build (or hit cache for) the typed SDXLCheckpoint. Per user
        // directive, the cache key does NOT include `want_embedded_vae`
        // — first load fixes whether the embedded VAE is materialised;
        // a later mismatch is handled inside ComponentManager.
        const auto target_dtype = config_.inference_dtype;
        auto* ckpt_cache = sdxl_ckpt_cache_.get();
        const std::filesystem::path base_path = entry->path;
        // Clean (unbaked) checkpoint loader — reused directly and as the source
        // for a baked variant. Captures by value (outlives this call's scope).
        Cache<SDXLCheckpoint>::Loader clean_loader =
            [base_path, target_dtype, want_embedded_vae](
                Cache<SDXLCheckpoint>::GateRelease release_gate) {
                return std::make_shared<const SDXLCheckpoint>(
                    load_sdxl_checkpoint(base_path, target_dtype,
                                         want_embedded_vae,
                                         std::move(release_gate)));
            };
        if (!req.resolved_loras.empty()) {
            // Baked path. Composite cache key encodes the stack as a synthetic
            // parent-dir component so key.stem() stays the real checkpoint stem
            // (on_evict mapping). The loader fetches the clean checkpoint (same
            // cache, bare-path key → separate single-flight latch, no
            // re-entrancy), then host-bakes.
            const std::string sig  = canonical_stack_sig(req.loras);
            const std::string stem = base_path.stem().string();
            const std::string lbl  = baked_label(stem, sig);
            const std::string tag  = lbl.substr(stem.size());   // "#bake=xxxxxxxx"
            const std::filesystem::path key_path =
                base_path.parent_path() / tag / base_path.filename();
            auto stack = req.resolved_loras;       // by value for the loader
            const torch::Device bake_dev = w->device;   // bake matmuls run on this GPU
            bundle.sdxl_ckpt = ckpt_cache->get_or_load(
                key_path,
                [ckpt_cache, base_path, clean_loader, stack, sig, bake_dev](
                        Cache<SDXLCheckpoint>::GateRelease release_gate) {
                    release_gate();    // nested clean load takes its own gate
                    auto clean = ckpt_cache->get_or_load(base_path, clean_loader);
                    return std::make_shared<const SDXLCheckpoint>(
                        bake_loras_into_weights(*clean, stack, sig, bake_dev));
                },
                /*ephemeral=*/true);   // baked variants evict before clean checkpoints
            // Deltas are pre-merged into this variant → the pipeline must NOT
            // re-apply them at-output.
            req.resolved_loras.clear();
        } else {
            bundle.sdxl_ckpt = ckpt_cache->get_or_load(base_path, clean_loader);
        }
    }
    pipe->set_bundle(std::move(bundle));

    // Per-card defaults.
    const int eff_tile_batch = w->gpu.vae_tile_batch.value_or(
        config_.defaults.vae_tile_batch);
    const int eff_upscale_batch = w->gpu.upscale_tile_batch.value_or(
        config_.defaults.upscale_tile_batch);
    if (req.vae_tile_batch <= 1)     req.vae_tile_batch     = eff_tile_batch;
    if (req.upscale_tile_batch <= 0) req.upscale_tile_batch = eff_upscale_batch;
    if (req.cache_interval <= 0) {
        req.cache_interval  = config_.defaults.cache_interval;
        req.cache_branch_id = config_.defaults.cache_branch_id;
    }
    if (req.hires_cache_interval <= 0) {
        req.hires_cache_interval = config_.defaults.hires_cache_interval;
    }

    return pipe;
}

GeneratedImage Dispatcher::generate_direct(int worker_index, GenerateParams req)
{
    if (worker_index < 0 || worker_index >= static_cast<int>(workers_.size())) {
        throw std::out_of_range("generate_direct: worker_index out of range");
    }
    auto* w = workers_[worker_index].get();
    Pipeline* pipe = prepare_pipeline_for_generate(worker_index, req);

    // Worker::busy was removed. generate_direct runs synchronously on
    // the caller's thread, so any concurrent reader that wants to know
    // "is this GPU busy" looks at Gpus::instance()[index].busy_status()
    // — wrap pipe->generate with set_busy/set_ready so that view is
    // accurate for this dead-code fallback path too.
    auto& g = Gpus::instance()[w->index];
    g.set_busy();
    GeneratedImage img;
    try {
        img = pipe->generate(req);
    } catch (...) {
        g.set_ready();
        throw;
    }
    g.set_ready();
    w->jobs_completed.fetch_add(1);
    return img;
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

torch::Device Dispatcher::worker_device(int worker_index) const {
    if (worker_index < 0 || worker_index >= static_cast<int>(workers_.size())) {
        throw std::out_of_range("Dispatcher::worker_device: index out of range");
    }
    return workers_[worker_index]->device;
}

// ===========================================================================
// Async job path.
// ===========================================================================






// Quarantine a worker. Idempotent — repeated calls overwrite the reason
// but never re-trigger the recovery thread (it watches health_cv
// state changes). Marks the status broadcaster dirty so the bot sees
// zero capacity on this card immediately. The recovery thread (started
// at Worker construction) will attempt a clean teardown + probe to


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

std::optional<torch::Device> Dispatcher::tagger_device(const std::string& model) const {
    std::vector<torch::Device> devs;
    for (const auto& w : workers_) {
        if (w->warming_up.load(std::memory_order_relaxed)) continue;
        if (w->health.load(std::memory_order_relaxed) == Worker::Health::Quarantined) continue;
        if (worker_has_tagger(w.get(), model)) devs.push_back(w->device);
    }
    if (devs.empty()) return std::nullopt;
    const std::size_t i =
        tagger_rr_.fetch_add(1, std::memory_order_relaxed) % devs.size();
    return devs[i];
}

std::size_t Dispatcher::max_concurrent(std::string_view kind) const {
    // Count workers that can IMMEDIATELY accept a `kind` job. For
    // main-lane work (generate / img2img / upscale / bgremove / caption)
    // the contract is strict: the worker's runner must be fully idle
    // (Gpu::Busy::Ready AND pending_work==0) or the HTTP hard-reject
    // fires and the bot's BurrowFreeSlots accounting stays honest.
    //
    // `tag` is a PURE CAPABILITY gate — tagger forwards do NOT go through
    // the SchedulerDriver / GpuRunner queue. They run on a blocking HTTP
    // endpoint that calls the tagger directly, in parallel with whatever
    // the runner is doing on that GPU. The carved-out `pinned_workspace_
    // bytes` reservation (set at eager-load via
    // VRAMRegistry::reserve_pinned_workspace) guarantees space for the
    // forward without competing with the generate path. So tag's max is
    // just "how many workers have a tagger model loaded" — runner busy
    // state is irrelevant.
    const bool is_tag = (kind == "tag");
    std::size_t n = 0;
    for (const auto& w : workers_) {
        if (w->warming_up.load(std::memory_order_relaxed)) continue;
        if (w->health.load(std::memory_order_relaxed)
            == Worker::Health::Quarantined) continue;
        std::shared_lock lk(w->gpu_mu);
        if (!is_tag && w->index >= 0
            && w->index < static_cast<int>(Gpus::instance().count())) {
            const auto& g = Gpus::instance()[w->index];
            if (g.busy_status() == Gpu::Busy::Busy) continue;
            if (g.pending_work() > 0) continue;
        }
        const auto& caps = w->gpu.capabilities_derived;
        if (kind == "generate" || kind == "img2img") {
            if (caps.count("sdxl") || caps.count("zimage") || caps.count("flux2")) ++n;
        } else if (kind == "upscale") {
            if (caps.count("upscale")) ++n;
        } else if (kind == "tag") {
            if (!w->tagger_models_loaded.empty()) ++n;
        } else if (kind == "bgremove") {
            if (caps.count("bgremove")) ++n;
        } else if (kind == "caption") {
            if (caps.count("vlm")) ++n;
        }
    }
    return n;
}


std::size_t Dispatcher::max_concurrent_for_capability(const std::string& cap) const {
    if (cap.empty()) return 0;
    std::size_t n = 0;
    for (const auto& w : workers_) {
        if (w->warming_up.load(std::memory_order_relaxed)) continue;
        // Quarantined workers must not advertise capacity. They keep
        // their entries in worker_statuses() (so the operator can see
        // them flagged DOWN) but contribute 0 to every kind/cap count,
        // forcing the bot's scheduler to route elsewhere on its next
        // status_update read. See [foxburrow Worker::Health].
        if (w->health.load(std::memory_order_relaxed) == Worker::Health::Quarantined) continue;
        std::shared_lock lk(w->gpu_mu);
        // Honest-capacity contract: only count workers IMMEDIATELY
        // available, matching max_concurrent(kind).
        if (w->index >= 0 && w->index < static_cast<int>(Gpus::instance().count())) {
            const auto& g = Gpus::instance()[w->index];
            if (g.busy_status() == Gpu::Busy::Busy) continue;
            if (g.pending_work() > 0) continue;
        }
        if (w->gpu.capabilities_derived.count(cap)) ++n;
    }
    return n;
}

bool Dispatcher::unet_resident_anywhere(ModelFamily fam,
                                        const std::string& checkpoint) const {
    // The EXPENSIVE-component residency check (see header). Walk each
    // healthy card's VRAMRegistry snapshot under the same gpu_mu shared
    // lock max_concurrent_* takes; mirror shared_component_bonus's
    // family/subkind string conventions.
    const std::string fam_str(family_to_string(fam));
    if (fam_str.empty() || fam_str == "unknown") return false;
    const bool composite = (fam == ModelFamily::SDXL || fam == ModelFamily::SD15);
    for (const auto& w : workers_) {
        if (w->warming_up.load(std::memory_order_relaxed)) continue;
        if (w->health.load(std::memory_order_relaxed)
            == Worker::Health::Quarantined) continue;
        std::shared_lock lk(w->gpu_mu);
        if (!w->vram) continue;
        for (const auto& e : w->vram->snapshot()) {
            if (composite) {
                // SDXL/SD15: per-checkpoint UNet (cheap CLIP/VAE resident does
                // NOT count). Registry UNet entries carry family=="sdxl" for both
                // SDXL and SD15; the per-checkpoint label is the model-specific key.
                if (e.subkind == "unet" && e.label == checkpoint) return true;
            } else {
                // Z-Image/Flux2: the DiT lives under a fixed label, so match
                // family + the DiT subkind ("s3_dit"/"flux2_dit"). One DiT per
                // family → DiT-subkind family membership is the residency verdict.
                if (e.family == fam_str
                    && e.subkind.size() >= 3
                    && e.subkind.compare(e.subkind.size() - 3, 3, "dit") == 0)
                    return true;
            }
        }
    }
    return false;
}

std::size_t Dispatcher::lane_overprovision_budget(const std::string& cap,
                                                  bool resident) const {
    if (cap.empty()) return 0;
    std::size_t budget = 0;
    for (const auto& w : workers_) {
        if (w->warming_up.load(std::memory_order_relaxed)) continue;
        if (w->health.load(std::memory_order_relaxed)
            == Worker::Health::Quarantined) continue;
        std::shared_lock lk(w->gpu_mu);
        const auto& caps = w->gpu.capabilities_derived;
        // main_lane is synthetic (no literal "main_lane" capability) — a card
        // counts toward it iff it has ANY main-lane cap (matches total_main_lane
        // / max_concurrent_main_lane). Without this the binding main_lane budget
        // is 0 and the overprovision never applies (the gate rejects on main_lane
        // before the cap lane's budget is even consulted).
        const bool capable = (cap == "main_lane")
            ? (caps.count("sdxl") || caps.count("zimage") || caps.count("flux2")
               || caps.count("sd15") || caps.count("upscale")
               || caps.count("bgremove") || caps.count("vlm"))
            : (caps.count(cap) > 0);
        if (!capable) continue;
        const int v = resident
            ? eff_overprovision_resident(w->gpu, config_.defaults)
            : eff_overprovision_cold(w->gpu, config_.defaults);
        if (v > 0) budget += static_cast<std::size_t>(v);
    }
    // Hard-cap at gpu_count/2 (2 GPUs → 1) so a parallel-root DAG can
    // never over-provision past half the fleet.
    const std::size_t cap_half = worker_count() / 2;
    return std::min(budget, cap_half);
}

std::size_t Dispatcher::lane_queued(const std::string& cap) const {
    // The admitted-but-not-running backlog for this lane = occupancy beyond the
    // lane's GPU count. Over-provisioned jobs wait in the WorkQueue (pre-
    // placement), NOT the GpuRunner inbox, so pending_work would read ~0 and
    // miss them; occupancy − total is the real backlog the Y gate compares to
    // the lane's overprovision budget. (Cross-GPU under-counts vs running-jobs,
    // but the idle term + the total+ovp occupancy backstop bound it correctly.)
    if (cap.empty()) return 0;
    const std::size_t total = (cap == "main_lane") ? total_main_lane()
                                                   : total_for_capability(cap);
    const std::size_t occ = global_traffic_stats().lane_occupancy(cap);
    return (occ > total) ? (occ - total) : 0;
}

std::size_t Dispatcher::total_main_lane() const {
    // Static-capacity counterpart to max_concurrent_main_lane: counts every
    // healthy capable worker regardless of busy/queued state. Bot uses this
    // as the dispatch ceiling; max_concurrent (idle count) is for telemetry.
    std::size_t n = 0;
    for (const auto& w : workers_) {
        if (w->warming_up.load(std::memory_order_relaxed)) continue;
        if (w->health.load(std::memory_order_relaxed) == Worker::Health::Quarantined) continue;
        std::shared_lock lk(w->gpu_mu);
        const auto& caps = w->gpu.capabilities_derived;
        if (caps.count("sdxl") || caps.count("zimage") || caps.count("flux2")
         || caps.count("sd15")
         || caps.count("upscale") || caps.count("bgremove")
         || caps.count("vlm")) {
            ++n;
        }
    }
    return n;
}

std::size_t Dispatcher::total_for_kind(std::string_view kind) const {
    std::size_t n = 0;
    for (const auto& w : workers_) {
        if (w->warming_up.load(std::memory_order_relaxed)) continue;
        if (w->health.load(std::memory_order_relaxed) == Worker::Health::Quarantined) continue;
        std::shared_lock lk(w->gpu_mu);
        const auto& caps = w->gpu.capabilities_derived;
        if (kind == "generate" || kind == "img2img") {
            if (caps.count("sdxl") || caps.count("zimage") || caps.count("flux2")) ++n;
        } else if (kind == "upscale") {
            if (caps.count("upscale")) ++n;
        } else if (kind == "tag") {
            if (!w->tagger_models_loaded.empty()) ++n;
        } else if (kind == "bgremove") {
            if (caps.count("bgremove")) ++n;
        } else if (kind == "caption") {
            if (caps.count("vlm")) ++n;
        }
    }
    return n;
}

std::size_t Dispatcher::total_for_capability(const std::string& cap) const {
    if (cap.empty()) return 0;
    std::size_t n = 0;
    for (const auto& w : workers_) {
        if (w->warming_up.load(std::memory_order_relaxed)) continue;
        if (w->health.load(std::memory_order_relaxed) == Worker::Health::Quarantined) continue;
        std::shared_lock lk(w->gpu_mu);
        if (w->gpu.capabilities_derived.count(cap)) ++n;
    }
    return n;
}

std::size_t Dispatcher::max_concurrent_main_lane() const {
    // Each worker contributes ONE main-lane slot regardless of how many
    // main-lane caps it advertises — its async_thread serializes them
    // (only Tag runs on the separate tagger_thread).
    //
    // HONEST-CAPACITY CONTRACT: we only count workers that can pick up a
    // job RIGHT NOW. Warming-up, quarantined, currently-executing, and
    // workers with anything queued in their GpuRunner inbox all contribute
    // 0. Advertising a slot the daemon cannot immediately fill caused the
    // bot's BurrowFreeSlots to oversend: jobs landed in WorkQueue behind
    // already-running stages and the bot saw them as in-flight even though
    // no GPU was actually starting them. Now `BurrowFreeSlots = n_idle -
    // bot_in_flight` so the bot only dispatches when a worker is truly
    // ready to execute the job's next stage on the cycle.
    std::size_t n = 0;
    for (const auto& w : workers_) {
        if (w->warming_up.load(std::memory_order_relaxed)) continue;
        if (w->health.load(std::memory_order_relaxed) == Worker::Health::Quarantined) continue;
        std::shared_lock lk(w->gpu_mu);
        if (w->index >= 0 && w->index < static_cast<int>(Gpus::instance().count())) {
            const auto& g = Gpus::instance()[w->index];
            if (g.busy_status() == Gpu::Busy::Busy) continue;
            if (g.pending_work() > 0) continue;
        }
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




// ---------- Stage-DAG runner ----------
//
// Per-worker thread that pulls stages out of stage_scheduler_ and
// runs them on this worker. Replaces the legacy job-blocking
// worker_loop for Generate jobs (which now flow through stages);
// the legacy worker_loop is still active for batched paths and

// Hooked from stage_scheduler_->set_job_done_callback. Called out of
// the scheduler's lock, on the worker thread that completed the
// result_stage_id. We pull the result tensor out of the StageGraph's
// bus, PNG-encode it, and write back through the regular JobStore
// completion path so the WS layer delivers it identically to the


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


// Static SDXL activation-budget pixel ceiling for ONE worker, gated on the
// given op tag. Shared by pixel_limits() (max across cards) and
// worker_generate_pixels() (one card) so there is exactly one coefficient home
// + one budget formula. Returns 0 if the card can't host SDXL or denies the
// op. Caller holds the worker's gpu_mu shared lock.
std::size_t Dispatcher::worker_pixel_ceiling_locked(const Worker& w,
                                                    const char* op_tag) {
    // EXPECTATIONS implicit §17: pixel limit must derive from the activation
    // memory model, not hardcoded constants.
    //
    // SDXL UNet activations stay sub-linear past ~2.5 GiB (attention/conv
    // intermediates get reused step-to-step under inference_mode); cap at
    // 8 M px (~2828²) as a sanity ceiling — above that VAE-decode tiling, not
    // UNet activations, is the binding constraint.
    constexpr std::size_t kSdxlPixelCeiling = 8ULL * 1024 * 1024;
    // bytes_per_pixel is the capability GATE coefficient (steady-state), from
    // the one coefficient home — NOT the pessimistic reservation seed (real
    // safety is enforced at run time by the ledger reservation + eviction).
    constexpr double bytes_per_pixel = vram_coeff::kSdxlUnetGateBpp;   // 1280

    if (!w.vram) return 0;
    if (!gpu_allows_op(w.gpu, op_tag)) return 0;

    // STATIC capability ceiling derived from TOTAL VRAM (not live free VRAM):
    // a generate is allowed to CAUSE eviction, so the budget assumes maximal
    // eviction — everything gone except the FIXED reserved overhead (cuDNN ws
    // + CUDA ctx) and ONE resident SDXL UNet (kept during denoise).
    const std::size_t total = w.vram->total_vram();
    std::size_t overhead = 0;
    if (w.device.is_cuda() && foxburrow::Gpus::initialised()) {
        try {
            overhead = foxburrow::Gpus::instance()[w.device.index()]
                .reserved_vram_bytes();
        } catch (...) { /* singleton race during shutdown */ }
    }
    // Reserve one resident SDXL UNet out of the budget. Use the REAL largest
    // resident SDXL UNet bytes when present; else the header-fallback constant.
    std::size_t unet_reserve = 0;
    std::size_t pinned_reserve = w.vram->pinned_workspace_bytes();
    for (const auto& e : w.vram->snapshot()) {
        if (e.family == "sdxl" && e.subkind == "unet")
            unet_reserve = std::max(unet_reserve, e.bytes);
        // Pinned models (e.g. the JTP-3 tagger) are never evictable, so their
        // resident weights are permanently unavailable to a generate.
        if (e.pinned) pinned_reserve += e.bytes;
    }
    if (unet_reserve == 0) unet_reserve = ComponentSizes::unet_bytes;
    // Subtract the pinned reservation too so this advertised limit AGREES with
    // the wont_fit admission gate — otherwise the bot routes a job here that
    // the gate then rejects, and it ping-pongs between burrows.
    const std::size_t fixed = overhead + unet_reserve + pinned_reserve;
    if (total <= fixed) return 0;   // card too small to host SDXL at all
    const std::size_t activation_budget = total - fixed;
    return std::min<std::size_t>(
        static_cast<std::size_t>(
            static_cast<double>(activation_budget) / bytes_per_pixel),
        kSdxlPixelCeiling);
}

Dispatcher::PixelLimits Dispatcher::pixel_limits() const
{
    // Returns the maximum across all workers that allow the op tag — i.e.
    // "any single card can fit a job up to N pixels".
    auto max_pixels_for_kind = [&](const char* op_tag) -> std::size_t {
        std::size_t best = 0;
        for (const auto& w : workers_) {
            if (w->warming_up.load()) continue;
            std::shared_lock lk(w->gpu_mu);
            best = std::max(best, worker_pixel_ceiling_locked(*w, op_tag));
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

std::size_t Dispatcher::worker_generate_pixels(int worker_index) const
{
    if (worker_index < 0 || worker_index >= static_cast<int>(workers_.size()))
        return 0;
    const auto& w = workers_[worker_index];
    if (w->warming_up.load()) return 0;
    std::shared_lock lk(w->gpu_mu);
    return worker_pixel_ceiling_locked(*w, "unet_sample");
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
        // list_checkpoints_of_kind returns ONLY Ready (hashed) entries — the
        // filter lives in the registry accessor — so the burrow never advertises
        // that it can accept work for an unhashed model.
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


}  // namespace foxburrow
