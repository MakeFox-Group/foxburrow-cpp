#include <ATen/cuda/CUDAContext.h>   // getCurrentCUDAStream — lane sync, not device sync
#include "foxburrow/cuda_allocator.hpp"   // emptyStockCache on family switch
#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/residency.hpp"
#include "foxburrow/dispatcher.hpp"
#include "foxburrow/lora_master.hpp"
#include "foxburrow/prepared_sdxl_model.hpp"
#include "foxburrow/dtype.hpp"
#include "foxburrow/scheduler_driver.hpp"   // §S.6 ReadyPool size -> drain-before-pull backpressure

#include "foxburrow/clip_g.hpp"
#include "foxburrow/component_id.hpp"   // content_tag / payload_hash_of (shared payload-key helpers)
#include "foxburrow/cost_model.hpp"
#include "foxburrow/model_cache.hpp"       // ModelPool: SDXL checkpoints live here now
#include "foxburrow/host_warmer.hpp"       // the bot's cache map + readiness hints
#include "foxburrow/model_loader_gate.hpp" // was reaching us via cache.hpp, now deleted
#include "foxburrow/sdxl_components.hpp"   // load_checkpoint_pooled
#include "foxburrow/stage_bus.hpp"   // ComponentLoadScope (LOAD_LORA / BAKE_LORA timing)
#include "foxburrow/lora_bake.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/gpu_class.hpp"
#include "foxburrow/family_traits.hpp"
#include "foxburrow/planner_shadow.hpp"   // measured term of the pixel advertisement
#include "foxburrow/clip_l.hpp"
#include "foxburrow/image_ops.hpp"
#include "foxburrow/png_writer.hpp"
#include "foxburrow/qwen3_tokenizer.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/sdxl_checkpoint_loader.hpp"
#include "foxburrow/sdxl_pipeline.hpp"
#include "foxburrow/traffic_stats.hpp"
#include "foxburrow/video_preemption.hpp"  // step 1: stop advertising while clearing a card
#include "foxburrow/work_queue.hpp"   // live_lane_counts: lane busy/queued truth
#include "foxburrow/progress.hpp"
#include "foxburrow/unet.hpp"
#include "foxburrow/upscale_op.hpp"
#include "foxburrow/bgremover_cache.hpp"
#include "foxburrow/cuda_arena.hpp"   // LifetimeScope/WeightTenantScope for warm_pinned_models
#include "foxburrow/tagger_cache.hpp"
#include "foxburrow/joycaption.hpp"
#include "foxburrow/vlm_model.hpp"
#include "foxburrow/upscaler_cache.hpp"
#include "foxburrow/vae.hpp"
#include "foxburrow/vae_cache.hpp"
#include "foxburrow/zimage_pipeline.hpp"
#include "foxburrow/flux2_pipeline.hpp"
#include "foxburrow/anima_pipeline.hpp"
#include "foxburrow/ltx_pipeline.hpp"
#include "foxburrow/minimax_h3_pipeline.hpp"
#include "foxburrow/t5_tokenizer.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <set>
#include <unordered_set>

namespace foxburrow {

// The physical card behind a worker's device. Workers no longer carry a ledger
// handle: residency belongs to the card, and anyone who wants it asks Gpus.
// This is a vector index, so resolving per call is cheaper than keeping a
// second pointer in step with the ledger's lifetime.
static Gpu& card_for_device(torch::Device d) {
    return Gpus::instance().card(d.index());
}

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

    if (!config_.t5_tokenizer_json.empty()) {
        spdlog::info("dispatcher: loading T5 tokenizer from {}",
                     config_.t5_tokenizer_json.string());
        t5_tok_ = std::make_unique<T5Tokenizer>(
            T5Tokenizer::load(config_.t5_tokenizer_json));
    }

    // There are no file-backed Cache<T> stores left. Every host byte the daemon
    // accounts for is a materialised master in a [cache-N] ModelPool, which is
    // what makes `size_gib` mean one thing. The four Cache<CachedSafetensors>
    // stores that used to sit here (ckpt/lora/vae/ltx) held mmaps, not bytes,
    // and charged file sizes against a second set of budgets -- the
    // checkpoint_gib double-apply. Their knobs are gone with them.

    // The VLM has no cache of its own any more: it is a Model<VLMModel> master
    // in the [cache-3] forever pool with one DeviceCopy per card, exactly like
    // the upscaler and bgremover. What that deletes is worth naming, because it
    // was the whole reason this store looked like a host cache:
    //
    //   - the key was `<dir>/<name>@<device>`, so the DEVICE was part of the
    //     identity and one model on two cards was two unrelated entries;
    //   - the registry Token could not live in the cache value, so a side map
    //     (vlm_reg_ + its mutex) held (key -> token+device) and an on_evict hook
    //     kept the two halves in step in both directions.
    //
    // A DeviceCopy holds its own token and is keyed by cuda_index, so both the
    // synthetic key and the side map are structurally gone rather than tidied.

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
    // Stashed for wire_pool_eviction(): ModelCache::init() runs AFTER this
    // constructor, so the pool cannot be touched here.
    pipeline_drop_ = queue_pipeline_drop;

    // The second registration that used to live here -- on the checkpoint FILE
    // cache -- is gone with that cache. It fired for the same reason and ran the
    // same lambda: a pipeline holding an evicted checkpoint pins host memory.
    // The pool is now the only store that evicts, and wire_pool_eviction()
    // attaches pipeline_drop_ to it, so the behaviour is unchanged and there is
    // one registration instead of two.

    ModelRegistry::Config rcfg;
    rcfg.checkpoint_dirs = config_.checkpoint_dirs;
    rcfg.lora_dirs       = config_.lora_dirs;
    rcfg.zimage_dirs     = config_.zimage_dirs;
    rcfg.flux2_dirs      = config_.flux2_dirs;
    rcfg.anima_dirs      = config_.anima_dirs;
    rcfg.ltx_dirs        = config_.ltx_dirs;
    rcfg.h3_dirs         = config_.h3_dirs;
    rcfg.hasher_threads  = config_.hasher_threads;
    rcfg.reconcile_minutes = config_.reconcile_minutes;
    registry_ = std::make_unique<ModelRegistry>(std::move(rcfg));
    // The host warmer resolves map/hint stems through the registry, so it is
    // built right after it. The pools it warms into exist only after
    // ModelCache::init(); every pool touch inside it is guarded on that.
    warmer_ = std::make_unique<HostWarmer>(*this);
    set_cold_policy(config_.cold_claim_refuse);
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
    // VLM (JoyCaption) — single hardcoded model under `vlm_dir`. Resolved lazily
    // through vlm_cache_ on first caption; the dir lives on config_.vlm_dir.
    if (!config_.vlm_dir.empty()) {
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
        // No residency handle to hand over: the arena is per physical
        // cuda_index, and every split lane of that card reaches the same one
        // through residency_of(). The "make sure all lanes get the SAME
        // registry" rule that used to live here is now unstateable.
        auto w = std::make_unique<Worker>(idx, dev, std::move(gcfg), this);
        workers_.push_back(std::move(w));
        ++idx;
    }

    // Nothing to install any more. The global registry table existed so a cache
    // loading on some thread could find the device's ledger; every one of those
    // callers now goes through Gpus::instance().card(idx), which owns it.

    // THE TERMINAL OOM HOOK IS GONE. It was phase 4 of a ladder that no longer
    // has phases 1-3.
    //
    // Its job was to free the ACTIVE model -- the worker's cached pipeline,
    // which the ledger's own teardown deliberately protected and therefore
    // could never reclaim. That protection is exactly why a last-resort hook
    // outside the ledger had to exist: the one thing holding the card down was
    // the one thing the ledger refused to touch, so without an escape hatch a
    // card could wedge permanently.
    //
    // The arena has no such blind spot. A pinned slot is untouchable while a
    // stage is reading it and available the instant that stage ends, so the
    // "protected forever" state the hook existed to escape cannot arise. And
    // the ladder above it is gone: allocation makes room or reports an exact
    // shortfall, rather than failing and escalating through recovery phases.


    // Legacy worker_loop / async_loop / tagger_worker_loop /
    // stage_runner_loop / worker_recovery_loop threads are no longer
    // started. The single foxburrow architecture (WorkQueue +
    // SchedulerDriver + GpuRunner) is the only consumer; atomic jobs
    // call run_tag/run_upscale/run_bgremove/run_caption synchronously
    // on the runner thread, and Generate calls Dispatcher::generate_direct
    // which runs the pipeline on the caller (runner) thread.

    // Eager-load of the pinned/preload aux models is NOT done here any more:
    // the ctor runs BEFORE the arena carve, so everything a pinned tagger
    // allocated landed in STOCK and stayed there for the process lifetime.
    // main calls warm_pinned_models() after the carve so the tagger lands in
    // the weights/pool bands instead.

    // Legacy central tagger dispatch thread retired — TagJob::run
    // calls foxburrow::run_tag directly on the GpuRunner thread.
}

// See the ctor note: runs post-carve from main, before the HTTP/WS servers
// accept work. The body is the ctor's old eager-load block, unchanged except
// the tagger load now runs under an explicit Weights lifetime + tenant scope.
void Dispatcher::warm_pinned_models() {
    // Eager-load pinned + preload models on each worker. A name is routed
    // to whichever cache claims it (upscaler / tagger / bgremover) — the
    // operator names the model and the dispatcher picks the cache. The two
    // lists differ only in eviction policy: pinned was pin_model()'d in the
    // ctor so the LRU treats it as never-evict; preload is evictable when
    // VRAM gets tight. Both share the same load path here.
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

        // TAGGERS ARE PIN-OR-NOTHING — and this is a TAGGER-ONLY exception,
        // the single model class allowed to sit outside the everything-is-
        // evictable convention (owner policy, 2026-08-16). Do not extend this
        // shape to any other family. The tag path is a SIDE thread (WS asio
        // pool) running parallel to the workqueue, so its model must be
        // resident with workspace reserved BEFORE real work lands and must
        // never be evicted out from under an in-flight forward — which is
        // exactly what `pinned` means: a card with the tagger pinned can
        // ALWAYS tag, no matter what else it is running. A tagger listed
        // under `preload` (evictable) is therefore an operator error: it is
        // skipped with a warning rather than half-served. run_tag refuses any
        // tagger that is not pinned on the serving card, so a card with no
        // pinned tagger serves no tags, full stop — and advertises
        // tag_slots=0 honestly.
        for (const auto& [m, mode] : to_load)
            if (taggers_avail.count(m) && mode != "pinned")
                spdlog::warn("dispatcher: tagger '{}' listed as {} on {} — "
                             "taggers serve only where PINNED; ignoring the "
                             "listing (move it to `pinned` in the GPU section)",
                             m, mode, w->device.str());

        for (const auto& [m, mode] : to_load) {
            if (taggers_avail.count(m)) {
                if (mode != std::string("pinned"))
                    continue;   // pin-or-nothing — warned above
                spdlog::info("dispatcher: eager-loading tagger '{}' on {} ({})",
                             m, w->device.str(), mode);
                try {
                    {
                        c10::cuda::CUDAGuard g(w->device);
                        // Weights lifetime + tenant name: the model's tensors
                        // go to the weights band (left edge, fixed block)
                        // under the tagger's own slot label, instead of riding
                        // whatever lifetime this thread happens to carry
                        // (Bootstrap → middle, i.e. permanent mid-arena pins
                        // wedging the frontiers apart).
                        auto tagger = [&] {
                            fb::WeightTenantScope tenant(m);
                            fb::LifetimeScope weights(fb::Lifetime::Weights);
                            return global_tagger_cache().get(m, w->device);
                        }();
                        at::cuda::getCurrentCUDAStream(w->device.index()).synchronize();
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
                        at::cuda::getCurrentCUDAStream(w->device.index()).synchronize();
                        const std::size_t resv_after = cca::getDeviceStats(didx).reserved_bytes[0].current;
                        std::size_t free_after = 0;
                        cudaMemGetInfo(&free_after, &total_b);
                        const double MB = 1024.0 * 1024.0;
                        const std::size_t phys_held = (free_before > free_after) ? (free_before - free_after) : 0;
                        const std::size_t resv_delta = (resv_after > resv_before) ? (resv_after - resv_before) : 0;
                        const std::size_t pool_bytes = std::max(phys_held, resv_delta);
                        // The tagger's retained MemPool no longer needs declaring
                        // to anyone. It used to be measured here as a delta and
                        // handed to reserve_pinned_workspace so generation
                        // admission would subtract it -- a measurement that was
                        // fragile by construction, since it inferred a size from
                        // two before/after polls taken around a load.
                        //
                        // The pool is a region the arena carves, so it is
                        // already outside the admission figure rather than
                        // something to notify a separate accountant about.
                        spdlog::info("dispatcher: tagger '{}' on {} — pinned workspace pool "
                                     "{:.1f} MiB held resident (reused per tag)",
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
                        at::cuda::getCurrentCUDAStream(w->device.index()).synchronize();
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
                        at::cuda::getCurrentCUDAStream(w->device.index()).synchronize();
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
}

std::set<int> Dispatcher::devices_with_pinned_tagger() const {
    std::set<int> out;
    std::set<std::string> taggers;
    try {
        for (auto& n : global_tagger_cache().available_names()) taggers.insert(n);
    } catch (...) {}
    for (const auto& w : workers_) {
        if (!w->device.is_cuda()) continue;
        for (const auto& m : w->gpu.pinned_models) {
            if (taggers.count(m)) {
                out.insert(w->device.index());
                break;
            }
        }
    }
    return out;
}

Dispatcher::~Dispatcher() {
    stopping_ = true;
    // Drop the registry's settle callback FIRST. It captures `this` and runs on
    // a hasher / inotify thread; leaving it installed while our members unwind
    // is a use-after-free window. Clearing it here closes that window, and
    // ~ModelRegistry then joins those threads.
    if (registry_) registry_->set_on_inventory_settled(nullptr);
    // No worker threads to join — the foxburrow GpuRunner owns the per-card
    // thread. There is no longer a global table to drop the registries from:
    // each ledger is owned by its Gpu and outlives the Workers that borrowed a
    // handle to it, which is strictly safer than the old teardown ordering it
    // replaces (that loop existed to make dangling global pointers fail fast).
}


std::optional<torch::Device> Dispatcher::find_aux_for_model(
    const std::string& model_name) const
{
    if (model_name.empty()) return std::nullopt;
    for (const auto& w : workers_) {
        if (w->warming_up.load()) continue;
        // Never hand an aux/handoff target to a quarantined card (audit MED).
        if (w->health.load(std::memory_order_relaxed)
                == Worker::Health::Quarantined) continue;
        if (w->gpu.role != GpuRole::Aux && w->gpu.role != GpuRole::Mixed) continue;
        if (w->gpu.pinned_models.count(model_name) == 0) continue;
        return w->device;
    }
    return std::nullopt;
}

namespace {

// Bytes that COULD genuinely be freed on a device to make room for a NEW
// placement. Counts only entries the eviction planner (reserve_for) is actually
// allowed to drop — non-pinned (a pinned entry is an in-flight/just-claimed
// component a runner holds; reserve_for skips it) — and excludes the TARGET
// model being placed when it is already resident here (`target_resident`): its
// bytes are not headroom we can reclaim to fit itself, so counting them
// over-credits the card's evict-to-fit capacity (audit MED). The snapshot only
// ever contains genuinely-resident entries, so every counted entry is real.
std::size_t evictable_bytes_on(const Gpu& card,
                               bool target_resident,
                               std::size_t target_resident_bytes)
{
    if (!card.has_residency()) return 0;
    // GROUP BY CONTENT, NOT BY ROW (content_key.hpp's own warning, previously
    // ignored here): rows sharing a payload digest are ONE set of bytes on the
    // card — the stock CLIP-L/G shared across dozens of SDXL merges is the
    // live case (maltose 2026-08-16: 23 clip_g rows summing 30 GiB for far
    // fewer physical copies). Summing per row over-credits evict-to-fit,
    // admits placements the card cannot actually clear for, and every one of
    // those lands as displacement churn — the amplifier behind the NaN storm.
    // A digest group with ANY pinned row contributes NOTHING: evicting the
    // unpinned aliases frees no bytes while a pinned holder remains.
    std::unordered_map<std::uint64_t, std::pair<std::size_t, bool>> groups;
    std::uint64_t synth = 0;   // rows with no content identity stay per-row
    for (const auto& e : card.residency_snapshot()) {
        const std::uint64_t g = e.payload.valid()
            ? (e.payload.digest.hi ^ (e.payload.digest.lo * 0x9e3779b97f4a7c15ull))
            : ++synth;
        auto& [bytes, any_pinned] = groups[g];
        bytes = std::max(bytes, e.bytes);
        any_pinned = any_pinned || e.pinned;
    }
    std::size_t evictable = 0;
    for (const auto& [g, v] : groups) {
        (void)g;
        if (!v.second) evictable += v.first;
    }
    // Don't propose evicting the model we're trying to place: subtract its
    // resident footprint so the evict-to-fit math can't claim to "make room"
    // by dropping the very weights it needs.
    if (target_resident)
        evictable -= std::min(evictable, target_resident_bytes);
    return evictable;
}

}  // namespace

std::optional<torch::Device> Dispatcher::find_placement_for(
    std::size_t predicted_bytes,
    const std::string& required_capability,
    std::function<bool(torch::Device)> is_resident,
    std::optional<torch::Device> preferred_local) const
{
    // Honest-floor physical free per device. cudaMemGetInfo is a fresh physical
    // query so off-ledger usage from OTHER processes is caught — this is
    // INTENTIONALLY re-sampled on every find_placement_for invocation (the
    // freshness-per-DECISION contract). The only optimization is collapsing
    // duplicate samples WITHIN this one call: the per-call cache below queries each
    // device at most ONCE even if several candidates resolve to it, instead of a
    // cudaMemGetInfo (sync + driver call) per candidate. The cache is a local —
    // it is born and dies inside this single decision, so the next placement
    // decision re-queries from scratch.
    std::unordered_map<int, std::size_t> free_cache;
    auto free_on = [&free_cache](torch::Device d) -> std::size_t {
        if (!d.is_cuda()) return SIZE_MAX;
        const int di = d.index();
        if (auto it = free_cache.find(di); it != free_cache.end()) return it->second;
        // THE ARENA'S FREE, not the driver's.
        //
        // This ranked aux candidates by cudaMemGetInfo, which was the right
        // question right up until we started carving the whole card at startup.
        // After the carve the driver reports the same small unclaimed remainder
        // on EVERY card whatever is loaded on it, so the ranking degenerated to
        // noise -- a silent orphan (section 5.3): still running, still returning
        // a plausible number, no longer measuring what its caller believes.
        //
        // The driver poll survives only for a card we are not the allocator for.
        std::size_t free_b = 0;
        auto& card = foxburrow::Gpus::instance().card(di);
        if (card.has_residency() && card.available_bytes() != SIZE_MAX) {
            free_b = card.available_bytes();
        } else {
            std::size_t total_b = 0;
            c10::cuda::CUDAGuard guard(d);
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) free_b = 0;
        }
        free_cache.emplace(di, free_b);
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

    auto& gpus = Gpus::instance();
    for (std::size_t i = 0; i < workers_.size(); ++i) {
        const auto& w = workers_[i];
        if (!w->device.is_cuda()) continue;
        if (w->warming_up.load()) continue;
        // A quarantined card must never be picked as a placement / handoff
        // target — it has been masked out of capacity for a reason (audit MED).
        if (w->health.load(std::memory_order_relaxed)
                == Worker::Health::Quarantined) continue;
        // capabilities_derived is rewritten (std::set copy-assign) by the
        // registry-settle writer under unique_lock(gpu_mu) — every other
        // reader in this file takes the shared lock, and this one, reached
        // from the GPU runner thread mid-generate (VAE handoff / hires
        // upscaler aux finders), was missed (round-6). Scoped to the test
        // only: never held across free_on()/arena reads (lock order).
        if (!required_capability.empty()) {
            bool ok;
            {
                std::shared_lock lk(w->gpu_mu);
                ok = gpu_has_capability(w->gpu, required_capability);
            }
            if (!ok) continue;
        }

        // Guard the index: a stale/out-of-range worker must not throw on the
        // dispatch path — skip the candidate (audit LOW). A cpu-lane worker
        // (device.index() == -1) is skipped by the <0 guard.
        if (w->device.index() < 0 || w->device.index() >= static_cast<int>(gpus.card_count())) continue;
        if (w->index < 0 || w->index >= static_cast<int>(gpus.lane_count())) continue;

        const std::size_t free_now = free_on(w->device);
        const bool resident = is_resident && is_resident(w->device);
        // Evictable bytes are only safely reclaimable if the worker is
        // currently IDLE. A busy worker has live tensors in those
        // non-pinned entries — yanking them would crash the in-flight job.
        // Live runner state: fully idle = not running a stage AND nothing
        // queued. A busy worker has live tensors in non-pinned residency
        // that we MUST NOT yank — that would crash the in-flight job.
        // Occupancy is the LANE's, so it is read by w->index. This previously
        // indexed by the CARD ordinal (device.index()) -- the same lane-vs-card
        // confusion the guard above was written to avoid, just in the other
        // direction. The two coincide only while nothing is split.
        const auto& wg2 = gpus.lane(w->index);
        const bool truly_idle =
            (wg2.busy_status() == Gpu::Busy::Ready) && (wg2.pending_work() == 0);
        // When the target is already resident here, don't count its own
        // footprint as evict-to-fit headroom (we won't drop the weights we're
        // placing). predicted_bytes is the conservative footprint cap.
        const std::size_t evictable = (w->device.is_cuda() && card_for_device(w->device).has_residency() && truly_idle)
            ? evictable_bytes_on(card_for_device(w->device), resident, predicted_bytes)
            : 0;
        const std::size_t queue = 0;   // no per-worker queue anymore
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
            // NOTHING TO DO. This used to pre-evict on the winning card from a
            // FOREIGN thread -- the cross-GPU placement caller, running
            // concurrently with the winner's own runner -- and the comment here
            // recorded exactly how sharp that was: an empty keep-set would let
            // it evict a component the runner had just claimed and was about to
            // forward on, a TOCTOU eviction-vs-in-flight UAF. It defended
            // itself by passing pinned_model_tokens() as hard_active.
            //
            // The defence is now structural rather than argumentative. A pinned
            // slot refuses displacement outright, so a foreign thread cannot
            // take one however it asks -- and it does not need to ask at all,
            // because the winner's own load will displace exactly the slot it
            // claims, on its own thread, when it gets there.
            break;
        }
    }
    return winner.device;
}

std::optional<torch::Device> Dispatcher::find_vae_aux_device(
    torch::Device local_device,
    std::size_t predicted_bytes,
    const std::string& vae_identity,
    const std::string& vae_qualifier) const
{
    // Wrap the unified placement picker for the SDXL pipeline's VAE
    // handoff hook. Returns nullopt to keep VAE decode local.
    auto pick = find_placement_for(
        predicted_bytes,
        /*capability=*/"sdxl",   // any SDXL-capable card can decode the VAE
        [vae_identity, vae_qualifier](torch::Device d) {
            return !vae_identity.empty() && global_vae_cache().has_entry(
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
        // Read the GPU's live busy/queue from the LOGICAL lane index (w->index), which is
        // this worker's position in Gpus by construction (workers_ and Gpus lanes are built
        // in the same order). device.index() is the PHYSICAL cuda ordinal — identical when
        // unsplit, but with parallel_stages>1 several lanes share one ordinal, so it read
        // the wrong lane's busy/queue (and lane N's state was invisible entirely).
        // CUDA_VISIBLE_DEVICES confines to enabled cards, so this is also correct on a
        // partially-enabled box. A non-CUDA worker has no Gpus[] entry → keep the defaults.
        const int gi = w->device.is_cuda() ? w->index : -1;
        if (gi >= 0 && gi < static_cast<int>(Gpus::instance().lane_count())) {
            const auto& g = Gpus::instance().lane(gi);
            s.busy        = (g.busy_status() == Gpu::Busy::Busy);
            s.queue_depth = g.pending_work();
        }
        s.warming_up  = w->warming_up.load();
        // Sum both counters: the LANE counts jobs finished on the live stage path
        // (every job in practice), the Worker counts the two direct paths
        // (SD15-only generate_direct, and fusion's batch path, off by default).
        // Reading only the Worker one is why this field was a permanent 0.
        s.jobs_completed = w->jobs_completed.load()
                         + (gi >= 0 && gi < static_cast<int>(Gpus::instance().lane_count())
                                ? Gpus::instance().lane(gi).jobs_completed() : 0);

        // Health snapshot (D53, first honest writer): Worker::Health was
        // initialized Healthy and STORED NOWHERE, so this field read
        // "healthy" forever — including while a card sat offline with a
        // poisoned context. The one real authority is the card's power
        // state (the poison→offline wire announces deaths), so health is
        // DERIVED from it here, reason included. Display-only: dispatch
        // guards keep their own semantics (a locally-excluded card is
        // deliberately not identical to quarantined — see the B3 comment at
        // the candidate filter) until the P4 health consolidation.
        const auto h = w->health.load(std::memory_order_relaxed);
        bool derived_quarantined = (h == Worker::Health::Quarantined);
        std::string derived_reason;
        if (!derived_quarantined && Gpus::initialised() &&
            w->device.index() >= 0 &&
            w->index < static_cast<int>(Gpus::instance().lane_count())) {
            const auto& card = Gpus::instance().lane(w->index).card();
            if (card.power_status() == Gpu::Power::Offline) {
                derived_quarantined = true;
                derived_reason = card.offline_reason();
            }
        }
        s.health = derived_quarantined ? "quarantined" : "healthy";
        if (derived_quarantined) {
            if (derived_reason.empty()) {
                std::lock_guard rl(w->health_reason_mu);
                derived_reason = w->health_reason;
            }
            s.health_reason = std::move(derived_reason);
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
                || w->device.index() < 0   // non-CUDA (cpu-lane) worker → no Gpus[] entry; treat as online
                || w->device.index() >= static_cast<int>(Gpus::instance().lane_count())
                || (Gpus::instance().lane(w->index).card().power_status() == Gpu::Power::Online
                    && !Gpus::instance().lane(w->index).card().defragging()));

        // Active-model signal (cold-load visibility): the checkpoint the GPU's
        // current unit of work is on + how long it's been running. The bot
        // crosses this with loaded_models to detect in-flight cold loads.
        if (Gpus::initialised()
            && w->device.index() >= 0
            && w->device.index() < static_cast<int>(Gpus::instance().lane_count())) {
            const auto& g = Gpus::instance().lane(w->index);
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

        // GpuLedger snapshot — sorted most-recently-used first. CUDA workers
        // only: card_for_device(non-CUDA) throws out of the status path.
        if (w->device.is_cuda() && card_for_device(w->device).has_residency()) {
            auto snap = card_for_device(w->device).residency_snapshot();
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
            s.free_vram_bytes  = card_for_device(w->device).arena_free_vram();
            s.total_vram_bytes = card_for_device(w->device).arena_total_vram();
        }
        out.push_back(std::move(s));
    }
    return out;
}

namespace {

// cached_open() and the four Cache<CachedSafetensors> stores behind it are GONE;
// call sites use SafetensorsFile::open() directly.
//
// The raw-file layer was never a pool: open() is ::open + fstat + mmap and reads
// no tensor data, so what the cache "held" was an mmap, not host bytes -- yet it
// charged the full file size against a budget. That is the checkpoint_gib
// double-apply (350 GiB nominal twice on a 503 GiB box). The bulk reads happen
// later, when a master's materialise() touches the tensors, and THAT is already
// under the model_loader_gate. Gating the mmap as well bounded the wrong thing
// and put a second permit acquisition underneath producers that already hold
// one -- the nested-gate deadlock shape.
//
// Whoever needs a file to outlive the call pins it (src_pin on ComponentModel),
// so the file layer is exactly what the plan says it is: transient input to
// produce(), released when the master publishes.

// §7.6.2 .fpcache-persisted per-component payloads, keyed by component + load dtype
// + the verified full-file digest. The versioned namespace excludes historical
// sampled payloads. Distinct load dtypes have separate entries; names and
// timestamps do not authorize reuse of component bytes.
std::string payload_key(const char* comp, c10::ScalarType dt, const std::string& ctag) {
    return std::string("fox_pl_full_v1_") + comp + "_" + std::to_string(static_cast<int>(dt))
         + "_" + ctag;
}
SDXLCheckpointPayloads read_cached_payloads(ModelRegistry& reg,
                                            const std::filesystem::path& path,
                                            c10::ScalarType dt,
                                            const std::string& verified_tag = {}) {
    const std::string ctag = verified_tag.empty() ? content_tag(path) : verified_tag;
    auto rd = [&](const char* comp) {
        auto v = reg.file_extra(path, payload_key(comp, dt, ctag));
        return v ? payload_from_hex(*v) : ComponentPayloadHash{};
    };
    return SDXLCheckpointPayloads{rd("unet"), rd("clip_l"), rd("clip_g"), rd("vae")};
}
// Same read, reachable from outside this TU (Stage::keep_set). Defined as a
// free function so the member below is a one-liner and the anonymous-namespace
// helper above stays the single implementation.
SDXLCheckpointPayloads payloads_for_path(ModelRegistry& reg,
                                         const std::filesystem::path& path,
                                         c10::ScalarType dt) {
    return read_cached_payloads(reg, path, dt);
}
void persist_payloads(ModelRegistry& reg, const std::filesystem::path& path,
                      c10::ScalarType dt, const SDXLCheckpoint& ck,
                      const std::string& ctag) {
    reg.set_file_extra(path, payload_key("unet",   dt, ctag), ck.unet_payload.digest.hex());
    reg.set_file_extra(path, payload_key("clip_l", dt, ctag), ck.clip_l_payload.digest.hex());
    reg.set_file_extra(path, payload_key("clip_g", dt, ctag), ck.clip_g_payload.digest.hex());
    if (ck.vae_payload.valid())
        reg.set_file_extra(path, payload_key("vae", dt, ctag), ck.vae_payload.digest.hex());
}

// Lazily get-or-create the pipeline for `family` on this worker. For SDXL,
// pipelines are per-checkpoint (multi-residency); ZImage stays single-
// instance per worker for now. The GpuLedger coordinates eviction across
// all per-checkpoint SDXL pipelines plus the aux caches.
template <typename WorkerT>
Pipeline* ensure_pipeline(WorkerT* w,
                          ModelFamily family,
                          const std::string& checkpoint_label,
                          c10::ScalarType dtype,
                          const ClipBPE* bpe,
                          const Qwen3Tokenizer* qwen_tok,
                          const T5Tokenizer* t5_tok,
                          std::size_t cudnn_workspace_bytes,
                          double baked_evict_priority = 1.0,
                          AuxDeviceFinder aux_finder = {})
{
    // GPU-split terminal-OOM: a peer lane on this physical card exhausted its OOM ladder
    // and marked us. Drop OUR pipelines now — we are on this lane's own runner thread,
    // between stages, so it is safe here and nowhere else. Frees the VRAM the peer could
    // not reach, which is what stops the card wedging permanently.
    // MUST be before the family dispatch: this used to sit inside the SDXL branch, so an
    // Anima/Wan/LTX/Z-Image/Flux2 lane never drained the marker and never released its
    // VRAM for the OOMed peer — the exact permanent wedge the marker exists to prevent.
    // The pending_drop_all rescue that lived here is DELETED (root-cause
    // campaign): the flag was declared and read but NEVER WRITTEN anywhere
    // in the tree — dead code that read as coverage for the peer-OOM wedge
    // while providing none, which is part of why the D2 handle-leak wedge
    // went unfixed. The wedge's CAUSE is now closed by
    // SDXLPipeline::HandleScope (handles released on every unwind), so the
    // dead rescue is removed rather than wired up.

    // Cross-family pipeline eviction (regardless of which branch
    // below handles the new family). ZImage + Flux2 Pipeline objects
    // retain internal tensor state (block prefetcher buffers, Qwen3
    // weights, S3-DiT cache, …) that GpuLedger doesn't see — those
    // orphans starve the new family even when the registry says
    // "545 MiB resident" and cudaMemGetInfo says "9 GiB free."
    if (w->current_family != ModelFamily::Unknown
        && w->current_family != family) {
        // DEMAND-DRIVEN cross-family teardown.
        //
        // This used to destroy EVERY other family's pipeline on every switch, so
        // one LTX job wiped all the SDXL components off the card and vice versa —
        // residency was a function of the last job's family, not of card size. On
        // 12 GiB that is mostly unavoidable (LTX's Gemma alone is 8.9 GiB), but on
        // 24-32 GiB SDXL + Anima + LTX genuinely co-reside, and tearing them down
        // means reloading tens of GiB for room that was never needed.
        //
        // Now: keep other-family pipelines while the card has room for the
        // incoming family, and drop LEAST-RECENTLY-USED first only until it fits.
        // The orphan-tensor-state problem the original teardown solved is
        // unchanged — a dropped pipeline still releases its retained buffers; we
        // simply stop dropping pipelines nobody is short of memory for.
        w->pipeline_family_last_used[family] = std::chrono::steady_clock::now();
        // Card-aware keep estimate. The constant this replaces was blind to the
        // card, and quantization is a per-card fork of the same master: Anima's
        // DiT is 2441 MiB where there are fp8 tensor cores and 4016 without,
        // and LTX's Gemma is 8900 MiB packed NVFP4 against 24576 dequantised on
        // Ada. One number for both cannot be right on either.
        const GpuClass gclass = GpuClass::of(Gpus::instance().lane(w->index).card());
        const auto* traits = FamilyRegistry::instance().find(family);
        const std::size_t need = traits ? traits->keep_estimate(gclass)
                                        : 6ull * 1024 * 1024 * 1024;   // unknown → assume big

        auto room = [&]() -> std::size_t {
            return w->device.is_cuda() ? card_for_device(w->device).available_bytes() : std::size_t{0};
        };
        auto have_room = [&]() { return w->device.is_cuda() && card_for_device(w->device).has_residency() && room() >= need; };

        // Candidates: every OTHER family's pipeline plus, as one unit, the SDXL
        // map (only when switching away from SDXL). Coldest first.
        struct Cand { std::chrono::steady_clock::time_point when; ModelFamily fam; bool sdxl_map; };
        std::vector<Cand> cold;
        for (auto& [fam, p] : w->pipelines) {
            if (fam == family || !p) continue;
            auto it = w->pipeline_family_last_used.find(fam);
            cold.push_back({it != w->pipeline_family_last_used.end()
                                ? it->second : std::chrono::steady_clock::time_point{},
                            fam, false});
        }
        if (family != ModelFamily::SDXL && !w->sdxl_pipelines.empty()) {
            auto it = w->pipeline_family_last_used.find(ModelFamily::SDXL);
            cold.push_back({it != w->pipeline_family_last_used.end()
                                ? it->second : std::chrono::steady_clock::time_point{},
                            ModelFamily::SDXL, true});
        }
        std::sort(cold.begin(), cold.end(),
                  [](const Cand& a, const Cand& b) { return a.when < b.when; });

        bool freed_any = false;
        for (const auto& c : cold) {
            if (have_room()) {
                spdlog::debug("worker[{}]: family switch {} → {}; KEEPING {} "
                              "({:.0f} MiB free covers the {:.0f} MiB it needs)",
                              w->index, family_to_string(w->current_family),
                              family_to_string(family), family_to_string(c.fam),
                              room() / (1024.0 * 1024.0), need / (1024.0 * 1024.0));
                break;   // sorted coldest-first: if this one stays, the warmer ones do too
            }
            if (c.sdxl_map) {
                spdlog::info("worker[{}]: family switch {} → {}; releasing {} SDXL "
                             "pipeline(s) ({:.0f} MiB free < {:.0f} MiB needed)",
                             w->index, family_to_string(w->current_family),
                             family_to_string(family), w->sdxl_pipelines.size(),
                             room() / (1024.0 * 1024.0), need / (1024.0 * 1024.0));
                w->sdxl_pipelines.clear();
                w->sdxl_pipeline_last_used.clear();
            } else {
                spdlog::info("worker[{}]: family switch {} → {}; releasing prior {} "
                             "pipeline ({:.0f} MiB free < {:.0f} MiB needed)",
                             w->index, family_to_string(w->current_family),
                             family_to_string(family), family_to_string(c.fam),
                             room() / (1024.0 * 1024.0), need / (1024.0 * 1024.0));
                w->pipelines.erase(c.fam);
            }
            freed_any = true;
        }
        // Stock-only, and only when something was actually released. Family
        // switches fire constantly at peak on the video co-tenant cards; the
        // full sweep here decommitted the just-released pipeline's granules
        // that the incoming family immediately re-mapped — part of the
        // sweep<->remap driver-lock thrash (2026-08-27).
        if (freed_any) {
            fb::FbCudaAllocator::instance().emptyStockCache();
        }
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
        // left the FileCache — the SDXLPipeline holds the loaded weights).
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
                    w->sdxl_pipeline_last_used.erase(stem);   // keep recency in step
                }
            }
        }

        // Bound the per-worker SDXL pipeline hoard — DEMAND-DRIVEN.
        //
        // This map is keyed by checkpoint and only cleared on a FAMILY switch, so
        // a card cycling through SDXL checkpoints accumulates one pipeline PER
        // MODEL, and each pipeline's SDXLPipeline strong-holds that model's
        // CLIP/UNet/VAE (use_count>1). The registry's stale-eviction then DECLINES
        // to free them ("freed 0.0 MiB") and the card fills until it OOMs.
        // Destroying a pipeline releases the strong refs so its components fall to
        // use_count==1 — still warm in the content caches, but now evictable.
        //
        // This USED TO shed every other-model pipeline on every prepare, which
        // fixed the OOM but made residency independent of card size: a 22.5 GiB
        // 3090 Ti held exactly ONE 6.7 GiB model set and reloaded the whole set on
        // every switch. Measured on Maltose: 702 unloads against 1 real eviction,
        // ~4 LOAD_* stages per job, and 16-22% of busy time spent loading weights
        // that were already on the card a moment earlier.
        //
        // Now: keep other-model pipelines while the card has room, and shed only
        // as much as the incoming model actually needs — COLDEST FIRST. On a 12 GiB
        // card two sets genuinely do not fit, so this still sheds one per switch
        // and behaves exactly as before. On 16/24 GiB it keeps 2-3 models warm.
        // A pinned pipeline (a concurrent stage holds it) is never shed; it sheds
        // on a later prepare once unpinned. Safe here: runner thread, between stages.
        w->sdxl_pipeline_last_used[checkpoint_label] = std::chrono::steady_clock::now();
        // A prepare for a pipeline ALREADY in this worker's map makes NOTHING
        // new resident — the map's unique_ptr holds its UNet/CLIPs/VAE strong
        // refs and prepare only spends activation bytes. Charging the full
        // declared set here shed a warm 4.9 GiB sibling on EVERY prepare on
        // any card whose available_bytes can never reach kSetBytes (maltose
        // 12 GiB: 560 sheds / 388 jobs in one hour), to free room a resident
        // set never spends. Race-safe by construction: sdxl_pipelines is only
        // mutated on this worker's runner thread (this function), and the
        // pending_sdxl_drops drain above — the sole cross-thread shed input —
        // runs on THIS thread and explicitly never drops checkpoint_label.
        const auto res_it = w->sdxl_pipelines.find(checkpoint_label);
        const bool incoming_resident =
            res_it != w->sdxl_pipelines.end() && res_it->second != nullptr;
        {
            // What the incoming set will make resident. Deliberately the DECLARED
            // size, not a measured one — this runs before the load, and
            // over-estimating only costs us an extra shed.
            constexpr std::size_t kSetBytes =
                ComponentSizes::unet_bytes + ComponentSizes::clip_g_bytes
              + ComponentSizes::clip_l_bytes + ComponentSizes::vae_bytes_fp32;

            // Sheddable = every OTHER-model pipeline with nothing pinned, coldest
            // first. Unknown last-used sorts oldest so a stale entry goes first.
            std::vector<std::pair<std::chrono::steady_clock::time_point, std::string>> cold;
            for (auto& [stem, pipe] : w->sdxl_pipelines) {
                if (stem == checkpoint_label) continue;
                if (!pipe) continue;
                // Drop OUR OWN load-time holds before asking "is it pinned":
                // a dormant manager's leftover load pin otherwise reports the
                // pipeline pinned, the shed skips it, and the pin that only
                // the shed would have released lives forever (maltose: 21
                // stacked pins on the shared standalone VAE, warm components
                // no eviction could take). If a stage of this manager's model
                // is still pending on another lane, its own manager/pins and
                // the displaced-guard + pin-or-retry reload path keep it
                // correct — worst case is one warm reload, not corruption.
                pipe->release_load_pins();
                if (pipe->any_component_pinned()) continue;
                auto it = w->sdxl_pipeline_last_used.find(stem);
                cold.emplace_back(it != w->sdxl_pipeline_last_used.end()
                                      ? it->second
                                      : std::chrono::steady_clock::time_point{},
                                  stem);
            }
            std::sort(cold.begin(), cold.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });

            for (const auto& [when, stem] : cold) {
                (void)when;
                if (incoming_resident) {
                    // Deficit is ZERO — nothing to shed. The cold-scan above
                    // still ran, so release_load_pins() kept draining stale
                    // load pins (the 21-stacked-pins class) on every prepare.
                    spdlog::debug("worker[{}]: keeping {} idle SDXL pipeline(s) — "
                                  "incoming '{}' is already resident (0 MiB needed)",
                                  w->index, cold.size(), checkpoint_label);
                    break;
                }
                const std::size_t avail = w->device.is_cuda() ? card_for_device(w->device).available_bytes() : 0;
                if (w->device.is_cuda() && card_for_device(w->device).has_residency() && avail >= kSetBytes) {
                    spdlog::debug("worker[{}]: keeping idle SDXL pipeline '{}' — "
                                  "{:.0f} MiB available covers the incoming {:.0f} MiB set",
                                  w->index, stem, avail / (1024.0 * 1024.0),
                                  kSetBytes / (1024.0 * 1024.0));
                    break;   // sorted coldest-first: if this one can stay, so can the rest
                }
                spdlog::info("worker[{}]: shedding idle SDXL pipeline '{}' "
                             "(model-switch; {:.0f} MiB available < {:.0f} MiB needed)",
                             w->index, stem, avail / (1024.0 * 1024.0),
                             kSetBytes / (1024.0 * 1024.0));
                w->sdxl_pipelines.erase(stem);
                w->sdxl_pipeline_last_used.erase(stem);
            }
        }

        auto sdit = w->sdxl_pipelines.find(checkpoint_label);
        if (sdit == w->sdxl_pipelines.end()) {
            auto p = std::make_unique<SDXLPipeline>(w->device, dtype, *bpe);
            p->set_cudnn_workspace_bytes(cudnn_workspace_bytes);
            p->set_label(checkpoint_label);
            p->set_baked_evict_priority(baked_evict_priority);
            if (aux_finder) p->set_aux_finder(std::move(aux_finder));
            // Cross-GPU VAE handoff: route via Dispatcher's smart picker
            // (prefers siblings with the VAE already cached, falls back to
            // most-free-VRAM). Pipeline supplies the per-request VAE file.
            p->set_vae_aux_finder([w](std::size_t predicted_bytes,
                                     const std::string& vae_identity,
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
            case ModelFamily::Anima: {
                if (!qwen_tok) throw std::runtime_error("Anima requested but Qwen3 tokenizer not loaded");
                if (!t5_tok)   throw std::runtime_error("Anima requested but T5 tokenizer not loaded");
                // Resident-load pipeline (no DiT streaming/prefetch).
                auto ap = std::make_unique<AnimaPipeline>(w->device, c10::kBFloat16, *qwen_tok, *t5_tok);
                // Share SDXL's host-RAM checkpoint pool so a baked DiT survives VRAM eviction.
                p = std::move(ap);
                break;
            }
            // ModelFamily::Wan is REMOVED (plan section 0.7) -- no pipeline, no
            // case. A request naming a Wan model now falls through to the
            // default below and is rejected by name rather than half-served.
            case ModelFamily::MinimaxH3: {
                // Same resident-one-at-a-time story as LTX, inverted: here the
                // TEXT ENCODER streams (25B params would be ~50 GiB dequantised)
                // and the DiT stays packed and resident. Two autoencoders, and
                // the audio one is small enough to keep alongside the video one.
                p = std::make_unique<MinimaxH3Pipeline>(w->device, c10::kBFloat16);
                break;
            }
            case ModelFamily::LTX: {
                // Same resident-load-one-at-a-time story as Wan, tighter: Gemma
                // (10.9 GiB), the connector (1.9) and the DiT (13.9) do NOT
                // co-fit on 16 GiB, so the stage DAG + VRAM ledger sequence
                // them. The tokenizer is read from the encoder checkpoint
                // itself, so there is no external tokenizer to thread through.
                p = std::make_unique<LtxPipeline>(w->device, c10::kBFloat16);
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
    // weights, S3-DiT cache, …) that GpuLedger doesn't see — they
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

// Composite cache key for the SDXL baked-LoRA variant of `base_path` + this `loras` stack. The stack is
// encoded as a synthetic parent-dir component ("#bake=xxxxxxxx") so key.stem() stays the real checkpoint
// stem (on_evict mapping). SHARED by prepare_pipeline_for_generate (inline GPU bake) and bake_loras_for
// (off-GPU prep-stage bake) so the key can NEVER drift — a mismatch would make the prep bake invisible
// to text_encode and re-bake it inline.
// Clean (unbaked) SDXLCheckpoint loader for `base_path` — used directly and as the bake source. Captures
// by value (outlives the caller's scope). SHARED so the clean-load path (payload cache, embedded-VAE
// decision) can't diverge between the inline and prep-stage bake paths.
SdxlCheckpointLoader Dispatcher::make_clean_sdxl_loader(
    std::filesystem::path base_path, torch::Dtype target_dtype, bool want_embedded_vae)
{
    const auto identity = file_content_identity(base_path);
    return [this, base_path, target_dtype, want_embedded_vae, identity](
               std::function<void()> release_gate) {
        identity.require_current();
        // §7.6.2 read persisted per-component payloads from the .fpcache so a cold reload / restart skips
        // recomputation; persist on a miss.
        SDXLCheckpointPayloads cached =
            read_cached_payloads(*registry_, base_path, target_dtype, identity.sha256);
        const bool had = cached.complete();
        auto ck = std::make_shared<const SDXLCheckpoint>(
            load_sdxl_checkpoint(base_path, target_dtype, want_embedded_vae,
                                 std::move(release_gate),
                                 had ? &cached : nullptr, identity));
        // Persist on a miss OR when this load materialised an embedded VAE the cache lacked — else the VAE
        // payload would recompute on every load forever (#14/#15). persist is idempotent.
        if (!had || (ck->vae_payload.valid() && !cached.vae.valid()))
            persist_payloads(*registry_, base_path, target_dtype, *ck, identity.sha256);
        return ck;
    };
}

namespace {

// One VLM master per verified directory contents and caption backend. Source
// locations/versions can change without discarding its reusable device copies.
// The master lives in the same [cache-3] forever pool as the other auxiliaries.
class VlmModel final : public Model<VLMModel> {
public:
    VlmModel(ContentKey key, DirectoryContentIdentity source, std::string name,
             bool is_qwen)
        : Model<VLMModel>(std::move(key)),
          source_(std::make_shared<const DirectoryContentIdentity>(std::move(source))),
          name_(std::move(name)), is_qwen_(is_qwen) {}

    // A content-key hit can arrive through a new path or byte-identical file
    // replacement. Publish its verified source without invalidating residency.
    void refresh_source(DirectoryContentIdentity source, bool is_qwen) {
        auto next = std::make_shared<const DirectoryContentIdentity>(std::move(source));
        std::lock_guard lock(source_mu_);
        if (is_qwen != is_qwen_ || next->file_set != source_->file_set ||
            next->sha256 != source_->sha256)
            throw std::logic_error("vlm: source refresh changes model content");
        // Validate under the publication lock: an earlier resolver delayed by
        // another request must not overwrite its replacement with stale versions.
        next->require_current();
        source_.swap(next);
    }

    // NO HOST MASTER, and this one cannot have one even in principle -- it is
    // not a deferral.
    //
    // build_from_shards streams straight to the device and the shards close
    // behind it, so there is never a host-side module to capture. Nor is the
    // result a torch::nn::Module: VLMModel wraps a JoyCaption or a
    // Qwen25VLCaptioner, so capture_module_to_host has no named_parameters to
    // walk. The master owns identity and device copies; host bytes are genuinely
    // zero rather than unaccounted, which is the distinction that matters now
    // that the pool charges every other family for real.
    //
    // Qwen2.5-VL additionally quantises per-arch to fit, so it would need the
    // FinishFn split on top of a host phase that does not exist.
    [[nodiscard]] std::size_t host_bytes() const noexcept override { return 0; }

protected:
    DeviceCopy materialise(Gpu& g) override {
        fb::AllocOwnerScope _own(alloc_owner_ref());
        const torch::Device device = g.device();
        ComponentLoadScope load_scope(StageKind::LOAD_VLM, stage_model_or(name_));
        spdlog::info("vlm: loading {} on {}", name_, device.str());

        // Gate split, as before: the SERIAL disk read (open_shards) holds a
        // global disk-loader permit, which drops before the parallel-safe GPU
        // phase. Model::on()'s latch only serialises the SAME model on the SAME
        // card, so this gate is still what bounds cold reads across cards.
        auto gate = model_loader_gate().acquire();
        // Select after waiting for the gate so intervening refreshes are visible.
        // Retain one immutable manifest across tokenizer/shard reads and checks;
        // another card may publish a newer source while this load is in flight.
        const auto source = source_snapshot();

        std::shared_ptr<JoyCaption>        jc;
        std::shared_ptr<Qwen25VLCaptioner> qc;
        std::size_t total_bytes = 0;
        std::string subkind;
        source->require_current();
        const auto verify_shards = [&source](const auto& shards) {
            for (const auto& shard : shards)
                source->require_member(shard->path(), shard->source_version());
            source->require_current();
        };
        if (is_qwen_) {
            auto ss = Qwen25VLCaptioner::open_shards(source->root, source.get());
            verify_shards(ss.shards);
            gate.release();
            c10::cuda::CUDAGuard cg(device);
            auto uniq = Qwen25VLCaptioner::build_from_shards(std::move(ss), device);
            qc.reset(uniq.release());
            // 7B bf16 (~15.3 GiB) + vision tower (~1.3 GiB) + KV/prefill transient.
            total_bytes = std::size_t{20} << 30;
            subkind = "qwen25vl";
        } else {
            auto ss = JoyCaption::open_shards(source->root, source.get());
            verify_shards(ss.shards);
            gate.release();
            c10::cuda::CUDAGuard cg(device);
            auto uniq = JoyCaption::build_from_shards(std::move(ss), device);
            jc.reset(uniq.release());
            total_bytes = std::size_t{6} << 30;
            subkind = "joycaption";
        }

        auto vlm = std::make_shared<VLMModel>(
            VLMModel{std::move(jc), std::move(qc), name_, device, total_bytes});

        DeviceCopy copy(vlm, total_bytes);
        if (g.has_residency()) {
            ComponentTenancy re;
            re.family  = "vlm";
            re.subkind = subkind;
            re.label   = name_;
            re.bytes   = total_bytes;
            re.payload = key().hash;
            // HONEST unload, and it must actually RELEASE. The old hook erased
            // the cache entry and returned true unconditionally, so the ledger
            // booked the whole 6-20 GiB as freed while an in-flight caption
            // still held the weights -- an admission could then pass on memory
            // that was not there.
            //
            // Reporting droppability is not enough either: the registry drops
            // its Entry when the hook returns true, so a hook that does not
            // drop_copy() leaves the DeviceCopy (and the weights) resident with
            // nothing accounting for them. drop_copy() is what turns "yes, this
            // is free" into free. load_vlm_pooled() holds the master's handle
            // for the whole caption, so >1 strong ref means it is in use.
            std::weak_ptr<VLMModel> weak = vlm;
            // weak_from_this(), not `this` — the pool can now reap a master, so a
            // raw capture would leave this hook calling into freed memory.
            std::weak_ptr<ModelBase> wself = this->weak_from_this();
            re.unload = [weak, wself, idx = g.cuda_index()]() -> bool {
                if (!weak.expired() && weak.use_count() > 1) return false;
                auto self = wself.lock();
                if (!self) return true;   // master reaped; the copy went with it
                // Propagate the real outcome — see Model::drop_copy. `false`
                // means the copy is not published yet, so declining is correct.
                return self->drop_copy_idx(idx);
            };
            copy.set_token(g.register_model(std::move(re)));
        }

        spdlog::info("vlm: {} on {} resident ({} MiB)",
                     name_, device.str(), total_bytes / (1024 * 1024));
        return copy;
    }

private:
    std::shared_ptr<const DirectoryContentIdentity> source_snapshot() {
        std::lock_guard lock(source_mu_);
        return source_;
    }

    std::mutex source_mu_;
    std::shared_ptr<const DirectoryContentIdentity> source_;
    std::string           name_;
    bool                  is_qwen_ = false;
};

}  // namespace

// Resolve the VLM for `device` through the [cache-3] forever pool.
//
// The RETURN TYPE is deliberately unchanged from the get_or_load it replaces:
// callers still receive a shared_ptr<const VLMModel> and still hold it across
// caption(), which is what keeps the weights alive if an eviction lands
// mid-caption -- and what the unload hook above reads to answer honestly.
SDXLCheckpointPayloads Dispatcher::sdxl_payloads_for(std::string_view label) const {
    auto e = registry_->find_checkpoint(label);
    if (!e) return SDXLCheckpointPayloads{};
    return payloads_for_path(*registry_, e->path, config_.inference_dtype);
}

std::shared_ptr<const VLMModel> Dispatcher::load_vlm_pooled(
    torch::Device device, const std::string& model_name) {
    const std::filesystem::path root = config_.vlm_dir;
    if (root.empty()) throw std::runtime_error("vlm: vlm_dir not configured");

    const std::string mname = model_name.empty() ? std::string(kVlmModelName)
                                                 : model_name;
    // Route by name: anything containing "qwen" (case-insensitive) → Qwen2.5-VL
    // from the `vlm_dir/<model_name>` subdirectory; otherwise JoyCaption
    // (legacy) from vlm_dir directly.
    std::string lc = mname;
    for (auto& ch : lc) ch = (char)std::tolower((unsigned char)ch);
    const bool is_qwen = lc.find("qwen") != std::string::npos;
    const std::filesystem::path load_root = is_qwen ? (root / mname) : root;

    // Directory manifests cover every source file with verified full digests.
    // Device, display name and absolute location do not identify the bytes.
    const auto source = directory_content_identity(load_root, DirectoryFileSet::CaptionShards);
    ContentKey key;
    key.ref  = ModelRef{ModelFamily::Unknown, ModelSubkind::Vlm, mname};
    key.hash = payload_hash_of(source.sha256 + (is_qwen ? ":qwen25vl" : ":joycaption"));

    auto master = ModelCache::system().pool_for(key.type()).get_or_produce(
        key, [&]() -> std::shared_ptr<ModelBase> {
            return std::make_shared<VlmModel>(key, source, mname, is_qwen);
        });
    auto vlm_master = std::dynamic_pointer_cast<VlmModel>(master);
    if (!vlm_master) throw std::logic_error("vlm: content key belongs to another model type");
    vlm_master->refresh_source(source, is_qwen);
    // copy_on: on() releases the master's lock at return, so even this single
    // expression reads ptr_as through a reference an eviction may already have
    // erased. A caption runs for seconds, so the owning handle matters twice over.
    return master->copy_on(Gpus::instance().card(device.index()))
                 .ptr_as<const VLMModel>();
}

// Build or reuse the SDXL baked variant under its verified base/ordered-stack
// content key. The nested clean load has its own single-flight latch; bake_dev
// chooses where merge matmuls run.
std::shared_ptr<const SDXLCheckpoint> Dispatcher::bake_sdxl_variant(
    const std::filesystem::path& base_path,
    SdxlCheckpointLoader clean_loader,
    std::vector<std::pair<std::shared_ptr<const Weights>, float>> stack,
    const std::vector<LoraRequest>& loras,
    torch::Device bake_dev,
    std::shared_ptr<ModelBase>* master_out)
{
    const std::string sig = resolved_stack_sig(stack);
    const std::string display_sig = canonical_stack_sig(loras);
    // One (name, delta bytes) per LoRA → one short per-LoRA LOAD_LORA/BAKE_LORA row each (never the
    // joined stack), so the bot's queue_stages.model varchar(128) can't overflow at any stack size.
    // stack[i] is the resolved SafetensorsFile for loras[i] (the callers build them in lockstep).
    std::vector<std::pair<std::string, std::size_t>> lora_rows;
    lora_rows.reserve(loras.size());
    for (std::size_t i = 0; i < loras.size(); ++i)
        lora_rows.emplace_back(loras[i].name,
                               (i < stack.size() && stack[i].first) ? stack[i].first->bytes() : 0);
    // Baked variant: same base weights, own key via the canonical stack sig, so
    // clean and each stack coexist in the pool and evict independently. The
    // Bake subkind gives it the sdxl-bakes evict priority (was `ephemeral`).
    auto master = load_checkpoint_pooled_master(
        ModelFamily::SDXL, base_path, sig,
        [base_path, clean_loader, stack, display_sig, bake_dev, lora_rows](
                std::function<void()> release_gate) {
            release_gate();    // nested clean load takes its own gate
            auto clean = std::static_pointer_cast<const SDXLCheckpoint>(
                load_sdxl_checkpoint_pooled(base_path, "", clean_loader));
            // Time the host-bake: per-LoRA BAKE_LORA rows billed out of the triggering stage's
            // compute. (The read gate that would split a LOAD_LORA slice out of the bake is
            // currently unfed — the deltas are RAM-resident masters by now, and the cold file
            // read got its own LOAD_LORA row inside lora_master.) On the bake thread.
            LoraBakeScope bake_scope(lora_rows);
            return std::make_shared<const SDXLCheckpoint>(
                bake_loras_into_weights(*clean, stack, display_sig, bake_dev));
        });   // evict-before-clean now comes from the sdxl-bakes type priority
    if (!master) return nullptr;
    if (master_out) *master_out = master;
    return std::static_pointer_cast<const SDXLCheckpoint>(
        static_cast<SdxlCheckpointModel*>(master.get())->checkpoint());
}

namespace {
// Resolve once, BEFORE any disk read or bake. Stage callers must match their
// immutable execution owner. Legacy callers outside an execution context keep
// the public API's current-job semantics, but retain that exact object across
// the operation instead of looking the reusable ID up after the work finishes.
std::shared_ptr<Job> hold_owner_for(const std::string& job_id) {
    if (job_id.empty()) return nullptr;
    const auto context_job = stage_load_job_id();
    const auto attempt = stage_load_attempt_id();
    if (!context_job.empty() && (context_job != job_id || attempt == 0)) return nullptr;
    auto job = WorkQueue::instance().get_job(job_id);
    if (job && attempt != 0 && job->attempt_id() != attempt) return nullptr;
    return job;
}

// A cancelled owner rejects late holds itself. Neither operation can attach to
// or release a replacement job's working set after same-ID resubmission.
void hold_for_job(const std::shared_ptr<Job>& job, const std::shared_ptr<ModelBase>& master) {
    if (job && master) job->add_hold(master);
}
// Release one of a job's holds early (Job::drop_hold): the bag is no longer in
// the job's working set and keeping it held only pins host bytes.
void drop_hold_for_job(const std::shared_ptr<Job>& job, const std::shared_ptr<ModelBase>& master) {
    if (job && master) job->drop_hold(master);
}
}  // namespace

void Dispatcher::try_prepare_sdxl_identity(GenerateJob& job) {
    if (job.family() == ModelFamily::SDXL && job.params().prepared_sdxl)
        (void)prepare_sdxl_identity(job.params(), job, true, false);
}

std::shared_ptr<const PreparedSdxlWeights> Dispatcher::prepare_sdxl_for_execution(GenerateJob& job) {
    if (job.family() != ModelFamily::SDXL) return nullptr;
    auto prepared = prepare_sdxl_identity(job.params(), job, false, true);
    if (!prepared) throw std::runtime_error("SDXL model could not be prepared: " + job.params().model);
    return prepared;
}

std::shared_ptr<const PreparedSdxlWeights> Dispatcher::prepare_sdxl_identity(
    const GenerateParams& req, Job& owner, bool cached_only, bool require_bake) {
    if (!req.prepared_sdxl) return nullptr;
    const auto* generate = dynamic_cast<const GenerateJob*>(&owner);
    if (!generate || generate->params().prepared_sdxl != req.prepared_sdxl ||
        generate->params().model != req.model ||
        generate->params().vae_override != req.vae_override ||
        generate->params().vae_dtype != req.vae_dtype ||
        lora_request_identity(generate->params().loras) != lora_request_identity(req.loras))
        throw std::logic_error("SDXL preparation parameters differ from their owning attempt");
    auto result = req.prepared_sdxl->prepare(owner, cached_only, require_bake,
        [&](const std::shared_ptr<const PreparedSdxlWeights>& old) {
        auto next = old ? std::make_shared<PreparedSdxlWeights>(*old)
                        : std::make_shared<PreparedSdxlWeights>();
        const auto pool_key = [](const FileContentIdentity& source, const std::string& sig) {
            ContentKey key;
            key.ref = {ModelFamily::SDXL, sig.empty() ? ModelSubkind::Unknown : ModelSubkind::Bake,
                       source.path.stem().string()};
            key.hash = payload_hash_of(source.sha256 + ":ckpt:" + sig);
            return key;
        };
        if (!old) {
            std::string name = req.model;
            if (name.empty()) {
                const auto names = registry_->checkpoint_names();
                if (names.empty()) return std::shared_ptr<PreparedSdxlWeights>{};
                name = names.front();
            }
            auto entry = registry_->find_checkpoint(name);
            if (!entry) {
                if (cached_only) return std::shared_ptr<PreparedSdxlWeights>{};
                throw std::runtime_error("unknown checkpoint: " + name);
            }
            if (entry->status == HashStatus::Pending || entry->status == HashStatus::Hashing) {
                if (cached_only) return std::shared_ptr<PreparedSdxlWeights>{};
                registry_->prioritize(entry->path);
                entry = registry_->await_ready(entry->path, std::chrono::minutes(5));
            }
            if (!entry || entry->status != HashStatus::Ready || family_of(entry->kind) != ModelFamily::SDXL) {
                if (cached_only) return std::shared_ptr<PreparedSdxlWeights>{};
                throw std::runtime_error("SDXL checkpoint is not ready: " + name);
            }
            const auto source = cached_only ? known_file_content_identity(entry->path)
                : std::optional<FileContentIdentity>{file_content_identity(entry->path)};
            if (!source) return std::shared_ptr<PreparedSdxlWeights>{};
            next->base = *source;
            next->label = entry->name;
            next->gpu_bake = bake_on_gpu();
            next->request_sig = lora_request_identity(req.loras);
            const std::string chosen = req.vae_override == "embedded" ? std::string{}
                : !req.vae_override.empty() ? req.vae_override : config_.vae_sdxl_default;
            next->embedded_vae = chosen.empty();
            next->vae_commitment = "embedded";
            std::optional<c10::ScalarType> requested_vae_dtype;
            if (!req.vae_dtype.empty())
                requested_vae_dtype = compute_dtype_from_string(req.vae_dtype, c10::kFloat);
            next->vae_dtype = global_vae_cache().effective_dtype(!chosen.empty(), requested_vae_dtype);
            if (!chosen.empty()) {
                const auto path = resolve_vae_path(chosen, config_.vaes_dir);
                ModelSource vae_source(path);
                if (const auto known = vae_source.known_content_tag()) {
                    next->vae_commitment = *known;
                    next->verified_vae_source = std::move(vae_source);
                } else {
                    next->vae_commitment = "unresolved-vae:" + std::to_string(owner.attempt_id());
                }
            }
            for (const auto& request : req.loras) {
                auto lora = registry_->find_lora(request.name);
                if (!lora) {
                    if (cached_only) return std::shared_ptr<PreparedSdxlWeights>{};
                    throw std::runtime_error("unknown lora: " + request.name);
                }
                if (lora->status == HashStatus::Pending || lora->status == HashStatus::Hashing) {
                    if (cached_only) return std::shared_ptr<PreparedSdxlWeights>{};
                    registry_->prioritize(lora->path);
                    lora = registry_->await_ready(lora->path, std::chrono::minutes(2));
                }
                if (!lora || lora->status != HashStatus::Ready ||
                    (!lora->lora_arch.empty() && lora->lora_arch != "sdxl")) {
                    if (cached_only) return std::shared_ptr<PreparedSdxlWeights>{};
                    throw std::runtime_error("SDXL lora is not ready or compatible: " + request.name);
                }
                auto master = lora_master_handle(lora->path, "sdxl", request.name, cached_only);
                if (!master) return std::shared_ptr<PreparedSdxlWeights>{};
                next->stack.emplace_back(master->bag(), request.scale);
                next->lora_masters.push_back(std::move(master));
            }
            next->stack_sig = resolved_stack_sig(next->stack);
            // A warm host bake can outlive the clean checkpoint. Reuse it
            // directly instead of requiring or reloading the clean bag first.
            if (!next->gpu_bake && !next->stack.empty()) {
                const auto key = pool_key(next->base, next->stack_sig);
                next->checkpoint_master = ModelCache::system().pool_for(key.type()).get(key);
                next->baked = static_cast<bool>(next->checkpoint_master);
            }
            if (!next->checkpoint_master) {
                const auto key = pool_key(next->base, "");
                next->checkpoint_master = ModelCache::system().pool_for(key.type()).get(key);
                if (!next->checkpoint_master && !cached_only) {
                    auto loader = make_clean_sdxl_loader(next->base.path, config_.inference_dtype,
                                                        next->embedded_vae);
                    next->checkpoint_master = load_checkpoint_pooled_master(
                        ModelFamily::SDXL, next->base.path, "", loader);
                }
            }
            if (!next->checkpoint_master) return std::shared_ptr<PreparedSdxlWeights>{};
            auto master = std::dynamic_pointer_cast<SdxlCheckpointModel>(next->checkpoint_master);
            if (!master) throw std::logic_error("prepared SDXL checkpoint type mismatch");
            next->checkpoint = std::dynamic_pointer_cast<const SDXLCheckpoint>(master->checkpoint());
            if (!next->checkpoint || next->checkpoint->source_sha256 != next->base.sha256)
                throw std::runtime_error("SDXL source changed during preparation: " + next->base.path.string());
        }
        if (require_bake && !next->gpu_bake && !next->baked && !next->stack.empty()) {
            const auto key = pool_key(next->base, next->stack_sig);
            auto& pool = ModelCache::system().pool_for(key.type());
            const auto clean = next->checkpoint;
            const auto stack = next->stack;
            const auto display = canonical_stack_sig(req.loras);
            std::vector<std::pair<std::string, std::size_t>> rows;
            for (std::size_t i = 0; i < req.loras.size(); ++i)
                rows.emplace_back(req.loras[i].name, stack[i].first->bytes());
            auto master = pool.get_or_produce_gated(key,
                [key, clean, stack, display, rows](ModelPool::GateRelease release) {
                    release();
                    LoraBakeScope scope(rows);
                    auto baked = std::make_shared<const SDXLCheckpoint>(
                        bake_loras_into_weights(*clean, stack, display, torch::kCPU));
                    return std::make_shared<SdxlCheckpointModel>(key, std::move(baked));
                }, clean->bytes());
            next->checkpoint_master = master;
            auto typed = std::dynamic_pointer_cast<SdxlCheckpointModel>(master);
            if (!typed) throw std::logic_error("prepared SDXL bake type mismatch");
            next->checkpoint = std::dynamic_pointer_cast<const SDXLCheckpoint>(typed->checkpoint());
            next->baked = true;
        }
        if (next->baked) {
            next->stack.clear();
            next->lora_masters.clear();
        }
        return next;
    });
    if (!cached_only && !result)
        throw std::runtime_error("SDXL model could not be prepared: " + req.model);
    return result;
}

// CPU-only resolve + SDXL LoRA host-bake into the SDXLCheckpoint cache, run by the off-GPU bake prep
// stage AHEAD of text_encode. Mirrors prepare_pipeline_for_generate's SDXL baked path (same resolve,
// shared key + clean loader + bake helper) but bakes on the CPU and does NOT build the pipeline/bundle or
// touch any GPU — text_encode's prepare later hits the warm variant. No-op for non-SDXL / no-LoRA jobs.
void Dispatcher::bake_loras_for(GenerateParams& req, const std::string& job_id)
{
    const auto holder = hold_owner_for(job_id);
    if (req.prepared_sdxl && holder) {
        (void)prepare_sdxl_identity(req, *holder, false, true);
        return;
    }
    std::string model_name = req.model;
    if (model_name.empty()) {
        auto names = registry_->checkpoint_names();
        if (names.empty()) return;     // nothing to bake; text_encode will surface the error
        model_name = names.front();
    }
    auto entry = registry_->find_checkpoint(model_name);
    if (!entry) return;
    if (entry->status == HashStatus::Pending || entry->status == HashStatus::Hashing) {
        registry_->prioritize(entry->path);
        auto e2 = registry_->await_ready(entry->path, std::chrono::minutes(5));
        if (e2) entry = std::move(e2);
    }
    if (entry->status != HashStatus::Ready) return;
    if (family_of(entry->kind) != ModelFamily::SDXL || req.loras.empty()) return;

    // Resolve the LoRA stack (mirrors prepare's resolve loop): RAM-resident masters, read once.
    std::vector<std::pair<std::shared_ptr<const Weights>, float>> stack;
    for (const auto& lreq : req.loras) {
        auto le = registry_->find_lora(lreq.name);
        if (!le) throw std::runtime_error("unknown lora: " + lreq.name);
        if (le->status == HashStatus::Pending || le->status == HashStatus::Hashing) {
            registry_->prioritize(le->path);
            auto le2 = registry_->await_ready(le->path, std::chrono::minutes(2));
            if (le2) le = std::move(le2);
        }
        if (le->status != HashStatus::Ready)
            throw std::runtime_error("lora not ready: " + lreq.name);
        if (!le->lora_arch.empty() && le->lora_arch != "sdxl")
            throw std::runtime_error("lora '" + lreq.name + "' arch=" + le->lora_arch + " != sdxl");
        stack.emplace_back(lora_master(le->path, "sdxl", lreq.name), lreq.scale);
    }

    // want_embedded_vae mirrors prepare's decision; the clean checkpoint is cached by base_path, so the
    // first loader (this one or prepare's, whichever wins) fixes it from the same req fields.
    const std::string& req_vae = req.vae_override;
    std::string chosen = (req_vae == "embedded") ? std::string{}
                       : !req_vae.empty()         ? req_vae
                                                  : config_.vae_sdxl_default;
    const bool want_embedded_vae = chosen.empty();

    const std::filesystem::path base_path = entry->path;
    auto clean_loader = make_clean_sdxl_loader(base_path, config_.inference_dtype, want_embedded_vae);
    // Bake on the CPU (Broadwell prod fp32 is the fast path; the whole fleet emulates bf16 ~10x slower).
    // The job HOLDS the baked bag from here to terminal: the baked variant carries evict priority
    // 0.10 and was otherwise the first thing out of the pool between this prep and text_encode.
    std::shared_ptr<ModelBase> master;
    (void)bake_sdxl_variant(base_path, clean_loader, stack, req.loras, torch::kCPU, &master);
    hold_for_job(holder, master);
    // The CLEAN bag's hold (taken by the load prep / claim probe) existed to carry the bag from the
    // disk read to THIS bake. From here text_encode and denoise bind the BAKED variant only —
    // bake_loras_into_weights shares just the VAE with the clean bag, the UNet/CLIPs are fresh
    // allocations — so the clean bag is dead weight to this job. Holding it to terminal made every
    // running LoRA job pin ~6.5 GiB (clean) + ~6.2 GiB (baked) unevictable, doubling the host-pool
    // overshoot on maltose, where every job is a LoRA job across several lanes per card. Drop it
    // now; the pool's LRU (and the bot's map) decide whether it stays warm for the next job. The
    // pool handle is a hit here (the bake just read through it), and get() does not touch the LRU.
    // The GPU-bake path never runs this prep (the decomposer gates the stage on !bake_on_gpu()),
    // so a job that binds the clean bag at prepare keeps its hold untouched.
    if (master && ModelCache::initialised()) {
        const ContentKey clean_key = sdxl_checkpoint_pool_key(ModelFamily::SDXL, base_path, "");
        if (auto clean = ModelCache::system().pool_for(clean_key.type()).get(clean_key))
            drop_hold_for_job(holder, clean);
    }
}

void Dispatcher::load_checkpoint_for(GenerateParams& req, const std::string& job_id)
{
    const auto holder = hold_owner_for(job_id);
    if (req.prepared_sdxl && holder) {
        (void)prepare_sdxl_identity(req, *holder, false, false);
        return;
    }
    std::string model_name = req.model;
    if (model_name.empty()) {
        auto names = registry_->checkpoint_names();
        if (names.empty()) return;     // nothing to load; text_encode will surface the error
        model_name = names.front();
    }
    auto entry = registry_->find_checkpoint(model_name);
    if (!entry) return;
    if (entry->status == HashStatus::Pending || entry->status == HashStatus::Hashing) {
        registry_->prioritize(entry->path);
        auto e2 = registry_->await_ready(entry->path, std::chrono::minutes(5));
        if (e2) entry = std::move(e2);
    }
    if (entry->status != HashStatus::Ready) return;
    if (family_of(entry->kind) != ModelFamily::SDXL) return;   // only the SDXL clean cache is pre-warmed here

    // want_embedded_vae mirrors prepare's decision; the clean checkpoint is keyed by base_path, so the
    // first loader to win (this one or prepare's) fixes it from the same req fields — no key drift.
    const std::string& req_vae = req.vae_override;
    std::string chosen = (req_vae == "embedded") ? std::string{}
                       : !req_vae.empty()         ? req_vae
                                                  : config_.vae_sdxl_default;
    const bool want_embedded_vae = chosen.empty();

    const std::filesystem::path base_path = entry->path;
    auto clean_loader = make_clean_sdxl_loader(base_path, config_.inference_dtype, want_embedded_vae);
    // Warm the CLEAN checkpoint into the host cache — the cold disk read happens HERE, off-GPU on the
    // cpu_load lane; the bake prep's get_or_load(clean) and text_encode's prepare then hit it warm. A
    // checkpoint already resident makes this an instant cache hit. The JOB HOLDS the handle from here
    // to terminal — "the cache holds it" was the assumption that failed under thrash: with only the
    // pool's reference the bag's use_count was 1 and it was evicted between this prep and text_encode
    // (sucrose: 0.71 in-lane re-reads per job, 14.5 GPU-h/day of the 5090 on disk).
    hold_for_job(holder, load_checkpoint_pooled_master(ModelFamily::SDXL, base_path,
                                                       /*bake_sig=*/"", clean_loader));
}

std::shared_ptr<ModelBase> Dispatcher::warm_sdxl_checkpoint_host(const ModelEntry& entry) {
    // The SAME key a job with no VAE override would produce under: the clean
    // checkpoint is keyed by base path and the first loader to win fixes
    // want_embedded_vae, so the warmer must decide it the way load_checkpoint_for
    // does for an override-less request.
    const bool want_embedded_vae = config_.vae_sdxl_default.empty();
    auto clean_loader = make_clean_sdxl_loader(entry.path, config_.inference_dtype, want_embedded_vae);
    return load_checkpoint_pooled_master(ModelFamily::SDXL, entry.path, /*bake_sig=*/"", clean_loader);
}

void Dispatcher::fire_status_dirty() {
    std::function<void()> hook;
    {
        std::lock_guard lk(status_dirty_hook_mu_);
        hook = status_dirty_hook_;
    }
    if (hook) hook();   // StatusBroadcaster::notify_dirty: a flag + notify, never blocks
}

void Dispatcher::wire_pool_eviction() {
    if (!pipeline_drop_) return;
    // Both roles: a baked variant is a different ModelType from its clean base,
    // so it lives in its own pool bucket and needs its own hook.
    for (ModelRole role : {ModelRole::Checkpoint, ModelRole::Bake}) {
        auto& pool = ModelCache::system().pool_for(ModelType{ModelFamily::SDXL, role});
        pool.set_on_evict([drop = pipeline_drop_, this](const ContentKey& k,
                                                          const ContentKey* incoming) {
                drop(std::filesystem::path(k.ref.label));
                // (The derived-master sweep that used to follow is GONE. It existed because
                // UnetStore/ClipStore only ever INSERTED, so three immortal
                // masters per checkpoint kept pinning a bag the pool had already
                // debited -- RSS grew ~N x bag size while /caches showed the pool
                // inside its budget. Those masters are ordinary pool entries now,
                // with their own LRU and their own byte charge, so the condition
                // the sweep corrected for cannot arise.)
                // Advertise the drop within one frame (warm_models shrinks) and
                // let the warmer re-check a read that could not fit. This runs
                // UNDER the pool mutex: both callees are non-blocking enqueues /
                // take only their own locks (pool mu_ -> warmer mu_ is the one
                // permitted order; the warmer never calls the pool while locked).
                fire_status_dirty();
                warmer_->on_pool_evict(k, incoming);
            });
        // A landed host load flips warm_models on the very next frame instead of
        // up to 5 s late — the ETA-timed re-offer must not bounce off a stale
        // "cold" advert. Fires with NO pool lock held (after the latch publish).
        // WARMER FIRST, then the wake: on_pool_insert retires the landed read
        // from the warmer's in-flight table, so the frame the wake produces
        // cannot list the stem as both warm and still loading (the bot skips a
        // burrow that is "reading" a model whatever its warm advert says).
        pool.set_on_insert([this](const ContentKey& k) {
            warmer_->on_pool_insert(k);
            fire_status_dirty();
        });
    }
    // The bot's map orders EVERY pool's victims. Video families master in their own
    // [cache-N] pool (a type masters in exactly one pool and is never evicted by
    // another's traffic), and the owner ruling makes the bot's rank authoritative
    // there too: the DiT/TE/VAE masters carry the checkpoint stem as their label
    // (stage_decomposers LtxStageDecomposer / MinimaxH3StageDecomposer), so a
    // ranked video stem protects the durable base while a LoRA'd DiT variant
    // (label + "#lora:...") stays rank 0 and goes first. Baked variants keep their
    // own low priority (wanted_rank answers 0 for a Bake subkind). A pool the map
    // names nothing in sees rank 0 for every entry — evict_to_fit_'s pass 1 only,
    // i.e. exactly the pre-map single scan — so this is inert until the bot ranks.
    for (auto* pool : ModelCache::system().pools())
        pool->set_wanted_lookup([this](const ContentKey& k) { return warmer_->wanted_rank(k); });
}

Pipeline* Dispatcher::prepare_pipeline_for_generate(int worker_index,
                                                    GenerateParams& req)
{
    const auto holder = hold_owner_for(stage_load_job_id());
    if (worker_index < 0 || worker_index >= static_cast<int>(workers_.size())) {
        throw std::out_of_range("prepare_pipeline_for_generate: worker_index out of range");
    }
    auto* w = workers_[worker_index].get();

    auto prepared = req.prepared_sdxl ? req.prepared_sdxl->snapshot() : nullptr;
    if (req.prepared_sdxl && holder)
        prepared = prepare_sdxl_identity(req, *holder, false, true);
    if (prepared && prepared->request_sig != lora_request_identity(req.loras))
        throw std::logic_error("SDXL request changed after content preparation");

    // Prepared SDXL execution uses its frozen source and label. Other callers
    // consult the resolved-checkpoint cache before entering the registry;
    // only Ready checkpoints enter that cache.
    std::string model_name = prepared ? prepared->label : req.model;
    if (model_name.empty()) {
        auto names = registry_->checkpoint_names();
        if (names.empty()) throw std::runtime_error("no checkpoints in registry");
        model_name = names.front();
    }
    std::string lname = model_name;
    std::transform(lname.begin(), lname.end(), lname.begin(),
                   [](unsigned char c){ return std::tolower(c); });

    std::optional<ModelEntry> entry;
    if (prepared) {
        entry.emplace();
        entry->name = prepared->label;
        entry->path = prepared->base.path;
        entry->kind = ModelKind::SDXLCheckpoint;
        entry->status = HashStatus::Ready;
    }
    if (!entry) {
        std::lock_guard<std::mutex> lk(ckpt_resolve_mu_);
        auto it = ckpt_resolve_cache_.find(lname);
        if (it != ckpt_resolve_cache_.end()) {
            // audit: validate size + mtime, not just exists() — an in-place replacement with a
            // DIFFERENT architecture would otherwise serve the stale ModelEntry.kind and route to the
            // wrong pipeline family. Stat the file the same way the registry stamps it (file_clock →
            // system-epoch ns); on any stat error or mismatch, drop the entry and re-resolve below.
            const ModelEntry& cached = it->second;
            std::error_code sec, mec;
            const std::uintmax_t cur_size = std::filesystem::file_size(cached.path, sec);
            const auto ftime = std::filesystem::last_write_time(cached.path, mec);
            std::int64_t cur_mtime_ns = 0;
            if (!mec) {
                const auto sys = std::chrono::file_clock::to_sys(ftime);
                cur_mtime_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   sys.time_since_epoch()).count();
            }
            if (!sec && !mec &&
                cur_size == cached.size_bytes && cur_mtime_ns == cached.mtime_ns) {
                entry = cached;                      // hit — file unchanged
            } else {
                ckpt_resolve_cache_.erase(it);       // gone / replaced in place → re-resolve below
            }
        }
    }
    if (!entry) {
        entry = registry_->find_checkpoint(model_name);
        // A miss while the background walk is still running does NOT mean the
        // model is absent -- it means its tier has not been reached. Falling
        // through to "unknown checkpoint" would classify ModelNotFound and
        // kill a job naming a real model, permanently and indistinguishably
        // from a typo, for the whole startup window.
        //
        // BOUNCE, never wait. This runs on the lane's single serial thread:
        // blocking it would stall every job queued behind this one, including
        // jobs whose models are already discovered -- the wait that the
        // no-draining and never-wait-after-acceptance rules forbid. The
        // "accept: " prefix classifies Capacity, so the bot re-routes the job
        // whole to a warm burrow, silently and on the bounded path, and this
        // burrow picks it up again once the walk lands.
        if (!entry && !registry_->discovery_complete())
            throw std::runtime_error("accept: model scan still running, '" +
                                     model_name + "' not walked yet");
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
                                     bpe_.get(), qwen_tok_.get(), t5_tok_.get(),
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
      : (family == ModelFamily::Anima)  ? "anima"
      : (family == ModelFamily::LTX)    ? "ltx"
      : (family == ModelFamily::MinimaxH3) ? "h3"
      : "sdxl";
    if (prepared) {
        req.resolved_loras = prepared->stack;
    } else {
        std::vector<std::pair<std::shared_ptr<const Weights>, float>> loras_resolved;
        std::vector<LoraRequest> loras_kept;
        for (const auto& lreq : req.loras) {
            auto le = registry_->find_lora(lreq.name);
            // LoRAs are walked LAST and are the bulk of the tree, so this is
            // the widest version of the same window as the checkpoint lookup
            // above: minutes on a 35,640-file library. Same bounce, same
            // reason -- never block the lane thread.
            if (!le && !registry_->discovery_complete())
                throw std::runtime_error("accept: model scan still running, lora '" +
                                         lreq.name + "' not walked yet");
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
            // RAM-RESIDENT LoRA MASTER. lora_master() reads the file ONCE into
            // an owned Weights bag in the family's LoRA pool and returns the
            // shared bag; every later request for the same content is a pool
            // hit and no file is touched. prepare_pipeline runs per stage, so
            // this is called per stage -- and it is a map lookup then. A COLD
            // read logs its own [lora] line AND emits its own LOAD_LORA row
            // (lora_master's ComponentLoadScope, real duration, model = the
            // single lora name); a pool hit emits nothing. The bake still
            // emits its per-LoRA BAKE_LORA rows where the delta is consumed.
            loras_resolved.emplace_back(lora_master(le->path, want_arch, lreq.name), lreq.scale);
            loras_kept.push_back(lreq);
        }
        req.loras          = std::move(loras_kept);
        req.resolved_loras = std::move(loras_resolved);
    }

    Pipeline::Bundle bundle;
    if (family == ModelFamily::ZImage) {
        bundle.primary = ModelSource(entry->path);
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
        bundle.vae          = ModelSource(vae_e->path);
        bundle.text_encoder = ModelSource(te_e->path);
    } else if (family == ModelFamily::Flux2) {
        bundle.primary = ModelSource(entry->path);
        auto vae_e = registry_->first_flux2_vae();
        auto te_e  = registry_->first_flux2_text_encoder();
        if (!vae_e) throw std::runtime_error("Flux2: no VAE file in registry");
        if (!te_e)  throw std::runtime_error("Flux2: no text encoder in registry");
        bundle.vae          = ModelSource(vae_e->path);
        bundle.text_encoder = ModelSource(te_e->path);
    } else if (family == ModelFamily::Anima) {
        bundle.primary = ModelSource(entry->path);
        auto vae_e = registry_->first_anima_vae();
        auto te_e  = registry_->first_anima_text_encoder();
        if (!vae_e) throw std::runtime_error("Anima: no Qwen-Image VAE file in registry");
        if (!te_e)  throw std::runtime_error("Anima: no Qwen3-0.6B text encoder in registry");
        bundle.vae          = ModelSource(vae_e->path);
        bundle.text_encoder = ModelSource(te_e->path);
    } else if (family == ModelFamily::MinimaxH3) {
        // ALL FOUR H3 weight files out of the shared checkpoint cache. Opening
        // any of them per job puts a cold disk read on the critical path, and
        // the set is ~34 GiB — the video VAE alone is 5.2.
        bundle.primary      = ModelSource(entry->path);
        // Per-request text encoder (bot-selected, e.g. by video quality), else
        // the INI default. A different file is a different ModelSource, so the
        // two encoders keep separate host masters and both stay warm.
        if (!req.text_encoder_override.empty()) {
            const auto te = foxburrow::h3_text_dir() / req.text_encoder_override;
            if (!std::filesystem::exists(te))
                throw std::runtime_error("h3: requested text_encoder not found: " +
                                         req.text_encoder_override);
            bundle.text_encoder = ModelSource(te);
        } else {
            bundle.text_encoder = ModelSource(foxburrow::h3_text_path());
        }
        // Say which one, every job. "Which encoder did this clip use" was
        // unanswerable from the log (the load line prints the label, and an
        // embedding-cache hit prints nothing at all).
        spdlog::info("[h3] text encoder for this job: {} ({})",
                     bundle.text_encoder.path().filename().string(),
                     req.text_encoder_override.empty() ? "INI default" : "per-request override");
        bundle.vae          = ModelSource(foxburrow::h3_video_vae_path());
        bundle.audio_vae    = ModelSource(foxburrow::h3_audio_vae_path());
    } else if (family == ModelFamily::LTX) {
        // LoRAs are a NON-DISTILLED-only feature (owner policy): the distilled
        // checkpoint's 8-step guidance-free ladder is not what these LoRAs
        // were trained against. The bot enforces this with a friendly error
        // before submit; this is the authoritative backstop for anything that
        // reaches the daemon another way.
        if (!req.resolved_loras.empty() &&
            entry->name.find("distill") != std::string::npos) {
            throw std::runtime_error(
                "LoRAs are not supported on the distilled LTX checkpoint ('"
                + entry->name + "') — use the non-distilled (high quality) model");
        }
        // ALL FOUR LTX weight files, out of LTX's OWN pool.
        //
        // Previously only the DiT was cached; the other three were opened per job
        // straight off [dirs].ltx, putting a cold disk read on the critical path
        // every time -- the video VAE alone measured 10.8 s of a 64 s job, spent
        // entirely between "connectors evicted" and "[ltx-vae] loaded 170 tensors".
        //
        // A separate pool because the set is ~39 GiB and a video burrow wants all
        // of it hot for the life of the process. Sharing the checkpoint cache
        // would let SDXL traffic evict it by LRU and hand the cold read back.
        bundle.primary         = ModelSource(entry->path);
        bundle.text_encoder    = ModelSource(foxburrow::ltx_gemma_path());
        bundle.text_projection = ModelSource(foxburrow::ltx_proj_path());
        bundle.vae             = ModelSource(foxburrow::ltx_vae_path());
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

        if (prepared && prepared->verified_vae_source) {
            bundle.vae = prepared->verified_vae_source;
        } else if (!chosen.empty()) {
            auto path = resolve_vae_path(chosen, config_.vaes_dir);
            if (!path.empty() && std::filesystem::exists(path)) {
                bundle.vae = ModelSource(path);
            }
        }

        if (prepared) {
            bundle.sdxl_ckpt = prepared->checkpoint;
            if (prepared->gpu_bake) {
                bundle.pending_bake_stack = prepared->stack;
                bundle.pending_bake_sig = prepared->stack_sig;
            } else if (prepared->baked) {
                req.resolved_loras.clear();
            }
        } else {
        // Build (or hit cache for) the typed SDXLCheckpoint. Per user
        // directive, the cache key does NOT include `want_embedded_vae`
        // — first load fixes whether the embedded VAE is materialised;
        // a later mismatch is handled inside SDXLPipeline.
        const auto target_dtype = config_.inference_dtype;
        const std::filesystem::path base_path = entry->path;
        // Clean (unbaked) checkpoint loader — used directly and as the bake source (shared helper so the
        // inline and prep-stage bake paths can't diverge on payloads / embedded-VAE choice).
        SdxlCheckpointLoader clean_loader =
            make_clean_sdxl_loader(base_path, target_dtype, want_embedded_vae);
        // The job running this stage HOLDS whatever bag it resolves here (the
        // reactive in-lane path: a probe-time hit that was evicted before the
        // prep, an old bot's accepted-cold claim, an emergency_release). The
        // hold is idempotent with the prep's, and it is what keeps the bag from
        // being re-read between THIS stage and the next one.
        auto clean_master = [&]() -> std::shared_ptr<const SDXLCheckpoint> {
            auto m = load_checkpoint_pooled_master(ModelFamily::SDXL, base_path,
                                                   /*bake_sig=*/"", clean_loader);
            if (!m) return nullptr;
            hold_for_job(holder, m);
            return std::static_pointer_cast<const SDXLCheckpoint>(
                static_cast<SdxlCheckpointModel*>(m.get())->checkpoint());
        };
        if (!req.resolved_loras.empty() && foxburrow::bake_on_gpu()) {
            // GPU-RESIDENT bake: bind the CLEAN checkpoint and stage the stack to be merged W+=Δ straight
            // into the resident device UNet in get_unet, on the DENOISE card (get_unet is lazy — only the
            // denoise stage calls it — so bake + denoise co-locate naturally, with no host Weights bag and
            // no D2H/H2D round-trip). resolved_loras is KEPT so CLIP LoRAs still apply at-output in
            // encode_prompts_only (the content-shared text encoders are NOT baked in place); the pipeline
            // skips the at-output UNet apply via SDXLPipeline::has_pending_bake() so the merged deltas
            // are never doubled.
            bundle.sdxl_ckpt          = clean_master();
            bundle.pending_bake_stack = req.resolved_loras;
            bundle.pending_bake_sig   = resolved_stack_sig(req.resolved_loras);
        } else if (!req.resolved_loras.empty()) {
            // CPU host bake (unchanged): a whole baked SDXLCheckpoint variant, cached host-side. For an
            // inline gen the bake runs here on w->device; for a baked-LoRA job the off-GPU prep stage
            // already warmed this EXACT key on the CPU bake lane, so this is a cache hit. Deltas are
            // pre-merged into the variant → the pipeline must NOT re-apply them at-output.
            std::shared_ptr<ModelBase> baked_master;
            bundle.sdxl_ckpt = bake_sdxl_variant(
                base_path, clean_loader, req.resolved_loras, req.loras, w->device, &baked_master);
            hold_for_job(holder, baked_master);
            req.resolved_loras.clear();
        } else {
            bundle.sdxl_ckpt = clean_master();
        }
        }
    }
    pipe->set_bundle(std::move(bundle));

    // Per-card defaults.
    const int eff_tile_batch = w->gpu.vae_tile_batch.value_or(
        config_.defaults.vae_tile_batch);
    const int eff_upscale_batch = w->gpu.upscale_tile_batch.value_or(
        config_.defaults.upscale_tile_batch);
    // `<= 0`, matching upscale_tile_batch below. `<= 1` made an explicit
    // tile_batch=1 unselectable: it read as "unset" and was replaced by the
    // configured value.
    if (req.vae_tile_batch <= 0)     req.vae_tile_batch     = eff_tile_batch;
    if (req.upscale_tile_batch <= 0) req.upscale_tile_batch = eff_upscale_batch;
    // Each knob resolves from its OWN sentinel. cache_branch_id used to be
    // applied only inside this cache_interval branch, which was wrong in both
    // directions: a request that set cache_interval never picked up the
    // configured branch, and a request that set ONLY cache_branch had its
    // explicit choice overwritten by the config. They are independent settings
    // and the coupling was an accident of where the assignment sat.
    if (req.cache_interval <= 0)  req.cache_interval  = config_.defaults.cache_interval;
    if (req.cache_branch_id < 0)  req.cache_branch_id = config_.defaults.cache_branch_id;
    req.cache_branch_id = std::clamp(req.cache_branch_id, 0, 2);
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
    // "is this GPU busy" looks at Gpus::instance().lane(index).busy_status()
    // — wrap pipe->generate with set_busy/set_ready so that view is
    // accurate for this dead-code fallback path too.
    auto& g = Gpus::instance().lane(w->index);   // LOGICAL LANE (w->index); the card is g.card()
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

// §7.10.7 micro-batch: run N same-signature requests in ONE batched UNet+VAE pass
// on the chosen worker (validated by test_generate_batch). The pipeline's
// generate_batch fuses; N==1 falls back to the single path.
std::vector<GeneratedImage>
Dispatcher::generate_batch_direct(int worker_index,
                                  const std::vector<GenerateParams>& reqs)
{
    if (reqs.empty()) return {};
    throw_if_cancelled();
    if (worker_index < 0 || worker_index >= static_cast<int>(workers_.size())) {
        throw std::out_of_range("generate_batch_direct: worker_index out of range");
    }
    auto* w = workers_[worker_index].get();
    // audit (MED): enrich the ACTUAL batch head, not a throwaway copy. prepare_pipeline_for_generate
    // mutates its param in place -- applies the per-card defaults (vae_tile_batch, cache_interval,
    // hires_cache_interval) and finalizes LoRA handling (bakes into the bundle + clears resolved_loras).
    // The old code enriched a local `head` then ran generate_batch on the UN-enriched `reqs`, so
    // sdxl_generate_batch_impl (which reads reqs[0]'s vae_tile_batch/cache_interval) silently lost those
    // per-card defaults and batched gens diverged from identical single gens. Enriching r[0] in place
    // mirrors the single path exactly (resolved_loras ends up identical -> no double at-output apply).
    std::vector<GenerateParams> r = reqs;   // mutable copy: enrich the real head
    Pipeline* pipe = prepare_pipeline_for_generate(worker_index, r[0]);
    throw_if_cancelled();
    auto& g = Gpus::instance().lane(w->index);   // LOGICAL LANE (w->index); the card is g.card()
    g.set_busy();
    std::vector<GeneratedImage> imgs;
    try {
        imgs = pipe->generate_batch(r);
    } catch (...) {
        g.set_ready();
        throw;
    }
    g.set_ready();
    w->jobs_completed.fetch_add(static_cast<long>(reqs.size()));
    return imgs;
}


// The five model groups the ModelRegistry does not index. Each is discovered
// from its own cache or directory, which is why model_groups_for() cannot
// build them and why they expanded to nothing until this existed.
std::map<std::string, std::set<std::string>> Dispatcher::non_registry_model_groups() const {
    std::map<std::string, std::set<std::string>> out;
    auto fill = [&](const char* group, const std::vector<std::string>& names) {
        for (const auto& n : names) out[group].insert(n);
    };
    fill("upscalers",  global_upscaler_cache().available_names());
    fill("taggers",    global_tagger_cache().available_names());
    fill("bgremovers", global_bgremover_cache().available_names());

    // VLMs: one subdirectory per model under [dirs] vlm (the same
    // vlm_dir/<name> routing load_vlm_pooled uses).
    std::error_code ec;
    if (!config_.vlm_dir.empty()
        && std::filesystem::is_directory(config_.vlm_dir, ec)) {
        for (const auto& de : std::filesystem::directory_iterator(config_.vlm_dir, ec)) {
            if (de.is_directory(ec)) out["vlms"].insert(de.path().filename().string());
        }
    }
    // Standalone override VAEs: .safetensors stems under [dirs] vaes, which is
    // exactly the namespace `?vae=<stem>` and the [vae] family defaults resolve in.
    if (!config_.vaes_dir.empty()
        && std::filesystem::is_directory(config_.vaes_dir, ec)) {
        for (const auto& de : std::filesystem::directory_iterator(config_.vaes_dir, ec)) {
            if (!de.is_regular_file(ec) && !de.is_symlink(ec)) continue;
            if (de.path().extension() != ".safetensors") continue;
            out["standalone_vaes"].insert(de.path().stem().string());
        }
    }
    return out;
}

void Dispatcher::finalize_model_gates(bool warn) {
    if (!registry_) return;
    const auto extra = non_registry_model_groups();
    for (auto& w : workers_) {
        if (!w) continue;
        // EXCLUSIVE: this no longer runs only at startup. It is re-run whenever
        // the registry settles, which is concurrent with every reader that takes
        // gpu_mu shared (gpu_config, the capability advertisement, placement).
        std::unique_lock lk(w->gpu_mu);
        // Split lanes each hold their own GpuConfig copy, so expand per lane.
        finalize_gpu_model_gates(w->gpu, *registry_, extra, warn);
        // allow_models/deny_models filter the ADVERTISEMENT; they are not
        // consulted by placement. An operator who wrote them expecting "never
        // run this model on this card" has no such gate, so say so once — at
        // startup only (warn), not on every registry settle.
        if (warn && (!w->gpu.allow_models.empty() || !w->gpu.deny_models.empty())
                 && w->gpu.allow_ops.empty() && w->gpu.deny_ops.empty()
                 && w->gpu.deny_stages.empty() && w->gpu.deny_capabilities.empty()) {
            spdlog::warn("[{}] allow_models/deny_models are set but no op gate is: "
                         "those lists only filter what this burrow ADVERTISES, and "
                         "placement ignores them — a stage can still run here on a "
                         "denied model. Use deny_ops / deny_stages / "
                         "deny_capabilities to keep work off this card.",
                         w->gpu.name.empty() ? w->gpu.uuid : w->gpu.name);
        }
    }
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

// (audit: dead `main_lane_busyness` template removed — zero call sites, and it referenced the
// long-removed Worker::async_busy / Worker::busy fields. It compiled only because it was never
// instantiated; a latent compile landmine + misleading. Live busyness is read via
// Gpus::instance().lane(idx).busy_status()/pending_work() at the actual scoring sites.)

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
    // GpuLedger::reserve_pinned_workspace) guarantees space for the
    // forward without competing with the generate path. So tag's max is
    // just "how many workers have a tagger model loaded" — runner busy
    // state is irrelevant.
    const bool is_tag = (kind == "tag");
    std::size_t n = 0;
    for (const auto& w : workers_) {
        if (w->warming_up.load(std::memory_order_relaxed)) continue;
        if (w->health.load(std::memory_order_relaxed)
            == Worker::Health::Quarantined) continue;
        // B3: a card taken offline locally (sticky-fault exclusion: power=Offline but Ready/Healthy) is
        // already refused by placement (scheduler_driver:49), so don't count it as capacity either (else
        // the bot over-advertises a slot the daemon can't fill). Applies to ALL kinds incl tag.
        if (w->device.index() >= 0 && w->device.index() < static_cast<int>(Gpus::instance().lane_count())
            && (Gpus::instance().lane(w->index).card().power_status() != Gpu::Power::Online
                || Gpus::instance().lane(w->index).card().defragging())) continue;   // B3 + defrag: not placeable → not capacity
        std::shared_lock lk(w->gpu_mu);
        if (!is_tag && w->device.index() >= 0
            && w->device.index() < static_cast<int>(Gpus::instance().lane_count())) {
            const auto& g = Gpus::instance().lane(w->index);
            if (g.busy_status() == Gpu::Busy::Busy) continue;
            if (g.pending_work() > 0) continue;
        }
        const auto& caps = w->gpu.capabilities_derived;
        if (kind == "generate" || kind == "img2img") {
            if (has_main_lane_generate_family(caps)) ++n;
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


namespace {
// A card advertising a family capability does NOT necessarily constitute a job
// slot for that family. It may hold the capability only to run a PERIPHERAL
// stage: Silver's 4070S advertises `ltx` purely so it can take ltx_image_encode
// and ltx_vae_decode off the Blackwell card, while deny_stages keeps
// text-encode/connect/DiT off it entirely. Counting it made the burrow report
// ltx=2 with one real LTX pipeline, and the bot dispatched three video jobs at
// it -- one of which OOM'd.
//
// So a FAMILY lane counts a card only if it can run that family's DEFINING
// stage -- the one that occupies the card for the bulk of the job. Non-family
// capabilities (tag/upscale/bgremove/vlm) have no such stage; for those the
// capability itself is the honest answer and the count is unchanged.
//
// EVERY capability-counting path must apply this. There are three
// (total_for_capability, max_concurrent_for_capability, lane_overprovision_budget)
// and fixing only some of them is how /status came to advertise ltx=2 while the
// WS welcome correctly said ltx=1.
// The capability -> defining-stage map now lives in FamilyRegistry, beside the
// rest of that family's facts, so adding a family cannot silently miss it here.
const char* family_defining_stage(const std::string& cap) {
    const auto* t = FamilyRegistry::instance().find_by_capability(cap);
    return t ? t->defining_stage : nullptr;
}
}  // namespace

bool Dispatcher::capability_enabled_anywhere(const std::string& cap) const {
    if (cap.empty()) return false;
    for (const auto& w : workers_) {
        if (w->health.load(std::memory_order_relaxed) == Worker::Health::Quarantined) continue;
        std::shared_lock lk(w->gpu_mu);
        if (w->gpu.capabilities_derived.count(cap)) return true;
    }
    // A conditional capability that resolves to false is INVISIBLE downstream:
    // it is dropped from slots/max_concurrent_caps, so the bot sees no lane and
    // reports "no available worker can run <family>" with nothing in either log
    // explaining why. Say it once per cap so the next occurrence is diagnosable
    // from the daemon log instead of by inspection.
    static std::mutex mu;
    static std::set<std::string> said;
    {
        std::lock_guard<std::mutex> lk(mu);
        if (!said.insert(cap).second) return false;
    }
    std::string detail;
    for (const auto& w : workers_) {
        std::shared_lock lk(w->gpu_mu);
        detail += "\n    worker[" + std::to_string(w->index) + "] health="
                + (w->health.load(std::memory_order_relaxed) == Worker::Health::Quarantined
                     ? "QUARANTINED" : "ok")
                + " caps={";
        bool first = true;
        for (const auto& c : w->gpu.capabilities_derived) {
            if (!first) detail += ",";
            detail += c; first = false;
        }
        detail += "}";
    }
    spdlog::warn("capability '{}' is enabled on NO worker ({} worker(s)):{}",
                 cap, workers_.size(), detail);
    return false;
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
        // B3: skip a card taken offline locally (power=Offline) — placement already refuses it.
        if (w->device.index() >= 0 && w->device.index() < static_cast<int>(Gpus::instance().lane_count())
            && (Gpus::instance().lane(w->index).card().power_status() != Gpu::Power::Online
                || Gpus::instance().lane(w->index).card().defragging())) continue;   // B3 + defrag: not placeable → not capacity
        std::shared_lock lk(w->gpu_mu);
        // Honest-capacity contract: only count workers IMMEDIATELY
        // available, matching max_concurrent(kind).
        if (w->device.index() >= 0 && w->device.index() < static_cast<int>(Gpus::instance().lane_count())) {
            const auto& g = Gpus::instance().lane(w->index);
            if (g.busy_status() == Gpu::Busy::Busy) continue;
            if (g.pending_work() > 0) continue;
        }
        if (!w->gpu.capabilities_derived.count(cap)) continue;
        // Same rule as total_for_capability: holding a family capability to run
        // one PERIPHERAL stage does not make the card a concurrent slot for that
        // family. Silver's 4070S has `ltx` only for the VAE ends; counting it
        // advertised ltx=2 here (while the WS welcome correctly said 1) and the
        // bot dispatched three video jobs at a box with ONE video pipeline.
        if (const char* defining = family_defining_stage(cap))
            if (!gpu_allows_op(w->gpu, defining)) continue;
        ++n;
    }
    return n;
}

// (Dispatcher::unet_resident_anywhere was removed here: its only caller was the
// HTTP submit path's resident/cold lane gate, which the pull/claim redesign deleted.
// It walked every healthy card's GpuLedger snapshot on each submit and the result
// was discarded. lane_overprovision_budget below is unaffected — the /capacity JSON
// passes its `resident` flag as a literal to report ovp_resident/ovp_cold.)

std::size_t Dispatcher::lane_overprovision_budget(const std::string& cap,
                                                  bool resident) const {
    if (cap.empty()) return 0;
    // main_lane is the ONE honest single-GPU-pool lane the bot's dispatch ceiling gates on (every
    // (family_defining_stage is defined just above this function.)
    // per-capability lane is backed by the SAME physical cards, so summing per-card budgets across them
    // over-provisions Nx). Its overprovision is therefore a FLAT per-burrow buffer from the INI
    // ([scheduler] overprovision_slots, default 2) — NOT the per-card sum below. Resident jobs may burst
    // up to this buffer to hide the dispatch RTT; cold jobs get 0 so a cold checkpoint is never queued
    // behind a multi-second PCIe reload (the no-thrash eviction contract).
    if (cap == "main_lane") {
        if (!resident) return 0;
        const int v = config_.overprovision_slots;
        return v > 0 ? static_cast<std::size_t>(v) : std::size_t{0};
    }
    std::size_t budget = 0;
    for (const auto& w : workers_) {
        if (w->warming_up.load(std::memory_order_relaxed)) continue;
        if (w->health.load(std::memory_order_relaxed)
            == Worker::Health::Quarantined) continue;
        // B3: skip a card taken offline locally (power=Offline) — placement already refuses it.
        if (w->device.index() >= 0 && w->device.index() < static_cast<int>(Gpus::instance().lane_count())
            && (Gpus::instance().lane(w->index).card().power_status() != Gpu::Power::Online
                || Gpus::instance().lane(w->index).card().defragging())) continue;   // B3 + defrag: not placeable → not capacity
        std::shared_lock lk(w->gpu_mu);
        const auto& caps = w->gpu.capabilities_derived;
        // main_lane is synthetic (no literal "main_lane" capability) — a card
        // counts toward it iff it has ANY main-lane cap (matches total_main_lane
        // / max_concurrent_main_lane). Without this the binding main_lane budget
        // is 0 and the overprovision never applies (the gate rejects on main_lane
        // before the cap lane's budget is even consulted).
        const bool capable = (cap == "main_lane")
            ? has_main_lane_capability(caps)
            : (caps.count(cap) > 0
               && (!family_defining_stage(cap)
                   || gpu_allows_op(w->gpu, family_defining_stage(cap))));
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
    // The admitted-but-not-yet-placed backlog for this lane -- the overcommit
    // HOLDING AREA the Y gate compares against the lane's overprovision budget.
    // Over-provisioned jobs wait in the WorkQueue pre-placement, NOT in the
    // GpuRunner inbox, so pending_work would read ~0 and miss them.
    //
    // This used to be `lane_occupancy(cap) - total`, which was permanently 0:
    // lane_occupancy is fed by lane_admit(), whose bookkeeping was deleted in
    // the push -> pull move, leaving `lane_admit({"tag"})` as the only surviving
    // call site. So the backlog term the overprovision gate reads was a constant
    // zero for every family lane. Counted from the WorkQueue's live job map
    // instead, which cannot drift and needs no hook anyone can forget to call.
    if (cap.empty()) return 0;
    const auto lanes = WorkQueue::instance().live_lane_counts();
    auto it = lanes.find(cap);
    return it == lanes.end() ? 0 : it->second.queued;
}

std::size_t Dispatcher::total_main_lane() const {
    // Static-capacity counterpart to max_concurrent_main_lane: counts every
    // healthy capable worker regardless of busy/queued state. Bot uses this
    // as the dispatch ceiling; max_concurrent (idle count) is for telemetry.
    std::size_t n = 0;
    for (const auto& w : workers_) {
        if (w->warming_up.load(std::memory_order_relaxed)) continue;
        if (w->health.load(std::memory_order_relaxed) == Worker::Health::Quarantined) continue;
        // B3: skip a card taken offline locally (power=Offline) — placement already refuses it.
        if (w->device.index() >= 0 && w->device.index() < static_cast<int>(Gpus::instance().lane_count())
            && (Gpus::instance().lane(w->index).card().power_status() != Gpu::Power::Online
                || Gpus::instance().lane(w->index).card().defragging())) continue;   // B3 + defrag: not placeable → not capacity
        std::shared_lock lk(w->gpu_mu);
        const auto& caps = w->gpu.capabilities_derived;
        if (has_main_lane_capability(caps)) {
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
        // B3: skip a card taken offline locally (power=Offline) — placement already refuses it.
        if (w->device.index() >= 0 && w->device.index() < static_cast<int>(Gpus::instance().lane_count())
            && (Gpus::instance().lane(w->index).card().power_status() != Gpu::Power::Online
                || Gpus::instance().lane(w->index).card().defragging())) continue;   // B3 + defrag: not placeable → not capacity
        std::shared_lock lk(w->gpu_mu);
        const auto& caps = w->gpu.capabilities_derived;
        if (kind == "generate" || kind == "img2img") {
            if (has_main_lane_generate_family(caps)) ++n;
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

std::size_t Dispatcher::total_for_capability(const std::string& cap,
                                             bool subtract_running) const {
    if (cap.empty()) return 0;
    const char* defining = family_defining_stage(cap);
    // COUNT PER CARD, then apply that card's per-type cap.
    //
    // This counted capable LANES and returned the raw total, so a card with
    // parallel_stages=4 advertised FOUR ltx slots even under
    // `max_parallel = ltx:1`. The bot believed it and kept assigning video the
    // burrow would only refuse at accept — wasted round-trips, and jobs that
    // look stuck to the user because nothing says why they are not starting.
    //
    // The advertisement has to agree with what admission will actually do:
    // lanes per card, clamped by that card's cap for this capability's family.
    std::unordered_map<int, std::size_t> per_card;
    for (const auto& w : workers_) {
        if (w->warming_up.load(std::memory_order_relaxed)) continue;
        if (w->health.load(std::memory_order_relaxed) == Worker::Health::Quarantined) continue;
        // B3: skip a card taken offline locally (power=Offline) — placement already refuses it.
        if (w->device.index() >= 0 && w->device.index() < static_cast<int>(Gpus::instance().lane_count())
            && (Gpus::instance().lane(w->index).card().power_status() != Gpu::Power::Online
                || Gpus::instance().lane(w->index).card().defragging())) continue;   // B3 + defrag: not placeable → not capacity
        std::shared_lock lk(w->gpu_mu);
        if (!w->gpu.capabilities_derived.count(cap)) continue;
        // Capability alone is not a slot — the card must be able to run the
        // family's defining stage, or it is only an assistant to someone else's job.
        if (defining && !gpu_allows_op(w->gpu, defining)) continue;
        ++per_card[w->device.index()];
    }

    // max_parallel is keyed by FAMILY NAME, while `cap` may be a spelling of it
    // ("sdxl_hires" -> sdxl, "anima_hires" -> anima). Resolve through the family
    // registry so both spellings clamp to the same underlying limit rather than
    // one of them silently escaping the cap.
    std::string fam_key;
    if (const auto* ft = FamilyRegistry::instance().find_by_capability(cap))
        fam_key = std::string(family_to_string(ft->family));
    else
        fam_key = cap;   // standalone kinds (upscale/bgremove/vlm/tag) ARE the key

    std::size_t n = 0;
    for (const auto& [dev, lanes] : per_card) {
        std::size_t allowed = lanes;
        // dev is a CUDA ORDINAL (w->device.index()), so index the CARD table,
        // not the lane table: on a split-lane card lane(dev) is a different card.
        if (dev >= 0 && dev < static_cast<int>(Gpus::instance().card_count())) {
            auto& card = Gpus::instance().card(dev);
            const int lim = card.max_parallel_for(fam_key);
            // <0 = uncapped (no entry); 0 = disabled here. Never raise the count
            // above the lanes that actually exist.
            if (lim >= 0) allowed = std::min<std::size_t>(lanes, static_cast<std::size_t>(lim));

            // SUBTRACT WHAT IS ALREADY RUNNING. This is the difference between
            // advertising a CAP and advertising CAPACITY.
            //
            // The clamp above made the number agree with the cap, but not with
            // the card: a 5090 under `anima:2` kept advertising TWO anima slots
            // while two anima jobs were already on it. The bot believed the
            // number, dispatched a third, and co_resident_admit refused it at
            // accept -- which now hands the job BACK as a capacity failure, so
            // the bot re-queued it, sent it here again, and with every other
            // burrow down it bounced every ~11 seconds until the retry budget
            // terminalized it and the user was told their image was too large.
            //
            // Job 31124112, measured: defer -> fail -> re-admit generation 1 ->
            // defer -> fail -> re-admit generation 2, all within 37 seconds, on
            // an Anima job with nothing wrong with it.
            //
            // A slot the burrow will refuse at accept is not a free slot. Report
            // what admission will actually do, so the bot never sends the work
            // in the first place -- rejection before acceptance, which costs the
            // job nothing, instead of rejection after, which costs it a retry.
            //
            // subtract_running=false is the GROSS ceiling for the ACCEPT
            // GATE, which compares total in-flight against this number.
            // Feeding it the net-of-running figure double-counted the
            // running jobs — measured on maltose 2026-08-26: 9 cards,
            // 5 busy, net total 4, gate test "5 in flight >= cap 4" →
            // every new claim refused wont_fit; the burrow permanently
            // self-capped at ~half its cards while the fleet queue backed
            // up 47 deep.
            if (subtract_running) {
                const std::size_t running = card.family_job_count(fam_key);
                allowed = (running >= allowed) ? 0 : allowed - running;
            }

            // The GROUP cap binds too. `video:1` means one video job per card
            // whatever engine it is, so an LTX job already running must zero the
            // H3 advertisement as well -- otherwise the same bounce reappears
            // one family over.
            const auto famv = family_from_string(fam_key);
            if (allowed > 0 && family_is_video(famv)) {
                const int glim = card.max_parallel_for("video");
                if (glim >= 0) {
                    if (subtract_running) {
                        std::size_t vrunning = 0;
                        for (const ModelFamily vf : kVideoFamilies)
                            vrunning += card.family_job_count(
                                std::string(family_to_string(vf)));
                        const std::size_t vfree =
                            (vrunning >= static_cast<std::size_t>(glim))
                                ? 0 : static_cast<std::size_t>(glim) - vrunning;
                        allowed = std::min(allowed, vfree);
                    } else {
                        // Gross form: the group cap clamps, running does not
                        // subtract.
                        allowed = std::min(allowed,
                                           static_cast<std::size_t>(glim));
                    }
                }
            }
        }
        n += allowed;
    }
    return n;
}

void Dispatcher::set_demand(const std::map<std::string, int>& depths,
                            const std::vector<std::string>& models) {
    std::lock_guard<std::mutex> lk(demand_mu_);
    demand_depths_ = depths;
    demand_models_ = models;
    demand_at_ = std::chrono::steady_clock::now();
}

int Dispatcher::demand_for(const std::string& family) const {
    int depth = 0;
    {
        std::lock_guard<std::mutex> lk(demand_mu_);
        if (std::chrono::steady_clock::now() - demand_at_ <= std::chrono::seconds(5)) {
            // fresh — a disconnected bot must not pin a drain
            auto it = demand_depths_.find(family);
            if (it != demand_depths_.end()) depth = it->second;
        }
    }
    // A live readiness HINT is demand too (owner addendum: the hint is modelled
    // on the slot-drain path). A job the bot is holding until some card here is
    // ready for its model must make a card drain toward its family exactly as a
    // queued job of that family does; hints carry their own ttl, so a bot that
    // vanishes cannot pin a drain through them either.
    if (warmer_) depth = std::max(depth, warmer_->hinted_demand(family));
    return depth;
}

std::vector<std::string> Dispatcher::demand_models() const {
    std::lock_guard<std::mutex> lk(demand_mu_);
    if (std::chrono::steady_clock::now() - demand_at_ > std::chrono::seconds(5))
        return {};
    return demand_models_;
}

std::vector<Dispatcher::SlotGroup> Dispatcher::slot_groups() const {
    return aggregate_slot_groups(slot_openings());
}

std::vector<Dispatcher::SlotGroup>
Dispatcher::aggregate_slot_groups(const std::map<int, Opening>& openings) {
    // The per-card openings, aggregated by identical cap-set. Cards whose
    // opening honours nothing (full for every family, or drained) are absent
    // from the groups but present in slot_openings() for the readiness advert.
    std::map<std::vector<std::string>, std::size_t> agg;   // caps-set → count
    for (const auto& [dev, op] : openings) {
        if (op.caps.empty()) continue;
        ++agg[op.caps];
    }
    std::vector<SlotGroup> out;
    out.reserve(agg.size());
    for (auto& [caps, count] : agg)
        out.push_back(SlotGroup{count, caps});
    return out;
}

std::map<int, Dispatcher::Opening> Dispatcher::slot_openings() const {
    // ── Per device: is there an opening, and what can it honour? ────────
    // "Opening" = the accept-gated reveal: a card advertises AT MOST ONE
    // slot beyond the jobs already committed to it, so the count walks up
    // only as accepts arrive. The opening's caps are the families whose
    // measured working set still fits the card's live book headroom and are
    // not at a per-type/group cap or inside a post-bounce hold-down.
    const std::size_t lane_n = Gpus::instance().lane_count();

    // Physically-usable workers per device, and the union of capabilities
    // those workers declare (all workers on one card share a GPU, but take
    // the union to be safe against transient per-worker cap divergence).
    std::map<int, std::size_t> workers_on_dev;
    std::map<int, std::set<std::string>> dev_caps;
    for (const auto& w : workers_) {
        if (w->warming_up.load(std::memory_order_relaxed)) continue;
        if (w->health.load(std::memory_order_relaxed) == Worker::Health::Quarantined) continue;
        const int dev = w->device.index();
        if (dev < 0 || dev >= static_cast<int>(lane_n)) continue;
        auto& card = Gpus::instance().card(dev);
        if (card.power_status() != Gpu::Power::Online || card.defragging()) continue;
        ++workers_on_dev[dev];
        std::shared_lock lk(w->gpu_mu);
        for (const auto& c : w->gpu.capabilities_derived) dev_caps[dev].insert(c);
    }

    // Per-card openings (computed by the fit filter below), then the drain
    // rule adjusts them globally before aggregation.
    std::map<int, std::vector<std::string>> dev_openings;
    std::map<int, std::size_t>              dev_headroom;
    std::map<int, std::pair<std::size_t, std::size_t>> dev_lanes;   // dev -> (lanes, free lanes)

    for (const auto& [dev, wcount] : workers_on_dev) {
        auto& card = Gpus::instance().card(dev);
        // ACCEPT-GATED REVEAL: one opening iff the card has an idle worker.
        const std::size_t committed_n = card.committed_jobs().size();
        if (committed_n >= wcount) continue;
        dev_lanes[dev] = {wcount, wcount - committed_n};

        // Effective headroom = discounted ceiling less one working set per
        // DISTINCT committed model — the SAME accounting the admission gate
        // (co_resident_admit) uses, so the advertisement promises exactly what
        // admission will grant. planner_headroom (book-based) understates
        // committed pressure until each job reaches its granting stage; using
        // it here would advertise a slot the gate then rejects (the very
        // over-promise the owner's requirement 1 forbids).
        std::size_t headroom = 0;
        {
            const std::size_t ceil = foxburrow::planner_discounted_ceiling(dev);
            std::set<std::string> distinct;
            std::size_t used = 0;
            for (const auto& [f, m] : card.committed_slots()) {
                const std::string key = m.empty() ? f : m;
                if (distinct.insert(key).second) {
                    used += foxburrow::planner_family_working_set(dev, f.c_str());
                } else {
                    // Mirror of the gate's per-job workspace charge
                    // (r-pw B3): a repeat commit of one model shares
                    // weights, not workspace — advertising without this
                    // term over-promises by ws per extra same-model job.
                    const auto fm = foxburrow::planner_measured_working_set(
                        dev, f.c_str());
                    if (fm.samples >= foxburrow::kWsMinSamples)
                        used += fm.workspace_bytes;
                }
            }
            headroom = ceil > used ? ceil - used : 0;
        }

        // CARD VIDEO-STATE ADVERT (a037fc6 fence): the advert IS the state.
        // DRAINING advertises NOTHING (admission would grant nothing until the
        // card empties, so the bot must not offer); VIDEO advertises only
        // video caps; IMAGE is unchanged — image cards keep advertising video
        // caps, because accepting video and THEN draining is the design.
        const auto vstate = card.video_state();
        if (vstate == Gpu::CardVideoState::Draining) continue;   // 0 slots, instantly

        std::vector<std::string> caps;
        for (const auto& cap : foxburrow::slot_capabilities()) {
            if (foxburrow::conditional_capabilities().count(cap)
                && !const_cast<Dispatcher*>(this)->capability_enabled_anywhere(cap))
                continue;
            const auto it = dev_caps.find(dev);
            if (it == dev_caps.end() || !it->second.count(cap)) continue;
            // Card must be able to run the family's defining stage (deny gate).
            if (const char* defining = family_defining_stage(cap)) {
                bool ok = false;
                for (const auto& w : workers_) {
                    if (w->device.index() != dev) continue;
                    std::shared_lock lk(w->gpu_mu);
                    if (gpu_allows_op(w->gpu, defining)) { ok = true; break; }
                }
                if (!ok) continue;
            }
            // Family key for per-type cap + headroom (standalone kinds are
            // their own key).
            std::string fam_key;
            if (const auto* ft = FamilyRegistry::instance().find_by_capability(cap))
                fam_key = std::string(family_to_string(ft->family));
            else
                fam_key = cap;
            // Per-type cap not exhausted.
            const int lim = card.max_parallel_for(fam_key);
            if (lim == 0) continue;                                  // disabled here
            if (lim > 0 && card.family_job_count(fam_key) >= static_cast<std::size_t>(lim))
                continue;
            // Video GROUP cap: one video job per card across engines.
            const auto famv = family_from_string(fam_key);
            // VIDEO card: image caps not advertised. (IMAGE cards keep
            // advertising video caps — the enqueue is the drain trigger.)
            if (famv != ModelFamily::Unknown
                && vstate == Gpu::CardVideoState::Video && !family_is_video(famv))
                continue;
            if (family_is_video(famv)) {
                const int glim = card.max_parallel_for("video");
                if (glim >= 0) {
                    std::size_t vrunning = 0;
                    for (const ModelFamily vf : kVideoFamilies)
                        vrunning += card.family_job_count(std::string(family_to_string(vf)));
                    if (vrunning >= static_cast<std::size_t>(glim)) continue;
                }
            }
            // Post-bounce hold-down: don't re-offer a family that just
            // bounced here until the bot has seen the drop.
            if (foxburrow::gate_family_held_down(dev, fam_key.c_str())) continue;
            // BOOK HEADROOM must fit the family — this is the honest-slot
            // promise: only advertise what admission will actually grant.
            if (headroom < foxburrow::planner_family_working_set(dev, fam_key.c_str()))
                continue;
            caps.push_back(cap);
        }
        std::sort(caps.begin(), caps.end());
        dev_openings[dev]  = std::move(caps);   // may be empty (card full for all families)
        dev_headroom[dev]  = headroom;
    }

    // ── ACCEPTED-BUT-UNPLACED BACKPRESSURE ──────────────────────────────────
    // The per-card gate above counts PLACEMENT-committed jobs (commit_job runs
    // at placement), but a claim is ACCEPTED and enqueued BEFORE it is placed.
    // During that accept→place gap committed_jobs() still reads low, so the
    // cards keep advertising openings for work the daemon has ALREADY taken,
    // and the bot over-offers into the gap — measured as 400+ accept-then-
    // reject / orphan churn against a real bot with a deep queue. Those queued
    // jobs WILL consume the next placements, so they are not free slots: trim
    // one advertised opening per accepted-but-unplaced job (smallest-headroom
    // cards first — least able to fit more anyway). The advertisement re-opens
    // the instant the scheduler places them (queued→committed), giving a tight
    // offer→place→offer cadence instead of a pile-up. For a single-capable
    // video family this is what lets ONE h3/ltx job be accepted and RUN here
    // rather than the bot flooding a card that can hold only one.
    {
        std::size_t committed_total = 0;
        for (const auto& [dev, wc] : workers_on_dev) {
            (void)wc;
            committed_total += Gpus::instance().card(dev).committed_jobs().size();
        }
        const std::size_t in_flight =
            foxburrow::WorkQueue::instance().main_lane_in_flight();
        std::size_t accepted_unplaced =
            in_flight > committed_total ? in_flight - committed_total : 0;
        if (accepted_unplaced > 0) {
            std::vector<int> devs;
            for (auto& [dev, caps] : dev_openings)
                if (!caps.empty()) devs.push_back(dev);
            std::sort(devs.begin(), devs.end(),
                      [&](int a, int b){ return dev_headroom[a] < dev_headroom[b]; });
            for (int dev : devs) {
                if (accepted_unplaced == 0) break;
                dev_openings[dev].clear();
                --accepted_unplaced;
            }
        }
    }

    // ── DRAIN RULE (B4) ─────────────────────────────────────────────────
    // A family the bot is queuing (demand>0) that NO card can advertise right
    // now, but SOME card could serve when it has room, starves forever under
    // steady other-family load (the classic "sdxl floods the 5090, ltx never
    // runs"). Fix: that card stops advertising competing families so its
    // committed work drains and headroom grows to fit the starving family —
    // then its slot reappears naturally. The bot's demand feed self-limits
    // this: once the job is claimed the depth drops and the drain releases.
    {
        // What families are advertised anywhere right now?
        std::set<std::string> advertised;
        for (const auto& [dev, caps] : dev_openings)
            for (const auto& c : caps) advertised.insert(c);

        // Helper: is F's per-type/group cap available on this card (so a
        // drained slot could actually run F)?
        auto family_cap_ok = [](Gpu& card, const std::string& fam) -> bool {
            const int lim = card.max_parallel_for(fam);
            if (lim == 0) return false;
            if (lim > 0 && card.family_job_count(fam) >= static_cast<std::size_t>(lim))
                return false;
            const auto famv = family_from_string(fam);
            if (family_is_video(famv)) {
                const int glim = card.max_parallel_for("video");
                if (glim >= 0) {
                    std::size_t vr = 0;
                    for (const ModelFamily vf : kVideoFamilies)
                        vr += card.family_job_count(std::string(family_to_string(vf)));
                    if (vr >= static_cast<std::size_t>(glim)) return false;
                }
            }
            return true;
        };

        for (const auto& [fam, depth] : /* snapshot of demand */ [&]{
                 std::map<std::string, int> d;
                 for (const auto& cap : foxburrow::slot_capabilities()) {
                     std::string fk;
                     if (const auto* ft = FamilyRegistry::instance().find_by_capability(cap))
                         fk = std::string(family_to_string(ft->family));
                     else fk = cap;
                     if (d.count(fk)) continue;
                     const int q = demand_for(fk);
                     if (q > 0) d[fk] = q;
                 }
                 return d;
             }()) {
            if (depth <= 0) continue;
            if (advertised.count(fam)) continue;          // already servable — no drain
            for (auto& [dev, caps] : dev_openings) {
                auto ci = dev_caps.find(dev);
                if (ci == dev_caps.end() || !ci->second.count(fam)) continue;  // not F-capable
                auto& card = Gpus::instance().card(dev);
                if (!family_cap_ok(card, fam)) continue;   // F can't run here anyway
                // SM-6: make the commit claim TRUE by code, not by accident —
                // B4 is image-vs-image only; a non-IMAGE card is never drained
                // for anything here (its state advert already governs it).
                if (card.video_state() != Gpu::CardVideoState::Image) continue;
                // The reserve-for-video clause is GONE: a card DRAINING or
                // VIDEO for demanded video already advertises no image caps
                // at all (the state advert above), so B4 cannot drain it for
                // image. B4 remains for image-vs-image only.
                const std::size_t need =
                    foxburrow::planner_family_working_set(dev, fam.c_str());
                const std::size_t head = dev_headroom.count(dev) ? dev_headroom[dev] : 0;
                if (head >= need) continue;                // F already fits — its slot will show
                // B5 additive recovery: the base footprint fits but the
                // learner's inflation doesn't — we over-inflated from old
                // bounces; step it back so F can be advertised sooner.
                if (head >= foxburrow::planner_family_base_ws(fam.c_str()))
                    foxburrow::gate_learn_recover(dev, fam.c_str());
                // DRAIN: suppress this card's other openings so it empties
                // toward F.
                if (!caps.empty()) {
                    spdlog::info("[slot-drain] dev={} draining for '{}' "
                                 "(demand={}, headroom={} MiB < need {} MiB)",
                                 dev, fam, depth, head >> 20, need >> 20);
                    caps.clear();
                }
            }
        }
    }

    std::map<int, Opening> out;
    for (auto& [dev, caps] : dev_openings) {
        Opening op;
        op.caps           = std::move(caps);
        op.headroom_bytes = dev_headroom.count(dev) ? dev_headroom[dev] : 0;
        if (auto it = dev_lanes.find(dev); it != dev_lanes.end()) {
            op.lanes      = it->second.first;
            op.lanes_free = it->second.second;
        }
        out.emplace(dev, std::move(op));
    }
    return out;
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
    //
    // VIDEO PREEMPTION, step 1: a video stage is clearing a card. Advertise
    // NOTHING until it is done.
    //
    // Only one card in the fleet runs H3 and only two run LTX, so a video job
    // that dies here is not re-routed, it is lost. While we are tearing peers
    // off a card to let one finish, accepting new work would refill the card we
    // are emptying -- the honest free-slot count during that window is zero.
    //
    // Burrow-wide rather than per-device because BurrowFreeSlots is one scalar
    // and the bot cannot aim a dispatch at a particular card. Bounded by the
    // preemption's own grace deadline, never open-ended.
    if (VideoPreemption::instance().any_armed()) return 0;

    std::size_t n = 0;
    for (const auto& w : workers_) {
        if (w->warming_up.load(std::memory_order_relaxed)) continue;
        if (w->health.load(std::memory_order_relaxed) == Worker::Health::Quarantined) continue;
        // B3: skip a card taken offline locally (power=Offline) — placement already refuses it.
        if (w->device.index() >= 0 && w->device.index() < static_cast<int>(Gpus::instance().lane_count())
            && (Gpus::instance().lane(w->index).card().power_status() != Gpu::Power::Online
                || Gpus::instance().lane(w->index).card().defragging())) continue;   // B3 + defrag: not placeable → not capacity
        std::shared_lock lk(w->gpu_mu);
        if (w->device.index() >= 0 && w->device.index() < static_cast<int>(Gpus::instance().lane_count())) {
            const auto& g = Gpus::instance().lane(w->index);
            if (g.busy_status() == Gpu::Busy::Busy) continue;
            if (g.pending_work() > 0) continue;
            // A non-IMAGE card's idle worker is not main-lane capacity (SM-5):
            // DRAINING advertises nothing, and an idle VIDEO card between two
            // video jobs advertises only video caps — counting either made
            // BurrowFreeSlots overstate for the (mostly image) main lane.
            if (g.card().video_state() != Gpu::CardVideoState::Image) continue;
        }
        const auto& caps = w->gpu.capabilities_derived;
        if (has_main_lane_capability(caps)) {
            ++n;
        }
    }
    // DRAIN-BEFORE-PULL backpressure: an idle GPU is not actually free for NEW bot work if the burrow
    // already has post-prep stages waiting to run on a GPU RIGHT NOW. A stage enters the ReadyPool ONLY
    // after its CPU prep (sdxl_load / sdxl_bake) has COMPLETED — preps still in flight live in the prep
    // lane, never the pool — so ready_pool().size() is exactly the "I need a GPU now" set (prep done,
    // head/denoise waiting for a card). It deliberately does NOT reserve a slot for a job that merely
    // started a multi-second checkpoint load. Subtract that imminent demand so we don't advertise an idle
    // card the bot would fill with a fresh job, racing ahead of a stage about to be shoved onto it. Soft +
    // self-draining: holds NO resource (no pin, no VRAM — the opposite of the pinned-models trap),
    // recomputed every status tick; as cards free, the pooled stages claim them (claim-drain), the count
    // falls, slots re-open. Under light load (waiting < idle) it is a no-op; it only bites under
    // saturation — exactly when the fleet must finish what it has before taking on more.
    if (auto* drv = foxburrow::scheduler_driver_instance()) {
        // Imminent demand: stages with prep done, waiting for a card.
        const std::size_t waiting = drv->ready_pool().size();
        // PLUS jobs parked in host limbo. Their card was deliberately released
        // and now reads IDLE, so it is counted in `n` above — but it is NOT
        // capacity for new work, it is a job mid-pipeline that happens to hold
        // no card this instant. Without this a parked job NET-ADDED a slot
        // (idle card +1, its pooled stage -1) and the bot filled it: three video
        // jobs landed on a burrow with one video pipeline, and one OOM'd.
        const std::size_t limbo = drv->limbo_count();
        const std::size_t demand = waiting + limbo;
        n = (demand >= n) ? 0 : (n - demand);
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
    std::set<std::string> all;
    for (const auto& w : workers_) {
        for (const auto& m : w->tagger_models_loaded) all.insert(m);
    }
    if (all.empty()) return "";
    // The unnamed default is the FLEET-CONTRACT tagger, not alphabetical
    // luck: the bot's moderation vocabulary, thresholds and tags_tagger
    // stamp all assume JTP-3, and pinning a second tagger for evaluation
    // (Hydra-3.5 sorts BEFORE JTP-3) must not silently switch what every
    // unnamed request gets. Evaluation traffic names its model explicitly.
    if (all.count("JTP-3")) return "JTP-3";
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
        if (!w->device.is_cuda() || !card_for_device(w->device).has_residency()) continue;
        std::size_t total_bytes = 0;
        double      best_idle   = std::numeric_limits<double>::infinity();
        bool        any_pinned  = false;
        bool        any_match   = false;
        for (const auto& e : card_for_device(w->device).residency_snapshot()) {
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

    if (!w.device.is_cuda() || !card_for_device(w.device).has_residency()) return 0;
    if (!gpu_allows_op(w.gpu, op_tag)) return 0;

    // STATIC capability ceiling derived from TOTAL VRAM (not live free VRAM):
    // a generate is allowed to CAUSE eviction, so the budget assumes maximal
    // eviction — everything gone except the FIXED reserved overhead (cuDNN ws
    // + CUDA ctx) and ONE resident SDXL UNet (kept during denoise).
    // ONE implementation, on the card — Gpu::host_pixels. This function used to
    // carry its own copy of the arithmetic the scheduler's gpu_pixel_capacity
    // also carried: same inputs, same formula, two places to change. They
    // drifted, and the drift was not cosmetic — this one counted stage pins in
    // a ceiling it calls STATIC, so the advertised maximum resolution fell while
    // a card was busy and rose when it went idle, and the bot routed against a
    // figure that was only ever true between two jobs.
    //
    // The keep-reserve is the one input that is about the MODEL rather than the
    // card, so it is still resolved here: the largest resident SDXL UNet when
    // there is one, else the header constant.
    auto& card = card_for_device(w.device);
    // host_pixels does not subtract a keep-reserve (see gpu.cpp); the UNet
    // snapshot scan that fed one here was dead work.
    const std::size_t px = card.host_pixels(bytes_per_pixel, /*keep_reserve=*/0,
                                            ComponentSizes::unet_bytes);
    if (px == SIZE_MAX) return 0;   // no arena → advertise nothing rather than everything
    return std::min<std::size_t>(px, kSdxlPixelCeiling);
}

// D14's replacement: the SAME budget formula, fed by the family's OWN
// registered coefficient and reserve — no family inherits SDXL's arithmetic —
// then raised to what the fleet's profiles have MEASURED as completable
// inside that same budget. The formula is the conservative floor for
// geometries reality hasn't visited; the measured term never lowers it, only
// lifts it where completed runs prove the coefficient shy.
std::size_t Dispatcher::worker_family_pixel_ceiling_locked(
    const Worker& w, const FamilyTraits& t, const char* op_tag) {
    if (t.gate_bpp <= 0.0) return 0;   // family advertises no pixel ceiling
    if (!w.device.is_cuda()) return 0;   // card_for_device throws on a non-CUDA worker
    auto& card = card_for_device(w.device);
    if (!card.has_residency()) return 0;
    if (!gpu_allows_op(w.gpu, op_tag)) return 0;

    // Same sanity ceiling as SDXL's: past ~8 MP the binding constraint is
    // decode tiling, not the defining stage's activations.
    constexpr std::size_t kPixelCeiling = 8ULL * 1024 * 1024;
    const std::string fam(family_to_string(t.family));
    std::size_t reserve = 0;
    if (t.reserve_subkind != nullptr)
        for (const auto& e : card.residency_snapshot())
            if (e.family == fam && e.subkind == t.reserve_subkind)
                reserve = std::max(reserve, e.bytes);

    const std::size_t formula_px =
        card.host_pixels(t.gate_bpp, reserve, t.reserve_fallback);
    if (formula_px == SIZE_MAX) return 0;   // no arena → advertise nothing
    // host_pixels answered budget/bpp, so the budget it used is recoverable
    // without a second accounting: the measured term must fit the SAME bytes.
    const auto budget = static_cast<std::size_t>(
        static_cast<double>(formula_px) * t.gate_bpp);
    const std::size_t measured_px =
        planner_measured_feasible_pixels(fam.c_str(), budget);
    return std::min<std::size_t>(std::max(formula_px, measured_px),
                                 kPixelCeiling);
}

std::vector<std::pair<std::string, std::size_t>>
Dispatcher::worker_family_pixels(int worker_index) const {
    std::vector<std::pair<std::string, std::size_t>> out;
    if (worker_index < 0 || worker_index >= static_cast<int>(workers_.size()))
        return out;
    const auto& w = workers_[worker_index];
    if (w->warming_up.load()) return out;
    std::shared_lock lk(w->gpu_mu);
    for (const ModelFamily f : FamilyRegistry::instance().families()) {
        const FamilyTraits& t = FamilyRegistry::instance().get(f);
        if (t.gate_bpp <= 0.0) continue;
        // One row per capability the worker actually derives — the bot routes
        // by capability strings, and the plain/_hires pair share a ceiling.
        for (const auto& cap : t.capabilities) {
            if (w->gpu.capabilities_derived.count(cap) == 0) continue;
            const std::size_t px =
                worker_family_pixel_ceiling_locked(*w, t, t.defining_stage);
            if (px > 0) out.emplace_back(cap, px);
        }
    }
    return out;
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
            // gpu_mu: the registry-settle writer rewrites w->gpu's derived
            // capability lists; reading them unlocked here was a data race.
            std::shared_lock<std::shared_mutex> glk(w->gpu_mu);
            if (gpu_allows_op(w->gpu, op)) {
                ad.ops_available.insert(op);
                break;
            }
        }
    }

    // SNAPSHOT the model gates under gpu_mu, once per worker, before the scan.
    //
    // add_if_allowed used to read w->gpu with NO lock, once per catalog entry
    // across every registry kind. finalize_model_gates move-assigns
    // allow_models/deny_models under unique_lock(gpu_mu) — and since the gates
    // are now re-expanded on every registry settle, that writer runs on a hasher
    // or the inotify watcher thread, concurrently with this reader on the
    // StatusBroadcaster (every 5 s) and on HTTP handler threads. A std::set
    // move-assign destroys the existing tree even when the expansion is
    // identical, so the reader was walking a red-black tree being torn down.
    // Every other w->gpu reader in this file takes the shared lock; this one was
    // simply missed.
    //
    // Snapshotted rather than locked per call: the alternative is taking the
    // lock hundreds of times per advertisement (once per LoRA, per checkpoint,
    // per component) for state that cannot change usefully mid-scan anyway.
    // gpu_allows_model consults only allow_models/deny_models, so each probe
    // carries just those — built ONCE per worker, not once per model.
    std::vector<GpuConfig> gate_probes(workers_.size());
    for (std::size_t i = 0; i < workers_.size(); ++i) {
        const auto& w = workers_[i];
        if (!w) continue;
        std::shared_lock lk(w->gpu_mu);
        gate_probes[i].allow_models = w->gpu.allow_models;
        gate_probes[i].deny_models  = w->gpu.deny_models;
    }
    auto add_if_allowed = [&](const std::string& group_name,
                               const std::string& model_id) {
        for (std::size_t i = 0; i < workers_.size(); ++i) {
            if (!is_alive(workers_[i])) continue;
            if (gpu_allows_model(gate_probes[i], model_id)) {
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
                ModelKind::AnimaDiT)) {
            add_if_allowed("anima_components", e.name);
        }
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::AnimaVAE)) {
            add_if_allowed("anima_components", e.name);
        }
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::AnimaTextEncoder)) {
            add_if_allowed("anima_components", e.name);
        }
        // LTX-2.3. ltx_checkpoints holds ONLY the DiTs, because the bot names
        // its video model with FirstOrDefault() over a sorted set: a mixed bag
        // would hand it the Gemma text encoder as the thing to generate with.
        // This key existing at all is load-bearing -- when it was missing, the
        // bot's video-model pick fell through to the wan_components group and
        // every /video job ran Wan, leaving the LTX pipeline unreachable no
        // matter what it contained. That group is gone now, so the same failure
        // would present as "no video model" rather than as the wrong engine.
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::LtxDiT)) {
            add_if_allowed("ltx_checkpoints", e.name);
            add_if_allowed("ltx_components",  e.name);
        }
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::LtxTextEncoder)) {
            add_if_allowed("ltx_components", e.name);
        }
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::LtxTextProjection)) {
            add_if_allowed("ltx_components", e.name);
        }
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::LtxTAE)) {
            add_if_allowed("ltx_components", e.name);
        }
        // MiniMax-H3. Same DiT-only rule as LTX: the bot names ONE video model
        // per job with FirstOrDefault() over a SORTED set, so a mixed bag would
        // hand it the audio VAE.
        for (const auto& e : registry_->list_checkpoints_of_kind(ModelKind::H3DiT)) {
            add_if_allowed("h3_checkpoints", e.name);
            add_if_allowed("h3_components",  e.name);
        }
        for (auto k : {ModelKind::H3TextEncoder, ModelKind::H3VideoVAE,
                       ModelKind::H3AudioVAE}) {
            for (const auto& e : registry_->list_checkpoints_of_kind(k))
                add_if_allowed("h3_components", e.name);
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
    // EVERY still-image generate family must appear here. A family missing from
    // this union contributes nothing to job_kinds.generate, so the bot never
    // routes a job of that family to this burrow and it sits in `queued` with no
    // error — which is exactly how `anima` (absent until now) wedged.
    const bool sdxl_or_sd15 =
        !ad.models_available["sdxl_checkpoints"].empty()
        || !ad.models_available["sd15_checkpoints"].empty()
        || !ad.models_available["zimage_components"].empty()
        || !ad.models_available["flux2_components"].empty()
        || !ad.models_available["anima_components"].empty();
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
    // Video (Wan) is its OWN job kind, not a flavour of generate: it needs the
    // NVENC leaf on top of the diffusion ops, and it produces an MP4. Deriving it
    // from job_kinds.generate would advertise video on cards that can denoise but
    // cannot encode, and every such job would wedge at the last stage.
    ad.job_kinds.video =
        have_op("clip_l_encode")
        && have_op("unet_sample")
        && have_op("vae_encode")
        && have_op("vae_decode")
        && have_op("video_encode")
        // Either video family satisfies this: a burrow with LTX but no Wan must
        // still advertise job_kind=video, or the bot will not dispatch to it.
        // ANY video family satisfies this: a burrow with only one of them must
        // still advertise job_kind=video, or the bot will not dispatch to it.
        && (!ad.models_available["ltx_checkpoints"].empty()
            || !ad.models_available["wan_components"].empty()
            || !ad.models_available["h3_checkpoints"].empty());
    return ad;
}


}  // namespace foxburrow
