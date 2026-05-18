#include "foxburrow/dispatcher.hpp"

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

    ModelRegistry::Config rcfg;
    rcfg.checkpoint_dirs = config_.checkpoint_dirs;
    rcfg.lora_dirs       = config_.lora_dirs;
    rcfg.zimage_dirs     = config_.zimage_dirs;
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
            // No config = grant all implemented capabilities (back-compat for
            // CLI-only invocation without foxburrow.ini).
            for (const auto& c : known_capabilities()) gcfg.capabilities.insert(c);
        }
        spdlog::info("dispatcher: registering worker[{}] on {} ({}); capabilities={{{}}}",
                     idx, dev.str(),
                     gcfg.name.empty() ? "<unnamed>" : gcfg.name,
                     [&]{ std::string s; for (auto& c : gcfg.capabilities)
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

    for (auto& w : workers_) {
        w->thread = std::thread(&Dispatcher::worker_loop, this, w.get());
        w->async_thread = std::thread([this, p = w.get()]{ this->async_loop(p); });
        w->tagger_thread = std::thread([this, p = w.get()]{ this->tagger_worker_loop(p); });
    }

    // Eager-load pinned taggers on each worker. A tagger model is treated
    // as enabled on a worker iff it appears in that worker's pinned_models
    // AND it's discovered in the global tagger cache. We load it now
    // (rather than on first /jobs/tag) and run a single warm-up forward
    // so the cuDNN/SDPA workspace is allocated up-front — this prevents a
    // workspace allocation from racing with an in-flight SDXL UNet step
    // and OOM-ing the card.
    for (auto& w : workers_) {
        std::set<std::string> avail;
        try {
            auto names = global_tagger_cache().available_names();
            for (auto& n : names) avail.insert(n);
        } catch (...) {}

        for (const auto& m : w->gpu.pinned_models) {
            if (!avail.count(m)) continue;   // not a tagger, or not discovered
            spdlog::info("dispatcher: eager-loading tagger '{}' on {}",
                         m, w->device.str());
            try {
                {
                    c10::cuda::CUDAGuard g(w->device);
                    auto tagger = global_tagger_cache().get(m, w->device);
                    // The weight-load path issues many async H2D copies. We
                    // MUST sync before the warmup forward, otherwise a
                    // still-in-flight copy can surface as a misleading
                    // "unspecified launch failure" inside the forward —
                    // hides the real issue (memory pressure / driver
                    // hiccup during load) and corrupts our error reporting.
                    torch::cuda::synchronize(w->device.index());
                    // Warm-up forward: tiny dummy image so cuDNN / SDPA
                    // workspaces are allocated now, before any real
                    // request lands.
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
                // Reset the device's last error so subsequent ops on this
                // GPU don't surface as the same "previous-launch-failure".
                if (w->device.is_cuda()) {
                    (void)cudaGetLastError();
                }
            }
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
    }
    // Wake the tagger dispatch thread too.
    {
        std::lock_guard lock(tagger_q_mu_);
        tagger_q_cv_.notify_all();
    }
    for (auto& w : workers_) {
        if (w->thread.joinable())        w->thread.join();
        if (w->async_thread.joinable())  w->async_thread.join();
        if (w->tagger_thread.joinable()) w->tagger_thread.join();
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
    // For each unique GPU architecture (sm_arch × sm_count), pick exactly
    // one worker to act as the TRT engine builder for that arch. The plan
    // files this worker produces are arch-keyed, so any other GPU of the
    // same arch can deserialize them later for ~30 ms — no rebuild needed.
    //
    // The builder is marked `warming_up=true` for the duration so the
    // request router skips it. Other GPUs of the same arch keep serving
    // requests with whatever plans already exist on disk (or fall back to
    // the libtorch RRDBNet).
    std::unordered_set<std::string> seen_arches;
    for (auto& w : workers_) {
        if (!w->device.is_cuda()) continue;
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, w->device.index()) != cudaSuccess) continue;
        const std::string arch = std::to_string(prop.major * 10 + prop.minor)
                              + "x" + std::to_string(prop.multiProcessorCount);
        if (!seen_arches.insert(arch).second) continue;  // already have a builder for this arch

        auto names = global_upscaler_cache().available_names();
        if (names.empty()) continue;

        w->warming_up = true;
        spdlog::info("worker[{}] ({}, arch={}): TRT warmup armed — compiling missing "
                     "engines for {} model(s) in background",
                     w->index, w->device.str(), arch, names.size());
        warmup_threads_.emplace_back([this, w_raw = w.get(), arch, names] {
            auto t0 = std::chrono::steady_clock::now();
            for (const auto& mname : names) {
                if (stopping_.load()) break;
                try {
                    spdlog::info("worker[{}] TRT warmup: building '{}'", w_raw->index, mname);
                    // build-only — plans land on disk, no engines loaded.
                    // This avoids the per-engine scratch (~0.5–6.4 GiB)
                    // staying resident and starving subsequent builds.
                    (void)global_upscaler_cache().warmup_to_disk(mname, w_raw->device);
                } catch (const std::exception& e) {
                    spdlog::warn("worker[{}] TRT warmup '{}' failed: {}",
                                 w_raw->index, mname, e.what());
                }
            }
            auto secs = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::steady_clock::now() - t0).count();
            spdlog::info("worker[{}] (arch={}): TRT warmup complete in {} s — online",
                         w_raw->index, arch, secs);
            w_raw->warming_up = false;
            // Wake any jobs that were queued during warmup.
            std::lock_guard lock(w_raw->q_mu);
            w_raw->q_cv.notify_all();
        });
    }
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
        const std::size_t evictable =
            w->vram ? evictable_bytes_on(w->vram.get(), is_resident, w->device) : 0;
        const std::size_t queue = async_queue_depth(static_cast<int>(i));
        const bool resident = is_resident && is_resident(w->device);
        const bool is_local = preferred_local && *preferred_local == w->device;

        int tier;
        std::size_t eviction_needed = 0;
        if (resident && queue == 0)              tier = 1;
        else if (resident)                       tier = 2;
        else if (free_now >= predicted_bytes)    tier = 3;
        else if (free_now + evictable >= predicted_bytes) {
            tier = 4;
            eviction_needed = predicted_bytes - free_now;
        } else {
            continue;  // can't possibly fit
        }
        cands.push_back({tier, w->device, queue, free_now, evictable,
                         eviction_needed, is_local});
    }

    if (cands.empty()) return std::nullopt;

    // Sort: tier ASC, then within tier:
    //   T1/T2 (resident): is_local first (skip transfer), then queue ASC, then more free first
    //   T3 (fits, no evict): more free first (safety margin), then is_local
    //   T4 (needs evict): LEAST eviction first (minimum damage), then more free, then is_local
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.tier != b.tier) return a.tier < b.tier;
        if (a.tier <= 2) {
            if (a.is_local != b.is_local) return a.is_local;
            if (a.queue   != b.queue)     return a.queue < b.queue;
            return a.free_now > b.free_now;
        }
        if (a.tier == 3) {
            if (a.free_now != b.free_now) return a.free_now > b.free_now;
            if (a.is_local != b.is_local) return a.is_local;
            return a.queue < b.queue;
        }
        // tier 4
        if (a.eviction_needed != b.eviction_needed)
            return a.eviction_needed < b.eviction_needed;
        if (a.free_now != b.free_now) return a.free_now > b.free_now;
        return a.is_local;
    });

    const auto& winner = cands.front();
    spdlog::info("placement: pick {} (tier {}, queue {}, free {:.0f} MiB, "
                 "evictable {:.0f} MiB, need-evict {:.0f} MiB) for {:.0f} MiB load",
                 winner.device.str(), winner.tier, winner.queue,
                 winner.free_now / (1024.0 * 1024.0),
                 winner.evictable / (1024.0 * 1024.0),
                 winner.eviction_needed / (1024.0 * 1024.0),
                 predicted_bytes / (1024.0 * 1024.0));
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

        if (w->device.is_cuda()) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, w->device.index()) == cudaSuccess) {
                s.device_name = prop.name;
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
            case ModelFamily::ZImage:
                if (!qwen_tok) throw std::runtime_error("Z-Image requested but Qwen3 tokenizer not loaded");
                p = std::make_unique<ZImagePipeline>(w->device, c10::kBFloat16, *qwen_tok);
                break;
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

            // Capability gate. Reject early if this card doesn't declare the
            // needed cap. Hires-fix uses a separate cap because it asks for
            // way more VRAM (ESRGAN + VAE encoder).
            const bool wants_hires = batch[0].req.hires_upscale > 1.001f;
            std::string need_cap;
            switch (family) {
                case ModelFamily::SDXL:
                    need_cap = wants_hires ? "sdxl_hires" : "sdxl"; break;
                case ModelFamily::ZImage:
                    need_cap = wants_hires ? "zimage_hires" : "zimage"; break;
                default:
                    need_cap = "sdxl";  // unknown families default to sdxl gate
            }
            if (!gpu_has_capability(w->gpu, need_cap)) {
                throw std::runtime_error("worker " + std::to_string(w->index) +
                    " (" + (w->gpu.name.empty() ? w->device.str() : w->gpu.name) +
                    ") doesn't declare capability '" + need_cap +
                    "' for this request — check foxburrow.ini");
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
                (family == ModelFamily::ZImage) ? "zimage" : "sdxl";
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
        if (setup_ok && pipe && eff_max > 1 && eff_window_ms > 0) {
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
            }
            if (reqs.size() == 1) {
                auto img = pipe->generate(reqs[0]);
                set_thread_progress_hook(nullptr);
                batch[0].result.set_value(std::move(img));
            } else {
                // Batched gen: peers share one sampling loop, so
                // progress reports go against the head job's id only.
                // The bot tracks them as parallel jobs that step in
                // lockstep — fine for ETA, and a single hook fan-out
                // keeps event volume manageable on big batches.
                auto imgs = pipe->generate_batch(reqs);
                set_thread_progress_hook(nullptr);
                if (imgs.size() != batch.size()) {
                    throw std::runtime_error("generate_batch returned wrong count");
                }
                for (size_t i = 0; i < batch.size(); ++i) {
                    batch[i].result.set_value(std::move(imgs[i]));
                }
            }
        } catch (...) {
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
            // Record failure latency too — useful for capacity p95.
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
        }

        w->async_busy = false;
        w->jobs_completed.fetch_add(1);
    }
    spdlog::info("worker[{}] async-loop exiting", w->index);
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
        std::shared_lock lk(w->gpu_mu);
        const auto& caps = w->gpu.capabilities;
        switch (k) {
            case JobKind::Generate:
                // SDXL and Z-Image generate paths share the same family
                // discriminator — we don't subdivide further here; the
                // bot's model-arch check on the resident set already
                // routes that decision. img2img reuses this lane.
                if (caps.count("sdxl") || caps.count("zimage")) ++n;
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

std::set<std::string> Dispatcher::capabilities_union() const {
    std::set<std::string> out;
    for (const auto& w : workers_) {
        std::shared_lock lk(w->gpu_mu);
        for (const auto& c : w->gpu.capabilities) out.insert(c);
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

}  // namespace foxburrow
