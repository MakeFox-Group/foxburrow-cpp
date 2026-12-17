#include "foxburrow/lora.hpp"
#include <ATen/cuda/CUDAContext.h>   // getCurrentCUDAStream — lane sync, not device sync
#include "foxburrow/cuda_allocator.hpp"   // emptyStockCache on family switch
#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/residency.hpp"
#include "foxburrow/dispatcher.hpp"
#include "foxburrow/lora_master.hpp"
#include "foxburrow/prepared_sdxl_model.hpp"
#include "foxburrow/dtype.hpp"
#include "foxburrow/sdxl_host_blocks.hpp"
#include "foxburrow/sdxl_host_recipe.hpp"
#include "foxburrow/progress.hpp"
#include "foxburrow/video_encoder.hpp"
#include "foxburrow/scheduler_driver.hpp"   // §S.6 ReadyPool size -> drain-before-pull backpressure

#include "foxburrow/clip_g.hpp"
#include "foxburrow/component_id.hpp"   // content_tag / payload_hash_of (shared payload-key helpers)
#include "foxburrow/cost_model.hpp"
#include "foxburrow/model_cache.hpp"       // ModelPool: SDXL checkpoints live here now
#include "foxburrow/host_warmer.hpp"       // the bot's cache map + readiness hints
#include "foxburrow/sdxl_components.hpp"
#include "foxburrow/cpu_meter.hpp"
#include "foxburrow/stage_bus.hpp"   // ComponentLoadScope (LOAD_LORA / BAKE_LORA timing)
#include "foxburrow/lora_bake.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/gpu_class.hpp"
#include "foxburrow/pixel_ceiling.hpp"   // the cards' exact picture ceilings
#include "foxburrow/family_traits.hpp"
#include "foxburrow/pixel_profiles.hpp"   // measured term of the pixel advertisement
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
#include "foxburrow/embedder_cache.hpp"
#include "foxburrow/text_embedder.hpp"
#include "foxburrow/cuda_arena.hpp"   // LifetimeScope/WeightTenantScope for warm_pinned_models
#include "foxburrow/tagger_cache.hpp"
#include "foxburrow/upscaler_cache.hpp"
#include "foxburrow/vae.hpp"
#include "foxburrow/vae_cache.hpp"
#include "foxburrow/zimage_pipeline.hpp"
#include "foxburrow/flux2_pipeline.hpp"
#include "foxburrow/moss_pipeline.hpp"
#include "foxburrow/qwen35_encoder.hpp"
#include "foxburrow/anima_pipeline.hpp"
#include "foxburrow/ltx_pipeline.hpp"
#include "foxburrow/ltx_host_weights.hpp"
#include "foxburrow/qwen_host_weights.hpp"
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
#include <map>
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
    rcfg.moss_dirs       = config_.moss_dirs;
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
    global_embedder_cache().set_dirs(config_.embedder_dirs);
    // Text embedders live in the same directories (text_embedder.hpp).
    global_text_embedder_cache().set_dirs(config_.embedder_dirs);
    if (!config_.embedder_dirs.empty()) {
        auto names = global_embedder_cache().available_names();
        spdlog::info("dispatcher: {} vision encoder(s) discovered: {}",
                     names.size(),
                     [&]{ std::string s; for (auto& n : names) { if (!s.empty()) s += ", "; s += n; } return s; }());
        auto texts = global_text_embedder_cache().available_names();
        spdlog::info("dispatcher: {} text embedder(s) discovered: {}",
                     texts.size(),
                     [&]{ std::string s; for (auto& n : texts) { if (!s.empty()) s += ", "; s += n; } return s; }());
    }
    // Apply per-card pinning: foxburrow.ini may list model stems that must
    // stay resident on a specific GPU forever. We pin them in the cache
    // ahead of time so they get protected from LRU/whole-slot evictions.
    // (One entry of config_.devices for every scheduler slot, so a split card
    // comes by here once a slot: a pin is said once a card.)
    std::set<std::string> said;
    const auto say = [&](const char* kind, const std::string& model, const torch::Device& device) {
        if (said.insert(std::string(kind) + "|" + model + "|" + device.str()).second)
            spdlog::info("dispatcher: pinned {} '{}' on {}", kind, model, device.str());
    };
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
                say("upscaler", m, dev);
            }
            const auto taggers = global_tagger_cache().available_names();
            if (std::find(taggers.begin(), taggers.end(), m) != taggers.end()) {
                global_tagger_cache().pin_model(m, dev);
                say("tagger", m, dev);
            }
            const auto bgrs = global_bgremover_cache().available_names();
            if (std::find(bgrs.begin(), bgrs.end(), m) != bgrs.end()) {
                global_bgremover_cache().pin_model(m, dev);
                say("bgremover", m, dev);
            }
            const auto embedders = global_embedder_cache().available_names();
            if (std::find(embedders.begin(), embedders.end(), m) != embedders.end()) {
                global_embedder_cache().pin_model(m, dev);
                say("vision encoder", m, dev);
            }
            const auto texts = global_text_embedder_cache().available_names();
            if (std::find(texts.begin(), texts.end(), m) != texts.end()) {
                global_text_embedder_cache().pin_model(m, dev);
                say("text embedder", m, dev);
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
                     to_wire_list(gcfg.capabilities_derived));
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


    // WorkQueue, SchedulerDriver and GpuRunner execute every job as a DAG.

    // Eager-load of the pinned/preload aux models is NOT done here any more:
    // Retention policy is installed after physical GPU startup.
}

void Dispatcher::warm_pinned_models() {
    for (auto& w : workers_) {
        std::set<std::string> upscalers_avail;
        std::set<std::string> taggers_avail;
        std::set<std::string> bgrs_avail;
        std::set<std::string> embedders_avail;
        try { for (auto& n : global_upscaler_cache().available_names())  upscalers_avail.insert(n); } catch (...) {}
        try { for (auto& n : global_tagger_cache().available_names())    taggers_avail.insert(n); } catch (...) {}
        try { for (auto& n : global_bgremover_cache().available_names()) bgrs_avail.insert(n); } catch (...) {}
        try { for (auto& n : global_embedder_cache().available_names())  embedders_avail.insert(n); } catch (...) {}
        std::set<std::string> texts_avail;
        try { for (auto& n : global_text_embedder_cache().available_names()) texts_avail.insert(n); } catch (...) {}

        std::vector<std::pair<std::string, std::string>> to_load;
        for (const auto& m : w->gpu.pinned_models)  to_load.emplace_back(m, "pinned");
        for (const auto& m : w->gpu.preload_models) to_load.emplace_back(m, "preload");

        for (const auto& [m, mode] : to_load) {
            if (taggers_avail.count(m)) {
                if (mode == "pinned") {
                    // (its card is a tagging card; the tagger is seated there
                    // by SchedulerDriver::seat_taggers, not loaded here)
                    global_tagger_cache().pin_model(m, w->device);
                } else {
                    // TAGGERS ARE PIN-OR-NOTHING: a card tags when its section
                    // pins the tagger, and only then. One listed to be merely
                    // preloaded is an operator error, said so, not half-served.
                    spdlog::warn("dispatcher: tagger '{}' is listed as {} on {}: a card runs a tagger only "
                                 "where its GPU section PINS it (`pinned = {}`); the listing is ignored",
                                 m, mode, w->device.str(), m);
                }
                continue;
            }
            if (upscalers_avail.count(m) || bgrs_avail.count(m) || embedders_avail.count(m) || texts_avail.count(m)) {
                try {
                    if (upscalers_avail.count(m)) (void)global_upscaler_cache().prepare(m);
                    else if (bgrs_avail.count(m)) (void)global_bgremover_cache().prepare(m);
                    else if (embedders_avail.count(m)) (void)global_embedder_cache().prepare(m);
                    else (void)global_text_embedder_cache().prepare(m);
                    spdlog::info("dispatcher: prepared {} auxiliary source '{}'", mode, m);
                } catch (const std::exception& error) {
                    spdlog::warn("dispatcher: auxiliary source '{}' preparation failed: {}; stage preparation will retry",
                                 m, error.what());
                }
                continue;
            }
            spdlog::warn("dispatcher: {} model '{}' on {} did not match any "
                         "discovered upscaler / tagger / bgremover / vision encoder — IGNORED",
                         mode, m, w->device.str());
        }
    }
}

std::set<int> Dispatcher::devices_allowing_op(const std::string& op_tag) const {
    std::set<int> out;
    for (const auto& w : workers_)
        if (w->device.is_cuda() && gpu_allows_op(w->gpu, op_tag)) out.insert(w->device.index());
    return out;
}

std::map<int, std::string> Dispatcher::pinned_taggers() const {
    std::map<int, std::string> out;
    std::set<std::string> taggers;
    try {
        for (auto& n : global_tagger_cache().available_names()) taggers.insert(n);
    } catch (...) {}
    for (const auto& w : workers_) {
        if (!w->device.is_cuda()) continue;
        for (const auto& m : w->gpu.pinned_models) {
            if (!taggers.count(m)) continue;
            // `max_parallel = tag:0` says the card runs no tag job at all:
            // it wins over the pin, and says so.
            const auto caps = eff_max_parallel(w->gpu, config_.defaults);
            if (const auto none = caps.find("tag"); none != caps.end() && none->second == 0) {
                // (said once a card: this is asked for every scheduler slot
                // of the card, and more than once at startup)
                static std::mutex said_mutex;
                static std::set<int> said;
                bool say = false;
                {
                    std::lock_guard lock(said_mutex);
                    say = said.insert(w->device.index()).second;
                }
                if (say)
                    spdlog::warn("dispatcher: {} pins tagger '{}' and sets max_parallel tag:0; the card runs "
                                 "no tagger. (Which cards run a tagger is decided at startup: a change to "
                                 "either setting takes a restart.)", w->device.str(), m);
                continue;
            }
            const auto [seat, fresh] = out.emplace(w->device.index(), m);
            if (!fresh && seat->second != m)
                spdlog::warn("dispatcher: {} pins tagger '{}' as well as '{}'; a card runs one tagger, "
                             "and it runs '{}'", w->device.str(), m, seat->second, seat->second);
        }
    }
    return out;
}

std::set<int> Dispatcher::devices_with_pinned_tagger() const {
    std::set<int> out;
    for (const auto& [device, model] : pinned_taggers()) {
        (void)model;
        out.insert(device);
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
    std::optional<Capability> required_capability,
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
        if (required_capability) {
            bool ok;
            {
                std::shared_lock lk(w->gpu_mu);
                ok = gpu_has_capability(w->gpu, *required_capability);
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
        /*capability=*/Capability::of(ModelFamily::SDXL),   // any SDXL-capable card can decode the VAE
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
        s.jobs_completed = gi >= 0 && gi < static_cast<int>(Gpus::instance().lane_count())
            ? Gpus::instance().lane(gi).jobs_completed() : 0;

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
            // (what the card can give work: without what its tagger holds)
            s.total_vram_bytes = card_for_device(w->device).placeable_vram();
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
    return std::string(ModelRegistry::kContentExtraPrefix) + comp + "_" + std::to_string(static_cast<int>(dt))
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
                          double baked_evict_priority = 1.0)
{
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
                }
            }
        }

        auto sdit = w->sdxl_pipelines.find(checkpoint_label);
        if (sdit == w->sdxl_pipelines.end()) {
            auto p = std::make_unique<SDXLPipeline>(w->device, dtype, *bpe);
            p->set_cudnn_workspace_bytes(cudnn_workspace_bytes);
            p->set_label(checkpoint_label);
            p->set_baked_evict_priority(baked_evict_priority);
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
                auto zip = std::make_unique<ZImagePipeline>(w->device, family_compute_dtype(ModelFamily::ZImage, config_.inference_dtype), *qwen_tok);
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
                auto fp = std::make_unique<Flux2Pipeline>(w->device, family_compute_dtype(ModelFamily::Flux2, config_.inference_dtype), *qwen_tok);
                fp->set_dit_prefetch_depth(
                    eff_prefetch_depth(w->gpu, w->parent->config().defaults));
                p = std::move(fp);
                break;
            }
            case ModelFamily::Anima: {
                if (!qwen_tok) throw std::runtime_error("Anima requested but Qwen3 tokenizer not loaded");
                if (!t5_tok)   throw std::runtime_error("Anima requested but T5 tokenizer not loaded");
                // Resident-load pipeline (no DiT streaming/prefetch).
                auto ap = std::make_unique<AnimaPipeline>(w->device, family_compute_dtype(ModelFamily::Anima, config_.inference_dtype));
                // Share SDXL's host-RAM checkpoint pool so a baked DiT survives VRAM eviction.
                p = std::move(ap);
                break;
            }
            // ModelFamily::Wan is REMOVED (plan section 0.7) -- no pipeline, no
            // case. A request naming a Wan model now falls through to the
            // default below and is rejected by name rather than half-served.
            case ModelFamily::Moss: {
                // Resident components from prepared host masters: the Qwen3.5
                // encoder, the DiT and the FLUX.2 VAE, each its own resident.
                p = std::make_unique<MossPipeline>(w->device, family_compute_dtype(ModelFamily::Moss, config_.inference_dtype));
                break;
            }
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

    return it->second.get();
}

}  // namespace

// CPU loader shared by admitted preparation and host-cache warming.
SdxlCheckpointLoader Dispatcher::make_clean_sdxl_loader(
    std::filesystem::path base_path, torch::Dtype target_dtype, bool want_embedded_vae, bool include_unet,
    SdxlHostReadOptions read_options, std::optional<FileContentIdentity> verified_source)
{
    const auto identity = verified_source ? *verified_source : file_content_identity(base_path);
    return [this, base_path, target_dtype, want_embedded_vae, identity, include_unet, read_options](
               ModelPool::Preparation& preparation) {
        identity.require_current();
        // §7.6.2 read persisted per-component payloads from the .fpcache so a cold reload / restart skips
        // recomputation; persist on a miss.
        SDXLCheckpointPayloads cached =
            read_cached_payloads(*registry_, base_path, target_dtype, identity.sha256);
        const bool had = cached.complete();
        auto ck = std::make_shared<const SDXLCheckpoint>(
            load_sdxl_checkpoint(base_path, target_dtype, want_embedded_vae,
                                 preparation,
                                 &cached, identity, include_unet, read_options));
        // Persist on a miss OR when this load materialised an embedded VAE the cache lacked — else the VAE
        // payload would recompute on every load forever (#14/#15). persist is idempotent.
        if (include_unet && (!had || (ck->vae_payload.valid() && !cached.vae.valid())))
            persist_payloads(*registry_, base_path, target_dtype, *ck, identity.sha256);
        return ck;
    };
}

SDXLCheckpointPayloads Dispatcher::sdxl_payloads_for(std::string_view label) const {
    auto e = registry_->find_checkpoint(label);
    if (!e) return SDXLCheckpointPayloads{};
    return payloads_for_path(*registry_, e->path, config_.inference_dtype);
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

}  // namespace

void Dispatcher::try_prepare_sdxl_identity(GenerateJob& job) {
    if (job.family() == ModelFamily::SDXL && job.params().prepared_sdxl)
        (void)prepare_sdxl_identity(job.params(), job, true, false);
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
    const auto require_live = [&] {
        const auto state = owner.state();
        if (state == JobState::Done || state == JobState::Failed || state == JobState::Cancelled)
            throw CancelledSignal{};
    };
    if (!cached_only) require_live();
    const auto prior = req.prepared_sdxl->snapshot();
    const bool already_ready = prior && (cached_only || prior->metadata_ready)
        && (!require_bake || prior->baked || prior->stack.empty());
    std::vector<SdxlRecipeLora> resolved_loras;
    const auto resolve_seed = [&]() -> std::shared_ptr<PreparedSdxlWeights> {
        auto next = std::make_shared<PreparedSdxlWeights>();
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
        next->inference_dtype = config_.inference_dtype;
        next->unet_tuning = runtime_tuning().sdxl;
        next->request_sig = lora_request_identity(req.loras);
        const std::string chosen = req.vae_override == "embedded" ? std::string{}
            : !req.vae_override.empty() ? req.vae_override : config_.vae_sdxl_default;
        next->embedded_vae = chosen.empty();
        next->vae_label = chosen.empty() ? entry->name : chosen;
        next->vae_commitment = "embedded";
        std::optional<c10::ScalarType> requested_vae_dtype;
        if (!req.vae_dtype.empty())
            requested_vae_dtype = compute_dtype_from_string(req.vae_dtype, c10::kFloat);
        next->vae_dtype = global_vae_cache().effective_dtype(!chosen.empty(), requested_vae_dtype);
        if (!chosen.empty()) {
            const auto path = resolve_vae_path(chosen, config_.vaes_dir);
            ModelSource vae_source(path);
            next->verified_vae_source = vae_source;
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
            // (also one whose classification an older classifier made: its
            // header is read by this one before the job goes by its arch)
            if (lora->status == HashStatus::Pending || lora->status == HashStatus::Hashing ||
                lora->classification_stale) {
                if (cached_only) return std::shared_ptr<PreparedSdxlWeights>{};
                registry_->prioritize(lora->path);
                lora = registry_->await_ready(lora->path, std::chrono::minutes(2));
            }
            // (a LoRA still waiting to be read by the current classifier when
            // the wait ran out is not used by its old answer)
            if (!lora || lora->status != HashStatus::Ready || lora->classification_stale ||
                (lora->lora_arch && *lora->lora_arch != ModelFamily::SDXL)) {
                if (cached_only) return std::shared_ptr<PreparedSdxlWeights>{};
                throw std::runtime_error("SDXL lora is not ready or compatible: " + request.name);
            }
            const auto identity = cached_only ? known_file_content_identity(lora->path)
                : std::optional<FileContentIdentity>{file_content_identity(lora->path)};
            if (!identity) return std::shared_ptr<PreparedSdxlWeights>{};
            resolved_loras.push_back({*identity, request.name, request.scale});
        }
        return next;
    };
    auto seed = already_ready ? std::shared_ptr<PreparedSdxlWeights>{} : resolve_seed();
    if (!already_ready && !seed) {
        if (cached_only) return nullptr;
        throw std::runtime_error("SDXL model could not be resolved: " + req.model);
    }
    std::optional<SdxlHostRecipe> recipe;
    SdxlHostReadOptions read_options;
    if (!cached_only && !already_ready) {
        if (!seed->embedded_vae) seed->vae_commitment = seed->verified_vae_source.content_tag();
        recipe = SdxlHostRecipe::describe(*seed, resolved_loras,
            read_cached_payloads(*registry_, seed->base.path, seed->inference_dtype, seed->base.sha256));
        // GPU backend: the admitted GPU bake stage declares this plan's card
        // scratch and row uploads. It is metadata from the same host recipe
        // that funds the baked master, so the two cannot disagree.
        static_assert(kBakeMirrorModes == std::tuple_size_v<decltype(PreparedSdxlModel::GpuBakePlan::device_scratch_bytes)>);
        if (!resolved_loras.empty() && bake_backend() == BakeBackend::Gpu)
            req.prepared_sdxl->set_gpu_bake_plan(recipe->bake.device_scratch_bytes,
                                                 recipe->bake.destination_bytes);
        const auto key = sdxl_checkpoint_pool_key(seed->base, seed->inference_dtype, seed->embedded_vae, {});
        const auto limit = ModelCache::system().pool_for(key.type()).capacity_snapshot().limit_bytes;
        if (resolved_loras.empty()
            && recipe->minimum_full_peak() > limit) {
            // The complete source/derived working set, rather than the UNet
            // alone, decides whether fixed funded block windows are required.
            seed->unet_blocks = describe_sdxl_unet_host_blocks(seed->base, seed->inference_dtype, seed->unet_tuning);
            seed->unet_source_slots = 2;
            seed->unet_source_window_bytes = static_cast<std::size_t>(std::clamp(
                runtime_tuning().safetensors_read_chunk_mib, 1, 256)) << 20;
            recipe->seed = *seed;
        }
    }
    const auto prepare = [&]() {
    return req.prepared_sdxl->prepare(owner, cached_only, require_bake,
        [&](const std::shared_ptr<const PreparedSdxlWeights>& old,
            const PreparedSdxlModel::ReserveDerived& reserve_derived) {
        auto next = old ? std::make_shared<PreparedSdxlWeights>(*old)
                        : std::make_shared<PreparedSdxlWeights>();
        const auto pool_key = [&](const FileContentIdentity& source, const std::string& sig) {
            return sdxl_checkpoint_pool_key(source, next->inference_dtype,
                                            next->embedded_vae, sig, !next->unet_blocks);
        };
        if (!old) {
            if (!seed) throw std::logic_error("SDXL preparation lost resolved metadata");
            *next = *seed;
            // The stack's masters, read CONCURRENTLY: a cold read is disk +
            // bf16 cast + a full digest, ~0.7 s per 217 MB file, and a
            // 10-LoRA stack read one file after another for 7 s (maltose
            // 2026-09-22 05:08, job 32581685). Each helper attaches to this
            // thread's host transaction (the credit is thread-local) and load
            // context (so its LOAD_LORA row bills to this stage); the loader
            // gate still bounds concurrent disk reads. Cached-only probes
            // stay inline: they read nothing.
            std::vector<std::shared_ptr<LoraMasterModel>> masters(resolved_loras.size());
            if (cached_only || resolved_loras.size() < 2) {
                for (std::size_t i = 0; i < resolved_loras.size(); ++i) {
                    const auto& lora = resolved_loras[i];
                    masters[i] = lora_master_handle(lora.source.path, ModelFamily::SDXL, lora.name, cached_only,
                        cached_only ? std::nullopt : std::optional<FileContentIdentity>{lora.source});
                }
            } else {
                auto* transaction = ModelPool::current_transaction();
                auto* preparation = HostPreparationScope::current();
                const auto load_context = current_stage_load_context();
                std::vector<std::exception_ptr> failures(resolved_loras.size());
                // (what each reader timed on rows of its own, for this stage's row: stage_bus.hpp)
                std::vector<StageTimedIntervals> timed(resolved_loras.size());
                std::vector<std::thread> readers;
                readers.reserve(resolved_loras.size());
                for (std::size_t i = 0; i < resolved_loras.size(); ++i)
                    readers.emplace_back([&, i] {
                        try {
                            ModelPool::TransactionAttach attach(transaction);
                            HostPreparationScope::Attach turn(preparation);
                            if (load_context.active)
                                set_stage_load_context(load_context.job_id,
                                    load_context.stage_id + "#lora" + std::to_string(i), -1,
                                    load_context.attempt_id);
                            CpuMeter::Scope cpu(stage_load_stage_id());
                            const auto& lora = resolved_loras[i];
                            masters[i] = lora_master_handle(lora.source.path, ModelFamily::SDXL, lora.name, false,
                                std::optional<FileContentIdentity>{lora.source});
                        } catch (...) { failures[i] = std::current_exception(); }
                        if (load_context.active) {
                            timed[i] = take_stage_timed_intervals();
                            clear_stage_load_context();
                        }
                    });
                for (auto& reader : readers) reader.join();
                adopt_stage_timed_intervals(timed);
                for (const auto& failure : failures) if (failure) std::rethrow_exception(failure);
            }
            for (std::size_t i = 0; i < resolved_loras.size(); ++i) {
                if (!masters[i]) return std::shared_ptr<PreparedSdxlWeights>{};
                next->stack.emplace_back(masters[i]->bag(), resolved_loras[i].scale);
                next->lora_masters.push_back(std::move(masters[i]));
            }
            next->stack_sig = resolved_stack_sig(next->stack);
            // A warm host bake can outlive the clean checkpoint. Reuse it
            // directly instead of requiring or reloading the clean bag first.
            if (!next->stack.empty()) {
                const auto key = pool_key(next->base, next->stack_sig);
                next->checkpoint_master = ModelCache::system().pool_for(key.type()).get(key);
                next->baked = static_cast<bool>(next->checkpoint_master);
            }
            if (!next->checkpoint_master) {
                const auto key = pool_key(next->base, "");
                next->checkpoint_master = ModelCache::system().pool_for(key.type()).get(key);
                if (!next->checkpoint_master && !cached_only) {
                    auto loader = make_clean_sdxl_loader(next->base.path, config_.inference_dtype,
                                                        next->embedded_vae, !next->unet_blocks, read_options, next->base);
                    next->checkpoint_master = load_sdxl_checkpoint_master(
                        next->base, next->inference_dtype, next->embedded_vae, loader, !next->unet_blocks);
                }
            }
            if (!next->checkpoint_master) return std::shared_ptr<PreparedSdxlWeights>{};
            auto master = std::dynamic_pointer_cast<SdxlCheckpointModel>(next->checkpoint_master);
            if (!master) throw std::logic_error("prepared SDXL checkpoint type mismatch");
            next->checkpoint = std::dynamic_pointer_cast<const SDXLCheckpoint>(master->checkpoint());
            if (!next->checkpoint || next->checkpoint->source_sha256 != next->base.sha256)
                throw std::runtime_error("SDXL source changed during preparation: " + next->base.path.string());
        }
        std::optional<SdxlHostBakePlan> bake_plan;
        if (!cached_only && (require_bake || next->baked || next->stack.empty())) {
            // External VAE conversion belongs to the same ownership transaction
            // as the checkpoint and its final UNet representation. Publish no
            // job hold until every potentially deferred allocation has finished.
            if (!next->embedded_vae) {
                SafetensorsFile::TensorPreparations conversions;
                for (const auto& key : next->verified_vae_source.keys()) {
                    const auto entry = next->verified_vae_source.get(key);
                    if (entry && c10::isFloatingType(safetensors_dtype_to_torch(entry->dtype)))
                        conversions.emplace_back(key, next->vae_dtype);
                }
                next->external_vae_master = next->verified_vae_source.prepare(
                    ModelRef{ModelFamily::SDXL, ModelSubkind::VaeOverride, next->vae_label}, conversions);
            }
            if (require_bake && !next->baked && !next->stack.empty()) {
                // A peer may have published the exact bake after source lookup.
                // Hold that result before quoting any destination or scratch.
                const auto key = pool_key(next->base, next->stack_sig);
                if (auto warm = ModelCache::system().pool_for(key.type()).get(key)) {
                    const auto typed = std::dynamic_pointer_cast<SdxlCheckpointModel>(warm);
                    if (!typed) throw std::logic_error("prepared SDXL bake type mismatch");
                    next->checkpoint = std::dynamic_pointer_cast<const SDXLCheckpoint>(typed->checkpoint());
                    next->checkpoint_master = std::move(warm);
                    next->baked = true;
                } else {
                    if (!recipe) throw std::logic_error("SDXL bake has no compound metadata plan");
                    bake_plan = recipe->bake;
                }
            }
            if (!recipe) throw std::logic_error("SDXL derived preparation has no compound metadata plan");
            reserve_derived(*next, bake_plan ? bake_plan->destination_bytes : 0,
                            bake_plan ? bake_plan->peak_bytes : 0, recipe->fp8);
            if (next->unet_blocks && !next->unet_source) {
                auto* scheduler = scheduler_driver_instance();
                const auto executor = scheduler ? scheduler->host_block_executor() : nullptr;
                const auto holder = hold_owner_for(owner.id());
                if (!executor || !holder || holder.get() != &owner)
                    throw std::logic_error("bounded SDXL preparation has no current attempt/executor");
                const std::weak_ptr<Job> attempt = holder;
                auto& pool = ModelCache::system().pool_for(next->checkpoint_master->key().type());
                spdlog::info("[host-block-source] job={} attempt={} family=sdxl represented_bytes={} funded_bytes={} slots={} host_limit_bytes={}",
                    owner.id(), owner.attempt_id(), next->unet_blocks->represented_bytes(),
                    next->unet_blocks->funded_bytes(next->unet_source_slots, next->unet_source_window_bytes),
                    next->unet_source_slots, pool.capacity_snapshot().limit_bytes);
                next->unet_source = HostBlockSource::bounded(next->unet_blocks,
                    next->unet_source_slots, next->unet_source_window_bytes,
                    pool.storage_allocator(next->checkpoint_master->key()),
                    [executor](std::function<void()> task) { executor->submit(std::move(task)); },
                    [attempt] {
                        const auto current = attempt.lock();
                        if (!current) return false;
                        const auto state = current->state();
                        return state != JobState::Done && state != JobState::Failed && state != JobState::Cancelled;
                    });
            }
        } else if (!cached_only && !next->stack.empty() && bake_backend() == BakeBackend::Gpu) {
            // The GPU bake's CPU warm stage. Its compound transaction quoted
            // the bake (sources + derived peak) and, on a full pool, deferred
            // this stage on its cpu_load lane. Keep that bake credit past the
            // transaction: carved here, it stays pending in the pool until the
            // GPU bake stage spends it, so the gap between the two stages can
            // no longer fill the pool and bounce the job off a card.
            if (!recipe) throw std::logic_error("SDXL GPU bake warm stage has no compound metadata plan");
            const auto key = pool_key(next->base, next->stack_sig);
            auto& pool = ModelCache::system().pool_for(key.type());
            // Hold the inputs too: a source evicted in the gap would make the
            // GPU stage's quote exceed the fund, and growing it in a full
            // domain bounces the job (sucrose 2026-09-22 03:34).
            std::vector<std::shared_ptr<ModelBase>> sources{next->checkpoint_master};
            for (const auto& master : next->lora_masters) sources.push_back(master);
            if (next->external_vae_master) sources.push_back(next->external_vae_master);
            req.prepared_sdxl->set_gpu_bake_fund(std::make_shared<ModelPool::HostReservation>(
                pool.reserve_host(recipe->derived_peak(), &key)), std::move(sources));
        }
        if (require_bake && !next->baked && !next->stack.empty()) {
            const auto key = pool_key(next->base, next->stack_sig);
            auto& pool = ModelCache::system().pool_for(key.type());
            const auto clean = next->checkpoint;
            const auto stack = next->stack;
            const auto display = canonical_stack_sig(req.loras);
            std::vector<std::pair<std::string, std::size_t>> rows;
            for (std::size_t i = 0; i < req.loras.size(); ++i)
                rows.emplace_back(req.loras[i].name, stack[i].first->bytes());
            if (!bake_plan) throw std::logic_error("SDXL bake has no funded plan");
            auto master = pool.get_or_prepare(key,
                [key, clean, stack, display, rows, bake_plan](ModelPool::Preparation& preparation) {
                    LoraBakeScope scope(rows);
                    auto baked = std::make_shared<const SDXLCheckpoint>(
                        bake_loras_into_weights(*clean, stack, display, preparation, *bake_plan));
                    return std::make_shared<SdxlCheckpointModel>(key, std::move(baked));
                });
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
        // Resolve header and representation metadata on the CPU preparation
        // lane. The scheduler's opportunistic cache probe never opens files.
        if (!cached_only) {
            if (!next->embedded_vae)
                next->vae_commitment = next->verified_vae_source.content_tag();
            const auto& checkpoint = *next->checkpoint;
            if (!checkpoint.clip_l || !checkpoint.clip_g || (!checkpoint.unet && !next->unet_blocks))
                throw std::runtime_error("SDXL checkpoint is missing a required component");
            next->component_bytes[0] = checkpoint.clip_l->bytes_as(next->inference_dtype);
            next->component_bytes[1] = checkpoint.clip_g->bytes_as(next->inference_dtype);
            next->component_bytes[2] = next->unet_blocks ? next->unet_blocks->represented_bytes()
                : checkpoint.unet->bytes_as(next->inference_dtype);
            if (next->embedded_vae) {
                if (!checkpoint.vae)
                    throw std::runtime_error("SDXL checkpoint has no embedded VAE");
                next->component_bytes[3] = checkpoint.vae->bytes_as(next->vae_dtype);
            } else {
                next->component_bytes[3] = sdxl_component_bytes_on_device(
                    next->verified_vae_source.header(), ComponentKind::VAE,
                    next->vae_dtype, true);
            }
            for (const auto bytes : next->component_bytes)
                if (!bytes) throw std::runtime_error("SDXL component contains no tensor storage");
            next->metadata_ready = true;
        }
        return next;
    });
    };
    std::shared_ptr<const PreparedSdxlWeights> result;
    if (!recipe) result = prepare();
    else {
        const auto configured = materialise_threads();
        const auto workers = configured > 0 ? static_cast<unsigned>(configured)
            : std::max(1u, std::min(std::thread::hardware_concurrency(), 8u));
        const auto threads = std::min(workers, static_cast<unsigned>(std::clamp(runtime_tuning().safetensors_read_threads, 1, 64)));
        const auto window = static_cast<std::size_t>(std::clamp(runtime_tuning().safetensors_read_chunk_mib, 1, 256)) << 20;
        const std::array<SdxlHostReadOptions, 3> reads{{{threads, window}, {1, window}, {1, HostWeightSlab::aligned_bytes(1)}}};
        // The GPU bake stage spends the credit its CPU warm stage funded (one
        // shot: a retry after that reserves afresh) and keeps that stage's
        // source holds alive until this preparation has quoted and run.
        auto funded = require_bake ? req.prepared_sdxl->take_gpu_bake_fund()
                                   : PreparedSdxlModel::GpuBakeFund{};
        for (std::size_t choice = 0; choice < reads.size(); ++choice) {
            require_live();
            read_options = reads[choice];
            if (seed->unet_blocks) {
                if (choice > 0) seed->unet_source_slots = 1;
                if (choice == 2) seed->unet_source_window_bytes = seed->unet_blocks->minimum_window_bytes();
                recipe->seed = *seed;
            }
            bool executing = false;
            try {
                const auto sources = recipe->external_sources();
                const auto outputs = std::vector<ModelSource::PreparationOutput>{recipe->output(read_options)};
                (void)ModelSource::prepare_batch(sources,
                    ModelRef{ModelFamily::SDXL, ModelSubkind::VaeOverride, seed->vae_label}, nullptr, outputs, [&] {
                        executing = true;
                        require_live();
                        result = prepare();
                    }, std::move(funded.fund));
                break;
            } catch (const HostCapacityUnavailable&) {
                if (executing || choice + 1 == reads.size()) throw;
            } catch (const std::length_error&) {
                if (executing || choice + 1 == reads.size()) throw;
            }
        }
    }
    if (!cached_only && !result)
        throw std::runtime_error("SDXL model could not be prepared: " + req.model);
    return result;
}

void Dispatcher::bake_loras_for(GenerateParams& req, const std::string& job_id) {
    const auto holder = hold_owner_for(job_id);
    if (!holder || !req.prepared_sdxl)
        throw std::logic_error("SDXL bake requires its admitted attempt");
    (void)prepare_sdxl_identity(req, *holder, false, true);
}

void Dispatcher::load_checkpoint_for(GenerateParams& req, const std::string& job_id) {
    const auto holder = hold_owner_for(job_id);
    if (!holder || !req.prepared_sdxl)
        throw std::logic_error("SDXL load requires its admitted attempt");
    (void)prepare_sdxl_identity(req, *holder, false, false);
}

ContentKey Dispatcher::warm_sdxl_checkpoint_key(const ModelEntry& entry) const {
    return sdxl_checkpoint_pool_key(file_content_identity(entry.path),
        config_.inference_dtype, config_.vae_sdxl_default.empty(), {});
}

std::shared_ptr<ModelBase> Dispatcher::warm_sdxl_checkpoint_host(const ModelEntry& entry) {
    const bool embedded = config_.vae_sdxl_default.empty();
    const auto identity = file_content_identity(entry.path);
    const auto loader = make_clean_sdxl_loader(entry.path, config_.inference_dtype, embedded);
    return load_sdxl_checkpoint_master(identity, config_.inference_dtype, embedded, loader);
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
                // outside the pool mutex after ownership has been retired.
                // Both callees enqueue notifications under their own locks.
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
    // EVICTION PRIORITY BY TYPE. [caches] sdxl_baked_evict_priority and every
    // [type-<name>] evict_priority were parsed and then read by nothing: the
    // pool's priority_of_ hook was never installed, so a baked LoRA variant
    // (used ~3 times in its life) and the clean checkpoint the cache map keeps
    // warm evicted on plain LRU age. In a full shared pool each new bake then
    // displaced a clean base, the map re-read it from disk, and that displaced
    // the next (maltose 2026-09-21: 36 evict/re-admit cycles in 10 min,
    // every LoRA job 20-45 s waiting for room). evict_to_fit_ sorts by
    // priority x age, so a Bake at 0.10 goes before any clean base, oldest
    // bake first; [type-*] overrides per type. Applies to every pool a bake
    // shares with its base (sucrose), independent of a dedicated bake pool.
    const auto baked_priority = config_.sdxl_baked_evict_priority;
    const auto type_policy = config_.type_policy;
    for (auto* pool : ModelCache::system().pools())
        pool->set_priority_lookup([baked_priority, type_policy](ModelType type) -> double {
            if (const auto policy = type_policy.find(type.name()); policy != type_policy.end())
                return policy->second.evict_priority;
            // LoRA masters live as briefly as the bakes built from them
            // (owner 2026-09-23): same low retention weight, so a shared pool
            // drops them before any clean checkpoint.
            return type.role == ModelRole::Bake || type.role == ModelRole::Lora ? baked_priority : 1.0;
        });
}

PreparedGenerateHost Dispatcher::resolve_generate_host_(GenerateParams& req) {
    auto prepared = req.prepared_sdxl ? req.prepared_sdxl->snapshot() : nullptr;
    if (req.prepared_sdxl && (!prepared || !prepared->metadata_ready ||
        (!prepared->baked && !prepared->stack.empty())))
        throw std::logic_error("SDXL GPU execution preceded CPU preparation");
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
        // Again at the run, not only at the claim (validate_models_ready): a
        // file replaced and rehashed while the job waited is another model.
        // "accept: " classifies Capacity, so the bot sends the job to a burrow
        // that has the file it chose.
        if (!sha256_is_requested(req.model_sha256, entry->sha256))
            throw std::runtime_error("accept: checkpoint '" + model_name + "' is now file " + entry->sha256 +
                                     ", not the requested " + req.model_sha256);
    }
    const ModelFamily family = family_of(entry->kind);

    // LoRA resolve — done BEFORE building the bundle so the SDXL baked-variant
    // cache key + bake loader can use the resolved files. Sets req.resolved_loras
    // (consumed at-output by the pipeline for the non-baked path + fp8 families;
    // CLEARED below for the SDXL baked path since the deltas are pre-merged).
    // (the family a LoRA of this job must be for: the job's own, and SDXL's for
    // any family that has no LoRAs of its own)
    const ModelFamily want_arch =
        (family == ModelFamily::ZImage || family == ModelFamily::Flux2
         || family == ModelFamily::Anima || family == ModelFamily::LTX
         || family == ModelFamily::MinimaxH3 || family == ModelFamily::Moss)
            ? family : ModelFamily::SDXL;
    if (prepared) {
        req.resolved_loras = prepared->stack;
    } else {
        std::vector<std::pair<std::shared_ptr<const Weights>, float>> loras_resolved;
        std::vector<LoraRequest> loras_kept;
        std::vector<std::filesystem::path> lora_paths;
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
                le->status == HashStatus::Hashing || le->classification_stale) {
                registry_->prioritize(le->path);
                auto le2 = registry_->await_ready(le->path, std::chrono::minutes(2));
                if (le2) le = std::move(le2);
                if (le->status == HashStatus::Pending ||
                    le->status == HashStatus::Hashing || le->classification_stale) {
                    throw std::runtime_error(
                        "timed out waiting for lora '" + lreq.name + "' (2 min)");
                }
            }
            if (le->status == HashStatus::Failed) {
                throw std::runtime_error("lora failed: " + lreq.name);
            }
            if (le->lora_arch && *le->lora_arch != want_arch) {
                throw std::runtime_error("lora '" + lreq.name +
                    "' arch=" + std::string(family_to_string(*le->lora_arch)) + " doesn't match "
                    + std::string(family_to_string(want_arch)));
            }
            // A LoRA no test of the classifier knows has no architecture. It
            // goes where the classifier's old default ("sdxl") let it go, an SD
            // UNet job, and nowhere else: every family with a transformer has a
            // test that knows every spelling its loader reads.
            if (!le->lora_arch && want_arch != ModelFamily::SDXL && want_arch != ModelFamily::SD15) {
                throw std::runtime_error("lora '" + lreq.name +
                    "' is of no architecture this burrow recognises; it cannot be used on "
                    + std::string(family_to_string(want_arch)));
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
            loras_kept.push_back(lreq);
            lora_paths.push_back(le->path);
        }
        // Read the stack concurrently (see the SDXL identity path for why);
        // the loader gate still bounds concurrent disk reads.
        loras_resolved.resize(loras_kept.size());
        if (loras_kept.size() < 2) {
            for (std::size_t i = 0; i < loras_kept.size(); ++i)
                loras_resolved[i] = {lora_master(lora_paths[i], want_arch, loras_kept[i].name), loras_kept[i].scale};
        } else {
            auto* transaction = ModelPool::current_transaction();
            auto* preparation = HostPreparationScope::current();
            const auto load_context = current_stage_load_context();
            std::vector<std::exception_ptr> failures(loras_kept.size());
            // (what each reader timed on rows of its own, for this stage's row: stage_bus.hpp)
            std::vector<StageTimedIntervals> timed(loras_kept.size());
            std::vector<std::thread> readers;
            readers.reserve(loras_kept.size());
            for (std::size_t i = 0; i < loras_kept.size(); ++i)
                readers.emplace_back([&, i] {
                    try {
                        ModelPool::TransactionAttach attach(transaction);
                        HostPreparationScope::Attach turn(preparation);
                        if (load_context.active)
                            set_stage_load_context(load_context.job_id,
                                load_context.stage_id + "#lora" + std::to_string(i), -1,
                                load_context.attempt_id);
                        CpuMeter::Scope cpu(stage_load_stage_id());
                        loras_resolved[i] = {lora_master(lora_paths[i], want_arch, loras_kept[i].name), loras_kept[i].scale};
                    } catch (...) { failures[i] = std::current_exception(); }
                    if (load_context.active) {
                        timed[i] = take_stage_timed_intervals();
                        clear_stage_load_context();
                    }
                });
            for (auto& reader : readers) reader.join();
            adopt_stage_timed_intervals(timed);
            for (const auto& failure : failures) if (failure) std::rethrow_exception(failure);
        }
        req.loras          = std::move(loras_kept);
        req.resolved_loras = std::move(loras_resolved);
    }

    Pipeline::Bundle bundle;
    if (family == ModelFamily::Moss) {
        bundle.primary = ModelSource(entry->path);
        // Only the language model of the Qwen3.5 file: its LM head, MTP head
        // and vision tower are never prepared, read or uploaded.
        bundle.text_encoder = ModelSource(moss_path(moss_settings().text_encoder)).selected({kQwen35Prefix});
        bundle.vae = ModelSource(moss_path(moss_settings().vae));
        // A file with its distillation baked in (tools/moss_bake_lora.py) runs
        // as it was distilled, whatever the request asked (owner, 2026-11-24:
        // enforced, never refused): its own steps for the base and any hires
        // or enhance pass, CFG 1, Euler on the release schedule.
        if (const int fixed = moss_baked_steps(bundle.primary); fixed > 0) {
            // (This copy feeds preparation only; every stage reads the step
            // count from the prepared text: PreparedMossText::fixed_steps.)
            req.steps = fixed;
            if (req.hires_steps > 0) req.hires_steps = fixed;
            req.cfg_scale = 1.0f;
            req.sampler = "euler";
        }
        // (a distilled name resolves to its base file under another name)
        if (!moss_distilled_base(entry->name).empty() && entry->path.stem().string() != entry->name) {
            // (here, in the job's host preparation: before a reference is decoded or encoded)
            if (!req.ref_images.empty())
                throw std::invalid_argument("invalid request: the run-time 8-step MOSS variant takes no reference pictures");
            const auto dir = moss_path(moss_settings().distill_dir);
            bundle.moss_distill_time = ModelSource(dir / "time_embedding.safetensors");
            // The distillation adapter rides the stack, after the request's own
            // LoRAs, at its trained strength.
            req.resolved_loras.emplace_back(
                lora_master(dir / "lora.safetensors", ModelFamily::Moss, entry->name + "#dmd"), 1.0f);
        }
        // Reference pictures are read through the edit adapter: it rides the
        // stack of every request that carries them, after the request's own
        // LoRAs, at its trained strength. (Refused at the claim where the
        // burrow has none: validate_init_image_support.)
        if (!req.ref_images.empty()) {
            if (!moss_edit_available())
                throw std::invalid_argument("invalid request: this burrow has no MOSS edit adapter ([moss] edit_adapter) "
                                            "and takes no reference pictures");
            req.resolved_loras.emplace_back(lora_master(moss_edit_adapter(), ModelFamily::Moss, entry->name + "#edit"), 1.0f);
        }
    } else if (family == ModelFamily::ZImage) {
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
        if (runtime_tuning().h3_vdn) {
            const auto dir = foxburrow::h3_dir() / runtime_tuning().h3_vdn_dir;
            bundle.h3_vdn_branch = ModelSource(dir / "linear_branch" / "model.safetensors");
            bundle.h3_vdn_adapter = ModelSource(dir / "adapters" / "default" / "adapter_model.safetensors");
            bundle.h3_auxiliary_identity = ":vdn:" + bundle.h3_vdn_branch.content_tag() +
                ":" + bundle.h3_vdn_adapter.content_tag() +
                (runtime_tuning().h3_vdn_fp8_out ? ":fp8-out" : ":native-out");
        }
        const auto grid = foxburrow::h3_adaln_curve_grid_path();
        if (!req.resolved_loras.empty() && std::filesystem::exists(grid)) {
            bundle.h3_adaln_curve_grid = ModelSource(grid);
            (void)bundle.h3_adaln_curve_grid.content_tag();
        }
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
        bundle.text_connectors = bundle.primary.selected({
            "model.diffusion_model.video_embeddings_connector.",
            "model.diffusion_model.audio_embeddings_connector."});
        bundle.vae             = ModelSource(foxburrow::ltx_vae_path());
    } else if (family == ModelFamily::SDXL) {
        if (!prepared)
            throw std::logic_error("SDXL execution requires a prepared model identity");
        bundle.vae = prepared->verified_vae_source;
        bundle.sdxl_ckpt = prepared->checkpoint;
        bundle.sdxl_prepared = prepared;
        if (prepared->baked) {
            req.resolved_loras.clear();
        }
    }
    PreparedGenerateHost result;
    result.text_lora_factors = std::make_shared<PreparedLoraPublication>();
    result.family = family;
    result.label = entry->name;
    result.request_signature = lora_request_identity(req.loras);
    result.display_stack_sig = canonical_stack_sig(req.loras);
    result.bundle = std::move(bundle);
    result.loras = req.resolved_loras;
    if (family == ModelFamily::MinimaxH3)
        result.h3_inputs = prepare_h3_inputs(req, result.bundle);
    if (family == ModelFamily::Anima) {
        if (!qwen_tok_ || !t5_tok_) throw std::runtime_error("Anima tokenizers are not initialized");
        result.anima_text = prepare_anima_text(req, *qwen_tok_, *t5_tok_);
        result.anima_dit_weights = std::make_shared<PreparedAnimaPublication>();
    }
    if (family == ModelFamily::Moss) {
        result.moss_text = prepare_moss_text(req, *moss_tokenizer(),
                                             static_cast<bool>(result.bundle.moss_distill_time),
                                             moss_baked_steps(result.bundle.primary));
        result.moss_dit_weights = std::make_shared<PreparedMossPublication>();
        result.moss_text_weights = std::make_shared<PreparedMossPublication>();
        result.dit_lora_factors = std::make_shared<PreparedLoraPublication>();
        result.moss_bake = std::make_shared<MossBakeSlot>();
        // A stack is merged into the DiT's full-precision weights and quantised
        // once; this burrow must have them (never into the INT8 weights: that
        // rounds most of a LoRA away).
        if (moss_bakes_dit_loras(result)) {
            result.moss_full_precision = moss_full_precision_of(result.bundle.primary.path());
            if (!result.moss_full_precision)
                throw std::runtime_error("MOSS: this burrow has no full-precision source for " +
                    result.bundle.primary.path().filename().string() + " ([moss-full-precision]), which a LoRA is "
                    "merged into; it cannot run LoRAs on this model");
        }
    }
    if (family == ModelFamily::ZImage || family == ModelFamily::Flux2) {
        if (!qwen_tok_) throw std::runtime_error("diffusion text preparation has no Qwen3 tokenizer");
        result.text_tokens = qwen_tok_->encode(qwen_tok_->apply_chat_template(
            req.positive_prompt, family == ModelFamily::ZImage));
        if (family == ModelFamily::Flux2)
            result.text_tokens.resize(512, 151643);
        else if (result.text_tokens.empty())
            result.text_tokens.push_back(qwen_tok_->bos_id);
    }
    return result;
}

const ClipBPE& Dispatcher::clip_tokenizer() const {
    if (!bpe_) throw std::logic_error("CLIP tokenizer is not initialized");
    return *bpe_;
}

std::shared_ptr<const PreparedAnimaText> Dispatcher::prepare_anima_prompts(
    const std::vector<std::string>& prompts, std::size_t literal, std::vector<std::size_t>& indices) const {
    if (!qwen_tok_ || !t5_tok_) throw std::runtime_error("Anima tokenizers are not initialized");
    auto result = std::make_shared<PreparedAnimaText>();
    std::unordered_map<std::string, std::size_t> seen;
    indices.clear();
    indices.reserve(prompts.size());
    for (std::size_t position = 0; position < prompts.size(); ++position) {
        const auto& prompt = prompts[position];
        if (const auto found = seen.find(prompt); found != seen.end()) {
            indices.push_back(found->second);
            continue;
        }
        // A caption is literal text. A preview prompt goes through one
        // request-shaped preparation, so it is tokenised by the same code as
        // a generation prompt. Either way the token rows are then appended to
        // the combined layout.
        PreparedAnimaPrompt tokens;
        if (position < literal) {
            tokens = prepare_anima_prompt_literal(prompt, *qwen_tok_, *t5_tok_);
        } else {
            GenerateParams one;
            one.positive_prompt = prompt;
            const auto prepared = prepare_anima_text(one, *qwen_tok_, *t5_tok_);
            tokens = prepared->prompts.at(prepared->positive);
        }
        tokens.qwen_offset = result->qwen_tokens;
        tokens.t5_offset = result->t5_tokens;
        result->qwen_tokens += static_cast<std::int64_t>(tokens.qwen_ids.size());
        result->t5_tokens += static_cast<std::int64_t>(tokens.t5_ids.size());
        seen.emplace(prompt, result->prompts.size());
        indices.push_back(result->prompts.size());
        result->prompts.push_back(std::move(tokens));
    }
    return result;
}

void Dispatcher::prepare_generate_host(GenerateParams& req, Job& owner) {
    if (req.prepared_host) {
        if (req.prepared_host->attempt_id != owner.attempt_id() ||
            req.prepared_host->request_signature != lora_request_identity(req.loras))
            throw std::logic_error("host preparation belongs to a different request attempt");
        return;
    }
    auto prepared = std::make_shared<PreparedGenerateHost>(resolve_generate_host_(req));
    prepared->attempt_id = owner.attempt_id();
    owner.add_hold(prepared);
    req.prepared_host = std::move(prepared);
}

std::shared_ptr<PreparedHostStorage> Dispatcher::prepare_generate_stage_host(
    const PreparedGenerateHost& prepared, const std::vector<ModelSubkind>& components,
    const LtxTextPreparationPlan* ltx_text_plan, const HostPreparationStep* additional) {
    const auto family_dtype = prepared.family == ModelFamily::Anima ? c10::kBFloat16 : config_.inference_dtype;
    auto storage = std::make_shared<PreparedHostStorage>();
    std::vector<const ModelSource*> sources;
    const auto add = [&](const ModelSource& source) {
        if (source && std::find(sources.begin(), sources.end(), &source) == sources.end())
            sources.push_back(&source);
    };
    for (const auto component : components) {
        switch (component) {
            case ModelSubkind::ZImageQwen3: case ModelSubkind::Flux2Qwen3:
            case ModelSubkind::AnimaQwen3: case ModelSubkind::H3Text:
                add(prepared.bundle.text_encoder); break;
            case ModelSubkind::LtxGemma:
                add(prepared.bundle.text_encoder);
                add(prepared.bundle.text_projection); break;
            case ModelSubkind::LtxConnector:
                add(prepared.bundle.text_connectors); break;
            case ModelSubkind::ZImageS3Dit: case ModelSubkind::Flux2Dit:
            case ModelSubkind::AnimaDit: case ModelSubkind::LtxDit:
                add(prepared.bundle.primary); break;
            case ModelSubkind::H3Dit:
                add(prepared.bundle.primary);
                add(prepared.bundle.h3_vdn_branch);
                add(prepared.bundle.h3_vdn_adapter);
                add(prepared.bundle.h3_adaln_curve_grid); break;
            case ModelSubkind::ZImageVae: case ModelSubkind::Flux2Vae:
            case ModelSubkind::AnimaVae: case ModelSubkind::LtxTae: case ModelSubkind::H3VideoVae:
                add(prepared.bundle.vae); break;
            case ModelSubkind::H3AudioVae:
                add(prepared.bundle.audio_vae); break;
            case ModelSubkind::MossText:
                add(prepared.bundle.text_encoder); break;
            case ModelSubkind::MossDit:
                add(prepared.bundle.primary);
                add(prepared.bundle.moss_distill_time); break;
            case ModelSubkind::MossVae:
                add(prepared.bundle.vae); break;
            default:
                throw std::logic_error("generation host preparation has no source mapping for " +
                                       std::string(to_string(component)));
        }
    }
    std::optional<LoraFactorPlan> text_plan;
    std::optional<AnimaDitHostPlan> dit_plan;
    std::optional<MossHostPlan> moss_dit_plan, moss_text_plan;
    // Sources needed only when the host pool does not hold the given master.
    std::unordered_map<const ModelSource*, ContentKey> satisfied_by_master;
    std::optional<LoraFactorPlan> moss_lora_plan;
    std::vector<ModelSource::PreparationOutput> outputs;
    if (prepared.family == ModelFamily::Anima) {
        if (std::find(components.begin(), components.end(), ModelSubkind::AnimaQwen3) != components.end()) {
            if (!prepared.text_lora_factors)
                throw std::logic_error("Anima preparation has no text factor publication");
            text_plan = plan_anima_text_lora(prepared, family_dtype);
            outputs.push_back({text_plan->key, text_plan->destination_bytes, text_plan->peak_bytes});
        }
        if (std::find(components.begin(), components.end(), ModelSubkind::AnimaDit) != components.end()) {
            if (!prepared.anima_dit_weights)
                throw std::logic_error("Anima preparation has no DiT publication");
            dit_plan = plan_anima_dit_weights(prepared, family_dtype);
            outputs.push_back({dit_plan->key, dit_plan->bake.destination_bytes,
                checked_resource_add(dit_plan->bake.destination_bytes, dit_plan->bake.scratch_bytes)});
        }
    }
    if (prepared.family == ModelFamily::Moss) {
        const auto wants = [&](ModelSubkind component) {
            return std::find(components.begin(), components.end(), component) != components.end();
        };
        if (wants(ModelSubkind::MossText)) {
            if (!prepared.moss_text_weights) throw std::logic_error("MOSS preparation has no text publication");
            moss_text_plan = plan_moss_text_weights(prepared);
            outputs.push_back({moss_text_plan->key, moss_text_plan->destination_bytes, moss_text_plan->peak_bytes});
        }
        if (wants(ModelSubkind::MossDit)) {
            if (!prepared.moss_dit_weights || !prepared.dit_lora_factors)
                throw std::logic_error("MOSS preparation has no DiT publication");
            moss_dit_plan = plan_moss_dit_weights(prepared);
            if (moss_dit_plan->bake) {
                // The full-precision weights, needed unless the host pool holds the
                // merged master: the preparation's snapshot reads them only then
                // (satisfied_by), and holds a warm master through its callback, so
                // it cannot go between the two. A master only in the disk cache
                // still reads them: its file can be refused as it is read, and the
                // stack is then merged rather than the attempt failed.
                if (!prepared.moss_full_precision)
                    throw std::logic_error("MOSS LoRA bake has no full-precision source");
                add(prepared.moss_full_precision->weights);
                satisfied_by_master.emplace(&prepared.moss_full_precision->weights, moss_dit_plan->key);
                for (const auto& [lora, strength] : prepared.moss_full_precision->loras) {
                    add(lora);
                    satisfied_by_master.emplace(&lora, moss_dit_plan->key);
                }
                // A stack: its baked master from the host pool (quoted as nothing,
                // held), else read from the disk store, else merged by the DiT
                // stage on its card -- for which the clean master and the factors
                // are prepared here and the baked master's host RAM funded. A
                // master the pool holds is quoted as nothing (held); otherwise the
                // quote covers the costliest: the factors and the baked master. (A
                // stored file still quotes the factors: it can be refused as it is
                // read, and the merge then needs them.)
                moss_lora_plan = *moss_dit_plan->bake;
                const auto master = moss_dit_plan->key;
                const auto lora = *moss_lora_plan;
                const auto held_or = [master](std::size_t destination, std::size_t peak) {
                    return [master, destination, peak] {
                        ModelSource::PreparationOutput::Quote quote{destination, peak, {}, {}};
                        if (auto held = ModelCache::system().pool_for(ModelType::of(master.ref)).get(master)) {
                            quote = {};
                            quote.holds.push_back(std::move(held));
                        }
                        return quote;
                    };
                };
                outputs.push_back({moss_dit_plan->clean_key, 0, 0});
                outputs.push_back({lora.key, lora.destination_bytes, lora.peak_bytes,
                                   held_or(lora.destination_bytes, lora.peak_bytes)});
                outputs.push_back({master, moss_dit_plan->destination_bytes, moss_dit_plan->peak_bytes,
                                   held_or(moss_dit_plan->destination_bytes, moss_dit_plan->peak_bytes)});
            } else {
                outputs.push_back({moss_dit_plan->key, moss_dit_plan->destination_bytes, moss_dit_plan->peak_bytes});
                moss_lora_plan = plan_moss_dit_lora(prepared);
                outputs.push_back({moss_lora_plan->key, moss_lora_plan->destination_bytes, moss_lora_plan->peak_bytes});
            }
        }
    }
    if (ltx_text_plan) {
        if (prepared.family != ModelFamily::LTX ||
            std::find(components.begin(), components.end(), ModelSubkind::LtxGemma) == components.end())
            throw std::logic_error("LTX prompt gather has no matching source preparation stage");
        outputs.push_back({ltx_text_plan->key, ltx_text_plan->destination_bytes, ltx_text_plan->destination_bytes});
    }
    if (additional) {
        if (!additional->publish) throw std::logic_error("derived host preparation has no publisher");
        outputs.push_back(additional->output);
    }
    std::vector<ModelSource::PreparationRequest> source_requests;
    for (const auto* source : sources) {
        SafetensorsFile::TensorPreparations conversions;
        for (const auto& key : source->keys()) {
            if (!source->includes_tensor(key)) continue;
            const auto entry = source->get(key);
            if (!entry) throw std::logic_error("prepared source lost a header entry");
            const auto dtype = safetensors_dtype_to_torch(entry->dtype);
            if (prepared.family == ModelFamily::MinimaxH3 && source == &prepared.bundle.h3_adaln_curve_grid) {
                // The adaLN curve grid is read at FP32 by both the planner and
                // the loader (materialize_ready(kFloat32)). Mapped as DiT
                // weights it was prepared at bf16, and every H3 job carrying
                // a LoRA failed planning with "tensor conversion was not
                // prepared before execution: ...h3_silu_temb_grid...".
                conversions.emplace_back(key, torch::kFloat32);
            } else if (prepared.family == ModelFamily::MinimaxH3) {
                const auto component = source == &prepared.bundle.text_encoder ? ModelSubkind::H3Text :
                    source == &prepared.bundle.vae ? ModelSubkind::H3VideoVae :
                    source == &prepared.bundle.audio_vae ? ModelSubkind::H3AudioVae : ModelSubkind::H3Dit;
                conversions.emplace_back(key, h3_prepared_tensor_dtype(key, dtype, component, torch::kBFloat16));
            }
            if (source == &prepared.bundle.text_encoder &&
                (prepared.family == ModelFamily::ZImage || prepared.family == ModelFamily::Flux2 ||
                 prepared.family == ModelFamily::Anima))
                conversions.emplace_back(key,
                    qwen_host_tensor_dtype(source->header(), key, family_dtype));
            if (source == &prepared.bundle.primary) {
                if (prepared.family == ModelFamily::ZImage || prepared.family == ModelFamily::Flux2)
                    conversions.emplace_back(key, torch::kBFloat16);
                else if (prepared.family == ModelFamily::MinimaxH3 && h3_host_fp32_weight(key, dtype))
                    conversions.emplace_back(key, torch::kFloat32);
                else if (prepared.family == ModelFamily::Anima && c10::isFloatingType(dtype))
                    conversions.emplace_back(key, family_dtype);
            }
            if (prepared.family == ModelFamily::LTX &&
                (source == &prepared.bundle.primary || source == &prepared.bundle.text_encoder ||
                 source == &prepared.bundle.text_projection || source == &prepared.bundle.text_connectors))
                conversions.emplace_back(key,
                    ltx_host_tensor_dtype(source->header(), key, torch::kBFloat16));
            if (source == &prepared.bundle.vae &&
                (prepared.family == ModelFamily::ZImage || prepared.family == ModelFamily::Flux2 ||
                 prepared.family == ModelFamily::Anima) && c10::isFloatingType(dtype))
                conversions.emplace_back(key, torch::kFloat32);
            if (prepared.family == ModelFamily::Moss) {
                const auto wanted = moss_host_tensor_dtype(prepared, *source, key, dtype);
                if (wanted != dtype) conversions.emplace_back(key, wanted);
            }
            if (source == &prepared.bundle.vae && prepared.family == ModelFamily::LTX &&
                c10::isFloatingType(dtype))
                conversions.emplace_back(key,
                    key == "per_channel_statistics.mean-of-means" ||
                    key == "per_channel_statistics.std-of-means" ? torch::kFloat32 : torch::kBFloat16);
        }
        std::optional<ContentKey> satisfied_by;
        if (dit_plan && source == &prepared.bundle.primary) satisfied_by = dit_plan->key;
        if (const auto found = satisfied_by_master.find(source); found != satisfied_by_master.end())
            satisfied_by = found->second;
        source_requests.push_back({*source, std::move(conversions), std::move(satisfied_by)});
    }
    auto source_owners = ModelSource::prepare_batch(source_requests,
        ModelRef{prepared.family, ModelSubkind::Unknown, prepared.label}, &storage->can_admit_additional,
        outputs, [&] {
            if (text_plan) {
                auto factors = prepare_anima_text_lora(prepared, family_dtype, *text_plan);
                storage->prepared_inputs.push_back(factors);
                prepared.text_lora_factors->publish(factors);
            }
            if (dit_plan) {
                auto weights = prepare_anima_dit_weights(prepared, family_dtype, *dit_plan);
                storage->owners.push_back(weights);
                prepared.anima_dit_weights->publish(weights);
            }
            if (moss_text_plan) {
                auto weights = prepare_moss_text_weights(prepared, *moss_text_plan);
                storage->owners.push_back(weights);
                prepared.moss_text_weights->publish(weights);
            }
            if (moss_dit_plan && moss_dit_plan->bake) {
                auto baked = find_moss_baked_dit(prepared, *moss_dit_plan);
                if (!baked) baked = load_moss_baked_dit(prepared, *moss_dit_plan);
                if (baked) {
                    storage->owners.push_back(baked);
                    prepared.moss_dit_weights->publish(baked);
                } else {
                    // Merged by the DiT stage on its card: it runs the clean master
                    // with the stack's factors (as the run-time path would) and
                    // pulls the merged modules back into the RAM funded here.
                    auto clean = prepare_moss_dit_weights(prepared);
                    auto factors = prepare_moss_dit_lora(prepared, *moss_lora_plan);
                    storage->owners.push_back(clean);
                    storage->prepared_inputs.push_back(factors);
                    auto pending = std::make_shared<MossPendingBake>();
                    pending->plan = *moss_dit_plan;
                    pending->full = read_moss_full_precision(prepared);
                    auto& pool = ModelCache::system().pool_for(ModelType::of(moss_dit_plan->key.ref));
                    pending->fund = std::make_shared<ModelPool::HostReservation>(
                        pool.reserve_host(moss_dit_plan->destination_bytes, &moss_dit_plan->key));
                    prepared.moss_bake->set(std::move(pending));
                    prepared.moss_dit_weights->publish(clean);
                    prepared.dit_lora_factors->publish(factors);
                }
            } else if (moss_dit_plan) {
                auto weights = prepare_moss_dit_weights(prepared);
                storage->owners.push_back(weights);
                prepared.moss_dit_weights->publish(weights);
                auto factors = prepare_moss_dit_lora(prepared, *moss_lora_plan);
                storage->prepared_inputs.push_back(factors);
                prepared.dit_lora_factors->publish(factors);
            }
            if (ltx_text_plan)
                storage->prepared_inputs.push_back(prepare_ltx_text(prepared.bundle.text_encoder, *ltx_text_plan));
            if (additional) additional->publish(*storage);
        });
    storage->owners.insert(storage->owners.end(), std::make_move_iterator(source_owners.begin()),
                           std::make_move_iterator(source_owners.end()));
    return storage;
}

void Dispatcher::apply_generate_defaults(GenerateParams& req) const {
    // Resolve each sentinel independently. Planning with an unresolved branch
    // used to replay branch zero while execution selected the INI default,
    // producing an incompatible workspace and operator plan.
    if (req.cache_interval <= 0) req.cache_interval = config_.defaults.cache_interval;
    if (req.cache_branch_id < 0) req.cache_branch_id = config_.defaults.cache_branch_id;
    req.cache_branch_id = std::clamp(req.cache_branch_id, 0, 2);
    if (req.hires_cache_interval <= 0)
        req.hires_cache_interval = config_.defaults.hires_cache_interval;
}

Pipeline* Dispatcher::prepare_pipeline_for_generate(int worker_index,
                                                    GenerateParams& req) {
    if (worker_index < 0 || worker_index >= static_cast<int>(workers_.size()))
        throw std::out_of_range("prepare_pipeline_for_generate: worker_index out of range");
    auto* w = workers_[worker_index].get();
    PreparedGenerateHost prepared;
    if (req.prepared_sdxl) {
        const auto sdxl = req.prepared_sdxl->snapshot();
        if (!sdxl || !sdxl->metadata_ready ||
            (!sdxl->baked && !sdxl->stack.empty()))
            throw std::logic_error("SDXL GPU execution preceded CPU preparation");
        if (sdxl->request_sig != lora_request_identity(req.loras))
            throw std::logic_error("SDXL request changed after host preparation");
        prepared.family = ModelFamily::SDXL;
        prepared.label = sdxl->label;
        prepared.bundle.vae = sdxl->verified_vae_source;
        prepared.bundle.sdxl_ckpt = sdxl->checkpoint;
        prepared.bundle.sdxl_prepared = sdxl;
        req.resolved_loras = sdxl->baked ? decltype(req.resolved_loras){} : sdxl->stack;
    } else {
        if (!req.prepared_host || req.prepared_host->attempt_id != stage_load_attempt_id())
            throw std::logic_error("GPU execution preceded its attempt's host preparation");
        if (req.prepared_host->request_signature != lora_request_identity(req.loras))
            throw std::logic_error("request changed after host preparation");
        prepared = *req.prepared_host;
        req.resolved_loras = prepared.loras;
    }
    const auto cudnn_ws_bytes = static_cast<std::size_t>(
        w->gpu.cudnn_workspace_mib.value_or(config_.defaults.cudnn_workspace_mib)) * 1024ULL * 1024ULL;
    Pipeline* pipe = ensure_pipeline(w, prepared.family, prepared.label,
        config_.inference_dtype, bpe_.get(), qwen_tok_.get(), t5_tok_.get(),
        cudnn_ws_bytes, config_.sdxl_baked_evict_priority);
    pipe->set_bundle(std::move(prepared.bundle));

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
    apply_generate_defaults(req);

    return pipe;
}

// The four model groups the ModelRegistry does not index. Each is discovered
// from its own cache or directory, which is why model_groups_for() cannot
// build them and why they expanded to nothing until this existed.
ModelGroups Dispatcher::non_registry_model_groups() const {
    ModelGroups out;
    auto fill = [&](ModelGroup group, const std::vector<std::string>& names) {
        for (const auto& n : names) out[group].insert(n);
    };
    fill(kGroupUpscalers,  global_upscaler_cache().available_names());
    fill(kGroupTaggers,    global_tagger_cache().available_names());
    fill(kGroupBgRemovers, global_bgremover_cache().available_names());
    fill(kGroupEmbedders,  global_embedder_cache().available_names());
    // (apart from the vision towers: "embedders" means one, to the bot and to
    // the embed capability's gating, and an image is never sent to a text model)
    fill(kGroupTextEmbedders, global_text_embedder_cache().available_names());
    // MOSS-Image, under the names it is offered by: a card's `allow_models` or
    // `deny_models = moss_checkpoints` named a group that did not exist (the
    // advertisement listed it; this function did not), so it expanded to
    // nothing. Here and not in model_groups_for because the 8-step variant's
    // name comes from the [moss] settings, which that function does not read.
    if (registry_) {
        for (const auto& e : registry_->list_checkpoints_of_kind(ModelKind::MossDiT))
            fill(ModelGroup::checkpoints_of(ModelFamily::Moss), moss_offered_names(e.name, e.path));
    }

    std::error_code ec;
    // Standalone override VAEs: .safetensors stems under [dirs] vaes, which is
    // exactly the namespace `?vae=<stem>` and the [vae] family defaults resolve in.
    if (!config_.vaes_dir.empty()
        && std::filesystem::is_directory(config_.vaes_dir, ec)) {
        for (const auto& de : std::filesystem::directory_iterator(config_.vaes_dir, ec)) {
            if (!de.is_regular_file(ec) && !de.is_symlink(ec)) continue;
            if (de.path().extension() != ".safetensors") continue;
            out[kGroupStandaloneVaes].insert(de.path().stem().string());
        }
    }
    return out;
}

void Dispatcher::finalize_model_gates(bool warn) {
    if (!registry_) return;
    // The catalog listing is built ONCE and before any lane lock. Built per
    // lane under that lane's exclusive gpu_mu, it copied every LoRA entry nine
    // times on maltose (37k files) and held placement off for ~3.5 s on every
    // hash drain -- a burst of on-demand LoRA deliveries chained those into
    // 10-20 s stalls with every card idle.
    const auto groups = model_gate_groups(*registry_, non_registry_model_groups());
    for (auto& w : workers_) {
        if (!w) continue;
        // EXCLUSIVE: this no longer runs only at startup. It is re-run whenever
        // the registry settles, which is concurrent with every reader that takes
        // gpu_mu shared (gpu_config, the capability advertisement, placement).
        std::unique_lock lk(w->gpu_mu);
        // Split lanes each hold their own GpuConfig copy, so expand per lane.
        apply_gpu_model_gates(w->gpu, *registry_, groups, warn);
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

void Dispatcher::reload_gpu_policy(const foxburrow::Config& config) {
    if (!registry_) throw std::logic_error("GPU policy reload preceded model registry");
    std::unordered_map<std::string, GpuConfig> by_uuid;
    for (const auto& gpu : config.gpus) {
        if (!gpu.enabled) continue;
        if (!by_uuid.emplace(gpu.uuid, gpu).second)
            throw std::runtime_error("duplicate enabled GPU section during policy reload: " + gpu.uuid);
    }

    const auto groups = model_gate_groups(*registry_, non_registry_model_groups());
    for (auto& [uuid, gpu] : by_uuid)
        apply_gpu_model_gates(gpu, *registry_, groups, true);

    // Validate the complete replacement before changing any live worker.
    for (const auto& worker : workers_) {
        std::shared_lock lk(worker->gpu_mu);
        if (!by_uuid.contains(worker->gpu.uuid))
            throw std::runtime_error("GPU policy reload cannot disable or remove live card "
                                     + worker->gpu.uuid);
    }

    // Native sessions are retained and measured at boot. A policy edit may
    // reduce concurrency or restore it within that capacity; increasing it or
    // enabling a previously non-video card requires a new boot measurement.
    if (nvenc_available()) {
        std::set<int> checked_cards;
        for (const auto& worker : workers_) {
            std::shared_lock lock(worker->gpu_mu);
            const int device = worker->device.index();
            if (!checked_cards.insert(device).second) continue;
            const auto& replacement = by_uuid.at(worker->gpu.uuid);
            const auto& card = Gpus::instance().card(device);
            int required = gpu_allows_op(replacement, "h3_encode_video")
                || gpu_allows_op(replacement, "ltx_encode_video")
                ? static_cast<int>(card.lane_indices().size()) : 0;
            const auto caps = eff_max_parallel(replacement, config.defaults);
            if (const auto cap = caps.find("video"); cap != caps.end() && cap->second >= 0)
                required = std::min(required, cap->second);
            if (static_cast<std::size_t>(required) > video_encoder_session_capacity(device))
                throw std::runtime_error("GPU policy reload requires more initialized NVENC sessions on cuda:"
                    + std::to_string(device) + "; restart to prepare and account for the new video concurrency");
        }
    }

    // Keep claim admission closed from the accepted-job preflight through the
    // replacement. Otherwise a claim can enter under the old policy after the
    // scan and become the one job the new policy strands.
    auto admission = WorkQueue::instance().acquire_admission();
    (void)admission;

    // Accepted ownership must remain executable across a live policy change.
    // A deny_stages/engine/model edit previously took effect immediately and
    // could remove the final legal lane for a later DAG stage after claim_ok;
    // the job then sat accepted until the stall watchdog failed it. Preflight
    // the complete replacement before mutating any worker. Running stages have
    // already crossed their gate, while every unfinished GPU stage must retain
    // at least one permitted destination (or its one explicitly pinned lane).
    auto replacement_allows = [](const GpuConfig& gpu, const Stage& stage,
                                 const Gpu& card) {
        if (!gpu_allows_op(gpu, stage.op_tag())) return false;
        for (const auto& key : stage.keep_set(card))
            if (!key.ref.label.empty() && !gpu_allows_model(gpu, key.ref.label)) return false;
        const auto& model = stage.model_ref();
        return model.label.empty() || gpu_allows_model(gpu, model.label);
    };
    for (const auto& job : WorkQueue::instance().list_jobs()) {
        if (!job) continue;
        const auto state = job->state();
        if (state == JobState::Done || state == JobState::Failed
            || state == JobState::Cancelled) continue;
        for (const auto& stage : WorkQueue::instance().stages_of(job->id())) {
            if (!stage || stage->role() == StageRole::Prep) continue;
            const auto stage_state = stage->state();
            if (stage_state == StageState::Running || stage_state == StageState::Done
                || stage_state == StageState::Failed || stage_state == StageState::Cancelled)
                continue;
            bool permitted = false;
            for (const auto& worker : workers_) {
                if (const auto pin = job->pinned_gpu(); pin && *pin != worker->index) continue;
                std::string uuid;
                {
                    std::shared_lock lk(worker->gpu_mu);
                    uuid = worker->gpu.uuid;
                }
                if (replacement_allows(by_uuid.at(uuid), *stage,
                        Gpus::instance().lane(worker->index).card())) {
                    permitted = true;
                    break;
                }
            }
            if (!permitted) {
                throw std::runtime_error(
                    "GPU policy reload would strand accepted job " + job->id()
                    + " at stage " + stage->id());
            }
        }
    }

    std::set<int> configured_cards;
    for (auto& worker : workers_) {
        std::string uuid;
        {
            std::shared_lock lk(worker->gpu_mu);
            uuid = worker->gpu.uuid;
        }
        GpuConfig replacement = by_uuid.at(uuid);
        {
            std::unique_lock lk(worker->gpu_mu);
            worker->gpu = std::move(replacement);
        }
        const int device = worker->device.index();
        if (configured_cards.insert(device).second)
            Gpus::instance().card(device).set_max_parallel(
                eff_max_parallel(by_uuid.at(uuid), config.defaults));
    }
    fire_status_dirty();
}

torch::Device Dispatcher::worker_device(int worker_index) const {
    if (worker_index < 0 || worker_index >= static_cast<int>(workers_.size())) {
        throw std::out_of_range("Dispatcher::worker_device: index out of range");
    }
    return workers_[worker_index]->device;
}

// THE BURROW'S TAGGERS, as they are now. EVERY count and advert of tagging
// goes through this, so what the bot is told is what a tag job would find: a
// tagger is a tagging card whose tagger is loaded (Gpu::tagger_ready), on a
// healthy card whose GPU section still permits the op and the model. Busy or
// not makes no difference: tag jobs queue on it.
std::vector<Dispatcher::TaggerStatus> Dispatcher::taggers() const {
    std::vector<TaggerStatus> out;
    if (!Gpus::initialised()) return out;
    for (auto* lane : Gpus::instance().tagger_lanes()) {
        const auto& card = lane->card();
        TaggerStatus status;
        status.gpu = lane->index();
        status.cuda = card.cuda_index();
        status.model = card.tagger_model();
        status.queued = card.tag_jobs();
        status.beside = card.active_stage_count();
        bool permitted = false;
        if (status.gpu >= 0 && static_cast<std::size_t>(status.gpu) < workers_.size()) {
            const auto& w = workers_[static_cast<std::size_t>(status.gpu)];
            if (w->health.load(std::memory_order_relaxed) != Worker::Health::Quarantined
                && !w->warming_up.load(std::memory_order_relaxed)) {
                std::shared_lock lock(w->gpu_mu);
                permitted = gpu_allows_op(w->gpu, "tag") && gpu_allows_model(w->gpu, status.model);
            }
        }
        status.ready = permitted && card.tagger_ready() && !card.defragging();
        out.push_back(std::move(status));
    }
    return out;
}

bool Dispatcher::tagger_ready_on(int cuda_index) const {
    for (const auto& tagger : taggers())
        if (tagger.cuda == cuda_index) return tagger.ready;
    return false;
}

bool Dispatcher::tagger_model_available(const std::string& model) const {
    for (const auto& tagger : taggers())
        if (tagger.ready && (model.empty() || tagger.model == model)) return true;
    return false;
}

bool Dispatcher::tagging_available() const {
    return tagger_model_available({});
}

std::size_t Dispatcher::max_concurrent(TrafficKind kind) const {
    if (kind == TrafficKind::Tag) {
        // (taggers with nothing on them: telemetry. Capacity is total_for_kind:
        // a busy tagger still takes the next tag job.)
        std::size_t idle = 0;
        for (const auto& tagger : taggers())
            if (tagger.ready && tagger.queued == 0) ++idle;
        return idle;
    }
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
        if (w->index >= 0 && static_cast<std::size_t>(w->index) < Gpus::instance().lane_count()) {
            const auto& g = Gpus::instance().lane(w->index);
            if (g.busy_status() == Gpu::Busy::Busy) continue;
            if (g.pending_work() > 0) continue;
        }
        const auto& caps = w->gpu.capabilities_derived;
        switch (kind) {
            case TrafficKind::Generate: if (has_main_lane_generate_family(caps)) ++n; break;
            case TrafficKind::Upscale:  if (caps.count(kCapUpscale)) ++n; break;
            case TrafficKind::Bgremove: if (caps.count(kCapBgRemove)) ++n; break;
            case TrafficKind::Embed:    if (caps.count(kCapEmbed)) ++n; break;
            case TrafficKind::Tag:      break;   // counted above, by its taggers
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
// capabilities (tag/upscale/bgremove) have no such stage; for those the
// capability itself is the honest answer and the count is unchanged.
//
// EVERY capability-counting path must apply this. There are three
// (total_for_capability, max_concurrent_for_capability, lane_overprovision_budget)
// and fixing only some of them is how /status came to advertise ltx=2 while the
// WS welcome correctly said ltx=1.
// The capability -> defining-stage map now lives in FamilyRegistry, beside the
// rest of that family's facts, so adding a family cannot silently miss it here.
const char* family_defining_stage(Capability cap) {
    const auto* t = FamilyRegistry::instance().find_by_capability(cap);
    return t ? t->defining_stage : nullptr;
}
}  // namespace

bool Dispatcher::capability_enabled_anywhere(Capability cap) const {
    if (cap == kCapTag || cap == kCapTags) return tagging_available();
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
    static CapabilitySet said;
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
                + " caps={" + to_wire_list(w->gpu.capabilities_derived) + "}";
    }
    spdlog::warn("capability '{}' is enabled on NO worker ({} worker(s)):{}",
                 to_wire(cap), workers_.size(), detail);
    return false;
}

std::size_t Dispatcher::max_concurrent_for_capability(Capability cap) const {
    if (cap == kCapTag || cap == kCapTags) return max_concurrent(TrafficKind::Tag);
    return max_concurrent_for_capability(cap, slot_openings());
}

std::size_t Dispatcher::max_concurrent_for_capability(
    Capability cap, const std::map<int, Opening>& openings) const {
    if (cap == kCapTag || cap == kCapTags) return max_concurrent(TrafficKind::Tag);

    // Project the authoritative per-card admission promises. This keeps the
    // legacy scalar field aligned with slots_v2 when durable reservations,
    // family/group caps, queued-video drain or accepted-unplaced work removes
    // an opening. Reimplementing any of those gates here caused the historical
    // /status-versus-welcome capacity divergence. A caller that also emits
    // slots_v2 passes that SAME evaluation, so the two views cannot differ
    // within one frame.
    std::size_t n = 0;
    for (const auto& [device, opening] : openings) {
        (void)device;
        if (std::find(opening.caps.begin(), opening.caps.end(), cap)
            != opening.caps.end())
            n += std::min(opening.lanes_free, opening.cap_free.at(cap));
    }
    return n;
}

// (Dispatcher::unet_resident_anywhere was removed here: its only caller was the
// HTTP submit path's resident/cold lane gate, which the pull/claim redesign deleted.
// It walked every healthy card's GpuLedger snapshot on each submit and the result
// was discarded. lane_overprovision_budget below is unaffected — the /capacity JSON
// passes its `resident` flag as a literal to report ovp_resident/ovp_cold.)

std::size_t Dispatcher::lane_overprovision_budget(Capability cap,
                                                  bool resident) const {
    // main_lane is the ONE honest single-GPU-pool lane the bot's dispatch ceiling gates on (every
    // (family_defining_stage is defined just above this function.)
    // per-capability lane is backed by the SAME physical cards, so summing per-card budgets across them
    // over-provisions Nx). Its overprovision is therefore a FLAT per-burrow buffer from the INI
    // ([scheduler] overprovision_slots, default 2) — NOT the per-card sum below. Resident jobs may burst
    // up to this buffer to hide the dispatch RTT; cold jobs get 0 so a cold checkpoint is never queued
    // behind a multi-second PCIe reload (the no-thrash eviction contract).
    if (cap == kLaneMain) {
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
        const bool capable = (cap == kLaneMain)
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

std::size_t Dispatcher::lane_queued(Capability cap) const {
    // The admitted-but-not-yet-placed backlog for this lane -- the overcommit
    // HOLDING AREA the Y gate compares against the lane's overprovision budget.
    // Over-provisioned jobs wait in the WorkQueue pre-placement, NOT in the
    // GpuRunner inbox, so pending_work would read ~0 and miss them.
    //
    // Counted from the WorkQueue's live job map, which cannot drift and needs
    // no hook anyone can forget to call.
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

std::size_t Dispatcher::total_for_kind(TrafficKind kind) const {
    if (kind == TrafficKind::Tag) {
        // One per tagging card with its tagger loaded, whatever the number of
        // scheduler slots on the card: a card has one tagger.
        std::size_t ready = 0;
        for (const auto& tagger : taggers())
            if (tagger.ready) ++ready;
        return ready;
    }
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
        switch (kind) {
            case TrafficKind::Generate: if (has_main_lane_generate_family(caps)) ++n; break;
            case TrafficKind::Upscale:  if (caps.count(kCapUpscale)) ++n; break;
            case TrafficKind::Bgremove: if (caps.count(kCapBgRemove)) ++n; break;
            case TrafficKind::Embed:    if (caps.count(kCapEmbed)) ++n; break;
            case TrafficKind::Tag:      break;   // counted above, by its taggers
        }
    }
    return n;
}

bool Dispatcher::held_by_training(Capability cap, const std::string& model,
                                  std::optional<int> pin) const {
    const char* defining = family_defining_stage(cap);
    bool training = false;
    for (const auto& w : workers_) {
        // (The cards total_for_capability counts, and those it leaves out for
        // a moment only: a card that is warming up or being defragmented is
        // not training, and work for it is not refused for thirty seconds.)
        if (w->health.load(std::memory_order_relaxed) == Worker::Health::Quarantined) continue;
        if (w->index < 0 || static_cast<std::size_t>(w->index) >= Gpus::instance().lane_count()) continue;
        if (pin && *pin != w->index) continue;
        const auto& card = Gpus::instance().lane(w->index).card();
        if (card.power_status() != Gpu::Power::Online) continue;
        {
            std::shared_lock lk(w->gpu_mu);
            if (!w->gpu.capabilities_derived.count(cap)) continue;
            if (defining && !gpu_allows_op(w->gpu, defining)) continue;
            if (!model.empty() && !gpu_allows_model(w->gpu, model)) continue;
        }
        if (card.training_owner().empty()) return false;   // a card that could run it is free
        training = true;
    }
    return training;
}

std::size_t Dispatcher::total_for_capability(Capability cap,
                                             bool subtract_running) const {
    if (cap == kCapTag || cap == kCapTags)
        return subtract_running ? max_concurrent(TrafficKind::Tag) : total_for_kind(TrafficKind::Tag);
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
        fam_key = std::string(to_wire(cap));   // standalone kinds (upscale/bgremove/tag): their word IS the key

    std::size_t n = 0;
    for (const auto& [dev, lanes] : per_card) {
        std::size_t allowed = lanes;
        // dev is a CUDA ORDINAL (w->device.index()), so index the CARD table,
        // not the lane table: on a split-lane card lane(dev) is a different card.
        if (dev >= 0 && dev < static_cast<int>(Gpus::instance().card_count())) {
            auto& card = Gpus::instance().card(dev);
            const auto advertised_family = family_from_string(fam_key);
            if (subtract_running && family_has_pipeline(advertised_family)
                && !card.accepts_job_family(advertised_family))
                allowed = 0;
            const int lim = card.max_parallel_for(fam_key);
            // <0 = uncapped (no entry); 0 = disabled here. Never raise the count
            // above the lanes that actually exist, nor above a refusal just made.
            if (lim >= 0) allowed = std::min<std::size_t>(allowed, static_cast<std::size_t>(lim));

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
                const std::size_t running = card.family_active_jobs(fam_key);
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
                            vrunning += card.family_active_jobs(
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

void Dispatcher::set_demand(const std::map<ModelFamily, int>& depths) {
    std::lock_guard<std::mutex> lk(demand_mu_);
    demand_depths_ = depths;
    demand_at_ = std::chrono::steady_clock::now();
}

int Dispatcher::demand_for(ModelFamily family) const {
    int depth = 0;
    {
        std::lock_guard<std::mutex> lk(demand_mu_);
        if (std::chrono::steady_clock::now() - demand_at_ <= std::chrono::seconds(5)) {
            // fresh — a disconnected bot must not pin a drain
            auto it = demand_depths_.find(family);
            if (it != demand_depths_.end()) depth = it->second;
        }
    }
    return depth;
}

std::vector<Dispatcher::SlotGroup> Dispatcher::slot_groups() const {
    return aggregate_slot_groups(slot_openings());
}

std::vector<Dispatcher::SlotGroup>
Dispatcher::aggregate_slot_groups(const std::map<int, Opening>& openings) {
    // The per-card openings, aggregated by identical cap-set. Cards whose
    // opening honours nothing (full for every family, or drained) are absent
    // from the groups but present in slot_openings() for the readiness advert.
    // (a vector of capabilities compares by their words, in order: the groups
    // come out in the order the vectors of strings they replace did)
    std::map<std::vector<Capability>, std::size_t> agg;   // caps-set → count
    for (const auto& [dev, op] : openings) {
        if (op.caps.empty() || op.lanes_free == 0) continue;
        // Cap families share physical openings; they are not additive pools.
        // Put single-seat alternatives (including H3/LTX) on the same seat.
        for (std::size_t seat = 0; seat < op.lanes_free; ++seat) {
            std::vector<Capability> caps;
            for (const auto& cap : op.caps) {
                const auto limit = op.cap_free.find(cap);
                if (limit != op.cap_free.end() && seat < limit->second)
                    caps.push_back(cap);
            }
            if (!caps.empty()) ++agg[caps];
        }
    }
    std::vector<SlotGroup> out;
    out.reserve(agg.size());
    for (auto& [caps, count] : agg)
        out.push_back(SlotGroup{count, caps});
    return out;
}

std::map<int, Dispatcher::Opening> Dispatcher::slot_openings() const {
    std::map<int, Opening> out;
    std::map<int, CapabilitySet> capabilities;
    // A training job that has been accepted and has no card yet will take one
    // on the scheduler's next pass: until it has, no card says it is open for
    // another.
    bool training_unseated = false;
    for (const auto& job : WorkQueue::instance().list_jobs()) {
        if (!job || job->kind() != JobKind::Train) continue;
        const auto state = job->state();
        if (state == JobState::Done || state == JobState::Failed || state == JobState::Cancelled) continue;
        const auto key = job->id() + "@" + std::to_string(job->attempt_id());
        bool seated = false;
        for (auto* card : Gpus::instance().all()) seated = seated || card->training_owner() == key;
        training_unseated = training_unseated || !seated;
    }
    for (const auto& worker : workers_) {
        if (worker->warming_up.load(std::memory_order_acquire)
            || worker->health.load(std::memory_order_acquire) == Worker::Health::Quarantined)
            continue;
        const int device = worker->device.index();
        auto& card = Gpus::instance().card(device);
        if (card.power_status() != Gpu::Power::Online || card.defragging()) continue;
        ++out[device].lanes;
        std::shared_lock lk(worker->gpu_mu);
        // (the training opening: see Opening::train_caps)
        bool video = card.video_stages_active() || card.video_demanded();
        for (auto member : kVideoFamilies)
            video = video || card.family_active_jobs(std::string(family_to_string(member))) > 0;
        // (which video this card serves at all, busy or not: see Opening::video_caps)
        for (auto member : kVideoFamilies) {
            const auto capability = Capability::of(member);
            auto& served = out[device].video_caps;
            const char* defining = family_defining_stage(capability);
            if (worker->gpu.capabilities_derived.count(capability)
                && (!defining || gpu_allows_op(worker->gpu, defining))
                && std::find(served.begin(), served.end(), capability) == served.end())
                served.push_back(capability);
        }
        // (once per card: at its first lane)
        if (out[device].lanes == 1) {
            for (const ModelFamily member : kImageFamilies)
                if (card.drains_for_image_family(member))
                    out[device].drain_caps.push_back(member);
        }
        if (!training_unseated && !video && card.training_owner().empty()) {
            auto& opening = out[device];
            // (in this order, which is the order they are written in)
            for (const Capability capability : {Capability::train_of(ModelFamily::SDXL),
                                                Capability::train_of(ModelFamily::Anima)}) {
                if (!worker->gpu.capabilities_derived.count(capability)) continue;
                if (std::find(opening.train_caps.begin(), opening.train_caps.end(), capability)
                        != opening.train_caps.end()) continue;
                opening.train_caps.push_back(capability);
                if (opening.train_lane < 0) opening.train_lane = worker->index;
            }
        }
        for (const auto& capability : worker->gpu.capabilities_derived) {
            // TAG WORK HAS NO OPENING AMONG A CARD'S SCHEDULER SLOTS. These
            // openings are counted in free slots, and a tag job takes none:
            // it runs on the card's tagger, beside them. Listed here, tagging
            // read as unavailable whenever every slot of the card was busy,
            // which is the very thing that is not true of it. The taggers are
            // advertised on their own (tag_slots, slots["tag"], taggers).
            if (capability == kCapTag || capability == kCapTags) continue;
            const char* defining = family_defining_stage(capability);
            if (!defining || gpu_allows_op(worker->gpu, defining))
                capabilities[device].insert(capability);
        }
    }
    for (auto& [device, opening] : out) {
        auto& card = Gpus::instance().card(device);
        // A durable job reservation occupies one logical lane through every
        // gap in its DAG. Stage claims alone briefly fall to zero between text,
        // denoise and decode, and advertising those gaps as openings lets the
        // bot assign more work than the card can admit.
        const auto occupied = card.occupied_lane_count();
        opening.lanes_free = opening.lanes - std::min(opening.lanes, occupied);
        opening.headroom_bytes = card.stage_claim_headroom();
        if (!opening.lanes_free) continue;
        for (const auto& capability : capabilities[device]) {
            if (conditional_capabilities().count(capability)
                && !const_cast<Dispatcher*>(this)->capability_enabled_anywhere(capability)) continue;
            // (the key the card counts this work under: the family's word, or the
            // capability's own for work of no family)
            const auto* traits = FamilyRegistry::instance().find_by_capability(capability);
            const auto family_kind = traits ? traits->family : ModelFamily::Unknown;
            const std::string family = traits
                ? std::string(family_to_string(traits->family)) : std::string(to_wire(capability));
            if (family_kind != ModelFamily::Unknown
                && !card.accepts_job_family(family_kind)) continue;
            const auto limit = card.max_parallel_for(family);
            if (limit >= 0 && card.family_active_jobs(family) >= static_cast<std::size_t>(limit)) continue;
            if (family_is_video(family_kind)) {
                const auto group_limit = card.max_parallel_for("video");
                std::size_t active = 0;
                for (auto member : kVideoFamilies)
                    active += card.family_active_jobs(std::string(family_to_string(member)));
                if (group_limit >= 0 && active >= static_cast<std::size_t>(group_limit)) continue;
            }
            // A capability opening is not a guessed whole-job byte promise.
            // Exact stage geometry and components are committed at dispatch.
            opening.caps.push_back(capability);
            auto free = opening.lanes_free;
            if (limit >= 0)
                free = std::min(free, static_cast<std::size_t>(limit)
                    - std::min(static_cast<std::size_t>(limit), card.family_active_jobs(family)));
            if (family_is_video(family_kind)) {
                const auto group_limit = card.max_parallel_for("video");
                std::size_t active = 0;
                for (auto member : kVideoFamilies)
                    active += card.family_active_jobs(std::string(family_to_string(member)));
                if (group_limit >= 0)
                    free = std::min(free, static_cast<std::size_t>(group_limit)
                        - std::min(static_cast<std::size_t>(group_limit), active));
            }
            opening.cap_free[capability] = free;
        }
    }

    // Queue demand ranks execution; it does not revoke idle capabilities.
    // Actual queued-video drains and durable job reservations are enforced by
    // accepts_job_family above. Filtering this snapshot by fleet demand hid
    // ready cards from the bot and could prevent the requested job arriving.

    // A card kept for a video's next stage (Gpu::set_video_awaited_by: a stream
    // verdict waiting for it, or a hold until the verdict) offers nothing: the
    // bot is shown exactly what the burrow's own admission keeps. Left in the
    // advert, the card was given to the next video, which then sat behind the
    // waiting stage on the burrow while its status said it was being made
    // (glucose 2026-12-08, H3 job 35243856 waited 50 s behind LTX job
    // 35243844's DiT). Before the unplaced jobs below take their openings, so
    // job order cannot leave a lane advertised on the wrong card.
    for (auto& [device, opening] : out) {
        if (!Gpus::instance().card(device).video_awaited()) continue;
        opening.lanes_free = 0;
        opening.caps.clear();
        opening.cap_free.clear();
        opening.train_caps.clear();
        opening.train_lane = -1;
    }

    // Reserve openings for accepted jobs that have not reached their first GPU
    // claim yet. Match each job to a card that can actually serve its family,
    // model and explicit pin; subtracting a fleet-wide scalar in CUDA order
    // could hide the 5080 opening for a 5090-only H3 job while still advertising
    // the 5090 to unrelated traffic.
    for (const auto& job : WorkQueue::instance().list_jobs()) {
        // (a tag or a text embed holds no slot: Job::counts_toward_main_lane)
        if (!job || !job->counts_toward_main_lane()) continue;
        const auto state = job->state();
        if (state == JobState::Done || state == JobState::Failed
            || state == JobState::Cancelled) continue;
        bool placed = false;
        for (auto* card : Gpus::instance().all()) {
            if (card->has_job_reservation(job->id(), job->attempt_id())) {
                placed = true;
                break;
            }
        }
        if (placed) continue;

        std::vector<Capability> job_caps;
        switch (job->kind()) {
            case JobKind::Generate:
                if (const auto* traits = FamilyRegistry::instance().find(
                        job->primary_model().family))
                    job_caps = traits->capabilities;
                break;
            case JobKind::Upscale:  job_caps = {kCapUpscale}; break;
            case JobKind::Bgremove: job_caps = {kCapBgRemove}; break;
            case JobKind::Embed:    job_caps = {kCapEmbed}; break;
            default: break;
        }
        if (job_caps.empty()) continue;

        std::optional<int> pinned_device;
        if (const auto pinned_lane = job->pinned_gpu()) {
            if (*pinned_lane < 0
                || *pinned_lane >= static_cast<int>(Gpus::instance().lane_count()))
                continue;
            pinned_device = Gpus::instance().lane(*pinned_lane).card().cuda_index();
        }
        // A video job drains its WHOLE card once it is placed (its whole-job
        // reservation): no lane of the card serves anything else until it
        // ends. Accepted and not placed yet, it takes its card from the advert
        // all the same, lanes and training opening alike, or the bot hands the
        // card's other lanes to image jobs that then wait out the video
        // (sucrose 2026-12-03: a MOSS job claimed 9 ms after an H3 job waited
        // 67 s of its 81 s). Its card is the one the scheduler drains for this
        // attempt (SchedulerDriver::video_cards) once it has one, else the
        // card that runs the kind with the fewest video kinds -- matched by
        // what the card may run (video_caps), since a card with an image job
        // on it lists no video in its open caps. A card held beside the drain
        // card is kept out too. (Before the scheduler's first tick for the
        // attempt, some milliseconds, the fallback may name another card than
        // the one it will drain: that window stays.)
        const bool video = family_is_video(job->primary_model().family);
        const auto serves = [&](const Opening& opening) {
            const auto& listed = video ? opening.video_caps : opening.caps;
            for (const auto& cap : job_caps)
                if (std::find(listed.begin(), listed.end(), cap) != listed.end()) return true;
            return false;
        };
        int best = -1;
        std::size_t best_generality = std::numeric_limits<std::size_t>::max();
        // (the card the scheduler drains for THIS attempt is its card, even
        // with every lane busy: then it has nothing to take, and no other card
        // is taken in its place)
        bool drained = false;
        if (video) {
            if (auto* driver = scheduler_driver_instance()) {
                const auto kept = driver->video_cards(job->id() + "@" + std::to_string(job->attempt_id()));
                // (a card kept for the video starts nothing new: neither the
                // drain card, busy or not, nor the one held beside it)
                for (const auto& card : {kept.drain, kept.held}) {
                    if (!card) continue;
                    const auto found = out.find(*card);
                    if (found == out.end()) continue;
                    found->second.train_caps.clear();
                    found->second.train_lane = -1;
                    if (card == kept.held && card != kept.drain) {
                        found->second.lanes_free = 0;
                        found->second.caps.clear();
                        found->second.cap_free.clear();
                    }
                }
                if (kept.drain) {
                    const auto found = out.find(*kept.drain);
                    drained = true;
                    best = found != out.end() && found->second.lanes_free
                        && (!pinned_device || *pinned_device == *kept.drain) ? *kept.drain : -1;
                }
            }
        }
        for (const auto& [device, opening] : out) {
            if (drained) break;
            if (!opening.lanes_free) continue;
            if (pinned_device && *pinned_device != device) continue;
            if (!serves(opening)) continue;
            bool model_match = false;
            for (const int lane : Gpus::instance().card(device).lane_indices())
                model_match = model_match || gpu_model_allowed(lane, job->primary_model().label);
            if (!model_match) continue;
            const auto generality = video ? opening.video_caps.size() : opening.caps.size();
            if (generality < best_generality) {
                best = device;
                best_generality = generality;
            }
        }
        if (best >= 0) {
            auto& opening = out[best];
            --opening.lanes_free;
            if (video) {
                opening.lanes_free = 0;
                opening.train_caps.clear();
                opening.train_lane = -1;
            }
            if (!opening.lanes_free) opening.caps.clear();
        }
    }
    return out;
}

std::size_t Dispatcher::max_concurrent_main_lane() const {
    // Emergency card recovery fences all new main-lane traffic until the
    // existing bounded preemption finishes.
    if (VideoPreemption::instance().any_armed()) return 0;

    // Main-lane live capacity is the sum of authoritative openings that can
    // honour at least one main-lane capability. slot_openings already applies
    // runner health, durable reservations, concurrent sibling claims,
    // family/group caps, drain demand and accepted-unplaced backpressure.
    std::size_t n = 0;
    for (const auto& group : slot_groups()) {
        const CapabilitySet caps(group.caps.begin(), group.caps.end());
        if (has_main_lane_capability(caps)) n += group.count;
    }
    return n;
}

CapabilitySet Dispatcher::capabilities_union() const {
    const bool tags_available = tagging_available();
    CapabilitySet out;
    for (const auto& w : workers_) {
        // Quarantined workers must not contribute to the cap union —
        // see [foxburrow Worker::Health] and parallel exclusion in
        // max_concurrent_*.
        if (w->health.load(std::memory_order_relaxed) == Worker::Health::Quarantined) continue;
        std::shared_lock lk(w->gpu_mu);
        for (const auto& c : w->gpu.capabilities_derived)
            if (c != kCapTag && c != kCapTags) out.insert(c);
    }
    // (tagging is the burrow's when one of its taggers is loaded, never
    // because a GPU section merely permits the op)
    if (tags_available) {
        out.insert(kCapTag);
        out.insert(kCapTags);
    }
    return out;
}

std::string Dispatcher::resolve_tagger_name(const std::string& requested) const {
    if (!requested.empty()) {
        if (!tagger_model_available(requested))
            throw std::invalid_argument("tagger is unavailable or forbidden on all GPUs: " + requested);
        return requested;
    }
    const auto names = global_tagger_cache().available_names();
    if (std::find(names.begin(), names.end(), "JTP-3") != names.end() &&
        tagger_model_available("JTP-3")) return "JTP-3";
    for (const auto& name : names)
        if (tagger_model_available(name)) return name;
    throw std::invalid_argument("no available tagger is permitted on an online GPU");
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
                                                    const char* op_tag, bool hires) {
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
    // The formula leaves out the UNet the denoise keeps resident, and says 8
    // megapixels of a 12 GB card whose exact plans stop near 4. Once the card's
    // exact figure has been worked out (pixel_ceiling.hpp), that bounds it.
    std::size_t ceiling = std::min<std::size_t>(px, kSdxlPixelCeiling);
    if (const auto exact = exact_pixel_ceiling(card.cuda_index(), ModelFamily::SDXL, hires, card.whole_vram()))
        ceiling = std::min(ceiling, exact);
    return ceiling;
}

// D14's replacement: the SAME budget formula, fed by the family's OWN
// registered coefficient and reserve — no family inherits SDXL's arithmetic —
// then raised to what the fleet's profiles have MEASURED as completable
// inside that same budget. The formula is the conservative floor for
// geometries reality hasn't visited; the measured term never lowers it, only
// lifts it where completed runs prove the coefficient shy.
std::size_t Dispatcher::worker_family_pixel_ceiling_locked(
    const Worker& w, const FamilyTraits& t, const char* op_tag, bool hires) {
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
        measured_feasible_pixels(fam.c_str(), budget);
    std::size_t ceiling = std::min<std::size_t>(std::max(formula_px, measured_px),
                                                kPixelCeiling);
    // (Bounded by the card's exact figure for the family once that has been
    // worked out, as worker_pixel_ceiling_locked is: the measured term above
    // can raise the formula, and neither knows what the family's exact plans
    // take.)
    if (const auto exact = exact_pixel_ceiling(card.cuda_index(), t.family, hires, card.whole_vram()))
        ceiling = std::min(ceiling, exact);
    // SDXL has one figure, not two: its rows are no more than the plain
    // ceiling the burrow's `generate` pair is made of (this function's
    // measured term can lift a row above it, and a bot that routes by the row
    // would then send what the pair had kept away).
    if (t.family == ModelFamily::SDXL)
        if (const auto plain = worker_pixel_ceiling_locked(w, "unet_sample", hires)) ceiling = std::min(ceiling, plain);
    return ceiling;
}

std::vector<std::pair<Capability, std::size_t>>
Dispatcher::worker_family_pixels(int worker_index) const {
    std::vector<std::pair<Capability, std::size_t>> out;
    if (worker_index < 0 || worker_index >= static_cast<int>(workers_.size()))
        return out;
    const auto& w = workers_[worker_index];
    if (w->warming_up.load()) return out;
    std::shared_lock lk(w->gpu_mu);
    for (const ModelFamily f : FamilyRegistry::instance().families()) {
        const FamilyTraits& t = FamilyRegistry::instance().get(f);
        if (t.gate_bpp <= 0.0) continue;
        // One row per capability the worker actually derives — the bot routes
        // by capability strings. The plain/_hires pair share the formula and
        // differ by the card's exact figures once those are worked out.
        for (const auto& cap : t.capabilities) {
            if (w->gpu.capabilities_derived.count(cap) == 0) continue;
            const std::size_t px =
                worker_family_pixel_ceiling_locked(*w, t, t.defining_stage, cap.use == CapabilityUse::Hires);
            if (px > 0) out.emplace_back(cap, px);
        }
    }
    return out;
}

std::vector<std::pair<Capability, std::size_t>> Dispatcher::capability_pixel_limits() const {
    std::map<Capability, std::size_t> most;
    for (int index = 0; index < static_cast<int>(workers_.size()); ++index)
        for (const auto& [capability, pixels] : worker_family_pixels(index)) {
            auto& best = most[capability];
            best = std::max(best, pixels);
        }
    return {most.begin(), most.end()};
}

Dispatcher::PixelLimits Dispatcher::pixel_limits() const
{
    // Returns the maximum across all workers that allow the op tag — i.e.
    // "any single card can fit a job up to N pixels".
    auto max_pixels_for_kind = [&](const char* op_tag, bool hires) -> std::size_t {
        std::size_t best = 0;
        for (const auto& w : workers_) {
            if (w->warming_up.load()) continue;
            std::shared_lock lk(w->gpu_mu);
            best = std::max(best, worker_pixel_ceiling_locked(*w, op_tag, hires));
        }
        return best;
    };

    PixelLimits out;
    out.generate_pixels       = max_pixels_for_kind("unet_sample", false);
    // The hires pass is the same UNet at the higher resolution, and by the
    // formula its limit is the first pass's. By the cards' exact plans it is
    // not: at one size the hires denoise plans well over twice the workspace
    // (maltose 2026-11-17: 2048x2048 hires is the most a 12 GB card places,
    // where a first pass of 8 megapixels still fits).
    out.generate_hires_pixels = max_pixels_for_kind("unet_sample", true);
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
    const bool tags_available = tagging_available();
    for (const auto& op : known_op_tags()) {
        // (the tag op is the burrow's when one of its taggers is loaded)
        if (op == "tag") {
            if (tags_available) ad.ops_available.insert(op);
            continue;
        }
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
    auto add_if_allowed = [&](ModelGroup group_name,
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
            add_if_allowed(ModelGroup::checkpoints_of(ModelFamily::SDXL), e.name);
        }
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::SD15Checkpoint)) {
            add_if_allowed(ModelGroup::checkpoints_of(ModelFamily::SD15), e.name);
        }
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::ZImageDiT)) {
            add_if_allowed(ModelGroup::components_of(ModelFamily::ZImage), e.name);
        }
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::ZImageVAE)) {
            add_if_allowed(ModelGroup::components_of(ModelFamily::ZImage), e.name);
        }
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::ZImageTextEncoder)) {
            add_if_allowed(ModelGroup::components_of(ModelFamily::ZImage), e.name);
        }
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::Flux2DiT)) {
            add_if_allowed(ModelGroup::components_of(ModelFamily::Flux2), e.name);
        }
        // The MOSS VAE lives in a moss dir; it is MOSS's, not a FLUX.2 component.
        std::vector<std::filesystem::path> moss_dirs;
        for (const auto& dir : config_.moss_dirs) {
            std::error_code dir_ec;
            auto canonical = std::filesystem::weakly_canonical(dir, dir_ec);
            if (!dir_ec && !canonical.empty()) moss_dirs.push_back(std::move(canonical));
        }
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::Flux2VAE)) {
            std::error_code ec;
            const auto parent = std::filesystem::weakly_canonical(e.path.parent_path(), ec);
            const bool moss_file = !ec && !parent.empty() &&
                std::find(moss_dirs.begin(), moss_dirs.end(), parent) != moss_dirs.end();
            if (!moss_file) add_if_allowed(ModelGroup::components_of(ModelFamily::Flux2), e.name);
        }
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::Flux2TextEncoder)) {
            add_if_allowed(ModelGroup::components_of(ModelFamily::Flux2), e.name);
        }
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::AnimaDiT)) {
            add_if_allowed(ModelGroup::components_of(ModelFamily::Anima), e.name);
        }
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::AnimaVAE)) {
            add_if_allowed(ModelGroup::components_of(ModelFamily::Anima), e.name);
        }
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::AnimaTextEncoder)) {
            add_if_allowed(ModelGroup::components_of(ModelFamily::Anima), e.name);
        }
        // MOSS-Image: its DiTs, and each one's 8-step distilled variant when
        // the distillation files are present. (Its FLUX.2 VAE classifies as a
        // Flux2VAE; the files of [dirs] moss are not offered as FLUX.2.)
        // The same decision as the inventory (moss_offered_steps): an unreadable
        // file is not offered, and a baked file has no run-time variant.
        for (const auto& e : registry_->list_checkpoints_of_kind(ModelKind::MossDiT)) {
            for (const auto& name : moss_offered_names(e.name, e.path))
                add_if_allowed(ModelGroup::checkpoints_of(ModelFamily::Moss), name);
        }
        // LTX-2.3. ltx_checkpoints holds ONLY the DiTs, because the bot names
        // its video model with FirstOrDefault() over a sorted set: a mixed bag
        // would hand it the Gemma text encoder as the thing to generate with.
        // This key existing at all is load-bearing: without it the bot has no
        // video model to name.
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::LtxDiT)) {
            add_if_allowed(ModelGroup::checkpoints_of(ModelFamily::LTX), e.name);
            add_if_allowed(ModelGroup::components_of(ModelFamily::LTX),  e.name);
        }
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::LtxTextEncoder)) {
            add_if_allowed(ModelGroup::components_of(ModelFamily::LTX), e.name);
        }
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::LtxTextProjection)) {
            add_if_allowed(ModelGroup::components_of(ModelFamily::LTX), e.name);
        }
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::LtxTAE)) {
            add_if_allowed(ModelGroup::components_of(ModelFamily::LTX), e.name);
        }
        // MiniMax-H3. Same DiT-only rule as LTX: the bot names ONE video model
        // per job with FirstOrDefault() over a SORTED set, so a mixed bag would
        // hand it the audio VAE.
        for (const auto& e : registry_->list_checkpoints_of_kind(ModelKind::H3DiT)) {
            add_if_allowed(ModelGroup::checkpoints_of(ModelFamily::MinimaxH3), e.name);
            add_if_allowed(ModelGroup::components_of(ModelFamily::MinimaxH3),  e.name);
        }
        for (auto k : {ModelKind::H3TextEncoder, ModelKind::H3VideoVAE,
                       ModelKind::H3AudioVAE}) {
            for (const auto& e : registry_->list_checkpoints_of_kind(k))
                add_if_allowed(ModelGroup::components_of(ModelFamily::MinimaxH3), e.name);
        }
        for (const auto& e : registry_->list_checkpoints_of_kind(
                ModelKind::LoRA)) {
            add_if_allowed(kGroupLoras, e.name);
        }
    }
    // Cache-discovered models — walk each global cache.
    try {
        for (const auto& n : global_upscaler_cache().available_names())
            add_if_allowed(kGroupUpscalers, n);
    } catch (...) {}
    try {
        // (per model, through the same availability the submit gate uses: a
        // tagger whose every card is withheld for training is not offered)
        for (const auto& n : global_tagger_cache().available_names())
            if (tagger_model_available(n)) add_if_allowed(kGroupTaggers, n);
    } catch (...) {}
    try {
        for (const auto& n : global_bgremover_cache().available_names())
            add_if_allowed(kGroupBgRemovers, n);
    } catch (...) {}
    try {
        for (const auto& n : global_embedder_cache().available_names())
            add_if_allowed(kGroupEmbedders, n);
    } catch (...) {}
    try {
        for (const auto& n : global_text_embedder_cache().available_names())
            add_if_allowed(kGroupTextEmbedders, n);
    } catch (...) {}
    // VLMs and standalone VAEs don't have an enumerable cache today;
    // they're config-resolved per request. Leave those groups empty
    // for now — the bot uses a request-time probe to confirm.

    // Job-kind derivation: every op a job needs must be in
    // ops_available, AND a matching model family must be present.
    const auto have_op = [&](const char* o) {
        return ad.ops_available.count(o) > 0;
    };
    // Whether the burrow lists any model under a group. (It also puts the group
    // in the advertisement, empty when it has none: the groups asked here are
    // the ones every burrow's models_available names, as it always did.)
    const auto any_of = [&](ModelGroup group) {
        return !ad.models_available[group].empty();
    };
    const auto set_kind = [&](AdvertisedJobKind kind, bool runs) {
        if (runs) ad.job_kinds.insert(kind);
    };
    // (EVERY test below asks in the order, and under the conditions, it always
    // did: a group that is asked is listed in the advertisement, and one that
    // is not reached is not.)
    //
    // EVERY still-image generate family must appear here. A family missing from
    // this union contributes nothing to the generate kind, so the bot never
    // routes a job of that family to this burrow and it sits in `queued` with no
    // error — which is exactly how `anima` (absent until then) wedged.
    const bool any_image_model =
        any_of(ModelGroup::checkpoints_of(ModelFamily::SDXL))
        || any_of(ModelGroup::checkpoints_of(ModelFamily::SD15))
        || any_of(ModelGroup::components_of(ModelFamily::ZImage))
        || any_of(ModelGroup::components_of(ModelFamily::Flux2))
        || any_of(ModelGroup::components_of(ModelFamily::Anima))
        || any_of(ModelGroup::checkpoints_of(ModelFamily::Moss));
    const bool generate =
        have_op("clip_l_encode")
        && have_op("unet_sample")
        && have_op("vae_decode")
        && any_image_model;
    set_kind(AdvertisedJobKind::Generate, generate);
    set_kind(AdvertisedJobKind::GenerateHires,
        generate
        && have_op("vae_encode")
        && have_op("esrgan")
        && have_op("bicubic")
        && any_of(kGroupUpscalers));
    set_kind(AdvertisedJobKind::Tag, have_op("tag") && any_of(kGroupTaggers));
    set_kind(AdvertisedJobKind::Upscale, have_op("esrgan") && any_of(kGroupUpscalers));
    set_kind(AdvertisedJobKind::BgRemove, have_op("bgremove") && any_of(kGroupBgRemovers));
    set_kind(AdvertisedJobKind::Embed, have_op("embed") && any_of(kGroupEmbedders));
    // A picture made from reference pictures (a MOSS edit): the generate ops
    // plus the VAE encode of each reference, a MOSS DiT, and the edit adapter.
    set_kind(AdvertisedJobKind::Edit,
        generate
        && have_op("vae_encode")
        && any_of(ModelGroup::checkpoints_of(ModelFamily::Moss))
        && moss_edit_available());
    // Text vectors: the same op, its own models, its own kind.
    set_kind(AdvertisedJobKind::TextEmbed, have_op("embed") && any_of(kGroupTextEmbedders));
    // Video is its OWN job kind, not a flavour of generate: it needs the NVENC
    // leaf on top of the diffusion ops, and it produces an MP4. Deriving it
    // from generate would advertise video on cards that can denoise but cannot
    // encode, and every such job would wedge at the last stage.
    // ANY video family satisfies it: a burrow with only one of them must still
    // advertise the kind, or the bot will not dispatch to it.
    set_kind(AdvertisedJobKind::Video,
        have_op("clip_l_encode")
        && have_op("unet_sample")
        && have_op("vae_encode")
        && have_op("vae_decode")
        && have_op("video_encode")
        && (any_of(ModelGroup::checkpoints_of(ModelFamily::LTX))
            || any_of(ModelGroup::checkpoints_of(ModelFamily::MinimaxH3))));
    return ad;
}


}  // namespace foxburrow
