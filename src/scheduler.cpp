#include "foxburrow/scheduler.hpp"

#include "foxburrow/config.hpp"
#include "foxburrow/dispatcher.hpp"
#include "foxburrow/model_registry.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <vector>

namespace foxburrow {

namespace {

// Capability gate per kind — mirrors what the legacy sync endpoints check.
// Non-Generate kinds have one cap per kind. Generate dispatches on the
// model's family because SDXL / Z-Image / Flux2 share the same JobKind
// but a card may run only some of them (e.g. `deny_capabilities = flux2`).
const char* required_capability(JobKind k) {
    switch (k) {
        case JobKind::Generate:  return "sdxl";        // family-aware override resolved below
        case JobKind::Upscale:   return "upscale";
        case JobKind::Tag:       return "tags";
        case JobKind::Bgremove:  return "bgremove";
        case JobKind::Caption:   return "vlm";
    }
    return "";
}

// For Generate jobs, resolve the family-specific base cap from the requested
// model name. Falls back to "sdxl" when the model isn't found — keeps the
// behavior identical to the old code path for that edge case so a bad model
// name still hits the same downstream "unknown checkpoint" error message
// instead of getting silently mis-gated on caps.
const char* generate_capability_for_model(const ModelRegistry& reg,
                                          const std::string& model_name)
{
    auto entry = reg.find_checkpoint(model_name);
    if (!entry) return "sdxl";
    switch (family_of(entry->kind)) {
        case ModelFamily::SDXL:   return "sdxl";
        case ModelFamily::SD15:   return "sd15";
        case ModelFamily::ZImage: return "zimage";
        case ModelFamily::Flux2:  return "flux2";
        default:                  return "sdxl";
    }
}

std::string model_name_for(const Job& j) {
    switch (j.kind) {
        case JobKind::Upscale:
            return std::get<UpscaleParams>(j.params).upscaler_name;
        case JobKind::Tag:
            return std::get<TagParams>(j.params).tagger_name;
        case JobKind::Bgremove:
            return std::get<BgremoveParams>(j.params).bgremover_name;
        case JobKind::Generate:
            return std::get<GenerateRequest>(j.params).model;
        case JobKind::Caption:
            // Single-model — pin name is fixed for v1.
            return "joycaption-beta-one-nf4";
    }
    return "";
}

}  // namespace

Scheduler::Scheduler(JobStore& store, TrafficStats& stats, Dispatcher& dispatcher)
    : store_(store), stats_(stats), dispatcher_(dispatcher) {}

Scheduler::~Scheduler() {
    stop();
}

void Scheduler::start() {
    if (thread_.joinable()) return;
    stopping_ = false;

    // Wake on every new submission.
    store_.register_new_job_callback([this](const std::string&){
        {
            std::lock_guard lk(mu_);
            wake_pending_ = true;
        }
        cv_.notify_one();
    });

    thread_ = std::thread(&Scheduler::loop, this);
    spdlog::info("scheduler: started");
}

void Scheduler::stop() {
    stopping_ = true;
    {
        std::lock_guard lk(mu_);
        wake_pending_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
}

void Scheduler::loop() {
    while (!stopping_.load()) {
        {
            std::unique_lock lk(mu_);
            // Sleep with a short timeout so we still pick up late-stragglers
            // (e.g. a job that arrived while we were mid-iteration and got
            // missed by the callback ordering). Cheap belt-and-suspenders.
            cv_.wait_for(lk, std::chrono::milliseconds(250),
                         [&]{ return wake_pending_ || stopping_.load(); });
            wake_pending_ = false;
        }
        if (stopping_.load()) break;

        auto queued = store_.list(JobState::Queued);
        for (const auto& jp : queued) {
            // Re-check state under the assumption that the job may have
            // been cancelled between list() and our handling.
            if (jp->state.load() != JobState::Queued) continue;

            // Tag jobs are routed by Dispatcher's tagger fast-path (separate
            // queue, separate per-worker lane on its own CUDA stream). The
            // HTTP handler called dispatcher.enqueue_tag() at submit time;
            // we just skip them here so they don't double-dispatch through
            // the main async lane.
            if (jp->kind == JobKind::Tag) continue;

            std::string reason;
            int worker_index = route(*jp, reason);
            if (worker_index < 0) {
                spdlog::warn("scheduler: rejecting job {}: {}", jp->id, reason);
                store_.set_failed(jp->id, std::move(reason));
                // Job was Queued (one queued count from on_submit); roll it
                // back without polluting the runtime histogram.
                stats_.on_cancelled(jp->kind);
                continue;
            }

            store_.set_assigned(jp->id, worker_index);
            stats_.on_assigned(jp->kind);
            // All Generate jobs (both hires and non-hires) route through
            // the stage-DAG path. The stage scheduler is the universal
            // dispatch mechanism — every job decomposes into a DAG that
            // exposes its internal data dependencies, lets the scheduler
            // overlap independent work across GPUs, and lets future
            // optimizations (per-stage placement, continuation-style aux,
            // multi-stage coalescing) plug in without touching the
            // routing layer. The 1-stage SDXL graph (just base + finalize)
            // covers non-hires; the 2-stage graph (base + hires_tail +
            // finalize) covers hires.
            //
            // Tag jobs use the tagger fast-path (skipped earlier in this
            // loop). Upscale, Bgremove, Caption don't have stage builders
            // yet — they fall back to legacy enqueue_async. Their stage
            // builders will follow once Generate's path is stable on
            // production traffic.
            bool routed_via_stages = false;
            if (jp->kind == JobKind::Generate) {
                routed_via_stages =
                    dispatcher_.submit_generate_via_stages(jp->id, worker_index);
            }
            if (!routed_via_stages) {
                dispatcher_.enqueue_async(worker_index, jp->id);
            }
            spdlog::info("scheduler: job {} → worker[{}] ({}{})",
                         jp->id, worker_index, job_kind_str(jp->kind),
                         routed_via_stages ? ", stages" : "");
        }

        store_.purge_expired();
    }
    spdlog::info("scheduler: stopped");
}

namespace {

// Tier preference per endpoint. Lower number = preferred.
//   /generate          : Primary < Mixed < Aux
//   /upscale,/tag,/bgr : Aux     < Mixed < Primary
int tier_rank(JobKind kind, GpuRole role) {
    const bool generate = (kind == JobKind::Generate);
    switch (role) {
        case GpuRole::Primary: return generate ? 0 : 2;
        case GpuRole::Mixed:   return 1;
        case GpuRole::Aux:     return generate ? 2 : 0;
    }
    return 1;
}

}  // namespace

int Scheduler::route(const Job& job, std::string& reason) {
    const std::string model      = model_name_for(job);
    const char*       needed_cap =
        (job.kind == JobKind::Generate)
            ? generate_capability_for_model(dispatcher_.registry(), model)
            : required_capability(job.kind);

    // Stage-DAG note: hires Generate jobs go through a 2-stage graph
    // (base + hires_tail). The BASE stage needs only `sdxl` capability;
    // the HIRES_TAIL stage requires `sdxl_hires` and is routed
    // independently by the stage scheduler. So the entry-point routing
    // here uses the BASE-stage cap (`sdxl`), which load-balances the
    // base sample across all sdxl-capable workers. Without this, both
    // jobs of a 2-up burst would stack on the lone sdxl_hires-capable
    // card even though one base could be running in parallel on a
    // sibling card.
    //
    // Legacy non-stage paths (Upscale, Bgremove, Caption, Z-Image
    // Generate until its stage builder is wired) need the
    // _hires-promoted cap so the legacy worker_loop's per-batch
    // capability check doesn't reject them after assignment. We only
    // demote when we know the stage builder will handle it.
    bool is_hires = false;
    if (job.kind == JobKind::Generate) {
        const auto& g = std::get<GenerateRequest>(job.params);
        if (g.hires_upscale > 1.001f) {
            is_hires = true;
            // For SDXL: needed_cap stays `sdxl` (base-stage routing — the
            // stage builder will route hires_tail to an `sdxl_hires` card).
            // For families without a stage builder yet (Z-Image, Flux2),
            // we have to demand the _hires-promoted cap up front so the
            // legacy worker_loop's per-batch capability check doesn't
            // reject the job after assignment.
            const bool sdxl_stage_path =
                dispatcher_.has_sdxl_stage_path_for(g.model);
            if (!sdxl_stage_path) {
                if (strcmp(needed_cap, "flux2") == 0)       needed_cap = "flux2_hires";
                else if (strcmp(needed_cap, "zimage") == 0) needed_cap = "zimage_hires";
                else                                        needed_cap = "zimage_hires"; // legacy default
            }
        }
    }
    // Non-hires SDXL Generate jobs are the only ones SDXLPipeline::can_batch
    // will coalesce. For those, locality should dominate so the scheduler
    // STACKS them on a single warm card (where batching gives ~Nx speedup).
    // Hires jobs (and all other kinds) can't batch, so cross-card fan-out
    // wins as soon as the cold-load amortizes against a queued wait.
    const bool job_benefits_from_batching =
        (job.kind == JobKind::Generate) && !is_hires;

    // Submitter-pinned worker (`?worker=N` on the POST). Bypasses scoring;
    // honored only if the worker has the capability and isn't draining.
    // Warming-up is fine — the worker will just queue the job until ready.
    if (job.pinned_worker) {
        const int wi = *job.pinned_worker;
        if (wi < 0 || wi >= static_cast<int>(dispatcher_.worker_count())) {
            reason = "pinned_worker " + std::to_string(wi) + " out of range";
            return -1;
        }
        if (!gpu_has_capability(dispatcher_.gpu_config(wi), needed_cap)) {
            reason = "pinned_worker " + std::to_string(wi) +
                     " lacks capability '" + needed_cap + "'";
            return -1;
        }
        if (dispatcher_.worker_draining(wi)) {
            reason = "pinned_worker " + std::to_string(wi) + " is draining";
            return -1;
        }
        return wi;
    }

    // Score each eligible worker. Lower composite score wins.
    //
    // Compounded weights (smaller is better; ordering chosen so each prior
    // criterion strictly dominates the next):
    //   tier_rank * 1e12      — role preference (Primary/Aux/Mixed by kind)
    //   pinned_penalty * 1e9  — 0 if model is pinned, 1 otherwise
    //   locality_cost * 1e3   — (kSaturationMiB - resident_match_mib).
    //                            Byte-weighted: a card with the full
    //                            6.5-GiB CLIP+UNet+VAE stack resident
    //                            scores ~1.5e6 ahead of a cold card.
    //                            Saturates at 8 GiB of locality so a card
    //                            with two checkpoints' worth of stuff
    //                            doesn't keep accumulating bonus.
    //                            Replaces the old binary check; honors the
    //                            "minimize PCIe transactions" rule by
    //                            weighing how much we'd actually save.
    //   predicted_free_ms     — sum of predicted runtimes of queued jobs +
    //                           half of the in-flight job's runtime.
    //                           Dominated by locality (1 GiB of avoided
    //                           PCIe = 1000 cost units = ~180 ms on
    //                           Gen3) so a 2-sec wait + warm cache beats
    //                           a 7-sec cold load on an idle card.
    //   queue_depth * 1.0     — tiebreaker
    //
    // Workers that don't have the capability or that are still warming up
    // are skipped entirely.
    struct Candidate {
        int      worker_index;
        double   score;
    };
    std::vector<Candidate> cands;
    cands.reserve(dispatcher_.worker_count());

    int eligible = 0;
    int warming  = 0;
    auto job_store = &store_;
    for (std::size_t i = 0; i < dispatcher_.worker_count(); ++i) {
        const int    wi  = static_cast<int>(i);
        const auto&  cfg = dispatcher_.gpu_config(wi);
        if (!gpu_has_capability(cfg, needed_cap)) continue;
        ++eligible;
        const auto statuses = dispatcher_.worker_statuses();
        if (wi < static_cast<int>(statuses.size()) && statuses[wi].warming_up) {
            ++warming;
            continue;
        }
        if (dispatcher_.worker_draining(wi)) {
            ++warming;  // count toward "all warming/draining" reason
            continue;
        }

        const int tier = tier_rank(job.kind, cfg.role);
        const int pin_penalty =
            (!model.empty() && cfg.pinned_models.count(model)) ? 0 : 1;

        // Cache-locality: byte-weighted score of components already resident
        // on this card that this request would reuse — CLIPs/UNet (if the
        // checkpoint matches) plus any operator-override VAE (shared across
        // all SDXL checkpoints). More resident bytes = bigger PCIe savings
        // → better score (encoded as a lower locality_cost below).
        //
        // The score is the GiB of PCIe transfer this card AVOIDS. A card
        // with the full 6.5-GiB stack of CLIPs+UNet+VAE resident saves
        // ~6.5 GiB of PCIe vs a cold card — the locality term is "(max -
        // saved)" so the warmest card wins with the lowest cost.
        std::size_t resident_match_bytes = 0;
        if (auto* reg = dispatcher_.vram_registry(wi)) {
            // Kind-aware locality: query the registry for entries matching
            // THIS request's needs. Generate uses the byte-weighted SDXL
            // helper (counts CLIPs/UNet/embedded-VAE for the checkpoint
            // plus any standalone override VAE shared across SDXL). The
            // single-model kinds (Upscale/Tag/Bgremove) just check if the
            // exact named model is resident.
            switch (job.kind) {
                case JobKind::Generate: {
                    const auto& gr = std::get<GenerateRequest>(job.params);
                    resident_match_bytes = reg->resident_bytes_for_sdxl(gr.model);
                    break;
                }
                case JobKind::Upscale: {
                    const auto& p = std::get<UpscaleParams>(job.params);
                    if (!p.upscaler_name.empty()) {
                        resident_match_bytes = reg->resident_bytes_for(
                            "upscaler", p.upscaler_name);
                    }
                    break;
                }
                case JobKind::Tag: {
                    const auto& p = std::get<TagParams>(job.params);
                    if (!p.tagger_name.empty()) {
                        resident_match_bytes = reg->resident_bytes_for(
                            "tagger", p.tagger_name);
                    }
                    break;
                }
                case JobKind::Bgremove: {
                    const auto& p = std::get<BgremoveParams>(job.params);
                    if (!p.bgremover_name.empty()) {
                        resident_match_bytes = reg->resident_bytes_for(
                            "bgremover", p.bgremover_name);
                    }
                    break;
                }
                case JobKind::Caption: {
                    resident_match_bytes = reg->resident_bytes_for(
                        "vlm", "joycaption-beta-one-nf4");
                    break;
                }
            }
        }
        // Normalise to MiB; the cost term subtracts this from a saturation
        // ceiling so cards with no matches score worst.
        //
        // Saturation is JOB-AWARE:
        //   • Batchable Generate (non-hires): 8192 MiB. A 5-second wait on
        //     the warm card is preferred to a cold start because batching
        //     might collapse the queued jobs into a single UNet pass.
        //   • Non-batchable (hires, upscale, tag, bgremove, vlm): 3000 MiB.
        //     ~3 s of cold-load cost on Gen3 (3 GiB stack + cuDNN init).
        //     A 4-second wait on the warm card now LOSES to a cold start
        //     on an idle card, so back-to-back hires fan out across cards.
        //     This is the lever that converts a serial 2-hires-on-cuda:0
        //     run (~20 s) into a parallel one (~12 s).
        const std::size_t kSaturationMiB =
            job_benefits_from_batching ? 8192 : 3000;
        const double match_mib   = resident_match_bytes / (1024.0 * 1024.0);
        const double saved_mib   = std::min(match_mib, double(kSaturationMiB));
        const double locality_cost = double(kSaturationMiB) - saved_mib;

        auto info = dispatcher_.async_queue_info(wi);
        double predicted_ms = 0.0;
        for (const auto& qid : info.queued_job_ids) {
            auto qj = job_store->get(qid);
            if (!qj) continue;
            const std::string qmodel = [&]{
                switch (qj->kind) {
                    case JobKind::Upscale:
                        return std::get<UpscaleParams>(qj->params).upscaler_name;
                    case JobKind::Tag:
                        return std::get<TagParams>(qj->params).tagger_name;
                    case JobKind::Bgremove:
                        return std::get<BgremoveParams>(qj->params).bgremover_name;
                    case JobKind::Generate:
                        return std::get<GenerateRequest>(qj->params).model;
                    case JobKind::Caption:
                        return std::string("joycaption-beta-one-nf4");
                }
                return std::string{};
            }();
            predicted_ms += stats_.predicted_runtime_ms(qj->kind, qmodel, wi);
        }
        if (info.busy) {
            // Conservative: assume the busy job is half done. Better than
            // ignoring it (under-estimates free-time) or counting it whole
            // (over-estimates).
            predicted_ms += 0.5 * stats_.predicted_runtime_ms(job.kind, model, wi);
        }
        // Also account for Generate jobs routed via the stage path —
        // they don't show up in async_queue_info but they DO occupy
        // the worker's stage_thread. Without this, simultaneous
        // submits all see "idle" and stack on the first warm card.
        const int stage_pending = dispatcher_.stage_pending_for(wi);
        if (stage_pending > 0) {
            predicted_ms += stage_pending
                * stats_.predicted_runtime_ms(JobKind::Generate, model, wi);
        }

        const std::size_t depth = info.queued_job_ids.size() + stage_pending;
        // Locality cost is in MiB and goes head-to-head with predicted_ms
        // (which is in ms). The comment above describes the intended
        // trade-off as "1 GiB of avoided PCIe ≈ 1000 cost units ≈ 180 ms"
        // — i.e. 1 MiB ≈ 1 cost unit ≈ 1 ms. A prior `* 1e3` multiplier
        // here made locality dominate predicted_ms by ~1000× and pinned
        // every gen on the first warm card regardless of queue depth, so
        // a fleet with even a slight cache asymmetry never load-balanced.
        const double score =
            static_cast<double>(tier)        * 1e12 +
            static_cast<double>(pin_penalty) * 1e9 +
            locality_cost +                              // MiB ~= ms-equivalent
            predicted_ms +
            static_cast<double>(depth);
        cands.push_back({wi, score});
    }

    if (cands.empty()) {
        if (eligible == 0) {
            reason = std::string("no worker declares capability '") + needed_cap + "'";
        } else {
            reason = "all eligible workers warming up; retry shortly";
        }
        return -1;
    }
    auto best = std::min_element(cands.begin(), cands.end(),
        [](const Candidate& a, const Candidate& b){ return a.score < b.score; });
    return best->worker_index;
}

}  // namespace foxburrow
