#include "foxburrow/scheduler.hpp"

#include "foxburrow/eviction_planner.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/pinned_host_cache.hpp"
#include "foxburrow/vram_registry.hpp"
#include "foxburrow/work_queue.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

namespace foxburrow {

namespace {

// Approximate PCIe Gen3 x8 effective: 5.7 GB/s. Cross-NUMA inter-
// socket H2D: ~3-4 GB/s. Matches the cost-model constants from
// eviction_planner::estimate_reload_ms — keep consistent.
constexpr double kPcieGbps          = 5.7;
constexpr double kCrossNumaGbps     = 3.5;
constexpr double kPerTransferFixedMs = 5.0;

double transfer_ms(int source_gpu, int target_gpu,
                   std::size_t bytes,
                   const Gpu& target,
                   const std::string& source_label = {})
{
    if (bytes == 0) return 0.0;
    const double gb = bytes / (1024.0 * 1024.0 * 1024.0);
    // Source on a peer GPU → device-to-device PCIe transfer.
    if (source_gpu >= 0 && source_gpu != target_gpu) {
        return kPerTransferFixedMs + gb * 1000.0 / kPcieGbps;
    }
    // Source on the same GPU → near-free.
    if (source_gpu == target_gpu) return 0.5;
    // Source is host pinned. NUMA-aware: ask PinnedHostCache which
    // nodes hold a copy of `source_label`. If the target GPU's CPU-
    // NUMA node has a local pinned copy → full PCIe speed. Else the
    // H→D must cross the inter-socket link → cross-NUMA penalty.
    if (!source_label.empty()) {
        const auto pin = PinnedHostCache::instance().pin_state(source_label);
        using Pin = PinnedHostCache::Pin;
        if (pin != Pin::None) {
            const int target_node = target.cpu_numa_node();
            const bool local = (pin == Pin::Both)
                            || (pin == Pin::N0 && target_node == 0)
                            || (pin == Pin::N1 && target_node == 1);
            const double bw = local ? kPcieGbps : kCrossNumaGbps;
            return kPerTransferFixedMs + gb * 1000.0 / bw;
        }
    }
    // No pin info → conservatively assume local PCIe.
    return kPerTransferFixedMs + gb * 1000.0 / kPcieGbps;
}

double weight_load_ms(const Gpu&, const ModelRef&,
                      std::size_t weight_bytes_estimate)
{
    // True bytes come from Model::vram_cost_weights once Models is
    // wired into the scheduler (Step 2.5 — coordinating with
    // consumer migration). For Step 2 scaffold, accept the caller's
    // estimate.
    if (weight_bytes_estimate == 0) return 0.0;
    const double gb = weight_bytes_estimate / (1024.0 * 1024.0 * 1024.0);
    return 25.0 + gb * 1000.0 / kPcieGbps;
}

// EXPECTATIONS.md §5 (2): "Maximise model residency. Models stay
// loaded until something else needs the space." When the requested
// model is already resident on this GPU, the placement scorer gets a
// large negative bonus equal to the would-be reload-over-PCIe cost,
// scaled to ms. This is what makes the scheduler prefer warm cards.
double residency_bonus(const Gpu& g, const ModelRef& m) {
    if (m.label.empty()) return 0.0;
    auto* reg = vram_registry_for(g.device());
    if (!reg) return 0.0;
    // Walk the resident snapshot looking for (family, subkind, label)
    // matches. We approximate by label-only for now — the cache key
    // shape across families is consistent (label = checkpoint or
    // upscaler / tagger name).
    auto snap = reg->snapshot();
    std::size_t resident_bytes = 0;
    for (const auto& e : snap) {
        if (e.label == m.label) resident_bytes += e.bytes;
    }
    if (resident_bytes == 0) return 0.0;
    // Reload cost we'd otherwise pay over PCIe at gen3 x8.
    const double gb = resident_bytes / (1024.0 * 1024.0 * 1024.0);
    return 25.0 + gb * 1000.0 / kPcieGbps;
}

// EXPECTATIONS.md §5 (4): "Cluster shared components. SDXL family
// shares one VAE — encourage the least-busy card to become the VAE
// card rather than thrashing it." Bonus when the GPU has ANY model
// in the same family as the requested model (e.g. another SDXL
// checkpoint's CLIP/VAE that we'd save reload time on).
double shared_component_bonus(const Gpu& g, const ModelRef& m) {
    if (m.family == ModelFamily::Unknown) return 0.0;
    auto* reg = vram_registry_for(g.device());
    if (!reg) return 0.0;
    const std::string fam_str = [&]() -> std::string {
        switch (m.family) {
            case ModelFamily::SDXL:   return "sdxl";
            case ModelFamily::SD15:   return "sd15";
            case ModelFamily::ZImage: return "zimage";
            case ModelFamily::Flux2:  return "flux2";
            default:                  return "";
        }
    }();
    if (fam_str.empty()) return 0.0;
    auto snap = reg->snapshot();
    for (const auto& e : snap) {
        if (e.family == fam_str) {
            // Small flat bonus — calibrated so it tips ties toward
            // the family-resident card without dominating the
            // model-already-resident bonus.
            return 50.0;
        }
    }
    return 0.0;
}

double health_penalty(const Gpu& g) {
    const auto last = g.last_error_at();
    if (last.time_since_epoch().count() == 0) return 0.0;
    const auto age =
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() - last).count();
    // 5 minute decay window.
    if (age > 300.0) return 0.0;
    const std::int64_t err = g.error_count();
    return err * std::exp(-age / 60.0) * 50.0;
}

double thermal_penalty(const Gpu& g) {
    return g.throttled_now() ? 200.0 : 0.0;
}

double load_penalty(const Gpu& g) {
    // Step 2 scaffold: queue depth / in-flight remaining come from
    // WorkQueue lookup; for now use Gpu::busy_status as a thin proxy.
    return g.busy_status() == Gpu::Busy::Busy ? 50.0 : 0.0;
}

// Scheduling-class priority bias (Step 2.X — tagger fast-lane fold).
// Tag jobs get a strong negative bias so they win against same-cost
// Generate placements on the same GPU. Caption gets a moderate one.
// Bgremove a small one. The tagger no longer needs a separate per-
// worker thread — the scheduler's priority alone moves it ahead.
double sched_class_bias(SchedulingClass c) {
    switch (c) {
        case SchedulingClass::Tag:      return -300.0;
        case SchedulingClass::Caption:  return -50.0;
        case SchedulingClass::Bgremove: return -25.0;
        case SchedulingClass::Upscale:  return -10.0;
        default:                        return 0.0;
    }
}

}  // namespace

Scheduler::Scheduler() = default;

void Scheduler::set_weights(ScoringWeights w) { w_ = w; }
ScoringWeights Scheduler::weights() const { return w_; }

PlacementDecision Scheduler::place(const Job& job) const {
    Schedulable s;
    s.op_tag             = std::string(to_string(job.kind()));
    s.model_ref          = job.primary_model();
    s.sched_class        = job.sched_class();
    s.pinned_gpu         = job.pinned_gpu();
    // expected_vram_cost is per-GPU; sample on the first online GPU
    // as a baseline (the score_and_pick re-queries per candidate).
    if (Gpus::initialised() && Gpus::instance().count() > 0) {
        s.expected_vram_cost = job.expected_vram_cost(Gpus::instance()[0]);
    }
    // Atomic Job: one external input (the submit payload). For Step
    // 2 we don't have its byte size here without a payload field on
    // Job; assume 4 MiB as a reasonable JPEG/PNG upper bound.
    s.inputs.push_back(Schedulable::Input{-1, 4ull * 1024 * 1024});
    return score_and_pick(s);
}

PlacementDecision Scheduler::place(const Stage& stage) const {
    Schedulable s;
    s.op_tag      = stage.op_tag();
    s.model_ref   = stage.model_ref();
    s.sched_class = stage.sched_class();
    // pinned_gpu propagates from the parent Job. The user-facing
    // ?gpu=N query param sets pinned_gpu on the GenerateJob; for
    // composite Jobs, every Stage of that Job inherits the pin so
    // the whole DAG lands on a single GPU.
    if (auto job = WorkQueue::instance().get_job(stage.job_id())) {
        s.pinned_gpu = job->pinned_gpu();
    }
    if (Gpus::initialised() && Gpus::instance().count() > 0) {
        s.expected_vram_cost = stage.expected_vram_cost(Gpus::instance()[0]);
    }
    // One input per upstream OutputRef. We don't yet know which GPU
    // the producer Stage ran on (that wires when the runner records
    // each Stage's execution GPU on completion). For Step 2 assume
    // host-pinned inputs (-1).
    for (const auto& ref : stage.inputs()) {
        (void)ref;
        s.inputs.push_back(Schedulable::Input{-1, 0});
    }
    return score_and_pick(s);
}

PlacementDecision Scheduler::score_and_pick(const Schedulable& sch) const {
    if (!Gpus::initialised()) {
        return RejectReason{"Gpus not initialised"};
    }
    auto& gpus = Gpus::instance();
    if (gpus.count() == 0) {
        return RejectReason{"no GPUs available"};
    }

    // Honour explicit pin.
    if (sch.pinned_gpu) {
        const int idx = *sch.pinned_gpu;
        if (idx < 0 || idx >= static_cast<int>(gpus.count())) {
            return RejectReason{"pinned_gpu out of range"};
        }
        auto& g = gpus[idx];
        if (g.power_status() != Gpu::Power::Online) {
            return RejectReason{"pinned_gpu offline"};
        }
        Placement p;
        p.gpu_index = idx;
        return p;
    }

    Placement best;
    best.gpu_index = -1;
    double best_score = std::numeric_limits<double>::infinity();
    std::string last_reason = "no GPU passed gates";

    for (std::size_t i = 0; i < gpus.count(); ++i) {
        auto& g = gpus[static_cast<int>(i)];
        if (g.power_status() != Gpu::Power::Online) {
            last_reason = "all candidates offline";
            continue;
        }

        // Eviction-aware placement: consult EvictionPlanner to compute
        // the actual cost of evicting THIS GPU's resident components
        // (other than the requested model's) to make room for the
        // expected_vram_cost. The scorer then weights `evict` so a
        // "tight free, big evictable" GPU competes fairly with a
        // "roomy free, no eviction needed" GPU. Without this the
        // scorer hardcoded evict=0 and would happily route to a
        // 1300-MiB-free card when a 6-GiB-free card was right next
        // to it, then OOM mid-stage.
        foxburrow::eviction::PlanResult plan;
        double evict_ms = 0.0;
        const std::size_t free_b = g.free_vram_bytes();
        if (sch.expected_vram_cost > free_b) {
            const std::size_t deficit = sch.expected_vram_cost - free_b;
            auto* reg = vram_registry_for(g.device());
            if (reg) {
                std::vector<foxburrow::eviction::Candidate> cands;
                auto snap = reg->snapshot();
                cands.reserve(snap.size());
                for (const auto& e : snap) {
                    foxburrow::eviction::Candidate c;
                    c.id          = e.token;
                    c.bytes       = e.bytes;
                    c.score       = e.score;
                    c.pinned      = e.pinned;
                    c.label       = e.label;
                    // Treat the requested model's components as
                    // hard_active (don't evict what we're about to use).
                    c.hard_active = (!sch.model_ref.label.empty()
                                  && e.label == sch.model_ref.label);
                    c.reload_cost_ms =
                        foxburrow::eviction::estimate_reload_ms(e.bytes);
                    cands.push_back(std::move(c));
                }
                plan = foxburrow::eviction::plan(deficit, cands);
                // Never reject — the runtime's ensure_vram_for_stage +
                // OOM recovery is the safety net. Just record the cost
                // (if insufficient, evict_ms reflects "best we could
                // free" so the scorer still prefers a GPU that wouldn't
                // need any eviction). Add a 1× scaling on the deficit
                // remainder as a "pay even more if this might OOM"
                // signal so insufficient-plan GPUs lose to sufficient
                // ones.
                evict_ms = plan.total_reload_ms();
                if (!plan.sufficient(deficit)) {
                    const std::size_t shortfall =
                        deficit - plan.total_freeable_bytes();
                    evict_ms += foxburrow::eviction::estimate_reload_ms(shortfall) * 2.0;
                }
            }
        }

        const double pcie   = weight_load_ms(g, sch.model_ref,
                                             sch.expected_vram_cost);
        double input_xfer = 0.0;
        for (const auto& in : sch.inputs) {
            input_xfer += transfer_ms(in.source_gpu, static_cast<int>(i),
                                      in.bytes_pcie, g,
                                      sch.model_ref.label);
        }
        const double evict  = evict_ms;
        const double resid  = -residency_bonus(g, sch.model_ref);
        const double shared = -shared_component_bonus(g, sch.model_ref);
        const double hp     = health_penalty(g);
        const double tp     = thermal_penalty(g);
        const double lp     = load_penalty(g);

        const double score =
              w_.w_transfer  * (pcie + input_xfer)
            + w_.w_evict     * evict
            + w_.w_resident  * resid
            + w_.w_shared    * shared
            + w_.w_health    * hp
            + w_.w_thermal   * tp
            + w_.w_load      * lp
            + sched_class_bias(sch.sched_class);

        if (score < best_score) {
            best_score      = score;
            best.gpu_index  = static_cast<int>(i);
            best.score      = score;
            best.eviction_plan = std::move(plan);
        }
    }

    if (best.gpu_index < 0) {
        return RejectReason{last_reason};
    }
    return best;
}

}  // namespace foxburrow
