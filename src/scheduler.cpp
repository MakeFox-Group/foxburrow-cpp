#include "foxburrow/scheduler.hpp"

#include "foxburrow/component_manager.hpp"   // ComponentSizes::unet_bytes
#include "foxburrow/cost_model.hpp"          // vram_coeff::kSdxlUnetGateBpp
#include "foxburrow/eviction_planner.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/home_node_registry.hpp"
#include "foxburrow/pinned_host_cache.hpp"
#include "foxburrow/vram_registry.hpp"
#include "foxburrow/work_queue.hpp"

#include <c10/cuda/CUDACachingAllocator.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

namespace foxburrow {

// Per-card op-access predicate (deny_ops/allow_ops). Installed by the Dispatcher
// at startup; permissive (true) until then so tests / pre-wire never block work.
namespace {
std::function<bool(int, const std::string&)> g_gpu_op_allowed;
}
void install_gpu_op_allowed(std::function<bool(int, const std::string&)> fn) {
    g_gpu_op_allowed = std::move(fn);
}
bool gpu_op_allowed(int gpu_index, const std::string& op_tag) {
    return g_gpu_op_allowed ? g_gpu_op_allowed(gpu_index, op_tag) : true;
}

namespace {

// Approximate PCIe Gen3 x8 effective: 5.7 GB/s. Cross-NUMA inter-
// socket H2D: ~3-4 GB/s. Matches the cost-model constants from
// eviction_planner::estimate_reload_ms — keep consistent.
constexpr double kPcieGbps          = 5.7;
constexpr double kCrossNumaGbps     = 3.5;
constexpr double kPerTransferFixedMs = 5.0;

// PyTorch's CUDACachingAllocator holds reserved-but-unallocated blocks
// (reclaimable_cache_bytes removed — placement now consults
// VRAMRegistry::reclaimable_bytes() which uses the deterministic ledger
// instead of the cudaMemGetInfo + getDeviceStats heuristic this helper
// was based on.)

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
// card rather than thrashing it."
//
// Implementation: a strong (-1000 ms) preference for the card that has
// the standalone VAE for THIS family resident — promotes that card to
// "VAE card" status for the duration the VAE stays loaded. A weak
// (-50 ms) bonus for any same-family component (CLIP/UNet shares
// across SDXL checkpoints, etc).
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
    bool vae_card  = false;     // this card holds the standalone VAE
    bool fam_share = false;     // this card holds any other family component
    for (const auto& e : snap) {
        if (e.family == "vae" && e.subkind == "standalone") {
            // VAE override loaded — this card has effectively been
            // promoted to "VAE card" status for THIS family. Strong
            // bonus so subsequent VAE decodes route back here instead
            // of thrashing the override on another card.
            vae_card = true;
        }
        if (e.family == fam_str) {
            fam_share = true;
        }
    }
    // 1000 ms VAE-card bonus dominates everything except a same-model
    // residency bonus (handled separately by residency_bonus). 50 ms
    // family-share bonus tips ties toward the family-resident card
    // without dominating.
    double b = 0.0;
    if (vae_card)  b += 1000.0;
    if (fam_share) b += 50.0;
    return b;
}

// Model→home-node affinity. The model's host cache (FileCache resident buffer +
// post-math tensors) lives on exactly ONE NUMA node; staging to a GPU on that
// node is fully node-local, while a GPU on the other node reads the single copy
// cross-socket (UPI ≫ PCIe Gen3, so never the bottleneck). Prefer same-node
// GPUs so each model's work concentrates on its home node and both memory
// controllers serve their own GPUs independently.
//
// Returns a flat 300 ms penalty for placing off-home; 0 if same-node or the
// model has no home yet (cold → pure load-balance, and the first load homes it
// wherever it lands). 300 ms ≫ the 50 ms family-share bonus, so it concentrates
// cold/tie placements on the home node — but ≪ one queue unit of load_penalty
// (~1000 ms × w_load) and ≪ a big model's residency_bonus, so it YIELDS under
// load (work spills to the other node, which is fine) and never forces a reload
// to chase affinity when the model is already VRAM-resident off-home.
double node_affinity_penalty(const Gpu& g, const ModelRef& m) {
    if (m.label.empty()) return 0.0;
    auto home = HomeNodeRegistry::instance().home_of(m.label);
    if (!home) return 0.0;                            // no home yet
    const int node = g.cpu_numa_node();
    if (node < 0 || node == *home) return 0.0;        // same node (or unknown)
    return 300.0;                                     // off-home, ms-scaled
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

// EXPECTATIONS implicit §17 — cross-job quarantine learning. A GPU
// that just went through hard_teardown has a freshly-drained caching
// allocator + driver metadata that hasn't fully settled. Bias the next
// placement away briefly so we don't immediately re-fragment. 60 s
// decay (much shorter than health_penalty's 5 min — a healthy GPU
// that simply tore down is fine again very quickly).
double teardown_penalty(const Gpu& g) {
    const auto last = g.last_teardown_at();
    if (last.time_since_epoch().count() == 0) return 0.0;
    const auto age =
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() - last).count();
    if (age > 60.0) return 0.0;
    // Magnitude comparable to load_penalty(busy GPU). Decays to zero
    // over 60 s. Caps at +200 ms in score units immediately after.
    return std::exp(-age / 20.0) * 200.0;
}

// Fragmentation-minimizing placement signal (defrag-design §5A). Reads the
// cached default-pool fragmentation ratio the owning runner wrote at its last
// job boundary (lock-free atomic — NO allocator syscall on the hot path) and
// nudges large work toward less-fragmented cards. Only above the same ratio
// threshold the teardown controller uses; bounded and small (never gates a card
// out — feasibility stays a hard byte test elsewhere). It is DELIBERATELY a
// separate additive term, NOT a discount on reclaimable_b: discounting
// reclaimable re-introduces the Maltose stale-residency deadlock (see the
// reclaimable_b comment below). Weight scaled by ScoringWeights::w_frag.
double fragmentation_penalty(const Gpu& g) {
    const double fr  = g.frag_ratio_cached();
    const double thr = frag_ratio_threshold();   // same threshold the controller uses
    if (thr <= 0.0 || fr <= thr) return 0.0;
    // Linear above threshold; caps at +200 ms at ratio 1.0 (comparable to
    // teardown_penalty), before the w_frag scaling in the score sum.
    return (fr - thr) / (1.0 - thr) * 200.0;
}

// EXPECTATIONS §7 — exclusive-GPU soft reservation. When the bot has
// asked us to dedicate a GPU to a long-running campaign (e.g. a
// training run), the scheduler still picks that GPU if nothing else
// fits, but pays a heavy ms-equivalent penalty so any reasonable
// alternative wins. Decays to zero the instant the reservation
// timestamp elapses (no smooth fall-off — the bot's hint encodes the
// expiry time directly).
double reservation_penalty(const Gpu& g) {
    const auto until = g.reserved_until();
    if (until.time_since_epoch().count() == 0) return 0.0;
    const auto now = std::chrono::steady_clock::now();
    if (until <= now) return 0.0;
    // 2000 ms in score units — enough to displace work to any GPU
    // that isn't catastrophically slower, while still allowing the
    // reserved card to take overflow when no alternative exists.
    return 2000.0;
}

double thermal_penalty(const Gpu& g) {
    return g.throttled_now() ? 200.0 : 0.0;
}

double load_penalty(const Gpu& g) {
    // Estimated wait time for a new stage submitted to this card now.
    // Two components, both in ms:
    //   * pending_work() — the count of Jobs/Stages already in the
    //     runner's inbox (the FIFO that GpuRunner pops from). We
    //     approximate each pending unit as one representative stage
    //     (~1000 ms). This is what makes the scheduler aware of a
    //     bulk-submitted /upscale loop sitting in front of a hires
    //     placement decision — busy_status alone bounces between in-
    //     flight stages and undercounts; queue depth gives the steady
    //     state.
    //   * busy_status — adds ~1500 ms for the currently running
    //     stage's remaining wall-time. Together with the pending
    //     count, a card running stage N with 4 queued is "current
    //     1500 + 4 × 1000 = 5500 ms wait" (vs an idle card paying 0).
    //
    // With w_load=8 the per-unit penalty (~1000 ms) becomes 8000
    // score units. Small-aux residency bonuses (a 50 MiB upscaler is
    // ~33 ms × w_resident=60 = 2000) lose handily; big-model UNet
    // residency (~900 ms × 60 = 54 000) still wins one queue unit of
    // wait, which is correct — reloading 5 GiB across PCIe Gen3 also
    // costs ~900 ms, so 1 queued stage is a coin flip and ≥2 queued
    // tips toward reloading on the idle card.
    constexpr double kStageWallMs = 1000.0;
    constexpr double kInflightWallMs = 1500.0;
    const double queued = static_cast<double>(g.pending_work());
    const double inflight = (g.busy_status() == Gpu::Busy::Busy) ? 1.0 : 0.0;
    return queued * kStageWallMs + inflight * kInflightWallMs;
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
    auto job = WorkQueue::instance().get_job(stage.job_id());
    if (job) s.pinned_gpu = job->pinned_gpu();
    if (Gpus::initialised() && Gpus::instance().count() > 0) {
        s.expected_vram_cost = stage.expected_vram_cost(Gpus::instance()[0]);
    }
    s.output_pixels = stage.footprint_pixels();   // 0 for non-pixel-bounded stages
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
        // A pin must NOT override the card's deny_ops (defense-in-depth alongside
        // the HTTP gate): tag pinned to a deny_ops=tag card is rejected, never run.
        if (!gpu_op_allowed(idx, sch.op_tag)) {
            return RejectReason{"pinned_gpu denies op " + sch.op_tag};
        }
        Placement p;
        p.gpu_index = idx;
        return p;
    }

    Placement best;
    best.gpu_index = -1;
    double best_score = std::numeric_limits<double>::infinity();
    std::string last_reason = "no GPU passed gates";

    // Per-card pixel ceiling — SAME basis as the submit-time wont_fit gate
    // (Dispatcher::pixel_limits): output pixels a GPU can host after full
    // eviction (minus pinned), keeping ONE resident UNet. Mirrored per-card so
    // placement and admission agree — a job the submit gate accepted (it fits
    // the biggest card) is always placeable on that card (no deadlock).
    auto gpu_pixel_capacity = [&](int idx) -> std::size_t {
        auto& gg = gpus[idx];
        auto* reg = vram_registry_for(gg.device());
        if (!reg) return SIZE_MAX;                 // unconfigured → no gate
        const std::size_t total = reg->total_vram();
        if (total == 0) return SIZE_MAX;
        std::size_t unet_reserve = 0;
        std::size_t pinned = reg->pinned_workspace_bytes();
        for (const auto& e : reg->snapshot()) {
            if (e.family == "sdxl" && e.subkind == "unet")
                unet_reserve = std::max(unet_reserve, e.bytes);
            if (e.pinned) pinned += e.bytes;
        }
        if (unet_reserve == 0) unet_reserve = ComponentSizes::unet_bytes;
        const std::size_t fixed = gg.reserved_vram_bytes() + unet_reserve + pinned;
        if (total <= fixed) return 0;
        return static_cast<std::size_t>(
            static_cast<double>(total - fixed) / vram_coeff::kSdxlUnetGateBpp);
    };
    // A pixel-bounded job is placed ONLY on a GPU big enough to host it; a
    // too-small GPU is hard-skipped (never OOM'd). output_pixels==0 (text
    // encode, tag, finalize) fits everywhere.
    auto card_fits = [&](int idx) -> bool {
        return sch.output_pixels == 0
            || sch.output_pixels <= gpu_pixel_capacity(idx);
    };

    // IDLE-FIRST HARD FILTER. Per direction "Weighting alone should never
    // cause a GPU to not accept a job — the scheduler picks WHICH GPU,
    // not WHETHER work happens": when at least one GPU is fully idle
    // (busy=Ready, runner inbox empty, online), placement is restricted
    // to idle GPUs. Scoring then picks WHICH idle one (residency,
    // headroom, NUMA affinity, etc). When NO GPU is idle, all eligible
    // GPUs compete and residency picks the best of them. This guarantees
    // that the residency_bonus can never lock a hot model onto a busy
    // card while empty cards sit idle — a same-model second job will
    // cold-load on an idle card instead of queueing behind the warm
    // one, exactly matching the user's "spread first, residency only
    // when forced to compete" contract.
    bool any_idle = false;
    for (std::size_t i = 0; i < gpus.count(); ++i) {
        const auto& g = gpus[static_cast<int>(i)];
        if (g.power_status() != Gpu::Power::Online) continue;
        if (g.defragging()) continue;   // healthy teardown in progress — not a candidate
        if (g.busy_status() == Gpu::Busy::Busy) continue;
        if (g.pending_work() > 0) continue;
        // A too-small idle GPU is NOT an "idle alternative" for THIS job —
        // otherwise the filter would force a too-large job onto it and OOM.
        if (!card_fits(static_cast<int>(i))) continue;
        if (!gpu_op_allowed(static_cast<int>(i), sch.op_tag)) continue;  // deny_ops
        any_idle = true;
        break;
    }

    for (std::size_t i = 0; i < gpus.count(); ++i) {
        auto& g = gpus[static_cast<int>(i)];
        if (g.power_status() != Gpu::Power::Online) {
            last_reason = "all candidates offline";
            continue;
        }
        if (g.defragging()) {
            last_reason = "cuda:" + std::to_string(i) + " defragging (transient)";
            continue;
        }
        // Per-card fit gate: never place a pixel-bounded job on a GPU too
        // small to hold it (it would OOM). When no idle GPU fits, the job
        // falls through to a busy FITTING GPU below and queues behind it.
        if (!card_fits(static_cast<int>(i))) {
            last_reason = "won't fit on cuda:" + std::to_string(i)
                        + " (resolution too large for this GPU)";
            continue;
        }
        // deny_ops: never auto-route a denied op here (e.g. tag → a deny_ops=tag
        // card). This is the auto-route counterpart to the pinned-branch + HTTP gate.
        if (!gpu_op_allowed(static_cast<int>(i), sch.op_tag)) {
            last_reason = "cuda:" + std::to_string(i) + " denies op " + sch.op_tag;
            continue;
        }
        if (any_idle) {
            // Skip busy/queued GPUs entirely when an idle one exists.
            if (g.busy_status() == Gpu::Busy::Busy) {
                last_reason = "busy GPUs skipped (idle alternative exists)";
                continue;
            }
            if (g.pending_work() > 0) {
                last_reason = "GPUs with queued work skipped (idle alternative exists)";
                continue;
            }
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
        // Deterministic free-for-new-work from the registry ledger
        // (budget − resident − reserved), NOT a cudaMemGetInfo poll. The poll
        // races with the in-flight stage already running on this card and is
        // polluted by the caching pool; it's what let SDXL 1024² land on a
        // 4070S and OOM at VAE decode. available_bytes() already nets out the
        // CUDA context + safety margin (the budget) plus everything resident
        // and reserved — and it is the EXACT number the admission gate
        // (reserve_activation) will use, so placement and admission can't
        // disagree and thrash-evict each other. Caching-pool reclaim no longer
        // needs special handling: the ledger never counted the pool as
        // committed, so those bytes are already inside available_bytes().
        auto* reg = vram_registry_for(g.device());
        const std::size_t free_b   = reg ? reg->available_bytes()
                                          : g.free_vram_bytes();
        // Already-resident bytes of the REQUESTED model on this GPU.
        // `expected_vram_cost` is the total job footprint (weights +
        // activations); when the weights are ALREADY here we don't have
        // to re-allocate them. Without this adjustment the deficit math
        // double-counts the resident UNet, marks the card as "won't fit
        // even with full eviction", and the placement scorer drives the
        // job to a card without the model — the opposite of UNet+LoRA
        // co-location (EXPECTATIONS §5).
        std::size_t resident_request_bytes = 0;
        if (!sch.model_ref.label.empty()) {
            if (reg) {
                for (const auto& e : reg->snapshot()) {
                    if (e.label == sch.model_ref.label) {
                        resident_request_bytes += e.bytes;
                    }
                }
            }
        }
        const std::size_t effective_cost =
            (sch.expected_vram_cost > resident_request_bytes)
                ? sch.expected_vram_cost - resident_request_bytes
                : 0;
        // No capacity hard-reject. Per standing directive: the scheduler's job
        // is to SCORE which card runs the job, not to gate jobs out of the
        // burrow. The registry will evict to make room (reserve_for +
        // emptyCache); if a real OOM still hits, OOM recovery downstream
        // resolves it. The placement scorer below biases toward cards that
        // need little or no eviction, so a card that's genuinely too small
        // gets out-scored naturally without anyone hard-rejecting.

        // Eviction COST (for SCORING only — prefer cards that need little or
        // no eviction / already hold the model). NOT a reject: the capacity
        // check above already proved the card can host it; the runtime frees
        // room on demand via reserve_for + emptyCache.
        if (effective_cost > free_b) {
            const std::size_t deficit = effective_cost - free_b;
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
                    c.hard_active = (!sch.model_ref.label.empty()
                                  && e.label == sch.model_ref.label);
                    c.reload_cost_ms =
                        foxburrow::eviction::estimate_reload_ms(e.bytes);
                    cands.push_back(std::move(c));
                }
                plan = foxburrow::eviction::plan(deficit, cands);
                evict_ms = plan.total_reload_ms();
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
        const double td     = teardown_penalty(g);
        const double fr     = fragmentation_penalty(g);
        const double rp     = reservation_penalty(g);

        // Headroom safety: penalty proportional to "how tight will this
        // be." The per-stage eviction plan only sees the WEIGHTS budget
        // not the cross-stage PyTorch caching pool growth, so a card
        // that's "fits one stage" can still OOM across the full Job's
        // working set. Penalty kicks in once expected_vram_cost exceeds
        // 50% of POST-EVICTION reclaimable space; ramps to 5000 ms at
        // 100%, dwarfing the residency bonus (≈900 ms for a 5 GiB
        // resident model) when a job genuinely won't fit comfortably.
        //
        // Crucially this uses RECLAIMABLE space, not raw free_b: a card
        // sitting on 0 free + 6 GB of stale non-pinned residency from a
        // previous job is NOT tight — the planner can evict it (eviction
        // cost is already captured in `evict_ms`). Using raw free_b here
        // produced a deadlock where cards holding stale residency
        // accumulated 50M-point penalties and never received new work,
        // so the stale residency never got displaced — observed live on
        // Maltose cuda:3 sitting 18+ minutes on Lattes_yiffymixXIffymix.
        const std::size_t reclaimable_b =
            reg ? reg->reclaimable_bytes() : free_b;
        double headroom_bias = 0.0;
        if (reclaimable_b > 0) {
            // Same effective-cost adjustment as above: if the resident
            // model accounts for some of the job's footprint, headroom
            // is measured against the NEW allocation only, not the
            // full job size.
            const double ratio = static_cast<double>(effective_cost)
                               / static_cast<double>(reclaimable_b);
            if (ratio > 0.5) {
                headroom_bias = (ratio - 0.5) * 10000.0;
            }
        }
        // Tiny "more free is better" tiebreaker on top — only matters
        // when above ratio penalty is identical (e.g. both cards have
        // ample headroom). Uses the same ledger free as the rest of the
        // scorer, not a separate cudaMemGetInfo poll.
        headroom_bias -= static_cast<double>(free_b)
                        / (1024.0 * 1024.0 * 1024.0);

        // Model→home-node affinity (NUMA): prefer the node where this model's
        // host cache lives so staging stays node-local. Soft — yields to load
        // and residency (see node_affinity_penalty).
        const double node_aff = node_affinity_penalty(g, sch.model_ref);

        const double score =
              w_.w_transfer  * (pcie + input_xfer)
            + w_.w_evict     * evict
            + w_.w_resident  * resid
            + w_.w_shared    * shared
            + w_.w_health    * hp
            + w_.w_thermal   * tp
            + w_.w_load      * lp
            + w_.w_health    * td   // quarantine bias rides on health-weight knob
            + w_.w_frag      * fr   // fragmentation nudge (bounded; never gates a card out)
            + w_.w_node_affinity * node_aff
            + rp                    // reservation is its own unweighted dimension (always 0 or 2000)
            + headroom_bias
            + sched_class_bias(sch.sched_class);

        // Per-stage placement scoring logged at debug only — flip to
        // info to see why the scheduler picked card X over card Y.
        spdlog::debug(
            "[sched] {} on cuda:{} score={:.0f} = pcie*{}+xfer={:.0f} "
            "+ evict*{}={:.0f} + resid*{}={:.0f} + shared*{}={:.0f} "
            "+ node_aff*{}={:.0f} + headroom={:.1f} + class={:.0f}",
            sch.op_tag, i, score,
            w_.w_transfer, w_.w_transfer * (pcie + input_xfer),
            w_.w_evict,    w_.w_evict * evict,
            w_.w_resident, w_.w_resident * resid,
            w_.w_shared,   w_.w_shared * shared,
            w_.w_node_affinity, w_.w_node_affinity * node_aff,
            headroom_bias,
            sched_class_bias(sch.sched_class));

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
