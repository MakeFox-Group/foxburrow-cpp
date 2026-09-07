#include <set>
#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/residency.hpp"
#include "foxburrow/scheduler.hpp"

#include "foxburrow/sdxl_component_owner.hpp"   // ComponentSizes::unet_bytes
#include "foxburrow/cost_model.hpp"          // vram_coeff::kSdxlUnetGateBpp
#include "foxburrow/eviction_tier.hpp"   // §S.1.13 tiered eviction ladder
#include "foxburrow/forced_ladder.hpp"   // § forcing: argmin-externality forced target
#include "foxburrow/broker.hpp"   // spec §7.9 keeper-lease protection
#include "foxburrow/gpus.hpp"
#include "foxburrow/pcie_topology.hpp"   // §7.6.3 GPU → switch resolution
#include "foxburrow/planner_shadow.hpp"  // grant-exclusion placement gate
#include "foxburrow/work_queue.hpp"

#include <c10/cuda/CUDACachingAllocator.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>

#include "foxburrow/traffic_stats.hpp"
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

// The fleet's MEASURED PCIe Gen3 x16 ceiling (5.7 GB/s) — used as the real/theoretical
// efficiency factor applied to the sysfs topology bottleneck, so a narrow shared switch
// uplink (e.g. an x8 up to the root) costs ~2x an x16 leaf at real sustained rates, not
// the theoretical 15.75. Cross-NUMA inter-socket H2D is slower still. Matches the
// cost-model constants in eviction_planner::estimate_reload_ms — keep consistent.
constexpr double kPcieGbps            = 5.7;
constexpr double kCrossNumaGbps       = 3.5;
constexpr double kPerTransferFixedMs  = 5.0;
constexpr double kPcieTheoX16Gen3Gbps = 16.0 * 0.985;   // ~15.76; kPcieGbps/this ≈ 0.36 eff.

// Real sustained CPU<->GPU bandwidth for a card, in GB/s, from the detected PCIe topology:
// PcieTopology::leaf_ceiling_bpms() is the THEORETICAL bottleneck over the whole path
// (every bridge/switch hop up to the root — a shared x8 uplink is the narrowest, not the
// GPU's x16 leaf); we scale it to the real efficiency the fleet actually sustains. Falls
// back to the flat kPcieGbps when the sysfs walk found no links (non-Linux / odd box).
// Concurrent shared-uplink contention (3-4 GPUs at once) is handled separately by the
// per-switch bandwidth ledger, which now groups GPUs by PcieTopology::switch_of() = the
// REAL shared bridge (not the old NUMA proxy), so its demand-summing is topology-correct.
double card_pcie_gbps(int gpu_index) {
    const double theo_gbps =
        PcieTopology::instance().leaf_ceiling_bpms(gpu_index) * 1000.0 / 1e9;  // bytes/ms → GB/s
    const double gbps = theo_gbps * (kPcieGbps / kPcieTheoX16Gen3Gbps);
    return gbps > 0.05 ? gbps : kPcieGbps;
}

// `target` and `source_label` are UNNAMED: both went dead when the cross-NUMA
// derate was removed (see the note further down). Kept in the signature so the
// call sites don't all have to change, and because a future locality model would
// want exactly these two again.
double transfer_ms(int source_gpu, int target_gpu,
                   std::size_t bytes,
                   const Gpu& /*target*/,
                   const std::string& /*source_label*/ = {})
{
    if (bytes == 0) return 0.0;
    const double gb = bytes / (1024.0 * 1024.0 * 1024.0);
    // Source on the same GPU → near-free.
    if (source_gpu == target_gpu) return 0.5;
    // Source on a peer GPU → device-to-device transfer. It crosses BOTH cards' uplinks
    // (through the shared switch, or up to the CPU and back down), so the bottleneck is
    // the slower of the two topology paths.
    if (source_gpu >= 0) {
        const double bw = std::min(card_pcie_gbps(source_gpu), card_pcie_gbps(target_gpu));
        return kPerTransferFixedMs + gb * 1000.0 / bw;
    }
    // Source is host memory. Use the target card's real topology bandwidth.
    //
    // The cross-NUMA derate that used to live here is gone along with the pinned
    // host cache. It keyed off PinnedHostCache::pin_state(), which only ever
    // reported anything when pin_model_cache installed bilateral NUMA mirrors —
    // a path that was off by default and has now been removed. With no mirrors
    // there is no "the pinned copy is on the wrong socket" case to model: H2D
    // runs from pageable memory through the per-device PinnedStagingRing, whose
    // buffers are allocated node-local to their own device.
    const double bw = card_pcie_gbps(target_gpu);
    return kPerTransferFixedMs + gb * 1000.0 / bw;
}

double weight_load_ms(const Gpu& g, const ModelRef&,
                      std::size_t weight_bytes_estimate)
{
    if (weight_bytes_estimate == 0) return 0.0;
    // §7.6.3/§7.10.6 cost the H2D weight transfer at THIS card's CALIBRATED
    // upstream PCIe throughput — the per-switch bandwidth ledger fed by every real
    // load (component_manager §7.6.4) — falling back to the Gen3 seed until the
    // switch calibrates. A genuinely faster-loading card is cheaper to switch onto,
    // so per-switch calibration (not a fleet-wide constant) drives placement.
    const int dev = g.device().index();
    const int sw = PcieTopology::instance().switch_of(dev);
    double bpms = broker_instance().switch_raw_low(sw);         // bytes/ms, seeded
    // FLOOR AT A FRACTION OF THE PHYSICAL LINK.
    //
    // The ledger is fed per-load WALL-CLOCK throughput (measured / load_ms),
    // and load_ms is not a transfer time: a cold load includes the disk read,
    // and on a multi-lane card concurrent loads share the link. So the ledger
    // learns a number describing CONTENTION AND I/O, not bandwidth -- and the
    // scorer then avoids the card doing the most work, which sends work
    // elsewhere and keeps the bad calibration in place.
    //
    // Measured on glucose 2026-08-20. Both cards carry an IDENTICAL x16 gen3
    // link (15.76 GB/s, private uplink, contention=1), yet the 3-lane 5090 had
    // calibrated to ~0.2 GB/s and priced the same cold SDXL switch at 26027 ms
    // against the 1-lane 5070's 4706 ms. 8 of 10 cold models landed on the
    // 12 GiB card while the 30 GiB card sat with 13229 MiB admissible and
    // never filled.
    //
    // 10% is deliberately far below anything real: warm H2D measures ~2.37 GB/s
    // here (3204.9 MiB in 1416 ms), about 15% of the negotiated rate, so this
    // floor cannot over-promise against an honest sample -- it only discards
    // the ones that are queueing rather than throughput.
    if (const double ceil_bpms = PcieTopology::instance().leaf_ceiling_bpms(dev);
        ceil_bpms > 0.0)
        bpms = std::max(bpms, ceil_bpms * 0.10);
    if (bpms <= 0.0) return 25.0;
    return 25.0 + static_cast<double>(weight_bytes_estimate) / bpms;
}

// EXPECTATIONS.md §5 (2): "Maximise model residency. Models stay
// loaded until something else needs the space." When the requested
// model is already resident on this GPU, the placement scorer gets a
// large negative bonus equal to the would-be reload-over-PCIe cost,
// scaled to ms. This is what makes the scheduler prefer warm cards.
// What placing THIS stage on THIS card would save in reload time.
//
// Scored on the component the stage actually needs, not on every resident entry
// sharing its checkpoint label. Stages are placed individually (all-stage
// mobility), so for sdxl_denoise_base a card holding only the 1.5 GiB CLIP pair
// saves nothing -- text_encode already ran and its output is on the CPU. The
// label-only sum credited that card as if the bytes were useful and inflated it
// over a card that might genuinely hold the UNet.
//
// Subkind matching needs both spellings because the registry's two identity
// strings do not agree: SDXL registers family="sdxl" subkind="unet" while
// Anima/Z-Image/Flux2/Wan/LTX register family="anima" subkind="anima_dit". The
// standalone override VAE deliberately does not match a family VAE subkind --
// it registers under family="vae" as a file shared across every checkpoint, so
// it is not this checkpoint's component.
//
// Falls back to the label-only sum when the stage declares no subkind, which
// preserves the old behaviour for anything that has not been given one.
// Reload-saved ms for the components a stage DECLARED it needs, answered by
// CONTENT against this card's residency.
//
// This replaces residency_bonus(), which summed every entry whose LABEL matched
// the stage's ModelRef and then filtered by subkind string. Two problems the
// string comparison could not solve: two checkpoints whose CLIP-L is
// byte-identical are the same resident bytes but different labels, and the
// registry's identity strings disagree across families ("sdxl"+"unet" vs
// "anima"+"anima_dit") so matching needed both spellings. A payload comparison
// answers the question directly.
//
// The formula is unchanged -- the reload we would otherwise pay over PCIe --
// so only the INPUT to it changes, not the scale of the term.
double warm_bonus(const Gpu& g, const std::vector<ContentKey>& keys) {
    const std::size_t resident_bytes = g.warm_bytes(keys);
    if (resident_bytes == 0) return 0.0;
    const double gb = resident_bytes / (1024.0 * 1024.0 * 1024.0);
    return 25.0 + gb * 1000.0 / kPcieGbps;
}

// ---- layout affinity (plan step 8 / section 1.11) --------------------------
//
// With fixed per-layout slots, placing a stage of family B on a card whose
// slots hold family A does not merely cost bytes -- it ROTATES the card. The
// byte cost is already priced (evict_ms). What is not priced is that the
// rotation is a commitment: the displaced family has to come back over PCIe if
// the next arrival wants it, and a scheduler that re-decides on every arrival
// will pay that both ways, repeatedly, while making progress on neither.
//
// So cards are allowed to DRIFT toward whatever is busiest -- never pinned to a
// family -- with two guards:
//
//   HYSTERESIS. A card that has just rotated holds its commitment for a dwell
//   period. Sized against the ASYMMETRY, not the mean: measured on Sucrose,
//   LTX->SDXL is 1,242 ms and SDXL->LTX is 4,629 ms, a 3.7x spread. A dwell
//   sized on the mean is simultaneously too short to protect the expensive
//   direction and too long for the cheap one. What matters is the cost of
//   UNDOING the rotation we are about to make, so the dwell is the larger of
//   the two directions.
//
//   STARVATION. The dwell decays with the work's queue age, reaching zero at
//   kLayoutStarveMs. Without it a steady stream of family-A arrivals would keep
//   re-arming the dwell and a lone family-B job would never place -- a
//   correctness bug wearing an optimisation's clothes.
//
// SCOPE, honestly: this is a win on 12-16 GiB image-only cards and on >=48 GiB
// mixed cards. On a 32 GiB card carrying SDXL and a video family the two slot
// tables do not co-fit at all, so there is exactly one feasible layout, nothing
// for the affinity term to choose between, and the dwell guards a flip that
// cannot happen. It costs nothing there; it just does not help.
constexpr double kLayoutStarveMs = 30000.0;   // queue age at which dwell is fully forgiven

struct LayoutCommit {
    ModelFamily                           fam = ModelFamily::Unknown;
    std::chrono::steady_clock::time_point at{};
    double                                dwell_ms = 0.0;
};
std::mutex                            g_layout_mu;
std::unordered_map<int, LayoutCommit> g_layout;

// Bytes on this card belonging to families OTHER than `fam` that a rotation
// could actually displace. Pinned entries are excluded: a pin is a live stage
// reading those bytes, so they are not what this placement would cost -- and
// counting them would make a merely-busy card look permanently committed.
std::size_t foreign_family_bytes(const Gpu& g, ModelFamily fam) {
    const std::string want(family_to_string(fam));
    std::size_t n = 0;
    for (const auto& e : g.residency_snapshot()) {
        if (e.pinned) continue;
        if (e.family == want) continue;
        // Components that belong to no family (a standalone VAE, an upscaler)
        // are shared across every family and are not part of anyone's layout.
        if (e.family.empty() || e.family == "vae") continue;
        n += e.bytes;
    }
    return n;
}

// The remaining dwell this card owes its current commitment, in ms, already
// decayed by queue age. 0 when the card is uncommitted, committed to this same
// family, or has waited out its dwell.
double layout_dwell_penalty_ms(int gpu_index, ModelFamily fam, double wait_ms) {
    std::lock_guard<std::mutex> lk(g_layout_mu);
    auto it = g_layout.find(gpu_index);
    if (it == g_layout.end()) return 0.0;
    if (it->second.fam == fam) return 0.0;       // affinity: this is where it wants to be
    const double elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - it->second.at).count();
    const double remaining = it->second.dwell_ms - elapsed;
    if (remaining <= 0.0) return 0.0;
    const double forgive = wait_ms >= kLayoutStarveMs
                             ? 0.0
                             : 1.0 - (wait_ms / kLayoutStarveMs);
    return remaining * forgive;
}

// Record that this card is now committed to `fam`. Called only when the winning
// placement actually rotates the card -- re-arming the dwell on every placement
// of the family already resident would make the commitment unbounded.
void note_layout_commit(int gpu_index, ModelFamily fam, double dwell_ms) {
    std::lock_guard<std::mutex> lk(g_layout_mu);
    auto& row = g_layout[gpu_index];
    if (row.fam == fam) return;
    row.fam      = fam;
    row.at       = std::chrono::steady_clock::now();
    row.dwell_ms = dwell_ms;
    spdlog::debug("[sched] gpu {} layout -> {} (dwell {:.0f} ms)",
                  gpu_index, family_to_string(fam), dwell_ms);
}

std::atomic<bool> g_use_pfm{false};   // §S.3.1 predicted_free_ms busy-pricing toggle (default OFF)

double load_penalty(const Lane& g) {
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
    double inflight_ms = (g.busy_status() == Gpu::Busy::Busy) ? kInflightWallMs : 0.0;
    // §S.3.1 predicted_free_ms (default OFF): price a busy card by its ACTUAL remaining time
    // (expected op runtime − ms already run) instead of the flat kInflightWallMs guess. The benefit
    // (and look-ahead deferral built on it) is measured on the 8-10 GPU fleet; off-by-default here.
    if (g_use_pfm.load(std::memory_order_relaxed) && g.busy_status() == Gpu::Busy::Busy) {
        const std::string op = g.current_op();
        if (!op.empty()) {
            const double expected = global_traffic_stats().predicted_op_runtime_ms(op);
            if (expected > 0.0) inflight_ms = std::max(0.0, expected - g.current_op_running_ms());
        }
    }
    return queued * kStageWallMs + inflight_ms;
}

// Render a SCHEDULER LANE for a log line, as "lane N (cuda:M)".
//
// Every diagnostic in this file used to format a lane index with a literal
// "cuda:" prefix. Those agree only while parallel_stages == 1 on every card,
// which is why it was invisible: with two lanes on cuda:0, lane 2 IS cuda:1 and
// the log announced a placement onto "cuda:2" — an ordinal that does not exist
// on a two-card box. That is the same lane-vs-ordinal confusion 3c2c103 removed
// from 23 dispatcher sites; it survived here because logging is not type-checked.
//
// The placement itself was always correct (it indexes gpus.lane()); only the
// label lied. But a log that names a nonexistent device is worse than no log —
// it sends whoever reads it looking for a card that is not there.
std::string lane_tag(const Gpus& gpus, int lane_index) {
    if (lane_index < 0 || static_cast<std::size_t>(lane_index) >= gpus.lane_count())
        return "lane " + std::to_string(lane_index) + " (cuda:?)";
    return "lane " + std::to_string(lane_index) + " (cuda:"
         + std::to_string(gpus.lane(lane_index).card().cuda_index()) + ")";
}

// Rate-limit a per-(gpu, op) placement diagnostic to once per 30 s.
//
// place() runs once per pooled stage plus twice per tail bucket, and the driver
// drops to a 20 ms cadence whenever tail or prep work is pending — so an
// unthrottled warn inside the per-GPU loop emits (too-small cards x stages)
// lines at up to 50 ticks/s for as long as the condition holds. The two other
// diagnostics in this function already carried this idiom inline; the fit gate
// did not, which is what let it flood.
bool placement_warn_due(int gpu_index, const std::string& op_tag) {
    static std::mutex s_mu;
    static std::map<std::pair<int, std::string>,
                    std::chrono::steady_clock::time_point> s_last;
    const auto tnow = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(s_mu);
    auto& stamp = s_last[{gpu_index, op_tag}];
    if (stamp.time_since_epoch().count() == 0 || tnow - stamp >= std::chrono::seconds(30)) {
        stamp = tnow;
        return true;
    }
    return false;
}

}  // namespace

// §S.3.1 toggle the predicted_free_ms busy-pricing (default off; set from [scheduler] use_predicted_free_ms).
void set_use_predicted_free_ms(bool on) { g_use_pfm.store(on, std::memory_order_relaxed); }

Scheduler::Scheduler() = default;

PlacementDecision Scheduler::place(const Job& job, bool quiet) const {
    Schedulable s;
    const auto scheduling = job.scheduling_snapshot();
    s.job_id             = job.id();
    s.op_tag             = std::string(to_string(job.kind()));
    s.model_ref          = job.primary_model();
    s.sched_class        = job.sched_class();
    s.tier               = scheduling.tier;
    s.urgency_budget_ms  = scheduling.urgency_budget_ms;
    s.pinned_gpu         = scheduling.pinned_gpu;
    // SLA wait: measure from enqueued_at (the bot's queue-entry time, back-dated onto our clock) so a
    // re-claimed job's wait grows monotonically and crosses into Forcing — not the per-claim submit.
    const auto enqueued_at = job.timings().enqueued_at;
    if (enqueued_at.time_since_epoch().count() != 0)
        s.wait_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - enqueued_at).count();
    // expected_vram_cost is per-GPU; sample on the first online GPU as a
    // baseline AND hand the placer a re-query so mixed-arch boxes are priced
    // against the card actually being considered, not against GPU 0.
    if (Gpus::initialised() && Gpus::instance().lane_count() > 0) {
        s.expected_vram_cost = job.expected_vram_cost(Gpus::instance().card(0));
        s.vram_cost_for = [&job](const Gpu& g) { return job.expected_vram_cost(g); };
    }
    // Atomic Job: one external input (the submit payload). For Step
    // 2 we don't have its byte size here without a payload field on
    // Job; assume 4 MiB as a reasonable JPEG/PNG upper bound.
    s.inputs.push_back(Schedulable::Input{-1, 4ull * 1024 * 1024});
    s.quiet = quiet;
    return score_and_pick(s);
}

PlacementDecision Scheduler::place(const Stage& stage) const {
    return place(stage, {});
}

PlacementDecision Scheduler::place_on(const Stage& stage, int gpu_index,
                                      const std::set<int>& blocked_gpus,
                                      bool quiet) const {
    if (!Gpus::initialised() || gpu_index < 0
        || gpu_index >= static_cast<int>(Gpus::instance().lane_count()))
        return RejectReason{"grouped placement target out of range"};
    auto excluded = blocked_gpus;
    for (std::size_t i = 0; i < Gpus::instance().lane_count(); ++i)
        if (static_cast<int>(i) != gpu_index) excluded.insert(static_cast<int>(i));
    return place(stage, excluded, quiet);
}

PlacementDecision Scheduler::place(const Stage& stage,
                                   const std::set<int>& blocked_gpus,
                                   bool quiet) const {
    auto job = WorkQueue::instance().get_job_for_stage(stage.id());
    if (!job) return RejectReason{"stage owner is no longer current"};
    const auto scheduling = job->scheduling_snapshot();
    const auto state = scheduling.state;
    if (state == JobState::Done || state == JobState::Failed || state == JobState::Cancelled)
        return RejectReason{"stage owner is terminal"};
    Schedulable s;
    s.quiet        = quiet;
    s.blocked_gpus = blocked_gpus;
    s.job_id      = stage.job_id();
    s.op_tag      = stage.op_tag();
    s.model_ref   = stage.model_ref();
    // The stage's declared content keep-set, re-queried per candidate card.
    // Capturing &stage is safe: place() is synchronous and the caller owns the
    // stage for the whole call.
    s.keep_keys_for = [&stage](const Gpu& g) { return stage.keep_set(g); };
    s.sched_class = stage.sched_class();
    s.tier        = stage.service_tier();
    s.urgency_budget_ms = stage.urgency_budget_ms();
    // pinned_gpu propagates from the parent Job. The user-facing
    // ?gpu=N query param sets pinned_gpu on the GenerateJob; for
    // composite Jobs, every Stage of that Job inherits the pin so
    // the whole DAG lands on a single GPU.
    // Retain the admitted owner across scoring; a same-ID retry cannot lend
    // this stage its pin or SLA clock while placement is in progress.
    s.pinned_gpu = scheduling.pinned_gpu;
    const auto enqueued_at = job->timings().enqueued_at;
    if (enqueued_at.time_since_epoch().count() != 0)
        s.wait_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - enqueued_at).count();
    if (Gpus::initialised() && Gpus::instance().lane_count() > 0) {
        s.expected_vram_cost = stage.expected_vram_cost(Gpus::instance().card(0));
        s.vram_cost_for = [&stage](const Gpu& g) { return stage.expected_vram_cost(g); };
    }
    s.output_pixels = stage.footprint_pixels();   // 0 for non-pixel-bounded stages
    s.output_edge   = stage.footprint_edge();     // 0 for non-edge-bounded stages
    // One input per upstream OutputRef. Look up the GPU the producer stage RAN on (WorkQueue records it
    // in on_stage_started) so the placer charges a real peer-PCIe penalty and biases a consumer toward
    // its producer's card — a SOFT tiebreaker (one additive term in value()), not a hard pin: the
    // one-task-per-GPU gate already makes a busy producer card infeasible, so a consumer still spills to
    // an idle card under contention. SDXL/SD1.5 publish 1-element PLACEHOLDERS on the bus (real data
    // flows via the SdxlBaseContextRegistry) → bytes=0, transfer_ms()=0, placement byte-identical to
    // before. Only Z-Image/Flux2 publish REAL latents a cross-GPU consumer copies — that's what this
    // prices. We don't have the producer's W/H here, so estimate latent bytes from THIS (consumer)
    // stage's footprint (16ch × px/64 × 4B fp32; small flat floor for sequence-bounded text-hidden
    // inputs). A -1 producer (not yet started / unknown) falls into transfer_ms's host-pinned branch —
    // harmless, never a false peer-penalty or same-GPU bonus.
    // SDXL/SD1.5 are priced here TOO, which they were not before, and the
    // reason is the warmth fold.
    //
    // Their bus slots really are 1-element placeholders -- the tensors flow via
    // SdxlBaseContextRegistry -- so pricing the BUS payload was correctly zero.
    // But the handoff itself is real: a consumer on another card still has to
    // pull the producer's latent/image across PCIe, and charging 0 told the
    // placer that SDXL stages are free to scatter.
    //
    // That did not show up before because sdxl_finalize inherited the job's
    // UNet ModelRef and earned a phantom ~5 GiB affinity bonus, which happened
    // to pull it onto the card holding its image. Content-keyed warmth removes
    // that phantom (finalize declares an EMPTY keep-set, because it touches no
    // weights), so the locality it was accidentally getting has to become a
    // term that is actually about locality. This is the plan's "add explicit
    // input-locality scoring and only THEN drop the phantom model term".
    //
    // Still a SOFT tiebreaker -- one additive ms term in value(), not a pin.
    // The VIDEO families were missing here, and they are the ones with the
    // largest payloads on the bus. Omitting them pushed Input{gpu, 0}, and
    // transfer_ms() short-circuits on `bytes == 0` — so a peer card did not
    // merely score a smaller penalty, it scored IDENTICALLY to the card holding
    // the data. That defeats this term's whole stated purpose for keep-set-less
    // stages: WanEncodeVideoStage declares an empty keep_set and is TailDrain,
    // so warmth gives it nothing and locality was giving it nothing either,
    // while its input is a 327 MiB uint8 clip at 1280x704x121.
    // The stage's OWN family, not a prefix guess. Same reasoning as the gate
    // table below: the decomposer already decided this, and a renamed op_tag
    // silently changes the answer rather than failing to build.
    const ModelFamily fam = s.model_ref.family;
    const bool is_video =
        fam == ModelFamily::LTX || fam == ModelFamily::MinimaxH3;
    const bool real_bus_payload = is_video || fam != ModelFamily::Unknown;
    // A video clip is not an image. output_pixels for these stages is already
    // width*height*frames (Geometry::effective_pixels / tokens*1024), so the
    // per-image latent formula under-counts it badly — the clip that actually
    // crosses the bus is uint8 RGB, three bytes per pixel-frame. Price the
    // pixel-space payload for the encode/decode tails and the latent for the
    // rest; both are far closer than a flat zero.
    const std::size_t latent_bytes =
        s.output_pixels == 0        ? (8ull * 1024 * 1024)
        : (is_video && (s.op_tag.find("encode_video") != std::string::npos
                        || s.op_tag.find("vae_decode")  != std::string::npos))
                                    ? (3ull * s.output_pixels)
                                    : (16ull * (s.output_pixels / 64) * 4);
    for (const auto& ref : stage.inputs()) {
        const int producer_gpu = WorkQueue::instance().stage_exec_gpu(ref.producer_stage_id);
        s.inputs.push_back(Schedulable::Input{producer_gpu,
                                              real_bus_payload ? latent_bytes : 0});
    }
    return score_and_pick(s);
}

PlacementDecision Scheduler::score_and_pick(const Schedulable& sch) const {
    if (!Gpus::initialised()) {
        return RejectReason{"Gpus not initialised"};
    }
    auto& gpus = Gpus::instance();
    if (gpus.lane_count() == 0) {
        return RejectReason{"no GPUs available"};
    }

    // ---- per-decision VRAM snapshot memo -----------------------------------
    // snapshot() takes the registry lock, deep-copies AND re-scores every
    // resident entry, then sorts the result. Five independent consumers in
    // this function each wanted one per GPU — the keeper-warm reconcile, the
    // cross-checkpoint payload map, the pixel-capacity gate, the resident-
    // request credit, and the eviction-cost build — so a single place() call
    // on an N-GPU fleet paid ~3N snapshots. place() runs per ready stage per
    // scheduler tick, so that cost lands on the hot path.
    //
    // Memoizing per call makes the decision MORE coherent rather than less:
    // this function already samples registry state per-GPU without any
    // fleet-wide lock (see the accepted-by-design race note below), and now
    // every consumer within one decision reasons about the same instant for a
    // given card instead of three different ones.
    using VramSnapVec = std::vector<ResidentComponent>;
    std::vector<VramSnapVec> snap_cache(gpus.lane_count());
    std::vector<char>        snap_taken(gpus.lane_count(), 0);
    auto gpu_snapshot = [&](std::size_t idx) -> const VramSnapVec& {
        static const VramSnapVec kEmpty;
        if (idx >= gpus.lane_count()) return kEmpty;
        if (!snap_taken[idx]) {
            snap_taken[idx] = 1;
            snap_cache[idx] = gpus.lane(static_cast<int>(idx)).card().residency_snapshot();
        }
        return snap_cache[idx];
    };

    // Spec §7.9: reconcile the fleet keeper-lease against current residency + heat,
    // so the eviction-candidate build below protects the top-N hot models
    // (evict-LAST). Warm copy = first resident GPU per logical model.
    {
        std::unordered_map<std::string, std::pair<int, std::uint64_t>> warm;
        for (std::size_t i = 0; i < gpus.lane_count(); ++i) {
            for (const auto& e : gpu_snapshot(i))
                if (!e.label.empty() && !warm.count(e.label))
                    warm[e.label] = {static_cast<int>(i), e.bytes};
        }
        const double now_ms = static_cast<double>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
        foxburrow::broker_instance().reconcile_keepers(now_ms, warm);
    }

    // Validate the pin's explicit configuration errors up front. A valid pin
    // restricts the candidate set below; it never bypasses feasibility.
    if (sch.pinned_gpu) {
        const int idx = *sch.pinned_gpu;
        if (idx < 0 || idx >= static_cast<int>(gpus.lane_count())) {
            return RejectReason{"pinned_gpu out of range"};
        }
        auto& lane_g = gpus.lane(idx);
        auto& g = lane_g.card();
        if (g.power_status() != Gpu::Power::Online) {
            return RejectReason{"pinned_gpu offline"};
        }
        // A pin must NOT override the card's deny_ops (defense-in-depth alongside
        // the HTTP gate): tag pinned to a deny_ops=tag card is rejected, never run.
        if (!gpu_op_allowed(idx, sch.op_tag)) {
            // Wording matters (F5): "denies op" classifies Capacity (routing
            // miss → re-route). A USER PIN to a card that cannot run the op
            // is a deterministic config error, so it must not carry that
            // token — the bot should terminalise, not bounce it forever.
            return RejectReason{"pinned_gpu cannot run op " + sch.op_tag
                                + " (user pin; invalid for this op)"};
        }
    }

    Placement best;
    best.gpu_index = -1;
    std::string last_reason = "no GPU passed gates";
    // §7.10.3 value() argMAX placement. Feasibility (the gates below) is the HARD
    // filter; value() only RANKS the feasible candidates by signed-ms
    // (−switch_cost + heat), ties broken by bridge-spread (least-loaded card). The
    // forced ladder overrides on urgency (argmin-externality). Parallel arrays:
    // the ValueCandidate (ranker input), the ForceCandidate (externality), and the
    // eviction plan to execute on whichever card wins.
    std::vector<foxburrow::ValueCandidate> vcands;
    std::vector<foxburrow::ForceCandidate> fcands;
    // The parallel eviction-plan array is GONE. It carried a per-card victim
    // subset computed during scoring and handed to whichever card won -- and
    // nothing ever read it, because Placement::eviction_plan was write-only.
    // With fixed per-layout slots there is nothing for it to carry anyway: the
    // victim is the occupant of the slot being claimed, so it is decided at the
    // moment of the load rather than pre-planned at placement.

    // Per-card pixel ceiling — SAME basis as the submit-time wont_fit gate
    // (Dispatcher::pixel_limits): output pixels a GPU can host after full
    // eviction (minus pinned), keeping ONE resident model component. PER-FAMILY:
    // a Z-Image / Flux2 job must be sized with the DiT Bpp + the DiT resident
    // reserve, NOT SDXL's UNet Bpp + 5 GiB UNet reserve — applying SDXL's
    // ~5 GiB carve-out and 1280 Bpp to a streamed-DiT job under-counted the
    // pixels a card could host and falsely hard-skipped cards that fit (an
    // own-family deadlock on small cards). The family is read once from the
    // stage op_tag prefix; the resident-component match + the keep-reserve +
    // the Bpp all switch together. Mirrors stage_decomposers.cpp's per-family
    // streamed-DiT feasibility sizing so the gate and stage math agree.
    //
    //   family       keep-reserve component            Bpp
    //   sdxl         resident UNet (or 5 GiB fallback)  kSdxlUnetGateBpp
    //   zimage       resident s3_dit (or fallback)      kZImageDitGateBpp
    //   flux2        streamed DiT peak (flux2_dit)      kFlux2DitGateBpp
    // Anima (Cosmos-Predict2-2B) is a RESIDENT-load family (no block-streaming): the
    // whole DiT+Qwen+VAE stack stays co-resident, so it gets its OWN keep-reserve
    // (the full stack) + Bpp. Without this branch anima_* op_tags fell through to
    // GateFam::Sdxl — a 5 GiB phantom-UNet reserve + SDXL Bpp — which mis-sized the
    // per-card pixel ceiling and could hard-skip cards that actually fit (the wedge).
    // Wan (video) is a resident-load family too, but its footprint is sized by
    // EFFECTIVE pixels (width × height × latent frames), not image area — see
    // vram_coeff::kWanDitGateBpp. WanDitSampleStage::footprint_pixels() reports
    // in the same unit, so this gate and the stage agree by construction.
    // ONE TABLE, one row per family. This was an enum plus FIVE parallel
    // conditional chains keyed by it -- keep_family, keep_subkind,
    // keep_fallback, gate_bpp, and the streamed test inside the capacity lambda
    // -- so adding a family meant five edits in five places and forgetting one
    // was silent. That is not hypothetical: anima_* had no branch and fell
    // through to the SDXL row, taking a 5 GiB phantom-UNet reserve and SDXL's
    // coefficient, which mis-sized the pixel ceiling and hard-skipped cards that
    // actually fit. A missing row now costs the SDXL default too -- but there is
    // one row to add rather than five, and the columns cannot disagree.
    struct GateProfile {
        ModelFamily fam;        // matched against the stage's OWN ModelRef
        const char* family;     // residency family
        const char* subkind;    // residency subkind holding the keep-reserve
        std::size_t fallback;   // keep-reserve when nothing is resident yet
        double      bpp;        // bytes per output pixel
        // Use the CONSTANT keep-reserve rather than ratcheting it up from what
        // is resident. Only Flux2, and that is the pre-existing behaviour
        // preserved exactly -- this table is a refactor and must not change what
        // the gate decides.
        //
        // The distinction is genuinely per-family and not simply "does it
        // stream": Z-Image, LTX and H3 stream too, but their resident window is
        // a fair basis for the reserve, whereas Flux2's is so much smaller than
        // its file that ratcheting from it under-reserves. Widening this flag is
        // a real behaviour change and wants its own measurement, not a tidy-up.
        bool        constant_reserve;
    };
    static constexpr GateProfile kGateProfiles[] = {
        {ModelFamily::ZImage,    "zimage", "s3_dit",    vram_coeff::kZImageDitReserveBytes, vram_coeff::kZImageDitGateBpp, false},
        {ModelFamily::Flux2,     "flux2",  "flux2_dit", vram_coeff::kFlux2DitReserveBytes,  vram_coeff::kFlux2DitGateBpp,  true },
        {ModelFamily::Anima,     "anima",  "anima_dit", vram_coeff::kAnimaStackReserveBytes,vram_coeff::kAnimaDitGateBpp,  false},
        {ModelFamily::LTX,       "ltx",    "ltx_dit",   vram_coeff::kLtxDitReserveBytes,    vram_coeff::kLtxDitGateBpp,    false},
        {ModelFamily::MinimaxH3, "h3",     "h3_dit",    vram_coeff::kH3DitBytesNvfp4,       vram_coeff::kH3DitGateBpp,     false},
        {ModelFamily::Unknown,   "sdxl",   "unet",      vram_coeff::kSdxlUnetReserveBytes,  vram_coeff::kSdxlUnetGateBpp,  false},
    };
    // MATCH ON THE STAGE'S OWN ModelRef, not on an op_tag prefix.
    //
    // The family is already decided -- the decomposer stamped it when it built
    // the stage -- so re-deriving it from a string here is a second, weaker
    // answer to a question already answered. The plan calls this out because the
    // failure mode is silent and severe: a mis-typed or renamed prefix does not
    // fail to compile, it picks the WRONG ROW, and the wrong row is a different
    // keep-reserve and a different coefficient. That is exactly how anima_* came
    // to take SDXL's 5 GiB phantom-UNet reserve.
    //
    // The last row is the default and matches nothing by family (Unknown), which
    // keeps SDXL's behaviour for anything unclassified.
    const GateProfile* prof = &kGateProfiles[std::size(kGateProfiles) - 1];
    for (const auto& p : kGateProfiles) {
        if (p.fam != ModelFamily::Unknown && p.fam == sch.model_ref.family) { prof = &p; break; }
    }
    const std::size_t keep_fallback = prof->fallback;   // (family/subkind no longer read: host_pixels takes no keep-reserve)
    const double      gate_bpp      = prof->bpp;
    // `assume_idle` = ignore OTHER jobs' transient stage pins, answering "could this
    // card ever host this stage" rather than "is it free this instant".
    //
    // SdxlComponentOwner pins a stage's components only for the DURATION of that
    // stage (component_manager.cpp: release -> pin(false) on finish), so a pinned
    // entry means "busy right now", NOT "permanently reserved". Charging those
    // bytes against capacity made a BUSY card look like a card that is too SMALL —
    // a 640x640 video was refused "resolution too large" on a 15.8 GiB card because
    // an SDXL UNet happened to be mid-forward on it. The genuinely permanent terms
    // (the card's reserved_vram, our own family's keep-reserve, and the pinned
    // WORKSPACE) are counted in both modes.
    auto gpu_pixel_capacity = [&](int idx, bool assume_idle = false) -> std::size_t {
        auto& gg = gpus.lane(idx).card();
        // One way this gate cannot be evaluated now: the card has no carved
        // arena, reported as 0 and meaning "unknown → do not gate". The second
        // case this used to guard against -- cudaMemGetInfo returning nothing,
        // observed on WSL2 -- cannot arise: we no longer ask the driver, we
        // report our own carve.
        // ONE implementation, on the card. This lambda used to carry its own
        // copy of the arithmetic that Dispatcher::worker_generate_pixels also
        // carries -- same inputs, same formula, free to drift, and they did:
        // the dispatcher counted stage pins in a ceiling it calls STATIC, so
        // the advertised maximum resolution fell while a card was busy while
        // placement used a different number. Both now call Gpu::host_pixels.
        //
        // The only per-family input left here is the keep-reserve, which is a
        // question about the MODEL rather than about the card: for Flux2 the
        // DiT is block-streamed (resident bytes << file), so the streamed-peak
        // constant is right and must not be ratcheted up from the small
        // resident window; for SDXL and Z-Image the UNet/DiT is fully resident,
        // so the measured resident bytes are the truth when present.
        // host_pixels deliberately does NOT subtract a keep-reserve (gpu.cpp: a
        // reservation for work that has not arrived is evictable); the snapshot
        // scan that used to compute one here was dead work.
        return gg.host_pixels(gate_bpp, /*keep_reserve=*/0, keep_fallback, assume_idle);
    };
    // A pixel-bounded job is placed ONLY on a GPU big enough to host it; a
    // too-small GPU is hard-skipped (never OOM'd). output_pixels==0 (text
    // encode, tag, finalize) fits everywhere.
    // The OPERATOR's per-card ceiling, independent of the VRAM-derived capacity
    // above: `max_output_edge` is documented and parsed per [GPU-<uuid>] and in
    // [defaults], and until now NOTHING read the per-card value — three comments
    // claimed it "gates placement" while only the fleet-wide MAXIMUM was applied,
    // at submit. So the shipped example's asymmetric fleet (one card 4096, one
    // 2048) would happily place a 4096 stage on the 2048 card whenever that card
    // won on load and residency. Unset (0) means no INI, which keeps the gate off.
    auto card_allows_edge = [&](int idx) -> bool {
        if (sch.output_edge == 0) return true;
        const int cap = gpus.lane(idx).card().max_output_edge();
        return cap <= 0 || sch.output_edge <= static_cast<std::size_t>(cap);
    };
    // THE STRUCTURAL VRAM GATE. Never accept a job onto a card that cannot run
    // it even after evicting everything evictable.
    //
    // can_ever_fit asks the arena for its CEILING -- every byte it could hand
    // out with all unpinned tenants displaced, all lane bands drained and the
    // workspace reclaimed -- not for what happens to be free this instant. The
    // two answers differ in exactly the case that matters: a card that is
    // merely BUSY must accept the job and evict, while a card that is too
    // SMALL must reject it so the job reroutes to one that is not.
    //
    // Deciding this on free-right-now instead conflates them, and the failure
    // mode is expensive: the job is placed, runs partway, and OOMs with work
    // already done, the user already charged, and no reroute left to take.
    // Rejecting here costs a placement retry and nothing else.
    auto card_vram_feasible = [&](int idx) -> bool {
        const Gpu& card = gpus.lane(idx).card();
        // Device-dependent: LTX's Gemma is 8.87 GiB packed on Blackwell and
        // ~24 GiB dequantised on Ada, so ask per candidate rather than charging
        // one card's figure to every card.
        const std::size_t need =
            sch.vram_cost_for ? sch.vram_cost_for(card) : sch.expected_vram_cost;
        if (need == 0) return true;
        return card.can_ever_fit(need);
    };

    auto card_fits = [&](int idx) -> bool {
        return card_allows_edge(idx)
            && card_vram_feasible(idx)
            && (sch.output_pixels == 0
                || sch.output_pixels <= gpu_pixel_capacity(idx));
    };
    // Would it fit once the card is idle? Distinguishes "wait your turn" from
    // "this card can never do this", which are opposite outcomes: the first must
    // queue, the second must fail.
    auto card_fits_when_idle = [&](int idx) -> bool {
        // The edge ceiling is policy, not pressure — an idle card does not gain
        // permission, so "can never do this" is the correct verdict for it and
        // the caller must fail rather than queue. The VRAM ceiling behaves the
        // same way: it already assumes everything evictable is gone, so going
        // idle cannot improve it.
        return card_allows_edge(idx)
            && card_vram_feasible(idx)
            && (sch.output_pixels == 0
                || sch.output_pixels <= gpu_pixel_capacity(idx, /*assume_idle=*/true));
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
    // idle-first HARD FILTER DELETED (code_design): one-task-per-GPU is now the
    // broker occupancy conjunct in the per-GPU loop below; idle-PREFERENCE is
    // emergent from the value() spill_self term.

    // §7.6.2 cross-checkpoint content residency: learn M's per-component payloads
    // (→ bytes) from wherever M is resident across the fleet. A candidate card that
    // holds the SAME content under a DIFFERENT checkpoint (the stock CLIP / VAE
    // shared across SDXL checkpoints) then counts that component as already resident
    // in `effective_cost` below — so the switch only transfers the genuinely-missing
    // bytes. Empty when M has never loaded (fully cold) → label residency stands
    // alone. Hoisted out of the per-card loop (it's card-independent). Keyed by the
    // payload's hex (no Digest128 std::hash needed); reads the STORED payload only.
    std::unordered_map<std::string, std::size_t> m_payload_bytes;
    if (!sch.model_ref.label.empty()) {
        for (std::size_t gi = 0; gi < gpus.lane_count(); ++gi) {
            for (const auto& e : gpu_snapshot(gi))
                if (e.label == sch.model_ref.label && e.payload.valid())
                    m_payload_bytes.emplace(e.payload.digest.hex(), e.bytes);
        }
    }

    // §7.2.1 C·speed: per-GPU compute throughput (SMs × clock) as the time-dilation
    // proxy for predicted runtime (§7.10.2 tput_scale) — a faster GPU saves wall-time
    // vs the fleet, so it earns positive speed value. Fleet-max-normalised: the fastest
    // card gets the full kSpeedRefMs bias, slower cards proportionally less.
    double fleet_max_tput = 1.0;
    for (std::size_t gi = 0; gi < gpus.lane_count(); ++gi) {
        const auto& gp = gpus.lane(static_cast<int>(gi)).card();
        if (gp.power_status() != Gpu::Power::Online) continue;
        const double t = static_cast<double>(gp.properties().multiProcessorCount);
        if (t > fleet_max_tput) fleet_max_tput = t;
    }
    constexpr double kSpeedRefMs = 2000.0;   // speed-bias reference scale

    // §7.2.1 C·speed REACHABILITY factor.
    //
    // The raw proxy above is SM count, which measures the silicon a card HAS, not
    // the throughput this op can actually reach on it. Those differ whenever a
    // family's fast path needs hardware the card lacks: FP8 E4M3 tensor cores
    // arrived with sm_89, so on Ampere the Anima/Wan kernels fall back to bf16
    // SDPA and the fp8 projection GEMM is skipped entirely.
    //
    // Left uncorrected this is not merely imprecise, it is backwards. Maltose's
    // 3090 Ti has 84 SMs against 48 on a 5070, so the proxy rates it the fastest
    // card in the box and hands it the full speed bias — steering Anima onto the
    // ONE card that just lost both fp8 fast paths, in preference to the cards
    // that have them.
    //
    // The discounts are deliberately coarse: sage's published win runs ~15% at
    // 1024² and grows toward ~50% at 2048², and Anima additionally loses the fp8
    // GEMM while Wan does not. They are a correction for a proxy, not a
    // measurement — the honest long-term fix is to score from observed
    // per-family throughput, which queue_stages already records.
    constexpr double kNoFp8AnimaScale = 0.65;   // loses sage AND the fp8 GEMM
    // kNoFp8WanScale (0.75, "loses sage only") went with the Wan family.
    auto capability_tput_scale = [](const Gpu& gpu, ModelFamily fam) -> double {
        // FP8 E4M3 tensor cores: sm_89 (Ada) and newer. Mirrors the runtime gates
        // in fp8::has_fp8_tensorcores() and sage_fp8_supported().
        //
        // Keyed on the stage's family rather than an op_tag prefix, for the same
        // reason as the gate table: the family is already known and a string
        // match is a second answer that can silently disagree.
        if (gpu.compute_capability() >= 89) return 1.0;
        if (fam == ModelFamily::Anima) return kNoFp8AnimaScale;
        return 1.0;
    };
    bool deferred_busy = false;              // one-task-per-GPU occupancy: a busy-skip => transient defer

    // audit (accepted-by-design race): this loop samples available_bytes()/snapshot()/busy_status()/
    // pending_work() at different instants on the driver thread while runner threads mutate residency/
    // busy state, so a card can flip busy/full between the gate check and the eviction-cost math →
    // transient mis-placement / a little extra eviction. NOT snapshotted on purpose: admission
    // re-checks downstream (admit_activation + with_oom_recovery is the physical fence), so any
    // mis-score self-corrects on the next round. A per-candidate snapshot would only tighten cosmetics.
    for (std::size_t i = 0; i < gpus.lane_count(); ++i) {
        if (sch.pinned_gpu && static_cast<int>(i) != *sch.pinned_gpu) continue;
        auto& ln = gpus.lane(static_cast<int>(i));
        auto& g = ln.card();
        if (g.power_status() != Gpu::Power::Online) {
            last_reason = "all candidates offline";
            continue;
        }
        // Committed to ANOTHER job's pipeline (driver's one-active-job hold). Skipping
        // it here is what stops the re-place loop: with this card out of the running the
        // scorer picks one of the genuinely free cards instead of re-recommending the
        // card the gate is about to reject. Transient — the hold clears when that job
        // finishes, so the stage stays pooled rather than failing.
        if (!sch.blocked_gpus.empty()
            && sch.blocked_gpus.count(static_cast<int>(i)) > 0) {
            deferred_busy = true;
            last_reason = lane_tag(gpus, static_cast<int>(i)) + " committed to another job (transient)";
            continue;
        }
        if (g.defragging()) {
            // Sub-second teardown+rebuild; re-wakes via set_defragging(false). Mark the
            // reject TRANSIENT (deferred_busy) so the stage stays Pooled and retries,
            // instead of a STRUCTURAL reject that hard-fails the whole DAG over a 1-3s
            // quarantine. (Genuine offline stays structural → the bot reroutes.)
            deferred_busy = true;
            last_reason = lane_tag(gpus, static_cast<int>(i)) + " defragging (transient)";
            continue;
        }
        // §5.2 priority-at-admission, in miniature. Runs 167-170: every job
        // that died to the wire was a non-video stage placed onto the card a
        // video-class grant was squeezing — the stage OOMed against a card
        // packed to single-digit MiB, or the video preempt destroyed it.
        // A card holding a big grant from ANOTHER family is not a candidate
        // at all. Transient: the grant releases with its stage and the card
        // returns to the pool. Same-family co-residency is untouched (the
        // book's own arithmetic governs it), so SDXL-beside-SDXL still packs.
        {
            const auto [grant_bytes, grant_fam] =
                foxburrow::planner_largest_grant(g.cuda_index());
            constexpr std::size_t kExclusiveGrantBytes = 8ull << 30;
            if (grant_bytes >= kExclusiveGrantBytes && !grant_fam.empty()
                && grant_fam != family_to_string(sch.model_ref.family)) {
                deferred_busy = true;
                last_reason = lane_tag(gpus, static_cast<int>(i)) + " held by "
                              + grant_fam + " grant of "
                              + std::to_string(grant_bytes >> 20)
                              + " MiB (transient)";
                continue;
            }
        }
        // deny gate FIRST. A denied card is not a candidate at all, so fit-testing
        // it only produces misleading "won't fit on cuda:N" lines for a card that was
        // never eligible — which is exactly what made the video refusals hard to read
        // (the 4070 denies every wan_* stage, yet dominated the log).
        // deny_ops: never auto-route a denied op here (e.g. tag → a deny_ops=tag
        // card). This is the auto-route counterpart to the pinned-branch + HTTP gate.
        if (!gpu_op_allowed(static_cast<int>(i), sch.op_tag)) {
            last_reason = lane_tag(gpus, static_cast<int>(i)) + " denies op " + sch.op_tag;
            continue;
        }

        // Per-card fit gate: never place a pixel-bounded job on a GPU too
        // small to hold it (it would OOM). When no idle GPU fits, the job
        // falls through to a busy FITTING GPU below and queues behind it.
        if (!card_fits(static_cast<int>(i))) {
            // BUSY vs TOO SMALL. If it would fit on this card once idle, the card is
            // merely occupied — defer so the stage QUEUES behind the running work and
            // evicts it when its turn comes, exactly like any other family switching
            // onto a card. Reporting that as a permanent "resolution too large"
            // terminalized jobs that would have run fine moments later.
            const bool idle_fits = card_fits_when_idle(static_cast<int>(i));
            // Throttled per (gpu, op), like the two sibling diagnostics below.
            // A stage that does not fit stays Pooled and re-enters place() every
            // tick, so this warned on every too-small card on every tick — tens
            // of lines per second for as long as the fitting card stayed busy.
            if (placement_warn_due(static_cast<int>(i), sch.op_tag)) {
                spdlog::warn("[{}] fit gate {} {}: needs {} px, capacity {} px "
                             "(idle capacity {} px, gate_bpp={:.0f})",
                             lane_tag(gpus, static_cast<int>(i)),
                             idle_fits ? "DEFERRED (busy)" : "REFUSED (too large)",
                             sch.op_tag, sch.output_pixels,
                             gpu_pixel_capacity(static_cast<int>(i)),
                             gpu_pixel_capacity(static_cast<int>(i), true), gate_bpp);
            }
            if (idle_fits) {
                deferred_busy = true;
                last_reason = lane_tag(gpus, static_cast<int>(i)) + " busy (transient)";
            } else {
                last_reason = "won't fit on " + lane_tag(gpus, static_cast<int>(i))
                            + " (resolution too large for this GPU)";
            }
            continue;
        }

        // ONE TASK PER GPU = broker occupancy (concurrency_slots=1, §F.2.6): a non-tagger
        // stage is INFEASIBLE on a busy/queued card. code_design deletes the separate
        // idle-first HARD FILTER — idle-PREFERENCE is now emergent from the value()
        // spill_self term, and the hard one-task-per-GPU survives as THIS occupancy
        // conjunct. The tagger ("tag") is the sole overlap exception (dedicated MemPool).
        // When ALL capable cards are busy, no candidate is found and the job DEFERS
        // (transient) to wait for a free card.
        if (sch.op_tag != "tag") {
            if (ln.busy_status() == Gpu::Busy::Busy) {
                last_reason = "all capable GPUs busy (one-task-per-GPU; deferring for a free card)";
                deferred_busy = true;
                continue;
            }
            if (ln.pending_work() > 0) {
                last_reason = "all capable GPUs have queued work (one-task-per-GPU; deferring)";
                deferred_busy = true;
                continue;
            }
        }

        // CARD VIDEO-STATE GATE (mirror of co_resident_admit — mobile stages
        // bypass accept, so the state is re-checked at placement; one test,
        // both sites call the same Gpu::card_accepts_family). A stage of a job
        // ALREADY committed here is exempt on a DRAINING card only: finishing
        // in-flight image work is what DRAINING is for — but once the card is
        // VIDEO the committed image job's remaining stages place elsewhere
        // (inputs cached, they migrate). Applies to ALL generate stages, not
        // just heavy ones: a light image tail hopping onto a VIDEO card is
        // deliberately gone (owner: do not spend effort saving SDXL there).
        {
            const auto sfam = sch.model_ref.family;
            if (sfam != ModelFamily::Unknown && !g.card_accepts_family(sfam)
                && !(g.video_state() == Gpu::CardVideoState::Draining
                     && !sch.job_id.empty() && g.job_committed(sch.job_id))) {
                deferred_busy = true;
                last_reason = lane_tag(gpus, static_cast<int>(i))
                            + " card video-state refuses this family (transient)";
                continue;
            }
        }

        // LANE OVER-SUBSCRIPTION GATE (owner req 2026-08-11: the burrow must
        // reject/hold work past what it can actually seat). The one-task-per-
        // LANE rule above still lets `parallel_stages` heavy stages run at once
        // on one card, and N concurrent denoise UNets over-subscribe VRAM — the
        // parallel-4 pileup that squeezes the card and yields a NaN latent. A
        // heavy stage's book grant IS held for its whole forward, so
        // planner_headroom sees the concurrent lanes: cap the family-peak
        // stages to what the card's remaining book room can hold. This DEFERS
        // (the stage stays Pooled and queues for a lane to free) — never
        // corrupts, and can't wedge (the authority gate's 2 s bounce is the
        // backstop, and an idle card has full headroom so always passes). Only
        // the compute-heavy family peaks are gated; light stages (text_encode,
        // vae_decode) are cheap and must not serialize.
        {
            const std::string_view ot = sch.op_tag;
            const bool heavy = ot.find("denoise") != std::string_view::npos
                            || ot.find("dit")     != std::string_view::npos
                            || ot.find("sample")  != std::string_view::npos;
            if (heavy) {
                const int dev = g.cuda_index();
                // The cross-class exclusion + in_video_dwell block that lived
                // here is GONE: the card-state gate above is the one test.
                const std::size_t ceil = foxburrow::planner_discounted_ceiling(dev);
                if (ceil > 0) {
                    // Headroom = discounted ceiling less one working set per
                    // DISTINCT committed model on this card — the SAME accounting
                    // co_resident_admit uses, NOT the book. The book releases a
                    // grant between a job's stages while the job still HOLDS the
                    // card for its whole life (an LTX job commits ~21 GiB but its
                    // text_encode grant is only ~11 GiB): reading the book here
                    // placed a mobile SDXL denoise onto an LTX card during that
                    // gap, and the DiT's 17.7 GiB peak then OOM-killed the
                    // co-resident SDXL (run228 dead=35). Committed-model headroom
                    // sees the whole LTX commit and defers the SDXL denoise off
                    // the card.
                    // SELF-EXCLUDED, exactly like the accept gate (deep-audit
                    // H3/GSS-1): with the per-job ws terms, including the
                    // placing job's own commitment made this mirror demand
                    // one workspace MORE than the gate that admitted it —
                    // every job admitted inside that last ws was permanently
                    // unplaceable (glucose: 300 s watchdog reaps + a user
                    // cancel, starting 92 s after the ee5e88b boot).
                    std::set<std::string> distinct;
                    std::size_t used = 0;
                    for (const auto& [f, m] : g.committed_slots(sch.job_id)) {
                        const std::string key = m.empty() ? f : m;
                        if (distinct.insert(key).second) {
                            used += foxburrow::planner_family_working_set(
                                dev, f.c_str());
                        } else {
                            // Repeat commits of one model share weights,
                            // not workspace — the same gated term the
                            // accept gate and the advert carry (r-gf B1):
                            // without it this mirror saw (N-1)·ws more
                            // headroom than the gate that authorised the
                            // commits.
                            const auto fm =
                                foxburrow::planner_measured_working_set(
                                    dev, f.c_str());
                            if (fm.samples >= foxburrow::kWsMinSamples)
                                used += fm.workspace_bytes;
                        }
                    }
                    const std::size_t head = ceil > used ? ceil - used : 0;
                    const std::string fam =
                        std::string(family_to_string(sch.model_ref.family));
                    // A job already committed HERE is paid for — the
                    // self-double-charge the base-prefix match used to cover
                    // (a LoRA'd LTX job's "#lora:" ref vs its "#bake=" commit
                    // key pooling until the 300 s watchdog) is now handled by
                    // excluding the job's OWN commitment via job_id above, so
                    // the prefix match is gone (r-w1 GP-3): it could ride a
                    // PEER's different bake of the same stem. A cross-spelling
                    // same-model peer is charged w+ws instead of ws —
                    // conservative (deferral), never an OOM.
                    const std::string self_key =
                        sch.model_ref.label.empty() ? fam : sch.model_ref.label;
                    // EXACT key, mirroring the accept gate (r-w1 GP-3):
                    // with self excluded from distinct this flag means "a
                    // PEER of exactly my decorated model is committed here"
                    // — the base-prefix match it replaced could ride a
                    // DIFFERENT bake of the same stem, under-charging by a
                    // whole UNet (w+2ws granted against a real 2w+2ws).
                    // Pre-self-exclusion that error was conservative; the
                    // exclusion flipped its sign, so the loose match goes.
                    // Whether THIS job itself is committed on this card is
                    // asked directly (the stall-breaker).
                    const bool self_committed = distinct.count(self_key) > 0;
                    const bool self_here =
                        !sch.job_id.empty() && g.job_committed(sch.job_id);
                    const auto mm = foxburrow::planner_measured_working_set(
                        dev, fam.c_str());
                    const bool ws_measured =
                        mm.samples >= foxburrow::kWsMinSamples;
                    // SELF-COMMITTED IS NOT FREE (r-pw B3): the weights are
                    // paid for, the stage's workspace is not — need=0 here
                    // is the door N concurrent same-model denoises came
                    // through onto sucrose's budget wall (18 s decodes).
                    // The stage rides its own job's charge only for the
                    // weights; its transient demand is charged like any
                    // concurrent peer's.
                    std::size_t need = self_committed
                        ? (ws_measured ? mm.workspace_bytes : 0)
                        : foxburrow::planner_family_working_set(dev,
                                                                fam.c_str());
                    // WARM CREDIT (2026-09-02, r-wc B4 — THIS gate is the
                    // one that bounced hires stages off their warm card):
                    // the job's commitment moved with its previous stage
                    // (recommit_on_take_), so self_committed reads false on
                    // the card that just ran its base while every weight it
                    // needs is still resident there. Credit the bytes the
                    // stage would actually pin, floored at the measured
                    // workspace. The ref's decoration hides the bake sig,
                    // so only an UNDECORATED (clean) ref can resolve its
                    // stack label — a decorated one credits nothing rather
                    // than guessing (its components are baked-labelled).
                    if (!self_committed && need > 0 && ws_measured
                        && self_key.find('#') == std::string::npos) {
                        const std::size_t warm =
                            g.warm_model_bytes(fam, self_key);
                        const std::size_t floor_ws =
                            std::min(need, mm.workspace_bytes);
                        need -= std::min(warm, need - floor_ws);
                    }
                    if (head < need) {
                        // STALL-BREAKER (deep-audit H3, owner rule "accepted
                        // work never waits"): a job COMMITTED ON THIS CARD
                        // already paid this charge at its accept — refusing
                        // its own placement re-checks the same inequality
                        // against a ceiling that DRIFTS (squeeze/unsettled),
                        // and two of the four measured deadlock episodes
                        // were pure drift (headroom 0). This only keeps the
                        // card a CANDIDATE — the eviction-aware scorer still
                        // picks, and the byte backstop is can_ever_fit plus
                        // the allocator's retry ladder (nothing reserves
                        // ahead — r-w1 GP-4 correction).
                        if (self_here) {
                            // Log throttled like every other placement warn
                            // (r-w1 GP-2, the 50-ticks/s rationale at
                            // placement_warn_due); the BYPASS itself is
                            // unconditional — only the line is paced.
                            if (!sch.quiet
                                && placement_warn_due(static_cast<int>(i),
                                                      sch.op_tag))
                            spdlog::info("[placement] stall-breaker: job {} "
                                         "is committed on cuda:{} — placing "
                                         "despite headroom {} MiB < need {} "
                                         "MiB (ceiling drift)",
                                         sch.job_id, dev, head >> 20,
                                         need >> 20);
                        } else {
                            deferred_busy = true;
                            last_reason = lane_tag(gpus, static_cast<int>(i))
                                + " committed headroom " + std::to_string(head >> 20)
                                + " MiB < " + fam + " " + std::to_string(need >> 20)
                                + " MiB (over-subscription; transient)";
                            continue;
                        }
                    }
                }
            }
        }

        // Eviction-aware placement: how much would running here cost in
        // displaced weights? The scorer weights that so a "tight free, big
        // evictable" card competes fairly with a "roomy free, nothing to evict"
        // card. Without it the scorer hardcoded evict=0 and would route to a
        // 1300-MiB-free card with a 6-GiB-free card right next to it, then OOM
        // mid-stage.
        double evict_ms = 0.0;
        const bool has_residency = g.has_residency();
        // Already-resident bytes of the REQUESTED model on this GPU.
        // `expected_vram_cost` is the total job footprint (weights +
        // activations); when the weights are ALREADY here we don't have
        // to re-allocate them. Without this adjustment the deficit math
        // double-counts the resident UNet, marks the card as "won't fit
        // even with full eviction", and the placement scorer drives the
        // job to a card without the model — the opposite of UNet+LoRA
        // co-location (EXPECTATIONS §5).
        std::size_t resident_request_bytes = 0;
        if (!sch.model_ref.label.empty() && has_residency) {
            const auto& snap = gpu_snapshot(i);
            std::unordered_set<std::string> credited;   // payload hexes credited (dedup)
            // (1) M's OWN components resident here, by label (works even with no
            //     payloads populated — the always-correct baseline).
            for (const auto& e : snap) {
                if (e.label == sch.model_ref.label) {
                    resident_request_bytes += e.bytes;
                    if (e.payload.valid()) credited.insert(e.payload.digest.hex());
                }
            }
            // (2) cross-checkpoint: M's components whose CONTENT is already resident
            //     here under a DIFFERENT label (stock CLIP/VAE), each credited once.
            if (!m_payload_bytes.empty()) {
                for (const auto& e : snap) {
                    if (e.label == sch.model_ref.label || !e.payload.valid()) continue;
                    const std::string h = e.payload.digest.hex();
                    auto it = m_payload_bytes.find(h);
                    if (it != m_payload_bytes.end() && credited.insert(h).second)
                        resident_request_bytes += it->second;
                }
            }
        }
        // Price against THIS candidate, not against GPU 0. For a device-dependent
        // cost (LTX Gemma: 8.87 GiB packed on Blackwell, ~24 GiB dequantised on
        // Ada) the sampled scalar is the wrong card's number, and charging it here
        // deferred ltx_text_encode forever on the only card that could run it.
        const std::size_t card_cost =
            sch.vram_cost_for ? sch.vram_cost_for(g) : sch.expected_vram_cost;
        const std::size_t effective_cost =
            (card_cost > resident_request_bytes)
                ? card_cost - resident_request_bytes
                : 0;
        // No capacity hard-reject. Per standing directive: the scheduler's job
        // is to SCORE which card runs the job, not to gate jobs out of the
        // burrow. The registry will evict to make room (reserve_for +
        // emptyCache); if a real OOM still hits, OOM recovery downstream
        // resolves it. The placement scorer below biases toward cards that
        // need little or no eviction, so a card that's genuinely too small
        // gets out-scored naturally without anyone hard-rejecting.

        // Bytes on this card that eviction can NEVER reach (pinned, or
        // keeper/hard-active). Everything else is clearable on demand, whatever
        // the planner's byte-optimal subset happens to select. Used by the
        // physical-clearability fallback in the capacity gate below.
        std::size_t unevictable_b = 0;
        // What the DEFER warning reports: how many tenants this card has, and
        // how much of that a pin puts out of reach. The keeper and same-label
        // tallies that used to sit alongside these counted exclusions from a
        // victim-subset search that no longer happens -- with one slot and one
        // occupant there is no set to be emptied by a rule.
        std::size_t n_seen = 0, n_pinned = 0;

        // Eviction COST (for SCORING only — prefer cards that need little or
        // no eviction / already hold the model). NOT a reject: the capacity
        // check above already proved the card can host it; the runtime frees
        // room on demand via reserve_for + emptyCache.
        // WHAT PLACING HERE WOULD COST IN EVICTION, for the scorer to weigh.
        //
        // This used to build a full victim SUBSET: candidates with shared-payload
        // grouping, keeper protection, a four-level tier ladder, and a byte-optimal
        // min-subset solver escalated tier by tier -- ~110 lines whose output was
        // then thrown away, because Placement::eviction_plan was never read.
        //
        // Fixed per-layout slots make the subset unanswerable AND unnecessary.
        // Unanswerable because the victim is not chosen at placement: it is
        // whichever tenant occupies the slot the load ends up claiming, decided
        // at load time. Unnecessary because there is no subset to optimise --
        // one slot, one occupant.
        //
        // The scorer only ever needed a COST, so that a "tight free, big
        // evictable" card competes fairly with a "roomy free, no eviction" card
        // rather than the scorer hardcoding zero and routing to a 1.3 GiB-free
        // card next to a 6 GiB-free one. Reload time is proportional to bytes
        // over the link, so estimate it from the deficit directly.
        // HOW MUCH WOULD HAVE TO GO, asked of the arena rather than derived.
        //
        // This was `effective_cost - available_bytes()`, which is the right
        // shape and the wrong denominator: available_bytes() is the whole free
        // side, and a weight or a large activation can only reach the middle
        // plus the weight band. Subtracting the wider figure reports a deficit
        // of zero for requests that genuinely need eviction, so the scorer
        // ranked a card as free that was about to displace 5 GiB.
        //
        // would_need() is that subtraction against the reachable denominator,
        // capped at what eviction can actually deliver -- so a request larger
        // than the card can ever serve reports the reachable shortfall instead
        // of an imaginary one, and the scorer is not asked to compare a real
        // number on one card with a fictional one on another.
        const std::size_t deficit = has_residency ? g.would_need(effective_cost) : 0;
        if (deficit > 0) {
            const auto& snap = gpu_snapshot(i);
            for (const auto& e : snap) {
                ++n_seen;
                if (e.pinned) { ++n_pinned; unevictable_b += e.bytes; }
            }
            // Bytes must come back over PCIe after being displaced, so the
            // deficit IS the reload. weight_load_ms already prices bytes against
            // this specific card's measured link -- reusing it keeps the evict
            // cost and the switch cost on one basis, where two separate
            // estimates would drift and make the scorer compare unlike numbers.
            evict_ms = weight_load_ms(g, sch.model_ref, deficit);
        }

        // §A precise capacity gate (invariant A): card_fits above is only a
        // coarse resolution heuristic — it does NOT account for the real VRAM
        // cost (checkpoint weights + LoRAs + activation peak). This is the exact
        // check: the stage needs `effective_cost` make-resident bytes; the card
        // can supply `free_b` now PLUS whatever the eviction plan can PHYSICALLY
        // free (non-pinned, non-keeper — and since the pipeline-shed fix, the
        // stale other-model components are genuinely evictable, so this number is
        // real, not the old "freed 0.0" fiction). If even that is insufficient,
        // do NOT place here — it would OOM mid-stage. Skip; the stage defers
        // (transient) and retries the instant an in-flight stage frees a card.
        // One-task-per-GPU already routed us to IDLE cards only, and an idle card
        // with room always passes this gate → a GPU is never left idle while a
        // stage waits, and the wait is bounded by stage completion (~seconds).
        // PHYSICAL-CLEARABILITY FALLBACK. plan.sufficient() asks "does my
        // byte-optimal eviction subset cover the deficit?", which is a LEDGER
        // question, and entry.bytes is known to under-count real footprints —
        // the warning below has always said so. A card can therefore look
        // unclearable while being physically clearable, and the stage then
        // defers every tick forever on an idle, online, unpinned card.
        //
        // Observed: ltx_text_encode needed an 882 MiB deficit covered, the only
        // evictable resident was an 815 MiB stale DiT, and the planner refused
        // over a 67 MiB shortfall — for 210+ seconds, with the card idle.
        // Evicting and retrying costs one reload; refusing costs the whole job.
        //
        // So also ask the PHYSICAL question: with everything evictable actually
        // gone, does the stage fit under this card's budget? That is the same
        // question stage_feasible_at_D asks to decide cold_infeasible, minus the
        // bytes eviction genuinely cannot reach. If yes, place — reserve_for +
        // emptyCache do the clearing at load time, and OOM recovery is the
        // backstop, exactly as the no-hard-reject directive above intends.
        // FITS-EVER, asked exactly rather than inferred.
        //
        // This was a two-branch ladder: if the eviction planner could not cover
        // the deficit, a second "physically clearable" heuristic decided whether
        // to PRESS ON anyway or DEFER. Both branches existed because neither
        // number could be trusted -- the planner under-reported because
        // entry.bytes under-counted real footprints, so a clearable card looked
        // unclearable and a stage re-deferred every tick forever on a card that
        // was idle, online and unpinned.
        //
        // can_ever_fit answers it outright: the arena's ceiling with every
        // unpinned tenant displaced, computed from bytes we handed out. There is
        // nothing left to second-guess, so the press-on branch has no reason to
        // exist and the defer branch cannot fire spuriously.
        if (deficit > 0 && !g.can_ever_fit(effective_cost)) {
            last_reason = lane_tag(gpus, static_cast<int>(i)) + " can't fit "
                        + std::to_string(effective_cost / (1024 * 1024)) + " MiB"
                        + " (ceiling " + std::to_string(g.max_available_bytes() / (1024 * 1024))
                        + " MiB with everything evictable gone) — deferring";
            static std::mutex s_mu;
            static std::map<std::pair<int, std::string>,
                            std::chrono::steady_clock::time_point> s_last;
            const auto tnow = std::chrono::steady_clock::now();
            std::lock_guard<std::mutex> lk(s_mu);
            auto& stamp = s_last[{static_cast<int>(i), sch.op_tag}];
            if (stamp.time_since_epoch().count() == 0 || tnow - stamp >= std::chrono::seconds(30)) {
                stamp = tnow;
                spdlog::warn("[{}] placement DEFER {}: needs {:.0f} MiB, must reclaim "
                             "{:.0f} MiB, ceiling {:.0f} MiB even with every unpinned "
                             "tenant displaced ({} resident, {} pinned holding {:.0f} "
                             "MiB){}. This is a REAL shortfall, not a planner artefact "
                             "-- the ceiling is exact.",
                             lane_tag(gpus, static_cast<int>(i)),
                             sch.op_tag, effective_cost / (1024.0 * 1024.0),
                             deficit / (1024.0 * 1024.0),
                             g.max_available_bytes() / (1024.0 * 1024.0),
                             n_seen, n_pinned, unevictable_b / (1024.0 * 1024.0),
                             // The two ways to reach this line need telling apart
                             // and the byte totals alone do not do it. All-pinned
                             // means the card is momentarily saturated by live
                             // stages and the deferral resolves itself the moment
                             // one finishes; not-all-pinned with a real ceiling
                             // shortfall means the card is simply too small for
                             // this job and will still be too small when idle.
                             g.all_pinned() ? " [ALL SLOTS PINNED -- transient]" : "");
            }
            deferred_busy = true;
            continue;
        }

        // §7.6.2 switch transfer cost = the make-resident BYTES only (the
        // component-delta `effective_cost`: full footprint minus what's already
        // resident here by content), NOT the whole footprint. 0 when M is fully
        // resident on this card — THE residency preference, costed in real ms.
        const double pcie   = weight_load_ms(g, sch.model_ref, effective_cost);
        double input_xfer = 0.0;
        for (const auto& in : sch.inputs) {
            input_xfer += transfer_ms(in.source_gpu, static_cast<int>(i),
                                      in.bytes_pcie, g,
                                      sch.model_ref.label);
        }
        // §7.10.3 value() inputs: the make-resident cost components — eviction-to-
        // make-room (evict), the resident-bonus SIGN (resid<0 ⇒ model already here,
        // which gates the heat term), and load (the bridge-spread tiebreak). The
        // legacy headroom / shared / health / thermal / teardown / frag / NUMA
        // penalties are gone — feasibility (the gates above) is the hard fit filter,
        // and idle-first handles load spread, per the new value()-argmax design.
        const double evict  = evict_ms;
        const std::vector<ContentKey> keep_keys =
            sch.keep_keys_for ? sch.keep_keys_for(g) : std::vector<ContentKey>{};
        const double resid  = -warm_bonus(g, keep_keys);
        const double lp     = load_penalty(ln);

        // §7.10.3 value() warmth bias: amplify the residency preference by the
        // model's retention heat, so a HOT model is kept on its warm GPU more
        // strongly than a cold one (the value() argmax warmth term). Applies only
        // where the model is resident (resid<0) and only on the unforced path.
        double value_heat = 0.0;
        if (resid < 0.0 && !sch.model_ref.label.empty()) {
            const double now_ms = static_cast<double>(
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count());
            value_heat = -foxburrow::broker_instance().heat_bias_ms(
                sch.model_ref.label, now_ms, /*forced=*/false);
        }

        // §7.10.3 value() signed-ms ranker: per-GPU value = −switch_cost + heat, so
        // we MINIMISE (switch_cost − heat) ≡ argMAX value. switch_cost is the
        // make-resident cost on THIS card (weight load, 0 if resident, + cross-GPU
        // input transfer + eviction-to-make-room). value_heat (= −heat_bias) keeps a
        // hot resident model on its warm card. The tiny load term is the §7.6.6
        // bridge-spread tiebreak (least-loaded card on value ties). The legacy
        // Σweight terms are intentionally dropped: feasibility (the gates above) is
        // the hard fit filter and idle-first handles load spread, per the new design.
        // §7.2.1 code_design 8-term value(): the computable terms (ms) — setup=evict,
        // transfer=make-resident bytes, spill_self=queue wait (the §7.6.6 load-spread,
        // now a REAL value term so idle-first becomes EMERGENT). affinity/speed/protect/
        // reload_ext are 0 daemon-side for now (per-GPU speed + cold-peer δsetup +
        // forced-path externality not yet computed, §C risk note); heat applies as the
        // §7.12.6 unforced retention bias below, never as a value() term.
        foxburrow::ValueInputs vi;
        vi.affinity_ms   = -resid;          // §7.2.1 B·affinity: reload-saved if M resident here (residency_bonus)
        {
            // SM count scaled by how much of it this op can actually reach on
            // this card (see capability_tput_scale): a card missing the family's
            // fast path must not out-bid one that has it on raw SM count alone.
            const double tput = static_cast<double>(g.properties().multiProcessorCount)
                              * capability_tput_scale(g, sch.model_ref.family);
            vi.speed_ms = kSpeedRefMs * (tput / fleet_max_tput);   // §7.2.1 C·speed time-dilation proxy
        }
        // §7.13.2 protect (P_last/keeper_floor): a keeper-protected (top-N hot, last-warm)
        // model earns the keeper protection floor on its protected GPU — pins the warm copy
        // where the keeper-lease holds it (bounded by idle-first, so it can't override load-spread).
        if (!sch.model_ref.label.empty()
            && foxburrow::broker_instance().keeper_protected(sch.model_ref.label, static_cast<int>(i)))
            vi.protect_ms = foxburrow::broker_instance().config().value_coeffs.keeper_floor;
        vi.setup_ms      = evict;
        vi.transfer_ms   = pcie + input_xfer;
        vi.spill_self_ms = lp;
        const double switch_cost_ms = -foxburrow::value_8term(vi, foxburrow::broker_instance().config().value_coeffs).total;

        // LAYOUT AFFINITY. Priced separately from the byte terms above and NOT
        // folded into setup_ms, because it is a different kind of cost: evict
        // is what this placement pays now, dwell is what the FLEET pays if this
        // placement turns out to be a flip. Folding them would also hide it
        // from the candidate log, and a term that silently moves placements is
        // the hardest kind to diagnose.
        const double layout_pen =
            layout_dwell_penalty_ms(static_cast<int>(i), sch.model_ref.family,
                                    sch.wait_ms);
        const double score = switch_cost_ms + layout_pen + value_heat;

        foxburrow::ValueCandidate vc;
        vc.gpu_id         = static_cast<int>(i);
        // The dwell rides in the candidate's switch cost so the argmax and every
        // downstream tie-break see the same number the log prints. Carrying it
        // only in `score` would let the argmax rank on one quantity and the
        // bridge-spread tiebreak on another.
        vc.switch_cost_ms = switch_cost_ms + layout_pen;
        vc.heat_bias_ms   = -value_heat;   // value_heat = −heat_bias
        vc.switch_load    = lp;
        // Fits WITHOUT eviction? effective_cost already credits this stage's
        // resident components by content payload, so a card already holding the
        // keep-set (e.g. the CLIPs for text_encode) is fits_free — the argmax
        // below prefers these so a stage never evicts/reloads on a busy card
        // when a free card (or one that already holds its encoders) exists.
        // "Fits without evicting anything" is exactly deficit == 0 -- the same
        // question the deficit was computed to answer, against the same
        // reachable denominator. It was `effective_cost <= available_bytes()`,
        // which counted lane, job and workspace bands a weight can never reach
        // and so reported fits_free on cards that were about to displace
        // several GiB, defeating the argmax's whole purpose.
        vc.fits_free      = (deficit == 0);
        vcands.push_back(vc);

        spdlog::debug("[sched] {} cand {} value={:.0f}ms (switch_cost={:.0f} "
                      "layout={:.0f} heat={:.0f} load={:.0f})",
                      sch.op_tag, lane_tag(gpus, static_cast<int>(i)),
                      -score, switch_cost_ms, layout_pen, -value_heat, lp);

        // §7.8.4 forced-path externality (harm to others = victim reload ms) + the
        // eviction plan to execute if this card wins the value() argmax / forcing.
        {
            foxburrow::ForceCandidate fc;
            fc.gpu_id           = static_cast<int>(i);
            fc.externality      = evict;
            fc.spill_self_ms    = lp;                  // F1: the job's own queue wait
            fc.make_resident_ms = pcie + input_xfer;   // F1: the job's own reload cost
            fc.horizon_feasible = true;   // reached scoring ⇒ passed the feasibility gates
            fcands.push_back(fc);
        }
    }

    // §7.10.3 value() argMAX over the feasible candidates — THE placement decision:
    // highest value (−switch_cost + heat), ties broken by bridge-spread. The forced
    // ladder below only overrides this when the job waited into the forcing phase.
    const foxburrow::Urgency urg = foxburrow::broker_instance().urgency(sch.wait_ms, sch.tier, sch.urgency_budget_ms);
    // Free-card preference (principle: never evict/reload on a busy card when a
    // card that fits WITHOUT eviction exists — which INCLUDES a card already
    // holding this stage's encoders, fits_free via the payload credit, so this is
    // also the LoRA-aware encoder-reuse: text_encode prefers the card that already
    // has CLIP-L+CLIP-G). Rank only the fits_free candidates whenever any exist;
    // fall back to the evicting set only when EVERY feasible card needs eviction.
    // The forced ladder below is unaffected — it still spans all feasible
    // candidates, so an urgent job always runs even if every card must evict.
    // Rank ALL feasible candidates by value(). The old hard filter — "if any
    // card fits free, rank ONLY those" — vetoed every warm card whose small
    // activation deficit needed a trivial eviction, in favour of a cold empty
    // card: 4163 "COLD WINNER, WARM IDLE CARD PASSED OVER" in 15.4 h, each one
    // a UNet reload feeding the shed/reap churn. value() already prices the
    // trade (setup_ms = eviction it triggers, transfer_ms = 0 when resident),
    // so a free card still wins UNLESS the warmth saving exceeds the eviction
    // cost — which is the decision the filter was guessing at. The free-only
    // pick survives as a shadow log so the break-audit can quantify divergence.
    const foxburrow::ValuePick vpick = foxburrow::argmax_value(
        vcands, /*forced=*/urg.phase == foxburrow::UrgencyPhase::Forcing);
    if (vpick.found) best.gpu_index = vpick.gpu_id;
    {
        std::vector<foxburrow::ValueCandidate> free_vcands;
        for (const auto& fvc : vcands)
            if (fvc.fits_free) free_vcands.push_back(fvc);
        if (!free_vcands.empty()) {
            const foxburrow::ValuePick fpick = foxburrow::argmax_value(
                free_vcands,
                /*forced=*/urg.phase == foxburrow::UrgencyPhase::Forcing);
            if (fpick.found && vpick.found && fpick.gpu_id != vpick.gpu_id)
                spdlog::info("[sched] {} full-rank winner {} differs from "
                              "free-only winner {} (evicting placement judged "
                              "cheaper by value())", sch.op_tag,
                              lane_tag(gpus, vpick.gpu_id),
                              lane_tag(gpus, fpick.gpu_id));
        }
    }

    // § FORCING CONSTRAINT: a job that has waited into the forcing phase MUST run
    // — re-select the argmin-EXTERNALITY feasible GPU (friendliest victim set) via
    // the forced ladder, overriding value(). Reject only stands if NO GPU is
    // feasible at all (forcing cannot conjure capacity that isn't there).
    // § FORCING via the code_design F0..F4 forced ladder (§7.12.1): build the ForcedKey
    // candidates from the feasible set and pick by the F0..F4 ladder (F1 time_to_progress
    // = forced-placement cost; F4 lowest-UUID then stage_id tiebreak). Behaviour matches
    // the prior argmin-externality (all reached candidates are horizon-feasible), now in
    // the explicit F0..F4 form.
    foxburrow::ForceDecision fdec;
    if (urg.phase == foxburrow::UrgencyPhase::Forcing && !fcands.empty()) {
        std::vector<foxburrow::ForcedCandidateD> fdcands;
        fdcands.reserve(fcands.size());
        for (const auto& fc : fcands) {
            foxburrow::ForcedCandidateD fd;
            fd.gpu_index           = fc.gpu_id;
            // F1 = D + E_contended + spill_self (forced_ladder.hpp:49's own
            // contract): eviction this placement triggers + bytes it must move
            // + queue it must wait. externality alone picked max-reload cards.
            fd.time_to_progress_ms = fc.externality + fc.make_resident_ms
                                   + fc.spill_self_ms;                              // F1
            fd.switch_externality_ms = fc.externality;   // reporting (field exists)
            fd.gpu_uuid_lo         = static_cast<unsigned long long>(fc.gpu_id);    // F4
            fd.stage_id            = fc.gpu_id;
            fdcands.push_back(fd);
        }
        const auto fpick = foxburrow::forced_ladder_pick(fdcands);
        if (fpick.found) { fdec.active = true; fdec.target.found = true; fdec.target.gpu_id = fpick.gpu_index; }
    }
    if (fdec.active) {
        for (std::size_t k = 0; k < fcands.size(); ++k) {
            if (fcands[k].gpu_id == fdec.target.gpu_id) {
                if (fdec.target.gpu_id != best.gpu_index && !sch.quiet)
                    spdlog::info("[force] {} urgent (waited {:.0f}ms) → forced onto "
                                 "{} (was {}) — ext={:.0f}ms self={:.0f}ms "
                                 "resident={:.0f}ms",
                                 sch.op_tag, sch.wait_ms,
                                 lane_tag(gpus, fdec.target.gpu_id),
                                 lane_tag(gpus, best.gpu_index),
                                 fcands[k].externality, fcands[k].spill_self_ms,
                                 fcands[k].make_resident_ms);
                best.gpu_index = fdec.target.gpu_id;
                break;
            }
        }
    }

    if (best.gpu_index < 0) {
        return RejectReason{last_reason, /*transient=*/deferred_busy};
    }

    // ---- arm the layout dwell, if this placement rotates the card ---------
    //
    // Only on a genuine rotation. Re-arming on every placement of the family
    // already resident would make the commitment unbounded and the starvation
    // decay unreachable -- note_layout_commit refuses a same-family re-arm for
    // exactly that reason, and this is the belt to its braces.
    //
    // The dwell is max(load-what-arrives, reload-what-we-displaced): the cost of
    // UNDOING this rotation, not of making it. Sizing on the forward cost alone
    // would under-protect precisely the expensive direction (SDXL->LTX measured
    // 3.7x the reverse), which is the one worth protecting.
    if (sch.model_ref.family != ModelFamily::Unknown &&
        static_cast<std::size_t>(best.gpu_index) < gpus.lane_count()) {
        const Gpu& wg = gpus.lane(best.gpu_index).card();
        const std::size_t foreign = foreign_family_bytes(wg, sch.model_ref.family);
        if (foreign > 0) {
            const std::size_t arriving =
                sch.vram_cost_for ? sch.vram_cost_for(wg) : sch.expected_vram_cost;
            const double dwell = std::max(
                weight_load_ms(wg, sch.model_ref, arriving),
                weight_load_ms(wg, sch.model_ref, foreign));
            note_layout_commit(best.gpu_index, sch.model_ref.family, dwell);
        }
    }

    // ---- placement audit -------------------------------------------------
    // Does affinity actually deliver? The whole justification for
    // over-admission is that a larger candidate pool lets us land a stage on a
    // card that ALREADY holds the model. That claim is worth measuring rather
    // than assuming: this line says, per placement, whether the winner was warm
    // and whether a warm candidate existed that we passed over.
    //
    // "cold winner, warm alternative existed" is the line to grep for. A few
    // are fine (the warm card may be busy or too full); a steady stream means
    // the scorer is paying the affinity cost without collecting the benefit.
    if (spdlog::should_log(spdlog::level::info) && !sch.model_ref.label.empty()) {
        // HOW MUCH of this model is resident, not merely whether ANYTHING
        // carrying its label is. The bare boolean this replaces reported WARM
        // when a card held only the 161 MiB standalone VAE for a checkpoint
        // whose 5 GiB UNet the stage was about to load -- which is why a
        // measured window showed 1976 WARM / 20 cold on sdxl_denoise_base while
        // that same window performed 1181 UNet loads for 1996 denoise stages.
        // An operator reading 99% WARM concluded the fleet was warm; it was
        // reloading a UNet on well over half of them.
        //
        // Bytes are the honest proxy available today. The real fix -- scoring
        // against the components THIS stage needs -- wants residency keyed by
        // content rather than by label, and lands with that migration. Until
        // then the number at least cannot claim more than it measured.
        // Declared before both users: the WARM verdict and the MiB printed next
        // to it must be the SAME question. They were not -- the verdict matched
        // label+subkind while the byte sum matched label alone, so a card could
        // report "WARM (6559 MiB resident)" for a denoise stage where most of
        // those bytes were the CLIP pair and the UNet was absent. One honest
        // verdict with a dishonest number attached is still a lying log line.
        // Both the verdict and the MiB beside it now come from the SAME
        // content-keyed question the scorer used -- Gpu::warm_bytes over the
        // stage's declared keep-set. The label+subkind string match that lived
        // here is gone with residency_bonus(); it could not see that two
        // checkpoints share a byte-identical CLIP-L, and it needed two
        // spellings because the registry's family/subkind strings disagree.
        auto warm_bytes_on = [&](int gi) -> std::size_t {
            auto& card = gpus.lane(gi).card();
            const auto keys = sch.keep_keys_for ? sch.keep_keys_for(card)
                                                : std::vector<ContentKey>{};
            if (!keys.empty()) return card.warm_bytes(keys);
            // FALLBACK when the stage declares no keep-set.
            //
            // 26 stages now declare a keep-set: SDXL's four by CONTENT (it is the
            // only family whose per-component payloads the dispatcher caches) and
            // 22 more by REFERENCE. warm_bytes() answers both, so the branch above
            // is the live path for all of them.
            //
            // This fallback is for the 17 stages that genuinely keep nothing --
            // init_latent, finalize, esrgan, encode_video, the SDXL prep stages.
            //
            // It is load-bearing history: while warm_bytes matched PAYLOAD only,
            // reference keys counted as zero, so this line printed
            // `cold (0 MiB resident) | warm cards=0` on EVERY placement for
            // Z-Image / Flux2 / Anima / Wan / LTX, and the "COLD WINNER, WARM IDLE
            // CARD PASSED OVER" alarm could never fire for five of six families.
            //
            // Worse, it contradicted the decision it was reporting: the scorer DID
            // credit those resident bytes, via the label + cross-payload sum in
            // resident_request_bytes. Fall back to exactly that sum, so the verdict
            // and the MiB beside it describe what actually drove the pick. It is
            // coarser than a keep-set (label-scoped, not component-scoped) and is
            // labelled as such in the line below.
            if (sch.model_ref.label.empty() || !card.has_residency()) return 0;
            std::size_t sum = 0;
            std::unordered_set<std::string> credited;
            for (const auto& e : card.residency_snapshot()) {
                if (e.label != sch.model_ref.label) continue;
                sum += e.bytes;
                if (e.payload.valid()) credited.insert(e.payload.digest.hex());
            }
            if (!m_payload_bytes.empty()) {
                for (const auto& e : card.residency_snapshot()) {
                    if (e.label == sch.model_ref.label || !e.payload.valid()) continue;
                    const std::string h = e.payload.digest.hex();
                    auto it = m_payload_bytes.find(h);
                    if (it != m_payload_bytes.end() && credited.insert(h).second)
                        sum += it->second;
                }
            }
            return sum;
        };
        // Whether the numbers above came from the stage's own declared keep-set
        // (component-exact) or from the label fallback (coarser). Printed so a
        // reader is never misled about which question was answered.
        const bool keep_set_declared =
            sch.keep_keys_for
            && !sch.keep_keys_for(gpus.lane(best.gpu_index).card()).empty();
        // WARM means "the content THIS stage declared is already here". The
        // stage says what it needs (Stage::keep_set) and the card answers by
        // payload, so a card holding only the CLIP pair is no longer WARM for a
        // denoise stage, and two checkpoints sharing a byte-identical CLIP-L
        // correctly count as the same resident bytes.
        //
        // A stage that declares nothing (finalize, init_latent) is never warm,
        // which is the honest answer: it needs no weights. It is still pulled
        // to the card holding its inputs by the transfer_ms locality term, so
        // dropping the phantom model bonus does not scatter it.
        const std::size_t winner_bytes = warm_bytes_on(best.gpu_index);
        const bool winner_warm = winner_bytes > 0;
        int warm_total = 0, warm_idle = 0, idle_total = 0;
        std::string warm_list;
        for (std::size_t i = 0; i < gpus.lane_count(); ++i) {
            const int gi = static_cast<int>(i);
            const bool idle = gpus.lane(gi).busy_status() != Gpu::Busy::Busy
                              && gpus.lane(gi).pending_work() == 0;
            if (idle) ++idle_total;
            if (warm_bytes_on(gi) > 0) {
                ++warm_total;
                if (idle) ++warm_idle;
                if (!warm_list.empty()) warm_list += ",";
                warm_list += std::to_string(gi) + (idle ? "i" : "b");
            }
        }
        if (!sch.quiet)
        spdlog::info("[placement] {} model='{}' -> {} {} ({:.0f} MiB resident{}) "
                     "| warm cards={} (idle {}) [{}] "
                     "| idle cards={}/{} | cands={}{}",
                     sch.op_tag, sch.model_ref.label,
                     lane_tag(gpus, best.gpu_index),
                     winner_warm ? "WARM" : "cold",
                     winner_bytes / (1024.0 * 1024.0),
                     keep_set_declared ? "" : ", by label",
                     warm_total, warm_idle, warm_list.empty() ? "-" : warm_list,
                     idle_total, gpus.lane_count(), fcands.size(),
                     (!winner_warm && warm_idle > 0)
                         ? "  <<< COLD WINNER, WARM IDLE CARD PASSED OVER" : "");
    }

    // §S.3.1 imminent_free look-ahead DELETED (R1, owner ruling 2026-08-31):
    // a knob whose whole effect is "make accepted work WAIT for another
    // lane's predicted free" violates the accepted-work-never-waits ruling
    // even armed-off, and a dead tunable contradicts the no-dead-tunables
    // spirit of the INI rule. The warm-card economics it approximated now
    // live in value()'s full-rank placement (the cold-winner fix).

    return best;
}

}  // namespace foxburrow
