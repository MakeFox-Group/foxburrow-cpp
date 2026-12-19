#include <set>
#include "foxburrow/model_base.hpp"   // kind_family, residency_strings
#include "foxburrow/job_wait_clock.hpp"
#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/residency.hpp"
#include "foxburrow/scheduler.hpp"

#include "foxburrow/eviction_tier.hpp"   // §S.1.13 tiered eviction ladder
#include "foxburrow/forced_ladder.hpp"   // § forcing: argmin-externality forced target
#include "foxburrow/broker.hpp"   // spec §7.9 keeper-lease protection
#include "foxburrow/gpus.hpp"
#include "foxburrow/pcie_topology.hpp"   // §7.6.3 GPU → switch resolution
#include "foxburrow/work_queue.hpp"
#include "foxburrow/scheduler_driver.hpp"

#include <c10/cuda/CUDACachingAllocator.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>

#include "foxburrow/traffic_stats.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <thread>
#include <limits>
#include <map>
#include <mutex>
#include <unordered_map>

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

namespace { std::function<bool(int, const std::string&)> g_gpu_model_allowed; }
namespace { std::function<int(int, const std::string&, const ModelRef&)> g_gpu_preference; }
void install_gpu_placement_preference(
    std::function<int(int, const std::string&, const ModelRef&)> fn) {
    g_gpu_preference = std::move(fn);
}
void install_gpu_model_allowed(std::function<bool(int, const std::string&)> fn) {
    g_gpu_model_allowed = std::move(fn);
}
bool gpu_model_allowed(int lane, const std::string& model) {
    return !g_gpu_model_allowed || g_gpu_model_allowed(lane, model);
}
bool gpu_stage_allowed(int lane, const Stage& stage) {
    if (!gpu_op_allowed(lane, stage.op_tag())) return false;
    const auto& card = Gpus::instance().lane(lane).card();
    const auto keys = stage.keep_set(card);
    for (const auto& key : keys)
        if (!key.ref.label.empty() && !gpu_model_allowed(lane, key.ref.label)) return false;
    const auto model = stage.model_ref();
    return model.label.empty() || gpu_model_allowed(lane, model.label);
}

bool stage_allowed_on(const Stage& stage, const Gpu& card, std::shared_ptr<const Job> job) {
    if (!card.arena() || card.arena()->failed_completion()) return false;
    const auto owner = job ? std::move(job) : std::shared_ptr<const Job>(WorkQueue::instance().get_job(stage.job_id()));
    const auto pin = owner ? owner->pinned_gpu() : std::nullopt;
    // (placement's own per-lane rule: the op, the stage's models and LoRAs, on one lane)
    if (std::ranges::none_of(card.lane_indices(), [&](int lane) {
            return (!pin || *pin == lane) && gpu_stage_allowed(lane, stage);
        })) return false;
    // (a DiT recorded as never fitting rules the card out for the DiT itself;
    // for the job's other stages placement only steers away from it)
    if (const auto* generate = dynamic_cast<const GenerateJob*>(owner.get())) {
        const auto shape = dit_shape_for(generate->params(), generate->family());
        if (shape && stage.op_tag() == shape->op_tag
            && dit_never_fits(card.cuda_index(), *shape, card.placeable_vram())) return false;
    }
    return true;
}

bool stage_could_run_on(const Stage& stage, const Gpu& card) {
    if (card.power_status() != Gpu::Power::Online || card.defragging() || !card.training_owner().empty())
        return false;
    const int edge = card.max_output_edge();
    if (edge > 0 && stage.footprint_edge() > static_cast<std::size_t>(edge)) return false;
    // (a card whose plan replay for the stage was given up is never offered it)
    if (auto* driver = scheduler_driver_instance(); driver && driver->stage_plan_given_up(stage.id(), card.cuda_index()))
        return false;
    return stage_allowed_on(stage, card);
}

bool stream_clearly_best(const Gpu& card, const std::string& job_id, const std::string& op_tag,
                         double streamed_ms, std::string& why, int* wait_for, const Stage* asked,
                         double* wait_ms) {
    if (wait_for) *wait_for = -1;
    if (!Gpus::initialised()) { why = "no cards"; return false; }
    auto& gpus = Gpus::instance();
    auto& wq = WorkQueue::instance();
    const auto on_card = [](const Gpu& c, const auto& allowed) {
        for (const int lane : c.lane_indices())
            if (allowed(lane)) return true;
        return false;
    };
    // Allowed on this card and on no other online one as large. A smaller card
    // that allows it may not hold it, and which cards can is known only from
    // plans not built here: so a stage whose other cards are all smaller is
    // taken to need this one ("really really sure", owner 2026-10-16).
    const auto needs_here = [&](const auto& allowed) {
        if (!on_card(card, allowed)) return false;
        const auto here = card.placeable_vram();
        for (const auto* other : gpus.all())
            if (other->cuda_index() != card.cuda_index() && other->power_status() == Gpu::Power::Online
                && other->placeable_vram() >= here && on_card(*other, allowed)) return false;
        return true;
    };

    // 1. Nothing waits that only this card can do (training, say): streaming
    //    here would hold it off for the whole stream. Work already running, or
    //    owned by another card's reservation, is not waiting for this one.
    for (const auto& job : wq.list_jobs()) {
        if (!job || job->id() == job_id) continue;
        const auto state = job->state();
        if (state == JobState::Done || state == JobState::Failed || state == JobState::Cancelled) continue;
        const bool elsewhere = std::ranges::any_of(gpus.all(), [&](const Gpu* other) {
            return other->cuda_index() != card.cuda_index()
                && other->has_job_reservation(job->id(), job->attempt_id());
        });
        if (elsewhere) continue;
        const auto pin = job->pinned_gpu();
        const auto pinned_to = [&](int lane) { return !pin || *pin == lane; };
        if (job->kind() == JobKind::Train) {
            if (const auto* train = dynamic_cast<const GenerateJob*>(job.get())) {
                const auto op = "train_" + std::string(family_to_string(train->family())) + "_segment";
                if (needs_here([&](int lane) {
                        return pinned_to(lane) && gpu_op_allowed(lane, op)
                            && gpu_model_allowed(lane, train->params().model);
                    })) {
                    why = "training job " + job->id() + " can run only here";
                    return false;
                }
            }
        }
        for (const auto& stage : wq.stages_of(job->id())) {
            if (!stage || stage->role() == StageRole::Prep) continue;
            const auto s = stage->state();
            if (s == StageState::Done || s == StageState::Failed || s == StageState::Cancelled
                || s == StageState::Running) continue;
            if (needs_here([&](int lane) { return pinned_to(lane) && gpu_stage_allowed(lane, *stage); })) {
                why = "stage " + stage->id() + " (" + stage->op_tag() + ") can run only here";
                return false;
            }
        }
    }

    // 2. Every other online card that runs this op is busy for clearly longer
    //    than the stream takes. "Busy" is the longest remaining time of its
    //    running stages: a lower bound (a card between a job's stages, or idle,
    //    counts as free now), so a "stream" verdict is never a guess in its
    //    favour. With no other card for the op, streaming here is the only way.
    //    Only a card the stage could actually be placed on counts
    //    (stage_could_run_on): a "wait" for one it can never use would wait
    //    forever, and keep that card from every other video meanwhile.
    double soonest_free_ms = std::numeric_limits<double>::infinity();
    int soonest = -1;
    for (const auto* other : gpus.all()) {
        if (other->cuda_index() == card.cuda_index() || other->power_status() != Gpu::Power::Online) continue;
        if (!on_card(*other, [&](int lane) { return gpu_op_allowed(lane, op_tag); })) continue;
        if (asked ? !stage_could_run_on(*asked, *other) : (other->defragging() || !other->training_owner().empty()))
            continue;
        double busy_ms = 0.0;
        for (const auto& quote : other->stage_completion_quotes()) busy_ms = std::max(busy_ms, quote.remaining_ms);
        if (busy_ms < soonest_free_ms) { soonest_free_ms = busy_ms; soonest = other->cuda_index(); }
    }
    char text[160];
    if (soonest < 0) {
        why = "no other card runs " + op_tag;
        return true;
    }
    if (!(streamed_ms > 0.0)) { why = "the streamed run is unpriced"; return false; }
    const bool stream = streamed_ms * kStreamWhenBestMargin < soonest_free_ms;
    std::snprintf(text, sizeof text, "streamed %.0f ms x %.2f %s cuda:%d free in %.0f ms",
                  streamed_ms, kStreamWhenBestMargin, stream ? "<" : ">=", soonest, soonest_free_ms);
    why = text;
    if (!stream && wait_for) *wait_for = soonest;
    // (how long the wait is worth: until the card is due free, plus the stream's
    // own time -- past that, waiting has already cost what streaming would have)
    if (!stream && wait_ms) *wait_ms = soonest_free_ms + streamed_ms * kStreamWhenBestMargin;
    return stream;
}

namespace {
// The card each stage's latest "wait" verdict on each card waits for
// (gate_streamed_plans): stage id -> its job and evaluated card -> awaited
// card. What keeps those cards for the stage (publish_video_keeps). Per
// evaluated card, because several cards' verdicts are reached in parallel and
// each stands on its own.
struct StreamWait {
    struct Target { int card = -1; std::chrono::steady_clock::time_point until{}; };
    std::string job_id;
    std::map<int, Target> awaited;   // by evaluated card
};
std::mutex stream_wait_mu;
std::unordered_map<std::string, StreamWait> stream_waits;
}

void publish_video_keeps(std::unordered_map<int, std::vector<std::string>> keeps,
                         const std::function<void(Gpu&, std::vector<std::string>)>& apply) {
    if (!Gpus::initialised()) return;
    auto& gpus = Gpus::instance();
    // Under the records' lock from reading to publishing: a verdict a claim
    // reaches meanwhile is recorded before or after this, never lost between.
    // (Lock order: stream_wait_mu, then the queue's and the cards' own.)
    std::lock_guard lock(stream_wait_mu);
    for (auto it = stream_waits.begin(); it != stream_waits.end();) {
        std::shared_ptr<Stage> stage;
        for (const auto& candidate : WorkQueue::instance().stages_of(it->second.job_id))
            if (candidate && candidate->id() == it->first) stage = candidate;
        // (only a stage still waiting to be placed keeps anything)
        if (!stage || stage->state() != StageState::Ready) {
            it = stream_waits.erase(it);
            continue;
        }
        // (a wait the verdict's own figures say is over, and that no newer
        // verdict has renewed, keeps nothing)
        const auto now = std::chrono::steady_clock::now();
        std::erase_if(it->second.awaited, [&](const auto& item) { return item.second.until < now; });
        if (it->second.awaited.empty()) {
            it = stream_waits.erase(it);
            continue;
        }
        std::set<int> targets;
        for (const auto& [evaluated, target] : it->second.awaited) targets.insert(target.card);
        for (const int target : targets)
            for (auto* card : gpus.all())
                if (card->cuda_index() == target && stage_could_run_on(*stage, *card))
                    keeps[target].push_back(it->second.job_id);
        ++it;
    }
    for (auto* card : gpus.all()) {
        const auto found = keeps.find(card->cuda_index());
        apply(*card, found == keeps.end() ? std::vector<std::string>{} : std::move(found->second));
    }
}

void gate_streamed_plans(const Gpu& card, const std::string& job_id, const std::string& stage_id,
                         const std::string& op_tag, int copy_lane, const ComponentDemandSnapshot* demand,
                         std::vector<StageResourcePlan>& plans, const UpcomingComponentUses* upcoming,
                         bool record, const Stage* asked) {
    const auto gated = [](const StageResourcePlan& plan) { return plan.streamed && plan.stream_when_best; };
    if (std::none_of(plans.begin(), plans.end(), gated)) return;
    // The stream's price: the gated plans alone, as the card would select one.
    std::vector<StageResourcePlan> streamed;
    for (const auto& plan : plans)
        if (gated(plan) && plan.complete) streamed.push_back(plan);
    double streamed_ms = 0.0;
    if (const auto selection = select_stage_resource_plan(card, streamed, copy_lane, {}, false, demand, stage_id,
                                                          upcoming))
        streamed_ms = selection->plan.compute_ms + selection->transfer_cost_ms + selection->eviction_cost_ms;
    std::string why;
    int wait_for = -1;
    double wait_ms = 0.0;
    // (the caller's stage when it has one: a scheduler-owned composite is not
    // in the queue to be found)
    std::shared_ptr<Stage> found_stage;
    if (!asked) {
        for (const auto& candidate : WorkQueue::instance().stages_of(job_id))
            if (candidate && candidate->id() == stage_id) found_stage = candidate;
        asked = found_stage.get();
    }
    const bool stream = stream_clearly_best(card, job_id, op_tag, streamed_ms, why, &wait_for, asked, &wait_ms);
    if (!stream) std::erase_if(plans, gated);
    // (a probe that only asks -- the video drain's -- records, keeps and says nothing)
    if (!record) return;
    // A "wait" for another card keeps that card for this stage, from now: no
    // other video starts there first (glucose 2026-12-08, H3 job 35243856 took
    // the 5090 that LTX job 35243844's DiT was waiting for). Only a definite
    // verdict changes the record: "stream" ends this card's wait, "wait for X"
    // sets it; a verdict that could not be reached (unpriced, or work that only
    // this card can do) leaves it as it was. The scheduler tick forgets it once
    // the stage is no longer waiting (publish_video_keeps).
    {
        std::lock_guard lock(stream_wait_mu);
        if (wait_for >= 0) {
            auto& entry = stream_waits[stage_id];
            entry.job_id = job_id;
            entry.awaited[card.cuda_index()] = {wait_for, std::chrono::steady_clock::now()
                + std::chrono::milliseconds(static_cast<std::int64_t>(std::min(wait_ms, 3.6e6)))};
        } else if (stream) {
            if (const auto found = stream_waits.find(stage_id); found != stream_waits.end()) {
                found->second.awaited.erase(card.cuda_index());
                if (found->second.awaited.empty()) stream_waits.erase(found);
            }
        }
    }
    if (wait_for >= 0 && Gpus::initialised()) Gpus::instance().card(wait_for).keep_for_video(job_id);
    // Said when the verdict for this stage on this card changes, not every tick.
    static std::mutex said_mutex;
    static std::unordered_map<std::string, bool> said;
    const auto key = stage_id + "@cuda:" + std::to_string(card.cuda_index());
    bool say = false;
    {
        std::lock_guard lock(said_mutex);
        if (said.size() > 4096) said.clear();
        const auto [it, fresh] = said.try_emplace(key, stream);
        say = fresh || it->second != stream;
        it->second = stream;
    }
    if (say)
        spdlog::info("[stream-decision] stage={} job={} op={} cuda={} verdict={} reason={}",
                     stage_id, job_id, op_tag, card.cuda_index(), stream ? "stream" : "wait", why);
}

namespace {

// The fleet's MEASURED PCIe Gen3 x16 ceiling (5.7 GB/s) — used as the real/theoretical
// efficiency factor applied to the sysfs topology bottleneck, so a narrow shared switch
// uplink (e.g. an x8 up to the root) costs ~2x an x16 leaf at real sustained rates, not
// the theoretical 15.75. Cross-NUMA inter-socket H2D is slower still. Matches the
// cost-model constants in eviction_planner::estimate_reload_ms — keep consistent.
constexpr double kPcieGbps            = 5.7;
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
    const double gb = static_cast<double>(bytes) / 1e9;
    // Source on the same GPU → near-free.
    if (source_gpu == target_gpu) return 0.0;
    // Source on a peer GPU → device-to-device transfer. It crosses BOTH cards' uplinks
    // (through the shared switch, or up to the CPU and back down), so the bottleneck is
    // the slower of the two topology paths.
    if (source_gpu >= 0) {
        const double bw = target_gpu >= 0
            ? std::min(card_pcie_gbps(source_gpu), card_pcie_gbps(target_gpu))
            : card_pcie_gbps(source_gpu);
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
//   STARVATION. The dwell decays as the work's job spends its forcing budget
//   (stage_urgency), reaching zero when the job is forced. Without it a steady stream of family-A arrivals would keep
//   re-arming the dwell and a lone family-B job would never place -- a
//   correctness bug wearing an optimisation's clothes.
//
// SCOPE, honestly: this is a win on 12-16 GiB image-only cards and on >=48 GiB
// mixed cards. On a 32 GiB card carrying SDXL and a video family the two slot
// tables do not co-fit at all, so there is exactly one feasible layout, nothing
// for the affinity term to choose between, and the dwell guards a flip that
// cannot happen. It costs nothing there; it just does not help.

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
    std::size_t n = 0;
    for (const auto& e : g.residency_snapshot()) {
        if (e.pinned) continue;
        const ModelFamily owner = kind_family(e.kind);
        if (owner == fam) continue;
        // Components that belong to no family (an upscaler) and the SDXL VAEs (the standalone file is shared
        // by every checkpoint) are not part of anyone's layout.
        if (owner == ModelFamily::Unknown || e.kind == ModelSubkind::VaeOverride || e.kind == ModelSubkind::SdxlVae)
            continue;
        n += e.bytes;
    }
    return n;
}

// The remaining dwell this card owes its current commitment, in ms, already
// forgiven by the share of its budget the work's job has waited. 0 when the card is uncommitted, committed to this same
// family, or has waited out its dwell.
double layout_dwell_penalty_ms(int gpu_index, ModelFamily fam, const StageUrgency& urgency) {
    std::lock_guard<std::mutex> lk(g_layout_mu);
    auto it = g_layout.find(gpu_index);
    if (it == g_layout.end()) return 0.0;
    if (it->second.fam == fam) return 0.0;       // affinity: this is where it wants to be
    const double elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - it->second.at).count();
    const double remaining = it->second.dwell_ms - elapsed;
    if (remaining <= 0.0) return 0.0;
    // (forgiven as the job's budget is spent; wholly when it is forced, or when it has no budget to spend)
    const double spent = urgency.urgency.force || urgency.budget_ms <= 0.0
                             ? 1.0 : std::min(1.0, urgency.waited_ms / urgency.budget_ms);
    return remaining * (1.0 - spent);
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


}  // namespace

namespace {
StageUrgency job_urgency(const Job& job, std::chrono::steady_clock::time_point now) {
    StageUrgency out;
    const auto scheduling = job.scheduling_snapshot();
    out.waited_ms = static_cast<double>(job.wait_clock().waited(now).count());
    out.tier = scheduling.tier;
    out.budget_ms = broker_instance().budget_ms(scheduling.tier, scheduling.urgency_budget_ms);
    out.urgency = broker_instance().urgency(out.waited_ms, scheduling.tier, scheduling.urgency_budget_ms);
    out.job_id = job.id();
    out.clock = job.wait_clock_ptr();
    return out;
}
}

StageUrgency stage_urgency(const Stage& stage, const Job& job, std::chrono::steady_clock::time_point now) {
    // (a fused stage -- an SDXL cohort, a text-embed batch -- is no job's own: each live member counts by
    // its own current job, as a cohort may join several)
    const auto members = stage.composite_members();
    std::optional<StageUrgency> governing;
    double nearest = -1.0, bonus = 0.0;
    bool force = false;
    for (const auto& member : members) {
        if (!member) continue;
        const auto state = member->state();
        if (state == StageState::Done || state == StageState::Failed || state == StageState::Cancelled) continue;
        // (a member whose job is gone waits for nothing)
        const auto owner = WorkQueue::instance().get_job_for_stage(member->id());
        if (!owner) continue;
        auto own = job_urgency(*owner, now);
        force = force || own.urgency.force;
        bonus = std::max(bonus, own.urgency.bonus_ms);
        const double spent = own.budget_ms > 0.0 ? own.waited_ms / own.budget_ms
                                                 : std::numeric_limits<double>::infinity();
        if (!governing || spent > nearest) {
            nearest = spent;
            governing = std::move(own);
        }
    }
    if (!governing) return job_urgency(job, now);
    governing->urgency.force = force;
    governing->urgency.bonus_ms = bonus;
    if (force) governing->urgency.phase = UrgencyPhase::Forcing;
    // (waited_ms and budget_ms are the governing job's own: one job's figures, side by side, in every line)
    return std::move(*governing);
}

// §S.3.1 toggle the predicted_free_ms busy-pricing (default off; set from [scheduler] use_predicted_free_ms).
void set_use_predicted_free_ms(bool on) { g_use_pfm.store(on, std::memory_order_relaxed); }

Scheduler::Scheduler() = default;

PlacementDecision Scheduler::place(const Stage& stage) const {
    return place(stage, {});
}

PlacementDecision Scheduler::place(const Stage& stage,
                                   const std::set<int>& blocked_gpus,
                                   bool quiet, const std::vector<torch::Tensor>& inputs,
                                   const std::set<int>& unplannable_gpus,
                                   const PlacementPlans& plans) const {
    // Composite execution stages are scheduler-owned and therefore do not
    // have their synthetic physical ID in WorkQueue. Their job_id remains the
    // primary member's admitted owner, which is also the scheduling-policy
    // owner for ordinary stages.
    auto job = WorkQueue::instance().get_job(stage.job_id());
    if (!job) return RejectReason{"stage owner is no longer current", false, false, ErrorReason::Invariant};
    const auto scheduling = job->scheduling_snapshot();
    const auto state = scheduling.state;
    if (state == JobState::Done || state == JobState::Failed || state == JobState::Cancelled)
        return RejectReason{"stage owner is terminal", false, false, ErrorReason::Invariant};
    Schedulable s;
    s.quiet        = quiet;
    s.stage_id = stage.id();
    s.stage = &stage;
    s.component_demand = capture_component_demand(stage);
    s.blocked_gpus = blocked_gpus;
    s.unplannable_gpus = unplannable_gpus;
    s.job_id      = stage.job_id();
    s.attempt_id  = stage.attempt_id();
    s.op_tag      = stage.op_tag();
    s.model_ref   = stage.model_ref();
    // The stage's declared content keep-set, re-queried per candidate card.
    // Capturing &stage is safe: place() is synchronous and the caller owns the
    // stage for the whole call.
    s.keep_keys_for = [&stage](const Gpu& g) { return stage.keep_set(g); };
    s.sched_class = stage.sched_class();
    // pinned_gpu propagates from the parent Job. The user-facing
    // ?gpu=N query param sets pinned_gpu on the GenerateJob; for
    // composite Jobs, every Stage of that Job inherits the pin so
    // the whole DAG lands on a single GPU.
    // Retain the admitted owner across scoring; a same-ID retry cannot lend
    // this stage its pin or its wait clock while placement is in progress.
    s.pinned_gpu = scheduling.pinned_gpu;
    s.urgency = stage_urgency(stage, *job, std::chrono::steady_clock::now());
    s.plans_for = [&stage, &inputs, &plans](const Gpu& card) -> std::vector<StageResourcePlan> {
        // (an encode held on this card is placed by the plan its hold will commit)
        if (!stage.uses_model_weights())
            if (const auto held = card.encode_hold_plan(stage.id())) return {*held->plan};
        if (plans.ready && !plans.ready(card.cuda_index())) return {};   // (not built for this card yet)
        if (!plans.missed) return stage.resource_plans_for_inputs(card, inputs);
        try {
            const PlanNoTraceScope no_trace;
            auto read = stage.resource_plans_for_inputs(card, inputs);
            if (plans.read) plans.read(card.cuda_index());
            return read;
        } catch (const PlanNotBuilt& missing) {
            // (an unshared key repeats every pass for a composite, which never reads one: said at debug)
            if (missing.unshared)
                spdlog::debug("[placement] stage={} cuda={}: an unshared key not in this build's book: {}",
                              stage.id(), card.cuda_index(), missing.what());
            else if (!stage.composite_members().empty())
                // (a cohort exists from the pass that forms it: its plan is built ahead while it waits for
                //  peers, SchedulerDriver::plan_cohort_ahead, else here, by a worker, and the cohort narrows)
                spdlog::info("[placement] stage={} cuda={}: the cohort's plan is not built yet, built by a plan "
                             "worker: {}", stage.id(), card.cuda_index(), missing.what());
            else
                spdlog::info("[placement] stage={} cuda={}: built plan not remembered, rebuilt by a plan worker: {}",
                             stage.id(), card.cuda_index(), missing.what());
            plans.missed(card.cuda_index(), missing);
            return {};
        }
    };
    s.output_pixels = stage.footprint_pixels();
    s.output_edge = stage.footprint_edge();
    if (const auto* generate = dynamic_cast<const GenerateJob*>(job.get())) {
        s.dit_shape = dit_shape_for(generate->params(), generate->family());
        if (s.dit_shape && Gpus::initialised()) {
            auto& gpus = Gpus::instance();
            for (std::size_t lane = 0; lane < gpus.lane_count(); ++lane) {
                auto& card = gpus.lane(static_cast<int>(lane)).card();
                if (dit_never_fits(card.cuda_index(), *s.dit_shape, card.placeable_vram()))
                    s.never_fit_gpus.insert(static_cast<int>(lane));
            }
        }
    }
    for (std::size_t index = 0; index < inputs.size(); ++index) {
        const auto& tensor = inputs[index];
        if (!tensor.defined()) continue;
        s.inputs.push_back({tensor.is_cuda() ? tensor.device().index() : -1,
            static_cast<std::size_t>(tensor.nbytes()), [&stage, index](const Gpu& card) {
                const auto destination = stage.input_device(card, index);
                return destination.is_cuda() ? destination.index() : -1;
            }});
    }
    auto decision = score_and_pick(s);
    // Keeping a video's other stages off the cards its DiT can never fit only
    // steers them toward where the DiT runs; it never makes one unplaceable. A
    // stage other than the DiT that only those cards can take or hold goes
    // there (its DiT then runs on another card). So is one whose other cards
    // are at rest and admit no plan of it: nothing there will end, and the
    // cards it was kept off are asked in the same pass, not when that wait
    // has run out.
    if (s.dit_shape && s.op_tag != s.dit_shape->op_tag && !s.never_fit_gpus.empty()) {
        if (const auto* reject = std::get_if<RejectReason>(&decision);
            reject && (!reject->transient || reject->at_rest_only)) {
            s.never_fit_gpus.clear();
            decision = score_and_pick(s);
        }
    }
    return decision;
}

namespace {
// Since when each stage has been refused only by cards at rest (see the
// refusal at the end of score_and_pick), and when it was last refused so. A
// stage leaves the table when it is placed or when a pass offered every lane
// answers something else. One that ended while in it (refused for good,
// cancelled) is dropped when the table is next full: the stage refused so
// longest ago goes, which is one that is no longer being asked about.
struct AtRest {
    std::chrono::steady_clock::time_point since;
    std::chrono::steady_clock::time_point last;
};
std::mutex g_at_rest_mu;
std::unordered_map<std::string, AtRest> g_at_rest;
constexpr std::size_t kAtRestStages = 1024;
// A stage waiting on placement is asked at least every driver heartbeat (5 s).
// One not refused at rest for several of them was not being refused at rest
// all that time (it was not asked, or only with lanes kept back): its count
// starts again, so that an old first refusal cannot make a new one final.
constexpr auto kAtRestContinuity = std::chrono::seconds(20);

// How long the stage has been refused that way without such a gap (0 the first time).
double at_rest_refused_ms(const std::string& stage) {
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard lock(g_at_rest_mu);
    const auto found = g_at_rest.find(stage);
    if (found != g_at_rest.end()) {
        if (now - found->second.last > kAtRestContinuity) found->second.since = now;
        found->second.last = now;
        return std::chrono::duration<double, std::milli>(now - found->second.since).count();
    }
    if (g_at_rest.size() >= kAtRestStages) {
        auto stalest = g_at_rest.begin();
        for (auto it = g_at_rest.begin(); it != g_at_rest.end(); ++it)
            if (it->second.last < stalest->second.last) stalest = it;
        g_at_rest.erase(stalest);
    }
    g_at_rest.emplace(stage, AtRest{now, now});
    return 0.0;
}

void at_rest_cleared(const std::string& stage) {
    std::lock_guard lock(g_at_rest_mu);
    g_at_rest.erase(stage);
}
}  // namespace

PlacementDecision Scheduler::score_and_pick(const Schedulable& sch) const {
    if (!Gpus::initialised()) {
        return RejectReason{"Gpus not initialised", false, false, ErrorReason::CardUnavailable};
    }
    auto& gpus = Gpus::instance();
    if (gpus.lane_count() == 0) {
        return RejectReason{"no GPUs available", false, false, ErrorReason::CardUnavailable};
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
        idx = static_cast<std::size_t>(gpus.lane(static_cast<int>(idx)).card().lane_indices().front());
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

    auto models_allowed = [&](int lane) {
        const auto& card = gpus.lane(lane).card();
        const auto keys = sch.keep_keys_for ? sch.keep_keys_for(card) : std::vector<ContentKey>{};
        for (const auto& key : keys)
            if (!key.ref.label.empty() && !gpu_model_allowed(lane, key.ref.label)) return false;
        return sch.model_ref.label.empty() || gpu_model_allowed(lane, sch.model_ref.label);
    };

    // Validate the pin's explicit configuration errors up front. A valid pin
    // restricts the candidate set below; it never bypasses feasibility.
    if (sch.pinned_gpu) {
        const int idx = *sch.pinned_gpu;
        if (idx < 0 || idx >= static_cast<int>(gpus.lane_count())) {
            return RejectReason{"pinned_gpu out of range", false, false, ErrorReason::RequestInvalid};
        }
        auto& lane_g = gpus.lane(idx);
        auto& g = lane_g.card();
        if (g.power_status() != Gpu::Power::Online) {
            return RejectReason{"pinned_gpu offline", false, false, ErrorReason::CardUnavailable};
        }
        // A pin must NOT override the card's deny_ops (defense-in-depth alongside
        // the HTTP gate): tag pinned to a deny_ops=tag card is rejected, never run.
        if (!gpu_op_allowed(idx, sch.op_tag) || !models_allowed(idx)) {
            // Wording matters (F5): "denies op" classifies Capacity (routing
            // miss → re-route). A USER PIN to a card that cannot run the op
            // is a deterministic config error, so it must not carry that
            // token — the bot should terminalise, not bounce it forever.
            return RejectReason{"pinned_gpu cannot run op " + sch.op_tag
                                + " (user pin; invalid for this op)", false, false, ErrorReason::RequestInvalid};
        }
    }

    Placement best;
    best.gpu_index = -1;
    std::string last_reason = "no GPU passed gates";
    // last_reason's reason: op_denied or card_unavailable once a lane has said why. Before that, a refusal no
    // lane explained is the engine's defect (invariant: retryable, as the text always read).
    ErrorReason last_why = ErrorReason::Invariant;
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

    // Geometry policy is independent of memory. Physical fit is answered only
    // by the stage resource plan and the allocator commitment transaction.
    auto card_allows_edge = [&](int idx) -> bool {
        if (sch.output_edge == 0) return true;
        const int cap = gpus.lane(idx).card().max_output_edge();
        return cap <= 0 || sch.output_edge <= static_cast<std::size_t>(cap);
    };
    // The queued stages' next uses of each card's residents, for eviction pricing (this stage
    // excluded; its own job's later stages count, since evicting their UNet costs them a reload).
    // Worked out once per card for this decision, before the per-lane selections (which run in
    // parallel below) read them.
    std::unordered_map<int, UpcomingComponentUses> upcoming_evict;
    for (std::size_t j = 0; j < gpus.lane_count(); ++j) {
        const auto& card = gpus.lane(static_cast<int>(j)).card();
        if (!upcoming_evict.count(card.cuda_index()))
            upcoming_evict.emplace(card.cuda_index(),
                                   WorkQueue::instance().upcoming_component_uses(card, sch.stage_id));
    }
    const auto upcoming_for_evict = [&](const Gpu& card) { return &upcoming_evict.at(card.cuda_index()); };
    // An encode held on the card is priced against a card that already holds its room: the hold's own claim
    // is not counted against the hold's own plan (select_stage_resource_plan's credited execution).
    const auto encode_hold_execution = [&](const Gpu& card) -> std::shared_ptr<const std::string> {
        if (!sch.stage || sch.stage->uses_model_weights()) return nullptr;
        const auto held = card.encode_hold_plan(sch.stage_id);
        return held ? held->execution : nullptr;
    };
    std::unordered_map<int, std::optional<StagePlanSelection>> selected_plans;
    // Each lane's alternatives as its card offers them (before the streamed
    // gate), built once for this decision: the selection, the structural test
    // and the refusal's own account of itself all read the same plans. A
    // prompt graph that has no shared template is replayed per build, and the
    // structural test used to replay it a second time for every lane.
    std::unordered_map<int, std::vector<StageResourcePlan>> lane_plans;
    auto plans_of = [&](int lane) -> const std::vector<StageResourcePlan>& {
        auto found = lane_plans.find(lane);
        if (found == lane_plans.end()) {
            // (kept only once built: a replay that throws leaves no entry that
            // a later reader would take for "this card has no plans")
            std::vector<StageResourcePlan> built;
            if (sch.plans_for) built = sch.plans_for(gpus.lane(lane).card());
            found = lane_plans.emplace(lane, std::move(built)).first;
        }
        return found->second;
    };
    auto selection_for = [&](int lane) -> const std::optional<StagePlanSelection>& {
        const auto& card = gpus.lane(lane).card();
        auto found = selected_plans.find(lane);
        if (found == selected_plans.end()) {
            // (kept only once made, as the plans are)
            std::optional<StagePlanSelection> selected;
            if (sch.plans_for) {
                // (a streamed plan the card may use only when clearly best is
                // dropped unless it is; structural fit still counts it)
                auto plans = plans_of(lane);
                gate_streamed_plans(card, sch.job_id, sch.stage_id, sch.op_tag, gpus.lane(lane).split_slot(),
                                    sch.component_demand.get(), plans, upcoming_for_evict(card), true, sch.stage);
                selected = select_stage_resource_plan(card, plans,
                                                      gpus.lane(lane).split_slot(), {}, false,
                                                      sch.component_demand.get(), sch.stage_id,
                                                      upcoming_for_evict(card), encode_hold_execution(card));
            }
            found = selected_plans.emplace(lane, std::move(selected)).first;
        }
        return found->second;
    };
    auto card_vram_feasible = [&](int lane) { return selection_for(lane).has_value(); };

    auto card_fits = [&](int idx) -> bool {
        return card_allows_edge(idx) && card_vram_feasible(idx);
    };
    // STRUCTURAL vs TRANSIENT. "No admissible plan" on a card means one of
    // two very different things: every occupant is busy right now (wait), or
    // no complete plan of this stage fits the card's whole arena at all
    // (never). The exact-plan gate replaced the old pixel ceiling and
    // reported both as transient, so a 1536x1536 -> 2048 Anima job whose VAE
    // decode fits no 12 GB card sat Ready on maltose for 54 min across eight
    // bot resubmits (32589044, 2026-09-22 10:08) while sucrose's 32 GB card
    // would have run it in 20 s. A card is structurally able when some
    // complete alternative fits its arena; if no gate-passing card is, the
    // reject is final here and carries the reroute token.
    auto card_structurally_fits = [&](int idx) -> bool {
        if (!sch.plans_for) return true;
        const auto& card = gpus.lane(idx).card();
        // (what this card could ever give a stage: the arena less what its
        // tagger holds, which no other work can be planned into)
        const auto capacity = card.placeable_vram();
        if (capacity == 0) return true;
        // Only a COMPLETE plan can prove "never": a stage whose preparation
        // has not published yet (an ESRGAN before its upscaler source, any
        // family before its host metadata) offers no complete alternative,
        // and that means "not plannable yet". Reading it as too large
        // rerouted 67 hires jobs on 2026-09-22/23 that maltose then ran --
        // one bounced five times and took 325 s.
        bool any_complete = false;
        for (const auto& plan : plans_of(idx)) {
            if (!plan.complete) continue;
            any_complete = true;
            if (plan.structural_bytes() <= capacity) return true;
        }
        return !any_complete;
    };
    // "<smallest complete plan> of <what the card places> MiB" for a lane's
    // refusal, from the plans this decision already built.
    auto fit_figures = [&](int idx) -> std::string {
        if (!sch.plans_for) return {};
        std::size_t smallest = 0;
        for (const auto& plan : plans_of(idx))
            if (plan.complete && (smallest == 0 || plan.structural_bytes() < smallest))
                smallest = plan.structural_bytes();
        if (smallest == 0) return " (no complete plan yet)";
        return " (smallest plan " + std::to_string(smallest >> 20) + " MiB, card places "
             + std::to_string(gpus.lane(idx).card().placeable_vram() >> 20) + " MiB)";
    };
    // Nothing is running on the card and nothing is on its way to it. (Every
    // stage claim counts, not only those with a completion quote: a claim
    // with no budget yet, or one past its predicted finish, has no quote and
    // is still a stage on the card.)
    auto card_at_rest = [&](const Gpu& card) {
        for (const int lane : card.lane_indices()) {
            const auto& sibling = gpus.lane(lane);
            if (sibling.busy_status() == Gpu::Busy::Busy || sibling.pending_work() > 0) return false;
        }
        // (nor a tag job: the tagger's own claims are kept apart from the stages')
        return card.active_stage_count() == 0 && card.tag_jobs() == 0;
    };
    int structural_misses = 0, structural_fits = 0, structural_miss_lane = -1;
    // Lanes passed over for a reason that passes by itself (held for another
    // job, another job's reservation). Whether the stage waits for
    // them is decided after the loop, by whether any of them could hold it.
    std::vector<int> passed_over;
    // Cards that could hold the stage by size and, at rest, still had no plan
    // the ledger would admit.
    int at_rest_refusals = 0, at_rest_lane = -1;
    // Lanes of cards the stage's plans could not be built on.
    int unplannable_lanes = 0, unplannable_lane = -1;
    // One line per lane that did not take the stage, for the refusal's text.
    std::vector<std::string> lane_notes;
    bool offline_candidate = false;          // an allowed card was offline: a miss elsewhere is not permanent
    int never_fit_lanes = 0, never_fit_lane = -1;   // skipped: the job's DiT can never fit them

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

    bool deferred_busy = false;              // one-task-per-GPU occupancy: a busy-skip => transient defer

    // REPLAY EVERY CANDIDATE CARD AT ONCE. selection_for() is lazy and the
    // loop below asks it one card at a time on the single scheduler thread.
    // A stage's first plan on a card is a Meta replay that prepares cuDNN
    // convolution plans for THAT device -- ~720 ms for a VAE encode at a new
    // geometry -- and maltose has nine cards: 7.5 s of tick time for a 0.2 s
    // stage while eight lanes sat idle (job 32576324, 2026-09-22 01:10).
    // Nothing in the replay depends on another card; the per-card caches,
    // priors and thread-local scopes were already exercised across threads
    // by admission on the runner threads. One thread per candidate card,
    // joined here; the loop then finds every selection memoised.
    // Whole-job admission policy of a card for this work. A training stage is
    // accepted only by the card designated to its job, once that card is empty.
    // (Tag stages are not placed here at all: SchedulerDriver::place_tag_stage.)
    const auto card_accepts_job = [&](const Gpu& card) {
        return sch.sched_class == SchedulingClass::Train
            ? card.accepts_training_job(sch.job_id, sch.attempt_id)
            : card.accepts_job_family(sch.model_ref.family, sch.job_id, sch.attempt_id,
                                      sch.sched_class == SchedulingClass::Embed, sch.stage);
    };
    if (sch.plans_for) {
        std::vector<int> candidates;
        for (std::size_t i = 0; i < gpus.lane_count(); ++i) {
            const int lane = static_cast<int>(i);
            if (sch.pinned_gpu && lane != *sch.pinned_gpu) continue;
            const auto& g = gpus.lane(lane).card();
            if (g.power_status() != Gpu::Power::Online || g.defragging()) continue;
            if (!sch.blocked_gpus.empty() && sch.blocked_gpus.count(lane) > 0) continue;
            if (!gpu_op_allowed(lane, sch.op_tag) || !models_allowed(lane)) continue;
            if (!card_accepts_job(g)) continue;
            if (!card_allows_edge(lane)) continue;
            candidates.push_back(lane);
        }
        if (candidates.size() > 1) {
            std::vector<std::optional<StagePlanSelection>> results(candidates.size());
            std::vector<std::vector<StageResourcePlan>> offered(candidates.size());
            std::vector<std::exception_ptr> failures(candidates.size());
            std::vector<std::thread> workers;
            workers.reserve(candidates.size() - 1);
            const auto build = [&](std::size_t index) {
                try {
                    const int lane = candidates[index];
                    const auto& card = gpus.lane(lane).card();
                    offered[index] = sch.plans_for(card);
                    auto plans = offered[index];
                    gate_streamed_plans(card, sch.job_id, sch.stage_id, sch.op_tag, gpus.lane(lane).split_slot(),
                                        sch.component_demand.get(), plans, upcoming_for_evict(card), true, sch.stage);
                    results[index] = select_stage_resource_plan(card, plans, gpus.lane(lane).split_slot(), {}, false,
                        sch.component_demand.get(), sch.stage_id, upcoming_for_evict(card),
                        encode_hold_execution(card));
                } catch (...) { failures[index] = std::current_exception(); }
            };
            for (std::size_t index = 1; index < candidates.size(); ++index)
                workers.emplace_back(build, index);
            build(0);
            for (auto& worker : workers) worker.join();
            for (const auto& failure : failures) if (failure) std::rethrow_exception(failure);
            for (std::size_t index = 0; index < candidates.size(); ++index) {
                selected_plans.emplace(candidates[index], std::move(results[index]));
                lane_plans.emplace(candidates[index], std::move(offered[index]));
            }
        }
    }

    // audit (accepted-by-design race): this loop samples available_bytes()/snapshot()/busy_status()/
    // pending_work() at different instants on the driver thread while runner threads mutate residency/
    // busy state, so a card can flip busy/full between the gate check and the eviction-cost math →
    // transient mis-placement / a little extra eviction. NOT snapshotted on purpose: admission
    // re-checks downstream (the placement reservation and the stage's resource plan are the physical fence), so any
    // mis-score self-corrects on the next round. A per-candidate snapshot would only tighten cosmetics.
    //
    // For the occupancy term below: how many lanes share a card, and the queued stages' next uses
    // of each card's residents (this stage excluded), each worked out once per card per decision.
    const auto lanes_on_card = [&](const Gpu& card) {
        int lanes = 0;
        for (std::size_t j = 0; j < gpus.lane_count(); ++j)
            if (&gpus.lane(static_cast<int>(j)).card() == &card) ++lanes;
        return lanes;
    };
    // (Not this stage's own job: its later stages cannot start before this one finishes, so this
    // stage holding the lane delays them by nothing.)
    std::unordered_map<int, UpcomingComponentUses> upcoming_by_card;
    const auto upcoming_on = [&](const Gpu& card) -> const UpcomingComponentUses& {
        auto found = upcoming_by_card.find(card.cuda_index());
        if (found == upcoming_by_card.end())
            found = upcoming_by_card.emplace(card.cuda_index(),
                WorkQueue::instance().upcoming_component_uses(card, sch.stage_id, sch.job_id)).first;
        return found->second;
    };
    for (std::size_t i = 0; i < gpus.lane_count(); ++i) {
        if (sch.pinned_gpu && static_cast<int>(i) != *sch.pinned_gpu) continue;
        auto& ln = gpus.lane(static_cast<int>(i));
        auto& g = ln.card();
        if (g.power_status() != Gpu::Power::Online) {
            // An offline card allowed this work might hold it: while one is,
            // a structural miss everywhere else is not a permanent refusal.
            if (gpu_op_allowed(static_cast<int>(i), sch.op_tag) && models_allowed(static_cast<int>(i)))
                offline_candidate = true;
            last_reason = "all candidates offline";
            last_why = ErrorReason::CardUnavailable;
            continue;
        }
        // Committed to ANOTHER job's pipeline (driver's one-active-job hold). Skipping
        // it here is what stops the re-place loop: with this card out of the running the
        // scorer picks one of the genuinely free cards instead of re-recommending the
        // card the gate is about to reject. Transient — the hold clears when that job
        // finishes, so the stage stays pooled rather than failing.
        //
        // (Whether the stage WAITS for a lane passed over like this is decided
        // after the loop: only a lane that could hold the stage is worth the
        // wait. Counting every such lane as a reason to wait meant that on a
        // burrow with one card always busy, a stage no card could ever hold
        // was never told so.)
        // A card the stage's plans could not be built on is not coming back
        // for this stage: it cannot run it, and it is not a lane kept from
        // this pass. (Left among the lanes to wait for, it held the stage on
        // the burrow until the stall watchdog: the driver keeps such a card
        // back on every pass.)
        if (sch.unplannable_gpus.count(static_cast<int>(i)) > 0) {
            if (gpu_op_allowed(static_cast<int>(i), sch.op_tag) && models_allowed(static_cast<int>(i))) {
                ++unplannable_lanes;
                if (unplannable_lane < 0) unplannable_lane = static_cast<int>(i);
                last_reason = lane_tag(gpus, static_cast<int>(i)) + " could not build this stage's plans";
                last_why = ErrorReason::CardUnavailable;
                lane_notes.push_back(last_reason);
            }
            continue;
        }
        if (!sch.blocked_gpus.empty()
            && sch.blocked_gpus.count(static_cast<int>(i)) > 0) {
            passed_over.push_back(static_cast<int>(i));
            last_reason = lane_tag(gpus, static_cast<int>(i)) + " committed to another job (transient)";
            last_why = ErrorReason::CardUnavailable;
            lane_notes.push_back(last_reason);
            continue;
        }
        if (g.defragging()) {
            // Sub-second teardown+rebuild; re-wakes via set_defragging(false). A
            // TRANSIENT reject, so the stage stays Pooled and retries, instead of a
            // STRUCTURAL reject that hard-fails the whole DAG over a 1-3s
            // quarantine. (Genuine offline stays structural → the bot reroutes.)
            // Waited for whatever it could hold: it is back within the second,
            // and its plans are not replayed while it is being rebuilt.
            deferred_busy = true;
            last_reason = lane_tag(gpus, static_cast<int>(i)) + " defragging (transient)";
            last_why = ErrorReason::CardUnavailable;
            lane_notes.push_back(last_reason);
            continue;
        }
        // deny gate FIRST. A denied card is not a candidate at all, so fit-testing
        // it only produces misleading "won't fit on cuda:N" lines for a card that was
        // never eligible — which is exactly what made the video refusals hard to read
        // (the 4070 denies every wan_* stage, yet dominated the log).
        // deny_ops: never auto-route a denied op here (e.g. tag → a deny_ops=tag
        // card). This is the auto-route counterpart to the pinned-branch + HTTP gate.
        if (!gpu_op_allowed(static_cast<int>(i), sch.op_tag) || !models_allowed(static_cast<int>(i))) {
            last_reason = lane_tag(gpus, static_cast<int>(i)) + " denies op " + sch.op_tag;
            last_why = ErrorReason::OpDenied;
            continue;
        }
        // This job's DiT can never fit the card (dit_fit_record.hpp): no stage
        // of the job goes there, so neither does its reservation.
        if (sch.never_fit_gpus.count(static_cast<int>(i)) > 0) {
            ++never_fit_lanes;
            if (never_fit_lane < 0) never_fit_lane = static_cast<int>(i);
            last_reason = lane_tag(gpus, static_cast<int>(i)) + " can never hold this job's DiT";
            last_why = ErrorReason::CardUnavailable;
            lane_notes.push_back(last_reason);
            continue;
        }
        if (!card_accepts_job(g)) {
            last_reason = lane_tag(gpus, static_cast<int>(i))
                        + (sch.sched_class == SchedulingClass::Train
                            ? " is not this training job's card, or is still draining for it"
                            : " has an incompatible whole-job reservation");
            last_why = ErrorReason::CardUnavailable;
            lane_notes.push_back(last_reason);
            // (a training stage's own card is the only one it is ever offered:
            // the wait for it is the job's, whatever the card can hold)
            if (sch.sched_class == SchedulingClass::Train) deferred_busy = true;
            else passed_over.push_back(static_cast<int>(i));
            continue;
        }

        if (!card_fits(static_cast<int>(i))) {
            const bool allowed_edge = card_allows_edge(static_cast<int>(i));
            const bool structural = allowed_edge && card_structurally_fits(static_cast<int>(i));
            // A card that could hold the stage by size and admits no plan of it:
            // while anything is running on the card or headed for it, the room
            // may yet come. At rest the card is offering all it has -- every
            // resident is priced for eviction and there is no peer to finish --
            // so the same answer is all that waiting will get. (A stage with no
            // complete plan yet is not refused by anything: it waits to be
            // planned. A training stage waits for its own card.)
            bool at_rest_refusal = false;
            if (structural) {
                ++structural_fits;
                bool any_complete = false;
                if (sch.plans_for)
                    for (const auto& plan : plans_of(static_cast<int>(i))) any_complete |= plan.complete;
                at_rest_refusal = any_complete && sch.sched_class != SchedulingClass::Train && card_at_rest(g);
                if (at_rest_refusal) {
                    ++at_rest_refusals;
                    if (at_rest_lane < 0) at_rest_lane = static_cast<int>(i);
                } else {
                    deferred_busy = true;
                }
            }
            else if (allowed_edge) {
                ++structural_misses;
                structural_miss_lane = static_cast<int>(i);
                // The DiT itself missing here: remember it for this job's
                // setup, so its later jobs keep off the card from the start.
                if (sch.dit_shape && sch.op_tag == sch.dit_shape->op_tag && sch.plans_for) {
                    std::size_t smallest = 0;
                    for (const auto& plan : plans_of(static_cast<int>(i)))
                        if (plan.complete && (smallest == 0 || plan.structural_bytes() < smallest))
                            smallest = plan.structural_bytes();
                    note_dit_never_fits(g.cuda_index(), *sch.dit_shape, smallest);
                }
            }
            // A training stage is only ever offered to its job's card. When
            // that card can never hold it, say so, and the driver moves the job.
            if (!structural && allowed_edge && sch.sched_class == SchedulingClass::Train) {
                g.note_training_misfit(job_attempt_key(sch.job_id, sch.attempt_id));
                deferred_busy = true;
            }
            last_reason = lane_tag(gpus, static_cast<int>(i))
                        + (!allowed_edge ? " exceeds configured output edge"
                           : at_rest_refusal ? " could hold it by size and, at rest, admits no plan of it"
                           : structural ? " has no complete currently admissible execution plan"
                                        : " has no complete execution plan that fits its arena");
            last_why = ErrorReason::CardUnavailable;
            lane_notes.push_back(last_reason + (allowed_edge ? fit_figures(static_cast<int>(i)) : std::string{}));
            continue;
        }
        ++structural_fits;

        // One stage executes per lane; sibling lanes on the same card run
        // concurrently under their combined physical memory commitments.
        if (ln.busy_status() == Gpu::Busy::Busy || ln.pending_work() > 0) {
            last_reason = "eligible execution lanes are occupied";
            last_why = ErrorReason::CardUnavailable;
            deferred_busy = true;
            continue;
        }

        const auto& selected_plan = *selection_for(static_cast<int>(i));
        const std::size_t deficit = selected_plan.eviction_bytes;
        const double evict_ms = selected_plan.eviction_cost_ms;
        const double pcie = selected_plan.transfer_cost_ms;
        double input_xfer = 0.0;
        for (const auto& in : sch.inputs) {
            input_xfer += transfer_ms(in.source_gpu,
                                      in.destination_for ? in.destination_for(g) : g.cuda_index(),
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
        const double resid = -stage_transfer_cost_ms(g, selected_plan.shared_weight_bytes);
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
        // The selected plan already prices this exact device's compute and
        // launch work. A fixed SM bonus cannot price resident versus streamed
        // video or a tiled decoder taking tens of seconds longer.
        vi.speed_ms = 0.0;
        // §7.13.2 protect (P_last/keeper_floor): a keeper-protected (top-N hot, last-warm)
        // model earns the keeper protection floor on its protected GPU — pins the warm copy
        // where the keeper-lease holds it (bounded by idle-first, so it can't override load-spread).
        if (!sch.model_ref.label.empty()
            && foxburrow::broker_instance().keeper_protected(sch.model_ref.label, static_cast<int>(i)))
            vi.protect_ms = foxburrow::broker_instance().config().value_coeffs.keeper_floor;
        const double run_ms = selected_plan.plan.compute_ms
                            + selected_plan.demand_h2d_ms + selected_plan.producer_wait_ms;
        vi.setup_ms      = evict + run_ms;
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
            layout_dwell_penalty_ms(static_cast<int>(i), sch.model_ref.family, sch.urgency);

        // OCCUPYING THE LANE ANOTHER JOB'S QUEUED STAGE WAITS FOR. On a card with
        // one lane, a stage that does not use a resident another job's queued
        // stage needs next (a VAE decode on the lane holding another job's UNet
        // before its hires pass) holds that stage off its warm card, and it loads
        // the resident cold elsewhere: one measured reload per waiting stage (268
        // of maltose's cold hires passes, 2026-10-28). This only ranks idle lanes:
        // a busy lane is never a candidate, and the only idle lane still wins, so
        // nothing waits for it. A card with several lanes still has one free for
        // it. An unmeasured link (an infinite reload) prices nothing: it must not
        // rank a warm card below every cold one.
        double occupy_pen = 0.0;
        if (lanes_on_card(g) == 1) {
            const auto& upcoming = upcoming_on(g);
            if (!upcoming.empty()) {
                std::unordered_set<ComponentPayloadHash> own;
                for (const auto& key : sch.keep_keys_for(g))
                    if (key.hash.valid()) own.insert(key.hash);
                for (const auto& row : g.residency_snapshot()) {
                    if (!row.payload.valid() || own.count(row.payload)) continue;
                    const auto waiting = upcoming.find(row.payload);
                    if (waiting == upcoming.end()) continue;
                    const double reload = stage_transfer_cost_ms(g, row.bytes);
                    if (std::isfinite(reload)) occupy_pen += waiting->second * reload;
                }
            }
        }
        const double score = switch_cost_ms + layout_pen + occupy_pen + value_heat;

        foxburrow::ValueCandidate vc;
        vc.gpu_id         = static_cast<int>(i);
        // The dwell rides in the candidate's switch cost so the argmax and every
        // downstream tie-break see the same number the log prints. Carrying it
        // only in `score` would let the argmax rank on one quantity and the
        // bridge-spread tiebreak on another.
        vc.switch_cost_ms = switch_cost_ms + layout_pen + occupy_pen;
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
        vc.policy_preference = g_gpu_preference
            ? g_gpu_preference(static_cast<int>(i), sch.op_tag, sch.model_ref) : 0;
        vcands.push_back(vc);

        spdlog::debug("[sched] {} cand {} value={:.0f}ms (switch_cost={:.0f} "
                      "layout={:.0f} occupy={:.0f} heat={:.0f} load={:.0f})",
                      sch.op_tag, lane_tag(gpus, static_cast<int>(i)),
                      -score, switch_cost_ms, layout_pen, occupy_pen, -value_heat, lp);

        // §7.8.4 forced-path externality (harm to others = victim reload ms) + the
        // eviction plan to execute if this card wins the value() argmax / forcing.
        {
            foxburrow::ForceCandidate fc;
            fc.gpu_id           = static_cast<int>(i);
            fc.externality      = evict;
            fc.spill_self_ms    = lp;                  // F1: the job's own queue wait
            fc.make_resident_ms = pcie + input_xfer;   // F1: the job's own reload cost
            fc.run_ms           = run_ms;              // F1: the job's own run on this card
            fcands.push_back(fc);
        }
    }

    // §7.10.3 value() argMAX over the feasible candidates — THE placement decision:
    // highest value (−switch_cost + heat), ties broken by bridge-spread. The forced
    // ladder below only overrides this when the job waited into the forcing phase.
    const foxburrow::Urgency& urg = sch.urgency.urgency;
    // Said once per job, the first time its budget is found spent: the evidence that a job was forced, and
    // by how much it had waited.
    if (urg.force && sch.urgency.clock && sch.urgency.clock->note_budget_spent())
        spdlog::info("[urgency] job={} spent its budget: waited {:.0f} ms of {:.0f} ms (tier {}; stage {})",
                     sch.urgency.job_id, sch.urgency.waited_ms, sch.urgency.budget_ms,
                     sch.urgency.tier == foxburrow::ServiceTier::Free ? "free" : "premium", sch.op_tag);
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
    // — re-select among the feasible idle GPUs by the forced ladder, overriding
    // value(). Reject only stands if NO GPU is feasible at all (forcing cannot
    // conjure capacity that isn't there). The F0..F4 ladder (§7.12.1): F1
    // time_to_progress = the eviction it triggers + the bytes it must move + its
    // queue + its own run on the card; F4 lowest-UUID then stage_id tiebreak.
    foxburrow::ForceDecision fdec;
    if (urg.phase == foxburrow::UrgencyPhase::Forcing && !fcands.empty()) {
        std::vector<foxburrow::ForcedCandidateD> fdcands;
        fdcands.reserve(fcands.size());
        for (const auto& fc : fcands) {
            foxburrow::ForcedCandidateD fd;
            fd.gpu_index           = fc.gpu_id;
            // F1 = D + E_contended + spill_self (forced_ladder.hpp:49's own
            // contract): eviction this placement triggers + bytes it must move
            // + queue it must wait + its own run there. externality alone
            // picked max-reload cards; without the run, the slower card.
            fd.time_to_progress_ms = fc.externality + fc.make_resident_ms
                                   + fc.spill_self_ms + fc.run_ms;                  // F1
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
                    spdlog::info("[force] {} job={} waited={:.0f}ms of budget={:.0f}ms → forced onto "
                                 "{} (was {}) — ext={:.0f}ms self={:.0f}ms "
                                 "resident={:.0f}ms run={:.0f}ms",
                                 sch.op_tag, sch.urgency.job_id, sch.urgency.waited_ms, sch.urgency.budget_ms,
                                 lane_tag(gpus, fdec.target.gpu_id),
                                 lane_tag(gpus, best.gpu_index),
                                 fcands[k].externality, fcands[k].spill_self_ms,
                                 fcands[k].make_resident_ms, fcands[k].run_ms);
                best.gpu_index = fdec.target.gpu_id;
                break;
            }
        }
    }

    if (best.gpu_index < 0) {
        // Every allowed card structurally too small and none busy: this burrow
        // can never run it. The "fits any card's arena on this burrow" wording
        // is the permanent class (WontFitForever, events.hpp) and is said only
        // when no allowed card was offline; otherwise the bot re-routes.
        // (A lane skipped because the job's DiT can never fit it is a
        // structural miss; for a stage other than the DiT, place() then asks
        // again without the skip.)
        if (structural_miss_lane < 0) structural_miss_lane = never_fit_lane;
        // A lane passed over for a reason that passes is worth waiting for
        // only if it could hold the stage once the reason has passed. One that
        // could not is a miss like any other. (A card whose plans cannot be
        // built here -- its replay was given up on -- is not known to be
        // unable: the stage waits for it.)
        bool wait = deferred_busy;
        int passed_over_misses = 0;
        for (const int lane : passed_over) {
            if (wait) break;
            if (!gpu_op_allowed(lane, sch.op_tag) || !models_allowed(lane) || !card_allows_edge(lane)) continue;
            bool may_hold = sch.never_fit_gpus.count(lane) == 0;
            if (may_hold) {
                try {
                    may_hold = card_structurally_fits(lane);
                } catch (const std::exception&) {
                    may_hold = true;
                }
            }
            if (may_hold) {
                wait = true;
            } else {
                ++passed_over_misses;
                if (structural_miss_lane < 0) structural_miss_lane = lane;
                lane_notes.push_back(lane_tag(gpus, lane) + " could not hold it in any case" + fit_figures(lane));
            }
        }
        // The refusal says what every lane said, not only the last one asked.
        std::string account = last_reason;
        if (lane_notes.size() > 1) {
            account = "no lane takes it:";
            for (const auto& note : lane_notes) account += " [" + note + "]";
        }
        const int misses = structural_misses + never_fit_lanes + passed_over_misses + unplannable_lanes;
        if (structural_miss_lane < 0) structural_miss_lane = unplannable_lane;
        // A card that could not PLAN the stage has not been found too small
        // for it: its replay threw (a planner fault for one shape, or a device
        // that was busy capturing each time it was asked). The burrow cannot
        // run this attempt, and says so with the reason; but that is not "no
        // card here will ever hold it", and the bot is not told so: the job
        // goes to another burrow now and may be offered here again.
        if (misses > 0 && structural_fits == 0 && !wait && unplannable_lanes > 0)
            return RejectReason{"won't fit on cuda:" + std::to_string(gpus.lane(unplannable_lane).card().cuda_index())
                                + " (resolution too large for this GPU, or its plans could not be built): " + account,
                                /*transient=*/false, /*at_rest_only=*/false, ErrorReason::TooLargeHere};
        if (misses > 0 && structural_fits == 0 && !wait)
            return RejectReason{"won't fit on cuda:" + std::to_string(gpus.lane(structural_miss_lane).card().cuda_index())
                                + (offline_candidate
                                       ? " (resolution too large for this GPU); a card that might hold it is offline"
                                       : " (resolution too large for this GPU): no complete execution plan fits any card's arena on this burrow -- " + account),
                                /*transient=*/false, /*at_rest_only=*/false,
                                offline_candidate ? ErrorReason::TooLargeHere : ErrorReason::WontFitForever};
        // Every card that could hold the stage by size is at rest and admits
        // no plan of it, and no other lane is worth a wait: nothing on this
        // burrow is going to change that answer. The stage is given a
        // service budget of that first (what an at-rest card still holds of
        // other jobs' results between their stages is let go within it); when
        // it has had the same answer for the whole of it, it is refused for
        // good and the bot takes the job to another burrow. (Never again here,
        // for this job: handed back after a cooldown it would do the same
        // again.) Left to wait, it sat until the job was cancelled
        // or the stall watchdog took it (maltose 2026-11-17, a regional
        // 2048x2048 hires denoise, five minutes a time).
        //
        // The budget is counted from this stage's first such refusal. (The
        // stage's own urgency is its JOB's total wait: a hires denoise is often
        // forced the moment it is ready, and would have been refused for good
        // by the first pass that found the card still holding a free not yet
        // fenced off.) The premium budget for every tier
        // ([scheduler] urgency_premium_budget_ms): it is there to outlast what
        // a card at rest lets go by itself, which is seconds, not to rank the
        // job.
        //
        // The count starts again only when a pass that was offered EVERY lane
        // answers something else. A pass the caller kept lanes from says
        // nothing about the stage: the driver asks once without the cards the
        // stage ran out of memory on and then again with them, every pass, and
        // the first of the two would have started the count again each time.
        // Nor is the refusal given for good on such a pass (the driver would
        // not act on it: a lane kept back may be the one), nor forgotten once
        // given: place() asks a second time when a video's other stages were
        // kept off its DiT's cards, and that asking must get the same answer.
        // (A lane kept back because its card cannot plan the stage is not one
        // of those: it was counted above as a card that cannot run it.)
        const bool every_lane_offered = std::ranges::all_of(sch.blocked_gpus, [&](int lane) {
            return sch.unplannable_gpus.count(lane) > 0;
        });
        const bool only_at_rest = at_rest_refusals > 0 && structural_fits == at_rest_refusals && !wait;
        if (!only_at_rest && every_lane_offered) at_rest_cleared(sch.stage_id);
        if (only_at_rest) {
            const double refused_ms = at_rest_refused_ms(sch.stage_id);
            if (!every_lane_offered
                || refused_ms < foxburrow::broker_instance().budget_ms(foxburrow::ServiceTier::Premium))
                return RejectReason{account, /*transient=*/true, /*at_rest_only=*/true};
            return RejectReason{"won't fit on cuda:" + std::to_string(gpus.lane(at_rest_lane).card().cuda_index())
                                + (offline_candidate
                                       ? " (resolution too large for this GPU); a card that might hold it is offline"
                                       : " (resolution too large for this GPU): no complete execution plan fits any card's arena on this burrow"
                                         " as it stands -- " + account),
                                /*transient=*/false, /*at_rest_only=*/false,
                                offline_candidate ? ErrorReason::TooLargeHere : ErrorReason::WontFitForever};
        }
        // (what is left: every lane refused for its own state, not the stage's size; one lane that denies the op
        // says so, a list of lanes is the burrow's cards being unavailable to it now)
        return RejectReason{account, /*transient=*/wait, /*at_rest_only=*/false,
                            lane_notes.size() > 1 ? ErrorReason::CardUnavailable : last_why};
    }
    at_rest_cleared(sch.stage_id);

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
            const std::size_t arriving = selection_for(best.gpu_index)
                ? selection_for(best.gpu_index)->plan.initial_h2d_bytes : 0;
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
        auto warm_bytes_on = [&](int lane) -> std::size_t {
            // Reporting must not run metadata replay on cards excluded by a
            // pin, model prohibition or whole-job reservation. Apart from the
            // wasted CPU work, that used to query CUDA plans on forbidden cards
            // after placement had already finished its policy checks.
            const auto selected = selected_plans.find(lane);
            return selected != selected_plans.end() && selected->second
                ? selected->second->shared_weight_bytes : 0;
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
                     "| warm eligible lanes={} (idle {}) [{}] "
                     "| idle lanes={}/{} | cands={}{}",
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
