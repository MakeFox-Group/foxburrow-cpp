// Rank independently placeable GPU stages using capability, residency and cost.

#pragma once

#include "foxburrow/failure.hpp"
#include "foxburrow/residency.hpp"
#include <functional>
#include <string>

#include "foxburrow/dit_fit_record.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/model.hpp"
#include "foxburrow/job.hpp"
#include "foxburrow/stage.hpp"
#include "foxburrow/urgency.hpp"

#include <chrono>
#include <cstddef>
#include <optional>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <string>
#include <variant>
#include <vector>

namespace foxburrow {

// A stage's urgency (design 1.2): its job's total waiting time (JobWaitClock: the bot's already-waited
// plus every instant here at which a stage of the job was Ready and none was Assigned or Running) against
// the job's forcing budget. Per JOB, never per stage, and it never runs backward: a job forced once is
// forced at every later stage from the moment that stage is Ready.
struct StageUrgency {
    Urgency urgency;                       // force, bonus_ms, phase: from the broker
    double waited_ms = 0.0;                // the governing job's waited time
    double budget_ms = 0.0;                // its budget in effect (the bot's, else this daemon's for its tier)
    ServiceTier tier = ServiceTier::Premium;
    std::string job_id;                    // the job whose clock governs (a composite's: the member nearest its budget)
    std::shared_ptr<JobWaitClock> clock;   // that job's clock (the once-per-job "[urgency]" line)
};
// A plain stage: its job's. A fused stage (an SDXL cohort, a text-embed batch): each live member by its
// own current job; forced if any member is, bonus and waited their maximum, the governing job the one
// nearest (or furthest past) its budget.
StageUrgency stage_urgency(const Stage& stage, const Job& job, std::chrono::steady_clock::time_point now);

// Lightweight non-owning view of one stage, used by the scoring core. Built by place().
struct Schedulable {
    // Temporarily excluded lanes, including rejected physical-card claims.
    std::set<int>   blocked_gpus{};
    // Lanes of cards on which this stage's plans could not be built (the
    // driver gave their replay up). They are in blocked_gpus too, and unlike
    // the rest of it they are not coming back for this stage: placement
    // counts them as cards that cannot run it, not as cards to wait for.
    std::set<int>   unplannable_gpus{};
    // PROBE, NOT A DECISION. Suppresses the [placement]/[force] lines.
    //
    // place() is pure, so callers legitimately re-ask it to answer questions
    // rather than to dispatch: the fusion path probe-places one member to pick
    // the target card, and the stuck-stage warning re-asks for a reject reason.
    // Those calls were logging exactly like real placements, so every fused
    // dispatch printed its decision twice with identical timestamps — the log
    // said a placement happened that never did, and anything counting those
    // lines (including a human reading them) double-counted.
    bool            quiet = false;
    // Owning job (empty = none known). Lets the card-state gate finish
    // in-flight work on a DRAINING card: a stage of a job already committed
    // there is exempt from the family refusal.
    std::string     job_id{};
    std::uint64_t   attempt_id = 0;
    OpTag           op_tag;
    ModelRef        model_ref;
    SchedulingClass sched_class = SchedulingClass::Generate;
    std::function<std::vector<StageResourcePlan>(const Gpu&)> plans_for{};
    std::shared_ptr<const ComponentDemandSnapshot> component_demand;
    std::string stage_id;
    // The stage being placed, for the duration of place() (Gpu::accepts_job_family's lane rule).
    const Stage* stage = nullptr;
    // Component keys for model restrictions and exact resident-content scoring.
    std::function<std::vector<ContentKey>(const Gpu&)> keep_keys_for{};
    // The urgency of this work: its job's total waiting time against its job's budget (stage_urgency).
    // Once the budget is spent the placement MUST NOT reject if any GPU is feasible (§ forcing
    // constraint), and picks the argmin-externality feasible card via the forced ladder.
    StageUrgency    urgency;
    // Output pixels of this work's resolution (width*height at the stage's
    // working res; for hires the upscaled res). Drives the per-card fit gate
    // so a generate is never forced onto a GPU too small to hold it. 0 = not a
    // pixel-bounded op (no fit gate — e.g. text encode, tag, tiny stages).
    std::size_t     output_pixels = 0;
    // Longest output edge of this work (px). Gated against each card's
    // configured max_output_edge, which is a POLICY ceiling and independent of
    // the VRAM-derived pixel capacity above. 0 = not edge-bounded.
    std::size_t     output_edge = 0;
    std::optional<int> pinned_gpu;
    // A video job's DiT shape (dit_fit_record.hpp), on every stage of the job,
    // and the lanes whose card can never hold that DiT: those are skipped for
    // all its stages, so prep and the reservation land where the DiT can run.
    std::optional<DitShape> dit_shape;
    std::set<int>   never_fit_gpus{};
    // Inputs: one entry per upstream source. For atomic Jobs, this
    // is the external submit (source_gpu = -1, bytes_pcie = image
    // size). For Stages, one per OutputRef (source_gpu = the GPU the
    // producer stage ran on).
    struct Input {
        int         source_gpu = -1;   // -1 = host pinned
        std::size_t bytes_pcie = 0;
        std::function<int(const Gpu&)> destination_for;
    };
    std::vector<Input> inputs;
};

struct Placement {
    // gpu_index is the whole answer. eviction_plan and score were both
    // WRITE-ONLY: every consumer reads gpu_index and nothing else, so the
    // ~120-line victim-subset build that filled eviction_plan ran on every
    // production placement and was discarded. With fixed per-layout slots
    // there is no subset to carry anyway -- the victim is whichever tenant
    // occupies the slot the load claims, decided at load time.
    int gpu_index = -1;
};

struct RejectReason {
    std::string text;
    // transient=true → "can't place RIGHT NOW, but will be placeable soon"
    // (e.g. one-task-per-GPU: every capable card is busy). The driver leaves the
    // job/stage Ready and retries on the next GpuReady/tick instead of failing it
    // out to the bot. transient=false (default) → structural reject → fail+reroute.
    bool        transient = false;
    // A transient refusal that no lane's work will end: every card that could
    // hold the stage by size is at rest and admits no plan of it. It is
    // waited out for a bounded time and then given for good (score_and_pick).
    bool        at_rest_only = false;
    // What a refusal for good tells the bot (plan DESIGN 9.2): wont_fit_forever (no card here ever holds it),
    // too_large_here (none holds it now, or a card that might is offline), op_denied, card_unavailable, or a
    // pin's own error (request_invalid). Read only when !transient.
    ErrorReason reason = ErrorReason::Unclassified;
};

using PlacementDecision = std::variant<Placement, RejectReason>;

// Per-card op-access predicate (deny_ops / allow_ops enforcement). Installed by
// the Dispatcher (which owns the GpuConfigs); the scheduler consults it so a
// denied op (e.g. `tag` on a card with deny_ops=tag) is never auto-routed there.
// Returns true (permissive) when no predicate is installed (tests / pre-wire).
void install_gpu_op_allowed(std::function<bool(int gpu_index, const std::string& op_tag)> fn);
bool gpu_op_allowed(int gpu_index, const std::string& op_tag);

// STREAM ONLY WHEN CLEARLY BEST (owner, 2026-10-16, for the 5080's LTX DiT:
// "it has to be really really sure that this is the best decision. There has to
// be no other work waiting for capabilities that only the 5080 has, like
// training"). A card whose [GPU-…] stream_when_best names a stage offers that
// stage's streamed plans, but placement and the claim use one only when this
// says so: no unfinished work of another job can run only on `card`, and every
// other online card that runs `op_tag` is busy for longer than `streamed_ms`
// times kStreamWhenBestMargin. `why` says which way and why.
inline constexpr double kStreamWhenBestMargin = 1.25;
// `wait_for`: on a "wait" because another card is free sooner, that card; else -1.
// `stage`: the stage asked about, so only cards it could run on are waited for.
// `wait_ms`: on a "wait", how long it is worth (the card due free, plus the stream).
bool stream_clearly_best(const Gpu& card, const std::string& job_id, const std::string& op_tag,
                         double streamed_ms, std::string& why, int* wait_for = nullptr,
                         const Stage* stage = nullptr, double* wait_ms = nullptr);
// Whether the stage may run on the card by policy: a working arena, a lane that
// allows it (its pin's, if pinned), and -- for the DiT itself -- a DiT not known
// never to fit. Shared by the claim's steering (Gpu) and stage_could_run_on.
// `job`: the job to judge it for, when the caller has it (a grouped claim's
// member); else the stage's own.
bool stage_allowed_on(const Stage& stage, const Gpu& card, std::shared_ptr<const Job> job = nullptr);
// Whether placement could ever put `stage` on `card` as things stand:
// stage_allowed_on, online, not defragging or a training job's, its output
// edge, and a plan replay there not given up.
bool stage_could_run_on(const Stage& stage, const Gpu& card);
// The scheduler tick's publication of every card's kept-for list: `keeps`
// (cards held until a verdict comes) plus the cards that stages still Ready
// wait for by their stream verdicts (records of other stages forgotten); each
// card handed to `apply` with its list, all under the records' lock.
void publish_video_keeps(std::unordered_map<int, std::vector<std::string>> keeps,
                         const std::function<void(Gpu&, std::vector<std::string>)>& apply);
// Drops `card`'s gated streamed plans from `plans` unless streaming is clearly
// best now (priced as the card would select among them), logging
// [stream-decision] when the verdict for the stage changes. Placement, the
// claim and the video drain all filter through this.
// `upcoming`: the card's queued component uses, when the caller already worked them out.
// `record` false: a probe that only asks (records no wait, keeps no card, logs nothing).
void gate_streamed_plans(const Gpu& card, const std::string& job_id, const std::string& stage_id,
                         const std::string& op_tag, int copy_lane, const ComponentDemandSnapshot* demand,
                         std::vector<StageResourcePlan>& plans,
                         const UpcomingComponentUses* upcoming = nullptr,
                         bool record = true, const Stage* stage = nullptr);

void install_gpu_model_allowed(std::function<bool(int, const std::string&)> fn);
bool gpu_model_allowed(int lane, const std::string& model);
bool gpu_stage_allowed(int lane, const Stage& stage);
void install_gpu_placement_preference(
    std::function<int(int, const std::string&, const ModelRef&)> fn);

// Which plans placement may read (SchedulerDriver). A card `ready` refuses offers none ("not plannable yet").
// With `missed` set (the driver sets it for every stage it places, composites included), plans are read under
// PlanNoTraceScope: each key from the plan cache's memo, else from the book of a plan worker's build of that
// key (PlanBook); nothing is traced on the placing thread. A card where a key has neither offers none and
// `missed` has a plan worker build it; a card read whole calls `read` (its misses are no longer in a row).
// Called from the placing thread and score_and_pick's helpers: the callbacks are thread-safe.
struct PlacementPlans {
    std::function<bool(int cuda)> ready;
    std::function<void(int cuda, const PlanNotBuilt& missing)> missed;
    std::function<void(int cuda)> read;
};

class Scheduler {
public:
    Scheduler();

    // Stage placement constructs a Schedulable internally
    // and delegate to score_and_pick (the shared scoring core).
    // Returns RejectReason if no GPU is eligible (all gates failed
    // OR no GPU can fit even after eviction).
    // `quiet` marks a probe: same answer, no [placement]/[force] logging.
    PlacementDecision place(const Stage& stage) const;
    // Same, but excluding cards committed to another job (see Schedulable::blocked_gpus).
    PlacementDecision place(const Stage& stage, const std::set<int>& blocked_gpus,
                            bool quiet = false, const std::vector<torch::Tensor>& inputs = {},
                            const std::set<int>& unplannable_gpus = {},
                            const PlacementPlans& plans = {}) const;

    // The shared scoring core. Public for tests; in production
    // called only by the two place() methods.
    PlacementDecision score_and_pick(const Schedulable& s) const;
};


// §S.3.1 toggle predicted_free_ms busy-pricing (default off). Set at startup from
// [scheduler] use_predicted_free_ms; its benefit is measured on the 8-10 GPU fleet.
void set_use_predicted_free_ms(bool on);

}  // namespace foxburrow
