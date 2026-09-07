// Scheduler — single event-driven scheduler with two place()
// paths sharing one scoring core.
//
// Per ARCHITECTURE.md §1.8 + COMPONENTS.md §D. Replaces the legacy
// foxburrow::Scheduler (job-level greedy) + StageScheduler::pull_next
// (stage-level pull) when consumer migration completes. For now
// now THE only abstraction.
//
// place(Job&) handles atomic Jobs that don't decompose. place(Stage&)
// handles stages from composite Jobs. Both construct a lightweight
// Schedulable view (struct of references — NOT a base class) and
// hand it to score_and_pick, which is the only place the placement
// math lives.

#pragma once

#include "foxburrow/residency.hpp"
#include <functional>
#include <string>

#include "foxburrow/gpu.hpp"
#include "foxburrow/model.hpp"
#include "foxburrow/job.hpp"
#include "foxburrow/stage.hpp"

#include <cstddef>
#include <optional>
#include <set>
#include <string>
#include <variant>
#include <vector>

namespace foxburrow {

// Lightweight non-owning view used by the scoring core. Built by
// place(Job&) and place(Stage&); their construction is the only
// difference between the two paths.
struct Schedulable {
    // Cards the CALLER has already committed to a different job's pipeline (the
    // scheduler-driver's one-active-job hold). place() must not recommend one: the
    // driver's gate would reject it, leave the stage pooled, and re-place it next
    // tick onto the SAME card forever — a tight re-place loop that pins the fleet
    // idle. Placement has to see the constraint the gate enforces, or the two
    // disagree with no feedback between them. Empty = no constraint.
    std::set<int>   blocked_gpus{};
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
    OpTag           op_tag;
    ModelRef        model_ref;
    SchedulingClass sched_class = SchedulingClass::Generate;
    ServiceTier     tier = ServiceTier::Premium;   // §U.7 premium/free → urgency coupled-quad
    std::optional<double> urgency_budget_ms{};   // §U.7 bot-supplied SLA ceiling (nullopt -> INI)
    std::size_t     expected_vram_cost = 0;
    // Per-candidate re-query of the above. expected_vram_cost is DEVICE-DEPENDENT
    // for some stages -- LTX's Gemma is 8.87 GiB packed on a Blackwell card but
    // ~24 GiB once dequantised to BF16 on Ada -- so sampling it once on GPU 0 and
    // charging that figure to every card is wrong on a mixed-arch box. It made
    // ltx_text_encode declare the Ada number against the Blackwell card and defer
    // forever. When set, the placer calls this per candidate GPU; when empty it
    // falls back to the sampled scalar, so device-independent costs are unchanged.
    std::function<std::size_t(const Gpu&)> vram_cost_for{};
    // Per-candidate CONTENT keep-set (Stage::keep_set). Mirrors vram_cost_for:
    // re-queried per candidate GPU rather than sampled once, because a keep-set
    // may legitimately be card-dependent. Empty function = no keys (a Job
    // rather than a Stage, or a stage that keeps nothing).
    //
    // This is what replaced residency_bonus()/warm_on(): warmth is now answered
    // by PAYLOAD against the card's residency, not by comparing label strings.
    std::function<std::vector<ContentKey>(const Gpu&)> keep_keys_for{};
    // How long this work has waited since submit (ms). Drives two-phase urgency:
    // once it crosses the forcing threshold the placement MUST NOT reject if any
    // GPU is feasible (§ forcing constraint), and picks the argmin-externality
    // feasible card via the forced ladder.
    double          wait_ms = 0.0;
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
    // Inputs: one entry per upstream source. For atomic Jobs, this
    // is the external submit (source_gpu = -1, bytes_pcie = image
    // size). For Stages, one per OutputRef (source_gpu = the GPU the
    // producer stage ran on).
    struct Input {
        int         source_gpu = -1;   // -1 = host pinned
        std::size_t bytes_pcie = 0;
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
};

using PlacementDecision = std::variant<Placement, RejectReason>;

// Per-card op-access predicate (deny_ops / allow_ops enforcement). Installed by
// the Dispatcher (which owns the GpuConfigs); the scheduler consults it so a
// denied op (e.g. `tag` on a card with deny_ops=tag) is never auto-routed there.
// Returns true (permissive) when no predicate is installed (tests / pre-wire).
void install_gpu_op_allowed(std::function<bool(int gpu_index, const std::string& op_tag)> fn);
bool gpu_op_allowed(int gpu_index, const std::string& op_tag);

class Scheduler {
public:
    Scheduler();

    // Two placement paths. Both construct a Schedulable internally
    // and delegate to score_and_pick (the shared scoring core).
    // Returns RejectReason if no GPU is eligible (all gates failed
    // OR no GPU can fit even after eviction).
    // `quiet` marks a probe: same answer, no [placement]/[force] logging.
    PlacementDecision place(const Job& job, bool quiet = false) const;
    PlacementDecision place(const Stage& stage) const;
    // Same, but excluding cards committed to another job (see Schedulable::blocked_gpus).
    PlacementDecision place(const Stage& stage, const std::set<int>& blocked_gpus,
                            bool quiet = false) const;
    // A grouped drain may reuse a chosen lane only after EACH member passes
    // the ordinary placement gates there. This does not override a user pin.
    PlacementDecision place_on(const Stage& stage, int gpu_index,
                               const std::set<int>& blocked_gpus,
                               bool quiet = false) const;

    // The shared scoring core. Public for tests; in production
    // called only by the two place() methods.
    PlacementDecision score_and_pick(const Schedulable& s) const;
};

// §S.3.1 toggle predicted_free_ms busy-pricing (default off). Set at startup from
// [scheduler] use_predicted_free_ms; its benefit is measured on the 8-10 GPU fleet.
void set_use_predicted_free_ms(bool on);

}  // namespace foxburrow
