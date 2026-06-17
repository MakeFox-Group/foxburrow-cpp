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

#include <functional>
#include <string>

#include "foxburrow/eviction_planner.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/model.hpp"
#include "foxburrow/job.hpp"
#include "foxburrow/stage.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace foxburrow {

// Lightweight non-owning view used by the scoring core. Built by
// place(Job&) and place(Stage&); their construction is the only
// difference between the two paths.
struct Schedulable {
    OpTag           op_tag;
    ModelRef        model_ref;
    SchedulingClass sched_class = SchedulingClass::Generate;
    std::size_t     expected_vram_cost = 0;
    // Output pixels of this work's resolution (width*height at the stage's
    // working res; for hires the upscaled res). Drives the per-card fit gate
    // so a generate is never forced onto a GPU too small to hold it. 0 = not a
    // pixel-bounded op (no fit gate — e.g. text encode, tag, tiny stages).
    std::size_t     output_pixels = 0;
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

// Scoring weights — INI-tunable per Step 5.K (defaults shown).
struct ScoringWeights {
    double w_transfer = 100.0;   // PCIe + cross-NUMA H2D ms
    double w_evict    =  80.0;   // reload_cost_ms of victims
    double w_resident =  60.0;   // bonus for already-resident model
    double w_shared   =  40.0;   // shared-component bias (e.g. SDXL VAE)
    double w_health   =  15.0;   // recent-error penalty
    double w_thermal  =  10.0;   // throttle penalty
    // w_load was 8.0 — calibrated when the scheduler's job was minimising
    // TOTAL placement cost. That math let residency_bonus (~70 000 score
    // units for a 6 GB resident UNet) dwarf load_penalty (12 000 units per
    // busy stage), so 5+ jobs of the same model stacked on the warm GPU
    // while empty GPUs sat idle waiting. Per direction "Weighting alone
    // should never cause a GPU to not accept a job — the scheduler picks
    // WHICH, not WHETHER" — bumped to 100 (matching w_transfer) so a
    // single busy/queued stage costs ~150 000-250 000 units, larger than
    // any residency saving plus PCIe reload combined. Idle cards now win
    // over warm-but-busy ones (forcing cold-load on an empty card before
    // stacking on a hot one); when EVERY card is busy the residency term
    // still picks the best of them.
    double w_load     = 100.0;   // queue depth + in-flight remaining ms
    double w_node_affinity = 1.0; // model→home-node affinity (penalty is ms-scaled)
    // Fragmentation-minimizing nudge: scales fragmentation_penalty(g), which is
    // bounded (≤200 score units at ratio 1.0). Small by design — biases large
    // work toward cleaner cards without ever gating a card out. 0 disables.
    double w_frag     =  15.0;
};

struct Placement {
    int                     gpu_index = -1;
    foxburrow::eviction::PlanResult eviction_plan;
    double                  score = 0.0;
};

struct RejectReason {
    std::string text;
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

    void set_weights(ScoringWeights w);
    ScoringWeights weights() const;

    // Two placement paths. Both construct a Schedulable internally
    // and delegate to score_and_pick (the shared scoring core).
    // Returns RejectReason if no GPU is eligible (all gates failed
    // OR no GPU can fit even after eviction).
    PlacementDecision place(const Job& job) const;
    PlacementDecision place(const Stage& stage) const;

    // The shared scoring core. Public for tests; in production
    // called only by the two place() methods.
    PlacementDecision score_and_pick(const Schedulable& s) const;

private:
    ScoringWeights w_{};
};

}  // namespace foxburrow
