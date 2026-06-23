// Stage — the new typed Stage hierarchy.
//
// Lives in foxburrow to coexist with the legacy stage_bus.hpp's
// StageBus (which is reused — see note below).
//
// Per ARCHITECTURE.md §1.6 + COMPONENTS.md §C. Stages are
// daemon-internal sub-units of composite Jobs (Generate). Atomic
// Jobs do NOT have Stages — they run via Job::run(Gpu&).
//
// Stages publish outputs to a StageBus and pull inputs from it. The
// existing foxburrow::StageBus (include/foxburrow/stage.hpp) is reused
// — its tensor-shuttle semantics are the same in the new design. We
// only add new Stage subclasses that publish to it.

#pragma once

#include "foxburrow/stage_bus.hpp"     // legacy StageBus reused

#include "foxburrow/gpu.hpp"
#include "foxburrow/model.hpp"
#include "foxburrow/job.hpp"        // SchedulingClass + JobId
#include "foxburrow/stage_role.hpp" // StageRole + the classify_stage default

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace foxburrow {
class StageBus;   // forward (defined in stage.hpp)
}

namespace foxburrow {

using StageId = std::string;
using OpTag   = std::string;

enum class StageState : std::uint8_t {
    Pending   = 0,   // waiting on inputs
    Ready     = 1,   // inputs satisfied; eligible for placement
    Assigned  = 2,   // scheduler picked a GPU
    Running   = 3,
    Done      = 4,
    Failed    = 5,
    Cancelled = 6,
};

// Reference to an upstream stage's output slot. The producer is identified POSITIONALLY by its index in
// decompose()'s vector — the authored identity. admit_stage_dag mints each stage's id (job_id + "#" +
// index) and resolves producer_index → producer_stage_id (the runtime bus / lookup key) before any stage
// runs, so run() / inputs_satisfied / the scheduler keep using the resolved string id. slot picks which of
// the producer's declared outputs.
struct OutputRef {
    int     producer_index = -1;   // position in decompose()'s vector; authored by the decomposer
    int     slot           = 0;
    StageId producer_stage_id{};   // resolved at admit from producer_index ("" until then)
};

// Declaration of an output slot the stage publishes. The consumer
// count is needed by the bus for refcounted free.
struct OutputDecl {
    int slot           = 0;
    int consumer_count = 1;
};

class Stage {
public:
    // The id is NOT passed in — it's POSITIONAL, minted by the engine (admit_stage_dag) from the stage's
    // index in decompose()'s vector. Subclasses pass only job_id/op_tag/sched/model.
    Stage(JobId job_id, OpTag op_tag,
          SchedulingClass sc, ModelRef model);
    virtual ~Stage();

    Stage(const Stage&) = delete;
    Stage& operator=(const Stage&) = delete;

    // Identity
    const StageId&  id()           const { return id_; }
    // Engine-only: admit_stage_dag mints the positional id (job_id + "#" + index) before the stage runs,
    // then resolves every input/after OutputRef.producer_index → the producer's minted id (the bus key).
    void            set_id(StageId id) { id_ = std::move(id); }
    void            resolve_refs(const std::vector<StageId>& index_to_id);
    const JobId&    job_id()       const { return job_id_; }
    const OpTag&    op_tag()       const { return op_tag_; }
    SchedulingClass sched_class()  const { return sched_class_; }
    ServiceTier     service_tier() const { return service_tier_; }   // §U.7 (stamped from parent job)
    void            set_service_tier(ServiceTier t) { service_tier_ = t; }
    const ModelRef& model_ref()    const { return model_; }

    // Bus handshake — subclass populates these in its constructor.
    const std::vector<OutputRef>&  inputs()  const { return inputs_; }
    // Control-only ordering edges (Tekton runAfter / Dagster Nothing): the stage waits for each producer
    // to reach Done but takes NO tensor from it. Used where the data is handed over a side-channel (the
    // SdxlBaseContextRegistry) rather than the bus, so the edge needs gating without a placeholder publish.
    const std::vector<OutputRef>&  after()   const { return after_; }
    const std::vector<OutputDecl>& outputs() const { return outputs_; }

    // Cost (true value; subclass computes from runtime params).
    virtual std::size_t expected_vram_cost(const Gpu& g) const = 0;
    std::size_t         current_vram_cost() const { return current_bytes_.load(); }

    // Output pixels at this stage's working resolution (width*height). Used by
    // the scheduler's per-card fit gate so a pixel-bounded stage (denoise /
    // VAE decode) is never placed on a GPU too small to hold it. Default 0 =
    // not pixel-bounded (text encode, finalize, tiny stages) → no fit gate.
    virtual std::size_t footprint_pixels() const { return 0; }

    // Lifecycle role (Prep / Head / Denoise / TailDrain / Atomic) — drives the driver's per-stage routing
    // and the CPU-lane gating for Prep. Defaults to the op_tag substring scan (classify_stage); subclasses
    // override to DECLARE their role explicitly rather than have it inferred from the op-tag string.
    virtual StageRole role() const { return classify_stage(op_tag_); }

    // State
    StageState  state()         const { return state_.load(std::memory_order_acquire); }
    void        set_state(StageState s);
    double      progress_pct()  const { return progress_.load(std::memory_order_acquire); }
    void        set_progress(double pct);
    std::string error_message() const;
    void        set_error(std::string msg);

    // Execute. Implementations read inputs from `bus`, run the op on
    // `g`, publish outputs to `bus`. On success, must call set_state
    // (Done); on failure, set_error + set_state(Failed). The scheduler
    // does NOT catch exceptions thrown from run — subclasses must
    // wrap.
    virtual void run(Gpu& g, foxburrow::StageBus& bus) = 0;

protected:
    void declare_input(OutputRef ref);
    void declare_after(OutputRef ref);   // control-only ordering dep (no tensor moved)
    void declare_output(OutputDecl decl);
    void record_running_bytes(std::size_t b) { current_bytes_.store(b); }

private:
    StageId         id_;
    JobId           job_id_;
    OpTag           op_tag_;
    SchedulingClass sched_class_;
    ServiceTier     service_tier_ = ServiceTier::Premium;
    ModelRef        model_;

    std::vector<OutputRef>  inputs_;
    std::vector<OutputRef>  after_;     // control-only ordering deps — gated on producer Done, no bus take
    std::vector<OutputDecl> outputs_;

    std::atomic<StageState> state_{StageState::Pending};
    std::atomic<double>     progress_{0.0};
    std::atomic<std::size_t> current_bytes_{0};

    mutable std::mutex mu_;   // protects error_
    std::string        error_;
};

}  // namespace foxburrow
