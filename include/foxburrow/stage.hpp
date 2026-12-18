// Independently scheduled execution unit with explicit dependencies and outputs.

#pragma once

#include "foxburrow/stage_bus.hpp"     // tensor and output ownership

#include "foxburrow/gpu.hpp"
#include "foxburrow/lane.hpp"
#include "foxburrow/model.hpp"
#include "foxburrow/content_key.hpp"  // Stage::keep_set returns these
#include "foxburrow/stage_model_identity.hpp"
#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/job.hpp"        // SchedulingClass + JobId
#include "foxburrow/stage_role.hpp" // StageRole + the classify_stage default
#include "foxburrow/alloc_owner.hpp"  // Stage IS an allocation owner

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <functional>
#include <memory>
#include <string>
#include <set>
#include <unordered_map>
#include <utility>
#include <optional>
#include <unordered_set>
#include <vector>

namespace foxburrow {

struct JobResult;
struct PreparedHostStorage;
class StageBus;   // forward (defined in stage.hpp)
}

namespace foxburrow {

using StageId = std::string;
using OpTag   = std::string;

class JobWaitClock;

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

class Stage : public fb::AllocOwner {
public:
    // The id is NOT passed in — it's POSITIONAL, minted by the engine (admit_stage_dag) from the stage's
    // index in decompose()'s vector. Subclasses pass only job_id/op_tag/sched/model.
    Stage(JobId job_id, OpTag op_tag,
          SchedulingClass sc, ModelRef model);
    ~Stage() override;

    Stage(const Stage&) = delete;
    Stage& operator=(const Stage&) = delete;

    // Identity
    const StageId&  id()           const { return id_; }
    // Engine-only: admit_stage_dag mints the positional id (job_id + "#" + index) before the stage runs,
    // then resolves every input/after OutputRef.producer_index → the producer's minted id (the bus key).
    void            set_id(StageId id) { id_ = std::move(id); }
    void            resolve_refs(const std::vector<StageId>& index_to_id);
    // Decomposition may attach a common CPU preparation dependency after a
    // concrete stage constructor has declared its operation-specific edges.
    void require_preparation(OutputRef ref) { declare_after(std::move(ref)); }
    const JobId&    job_id()       const { return job_id_; }
    std::uint64_t   attempt_id()   const { return attempt_id_; }
    void            set_attempt_id(std::uint64_t id) { attempt_id_ = id; }
    const OpTag&    op_tag()       const { return op_tag_; }
    // Physical composite stages override this with every original DAG member.
    // Admission uses the complete set for job reservations and family caps;
    // completion still belongs to the original stage ids.
    virtual std::vector<StageExecutionMember> execution_members() const {
        return {{id_, job_id_, attempt_id_}};
    }
    // Non-empty only for a scheduler-created physical composite. The runner
    // uses the original DAG objects for state transitions and WorkQueue events.
    virtual std::vector<std::shared_ptr<Stage>> composite_members() const { return {}; }
    virtual std::vector<std::uint64_t> composite_claim_epochs() const { return {}; }
    SchedulingClass sched_class()  const { return sched_class_; }
    ServiceTier     service_tier() const { return service_tier_; }   // §U.7 (stamped from parent job)
    void            set_service_tier(ServiceTier t) { service_tier_ = t; }
    // §U.7 per-job forcing budget, stamped from the parent Job alongside the tier.
    std::optional<double> urgency_budget_ms() const { return urgency_budget_ms_; }
    void            set_urgency_budget_ms(std::optional<double> ms) { urgency_budget_ms_ = ms; }
    ModelRef model_ref() const {
        return model_identity_ ? model_identity_->model_ref(model_) : model_;
    }
    // Installed during decomposition, before the stage becomes observable.
    void set_model_identity(std::shared_ptr<const StageModelIdentity> identity) {
        model_identity_ = std::move(identity);
    }
    const std::shared_ptr<const StageModelIdentity>& model_identity() const { return model_identity_; }

    // Bus handshake — subclass populates these in its constructor.
    const std::vector<OutputRef>&  inputs()  const { return inputs_; }
    // Control-only ordering edges (Tekton runAfter / Dagster Nothing): the stage waits for each producer
    // to reach Done but takes NO tensor from it. Used where the data is handed over a side-channel (the
    // SdxlBaseContextRegistry) rather than the bus, so the edge needs gating without a placeholder publish.
    const std::vector<OutputRef>&  after()   const { return after_; }
    const std::vector<OutputDecl>& outputs() const { return outputs_; }

    // THE COMPONENTS THIS STAGE MUST KEEP RESIDENT TO RUN (plan §9).
    //
    // Previously open-coded per pipeline as a std::set<ComponentKind> and
    // re-invented inside each family's ensure_vram_for_stage, which is why
    // Gpu::reserve's keep-set had no single producer. A stage DECLARES what it
    // needs; admission maps those keys to resident tokens (Gpu::tokens_for) and
    // pins them for the forward, and placement asks the same question of a card
    // it is considering (Gpu::warm_bytes).
    //
    // Returns CONTENT keys, not labels: two checkpoints whose CLIP-L is
    // byte-identical are the same resident bytes, and a label comparison cannot
    // see that. A stage with nothing to keep returns {} — but it must SAY so.
    // Pure virtual on purpose: a defaulted {} would let a new stage silently
    // declare no keep-set and be admitted without its own weights protected,
    // which is the silent-default class of bug this codebase keeps paying for.
    virtual std::vector<ContentKey> keep_set(const Gpu& g) const = 0;
    // Whether the stage runs a model at all. False only for a stage that SAYS
    // so (a video's NVENC encode); an empty keep_set is not enough, since a
    // stage that could not name its model returns {} too. Defaulted true: a
    // stage that forgets to answer is taken to need its weights, the safe side.
    // (WorkQueue::on_stage_complete: a video whose stages still to run need no
    // weights gives up its card's lane -- Job::weights_done.)
    virtual bool uses_model_weights() const { return true; }

    // keep_set() resolved against the card this stage actually landed on. THE
    // JOIN: keep_set() was implemented on all 43 stages and Gpu::tokens_for()
    // existed, and nothing called tokens_for -- the chain was complete at both
    // ends and connected nowhere. A key with no resident copy resolves to
    // nothing, which is correct: you cannot pin what is not there.
    [[nodiscard]] std::unordered_set<TenantId> keep_tokens(const Gpu& g) const {
        const auto toks = g.tokens_for(keep_set(g));
        return {toks.begin(), toks.end()};
    }

    // fb::AllocOwner: transient/workspace blocks minted while this stage runs
    // point back HERE, so the memory map names them and eviction policy can
    // dyncast — `if (auto* s = dynamic_cast<const Stage*>(owner)) { if
    // (s->progress() > 80) wait-instead-of-evict; }`.
    [[nodiscard]] std::string alloc_owner_name() const override {
        return std::string(op_tag_) + "[job " + job_id_ + "]";
    }

    // Cheap immutable byte declarations, usable before dependency tensors exist.
    // Unknown representations return no speculative demand.
    virtual std::vector<ComponentTransferDemand> component_transfer_demand() const { return {}; }
    std::vector<ComponentTransferDemand> cached_component_transfer_demand(
        const std::string& key,
        const std::function<std::vector<ComponentTransferDemand>()>& builder) const;

    // Byte/count summaries from an already completed operator replay. Empty
    // means no replay is known for this card; never starts planning itself.
    std::vector<ComponentTransferDemand> known_component_transfer_demand(int cuda_index) const;

    // Current footprint declaration. Resource-plan migration replaces family estimates.
    virtual std::vector<StageResourcePlan> resource_plans(
        const Gpu& g, const std::vector<torch::Tensor>& inputs) const;
    virtual void prepare_for_claim(Lane&) {}
    virtual torch::Device input_device(const Gpu& card, std::size_t) const {
        return card.device();
    }
    std::vector<StageResourcePlan> resource_plans_for_inputs(
        const Gpu& g, const std::vector<torch::Tensor>& inputs) const;
    // This stage's book on a card (PlanBook), and one given it: a composite, made anew each pass, is given the
    // book its last build on the card made (SchedulerDriver::build_detached).
    std::shared_ptr<const PlanBook> plan_book(int cuda_index) const {
        std::lock_guard lk(plan_mu_);
        const auto found = plan_books_.find(cuda_index);
        return found == plan_books_.end() ? nullptr : found->second;
    }
    void adopt_plan_book(int cuda_index, std::shared_ptr<const PlanBook> book) const {
        std::shared_ptr<const PlanBook> replaced;   // (let go after the lock)
        std::lock_guard lk(plan_mu_);
        replaced = std::exchange(plan_books_[cuda_index], std::move(book));
    }
    void commit_resource_plan(int cuda_index, StageResourcePlan plan) const {
        auto owned = std::make_shared<const StageResourcePlan>(std::move(plan));
        std::lock_guard lk(plan_mu_);
        committed_plan_ = std::move(owned);
        committed_plan_device_ = cuda_index;
    }
    std::shared_ptr<const StageResourcePlan> committed_resource_plan(int cuda_index) const {
        std::lock_guard lk(plan_mu_);
        return committed_plan_device_ == cuda_index ? committed_plan_ : nullptr;
    }
    void clear_resource_plan() const {
        std::lock_guard lk(plan_mu_);
        committed_plan_.reset();
        committed_plan_device_ = -1;
    }
    // A stage gets one finite opportunity to wait for a cheaper representation.
    // Requoting peers or migrating cards must never move this deadline forward.
    bool allow_resource_completion_wait(double milliseconds, bool& first_wait) const {
        first_wait = false;
        if (!(milliseconds > 0.0) || !std::isfinite(milliseconds)) return false;
        const auto now = std::chrono::steady_clock::now();
        const double representable_ms = std::chrono::duration<double, std::milli>(
            (std::chrono::steady_clock::time_point::max() - now) / 2).count();
        if (milliseconds >= representable_ms) return false;
        std::lock_guard lock(plan_mu_);
        if (!completion_wait_deadline_) {
            completion_wait_deadline_ = now + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::duration<double, std::milli>(milliseconds));
            first_wait = true;
        }
        return now < *completion_wait_deadline_;
    }
    std::optional<std::chrono::steady_clock::time_point> resource_completion_deadline() const {
        std::lock_guard lock(plan_mu_);
        if (completion_wait_expiry_observed_) return std::nullopt;
        if (completion_wait_deadline_ && *completion_wait_deadline_ <= std::chrono::steady_clock::now())
            completion_wait_expiry_observed_ = true;
        return completion_wait_deadline_;
    }
    std::size_t         current_vram_cost() const { return current_bytes_.load(); }

    // Output pixels at this stage's working resolution (width*height). Used by
    // the scheduler's per-card fit gate so a pixel-bounded stage (denoise /
    // VAE decode) is never placed on a GPU too small to hold it. Default 0 =
    // not pixel-bounded (text encode, finalize, tiny stages) → no fit gate.
    virtual std::size_t footprint_pixels() const { return 0; }

    // Longest OUTPUT EDGE in pixels at this stage's working resolution. Gates
    // placement against a card's configured `max_output_edge`, which three
    // comments claimed was enforced while nothing in the tree read the per-card
    // value — the shipped example's asymmetric fleet (4096 / 2048) could place a
    // 4096 job on the 2048-capped card whenever it won on load and residency.
    //
    // Deliberately NOT derived from footprint_pixels(): an edge ceiling and a
    // pixel budget are different gates, and `pixels <= E*E` would pass an
    // 8192x512 stage on a 4096-capped card. Default 0 = not edge-bounded (text
    // encode, finalize, tiny stages) → no per-card gate, same as footprint_pixels.
    virtual std::size_t footprint_edge() const { return 0; }

    // Lifecycle role (Prep / Head / Denoise / TailDrain / Atomic) — drives the driver's per-stage routing
    // and the CPU-lane gating for Prep. Defaults to the op_tag substring scan (classify_stage); subclasses
    // override to DECLARE their role explicitly rather than have it inferred from the op-tag string.
    virtual StageRole role() const { return classify_stage(op_tag_); }

    // A Prep stage whose host source is already warm needs no bounded CPU lane
    // slot: it runs in microseconds and would otherwise queue behind multi-GiB
    // cold checkpoint loads. maltose 2026-09-21: a hires job's 32 MiB ESRGAN
    // prep waited 20 s on the 2-wide cpu_load lane behind other jobs' LoRA
    // warms, three times per job. Default false; Prep subclasses whose
    // source can be probed cheaply override this.
    virtual bool prep_is_warm() const { return false; }

    // State
    StageState  state()         const { return state_.load(std::memory_order_acquire); }
    // No longer wanted: cancelled (the user, WorkQueue::cancel, reap_stalled) or
    // failed from outside (the job died: work_queue.cpp on_job_failed marks its
    // stages Failed). Work still running for it stops at its next boundary.
    bool        withdrawn()     const {
        const auto s = state();
        return s == StageState::Cancelled || s == StageState::Failed;
    }
    // Returns false if REFUSED because the stage is already terminal
    // (Done/Failed/Cancelled) — terminal is FINAL and can never be overwritten
    // by a live state, exactly as for Job::set_state (D#6). Callers moving a
    // stage to a LIVE state must check the result and skip the now-moot work:
    // a stage can be cancelled or reaped after the runner dequeued it.
    bool        set_state(StageState s);
    // Joins the stage to its job's wait clock (WorkQueue::admit_stage_dag): every transition from then on
    // is told to it. Only while Pending: a stage never joins a clock that did not see where it stands.
    void attach_wait_clock(std::shared_ptr<JobWaitClock> clock);

    std::vector<OutputRef>  inputs_;
    std::vector<OutputRef>  after_;     // control-only ordering deps — gated on producer Done, no bus take
    std::vector<OutputDecl> outputs_;

    std::atomic<StageState> state_{StageState::Pending};
    std::shared_ptr<JobWaitClock> wait_clock_;   // (attach_wait_clock; set before the stage is published)
    std::atomic<double>     progress_{0.0};
    std::atomic<std::size_t> current_bytes_{0};
    mutable std::mutex plan_mu_;
    // The plan_stage answers a plan worker's build of this stage received, per card index (PlanBook): what
    // placement, reading without tracing (PlanNoTraceScope), answers a key from that the plan cache no longer
    // remembers (evicted, unshared, never memoized). A key not in it has moved and is built again.
    mutable std::unordered_map<int, std::shared_ptr<const PlanBook>> plan_books_;
    mutable std::shared_ptr<const StageResourcePlan> committed_plan_;
    mutable int committed_plan_device_ = -1;
    mutable std::optional<std::chrono::steady_clock::time_point> completion_wait_deadline_;
    mutable bool completion_wait_expiry_observed_ = false;

    // Per-stage OOM retry state (see retriable() / take_or_cached). input_cache_ holds
    // inputs so an in-place re-run reuses them; oom_attempts_ bounds the retries.
    //
    // CROSS-THREAD. The runner thread fills it inside run(); the WS/asio and
    // driver threads clear it at the cancel / stage-fail / job-fail doors while
    // that stage may still be executing. Its own mutex, NOT mu_ below: mu_ is
    // taken by set_error()/error_message(), which the failure doors also call,
    // and one lock for both would order a container operation behind an error
    // string for no reason.
    mutable std::mutex                     cache_mu_;   // protects input_cache_
    std::unordered_map<int, torch::Tensor> input_cache_;
    std::uint64_t input_cache_generation_ = 0;
    std::shared_ptr<PreparedHostStorage> host_preparation_; // protected by cache_mu_
    int oom_attempts_ = 0;
    int requeue_count_ = 0;
    mutable std::mutex oom_mu_;   // protects oom_devices_
    std::set<int> oom_devices_;   // CUDA ordinals that OOM'd this stage

    mutable std::mutex mu_;   // protects error_
    std::string        error_;
};

}  // namespace foxburrow
