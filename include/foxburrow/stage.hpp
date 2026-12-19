// Independently scheduled execution unit with explicit dependencies and outputs.

#pragma once

#include "foxburrow/failure.hpp"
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
namespace plan { struct PlanProbe; }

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

    // What the stage publishes in `slot` whatever plan it runs with: a picture in host memory, whose size is
    // the request's. Said without a plan, so the stages after one that cannot be planned before its turn
    // (an upscaler prepared only once its producers are done) are still planned ahead of it
    // (SchedulerDriver::planned_output_of). None: the output follows the plan (StageResourcePlan::outputs).
    virtual std::optional<PlannedOutput> declared_output(int /*slot*/) const { return std::nullopt; }

    // Current footprint declaration. Resource-plan migration replaces family estimates.
    virtual std::vector<StageResourcePlan> resource_plans(
        const Gpu& g, const std::vector<torch::Tensor>& inputs) const;
    virtual void prepare_for_claim(Lane&) {}
    virtual torch::Device input_device(const Gpu& card, std::size_t) const {
        return card.device();
    }
    // `probe` (a coverage probe, plan_cache.hpp PlanProbe): the stage is planned at the probe's sizes instead
    // (probe_resource_plans, under PlanProbeScope), for the plan cache alone: nothing is returned, the
    // stage's book is left as it was. Throws plan::PlanProbeRefused when the probe cannot be made.
    std::vector<StageResourcePlan> resource_plans_for_inputs(
        const Gpu& g, const std::vector<torch::Tensor>& inputs, const plan::PlanProbe* probe = nullptr) const;
    // Runs the stage's planner on `card` as a job of the probe's shape would (PlanProbe::shape): its every
    // read of the job's request gives the probed sizes (apply_probe_shape), and a planner whose inputs' sizes
    // follow them plans from inputs of those sizes (fb::phantom_like). The default is the stage's own
    // resource_plans; a stage that keeps its job's sizes in members replaces them here. Whatever the planner
    // then does not ask as the probe meant is refused in plan_stage: plan::PlanProbeRefused.
    virtual void probe_resource_plans(const Gpu& card, const std::vector<torch::Tensor>& inputs,
                                      const plan::PlanProbe& probe) const;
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
    // The committed plan with its card (null and -1: none), for whoever plans this stage's consumers.
    std::pair<std::shared_ptr<const StageResourcePlan>, int> committed_resource_plan() const {
        std::lock_guard lk(plan_mu_);
        return {committed_plan_, committed_plan_ ? committed_plan_device_ : -1};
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
    double      progress_pct()  const { return progress_.load(std::memory_order_acquire); }
    void        set_progress(double pct);
    std::string error_message() const;
    void        set_error(std::string msg);

    // Prepare outputs and return; the executor verifies completion before
    // WorkQueue commits Done and promotes consumers. Throw on failure.
    // Finalizers defer their payload here rather than publishing job success.
    void set_job_result(JobResult result);
    std::unique_ptr<JobResult> take_job_result();

    virtual void run(Lane& lane, foxburrow::StageBus& bus) = 0;

    // ── Per-stage OOM retry ───────────────────────────────────────────────────
    // A retriable stage takes its inputs via take_or_cached(), which caches each
    // taken tensor. On an OOM the runner hard-evicts the card and re-runs the SAME
    // stage in place — take_or_cached then returns the cached inputs instead of
    // re-taking a now-consumed bus slot, so we retry just this stage on a cleared
    // card rather than failing the whole job and re-running every producer stage.
    // DEFAULT TRUE (owner ruling: no job can be non-retryable). Every stage in
    // the tree consumes bus inputs exclusively through take_or_cached() — a
    // stage may only override to false if it has a consume-once side effect it
    // provably cannot cache, and the build tripwire (no direct bus.take in run
    // bodies, tools/testset/check_no_bus_take.sh) exists to keep that set
    // empty.
    virtual bool retriable() const { return true; }
    int  oom_attempts() const { return oom_attempts_; }
    void note_oom_attempt() { ++oom_attempts_; }
    // Fresh in-place budget on each cross-card requeue (RT-1): without this,
    // a stage whose budget was spent on card A reached the torch as the FIRST
    // action on card B — evict->retry->torch inverted into evict->torch. The
    // futility stamp still progresses via requeue_count_, so the torch
    // loop-guard is unaffected.
    void reset_oom_attempts() { oom_attempts_ = 0; }

    // ── Cross-card re-queue budget (unrecoverable OOM) ────────────────────────
    // When in-place retry is exhausted the runner returns the stage to the READY
    // pool instead of cascade-failing the job, so a HEALTHY card can run it while
    // the OOMing card is offlined locally. Bounded: a stage whose working set
    // genuinely exceeds every card would otherwise walk the fleet, offlining card
    // after card. On exhaustion the runner falls back to on_stage_failed and the
    // job fails out to the bot exactly as before.
    static constexpr int kMaxRequeues = 2;
    int  requeue_count() const { return requeue_count_; }
    void note_requeue() { ++requeue_count_; }

    // CUDA ordinals that already failed this stage with an unrecoverable OOM.
    // The re-queue above only works if the retry lands somewhere ELSE, and
    // nothing made that true: place() re-scores from scratch, and the card that
    // just OOM'd is the WARMEST card in the fleet for this stage — it loaded the
    // model moments ago — so warm_bonus pulled the retry straight back onto it.
    // Both attempts then died on the same starved card within seconds and the
    // whole job bounced to the bot, re-admitted as a new generation, and reloaded
    // every component again. Prod showed one job burning five generations and
    // seventeen repeats of a single 6 s CLIP-G load, all of it billed to the user
    // as GPU time.
    //
    // Recorded per stage object, so it lives exactly as long as one generation's
    // retry budget. Advisory only: the driver drops the exclusion when it would
    // leave nowhere to run (see scheduler_driver's ready-stage placement).
    //
    // LOCKED, and returned BY VALUE. The write happens on the gpu_runner thread
    // inside the OOM handler; the read happens on the scheduler-driver thread
    // while placing ready stages. Those are different threads with no lock in
    // common on this path, and a std::set being rebalanced under a concurrent
    // iteration is a torn tree in a daemon that runs for weeks. Its own mutex
    // rather than mu_: that one guards error_, and an insert has no business
    // queueing behind an error-string read.
    std::set<int> oom_devices() const {
        std::lock_guard lk(oom_mu_);
        return oom_devices_;
    }
    void note_oom_device(int cuda_index) {
        std::lock_guard lk(oom_mu_);
        oom_devices_.insert(cuda_index);
    }
    void clear_input_cache() noexcept;   // release cached inputs — runner calls this on success
    // Snapshot actual bus/cache storage without consuming it. Retains storage
    // across the admission transaction; retry cache entries override bus inputs.
    virtual std::vector<torch::Tensor> retained_inputs(const StageBus& bus) const;
    void set_host_preparation(std::shared_ptr<PreparedHostStorage> storage);
    std::shared_ptr<PreparedHostStorage> retain_host_preparation() const;
    // A physical composite retains every original stage's immutable host
    // preparation through the shared completion barrier.  The scalar helper
    // remains the storage interface for ordinary DAG stages.
    virtual std::vector<std::shared_ptr<PreparedHostStorage>>
    retain_host_preparations() const;
    // Admission may bind the exact retained inputs used for a physical
    // composite's claim. Ordinary stages consume through their authored bus
    // edges and ignore this hook.
    virtual void bind_execution_inputs(std::vector<torch::Tensor>) {}
    // Physical composites defer member-local terminal publication until the
    // runner has emitted timing for every member. Shared execution failures
    // still throw and use the ordinary fanout path.
    virtual std::vector<std::pair<StageId, Failure>>
    take_execution_member_failures() { return {}; }
    void clear_host_preparation();

protected:
    void declare_input(OutputRef ref);
    void declare_after(OutputRef ref);   // control-only ordering dep (no tensor moved)
    void declare_after(const std::vector<OutputRef>& refs);   // each of them
    // A preparation stage for `target`: after the job's root (index 0) and
    // after everything `target` itself waits for (its inputs and after-edges),
    // so it prepares no earlier than its target could otherwise start.
    void declare_after_target(const Stage& target);
    void declare_output(OutputDecl decl);
    void record_running_bytes(std::size_t b) { current_bytes_.store(b); }

    // Take input `input_idx` from the bus, caching it so a post-OOM in-place re-run
    // reuses it instead of re-taking a consumed bus slot (see retriable()). First call
    // takes + caches; subsequent calls return the cache. Retriable stages use this in
    // place of a direct bus.take(); non-retriable stages need not.
    torch::Tensor take_or_cached(foxburrow::StageBus& bus, int input_idx, torch::Device dev);

private:
    mutable std::mutex transfer_demand_mu_;
    mutable std::string transfer_demand_key_;
    mutable std::vector<ComponentTransferDemand> transfer_demand_cache_;
    mutable std::unordered_map<int, std::vector<ComponentTransferDemand>> known_transfer_demands_;
    // Written and consumed by this stage's executor only.
    std::unique_ptr<JobResult> job_result_;
    StageId         id_;
    JobId           job_id_;
    std::uint64_t   attempt_id_ = 0;
    OpTag           op_tag_;
    SchedulingClass sched_class_;
    ModelRef        model_;
    std::shared_ptr<const StageModelIdentity> model_identity_;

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
