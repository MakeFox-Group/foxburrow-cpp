#include "foxburrow/stage.hpp"

namespace foxburrow {

Stage::Stage(JobId job_id, OpTag op_tag,
             SchedulingClass sc, ModelRef model)
    : job_id_(std::move(job_id)),    // id_ is minted later by admit_stage_dag (positional)
      op_tag_(std::move(op_tag)),
      sched_class_(sc),
      model_(std::move(model)) {}

Stage::~Stage() = default;

bool Stage::set_state(StageState s) {
    const bool to_live = (s == StageState::Pending  || s == StageState::Ready
                       || s == StageState::Assigned || s == StageState::Running);
    if (to_live) {
        // CAS rather than load-then-store: the reaper and the runner can race
        // here, and a plain check would let both pass and one resurrect a
        // terminal stage.
        StageState cur = state_.load(std::memory_order_acquire);
        for (;;) {
            if (cur == StageState::Done || cur == StageState::Failed
                || cur == StageState::Cancelled)
                return false;
            if (state_.compare_exchange_weak(cur, s,
                                             std::memory_order_acq_rel,
                                             std::memory_order_acquire))
                return true;
        }
    }
    state_.store(s, std::memory_order_release);
    return true;
}

void Stage::set_progress(double pct) {
    if (pct < 0.0) pct = 0.0;
    if (pct > 100.0) pct = 100.0;
    progress_.store(pct, std::memory_order_release);
}

std::string Stage::error_message() const {
    std::lock_guard lk(mu_);
    return error_;
}

void Stage::set_error(std::string msg) {
    std::lock_guard lk(mu_);
    error_ = std::move(msg);
}

void Stage::declare_input(OutputRef ref) {
    inputs_.push_back(std::move(ref));
}

void Stage::declare_after(OutputRef ref) {
    after_.push_back(std::move(ref));
}

void Stage::resolve_refs(const std::vector<StageId>& index_to_id) {
    // Engine-only (admit_stage_dag): turn each authored producer_index into the producer's minted id.
    // .at() backstops a bad index; admit's topological lint should have rejected it with a clearer error.
    auto resolve = [&](OutputRef& ref) {
        ref.producer_stage_id = index_to_id.at(static_cast<std::size_t>(ref.producer_index));
    };
    for (auto& ref : inputs_) resolve(ref);
    for (auto& ref : after_)  resolve(ref);
}

void Stage::declare_output(OutputDecl decl) {
    outputs_.push_back(std::move(decl));
}

torch::Tensor Stage::take_or_cached(foxburrow::StageBus& bus, int input_idx,
                                    torch::Device dev) {
    // First take pulls (and consumes) the bus slot and caches the tensor; a re-run
    // after an OOM hard-evict returns the cache so the consumed slot is never re-read.
    //
    // The cached tensor is MIGRATED to `dev` when it doesn't already live there. An
    // in-place retry re-runs on the same card, so the common case is a no-op — but an
    // unrecoverable OOM now RE-POOLS the stage (WorkQueue::requeue_stage) and the
    // scheduler may place the re-run on a DIFFERENT GPU, with the bad card offlined
    // underneath it. Returning the old card's tensor there would feed a foreign-device
    // input into the forward (cross-device operand error, or worse a silent fault on a
    // card we just declared bad). The bus slot is already consumed, so this cache is the
    // only copy: migrate it and keep the migrated tensor so a third attempt is free.
    if (auto it = input_cache_.find(input_idx); it != input_cache_.end()) {
        if (it->second.defined() && it->second.device() != dev) {
            it->second = it->second.to(dev);
        }
        return it->second;
    }
    const OutputRef& ref = inputs_.at(static_cast<std::size_t>(input_idx));
    torch::Tensor t = bus.take(ref.producer_stage_id, ref.slot, dev);
    input_cache_.emplace(input_idx, t);
    return t;
}

void Stage::clear_input_cache() {
    input_cache_.clear();
}

}  // namespace foxburrow
