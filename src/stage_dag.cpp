#include "foxburrow/stage.hpp"

namespace foxburrow {

Stage::Stage(JobId job_id, OpTag op_tag,
             SchedulingClass sc, ModelRef model)
    : job_id_(std::move(job_id)),    // id_ is minted later by admit_stage_dag (positional)
      op_tag_(std::move(op_tag)),
      sched_class_(sc),
      model_(std::move(model)) {}

Stage::~Stage() = default;

void Stage::set_state(StageState s) {
    state_.store(s, std::memory_order_release);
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
    if (auto it = input_cache_.find(input_idx); it != input_cache_.end())
        return it->second;
    const OutputRef& ref = inputs_.at(static_cast<std::size_t>(input_idx));
    torch::Tensor t = bus.take(ref.producer_stage_id, ref.slot, dev);
    input_cache_.emplace(input_idx, t);
    return t;
}

void Stage::clear_input_cache() {
    input_cache_.clear();
}

}  // namespace foxburrow
