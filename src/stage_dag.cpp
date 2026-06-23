#include "foxburrow/stage.hpp"

namespace foxburrow {

Stage::Stage(StageId id, JobId job_id, OpTag op_tag,
             SchedulingClass sc, ModelRef model)
    : id_(std::move(id)),
      job_id_(std::move(job_id)),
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

void Stage::declare_output(OutputDecl decl) {
    outputs_.push_back(std::move(decl));
}

}  // namespace foxburrow
