#include "foxburrow/stage.hpp"
#include "foxburrow/tensor_transfer.hpp"
#include "foxburrow/job.hpp"


namespace foxburrow {

Stage::Stage(JobId job_id, OpTag op_tag,
             SchedulingClass sc, ModelRef model)
    : job_id_(std::move(job_id)),    // id_ is minted later by admit_stage_dag (positional)
      op_tag_(std::move(op_tag)),
      sched_class_(sc),
      model_(std::move(model)) {}

Stage::~Stage() = default;

void Stage::set_job_result(JobResult result) {
    job_result_ = std::make_unique<JobResult>(std::move(result));
}

std::unique_ptr<JobResult> Stage::take_job_result() {
    return std::move(job_result_);
}

void Stage::restart_wait() {
    ready_since_.store(std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_release);
    restarted_.store(true, std::memory_order_release);
}

bool Stage::set_state(StageState s) {
    // Cancellation and completion compete for one terminal transition.
    StageState cur = state_.load(std::memory_order_acquire);
    // (its first Ready, written before Ready is published, so nobody sees the
    // stage Ready without it)
    if (s == StageState::Ready) {
        std::chrono::steady_clock::rep unset = 0;
        (void)ready_since_.compare_exchange_strong(unset,
            std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_acq_rel);
    }
    for (;;) {
        if (cur == StageState::Done || cur == StageState::Failed
            || cur == StageState::Cancelled)
            return false;   // already terminal — the first one stands
        if (state_.compare_exchange_weak(cur, s,
                                         std::memory_order_acq_rel,
                                         std::memory_order_acquire)) {
            return true;
        }
    }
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

void Stage::declare_after(const std::vector<OutputRef>& refs) {
    after_.insert(after_.end(), refs.begin(), refs.end());
}

void Stage::declare_after_target(const Stage& target) {
    declare_after(OutputRef{0, 0});
    declare_after(target.inputs());
    declare_after(target.after());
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
    torch::Tensor cached;
    bool found = false;
    std::uint64_t generation = 0;
    {
        std::lock_guard lock(cache_mu_);
        generation = input_cache_generation_;
        auto [it, inserted] = input_cache_.try_emplace(input_idx);
        if (!inserted) {
            cached = it->second;
            found = true;
        }
    }
    // Neither producer waits nor CUDA copies hold the cancellation mutex.
    // The prior attempt's executor completes its stream before requeue.
    torch::Tensor result;
    try {
        if (found) {
            result = copy_stage_tensor(cached, dev);
        } else {
            const auto& ref = inputs_.at(static_cast<std::size_t>(input_idx));
            result = bus.take(ref.producer_stage_id, ref.slot, dev);
        }
    } catch (...) {
        if (!found) {
            std::lock_guard lock(cache_mu_);
            if (generation == input_cache_generation_) input_cache_.erase(input_idx);
        }
        throw;
    }
    torch::Tensor retired;
    {
        std::lock_guard lock(cache_mu_);
        // A cancel/clear during the transfer invalidates this cache write. The
        // running consumer still owns its result; it cannot resurrect the cache.
        if (generation == input_cache_generation_) {
            const auto it = input_cache_.find(input_idx);
            if (it != input_cache_.end() && (!found ||
                it->second.unsafeGetTensorImpl() == cached.unsafeGetTensorImpl())) {
                retired = std::move(it->second);
                it->second = result;
            }
        }
    }
    return result;
}

void Stage::clear_input_cache() {
    // Swap out under the lock and destruct OUTSIDE it, so cudaFree never runs
    // while a peer thread is blocked on cache_mu_.
    std::unordered_map<int, torch::Tensor> dead;
    std::shared_ptr<PreparedHostStorage> host;
    {
        std::lock_guard<std::mutex> lk(cache_mu_);
        ++input_cache_generation_;
        dead.swap(input_cache_);
        host.swap(host_preparation_);
    }
}

void Stage::set_host_preparation(std::shared_ptr<PreparedHostStorage> storage) {
    {
        std::lock_guard lock(cache_mu_);
        const auto current = state();
        if (current != StageState::Done && current != StageState::Failed &&
            current != StageState::Cancelled) host_preparation_.swap(storage);
    }
}

std::shared_ptr<PreparedHostStorage> Stage::retain_host_preparation() const {
    std::lock_guard lock(cache_mu_);
    return host_preparation_;
}

std::vector<std::shared_ptr<PreparedHostStorage>>
Stage::retain_host_preparations() const {
    auto storage = retain_host_preparation();
    if (!storage) return {};
    return {std::move(storage)};
}

void Stage::clear_host_preparation() {
    std::shared_ptr<PreparedHostStorage> retired;
    {
        std::lock_guard lock(cache_mu_);
        retired.swap(host_preparation_);
    }
}

std::vector<torch::Tensor> Stage::retained_inputs(const StageBus& bus) const {
    auto result = bus.retained_inputs(inputs_);
    std::lock_guard lock(cache_mu_);
    for (const auto& [index, tensor] : input_cache_)
        if (index >= 0 && static_cast<std::size_t>(index) < result.size())
            result[static_cast<std::size_t>(index)] = tensor;
    return result;
}

}  // namespace foxburrow
