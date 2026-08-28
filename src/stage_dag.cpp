#include "foxburrow/stage.hpp"

#include <ATen/cuda/CUDAContext.h>   // source-stream drain before a cross-card D2H
#include <c10/cuda/CUDAGuard.h>

namespace foxburrow {

Stage::Stage(JobId job_id, OpTag op_tag,
             SchedulingClass sc, ModelRef model)
    : job_id_(std::move(job_id)),    // id_ is minted later by admit_stage_dag (positional)
      op_tag_(std::move(op_tag)),
      sched_class_(sc),
      model_(std::move(model)) {}

Stage::~Stage() = default;

bool Stage::set_state(StageState s) {
    // FIRST TERMINAL WINS, for live AND terminal targets alike.
    //
    // The live case has always CAS'd: the reaper and the runner race here and a
    // plain check would let both pass and one resurrect a terminal stage. The
    // terminal case fell through to an unconditional store, so Done overwrote
    // Cancelled — and every stage self-stamps Done at the end of its run() body.
    // A stage the stall reaper had already Cancelled therefore came back Done a
    // moment later, which made WorkQueue::on_stage_complete's late-done drop
    // guard unreachable: it tests for a non-Done current state, and the state was
    // always Done by the time it looked. The result was a StageDone published for
    // a stage the bot had been told was cancelled, a Done stage record inside a
    // Failed job, and a wasted all-stages readiness rescan.
    //
    // Making the transition first-wins gives the terminal state exactly one
    // owner and turns that guard live, without having to remove the trailing
    // set_state(Done) from forty-odd run() bodies.
    StageState cur = state_.load(std::memory_order_acquire);
    for (;;) {
        if (cur == StageState::Done || cur == StageState::Failed
            || cur == StageState::Cancelled)
            return false;   // already terminal — the first one stands
        if (state_.compare_exchange_weak(cur, s,
                                         std::memory_order_acq_rel,
                                         std::memory_order_acquire))
            return true;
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
    // LOCKED. This map used to be touched only by the runner thread that is
    // executing run(), which is why it needed no synchronisation. That stopped
    // being true when clear_input_cache() gained callers on the WS/asio and
    // driver threads (the cancel / stage-fail / job-fail doors): those run while
    // the stage may still be executing — the cancel path's own comment says the
    // stage records linger precisely so "a stage still finishing on a GPU keeps
    // its record". A clear() landing inside this function's emplace is
    // concurrent mutation of one unordered_map, i.e. a torn bucket list or a
    // double-freed node, in a long-lived daemon.
    //
    // The returned tensor is a by-value handle with an atomic refcount, so a
    // concurrent clear() can never destroy a tensor out from under live compute.
    // The container is the whole hazard.
    {
        std::lock_guard<std::mutex> lk(cache_mu_);
        if (auto it = input_cache_.find(input_idx); it != input_cache_.end()) {
            if (it->second.defined() && it->second.device() != dev) {
                // GPU->GPU through the host: arena granules carry an access
                // descriptor for their owning device only, and the prod box
                // has no P2P between any pair, so a direct device-to-device
                // copy fails with cudaErrorInvalidValue. Same rule as
                // StageBus::take's migration (see the long note there).
                //
                // SOURCE-DEVICE DRAIN before the D2H. StageBus::take fences
                // this handoff on the producer's recorded event (both
                // streams) after cross-card reads returned half-written
                // latents; this path has no event to block on — the cache
                // holds a bare tensor, not the bus slot. Until c8ab976 the
                // copy always threw before reaching the GPU, so the gap was
                // never exercised; now that it succeeds, drain the SOURCE
                // card's stream so the D2H cannot read kernels still in
                // flight. It fires only on a cross-card retry, where the
                // job has already paid an OOM teardown.
                if (it->second.device().is_cuda() && dev.is_cuda()) {
                    const auto src = it->second.device();
                    {
                        c10::cuda::CUDAGuard g(src);
                        at::cuda::getCurrentCUDAStream(src.index()).synchronize();
                    }
                    it->second = it->second.to(torch::kCPU).to(dev);
                } else {
                    it->second = it->second.to(dev);
                }
            }
            return it->second;   // by-value copy — safe once the lock drops
        }
    }
    // bus.take() can BLOCK on the producer's condvar, so it must not run under
    // cache_mu_ — parking the asio cancel thread behind a producer would be a
    // worse bug than the one this lock fixes.
    const OutputRef& ref = inputs_.at(static_cast<std::size_t>(input_idx));
    torch::Tensor t = bus.take(ref.producer_stage_id, ref.slot, dev);
    {
        std::lock_guard<std::mutex> lk(cache_mu_);
        input_cache_.emplace(input_idx, t);   // emplace, not assign: a clear()
    }                                         // that raced us leaves it consistent
    return t;
}

void Stage::clear_input_cache() {
    // Swap out under the lock and destruct OUTSIDE it, so cudaFree never runs
    // while a peer thread is blocked on cache_mu_.
    std::unordered_map<int, torch::Tensor> dead;
    {
        std::lock_guard<std::mutex> lk(cache_mu_);
        dead.swap(input_cache_);
    }
}

}  // namespace foxburrow
