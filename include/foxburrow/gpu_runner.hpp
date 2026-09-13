// GpuRunner — per-GPU executor thread.
//
// One runner per Gpu. Pulls Job or Stage items from its inbox and
// invokes their run() on its bound GPU. On success, notifies the
// WorkQueue (on_job_complete or on_stage_complete). On failure,
// the corresponding failed-event path.
//
// This is the counterpart to the legacy Dispatcher::Worker's
// async_loop. It owns nothing but its thread + inbox; all model
// loading + execution happens inside the Job/Stage::run() body.

#pragma once

#include "foxburrow/gpu.hpp"
#include "foxburrow/lane.hpp"
#include "foxburrow/job.hpp"
#include "foxburrow/stage.hpp"

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <deque>
#include <exception>
#include <thread>
#include <variant>

namespace foxburrow {
class StageBus;
}

namespace foxburrow {

class GpuRunner {
public:
    // Drives ONE scheduler lane. Lane state (inbox depth, active model,
    // current op, the CUDA stream) is the runner's own; work executes against
    // lane.card(), which is shared with any split siblings.
    GpuRunner(Lane& lane, foxburrow::StageBus& bus);
    ~GpuRunner();

    GpuRunner(const GpuRunner&) = delete;
    GpuRunner& operator=(const GpuRunner&) = delete;

    using Work = std::variant<std::shared_ptr<Job>, std::shared_ptr<Stage>>;

    // Allocate inbox storage and assign work under the same lock that makes
    // it visible to the runner. Failure leaves its state and pending count
    // unchanged; a terminal item is never admitted.
    bool try_push(Work w) noexcept;

    // Cooperative shutdown. Drains current work then exits.
    void shutdown();

    std::size_t inbox_depth() const;

    // Startup barrier: no scheduler work until this thread owns its library state.
    void wait_ready();

private:
    void loop();
    void startup_failed(std::exception_ptr error);

    Lane&                   lane_;
    foxburrow::StageBus&    bus_;
    mutable std::mutex      mu_;
    std::condition_variable cv_;
    std::deque<Work>        inbox_;
    std::atomic<bool>       stop_{false};
    bool                    ready_ = false;
    std::exception_ptr      startup_error_;
    // (The per-runner `stages_in_flight_` counter is DELETED. Occupancy is a
    // property of the CARD, and this runner is single-threaded and synchronous,
    // so it could only ever read 1 — the contention warn and the overlap
    // billing it fed were both dead. The two real overlaps on a card, a split
    // sibling lane and the off-pool tagger, each register against the card's
    // ledger and are invisible to any per-runner state. run_and_finish now
    // samples Gpu::inflight_stages().)

    // MUST BE THE LAST MEMBER. Members are constructed in declaration order and
    // the constructor STARTS this thread, which immediately enters loop() and
    // reads mu_, cv_, inbox_ and stop_. Declared above them (as it was), the
    // thread raced their construction — it could lock a mutex and pop a queue
    // that had not been constructed yet.
    std::thread             thread_;
};

}  // namespace foxburrow
