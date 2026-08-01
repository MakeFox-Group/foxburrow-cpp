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
#include <queue>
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

    // Push work onto the runner's inbox. Wakes the runner thread.
    void push(Work w);

    // Cooperative shutdown. Drains current work then exits.
    void shutdown();

    std::size_t inbox_depth() const;

private:
    void loop();

    Lane&                   lane_;
    foxburrow::StageBus&    bus_;
    mutable std::mutex      mu_;
    std::condition_variable cv_;
    std::queue<Work>        inbox_;
    std::atomic<bool>       stop_{false};
    // Stages actually EXECUTING on this card. Should never exceed 1 (the tagger
    // is the documented exception), but placement checks occupancy ~200ms before
    // it is taken, so two stages can land on the same "idle" card and then
    // serialise on the hardware. Counted so the violation is visible and its
    // cost can be billed out of the loser's compute time rather than silently
    // inflating it.
    std::atomic<int>        stages_in_flight_{0};

    // MUST BE THE LAST MEMBER. Members are constructed in declaration order and
    // the constructor STARTS this thread, which immediately enters loop() and
    // reads mu_, cv_, inbox_ and stop_. Declared above them (as it was), the
    // thread raced their construction — it could lock a mutex and pop a queue
    // that had not been constructed yet.
    std::thread             thread_;
};

}  // namespace foxburrow
