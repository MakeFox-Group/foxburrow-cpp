// v2::GpuRunner — per-GPU executor thread.
//
// One runner per Gpu. Pulls Job or Stage items from its inbox and
// invokes their run() on its bound GPU. On success, notifies the
// WorkQueue (on_job_complete or on_stage_complete). On failure,
// the corresponding failed-event path.
//
// This is the v2 counterpart to the legacy Dispatcher::Worker's
// async_loop. It owns nothing but its thread + inbox; all model
// loading + execution happens inside the Job/Stage::run() body.

#pragma once

#include "foxburrow/gpu.hpp"
#include "foxburrow/v2/job.hpp"
#include "foxburrow/v2/stage.hpp"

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

namespace foxburrow::v2 {

class GpuRunner {
public:
    GpuRunner(Gpu& gpu, foxburrow::StageBus& bus);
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

    Gpu&                    gpu_;
    foxburrow::StageBus&    bus_;
    std::thread             thread_;
    mutable std::mutex      mu_;
    std::condition_variable cv_;
    std::queue<Work>        inbox_;
    std::atomic<bool>       stop_{false};
};

}  // namespace foxburrow::v2
