// SchedulerDriver — event-driven placement loop.
//
// Single thread. Wakes on:
//   - Job submission (a Job entered the queue Queued).
//   - Stage Ready promotion (inputs satisfied; eligible to place).
//   - GpuReady (a runner just freed; may now fit pending work).
//   - GpuOnline (recovery; reconsider pending work).
//
// For each ready item, calls Scheduler::place(). On Placement, pushes
// to the target GpuRunner. On RejectReason, item stays Queued and
// will be reconsidered on the next event.

#pragma once

#include "foxburrow/event_bus.hpp"
#include "foxburrow/gpu_runner.hpp"
#include "foxburrow/scheduler.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace foxburrow {

class SchedulerDriver {
public:
    // Constructs a runner per Gpu. `bus` is the shared StageBus used
    // by every runner. `reap_ttl` is how long a terminal Job's metadata
    // is retained before the loop reaps it from the WorkQueue (0 = never).
    SchedulerDriver(EventBus& events, foxburrow::StageBus& bus,
                    std::chrono::seconds reap_ttl = std::chrono::seconds(120));
    ~SchedulerDriver();

    SchedulerDriver(const SchedulerDriver&) = delete;
    SchedulerDriver& operator=(const SchedulerDriver&) = delete;

    void start();
    void stop();

    Scheduler& scheduler() { return scheduler_; }

private:
    void loop();
    void wake();

    EventBus&                events_;
    foxburrow::StageBus&     bus_;
    std::chrono::seconds     reap_ttl_;
    Scheduler                scheduler_;
    std::vector<std::unique_ptr<GpuRunner>> runners_;

    mutable std::mutex       mu_;
    std::condition_variable  cv_;
    std::atomic<bool>        wake_pending_{false};
    std::atomic<bool>        stop_{false};
    std::thread              thread_;

    // Event subscriptions held so we can unsubscribe at shutdown.
    SubscriberId sub_job_submitted_ = 0;
    SubscriberId sub_stage_ready_   = 0;
    SubscriberId sub_gpu_ready_     = 0;
    SubscriberId sub_gpu_online_    = 0;
};

}  // namespace foxburrow
