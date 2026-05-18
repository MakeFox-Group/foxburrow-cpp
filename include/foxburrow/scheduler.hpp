#pragma once

// Scheduler — owns placement decisions for all async jobs.
//
// Threading model:
//   - One scheduler thread per process. Wakes on JobStore::new-job callback
//     (and on a periodic timer for housekeeping).
//   - Drains Queued jobs each wake-up. For each job, picks a worker via the
//     Router, transitions Queued → Assigned, and pushes the job id onto that
//     worker's async_queue.
//   - Workers (Dispatcher::Worker threads) consume their async_queue and run
//     the work. They write the result back to JobStore and notify
//     TrafficStats on completion.
//
// Failure modes:
//   - No eligible worker (capability missing on entire fleet): job goes
//     Failed with a clear error message.
//   - Cancelled while Queued: JobStore::cancel() flipped state before we got
//     to it; we skip the job.
//   - Worker exception during run: caught in worker_loop, JobStore::set_failed.

#include "foxburrow/dispatcher.hpp"
#include "foxburrow/job.hpp"
#include "foxburrow/job_store.hpp"
#include "foxburrow/traffic_stats.hpp"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>

namespace foxburrow {

class Scheduler {
public:
    Scheduler(JobStore& store, TrafficStats& stats, Dispatcher& dispatcher);
    ~Scheduler();

    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    void start();
    void stop();

private:
    void loop();

    // Route a Queued job to a worker. Returns worker_index ≥ 0 on success,
    // or -1 with `reason` populated if no eligible worker exists.
    int route(const Job& job, std::string& reason);

    JobStore&     store_;
    TrafficStats& stats_;
    Dispatcher&   dispatcher_;

    std::thread             thread_;
    std::atomic<bool>       stopping_{false};
    std::mutex              mu_;
    std::condition_variable cv_;
    bool                    wake_pending_ = false;
};

}  // namespace foxburrow
