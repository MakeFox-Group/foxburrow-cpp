// One execution thread and CUDA stream per configured GPU lane.
// Only claimed stages enter the inbox; claims survive until CUDA completion.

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
#include <functional>
#include <thread>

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

    using Work = std::shared_ptr<Stage>;

    // Allocate inbox storage and assign work under the same lock that makes
    // it visible to the runner. Failure leaves its state and pending count
    // unchanged; a terminal item is never admitted.
    bool try_push(Work w, std::uint64_t claim_epoch) noexcept;

    // Runs `task` on this runner's thread, between two stages and ahead of
    // any stage already in the inbox, with the lane's device current. For work
    // that belongs to the lane and is not a stage: the tagger lane loads and
    // unloads its card's tagger this way, so neither can overlap a tag job.
    // False when the runner is not running; a task still queued at shutdown
    // is dropped unrun. A task must not throw.
    bool run_task(std::function<void()> task);

    // Cooperative shutdown. Drains current work then exits.
    void shutdown();

    std::size_t inbox_depth() const;

    // Startup barrier: no scheduler work until this thread owns its library state.
    void wait_ready();

private:
    void loop();
    void startup_failed(std::exception_ptr error);
    void fail_pending(const char* reason) noexcept;

    Lane&                   lane_;
    foxburrow::StageBus&    bus_;
    mutable std::mutex      mu_;
    std::condition_variable cv_;
    std::deque<Work>        inbox_;
    std::deque<std::function<void()>> tasks_;   // guarded by mu_ (run_task)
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

// A FAILURE MADE ON PURPOSE, FOR ONE NAMED JOB (POST /admin/test_fault).
//
// To see how the bot and its users are told of a failed attempt, a job has to
// fail. It is the caller's own job, named by its id: the next stage of THAT job
// that a card runs throws, once, and no other job is touched. A stage that
// several jobs share (a batch) is left alone unless every job in it is the
// named one. An arming that is not used within ten minutes is dropped.
//
// ONE KIND, an ordinary stage failure. It is thrown as a stage starts for the
// first time and never on the runner's own second try of a stage. There is no
// out-of-memory kind: the runner answers that text by unloading every other
// job's model from the card and running the stage again, which fails nobody
// and costs the others their models (audit of bb8575c5, which offered one).
//
// This replaces the FOX_DEBUG build's [defaults] test_fault_inject, which
// failed the first stage that ran after start, whoever's it was: on 2026-11-27
// that was a production user's video, nine seconds after the daemon came up.
// There is no way left to arm a failure without naming the job.
void arm_test_fault(const std::string& job_id);
// Whether one was armed for the job; it is armed no longer.
bool disarm_test_fault(const std::string& job_id);

}  // namespace foxburrow
