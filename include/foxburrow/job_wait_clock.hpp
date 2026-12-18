#pragma once
// THE JOB'S WAIT CLOCK (design 1.2, 2026-12-18). The force budget is a promise about how long a user's
// job is left WAITING, in total, never about how long it runs. A job is waiting at an instant when at
// least one of its stages is Ready (or it is submitted and not yet decomposed) and none of its stages is
// Assigned or Running. The clock is told every stage transition of its job (Stage::set_state, the one
// place a stage's state changes) and sums those instants; it never runs backward, so a job forced once
// stays forced. Its figure is the bot's "already waited before this claim" plus what was waited here.
#include "foxburrow/stage.hpp"   // StageState

#include <atomic>
#include <chrono>
#include <mutex>

namespace foxburrow {

class JobWaitClock {
public:
    using clock = std::chrono::steady_clock;
    // Starts waiting: the job is submitted and not yet decomposed (one admission token).
    explicit JobWaitClock(clock::time_point submitted) : since_(submitted) {}
    JobWaitClock(const JobWaitClock&) = delete;
    JobWaitClock& operator=(const JobWaitClock&) = delete;

    // What the job had waited before this claim (the bot's queued_ms_ago). At submit, before the job is
    // published to the scheduler. Negative is no wait; a year is the most it is taken to say.
    void set_waited_before(std::chrono::milliseconds waited) noexcept;
    // One call per successful stage transition of the job, from Stage::set_state after its state changed.
    // The calls of two threads may arrive in the other order than the changes were made: the counts are
    // sums, so the end is the same, and no call is refused.
    void on_transition(StageState from, StageState to, clock::time_point now) noexcept;
    // The job is decomposed and its root stages are Ready: the admission token is given back.
    void admitted(clock::time_point now);
    // The job is terminal: the figure stops for good. Idempotent.
    void freeze(clock::time_point now) noexcept;

    [[nodiscard]] std::chrono::milliseconds waited(clock::time_point now) const noexcept;        // before + here
    [[nodiscard]] std::chrono::milliseconds waited_here(clock::time_point now) const noexcept;   // this attempt
    [[nodiscard]] std::chrono::milliseconds served(clock::time_point now) const noexcept;        // Assigned/Running
    // True once, for the caller that first finds the job's budget spent (the one "[urgency]" line a job gets).
    [[nodiscard]] bool note_budget_spent() noexcept { return !budget_spent_.exchange(true, std::memory_order_acq_rel); }

private:
    [[nodiscard]] bool waiting_locked_() const noexcept { return !frozen_ && ready_ > 0 && serving_ <= 0; }
    [[nodiscard]] bool serving_locked_() const noexcept { return !frozen_ && serving_ > 0; }
    void settle_locked_(clock::time_point now) noexcept;   // closes the open interval at `now`
    mutable std::mutex mu_;   // a leaf: nothing is called while it is held
    int ready_ = 1;           // (the admission token counts as one ready unit)
    int serving_ = 0;
    bool admitted_ = false, frozen_ = false;
    clock::time_point since_;   // start of the open waiting or serving interval
    clock::duration waited_{}, served_{};
    std::chrono::milliseconds before_{0};
    std::atomic<bool> budget_spent_{false};
};

}  // namespace foxburrow
