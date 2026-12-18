#include "foxburrow/job_wait_clock.hpp"

#include <algorithm>

namespace foxburrow {
namespace {
constexpr bool is_serving(StageState state) noexcept {
    return state == StageState::Assigned || state == StageState::Running;
}
std::chrono::milliseconds to_ms(JobWaitClock::clock::duration value) noexcept {
    return std::chrono::duration_cast<std::chrono::milliseconds>(value);
}
}  // namespace

void JobWaitClock::settle_locked_(clock::time_point now) noexcept {
    // (a caller's `now` read before another thread's later one: time never goes back on this clock)
    if (now <= since_) return;
    if (waiting_locked_()) waited_ += now - since_;
    else if (serving_locked_()) served_ += now - since_;
    since_ = now;
}

void JobWaitClock::set_waited_before(std::chrono::milliseconds waited) noexcept {
    // (a figure from the wire: kept inside what the sums below can hold, whatever it says)
    constexpr std::chrono::milliseconds limit = std::chrono::hours(24 * 365);
    std::lock_guard lock(mu_);
    before_ = std::clamp(waited, std::chrono::milliseconds{0}, limit);
}

void JobWaitClock::on_transition(StageState from, StageState to, clock::time_point now) noexcept {
    std::lock_guard lock(mu_);
    if (frozen_) return;
    settle_locked_(now);
    // Sums of deltas, in whatever order they arrive: two threads that change one stage's state one after
    // the other (a claim and its rollback, a start and a cancel) may tell the clock in the other order, and
    // a count is then one below its true value until the second arrives. Nothing is refused and nothing
    // is lost; the readers take a count at or below zero as zero.
    ready_ += (to == StageState::Ready) - (from == StageState::Ready);
    serving_ += is_serving(to) - is_serving(from);
}

void JobWaitClock::admitted(clock::time_point now) {
    std::lock_guard lock(mu_);
    if (frozen_ || admitted_) return;
    settle_locked_(now);
    admitted_ = true;
    --ready_;
}

void JobWaitClock::freeze(clock::time_point now) noexcept {
    std::lock_guard lock(mu_);
    if (frozen_) return;
    settle_locked_(now);
    frozen_ = true;
}

std::chrono::milliseconds JobWaitClock::waited_here(clock::time_point now) const noexcept {
    std::lock_guard lock(mu_);
    auto total = waited_;
    if (waiting_locked_() && now > since_) total += now - since_;
    return to_ms(total);
}

std::chrono::milliseconds JobWaitClock::waited(clock::time_point now) const noexcept {
    const auto here = waited_here(now);
    std::lock_guard lock(mu_);
    return before_ + here;
}

std::chrono::milliseconds JobWaitClock::served(clock::time_point now) const noexcept {
    std::lock_guard lock(mu_);
    auto total = served_;
    if (serving_locked_() && now > since_) total += now - since_;
    return to_ms(total);
}

}  // namespace foxburrow
