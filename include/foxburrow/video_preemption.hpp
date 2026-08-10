#pragma once

#include <atomic>
#include <array>
#include <chrono>
#include <cstddef>

namespace foxburrow {

// VIDEO PREEMPTION — a video stage that OOM'd takes the card.
//
// WHY THIS EXISTS, and why it is not the "sit on work" behaviour we deleted.
//
// Video work is not fungible across the fleet. Exactly ONE card can run H3 at
// all, and exactly two can run LTX, so an H3 job that fails here does not get
// picked up elsewhere -- it is simply lost, and the user is told their image was
// too large when nothing was too large. SDXL/Anima work, by contrast, runs
// anywhere: destroying one costs a re-queue that some other burrow satisfies in
// seconds. When those two collide on one card the correct trade is obvious and
// it is not the one the scheduler makes by default.
//
// THE SEQUENCE, on a video stage OOM:
//   1. Stop advertising every other lane on this burrow, immediately, so the
//      bot sends no new work into the card we are trying to clear. This is the
//      opposite of holding a job: we are refusing to ACCEPT more, not sitting
//      on something already accepted.
//   2. Give the peers already running a bounded grace period to finish on their
//      own -- most stages are seconds, and a peer that lands normally frees its
//      VRAM without anyone losing work.
//   3. Destroy whatever is still holding memory when that expires. Those jobs
//      re-queue and run elsewhere.
//   4. Retry the video stage on the cleared card.
//
// The grace period is the whole design. Zero would make this a thrash machine
// that kills a peer 50 ms from completion; unbounded would make it the wedge
// this system already paid for once. It is a deadline, checked, never a sleep
// that ignores what happened during it.
//
// Armed per DEVICE (a two-card burrow clearing cuda:1 must not stop cuda:0 from
// working), but the ADVERTISEMENT it suppresses is burrow-wide, because that is
// the only number the bot dispatches against.
class VideoPreemption {
public:
    static constexpr std::size_t kMaxDevices = 16;
    static constexpr int         kDefaultGraceMs = 2000;

    static VideoPreemption& instance() noexcept {
        static VideoPreemption v;
        return v;
    }

    // Arm for `dev`. Idempotent: re-arming an already-armed device does NOT
    // extend its deadline, so a card taking repeated OOMs cannot hold the
    // burrow's advertisement down indefinitely by re-triggering.
    void arm(int dev, int grace_ms = kDefaultGraceMs) noexcept {
        if (dev < 0 || dev >= static_cast<int>(kMaxDevices)) return;
        bool expected = false;
        if (!armed_[static_cast<std::size_t>(dev)].compare_exchange_strong(
                expected, true, std::memory_order_acq_rel))
            return;                       // already armed — keep the first deadline
        deadline_ms_[static_cast<std::size_t>(dev)].store(
            now_ms() + grace_ms, std::memory_order_release);
        active_.fetch_add(1, std::memory_order_acq_rel);
    }

    void disarm(int dev) noexcept {
        if (dev < 0 || dev >= static_cast<int>(kMaxDevices)) return;
        bool expected = true;
        if (armed_[static_cast<std::size_t>(dev)].compare_exchange_strong(
                expected, false, std::memory_order_acq_rel))
            active_.fetch_sub(1, std::memory_order_acq_rel);
    }

    [[nodiscard]] bool armed(int dev) const noexcept {
        if (dev < 0 || dev >= static_cast<int>(kMaxDevices)) return false;
        return armed_[static_cast<std::size_t>(dev)].load(std::memory_order_acquire);
    }

    // Any device clearing => the burrow advertises no free lanes. Cheap enough
    // to call on every capacity poll: one relaxed load.
    [[nodiscard]] bool any_armed() const noexcept {
        return active_.load(std::memory_order_acquire) > 0;
    }

    // Milliseconds left in the grace period, 0 once it has expired.
    [[nodiscard]] long grace_remaining_ms(int dev) const noexcept {
        if (!armed(dev)) return 0;
        const long left = deadline_ms_[static_cast<std::size_t>(dev)].load(
                              std::memory_order_acquire) - now_ms();
        return left > 0 ? left : 0;
    }

    // Diagnostics only — how many times we have taken a card this way. An
    // operator seeing this climb steadily is looking at a card that is
    // chronically oversubscribed, not at a transient.
    void note_preemption(std::size_t victims) noexcept {
        ++preemptions_;
        victims_ += victims;
    }
    [[nodiscard]] std::size_t preemptions() const noexcept { return preemptions_; }
    [[nodiscard]] std::size_t victims() const noexcept { return victims_; }

private:
    VideoPreemption() = default;

    static long now_ms() noexcept {
        return static_cast<long>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count());
    }

    std::array<std::atomic<bool>, kMaxDevices> armed_{};
    std::array<std::atomic<long>, kMaxDevices> deadline_ms_{};
    std::atomic<int>         active_{0};
    std::atomic<std::size_t> preemptions_{0};
    std::atomic<std::size_t> victims_{0};
};

}  // namespace foxburrow
