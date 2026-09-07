#pragma once

#include <cstddef>

namespace foxburrow {

// The session mutex protects this budget. Active writes remain charged until
// their completion handler releases the buffer, including after socket close.
class OutboundFrameBudget {
public:
    static constexpr std::size_t max_bytes = 512ULL * 1024 * 1024;
    static constexpr std::size_t max_frames = 1024;

    bool acquire(std::size_t frames, std::size_t bytes) noexcept {
        if (frames > max_frames - frames_ || bytes > max_bytes - bytes_) return false;
        frames_ += frames;
        bytes_ += bytes;
        return true;
    }
    void release(std::size_t frames, std::size_t bytes) noexcept {
        frames_ -= frames;
        bytes_ -= bytes;
    }

private:
    std::size_t frames_ = 0;
    std::size_t bytes_ = 0;
};

} // namespace foxburrow
