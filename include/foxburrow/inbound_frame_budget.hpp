#pragma once

#include <cstddef>

namespace foxburrow {

// Accessed on the connection's I/O strand. Reserve room for a whole maximum
// frame before starting a read; completed handler work returns its capacity.
class InboundFrameBudget {
public:
    static constexpr std::size_t max_frame_bytes = 64ULL * 1024 * 1024;
    static constexpr std::size_t max_queued_bytes = 2 * max_frame_bytes;
    static constexpr std::size_t max_queued_frames = 4;

    bool can_read() const noexcept {
        return frames_ < max_queued_frames
            && bytes_ <= max_queued_bytes - max_frame_bytes;
    }
    void queued(std::size_t bytes) noexcept { ++frames_; bytes_ += bytes; }
    void finished(std::size_t bytes) noexcept { --frames_; bytes_ -= bytes; }

private:
    std::size_t frames_ = 0;
    std::size_t bytes_ = 0;
};

} // namespace foxburrow
