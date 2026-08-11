// ring_model.hpp — the block-streaming ring's core arithmetic, host-first.
//
// P6 ring absorption's LaneHeap-shaped opening: the arithmetic that makes a
// streamed forward's ~283k alloc/free pairs zero — depth entries of fixed
// bytes, begin_block(i) activates entry i % depth and resets its cursor,
// bump() allocates inside the active entry, same index same bytes same
// offsets every cycle — extracted CUDA-free so the absorption's binding (on
// the 16 GB stream-forced class, where rings are actually live; measured
// dormant on the 32 GB boxes) starts from a churn-proven core exactly as the
// LaneHeap did. Offsets are region-relative; single-threaded by contract
// (one streamer per ring).

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

namespace foxburrow {

class RingModel {
public:
    RingModel(std::uint32_t depth, std::uint64_t entry_bytes,
              std::uint64_t align = 512)
        : depth_(depth), entry_(entry_bytes & ~(align - 1)), align_(align),
          cursor_(depth, 0) {}

    static constexpr std::uint32_t kNoEntry = ~0u;

    // Activate the entry for this block index and forget its previous
    // occupant — the FIFO reuse that IS the ring.
    void begin_block(std::uint64_t block_index) {
        if (depth_ == 0) return;
        active_ = static_cast<std::uint32_t>(block_index % depth_);
        cursor_[active_] = 0;
    }

    [[nodiscard]] bool filling() const { return active_ != kNoEntry; }

    // Region-relative offset inside the active entry; nullopt = entry full
    // (the layout grew past entry_bytes — the binding's escalation case) or
    // no active entry.
    [[nodiscard]] std::optional<std::uint64_t> bump(std::uint64_t bytes) {
        if (active_ == kNoEntry || depth_ == 0) return std::nullopt;
        bytes = (bytes + align_ - 1) & ~(align_ - 1);
        auto& cur = cursor_[active_];
        if (entry_ - cur < bytes) return std::nullopt;
        const std::uint64_t off =
            static_cast<std::uint64_t>(active_) * entry_ + cur;
        cur += bytes;
        return off;
    }

    void end_block() { active_ = kNoEntry; }

    [[nodiscard]] std::uint32_t depth()       const { return depth_; }
    [[nodiscard]] std::uint64_t entry_bytes() const { return entry_; }
    [[nodiscard]] std::uint64_t capacity()    const { return depth_ * entry_; }

private:
    std::uint32_t              depth_;
    std::uint64_t              entry_;
    std::uint64_t              align_;
    std::uint32_t              active_ = kNoEntry;
    std::vector<std::uint64_t> cursor_;
};

}  // namespace foxburrow
