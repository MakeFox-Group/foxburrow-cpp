// lane_heap.hpp — the §5.5 lane transient heap, core arithmetic.
//
// One per (device, lane), operating on a Ledger-granted region. This header
// is deliberately CUDA-free and single-threaded BY CONTRACT: a lane heap is
// touched only by its lane's thread (I6 — that is the whole point), so there
// is no lock to take and none provided. Cross-stream frees do not come here;
// they park on the region tenant's events in the Ledger.
//
// Shape per the blueprint (P6_DEMOLITION_ORDER.md), each choice pinned to
// measured data:
//   - bucketed free lists FIRST: 84.7% of a stage's frees are interior and
//     reused, so reuse must not cost a bump-extent byte;
//   - bump tail as the fallback;
//   - whole-heap reset() at the stage boundary — the runner's bracket calls
//     it where today's drain runs, and O(1) forgetting is what makes
//     fragmentation a within-stage phenomenon only.
//
// The heap answers in OFFSETS relative to its region base; the binding maps
// them to device addresses. alloc() returning nullopt means "this heap is
// full for that size" — the caller escalates to the Ledger for a re-grant
// (the middle-spill replacement), never to a global lock.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

namespace foxburrow {

class LaneHeap {
public:
    static constexpr std::size_t kAlign   = 512;
    static constexpr int         kBuckets = 24;   // 512B → 4GiB, power-of-two

    explicit LaneHeap(std::uint64_t capacity = 0) { reset_region(capacity); }

    // Re-point the heap at a (new) region size — a Ledger re-grant. Forgets
    // everything, like reset(); the caller migrates nothing (transients die
    // at stage boundaries by definition, and a re-grant happens between
    // stages or at admission, never mid-forward).
    void reset_region(std::uint64_t capacity) {
        cap_ = capacity & ~(kAlign - 1);
        reset();
    }

    // Stage boundary: O(1) forget. Live bytes on this heap after a stage is
    // a bug upstream (the fb-band residual warning class), not this class's
    // concern — the region's bytes are stage-lifetime by contract.
    void reset() {
        cur_ = 0;
        live_ = 0;
        peak_ = 0;
        free_heads_.fill(-1);
        blocks_.clear();
        by_offset_ = {};
    }

    [[nodiscard]] std::optional<std::uint64_t> alloc(std::uint64_t bytes) {
        if (bytes == 0 || cap_ == 0) return std::nullopt;
        bytes = align_up(bytes);
        // Reuse first: smallest bucket that can hold it, best-fit within the
        // bucket (bounded scan — buckets are power-of-two, so at most 2x
        // slack inside one bucket keeps the scan honest and short).
        for (int b = bucket_of(bytes); b < kBuckets; ++b) {
            int prev = -1, best = -1, best_prev = -1;
            std::uint64_t best_len = ~0ull;
            for (int i = free_heads_[static_cast<std::size_t>(b)]; i >= 0;) {
                const auto& blk = blocks_[static_cast<std::size_t>(i)];
                if (blk.len >= bytes && blk.len < best_len) {
                    best = i; best_prev = prev; best_len = blk.len;
                    if (blk.len == bytes) break;
                }
                prev = i;
                i = blk.next;
            }
            if (best < 0) continue;
            auto& blk = blocks_[static_cast<std::size_t>(best)];
            unlink_(b, best, best_prev);
            const std::uint64_t off = blk.off;
            if (blk.len > bytes) {
                // Split: the remainder goes back as its own free block.
                push_free_(off + bytes, blk.len - bytes);
            }
            blk.len = 0;   // retired record; by_offset_ rewritten below
            note_live_(off, bytes);
            return off;
        }
        // Bump tail.
        if (cap_ - cur_ < bytes) return std::nullopt;
        const std::uint64_t off = cur_;
        cur_ += bytes;
        note_live_(off, bytes);
        return off;
    }

    // Free by offset. Unknown offsets are refused (false) — the binding
    // treats that as "not this heap's" and routes elsewhere, same contract
    // as Arena::deallocate.
    bool free(std::uint64_t off) {
        auto it = by_offset_.find(off);
        if (it == by_offset_.end()) return false;
        const std::uint64_t len = it->second;
        by_offset_.erase(it);
        live_ -= len;
        push_free_(off, len);
        return true;
    }

    [[nodiscard]] std::uint64_t capacity() const { return cap_; }
    [[nodiscard]] std::uint64_t live()     const { return live_; }
    [[nodiscard]] std::uint64_t peak()     const { return peak_; }
    // Bump-extent consumed — the region-shrink policy reads peak()+extent
    // at reset time.
    [[nodiscard]] std::uint64_t extent()   const { return cur_; }

private:
    struct Block {
        std::uint64_t off = 0;
        std::uint64_t len = 0;   // 0 = retired record
        int           next = -1;
    };

    static std::uint64_t align_up(std::uint64_t n) {
        return (n + kAlign - 1) & ~(kAlign - 1);
    }
    static int bucket_of(std::uint64_t n) {
        int b = 0;
        for (std::uint64_t s = kAlign; s < n && b < kBuckets - 1; s <<= 1) ++b;
        return b;
    }
    void push_free_(std::uint64_t off, std::uint64_t len) {
        const int b = bucket_for_free_(len);
        blocks_.push_back({off, len, free_heads_[static_cast<std::size_t>(b)]});
        free_heads_[static_cast<std::size_t>(b)] =
            static_cast<int>(blocks_.size() - 1);
    }
    // A free block must land in a bucket whose SEARCH will find it: bucket_of
    // rounds a request UP, so a 768B block in bucket_of(768)=bucket(1024)
    // would be missed by a 768B request probing from its own bucket. File
    // under the largest bucket whose minimum size the block satisfies.
    static int bucket_for_free_(std::uint64_t len) {
        int b = 0;
        for (std::uint64_t s = kAlign; (s << 1) <= len && b < kBuckets - 1;
             s <<= 1)
            ++b;
        return b;
    }
    void unlink_(int b, int i, int prev) {
        auto& blk = blocks_[static_cast<std::size_t>(i)];
        if (prev < 0)
            free_heads_[static_cast<std::size_t>(b)] = blk.next;
        else
            blocks_[static_cast<std::size_t>(prev)].next = blk.next;
        blk.next = -1;
    }
    void note_live_(std::uint64_t off, std::uint64_t len) {
        by_offset_[off] = len;
        live_ += len;
        if (live_ > peak_) peak_ = live_;
    }

    std::uint64_t cap_  = 0;
    std::uint64_t cur_  = 0;
    std::uint64_t live_ = 0;
    std::uint64_t peak_ = 0;
    std::array<int, kBuckets> free_heads_{};
    std::vector<Block> blocks_;
    std::unordered_map<std::uint64_t, std::uint64_t> by_offset_;
};

}  // namespace foxburrow
