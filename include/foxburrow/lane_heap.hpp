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

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <map>
#include <sstream>
#include <string>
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
        free_by_off_.clear();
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
            // Copy off/len out BEFORE push_free_: it push_backs into blocks_
            // and can reallocate, so holding a reference across it is UB.
            const std::uint64_t off  = blocks_[static_cast<std::size_t>(best)].off;
            const std::uint64_t blen = blocks_[static_cast<std::size_t>(best)].len;
            unlink_(b, best, best_prev);
            blocks_[static_cast<std::size_t>(best)].len = 0;   // retired record
            free_by_off_.erase(off);
            if (blen > bytes) {
                // Split: the remainder goes back as its own free block.
                push_free_(off + bytes, blen - bytes);
            }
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
        std::uint64_t len = it->second;
        by_offset_.erase(it);
        live_ -= len;
        // COALESCE with free neighbours, then rejoin the bump tail when the
        // merged run touches it. Without this the heap only ever splits;
        // that was invisible for lane stages (reset() per stage) but the
        // elastic big-transient region lives across a whole sampling stage,
        // and mixed-size churn shattered a 13.5 GiB region until a 2.3 GiB
        // ask failed with gigabytes free (run274).
        for (;;) {
            auto nit = free_by_off_.find(off + len);
            if (nit == free_by_off_.end()) break;
            len += take_free_(nit);
        }
        if (!free_by_off_.empty()) {
            auto pit = free_by_off_.lower_bound(off);
            if (pit != free_by_off_.begin()) {
                --pit;
                const auto plen =
                    blocks_[static_cast<std::size_t>(pit->second)].len;
                if (pit->first + plen == off) {
                    off = pit->first;
                    len += take_free_(pit);
                }
            }
        }
        if (off + len == cur_) { cur_ = off; return true; }
        push_free_(off, len);
        return true;
    }

    [[nodiscard]] std::uint64_t capacity() const { return cap_; }
    [[nodiscard]] std::uint64_t live()     const { return live_; }
    [[nodiscard]] std::uint64_t peak()     const { return peak_; }
    // Bump-extent consumed — the region-shrink policy reads peak()+extent
    // at reset time.
    [[nodiscard]] std::uint64_t extent()   const { return cur_; }

    // THE ONE NUMBER THAT SEPARATES "FULL" FROM "SHATTERED". live/extent say
    // how much is committed; they cannot say whether the rest is one run or a
    // hundred crumbs, and those two states need opposite fixes — a bigger
    // region for the first, a different placement rule for the second.
    // Reported at the escalation site so the log answers it directly instead
    // of leaving it to be inferred from a synthetic replay.
    [[nodiscard]] std::uint64_t largest_free() const {
        std::uint64_t best = cap_ > cur_ ? cap_ - cur_ : 0;   // the bump gap
        for (const auto& kv : free_by_off_) {
            const auto len = blocks_[static_cast<std::size_t>(kv.second)].len;
            if (len > best) best = len;
        }
        return best;
    }
    [[nodiscard]] std::size_t free_blocks() const { return free_by_off_.size(); }

    // WHAT IS ACTUALLY PINNING THE REGION. largest_free says the free space is
    // shattered; it cannot say what by. The blocks still live at the moment of
    // an escalation are the pins, and their size distribution is what decides
    // whether a placement rule can separate them from the traffic they are
    // fragmenting — a rule keyed on size only works if the two populations do
    // not overlap. Live blocks are bucketed by MiB (they come in a handful of
    // shapes, so this collapses to a few entries) and the largest holes are
    // listed in order. Bounded output; called only on the escalation path.
    [[nodiscard]] std::string census(std::size_t max_holes = 8) const {
        std::map<std::uint64_t, std::size_t> by_mib;   // MiB -> count
        for (const auto& kv : by_offset_)
            ++by_mib[kv.second >> 20];
        std::ostringstream os;
        os << "live";
        for (auto it = by_mib.rbegin(); it != by_mib.rend(); ++it)
            os << ' ' << it->second << "x" << it->first << "MiB";
        std::vector<std::uint64_t> holes;
        holes.reserve(free_by_off_.size());
        for (const auto& kv : free_by_off_)
            holes.push_back(blocks_[static_cast<std::size_t>(kv.second)].len);
        std::sort(holes.begin(), holes.end(), std::greater<std::uint64_t>());
        os << " | holes";
        for (std::size_t i = 0; i < holes.size() && i < max_holes; ++i)
            os << ' ' << (holes[i] >> 20) << "MiB";
        if (holes.size() > max_holes) os << " +" << (holes.size() - max_holes) << " more";
        return os.str();
    }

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
        free_by_off_[off] = static_cast<int>(blocks_.size() - 1);
    }
    // Unlink a known-free block from its bucket list and the offset index;
    // returns its length. The caller owns the merged extent.
    std::uint64_t take_free_(std::map<std::uint64_t, int>::iterator it) {
        const int i = it->second;
        const std::uint64_t len = blocks_[static_cast<std::size_t>(i)].len;
        const int b = bucket_for_free_(len);
        int prev = -1;
        for (int j = free_heads_[static_cast<std::size_t>(b)]; j >= 0;) {
            if (j == i) break;
            prev = j;
            j = blocks_[static_cast<std::size_t>(j)].next;
        }
        unlink_(b, i, prev);
        blocks_[static_cast<std::size_t>(i)].len = 0;   // retired record
        free_by_off_.erase(it);
        return len;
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
    // Offset-ordered index of FREE blocks, for neighbour coalescing in free().
    std::map<std::uint64_t, int> free_by_off_;
};

}  // namespace foxburrow
