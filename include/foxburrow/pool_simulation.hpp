#pragma once
// The one allocation simulation (§5.3): live bytes, peak, and the best-fit graph pool. The Meta allocator
// (MetaAllocationTraceScope, lora.cpp), ResourceLiveness and the template evaluator all count with it.

#include <cstddef>
#include <vector>

namespace foxburrow::plan {

// A freed slot is reused by the smallest free slot that holds the request; with none, the pool grows by the
// request. Without capture (no graph pool) every allocation is charged as asked and nothing is kept.
class PoolSimulation {
public:
    explicit PoolSimulation(bool capture = false) : capture_(capture) {}
    // `asked` is already aligned. Returns the bytes charged (a reused slot's size when one is taken).
    std::size_t allocate(std::size_t asked);
    // A replayed free (the evaluator): throws when it exceeds the live bytes.
    void release(std::size_t charged);
    // An allocation's own free (its destructor): never throws; the free list always has room for every slot.
    void release_owned(std::size_t charged) noexcept;
    // An allocation undone before anything held it (its recording threw): freed, and the peak it raised lowered
    // back to `peak_before` (the peak read before allocate).
    void cancel(std::size_t charged, std::size_t peak_before) noexcept;
    // A transient the peak must hold that is never allocated (an uncaptured scratch).
    void touch(std::size_t transient);
    std::size_t live() const noexcept { return live_; }
    std::size_t peak() const noexcept { return peak_; }
    std::size_t pool() const noexcept { return pool_; }
    bool capture() const noexcept { return capture_; }
    const std::vector<std::size_t>& slot_sizes() const noexcept { return slot_sizes_; }
    // The free slots, ascending.
    const std::vector<std::size_t>& free_slots() const noexcept { return free_; }
    // A pass of a growing loop body skipped: live and pool rise, slots are added, the peak rises to `peak`.
    void extrapolate(std::size_t live_rise, std::size_t pool_rise, const std::vector<std::size_t>& new_slots,
                     std::size_t peak);
private:
    void add_slots(const std::vector<std::size_t>& sizes);
    bool capture_;
    std::size_t live_ = 0, peak_ = 0, pool_ = 0;
    std::vector<std::size_t> free_;   // ascending; its capacity covers every slot, so a free never allocates
    std::vector<std::size_t> slot_sizes_;
};

}  // namespace foxburrow::plan
