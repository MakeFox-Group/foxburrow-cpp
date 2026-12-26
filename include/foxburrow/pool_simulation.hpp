#pragma once
// The one allocation simulation (§5.3): live bytes, peak, and the best-fit graph pool. The Meta allocator
// (MetaAllocationTraceScope, lora.cpp), ResourceLiveness and the template evaluator all count with it.

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace foxburrow::plan {

// How many times its request a reused block may be (pool_block_serves).
inline constexpr std::size_t kPoolReuseRatio = 4;

// THE ONE REUSE RULE of a pool that never splits a block (the arena's private and stage pools, cuda_arena.cpp,
// and this simulation, which must choose as they do): a freed block serves a request only when it is at most
// four times the request. Unbounded, a 360 KiB tensor took a freed 48 MiB block and the next 48 MiB request grew
// the pool, so one allocation more on one side moved a large block and the plan came up a block short (E21).
// PyTorch bounds the same case (an unsplit oversize block serves only requests within a margin of it,
// get_free_block); a ratio here, as size classes do, because our sizes scale with the job. Four, measured (design
// E21, 195 real plan traces of five families replayed): the pools total 4% over unbounded (2x: 13%), and every
// theft read (21x to 136x) is refused.
constexpr bool pool_block_serves(std::size_t block, std::size_t asked) noexcept {
    return block >= asked && (asked > SIZE_MAX / kPoolReuseRatio || block <= asked * kPoolReuseRatio);
}

// A pool's growths in order (E45), the run's (the arena's census, PrivatePool) and the plan's (replay_pool_growths)
// alike: each growth's ordinal among the pool's allocations, its bytes asked and its HOLDER -- the live block the
// reuse rule would have taken had it been freed (the smallest live block pool_block_serves allows, the earliest of
// equal ones), by the ordinal of the allocation that took it; 0: none. A holder's free is recorded once: its
// ordinal, the pool's allocations at the free, and the run's mark ('x': freed by another thread than its taker;
// 'c': gone at the growth's commit; the plan marks none).
struct PoolGrowth {
    std::size_t ordinal = 0, asked = 0, holder = 0;
};
struct HolderFree {
    std::size_t holder = 0, at = 0;
    char mark = 0;
};
// The growths' words, one rule for the run's [pool-growths] and the plan's [plan-growths], so the two lines set
// side by side read alike: ` ordinal:asked<holder` a growth, then `; holders freed: holder>at` and the count of
// holders still unfreed at the end.
std::string pool_growths_text(const std::vector<PoolGrowth>& growths, const std::vector<HolderFree>& freed);

// A freed slot is reused by the smallest free slot that holds the request and that pool_block_serves allows; with
// none, the pool grows by the request. Without capture (no graph pool) every allocation is charged as asked and
// nothing is kept.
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
    // The free slots, ascending (built from the runs: for a state's readers, not a per-allocation path).
    std::vector<std::size_t> free_slots() const;
    // The free slots as runs (size, how many), ascending by size: equal runs, equal free lists.
    using FreeRuns = std::vector<std::pair<std::size_t, std::uint32_t>>;
    const FreeRuns& free_runs() const noexcept { return free_; }
    // A pass of a growing loop body skipped: live and pool rise, slots are added, the peak rises to `peak`.
    void extrapolate(std::size_t live_rise, std::size_t pool_rise, const std::vector<std::size_t>& new_slots,
                     std::size_t peak);
    // A recorded pass's outcome applied (the template replay's pass transition reuse): live changes by
    // `live_change`, `new_slots` join the pool, the free list becomes `exit`, the peak rises to `peak`.
    void apply_transition(std::int64_t live_change, const std::vector<std::size_t>& new_slots, const FreeRuns& exit,
                          std::size_t peak);
private:
    void add_slots(const std::vector<std::size_t>& sizes);
    bool capture_;
    std::size_t live_ = 0, peak_ = 0, pool_ = 0;
    // (runs of equal sizes, not one entry a slot: a model's allocations repeat a few dozen sizes, so a best fit
    //  and a free search and shift a short array, where one entry a slot made every free and reuse move the
    //  whole list -- 12% of a template replay's time, glucose 12-17; its capacity covers every slot, so a free
    //  never allocates)
    FreeRuns free_;
    std::size_t free_count_ = 0;
    std::vector<std::size_t> slot_sizes_;
};

}  // namespace foxburrow::plan
