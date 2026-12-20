#pragma once

// E23: a stage's static offset plan (design-unified-plan-system-2026-12-16.md, E23 decisions 1-7 and ALGORITHM 8).
// Every allocation instance of one simulation (a TraceBody that captures: the stage's execution pool) gets an
// offset in one region, so that instances alive at once never overlap; the region is near the stage's live peak
// where the never-split pool is up to 2.4x over it.
//
// Computed on a variant's PROGRAM for one evaluation's numbers (the site bytes and loop counts), in time linear in
// the program and its carry distances (an exact loop's passes are its bodies; the window and the peeled passes
// are bounded by the largest k of its references), never in a middle's pass count: a body is packed greedy by
// size, ties by birth; a loop is one block in its parent body, its passes laid on one axis (decision 10c: head and
// tail passes and a peeled prologue and epilogue of middle passes each a slot, the steady middle folded onto u
// window slots, Rau, Schlansker and Tirumalai 1992), its middle-to-middle carried state rotating through u copies
// (modulo variable expansion, Lam 1988), and an instance freed outside its own body is placed in the body of its
// free, times the passes it stands for.

#include "foxburrow/plan_template.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace foxburrow::plan {

// Where one class of a site's allocation instances lives (ALGORITHM 8, step 1).
struct OffsetRule {
    // The class: per enclosing loop of the site (outermost first), the passes [first, last] it covers.
    std::vector<std::pair<std::int64_t, std::int64_t>> passes;
    enum class Kind : std::uint8_t { Home, Rotating };
    Kind kind = Kind::Home;
    // Home: placed in the body at depth `depth` (0: the root) at `offset` of that body's packing; the loop levels
    // below `depth` multiply it (one `unit` each, mixed radix of the passes in their ranges).
    // Rotating: a carried class laid on the axis of the loop at depth `depth` (1-based): copy (pass at that depth -
    // rotation_base) mod `copies` at copy_offset[copy] of the loop's block, each copy `stride` bytes (unit x the
    // levels below); a middle-to-middle class has u copies, any other one.
    std::uint32_t depth = 0;
    std::size_t offset = 0;
    std::size_t unit = 0;
    std::size_t stride = 0;
    std::int64_t copies = 1;
    std::int64_t rotation_base = 0;
    // (Rotating) each copy's offset in its loop's block (then `offset` stays 0)
    std::vector<std::size_t> copy_offset;
    bool matches(std::span<const std::int64_t> passes_now) const;
    // The instance's index among the class's (mixed radix over the levels below `depth`).
    std::size_t index(std::span<const std::int64_t> passes_now) const;
};

struct OffsetPlan {
    std::uint32_t sim = 0;                     // the simulation (TraceBody) it plans
    std::size_t region = 0;                    // the root body's extent: the stage's region
    std::vector<std::size_t> loop_offset;      // per loop node: its block's offset in its parent body's packing
    std::vector<std::vector<std::uint32_t>> site_loops;   // per site: its enclosing loop nodes, outermost first
    std::vector<std::vector<OffsetRule>> rules;           // per site of this simulation: the first match wins
    // (diagnostics, E23's measurement: where the region goes) per packed loop: its block and the slots of its axis;
    // and the instances no free covers, placed at the root for the whole stage
    struct LoopBlock {
        std::uint32_t node = 0;
        std::size_t block = 0, slots = 0;
    };
    std::vector<LoopBlock> blocks;
    std::size_t never_freed = 0;
    // One line of the above: the never-freed bytes, then the largest blocks first, ties by loop node (at most
    // `limit` of them). (The region itself is the caller's to print.)
    std::string describe(std::size_t limit) const;
    // An instance of `site` at the open loops' passes (outermost first): its offset in the region. Throws when
    // no rule matches (a defect of the plan: never a silent fallback).
    std::size_t offset(std::uint32_t site, std::span<const std::int64_t> passes) const;
};

// The plan for `sim` from one evaluation: `bytes(site)` the site's aligned bytes, `count(loop)` the loop's
// evaluated pass count (asked only for reached code). nullopt when `sim` makes no allocation.
std::optional<OffsetPlan> plan_offsets(const PlanVariant& variant, std::uint32_t sim,
                                       const std::function<std::size_t(std::uint32_t)>& bytes,
                                       const std::function<std::int64_t(std::uint32_t)>& count);

// ALGORITHM 8 step 5: a replay's every allocation and free of the plan's simulation told to it. Never throws: the
// first defect (an overlap of two live instances, an instance past the region, one no rule places) is kept in
// error() and checking stops, so the replay's own answer is unaffected.
class OffsetChecker {
public:
    explicit OffsetChecker(const OffsetPlan& plan) : plan_(plan) {}
    // `passes`: the open loops' passes at the allocation (outermost first). Returns the instance's offset (the
    // replay keeps it for the free).
    std::size_t allocate(std::uint32_t site, std::size_t bytes, std::span<const std::int64_t> passes) noexcept;
    void release(std::size_t offset, std::size_t bytes) noexcept;
    const OffsetPlan& plan() const noexcept { return plan_; }
    std::uint64_t checked() const noexcept { return checked_; }
    const std::string& error() const noexcept { return error_; }
    // The most bytes the replay's instances held at once, as asked (aligned): the true live peak the region is
    // measured against (the simulation's own peak counts the blocks charged, a reused block's whole size).
    std::size_t live_peak() const noexcept { return live_peak_; }
private:
    const OffsetPlan& plan_;
    std::map<std::size_t, std::size_t> live_;   // offset -> bytes
    std::size_t live_bytes_ = 0, live_peak_ = 0;
    std::uint64_t checked_ = 0;
    std::string error_;
};

}  // namespace foxburrow::plan
