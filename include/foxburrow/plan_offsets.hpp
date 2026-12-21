#pragma once

// E23: a stage's static offset plan (design-unified-plan-system-2026-12-16.md, E23 decisions 1-7 and ALGORITHM 8).
// Every allocation instance of one simulation (a TraceBody that captures: the stage's execution pool) gets an
// offset in one region, so that instances alive at once never overlap; the region is near the stage's live peak
// where the never-split pool is up to 2.4x over it.
//
// Computed on a variant's PROGRAM for one evaluation's numbers (the site bytes and loop counts), in time linear in
// the program times the slots of the loops above each body (a loop's slots: its head and tail passes, a peeled
// prologue and epilogue of middle passes bounded by its references' k, u window slots), never in a middle's pass
// count. The stage is laid as ONE axis (decision 10d): the root's ops in order, each loop op expanded into its
// slots, each slot its body laid the same way (decision 10c: the steady middle folded onto u window slots, Rau,
// Schlansker and Tirumalai 1992); each item gets its image on the axis (every position of every time it is alive,
// in every placement of its body), and all are packed once, greedy by size, ties by birth (decision 1). A
// middle-to-middle carried class rotates through u copies (modulo variable expansion, Lam 1988); an instance freed
// outside its own body is placed in the body of its free, times the passes it stands for.

#include "foxburrow/plan_template.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace foxburrow::plan {

// Where one class of a site's allocation instances lives (ALGORITHM 8, step 1).
struct OffsetRule {
    // The class: per enclosing loop of the site (outermost first), the passes [first, last] it covers.
    std::vector<std::pair<std::int64_t, std::int64_t>> passes;
    enum class Kind : std::uint8_t { Home, Rotating };
    Kind kind = Kind::Home;
    // Home: at `offset` of the region, alive within one pass of the loops above `depth` (0: the root); the loop
    // levels below `depth` multiply it (one `unit` each, mixed radix of the passes in their ranges).
    // Rotating: a class carried across passes of the loop at depth `depth` (1-based): copy (pass at that depth -
    // rotation_base) mod `copies` at copy_offset[copy] of the region, each copy `stride` bytes (unit x the levels
    // below); a middle-to-middle class has u copies, any other one.
    std::uint32_t depth = 0;
    std::size_t offset = 0;
    std::size_t unit = 0;
    std::size_t stride = 0;
    std::int64_t copies = 1;
    std::int64_t rotation_base = 0;
    // (Home at the root, made by complete_rules) instances no free covers: alive to the stage's end (its outputs,
    // or kept past it); the run serves these from the pool, so the region never outlives its stage (9.3)
    bool to_end = false;
    // (Rotating) each copy's offset in the region (then `offset` stays 0)
    std::vector<std::size_t> copy_offset;
    bool matches(std::span<const std::int64_t> passes_now) const;
    // The instance's index among the class's (mixed radix over the levels below `depth`).
    std::size_t index(std::span<const std::int64_t> passes_now) const;
};

struct OffsetPlan {
    std::uint32_t sim = 0;                     // the simulation (TraceBody) it plans
    std::size_t region = 0;                    // the packing's extent: the stage's region
    std::vector<std::vector<OffsetRule>> rules;   // per site of this simulation: the first match wins
    // (diagnostics, E23's measurement) the axis's positions; per laid loop its slots and its placements (one per
    // placement of the body holding it); the instances no free covers, alive to the stage's end
    struct LoopLaid {
        std::uint32_t node = 0;
        std::size_t slots = 0, placements = 0;
    };
    std::size_t axis = 0;
    std::vector<LoopLaid> loops;
    std::size_t never_freed = 0;
    // the bytes of the home classes that stand for several instances (one block alive from the first making to the
    // last free), and how many such classes
    std::size_t multiplied = 0, multiplied_classes = 0;
    // One line of the above: the never-freed bytes, the axis, then the loops with the most positions first, ties by
    // loop node (at most `limit` of them). (The region itself is the caller's to print.)
    std::string describe(std::size_t limit) const;
    // An instance of `site` at the open loops' passes (outermost first): its offset in the region. Throws when
    // no rule matches (a defect of the plan: never a silent fallback).
    std::size_t offset(std::uint32_t site, std::span<const std::int64_t> passes) const;
    // The rule placing that instance (throws as offset does), and its offset by that rule.
    const OffsetRule& rule_at(std::uint32_t site, std::span<const std::int64_t> passes) const;
    static std::size_t offset_by(const OffsetRule& rule, std::span<const std::int64_t> passes);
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

// ---- E23 step 9: the run side ----------------------------------------------------------------------------------

// One simulation's offsets for a stage's run, made at an answer's numbers (PlanVariant::offsets_for): the plan, and
// what the run's cursor walks with it -- the variant's program (held here), each site's aligned bytes, each loop's
// count.
struct StageOffsets {
    std::shared_ptr<const PlanVariant> variant;
    OffsetPlan plan;
    std::vector<std::size_t> site_bytes;     // per program site (0: another simulation's)
    std::vector<std::int64_t> loop_counts;   // per loop node (-1: not reached at these bindings, or unreadable)
    std::size_t host_bytes() const noexcept; // (its own memory: the kept set's bound)
};

// Where a stage's offsets come from (StageResourcePlan::offsets, decision 9a): the answer's variant at its bindings
// on its card, for the simulation its plan runs (9.1); made when the stage's execution pool is made, kept for the
// keys that run (bytes bounded: set_kept_offsets_bytes, the least recent forgotten first). Its op's counters
// (GET /plan offsets.run) and the answer's workspace_reuse_bytes (a plan changed since takes none: 9h).
struct StageOffsetsSource {
    std::shared_ptr<const PlanVariant> variant;
    std::vector<std::int64_t> bindings;
    int cuda_index = -1;
    std::uint32_t sim = 0;
    std::string key;   // (the kept set's: the answer's memo key, the card, the simulation and the variant)
    std::string family, op;
    std::size_t workspace_reuse_bytes = 0;
    // The offsets, kept or made now; null when they could not be made (said at error and counted `refused`) or the
    // simulation allocates nothing at these bindings.
    std::shared_ptr<const StageOffsets> take() const;
};

// Every plan of `plans` (one per draft of `variant`, an evaluation of it at `bindings` on `cuda_index`) given its
// source where its draft names a capturing simulation (9.1); `key` the answer's memo key.
void attach_stage_offsets(std::vector<StageResourcePlan>& plans, const std::shared_ptr<const PlanVariant>& variant,
                          std::span<const std::int64_t> bindings, int cuda_index, const std::string& key,
                          const std::string& family, const std::string& op);

// The kept set's bound in bytes ([caches] plan_offsets_keep_mib; 0: none kept, every run makes its own).
void set_kept_offsets_bytes(std::size_t bytes);

// One stage run's walk of its program (9b), on the stage's thread: plan_repeat tells it each loop and pass
// (stage_cursor_*), the arena asks it for each execution-pool allocation. Allocation instance k of the run takes the
// first Alloc op of the simulation at or after the cursor, within kWindow ops of the current body, whose site's
// bytes are the asked ones; ops skipped are planned instances the run did not make. The scan stops at a Loop op (a
// loop the run has not entered owns what follows). A loop entered that is not the current body's next one, a pass
// outside its count, or an end with no loop open makes the cursor LOST: every later allocation is the pool's.
class StageCursor {
public:
    static constexpr std::uint32_t kWindow = 64;   // (the resynchronising window measured at 99.2-100%, 12-19)
    explicit StageCursor(std::shared_ptr<const StageOffsets> offsets);
    // The region offset of the next allocation of `aligned` bytes; none: run-only (no planned op matches, the
    // cursor is lost, or the op's instances live to the stage's end: those are the pool's, so the region never
    // outlives its stage).
    std::optional<std::size_t> match(std::size_t aligned) noexcept;
    // (never throw: a failure of the walk itself makes the cursor lost, never the stage's run)
    void begin_loop(const std::string& name) noexcept;
    void begin_pass(std::int64_t pass) noexcept;
    void end_loop() noexcept;
    const StageOffsets& offsets() const noexcept { return *offsets_; }
    bool lost() const noexcept { return lost_; }
    const std::string& lost_why() const noexcept { return lost_why_; }
    std::uint64_t matched() const noexcept { return matched_; }
    std::uint64_t skipped() const noexcept { return skipped_; }   // (planned instances the run did not make)
    std::uint64_t to_end() const noexcept { return to_end_; }     // (matched instances kept to the stage's end)

private:
    struct Frame {
        std::uint32_t body = 0;   // the body being walked
        std::uint32_t op = 0;     // the next op of it
        std::uint32_t loop = 0;   // (a pass's frame) its loop node
        std::int64_t pass = -1;
    };
    void lose(std::string_view why) noexcept;
    void walk_loop(const std::string& name);
    void walk_pass(std::int64_t pass);
    void walk_end();
    std::shared_ptr<const StageOffsets> offsets_;
    std::vector<Frame> frames_;   // root first
    std::vector<std::int64_t> passes_;
    bool lost_ = false;
    std::string lost_why_;
    std::uint64_t matched_ = 0, skipped_ = 0, to_end_ = 0;
};

// The stage's thread's cursor (the arena sets it when the stage's execution pool takes offsets; weak, so a pool
// retired leaves no cursor behind) and plan_repeat's hooks into it (each does nothing when none is set).
void set_stage_cursor(std::weak_ptr<StageCursor> cursor) noexcept;
void stage_cursor_begin_loop(const std::string& name) noexcept;
void stage_cursor_begin_pass(std::int64_t pass) noexcept;
void stage_cursor_end_loop() noexcept;

// One stage run's outcome (the arena reports it at the pool's retirement): per op, GET /plan offsets.run.
struct StageRunCounts {
    std::uint64_t stages = 0;        // runs that took offsets
    std::uint64_t unnamed = 0;       // runs whose plan names no simulation (no source)
    std::uint64_t changed = 0;       // plans changed after their answer (workspace_reuse_bytes differs: 9h)
    std::uint64_t refused = 0;       // offsets that could not be made
    std::uint64_t matched = 0;       // allocations served from the region
    std::uint64_t run_only = 0;      // allocations of a run with offsets served from the pool
    std::uint64_t run_only_peak_bytes = 0;   // (the largest of any one run)
    std::uint64_t lost = 0;          // runs whose cursor was lost
    std::uint64_t conflicts = 0;     // matched ranges that met a live one (9h: a defect, served from the pool)
    std::uint64_t skipped = 0;       // planned instances the runs did not make
};
void record_stage_run(const std::string& family, const std::string& op, const StageRunCounts& counts);
std::map<std::pair<std::string, std::string>, StageRunCounts> stage_run_counts();

}  // namespace foxburrow::plan
