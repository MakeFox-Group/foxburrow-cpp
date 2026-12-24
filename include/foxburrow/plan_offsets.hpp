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

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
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
    // (Home) instances alive to the stage's end: no free covers them (complete_rules), or only the root's
    // trailing frees do (the stage's outputs, dropped after its trace finished; 9.6's first reading); the run
    // serves these from the pool and the region holds no room for them, so it never outlives its stage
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
    // (9f (B), E34) the bytes the stage keeps to its end beside the region -- every instance of a to_end rule (a
    // trailing free's or a never-freed one's) of a site that is no stage input: each is made before the program's
    // last own op and freed after it, so all are alive at once there, and this sum is their peak. The run's kept
    // class (the arena's PoolClass::Kept, the same instances at their aligned bytes) is judged against it, and a
    // served plan is funded it beside its region. (A stage input's site's instances are its inputs, funded as
    // input_copy_bytes, filed Input at run. A CPU-prepared input's -- ProgramSite::prepared, the stage's own upload,
    // which no input_copy_bytes holds -- are the stage's own: counted here, filed Kept at run; a prepared site's
    // instance NOT kept to the end is a program instance like any other, the region's, run-only when the pool
    // serves it, E41.)
    std::size_t kept_to_end = 0;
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
    // (an instance kept to the stage's end is the pool's: allocate returns this, release ignores it)
    static constexpr std::size_t kPool = std::numeric_limits<std::size_t>::max();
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
// what the run's cursor walks with it in the variant's program -- each site's aligned bytes, each loop's count.
struct StageOffsets {
    OffsetPlan plan;
    std::vector<std::size_t> site_bytes;     // per program site (0: another simulation's)
    std::vector<std::int64_t> loop_counts;   // per loop node (-1: not reached at these bindings, or unreadable)
    // (per loop node: the simulation's own -- which the cursor's scan stops at and walk_loop enters -- unless its
    //  bodies, nested loops' included, hold another simulation's allocations and none of this one's with bytes;
    //  a loop holding no allocation at all is the simulation's)
    std::vector<char> loop_served;
    std::size_t host_bytes() const noexcept; // (its own memory: the kept set's bound)
};
// Sets `offsets.loop_served` from `program` and `offsets.site_bytes` (made once with the offsets, never per run).
// `site_bytes` must hold one entry per program site. Every StageOffsets is made by PlanVariant's evaluation, which
// calls this right after `site_bytes` (the one maker: a cursor reads loop_served unchecked).
void mark_served_loops(const Program& program, StageOffsets& offsets);

class StageCursor;

// Where a stage's offsets come from (StageResourcePlan::offsets, decision 9a): the answer's variant at its bindings
// on its card, for the simulation its plan runs (9.1); made at the stage's start, kept for the keys that run (bytes
// bounded: set_kept_offsets_bytes, the least recent forgotten first; a key that could not be made is kept as that,
// so it is not made again at every start). The variant is held weakly: an answer in the memo does not keep a
// discarded variant alive (its offsets are then not made: `refused`, said). Its op's counters (GET /plan
// offsets.run) and the workspace_reuse_bytes of the variant's own evaluation (a plan whose figure differs -- changed
// after its answer, or a trace's plans within R4's tolerance of the variant's -- takes none: 9h).
// E38: what an answer's run verifies when R3's gap -- a symbol's range, a division entry, a loop count class -- was
// left to the run instead of a full trace: the bindings and the evaluation's signature r3_pass records when the run
// matches its plan (region_verdict, settle_run_verification), exactly as a trace that agreed would.
struct RunVerification {
    std::vector<std::int64_t> bindings;
    Signature signature;
};

struct StageOffsetsSource {
    std::weak_ptr<const PlanVariant> variant;
    std::vector<std::int64_t> bindings;
    int cuda_index = -1;
    std::uint32_t sim = 0;
    std::string key;   // (the kept set's: the answer's memo key, the card, the simulation and the variant)
    std::string template_key;   // (the variant's template key's text: its serving proof's entry, 9f (B))
    std::string family, op;
    std::size_t workspace_reuse_bytes = 0;
    // 9f (B) steps (3)-(5): the answer's pool figure (the Pool atom, before any serving decision), the plan's declared
    // off-program term (transient_load_bytes; the kept term is the offsets' own, OffsetPlan::kept_to_end -- what a
    // run may allocate beside the program), and the decision (plan_cache's serve_proven): `serve` -- the region
    // SERVES the run, funded as region + the proof's residual bound (`residual`) + the offsets' kept bytes,
    // workspace_reuse_bytes then that figure;
    // otherwise the run is measured in shadow on the pool figure.
    std::size_t pool_bytes = 0;
    std::vector<std::size_t> pool_prewarm;   // (the answer's workspace_prewarm, which a served plan clears)
    std::size_t declared_off_program = 0;
    bool serve = false;
    std::size_t residual = 0;
    // (a served source holds what its stage will run on -- the offsets the decision read and their variant -- so
    //  the region its admission funded cannot vanish before the stage starts: a discard or the kept set's trim)
    std::shared_ptr<const StageOffsets> served_offsets;
    std::shared_ptr<const PlanVariant> served_variant;
    // E38: set when this answer's R3 gap is its run's to verify (plan_stage); its cursor carries it to the report.
    std::shared_ptr<const RunVerification> run_verify;
    // The offsets: kept, or (Ask::Run: a stage's own ask, on its thread before its first allocation, never under the
    // arena's lock) made now -- null when they could not be made (said at error the first time, counted `refused`
    // each time) or the simulation allocates nothing at these bindings. Ask::Kept (an answer's serving decision,
    // which may run on a placement thread): the kept offsets or null, nothing made, said or counted.
    enum class Ask { Run, Kept };
    std::shared_ptr<const StageOffsets> offsets(Ask ask) const;
    // A cursor for the stage's run, carrying the source's keys and serving terms: a served source's own offsets,
    // else offsets(Ask::Run).
    std::shared_ptr<StageCursor> cursor() const;
};

// Every plan of `plans` (one per draft of `variant`, at `bindings` on `cuda_index`) given its source where its draft
// names a capturing simulation (9.1); `evaluated` the variant's own evaluation there (the same plans where they are
// it), whose workspace_reuse_bytes the source keeps; `key` the answer's memo key.
void attach_stage_offsets(std::vector<StageResourcePlan>& plans, const std::vector<StageResourcePlan>& evaluated,
                          const std::shared_ptr<const PlanVariant>& variant, std::span<const std::int64_t> bindings,
                          int cuda_index, const std::string& key, const std::string& template_key,
                          const std::string& family, const std::string& op);

// The kept set's bound in bytes ([caches] plan_offsets_keep_mib, set at startup; 0, as it is before: none kept, every
// run makes its own -- a tool that never sets it keeps none).
void set_kept_offsets_bytes(std::size_t bytes);

// One stage run's walk of its program (9b), on the stage's thread: plan_repeat tells it each loop and pass
// (stage_cursor_*), the arena asks it for each execution-pool allocation. Allocation instance k of the run takes the
// first Alloc op of the simulation at or after the cursor, within kWindow of the simulation's own allocations in
// the current body (a program allocation passing input sites unscanned, (c5f); another simulation's ops -- a
// program of several, H3 text's load and two forwards in one root
// body -- are passed without counting, its loops among them: StageOffsets::loop_served), whose site's bytes are the
// asked ones; ops skipped are planned instances the run did not make. The scan stops at the simulation's own Loop op (a
// loop the run has not entered owns what follows). A loop whose run count is not the planned one (MOSS's plan walks
// a few representative sampler steps, its key holds the real count) is walked on planned_pass; a loop with no
// planned pass, a pass outside its run count, or an end with no loop open makes the cursor LOST: every later
// allocation is the pool's. 9h's check at the arena keeps any placement a fold gets wrong out of use.
class StageCursor {
public:
    // (the resynchronising window: the simulation's allocations scanned -- for a program allocation its program
    //  sites, the input sites passed uncounted ((c5f)) -- the 12-19 measurement's own unit,
    //  99.2-100% at 64 allocations (tools/testset/plan_paths/plan_vs_run_resync.py: allocation sizes only). The
    //  code counted 64 ops of every kind and simulation until 9.6 (c7'), which never reached a later simulation)
    static constexpr std::uint32_t kWindow = 64;
    StageCursor(std::shared_ptr<const PlanVariant> variant, std::shared_ptr<const StageOffsets> offsets);
    // The region offset of the next allocation of `aligned` bytes; none: run-only (no planned op matches, the
    // cursor is lost, or the op's instances live to the stage's end: those are the pool's, so the region never
    // outlives its stage). `input`: the allocation is a stage input arriving (StageAllocation::Input), matched to the
    // program's input sites only (fb::meta_input's, ProgramSite::input), and only past other input sites: a
    // program site before it ends the search (an input arriving never carries the cursor over the program's own
    // allocations), the input the pool's. An input site a run does not allocate (an input already on the card) is
    // passed as any other. A program allocation never takes an input site ((c5f)): it passes one, unscanned (an
    // unclaimed input site costs no window); one that passed an input site of its own size and then found no program
    // site is an upload made outside its StageInputScope (last_passed_input: the arena's unscoped_inputs alarm).
    std::optional<std::size_t> match(std::size_t aligned, bool input) noexcept;
    // The kept set's key its offsets came from (StageOffsetsSource::cursor): its run is recorded under it.
    void set_kept_key(std::string key) { kept_key_ = std::move(key); }
    const std::string& kept_key() const noexcept { return kept_key_; }
    // The template key its variant answers for (its serving proof's entry: note_variant_run), and the variant.
    void set_template_key(std::string key) { template_key_ = std::move(key); }
    const std::string& template_key() const noexcept { return template_key_; }
    const std::shared_ptr<const PlanVariant>& variant() const noexcept { return variant_; }
    // E38: the verification its run makes, when its answer left R3's gap to it (StageOffsetsSource::run_verify).
    void set_run_verify(std::shared_ptr<const RunVerification> verify) { run_verify_ = std::move(verify); }
    const std::shared_ptr<const RunVerification>& run_verify() const noexcept { return run_verify_; }
    // E38: the run's verdict, gathered over EVERY region that walks this cursor (a stage's pool may close and a
    // later pool take the cursor again: MOSS's merge, then its sampling) and read once, when the stage ends
    // (settle_run_verification). Each region, released, adds its own (region_verdict); a region open counts until
    // it is destroyed, so a stage whose region outlives it settles nothing.
    enum class RegionVerdict { silent, proves, misses, disturbed };
    void note_region_open() noexcept { regions_open_.fetch_add(1, std::memory_order_relaxed); }
    void note_region_closed() noexcept { regions_open_.fetch_sub(1, std::memory_order_relaxed); }
    void note_region_verdict(RegionVerdict verdict) noexcept;
    struct RunVerdict {
        std::int64_t open = 0;
        std::uint64_t proving = 0, missing = 0, disturbed = 0;
    };
    RunVerdict run_verdict() const noexcept;
    // 9f (B): what the run was funded with and may allocate beside its program (StageOffsetsSource's terms): a
    // served run's region retirement revokes its variant past them; every run's proof counts a run past the declared
    // terms defective.
    struct Terms {
        bool served = false;
        std::size_t residual = 0, off_program = 0, kept = 0;
    };
    void set_terms(Terms terms) noexcept { terms_ = terms; }
    const Terms& terms() const noexcept { return terms_; }
    // Whether that input site is a CPU-prepared input's (ProgramSite::prepared: kept to the end, the stage's kept
    // bytes, E41); reset with it.
    bool last_match_prepared() const noexcept { return last_match_prepared_; }
    // ((c5f) Whether the last match() -- a program allocation's -- passed an input site of its own size. With no
    // program site matched after it, that is an upload made outside its StageInputScope (the arena's unscoped_inputs
    // alarm); with one matched, an allocation the program makes beside an input site no arrival took (a stage input
    // already on the card, handed over), no alarm. Reset by every match() and unmatch().)
    bool last_passed_input() const noexcept { return last_passed_input_; }
    // Undoes the last match(), when nothing walked since: the arena found its range live, so the allocation is
    // one the program does not make (a CUDA kernel's own workspace -- a reduction's buffer and semaphores, which
    // the Meta trace never allocates -- made while the op's output lives), and the planned instance is still to
    // come. The cursor stands where it stood before it; the allocation is the pool's. False when there is no match
    // to undo (none just made, or the cursor lost since). (The arena asks it only when the range's holder is its
    // latest placement, another site's, up to StageRegion::kOpWorkspaces times a size -- 9h''': any other holder
    // is the run keeping an instance past its program, a conflict, and the cursor goes on.)
    bool unmatch() noexcept;
    // (never throw: a failure of the walk itself makes the cursor lost, never the stage's run)
    void begin_loop(const std::string& name, std::int64_t passes) noexcept;
    void begin_pass(std::int64_t pass) noexcept;
    void end_loop() noexcept;
    const StageOffsets& offsets() const noexcept { return *offsets_; }
    // The site of the last allocation match() placed, and a site said for a report (with its maker, where the
    // variant was compiled in this process).
    std::uint32_t last_site() const noexcept { return last_site_; }
    std::string site_text(std::uint32_t site) const;
    // Where the walk stands, for a report: each open loop's name and run pass (of its run count, and the planned
    // pass it is walked on), then the body and op; on the stage's thread (it reads the walk's own state).
    std::string position_text() const;
    // Where the last match stood, kept with its placement (a report names where a range that outlives its
    // program's free was placed): the innermost body, the matched op, the run pass of the innermost loop (-1: the
    // root). Asked right after match(), on the stage's thread.
    struct Where {
        std::uint32_t body = 0, op = 0;
        std::int64_t pass = -1;
    };
    Where where() const noexcept {
        const auto& f = frames_.back();
        return {f.body, f.op > 0 ? f.op - 1 : 0, f.pass};
    }
    // (the stage's thread writes these; another thread -- an arena reporting a region released by a late free --
    //  may read them: atomics, and the reason written once, before the flag is set)
    bool lost() const noexcept { return lost_.load(std::memory_order_acquire); }
    std::string lost_why() const { return lost() ? lost_why_ : std::string(); }
    std::uint64_t matched() const noexcept { return matched_.load(std::memory_order_relaxed); }
    // (planned instances the run did not make)
    std::uint64_t skipped() const noexcept { return skipped_.load(std::memory_order_relaxed); }
    // (allocations no site took because the scan met the simulation's own loop the run had not entered, while a
    //  site of their size is planned past that loop within the window: a loop the trace announces and the run
    //  does not -- plan_repeat / plan_chunks on one side only, 9.6 (c10'). A pool retry of one counts again.)
    std::uint64_t loop_stops() const noexcept { return loop_stops_.load(std::memory_order_relaxed); }
    // (matched instances kept to the stage's end)
    std::uint64_t to_end() const noexcept { return to_end_.load(std::memory_order_relaxed); }
    // (run passes walked on another planned pass: loops whose run count is not the plan's)
    std::uint64_t folded() const noexcept { return folded_.load(std::memory_order_relaxed); }
    // (the loops and passes plan_repeat told it of: a run whose hooks never reach it walks only the root)
    std::uint64_t loops_entered() const noexcept { return loops_.load(std::memory_order_relaxed); }
    std::uint64_t passes_begun() const noexcept { return passes_begun_.load(std::memory_order_relaxed); }
    // (loops of the run's own walked through, their allocations the pool's: one its planned body lacks -- MOSS's
    //  first-block cache decides per step from the data, a cache can take a loop's work elsewhere --, one its plan
    //  gives no pass, or one opened before a planned loop's first pass)
    std::uint64_t detached() const noexcept { return detached_count_.load(std::memory_order_relaxed); }

private:
    struct Frame {
        std::uint32_t body = 0;   // the body being walked
        std::uint32_t op = 0;     // the next op of it
        std::uint32_t loop = 0;   // (a pass's frame) its loop node
        std::int64_t run = 0;     // (a pass's frame) the passes the run's loop makes (its planned count may differ)
        std::int64_t pass = -1;   // (a pass's frame) the run's pass of it now
    };
    // The planned pass run pass `pass` of `run` passes follows in a loop planned for `n` (9.6 (c2)): the same pass
    // when the counts agree; else the head's passes alike, the tail's aligned from the end, a middle's folded onto
    // the planned middle (the program is periodic there); a loop of bodies each its own (no middle) by role: first
    // on first, last on last, the passes between alternating over the planned middle two (fewer than four planned:
    // what there is, its carried instances then the pool's by 9h's check).
    static std::int64_t planned_pass(const ProgramLoop& loop, std::int64_t pass, std::int64_t run, std::int64_t n);
    void lose(std::string_view why) noexcept;
    void walk_loop(const std::string& name, std::int64_t passes);
    // The planned instances of the frame's body from its next op on (to its next Loop op, or to its end): ones the
    // run skipped.
    std::uint64_t planned_from(const Frame& f, bool to_loop) const;
    void walk_pass(std::int64_t pass);
    void walk_end();
    std::shared_ptr<const PlanVariant> variant_;
    std::shared_ptr<const StageOffsets> offsets_;
    std::vector<Frame> frames_;   // root first
    std::string kept_key_;
    std::string template_key_;
    std::shared_ptr<const RunVerification> run_verify_;
    std::atomic<std::int64_t> regions_open_{0};
    std::atomic<std::uint64_t> regions_proving_{0}, regions_missing_{0}, regions_disturbed_{0};
    Terms terms_;
    std::vector<std::int64_t> passes_;
    std::atomic<bool> lost_{false};
    std::string lost_why_;   // (written once, before lost_ is set)
    std::atomic<std::uint64_t> matched_{0}, skipped_{0}, to_end_{0}, folded_{0}, loops_{0}, passes_begun_{0},
        detached_count_{0}, loop_stops_{0};
    // Inside a loop the planned body lacks (`nest_` the run's loops open since it began): its passes and ends are
    // the run's own, its allocations the pool's; when it ends the walk resumes where it was.
    std::uint32_t nest_ = 0;
    std::uint32_t last_site_ = 0;
    bool last_match_prepared_ = false, last_passed_input_ = false;
    // (the last match, for unmatch(): the frame it moved, where that frame stood, the instances it passed, the
    //  site matched before it; cleared by any walk)
    struct Undo {
        std::size_t frame = 0;
        std::uint32_t op = 0;
        std::uint64_t passed = 0;
        std::uint32_t site = 0;
        bool valid = false;
    } undo_;
};

// The stage's thread's cursor (the runner sets it before the stage's first plan_repeat and clears it at the stage's
// end; weak, so a cursor no pool holds is never walked) and plan_repeat's hooks into it (each does nothing when none
// is set).
void set_stage_cursor(std::weak_ptr<StageCursor> cursor) noexcept;
void stage_cursor_begin_loop(const std::string& name, std::int64_t passes) noexcept;
void stage_cursor_begin_pass(std::int64_t pass) noexcept;
void stage_cursor_end_loop() noexcept;
// What a stage thread's allocation is to its program, when it is not the program's own (StageAllocationScope; RAII,
// nesting, on the allocating thread: the innermost wins, except that inside OffProgram everything stays
// OffProgram -- an input copied within off-program work is that work's, never walked on the cursor):
// - Input: a stage input arriving, the run side of a plan's fb::meta_input -- copy_stage_tensor's destination (the
//   bus's take, the input cache's re-copy) and fb::prepared_input's upload. The cursor matches it to the program's
//   input sites only (StageCursor::match); with no input site in the cursor's simulation (a trace whose inputs are
//   another simulation's, the MOSS decode's) it is the pool's. Counted `inputs` (allocation calls, a retry counted
//   again) (9.6 (c5e)/(c5f): a MOSS decode whose DiT ran on the other card took the mul's planned range with its
//   latent's copy, 775-3,947 conflicts a run). An upload a trace makes itself outside meta_input (a CPU tensor's
//   traced .to) is a program allocation, never in a scope (the withdrawn global scope of da822025).
// - OffProgram: work the stage does that its plan accounts outside the traced program -- the MOSS LoRA bake's merge
//   before the first forward (the plan holds the larger of the merge's working set and the sampling's; its trace
//   replays a shape DiT), and every model load inside a stage (ModelLoader: build, pour, finish -- declared as the
//   plan's resident weights and transient load). Never matched, never run-only, the cursor's state untouched:
//   counted `off_program`
//   (9.6 (c7''): a merge's 6,300 / 8,514 allocations were run-only lines of moss_dit_sample).
enum class StageAllocation : std::uint8_t { Program, Input, OffProgram };
class StageAllocationScope {
public:
    explicit StageAllocationScope(StageAllocation kind) noexcept;
    ~StageAllocationScope();
    StageAllocationScope(const StageAllocationScope&) = delete;
    StageAllocationScope& operator=(const StageAllocationScope&) = delete;
    static StageAllocation current() noexcept;
    // E42: the off-program phase this thread is in -- a serial no other phase of the process has, taken when an
    // OffProgram scope opens outside another (one model load inside a stage, one merge) -- or 0 outside one. The
    // arena keeps each phase's pool blocks to that phase: its scratch is the pool its own load measure simulates.
    static std::uint64_t off_phase() noexcept;

private:
    StageAllocation previous_;
    std::uint64_t previous_phase_;
};

// One stage run's outcome (the arena reports it at the pool's retirement): per op, GET /plan offsets.run.
struct StageRunCounts {
    std::uint64_t stages = 0;        // runs that took offsets
    std::uint64_t unnamed = 0;       // runs whose plan names no simulation (no source)
    std::uint64_t changed = 0;       // plans changed after their answer (workspace_reuse_bytes differs: 9h)
    std::uint64_t refused = 0;       // offsets that could not be made
    std::uint64_t matched = 0;       // allocations served from the region
    std::uint64_t run_only = 0;      // allocations of a run with offsets served from the pool
    // The pool's bytes beside the region, by class, each the largest of any one run: RUN-ONLY (program
    // instances the region does not serve, other threads' blocks -- 9f (B)'s residual); KEPT (instances of sites
    // kept to the stage's end: its outputs, and any temporary the trace holds to its end -- compared against the
    // offsets' kept_to_end, the difference undeclared, E34); INPUT (arriving inputs, an input site's instance
    // allocated outside an Input scope too: input_copy_bytes); OFF-PROGRAM (work outside the traced program: a load's
    // or the merge's, against transient_load_bytes). Each the bytes of the blocks the class made the pool carve,
    // live or cached after their free -- what the claim counts until the pool's release; a cached block serves only
    // its own class beside a served region, and off-program blocks only off-program work everywhere (E42: counted
    // at the live asks, a load's freed scratch held beside the program was no term's). 9f (B)'s first reading
    // counted all four as residual (h3_vae_decode's 5.8 GiB of frames).
    std::uint64_t run_only_peak_bytes = 0;
    std::uint64_t kept_peak_bytes = 0;
    std::uint64_t input_peak_bytes = 0;
    std::uint64_t off_program_peak_bytes = 0;
    std::uint64_t lost = 0;          // runs whose cursor was lost
    // (matched ranges past the region's end, or held by an instance other than the region's latest placement, or
    //  by the placed site's own (9h'''): a defect, served from the pool)
    std::uint64_t conflicts = 0;
    // (matched ranges the region's latest placement, another site's, held (9h'''): a kernel's workspace the
    //  program does not make, unmatched, served from the pool, the cursor kept)
    std::uint64_t unplanned = 0;
    // (allocations in an Input scope: a stage input's arrivals and a CPU-prepared input's uploads, the latter's
    //  pool-served program site also counted run_only, E41; calls, retries again)
    std::uint64_t inputs = 0;
    std::uint64_t off_program = 0;   // allocations of work outside the traced program (StageAllocation::OffProgram)
    // (program allocations that passed an input site of their own size and found no program site: an upload outside
    //  its Input scope whose trace makes it with fb::meta_input -- (c5f)'s alarm; StageCursor::last_passed_input)
    std::uint64_t unscoped_inputs = 0;
    // (E36) a load phase's cached blocks released at the program's first allocation after it -- their bytes -- and
    // the load phase's blocks still LIVE there (a load temporary the program outlived: no disjoint phases, the proof
    // a variant needs before admission may take max(load, program) rather than their sum)
    std::uint64_t off_released_bytes = 0;
    std::uint64_t off_live_at_program = 0;
    std::uint64_t other_stream = 0;  // allocations on another stream than the region's (the pool's)
    std::uint64_t other_thread = 0;  // allocations by another thread than the stage's (the cursor is its thread's)
    std::uint64_t fenced = 0;        // matched ranges over one another stream used (the pool's for the stage)
    std::uint64_t held = 0;          // runs whose region outlived the pool's retirement (a sub-span kept past it)
    std::uint64_t folded = 0;        // run passes walked on another planned pass (9.6 (c2))
    // (region blocks the card refused when first matched: that allocation the pool's, a later match tries again)
    std::uint64_t region_refused = 0;
    // (E38: stage inputs that took a site kept to the stage's end -- counted in the cursor's to_end, never run-only;
    //  and allocations retried after the pool refused them, each counted again)
    std::uint64_t to_end_inputs = 0;
    std::uint64_t retries = 0;
    std::uint64_t detached = 0;      // (the run's own loops walked outside its plan in this region: StageCursor)
    std::uint64_t skipped = 0;       // planned instances the runs did not make
    std::uint64_t loop_stops = 0;    // allocations stopped at an own loop the run never announced (StageCursor)
    std::uint64_t served = 0;        // 9f (B): runs whose region SERVED (a proven variant's), not measured in shadow
    std::uint64_t overdrawn = 0;     // 9f (B): served runs whose run-only peak passed the residual they were funded
};
void record_stage_run(const std::string& family, const std::string& op, const StageRunCounts& counts);
// 9f (B)'s one defect rule (the proof's and the kept set's measurement alike): a run is defective with a conflict, a
// loss, an unplanned put-back, a held range, a failed region, or past its declared terms beside the program
// (run_undeclared: off-program work past transient_load_bytes, kept instances past the offsets' kept_to_end -- both
// at the allocations' aligned bytes); a SERVED run also when its region was refused (its run went to the pool
// unfunded).
bool run_undeclared(const StageRunCounts& c, const StageCursor& cursor) noexcept;
bool run_defective(const StageRunCounts& c, const StageCursor& cursor, bool failed) noexcept;
// E38: what one region's run says of its answer at its bindings, in this order. MISSES by what the program did,
// whatever else happened: a conflict, a lost walk, an unplanned put-back, a range held past the program, a peak past
// the declared terms, a loop the plan lacks (loop_stops, detached). DISTURBED: what can swell the pool's run-only
// count and peak without the program leaving its plan -- the region's own bookkeeping failed, allocations on
// another stream or thread, a fenced range, a refused region block, a retried allocation (counted twice), a run
// past its funding (a served run's residual, or its claim's overdraft growing while it ran: `overdraft_grew`).
// MISSES by the pool's count: an allocation no planned site took (run_only past the program's instances kept to
// the end, the inputs that took such sites apart; or any run-only peak: run_verifiable admits only variants whose
// clean runs had none).
// PROVES: it walked the program (`proves`) and every allocation it made was a planned instance at its size. A
// planned instance the run did not make (skipped) is neither: the plan over-reaches there (MOSS's first-block cache
// decides per step from the data), which never under-funds; R3 exists to catch the under-plan (a size frozen at
// its traced value, a branch the trace did not take), and that always shows as an allocation no site takes.
// SILENT: a region that walked nothing.
StageCursor::RegionVerdict region_verdict(const StageRunCounts& c, const StageCursor& cursor, bool failed,
                                          bool proves, std::uint64_t to_end, bool overdraft_grew) noexcept;
std::map<std::pair<std::string, std::string>, StageRunCounts> stage_run_counts();

// 9f (B)'s measurement: per KEPT key (the kept set's: memo key, card, simulation, variant) its runs -- the unit is
// the REGION that walked the program (a region with a match: a merge's off-program pool is not one; the sampler's
// region after it is, the one admission funds) -- how many were DEFECTIVE BY THE GATE'S DEFINITION (Q3: a conflict
// -- in shadow too: a served run would have overlapped -- a loss, an unplanned put-back, a failed region, a range
// held past the pool; not the arena's log flag, which calls a shadow conflict a measurement) and the residual
// run-only peak's range over them -- the pool's live bytes beside the region, what admission would have to fund
// beside it (a stopgap bound, each op's residual a defect to drive to zero). Recorded at a region's retirement
// (under the arena's lock: the kept set's lock is taken after it, never before), forgotten with the kept entry (an
// evicted key's measurement starts again when it is made again).
void record_kept_run(const StageCursor& cursor, const StageRunCounts& counts, bool failed) noexcept;
struct KeptRunSummary {
    std::uint64_t keys = 0;                // kept keys with at least one run
    std::uint64_t runs = 0, defective = 0;
    std::uint64_t varying = 0;             // keys whose residual peak differed between their runs
    std::size_t residual_max = 0;          // the largest residual peak of any key's run
    std::size_t spread_max = 0;            // the largest (max - min) of one key's residual peaks
};
std::map<std::pair<std::string, std::string>, KeptRunSummary> kept_run_summary();

}  // namespace foxburrow::plan
