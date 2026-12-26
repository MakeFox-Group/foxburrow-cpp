#pragma once

// PlanDraft, PlanTemplate and their evaluation (design-unified-plan-system-2026-12-16.md §5.2a, §5.4).
//
// A finished PlanTrace is compiled into a PROGRAM: its allocations and frees in order, with every loop the
// model marked (fb::plan_repeat) stored once. A loop's passes are split into a head (the first passes that
// differ), one repeated middle body, and a tail (the last passes that differ); the middle is checked
// identical pass for pass, frees across passes included. Evaluation binds the symbols, checks the guards,
// prepares the library operators for the evaluated geometries (the operator cache, plan_operator.hpp),
// replays the one simulation (PoolSimulation) over the program, skipping the middle passes exactly once the
// allocator's state repeats (or rises by the same amount each pass), and fills each alternative's plan from
// its draft's expressions.

#include "foxburrow/plan_trace.hpp"
#include "foxburrow/pool_simulation.hpp"
#include "foxburrow/stage_resource_plan.hpp"

#include <mutex>
#include <atomic>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <limits>
#include <vector>

namespace foxburrow::plan {

// ---- drafts (§5.4) ---------------------------------------------------------------------------------------
// Every integer field of StageResourcePlan a trace can make shape-dependent.
#define FB_PLAN_FIELDS(X)                                                                                  \
    X(resident_weights_bytes, true) X(streaming_ring_bytes, true) X(graph_storage_bytes, true)             \
    X(workspace_reuse_bytes, true) X(retained_input_bytes, true) X(input_copy_bytes, true)                \
    X(output_bytes, true) X(activation_bytes, true) X(library_workspace_bytes, true)                      \
    X(transient_load_bytes, true) X(external_bytes, true) X(first_run_code_bytes, true)                   \
    X(initial_h2d_bytes, true) X(h2d_bytes_per_forward, true)                                             \
    X(tile_width, false) X(tile_height, false) X(tile_frames, false) X(tile_batch, false)                 \
    X(attention_query_tile, false) X(prefetch_depth, false) X(linear_output_tile, false)                  \
    X(text_embed_batch_tokens, false) X(forward_count, false)

enum class PlanField : std::uint8_t {
#define FB_PLAN_FIELD_ENUM(name, bytes) name,
    FB_PLAN_FIELDS(FB_PLAN_FIELD_ENUM)
#undef FB_PLAN_FIELD_ENUM
    count_
};
const char* plan_field_name(PlanField field) noexcept;
bool plan_field_is_bytes(PlanField field) noexcept;
std::int64_t get_plan_field(const StageResourcePlan& plan, PlanField field);
void set_plan_field(StageResourcePlan& plan, PlanField field, std::int64_t value);

// One alternative as a family's trace fills it: the concrete plan the trace produced (exactly what a full
// trace returns), and, for every field that depends on the shape, its expression. A field with no
// expression is the same for every job of the key (R4 checks that on every verification).
// The formulas of one PlannedOutput (plan.outputs, the same index, holds the traced numbers): kNoExpr where
// the number is a constant of the trace.
struct DraftOutput {
    std::vector<ExprId> sizes{}, strides{};
    ExprId storage_offset = kNoExpr, storage_bytes = kNoExpr;
};

struct PlanDraft {
    StageResourcePlan plan;
    const void* traced_plan = nullptr;   // the plan object MetaOperatorPlanningScope filled (OperatorUse::plan)
    std::vector<std::pair<PlanField, ExprId>> fields{};
    // Its library operators come from the uses made while this plan was MetaOperatorPlanningScope's
    // (OperatorUse::plan) and are prepared again for the evaluated geometry.
    void set(PlanField field, const Dim& value);   // also writes the traced value into `plan`
    // The field as set (its expression when it has one), else the plan's plain value. Throws when the
    // plan's number was changed behind the expression (a direct write to `plan` after set: lost on evaluation).
    Dim get(PlanField field) const;
    // The traced number each `fields` entry was set with (traces only); kNotSet for an entry this draft did not
    // set itself (a stored draft's), which get() never compares.
    static constexpr std::int64_t kNotSet = std::numeric_limits<std::int64_t>::min();
    std::vector<std::int64_t> set_values{};
    // The part of the plan's invocations and compute its uses added at the trace (filled by compile).
    std::uint64_t traced_use_invocations = 0;
    double traced_use_compute = 0.0;
    std::uint64_t traced_once_use_invocations = 0;   // (their part made in a plan::OnceWorkScope)
    double traced_once_use_compute = 0.0;
    // plan.outputs' formulas (fb::finish_trace): one per planned output, or none in an exact trace.
    std::vector<DraftOutput> outputs{};
    // Every expression of `outputs`.
    template <typename F>
    void each_output_expr(F&& f) const {
        for (const auto& o : outputs) {
            for (const auto e : o.sizes) f(e);
            for (const auto e : o.strides) f(e);
            f(o.storage_offset);
            f(o.storage_bytes);
        }
    }
};

// ---- the program -----------------------------------------------------------------------------------------
inline constexpr std::uint32_t kNoIndex = 0xffffffffu;

struct ProgramOp {
    enum class Kind : std::uint8_t { Alloc, Free, FreeRange, Loop, Use };
    Kind kind;
    std::uint32_t a;   // Alloc: site; Free, FreeRange: ref; Loop: loop node; Use: use site
};

struct ProgramSite {               // one allocation of a body
    ExprId bytes = kNoExpr;        // its aligned bytes (unused for a workspace)
    std::uint32_t sim = 0;         // which TraceBody's simulation counts it
    std::uint32_t use = kNoIndex;  // a workspace: the use site, and which of its workspaces
    std::uint32_t workspace = 0;
    // The operator that made it in the trace compiled ("aten::conv2d", a use's kind): for diagnostics only,
    // never stored (a variant read from the store has none).
    std::string maker{};
    // A stage input's own storage (fb::meta_input): read_symbols does not count its size as a read. Stored
    // with the variant (it was not: a variant read from the store then counted such a symbol as read, wrote
    // its value into the memo key where a fresh one writes `*`, and so missed the memo after every restart).
    bool input = false;
    // (E41) that input CPU-prepared -- no stage input (Stage::input_device), uploaded by the stage itself
    // (fb::prepared_input, fb::arriving_input) -- so input_copy_bytes does not hold it: kept to the stage's end it
    // is the stage's own kept bytes (OffsetPlan::kept_to_end), a stage input's are its input copies'.
    bool prepared = false;
    // Whether its instances kept to the stage's end are the stage's own (OffsetPlan::kept_to_end): every site
    // but a stage input's.
    bool kept_own() const noexcept { return !input || prepared; }
};

// Where an allocation freed by a Free is, relative to the free (§5.2a's "lined up" rule, generalised):
// the levels of loops the free and the allocation share are `Same` pass or `Rel` k passes back; below
// them, each loop the allocation was in and the free is not is entered at loop ordinal `loop` of the
// resolved body, at pass `FromStart` k or `FromEnd` k. `ordinal` is the allocation's index among its body's
// allocations.
struct LevelRef {
    enum class Kind : std::uint8_t { Same, Rel, FromStart, FromEnd, RangeAsc, RangeDesc };
    Kind kind;
    std::int64_t k = 0;            // Rel: passes back; FromStart/FromEnd: the pass; Range: first from start
    std::int64_t k2 = 0;           // Range: last from end
    std::uint32_t loop = 0;        // below the shared levels: the loop's ordinal in the resolved body
};
struct ProgramRef {
    std::uint32_t shared = 0;      // levels shared with the free (the first `shared` entries of `levels`)
    std::vector<LevelRef> levels;
    std::uint32_t ordinal = 0;
};

// When a part of the program runs on a job (E20): every listed loop node's count is at least the number
// beside it (a pass of a loop's middle exists only on a job whose count reaches it). Empty: always.
using RunWhen = std::vector<std::pair<std::uint32_t, std::int64_t>>;

struct ProgramLoop {
    ExprId count = kNoExpr;
    std::int64_t traced_count = 0;
    std::uint32_t head = 0, tail = 0;   // passes in the head and the tail
    std::vector<std::uint32_t> bodies;  // head bodies, then the middle body (if any), then the tail bodies
    bool has_middle = false;
    std::int64_t count_lo = 0, count_hi = 0;   // the counts this loop's bodies are valid for
    std::vector<bool> kept;             // per allocation ordinal of the middle body: never freed in the loop
    std::string name;
    // The loop is inside middle bodies of the loops listed: it runs, and its count is asked, only on a job
    // on which each of those middles has a pass.
    RunWhen runs_when;
};

struct ProgramUse {
    std::string kind;
    std::vector<ExprId> geometry;
    std::vector<std::int64_t> flags;
    // The alternatives it belongs to: every draft traced into the plan it was made for (a family that offers
    // one replay as several alternatives, the streamed depths, copies the draft: each copy holds the use).
    std::vector<std::uint32_t> drafts;
    bool serves(std::size_t k) const {
        return std::find(drafts.begin(), drafts.end(), static_cast<std::uint32_t>(k)) != drafts.end();
    }
    // The workspaces the operator made at the trace. A geometry whose prepared operator makes another
    // number (a kernel choice: split-KV buffers, a cuBLASLt algorithm) is not served by this variant.
    std::uint32_t workspace_count = 0;
    // The prepared operator's kernel choice at the trace (backend, input copies, ...): a geometry whose
    // operator chooses otherwise allocates otherwise, and is not served by this variant.
    std::int64_t choice = 0;
    bool once = false;   // made in a plan::OnceWorkScope: its work evaluates into the plan's once_ fields
};

// The body pass `pass` of a loop of `n` passes runs: a head body, the middle body, or a tail body.
std::uint32_t loop_body_for(const ProgramLoop& loop, std::int64_t pass, std::int64_t n);

struct Program {
    std::vector<std::vector<ProgramOp>> bodies;   // body 0 is the root
    std::vector<ProgramSite> sites;
    std::vector<ProgramRef> refs;
    std::vector<ProgramLoop> loops;
    std::vector<ProgramUse> uses;
    std::vector<std::uint32_t> trace_use_site;    // trace operator use -> use site
    std::vector<TraceBody> sims;
};

// ---- a variant: one compiled trace with the conditions it is valid under ------------------------------------
struct EvaluationResult;
class PlanVariant;
struct StageOffsets;   // (plan_offsets.hpp)
// One allocation an evaluation's replay made, in order (PlanVariant::evaluate's `record`): its site, its
// aligned bytes, its simulation's pool after it, and that simulation (a variant simulates each TraceBody apart:
// a growth is an allocation after which ITS simulation's pool rose -- say_plan_growths, E45).
struct ReplayAllocation {
    static constexpr std::size_t kNotFreed = std::numeric_limits<std::size_t>::max();
    std::uint32_t site = 0;
    std::size_t bytes = 0;
    std::size_t pool_after = 0;
    std::uint32_t sim = 0;
    // (where it was freed: the record's length at its free, so the free fell before that record's allocation;
    //  kNotFreed: alive at the replay's end -- and `free_order`, its place among the replay's frees, which orders
    //  the frees that fall between the same two allocations as the program made them)
    std::size_t freed = kNotFreed, free_order = 0;
};
// A record's pool `sim` replayed block by block (E45): the reuse rule PoolSimulation charges by, with each block's
// taker kept, so each growth names its holder as the run's census does ([pool-growths]) -- the plan's growths set
// beside the run's name the allocation whose free the two sides placed differently. `pool` is the bytes grown,
// `simulated` the record's own pool (PoolSimulation's, the largest pool_after): a capturing simulation's replay
// grows exactly what PoolSimulation grew -- one that does not names holders that are not the plan's.
struct PoolGrowthReplay {
    std::size_t allocations = 0, pool = 0, simulated = 0;
    std::vector<PoolGrowth> growths;
    std::vector<HolderFree> holder_freed;
};
PoolGrowthReplay replay_pool_growths(const std::vector<ReplayAllocation>& record, std::uint32_t sim);
// Where two replays of one key part (diagnose_replays): the first allocation whose bytes differ and the first
// after which their pools differ, said with each side's maker. Empty when they agree.
std::string diagnose_replays(const PlanVariant& a, const std::vector<ReplayAllocation>& a_record,
                             const PlanVariant& b, const std::vector<ReplayAllocation>& b_record);
// R4's tolerance for work (compute operations, a double sum): equal within 1e-9 of the larger. One rule for
// compare_plans and the diagnoses that explain its mismatches. A value that is not finite equals only the same
// value (a NaN equals nothing: a NaN on either side differs).
inline bool work_differs(double a, double b) {
    if (!std::isfinite(a) || !std::isfinite(b)) return !(a == b);
    const auto scale = std::max({1.0, std::abs(a), std::abs(b)});
    return std::abs(a - b) > 1e-9 * scale;
}
// One library-operator use's work in an evaluation (PlanVariant::evaluate's `uses`): its kind and evaluated
// geometry, how many times the loop structure runs it, and the work that adds (executions x the prepared use's).
struct UseWork {
    std::string kind;
    std::vector<std::int64_t> geometry;
    std::uint64_t executions = 0;
    double compute = 0.0;
};
// Where two evaluations' operator work differs (an R4 compute or invocation mismatch whose bytes agree): the
// uses, by kind and geometry, whose executions or work one side has and the other lacks, the first few of each
// with the totals by kind. Empty when they agree.
std::string diagnose_use_work(std::vector<UseWork> a, std::vector<UseWork> b);

class PlanVariant {
public:
    // Compiles a finished trace. Throws TemplateUnsupported naming what could not be compiled.
    static std::shared_ptr<PlanVariant> compile(const PlanTrace& trace, std::vector<PlanDraft> drafts);

    // Evaluates for `bindings` (one value per symbol, in declaration order). `cuda_index` prepares the
    // operators. An evaluation that finds this variant does not apply (a guard, a loop count outside its
    // bodies) returns a result with `applies` false and the reason.
    // `record`, when given, receives every allocation the replay makes (ReplayAllocation), each with its free: only
    // on the every-pass replay (settle false) into an empty record -- its frees name allocations by their place --
    // else std::logic_error.
    // `settle` false: every loop pass is replayed, none skipped by the settle extrapolation (Replay::skip): the
    // answer the skipping one must equal (the settle check, E19: PlanCache asks it of a fresh answer that skipped).
    // `coverage_only`: stops before any operator is prepared: `applies` (its guards and loop counts hold) and
    // the signature (R3's entries) only, no plans; `cuda_index` is not read. What PlanCache asks to learn
    // whether a job of these bindings would be traced (plan::would_trace).
    // `check_offsets` (with `settle` false): also plans each capturing simulation's static offsets (E23,
    // plan_offsets.hpp) and checks them against this every-pass replay (EvaluationResult::offsets); a defect of the
    // offsets is reported there (offset_error), never thrown: the plan's answer stands on its own.
    EvaluationResult evaluate(std::span<const std::int64_t> bindings, int cuda_index,
                              std::vector<ReplayAllocation>* record = nullptr,
                              std::vector<UseWork>* uses = nullptr, bool settle = true,
                              bool coverage_only = false, bool check_offsets = false) const;

    // E23 step 9: the static offsets of capturing simulation `sim` at these bindings, for a stage's run: this
    // evaluation's own values, guards and operators, then plan_offsets with each site's aligned bytes and each
    // loop's count (StageOffsets, `variant` left for its maker to set), and no replay. `applies` false with the
    // reason as evaluate gives it; `stage_offsets` null when the simulation allocates nothing here.
    EvaluationResult offsets_for(std::span<const std::int64_t> bindings, int cuda_index, std::uint32_t sim) const;
    // E23 step 9.1: the capturing simulation draft `draft`'s plan runs: the one whose Pool atom its
    // workspace_reuse_bytes is (finish_body sets it so; a copy from another draft, as H3's streamed alternative
    // takes the streamed forward's, names that one's); none when the field is anything else.
    std::optional<std::uint32_t> draft_sim(std::size_t draft) const;

    const ExprPool& pool() const noexcept { return pool_; }
    const Program& program() const noexcept { return program_; }
    const std::vector<Guard>& guards() const noexcept { return guards_; }
    const std::vector<PlanDraft>& drafts() const noexcept { return drafts_; }
    // The trace's own counts, to check the template's replay against (R4).
    std::size_t traced_nonzero_allocations() const noexcept { return traced_nonzero_; }

    // Per symbol: whether anything the template consumes reads it (an allocation's size, a repeat count, an
    // operator's geometry, a plan field, a guard kept), a stage input's own storage aside (made at the
    // input's sizes, it does not read them). A symbol it never reads is one its plans do not depend on.
    // `evaluated`: also what an evaluation reads without consuming it (the division nodes, whose facts are R3's
    // entries and whose domain can refuse the variant): the set R3 and the memo key treat as read. C2 asks
    // without it, so an input's size reached only by such a node is still refused.
    std::vector<bool> read_symbols(bool evaluated = false) const;

    // R3's entries (§4): the division nodes and loops whose facts a job's signature records.
    const std::vector<ExprId>& division_nodes() const noexcept { return divisions_; }

    // E23's measurement: true for the first caller only, so a variant's static offsets are checked by one
    // every-pass replay (its first fresh answer), besides the settle checks that replay every pass anyway.
    bool claim_offset_check() const noexcept { return !offsets_claimed_.exchange(true, std::memory_order_relaxed); }
    // A claimed check that checked nothing (its replay threw or did not apply): given back once, so the next fresh
    // answer checks; a second such failure keeps the claim (a failure that repeats is counted, never paid for on
    // every answer).
    void release_offset_check() const noexcept {
        if (!offsets_released_.exchange(true, std::memory_order_relaxed))
            offsets_claimed_.store(false, std::memory_order_relaxed);
    }
    mutable std::atomic<bool> offsets_claimed_{false}, offsets_released_{false};

private:
    // (evaluate's and offsets_for's one body: `offsets_sim` set, it stops after the operators and plans that
    //  simulation's offsets)
    EvaluationResult evaluate_core(std::span<const std::int64_t> bindings, int cuda_index,
                                   std::vector<ReplayAllocation>* record, std::vector<UseWork>* uses, bool settle,
                                   bool coverage_only, bool check_offsets,
                                   std::optional<std::uint32_t> offsets_sim) const;

public:

    // Serialisation support (plan_store.hpp).
    PlanVariant() = default;
    // The store's name for this variant's body, the SHA-256 of its encoding: set once, by the reader that
    // decoded it or by the writer that first encoded it (a variant never changes once compiled, so its
    // body is written once and its key's later saves name it). Null until then.
    const std::string* stored_digest() const noexcept {
        return digest_set_.load(std::memory_order_acquire) ? &digest_ : nullptr;
    }
    void set_stored_digest(std::string digest) const {
        std::call_once(digest_once_, [&] {
            digest_ = std::move(digest);
            digest_set_.store(true, std::memory_order_release);
        });
    }
    mutable std::once_flag digest_once_;
    mutable std::string digest_;
    mutable std::atomic<bool> digest_set_{false};
    ExprPool pool_;
    Program program_;
    std::vector<Guard> guards_;
    std::vector<std::string> guard_where_;   // (parallel to guards_: guard_where)
    // Parallel to guards_: where the guard was taken, as the alternatives under which it is asked (it is
    // asked when any holds). None: always. A guard taken inside a loop's middle pass is that pass's: a job
    // whose count does not reach the pass runs no such code, and is not held to it (E20).
    std::vector<std::vector<RunWhen>> guard_scope_;
    std::vector<PlanDraft> drafts_;
    std::vector<ExprId> divisions_;
    std::vector<std::int64_t> division_offsets_;   // per division node: its dividend's constant term (index())
    std::size_t traced_nonzero_ = 0;
    // Per use: the first use of the program with its kind, geometry expressions and flags (expressions are
    // hash-consed: one value's expression is one id), so an evaluation prepares each distinct use once. A
    // UNet's step bodies repeat theirs.
    std::vector<std::uint32_t> use_first_;
    // The replay's indexes of the program (an evaluation's replay reads them; built once, not per evaluation):
    // every body's loop nodes in order, body after body, and where each body's begin (and the end); per body,
    // its allocations; per reference, whether every level is Same (it names the open pass at its depth).
    std::vector<std::uint32_t> body_loops_, loop_start_, body_allocs_;
    std::vector<std::uint8_t> local_ref_;
    // The expression nodes an evaluation reads: the guards' and loop counts' (evaluated first, so a variant
    // that does not apply stops there), then the rest (sites, uses, drafts, R3's divisions) -- not the whole
    // pool, which keeps every expression the trace made -- the atom-free before the replay, those reading an
    // atom after it. Per use, the bodies holding it (its executions: the bodies' pass counts, summed).
    std::vector<ExprId> guard_nodes_, value_nodes_, atom_nodes_;
    std::vector<std::uint32_t> use_body_start_, use_bodies_;
    std::vector<std::int64_t> loop_reach_;   // per loop node: its frees' furthest reach back (the settle window)
    // Builds the derived indexes above (compile and the store's decode; not stored). Only before the variant is
    // shared: evaluate reads them from any thread.
    void index();
    const std::vector<std::uint32_t>& body_loops() const noexcept { return body_loops_; }
    const std::vector<std::uint32_t>& loop_start() const noexcept { return loop_start_; }
    const std::vector<std::uint32_t>& body_allocs() const noexcept { return body_allocs_; }
    const std::vector<std::uint8_t>& local_refs() const noexcept { return local_ref_; }
    const std::vector<std::int64_t>& loop_reach() const noexcept { return loop_reach_; }
    // A guard as text: "lhs rel rhs" (a failed evaluation's failed_guard), a sub-expression it reads at more
    // than one place written once under a name, and the whole held to kGuardTextLimit characters.
    static constexpr std::size_t kGuardTextLimit = 2000;
    std::string guard_text(std::size_t guard) const;
    // Where the guard was taken: "rule <operator>" for a shape rule's, else "<module>+0x<offset>" of the asking
    // code (addr2line -e <module> <offset> names the source line); empty when unknown. A guard taken at several
    // places (guards are kept once each) names the first. Diagnostics only; decides nothing.
    const std::string& guard_where(std::size_t guard) const;
};

struct TemplateUnsupported : std::runtime_error {
    explicit TemplateUnsupported(const std::string& why, bool design = false)
        : std::runtime_error(why), by_design(design) {}
    bool by_design;   // the trace was planned with plain sizes on purpose (PlanTrace::failed_by_design)
};

// R3's signature of one evaluation: the entries the job exhibits (§4).
struct Signature {
    // per division node (a floor division or a modulo), two facts: bit 0, the dividend is a multiple of the
    // divisor (where the floor jumps); bit 1, the dividend's variable part is (the dividend less its constant
    // term: a ceiling division of W by d is floor((W + d - 1) / d), whose bit 0 asks whether W is 1 more than
    // a multiple, and never whether d divides W; an align-up likewise). Whether a tile divides a side, or a
    // size is already aligned, is what changes a program; it was no entry before 2.2c.
    // kDivisionNotEvaluated: a division of a pass the job does not run that could not be evaluated there
    // (itself, or an operand of its).
    std::vector<std::uint8_t> division_class;
    // per loop: 0 (no pass), 1, 2, 3, 4 (four or more; with a middle, 4 plus the settle periods that may
    // skip, up to 8; 9 and 10, four or more passes with no middle pass and with one): plan_template.cpp
    // count_class; kClassNotReached for a loop the job does not reach (inside a middle it has no pass of)
    std::vector<std::uint8_t> count_class;
};
// (a class of its own: a job that does not reach a loop verifies nothing about that loop running no pass)
inline constexpr std::uint8_t kClassNotReached = 11;
// (a division class, Signature: beside the four its two bits make)
inline constexpr std::uint8_t kDivisionNotEvaluated = 4;

// One simulation's static offset plan as an evaluation checked it (E23): its region against the simulation's
// never-split pool and the replay's true live peak (bytes asked, OffsetChecker::live_peak), and the instances the
// every-pass replay placed without an overlap.
struct OffsetReading {
    std::uint32_t sim = 0;
    std::size_t region = 0, pool = 0, peak = 0;
    std::uint64_t checked = 0;
    std::string layout;   // (OffsetPlan::describe: where the region goes)
    double plan_ms = 0;      // (E23 step 9's question: plan_offsets alone, without the check's replay)
    std::size_t rules = 0;   // (and the plan's size: its rules over every site)
};

struct EvaluationResult {
    bool applies = false;
    std::vector<OffsetReading> offsets;        // (check_offsets: per capturing simulation that allocates)
    std::shared_ptr<StageOffsets> stage_offsets;   // (offsets_for: the simulation's, null when it allocates nothing)
    std::string offset_error;                  // (check_offsets: the offsets' defect, when one was found)
    std::string reason;                        // why not, when it does not
    // the guard that failed, when one did (its text: PlanVariant::guard_text; written out only when wanted)
    std::optional<std::size_t> failed_guard;
    std::vector<StageResourcePlan> plans;      // one per draft
    Signature signature;
    std::size_t nonzero_allocations = 0;
    // (an applying evaluation's time by phase, ms: values and guards, library uses, replay, plans; GET /plan)
    std::array<double, 4> phase_ms{};
    // (the replay's work: the bodies it ran, their operations, and the loop passes it counted without running
    //  them, and the passes whose recorded transition it applied instead of running them; GET /plan, where the
    //  replay's cost is read as passes x a pass's operations; `replay_cycled`: those of replay_skipped a loop
    //  settled into a cycle longer than one pass skipped, kSettlePeriods)
    std::uint64_t replay_bodies = 0, replay_ops = 0, replay_skipped = 0, replay_reused = 0, replay_cycled = 0;
};

}  // namespace foxburrow::plan
