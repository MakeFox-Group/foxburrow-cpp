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
#include "foxburrow/stage_resource_plan.hpp"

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

// ---- the one simulation (§5.3) ---------------------------------------------------------------------------
// Live bytes, peak, and the best-fit graph pool: a freed slot is reused by the smallest free slot that holds
// the request; with none, the pool grows by the request. The Meta allocator (lora.cpp) and ResourceLiveness
// count with it; the evaluator replays it.
class PoolSimulation {
public:
    explicit PoolSimulation(bool capture = false) : capture_(capture) {}
    // `asked` is already aligned. Returns the bytes charged (a reused slot's size when one is taken).
    std::size_t allocate(std::size_t asked);
    void release(std::size_t charged);
    std::size_t live() const noexcept { return live_; }
    std::size_t peak() const noexcept { return peak_; }
    std::size_t pool() const noexcept { return pool_; }
    bool capture() const noexcept { return capture_; }
    const std::vector<std::size_t>& slot_sizes() const noexcept { return slot_sizes_; }
    const std::multiset<std::size_t>& free_slots() const noexcept { return free_; }
    // A pass of a growing loop body skipped: live and pool rise, slots are added, the peak rises to `peak`.
    void extrapolate(std::size_t live_rise, std::size_t pool_rise, const std::vector<std::size_t>& new_slots,
                     std::size_t peak);
private:
    bool capture_;
    std::size_t live_ = 0, peak_ = 0, pool_ = 0;
    std::multiset<std::size_t> free_;
    std::vector<std::size_t> slot_sizes_;
};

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
struct PlanDraft {
    StageResourcePlan plan;
    const void* traced_plan = nullptr;   // the plan object MetaOperatorPlanningScope filled (OperatorUse::plan)
    std::vector<std::pair<PlanField, ExprId>> fields;
    // Its library operators come from the uses made while this plan was MetaOperatorPlanningScope's
    // (OperatorUse::plan) and are prepared again for the evaluated geometry.
    void set(PlanField field, const Dim& value);   // also writes the traced value into `plan`
    // The field as set (its expression when it has one), else the plan's plain value. Throws when the
    // plan's number was changed behind the expression (a direct write to `plan` after set: lost on evaluation).
    Dim get(PlanField field) const;
    // The traced number each `fields` entry was set with (traces only); kNotSet for an entry this draft did not
    // set itself (a stored draft's), which get() never compares.
    static constexpr std::int64_t kNotSet = std::numeric_limits<std::int64_t>::min();
    std::vector<std::int64_t> set_values;
    // The part of the plan's invocations and compute its uses added at the trace (filled by compile).
    std::uint64_t traced_use_invocations = 0;
    double traced_use_compute = 0.0;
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

struct ProgramLoop {
    ExprId count = kNoExpr;
    std::int64_t traced_count = 0;
    std::uint32_t head = 0, tail = 0;   // passes in the head and the tail
    std::vector<std::uint32_t> bodies;  // head bodies, then the middle body (if any), then the tail bodies
    bool has_middle = false;
    std::int64_t count_lo = 0, count_hi = 0;   // the counts this loop's bodies are valid for
    std::vector<bool> kept;             // per allocation ordinal of the middle body: never freed in the loop
    std::string name;
};

struct ProgramUse {
    std::string kind;
    std::vector<ExprId> geometry;
    std::vector<std::int64_t> flags;
    std::uint32_t draft = kNoIndex;     // the alternative it belongs to
    // The workspaces the operator made at the trace. A geometry whose prepared operator makes another
    // number (a kernel choice: split-KV buffers, a cuBLASLt algorithm) is not served by this variant.
    std::uint32_t workspace_count = 0;
    // The prepared operator's kernel choice at the trace (backend, input copies, ...): a geometry whose
    // operator chooses otherwise allocates otherwise, and is not served by this variant.
    std::int64_t choice = 0;
};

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

class PlanVariant {
public:
    // Compiles a finished trace. Throws TemplateUnsupported naming what could not be compiled.
    static std::shared_ptr<PlanVariant> compile(const PlanTrace& trace, std::vector<PlanDraft> drafts);

    // Evaluates for `bindings` (one value per symbol, in declaration order). `cuda_index` prepares the
    // operators. An evaluation that finds this variant does not apply (a guard, a loop count outside its
    // bodies) returns a result with `applies` false and the reason.
    EvaluationResult evaluate(std::span<const std::int64_t> bindings, int cuda_index) const;

    const ExprPool& pool() const noexcept { return pool_; }
    const Program& program() const noexcept { return program_; }
    const std::vector<Guard>& guards() const noexcept { return guards_; }
    const std::vector<PlanDraft>& drafts() const noexcept { return drafts_; }
    // The trace's own counts, to check the template's replay against (R4).
    std::size_t traced_nonzero_allocations() const noexcept { return traced_nonzero_; }

    // R3's entries (§4): the division nodes and loops whose facts a job's signature records.
    const std::vector<ExprId>& division_nodes() const noexcept { return divisions_; }

    // Serialisation support (§8).
    PlanVariant() = default;
    ExprPool pool_;
    Program program_;
    std::vector<Guard> guards_;
    std::vector<PlanDraft> drafts_;
    std::vector<ExprId> divisions_;
    std::size_t traced_nonzero_ = 0;
};

struct TemplateUnsupported : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// R3's signature of one evaluation: the entries the job exhibits (§4).
struct Signature {
    std::vector<std::uint8_t> division_zero;   // per division node: 1 when the dividend is a multiple
    std::vector<std::uint8_t> count_class;     // per loop: 1, 2, 3 or 4 (four or more)
};

struct EvaluationResult {
    bool applies = false;
    std::string reason;                        // why not, when it does not
    std::vector<StageResourcePlan> plans;      // one per draft
    Signature signature;
    std::size_t nonzero_allocations = 0;
};

// The operator invocations and compute a draft's uses add (each use counted once per pass it runs in).
struct UseTotals {
    std::uint64_t invocations = 0;
    double compute_operations = 0.0;
};

}  // namespace foxburrow::plan
