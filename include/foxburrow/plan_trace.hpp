#pragma once

// PlanTrace: the one tracer (design-unified-plan-system-2026-12-16.md §5.3).
//
// The model code runs on ordinary meta tensors at the job's real shape, exactly as before; the Meta
// allocator and the online live/peak/graph-pool simulation are unchanged (MetaAllocationTraceScope, which a
// PlanTrace owns). Beside every tensor rides a SHADOW LAYOUT: its sizes, strides and offset as Dims. An
// operator observer applies one shape rule per operator (plan_rules.cpp, §6) to carry layouts from inputs to
// outputs and checks each against what LibTorch produced (R1). Every allocation the Meta allocator makes is
// tied, through the storage it backs, to an output tensor, and recorded as align(storage bytes) in
// expressions; one nobody explains fails R2. A library operator's workspace is an operator use's, never a
// formula (§5.5). Any failure (R1, R2, an operator with no rule) is kept as the trace's first failure: the
// trace still runs to the end (its concrete plan is still right), it just makes no template (§4 S8).

#include "foxburrow/plan_dim.hpp"

#include <c10/core/MemoryFormat.h>
#include <c10/core/ScalarType.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace at { class Tensor; }
namespace c10 { struct TensorImpl; }

namespace foxburrow {
class MetaAllocationTraceScope;
}

namespace foxburrow::plan {

struct Layout {
    Shape sizes;
    Shape strides;
    Dim offset{0};
    bool operator==(const Layout&) const = delete;   // compare traced values or expressions explicitly
};
// A tensor's own sizes, strides and offset as constants (the layout of a tensor no trace explains: a
// parameter, or anything outside a trace).
Layout constant_layout(const at::Tensor& tensor);
// Dense strides for `sizes` (row-major).
Shape contiguous_strides(const Shape& sizes);
// Dense strides for `sizes` in the dimension order of `order` (order[0] the innermost dimension).
Shape dense_strides_in_order(const Shape& sizes, const std::vector<std::size_t>& order);

// S9: the layout flags LibTorch caches on a tensor and branches on, in model code, in header code (Tensor::
// contiguous returns the tensor itself or dispatches a copy BEFORE any operator runs, so a trace sees no
// decision there) and inside kernels (_to_copy's empty_strided or empty, TensorIterator's output order).
// They are functions of the sizes and strides. This is the one port of them, with every comparison asked
// through `decide`, so each one the analyzer cannot prove is a guard: a variant then applies only where
// every flag, and with it every branch taken on one, is what its trace had.
// The port follows LibTorch 2.13 line for line (re-read these when LibTorch is upgraded):
//   c10/core/TensorImpl.h:2719-2765 _refresh_contiguous and :2690-2716, its short-circuit wrappers;
//   c10/core/Contiguity.h _compute_contiguous, _compute_channels_last_contiguous_2d / _3d,
//   _compute_non_overlapping_and_dense; c10/core/MemoryFormat.h is_channels_last_strides_2d_s4 / _3d_s5;
//   ATen/core/TensorBase.h suggest_memory_format.
// The trace checks it against the tensor's own flags wherever it is evaluated (R1).
struct LayoutFacts {
    bool contiguous = false;
    bool channels_last_contiguous = false;      // rank 4 and 5
    bool channels_last_3d_contiguous = false;   // rank 5
    bool channels_last = false;                 // strides like channels-last (rank 4 and 5)
    bool channels_last_3d = false;              // rank 5
    bool non_overlapping_and_dense = false;
    c10::MemoryFormat suggested() const {
        return channels_last ? c10::MemoryFormat::ChannelsLast
                             : channels_last_3d ? c10::MemoryFormat::ChannelsLast3d : c10::MemoryFormat::Contiguous;
    }
    bool is_contiguous(c10::MemoryFormat format) const {
        return format == c10::MemoryFormat::ChannelsLast ? channels_last_contiguous
               : format == c10::MemoryFormat::ChannelsLast3d ? channels_last_3d_contiguous : contiguous;
    }
};
// `decide(a, rel, b)`: whether a REL b at the trace's numbers, recorded as a guard unless it is always so.
using Decide = std::function<bool(const Dim&, Relation, const Dim&)>;
LayoutFacts layout_facts(const Layout& layout, const Decide& decide);
// Storage bytes a layout spans: item * (offset + 1 + sum((size - 1) * stride)); 0 when a size is 0.
Dim storage_bytes(const Layout& layout, std::size_t item_size);

enum class EventKind : std::uint8_t {
    Alloc,          // a = allocation id
    Free,           // a = allocation id
    OpBegin,        // a = operator name id (names())
    OpEnd,          // a = operator name id
    UseBegin,       // a = operator use id
    UseEnd,         // a = operator use id
    RepeatBegin,    // a = repeat id
    PassEnd,        // a = repeat id: one pass of the repeat's body ended
    RepeatEnd,      // a = repeat id
    RegionBegin,    // a = region id
    RegionEnd,      // a = region id
    Guard,          // a = guard id: a shape decision was taken here (branch point position, §5.2a)
};
struct TraceEvent {
    EventKind kind;
    std::uint32_t a;
};

// One MetaAllocationTraceScope open during the trace (the PlanTrace's own is body 0): its allocations are
// simulated on their own, as the scope counts them today (a nested scope's allocations are not its parent's).
struct TraceBody {
    std::uint64_t serial = 0;     // MetaAllocationTraceScope::serial
    std::size_t alignment = 1;
    bool capture = false;         // a best-fit graph pool
};

struct TraceAllocation {
    std::int64_t asked = 0;       // bytes asked of the allocator (aligned), at the trace's sizes
    std::uint32_t body = 0;       // which TraceBody counts it
    ExprId formula = kNoExpr;     // its expression once explained (a constant has a Const node)
    // The bytes of the tensor an operator made it for, before the alignment (explain): what that tensor's
    // storage holds on a card, where `formula` is what the allocator is asked. kNoExpr: a planned allocation
    // (no tensor's storage: its aligned formula is all it has), a workspace or a zero, or not explained.
    ExprId span = kNoExpr;
    std::int64_t span_bytes = 0;
    std::int32_t use = -1;        // >= 0: a workspace of this operator use (§5.5)
    std::uint32_t maker = 0;      // the innermost operator open when it was made (name id)
    bool explained = false;
    bool freed = false;
    bool input = false;           // a stage input's own storage (fb::meta_input): its sizes are not read by it
    bool prepared = false;        // that input CPU-prepared: no stage input, the stage's own upload (E41)
};

// A library operator's use (§5.3): its kind, its geometry as Dims, its flags. Evaluation prepares the
// operator for the evaluated geometry (the operator cache, §5.5) and takes its workspaces from it.
struct OperatorUse {
    std::string kind;                    // "convolution", "attention", "sage", "nvfp4_linear", ...
    Shape geometry;
    std::vector<std::int64_t> flags;
    std::vector<std::uint32_t> workspaces;   // allocation ids
    const void* plan = nullptr;              // the StageResourcePlan it was planned into (its alternative)
    std::uint64_t invocations = 0;           // what it added to that plan (trace_use)
    double compute_operations = 0.0;
    std::int64_t choice = 0;                 // the prepared operator's kernel choice (PreparedUse::choice)
    std::size_t funding = 0;                 // PreparedUse::funding at the trace's geometry
    bool funding_is_peak = false;            // PreparedUse::funding_is_peak
    bool once = false;                       // made in a plan::OnceWorkScope (once a stage, not a forward)
};

// "<module file name>+0x<address>" of a code address, the address in the module's ELF terms (less its load bias, so
// addr2line -e <module> <address> names the source line for a PIE and a non-PIE executable alike),
// empty when unknown: diagnostics (PlanVariant::guard_where).
std::string code_location(const void* site);

struct GuardRecord {
    Guard guard;
    std::uint64_t site = 0;              // the code that asked, stable across runs (branch identity, §5.2a)
    std::uint32_t event = 0;             // its position in the event list
    const void* address = nullptr;       // the asking code's return address (this process only: where())
    std::string_view rule;               // the operator whose shape rule asked, when a rule did (the trace's copy)
    // A rule's precondition (RuleCall::require): the operator throws where it does not hold, so it selects no
    // path. One recorded in a loop's middle pass that the template folds into its one middle body is not
    // kept among the variant's guards (plan_template.cpp event_scope), as the passes plan_repeat skips
    // record none: every pass runs the same code, so the represented middle pass records the same check at
    // its own position (a frozen size is caught there), and a folded pass's position is its own (true on a
    // job that reaches the pass and runs).
    bool precondition = false;
};

struct RepeatRecord {
    std::string name;
    ExprId count = kNoExpr;              // the pass count's expression (Const node when constant)
    std::int64_t count_value = 0;
    std::uint32_t begin = 0, end = 0;    // event positions of RepeatBegin / RepeatEnd
    std::vector<std::uint32_t> pass_ends;
    // Middle passes not run (fb::plan_repeat, once the pool settled): recorded passes + skipped = count_value.
    std::int64_t skipped = 0;
};

// What skipped passes' operator uses would have added to one plan (OperatorUse::plan), so a template can
// replace the trace's use totals with its evaluated ones without counting the skipped passes twice.
struct SkippedUseWork {
    std::uint64_t invocations = 0;
    double compute_operations = 0.0;
    std::uint64_t once_invocations = 0;   // (the part of the two above made in a plan::OnceWorkScope)
    double once_compute_operations = 0.0;
};

struct RegionRecord {
    std::string name;
    std::uint32_t begin = 0, end = 0;
};

class PlanTrace final : public ExprContext {
public:
    // `alignment` and `graph_pool` as MetaAllocationTraceScope's (CUDA traces: the device tensor alignment
    // and the managed pool). The trace is active on this thread for the object's lifetime.
    PlanTrace(std::string label, std::size_t alignment, bool graph_pool);
    ~PlanTrace() override;
    PlanTrace(const PlanTrace&) = delete;
    PlanTrace& operator=(const PlanTrace&) = delete;

    static PlanTrace* active() noexcept;
    // This trace's number, unique for the process (never reused, as an address is by a later trace).
    std::uint64_t serial() const noexcept { return serial_; }

    // Symbols (§7): declared by the family's spec(), bound to the job's value.
    Dim declare(SymbolInfo info, std::int64_t value);
    // An input tensor's layout in symbols (a tensor with no layout is all constants).
    void bind_input(const at::Tensor& tensor, Layout layout);
    // The shadow layout (constants from the tensor itself when it has none).
    Layout layout_of(const at::Tensor& tensor) const;
    bool has_layout(const at::Tensor& tensor) const;
    void set_layout(const at::Tensor& tensor, Layout layout);
    // A tensor this trace knows that was REBOUND while it was paused (bind_inference_tensor keeps the TensorImpl,
    // its entry's key, and changes its strides: the resident loader's channels-last pack, an fp8 expansion made
    // beside the trace): its entry made the tensor's own constant layout again, so the operators traced after it
    // read what the card holds -- strides, offset and sizes alike (an fp8 shell's weight rebound to [0]). Only an
    // entry in symbols (a stage tensor, never a constant weight) fails the trace. A tensor the trace does not know
    // needs none (layout_of gives its own strides). Returns whether the entry changed.
    bool resync_rebound(const at::Tensor& tensor);
    // A temporary an operator makes inside itself (no output: convolution's normalised input copy), whose
    // layout the operator knows: its allocation is explained by that layout's span (R2 checks the number).
    void explain_internal(const at::Tensor& tensor, Layout layout);
    // S9: the tensor's layout flags from its layout's formulas, guarded and checked against LibTorch's (the
    // guards named `query`, a string of static storage: the fb:: query that asks). nullopt for a tensor this
    // trace has no layout for (its own flags are constants) or while it is not recording.
    std::optional<LayoutFacts> use_layout_facts(const at::Tensor& tensor, const char* query);
    // S9 for a stage output (finish_trace): its consumer reads its layout, so its flags are pinned if they
    // could differ.
    void settle_output(const at::Tensor& tensor);

    // Library operator uses (§5.3, §5.5). Workspaces made between begin and end belong to the use.
    std::uint32_t begin_use(std::string kind, Shape geometry, std::vector<std::int64_t> flags,
                            const void* plan = nullptr);
    void end_use(std::uint32_t use);
    void note_use_totals(std::uint32_t use, std::uint64_t invocations, double compute_operations,
                         std::int64_t choice = 0, std::size_t funding = 0, bool funding_is_peak = false,
                         bool once = false);
    // MetaOperatorPlanningScope::workspace calls this with the tensor it made; a hand-written plan's
    // simulation (ResourceLiveness::workspaces) with the allocation it recorded (on_planned_allocate's id).
    void note_workspace(const at::Tensor& workspace);
    void note_workspace(std::uint32_t allocation);
    // fb::meta_input calls this with the input it built: making an input at its sizes is not reading them
    // (design C2: an input's symbol must be read by what the trace does with it).
    // `prepared`: the input is CPU-prepared (no stage input: fb::prepared_input / fb::arriving_input upload it
    // inside the stage, so its bytes are the stage's own, never input_copy_bytes: E41).
    void note_input(const at::Tensor& input, bool prepared);

    // Repeats and regions (§5.2a), opened by fb::plan_repeat / fb::plan_region.
    std::uint32_t begin_repeat(std::string name, const Dim& count);
    void end_pass(std::uint32_t repeat);
    // `passes` middle passes of `repeat` are not run, each the same as the last pass recorded (the pool left
    // as it found it): each would have added `work` (per plan) and `nonzero` nonzero allocations.
    void skip_passes(std::uint32_t repeat, std::int64_t passes,
                     const std::unordered_map<const void*, SkippedUseWork>& work, std::size_t nonzero);
    void end_repeat(std::uint32_t repeat);
    std::uint32_t begin_region(std::string name);
    void end_region(std::uint32_t region);

    // The first failure (R1, R2, an operator with no rule, a symbolic size misused); empty when none. A path
    // planned with plain sizes on purpose (fb::exact_only) fails `by_design`: not a fault, so not logged or
    // counted as one (failed_by_design, read by the template's compile).
    const std::string& failure() const noexcept;
    bool failed_by_design() const noexcept;
    void fail(const std::string& why, bool by_design = false);

    // Results.
    const std::vector<TraceEvent>& events() const noexcept;
    const std::vector<TraceAllocation>& allocations() const noexcept;
    const std::vector<OperatorUse>& uses() const noexcept;
    const std::vector<GuardRecord>& guards() const noexcept;
    const std::vector<RepeatRecord>& repeats() const noexcept;
    const std::vector<RegionRecord>& regions() const noexcept;
    // The skipped passes' totals (skip_passes): per plan, and their nonzero allocations.
    const std::unordered_map<const void*, SkippedUseWork>& skipped_use_work() const noexcept;
    std::size_t skipped_nonzero() const noexcept;
    const std::vector<std::string>& names() const noexcept;
    const std::vector<TraceBody>& bodies() const noexcept;
    // The body of a scope (created when the scope has made no allocation yet).
    std::uint32_t body_of(const MetaAllocationTraceScope& scope);
    std::uint32_t body_of_serial(std::uint64_t serial, std::size_t alignment, bool capture);
    const std::vector<std::int64_t>& symbol_values() const noexcept;
    std::size_t peak_bytes() const noexcept;
    std::size_t pool_bytes() const noexcept;
    std::size_t live_bytes() const noexcept;
    const std::string& label() const noexcept;
    // Ends recording (the allocations still alive stay unfreed in the event list); called by the destructor
    // if not before. After it, the trace's results are final and frees of its tensors are ignored.
    void finish();

    void record_guard(const Guard& guard, const void* site) override;

    struct State;   // shared with the allocator's records, which may outlive the trace
private:
    std::shared_ptr<State> state_;
    std::unique_ptr<ExprContextScope> context_scope_;
    std::unique_ptr<MetaAllocationTraceScope> meta_;
    PlanTrace* previous_ = nullptr;
    std::uint64_t observer_ = 0;
    bool observing_ = false;
    bool finished_ = false;
    std::uint64_t serial_ = 0;
};

// Stops the recording trace on this thread from seeing operators (and their stashed Dims) for its
// lifetime: a library operator's preparation runs Meta operators of its own that are not the model's.
class PlanTracePause {
public:
    PlanTracePause();
    ~PlanTracePause();
    PlanTracePause(const PlanTracePause&) = delete;
    PlanTracePause& operator=(const PlanTracePause&) = delete;
private:
    std::shared_ptr<PlanTrace::State> previous_;
};

// The Meta allocator's link to the active trace (lora.cpp). An allocation made while a trace is recording
// gets an id; its free is reported through a weak reference, so a tensor outliving its trace is harmless.
namespace detail {
struct AllocationLink {
    std::weak_ptr<PlanTrace::State> state;
    std::uint32_t id = 0;
    bool linked = false;
};
// Called by the Meta allocator for every allocation while a PlanTrace records (asked: aligned bytes).
AllocationLink on_meta_allocate(std::size_t asked, std::uint64_t body_serial, std::size_t alignment, bool capture);
// Called by a hand-written plan's simulation (ResourceLiveness) for every tensor it makes while a trace
// records: its aligned bytes as a Dim (explained by construction), counted in the body `body_serial` names.
AllocationLink on_planned_allocate(const Dim& aligned, std::uint64_t body_serial, std::size_t alignment, bool capture);
void on_meta_free(const AllocationLink& link) noexcept;
// A Meta resize replacing `tensor`'s empty storage with a new allocation (ATen's arange and linspace make an
// `empty({0})` and resize it in their out-variant): that zero-byte allocation, never an output's storage, is
// explained as constant 0. Only an empty storage replaced this way is: any other unexplained allocation, a
// zero-byte one included, still fails R2.
void on_meta_storage_replaced(const at::Tensor& tensor);
// Whether `state` is the trace recording on this thread now (an allocation of an ended or another thread's
// trace is not this trace's).
bool is_current(const std::shared_ptr<PlanTrace::State>& state) noexcept;
// The allocation backing a Meta tensor's storage, when it was made by the traced allocator during the
// active trace (implemented in lora.cpp, which owns the allocator's records).
std::optional<std::uint32_t> traced_allocation_id(const at::Tensor& tensor);
}  // namespace detail

}  // namespace foxburrow::plan
