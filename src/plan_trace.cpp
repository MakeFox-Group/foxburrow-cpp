#include "foxburrow/plan_trace.hpp"

#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/plan_rules.hpp"

#include <ATen/ATen.h>
#include <ATen/core/function_schema.h>
#include <ATen/record_function.h>
#include <c10/core/TensorImpl.h>
#include <c10/core/UndefinedTensorImpl.h>
#include <c10/util/intrusive_ptr.h>

#include <spdlog/spdlog.h>

#include <dlfcn.h>
#include <link.h>

#include <algorithm>
#include <atomic>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace foxburrow::plan {

namespace {
// ATen multiplies strides by max(size, 1): a zero size is a constant of the key (S3), never symbolic.
Dim nonzero(const Dim& size) { return !size.is_symbolic() && size.traced_value() == 0 ? Dim(1) : size; }
}  // namespace

Shape contiguous_strides(const Shape& sizes) {
    Shape strides(sizes.size(), Dim(1));
    Dim running(1);
    for (std::size_t i = sizes.size(); i-- > 0;) {
        strides[i] = running;
        running = running * nonzero(sizes[i]);
    }
    return strides;
}

Shape dense_strides_in_order(const Shape& sizes, const std::vector<std::size_t>& order) {
    if (order.size() != sizes.size()) throw std::logic_error("plan: stride order has the wrong rank");
    Shape strides(sizes.size(), Dim(1));
    Dim running(1);
    for (const auto d : order) {
        strides.at(d) = running;
        running = running * nonzero(sizes[d]);
    }
    return strides;
}

Dim storage_bytes(const Layout& layout, std::size_t item_size) {
    for (const auto& s : layout.sizes)
        if (!s.is_symbolic() && s.traced_value() == 0) return Dim(0);
    Dim extent = layout.offset + Dim(1);
    for (std::size_t i = 0; i < layout.sizes.size(); ++i)
        extent = extent + (layout.sizes[i] - Dim(1)) * layout.strides.at(i);
    return extent * Dim(static_cast<std::int64_t>(item_size));
}

namespace {

// What the trace knows of one tensor's layout, and whether its layout flags are settled (S9): the same at every
// binding the template can serve, either because nothing in them can differ (constant sizes and strides; a
// fresh dense output whose every comparison is proven) or because they have been evaluated and guarded
// (settle_layout). An unsettled one is evaluated when something that can read the flags uses the tensor.
// Shared, and it outlives its tensor: a view holds the cell of the tensor it was made from, whose flags may
// have been read (and a decision taken on them) before that tensor was dropped.
struct LayoutCell {
    Layout layout;
    // `settled`: at every binding, with no guard (nothing to ask again). `guarded_in`: evaluated with guards
    // recorded in that scope of the trace (State::scope); a guard is asked only of a job that runs the pass
    // it was recorded in, so a use in another pass, or after the loop, evaluates and records again (the same
    // guard, placed in both scopes).
    bool settled = false;
    std::uint32_t guarded_in = 0;
    // The tensor a view rule made this one from. LibTorch's inline readers (Tensor::contiguous() returning
    // a contiguous tensor itself, is_contiguous()) dispatch nothing, so a tensor's flags can have been read
    // with no operator seeing it; what is seen is the next operator's input, which may be a view of it. An
    // operator that settles its input therefore settles every tensor that input is a view of.
    std::shared_ptr<LayoutCell> base;
    bool bases_settled = true;      // no base, or every one of them `settled`
    std::uint32_t bases_in = 0;     // the scope its bases were last walked in
    // The tensor, while it lives: a base settled through its view is compared with LibTorch's own flags as
    // an operator's input is (R1), and only a dropped one is settled from the cell alone.
    std::optional<c10::weak_intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl>> tensor;

    LayoutCell() = default;
    LayoutCell(const LayoutCell&) = delete;
    LayoutCell& operator=(const LayoutCell&) = delete;
    // (a long chain of views is let go link by link, not by one destructor calling the next down the stack)
    ~LayoutCell() {
        auto next = std::move(base);
        while (next && next.use_count() == 1) {
            auto after = std::move(next->base);
            next = std::move(after);
        }
    }
};

struct LayoutEntry {
    c10::weak_intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl> ref;
    std::shared_ptr<LayoutCell> cell;   // (never null)
};

enum class FrameKind : std::uint8_t { Owner, Owned, Transparent };

struct Frame {
    std::uint32_t name = 0;
    FrameKind kind = FrameKind::Transparent;
    std::vector<c10::IValue> inputs;
    std::vector<std::vector<Layout>> input_layouts;
    std::vector<std::uint32_t> pending;     // allocations made inside, not yet explained
    bool unknown = false;                   // no rule: a failure only if it touches a Meta tensor
    bool view = false;                      // a view rule: its outputs are views of its first input
    bool meta_input = false;                // a Meta tensor among its inputs
};

bool any_meta(const c10::IValue& value) {
    const auto meta = [](const at::Tensor& t) { return t.defined() && t.device().is_meta(); };
    if (value.isTensor()) return meta(value.toTensor());
    if (value.isTensorList()) {
        for (const auto& t : value.toTensorVector()) if (meta(t)) return true;
        return false;
    }
    if (value.isList()) {
        for (const auto& item : value.toListRef()) if (item.isTensor() && meta(item.toTensor())) return true;
    }
    return false;
}

}  // namespace

struct PlanTrace::State {
    PlanTrace* owner = nullptr;
    bool recording = true;
    std::size_t alignment = 1;
    std::string label;
    std::string failure;
    bool by_design = false;   // (the first failure was fb::exact_only's: PlanTrace::failed_by_design)
    std::vector<TraceEvent> events;
    std::vector<TraceAllocation> allocations;
    std::vector<OperatorUse> uses;
    std::vector<std::uint32_t> open_uses;
    std::vector<GuardRecord> guards;
    std::vector<RepeatRecord> repeats;
    std::vector<RegionRecord> regions;
    std::unordered_map<const void*, SkippedUseWork> skipped_work;   // skip_passes
    std::size_t skipped_nonzero = 0;
    std::vector<std::string> names;
    std::unordered_map<std::string, std::uint32_t> name_ids;
    // (GuardRecord::rule views: node-based, so addresses stay put; transparent, so a lookup by view allocates nothing)
    struct NameHash {
        using is_transparent = void;
        std::size_t operator()(std::string_view s) const noexcept { return std::hash<std::string_view>{}(s); }
    };
    std::unordered_set<std::string, NameHash, std::equal_to<>> rule_names;
    std::vector<std::int64_t> symbol_values;
    std::unordered_map<const c10::TensorImpl*, LayoutEntry> layouts;
    std::vector<Frame> frames;
    std::vector<std::uint32_t> loose;        // allocations made outside every operator
    std::vector<TraceBody> bodies;
    std::unordered_map<std::uint64_t, std::uint32_t> body_ids;
    std::uint32_t body(std::uint64_t serial, std::size_t alignment, bool capture) {
        const auto [it, added] = body_ids.try_emplace(serial, static_cast<std::uint32_t>(bodies.size()));
        if (added) bodies.push_back(TraceBody{serial, alignment, capture});
        return it->second;
    }
    bool in_rule = false;
    // The pass of the trace being recorded: changes at every repeat's begin, pass end and end (LayoutEntry).
    std::uint32_t scope = 1;
    std::thread::id thread = std::this_thread::get_id();
    std::atomic<bool> foreign_free{false};   // a traced tensor freed on another thread while recording

    std::uint32_t name_id(std::string_view name) {
        const auto [it, added] = name_ids.try_emplace(std::string(name), static_cast<std::uint32_t>(names.size()));
        if (added) names.emplace_back(name);
        return it->second;
    }
    void push(EventKind kind, std::uint32_t a) { events.push_back({kind, a}); }
    void fail(const std::string& why, bool design = false) {
        if (failure.empty()) {
            failure = why;
            by_design = design;
            spdlog::debug("[plan-trace] {}: no template: {}", label, why);
        }
    }
};

namespace {

thread_local PlanTrace* active_trace = nullptr;
thread_local std::shared_ptr<PlanTrace::State> recording_state;

// Shapes and scalars the Dim wrappers handed over (plan_rules.hpp), each for the operator it calls.
struct StashedShape { std::string op; Shape shape; int position = -1; };
struct StashedDim { std::string op; Dim dim; int position = -1; };
thread_local std::vector<StashedShape> stashed_shapes;
thread_local std::vector<StashedDim> stashed_dims;

const LayoutEntry* find_entry(const PlanTrace::State& state, const at::Tensor& tensor) {
    const auto* impl = tensor.unsafeGetTensorImpl();
    const auto it = state.layouts.find(impl);
    if (it == state.layouts.end()) return nullptr;
    const auto locked = it->second.ref.lock();
    if (locked.get() != impl) return nullptr;   // a reused address: not this tensor
    return &it->second;
}
LayoutEntry* find_entry(PlanTrace::State& state, const at::Tensor& tensor) {
    return const_cast<LayoutEntry*>(find_entry(std::as_const(state), tensor));
}

bool same_dim(const Dim& a, const Dim& b) {
    if (a.is_symbolic() != b.is_symbolic()) return false;
    return a.is_symbolic() ? a.expr() == b.expr() : a.traced_value() == b.traced_value();
}
bool same_formulas(const Shape& a, const Shape& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) if (!same_dim(a[i], b[i])) return false;
    return true;
}
bool any_symbolic(const Shape& s) {
    return std::any_of(s.begin(), s.end(), [](const Dim& d) { return d.is_symbolic(); });
}

}  // namespace

Layout constant_layout(const at::Tensor& tensor) {
    Layout layout;
    for (const auto s : tensor.sizes()) layout.sizes.emplace_back(s);
    for (const auto s : tensor.strides()) layout.strides.emplace_back(s);
    layout.offset = Dim(tensor.storage_offset());
    return layout;
}

namespace {

void collect_layouts(const PlanTrace::State& state, const c10::IValue& value, std::vector<Layout>& out) {
    const auto one = [&](const at::Tensor& t) {
        if (!t.defined()) { out.emplace_back(); return; }
        if (const auto* e = find_entry(state, t)) out.push_back(e->cell->layout);
        else out.push_back(constant_layout(t));
    };
    if (value.isTensor()) one(value.toTensor());
    else if (value.isTensorList()) for (const auto& t : value.toTensorVector()) one(t);
    else if (value.isList()) {
        for (const auto& item : value.toListRef())
            if (item.isTensor()) one(item.toTensor());
    }
}

void flatten_tensors(const c10::IValue& value, std::vector<at::Tensor>& out) {
    if (value.isTensor()) out.push_back(value.toTensor());
    else if (value.isTensorList()) for (const auto& t : value.toTensorVector()) out.push_back(t);
    else if (value.isList()) {
        for (const auto& item : value.toListRef())
            if (item.isTensor()) out.push_back(item.toTensor());
    }
}

std::string describe(const Shape& s) {
    std::string out = "[";
    for (std::size_t i = 0; i < s.size(); ++i) out += (i ? "," : "") + std::to_string(s[i].traced_value());
    return out + "]";
}

std::string describe(c10::IntArrayRef s) {
    std::string out = "[";
    for (std::size_t i = 0; i < s.size(); ++i) out += (i ? "," : "") + std::to_string(s[i]);
    return out + "]";
}

bool same_values(const Shape& s, c10::IntArrayRef v) {
    if (s.size() != v.size()) return false;
    for (std::size_t i = 0; i < s.size(); ++i) if (s[i].traced_value() != v[i]) return false;
    return true;
}

// `settled`: the caller's word that the layout's flags cannot differ between bindings (LayoutEntry). A layout
// of constants is settled whatever the caller says; so is the same tensor given the layout it already had
// settled (an in-place operator returning its own input).
void set_entry(PlanTrace::State& state, const at::Tensor& tensor, Layout layout, bool settled = false) {
    if (!tensor.defined()) return;
    auto* impl = tensor.unsafeGetTensorImpl();
    if (!settled) settled = !any_symbolic(layout.sizes) && !any_symbolic(layout.strides);
    std::shared_ptr<LayoutCell> cell;
    if (const auto* had = find_entry(std::as_const(state), tensor);
        had && same_formulas(had->cell->layout.sizes, layout.sizes) &&
        same_formulas(had->cell->layout.strides, layout.strides)) {
        // (the same tensor with the layout it had: what was settled of it stays, and what it is a view of)
        cell = had->cell;
        cell->settled = cell->settled || settled;
    } else {
        // (the layout the tensor had is no longer the tensor's: a view made from it keeps that cell, which
        // is now settled from its own record alone, never compared with what the tensor has become)
        if (had) had->cell->tensor.reset();
        cell = std::make_shared<LayoutCell>();
        cell->settled = settled;
    }
    cell->layout = std::move(layout);
    const c10::weak_intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl> ref(tensor.getIntrusivePtr());
    cell->tensor = ref;
    state.layouts.insert_or_assign(impl, LayoutEntry{ref, std::move(cell)});
    if (state.layouts.size() > 65536 && state.layouts.size() % 65536 == 0) {
        for (auto it = state.layouts.begin(); it != state.layouts.end();) {
            if (it->second.ref.expired()) it = state.layouts.erase(it);
            else ++it;
        }
    }
}

// Ties an explained allocation to its formula (R2's numeric check included).
void explain(PlanTrace::State& state, ExprPool& pool, std::uint32_t id, const Dim& bytes) {
    auto& a = state.allocations.at(id);
    const auto aligned = align_up(bytes, static_cast<std::int64_t>(state.bodies.at(a.body).alignment));
    if (aligned.traced_value() != a.asked) {
        state.fail("R2: allocation " + std::to_string(id) + " made by " + state.names.at(a.maker) + " asked " +
                   std::to_string(a.asked) + " bytes, its tensor's layout spans " +
                   std::to_string(aligned.traced_value()));
        return;
    }
    a.formula = aligned.is_symbolic() ? aligned.expr() : pool.constant(aligned.traced_value());
    a.span = bytes.is_symbolic() ? bytes.expr() : pool.constant(bytes.traced_value());
    a.span_bytes = bytes.traced_value();
    a.explained = true;
}

// A zero-byte allocation explained as a constant 0: one that holds nothing (a zero-byte workspace; the empty
// storage a Meta resize replaces, on_meta_storage_replaced).
void explain_zero(PlanTrace::State& state, ExprPool& pool, std::uint32_t id) {
    auto& a = state.allocations.at(id);
    a.formula = pool.constant(0);
    a.explained = true;
}

// The facts' comparisons at the trace's numbers, nothing recorded.
bool traced_holds(const Dim& a, Relation rel, const Dim& b) {
    const auto x = a.traced_value(), y = b.traced_value();
    switch (rel) {
        case Relation::EQ: return x == y;
        case Relation::NE: return x != y;
        case Relation::LT: return x < y;
        case Relation::LE: return x <= y;
        case Relation::GT: return x > y;
        case Relation::GE: return x >= y;
    }
    return false;
}

// Whether a fresh dense allocation's flags are the same at every binding. No size of it can be 1 (contiguity
// skips a dimension of size 1, so a size that is 1 at one binding and not at another changes the flags; S3
// makes a plain symbol never 1, which the analyzer proves); and its strides are the contiguous ones, or
// (a channels-last output, one laid out like a permuted input) every comparison its facts take is proven,
// decided here once. What is left is evaluated where it is used, like a view.
bool fresh_is_settled(PlanTrace& trace, const Layout& layout) {
    auto& pool = trace.pool();
    for (const auto& size : layout.sizes)
        if (size.is_symbolic() && pool.prove(Guard{size.expr(), pool.constant(1), Relation::NE}) != Truth::True)
            return false;
    if (same_formulas(layout.strides, contiguous_strides(layout.sizes))) return true;
    bool proven = true;
    const auto expr = [&](const Dim& d) { return d.is_symbolic() ? d.expr() : pool.constant(d.traced_value()); };
    (void)layout_facts(layout, [&](const Dim& a, Relation rel, const Dim& b) {
        const bool holds = traced_holds(a, rel, b);
        if (proven && (a.is_symbolic() || b.is_symbolic()) &&
            pool.prove(Guard{expr(a), expr(b), holds ? rel : negate(rel)}) != Truth::True)
            proven = false;
        return holds;
    });
    return proven;
}

LayoutFacts settle_layout(PlanTrace::State& state, const at::Tensor& tensor, LayoutCell& cell, std::string_view op,
                          const char* site);

bool settled_here(const PlanTrace::State& state, const LayoutCell& cell) {
    return cell.settled || cell.guarded_in == state.scope;
}

// The tensors a view was made from, each settled as the tensor itself is (LayoutCell::base). One that is gone
// is settled from its cell all the same: a decision on its flags may have been taken while it lived.
void settle_bases(PlanTrace::State& state, LayoutCell& cell, std::string_view op, const char* site) {
    if (cell.bases_settled || cell.bases_in == state.scope) return;
    bool permanent = true;
    for (auto* base = cell.base.get(); base; base = base->base.get()) {
        if (!settled_here(state, *base)) {
            // (a base that still lives is compared with LibTorch's flags; a dropped one has none to compare)
            at::Tensor live;
            if (base->tensor)
                if (auto impl = base->tensor->lock()) live = at::Tensor(std::move(impl));
            (void)settle_layout(state, live, *base, op, site);
        }
        permanent = permanent && base->settled;
        if (base->bases_settled) break;
    }
    cell.bases_settled = permanent;
    cell.bases_in = state.scope;
    // (settled for good: nothing of the chain is ever asked again, and it is let go)
    if (permanent) cell.base.reset();
}

void settle_chain(PlanTrace::State& state, const at::Tensor& tensor, LayoutCell& cell, std::string_view op,
                  const char* site) {
    if (!settled_here(state, cell)) (void)settle_layout(state, tensor, cell, op, site);
    settle_bases(state, cell, op, site);
}

// S9: the facts of every unsettled tensor among an operator's inputs, before it runs.
void settle_inputs(PlanTrace::State& state, const at::RecordFunction& function) {
    const auto one = [&](const at::Tensor& t) {
        if (!t.defined()) return;
        if (auto* entry = find_entry(state, t)) settle_chain(state, t, *entry->cell, function.name(), function.name());
    };
    for (const auto& value : function.inputs()) {
        if (value.isTensor()) one(value.toTensor());
        else if (value.isTensorList()) for (const auto& t : value.toTensorVector()) one(t);
        else if (value.isList()) {
            for (const auto& item : value.toListRef())
                if (item.isTensor()) one(item.toTensor());
        }
    }
}

std::unique_ptr<at::ObserverContext> on_begin(const at::RecordFunction& function) {
    auto state = recording_state;
    if (!state || !state->recording || state->in_rule) return nullptr;
    Frame frame;
    frame.name = state->name_id(function.name());
    const bool owned = std::any_of(state->frames.begin(), state->frames.end(),
                                   [](const Frame& f) { return f.kind == FrameKind::Owner || f.kind == FrameKind::Owned; });
    bool view = false;
    if (owned) {
        frame.kind = FrameKind::Owned;
    } else {
        switch (rule_kind(function.name())) {
            case RuleKind::View: view = frame.view = true; [[fallthrough]];
            case RuleKind::Ruled: frame.kind = FrameKind::Owner; break;
            case RuleKind::TransparentView: view = true; [[fallthrough]];
            case RuleKind::Transparent: frame.kind = FrameKind::Transparent; break;
            case RuleKind::Unknown:
                frame.unknown = true;
                frame.kind = FrameKind::Transparent;
                break;
        }
    }
    // (CPU work beside the trace, such as a scheduler's sigma table, never reaches the Meta allocator: an
    // operator is ruled, or its missing rule counted, only when it touches a Meta tensor)
    for (const auto& input : function.inputs()) frame.meta_input = frame.meta_input || any_meta(input);
    // S9: the outermost call that can read its inputs' layout flags (a ruled operator, or a composite whose
    // own body branches on them, as aten::layer_norm's inline contiguous() does) pins them first. A view
    // rule and a composite that only views read none; an operator nested in a ruled one is that rule's
    // business. Its guards are named for this operator.
    if (!owned && !view && frame.meta_input) {
        try {
            settle_inputs(*state, function);
        } catch (const std::exception& e) {
            state->fail(std::string("S9: the layout facts of ") + function.name() + "'s inputs: " + e.what());
        }
    }
    if (frame.kind == FrameKind::Owner) {
        const auto inputs = function.inputs();
        frame.inputs.assign(inputs.begin(), inputs.end());
        frame.input_layouts.resize(frame.inputs.size());
        for (std::size_t i = 0; i < frame.inputs.size(); ++i)
            collect_layouts(*state, frame.inputs[i], frame.input_layouts[i]);
    }
    state->push(EventKind::OpBegin, frame.name);
    state->frames.push_back(std::move(frame));
    return nullptr;
}

void end_operator(PlanTrace::State* state, const at::RecordFunction& function) {
    auto frame = std::move(state->frames.back());
    state->frames.pop_back();
    state->push(EventKind::OpEnd, frame.name);
    auto* trace = state->owner;
    bool touches_meta = frame.meta_input;
    for (const auto& output : function.outputs()) touches_meta = touches_meta || any_meta(output);
    if (frame.unknown && touches_meta)
        state->fail(std::string("operator ") + function.name() + " has no shape rule");
    if (frame.kind == FrameKind::Owner && trace && touches_meta) {
        RuleCall call(function.name(), *trace, std::move(frame.inputs), std::move(frame.input_layouts));
        call.record = &function;
        const auto outputs = function.outputs();
        call.outputs.assign(outputs.begin(), outputs.end());
        for (const auto& v : call.outputs) flatten_tensors(v, call.output_list);
        const auto& tensors = call.output_list;
        bool ruled = true;
        state->in_rule = true;
        try {
            apply_rule(call);
        } catch (const RuleUnsupported& e) {
            state->fail(std::string("rule for ") + function.name() + ": " + e.what());
            ruled = false;
        } catch (const std::exception& e) {
            state->fail(std::string("rule for ") + function.name() + " threw: " + e.what());
            ruled = false;
        }
        state->in_rule = false;
        if (ruled && call.result.size() != tensors.size()) {
            state->fail(std::string("rule for ") + function.name() + " gave " + std::to_string(call.result.size()) +
                        " layouts for " + std::to_string(tensors.size()) + " outputs");
            ruled = false;
        }
        for (std::size_t j = 0; j < tensors.size(); ++j) {
            const auto& t = tensors[j];
            if (!t.defined()) continue;
            Layout layout = ruled ? call.result[j] : constant_layout(t);
            if (ruled) {
                // A dimension of constant size 1 is never stepped: its stride is whatever LibTorch chose
                // (empty_like keeps the input's there). Where the rule's differs, LibTorch's number is taken
                // into the layout (operator geometries read layout strides and must see the real tensor's);
                // where it agrees, the rule's formula stays, so a stride that follows the sizes keeps doing so.
                if (layout.sizes.size() == static_cast<std::size_t>(t.dim()) && layout.strides.size() == layout.sizes.size())
                    for (std::size_t k = 0; k < layout.sizes.size(); ++k) {
                        const auto real = t.stride(static_cast<std::int64_t>(k));
                        if (!layout.sizes[k].is_symbolic() && layout.sizes[k].traced_value() == 1 &&
                            layout.strides[k].traced_value() != real)
                            layout.strides[k] = Dim(real);
                    }
                // R1: the rule's layout at the trace's numbers is what LibTorch produced.
                if (!same_values(layout.sizes, t.sizes()) || !same_values(layout.strides, t.strides()) ||
                    layout.offset.traced_value() != t.storage_offset()) {
                    state->fail(std::string("R1: ") + function.name() + " output " + std::to_string(j) +
                                ": rule gives sizes " + describe(layout.sizes) + " strides " +
                                describe(layout.strides) + " offset " +
                                std::to_string(layout.offset.traced_value()) + ", LibTorch " + describe(t.sizes()) +
                                " " + describe(t.strides()) + " " + std::to_string(t.storage_offset()));
                    layout = constant_layout(t);
                }
            }
            // Attribution: the storage this output owns, when it was made inside this operator. Its layout
            // must span the whole storage (a fresh output does; an operator returning only a view of a
            // fresh allocation fails R2 here: no template, never a wrong one).
            // (S9: a view or an alias of storage that was there is unsettled; a fresh dense output is
            // settled unless one of its sizes can be 1)
            bool settled = false, made_here = false;
            if (const auto id = detail::traced_allocation_id(t)) {
                const auto it = std::find(frame.pending.begin(), frame.pending.end(), *id);
                if (it != frame.pending.end()) {
                    made_here = true;
                    const auto spanned = storage_bytes(layout, t.element_size());
                    if (spanned.traced_value() == static_cast<std::int64_t>(t.storage().nbytes())) {
                        explain(*state, trace->pool(), *id, spanned);
                        settled = fresh_is_settled(*trace, layout);
                    } else {
                        state->fail(std::string("R2: ") + function.name() + " output " + std::to_string(j) +
                                    " owns " + std::to_string(t.storage().nbytes()) +
                                    " storage bytes, its layout spans " + std::to_string(spanned.traced_value()));
                    }
                    frame.pending.erase(it);
                }
            }
            set_entry(*state, t, std::move(layout), settled);
            // (a view rule's output: a view of the rule's first input, LayoutCell::base. Not a copy a view
            // rule made, reshape's of a layout it cannot view, whichever operator inside it allocated: that
            // is other storage, and reads nothing of the input later. And no base that has nothing left to
            // ask: one settled for good, with its own bases.)
            if (frame.view && !made_here && !call.inputs.empty() && call.inputs[0].isTensor()) {
                const auto& source = call.inputs[0].toTensor();
                const auto* from = source.defined() && source.unsafeGetTensorImpl() != t.unsafeGetTensorImpl() &&
                                           source.has_storage() && t.has_storage() && t.is_alias_of(source)
                                       ? find_entry(std::as_const(*state), source) : nullptr;
                if (from && from->cell->settled && from->cell->bases_settled) from = nullptr;
                auto* made = from ? find_entry(*state, t) : nullptr;
                // (never a cell among its own bases: a view rule returning a tensor its input is a view of)
                bool loops = false;
                if (made)
                    for (const auto* c = from->cell.get(); c && !loops; c = c->base.get()) loops = c == made->cell.get();
                if (made && !loops) {
                    made->cell->base = from->cell;
                    made->cell->bases_settled = false;
                    made->cell->bases_in = 0;
                }
            }
        }
    }
    // What this operator did not explain goes to the operator enclosing it (Q-A: a temporary an inner call
    // makes is returned by the composite around it), or fails R2 at the outermost level.
    for (const auto id : frame.pending) {
        if (state->allocations.at(id).explained) continue;
        if (!state->frames.empty()) state->frames.back().pending.push_back(id);
        else state->fail("R2: allocation " + std::to_string(id) + " (" + std::to_string(state->allocations[id].asked) +
                         " bytes) made by " + state->names.at(state->allocations[id].maker) + " inside " +
                         std::string(function.name()) + " is no output's storage");
    }
    if (state->frames.empty()) clear_stash();   // a stash serves the outermost operator it was made for
}

// The end callback runs in RecordFunction's destructor: nothing may escape it.
void on_end(const at::RecordFunction& function, at::ObserverContext*) {
    auto state = recording_state;
    if (!state || !state->recording || state->in_rule || state->frames.empty()) return;
    try {
        end_operator(state.get(), function);
    } catch (const std::exception& e) {
        state->in_rule = false;
        try { state->fail(std::string("plan: ending ") + function.name() + " threw: " + e.what()); } catch (...) {}
        state->recording = false;
    } catch (...) {
        state->in_rule = false;
        state->recording = false;
    }
}

}  // namespace

PlanTrace::PlanTrace(std::string label, std::size_t alignment, bool graph_pool)
    : state_(std::make_shared<State>()) {
    if (recording_state) throw std::logic_error("plan: a PlanTrace is already recording on this thread");
    static std::atomic<std::uint64_t> serials{0};
    serial_ = ++serials;
    state_->owner = this;
    state_->alignment = alignment;
    state_->label = std::move(label);
    // (everything that can throw first; the thread's state is set only once nothing can)
    auto meta = std::make_unique<MetaAllocationTraceScope>(alignment, graph_pool);
    state_->body(meta->serial(), alignment, graph_pool);   // body 0
    auto callback = at::RecordFunctionCallback(on_begin, on_end)
                        .scopes({at::RecordScope::FUNCTION})
                        .needsInputs(true)
                        .needsOutputs(true);
    context_scope_ = std::make_unique<ExprContextScope>(this);
    try {
        observer_ = at::addThreadLocalCallback(std::move(callback));
    } catch (...) {
        context_scope_.reset();
        throw;
    }
    meta_ = std::move(meta);
    observing_ = true;
    previous_ = active_trace;
    active_trace = this;
    recording_state = state_;
}

void PlanTrace::finish() {
    if (finished_) return;
    finished_ = true;
    if (observing_) {
        at::removeCallback(observer_);
        observing_ = false;
    }
    for (const auto id : state_->loose)
        if (!state_->allocations.at(id).explained)
            state_->fail("R2: allocation " + std::to_string(id) + " made outside every operator");
    if (!state_->frames.empty()) state_->fail("plan: the trace ended inside an operator");
    if (!state_->open_uses.empty()) state_->fail("plan: the trace ended inside an operator use");
    if (state_->foreign_free.load()) state_->fail("plan: a traced tensor was freed on another thread");
    state_->recording = false;
    if (recording_state == state_) recording_state.reset();
    clear_stash();
}

PlanTrace::~PlanTrace() {
    finish();
    meta_.reset();
    context_scope_.reset();
    active_trace = previous_;
    state_->owner = nullptr;
}

PlanTrace* PlanTrace::active() noexcept { return active_trace; }

Dim PlanTrace::declare(SymbolInfo info, std::int64_t value) {
    if (value < info.lo || value > info.hi || floor_mod(value, std::max<std::int64_t>(1, info.modulus)) !=
                                                  floor_mod(info.residue, std::max<std::int64_t>(1, info.modulus)))
        throw std::invalid_argument("plan: symbol " + info.name + " = " + std::to_string(value) +
                                    " violates its declared facts");
    const auto index = pool_.add_symbol(std::move(info));
    state_->symbol_values.push_back(value);
    return Dim::symbolic(value, pool_.symbol(index));
}

void PlanTrace::bind_input(const at::Tensor& tensor, Layout layout) {
    if (!same_values(layout.sizes, tensor.sizes()) || !same_values(layout.strides, tensor.strides()) ||
        layout.offset.traced_value() != tensor.storage_offset())
        throw std::invalid_argument("plan: an input's declared layout does not match the tensor (" +
                                    describe(layout.sizes) + " against " + describe(tensor.sizes()) + ")");
    set_entry(*state_, tensor, std::move(layout));
}

Layout PlanTrace::layout_of(const at::Tensor& tensor) const {
    if (const auto* e = find_entry(*state_, tensor)) return e->cell->layout;
    return constant_layout(tensor);
}

bool PlanTrace::has_layout(const at::Tensor& tensor) const { return find_entry(*state_, tensor) != nullptr; }

void PlanTrace::set_layout(const at::Tensor& tensor, Layout layout) { set_entry(*state_, tensor, std::move(layout)); }

bool PlanTrace::resync_rebound(const at::Tensor& tensor) {
    const auto* entry = find_entry(*state_, tensor);
    if (!entry) return false;
    const auto& layout = entry->cell->layout;
    if (same_values(layout.sizes, tensor.sizes()) && same_values(layout.strides, tensor.strides()) &&
        layout.offset.traced_value() == tensor.storage_offset())
        return false;
    // (a rebind may change the sizes as well -- an fp8 shell's weight bound to [0], an expansion's fp8 storage
    //  emptied: the tensor's new self, a constant; only an entry in symbols, a stage tensor's, cannot be one)
    if (any_symbolic(layout.sizes) || any_symbolic(layout.strides) || layout.offset.is_symbolic()) {
        fail("plan: a tensor with a symbolic layout (" + describe(layout.sizes) + ") was rebound beside the trace");
        return false;
    }
    set_entry(*state_, tensor, constant_layout(tensor));
    return true;
}

void PlanTrace::explain_internal(const at::Tensor& tensor, Layout layout) {
    if (recording_state != state_) return;   // (paused: the temporary is not this trace's)
    if (!same_values(layout.sizes, tensor.sizes()) || !same_values(layout.strides, tensor.strides()))
        return fail("plan: an internal temporary's declared layout is not the tensor's");
    if (const auto id = detail::traced_allocation_id(tensor)) {
        const auto spanned = storage_bytes(layout, tensor.element_size());
        if (spanned.traced_value() != static_cast<std::int64_t>(tensor.storage().nbytes()))
            return fail("R2: an internal temporary's layout does not span its storage");
        explain(*state_, pool_, *id, spanned);
        const bool settled = fresh_is_settled(*this, layout);
        set_entry(*state_, tensor, std::move(layout), settled);
        return;
    }
    set_entry(*state_, tensor, std::move(layout));
}

std::uint32_t PlanTrace::begin_use(std::string kind, Shape geometry, std::vector<std::int64_t> flags,
                                   const void* plan) {
    const auto id = static_cast<std::uint32_t>(state_->uses.size());
    state_->uses.push_back(OperatorUse{std::move(kind), std::move(geometry), std::move(flags), {}, plan});
    state_->open_uses.push_back(id);
    state_->push(EventKind::UseBegin, id);
    return id;
}

void PlanTrace::end_use(std::uint32_t use) {
    if (state_->open_uses.empty() || state_->open_uses.back() != use) {
        state_->fail("plan: operator uses ended out of order");
        return;
    }
    state_->open_uses.pop_back();
    state_->push(EventKind::UseEnd, use);
}

void PlanTrace::note_use_totals(std::uint32_t use, std::uint64_t invocations, double compute_operations,
                                std::int64_t choice, std::size_t funding, bool funding_is_peak, bool once) {
    auto& u = state_->uses.at(use);
    u.once = once;
    u.invocations += invocations;
    u.compute_operations += compute_operations;
    u.choice = choice;
    u.funding = funding;
    u.funding_is_peak = funding_is_peak;
}

void PlanTrace::note_workspace(const at::Tensor& workspace) {
    const auto id = detail::traced_allocation_id(workspace);
    if (!id) return;   // made while the trace was paused
    note_workspace(*id);
}

void PlanTrace::note_input(const at::Tensor& input, bool prepared) {
    if (const auto id = detail::traced_allocation_id(input)) {
        auto& a = state_->allocations.at(*id);
        a.input = true;
        a.prepared = prepared;
    }
}

void PlanTrace::note_workspace(std::uint32_t id) {
    auto& a = state_->allocations.at(id);
    // A zero-byte workspace is a workspace of the use like any other (E30): the operator's list keeps its
    // place, so a buffer that is empty at one geometry and not at another (the NVFP4 GEMM's, Flash's split-KV
    // accumulators) is one site whose bytes the evaluation reads, not a different list. Outside a use it holds
    // nothing and is explained as a constant 0.
    if (a.asked == 0 && state_->open_uses.empty()) {
        explain_zero(*state_, pool_, id);
        return;
    }
    if (state_->open_uses.empty()) {
        state_->fail("plan: a library workspace made outside an operator use (" + std::to_string(a.asked) + " bytes)");
        return;
    }
    const auto use = state_->open_uses.back();
    a.use = static_cast<std::int32_t>(use);
    a.explained = true;
    a.formula = pool_.atom(AtomRef{AtomKind::Workspace, use,
                                   static_cast<std::uint32_t>(state_->uses[use].workspaces.size())});
    state_->uses[use].workspaces.push_back(id);
}

std::uint32_t PlanTrace::begin_repeat(std::string name, const Dim& count) {
    const auto id = static_cast<std::uint32_t>(state_->repeats.size());
    RepeatRecord r;
    r.name = std::move(name);
    r.count = count.is_symbolic() ? count.expr() : pool_.constant(count.traced_value());
    r.count_value = count.traced_value();
    r.begin = static_cast<std::uint32_t>(state_->events.size());
    state_->repeats.push_back(std::move(r));
    state_->push(EventKind::RepeatBegin, id);
    ++state_->scope;
    return id;
}

void PlanTrace::end_pass(std::uint32_t repeat) {
    state_->repeats.at(repeat).pass_ends.push_back(static_cast<std::uint32_t>(state_->events.size()));
    state_->push(EventKind::PassEnd, repeat);
    ++state_->scope;
}

void PlanTrace::skip_passes(std::uint32_t repeat, std::int64_t passes,
                            const std::unordered_map<const void*, SkippedUseWork>& work, std::size_t nonzero) {
    if (passes <= 0) return;
    state_->repeats.at(repeat).skipped += passes;
    const auto times = static_cast<std::uint64_t>(passes);
    for (const auto& [plan, each] : work) {
        auto& total = state_->skipped_work[plan];
        total.invocations += each.invocations * times;
        total.compute_operations += each.compute_operations * static_cast<double>(passes);
        total.once_invocations += each.once_invocations * times;
        total.once_compute_operations += each.once_compute_operations * static_cast<double>(passes);
    }
    state_->skipped_nonzero += nonzero * static_cast<std::size_t>(passes);
}

void PlanTrace::end_repeat(std::uint32_t repeat) {
    auto& r = state_->repeats.at(repeat);
    r.end = static_cast<std::uint32_t>(state_->events.size());
    if (static_cast<std::int64_t>(r.pass_ends.size()) + r.skipped != r.count_value)
        state_->fail("plan: repeat " + r.name + " ran " + std::to_string(r.pass_ends.size()) + " passes and skipped " +
                     std::to_string(r.skipped) + ", its count is " + std::to_string(r.count_value));
    state_->push(EventKind::RepeatEnd, repeat);
    ++state_->scope;
}

std::uint32_t PlanTrace::begin_region(std::string name) {
    const auto id = static_cast<std::uint32_t>(state_->regions.size());
    state_->regions.push_back(RegionRecord{std::move(name), static_cast<std::uint32_t>(state_->events.size()), 0});
    state_->push(EventKind::RegionBegin, id);
    return id;
}

void PlanTrace::end_region(std::uint32_t region) {
    state_->regions.at(region).end = static_cast<std::uint32_t>(state_->events.size());
    state_->push(EventKind::RegionEnd, region);
}

namespace {
// The module holding a code address and the address in the module's own ELF terms, when it is known: the
// address less the module's load bias (link_map::l_addr: 0 for a non-PIE executable, the base for a PIE or a
// shared object), which is what addr2line reads. Not less dladdr's dli_fbase: that is where the first segment
// was mapped, 0x400000 for foxburrowd (an EXEC at 0x400000), so every printed site was 0x400000 short.
struct ModuleOffset { const char* module; std::uint64_t offset; };
std::optional<ModuleOffset> module_offset(const void* site) {
    Dl_info info{};
    link_map* map = nullptr;
    if (!site || !dladdr1(site, &info, reinterpret_cast<void**>(&map), RTLD_DL_LINKMAP) || !map || !info.dli_fname)
        return std::nullopt;
    return ModuleOffset{info.dli_fname, static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(site) -
                                                                   static_cast<std::uintptr_t>(map->l_addr))};
}

// A code address as a number stable across runs of one build (§8 keeps templates per build hash): the
// module's path hashed with the offset into it. Addresses are ASLR-placed; offsets are not. Remembered per
// thread (a guard's site is one of a few thousand code addresses, in modules never unloaded): dladdr walks
// the link maps on every call, and a trace records thousands of guards (3.2% of a burrow's CPU in _dl_addr,
// glucose 12-17).
std::uint64_t stable_site(const void* site) {
    thread_local std::unordered_map<const void*, std::uint64_t> known;
    if (const auto found = known.find(site); found != known.end()) return found->second;
    std::uint64_t stable = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(site));
    if (const auto where = module_offset(site))
        stable = std::hash<std::string_view>{}(where->module) * 0x100000001b3ULL ^ where->offset;
    known.emplace(site, stable);
    return stable;
}
}  // namespace

std::string code_location(const void* site) {
    const auto where = module_offset(site);
    if (!where) return {};
    const std::string_view path = where->module;
    const auto slash = path.rfind('/');
    return fmt::format("{}+{:#x}", slash == std::string_view::npos ? path : path.substr(slash + 1), where->offset);
}

namespace {
// The operator whose shape rule is comparing (RuleCall::require / decide), for the guards it records.
thread_local std::string_view asking_rule;
// Whether that rule is asking a precondition (RuleCall::require) rather than deciding (GuardRecord::precondition).
thread_local bool asking_precondition = false;
struct AskingRule {
    std::string_view previous;
    bool previous_precondition;
    AskingRule(std::string_view op, bool precondition) : previous(asking_rule), previous_precondition(asking_precondition) {
        asking_rule = op;
        asking_precondition = precondition;
    }
    ~AskingRule() {
        asking_rule = previous;
        asking_precondition = previous_precondition;
    }
};

// S9: the tensor's layout flags from its layout's formulas (plan_rules layout_facts), every comparison a
// guard named for `op`, the operator or query about to read them; checked against the flags LibTorch
// holds for the tensor (R1: a difference fails the trace, so no template is made from a wrong port).
// `tensor` undefined: a view's base that is gone (settle_bases); the comparison with LibTorch is then left out.
LayoutFacts settle_layout(PlanTrace::State& state, const at::Tensor& tensor, LayoutCell& cell, std::string_view op,
                          const char* site) {
    LayoutFacts facts;
    const auto guards_before = state.guards.size();
    {
        const AskingRule asking(op, false);
        facts = layout_facts(cell.layout, [&](const Dim& a, Relation rel, const Dim& b) { return compare(a, b, rel, site); });
    }
    if (tensor.defined()) {
        const auto* impl = tensor.unsafeGetTensorImpl();
        const auto differs = [&](const char* fact, bool ours, bool libtorch) {
            if (ours == libtorch) return false;
            state.fail("R1: layout facts of " + std::string(op) + "'s input (sizes " + describe(tensor.sizes()) +
                       " strides " + describe(tensor.strides()) + ") differ from LibTorch's: " + fact + " rule " +
                       (ours ? "true" : "false") + " LibTorch " + (libtorch ? "true" : "false"));
            return true;
        };
        // (each fact LibTorch caches; the first difference is the one reported)
        (void)(differs("contiguous", facts.contiguous, tensor.is_contiguous()) ||
               differs("channels-last contiguous", facts.channels_last_contiguous,
                       tensor.is_contiguous(c10::MemoryFormat::ChannelsLast)) ||
               differs("channels-last-3d contiguous", facts.channels_last_3d_contiguous,
                       tensor.is_contiguous(c10::MemoryFormat::ChannelsLast3d)) ||
               differs("strides like channels-last", facts.channels_last, impl->is_strides_like_channels_last()) ||
               differs("strides like channels-last-3d", facts.channels_last_3d, impl->is_strides_like_channels_last_3d()) ||
               differs("non-overlapping and dense", facts.non_overlapping_and_dense, tensor.is_non_overlapping_and_dense()));
    }
    // (every comparison proven: the facts of every binding. Otherwise they are this scope's guards'.)
    if (state.guards.size() == guards_before) cell.settled = true;
    else cell.guarded_in = state.scope;
    return facts;
}

}  // namespace

std::optional<LayoutFacts> PlanTrace::use_layout_facts(const at::Tensor& tensor, const char* query) {
    if (recording_state != state_ || !state_->recording || !tensor.defined()) return std::nullopt;
    auto* entry = find_entry(*state_, tensor);
    if (!entry) return std::nullopt;   // (a tensor no trace explains: constants, its own flags)
    // (asked again in the scope it was settled in: the same answer, and its guards are already there)
    auto& cell = *entry->cell;
    const auto facts = settled_here(*state_, cell) ? layout_facts(cell.layout, traced_holds)
                                                   : settle_layout(*state_, tensor, cell, query, query);
    settle_bases(*state_, cell, query, query);
    return facts;
}

void PlanTrace::settle_output(const at::Tensor& tensor) {
    if (recording_state != state_ || !state_->recording || !tensor.defined()) return;
    if (auto* entry = find_entry(*state_, tensor))
        settle_chain(*state_, tensor, *entry->cell, "a stage output", "a stage output");
}

void PlanTrace::record_guard(const Guard& guard, const void* site) {
    if (!state_->recording) return;
    const auto id = static_cast<std::uint32_t>(state_->guards.size());
    std::string_view rule;
    if (!asking_rule.empty()) {
        // (looked up before inserting: a guard inside a rule is common, a new rule name rare)
        auto it = state_->rule_names.find(asking_rule);
        if (it == state_->rule_names.end()) it = state_->rule_names.emplace(asking_rule).first;
        rule = *it;
    }
    state_->guards.push_back(GuardRecord{guard, stable_site(site), static_cast<std::uint32_t>(state_->events.size()), site,
                                         rule, !asking_rule.empty() && asking_precondition});
    state_->push(EventKind::Guard, id);
}

const std::string& PlanTrace::failure() const noexcept { return state_->failure; }
bool PlanTrace::failed_by_design() const noexcept { return state_->by_design; }
void PlanTrace::fail(const std::string& why, bool by_design) { state_->fail(why, by_design); }
const std::vector<TraceEvent>& PlanTrace::events() const noexcept { return state_->events; }
const std::vector<TraceAllocation>& PlanTrace::allocations() const noexcept { return state_->allocations; }
const std::vector<OperatorUse>& PlanTrace::uses() const noexcept { return state_->uses; }
const std::vector<GuardRecord>& PlanTrace::guards() const noexcept { return state_->guards; }
const std::vector<RepeatRecord>& PlanTrace::repeats() const noexcept { return state_->repeats; }
const std::vector<RegionRecord>& PlanTrace::regions() const noexcept { return state_->regions; }
const std::unordered_map<const void*, SkippedUseWork>& PlanTrace::skipped_use_work() const noexcept {
    return state_->skipped_work;
}
std::size_t PlanTrace::skipped_nonzero() const noexcept { return state_->skipped_nonzero; }
const std::vector<std::string>& PlanTrace::names() const noexcept { return state_->names; }
const std::vector<TraceBody>& PlanTrace::bodies() const noexcept { return state_->bodies; }
std::uint32_t PlanTrace::body_of(const MetaAllocationTraceScope& scope) {
    // (a scope that has allocated nothing yet is registered with its own settings: it may allocate later)
    const auto it = state_->body_ids.find(scope.serial());
    if (it != state_->body_ids.end()) return it->second;
    return state_->body(scope.serial(), scope.alignment(), scope.graph_pool());
}
std::uint32_t PlanTrace::body_of_serial(std::uint64_t serial, std::size_t alignment, bool capture) {
    return state_->body(serial, alignment, capture);
}
const std::vector<std::int64_t>& PlanTrace::symbol_values() const noexcept { return state_->symbol_values; }
std::size_t PlanTrace::peak_bytes() const noexcept { return meta_ ? meta_->peak_bytes() : 0; }
std::size_t PlanTrace::pool_bytes() const noexcept { return meta_ ? meta_->graph_pool_bytes() : 0; }
std::size_t PlanTrace::live_bytes() const noexcept { return meta_ ? meta_->live_bytes() : 0; }
const std::string& PlanTrace::label() const noexcept { return state_->label; }

namespace detail {

AllocationLink on_meta_allocate(std::size_t asked, std::uint64_t body_serial, std::size_t alignment, bool capture) {
    AllocationLink link;
    auto state = recording_state;
    if (!state || !state->recording || state->in_rule) return link;
    const auto id = static_cast<std::uint32_t>(state->allocations.size());
    TraceAllocation a;
    a.asked = static_cast<std::int64_t>(asked);
    a.body = state->body(body_serial, alignment, capture);
    a.maker = state->frames.empty() ? state->name_id("<none>") : state->frames.back().name;
    state->allocations.push_back(a);
    state->push(EventKind::Alloc, id);
    if (state->frames.empty()) state->loose.push_back(id);
    else state->frames.back().pending.push_back(id);
    link.state = state;
    link.id = id;
    link.linked = true;
    return link;
}

AllocationLink on_planned_allocate(const Dim& aligned, const Dim& span, std::uint64_t body_serial,
                                   std::size_t alignment, bool capture) {
    AllocationLink link;
    auto state = recording_state;
    if (!state || !state->recording || state->in_rule || !state->owner) return link;
    const auto id = static_cast<std::uint32_t>(state->allocations.size());
    TraceAllocation a;
    a.asked = aligned.traced_value();
    a.body = state->body(body_serial, alignment, capture);
    a.maker = state->name_id("<planned>");
    // (its size is the plan's own formula: explained as made, never by an operator's output)
    a.formula = aligned.is_symbolic() ? aligned.expr() : state->owner->pool().constant(aligned.traced_value());
    // (and its span, the tensor's bytes before the alignment: what its storage holds, as explain() gives an
    //  operator's output -- a published output of it is said exactly, E63)
    a.span = span.is_symbolic() ? span.expr() : state->owner->pool().constant(span.traced_value());
    a.span_bytes = span.traced_value();
    a.explained = true;
    state->allocations.push_back(a);
    state->push(EventKind::Alloc, id);
    link.state = state;
    link.id = id;
    link.linked = true;
    return link;
}

bool is_current(const std::shared_ptr<PlanTrace::State>& state) noexcept {
    return state && state == recording_state && state->recording;
}

void on_meta_storage_replaced(const at::Tensor& tensor) {
    auto state = recording_state;
    if (!state || !state->recording || !state->owner) return;
    const auto id = traced_allocation_id(tensor);
    if (!id) return;
    if (state->allocations.at(*id).asked == 0 && !state->allocations.at(*id).explained)
        explain_zero(*state, state->owner->pool(), *id);
}

void on_meta_free(const AllocationLink& link) noexcept {
    if (!link.linked) return;
    const auto state = link.state.lock();
    if (!state || !state->recording) return;
    if (std::this_thread::get_id() != state->thread) {   // (the trace's lists are its own thread's)
        state->foreign_free.store(true);
        return;
    }
    try {
        state->allocations.at(link.id).freed = true;
        state->push(EventKind::Free, link.id);
    } catch (...) {
        state->recording = false;   // (out of memory recording a free: the trace is abandoned)
        if (state->failure.empty()) state->failure = "plan: recording a free failed";
    }
}

}  // namespace detail

// ---------------------------------------------------------------------------------------------------------
// RuleCall helpers (the rules themselves are in plan_rules.cpp)

RuleCall::RuleCall(std::string_view op_name, PlanTrace& owner, std::vector<c10::IValue> in,
                   std::vector<std::vector<Layout>> layouts)
    : op(op_name), trace(owner), inputs(std::move(in)), input_layouts(std::move(layouts)) {}

bool RuleCall::is_tensor(std::size_t i) const { return i < inputs.size() && inputs[i].isTensor(); }

const at::Tensor& RuleCall::tensor(std::size_t i) const {
    if (!is_tensor(i)) throw RuleUnsupported("argument " + std::to_string(i) + " is not a tensor");
    return inputs[i].toTensor();
}

const Layout& RuleCall::layout(std::size_t i, std::size_t k) const {
    if (i >= input_layouts.size() || k >= input_layouts[i].size())
        throw RuleUnsupported("argument " + std::to_string(i) + " has no layout " + std::to_string(k));
    return input_layouts[i][k];
}

bool RuleCall::has_integer(std::size_t i) const { return i < inputs.size() && inputs[i].isInt(); }

std::int64_t RuleCall::integer(std::size_t i) const {
    if (!has_integer(i)) throw RuleUnsupported("argument " + std::to_string(i) + " is not an integer");
    return inputs[i].toInt();
}

std::vector<std::int64_t> RuleCall::integers(std::size_t i) const {
    if (i >= inputs.size()) throw RuleUnsupported("argument " + std::to_string(i) + " is missing");
    const auto& v = inputs[i];
    if (v.isIntList()) return v.toIntVector();
    if (v.isInt()) return {v.toInt()};
    if (v.isList()) {
        std::vector<std::int64_t> out;
        for (const auto& item : v.toListRef()) {
            if (item.isInt()) out.push_back(item.toInt());
            else if (item.isSymInt()) out.push_back(item.toSymInt().expect_int());
            else throw RuleUnsupported("argument " + std::to_string(i) + " is not an integer list");
        }
        return out;
    }
    throw RuleUnsupported("argument " + std::to_string(i) + " is not an integer list");
}

// A stash is matched by its operator and its values. When another argument of the call has the same values,
// which of them the wrapper meant cannot be told: the trace makes no template rather than guess.
Shape RuleCall::shape_argument(std::size_t i) {
    const auto values = integers(i);
    // (a stash naming this argument is this argument's: no other argument's values matter)
    for (auto it = stashed_shapes.begin(); it != stashed_shapes.end(); ++it) {
        if (it->op != op || it->position != static_cast<int>(i)) continue;
        if (!same_values(it->shape, values))
            throw RuleUnsupported("the shape stashed for argument " + std::to_string(i) + " is not its value");
        Shape s = std::move(it->shape);
        stashed_shapes.erase(it);
        return s;
    }
    for (auto it = stashed_shapes.begin(); it != stashed_shapes.end(); ++it) {
        if (it->op != op || it->position >= 0 || !same_values(it->shape, values)) continue;
        for (std::size_t j = 0; j < inputs.size(); ++j) {
            if (j == i || !(inputs[j].isIntList() || inputs[j].isList())) continue;
            if (inputs[j].isIntList() && inputs[j].toIntVector() == values)
                throw RuleUnsupported("two shape arguments with the values of one stashed shape");
        }
        Shape s = std::move(it->shape);
        stashed_shapes.erase(it);
        return s;
    }
    return constant_shape(values);
}

Dim RuleCall::dim_argument(std::size_t i) {
    const auto value = integer(i);
    // (a stash naming this argument is this argument's: no other argument's value matters)
    for (auto it = stashed_dims.begin(); it != stashed_dims.end(); ++it) {
        if (it->op != op || it->position != static_cast<int>(i)) continue;
        if (it->dim.traced_value() != value)
            throw RuleUnsupported("the size stashed for argument " + std::to_string(i) + " is not its value");
        for (auto other = std::next(it); other != stashed_dims.end(); ++other)
            if (other->op == op && other->position == it->position)
                throw RuleUnsupported("two sizes stashed for argument " + std::to_string(i));
        Dim d = it->dim;
        stashed_dims.erase(it);
        return d;
    }
    for (auto it = stashed_dims.begin(); it != stashed_dims.end(); ++it) {
        if (it->op != op || it->position >= 0 || it->dim.traced_value() != value) continue;
        for (std::size_t j = 0; j < inputs.size(); ++j)
            if (j != i && inputs[j].isInt() && inputs[j].toInt() == value && !enum_argument(j))
                throw RuleUnsupported("two integer arguments with the value of one stashed size");
        for (auto other = std::next(it); other != stashed_dims.end(); ++other)
            if (other->op == op && other->position < 0 && other->dim.traced_value() == value &&
                other->dim.expr() != it->dim.expr())
                throw RuleUnsupported("two stashed sizes with one value");
        Dim d = it->dim;
        stashed_dims.erase(it);
        return d;
    }
    return Dim(value);
}

bool RuleCall::enum_argument(std::size_t i) const {
    if (!enum_arguments_) {
        auto& mask = enum_arguments_.emplace();
        const auto schema = record ? record->operator_schema() : std::nullopt;
        // (a call recorded with hand-built inputs under an operator's name may not line up with its schema: then
        // no argument is taken for an enum, the conservative answer)
        if (schema && schema->arguments().size() == inputs.size()) {
            mask.assign(inputs.size(), false);
            for (std::size_t k = 0; k < inputs.size(); ++k) {
                auto type = schema->arguments()[k].real_type();   // (type() is the boxed form: an enum is int)
                if (const auto optional = type->cast<c10::OptionalType>()) type = optional->getElementType();
                const auto kind = type->kind();
                mask[k] = kind == c10::TypeKind::ScalarTypeType || kind == c10::TypeKind::LayoutType
                    || kind == c10::TypeKind::MemoryFormatType;
            }
        }
    }
    return i < enum_arguments_->size() && (*enum_arguments_)[i];
}

const std::vector<at::Tensor>& RuleCall::output_tensors() const { return output_list; }

void RuleCall::require(const Dim& a, Relation rel, const Dim& b, const char* why) {
    const AskingRule asking(op, true);
    if (!compare(a, b, rel, op.data()))
        throw RuleUnsupported(std::string(why) + ": " + std::to_string(a.traced_value()) + " " + relation_name(rel) +
                              " " + std::to_string(b.traced_value()) + " does not hold");
}

bool RuleCall::decide(const Dim& a, Relation rel, const Dim& b) {
    const AskingRule asking(op, false);
    return compare(a, b, rel, op.data());
}

PlanTracePause::PlanTracePause() : previous_(std::move(recording_state)) { recording_state.reset(); }
PlanTracePause::~PlanTracePause() { recording_state = std::move(previous_); }

void stash_shape(std::string_view op, const Shape& shape, int position) {
    if (!recording_state) return;
    bool symbolic = false;
    for (const auto& d : shape) symbolic = symbolic || d.is_symbolic();
    if (!symbolic) return;
    stashed_shapes.push_back({std::string(op), shape, position});
}

void stash_dim(std::string_view op, const Dim& dim, int position) {
    if (!recording_state || !dim.is_symbolic()) return;
    stashed_dims.push_back({std::string(op), dim, position});
}

void clear_stash() noexcept {
    stashed_shapes.clear();
    stashed_dims.clear();
}

}  // namespace foxburrow::plan
