#include "foxburrow/plan_trace.hpp"

#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/plan_rules.hpp"

#include <ATen/ATen.h>
#include <ATen/record_function.h>
#include <c10/core/TensorImpl.h>
#include <c10/util/intrusive_ptr.h>

#include <spdlog/spdlog.h>

#include <algorithm>
#include <stdexcept>
#include <unordered_map>

namespace foxburrow::plan {

Shape contiguous_strides(const Shape& sizes) {
    Shape strides(sizes.size(), Dim(1));
    Dim running(1);
    for (std::size_t i = sizes.size(); i-- > 0;) {
        strides[i] = running;
        running = running * sizes[i];
    }
    return strides;
}

Shape dense_strides_in_order(const Shape& sizes, const std::vector<std::size_t>& order) {
    if (order.size() != sizes.size()) throw std::logic_error("plan: stride order has the wrong rank");
    Shape strides(sizes.size(), Dim(1));
    Dim running(1);
    for (const auto d : order) {
        strides.at(d) = running;
        running = running * sizes[d];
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

struct LayoutEntry {
    c10::weak_intrusive_ptr<c10::TensorImpl> ref;
    Layout layout;
};

enum class FrameKind : std::uint8_t { Owner, Owned, Transparent };

struct Frame {
    std::uint32_t name = 0;
    FrameKind kind = FrameKind::Transparent;
    std::vector<c10::IValue> inputs;
    std::vector<std::vector<Layout>> input_layouts;
    std::vector<std::uint32_t> pending;     // allocations made inside, not yet explained
    bool unknown = false;                   // no rule: a failure only if it touches a Meta tensor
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
    std::vector<TraceEvent> events;
    std::vector<TraceAllocation> allocations;
    std::vector<OperatorUse> uses;
    std::vector<std::uint32_t> open_uses;
    std::vector<GuardRecord> guards;
    std::vector<RepeatRecord> repeats;
    std::vector<RegionRecord> regions;
    std::vector<std::string> names;
    std::unordered_map<std::string, std::uint32_t> name_ids;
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

    std::uint32_t name_id(std::string_view name) {
        const auto [it, added] = name_ids.try_emplace(std::string(name), static_cast<std::uint32_t>(names.size()));
        if (added) names.emplace_back(name);
        return it->second;
    }
    void push(EventKind kind, std::uint32_t a) { events.push_back({kind, a}); }
    void fail(const std::string& why) {
        if (failure.empty()) {
            failure = why;
            spdlog::debug("[plan-trace] {}: no template: {}", label, why);
        }
    }
};

namespace {

thread_local PlanTrace* active_trace = nullptr;
thread_local std::shared_ptr<PlanTrace::State> recording_state;

// Shapes and scalars the Dim wrappers handed over (plan_rules.hpp).
thread_local std::vector<Shape> stashed_shapes;
thread_local std::vector<Dim> stashed_dims;

const LayoutEntry* find_entry(const PlanTrace::State& state, const at::Tensor& tensor) {
    const auto* impl = tensor.unsafeGetTensorImpl();
    const auto it = state.layouts.find(impl);
    if (it == state.layouts.end()) return nullptr;
    const auto locked = it->second.ref.lock();
    if (locked.get() != impl) return nullptr;   // a reused address: not this tensor
    return &it->second;
}

Layout constant_layout(const at::Tensor& tensor) {
    Layout layout;
    for (const auto s : tensor.sizes()) layout.sizes.emplace_back(s);
    for (const auto s : tensor.strides()) layout.strides.emplace_back(s);
    layout.offset = Dim(tensor.storage_offset());
    return layout;
}

void collect_layouts(const PlanTrace::State& state, const c10::IValue& value, std::vector<Layout>& out) {
    const auto one = [&](const at::Tensor& t) {
        if (!t.defined()) { out.emplace_back(); return; }
        if (const auto* e = find_entry(state, t)) out.push_back(e->layout);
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

void set_entry(PlanTrace::State& state, const at::Tensor& tensor, Layout layout) {
    if (!tensor.defined()) return;
    auto* impl = tensor.unsafeGetTensorImpl();
    state.layouts[impl] = LayoutEntry{c10::weak_intrusive_ptr<c10::TensorImpl>(tensor.getIntrusivePtr()),
                                      std::move(layout)};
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
    a.explained = true;
}

std::unique_ptr<at::ObserverContext> on_begin(const at::RecordFunction& function) {
    auto state = recording_state;
    if (!state || !state->recording || state->in_rule) return nullptr;
    Frame frame;
    frame.name = state->name_id(function.name());
    const bool owned = std::any_of(state->frames.begin(), state->frames.end(),
                                   [](const Frame& f) { return f.kind == FrameKind::Owner || f.kind == FrameKind::Owned; });
    if (owned) {
        frame.kind = FrameKind::Owned;
    } else {
        switch (rule_kind(function.name())) {
            case RuleKind::Ruled: frame.kind = FrameKind::Owner; break;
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

void on_end(const at::RecordFunction& function, at::ObserverContext*) {
    auto state = recording_state;
    if (!state || !state->recording || state->in_rule || state->frames.empty()) return;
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
        const auto outputs = function.outputs();
        call.outputs.assign(outputs.begin(), outputs.end());
        const auto tensors = call.output_tensors();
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
        clear_stash();   // a stash serves the next ruled operator only (its wrapper's own call)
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
            // Attribution: the storage this output owns, when it was made inside this operator.
            if (const auto id = detail::traced_allocation_id(t)) {
                const auto it = std::find(frame.pending.begin(), frame.pending.end(), *id);
                if (it != frame.pending.end()) {
                    // The storage spans the whole allocation: its bytes are the layout's span from offset 0, or
                    // the storage's own size when a view of it is returned.
                    const auto storage_items = static_cast<std::int64_t>(t.storage().nbytes()) /
                                               std::max<std::int64_t>(1, t.element_size());
                    Layout span = layout;
                    const auto spanned = storage_bytes(span, t.element_size());
                    if (spanned.traced_value() == static_cast<std::int64_t>(t.storage().nbytes())) {
                        explain(*state, trace->pool(), *id, spanned);
                    } else {
                        (void)storage_items;
                        state->fail(std::string("R2: ") + function.name() + " output " + std::to_string(j) +
                                    " owns " + std::to_string(t.storage().nbytes()) +
                                    " storage bytes, its layout spans " + std::to_string(spanned.traced_value()));
                    }
                    frame.pending.erase(it);
                }
            }
            set_entry(*state, t, std::move(layout));
        }
    }
    // What this operator did not explain goes to the operator enclosing it (Q-A: a temporary an inner call
    // makes is returned by the composite around it), or fails R2 at the outermost level.
    for (const auto id : frame.pending) {
        if (state->allocations.at(id).explained) continue;
        if (!state->frames.empty()) state->frames.back().pending.push_back(id);
        else state->fail("R2: allocation " + std::to_string(id) + " (" + std::to_string(state->allocations[id].asked) +
                         " bytes) made by " + state->names.at(state->allocations[id].maker) +
                         " is no output's storage");
    }
}

}  // namespace

PlanTrace::PlanTrace(std::string label, std::size_t alignment, bool graph_pool)
    : state_(std::make_shared<State>()) {
    if (recording_state) throw std::logic_error("plan: a PlanTrace is already recording on this thread");
    state_->owner = this;
    state_->alignment = alignment;
    state_->label = std::move(label);
    previous_ = active_trace;
    active_trace = this;
    context_scope_ = std::make_unique<ExprContextScope>(this);
    meta_ = std::make_unique<MetaAllocationTraceScope>(alignment, graph_pool);
    state_->body(meta_->serial(), alignment, graph_pool);   // body 0
    recording_state = state_;
    auto callback = at::RecordFunctionCallback(on_begin, on_end)
                        .scopes({at::RecordScope::FUNCTION})
                        .needsInputs(true)
                        .needsOutputs(true);
    observer_ = at::addThreadLocalCallback(std::move(callback));
    observing_ = true;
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
    if (const auto* e = find_entry(*state_, tensor)) return e->layout;
    return constant_layout(tensor);
}

bool PlanTrace::has_layout(const at::Tensor& tensor) const { return find_entry(*state_, tensor) != nullptr; }

void PlanTrace::set_layout(const at::Tensor& tensor, Layout layout) { set_entry(*state_, tensor, std::move(layout)); }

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

void PlanTrace::note_use_totals(std::uint32_t use, std::uint64_t invocations, double compute_operations) {
    auto& u = state_->uses.at(use);
    u.invocations += invocations;
    u.compute_operations += compute_operations;
}

void PlanTrace::note_workspace(const at::Tensor& workspace) {
    const auto id = detail::traced_allocation_id(workspace);
    if (!id) return;   // made while the trace was paused, or a zero-byte workspace
    auto& a = state_->allocations.at(*id);
    if (state_->open_uses.empty()) {
        state_->fail("plan: a library workspace made outside an operator use (" + std::to_string(a.asked) + " bytes)");
        return;
    }
    const auto use = state_->open_uses.back();
    a.use = static_cast<std::int32_t>(use);
    a.explained = true;
    a.formula = pool_.atom(AtomRef{AtomKind::Workspace, use,
                                   static_cast<std::uint32_t>(state_->uses[use].workspaces.size())});
    state_->uses[use].workspaces.push_back(*id);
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
    return id;
}

void PlanTrace::end_pass(std::uint32_t repeat) {
    state_->repeats.at(repeat).pass_ends.push_back(static_cast<std::uint32_t>(state_->events.size()));
    state_->push(EventKind::PassEnd, repeat);
}

void PlanTrace::end_repeat(std::uint32_t repeat) {
    auto& r = state_->repeats.at(repeat);
    r.end = static_cast<std::uint32_t>(state_->events.size());
    if (static_cast<std::int64_t>(r.pass_ends.size()) != r.count_value)
        state_->fail("plan: repeat " + r.name + " ran " + std::to_string(r.pass_ends.size()) + " passes, its count is " +
                     std::to_string(r.count_value));
    state_->push(EventKind::RepeatEnd, repeat);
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

void PlanTrace::record_guard(const Guard& guard, const void* site) {
    if (!state_->recording) return;
    const auto id = static_cast<std::uint32_t>(state_->guards.size());
    state_->guards.push_back(GuardRecord{guard, site, static_cast<std::uint32_t>(state_->events.size())});
    state_->push(EventKind::Guard, id);
}

const std::string& PlanTrace::failure() const noexcept { return state_->failure; }
void PlanTrace::fail(const std::string& why) { state_->fail(why); }
const std::vector<TraceEvent>& PlanTrace::events() const noexcept { return state_->events; }
const std::vector<TraceAllocation>& PlanTrace::allocations() const noexcept { return state_->allocations; }
const std::vector<OperatorUse>& PlanTrace::uses() const noexcept { return state_->uses; }
const std::vector<GuardRecord>& PlanTrace::guards() const noexcept { return state_->guards; }
const std::vector<RepeatRecord>& PlanTrace::repeats() const noexcept { return state_->repeats; }
const std::vector<RegionRecord>& PlanTrace::regions() const noexcept { return state_->regions; }
const std::vector<std::string>& PlanTrace::names() const noexcept { return state_->names; }
const std::vector<TraceBody>& PlanTrace::bodies() const noexcept { return state_->bodies; }
std::uint32_t PlanTrace::body_of(const MetaAllocationTraceScope& scope) {
    // (a scope that has allocated nothing yet: its alignment and pool never matter, it has no events)
    const auto it = state_->body_ids.find(scope.serial());
    if (it != state_->body_ids.end()) return it->second;
    return state_->body(scope.serial(), 1, false);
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

bool is_current(const std::shared_ptr<PlanTrace::State>& state) noexcept {
    return state && state == recording_state && state->recording;
}

void on_meta_free(const AllocationLink& link) noexcept {
    if (!link.linked) return;
    const auto state = link.state.lock();
    if (!state || !state->recording) return;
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

Shape RuleCall::shape_argument(std::size_t i) {
    const auto values = integers(i);
    for (auto it = stashed_shapes.begin(); it != stashed_shapes.end(); ++it) {
        if (same_values(*it, values)) {
            Shape s = std::move(*it);
            stashed_shapes.erase(it);
            return s;
        }
    }
    return constant_shape(values);
}

Dim RuleCall::dim_argument(std::size_t i) {
    const auto value = integer(i);
    for (auto it = stashed_dims.begin(); it != stashed_dims.end(); ++it) {
        if (it->traced_value() == value) {
            Dim d = *it;
            stashed_dims.erase(it);
            return d;
        }
    }
    return Dim(value);
}

std::vector<at::Tensor> RuleCall::output_tensors() const {
    std::vector<at::Tensor> out;
    for (const auto& v : outputs) flatten_tensors(v, out);
    return out;
}

void RuleCall::require(const Dim& a, Relation rel, const Dim& b, const char* why) {
    if (!compare(a, b, rel, op.data()))
        throw RuleUnsupported(std::string(why) + ": " + std::to_string(a.traced_value()) + " " + relation_name(rel) +
                              " " + std::to_string(b.traced_value()) + " does not hold");
}

bool RuleCall::decide(const Dim& a, Relation rel, const Dim& b) { return compare(a, b, rel, op.data()); }

void stash_shape(const Shape& shape) {
    if (!recording_state) return;
    bool symbolic = false;
    for (const auto& d : shape) symbolic = symbolic || d.is_symbolic();
    if (!symbolic) return;
    stashed_shapes.push_back(shape);
    if (stashed_shapes.size() > 64) stashed_shapes.erase(stashed_shapes.begin());
}

void stash_dim(const Dim& dim) {
    if (!recording_state || !dim.is_symbolic()) return;
    stashed_dims.push_back(dim);
    if (stashed_dims.size() > 64) stashed_dims.erase(stashed_dims.begin());
}

void clear_stash() noexcept {
    stashed_shapes.clear();
    stashed_dims.clear();
}

}  // namespace foxburrow::plan
