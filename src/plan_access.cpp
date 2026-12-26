#include "foxburrow/plan_access.hpp"
#include "foxburrow/plan_offsets.hpp"
#include "foxburrow/plan_operator.hpp"
#include "foxburrow/resource_liveness.hpp"

#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/meta_pool_state.hpp"

#include "foxburrow/plan_rules.hpp"
#include "foxburrow/plan_trace.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/weights.hpp"

#include <utility>
#include <c10/core/StorageImpl.h>
#include <ATen/cuda/CUDAContext.h>

#include <algorithm>
#include <concepts>
#include <limits>
#include <span>
#include <tuple>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace fb {

using foxburrow::plan::AtomKind;
using foxburrow::plan::AtomRef;
using foxburrow::plan::PlanField;
using foxburrow::plan::PlanTrace;
using foxburrow::plan::stash_dim;
using foxburrow::plan::stash_shape;
using foxburrow::plan::traced_values;

// The safety checks of §12 (work item 13), proven where every build compiles them: a size taken as a scalar
// (Dim::scalar(), S1: no guard recorded) can never become a shape. A ScalarValue converts to no integer and no
// Dim, and no shape-taking wrapper accepts one; each negative check has its positive control beside it, so a
// check that stops compiling for some other reason fails instead of passing vacuously.
namespace safety {
using foxburrow::plan::ScalarValue;
template <class T> concept MakesShape = requires(T v) { Shape{v}; };
template <class T> concept SizesEmpty = requires(T v) { fb::empty({v}, at::TensorOptions{}); };
template <class T> concept SizesView = requires(T v, const at::Tensor& t) { fb::view(t, {v}); };
template <class T> concept SizesNarrow = requires(T v, const at::Tensor& t) { fb::narrow(t, 0, v, v); };
template <class T> concept SizesReshape = requires(T v, const at::Tensor& t) { fb::reshape(t, {v}); };
template <class T> concept SizesExpand = requires(T v, const at::Tensor& t) { fb::expand(t, {v}); };
template <class T> concept SizesZeros = requires(T v) { fb::zeros({v}, at::TensorOptions{}); };
template <class T> concept SizesFull = requires(T v) { fb::full({v}, at::Scalar(0), at::TensorOptions{}); };
static_assert(!std::convertible_to<ScalarValue, std::int64_t> && !std::convertible_to<ScalarValue, Dim>);
static_assert(!std::constructible_from<Dim, ScalarValue>);
static_assert(MakesShape<Dim> && MakesShape<std::int64_t> && !MakesShape<ScalarValue>);
static_assert(SizesEmpty<Dim> && SizesEmpty<std::int64_t> && !SizesEmpty<ScalarValue>);
static_assert(SizesView<Dim> && !SizesView<ScalarValue>);
static_assert(SizesNarrow<Dim> && !SizesNarrow<ScalarValue>);
static_assert(SizesReshape<Dim> && !SizesReshape<ScalarValue>);
static_assert(SizesExpand<Dim> && !SizesExpand<ScalarValue>);
static_assert(SizesZeros<Dim> && !SizesZeros<ScalarValue>);
static_assert(SizesFull<Dim> && !SizesFull<ScalarValue>);
}  // namespace safety

namespace {

constexpr std::int64_t kDeviceAlign = 512;   // aligned_device_tensor_bytes (size_class.cpp)

std::size_t wrap(std::int64_t i, std::size_t rank) {
    const auto r = static_cast<std::int64_t>(rank);
    const auto k = i < 0 ? i + r : i;
    if (k < 0 || k >= r) throw std::out_of_range("fb: dimension " + std::to_string(i) + " of a rank " +
                                                 std::to_string(rank) + " tensor");
    return static_cast<std::size_t>(k);
}

void stash_all(std::initializer_list<std::string_view> ops, const Shape& shape) {
    for (const auto op : ops) stash_shape(op, shape);
}
void stash_all(std::initializer_list<std::string_view> ops, const Dim& d) {
    for (const auto op : ops) stash_dim(op, d);
}
// (narrow(self, dim, start, length) and slice(self, dim, start, end, step): the bounds are arguments 2 and 3)
void stash_bounds(std::string_view op, const Dim& first, const Dim& second) {
    stash_dim(op, first, 2);
    stash_dim(op, second, 3);
}

// The Dim of a traced value: symbolic over `atom` inside a recording trace, else the plain number.
Dim atom_dim(PlanTrace* trace, std::int64_t value, AtomRef atom) {
    if (!trace) return Dim(value);
    return Dim::symbolic(value, trace->pool().atom(atom));
}

}  // namespace

// ---- reading sizes -----------------------------------------------------------------------------------------

Dim dim(const at::Tensor& t, std::int64_t i) {
    if (auto* trace = PlanTrace::active()) {
        auto layout = trace->layout_of(t);
        return layout.sizes.at(wrap(i, layout.sizes.size()));
    }
    return Dim(t.size(i));
}

Shape shape(const at::Tensor& t) {
    if (auto* trace = PlanTrace::active()) return trace->layout_of(t).sizes;
    return foxburrow::plan::constant_shape(t.sizes().vec());
}

Dim numel(const at::Tensor& t) { return foxburrow::plan::product(shape(t)); }

Dim stride(const at::Tensor& t, std::int64_t i) {
    if (auto* trace = PlanTrace::active()) {
        auto layout = trace->layout_of(t);
        return layout.strides.at(wrap(i, layout.strides.size()));
    }
    return Dim(t.stride(i));
}

Dim storage_offset(const at::Tensor& t) {
    if (auto* trace = PlanTrace::active()) return trace->layout_of(t).offset;
    return Dim(t.storage_offset());
}

std::int64_t raw_size(const at::Tensor& t, std::int64_t i) { return dim(t, i).value(); }

std::int64_t rank(const at::Tensor& t) { return t.dim(); }
// S9: in a trace the answer comes from the layout's formulas, every comparison in it a guard (the strides
// against the sizes, and whether each size is 1), so a variant serves only where the answer is the same; it
// is checked against the tensor's own flag there (R1). (It guarded only "is each size 1" before, and so
// missed every strided view: to-do plan 2.2c.)
bool is_contiguous(const at::Tensor& t, at::MemoryFormat format) {
    if (auto* trace = PlanTrace::active())
        if (const auto facts = trace->use_layout_facts(t, "fb::is_contiguous")) return facts->is_contiguous(format);
    return t.is_contiguous(format);
}
at::MemoryFormat suggest_memory_format(const at::Tensor& t) {
    if (auto* trace = PlanTrace::active())
        if (const auto facts = trace->use_layout_facts(t, "fb::suggest_memory_format")) return facts->suggested();
    return t.suggest_memory_format();
}
bool is_non_overlapping_and_dense(const at::Tensor& t) {
    if (auto* trace = PlanTrace::active())
        if (const auto facts = trace->use_layout_facts(t, "fb::is_non_overlapping_and_dense"))
            return facts->non_overlapping_and_dense;
    return t.is_non_overlapping_and_dense();
}
std::string sizes_text(const at::Tensor& t) { return c10::str(t.sizes()); }
at::Tensor gemm_rows(const at::Tensor& t, const Dim& columns) {
    return fb::reshape(t, {foxburrow::plan::floordiv(fb::numel(t), columns), columns});
}
Dim leading_rows(const at::Tensor& t) { return foxburrow::plan::floordiv(fb::numel(t), fb::dim(t, -1)); }

namespace {
// PyTorch 2.13's CUDA topk (aten/src/ATen/native/cuda/TensorTopK.cu, TensorTopK.cpp, Sort.h at v2.13.0), what it
// allocates through the caching allocator beyond its outputs. Geometry [slices, slice size, k]; flags [dtype,
// sorted, dense input].
//  - launch_gather_topk_kernel: `input.contiguous()` (a copy of a strided input), then, when
//    should_use_multiblock, mbtopk::launch's seven buffers (kthValues, ks_to_find, desired, counts,
//    digit_cum_sum, withinKCounts, kthCounts), all live through the launch, and the two CUB scans' temp
//    storage (cub.cuh CUB_WRAPPER); sbtopk allocates nothing. (CUB's size is asked of the CCCL this engine is
//    built with; LibTorch 2.13+cu132 bundles CUDA 13.2's: a scan's tile state, rounded to the allocator's
//    512-byte blocks.)
//  - the sort of a sorted result: sortKeyValueInplace (no allocation) while k <= 4096 (should_use_small_sort);
//    above it the full sort path (SortStable.cu: three branches of cub radix/segmented sorts), which fb::topk
//    refuses.
bool topk_multiblock(std::int64_t slices, std::int64_t slice) {   // (should_use_multiblock, verbatim)
    if (slices > std::numeric_limits<std::uint32_t>::max() || slice > std::numeric_limits<std::uint32_t>::max())
        return false;
    return (slices <= 20 && slice >= 20000) || (slices > 20 && slices <= 40 && slice >= 10000) ||
           (slices > 40 && slices <= 80 && slice >= 8000) || (slices > 80 && slices < 200 && slice >= 5000) ||
           (slices >= 200 && slices < 800 && slice >= 3000) || (slices >= 800 && slices <= 4000 && slice >= 800) ||
           (slices > 4000 && slice >= 400);
}
foxburrow::plan::PreparedUse prepare_topk_use(int cuda_index, std::span<const std::int64_t> g,
                                              std::span<const std::int64_t> f) {
    if (g.size() != 3 || f.size() != 3) throw std::invalid_argument("topk use: malformed geometry");
    const auto slices = g[0], slice = g[1], k = g[2];
    const auto dtype = static_cast<c10::ScalarType>(f[0]);
    const bool sorted = f[1] != 0, dense = f[2] != 0;
    const auto item = static_cast<std::size_t>(c10::elementSize(dtype));
    foxburrow::plan::PreparedUse use;
    use.compute_operations = static_cast<double>(slices) * static_cast<double>(slice);
    if (slices <= 0 || slice <= 0 || k <= 0) return use;   // (no launch)
    const auto u = [](std::int64_t v) { return static_cast<std::size_t>(v); };
    if (!dense) use.workspaces.push_back(foxburrow::checked_resource_mul(u(slices) * u(slice), item));
    // Launches (the copy; mbtopk: the fill, two memsets, three kernels per 8-bit radix pass, the k-th counts,
    // two CUB scans of two kernels each, the gather; sbtopk: its one kernel; the in-place sort of a sorted
    // result)
    const bool multiblock = topk_multiblock(slices, slice);
    // (sortKeyValueInplace returns at once for a slice of one: Sort.cu)
    use.invocations = (dense ? 0 : 1) + (multiblock ? 9 + 3 * item : 1) + (sorted && k > 1 ? 1 : 0);
    if (multiblock) {
        // get_items_per_thread (CUDA): 40 registers a thread, 256-thread blocks, items clamped to [4, 64]
        constexpr std::int64_t kBlockThreads = 256, kRadixDigits = 256;
        const auto* props = at::cuda::getDeviceProperties(cuda_index);
        const std::int64_t blocks_per_mp = std::min<std::int64_t>(props->regsPerMultiprocessor / (40 * kBlockThreads),
                                                                  props->maxBlocksPerMultiProcessor);
        const std::int64_t threads = std::int64_t{props->multiProcessorCount} * blocks_per_mp * kBlockThreads;
        const auto items = std::clamp<std::int64_t>((slice * slices + threads - 1) / threads, 4, 64);
        const auto blocks = slices * ((slice + items * kBlockThreads - 1) / (items * kBlockThreads));
        // (TopKTypeConfig's RadixType: 64-bit for 8-byte types, else 32-bit)
        const std::size_t radix = item == 8 ? 8 : 4;
        use.workspaces.push_back(u(slices) * item);                       // kthValues
        use.workspaces.push_back(2 * u(slices) * sizeof(std::uint32_t));   // ks_to_find
        use.workspaces.push_back(2 * u(slices) * radix);                   // desired
        use.workspaces.push_back(u(blocks) * kRadixDigits * sizeof(short));   // counts
        use.workspaces.push_back(u(slices) * kRadixDigits * sizeof(std::uint32_t));   // digit_cum_sum
        use.workspaces.push_back(u(blocks) * sizeof(std::uint32_t));       // withinKCounts
        use.workspaces.push_back(u(blocks) * sizeof(std::uint32_t));       // kthCounts
        // (the two scans by slice, withinKCounts then kthCounts: one CUB temp block each, made and freed in turn
        // while the seven are live: one workspace of the larger, i.e. that size)
        use.workspaces.push_back(topk_scan_storage_bytes(blocks, cuda_index));
    }
    return use;   // (a sorted k above 4096 never reaches here: fb::topk refuses it, a guard in a trace)
}
}  // namespace

void register_topk_use() { foxburrow::plan::register_operator_kind("topk", prepare_topk_use); }

void register_work_use() {
    foxburrow::plan::register_operator_kind("work",
        [](int, std::span<const std::int64_t> geometry, std::span<const std::int64_t>) {
            foxburrow::plan::PreparedUse work;
            work.compute_operations = static_cast<double>(geometry[0]);
            work.invocations = static_cast<std::uint64_t>(geometry[1]);
            return work;
        });
}

namespace {
// count_forwards' sums for the recording trace, per planning scope plan (finish_trace reads them by its draft's
// plan object). A sum made under another trace (by its serial: a later trace can reuse an earlier one's
// address, and a trace ended by an exception leaves its sums behind) is stale and starts over.
struct ForwardSum { std::uint64_t trace = 0; Dim sum{0}; };
thread_local std::unordered_map<const foxburrow::StageResourcePlan*, ForwardSum> forward_sums;
}

void count_forwards(const Dim& forwards) {
    auto* scope = foxburrow::MetaOperatorPlanningScope::current();
    if (!scope) return;
    auto& plan = scope->plan();
    plan.forward_count = foxburrow::checked_resource_add(plan.forward_count,
                                                         static_cast<std::size_t>(forwards.traced_value()));
    if (const auto* trace = PlanTrace::active()) {
        auto& entry = forward_sums[&plan];
        if (entry.trace != trace->serial()) entry = ForwardSum{trace->serial(), Dim(0)};
        entry.sum += forwards;
    }
}

void count_work(const Dim& compute, std::int64_t invocations) {
    if (!foxburrow::MetaOperatorPlanningScope::current()) return;
    (void)foxburrow::plan::trace_use("work", {compute, Dim(invocations)}, {});
}

std::vector<std::int64_t> weight_sizes(const at::Tensor& t) { return t.sizes().vec(); }
std::size_t weight_bytes(const at::Tensor& t) { return t.nbytes(); }
std::size_t weight_storage_bytes(const at::Tensor& t) { return t.storage().nbytes(); }
std::int64_t weight_numel(const at::Tensor& t) { return t.numel(); }
std::vector<std::int64_t> weight_strides(const at::Tensor& t) { return t.strides().vec(); }
bool weight_dense(const at::Tensor& t) { return t.is_non_overlapping_and_dense(); }

// ---- shape-taking operators ---------------------------------------------------------------------------------
// Each hands its Dims to the rule of every operator the call may reach (the stash matches by value and is
// cleared when the outermost operator ends, so an entry no rule takes costs nothing).

at::Tensor view(const at::Tensor& t, const Shape& sizes) {
    stash_all({"aten::view"}, sizes);
    return t.view(traced_values(sizes));
}

at::Tensor reshape(const at::Tensor& t, const Shape& sizes) {
    stash_all({"aten::reshape", "aten::view", "aten::_reshape_alias", "aten::_unsafe_view"}, sizes);
    return t.reshape(traced_values(sizes));
}

at::Tensor expand(const at::Tensor& t, const Shape& sizes) {
    stash_all({"aten::expand"}, sizes);
    return t.expand(traced_values(sizes));
}

at::Tensor unflatten(const at::Tensor& t, std::int64_t d, const Shape& sizes) {
    auto full = shape(t);
    const auto k = wrap(d, full.size());
    full.erase(full.begin() + static_cast<std::ptrdiff_t>(k));
    full.insert(full.begin() + static_cast<std::ptrdiff_t>(k), sizes.begin(), sizes.end());
    stash_all({"aten::view", "aten::reshape", "aten::_reshape_alias", "aten::_unsafe_view"}, full);
    return t.unflatten(d, traced_values(sizes));
}

at::Tensor repeat(const at::Tensor& t, const Shape& repeats) {
    stash_all({"aten::repeat"}, repeats);
    return t.repeat(traced_values(repeats));
}

at::Tensor narrow(const at::Tensor& t, std::int64_t d, const Dim& start, const Dim& length) {
    stash_bounds("aten::narrow", start, length);
    stash_bounds("aten::slice", start, start + length);
    return t.narrow(d, start.traced_value(), length.traced_value());
}

at::Tensor as_strided(const at::Tensor& t, const Shape& sizes, const Shape& strides, const Dim& offset) {
    // (as_strided(self, size, stride, storage_offset): each argument's Dims by position)
    stash_shape("aten::as_strided", sizes, 1);
    stash_shape("aten::as_strided", strides, 2);
    stash_dim("aten::as_strided", offset, 3);
    return t.as_strided(traced_values(sizes), traced_values(strides), offset.traced_value());
}

at::Tensor slice(const at::Tensor& t, std::int64_t d, const Dim& start, const Dim& end, std::int64_t step) {
    stash_bounds("aten::slice", start, end);
    return t.slice(d, start.traced_value(), end.traced_value(), step);
}

std::tuple<at::Tensor, at::Tensor> topk(const at::Tensor& t, const Dim& k, std::int64_t d, bool largest, bool sorted) {
    // (the contract, on a card's run and in a plan alike; in a trace a guard, so no template serves past it.
    // A host tensor's sort makes no card scratch, so it is not bound: the tagger's host top-k, audit 72)
    if (sorted && !t.is_cpu() && !(k <= Dim(4096)))
        throw std::invalid_argument("fb::topk: a sorted k above 4096 takes LibTorch's full-sort path (cub radix and "
                                    "segmented sorts), whose scratch is not planned");
    if (!t.is_meta()) return at::topk(t, k.traced_value(), d, largest, sorted);
    const auto shape = fb::shape(t);
    if (shape.empty()) throw std::invalid_argument("fb::topk of a scalar");
    const auto axis = static_cast<std::size_t>(d < 0 ? d + static_cast<std::int64_t>(shape.size()) : d);
    const bool dense = fb::is_contiguous(t);   // (the kernel's input.contiguous(): a guarded decision)
    stash_dim("aten::topk", k, 1);
    auto result = at::topk(t, k.traced_value(), d, largest, sorted);
    if (foxburrow::MetaOperatorPlanningScope::current()) {
        // (after the outputs, as the structured kernel: its scratch is made and freed inside the launch)
        Dim slices(1);
        for (std::size_t i = 0; i < shape.size(); ++i)
            if (i != axis) slices = slices * shape[i];
        (void)foxburrow::plan::trace_use("topk", {slices, shape[axis], k},
                                         {static_cast<std::int64_t>(t.scalar_type()), sorted, dense});
    }
    return result;
}

at::Tensor empty(const Shape& sizes, const at::TensorOptions& options) {
    stash_all({"aten::empty"}, sizes);
    return at::empty(traced_values(sizes), options);
}

namespace {
thread_local const PlanInputArrival* current_arrival = nullptr;
}

PlanInputArrival::PlanInputArrival(const std::vector<at::Tensor>& inputs, const std::vector<at::Device>& devices)
    : previous_(current_arrival) {
    if (inputs.size() != devices.size()) throw std::logic_error("plan: every stage input needs its arrival device");
    for (std::size_t i = 0; i < inputs.size(); ++i)
        if (inputs[i].defined()) arrivals_.emplace_back(inputs[i].unsafeGetTensorImpl(), devices[i]);
    current_arrival = this;
}
PlanInputArrival::~PlanInputArrival() { current_arrival = previous_; }
const PlanInputArrival* PlanInputArrival::current() noexcept { return current_arrival; }
PlanInputArrival::Carried::Carried(const PlanInputArrival* arrival) : previous_(current_arrival) {
    current_arrival = arrival;
}
PlanInputArrival::Carried::~Carried() { current_arrival = previous_; }

std::optional<at::Device> PlanInputArrival::arrival_of(const at::Tensor& t) {
    for (auto* scope = current_arrival; scope; scope = scope->previous_)
        for (const auto& [impl, device] : scope->arrivals_)
            if (impl == t.unsafeGetTensorImpl()) return device;
    return std::nullopt;
}

namespace {
// input_layout's body, given where `t` arrives as a stage input (PlanInputArrival::arrival_of): meta_input asks that
// once for both the layout and its prepared mark.
InputLayout layout_arriving(const at::Tensor& t, std::optional<at::Device> destination) {
    using How = InputLayout::How;
    InputLayout layout;
    // (the layout it arrives in: copy_stage_tensor's rule, see the header)
    if (!destination && t.is_cpu()) destination = at::Device(at::kCUDA);   // (a CPU-prepared input)
    // (moved: a card's tensor arrives contiguous; a host tensor keeps a dense layout, else row-major)
    if (destination && *destination != t.device() && (t.is_cuda() || !t.is_non_overlapping_and_dense())) return layout;
    const auto sizes = t.sizes();
    const auto strides = t.strides();
    const auto rank = static_cast<std::int64_t>(sizes.size());
    layout.strides.resize(static_cast<std::size_t>(rank));
    std::int64_t row_major = 1;
    for (auto d = rank; d-- > 0;) {
        layout.contiguous = layout.contiguous && strides[d] == row_major;
        row_major *= std::max<std::int64_t>(sizes[d], 1);
    }
    if (layout.contiguous) return layout;
    for (std::int64_t d = 0; d < rank; ++d)
        if (sizes[d] > 1) layout.chain.push_back(d);
    std::stable_sort(layout.chain.begin(), layout.chain.end(),
                     [&](std::int64_t a, std::int64_t b) { return strides[a] > strides[b]; });
    const auto n = layout.chain.size();
    for (auto k = n; k-- > 0;) {
        const auto d = layout.chain[k];
        auto& out = layout.strides[static_cast<std::size_t>(d)];
        out = {How::constant, strides[d], -1};
        if (k + 1 == n) continue;
        const auto inner = layout.chain[k + 1];
        if (strides[d] == sizes[inner] * strides[inner]) out = {How::next, 0, -1};
        else if (strides[inner] > 0 && strides[d] % strides[inner] == 0) out = {How::multiple, strides[d] / strides[inner], -1};
    }
    for (std::int64_t d = 0; d < rank; ++d) {
        if (sizes[d] > 1) continue;
        auto& out = layout.strides[static_cast<std::size_t>(d)];
        out = {How::constant, strides[d], -1};
        // (the innermost exact match wins: the candidate the producer's own row-major or permuted layout gives)
        bool found = false;
        for (auto k = n; k-- > 0 && !found;) {
            const auto c = layout.chain[k];
            if (strides[d] == strides[c]) { out = {How::same, 0, c}; found = true; }
            else if (strides[d] == sizes[c] * strides[c]) { out = {How::outer, 0, c}; found = true; }
        }
        // (else a whole multiple of the outermost chain stride that divides it: the smallest constant)
        for (std::size_t k = 0; k < n && !found; ++k) {
            const auto c = layout.chain[k];
            if (strides[c] > 0 && strides[d] % strides[c] == 0) { out = {How::multiple, strides[d] / strides[c], c}; found = true; }
        }
    }
    return layout;
}

}  // namespace

InputLayout input_layout(const at::Tensor& t) { return layout_arriving(t, PlanInputArrival::arrival_of(t)); }

at::Tensor meta_input(const at::Tensor& like, const Shape& sizes) {
    using How = InputLayout::How;
    if (traced_values(sizes) != like.sizes().vec())
        throw std::logic_error("plan: a declared input shape does not match the job's tensor");
    const auto options = like.options().device(at::kMeta);
    const auto arrival = PlanInputArrival::arrival_of(like);
    const auto layout = layout_arriving(like, arrival);
    // (the input's own storage: made at its sizes, which only what the trace does with it reads, C2; a host
    //  tensor that is no stage input is CPU-prepared, the stage's own upload: E41)
    const bool prepared = like.is_cpu() && !arrival;
    const auto noted = [prepared](at::Tensor t) {
        if (auto* trace = PlanTrace::active()) trace->note_input(t, prepared);
        return t;
    };
    if (layout.contiguous) return noted(empty(sizes, options));
    Shape strides(sizes.size(), Dim(0));
    const auto n = layout.chain.size();
    for (auto k = n; k-- > 0;) {
        const auto d = static_cast<std::size_t>(layout.chain[k]);
        const auto& s = layout.strides[d];
        const auto inner = k + 1 < n ? static_cast<std::size_t>(layout.chain[k + 1]) : d;
        strides[d] = s.how == How::next ? sizes[inner] * strides[inner]
                   : s.how == How::multiple ? Dim(s.value) * strides[inner]
                   : Dim(s.value);
    }
    for (std::size_t d = 0; d < sizes.size(); ++d) {
        if (sizes[d].traced_value() > 1) continue;
        const auto& s = layout.strides[d];
        const auto c = static_cast<std::size_t>(s.of);
        strides[d] = s.how == How::same ? strides[c]
                   : s.how == How::outer ? sizes[c] * strides[c]
                   : s.how == How::multiple ? Dim(s.value) * strides[c]
                   : Dim(s.value);
    }
    stash_shape("aten::empty_strided", sizes, 0);
    stash_shape("aten::empty_strided", strides, 1);
    auto out = at::empty_strided(traced_values(sizes), traced_values(strides), options);
    if (out.strides() != like.strides())
        throw std::logic_error("plan: a rebuilt input's strides do not match the job's tensor");
    return noted(std::move(out));
}

at::Tensor prepared_input(const at::Tensor& host, const at::Device& device, const Shape& sizes) {
    if (!host.defined()) return {};
    if (device.is_meta()) return meta_input(host, sizes);
    if (traced_values(sizes) != host.sizes().vec())
        throw std::logic_error("a prepared input's declared sizes do not match the host tensor");
    return arriving_input(host, device);
}

at::Tensor arriving_input(const at::Tensor& host, const at::Device& device) {
    // (the run side of meta_input: an input arriving, matched to the program's input site)
    const foxburrow::plan::StageAllocationScope arriving(foxburrow::plan::StageAllocation::Input);
    return foxburrow::transfer_prepared_tensor(host, device);
}

at::Tensor meta_like(const at::Tensor& tensor) {
    return tensor.defined() ? at::empty_strided(weight_sizes(tensor), weight_strides(tensor),
                                                tensor.options().device(at::kMeta)) : at::Tensor{};
}

at::Tensor zeros(const Shape& sizes, const at::TensorOptions& options) {
    stash_all({"aten::zeros", "aten::empty"}, sizes);
    return at::zeros(traced_values(sizes), options);
}

at::Tensor ones(const Shape& sizes, const at::TensorOptions& options) {
    stash_all({"aten::ones", "aten::empty"}, sizes);
    return at::ones(traced_values(sizes), options);
}

at::Tensor full(const Shape& sizes, const at::Scalar& value, const at::TensorOptions& options) {
    stash_all({"aten::full", "aten::empty"}, sizes);
    return at::full(traced_values(sizes), value, options);
}

at::Tensor randn(const Shape& sizes, const at::TensorOptions& options) {
    stash_all({"aten::randn", "aten::empty"}, sizes);
    return at::randn(traced_values(sizes), options);
}

at::Tensor randn(const Shape& sizes, at::Generator generator, const at::TensorOptions& options) {
    stash_all({"aten::randn", "aten::empty"}, sizes);
    return at::randn(traced_values(sizes), std::move(generator), options);
}

at::Tensor arange(const Dim& end, const at::TensorOptions& options) {
    stash_all({"aten::arange", "aten::empty"}, end);
    return at::arange(end.traced_value(), options);
}

at::Tensor arange(const Dim& start, const Dim& end, const at::TensorOptions& options) {
    // (arange.start(start, end, ...): each bound by its position, the length for the storage)
    stash_dim("aten::arange", start, 0);
    stash_dim("aten::arange", end, 1);
    stash_all({"aten::empty"}, end - start);
    return at::arange(start.traced_value(), end.traced_value(), options);
}

at::Tensor pad(const at::Tensor& t, const Shape& pads, const std::string& mode, double value) {
    stash_all({"aten::pad", "aten::constant_pad_nd", "aten::reflection_pad1d", "aten::reflection_pad2d",
               "aten::reflection_pad3d", "aten::replication_pad1d", "aten::replication_pad2d",
               "aten::replication_pad3d"},
              pads);
    if (mode == "constant") return at::pad(t, traced_values(pads), mode, value);
    if (mode == "reflect" || mode == "replicate") return at::pad(t, traced_values(pads), mode, std::nullopt);
    throw std::invalid_argument("fb::pad: unknown mode " + mode);
}

at::Tensor interpolate(const at::Tensor& t, const Shape& size, const std::string& mode, bool align_corners,
                       bool antialias) {
    if (size.size() != 2) throw std::invalid_argument("fb::interpolate: two output sizes expected");
    if (antialias && mode != "bilinear" && mode != "bicubic")
        throw std::invalid_argument("fb::interpolate: antialias is for bilinear and bicubic only");
    if (align_corners && (mode == "nearest" || mode == "area"))
        throw std::invalid_argument("fb::interpolate: align_corners is for bilinear and bicubic only");
    const auto values = traced_values(size);
    if (mode == "nearest") {
        // (the CUDA kernel's own input copy, made here on both sides so the plan holds it: UpSampleNearest2d.cu's
        //  channels-last path takes input.contiguous(ChannelsLast) when the input suggests channels-last and has
        //  4+ channels, else input.contiguous() -- a narrowed NCHW strip copied inside the kernel, a temporary the
        //  Meta kernel never makes; 9.6 (c10'): moss_vae_decode's upsample_rows, ~600 run-only copies a decode.
        //  Already dense in that format: no copy, here or in the kernel)
        //  (a channels-last input of fewer than 4 channels is passed as it is: the kernel's own path for it
        //   copies into a temporary output as well, and no caller makes one; the decision read as traced code
        //   reads it, fb::is_contiguous, so a strip whose density depends on a size is guarded)
        const bool suggests_last = fb::rank(t) == 4 &&
                                   fb::suggest_memory_format(t) == at::MemoryFormat::ChannelsLast;
        auto input = t;
        if (!suggests_last) {
            if (!fb::is_contiguous(t)) input = t.contiguous();
        } else if (fb::dim(t, 1) >= 4) {
            if (!fb::is_contiguous(t, at::MemoryFormat::ChannelsLast))
                input = t.contiguous(at::MemoryFormat::ChannelsLast);
        } else if (auto* trace = PlanTrace::active()) {
            // (said, never assumed: the kernel's path for this one copies input and output, which this plan does
            //  not model -- no caller makes it; one that did would trace no template)
            trace->fail("fb::interpolate: a nearest upsample of a channels-last input under 4 channels");
        }
        stash_all({"aten::upsample_nearest2d"}, size);
        return at::upsample_nearest2d(input, values, std::nullopt, std::nullopt);
    }
    if (mode == "bilinear") {
        if (antialias) {
            stash_all({"aten::_upsample_bilinear2d_aa"}, size);
            return at::_upsample_bilinear2d_aa(t, values, align_corners, std::nullopt, std::nullopt);
        }
        stash_all({"aten::upsample_bilinear2d"}, size);
        return at::upsample_bilinear2d(t, values, align_corners, std::nullopt, std::nullopt);
    }
    if (mode == "bicubic") {
        if (antialias) {
            stash_all({"aten::_upsample_bicubic2d_aa"}, size);
            return at::_upsample_bicubic2d_aa(t, values, align_corners, std::nullopt, std::nullopt);
        }
        stash_all({"aten::upsample_bicubic2d"}, size);
        return at::upsample_bicubic2d(t, values, align_corners, std::nullopt, std::nullopt);
    }
    if (mode == "area") {
        if (t.is_meta()) {
            // adaptive_avg_pool2d has no Meta kernel (it threw in MOSS and Anima inpaint replays): on Meta,
            // its one allocation, the output, laid out as the CUDA kernel lays it (the input's suggested
            // memory format).
            Shape out = fb::shape(t);
            out[out.size() - 2] = size[0];
            out[out.size() - 1] = size[1];
            return fb::empty(out, t.options().memory_format(fb::suggest_memory_format(t)));
        }
        return at::adaptive_avg_pool2d(t, values);
    }
    throw std::invalid_argument("fb::interpolate: unknown mode " + mode);
}

// ---- operators whose Meta decomposition differs from CUDA's ---------------------------------------------

namespace {
// Linear.cpp linear's is_bias_likely_fusable (cf30153c): a 1-D (or squeezable to 1-D) contiguous bias.
bool bias_fusable(const at::Tensor& bias) {
    return bias.defined() && (bias.dim() == 1 || bias.squeeze().dim() == 1) && bias.is_contiguous();
}
}  // namespace

bool linear_diverges_on_meta(const at::Tensor& input, const at::Tensor& bias) {
    // The branch where LibTorch adds the bias after at::matmul: CUDA in place (add_), Meta out of place.
    return bias.defined() && input.dim() != 2 && !(bias_fusable(bias) && fb::is_contiguous(input));
}

bool matmul_diverges_on_meta(const at::Tensor& a, const at::Tensor& b) {
    // _matmul_impl's 3-D @ 3-D batch broadcast: CUDA squeezes a batch of 1 only for an operand that requires
    // grad; Meta squeezes it always (folding, and a reshape that may copy), CUDA expands and runs one bmm.
    if (a.dim() != 3 || b.dim() != 3 || a.size(0) == b.size(0)) return false;
    return (a.size(0) == 1 && !a.requires_grad()) || (b.size(0) == 1 && !b.requires_grad());
}

at::Tensor linear(const at::Tensor& input, const at::Tensor& weight, const at::Tensor& bias) {
    if (!input.is_meta()) return at::linear(input, weight, bias);
    // LibTorch's linear on a CUDA tensor (Linear.cpp:85-145 at cf30153c), operator for operator.
    if (input.dim() == 2 && bias.defined()) return at::addmm(bias, input, weight.t());
    if (bias_fusable(bias) && fb::is_contiguous(input)) {   // (a guarded decision: strides are formulas)
        // _flatten_nd_linear: [..., K] viewed as rows, one addmm, viewed back (_unsafe_view there: the same
        // storage and layout as this view)
        Shape rows_shape = fb::shape(input);
        Dim rows(1);
        for (std::size_t d = 0; d + 1 < rows_shape.size(); ++d) rows = rows * rows_shape[d];
        const auto flat = at::addmm(bias, fb::view(input, {rows, rows_shape.back()}), weight.t());
        rows_shape.back() = fb::dim(flat, 1);
        return fb::view(flat, rows_shape);
    }
    auto output = fb::matmul(input, weight.t());
    if (bias.defined()) output.add_(bias);   // CUDA's in-place add (Meta's own branch adds out of place)
    return output;
}

at::Tensor matmul(const at::Tensor& a, const at::Tensor& b) {
    if (!a.is_meta()) return at::matmul(a, b);
    // LibTorch's _matmul_impl on CUDA tensors without out= (LinearAlgebra.cpp:1921-2180 at cf30153c), operator
    // for operator with Dims, so every size an inner operator takes is a formula and every copy is the output of a
    // ruled operator: a reshape that cannot view copies as the ruled aten::reshape's own output, never as a
    // temporary hidden inside aten::matmul (which R2 refuses: no template). Every decision LibTorch takes on a size
    // or a stride is a guard here (Dim comparisons, fb::stride). A call where an operand requires grad takes
    // LibTorch's own matmul (its rule; R2 refuses what it cannot explain), as does a 0-D operand (LibTorch's error).
    const auto dim_a = a.dim(), dim_b = b.dim();
    if (dim_a == 0 || dim_b == 0 || a.requires_grad() || b.requires_grad()) return at::matmul(a, b);
    if (dim_a == 1 && dim_b == 1) return at::dot(a, b);
    if (dim_a == 2 && dim_b == 1) return at::mv(a, b);
    if (dim_a == 1 && dim_b == 2) return at::mm(a.unsqueeze(0), b).squeeze(0);   // (squeeze_ there: the same view)
    if (dim_a == 2 && dim_b == 2) return at::mm(a, b);
    // should_fold (no operand requires grad): the larger operand t1 (b transposed when it is the larger) has rank
    // at least 3, the other at most 2, a is not the 2-D one, and t1's leading dimensions view as rows (or t1 is empty).
    const bool a_larger = dim_a >= dim_b;
    const auto t1 = a_larger ? a : b.transpose(-2, -1);   // (mT there: the same view; aten::mT has no rule)
    const auto dim_t1 = t1.dim(), dim_t2 = a_larger ? dim_b : dim_a;
    bool fold = dim_t1 >= 3 && dim_t2 <= 2 && dim_a != 2;
    if (fold && !(fb::numel(t1) == 0))
        for (std::int64_t i = 0; i + 2 < dim_t1 && fold; ++i)
            fold = !(fb::stride(t1, i) != fb::stride(t1, i + 1) * fb::dim(t1, i + 1));
    if (fold) {
        // (with no operand requiring grad a 2-D a never folds, so when b is the larger a is the vector: LibTorch's
        //  a.t() operand and its transposed-and-copied matrix output are reached only through requires_grad)
        const auto& t2 = a_larger ? b : a;
        Shape output_shape = fb::shape(t1);
        const Dim last = output_shape.back();
        output_shape.pop_back();
        Dim folded(1);
        for (const auto& d : output_shape) folded = folded * d;
        const auto t1_folded = fb::reshape(t1, {folded, last});
        if (t2.dim() == 2) {
            output_shape.push_back(fb::dim(t2, 1));
            return fb::view(at::mm(t1_folded, t2), output_shape);   // (_unsafe_view there)
        }
        return fb::view(at::mv(t1_folded, t2), output_shape);
    }
    // The batched path: both operands expanded to the broadcast batch, folded to one batch dimension, one bmm.
    const Shape sizes_a = fb::shape(a), sizes_b = fb::shape(b);
    const Dim n = dim_a > 1 ? sizes_a[static_cast<std::size_t>(dim_a - 2)] : Dim(1);
    const Dim m1 = sizes_a.back();
    const Dim m2 = dim_b > 1 ? sizes_b[static_cast<std::size_t>(dim_b - 2)] : sizes_b.front();
    const Dim p = dim_b > 1 ? sizes_b.back() : Dim(1);
    const Shape batch_a(sizes_a.begin(), sizes_a.begin() + std::max<std::int64_t>(dim_a - 2, 0));
    const Shape batch_b(sizes_b.begin(), sizes_b.begin() + std::max<std::int64_t>(dim_b - 2, 0));
    // (3-D @ 3-D with batches 1 and N: CUDA squeezes only an operand that requires grad, excluded above)
    // infer_size: right-aligned broadcast, a size 1 taking the other's.
    const auto rank = std::max(batch_a.size(), batch_b.size());
    Shape batch(rank, Dim(1));
    for (std::size_t k = 0; k < rank; ++k) {
        const auto* x = k + batch_a.size() >= rank ? &batch_a[k + batch_a.size() - rank] : nullptr;
        const auto* y = k + batch_b.size() >= rank ? &batch_b[k + batch_b.size() - rank] : nullptr;
        if (!x) batch[k] = *y;
        else if (!y) batch[k] = *x;
        else if (*x == 1) batch[k] = *y;
        else if (*y == 1 || *x == *y) batch[k] = *x;
        else throw std::invalid_argument("fb::matmul: batch sizes do not broadcast");
    }
    Dim batch_product(1);
    for (const auto& d : batch) batch_product = batch_product * d;
    Shape expand_a = batch;
    expand_a.push_back(n);
    expand_a.push_back(m1);
    const auto left = fb::reshape(fb::expand(a, expand_a), {batch_product, n, m1});
    const bool vector_rhs = dim_b == 1;
    Shape expand_b = batch;
    expand_b.push_back(m2);
    if (!vector_rhs) expand_b.push_back(p);
    const auto right = vector_rhs ? fb::reshape(fb::expand(b, expand_b), {batch_product, m2}).unsqueeze(2)
                                  : fb::reshape(fb::expand(b, expand_b), {batch_product, m2, p});
    Shape output_shape = batch;
    if (dim_a > 1) output_shape.push_back(n);
    if (dim_b > 1) output_shape.push_back(p);
    auto product = at::bmm(left, right);
    if (vector_rhs) product = product.squeeze(-1);
    return fb::view(product, output_shape);   // (_unsafe_view there: the same storage and layout as this view)
}

// ---- loops and regions -------------------------------------------------------------------------------------

namespace {
thread_local const PlanRepeatCount* repeat_counts = nullptr;
}  // namespace

PlanRepeatCount::PlanRepeatCount(std::string name, Dim count)
    : name_(std::move(name)), count_(std::move(count)), outer_(repeat_counts) {
    repeat_counts = this;
}

PlanRepeatCount::~PlanRepeatCount() { repeat_counts = outer_; }

const PlanRepeatCount* PlanRepeatCount::innermost() noexcept { return repeat_counts; }

void plan_repeat(const std::string& name, const Dim& loop_count, const std::function<void(std::int64_t)>& body,
                 RepeatPasses kind) {
    const auto passes = loop_count.traced_value();
    auto* trace = PlanTrace::active();
    // (a count bound to a symbol: PlanRepeatCount)
    Dim count = loop_count;
    if (trace)
        for (auto* bound = PlanRepeatCount::innermost(); bound; bound = bound->outer()) {
            if (bound->name() != name) continue;
            if (bound->count().traced_value() == passes) count = bound->count();
            else
                trace->fail("plan: repeat " + name + " runs " + std::to_string(passes) +
                            " passes, its bound count is " + std::to_string(bound->count().traced_value()));
            break;
        }
    // In-place passes with a pooled Meta trace to compare: once two middle passes in a row leave the Meta pool
    // as they found it, every middle pass after them repeats it, so their work is counted and they are not run
    // (§5.2a; exact, `qfix`). One rule for an exact plan and a recording trace, so both tiers count the same
    // passes. The first pass always runs and never stands for the others (a strip with no halo above it); the
    // last 4 passes run (the template compiler's largest tail: plan_chunks' shorter last piece, an edge
    // tile's halo). A recording trace settles by pass 5 or runs every pass: the compiler takes at most four head passes before the middle. So a tile grid
    // of thousands of tiles is traced in a handful of passes, not run through the model per tile. Without a
    // pooled trace every pass runs.
    auto* planning = kind == RepeatPasses::InPlace && foxburrow::meta_pool_active()
        ? foxburrow::MetaOperatorPlanningScope::current() : nullptr;
    constexpr std::int64_t tail_kept = 4;
    constexpr int settled_needed = 2;
    const std::int64_t last_settling_pass = trace ? 5 : passes;
    const auto id = trace ? trace->begin_repeat(name, count) : 0u;
    // E23 step 9: a run (no trace, no Meta allocation trace: its allocations are the card's) tells the stage's
    // offsets cursor each loop and pass, so it walks the program the offsets were made for; the loop ends with it
    // however it ends.
    struct CursorLoop {
        bool on;
        CursorLoop(bool run, const std::string& name, std::int64_t passes, bool independent) : on(run) {
            if (on) foxburrow::plan::stage_cursor_begin_loop(name, passes, independent);
        }
        ~CursorLoop() {
            if (on) foxburrow::plan::stage_cursor_end_loop();
        }
    } cursor_loop(!trace && !foxburrow::meta_allocation_trace_active(), name, passes,
                  kind == RepeatPasses::Independent);
    int settled = 0;
    try {
        for (std::int64_t pass = 0; pass < passes; ++pass) {
            if (cursor_loop.on) foxburrow::plan::stage_cursor_begin_pass(pass);
            const bool may_skip = planning && pass >= 1 && pass <= last_settling_pass && pass + tail_kept + 1 < passes;
            const auto before_pool = may_skip ? foxburrow::current_meta_pool_state() : foxburrow::MetaPoolState{};
            const double operations = may_skip ? planning->plan().compute_operations : 0.0;
            const std::uint64_t invocations = may_skip ? planning->plan().operator_invocations : 0;
            const std::uint64_t forwards = may_skip ? planning->plan().forward_count : 0;
            const double once_operations = may_skip ? planning->plan().once_compute_operations : 0.0;
            const std::uint64_t once_invocations = may_skip ? planning->plan().once_operator_invocations : 0;
            // (a recording trace: where this pass's records begin, and what skipped passes had added before it)
            const auto uses_before = may_skip && trace ? trace->uses().size() : 0;
            const auto allocations_before = may_skip && trace ? trace->allocations().size() : 0;
            const auto skipped_before = may_skip && trace ? trace->skipped_use_work()
                                                          : std::unordered_map<const void*, foxburrow::plan::SkippedUseWork>{};
            const auto skipped_nonzero_before = may_skip && trace ? trace->skipped_nonzero() : 0;
            body(pass);
            if (trace) trace->end_pass(id);
            if (!may_skip) continue;
            settled = before_pool == foxburrow::current_meta_pool_state() ? settled + 1 : 0;
            if (settled < settled_needed) continue;
            const auto remaining = passes - pass - 1 - tail_kept;
            auto& counted = planning->plan();
            counted.compute_operations += (counted.compute_operations - operations) * static_cast<double>(remaining);
            counted.operator_invocations += (counted.operator_invocations - invocations) *
                                            static_cast<std::uint64_t>(remaining);
            counted.forward_count += (counted.forward_count - forwards) * static_cast<std::uint64_t>(remaining);
            counted.once_compute_operations +=
                (counted.once_compute_operations - once_operations) * static_cast<double>(remaining);
            counted.once_operator_invocations +=
                (counted.once_operator_invocations - once_invocations) * static_cast<std::uint64_t>(remaining);
            if (trace) {
                // One pass's records, inner repeats' skipped passes included, repeated `remaining` times.
                std::unordered_map<const void*, foxburrow::plan::SkippedUseWork> work;
                const auto& uses = trace->uses();
                for (auto u = uses_before; u < uses.size(); ++u) {
                    auto& each = work[uses[u].plan];
                    each.invocations += uses[u].invocations;
                    each.compute_operations += uses[u].compute_operations;
                    if (uses[u].once) {
                        each.once_invocations += uses[u].invocations;
                        each.once_compute_operations += uses[u].compute_operations;
                    }
                }
                for (const auto& [plan, total] : trace->skipped_use_work()) {
                    const auto before = skipped_before.find(plan);
                    auto& each = work[plan];
                    each.invocations += total.invocations - (before == skipped_before.end() ? 0 : before->second.invocations);
                    each.compute_operations += total.compute_operations -
                                               (before == skipped_before.end() ? 0.0 : before->second.compute_operations);
                    each.once_invocations += total.once_invocations -
                                             (before == skipped_before.end() ? 0 : before->second.once_invocations);
                    each.once_compute_operations +=
                        total.once_compute_operations -
                        (before == skipped_before.end() ? 0.0 : before->second.once_compute_operations);
                }
                std::size_t nonzero = trace->skipped_nonzero() - skipped_nonzero_before;
                const auto& allocations = trace->allocations();
                for (auto a = allocations_before; a < allocations.size(); ++a) nonzero += allocations[a].asked > 0 ? 1 : 0;
                trace->skip_passes(id, remaining, work, nonzero);
            }
            pass += remaining;
        }
    } catch (...) {
        if (trace) trace->fail("plan: repeat " + name + " ended by an exception");
        throw;
    }
    if (trace) trace->end_repeat(id);
}

void exact_only(const std::string& why) {
    if (auto* trace = PlanTrace::active()) trace->fail(why, /*by_design=*/true);
}

void plan_time_windows(const std::string& name, const Dim& total, const Dim& window, std::int64_t halo,
                       const std::function<void(const TimeWindow&)>& body, RepeatPasses kind) {
    const auto step = window - Dim(2 * halo);
    if (step.traced_value() <= 0 || total.traced_value() <= window.traced_value())
        throw std::invalid_argument("plan_time_windows: requires total > window > 2 halo");
    const auto last = foxburrow::plan::ceildiv(total - window, step);   // windows after the first
    const auto count = last + Dim(1);
    const auto passes = count.traced_value();
    plan_repeat(name, count, [&](std::int64_t pass) {
        TimeWindow w;
        w.first = pass == 0;
        w.last = pass + 1 == passes;
        w.window_begin = w.last ? last * step : Dim(pass) * step;
        w.begin = w.first ? Dim(0) : w.window_begin + Dim(halo);
        w.window_end = w.last ? total : w.window_begin + window;
        w.end = w.last ? total : w.window_end - Dim(halo);
        body(w);
    }, kind);
}

void plan_chunks(const std::string& name, const Dim& total, const Dim& chunk,
                 const std::function<void(const Chunk&)>& body, RepeatPasses kind) {
    if (chunk.traced_value() <= 0) throw std::invalid_argument("plan_chunks: chunk must be positive");
    const auto count = foxburrow::plan::ceildiv(total, chunk);
    const auto passes = count.traced_value();
    plan_repeat(name, count, [&](std::int64_t pass) {
        Chunk piece;
        piece.first = pass == 0;
        piece.last = pass + 1 == passes;
        if (piece.last) {
            piece.start = (count - Dim(1)) * chunk;
            piece.length = total - piece.start;
        } else {
            piece.start = Dim(pass) * chunk;
            piece.length = chunk;
        }
        body(piece);
    }, kind);
}

void plan_chunks(const std::string& name, const Dim& total, const Dim& chunk,
                 const std::function<void(const Dim& start, const Dim& length)>& body, RepeatPasses kind) {
    plan_chunks(name, total, chunk, std::function<void(const Chunk&)>([&](const Chunk& piece) {
        body(piece.start, piece.length);
    }), kind);
}

void plan_region(const std::string& name, const std::function<void()>& body) {
    auto* trace = PlanTrace::active();
    if (!trace) {
        body();
        return;
    }
    const auto id = trace->begin_region(name);
    try {
        body();
    } catch (...) {
        trace->fail("plan: region " + name + " ended by an exception");
        throw;
    }
    trace->end_region(id);
}

// ---- finish_trace ------------------------------------------------------------------------------------------

namespace {
// One output's storage, in bytes as asked (before the device alignment): outside a trace the storage's own;
// in one its formula, the allocation that made it, else the tensor's own span when it covers the whole
// storage. Never a plain number in a formula's place (that would pin a shape-dependent size): such an
// output fails the trace. The one formula of output_bytes and of a planned output's storage_bytes.
// `published` (a PlannedOutput's storage_bytes): the storage's own byte count, unaligned -- a traced storage's
// own span (TraceAllocation::span; E63: never the tensor's span merely because the two agree at the traced
// sizes), else, for a storage the trace did not allocate, a tensor's span that covers it. An allocation's
// formula is the bytes ASKED OF THE ALLOCATOR, rounded up to the trace's alignment: right for output_bytes'
// charge, and 1 to 511 bytes over what the bus will hold (glucose 12-18, T1: every forecast of a storage not a
// multiple of 512 missed by that rounding).
Dim output_storage_bytes(PlanTrace* trace, const at::Tensor& t, bool published = false) {
    const auto nbytes = static_cast<std::int64_t>(t.storage().nbytes());
    if (!trace) return Dim(nbytes);
    const auto id = foxburrow::plan::detail::traced_allocation_id(t);
    const auto* a = id ? &trace->allocations().at(*id) : nullptr;
    if (a && published) {
        // (published: a traced storage is said by its OWN span -- the bytes of the tensor an operator made it
        //  for, unaligned (explain): a stage input's too, aten::empty's output (meta_input) -- never by the
        //  published tensor's span because the two are equal at the traced sizes: a choice made on traced
        //  values with no guard, which holds only where the view covers its storage. E63: ltx_vae_decode's
        //  crop (crop_frames_in_place) is a view of the whole grid-sized clip; traced on the grid the crop removed
        //  nothing and the view's span equalled the storage, so the template planned the view's bytes, and at
        //  576x504 -- the 512-row grid cut to 504 -- every tail's verification met the storage's 214,106,112
        //  against the planned 210,760,704: eight discards, glucose 12-25 22:03. The same span says a view of a
        //  larger storage: glucose 12-18, h3_dit_sample slot 0, a [1,24,72,26,40] float view (7,188,480 bytes)
        //  of a 7,292,160-byte storage.)
        if (a->span != foxburrow::plan::kNoExpr && a->span_bytes == nbytes) return Dim::symbolic(nbytes, a->span);
        // (a traced storage with no span of its bytes -- a workspace, a zero, or one whose bytes changed after it
        //  was explained (a resize) -- has no formula that says them exactly: no template, never the nearest one)
        trace->fail("plan: a published output's storage (" + std::to_string(nbytes) + " bytes) has no span of its "
                    "own bytes" + (a->span == foxburrow::plan::kNoExpr ? std::string()
                                   : " (its span " + std::to_string(a->span_bytes) + ")"));
        return Dim(nbytes);
    }
    if (a && a->formula != foxburrow::plan::kNoExpr) return Dim::symbolic(a->asked, a->formula);
    // (a storage the trace did not allocate -- one made before it recorded, a weight or a constant: a shape
    //  rule's scratch (in_rule) is no program tensor, so never an output -- the tensor's span, only where it
    //  covers the storage)
    const auto span = foxburrow::plan::storage_bytes(trace->layout_of(t), t.element_size());
    if (span.traced_value() != nbytes) {
        trace->fail("plan: an output whose storage (" + std::to_string(nbytes) + " bytes) is neither a traced "
                    "allocation nor spanned by the tensor (" + std::to_string(span.traced_value()) + ")");
        return Dim(nbytes);
    }
    return span;
}
}  // namespace

Dim output_bytes(const std::vector<at::Tensor>& outputs) {
    auto* trace = PlanTrace::active();
    // (S9: a stage output's layout is read by whatever takes it next, outside this trace)
    if (trace) for (const auto& t : outputs) trace->settle_output(t);
    std::unordered_set<const c10::StorageImpl*> seen;
    Dim total(0);
    for (const auto& t : outputs) {
        if (!t.defined() || !t.numel()) continue;
        if (!seen.insert(t.storage().unsafeGetStorageImpl()).second) continue;
        // (512 either way: aligned_device_tensor_bytes outside a trace, the same rounding as a formula in one)
        total += align_up(output_storage_bytes(trace, t), kDeviceAlign);
    }
    return total;
}

namespace {
thread_local const std::vector<int>* trace_output_slots = nullptr;

// finish_trace's planned outputs: each output's layout and storage as the trace explains them.
void record_outputs(foxburrow::plan::PlanDraft& draft, const std::vector<at::Tensor>& outputs) {
    draft.plan.outputs.clear();
    draft.outputs.clear();
    if (!trace_output_slots || trace_output_slots->empty()) return;
    const auto& slots = *trace_output_slots;
    if (slots.size() != outputs.size())
        throw std::logic_error("plan: the request names " + std::to_string(slots.size()) + " output slots and its "
                               "trace finished with " + std::to_string(outputs.size()) + " outputs");
    auto* trace = PlanTrace::active();
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        const auto& t = outputs[i];
        // (a slot below 0: finished with, not published; no tensor: nothing is published at its slot)
        if (slots[i] < 0 || !t.defined()) continue;
        auto layout = trace ? trace->layout_of(t) : foxburrow::plan::constant_layout(t);
        // (the traced layout is the tensor's own at the traced sizes, or the trace explains another tensor:
        //  no template then, as for any layout the trace got wrong, and this plan's numbers are the tensor's)
        if (trace) {
            bool same = layout.sizes.size() == layout.strides.size() &&
                        static_cast<std::int64_t>(layout.sizes.size()) == t.dim() &&
                        layout.offset.traced_value() == t.storage_offset();
            for (std::size_t d = 0; same && d < layout.sizes.size(); ++d)
                same = layout.sizes[d].traced_value() == t.size(static_cast<std::int64_t>(d)) &&
                       layout.strides[d].traced_value() == t.stride(static_cast<std::int64_t>(d));
            if (!same) {
                trace->fail("plan: the traced layout of the output at slot " + std::to_string(slots[i]) +
                            " is not the tensor's");
                layout = foxburrow::plan::constant_layout(t);
            }
        }
        // (the storage's bytes as asked; of an empty output, which output_bytes does not count, its own)
        const auto bytes = t.numel() ? output_storage_bytes(trace, t, true)
                                     : Dim(static_cast<std::int64_t>(t.storage().nbytes()));
        foxburrow::PlannedOutput planned;
        foxburrow::plan::DraftOutput formulas;
        planned.slot = slots[i];
        planned.dtype = static_cast<int>(t.scalar_type());
        const auto number = [](const Dim& dim, std::int64_t& value, foxburrow::plan::ExprId& formula) {
            value = dim.traced_value();
            formula = dim.expr();
        };
        planned.sizes.resize(layout.sizes.size());
        formulas.sizes.resize(layout.sizes.size());
        planned.strides.resize(layout.strides.size());
        formulas.strides.resize(layout.strides.size());
        for (std::size_t d = 0; d < layout.sizes.size(); ++d) {
            number(layout.sizes[d], planned.sizes[d], formulas.sizes[d]);
            number(layout.strides[d], planned.strides[d], formulas.strides[d]);
        }
        number(layout.offset, planned.storage_offset, formulas.storage_offset);
        number(bytes, planned.storage_bytes, formulas.storage_bytes);
        draft.plan.outputs.push_back(std::move(planned));
        draft.outputs.push_back(std::move(formulas));
    }
}
}  // namespace

at::Tensor phantom_input(const foxburrow::PlannedOutput& output, at::Device device) {
    if (output.storage_bytes < 0 || output.storage_offset < 0 || output.sizes.size() != output.strides.size() ||
        std::ranges::any_of(output.sizes, [](std::int64_t size) { return size < 0; }))
        throw std::logic_error("plan: a planned output no tensor can have");
    // (as attention_plan.cpp's metadata tensors: a storage of the bytes with no pointer and no allocator)
    c10::Storage storage(c10::Storage::use_byte_size_t{}, static_cast<std::size_t>(output.storage_bytes),
                         c10::DataPtr(nullptr, device), nullptr, false);
    auto impl = c10::make_intrusive<c10::TensorImpl>(
        std::move(storage), c10::DispatchKeySet(c10::DispatchKey::Meta),
        c10::scalarTypeToTypeMeta(static_cast<c10::ScalarType>(output.dtype)));
    impl->set_sizes_and_strides(output.sizes, output.strides, output.storage_offset);
    return at::Tensor(std::move(impl));
}

at::Tensor phantom_like(const at::Tensor& like, const std::vector<std::int64_t>& sizes) {
    if (!like.defined()) throw std::logic_error("plan: a phantom of no tensor");
    foxburrow::PlannedOutput planned;
    planned.sizes = sizes;
    planned.strides.assign(sizes.size(), 1);
    // (sizes from a history file: checked, never trusted)
    std::size_t elements = 1, numel = 1;
    for (std::size_t d = sizes.size(); d-- > 0;) {
        if (sizes[d] < 0) throw std::invalid_argument("plan: a phantom of a negative size");
        planned.strides[d] = static_cast<std::int64_t>(elements);
        elements = foxburrow::checked_resource_mul(elements, static_cast<std::size_t>(std::max<std::int64_t>(sizes[d], 1)));
        numel = foxburrow::checked_resource_mul(numel, static_cast<std::size_t>(sizes[d]));
    }
    planned.storage_bytes = static_cast<std::int64_t>(foxburrow::checked_resource_mul(numel, like.element_size()));
    planned.dtype = static_cast<int>(like.scalar_type());
    return phantom_input(planned, like.device());
}

at::Tensor likeness(const at::Tensor& tensor) {
    if (!tensor.defined()) throw std::logic_error("plan: a likeness of no tensor");
    if (tensor.key_set().has(c10::DispatchKey::Meta)) return tensor;
    return likeness_on(tensor, tensor.device());
}

at::Tensor likeness_on(const at::Tensor& tensor, const at::Device& device) {
    if (!tensor.defined()) throw std::logic_error("plan: a likeness of no tensor");
    foxburrow::PlannedOutput planned;
    planned.sizes = tensor.sizes().vec();
    planned.strides = tensor.strides().vec();
    planned.storage_offset = tensor.storage_offset();
    planned.storage_bytes = static_cast<std::int64_t>(tensor.storage().nbytes());
    planned.dtype = static_cast<int>(tensor.scalar_type());
    planned.host = device.is_cpu();
    return phantom_input(planned, device);
}

TraceOutputSlots::TraceOutputSlots(const std::vector<int>* slots) : outer_(trace_output_slots) {
    trace_output_slots = slots;
}
TraceOutputSlots::~TraceOutputSlots() { trace_output_slots = outer_; }

namespace {
// The one finish: `body` is the simulation's body in the recording trace (read only when one records).
void finish_body(foxburrow::plan::PlanDraft& draft, const std::function<std::uint32_t(PlanTrace&)>& body_of,
                 std::size_t peak_bytes, std::size_t pool_bytes, const Dim& output) {
    auto* trace = PlanTrace::active();
    Dim pool(static_cast<std::int64_t>(pool_bytes));
    Dim peak(static_cast<std::int64_t>(peak_bytes));
    Dim library(static_cast<std::int64_t>(draft.plan.library_workspace_bytes));
    if (trace) {
        const auto body = body_of(*trace);
        pool = atom_dim(trace, pool.traced_value(), AtomRef{AtomKind::Pool, body, 0});
        peak = atom_dim(trace, peak.traced_value(), AtomRef{AtomKind::Peak, body, 0});
        if (draft.traced_plan) {
            // The largest of this alternative's operator uses, each the sum of its workspaces (what
            // MetaOperatorPlanningScope::workspaces charges for one call), or what the operator asks funded
            // when that is more (PreparedUse::funding), or its funding alone when that is the peak of
            // workspaces not held at once (PreparedUse::funding_is_peak).
            library = Dim(0);
            const auto& uses = trace->uses();
            for (std::uint32_t u = 0; u < uses.size(); ++u) {
                if (uses[u].plan != draft.traced_plan) continue;
                Dim sum(0);
                for (std::uint32_t k = 0; k < uses[u].workspaces.size(); ++k) {
                    const auto& a = trace->allocations().at(uses[u].workspaces[k]);
                    sum += atom_dim(trace, a.asked, AtomRef{AtomKind::Workspace, u, k});
                }
                if (uses[u].funding) {
                    const auto funding = atom_dim(trace, static_cast<std::int64_t>(uses[u].funding),
                                                  AtomRef{AtomKind::Funding, u, 0});
                    sum = uses[u].funding_is_peak ? funding : max(sum, funding);
                }
                library = max(library, sum);
            }
        }
    }
    draft.set(PlanField::output_bytes, output);
    draft.set(PlanField::workspace_reuse_bytes, pool);
    draft.set(PlanField::library_workspace_bytes, library);
    draft.set(PlanField::activation_bytes, max(peak - output - library, Dim(0)));
    if (draft.traced_plan) {
        if (const auto it = forward_sums.find(static_cast<const foxburrow::StageResourcePlan*>(draft.traced_plan));
            it != forward_sums.end()) {
            if (trace && it->second.trace == trace->serial())
                draft.set(PlanField::forward_count, Dim(static_cast<std::int64_t>(draft.plan.forward_count) -
                                                        it->second.sum.traced_value()) + it->second.sum);
            forward_sums.erase(it);
        }
    }
    draft.plan.complete = true;
}
}  // namespace

void finish_trace(foxburrow::plan::PlanDraft& draft, const foxburrow::MetaAllocationTraceScope& scope,
                  const std::vector<at::Tensor>& outputs) {
    finish_body(draft, [&](PlanTrace& trace) { return trace.body_of(scope); }, scope.peak_bytes(),
                scope.graph_pool_bytes(), output_bytes(outputs));
    record_outputs(draft, outputs);
}

void finish_simulation(foxburrow::plan::PlanDraft& draft, std::uint64_t body_serial, std::size_t alignment,
                       bool capture, std::size_t peak, std::size_t pool, const Dim& output) {
    finish_body(draft, [&](PlanTrace& trace) { return trace.body_of_serial(body_serial, alignment, capture); },
                peak, pool, output);
}

namespace {
// Tile i of an axis (every size in it a formula of the extent). Its start, at the traced count N, is i * stride
// either way; as a formula it is counted from the front (the constant i * stride) or from the end
// ((count - (N - i)) * stride), whichever narrow bounds hold at more counts: the front form's hold at counts
// of i + 2 and more, the end form's at N - i and more, so the end form for every tile but the last with
// i > (N - 2) / 2: the second half of the tiles (with 3 or 4 tiles just the tile before the last,
// (count - 2) * stride; with 2 none: the first tile starts at 0 at every count). A
// position feeds only a narrow, whose bounds are a precondition (it throws where they fail) and choose no
// path, so either form is sound; the choice only decides which other counts a variant serves. As the
// constant (N - 2) * stride the tail's bounds held at N and above only: a variant traced at 4 tiles refused
// 3 (round 39, h3_vae_decode "guard 20 does not hold at rule aten::narrow"). The same rule serves a tile
// group's cells (plan_tile_groups). Middle passes' bounds are not kept as guards at all
// (plan_template.cpp event_scope).
TileStep axis_step(const foxburrow::TileAxis& axis, std::int64_t i) {
    if (axis.single) return TileStep{0, true, true, axis.start(0, true), axis.length(), Dim(0), Dim(0)};
    const auto count = axis.count.traced_value();   // (positions only)
    const bool last = i + 1 == count;
    TileStep step;
    step.index = i;
    step.first = i == 0;
    step.last = last;
    step.start = !last && 2 * i > count - 2 ? (axis.count - (count - i)) * axis.stride : axis.start(i, last);
    step.length = axis.length();
    step.before = i == 0 ? Dim(0) : axis.overlap_after(last);
    step.after = last ? Dim(0) : axis.overlap_after(i + 2 == count);
    return step;
}
}

void plan_tiles(const std::string& name, const foxburrow::TileAxis& axis,
                const std::function<void(const TileStep&)>& body) {
    if (axis.single) {
        body(axis_step(axis, 0));
        return;
    }
    plan_repeat(name, axis.count - 1, [&](std::int64_t i) { body(axis_step(axis, i)); });
    body(axis_step(axis, axis.count.traced_value() - 1));
}

void plan_tile_groups(const std::string& name, const foxburrow::TileAxis& ys, const foxburrow::TileAxis& xs,
                      std::int64_t batch, const std::function<void(const Dim& length,
                                                                   const std::vector<TileCell>& cells)>& body) {
    const auto columns = xs.count.traced_value();   // (positions only)
    plan_chunks(name, ys.count * xs.count, Dim(std::max<std::int64_t>(1, batch)),
                [&](const Dim& start, const Dim& length) {
        std::vector<TileCell> cells;
        const auto first = start.traced_value(), n = length.traced_value();
        cells.reserve(static_cast<std::size_t>(n));
        for (std::int64_t t = first; t < first + n; ++t)
            cells.push_back(TileCell{axis_step(ys, t / columns), axis_step(xs, t % columns)});
        body(length, cells);
    }, RepeatPasses::InPlace);
    // (the standard tail, not the last row's groups: a group's allocations follow its length, never its tiles'
    // positions (the contract above), so the last row's groups repeat a middle one in all a plan counts and
    // only the shorter last group differs, inside the tail. Keeping the whole row ran a grid's every column:
    // an upscale's 1-pixel alternative, 1024 columns, traced 1025 RRDB forwards; glucose 2026-12-16, 31 s)
}

foxburrow::plan::PlanDraft draft_of(const foxburrow::StageResourcePlan& plan) {
    foxburrow::plan::PlanDraft draft;
    draft.plan = plan;
    draft.traced_plan = &plan;
    return draft;
}

}  // namespace fb

// ---- the hand-written plans' simulation on PlanTrace (resource_liveness.hpp) ---------------------------------
namespace foxburrow {

std::vector<ResourceLiveness::Value> ResourceLiveness::workspaces(std::span<const std::size_t> sizes) {
    // (as MetaOperatorPlanningScope::workspaces charges them: held in the simulation, and their sum the plan's
    // library workspace at least; the one finish subtracts it from the peak once)
    auto* scope = MetaOperatorPlanningScope::current();
    if (!scope) throw std::logic_error("a simulated operator's workspaces outside MetaOperatorPlanningScope");
    std::vector<Value> made;
    made.reserve(sizes.size());
    auto* trace = plan::PlanTrace::active();
    std::size_t total = 0;
    for (const auto bytes : sizes) {
        total = checked_resource_add(total, aligned_device_tensor_bytes(bytes));
        if (bytes > static_cast<std::size_t>(INT64_MAX)) throw std::overflow_error("operator workspace extent overflow");
        made.push_back(tensor({static_cast<std::int64_t>(bytes)}, c10::kByte));
        const auto& link = made.back().storage->link;
        if (trace && link.linked) trace->note_workspace(link.id);
    }
    scope->plan().library_workspace_bytes = std::max(scope->plan().library_workspace_bytes, total);
    return made;
}

void ResourceLiveness::finish(StageResourcePlan& plan, std::size_t output) const {
    plan::PlanDraft draft;
    draft.plan = plan;
    finish(draft, plan::Dim(static_cast<std::int64_t>(output)));
    const bool complete = plan.complete;
    plan = std::move(draft.plan);
    plan.complete = complete;
}

void ResourceLiveness::finish(plan::PlanDraft& draft, const plan::Dim& output) const {
    fb::finish_simulation(draft, state_->serial, kAlignment, state_->pool.capture(), state_->pool.peak(),
                          state_->pool.pool(), output);
}

}  // namespace foxburrow
