#include "foxburrow/plan_access.hpp"
#include "foxburrow/plan_operator.hpp"
#include "foxburrow/plan_trace.hpp"
#include "foxburrow/reduction_plan.hpp"
#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/resource_liveness.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/meta_allocation_trace.hpp"

#include <ATen/ATen.h>
#include <ATen/TensorIterator.h>
#include <ATen/native/ReduceOpsUtils.h>
#include <ATen/native/SharedReduceOps.h>
#include <ATen/native/cuda/Reduce.cuh>
#include <ATen/ops/linalg_vector_norm_meta.h>
#include <ATen/ops/mean_meta.h>
#include <ATen/ops/sum_meta.h>
#include <c10/cuda/CUDAGuard.h>
#include <cub/device/device_scan.cuh>
#include <cuda/iterator>
#include <cuda/std/functional>
#include <torch/library.h>

#include <algorithm>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <vector>

namespace foxburrow {
namespace {
std::vector<std::int64_t> output_shape(
    const std::vector<std::int64_t>& shape, int axis) {
    if (shape.empty() || axis < -1 || axis >= static_cast<int>(shape.size()))
        throw std::invalid_argument("invalid reduction geometry");
    auto output = shape;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] <= 0) throw std::invalid_argument("empty reduction geometry");
        if (axis < 0 || static_cast<int>(i) == axis) output[i] = 1;
    }
    return output;
}
// The storage the installed CUDA reduction takes besides its output, in the kernel's order and lifetimes:
// a 64-bit-indexed iterator's fp32 accumulator (16-bit outputs), held while its 32-bit sub-iterators run,
// then each sub-iterator's global staging buffer and semaphores, made together and freed after it. One walk
// serves the Meta replay, the hand-written liveness, the workspace peak and the operator use's preparer.
// `make` receives the bytes the kernel asks for (unaligned) and returns what keeps them alive. The caller
// sets the CUDA device (the reduce configuration reads its properties).
using Held = std::shared_ptr<void>;
using MakeBuffers = std::function<Held(const std::vector<std::size_t>&)>;
template<class scalar_t>
void walk_storage(at::TensorIterator& iter, const MakeBuffers& make, bool outer = true) {
    Held accumulator;
    if (!iter.can_use_32bit_indexing()) {
        if (outer && (!std::is_same_v<scalar_t, float> && !std::is_same_v<scalar_t, double>)) {
            std::int64_t output_memory = iter.element_size(0);
            for (int dim = 0; dim < iter.ndim(); ++dim)
                output_memory = std::max(output_memory, iter.shape()[dim] * iter.strides(0)[dim]);
            accumulator = make({checked_resource_mul(
                static_cast<std::size_t>(output_memory / iter.element_size(0)), sizeof(float))});
        }
        for (auto& sub : iter.with_32bit_indexing()) walk_storage<scalar_t>(sub, make, false);
        return;
    }
    const auto config = at::native::setReduceConfig<std::conditional_t<std::is_same_v<scalar_t, double>, double, float>, scalar_t, 4>(iter);
    if (!config.should_global_reduce()) return;
    const auto buffers = make({static_cast<std::size_t>(config.global_memory_size()),
                               static_cast<std::size_t>(config.semaphore_size())});
}
// False for a dtype the reductions do not plan (integer and boolean).
bool walk_reduction_storage(at::TensorIterator& iter, c10::ScalarType dtype, const MakeBuffers& make) {
    switch (dtype) {
        case at::kDouble: walk_storage<double>(iter, make); return true;
        case at::kFloat: walk_storage<float>(iter, make); return true;
        case at::kHalf: walk_storage<at::Half>(iter, make); return true;
        case at::kBFloat16: walk_storage<at::BFloat16>(iter, make); return true;
        default: return false;
    }
}
// The peak of that storage (aligned as device tensors).
std::size_t workspace_for(at::TensorIterator& iter, c10::ScalarType dtype) {
    auto live = std::make_shared<std::size_t>(0);
    std::size_t peak = 0;
    const auto ok = walk_reduction_storage(iter, dtype, [&](const std::vector<std::size_t>& bytes) -> Held {
        std::size_t total = 0;
        for (const auto b : bytes) total = checked_resource_add(total, aligned_device_tensor_bytes(b));
        *live = checked_resource_add(*live, total);
        peak = std::max(peak, *live);
        return Held(nullptr, [live, total](void*) { *live -= total; });
    });
    if (!ok) throw std::invalid_argument("planned reduction dtype is unsupported");
    return peak;
}
// The Meta replay: the buffers made through the planning scope (inside the caller's operator use).
void replay_meta_storage(MetaOperatorPlanningScope& scope, at::TensorIterator& iter, c10::ScalarType dtype) {
    walk_reduction_storage(iter, dtype, [&](const std::vector<std::size_t>& bytes) -> Held {
        return std::make_shared<std::vector<at::Tensor>>(scope.workspaces(bytes));
    });
}

// The "reduction" operator use: geometry [rank, sizes, strides] of the reduced tensor; flags [form (0 a
// reduce_tensor over `axis`, 1 a stock reduction over a dim list), dtype in, dtype out, keepdim, axis or
// the dim list's length (-1: all), dims...]. The preparer builds the same iterator on Meta and walks it.
struct ReductionGeometry {
    plan::Shape geometry;
    std::vector<std::int64_t> flags;
};
// (the one layout of the geometry: [rank, sizes, strides])
ReductionGeometry reduction_geometry_of(const plan::Shape& sizes, const plan::Shape& strides,
                                        std::vector<std::int64_t> flags) {
    ReductionGeometry g;
    g.geometry.emplace_back(static_cast<std::int64_t>(sizes.size()));
    g.geometry.insert(g.geometry.end(), sizes.begin(), sizes.end());
    g.geometry.insert(g.geometry.end(), strides.begin(), strides.end());
    g.flags = std::move(flags);
    return g;
}
ReductionGeometry reduction_geometry(const at::Tensor& self, std::vector<std::int64_t> flags) {
    auto* trace = plan::PlanTrace::active();
    return reduction_geometry_of(fb::shape(self), trace ? trace->layout_of(self).strides
                                                        : plan::constant_shape(self.strides().vec()),
                                 std::move(flags));
}
at::TensorIterator stock_iterator(const at::Tensor& self, const at::Tensor& output, at::OptionalIntArrayRef dim,
                                  bool keepdim, at::Tensor& read);
plan::PreparedUse prepare_reduction_use(int cuda_index, std::span<const std::int64_t> g,
                                        std::span<const std::int64_t> f) {
    if (g.empty() || f.size() < 5) throw std::invalid_argument("reduction use: malformed geometry");
    const auto rank = static_cast<std::size_t>(g[0]);
    if (g.size() != 1 + 2 * rank) throw std::invalid_argument("reduction use: malformed geometry");
    const std::vector<std::int64_t> sizes(g.begin() + 1, g.begin() + 1 + static_cast<std::ptrdiff_t>(rank));
    const std::vector<std::int64_t> strides(g.begin() + 1 + static_cast<std::ptrdiff_t>(rank), g.end());
    const auto in = static_cast<c10::ScalarType>(f[1]), out = static_cast<c10::ScalarType>(f[2]);
    const bool keepdim = f[3] != 0;
    const c10::cuda::CUDAGuard device(cuda_index);
    const auto meta = at::TensorOptions().device(at::kMeta);
    const auto self = at::empty_strided(sizes, strides, meta.dtype(in));
    plan::PreparedUse use;
    use.invocations = 0;
    const auto collect = [&](const std::vector<std::size_t>& bytes) -> Held {
        use.workspaces.insert(use.workspaces.end(), bytes.begin(), bytes.end());
        return {};
    };
    if (f[0] == 0) {
        auto output = at::empty(output_shape(sizes, static_cast<int>(f[4])), meta.dtype(in));
        auto iter = at::TensorIterator::reduce_op(output, self);
        walk_reduction_storage(iter, in, collect);
        use.funding = workspace_for(iter, in);
    } else {
        std::vector<std::int64_t> dims;
        if (f[4] >= 0) dims.assign(f.begin() + 5, f.end());
        if (f[4] >= 0 && dims.size() != static_cast<std::size_t>(f[4])) throw std::invalid_argument("reduction use: dims");
        const at::OptionalIntArrayRef dim = f[4] >= 0 ? at::OptionalIntArrayRef(dims) : at::OptionalIntArrayRef();
        const auto mask = at::native::make_dim_mask(dim, self.dim());
        std::vector<std::int64_t> reduced;
        for (std::size_t d = 0; d < rank; ++d) {
            if (!mask[d]) reduced.push_back(sizes[d]);
            else if (keepdim) reduced.push_back(1);
        }
        const auto output = at::empty(reduced, meta.dtype(out));
        at::Tensor read;
        auto iter = stock_iterator(self, output, dim, keepdim, read);
        walk_reduction_storage(iter, read.scalar_type(), collect);
        use.funding = workspace_for(iter, read.scalar_type());
    }
    // (the accumulator and the largest sub-iterator's buffers: each sub-iterator's are freed before the next)
    use.funding_is_peak = true;
    return use;
}

template<class scalar_t>
void execute_mean(at::TensorIterator& iter, double factor) {
    using accumulator = std::conditional_t<std::is_same_v<scalar_t, double>, double, float>;
    at::native::gpu_reduce_kernel<scalar_t, scalar_t>(iter,
        at::native::MeanOps<scalar_t, accumulator, accumulator, scalar_t>{static_cast<accumulator>(factor)});
}

}

std::size_t reduction_workspace(int cuda_index,
    const std::vector<std::int64_t>& shape, int axis, c10::ScalarType dtype) {
    MetaAllocationTracePause descriptor_trace;
    const c10::cuda::CUDAGuard guard(cuda_index);
    const auto options = at::TensorOptions().device(at::kMeta).dtype(dtype);
    const auto input = at::empty(shape, options);
    auto output = at::empty(output_shape(shape, axis), options);
    auto iter = at::TensorIterator::reduce_op(output, input);
    return workspace_for(iter, dtype);
}
std::size_t fp32_reduction_workspace(int cuda_index,
    const std::vector<std::int64_t>& shape, int axis) {
    return reduction_workspace(cuda_index, shape, axis, at::kFloat);
}

void simulated_reduction(ResourceLiveness& memory, const std::vector<plan::Dim>& shape, int axis,
                         c10::ScalarType dtype) {
    auto* scope = MetaOperatorPlanningScope::current();
    if (!scope) throw std::logic_error("a simulated reduction outside MetaOperatorPlanningScope");
    // (reduce_tensor's use, of a dense tensor: flags [form 0, dtype in, out, keepdim, axis])
    const auto g = reduction_geometry_of(shape, plan::contiguous_strides(shape),
        {0, static_cast<std::int64_t>(dtype), static_cast<std::int64_t>(dtype), 0, axis});
    plan::OperatorUseScope use("reduction", g.geometry, g.flags);
    // The kernel's steps, from Meta descriptors (never the plan's tensors: paused): each step's buffers and when
    // the walk lets them go (an accumulator is held across the sub-iterators' steps), replayed below in order.
    std::vector<std::vector<std::size_t>> steps;
    struct Event { bool made; std::size_t step; };
    std::vector<Event> events;
    {
        const plan::PlanTracePause untraced;
        const MetaAllocationTracePause descriptors;
        const c10::cuda::CUDAGuard guard(scope->cuda_index());
        const auto sizes = plan::traced_values(shape);
        const auto options = at::TensorOptions().device(at::kMeta).dtype(dtype);
        const auto input = at::empty(sizes, options);
        auto output = at::empty(output_shape(sizes, axis), options);
        auto iter = at::TensorIterator::reduce_op(output, input);
        const auto ok = walk_reduction_storage(iter, dtype, [&](const std::vector<std::size_t>& bytes) -> Held {
            const auto step = steps.size();
            steps.push_back(bytes);
            events.push_back({true, step});
            return Held(nullptr, [&events, step](void*) { events.push_back({false, step}); });
        });
        if (!ok) throw std::invalid_argument("planned reduction dtype is unsupported");
    }
    std::map<std::size_t, std::vector<ResourceLiveness::Value>> held;
    for (const auto& event : events) {
        if (event.made) held[event.step] = memory.workspaces(steps[event.step]);
        else held.erase(event.step);
    }
    scope->plan().library_workspace_bytes = std::max(scope->plan().library_workspace_bytes, use.prepared().funding);
}

at::Tensor reduce_tensor(const at::Tensor& input, int axis,
                      Fp32Reduction operation, bool keepdim) {
    if (input.is_meta()) {
        auto* scope = MetaOperatorPlanningScope::current();
        if (!scope || !input.is_contiguous())
            throw std::logic_error("Meta reduction lacks physical-device planning context");
        const auto dtype = input.scalar_type();
        if (dtype != at::kDouble && dtype != at::kFloat && dtype != at::kHalf && dtype != at::kBFloat16)
            throw std::invalid_argument("planned reduction dtype is unsupported");
        auto shape = fb::shape(input);   // (Dims: formulas inside a PlanTrace)
        for (std::size_t i = 0; i < shape.size(); ++i)
            if (axis < 0 || static_cast<int>(i) == axis) shape[i] = plan::Dim(1);
        (void)output_shape(input.sizes().vec(), axis);   // (checks the geometry)
        auto output = fb::empty(shape, input.options());
        const auto g = reduction_geometry(input, {0, static_cast<std::int64_t>(dtype), static_cast<std::int64_t>(dtype), 0, axis});
        plan::OperatorUseScope use("reduction", g.geometry, g.flags);
        {
            auto iter = at::TensorIterator::reduce_op(output, input);
            const c10::cuda::CUDAGuard device(scope->cuda_index());
            // (the run checks its workspace against this: the accumulator and the largest sub-iterator's
            // buffers at once, as the kernel holds them)
            scope->plan().library_workspace_bytes =
                std::max(scope->plan().library_workspace_bytes, workspace_for(iter, dtype));
            replay_meta_storage(*scope, iter, dtype);
        }
        if (keepdim) return output;
        return axis < 0 ? output.reshape({}) : output.squeeze(axis);
    }
    if (!input.is_cuda() || !input.is_contiguous())
        throw std::invalid_argument("planned reduction requires contiguous CUDA input");
    const c10::cuda::CUDAGuard guard(input.device());
    const auto shape = input.sizes().vec();
    auto output = at::empty(output_shape(shape, axis), input.options());
    auto iter = at::TensorIterator::reduce_op(output, input);
    const auto workspace = workspace_for(iter, input.scalar_type());
    const auto plan = StageResourcePlanScope::current();
    if (!plan || !plan->complete || workspace > plan->library_workspace_bytes)
        throw std::logic_error("reduction workspace is absent from committed stage plan");
    if (operation == Fp32Reduction::NormTwo) {
        if (input.scalar_type() == at::kFloat) at::native::gpu_reduce_kernel<float, float>(iter, at::native::NormTwoOps<float>{});
        else if (input.scalar_type() == at::kDouble) at::native::gpu_reduce_kernel<double, double>(iter, at::native::NormTwoOps<double>{});
        else throw std::invalid_argument("NormTwo requires fp32 or fp64 input");
    } else {
        const double factor = operation == Fp32Reduction::Mean
            ? 1.0 / static_cast<double>(input.numel() / output.numel()) : 1.0;
        if (input.scalar_type() == at::kDouble) execute_mean<double>(iter, factor);
        else if (input.scalar_type() == at::kFloat) execute_mean<float>(iter, factor);
        else if (input.scalar_type() == at::kHalf) execute_mean<at::Half>(iter, factor);
        else if (input.scalar_type() == at::kBFloat16) execute_mean<at::BFloat16>(iter, factor);
        else throw std::invalid_argument("planned reduction dtype is unsupported");
    }
    if (keepdim) return output;
    if (axis < 0) return output.reshape({});
    return output.squeeze(axis);
}
namespace {

thread_local bool mirror_stock_reductions = false;

// A structured operator's own Meta function, with its output created the way
// the generated Meta kernel creates it: shape and dtype are the stock ones by
// construction.
template <class Structured>
struct StockMeta final : Structured {
    at::Tensor output;
    void set_output_strided(std::int64_t, at::IntArrayRef sizes, at::IntArrayRef strides,
                            at::TensorOptions options) override {
        create(sizes, strides, options);
    }
    void set_output_raw_strided(std::int64_t, at::IntArrayRef sizes, at::IntArrayRef strides,
                                at::TensorOptions options) override {
        create(sizes, strides, options);
    }
    const at::Tensor& maybe_get_output(std::int64_t) override { return output; }
private:
    void create(at::IntArrayRef sizes, at::IntArrayRef strides, const at::TensorOptions& options) {
        const auto meta = options.device(at::kMeta);
        output = strides.empty() ? at::empty(sizes, meta) : at::empty_strided(sizes, strides, meta);
    }
};

// The iterator the installed CUDA reduction builds: make_reduction_from_out_ty reads a 16-bit input summed
// into fp32 as it is; any other dtype change is a cast first (`read` keeps it).
at::TensorIterator stock_iterator(const at::Tensor& self, const at::Tensor& output, at::OptionalIntArrayRef dim,
                                  bool keepdim, at::Tensor& read) {
    const auto in = self.scalar_type(), out = output.scalar_type();
    const bool low_precision = in == at::kHalf || in == at::kBFloat16;
    read = (low_precision && out == at::kFloat) || in == out ? self : self.to(out);
    const auto mask = at::native::make_dim_mask(dim, self.dim());
    auto viewed = at::native::review_reduce_result(output, static_cast<int>(self.dim()), mask, keepdim);
    return at::TensorIterator::reduce_op(viewed, read);
}

// The storage the installed CUDA reduction takes besides its output, replayed into the planning trace
// inside a "reduction" operator use: the cast of the input when the kernel cannot read it directly, then
// the kernel's staging buffers.
void replay_stock_reduction(const at::Tensor& self, const at::Tensor& output,
                            at::OptionalIntArrayRef dim, bool keepdim) {
    auto* scope = MetaOperatorPlanningScope::current();
    if (!scope || !mirror_stock_reductions || !self.numel() || !output.numel()) return;
    const auto in = self.scalar_type(), out = output.scalar_type();
    const bool low_precision = in == at::kHalf || in == at::kBFloat16;
    const auto read_dtype = (low_precision && out == at::kFloat) || in == out ? in : out;
    if (read_dtype != at::kDouble && read_dtype != at::kFloat && read_dtype != at::kHalf && read_dtype != at::kBFloat16)
        return;   // integer and boolean reductions are not mirrored
    std::vector<std::int64_t> flags{1, static_cast<std::int64_t>(in), static_cast<std::int64_t>(out), keepdim ? 1 : 0};
    if (dim) {
        flags.push_back(static_cast<std::int64_t>(dim->size()));
        flags.insert(flags.end(), dim->begin(), dim->end());
    } else {
        flags.push_back(-1);
    }
    const auto g = reduction_geometry(self, std::move(flags));
    plan::OperatorUseScope use("reduction", g.geometry, g.flags);
    at::Tensor read;
    auto iter = stock_iterator(self, output, dim, keepdim, read);
    const c10::cuda::CUDAGuard device(scope->cuda_index());
    replay_meta_storage(*scope, iter, read.scalar_type());
}

at::Tensor sum_dim_meta(const at::Tensor& self, at::OptionalIntArrayRef dim, bool keepdim,
                        std::optional<at::ScalarType> dtype) {
    StockMeta<at::meta::structured_sum_dim_IntList> stock;
    stock.meta(self, dim, keepdim, dtype);
    replay_stock_reduction(self, stock.output, dim, keepdim);
    return stock.output;
}

at::Tensor mean_dim_meta(const at::Tensor& self, at::OptionalIntArrayRef dim, bool keepdim,
                         std::optional<at::ScalarType> dtype) {
    StockMeta<at::meta::structured_mean_dim> stock;
    stock.meta(self, dim, keepdim, dtype);
    replay_stock_reduction(self, stock.output, dim, keepdim);
    return stock.output;
}

at::Tensor vector_norm_meta(const at::Tensor& self, const at::Scalar& ord, at::OptionalIntArrayRef dim,
                            bool keepdim, std::optional<at::ScalarType> dtype) {
    StockMeta<at::meta::structured_linalg_vector_norm> stock;
    stock.meta(self, ord, dim, keepdim, dtype);
    replay_stock_reduction(self, stock.output, dim, keepdim);
    return stock.output;
}

}  // namespace

StockReductionMirror::StockReductionMirror() noexcept : previous_(mirror_stock_reductions) {
    mirror_stock_reductions = true;
}
StockReductionMirror::~StockReductionMirror() { mirror_stock_reductions = previous_; }

void install_meta_reduction_planning() {
    static auto implementation = std::make_unique<torch::Library>(torch::Library::IMPL,
        "aten", c10::DispatchKey::Meta, __FILE__, __LINE__);
    static std::once_flag installed;
    std::call_once(installed, [] {
        plan::register_operator_kind("reduction", prepare_reduction_use);
        implementation->impl("sum.dim_IntList", TORCH_FN(sum_dim_meta));
        implementation->impl("mean.dim", TORCH_FN(mean_dim_meta));
        implementation->impl("linalg_vector_norm", TORCH_FN(vector_norm_meta));
    });
}

at::Tensor reduce_fp32(const at::Tensor& input, int axis,
                      Fp32Reduction operation, bool keepdim) {
    if (input.scalar_type() != at::kFloat)
        throw std::invalid_argument("fp32 reduction requires fp32 input");
    return reduce_tensor(input, axis, operation, keepdim);
}

}

namespace fb {
// cub::DeviceScan::InclusiveSumByKey's temp storage over `items` uint32 keys and values: what PyTorch's mbtopk
// scans withinKCounts and kthCounts with (at::cuda::cub::inclusive_sum_by_key, CUB_WRAPPER: the size query,
// then a caching-allocator block). Asked of CUB itself on the card (its dispatch tunes per architecture). The
// keys there are a transform of a counting iterator; the storage depends only on the value types and count.
std::size_t topk_scan_storage_bytes(std::int64_t items, int cuda_index) {
    if (items <= 0) return 0;
    if (items > std::numeric_limits<int>::max()) throw std::invalid_argument("topk scan: more than INT_MAX items");
    const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(cuda_index));
    std::size_t bytes = 0;
    C10_CUDA_CHECK(cub::DeviceScan::InclusiveSumByKey(nullptr, bytes, ::cuda::counting_iterator<std::uint32_t>(0),
        static_cast<const std::uint32_t*>(nullptr), static_cast<std::uint32_t*>(nullptr), static_cast<int>(items),
        ::cuda::std::equal_to<>(), cudaStream_t{}));
    return bytes;
}
}  // namespace fb

