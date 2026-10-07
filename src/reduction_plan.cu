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
#include <torch/library.h>

#include <algorithm>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>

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
template<class scalar_t>
std::size_t iterator_workspace(at::TensorIterator& iter, bool outer = true) {
    if (!iter.can_use_32bit_indexing()) {
        std::size_t accumulator = 0;
        if (outer && (!std::is_same_v<scalar_t, float> && !std::is_same_v<scalar_t, double>)) {
            std::int64_t output_memory = iter.element_size(0);
            for (int dim = 0; dim < iter.ndim(); ++dim)
                output_memory = std::max(output_memory, iter.shape()[dim] * iter.strides(0)[dim]);
            accumulator = aligned_device_tensor_bytes(checked_resource_mul(
                static_cast<std::size_t>(output_memory / iter.element_size(0)), sizeof(float)));
        }
        std::size_t peak = 0;
        for (auto& sub : iter.with_32bit_indexing())
            peak = std::max(peak, iterator_workspace<scalar_t>(sub, false));
        return checked_resource_add(accumulator, peak);
    }
    const auto config = at::native::setReduceConfig<std::conditional_t<std::is_same_v<scalar_t, double>, double, float>, scalar_t, 4>(iter);
    if (!config.should_global_reduce()) return 0;
    return checked_resource_add(aligned_device_tensor_bytes(config.global_memory_size()),
                                aligned_device_tensor_bytes(config.semaphore_size()));
}
std::size_t workspace_for(at::TensorIterator& iter, c10::ScalarType dtype) {
    if (dtype == at::kDouble) return iterator_workspace<double>(iter);
    if (dtype == at::kFloat) return iterator_workspace<float>(iter);
    if (dtype == at::kHalf) return iterator_workspace<at::Half>(iter);
    if (dtype == at::kBFloat16) return iterator_workspace<at::BFloat16>(iter);
    throw std::invalid_argument("planned reduction dtype is unsupported");
}
template<class scalar_t>
void replay_iterator(ResourceLiveness& memory, at::TensorIterator& iter, bool outer = true) {
    ResourceLiveness::Value accumulator;
    if (!iter.can_use_32bit_indexing()) {
        if (outer && (!std::is_same_v<scalar_t, float> && !std::is_same_v<scalar_t, double>)) {
            std::int64_t output_memory = iter.element_size(0);
            for (int dim = 0; dim < iter.ndim(); ++dim)
                output_memory = std::max(output_memory, iter.shape()[dim] * iter.strides(0)[dim]);
            accumulator = memory.tensor({output_memory / iter.element_size(0)}, c10::kFloat);
        }
        for (auto& sub : iter.with_32bit_indexing()) replay_iterator<scalar_t>(memory, sub, false);
        return;
    }
    const auto config = at::native::setReduceConfig<std::conditional_t<std::is_same_v<scalar_t, double>, double, float>, scalar_t, 4>(iter);
    if (!config.should_global_reduce()) return;
    const auto global = memory.tensor({static_cast<std::int64_t>(config.global_memory_size())}, c10::kByte);
    const auto semaphores = memory.tensor({static_cast<std::int64_t>(config.semaphore_size())}, c10::kByte);
}
template<class scalar_t>
void replay_meta_iterator(MetaOperatorPlanningScope& scope, at::TensorIterator& iter, bool outer = true) {
    at::Tensor accumulator;
    if (!iter.can_use_32bit_indexing()) {
        if (outer && (!std::is_same_v<scalar_t, float> && !std::is_same_v<scalar_t, double>)) {
            std::int64_t output_memory = iter.element_size(0);
            for (int dim = 0; dim < iter.ndim(); ++dim)
                output_memory = std::max(output_memory, iter.shape()[dim] * iter.strides(0)[dim]);
            accumulator = scope.workspace(checked_resource_mul(
                static_cast<std::size_t>(output_memory / iter.element_size(0)), sizeof(float)));
        }
        for (auto& sub : iter.with_32bit_indexing()) replay_meta_iterator<scalar_t>(scope, sub, false);
        return;
    }
    const c10::cuda::CUDAGuard device(scope.cuda_index());
    const auto config = at::native::setReduceConfig<std::conditional_t<std::is_same_v<scalar_t, double>, double, float>, scalar_t, 4>(iter);
    if (config.should_global_reduce()) {
        const auto buffers = scope.workspaces({static_cast<std::size_t>(config.global_memory_size()),
                                               static_cast<std::size_t>(config.semaphore_size())});
        (void)buffers;
    }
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

void trace_reduction_storage(ResourceLiveness& memory, int cuda_index,
    const std::vector<std::int64_t>& shape, int axis, c10::ScalarType dtype) {
    MetaAllocationTracePause descriptor_trace;
    const c10::cuda::CUDAGuard guard(cuda_index);
    const auto options = at::TensorOptions().device(at::kMeta).dtype(dtype);
    const auto input = at::empty(shape, options);
    auto output = at::empty(output_shape(shape, axis), options);
    auto iter = at::TensorIterator::reduce_op(output, input);
    if (dtype == at::kDouble) replay_iterator<double>(memory, iter);
    else if (dtype == at::kFloat) replay_iterator<float>(memory, iter);
    else if (dtype == at::kHalf) replay_iterator<at::Half>(memory, iter);
    else if (dtype == at::kBFloat16) replay_iterator<at::BFloat16>(memory, iter);
    else throw std::invalid_argument("planned reduction dtype is unsupported");
}

at::Tensor reduce_tensor(const at::Tensor& input, int axis,
                      Fp32Reduction operation, bool keepdim) {
    if (input.is_meta()) {
        auto* scope = MetaOperatorPlanningScope::current();
        if (!scope || !input.is_contiguous())
            throw std::logic_error("Meta reduction lacks physical-device planning context");
        auto output = at::empty(output_shape(input.sizes().vec(), axis), input.options());
        auto iter = at::TensorIterator::reduce_op(output, input);
        {
            const c10::cuda::CUDAGuard device(scope->cuda_index());
            scope->plan().library_workspace_bytes = std::max(scope->plan().library_workspace_bytes,
                workspace_for(iter, input.scalar_type()));
        }
        if (input.scalar_type() == at::kDouble) replay_meta_iterator<double>(*scope, iter);
        else if (input.scalar_type() == at::kFloat) replay_meta_iterator<float>(*scope, iter);
        else if (input.scalar_type() == at::kHalf) replay_meta_iterator<at::Half>(*scope, iter);
        else if (input.scalar_type() == at::kBFloat16) replay_meta_iterator<at::BFloat16>(*scope, iter);
        else throw std::invalid_argument("planned reduction dtype is unsupported");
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

// The storage the installed CUDA reduction takes besides its output, replayed
// into the planning trace: the cast of the input when the kernel cannot read
// it directly, then the kernel's staging buffers (gpu_reduce_kernel).
void replay_stock_reduction(const at::Tensor& self, const at::Tensor& output,
                            at::OptionalIntArrayRef dim, bool keepdim) {
    auto* scope = MetaOperatorPlanningScope::current();
    if (!scope || !mirror_stock_reductions || !self.numel() || !output.numel()) return;
    const auto in = self.scalar_type(), out = output.scalar_type();
    const bool low_precision = in == at::kHalf || in == at::kBFloat16;
    // make_reduction_from_out_ty: a 16-bit input summed into fp32 is read as
    // it is; any other dtype change is a cast first.
    const auto read = (low_precision && out == at::kFloat) || in == out ? self : self.to(out);
    const auto mask = at::native::make_dim_mask(dim, self.dim());
    auto viewed = at::native::review_reduce_result(output, static_cast<int>(self.dim()), mask, keepdim);
    auto iter = at::TensorIterator::reduce_op(viewed, read);
    switch (read.scalar_type()) {
        case at::kDouble: replay_meta_iterator<double>(*scope, iter); break;
        case at::kFloat: replay_meta_iterator<float>(*scope, iter); break;
        case at::kHalf: replay_meta_iterator<at::Half>(*scope, iter); break;
        case at::kBFloat16: replay_meta_iterator<at::BFloat16>(*scope, iter); break;
        default: break;   // integer and boolean reductions are not mirrored
    }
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
