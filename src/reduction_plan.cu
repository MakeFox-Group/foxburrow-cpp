#include "foxburrow/reduction_plan.hpp"
#include "foxburrow/stage_resource_plan.hpp"

#include <ATen/ATen.h>
#include <ATen/TensorIterator.h>
#include <ATen/native/SharedReduceOps.h>
#include <ATen/native/cuda/Reduce.cuh>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <limits>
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
std::size_t iterator_workspace(at::TensorIterator& iter) {
    if (!iter.can_use_32bit_indexing()) {
        std::size_t peak = 0;
        for (auto& sub : iter.with_32bit_indexing())
            peak = std::max(peak, iterator_workspace(sub));
        return peak;
    }
    const auto config = at::native::setReduceConfig<float, float, 4>(iter);
    return checked_resource_add(static_cast<std::size_t>(config.global_memory_size()),
                                static_cast<std::size_t>(config.semaphore_size()));
}
}

std::size_t fp32_reduction_workspace(int cuda_index,
    const std::vector<std::int64_t>& shape, int axis) {
    const c10::cuda::CUDAGuard guard(cuda_index);
    const auto options = at::TensorOptions().device(at::kMeta).dtype(at::kFloat);
    const auto input = at::empty(shape, options);
    auto output = at::empty(output_shape(shape, axis), options);
    auto iter = at::TensorIterator::reduce_op(output, input);
    return iterator_workspace(iter);
}

at::Tensor reduce_fp32(const at::Tensor& input, int axis,
                      Fp32Reduction operation, bool keepdim) {
    if (!input.is_cuda() || input.scalar_type() != at::kFloat || !input.is_contiguous())
        throw std::invalid_argument("planned fp32 reduction requires contiguous CUDA fp32 input");
    const c10::cuda::CUDAGuard guard(input.device());
    const auto shape = input.sizes().vec();
    auto output = at::empty(output_shape(shape, axis), input.options());
    auto iter = at::TensorIterator::reduce_op(output, input);
    const auto workspace = iterator_workspace(iter);
    const auto plan = StageResourcePlanScope::current();
    if (!plan || !plan->complete || workspace > plan->library_workspace_bytes)
        throw std::logic_error("reduction workspace is absent from committed stage plan");
    if (operation == Fp32Reduction::NormTwo) {
        at::native::gpu_reduce_kernel<float, float>(iter, at::native::NormTwoOps<float>{});
    } else {
        const float factor = operation == Fp32Reduction::Mean
            ? 1.0f / static_cast<float>(input.numel() / output.numel()) : 1.0f;
        at::native::gpu_reduce_kernel<float, float>(iter, at::native::MeanOps<float>{factor});
    }
    if (keepdim) return output;
    if (axis < 0) return output.reshape({});
    return output.squeeze(axis);
}
}
