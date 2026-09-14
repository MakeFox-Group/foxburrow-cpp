#pragma once

#include <torch/types.h>
#include <cstddef>
#include <vector>

namespace foxburrow {

class ResourceLiveness;

enum class Fp32Reduction { Sum, Mean, NormTwo };

// Geometry query and execution use the same installed reduction configuration.
// Axis -1 reduces all elements; other axes retain a unit dimension internally.
std::size_t fp32_reduction_workspace(int cuda_index,
    const std::vector<std::int64_t>& shape, int axis);
std::size_t reduction_workspace(int cuda_index,
    const std::vector<std::int64_t>& shape, int axis, c10::ScalarType dtype);
void trace_reduction_storage(ResourceLiveness& memory, int cuda_index,
    const std::vector<std::int64_t>& shape, int axis, c10::ScalarType dtype);
at::Tensor reduce_tensor(const at::Tensor& input, int axis,
                        Fp32Reduction operation, bool keepdim = false);
at::Tensor reduce_fp32(const at::Tensor& input, int axis,
                      Fp32Reduction operation, bool keepdim = false);
}
