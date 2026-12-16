#pragma once

#include "foxburrow/plan_dim.hpp"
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
// A hand-written plan's reduce_tensor over `axis` of a contiguous tensor of `shape` and `dtype`, under the
// MetaOperatorPlanningScope of its plan: the "reduction" operator use (its operator's invocations and compute
// added), its staging buffers held in the simulation step by step as the kernel holds them (each step's freed
// before the next), noted as the use's workspaces, and the accumulator funded. The output is the caller's.
void simulated_reduction(ResourceLiveness& memory, const std::vector<plan::Dim>& shape, int axis,
                         c10::ScalarType dtype);
at::Tensor reduce_tensor(const at::Tensor& input, int axis,
                        Fp32Reduction operation, bool keepdim = false);
at::Tensor reduce_fp32(const at::Tensor& input, int axis,
                      Fp32Reduction operation, bool keepdim = false);

// The installed CUDA reductions (sum, mean, vector norm) take staging buffers
// from the allocator besides their output whenever one output is reduced by
// more than one block (gpu_reduce_kernel's global reduce): up to the input's
// element count in accumulator-sized elements. A Meta replay of the stock
// operator declares only the output.
//
// Inference code calls reduce_tensor above, which plans those buffers. A
// training step cannot: the autograd engine itself sums a broadcast operand's
// gradient back to its shape with the stock operator. While this scope is
// alive on a planning thread, the stock operators' Meta kernels replay the
// same buffers (shape and dtype of the result are the stock ones either way).
class StockReductionMirror {
public:
    StockReductionMirror() noexcept;
    ~StockReductionMirror();
    StockReductionMirror(const StockReductionMirror&) = delete;
    StockReductionMirror& operator=(const StockReductionMirror&) = delete;
private:
    bool previous_;
};

// Called once at boot, beside install_meta_operator_planning.
void install_meta_reduction_planning();
}
