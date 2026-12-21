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
// more than one block (gpu_reduce_kernel's global reduce: launch_reduce_kernel's
// buffer and semaphores, Reduce.cuh): up to the input's element count in
// accumulator-sized elements. The stock operators' Meta kernels, installed
// below, replay the same buffers in EVERY planning trace (a MetaOperatorPlanning
// scope): a trace that declared only the output let the run's buffers take the
// next planned instances of their sizes and put the stage's offsets walk out of
// step (9.6 (c5d): a strip's mean, its 512-byte semaphores on the next planned
// 512 bytes). This was once an opt-in scope for training steps (the autograd
// engine sums with the stock operator); inference calls them too (68 call
// sites), so the rule is the trace's, not the caller's. reduce_tensor plans its own (no stock
// call on Meta), so nothing is declared twice.
//
// Called once at boot, beside install_meta_operator_planning.
void install_meta_reduction_planning();
}
