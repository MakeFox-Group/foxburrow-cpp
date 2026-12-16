#pragma once

#include <ATen/core/Tensor.h>
#include <c10/core/ScalarType.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <vector>

namespace foxburrow {

// Metadata only: preparation never needs a tensor payload or uploaded weights.
// Empty stride arrays mean contiguous NCHW/NCDHW storage. Convolution vectors
// have one entry per spatial dimension; a scalar vector broadcasts to all.
struct ConvolutionGeometry {
    std::vector<std::int64_t> input_shape;
    std::vector<std::int64_t> weight_shape;
    std::vector<std::int64_t> input_strides;
    std::vector<std::int64_t> weight_strides;
    std::vector<std::int64_t> stride{1};
    std::vector<std::int64_t> padding{0};
    std::vector<std::int64_t> dilation{1};
    std::vector<std::int64_t> output_padding{0};
    c10::ScalarType dtype = c10::ScalarType::Half;
    std::int64_t groups = 1;
    std::int64_t input_alignment = 0;
    std::int64_t weight_alignment = 0;
    bool transposed = false;
    bool deterministic = false;
    bool allow_tf32 = false;
};

// Managed allocations have at least 32-byte base alignment. A view may
// reduce it; metadata can prove the same bound without touching GPU storage.
inline std::int64_t convolution_tensor_alignment(const at::Tensor& tensor) {
    return std::gcd(std::int64_t{32},
        (tensor.storage_offset() % 32) * static_cast<std::int64_t>(tensor.element_size()));
}

class ConvolutionPlan final : public std::enable_shared_from_this<ConvolutionPlan> {
public:
    std::size_t workspace_bytes() const noexcept;
    const std::vector<std::int64_t>& output_shape() const noexcept;
    const ConvolutionGeometry& geometry() const noexcept;
    // What it was prepared with (prepare_convolution): the workspace limit, and whether inside a measuring
    // kernel_tuning::Scope -- so a plan kept on disk is prepared again as it was (plan_cache_store).
    std::size_t workspace_limit() const noexcept;
    bool tuned() const noexcept;
    bool matches(int cuda_index, const ConvolutionGeometry& geometry) const;
    at::Tensor execute(const at::Tensor& input, const at::Tensor& weight) const;
    ~ConvolutionPlan();
    ConvolutionPlan(const ConvolutionPlan&) = delete;
    ConvolutionPlan& operator=(const ConvolutionPlan&) = delete;
private:
    struct Impl;
    explicit ConvolutionPlan(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
    friend std::shared_ptr<const ConvolutionPlan> prepare_convolution(
        int, const ConvolutionGeometry&, std::size_t);
};

// Selects and retains an executable cuDNN backend plan before allocating its
// output or workspace. The returned workspace size is queried from that exact
// plan. Identical geometry/device/limit shares metadata preparation.
std::shared_ptr<const ConvolutionPlan> prepare_convolution(
    int cuda_index, const ConvolutionGeometry& geometry, std::size_t workspace_limit);

// Called during boot to install the sole CUDA convolution implementation.
void install_managed_convolutions();

}  // namespace foxburrow
