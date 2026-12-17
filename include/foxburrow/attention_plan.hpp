#pragma once

#include <ATen/core/Tensor.h>
#include <c10/core/ScalarType.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace foxburrow {

struct AttentionGeometry {
    std::int64_t batch = 1, heads = 1, kv_heads = 1;
    std::int64_t query_tokens = 0, key_tokens = 0;
    std::int64_t query_width = 0, value_width = 0;
    c10::ScalarType dtype = c10::ScalarType::Half;
    bool causal = false, has_mask = false, boolean_mask = false, gqa = false;
    std::vector<std::int64_t> mask_shape;
    // Storage for normalizing non-contiguous inputs is explicitly funded.
    bool normalize_inputs = true;
    bool requires_lse = false;
    // A training request's `deterministic` (train::DeterministicScope): the
    // memory-efficient backend is not offered.
    bool deterministic = false;
};

enum class AttentionBackend { Empty, Flash, Efficient, Math };

class AttentionPlan final {
public:
    const AttentionGeometry& geometry() const noexcept { return geometry_; }
    int device() const noexcept { return device_; }
    AttentionBackend backend() const noexcept { return backend_; }
    std::size_t workspace_bytes() const noexcept { return workspace_; }
    std::size_t output_bytes() const noexcept { return output_; }
    const std::vector<std::size_t>& storage_allocations() const noexcept { return allocations_; }
    std::int64_t query_tile() const noexcept { return query_tile_; }
    bool matches(int device, const AttentionGeometry& geometry) const noexcept;
    at::Tensor execute(const at::Tensor& q, const at::Tensor& k,
                       const at::Tensor& v, const std::optional<at::Tensor>& mask,
                       std::optional<double> scale) const;
private:
    int device_ = -1;
    AttentionGeometry geometry_;
    AttentionBackend backend_ = AttentionBackend::Math;
    std::size_t workspace_ = 0, output_ = 0;
    std::vector<std::size_t> allocations_;
    std::int64_t query_tile_ = 0;
    std::int64_t requested_tile_ = 0;   // the stage's query tile (0: none): the Math loop's tile on Dims
    friend std::shared_ptr<const AttentionPlan> prepare_attention(
        int, const AttentionGeometry&, std::int64_t);
};

std::shared_ptr<const AttentionPlan> prepare_attention(
    int cuda_index, const AttentionGeometry& geometry, std::int64_t query_tile = 0);

// Production attention executes the already committed backend and geometry.
// Dropout is unsupported for inference; no backend changes after admission.
at::Tensor managed_attention(const at::Tensor& query, const at::Tensor& key,
    const at::Tensor& value, const std::optional<at::Tensor>& mask = {},
    double dropout = 0.0, bool causal = false,
    std::optional<double> scale = {}, bool gqa = false);

// Registers the "attention" operator use (plan_operator.hpp): called once by install_meta_operator_planning.
void register_attention_use();

std::pair<at::Tensor, at::Tensor> managed_flash_attention_lse(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    bool causal, std::optional<double> scale = {});

// Metadata from the installed native efficient-attention kernel templates.
// No kernel is launched and no device allocation is performed by this query.
struct EfficientAttentionStorage {
    bool supported = false;
    bool accumulator = false;
};
EfficientAttentionStorage efficient_attention_storage(
    int cuda_index, c10::ScalarType dtype, std::int64_t query_width,
    std::int64_t value_width, std::int64_t query_tokens,
    std::int64_t key_tokens, bool has_mask);

// The same for the native backward (K-12): the kernel the installed
// dispatcher takes for this geometry -- its candidates in its order, its
// compatibility tests, its key-splitting heuristic -- and from that kernel's
// own parameter block what the operator allocates around the launch: whether
// the kernel computes the output-gradient dot product itself (the operator
// otherwise forms it with stock operators on the host side of the launch),
// and the bytes of its accumulation workspace. No dropout, no variable
// lengths; q, k and v dense in [batch, heads, tokens, width].
struct EfficientAttentionBackwardStorage {
    bool supported = false;
    bool kernel_computes_delta = false;
    std::int64_t workspace_bytes = 0;
};
EfficientAttentionBackwardStorage efficient_attention_backward_storage(
    int cuda_index, c10::ScalarType dtype, std::int64_t batch, std::int64_t heads,
    std::int64_t query_tokens, std::int64_t key_tokens, std::int64_t query_width,
    std::int64_t value_width);

}  // namespace foxburrow
