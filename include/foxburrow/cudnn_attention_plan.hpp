#pragma once

#include <ATen/core/Tensor.h>
#include <memory>
#include <optional>

namespace foxburrow {
struct AttentionGeometry;

// A native, unmasked FP16/BF16 attention plan with workspace fixed before
// admission. Unsupported geometries return no plan during preparation only.
class CudnnAttentionPlan final : public std::enable_shared_from_this<CudnnAttentionPlan> {
public:
    ~CudnnAttentionPlan();
    std::size_t workspace_bytes() const noexcept;
    at::Tensor execute(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                       std::optional<double>) const;
private:
    struct Impl;
    explicit CudnnAttentionPlan(std::unique_ptr<Impl>);
    std::unique_ptr<Impl> impl_;
    friend std::shared_ptr<const CudnnAttentionPlan> prepare_cudnn_attention(
        int, const AttentionGeometry&);
};
std::shared_ptr<const CudnnAttentionPlan> prepare_cudnn_attention(
    int device, const AttentionGeometry& geometry);
}
