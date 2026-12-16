#pragma once
#include "foxburrow/attention_plan.hpp"
#include <memory>
namespace foxburrow {
struct SageAttentionPlan {
    int cuda_index = -1;
    AttentionGeometry geometry;
    bool return_lse = false;
    std::size_t reduction_workspace = 0;
    bool matches(int device, const AttentionGeometry& shape, bool lse) const noexcept;
};
std::shared_ptr<const SageAttentionPlan> prepare_sage_attention(
    int cuda_index, const AttentionGeometry& geometry, bool return_lse = false);
}
