#pragma once

#include "foxburrow/stage_resource_plan.hpp"
#include <ATen/core/Tensor.h>

namespace foxburrow {

// Executes model expressions on storage-free Meta tensors while native
// operators prepare descriptors for the selected physical CUDA device.
// Construct metadata weights before starting the allocation trace; their
// physical representation belongs to the stage's separate weight declaration.
class MetaOperatorPlanningScope {
public:
    MetaOperatorPlanningScope(int cuda_index, StageResourcePlan& plan,
                              std::size_t workspace_limit);
    ~MetaOperatorPlanningScope();
    MetaOperatorPlanningScope(const MetaOperatorPlanningScope&) = delete;
    MetaOperatorPlanningScope& operator=(const MetaOperatorPlanningScope&) = delete;
    static MetaOperatorPlanningScope* current() noexcept;
    int cuda_index() const noexcept { return cuda_index_; }
    StageResourcePlan& plan() const noexcept { return plan_; }
    std::size_t workspace_limit() const noexcept { return workspace_limit_; }
    // Keep the returned tensor alive for the native workspace's actual scope.
    // The allocation trace includes it; subtract the reported library portion
    // once when splitting the final peak into activation/workspace fields.
    at::Tensor workspace(std::size_t bytes);
    std::vector<at::Tensor> workspaces(const std::vector<std::size_t>& bytes);
private:
    int cuda_index_;
    StageResourcePlan& plan_;
    std::size_t workspace_limit_;
    MetaOperatorPlanningScope* previous_;
};

void install_meta_operator_planning();

}  // namespace foxburrow
