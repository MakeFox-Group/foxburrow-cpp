#include "foxburrow/stage_resource_plan.hpp"

#include "foxburrow/broker.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/demand_tracker.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/pcie_topology.hpp"
#include "foxburrow/stage.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace foxburrow {
namespace {
thread_local std::shared_ptr<const StageResourcePlan> current_plan;
}

std::vector<StageResourcePlan> Stage::resource_plans(
    const Gpu& card, const std::vector<torch::Tensor>&) const {
    StageResourcePlan plan;
    plan.representation = op_tag();
    plan.retained_components = keep_set(card);
    plan.activation_bytes = expected_vram_cost(card);
    return {std::move(plan)};
}

std::vector<StageResourcePlan> Stage::resource_plans_for_inputs(
    const Gpu& card, const std::vector<torch::Tensor>& inputs) const {
    auto plans = resource_plans(card, inputs);
    std::unordered_set<const void*> retained;
    std::size_t retained_bytes = 0, copy_bytes = 0;
    for (std::size_t index = 0; index < inputs.size(); ++index) {
        const auto& input = inputs[index];
        if (!input.defined() || input.numel() == 0) continue;
        if (input.device() == card.device()) {
            const auto storage = input.storage();
            if (retained.insert(storage.unsafeGetStorageImpl()).second)
                retained_bytes = checked_resource_add(retained_bytes, storage.nbytes());
        } else if (input_device(card, index) == card.device()) {
            // Distinct bus inputs may be separate views of one source. Each
            // migration produces its own contiguous destination tensor.
            copy_bytes = checked_resource_add(copy_bytes, input.nbytes());
        }
    }
    for (auto& plan : plans) {
        plan.retained_input_bytes = checked_resource_add(plan.retained_input_bytes, retained_bytes);
        plan.input_copy_bytes = checked_resource_add(plan.input_copy_bytes, copy_bytes);
    }
    return plans;
}

double stage_transfer_cost_ms(const Gpu& card, std::size_t bytes) {
    if (!bytes) return 0.0;
    const auto& topology = PcieTopology::instance();
    const int device = card.cuda_index();
    const double ceiling = topology.leaf_ceiling_bpms(device);
    const double observed = broker_instance().switch_raw_low(topology.switch_of(device));
    const double bandwidth = observed > 0.0
        ? (ceiling > 0.0 ? std::min(observed, ceiling) : observed) : ceiling;
    if (!(bandwidth > 0.0) || !std::isfinite(bandwidth))
        return std::numeric_limits<double>::infinity();
    return static_cast<double>(bytes) / bandwidth;
}

double stage_eviction_cost_ms(const Gpu& card, std::size_t bytes,
    const std::unordered_set<std::uint64_t>& protected_tokens) {
    if (!bytes) return 0.0;
    struct Option { std::size_t bytes; double cost; };
    std::vector<Option> frontier{{0, 0.0}};
    const double now_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    for (const auto& row : card.residency_snapshot()) {
        if (!row.bytes || row.pinned || row.policy_pinned || protected_tokens.count(row.token))
            continue;
        const double reload = stage_transfer_cost_ms(card, row.bytes);
        const double demand = broker_instance().heat_bias_ms(row.label, now_ms, false);
        const double cost = reload + std::max(0.0, demand);
        const auto count = frontier.size();
        for (std::size_t i = 0; i < count; ++i) {
            if (frontier[i].bytes == bytes) continue;
            const auto freed = std::min(bytes,
                checked_resource_add(frontier[i].bytes, row.bytes));
            frontier.push_back({freed, frontier[i].cost + cost});
        }
        // Exact Pareto reduction: an option freeing at least as much for no
        // greater cost dominates the other for every remaining resident.
        std::sort(frontier.begin(), frontier.end(), [](const auto& a, const auto& b) {
            return a.bytes != b.bytes ? a.bytes > b.bytes : a.cost < b.cost;
        });
        double cheapest = std::numeric_limits<double>::infinity();
        std::size_t kept = 0;
        for (const auto& option : frontier) {
            if (option.cost < cheapest) {
                cheapest = option.cost;
                frontier[kept++] = option;
            }
        }
        frontier.resize(kept);
    }
    double cost = std::numeric_limits<double>::infinity();
    for (const auto& option : frontier)
        if (option.bytes >= bytes) cost = std::min(cost, option.cost);
    return cost;
}

std::optional<StagePlanSelection> select_stage_resource_plan(const Gpu& card,
    const std::vector<StageResourcePlan>& alternatives,
    std::size_t exact_resident_weight_bytes,
    const std::unordered_set<std::uint64_t>& protected_tokens) {
    auto* arena = fb::FbCudaAllocator::instance().arena(card.cuda_index());
    if (!arena) return std::nullopt;
    StagePlanSelection best;
    best.total_cost_ms = std::numeric_limits<double>::infinity();
    bool found = false;
    (void)exact_resident_weight_bytes;
    const auto residency = card.residency_snapshot();
    for (std::size_t index = 0; index < alternatives.size(); ++index) {
        const auto& plan = alternatives[index];
        if (!plan.complete) continue;
        std::vector<fb::VmmSpace::SharedAllocation> allocations;
        auto protected_here = protected_tokens;
        for (const auto& key : plan.retained_components) {
            if (!key.valid()) continue;
            for (const auto& row : residency) {
                if (!row.payload.valid() || row.payload != key.hash) continue;
                const auto refs = residency_of(card.cuda_index()).allocation_refs(row.token, row.payload);
                if (refs.empty()) continue;
                allocations.insert(allocations.end(), refs.begin(), refs.end());
                protected_here.insert(row.token);
                break;
            }
        }
        const fb::VmmSpace::ExecutionBudget budget{{plan.durable_bytes(), plan.workspace_bytes(), plan.external_bytes}};
        const auto projected = arena->project_execution(budget, allocations);
        if (!projected.valid) continue;
        const auto shared = std::min(projected.shared_bytes, plan.resident_weights_bytes);
        const auto deficit = projected.deficit_bytes;
        const auto evict_cost = stage_eviction_cost_ms(card, deficit, protected_here);
        const auto transferred = plan.h2d_bytes();
        const auto warm_credit = std::min(shared, plan.initial_h2d_bytes);
        const double transfer = stage_transfer_cost_ms(card, transferred - warm_credit);
        const double cost = plan.compute_ms + transfer + evict_cost;
        if (!std::isfinite(cost)) continue;
        const bool equal_simpler = cost == best.total_cost_ms &&
            std::pair{plan.streamed, plan.tiled()} < std::pair{best.plan.streamed, best.plan.tiled()};
        if (!found || cost < best.total_cost_ms || equal_simpler) {
            best = {plan, cost, deficit, index, shared, transfer, evict_cost};
            found = true;
        }
    }
    return found ? std::optional<StagePlanSelection>(std::move(best)) : std::nullopt;
}

StageResourcePlanScope::StageResourcePlanScope(std::shared_ptr<const StageResourcePlan> plan)
    : previous_(std::move(current_plan)) {
    current_plan = std::move(plan);
}
StageResourcePlanScope::~StageResourcePlanScope() { current_plan = std::move(previous_); }
std::shared_ptr<const StageResourcePlan> StageResourcePlanScope::current() { return current_plan; }

}  // namespace foxburrow
