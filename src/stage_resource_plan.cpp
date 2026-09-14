#include "foxburrow/stage_resource_plan.hpp"

#include "foxburrow/broker.hpp"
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

std::vector<StageResourcePlan> Stage::resource_plans(const Gpu& card) const {
    StageResourcePlan plan;
    plan.representation = op_tag();
    plan.retained_components = keep_set(card);
    plan.activation_bytes = expected_vram_cost(card);
    return {std::move(plan)};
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

StagePlanSelection select_stage_resource_plan(const Gpu& card,
    const std::vector<StageResourcePlan>& alternatives,
    std::size_t exact_resident_weight_bytes,
    const std::unordered_set<std::uint64_t>& protected_tokens) {
    StagePlanSelection best;
    best.total_cost_ms = std::numeric_limits<double>::infinity();
    bool found = false;
    for (const auto& plan : alternatives) {
        const auto total = plan.total_bytes();
        if (!card.can_ever_fit(total)) continue;
        const auto shared = std::min(exact_resident_weight_bytes, plan.resident_weights_bytes);
        const auto additional = total - std::min(total, shared);
        const auto deficit = card.would_need(additional);
        const auto evict_cost = stage_eviction_cost_ms(card, deficit, protected_tokens);
        const auto transferred = plan.h2d_bytes();
        const auto warm_credit = std::min(shared, plan.initial_h2d_bytes);
        const double cost = plan.compute_ms
            + stage_transfer_cost_ms(card, transferred - warm_credit) + evict_cost;
        const bool equal_simpler = cost == best.total_cost_ms &&
            std::pair{plan.streamed, plan.tiled()} < std::pair{best.plan.streamed, best.plan.tiled()};
        if (!found || cost < best.total_cost_ms || equal_simpler) {
            best = {plan, cost, deficit};
            found = true;
        }
    }
    if (!found) throw std::runtime_error("no stage resource alternative fits the physical device");
    return best;
}

StageResourcePlanScope::StageResourcePlanScope(std::shared_ptr<const StageResourcePlan> plan)
    : previous_(std::move(current_plan)) {
    current_plan = std::move(plan);
}
StageResourcePlanScope::~StageResourcePlanScope() { current_plan = std::move(previous_); }
std::shared_ptr<const StageResourcePlan> StageResourcePlanScope::current() { return current_plan; }

}  // namespace foxburrow
