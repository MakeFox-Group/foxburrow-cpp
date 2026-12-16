#pragma once

#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/pool_simulation.hpp"
#include "foxburrow/plan_dim.hpp"
#include "foxburrow/plan_trace.hpp"
#include <c10/core/ScalarType.h>

#include <algorithm>
#include <cassert>
#include <span>
#include <climits>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace foxburrow {

namespace plan { struct PlanDraft; }

// Metadata-only execution of tensor ownership. Copies of Value alias the same
// storage; replacing/destroying the last value releases it. Module planners
// mirror their actual forward expressions, so eager temporary lifetime follows
// the same C++ evaluation and scope rules as execution.
//
// A hand-written plan on PlanTrace (design §5.3): shapes are Dims, and while a trace records every tensor is
// recorded in it with its bytes' formula (detail::on_planned_allocate), counted in this simulation's own body;
// finish(draft, output) writes the plan's fields as expressions of that body, and workspaces(use) makes a
// library operator's workspaces as the open use's (OperatorUseScope).
class ResourceLiveness {
    struct State {
        plan::PoolSimulation pool;   // live, peak and the best-fit graph pool (the one simulation)
        // (the trace's structure, with no sizes in it: PlanStructureRecord)
        PlanStructureRecord structure{0, 0, 0, 0x9e3779b97f4a7c15ULL, 0};
        std::uint64_t serial = MetaAllocationTraceScope::new_serial();   // its body in a recording PlanTrace
    };
    struct Allocation {
        std::shared_ptr<State> state;
        std::size_t bytes = 0, index = 0;
        plan::detail::AllocationLink link;   // its record in the recording PlanTrace, if one is
        ~Allocation() {
            if (!state) return;
            ++state->structure.frees;
            if (PlanStructureScope::tracing()) PlanStructureScope::raw("q" + std::to_string(index));
            state->structure.sequence = plan_structure_mix(state->structure.sequence, 0x4600000000000000ULL | index);
            assert(state->pool.live() >= bytes);
            state->pool.release_owned(bytes);
            plan::detail::on_meta_free(link);
        }
    };
public:
    static constexpr std::size_t kAlignment = 512;   // aligned_device_tensor_bytes (size_class.cpp)
    explicit ResourceLiveness(bool capture = false) { state_->pool = plan::PoolSimulation(capture); }
    ~ResourceLiveness() { if (state_->structure.allocations) PlanStructureScope::record(state_->structure); }
    struct Value {
        plan::Shape shape;
        c10::ScalarType dtype = c10::kFloat;
        std::shared_ptr<Allocation> storage;
        std::size_t bytes() const noexcept { return storage ? storage->bytes : 0; }
    };
    static std::size_t bytes(const std::vector<std::int64_t>& shape, c10::ScalarType dtype) {
        std::size_t elements = 1;
        for (const auto extent : shape) {
            if (extent < 0) throw std::invalid_argument("negative tensor plan extent");
            elements = checked_resource_mul(elements, static_cast<std::size_t>(extent));
        }
        return checked_resource_mul(elements, c10::elementSize(dtype));
    }
    static std::size_t bytes(const plan::Shape& shape, c10::ScalarType dtype) {
        return bytes(plan::traced_values(shape), dtype);
    }
    // The same, as a formula of the shape's Dims (its traced value checked as above).
    static plan::Dim shape_bytes(const plan::Shape& shape, c10::ScalarType dtype) {
        (void)bytes(plan::traced_values(shape), dtype);
        plan::Dim elements(1);
        for (const auto& extent : shape) elements = elements * extent;
        return elements * static_cast<std::int64_t>(c10::elementSize(dtype));
    }
    Value tensor(plan::Shape shape, c10::ScalarType dtype) {
        const auto sizes = plan::traced_values(shape);
        auto count = aligned_device_tensor_bytes(bytes(sizes, dtype));
        const auto requested = count;   // (before a pooled slot replaces it)
        const auto formula = plan::align_up(shape_bytes(shape, dtype), static_cast<std::int64_t>(kAlignment));
        if (formula.traced_value() != static_cast<std::int64_t>(requested))
            throw std::logic_error("tensor plan alignment disagrees with the device's");
        auto storage = std::make_shared<Allocation>();
        count = state_->pool.allocate(count);   // (a free list with room for every slot: destructors never throw)
        storage->state = state_;
        storage->bytes = count;
        storage->index = state_->structure.allocations++;
        storage->link = plan::detail::on_planned_allocate(formula, state_->serial, kAlignment, state_->pool.capture());
        state_->structure.sequence = plan_structure_mix(state_->structure.sequence, 0x41);
        if (PlanStructureScope::tracing()) {
            std::string token = "r" + std::to_string(requested) + "/" + std::to_string(count) + ";";
            for (std::size_t at = 0; at < sizes.size(); ++at) token += (at ? "x" : "") + std::to_string(sizes[at]);
            PlanStructureScope::raw(token + ":" + std::to_string(c10::elementSize(dtype)));
        }
        return {std::move(shape), dtype, std::move(storage)};
    }
    Value like(const Value& source) { return tensor(source.shape, source.dtype); }
    Value external_tensor(plan::Shape shape, c10::ScalarType dtype) {
        auto storage = std::make_shared<Allocation>();
        storage->bytes = aligned_device_tensor_bytes(bytes(plan::traced_values(shape), dtype));
        return {std::move(shape), dtype, std::move(storage)};
    }
    Value cast(const Value& source, c10::ScalarType dtype) {
        return source.dtype == dtype ? source : tensor(source.shape, dtype);
    }
    Value reshape(const Value& source, plan::Shape shape) {
        if (bytes(plan::traced_values(shape), source.dtype) > source.bytes())
            throw std::logic_error("tensor plan view exceeds its storage");
        return {std::move(shape), source.dtype, source.storage};
    }
    // A transient the peak must hold (uncaptured, an allocation freed at once is the peak's touch: the same
    // simulation either way, and a recording trace sees it).
    void scratch(std::size_t count) {
        if (count > static_cast<std::size_t>(INT64_MAX)) throw std::overflow_error("graph scratch extent overflow");
        (void)tensor({static_cast<std::int64_t>(count)}, c10::kByte);
    }
    // A library operator's workspaces held at once (its prepared use's, in order: all of them, or the group of
    // one step) as tensors of this simulation, noted as the open operator use's when a trace records, their sum
    // the plan's library workspace at least, as MetaOperatorPlanningScope::workspaces (plan_access.cpp).
    std::vector<Value> workspaces(std::span<const std::size_t> bytes);
    std::size_t graph_pool_bytes() const noexcept { return state_->pool.pool(); }
    // The one finish of a simulated plan (fb::finish_trace's for a traced one): `output` bytes of the peak are
    // the stage's output, the rest its activation; the pool is the plan's reuse workspace. Library workspace is
    // never simulated here: it is the plan's library_workspace_bytes alone.
    void finish(StageResourcePlan& plan, std::size_t output) const {
        plan.output_bytes = output;
        plan.activation_bytes = state_->pool.peak() > output ? state_->pool.peak() - output : 0;
        plan.workspace_reuse_bytes = state_->pool.pool();
    }
    // The same into a draft: expressions of this simulation's body (its Peak and Pool atoms) when a trace
    // records, else numbers (defined in plan_access.cpp).
    void finish(plan::PlanDraft& draft, const plan::Dim& output) const;
    std::size_t peak_bytes() const noexcept { return state_->pool.peak(); }
private:
    std::shared_ptr<State> state_ = std::make_shared<State>();
};

// A hand-written plan's attention, under the MetaOperatorPlanningScope of its plan: the "attention" operator use
// (prepared as the Meta path prepares it, for contiguous operands of these shapes; its operator attached to the
// plan, its invocations and compute added), its output [B, H, Tq, Dv], and the storage the native execution
// makes, held until the call returns: the use's workspaces through the simulation (noted as the use's), the rest
// as tensors of their traced sizes. `mask`: the mask's own shape (empty: none); `query_tile`: the plan's
// attention_query_tile, as the run's use is flagged. (attention_plan.cpp)
struct AttentionGeometry;
ResourceLiveness::Value simulated_attention(ResourceLiveness& live, const AttentionGeometry& geometry,
                                            const plan::Shape& q, const plan::Shape& k, const plan::Shape& v,
                                            const plan::Shape& mask = {}, std::int64_t query_tile = 0);
// A hand-written plan's convolution of a contiguous input of `input` sizes and `dtype` by a dense `weight`, under
// the MetaOperatorPlanningScope of its plan: the "convolution" operator use as convolution_meta_impl makes it
// (its operator attached, its invocations and compute added), its output, and its workspace held through the
// call. One entry per spatial axis in each list. (meta_operator_plan.cpp)
ResourceLiveness::Value simulated_convolution(ResourceLiveness& live, const plan::Shape& input, c10::ScalarType dtype,
                                              const at::Tensor& weight, const std::vector<std::int64_t>& stride,
                                              const std::vector<std::int64_t>& padding,
                                              const std::vector<std::int64_t>& dilation, std::int64_t groups);
}
