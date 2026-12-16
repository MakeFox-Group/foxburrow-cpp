#pragma once

#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/pool_simulation.hpp"
#include <c10/core/ScalarType.h>

#include <algorithm>
#include <cassert>
#include <memory>
#include <string>
#include <vector>

namespace foxburrow {

// Metadata-only execution of tensor ownership. Copies of Value alias the same
// storage; replacing/destroying the last value releases it. Module planners
// mirror their actual forward expressions, so eager temporary lifetime follows
// the same C++ evaluation and scope rules as execution.
class ResourceLiveness {
    struct State {
        plan::PoolSimulation pool;   // live, peak and the best-fit graph pool (the one simulation)
        // (the trace's structure, with no sizes in it: PlanStructureRecord)
        PlanStructureRecord structure{0, 0, 0, 0x9e3779b97f4a7c15ULL, 0};
    };
    struct Allocation {
        std::shared_ptr<State> state;
        std::size_t bytes = 0, index = 0;
        ~Allocation() {
            if (!state) return;
            ++state->structure.frees;
            if (PlanStructureScope::tracing()) PlanStructureScope::raw("q" + std::to_string(index));
            state->structure.sequence = plan_structure_mix(state->structure.sequence, 0x4600000000000000ULL | index);
            assert(state->pool.live() >= bytes);
            state->pool.release_owned(bytes);
        }
    };
public:
    explicit ResourceLiveness(bool capture = false) { state_->pool = plan::PoolSimulation(capture); }
    ~ResourceLiveness() { if (state_->structure.allocations) PlanStructureScope::record(state_->structure); }
    struct Value {
        std::vector<std::int64_t> shape;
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
    Value tensor(std::vector<std::int64_t> shape, c10::ScalarType dtype) {
        auto count = aligned_device_tensor_bytes(bytes(shape, dtype));
        const auto requested = count;   // (before a pooled slot replaces it)
        auto storage = std::make_shared<Allocation>();
        count = state_->pool.allocate(count);   // (a free list with room for every slot: destructors never throw)
        storage->state = state_;
        storage->bytes = count;
        storage->index = state_->structure.allocations++;
        state_->structure.sequence = plan_structure_mix(state_->structure.sequence, 0x41);
        if (PlanStructureScope::tracing()) {
            std::string token = "r" + std::to_string(requested) + "/" + std::to_string(count) + ";";
            for (std::size_t at = 0; at < shape.size(); ++at) token += (at ? "x" : "") + std::to_string(shape[at]);
            PlanStructureScope::raw(token + ":" + std::to_string(c10::elementSize(dtype)));
        }
        return {std::move(shape), dtype, std::move(storage)};
    }
    Value like(const Value& source) { return tensor(source.shape, source.dtype); }
    Value external_tensor(std::vector<std::int64_t> shape, c10::ScalarType dtype) {
        auto storage = std::make_shared<Allocation>();
        storage->bytes = aligned_device_tensor_bytes(bytes(shape, dtype));
        return {std::move(shape), dtype, std::move(storage)};
    }
    Value cast(const Value& source, c10::ScalarType dtype) {
        return source.dtype == dtype ? source : tensor(source.shape, dtype);
    }
    Value reshape(const Value& source, std::vector<std::int64_t> shape) {
        if (bytes(shape, source.dtype) > source.bytes())
            throw std::logic_error("tensor plan view exceeds its storage");
        return {std::move(shape), source.dtype, source.storage};
    }
    void scratch(std::size_t count) {
        if (state_->pool.capture()) {
            if (count > static_cast<std::size_t>(INT64_MAX))
                throw std::overflow_error("graph scratch extent overflow");
            (void)tensor({static_cast<std::int64_t>(count)}, c10::kByte);
        } else {
            state_->pool.touch(aligned_device_tensor_bytes(count));
        }
    }
    std::size_t graph_pool_bytes() const noexcept { return state_->pool.pool(); }
    // The one finish of a simulated plan (fb::finish_trace's for a traced one): `output` bytes of the peak are
    // the stage's output, the rest its activation; the pool is the plan's reuse workspace. Library workspace is
    // never simulated here: it is the plan's library_workspace_bytes alone.
    void finish(StageResourcePlan& plan, std::size_t output) const {
        plan.output_bytes = output;
        plan.activation_bytes = state_->pool.peak() > output ? state_->pool.peak() - output : 0;
        plan.workspace_reuse_bytes = state_->pool.pool();
    }
    std::size_t peak_bytes() const noexcept { return state_->pool.peak(); }
private:
    std::shared_ptr<State> state_ = std::make_shared<State>();
};
}
