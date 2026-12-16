#pragma once

#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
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
        std::size_t live = 0, peak = 0, graph_pool = 0, graph_slots = 0;
        bool capture = false;
        std::vector<std::size_t> free_slots;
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
            assert(state->live >= bytes);
            state->live -= bytes;
            if (bytes && state->capture) state->free_slots.push_back(bytes);
        }
    };
public:
    explicit ResourceLiveness(bool capture = false) { state_->capture = capture; }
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
        storage->state = state_;
        storage->index = state_->structure.allocations++;
        state_->structure.sequence = plan_structure_mix(state_->structure.sequence, 0x41);
        if (state_->capture && count) {
            auto selected = state_->free_slots.end();
            for (auto it = state_->free_slots.begin(); it != state_->free_slots.end(); ++it)
                if (*it >= count && (selected == state_->free_slots.end() || *it < *selected)) selected = it;
            if (selected != state_->free_slots.end()) {
                count = *selected;
                state_->free_slots.erase(selected);
            } else {
                // Every later destructor has a reserved no-allocation return
                // slot, matching graph storage reuse without destructor throws.
                state_->free_slots.reserve(state_->graph_slots + 1);
                state_->graph_pool = checked_resource_add(state_->graph_pool, count);
                ++state_->graph_slots;
            }
        }
        state_->live = checked_resource_add(state_->live, count);
        storage->bytes = count;
        state_->peak = std::max(state_->peak, state_->live);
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
        if (state_->capture) {
            if (count > static_cast<std::size_t>(INT64_MAX))
                throw std::overflow_error("graph scratch extent overflow");
            (void)tensor({static_cast<std::int64_t>(count)}, c10::kByte);
        } else {
            state_->peak = std::max(state_->peak, checked_resource_add(state_->live,
                aligned_device_tensor_bytes(count)));
        }
    }
    std::size_t graph_pool_bytes() const noexcept { return state_->graph_pool; }
    std::size_t peak_bytes() const noexcept { return state_->peak; }
private:
    std::shared_ptr<State> state_ = std::make_shared<State>();
};
}
