#pragma once

#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/size_class.hpp"
#include <c10/core/ScalarType.h>

#include <algorithm>
#include <cassert>
#include <memory>
#include <vector>

namespace foxburrow {

// Metadata-only execution of tensor ownership. Copies of Value alias the same
// storage; replacing/destroying the last value releases it. Module planners
// mirror their actual forward expressions, so eager temporary lifetime follows
// the same C++ evaluation and scope rules as execution.
class ResourceLiveness {
    struct State { std::size_t live = 0, peak = 0; };
    struct Allocation {
        std::shared_ptr<State> state;
        std::size_t bytes = 0;
        ~Allocation() { assert(state->live >= bytes); state->live -= bytes; }
    };
public:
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
        const auto count = aligned_device_tensor_bytes(bytes(shape, dtype));
        auto storage = std::make_shared<Allocation>();
        storage->state = state_;
        state_->live = checked_resource_add(state_->live, count);
        storage->bytes = count;
        state_->peak = std::max(state_->peak, state_->live);
        return {std::move(shape), dtype, std::move(storage)};
    }
    Value like(const Value& source) { return tensor(source.shape, source.dtype); }
    Value cast(const Value& source, c10::ScalarType dtype) {
        return source.dtype == dtype ? source : tensor(source.shape, dtype);
    }
    Value reshape(const Value& source, std::vector<std::int64_t> shape) {
        if (bytes(shape, source.dtype) > source.bytes())
            throw std::logic_error("tensor plan view exceeds its storage");
        return {std::move(shape), source.dtype, source.storage};
    }
    void scratch(std::size_t count) {
        state_->peak = std::max(state_->peak, checked_resource_add(state_->live, aligned_device_tensor_bytes(count)));
    }
    std::size_t peak_bytes() const noexcept { return state_->peak; }
private:
    std::shared_ptr<State> state_ = std::make_shared<State>();
};
}
