#pragma once

#include "foxburrow/content_key.hpp"

#include <vector>

namespace foxburrow {

// A stage reads one value at a time; preparation can publish a new immutable
// identity without mutating references held by the scheduler or runner.
class StageModelIdentity {
public:
    virtual ~StageModelIdentity() = default;
    virtual ModelRef model_ref(const ModelRef& declared) const = 0;
    virtual std::vector<ContentKey> component_keys(
        const std::vector<ModelSubkind>& components) const = 0;
};

}  // namespace foxburrow
