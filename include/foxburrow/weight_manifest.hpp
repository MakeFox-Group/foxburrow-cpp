#pragma once

#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace foxburrow {

struct WeightRequirement {
    std::string name;
    std::vector<std::int64_t> shape;
    bool required = true;
};

// Validate the whole architecture manifest before mutating module storage.
// Optional entries must be named explicitly by the architecture; when present,
// they still need the expected shape. Extra archive keys are harmless.
template <typename Lookup>
void validate_weight_manifest(std::span<const WeightRequirement> manifest, Lookup&& lookup) {
    for (const auto& weight : manifest) {
        const auto entry = lookup(weight.name);
        if (!entry) {
            if (weight.required)
                throw std::runtime_error("missing required model weight: " + weight.name);
            continue;
        }
        if (entry->shape != weight.shape)
            throw std::runtime_error("model weight shape mismatch: " + weight.name);
    }
}

}  // namespace foxburrow
