#pragma once

// How the typed words (wire_words.hpp) are written into a JSON frame: as their
// words. Included where frames are built, and only there.

#include <nlohmann/json.hpp>

#include "foxburrow/wire_words.hpp"

namespace foxburrow {

inline void to_json(nlohmann::json& j, const Capability& capability) {
    j = std::string(to_wire(capability));
}

// An array of the words of the values given, in their order.
template <typename Range>
nlohmann::json wire_array(const Range& values) {
    nlohmann::json out = nlohmann::json::array();
    for (const auto& value : values) out.push_back(std::string(to_wire(value)));
    return out;
}

}  // namespace foxburrow
