#pragma once

#include "foxburrow/dtype.hpp"
#include "foxburrow/safetensors.hpp"

#include <algorithm>

namespace foxburrow {

// Host transforms preserve packed matrices and their block-scale layout. Only
// ordinary floating parameters are cast to the requested inference type; the
// CPU embedding and scalar quantization controls have explicit fixed types.
inline c10::ScalarType ltx_host_tensor_dtype(const SafetensorsFile& file,
    const std::string& key, c10::ScalarType inference) {
    const auto entry = file.get(key);
    if (!entry) throw std::out_of_range("LTX host tensor is missing: " + key);
    const auto stored = safetensors_dtype_to_torch(entry->dtype);
    if (key == "model.embed_tokens.weight") return c10::kBFloat16;
    if (key.ends_with(".weight_scale_2")) return c10::kFloat;
    if (key.ends_with(".weight_scale")) {
        const bool scalar = std::all_of(entry->shape.begin(), entry->shape.end(),
            [](std::int64_t size) { return size == 1; });
        return scalar ? c10::kFloat : stored;
    }
    if (key.ends_with(".weight") &&
        (stored == c10::kFloat8_e4m3fn || stored == c10::kByte) &&
        file.get(key.substr(0, key.size() - 7) + ".weight_scale")) return stored;
    return c10::isFloatingType(stored) ? inference : stored;
}

}  // namespace foxburrow
