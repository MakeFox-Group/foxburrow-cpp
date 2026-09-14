#pragma once

#include "foxburrow/dtype.hpp"
#include "foxburrow/safetensors.hpp"

namespace foxburrow {

inline c10::ScalarType qwen_host_tensor_dtype(const SafetensorsFile& file,
    const std::string& key, c10::ScalarType inference) {
    const auto entry = file.get(key);
    if (!entry) throw std::out_of_range("Qwen host tensor is missing: " + key);
    const auto stored = safetensors_dtype_to_torch(entry->dtype);
    if (key.ends_with(".weight_scale_2")) return c10::kFloat;
    if (key.ends_with(".weight_scale"))
        return stored == c10::kFloat8_e4m3fn ? stored : c10::kFloat;
    if (key.ends_with(".weight") &&
        (stored == c10::kFloat8_e4m3fn || stored == c10::kByte || stored == c10::kChar) &&
        file.get(key.substr(0, key.size() - 7) + ".weight_scale")) return stored;
    return c10::isFloatingType(stored) ? inference : stored;
}

}  // namespace foxburrow
