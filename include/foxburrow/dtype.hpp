#pragma once

#include <c10/core/ScalarType.h>

#include <cstddef>
#include <string_view>

namespace foxburrow {

// Maps a safetensors dtype string (e.g. "F16", "BF16", "I64") to the torch
// ScalarType. Throws std::invalid_argument on unknown values.
c10::ScalarType safetensors_dtype_to_torch(std::string_view dtype);

// Element size in bytes for a safetensors dtype string.
std::size_t safetensors_dtype_size(std::string_view dtype);

}  // namespace foxburrow
