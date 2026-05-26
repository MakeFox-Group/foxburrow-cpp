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

// Maps a user-facing compute-dtype string ("fp32"/"fp16"/"bf16", also
// accepts "float32"/"half"/"bfloat16") to ScalarType. Returns `fallback`
// for an empty string and throws std::invalid_argument on a non-empty
// unrecognized value. Used by the [vae] dtype config and the per-request
// vae_dtype API param.
c10::ScalarType compute_dtype_from_string(std::string_view s,
                                          c10::ScalarType fallback);

}  // namespace foxburrow
