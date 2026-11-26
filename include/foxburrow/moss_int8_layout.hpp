#pragma once

// MOSS-Image's INT8 ConvRot weights are read as the published files store
// them: [N, K], each output row K-contiguous, which is what the hand-written s8
// GEMM multiplies by (int8_convrot.hpp, Int8Gemm::HandWritten).
//
// Until 2026-11-26 the GEMM was cuBLASLt's, which reads [K, N] padded to
// multiples of 8, and tools/moss_int8_layout converted each file to that once,
// offline, marking it in its __metadata__ (foxburrow_int8_layout = kn_pad8).
// No weight is rebuilt at load time (owner, 2026-11-23: the host has no CPU to
// spare for it), so a file still carrying that mark is refused, with the
// command that restores it: `moss_int8_layout --published IN OUT`.

#include <cstdint>
#include <string_view>

namespace foxburrow {

inline constexpr std::string_view kMossInt8LayoutKey = "foxburrow_int8_layout";
// The retired [Kp, Np] layout's mark.
inline constexpr std::string_view kMossInt8TransposedValue = "kn_pad8";

// Whether a file tensor is an INT8 GEMM weight (the tensors the retired layout
// transposed): an INT8 2-D "<linear>.weight" with its per-row
// "<linear>.weight_scale". The token embedding is a host row gather and the LM
// head is never loaded; neither was ever converted.
inline bool moss_int8_gemm_weight(std::string_view key, bool has_scale) {
    if (!has_scale || !key.ends_with(".weight")) return false;
    return key.find("embed_tokens") == std::string_view::npos && key.find("lm_head") == std::string_view::npos;
}

}  // namespace foxburrow
