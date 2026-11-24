#pragma once

// MOSS-Image's INT8 ConvRot GEMM reads each weight as [K, N] padded to
// multiples of 8 ([Kp, Np]). The published files store [N, K]. The files are
// converted ONCE, offline, by tools/moss_int8_layout (owner, 2026-11-23: no
// weight is rebuilt at load time; the host has no CPU to spare for it), and
// the converted file says so in its __metadata__. The engine reads converted
// files as they are and refuses an unconverted one.

#include <cstdint>
#include <string_view>

namespace foxburrow {

inline constexpr std::string_view kMossInt8LayoutKey = "foxburrow_int8_layout";
inline constexpr std::string_view kMossInt8LayoutValue = "kn_pad8";

inline constexpr std::int64_t moss_int8_pad8(std::int64_t v) { return (v + 7) / 8 * 8; }

// Whether a file tensor is one the GEMM reads transposed: an INT8 2-D
// "<linear>.weight" with its per-row "<linear>.weight_scale". The token
// embedding is a host row gather and the LM head is never loaded; both stay
// as published.
inline bool moss_int8_layout_transposes(std::string_view key, bool has_scale) {
    if (!has_scale || !key.ends_with(".weight")) return false;
    return key.find("embed_tokens") == std::string_view::npos && key.find("lm_head") == std::string_view::npos;
}

}  // namespace foxburrow
