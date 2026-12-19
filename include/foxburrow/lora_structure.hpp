#pragma once

// Whether an adapter file's modules fit together, from its safetensors header alone (shapes and dtypes; no
// tensor data): THE check of an uploaded LoRA's structure (plan 8.5 R2). The bot asks it through
// POST /api/v1/loras/classify (the answer's `structure_error`) and keeps only the container's integrity and the
// hash itself.
//
// Every key must name a module by one of the adapter suffixes (kLoraAdapterSuffixes, lora_keys.hpp), or be a
// whole ".weight" of an IA3 module (with ".on_input") or of a kohya-named "lora_" module; each module must be
// exactly one adapter type (low-rank with an optional LoCon mid, LoHa with optional Tucker cores, LoKr, GLoRA,
// OFT/BOFT, a full diff, a whole weight, a norm) with factors whose dimensions compose, floating-point weights,
// single-valued alpha/on_input, and a DoRA magnitude that fits the module's output or input.
//
// Strict by intent: it judges a file before it is accepted. It is NOT applied to files already listed (the
// classifier's answer for those is unchanged): a LoRA in use is never taken away by a stricter rule.

#include <nlohmann/json.hpp>

#include <optional>
#include <string>

namespace foxburrow {

// Empty when every module fits; else one reason. A key that names no module or a descriptor that is not one is
// said first (the first such key in key order), then the first module (by name) that does not fit; each names
// its key or module, but for an empty header and a descriptor whose dtype or shape is not of JSON's right type.
// Names longer than 200 bytes are cut. `header` must come from parse_safetensors_metadata /
// parse_safetensors_header_text, which take only integer dimensions 0..INT64_MAX: a raw JSON header's float or
// out-of-range dimension would be read here truncated or wrapped.
std::optional<std::string> adapter_structure_error(const nlohmann::json& header);

}  // namespace foxburrow
