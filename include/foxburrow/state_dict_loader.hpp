#pragma once

#include "foxburrow/safetensors.hpp"

#include <torch/torch.h>

#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace foxburrow {

struct LoadStats {
    std::size_t params_loaded = 0;
    std::size_t buffers_loaded = 0;
    std::size_t bytes_copied = 0;
    std::vector<std::string> missing;       // module wants, safetensors lacks
    std::vector<std::string> unused;        // safetensors has, module lacks (with prefix)
    std::vector<std::string> shape_mismatches;
};

// Copy weights from a safetensors file into a torch::nn::Module's parameters
// and buffers. The mapping function transforms a module-relative name (e.g.
// "encoder.layers.0.self_attn.q_proj.weight") into the safetensors key (e.g.
// "conditioner.embedders.0.transformer.text_model.encoder.layers.0.self_attn.q_proj.weight").
//
// If `mapper` is null, names are looked up verbatim (prefix-only mode: use
// load_state_dict_with_prefix).
//
// Tensors are converted to the destination dtype/device as part of the copy
// (single .to() per tensor; non_blocking when target is CUDA).
//
// Throws on shape mismatch. Missing/unused are returned in stats for caller
// inspection (some buffers like position_ids may legitimately be re-created).
LoadStats load_state_dict(
    torch::nn::Module& module,
    SafetensorsFile& weights,
    const std::function<std::optional<std::string>(const std::string&)>& mapper,
    torch::Device target_device,
    std::optional<c10::ScalarType> target_dtype = std::nullopt);

// Simpler form: every param/buffer name is prefixed with `prefix` to form
// the safetensors key.
LoadStats load_state_dict_with_prefix(
    torch::nn::Module& module,
    SafetensorsFile& weights,
    const std::string& prefix,
    torch::Device target_device,
    std::optional<c10::ScalarType> target_dtype = std::nullopt);

}  // namespace foxburrow
