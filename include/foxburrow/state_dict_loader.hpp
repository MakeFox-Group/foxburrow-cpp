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
    // HOW the bytes crossed, not just how many. A restore that misses the link
    // ceiling is either paying per-transfer setup on too many small DMAs, or
    // paying a host-side dtype conversion that the "MiB" figure does not even
    // count (the master's bytes and the uploaded bytes differ whenever a
    // convert fires). Without this split the only honest thing a slow restore
    // could say was "slow", and the two causes have opposite fixes.
    std::size_t direct_tensors = 0;    // one cudaMemcpyAsync each
    std::size_t packed_tensors = 0;    // coalesced into a slab
    std::size_t slabs_flushed  = 0;
    std::size_t converted      = 0;    // tensors that needed a host-side .to()
    std::size_t converted_bytes = 0;   // bytes AFTER conversion (what really moved)
    // VRAM ALLOCATION IS NOT TRANSFER EITHER. restore_module_from_host has to
    // point every parameter at fresh device storage before a byte can land in
    // it, and on a full card that walk goes through make_room() -- eviction,
    // Band drain, defragmentation. Timed separately for the same reason the
    // builder is: otherwise a card that is merely FULL reads as a link that is
    // slow, and the fix for the two is nothing alike.
    double alloc_ms = 0.0;
    std::vector<std::string> missing;       // module wants, safetensors lacks
    std::vector<std::string> unused;        // safetensors has, module lacks (with prefix)
    std::vector<std::string> shape_mismatches;
};

// CPU module preparation binds immutable, funded source views directly. The
// complete required manifest is validated before any parameter is replaced.
LoadStats bind_prepared_state_dict(torch::nn::Module& module, SafetensorsFile& weights,
    const std::function<std::optional<std::string>(const std::string&)>& mapper,
    c10::ScalarType float_dtype);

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
