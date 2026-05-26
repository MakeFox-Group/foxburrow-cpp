#pragma once

#include "foxburrow/safetensors.hpp"

#include <torch/torch.h>

#include <string>

namespace foxburrow {

// Apply a single LoRA file in-place to a module's parameters.
//
// LoRA convention (kohya / A1111): for each target parameter
//   <prefix><module_path_with_dots_replaced_by_underscores>.lora_down.weight  shape [rank, in_features]
//   <prefix>...lora_up.weight                                                 shape [out_features, rank]
//   <prefix>...alpha                                                          scalar (optional)
//
// The patched weight is:
//   W' = W + scale * (alpha / rank) * (up @ down)
//
// `prefix` is "lora_unet_" for the UNet, "lora_te1_" for CLIP-L, "lora_te2_"
// for CLIP-G. The function walks the module's named_parameters; only Linear
// weights (.weight, 2-D) are patched (almost every SDXL LoRA targets these).
//
// Applies AT-OUTPUT (EXPECTATIONS §3): the low-rank factors are pushed onto
// each LinearImpl's `loras` list and folded into the GEMM output at forward
// time, rather than baked into `weight`. The base weight stays pristine, so
// the factors form a SEPARATE, independently-evictable GPU residency and no
// checkpoint reload is needed when switching LoRA sets. The no-LoRA path is
// unaffected (the `loras` list stays empty).
//
// Returns the number of Linear modules patched. If `out_bytes` is non-null,
// the GPU bytes the at-output factors add are ACCUMULATED into it (the caller
// registers this as the LoRA residency size).
int apply_lora(torch::nn::Module& module,
               SafetensorsFile& lora,
               const std::string& prefix,
               float scale,
               std::size_t* out_bytes = nullptr);

// Drop all at-output LoRA factors from a module (releases their GPU memory;
// the base weight is untouched). Returns the number of factors cleared.
// Call before applying a new LoRA set and from the residency eviction hook.
int clear_loras(torch::nn::Module& module);

}  // namespace foxburrow
