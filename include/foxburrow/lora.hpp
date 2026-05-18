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
// Returns the number of parameters successfully patched.
int apply_lora(torch::nn::Module& module,
               SafetensorsFile& lora,
               const std::string& prefix,
               float scale);

}  // namespace foxburrow
