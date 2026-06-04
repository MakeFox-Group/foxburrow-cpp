#pragma once

#include "foxburrow/safetensors.hpp"
#include "foxburrow/sdxl_checkpoint.hpp"

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace foxburrow {

// Produce a NEW SDXLCheckpoint with the LoRA `stack` baked into the unet, clip_l
// and clip_g weights (A1111-style W += scale·Δ), reusing the same key-convention
// + per-module-type math as at-output `apply_lora`. The LoRAs are applied
// SEQUENTIALLY per module against the running (cloned) weight — required for
// W-dependent types (DoRA/OFT/IA3/GLora) and strictly more correct than at-output
// when stacking. Untouched tensors are SHARED with `clean` (torch refcount); only
// LoRA-touched tensors are cloned, so the clean cached checkpoint is never mutated.
// VAE + metadata are shared/copied verbatim. `stack_signature` (canonical
// "name:scale|…") is stored on the result's `baked_lora_sig`.
//
// UNet/CLIP-L deltas are merged on `device` (the worker GPU — 1 TB/s bandwidth;
// the bake materialises full-weight-sized deltas) in chunks to bound the GPU
// peak; CLIP-G (small) bakes on CPU. Host-resident result for the cache. SDXL
// (bf16) only — fp8 families (Z-Image/Flux2) keep at-output.
SDXLCheckpoint bake_loras_into_weights(
    const SDXLCheckpoint& clean,
    const std::vector<std::pair<std::shared_ptr<SafetensorsFile>, float>>& stack,
    const std::string& stack_signature,
    torch::Device device);

}  // namespace foxburrow
