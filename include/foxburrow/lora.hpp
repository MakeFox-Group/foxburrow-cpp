#pragma once

#include "foxburrow/safetensors.hpp"
#include "foxburrow/weight_source.hpp"
#include "foxburrow/weights.hpp"

#include <torch/torch.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace foxburrow {

// Install before worker startup; metadata traces never allocate tensor payloads.
void initialize_lora_preparation_planner();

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
               const WeightSource& lora,
               const std::string& prefix,
               float scale,
               std::size_t* out_bytes = nullptr);

// CLIP-G (text-encoder 2) LoRA: foxburrow's clip_g is OpenCLIP-structured
// (resblocks.N.attn with a fused in_proj + out_proj, mlp.c_fc/c_proj) while
// kohya te2 keys are HF-CLIP (encoder.layers.N.self_attn.q/k/v/out_proj,
// mlp.fc1/fc2). This remaps the keys and folds the q/k/v deltas onto the fused
// qkv's row-slices at-output. Returns the number of modules patched.
int apply_lora_clip_g(torch::nn::Module& module,
                      const WeightSource& lora,
                      float scale,
                      std::size_t* out_bytes = nullptr);

// Drop all at-output LoRA factors from a module (releases their GPU memory;
// the base weight is untouched). Returns the number of factors cleared.
// Call before applying a new LoRA set and from the residency eviction hook.
int clear_loras(torch::nn::Module& module);

// Bake `stack` IN-PLACE into an already-resident device module tree (W+=Δ merged straight into each
// module's live device weight), so the baked module IS the resident denoise module — no host Weights bag,
// no D2H/H2D round-trip (unlike bake_component_gpu). Numerically identical to the off-card bake (same
// per-module f32 stage + reconstruct_lora + bf16 downcast) with the same emptyCache VRAM discipline, so it
// merges any number of LoRAs in one module walk without holding them all resident. UNLIKE at-output
// apply_lora this DIRTIES the base weight, so switching LoRA sets requires reloading the clean UNet first.
// Returns modules touched. Used by the GPU-resident bake path (bake into get_unet's live UNet on the
// denoise card). `device` is the card the module already lives on.
// `staging_budget` is the f32 bake-staging flush threshold in bytes: per-module f32 copies accumulate up
// to this before the caching allocator is released, capping the bake's transient VRAM at ~budget + one
// module. Pass the GpuLedger's honest available headroom (minus a safety margin) so the bake never
// stages into VRAM a concurrent stage has reserved, and the peak scales with real free VRAM. 0 → the
// function self-derives it from cudaMemGetInfo free/2 (clamped 1..4 GiB) for callers without a ledger.
int bake_module_inplace(
    torch::nn::Module& module,
    const std::string& prefix,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack,
    torch::Device device,
    std::size_t staging_budget = 0);

}  // namespace foxburrow
