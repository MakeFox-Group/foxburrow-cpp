#pragma once

#include "foxburrow/checkpoint.hpp"     // polymorphic Checkpoint base (shared cache pool)
#include "foxburrow/component_id.hpp"   // §7.6.2 ComponentPayloadHash
#include "foxburrow/weights.hpp"

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <unordered_map>

namespace foxburrow {

// SDXL checkpoint as a strongly-typed value: four `Weights` bags (UNet,
// CLIP-L, CLIP-G, optional VAE) plus the scheduler-relevant metadata
// (v_pred / ztsnr / sha256 / kohya __metadata__) we used to re-read from
// the safetensors file at every binding.
//
// Built once by `load_sdxl_checkpoint`, then held in
// `Cache<SDXLCheckpoint>` as `shared_ptr<const SDXLCheckpoint>`. After
// construction it is logically immutable, so every reader path —
// component DMA to GPU, residency lookups, metadata queries — is
// lock-free across as many worker threads as want it.
//
// The embedded VAE is `optional<Weights>`: when the dispatcher knows at
// load time that a standalone VAE override will be used, the loader
// skips the `first_stage_model.*` keys entirely (no allocation, no host
// memory wasted on ~160 MiB the pipeline will never touch). Per user
// directive, the cache key does NOT encode this choice — first load
// wins; a later request that explicitly needs the embedded VAE on a
// checkpoint cached without one pays an ad-hoc disk reload at that
// request's expense.
struct SDXLCheckpoint : Checkpoint {
    // The base class makes SDXLCheckpoint a non-aggregate, so it needs a constructor for
    // its non-default-constructible Weights members. Every other field has a default (or is
    // set right after construction by the loader). Copy/move stay implicit, so
    // bake_loras_into_weights' `SDXLCheckpoint baked = clean;` is unaffected.
    SDXLCheckpoint(Weights unet_, Weights clip_l_, Weights clip_g_)
        : unet(std::move(unet_)), clip_l(std::move(clip_l_)), clip_g(std::move(clip_g_)) {}

    Weights unet;
    Weights clip_l;
    Weights clip_g;
    std::optional<Weights> vae;   // present iff loaded with want_embedded_vae=true

    // §7.6.2 per-component content payload hashes — the residency identity the
    // value() switch_cost keys on. Two checkpoints' CLIP-L share a payload iff
    // byte-identical (the common stock-CLIP case), so a checkpoint switch only
    // transfers the components whose content isn't already resident. An fp8 vs
    // bf16 variant of the same logical component correctly hashes APART. Computed
    // once from the CPU Weights at load (sampled_payload); zero until then.
    ComponentPayloadHash unet_payload{};
    ComponentPayloadHash clip_l_payload{};
    ComponentPayloadHash clip_g_payload{};
    ComponentPayloadHash vae_payload{};

    bool v_pred = false;
    bool ztsnr  = false;

    // kohya `__metadata__` block (key/value strings). Reused by anyone who
    // would have called `SafetensorsFile::metadata()` for an SDXL primary.
    std::unordered_map<std::string, std::string> metadata;

    // Optional. Today we don't propagate sha256 from the loader (the
    // registry already has it from scan time) but the field is here for
    // future symmetry — e.g. a per-checkpoint identity check.
    std::string sha256;

    // NUMA node the loader's thread was bound to when the tensors were
    // first-touched. -1 if unknown / single-node. Mirrors
    // `SafetensorsFile::home_node()` shape.
    int home_node = -1;

    // The path the loader was given. Used for diagnostics + the cache key.
    std::filesystem::path source_path;

    // Non-empty iff this is a BAKED variant: the canonical LoRA-stack signature
    // (sorted "name:scale|…") merged into unet/clip_l/clip_g by
    // bake_loras_into_weights. Clean checkpoints leave this empty. The pipeline
    // reads it to skip the at-output apply (the deltas are already in the
    // weights), and the label/eviction machinery uses it to tag the variant
    // distinctly. NOT part of bytes() (a short string).
    std::string baked_lora_sig{};

    // Total bytes held in RAM by this checkpoint's `Weights`. Required by
    // the generic `Cache<SDXLCheckpoint>` for budget tracking — the
    // template invokes this via `T::bytes()`.
    std::size_t bytes() const noexcept override {
        return unet.bytes() + clip_l.bytes() + clip_g.bytes()
             + (vae ? vae->bytes() : 0);
    }
};

// §7.6.2 a set of per-component payloads handed to load_sdxl_checkpoint when the
// .fpcache already has them (read once, computed never again). complete() = the
// always-present trio is set; the embedded VAE is optional, so it isn't required
// here (the loader fills a missing-but-now-needed VAE payload on its own).
struct SDXLCheckpointPayloads {
    ComponentPayloadHash unet;
    ComponentPayloadHash clip_l;
    ComponentPayloadHash clip_g;
    ComponentPayloadHash vae;
    bool complete() const noexcept {
        return unet.valid() && clip_l.valid() && clip_g.valid();
    }
};

}  // namespace foxburrow
