#pragma once

#include "foxburrow/checkpoint.hpp"     // polymorphic Checkpoint base (shared cache pool)
#include "foxburrow/component_id.hpp"   // §7.6.2 ComponentPayloadHash
#include "foxburrow/weights.hpp"

#include <cstddef>
#include <filesystem>
#include <memory>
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
        : unet(std::make_shared<Weights>(std::move(unet_))),
          clip_l(std::make_shared<Weights>(std::move(clip_l_))),
          clip_g(std::make_shared<Weights>(std::move(clip_g_))) {}

    // SEPARATELY OWNED SLICES -- plan defect D2, "SDXL map dropped as one unit".
    //
    // These were inline `Weights` members, which made the bag the only possible
    // unit of host-RAM lifetime: a component master could not outlive it and
    // could not be dropped without it. That is why every SDXL component master
    // reported host_bytes() == 0 and the whole 6.7 GiB bag was charged as one
    // entry, so freeing a 5 GiB UNet was impossible without also discarding a
    // 235 MiB CLIP-L that a dozen other checkpoints might share.
    //
    // As shared_ptr, each component master OWNS its own slice (ModelBase::master_)
    // and charges its own bytes. An ALIASING shared_ptr into an inline member
    // would have given identity without independent lifetime -- it keeps the
    // entire bag alive -- so real separate allocations are the point, not an
    // implementation detail.
    //
    // Never null for the trio; `vae` is null when the loader skipped the
    // first_stage_model.* keys because a standalone override was already chosen.
    std::shared_ptr<Weights> unet;
    std::shared_ptr<Weights> clip_l;
    std::shared_ptr<Weights> clip_g;
    std::shared_ptr<Weights> vae;   // non-null iff loaded with want_embedded_vae=true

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

    // Total bytes held in RAM by this checkpoint's `Weights` -- i.e. what the
    // whole checkpoint costs, regardless of who else references a slice. This is
    // the DIAGNOSTIC total, still useful for "how big is this checkpoint".
    //
    // It is deliberately NOT what SdxlCheckpointModel charges to its pool: once
    // component masters own slices, charging the full sum here AND the slice
    // bytes there would count the same allocation twice, which is exactly the
    // double-apply the [cache-N] rewrite exists to remove. See
    // SdxlCheckpointModel::host_bytes(), which charges only what the bag alone
    // keeps alive.
    std::size_t bytes() const noexcept override {
        return (unet ? unet->bytes() : 0) + (clip_l ? clip_l->bytes() : 0)
             + (clip_g ? clip_g->bytes() : 0) + (vae ? vae->bytes() : 0);
    }

    // What this bag charges to its [cache-N] pool: each slice's bytes split
    // across everyone holding it. Component masters carved out of this bag hold
    // the same allocations and charge their own share, so summing the full bytes
    // here as well would count them twice. See amortised_host_bytes.
    //
    // use_count() is approximate under concurrency, but the pool re-sums on every
    // query rather than tracking a running counter, so a transiently stale read
    // self-corrects on the next one and can never accumulate drift.
    std::size_t pool_charge_bytes() const noexcept {
        return amortised_host_bytes(unet)   + amortised_host_bytes(clip_l)
             + amortised_host_bytes(clip_g) + amortised_host_bytes(vae);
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
