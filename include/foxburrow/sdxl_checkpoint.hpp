#pragma once

#include "foxburrow/checkpoint.hpp"     // polymorphic Checkpoint base (shared cache pool)
#include "foxburrow/clip_l.hpp"         // clip_l_reads: the CLIP-L keys SDXL reads
#include "foxburrow/component_id.hpp"   // §7.6.2 ComponentPayloadHash
#include "foxburrow/weights.hpp"

#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>

namespace foxburrow {

// An SDXL checkpoint's component prefixes: keys under one are that
// component's tensors, its module's names once the prefix is stripped. THE one
// list (the loader, the host recipe and the component owner read it).
inline constexpr const char* kSdxlPrefixUnet  = "model.diffusion_model.";
inline constexpr const char* kSdxlPrefixClipL = "conditioner.embedders.0.transformer.text_model.";
inline constexpr const char* kSdxlPrefixClipG = "conditioner.embedders.1.model.";
inline constexpr const char* kSdxlPrefixVae   = "first_stage_model.";

// Whether checkpoint key `key` is a tensor of the component under `prefix`
// that the engine reads: under the prefix, and for CLIP-L one of the layers
// SDXL runs (clip_l.hpp: its last layer and final norm never run). Everything
// that sizes, reads, routes, describes, plans or quotes a component asks this,
// so all of them hold the same keys.
inline bool sdxl_reads_key(std::string_view prefix, std::string_view key) {
    if (key.substr(0, prefix.size()) != prefix) return false;
    return prefix != std::string_view{kSdxlPrefixClipL} || clip_l_reads(key.substr(prefix.size()));
}

// The vectors of one textual-inversion embedding bundled in a LoRA (A1111's
// "bundle_emb.<name>.clip_l" / ".clip_g"): host fp32, [vectors, 768] and
// [vectors, 1280]. A prompt that names the embedding gets these in place of
// the token embeddings of the name.
struct SdxlPromptEmbedding {
    std::string name;
    torch::Tensor clip_l, clip_g;
};
// The embeddings bundled in the LoRAs of a stack whose bags hold their values
// (the bake's stack). One whose two tensors do not fit SDXL's two encoders is
// left out with a warning; when two LoRAs carry the same name the first in
// the stack is kept. Null when there is none.
std::shared_ptr<const std::vector<SdxlPromptEmbedding>> sdxl_bundled_embeddings(
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack);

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
// The embedded VAE is optional. Host cache identity includes component
// selection and precision, so every hit satisfies its declared request.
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
    // once from all CPU tensor bytes at load (component_payload); zero until then.
    ComponentPayloadHash unet_payload{};
    ComponentPayloadHash clip_l_payload{};
    ComponentPayloadHash clip_g_payload{};
    ComponentPayloadHash vae_payload{};

    bool v_pred = false;
    bool ztsnr  = false;

    // The textual-inversion embeddings bundled in the LoRAs baked into this
    // checkpoint. Kept with the bake because the LoRA files are let go once
    // it is done, and a warm bake is reused without reading them at all.
    // Null on a clean checkpoint and on a bake whose LoRAs bundle none.
    std::shared_ptr<const std::vector<SdxlPromptEmbedding>> prompt_embeddings;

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
    FileVersion source_version{};  // exact opened file version behind the host bytes
    std::size_t source_read_bytes = 0; // tensor bytes actually read during this preparation
    std::string source_sha256;      // full source identity, preserved across byte-identical moves/copies

    // Non-empty iff this is a BAKED variant: the canonical LoRA-stack signature
    // (sorted "name:scale|…") merged into unet/clip_l/clip_g by
    // bake_loras_into_weights. Clean checkpoints leave this empty. The pipeline
    // reads it to skip the at-output apply (the deltas are already in the
    // weights), and the label/eviction machinery uses it to tag the variant
    // distinctly. NOT part of bytes() (a short string).
    std::string baked_lora_sig{};
    std::string resolved_lora_sig{};  // exact ordered content identity used for residency labels

    // Total bytes held in RAM by this checkpoint's `Weights` -- what the whole
    // checkpoint costs, regardless of who else references a slice.
    //
    // Sharing is NOT handled here. A component master carved out of this bag owns
    // the same allocation, and the pool dedupes by identity via
    // SdxlCheckpointModel::for_each_host_alloc, so this stays the honest "how big
    // is this checkpoint" answer rather than a guess at a share.
    std::size_t bytes() const noexcept override {
        return (unet ? unet->bytes() : 0) + (clip_l ? clip_l->bytes() : 0)
             + (clip_g ? clip_g->bytes() : 0) + (vae ? vae->bytes() : 0);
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
