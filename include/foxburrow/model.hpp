// Model — base class for every weight set the daemon can load.
//
// Per ARCHITECTURE.md §1.3 / COMPONENTS.md §B. One concrete subclass per
// (family, subkind) tuple. Each subclass owns its load/unload logic and
// reports honest VRAM + host-pinned costs. The catalog (see models.hpp)
// Identity vocabulary only: ModelRef + ModelSubkind. The Models registry that
// once dispatched resolve() to subclass factories is gone -- see the note below.
//
// Step 1.B status: scaffold + adapter subclasses. The concrete subclasses
// that ship in this step (RealESRGAN, …) wrap the existing per-cache
// load logic (UpscalerCache, etc.) so consumers can migrate to the new
// API without the whole cache layer changing in one commit. Future steps
// replace each adapter with a native implementation that owns its load
// path end-to-end, then deletes the corresponding cache class.

#pragma once

#include "foxburrow/gpu.hpp"
#include "foxburrow/model_family.hpp"

#include <c10/core/ScalarType.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>

namespace foxburrow {

// The dtype a family's diffusion pipeline computes in: ONE answer for the dispatcher that builds the pipeline and
// the resource plans that trace it (Z-Image's text plan traced at the configured Half while its pipeline ran
// bfloat16, so every Z-Image text encode was refused at its first attention, 2026-12-17; its host preparation
// converted at a third, independent answer). Z-Image, Flux2, Anima, MOSS, LTX and H3 compute in bfloat16; every
// other family (SDXL, SD1.5) in the configured inference dtype.
// A family whose dtype is its own, not the configuration's: that dtype; none for the configured families.
inline std::optional<c10::ScalarType> family_fixed_dtype(ModelFamily f) {
    switch (f) {
        case ModelFamily::ZImage:
        case ModelFamily::Flux2:
        case ModelFamily::Anima:
        case ModelFamily::Moss:
        case ModelFamily::LTX:
        case ModelFamily::MinimaxH3: return c10::kBFloat16;
        default: return std::nullopt;
    }
}
inline c10::ScalarType family_compute_dtype(ModelFamily f, c10::ScalarType configured) {
    return family_fixed_dtype(f).value_or(configured);
}


// What kind of model is this? Used for subclass dispatch, eviction
// policy hints, and human-readable status output.
enum class ModelSubkind : std::uint8_t {
    Unknown        = 0,
    // SDXL components
    SdxlUnet       = 10,
    SdxlClipL      = 11,
    SdxlClipG      = 12,
    SdxlVae        = 13,
    // SD15 components (placeholder; not hosted on burrows today)
    Sd15Unet       = 20,
    Sd15Vae        = 21,
    Sd15Clip       = 22,
    // Z-Image
    ZImageQwen3    = 30,
    ZImageS3Dit    = 31,
    ZImageVae      = 32,
    // Flux2
    Flux2Qwen3     = 40,
    Flux2Dit       = 41,
    Flux2Vae       = 42,
    // Anima (Cosmos-Predict2-2B)
    AnimaQwen3     = 43,
    AnimaDit       = 44,
    AnimaVae       = 45,
    // 46-48 were Wan's UmT5 / DiT / VAE, removed with the family (plan 0.7).
    // The numbers are NOT reused: a subkind is persisted in cache extras, so
    // handing 46 to a different component would make a stale entry name the
    // wrong thing rather than name nothing.
    // 49-52 were the VLM captioner (JoyCaption / Qwen2.5-VL), removed with it
    // (2026-10-16). Not reused, for the same reason as 46-48.
    // LTX-2.3 22B (video). Four independently-evictable components — on a
    // 16 GiB card the text encoder and the DiT cannot be resident together.
    LtxGemma       = 53,
    LtxConnector   = 54,
    LtxDit         = 55,
    LtxTae         = 56,
    // The audio branch's connector: the same module type as LtxConnector with its own payload, row and weight.
    LtxAudioConnector = 93,
    // The LTX DiT's captured CUDA graph: its funded storage, a residency row of its own (never a pooled master).
    LtxGraph       = 94,
    // MiniMax-H3 fl2va. Four independently-evictable components: the text
    // encoder streams, the DiT is 11.9 GiB packed, and there are TWO
    // autoencoders because video and audio are generated jointly.
    H3Text         = 57,
    H3Dit          = 58,
    H3VideoVae     = 59,
    H3AudioVae     = 63,
    // MOSS-Image: the Qwen3.5-9B text encoder (hybrid Gated DeltaNet), the
    // 5B single-stream DiT and the FLUX.2 autoencoder. Three independently
    // evictable components: on a 12 GiB card the int8 encoder and the int8
    // DiT do not fit together, the W4A8 encoder and the DiT do.
    MossText       = 90,
    MossDit        = 91,
    MossVae        = 92,
    // Auxiliary
    Upscaler       = 60,    // RealESRGAN-family
    Tagger         = 61,    // PILOT2 / JTP-3
    Bgremover      = 62,    // BiRefNet
    Gemma4Vision   = 64,    // the Gemma 4 vision tower (EMBED: image encodings for the LLM)
    Gemma4KvPages  = 65,    // a segment of the Gemma 4 engine's KV pages in RAM (the CPU KV tier)
    Qwen3TextEmbedder = 66, // a Qwen3-Embedding model (EMBED: text vectors)
    Lora           = 70,
    // A checkpoint with a LoRA stack merged into its weights. It needs its own
    // subkind so ModelType::of can reach ModelRole::Bake: without one a baked
    // variant types as a plain checkpoint and silently loses the
    // [type-<family>-bakes] evict_priority that expresses what Cache<T>'s
    // `ephemeral=true` meant -- evict baked variants before clean bases.
    Bake           = 71,
    // Standalone VAE override (shared across SDXL checkpoints)
    VaeOverride    = 80,
};

std::string_view to_string(ModelSubkind k);

// The identity key. For most models the label
// is the file stem (e.g. "RealESRGAN_x2plus", "yiffymix_v61XL"). For
// composite checkpoints (SDXL) the same checkpoint label is used for
// every component subkind belonging to it.
struct ModelRef {
    ModelFamily  family  = ModelFamily::Unknown;
    ModelSubkind subkind = ModelSubkind::Unknown;
    std::string  label;

    bool operator==(const ModelRef& o) const noexcept {
        return family == o.family && subkind == o.subkind && label == o.label;
    }
};

struct ModelRefHash {
    std::size_t operator()(const ModelRef& r) const noexcept;
};

// The Model ABC and the Models registry that lived here are DELETED.
//
// They were a scaffold: Models::init() ran at startup, UpscalerModel and the
// aux factories registered themselves into it, and then nothing ever called
// resolve() -- the real loading went through six other caches. Its own header
// described it as wrapping those caches as adapters, so it was a facade over
// things that are themselves being replaced. ResidencyToken went with it: it
// was the return type of a Gpu::register_resident() that was never implemented.
//
// The replacement is ModelBase / Model<Module> (model_base.hpp) plus ModelPool /
// ModelCache (model_cache.hpp): one master per ContentKey with a real budget and
// a real LRU, and disposable per-card DeviceCopies underneath it.
//
// ModelRef and ModelSubkind above STAY -- they are the identity vocabulary the
// whole tree already speaks, and ContentKey is built on ModelRef.

}  // namespace foxburrow
