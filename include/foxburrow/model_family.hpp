#pragma once

#include <c10/core/ScalarType.h>

#include <array>
#include <string>
#include <string_view>

namespace foxburrow {

// A "family" is a model ARCHITECTURE: what a checkpoint is and what a LoRA is
// for. Some this daemon runs, each by a concrete Pipeline subclass (SDXL: CLIP-L
// + CLIP-G + UNet + LDM-AutoencoderKL; ZImage: Qwen3-4B + S3-DiT + Flux
// AutoencoderKL; ...): those are the members of kImageFamilies and
// kVideoFamilies below, and family_has_pipeline() says so. The others have no
// pipeline, stage, decomposer, capability or model group here. They are members
// so that a LoRA of one is REPORTED as what it is (the registry's classifier)
// and never as a family that is run.
//
// The bot has the same members in the same order as FoxModel.ModelType
// (makefoxsrv/cs/FoxModel.cs), each joined to its member here by the word of
// family_to_string; a member added here is added there.
enum class ModelFamily {
    Unknown,
    SDXL,
    SD15,
    ZImage,
    Flux2,        // FLUX.2-klein (9B and 4B), rectified-flow DiT + BFL AE + Qwen3
    Anima,        // NVIDIA Cosmos-Predict2-2B DiT + llm_adapter + Qwen3-0.6B + Qwen-Image VAE
    LTX,          // LTX-2.3 22B video: Gemma 3 12B + connector + LTX DiT + TAEHV + NVENC
    MinimaxH3,    // MiniMax-H3 fl2va: Qwen3-VL-32B + packed audio+video DiT + two VAEs
    Moss,         // MOSS-Image 5B single-stream DiT + Qwen3.5-9B text encoder + FLUX.2 VAE
    // ---- no pipeline here: the architecture of a LoRA file, nothing more ----
    SD2,          // Stable Diffusion 2.x (OpenCLIP-H, cross-attention 1024)
    Flux1,        // FLUX.1 dev / schnell / Kontext / Krea, and Chroma (the same tensors)
    Qwen,         // Qwen-Image
    HiDream,      // HiDream-I1
    Wan,          // Wan 2.x video. Its pipeline was REMOVED (plan section 0.7) and stays
                  // removed; the member is back only as the name of a LoRA's architecture.
    HunyuanVideo,
    SD3,          // Stable Diffusion 3 / 3.5
    HunyuanDiT,
    AuraFlow,
    Lumina2,
    PixArt,
    Mochi,
};

constexpr std::string_view family_to_string(ModelFamily f) {
    switch (f) {
        case ModelFamily::SDXL:   return "sdxl";
        case ModelFamily::SD15:   return "sd15";
        case ModelFamily::ZImage: return "zimage";
        case ModelFamily::Flux2:  return "flux2";
        case ModelFamily::Anima:  return "anima";
        case ModelFamily::LTX:    return "ltx";
        case ModelFamily::MinimaxH3: return "h3";
        case ModelFamily::Moss:   return "moss";
        case ModelFamily::SD2:          return "sd2";
        case ModelFamily::Flux1:        return "flux1";
        case ModelFamily::Qwen:         return "qwen";
        case ModelFamily::HiDream:      return "hidream";
        case ModelFamily::Wan:          return "wan";
        case ModelFamily::HunyuanVideo: return "hunyuan_video";
        case ModelFamily::SD3:          return "sd3";
        case ModelFamily::HunyuanDiT:   return "hunyuan_dit";
        case ModelFamily::AuraFlow:     return "auraflow";
        case ModelFamily::Lumina2:      return "lumina2";
        case ModelFamily::PixArt:       return "pixart";
        case ModelFamily::Mochi:        return "mochi";
        case ModelFamily::Unknown:
        default:                  return "unknown";
    }
}

// VIDEO FAMILIES — the ones whose working set is measured in tens of GiB.
//
// This exists because per-FAMILY caps cannot bound a SUM. `ltx:1` and `h3:1`
// each admit one job and are both satisfied by running an LTX job and an H3 job
// at the same time -- which on Glucose meant h3_text (14,956 MiB) + h3_dit
// (12,031 MiB) + LTX on one 32 GiB card, `device_free=84 MiB`, and a teardown
// that returned 0 MiB because there was nothing unpinned left to give.
//
// A card runs ONE video generation at a time. Group membership is a property of
// the family, so it lives with the family rather than being spelled out at each
// gate -- a new video engine joins by being listed here, not by every call site
// remembering it exists.
// THE list, so membership and enumeration cannot disagree: a gate that asks
// "is this video?" and a gate that asks "what video work is running?" must
// never be able to answer from different sets.
inline constexpr std::array<ModelFamily, 2> kVideoFamilies{
    ModelFamily::LTX, ModelFamily::MinimaxH3};

inline bool family_is_video(ModelFamily f) {
    for (ModelFamily v : kVideoFamilies)
        if (v == f) return true;
    return false;
}

// THE list of image families, as kVideoFamilies is of video.
inline constexpr std::array<ModelFamily, 6> kImageFamilies{
    ModelFamily::SDXL, ModelFamily::SD15, ModelFamily::ZImage,
    ModelFamily::Flux2, ModelFamily::Anima, ModelFamily::Moss};

inline bool family_is_image(ModelFamily f) {
    for (ModelFamily v : kImageFamilies)
        if (v == f) return true;
    return false;
}

// Whether this daemon runs the family (has a pipeline for it): an image family
// or a video one, by the two lists above. A word that names a family is taken
// for a capability, a model group, a sampler menu or a demand only when this
// holds; the families that are a LoRA's architecture and nothing more are not.
inline bool family_has_pipeline(ModelFamily f) {
    return family_is_image(f) || family_is_video(f);
}

// Which image family a card that runs one image family at a time
// (max_parallel image_families) goes to first when jobs of several wait
// (owner, 2026-11-27): MOSS-Image ahead of the other image families. Video is
// ahead of every image family by its own drain (Gpu::video_demanded).
inline int image_family_priority(ModelFamily f) {
    return f == ModelFamily::Moss ? 1 : 0;
}

// The cap key a family shares with its group, or empty when it is capped only
// under its own name. Kept next to family_is_video so the two cannot drift.
inline std::string_view family_group_key(ModelFamily f) {
    return family_is_video(f) ? std::string_view{"video"} : std::string_view{};
}

// The dtype a family's diffusion pipeline computes in: ONE answer for the dispatcher that builds the pipeline and
// the resource plans that trace it (Z-Image's text plan traced at the configured Half while its pipeline ran
// bfloat16, so every Z-Image text encode was refused at its first attention, 2026-12-17). Z-Image, Flux2, Anima
// and MOSS compute in bfloat16; every other family in the configured inference dtype.
inline c10::ScalarType family_compute_dtype(ModelFamily f, c10::ScalarType configured) {
    switch (f) {
        case ModelFamily::ZImage:
        case ModelFamily::Flux2:
        case ModelFamily::Anima:
        case ModelFamily::Moss: return c10::kBFloat16;
        default: return configured;
    }
}

constexpr ModelFamily family_from_string(std::string_view s) {
    if (s == "sdxl")   return ModelFamily::SDXL;
    if (s == "sd15")   return ModelFamily::SD15;
    if (s == "zimage") return ModelFamily::ZImage;
    if (s == "flux2")  return ModelFamily::Flux2;
    if (s == "anima")  return ModelFamily::Anima;
    if (s == "ltx")    return ModelFamily::LTX;
    if (s == "h3")     return ModelFamily::MinimaxH3;
    if (s == "moss")   return ModelFamily::Moss;
    if (s == "sd2")           return ModelFamily::SD2;
    if (s == "flux1")         return ModelFamily::Flux1;
    if (s == "qwen")          return ModelFamily::Qwen;
    if (s == "hidream")       return ModelFamily::HiDream;
    if (s == "wan")           return ModelFamily::Wan;
    if (s == "hunyuan_video") return ModelFamily::HunyuanVideo;
    if (s == "sd3")           return ModelFamily::SD3;
    if (s == "hunyuan_dit")   return ModelFamily::HunyuanDiT;
    if (s == "auraflow")      return ModelFamily::AuraFlow;
    if (s == "lumina2")       return ModelFamily::Lumina2;
    if (s == "pixart")        return ModelFamily::PixArt;
    if (s == "mochi")         return ModelFamily::Mochi;
    return ModelFamily::Unknown;
}

}  // namespace foxburrow
