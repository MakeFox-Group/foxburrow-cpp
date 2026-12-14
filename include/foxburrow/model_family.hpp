#pragma once

#include <array>
#include <string>
#include <string_view>

namespace foxburrow {

// A "family" is a coherent generation pipeline: SDXL uses CLIP-L + CLIP-G +
// UNet + LDM-AutoencoderKL with eps/v-pred + Euler-Ancestral on Karras sigmas;
// ZImage uses Qwen3-4B + S3-DiT + Flux-AutoencoderKL with flow-matching.
// Each family is implemented by a concrete Pipeline subclass.
enum class ModelFamily {
    Unknown,
    SDXL,
    SD15,
    ZImage,
    Flux2,        // FLUX.2-klein (9B and 4B), rectified-flow DiT + BFL AE + Qwen3
    Anima,        // NVIDIA Cosmos-Predict2-2B DiT + llm_adapter + Qwen3-0.6B + Qwen-Image VAE
    // Wan is REMOVED (plan section 0.7). Not a gap in the numbering to fill:
    // the family has no pipeline, no stages, no decomposer and no registration,
    // so there is nothing for the label to name.
    LTX,          // LTX-2.3 22B video: Gemma 3 12B + connector + LTX DiT + TAEHV + NVENC
    MinimaxH3,    // MiniMax-H3 fl2va: Qwen3-VL-32B + packed audio+video DiT + two VAEs
    Moss,         // MOSS-Image 5B single-stream DiT + Qwen3.5-9B text encoder + FLUX.2 VAE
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

constexpr ModelFamily family_from_string(std::string_view s) {
    if (s == "sdxl")   return ModelFamily::SDXL;
    if (s == "sd15")   return ModelFamily::SD15;
    if (s == "zimage") return ModelFamily::ZImage;
    if (s == "flux2")  return ModelFamily::Flux2;
    if (s == "anima")  return ModelFamily::Anima;
    if (s == "ltx")    return ModelFamily::LTX;
    if (s == "h3")     return ModelFamily::MinimaxH3;
    if (s == "moss")   return ModelFamily::Moss;
    return ModelFamily::Unknown;
}

}  // namespace foxburrow
