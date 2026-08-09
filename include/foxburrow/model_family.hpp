#pragma once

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
};

inline std::string_view family_to_string(ModelFamily f) {
    switch (f) {
        case ModelFamily::SDXL:   return "sdxl";
        case ModelFamily::SD15:   return "sd15";
        case ModelFamily::ZImage: return "zimage";
        case ModelFamily::Flux2:  return "flux2";
        case ModelFamily::Anima:  return "anima";
        case ModelFamily::LTX:    return "ltx";
        case ModelFamily::MinimaxH3: return "h3";
        case ModelFamily::Unknown:
        default:                  return "unknown";
    }
}

inline ModelFamily family_from_string(std::string_view s) {
    if (s == "sdxl")   return ModelFamily::SDXL;
    if (s == "sd15")   return ModelFamily::SD15;
    if (s == "zimage") return ModelFamily::ZImage;
    if (s == "flux2")  return ModelFamily::Flux2;
    if (s == "anima")  return ModelFamily::Anima;
    if (s == "ltx")    return ModelFamily::LTX;
    if (s == "h3")     return ModelFamily::MinimaxH3;
    return ModelFamily::Unknown;
}

}  // namespace foxburrow
