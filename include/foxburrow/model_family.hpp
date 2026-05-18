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
};

inline std::string_view family_to_string(ModelFamily f) {
    switch (f) {
        case ModelFamily::SDXL:   return "sdxl";
        case ModelFamily::SD15:   return "sd15";
        case ModelFamily::ZImage: return "zimage";
        case ModelFamily::Unknown:
        default:                  return "unknown";
    }
}

inline ModelFamily family_from_string(std::string_view s) {
    if (s == "sdxl")   return ModelFamily::SDXL;
    if (s == "sd15")   return ModelFamily::SD15;
    if (s == "zimage") return ModelFamily::ZImage;
    return ModelFamily::Unknown;
}

}  // namespace foxburrow
