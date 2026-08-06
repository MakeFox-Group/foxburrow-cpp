#include "foxburrow/model.hpp"

namespace foxburrow {

std::string_view to_string(ModelSubkind k) {
    switch (k) {
        case ModelSubkind::SdxlUnet:        return "sdxl_unet";
        case ModelSubkind::SdxlClipL:       return "sdxl_clip_l";
        case ModelSubkind::SdxlClipG:       return "sdxl_clip_g";
        case ModelSubkind::SdxlVae:         return "sdxl_vae";
        case ModelSubkind::Sd15Unet:        return "sd15_unet";
        case ModelSubkind::Sd15Vae:         return "sd15_vae";
        case ModelSubkind::Sd15Clip:        return "sd15_clip";
        case ModelSubkind::ZImageQwen3:     return "zimage_qwen3";
        case ModelSubkind::ZImageS3Dit:     return "zimage_s3_dit";
        case ModelSubkind::ZImageVae:       return "zimage_vae";
        case ModelSubkind::Flux2Qwen3:      return "flux2_qwen3";
        case ModelSubkind::Flux2Dit:        return "flux2_dit";
        case ModelSubkind::Flux2Vae:        return "flux2_vae";
        case ModelSubkind::AnimaQwen3:      return "anima_qwen3";
        case ModelSubkind::AnimaDit:        return "anima_dit";
        case ModelSubkind::AnimaVae:        return "anima_vae";
        case ModelSubkind::WanUmT5:         return "wan_umt5";
        case ModelSubkind::WanDit:          return "wan_dit";
        case ModelSubkind::WanVae:          return "wan_vae";
        case ModelSubkind::LtxGemma:        return "ltx_gemma";
        case ModelSubkind::LtxConnector:    return "ltx_connector";
        case ModelSubkind::LtxDit:          return "ltx_dit";
        case ModelSubkind::LtxTae:          return "ltx_tae";
        case ModelSubkind::H3Text:          return "h3_text";
        case ModelSubkind::H3Dit:           return "h3_dit";
        case ModelSubkind::H3VideoVae:      return "h3_video_vae";
        case ModelSubkind::H3AudioVae:      return "h3_audio_vae";
        case ModelSubkind::Vlm:             return "vlm";
        case ModelSubkind::JoyCapLlama3:    return "joycap_llama3";
        case ModelSubkind::JoyCapProjector: return "joycap_projector";
        case ModelSubkind::JoyCapSiglip:    return "joycap_siglip";
        case ModelSubkind::Upscaler:        return "upscaler";
        case ModelSubkind::Tagger:          return "tagger";
        case ModelSubkind::Bgremover:       return "bgremover";
        case ModelSubkind::Lora:            return "lora";
        case ModelSubkind::Bake:            return "bake";
        case ModelSubkind::VaeOverride:     return "vae_override";
        default:                            return "unknown";
    }
}

std::size_t ModelRefHash::operator()(const ModelRef& r) const noexcept {
    std::size_t h = std::hash<int>{}(static_cast<int>(r.family));
    h ^= std::hash<int>{}(static_cast<int>(r.subkind))
         + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<std::string>{}(r.label)
         + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

}  // namespace foxburrow
