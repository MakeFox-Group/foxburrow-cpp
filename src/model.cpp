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
        case ModelSubkind::LtxGemma:        return "ltx_gemma";
        case ModelSubkind::LtxConnector:    return "ltx_connector";
        case ModelSubkind::LtxDit:          return "ltx_dit";
        case ModelSubkind::LtxTae:          return "ltx_tae";
        case ModelSubkind::LtxAudioConnector: return "ltx_audio_connector";
        case ModelSubkind::LtxGraph:        return "ltx_graph";
        case ModelSubkind::H3Text:          return "h3_text";
        case ModelSubkind::H3Dit:           return "h3_dit";
        case ModelSubkind::H3VideoVae:      return "h3_video_vae";
        case ModelSubkind::H3AudioVae:      return "h3_audio_vae";
        case ModelSubkind::MossText:        return "moss_text";
        case ModelSubkind::MossDit:         return "moss_dit";
        case ModelSubkind::MossVae:         return "moss_vae";
        case ModelSubkind::Upscaler:        return "upscaler";
        case ModelSubkind::Tagger:          return "tagger";
        case ModelSubkind::Bgremover:       return "bgremover";
        case ModelSubkind::Gemma4Vision:    return "gemma4_vision";
        case ModelSubkind::Gemma4KvPages:   return "gemma4_kv_pages";
        case ModelSubkind::Qwen3TextEmbedder: return "qwen3_text_embedder";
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
