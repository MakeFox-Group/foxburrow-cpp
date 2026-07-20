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
        case ModelSubkind::JoyCapLlama3:    return "joycap_llama3";
        case ModelSubkind::JoyCapProjector: return "joycap_projector";
        case ModelSubkind::JoyCapSiglip:    return "joycap_siglip";
        case ModelSubkind::Upscaler:        return "upscaler";
        case ModelSubkind::Tagger:          return "tagger";
        case ModelSubkind::Bgremover:       return "bgremover";
        case ModelSubkind::Lora:            return "lora";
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

Model::Model(ModelRef ref, std::filesystem::path path)
    : ref_(std::move(ref)), path_(std::move(path)) {}

Model::~Model() = default;

void Model::touch() {
    last_used_at_ = std::chrono::steady_clock::now();
    ++access_count_;
}

void Model::note_load() {
    loaded_at_    = std::chrono::steady_clock::now();
    last_used_at_ = loaded_at_;
    ++access_count_;
}

void Model::note_unload() {
    // Keep loaded_at_/last_used_at_ as historical markers; the
    // resident_on() override is the source of truth for "is it here?".
}

}  // namespace foxburrow
