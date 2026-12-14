#include "foxburrow/family_traits.hpp"

#include "foxburrow/cost_model.hpp"

#include <algorithm>
#include <stdexcept>

namespace foxburrow {

namespace {
constexpr std::size_t MiB = 1024ull * 1024;
}

void register_builtin_families(FamilyRegistry& r) {
    using S = ModelSubkind;
    r.register_family({
        ModelFamily::SDXL, "sdxl_denoise_base", {Capability::of(ModelFamily::SDXL), Capability::hires_of(ModelFamily::SDXL)},
        {S::SdxlUnet, S::SdxlClipG, S::SdxlClipL, S::SdxlVae}, true,
        vram_coeff::kSdxlUnetGateBpp, "unet", vram_coeff::kSdxlUnetReserveBytes});
    r.register_family({
        ModelFamily::SD15, "sd15_denoise_base", {Capability::of(ModelFamily::SD15), Capability::hires_of(ModelFamily::SD15)},
        {S::Sd15Unet, S::Sd15Clip, S::Sd15Vae}});
    r.register_family({
        ModelFamily::Anima, "anima_dit_sample", {Capability::of(ModelFamily::Anima), Capability::hires_of(ModelFamily::Anima)},
        {S::AnimaDit, S::AnimaQwen3, S::AnimaVae}, true,
        vram_coeff::kAnimaDitGateBpp, "anima_dit", 4016ull * MiB});
    r.register_family({
        ModelFamily::ZImage, "zimage_dit_sample", {Capability::of(ModelFamily::ZImage), Capability::hires_of(ModelFamily::ZImage)},
        {S::ZImageS3Dit, S::ZImageQwen3, S::ZImageVae}, false,
        vram_coeff::kZImageDitGateBpp, "s3_dit", vram_coeff::kZImageDitReserveBytes});
    r.register_family({
        ModelFamily::Flux2, "flux2_dit_sample", {Capability::of(ModelFamily::Flux2), Capability::hires_of(ModelFamily::Flux2)},
        {S::Flux2Dit, S::Flux2Qwen3, S::Flux2Vae}, false,
        vram_coeff::kFlux2DitGateBpp, "flux2_dit", vram_coeff::kFlux2DitReserveBytes});
    r.register_family({
        ModelFamily::Moss, "moss_dit_sample", {Capability::of(ModelFamily::Moss), Capability::hires_of(ModelFamily::Moss)},
        {S::MossDit, S::MossText, S::MossVae}, true,
        vram_coeff::kMossDitGateBpp, "moss_dit", 5004ull * MiB});
    r.register_family({
        ModelFamily::LTX, "ltx_dit_sample", {Capability::of(ModelFamily::LTX)},
        {S::LtxGemma, S::LtxConnector, S::LtxDit, S::LtxTae}});
    r.register_family({
        ModelFamily::MinimaxH3, "h3_dit_sample", {Capability::of(ModelFamily::MinimaxH3)},
        {S::H3Text, S::H3Dit, S::H3VideoVae, S::H3AudioVae}});
}

FamilyRegistry::FamilyRegistry() { register_builtin_families(*this); }

FamilyRegistry& FamilyRegistry::instance() {
    static FamilyRegistry r;
    return r;
}

void FamilyRegistry::register_family(FamilyTraits t) {
    auto it = std::find_if(traits_.begin(), traits_.end(),
                           [&](const FamilyTraits& e) { return e.family == t.family; });
    if (it != traits_.end()) *it = std::move(t);
    else                     traits_.push_back(std::move(t));
}

const FamilyTraits* FamilyRegistry::find(ModelFamily f) const noexcept {
    for (const auto& t : traits_) if (t.family == f) return &t;
    return nullptr;
}

const FamilyTraits& FamilyRegistry::get(ModelFamily f) const {
    if (const auto* t = find(f)) return *t;
    throw std::runtime_error("FamilyRegistry: no traits registered for family '" +
                             std::string(family_to_string(f)) + "'");
}

const FamilyTraits* FamilyRegistry::find_by_defining_stage(
    std::string_view stage) const noexcept {
    for (const auto& t : traits_)
        if (t.defining_stage && stage == t.defining_stage) return &t;
    return nullptr;
}

const FamilyTraits* FamilyRegistry::find_by_capability(
    Capability cap) const noexcept {
    for (const auto& t : traits_)
        for (const auto& c : t.capabilities)
            if (c == cap) return &t;
    return nullptr;
}

std::vector<ModelFamily> FamilyRegistry::families() const {
    std::vector<ModelFamily> out;
    out.reserve(traits_.size());
    for (const auto& t : traits_) out.push_back(t.family);
    return out;
}

void FamilyRegistry::validate() const {
    for (const auto& t : traits_) {
        const std::string name(family_to_string(t.family));
        if (!t.defining_stage || !*t.defining_stage)
            throw std::runtime_error("FamilyRegistry: family '" + name +
                "' has no defining_stage — its lane capacity cannot be counted");
        if (t.components.empty())
            throw std::runtime_error("FamilyRegistry: family '" + name +
                "' declares no components");
    }
    // Two families claiming one defining stage would make lane counting
    // ambiguous, and the failure would show up as capacity drift rather than
    // as an error.
    for (std::size_t i = 0; i < traits_.size(); ++i)
        for (std::size_t k = i + 1; k < traits_.size(); ++k)
            if (std::string_view(traits_[i].defining_stage) ==
                std::string_view(traits_[k].defining_stage))
                throw std::runtime_error(
                    std::string("FamilyRegistry: '") + traits_[i].defining_stage +
                    "' is claimed by two families");
}

}  // namespace foxburrow
