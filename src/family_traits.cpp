#include "foxburrow/family_traits.hpp"

#include "foxburrow/cost_model.hpp"
#include "foxburrow/ltx_pipeline.hpp"   // ltx_measured_keep_bytes: real shapes, not constants
#include "foxburrow/minimax_h3_pipeline.hpp"   // h3_measured_keep_bytes

#include <algorithm>
#include <stdexcept>

namespace foxburrow {

namespace {
constexpr std::size_t MiB = 1024ull * 1024;
}

void register_builtin_families(FamilyRegistry& r) {
    using S = ModelSubkind;

    // ---- SDXL ------------------------------------------------------------
    // UNet + CLIP-G + CLIP-L + VAE, mirroring ComponentSizes. Card-invariant:
    // SDXL runs bf16 everywhere in this tree.
    r.register_family({
        ModelFamily::SDXL, "sdxl_denoise_base", {"sdxl", "sdxl_hires"},
        {S::SdxlUnet, S::SdxlClipG, S::SdxlClipL, S::SdxlVae},
        [](const GpuClass&) {
            return (5100ull + 1400 + 250 + 340) * MiB;
        },
        /*accepts_init_image=*/true,
        // Advertisement: same gate coefficient as admission; residency spells
        // the SDXL UNet subkind "unet" (sdxl_component_owner.cpp).
        vram_coeff::kSdxlUnetGateBpp, "unet", vram_coeff::kSdxlUnetReserveBytes});

    // ---- SD15 ------------------------------------------------------------
    r.register_family({
        ModelFamily::SD15, "sd15_denoise_base", {"sd15", "sd15_hires"},
        {S::Sd15Unet, S::Sd15Clip, S::Sd15Vae},
        [](const GpuClass&) { return (1700ull + 250 + 340) * MiB; }});

    // ---- Anima -----------------------------------------------------------
    // DiT + Qwen3-0.6B + Qwen-Image VAE. The DiT is the fork: 2441 MiB as fp8
    // where there are fp8 tensor cores, 4009 MiB in bf16 where there are not
    // (measured, 3090 Ti vs the rest of the fleet). The single 5000 MiB
    // constant this replaces over-reserves ~1.7x on every fp8-capable card.
    r.register_family({
        ModelFamily::Anima, "anima_dit_sample", {"anima", "anima_hires"},
        {S::AnimaDit, S::AnimaQwen3, S::AnimaVae},
        [](const GpuClass& gc) {
            const std::size_t dit = gc.fp8_tensorcores ? 2441ull * MiB : 4016ull * MiB;
            return dit + 1137 * MiB /*qwen3-0.6b*/ + 507 * MiB /*vae*/;
        },
        /*accepts_init_image=*/true,
        // Reserve fallback is the bf16 (worst) DiT: the ceiling is static and
        // card-blind here, and under-advertising a little on fp8 cards beats
        // over-advertising on the cards that dequantise.
        vram_coeff::kAnimaDitGateBpp, "anima_dit", 4016ull * MiB});

    // ---- Z-Image ---------------------------------------------------------
    // NOTE the Qwen3 figure: the switch this replaces used a hardcoded 4000
    // MiB against kZImageQwen3WeightsBytes = 1319 MiB, a 3x disagreement in
    // the same file. The measured constant is the honest one.
    r.register_family({
        ModelFamily::ZImage, "zimage_dit_sample", {"zimage", "zimage_hires"},
        {S::ZImageS3Dit, S::ZImageQwen3, S::ZImageVae},
        [](const GpuClass&) {
            return vram_coeff::kZImageDitReserveBytes +
                   vram_coeff::kZImageQwen3WeightsBytes;
        },
        /*accepts_init_image=*/false,   // zimage_pipeline.cpp: 0 references
        vram_coeff::kZImageDitGateBpp, "s3_dit",
        vram_coeff::kZImageDitReserveBytes});

    // ---- Flux2 -----------------------------------------------------------
    r.register_family({
        ModelFamily::Flux2, "flux2_dit_sample", {"flux2", "flux2_hires"},
        {S::Flux2Dit, S::Flux2Qwen3, S::Flux2Vae},
        [](const GpuClass&) {
            return vram_coeff::kFlux2DitReserveBytes + 4000ull * MiB;
        },
        /*accepts_init_image=*/false,   // flux2_pipeline.cpp: 0 references
        vram_coeff::kFlux2DitGateBpp, "flux2_dit",
        vram_coeff::kFlux2DitReserveBytes});

    // ---- LTX -------------------------------------------------------------
    // Gemma dominates and does NOT stream; the DiT does. NVFP4 stays PACKED
    // only where there are fp4 tensor cores -- elsewhere it must be
    // dequantised on load, which COSTS VRAM rather than saving it. Declaring
    // the packed figure on an Ada card understates by ~15 GiB.
    r.register_family({
        ModelFamily::LTX, "ltx_dit_sample", {"ltx"},
        {S::LtxGemma, S::LtxConnector, S::LtxDit, S::LtxTae},
        [](const GpuClass& gc) {
            // MEASURED FIRST. Sum the installed checkpoint's real tensor shapes
            // rather than trusting hand-written constants — NVFP4 packs at
            // ~4.25 bits/param, so any figure carried over from a bf16 or fp8
            // build is wrong by 3-4x, and the same file dequantises to something
            // else again on a card without fp4 tensor cores. Returns 0 when the
            // files are not installed, in which case the constants below are the
            // only answer available.
            if (const std::size_t measured =
                    ltx_measured_keep_bytes(gc.fp4_tensorcores);
                measured > 0) {
                return measured;
            }
            const std::size_t gemma = gc.fp4_tensorcores
                ? vram_coeff::kLtxGemmaBytesNvfp4
                : vram_coeff::kLtxGemmaBytesNvfp4OnAda;
            // THE DiT FIGURE MUST MATCH WHAT THIS CARD WILL ACTUALLY HOLD.
            //
            // This returned kLtxDitBytes — the 1 GiB BLOCK-STREAMING working set
            // — on every card. But load_dit prefers a RESIDENT load and only
            // streams when the blocks do not fit, so on a 32 GiB card the truth
            // is ~10 GiB, and the connectors and TAE sit alongside it.
            //
            // Admission charges a family's working set from this, so LTX was
            // costed at ~9.9 GiB while genuinely occupying ~24 GiB (Gemma 8.7 +
            // DiT 9.8 + connectors 3.75 + TAE 1.4). The gate then cheerfully
            // admitted three SDXL lanes alongside a video job and the card
            // thrashed: 2542 allocator-OOM retries, a 73 s dit_sample and a 62 s
            // sdxl_denoise_base, with ~17 GiB trapped in fragmented segments.
            //
            // Same card-aware rule as LtxDitSampleStage::expected_vram_cost, and
            // the connectors + TAE are counted because they stay resident across
            // the job rather than being torn down between stages. A card too
            // small for a resident DiT still gets the streaming figure, which is
            // the case the original under-declaration existed to protect.
            const std::size_t resident_set = gemma
                                           + vram_coeff::kLtxDitResidentBytes
                                           + vram_coeff::kLtxConnBytes
                                           + vram_coeff::kLtxAudioConnBytes
                                           + vram_coeff::kLtxTaeBytes;
            if (gc.vram_bytes == 0 || resident_set <= gc.vram_bytes) return resident_set;
            return gemma + vram_coeff::kLtxDitBytes;
        }});

    // ---- MiniMax-H3 ------------------------------------------------------
    // The DiT dominates and does NOT stream; the TEXT ENCODER does, which is the
    // inversion of LTX. So the keep estimate counts the text encoder's resident
    // WINDOW (~4.2 GiB) rather than its 15.7 GiB file — and counts the DiT at
    // its packed size only where there are fp4 tensor cores, because
    // dequantising fp4 makes it four times bigger, not smaller.
    r.register_family({
        ModelFamily::MinimaxH3, "h3_dit_sample", {"h3"},
        {S::H3Text, S::H3Dit, S::H3VideoVae, S::H3AudioVae},
        [](const GpuClass& gc) {
            // MEASURED FIRST, from the installed files' real tensor shapes —
            // hand-written constants for an NVFP4 checkpoint are wrong by 3-4x
            // in whichever direction the author last guessed.
            if (const std::size_t measured =
                    h3_measured_keep_bytes(gc.fp4_tensorcores, gc.vram_bytes);
                measured > 0) {
                return measured;
            }
            const std::size_t dit = gc.fp4_tensorcores
                ? vram_coeff::kH3DitBytesNvfp4
                : vram_coeff::kH3DitBytesDequant;
            return dit + vram_coeff::kH3TextResidentBytes
                       + vram_coeff::kH3VideoVaeBytes
                       + vram_coeff::kH3AudioVaeBytes;
        }});

    // Wan is NOT registered (plan section 0.7). Registration is what advertises
    // a capability and what makes a family discoverable, so leaving the row here
    // would offer work the burrow can no longer do: the pipeline, the stages and
    // the decomposer are all gone.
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
    std::string_view cap) const noexcept {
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
        if (!t.keep_estimate)
            throw std::runtime_error("FamilyRegistry: family '" + name +
                "' has no keep_estimate — residency decisions for it would be blind");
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
