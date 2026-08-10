#pragma once

// FamilyTraits — per-family facts in ONE place, registered rather than switched.
//
// Today these facts are scattered across files that do not know about each
// other: family_defining_stage() lives in an anonymous namespace in
// dispatcher.cpp, family_resident_estimate_bytes() is a constexpr switch in
// cost_model.hpp, and the component list of a family is implicit in whichever
// pipeline loads it. Adding a family means finding all of them, and missing one
// does not fail to build -- it wedges that family's jobs in `queued`, silently.
//
// Registration replaces the switches. A family that forgets to register is
// caught at startup by validate(), not by a user waiting on a job that will
// never be placed.
//
// DELIBERATELY NOT HERE: a per-family `lora_mechanism`. SDXL applies LoRA BOTH
// ways -- at-output factors on the text encoders (component_manager registers
// subkind "at_output") and a fused bake into the UNet -- so the mechanism is
// per-component, and on some families per-dtype (baking a Z-Image LoRA to bf16
// misses the fp8 GEMM entirely). A single enum per family would be a false
// fact, and this struct is meant to be trusted. It lands with the LoRA
// migration, modelled from the code rather than guessed.

#include "foxburrow/gpu_class.hpp"
#include "foxburrow/model.hpp"
#include "foxburrow/model_family.hpp"
#include "foxburrow/model_type.hpp"

#include <cstddef>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace foxburrow {

struct FamilyTraits {
    ModelFamily family = ModelFamily::Unknown;

    // The stage that means "this card is running a job of this family", as
    // opposed to assisting someone else's. Lane counting keys on it: a card
    // that can only run ltx_vae_decode is not an LTX card, and counting it as
    // one over-advertises video capacity.
    const char* defining_stage = nullptr;

    // The capability strings the bot routes by, which map onto this family.
    // Both the plain and _hires spellings, because they share a defining stage.
    std::vector<std::string> capabilities;

    // Components the family loads. Used for keep-set construction and for
    // reporting; NOT for costing (that stays per-stage).
    std::vector<ModelSubkind> components;

    // KEEP HEURISTIC ONLY -- "is it worth holding this family's working set on
    // this card rather than tearing it down on the next switch". It is
    // deliberately allowed to UNDER-declare where a family's stages sequence
    // and never coexist: making LTX declare its honest ~25 GiB peak would make
    // have_room() false on every card in the fleet and re-create the
    // unconditional teardown, 3-8x per job instead of once. The authoritative
    // per-stage number remains Stage::expected_vram_cost(const Gpu&).
    //
    // It takes a GpuClass because quantization is a per-card fork of the same
    // master, and the forks are not small: LTX's Gemma is 8900 MiB packed on
    // Blackwell and 24576 MiB dequantised on Ada -- a 2.76x error, in the
    // dangerous direction, for any card that cannot execute NVFP4.
    std::function<std::size_t(const GpuClass&)> keep_estimate;

    // Does this family's pipeline actually CONSUME init_image / init_mask?
    //
    // Registered rather than switched, per this file's whole premise: a family
    // is added by REGISTRATION, and a submit-time gate holding a hardcoded list
    // would be one more place to forget when a family gains img2img.
    //
    // False for Z-Image and Flux2, whose pipelines contain ZERO references to
    // init_image -- so an img2img, inpaint or enhance request to either was
    // silently rendered as pure txt2img and reported as SUCCESS. Same
    // silent-substitution class as the sampler/scheduler `.value_or()` closed in
    // round 4: the daemon answered a different question than the one asked, with
    // no error and no log line.
    //
    // FIELDS APPEND AT THE END. Every register_family() call is positional
    // aggregate initialisation, so inserting mid-struct would silently
    // shift every later member; at the end, the existing registrations keep the
    // `true` default and only the two that differ have to say so.
    bool accepts_init_image = true;

    // ---- Pixel-ceiling advertisement (D14, plan §5.2) --------------------
    // Working-set bytes per output pixel at the defining stage — the SAME
    // vram_coeff gate coefficient admission uses, so advertisement and
    // admission answer from one arithmetic. 0 (the default) = this family
    // advertises no pixels-only ceiling: video geometry is token-gated per
    // claim, and a single pixel figure for it would be a lie.
    double gate_bpp = 0.0;
    // The weights the STATIC ceiling holds back for the family to run at all:
    // the largest resident copy of `reserve_subkind` (spelled exactly as
    // residency spells it), else reserve_fallback when none is resident.
    const char* reserve_subkind = nullptr;
    std::size_t reserve_fallback = 0;
};

class FamilyRegistry {
public:
    static FamilyRegistry& instance();

    void register_family(FamilyTraits);

    // Throws if the family was never registered. Callers reaching for a family
    // that does not exist is a build-time mistake, not a runtime condition.
    [[nodiscard]] const FamilyTraits& get(ModelFamily) const;
    [[nodiscard]] const FamilyTraits* find(ModelFamily) const noexcept;

    // Reverse lookups the dispatcher needs.
    [[nodiscard]] const FamilyTraits* find_by_defining_stage(std::string_view) const noexcept;
    [[nodiscard]] const FamilyTraits* find_by_capability(std::string_view) const noexcept;

    [[nodiscard]] std::vector<ModelFamily> families() const;

    // Called once at startup. Throws naming the offending family if one is
    // registered without a defining stage or a keep estimate -- both are
    // load-bearing, and a null one fails much later and much less clearly.
    void validate() const;

private:
    FamilyRegistry();
    std::vector<FamilyTraits> traits_;
};

// Populates the registry from the facts currently spread across
// cost_model.hpp and dispatcher.cpp. Called by FamilyRegistry's constructor.
void register_builtin_families(FamilyRegistry&);

}  // namespace foxburrow
