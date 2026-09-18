#pragma once

#include "foxburrow/prepared_sdxl_model.hpp"
#include "foxburrow/sdxl_checkpoint_loader.hpp"
#include "foxburrow/lora_bake.hpp"
#include "foxburrow/sdxl_components.hpp"

namespace foxburrow {

struct SdxlRecipeLora {
    FileContentIdentity source;
    std::string name;
    float scale = 1.0f;
};

// Immutable metadata only. Scalar controls used by bake planning are funded
// temporarily and released before the compound source/derived promise begins.
struct SdxlHostRecipe {
    PreparedSdxlWeights seed;
    std::vector<SdxlRecipeLora> loras;
    SDXLCheckpointPayloads cached_payloads;
    std::shared_ptr<const SafetensorsFile> header;
    std::array<std::size_t, 4> component_bytes{};
    SdxlHostBakePlan bake;
    SdxlFp8HostPlan fp8;
    std::size_t vae_conversion_bytes = 0;
    std::size_t external_bytes = 0;

    static SdxlHostRecipe describe(PreparedSdxlWeights seed,
        std::vector<SdxlRecipeLora> loras, SDXLCheckpointPayloads cached_payloads);
    std::vector<ModelSource::PreparationRequest> external_sources() const;
    ModelSource::PreparationOutput output(SdxlHostReadOptions read_options) const;
    std::size_t minimum_full_peak() const;
};

} // namespace foxburrow
