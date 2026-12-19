#pragma once

// WHICH FILES A JOB OF A MODEL USES, decided in one place and asked by everything that needs to know:
// intake (a job whose files are not all ready is refused at the door), the dispatcher's bundle build
// (it takes its files from the answer) and the inventory (a model whose family's parts do not resolve
// is listed nowhere: ready_inventory.hpp). Every file in the answer is a Ready entry of the registry,
// asked live or of one snapshot (ReadyParts): nothing here looks at the disk.

#include "foxburrow/model_registry.hpp"

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace foxburrow {

// The request's own part choices. Empty asks for the family's fixed parts only.
struct BundleAsk {
    std::string text_encoder_override;   // MiniMax-H3: a file of its text_encoders directory
    std::filesystem::path sdxl_vae;      // SDXL: the standalone VAE the job decodes with (empty: the checkpoint's own)
    bool has_loras = false;
    bool has_ref_images = false;
};

struct BundleParts {
    std::optional<ModelEntry> text_encoder, vae, audio_vae, text_projection;
    std::optional<ModelEntry> h3_vdn_branch, h3_vdn_adapter, h3_adaln_grid;
    std::optional<ModelEntry> moss_distill_time, moss_distill_lora, moss_edit_adapter;
    // Files the job reads that its bundle does not carry (MOSS: the distillation's data space, the
    // full-precision weights and LoRAs a stack is merged into).
    std::vector<ModelEntry> also;
    // Empty when every part is ready. Otherwise what is not, in words for the refusal and the log, and
    // (when it is a file the burrow has) the file, so that it can be hashed first.
    std::string missing;
    std::filesystem::path missing_file;
    // The part may yet be ready here (a file being hashed or read again, or one whose read failed and
    // is tried again): such a job is tried again, where one whose part this burrow does not have is not.
    bool retry = false;

    std::vector<std::filesystem::path> files() const;
};

BundleParts resolve_bundle(const ReadyParts& registry, const ModelEntry& model, const BundleAsk& ask);

}  // namespace foxburrow
