#include "foxburrow/bundle_resolve.hpp"

#include "foxburrow/ltx_pipeline.hpp"
#include "foxburrow/minimax_h3_pipeline.hpp"
#include "foxburrow/moss_pipeline.hpp"
#include "foxburrow/runtime_tuning.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace foxburrow {

std::vector<std::filesystem::path> BundleParts::files() const {
    std::vector<std::filesystem::path> out;
    for (const auto* part : {&text_encoder, &vae, &audio_vae, &text_projection, &h3_vdn_branch, &h3_vdn_adapter,
                             &h3_adaln_grid, &moss_distill_time, &moss_distill_lora, &moss_edit_adapter})
        if (*part) out.push_back((*part)->path);
    for (const auto& entry : also) out.push_back(entry.path);
    return out;
}

BundleParts resolve_bundle(const ReadyParts& registry, const ModelEntry& model, const BundleAsk& ask) {
    BundleParts parts;
    // A part the configuration names by its path: the registry's Ready file there.
    const auto file = [&](std::optional<ModelEntry>& slot, const std::filesystem::path& path, std::string_view what) {
        if (!path.has_filename()) {   // (a setting left empty names its directory)
            parts.missing = std::string(what) + " is not configured on this burrow";
            return false;
        }
        slot = registry.ready_file(path);
        if (slot) return true;
        if (registry.known_file(path)) {
            parts.missing = std::string(what) + " " + path.filename().string() + " is not ready yet (still being hashed)";
            parts.missing_file = path;
            parts.retry = true;
        } else if (registry.read_failed_file(path)) {
            parts.missing = std::string(what) + " " + path.filename().string() +
                            " could not be read on this burrow (it is tried again)";
            parts.retry = true;
        } else {
            parts.missing = "this burrow does not have " + std::string(what) + " " + path.filename().string();
        }
        return false;
    };
    // A part found by its kind: the family holds one (or two precisions of one).
    const auto of_kind = [&](std::optional<ModelEntry>& slot, ModelKind kind, std::string_view what,
                             ReadyPick pick = ReadyPick::First) {
        slot = registry.first_ready(kind, pick);
        if (!slot) {
            // (a file being read is of no kind yet: while one that may be this part is, the job is
            // tried again)
            parts.retry = registry.reading_files(kind);
            parts.missing = "no " + std::string(what) + " is ready on this burrow" +
                            (parts.retry ? " yet (files are still being hashed)" : "");
        }
        return slot.has_value();
    };
    const auto also = [&](const std::filesystem::path& path, std::string_view what) {
        std::optional<ModelEntry> entry;
        if (!file(entry, path, what)) return false;
        parts.also.push_back(std::move(*entry));
        return true;
    };

    switch (family_of(model.kind)) {
        case ModelFamily::ZImage: {
            // (two precisions of the Qwen3 encoder may be held: the smaller fits the 8 GB card, and a
            // DiT named for full precision takes the larger)
            std::string lname = model.name;
            std::transform(lname.begin(), lname.end(), lname.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            const bool full = lname.find("bf16") != std::string::npos || lname.find("fp16") != std::string::npos;
            of_kind(parts.vae, ModelKind::ZImageVAE, "Z-Image VAE") &&
                of_kind(parts.text_encoder, ModelKind::ZImageTextEncoder, "Z-Image text encoder",
                        full ? ReadyPick::Largest : ReadyPick::Smallest);
            break;
        }
        case ModelFamily::Flux2:
            of_kind(parts.vae, ModelKind::Flux2VAE, "Flux2 VAE") &&
                of_kind(parts.text_encoder, ModelKind::Flux2TextEncoder, "Flux2 text encoder");
            break;
        case ModelFamily::Anima:
            of_kind(parts.vae, ModelKind::AnimaVAE, "Anima (Qwen-Image) VAE") &&
                of_kind(parts.text_encoder, ModelKind::AnimaTextEncoder, "Anima (Qwen3-0.6B) text encoder");
            break;
        case ModelFamily::LTX:
            file(parts.text_encoder, ltx_gemma_path(), "the LTX text encoder") &&
                file(parts.text_projection, ltx_proj_path(), "the LTX text projection") &&
                file(parts.vae, ltx_vae_path(), "the LTX video VAE");
            break;
        case ModelFamily::MinimaxH3: {
            const bool whole =
                (ask.text_encoder_override.empty()
                     ? file(parts.text_encoder, h3_text_path(), "the H3 text encoder")
                     : file(parts.text_encoder, h3_text_dir() / ask.text_encoder_override,
                            "the requested H3 text encoder")) &&
                file(parts.vae, h3_video_vae_path(), "the H3 video VAE") &&
                file(parts.audio_vae, h3_audio_vae_path(), "the H3 audio VAE");
            if (!whole) break;
            if (runtime_tuning().h3_vdn) {
                const auto dir = h3_dir() / runtime_tuning().h3_vdn_dir;
                if (!file(parts.h3_vdn_branch, dir / "linear_branch" / "model.safetensors", "the H3 VDN branch") ||
                    !file(parts.h3_vdn_adapter, dir / "adapters" / "default" / "adapter_model.safetensors",
                          "the H3 VDN adapter"))
                    break;
            }
            // (optional: a burrow without the table runs LoRAs without their adaLN adapters, said by
            // the pipeline; one that has it uses it only once it is ready)
            if (ask.has_loras && registry.known_file(h3_adaln_curve_grid_path()))
                file(parts.h3_adaln_grid, h3_adaln_curve_grid_path(), "the H3 adaLN table");
            break;
        }
        case ModelFamily::Moss: {
            try {
                const auto settings = moss_settings();
                if (!file(parts.text_encoder, moss_path(settings.text_encoder), "the MOSS text encoder") ||
                    !file(parts.vae, moss_path(settings.vae), "the MOSS VAE"))
                    break;
                // (a distilled name resolves to its base file under another name)
                const bool distilled = !moss_distilled_base(model.name).empty() && model.path.stem().string() != model.name;
                if (distilled) {
                    const auto dir = moss_path(settings.distill_dir);
                    if (!file(parts.moss_distill_time, dir / "time_embedding.safetensors", "the MOSS distillation's time embedding") ||
                        !file(parts.moss_distill_lora, dir / "lora.safetensors", "the MOSS distillation adapter") ||
                        !also(dir / "dataspace.safetensors", "the MOSS distillation's data space"))
                        break;
                }
                if (ask.has_ref_images) {
                    if (settings.edit_adapter.empty()) {
                        parts.missing = "this burrow has no MOSS edit adapter ([moss] edit_adapter) and takes no reference pictures";
                        break;
                    }
                    if (!file(parts.moss_edit_adapter, moss_edit_adapter(), "the MOSS edit adapter")) break;
                }
                // A stack (a request's LoRAs, the edit adapter) is merged into the DiT's full-precision
                // weights; the distilled variant carries its stack as factors instead.
                if ((ask.has_loras || ask.has_ref_images) && !distilled) {
                    const auto full = moss_full_precision_paths(model.path);
                    if (!full) {
                        parts.missing = "MOSS: this burrow has no full-precision source for " +
                            model.path.filename().string() + " ([moss-full-precision]), which a LoRA is merged into; "
                            "it cannot run LoRAs on this model";
                        break;
                    }
                    if (!also(full->weights, "the MOSS full-precision weights")) break;
                    for (const auto& [lora, strength] : full->loras)
                        if (!also(lora, "the MOSS full-precision LoRA")) break;
                }
            } catch (const std::exception& error) {
                parts.missing = error.what();   // (a [moss] setting that names nothing)
            }
            break;
        }
        case ModelFamily::SDXL:
            // (the checkpoint is the model; a standalone VAE, the request's or the burrow's default,
            // is a part like any other: a Ready file of the registry)
            if (!ask.sdxl_vae.empty() && file(parts.vae, ask.sdxl_vae, "the VAE") &&
                parts.vae->kind != ModelKind::StandaloneVAE && parts.vae->kind != ModelKind::NamedFile) {
                // (a file of another kind at that path is no VAE: a checkpoint named as one)
                parts.missing = "the VAE " + ask.sdxl_vae.filename().string() + " is not a VAE";
                parts.vae.reset();
            }
            break;
        default:
            break;   // (SD1.5: the checkpoint is the model)
    }
    return parts;
}

}  // namespace foxburrow
