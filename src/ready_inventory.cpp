#include "foxburrow/ascii_case.hpp"
#include "foxburrow/ready_inventory.hpp"

#include "foxburrow/bundle_resolve.hpp"
#include "foxburrow/moss_pipeline.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cctype>
#include <map>

namespace foxburrow {

namespace {
// The order of the checkpoint lists: family by family, as they have always been sent.
int checkpoint_rank(ModelKind kind) {
    switch (kind) {
        case ModelKind::SDXLCheckpoint: return 0;
        case ModelKind::SD15Checkpoint: return 1;
        case ModelKind::ZImageDiT:      return 2;
        case ModelKind::Flux2DiT:       return 3;
        case ModelKind::AnimaDiT:       return 4;
        case ModelKind::MossDiT:        return 5;
        case ModelKind::LtxDiT:         return 6;
        case ModelKind::H3DiT:          return 7;
        default:                        return 8;
    }
}
}  // namespace

bool ReadyInventory::lists(ModelFamily family) const {
    return std::any_of(checkpoints.begin(), checkpoints.end(),
                       [&](const ModelEntry& e) { return family_of(e.kind) == family; });
}

std::vector<ModelEntry> ReadyInventory::checkpoints_of(ModelKind kind) const {
    std::vector<ModelEntry> out;
    for (const auto& e : checkpoints)
        if (e.kind == kind) out.push_back(e);
    return out;
}

ReadyInventory ready_inventory(const ModelRegistry& registry, const BundleAsk& ask, const Viewer& viewer) {
    const auto began = std::chrono::steady_clock::now();   // (its cost, at debug: design 3.1 T6, under 1 ms)
    ReadySnapshot snapshot = registry.ready_snapshot(viewer);
    ReadyInventory out;
    out.embeddings = registry.embeddings(viewer);
    out.private_lora_hashes = snapshot.private_lora_hashes;
    for (const auto& e : snapshot.unready) {
        // (a file whose read failed is tried again at the next sweep: not being read now. One read
        // again is of the family it was. One not yet read carries only its directory's hint: the
        // LoRA directories' are catalogue LoRAs, of no family's parts; any other may be anything.)
        if (e.status == HashStatus::Failed || side_kind(e.kind)) continue;
        if (e.status == HashStatus::Rereading) out.reading_families.insert(family_of(e.kind));
        else if (e.kind != ModelKind::LoRA) out.reading_unclassified = true;
    }

    // A plain MOSS DiT is also offered as its 8-step run-time variant, "<stem><distill_suffix>", when
    // the distillation's files are ready.
    const bool distill = moss_distill_available();
    const std::string distill_suffix = distill ? moss_settings().distill_suffix : std::string();

    // (a family's fixed parts are the same for every model of it: resolved once per family)
    std::map<ModelFamily, bool> resolves;
    for (const auto& e : snapshot.files) {
        const ModelFamily family = family_of(e.kind);
        if (checkpoint_kind(e.kind)) {
            auto known = resolves.find(family);
            if (known == resolves.end())
                known = resolves.emplace(family, resolve_bundle(snapshot, e, ask).missing.empty()).first;
            if (!known->second) continue;
            out.checkpoints.push_back(e);
            switch (e.kind) {
                case ModelKind::SDXLCheckpoint:
                case ModelKind::SD15Checkpoint:
                case ModelKind::MossDiT:
                    out.groups[ModelGroup::checkpoints_of(family)].insert(e.name);
                    break;
                // The video families' DiTs are in BOTH groups: the bot names one video model per job
                // by the first of a sorted set, and a set with the text encoder in it would hand it
                // that. The checkpoints group existing at all is what gives the bot a model to name.
                case ModelKind::LtxDiT:
                case ModelKind::H3DiT:
                    out.groups[ModelGroup::checkpoints_of(family)].insert(e.name);
                    out.groups[ModelGroup::components_of(family)].insert(e.name);
                    break;
                default:
                    out.groups[ModelGroup::components_of(family)].insert(e.name);
                    break;
            }
            // (a real file of the variant's name is listed as itself)
            if (e.kind == ModelKind::MossDiT && e.moss_steps == 0 && distill &&
                !std::any_of(snapshot.files.begin(), snapshot.files.end(), [&](const ModelEntry& f) {
                    // (names are matched as the registry matches them: in any case)
                    const auto variant = e.name + distill_suffix;
                    return checkpoint_kind(f.kind) && ascii_iequals(f.name, variant);
                })) {
                ModelEntry variant = e;
                variant.name += distill_suffix;
                variant.moss_steps = kMossDistillSteps;
                out.groups[ModelGroup::checkpoints_of(family)].insert(variant.name);
                out.checkpoints.push_back(std::move(variant));
            }
            continue;
        }
        switch (e.kind) {
            case ModelKind::Upscaler:       out.groups[kGroupUpscalers].insert(e.name); continue;
            case ModelKind::Tagger:         out.groups[kGroupTaggers].insert(e.name); continue;
            case ModelKind::BgRemover:      out.groups[kGroupBgRemovers].insert(e.name); continue;
            // ("embedders" means a vision tower, to the bot and to the embed capability's gating: an
            // image is never sent to a text model)
            case ModelKind::VisionEmbedder: out.groups[kGroupEmbedders].insert(e.name); continue;
            case ModelKind::TextEmbedder:   out.groups[kGroupTextEmbedders].insert(e.name); continue;
            // (the stems `?vae=<stem>` and the [vae] family defaults resolve in)
            case ModelKind::StandaloneVAE:  out.groups[kGroupStandaloneVaes].insert(e.name); continue;
            case ModelKind::LoRA:           continue;   // (a part named by its path: in no group)
            default: break;
        }
        // A family's other component files (its VAE, its text encoder). Not MOSS's, which has no
        // such group; and nothing under a MOSS root, whose files are MOSS's own parts whatever they
        // classify as (its FLUX.2 VAE is no FLUX.2 component).
        if (family == ModelFamily::Unknown || family == ModelFamily::Moss || !family_has_pipeline(family)) continue;
        if (under_root_prefixes(snapshot.moss_roots, e.path)) continue;
        out.groups[ModelGroup::components_of(family)].insert(e.name);
    }
    std::stable_sort(out.checkpoints.begin(), out.checkpoints.end(), [](const ModelEntry& a, const ModelEntry& b) {
        const int ra = checkpoint_rank(a.kind), rb = checkpoint_rank(b.kind);
        return ra != rb ? ra < rb : a.name < b.name;
    });

    auto& loras = out.groups[kGroupLoras];
    for (const auto& lora : snapshot.loras) loras.insert(loras.end(), lora.name);   // (sorted by name)
    loras.insert(snapshot.private_lora_names.begin(), snapshot.private_lora_names.end());
    out.loras = std::move(snapshot.loras);
    const auto spent = std::chrono::steady_clock::now() - began;
    spdlog::debug("[inventory] snapshot: {} files, {} LoRAs, {} unread walked in {} us", snapshot.files.size(),
                  out.loras.size(), snapshot.unready.size(),
                  std::chrono::duration_cast<std::chrono::microseconds>(spent).count());
    return out;
}

}  // namespace foxburrow
