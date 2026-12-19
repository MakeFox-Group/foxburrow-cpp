// THE LOADER's non-template half (plan 9.1): a kind's row strings and family, and the door's lookups.

#include "foxburrow/failure.hpp"
#include "foxburrow/model_loader.hpp"

#include "foxburrow/stage_resource_plan.hpp"   // StageResourcePlanScope: the plan's prepared masters

#include <stdexcept>

namespace foxburrow {

namespace {

struct KindRow {
    ModelFamily      family;         // the family a component's master is pooled under (its type)
    std::string_view family_name;    // ComponentTenancy::family as the status frames spell it
    std::string_view subkind_name;   // ComponentTenancy::subkind, and the component's representation tag
};

// ONE table. The strings are what each loader wrote before the loaders were one (so /vram, /taggers and the
// status frames read the same rows, and a component's representation hash, which folds its subkind string,
// names the same content as before).
KindRow kind_row(ModelSubkind kind) noexcept {
    using F = ModelFamily;
    switch (kind) {
        case ModelSubkind::SdxlUnet:          return {F::SDXL, "sdxl", "unet"};
        case ModelSubkind::SdxlClipL:         return {F::SDXL, "sdxl", "clip_l"};
        case ModelSubkind::SdxlClipG:         return {F::SDXL, "sdxl", "clip_g"};
        case ModelSubkind::SdxlVae:           return {F::SDXL, "vae", "embedded"};
        case ModelSubkind::VaeOverride:       return {F::SDXL, "vae", "standalone"};
        case ModelSubkind::ZImageQwen3:       return {F::ZImage, "zimage", "qwen3"};
        case ModelSubkind::ZImageS3Dit:       return {F::ZImage, "zimage", "s3_dit"};
        case ModelSubkind::ZImageVae:         return {F::ZImage, "zimage", "vae"};
        case ModelSubkind::Flux2Qwen3:        return {F::Flux2, "flux2", "qwen3"};
        case ModelSubkind::Flux2Dit:          return {F::Flux2, "flux2", "flux2_dit"};
        case ModelSubkind::Flux2Vae:          return {F::Flux2, "flux2", "vae"};
        case ModelSubkind::AnimaQwen3:        return {F::Anima, "anima", "qwen3"};
        case ModelSubkind::AnimaDit:          return {F::Anima, "anima", "anima_dit"};
        case ModelSubkind::AnimaVae:          return {F::Anima, "anima", "anima_vae"};
        case ModelSubkind::LtxGemma:          return {F::LTX, "ltx", "ltx_gemma"};
        case ModelSubkind::LtxConnector:      return {F::LTX, "ltx", "ltx_connector"};
        case ModelSubkind::LtxAudioConnector: return {F::LTX, "ltx", "ltx_audio_connector"};
        case ModelSubkind::LtxGraph:          return {F::LTX, "ltx", "cuda_graph"};
        case ModelSubkind::LtxDit:            return {F::LTX, "ltx", "ltx_dit"};
        case ModelSubkind::LtxTae:            return {F::LTX, "ltx", "ltx_tae"};
        case ModelSubkind::H3Text:            return {F::MinimaxH3, "h3", "h3_text"};
        case ModelSubkind::H3Dit:             return {F::MinimaxH3, "h3", "h3_dit"};
        case ModelSubkind::H3VideoVae:        return {F::MinimaxH3, "h3", "h3_video_vae"};
        case ModelSubkind::H3AudioVae:        return {F::MinimaxH3, "h3", "h3_audio_vae"};
        case ModelSubkind::MossText:          return {F::Moss, "moss", "moss_text"};
        case ModelSubkind::MossDit:           return {F::Moss, "moss", "moss_dit"};
        case ModelSubkind::MossVae:           return {F::Moss, "moss", "moss_vae"};
        case ModelSubkind::Upscaler:          return {F::Unknown, "upscaler", "rrdbnet"};
        case ModelSubkind::Bgremover:         return {F::Unknown, "bgremover", "birefnet"};
        case ModelSubkind::Tagger:            return {F::Unknown, "tagger", "tagger"};
        case ModelSubkind::Gemma4Vision:      return {F::Unknown, "embedder", "gemma4_vision"};
        case ModelSubkind::Qwen3TextEmbedder: return {F::Unknown, "embedder", "qwen3_text_embedder"};
        default:                              return {F::Unknown, "", to_string(kind)};
    }
}

}  // namespace

ResidencyStrings residency_strings(ModelSubkind kind) noexcept {
    const auto row = kind_row(kind);
    return {row.family_name, row.subkind_name};
}

ModelFamily kind_family(ModelSubkind kind) noexcept { return kind_row(kind).family; }

ContentKey component_key(const ComponentPayloadHash& payload, c10::ScalarType dtype, ModelSubkind kind,
                         const std::string& label) {
    // (the payload is built from the source's registered hash: no file is hashed for a key)
    if (!payload.valid()) throw std::invalid_argument("component loading requires verified content identity");
    const auto row = kind_row(kind);
    if (row.family == ModelFamily::Unknown)
        throw std::logic_error("component_key: " + std::string(to_string(kind)) + " is no family's component");
    ContentKey key;
    // The ref carries the family and the kind: the family is what ModelType::of reads to pick the pool (so
    // `types = ltx` claims these masters), the kind what the weight and the row are decided by.
    key.ref = ModelRef{row.family, kind, label};
    key.hash = component_representation_hash(payload, dtype, std::string(row.subkind_name));
    return key;
}

namespace {
// A master by content alone (ContentKey equality is the hash's: a hash-only probe finds it under any ref).
std::shared_ptr<ModelBase> component_master(const ComponentPayloadHash& payload, c10::ScalarType dtype,
                                            ModelSubkind kind) {
    if (!payload.valid()) return nullptr;
    ContentKey probe;
    probe.hash = component_representation_hash(payload, dtype, std::string(kind_row(kind).subkind_name));
    return ModelCache::system().find(probe);
}
}  // namespace

DeviceCopy resident_component(const ComponentPayloadHash& payload, torch::Device device, c10::ScalarType dtype,
                              ModelSubkind kind, int lane_slot) {
    const auto master = component_master(payload, dtype, kind);
    if (!master) return {};
    return master->try_copy_on(Gpus::instance().card(device.index()), lane_slot);
}

void drop_component(const ComponentPayloadHash& payload, torch::Device device, c10::ScalarType dtype,
                    ModelSubkind kind) {
    // Through the row's hook, so the holder recheck runs under residency's lock: a copy another pipeline still
    // holds stays and the drop is declined.
    const auto master = component_master(payload, dtype, kind);
    if (!master) return;
    Gpu& card = Gpus::instance().card(device.index());
    if (const auto token = master->device_token_on(card)) card.unload_model(token);
}

void require_preparation_thread(std::string_view what) {
    if (fb::ExecutionScope::current())
        throw std::logic_error(std::string(what) + " preparation cannot run inside a GPU execution");
}

std::optional<ModelEntry> ready_unit_or_default(ModelKind kind, const std::string& name) {
    const std::string chosen = name.empty() ? default_unit_name(kind) : name;
    if (chosen.empty()) return std::nullopt;
    return ready_unit(kind, chosen);
}

ModelEntry ready_unit_named(ModelKind kind, const std::string& name, std::string_view what) {
    auto unit = ready_unit_or_default(kind, name);
    if (!unit)
        throw JobFailure(ErrorReason::ModelUnknown, name.empty() ? "no " + std::string(what) + " is installed"
                                              : std::string(what) + " not found: '" + name + "'");
    return std::move(*unit);
}

ContentKey unit_key(const ModelEntry& unit, ModelSubkind kind, c10::ScalarType dtype, std::string_view tag,
                    std::string_view extra) {
    if (unit.sha256.empty()) throw std::logic_error("unit_key: '" + unit.name + "' has no registered content");
    ContentKey key;
    key.ref = ModelRef{ModelFamily::Unknown, kind, unit.name};
    const std::string payload = extra.empty() ? unit.sha256 : unit.sha256 + ":" + std::string(extra);
    key.hash = component_representation_hash(payload_hash_of(payload), dtype,
                                             tag.empty() ? std::string(kind_row(kind).subkind_name) : std::string(tag));
    return key;
}

bool prepared_is_warm(const ContentKey& key) {
    auto& pool = ModelCache::system().pool_for(key.type());
    return static_cast<bool>(pool.get(key)) || pool.producing(key);
}

std::shared_ptr<ModelBase> prepared_from_plan(ModelSubkind kind, std::string_view label) {
    const auto plan = StageResourcePlanScope::current();
    if (!plan)
        throw std::logic_error(std::string(to_string(kind)) + " GPU execution has no admitted resource plan");
    for (const auto& candidate : plan->prepared_models)
        if (candidate && candidate->key().ref.subkind == kind && (label.empty() || candidate->key().ref.label == label))
            return candidate;
    throw std::logic_error(std::string(to_string(kind)) + " GPU execution has no prepared master" +
                           (label.empty() ? std::string{} : " '" + std::string(label) + "'"));
}

}  // namespace foxburrow
