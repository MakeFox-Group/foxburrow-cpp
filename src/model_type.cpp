#include "foxburrow/model_type.hpp"

#include "foxburrow/model.hpp"

#include <algorithm>

namespace foxburrow {

ModelType ModelType::of(ModelFamily family, ModelSubkind subkind) noexcept {
    switch (subkind) {
        // ---- Standalone assets. These carry ModelFamily::Unknown in practice,
        // but the family is ignored either way: an upscaler is an upscaler
        // regardless of which pipeline's job pulled it in.
        case ModelSubkind::Upscaler:
            return {ModelFamily::Unknown, ModelRole::Upscaler};
        case ModelSubkind::Bgremover:
            return {ModelFamily::Unknown, ModelRole::BgRemover};
        case ModelSubkind::Tagger:
            return {ModelFamily::Unknown, ModelRole::Tagger};
        case ModelSubkind::Gemma4Vision:
        case ModelSubkind::Qwen3TextEmbedder:
            return {ModelFamily::Unknown, ModelRole::Embedder};
        case ModelSubkind::Gemma4KvPages:
            return {ModelFamily::Unknown, ModelRole::LlmKv};

        // ---- Family-qualified roles.
        case ModelSubkind::Lora:
            return {family, ModelRole::Lora};

        // Baked variant: the family's base weights with a stack merged in. Its
        // own role so it carries its own eviction priority (evict before the
        // clean base) -- what Cache<T>'s `ephemeral` flag used to express.
        case ModelSubkind::Bake:
            return {family, ModelRole::Bake};

        // The standalone VAE override is shared across every checkpoint of its
        // family -- one file, many requesters. It gets its own type so it can
        // be given an eviction priority that reflects that, instead of being
        // treated as a component of whichever checkpoint asked first.
        case ModelSubkind::VaeOverride:
            return {family, ModelRole::Vae};

        default:
            // Every remaining subkind is a component of the family's own
            // weights (SdxlUnet, SdxlClipL/G, LtxGemma, AnimaDit, WanVae, ...).
            // They share one pool with their checkpoint because they are loaded
            // and evicted as a set.
            //
            // NOTE: ModelRole::Bake is NOT reachable from here. A baked variant
            // has no subkind of its own -- today it is a checkpoint carrying a
            // synthetic "<stem>#bake=<hex>" label, so it is indistinguishable
            // from a clean one at this level. The bake path sets the role
            // explicitly when it mints the key; that stays true until bakes get
            // a real content identity.
            return {family, ModelRole::Checkpoint};
    }
}

ModelType ModelType::of(const ModelRef& ref) noexcept {
    const auto type = of(ref.family, ref.subkind);
    // A BAKE'S COMPONENTS ARE BAKE STORAGE. The component masters and derived
    // representations of a baked checkpoint (its UNet/CLIP slices, prepared
    // UNet forms) carry the synthetic "<stem>#bake=<hex>" label with a
    // component subkind, which the switch above maps to Checkpoint. They were
    // entries of the CHECKPOINT pool while their bytes were funded by the bake
    // preparation: maltose 2026-09-25 charged ~300 GiB to [cache-3] (target
    // 30 GiB, 12 entries of its own) while [cache-1] saw its share as 230 GiB
    // of 506. Bake-derived entries were ranked as under-target checkpoint
    // entries, clean checkpoints were evicted in their place, and every map
    // warm re-read one (2,899 reads in a day). Same bake label, same role.
    //
    // Two minted spellings, both matched only in the exact shape their
    // builders produce, at the END of the label, so a file stem that merely
    // contains the text is not reclassified:
    //   SDXL        "<stem>#bake=<16 hex>"             (baked_label)
    //   Anima, LTX  "<stem>#lora:<name>@<scale>..."    (the LoRA-fused DiT)
    if (type.role == ModelRole::Checkpoint && is_bake_label(ref.label))
        return {ref.family, ModelRole::Bake};
    return type;
}

bool is_bake_label(std::string_view label) noexcept {
    constexpr std::string_view bake = "#bake=";
    if (label.size() > bake.size() + 16 &&
        label.substr(label.size() - 16 - bake.size(), bake.size()) == bake &&
        std::all_of(label.end() - 16, label.end(), [](char c) {
            return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        }))
        return true;
    // "#lora:<name>@<scale>": the last segment ends in "@" + std::to_string(float).
    const auto lora = label.rfind("#lora:");
    if (lora == std::string_view::npos || lora == 0) return false;
    const auto at = label.rfind('@');
    if (at == std::string_view::npos || at < lora + 6) return false;
    const auto scale = label.substr(at + 1);
    return !scale.empty() && std::all_of(scale.begin(), scale.end(), [](char c) {
        return (c >= '0' && c <= '9') || c == '.' || c == '-';
    });
}

}  // namespace foxburrow
