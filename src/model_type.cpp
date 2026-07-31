#include "foxburrow/model_type.hpp"

#include "foxburrow/model.hpp"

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
        case ModelSubkind::Vlm:
        case ModelSubkind::JoyCapLlama3:
        case ModelSubkind::JoyCapProjector:
        case ModelSubkind::JoyCapSiglip:
            return {ModelFamily::Unknown, ModelRole::Vlm};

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
    return of(ref.family, ref.subkind);
}

}  // namespace foxburrow
