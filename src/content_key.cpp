#include "foxburrow/content_key.hpp"

#include "foxburrow/pipeline.hpp"   // resolved_stack_sig

namespace foxburrow {

ContentKey ContentKey::of_file(const ModelRef& ref,
                               const std::filesystem::path& path) {
    // Full verified bytes, qualified by component. The shared digest cache
    // checks versions on warm queries without re-reading model data.
    ContentKey k;
    k.ref  = ref;
    k.hash = payload_hash_of(content_tag(path) + ":" +
                             std::string(to_string(ref.subkind)));
    return k;
}

ContentKey ContentKey::of_bake(const ContentKey& base,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& loras) {
    // A bake produces DIFFERENT WEIGHTS, so it is a different model: its own
    // residency, its own eviction priority, its own host-pool entry.
    //
    // W-dependent merges and floating-point accumulation preserve input
    // order; names and rounded display scales cannot establish identity.
    const std::string sig = resolved_stack_sig(loras);
    ContentKey k;
    k.ref = base.ref;
    // An empty stack is not a bake -- it is the clean checkpoint. Returning the
    // base key unchanged keeps "bake with no LoRAs" from minting a second
    // master for byte-identical weights.
    k.hash = sig.empty() ? base.hash
                         : payload_hash_of(base.hash.digest.hex() + "#bake=" + sig);
    return k;
}

}  // namespace foxburrow
