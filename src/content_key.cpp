#include "foxburrow/content_key.hpp"

#include "foxburrow/pipeline.hpp"   // LoraRequest + canonical_stack_sig

namespace foxburrow {

ContentKey ContentKey::of_file(const ModelRef& ref,
                               const std::filesystem::path& path) {
    // Size+mtime, qualified by subkind. This is the SAME fingerprint the
    // dispatcher already persists in .fpcache and the Z-Image / Flux2 VAE
    // caches already use -- deliberately, so a key minted here matches one
    // minted there and the migration does not silently split a cache in two.
    //
    // The subkind qualifier matters: an SDXL checkpoint is one file containing
    // a UNet, two text encoders and a VAE. Without it all four components of a
    // checkpoint would share one key and collapse into a single master.
    //
    // KNOWN LIMIT, deliberate: this fingerprints the FILE, not its bytes. Two
    // byte-identical files at different paths are different keys, and a
    // re-copied file gets a new mtime and therefore a new key. That is the
    // correct trade for now -- hashing 6.9 GB of weights on every resolve to
    // catch a case that does not occur on this fleet would cost far more than
    // it saves. What it DOES fix is the case that occurs constantly: one file
    // requested under many labels is one key, because nothing about the
    // requester enters the digest.
    ContentKey k;
    k.ref  = ref;
    k.hash = payload_hash_of(content_tag(path) + ":" +
                             std::string(to_string(ref.subkind)));
    return k;
}

ContentKey ContentKey::of_bake(const ContentKey& base,
                               const std::vector<LoraRequest>& loras) {
    // A bake produces DIFFERENT WEIGHTS, so it is a different model: its own
    // residency, its own eviction priority, its own host-pool entry.
    //
    // The stack half of the digest is canonical_stack_sig(), REUSED rather than
    // re-derived. It is already the signature that keys baked checkpoint
    // variants and their residency labels today, so a key minted here and the
    // existing "<stem>#bake=<hex>" label agree by construction during the
    // migration. Re-deriving it here would be a second convention that drifts.
    // (It is sorted and therefore order-independent, which is correct: an
    // additive LoRA merge commutes.)
    const std::string sig = canonical_stack_sig(loras);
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
