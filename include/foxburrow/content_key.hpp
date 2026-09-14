#pragma once

// ContentKey — WHAT a model is, as opposed to who asked for it.
//
// Residency and host caching are keyed on a path or a label today, and that is
// the root of two live defects:
//
//   * The standalone VAE override is ONE file serving every checkpoint on the
//     box, but VAECache keys on the source pointer and registers it under the
//     REQUESTING CHECKPOINT'S label. So a 161 MiB module presents as a distinct
//     model per checkpoint -- measured at 1384 loads / 218 GiB in 110 minutes
//     on a nine-card burrow, for a file that never changes. The eviction
//     planner sees a same-model component of one checkpoint and drops it as
//     collateral on every pipeline shed.
//
//   * Baked LoRA variants are addressed by a synthetic "<stem>#bake=<hex>"
//     PATH, which exists only because the cache key is a path. All three
//     synthetic-path conventions are now RETIRED: sdxl_baked_key_path and
//     vlm_key are deleted, and the bake stem survives only as a human-readable
//     registry label. Identity is a value, not a filename.
//
// THE CONTRACT:
//
//   Representation changes the residency key. Different scalar types, packed
//   layouts, component slots, and baked stacks must not receive false sharing
//   credit. Compatible representations may still share their underlying host
//   source allocations; storage ownership accounts for that sharing directly.
//
//   A BAKE DOES change the key. Fusing LoRAs into a UNet produces different
//   weights, so it is a different model with its own residency, its own
//   eviction priority, and its own host-pool entry.
//
// `hash` is the residency identity: two entries sharing it are ONE set of bytes
// on the card. Evicting all but the last holder frees nothing, which is why the
// eviction planner must group by digest() rather than summing declared bytes.

#include "foxburrow/component_id.hpp"
#include "foxburrow/model.hpp"
#include "foxburrow/model_type.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace foxburrow {

class Weights;

struct ContentKey {
    // DESCRIPTIVE, not identifying. `label` is whatever the requester called
    // this thing -- for a shared asset that is the requesting checkpoint's
    // name, which is precisely why it must not participate in equality.
    ModelRef             ref;
    // IDENTIFYING. digest(base weights + lora stack + arch).
    ComponentPayloadHash hash;

    // EQUALITY IS THE PAYLOAD, NOT THE LABEL. This is the entire fix for the
    // shared-VAE churn: one sdxl-vae-fp16-fix.safetensors requested under 40+
    // checkpoint labels is ONE key, one master, one residency entry. Comparing
    // `ref` as well would keep them distinct and change nothing.
    //
    // An INVALID (zero) hash identifies nothing, so those fall back to the
    // descriptive ref -- otherwise every unhashed model would collide into one.
    friend bool operator==(const ContentKey& a, const ContentKey& b) noexcept {
        if (a.hash.valid() != b.hash.valid()) return false;
        if (!a.hash.valid()) return a.ref == b.ref;
        return a.hash == b.hash;
    }

    [[nodiscard]] bool valid() const noexcept { return hash.valid(); }

    // Pool membership follows from the identity alone, so a pool can be
    // resolved before any model object exists.
    [[nodiscard]] ModelType type() const noexcept { return ModelType::of(ref); }

    // Grouping key for the eviction planner and the residency map. Folds the
    // payload digest ONLY -- two entries with different labels but the same
    // payload (the shared VAE; a CLIP-L common to two merges) must land in the
    // same group, or the planner will believe it can free bytes twice.
    [[nodiscard]] std::uint64_t digest() const noexcept {
        return hash.digest.hi ^ (hash.digest.lo * 0x9e3779b97f4a7c15ull);
    }

    // 12 hex chars, matching the existing payload format in the logs and on
    // /vram, so a digest can be grepped across both.
    [[nodiscard]] std::string short_hex() const {
        const std::string h = hash.digest.hex();
        return h.size() > 12 ? h.substr(0, 12) : h;
    }

    [[nodiscard]] std::string describe() const {
        return std::string(family_to_string(ref.family)) + ":" +
               std::string(to_string(ref.subkind)) + " '" + ref.label + "' @" +
               short_hex();
    }

    // Identity of a model that IS a file. The digest covers the file's bytes,
    // so the same file reached by two paths -- or requested under two
    // checkpoint labels -- is one master with one residency entry.
    [[nodiscard]] static ContentKey of_file(const ModelRef&,
                                            const std::filesystem::path&);

    // Identity of a bake. Distinct from the base by construction: different
    // weights, different key, own pool entry and own eviction priority.
    // Replaces the "<stem>#bake=<hex>" path convention.
    [[nodiscard]] static ContentKey of_bake(const ContentKey& base,
        const std::vector<std::pair<std::shared_ptr<const Weights>, float>>&);
};

struct ContentKeyHash {
    std::size_t operator()(const ContentKey& k) const noexcept {
        // Must agree with operator==: unhashed keys compare by ref, so they
        // must hash by ref too. Folding them all to 0 would be legal but would
        // pile every unhashed model into one bucket.
        if (!k.hash.valid()) return ModelRefHash{}(k.ref);
        return static_cast<std::size_t>(k.digest());
    }
};

}  // namespace foxburrow
