#pragma once

// ModelType — the unit of CACHE POOL MEMBERSHIP.
//
// It is deliberately NOT ModelFamily. ModelFamily (model_family.hpp) names a
// coherent generation pipeline and has eight values, none of which can express
// an upscaler, a background remover, a VLM or a tagger — and none of which
// distinguishes a checkpoint from its LoRAs. A pool keyed on ModelFamily cannot
// describe `[cache-3] types = upscale, bgremove`, which is the whole point of
// the feature.
//
// The fix is NOT to grow ModelFamily. Every per-family gate in the tree
// (family_to_string, family_from_string, family_resident_estimate_bytes, the
// capability derivation, the scheduler's keep_family) branches on it, and a new
// member that misses one of those branches wedges jobs in `queued` silently.
// So ModelFamily is left alone and ModelType is (family, role), with the
// non-generation asset classes living in the ROLE:
//
//     ModelType{SDXL,    Checkpoint} -> "sdxl"
//     ModelType{SDXL,    Lora}       -> "sdxl-loras"
//     ModelType{SDXL,    Bake}       -> "sdxl-bakes"
//     ModelType{SDXL,    Vae}        -> "sdxl-vae"
//     ModelType{Unknown, Upscaler}   -> "upscale"
//     ModelType{Unknown, BgRemover}  -> "bgremove"
//
// WHY THE SUB-ROLES ARE SEPARATE TYPES rather than folded into the family:
//
//   * LoRAs age differently. A 200 MiB LoRA re-requested thousands of times a
//     week must not be evicted on the same curve as a 6.7 GiB checkpoint, and
//     the operator may want them beside their masters (locality) or in another
//     pool (isolation). That is a config choice, so it needs a config noun.
//
//   * Bakes have an UNBOUNDED keyspace. A baked LoRA is not a decoration, it is
//     a whole new ~5 GiB UNet variant under a new content key, and arbitrary
//     stacking means the set of possible bakes is unbounded. They can never
//     live in a `forever` pool, and they must be evictable ahead of clean
//     checkpoints (this is what Cache<T>::ephemeral encodes today).
//
//   * The standalone VAE override is a FLEET CONSTANT, not an SDXL asset. One
//     sdxl-vae-fp16-fix.safetensors serves every checkpoint on the box, so it
//     wants an eviction priority that keeps 161 MiB resident forever rather
//     than one that treats it as a component of whichever checkpoint happened
//     to ask for it.
//
// INI ERGONOMICS: naming a family alone in a pool's `types` claims its
// sub-roles too, so `types = sdxl` means sdxl + sdxl-loras + sdxl-bakes +
// sdxl-vae. Naming a sub-role explicitly in ANY pool removes it from that
// implicit claim, so moving LoRAs elsewhere is a one-line edit and needs no
// change to the family's own pool. Validation is still exact and fatal: after
// expansion, every ModelType the build knows about maps to exactly one pool.

#include "foxburrow/model_family.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace foxburrow {

// Opaque declarations. ModelType must be usable from model.hpp (which owns
// both of these), so it cannot include it — and ModelPool::get(key) has to
// resolve a pool BEFORE any model object exists, so of() cannot be a member of
// the model either. Defined in model_type.cpp, which sees both headers.
enum class ModelSubkind : std::uint8_t;
struct ModelRef;

enum class ModelRole : std::uint8_t {
    // Generation roles — qualify a ModelFamily.
    Checkpoint = 0,   // the family's own weights (all components)
    Lora       = 1,   // LoRA files for that family
    Bake       = 2,   // checkpoint+LoRA fusions; unbounded keyspace
    Vae        = 3,   // standalone VAE override, shared across checkpoints

    // Standalone roles — family is always ModelFamily::Unknown.
    Upscaler   = 10,
    BgRemover  = 11,
    // 12 was the VLM captioner, removed 2026-10-16.
    Tagger     = 13,
    Embedder   = 14,   // the LLM's vision tower (EMBED jobs, LLM_DESIGN §6.1)
    LlmKv      = 15,   // the LLM's KV pages kept in RAM (the CPU KV tier, LLM_DESIGN §5.4)
};

// True for roles that stand alone rather than qualifying a family.
constexpr bool role_is_standalone(ModelRole r) noexcept {
    return r == ModelRole::Upscaler || r == ModelRole::BgRemover ||
           r == ModelRole::Tagger || r == ModelRole::Embedder || r == ModelRole::LlmKv;
}

struct ModelType {
    ModelFamily family = ModelFamily::Unknown;
    ModelRole   role   = ModelRole::Checkpoint;

    friend bool operator==(const ModelType& a, const ModelType& b) { return a.family == b.family && a.role == b.role; }
    friend bool operator!=(const ModelType& a, const ModelType& b) { return !(a == b); }

    // Pool resolution from an identity alone. The subkind decides the role: a
    // model is a LoRA / VAE override / upscaler because of WHAT IT IS, never
    // because of which pipeline asked for it. That distinction is the whole
    // reason the standalone VAE is currently mis-pooled -- it is registered
    // under the requesting checkpoint's family and label, so one shared file
    // presents as a distinct per-checkpoint model.
    [[nodiscard]] static ModelType of(const ModelRef&) noexcept;
    [[nodiscard]] static ModelType of(ModelFamily, ModelSubkind) noexcept;

    // Canonical INI spelling. This is the ONLY place the wire names live.
    [[nodiscard]] std::string name() const {
        switch (role) {
            case ModelRole::Upscaler:  return "upscale";
            case ModelRole::BgRemover: return "bgremove";
            case ModelRole::Tagger:    return "tag";
            case ModelRole::Embedder:  return "embed";
            case ModelRole::LlmKv:     return "llm-kv";
            default: break;
        }
        std::string base(family_to_string(family));
        switch (role) {
            case ModelRole::Lora: return base + "-loras";
            case ModelRole::Bake: return base + "-bakes";
            case ModelRole::Vae:  return base + "-vae";
            default:              return base;
        }
    }

    // Inverse of name(). nullopt on an unknown spelling — callers MUST treat
    // that as fatal at config-parse time rather than defaulting, because a
    // typo'd type name that silently maps nowhere is how a model ends up in no
    // pool at all.
    [[nodiscard]] static std::optional<ModelType> parse(std::string_view s) {
        if (s == "upscale")  return ModelType{ModelFamily::Unknown, ModelRole::Upscaler};
        if (s == "bgremove") return ModelType{ModelFamily::Unknown, ModelRole::BgRemover};
        if (s == "tag")     return ModelType{ModelFamily::Unknown, ModelRole::Tagger};
        if (s == "embed")   return ModelType{ModelFamily::Unknown, ModelRole::Embedder};
        if (s == "llm-kv")  return ModelType{ModelFamily::Unknown, ModelRole::LlmKv};

        ModelRole role = ModelRole::Checkpoint;
        std::string_view base = s;
        if (s.size() > 6 && s.substr(s.size() - 6) == "-loras") {
            role = ModelRole::Lora;  base = s.substr(0, s.size() - 6);
        } else if (s.size() > 6 && s.substr(s.size() - 6) == "-bakes") {
            role = ModelRole::Bake;  base = s.substr(0, s.size() - 6);
        } else if (s.size() > 4 && s.substr(s.size() - 4) == "-vae") {
            role = ModelRole::Vae;   base = s.substr(0, s.size() - 4);
        }
        // (a family this daemon runs: a pool type of an architecture that is
        // only a LoRA's label, "wan-loras", names nothing and stays unknown)
        const ModelFamily f = family_from_string(base);
        if (!family_has_pipeline(f)) return std::nullopt;
        return ModelType{f, role};
    }

    // Every type the build can produce. Startup validation walks this and
    // requires each entry to map to exactly one pool, so a family added later
    // fails loudly at boot instead of quietly sharing someone else's budget.
    [[nodiscard]] static std::vector<ModelType> all() {
        // The families this daemon runs: kImageFamilies, then kVideoFamilies
        // (model_family.hpp; no list of them is written out here).
        std::vector<ModelFamily> kFamilies(kImageFamilies.begin(), kImageFamilies.end());
        kFamilies.insert(kFamilies.end(), kVideoFamilies.begin(), kVideoFamilies.end());
        static constexpr ModelRole kRoles[] = {
            ModelRole::Checkpoint, ModelRole::Lora, ModelRole::Bake, ModelRole::Vae,
        };
        std::vector<ModelType> out;
        out.reserve(std::size(kFamilies) * std::size(kRoles) + 5);
        for (ModelFamily f : kFamilies)
            for (ModelRole r : kRoles)
                out.push_back(ModelType{f, r});
        out.push_back({ModelFamily::Unknown, ModelRole::Upscaler});
        out.push_back({ModelFamily::Unknown, ModelRole::BgRemover});
        out.push_back({ModelFamily::Unknown, ModelRole::Tagger});
        out.push_back({ModelFamily::Unknown, ModelRole::Embedder});
        out.push_back({ModelFamily::Unknown, ModelRole::LlmKv});
        return out;
    }
};

struct ModelTypeHash {
    std::size_t operator()(const ModelType& t) const noexcept {
        return (static_cast<std::size_t>(t.family) << 8) ^
                static_cast<std::size_t>(t.role);
    }
};

// A label minted for a baked (LoRA-fused) derivative: SDXL's
// "<stem>#bake=<16 hex>" or the Anima/LTX DiT's "<stem>#lora:<name>@<scale>".
[[nodiscard]] bool is_bake_label(std::string_view label) noexcept;

}  // namespace foxburrow
