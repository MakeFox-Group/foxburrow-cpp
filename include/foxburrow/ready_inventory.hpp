#pragma once

// WHAT A BURROW HAS READY, decided once and read by everything that says so: the cards' model gates,
// the ops advertisement (models_available and the model half of every job kind), the inventory a
// session is sent, and the REST lists. One pass over the registry (ReadySnapshot), then one rule:
//
//   a family's checkpoint is listed only when the family's fixed parts resolve, by the same resolver
//   the job uses (resolve_bundle). A DiT whose text encoder is not ready is listed nowhere, so no list
//   can offer what intake would refuse.
//
// What is listed HERE is what the burrow has; which lane may run it is the cards' (the advertisement
// applies the per-card gates and the capability rule to these lists).

#include "foxburrow/model_registry.hpp"
#include "foxburrow/wire_words.hpp"

#include <set>
#include <string>
#include <vector>

namespace foxburrow {

struct ReadyInventory {
    // Every listed checkpoint, family by family and by name within one; a plain MOSS DiT's run-time
    // distilled variant beside it when the distillation's files are ready (moss_steps on both).
    std::vector<ModelEntry> checkpoints;
    std::vector<ModelIdentity> loras;                 // the catalogue's, by name
    std::vector<std::string> private_lora_hashes;
    ModelRegistry::EmbeddingSet embeddings;
    // The groups a card's allow_models / deny_models name and the advertisement lists: checkpoints
    // and component files by family, the side units by kind, `loras` (the catalogue's names and the
    // private ones': a card's gate covers both).
    ModelGroups groups;
    // The families a file still to be hashed or read again may be of: one read again is of the family
    // it was; one not yet read under a family's directory is of none yet (reading_unclassified: it
    // may be of any). What such a family does not list may only be not read yet.
    std::set<ModelFamily> reading_families;
    bool reading_unclassified = false;
    bool reading(ModelFamily family) const { return reading_unclassified || reading_families.count(family) > 0; }

    bool lists(ModelFamily family) const;
    std::vector<ModelEntry> checkpoints_of(ModelKind kind) const;
};

ReadyInventory ready_inventory(const ModelRegistry& registry);

}  // namespace foxburrow
