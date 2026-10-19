#pragma once

// The burrow's vision encoders for EMBED jobs (LLM_DESIGN §6.1, §6A.1): the
// Gemma 4 vision tower, one master per weight file in its [cache-N] pool and a
// device copy per card, exactly as the background remover is kept.
//
// Discovered by directory layout:
//   <[dirs] embedders>/<name>/model.safetensors   (the tower's tensors, under
//                                                   their checkpoint names)
// tools/llm/extract_vision_tower.py writes that file from a Gemma 4 checkpoint.
// A directory there that holds a text embedder (text_embedder.hpp: its
// config.json of model_type "qwen3") is TextEmbedderCache's, not a tower.

#include "foxburrow/content_key.hpp"
#include "foxburrow/gemma4_vision.hpp"
#include "foxburrow/residency.hpp"

#include <torch/torch.h>

#include <filesystem>
#include <memory>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace foxburrow {

class ModelBase;
class Gpu;
struct StageResourcePlan;

// One card's copy of a tower.
struct LoadedEmbedder {
    gemma4::Gemma4VisionTower tower{nullptr};
    gemma4::VisionWeights weights;
    std::size_t bytes = 0;
};

// The encode stage's exact plan for an image of this patch grid on `card`.
StageResourcePlan embedder_resource_plan(const std::shared_ptr<ModelBase>& prepared, const Gpu& card,
                                         std::int64_t patches_high, std::int64_t patches_wide);
// The encoder identity (§6.2) of a prepared tower: computed once from its
// host master, the same digest the LLM card computes from its checkpoint.
const std::string& embedder_identity(const std::shared_ptr<ModelBase>& prepared);

class EmbedderCache {
public:
    void set_dirs(std::vector<std::filesystem::path> dirs);
    std::vector<std::filesystem::path> dirs() const;

    // Names of all discoverable towers.
    std::vector<std::string> available_names() const;

    // CPU preparation: resolves the file and produces the host master.
    // An empty name takes the first tower found.
    std::shared_ptr<ModelBase> prepare(const std::string& name);
    // True when prepare(name) will not read the disk.
    bool is_warm(const std::string& name) const;

    // The card's copy, from this stage's admitted plan.
    std::shared_ptr<LoadedEmbedder> get(const std::string& name, torch::Device device);

    void pin_model(const std::string& name, torch::Device device);
    bool is_pinned(const std::string& name, torch::Device device) const;

private:
    mutable std::shared_mutex meta_mu_;
    std::vector<std::filesystem::path> dirs_;
    std::unordered_set<std::string> pinned_;
    std::unordered_map<std::string, ContentKey> prepared_keys_;   // name -> last pooled key
};

EmbedderCache& global_embedder_cache();

}  // namespace foxburrow
