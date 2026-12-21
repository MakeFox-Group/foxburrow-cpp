#pragma once

// The burrow's vision encoders for EMBED jobs (LLM_DESIGN §6.1, §6A.1): the
// Gemma 4 vision tower, one master per weight file in its [cache-N] pool and a
// device copy per card, exactly as the background remover is kept.
//
// Discovered by directory layout:
//   <[dirs] embedders>/<name>/model.safetensors   (the tower's tensors, under
//                                                   their checkpoint names)
// tools/llm/extract_vision_tower.py writes that file from a Gemma 4 checkpoint.
// A directory there that holds any Qwen3 (text_embedder.hpp, is_qwen3_dir: a
// text embedder, the text-embedder kind's, or not) is never a tower.

#include "foxburrow/gemma4_vision.hpp"

#include <torch/torch.h>

#include <memory>
#include <string>
#include <vector>

namespace foxburrow {

class ModelBase;
class Gpu;
struct StageResourcePlan;

// `inputs`: the stage's prepared inputs (patches, positions, rope cos, rope sin), the trace's input layouts.
StageResourcePlan embedder_resource_plan(const std::shared_ptr<ModelBase>& prepared, const Gpu& card,
                                         std::int64_t patches_high, std::int64_t patches_wide,
                                         const std::vector<torch::Tensor>& inputs);
// The encoder identity the prepared tower's encodings carry.
const std::string& embedder_identity(const std::shared_ptr<ModelBase>& prepared);

// THE VISION-EMBEDDER KIND (plan 9.1; model_loader.hpp is the loader). An empty name is the kind's default.
// CPU preparation: the Ready unit's bf16 host master and identity, pooled by content.
std::shared_ptr<ModelBase> prepare_embedder(const std::string& name);
// Whether prepare_embedder(name) would read no disk.
bool embedder_is_warm(const std::string& name);
// This stage's prepared tower on `device` (loaded when absent). Inside a GPU stage whose preparation owned it.
gemma4::Gemma4VisionTower embedder_on(torch::Device device, const std::string& name);

}  // namespace foxburrow
