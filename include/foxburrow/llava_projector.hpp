#pragma once

// LLaVA multimodal projector — maps SigLIP2 vision features into Llama's
// embedding space.
//
// Architecture (matches HuggingFace LlavaMultiModalProjector):
//   x → linear_1 (vision_hidden → text_hidden) → GELU → linear_2 (text_hidden → text_hidden)
//
// JoyCaption specifics:
//   - vision_hidden = 1152 (SigLIP2 so400m)
//   - text_hidden   = 4096 (Llama 3.1 8B)
//   - both linears are NF4-quantized (bitsandbytes) with BF16 bias
//   - hidden_act = "gelu" (regular GELU, NOT gelu_pytorch_tanh)

#include "foxburrow/nf4.hpp"
#include "foxburrow/safetensors.hpp"

#include <memory>
#include <vector>

#include <torch/torch.h>

namespace foxburrow {

class LlavaProjectorImpl : public torch::nn::Module {
public:
    // vision_hidden = SigLIP hidden (1152); text_hidden = Llama hidden (4096).
    LlavaProjectorImpl(int vision_hidden, int text_hidden);

    // Load both NF4 linears from a sequence of safetensors shards.
    // Looks up keys under "multi_modal_projector." prefix.
    void load_from(
        const std::vector<std::shared_ptr<SafetensorsFile>>& shards,
        torch::Device device);

    // x: [B, T, vision_hidden] → [B, T, text_hidden]
    torch::Tensor forward(const torch::Tensor& x);

    LinearNF4 linear_1{nullptr};
    LinearNF4 linear_2{nullptr};
};
TORCH_MODULE(LlavaProjector);

}  // namespace foxburrow
