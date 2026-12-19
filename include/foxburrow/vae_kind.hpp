#pragma once

// THE SDXL VAE KIND (plan 9.1; model_loader.hpp is the loader): the standalone VAE file one master shared by
// every checkpoint that names it, an embedded VAE its checkpoint's component; each card's copy made by the one
// loader, registered with residency and evicted by it.

#include "foxburrow/residency.hpp"
#include "foxburrow/content_key.hpp"
#include "foxburrow/vae.hpp"

#include <torch/torch.h>

#include <memory>
#include <string>

namespace foxburrow {

class Weights;
ContentKey sdxl_vae_streamed_key(ContentKey key);

ComponentPayloadHash vae_residency_payload(const ComponentPayloadHash& weights,
    const std::string& qualifier, c10::ScalarType dtype);

// A handle to a loaded VAE: the module (reference-counted, cheap to pass), its row token, its device and the
// master's label.
struct LoadedVAE {
    AutoencoderKL          model{nullptr};
    TenantId    token = kNoTenant;
    torch::Device          device{torch::kCPU};
    std::string            label;   // operator-friendly id (file stem)
};

// The VAE's copy on `device` for this lane (loaded when absent), touched as used. `weights`: the VAE weights'
// payload (a standalone file's registered content, or the checkpoint's VAE payload); `standalone`: the file
// form; `dtype` and `prepared`: CPU preparation's funded inference-dtype bag; `streamed`: the plan's form.
LoadedVAE vae_on(const ComponentPayloadHash& weights, bool standalone, torch::Device device, std::string label,
                 c10::ScalarType dtype, std::shared_ptr<const Weights> prepared, bool streamed, int lane_slot);

}  // namespace foxburrow
