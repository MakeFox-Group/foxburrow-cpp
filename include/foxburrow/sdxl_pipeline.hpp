#pragma once

#include "foxburrow/component_manager.hpp"
#include "foxburrow/pipeline.hpp"
#include "foxburrow/tokenization.hpp"

#include <torch/torch.h>

#include <functional>
#include <optional>
#include <string>

namespace foxburrow {

// Callback the pipeline uses to find an aux GPU where a given model is
// pinned/warm — typically supplied by the Dispatcher so the SDXL hires-fix
// path can hand ESRGAN off to a card that's not busy with UNet.
// Returns std::nullopt when no aux is available; pipeline then runs locally.
using AuxDeviceFinder =
    std::function<std::optional<torch::Device>(const std::string& model_name)>;

// Callback the pipeline uses BEFORE VAE decode to decide whether to run
// locally or hand the latent off to a sibling card. The finder considers:
//   - whether a sibling already has the requested VAE file resident
//     (saves the 320 MiB VAE reload over PCIe — biggest single win)
//   - whether local has the room without evicting (cheapest of all)
//   - free VRAM on other siblings (fallback)
// `vae_file` + `vae_prefix` identify the desired VAE in the global cache.
// Returns std::nullopt for "stay local"; otherwise the target device.
using VAEAuxFinder = std::function<std::optional<torch::Device>(
    std::size_t predicted_bytes,
    const SafetensorsFile* vae_file,
    const std::string& vae_prefix)>;

// Callback the hires-fix path uses BEFORE running ESRGAN. Same unified
// placement contract as the VAE finder: prefer cards where the upscaler
// is already resident, then cards with enough free VRAM, then cards that
// can make room via minimum eviction. Returns std::nullopt to stay on
// the current device (no handoff).
using UpscalerAuxFinder = std::function<std::optional<torch::Device>(
    const std::string& model_name,
    std::size_t predicted_bytes)>;

// SDXL family pipeline. Owns its ComponentManager (CLIP-L, CLIP-G, UNet, VAE).
// Bundles for SDXL are just `{ primary: <checkpoint> }`.
class SDXLPipeline : public Pipeline {
public:
    SDXLPipeline(torch::Device device, c10::ScalarType inference_dtype,
                 const ClipBPE& bpe, VRAMRegistry* registry);

    ModelFamily family() const override { return ModelFamily::SDXL; }
    void set_bundle(Bundle bundle) override;
    void invalidate_loaded() override { mgr_.invalidate_loaded(); }
    GeneratedImage generate(const GenerateRequest& req) override;

    bool can_batch(const GenerateRequest& a, const GenerateRequest& b) const override;
    std::vector<GeneratedImage>
    generate_batch(const std::vector<GenerateRequest>& reqs) override;

    // Direct accessor for the ComponentManager (used by dispatcher status).
    ComponentManager& manager() { return mgr_; }

    // Optional: set a callback the hires-fix path can use to discover an
    // aux device for ESRGAN. Defaults to no-aux (local run).
    void set_aux_finder(AuxDeviceFinder f) { aux_finder_ = std::move(f); }
    const AuxDeviceFinder& aux_finder() const { return aux_finder_; }

    // Optional: set a callback for cross-GPU VAE handoff. When the local
    // card lacks headroom, the pipeline transfers the latent to the
    // returned device and decodes there via the global VAECache.
    void set_vae_aux_finder(VAEAuxFinder f) { vae_aux_finder_ = std::move(f); }
    const VAEAuxFinder& vae_aux_finder() const { return vae_aux_finder_; }

    // Optional: smart upscaler placement finder for the hires-fix path —
    // supersedes the legacy aux_finder_ (which was pinned-only). Uses the
    // unified placement algorithm to consider cache residency, free VRAM,
    // and minimum-eviction cost together.
    void set_upscaler_aux_finder(UpscalerAuxFinder f) { upscaler_aux_finder_ = std::move(f); }
    const UpscalerAuxFinder& upscaler_aux_finder() const { return upscaler_aux_finder_; }

private:
    ComponentManager mgr_;
    const ClipBPE& bpe_;
    AuxDeviceFinder    aux_finder_;
    VAEAuxFinder       vae_aux_finder_;
    UpscalerAuxFinder  upscaler_aux_finder_;
};

}  // namespace foxburrow
