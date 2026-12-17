#pragma once

// foxburrow::Flux2Pipeline — production wrapper around the standalone
// test_flux2 logic. Mirrors ZImagePipeline's shape (multi-file Bundle,
// per-component lazy load + GpuLedger residency, ensure_vram_for_stage)
// so the stage scheduler can drive it through the same DAG patterns SDXL
// and Z-Image use.

#include "foxburrow/residency.hpp"
#include "foxburrow/pipeline.hpp"

#include <torch/torch.h>

#include <filesystem>
#include <memory>
#include <set>

namespace foxburrow {

// Forward declarations.
struct Qwen3Tokenizer;

// The text stage's prompt length (the tokenizer pads to it) and the Qwen3 layers it concatenates (HF
// hidden_states[9], [18], [27]): the stage and its plan's trace read these.
inline constexpr int kFlux2TextTokens = 512;
inline const std::vector<int> kFlux2TextLayers{8, 17, 26};
class  Qwen3ModelImpl;     struct Qwen3Model;
class  Flux2DiTImpl;       struct Flux2DiT;
class  Flux2VAEImpl;       struct Flux2VAE;

// Flux2 family pipeline. Owns its SdxlComponentOwner (Qwen3-8B encoder,
// Klein-9B DiT, Flux2 VAE) and a Qwen3 tokenizer reference.
//
// Bundle layout (same shape as Z-Image; just different files):
//   primary      → DiT safetensors           (flux-2-klein-9b-kv.safetensors)
//   vae          → BFL AE safetensors        (flux2-vae.safetensors)
//   text_encoder → Qwen3-8B safetensors      (qwen_3_8b_fp8mixed.safetensors)
class Flux2Pipeline : public Pipeline {
public:
    Flux2Pipeline(torch::Device device,
                  c10::ScalarType inference_dtype,
                  const Qwen3Tokenizer& tokenizer);
    ~Flux2Pipeline() override;

    // Keep the Impl's copy of the lane in sync. The component loads live on the
    // Impl, not on the Pipeline, so without this the slot would stay 0 and every
    // lane would share one streamed module again -- the exact corruption this
    // change removes. Overriding rather than duplicating the field keeps one
    // source of truth (Pipeline::lane_slot_).
    void set_lane_slot(int s) noexcept;

    ModelFamily family() const override { return ModelFamily::Flux2; }
    void set_bundle(Bundle bundle) override;
    void invalidate_loaded() override;

    // Per-card BlockPrefetcher depth for DiT block streaming.
    // 0 = auto-tune from VRAM headroom. Set by the dispatcher at
    // pipeline creation from the INI's [GPU-...] prefetch_depth
    // (with [defaults] fallback).
    void set_dit_prefetch_depth(int n);

    // ────────────────────────────────────────────────────────────────────
    // Stage-DAG accessors — used by flux2_stages.cpp.
    // ────────────────────────────────────────────────────────────────────

    torch::Device     device()           const;
    c10::ScalarType   inference_dtype()  const;
    const Qwen3Tokenizer& tokenizer()    const;
    const Bundle&     current_bundle()   const;

    Qwen3Model&         load_qwen();
    void                unload_qwen();
    bool                qwen_loaded()  const;
    TenantId qwen_token()   const;

    Flux2DiT&           load_dit();
    void                unload_dit();
    bool                dit_loaded()   const;
    TenantId dit_token()    const;

    Flux2VAE&           load_vae();
    void                unload_vae();
    bool                vae_loaded()   const;
    TenantId vae_token()    const;

    // Which Flux2 component a stage wants resident for the duration of
    // its run. Maps 1:1 to GpuLedger entries on the pipeline's device
    // (content-addressed-cache subkinds qwen3 / flux2_dit / vae).
    enum class Component { Qwen3, DiT, VAE };

    [[nodiscard]] TenancyPins ensure_vram_for_stage(
        std::size_t activation_bytes, const std::set<Component>& keep);

    // Per-stage execution slices, mirroring Z-Image's stage_* layout.
    // Each Stage subclass dispatches into exactly one of these.
    torch::Tensor   stage_text_encode (const GenerateParams& req);
    torch::Tensor   stage_init_latent (const GenerateParams& req);
    torch::Tensor   stage_dit_sample  (const GenerateParams& req,
                                       const torch::Tensor& text_ctx,
                                       const torch::Tensor& init_noise);
    torch::Tensor   stage_vae_decode  (const GenerateParams& req,
                                       const torch::Tensor& img_lat);
    GeneratedImage  stage_pack_image  (const GenerateParams& req,
                                       const torch::Tensor& img_out);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace foxburrow
