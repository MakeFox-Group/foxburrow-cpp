#pragma once

#include "foxburrow/residency.hpp"
#include "foxburrow/pipeline.hpp"
#include "foxburrow/plan_template.hpp"
#include "foxburrow/stage_resource_plan.hpp"

#include <torch/torch.h>

#include <deque>
#include <filesystem>
#include <memory>
#include <set>
#include <unordered_set>

namespace foxburrow {

// Forward declarations (real definitions come in separate headers).
struct Qwen3Tokenizer;
class  Qwen3ModelImpl;        struct Qwen3Model;
class  S3DiTImpl;             struct S3DiT;
class  FluxAutoencoderKLImpl; struct FluxAutoencoderKL;

// Z-Image family pipeline. Owns its component manager (Qwen3-4B encoder,
// S3-DiT transformer, Flux VAE) and a Qwen3 tokenizer reference.
//
// Bundle layout:
//   primary      → DiT safetensors
//   vae          → Flux VAE safetensors
//   text_encoder → Qwen3-4B safetensors
class ZImagePipeline : public Pipeline {
public:
    ZImagePipeline(torch::Device device,
                   c10::ScalarType inference_dtype,
                   const Qwen3Tokenizer& tokenizer);
    ~ZImagePipeline() override;

    // Keep the Impl's copy of the lane in sync. The component loads live on the
    // Impl, not on the Pipeline, so without this the slot would stay 0 and every
    // lane would share one streamed module again -- the exact corruption this
    // change removes. Overriding rather than duplicating the field keeps one
    // source of truth (Pipeline::lane_slot_).
    void set_lane_slot(int s) noexcept;

    ModelFamily family() const override { return ModelFamily::ZImage; }
    void set_bundle(Bundle bundle) override;
    void invalidate_loaded() override;

    // ────────────────────────────────────────────────────────────────────
    // Stage-DAG accessors — used by zimage_stages.cpp when the stage
    // scheduler decomposes a Z-Image generate into per-op stages. The
    // monolithic generate() above remains a fallback for paths that
    // haven't been ported to stages.
    // ────────────────────────────────────────────────────────────────────

    torch::Device     device()           const;
    c10::ScalarType   inference_dtype()  const;
    const Qwen3Tokenizer& tokenizer()    const;
    const Bundle&     current_bundle()   const;

    Qwen3Model&         load_qwen();
    void                unload_qwen();
    bool                qwen_loaded()  const;
    TenantId qwen_token()   const;

    S3DiT&              load_dit();
    void                unload_dit();
    bool                dit_loaded()   const;
    TenantId dit_token()    const;

    FluxAutoencoderKL&  load_vae();
    void                unload_vae();
    bool                vae_loaded()   const;
    TenantId vae_token()    const;

    // The DiT and VAE stages' resource plans (design P4j): the stage body replayed on Meta over shape modules
    // bound to the bundle's layouts, as Anima's are. The DiT: resident and streamed (depth 1..max) alternatives,
    // streamed only for a job with LoRAs (merged into each freshly loaded block) or under always_stream =
    // zimage_dit; the VAE: the tile edges vae_tile_halvings offers, each at its batch ladder. `metadata`: the
    // stage's Meta inputs; `traced` keeps the drafts' plans alive.
    static std::vector<plan::PlanDraft> resource_plans(const Stage& stage, const Gpu& card,
        const std::vector<torch::Tensor>& metadata, const GenerateParams& request, const Qwen3Tokenizer& tokenizer,
        int width, int height, std::deque<StageResourcePlan>& traced);
    // The components a plan keeps (residency credit), as the caches key them (zimage_dit_payload, the VAE's).
    static std::vector<ContentKey> plan_components(const Stage& stage, const GenerateParams& request,
                                                   const StageResourcePlan& plan);

    // ────────────────────────────────────────────────────────────────────
    // Per-stage execution slices. These mirror the phases of the
    // monolithic generate() exactly so that running stage_text_encode →
    // stage_init_latent → stage_dit_sample → stage_vae_decode →
    // stage_pack_to_image produces byte-identical output on the same
    // GPU. They are the methods the Stage subclasses dispatch to.
    // ────────────────────────────────────────────────────────────────────

    // Tokenize + Qwen3 encode. Returns text_hidden [1, T, 2560] in
    // inference_dtype on the pipeline's device. load_qwen() is invoked
    // internally; the caller is responsible for unload_qwen() (the
    // DitSample stage usually does it to free VRAM for the DiT).
    torch::Tensor stage_text_encode(const GenerateParams& req);

    // Build initial noise latent [1, 16, H/8, W/8] in fp32, on the
    // pipeline's device. Variation-seed-aware (subseed slerp blend).
    torch::Tensor stage_init_latent(const GenerateParams& req);

    // Run the flow-match Euler sampler. load_dit() is invoked
    // internally. text_hidden and x_init must already be on this
    // pipeline's device; the StageBus take() handles the cross-GPU
    // hop in the caller. Returns x_final (fp32 latent).
    torch::Tensor stage_dit_sample(const GenerateParams& req,
                                   const torch::Tensor& text_hidden,
                                   const torch::Tensor& x_init);

    // Decode latent → image tensor (fp32, NCHW, range [-1, 1] before
    // pack). load_vae() invoked internally; tiled decode picked based
    // on free VRAM unless req.vae_tile_size is set.
    torch::Tensor stage_vae_decode(const GenerateParams& req,
                                   const torch::Tensor& x_final);

    // CPU-side pack: NCHW float [-1, 1] → flat HWC uint8 RGB packed
    // into the returned GeneratedImage. No GPU work.
    GeneratedImage stage_pack_image(const GenerateParams& req,
                                    const torch::Tensor& img);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace foxburrow
