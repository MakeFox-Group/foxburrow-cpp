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

    // Stage-DAG entry points. For hires jobs, the stage scheduler splits the
    // pipeline into two stages so that the aux-heavy middle (ESRGAN+VAE encode
    // on the sibling GPU) can run in parallel with the NEXT job's base sample
    // on the originating GPU. The two methods compose to a byte-identical
    // result vs. generate() for the same request, the only difference being
    // that the intermediate image crosses the StageBus between calls.
    //
    // Stage 1 — base phase. Runs text-encode + base UNet sample + base VAE
    // decode. For non-hires requests, returns the final-resolution image
    // directly (equivalent to generate(req)). For hires requests, returns the
    // base-resolution image (the input to ESRGAN). The dispatcher's
    // on_stage_job_done detects which case occurred from the request itself.
    GeneratedImage generate_base_only(const GenerateRequest& req);

    // ---- Phase-split base path (EXPECTATIONS §1.3 + §5(4) "VAE card") ----
    //
    // generate_base_no_decode runs prompt-encode + init-latent + denoise
    // and returns the post-denoise x_final latent in CPU memory plus
    // output dimensions. The VAE decode is skipped.
    //
    // vae_decode_x_final picks up where generate_base_no_decode left off:
    // takes the CPU-side latent + dims, runs the tiled VAE decode on
    // THIS pipeline's GPU. Together they replace generate_base_only
    // when the stage-DAG wants the VAE decode on a different card from
    // the UNet (the "VAE card" optimization).
    struct PreDecodeResult {
        torch::Tensor x_final;     // CPU, shape [1, 4, H/8, W/8]
        int width  = 0;
        int height = 0;
    };

    // Encoded-prompt handoff for cross-GPU text-encode stage. CPU-side
    // tensors so the consumer (DenoiseBase stage) can `.to(device)`
    // onto its own card. Empty .pos.sequence ⟹ fall back to in-stage
    // encoding (regional path / LoRA / first-time encode).
    struct EncodedPrompts {
        torch::Tensor pos_sequence;   // [1, 77*chunks, 2048] CPU
        torch::Tensor pos_pooled;     // [1, 1280] CPU
        int           pos_chunks = 0;
        torch::Tensor neg_sequence;
        torch::Tensor neg_pooled;
        int           neg_chunks = 0;
    };

    // Run JUST text encoding. Caller owns the result and feeds it into
    // generate_base_no_decode. Returns empty .pos_sequence on the
    // fall-back path (regional prompts or LoRAs present — the caller
    // detects this and skips the cross-GPU optimization).
    EncodedPrompts encode_prompts_only(const GenerateRequest& req);

    // Runs prompt-encode + init-latent + denoise. If `pre` non-null AND
    // populated, skips the local encode and uses `pre`'s tensors
    // (moved onto this pipeline's device internally). Cross-GPU
    // encoding path per EXPECTATIONS §1.3.
    PreDecodeResult generate_base_no_decode(const GenerateRequest& req,
                                            const EncodedPrompts* pre = nullptr);
    GeneratedImage  vae_decode_x_final(const torch::Tensor& x_final_cpu,
                                       int width, int height,
                                       const GenerateRequest& req);

    // Stage 2 — hires-fix tail. Takes the base-resolution image from stage 1
    // and runs ESRGAN upscale + VAE encode + hires UNet sample + final VAE
    // decode. Only invoked for hires requests (hires_upscale > 1.001). The
    // text-encode work is redone here (it's ~100 ms and lets the stage be
    // routed to any sdxl_hires-capable worker, not necessarily the one that
    // ran stage 1).
    GeneratedImage generate_hires_from_image(const GeneratedImage& base,
                                             const GenerateRequest& req);

    // Stage 2a — pre-hires (split version). ESRGAN upscale + bicubic resize
    // to the hires target. Returns the upscaled RGB image at
    // (hr_height × hr_width). Pure pixel-space work — required capability
    // is `upscale`, NOT `sdxl_hires`, so this stage can run on cards that
    // decline hires (e.g. an 8 GB 4060 Ti) as long as the upscaler model is
    // available there. By splitting it out we let the stage scheduler route
    // the upscale-pinned card and only move to the sdxl_hires card for the
    // actual UNet pass. Effective predicted bytes: ~1.5 GiB (RRDBNet + scratch).
    GeneratedImage generate_hires_pre(const GeneratedImage& base,
                                      const GenerateRequest& req);

    // Stage 2b — post-hires (split version). Takes the already-upscaled image
    // (at hr_height × hr_width), runs VAE encode + hires UNet sample +
    // final VAE decode, returns the final RGB image. This is the stage
    // that needs `sdxl_hires` capability — UNet activations scale with the
    // upscaled latent resolution, and the conservative card declines the
    // cap to prevent OOM.
    GeneratedImage generate_hires_post(const GeneratedImage& upscaled,
                                       const GenerateRequest& req);

    // Direct accessor for the ComponentManager (used by dispatcher status).
    ComponentManager& manager() { return mgr_; }
    // BPE tokenizer used for all text-encode work — exposed so the
    // operator-level stages (op_clip_l_encode / op_clip_g_encode) can
    // tokenize without going through the per-pipeline encode_prompt
    // wrapper.
    const ClipBPE& bpe() const { return bpe_; }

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
