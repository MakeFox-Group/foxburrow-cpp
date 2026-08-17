#pragma once

#include "foxburrow/pipeline.hpp"

#include <torch/torch.h>

#include <memory>

namespace foxburrow {

class Weights;

// fwd (defined in cache.hpp / checkpoint.hpp; the .cpp includes them). A pointer to the
// shared host checkpoint pool is all this interface needs.
template <typename> class Cache;
struct Checkpoint;

// Forward declarations (real definitions in their own headers).
struct Qwen3Tokenizer;
struct T5Tokenizer;
class  Qwen3ModelImpl;    struct Qwen3Model;
class  AnimaDiTImpl;      struct AnimaDiT;
class  QwenImageVAEImpl;  struct QwenImageVAE;

// Anima (NVIDIA Cosmos-Predict2-2B) family pipeline. Owns its three components:
//   - Qwen3-0.6B text encoder (bf16)  — LAST hidden state WITH final RMSNorm
//   - Anima DiT (bf16, includes the in-DiT llm_adapter)
//   - Qwen-Image VAE (fp32, = Wan 2.1 VAE)
// and references to the Qwen3 + T5 tokenizers (Anima tokenizes each prompt with
// BOTH). Rectified-flow sampling with CFG (shift=3.0, multiplier=1.0).
//
// Bundle layout (same slots as Z-Image / Flux2):
//   primary      → Anima DiT safetensors           (prefix model.diffusion_model.)
//   vae          → Qwen-Image VAE safetensors       (bare keys)
//   text_encoder → Qwen3-0.6B safetensors           (prefix model.)
//
// NOTE (vs ZImagePipeline): this is a RESIDENT-LOAD pipeline — it does NOT use
// the GpuLedger / BlockPrefetcher streaming / SdxlComponentOwner machinery.
// The full stack is only ~5.5 GB, so all three components load resident. LoRA,
// variation-seed slerp, img2img and hires are NOT implemented (TODO). See .cpp.
class AnimaPipeline : public Pipeline {
public:
    AnimaPipeline(torch::Device device,
                  c10::ScalarType inference_dtype,
                  const Qwen3Tokenizer& qwen_tokenizer,
                  const T5Tokenizer& t5_tokenizer);
    ~AnimaPipeline() override;

    ModelFamily family() const override { return ModelFamily::Anima; }
    void set_bundle(Bundle bundle) override;

    // The baked-DiT host tier needs NO injection and no Anima-specific plumbing:
    // the DiT is a ComponentModel with a host master like every other component,
    // and its ContentKey folds in the canonical LoRA-stack signature, so a baked
    // variant is its own master. VRAM eviction drops only the GPU copy and the
    // next load is an H2D restore rather than a ~30 s re-bake.
    //
    // Both the earlier mechanisms are gone: set_baked_checkpoint_cache (an
    // injected cache pointer a caller could forget) and the AnimaCheckpoint bag
    // it fed (a per-FILE host store that double-charged the per-COMPONENT master).
    void invalidate_loaded() override;
    GeneratedImage generate(const GenerateParams& req) override;

    // ──────────────────────── stage-DAG accessors ────────────────────────
    torch::Device   device()          const;
    c10::ScalarType inference_dtype() const;
    const Bundle&   current_bundle()  const;

    Qwen3Model&    load_qwen();  void unload_qwen();  bool qwen_loaded() const;
    // load_dit resolves the DiT for this job's LoRA stack: an empty stack returns the
    // clean cached DiT; a non-empty stack returns a BAKED variant (W+=Δ merged once,
    // cached by model+lora-signature) so the sampling forwards run at base speed instead
    // of folding the LoRA at-output on every step. `lora_reqs` supplies the per-LoRA names
    // for the LOAD_LORA/BAKE_LORA stage rows (parallel to `loras`).
    AnimaDiT&      load_dit(
        const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& loras = {},
        const std::vector<LoraRequest>& lora_reqs = {});
    void unload_dit();   bool dit_loaded()  const;

    // Drop THIS pipeline's handles on the DiT / VAE without dropping the
    // modules. Same fix as SdxlComponentOwner::release_clip_handles: the
    // content-addressed cache's unload hook declines on use_count() > 1, so
    // while this pipeline holds a strong member its components can never be
    // evicted. Measured on Glucose by alternating Anima and SDXL on one card:
    // 3 DECLINEs, all anima_dit + anima_vae -- the same signature production
    // shows. The modules stay resident and re-acquire as a cache hit; what
    // changes is that the card can reclaim them when it genuinely needs to.
    //
    // Anima already did this on a LoRA-variant switch (see load_dit's "release
    // our hold on the outgoing DiT so it becomes EVICTABLE"); what was missing
    // is doing it when the stage simply finishes.
    //
    // Tokens are KEPT deliberately -- they are how a pinned component stays
    // visible for the rest of the stage; a stale one resolves to false.
    void release_qwen_handle();
    void release_dit_handle();
    void release_vae_handle();
    QwenImageVAE&  load_vae();   void unload_vae();   bool vae_loaded()  const;

    // One side's conditioning: Qwen3 hidden context + T5 ids + per-token A1111 weights.
    // Produced by encode_one() from a single (already schedule/region-resolved) prompt.
    struct SingleCond {
        torch::Tensor qh;    // [1, Nq, 1024]  inference dtype
        torch::Tensor t5;    // [1, Nt]  int64
        torch::Tensor t5w;   // [1, Nt]  float — A1111 per-token emphasis
    };

    // Anima uses classifier-free guidance, so the text-encode stage must carry
    // BOTH the positive and negative conditioning (Qwen3 hidden + T5 ids) to the
    // dit-sample stage. (Z-Image is guidance-distilled and needs only one.)
    struct TextCond {
        torch::Tensor qh_pos;   // [1, Nq_pos, 1024]  inference dtype
        torch::Tensor qh_neg;   // [1, Nq_neg, 1024]
        torch::Tensor t5_pos;   // [1, Nt_pos]  int64
        torch::Tensor t5_neg;   // [1, Nt_neg]  int64
        torch::Tensor t5w_pos;  // [1, Nt_pos]  float — A1111 per-token emphasis (empty ⇒ all 1.0)
        torch::Tensor t5w_neg;  // [1, Nt_neg]  float
    };

    // Encode ONE resolved prompt (A1111 attention markup stripped + per-T5-token weights)
    // → Qwen3 hidden context + T5 ids + weights. Reused by stage_text_encode (pos/neg) AND
    // by run_dit_sampler's advanced-conditioning path (scheduling/alternation/AND/regional),
    // which re-encodes per schedule-segment / per region with Qwen kept resident.
    // load_qwen() is invoked internally.
    SingleCond encode_one(const std::string& prompt);

    // Tokenize (qwen raw + t5) and run Qwen3-0.6B for pos & neg, applying the
    // final RMSNorm. load_qwen() is invoked internally.
    TextCond stage_text_encode(const GenerateParams& req);

    // Initial noise latent [1, 16, H/8, W/8] fp32 on the pipeline's device.
    torch::Tensor stage_init_latent(const GenerateParams& req);

    // Rectified-flow Euler sampler with CFG. load_dit() invoked internally.
    // Returns the final NORMALIZED latent (fp32).
    torch::Tensor stage_dit_sample(const GenerateParams& req,
                                   const TextCond& cond,
                                   const torch::Tensor& x_init);

    // Wan2.1 latent un-normalize + VAE decode → image [1, 3, H, W] fp32 in ~[-1,1].
    torch::Tensor stage_vae_decode(const GenerateParams& req,
                                   const torch::Tensor& x_final);

    // CPU pack: NCHW float [-1,1] → HWC uint8 RGB.
    GeneratedImage stage_pack_image(const GenerateParams& req,
                                    const torch::Tensor& img);

    // ─────────────────────── hires (ESRGAN pixel-upscale) pass ──────────────────
    // Anima hires mirrors SDXL: RealESRGAN-upscale the base image in PIXELS, resize
    // to the hires target, VAE-encode back to the DiT latent, re-noise at the
    // hires_denoise start sigma, then denoise at hires resolution. All pixel tensors
    // are [1,3,H,W] fp32 in [-1,1] (the stage_vae_decode / stage_pack_image convention).
    //   stage_esrgan_upscale : base pixels [-1,1] → upscaled pixels [-1,1] at hires dims
    //   stage_hires_encode   : upscaled pixels → VAE-encode + re-noise → x_hr_init
    //   stage_dit_sample_hires: denoise x_hr_init at hires res → x_final
    torch::Tensor stage_esrgan_upscale(const GenerateParams& req,
                                       const torch::Tensor& base_pm1);
    torch::Tensor stage_hires_encode(const GenerateParams& req,
                                     const torch::Tensor& up_pm1);
    torch::Tensor stage_dit_sample_hires(const GenerateParams& req,
                                         const TextCond& cond,
                                         const torch::Tensor& x_hr_init);

    // Enhance base pixels: decode req.init_image → [1,3,H,W] [-1,1] at native size (NO
    // VAE). The supplied image IS the base; stage_esrgan_upscale scales it to hires.
    torch::Tensor stage_decode_init_pixels(const GenerateParams& req);

    // LATENT-upscale alternative (hires_upscaler empty/"latent"): stage_hires_init
    // bilinear-upscales a base LATENT (txt2img x_base OR enhance z0) to hires dims and
    // re-noises it; stage_encode_init_only encodes req.init_image → z0 for enhance+latent.
    torch::Tensor stage_hires_init(const GenerateParams& req,
                                   const torch::Tensor& x_base);
    torch::Tensor stage_encode_init_only(const GenerateParams& req);

private:
    // Shared flow-match sampling core for the base + hires denoise passes: load the
    // DiT, reserve its working set (sized by act_w×act_h), and run the selected
    // sampler over the supplied sigma schedule. Returns the final normalized latent.
    // deterministic_refine: the HIRES/enhance pass sets this true so the stochastic samplers
    // (er_sde/euler_a) run with s_noise=0 & eta=0 — a deterministic refinement that ADDS the model's
    // high-res detail while staying close to the input and injecting NO noise. That keeps a single
    // enhance clean AND makes re-enhance (img2img on an already-enhanced image) safe: with zero
    // injected noise there's nothing to accumulate into speckle across passes. The BASE pass leaves
    // it false → full stochastic er_sde (the model's recommended base sampler).
    torch::Tensor run_dit_sampler(const GenerateParams& req, const TextCond& cond,
                                  const torch::Tensor& x_init,
                                  const std::vector<double>& sig,
                                  int act_w, int act_h,
                                  bool deterministic_refine = false);

    // TILED VAE-encode of a [-1,1] image → normalized DiT latent z0=(encode-mean)/std,
    // bounding the transient to a tile that fits the honest-free budget. Shared by the
    // img2img init, enhance-encode, and hires-encode paths. `stage` labels the reserve.
    torch::Tensor encode_image_to_latent(const torch::Tensor& img_pm1, const char* stage);

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace foxburrow
