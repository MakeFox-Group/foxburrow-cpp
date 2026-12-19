#pragma once

#include "foxburrow/anima_text.hpp"
#include "foxburrow/inpaint_common.hpp"
#include "foxburrow/model_base.hpp"
#include "foxburrow/lora.hpp"
#include "foxburrow/lora_bake.hpp"
#include "foxburrow/stage_op.hpp"
#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/plan_template.hpp"

#include "foxburrow/pipeline.hpp"

#include <torch/torch.h>

#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <string>

namespace foxburrow {

class Weights;
class PreparedLoraFactors;

LoraFactorPlan plan_anima_text_lora(const PreparedGenerateHost& prepared, c10::ScalarType dtype);
std::shared_ptr<const PreparedLoraFactors> prepare_anima_text_lora(
    const PreparedGenerateHost& prepared, c10::ScalarType dtype, const LoraFactorPlan& plan);

class PreparedAnimaWeights final : public HostOnlyModel {
public:
    PreparedAnimaWeights(ContentKey key, Weights value)
        : HostOnlyModel(std::move(key)), weights(std::move(value)) {}
    const Weights weights;
    std::size_t host_bytes() const noexcept override { return weights.bytes(); }
    void for_each_host_alloc(const HostAllocationVisitor& visitor) const override {
        weights.for_each_host_alloc(visitor);
    }
};
class PreparedAnimaPublication {
public:
    void publish(const std::shared_ptr<PreparedAnimaWeights>& value) { std::lock_guard lock(mu_); value_ = value; }
    std::shared_ptr<PreparedAnimaWeights> snapshot() const { std::lock_guard lock(mu_); return value_.lock(); }
private:
    mutable std::mutex mu_;
    std::weak_ptr<PreparedAnimaWeights> value_;
};
struct AnimaDitHostPlan {
    ContentKey key;
    HostBakeComponentPlan bake;
};
AnimaDitHostPlan plan_anima_dit_weights(const PreparedGenerateHost& prepared, c10::ScalarType dtype);
std::shared_ptr<PreparedAnimaWeights> prepare_anima_dit_weights(
    const PreparedGenerateHost& prepared, c10::ScalarType dtype, const AnimaDitHostPlan& plan);
class Stage;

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
//   primary      → Anima DiT safetensors           (prefix model.diffusion_model. or net.)
//   vae          → Qwen-Image VAE safetensors       (bare keys)
//   text_encoder → Qwen3-0.6B safetensors           (prefix model.)
//
// The DiT of a prepared Anima model as a shape-only (Meta) module, for layout
// queries that need its layers but none of its weights.
AnimaDiT make_anima_dit_shape(const PreparedGenerateHost& prepared);
// What Anima's text encoder gives the DiT's LLM adapter for a row of Qwen3
// token ids [1, N]: the last layer's hidden states through the final norm.
// The one expression of it: generation's text encode and a training step that
// runs the text encoder both call this, so the two cannot drift apart.
torch::Tensor anima_text_hidden(Qwen3Model& qwen, const torch::Tensor& ids);

// The sizes an Anima stage reads from its request and prepared prompt rather than from its inputs: the patch
// grid (latent / 2: the latent is snapped even, AnimaPipeline::latent_size) of the request and of its hires
// target (hires pixels / 16), and each prepared prompt's Qwen3 and T5 token counts (PreparedAnimaText::prompts
// order; offsets are their prefix sums). The request's at run time (request_sizes); a plan's trace hands its
// symbols to resource_plans (design §11, Anima).
struct AnimaStageSizes {
    plan::Dim grid_h, grid_w, hires_grid_h, hires_grid_w;
    std::vector<plan::Dim> qwen_tokens, t5_tokens;
    // An "only masked" inpaint's box in the canvas (the prepared picture's; a plan's symbols in a trace).
    std::optional<InpaintBox> box;
    // The stage's CPU-prepared picture at its own size (an enhance source); 0 without one.
    plan::Dim picture_h, picture_w;
    plan::Dim qwen_offset(std::size_t prompt) const;   // (qwen_tokens.size(): the packed length)
    plan::Dim t5_offset(std::size_t prompt) const;
};

class AnimaPipeline : public Pipeline {
public:
    AnimaPipeline(torch::Device device,
                  c10::ScalarType inference_dtype);
    ~AnimaPipeline() override;

    // One draft per alternative. `inputs`: the stage's inputs on Meta (fb::meta_input at the template's sizes,
    // or fb::meta_like); `sizes`: the trace's AnimaStageSizes (null: the request's own). `traced`: the plans
    // the drafts were traced into, alive until plan_stage returns (draft_of).
    // `dit`: the caller's snapshot of the prepared DiT master (shared with its key and components); null: one
    // taken here.
    static std::vector<plan::PlanDraft> resource_plans(const Stage& stage, const Gpu& card,
        const std::vector<torch::Tensor>& inputs, const AnimaStageSizes* sizes, const GenerateParams& req,
        int width, int height, std::deque<StageResourcePlan>& traced,
        const std::shared_ptr<PreparedAnimaWeights>& dit = nullptr, const TileCandidate* only = nullptr);
    // The request's AnimaStageSizes (its prompts: the prepared host's Anima text; none without one).
    static AnimaStageSizes request_sizes(const GenerateParams& req);
    // The request's latent sides (width, height; /8, each snapped up to even for the 2x2 patch) and its
    // hires target in pixels (width, height; /16: width·hires_upscale on the 16-pixel grid).
    static std::pair<int, int> latent_size(int width, int height);
    static std::pair<int, int> hires_size(const GenerateParams& req);
    // The smallest VAE tile edge an Anima decode or encode tries (vae_tile_ladder), /8 latent units.
    static constexpr int min_vae_tile(bool encode) { return encode ? 8 : 1; }   // (the smallest tile edge)

    struct InpaintConditioning { torch::Tensor clean, keep; };
    // The component bookkeeping and Meta replay behind resource_plans, for any
    // stage of this family: which components the stage retains, and the body
    // that runs on the Meta pipeline built for them. Generation dispatches by
    // operation; training stages supply their own body.
    struct ComponentPlanRequest {
        std::string label;                 // names the plan's representation
        bool dit = false, vae_decode = false, vae_encode = false;
        bool record_gradients = false;     // replay with autograd recording, as a training step runs
        bool requires_forward = true;      // a DiT stage that never runs the trunk is a defect
        bool resident_only = false;        // never offer streamed alternatives
        std::function<void(AnimaPipeline&, torch::Tensor& output, InpaintConditioning& inpaint)> body;
    };
    // The tiling candidates of a stage holding `components` for this request (tile_candidates over its VAE's
    // ladder; the one untiled candidate for a stage that runs no VAE).
    static std::vector<TileCandidate> plan_candidates(const ComponentPlanRequest& components, const Gpu& card,
                                                      const GenerateParams& req, int width, int height);
    // The drafts (traced into `traced`, alive until plan_stage returns), and for a caller that takes plans
    // as they are (training: the exact tier) the drafts' plans. `sizes`: as resource_plans; `dit`: the prepared
    // DiT master snapshot the plans are traced from (a DiT stage's; none otherwise).
    static std::vector<plan::PlanDraft> component_drafts(const std::shared_ptr<PreparedAnimaWeights>& dit,
        const Gpu& card,
        const GenerateParams& req, int width, int height, const ComponentPlanRequest& components,
        const AnimaStageSizes* sizes, std::deque<StageResourcePlan>& traced, const TileCandidate* only = nullptr);
    static std::vector<StageResourcePlan> component_plans(const Stage& stage, const Gpu& card,
        const GenerateParams& req, int width, int height, const ComponentPlanRequest& components);
    // A generation op's components (no body): which of the DiT and the VAE its stage holds.
    static ComponentPlanRequest stage_components(const StageOp& op, const GenerateParams& req);
    // A plan's components (drafts hold none: design §5.6, P1f), named from the job's contents: the DiT (`dit`,
    // the prepared master snapshot the job runs; a streamed plan's at its depth) and the VAE (streamed or not).
    static std::vector<ContentKey> plan_components(const Stage& stage, const GenerateParams& req,
        const ComponentPlanRequest& components, const std::shared_ptr<PreparedAnimaWeights>& dit,
        const StageResourcePlan& plan);

    // Training support: the shared-copy guards of the resident DiT and text
    // encoder, and the VAE encode generation's image stages use.
    std::shared_ptr<std::shared_mutex> dit_mutex() const;
    std::shared_ptr<std::shared_mutex> qwen_mutex() const;
    torch::Tensor encode_latent(const torch::Tensor& img_pm1);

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

    // All unique prepared prompts share three packed tensors (Qwen3 context [1, ΣQ, 1024], T5 ids and
    // per-token A1111 weights [1, ΣT]). Immutable CPU offsets recover individual sequences after movement to
    // another GPU.
    struct TextCond { torch::Tensor qh, t5, t5w; };
    // Every prepared prompt through the Qwen3 encoder, packed: the text stage's encode, and its plan's trace
    // (`sizes`: the plan's prompt symbols, the prompts entering through fb::prepared_input; null: the
    // prompts' own lengths).
    static TextCond encode_text(Qwen3Model& qwen, const PreparedAnimaText& text, torch::Device device,
                                c10::ScalarType dtype, const AnimaStageSizes* sizes = nullptr);
    TextCond stage_text_encode(const GenerateParams& req);

    // Initial noise latent [1, 16, H/8, W/8] fp32 on the pipeline's device.
    struct InitLatentOutput { torch::Tensor noise; InpaintConditioning inpaint; };
    InitLatentOutput stage_init_latent(const GenerateParams& req);
    // `hires_canvas`: at the hires pass's size (the inpaint-encode stage), else the base's (the init latent).
    InpaintConditioning stage_inpaint_encode(const GenerateParams& req, bool hires_canvas);

    // Rectified-flow Euler sampler with CFG. load_dit() invoked internally.
    // Returns the final NORMALIZED latent (fp32).
    torch::Tensor stage_dit_sample(const GenerateParams& req,
                                   const TextCond& cond,
                                   const torch::Tensor& x_init, const InpaintConditioning& inpaint);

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
                                         const torch::Tensor& x_hr_init, const InpaintConditioning& inpaint);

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
    // DiT, reserve its working set, and run the selected
    // sampler over the supplied sigma schedule. Returns the final normalized latent.
    // deterministic_refine: the HIRES/enhance pass sets this true so the stochastic samplers
    // (er_sde/euler_a) run with s_noise=0 & eta=0 — a deterministic refinement that ADDS the model's
    // high-res detail while staying close to the input and injecting NO noise. That keeps a single
    // enhance clean AND makes re-enhance (img2img on an already-enhanced image) safe: with zero
    // injected noise there's nothing to accumulate into speckle across passes. The BASE pass leaves
    // it false → full stochastic er_sde (the model's recommended base sampler).
    torch::Tensor run_dit_sampler(const GenerateParams& req, const TextCond& cond,
                                  const torch::Tensor& x_init, const InpaintConditioning& inpaint,
                                  const std::vector<double>& sig,
                                  bool deterministic_refine = false);

    // TILED VAE-encode of a [-1,1] image → normalized DiT latent z0=(encode-mean)/std,
    // bounding the transient to a tile that fits the honest-free budget. Shared by the
    // img2img init, enhance-encode, and hires-encode paths. `stage` labels the reserve.
    torch::Tensor encode_image_to_latent(const torch::Tensor& img_pm1, const char* stage);

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace foxburrow
