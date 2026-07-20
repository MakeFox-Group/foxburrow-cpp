#pragma once

// WanPipeline — Wan 2.2 TI2V-5B text/image-to-video.
//
// Reference semantics come from ComfyUI (comfy/model_sampling.py,
// comfy/samplers.py, comfy_extras/nodes_wan.py Wan22ImageToVideoLatent), because
// that is what the community weights and the turbo LoRA are validated against.
//
// GEOMETRY. The 5B VAE is 16x spatial and 4x temporal with 48 latent channels, and
// the DiT patchifies 2x2 on top — so pixel dims must be a multiple of 32 (NOT 8 or
// 16 as with SDXL), and frame count must be 4n+1. 1280x704 and 704x1280 are the
// only officially supported sizes; both orientations work, which is what gives us
// portrait and landscape.
//
// I2V ON THE 5B IS NOT CHANNEL-CONCAT. The A14B I2V model takes in_dim 36 (noise +
// mask + conditioning latent); the 5B has in_dim == out_dim == 48 and instead:
//   1. VAE-encodes the reference image to a single latent frame,
//   2. overwrites latent frame 0 with it and re-injects it clean EVERY step,
//   3. gives frame 0 timestep 0 while the rest get the real sigma — a PER-FRAME
//      timestep vector, which is why WanDiT::forward takes t as [B, T_latent].
// Getting (3) wrong is the classic "output is meaningless colour blocks" failure.
//
// SAMPLING is flow-match (ModelSamplingDiscreteFlow + CONST): the model predicts a
// velocity, sigma runs 1 -> 0, and sigma(t) = shift*t / (1 + (shift-1)*t). ComfyUI
// defaults shift to 8.0 for Wan; the official repo uses 5.0 for the 5B. Exposed as
// a parameter because the turbo LoRA's preferred value is a tunable, not a
// constant — see WanParams::shift.

#include "foxburrow/pipeline.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/wan_dit.hpp"

#include <torch/torch.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace foxburrow {

// Per-channel latent statistics for the Wan2.2 (48-channel) VAE. ComfyUI applies
// these at the sampler boundary rather than inside the VAE, so encode() returns a
// RAW mu and decode() takes a RAW latent; process_in/out below do the conversion.
// scale_factor is 1.0 for this format.
const std::vector<float>& wan22_latents_mean();
const std::vector<float>& wan22_latents_std();

// latent -> normalised sampling space, and back.
torch::Tensor wan_process_in (const torch::Tensor& raw);   // (l - mean) / std
torch::Tensor wan_process_out(const torch::Tensor& norm);  // l * std + mean

struct WanParams {
    std::string positive_prompt;
    std::string negative_prompt;      // ignored at cfg 1.0 (the turbo LoRA bakes CFG in)

    int   width  = 1280;              // MUST be a multiple of 32
    int   height = 704;
    int   frames = 121;               // MUST be 4n+1  (121 = 5.0s @ 24fps)
    int   fps    = 24;

    int    steps = 4;                 // turbo LoRA: 4 steps
    double cfg   = 1.0;               // turbo LoRA bakes CFG in; >1 costs a 2nd forward
    double shift = 8.0;               // ComfyUI's Wan default
    std::int64_t seed = -1;

    // Optional reference image (encoded PNG/JPEG bytes). Empty => text-to-video.
    std::vector<std::uint8_t> init_image;
};

// Round a requested size to what the model can actually run: multiple of 32, and
// frames to 4n+1. Returns the adjusted values and logs when it changes anything.
void wan_snap_geometry(int& width, int& height, int& frames);

// Build the flow-match sigma ladder. sigmas[0] == 1.0, sigmas[steps] == 0.0.
std::vector<double> wan_sigmas(int steps, double shift);

// The per-frame timestep vector for one sampling step. `frame_mask` is [T] with 0
// for conditioned (clean) frames and 1 for frames being denoised; conditioned
// frames get timestep 0 so the DiT leaves them alone.
// ---------------------------------------------------------------------------
// Samplers
// ---------------------------------------------------------------------------
//
// Wan is a FLOW-MATCHING model: the DiT predicts a velocity, the ODE is
// dx/dsigma = v, and ComfyUI's CONST parameterisation gives
//     denoised = x - v*sigma      (comfy/model_sampling.py, class CONST)
//     to_d(x,sigma,denoised) = (x - denoised)/sigma = v
// so for this family the "derivative" the k-diffusion samplers work with IS the
// model's own output. That is what makes higher-order methods cheap here: they
// reuse the PREVIOUS step's velocity and need no extra forward.
//
// Euler is first-order and is what forces the high step count. The two multistep
// methods below are second-order and typically reach comparable quality in
// noticeably fewer steps, at identical cost per step.
enum class WanSampler {
    Euler,          // first-order; the reference, and the only one validated with turbo
    DPMpp2M,        // DPM-Solver++(2M), ported from comfy sample_dpmpp_2m
    ResMultistep,   // exponential-integrator 2nd order, comfy res_multistep at eta=0
};

WanSampler wan_sampler_from_name(const std::string& name);
const char* wan_sampler_name(WanSampler s);

// One sampler step, carrying whatever cross-step state the method needs.
//
// `v` is the model velocity at the CURRENT sigma. Deterministic only: the
// ancestral/SDE variants are deliberately absent, since eps-style ancestral noise
// blows up on flow-match models (already learned on Anima).
struct WanStepper {
    explicit WanStepper(WanSampler s) : sampler(s) {}

    // Advance x from sigma_cur to sigma_next given the velocity at sigma_cur.
    torch::Tensor step(const torch::Tensor& x, const torch::Tensor& v,
                       double sigma_cur, double sigma_next, int step_index);

    WanSampler    sampler;
    torch::Tensor old_denoised;      // previous step's denoised estimate
    double        sigma_prev = 0.0;  // sigma at the previous step
};

torch::Tensor wan_frame_timesteps(const torch::Tensor& frame_mask, double sigma,
                                  torch::Device dev);

// Forward decls (real definitions in their own headers).
struct T5Tokenizer;
class  UmT5EncoderImpl;  struct UmT5Encoder;
class  WanVAEImpl;       struct WanVAE;

// ---------------------------------------------------------------------------
// WanPipeline — the daemon-side Wan 2.2 family pipeline.
// ---------------------------------------------------------------------------
// This is the same six phases wan_generate.cpp runs standalone, carved into
// entry points the Stage DAG calls one at a time. Nothing is re-implemented:
// the sigma ladder, the per-frame timestep vector, the latent affine and the
// LoRA applier are the shared wan_* free functions above / in wan_dit.hpp, and
// the streaming decode is WanVAEImpl::decode_streaming.
//
// RESIDENCY IS THE WHOLE POINT of the split. umT5 (6.2 GiB), the DiT (9.6 GiB
// fp16 / 5.2 fp8) and the VAE (1.35 GiB) DO NOT FIT TOGETHER on a 16 GiB card,
// so each stage declares only ITS component as its ModelRef and the VRAM ledger
// evicts the previous one when the next stage's reservation demands it. That is
// exactly what wan_generate.cpp does by hand with release_to_driver(); here the
// ledger does it, and the stages become independently placeable across GPUs.
//
// Bundle layout (same slots as Z-Image / Flux2 / Anima):
//   primary      → Wan DiT safetensors      (bare or diffusion_model.-prefixed)
//   vae          → wan2.2_vae.safetensors
//   text_encoder → umt5_xxl safetensors
class WanPipeline : public Pipeline {
public:
    WanPipeline(torch::Device device, c10::ScalarType inference_dtype,
                const T5Tokenizer& umt5_tokenizer);
    ~WanPipeline() override;

    ModelFamily family() const override { return ModelFamily::Wan; }
    void set_bundle(Bundle bundle) override;
    void invalidate_loaded() override;
    // Wan produces an MP4, not a GeneratedImage. The atomic Pipeline::generate
    // contract cannot express that, so it throws: GenerateJob::decomposes()
    // returns true for Wan and every path goes through the Stage DAG.
    GeneratedImage generate(const GenerateParams& req) override;

    // ──────────────────────── stage-DAG accessors ────────────────────────
    torch::Device   device()          const;
    c10::ScalarType inference_dtype() const;

    // Legal geometry + the latent shape it implies. Derived ONCE here and
    // re-derived (identically, it is pure) by every stage and by the cost
    // formulas, so the gate and the run can never disagree.
    struct Geometry {
        int     width = 0, height = 0, frames = 0;
        int64_t lt = 0, lh = 0, lw = 0;   // latent [1,48,lt,lh,lw]
        // Effective pixels = width × height × lt — the unit every Wan VRAM
        // formula and the scheduler's per-card ceiling agree on (1024 × tokens).
        std::size_t effective_pixels() const {
            return static_cast<std::size_t>(width) * static_cast<std::size_t>(height)
                 * static_cast<std::size_t>(lt);
        }
    };
    static Geometry geometry_for(const GenerateParams& req);

    // True when the DiT is quantized to E4M3 on load ([wan] fp8, default on).
    // Per-CARD, per-geometry: fp16 where it fits (faster), fp8 where it does not.
    bool fp8_enabled(const Geometry& g) const;

    UmT5Encoder& load_umt5();  void unload_umt5();  bool umt5_loaded() const;
    // Applies req.resolved_loras AT-OUTPUT (apply_wan_lora) — Wan LoRAs carry
    // dense norm diffs that survive fp8 only at output, so there is no baked
    // variant and no per-stack residency label.
    WanDiT&      load_dit(const GenerateParams& req);
    void unload_dit();  bool dit_loaded() const;
    WanVAE&      load_vae();   void unload_vae();   bool vae_loaded()  const;

    // Wan is classifier-free-guided (cfg > 1 costs a second forward), so the
    // text-encode stage carries BOTH sides forward. Both are [1,512,4096] with
    // the padded tail ZEROED — the DiT's cross-attention has no mask, so the
    // padding is genuinely attended and must be real zeros.
    struct TextCond {
        torch::Tensor pos;   // [1, 512, 4096]
        torch::Tensor neg;
    };

    // umT5-XXL → positive + negative context. load_umt5() invoked internally.
    TextCond stage_text_encode(const GenerateParams& req);

    // I2V ONLY. VAE-encodes req.init_image to the single clean conditioning
    // latent frame [1,48,1,lh,lw] in DiT space. The 5B is a T2V architecture
    // (in_dim == out_dim == 48): this is NOT a channel concat, it is frame 0
    // overwritten every step at timestep 0. load_vae() invoked internally.
    torch::Tensor stage_image_encode(const GenerateParams& req);

    // Seeded noise latent [1,48,lt,lh,lw]. No model.
    torch::Tensor stage_init_latent(const GenerateParams& req);

    // Flow-match Euler denoise. `cond_latent` may be undefined (pure T2V).
    // load_dit() invoked internally. Returns the RAW (process_out'd) latent the
    // VAE decode consumes, in the VAE's dtype.
    torch::Tensor stage_dit_sample(const GenerateParams& req, const TextCond& cond,
                                   const torch::Tensor& x_init,
                                   const torch::Tensor& cond_latent);

    // Streaming decode → the whole clip as [T,H,W,3] uint8 on the GPU. uint8
    // NHWC (not the decoder's bf16 NCHW) because it HALVES the bus residency
    // and is exactly what NVENC wants — no conversion at the encode stage.
    // load_vae() invoked internally.
    torch::Tensor stage_vae_decode(const GenerateParams& req,
                                   const torch::Tensor& latent);

    // NVENC → a complete faststart MP4. No model, no PCIe traffic for the raw
    // frames: only the compressed bitstream leaves the card.
    std::vector<std::uint8_t> stage_encode_video(const GenerateParams& req,
                                                 const torch::Tensor& clip);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace foxburrow
