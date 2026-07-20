#pragma once

// Wan 2.2 A14B image-to-video.
//
// A14B is NOT a bigger 5B — it shares the transformer block structure and almost
// nothing else. Established from the shipped checkpoint (not the model card,
// which disagrees on the VAE):
//
//   dim 5120, ffn 13824, 40 layers, 40 heads, in_dim 36, out_dim 16
//   VAE   : Wan 2.1 — 16 latent channels, 8x spatial, 4x temporal  => dims /16
//   text  : umT5-XXL, identical to the 5B
//   vision: NONE. No img_emb, no cross_attn.k_img — 2.1 needed CLIP-H, 2.2 does
//           not, so cross-attention is the plain t2v form.
//
// CONDITIONING is a channel concat, not the 5B's frame-0 overwrite:
//   x = [ mask(4) | cond_latent(16) | noisy(16) ]  = 36 channels
// where cond_latent is the VAE encoding of a clip whose first frames are the
// input image and whose remainder is grey, and mask marks which latent frames
// are given (0) versus generated (1), broadcast to 4 channels because the VAE
// compresses time 4x.
//
// MIXTURE OF EXPERTS. Two ~14B experts split the schedule: a HIGH-noise expert
// for the early, layout-forming steps and a LOW-noise expert for the later,
// detail-refining ones, switching at a sigma boundary. Only one is ever active,
// so compute per step is unchanged — but the pair is 28.6 GiB at fp8 and that is
// what drives the residency policy below.

#include "foxburrow/wan_dit.hpp"

#include <string>

namespace foxburrow {

// How to hold the two experts. Which one is right depends entirely on the card,
// so it is an operator knob rather than a compiled-in decision.
enum class WanExpertPolicy {
    Auto,   // hold both if the ledger says they fit, else swap at the boundary
    Both,   // force both resident — fastest, needs ~28.6 GiB of weights alone
    Swap,   // force one at a time — one load at the boundary, minimum VRAM
};

WanExpertPolicy wan_expert_policy_from(const std::string& s);

struct Wan14BConfig {
    // Sigma at or below which the LOW-noise expert takes over. Wan defines the
    // switch by SNR: t_moe at half of SNR_min. On the shipped schedule that lands
    // near sigma 0.9 for the A14B pair; exposed because it is a genuine quality
    // knob and the published value has moved between releases.
    double          boundary_sigma = 0.9;
    WanExpertPolicy policy         = WanExpertPolicy::Auto;
    // Stream DiT blocks from host RAM instead of holding the whole expert. Turns a
    // 14.3 GiB resident requirement into roughly one block plus the prefetch depth,
    // at the cost of PCIe traffic per step — the only way a 14B runs on a 16 GiB
    // card at all.
    bool            stream_blocks  = false;
    int             stream_depth   = 2;
};

// Build the 36-channel conditioning input for one step.
//   noisy      [B,16,T,h,w]  the latent being denoised
//   cond_latent[B,16,T,h,w]  VAE encoding of the conditioning clip
//   mask       [B,1,T,h,w]   1 where a frame must be generated, 0 where given
// Returns [B,36,T,h,w] laid out as [mask(4) | cond | noisy], matching ComfyUI's
// concat order (mask first — comfy/model_base.py WAN21::concat_cond).
torch::Tensor wan14b_concat_cond(const torch::Tensor& noisy,
                                 const torch::Tensor& cond_latent,
                                 const torch::Tensor& mask);

// Wan 2.1 latent statistics (16 channels). Distinct from the 5B's 48-channel set.
const std::vector<float>& wan21_latents_mean();
const std::vector<float>& wan21_latents_std();
torch::Tensor wan21_process_in(const torch::Tensor& raw);
torch::Tensor wan21_process_out(const torch::Tensor& norm);

// Geometry for the 2.1 VAE: /16 in both axes (8x VAE * 2x2 DiT patch), frames 4n+1.
void wan14b_snap_geometry(int& width, int& height, int& frames);

// Standalone A14B I2V generation, mirroring wan_generate's phase/residency
// discipline. Separate from the 5B path rather than branched into it: the
// geometry rule, the conditioning scheme, the latent statistics, the VAE and the
// expert count all differ, and interleaving them produced more risk than reuse.
struct Wan14BGenerateArgs {
    std::string models_dir  = "models/wan14b";
    std::string high_noise  = "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors";
    std::string low_noise   = "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors";
    std::string vae         = "wan_2.1_vae.safetensors";
    std::string umt5_dir    = "models/wan";     // umT5 is shared with the 5B
    std::string init_image;
    std::string prompt, negative, output = "wan14b.mp4", dump_frames;

    int    device_index = 0;
    int    width = 832, height = 480, frames = 45;   // 3 s at 15 fps
    int    steps = 20;
    double shift = 5.0;
    double cfg   = 5.0;
    long   seed  = 0;
    int    fps   = 15;
    int    cq    = 23;
    Wan14BConfig moe;
};

int wan14b_generate(const Wan14BGenerateArgs& args);

}  // namespace foxburrow
