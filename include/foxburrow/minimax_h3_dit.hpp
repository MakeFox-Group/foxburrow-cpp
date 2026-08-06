#pragma once

// MiniMaxH3DiT — the MiniMax-H3 audio+video diffusion transformer.
//
// Reference: ~/dev/comfyui-ref/comfy/ldm/minimax/model.py (ComfyUI 563b98e).
// Config verified against minimax_h3_fl2va_pruned_nvfp4.safetensors:
//
//   50 blocks, hidden 5376, 56 heads x head_dim 128 (inner 7168), ffn 14336
//   video latents 24ch, patch (1,2,2) -> video_patch_dim 96
//   audio latents 32ch, stereo, 40 Hz
//   text_dim 5120  <- Qwen3-VL-32B layer-50 hidden states
//   token_refiner  2 blocks
//   rope.inv_freq  [16], 3 axes -> 48, duplicated -> 96
//
// WHAT MAKES THIS ENGINE DIFFERENT FROM EVERY OTHER ONE IN THE TREE:
//
// 1. ONE SEQUENCE, TWO MODALITIES. Video and audio are denoised JOINTLY in a
//    single packed token stream — [text | cond | audio | video] — not by two
//    models. Attention is full and unmasked across the whole pack, which is how
//    lip sync and sound effects land on the right frame.
//
// 2. TWO TIME SCHEDULES IN ONE FORWARD. The sampler drives the VIDEO sigma
//    (shift 12.0). Audio runs its own shifted schedule (shift 3.0) mapped in
//    closed form, and its returned velocity is multiplied by d(sigma_a)/d(sigma_v)
//    so a single ODE integration over the video schedule is simultaneously
//    correct for audio. Get that derivative wrong and audio desynchronises
//    progressively rather than failing outright.
//
// 3. ADALN IS A CURVE TABLE, NOT A PROJECTION. The pruned checkpoint replaces
//    the 13.04B (39.4%!) conditioning projection with adaln_t_table [1025, 8]:
//    modulation depends only on the timestep, so a 5376-wide projection was
//    almost entirely redundant. adaln_proj.linear is [96768, 8] — 6 modulation
//    params x 3 modalities x 5376. This is why the file is 12.5 GB rather than
//    40 GB, and why the modulation path stays full precision for free.
//
// 4. PER-MODALITY MODULATION. Each of the 6 adaLN outputs carries THREE
//    variants (text / audio / video); `mod_segments` selects which rows of the
//    packed sequence take which. A single-modality broadcast silently produces
//    plausible video with dead audio.
//
// Quantisation: the 200 attn/mlp layers are NVFP4 in exactly the layout LTX
// already loads — weight U8 [out, in/2] + weight_scale F8_E4M3 blocked +
// weight_scale_2 F32 scalar, tagged by a comfy_quant u8 blob holding
// {"format":"nvfp4"}. Everything else (adaLN, norms, embedders, token_refiner,
// all biases, the fp32 output heads) is stored at source precision.

#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/safetensors.hpp"

#include <torch/torch.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace foxburrow {

// Frame-count geometry. H3 accepts 17n+5 latent-domain frames; the VAE is 4x
// temporally causal, so this is the constraint the caller must satisfy.
struct MinimaxH3Geom {
    static constexpr double kFps          = 24.0;
    static constexpr double kAudioLatentHz = 40.0;   // per channel
    static constexpr int    kAudioChannels = 2;      // stereo
    // Video sigma shift the sampler integrates on; audio has its own.
    static constexpr double kSigmaShiftVideo = 12.0;
    static constexpr double kSigmaShiftAudio = 3.0;
    // Conditioning rows are pinned near t=1 rather than at it — the reference
    // uses 0.999 for visual and 1.0 for audio.
    static constexpr double kVisualCondTimestep = 0.999;
    static constexpr double kAudioCondTimestep  = 1.0;

    // Audio latent rows for a clip of `frames` video frames at kFps.
    static int64_t audio_latents(int frames) {
        return static_cast<int64_t>(
            std::llround((static_cast<double>(frames) / kFps) * kAudioLatentHz));
    }
};

struct MinimaxH3Config {
    int64_t hidden          = 5376;
    int     num_layers      = 50;
    int     refiner_layers  = 2;
    int     num_heads       = 56;
    int64_t head_dim        = 128;
    int64_t ffn             = 14336;
    int64_t latents_dim     = 24;     // video channels
    int64_t audio_dim       = 32;     // audio channels
    int64_t patch_t = 1, patch_h = 2, patch_w = 2;
    int64_t text_dim        = 5120;   // Qwen3-VL hidden
    int64_t time_embed_dim  = 8;      // curve form: adaln_t_table width
    int64_t adaln_grid      = 1025;   // curve table rows
    int64_t rope_inv_len    = 16;
    double  norm_eps        = 1e-5;
    double  qk_norm_eps     = 1e-5;
    double  final_norm_eps  = 1e-5;
    // Stream blocks from host RAM rather than holding all 50 resident. The DiT
    // is ~11.9 GiB packed, which fits a 5090 alongside the VAEs, so this
    // defaults OFF — unlike LTX, whose fp8 checkpoint did not fit.
    bool    stream_blocks   = false;
    int     prefetch_depth  = 2;

    // Set by config_from_file from the qkv width; head_dim is fixed at 128 so
    // num_heads follows from it rather than being assumed.
    int64_t inner_from_qkv  = 7168;

    int64_t inner()           const { return num_heads * head_dim; }
    int64_t video_patch_dim() const { return latents_dim * patch_t * patch_h * patch_w; }
};

// q/k RMS-normed attention with split-half rope, no bias anywhere.
struct H3AttentionImpl : torch::nn::Cloneable<H3AttentionImpl> {
    H3AttentionImpl(int64_t hidden, int heads, int64_t head_dim, double eps);
    void reset() override;
    // `rope` is the {cos, sin} pair; empty for the token refiner.
    torch::Tensor forward(const torch::Tensor& x, const std::vector<torch::Tensor>& rope);

    nn::Linear qkv_proj{nullptr}, out_proj{nullptr};
    torch::Tensor q_norm_w, k_norm_w;
    int64_t hidden_, head_dim_;
    int     heads_;
    double  eps_;
};
TORCH_MODULE(H3Attention);

// SwiGLU: fc1 emits 2*ffn and is split into gate/value.
struct H3MLPImpl : torch::nn::Cloneable<H3MLPImpl> {
    H3MLPImpl(int64_t hidden, int64_t ffn);
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);

    nn::Linear fc1{nullptr}, fc2{nullptr};
    int64_t hidden_, ffn_;
};
TORCH_MODULE(H3MLP);

// adaLN modulation from the timestep curve. Emits `expand` parameters for each
// of `modalities` streams: [expand, modalities, hidden] per timestep row.
struct H3AdalnProjImpl : torch::nn::Cloneable<H3AdalnProjImpl> {
    H3AdalnProjImpl(int64_t t_dim, int64_t hidden, int expand, int modalities);
    void reset() override;
    // t_emb: [M, t_dim] -> vector of `expand` tensors, each [M, modalities, hidden]
    std::vector<torch::Tensor> forward(const torch::Tensor& t_emb);

    nn::Linear linear{nullptr};
    int64_t t_dim_, hidden_;
    int     expand_, modalities_;
};
TORCH_MODULE(H3AdalnProj);

// Token refiner block: pre-norm attention + MLP, NO adaLN (the text stream is
// not timestep-conditioned).
struct H3RefinerBlockImpl : torch::nn::Cloneable<H3RefinerBlockImpl> {
    H3RefinerBlockImpl(const MinimaxH3Config& cfg);
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);

    H3Attention attn{nullptr};
    H3MLP       mlp{nullptr};
    torch::Tensor norm1_w, norm2_w;
    MinimaxH3Config cfg_;
};
TORCH_MODULE(H3RefinerBlock);

struct H3DiTBlockImpl : torch::nn::Cloneable<H3DiTBlockImpl> {
    H3DiTBlockImpl(const MinimaxH3Config& cfg);
    void reset() override;
    // `mod_seg` maps each packed row to a modality index (0 text, 1 audio,
    // 2 video) AND to its timestep row; see MinimaxH3DiTImpl::ModSegments.
    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& t_emb,
                          const torch::Tensor& mod_row, const torch::Tensor& mod_kind,
                          const std::vector<torch::Tensor>& rope);

    H3Attention   attn{nullptr};
    H3MLP         mlp{nullptr};
    H3AdalnProj   adaln_proj{nullptr};
    torch::Tensor norm1_w, norm2_w;
    MinimaxH3Config cfg_;
};
TORCH_MODULE(H3DiTBlock);

class MinimaxH3DiTImpl : public torch::nn::Cloneable<MinimaxH3DiTImpl> {
public:
    explicit MinimaxH3DiTImpl(const MinimaxH3Config& cfg = {});
    void reset() override;

    // Read the config back off a checkpoint rather than trusting defaults: the
    // pruned/curve form differs from the reference defaults in time_embed_dim
    // (8, not 2688) and carries adaln_t_table instead of a time embedder.
    static MinimaxH3Config config_from_file(SafetensorsFile& f);

    void load(SafetensorsFile& f, torch::Device device, c10::ScalarType dtype);

    const MinimaxH3Config& config() const { return cfg_; }

    // One denoise step over the packed sequence.
    //   x_video : [Bv, video_patch_dim] patchified video rows
    //   x_audio : [Ba, audio_dim]       packed audio rows
    //   text    : [L, hidden]           refined text embeds (see refine_text)
    //   rope    : {cos, sin} for the whole pack
    //   sigma_v : the sampler's video sigma
    // Returns {video_velocity, audio_velocity}, audio already rescaled by
    // d(sigma_a)/d(sigma_v) so one integration serves both streams.
    std::pair<torch::Tensor, torch::Tensor>
    forward(const torch::Tensor& x_video, const torch::Tensor& x_audio,
            const torch::Tensor& text, const torch::Tensor& cond_rows,
            const std::vector<torch::Tensor>& rope,
            const torch::Tensor& mod_row, const torch::Tensor& mod_kind,
            int64_t video_start, int64_t audio_start, double sigma_v);

    // Qwen3-VL states [L, text_dim] -> refined [L, hidden].
    torch::Tensor refine_text(const torch::Tensor& text_states);

    // Timestep -> curve row, by interpolation into adaln_t_table.
    torch::Tensor t_embed(const torch::Tensor& t_norm);

    // Schedule mapping, exposed for the sampler.
    static double time_shift_sigma(double sigma, double from_shift, double to_shift);
    static double time_shift_slope(double sigma, double from_shift, double to_shift);

    nn::Linear video_patch_proj{nullptr}, audio_patch_proj{nullptr}, condition_proj{nullptr};
    torch::Tensor adaln_t_table;     // [grid, t_dim] fp32
    torch::Tensor rope_inv_freq;     // [16] fp32
    std::vector<H3RefinerBlock> refiner_;
    torch::Tensor refiner_final_norm_w;
    std::vector<H3DiTBlock> blocks_;
    // final layer
    torch::Tensor final_norm_w;
    H3AdalnProj  final_adaln{nullptr};
    nn::Linear   video_out{nullptr}, audio_out{nullptr};

private:
    MinimaxH3Config cfg_;
};
TORCH_MODULE(MinimaxH3DiT);

// Packed-sequence geometry for one shape. Built once per job and reused across
// steps: the rope table and modality maps depend only on shape, not timestep.
struct MinimaxH3Pack {
    int64_t text_len   = 0;
    int64_t cond_rows  = 0;
    int64_t audio_rows = 0;
    int64_t video_rows = 0;
    int64_t audio_start = 0, video_start = 0, total = 0;
    torch::Tensor position_ids;   // [S, 3] fp64 -> rope
    torch::Tensor mod_row;        // [S] int64, which timestep row each token uses
    torch::Tensor mod_kind;       // [S] int64, 0 text / 1 audio / 2 video

    static MinimaxH3Pack build(const MinimaxH3Config& cfg, int64_t text_len,
                               int64_t lat_t, int64_t lat_h, int64_t lat_w,
                               int64_t audio_t, int64_t keyframes,
                               torch::Device device);
};

// Rope tables from position ids, matching model.rope_freqs: [S,3] -> [S,96].
std::vector<torch::Tensor> minimax_h3_rope(const torch::Tensor& position_ids,
                                           const torch::Tensor& inv_freq,
                                           torch::Device dev, c10::ScalarType dt);

}  // namespace foxburrow
