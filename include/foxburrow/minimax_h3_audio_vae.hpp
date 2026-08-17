#pragma once

// MinimaxH3AudioVAE — decode half of H3's audio autoencoder.
//
// Reference: ~/dev/comfyui-ref/comfy/ldm/minimax/audio_vae.py (ComfyUI 563b98e).
// Verified against minimax_h3_audio_vae_fp32.safetensors (917 tensors, all F32):
//
//   dec_in_proj  Conv1d [2048, 32, 1]      32 latent channels -> 2048
//   decoder      BigVGAN: conv_pre [1024, 2048, 7], 7 upsample stages
//                (rates 5,5,2,2,2,2,2 = 800), 21 AMP blocks, conv_post [1, 8, 7]
//   latents_mean / latents_std  [32]
//
// 32 kHz, 800 samples per latent frame, so 40 latent frames per second — the
// rate MinimaxH3Geom::audio_latents() assumes.
//
// ONLY THE DECODER IS BUILT. t2va and fl2va GENERATE audio; the encoder exists
// for ref2va's reference soundtracks, which this engine does not accept.
//
// THE STEREO PAIR IS TWO MONO SIGNALS. Latents are [B, 32, 2, T] and the two
// stereo channels fold into the BATCH — the vocoder is mono and never sees them
// together. Decoding the stereo axis as if it were part of the feature layout
// produces a waveform of the right length that is not audio.
//
// WHAT MAKES THIS VOCODER UNUSUAL: every activation is ALIAS-FREE. A pointwise
// nonlinearity at 32 kHz would fold its own harmonics back into the audible
// band, so each one is wrapped in upsample x2 -> activate -> downsample x2 with
// kaiser-windowed sinc filters. Those filters are stored in the checkpoint
// rather than derived here, which is deliberate: a re-derived kaiser window that
// differs in the last bits is a slow-drifting mismatch nothing would flag.
//
// The activation itself is SnakeBeta, x + sin^2(alpha*x)/beta, with alpha and
// beta stored in LOG scale — they are exponentiated on use. Reading them as
// linear gives alpha near 1 instead of its true value and flattens the periodic
// inductive bias the vocoder is built around.

#include "foxburrow/weight_source.hpp"
#include "foxburrow/safetensors.hpp"

#include <torch/torch.h>

#include <cstdint>
#include <string>
#include <vector>

namespace foxburrow {

struct MinimaxH3AudioVaeConfig {
    int64_t latent_ch    = 32;      // vae_latent_channels
    int64_t latent_dim   = 2048;    // decoder input width
    int64_t decoder_dim  = 1024;    // upsample_initial_channel
    int64_t sample_rate  = 32000;
    std::vector<int64_t> upsample_rates        {5, 5, 2, 2, 2, 2, 2};
    std::vector<int64_t> upsample_kernel_sizes {9, 9, 4, 4, 4, 4, 4};
    std::vector<int64_t> resblock_kernels      {3, 7, 11};
    std::vector<std::vector<int64_t>> resblock_dilations {{1,3,5}, {1,3,5}, {1,3,5}};

    int64_t hop_length() const {
        int64_t h = 1;
        for (int64_t r : upsample_rates) h *= r;
        return h;
    }
    int64_t latents_per_second() const { return sample_rate / hop_length(); }
};

// Conv1d/ConvTranspose1d holding bare weight+bias, in the no-init idiom the rest
// of the tree uses: every value here comes from the checkpoint, so any
// initialisation is wasted work on a 900-tensor model.
struct H3Conv1dImpl : torch::nn::Cloneable<H3Conv1dImpl> {
    H3Conv1dImpl(int64_t in_ch, int64_t out_ch, int64_t kernel,
                 int64_t stride = 1, int64_t padding = 0, int64_t dilation = 1,
                 bool with_bias = true, bool transposed = false);
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);
    torch::Tensor weight, bias;
    int64_t in_ch_, out_ch_, kernel_, stride_, padding_, dilation_;
    bool with_bias_, transposed_;
};
TORCH_MODULE(H3Conv1d);

// x + sin^2(alpha*x)/beta, alpha/beta stored in LOG scale.
struct H3SnakeBetaImpl : torch::nn::Cloneable<H3SnakeBetaImpl> {
    explicit H3SnakeBetaImpl(int64_t channels);
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);
    torch::Tensor alpha, beta;
    int64_t channels_;
};
TORCH_MODULE(H3SnakeBeta);

// upsample x2 -> SnakeBeta -> downsample x2, both with checkpoint-stored
// kaiser-sinc filters. See the header note on why the filters are loaded.
struct H3Activation1dImpl : torch::nn::Cloneable<H3Activation1dImpl> {
    explicit H3Activation1dImpl(int64_t channels, int64_t kernel_size = 12,
                                int64_t ratio = 2);
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);
    H3SnakeBeta   act{nullptr};
    torch::Tensor up_filter, down_filter;   // [1, 1, kernel]
    int64_t channels_, kernel_, ratio_;
};
TORCH_MODULE(H3Activation1d);

// BigVGAN's residual unit: three dilated conv pairs, each preceded by its own
// alias-free activation.
struct H3AmpBlockImpl : torch::nn::Cloneable<H3AmpBlockImpl> {
    H3AmpBlockImpl(int64_t channels, int64_t kernel, std::vector<int64_t> dilations);
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);
    std::vector<H3Conv1d>      convs1_, convs2_;
    std::vector<H3Activation1d> acts_;
    int64_t channels_, kernel_;
    std::vector<int64_t> dilations_;
};
TORCH_MODULE(H3AmpBlock);

struct H3BigVGANImpl : torch::nn::Cloneable<H3BigVGANImpl> {
    explicit H3BigVGANImpl(const MinimaxH3AudioVaeConfig& cfg);
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);   // [N, latent_dim, T] -> [N, 1, L]
    H3Conv1d conv_pre{nullptr}, conv_post{nullptr};
    std::vector<H3Conv1d>   ups_;
    std::vector<H3AmpBlock> resblocks_;
    H3Activation1d activation_post{nullptr};
    MinimaxH3AudioVaeConfig cfg_;
};
TORCH_MODULE(H3BigVGAN);

class MinimaxH3AudioVAEImpl : public torch::nn::Cloneable<MinimaxH3AudioVAEImpl> {
public:
    explicit MinimaxH3AudioVAEImpl(const MinimaxH3AudioVaeConfig& cfg = {});
    void reset() override;

    // Both read through a WeightSource: the file on the cold load, the host
    // master on every re-materialise.
    static MinimaxH3AudioVaeConfig config_from_file(const WeightSource& f);
    static MinimaxH3AudioVaeConfig config_from_file(const SafetensorsFile& f) {
        return config_from_file(WeightSource(const_cast<SafetensorsFile&>(f)));
    }
    void load(const WeightSource& f, torch::Device device, c10::ScalarType dtype);

    // z: [B, 32, 2, T] NORMALISED latents -> stereo waveform [B, 2, L] in [-1, 1]
    // at 32 kHz.
    torch::Tensor decode(const torch::Tensor& z);

    const MinimaxH3AudioVaeConfig& config() const { return cfg_; }

    H3Conv1d  dec_in_proj{nullptr};
    H3BigVGAN decoder{nullptr};
    torch::Tensor latents_mean, latents_std;

private:
    MinimaxH3AudioVaeConfig cfg_;
};
TORCH_MODULE(MinimaxH3AudioVAE);

}  // namespace foxburrow
