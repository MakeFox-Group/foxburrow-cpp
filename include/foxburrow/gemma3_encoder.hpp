#pragma once

// Gemma 3 12B — the LTX-2.3 text encoder.
//
// Reference: ~/dev/comfyui-ref/comfy/text_encoders/llama.py
// (Gemma3_12B_Config, TransformerBlockGemma2, Llama2_).
//
// Config verified against gemma_3_12B_it_fp8_scaled.safetensors:
//   48 layers, hidden 3840, MLP inner 15360, 16 q heads / 8 kv heads,
//   head_dim 256 (so the q projection is [4096, 3840], WIDER than hidden),
//   vocab 262208, fp8 E4M3 + per-tensor F32 `.weight_scale`.
//
// FOUR THINGS THAT DIFFER FROM A LLAMA-SHAPED ENCODER — each of them silently
// produces plausible-but-wrong embeddings rather than an error:
//
// 1. EVERY RMSNorm uses (1 + weight), not weight. The checkpoint stores gains
//    centred on zero, so applying them directly scales activations to nearly
//    nothing.
//
// 2. The token embedding is multiplied by sqrt(hidden) = sqrt(3840) ~ 61.97.
//
// 3. Norm placement is Gemma-2 style, not pre-norm: the block is
//      x = x + post_attention_ln(attn(input_ln(x)))
//      x = x + post_ff_ln(mlp(pre_ff_ln(x)))
//    i.e. there is a normalisation on the way OUT of each branch as well as in.
//
// 4. Attention alternates. Five layers out of every six use a 1024-token
//    SLIDING window with RoPE theta 1e4; every sixth (index % 6 == 5) is full
//    causal with theta 1e6 and inv_freq divided by 8. Using one scheme
//    throughout still runs and still yields fluent-looking features.
//
// LTX consumes ALL 49 hidden states (the input to each of the 48 layers, plus
// the final normed output), not just the last one — see ltx_text.hpp.

#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/weight_source.hpp"

#include <torch/torch.h>

#include <cstdint>
#include <string>
#include <vector>

namespace foxburrow {

struct Gemma3Config {
    int64_t vocab       = 262208;
    int64_t hidden      = 3840;
    int64_t inter       = 15360;
    int     layers      = 48;
    int     heads       = 16;
    int     kv_heads    = 8;
    int64_t head_dim    = 256;
    double  eps         = 1e-6;
    // [global, local] — index 0 is used by the every-sixth full-attention
    // layer, index 1 by the sliding ones.
    double  rope_theta_global = 1000000.0;
    double  rope_theta_local  = 10000.0;
    double  rope_scale_global = 8.0;    // inv_freq /= 8 on the global layers
    double  rope_scale_local  = 1.0;
    int     sliding_window = 1024;
    int     sliding_period = 6;         // layer % 6 == 5 -> full attention
};

// RMSNorm with the (1 + w) gain convention and an fp32 reduction.
struct Gemma3NormImpl : torch::nn::Cloneable<Gemma3NormImpl> {
    Gemma3NormImpl(int64_t dim = 1, double eps = 1e-6) : dim_(dim), eps_(eps) { reset(); }
    void reset() override { weight = register_parameter("weight", torch::empty({dim_})); }
    torch::Tensor forward(const torch::Tensor& x);
    torch::Tensor weight;
    int64_t dim_;
    double  eps_;
};
TORCH_MODULE(Gemma3Norm);

struct Gemma3AttentionImpl : torch::nn::Module {
    Gemma3AttentionImpl(const Gemma3Config& cfg);
    // `mask` is the additive [1,1,T,T] attention bias for this layer's regime.
    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& cos,
                          const torch::Tensor& sin, const torch::Tensor& mask);

    nn::Linear q_proj{nullptr}, k_proj{nullptr}, v_proj{nullptr}, o_proj{nullptr};
    Gemma3Norm q_norm{nullptr}, k_norm{nullptr};
    Gemma3Config cfg_;
};
TORCH_MODULE(Gemma3Attention);

// GeGLU with the tanh-approximate GELU: down(gelu(gate(x)) * up(x)).
struct Gemma3MLPImpl : torch::nn::Module {
    Gemma3MLPImpl(const Gemma3Config& cfg);
    torch::Tensor forward(const torch::Tensor& x);
    nn::Linear gate_proj{nullptr}, up_proj{nullptr}, down_proj{nullptr};
};
TORCH_MODULE(Gemma3MLP);

struct Gemma3LayerImpl : torch::nn::Module {
    Gemma3LayerImpl(const Gemma3Config& cfg, int index);
    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& cos,
                          const torch::Tensor& sin, const torch::Tensor& mask);

    Gemma3Attention self_attn{nullptr};
    Gemma3MLP       mlp{nullptr};
    Gemma3Norm input_layernorm{nullptr}, post_attention_layernorm{nullptr};
    Gemma3Norm pre_feedforward_layernorm{nullptr}, post_feedforward_layernorm{nullptr};
    bool sliding_ = true;   // false on the every-sixth full-attention layer
};
TORCH_MODULE(Gemma3Layer);

class Gemma3EncoderImpl : public torch::nn::Module {
public:
    explicit Gemma3EncoderImpl(const Gemma3Config& cfg = {});

    // ids/mask: [B, T] int64. Returns [B, layers+1, T, hidden] — the input to
    // each layer followed by the final normed output. That is what LTX's
    // projection expects; returning only the last state is a different model.
    torch::Tensor encode_all_hidden(const torch::Tensor& ids, const torch::Tensor& mask,
                                    torch::Device device, c10::ScalarType dtype);

    // Reads through a WeightSource: the file on the cold load, the host
    // master on every re-materialise. Same code, either source.
    void load(const WeightSource& f, torch::Device device, c10::ScalarType dtype);
    static Gemma3Config config_from(const WeightSource& f);
    const Gemma3Config& config() const { return cfg_; }

private:
    Gemma3Config cfg_;
    // Held on the HOST, deliberately. It is 2.0 GiB in bf16 and every forward
    // touches at most 1024 of its 262208 rows, so residency would cost an
    // eighth of a 16 GiB card to accelerate a gather. The gathered rows move
    // to the device instead.
    torch::Tensor embed_tokens_cpu;
    Gemma3Norm norm{nullptr};
    std::vector<Gemma3Layer> layers_;

    // {cos, sin} for the global (index 0) and local (index 1) rope regimes.
    std::vector<torch::Tensor> build_rope(int64_t T, torch::Device dev,
                                          c10::ScalarType dt, bool global) const;
};
TORCH_MODULE(Gemma3Encoder);

}  // namespace foxburrow
