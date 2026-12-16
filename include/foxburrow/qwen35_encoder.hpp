#pragma once

// foxburrow::Qwen35TextEncoder — the language model of Qwen3.5 (hybrid Gated
// DeltaNet + gated full attention), as a diffusion text encoder: prefill only,
// last hidden state through the final norm. MOSS-Image's conditioning.
//
// Module names are the checkpoint's under "model.language_model.":
//   layers.N.input_layernorm / post_attention_layernorm    (RMSNorm, (1 + w))
//   layers.N.mlp.{gate,up,down}_proj                       (SwiGLU)
//   layers.N.linear_attn.{in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,out_proj,
//                         conv1d.weight,A_log,dt_bias,norm.weight}   (3 of every 4)
//   layers.N.self_attn.{q_proj,k_proj,v_proj,o_proj,q_norm,k_norm}   (every 4th)
//   norm
//
// The token embedding is NOT a device tensor: it is 248320 x 4096 (2 GiB as
// bf16, 1 GiB as INT8), and a prompt reads a few hundred rows of it. The rows a
// prompt needs are gathered from the host master and uploaded; INT8 rows are
// ConvRot-rotated, so they are dequantised (rotated back) on the card. The LM
// head, the MTP head and the vision tower are never loaded.

#include "foxburrow/plan_dim.hpp"
#include "foxburrow/no_init_layers.hpp"

#include <torch/torch.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace foxburrow {

class Weights;

inline constexpr const char* kQwen35Prefix = "model.language_model.";

struct Qwen35Config {
    int64_t hidden = 4096, intermediate = 12288, layers = 32;
    int64_t heads = 16, kv_heads = 4, head_dim = 256, rotary = 64;
    double rope_theta = 10000000.0;
    int64_t linear_key_heads = 16, linear_value_heads = 32, linear_head = 128, conv_width = 4;
    int64_t full_interval = 4;
    double eps = 1e-6;
    int64_t vocabulary = 248320;
    // Linear representation: "I8" (INT8 ConvRot), "W4A8" or a float spelling.
    std::string representation = "BF16";
    bool full_attention(int64_t layer) const { return (layer + 1) % full_interval == 0; }
    int64_t conv_channels() const { return 2 * linear_key_heads * linear_head + linear_value_heads * linear_head; }
    // From a checkpoint's (or master's) names and dtypes. `dtype_of` returns
    // the safetensors spelling of a tensor, empty when absent.
    static Qwen35Config from_names(const std::vector<std::string>& names,
                                   const std::function<std::string(const std::string&)>& dtype_of);
};

struct Qwen35NormImpl : torch::nn::Module {
    explicit Qwen35NormImpl(int64_t dim);
    torch::Tensor weight;
};
TORCH_MODULE(Qwen35Norm);

// conv1d.weight [channels, 1, width]: a module so the master key reads as the file's.
struct Qwen35ConvImpl : torch::nn::Module {
    Qwen35ConvImpl(int64_t channels, int64_t width);
    torch::Tensor weight;
};
TORCH_MODULE(Qwen35Conv);

struct Qwen35DeltaNetImpl : torch::nn::Module {
    explicit Qwen35DeltaNetImpl(const Qwen35Config& config);
    nn::Linear in_proj_qkv{nullptr}, in_proj_z{nullptr}, in_proj_a{nullptr}, in_proj_b{nullptr}, out_proj{nullptr};
    Qwen35Conv conv1d{nullptr};
    torch::Tensor A_log, dt_bias;
    Qwen35Norm norm{nullptr};
};
TORCH_MODULE(Qwen35DeltaNet);

struct Qwen35AttentionImpl : torch::nn::Module {
    explicit Qwen35AttentionImpl(const Qwen35Config& config);
    nn::Linear q_proj{nullptr}, k_proj{nullptr}, v_proj{nullptr}, o_proj{nullptr};
    Qwen35Norm q_norm{nullptr}, k_norm{nullptr};
};
TORCH_MODULE(Qwen35Attention);

struct Qwen35MlpImpl : torch::nn::Module {
    explicit Qwen35MlpImpl(const Qwen35Config& config);
    nn::Linear gate_proj{nullptr}, up_proj{nullptr}, down_proj{nullptr};
};
TORCH_MODULE(Qwen35Mlp);

struct Qwen35LayerImpl : torch::nn::Module {
    Qwen35LayerImpl(const Qwen35Config& config, int64_t index);
    bool full = false;
    Qwen35DeltaNet linear_attn{nullptr};
    Qwen35Attention self_attn{nullptr};
    Qwen35Mlp mlp{nullptr};
    Qwen35Norm input_layernorm{nullptr}, post_attention_layernorm{nullptr};
};
TORCH_MODULE(Qwen35Layer);

struct Qwen35TextEncoderImpl : torch::nn::Module {
    // Empty: the component store default-constructs a holder its loader replaces.
    Qwen35TextEncoderImpl() = default;
    explicit Qwen35TextEncoderImpl(Qwen35Config config);

    // Registers each linear's quantised buffers (shape-only) for a restore by
    // name. Construction scope only.
    void prepare_quantized_shell();
    // Every linear of the decoder, by module name (for representation checks).
    std::vector<std::pair<std::string, nn::LinearImpl*>> named_linears();

    // The host master the embedding rows are read from (the prepared master's
    // "embed_tokens.*" entries). Retained for the module's life.
    void set_embedding_source(std::shared_ptr<const Weights> host);

    // [1, T, hidden] in the model dtype: the last layer through the final norm.
    // `tokens` is ids.size() (a plan's trace: the prompt's length as a formula;
    // the ids themselves are read off Meta only).
    torch::Tensor encode(const std::vector<int64_t>& ids, const plan::Dim& tokens, torch::Device device,
                         c10::ScalarType dtype);

    Qwen35Config config;
    torch::nn::ModuleList layers{nullptr};
    Qwen35Norm norm{nullptr};

private:
    torch::Tensor embed(const std::vector<int64_t>& ids, const plan::Dim& tokens, torch::Device device,
                        c10::ScalarType dtype) const;
    std::shared_ptr<const Weights> embedding_;
};
TORCH_MODULE(Qwen35TextEncoder);

// The MOSS-Image prompt template: Qwen3.5's chat template, one user turn,
// generation prompt, thinking enabled (an open <think> block).
std::string moss_prompt_template(const std::string& prompt);

}  // namespace foxburrow
