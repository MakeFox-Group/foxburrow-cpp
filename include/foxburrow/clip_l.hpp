#pragma once

#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/safetensors.hpp"

#include <torch/torch.h>

namespace foxburrow {
class Weights;
class StreamedBlockSequence;

// HF-style CLIP-L text encoder (openai/clip-vit-large-patch14).
// Hidden=768, layers=12, heads=12, FFN=3072, vocab=49408, max_pos=77.
// Activation: QuickGELU. Pre-norm transformer with causal attention.
//
// Submodule structure mirrors the HF naming so state_dict load is a
// prefix-only lookup:
//   embeddings.token_embedding.weight
//   embeddings.position_embedding.weight
//   encoder.layers.{0..11}.self_attn.{q,k,v,out}_proj.{weight,bias}
//   encoder.layers.{0..11}.layer_norm{1,2}.{weight,bias}
//   encoder.layers.{0..11}.mlp.fc{1,2}.{weight,bias}
//   final_layer_norm.{weight,bias}

struct CLIPLEmbeddingsImpl : torch::nn::Module {
    CLIPLEmbeddingsImpl();
    foxburrow::nn::Embedding token_embedding{nullptr};
    foxburrow::nn::Embedding position_embedding{nullptr};
};
TORCH_MODULE(CLIPLEmbeddings);

struct CLIPLSelfAttnImpl : torch::nn::Module {
    CLIPLSelfAttnImpl(int hidden_size, int num_heads);
    torch::Tensor forward(const torch::Tensor& x);
    foxburrow::nn::Linear q_proj{nullptr};
    foxburrow::nn::Linear k_proj{nullptr};
    foxburrow::nn::Linear v_proj{nullptr};
    foxburrow::nn::Linear out_proj{nullptr};
    int num_heads_;
    int head_dim_;
};
TORCH_MODULE(CLIPLSelfAttn);

struct CLIPLMLPImpl : torch::nn::Module {
    CLIPLMLPImpl(int hidden_size, int ffn_size);
    torch::Tensor forward(const torch::Tensor& x);
    foxburrow::nn::Linear fc1{nullptr};
    foxburrow::nn::Linear fc2{nullptr};
};
TORCH_MODULE(CLIPLMLP);

struct CLIPLEncoderLayerImpl : torch::nn::Module {
    CLIPLEncoderLayerImpl(int hidden_size, int num_heads, int ffn_size);
    torch::Tensor forward(const torch::Tensor& x);
    CLIPLSelfAttn self_attn{nullptr};
    foxburrow::nn::LayerNorm layer_norm1{nullptr};
    CLIPLMLP mlp{nullptr};
    foxburrow::nn::LayerNorm layer_norm2{nullptr};
};
TORCH_MODULE(CLIPLEncoderLayer);

struct CLIPLEncoderInnerImpl : torch::nn::Module {
    CLIPLEncoderInnerImpl(int hidden_size, int num_heads, int ffn_size, int num_layers);
    torch::nn::ModuleList layers{nullptr};
};
TORCH_MODULE(CLIPLEncoderInner);

struct CLIPLEncoderImpl : torch::nn::Module {
    std::shared_ptr<const Weights> stream_host;
    std::string stream_tenant;
    std::shared_ptr<StreamedBlockSequence> stream_session;
    CLIPLEncoderImpl(int hidden_size = 768,
                     int num_heads  = 12,
                     int ffn_size   = 3072,
                     int num_layers = 12,
                     int vocab_size = 49408,
                     int max_pos    = 77);

    // input_ids: [B, T] int64.
    // return_layer:
    //   -1 → last hidden state (with final_layer_norm applied)
    //   -2 → penultimate hidden state (SDXL default, no final_layer_norm)
    //
    // `keep` / `replace`: a textual-inversion embedding's vectors in place of
    // some token embeddings, as embedding * keep + replace (keep [B, T, 1],
    // replace [B, T, hidden], both in the embedding's dtype). Undefined, as
    // for nearly every prompt, leaves the token embeddings alone.
    torch::Tensor forward(const torch::Tensor& input_ids, int return_layer = -2,
                          const torch::Tensor& keep = {}, const torch::Tensor& replace = {});

    CLIPLEmbeddings embeddings{nullptr};
    CLIPLEncoderInner encoder{nullptr};
    foxburrow::nn::LayerNorm final_layer_norm{nullptr};

    int num_layers_;
    int max_pos_;
};
TORCH_MODULE(CLIPLEncoder);

// Convenience: build a fresh CLIP-L encoder on the given device with the given
// inference dtype, load weights from `weights` under the SDXL prefix, and
// return the ready-to-use module.
CLIPLEncoder build_clip_l_from_safetensors(
    SafetensorsFile& weights,
    torch::Device device,
    c10::ScalarType dtype = c10::kHalf);

}  // namespace foxburrow
