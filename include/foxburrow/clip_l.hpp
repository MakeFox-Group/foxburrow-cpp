#pragma once

#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/safetensors.hpp"

#include <string_view>
#include <torch/torch.h>

namespace foxburrow {
class Weights;
class StreamedBlockSequence;

// HF-style CLIP-L text encoder (openai/clip-vit-large-patch14) AS SDXL READS IT.
// Hidden=768, heads=12, FFN=3072, vocab=49408, max_pos=77. Activation: QuickGELU.
// Pre-norm transformer with causal attention.
//
// CLIP-L has 12 layers and a final layer norm; SDXL reads the penultimate hidden
// state (diffusers StableDiffusionXLPipeline.encode_prompt: hidden_states[-2];
// ComfyUI SDXLClipL: layer_idx=-2), so its last layer and final norm never run.
// The module is built with only the layers read and returns the hidden state
// after them; the checkpoint loader routes only the keys read (clip_l_reads), so
// nothing unread is hashed, kept, baked, uploaded or planned. (Many SDXL
// checkpoints carry inf/NaN in layer 11 for exactly that reason.)
//
// Submodule structure mirrors the HF naming so state_dict load is a
// prefix-only lookup:
//   embeddings.token_embedding.weight
//   embeddings.position_embedding.weight
//   encoder.layers.{0..10}.self_attn.{q,k,v,out}_proj.{weight,bias}
//   encoder.layers.{0..10}.layer_norm{1,2}.{weight,bias}
//   encoder.layers.{0..10}.mlp.fc{1,2}.{weight,bias}

// The CLIP-L layers SDXL reads: all but the last of its 12.
inline constexpr int kClipLLayersRead = 11;

// Whether a CLIP-L key, in module form (the checkpoint's key after the
// "...transformer.text_model." prefix), is one SDXL reads: not
// final_layer_norm, not a layer at or past kClipLLayersRead.
bool clip_l_reads(std::string_view key);

// The same for a LoRA module stem in any of the spellings a LoRA names CLIP-L
// in (kohya "lora_te1_..." / "lora_te_...", diffusers "text_encoder.", ComfyUI
// "text_encoders.clip_l."): false for a module SDXL never reads (a layer past
// the penultimate, the final norm, the text projection), which a LoRA may carry
// and nothing could apply; true for anything else, CLIP-L or not.
bool clip_l_lora_stem_read(std::string_view stem);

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
                     int num_layers = kClipLLayersRead,
                     int vocab_size = 49408,
                     int max_pos    = 77);

    // input_ids: [B, T] int64. Returns the hidden state after the module's
    // layers: CLIP-L's penultimate hidden state, SDXL's text condition, with no
    // final norm.
    //
    // `keep` / `replace`: a textual-inversion embedding's vectors in place of
    // some token embeddings, as embedding * keep + replace (keep [B, T, 1],
    // replace [B, T, hidden], both in the embedding's dtype). Undefined, as
    // for nearly every prompt, leaves the token embeddings alone.
    torch::Tensor forward(const torch::Tensor& input_ids,
                          const torch::Tensor& keep = {}, const torch::Tensor& replace = {});

    CLIPLEmbeddings embeddings{nullptr};
    CLIPLEncoderInner encoder{nullptr};

    int num_layers_;
    int max_pos_;
};
TORCH_MODULE(CLIPLEncoder);

}  // namespace foxburrow
