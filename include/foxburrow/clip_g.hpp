#pragma once

#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/safetensors.hpp"

#include <torch/torch.h>

#include <array>
#include <utility>

namespace foxburrow {
class Weights;
class StreamedBlockSequence;

// OpenCLIP-G text encoder (CLIP-bigG-14-laion2B). Used as SDXL's second text encoder.
// Hidden=1280, layers=32, heads=20, FFN=5120, vocab=49408, max_pos=77.
// Activation: GELU (real one, not QuickGELU — OpenCLIP uses standard GELU).
// Pre-norm transformer with causal attention. Fused QKV projection.
//
// Submodule naming mirrors the OpenCLIP convention so safetensors load is
// a prefix-only lookup:
//   token_embedding.weight
//   positional_embedding                  (raw [max_pos, hidden] parameter)
//   text_projection                       (raw [hidden, hidden] parameter)
//   ln_final.{weight,bias}
//   transformer.resblocks.{0..31}.ln_{1,2}.{weight,bias}
//   transformer.resblocks.{0..31}.attn.in_proj_{weight,bias}
//   transformer.resblocks.{0..31}.attn.out_proj.{weight,bias}
//   transformer.resblocks.{0..31}.mlp.c_{fc,proj}.{weight,bias}

struct CLIPGAttentionImpl : torch::nn::Module {
    CLIPGAttentionImpl(int hidden_size, int num_heads);
    torch::Tensor forward(const torch::Tensor& x);

    // Fused QKV: in_proj_weight is [3H, H]; in_proj_bias is [3H].
    torch::Tensor in_proj_weight;
    torch::Tensor in_proj_bias;
    foxburrow::nn::Linear out_proj{nullptr};

    // At-output LoRA for the fused qkv (kohya te2 q/k/v_proj). Each record's
    // row_offset/row_size selects the q ([0:H]), k ([H:2H]) or v ([2H:3H]) slice
    // of the [.., 3H] qkv tensor. Folded in forward() exactly like LinearImpl.
    std::vector<foxburrow::nn::LinearImpl::LoraRec> qkv_loras;

    // Training adapters of the fused projection: q, k and v are three
    // adapters, and each finds itself in the step's AdapterScope by one of
    // these (the fused projection is not a module of its own to key by).
    struct AdapterTag {
        CLIPGAttentionImpl* owner = nullptr;
        int part = 0;                      // 0 q, 1 k, 2 v
    };
    std::array<AdapterTag, 3> adapter_tags{{{this, 0}, {this, 1}, {this, 2}}};

    int num_heads_;
    int head_dim_;
};
TORCH_MODULE(CLIPGAttention);

struct CLIPGMLPImpl : torch::nn::Module {
    CLIPGMLPImpl(int hidden_size, int ffn_size);
    torch::Tensor forward(const torch::Tensor& x);
    foxburrow::nn::Linear c_fc{nullptr};
    foxburrow::nn::Linear c_proj{nullptr};
};
TORCH_MODULE(CLIPGMLP);

struct CLIPGResBlockImpl : torch::nn::Module {
    CLIPGResBlockImpl(int hidden_size, int num_heads, int ffn_size);
    torch::Tensor forward(const torch::Tensor& x);
    CLIPGAttention attn{nullptr};
    foxburrow::nn::LayerNorm ln_1{nullptr};
    CLIPGMLP mlp{nullptr};
    foxburrow::nn::LayerNorm ln_2{nullptr};
};
TORCH_MODULE(CLIPGResBlock);

struct CLIPGTransformerImpl : torch::nn::Module {
    CLIPGTransformerImpl(int hidden_size, int num_heads, int ffn_size, int num_layers);
    torch::nn::ModuleList resblocks{nullptr};
};
TORCH_MODULE(CLIPGTransformer);

struct CLIPGEncoderImpl : torch::nn::Module {
    std::shared_ptr<const Weights> stream_host;
    std::string stream_tenant;
    std::shared_ptr<StreamedBlockSequence> stream_session;
    CLIPGEncoderImpl(int hidden_size = 1280,
                     int num_heads  = 20,
                     int ffn_size   = 5120,
                     int num_layers = 32,
                     int vocab_size = 49408,
                     int max_pos    = 77);

    // input_ids: [B, T] int64.
    // Returns a pair:
    //   .first  = sequence hidden state at `return_layer` (e.g. -2 penultimate for SDXL)
    //   .second = pooled feature (1280-d), from last layer + ln_final + select(EOS) + text_projection.
    //
    // `keep` / `replace`: a textual-inversion embedding's vectors in place of
    // some token embeddings, as in CLIPLEncoderImpl::forward.
    std::pair<torch::Tensor, torch::Tensor>
    forward(const torch::Tensor& input_ids, int return_layer = -2,
            const torch::Tensor& keep = {}, const torch::Tensor& replace = {});

    // The same for a training step: the EOS row is selected by `eos_mask`, a
    // one-hot [B, T, 1] in the activation dtype built on the host from the
    // token ids, with a multiply and a sum instead of an argmax and a gather,
    // so the selection is differentiable through stock operators a planning
    // replay can run. Resident encoder only.
    std::pair<torch::Tensor, torch::Tensor>
    forward_masked(const torch::Tensor& input_ids, const torch::Tensor& eos_mask, int return_layer = -2);

    foxburrow::nn::Embedding token_embedding{nullptr};
    torch::Tensor positional_embedding;   // [max_pos, hidden]
    CLIPGTransformer transformer{nullptr};
    foxburrow::nn::LayerNorm ln_final{nullptr};
    torch::Tensor text_projection;        // [hidden, hidden]

    int num_layers_;
    int hidden_size_;
    int max_pos_;
};
TORCH_MODULE(CLIPGEncoder);

// Build a fresh CLIP-G on `device`/`dtype`, load weights from `weights`.
CLIPGEncoder build_clip_g_from_safetensors(
    SafetensorsFile& weights,
    torch::Device device,
    c10::ScalarType dtype = c10::kHalf);

}  // namespace foxburrow
