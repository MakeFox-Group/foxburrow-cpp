#pragma once

// Qwen2.5-VL — the LLM (Qwen2.5) half of the Qwen2.5-VL VLM, plus config for the
// vision tower (implemented in qwen25_vl_vision.*). The decoder is Llama-shaped
// (RMSNorm, SwiGLU, GQA, RoPE) with three Qwen differences:
//   1. q/k/v projections carry a BIAS (o_proj does not).
//   2. Weights are bf16 (NOT NF4 like JoyCaption's Llama) — 7B fits a 32 GB card.
//   3. RoPE is MULTIMODAL (M-RoPE): position is a 3-tuple (t, h, w). Text tokens
//      get (i,i,i); the image's vision tokens get their (t,h,w) grid index. The
//      head_dim/2 frequency pairs are partitioned into mrope_section = {16,24,24}
//      (t/h/w). Text-only prefill reduces exactly to standard 1-D RoPE.
//
// This module takes EMBEDDINGS (after the vision splice at the image_pad token)
// and 3-D position ids, and returns logits. Mirrors Llama3Model's KV-cache API.

#include "foxburrow/no_init_layers.hpp"   // foxburrow::nn::Linear (fp8-capable)
#include "foxburrow/safetensors.hpp"

#include <torch/torch.h>

#include <array>
#include <memory>
#include <vector>

namespace foxburrow {

// The decoder's projections use foxburrow::nn::Linear (not torch::nn::Linear):
// after loading the bf16 weight, quantize_to_fp8() drops each to E4M3 + a
// per-tensor scale (at::_scaled_mm GEMM), so the 7B decoder fits a 16 GB card.

struct Qwen25Config {
    int64_t vocab_size        = 152064;
    int     hidden_size       = 3584;
    int     intermediate_size = 18944;
    int     num_layers        = 28;
    int     num_heads         = 28;
    int     num_kv_heads      = 4;
    int     head_dim          = 128;
    double  rms_norm_eps      = 1e-6;
    double  rope_theta        = 1000000.0;
    // M-RoPE partition of the head_dim/2 (=64) frequency pairs across t/h/w.
    std::array<int, 3> mrope_section = {16, 24, 24};
    // Special token ids (from the tokenizer / config).
    int64_t image_token_id        = 151655;
    int64_t vision_start_token_id = 151652;
    int64_t vision_end_token_id   = 151653;
};

// Per-layer KV cache, [1, num_kv_heads, max_T, head_dim] bf16, `seen` written.
struct Qwen25KVCacheLayer {
    torch::Tensor k;
    torch::Tensor v;
    int64_t       seen = 0;
};

// RMSNorm, no bias: y = x * weight * rsqrt(mean(x^2) + eps).
class Qwen25RMSNormImpl : public torch::nn::Module {
public:
    Qwen25RMSNormImpl(int64_t dim, double eps);
    torch::Tensor forward(const torch::Tensor& x);
    torch::Tensor weight;
    double eps_;
};
TORCH_MODULE(Qwen25RMSNorm);

// Self-attention: GQA, q/k/v BIAS, M-RoPE on Q/K. cos/sin are precomputed
// [T, head_dim] tables that ALREADY encode the M-RoPE section interleave, so the
// attention itself applies them exactly like ordinary RoPE (the multimodality
// lives entirely in how the tables were built — see build_mrope_tables).
class Qwen25AttentionImpl : public torch::nn::Module {
public:
    Qwen25AttentionImpl(const Qwen25Config& cfg);
    torch::Tensor forward(const torch::Tensor& x,
                          const torch::Tensor& cos,   // [T, head_dim]
                          const torch::Tensor& sin,
                          int64_t pos_offset,
                          Qwen25KVCacheLayer* cache,
                          const torch::Tensor& attn_mask);
    void load_from(const std::vector<std::shared_ptr<SafetensorsFile>>& shards,
                   const std::string& prefix,
                   torch::Device device, c10::ScalarType dt);

    nn::Linear q_proj{nullptr}, k_proj{nullptr}, v_proj{nullptr}, o_proj{nullptr};
    Qwen25Config cfg_;
};
TORCH_MODULE(Qwen25Attention);

class Qwen25MLPImpl : public torch::nn::Module {
public:
    Qwen25MLPImpl(const Qwen25Config& cfg);
    torch::Tensor forward(const torch::Tensor& x);
    void load_from(const std::vector<std::shared_ptr<SafetensorsFile>>& shards,
                   const std::string& prefix,
                   torch::Device device, c10::ScalarType dt);
    nn::Linear gate_proj{nullptr}, up_proj{nullptr}, down_proj{nullptr};
};
TORCH_MODULE(Qwen25MLP);

class Qwen25LayerImpl : public torch::nn::Module {
public:
    Qwen25LayerImpl(const Qwen25Config& cfg);
    torch::Tensor forward(const torch::Tensor& x,
                          const torch::Tensor& cos, const torch::Tensor& sin,
                          int64_t pos_offset, Qwen25KVCacheLayer* cache,
                          const torch::Tensor& attn_mask);
    void load_from(const std::vector<std::shared_ptr<SafetensorsFile>>& shards,
                   const std::string& prefix,
                   torch::Device device, c10::ScalarType dt);
    Qwen25Attention self_attn{nullptr};
    Qwen25MLP       mlp{nullptr};
    Qwen25RMSNorm   input_layernorm{nullptr};
    Qwen25RMSNorm   post_attention_layernorm{nullptr};
};
TORCH_MODULE(Qwen25Layer);

class Qwen25ModelImpl : public torch::nn::Module {
public:
    explicit Qwen25ModelImpl(const Qwen25Config& cfg);

    // Load model.* + lm_head from the shards (keys as-is: "model.layers.N...").
    void load_from(const std::vector<std::shared_ptr<SafetensorsFile>>& shards,
                   torch::Device device, c10::ScalarType dt);

    torch::Tensor embed(const torch::Tensor& ids);   // [B,T] -> [B,T,hidden]

    // Build the M-RoPE cos/sin tables for a sequence given its 3-D position ids.
    //   position_ids: [3, T] int64 (t,h,w) — from get_rope_index()
    // Returns {cos, sin}, each [T, head_dim] in `dt`.
    std::pair<torch::Tensor, torch::Tensor>
    build_mrope_tables(const torch::Tensor& position_ids, torch::Device device,
                       c10::ScalarType dt) const;

    // Forward: embeddings [B,T,hidden] (post vision splice) + prebuilt cos/sin.
    // Returns logits [B,T,vocab].
    torch::Tensor forward(const torch::Tensor& embeddings,
                          const torch::Tensor& cos, const torch::Tensor& sin,
                          int64_t pos_offset,
                          std::vector<Qwen25KVCacheLayer>& caches,
                          const torch::Tensor& attn_mask = {});

    std::vector<Qwen25KVCacheLayer>
    alloc_kv_cache(int64_t batch, int64_t max_seq_len, torch::Device device,
                   c10::ScalarType dt) const;

    const Qwen25Config& config() const { return cfg_; }

private:
    Qwen25Config                   cfg_;
    torch::Tensor                  embed_tokens_;   // [vocab, hidden]
    std::vector<Qwen25Layer>       layers_;
    Qwen25RMSNorm                  norm_{nullptr};
    torch::Tensor                  lm_head_;        // [vocab, hidden]
    torch::Device                  device_{torch::kCPU};
};
TORCH_MODULE(Qwen25Model);

}  // namespace foxburrow
