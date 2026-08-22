#pragma once

// Llama 3.1 8B Instruct — decoder-only transformer. The LLM half of the
// LLaVA-based JoyCaption VLM.
//
// Architecture (matches HuggingFace's LlamaForCausalLM with rope_scaling="llama3"):
//   - 32 decoder layers
//   - hidden_size 4096, intermediate_size 14336
//   - 32 query heads, 8 KV heads (GQA, ratio 4)
//   - head_dim 128, rms_norm_eps 1e-5
//   - SwiGLU MLP: down(silu(gate(x)) * up(x))
//   - RoPE with theta=500000, llama3 scaling (factor=8, high=4, low=1,
//     orig_max=8192) — extends context past 8K
//   - Separate lm_head (tie_word_embeddings=false), vocab=128256
//
// All linear layers (q/k/v/o, gate/up/down, lm_head) are NF4-quantized
// (bitsandbytes double-quant, blocksize 64/256). Embeddings and norms are
// bf16. Biases throughout are absent (attention_bias=false, mlp_bias=false).
//
// KV cache: one slot per layer, pre-allocated to max_kv_seq. Caller drives
// position offsets and the prefill/decode boundary.

#include "foxburrow/nf4.hpp"
#include "foxburrow/safetensors.hpp"

#include <mutex>
#include <torch/torch.h>

#include <memory>
#include <vector>

namespace foxburrow {

struct Llama3Config {
    int64_t vocab_size              = 128256;
    int     hidden_size             = 4096;
    int     intermediate_size       = 14336;
    int     num_layers              = 32;
    int     num_heads               = 32;
    int     num_kv_heads            = 8;
    int     head_dim                = 128;
    double  rms_norm_eps            = 1e-5;
    double  rope_theta              = 500000.0;
    int     original_max_position   = 8192;
    double  rope_factor             = 8.0;
    double  rope_high_freq_factor   = 4.0;
    double  rope_low_freq_factor    = 1.0;
    int     max_position_embeddings = 131072;
};

// One layer's KV cache. Pre-allocated; `seen` tracks how many positions
// have been written. K/V layout: [B=1, num_kv_heads, max_T, head_dim].
struct LlamaKVCacheLayer {
    torch::Tensor k;
    torch::Tensor v;
    int64_t       seen = 0;
};

// RMSNorm with no bias. y = x * weight * rsqrt(mean(x^2) + eps).
class LlamaRMSNormImpl : public torch::nn::Module {
public:
    LlamaRMSNormImpl(int64_t dim, double eps);
    torch::Tensor forward(const torch::Tensor& x);
    torch::Tensor weight;
    double eps_;
};
TORCH_MODULE(LlamaRMSNorm);

// Self-attention with GQA + llama3-scaled RoPE on Q/K.
class Llama3AttentionImpl : public torch::nn::Module {
public:
    Llama3AttentionImpl(const Llama3Config& cfg);

    // x:    [B, T, hidden]
    // cos/sin: [T_abs, head_dim] precomputed RoPE tables (caller slices to
    //          [pos_offset .. pos_offset+T])
    // cache: optional; if provided, K/V are appended in-place.
    // attn_mask: optional 4D mask broadcast-compatible with SDPA. Pass an
    //            undefined tensor for causal-by-default (SDPA picks).
    torch::Tensor forward(const torch::Tensor& x,
                          const torch::Tensor& cos,
                          const torch::Tensor& sin,
                          int64_t pos_offset,
                          LlamaKVCacheLayer* cache,
                          const torch::Tensor& attn_mask);

    // Graph-capturable single-token decode. Replaces host-side scalar
    // (pos_offset) with a device-side index tensor so the same kernel
    // arguments stay valid across CUDAGraph replays.
    //
    // x:           [1, 1, hidden]
    // cos/sin:     [max_pos, head_dim] precomputed full tables (no slicing)
    // pos_tensor:  [1] int64 device tensor — write/read offset
    // cache:       K/V are [1, num_kv_heads, max_seq, head_dim] (pre-alloc)
    // attn_mask:   [1, 1, 1, max_seq] bool, true at valid positions
    torch::Tensor forward_decode(const torch::Tensor& x,
                                 const torch::Tensor& cos,
                                 const torch::Tensor& sin,
                                 const torch::Tensor& pos_tensor,
                                 LlamaKVCacheLayer* cache,
                                 const torch::Tensor& attn_mask);

    void load_from(SafetensorsFile& f, const std::string& prefix,
                   torch::Device device);

    LinearNF4 q_proj{nullptr};
    LinearNF4 k_proj{nullptr};
    LinearNF4 v_proj{nullptr};
    LinearNF4 o_proj{nullptr};
    Llama3Config cfg_;
};
TORCH_MODULE(Llama3Attention);

class Llama3MLPImpl : public torch::nn::Module {
public:
    Llama3MLPImpl(const Llama3Config& cfg);
    torch::Tensor forward(const torch::Tensor& x);
    void load_from(SafetensorsFile& f, const std::string& prefix,
                   torch::Device device);

    LinearNF4 gate_proj{nullptr};
    LinearNF4 up_proj{nullptr};
    LinearNF4 down_proj{nullptr};
};
TORCH_MODULE(Llama3MLP);

class Llama3DecoderLayerImpl : public torch::nn::Module {
public:
    Llama3DecoderLayerImpl(const Llama3Config& cfg);
    torch::Tensor forward(const torch::Tensor& x,
                          const torch::Tensor& cos,
                          const torch::Tensor& sin,
                          int64_t pos_offset,
                          LlamaKVCacheLayer* cache,
                          const torch::Tensor& attn_mask);
    torch::Tensor forward_decode(const torch::Tensor& x,
                                 const torch::Tensor& cos,
                                 const torch::Tensor& sin,
                                 const torch::Tensor& pos_tensor,
                                 LlamaKVCacheLayer* cache,
                                 const torch::Tensor& attn_mask);
    void load_from(SafetensorsFile& f, const std::string& prefix,
                   torch::Device device);

    Llama3Attention self_attn{nullptr};
    Llama3MLP       mlp{nullptr};
    LlamaRMSNorm    input_layernorm{nullptr};
    LlamaRMSNorm    post_attention_layernorm{nullptr};
};
TORCH_MODULE(Llama3DecoderLayer);

// Holds the full LLM. The vision/projector code is separate — this module
// takes EMBEDDINGS as input (after vision splice) and returns logits.
class Llama3ModelImpl : public torch::nn::Module {
public:
    explicit Llama3ModelImpl(const Llama3Config& cfg);

    // Load all NF4 weights + bf16 embeddings/norms/lm_head from a sequence
    // of safetensors shards. Looks up keys with "language_model." prefix
    // (the LLaVA on-disk convention).
    //
    // Each shard pointer is used to query keys; the loader picks whichever
    // shard contains each key. Loading places weights on `device`.
    //
    // Throws on any missing key.
    void load_from(
        const std::vector<std::shared_ptr<SafetensorsFile>>& shards,
        torch::Device device);

    // Convert token IDs [B, T] → embeddings [B, T, hidden] using
    // embed_tokens lookup.
    torch::Tensor embed(const torch::Tensor& ids);

    // Forward.
    //   embeddings: [B, T, hidden] bf16 — already includes any vision splice
    //   pos_offset: starting position for RoPE (0 for prefill from scratch;
    //               KV cache length on subsequent decode steps)
    //   caches:     vector of size num_layers; modified in-place
    //   attn_mask:  optional 4D bool/float mask; undefined → SDPA-causal
    // Returns logits [B, T, vocab].
    torch::Tensor forward(const torch::Tensor& embeddings,
                          int64_t pos_offset,
                          std::vector<LlamaKVCacheLayer>& caches,
                          const torch::Tensor& attn_mask = {});

    // Graph-capturable single-token decode forward. Identical math to
    // forward(T=1) but every position-dependent op uses pos_tensor
    // (device-side index) instead of host scalars, so the captured
    // CUDAGraph stays valid across replays at different positions.
    //
    // embeddings: [1, 1, hidden]
    // pos_tensor: [1] int64 device tensor — current write/read offset
    // caches:     pre-allocated K/V cache (caller must reuse the same
    //             slab across the captured iteration and all replays)
    // attn_mask:  [1, 1, 1, max_seq] bool — true at valid positions; the
    //             caller updates this via a device-side compare against
    //             pos_tensor before each replay.
    torch::Tensor forward_decode(const torch::Tensor& embeddings,
                                 const torch::Tensor& pos_tensor,
                                 std::vector<LlamaKVCacheLayer>& caches,
                                 const torch::Tensor& attn_mask);

    // Full precomputed RoPE tables, exposed for the graph-capturable
    // decode path. cos/sin are [rope_built_for_, head_dim] bf16.
    const torch::Tensor& cos_table() const { return cos_cache_; }
    const torch::Tensor& sin_table() const { return sin_cache_; }

    // Ensure RoPE is built for at least `max_seq_len`. Call before capturing
    // a decode graph so the table never has to rebuild mid-replay.
    void ensure_rope(int64_t max_seq_len);

    // Allocate a fresh KV cache pre-sized to `max_seq_len`. Each layer's
    // K/V buffers are zero-initialized bf16, shape
    // [B, num_kv_heads, max_seq_len, head_dim].
    std::vector<LlamaKVCacheLayer> alloc_kv_cache(int64_t batch,
                                                  int64_t max_seq_len,
                                                  torch::Device device) const;

    const Llama3Config& config() const { return cfg_; }

    void precompute_rope_(int64_t max_seq_len, torch::Device device);

private:

    Llama3Config                          cfg_;
    torch::Tensor                         embed_tokens_;   // [vocab, hidden] bf16
    std::vector<Llama3DecoderLayer>       layers_;
    LlamaRMSNorm                          norm_{nullptr};
    torch::Tensor                         lm_head_;        // [vocab, hidden] bf16 (not NF4)
    torch::Tensor                         cos_cache_;      // [seq, head_dim] bf16
    torch::Tensor                         sin_cache_;
    int64_t                               rope_built_for_ = 0;
    // Stage epoch the RoPE cache was built in. Device tensors on a long-lived
    // module need this for the same reason quantize_dynamic's scratch does:
    // built inside a stage, reset with the band at the boundary, handle still
    // defined over reissued bytes. rope_built_for_ alone only ever grows, so
    // without this the cache is never rebuilt for an equal-or-shorter sequence
    // and one stale build persists for the module's life.
    std::uint64_t                         rope_epoch_ = 0;
    torch::Device                         device_{torch::kCPU};
    // Serializes forward()/forward_decode(): the shared RoPE cache is grown in-place
    // when a sequence exceeds rope_built_for_, which would otherwise race a concurrent
    // caption reading cos_cache_/sin_cache_. Uncontended when the instance is per-GPU.
    mutable std::mutex                    fwd_mu_;
};
TORCH_MODULE(Llama3Model);

}  // namespace foxburrow
