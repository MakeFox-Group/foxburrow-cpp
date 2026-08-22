#include "foxburrow/llama3.hpp"

#include "foxburrow/cuda_arena.hpp"   // LifetimeScope -- weights are not Transient

#include <ATen/cuda/CUDAContext.h>
#include <spdlog/spdlog.h>

#include <cmath>
#include <stdexcept>

namespace foxburrow {

// ---------------------------------------------------------------------------
// LlamaRMSNorm
// ---------------------------------------------------------------------------

LlamaRMSNormImpl::LlamaRMSNormImpl(int64_t dim, double eps) : eps_(eps) {
    weight = register_parameter("weight", torch::empty({dim}));
}

torch::Tensor LlamaRMSNormImpl::forward(const torch::Tensor& x) {
    auto orig_dtype = x.scalar_type();
    auto x32 = x.to(at::kFloat);
    auto rms = torch::rsqrt(x32.pow(2).mean(-1, /*keepdim=*/true) + eps_);
    return (x32 * rms).to(orig_dtype) * weight;
}

// ---------------------------------------------------------------------------
// RoPE helpers
// ---------------------------------------------------------------------------

namespace {

// rotate_half(x) = cat([-x_b, x_a], -1) where (x_a, x_b) = x.chunk(2, -1)
torch::Tensor apply_rope(const torch::Tensor& x,
                         const torch::Tensor& cos,    // [T, D]
                         const torch::Tensor& sin)
{
    // x: [B, H, T, D]
    auto cos_b = cos.unsqueeze(0).unsqueeze(0);  // [1, 1, T, D]
    auto sin_b = sin.unsqueeze(0).unsqueeze(0);
    const auto D = x.size(-1);
    auto x_a = x.slice(-1, 0, D / 2);
    auto x_b = x.slice(-1, D / 2, D);
    auto rotated = torch::cat({-x_b, x_a}, /*dim=*/-1);
    return x * cos_b + rotated * sin_b;
}

}  // namespace

// ---------------------------------------------------------------------------
// Llama3Attention
// ---------------------------------------------------------------------------

Llama3AttentionImpl::Llama3AttentionImpl(const Llama3Config& cfg) : cfg_(cfg) {
    const int q_out  = cfg_.num_heads    * cfg_.head_dim;
    const int kv_out = cfg_.num_kv_heads * cfg_.head_dim;
    // NF4 modules — shape set during load_from when we read quant_state.
    q_proj = register_module("q_proj",
        LinearNF4(NF4QuantState{ {q_out,  cfg_.hidden_size}, 64, 256, 0.0 }, 0));
    k_proj = register_module("k_proj",
        LinearNF4(NF4QuantState{ {kv_out, cfg_.hidden_size}, 64, 256, 0.0 }, 0));
    v_proj = register_module("v_proj",
        LinearNF4(NF4QuantState{ {kv_out, cfg_.hidden_size}, 64, 256, 0.0 }, 0));
    o_proj = register_module("o_proj",
        LinearNF4(NF4QuantState{ {cfg_.hidden_size, q_out}, 64, 256, 0.0 }, 0));
}

void Llama3AttentionImpl::load_from(SafetensorsFile& f,
                                    const std::string& prefix,
                                    torch::Device device)
{
    q_proj->load_from(f, prefix + "q_proj.weight", device);
    k_proj->load_from(f, prefix + "k_proj.weight", device);
    v_proj->load_from(f, prefix + "v_proj.weight", device);
    o_proj->load_from(f, prefix + "o_proj.weight", device);
}

torch::Tensor Llama3AttentionImpl::forward(const torch::Tensor& x,
                                           const torch::Tensor& cos,
                                           const torch::Tensor& sin,
                                           int64_t pos_offset,
                                           LlamaKVCacheLayer* cache,
                                           const torch::Tensor& attn_mask)
{
    const auto B = x.size(0);
    const auto T = x.size(1);

    // Project to Q/K/V (NF4 → bf16 matmul).
    auto q = q_proj->forward(x).view({B, T, cfg_.num_heads,    cfg_.head_dim});
    auto k = k_proj->forward(x).view({B, T, cfg_.num_kv_heads, cfg_.head_dim});
    auto v = v_proj->forward(x).view({B, T, cfg_.num_kv_heads, cfg_.head_dim});

    // [B, T, H, D] → [B, H, T, D]
    q = q.transpose(1, 2);
    k = k.transpose(1, 2);
    v = v.transpose(1, 2);

    // RoPE — slice cos/sin to this segment's absolute positions.
    auto cos_seg = cos.slice(0, pos_offset, pos_offset + T);
    auto sin_seg = sin.slice(0, pos_offset, pos_offset + T);
    q = apply_rope(q, cos_seg, sin_seg);
    k = apply_rope(k, cos_seg, sin_seg);

    // KV cache: write new K/V into the slot, then attend over [0..seen+T).
    torch::Tensor full_k, full_v;
    if (cache) {
        // In-place write: cache.k[:, :, seen:seen+T, :] = k
        cache->k.slice(2, cache->seen, cache->seen + T).copy_(k);
        cache->v.slice(2, cache->seen, cache->seen + T).copy_(v);
        cache->seen += T;
        full_k = cache->k.slice(2, 0, cache->seen);
        full_v = cache->v.slice(2, 0, cache->seen);
    } else {
        full_k = k;
        full_v = v;
    }

    // GQA: pass mismatched head counts directly to SDPA (enable_gqa=true).
    // Avoids the per-step repeat_interleave that materialized a 4× larger
    // KV slab and tripped the caching allocator on every decode token.
    const bool gqa = (cfg_.num_heads != cfg_.num_kv_heads);

    // SDPA. For pure prefill (T > 1, fresh cache) we want causal masking.
    // For decode (T == 1) we attend over all cached positions, no mask needed.
    torch::Tensor out;
    if (attn_mask.defined()) {
        out = at::scaled_dot_product_attention(
            q, full_k, full_v, attn_mask, /*dropout_p=*/0.0,
            /*is_causal=*/false, /*scale=*/c10::nullopt, /*enable_gqa=*/gqa);
    } else if (T > 1 && (!cache || cache->seen == T)) {
        out = at::scaled_dot_product_attention(
            q, full_k, full_v, /*attn_mask=*/{}, 0.0,
            /*is_causal=*/true, c10::nullopt, gqa);
    } else {
        out = at::scaled_dot_product_attention(
            q, full_k, full_v, /*attn_mask=*/{}, 0.0,
            /*is_causal=*/false, c10::nullopt, gqa);
    }

    out = out.transpose(1, 2).contiguous().view({B, T, cfg_.num_heads * cfg_.head_dim});
    return o_proj->forward(out);
}

// Graph-capturable T=1 decode. Every position-dependent op uses pos_tensor
// (a 0-D/1-D int64 device tensor) instead of a host-side scalar, so kernel
// argument pointers stay valid across CUDAGraph replays.
torch::Tensor Llama3AttentionImpl::forward_decode(
    const torch::Tensor& x,
    const torch::Tensor& cos_full,        // [max_pos, head_dim]
    const torch::Tensor& sin_full,
    const torch::Tensor& pos_tensor,      // [1] int64
    LlamaKVCacheLayer* cache,
    const torch::Tensor& attn_mask)
{
    // x: [1, 1, hidden]
    auto q = q_proj->forward(x).view({1, 1, cfg_.num_heads,    cfg_.head_dim});
    auto k = k_proj->forward(x).view({1, 1, cfg_.num_kv_heads, cfg_.head_dim});
    auto v = v_proj->forward(x).view({1, 1, cfg_.num_kv_heads, cfg_.head_dim});

    // [B, T, H, D] → [B, H, T, D]
    q = q.transpose(1, 2);
    k = k.transpose(1, 2);
    v = v.transpose(1, 2);

    // RoPE: index_select cos/sin at pos_tensor → [1, head_dim].
    auto cos_seg = cos_full.index_select(0, pos_tensor);
    auto sin_seg = sin_full.index_select(0, pos_tensor);
    q = apply_rope(q, cos_seg, sin_seg);
    k = apply_rope(k, cos_seg, sin_seg);

    // Scatter k, v into the pre-allocated cache slab at pos_tensor along
    // the time dim. Pointers are stable across replays; values change.
    cache->k.index_copy_(2, pos_tensor, k);
    cache->v.index_copy_(2, pos_tensor, v);

    // Attention over the full cache slab; attn_mask gates valid positions.
    const bool gqa = (cfg_.num_heads != cfg_.num_kv_heads);
    auto out = at::scaled_dot_product_attention(
        q, cache->k, cache->v, attn_mask, /*dropout_p=*/0.0,
        /*is_causal=*/false, /*scale=*/c10::nullopt, /*enable_gqa=*/gqa);

    out = out.transpose(1, 2).contiguous().view({1, 1, cfg_.num_heads * cfg_.head_dim});
    return o_proj->forward(out);
}

// ---------------------------------------------------------------------------
// Llama3MLP
// ---------------------------------------------------------------------------

Llama3MLPImpl::Llama3MLPImpl(const Llama3Config& cfg) {
    gate_proj = register_module("gate_proj",
        LinearNF4(NF4QuantState{ {cfg.intermediate_size, cfg.hidden_size}, 64, 256, 0.0 }, 0));
    up_proj = register_module("up_proj",
        LinearNF4(NF4QuantState{ {cfg.intermediate_size, cfg.hidden_size}, 64, 256, 0.0 }, 0));
    down_proj = register_module("down_proj",
        LinearNF4(NF4QuantState{ {cfg.hidden_size, cfg.intermediate_size}, 64, 256, 0.0 }, 0));
}

void Llama3MLPImpl::load_from(SafetensorsFile& f,
                              const std::string& prefix,
                              torch::Device device)
{
    gate_proj->load_from(f, prefix + "gate_proj.weight", device);
    up_proj  ->load_from(f, prefix + "up_proj.weight",   device);
    down_proj->load_from(f, prefix + "down_proj.weight", device);
}

torch::Tensor Llama3MLPImpl::forward(const torch::Tensor& x) {
    auto g = torch::silu(gate_proj->forward(x));
    auto u = up_proj->forward(x);
    return down_proj->forward(g * u);
}

// ---------------------------------------------------------------------------
// Llama3DecoderLayer
// ---------------------------------------------------------------------------

Llama3DecoderLayerImpl::Llama3DecoderLayerImpl(const Llama3Config& cfg) {
    self_attn = register_module("self_attn", Llama3Attention(cfg));
    mlp       = register_module("mlp",       Llama3MLP(cfg));
    input_layernorm = register_module("input_layernorm",
        LlamaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps));
    post_attention_layernorm = register_module("post_attention_layernorm",
        LlamaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps));
}

void Llama3DecoderLayerImpl::load_from(SafetensorsFile& f,
                                       const std::string& prefix,
                                       torch::Device device)
{
    self_attn->load_from(f, prefix + "self_attn.", device);
    mlp      ->load_from(f, prefix + "mlp.",       device);

    // RMSNorm weights are bf16 (or whatever dtype on disk) — direct copy.
    auto load_norm = [&](LlamaRMSNorm& norm, const std::string& key) {
        auto entry = f.get(key);
        if (!entry) throw std::runtime_error("Llama3DecoderLayer: missing key " + key);
        auto cpu = f.materialize(key);
        auto dst = cpu.to(device).contiguous();
        norm->weight.set_data(dst);
    };
    load_norm(input_layernorm,          prefix + "input_layernorm.weight");
    load_norm(post_attention_layernorm, prefix + "post_attention_layernorm.weight");
}

torch::Tensor Llama3DecoderLayerImpl::forward(const torch::Tensor& x,
                                              const torch::Tensor& cos,
                                              const torch::Tensor& sin,
                                              int64_t pos_offset,
                                              LlamaKVCacheLayer* cache,
                                              const torch::Tensor& attn_mask)
{
    auto h = x + self_attn->forward(input_layernorm->forward(x),
                                    cos, sin, pos_offset, cache, attn_mask);
    h = h + mlp->forward(post_attention_layernorm->forward(h));
    return h;
}

torch::Tensor Llama3DecoderLayerImpl::forward_decode(
    const torch::Tensor& x,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    const torch::Tensor& pos_tensor,
    LlamaKVCacheLayer* cache,
    const torch::Tensor& attn_mask)
{
    auto h = x + self_attn->forward_decode(input_layernorm->forward(x),
                                           cos, sin, pos_tensor,
                                           cache, attn_mask);
    h = h + mlp->forward(post_attention_layernorm->forward(h));
    return h;
}

// ---------------------------------------------------------------------------
// Llama3Model
// ---------------------------------------------------------------------------

Llama3ModelImpl::Llama3ModelImpl(const Llama3Config& cfg) : cfg_(cfg) {
    embed_tokens_ = register_parameter("embed_tokens_weight",
        torch::empty({cfg_.vocab_size, cfg_.hidden_size}), /*requires_grad=*/false);

    for (int i = 0; i < cfg_.num_layers; ++i) {
        auto layer = Llama3DecoderLayer(cfg_);
        register_module("layer_" + std::to_string(i), layer);
        layers_.push_back(layer);
    }

    norm_ = register_module("norm", LlamaRMSNorm(cfg_.hidden_size, cfg_.rms_norm_eps));

    // lm_head is bf16 (not NF4 in JoyCaption's safetensors).
    lm_head_ = register_parameter("lm_head_weight",
        torch::empty({cfg_.vocab_size, cfg_.hidden_size}), /*requires_grad=*/false);
}

namespace {

// Look up a key by trying multiple prefix candidates (shard-aware).
torch::Tensor find_and_load(
    const std::vector<std::shared_ptr<SafetensorsFile>>& shards,
    const std::string& key,
    torch::Device device,
    bool required = true)
{
    for (auto& s : shards) {
        auto e = s->get(key);
        if (e) {
            auto cpu = s->materialize(key);
            return cpu.to(device).contiguous();
        }
    }
    if (required) {
        throw std::runtime_error("Llama3 load: key not found across any shard: " + key);
    }
    return {};
}

// Find which shard owns a key (for NF4 loaders that need a SafetensorsFile&).
SafetensorsFile* find_shard_for(
    const std::vector<std::shared_ptr<SafetensorsFile>>& shards,
    const std::string& any_key_under_prefix)
{
    for (auto& s : shards) {
        if (s->get(any_key_under_prefix)) return s.get();
    }
    return nullptr;
}

}  // namespace

void Llama3ModelImpl::precompute_rope_(int64_t max_seq_len, torch::Device device) {
    torch::NoGradGuard ng;
    const int D = cfg_.head_dim;

    // Standard inv_freq.
    auto inv_freq = torch::arange(0, D, 2,
        torch::TensorOptions().dtype(at::kFloat).device(device))
                        .div(static_cast<float>(D));
    inv_freq = torch::pow(static_cast<float>(cfg_.rope_theta), -inv_freq);

    // Llama 3 NTK scaling.
    const double pi = 3.141592653589793;
    const double low_wl  = cfg_.original_max_position / cfg_.rope_low_freq_factor;
    const double high_wl = cfg_.original_max_position / cfg_.rope_high_freq_factor;

    auto wavelen = (2.0 * pi) / inv_freq;
    auto inv_freq_lf = inv_freq / cfg_.rope_factor;
    auto smooth = (cfg_.original_max_position / wavelen - cfg_.rope_low_freq_factor) /
                  (cfg_.rope_high_freq_factor - cfg_.rope_low_freq_factor);
    auto smoothed = (1.0 - smooth) * inv_freq_lf + smooth * inv_freq;

    // wavelen < high_wl   → keep inv_freq          (high freq, no scaling)
    // wavelen > low_wl    → use inv_freq_lf        (low freq, full scaling)
    // otherwise           → smooth blend
    auto is_low  = wavelen.gt(low_wl);
    auto is_high = wavelen.lt(high_wl);
    auto scaled = torch::where(is_low, inv_freq_lf,
                  torch::where(is_high, inv_freq, smoothed));

    // Positions.
    auto pos = torch::arange(max_seq_len,
        torch::TensorOptions().dtype(at::kFloat).device(device));
    auto freqs = pos.unsqueeze(1) * scaled.unsqueeze(0);   // [T, D/2]
    auto emb = torch::cat({freqs, freqs}, /*dim=*/-1);     // [T, D]

    cos_cache_ = emb.cos().to(at::kBFloat16);
    sin_cache_ = emb.sin().to(at::kBFloat16);
    rope_built_for_ = max_seq_len;
    // Stamped in the ONE place the cache is actually built, so the two callers
    // (forward and ensure_rope) cannot drift on it.
    rope_epoch_     = fb::stage_epoch();
}

void Llama3ModelImpl::load_from(
    const std::vector<std::shared_ptr<SafetensorsFile>>& shards,
    torch::Device device)
{
    torch::NoGradGuard ng;
    // WEIGHTS, not Transient (section 0.1). Declared at the TOP of the model
    // load so it covers every nested per-layer load_from below -- LifetimeScope
    // saves and restores the previous value, so one scope here is enough and
    // the attention/MLP/decoder-layer loaders need none of their own.
    fb::LifetimeScope _fb_weights(fb::Lifetime::Weights);
    device_ = device;

    // HuggingFace LLaVA layout: keys prefixed with "language_model."
    // (model.embed_tokens, model.layers.*, model.norm, lm_head).
    const std::string p = "language_model.";

    // 1. Embed tokens (bf16 weight, direct load).
    {
        auto t = find_and_load(shards, p + "model.embed_tokens.weight", device, true);
        embed_tokens_.set_data(t);
    }

    // 2. Decoder layers.
    for (int i = 0; i < cfg_.num_layers; ++i) {
        const std::string layer_prefix = p + "model.layers." + std::to_string(i) + ".";
        // Find the shard containing this layer (any key under the prefix).
        auto* shard = find_shard_for(shards,
            layer_prefix + "self_attn.q_proj.weight");
        if (!shard) {
            throw std::runtime_error(
                "Llama3 load: no shard owns layer " + std::to_string(i));
        }
        layers_[i]->load_from(*shard, layer_prefix, device);
    }

    // 3. Final norm.
    {
        auto t = find_and_load(shards, p + "model.norm.weight", device, true);
        norm_->weight.set_data(t);
    }

    // 4. LM head (bf16, not NF4).
    {
        auto t = find_and_load(shards, p + "lm_head.weight", device, true);
        lm_head_.set_data(t);
    }

    // 5. Precompute RoPE for a reasonable default length. Captions rarely
    //    exceed 1k tokens; pre-build to 4096 to avoid mid-generation rebuild.
    precompute_rope_(/*max_seq_len=*/4096, device);

    spdlog::info("Llama3 loaded: {} layers, hidden={}, vocab={}, device={}",
                 cfg_.num_layers, cfg_.hidden_size, cfg_.vocab_size,
                 device.str());
}

torch::Tensor Llama3ModelImpl::embed(const torch::Tensor& ids) {
    TORCH_CHECK(ids.dim() == 2, "Llama3::embed: input_ids must be [B, T]");
    // Manual embedding lookup so we don't pull in foxburrow::nn::Embedding.
    auto flat = ids.to(at::kLong).reshape({-1});
    auto out = embed_tokens_.index_select(0, flat);
    return out.view({ids.size(0), ids.size(1), cfg_.hidden_size});
}

torch::Tensor Llama3ModelImpl::forward(const torch::Tensor& embeddings,
                                       int64_t pos_offset,
                                       std::vector<LlamaKVCacheLayer>& caches,
                                       const torch::Tensor& attn_mask)
{
    std::lock_guard<std::mutex> lk(fwd_mu_);   // serialize RoPE-cache grow vs concurrent reads
    TORCH_CHECK(embeddings.dim() == 3,
                "Llama3::forward: embeddings must be [B, T, hidden]");
    TORCH_CHECK(static_cast<int>(caches.size()) == cfg_.num_layers,
                "Llama3::forward: caches size mismatch");

    const auto T = embeddings.size(1);
    const int64_t end = pos_offset + T;

    // STAGE EPOCH as well as length — see rope_epoch_. A cache built in an
    // earlier stage is stale regardless of how long it is.
    if (end > rope_built_for_ || rope_epoch_ != fb::stage_epoch()) {
        // Extend RoPE cache. Grow geometrically.
        int64_t new_len = rope_built_for_ > 0 ? rope_built_for_ : 4096;
        while (new_len < end) new_len *= 2;
        precompute_rope_(new_len, device_);
    }

    auto h = embeddings;
    for (int i = 0; i < cfg_.num_layers; ++i) {
        h = layers_[i]->forward(h, cos_cache_, sin_cache_,
                                pos_offset, &caches[i], attn_mask);
    }
    h = norm_->forward(h);
    return at::linear(h, lm_head_);
}

torch::Tensor Llama3ModelImpl::forward_decode(
    const torch::Tensor& embeddings,
    const torch::Tensor& pos_tensor,
    std::vector<LlamaKVCacheLayer>& caches,
    const torch::Tensor& attn_mask)
{
    TORCH_CHECK(embeddings.dim() == 3 && embeddings.size(1) == 1,
                "Llama3::forward_decode requires [1, 1, hidden]");
    TORCH_CHECK(static_cast<int>(caches.size()) == cfg_.num_layers,
                "Llama3::forward_decode: caches size mismatch");
    // TAKE THE LOCK THAT EXISTS FOR EXACTLY THIS.
    //
    // fwd_mu_'s own declaration says it "Serializes forward()/forward_decode():
    // the shared RoPE cache is grown in-place when a sequence exceeds
    // rope_built_for_, which would otherwise race a concurrent caption reading
    // cos_cache_/sin_cache_" -- and forward_decode did not take it. JoyCaption
    // documents this model as "const + thread-safe... a single cached instance
    // serves concurrent captions on different threads without locking", so two
    // captions sharing the instance is the INTENDED usage: one mid-decode-loop
    // here while the other's prefill regrows the cache is an unsynchronised
    // read of a torch::Tensor being reassigned. UB, not just a stale value.
    //
    // Snapshot the two handles under the lock rather than holding it across the
    // layer loop: the refcount bump keeps the storage alive even if forward()
    // reassigns the members immediately after, so decode stays concurrent and
    // the read is still atomic with respect to the reassignment.
    torch::Tensor cos_now, sin_now;
    {
        std::lock_guard<std::mutex> lk(fwd_mu_);
        cos_now = cos_cache_;
        sin_now = sin_cache_;
    }
    auto h = embeddings;
    for (int i = 0; i < cfg_.num_layers; ++i) {
        h = layers_[i]->forward_decode(h, cos_now, sin_now,
                                       pos_tensor, &caches[i], attn_mask);
    }
    h = norm_->forward(h);
    return at::linear(h, lm_head_);
}

void Llama3ModelImpl::ensure_rope(int64_t max_seq_len) {
    // Same epoch test as forward(), and under the same lock: this is a writer
    // of cos_cache_/sin_cache_ and forward_decode() reads them concurrently.
    std::lock_guard<std::mutex> lk(fwd_mu_);
    if (max_seq_len > rope_built_for_ || rope_epoch_ != fb::stage_epoch()) {
        int64_t n = rope_built_for_ > 0 ? rope_built_for_ : 4096;
        while (n < max_seq_len) n *= 2;
        precompute_rope_(n, device_);
    }
}

std::vector<LlamaKVCacheLayer> Llama3ModelImpl::alloc_kv_cache(
    int64_t batch, int64_t max_seq_len, torch::Device device) const
{
    std::vector<LlamaKVCacheLayer> out;
    out.reserve(cfg_.num_layers);
    auto opts = torch::TensorOptions().dtype(at::kBFloat16).device(device);
    for (int i = 0; i < cfg_.num_layers; ++i) {
        LlamaKVCacheLayer c;
        c.k = torch::zeros({batch, cfg_.num_kv_heads, max_seq_len, cfg_.head_dim}, opts);
        c.v = torch::zeros({batch, cfg_.num_kv_heads, max_seq_len, cfg_.head_dim}, opts);
        c.seen = 0;
        out.push_back(std::move(c));
    }
    return out;
}

}  // namespace foxburrow
