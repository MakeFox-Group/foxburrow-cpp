#include "foxburrow/attention_plan.hpp"
#include "foxburrow/qwen25_vl.hpp"

#include "foxburrow/cuda_arena.hpp"   // LifetimeScope -- weights are not Transient

#include <spdlog/spdlog.h>

#include <cmath>
#include <stdexcept>

namespace foxburrow {

namespace {

// rotate_half RoPE, identical to HF Qwen2's: (x_a,x_b)=x.chunk(2,-1);
// out = x*cos + cat(-x_b,x_a)*sin. cos/sin: [T, D].
torch::Tensor apply_rope(const torch::Tensor& x,
                         const torch::Tensor& cos, const torch::Tensor& sin) {
    auto cos_b = cos.unsqueeze(0).unsqueeze(0);          // [1,1,T,D]
    auto sin_b = sin.unsqueeze(0).unsqueeze(0);
    const auto D = x.size(-1);
    auto x_a = x.slice(-1, 0, D / 2);
    auto x_b = x.slice(-1, D / 2, D);
    auto rot = torch::cat({-x_b, x_a}, -1);
    return x * cos_b + rot * sin_b;
}

torch::Tensor find_and_load(const std::vector<std::shared_ptr<SafetensorsFile>>& shards,
                            const std::string& key, torch::Device device,
                            c10::ScalarType dt, bool required = true) {
    for (auto& s : shards)
        if (s->get(key)) return s->materialize(key).to(device, dt).contiguous();
    if (required) throw std::runtime_error("qwen25: key not found in any shard: " + key);
    return {};
}
// Load a linear's weight (+ optional bias) into a foxburrow::nn::Linear (then
// quantize to fp8), searching ALL
// shards per tensor (a single decoder layer can straddle a shard boundary).
void load_linear(nn::Linear& l,
                 const std::vector<std::shared_ptr<SafetensorsFile>>& shards,
                 const std::string& base,
                 torch::Device device, c10::ScalarType dt, bool has_bias) {
    l->weight.set_data(find_and_load(shards, base + ".weight", device, dt, true));
    if (has_bias)
        l->bias.set_data(find_and_load(shards, base + ".bias", device, dt, true));
    // Quantize bf16 → E4M3 + per-tensor scale so the 7B decoder fits a 16 GB
    // card; use the device-side per-call dynamic activation scale (accurate, no
    // host sync). CPU fallback keeps bf16 (no _scaled_mm on CPU).
    if (device.is_cuda()) {
        l->quantize_to_fp8();
        l->fp8_dynamic_     = true;
        l->fp8_calibrating_ = false;
    }
}

}  // namespace

// ---- RMSNorm ---------------------------------------------------------------
Qwen25RMSNormImpl::Qwen25RMSNormImpl(int64_t dim, double eps) : eps_(eps) {
    weight = register_parameter("weight", torch::empty({dim}));
}
torch::Tensor Qwen25RMSNormImpl::forward(const torch::Tensor& x) {
    auto od = x.scalar_type();
    auto x32 = x.to(at::kFloat);
    auto rms = torch::rsqrt(x32.pow(2).mean(-1, true) + eps_);
    return (x32 * rms).to(od) * weight;
}

// ---- Attention (GQA, q/k/v bias, RoPE) -------------------------------------
Qwen25AttentionImpl::Qwen25AttentionImpl(const Qwen25Config& cfg) : cfg_(cfg) {
    const int q_out  = cfg_.num_heads    * cfg_.head_dim;
    const int kv_out = cfg_.num_kv_heads * cfg_.head_dim;
    q_proj = register_module("q_proj", nn::Linear(cfg_.hidden_size, q_out,  /*bias=*/true));
    k_proj = register_module("k_proj", nn::Linear(cfg_.hidden_size, kv_out, /*bias=*/true));
    v_proj = register_module("v_proj", nn::Linear(cfg_.hidden_size, kv_out, /*bias=*/true));
    o_proj = register_module("o_proj", nn::Linear(q_out, cfg_.hidden_size, /*bias=*/false));
}
void Qwen25AttentionImpl::load_from(
    const std::vector<std::shared_ptr<SafetensorsFile>>& shards,
    const std::string& prefix, torch::Device device, c10::ScalarType dt) {
    load_linear(q_proj, shards, prefix + "q_proj", device, dt, /*bias=*/true);
    load_linear(k_proj, shards, prefix + "k_proj", device, dt, /*bias=*/true);
    load_linear(v_proj, shards, prefix + "v_proj", device, dt, /*bias=*/true);
    load_linear(o_proj, shards, prefix + "o_proj", device, dt, /*bias=*/false);
}
torch::Tensor Qwen25AttentionImpl::forward(const torch::Tensor& x,
                                           const torch::Tensor& cos, const torch::Tensor& sin,
                                           int64_t pos_offset, Qwen25KVCacheLayer* cache,
                                           const torch::Tensor& attn_mask) {
    const auto B = x.size(0), T = x.size(1);
    auto q = q_proj->forward(x).view({B, T, cfg_.num_heads,    cfg_.head_dim}).transpose(1, 2);
    auto k = k_proj->forward(x).view({B, T, cfg_.num_kv_heads, cfg_.head_dim}).transpose(1, 2);
    auto v = v_proj->forward(x).view({B, T, cfg_.num_kv_heads, cfg_.head_dim}).transpose(1, 2);

    auto cos_seg = cos.slice(0, pos_offset, pos_offset + T);
    auto sin_seg = sin.slice(0, pos_offset, pos_offset + T);
    q = apply_rope(q, cos_seg, sin_seg);
    k = apply_rope(k, cos_seg, sin_seg);

    torch::Tensor fk, fv;
    if (cache) {
        cache->k.slice(2, cache->seen, cache->seen + T).copy_(k);
        cache->v.slice(2, cache->seen, cache->seen + T).copy_(v);
        cache->seen += T;
        fk = cache->k.slice(2, 0, cache->seen);
        fv = cache->v.slice(2, 0, cache->seen);
    } else { fk = k; fv = v; }

    const bool gqa = (cfg_.num_heads != cfg_.num_kv_heads);
    torch::Tensor out;
    if (attn_mask.defined())
        out = foxburrow::managed_attention(q, fk, fv, attn_mask, 0.0, false, c10::nullopt, gqa);
    else if (T > 1 && (!cache || cache->seen == T))
        out = foxburrow::managed_attention(q, fk, fv, {}, 0.0, true, c10::nullopt, gqa);
    else
        out = foxburrow::managed_attention(q, fk, fv, {}, 0.0, false, c10::nullopt, gqa);

    out = out.transpose(1, 2).contiguous().view({B, T, cfg_.num_heads * cfg_.head_dim});
    return o_proj->forward(out);
}

// ---- MLP (SwiGLU, no bias) -------------------------------------------------
Qwen25MLPImpl::Qwen25MLPImpl(const Qwen25Config& cfg) {
    gate_proj = register_module("gate_proj", nn::Linear(cfg.hidden_size, cfg.intermediate_size, /*bias=*/false));
    up_proj   = register_module("up_proj",   nn::Linear(cfg.hidden_size, cfg.intermediate_size, /*bias=*/false));
    down_proj = register_module("down_proj", nn::Linear(cfg.intermediate_size, cfg.hidden_size, /*bias=*/false));
}
void Qwen25MLPImpl::load_from(
    const std::vector<std::shared_ptr<SafetensorsFile>>& shards,
    const std::string& prefix, torch::Device device, c10::ScalarType dt) {
    load_linear(gate_proj, shards, prefix + "gate_proj", device, dt, false);
    load_linear(up_proj,   shards, prefix + "up_proj",   device, dt, false);
    load_linear(down_proj, shards, prefix + "down_proj", device, dt, false);
}
torch::Tensor Qwen25MLPImpl::forward(const torch::Tensor& x) {
    return down_proj->forward(torch::silu(gate_proj->forward(x)) * up_proj->forward(x));
}

// ---- Layer -----------------------------------------------------------------
Qwen25LayerImpl::Qwen25LayerImpl(const Qwen25Config& cfg) {
    self_attn = register_module("self_attn", Qwen25Attention(cfg));
    mlp       = register_module("mlp",       Qwen25MLP(cfg));
    input_layernorm = register_module("input_layernorm", Qwen25RMSNorm(cfg.hidden_size, cfg.rms_norm_eps));
    post_attention_layernorm = register_module("post_attention_layernorm", Qwen25RMSNorm(cfg.hidden_size, cfg.rms_norm_eps));
}
void Qwen25LayerImpl::load_from(
    const std::vector<std::shared_ptr<SafetensorsFile>>& shards,
    const std::string& prefix, torch::Device device, c10::ScalarType dt) {
    self_attn->load_from(shards, prefix + "self_attn.", device, dt);
    mlp->load_from(shards, prefix + "mlp.", device, dt);
    input_layernorm->weight.set_data(
        find_and_load(shards, prefix + "input_layernorm.weight", device, dt, true));
    post_attention_layernorm->weight.set_data(
        find_and_load(shards, prefix + "post_attention_layernorm.weight", device, dt, true));
}
torch::Tensor Qwen25LayerImpl::forward(const torch::Tensor& x,
                                       const torch::Tensor& cos, const torch::Tensor& sin,
                                       int64_t pos_offset, Qwen25KVCacheLayer* cache,
                                       const torch::Tensor& attn_mask) {
    auto h = x + self_attn->forward(input_layernorm->forward(x), cos, sin, pos_offset, cache, attn_mask);
    return h + mlp->forward(post_attention_layernorm->forward(h));
}

// ---- Model -----------------------------------------------------------------
Qwen25ModelImpl::Qwen25ModelImpl(const Qwen25Config& cfg) : cfg_(cfg) {
    embed_tokens_ = register_parameter("embed_tokens_weight",
        torch::empty({cfg_.vocab_size, cfg_.hidden_size}), false);
    for (int i = 0; i < cfg_.num_layers; ++i) {
        auto l = Qwen25Layer(cfg_);
        register_module("layer_" + std::to_string(i), l);
        layers_.push_back(l);
    }
    norm_ = register_module("norm", Qwen25RMSNorm(cfg_.hidden_size, cfg_.rms_norm_eps));
    lm_head_ = register_parameter("lm_head_weight",
        torch::empty({cfg_.vocab_size, cfg_.hidden_size}), false);
}

void Qwen25ModelImpl::load_from(const std::vector<std::shared_ptr<SafetensorsFile>>& shards,
                                torch::Device device, c10::ScalarType dt) {
    torch::NoGradGuard ng;
    // WEIGHTS, not Transient (section 0.1). Top-level scope: it covers the
    // embedding here AND every per-layer load_from in the loop below, since
    // LifetimeScope restores the prior value on exit rather than clobbering it.
    fb::LifetimeScope _fb_weights(fb::Lifetime::Weights);
    device_ = device;
    embed_tokens_.set_data(find_and_load(shards, "model.embed_tokens.weight", device, dt, true));
    for (int i = 0; i < cfg_.num_layers; ++i) {
        const std::string lp = "model.layers." + std::to_string(i) + ".";
        layers_[i]->load_from(shards, lp, device, dt);
    }
    norm_->weight.set_data(find_and_load(shards, "model.norm.weight", device, dt, true));
    // Qwen2.5-VL: tie_word_embeddings is false → lm_head is a real tensor.
    auto lmh = find_and_load(shards, "lm_head.weight", device, dt, false);
    lm_head_.set_data(lmh.defined() ? lmh : embed_tokens_);   // tie as fallback
    spdlog::info("qwen25 LLM loaded: {} layers, hidden={}, vocab={}, dev={}",
                 cfg_.num_layers, cfg_.hidden_size, cfg_.vocab_size, device.str());
}

torch::Tensor Qwen25ModelImpl::embed(const torch::Tensor& ids) {
    auto flat = ids.to(at::kLong).reshape({-1});
    return embed_tokens_.index_select(0, flat).view({ids.size(0), ids.size(1), cfg_.hidden_size});
}

std::pair<torch::Tensor, torch::Tensor>
Qwen25ModelImpl::build_mrope_tables(const torch::Tensor& position_ids,
                                    torch::Device device, c10::ScalarType dt) const {
    torch::NoGradGuard ng;
    const int D = cfg_.head_dim;                         // 128
    // inv_freq over the D/2 (=64) frequency pairs.
    auto idx = torch::arange(0, D, 2, torch::TensorOptions().dtype(at::kFloat).device(device));
    auto inv_freq = torch::pow(static_cast<float>(cfg_.rope_theta), -idx / static_cast<float>(D)); // [64]
    auto pos = position_ids.to(device, at::kFloat);       // [3, T]
    // freqs[d,t,f] = pos[d,t] * inv_freq[f] → [3, T, 64]
    auto freqs = pos.unsqueeze(-1) * inv_freq.view({1, 1, -1});
    auto emb = torch::cat({freqs, freqs}, -1);            // [3, T, 128]
    auto cos_all = emb.cos();                             // [3, T, 128]
    auto sin_all = emb.sin();
    // Partition the 128 dims into sections [s0,s1,s2, s0,s1,s2] and take dim (i%3).
    const std::array<int, 3>& ms = cfg_.mrope_section;
    std::vector<int64_t> secs = {ms[0], ms[1], ms[2], ms[0], ms[1], ms[2]};
    std::vector<torch::Tensor> cparts, sparts;
    int64_t off = 0;
    for (size_t i = 0; i < secs.size(); ++i) {
        int64_t d = static_cast<int64_t>(i % 3);
        cparts.push_back(cos_all.select(0, d).slice(1, off, off + secs[i]));  // [T, secs[i]]
        sparts.push_back(sin_all.select(0, d).slice(1, off, off + secs[i]));
        off += secs[i];
    }
    auto cos = torch::cat(cparts, -1).to(dt);            // [T, 128]
    auto sin = torch::cat(sparts, -1).to(dt);
    return {cos, sin};
}

torch::Tensor Qwen25ModelImpl::forward(const torch::Tensor& embeddings,
                                       const torch::Tensor& cos, const torch::Tensor& sin,
                                       int64_t pos_offset,
                                       std::vector<Qwen25KVCacheLayer>& caches,
                                       const torch::Tensor& attn_mask) {
    auto h = embeddings;
    for (int i = 0; i < cfg_.num_layers; ++i)
        h = layers_[i]->forward(h, cos, sin, pos_offset, &caches[i], attn_mask);
    h = norm_->forward(h);
    return at::linear(h, lm_head_);
}

std::vector<Qwen25KVCacheLayer>
Qwen25ModelImpl::alloc_kv_cache(int64_t batch, int64_t max_seq_len, torch::Device device,
                                c10::ScalarType dt) const {
    std::vector<Qwen25KVCacheLayer> out;
    out.reserve(cfg_.num_layers);
    auto opts = torch::TensorOptions().dtype(dt).device(device);
    for (int i = 0; i < cfg_.num_layers; ++i) {
        Qwen25KVCacheLayer c;
        c.k = torch::zeros({batch, cfg_.num_kv_heads, max_seq_len, cfg_.head_dim}, opts);
        c.v = torch::zeros({batch, cfg_.num_kv_heads, max_seq_len, cfg_.head_dim}, opts);
        out.push_back(std::move(c));
    }
    return out;
}

}  // namespace foxburrow
