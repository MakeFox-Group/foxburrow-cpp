#include "foxburrow/plan_access.hpp"
#include "foxburrow/attention_plan.hpp"
#include "foxburrow/clip_l.hpp"
#include "foxburrow/block_prefetcher.hpp"

#include "foxburrow/state_dict_loader.hpp"

#include <stdexcept>

namespace foxburrow {

// ---------- Embeddings ----------

CLIPLEmbeddingsImpl::CLIPLEmbeddingsImpl() {
    token_embedding    = register_module("token_embedding",
        foxburrow::nn::Embedding(49408, 768));
    position_embedding = register_module("position_embedding",
        foxburrow::nn::Embedding(77, 768));
}

// ---------- Self-attention ----------

CLIPLSelfAttnImpl::CLIPLSelfAttnImpl(int hidden_size, int num_heads)
    : num_heads_(num_heads), head_dim_(hidden_size / num_heads) {
    if (hidden_size % num_heads != 0) {
        throw std::invalid_argument("CLIP-L hidden_size not divisible by num_heads");
    }
    q_proj   = register_module("q_proj",   foxburrow::nn::Linear(hidden_size, hidden_size));
    k_proj   = register_module("k_proj",   foxburrow::nn::Linear(hidden_size, hidden_size));
    v_proj   = register_module("v_proj",   foxburrow::nn::Linear(hidden_size, hidden_size));
    out_proj = register_module("out_proj", foxburrow::nn::Linear(hidden_size, hidden_size));
}

torch::Tensor CLIPLSelfAttnImpl::forward(const torch::Tensor& x) {
    const auto B = fb::dim(x, 0);
    const auto T = fb::dim(x, 1);

    auto q = fb::view(q_proj->forward(x), {B, T, num_heads_, head_dim_}).transpose(1, 2);
    auto k = fb::view(k_proj->forward(x), {B, T, num_heads_, head_dim_}).transpose(1, 2);
    auto v = fb::view(v_proj->forward(x), {B, T, num_heads_, head_dim_}).transpose(1, 2);

    // libtorch's SDPA handles causal masking, scaling, and fp16 dispatch.
    auto out = foxburrow::managed_attention(
        q, k, v, /*attn_mask=*/{}, /*dropout_p=*/0.0, /*is_causal=*/true);

    out = fb::view(out.transpose(1, 2).contiguous(), {B, T, num_heads_ * head_dim_});
    return out_proj->forward(out);
}

// ---------- MLP ----------

CLIPLMLPImpl::CLIPLMLPImpl(int hidden_size, int ffn_size) {
    fc1 = register_module("fc1", foxburrow::nn::Linear(hidden_size, ffn_size));
    fc2 = register_module("fc2", foxburrow::nn::Linear(ffn_size, hidden_size));
}

torch::Tensor CLIPLMLPImpl::forward(const torch::Tensor& x) {
    auto h = fc1->forward(x);
    // QuickGELU: x * sigmoid(1.702 * x)  (OpenAI CLIP-L activation)
    h = h * torch::sigmoid(1.702 * h);
    return fc2->forward(h);
}

// ---------- Encoder layer ----------

CLIPLEncoderLayerImpl::CLIPLEncoderLayerImpl(int hidden_size, int num_heads, int ffn_size) {
    self_attn    = register_module("self_attn",    CLIPLSelfAttn(hidden_size, num_heads));
    layer_norm1  = register_module("layer_norm1",
        foxburrow::nn::LayerNorm(static_cast<int64_t>(hidden_size), 1e-5));
    mlp          = register_module("mlp",          CLIPLMLP(hidden_size, ffn_size));
    layer_norm2  = register_module("layer_norm2",
        foxburrow::nn::LayerNorm(static_cast<int64_t>(hidden_size), 1e-5));
}

torch::Tensor CLIPLEncoderLayerImpl::forward(const torch::Tensor& x) {
    auto h = x + self_attn->forward(layer_norm1->forward(x));
    h     = h + mlp      ->forward(layer_norm2->forward(h));
    return h;
}

// ---------- Encoder (the stack of layers) ----------

CLIPLEncoderInnerImpl::CLIPLEncoderInnerImpl(int hidden_size, int num_heads, int ffn_size, int num_layers) {
    layers = register_module("layers", torch::nn::ModuleList());
    for (int i = 0; i < num_layers; ++i) {
        layers->push_back(CLIPLEncoderLayer(hidden_size, num_heads, ffn_size));
    }
}

// ---------- Top-level text encoder ----------

CLIPLEncoderImpl::CLIPLEncoderImpl(int hidden_size, int num_heads, int ffn_size,
                                   int num_layers, int vocab_size, int max_pos)
    : num_layers_(num_layers), max_pos_(max_pos) {
    (void)vocab_size;  // baked at 49408 in CLIPLEmbeddings; arg kept for future use
    embeddings       = register_module("embeddings",       CLIPLEmbeddings());
    encoder          = register_module("encoder",          CLIPLEncoderInner(hidden_size, num_heads, ffn_size, num_layers));
    final_layer_norm = register_module("final_layer_norm",
        foxburrow::nn::LayerNorm(static_cast<int64_t>(hidden_size), 1e-5));
}

torch::Tensor CLIPLEncoderImpl::forward(const torch::Tensor& input_ids, int return_layer,
                                        const torch::Tensor& keep, const torch::Tensor& replace) {
    const auto T = fb::dim(input_ids, -1);
    auto positions = fb::arange(T, torch::TensorOptions().dtype(torch::kLong).device(input_ids.device()));
    positions = positions.unsqueeze(0).expand_as(input_ids);

    auto tokens = embeddings->token_embedding->forward(input_ids);
    if (replace.defined()) tokens = tokens * keep + replace;
    auto h = tokens + embeddings->position_embedding->forward(positions);

    // return_layer counted from the end of the layer stack:
    //   -1 → after the last layer + final_layer_norm
    //   -2 → after the second-to-last layer (no final LN). SDXL default.
    const int n = num_layers_;
    const int target = (return_layer < 0) ? (n + return_layer + 1) : return_layer;
    if (target < 1 || target > n) {
        throw std::out_of_range("CLIP-L return_layer out of range");
    }

    const auto layer = [&](std::size_t i) {
        h = encoder->layers[i]->as<CLIPLEncoderLayerImpl>()->forward(h);
    };
    if (stream_host && !stream_session)
        throw std::logic_error("streamed CLIP-L has no execution session");
    run_blocks(stream_session.get(), 0, static_cast<std::size_t>(target), layer);
    if (target == n && return_layer == -1) {
        h = final_layer_norm->forward(h);
    }
    return h;
}

// ---------- Build helper ----------

CLIPLEncoder build_clip_l_from_safetensors(
    SafetensorsFile& weights, torch::Device device, c10::ScalarType dtype)
{
    auto m = CLIPLEncoder();
    m->to(device, dtype);
    auto stats = load_state_dict_with_prefix(
        *m, weights,
        "conditioner.embedders.0.transformer.text_model.",
        device, dtype);
    // position_ids is a buffer in HF — we don't register it (we build it on the fly).
    return m;
}

}  // namespace foxburrow
