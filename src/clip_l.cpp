#include "foxburrow/plan_access.hpp"
#include "foxburrow/attention_plan.hpp"
#include "foxburrow/clip_l.hpp"
#include "foxburrow/block_prefetcher.hpp"


#include <algorithm>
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
    embeddings = register_module("embeddings", CLIPLEmbeddings());
    encoder    = register_module("encoder",    CLIPLEncoderInner(hidden_size, num_heads, ffn_size, num_layers));
}

torch::Tensor CLIPLEncoderImpl::forward(const torch::Tensor& input_ids,
                                        const torch::Tensor& keep, const torch::Tensor& replace) {
    const auto T = fb::dim(input_ids, -1);
    auto positions = fb::arange(T, torch::TensorOptions().dtype(torch::kLong).device(input_ids.device()));
    positions = positions.unsqueeze(0).expand_as(input_ids);

    auto tokens = embeddings->token_embedding->forward(input_ids);
    if (replace.defined()) tokens = tokens * keep + replace;
    auto h = tokens + embeddings->position_embedding->forward(positions);

    const auto layer = [&](std::size_t i) {
        h = encoder->layers[i]->as<CLIPLEncoderLayerImpl>()->forward(h);
    };
    if (stream_host && !stream_session)
        throw std::logic_error("streamed CLIP-L has no execution session");
    run_blocks(stream_session.get(), 0, static_cast<std::size_t>(num_layers_), layer);
    return h;
}

namespace {
// The layer number a key starting with `prefix` names, or -1.
int layer_after(std::string_view key, std::string_view prefix) {
    if (key.substr(0, prefix.size()) != prefix) return -1;
    int n = 0;
    std::size_t i = prefix.size();
    if (i >= key.size() || key[i] < '0' || key[i] > '9') return -1;
    // (capped: a number past any layer count reads as past the layers read, and never overflows)
    for (; i < key.size() && key[i] >= '0' && key[i] <= '9'; ++i) n = std::min(n * 10 + (key[i] - '0'), 1000000);
    return n;
}
}  // namespace

bool clip_l_reads(std::string_view key) {
    if (key.substr(0, 17) == "final_layer_norm.") return false;
    const int layer = layer_after(key, "encoder.layers.");
    return layer < kClipLLayersRead;
}

bool clip_l_lora_stem_read(std::string_view stem) {
    // The spellings a LoRA names CLIP-L's modules in (lora.cpp's te1 candidates):
    // kohya's for SDXL and for a one-encoder model, diffusers' and ComfyUI's.
    struct Spelling { std::string_view model, projection, layers; };
    static constexpr Spelling kSpellings[] = {
        {"lora_te1_text_model_", "lora_te1_text_projection", "encoder_layers_"},
        {"lora_te_text_model_", "lora_te_text_projection", "encoder_layers_"},
        {"text_encoder.text_model.", "text_encoder.text_projection", "encoder.layers."},
        {"text_encoders.clip_l.transformer.text_model.", "text_encoders.clip_l.transformer.text_projection",
         "encoder.layers."},
    };
    for (const auto& spelling : kSpellings) {
        if (stem == spelling.projection) return false;
        if (stem.substr(0, spelling.model.size()) != spelling.model) continue;
        const auto rest = stem.substr(spelling.model.size());
        if (rest.substr(0, 16) == "final_layer_norm") return false;
        return layer_after(rest, spelling.layers) < kClipLLayersRead;
    }
    return true;   // not a CLIP-L module
}

}  // namespace foxburrow
