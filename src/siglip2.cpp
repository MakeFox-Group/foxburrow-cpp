#include "foxburrow/siglip2.hpp"

#include "foxburrow/cuda_arena.hpp"   // LifetimeScope -- weights are not Transient

#include <spdlog/spdlog.h>

#include <stdexcept>

namespace foxburrow {

namespace {

// gelu_pytorch_tanh: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
inline torch::Tensor gelu_tanh(const torch::Tensor& x) {
    return at::gelu(x, "tanh");
}

// Load a single tensor across shards (first hit wins), to `device`.
torch::Tensor load_one(const std::vector<std::shared_ptr<SafetensorsFile>>& shards,
                       const std::string& key, torch::Device device)
{
    for (auto& s : shards) {
        if (s->get(key)) {
            return s->materialize(key).to(device).contiguous();
        }
    }
    throw std::runtime_error("SigLIP2 load: missing key " + key);
}

// Assign a tensor to a model parameter, casting dtype if needed.
void assign(torch::Tensor& dst, const torch::Tensor& src) {
    auto t = (src.scalar_type() == dst.scalar_type()) ? src : src.to(dst.scalar_type());
    dst.set_data(t);
}

}  // namespace

// ---------------------------------------------------------------------------
// SigLIPMLP
// ---------------------------------------------------------------------------

SigLIPMLPImpl::SigLIPMLPImpl(const SigLIP2Config& cfg) {
    fc1 = register_module("fc1",
        LinearNF4(NF4QuantState{ {cfg.intermediate, cfg.hidden_size}, 64, 256, 0.0 },
                  /*bias_dim=*/cfg.intermediate));
    fc2 = register_module("fc2",
        LinearNF4(NF4QuantState{ {cfg.hidden_size, cfg.intermediate}, 64, 256, 0.0 },
                  /*bias_dim=*/cfg.hidden_size));
}

torch::Tensor SigLIPMLPImpl::forward(const torch::Tensor& x) {
    return fc2->forward(gelu_tanh(fc1->forward(x)));
}

// ---------------------------------------------------------------------------
// SigLIPAttention
// ---------------------------------------------------------------------------

SigLIPAttentionImpl::SigLIPAttentionImpl(const SigLIP2Config& cfg) : cfg_(cfg) {
    const int H = cfg.hidden_size;
    q_proj   = register_module("q_proj",
        LinearNF4(NF4QuantState{ {H, H}, 64, 256, 0.0 }, H));
    k_proj   = register_module("k_proj",
        LinearNF4(NF4QuantState{ {H, H}, 64, 256, 0.0 }, H));
    v_proj   = register_module("v_proj",
        LinearNF4(NF4QuantState{ {H, H}, 64, 256, 0.0 }, H));
    out_proj = register_module("out_proj",
        LinearNF4(NF4QuantState{ {H, H}, 64, 256, 0.0 }, H));
}

torch::Tensor SigLIPAttentionImpl::forward(const torch::Tensor& x) {
    const auto B = x.size(0);
    const auto T = x.size(1);
    auto q = q_proj->forward(x).view({B, T, cfg_.num_heads, cfg_.head_dim}).transpose(1, 2);
    auto k = k_proj->forward(x).view({B, T, cfg_.num_heads, cfg_.head_dim}).transpose(1, 2);
    auto v = v_proj->forward(x).view({B, T, cfg_.num_heads, cfg_.head_dim}).transpose(1, 2);
    // Bidirectional attention — no mask, not causal.
    auto out = at::scaled_dot_product_attention(
        q, k, v, /*attn_mask=*/{}, /*dropout_p=*/0.0, /*is_causal=*/false);
    out = out.transpose(1, 2).contiguous().view({B, T, cfg_.num_heads * cfg_.head_dim});
    return out_proj->forward(out);
}

// ---------------------------------------------------------------------------
// SigLIPEncoderLayer
// ---------------------------------------------------------------------------

SigLIPEncoderLayerImpl::SigLIPEncoderLayerImpl(const SigLIP2Config& cfg) {
    layer_norm1 = register_module("layer_norm1",
        foxburrow::nn::LayerNorm(cfg.hidden_size, cfg.layer_norm_eps));
    layer_norm2 = register_module("layer_norm2",
        foxburrow::nn::LayerNorm(cfg.hidden_size, cfg.layer_norm_eps));
    self_attn = register_module("self_attn", SigLIPAttention(cfg));
    mlp       = register_module("mlp",       SigLIPMLP(cfg));
}

torch::Tensor SigLIPEncoderLayerImpl::forward(const torch::Tensor& x) {
    auto h = x + self_attn->forward(layer_norm1->forward(x));
    h = h + mlp->forward(layer_norm2->forward(h));
    return h;
}

// ---------------------------------------------------------------------------
// SigLIP2Vision
// ---------------------------------------------------------------------------

SigLIP2VisionImpl::SigLIP2VisionImpl(const SigLIP2Config& cfg) : cfg_(cfg) {
    patch_embed = register_module("patch_embedding",
        foxburrow::nn::Conv2d(cfg.num_channels, cfg.hidden_size,
                              cfg.patch_size, /*stride=*/cfg.patch_size,
                              /*padding=*/0, /*dilation=*/1, /*groups=*/1,
                              /*bias=*/true));
    position_embedding = register_module("position_embedding",
        foxburrow::nn::Embedding(cfg.num_patches(), cfg.hidden_size));
    for (int i = 0; i < cfg.num_layers; ++i) {
        auto layer = SigLIPEncoderLayer(cfg);
        register_module("layer_" + std::to_string(i), layer);
        layers.push_back(layer);
    }
}

void SigLIP2VisionImpl::load_from(
    const std::vector<std::shared_ptr<SafetensorsFile>>& shards,
    torch::Device device)
{
    torch::NoGradGuard ng;
    // WEIGHTS, not Transient (section 0.1) -- per-tensor vision-tower loader,
    // same class as every other loader that never declared a lifetime.
    fb::LifetimeScope _fb_weights(fb::Lifetime::Weights);
    const std::string p = "vision_tower.vision_model.";

    // Patch embedding (Conv2d).
    assign(patch_embed->weight, load_one(shards, p + "embeddings.patch_embedding.weight", device));
    assign(patch_embed->bias,   load_one(shards, p + "embeddings.patch_embedding.bias",   device));

    // Position embedding ([num_patches, hidden_size]).
    assign(position_embedding->weight,
           load_one(shards, p + "embeddings.position_embedding.weight", device));

    // Helper to find the shard holding a specific key.
    auto find_shard = [&](const std::string& key) -> SafetensorsFile* {
        for (auto& s : shards) {
            if (s->get(key)) return s.get();
        }
        return nullptr;
    };

    // Encoder layers.
    for (int i = 0; i < cfg_.num_layers; ++i) {
        const std::string lp = p + "encoder.layers." + std::to_string(i) + ".";
        auto& L = *layers[i];

        assign(L.layer_norm1->weight, load_one(shards, lp + "layer_norm1.weight", device));
        assign(L.layer_norm1->bias,   load_one(shards, lp + "layer_norm1.bias",   device));
        assign(L.layer_norm2->weight, load_one(shards, lp + "layer_norm2.weight", device));
        assign(L.layer_norm2->bias,   load_one(shards, lp + "layer_norm2.bias",   device));

        auto& A = *L.self_attn;
        auto* shard_q = find_shard(lp + "self_attn.q_proj.weight");
        if (!shard_q) throw std::runtime_error("SigLIP2: missing layer " + std::to_string(i) + " attn weights");
        A.q_proj  ->load_from(*shard_q, lp + "self_attn.q_proj.weight",   device);
        A.k_proj  ->load_from(*shard_q, lp + "self_attn.k_proj.weight",   device);
        A.v_proj  ->load_from(*shard_q, lp + "self_attn.v_proj.weight",   device);
        A.out_proj->load_from(*shard_q, lp + "self_attn.out_proj.weight", device);

        auto& M = *L.mlp;
        M.fc1->load_from(*shard_q, lp + "mlp.fc1.weight", device);
        M.fc2->load_from(*shard_q, lp + "mlp.fc2.weight", device);
    }

    // NOTE: we deliberately do NOT load post_layernorm — LLaVA uses
    // vision_feature_layer=-2 (penultimate hidden state, before post_layernorm).
    // The post_layernorm weights remain in the safetensors file but unused.

    spdlog::info("SigLIP2 vision loaded: {} layers, hidden={}, patches={}, device={}",
                 cfg_.num_layers, cfg_.hidden_size, cfg_.num_patches(), device.str());
}

torch::Tensor SigLIP2VisionImpl::forward_features(const torch::Tensor& pixel_values) {
    TORCH_CHECK(pixel_values.dim() == 4,
                "SigLIP2: pixel_values must be [B, C, H, W]");
    TORCH_CHECK(pixel_values.size(2) == cfg_.image_size &&
                pixel_values.size(3) == cfg_.image_size,
                "SigLIP2: image size mismatch (expected ", cfg_.image_size, ")");

    const auto B = pixel_values.size(0);
    const auto P = cfg_.num_patches();

    // Patch embed → [B, hidden, gh, gw] → flatten patches → [B, P, hidden]
    auto x = patch_embed->forward(pixel_values);
    x = x.flatten(2).transpose(1, 2).contiguous();  // [B, P, hidden]

    // Add positional embedding (broadcast across batch).
    auto pos_ids = torch::arange(P,
        torch::TensorOptions().dtype(at::kLong).device(x.device()));
    auto pos = position_embedding->forward(pos_ids);  // [P, hidden]
    x = x + pos.unsqueeze(0);

    // Run all encoder layers EXCEPT the last (vision_feature_layer=-2 in HF
    // means hidden_states[-2] = output of layer N-2 = output of the
    // second-to-last layer). With N=27 layers, we want layer index 25's
    // output (0-indexed), so run layers 0..25 inclusive = first 26 layers.
    const int run_layers = cfg_.num_layers - 1;
    for (int i = 0; i < run_layers; ++i) {
        x = layers[i]->forward(x);
    }
    (void)B;
    return x;  // [B, P, hidden]
}

}  // namespace foxburrow
