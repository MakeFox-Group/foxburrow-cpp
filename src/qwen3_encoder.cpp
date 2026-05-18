#include "foxburrow/qwen3_encoder.hpp"

#include "foxburrow/state_dict_loader.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <cmath>
#include <stdexcept>

namespace foxburrow {

namespace {

// Dequantize a ComfyUI nvfp4-format weight to BF16 on CPU.
//   weight_u8:    U8       [out, in/2] — packed fp4 (HIGH nibble = even col, LOW = odd)
//   weight_scale: F8_E4M3  [out, in/16] — per-block scale (block_size = 16)
//   global_scale: F32 scalar (weight_scale_2)
//
// Per ComfyUI/comfy/float.py: quantize divides by (per_tensor_scale * block_scale_fp8),
// so dequant multiplies them back: x = fp4_val * block_scale * global_scale.
// FP4_E2M1 LUT: {0, 0.5, 1, 1.5, 2, 3, 4, 6} with sign bit 8..15 flipping signs.
torch::Tensor dequant_nvfp4_to_bf16(const torch::Tensor& weight_u8,
                                    const torch::Tensor& weight_scale_fp8,
                                    float global_scale,
                                    int64_t expected_in_dim)
{
    static const float kFp4Lut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };

    const auto out_dim = weight_u8.size(0);
    const auto in_half = weight_u8.size(1);
    if (in_half * 2 != expected_in_dim) {
        throw std::runtime_error("nvfp4: packed inner dim " + std::to_string(in_half) +
                                 "*2 != expected " + std::to_string(expected_in_dim));
    }
    const auto scale_blocks = weight_scale_fp8.size(1);
    const auto block_size = expected_in_dim / scale_blocks;
    if (block_size * scale_blocks != expected_in_dim) {
        throw std::runtime_error("nvfp4: in_dim not divisible by scale_blocks");
    }

    // Unpack nibbles. HIGH = even col (2i), LOW = odd col (2i+1).
    auto u8_long = weight_u8.to(torch::kLong);
    auto high = u8_long.bitwise_right_shift(4).bitwise_and(0x0F);  // [out, in/2]
    auto low  = u8_long.bitwise_and(0x0F);                         // [out, in/2]

    // LUT on CPU.
    auto lut = torch::from_blob(
        const_cast<float*>(kFp4Lut), {16},
        torch::TensorOptions().dtype(torch::kFloat32)
    ).clone();

    auto fp_even = lut.index_select(0, high.flatten()).view({out_dim, in_half});
    auto fp_odd  = lut.index_select(0, low.flatten()).view({out_dim, in_half});

    // Interleave even/odd columns: result[r, 2i] = fp_even[r,i], result[r, 2i+1] = fp_odd[r,i].
    auto stacked = torch::stack({fp_even, fp_odd}, /*dim=*/-1);    // [out, in/2, 2]
    auto fp32 = stacked.contiguous().view({out_dim, expected_in_dim});

    // Per-block scale broadcast: [out, scale_blocks] -> [out, in_dim].
    auto scale_f32 = weight_scale_fp8.to(torch::kFloat32);          // [out, scale_blocks]
    auto scale_expanded = scale_f32.unsqueeze(-1)
                                   .expand({out_dim, scale_blocks, block_size})
                                   .reshape({out_dim, expected_in_dim});

    fp32.mul_(scale_expanded).mul_(global_scale);
    return fp32.to(torch::kBFloat16);
}

// Stream a single Qwen3DecoderLayer in: allocate GPU storage for each of its
// params, then for each one either dequant-load from fp8+scale or direct-load
// from bf16. Keys in the file: "model.layers.{idx}.{tail}".
void stream_load_qwen_layer(torch::nn::Module& layer, int layer_idx,
                            const Qwen3StreamingSource& src)
{
    torch::NoGradGuard ng;

    const std::string prefix = "model.layers." + std::to_string(layer_idx) + ".";

    for (auto& kv : layer.named_parameters(/*recurse=*/true)) {
        auto& dst = kv.value();
        if (!dst.defined() || dst.numel() == 0) continue;
        const std::string file_key = prefix + kv.key();

        auto entry = src.file->get(file_key);
        if (!entry) {
            spdlog::warn("Qwen3 stream layer {}: {} MISSING in file", layer_idx, file_key);
            continue;
        }

        // Allocate GPU storage of the original (model-expected) shape, target dtype.
        auto tdt = at::isFloatingType(dst.scalar_type()) ? src.dtype : dst.scalar_type();
        dst.set_data(at::empty(dst.sizes(),
                               at::TensorOptions().device(src.device).dtype(tdt)));
        const auto dst_sizes = dst.sizes();

        // ---- NVFP4 path: weight_scale_2 (F32 scalar) exists → packed fp4 in U8.
        const auto scale_entry = src.file->get(file_key + "_scale");
        const auto scale2_entry = src.file->get(file_key + "_scale_2");
        if (entry->dtype == "U8" && scale_entry && scale2_entry) {
            auto u8_cpu     = src.file->materialize(file_key);
            auto scale_cpu  = src.file->materialize(file_key + "_scale");      // F8_E4M3 [out, in/16]
            auto scale2_cpu = src.file->materialize(file_key + "_scale_2");    // F32 scalar
            const float gscale = scale2_cpu.to(torch::kFloat32).item<float>();
            if (dst_sizes.size() != 2) {
                throw std::runtime_error("nvfp4: expected 2D weight at " + file_key);
            }
            auto bf16_cpu = dequant_nvfp4_to_bf16(u8_cpu, scale_cpu, gscale, dst_sizes[1]);
            if (bf16_cpu.sizes() != dst_sizes) {
                std::string ds, bs;
                for (auto d : dst_sizes)        { ds += std::to_string(d) + "x"; }
                for (auto d : bf16_cpu.sizes()) { bs += std::to_string(d) + "x"; }
                spdlog::error("Qwen3 stream layer {}: NVFP4 dequant size mismatch '{}' dst=[{}] bf16=[{}]",
                              layer_idx, kv.key(), ds, bs);
                throw std::runtime_error("qwen3 nvfp4 dequant size mismatch on " + file_key);
            }
            dst.data().copy_(bf16_cpu, /*non_blocking=*/true);
            continue;
        }

        // ---- FP8 path: F8_E4M3 weight + F32 scalar scale (per-tensor scale).
        if (entry->dtype == "F8_E4M3" && scale_entry && src.is_fp8_mixed) {
            auto fp8_cpu   = src.file->materialize(file_key);
            auto sc_cpu    = src.file->materialize(file_key + "_scale");
            // Validate shape matches the model param.
            if (fp8_cpu.sizes() != dst_sizes) {
                std::string ds, fs;
                for (auto d : dst_sizes)       { ds += std::to_string(d) + "x"; }
                for (auto d : fp8_cpu.sizes()) { fs += std::to_string(d) + "x"; }
                spdlog::error("Qwen3 stream layer {}: FP8 shape mismatch '{}' dst=[{}] file=[{}]",
                              layer_idx, kv.key(), ds, fs);
                throw std::runtime_error("qwen3 fp8 shape mismatch on " + file_key);
            }
            const float scale = sc_cpu.to(torch::kFloat32).item<float>();
            auto bf16_cpu = fp8_cpu.to(torch::kFloat32).mul_(scale).to(torch::kBFloat16);
            dst.data().copy_(bf16_cpu, /*non_blocking=*/true);
            continue;
        }

        // ---- Direct load (BF16, F32, norms, etc.) — must match dst shape.
        auto cpu = src.file->materialize(file_key);
        if (cpu.sizes() != dst_sizes) {
            std::string ds, cs;
            for (auto d : dst_sizes)   { ds += std::to_string(d) + "x"; }
            for (auto d : cpu.sizes()) { cs += std::to_string(d) + "x"; }
            spdlog::error("Qwen3 stream layer {}: DIRECT shape mismatch '{}' dst=[{}] file=[{}] dtype={}",
                          layer_idx, kv.key(), ds, cs, entry->dtype);
            throw std::runtime_error("qwen3 direct-load shape mismatch on " + file_key);
        }
        if (cpu.scalar_type() != dst.scalar_type()) {
            cpu = cpu.to(dst.scalar_type());
        }
        dst.data().copy_(cpu, /*non_blocking=*/true);
    }
    if (src.device.is_cuda()) {
        auto stream = at::cuda::getCurrentCUDAStream(src.device.index());
        cudaStreamSynchronize(stream.stream());
    }
}

void stream_unload_qwen_layer(torch::nn::Module& layer) {
    torch::NoGradGuard ng;
    for (auto& kv : layer.named_parameters(/*recurse=*/true)) {
        auto& t = kv.value();
        if (!t.defined() || t.numel() == 0) continue;
        // Re-seat onto lazy-mmap CPU storage of same shape; the old GPU
        // storage drops as soon as no other tensor references it.
        t.set_data(at::empty(t.sizes(),
                             at::TensorOptions().device(torch::kCPU).dtype(t.scalar_type())));
    }
}

}  // namespace

namespace {

// HF GPT-style rotary embedding: split last dim into two halves and rotate
// pairwise. We split last dim into half-1 + half-2, and rotate
//   out_a = x_a * cos - x_b * sin
//   out_b = x_a * sin + x_b * cos
// Where (x_a, x_b) = x.split(half, dim=-1).
torch::Tensor apply_rope(const torch::Tensor& x,
                         const torch::Tensor& cos,
                         const torch::Tensor& sin)
{
    // x: [B, H, T, D]. cos/sin: [T, D].
    auto cos_b = cos.unsqueeze(0).unsqueeze(0);  // [1, 1, T, D]
    auto sin_b = sin.unsqueeze(0).unsqueeze(0);
    const auto D = x.size(-1);
    auto x_a = x.slice(-1, 0, D / 2);
    auto x_b = x.slice(-1, D / 2, D);
    // rotate_half(x) == cat([-x_b, x_a], -1)
    auto rotated = torch::cat({-x_b, x_a}, /*dim=*/-1);
    return x * cos_b + rotated * sin_b;
}

}  // namespace

// ---------- Qwen3Attention ----------

Qwen3AttentionImpl::Qwen3AttentionImpl(int hidden_size, int num_heads,
                                       int num_kv_heads, int head_dim,
                                       double /*rope_theta*/)
    : hidden_(hidden_size), num_heads_(num_heads), num_kv_heads_(num_kv_heads),
      head_dim_(head_dim)
{
    const int q_out = num_heads_ * head_dim_;
    const int kv_out = num_kv_heads_ * head_dim_;
    q_proj = register_module("q_proj", foxburrow::nn::Linear(hidden_, q_out, /*bias=*/false));
    k_proj = register_module("k_proj", foxburrow::nn::Linear(hidden_, kv_out, /*bias=*/false));
    v_proj = register_module("v_proj", foxburrow::nn::Linear(hidden_, kv_out, /*bias=*/false));
    o_proj = register_module("o_proj", foxburrow::nn::Linear(q_out, hidden_, /*bias=*/false));
    q_norm = register_module("q_norm", RMSNorm(head_dim_, /*eps=*/1e-6));
    k_norm = register_module("k_norm", RMSNorm(head_dim_, /*eps=*/1e-6));
}

torch::Tensor Qwen3AttentionImpl::forward(const torch::Tensor& x,
                                          const torch::Tensor& cos,
                                          const torch::Tensor& sin)
{
    const auto B = x.size(0);
    const auto T = x.size(1);

    auto q = q_proj->forward(x).view({B, T, num_heads_, head_dim_});       // [B, T, Hq, D]
    auto k = k_proj->forward(x).view({B, T, num_kv_heads_, head_dim_});    // [B, T, Hkv, D]
    auto v = v_proj->forward(x).view({B, T, num_kv_heads_, head_dim_});

    // Per-head RMSNorm on q/k (applied on last dim D before RoPE).
    q = q_norm->forward(q);
    k = k_norm->forward(k);

    // [B, T, H, D] -> [B, H, T, D]
    q = q.transpose(1, 2);
    k = k.transpose(1, 2);
    v = v.transpose(1, 2);

    // RoPE on q and k.
    q = apply_rope(q, cos, sin);
    k = apply_rope(k, cos, sin);

    // GQA: repeat KV heads to match Q heads.
    if (num_heads_ != num_kv_heads_) {
        const int repeat = num_heads_ / num_kv_heads_;
        k = k.repeat_interleave(repeat, /*dim=*/1);
        v = v.repeat_interleave(repeat, /*dim=*/1);
    }

    // SDPA (no causal mask — encoding doesn't need causality for our use).
    // Actually: Qwen3 was trained as a causal LM. For text encoding for
    // diffusion, both diffusers' usage and Z-Image expect the standard
    // causal mask. We pass is_causal=true.
    auto attn = at::scaled_dot_product_attention(
        q, k, v, /*attn_mask=*/{}, /*dropout_p=*/0.0, /*is_causal=*/true);

    attn = attn.transpose(1, 2).contiguous().view({B, T, num_heads_ * head_dim_});
    return o_proj->forward(attn);
}

// ---------- Qwen3MLP ----------

Qwen3MLPImpl::Qwen3MLPImpl(int hidden_size, int intermediate_size) {
    gate_proj = register_module("gate_proj", foxburrow::nn::Linear(hidden_size, intermediate_size, /*bias=*/false));
    up_proj   = register_module("up_proj",   foxburrow::nn::Linear(hidden_size, intermediate_size, /*bias=*/false));
    down_proj = register_module("down_proj", foxburrow::nn::Linear(intermediate_size, hidden_size, /*bias=*/false));
}

torch::Tensor Qwen3MLPImpl::forward(const torch::Tensor& x) {
    auto g = torch::silu(gate_proj->forward(x));
    auto u = up_proj->forward(x);
    return down_proj->forward(g * u);
}

// ---------- Qwen3DecoderLayer ----------

Qwen3DecoderLayerImpl::Qwen3DecoderLayerImpl(int hidden_size, int intermediate_size,
                                             int num_heads, int num_kv_heads,
                                             int head_dim, double rope_theta)
{
    self_attn = register_module("self_attn",
        Qwen3Attention(hidden_size, num_heads, num_kv_heads, head_dim, rope_theta));
    mlp = register_module("mlp", Qwen3MLP(hidden_size, intermediate_size));
    input_layernorm = register_module("input_layernorm", RMSNorm(hidden_size, /*eps=*/1e-6));
    post_attention_layernorm = register_module("post_attention_layernorm", RMSNorm(hidden_size, /*eps=*/1e-6));
}

torch::Tensor Qwen3DecoderLayerImpl::forward(const torch::Tensor& x,
                                             const torch::Tensor& cos,
                                             const torch::Tensor& sin)
{
    auto h = x + self_attn->forward(input_layernorm->forward(x), cos, sin);
    h = h + mlp->forward(post_attention_layernorm->forward(h));
    return h;
}

// ---------- Qwen3Model ----------

Qwen3ModelImpl::Qwen3ModelImpl(int vocab_size, int hidden_size, int num_layers,
                               int num_heads, int num_kv_heads, int head_dim,
                               int intermediate_size, double rope_theta, int max_pos)
    : num_layers_(num_layers), head_dim_(head_dim), max_pos_(max_pos),
      rope_theta_(rope_theta)
{
    embed_tokens = register_module("embed_tokens",
        foxburrow::nn::Embedding(vocab_size, hidden_size));
    layers = register_module("layers", torch::nn::ModuleList());
    for (int i = 0; i < num_layers; ++i) {
        layers->push_back(Qwen3DecoderLayer(hidden_size, intermediate_size,
                                            num_heads, num_kv_heads, head_dim, rope_theta));
    }
    norm = register_module("norm", RMSNorm(hidden_size, /*eps=*/1e-6));
}

void Qwen3ModelImpl::build_freqs_(int seq_len, torch::Device device, c10::ScalarType dtype) {
    if (cached_cos_.defined() && cached_cos_.size(0) >= seq_len &&
        cached_cos_.device() == device && cached_cos_.scalar_type() == dtype)
    {
        return;
    }
    // Standard RoPE: theta^-(2i/D) for i in [0, D/2).
    const int D = head_dim_;
    auto inv_freq = torch::arange(0, D, 2, torch::TensorOptions().dtype(torch::kFloat32).device(device))
                        .div(static_cast<float>(D));
    inv_freq = torch::pow(static_cast<float>(rope_theta_), -inv_freq);
    // positions: [seq_len]
    auto pos = torch::arange(seq_len, torch::TensorOptions().dtype(torch::kFloat32).device(device));
    auto freqs = pos.unsqueeze(1) * inv_freq.unsqueeze(0);   // [T, D/2]
    // HF Qwen does cat([freqs, freqs], dim=-1) to match the rotate_half layout.
    auto emb = torch::cat({freqs, freqs}, /*dim=*/-1);       // [T, D]
    cached_cos_ = emb.cos().to(dtype);
    cached_sin_ = emb.sin().to(dtype);
}

torch::Tensor Qwen3ModelImpl::encode_penultimate(const torch::Tensor& input_ids) {
    if (input_ids.dim() != 2) {
        throw std::invalid_argument("Qwen3: input_ids must be [B, T]");
    }
    const auto B = input_ids.size(0);
    const auto T = input_ids.size(1);
    auto device = input_ids.device();

    // Embeddings.
    auto h = embed_tokens->forward(input_ids);  // [B, T, hidden]

    // RoPE freqs (in the embedding's dtype, on the embedding's device).
    build_freqs_(static_cast<int>(T), device, h.scalar_type());
    auto cos = cached_cos_.slice(0, 0, T);
    auto sin = cached_sin_.slice(0, 0, T);

    // Modern HF transformers' output_hidden_states is
    //   (embed, layer0_out, ..., layerN-1_out, final_norm_out)
    // so hidden_states[-2] = layerN-1_out (output of the final decoder layer,
    // BEFORE final norm). We therefore run ALL layers and skip self->norm.
    const auto N = layers->size();
    for (std::size_t i = 0; i < N; ++i) {
        auto& block = *layers[i];
        if (streamer_.enabled()) {
            stream_load_qwen_layer(block, static_cast<int>(i), streamer_);
        }
        h = block.as<Qwen3DecoderLayerImpl>()->forward(h, cos, sin);
        if (streamer_.enabled()) {
            stream_unload_qwen_layer(block);
        }
    }
    (void)B;
    return h;
}

}  // namespace foxburrow
