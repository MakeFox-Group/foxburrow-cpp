#pragma once

// Gemma 4 26B-A4B text model: configuration, weights, and the reference
// forward pass (LLM_DESIGN §2A).
//
// The reference path is the engine's full-precision baseline (§8): W4A16 with
// every int4 matrix dequantised exactly (q x scale), bf16 activations, fp32
// norms / softmax / attention arithmetic, and a bf16 KV cache. Every faster
// path -- the paged engine, the hand-written kernels, fp8 KV -- is measured
// against it, and it is measured against vLLM and Hugging Face.
//
// Weights may come from any loader: Gemma4Weights is a plain container of
// device tensors. load_gemma4_weights_direct() reads the checkpoint shard by
// shard for check tools; the LLM seat loads through the staging ring (A.3).

#include <torch/torch.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace foxburrow::gemma4 {

struct TextConfig {
    int layers = 30;
    int hidden = 2816;
    int heads = 16;
    int sliding_kv_heads = 8;
    int sliding_head_dim = 256;
    int global_kv_heads = 2;
    int global_head_dim = 512;
    int window = 1024;
    int dense_intermediate = 2112;
    int experts = 128;
    int expert_intermediate = 704;
    int top_k = 8;
    int vocab = 262144;
    double sliding_theta = 1e4;
    double global_theta = 1e6;
    double global_rotary_fraction = 0.25;
    double rms_eps = 1e-6;
    double final_softcap = 30.0;
    std::vector<bool> global_layer;   // per layer: full attention (k = v projection)

    // Reads text_config and refuses any value this engine does not implement.
    static TextConfig from_checkpoint(const std::filesystem::path& dir);
};

// A linear layer y = x W^T, W [out, in]: int4 groups of 32 along `in`
// (compressed-tensors pack-quantized: int32 [out, in/8] holding nibble q+8 of
// element 8j+n at bits 4n; bf16 scales [out, in/32]) or a bf16 matrix.
struct Linear {
    torch::Tensor packed;   // int32, int4 form only
    torch::Tensor scales;   // bf16, int4 form only
    torch::Tensor dense;    // bf16, full-precision form only
    std::int64_t out = 0, in = 0;
    bool int4() const { return packed.defined(); }
    std::size_t bytes() const;
};

struct Layer {
    bool global = false;
    Linear q, k, v, o;            // v is empty on global layers (k = v projection)
    // q, k and v (q and k on a global layer) stacked, as are gate and up: one
    // GEMV launch for each set on few tokens. In int4 form only; q, k, v,
    // gate and up are then views of these rows (counted there, not here).
    Linear qkv, gate_up;
    torch::Tensor q_norm, k_norm; // [head_dim]
    torch::Tensor input_norm, post_attention_norm;
    torch::Tensor pre_ffw_norm, post_ffw_norm, post_ffw_norm_1, pre_ffw_norm_2, post_ffw_norm_2;
    Linear gate, up, down;        // the dense MLP
    torch::Tensor router_proj;    // bf16 [experts, hidden]
    torch::Tensor router_scale;   // bf16 [hidden]
    torch::Tensor per_expert_scale; // bf16 [experts]
    // Experts stacked, gate and up together: int4 [E, 2*inter, hidden/8] with
    // scales [E, 2*inter, hidden/32]; down int4 [E, hidden, inter/8] with
    // scales [E, hidden, inter/32]; all four in the expert layout
    // (gemma4_gemv.hpp: to_expert_layout).
    torch::Tensor experts_gate_up_packed, experts_gate_up_scales;
    torch::Tensor experts_down_packed, experts_down_scales;
    float layer_scalar = 1.0f;
};

struct Weights {
    TextConfig config;
    Linear embed;                 // int4 [vocab, hidden]: the embedding table and the tied LM head
    torch::Tensor final_norm;
    std::vector<Layer> layers;
    torch::Tensor vision_projection;   // bf16 [hidden, 1152], applied to rmsnorm_noweight(soft tokens)
    std::size_t device_bytes() const;
};

// Check tools: read the checkpoint directly onto `device`. The embedding table
// is stored bf16 in the checkpoint and recovered onto its int4 QAT grid here
// (quantize_q4_0_grid), as the engine always serves it.
Weights load_gemma4_weights_direct(const std::filesystem::path& dir, torch::Device device);

// One QAT int4 grid recovery for a bf16 matrix [out, in], in = 32k: the
// largest |w| of each group is k x scale for some k in 1..8; the first k that
// puts every weight of the group on a multiple wins, refined by least squares.
// Groups no k fits fall back to the q4_0 rule (scale = signed max / -8).
// Returns {packed int32 [out, in/8], scales bf16 [out, in/32]} and counts the
// groups found on the grid. Bit-identical to ~/quant/q4_0_convert.py.
struct Q4Result { torch::Tensor packed, scales; std::int64_t groups = 0, on_grid = 0; };
Q4Result quantize_q4_0_grid(const torch::Tensor& weight);

// Dequantise an int4 matrix (or a stack of them: leading dims are kept). On
// the card one kernel (dequantize_int4_cuda); elsewhere the op chain of
// dequantize_int4_reference, which the kernel matches bit for bit.
torch::Tensor dequantize_int4(const torch::Tensor& packed, const torch::Tensor& scales);
torch::Tensor dequantize_int4_reference(const torch::Tensor& packed, const torch::Tensor& scales);

// One sequence's bf16 KV cache for the reference path: keys after their norm
// and RoPE, values after v_norm, for every position (sliding layers mask the
// window rather than dropping it).
struct ReferenceCache {
    std::vector<torch::Tensor> k, v;   // per layer [capacity, kv_heads, head_dim]
    std::int64_t length = 0;
    std::int64_t capacity = 0;
};

class ReferenceModel {
public:
    explicit ReferenceModel(const Weights& weights);

    ReferenceCache new_cache(std::int64_t capacity) const;

    // Runs `ids` at positions cache.length.. and appends them to the cache.
    // Returns the final hidden states [T, hidden] (bf16, after the final
    // norm), or, with `logits`, the soft-capped logits [T, vocab] (fp32).
    torch::Tensor forward(std::span<const std::int32_t> ids, ReferenceCache& cache, bool logits = true) const;

    // Soft-capped logits for hidden states [T, hidden].
    torch::Tensor logits(const torch::Tensor& hidden) const;

    // Per-layer residual stream after each layer, for activation parity.
    void set_trace(std::vector<torch::Tensor>* trace) { trace_ = trace; }

private:
    const Weights& w_;
    torch::Tensor sliding_inv_freq_, global_inv_freq_;   // fp32 [head_dim / 2]
    std::vector<torch::Tensor>* trace_ = nullptr;

    torch::Tensor embed(std::span<const std::int32_t> ids) const;
    torch::Tensor attention(const Layer& layer, std::size_t index, const torch::Tensor& x,
                            ReferenceCache& cache, std::int64_t start) const;
};

}  // namespace foxburrow::gemma4
