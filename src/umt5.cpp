#include "foxburrow/umt5.hpp"

#include "foxburrow/fp8_native.hpp"

#include <c10/cuda/CUDAStream.h>   // bucket cache is keyed by stream (GPU-split)
#include <spdlog/spdlog.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace foxburrow {

namespace {

// Most-negative finite value of `dt`, used as the additive padding-mask fill.
// ComfyUI uses -torch.finfo(x.dtype).max (NOT -inf) so that a fully-masked row
// still softmaxes to something finite; we match it exactly.
double neg_max_for(c10::ScalarType dt) {
    switch (dt) {
        case torch::kFloat16:  return -65504.0;
        case torch::kBFloat16: return -3.3895313892515355e38;   // finfo(bf16).max
        default:               return -static_cast<double>(std::numeric_limits<float>::max());
    }
}

// Wan's fp16_clamp: only fp16 can overflow to inf across the residual chain of
// a 24-layer umT5-XXL (activations reach into the tens of thousands). bf16/fp32
// have the exponent range to spare, so this is a no-op for them.
torch::Tensor fp16_clamp(torch::Tensor x) {
    if (x.scalar_type() != torch::kFloat16) return x;
    const double clamp = 65504.0 - 1000.0;
    return x.clamp(-clamp, clamp);
}

// Split "a.b.c.weight" → "a.b.c". Returns empty if there is no dot.
std::string strip_last_component(const std::string& key) {
    const auto dot = key.rfind('.');
    return dot == std::string::npos ? std::string{} : key.substr(0, dot);
}

}  // namespace

// ===========================================================================
// T5LayerNorm — RMSNorm, no mean subtraction, no bias.
// ===========================================================================

torch::Tensor T5LayerNormImpl::forward(const torch::Tensor& x) {
    // Variance in fp32 (Wan's `x.float().pow(2).mean(-1)`). ComfyUI accumulates
    // in the activation dtype; fp32 is the safer of the two and is required in
    // practice because umT5 activations square straight past fp16's range.
    const auto out_dt = weight.scalar_type();
    auto x32 = x.to(torch::kFloat32);
    auto rms = torch::rsqrt(x32.pow(2).mean(-1, /*keepdim=*/true) + eps_);
    return (x32 * rms).to(out_dt) * weight;
}

// ===========================================================================
// T5RelativeBias
// ===========================================================================

torch::Tensor T5RelativeBiasImpl::relative_position_bucket(
    const torch::Tensor& relative_position,
    bool bidirectional,
    int64_t num_buckets,
    int64_t max_distance)
{
    // Mesh-TensorFlow bucketing, transcribed 1:1 from
    // ComfyUI T5Attention._relative_position_bucket (identical to Wan's
    // T5RelativeEmbedding._relative_position_bucket).
    torch::Tensor rel_buckets;
    torch::Tensor rp = relative_position;
    int64_t nb = num_buckets;

    if (bidirectional) {
        nb = num_buckets / 2;
        rel_buckets = (rp > 0).to(torch::kLong) * nb;
        rp = torch::abs(rp);
    } else {
        rel_buckets = torch::zeros_like(rp);
        rp = -torch::min(rp, torch::zeros_like(rp));
    }
    // rp is now in [0, inf).

    const int64_t max_exact = nb / 2;
    auto is_small = rp < max_exact;

    // Log-spaced buckets for the far half. rp == 0 produces -inf here, but it
    // is always selected away by `is_small` (0 < max_exact) — same as upstream.
    auto rp_large = max_exact +
        (torch::log(rp.to(torch::kFloat32) / static_cast<double>(max_exact)) /
         std::log(static_cast<double>(max_distance) / static_cast<double>(max_exact)) *
         static_cast<double>(nb - max_exact)).to(torch::kLong);
    rp_large = torch::min(rp_large, torch::full_like(rp_large, nb - 1));

    return rel_buckets + torch::where(is_small, rp, rp_large);
}

torch::Tensor T5RelativeBiasImpl::forward(int64_t q_len, int64_t k_len) {
    const auto device = weight.device();

    // Keyed by (device, STREAM, q_len, k_len) under a mutex — the same pattern
    // dit_common and s3_dit already use for their RoPE tables, and for the same
    // reason. This module is a SHARED per-card copy: with parallel_stages > 1
    // two lanes forward it concurrently on different streams. The old plain
    // members were both a data race on the tensor handle AND a cross-stream
    // hazard — a peer could consume the cached buckets before the arange /
    // bucket kernels that built them had run on the other lane's stream.
    torch::Tensor buckets;
    {
        const std::int64_t stream_key = device.is_cuda()
            ? static_cast<std::int64_t>(c10::cuda::getCurrentCUDAStream(
                  static_cast<c10::DeviceIndex>(device.index())).id())
            : 0;
        const BucketKey key{static_cast<std::int8_t>(device.index()),
                            stream_key, q_len, k_len};
        std::lock_guard<std::mutex> lk(buckets_->mu);
        auto& cache = buckets_->map;
        auto it = cache.find(key);
        if (it == cache.end()) {
            auto opts = torch::TensorOptions().dtype(torch::kLong).device(device);
            auto context_position = torch::arange(q_len, opts).unsqueeze(1);   // [Lq, 1]
            auto memory_position  = torch::arange(k_len, opts).unsqueeze(0);   // [1, Lk]
            auto relative_position = memory_position - context_position;       // [Lq, Lk]
            it = cache.emplace(key,
                     relative_position_bucket(relative_position, bidirectional_,
                                              num_buckets_, max_distance_)).first;
            // Bounded: geometry-derived keys, so an unbounded map would grow
            // with request diversity. A forward only ever needs the current
            // (q_len, k_len) per stream.
            if (cache.size() > 16) {
                for (auto i = cache.begin(); i != cache.end(); ) {
                    if (i != it) i = cache.erase(i); else ++i;
                }
            }
        }
        buckets = it->second;   // by-value handle; safe once the lock drops
    }

    // [Lq, Lk] → [Lq, Lk, H] → [1, H, Lq, Lk]
    auto values = at::embedding(weight, buckets, /*padding_idx=*/-1,
                                /*scale_grad_by_freq=*/false, /*sparse=*/false);
    return values.permute({2, 0, 1}).unsqueeze(0).contiguous();
}

// ===========================================================================
// T5Attention
// ===========================================================================

T5AttentionImpl::T5AttentionImpl(const UmT5Config& cfg, bool with_relative_bias)
    : num_heads_(cfg.num_heads), head_dim_(cfg.d_kv), inner_dim_(cfg.inner_dim())
{
    q = register_module("q", foxburrow::nn::Linear(cfg.d_model, inner_dim_, /*bias=*/false));
    k = register_module("k", foxburrow::nn::Linear(cfg.d_model, inner_dim_, /*bias=*/false));
    v = register_module("v", foxburrow::nn::Linear(cfg.d_model, inner_dim_, /*bias=*/false));
    o = register_module("o", foxburrow::nn::Linear(inner_dim_, cfg.d_model, /*bias=*/false));

    if (with_relative_bias) {
        relative_attention_bias = register_module(
            "relative_attention_bias",
            T5RelativeBias(cfg.num_buckets, cfg.num_heads,
                           /*bidirectional=*/true, cfg.max_distance));
    }
}

torch::Tensor T5AttentionImpl::forward(const torch::Tensor& x,
                                       const torch::Tensor& attn_bias,
                                       const torch::Tensor& pos_bias)
{
    const auto B = x.size(0);
    const auto L = x.size(1);

    auto qh = q->forward(x).view({B, L, num_heads_, head_dim_}).transpose(1, 2);
    auto kh = k->forward(x).view({B, L, num_heads_, head_dim_}).transpose(1, 2);
    auto vh = v->forward(x).view({B, L, num_heads_, head_dim_}).transpose(1, 2);

    // umT5: this layer owns its own table, so it recomputes the bias and
    // overrides whatever came down the chain. (shared_pos stacks pass the
    // layer-0 bias in via `pos_bias` and only layer 0 has a table.)
    torch::Tensor bias = pos_bias;
    if (!relative_attention_bias.is_empty()) {
        bias = relative_attention_bias->forward(L, L).to(qh.scalar_type());
        last_pos_bias = bias;
    }

    // Combine the additive padding mask with the position bias, exactly as
    // ComfyUI does (`mask = mask + past_bias`).
    torch::Tensor mask;
    if (attn_bias.defined() && bias.defined()) {
        mask = attn_bias.to(qh.scalar_type()) + bias;
    } else if (attn_bias.defined()) {
        mask = attn_bias.to(qh.scalar_type());
    } else if (bias.defined()) {
        mask = bias;
    }

    // T5 uses NO 1/sqrt(head_dim) — the scale is folded into the weights.
    // ComfyUI expresses this by pre-scaling k by sqrt(head_dim) so SDPA's
    // implicit 1/sqrt(head_dim) cancels; passing scale=1.0 is the same math.
    std::optional<at::Tensor> mask_opt;
    if (mask.defined()) mask_opt = mask;
    auto attn = at::scaled_dot_product_attention(
        qh, kh, vh, mask_opt, /*dropout_p=*/0.0, /*is_causal=*/false,
        /*scale=*/1.0);

    attn = attn.transpose(1, 2).contiguous().view({B, L, inner_dim_});
    return o->forward(attn);
}

// ===========================================================================
// T5DenseGatedActDense — gated GELU (tanh approximation)
// ===========================================================================

T5DenseGatedActDenseImpl::T5DenseGatedActDenseImpl(const UmT5Config& cfg) {
    wi_0 = register_module("wi_0", foxburrow::nn::Linear(cfg.d_model, cfg.d_ff, /*bias=*/false));
    wi_1 = register_module("wi_1", foxburrow::nn::Linear(cfg.d_model, cfg.d_ff, /*bias=*/false));
    wo   = register_module("wo",   foxburrow::nn::Linear(cfg.d_ff, cfg.d_model, /*bias=*/false));
}

torch::Tensor T5DenseGatedActDenseImpl::forward(const torch::Tensor& x) {
    // gelu_pytorch_tanh per umt5_config_xxl.json's dense_act_fn; Wan hand-rolls
    // the same 0.5x(1+tanh(sqrt(2/pi)(x+0.044715x^3))) formula.
    auto hidden_gelu   = at::gelu(wi_0->forward(x), "tanh");
    auto hidden_linear = wi_1->forward(x);
    return wo->forward(hidden_gelu * hidden_linear);
}

// ===========================================================================
// block sublayers
// ===========================================================================

T5LayerSelfAttentionImpl::T5LayerSelfAttentionImpl(const UmT5Config& cfg,
                                                   bool with_relative_bias)
{
    SelfAttention = register_module("SelfAttention", T5Attention(cfg, with_relative_bias));
    layer_norm    = register_module("layer_norm",    T5LayerNorm(cfg.d_model, cfg.eps));
}

torch::Tensor T5LayerSelfAttentionImpl::forward(const torch::Tensor& x,
                                                const torch::Tensor& attn_bias,
                                                const torch::Tensor& pos_bias)
{
    return fp16_clamp(x + SelfAttention->forward(layer_norm->forward(x), attn_bias, pos_bias));
}

T5LayerFFImpl::T5LayerFFImpl(const UmT5Config& cfg) {
    DenseReluDense = register_module("DenseReluDense", T5DenseGatedActDense(cfg));
    layer_norm     = register_module("layer_norm",     T5LayerNorm(cfg.d_model, cfg.eps));
}

torch::Tensor T5LayerFFImpl::forward(const torch::Tensor& x) {
    return fp16_clamp(x + DenseReluDense->forward(layer_norm->forward(x)));
}

// ===========================================================================
// T5Block
// ===========================================================================

T5BlockImpl::T5BlockImpl(const UmT5Config& cfg, bool with_relative_bias) {
    // The ModuleList is what produces the `layer.0` / `layer.1` key segments.
    layer = register_module("layer", torch::nn::ModuleList());
    self_attn_ = T5LayerSelfAttention(cfg, with_relative_bias);
    ff_        = T5LayerFF(cfg);
    layer->push_back(self_attn_);
    layer->push_back(ff_);
}

torch::Tensor T5BlockImpl::forward(const torch::Tensor& x,
                                   const torch::Tensor& attn_bias,
                                   const torch::Tensor& pos_bias)
{
    auto h = self_attn_->forward(x, attn_bias, pos_bias);
    last_pos_bias = self_attn_->SelfAttention->last_pos_bias;
    return ff_->forward(h);
}

// ===========================================================================
// T5Stack
// ===========================================================================

T5StackImpl::T5StackImpl(const UmT5Config& cfg) : cfg_(cfg) {
    TORCH_CHECK(cfg.gated_act,
                "UmT5: only the gated-GELU FFN is implemented (umT5/T5-v1.1); "
                "set gated_act=true");
    TORCH_CHECK(cfg.d_kv * cfg.num_heads == cfg.inner_dim(),
                "UmT5: d_kv * num_heads must equal inner_dim");

    block = register_module("block", torch::nn::ModuleList());
    for (int64_t i = 0; i < cfg.num_layers; ++i) {
        // umT5 (shared_pos == false): EVERY layer owns a bias table.
        // shared_pos == true reproduces T5-v1.1: table on layer 0 only.
        const bool with_bias = !cfg.shared_pos || (i == 0);
        block->push_back(T5Block(cfg, with_bias));
    }
    final_layer_norm = register_module("final_layer_norm", T5LayerNorm(cfg.d_model, cfg.eps));
}

torch::Tensor T5StackImpl::forward(const torch::Tensor& x, const torch::Tensor& attn_bias) {
    auto h = x;
    torch::Tensor pos_bias;   // only threaded through in the shared_pos case
    for (std::size_t i = 0; i < block->size(); ++i) {
        auto* b = block[i]->as<T5BlockImpl>();
        h = b->forward(h, attn_bias, pos_bias);
        if (b->last_pos_bias.defined()) pos_bias = b->last_pos_bias;
    }
    return final_layer_norm->forward(h);
}

// ===========================================================================
// UmT5Encoder
// ===========================================================================

UmT5EncoderImpl::UmT5EncoderImpl(const UmT5Config& cfg) : cfg_(cfg) {
    shared  = register_module("shared",  foxburrow::nn::Embedding(cfg.vocab_size, cfg.d_model));
    encoder = register_module("encoder", T5Stack(cfg));
}

torch::Tensor UmT5EncoderImpl::forward(const torch::Tensor& ids,
                                       const torch::Tensor& mask)
{
    torch::NoGradGuard ng;

    TORCH_CHECK(ids.dim() == 2, "UmT5: ids must be [B, L]");
    const auto B = ids.size(0);
    const auto L = ids.size(1);

    auto x = shared->forward(ids.to(torch::kLong));   // [B, L, d_model]

    // Additive padding mask, ComfyUI T5Stack.forward:
    //   mask = (1 - attention_mask) broadcast to [B, 1, L, L], then every
    //   nonzero entry replaced by -finfo(dtype).max. Note this masks KEY
    //   columns only; padded QUERY rows still produce output, which is why
    //   zero_out_masked exists.
    torch::Tensor attn_bias;
    if (mask.defined()) {
        TORCH_CHECK(mask.dim() == 2 && mask.size(0) == B && mask.size(1) == L,
                    "UmT5: mask must be [B, L] matching ids");
        auto keep = (mask != 0).view({B, 1, 1, L}).expand({B, 1, L, L});
        attn_bias = torch::zeros({B, 1, L, L},
                        torch::TensorOptions().dtype(x.scalar_type()).device(x.device()))
                        .masked_fill(keep.logical_not(), neg_max_for(x.scalar_type()));
    }

    auto out = encoder->forward(x, attn_bias);

    if (cfg_.zero_out_masked && mask.defined()) {
        out = out * (mask != 0).to(out.scalar_type()).unsqueeze(-1);
    }
    return out;
}

void UmT5EncoderImpl::load(SafetensorsFile& file, torch::Device device,
                           c10::ScalarType dtype)
{
    // HOST-MASTER-FIRST source. A miss against a present master is a REAL miss;
    // falling back to the file would reintroduce the disk read the master exists
    // to remove and hide a mis-built master.
    auto MAT = [&](const std::string& k) -> torch::Tensor {
        if (host_src_) {
            const torch::Tensor* t = host_src_->get(k);
            return t ? *t : torch::Tensor{};
        }
        return file.materialize(k);
    };

    torch::NoGradGuard ng;

    bool want_fp8 = cfg_.prefer_fp8_native && foxburrow::fp8::has_fp8_tensorcores(device);
    fp8_native_ = false;

    // at::_scaled_mm always emits BF16, so the native fp8 path only composes
    // with a bf16 activation dtype: an fp16 norm feeding an fp8 Linear would
    // hand back bf16, and the residual add would silently type-promote the
    // whole stack to fp32. Demote to the dequant path rather than do that.
    if (want_fp8 && dtype != torch::kBFloat16) {
        spdlog::warn("[umt5] dtype={} is incompatible with the native fp8 GEMM "
                     "(it outputs bf16); falling back to fp8→{} dequant",
                     c10::toString(dtype), c10::toString(dtype));
        want_fp8 = false;
    }

    // module-path → LinearImpl*, so the fp8 branch can poke the UNREGISTERED
    // weight_fp8 / weight_scale members. They cannot live in a Parameter:
    // libtorch's Variable set_data() rejects a bf16 → fp8 dtype transition.
    // Same trick as stream_load_qwen_layer().
    std::unordered_map<std::string, foxburrow::nn::LinearImpl*> linears;
    for (auto& mk : named_modules()) {
        if (auto* lin = mk.value()->as<foxburrow::nn::LinearImpl>()) {
            linears.emplace(mk.key(), lin);
        }
    }

    std::size_t n_fp8 = 0, n_direct = 0;

    for (auto& kv : named_parameters(/*recurse=*/true)) {
        auto& dst = kv.value();
        // bias slots on our bias-free Linears are registered undefined.
        if (!dst.defined() || dst.numel() == 0) continue;

        // The module tree mirrors the HF layout, so the parameter name IS the
        // safetensors key — no mapper.
        const std::string& key = kv.key();
        auto entry = file.get(key);
        if (!entry) {
            throw std::runtime_error("umt5: missing key in safetensors: " + key);
        }

        const auto dst_sizes = dst.sizes().vec();

        // ---- Comfy fp8_scaled: F8_E4M3 weight + fp32 scalar `<linear>.scale_weight`.
        //      (Comfy renames it to `weight_scale` only inside convert_old_quants;
        //       on disk it is `scale_weight`.)
        const std::string mod_path  = strip_last_component(key);
        const std::string scale_key = mod_path + ".scale_weight";
        auto scale_entry = file.get(scale_key);

        if (entry->dtype == "F8_E4M3" && scale_entry) {
            auto fp8_cpu = file.materialize(key);
            if (fp8_cpu.sizes().vec() != dst_sizes) {
                throw std::runtime_error("umt5: fp8 shape mismatch on " + key);
            }
            const float scale = file.materialize(scale_key).to(torch::kFloat32).item<float>();

            auto fp8_gpu = at::empty(dst_sizes,
                at::TensorOptions().device(device).dtype(c10::kFloat8_e4m3fn));
            fp8_gpu.copy_(fp8_cpu.pin_memory(), /*non_blocking=*/true);

            foxburrow::nn::LinearImpl* lin = nullptr;
            if (auto it = linears.find(mod_path); it != linears.end()) lin = it->second;

            if (want_fp8 && lin) {
                // NATIVE: keep the fp8 bytes, hand the scale to LinearImpl and
                // let forward() run at::_scaled_mm. ~5.6 GiB of weights instead
                // of ~11.2 GiB at bf16 — the whole reason this is the default
                // for a 5.7 B-param text encoder.
                lin->weight_fp8        = std::move(fp8_gpu);
                lin->weight_scale      = torch::full({1}, scale,
                                             at::TensorOptions().device(device).dtype(torch::kFloat32));
                lin->weight_scale_host = scale;
                lin->fp8_gemm_         = true;
                // Leave calibration ON permanently: LinearImpl's steady-state
                // path reuses a FROZEN activation scale recorded during a
                // calibration gen, which we never run for a text encoder that
                // sees one forward per job. Calibrating mode instead derives a
                // correct per-call dynamic per-tensor amax scale. The extra
                // reduction is negligible next to a 4096×10240 GEMM, and it is
                // the only mode that is right without a calibration pass.
                lin->fp8_calibrating_  = true;
                // Release the (never-read) bf16 Parameter storage.
                dst.set_data(at::empty({0},
                    at::TensorOptions().device(device).dtype(dtype)));
                fp8_native_ = true;
            } else {
                // DEQUANT FALLBACK: W = fp8.to(f32) * scale → dtype, on GPU.
                dst.set_data(at::empty(dst_sizes,
                    at::TensorOptions().device(device).dtype(dtype)));
                dst.data().copy_(fp8_gpu.to(torch::kFloat32).mul_(scale).to(dtype),
                                 /*non_blocking=*/true);
            }
            ++n_fp8;
            continue;
        }

        // ---- Everything else: F16 norms, the shared embedding table, and the
        //      per-layer relative_attention_bias tables.
        auto cpu = file.materialize(key);
        if (cpu.sizes().vec() != dst_sizes) {
            throw std::runtime_error("umt5: shape mismatch on " + key);
        }
        auto tdt = at::isFloatingType(dst.scalar_type()) ? dtype : dst.scalar_type();
        dst.set_data(at::empty(dst_sizes, at::TensorOptions().device(device).dtype(tdt)));
        if (cpu.scalar_type() != tdt) cpu = cpu.to(tdt);
        dst.data().copy_(cpu.contiguous().pin_memory(), /*non_blocking=*/true);
        ++n_direct;
    }

    if (device.is_cuda()) {
        torch::cuda::synchronize(device.index());
    }

    spdlog::info("[umt5] loaded {} fp8 + {} direct tensors ({}), dtype={}",
                 n_fp8, n_direct,
                 fp8_native_ ? "native fp8 GEMM" : "dequant→bf16",
                 c10::toString(dtype));
}

}  // namespace foxburrow
