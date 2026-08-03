#pragma once

#include "foxburrow/weights.hpp"

// foxburrow::UmT5Encoder — the umT5-XXL TEXT ENCODER (encoder stack only,
// no decoder, no cross-attention). This is the text conditioner for Wan 2.2
// video generation.
//
// Ground truth cross-checked against BOTH references, which agree:
//   • ComfyUI  comfy/text_encoders/t5.py + wan.py  (what Comfy actually runs)
//   • Wan 2.2  wan/modules/t5.py                   (official Alibaba impl)
//
// THE umT5 DISTINGUISHING FEATURE
// ------------------------------
// `shared_pos = false`: EVERY encoder layer owns its OWN relative-position
// bias table. (T5 v1.1 / mT5 have exactly one table, on layer 0, whose output
// is threaded through all later layers as `past_bias`.) In ComfyUI this falls
// out of T5Stack's
//     relative_attention_bias = ((not relative_attention) or (i == 0))
// with `relative_attention = (model_type != "umt5")` → False for umT5 → the
// expression is True for every i. The weight file confirms it: all 24 blocks
// carry `...SelfAttention.relative_attention_bias.weight` [32, 64].
// Bucketing is the standard Mesh-TF scheme, bidirectional=true (encoder),
// num_buckets=32, max_distance=128.
//
// ATTENTION SCALING: T5 has NONE. The 1/sqrt(head_dim) is folded into the
// initialization of q. Wan states it outright ("T5 does not use scaling") and
// ComfyUI achieves the same thing by pre-multiplying k by
// (inner_dim / num_heads)**0.5 == sqrt(head_dim) == 8 so that SDPA's built-in
// 1/sqrt(head_dim) cancels exactly. We instead pass `scale = 1.0` to
// at::scaled_dot_product_attention, which is the same math without the extra
// elementwise pass over k.
//
// NORMS: T5-style RMSNorm — no mean subtraction, no bias, eps 1e-6. Variance
// is accumulated in fp32 (Wan's `x.float().pow(2).mean(...)`; ComfyUI does it
// in the activation dtype). fp32 is the strictly-safer of the two and matters
// here: umT5 activations carry large outliers that square into fp16 overflow.
//
// FFN: gated GELU (tanh approximation) —
//     out = wo( gelu_tanh(wi_0(x)) * wi_1(x) )
// Wan spells the same thing as fc1(x) * gate(x) with gate = GELU∘Linear;
// gate→wi_0, fc1→wi_1, fc2→wo.
//
// WEIGHTS: Comfy-Org's `umt5_xxl_fp8_e4m3fn_scaled.safetensors`. Module names
// below are chosen so that named_parameters() reproduces the HF/Comfy
// state-dict keys VERBATIM — no key mapper is needed:
//
//   shared.weight                                                   F16 [256384, 4096]
//   encoder.block.{i}.layer.0.layer_norm.weight                     F16 [4096]
//   encoder.block.{i}.layer.0.SelfAttention.{q,k,v}.weight     F8_E4M3 [4096, 4096]
//   encoder.block.{i}.layer.0.SelfAttention.o.weight           F8_E4M3 [4096, 4096]
//   encoder.block.{i}.layer.0.SelfAttention.relative_attention_bias.weight
//                                                                   F16 [32, 64]
//   encoder.block.{i}.layer.1.layer_norm.weight                     F16 [4096]
//   encoder.block.{i}.layer.1.DenseReluDense.{wi_0,wi_1}.weight F8_E4M3 [10240, 4096]
//   encoder.block.{i}.layer.1.DenseReluDense.wo.weight         F8_E4M3 [4096, 10240]
//   encoder.final_layer_norm.weight                                 F16 [4096]
//
// plus, for every fp8 Linear, a companion fp32 SCALAR at
//   <linear>.scale_weight        F32 []
// (note: `.scale_weight`, NOT `.weight_scale` — Comfy renames it to
// `weight_scale` only when it rewrites the old-quant state dict in
// comfy/utils.py:convert_old_quants). Dequant is
//   W_bf16 = W_fp8.to(bf16) * scale_weight
// The file also carries a sentinel `scaled_fp8` F8_E4M3 [] (numel 0 ⇒ Comfy
// permits the fp8 tensor-core matmul rather than forcing full-precision) and
// `spiece_model` U8 [4548313], the raw SentencePiece proto (see the tokenizer
// note at the bottom of this header).

#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/safetensors.hpp"

#include <torch/torch.h>

#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

namespace foxburrow {

// ---------- config ----------
//
// Defaults are umt5_xxl exactly as the official Wan repo declares it
// (vocab_size=256384, dim=4096, dim_attn=4096, dim_ffn=10240, num_heads=64,
// encoder_layers=24, num_buckets=32, shared_pos=False). Dropout is 0 at
// inference so it is not modelled at all.
struct UmT5Config {
    int64_t vocab_size   = 256384;
    int64_t d_model      = 4096;    // Wan `dim`
    int64_t d_kv         = 64;      // head dim; d_kv * num_heads == dim_attn
    int64_t num_heads    = 64;
    int64_t d_ff         = 10240;   // Wan `dim_ffn`
    int64_t num_layers   = 24;      // Wan `encoder_layers`
    int64_t num_buckets  = 32;
    int64_t max_distance = 128;
    int64_t text_len     = 512;     // Wan pads/truncates prompts to this

    // umT5: false ⇒ per-layer relative-position bias. Set true only to model a
    // vanilla T5-v1.1-style stack (bias table on layer 0, reused downstream).
    bool   shared_pos = false;
    bool   gated_act  = true;       // umT5/T5-v1.1: gated GELU. false ⇒ wi/wo ReLU.
    double eps        = 1e-6;

    // Zero the output rows at padded positions. ComfyUI's UMT5XXlModel is
    // constructed with `zero_out_masked=True`, and Wan's T5EncoderModel slices
    // each sequence to its true length before the DiT zero-pads it — both end
    // up with zeros wherever mask == 0, so this is on by default.
    bool zero_out_masked = true;

    // fp8 storage policy for the Linear weights (see load()).
    //   true  → keep F8_E4M3 on GPU and run at::_scaled_mm  (~5.6 GiB params)
    //   false → dequant to `dtype` at load time              (~11.2 GiB at bf16)
    // Automatically demoted to false on devices without fp8 tensor cores.
    bool prefer_fp8_native = true;

    int64_t inner_dim() const { return d_kv * num_heads; }
};

// ---------- T5 RMSNorm ----------
//
// y = weight * x * rsqrt(mean(x^2) + eps). No mean subtraction, no bias.
// Named T5LayerNorm to match the state-dict key (`...layer_norm.weight`) and
// the upstream class name; it is NOT a LayerNorm.
struct T5LayerNormImpl : torch::nn::Cloneable<T5LayerNormImpl> {
    explicit T5LayerNormImpl(int64_t dim, double eps = 1e-6) : dim_(dim), eps_(eps) {
        T5LayerNormImpl::reset();
    }
    void reset() override {
        weight = register_parameter("weight", torch::empty({dim_}));
    }
    torch::Tensor forward(const torch::Tensor& x);

    torch::Tensor weight;
    int64_t dim_;
    double  eps_;
};
TORCH_MODULE(T5LayerNorm);

// ---------- relative-position bias ----------
//
// Mesh-TensorFlow bucketing, bidirectional (encoder). Owns a
// [num_buckets, num_heads] embedding table; forward() returns the additive
// bias [1, num_heads, Lq, Lk]. The bucket index matrix is cached per
// (Lq, Lk, device) because it is a pure function of the lengths.
struct T5RelativeBiasImpl : torch::nn::Cloneable<T5RelativeBiasImpl> {
    T5RelativeBiasImpl(int64_t num_buckets, int64_t num_heads,
                       bool bidirectional = true, int64_t max_distance = 128)
        // Order MATCHES the declaration order below (num_buckets_, num_heads_,
        // max_distance_, bidirectional_) — members initialise in declaration
        // order regardless of what this list says, so a mismatch is a footgun
        // waiting for the day one initialiser reads another member.
        : num_buckets_(num_buckets), num_heads_(num_heads),
          max_distance_(max_distance), bidirectional_(bidirectional)
    {
        T5RelativeBiasImpl::reset();
    }
    void reset() override {
        weight = register_parameter("weight", torch::empty({num_buckets_, num_heads_}));
    }

    // -> [1, num_heads, q_len, k_len], contiguous, in `weight`'s dtype.
    torch::Tensor forward(int64_t q_len, int64_t k_len);

    // Exposed for testing: the standard T5 bucketing of `relative_position`
    // (= memory_position - query_position), int64 in [0, num_buckets).
    static torch::Tensor relative_position_bucket(const torch::Tensor& relative_position,
                                                  bool bidirectional,
                                                  int64_t num_buckets,
                                                  int64_t max_distance);

    torch::Tensor weight;              // [num_buckets, num_heads]
    int64_t num_buckets_, num_heads_, max_distance_;
    bool    bidirectional_;

private:
    // (device, stream, q_len, k_len) -> [q_len, k_len] int64 buckets.
    //
    // Keyed by STREAM, and mutex-guarded, because this module is a SHARED
    // per-card copy: under parallel_stages > 1 two lanes forward it at once on
    // different streams. The previous plain `bucket_cache_` tensor plus
    // `cached_q_/cached_k_` ints were a data race on the handle and a
    // cross-stream hazard on the contents — a peer lane could consume buckets
    // whose building kernels had not run on its stream. Same shape as the RoPE
    // caches in dit_common.cpp and s3_dit.cpp.
    // Held behind a shared_ptr because this is a torch::nn::Cloneable, which
    // needs the impl copy-constructible and copy-assignable — std::mutex is
    // neither. A clone therefore SHARES the cache, which is correct: the key
    // carries the device and stream, so entries can never be misapplied.
    using BucketKey = std::tuple<std::int8_t, std::int64_t, int64_t, int64_t>;
    struct BucketCache {
        std::mutex mu;
        std::map<BucketKey, torch::Tensor> map;
    };
    std::shared_ptr<BucketCache> buckets_ = std::make_shared<BucketCache>();
};
TORCH_MODULE(T5RelativeBias);

// ---------- self-attention ----------
//
// Registered name "SelfAttention" so the children land at
// `...layer.0.SelfAttention.{q,k,v,o,relative_attention_bias}.weight`.
struct T5AttentionImpl : torch::nn::Module {
    T5AttentionImpl(const UmT5Config& cfg, bool with_relative_bias);

    // x: [B, L, d_model]; attn_bias: [B or 1, 1, L, L] additive padding mask
    // (undefined ⇒ no mask); pos_bias: [1, H, L, L] shared bias, used only
    // when this layer has no table of its own (shared_pos == true).
    torch::Tensor forward(const torch::Tensor& x,
                          const torch::Tensor& attn_bias,
                          const torch::Tensor& pos_bias);

    // The bias this layer produced (so a shared_pos stack can thread it on).
    // Undefined when this layer has no relative_attention_bias table.
    torch::Tensor last_pos_bias;

    foxburrow::nn::Linear q{nullptr};
    foxburrow::nn::Linear k{nullptr};
    foxburrow::nn::Linear v{nullptr};
    foxburrow::nn::Linear o{nullptr};
    T5RelativeBias relative_attention_bias{nullptr};   // null unless this layer owns one

    int64_t num_heads_, head_dim_, inner_dim_;
};
TORCH_MODULE(T5Attention);

// ---------- gated-GELU FFN ----------
//
// Registered name "DenseReluDense" (the upstream name, kept despite the act
// being GELU) so children land at `...layer.1.DenseReluDense.{wi_0,wi_1,wo}`.
struct T5DenseGatedActDenseImpl : torch::nn::Module {
    explicit T5DenseGatedActDenseImpl(const UmT5Config& cfg);
    torch::Tensor forward(const torch::Tensor& x);

    foxburrow::nn::Linear wi_0{nullptr};   // gate branch (GELU applied)
    foxburrow::nn::Linear wi_1{nullptr};   // linear branch
    foxburrow::nn::Linear wo{nullptr};
};
TORCH_MODULE(T5DenseGatedActDense);

// ---------- block sublayers ----------
//
// `layer.0` = pre-norm self-attention + residual.
struct T5LayerSelfAttentionImpl : torch::nn::Module {
    T5LayerSelfAttentionImpl(const UmT5Config& cfg, bool with_relative_bias);
    torch::Tensor forward(const torch::Tensor& x,
                          const torch::Tensor& attn_bias,
                          const torch::Tensor& pos_bias);

    T5Attention SelfAttention{nullptr};
    T5LayerNorm layer_norm{nullptr};
};
TORCH_MODULE(T5LayerSelfAttention);

// `layer.1` = pre-norm FFN + residual.
struct T5LayerFFImpl : torch::nn::Module {
    explicit T5LayerFFImpl(const UmT5Config& cfg);
    torch::Tensor forward(const torch::Tensor& x);

    T5DenseGatedActDense DenseReluDense{nullptr};
    T5LayerNorm layer_norm{nullptr};
};
TORCH_MODULE(T5LayerFF);

// ---------- encoder block ----------
//
// Holds a ModuleList named "layer" with exactly two entries, reproducing the
// HF `encoder.block.{i}.layer.{0,1}...` key shape.
struct T5BlockImpl : torch::nn::Module {
    T5BlockImpl(const UmT5Config& cfg, bool with_relative_bias);
    torch::Tensor forward(const torch::Tensor& x,
                          const torch::Tensor& attn_bias,
                          const torch::Tensor& pos_bias);

    // Bias produced by this block's own table (undefined if it has none).
    torch::Tensor last_pos_bias;

    torch::nn::ModuleList layer{nullptr};
    T5LayerSelfAttention self_attn_{nullptr};   // == layer[0], typed handle
    T5LayerFF ff_{nullptr};                     // == layer[1], typed handle
};
TORCH_MODULE(T5Block);

// ---------- encoder stack ----------
struct T5StackImpl : torch::nn::Module {
    explicit T5StackImpl(const UmT5Config& cfg);
    // x: [B, L, d_model] embeddings; attn_bias: additive [B,1,L,L] or undefined.
    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& attn_bias);

    torch::nn::ModuleList block{nullptr};
    T5LayerNorm final_layer_norm{nullptr};
    UmT5Config cfg_;
};
TORCH_MODULE(T5Stack);

// ---------- umT5 encoder (top level) ----------
struct UmT5EncoderImpl : torch::nn::Module {
    // HOST MASTER at file dtype. When set, load() reads RAM instead of the mmap:
    // Wan does a full resident load rather than block-streaming, so without this
    // every reload re-reads multi-GiB weights from DISK.
    // OWNING — see ComponentModel::LoadFn.
    std::shared_ptr<const foxburrow::Weights> host_src_;
    void set_host_src(std::shared_ptr<const foxburrow::Weights> w) { host_src_ = std::move(w); }

    explicit UmT5EncoderImpl(const UmT5Config& cfg = UmT5Config{});

    // ids:  [B, L] int64 token ids (SentencePiece; </s>=1 appended, 0-padded).
    // mask: [B, L] attention mask, nonzero = real token. May be an undefined
    //       tensor, in which case every position is attended.
    // returns [B, L, d_model] in the loaded dtype.
    torch::Tensor forward(const torch::Tensor& ids, const torch::Tensor& mask);

    // Load Comfy-Org fp8_scaled weights. Key names are used VERBATIM from
    // named_parameters() (the module tree mirrors the HF layout), so there is
    // no mapper. Per parameter:
    //
    //   • F8_E4M3 + `<linear>.scale_weight`
    //       - fp8-native (cfg_.prefer_fp8_native && device has fp8 tensor
    //         cores): the fp8 bytes go to LinearImpl::weight_fp8 and the
    //         scalar to LinearImpl::weight_scale, the bf16 Parameter slot is
    //         released, and forward() runs at::_scaled_mm. ~5.6 GiB of params
    //         instead of ~11.2 GiB at bf16 — the reason this is the default
    //         for a 5.7 B-param encoder.
    //       - otherwise: dequant on GPU, W = fp8.to(f32) * scale → `dtype`.
    //   • everything else (F16 norms / embeddings / bias tables): straight
    //     convert-and-upload to (device, dtype).
    //
    // Throws on a missing key or a shape mismatch.
    void load(SafetensorsFile& file, torch::Device device, c10::ScalarType dtype);

    // True once load() put at least one Linear on the native fp8 path.
    bool fp8_native() const { return fp8_native_; }

    foxburrow::nn::Embedding shared{nullptr};   // "shared.weight"
    T5Stack encoder{nullptr};                   // "encoder.*"
    UmT5Config cfg_;

private:
    bool fp8_native_ = false;
};
TORCH_MODULE(UmT5Encoder);

// ---------------------------------------------------------------------------
// TOKENIZER NOTE (no code change made — see the report):
//
// foxburrow::T5Tokenizer (include/foxburrow/t5_tokenizer.hpp) is a
// SentencePiece-Unigram encoder driven entirely by an HF fast `tokenizer.json`.
// It has no vocab-size, piece-count or id-range constants baked in: the vocab
// is read from `model.vocab`, `unk_id` from `model.unk_id`, and the special
// set from `added_tokens`. umT5's specials match T5's (<pad>=0, </s>=1,
// <unk>=2), and eos_id() is hardcoded to 1 — which is also correct for umT5
// and is what ComfyUI's UMT5XXlTokenizer uses (`special_tokens={"end": 1,
// "pad": 0}`, has_start_token=False). So it can be pointed at google/umt5-xxl's
// tokenizer.json as-is. Caveats are listed in the report, not worked around
// here.
//
// Wan-side tokenization contract (ComfyUI wan.py + Wan T5EncoderModel):
//   ids  = T5Tokenizer::encode(prompt)          // already appends </s> == 1
//   pad/truncate to cfg.text_len (512) with 0
//   mask = 1 for the real tokens (including </s>), 0 for the padding
// ---------------------------------------------------------------------------

}  // namespace foxburrow
