#pragma once

#include "foxburrow/weights.hpp"

// foxburrow::Flux2DiT — the rectified-flow DiT half of FLUX.2-klein-9B[-kv].
//
// Mirrors src/flux2/model.py from black-forest-labs/flux2. Two block types
// (8 × DoubleStreamBlock then 24 × SingleStreamBlock for Klein-9B), each
// with adaLN modulation and multi-axis RoPE attention.
//
// All registered Linears use foxburrow::nn::Linear so they inherit the
// same machinery as the other DiTs: fp8 promotion path, at-output LoRA,
// streamed loading via BlockPrefetcher. Norm-only modules (LayerNorm
// affine=false, RMSNorm) stay as foxburrow::nn::* — those are tiny
// elementwise ops, not matmuls.
//
// Hidden dimensions for Klein-9B (from Klein9BParams in the reference):
//   in_channels        : 128   (= z_channels[32] × pixel-shuffle[2×2])
//   context_in_dim     : 12288 (= Qwen3-8B hidden[4096] × 3 layers concat)
//   hidden_size        : 4096
//   num_heads          : 32
//   head_dim           : 128   (= 4096/32, and sum(axes_dim) = 32×4)
//   depth (double)     : 8
//   depth_single_blocks: 24
//   axes_dim           : [32, 32, 32, 32]  (4-axis RoPE)
//   theta              : 2000
//   mlp_ratio          : 3.0
//   use_guidance_embed : false (Klein is distilled — no CFG embed)

#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/qwen3_encoder.hpp"   // for foxburrow::RMSNorm
#include "foxburrow/safetensors.hpp"     // SafetensorsFile* for the streaming source

#include <torch/torch.h>

#include <filesystem>

#include <utility>
#include <vector>

namespace foxburrow {

// ---------------------------------------------------------------------------
// Streaming source for Flux2 DiT block weights. When installed, the DiT does
// NOT keep its double_blocks.* / single_blocks.* weights resident on the GPU.
// Instead each block's params are copied from the host safetensors buffer to
// GPU immediately before its forward and freed afterwards — exactly the
// synchronous set_data + copy_ + sync trick the pipeline used to drive
// externally, now owned by the module (mirroring S3-DiT's DiTStreamingSource
// and Qwen3StreamingSource). The `file` is a RAW pointer kept alive by the
// component cache's src_pin (the bundle's DiT SafetensorsFile shared_ptr).
// Flux2 has NO LoRA path, so there is no per-block LoRA merge here.
struct Flux2DiTStreamingSource {
    // FALLBACK ONLY -- see Qwen3StreamingSource::file.
    std::filesystem::path file;
    // HOST MASTER: every streamed block at the ready dtype. Set => blocks come
    // from RAM and the mmap is never touched on the hot path.
    // OWNING — see ComponentModel::LoadFn. Read per block per step, so its
    // lifetime must not be the host pool's eviction order.
    std::shared_ptr<const Weights> host;
    torch::Device    device{torch::kCPU};
    c10::ScalarType  dtype = c10::kBFloat16;
    bool enabled() const { return host != nullptr || !file.empty(); }
};

// ---------------------------------------------------------------------------
// Klein-9B model parameters (and the KV variant — identical weights/shape;
// kv is only an inference-time KV-cache split for multi-reference editing,
// the architecture itself is the same).
// ---------------------------------------------------------------------------
struct Klein9BParams {
    int in_channels         = 128;
    int context_in_dim      = 12288;
    int hidden_size         = 4096;
    int num_heads           = 32;
    int depth               = 8;
    int depth_single_blocks = 24;
    std::vector<int> axes_dim = {32, 32, 32, 32};
    int theta               = 2000;
    double mlp_ratio        = 3.0;
    bool use_guidance_embed = false;

    int head_dim() const { return hidden_size / num_heads; }
};

// Klein-4B same architecture, smaller dims — kept here so the same Flux2DiT
// class can switch on `params` without a separate type. (We won't load it
// until/unless asked; v1 targets 9B-kv.)
struct Klein4BParams {
    int in_channels         = 128;
    int context_in_dim      = 7680;
    int hidden_size         = 3072;
    int num_heads           = 24;
    int depth               = 5;
    int depth_single_blocks = 20;
    std::vector<int> axes_dim = {32, 32, 32, 32};
    int theta               = 2000;
    double mlp_ratio        = 3.0;
    bool use_guidance_embed = false;
    int head_dim() const { return hidden_size / num_heads; }
};

// ---------------------------------------------------------------------------
// Flux2's RMSNorm names its parameter "scale" (vs HF Qwen3's "weight"),
// matching the reference Python in src/flux2/model.py. Standalone type
// rather than reusing foxburrow::RMSNorm because the param-key collision
// would break either Qwen3 or Flux2 loading. eps fixed at 1e-6 to match.
// ---------------------------------------------------------------------------
struct Flux2RMSNormImpl : torch::nn::Cloneable<Flux2RMSNormImpl> {
    Flux2RMSNormImpl(int dim) : dim_(dim) { Flux2RMSNormImpl::reset(); }
    void reset() override {
        scale = register_parameter("scale", torch::empty({dim_}));
    }
    torch::Tensor forward(const torch::Tensor& x) {
        auto orig_dtype = x.scalar_type();
        auto x32 = x.to(torch::kFloat32);
        auto rms = torch::rsqrt(x32.pow(2).mean(-1, /*keepdim=*/true) + 1e-6);
        return (x32 * rms).to(orig_dtype) * scale;
    }
    torch::Tensor scale;
    int dim_;
};
TORCH_MODULE(Flux2RMSNorm);

// ---------------------------------------------------------------------------
// QKNorm: a pair of RMSNorms (param name "scale") applied to Q and K.
// ---------------------------------------------------------------------------
struct Flux2QKNormImpl : torch::nn::Cloneable<Flux2QKNormImpl> {
    Flux2QKNormImpl(int head_dim) : head_dim_(head_dim) {
        Flux2QKNormImpl::reset();
    }
    void reset() override {
        query_norm = register_module("query_norm", Flux2RMSNorm(head_dim_));
        key_norm   = register_module("key_norm",   Flux2RMSNorm(head_dim_));
    }
    // q, k are [..., head_dim]; returns the normalized pair (cast to v's dtype).
    std::pair<torch::Tensor, torch::Tensor> forward(
        const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v);

    Flux2RMSNorm query_norm{nullptr};
    Flux2RMSNorm key_norm{nullptr};
    int head_dim_;
};
TORCH_MODULE(Flux2QKNorm);

// ---------------------------------------------------------------------------
// MLPEmbedder: time / guidance embedding. 2-layer MLP with SiLU.
//   in_layer  : Linear(in_dim → hidden_dim)
//   silu      : in-place
//   out_layer : Linear(hidden_dim → hidden_dim)
// disable_bias=true for Flux2 (matches reference).
// ---------------------------------------------------------------------------
struct Flux2MLPEmbedderImpl : torch::nn::Cloneable<Flux2MLPEmbedderImpl> {
    Flux2MLPEmbedderImpl(int in_dim, int hidden_dim, bool disable_bias)
        : in_dim_(in_dim), hidden_dim_(hidden_dim), disable_bias_(disable_bias)
    {
        Flux2MLPEmbedderImpl::reset();
    }
    void reset() override {
        in_layer  = register_module("in_layer",
            foxburrow::nn::Linear(in_dim_,  hidden_dim_, /*bias=*/!disable_bias_));
        out_layer = register_module("out_layer",
            foxburrow::nn::Linear(hidden_dim_, hidden_dim_, /*bias=*/!disable_bias_));
    }
    torch::Tensor forward(const torch::Tensor& x);

    foxburrow::nn::Linear in_layer{nullptr};
    foxburrow::nn::Linear out_layer{nullptr};
    int in_dim_, hidden_dim_;
    bool disable_bias_;
};
TORCH_MODULE(Flux2MLPEmbedder);

// ---------------------------------------------------------------------------
// EmbedND: multi-axis Rotary Position Embedding.
// No registered parameters — it's a pure compute. axes_dim sum must equal
// the per-head positional dim (head_dim for Q/K). For Klein-9B that's
// 32+32+32+32 = 128 = head_dim. Reference: src/flux2/model.py rope() +
// EmbedND.
//
// Input: ids[B, L, n_axes] (int64). Output: complex-rotation tensor that
// apply_rope() consumes alongside the Q/K fragments.
// ---------------------------------------------------------------------------
class EmbedND {
public:
    EmbedND(int dim, int theta, std::vector<int> axes_dim)
        : dim_(dim), theta_(theta), axes_dim_(std::move(axes_dim)) {}

    // ids shape: (..., n_axes). Returns the freqs_cis tensor consumed by
    // apply_rope (..., dim, 1, 2) — see python rope() for layout.
    torch::Tensor forward(const torch::Tensor& ids) const;

private:
    int dim_;
    int theta_;
    std::vector<int> axes_dim_;
};

// Free function — applies the precomputed rotary embedding to Q and K.
std::pair<torch::Tensor, torch::Tensor> apply_rope(
    const torch::Tensor& xq, const torch::Tensor& xk, const torch::Tensor& freqs_cis);

// Free function — sinusoidal timestep embedding (replaces torch's, identical
// to the reference's implementation including the 1000× scale factor).
// timestep_embedding moved to dit_common.hpp (sinusoidal_timestep_embedding).

// ---------------------------------------------------------------------------
// Modulation: produces shift/scale/gate triples for the adaLN-zero
// modulation. Single block → 3 outputs (shift, scale, gate). Double block
// → 6 outputs (two triples, one for the attention residual, one for the
// MLP residual).
//
//   lin : Linear(hidden → multiplier*hidden), preceded by SiLU.
//
// Returns: for `double=false` → (shift, scale, gate), {undef triples}.
//          for `double=true`  → (shift1, scale1, gate1), (shift2, scale2, gate2).
// ---------------------------------------------------------------------------
struct Flux2ModulationImpl : torch::nn::Cloneable<Flux2ModulationImpl> {
    Flux2ModulationImpl(int dim, bool is_double, bool disable_bias)
        : dim_(dim), is_double_(is_double), disable_bias_(disable_bias)
    {
        multiplier_ = is_double_ ? 6 : 3;
        Flux2ModulationImpl::reset();
    }
    void reset() override {
        lin = register_module("lin",
            foxburrow::nn::Linear(dim_, multiplier_ * dim_,
                                  /*bias=*/!disable_bias_));
    }

    // Triple of (shift, scale, gate), each [B, 1, dim].
    struct Triple {
        torch::Tensor shift, scale, gate;
    };

    // Returns (mod1, mod2). mod2 is all-undefined when !is_double_.
    std::pair<Triple, Triple> forward(const torch::Tensor& vec);

    foxburrow::nn::Linear lin{nullptr};
    int dim_, multiplier_;
    bool is_double_, disable_bias_;
};
TORCH_MODULE(Flux2Modulation);

// ---------------------------------------------------------------------------
// LastLayer: norm + adaLN-style shift/scale + project to out_channels.
// AdaLN here is a 2-layer Sequential(SiLU, Linear(hidden → 2*hidden)) —
// only the Linear has weights; SiLU is inlined in forward(). The Linear
// is stored as adaLN_modulation.1 to match the safetensors key naming.
// ---------------------------------------------------------------------------
struct Flux2LastLayerImpl : torch::nn::Cloneable<Flux2LastLayerImpl> {
    Flux2LastLayerImpl(int hidden_size, int out_channels)
        : hidden_size_(hidden_size), out_channels_(out_channels)
    {
        Flux2LastLayerImpl::reset();
    }
    void reset() override {
        norm_final = register_module("norm_final",
            foxburrow::nn::LayerNorm(hidden_size_, /*eps=*/1e-6, /*affine=*/false));
        linear = register_module("linear",
            foxburrow::nn::Linear(hidden_size_, out_channels_, /*bias=*/false));
        // adaLN_modulation = ModuleList(Identity@0, Linear@1) so the file
        // key `adaLN_modulation.1.weight` maps via standard recursion
        // without dots in the name.
        adaLN_modulation = register_module("adaLN_modulation",
            torch::nn::ModuleList());
        adaLN_modulation->push_back(torch::nn::Identity());
        adaLN_modulation->push_back(foxburrow::nn::Linear(
            hidden_size_, 2 * hidden_size_, /*bias=*/false));
    }
    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& vec);

    foxburrow::nn::LayerNorm    norm_final{nullptr};
    foxburrow::nn::Linear       linear{nullptr};
    torch::nn::ModuleList       adaLN_modulation{nullptr};
    int hidden_size_, out_channels_;
};
TORCH_MODULE(Flux2LastLayer);

// ---------------------------------------------------------------------------
// SelfAttention block (img_attn / txt_attn member of DoubleStreamBlock).
// Has no forward of its own — DoubleStreamBlock pulls qkv/norm/proj directly
// and runs the actual attention across the joined img+txt sequence. We
// expose the parts so the loader can write into them by name.
// ---------------------------------------------------------------------------
struct Flux2SelfAttentionImpl : torch::nn::Cloneable<Flux2SelfAttentionImpl> {
    Flux2SelfAttentionImpl(int dim, int num_heads)
        : dim_(dim), num_heads_(num_heads), head_dim_(dim / num_heads)
    {
        Flux2SelfAttentionImpl::reset();
    }
    void reset() override {
        qkv  = register_module("qkv",
            foxburrow::nn::Linear(dim_, dim_ * 3, /*bias=*/false));
        norm = register_module("norm", Flux2QKNorm(head_dim_));
        proj = register_module("proj",
            foxburrow::nn::Linear(dim_, dim_, /*bias=*/false));
    }
    // No forward — the parent DoubleStreamBlock orchestrates qkv → norm →
    // joined attention → proj across both streams.

    foxburrow::nn::Linear qkv{nullptr};
    Flux2QKNorm           norm{nullptr};
    foxburrow::nn::Linear proj{nullptr};
    int dim_, num_heads_, head_dim_;
};
TORCH_MODULE(Flux2SelfAttention);

// ---------------------------------------------------------------------------
// DoubleStreamBlock: separate img / txt streams that share a joint attention
// pass over the concatenated sequence, then split back for residuals + MLPs.
//
// Submodules per the safetensors keys:
//   img_norm1, img_norm2, txt_norm1, txt_norm2   : LayerNorm affine=false
//   img_attn.{qkv,norm,proj}, txt_attn.{qkv,norm,proj}
//   img_mlp.{0,2}, txt_mlp.{0,2}                 : Linear with SiLUActivation
//                                                  inlined as .1 (no params)
// The MLP's hidden uses mlp_mult_factor=2 because the activation is a
// SwiGLU-style chunk (x1*silu(x2)), so the first Linear writes 2×mlp_hidden.
// ---------------------------------------------------------------------------
struct DoubleStreamBlockImpl : torch::nn::Cloneable<DoubleStreamBlockImpl> {
    DoubleStreamBlockImpl(int hidden_size, int num_heads, double mlp_ratio)
        : hidden_size_(hidden_size), num_heads_(num_heads),
          mlp_hidden_dim_(static_cast<int>(hidden_size * mlp_ratio))
    {
        DoubleStreamBlockImpl::reset();
    }
    void reset() override;

    // Standard text-to-image forward (no reference tokens).
    //
    // Returns updated (img, txt). pe_x  is the image positional embed,
    // pe_ctx is the text positional embed (already through EmbedND).
    // mod_img / mod_txt are the (mod1, mod2) triples from the corresponding
    // Modulation block (double=true).
    std::pair<torch::Tensor, torch::Tensor> forward(
        const torch::Tensor& img,
        const torch::Tensor& txt,
        const torch::Tensor& pe_x,
        const torch::Tensor& pe_ctx,
        const std::pair<Flux2ModulationImpl::Triple, Flux2ModulationImpl::Triple>& mod_img,
        const std::pair<Flux2ModulationImpl::Triple, Flux2ModulationImpl::Triple>& mod_txt);

    foxburrow::nn::LayerNorm img_norm1{nullptr};
    Flux2SelfAttention      img_attn{nullptr};
    foxburrow::nn::LayerNorm img_norm2{nullptr};
    // img_mlp / txt_mlp = ModuleList(Linear, Identity, Linear) → keys
    // `img_mlp.0.weight` and `img_mlp.2.weight` match the file. Index 1
    // is a no-param placeholder for the SiLUActivation slot.
    torch::nn::ModuleList   img_mlp{nullptr};

    foxburrow::nn::LayerNorm txt_norm1{nullptr};
    Flux2SelfAttention      txt_attn{nullptr};
    foxburrow::nn::LayerNorm txt_norm2{nullptr};
    torch::nn::ModuleList   txt_mlp{nullptr};

    int hidden_size_, num_heads_, mlp_hidden_dim_;
};
TORCH_MODULE(DoubleStreamBlock);

// ---------------------------------------------------------------------------
// SingleStreamBlock: one combined stream after the double stack has fused
// img + txt. The pre-attention path produces qkv AND the MLP intermediate
// from a single Linear (`linear1`), then attention output + MLP activation
// concat-then-Linear out (`linear2`).
//
//   linear1 : Linear(hidden → 3*hidden + 2*mlp_hidden)  bias=false
//   linear2 : Linear(hidden + mlp_hidden → hidden)      bias=false
//   norm    : QKNorm over head_dim
//   pre_norm: LayerNorm affine=false
//
// mlp_mult_factor=2 again — SiLUActivation chunks the MLP intermediate
// into two halves (x1 * silu(x2)).
// ---------------------------------------------------------------------------
struct SingleStreamBlockImpl : torch::nn::Cloneable<SingleStreamBlockImpl> {
    SingleStreamBlockImpl(int hidden_size, int num_heads, double mlp_ratio)
        : hidden_size_(hidden_size), num_heads_(num_heads),
          mlp_hidden_dim_(static_cast<int>(hidden_size * mlp_ratio)),
          head_dim_(hidden_size / num_heads)
    {
        SingleStreamBlockImpl::reset();
    }
    void reset() override {
        constexpr int kMlpMultFactor = 2;
        linear1 = register_module("linear1",
            foxburrow::nn::Linear(hidden_size_,
                                  3 * hidden_size_ + mlp_hidden_dim_ * kMlpMultFactor,
                                  /*bias=*/false));
        linear2 = register_module("linear2",
            foxburrow::nn::Linear(hidden_size_ + mlp_hidden_dim_, hidden_size_,
                                  /*bias=*/false));
        norm     = register_module("norm",     Flux2QKNorm(head_dim_));
        pre_norm = register_module("pre_norm",
            foxburrow::nn::LayerNorm(hidden_size_, /*eps=*/1e-6, /*affine=*/false));
    }

    // Standard text-to-image forward. The block runs on the concatenated
    // (txt, img) stream and the caller slices txt back off afterward.
    torch::Tensor forward(const torch::Tensor& x,
                          const torch::Tensor& pe,
                          const Flux2ModulationImpl::Triple& mod);

    foxburrow::nn::Linear   linear1{nullptr};
    foxburrow::nn::Linear   linear2{nullptr};
    Flux2QKNorm             norm{nullptr};
    foxburrow::nn::LayerNorm pre_norm{nullptr};
    int hidden_size_, num_heads_, mlp_hidden_dim_, head_dim_;
};
TORCH_MODULE(SingleStreamBlock);

// ---------------------------------------------------------------------------
// Flux2DiT: top-level rectified-flow transformer for Klein-9B / 4B.
//
// safetensors key prefixes match the reference verbatim:
//   img_in, txt_in, time_in.{in_layer,out_layer},
//   pe_embedder (no params),
//   double_blocks.{0..depth-1}.{...},
//   single_blocks.{0..depth_single_blocks-1}.{...},
//   double_stream_modulation_img, double_stream_modulation_txt,
//   single_stream_modulation,
//   final_layer.{norm_final, linear, adaLN_modulation.1}
// ---------------------------------------------------------------------------
struct Flux2DiTImpl : torch::nn::Cloneable<Flux2DiTImpl> {
    // Default-constructible (klein-9b-kv params) so the holder works with
    // ComponentModuleCache<Flux2DiT>, which default-constructs HolderT() before
    // the loader closure reassigns it via `m = Flux2DiT(params)`. Mirrors
    // S3DiTImpl / Qwen3ModelImpl which both default all ctor args.
    Flux2DiTImpl(const Klein9BParams& params = Klein9BParams{}) : params_(params) {
        Flux2DiTImpl::reset();
    }
    void reset() override;

    // Text-to-image forward. Inputs:
    //   x:        [B, L_img, in_channels]      packed latent (post pixel-shuffle)
    //   x_ids:    [B, L_img, n_axes=4]         image RoPE coords (int)
    //   timesteps:[B]                          float in [0, 1]
    //   ctx:      [B, L_txt, context_in_dim]   Qwen3 hidden concat
    //   ctx_ids:  [B, L_txt, n_axes=4]         text RoPE coords (int)
    //   guidance: [B] or undefined             ignored when use_guidance_embed=false
    // Returns:
    //   [B, L_img, in_channels]  velocity prediction (rectified flow target)
    torch::Tensor forward(const torch::Tensor& x,
                          const torch::Tensor& x_ids,
                          const torch::Tensor& timesteps,
                          const torch::Tensor& ctx,
                          const torch::Tensor& ctx_ids,
                          const torch::Tensor& guidance);

    // Streamed forward — identical numerics to forward(), but each
    // double_blocks.* / single_blocks.* is streamed in (set_data + copy_ +
    // sync) immediately before its block forward and unloaded (set_data → CPU
    // 1-elem) immediately after. Requires a streaming source installed via
    // set_streaming_source(); the module reads its OWN streamer_ (file/device/
    // dtype) instead of depending on the pipeline Impl. This is the exact body
    // the pipeline used to drive externally, moved onto the module so the
    // CACHED, content-shared DiT streams its own blocks.
    torch::Tensor forward_streamed(const torch::Tensor& x,
                                   const torch::Tensor& x_ids,
                                   const torch::Tensor& timesteps,
                                   const torch::Tensor& ctx,
                                   const torch::Tensor& ctx_ids,
                                   const torch::Tensor& guidance);

    // FINDING E: step-INVARIANT inputs to forward_streamed(). In a rectified-flow
    // denoise loop only `x` (the latent) and `timesteps` change per step; `ctx`,
    // `x_ids`, `ctx_ids` are fixed for the whole loop. The text projection
    // (txt_in->forward(ctx)) and the RoPE positional embeds (pe_embedder over
    // x_ids / ctx_ids) therefore yield the identical tensors every step. This
    // bundle lets the caller compute them ONCE (precompute_streamed) and feed
    // them to the per-step overload below — byte-identical (same ops, same
    // inputs, same order; only the call site moves out of the loop).
    struct StreamedPrecompute {
        torch::Tensor txt;     // txt_in->forward(ctx)
        torch::Tensor pe_x;    // pe_embedder.forward(x_ids)
        torch::Tensor pe_ctx;  // pe_embedder.forward(ctx_ids)
        int64_t       num_txt = 0;
    };
    StreamedPrecompute precompute_streamed(const torch::Tensor& x_ids,
                                           const torch::Tensor& ctx,
                                           const torch::Tensor& ctx_ids);
    torch::Tensor forward_streamed(const torch::Tensor& x,
                                   const torch::Tensor& timesteps,
                                   const torch::Tensor& guidance,
                                   const StreamedPrecompute& pre);

    // Install a streaming source. When set, forward_streamed() streams block
    // weights in/out around each block forward instead of holding them resident.
    void set_streaming_source(Flux2DiTStreamingSource src) {
        streamer_ = std::move(src);
    }

    foxburrow::nn::Linear img_in{nullptr};
    foxburrow::nn::Linear txt_in{nullptr};
    Flux2MLPEmbedder      time_in{nullptr};
    Flux2MLPEmbedder      guidance_in{nullptr};   // undefined when use_guidance_embed=false

    torch::nn::ModuleList double_blocks{nullptr};
    torch::nn::ModuleList single_blocks{nullptr};

    Flux2Modulation double_stream_modulation_img{nullptr};
    Flux2Modulation double_stream_modulation_txt{nullptr};
    Flux2Modulation single_stream_modulation{nullptr};

    Flux2LastLayer  final_layer{nullptr};

    // No registered params — pure compute; held here for forward() to
    // re-use without re-allocating its EmbedND state per call.
    EmbedND pe_embedder{0, 0, {}};

    Klein9BParams params_;

    // Block-streaming state (mirrors S3-DiT::streamer_ / Qwen3::streamer_).
    // Null file → not streaming (forward_streamed would assert).
    Flux2DiTStreamingSource streamer_;

private:
    // Stream one block's params GPU-resident from streamer_.file under
    // `block_prefix` (e.g. "double_blocks.3."). set_data to a fresh GPU empty
    // of the file shape then a single non-blocking H2D copy_, dtype-cast on the
    // host side, finished with a device-guarded sync. Identical to the body the
    // pipeline used to run as Impl::stream_load_block.
    void stream_load_block(torch::nn::Module& block,
                           const std::string& block_prefix);
    // Release one block's GPU storage by set_data'ing every param to a 1-elem
    // CPU tensor (the caching allocator defers the actual free until in-flight
    // ops on the storage complete). Identical to Impl::stream_unload_block.
    void stream_unload_block(torch::nn::Module& block);
};
TORCH_MODULE(Flux2DiT);

}  // namespace foxburrow
