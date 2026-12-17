#pragma once

#include "foxburrow/plan_dim.hpp"
#include "foxburrow/cuda_arena.hpp"      // WeightTenantScope — names the layer rings
#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/weights.hpp"

#include <torch/torch.h>

#include <filesystem>
#include <functional>

#include <cstdint>
#include <memory>
#include <vector>

namespace foxburrow {

// ---------- RMSNorm ----------
//
// Qwen3 uses RMSNorm (no bias, no mean centering): y = x * weight / rms(x).
struct RMSNormImpl : torch::nn::Cloneable<RMSNormImpl> {
    RMSNormImpl(int64_t dim, double eps = 1e-6) : dim_(dim), eps_(eps) {
        RMSNormImpl::reset();
    }
    void reset() override {
        weight = register_parameter("weight", nn::construction_empty({dim_}), /*requires_grad=*/false);
    }
    torch::Tensor forward(const torch::Tensor& x) {
        // Cast to fp32 for the variance calc, then cast back — matches HF.
        auto orig_dtype = x.scalar_type();
        auto x32 = x.to(torch::kFloat32);
        auto rms = torch::rsqrt(x32.pow(2).mean(-1, /*keepdim=*/true) + eps_);
        return (x32 * rms).to(orig_dtype) * weight;
    }
    torch::Tensor weight;
    int64_t dim_;
    double eps_;
};
TORCH_MODULE(RMSNorm);

// ---------- Qwen3 attention (grouped-query, with q/k RMSNorm + RoPE) ----------
struct Qwen3AttentionImpl : torch::nn::Module {
    Qwen3AttentionImpl(int hidden_size, int num_heads, int num_kv_heads,
                       int head_dim, double rope_theta);
    // input: [B, T, hidden]; rope: [T, head_dim/2] complex (precomputed)
    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& freqs_cos,
                          const torch::Tensor& freqs_sin);

    foxburrow::nn::Linear q_proj{nullptr};
    foxburrow::nn::Linear k_proj{nullptr};
    foxburrow::nn::Linear v_proj{nullptr};
    foxburrow::nn::Linear o_proj{nullptr};
    RMSNorm q_norm{nullptr};
    RMSNorm k_norm{nullptr};

    int hidden_;
    int num_heads_;
    int num_kv_heads_;
    int head_dim_;
};
TORCH_MODULE(Qwen3Attention);

// ---------- Qwen3 SwiGLU MLP ----------
struct Qwen3MLPImpl : torch::nn::Module {
    Qwen3MLPImpl(int hidden_size, int intermediate_size);
    torch::Tensor forward(const torch::Tensor& x);
    foxburrow::nn::Linear gate_proj{nullptr};
    foxburrow::nn::Linear up_proj{nullptr};
    foxburrow::nn::Linear down_proj{nullptr};
};
TORCH_MODULE(Qwen3MLP);

// ---------- Qwen3 decoder layer ----------
struct Qwen3DecoderLayerImpl : torch::nn::Module {
    Qwen3DecoderLayerImpl(int hidden_size, int intermediate_size,
                          int num_heads, int num_kv_heads,
                          int head_dim, double rope_theta);
    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& freqs_cos,
                          const torch::Tensor& freqs_sin);

    Qwen3Attention self_attn{nullptr};
    Qwen3MLP mlp{nullptr};
    RMSNorm input_layernorm{nullptr};
    RMSNorm post_attention_layernorm{nullptr};
};
TORCH_MODULE(Qwen3DecoderLayer);

// Streaming source for Qwen3 decoder layers. When set, each layer's weights
// are loaded from the pinned host safetensors buffer (with optional fp8→bf16
// dequant) just before its forward, then freed afterwards. Lets the 8 GB
// 4060 Ti run Qwen3-4B which doesn't fit at bf16 (~8 GiB params).
struct Qwen3StreamingSource {
    // FALLBACK ONLY: the file's PATH. Re-opened per layer when (and only when)
    // no host master is set; nothing stays open between layers. The master is
    // the source; this is what a missing master degrades to, and it costs a
    // full read every layer, which is exactly why a master always exists.
    std::filesystem::path file;
    // HOST MASTER holding every streamed block at file dtype. When set, blocks are
    // fetched from RAM and the mmap is never touched on the hot path -- which is
    // the whole point: these are the largest models on the box and they were
    // re-reading from DISK on every load.
    // OWNING — the streaming source outlives the loader call and is read per
    // block per step. As a raw pointer the pool could erase the master while a
    // forward was still reading it (see ComponentModel::LoadFn).
    std::shared_ptr<const Weights> host;
    bool is_fp8_mixed = false;        // true for ComfyUI's fp8_mixed Qwen3
    // NVFP4 WEIGHT-ONLY (W4A16) streaming. Set for checkpoints whose linears
    // carry full_precision_matrix_mult -- MiniMax-H3's Qwen3-VL-32B is the
    // case. The packed 4-bit weights are streamed AS PACKED and installed via
    // LinearImpl::use_nvfp4_weight_only; they are never dequantised to bf16.
    //
    // That is not a preference. Dequantising costs ~4x the bytes over PCIe per
    // layer (16 bits/param vs ~4.5), which on a Gen3 link is the entire budget,
    // and it is also numerically wrong for these layers: full_precision_matrix_mult
    // means the model was not calibrated for 4-bit activations, so the fp4
    // tensor-core path is off the table and weight-only is the only correct GEMM.
    bool nvfp4_weight_only = false;
    // INT8 W8A8 + ConvRot streaming (ComfyUI's int8_tensorwise). Mutually
    // exclusive with nvfp4_weight_only in practice — they describe different
    // checkpoints — but both are checked independently so a mixed file would
    // install whichever format each layer actually carries.
    bool int8_convrot = false;
    torch::Device device{torch::kCPU};
    c10::ScalarType dtype = c10::kBFloat16;
    // BlockPrefetcher lookahead depth (0 = auto-tune from VRAM headroom).
    // Resolved by the dispatcher from the per-GPU INI `prefetch_depth`
    // and passed through ZImagePipeline at load_qwen() time.
    int prefetch_depth = 0;
    // Component these streamed layers belong to, as residency files it. Captured
    // in set_streaming_source (inside the ComponentStore's tenant scope), not
    // supplied by callers -- the prefetcher is built lazily in forward() where
    // that scope is long gone. See DiTStreamingSource::tenant.
    std::string tenant;
    bool enabled() const { return host != nullptr || !file.empty(); }
};

// Exact bump storage consumed by the real streamed loader, including load
// temporaries. The caller supplies a shape-only layer and a prepared source.
std::size_t qwen3_stream_layer_bytes(torch::nn::Module& layer, int index,
                                    const Qwen3StreamingSource& source);

// ---------- Qwen3 model (text encoder for Z-Image) ----------
//
// Returns the penultimate hidden state (the input to the last layer, after
// the second-to-last layer's residual update — matches HF's
// hidden_states[-2]). Shape: [B, T, 2560]. No final RMSNorm applied.
struct Qwen3ModelImpl : torch::nn::Module {
    // Out-of-line dtor so unique_ptr<BlockPrefetcher> (forward-declared
    // below) doesn't require the complete type in every consumer TU.
    // Same trick as S3DiTImpl.
    ~Qwen3ModelImpl();

    Qwen3ModelImpl(int vocab_size = 151936,
                   int hidden_size = 2560,
                   int num_layers = 36,
                   int num_heads = 32,
                   int num_kv_heads = 8,
                   int head_dim = 128,
                   int intermediate_size = 9728,
                   double rope_theta = 1000000.0,
                   int max_pos = 40960);

    // input_ids: [B, T] int64. Returns penultimate hidden state [B, T, hidden].
    torch::Tensor encode_penultimate(const torch::Tensor& input_ids);

    // Capture hidden states AFTER specific decoder layers (0-indexed) and
    // concatenate along the feature dim. Used by FLUX.2-klein-9B which
    // expects ctx = concat(hidden_states[9, 18, 27]) → 3×hidden_size feats.
    // HF's hidden_states[k] = output of layer (k-1), so the caller passes
    // 0-indexed layer indices already adjusted (e.g. [8, 17, 26] for the
    // HF convention 1-indexed [9, 18, 27]).
    //
    // Returns [B, T, hidden_size * layer_idxs.size()]. Streamed forward
    // honors layer_idxs: the captured tensors are .clone()'d so they
    // survive past the moment the layer is unloaded.
    torch::Tensor encode_concat_layers(
        const torch::Tensor& input_ids,
        const std::vector<int>& layer_idxs);

    // VLM-conditioned encode: PRE-BUILT input embeddings and EXTERNAL rope
    // tables, returning the LAST layer's output with no final norm.
    //
    // Three things this exists for, none of which encode_penultimate can express:
    //
    //   * The embeddings are not embed_tokens(ids). A vision block splices the
    //     projected image patches into the middle of the sequence, so the caller
    //     assembles them.
    //   * Rope is 3D (MRoPE) and interleaved across the head dim, because an
    //     image occupies a rectangle of positions rather than a run of them.
    //     build_freqs_ can only make the 1D table.
    //   * DeepStack: the vision tower's intermediate features are ADDED into the
    //     hidden state at image positions after each of the first N layers.
    //     `deepstack` is one [n_image_tokens, hidden] tensor per such layer and
    //     `visual_mask` is the [T] bool selecting those positions.
    //
    // Streams layers exactly as the other entry points do, which is what makes a
    // 32B encoder run on a 32 GiB card at all.
    torch::Tensor encode_embeds_mrope(
        const torch::Tensor& embeds,
        const torch::Tensor& cos, const torch::Tensor& sin,
        const std::vector<torch::Tensor>& deepstack,
        const torch::Tensor& visual_mask);

    foxburrow::nn::Embedding embed_tokens{nullptr};
    torch::nn::ModuleList layers{nullptr};
    RMSNorm norm{nullptr};   // final norm (not applied in encode_penultimate, but loaded for completeness)

    int num_layers_;
    int head_dim_;
    int max_pos_;
    double rope_theta_;

    // Sequence-owned tables do not mutate a shared encoder and retain no
    // stage workspace on a cached model between requests.
    std::pair<torch::Tensor, torch::Tensor> build_freqs_(
        const plan::Dim& seq_len, torch::Device device, c10::ScalarType dtype) const;

    // If set, decoder layers stream their weights from pinned host RAM on
    // demand (one layer resident at a time, ~200 MiB instead of 7.3 GiB).
    // Tenant captured here for the same reason as the DiT's: every caller is a
    // ComponentStore loader lambda, so the name is ambient at this point and
    // gone by the time forward() builds the prefetcher.
    void set_streaming_source(Qwen3StreamingSource src) {
        streamer_ = std::move(src);
        if (streamer_.tenant.empty())
            streamer_.tenant = fb::WeightTenantScope::current();
    }
    void materialize_diffusion_layers(const Qwen3StreamingSource& source);
    Qwen3StreamingSource streamer_;
    // Forward declared so the header doesn't drag in cuda_runtime; lives in
    // qwen3_encoder.cpp with the rest of the streaming machinery.
    std::unique_ptr<class StreamedBlockSequence> stream_session_;   // the shared streamed walk (run_layers_)
    bool streaming_() const;
    void run_layers_(const std::function<void(std::size_t)>& layer);
};
TORCH_MODULE(Qwen3Model);

// §7.6.2 process-wide content-addressed Qwen3 text-encoder cache, SHARED across
// the Z-Image (Qwen3-4B) and Flux2 (Qwen3-8B) pipelines. The two encoders are
// DIFFERENT files → DIFFERENT content_tag → DISTINCT content-keyed entries in the
// ONE cache, so there is no aliasing between families; they simply share the cache
// machinery (and would share a physical GPU copy only if byte-identical, which they
// are not). One refcounted GPU copy per (payload, device, dtype). Defined once in
// zimage_pipeline.cpp; Flux2 routes through the same instance.
template <typename HolderT> class ComponentStore;
ComponentStore<Qwen3Model>& qwen_module_cache();

}  // namespace foxburrow
