#pragma once

// cosmos_dit — the Anima (NVIDIA Cosmos-Predict2-2B "MiniTrainDIT") diffusion
// transformer, plus Anima's in-DiT `llm_adapter` text resampler.
//
// Native C++/libtorch port of comfy/ldm/cosmos/predict2.py (MiniTrainDIT,
// PatchEmbed, Timesteps/TimestepEmbedding, Block, FinalLayer, 3D-RoPE) and
// comfy/ldm/anima/model.py (LLMAdapter + the Anima subclass). Image-only
// (temporal patch T=1); the video machinery is intentionally omitted.
//
// Every submodule/parameter name below mirrors the checkpoint keys EXACTLY
// (under the `model.diffusion_model.` prefix) so a generic named_parameters()
// loader maps file-key -> module-param with no remapping. The `.1`/`.2` index
// segments (nn.Sequential in the reference, where index 0 is a paramless
// SiLU/Rearrange) are reproduced with tiny wrapper modules that register their
// child under the literal name "1"/"2". The three per-block LayerNorms are
// elementwise_affine=false (no params) and computed inline; the 3D-RoPE tables
// are computed, not stored.
//
// Inference dtype: bf16 (matches the weight file); the returned velocity is fp32.

#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/block_prefetcher.hpp"
#include "foxburrow/qwen3_encoder.hpp"   // RMSNorm
#include "foxburrow/safetensors.hpp"
#include "foxburrow/plan_dim.hpp"

#include <torch/torch.h>

#include <string>
#include <vector>

namespace foxburrow {

// Sinusoidal timestep features (Cosmos `Timesteps`): cos|sin, base 10000,
// `t` fed directly (== sigma). Returns [N, dim].
// cosmos_timestep_sincos moved to dit_common.hpp (sinusoidal_timestep_embedding).

// Split-half (NeoX/LLaMA) rotary application. `x` is [B, L, H, Dh]; cos/sin are
// [L, Dh] (already duplicated across the two halves). Runs in fp32.
torch::Tensor cosmos_apply_rope_split_half(const torch::Tensor& x,
                                           const torch::Tensor& cos,
                                           const torch::Tensor& sin);

// ---------- Attention (self or cross), QK-RMSNorm, optional split-half RoPE ----------
// Used by both the DiT (out-proj name "output_proj") and the llm_adapter
// (out-proj name "o_proj"). RoPE is applied only when the cos/sin are defined,
// and q/k can use DIFFERENT position grids (adapter cross-attn: q=target, k=source).
struct CosmosAttentionImpl : torch::nn::Module {
    CosmosAttentionImpl(int query_dim, int context_dim, int n_heads, int head_dim,
                        const std::string& out_name);
    torch::Tensor forward(const torch::Tensor& x,
                          const torch::Tensor& context,
                          const torch::Tensor& q_cos, const torch::Tensor& q_sin,
                          const torch::Tensor& k_cos, const torch::Tensor& k_sin);
    foxburrow::nn::Linear q_proj{nullptr};
    foxburrow::nn::Linear k_proj{nullptr};
    foxburrow::nn::Linear v_proj{nullptr};
    foxburrow::nn::Linear out_proj{nullptr};   // registered under out_name
    RMSNorm q_norm{nullptr};
    RMSNorm k_norm{nullptr};
    int n_heads_, head_dim_;
};
TORCH_MODULE(CosmosAttention);

// ---------- DiT feed-forward (GPT2FeedForward): Linear -> GELU -> Linear, bias-free ----------
struct CosmosMlpImpl : torch::nn::Module {
    CosmosMlpImpl(int dim, int ffn);
    torch::Tensor forward(const torch::Tensor& x);
    foxburrow::nn::Linear layer1{nullptr};
    foxburrow::nn::Linear layer2{nullptr};
};
TORCH_MODULE(CosmosMlp);

// ---------- adaLN-LoRA modulation head: SiLU -> Linear("1") -> Linear("2") ----------
struct CosmosAdalnImpl : torch::nn::Module {
    CosmosAdalnImpl(int dim, int lora_dim, int out_dim);
    torch::Tensor forward(const torch::Tensor& x);
    foxburrow::nn::Linear l1{nullptr};   // registered "1"
    foxburrow::nn::Linear l2{nullptr};   // registered "2"
};
TORCH_MODULE(CosmosAdaln);

// ---------- TimestepEmbedding (t_embedder.1), use_adaln_lora ----------
// forward(sincos) -> adaln_lora [., 3*dim].
struct CosmosTimeEmbedImpl : torch::nn::Module {
    CosmosTimeEmbedImpl(int dim);
    torch::Tensor forward(const torch::Tensor& sincos);
    foxburrow::nn::Linear linear_1{nullptr};
    foxburrow::nn::Linear linear_2{nullptr};
};
TORCH_MODULE(CosmosTimeEmbed);

// wrapper registering its child under "1" (the reference's nn.Sequential[1]).
struct CosmosTEmbedImpl : torch::nn::Module {
    explicit CosmosTEmbedImpl(int dim);
    torch::Tensor forward(const torch::Tensor& sincos) { return one->forward(sincos); }
    CosmosTimeEmbed one{nullptr};   // registered "1"
};
TORCH_MODULE(CosmosTEmbed);

// ---------- Patch embed (x_embedder): Rearrange(2x2 patch) + Linear(68->2048) ----------
// `proj` is a wrapper registering the Linear under "1" (Rearrange is index 0, paramless).
struct CosmosProjImpl : torch::nn::Module {
    CosmosProjImpl(int in_features, int out_features);
    torch::Tensor forward(const torch::Tensor& x) { return one->forward(x); }
    foxburrow::nn::Linear one{nullptr};   // registered "1"
};
TORCH_MODULE(CosmosProj);

struct CosmosPatchEmbedImpl : torch::nn::Module {
    CosmosPatchEmbedImpl(int in_channels_patched, int dim, int patch_spatial);
    // x: [B, C(=17), T(=1), H, W] -> tokens [B, H'*W', dim]  (H'=H/ps, W'=W/ps)
    torch::Tensor forward(const torch::Tensor& x, foxburrow::plan::Dim& out_Hp, foxburrow::plan::Dim& out_Wp);
    CosmosProj proj{nullptr};
    int patch_spatial_;
};
TORCH_MODULE(CosmosPatchEmbed);

// ---------- DiT transformer block (adaLN-LoRA modulated) ----------
struct CosmosBlockImpl : torch::nn::Module {
    CosmosBlockImpl(int dim, int context_dim, int num_heads, int ffn, int adaln_lora_dim);
    // x:[B,L,D]  emb:[B,1,D]  adaln_lora:[B,1,3D]  context:[B,Nctx,ctxdim]  rope:[L,head_dim]
    torch::Tensor forward(const torch::Tensor& x,
                          const torch::Tensor& emb,
                          const torch::Tensor& adaln_lora,
                          const torch::Tensor& context,
                          const torch::Tensor& rope_cos,
                          const torch::Tensor& rope_sin);
    CosmosAttention self_attn{nullptr};
    CosmosAttention cross_attn{nullptr};
    CosmosMlp mlp{nullptr};
    CosmosAdaln adaln_modulation_self_attn{nullptr};
    CosmosAdaln adaln_modulation_cross_attn{nullptr};
    CosmosAdaln adaln_modulation_mlp{nullptr};
    int dim_;
};
TORCH_MODULE(CosmosBlock);

// ---------- Final layer (2-chunk adaLN: shift+scale, no gate) ----------
struct CosmosFinalLayerImpl : torch::nn::Module {
    CosmosFinalLayerImpl(int dim, int adaln_lora_dim, int out_features);
    torch::Tensor forward(const torch::Tensor& x,
                          const torch::Tensor& emb,
                          const torch::Tensor& adaln_lora);
    CosmosAdaln adaln_modulation{nullptr};
    foxburrow::nn::Linear linear{nullptr};
    int dim_;
};
TORCH_MODULE(CosmosFinalLayer);

// adapter MLP: Linear("0", biased) -> GELU -> Linear("2", biased). (GELU is index 1, paramless.)
struct AdapterMlpImpl : torch::nn::Module {
    AdapterMlpImpl(int dim, int ffn);
    torch::Tensor forward(const torch::Tensor& x);
    foxburrow::nn::Linear l0{nullptr};   // registered "0"
    foxburrow::nn::Linear l2{nullptr};   // registered "2"
};
TORCH_MODULE(AdapterMlp);

// ---------- llm_adapter transformer block (self + cross attn, RMSNorm, biased MLP) ----------
struct AdapterBlockImpl : torch::nn::Module {
    AdapterBlockImpl(int model_dim, int source_dim, int num_heads, int head_dim);
    // x: [B, Nt, D] query slots; context: [B, Nq, source_dim]
    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& context,
                          const torch::Tensor& t_cos, const torch::Tensor& t_sin,
                          const torch::Tensor& s_cos, const torch::Tensor& s_sin);
    RMSNorm norm_self_attn{nullptr};
    CosmosAttention self_attn{nullptr};
    RMSNorm norm_cross_attn{nullptr};
    CosmosAttention cross_attn{nullptr};
    RMSNorm norm_mlp{nullptr};
    AdapterMlp mlp{nullptr};
};
TORCH_MODULE(AdapterBlock);

// ---------- llm_adapter (Perceiver-style resampler inside the DiT) ----------
struct LLMAdapterImpl : torch::nn::Module {
    LLMAdapterImpl(int source_dim = 1024, int target_dim = 1024, int model_dim = 1024,
                   int num_layers = 6, int num_heads = 16, double rope_theta = 10000.0,
                   int pad_to = 512);
    // qwen_hidden: [B, Nq, source_dim]; t5_ids: [B, Nt] int64; t5_weights: [B, Nt] or {}.
    // returns context [B, max(Nt, pad_to), target_dim].
    torch::Tensor forward(const torch::Tensor& qwen_hidden,
                          const torch::Tensor& t5_ids,
                          const torch::Tensor& t5_weights);
    void build_rope(const foxburrow::plan::Dim& L, torch::Device device,
                    torch::Tensor& cos, torch::Tensor& sin) const;
    foxburrow::nn::Embedding embed{nullptr};   // [32128, target_dim]
    torch::nn::ModuleList blocks{nullptr};     // AdapterBlock x num_layers
    foxburrow::nn::Linear out_proj{nullptr};   // biased
    RMSNorm norm{nullptr};
    int model_dim_, num_heads_, head_dim_, pad_to_;
    double rope_theta_;
};
TORCH_MODULE(LLMAdapter);

// ---------- Full Anima DiT ----------
struct AnimaDiTImpl : torch::nn::Module {
    // Loaders pass num_blocks from the checkpoint: 28 for the base, 40 for
    // Anima-2.9B. The defaults exist only because the generic component cache
    // default-constructs its module holder before loading.
    AnimaDiTImpl(int model_channels = 2048,
                 int num_blocks = 28,
                 int num_heads = 16,
                 int in_channels = 16,
                 int out_channels = 16,
                 int patch_spatial = 2,
                 int crossattn_emb_channels = 1024,
                 double mlp_ratio = 4.0,
                 int adaln_lora_dim = 256,
                 bool concat_padding_mask = true,
                 double rope_h_ratio = 4.0,
                 double rope_w_ratio = 4.0);

    // x: [B, 16, Hlat, Wlat] fp32; sigma: [B] fp32 (== timestep);
    // qwen_hidden: [B, Nq, 1024]; t5_ids: [B, Nt] int64; t5_weights: [B, Nt] or {}.
    // returns velocity [B, 16, Hlat, Wlat] fp32.
    torch::Tensor forward(const torch::Tensor& x,
                          const torch::Tensor& sigma,
                          const torch::Tensor& qwen_hidden,
                          const torch::Tensor& t5_ids,
                          const torch::Tensor& t5_weights);

    // Same forward, but taking a PRE-COMPUTED cross-attn context (from compute_context).
    //
    // The 5-arg overload above re-runs the whole 6-layer llm_adapter on every call, and the
    // sampler calls it once (or twice, with CFG) per step — so a 30-step guided gen rebuilt
    // ~60 contexts from only a handful of DISTINCT conditionings. The adapter output depends
    // solely on (qwen_hidden, t5_ids, t5_weights), which are fixed per conditioning, so the
    // sampler precomputes one context per distinct conditioning and passes it here.
    //
    // Deliberately a precompute-per-conditioning rather than a cache keyed on tensor
    // identity: prompt-editing, composable-AND and regional each legitimately vary the
    // conditioning, so giving every distinct conditioning its OWN context is correct by
    // construction instead of relying on a key that could alias or miss.
    torch::Tensor forward_with_context(const torch::Tensor& x,
                                       const torch::Tensor& sigma,
                                       const torch::Tensor& context);

    // Regional prompting (attn mode): run ONLY the in-DiT LLM adapter for one region's
    // conditioning → the cross-attention context [B, pad_to_, cross_dim]. run_dit_sampler
    // stacks N of these into RegionalAttnState.region_embeds; each block's cross-attn then
    // composites the regions by the spatial mask (self-attn / DiT trunk run once).
    torch::Tensor compute_context(const torch::Tensor& qwen_hidden,
                                  const torch::Tensor& t5_ids,
                                  const torch::Tensor& t5_weights);

    // Build the [L, head_dim] duplicated cos/sin 3D-RoPE tables for a Hp x Wp
    // (T=1) latent grid, on `device`, in fp32.
    void build_rope(const foxburrow::plan::Dim& Hp, const foxburrow::plan::Dim& Wp, torch::Device device,
                    torch::Tensor& cos, torch::Tensor& sin) const;

    // fp8 promotion of the big projections (self-attn q/k/v/out, cross-attn q/out, MLP both)
    // to the native E4M3 GEMM, with FIRST-GEN activation calibration. `payload` (model content
    // hash) + `arch` (compute capability, e.g. 89 vs 120) key a PERSISTENT RAM calibration store
    // so an evicted+reloaded DiT reuses its scales without re-calibrating, and the sm_89 (4070S)
    // and sm_120 (5080) instances never share scales. Call once after load (no-LoRA hot path).
    void quantize_fp8(const std::string& payload, int arch);
    // Freeze + persist the calibration after the first gen's sampling loop. No-op otherwise.
    void finalize_fp8_calibration();
    bool fp8_active() const { return fp8_active_; }

    void set_streaming_source(std::shared_ptr<const Weights> host, torch::Device device,
                              c10::ScalarType dtype, std::string tenant);
    bool streamed() const noexcept { return static_cast<bool>(stream_host_); }
    void begin_stream_session();
    std::shared_ptr<const Weights> stream_host_;
    torch::Device stream_device_{torch::kCPU};
    c10::ScalarType stream_dtype_ = c10::kBFloat16;
    std::string stream_tenant_;
    // Metadata execution counts the actual sampler/CFG/composable forward calls.
    std::uint64_t metadata_forward_count = 0;
    std::unique_ptr<StreamedBlockSequence> streamed_blocks_;

    CosmosPatchEmbed x_embedder{nullptr};
    CosmosTEmbed t_embedder{nullptr};             // registers child "1" = CosmosTimeEmbed
    RMSNorm t_embedding_norm{nullptr};
    torch::nn::ModuleList blocks{nullptr};        // CosmosBlock x num_blocks
    CosmosFinalLayer final_layer{nullptr};
    LLMAdapter llm_adapter{nullptr};

    int model_channels_, num_heads_, head_dim_, in_channels_, out_channels_;
    int patch_spatial_, adaln_lora_dim_;
    bool concat_padding_mask_;
    double rope_h_ratio_, rope_w_ratio_;

    // fp8 calibration state.
    bool fp8_active_ = false;         // fp8 GEMM enabled on this instance
    bool fp8_needs_calib_ = false;    // first gen still calibrating (store had no scales)
    // The [anima] fp8 policy THIS instance was quantised under. finalize reads
    // these, never runtime_tuning() again: a live reload between quantize and
    // finalize would otherwise persist N scales under a digest naming a
    // different layer list.
    bool fp8_pol_protect_ffn_down_ = false;
    bool fp8_pol_per_channel_ = false;
    std::string fp8_payload_;         // model content hash (persistent-store key)
    int  fp8_arch_ = 0;               // compute capability (per-arch store key)
    // Ordered big-linear list. `protect_down` is passed IN rather than read from
    // runtime_tuning() here, so a caller that also builds the calibration key
    // uses one snapshot for both. Settings reload live (no restart), and a flip
    // landing between the two reads made layers.size() and the layout digest
    // disagree about how many layers there are.
    std::vector<foxburrow::nn::LinearImpl*> fp8_layers(bool protect_down);
};
TORCH_MODULE(AnimaDiT);

}  // namespace foxburrow
