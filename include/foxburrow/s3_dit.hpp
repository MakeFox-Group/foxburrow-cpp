#pragma once

#include "foxburrow/weights.hpp"

#include "foxburrow/cuda_arena.hpp"      // WeightTenantScope — names the block rings
#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/qwen3_encoder.hpp"   // for RMSNorm
#include "foxburrow/safetensors.hpp"

#include <mutex>
#include <torch/torch.h>

#include <filesystem>

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace foxburrow {

// Why a LoRA could not be applied, the first reason: written by whichever thread
// loads a block (the block stream's own) and read by the sampler's after the
// forward, so it is kept under a lock.
class ZImageLoraFailure {
public:
    bool failed() const { std::lock_guard lock(mutex_); return !text_.empty(); }
    std::string text() const { std::lock_guard lock(mutex_); return text_; }
    // (the first failure is the one reported)
    void set(std::string text) { std::lock_guard lock(mutex_); if (text_.empty()) text_ = std::move(text); }
private:
    mutable std::mutex mutex_;
    std::string text_;
};

// One target of one main block that a LoRA file has an adapter for: which of
// the applier's targets (an index into its table), and the stem the file hangs
// the adapter on.
struct ZImageLoraTarget {
    int target = 0;
    std::string stem;
    bool needs_base = false;   // its adapter type computes its delta from the weight (DoRA, ...)
};

// One Z-Image LoRA to apply on top of the base DiT block weights.
struct ZImageLora {
    std::shared_ptr<const Weights> bag;   // RAM-resident adapter file (LoraMasterModel); read per block
    float scale = 1.0f;       // user weight (the file's alpha / rank is the shared reader's to apply)
    std::string name;         // for logging
    // What the file has for each main block, by block number: resolved ONCE,
    // when the LoRA is installed for a job (zimage_resolve_lora), so that
    // nothing is looked up by name per block per step.
    std::vector<std::vector<ZImageLoraTarget>> layers;
    // Why this LoRA could not be applied to some block, if it could not: set by
    // the applier (which runs inside a streamed forward and must not throw
    // there) and read by the pipeline after the forward, which fails the job.
    std::shared_ptr<ZImageLoraFailure> failure = std::make_shared<ZImageLoraFailure>();
};

// What a LoRA file has for the Z-Image applier, filled into `lora.layers`:
// how many (block, target) adapters it will apply, and how many of the file's
// module stems no target takes (with one of them, for the log).
struct ZImageLoraResolution {
    std::size_t bound = 0;
    std::size_t unread = 0;
    std::string unread_example;
};
ZImageLoraResolution zimage_resolve_lora(ZImageLora& lora);

// Streaming source for S3-DiT block weights. When enabled, the DiT does NOT
// keep its 34 main+refiner block weights resident on the GPU. Instead, each
// block's params are copied from the pinned host safetensors buffer to GPU
// immediately before its forward, then freed afterwards. This trades ~6s of
// PCIe transfer per generation for the ability to run the bf16 DiT on a
// card that can't hold all 11.46 GiB of params at once (e.g. RTX 4070 12GB).
struct DiTStreamingSource {
    // FALLBACK ONLY -- see Qwen3StreamingSource::file. Path, re-opened per
    // block only when no host master is set.
    std::filesystem::path file;
    // HOST MASTER holding every streamed block at the ready dtype. When set the
    // prefetcher reads RAM and never touches the mmap -- see BlockPrefetcher::
    // configure_host. Without it these multi-GiB DiTs re-read from DISK on every
    // load, which is exactly the churn the host tier exists to remove.
    // OWNING — see ComponentModel::LoadFn. Read per block per step, so its
    // lifetime must not be the host pool's eviction order.
    std::shared_ptr<const Weights> host;
    std::function<std::optional<std::string>(const std::string&)> mapper;
    torch::Device device{torch::kCPU};
    c10::ScalarType dtype = c10::kBFloat16;
    // Optional LoRAs to merge into each block after the base weights load.
    // Empty = no LoRA. Applied additively in fp32 then cast back to dtype.
    std::vector<ZImageLora> loras;
    // BlockPrefetcher depth (0 = auto-tune from VRAM headroom).
    // Resolved by the dispatcher from the per-GPU INI value
    // (`[GPU-...] prefetch_depth`) falling back to `[defaults] prefetch_depth`.
    int prefetch_depth = 0;
    // Component this DiT's streamed blocks belong to, as residency files it
    // (component_tenant(label, subkind)). Set by the pipeline while the
    // ComponentStore's WeightTenantScope is open -- the prefetcher itself is
    // built lazily inside forward(), where that scope is long gone, so the name
    // has to be carried here rather than read from the ambient scope.
    //
    // Attributes the block rings to the component so reclaim can price an
    // eviction correctly: dropping this DiT returns its slot bytes AND its ring
    // span, and those rings are gigabytes.
    std::string tenant;
    bool enabled() const { return host != nullptr || !file.empty(); }
};

}  // namespace foxburrow

namespace foxburrow {

// (Re-open namespace; the streaming helper is forward-declared above.)

// S3-DiT — the diffusion transformer used by Z-Image. Single-stream design
// where caption tokens and image-patch tokens are concatenated and processed
// jointly through 30 transformer blocks. Two refiner blocks each precede
// the main stack for noise (x) and caption tokens, separately.
//
// Comfy-format safetensors keys (loaded directly, no remapping):
//   x_embedder.{weight,bias}                : Linear(64 -> 3840) on patches
//   x_pad_token                              : [1, 3840]
//   cap_embedder.0.weight                    : RMSNorm weight (caption hidden 2560)
//   cap_embedder.1.{weight,bias}             : Linear(2560 -> 3840)
//   cap_pad_token                            : [1, 3840]
//   t_embedder.mlp.{0,2}.{weight,bias}       : Linear(256->1024)->SiLU->Linear(1024->256)
//   noise_refiner.{0,1}.*                    : modulation blocks (4 norms + adaLN)
//   context_refiner.{0,1}.*                  : modulation-free blocks
//   layers.{0..29}.*                         : main modulation blocks
//   final_layer.adaLN_modulation.1.{weight,bias} : Linear(256 -> 3840)
//   final_layer.linear.{weight,bias}         : Linear(3840 -> 64)
//
// Inference dtype: bf16 (matches the weight file).

// ---------- Sinusoidal timestep embedding (Z-Image style) ----------
//
// Z-Image's TimestepEmbedder.forward(t) does sincos of `t * t_scale` where
// t_scale=1000 (from config). The pipeline passes a normalized t∈[0,1], so
// default time_factor=1000 here scales it up to the [0,1000] range the model
// was trained on.
// zimage_timestep_embedding moved to dit_common.hpp (sinusoidal_timestep_embedding).

// ---------- Attention with fused QKV ----------
struct ZAttentionImpl : torch::nn::Module {
    ZAttentionImpl(int hidden, int num_heads);
    // x: [B, T, hidden]; freqs_cis_real/imag: [T, head_dim/2]
    torch::Tensor forward(const torch::Tensor& x,
                          const torch::Tensor& freqs_cos,
                          const torch::Tensor& freqs_sin,
                          const torch::Tensor& attn_mask);
    // Fused QKV (cat of q/k/v along output dim).
    foxburrow::nn::Linear qkv{nullptr};   // [3H, H]
    foxburrow::nn::Linear out{nullptr};   // [H, H]
    RMSNorm q_norm{nullptr};              // per-head (head_dim)
    RMSNorm k_norm{nullptr};
    int hidden_;
    int num_heads_;
    int head_dim_;
};
TORCH_MODULE(ZAttention);

// ---------- SwiGLU feed-forward ----------
struct ZFeedForwardImpl : torch::nn::Module {
    ZFeedForwardImpl(int dim, int intermediate);
    torch::Tensor forward(const torch::Tensor& x);
    foxburrow::nn::Linear w1{nullptr};
    foxburrow::nn::Linear w2{nullptr};
    foxburrow::nn::Linear w3{nullptr};
};
TORCH_MODULE(ZFeedForward);

// ---------- Transformer block ----------
//
// modulation=true: uses adaLN scale/gate per stage (main layers, noise_refiner).
// modulation=false: simple pre-norm transformer (context_refiner).
struct ZBlockImpl : torch::nn::Module {
    ZBlockImpl(int dim, int num_heads, int intermediate,
               bool modulation, int adaln_in_dim = 256);
    torch::Tensor forward(const torch::Tensor& x,
                          const torch::Tensor& freqs_cos,
                          const torch::Tensor& freqs_sin,
                          const torch::Tensor& adaln_input,  // [B, 256], or {} if !modulation
                          const torch::Tensor& attn_mask);

    ZAttention attention{nullptr};
    ZFeedForward feed_forward{nullptr};
    RMSNorm attention_norm1{nullptr};
    RMSNorm attention_norm2{nullptr};
    RMSNorm ffn_norm1{nullptr};
    RMSNorm ffn_norm2{nullptr};
    // adaLN: SiLU(adaln_input) → Linear(256 -> 4*dim)
    foxburrow::nn::Linear adaln{nullptr};
    bool modulation_;
    int dim_;
};
TORCH_MODULE(ZBlock);

// ---------- Final layer ----------
//
// Per diffusers: `norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)`.
// This is **LayerNorm** (mean-subtracted), NOT RMSNorm, and has NO learnable
// weight/bias — so the file has nothing to load for it. We compute it inline.
struct ZFinalLayerImpl : torch::nn::Module {
    ZFinalLayerImpl(int dim, int adaln_in_dim, int out_dim);
    torch::Tensor forward(const torch::Tensor& x,
                          const torch::Tensor& adaln_input);
    // No norm module — `nn.LayerNorm(..., elementwise_affine=False)` has no params.
    foxburrow::nn::Linear adaln{nullptr};   // adaLN_modulation.1 (Linear(256 -> dim))
    foxburrow::nn::Linear linear{nullptr};
};
TORCH_MODULE(ZFinalLayer);

// ---------- Timestep embedder ----------
struct ZTimeEmbedderImpl : torch::nn::Module {
    ZTimeEmbedderImpl(int in_dim, int hidden, int out_dim);
    torch::Tensor forward(const torch::Tensor& t);
    foxburrow::nn::Linear mlp0{nullptr};
    foxburrow::nn::Linear mlp2{nullptr};
};
TORCH_MODULE(ZTimeEmbedder);

// ---------- Caption embedder ----------
struct ZCapEmbedderImpl : torch::nn::Module {
    ZCapEmbedderImpl(int in_dim, int out_dim);
    torch::Tensor forward(const torch::Tensor& cap);
    RMSNorm norm{nullptr};           // index "0" in safetensors
    foxburrow::nn::Linear proj{nullptr};   // index "1"
};
TORCH_MODULE(ZCapEmbedder);

// ---------- Full S3-DiT ----------
//
// Forward inputs:
//   x:        noisy latent [B, 16, H_lat, W_lat]    (fp/bf16 on GPU)
//   t:        timestep      [B]
//   cap:      text embeddings [B, T_cap, 2560]      (bf16, from Qwen3)
//
// Returns velocity prediction [B, 16, H_lat, W_lat] (same dtype as x).
struct S3DiTImpl : torch::nn::Module {
    // Destructor declared (not = default in header) so the auto-generated
    // unique_ptr<StreamedBlockSequence>::~unique_ptr<> doesn't need
    // StreamedBlockSequence to be complete in this header — it's defined out-
    // of-line in s3_dit.cpp where the full block_prefetcher.hpp is visible.
    ~S3DiTImpl();

    S3DiTImpl(int dim = 3840,
              int num_heads = 30,
              int num_layers = 30,
              int n_refiner_layers = 2,
              int intermediate = 10240,
              int in_channels = 16,
              int patch_size = 2,
              int cap_feat_dim = 2560,
              int t_freq_dim = 256,
              int adaln_in_dim = 256,
              double rope_theta = 256.0,
              std::vector<int> axes_dims = {32, 48, 48},
              std::vector<int> axes_lens = {1536, 512, 512});

    torch::Tensor forward(const torch::Tensor& x,
                          const torch::Tensor& t,
                          const torch::Tensor& cap);

    // Install a streaming source. When set, block weights are streamed in/out
    // around each block forward instead of held resident.
    // CAPTURE THE TENANT HERE, not in the callers.
    //
    // Every caller of this is a ComponentStore loader lambda, which runs inside
    // materialise's WeightTenantScope -- so the name is ambient right now and is
    // gone by the time forward() lazily builds the streamed session. Reading it
    // at this one point names the rings for every pipeline that streams a DiT,
    // with no per-pipeline edit to forget.
    void set_streaming_source(DiTStreamingSource src) {
        streamer_ = std::move(src);
        if (streamer_.tenant.empty())
            streamer_.tenant = fb::WeightTenantScope::current();
    }
    // Replace the LoRA list applied at each block stream-load (mutates the
    // existing streamer). Cheap — takes effect on the next forward.
    void set_streamer_loras(std::vector<ZImageLora> loras) {
        streamer_.loras = std::move(loras);
    }

    foxburrow::nn::Linear x_embedder{nullptr};
    torch::Tensor         x_pad_token;
    ZCapEmbedder          cap_embedder{nullptr};
    torch::Tensor         cap_pad_token;
    ZTimeEmbedder         t_embedder{nullptr};

    torch::nn::ModuleList noise_refiner{nullptr};
    torch::nn::ModuleList context_refiner{nullptr};
    torch::nn::ModuleList layers{nullptr};
    ZFinalLayer           final_layer{nullptr};

    int dim_;
    int num_heads_;
    int head_dim_;
    int in_channels_;
    int patch_size_;
    double rope_theta_;
    std::vector<int> axes_dims_;
    std::vector<int> axes_lens_;

    DiTStreamingSource streamer_;
    // Forward-declared so the header doesn't drag in cuda_runtime / event
    // machinery. Lives in s3_dit.cpp.
    std::unique_ptr<class StreamedBlockSequence> stream_session_;   // the shared streamed walk (forward)
};
TORCH_MODULE(S3DiT);

// Predicate used both by load_with_mapper (to skip streamable params) and by
// the streamer itself (to identify which submodules to load/unload per block).
// Streamable = layers.X.*, noise_refiner.X.*, context_refiner.X.*.
bool zdit_is_streamable_param(const std::string& name);

}  // namespace foxburrow
