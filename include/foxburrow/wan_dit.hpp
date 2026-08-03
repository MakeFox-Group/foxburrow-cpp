#pragma once

#include "foxburrow/weights.hpp"

// WanDiT — the Wan 2.2 TI2V-5B diffusion transformer.
//
// Reference: ~/dev/comfyui-ref/comfy/ldm/wan/model.py (class WanModel). ComfyUI is
// the ground truth here, not the official Wan repo — the two differ in dtype
// discipline (official wraps the modulation/norm path in fp32 autocast and asserts
// on it; ComfyUI runs it at model dtype with those asserts commented out). We match
// ComfyUI, because that is what the community weights and LoRAs are validated
// against.
//
// TI2V-5B geometry (config.json):
//   num_layers 30, dim 3072, ffn_dim 14336, num_heads 24 (head_dim 128),
//   patch (1,2,2), in_dim = out_dim = 48, text_dim 4096, text_len 512,
//   freq_dim 256, qk_norm RMSNorm eps 1e-6, cross_attn_norm true.
//
// Note the 5B is a T2V-architecture model: in_dim == out_dim == 48, so there is NO
// channel-concat image conditioning (that is the A14B I2V path, in_dim 36). The 5B
// does image-to-video by overwriting latent frame 0 with the clean image latent
// every step and giving that frame timestep 0 — a PER-TOKEN timestep, which is why
// `t` here is [B, T_latent] rather than a scalar, and why the modulation path takes
// the ndim>=4 branch. See WanPipeline for the mask/timestep construction.
//
// Reuses foxburrow::sinusoidal_timestep_embedding and layer_norm_no_affine from
// dit_common (verified bit-compatible with Wan's own: same frequency ladder,
// cos-before-sin concat order, affine-free LN at eps 1e-6), and foxburrow::nn::Linear
// for its native fp8 (_scaled_mm) and at-output LoRA support — the turbo LoRA and a
// style LoRA stack on top of an fp8 base without materialising a bf16 weight.

#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/safetensors.hpp"

#include <torch/torch.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace foxburrow {

// Which conditioning scheme the checkpoint uses. They are NOT interchangeable:
// the 5B is a T2V-architecture model conditioned by overwriting latent frame 0,
// while A14B I2V takes a 36-channel input that is [mask(4) | cond_latent(16) |
// noisy(16)] concatenated on the channel axis.
enum class WanCondMode {
    FrameZero,   // 5B TI2V: in_dim == out_dim, frame-0 overwrite + per-frame timestep
    ChannelConcat,  // A14B I2V: in_dim 36, out_dim 16
};

struct WanDiTConfig {
    int64_t dim         = 3072;
    int64_t ffn_dim     = 14336;
    int     num_layers  = 30;
    int     num_heads   = 24;      // head_dim = dim / num_heads = 128
    int64_t in_dim      = 48;
    int64_t out_dim     = 48;
    int64_t text_dim    = 4096;
    int     text_len    = 512;
    int     freq_dim    = 256;
    double  eps         = 1e-6;
    // patch is (1,2,2) for every shipped Wan model; kept explicit because the
    // head's output width and unpatchify both derive from prod(patch).
    int64_t patch_t = 1, patch_h = 2, patch_w = 2;

    // Evaluate the FFN in slices of this many tokens (0 = whole sequence).
    // The FFN widens 3072 -> 14336, so its intermediate is by far the largest
    // transient in the model — 782 MiB at 27280 tokens, doubled by gelu. It is
    // pointwise across tokens, so slicing is EXACT. This is what lets full
    // 720p/5s sampling fit on a 12 GiB card; see WanDiTBlockImpl::ffn_forward.
    // OFF by default. Slicing costs ~7% of sampling time once CFG is batched
    // (2582 vs 2402 ms/step at 1280x704x61f) and buys 0.63 GiB — a poor trade on a
    // card with headroom. Set it when VRAM is the binding constraint: it is what
    // made 720p fit on a 12 GiB card, and video is 5080-only today only because
    // the 4070 denies the DiT stage.
    int64_t ffn_chunk_tokens = 0;

    // Conditioning scheme — see WanCondMode.
    WanCondMode cond_mode = WanCondMode::FrameZero;

    // The checkpoint ships pre-quantized fp8 (Comfy-Org "fp8_scaled"): E4M3 weights
    // beside an F32 `.scale_weight`, and often a pre-calibrated `.scale_input`
    // activation scale. When true the loader wires those straight onto the native
    // _scaled_mm path instead of dequantising to bf16 — which is the whole point of
    // shipping fp8, and is what makes a 14B expert fit at 14.3 GiB instead of 28.6.
    bool prefer_fp8_native = true;

    // Use the in-tree SageAttention kernel (INT8 QK / FP8 PV) instead of SDPA.
    // Wan qualifies on every count: unmasked, head_dim 128, [B,H,L,D].
    //
    // ON by default, unlike the image DiTs. Attention dominates at video token
    // counts and the measurement is decisive: 6415 -> 4697 ms/step at
    // 1280x704x121f, a 27% cut, with output that stays compositionally
    // indistinguishable frame-for-frame. Quantization error in a 30-block
    // network compounds and would visibly diverge if it mattered here; it does
    // not. Set false to fall back to bit-exact SDPA.
    bool use_sage = true;
};

// RMSNorm with a learned gain over the FULL model dim (not per-head). Applied to
// q and k BEFORE the head split — matches ComfyUI, which normalises the [B,L,3072]
// projection and only then views it as [B,L,24,128]. Reduction in fp32.
struct WanDiTRMSNormImpl : torch::nn::Cloneable<WanDiTRMSNormImpl> {
    WanDiTRMSNormImpl(int64_t dim, double eps);
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);
    torch::Tensor weight;
    int64_t dim_;
    double  eps_;
};
TORCH_MODULE(WanDiTRMSNorm);

// Self-attention with 3D RoPE on q and k. No mask, no windowing: Wan attends
// densely over all F*Hp*Wp tokens.
struct WanDiTSelfAttnImpl : torch::nn::Cloneable<WanDiTSelfAttnImpl> {
    WanDiTSelfAttnImpl(const WanDiTConfig& cfg);
    void reset() override;
    // freqs: [1, L, 1, head_dim/2, 2, 2] real rotation matrices (see build_rope).
    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& freqs);
    nn::Linear  q{nullptr}, k{nullptr}, v{nullptr}, o{nullptr};
    WanDiTRMSNorm  norm_q{nullptr}, norm_k{nullptr};
    WanDiTConfig cfg_;
};
TORCH_MODULE(WanDiTSelfAttn);

// T2V cross-attention: q from the video tokens, k/v from the umT5 context. No RoPE
// and no mask — the context is zero-padded to text_len and attended in full, which
// is load-bearing for output parity (text_embedding(0) is not zero because of the
// bias, and those rows ARE attended).
struct WanDiTCrossAttnImpl : torch::nn::Cloneable<WanDiTCrossAttnImpl> {
    WanDiTCrossAttnImpl(const WanDiTConfig& cfg);
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& context);
    nn::Linear  q{nullptr}, k{nullptr}, v{nullptr}, o{nullptr};
    WanDiTRMSNorm  norm_q{nullptr}, norm_k{nullptr};
    WanDiTConfig cfg_;
};
TORCH_MODULE(WanDiTCrossAttn);

// One transformer block: self-attn -> cross-attn -> FFN, all pre-norm and residual.
// Modulation is PixArt-style: a per-block learned [1,6,dim] table added to the
// globally computed e0, then split into (shift1, scale1, gate1, shift2, scale2,
// gate2). Cross-attention is deliberately NOT modulated.
struct WanDiTBlockImpl : torch::nn::Cloneable<WanDiTBlockImpl> {
    WanDiTBlockImpl(const WanDiTConfig& cfg);
    void reset() override;
    // e0: [B, T_latent, 6, dim] — per-FRAME modulation, broadcast to tokens.
    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& e0,
                          const torch::Tensor& freqs, const torch::Tensor& context);
    WanDiTSelfAttn  self_attn{nullptr};
    WanDiTCrossAttn cross_attn{nullptr};
    torch::nn::LayerNorm norm3{nullptr};      // affine; the only normed layer with weights
    nn::Linear ffn0{nullptr}, ffn2{nullptr};  // state-dict keys ffn.0 / ffn.2
    torch::Tensor modulation;                 // [1, 6, dim]
    WanDiTConfig cfg_;

private:
    // Token-sliced FFN; see the definition for why this is exact.
    torch::Tensor ffn_forward(const torch::Tensor& h);
};
TORCH_MODULE(WanDiTBlock);

class WanDiTImpl : public torch::nn::Module {
    // HOST MASTER at file dtype. When set, load() reads RAM instead of the mmap:
    // Wan does a full resident load rather than block-streaming, so without this
    // every reload re-reads multi-GiB weights from DISK.
public:
    // OWNING — see ComponentModel::LoadFn.
    std::shared_ptr<const foxburrow::Weights> host_src_;
    void set_host_src(std::shared_ptr<const foxburrow::Weights> w) { host_src_ = std::move(w); }
private:

public:
    explicit WanDiTImpl(const WanDiTConfig& cfg = {});

    // x: [B, 48, F, H, W] latent (F/H/W in LATENT units).
    // t: [B, T_latent] per-frame timestep (see the header note on I2V).
    // context: [B, 512, 4096] umT5 embeddings, zero-padded.
    // Returns [B, 48, F, H, W] velocity prediction.
    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& t,
                          const torch::Tensor& context);

    void load(SafetensorsFile& f, torch::Device device, c10::ScalarType dtype);

    const WanDiTConfig& config() const { return cfg_; }

    // Per-(F,Hp,Wp) RoPE table, memoised. Axis split for head_dim 128 is
    // [44,42,42] -> 22/21/21 complex pairs; note the TIME axis gets one more pair
    // than the spatial axes, which is not a clean 3-way split.
    torch::Tensor build_rope(int64_t F, int64_t Hp, int64_t Wp, torch::Device dev);

    // Enumerate submodules against their CHECKPOINT key (blocks.N.ffn.0, ...),
    // which is also the key convention LoRA files use. Shared by load() and
    // apply_wan_lora() so the flattened-name mapping lives in exactly one place.
    void visit_linears(const std::function<void(const std::string&, nn::Linear&)>& fn);
    void visit_norm_gains(const std::function<void(const std::string&, torch::Tensor&)>& fn);
    void apply_patch_embed_bias_diff(SafetensorsFile& f, const std::string& prefix,
                                     float scale, int* counter);

    // Drop all at-output LoRA factors. Does NOT undo the dense `.diff` deltas —
    // see lora_dirty().
    int clear_wan_loras();

    // Quantize the transformer block linears to E4M3 and switch them onto the
    // native fp8 GEMM, releasing their bf16 storage. Roughly halves resident
    // weights, which is what lets the DiT sample at full geometry on a 12 GiB
    // card. Requires the module to have been loaded BF16 (at::_scaled_mm emits
    // bf16). At-output LoRA is unaffected and still applies — that is precisely
    // why the LoRA path folds at output rather than into `weight`.
    int quantize_blocks_to_fp8();

    // True once a LoRA's dense diffs have been folded into norm gains / the patch
    // embed bias, which cannot be undone in place. Switching LoRA sets after this
    // requires reloading the checkpoint.
    bool lora_dirty() const { return lora_dirty_; }
    void mark_lora_dirty() { lora_dirty_ = true; }

private:
    bool lora_dirty_ = false;
    WanDiTConfig cfg_;
    torch::nn::Conv3d patch_embedding{nullptr};
    nn::Linear text_embedding0{nullptr}, text_embedding2{nullptr};
    nn::Linear time_embedding0{nullptr}, time_embedding2{nullptr};
    nn::Linear time_projection1{nullptr};
    std::vector<WanDiTBlock> blocks_;
    nn::Linear head_head{nullptr};
    torch::Tensor head_modulation;   // [1, 2, dim]
};
TORCH_MODULE(WanDiT);

// Derive the architecture from the checkpoint rather than hardcoding a variant.
// Every field that differs between the 5B and A14B is recoverable from tensor
// shapes — dim and in_dim from patch_embedding, out_dim from the head width over
// prod(patch), ffn_dim from ffn.0, and the layer count by scanning block indices —
// so a new Wan variant does not need a new code path just to be loaded.
//   5B TI2V : dim 3072, ffn 14336, 30 layers, 24 heads, in 48 / out 48
//   A14B I2V: dim 5120, ffn 13824, 40 layers, 40 heads, in 36 / out 16
WanDiTConfig wan_dit_config_from(SafetensorsFile& f);

// Apply a Wan LoRA (Kijai / Comfy-Org convention) to a loaded DiT.
//
// Wan LoRAs differ from the kohya files foxburrow::apply_lora handles in three
// ways that all matter, so this is a separate entry point rather than a prefix
// argument:
//   * keys are DOTTED module paths under "diffusion_model.", not underscore
//     mangled — apply_lora would match nothing and report success;
//   * there are no `alpha` tensors, which means alpha == rank and the usual
//     alpha/rank factor is exactly 1.0, so `scale` alone governs strength;
//   * beyond low-rank pairs they carry dense `diff` / `diff_b` deltas for norm
//     gains and biases, which a pure lora_up/lora_down applier would drop —
//     these are precisely what the turbo LoRA needs to shift the model onto a
//     4-step schedule, so dropping them quietly ruins the output.
//
// Low-rank pairs and bias deltas are applied AT-OUTPUT (they survive an fp8
// base and stay independently evictable); dense norm diffs are folded in place
// and set lora_dirty(). Returns the number of modules patched, and accumulates
// the added GPU bytes into *out_bytes for the VRAM ledger.
int apply_wan_lora(WanDiTImpl& dit, SafetensorsFile& f, float scale,
                   std::size_t* out_bytes = nullptr);

}  // namespace foxburrow
