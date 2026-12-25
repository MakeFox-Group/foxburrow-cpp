#pragma once

// MiniMaxH3DiT — the MiniMax-H3 audio+video diffusion transformer.
//
// Reference: ~/dev/comfyui-ref/comfy/ldm/minimax/model.py (ComfyUI 563b98e).
// Config verified against minimax_h3_fl2va_pruned_nvfp4.safetensors:
//
//   50 blocks, hidden 5376, 56 heads x head_dim 128 (inner 7168), ffn 14336
//   video latents 24ch, patch (1,2,2) -> video_patch_dim 96
//   audio latents 32ch, stereo, 40 Hz
//   text_dim 5120  <- Qwen3-VL-32B layer-50 hidden states
//   token_refiner  2 blocks
//   rope.inv_freq  [16], 3 axes -> 48, duplicated -> 96
//
// WHAT MAKES THIS ENGINE DIFFERENT FROM EVERY OTHER ONE IN THE TREE:
//
// 1. ONE SEQUENCE, TWO MODALITIES. Video and audio are denoised JOINTLY in a
//    single packed token stream — [text | cond | audio | video] — not by two
//    models. Attention is full and unmasked across the whole pack, which is how
//    lip sync and sound effects land on the right frame.
//
// 2. TWO TIME SCHEDULES IN ONE FORWARD. The sampler drives the VIDEO sigma
//    (shift 12.0). Audio runs its own shifted schedule (shift 3.0) mapped in
//    closed form, and its returned velocity is multiplied by d(sigma_a)/d(sigma_v)
//    so a single ODE integration over the video schedule is simultaneously
//    correct for audio. Get that derivative wrong and audio desynchronises
//    progressively rather than failing outright.
//
// 3. ADALN IS A CURVE TABLE, NOT A PROJECTION. The pruned checkpoint replaces
//    the 13.04B (39.4%!) conditioning projection with adaln_t_table [1025, 8]:
//    modulation depends only on the timestep, so a 5376-wide projection was
//    almost entirely redundant. adaln_proj.linear is [96768, 8] — 6 modulation
//    params x 3 modalities x 5376. This is why the file is 12.5 GB rather than
//    40 GB, and why the modulation path stays full precision for free.
//
// 4. PER-MODALITY MODULATION. Each of the 6 adaLN outputs carries THREE
//    variants (text / audio / video); `mod_segments` selects which rows of the
//    packed sequence take which. A single-modality broadcast silently produces
//    plausible video with dead audio.
//
// Quantisation: the 200 attn/mlp layers are NVFP4 in exactly the layout LTX
// already loads — weight U8 [out, in/2] + weight_scale F8_E4M3 blocked +
// weight_scale_2 F32 scalar, tagged by a comfy_quant u8 blob holding
// {"format":"nvfp4"}. Everything else (adaLN, norms, embedders, token_refiner,
// all biases, the fp32 output heads) is stored at source precision.

#include "foxburrow/weight_source.hpp"
#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/h3_vdn.hpp"
#include "foxburrow/h3_veda.hpp"
#include "foxburrow/plan_dim.hpp"

#include <torch/torch.h>

#include <filesystem>

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace foxburrow {

// One run of the packed sequence with its adaLN modulation row (timestep row * modalities + modality).
struct H3RowSegment { plan::Dim start, stop; int64_t row = 0; };

class Weights;
class ModelSource;

// Frame-count geometry. H3 accepts 17n+5 latent-domain frames; the VAE is 4x
// temporally causal, so this is the constraint the caller must satisfy.
struct MinimaxH3Geom {
    static constexpr double kFps          = 24.0;
    static constexpr double kAudioLatentHz = 40.0;   // per channel
    static constexpr int    kAudioChannels = 2;      // stereo
    // Video sigma shift the sampler integrates on; audio has its own.
    static constexpr double kSigmaShiftVideo = 12.0;
    // 6.0, from drbaph's workflow for THIS LoRA: MiniMaxH3SigmaShift [12, 6],
    // res_multistep + simple at 10 steps, strength 1.0. drbaph made the pruned
    // conversion we load, so that workflow is the one that matches our exact
    // combination. Comfy's own H3 template says 5.5; ComfyUI's model default
    // says 3.0. All three disagree, and 3.0 -- what we had -- is the only value
    // no published workflow uses.
    //
    // This constant is not just an audio detail. It sets the per-token timestep
    // t_a that the DiT feeds adaLN for the audio rows, and video and audio share
    // ONE attention pack -- so a wrong audio clock perturbs the video through
    // cross-attention, with the error compounding per step. That is exactly the
    // signature chased all night: clean at 4 steps, wrecked at 8, indifferent to
    // geometry and to which LoRA, and maskable only by weakening the LoRA.
    // 3.0. REVERTED from 6.0 -- that produced pure NOISE audio.
    //
    // The workflows' MiniMaxH3SigmaShift [12, 5.5] / [12, 6] are NOT this
    // constant. In ComfyUI that node feeds ModelSamplingAV, where the audio
    // shift sets audio_scale = shift_v / shift_a and rescales the carried latent
    // BEFORE and AFTER sampling (process_latent_in/out). Changing our constant
    // alone moves the DiT's internal audio timestep and the carry factor without
    // the matching latent rescale, so the audio VAE is handed a latent at the
    // wrong magnitude entirely.
    //
    // 3.0 is ComfyUI's MiniMaxH3 sampling_settings default and is what the
    // reference model actually ships with; a workflow overriding the node is a
    // separate, coordinated change we do not currently implement.
    // 6.0, from drbaph's workflow for THIS LoRA: MiniMaxH3SigmaShift [12, 6].
    //
    // It was briefly reverted to 3.0 on a bad conclusion: the "pure noise audio"
    // that reverted it came from a MISSING UN-CARRY in the sampler, not from
    // this value. At 6.0 the carry factor is 12/6 = 2, so that bug was actually
    // milder here than at 3.0's factor of 4 -- the test blamed the wrong thing.
    // 3.0 -- ComfyUI's MiniMaxH3 sampling_settings default, i.e. what you get
    // without a MiniMaxH3SigmaShift node. The LoRA's own instructions specify
    // only "6-8 steps Euler + Beta" and strength 1.0, so the default is the
    // configuration those instructions describe.
    static constexpr double kSigmaShiftAudio = 3.0;
    // Conditioning rows are pinned near t=1 rather than at it — the reference
    // uses 0.999 for visual and 1.0 for audio.
    static constexpr double kVisualCondTimestep = 0.999;
    static constexpr double kAudioCondTimestep  = 1.0;

    // Audio latent rows for a clip of `frames` video frames at kFps.
    static int64_t audio_latents(int frames) {
        return static_cast<int64_t>(
            std::llround((static_cast<double>(frames) / kFps) * kAudioLatentHz));
    }
};

struct MinimaxH3Config {
    int64_t hidden          = 5376;
    int     num_layers      = 50;
    int     refiner_layers  = 2;
    int     num_heads       = 56;
    int64_t head_dim        = 128;
    int64_t ffn             = 14336;
    int64_t latents_dim     = 24;     // video channels
    int64_t audio_dim       = 32;     // audio channels
    int64_t patch_t = 1, patch_h = 2, patch_w = 2;
    int64_t text_dim        = 5120;   // Qwen3-VL hidden
    int64_t time_embed_dim  = 8;      // curve form: adaln_t_table width
    int64_t adaln_grid      = 1025;   // curve table rows
    int64_t rope_inv_len    = 16;
    double  norm_eps        = 1e-5;
    double  qk_norm_eps     = 1e-5;
    double  final_norm_eps  = 1e-5;
    // Stream blocks from host RAM rather than holding all 50 resident. The DiT
    // is ~11.9 GiB packed, which fits a 5090 alongside the VAEs, so this
    // defaults OFF — unlike LTX, whose fp8 checkpoint did not fit.
    bool    stream_blocks   = false;
    // DEEP by design. A block's four quantised linears are ~250 MiB packed
    // NVFP4 and ~430 MiB int8, so on a 32 GiB card with the resident remainder
    // and activations accounted for there is room for well over a dozen in
    // flight -- nothing like the 1-2 that suits a model whose blocks are GiBs.
    //
    // This is the planner's CEILING (card_streaming_depths' family ceiling), not
    // a demand: the plan prices depths 1..16 against the card's memory and picks
    // one. Too LITTLE is the harmful direction -- a shallow queue leaves the copy
    // stream idle between blocks and the PCIe transfer stops hiding behind
    // compute, which on a Gen3 link is the whole cost of streaming. A card's own
    // [GPU-...] prefetch_depth, or prefetch_depth_override, replaces it.
    int     prefetch_depth  = 16;

    // Set by config_from_file from the qkv width; head_dim is fixed at 128 so
    // num_heads follows from it rather than being assumed.
    int64_t inner_from_qkv  = 7168;

    int64_t inner()           const { return num_heads * head_dim; }

    // EXACT transient activation for a forward over `tokens` rows, in bytes,
    // derived from THIS checkpoint's own widths and dtype -- not calibrated, not
    // observed. Every term below is a tensor the forward demonstrably allocates;
    // see the definition for the accounting.
    // `vdn` adds the hybrid attention branch's transients; `frames` sizes its
    // per-frame fp32 state banks (h3_vdn.hpp).
    std::size_t activation_bytes(std::int64_t tokens, std::size_t elem_bytes,
                                 bool sage, bool vdn = false,
                                 std::int64_t frames = 0) const;
    int64_t video_patch_dim() const { return latents_dim * patch_t * patch_h * patch_w; }
};

// q/k RMS-normed attention with split-half rope, no bias anywhere.
struct H3AttentionImpl : torch::nn::Cloneable<H3AttentionImpl> {
    H3AttentionImpl(int64_t hidden, int heads, int64_t head_dim, double eps);
    void reset() override;
    // `rope` is the {cos, sin} pair; empty for the token refiner.
    torch::Tensor forward(const torch::Tensor& x, const std::vector<torch::Tensor>& rope);
    // The same attention for an input the caller hands over (`x` is RESET),
    // with no full-size copy made on the way, after ComfyUI's forward: the
    // projection is normed and rotated a slice of rows at a time straight
    // into the layout the attention kernel reads, the kernel lets each of q,
    // k, v go once quantised, and its output is projected a slice at a time.
    // forward() holds about nine tensors the size of q around the kernel;
    // this holds q, k and v. The plain dense case only: anything else (VDN,
    // Veda, the attention probes, a card with no sage kernel) runs forward().
    torch::Tensor forward_owned(torch::Tensor& x, const std::vector<torch::Tensor>& rope);

    nn::Linear qkv_proj{nullptr}, out_proj{nullptr};
    torch::Tensor q_norm_w, k_norm_w;
    // VDN hybrid attention (see h3_vdn.hpp). Null unless load_h3_vdn equipped
    // this block; consulted only when the per-forward H3VdnCtx says enabled and
    // the call carries rope (DiT blocks — the token refiner has no frame axis).
    H3VdnBranch vdn{nullptr};
    int64_t hidden_, head_dim_;
    int     heads_;
    double  eps_;
};
TORCH_MODULE(H3Attention);

// SwiGLU: fc1 emits 2*ffn and is split into gate/value.
struct H3MLPImpl : torch::nn::Cloneable<H3MLPImpl> {
    H3MLPImpl(int64_t hidden, int64_t ffn);
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);

    nn::Linear fc1{nullptr}, fc2{nullptr};
    int64_t hidden_, ffn_;
};
TORCH_MODULE(H3MLP);

// adaLN modulation from the timestep curve. Emits `expand` parameters for each
// of `modalities` streams: [expand, modalities, hidden] per timestep row.
struct H3AdalnProjImpl : torch::nn::Cloneable<H3AdalnProjImpl> {
    H3AdalnProjImpl(int64_t t_dim, int64_t hidden, int expand, int modalities);
    void reset() override;
    // t_emb: [M, t_dim] -> vector of `expand` tensors, each [M, modalities, hidden]
    //
    // `silu_temb` is the CURVE-MODE adaLN LoRA's input: [M, 2688] rows of
    // silu(t_emb) in the ORIGINAL (unpruned) time-embedding space, one per
    // timestep row. Undefined when no adaLN LoRA is attached.
    std::vector<torch::Tensor> forward(const torch::Tensor& t_emb,
                                       const torch::Tensor& silu_temb = {});

    nn::Linear linear{nullptr};

    // CURVE-MODE adaLN LoRA. NOT a weight patch, and it cannot be one: the
    // pruned checkpoint replaced the 2688-dim time embedder with an 8-dim curve
    // table, so `linear` takes 8 inputs while the LoRA's A is [r, 2688]. There is
    // no matrix to add it to.
    //
    // Instead the delta is evaluated in the ORIGINAL space and added to the
    // projection's OUTPUT, which lives in the same hidden space either way:
    //
    //     x += (B @ (A @ silu_temb^T))^T
    //
    // Held as plain tensors rather than registered parameters so they never
    // enter the module tree -- the same reason the reference keeps them captured
    // rather than as submodules.
    torch::Tensor lora_a, lora_b;   // [r, 2688], [expand*hidden*modalities, r]
    float lora_scale = 1.0f;

    int64_t t_dim_, hidden_;
    int     expand_, modalities_;
};
TORCH_MODULE(H3AdalnProj);

// Token refiner block: pre-norm attention + MLP, NO adaLN (the text stream is
// not timestep-conditioned).
struct H3RefinerBlockImpl : torch::nn::Cloneable<H3RefinerBlockImpl> {
    H3RefinerBlockImpl(const MinimaxH3Config& cfg);
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);

    H3Attention attn{nullptr};
    H3MLP       mlp{nullptr};
    torch::Tensor norm1_w, norm2_w;
    MinimaxH3Config cfg_;
};
TORCH_MODULE(H3RefinerBlock);

struct H3DiTBlockImpl : torch::nn::Cloneable<H3DiTBlockImpl> {
    H3DiTBlockImpl(const MinimaxH3Config& cfg);
    void reset() override;
    // `segs` is {start, stop, adaln_row} per contiguous run; modulation is
    // broadcast over each run rather than gathered per token. See
    // MinimaxH3Pack::segments for why that distinction is worth the loop.
    // `consume_input`: x is the caller's only use of that tensor, and the
    // block accumulates its two residuals INTO it and returns it (ComfyUI's
    // block does the same); otherwise x is left as it was and the block works
    // on a copy. The block loop passes true wherever nothing else holds the
    // running state (the first-block cache holds the first block's input and
    // output).
    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& t_emb,
                          const std::vector<H3RowSegment>& segs,
                          const std::vector<torch::Tensor>& rope,
                          const torch::Tensor& row_map,
                          const torch::Tensor& silu_temb = {},
                          bool consume_input = false);

    // EXACT bytes this block occupies right now, measured from its own tensors.
    //
    // Every parameter and buffer at ITS OWN dtype and numel, so it is right for
    // any format without knowing the format: an NVFP4 linear reports its packed
    // U8 weight plus e4m3 block scales plus the fp32 global scale, a bf16 one
    // reports 2 B/param, an int8 one 1 B/param. A quantised linear's dense
    // `weight` was emptied to [0] by the loader, so it contributes nothing.
    //
    // Only meaningful AFTER the block is loaded. On a freshly-constructed block
    // the dense weights still have full shape and the packed buffers do not
    // exist, which reports a layout that never runs.
    std::size_t vram_bytes() const;

    H3Attention   attn{nullptr};
    H3MLP         mlp{nullptr};
    H3AdalnProj   adaln_proj{nullptr};
    torch::Tensor norm1_w, norm2_w;
    MinimaxH3Config cfg_;
};
TORCH_MODULE(H3DiTBlock);

class MinimaxH3DiTImpl : public torch::nn::Cloneable<MinimaxH3DiTImpl> {
public:
    explicit MinimaxH3DiTImpl(const MinimaxH3Config& cfg = {});
    // Out-of-line so the streamed session's pointer does not need the complete type
    // in every consumer TU — same reason S3DiTImpl and Qwen3ModelImpl do it.
    ~MinimaxH3DiTImpl();
    void reset() override;

    // Read the config back off a checkpoint rather than trusting defaults: the
    // pruned/curve form differs from the reference defaults in time_embed_dim
    // (8, not 2688) and carries adaln_t_table instead of a time embedder.
    static MinimaxH3Config config_from_file(const WeightSource& f);
    // The same, for a file named by a source, WITHOUT reading its weights: the
    // header gives every shape, and the one tensor whose bytes the config needs
    // (layer 0's fc2 comfy_quant blob, on grouped-int8 files that carry one) is
    // read alone. For the callers that hold only the header (planning, request
    // preparation): config_from_file on a header-only open throws on that blob.
    static MinimaxH3Config config_from_source(const ModelSource& source);
    static MinimaxH3Config config_from_file(const SafetensorsFile& f) {
        return config_from_file(WeightSource(const_cast<SafetensorsFile&>(f)));
    }

    // Resident params from `f` -- the file on the cold load, the host master
    // on every re-materialise. `path` is the streaming FALLBACK only.
    void load(const WeightSource& f, const std::filesystem::path& path,
              torch::Device device, c10::ScalarType dtype);

    // ── block streaming ────────────────────────────────────────────────────
    //
    // The 200 quantised linears (4 per block x 50) ARE the checkpoint: 12.5 GiB
    // packed as NVFP4, 21 GiB as int8_convrot. Everything else -- norms, adaLN,
    // embedders, the refiner, the fp32 heads -- is a rounding error beside them
    // and stays resident.
    //
    // With streaming on, load() installs only that resident remainder and the
    // forward pulls each block's four linears in on a copy stream while the
    // previous block computes, then drops them. Peak residency becomes
    // (lookahead + 1) blocks instead of 50, which is what lets a 21 GiB
    // checkpoint plus a 744 MiB LoRA run on a 32 GiB card at all.
    //
    // The walk is the shared StreamedBlockSequence (run_blocks), as every other
    // streamed model's: load_block/free_block are its block loader and release.
    // The session is the stage's: begin_stream_session when the denoise stage
    // takes the module, end_stream_session (its rings retired) when it leaves.
    void load_block(int i);
    void free_block(int i);
    void begin_stream_session();
    void end_stream_session();
    bool streaming() const {
        return cfg_.stream_blocks && (stream_host_ != nullptr || !stream_path_.empty());
    }
    // HOST MASTER for the streamed blocks, at FILE dtype (packed NVFP4 / int8
    // stay packed). Once set, load_block reads RAM and never opens a file.
    // OWNING: held for the module's life because load_block reads it per block
    // per step. Set by the pipeline right after load().
    void set_stream_host(std::shared_ptr<const Weights> w) { stream_host_ = std::move(w); }

    // Attach a LoRA AT OUTPUT and return how many modules it hit.
    //
    // At-output rather than baked, and that is forced rather than preferred:
    // these weights are quantised (NVFP4 packed, or int8 ConvRot), so the bf16
    // `weight` Parameter the baking path writes to is EMPTY and never read.
    // Adding scale * (x @ A^T) @ B^T to the GEMM's output is the same arithmetic
    // and is the only form that survives quantisation. It also means a LoRA can
    // be attached and detached without touching the shared weights, so the
    // cached module stays reusable across jobs.
    //
    // The turbo LoRAs target exactly qkv_proj / out_proj / fc1 / fc2 on both the
    // 50 DiT blocks and the 2 token-refiner blocks; anything else in the file is
    // counted as unmatched and reported.
    // `adaln_curve_grid` is [G, 2688] silu(t_emb) in the ORIGINAL space, needed
    // ONLY to evaluate a LoRA's adaLN adapters against this pruned checkpoint.
    // Pass an undefined tensor when the file has none; adaLN adapters are then
    // skipped loudly rather than silently dropped. It may be on the host or on
    // `device`: it is put on `device` only when an adaLN adapter takes it, once
    // per stack (every LoRA of a stack passes the same grid; clear_loras drops
    // it, so a new stack uploads its own) -- the card holds it exactly when the
    // plan counts it (E44).
    int apply_lora(const WeightSource& f, float scale, torch::Device device,
                   c10::ScalarType dtype,
                   const torch::Tensor& adaln_curve_grid = {});

    // Drop every attached LoRA. Cheap, and REQUIRED before reusing a cached DiT
    // for a job with a different LoRA stack -- otherwise the deltas accumulate.
    // The VDN default adapter (vdn_loras_) is NOT a stack entry: it is part of
    // the hybrid architecture and is re-attached here after the clear.
    void clear_loras();

    // VDN (h3_vdn.hpp). Set by load_h3_vdn; the adapter records it attached are
    // remembered so clear_loras() can restore them. Raw Linear pointers into
    // blocks_/refiner_, which this module owns for its whole life.
    std::vector<std::pair<nn::Linear*, nn::LinearImpl::LoraRec>> vdn_loras_;
    bool has_vdn() const {
        return !blocks_.empty() && blocks_[0]->attn->vdn;
    }
    // Device bytes of the branch parameters across all blocks (0 without VDN).
    std::size_t vdn_vram_bytes() const {
        std::size_t n = 0;
        for (const auto& b : blocks_) if (b->attn->vdn) n += b->attn->vdn->vram_bytes();
        return n;
    }

    const MinimaxH3Config& config() const { return cfg_; }

    // One denoise step over the packed sequence.
    //   video_latent : [1, 24, T, H, W] fp32, the stream being denoised
    //   audio_latent : [1, 32, 2, Ta]   fp32, ditto
    //   cond_rows    : [Nc, video_patch_dim] fp32 keyframe rows, or undefined
    //   text_states  : [L, hidden] refined text embeds (see refine_text)
    //   rope         : {cos, sin} over the whole pack
    //   sigma_v      : the sampler's VIDEO sigma; audio's is derived here
    // Returns {video_velocity, audio_velocity}, audio already rescaled by
    // d(sigma_a)/d(sigma_v) so ONE integration serves both streams.
    //
    // `audio_kept`: the sound is finished and only the picture is being
    // sampled (the second of two passes). audio_latent is then the CLEAN
    // sound, read at the conditioning timestep as a preserved region is
    // (ComfyUI MiniMaxH3Model._forward with an audio denoise mask of 0), and
    // the returned audio velocity is zero.
    std::pair<torch::Tensor, torch::Tensor>
    forward(const torch::Tensor& video_latent, const torch::Tensor& audio_latent,
            const torch::Tensor& cond_rows, const torch::Tensor& text_states,
            const struct MinimaxH3Pack& pack,
            const std::vector<torch::Tensor>& rope,
            double sigma_v, double shift_v, double shift_a, bool audio_kept = false);

    // Qwen3-VL states [L, text_dim] -> refined [L, hidden].
    torch::Tensor refine_text(const torch::Tensor& text_states);

    // Timestep -> curve row, by interpolation into adaln_t_table.
    torch::Tensor t_embed(const torch::Tensor& t_norm);

    // Schedule mapping, exposed for the sampler.
    //
    // There is deliberately no time_shift_slope companion any more. Scaling the
    // audio velocity by d(sigma_a)/d(sigma_v) was the old way to make one
    // integration serve both streams; it is mathematically equivalent to the
    // carried-variable form now used in forward(), but ill-conditioned at low
    // step counts. Reintroducing it would silently undo that fix.
    static double time_shift_sigma(double sigma, double from_shift, double to_shift);

    // silu(t_emb) grid in the ORIGINAL 2688-dim time-embedding space, [G, 2688].
    // Only loaded when a LoRA carrying adaLN adapters is attached: the pruned
    // checkpoint has no 2688-dim embedder of its own, so this table is the only
    // way to evaluate those adapters. Empty otherwise, and the whole curve-mode
    // path is skipped.
    torch::Tensor adaln_curve_grid_;

    // Streaming source, FALLBACK ONLY: the file's path. stream_host_ is the
    // source; without it a block load re-opens this path for that one block
    // and drops it. Nothing is kept open, and nothing pins the file.
    std::filesystem::path stream_path_;
    std::shared_ptr<const Weights> stream_host_;
    // Cumulative streaming-H2D meter. Atomic because load_block runs on the
    // prefetcher's thread as well as the forward's.
    //
    // COPY SEMANTICS SPELLED OUT: torch::nn::Cloneable assigns the whole impl
    // (`static_cast<Derived&>(*this) = *clone`), and a bare std::atomic member
    // deletes the implicit copy-assign, which would take MinimaxH3DiTImpl's
    // with it. Counters are diagnostics, so a clone simply starts its own
    // tally -- copying the values is fine and reset would be too.
    struct StreamH2D {
        std::atomic<std::uint64_t> blocks{0}, bytes{0}, micros{0};
        StreamH2D() = default;
        StreamH2D(const StreamH2D& o) { *this = o; }
        StreamH2D& operator=(const StreamH2D& o) {
            blocks.store(o.blocks.load(std::memory_order_relaxed), std::memory_order_relaxed);
            bytes .store(o.bytes .load(std::memory_order_relaxed), std::memory_order_relaxed);
            micros.store(o.micros.load(std::memory_order_relaxed), std::memory_order_relaxed);
            return *this;
        }
    };
    StreamH2D stream_h2d_;
    // shared_ptr, not unique_ptr: Cloneable requires the impl to be
    // copy-assignable and a unique_ptr member deletes that outright.
    std::shared_ptr<class StreamedBlockSequence> stream_session_;
    // Where load() put this module, so a streamed block lands in the same place
    // and dtype as a resident one.
    torch::Device   device_{torch::kCPU};
    c10::ScalarType dtype_ = torch::kBFloat16;

    nn::Linear video_patch_proj{nullptr}, audio_patch_proj{nullptr}, condition_proj{nullptr};
    torch::Tensor adaln_t_table;     // [grid, t_dim] fp32
    torch::Tensor rope_inv_freq;     // [16] fp32
    std::vector<H3RefinerBlock> refiner_;
    torch::Tensor refiner_final_norm_w;
    std::vector<H3DiTBlock> blocks_;
    // final layer
    torch::Tensor final_norm_w;
    H3AdalnProj  final_adaln{nullptr};
    nn::Linear   video_out{nullptr}, audio_out{nullptr};

private:
    MinimaxH3Config cfg_;
};
TORCH_MODULE(MinimaxH3DiT);

class ResidentTensors;
// The DiT's resident tensors: ResidentTensors::module, then each adaLN projection's loose LoRA pair (the plan's
// declared layouts and the load's validation walk the same).
void add_h3_dit_resident(ResidentTensors& tensors, const torch::nn::Module& model);

// Packed-sequence geometry for one shape. Built once per job and reused across
// steps: the rope table and modality maps depend only on shape, not timestep.
//
// THE TWO PER-TOKEN MAPS ARE DELIBERATELY SEPARATE. `mod_tag` is which of the
// adaLN projection's three modality slots a row reads, and its values are the
// CHECKPOINT's ordering (video 0 / text 1 / audio 2) — not a local convention,
// because they index a learned dimension. `t_class` is which timestep the row
// runs at, and that cannot be resolved here: the set of distinct timesteps, and
// therefore each one's row in the adaLN table, is a function of sigma and so
// changes every step. Folding them into one index at build time would pin the
// whole job to step 0's schedule.
struct MinimaxH3Pack {
    // Timestep classes. Video and audio run the two shifted schedules; the two
    // conditioning classes pin near t=1 so keyframes are never denoised.
    enum TClass : int64_t { kTVideo = 0, kTAudio = 1, kTVisualCond = 2, kTAudioCond = 3 };
    // Modality slots, in the CHECKPOINT's order.
    enum Tag : int64_t { kTagVideo = 0, kTagText = 1, kTagAudio = 2 };

    // Sizes as Dims: plain numbers in a job, the job's symbols inside a plan trace (plan_dim.hpp).
    plan::Dim text_len   = 0;
    plan::Dim cond_rows  = 0;   // every conditioning row after the text: keyframes, then references
    plan::Dim ref_rows   = 0;   // of those, the ref2va reference rows
    plan::Dim audio_rows = 0;
    plan::Dim video_rows = 0;
    plan::Dim audio_start = 0, video_start = 0, total = 0;
    plan::Dim lat_t = 0, lat_h = 0, lat_w = 0, audio_t = 0;
    bool    has_visual_cond = false;
    bool    has_audio_cond  = false;
    torch::Tensor position_ids;   // [S, 3] fp64 -> rope
    torch::Tensor mod_tag;        // [S] int64, Tag
    torch::Tensor t_class;        // [S] int64, TClass

    // CONTIGUOUS RUNS of uniform (t_class, tag): {start, stop, t_class, tag}.
    //
    // Modulation is applied PER SEGMENT, by broadcasting the 3-4 distinct
    // [hidden] adaLN rows over each run — never by gathering a per-token
    // [S, hidden] tensor. That gather is the obvious-looking implementation and
    // it is ruinous: at 22600 rows it materialises SIX 486 MiB fp32 tensors per
    // block, 50 blocks x 20 steps, which is 12000 half-gigabyte allocations a
    // job and several TB of memory traffic that the broadcast form never moves.
    struct Segment { plan::Dim start, stop; int64_t t_class = 0, tag = 0; };
    std::vector<Segment> segments;

    // `text_tags` is the presentation's per-token modality tag from the text
    // encoder ([L] int64, 1 for prose and 0 for the vision block INCLUDING its
    // flanking start/end tokens). Undefined means all-prose. Passing it is not
    // optional for fl2va: an image's pad tokens modulated as text produce a
    // clip that ignores the keyframe rather than failing.
    //
    // `keyframe_frames` holds each keyframe's PIXEL frame index; only 0 (first)
    // and frame_count-1 (last) are representable, which is the model's own
    // restriction rather than ours.
    //
    // `ref_grids` holds the latent (h, w) of each ref2va reference picture, in
    // prompt order. A reference is one block of video-embedded rows on its OWN
    // spatial grid, packed between the text and the targets; each takes one
    // unit of the time axis, so the target timeline starts that much later
    // (ComfyUI PackedLayout, the `refs` branch).
    //
    // `text_run_ends`: the end of each run of the text span (the runs `text_tags` makes), for a plan trace
    // that declares each run's length as a symbol; empty: the runs' own positions. On a Meta device the
    // per-row tensors (positions, tags, classes) are made empty at the pack's sizes: a plan has no contents.
    static MinimaxH3Pack build(const MinimaxH3Config& cfg,
                               const torch::Tensor& text_tags, plan::Dim text_len,
                               plan::Dim lat_t, plan::Dim lat_h, plan::Dim lat_w,
                               plan::Dim audio_t,
                               const std::vector<int64_t>& keyframe_frames,
                               int64_t frame_count, torch::Device device,
                               const std::vector<std::array<plan::Dim, 2>>& ref_grids = {},
                               const std::vector<plan::Dim>& text_run_ends = {});
    // The runs of the text span `text_tags` makes, {end, tag} each, as build() finds them.
    static std::vector<std::array<int64_t, 2>> text_runs(const torch::Tensor& text_tags, int64_t text_len);
};

// Latent <-> packed-row conversions. Public because the pipeline patchifies the
// keyframe conditioning latents with the same routine the forward uses on the
// denoised stream — two spellings of this would drift.
torch::Tensor minimax_h3_patchify_video(const torch::Tensor& latent,
                                        const MinimaxH3Config& cfg);
torch::Tensor minimax_h3_unpatchify_video(const torch::Tensor& rows,
                                          const plan::Dim& t, const plan::Dim& h, const plan::Dim& w,
                                          const MinimaxH3Config& cfg);
torch::Tensor minimax_h3_pack_audio(const torch::Tensor& latent);
torch::Tensor minimax_h3_unpack_audio(const torch::Tensor& rows);

// Rope tables from position ids, matching model.rope_freqs: [S,3] -> [S,96].
// The adaLN curve an adaLN LoRA is evaluated on (silu of the time embedding at the
// adaln_t_table grid), rebuilt from the checkpoint's own compression when it
// carries one (adaln_mean + adaln_t_table x adaln_basis: 10Eros-Max does, and its
// curve is not the stock model's); undefined when it does not, and the stock
// grid file is used.
torch::Tensor minimax_h3_curve_grid_from_dit(const WeightSource& f);

std::vector<torch::Tensor> minimax_h3_rope(const torch::Tensor& position_ids,
                                           const torch::Tensor& inv_freq,
                                           torch::Device dev, c10::ScalarType dt);

}  // namespace foxburrow
