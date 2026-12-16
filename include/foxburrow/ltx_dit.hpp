#pragma once

#include "foxburrow/weight_source.hpp"
#include "foxburrow/weights.hpp"
#include "foxburrow/content_key.hpp"
#include <atomic>
#include <shared_mutex>

// LtxDiT — the LTX-2.3 22B video transformer.
//
// Reference: ~/dev/comfyui-ref/comfy/ldm/lightricks/model.py. Config verified
// against ltx-2.3-22b-distilled-1.1_transformer_only_fp8_scaled.safetensors:
//
//   48 transformer_blocks, dim 4096, 32 heads (head_dim 128), ff inner 16384
//   patchify_proj [4096,128]  <- consumes the TAE's 128-channel latent
//   proj_out      [128,4096]
//   per-block scale_shift_table [9,4096] and prompt_scale_shift_table [2,4096]
//
// The checkpoint also carries a full AUDIO branch (audio_* blocks at dim 2048,
// av_ca_{a2v,v2a} gates, audio/video_embeddings_connector). Video-only
// generation does not touch it, so those tensors are loaded-and-ignored rather
// than modelled — the alternative is porting a second transformer for output we
// discard.
//
// TWO THINGS THAT LOOK STANDARD AND ARE NOT:
//
// 1. FeedForward. LTX defines its OWN (model.py:311) which IGNORES the `glu`
//    flag it is passed and always uses GELU_approx(dim, inner) — a `.proj` that
//    does NOT chunk. ComfyUI's shared GEGLU FeedForward would require a
//    [32768,4096] projection; this checkpoint has [16384,4096]. Building the
//    shared one here yields a silently wrong FF, not a load error.
//
// 2. cross_attention_adaln is ON (that is what the 9-row scale_shift_table and
//    the prompt table mean). The cross-attention modulates BOTH the query side
//    and the key/value side, rather than being an unmodulated attn2.
//
// Attention applies PER-HEAD GATING: gates = 2*sigmoid(to_gate_logits(x)), zero
// init being identity, applied to the attention output before to_out.

#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/safetensors.hpp"

#include <torch/torch.h>

#include <filesystem>

#include <cmath>
#include <memory>
#include <cstdint>
#include <utility>
#include <string>
#include <vector>

namespace foxburrow {

class CudaGraphSession;

// Audio latent geometry, read from the dev checkpoint's own audio_vae config:
//   sampling_rate 16000, stft hop_length 160, mel_bins 64, z_channels 8,
//   LATENT_DOWNSAMPLE_FACTOR 4
// so latents_per_second = 16000/160/4 = 25, frequency bins = 64/4 = 16, and a
// token carries z_channels * bins = 128 features — which is exactly what
// audio_patchify_proj [2048,128] consumes.
struct LtxAudioGeom {
    static constexpr double kLatentsPerSecond = 25.0;
    static constexpr int64_t kZChannels = 8;
    static constexpr int64_t kFreqBins  = 16;
    static constexpr int64_t kFeatures  = kZChannels * kFreqBins;   // 128
    static int64_t num_latents(int frames, double fps) {
        return static_cast<int64_t>(
            std::ceil((static_cast<double>(frames) / fps) * kLatentsPerSecond));
    }
};

struct LtxDiTConfig {
    int64_t dim         = 4096;
    int64_t ff_inner    = 16384;   // dim * 4
    int     num_layers  = 48;
    int     num_heads   = 32;      // head_dim = 128
    int64_t latent_dim  = 128;     // the TAE's channel count
    int64_t text_dim    = 4096;    // context width after the text projection
    double  eps         = 1e-6;
    int64_t audio_dim      = 2048; // audio branch width
    int64_t audio_ff_inner = 8192;
    int     audio_heads    = 32;   // head_dim 64
    // Run the audio branch. NOT optional decoration: audio_to_video_attn adds a
    // residual into the video stream in EVERY block, keyed on frame time with
    // no spatial component — a per-frame temporal anchor. Ablating it leaves a
    // static background intact while temporally-varying content loses
    // coherence, worse the longer the clip. Every shipped LTX-2.3 workflow runs
    // audio even for purely visual output.
    bool    audio_branch   = true;
    int     conn_layers    = 8;    // video_embeddings_connector depth
    int64_t conn_registers = 128;  // learnable_registers rows
    // Stream blocks from host RAM instead of holding all 48 resident. The fp8
    // checkpoint is 25.2 GiB against a 16.3 GiB card, so this is not an
    // optimisation — nothing runs without it.
    bool    stream_blocks = true;
    // Lookahead for block streaming: 0 = off (pull block i, forward, drop),
    // N > 0 = keep N blocks in flight on a copy stream while the compute stream
    // forwards the current one. Overridable at runtime with
    // the [ltx] prefetch_depth INI key (env overrides abort the daemon).
    //
    // MEASURED at 960x544x73 on a 5080, AV branch live (23.5 GiB of weights
    // move every denoise step, so this path is dominated by H2D):
    //     pageable copies, sequential      6.84 s/step
    //     pinned copies,   sequential      3.28 s/step
    //     pinned copies,   depth 2         2.02 s/step
    // Prefetch is worth 1.6x, but ONLY on top of pinned staging: a copy out of
    // pageable host memory is synchronous whatever non_blocking says, so with
    // pageable sources the copy stream cannot run ahead and lookahead just adds
    // residency (it measured SLOWER that way). The two changes are a pair.
    //
    // Costs depth x ~490 MiB of extra VRAM; the auto-tuner caps depth by free
    // VRAM, which is why asking for 4 still lands on 2 on a 16 GiB card.
    int     prefetch_depth = 2;
    int     stream_depth  = 2;
};

// q/k RMS norm with a learned gain, then per-head gated attention.
struct LtxAttentionImpl : torch::nn::Cloneable<LtxAttentionImpl> {
    LtxAttentionImpl(int64_t dim, int num_heads, double eps, int64_t ctx_dim);
    void reset() override;
    // `pe` is the {cos, sin} rotary pair, empty for cross-attention.
    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& context,
                          const std::vector<torch::Tensor>& pe);

    // Cross-modal attention: q and k carry DIFFERENT rotaries (the video side is
    // a 3D grid, the audio side a 1D time axis), so they cannot share `pe`.
    torch::Tensor forward_cross(const torch::Tensor& x, const torch::Tensor& context,
                                const std::vector<torch::Tensor>& q_pe,
                                const std::vector<torch::Tensor>& k_pe);

    nn::Linear to_q{nullptr}, to_k{nullptr}, to_v{nullptr}, to_out0{nullptr};
    nn::Linear to_gate_logits{nullptr};
    torch::Tensor q_norm_w, k_norm_w;
    int64_t dim_, ctx_dim_;
    int     heads_;
    double  eps_;
};
TORCH_MODULE(LtxAttention);

struct LtxBlockImpl : torch::nn::Cloneable<LtxBlockImpl> {
    LtxBlockImpl(const LtxDiTConfig& cfg);
    void reset() override;
    // ts        [B, Tt, 9*dim] adaLN parameters for this block's token stream
    // prompt_ts [B, 1, 2*dim]  the global prompt modulation (see the header note)
    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& context,
                          const torch::Tensor& ts, const torch::Tensor& prompt_ts,
                          const std::vector<torch::Tensor>& pe,
                          int64_t cond_tokens);

    // Joint audio+video step. Returns {vx, ax}. `av` carries the cross-modal
    // adaLN vectors and rotaries.
    struct AVArgs {
        torch::Tensor a_ts, a_prompt_ts;        // audio adaLN
        torch::Tensor v_cross_ss, a_cross_ss;   // av_ca scale/shift adaLN
        torch::Tensor v_cross_gate, a_cross_gate;
        std::vector<torch::Tensor> a_pe;        // audio self-attn rotary
        std::vector<torch::Tensor> v_cross_pe, a_cross_pe;
    };
    std::pair<torch::Tensor, torch::Tensor>
    forward_av(const torch::Tensor& vx, const torch::Tensor& ax,
               const torch::Tensor& v_context, const torch::Tensor& a_context,
               const torch::Tensor& ts, const torch::Tensor& prompt_ts,
               const std::vector<torch::Tensor>& pe, const AVArgs& av,
               int64_t cond_tokens);

    LtxAttention attn1{nullptr}, attn2{nullptr};
    nn::Linear   ff_in{nullptr}, ff_out{nullptr};
    torch::Tensor scale_shift_table;          // [9, dim]
    torch::Tensor prompt_scale_shift_table;   // [2, dim]

    // ---- audio branch ----
    LtxAttention audio_attn1{nullptr}, audio_attn2{nullptr};
    nn::Linear   audio_ff_in{nullptr}, audio_ff_out{nullptr};
    torch::Tensor audio_scale_shift_table;          // [9, 2048]
    torch::Tensor audio_prompt_scale_shift_table;   // [2, 2048]
    // a2v: video queries attend to audio (to_q is [2048,4096], to_out
    // [4096,2048]); v2a is the mirror.
    LtxAttention a2v_attn{nullptr}, v2a_attn{nullptr};
    torch::Tensor sst_a2v_ca_video;   // [5, 4096] rows 0-1 scale/shift, row 4 gate
    torch::Tensor sst_a2v_ca_audio;   // [5, 2048]
    LtxDiTConfig cfg_;
    // (cond_tokens_ DELETED — it is a PER-CALL argument now, not module state.
    //  Stashing it here made the block un-shareable: two lanes denoising from
    //  one DiT copy would overwrite each other's value between enqueue and use.
    //  Passing it makes the forward a pure function of its arguments and the
    //  read-only weights, which is what lets N lanes denoise concurrently.)
};
TORCH_MODULE(LtxBlock);

// One `video_embeddings_connector.transformer_1d_blocks.N` block: a plain
// pre-norm self-attention + feed-forward pair with NO adaLN (it sees no
// timestep) but WITH the same per-head gating as the main blocks.
struct LtxConnBlockImpl : torch::nn::Cloneable<LtxConnBlockImpl> {
    LtxConnBlockImpl(const LtxDiTConfig& cfg, int64_t dim = 0, int64_t ff = 0,
                     int heads = 0);
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x, const std::vector<torch::Tensor>& pe);

    LtxAttention attn1{nullptr};
    nn::Linear   ff_in{nullptr}, ff_out{nullptr};
    LtxDiTConfig cfg_;
    int64_t dim_ = 0, ff_ = 0;
    int     heads_ = 0;
};
TORCH_MODULE(LtxConnBlock);

// video_embeddings_connector: the 8-block stack the text conditioning passes
// through before the DiT ever sees it. The DiT cross-attends to THIS, not to
// the raw text projection.
//
// It lives in the DiT's checkpoint but is a SEPARATE module here, deliberately.
// It runs exactly once per generation, before the first denoise step, and it is
// ~1.9 GiB — holding it resident through 8 sampling steps is what pushes a 5080
// past 15.47 GiB. Loading it with the text stage and dropping it before the DiT
// loads keeps the peak where the DiT alone puts it.
class LtxConnectorImpl : public torch::nn::Module {
public:
    // `dim` selects the video (4096) or audio (2048) connector; they are the
    // same architecture at different widths.
    explicit LtxConnectorImpl(const LtxDiTConfig& cfg = {}, int64_t dim = 0,
                              bool audio = false);

    // [B, T, dim] -> [B, max(T, 1024), dim]
    torch::Tensor forward(const torch::Tensor& context);
    // Joint audio+video forward. `ax` is [B, La, 128] patchified audio latent
    // and `a_context` the 2048-wide audio text context. Returns {v_out, a_out}
    // in latent space. Audio is discarded by the caller, but running it is what
    // gives the video stream its per-frame temporal anchor via a2v.
    std::pair<torch::Tensor, torch::Tensor>
    forward_av(const torch::Tensor& x, const torch::Tensor& ax,
               const torch::Tensor& v_context, const torch::Tensor& a_context,
               double sigma, const torch::Tensor& pos, double frame_rate,
               int64_t cond_tokens = 0, double cond_sigma = 0.0);

    // Cold-path loader (the connector has a builder, so restores never run
    // this): reads the transient file the pipeline opened for this call.
    void load(const WeightSource& f, torch::Device device, c10::ScalarType dtype);

    // Per-block load/free, used by the streaming forward. `f` may be null:
    // with a host master installed (set_stream_host) the block is read from
    // RAM and no file is touched; without one the caller opens the file for
    // this block and passes it in.
    void load_block(SafetensorsFile* f, int idx, torch::Device device,
                    c10::ScalarType dtype);
    void free_block(int idx);

    // Single-block entry point, for the numerical diff against ComfyUI.
    torch::Tensor block0_forward(const torch::Tensor& x, const torch::Tensor& ctx,
                                 const torch::Tensor& ts, const torch::Tensor& pts,
                                 const std::vector<torch::Tensor>& pe);

private:
    LtxDiTConfig cfg_;
    int64_t dim_ = 0;
    bool    audio_ = false;
    std::vector<LtxConnBlock> blocks_;
    torch::Tensor learnable_registers;   // [128, dim]
};
TORCH_MODULE(LtxConnector);

class LtxDiTImpl : public torch::nn::Module {
public:
    // Out-of-line: prefetcher_ is a unique_ptr to an incomplete type here.
    ~LtxDiTImpl();
    explicit LtxDiTImpl(const LtxDiTConfig& cfg = {});

    // x       [B, L, 128]  patchified latent tokens
    // context [B, Tc, 4096] projected text embeddings
    // sigma   scalar timestep in [0,1]
    // pos     [3, L] integer (t,h,w) grid positions for RoPE
    // Returns [B, L, 128].
    // `frame_rate` is real conditioning: the temporal rotary axis is measured
    // in SECONDS, so the same latent at 15 vs 25 fps is a different input.
    // `cond_tokens` is the count of LEADING tokens held at timestep 0 — the I2V
    // guide frame. LTX conditions by MASKING THE TIMESTEP, not by overwriting
    // latents alone: the guide tokens must be told they are clean, or the model
    // predicts a large velocity to remove noise that is not there and drags the
    // whole clip with it.
    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& context,
                          double sigma, const torch::Tensor& pos, double frame_rate = 25.0,
                          int64_t cond_tokens = 0, double cond_sigma = 0.0);

    // Joint audio+video forward. `ax` is [B, La, 128] patchified audio latent
    // and `a_context` the 2048-wide audio text context. Returns {v_out, a_out}
    // in latent space. Audio is discarded by the caller, but running it is what
    // gives the video stream its per-frame temporal anchor via a2v.
    std::pair<torch::Tensor, torch::Tensor>
    forward_av(const torch::Tensor& x, const torch::Tensor& ax,
               const torch::Tensor& v_context, const torch::Tensor& a_context,
               double sigma, const torch::Tensor& pos, double frame_rate,
               int64_t cond_tokens = 0, double cond_sigma = 0.0,
               // When defined, a [2] f32 GPU tensor {cond_sigma*1000, sigma*1000}
               // is read INSTEAD of materialising the timesteps from the scalar
               // args — the one op that made the forward un-capturable. Set only
               // by the CUDA-graph path; empty everywhere else (eager).
               const torch::Tensor& sigma_override = {});

    // CUDA-graph-accelerated wrapper around forward_av for the RESIDENT path.
    // Captures the 48-block loop once (per input shape) and replays it each
    // sampler step, collapsing thousands of per-step kernel launches into one
    // replay. Both video and audio outputs are checked against the eager run.
    // Native capture or verification errors fail their attempt; ordinary
    // contention keeps the eager result and retries the warmed session later.
    // Streaming and [ltx] cuda_graph=false select eager execution directly.
    std::pair<torch::Tensor, torch::Tensor>
    forward_av_graphed(const torch::Tensor& x, const torch::Tensor& ax,
                       const torch::Tensor& v_context, const torch::Tensor& a_context,
                       double sigma, const torch::Tensor& pos, double frame_rate,
                       int64_t cond_tokens, double cond_sigma);

    // Resident (non-block) parameters from `f` -- the file on the cold load,
    // the host master on every re-materialise (same code either way). `path`
    // is remembered as the streaming FALLBACK only; with the master installed
    // (set_stream_host) no per-block fetch opens a file.
    void load(const WeightSource& f, const std::filesystem::path& path,
              torch::Device device, c10::ScalarType dtype);

    // Per-block load/free, used by the streaming forward.
    // Block streaming with lookahead: issue_prefetch_ queues a block's H2D on the
    // copy stream, prime_prefetch_ fills the pipeline before the forward loop.
    void issue_prefetch_(int idx);
    int  prime_prefetch_();
    std::unique_ptr<class BlockPrefetcher> prefetcher_;

    void load_block(SafetensorsFile* f, int idx, torch::Device device,
                    c10::ScalarType dtype);
    void free_block(int idx);
    // Streaming step without the prefetcher: master path reads RAM; fallback
    // opens stream_path_ for this block, loads, drops.
    void load_block_streamed_(int idx);

    // Single-block entry point, for the numerical diff against ComfyUI.
    torch::Tensor block0_forward(const torch::Tensor& x, const torch::Tensor& ctx,
                                 const torch::Tensor& ts, const torch::Tensor& pts,
                                 const std::vector<torch::Tensor>& pe);

    // Attach a LoRA. Returns the number of linears that matched.
    //
    // AT-OUTPUT, always: almost every linear here holds an fp8 weight and the
    // native GEMM never reads the bf16 `weight` slot, so baking a delta into
    // that slot silently does nothing. The equivalent
    // `out += scale * (x @ A.T) @ B.T` runs on top of the fp8 GEMM instead.
    torch::Tensor block0_forward_cond(const torch::Tensor& x, const torch::Tensor& ctx,
                                      const torch::Tensor& ts, const torch::Tensor& pts,
                                      const std::vector<torch::Tensor>& pe, int64_t cond_tokens);

    int apply_lora(const WeightSource& f, float scale, torch::Device device,
                   c10::ScalarType dtype);

    const LtxDiTConfig& config() const { return cfg_; }
    const std::string& graph_geometry_signature() const { return graph_geometry_signature_; }
    void begin_graph_stage(std::weak_ptr<LtxDiTImpl> owner,
                           std::shared_ptr<std::shared_mutex> mutex,
                           const ContentKey& weights, int device);
    void publish_graph_residency();
    void end_graph_stage() noexcept;


    // Derive the architecture from the checkpoint (dim/layers/heads/latent),
    // mirroring wan_dit_config_from — a new LTX revision should load without a
    // new code path just to be read.
    static LtxDiTConfig config_from(const WeightSource& f);
    static LtxDiTConfig config_from(const SafetensorsFile& f) {
        return config_from(WeightSource(const_cast<SafetensorsFile&>(f)));
    }

private:
    LtxDiTConfig cfg_;
    nn::Linear patchify_proj{nullptr}, proj_out{nullptr};
    // adaln_single: timestep_embedder.linear_1/linear_2 then a SiLU + linear that
    // widens to the per-block modulation vector.
    nn::Linear ts_lin1{nullptr}, ts_lin2{nullptr}, adaln_lin{nullptr};
    // ---- audio branch, DiT level ----
    nn::Linear a_patchify{nullptr}, a_proj_out{nullptr};
    nn::Linear a_ts1{nullptr}, a_ts2{nullptr}, a_adaln{nullptr};
    nn::Linear a_pts1{nullptr}, a_pts2{nullptr}, a_prompt_adaln{nullptr};
    // av_ca modulation: separate adaLN stacks for the scale/shift and the gate,
    // on each side.
    nn::Linear avv_ss1{nullptr}, avv_ss2{nullptr}, avv_ss{nullptr};
    nn::Linear ava_ss1{nullptr}, ava_ss2{nullptr}, ava_ss{nullptr};
    nn::Linear a2vg1{nullptr}, a2vg2{nullptr}, a2vg{nullptr};
    nn::Linear v2ag1{nullptr}, v2ag2{nullptr}, v2ag{nullptr};
    torch::Tensor audio_scale_shift_table;   // [2, 2048] final audio modulation
    // The prompt stream has its OWN adaLN module (prompt_adaln_single, a
    // [2*dim, dim] projection), not a slice of the main one — confirmed by the
    // checkpoint carrying a separate timestep_embedder for it.
    nn::Linear pts_lin1{nullptr}, pts_lin2{nullptr}, prompt_adaln_lin{nullptr};
    torch::Tensor scale_shift_table;   // [2, dim] final output modulation
    std::vector<LtxBlock> blocks_;

    // (frame_rate_ DELETED — a PER-CALL argument now, threaded into build_rope.
    //  As a member it made the DiT un-shareable: two lanes denoising from one
    //  copy would overwrite each other's fps between enqueue and use, silently
    //  giving one job the other's RoPE time base.)

    // ---- CUDA-graph capture state for forward_av_graphed (opt-in, self-verifying) ----
    std::string graph_geometry_signature_;
    ContentKey graph_weights_key_;
    std::weak_ptr<LtxDiTImpl> graph_owner_;
    std::shared_ptr<std::shared_mutex> graph_mutex_;
    std::atomic<bool> graph_in_use_{false};
    std::shared_ptr<std::atomic<bool>> graph_publication_live_;
    std::uint64_t graph_token_ = 0;
    int graph_device_ = -1;
    std::unique_ptr<CudaGraphSession> graph_;
    bool graph_ready_    = false;        // captured AND verified against eager
    std::vector<int64_t> graph_x_shape_; // shape the graph was captured for (re-capture on change)
    std::vector<int64_t> graph_ax_shape_;
    std::vector<int64_t> graph_ctx_shape_;   // text-context / RoPE shapes are ALSO part of the
    std::vector<int64_t> graph_actx_shape_;  // capture identity — a same-x-shape job with a different
    std::vector<int64_t> graph_pos_shape_;   // prompt length must recapture, not silently replay.
    // SCALARS ARE PART OF THE IDENTITY TOO, and these two were missing.
    //
    // The replay refreshes TENSORS (x, ax, ctx, actx, pos, sigma) but a graph
    // bakes in every non-tensor value the capture saw. Both of these drive real
    // computation:
    //
    //   frame_rate  -> frame_rate_, then ltx_fractional_coords(pos, frame_rate)
    //                  — the RoPE TIME BASE. Two jobs with identical latent and
    //                  prompt shapes but different fps replayed each other's
    //                  temporal coordinates.
    //   cond_tokens -> `const bool i2v = cond_tokens > 0`, b->cond_tokens_ on
    //                  every block, and the split at
    //                  `if (cond_tokens > 0 && cond_tokens < xn.size(1))`
    //                  — i.e. WHICH tokens are guide-conditioned. A t2v job
    //                  (0) and an i2v job (n_base) at the same resolution have
    //                  identical shapes and silently shared one graph.
    //
    // Neither can be refreshed like a buffer: they are compiled into the
    // captured kernels and control flow. So they must force a RE-CAPTURE.
    double  graph_frame_rate_  = 0.0;
    int64_t graph_cond_tokens_ = -1;
    // Retain the stream through static-I/O frees even if capture failed before
    // outputs were published and the session already released its pool.
    std::shared_ptr<void> graph_stream_owner_;
    torch::Tensor g_x_, g_ax_, g_sig_;   // static graph INPUTS — overwritten in-place before each replay
    // The conditioning is captured BY POINTER into the graph, so it must live in
    // persistent buffers we own and refresh before every replay. Binding the caller's
    // transient tensors meant every replay re-read the CAPTURING job's context/RoPE
    // (silent wrong output for later jobs, and a use-after-free once that memory was
    // released) — the replay only ever refreshed x/ax/sigma.
    torch::Tensor g_ctx_, g_actx_, g_pos_;
    torch::Tensor g_v_out_, g_a_out_;    // captured graph OUTPUTS — read (and copied out) after each replay
    void record_graph_io_use_();
    void clear_graph_storage_();
    enum class GraphCaptureResult { Deferred, Ready };
    // Retain warmup and static storage across temporary capture contention.
    GraphCaptureResult ltx_graph_try_capture_(const torch::Tensor& x, const torch::Tensor& ax,
                                const torch::Tensor& v_context, const torch::Tensor& a_context,
                                double sigma, const torch::Tensor& pos, double frame_rate,
                                int64_t cond_tokens, double cond_sigma,
                                const std::pair<torch::Tensor, torch::Tensor>& eager_ref);

    // Streaming source, FALLBACK ONLY: the file's path. The host master
    // (stream_host_) is the source; when it is absent a block load re-opens
    // this path, reads its block, and drops the file. Nothing stays open.
    std::filesystem::path stream_path_;
    // HOST MASTER for the streamed blocks, at FILE dtype (packed NVFP4 stays
    // u8). When set, load_block reads RAM and never touches the mmap -- the DiT
    // is the largest model in the fleet and was re-reading it from DISK on every
    // load, which is the churn the host tier exists to remove.
    // OWNING. Held for the life of this module because load_block dereferences
    // it per block per step; as a raw pointer the pool could erase the master
    // out from under a running sample (see ComponentModel::LoadFn).
    std::shared_ptr<const Weights> stream_host_;
public:
    void set_stream_host(std::shared_ptr<const Weights> w) { stream_host_ = std::move(w); }
private:
    torch::Device    stream_device_{torch::kCPU};
    c10::ScalarType  stream_dtype_ = torch::kBFloat16;

    std::vector<torch::Tensor> build_rope(const torch::Tensor& pos, torch::Device dev,
                                          c10::ScalarType dt, double frame_rate);
};
TORCH_MODULE(LtxDiT);
ContentKey ltx_graph_content_key(const ContentKey& weights, const std::string& geometry);
// The same from the capture layout's hash (payload_hash_of(geometry)): what a cached plan carries.
ContentKey ltx_graph_content_key(const ContentKey& weights, const ComponentPayloadHash& geometry);


inline int ltx_apply_lora(LtxDiTImpl& dit, const WeightSource& f, float scale,
                          torch::Device device, c10::ScalarType dtype) {
    return dit.apply_lora(f, scale, device, dtype);
}


}  // namespace foxburrow
