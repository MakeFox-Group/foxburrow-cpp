#pragma once

// VDN — Video DeltaNet hybrid attention for the MiniMax-H3 DiT.
//
// Reference: OpenVDN/vdn-minimax-h3 (weights: HF OpenVDN/vdn-minimax-h3,
// stage-b-step-2000 = the 50-step model). Read off the Python source, not the
// paper: src/models/hybrid_attention.py, linear_attention/{branch,scan,
// delta_rule,features,layers}.py, softmax_attention/{window,flex_attention}.py.
//
// WHAT IT CHANGES. H3's attention is ONE unmasked softmax over the packed
// stream [text | cond | audio | video], quadratic in the token count, and for
// clips past ~8 s it is most of a denoise step. VDN splits it into two branches
// per DiT block, both reading the SAME q/k/v projections:
//
//   softmax branch   the original attention, but (video, video) pairs are kept
//                    only inside a per-frame WINDOW (chunk-aligned: frame t sees
//                    the 5-frame chunks c-1..c+1, c = t/5); every pair involving
//                    a non-video row (text, cond, audio) stays dense in both
//                    directions, and frames 0 and F-1 ("anchors") are dense as
//                    both queries and keys. Its output is scaled by a learned
//                    per-(token, head) gate (init 0.99) before to_out.
//
//   linear branch    a bidirectional frame-wise delta-rule recurrence over the
//                    raw (pre-QK-norm, pre-RoPE) q/k/v of the video rows, which
//                    summarises everything OUTSIDE the window for every query
//                    token: per-frame statistics A = k^T diag(beta) k and
//                    B = v^T diag(beta) k, an exact (I + A)^-1 transition
//                    ("vdn_solve"), forward and reverse scans seeded with half
//                    the prompt's own state, a boundary gather decayed through
//                    the window by the per-frame alpha, a q readout, RMSNorm,
//                    an output gate, and its own to_out_linear added into the
//                    video rows. Frames 0 and F-1 are excluded (the softmax side
//                    is exact there), so the two branches partition the keys.
//
// Cost: the softmax branch's key count per video query stops growing with clip
// length (3 chunks + anchors + globals); the linear branch is linear in frames.
// Memory: ~80 MiB of new bf16 parameters per block, 4.3 GB for 50 blocks.
//
// The released checkpoint also carries a rank-64 LoRA on to_q/to_k/to_v/to_out
// of every DiT block and both token-refiner blocks (alpha 64, i.e. scale 1).
// It is part of the model, not an optional style: the branch was trained with
// the adapted projections. It is attached as at-output LoRA records on the
// fused qkv_proj (row-sliced per projection) and out_proj, and it survives
// clear_loras() — a user LoRA stack change must not detach the architecture.
//
// INI: [minimax_h3] vdn = true|false (default false), vdn_dir = path relative
// to <models>/minimax_h3/ holding linear_branch/ and adapters/default/.
//
// Precision follows the reference exactly where it matters: A, the Cholesky,
// the scan states and alpha are fp32; features, B's operands, the readout and
// the softmax branch are the activation dtype (bf16).

#include "foxburrow/plan_dim.hpp"

#include <torch/torch.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace foxburrow {

class ModelSource;

// Pack geometry the attention layer cannot see on its own. Set by the H3
// pipeline for the duration of one denoise (H3VdnScope); consulted by every
// block's attention. `enabled` false = the ordinary dense path, even when the
// branch weights are loaded.
// The row counts are Dims (plain in a job, a plan trace's formulas of its symbols: design B11); the frame
// count is a plain number, its per-frame windows the loops' structure (a plan pins it by a guard).
struct H3VdnCtx {
    bool      enabled          = false;
    plan::Dim text_len         = 0;   // prompt rows [0, text_len): the linear branch's text state
    plan::Dim video_start      = 0;   // first target-video row in the pack
    int64_t   num_frames       = 0;   // F: latent frames
    plan::Dim tokens_per_frame = 0;   // L: patched tokens per frame (h-major, w-minor)
    plan::Dim grid_h           = 0;   // patched frame grid, grid_h * grid_w == L
    plan::Dim grid_w           = 0;
    int     chunk            = 5;   // softmax window: chunk-aligned, K frames per chunk
    int     radius           = 1;   // chunks each side of the query's own chunk
    // Every row outside [video_start, video_start + F*L) is a GLOBAL row: dense
    // in both directions. In our pack those are text, keyframe-conditioning and
    // audio, all before video_start.
    plan::Dim video_end() const { return video_start + tokens_per_frame * num_frames; }

    // Section profiling ([minimax_h3] attn_profile). When on, the branch
    // synchronises the device around each section and accumulates wall time
    // here across every block and step; the pipeline logs the totals once per
    // denoise. Synchronising distorts absolute time (no overlap), so read the
    // numbers as attribution, not as a speed measurement.
    bool   profile = false;
    enum Section : int { kWindow = 0, kGate, kConvSp, kConvTm, kFeatures, kStats, kFactor, kScan,
                         kGather, kReadout, kOutLinear,
                         // window_softmax sub-sections (also counted in kWindow)
                         kWinDense, kWinGlobal, kWinBatchPrep, kWinBatchAttn, kWinMerge, kWinEdge,
                         kSections };
    mutable double section_ms[kSections] = {};
    static const char* section_name(int s) {
        static const char* n[kSections] = {"window_softmax", "softmax_gate", "conv_spatial",
                                           "conv_temporal", "features", "frame_stats",
                                           "factor(chol)", "scans", "gather",
                                           "readout+norm+gate", "to_out_linear",
                                           " win:dense_rows", " win:global_pass", " win:batch_prep",
                                           " win:batch_attn", " win:merge", " win:edge_chunks"};
        return (s >= 0 && s < kSections) ? n[s] : "?";
    }
};

H3VdnCtx* current_h3_vdn();
void      set_current_h3_vdn(H3VdnCtx* c);

class H3VdnScope {
public:
    explicit H3VdnScope(H3VdnCtx* c) : prev_(current_h3_vdn()) { set_current_h3_vdn(c); }
    ~H3VdnScope() { set_current_h3_vdn(prev_); }
    H3VdnScope(const H3VdnScope&) = delete;
    H3VdnScope& operator=(const H3VdnScope&) = delete;
private:
    H3VdnCtx* prev_;
};

struct MinimaxH3Pack;
struct MinimaxH3Config;
// The VDN geometry of a pack: the run's, or a plan trace's at its symbols (the planner and the pipeline
// share it). `equipped`: the DiT carries the branch weights; it runs from `min_frames` latent frames.
H3VdnCtx h3_vdn_context(const MinimaxH3Pack& pack, const MinimaxH3Config& config, bool equipped, int min_frames);

// Per-frame inclusive softmax window [lo, hi] over frame indices, UNCLAMPED,
// exactly window_bounds() in the reference. chunk <= 0 is the centred frame
// window |t_q - t_k| <= radius; chunk K is the chunk-aligned window.
std::vector<std::pair<int64_t, int64_t>>
h3_vdn_window_bounds(int64_t num_frames, int radius, int chunk);

// The per-block VDN parameters and the hybrid forward. One instance per DiT
// block, owned by that block's H3Attention (registered as submodule "vdn").
struct H3VdnBranchImpl : torch::nn::Module {
    H3VdnBranchImpl(int64_t hidden, int num_heads, int64_t head_dim);
    void reset() {}

    // The hybrid attention core. Inputs are [S, H, d] (S = packed rows):
    //   q, k   after QK-RMSNorm and RoPE — the softmax branch's operands
    //   v      the value projection (no norm, no rope)
    //   q_raw, k_raw, v_raw  the SAME projections BEFORE norm/rope — the linear
    //          branch's operands (it applies its own SiLU/L2-norm features)
    //   x      the block's normalised+modulated input [S, hidden] — the gates,
    //          beta and alpha read it
    // Returns:
    //   .softmax_flat  [S, H*d] gated softmax output, ready for out_proj
    //   .linear_rows   [rows, hidden] = to_out_linear(readout) for the INNER
    //                  video rows [linear_row0, linear_row0 + rows), or
    //                  undefined when the linear branch was inactive (a window
    //                  that already covers every frame, or F <= 2)
    struct Out {
        torch::Tensor softmax_flat;
        torch::Tensor linear_rows;
        plan::Dim     linear_row0 = 0;
    };
    Out forward(const torch::Tensor& x,
                const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                const torch::Tensor& q_raw, const torch::Tensor& k_raw,
                const torch::Tensor& v_raw, const H3VdnCtx& ctx);

    // Parameters, named as the checkpoint names them under
    // transformer_blocks.N.attn. (see load_h3_vdn_branch).
    torch::Tensor softmax_gate_w, softmax_gate_b;          // [H, hidden], [H]
    torch::Tensor to_out_linear_w;                         // [hidden, H*d] bf16 (unused when fp8 set)
    // The same weight as E4M3 + per-tensor fp32 scale, quantised at load on
    // cards with fp8 tensor cores (the reference's fp8 recipe quantises this
    // projection too). Halves the branch's largest GEMM and its 77 MiB/block.
    torch::Tensor to_out_linear_fp8, to_out_linear_scale;
    torch::Tensor alpha_down_w, alpha_up_w;                // [d, hidden], [H*d, d]
    torch::Tensor alpha_A_log, alpha_dt_bias;              // [H] fp32, [H*d] fp32
    torch::Tensor beta_w;                                  // [H, hidden]
    torch::Tensor gate_down_w, gate_up_w, gate_up_b;       // [d, hidden], [H*d, d], [H*d]
    torch::Tensor norm_w;                                  // [d]
    torch::Tensor k_sp_w, k_tm_w, v_sp_w, v_tm_w;          // [C,1,5,5], [C,1,5] x2

    // Replace to_out_linear_w by its fp8 form on cards with fp8 tensor cores;
    // a no-op elsewhere. Called by the loader; the bench calls it too.
    void quantize_out_proj_fp8();

    // Bytes of device parameters (for the vram census / admission).
    std::size_t vram_bytes() const;

    int64_t hidden_, head_dim_;
    int     heads_;

    // The two branch bodies are public so tools/vdn_bench can check each one
    // against a straight reference implementation; nothing else calls them.
    // The softmax branch: exact windowed attention with dense globals/anchors.
    // q, k, v [S, H, d] -> [S, H, d].
    torch::Tensor window_softmax_(const torch::Tensor& q, const torch::Tensor& k,
                                  const torch::Tensor& v, const H3VdnCtx& ctx,
                                  const std::vector<std::pair<int64_t, int64_t>>& bounds) const;
    // The linear branch over the INNER frames (1..F-2). Returns the readout
    // [Fi*L, H*d] after norm and gate (before to_out_linear).
    torch::Tensor linear_readout_(const torch::Tensor& xv,
                                  const torch::Tensor& q_raw_v, const torch::Tensor& k_raw_v,
                                  const torch::Tensor& v_raw_v,
                                  const torch::Tensor& x_text,
                                  const torch::Tensor& k_raw_t, const torch::Tensor& v_raw_t,
                                  int64_t num_inner, const H3VdnCtx& ctx,
                                  const std::vector<std::pair<int64_t, int64_t>>& inner_bounds) const;
};
TORCH_MODULE(H3VdnBranch);

class MinimaxH3DiTImpl;

// Load the branch weights (linear_branch/model.safetensors) into every block's
// attention and attach the default LoRA (adapters/default/adapter_model.
// safetensors) as at-output records on qkv_proj / out_proj of the 50 DiT blocks
// and the 2 refiner blocks. `dir` holds both subdirectories. Throws on a
// missing or mis-shaped tensor: a half-loaded hybrid is worse than none.
// Returns the number of blocks equipped.
// Bytes the branch will hold on the card once loaded (branch weights, with
// to_out_linear at fp8 when fp8_out, plus the default LoRA), from the files'
// headers -- for the resident/stream fit, which must count them as weights.
std::size_t h3_vdn_resident_bytes(const ModelSource& branch, const ModelSource& adapter, bool fp8_out,
                                  c10::ScalarType dtype, const torch::Device& device);

int load_h3_vdn(MinimaxH3DiTImpl& dit, const ModelSource& branch, const ModelSource& adapter,
                torch::Device device, c10::ScalarType dtype);

}  // namespace foxburrow
