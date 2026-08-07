#pragma once

// Attention-sparsity profiler for the MiniMax-H3 DiT.
//
// PHASE ONE of evaluating Sparse-VideoGen-style sparse attention. SVG classifies
// every head as SPATIAL (attends within a window of nearby frames) or TEMPORAL
// (attends to the same spatial position across frames) and then computes only
// those tokens, for ~2.3x on CogVideoX/HunyuanVideo. Both masks rely on video
// tokens being frame-contiguous, which H3's patchify order (n,t,h,w,...) is.
//
// The premise does NOT transfer for free. H3 denoises ONE packed stream --
// [text | cond | audio | video] -- where SVG's models keep text in a separate
// cross-attention and have no audio at all. H3's audio rows attend across the
// whole sequence by construction, and nothing guarantees its video heads split
// into two clean families. A sparse kernel is a large piece of work; building it
// on an unverified premise is how that work gets thrown away.
//
// So this measures FIRST, and changes no arithmetic: for a sample of query rows
// it computes real attention weights and reports what fraction of the softmax
// mass each candidate mask would have captured. Interpretation:
//
//   mass ~= 1.0  the mask captures nearly everything; that head is sparsifiable
//   mass  < 0.9  the mask discards real signal; sparsifying it will drift
//
// If neither candidate scores well across most heads, SVG does not apply to H3
// and the honest answer is to stop rather than to ship a kernel that degrades
// output in ways a still frame will not show.

#include <torch/torch.h>
#include <cstdint>

namespace foxburrow {

// Pack geometry the attention layer cannot see on its own. The DiT sets this
// for the duration of a forward; the attention consults it.
struct H3AttnProfileCtx {
    bool    active      = false;
    int     step        = 0;    // denoise step, for per-step reporting
    int     block       = 0;    // set by the DiT before each block's forward
    int     report_block = 0;   // only this block profiles, to bound the cost
    int64_t video_start = 0;    // first video row in the packed sequence
    int64_t video_rows  = 0;    // number of video rows
    int64_t frame_rows  = 0;    // tokens per frame (L) = lat_h*lat_w / patch
    int64_t spatial_win = 4;    // SVG `cs`: frames each side counted as spatial
    int     sample_rows = 64;   // query rows sampled per head
};

H3AttnProfileCtx* current_h3_attn_profile();
void              set_current_h3_attn_profile(H3AttnProfileCtx* c);

class H3AttnProfileScope {
public:
    explicit H3AttnProfileScope(H3AttnProfileCtx* c)
        : prev_(current_h3_attn_profile()) { set_current_h3_attn_profile(c); }
    ~H3AttnProfileScope() { set_current_h3_attn_profile(prev_); }
    H3AttnProfileScope(const H3AttnProfileScope&) = delete;
    H3AttnProfileScope& operator=(const H3AttnProfileScope&) = delete;
private:
    H3AttnProfileCtx* prev_;
};

// q, k are [1, H, S, D] AFTER rope and qk-norm -- the exact tensors the kernel
// would see. Logs one line per profiled block with per-head mass fractions.
void h3_profile_attention(const torch::Tensor& q, const torch::Tensor& k,
                          const H3AttnProfileCtx& ctx);

}  // namespace foxburrow
