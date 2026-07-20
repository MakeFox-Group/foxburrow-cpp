#pragma once

// LTX 2.3 video pipeline — geometry, sigma schedule and token patchify.
//
// Reference: comfy_extras/nodes_lt.py (LTXVScheduler) and
// comfy/ldm/lightricks/symmetric_patchifier.py.
//
// GEOMETRY. The TAE is 32x spatial and 8x temporal, so width and height must be
// /32 and the frame count must satisfy F = 8*N - 7 for an integer N of latent
// frames (the decoder discards a 7-frame temporal warm-up). Those two rules are
// not interchangeable with Wan's /32-and-4n+1: same spatial divisor, different
// temporal structure.
//
// The DiT consumes a FLAT token sequence, not a 5D latent: the [B,T,128,h,w]
// latent is flattened to [B, T*h*w, 128] and each token carries its (t,h,w)
// position for the 3D rotary. LTX's patch size is 1 in every axis, so patchify is
// a reshape rather than a fold — the 4x pixel patching already happened inside
// the TAE.

#include <torch/torch.h>

#include <vector>

namespace foxburrow {

// Snap to what the TAE can represent: dims /32, frames to the nearest 8N-7.
void ltx_snap_geometry(int& width, int& height, int& frames);

// Latent frame count for a pixel frame count (inverse of F = 8N-7).
int64_t ltx_latent_frames(int frames);

// LTXVScheduler's sigma ladder, resolution-aware.
//
//   sigmas = linspace(1, 0, steps+1)
//   shift  = tokens * (max_shift - base_shift)/(4096-1024) + base_shift - mm*1024
//   sigmas = exp(shift) / (exp(shift) + (1/sigmas - 1))     [power = 1]
//   optionally stretched so the last non-zero value lands on `terminal`
//
// The shift is a function of TOKEN COUNT, so the schedule genuinely differs
// between 480p and 720p — reusing one resolution's ladder at another is a real
// quality change, not a rounding detail.
std::vector<double> ltx_sigmas(int steps, int64_t tokens,
                               double base_shift = 0.95, double max_shift = 2.05,
                               bool stretch = true, double terminal = 0.1);

// [B,T,C,h,w] latent -> [B, T*h*w, C] tokens, plus a [3, L] (t,h,w) position grid.
struct LtxTokens {
    torch::Tensor tokens;   // [B, L, C]
    torch::Tensor pos;      // [3, L] float positions for RoPE
};
LtxTokens ltx_patchify(const torch::Tensor& latent);

// Inverse: [B, L, C] -> [B,T,C,h,w].
torch::Tensor ltx_unpatchify(const torch::Tensor& tokens, int64_t T, int64_t h, int64_t w);

}  // namespace foxburrow
