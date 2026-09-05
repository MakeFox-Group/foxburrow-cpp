#pragma once

// Fused CUDA kernels for the VDN linear branch (h3_vdn.cpp). Each replaces a
// chain of eager ATen ops that walked the same ~0.5 GB tensor several times;
// every kernel here reads its inputs once and writes its output once. All
// take/return the same layouts the eager path used, so h3_vdn.cpp swaps them
// in behind the same variable names and vdn_bench --check compares them
// against the plain reference. bf16 in/out, fp32 arithmetic inside.

#include <torch/torch.h>
#include <cstdint>
#include <utility>

namespace foxburrow::vdnk {

// Depthwise 5x5 spatial conv, zero-padded, on the token layout directly:
//   x [F, gh, gw, C] bf16 (channels last == the [F*L, C] token rows), w [C, 25]
//   -> [F, gh, gw, C] bf16.  fp32 accumulation. No workspace, no layout copies.
torch::Tensor dwconv5x5_nhwc(const torch::Tensor& x, const torch::Tensor& w);

// Temporal 5-tap depthwise conv (zero-padded, symmetric) + SiLU [+ L2 norm over
// the head dim] in one pass.
//   x    [F, L, C] bf16 (rows of one frame contiguous; C = H*d)
//   w_tm [C, 5]   bf16 or undefined (no conv: SiLU [+ L2] only, e.g. q)
//   out  [F*L, H, d] bf16
// L2 norm is F.normalize semantics: x / max(||x||_2, 1e-6), norm in fp32.
torch::Tensor tconv_act(const torch::Tensor& x, const torch::Tensor& w_tm,
                        int64_t heads, int64_t head_dim, bool l2norm);
// The same, with the per-frame-GEMM layout and the beta scaling folded in:
//   head_major   -> outputs are [F, H, L, d] instead of [F*L, H, d]
//   scale        -> [F*L, H] (any float dtype): also emit feature * scale
//   want_feature -> also emit the unscaled feature
// Either output may be left undefined; the input is read once for both.
struct TconvOut { torch::Tensor feature, scaled; };
TconvOut tconv_act2(const torch::Tensor& x, const torch::Tensor& w_tm,
                    int64_t heads, int64_t head_dim, bool l2norm,
                    const torch::Tensor& scale, bool head_major, bool want_feature);

// Branch epilogue: RMSNorm over d (weight [d], eps) then the sigmoid output
// gate, with the [F,H,L,d] -> [F*L, H*d] transpose folded into the store.
//   readout  [F, H, L, d] bf16
//   gate_pre [F*L, H*d]   bf16 (pre-sigmoid: up(down(x)) + b)
//   out      [F*L, H*d]   bf16
torch::Tensor epilogue(const torch::Tensor& readout, const torch::Tensor& norm_w,
                       const torch::Tensor& gate_pre, double eps);

// Boundary gather with the alpha bridge (scan.py::_gather_body), one kernel:
//   prefix, suffix [F, H, dv, dk] fp32;  text_state [H, dv, dk] fp32
//   lo, hi         [F] int64 (inner window bounds, may be out of range)
//   lap            [F+1, H, dk] fp32 (exclusive log-alpha prefix sums)
//   out            [F, H, dv, dk] in `out_dtype`
torch::Tensor gather_bridge(const torch::Tensor& prefix, const torch::Tensor& suffix,
                            const torch::Tensor& text_state, const torch::Tensor& lo,
                            const torch::Tensor& hi, const torch::Tensor& lap,
                            c10::ScalarType out_dtype);

// (I + A)^{-1} for a batch of SPD fp32 matrices [..., d, d], d == 128: one CTA
// per matrix, in-place Gauss-Jordan in shared memory (no pivoting; every pivot
// of I + PSD is >= 1).
torch::Tensor spd_inverse_i_plus(const torch::Tensor& A);

// Both affine scans of the delta-rule recurrence in ONE launch (one CTA per
// head and direction):  fwd[f] = fwd[f-1] @ T[f] + I[f],  fwd[-1] = start
//                        rev[f] = rev[f+1] @ T[f] + I[f],  rev[F]  = start
//   T [F,H,dk,dk], I [F,H,dv,dk], start [H,dv,dk], all fp32, d = 128.
std::pair<torch::Tensor, torch::Tensor>
affine_scan_both(const torch::Tensor& T, const torch::Tensor& I, const torch::Tensor& start);

// Batched Gram / cross product with bf16 inputs and fp32 accumulation AND
// output (cublasGemmStridedBatchedEx, CUDA_R_16BF -> CUDA_R_32F):
//   xs [N, L, dk] bf16, ys [N, L, dv] bf16  ->  out[n] = ys[n]^T @ xs[n]  [N, dv, dk] fp32
// With ys == xs this is a Gram matrix: exactly symmetric and PSD by
// construction (the same rounded operand on both sides), which is what the
// Cholesky downstream needs and what an fp32 GEMM of separately rounded k and
// beta*k could only approximate.
torch::Tensor bf16_gemm_tn_f32(const torch::Tensor& ys, const torch::Tensor& xs);

}  // namespace foxburrow::vdnk
