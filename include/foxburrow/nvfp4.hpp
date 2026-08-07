#pragma once

// NVFP4 dequantisation, shared by every family that loads ComfyUI-quantised
// checkpoints (Qwen3 text encoder, LTX-2.3 dev DiT).
//
// Layout, per ComfyUI/comfy/float.py:
//   weight        U8       [out, in/2]  packed fp4, HIGH nibble = even column
//   weight_scale  F8_E4M3  [out, in/16] per-block scale, block_size 16. Some
//                                       checkpoints pad `out` up to a multiple
//                                       of 128 -- narrow it to the real out_dim
//                                       before calling.
//   weight_scale_2 F32 scalar           per-tensor global scale
//
// Quantisation divides by (per_tensor_scale * block_scale), so dequant
// multiplies both back. Device-agnostic on purpose: passing GPU tensors keeps
// the work on whatever stream is current, so a streaming loader can overlap it
// with the previous block's compute instead of stalling the calling thread.

#include <torch/torch.h>

namespace foxburrow {

// `blocked_scale` selects the scale LAYOUT:
//
//   false — plain [out, in/16], one scale per block in natural order.
//   true  — the cuBLAS block-scaling layout ComfyUI writes via float.to_blocked():
//           rows padded to a multiple of 128, columns to a multiple of 4, then
//           rearranged into (32,16) tiles. This CANNOT be detected from the
//           shape: a [4096, 256] scale is the same size either way, and reading
//           a blocked scale as a plain one applies every scale to the wrong
//           weights and yields featureless mush rather than an obvious error.
//
// Checkpoints carrying `_quantization_metadata` with format "nvfp4" from
// ComfyUI's quantiser are blocked.
torch::Tensor dequant_nvfp4_to_bf16(const torch::Tensor& weight_u8,
                                    const torch::Tensor& weight_scale_fp8,
                                    float global_scale,
                                    int64_t expected_in_dim,
                                    bool blocked_scale = false);

// Undo ComfyUI's cuBLAS tile swizzle: stored blocked scale -> plain [rows, cols]
// e4m3, padding removed.
//
// Exposed for the WEIGHT-ONLY GEMM (nvfp4_w4a16_linear), which keeps the packed
// weights resident and needs to index the scale per element. Walking the tile
// layout inside the kernel would cost an address computation on every one of
// them; the scale is 1/32 the size of the weights, so unswizzling it ONCE at
// load is free by comparison.
torch::Tensor nvfp4_unswizzle_scale(const torch::Tensor& stored_scale,
                                    int64_t rows, int64_t cols);

}  // namespace foxburrow
