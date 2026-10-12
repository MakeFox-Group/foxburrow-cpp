#pragma once

// Block-sparse SageAttention2++ for Veda (h3_veda.hpp): a video query tile
// attends the key tiles selected for it plus every global tile; a global query
// tile attends everything. See qk_int_sv_f8_veda_sm89.cuh for the kernel.

#include <torch/torch.h>
#include <cstdint>

// All tensors are in TILE ORDER (h3_veda.hpp): S is a multiple of 128, the
// first num_video_tiles tiles are video, the rest are global, and a tile's
// real rows are a prefix of it.
//
// NHD layout: query/key [1,S,H,D] int8, value [1,D,H,S] fp8, output
// [1,S,H,D]. Scales [1,H,*] as produced by the sage quantisers in that layout
// (per-warp Q, per-64-block K, per-channel V).
//
// tile_index [H, num_video_tiles, list_width] int32: key TILES (128-row units,
//   all below num_video_tiles) of each video query tile, in two segments
//   [0, seg1_width) and [seg1_width, list_width); of each segment only a prefix
//   is kept.
// tile_count [H, num_video_tiles] int32: the two prefix lengths, the first in
//   the low 16 bits and the second in the high 16.
// block_valid [S/64] int32: real rows in each 64-row key block (a prefix);
//   keys past it are padding and take no part in the softmax.
void qk_int8_sv_f8_veda_attn(torch::Tensor query, torch::Tensor key, torch::Tensor value,
                             torch::Tensor output, torch::Tensor query_scale,
                             torch::Tensor key_scale, torch::Tensor value_scale,
                             torch::Tensor tile_index, torch::Tensor tile_count,
                             torch::Tensor block_valid, int num_video_tiles,
                             int seg1_width, float sm_scale);
