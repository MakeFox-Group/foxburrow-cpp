/*
 * Block-sparse variant of qk_int_sv_f8_cuda_sm89.cuh for Veda sparse attention
 * (h3_veda.hpp). Same maths, same tiles, same INT8-QK / FP8-PV two-level
 * accumulate as the dense kernel; the differences are:
 *
 *   1. The sequence is in TILE ORDER: every 128 rows are one tile, and a
 *      tile's real rows are a prefix of it (the rest is padding).
 *   2. The tiles come in two runs: `num_video_tiles` video tiles, then the
 *      global tiles (text, audio, untiled conditions). A CTA is one 128-row
 *      query tile of one head. A VIDEO query tile iterates only the key tiles
 *      selected for it (tile_index / tile_count, built on the device by the
 *      selection in h3_veda.cpp, different per head) and then every global
 *      tile; a GLOBAL query tile iterates everything. The global tiles are
 *      never listed: both rules are implicit in the tile order.
 *      A row's list is two segments -- [0, seg1_width) and [seg1_width,
 *      list_width) -- each kept as a prefix, with the two prefix lengths
 *      packed into tile_count (low and high 16 bits). That is the selection's
 *      own output shape (one top-k per column block), so no compaction pass
 *      runs between selection and attention.
 *   3. Padding keys are masked out of the softmax by one comparison per block:
 *      key j of block b is real iff its offset inside the block is below
 *      block_valid[b]. A block that is all real rows takes the unmasked path.
 *
 * One exact single-pass softmax per row over its key set: no partial merge.
 * Rows of padding query slots produce values nobody reads.
 *
 * Derived from thu-ml/SageAttention (Apache-2.0); the original notice follows.
 *
 * Copyright (c) 2024 by SageAttention team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include "../utils.cuh"
#include <cuda_fp16.h>
#include <cuda_pipeline_primitives.h>
#include <torch/torch.h>

#include "../cp_async.cuh"
#include "../mma.cuh"
#include "../permuted_smem.cuh"
#include "../math.cuh"
#include "../dispatch_utils.h"

#include "attn_utils.cuh"
#include "veda_attn.h"

#ifndef PACK_SIZE_QK
#define PACK_SIZE_QK 16
#define PACK_SIZE_V 16
#define PACK_SIZE_O 8
#define MMA_QK_M 16
#define MMA_QK_N 16
#define MMA_QK_K 32
#define MMA_SV_M 16
#define MMA_SV_N 16
#define MMA_SV_K 32
#endif

namespace veda_sparse {

template<uint32_t CTA_Q, uint32_t CTA_K, uint32_t WARP_Q, uint32_t WARP_K, uint32_t head_dim,
         typename DTypeOut>
__global__ void qk_int_sv_f8_veda_kernel(
    int8_t *__restrict__ Q, int8_t *__restrict__ K, int8_t *__restrict__ V, DTypeOut *__restrict__ O,
    float *__restrict__ Q_scale, float *__restrict__ K_scale, float *__restrict__ V_scale,
    const int32_t *__restrict__ Tile_index, const int32_t *__restrict__ Tile_count,
    const int32_t *__restrict__ Block_valid,
    const uint32_t seq_len, const uint32_t num_video_tiles,
    const uint32_t list_width, const uint32_t seg1_width,
    const uint32_t stride_seq_q, const uint32_t stride_h_q,
    const uint32_t stride_seq_k, const uint32_t stride_h_k,
    const uint32_t stride_h_v, const uint32_t stride_d_v,
    const uint32_t stride_seq_o, const uint32_t stride_h_o,
    float sm_scale)
{
  constexpr DataType DTypeQK = DataType::kInt8;
  static_assert(head_dim % 64 == 0, "head_dim must be a multiple of 64");
  static_assert(std::is_same<DTypeOut, half>::value || std::is_same<DTypeOut, nv_bfloat16>::value);
  static_assert(CTA_K % 64 == 0);
  static_assert(CTA_Q == 2 * CTA_K, "a tile is one query block and two key blocks");

  constexpr uint32_t num_warps_q = CTA_Q / WARP_Q;
  constexpr uint32_t num_warps_k = CTA_K / WARP_K;
  constexpr uint32_t num_warps = num_warps_q * num_warps_k;
  constexpr uint32_t num_tiles_q = WARP_Q / MMA_QK_M;
  constexpr uint32_t num_tiles_k = WARP_K / MMA_QK_N;
  constexpr uint32_t num_tiles_qk_inner = head_dim / MMA_QK_K;
  constexpr uint32_t num_tiles_v = head_dim / MMA_SV_N;
  static_assert(num_warps_k == 1, "one K warp: the mask indexes key columns per q warp only");

  constexpr uint32_t QK_SMEM_STRIDE = head_dim;
  constexpr uint32_t O_SMEM_STRIDE = head_dim;
  constexpr uint32_t V_SMEM_STRIDE = CTA_K;

  extern __shared__ int8_t smem[];

  const uint32_t lane_id = get_lane_id();
  const uint32_t warp_id = get_warp_id();
  const uint32_t bx = blockIdx.x;
  const uint32_t head_id = blockIdx.y;

  sm_scale *= math::log2e;

  int32_t RS[num_tiles_q][num_tiles_k][8];
  float RO[num_tiles_q][num_tiles_v][8];
  float m[num_tiles_q][2];
  float d[num_tiles_q][2];

  // per-warp Q scale (kPerWarp), per-64-block K scale (kPerWarp with WARP_K == CTA_K)
  const uint32_t num_warp_block_q = gridDim.x * num_warps_q;
  const uint32_t q_scale_idx = head_id * num_warp_block_q + bx * num_warps_q + get_warp_idx_q<num_warps_q, num_warps_k>();
  const uint32_t nblk = seq_len / CTA_K;
  const uint32_t k_scale_base = head_id * nblk;

#pragma unroll
  for (uint32_t fq = 0; fq < num_tiles_q; fq++)
#pragma unroll
    for (uint32_t fv = 0; fv < num_tiles_v; fv++)
#pragma unroll
      for (uint32_t k = 0; k < 8; k++) RO[fq][fv][k] = 0.0f;
#pragma unroll
  for (uint32_t fq = 0; fq < num_tiles_q; fq++)
#pragma unroll
    for (uint32_t k = 0; k < 2; k++) { m[fq][k] = -5000000.0f; d[fq][k] = 1.0f; }

  constexpr uint32_t K_smem_idx_offset = CTA_Q;
  constexpr uint32_t V_smem_idx_offset = CTA_Q + CTA_K;

  constexpr SwizzleMode swizzle_mode_QK = (QK_SMEM_STRIDE == 32) ? SwizzleMode::k32B : (QK_SMEM_STRIDE == 64) ? SwizzleMode::k64B : SwizzleMode::k128B;
  smem_t<swizzle_mode_QK, QK_SMEM_STRIDE / PACK_SIZE_QK> smem_Q(smem);
  smem_t<swizzle_mode_QK, QK_SMEM_STRIDE / PACK_SIZE_QK> smem_K(smem + K_smem_idx_offset * QK_SMEM_STRIDE);
  constexpr SwizzleMode swizzle_mode_V = (V_SMEM_STRIDE == 64) ? SwizzleMode::k64B : SwizzleMode::k128B;
  smem_t<swizzle_mode_V, V_SMEM_STRIDE / PACK_SIZE_V> smem_V(smem + V_smem_idx_offset * QK_SMEM_STRIDE);
  constexpr SwizzleMode swizzle_mode_O = (O_SMEM_STRIDE == 32) ? SwizzleMode::k64B : SwizzleMode::k128B;
  smem_t<swizzle_mode_O, O_SMEM_STRIDE / PACK_SIZE_O> smem_O(smem);

  constexpr uint32_t global_to_shared_line_lanes_QK = (QK_SMEM_STRIDE == 32) ? 2 : (QK_SMEM_STRIDE == 64) ? 4 : 8;
  constexpr uint32_t global_to_shared_copy_lines_per_warp_QK = (QK_SMEM_STRIDE == 32) ? 16 : (QK_SMEM_STRIDE == 64) ? 8 : 4;
  constexpr uint32_t global_to_shared_line_lanes_V = (V_SMEM_STRIDE == 64) ? 4 : 8;
  constexpr uint32_t global_to_shared_copy_lines_per_warp_V = (V_SMEM_STRIDE == 64) ? 8 : 4;
  constexpr uint32_t global_to_shared_line_lanes_O = (O_SMEM_STRIDE == 32) ? 4 : 8;
  constexpr uint32_t global_to_shared_copy_lines_per_warp_O = (O_SMEM_STRIDE == 32) ? 8 : 4;

  constexpr uint32_t QK_smem_iters_row = QK_SMEM_STRIDE / (global_to_shared_line_lanes_QK * PACK_SIZE_QK);
  constexpr uint32_t Q_smem_iters_col = CTA_Q / (num_warps * global_to_shared_copy_lines_per_warp_QK);
  constexpr uint32_t K_smem_iters_col = CTA_K / (num_warps * global_to_shared_copy_lines_per_warp_QK);
  constexpr uint32_t V_smem_iters_row = V_SMEM_STRIDE / (global_to_shared_line_lanes_V * PACK_SIZE_V);
  constexpr uint32_t V_smem_iters_col = head_dim / (num_warps * global_to_shared_copy_lines_per_warp_V);
  constexpr uint32_t O_smem_iters_row = O_SMEM_STRIDE / (global_to_shared_line_lanes_O * PACK_SIZE_O);
  constexpr uint32_t O_smem_iters_col = CTA_Q / (num_warps * global_to_shared_copy_lines_per_warp_O);

  int8_t *Q_lane_base_ptr = Q + head_id * stride_h_q + (bx * CTA_Q + CTA_Q / num_warps * warp_id + lane_id / global_to_shared_line_lanes_QK) * stride_seq_q + (lane_id % global_to_shared_line_lanes_QK) * PACK_SIZE_QK;
  // K/V lane bases for BLOCK 0; block b adds b*CTA_K rows (K) / columns (V).
  int8_t *K_lane_base_ptr = K + head_id * stride_h_k + (CTA_K / num_warps * warp_id + lane_id / global_to_shared_line_lanes_QK) * stride_seq_k + (lane_id % global_to_shared_line_lanes_QK) * PACK_SIZE_QK;
  int8_t *V_lane_base_ptr = V + head_id * stride_h_v + head_dim / num_warps * warp_id * stride_d_v + lane_id / global_to_shared_line_lanes_V * stride_d_v + (lane_id % global_to_shared_line_lanes_V) * PACK_SIZE_V;
  uint32_t Q_smem_offset_load = smem_Q.get_permuted_offset(warp_id * global_to_shared_copy_lines_per_warp_QK * Q_smem_iters_col + lane_id / global_to_shared_line_lanes_QK, lane_id % global_to_shared_line_lanes_QK);
  uint32_t K_smem_offset_load = smem_K.get_permuted_offset(warp_id * global_to_shared_copy_lines_per_warp_QK * K_smem_iters_col + lane_id / global_to_shared_line_lanes_QK, lane_id % global_to_shared_line_lanes_QK);
  uint32_t V_smem_offset_load = smem_V.get_permuted_offset(warp_id * global_to_shared_copy_lines_per_warp_V * V_smem_iters_col + lane_id / global_to_shared_line_lanes_V, lane_id % global_to_shared_line_lanes_V);

  uint32_t Q_smem_offset_mma = smem_Q.get_permuted_offset(get_warp_idx_q<num_warps_q, num_warps_k>() * WARP_Q + lane_id % 16, lane_id / 16);
  uint32_t K_smem_offset_mma = smem_K.get_permuted_offset(get_warp_idx_k<num_warps_q, num_warps_k>() * WARP_K + lane_id % 8 + (lane_id / 16) * 8, (lane_id / 8) % 2);

  // Offset of this thread's first key column inside a key block.
  const uint32_t K_idx_lane_local = get_warp_idx_k<num_warps_q, num_warps_k>() * WARP_K + 2 * (lane_id % 4);
  const uint32_t Q_load_idx_lane_base = bx * CTA_Q + CTA_Q / num_warps * warp_id + lane_id / global_to_shared_line_lanes_QK;
  const uint32_t K_load_idx_lane_local = CTA_K / num_warps * warp_id + lane_id / global_to_shared_line_lanes_QK;

  // ---- which key blocks this CTA visits -----------------------------------
  const bool dense_row = bx >= num_video_tiles;       // a global query tile
  const uint32_t global_block0 = num_video_tiles * 2; // first key block of the global tiles
  uint32_t kept1 = 0, kept2 = 0;
  const int32_t *tile_list = Tile_index;
  if (!dense_row) {
    const size_t list_row = static_cast<size_t>(head_id) * num_video_tiles + bx;
    const uint32_t packed = static_cast<uint32_t>(Tile_count[list_row]);
    kept1 = packed & 0xffffu;
    kept2 = packed >> 16;
    tile_list = Tile_index + list_row * list_width;
  }
  const uint32_t selected_blocks = 2 * (kept1 + kept2);
  const uint32_t num_iterations = dense_row ? nblk : selected_blocks + (nblk - global_block0);
  auto block_at = [&](uint32_t it) -> uint32_t {
    if (dense_row) return it;
    if (it < 2 * kept1) return static_cast<uint32_t>(tile_list[it >> 1]) * 2 + (it & 1);
    if (it < selected_blocks) {
      const uint32_t j = it - 2 * kept1;
      return static_cast<uint32_t>(tile_list[seg1_width + (j >> 1)]) * 2 + (j & 1);
    }
    return global_block0 + (it - selected_blocks);
  };

  // Keys of a block past its real rows are padding: -5e6 before the softmax.
  auto apply_padding_mask = [&](uint32_t valid, float RSf[][num_tiles_k][8]) {
#pragma unroll
    for (uint32_t fq = 0; fq < num_tiles_q; fq++)
#pragma unroll
      for (uint32_t fk = 0; fk < num_tiles_k; fk++)
#pragma unroll
        for (uint32_t k = 0; k < 8; k++) {
          const uint32_t local = K_idx_lane_local + fk * 16 + 8 * (k / 4) + k % 2;
          RSf[fq][fk][k] = (local < valid) ? RSf[fq][fk][k] : -5000000.0f;
        }
  };

  auto load_K_block = [&](uint32_t blk) {
    int8_t* p = K_lane_base_ptr + blk * CTA_K * stride_seq_k;
    load_global_to_share<global_to_shared_line_lanes_QK, global_to_shared_copy_lines_per_warp_QK, QK_smem_iters_row, K_smem_iters_col, swizzle_mode_QK, QK_SMEM_STRIDE / PACK_SIZE_QK, CTA_K>(
      &p, K_smem_offset_load, stride_seq_k, smem_K, blk * CTA_K + K_load_idx_lane_local, seq_len);
    cp_async::commit_group();
  };
  auto load_V_block = [&](uint32_t blk) {
    int8_t* p = V_lane_base_ptr + blk * CTA_K;   // V is [D, S]: a block is CTA_K columns
    load_fp8_V_global_to_share<global_to_shared_line_lanes_V, global_to_shared_copy_lines_per_warp_V, V_smem_iters_row, V_smem_iters_col, swizzle_mode_V, V_SMEM_STRIDE / PACK_SIZE_V, CTA_K>(
      &p, V_smem_offset_load, stride_d_v, smem_V);
    cp_async::commit_group();
  };

  // load Q with predicate
  load_global_to_share<global_to_shared_line_lanes_QK, global_to_shared_copy_lines_per_warp_QK, QK_smem_iters_row, Q_smem_iters_col, swizzle_mode_QK, QK_SMEM_STRIDE / PACK_SIZE_QK, CTA_Q>(
    &Q_lane_base_ptr, Q_smem_offset_load, stride_seq_q, smem_Q, Q_load_idx_lane_base, seq_len);
  cp_async::commit_group();
  cp_async::wait_group<0>();
  __syncthreads();

  uint32_t RQ[num_tiles_q][4];
  if constexpr (num_tiles_qk_inner == 1)
  {
#pragma unroll
    for (uint32_t fq = 0; fq < num_tiles_q; fq++)
    {
      smem_Q.ldmatrix_m8n8x4(Q_smem_offset_mma, RQ[fq]);
      Q_smem_offset_mma = smem_Q.advance_offset_by_row<16>(Q_smem_offset_mma);
    }
  }

  const float q_scale = Q_scale[q_scale_idx];
  const float original_sm_scale = sm_scale;

  uint32_t blk = 0;
  if (num_iterations > 0) {
    blk = block_at(0);
    load_K_block(blk);
    load_V_block(blk);
  }

  for (uint32_t iter = 0; iter < num_iterations; iter++)
  {
    const bool has_next = (iter + 1 < num_iterations);
    const uint32_t next_blk = has_next ? block_at(iter + 1) : 0;

    // ensure K is ready (V of this block may still be in flight)
    cp_async::wait_group<1>();
    __syncthreads();

    if constexpr (num_tiles_qk_inner == 1)
      compute_int_qk<num_warps_q, num_warps_k, num_tiles_q, num_tiles_k, num_tiles_qk_inner, swizzle_mode_QK, QK_SMEM_STRIDE / PACK_SIZE_QK, DTypeQK>(smem_K, RS, RQ, K_smem_offset_mma);
    else
      compute_int_qk<num_warps_q, num_warps_k, num_tiles_q, num_tiles_k, num_tiles_qk_inner, swizzle_mode_QK, QK_SMEM_STRIDE / PACK_SIZE_QK, DTypeQK>(smem_Q, smem_K, RS, Q_smem_offset_mma, K_smem_offset_mma);

    const float dequant_scale = q_scale * K_scale[k_scale_base + blk];
    const uint32_t valid = static_cast<uint32_t>(Block_valid[blk]);
    float RS_f32[num_tiles_q][num_tiles_k][8];
    if (valid < CTA_K) {   // CTA-uniform branch
#pragma unroll
      for (uint32_t fq = 0; fq < num_tiles_q; fq++)
#pragma unroll
        for (uint32_t fk = 0; fk < num_tiles_k; fk++)
#pragma unroll
          for (uint32_t k = 0; k < 8; k++)
            RS_f32[fq][fk][k] = __int2float_rz(RS[fq][fk][k]) * dequant_scale;
      apply_padding_mask(valid, RS_f32);
      update_mdo<num_tiles_q, num_tiles_k, num_tiles_v, false, true, false>(RS_f32, RO, m, d, original_sm_scale);
    } else {
#pragma unroll
      for (uint32_t fq = 0; fq < num_tiles_q; fq++)
#pragma unroll
        for (uint32_t fk = 0; fk < num_tiles_k; fk++)
#pragma unroll
          for (uint32_t k = 0; k < 8; k++)
            RS_f32[fq][fk][k] = __int2float_rz(RS[fq][fk][k]);
      update_mdo<num_tiles_q, num_tiles_k, num_tiles_v, false, true, false>(RS_f32, RO, m, d, original_sm_scale * dequant_scale);
    }
    accumulate_d<num_tiles_q, num_tiles_k, ComputeUnit::kCudaCore>(RS_f32, d);

    uint32_t RS_f8[num_tiles_q][num_tiles_k / 2][4];
    RS_32_to_8<num_tiles_q, num_tiles_k>(RS_f32, RS_f8);

    __syncthreads();   // everyone done reading smem_K before it is refilled

    if (has_next) {
      load_K_block(next_blk);
      cp_async::wait_group<1>();   // V(blk) landed, K(next) may pend
    } else {
      cp_async::wait_group<0>();
    }
    __syncthreads();

    compute_fp8_sv_inst_buf_fp16_accu<num_warps_q, num_warps_k, num_tiles_q, num_tiles_k, num_tiles_v, swizzle_mode_V, V_SMEM_STRIDE / PACK_SIZE_V>(
      smem_V, RS_f8, RO, d);

    __syncthreads();   // everyone done reading smem_V before it is refilled

    if (has_next) {
      load_V_block(next_blk);
      blk = next_blk;
    }
  }

  normalize_d<num_tiles_q, num_tiles_v, ComputeUnit::kCudaCore>(RO, m, d);

  // fuse_v_scale
  {
    float v_scale[4];
    float *V_scale_base_ptr = V_scale + head_id * head_dim + (lane_id % 4) * 2;
#pragma unroll
    for (uint32_t fv = 0; fv < num_tiles_v; fv++)
    {
      ((float2*)v_scale)[0] = *((float2*)(V_scale_base_ptr + fv * 16));
      ((float2*)v_scale)[1] = *((float2*)(V_scale_base_ptr + fv * 16 + 8));
#pragma unroll
      for (uint32_t fq = 0; fq < num_tiles_q; fq++)
      {
        RO[fq][fv][0] *= v_scale[0];
        RO[fq][fv][1] *= v_scale[1];
        RO[fq][fv][2] *= v_scale[0];
        RO[fq][fv][3] *= v_scale[1];
        RO[fq][fv][4] *= v_scale[2];
        RO[fq][fv][5] *= v_scale[3];
        RO[fq][fv][6] *= v_scale[2];
        RO[fq][fv][7] *= v_scale[3];
      }
    }
  }

  // result -> shared memory (aliases smem_Q; all warps are past their last smem read)
  __syncthreads();
  uint32_t smem_O_row_base = get_warp_idx_q<num_warps_q, num_warps_k>() * WARP_Q + lane_id / 4;
#pragma unroll
  for (uint32_t fq = 0; fq < num_tiles_q; fq++)
  {
#pragma unroll
    for (uint32_t fv = 0; fv < num_tiles_v; fv++)
    {
      uint32_t offset_O = smem_O.get_permuted_offset(smem_O_row_base + fq * MMA_QK_M, fv * (MMA_SV_N / PACK_SIZE_O));
      uint32_t RO_f16[4];
#pragma unroll
      for (uint32_t k = 0; k < 4; k++)
      {
        if constexpr (std::is_same<DTypeOut, half>::value)
          ((half2*)RO_f16)[k] = __float22half2_rn(((float2*)RO[fq][fv])[k]);
        else
          ((nv_bfloat162*)RO_f16)[k] = __float22bfloat162_rn(((float2*)RO[fq][fv])[k]);
      }
      ((uint32_t*)(smem_O.base + offset_O))[lane_id % 4] = RO_f16[0];
      ((uint32_t*)(smem_O.base + offset_O + 8 * (O_SMEM_STRIDE / PACK_SIZE_O)))[lane_id % 4] = RO_f16[1];
      offset_O = smem_O.get_permuted_offset(smem_O_row_base + fq * MMA_QK_M, fv * (MMA_SV_N / PACK_SIZE_O) + 1);
      ((uint32_t*)(smem_O.base + offset_O))[lane_id % 4] = RO_f16[2];
      ((uint32_t*)(smem_O.base + offset_O + 8 * (O_SMEM_STRIDE / PACK_SIZE_O)))[lane_id % 4] = RO_f16[3];
    }
  }
  __syncwarp();

  DTypeOut *O_lane_ptr = O + head_id * stride_h_o + (bx * CTA_Q + WARP_Q * get_warp_idx_q<num_warps_q, num_warps_k>() + lane_id / global_to_shared_line_lanes_O) * stride_seq_o + lane_id % global_to_shared_line_lanes_O * PACK_SIZE_O;
  uint32_t offset_O = smem_O.get_permuted_offset(get_warp_idx_q<num_warps_q, num_warps_k>() * WARP_Q + lane_id / global_to_shared_line_lanes_O, lane_id % global_to_shared_line_lanes_O);
  uint32_t O_load_idx_lane_base = bx * CTA_Q + CTA_Q / num_warps * warp_id + lane_id / global_to_shared_line_lanes_O;

#pragma unroll
  for (uint32_t i = 0; i < O_smem_iters_col; i++)
  {
#pragma unroll
    for (uint32_t j = 0; j < O_smem_iters_row; j++)
    {
      if (O_load_idx_lane_base < seq_len) smem_O.store_128b(offset_O, O_lane_ptr);
      O_lane_ptr += (global_to_shared_line_lanes_O * PACK_SIZE_O);
      offset_O = smem_O.advance_offset_by_column<global_to_shared_line_lanes_O>(offset_O);
    }
    offset_O = smem_O.advance_offset_by_row<global_to_shared_copy_lines_per_warp_O>(offset_O - (O_smem_iters_row * global_to_shared_line_lanes_O));
    O_lane_ptr += ((global_to_shared_copy_lines_per_warp_O * stride_seq_o) - (O_smem_iters_row * global_to_shared_line_lanes_O * PACK_SIZE_O));
    O_load_idx_lane_base += global_to_shared_copy_lines_per_warp_O;
  }
}

}  // namespace veda_sparse
