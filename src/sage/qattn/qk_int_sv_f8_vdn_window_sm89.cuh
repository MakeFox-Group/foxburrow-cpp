/*
 * Block-sparse variant of qk_int_sv_f8_cuda_sm89.cuh for the VDN windowed
 * softmax (h3_vdn.hpp). Same maths, same tiles, same INT8-QK / FP8-PV two-level
 * accumulate; the differences are:
 *
 *   1. Q, K and V are quantised ONCE for the whole sequence and every CTA reads
 *      them in place. The eager form re-quantised the global keys with every
 *      chunk and copied each chunk's window (h3_vdn.cpp, the split/chunked
 *      forms), which was ~30 ms of the 73 ms hybrid block at 15 s.
 *   2. A CTA (128 query rows) iterates ONLY the 64-row key blocks that
 *      intersect the union of its rows' key sets, in up to three contiguous
 *      block ranges: [globals + frame 0], [chunk window], [frame F-1 + tail].
 *      The block list is computed analytically from the window parameters
 *      (video_start, tokens_per_frame, video_end, num_frames, chunk, radius)
 *      -- no descriptor table.
 *   3. Blocks that are not wholly inside a region every row of the CTA may
 *      see get an element-wise mask: key j is allowed for query i iff j <
 *      kv_len and (i is a dense row, or j is a global/anchor key, or j lies in
 *      i's own chunk window). Dense rows (text/cond/audio, both anchor frames,
 *      tail) iterate all blocks. So the result is the exact single-pass
 *      softmax over each row's key set: no partial merge, no LSE.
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
#include "vdn_window_attn.h"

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

namespace vdn_window {

// Chunk window of query row `i` in FRAMES [lo, hi], inclusive; only meaningful
// for inner video rows. Mirrors h3_vdn_window_bounds / the chunked form.
__device__ __forceinline__ void row_window(const VdnWindowParams& w, uint32_t i,
                                           uint32_t& lo, uint32_t& hi)
{
  const uint32_t f = (i - w.video_start) / w.tokens_per_frame;
  const uint32_t c = f / w.chunk;
  lo = (c >= w.radius) ? (c - w.radius) * w.chunk : 0u;
  const uint32_t hi_raw = (c + w.radius + 1) * w.chunk - 1;
  hi = (hi_raw < w.num_frames - 1) ? hi_raw : (w.num_frames - 1);
}

__device__ __forceinline__ bool row_is_dense(const VdnWindowParams& w, uint32_t i)
{
  return w.num_frames <= 2 || i < w.video_start + w.tokens_per_frame
      || i >= w.video_end - w.tokens_per_frame;
}

// Up to three disjoint, ascending block ranges [a, b) this CTA must visit.
struct BlockRanges {
  uint32_t a[3], b[3];
  uint32_t n;      // ranges
  uint32_t total;  // blocks
  __device__ __forceinline__ void push(uint32_t lo, uint32_t hi) {
    if (hi <= lo) return;
    if (n > 0 && lo <= b[n - 1]) { if (hi > b[n - 1]) b[n - 1] = hi; return; }  // merge
    if (n >= 3) { if (hi > b[2]) b[2] = hi; return; }   // tripwire: never more than 3 ranges by construction
    a[n] = lo; b[n] = hi; ++n;
  }
  __device__ __forceinline__ uint32_t map(uint32_t it) const {
    uint32_t off = it;
#pragma unroll
    for (uint32_t r = 0; r < 3; ++r) {
      if (r < n) {
        const uint32_t len = b[r] - a[r];
        if (off < len) return a[r] + off;
        off -= len;
      }
    }
    return a[0];   // unreachable for it < total
  }
};

template<uint32_t CTA_Q, uint32_t CTA_K, uint32_t WARP_Q, uint32_t WARP_K, uint32_t head_dim,
         typename DTypeOut>
__global__ void qk_int_sv_f8_vdn_window_kernel(
    int8_t *__restrict__ Q, int8_t *__restrict__ K, int8_t *__restrict__ V, DTypeOut *__restrict__ O,
    float *__restrict__ Q_scale, float *__restrict__ K_scale, float *__restrict__ V_scale,
    const uint32_t qo_len, const uint32_t kv_len,
    const uint32_t stride_seq_q, const uint32_t stride_h_q,
    const uint32_t stride_seq_k, const uint32_t stride_h_k,
    const uint32_t stride_h_v, const uint32_t stride_d_v,
    const uint32_t stride_seq_o, const uint32_t stride_h_o,
    float sm_scale, const VdnWindowParams w)
{
  constexpr DataType DTypeQK = DataType::kInt8;
  static_assert(head_dim % 64 == 0, "head_dim must be a multiple of 64");
  static_assert(std::is_same<DTypeOut, half>::value || std::is_same<DTypeOut, nv_bfloat16>::value);
  static_assert(CTA_K % 64 == 0);

  constexpr uint32_t num_warps_q = CTA_Q / WARP_Q;
  constexpr uint32_t num_warps_k = CTA_K / WARP_K;
  constexpr uint32_t num_warps = num_warps_q * num_warps_k;
  constexpr uint32_t num_tiles_q = WARP_Q / MMA_QK_M;
  constexpr uint32_t num_tiles_k = WARP_K / MMA_QK_N;
  constexpr uint32_t num_tiles_qk_inner = head_dim / MMA_QK_K;
  constexpr uint32_t num_tiles_v = head_dim / MMA_SV_N;
  static_assert(num_warps_k == 1, "one K warp: the mask indexes rows per q warp only");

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
  const uint32_t nblk = div_ceil(kv_len, CTA_K);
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
  uint32_t V_smem_offset_mma = smem_V.get_permuted_offset(lane_id % 8 + (lane_id / 16) * 8, get_warp_idx_k<num_warps_q, num_warps_k>() * WARP_K / PACK_SIZE_V + (lane_id / 8) % 2);
  (void)V_smem_offset_mma;

  const uint32_t Q_idx_lane_base = bx * CTA_Q + get_warp_idx_q<num_warps_q, num_warps_k>() * WARP_Q + lane_id / 4;
  const uint32_t K_idx_lane_local = get_warp_idx_k<num_warps_q, num_warps_k>() * WARP_K + 2 * (lane_id % 4);
  const uint32_t Q_load_idx_lane_base = bx * CTA_Q + CTA_Q / num_warps * warp_id + lane_id / global_to_shared_line_lanes_QK;
  const uint32_t K_load_idx_lane_local = CTA_K / num_warps * warp_id + lane_id / global_to_shared_line_lanes_QK;

  // ---- which key blocks this CTA visits -----------------------------------
  BlockRanges br; br.n = 0; br.total = 0;
  {
    const uint32_t i0 = bx * CTA_Q;
    const uint32_t i1 = min(i0 + CTA_Q, qo_len) - 1;
    if (row_is_dense(w, i0) || row_is_dense(w, i1)) {
      br.push(0, nblk);
    } else {
      uint32_t lo0, hi0, lo1, hi1;
      row_window(w, i0, lo0, hi0);
      row_window(w, i1, lo1, hi1);
      const uint32_t lo = min(lo0, lo1), hi = max(hi0, hi1);
      const uint32_t L = w.tokens_per_frame, vs = w.video_start;
      br.push(0, div_ceil(vs + L, CTA_K));
      br.push((vs + lo * L) / CTA_K, div_ceil(vs + (hi + 1) * L, CTA_K));
      br.push((w.video_end - L) / CTA_K, nblk);
    }
    for (uint32_t r = 0; r < br.n; ++r) br.total += br.b[r] - br.a[r];
  }
  const uint32_t num_iterations = br.total;
  // Key blocks lying entirely inside a region every row of this CTA may see
  // need no element-wise mask: [0, g_end), [t_beg, kv_len) and the window
  // common to all the CTA's rows (the intersection of its two chunks' windows).
  const uint32_t g_end = (w.num_frames <= 2) ? kv_len : w.video_start + w.tokens_per_frame;
  const uint32_t t_beg = (w.num_frames <= 2) ? 0 : w.video_end - w.tokens_per_frame;
  // Only the CTA's INNER rows restrict anything: a CTA straddling frame 0 /
  // frame 1 (or frame F-2 / F-1) has dense rows that see everything AND inner
  // rows that do not, so the common window is that of its inner-row span.
  uint32_t cta_wlo = 0, cta_whi = kv_len;
  if (w.num_frames > 2) {
    const uint32_t i0 = bx * CTA_Q;
    const uint32_t i1 = min(i0 + CTA_Q, qo_len) - 1;
    const uint32_t j0 = max(i0, w.video_start + w.tokens_per_frame);
    const uint32_t j1 = min(i1, w.video_end - w.tokens_per_frame - 1);
    if (j0 <= j1) {
      uint32_t lo0, hi0, lo1, hi1;
      row_window(w, j0, lo0, hi0);
      row_window(w, j1, lo1, hi1);
      cta_wlo = w.video_start + max(lo0, lo1) * w.tokens_per_frame;
      cta_whi = w.video_start + (min(hi0, hi1) + 1) * w.tokens_per_frame;
    }
  }
  auto block_needs_mask = [&](uint32_t b) {
    const uint32_t k0 = b * CTA_K, k1 = k0 + CTA_K;   // [k0, k1)
    if (k1 > kv_len) return true;
    if (k1 <= g_end) return false;
    if (k0 >= t_beg) return false;
    return !(k0 >= cta_wlo && k1 <= cta_whi);
  };

  // ---- per-thread row masks: each thread owns 4 query rows ----------------
  //   row(fq, j) = Q_idx_lane_base + fq*16 + 8*j  (j = (k%4)/2 in the fragment)
  // Allowed keys for a row: [0, g_end) U [t_beg, kv_len) U [wlo, whi).
  uint32_t wlo[num_tiles_q][2], whi[num_tiles_q][2];
#pragma unroll
  for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
#pragma unroll
    for (uint32_t j = 0; j < 2; j++) {
      const uint32_t i = Q_idx_lane_base + fq * 16 + 8 * j;
      if (i >= qo_len || row_is_dense(w, i)) { wlo[fq][j] = 0; whi[fq][j] = kv_len; }
      else {
        uint32_t lo, hi; row_window(w, i, lo, hi);
        wlo[fq][j] = w.video_start + lo * w.tokens_per_frame;
        whi[fq][j] = w.video_start + (hi + 1) * w.tokens_per_frame;
      }
    }
  }
  auto apply_window_mask = [&](uint32_t K_idx_lane_base, float RSf[][num_tiles_k][8]) {
#pragma unroll
    for (uint32_t fq = 0; fq < num_tiles_q; fq++)
#pragma unroll
      for (uint32_t fk = 0; fk < num_tiles_k; fk++)
#pragma unroll
        for (uint32_t k = 0; k < 8; k++) {
          const uint32_t j = (k % 4) / 2;
          const uint32_t kv_idx = K_idx_lane_base + fk * 16 + 8 * (k / 4) + k % 2;
          const bool ok = kv_idx < kv_len
              && (kv_idx < g_end || kv_idx >= t_beg
                  || (kv_idx >= wlo[fq][j] && kv_idx < whi[fq][j]));
          RSf[fq][fk][k] = ok ? RSf[fq][fk][k] : -5000000.0f;
        }
  };

  auto load_K_block = [&](uint32_t blk) {
    int8_t* p = K_lane_base_ptr + blk * CTA_K * stride_seq_k;
    load_global_to_share<global_to_shared_line_lanes_QK, global_to_shared_copy_lines_per_warp_QK, QK_smem_iters_row, K_smem_iters_col, swizzle_mode_QK, QK_SMEM_STRIDE / PACK_SIZE_QK, CTA_K>(
      &p, K_smem_offset_load, stride_seq_k, smem_K, blk * CTA_K + K_load_idx_lane_local, kv_len);
    cp_async::commit_group();
  };
  auto load_V_block = [&](uint32_t blk) {
    int8_t* p = V_lane_base_ptr + blk * CTA_K;   // V is [D, padded_len]: a block is CTA_K columns
    load_fp8_V_global_to_share<global_to_shared_line_lanes_V, global_to_shared_copy_lines_per_warp_V, V_smem_iters_row, V_smem_iters_col, swizzle_mode_V, V_SMEM_STRIDE / PACK_SIZE_V, CTA_K>(
      &p, V_smem_offset_load, stride_d_v, smem_V);
    cp_async::commit_group();
  };

  // load Q with predicate
  load_global_to_share<global_to_shared_line_lanes_QK, global_to_shared_copy_lines_per_warp_QK, QK_smem_iters_row, Q_smem_iters_col, swizzle_mode_QK, QK_SMEM_STRIDE / PACK_SIZE_QK, CTA_Q>(
    &Q_lane_base_ptr, Q_smem_offset_load, stride_seq_q, smem_Q, Q_load_idx_lane_base, qo_len);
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

  uint32_t blk = br.map(0);
  load_K_block(blk);
  load_V_block(blk);

  for (uint32_t iter = 0; iter < num_iterations; iter++)
  {
    const bool has_next = (iter + 1 < num_iterations);
    const uint32_t next_blk = has_next ? br.map(iter + 1) : 0;

    // ensure K is ready (V of this block may still be in flight)
    cp_async::wait_group<1>();
    __syncthreads();

    if constexpr (num_tiles_qk_inner == 1)
      compute_int_qk<num_warps_q, num_warps_k, num_tiles_q, num_tiles_k, num_tiles_qk_inner, swizzle_mode_QK, QK_SMEM_STRIDE / PACK_SIZE_QK, DTypeQK>(smem_K, RS, RQ, K_smem_offset_mma);
    else
      compute_int_qk<num_warps_q, num_warps_k, num_tiles_q, num_tiles_k, num_tiles_qk_inner, swizzle_mode_QK, QK_SMEM_STRIDE / PACK_SIZE_QK, DTypeQK>(smem_Q, smem_K, RS, Q_smem_offset_mma, K_smem_offset_mma);

    const float dequant_scale = q_scale * K_scale[k_scale_base + blk];
    float RS_f32[num_tiles_q][num_tiles_k][8];
    if (block_needs_mask(blk)) {   // CTA-uniform branch
#pragma unroll
      for (uint32_t fq = 0; fq < num_tiles_q; fq++)
#pragma unroll
        for (uint32_t fk = 0; fk < num_tiles_k; fk++)
#pragma unroll
          for (uint32_t k = 0; k < 8; k++)
            RS_f32[fq][fk][k] = __int2float_rz(RS[fq][fk][k]) * dequant_scale;
      apply_window_mask(blk * CTA_K + K_idx_lane_local, RS_f32);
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
      if (O_load_idx_lane_base < qo_len) smem_O.store_128b(offset_O, O_lane_ptr);
      O_lane_ptr += (global_to_shared_line_lanes_O * PACK_SIZE_O);
      offset_O = smem_O.advance_offset_by_column<global_to_shared_line_lanes_O>(offset_O);
    }
    offset_O = smem_O.advance_offset_by_row<global_to_shared_copy_lines_per_warp_O>(offset_O - (O_smem_iters_row * global_to_shared_line_lanes_O));
    O_lane_ptr += ((global_to_shared_copy_lines_per_warp_O * stride_seq_o) - (O_smem_iters_row * global_to_shared_line_lanes_O * PACK_SIZE_O));
    O_load_idx_lane_base += global_to_shared_copy_lines_per_warp_O;
  }
}

}  // namespace vdn_window
