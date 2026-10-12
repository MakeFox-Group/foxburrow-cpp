// Launcher for the Veda block-sparse kernel (qk_int_sv_f8_veda_sm89.cuh).

#include <ATen/cuda/CUDAContext.h>

#include "veda_attn.h"
#include "qk_int_sv_f8_veda_sm89.cuh"

void qk_int8_sv_f8_veda_attn(torch::Tensor query, torch::Tensor key, torch::Tensor value,
                             torch::Tensor output, torch::Tensor query_scale,
                             torch::Tensor key_scale, torch::Tensor value_scale,
                             torch::Tensor tile_index, torch::Tensor tile_count,
                             torch::Tensor block_valid, int num_video_tiles,
                             int seg1_width, float sm_scale)
{
  CHECK_CUDA(query); CHECK_CUDA(key); CHECK_CUDA(value); CHECK_CUDA(output);
  CHECK_CUDA(query_scale); CHECK_CUDA(key_scale); CHECK_CUDA(value_scale);
  CHECK_CUDA(tile_index); CHECK_CUDA(tile_count); CHECK_CUDA(block_valid);
  CHECK_LASTDIM_CONTIGUOUS(query); CHECK_LASTDIM_CONTIGUOUS(key);
  CHECK_CONTIGUOUS(value); CHECK_LASTDIM_CONTIGUOUS(output);
  CHECK_CONTIGUOUS(query_scale); CHECK_CONTIGUOUS(key_scale); CHECK_CONTIGUOUS(value_scale);
  CHECK_CONTIGUOUS(tile_index); CHECK_CONTIGUOUS(tile_count); CHECK_CONTIGUOUS(block_valid);
  CHECK_DTYPE(query, torch::kInt8); CHECK_DTYPE(key, torch::kInt8);
  CHECK_DTYPE(query_scale, torch::kFloat32); CHECK_DTYPE(key_scale, torch::kFloat32);
  CHECK_DTYPE(value_scale, torch::kFloat32);
  CHECK_DTYPE(tile_index, torch::kInt32); CHECK_DTYPE(tile_count, torch::kInt32);
  CHECK_DTYPE(block_valid, torch::kInt32);
  CHECK_DIMS(query, 4); CHECK_DIMS(key, 4); CHECK_DIMS(value, 4); CHECK_DIMS(output, 4);
  CHECK_DIMS(query_scale, 3); CHECK_DIMS(key_scale, 3); CHECK_DIMS(value_scale, 3);
  CHECK_DIMS(tile_index, 3); CHECK_DIMS(tile_count, 2); CHECK_DIMS(block_valid, 1);

  // NHD: q/k/o [1,S,H,D], v [1,D,H,S]
  TORCH_CHECK(query.size(0) == 1, "veda attention: batch must be 1");
  const int seq_len   = query.size(1);
  const int num_heads = query.size(2);
  const int head_dim  = query.size(3);
  constexpr int CTA_Q = 128, CTA_K = 64, WARP_Q = 32, WARP_K = 64;
  TORCH_CHECK(seq_len > 0 && seq_len % CTA_Q == 0, "veda attention: the sequence must be whole 128-row tiles");
  CHECK_SHAPE(key, 1, seq_len, num_heads, head_dim);
  CHECK_SHAPE(output, 1, seq_len, num_heads, head_dim);
  CHECK_SHAPE(value, 1, head_dim, num_heads, seq_len);
  const int num_q_tiles = seq_len / CTA_Q;
  const int num_k_blocks = seq_len / CTA_K;
  TORCH_CHECK(num_video_tiles > 0 && num_video_tiles <= num_q_tiles,
              "veda attention: num_video_tiles out of range");
  CHECK_SHAPE(query_scale, 1, num_heads, num_q_tiles * (CTA_Q / WARP_Q));
  CHECK_SHAPE(key_scale, 1, num_heads, num_k_blocks * (CTA_K / WARP_K));
  CHECK_SHAPE(value_scale, 1, num_heads, head_dim);
  TORCH_CHECK(tile_index.size(0) == num_heads && tile_index.size(1) == num_video_tiles,
              "veda attention: tile_index must be [H, num_video_tiles, list_width]");
  CHECK_SHAPE(tile_count, num_heads, num_video_tiles);
  CHECK_SHAPE(block_valid, num_k_blocks);
  const int list_width = tile_index.size(2);
  // Each prefix length travels in 16 bits.
  TORCH_CHECK(list_width > 0 && list_width < 65536 && seg1_width >= 0 && seg1_width <= list_width,
              "veda attention: bad tile list widths");

  const int stride_seq_q = query.stride(1), stride_h_q = query.stride(2);
  const int stride_seq_k = key.stride(1),   stride_h_k = key.stride(2);
  const int stride_h_v   = value.stride(2), stride_d_v = value.stride(1);
  const int stride_seq_o = output.stride(1), stride_h_o = output.stride(2);

  const auto output_dtype = output.scalar_type();

  DISPATCH_HEAD_DIM(head_dim, HEAD_DIM, {
    DISPATCH_PYTORCH_DTYPE_TO_CTYPE_FP16(output_dtype, DTypeOut, {
      size_t smem_max = std::max(CTA_Q * HEAD_DIM * sizeof(int8_t) + CTA_K * HEAD_DIM * sizeof(int8_t) + CTA_K * HEAD_DIM * sizeof(int8_t),
                                 CTA_Q * HEAD_DIM * sizeof(half));
      auto kernel_func = veda_sparse::qk_int_sv_f8_veda_kernel<CTA_Q, CTA_K, WARP_Q, WARP_K, HEAD_DIM, DTypeOut>;
      cudaFuncSetAttribute(kernel_func, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_max);

      dim3 grid(num_q_tiles, num_heads, 1);
      dim3 block(32, (CTA_Q / WARP_Q) * (CTA_K / WARP_K));
      kernel_func<<<grid, block, smem_max, at::cuda::getCurrentCUDAStream()>>>(
        query.data_ptr<int8_t>(), key.data_ptr<int8_t>(),
        reinterpret_cast<int8_t*>(value.data_ptr()),
        reinterpret_cast<DTypeOut*>(output.data_ptr()),
        reinterpret_cast<float*>(query_scale.data_ptr()),
        reinterpret_cast<float*>(key_scale.data_ptr()),
        reinterpret_cast<float*>(value_scale.data_ptr()),
        tile_index.data_ptr<int32_t>(), tile_count.data_ptr<int32_t>(),
        block_valid.data_ptr<int32_t>(),
        seq_len, num_video_tiles, list_width, seg1_width,
        stride_seq_q, stride_h_q, stride_seq_k, stride_h_k,
        stride_h_v, stride_d_v, stride_seq_o, stride_h_o,
        sm_scale);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
  });
}
