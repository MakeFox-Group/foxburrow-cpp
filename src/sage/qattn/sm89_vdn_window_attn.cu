// Launcher for the block-sparse VDN window kernel (qk_int_sv_f8_vdn_window_sm89.cuh).

#include <ATen/cuda/CUDAContext.h>

#include "vdn_window_attn.h"
#include "qk_int_sv_f8_vdn_window_sm89.cuh"

void qk_int8_sv_f8_vdn_window_attn(torch::Tensor query, torch::Tensor key, torch::Tensor value,
                                   torch::Tensor output, torch::Tensor query_scale,
                                   torch::Tensor key_scale, torch::Tensor value_scale,
                                   const VdnWindowParams& w, float sm_scale, int tensor_layout)
{
  CHECK_CUDA(query); CHECK_CUDA(key); CHECK_CUDA(value); CHECK_CUDA(output);
  CHECK_CUDA(query_scale); CHECK_CUDA(key_scale); CHECK_CUDA(value_scale);
  CHECK_LASTDIM_CONTIGUOUS(query); CHECK_LASTDIM_CONTIGUOUS(key);
  CHECK_CONTIGUOUS(value); CHECK_LASTDIM_CONTIGUOUS(output);
  CHECK_CONTIGUOUS(query_scale); CHECK_CONTIGUOUS(key_scale); CHECK_CONTIGUOUS(value_scale);
  CHECK_DTYPE(query, torch::kInt8); CHECK_DTYPE(key, torch::kInt8);
  CHECK_DTYPE(query_scale, torch::kFloat32); CHECK_DTYPE(key_scale, torch::kFloat32);
  CHECK_DTYPE(value_scale, torch::kFloat32);
  CHECK_DIMS(query, 4); CHECK_DIMS(key, 4); CHECK_DIMS(value, 4); CHECK_DIMS(output, 4);
  CHECK_DIMS(query_scale, 3); CHECK_DIMS(key_scale, 3); CHECK_DIMS(value_scale, 3);

  const int batch_size = query.size(0);
  TORCH_CHECK(batch_size == 1, "vdn window attention: batch must be 1");
  const int head_dim = query.size(3);
  // tensor_layout 1 (HND): q/k/o [1,H,S,D], v [1,H,D,padded]
  // tensor_layout 0 (NHD): q/k/o [1,S,H,D], v [1,D,H,padded]   (the sage quantisers' layout 0)
  const bool hnd = tensor_layout == 1;
  const int num_heads = hnd ? query.size(1) : query.size(2);
  const int qo_len    = hnd ? query.size(2) : query.size(1);
  const int kv_len    = hnd ? key.size(2)   : key.size(1);
  TORCH_CHECK(qo_len == kv_len, "vdn window attention: q and k must share the sequence");
  if (hnd) {
    CHECK_SHAPE(key, batch_size, num_heads, kv_len, head_dim);
    CHECK_SHAPE(output, batch_size, num_heads, qo_len, head_dim);
    TORCH_CHECK(value.size(1) == num_heads && value.size(2) == head_dim, "vdn window attention: v [1,H,D,padded]");
  } else {
    CHECK_SHAPE(key, batch_size, kv_len, num_heads, head_dim);
    CHECK_SHAPE(output, batch_size, qo_len, num_heads, head_dim);
    TORCH_CHECK(value.size(1) == head_dim && value.size(2) == num_heads, "vdn window attention: v [1,D,H,padded]");
  }
  const int stride_seq_q = hnd ? query.stride(2) : query.stride(1), stride_h_q = hnd ? query.stride(1) : query.stride(2);
  const int stride_seq_k = hnd ? key.stride(2)   : key.stride(1),   stride_h_k = hnd ? key.stride(1)   : key.stride(2);
  const int stride_h_v   = hnd ? value.stride(1) : value.stride(2), stride_d_v = hnd ? value.stride(2) : value.stride(1);
  const int stride_seq_o = hnd ? output.stride(2) : output.stride(1), stride_h_o = hnd ? output.stride(1) : output.stride(2);

  const auto output_dtype = output.scalar_type();

  DISPATCH_HEAD_DIM(head_dim, HEAD_DIM, {
    DISPATCH_PYTORCH_DTYPE_TO_CTYPE_FP16(output_dtype, DTypeOut, {
      constexpr int CTA_Q = 128, CTA_K = 64, WARP_Q = 32, WARP_K = 64;
      TORCH_CHECK(value.size(3) >= div_ceil(kv_len, CTA_K) * CTA_K, "vdn window attention: V not padded");
      CHECK_SHAPE(query_scale, batch_size, num_heads, div_ceil(qo_len, CTA_Q) * (CTA_Q / WARP_Q));
      CHECK_SHAPE(key_scale, batch_size, num_heads, div_ceil(kv_len, CTA_K) * (CTA_K / WARP_K));
      CHECK_SHAPE(value_scale, batch_size, num_heads, head_dim);

      size_t smem_max = std::max(CTA_Q * HEAD_DIM * sizeof(int8_t) + CTA_K * HEAD_DIM * sizeof(int8_t) + CTA_K * HEAD_DIM * sizeof(int8_t),
                                 CTA_Q * HEAD_DIM * sizeof(half));
      auto kernel_func = vdn_window::qk_int_sv_f8_vdn_window_kernel<CTA_Q, CTA_K, WARP_Q, WARP_K, HEAD_DIM, DTypeOut>;
      cudaFuncSetAttribute(kernel_func, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_max);

      dim3 grid(div_ceil(qo_len, CTA_Q), num_heads, 1);
      dim3 block(32, (CTA_Q / WARP_Q) * (CTA_K / WARP_K));
      kernel_func<<<grid, block, smem_max, at::cuda::getCurrentCUDAStream()>>>(
        query.data_ptr<int8_t>(), key.data_ptr<int8_t>(),
        reinterpret_cast<int8_t*>(value.data_ptr()),
        reinterpret_cast<DTypeOut*>(output.data_ptr()),
        reinterpret_cast<float*>(query_scale.data_ptr()),
        reinterpret_cast<float*>(key_scale.data_ptr()),
        reinterpret_cast<float*>(value_scale.data_ptr()),
        qo_len, kv_len,
        stride_seq_q, stride_h_q, stride_seq_k, stride_h_k,
        stride_h_v, stride_d_v, stride_seq_o, stride_h_o,
        sm_scale, w);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
  });
}
