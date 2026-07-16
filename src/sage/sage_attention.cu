// SageAttention2++ wrapper — see include/foxburrow/sage_attention.hpp.
//
// Ports thu-ml/SageAttention's sageattn_qk_int8_pv_fp8_cuda (sm89/sm120 path) to a
// plain C++ entry point: quantize Q,K → INT8 (per-warp + K-mean smoothing) and V →
// FP8 (per-channel, transpose+pad+permute), then run the fused INT8-QK/FP8-PV kernel
// with the fp32+fp16 two-level accumulate. 1:1 with core.py + quant.py for HND layout,
// smooth_k=true, smooth_v=false, per_warp granularity, no LSE.

#include "foxburrow/sage_attention.hpp"

#include "fused/fused.h"
#include "qattn/attn_cuda_sm89.h"

#include <c10/cuda/CUDAGuard.h>

#include <cmath>

namespace foxburrow {

// (sage_available REMOVED — declared and defined, zero call sites.)

torch::Tensor sage_attn_fp8(const torch::Tensor& q_in,
                            const torch::Tensor& k_in,
                            const torch::Tensor& v_in,
                            bool   is_causal,
                            double sm_scale_in)
{
    // The kernels require the calling thread's current CUDA device to be the tensors'
    // device (raw kernel launches with no stream arg → a wrong current device is a
    // cross-device launch / IMA). Mirror core.py's torch.cuda.set_device(v.device).
    const c10::cuda::CUDAGuard guard(v_in.device());

    // HND layout: [B, H, L, D]. seq_dim=2, nh_dim=1.
    constexpr int kTensorLayout  = 1;   // HND
    constexpr int kQkQuantGran   = 2;   // per_warp
    constexpr int kReturnLse     = 0;
    const int     is_causal_i    = is_causal ? 1 : 0;

    // Kernels want a contiguous last dim; be defensive (RoPE/RMSNorm upstream may leave strides).
    auto q = q_in.contiguous();
    auto k = k_in.contiguous();
    auto v = v_in.contiguous();

    const int64_t head_dim = q.size(-1);
    const float sm_scale = (sm_scale_in > 0.0)
        ? static_cast<float>(sm_scale_in)
        : static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)));

    const int64_t b     = q.size(0);
    const int64_t h_qo  = q.size(1);
    const int64_t qo_len = q.size(2);
    const int64_t h_kv  = k.size(1);
    const int64_t kv_len = k.size(2);

    auto f32 = q.options().dtype(torch::kFloat32);

    // ── Q,K → INT8, per-warp, with K-mean smoothing (smooth_k=true) ──────────────
    constexpr int BLKQ = 128, WARPQ = 32, BLKK = 64;
    // Per-(head,channel) K mean over the seq dim → [B, H_kv, D] (3-D; the fuse_sub_mean kernel
    // requires dim==3 and broadcasts it over seq internally).
    auto km = k.mean(/*dim=*/2, /*keepdim=*/false);         // [B, H_kv, D]  (q_per_kv==1 for Anima)

    auto q_int8  = torch::empty(q.sizes(), q.options().dtype(torch::kInt8));
    auto k_int8  = torch::empty(k.sizes(), k.options().dtype(torch::kInt8));
    auto q_scale = torch::empty({b, h_qo, ((qo_len + BLKQ - 1) / BLKQ) * (BLKQ / WARPQ)}, f32);
    auto k_scale = torch::empty({b, h_kv, (kv_len + BLKK - 1) / BLKK}, f32);

    quant_per_warp_int8_cuda(q, q_int8, q_scale, BLKQ, WARPQ, kTensorLayout);
    quant_per_block_int8_fuse_sub_mean_cuda(k, km, k_int8, k_scale, BLKK, kTensorLayout);

    // ── V → FP8 E4M3, per-channel, transpose+pad+permute (smooth_v=false) ────────
    // fp32+fp16 accumulate needs scale_max=2.25 (matches core.py's quant_v_scale_max).
    constexpr float kVScaleMax = 2.25f;
    const int64_t padded_len = ((kv_len + 63) / 64) * 64;
    auto v_tpp  = torch::empty({b, h_kv, head_dim, padded_len}, v.options());  // HND transpose target
    transpose_pad_permute_cuda(v, v_tpp, kTensorLayout);

    auto v_fp8   = torch::empty(v_tpp.sizes(), v.options().dtype(torch::kFloat8_e4m3fn));
    auto v_scale = torch::empty({b, h_kv, head_dim}, f32);
    scale_fuse_quant_cuda(v_tpp, v_fp8, v_scale, kv_len, kVScaleMax, kTensorLayout);

    // ── Fused INT8-QK / FP8-PV attention (fp32+fp16 "++" accumulate) ─────────────
    auto o = torch::empty(q.sizes(), q.options());
    qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf(
        q_int8, k_int8, v_fp8, o, q_scale, k_scale, v_scale,
        kTensorLayout, is_causal_i, kQkQuantGran, sm_scale, kReturnLse);
    return o;
}

}  // namespace foxburrow
