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
#include "qattn/vdn_window_attn.h"

#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>

#include <atomic>
#include <cmath>

namespace foxburrow {

// (sage_available REMOVED — declared and defined, zero call sites.)

namespace {

// Per-device compute capability cache. 0 = not yet probed. Indexed by CUDA
// device ordinal; anything outside the table is reported unsupported rather
// than guessed.
constexpr int kSageMaxDevices = 32;
std::atomic<int> g_sage_cc[kSageMaxDevices];
std::atomic<bool> g_sage_warned[kSageMaxDevices];

}  // namespace

bool sage_fp8_supported(const torch::Device& device)
{
    if (!device.is_cuda()) return false;

    int idx = device.index();
    if (idx < 0 && cudaGetDevice(&idx) != cudaSuccess) return false;
    if (idx < 0 || idx >= kSageMaxDevices) return false;

    int cc = g_sage_cc[idx].load(std::memory_order_relaxed);
    if (cc == 0) {
        cudaDeviceProp props{};
        if (cudaGetDeviceProperties(&props, idx) != cudaSuccess) {
            // Probe failed: report unsupported. Falling back to SDPA costs
            // throughput; guessing "supported" costs the card.
            return false;
        }
        cc = props.major * 10 + props.minor;
        g_sage_cc[idx].store(cc, std::memory_order_relaxed);
    }

    // sm_89 (Ada) introduced FP8 E4M3 tensor-core support; sm_90/sm_120 keep it.
    return cc >= 89;
}

namespace {
std::pair<torch::Tensor, torch::Tensor>
sage_attn_impl(const torch::Tensor& q_in, const torch::Tensor& k_in,
               const torch::Tensor& v_in, bool is_causal, double sm_scale_in,
               bool want_lse)
{
    // HARDWARE GATE — must come before any kernel launch. See the header: an FP8
    // launch on a pre-Ada card is a sticky context fault that costs the whole GPU
    // until restart, so this is checked here as well as by callers.
    if (!sage_fp8_supported(v_in.device())) {
        const int idx = v_in.device().is_cuda() ? v_in.device().index() : -1;
        if (idx >= 0 && idx < kSageMaxDevices
            && !g_sage_warned[idx].exchange(true, std::memory_order_relaxed)) {
            spdlog::info("[cuda:{}] sage-attn: FP8 unsupported on this card "
                         "(needs sm_89+) — using bf16/fp16 SDPA instead", idx);
        }
        if (!want_lse)
            return {at::scaled_dot_product_attention(
                        q_in, k_in, v_in, /*attn_mask=*/{}, /*dropout_p=*/0.0, is_causal,
                        // honour the caller's scale on the fallback too (the LSE
                        // branch below already did; this one silently dropped it)
                        sm_scale_in > 0.0 ? std::optional<double>(sm_scale_in) : std::nullopt),
                    torch::Tensor{}};
        // The flash kernel exposes its logsumexp (natural log, [B,H,L] fp32).
        auto r = at::_scaled_dot_product_flash_attention(
            q_in.contiguous(), k_in.contiguous(), v_in.contiguous(),
            /*dropout_p=*/0.0, is_causal, /*return_debug_mask=*/false,
            sm_scale_in > 0.0 ? std::optional<double>(sm_scale_in) : std::nullopt);
        return {std::get<0>(r), std::get<1>(r).to(torch::kFloat32)};
    }

    // The kernels require the calling thread's current CUDA device to be the tensors'
    // device (raw kernel launches with no stream arg → a wrong current device is a
    // cross-device launch / IMA). Mirror core.py's torch.cuda.set_device(v.device).
    const c10::cuda::CUDAGuard guard(v_in.device());

    // HND layout: [B, H, L, D]. seq_dim=2, nh_dim=1.
    constexpr int kTensorLayout  = 1;   // HND
    constexpr int kQkQuantGran   = 2;   // per_warp
    const int     kReturnLse     = want_lse ? 1 : 0;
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
    auto lse2 = qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf(
        q_int8, k_int8, v_fp8, o, q_scale, k_scale, v_scale,
        kTensorLayout, is_causal_i, kQkQuantGran, sm_scale, kReturnLse);
    // The kernel keeps its running max and sum in the LOG2 domain (it folds
    // log2(e) into sm_scale and writes log2(d) + m); convert to natural log so
    // callers can merge partials from any backend the same way.
    //
    // AND UNDO THE K-MEAN SMOOTHING. The kernel attends q against (k - mean(k))
    // (smooth_k): the softmax is invariant to that per-query constant shift,
    // so the OUTPUT is right, but the log-sum-exp is not -- it is lower by
    // q . mean(k) * sm_scale for every row. Two partials over different key
    // sets have different means, so merging their raw LSEs weights them
    // wrongly; on real H3 keys (large shared mean) the error was enough to
    // change what the video contained, while random zero-mean test keys hid it
    // completely. Add the shift back so the LSE is that of the true scores.
    torch::Tensor lse;
    if (want_lse) {
        auto kmq = km;                                          // [B, H_kv, D]
        if (h_qo != h_kv) kmq = km.repeat_interleave(h_qo / h_kv, /*dim=*/1);
        auto shift = torch::matmul(q.to(torch::kFloat32), kmq.to(torch::kFloat32).unsqueeze(-1))
                         .squeeze(-1) * sm_scale;               // [B, H, L] natural units
        lse = lse2 * static_cast<float>(M_LN2) + shift;
    }
    return {o, lse};
}
}  // namespace

torch::Tensor sage_attn_fp8(const torch::Tensor& q, const torch::Tensor& k,
                            const torch::Tensor& v, bool is_causal, double sm_scale)
{
    return sage_attn_impl(q, k, v, is_causal, sm_scale, /*want_lse=*/false).first;
}

std::pair<torch::Tensor, torch::Tensor>
sage_attn_fp8_lse(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                  bool is_causal, double sm_scale)
{
    return sage_attn_impl(q, k, v, is_causal, sm_scale, /*want_lse=*/true);
}

torch::Tensor sage_attn_fp8_vdn_window(const torch::Tensor& q_in, const torch::Tensor& k_in,
                                       const torch::Tensor& v_in, const SageWindowSpec& spec,
                                       double sm_scale_in)
{
    TORCH_CHECK(sage_fp8_supported(v_in.device()),
                "sage_attn_fp8_vdn_window: FP8 unsupported on this card (caller must check)");
    const c10::cuda::CUDAGuard guard(v_in.device());
    // Token-major in and out: [S,H,D] IS the quantisers' NHD layout with B=1
    // (unsqueeze, no copy), and the attention kernel reads by stride, so the
    // three [S,H,D] -> [H,S,D] transposes the HND form needed (1.8 ms at 15 s)
    // and the transpose back of the output are gone.
    constexpr int kTensorLayout = 0;   // NHD
    TORCH_CHECK(q_in.dim() == 3, "sage_attn_fp8_vdn_window: [S,H,D] only");
    auto q = q_in.contiguous().unsqueeze(0), k = k_in.contiguous().unsqueeze(0), v = v_in.contiguous().unsqueeze(0);
    const int64_t S = q.size(1), h = q.size(2), head_dim = q.size(3);
    TORCH_CHECK(k.size(1) == S && v.size(1) == S, "sage_attn_fp8_vdn_window: q/k/v share S");
    const float sm_scale = (sm_scale_in > 0.0)
        ? static_cast<float>(sm_scale_in)
        : static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)));
    auto f32 = q.options().dtype(torch::kFloat32);

    // Quantise ONCE for the whole sequence: same recipe as sage_attn_impl. The
    // smooth_k mean shift is a per-query constant across ALL keys, so the
    // single-pass softmax inside the kernel is exactly invariant to it (no LSE
    // leaves this kernel, so nothing to correct).
    constexpr int BLKQ = 128, WARPQ = 32, BLKK = 64;
    auto km = k.mean(1, false);                                   // [1,H,D]
    auto q_int8 = torch::empty(q.sizes(), q.options().dtype(torch::kInt8));
    auto k_int8 = torch::empty(k.sizes(), k.options().dtype(torch::kInt8));
    auto q_scale = torch::empty({1, h, ((S + BLKQ - 1) / BLKQ) * (BLKQ / WARPQ)}, f32);
    auto k_scale = torch::empty({1, h, (S + BLKK - 1) / BLKK}, f32);
    quant_per_warp_int8_cuda(q, q_int8, q_scale, BLKQ, WARPQ, kTensorLayout);
    quant_per_block_int8_fuse_sub_mean_cuda(k, km, k_int8, k_scale, BLKK, kTensorLayout);
    constexpr float kVScaleMax = 2.25f;
    const int64_t padded_len = ((S + 63) / 64) * 64;
    auto v_tpp = torch::empty({1, head_dim, h, padded_len}, v.options());   // NHD target [1,D,H,padded]
    transpose_pad_permute_cuda(v, v_tpp, kTensorLayout);
    auto v_fp8 = torch::empty(v_tpp.sizes(), v.options().dtype(torch::kFloat8_e4m3fn));
    auto v_scale = torch::empty({1, h, head_dim}, f32);
    scale_fuse_quant_cuda(v_tpp, v_fp8, v_scale, S, kVScaleMax, kTensorLayout);

    VdnWindowParams w{};
    w.video_start      = static_cast<uint32_t>(spec.video_start);
    w.tokens_per_frame = static_cast<uint32_t>(spec.tokens_per_frame);
    w.num_frames       = static_cast<uint32_t>(spec.num_frames);
    w.video_end        = static_cast<uint32_t>(spec.video_start + spec.num_frames * spec.tokens_per_frame);
    w.chunk            = static_cast<uint32_t>(std::max<int64_t>(1, spec.chunk));
    w.radius           = static_cast<uint32_t>(std::max<int64_t>(0, spec.radius));
    TORCH_CHECK(w.video_end <= static_cast<uint32_t>(S), "sage_attn_fp8_vdn_window: video past S");

    auto o = torch::empty(q.sizes(), q.options());
    qk_int8_sv_f8_vdn_window_attn(q_int8, k_int8, v_fp8, o, q_scale, k_scale, v_scale, w, sm_scale, kTensorLayout);
    return o.squeeze(0);   // [S,H,D]
}

torch::Tensor merge_attention_partials(const torch::Tensor& o1, const torch::Tensor& l1,
                                       const torch::Tensor& o2, const torch::Tensor& l2)
{
    // o = o2 + (o1 - o2) * t, t = w1 / (w1 + w2) = sigmoid(l1 - l2): the blend
    // weight is computed in fp32 on the small [B,H,L] tensors and the blend
    // itself is ONE fused lerp over the big outputs in their own dtype. The
    // rounding is one bf16 ulp of the result, the same class as the kernel's
    // own output rounding; the fp32-promote-and-divide spelling walked the two
    // ~0.9 GB outputs six times.
    auto t = torch::sigmoid(l1 - l2).unsqueeze(-1).to(o1.scalar_type());   // [B,H,L,1]
    return torch::lerp(o2, o1, t);
}

}  // namespace foxburrow
