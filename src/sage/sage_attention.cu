#include "foxburrow/attention_plan.hpp"
// SageAttention2++ wrapper — see include/foxburrow/sage_attention.hpp.
//
// Ports thu-ml/SageAttention's sageattn_qk_int8_pv_fp8_cuda (sm89/sm120 path) to a
// plain C++ entry point: quantize Q,K → INT8 (per-warp + K-mean smoothing) and V →
// FP8 (per-channel, transpose+pad+permute), then run the fused INT8-QK/FP8-PV kernel
// with the fp32+fp16 two-level accumulate. 1:1 with core.py + quant.py for HND layout,
// smooth_k=true, smooth_v=false, per_warp granularity, no LSE.

#include "foxburrow/sage_attention.hpp"
#include "foxburrow/sage_resource_plan.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/reduction_plan.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/plan_operator.hpp"

#include "fused/fused.h"
#include "qattn/attn_cuda_sm89.h"
#include "qattn/vdn_window_attn.h"
#include "qattn/veda_attn.h"

#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>

#include <atomic>
#include <cmath>
#include <optional>
#include <span>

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
    if (device.is_meta()) {
        const auto* scope = MetaOperatorPlanningScope::current();
        TORCH_CHECK(scope, "Sage metadata hardware query requires a native planning scope");
        return sage_fp8_supported(torch::Device(torch::kCUDA, scope->cuda_index()));
    }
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
// `consume`: q_in, k_in and v_in are the caller's only use of those tensors
// and are RELEASED here as soon as each has been quantised, the way ComfyUI's
// int8 attention takes single-owner inputs (prequantize, then drop q/k/v):
// the kernel then runs with the int8/fp8 copies alone instead of holding the
// three bf16 originals beside them. Ignored when the LSE is wanted (its
// correction reads q).
std::pair<torch::Tensor, torch::Tensor>
sage_attn_impl(torch::Tensor& q_in, torch::Tensor& k_in,
               torch::Tensor& v_in, bool is_causal, double sm_scale_in,
               bool want_lse, bool consume = false, bool nhd = false)
{
    consume = consume && !want_lse;
    // nhd: q, k, v (and the output) are [B, L, H, D] -- token-major, the layout a
    // projection's [B, L, H*D] output already has -- read by stride with no transposes.
    TORCH_CHECK(!(nhd && want_lse), "Sage NHD attention does not return a log-sum-exp");
    const int seq_dim = nhd ? 1 : 2, head_index = nhd ? 2 : 1;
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
        if (nhd)
            return {foxburrow::managed_attention(
                        q_in.transpose(1, 2), k_in.transpose(1, 2), v_in.transpose(1, 2), /*attn_mask=*/{},
                        /*dropout_p=*/0.0, is_causal,
                        sm_scale_in > 0.0 ? std::optional<double>(sm_scale_in) : std::nullopt)
                        .transpose(1, 2).contiguous(),
                    torch::Tensor{}};
        if (!want_lse)
            return {foxburrow::managed_attention(
                        q_in, k_in, v_in, /*attn_mask=*/{}, /*dropout_p=*/0.0, is_causal,
                        // honour the caller's scale on the fallback too (the LSE
                        // branch below already did; this one silently dropped it)
                        sm_scale_in > 0.0 ? std::optional<double>(sm_scale_in) : std::nullopt),
                    torch::Tensor{}};
        // The flash kernel exposes its logsumexp (natural log, [B,H,L] fp32).
        return foxburrow::managed_flash_attention_lse(
            q_in, k_in, v_in, is_causal,
            sm_scale_in > 0.0 ? std::optional<double>(sm_scale_in) : std::nullopt);
    }

    if (q_in.is_meta()) {
        auto* scope = MetaOperatorPlanningScope::current();
        TORCH_CHECK(scope, "Sage metadata execution requires a native planning scope");
        using foxburrow::plan::align_up;
        using foxburrow::plan::ceildiv;
        // One "sage" operator use (§5.3): sizes as Dims (formulas inside a PlanTrace), the rest as flags.
        const auto b = fb::dim(q_in, 0), h = fb::dim(q_in, head_index), kh = fb::dim(k_in, head_index),
                   ql = fb::dim(q_in, seq_dim), kl = fb::dim(k_in, seq_dim), d = fb::dim(q_in, 3);
        plan::OperatorUseScope use("sage", {b, h, kh, ql, kl, d, fb::dim(v_in, 3)},
            {static_cast<std::int64_t>(q_in.scalar_type()), is_causal ? 1 : 0, want_lse ? 1 : 0});
        auto q = q_in.contiguous(), k = k_in.contiguous(), v = v_in.contiguous();
        const auto f32 = q.options().dtype(torch::kFloat32);
        const auto out_sizes = fb::shape(q);
        const auto out_options = q.options(), value_options = v.options();
        const auto mean = reduce_tensor(k, seq_dim, Fp32Reduction::Mean);
        const auto q8 = fb::empty(fb::shape(q), q.options().dtype(torch::kInt8));
        const auto k8 = fb::empty(fb::shape(k), k.options().dtype(torch::kInt8));
        const auto qs = fb::empty({b, h, ceildiv(ql, 128) * 4}, f32);
        const auto ks = fb::empty({b, kh, ceildiv(kl, 64)}, f32);
        // (the releases of a consuming call, where the execution makes them)
        if (consume) { q = torch::Tensor{}; q_in = torch::Tensor{}; k = torch::Tensor{}; k_in = torch::Tensor{}; }
        auto vt = nhd ? fb::empty({b, d, kh, align_up(kl, 64)}, value_options)
                      : fb::empty({b, kh, d, align_up(kl, 64)}, value_options);
        if (consume) { v = torch::Tensor{}; v_in = torch::Tensor{}; }
        const auto v8 = fb::empty(fb::shape(vt), value_options.dtype(c10::kFloat8_e4m3fn));
        const auto vs = fb::empty({b, kh, d}, f32);
        if (consume) vt = torch::Tensor{};
        const auto output = fb::empty(out_sizes, out_options);
        torch::Tensor lse;
        if (want_lse) {
            // (the head counts pinned: a guard, so a template never serves another grouping)
            const auto lse2 = fb::empty({b, h, ql}, f32);
            const auto expanded = h == kh ? mean : mean.repeat_interleave(h.value() / kh.value(), 1);
            const auto shift = fb::matmul(q.to(torch::kFloat32), expanded.to(torch::kFloat32).unsqueeze(-1))
                .squeeze(-1) * (sm_scale_in > 0 ? sm_scale_in : 1.0 / std::sqrt(d.scalar().as_double()));
            lse = lse2 * static_cast<float>(M_LN2) + shift;
        }
        return {output, lse};
    }

    TORCH_CHECK(q_in.dim() == 4 && k_in.dim() == 4 && v_in.dim() == 4 &&
                q_in.device() == k_in.device() && q_in.device() == v_in.device(),
                "Sage requires CUDA operands with the same device and rank");
    AttentionGeometry geometry;
    geometry.batch = q_in.size(0); geometry.heads = q_in.size(head_index);
    geometry.kv_heads = k_in.size(head_index);
    geometry.query_tokens = q_in.size(seq_dim); geometry.key_tokens = k_in.size(seq_dim);
    geometry.query_width = q_in.size(3); geometry.value_width = v_in.size(3);
    geometry.dtype = q_in.scalar_type(); geometry.causal = is_causal;
    const auto stage = StageResourcePlanScope::current();
    TORCH_CHECK(stage, "Sage execution requires a committed stage plan");
    bool declared = false;
    for (const auto& candidate : stage->sage_plans)
        if (candidate && candidate->matches(q_in.get_device(), geometry, want_lse)) { declared = true; break; }
    TORCH_CHECK(declared, "Sage attention geometry was omitted from the committed stage plan");
    auto* arena = fb::FbCudaAllocator::instance().arena(q_in.get_device());
    TORCH_CHECK(arena, "Sage has no physical device arena");
    auto device_claim = arena->device_claim();
    TORCH_CHECK(device_claim, "Sage device is unavailable");

    // The kernels require the calling thread's current CUDA device to be the tensors'
    // device (raw kernel launches with no stream arg → a wrong current device is a
    // cross-device launch / IMA). Mirror core.py's torch.cuda.set_device(v.device).
    const c10::cuda::CUDAGuard guard(v_in.device());

    // HND layout: [B, H, L, D] (seq_dim 2, heads 1), or NHD [B, L, H, D] (seq_dim 1, heads 2).
    const int kTensorLayout = nhd ? 0 : 1;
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
    const int64_t h_qo  = q.size(head_index);
    const int64_t qo_len = q.size(seq_dim);
    const int64_t h_kv  = k.size(head_index);
    const int64_t kv_len = k.size(seq_dim);

    auto f32 = q.options().dtype(torch::kFloat32);

    // ── Q,K → INT8, per-warp, with K-mean smoothing (smooth_k=true) ──────────────
    constexpr int BLKQ = 128, WARPQ = 32, BLKK = 64;
    // Per-(head,channel) K mean over the seq dim → [B, H_kv, D] (3-D; the fuse_sub_mean kernel
    // requires dim==3 and broadcasts it over seq internally).
    auto km = reduce_tensor(k, seq_dim, Fp32Reduction::Mean);   // [B, H_kv, D]  (q_per_kv==1 for Anima)

    auto q_int8  = torch::empty(q.sizes(), q.options().dtype(torch::kInt8));
    auto k_int8  = torch::empty(k.sizes(), k.options().dtype(torch::kInt8));
    auto q_scale = torch::empty({b, h_qo, ((qo_len + BLKQ - 1) / BLKQ) * (BLKQ / WARPQ)}, f32);
    auto k_scale = torch::empty({b, h_kv, (kv_len + BLKK - 1) / BLKK}, f32);

    const auto out_sizes = q.sizes().vec();
    const auto out_options = q.options(), value_options = v.options();
    quant_per_warp_int8_cuda(q, q_int8, q_scale, BLKQ, WARPQ, kTensorLayout);
    quant_per_block_int8_fuse_sub_mean_cuda(k, km, k_int8, k_scale, BLKK, kTensorLayout);
    // A consuming call lets each input go once its quantised copy exists
    // (stream order keeps the launched kernels ahead of any reuse).
    if (consume) { q = torch::Tensor{}; q_in = torch::Tensor{}; k = torch::Tensor{}; k_in = torch::Tensor{}; }

    // ── V → FP8 E4M3, per-channel, transpose+pad+permute (smooth_v=false) ────────
    // fp32+fp16 accumulate needs scale_max=2.25 (matches core.py's quant_v_scale_max).
    constexpr float kVScaleMax = 2.25f;
    const int64_t padded_len = ((kv_len + 63) / 64) * 64;
    // Transpose target: HND [B, H, D, padded]; NHD [B, D, H, padded] (as the VDN path's).
    auto v_tpp  = nhd ? torch::empty({b, head_dim, h_kv, padded_len}, value_options)
                      : torch::empty({b, h_kv, head_dim, padded_len}, value_options);
    transpose_pad_permute_cuda(v, v_tpp, kTensorLayout);
    if (consume) { v = torch::Tensor{}; v_in = torch::Tensor{}; }

    auto v_fp8   = torch::empty(v_tpp.sizes(), value_options.dtype(torch::kFloat8_e4m3fn));
    auto v_scale = torch::empty({b, h_kv, head_dim}, f32);
    scale_fuse_quant_cuda(v_tpp, v_fp8, v_scale, kv_len, kVScaleMax, kTensorLayout);
    if (consume) v_tpp = torch::Tensor{};

    // ── Fused INT8-QK / FP8-PV attention (fp32+fp16 "++" accumulate) ─────────────
    auto o = torch::empty(out_sizes, out_options);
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
        auto shift = fb::matmul(q.to(torch::kFloat32), kmq.to(torch::kFloat32).unsqueeze(-1))
                         .squeeze(-1) * sm_scale;               // [B, H, L] natural units
        lse = lse2 * static_cast<float>(M_LN2) + shift;
    }
    return {o, lse};
}
}  // namespace

torch::Tensor sage_attn_fp8(const torch::Tensor& q, const torch::Tensor& k,
                            const torch::Tensor& v, bool is_causal, double sm_scale)
{
    auto q_held = q, k_held = k, v_held = v;
    return sage_attn_impl(q_held, k_held, v_held, is_causal, sm_scale, /*want_lse=*/false).first;
}

torch::Tensor sage_attn_fp8_owned(torch::Tensor& q, torch::Tensor& k, torch::Tensor& v,
                                  bool is_causal, double sm_scale)
{
    return sage_attn_impl(q, k, v, is_causal, sm_scale, /*want_lse=*/false, /*consume=*/true).first;
}

torch::Tensor sage_attn_fp8_nhd(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                                bool is_causal, double sm_scale)
{
    auto q_held = q, k_held = k, v_held = v;
    return sage_attn_impl(q_held, k_held, v_held, is_causal, sm_scale, /*want_lse=*/false, /*consume=*/false,
                          /*nhd=*/true).first;
}

std::pair<torch::Tensor, torch::Tensor>
sage_attn_fp8_lse(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                  bool is_causal, double sm_scale)
{
    auto q_held = q, k_held = k, v_held = v;
    return sage_attn_impl(q_held, k_held, v_held, is_causal, sm_scale, /*want_lse=*/true);
}

torch::Tensor sage_attn_fp8_vdn_window(const torch::Tensor& q_in, const torch::Tensor& k_in,
                                       const torch::Tensor& v_in, const SageWindowSpec& spec,
                                       double sm_scale_in)
{
    TORCH_CHECK(sage_fp8_supported(v_in.device()),
                "sage_attn_fp8_vdn_window: FP8 unsupported on this card (caller must check)");
    // On the planning device every tensor below is declared exactly as the
    // real run allocates it, and no kernel is launched (as sage_attn_fp8_veda).
    const bool planning = q_in.is_meta();
    auto* scope = planning ? MetaOperatorPlanningScope::current() : nullptr;
    TORCH_CHECK(!planning || scope, "sage_attn_fp8_vdn_window: metadata execution requires a native planning scope");
    if (planning) {
        // The plan (design B11): the same tensors at the trace's Dims, and the work in the dense kernel's unit
        // (4 x heads x queries x keys x width) by each row's key set (the kernel's): a dense row (globals, both
        // anchor frames, the tail; every row of two frames or fewer) reads every key; an inner frame's row
        // reads the globals, both anchor frames and the tail, and the inner frames of its chunk window. The
        // frames and the window are plain (the loop's structure), the rows formulas.
        using foxburrow::plan::align_up;
        using foxburrow::plan::ceildiv;
        TORCH_CHECK(fb::rank(q_in) == 3, "sage_attn_fp8_vdn_window: [S,H,D] only");
        const auto S = fb::dim(q_in, 0), h = fb::dim(q_in, 1), head_dim = fb::dim(q_in, 2);
        const auto q = q_in.contiguous().unsqueeze(0), k = k_in.contiguous().unsqueeze(0), v = v_in.contiguous().unsqueeze(0);
        const auto f32 = q.options().dtype(torch::kFloat32);
        constexpr int BLKQ = 128, WARPQ = 32, BLKK = 64;
        const auto km = reduce_tensor(k, 1, Fp32Reduction::Mean);
        const auto q_int8 = fb::empty({1, S, h, head_dim}, q.options().dtype(torch::kInt8));
        const auto k_int8 = fb::empty({1, S, h, head_dim}, k.options().dtype(torch::kInt8));
        const auto q_scale = fb::empty({1, h, ceildiv(S, BLKQ) * (BLKQ / WARPQ)}, f32);
        const auto k_scale = fb::empty({1, h, ceildiv(S, BLKK)}, f32);
        const auto v_tpp = fb::empty({1, head_dim, h, align_up(S, 64)}, v.options());
        const auto v_fp8 = fb::empty({1, head_dim, h, align_up(S, 64)}, v.options().dtype(torch::kFloat8_e4m3fn));
        const auto v_scale = fb::empty({1, h, head_dim}, f32);
        auto o = fb::empty({1, S, h, head_dim}, q.options());
        const auto L = spec.tokens_per_frame, video_start = spec.video_start;
        const int64_t frames = spec.num_frames, chunk = std::max<int64_t>(1, spec.chunk);
        const int64_t radius = std::max<int64_t>(0, spec.radius);
        plan::Dim pairs = 0;
        if (frames <= 2) {
            pairs = S * S;
        } else {
            const auto dense_rows = video_start + L * 2 + (S - (video_start + L * frames));
            // (the same rows are every inner row's shared keys)
            int64_t window_frames = 0;
            for (int64_t f = 1; f + 1 < frames; ++f) {
                const int64_t c = f / chunk;
                const int64_t lo = c >= radius ? (c - radius) * chunk : 0;
                const int64_t hi = std::min<int64_t>((c + radius + 1) * chunk - 1, frames - 1);
                window_frames += std::max<int64_t>(0, std::min<int64_t>(hi, frames - 2) - std::max<int64_t>(lo, 1) + 1);
            }
            pairs = dense_rows * S + L * dense_rows * (frames - 2) + L * L * window_frames;
        }
        fb::count_work(pairs * h * head_dim * 4, 6);
        return o.squeeze(0);
    }
    std::optional<c10::cuda::CUDAGuard> guard;
    guard.emplace(v_in.device());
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

    VdnWindowParams w{};
    // (a run's Dims are plain numbers)
    const int64_t video_start = spec.video_start.value(), tokens_per_frame = spec.tokens_per_frame.value();
    w.video_start      = static_cast<uint32_t>(video_start);
    w.tokens_per_frame = static_cast<uint32_t>(tokens_per_frame);
    w.num_frames       = static_cast<uint32_t>(spec.num_frames);
    w.video_end        = static_cast<uint32_t>(video_start + spec.num_frames * tokens_per_frame);
    w.chunk            = static_cast<uint32_t>(std::max<int64_t>(1, spec.chunk));
    w.radius           = static_cast<uint32_t>(std::max<int64_t>(0, spec.radius));
    TORCH_CHECK(w.video_end <= static_cast<uint32_t>(S), "sage_attn_fp8_vdn_window: video past S");

    // Quantise ONCE for the whole sequence: same recipe as sage_attn_impl. The
    // smooth_k mean shift is a per-query constant across ALL keys, so the
    // single-pass softmax inside the kernel is exactly invariant to it (no LSE
    // leaves this kernel, so nothing to correct).
    constexpr int BLKQ = 128, WARPQ = 32, BLKK = 64;
    auto km = reduce_tensor(k, 1, Fp32Reduction::Mean);           // [1,H,D], a planned reduction
    auto q_int8 = torch::empty(q.sizes(), q.options().dtype(torch::kInt8));
    auto k_int8 = torch::empty(k.sizes(), k.options().dtype(torch::kInt8));
    auto q_scale = torch::empty({1, h, ((S + BLKQ - 1) / BLKQ) * (BLKQ / WARPQ)}, f32);
    auto k_scale = torch::empty({1, h, (S + BLKK - 1) / BLKK}, f32);
    constexpr float kVScaleMax = 2.25f;
    const int64_t padded_len = ((S + 63) / 64) * 64;
    auto v_tpp = torch::empty({1, head_dim, h, padded_len}, v.options());   // NHD target [1,D,H,padded]
    auto v_fp8 = torch::empty(v_tpp.sizes(), v.options().dtype(torch::kFloat8_e4m3fn));
    auto v_scale = torch::empty({1, h, head_dim}, f32);
    auto o = torch::empty(q.sizes(), q.options());
    quant_per_warp_int8_cuda(q, q_int8, q_scale, BLKQ, WARPQ, kTensorLayout);
    quant_per_block_int8_fuse_sub_mean_cuda(k, km, k_int8, k_scale, BLKK, kTensorLayout);
    transpose_pad_permute_cuda(v, v_tpp, kTensorLayout);
    scale_fuse_quant_cuda(v_tpp, v_fp8, v_scale, S, kVScaleMax, kTensorLayout);

    qk_int8_sv_f8_vdn_window_attn(q_int8, k_int8, v_fp8, o, q_scale, k_scale, v_scale, w, sm_scale, kTensorLayout);
    return o.squeeze(0);   // [S,H,D]
}

torch::Tensor sage_attn_fp8_veda(const torch::Tensor& q_in, const torch::Tensor& k_in,
                                 const torch::Tensor& v_in, const torch::Tensor& tile_index,
                                 const torch::Tensor& tile_count, const torch::Tensor& block_valid,
                                 int64_t num_video_tiles, int64_t seg1_width, double sm_scale_in)
{
    TORCH_CHECK(sage_fp8_supported(v_in.device()),
                "sage_attn_fp8_veda: FP8 unsupported on this card (caller must check)");
    // On the planning device every tensor below is declared exactly as the
    // real run allocates it, and no kernel is launched.
    const bool planning = q_in.is_meta();
    auto* scope = planning ? MetaOperatorPlanningScope::current() : nullptr;
    TORCH_CHECK(!planning || scope, "sage_attn_fp8_veda: metadata execution requires a native planning scope");
    if (planning) {
        // The plan (design B12): the same tensors at the trace's Dims (the tile count N and the list width
        // follow the planner's derived symbols), and the work in the dense kernel's unit (4 x heads x queries
        // x keys x width): a video query tile reads its listed tiles and the global ones, a global query tile
        // reads everything. The video tile count is the tile lists' second size.
        TORCH_CHECK(fb::rank(q_in) == 3, "sage_attn_fp8_veda: [N,H,D] only");
        const auto S = fb::dim(q_in, 0), h = fb::dim(q_in, 1), head_dim = fb::dim(q_in, 2);
        const auto q = q_in.contiguous(), k = k_in.contiguous(), v = v_in.contiguous();
        const auto f32 = q.options().dtype(torch::kFloat32);
        constexpr int BLKQ = 128, WARPQ = 32, BLKK = 64;
        const auto km = reduce_tensor(k.unsqueeze(0), 1, Fp32Reduction::Mean);
        const auto q_int8 = fb::empty({1, S, h, head_dim}, q.options().dtype(torch::kInt8));
        const auto k_int8 = fb::empty({1, S, h, head_dim}, k.options().dtype(torch::kInt8));
        const auto q_scale = fb::empty({1, h, plan::floordiv(S, BLKQ) * (BLKQ / WARPQ)}, f32);
        const auto k_scale = fb::empty({1, h, plan::floordiv(S, BLKK)}, f32);
        const auto v_tpp = fb::empty({1, head_dim, h, S}, v.options());
        const auto v_fp8 = fb::empty({1, head_dim, h, S}, v.options().dtype(torch::kFloat8_e4m3fn));
        const auto v_scale = fb::empty({1, h, head_dim}, f32);
        auto o = fb::empty({1, S, h, head_dim}, q.options());
        const auto tiles = plan::floordiv(S, 128), video = fb::dim(tile_index, 1), listed = fb::dim(tile_index, 2);
        const auto pairs = video * (listed + (tiles - video)) + (tiles - video) * tiles;
        fb::count_work(pairs * h * head_dim * (4 * 128 * 128), 6);
        return o.squeeze(0);
    }
    std::optional<c10::cuda::CUDAGuard> guard;
    guard.emplace(v_in.device());
    // Tile-ordered [N,H,D] IS the quantisers' NHD layout with B=1.
    constexpr int kTensorLayout = 0;   // NHD
    TORCH_CHECK(q_in.dim() == 3, "sage_attn_fp8_veda: [N,H,D] only");
    auto q = q_in.contiguous().unsqueeze(0), k = k_in.contiguous().unsqueeze(0), v = v_in.contiguous().unsqueeze(0);
    const int64_t S = q.size(1), h = q.size(2), head_dim = q.size(3);
    TORCH_CHECK(k.size(1) == S && v.size(1) == S, "sage_attn_fp8_veda: q/k/v share N");
    TORCH_CHECK(S % 128 == 0, "sage_attn_fp8_veda: N must be whole 128-row tiles");
    const float sm_scale = (sm_scale_in > 0.0)
        ? static_cast<float>(sm_scale_in)
        : static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)));
    auto f32 = q.options().dtype(torch::kFloat32);

    // Same recipe as sage_attn_impl. The smooth_k mean shift is a per-query
    // constant across ALL keys, so the single-pass softmax inside the kernel
    // is exactly invariant to it whichever keys a row keeps. The mean runs
    // over the padding slots too (repeats of a real row); that only changes which
    // constant is subtracted.
    constexpr int BLKQ = 128, WARPQ = 32, BLKK = 64;
    auto km = reduce_tensor(k, 1, Fp32Reduction::Mean);           // [1,H,D], a planned reduction
    auto q_int8 = torch::empty(q.sizes(), q.options().dtype(torch::kInt8));
    auto k_int8 = torch::empty(k.sizes(), k.options().dtype(torch::kInt8));
    auto q_scale = torch::empty({1, h, (S / BLKQ) * (BLKQ / WARPQ)}, f32);
    auto k_scale = torch::empty({1, h, S / BLKK}, f32);
    constexpr float kVScaleMax = 2.25f;
    auto v_tpp = torch::empty({1, head_dim, h, S}, v.options());   // NHD target [1,D,H,N]
    auto v_fp8 = torch::empty(v_tpp.sizes(), v.options().dtype(torch::kFloat8_e4m3fn));
    auto v_scale = torch::empty({1, h, head_dim}, f32);
    auto o = torch::empty(q.sizes(), q.options());
    quant_per_warp_int8_cuda(q, q_int8, q_scale, BLKQ, WARPQ, kTensorLayout);
    quant_per_block_int8_fuse_sub_mean_cuda(k, km, k_int8, k_scale, BLKK, kTensorLayout);
    transpose_pad_permute_cuda(v, v_tpp, kTensorLayout);
    scale_fuse_quant_cuda(v_tpp, v_fp8, v_scale, S, kVScaleMax, kTensorLayout);

    qk_int8_sv_f8_veda_attn(q_int8, k_int8, v_fp8, o, q_scale, k_scale, v_scale,
                            tile_index, tile_count, block_valid,
                            static_cast<int>(num_video_tiles), static_cast<int>(seg1_width), sm_scale);
    return o.squeeze(0);   // [N,H,D]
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


// The "sage" operator use: geometry [batch, heads, kv heads, query tokens, key tokens, query width, value
// width]; flags [dtype, causal, log-sum-exp]. It makes no workspaces of its own (its mean is a reduction use).
void register_sage_use() {
    plan::register_operator_kind("sage", [](int cuda_index, std::span<const std::int64_t> g,
                                            std::span<const std::int64_t> f) {
        if (g.size() != 7 || f.size() != 3) throw std::invalid_argument("sage use: malformed geometry");
        AttentionGeometry geometry;
        geometry.batch = g[0]; geometry.heads = g[1]; geometry.kv_heads = g[2];
        geometry.query_tokens = g[3]; geometry.key_tokens = g[4]; geometry.query_width = g[5];
        geometry.value_width = g[6];
        geometry.dtype = static_cast<c10::ScalarType>(f[0]); geometry.causal = f[1] != 0;
        const bool want_lse = f[2] != 0;
        const auto selected = prepare_sage_attention(cuda_index, geometry, want_lse);
        plan::PreparedUse use;
        use.compute_operations = 4.0 * static_cast<double>(g[0]) * static_cast<double>(g[1]) * static_cast<double>(g[3]) *
                                 static_cast<double>(g[4]) * static_cast<double>(g[5]);
        use.invocations = want_lse ? 18 : 10;
        use.attach = [selected](StageResourcePlan& plan) {
            auto& declarations = plan.sage_plans;
            if (std::find(declarations.begin(), declarations.end(), selected) == declarations.end())
                declarations.push_back(selected);
        };
        use.handle = selected;
        return use;
    });
}

}  // namespace foxburrow
