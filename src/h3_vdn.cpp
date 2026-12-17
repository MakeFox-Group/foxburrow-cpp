#include "foxburrow/reduction_plan.hpp"
#include "foxburrow/weights.hpp"
#include "foxburrow/attention_plan.hpp"
#include "foxburrow/h3_vdn.hpp"
#include "foxburrow/model_source.hpp"
#include "foxburrow/minimax_h3_dit.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/weight_source.hpp"
#include "foxburrow/sage_attention.hpp"
#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/fp8_native.hpp"
#include "foxburrow/h3_vdn_kernels.hpp"
#include "foxburrow/plan_access.hpp"

#include <ATen/ATen.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>

namespace foxburrow {

namespace {
thread_local H3VdnCtx* tls_vdn = nullptr;

// F.normalize(x, dim=-1, eps=1e-6): x / max(||x||_2, eps). The norm is
// accumulated in fp32 and the result rounded once to the input dtype -- the
// reference's compiled inference kernel does the same.
// The norm is accumulated in fp32 by vector_norm without materialising an fp32
// copy of x; one bf16 multiply-by-reciprocal follows. Same rounding class as
// the reference's compiled kernel (norm exact-ish, one store rounding).
torch::Tensor l2norm_last(const torch::Tensor& x) {
    auto n = torch::linalg_vector_norm(x, 2, /*dim=*/-1, /*keepdim=*/true, torch::kFloat32)
                 .clamp_min(1e-6);
    return x * n.reciprocal().to(x.scalar_type());
}

torch::Tensor silu_l2(const torch::Tensor& x) { return l2norm_last(torch::silu(x)); }

// (I + A)^{-1} for a batch of SPD [.., d, d] fp32 matrices: Cholesky, then the
// inverse from the factor (potri). Measured on the 5090 against the two
// alternatives at 128x128 x ~2000 matrices: batched LU inverse (linalg_inv) is
// ~2x slower, Cholesky + triangular solve + matmul (the reference's spelling)
// is within noise of this and one launch longer.
torch::Tensor inv_i_plus_a(const torch::Tensor& A32) {
    const int64_t d = fb::raw_size(A32, -1);   // (the head width: a constant)
    auto eye = torch::eye(d, A32.options()).expand_as(A32);
    auto chol = torch::linalg_cholesky(A32 + eye);
    return torch::cholesky_inverse(chol, /*upper=*/false);
}

// Prefix scan of the affine recurrence S_t = S_{t-1} @ T_t + I_t over dim 0
// (frames), S_{-1} = start [H,dv,dk]; T [F,H,dk,dk], I [F,H,dv,dk] fp32,
// written into `bank` [F,H,dv,dk]. ONE launch per frame: baddbmm with out=
// does the H-batched GEMM and the add in cuBLAS's epilogue and stores straight
// into the bank row. A Hillis-Steele parallel scan was tried first and lost:
// its log2(F) rounds each multiply the WHOLE [F,H,128,128] bank (O(F log F)
// fp32 GEMMs plus F-sized cats), which at F=140 was 5x the serial cost. The
// serial form's F launches at ~20 us are the floor here, not its arithmetic.
void affine_prefix_scan(const torch::Tensor& T, const torch::Tensor& I,
                        const torch::Tensor& start, torch::Tensor& bank) {
    const int64_t F = fb::raw_size(T, 0);   // (the inner frames: plain, a plan's guard)
    torch::Tensor state = start;
    for (int64_t f = 0; f < F; ++f) {
        auto row = bank[f];
        torch::baddbmm_out(row, I[f], state, T[f]);
        state = row;
    }
}

// Per-frame delta-rule statistics over [F, H, L, d] features:
//   A[f,h] = sum_s beta k k^T   (fp32, symmetrised)
//   B[f,h] = sum_s v beta k^T   ([d_v, d_k], bf16 GEMM, promoted)
std::pair<torch::Tensor, torch::Tensor>
frame_statistics(const torch::Tensor& kf, const torch::Tensor& vf,
                 const torch::Tensor& beta /* [F,H,L] */) {
    auto kf16 = kf.contiguous();
    auto kf32 = kf16.to(torch::kFloat32);
    auto scaled32 = (kf32 * beta.unsqueeze(-1).to(torch::kFloat32)).contiguous();
    auto vb = (vf * beta.unsqueeze(-1).to(vf.scalar_type())).contiguous();
    auto A = fb::matmul(scaled32.transpose(-1, -2), kf32);
    A = 0.5 * (A + A.transpose(-1, -2));
    auto B = fb::matmul(vb.transpose(-1, -2), kf16).to(torch::kFloat32);
    return {A, B};
}
}  // namespace

H3VdnCtx* current_h3_vdn() { return tls_vdn; }
void      set_current_h3_vdn(H3VdnCtx* c) { tls_vdn = c; }

H3VdnCtx h3_vdn_context(const MinimaxH3Pack& pack, const MinimaxH3Config& config, bool equipped, int min_frames) {
    H3VdnCtx ctx;
    // (a guard in a plan trace: the template serves the frame counts on its side of the threshold)
    ctx.enabled = equipped && pack.lat_t >= plan::Dim(min_frames);
    if (!ctx.enabled) return ctx;   // (a disabled context describes no rows)
    ctx.text_len = pack.text_len;
    ctx.video_start = pack.video_start;
    // (the frame count shapes the windows' loops: plain, pinned by a guard in a plan trace)
    ctx.num_frames = pack.lat_t.value();
    // The pack's own grid (MinimaxH3Pack::build: each side floor-divided by its patch), so a frame's rows are
    // the pack's frame_rows at any latent size (the earlier lat_h*lat_w/(ph*pw) disagreed with it, and threw,
    // on an odd latent side).
    ctx.grid_h = plan::floordiv(pack.lat_h, config.patch_h);
    ctx.grid_w = plan::floordiv(pack.lat_w, config.patch_w);
    ctx.tokens_per_frame = ctx.grid_h * ctx.grid_w;
    return ctx;
}

std::vector<std::pair<int64_t, int64_t>>
h3_vdn_window_bounds(int64_t num_frames, int radius, int chunk) {
    std::vector<std::pair<int64_t, int64_t>> b;
    b.reserve(static_cast<std::size_t>(num_frames));
    for (int64_t t = 0; t < num_frames; ++t) {
        if (chunk <= 0) {
            b.emplace_back(t - radius, t + radius);
        } else {
            const int64_t c = t / chunk;
            b.emplace_back((c - radius) * chunk, (c + radius + 1) * chunk - 1);
        }
    }
    return b;
}

// ---------------------------------------------------------------------------
// The tensors are PLAIN members, not registered parameters: the loader assigns
// them whole (device, dtype, shape all decided there), and a registered
// Parameter would keep pointing at the empty placeholder after that assignment
// — parameters() and .to() would then describe a module that is not the one
// running. Nothing here is trained or cloned; the census reads the members.
H3VdnBranchImpl::H3VdnBranchImpl(int64_t hidden, int num_heads, int64_t head_dim)
    : hidden_(hidden), head_dim_(head_dim), heads_(num_heads) {}

void H3VdnBranchImpl::quantize_out_proj_fp8() {
    if (!to_out_linear_w.defined() || !sage_fp8_supported(to_out_linear_w.device())) return;
    // Per-tensor E4M3: scale = amax / 448. Quantised once; the bf16 copy is
    // dropped so the branch does not pay for both.
    auto w32 = to_out_linear_w.to(torch::kFloat32);
    // (amax: the dedicated reduction, with a Meta kernel, so the load replays on Meta for the plan; the full
    // max() has none in LibTorch 2.13; the value is the same)
    auto amax = w32.abs().amax().clamp_min(1e-12);
    to_out_linear_scale = (amax / fp8::kE4M3Max).to(torch::kFloat32);
    to_out_linear_fp8 = (w32 / to_out_linear_scale).to(torch::kFloat8_e4m3fn).contiguous();
    to_out_linear_w = torch::Tensor{};
}

std::size_t H3VdnBranchImpl::vram_bytes() const {
    std::size_t n = 0;
    for (const torch::Tensor* t : {&softmax_gate_w, &softmax_gate_b, &to_out_linear_w,
                                   &to_out_linear_fp8, &to_out_linear_scale,
                                   &alpha_down_w, &alpha_up_w, &alpha_A_log, &alpha_dt_bias,
                                   &beta_w, &gate_down_w, &gate_up_w, &gate_up_b, &norm_w,
                                   &k_sp_w, &k_tm_w, &v_sp_w, &v_tm_w})
        if (t->defined() && t->is_cuda())
            n += static_cast<std::size_t>(fb::weight_numel(*t) * t->element_size());
    return n;
}

namespace {
// Section timer for H3VdnCtx::profile. Synchronises the device at each mark so
// the time between marks is attributable to the section that just ran.
struct SectionClock {
    const H3VdnCtx& ctx;
    std::chrono::steady_clock::time_point last;
    explicit SectionClock(const H3VdnCtx& c) : ctx(c) {
        if (ctx.profile) { torch::cuda::synchronize(); last = std::chrono::steady_clock::now(); }
    }
    void mark(int section) {
        if (!ctx.profile) return;
        torch::cuda::synchronize();
        const auto now = std::chrono::steady_clock::now();
        ctx.section_ms[section] += std::chrono::duration<double, std::milli>(now - last).count();
        last = now;
    }
};
}  // namespace

// ---------------------------------------------------------------------------
torch::Tensor H3VdnBranchImpl::window_softmax_(
        const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
        const H3VdnCtx& ctx,
        const std::vector<std::pair<int64_t, int64_t>>& bounds) const {
    const auto S = fb::dim(q, 0);
    const int64_t F = ctx.num_frames;
    const auto L = ctx.tokens_per_frame, vs = ctx.video_start, ve = ctx.video_end();
    const int64_t K = std::max(1, ctx.chunk), R = ctx.radius;
    const int64_t Hh = heads_, d_ = head_dim_;
    (void)bounds;   // the chunk arithmetic below IS window_bounds() for chunk mode
    SectionClock wclk(ctx);   // sub-attribution; the caller's clock still counts the whole
    // The same kernel choice as the dense path: SageAttention2++ where the card
    // and dtype allow it (the whole-sequence baseline runs on it, so the window
    // must too or the comparison measures the kernel, not the architecture).
    const bool sage = runtime_tuning().h3_sage && sage_fp8_supported(q.device())
        && (q.scalar_type() == torch::kBFloat16 || q.scalar_type() == torch::kHalf)
        && (head_dim_ == 64 || head_dim_ == 128);
    // FUSED form ([minimax_h3] vdn_fused_window, default): one block-sparse
    // sage kernel over the whole sequence. Q/K/V are quantised once; every
    // 128-row query block visits only the 64-row key blocks its rows' key sets
    // touch and masks the rest element-wise, so each row is ONE exact softmax
    // over exactly the reference key set: no LSE merge, no per-chunk copies or
    // re-quantisation. The eager forms below re-quantised the globals with
    // every chunk (~30 ms of the 73 ms hybrid block at 15 s).
    if (sage && runtime_tuning().h3_vdn_fused_window) {
        SageWindowSpec spec{vs, L, F, K, R};
        auto o = sage_attn_fp8_vdn_window(q, k, v, spec);   // [S,H,d] in, [S,H,d] out
        wclk.mark(H3VdnCtx::kWinDense);
        return o;
    }
    // [S,H,d] -> [1,H,S,d], CONTIGUOUS once: every slice below is a narrow or an
    // as_strided view along S of these.
    auto qT = q.transpose(0, 1).unsqueeze(0).contiguous();
    auto kT = k.transpose(0, 1).unsqueeze(0).contiguous();
    auto vT = v.transpose(0, 1).unsqueeze(0).contiguous();
    auto out = torch::empty_like(qT);
    auto attn = [&](const torch::Tensor& qq, const torch::Tensor& kk, const torch::Tensor& vv) {
        return sage ? sage_attn_fp8(qq, kk, vv, /*is_causal=*/false)
                    : foxburrow::managed_attention(qq, kk, vv);
    };
    auto attn_lse = [&](const torch::Tensor& qq, const torch::Tensor& kk, const torch::Tensor& vv) {
        return sage_attn_fp8_lse(qq, kk, vv, /*is_causal=*/false);   // falls back with LSE too
    };

    // ---- 1. DENSE QUERIES: every global row (text, cond, audio, tail) and the
    // two anchor frames attend the whole sequence exactly -- the "rows" half of
    // anchor_frames="both" plus the rows the mask never restricts.
    {
        std::vector<std::pair<plan::Dim, plan::Dim>> runs;   // [start, len)
        if (vs > 0) runs.emplace_back(0, vs);
        runs.emplace_back(vs, L);                        // frame 0
        if (F > 1) runs.emplace_back(ve - L, L);         // frame F-1
        if (S > ve) runs.emplace_back(ve, S - ve);
        std::vector<torch::Tensor> qs;
        for (const auto& [s0, n] : runs) qs.push_back(fb::narrow(qT, 2, s0, n));
        auto od = attn(qs.size() == 1 ? qs[0] : torch::cat(qs, 2), kT, vT);
        plan::Dim off = 0;
        for (const auto& [s0, n] : runs) {
            fb::narrow(out, 2, s0, n).copy_(fb::narrow(od, 2, off, n));
            off += n;
        }
    }
    wclk.mark(H3VdnCtx::kWinDense);
    if (F <= 2) return out.squeeze(0).transpose(0, 1);   // the anchors ARE the clip

    // CHUNKED form ([minimax_h3] vdn_split_window = false): one attention per
    // chunk over its full key set (globals + frame 0 + window + frame F-1), no
    // partial merge. Slower (the globals are re-quantised per chunk) but free
    // of the log-sum-exp merge; kept for A/B against the split form below.
    if (!runtime_tuning().h3_vdn_split_window) {
        const int64_t nchunks_c = (F + K - 1) / K;
        for (int64_t c = 0; c < nchunks_c; ++c) {
            const int64_t qf0 = std::max<int64_t>(c * K, 1);
            const int64_t qf1 = std::min<int64_t>((c + 1) * K - 1, F - 2);
            if (qf0 > qf1) continue;
            const int64_t lo = std::max<int64_t>(0, (c - R) * K);
            const int64_t hi = std::min<int64_t>(F - 1, (c + R + 1) * K - 1);
            std::vector<torch::Tensor> ks, vs_;
            if (lo <= 1) {
                ks.push_back(fb::narrow(kT, 2, 0, vs + L * (hi + 1)));
                vs_.push_back(fb::narrow(vT, 2, 0, vs + L * (hi + 1)));
            } else {
                ks.push_back(fb::narrow(kT, 2, 0, vs + L));       vs_.push_back(fb::narrow(vT, 2, 0, vs + L));
                ks.push_back(fb::narrow(kT, 2, vs + L * lo, L * (hi - lo + 1)));
                vs_.push_back(fb::narrow(vT, 2, vs + L * lo, L * (hi - lo + 1)));
            }
            if (hi < F - 1) { ks.push_back(fb::narrow(kT, 2, ve - L, L)); vs_.push_back(fb::narrow(vT, 2, ve - L, L)); }
            if (S > ve)     { ks.push_back(fb::narrow(kT, 2, ve, S - ve)); vs_.push_back(fb::narrow(vT, 2, ve, S - ve)); }
            const auto r0 = vs + L * qf0, rn = L * (qf1 - qf0 + 1);
            fb::narrow(out, 2, r0, rn).copy_(attn(fb::narrow(qT, 2, r0, rn), torch::cat(ks, 2), torch::cat(vs_, 2)));
        }
        wclk.mark(H3VdnCtx::kWinEdge);
        return out.squeeze(0).transpose(0, 1);
    }

    // ---- 2. INNER video queries (frames 1..F-2) see: every global row + both
    // anchor frames ("columns") + their own chunk window. Attending the globals
    // and anchors is the same key set for EVERY inner query, so it is one
    // attention over all inner rows (part A); the window is per chunk (part
    // B, anchors excluded there so nothing is counted twice); the two partial
    // softmaxes merge exactly through their log-sum-exps. The previous form
    // attended globals+window per chunk, which re-quantised the global keys
    // with every chunk and was 2x the cost of this at 15 s.
    const auto inner0 = vs + L, inner_n = L * (F - 2);
    torch::Tensor oA, lA;
    {
        std::vector<torch::Tensor> ks, vs_;
        ks.push_back(fb::narrow(kT, 2, 0, vs + L));       vs_.push_back(fb::narrow(vT, 2, 0, vs + L));
        ks.push_back(fb::narrow(kT, 2, ve - L, L));       vs_.push_back(fb::narrow(vT, 2, ve - L, L));
        if (S > ve) { ks.push_back(fb::narrow(kT, 2, ve, S - ve)); vs_.push_back(fb::narrow(vT, 2, ve, S - ve)); }
        std::tie(oA, lA) = attn_lse(fb::narrow(qT, 2, inner0, inner_n),
                                    torch::cat(ks, 2), torch::cat(vs_, 2));   // [1,H,inner_n,d], [1,H,inner_n]
    }
    wclk.mark(H3VdnCtx::kWinGlobal);

    // Part B. Interior chunks (window clear of both anchors, K full query
    // frames) share one key layout, so up to kBatch of them run as the batch
    // dim of ONE call; their windows are an overlapping as_strided view (stride
    // K*L rows per chunk) copied once by the contiguous(). Edge chunks go one
    // by one with their window clipped to frames 1..F-2.
    const int64_t Wf = (2 * R + 1) * K;                  // window frames per chunk
    const int64_t nchunks = (F + K - 1) / K;
    auto interior = [&](int64_t c) {
        const int64_t lo = (c - R) * K, hi = (c + R + 1) * K - 1;
        return lo >= 1 && hi <= F - 2 && (c + 1) * K - 1 <= F - 2;
    };
    auto merge_into = [&](const plan::Dim& r0, const plan::Dim& rn, const torch::Tensor& oB, const torch::Tensor& lB) {
        // rows r0.. of the pack == rows (r0 - inner0).. of part A
        auto a_o = fb::narrow(oA, 2, r0 - inner0, rn), a_l = fb::narrow(lA, 2, r0 - inner0, rn);
        fb::narrow(out, 2, r0, rn).copy_(merge_attention_partials(a_o, a_l, oB, lB));
    };
    constexpr int64_t kBatch = 8;
    std::vector<char> done(static_cast<std::size_t>(nchunks), 0);
    for (int64_t c0 = 0; c0 < nchunks; ++c0) {
        if (!interior(c0)) continue;
        int64_t B = 1;
        while (c0 + B < nchunks && B < kBatch && interior(c0 + B)) ++B;
        const int64_t lo0 = (c0 - R) * K;
        auto win = [&](const torch::Tensor& t) {           // [B,H,Wf*L,d] overlapping view
            return fb::as_strided(t, {B, Hh, L * Wf, d_}, {L * (K * d_), S * d_, d_, 1},
                                  fb::storage_offset(t) + (vs + L * lo0) * d_).contiguous();
        };
        const auto r0 = vs + L * (c0 * K), rn = L * (B * K);
        auto qb = fb::view(fb::narrow(qT, 2, r0, rn), {Hh, B, L * K, d_}).permute({1, 0, 2, 3}).contiguous();
        auto kb = win(kT), vb = win(vT);
        wclk.mark(H3VdnCtx::kWinBatchPrep);
        auto [ob, lb] = attn_lse(qb, kb, vb);            // [B,H,K*L,d], [B,H,K*L]
        wclk.mark(H3VdnCtx::kWinBatchAttn);
        merge_into(r0, rn, fb::reshape(ob.permute({1, 0, 2, 3}), {1, Hh, rn, d_}),
                   fb::reshape(lb.permute({1, 0, 2}), {1, Hh, rn}));
        wclk.mark(H3VdnCtx::kWinMerge);
        for (int64_t b = 0; b < B; ++b) done[static_cast<std::size_t>(c0 + b)] = 1;
        c0 += B - 1;
    }
    for (int64_t c = 0; c < nchunks; ++c) {
        if (done[static_cast<std::size_t>(c)]) continue;
        const int64_t qf0 = std::max<int64_t>(c * K, 1);
        const int64_t qf1 = std::min<int64_t>((c + 1) * K - 1, F - 2);
        if (qf0 > qf1) continue;
        const int64_t lo = std::max<int64_t>(1, (c - R) * K);          // anchors excluded:
        const int64_t hi = std::min<int64_t>(F - 2, (c + R + 1) * K - 1);   // part A has them
        const auto r0 = vs + L * qf0, rn = L * (qf1 - qf0 + 1);
        if (lo > hi) {   // nothing but anchors in the window: part A is the whole answer
            fb::narrow(out, 2, r0, rn).copy_(fb::narrow(oA, 2, r0 - inner0, rn));
            continue;
        }
        auto [ob, lb] = attn_lse(fb::narrow(qT, 2, r0, rn),
                                 fb::narrow(kT, 2, vs + L * lo, L * (hi - lo + 1)),
                                 fb::narrow(vT, 2, vs + L * lo, L * (hi - lo + 1)));
        merge_into(r0, rn, ob, lb);
    }
    wclk.mark(H3VdnCtx::kWinEdge);
    return out.squeeze(0).transpose(0, 1);   // [S,H,d]
}


// ---------------------------------------------------------------------------
torch::Tensor H3VdnBranchImpl::linear_readout_(
        const torch::Tensor& xv,
        const torch::Tensor& q_raw_v, const torch::Tensor& k_raw_v,
        const torch::Tensor& v_raw_v,
        const torch::Tensor& x_text,
        const torch::Tensor& k_raw_t, const torch::Tensor& v_raw_t,
        int64_t Fi, const H3VdnCtx& ctx,
        const std::vector<std::pair<int64_t, int64_t>>& inner_bounds) const {
    const auto L = ctx.tokens_per_frame, gh = ctx.grid_h, gw = ctx.grid_w;
    const int64_t H = heads_, d = head_dim_, C = H * d;
    const auto dt = xv.scalar_type();
    const auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(xv.device());
    SectionClock clk(ctx);

    // --- 1. features: [short conv on k, v] -> SiLU -> L2Norm(q, k) --------
    // Spatial half: depthwise 5x5 per frame on the NATIVE kernel (cuDNN's
    // grouped conv picked an algorithm whose workspace was a 5.2 GiB ask at
    // 15 s). Token rows are (t, h, w)-ordered, so a frame IS a [gh, gw, C]
    // image; the NCHW copy in and the [Fi, L, C] copy out are the only passes.
    // Temporal half + SiLU + L2 norm: ONE fused kernel (vdnk::tconv_act) that
    // reads each channel column's five taps once and writes the finished
    // feature — the eager chain (pad, five addcmul passes, silu, norm, scale)
    // was eight passes over ~0.5 GB per tensor at 15 s.
    // Spatial half on our own channels-last kernel (vdnk::dwconv5x5_nhwc): the
    // token rows [Fi*L, C] ARE [Fi, gh, gw, C], no layout copies either way.
    // (cuDNN's grouped conv wanted a 5.2 GiB workspace at 15 s; ATen's native
    // depthwise needed NCHW copies and ran at 10 ms.)
    auto spatial = [&](const torch::Tensor& tokens, const torch::Tensor& sp_w) {
        return fb::view(vdnk::dwconv5x5_nhwc(fb::reshape(tokens, {Fi, gh, gw, C}), sp_w.view({C, 25})),
                        {Fi, L, C});                                               // [Fi,L,C]
    };
    // beta first: the temporal kernel folds it into its outputs.
    auto beta_rows = torch::sigmoid(fb::matmul(xv, beta_w.t()).to(torch::kFloat32));   // [Fi*L,H]
    // k features twice from one read -- KF = k (for B) and X = k * sqrt(beta)
    // (for the Gram A) -- and v * beta (for B), all head-major [Fi,H,L,d]: the
    // layout the per-frame GEMMs consume, so the three permute/scale copies
    // (~1.4 GB of traffic at 15 s) are gone. k fully before v, each spatial
    // output dropped as soon as its temporal pass has read it: the live set
    // here is 4 S*C tensors (activation_bytes' VDN term counts on it).
    auto k_sp = spatial(k_raw_v, k_sp_w);
    auto kk = vdnk::tconv_act2(k_sp, k_tm_w.view({C, 5}), H, d, /*l2norm=*/true,
                               beta_rows.sqrt(), /*head_major=*/true, /*want_feature=*/true);
    k_sp = torch::Tensor{};
    auto v_sp = spatial(v_raw_v, v_sp_w);
    clk.mark(H3VdnCtx::kConvSp);
    auto vv = vdnk::tconv_act2(v_sp, v_tm_w.view({C, 5}), H, d, /*l2norm=*/false,
                               beta_rows, /*head_major=*/true, /*want_feature=*/false);
    v_sp = torch::Tensor{};
    clk.mark(H3VdnCtx::kConvTm);
    auto q_f = vdnk::tconv_act2(fb::reshape(q_raw_v, {Fi, L, C}), {}, H, d, /*l2norm=*/true,
                                {}, /*head_major=*/true, /*want_feature=*/true).feature;   // [Fi,H,L,d]
    clk.mark(H3VdnCtx::kFeatures);

    // --- 2. per-frame statistics ---------------------------------------------
    //   A[f,h] = sum_s beta k k^T  as the GRAM of X = k * sqrt(beta): the same
    //   rounded bf16 operand on both sides of a bf16-in / fp32-accumulate /
    //   fp32-out GEMM, so A is exactly symmetric and PSD by construction —
    //   which is the property the inverse needs, and which the reference
    //   buys with two full fp32 copies of k (its (k*beta)^T k spelling rounds
    //   the two operands differently). B = (v*beta)^T k the same way.
    auto X  = fb::view(kk.scaled, {Fi * H, L, d});
    auto KF = fb::view(kk.feature, {Fi * H, L, d});
    auto VB = fb::view(vv.scaled, {Fi * H, L, d});
    auto A = vdnk::bf16_gemm_tn_f32(X, X).view({Fi, H, d, d});
    A = 0.5 * (A + A.transpose(-1, -2));                                       // belt: fp32 order noise
    auto B = vdnk::bf16_gemm_tn_f32(VB, KF).view({Fi, H, d, d});               // [Fi,H,dv,dk]
    X = torch::Tensor{}; VB = torch::Tensor{}; KF = torch::Tensor{}; kk = {}; vv = {};
    clk.mark(H3VdnCtx::kStats);

    // --- alpha: exp(-exp(A_log) * softplus(up(down(mean_frame x)) + dt_bias))
    // (bf16 read into an fp32 mean, as the stock kernel does; planned through the stock-reduction mirror, so
    // its staging buffers are in the plan as the real run makes them)
    torch::Tensor fmean;
    {
        const StockReductionMirror reductions;
        fmean = fb::view(xv, {Fi, L, hidden_}).mean(1, /*keepdim=*/false, torch::kFloat32);
    }
    auto delta = fb::matmul(fmean, alpha_down_w.to(torch::kFloat32).t());
    delta = fb::matmul(delta, alpha_up_w.to(torch::kFloat32).t()) + alpha_dt_bias;
    auto alpha = torch::exp(-torch::exp(alpha_A_log).view({1, H, 1})
                            * torch::softplus(delta.view({Fi, H, d})));   // [Fi,H,d] fp32

    // --- 0. text state: the prompt as ONE delta-rule chunk into a zero state
    torch::Tensor text_state;                                       // [H,d_v,d_k] fp32
    if (x_text.defined() && fb::dim(x_text, 0) > 0) {
        const auto Lt = fb::dim(x_text, 0);
        auto kt = fb::view(silu_l2(k_raw_t), {1, Lt, H, d}).permute({0, 2, 1, 3});
        auto vt = fb::view(torch::silu(v_raw_t), {1, Lt, H, d}).permute({0, 2, 1, 3});
        auto bt = fb::view(torch::sigmoid(fb::matmul(x_text, beta_w.t())), {1, Lt, H}).permute({0, 2, 1});
        auto [At, Bt] = frame_statistics(kt, vt, bt);              // [1,H,d,d]
        auto inv_t = inv_i_plus_a(At);
        text_state = (0.5 * fb::matmul(Bt, inv_t))[0];          // TEXT_STATE_SCALE
    } else {
        text_state = torch::zeros({H, d, d}, f32);
    }

    // --- 3. factor + scans ---------------------------------------------------
    // (I + A)^{-1}: one CTA per matrix (vdnk::spd_inverse_i_plus); cuSOLVER's
    // batched Cholesky + potri was 10.7 ms of the block at 15 s for the same.
    // fp32 banks [Fi,H,d,d]: at most FOUR live at any point (A,B,inv,trans ->
    // B,inv,trans,inj -> trans,inj,prefix,suffix); activation_bytes counts on it.
    auto inv = (d == 128) ? vdnk::spd_inverse_i_plus(A) : inv_i_plus_a(A);   // [Fi,H,d,d]
    auto trans = alpha.unsqueeze(-1) * inv;                         // row-scaled
    A = torch::Tensor{};
    auto inj   = fb::matmul(B, inv);                             // [Fi,H,dv,dk]
    B = torch::Tensor{}; inv = torch::Tensor{};
    clk.mark(H3VdnCtx::kFactor);
    // prefix[t] = frames 0..t, suffix[t] = frames t..Fi-1, both seeded with the
    // text state. One launch, one CTA per (head, direction), state in smem;
    // the eager form was 2*Fi cuBLAS launches (launch-bound, 5 ms at 15 s).
    torch::Tensor prefix, suffix;
    if (d == 128) {
        std::tie(prefix, suffix) = vdnk::affine_scan_both(trans, inj, text_state.contiguous());
    } else {
        prefix = torch::empty({Fi, H, d, d}, f32);
        auto suffix_r = torch::empty({Fi, H, d, d}, f32);
        affine_prefix_scan(trans, inj, text_state, prefix);
        affine_prefix_scan(trans.flip(0), inj.flip(0), text_state, suffix_r);
        suffix = suffix_r.flip(0).contiguous();
    }
    trans = torch::Tensor{}; inj = torch::Tensor{};                 // banks: prefix, suffix live
    clk.mark(H3VdnCtx::kScan);

    // --- 4. boundary gather, decayed through the window ("alpha" bridge) ----
    // prefix[j] holds frames 0..j, suffix[j] holds j..Fi-1; a query frame t with
    // window [lo, hi] reads prefix[lo-1] and suffix[hi+1]. Past a clip end the
    // side reads the text state, decayed over the frames actually skipped.
    // One kernel (vdnk::gather_bridge): both gathers, the two exp bridges and
    // the combine, written straight to bf16.
    std::vector<int64_t> lo_v(static_cast<std::size_t>(Fi)), hi_v(static_cast<std::size_t>(Fi));
    for (int64_t t = 0; t < Fi; ++t) {
        lo_v[static_cast<std::size_t>(t)] = inner_bounds[static_cast<std::size_t>(t)].first;
        hi_v[static_cast<std::size_t>(t)] = inner_bounds[static_cast<std::size_t>(t)].second;
    }
    const auto i64 = torch::TensorOptions().dtype(torch::kLong).device(xv.device());
    auto lo_t = torch::tensor(lo_v, i64), hi_t = torch::tensor(hi_v, i64);
    auto log_alpha = torch::log(alpha.clamp_min(1e-12));            // [Fi,H,d]
    auto lap = torch::cat({torch::zeros({1, H, d}, f32), log_alpha.cumsum(0)}, 0);  // [Fi+1,H,d]
    auto lin_state = vdnk::gather_bridge(prefix, suffix, text_state, lo_t, hi_t, lap, dt);  // [Fi,H,dv,dk]
    prefix = torch::Tensor{}; suffix = torch::Tensor{};
    clk.mark(H3VdnCtx::kGather);

    // --- 5. readout with q, RMSNorm, output gate ---------------------------
    auto readout = fb::matmul(q_f, lin_state.transpose(-1, -2)); // [Fi,H,L,dv] bf16
    auto gate_pre = fb::matmul(fb::matmul(xv, gate_down_w.t()), gate_up_w.t()) + gate_up_b;  // [Fi*L, C]
    // RMSNorm + sigmoid gate + the [F,H,L,d] -> token-major transpose, one kernel.
    auto out = vdnk::epilogue(readout, norm_w, gate_pre, 1e-6);     // [Fi*L, C]
    clk.mark(H3VdnCtx::kReadout);
    return out;
}


// ---------------------------------------------------------------------------
H3VdnBranchImpl::Out H3VdnBranchImpl::forward(
        const torch::Tensor& x,
        const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
        const torch::Tensor& q_raw, const torch::Tensor& k_raw,
        const torch::Tensor& v_raw, const H3VdnCtx& ctx) {
    torch::NoGradGuard ng;
    const auto S = fb::dim(x, 0);
    const int64_t F = ctx.num_frames;
    const auto L = ctx.tokens_per_frame;
    const int64_t C = static_cast<int64_t>(heads_) * head_dim_;
    if (F <= 0 || L <= 0 || ctx.video_end() > S || ctx.grid_h * ctx.grid_w != L)
        throw std::runtime_error("h3-vdn: pack geometry does not describe this sequence");

    auto bounds = h3_vdn_window_bounds(F, ctx.radius, ctx.chunk);
    bool full_cover = true;
    for (const auto& [lo, hi] : bounds)
        if (!(lo <= 0 && hi >= F - 1)) { full_cover = false; break; }

    SectionClock clk(ctx);
    torch::Tensor softmax_out;                                      // [S,H,d]
    if (full_cover) {
        // A window that covers every frame IS the original attention; the
        // linear branch would double count and stays off.
        auto o = foxburrow::managed_attention(q.transpose(0, 1).unsqueeze(0),
                                                  k.transpose(0, 1).unsqueeze(0),
                                                  v.transpose(0, 1).unsqueeze(0));
        softmax_out = o.squeeze(0).transpose(0, 1);
    } else {
        softmax_out = window_softmax_(q, k, v, ctx, bounds);
    }
    clk.mark(H3VdnCtx::kWindow);
    // Per-(token, head) mass gate: the windowed softmax renormalises to 1 no
    // matter how little mass it saw; this scales it back to its share.
    auto gate = torch::sigmoid(fb::matmul(x, softmax_gate_w.t()) + softmax_gate_b)
                    .to(softmax_out.scalar_type());                 // [S,H]
    Out o;
    softmax_out.mul_(gate.unsqueeze(-1));            // in place: no second S*C tensor
    o.softmax_flat = fb::reshape(softmax_out, {S, C});
    softmax_out = torch::Tensor{};
    clk.mark(H3VdnCtx::kGate);

    if (full_cover || F <= 2) return o;   // anchors are the clip: nothing outside

    // Linear branch over the INNER frames 1..F-2 (skip_ends): the softmax side
    // is exact on the anchors, so the branch drops them from its input and its
    // readout rows there are zero (not added at all).
    const int64_t Fi = F - 2;
    const auto row0 = ctx.video_start + L, rows = L * Fi;
    std::vector<std::pair<int64_t, int64_t>> inner_bounds;
    inner_bounds.reserve(static_cast<std::size_t>(Fi));
    for (int64_t t = 1; t <= F - 2; ++t)
        inner_bounds.emplace_back(bounds[static_cast<std::size_t>(t)].first - 1,
                                  bounds[static_cast<std::size_t>(t)].second - 1);
    torch::Tensor x_text, k_t, v_t;
    if (ctx.text_len > 0) {
        x_text = fb::narrow(x, 0, 0, ctx.text_len);
        k_t = fb::narrow(k_raw, 0, 0, ctx.text_len);
        v_t = fb::narrow(v_raw, 0, 0, ctx.text_len);
    }
    auto readout = linear_readout_(fb::narrow(x, 0, row0, rows),
                                   fb::narrow(q_raw, 0, row0, rows), fb::narrow(k_raw, 0, row0, rows),
                                   fb::narrow(v_raw, 0, row0, rows),
                                   x_text, k_t, v_t, Fi, ctx, inner_bounds);   // [rows, C]
    SectionClock clk2(ctx);
    if (to_out_linear_fp8.defined() && readout.scalar_type() == torch::kBFloat16)
        o.linear_rows = fp8::fp8_scaled_linear(readout, to_out_linear_fp8, to_out_linear_scale, {});
    else
        o.linear_rows = fb::matmul(readout, to_out_linear_w.to(readout.scalar_type()).t());
    o.linear_row0 = row0;
    clk2.mark(H3VdnCtx::kOutLinear);
    return o;
}

// ---------------------------------------------------------------------------
std::size_t h3_vdn_resident_bytes(const ModelSource& branch, const ModelSource& adapter,
                                  bool fp8_out, c10::ScalarType dtype,
                                  const torch::Device& device) {
    if (!branch || !adapter) throw std::logic_error("h3-vdn: missing prepared source identity");
    const bool quantize = fp8_out && dtype == torch::kBFloat16 && sage_fp8_supported(device);
    std::size_t bytes = 0;
    const auto add = [&](const TensorEntry& entry, std::size_t element_bytes) {
        std::size_t elements = 1;
        for (auto dim : entry.shape) {
            if (dim < 0 || (dim && elements > SIZE_MAX / static_cast<std::size_t>(dim)))
                throw std::overflow_error("h3-vdn: tensor shape overflow");
            elements *= static_cast<std::size_t>(dim);
        }
        if (element_bytes && elements > (SIZE_MAX - bytes) / element_bytes)
            throw std::overflow_error("h3-vdn: tensor storage overflow");
        bytes += elements * element_bytes;
    };
    const auto& b = branch.header();
    for (const auto& key : b.keys()) {
        const auto entry = b.get(key).value();
        const bool fp32 = key.ends_with("alpha.A_log") || key.ends_with("alpha.dt_bias");
        const bool fp8 = quantize && key.ends_with("to_out_linear.weight");
        add(entry, fp32 ? 4 : fp8 ? 1 : c10::elementSize(dtype));
        if (fp8) bytes += 4; // one retained FP32 scale for each quantized projection
    }
    const auto& a = adapter.header();
    for (const auto& key : a.keys()) add(a.get(key).value(), c10::elementSize(dtype));
    return bytes;
}

int load_h3_vdn(MinimaxH3DiTImpl& dit, const ModelSource& branch, const ModelSource& adapter,
                torch::Device device, c10::ScalarType dtype) {
    torch::NoGradGuard ng;
    const auto& cfg = dit.config();
    const int64_t H = cfg.num_heads, d = cfg.head_dim, C = H * d;

    // --- branch weights ------------------------------------------------------
    const auto& bpath = branch.path();
    auto bfile = branch.read();
    WeightSource bw(*bfile);
    auto want = [&](const std::string& key, std::initializer_list<int64_t> shape,
                    c10::ScalarType dt) {
        auto e = bw.get(key);
        if (!e) throw std::runtime_error("h3-vdn: missing tensor " + key + " in " + bpath.string());
        auto t = transfer_prepared_tensor(bw.materialize(key).to(dt), device);
        std::vector<int64_t> exp(shape);
        if (fb::weight_sizes(t) != exp)
            throw std::runtime_error("h3-vdn: " + key + " has an unexpected shape");
        return t;
    };
    int equipped = 0;
    for (int i = 0; i < cfg.num_layers; ++i) {
        auto& attn = dit.blocks_[static_cast<std::size_t>(i)]->attn;
        const std::string p = "transformer_blocks." + std::to_string(i) + ".attn.";
        auto br = H3VdnBranch(cfg.hidden, static_cast<int>(H), d);
        br->softmax_gate_w = want(p + "softmax_gate.up.weight", {H, cfg.hidden}, dtype);
        br->softmax_gate_b = want(p + "softmax_gate.up.bias", {H}, dtype);
        br->to_out_linear_w = want(p + "to_out_linear.weight", {cfg.hidden, C}, dtype);
        if (dtype == torch::kBFloat16 && runtime_tuning().h3_vdn_fp8_out) br->quantize_out_proj_fp8();
        const std::string la = p + "linear_attention.";
        br->alpha_down_w  = want(la + "alpha.down.weight", {d, cfg.hidden}, dtype);
        br->alpha_up_w    = want(la + "alpha.up.weight", {C, d}, dtype);
        br->alpha_A_log   = want(la + "alpha.A_log", {H}, torch::kFloat32);
        br->alpha_dt_bias = want(la + "alpha.dt_bias", {C}, torch::kFloat32);
        br->beta_w        = want(la + "beta_proj.weight", {H, cfg.hidden}, dtype);
        br->gate_down_w   = want(la + "output_gate.down.weight", {d, cfg.hidden}, dtype);
        br->gate_up_w     = want(la + "output_gate.up.weight", {C, d}, dtype);
        br->gate_up_b     = want(la + "output_gate.up.bias", {C}, dtype);
        br->norm_w        = want(la + "norm.weight", {d}, dtype);
        br->k_sp_w = want(la + "short_conv.k_sp.weight", {C, 1, 5, 5}, dtype);
        br->k_tm_w = want(la + "short_conv.k_tm.weight", {C, 1, 5}, dtype);
        br->v_sp_w = want(la + "short_conv.v_sp.weight", {C, 1, 5, 5}, dtype);
        br->v_tm_w = want(la + "short_conv.v_tm.weight", {C, 1, 5}, dtype);
        attn->vdn = br;
        ++equipped;
    }

    // --- the default LoRA: part of the architecture, kept across clear_loras
    const auto& apath = adapter.path();
    auto afile = adapter.read();
    WeightSource aw(*afile);
    dit.vdn_loras_.clear();
    const std::string a_suf = ".lora_A.default.weight", b_suf = ".lora_B.default.weight";
    int attached = 0, unmatched = 0;
    for (const auto& key : aw.keys()) {
        if (key.size() <= a_suf.size() ||
            key.compare(key.size() - a_suf.size(), a_suf.size(), a_suf) != 0) continue;
        const std::string base = key.substr(0, key.size() - a_suf.size());
        if (!aw.get(base + b_suf))
            throw std::runtime_error("h3-vdn: adapter " + base + " has A but no B");
        // "transformer_blocks.N.attn.orig.to_q" / "token_refiner.refiner_blocks.N.attn.to_q"
        nn::Linear* lin = nullptr;
        std::string proj;
        auto tail_after = [&](const std::string& s, const std::string& pre) -> std::string {
            return s.rfind(pre, 0) == 0 ? s.substr(pre.size()) : std::string{};
        };
        if (auto r = tail_after(base, "transformer_blocks."); !r.empty()) {
            const auto dot = r.find('.');
            const int n = std::stoi(r.substr(0, dot));
            proj = tail_after(r.substr(dot + 1), "attn.orig.");
            if (n >= 0 && n < cfg.num_layers && !proj.empty()) {
                auto& a = dit.blocks_[static_cast<std::size_t>(n)]->attn;
                lin = proj == "to_out.0" ? &a->out_proj : &a->qkv_proj;
            }
        } else if (auto r2 = tail_after(base, "token_refiner.refiner_blocks."); !r2.empty()) {
            const auto dot = r2.find('.');
            const int n = std::stoi(r2.substr(0, dot));
            proj = tail_after(r2.substr(dot + 1), "attn.");
            if (n >= 0 && n < cfg.refiner_layers && !proj.empty()) {
                auto& a = dit.refiner_[static_cast<std::size_t>(n)]->attn;
                lin = proj == "to_out.0" ? &a->out_proj : &a->qkv_proj;
            }
        }
        int row_offset = 0, row_size = 0;
        if (proj == "to_q")      { row_offset = 0;                          row_size = static_cast<int>(C); }
        else if (proj == "to_k") { row_offset = static_cast<int>(C);        row_size = static_cast<int>(C); }
        else if (proj == "to_v") { row_offset = static_cast<int>(2 * C);    row_size = static_cast<int>(C); }
        else if (proj != "to_out.0") lin = nullptr;
        if (!lin) { ++unmatched; continue; }

        auto A = transfer_prepared_tensor(aw.materialize(key).to(dtype), device);            // [r, in]
        auto B = transfer_prepared_tensor(aw.materialize(base + b_suf).to(dtype), device);   // [rows, r]
        const auto a_sizes = fb::weight_sizes(A), b_sizes = fb::weight_sizes(B);
        if (a_sizes.size() != 2 || b_sizes.size() != 2 || a_sizes[0] != b_sizes[1])
            throw std::runtime_error("h3-vdn: adapter " + base + " rank mismatch");
        const int64_t rows_expected = row_size ? row_size : cfg.hidden;
        if (b_sizes[0] != rows_expected)
            throw std::runtime_error("h3-vdn: adapter " + base + " B has " +
                                     std::to_string(b_sizes[0]) + " rows, expected " +
                                     std::to_string(rows_expected));
        nn::LinearImpl::LoraRec rec;
        rec.A = A;
        rec.B = B;
        rec.scale = 1.0f;          // alpha 64 / rank 64 (model_spec.json)
        rec.row_offset = row_offset;
        rec.row_size   = row_size;
        (*lin)->loras.push_back(rec);
        dit.vdn_loras_.emplace_back(lin, std::move(rec));
        ++attached;
    }
    spdlog::info("[h3-vdn] loaded hybrid attention: {} blocks equipped from {}, "
                 "default LoRA {} records attached ({} unmatched), {:.0f} MiB branch weights",
                 equipped, bpath.string(), attached, unmatched,
                 static_cast<double>(equipped ? dit.blocks_[0]->attn->vdn->vram_bytes() : 0)
                     * equipped / (1024.0 * 1024.0));
    if (attached == 0)
        throw std::runtime_error("h3-vdn: the default adapter matched nothing in " + apath.string());
    return equipped;
}

}  // namespace foxburrow
