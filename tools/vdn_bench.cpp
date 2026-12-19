// vdn_bench — micro-benchmark for the VDN hybrid attention branch (h3_vdn.hpp).
//
// Builds ONE block's branch with random weights, feeds it a synthetic packed
// sequence of the requested geometry and times each section with CUDA events,
// unsynchronised except at the mark boundaries, over N repetitions. Also runs
// the dense reference (one SDPA / sage call over the whole pack) for the
// per-block baseline the branch has to beat.
//
//   ./build/vdn_bench [--frames F] [--gh H] [--gw W] [--text T] [--audio A]
//                     [--reps N] [--no-sage]
//
// Defaults are the 704x416 / 5 s bench clip: F=37, grid 13x22 (L=286),
// text 40, audio 414 -> S = 40 + 414 + 37*286 = 11036 (the daemon's 13044
// includes 2 keyframe frames of conditioning rows; pass --cond 2 for that).
#include "foxburrow/card_lock.hpp"
#include "foxburrow/h3_vdn.hpp"
#include "foxburrow/sage_attention.hpp"
#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/h3_vdn_kernels.hpp"
#include "foxburrow/fp8_native.hpp"
#include "foxburrow/fp8_quant.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/weight_source.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <cstdio>
#include <chrono>
#include <cstring>
#include <string>

using namespace foxburrow;

namespace {
double ms_between(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0.f;
    cudaEventElapsedTime(&ms, a, b);
    return ms;
}
}  // namespace

namespace {
// Reference windowed softmax: one dense SDPA per query frame over exactly the
// keys the mask admits (globals, anchors, the chunk window). Slow, obvious.
torch::Tensor reference_window(const torch::Tensor& q, const torch::Tensor& k,
                               const torch::Tensor& v, const H3VdnCtx& ctx) {
    const int64_t S = q.size(0), F = ctx.num_frames, L = ctx.tokens_per_frame.value();
    const int64_t vs = ctx.video_start.value(), ve = ctx.video_end().value();
    auto qT = q.transpose(0, 1).unsqueeze(0).contiguous();
    auto kT = k.transpose(0, 1).unsqueeze(0).contiguous();
    auto vT = v.transpose(0, 1).unsqueeze(0).contiguous();
    auto out = torch::empty_like(qT);
    auto bounds = h3_vdn_window_bounds(F, ctx.radius, ctx.chunk);
    // global rows: dense
    if (vs > 0) out.narrow(2, 0, vs).copy_(at::scaled_dot_product_attention(qT.narrow(2, 0, vs), kT, vT));
    if (S > ve) out.narrow(2, ve, S - ve).copy_(at::scaled_dot_product_attention(qT.narrow(2, ve, S - ve), kT, vT));
    for (int64_t f = 0; f < F; ++f) {
        std::vector<torch::Tensor> ks, vs_;
        auto add = [&](int64_t s0, int64_t n) { ks.push_back(kT.narrow(2, s0, n)); vs_.push_back(vT.narrow(2, s0, n)); };
        if (vs > 0) add(0, vs);
        if (S > ve) add(ve, S - ve);
        if (f == 0 || f == F - 1) {
            add(vs, F * L);                                   // anchor rows see everything
        } else {
            const int64_t lo = std::max<int64_t>(0, bounds[f].first), hi = std::min<int64_t>(F - 1, bounds[f].second);
            for (int64_t g = 0; g < F; ++g)
                if ((g >= lo && g <= hi) || g == 0 || g == F - 1) add(vs + g * L, L);
        }
        out.narrow(2, vs + f * L, L).copy_(at::scaled_dot_product_attention(
            qT.narrow(2, vs + f * L, L), torch::cat(ks, 2), torch::cat(vs_, 2)));
    }
    return out.squeeze(0).transpose(0, 1);
}

// Reference linear branch, written straight off the Python (branch.py /
// scan.py / delta_rule.py / features.py), no batching tricks: serial scans,
// Cholesky + triangular solve, conv2d + conv1d, one frame at a time where it
// reads clearer. Inner frames only (the caller has already dropped the anchors).
torch::Tensor reference_linear_readout(const H3VdnBranchImpl& br, const torch::Tensor& xv,
                                       const torch::Tensor& q_raw, const torch::Tensor& k_raw,
                                       const torch::Tensor& v_raw, const torch::Tensor& x_text,
                                       const torch::Tensor& k_raw_t, const torch::Tensor& v_raw_t,
                                       int64_t Fi, const H3VdnCtx& ctx,
                                       const std::vector<std::pair<int64_t, int64_t>>& inner_bounds) {
    const int64_t L = ctx.tokens_per_frame.value(), gh = ctx.grid_h.value(), gw = ctx.grid_w.value();
    const int64_t H = br.heads_, d = br.head_dim_, C = H * d, hidden = br.hidden_;
    const auto dt = xv.scalar_type();
    auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(xv.device());
    auto l2 = [](const torch::Tensor& x) {
        auto x32 = x.to(torch::kFloat32);
        return (x32 / torch::linalg_vector_norm(x32, 2, -1, true).clamp_min(1e-6)).to(x.scalar_type());
    };
    auto sepconv = [&](const torch::Tensor& tokens, const torch::Tensor& sp_w, const torch::Tensor& tm_w) {
        auto vol = tokens.reshape({Fi, gh, gw, C}).permute({0, 3, 1, 2}).contiguous();
        vol = at::conv2d(vol, sp_w, {}, 1, 2, 1, C);
        auto x1 = vol.permute({2, 3, 1, 0}).reshape({gh * gw, C, Fi}).contiguous();
        x1 = at::conv1d(x1, tm_w, {}, 1, 2, 1, C);
        return x1.permute({2, 0, 1}).reshape({Fi * L, H, d});
    };
    auto qf = l2(torch::silu(q_raw));
    auto kf = l2(torch::silu(sepconv(k_raw, br.k_sp_w, br.k_tm_w)));
    auto vf = torch::silu(sepconv(v_raw, br.v_sp_w, br.v_tm_w));
    auto beta = torch::sigmoid(torch::matmul(xv, br.beta_w.t())).view({Fi, L, H}).permute({0, 2, 1});
    auto stats = [&](const torch::Tensor& k4, const torch::Tensor& v4, const torch::Tensor& b3) {
        auto k32 = k4.contiguous().to(torch::kFloat32);
        auto A = torch::matmul((k32 * b3.unsqueeze(-1).to(torch::kFloat32)).transpose(-1, -2), k32);
        A = 0.5 * (A + A.transpose(-1, -2));
        auto B = torch::matmul((v4 * b3.unsqueeze(-1).to(v4.scalar_type())).contiguous().transpose(-1, -2),
                               k4.contiguous()).to(torch::kFloat32);
        return std::make_pair(A, B);
    };
    auto [A, B] = stats(kf.view({Fi, L, H, d}).permute({0, 2, 1, 3}), vf.view({Fi, L, H, d}).permute({0, 2, 1, 3}), beta);
    auto inv = [&](const torch::Tensor& A32) {
        auto eye = torch::eye(d, A32.options()).expand_as(A32);
        auto chol = torch::linalg_cholesky(A32 + eye);
        auto linv = torch::linalg_solve_triangular(chol, eye, false, true, false);
        return torch::matmul(linv.transpose(-1, -2), linv);
    };
    auto fmean = xv.view({Fi, L, hidden}).mean(1, false, torch::kFloat32);
    auto delta = torch::matmul(torch::matmul(fmean, br.alpha_down_w.to(torch::kFloat32).t()),
                               br.alpha_up_w.to(torch::kFloat32).t()) + br.alpha_dt_bias;
    auto alpha = torch::exp(-torch::exp(br.alpha_A_log).view({1, H, 1}) * torch::softplus(delta.view({Fi, H, d})));
    torch::Tensor text_state;
    if (x_text.defined()) {
        const int64_t Lt = x_text.size(0);
        auto kt = l2(torch::silu(k_raw_t)).view({1, Lt, H, d}).permute({0, 2, 1, 3});
        auto vt = torch::silu(v_raw_t).view({1, Lt, H, d}).permute({0, 2, 1, 3});
        auto bt = torch::sigmoid(torch::matmul(x_text, br.beta_w.t())).view({1, Lt, H}).permute({0, 2, 1});
        auto [At, Bt] = stats(kt, vt, bt);
        text_state = (0.5 * torch::matmul(Bt, inv(At)))[0];
    } else {
        text_state = torch::zeros({H, d, d}, f32);
    }
    auto invA = inv(A);
    auto trans = alpha.unsqueeze(-1) * invA;
    auto inj = torch::matmul(B, invA);
    std::vector<torch::Tensor> pre(Fi), suf(Fi);
    auto st = text_state;
    for (int64_t f = 0; f < Fi; ++f) { st = torch::matmul(st, trans[f]) + inj[f]; pre[f] = st; }
    st = text_state;
    for (int64_t f = Fi - 1; f >= 0; --f) { st = torch::matmul(st, trans[f]) + inj[f]; suf[f] = st; }
    auto log_alpha = torch::log(alpha.clamp_min(1e-12));
    auto lap = torch::cat({torch::zeros({1, H, d}, f32), log_alpha.cumsum(0)}, 0);
    std::vector<torch::Tensor> states;
    for (int64_t t = 0; t < Fi; ++t) {
        const int64_t lo = inner_bounds[t].first, hi = inner_bounds[t].second;
        auto before = (lo - 1 >= 0) ? pre[lo - 1] : text_state;
        auto after  = (hi + 1 <= Fi - 1) ? suf[hi + 1] : text_state;
        const int64_t bb = std::max<int64_t>(lo, 0), ba = std::min<int64_t>(hi + 1, Fi);
        auto a_before = torch::exp(lap[t + 1] - lap[bb]);          // [H,d]
        auto a_after  = torch::exp(lap[ba] - lap[t]);
        states.push_back(before * a_before.unsqueeze(1) + after * a_after.unsqueeze(1));
    }
    auto lin_state = torch::stack(states).to(dt);                    // [Fi,H,dv,dk]
    auto q4 = qf.view({Fi, L, H, d}).permute({0, 2, 1, 3});
    auto readout = torch::matmul(q4, lin_state.transpose(-1, -2)).permute({0, 2, 1, 3}).reshape({Fi * L, H, d});
    auto ms = readout.to(torch::kFloat32).pow(2).mean(-1, true);
    auto normed = readout * torch::rsqrt(ms + 1e-6).to(dt) * br.norm_w.to(dt);
    auto gate = torch::sigmoid(torch::matmul(torch::matmul(xv, br.gate_down_w.t()), br.gate_up_w.t()) + br.gate_up_b)
                    .view({Fi * L, H, d});
    return (normed * gate).reshape({Fi * L, C});
}

double max_abs(const torch::Tensor& a, const torch::Tensor& b) {
    return (a.to(torch::kFloat32) - b.to(torch::kFloat32)).abs().max().item<double>();
}
double mean_abs(const torch::Tensor& a, const torch::Tensor& b) {
    return (a.to(torch::kFloat32) - b.to(torch::kFloat32)).abs().mean().item<double>();
}

int run_checks(bool sage) {
    torch::manual_seed(7);
    auto dev = torch::Device(torch::kCUDA, 0);
    auto bf = torch::TensorOptions().dtype(torch::kBFloat16).device(dev);
    runtime_tuning().h3_sage = sage;
    std::printf("== checks (sage=%d) ==\n", sage ? 1 : 0);
    // 1. LSE merge vs one attention over the union of the key sets.
    {
        const int64_t H = 4, d = 128;
        // Keys carry a large per-head MEAN, as real H3 keys do: sage subtracts
        // it before the softmax, which leaves the output alone but shifts the
        // log-sum-exp by q.mean(k) -- exactly what a merge of two partials
        // over different key sets must not be fooled by. Zero-mean random keys
        // hid that bug; these do not.
        auto q = torch::randn({1, H, 300, d}, bf);
        auto kbias1 = torch::randn({1, H, 1, d}, bf) * 2.0, kbias2 = torch::randn({1, H, 1, d}, bf) * 2.0;
        auto k1 = torch::randn({1, H, 333, d}, bf) + kbias1, v1 = torch::randn({1, H, 333, d}, bf);
        auto k2 = torch::randn({1, H, 517, d}, bf) + kbias2, v2 = torch::randn({1, H, 517, d}, bf);
        auto full_ref = at::scaled_dot_product_attention(q, torch::cat({k1, k2}, 2), torch::cat({v1, v2}, 2));
        auto full_sage = sage_attn_fp8(q, torch::cat({k1, k2}, 2), torch::cat({v1, v2}, 2));
        auto [o1, l1] = sage_attn_fp8_lse(q, k1, v1);
        auto [o2, l2] = sage_attn_fp8_lse(q, k2, v2);
        auto merged = merge_attention_partials(o1, l1, o2, l2);
        std::printf("merge: |merged-sdpa| max %.4f mean %.5f | |sage_full-sdpa| max %.4f mean %.5f | |merged-sage_full| mean %.5f\n",
                    max_abs(merged, full_ref), mean_abs(merged, full_ref),
                    max_abs(full_sage, full_ref), mean_abs(full_sage, full_ref),
                    mean_abs(merged, full_sage));
        // LSE sanity against a hand computation on the first row/head
        auto s = torch::matmul(q[0][0].to(torch::kFloat32), k1[0][0].to(torch::kFloat32).t()) / std::sqrt(128.0);
        auto lse_ref = torch::logsumexp(s, -1);
        std::printf("lse : |l1-ref| max %.4f (ref mean %.3f)\n",
                    max_abs(l1[0][0], lse_ref), lse_ref.mean().item<double>());
    }
    // 2. Windowed softmax vs the per-frame reference, small geometry.
    {
        const int64_t H = 4, d = 128, F = 13, gh = 4, gw = 16, L = gh * gw, text = 16, audio = 20, cond = 1;
        const int64_t vs = text + cond * L + audio, S = vs + F * L;
        H3VdnCtx ctx; ctx.enabled = true; ctx.text_len = text; ctx.video_start = vs; ctx.num_frames = F;
        ctx.tokens_per_frame = L; ctx.grid_h = gh; ctx.grid_w = gw;
        H3VdnBranch br(256, static_cast<int>(H), d);
        auto q = torch::randn({S, H, d}, bf), v = torch::randn({S, H, d}, bf);
        auto k = torch::randn({S, H, d}, bf) + torch::randn({1, H, d}, bf) * 2.0;   // biased keys, see check 1
        auto ref = reference_window(q, k, v, ctx);
        // Both the fused block-sparse kernel and the eager split form, against
        // the per-frame reference AND each other.
        runtime_tuning().h3_vdn_fused_window = false;
        auto eager = br->window_softmax_(q, k, v, ctx, h3_vdn_window_bounds(F, ctx.radius, ctx.chunk));
        runtime_tuning().h3_vdn_fused_window = true;
        auto got = br->window_softmax_(q, k, v, ctx, h3_vdn_window_bounds(F, ctx.radius, ctx.chunk));
        std::printf("window fused: |got-ref| max %.4f mean %.5f (ref |ref| mean %.4f)\n",
                    max_abs(got, ref), mean_abs(got, ref), ref.to(torch::kFloat32).abs().mean().item<double>());
        std::printf("window eager: |eager-ref| max %.4f mean %.5f; |fused-eager| max %.4f mean %.5f\n",
                    max_abs(eager, ref), mean_abs(eager, ref), max_abs(got, eager), mean_abs(got, eager));
        // Dense sanity: with F <= 2 every row is dense, so the fused kernel must
        // equal plain sage over the whole sequence.
        {
            H3VdnCtx dctx = ctx; dctx.num_frames = 2;
            auto dq = q.narrow(0, 0, vs + 2 * L), dk = k.narrow(0, 0, vs + 2 * L), dv = v.narrow(0, 0, vs + 2 * L);
            auto gd = br->window_softmax_(dq, dk, dv, dctx, h3_vdn_window_bounds(2, dctx.radius, dctx.chunk));
            auto rd = at::scaled_dot_product_attention(dq.transpose(0, 1), dk.transpose(0, 1), dv.transpose(0, 1)).transpose(0, 1);
            std::printf("dense (F=2): |fused-sdpa| max %.4f mean %.5f\n", max_abs(gd, rd), mean_abs(gd, rd));
        }
        // per-region breakdown
        auto region = [&](const char* name, int64_t r0, int64_t n) {
            std::printf("  %-14s max %.4f mean %.5f\n", name,
                        max_abs(got.narrow(0, r0, n), ref.narrow(0, r0, n)),
                        mean_abs(got.narrow(0, r0, n), ref.narrow(0, r0, n)));
        };
        region("globals", 0, vs); region("frame0", vs, L); region("frame1..", vs + L, L);
        region("mid frame", vs + 6 * L, L); region("frame F-2", vs + (F - 2) * L, L); region("frame F-1", vs + (F - 1) * L, L);
    }
    // 3. Linear branch vs the plain reference, same small geometry, random weights.
    {
        const int64_t H = 4, d = 128, F = 13, gh = 4, gw = 16, L = gh * gw, text = 16, audio = 20, cond = 1, hidden = 256;
        const int64_t C = H * d, vs = text + cond * L + audio, S = vs + F * L, Fi = F - 2;
        H3VdnCtx ctx; ctx.enabled = true; ctx.text_len = text; ctx.video_start = vs; ctx.num_frames = F;
        ctx.tokens_per_frame = L; ctx.grid_h = gh; ctx.grid_w = gw;
        auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
        H3VdnBranch br(hidden, static_cast<int>(H), d);
        br->softmax_gate_w = torch::randn({H, hidden}, bf) * 0.02; br->softmax_gate_b = torch::full({H}, 4.6, bf);
        br->to_out_linear_w = torch::randn({hidden, C}, bf) * 0.01;
        br->alpha_down_w = torch::randn({d, hidden}, bf) * 0.02; br->alpha_up_w = torch::randn({C, d}, bf) * 0.05;
        br->alpha_A_log = torch::log(torch::empty({H}, f32).uniform_(1, 16)); br->alpha_dt_bias = torch::randn({C}, f32) * 0.5;
        br->beta_w = torch::randn({H, hidden}, bf) * 0.02;
        br->gate_down_w = torch::randn({d, hidden}, bf) * 0.02; br->gate_up_w = torch::randn({C, d}, bf) * 0.05;
        br->gate_up_b = torch::zeros({C}, bf); br->norm_w = torch::ones({d}, bf);
        br->k_sp_w = torch::randn({C, 1, 5, 5}, bf) * 0.2; br->k_tm_w = torch::randn({C, 1, 5}, bf) * 0.45;
        br->v_sp_w = torch::randn({C, 1, 5, 5}, bf) * 0.2; br->v_tm_w = torch::randn({C, 1, 5}, bf) * 0.45;
        auto x = torch::randn({S, hidden}, bf);
        auto qr = torch::randn({S, H, d}, bf), kr = torch::randn({S, H, d}, bf), vr = torch::randn({S, H, d}, bf);
        auto bounds = h3_vdn_window_bounds(F, ctx.radius, ctx.chunk);
        std::vector<std::pair<int64_t, int64_t>> ib;
        for (int64_t t = 1; t <= F - 2; ++t) ib.emplace_back(bounds[t].first - 1, bounds[t].second - 1);
        const int64_t row0 = vs + L, rows = Fi * L;
        auto xv = x.narrow(0, row0, rows);
        auto ref = reference_linear_readout(*br, xv, qr.narrow(0, row0, rows), kr.narrow(0, row0, rows),
                                            vr.narrow(0, row0, rows), x.narrow(0, 0, text),
                                            kr.narrow(0, 0, text), vr.narrow(0, 0, text), Fi, ctx, ib);
        auto got = br->linear_readout_(xv, qr.narrow(0, row0, rows), kr.narrow(0, row0, rows),
                                       vr.narrow(0, row0, rows), x.narrow(0, 0, text),
                                       kr.narrow(0, 0, text), vr.narrow(0, 0, text), Fi, ctx, ib);
        std::printf("linear: |got-ref| max %.4f mean %.5f (ref |ref| mean %.4f)\n",
                    max_abs(got, ref), mean_abs(got, ref), ref.to(torch::kFloat32).abs().mean().item<double>());
        // fp8 out-projection vs bf16
        auto o_bf = torch::matmul(got, br->to_out_linear_w.t());
        br->quantize_out_proj_fp8();
        if (br->to_out_linear_fp8.defined()) {
            auto o_f8 = fp8::fp8_scaled_linear(got, br->to_out_linear_fp8, br->to_out_linear_scale, {});
            std::printf("fp8 out: |fp8-bf16| max %.4f mean %.5f (|bf16| mean %.4f)\n",
                        max_abs(o_f8, o_bf), mean_abs(o_f8, o_bf), o_bf.to(torch::kFloat32).abs().mean().item<double>());
        }
    }
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    foxburrow::hold_card_for_tool(0);   // (its card: one process per card, before its first context)
    int64_t F = 37, gh = 13, gw = 22, text = 40, audio = 414, cond = 2;
    int reps = 10;
    bool sage = true;
    for (int i = 1; i < argc; ++i)
        if (!std::strcmp(argv[i], "--check")) { run_checks(true); run_checks(false); return 0; }
    for (int i = 1; i < argc; ++i)
        if (!std::strcmp(argv[i], "--micro")) {
            // Piece timings of the factor / scan stage at the 15 s geometry.
            const int64_t Fi = 105, H = 56, d = 128;
            auto dev = torch::Device(torch::kCUDA, 0);
            auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
            auto X = torch::randn({Fi * H, 1144, d}, f32.dtype(torch::kBFloat16));
            auto A = vdnk::bf16_gemm_tn_f32(X, X).view({Fi, H, d, d});
            auto B = torch::randn({Fi, H, d, d}, f32);
            auto alpha = torch::rand({Fi, H, d}, f32);
            auto start = torch::zeros({H, d, d}, f32);
            auto time = [&](const char* name, auto&& fn) {
                for (int r = 0; r < 2; ++r) fn();
                torch::cuda::synchronize();
                auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < 10; ++r) fn();
                torch::cuda::synchronize();
                std::printf("%-28s %.3f ms\n", name,
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 10);
            };
            torch::Tensor inv;
            time("spd_inverse_i_plus", [&] { inv = vdnk::spd_inverse_i_plus(A); });
            time("cholesky+cholesky_inverse", [&] {
                auto eye = torch::eye(d, f32).expand_as(A);
                auto ch = torch::linalg_cholesky(A + eye); auto r = torch::cholesky_inverse(ch); });
            torch::Tensor trans, inj;
            time("trans = alpha*inv", [&] { trans = alpha.unsqueeze(-1) * inv; });
            time("inj = B@inv (f32 bmm)", [&] { inj = torch::matmul(B, inv); });
            time("affine_scan_both", [&] { auto r = vdnk::affine_scan_both(trans, inj, start); });
            time("gram bf16_gemm_tn_f32", [&] { auto r = vdnk::bf16_gemm_tn_f32(X, X); });
            // to_out_linear variants at 15 s: [30030, 7168] x [7168 -> 5376]
            {
                const int64_t M = 30030, K = 7168, N = 5376;
                auto bf = f32.dtype(torch::kBFloat16);
                auto x = torch::randn({M, K}, bf), w = torch::randn({N, K}, bf) * 0.02;
                auto amax = w.to(torch::kFloat32).abs().max().clamp_min(1e-12);
                auto w_scale = (amax / fp8::kE4M3Max).to(torch::kFloat32);
                auto w_fp8 = (w.to(torch::kFloat32) / w_scale).to(torch::kFloat8_e4m3fn).contiguous();
                time("to_out bf16 matmul", [&] { auto r = torch::matmul(x, w.t()); });
                time("to_out fp8_scaled_linear", [&] { auto r = fp8::fp8_scaled_linear(x, w_fp8, w_scale, {}); });
                time("  x dynamic quant only", [&] { auto q = fp8::quantize_dynamic(x); });
                auto q = fp8::quantize_dynamic(x);
                auto ws1 = w_scale.reshape({1});
                time("  _scaled_mm fast_accum", [&] {
                    auto r = at::_scaled_mm(q.x_fp8, w_fp8.t(), q.scale, ws1, std::nullopt, std::nullopt, torch::kBFloat16, true); });
                time("  _scaled_mm slow_accum", [&] {
                    auto r = at::_scaled_mm(q.x_fp8, w_fp8.t(), q.scale, ws1, std::nullopt, std::nullopt, torch::kBFloat16, false); });
                // window kernel feed: [S,H,d] -> [1,H,S,d] transposes x3 + output back
                auto qs = torch::randn({M + 1600, H, d}, bf);
                time("3x [S,H,d]->[1,H,S,d] copy", [&] {
                    auto a1 = qs.transpose(0, 1).unsqueeze(0).contiguous();
                    auto a2 = qs.transpose(0, 1).unsqueeze(0).contiguous();
                    auto a3 = qs.transpose(0, 1).unsqueeze(0).contiguous(); });
                auto qT = qs.transpose(0, 1).unsqueeze(0).contiguous();
                time("dense sage_attn_fp8 (S=31630)", [&] { auto r = sage_attn_fp8(qT, qT, qT); });
                time("window kernel (F=105)", [&] {
                    SageWindowSpec spec{1600, 286, 105, 5, 1};
                    auto r = sage_attn_fp8_vdn_window(qs, qs, qs, spec); });
            }
            auto ref = torch::linalg_inv(A + torch::eye(d, f32));
            std::printf("inverse err vs linalg_inv: max %.2e mean %.2e\n",
                        (inv - ref).abs().max().item<double>(), (inv - ref).abs().mean().item<double>());
            return 0;
        }
    for (int i = 1; i + 1 < argc; ++i)
        if (!std::strcmp(argv[i], "--fp8check")) {
            // Real-weight fp8 quantisation error of to_out_linear, per block:
            // per-tensor E4M3 is only as good as the weight's outliers allow.
            auto f = SafetensorsFile::open(argv[i + 1]);
            WeightSource ws(*f);
            for (int b : {0, 10, 25, 40, 49}) {
                auto w = ws.materialize("transformer_blocks." + std::to_string(b) + ".attn.to_out_linear.weight")
                             .to(torch::kFloat32).to(torch::Device(torch::kCUDA, 0));
                auto amax = w.abs().max();
                auto scale = amax / fp8::kE4M3Max;
                auto wq = (w / scale).to(torch::kFloat8_e4m3fn).to(torch::kFloat32) * scale;
                auto err = (wq - w).abs();
                auto rel = err.sum() / w.abs().sum();
                auto zeroed = (wq == 0).logical_and(w != 0).to(torch::kFloat32).mean();
                // per-output-channel scale alternative
                auto amax_c = w.abs().amax(1, true);
                auto scale_c = amax_c / fp8::kE4M3Max;
                auto wq_c = (w / scale_c).to(torch::kFloat8_e4m3fn).to(torch::kFloat32) * scale_c;
                auto rel_c = (wq_c - w).abs().sum() / w.abs().sum();
                std::printf("block %2d: amax %.4f rms %.5f | per-tensor fp8: rel L1 err %.4f, zeroed %.2f%% | per-channel: rel L1 err %.4f\n",
                            b, amax.item<double>(), w.pow(2).mean().sqrt().item<double>(),
                            rel.item<double>(), 100.0 * zeroed.item<double>(), rel_c.item<double>());
            }
            return 0;
        }
    for (int i = 1; i < argc; ++i) {
        auto next = [&](int64_t& v) { if (i + 1 < argc) v = std::atoll(argv[++i]); };
        if (!std::strcmp(argv[i], "--frames")) next(F);
        else if (!std::strcmp(argv[i], "--gh")) next(gh);
        else if (!std::strcmp(argv[i], "--gw")) next(gw);
        else if (!std::strcmp(argv[i], "--text")) next(text);
        else if (!std::strcmp(argv[i], "--audio")) next(audio);
        else if (!std::strcmp(argv[i], "--cond")) next(cond);
        else if (!std::strcmp(argv[i], "--reps")) { int64_t r; next(r); reps = static_cast<int>(r); }
        else if (!std::strcmp(argv[i], "--no-sage")) sage = false;
        else if (!std::strcmp(argv[i], "--eager-window")) runtime_tuning().h3_vdn_fused_window = false;
    }
    runtime_tuning().h3_sage = sage;
    const int64_t hidden = 5376, H = 56, d = 128, C = H * d, L = gh * gw;
    const int64_t vs = text + cond * L + audio, S = vs + F * L;
    auto dev = torch::Device(torch::kCUDA, 0);
    auto bf = torch::TensorOptions().dtype(torch::kBFloat16).device(dev);
    auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    torch::manual_seed(1);

    H3VdnBranch br(hidden, static_cast<int>(H), d);
    br->softmax_gate_w = torch::randn({H, hidden}, bf) * 0.02;
    br->softmax_gate_b = torch::full({H}, 4.6, bf);   // sigmoid ~0.99
    br->to_out_linear_w = torch::randn({hidden, C}, bf) * 0.01;
    br->alpha_down_w = torch::randn({d, hidden}, bf) * 0.02;
    br->alpha_up_w = torch::randn({C, d}, bf) * 0.05;
    br->alpha_A_log = torch::log(torch::empty({H}, f32).uniform_(1, 16));
    br->alpha_dt_bias = torch::randn({C}, f32) * 0.5;
    br->beta_w = torch::randn({H, hidden}, bf) * 0.02;
    br->gate_down_w = torch::randn({d, hidden}, bf) * 0.02;
    br->gate_up_w = torch::randn({C, d}, bf) * 0.05;
    br->gate_up_b = torch::zeros({C}, bf);
    br->norm_w = torch::ones({d}, bf);
    br->k_sp_w = torch::randn({C, 1, 5, 5}, bf) * 0.2;
    br->k_tm_w = torch::randn({C, 1, 5}, bf) * 0.45;
    br->v_sp_w = torch::randn({C, 1, 5, 5}, bf) * 0.2;
    br->v_tm_w = torch::randn({C, 1, 5}, bf) * 0.45;
    br->quantize_out_proj_fp8();   // as the loader does on fp8-capable cards

    H3VdnCtx ctx;
    ctx.enabled = true;
    ctx.text_len = text; ctx.video_start = vs; ctx.num_frames = F;
    ctx.tokens_per_frame = L; ctx.grid_h = gh; ctx.grid_w = gw;
    ctx.profile = true;

    auto x = torch::randn({S, hidden}, bf);
    auto q = torch::randn({S, H, d}, bf), k = torch::randn({S, H, d}, bf), v = torch::randn({S, H, d}, bf);
    auto qr = torch::randn({S, H, d}, bf), kr = torch::randn({S, H, d}, bf), vr = torch::randn({S, H, d}, bf);

    std::printf("geometry: S=%lld (text %lld, cond %lld, audio %lld, video %lldx%lld) sage=%d reps=%d\n",
                (long long)S, (long long)text, (long long)(cond * L), (long long)audio,
                (long long)F, (long long)L, sage ? 1 : 0, reps);

    // warm-up (kernel selection, cuBLAS handles)
    (void)br->forward(x, q, k, v, qr, kr, vr, ctx);
    torch::cuda::synchronize();
    for (auto& t : ctx.section_ms) t = 0.0;

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    // Dense reference: what the block's attention costs today.
    {
        auto qT = q.transpose(0, 1).unsqueeze(0).contiguous();
        auto kT = k.transpose(0, 1).unsqueeze(0).contiguous();
        auto vT = v.transpose(0, 1).unsqueeze(0).contiguous();
        (void)(sage ? sage_attn_fp8(qT, kT, vT) : at::scaled_dot_product_attention(qT, kT, vT));
        torch::cuda::synchronize();
        cudaEventRecord(e0);
        for (int r = 0; r < reps; ++r)
            (void)(sage ? sage_attn_fp8(qT, kT, vT) : at::scaled_dot_product_attention(qT, kT, vT));
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        std::printf("dense attention (%s), whole pack: %.2f ms/call\n",
                    sage ? "sage2++" : "sdpa", ms_between(e0, e1) / reps);
    }
    // Hybrid, unsynchronised wall (profile off) then synchronised attribution.
    ctx.profile = false;
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) (void)br->forward(x, q, k, v, qr, kr, vr, ctx);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    std::printf("hybrid forward, unsynchronised: %.2f ms/call\n", ms_between(e0, e1) / reps);

    ctx.profile = true;
    for (int r = 0; r < reps; ++r) (void)br->forward(x, q, k, v, qr, kr, vr, ctx);
    double total = 0.0;
    for (int s = 0; s < H3VdnCtx::kWinDense; ++s) total += ctx.section_ms[s];   // sub-sections excluded
    std::printf("hybrid forward, section attribution (synchronised, %.2f ms/call total):\n", total / reps);
    for (int s = 0; s < H3VdnCtx::kSections; ++s)
        std::printf("  %-20s %8.2f ms  (%4.1f%%)\n", H3VdnCtx::section_name(s),
                    ctx.section_ms[s] / reps, 100.0 * ctx.section_ms[s] / total);
    return 0;
}
