#include "foxburrow/attention_plan.hpp"
// Attention-sparsity profiler for the MiniMax-H3 DiT — see the header.

#include "foxburrow/h3_attn_profile.hpp"
#include "foxburrow/plan_access.hpp"

#include <spdlog/spdlog.h>

#include <cmath>
#include <string>
#include <vector>

namespace foxburrow {

namespace {
thread_local H3AttnProfileCtx* tls_ctx = nullptr;
}  // namespace

H3AttnProfileCtx* current_h3_attn_profile() { return tls_ctx; }
void set_current_h3_attn_profile(H3AttnProfileCtx* c) { tls_ctx = c; }

void h3_profile_attention(const torch::Tensor& q, const torch::Tensor& k,
                          const H3AttnProfileCtx& ctx) {
    torch::NoGradGuard ng;
    if (!q.defined() || !k.defined()) return;
    const int64_t H = q.size(1), S = q.size(2), D = q.size(3);
    if (ctx.frame_rows <= 0 || ctx.video_rows <= 0) return;

    const int64_t L      = ctx.frame_rows;
    const int64_t frames = ctx.video_rows / L;
    if (frames < 2) return;   // nothing temporal to measure in a single frame

    // Sample query rows uniformly across the VIDEO span only. Text/cond/audio
    // rows are few and would be kept unconditionally by either mask, so
    // including them would flatter both scores.
    const int64_t n = std::min<int64_t>(ctx.sample_rows, ctx.video_rows);
    auto idx = torch::linspace(0, static_cast<double>(ctx.video_rows - 1), n,
                               torch::TensorOptions().dtype(torch::kLong))
                   .to(q.device()) + ctx.video_start;

    // [H, n, D] x [H, D, S] -> [H, n, S] real attention weights, in fp32 so the
    // mass fractions are not themselves a quantisation artefact.
    auto qs = q.squeeze(0).index_select(1, idx).to(torch::kFloat32);
    auto ks = k.squeeze(0).to(torch::kFloat32);
    auto scores = fb::matmul(qs, ks.transpose(1, 2)) / std::sqrt((double)D);
    auto w = torch::softmax(scores, -1);                       // [H, n, S]

    // Column position of every key, and of every sampled query, in video space.
    auto col = torch::arange(S, torch::TensorOptions().dtype(torch::kLong).device(q.device()));
    auto vcol = col - ctx.video_start;                          // <0 => non-video
    auto is_video = (vcol >= 0) & (vcol < ctx.video_rows);
    auto kframe = torch::where(is_video, vcol.div(L, "floor"), torch::zeros_like(vcol));
    auto kpos   = torch::where(is_video, vcol.remainder(L),    torch::zeros_like(vcol));

    auto qvcol  = idx - ctx.video_start;                        // [n]
    auto qframe = qvcol.div(L, "floor").unsqueeze(1);           // [n,1]
    auto qpos   = qvcol.remainder(L).unsqueeze(1);              // [n,1]

    // Both SVG masks unconditionally keep every non-video token (text, cond,
    // audio) and all of frame 0.
    auto keep_always = (~is_video).unsqueeze(0) | (kframe == 0).unsqueeze(0);   // [1,S]

    auto mass = [&](const torch::Tensor& m) {
        // [H,n,S] * [n,S] -> per-head mean over sampled rows.
        auto kept = (w * m.unsqueeze(0).to(w.dtype())).sum(-1);   // [H,n]
        return kept.mean(1);                                      // [H]
    };

    // TEMPORAL: keys at the same spatial position, any frame.
    auto temporal = keep_always | (kpos.unsqueeze(0) == qpos);
    const bool metadata = q.is_meta();
    // Replay every device allocation/operator, but never read Meta data or
    // attempt a Meta-to-host copy for the diagnostic report.
    auto temporal_mass = mass(temporal);
    auto mt = metadata ? torch::Tensor{} : temporal_mass.to(torch::kCPU);
    temporal_mass = torch::Tensor{};
    auto temporal_density = temporal.to(torch::kFloat32).mean();
    const double dens_t = metadata ? 0.0 : temporal_density.item<double>();
    temporal_density = torch::Tensor{};

    // SPATIAL, SWEPT. One window size answers "does SVG's cs work"; the CURVE
    // answers "does any window work", which is the actual decision. The softmax
    // weights are already computed, so each extra window is one more masked sum.
    //
    // A window is only interesting where mass is high AND density is low. Mass
    // approaching 1.0 at density approaching 1.0 means the attention is simply
    // dense, and no mask shape will help.
    const std::vector<int64_t> wins = {1, 2, 4, 8, 12, 18};
    std::string curve;
    int best_good = 0;
    for (const auto cs : wins) {
        auto m = keep_always | ((kframe.unsqueeze(0) - qframe).abs() <= cs);
        auto spatial_mass = mass(m);
        auto mv = metadata ? torch::Tensor{} : spatial_mass.to(torch::kCPU);
        spatial_mass = torch::Tensor{};
        auto spatial_density = m.to(torch::kFloat32).mean();
        const double dens = metadata ? 0.0 : spatial_density.item<double>();
        spatial_density = torch::Tensor{};
        if (metadata) continue;
        int good = 0;
        double sum = 0.0;
        for (int64_t h = 0; h < H; ++h) {
            const double a = mv[h].item<double>();
            sum += a;
            if (a >= 0.90) ++good;
        }
        best_good = std::max(best_good, good);
        char buf[80];
        std::snprintf(buf, sizeof(buf), "%scs=%ld:d%.2f/m%.2f/g%d",
                      curve.empty() ? "" : "  ", static_cast<long>(cs),
                      dens, sum / static_cast<double>(H), good);
        curve += buf;
    }

    if (metadata) return;
    int temporal_pref = 0;
    for (int64_t h = 0; h < H; ++h)
        if (mt[h].item<double>() > 0.5) ++temporal_pref;

    spdlog::info("[h3-attn-prof] step {} block {} — S={} frames={} L={} heads={} | "
                 "temporal d{:.3f} mean-mass {:.2f}, {} heads >0.5 | "
                 "spatial sweep (density/mean-mass/heads>=0.90): {}",
                 ctx.step, ctx.block, S, frames, L, H,
                 dens_t, mt.mean().item<double>(), temporal_pref, curve);
}

torch::Tensor h3_windowed_attention(const torch::Tensor& q, const torch::Tensor& k,
                                    const torch::Tensor& v,
                                    const H3AttnProfileCtx& ctx) {
    const int64_t S = q.size(2);
    const int64_t L = ctx.frame_rows, cs = ctx.sim_window;
    if (L <= 0 || ctx.video_rows <= 0 || cs <= 0) return {};
    const int64_t frames = ctx.video_rows / L;
    if (frames < 2 || ctx.video_rows != frames * L) return {};   // ragged: bail

    const int64_t vs = ctx.video_start;
    auto out = torch::empty_like(q);

    // Rows BEFORE the video span -- text, cond, audio -- keep full attention.
    // They are ~2% of the sequence and are what conditions the whole clip; the
    // saving is in the video rows and the risk is not worth the rounding error.
    if (vs > 0) {
        out.narrow(2, 0, vs) = foxburrow::managed_attention(
            q.narrow(2, 0, vs), k, v);
    }
    const int64_t tail = S - (vs + ctx.video_rows);
    if (tail > 0) {
        out.narrow(2, vs + ctx.video_rows, tail) = foxburrow::managed_attention(
            q.narrow(2, vs + ctx.video_rows, tail), k, v);
    }

    // One attention per query FRAME: every query in a frame shares a window, so
    // the retained keys are two contiguous runs -- the non-video prefix plus
    // frame 0, and the frame window itself -- which slice without a gather.
    for (int64_t f = 0; f < frames; ++f) {
        const int64_t lo = std::max<int64_t>(0, f - cs);
        const int64_t hi = std::min<int64_t>(frames - 1, f + cs);
        // Prefix run: everything up to the end of frame 0 (kept unconditionally,
        // as in SVG), extended if the window already reaches back that far.
        const int64_t pre_end = vs + L;
        const int64_t win_lo  = vs + lo * L;
        const int64_t win_hi  = vs + (hi + 1) * L;

        torch::Tensor kk, vv;
        if (win_lo <= pre_end) {                      // runs touch: one slice
            kk = k.narrow(2, 0, win_hi);
            vv = v.narrow(2, 0, win_hi);
        } else {                                      // disjoint: concatenate
            kk = torch::cat({k.narrow(2, 0, pre_end),
                             k.narrow(2, win_lo, win_hi - win_lo)}, 2);
            vv = torch::cat({v.narrow(2, 0, pre_end),
                             v.narrow(2, win_lo, win_hi - win_lo)}, 2);
        }
        out.narrow(2, vs + f * L, L) = foxburrow::managed_attention(
            q.narrow(2, vs + f * L, L), kk, vv);
    }
    return out;
}

}  // namespace foxburrow
