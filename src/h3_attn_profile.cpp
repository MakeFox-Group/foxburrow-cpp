// Attention-sparsity profiler for the MiniMax-H3 DiT — see the header.

#include "foxburrow/h3_attn_profile.hpp"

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
    auto scores = torch::matmul(qs, ks.transpose(1, 2)) / std::sqrt((double)D);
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
    auto mt = mass(temporal).to(torch::kCPU);
    const double dens_t = temporal.to(torch::kFloat32).mean().item<double>();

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
        auto mv = mass(m).to(torch::kCPU);
        const double dens = m.to(torch::kFloat32).mean().item<double>();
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

    int temporal_pref = 0;
    for (int64_t h = 0; h < H; ++h)
        if (mt[h].item<double>() > 0.5) ++temporal_pref;

    spdlog::info("[h3-attn-prof] step {} block {} — S={} frames={} L={} heads={} | "
                 "temporal d{:.3f} mean-mass {:.2f}, {} heads >0.5 | "
                 "spatial sweep (density/mean-mass/heads>=0.90): {}",
                 ctx.step, ctx.block, S, frames, L, H,
                 dens_t, mt.mean().item<double>(), temporal_pref, curve);
}

}  // namespace foxburrow
