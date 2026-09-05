#include "foxburrow/h3_vdn.hpp"
#include "foxburrow/minimax_h3_dit.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/weight_source.hpp"

#include <ATen/ATen.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace foxburrow {

namespace {
thread_local H3VdnCtx* tls_vdn = nullptr;

// F.normalize(x, dim=-1, eps=1e-6): x / max(||x||_2, eps). The norm is
// accumulated in fp32 and the result rounded once to the input dtype -- the
// reference's compiled inference kernel does the same.
torch::Tensor l2norm_last(const torch::Tensor& x) {
    auto x32 = x.to(torch::kFloat32);
    auto n = torch::linalg_vector_norm(x32, 2, /*dim=*/-1, /*keepdim=*/true)
                 .clamp_min(1e-6);
    return (x32 / n).to(x.scalar_type());
}

torch::Tensor silu_l2(const torch::Tensor& x) { return l2norm_last(torch::silu(x)); }

// (I + A)^{-1} for a batch of SPD [.., d, d] fp32 matrices, as the reference:
// Cholesky, one triangular solve, one matmul.
torch::Tensor inv_i_plus_a(const torch::Tensor& A32) {
    const int64_t d = A32.size(-1);
    auto eye = torch::eye(d, A32.options()).expand_as(A32);
    auto chol = torch::linalg_cholesky(A32 + eye);
    auto linv = torch::linalg_solve_triangular(chol, eye, /*upper=*/false,
                                               /*left=*/true, /*unitriangular=*/false);
    return torch::matmul(linv.transpose(-1, -2), linv);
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
    auto A = torch::matmul(scaled32.transpose(-1, -2), kf32);
    A = 0.5 * (A + A.transpose(-1, -2));
    auto B = torch::matmul(vb.transpose(-1, -2), kf16).to(torch::kFloat32);
    return {A, B};
}
}  // namespace

H3VdnCtx* current_h3_vdn() { return tls_vdn; }
void      set_current_h3_vdn(H3VdnCtx* c) { tls_vdn = c; }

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
H3VdnBranchImpl::H3VdnBranchImpl(int64_t hidden, int num_heads, int64_t head_dim)
    : hidden_(hidden), head_dim_(head_dim), heads_(num_heads) {
    const int64_t C = static_cast<int64_t>(heads_) * head_dim_;
    auto P = [&](const char* name, std::initializer_list<int64_t> shape,
                 c10::ScalarType dt = torch::kBFloat16) {
        return register_parameter(name, torch::empty(shape, torch::TensorOptions().dtype(dt)),
                                  /*requires_grad=*/false);
    };
    softmax_gate_w = P("softmax_gate_w", {heads_, hidden_});
    softmax_gate_b = P("softmax_gate_b", {heads_});
    to_out_linear_w = P("to_out_linear_w", {hidden_, C});
    alpha_down_w = P("alpha_down_w", {head_dim_, hidden_});
    alpha_up_w   = P("alpha_up_w", {C, head_dim_});
    alpha_A_log  = P("alpha_A_log", {heads_}, torch::kFloat32);
    alpha_dt_bias = P("alpha_dt_bias", {C}, torch::kFloat32);
    beta_w       = P("beta_w", {heads_, hidden_});
    gate_down_w  = P("gate_down_w", {head_dim_, hidden_});
    gate_up_w    = P("gate_up_w", {C, head_dim_});
    gate_up_b    = P("gate_up_b", {C});
    norm_w       = P("norm_w", {head_dim_});
    k_sp_w = P("k_sp_w", {C, 1, 5, 5});
    k_tm_w = P("k_tm_w", {C, 1, 5});
    v_sp_w = P("v_sp_w", {C, 1, 5, 5});
    v_tm_w = P("v_tm_w", {C, 1, 5});
}

std::size_t H3VdnBranchImpl::vram_bytes() const {
    std::size_t n = 0;
    for (const auto& p : parameters())
        if (p.defined() && p.is_cuda()) n += static_cast<std::size_t>(p.numel() * p.element_size());
    return n;
}

// ---------------------------------------------------------------------------
torch::Tensor H3VdnBranchImpl::window_softmax_(
        const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
        const H3VdnCtx& ctx,
        const std::vector<std::pair<int64_t, int64_t>>& bounds) const {
    const int64_t S = q.size(0);
    const int64_t F = ctx.num_frames, L = ctx.tokens_per_frame;
    const int64_t vs = ctx.video_start, ve = ctx.video_end();
    const int64_t K = std::max(1, ctx.chunk);
    // [S,H,d] -> [1,H,S,d] views; SDPA wants batch-first heads.
    auto qT = q.transpose(0, 1).unsqueeze(0);
    auto kT = k.transpose(0, 1).unsqueeze(0);
    auto vT = v.transpose(0, 1).unsqueeze(0);
    auto out = torch::empty_like(qT);

    // DENSE QUERIES: every non-video row (text, cond, audio, any tail) and the
    // two anchor frames attend to the whole sequence exactly -- "rows" mode of
    // anchor_frames="both" plus the global rows the mask never restricts.
    {
        std::vector<std::pair<int64_t, int64_t>> runs;   // [start, len)
        if (vs > 0) runs.emplace_back(0, vs);
        runs.emplace_back(vs, L);                        // frame 0
        if (F > 1) runs.emplace_back(ve - L, L);         // frame F-1
        if (S > ve) runs.emplace_back(ve, S - ve);
        std::vector<torch::Tensor> qs;
        for (const auto& [s0, n] : runs) qs.push_back(qT.narrow(2, s0, n));
        auto qd = qs.size() == 1 ? qs[0] : torch::cat(qs, 2);
        auto od = at::scaled_dot_product_attention(qd, kT, vT);
        int64_t off = 0;
        for (const auto& [s0, n] : runs) {
            out.narrow(2, s0, n).copy_(od.narrow(2, off, n));
            off += n;
        }
    }

    // WINDOWED QUERIES: frames 1..F-2, one attention per chunk (every frame of
    // a chunk shares its window). Keys = every global row + frame 0 + the
    // window frames + frame F-1, as contiguous runs so no gather is needed.
    for (int64_t c = 0; c * K < F; ++c) {
        const int64_t qf0 = std::max<int64_t>(c * K, 1);
        const int64_t qf1 = std::min<int64_t>((c + 1) * K - 1, F - 2);
        if (qf0 > qf1) continue;
        const auto& bw = bounds[static_cast<std::size_t>(c * K)];
        const int64_t lo = std::max<int64_t>(0, bw.first);
        const int64_t hi = std::min<int64_t>(F - 1, bw.second);
        std::vector<torch::Tensor> ks, vs_;
        // globals + frame 0, extended through the window when they touch
        if (lo <= 1) {
            ks.push_back(kT.narrow(2, 0, vs + (hi + 1) * L));
            vs_.push_back(vT.narrow(2, 0, vs + (hi + 1) * L));
        } else {
            ks.push_back(kT.narrow(2, 0, vs + L));
            vs_.push_back(vT.narrow(2, 0, vs + L));
            ks.push_back(kT.narrow(2, vs + lo * L, (hi - lo + 1) * L));
            vs_.push_back(vT.narrow(2, vs + lo * L, (hi - lo + 1) * L));
        }
        if (hi < F - 1) {                                 // anchor frame F-1
            ks.push_back(kT.narrow(2, ve - L, L));
            vs_.push_back(vT.narrow(2, ve - L, L));
        }
        if (S > ve) {                                     // tail globals
            ks.push_back(kT.narrow(2, ve, S - ve));
            vs_.push_back(vT.narrow(2, ve, S - ve));
        }
        auto kc = ks.size() == 1 ? ks[0] : torch::cat(ks, 2);
        auto vc = vs_.size() == 1 ? vs_[0] : torch::cat(vs_, 2);
        const int64_t r0 = vs + qf0 * L, rn = (qf1 - qf0 + 1) * L;
        out.narrow(2, r0, rn).copy_(
            at::scaled_dot_product_attention(qT.narrow(2, r0, rn), kc, vc));
    }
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
    const int64_t L = ctx.tokens_per_frame, gh = ctx.grid_h, gw = ctx.grid_w;
    const int64_t H = heads_, d = head_dim_, C = H * d;
    const auto dt = xv.scalar_type();
    const auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(xv.device());

    // --- 1. features: [short conv on k, v] -> SiLU -> L2Norm(q, k) --------
    // The separable conv: depthwise 5x5 over each frame's (h, w) grid, then a
    // depthwise 5-tap zero-padded conv across frames. Token rows are
    // (t, h, w)-ordered, so a frame IS a [gh, gw, C] image.
    auto sepconv = [&](const torch::Tensor& tokens, const torch::Tensor& sp_w,
                       const torch::Tensor& tm_w) {
        auto vol = tokens.reshape({Fi, gh, gw, C}).permute({0, 3, 1, 2});   // [Fi,C,gh,gw]
        vol = at::conv2d(vol, sp_w.to(dt), {}, /*stride=*/1, /*padding=*/2,
                         /*dilation=*/1, /*groups=*/C);
        // temporal: batch = spatial position, channels = C, length = frames
        auto x1 = vol.permute({2, 3, 1, 0}).reshape({gh * gw, C, Fi});
        x1 = at::conv1d(x1, tm_w.to(dt), {}, /*stride=*/1, /*padding=*/2,
                        /*dilation=*/1, /*groups=*/C);                       // [L,C,Fi]
        return x1.permute({2, 0, 1}).reshape({Fi * L, H, d});
    };
    auto qf = silu_l2(q_raw_v);                                     // [Fi*L,H,d]
    auto kf = silu_l2(sepconv(k_raw_v, k_sp_w, k_tm_w));
    auto vf = torch::silu(sepconv(v_raw_v, v_sp_w, v_tm_w));

    auto beta = torch::sigmoid(torch::matmul(xv, beta_w.t()))       // [Fi*L,H]
                    .view({Fi, L, H}).permute({0, 2, 1});           // [Fi,H,L]
    auto kf_f = kf.view({Fi, L, H, d}).permute({0, 2, 1, 3});       // [Fi,H,L,d]
    auto vf_f = vf.view({Fi, L, H, d}).permute({0, 2, 1, 3});

    // --- 2. per-frame statistics -------------------------------------------
    auto [A, B] = frame_statistics(kf_f, vf_f, beta);               // [Fi,H,d,d] fp32

    // --- alpha: exp(-exp(A_log) * softplus(up(down(mean_frame x)) + dt_bias))
    auto fmean = xv.view({Fi, L, hidden_}).mean(1, /*keepdim=*/false, torch::kFloat32);
    auto delta = torch::matmul(fmean, alpha_down_w.to(torch::kFloat32).t());
    delta = torch::matmul(delta, alpha_up_w.to(torch::kFloat32).t()) + alpha_dt_bias;
    auto alpha = torch::exp(-torch::exp(alpha_A_log).view({1, H, 1})
                            * torch::softplus(delta.view({Fi, H, d})));   // [Fi,H,d] fp32

    // --- 0. text state: the prompt as ONE delta-rule chunk into a zero state
    torch::Tensor text_state;                                       // [H,d_v,d_k] fp32
    if (x_text.defined() && x_text.size(0) > 0) {
        const int64_t Lt = x_text.size(0);
        auto kt = silu_l2(k_raw_t).view({1, Lt, H, d}).permute({0, 2, 1, 3});
        auto vt = torch::silu(v_raw_t).view({1, Lt, H, d}).permute({0, 2, 1, 3});
        auto bt = torch::sigmoid(torch::matmul(x_text, beta_w.t()))
                      .view({1, Lt, H}).permute({0, 2, 1});
        auto [At, Bt] = frame_statistics(kt, vt, bt);              // [1,H,d,d]
        auto inv_t = inv_i_plus_a(At);
        text_state = (0.5 * torch::matmul(Bt, inv_t))[0];          // TEXT_STATE_SCALE
    } else {
        text_state = torch::zeros({H, d, d}, f32);
    }

    // --- 3. factor + scans ---------------------------------------------------
    auto inv = inv_i_plus_a(A);                                     // [Fi,H,d,d]
    auto trans = alpha.unsqueeze(-1) * inv;                         // row-scaled
    auto inj   = torch::matmul(B, inv);                             // [Fi,H,dv,dk]
    auto prefix = torch::empty({Fi, H, d, d}, f32);
    auto suffix = torch::empty({Fi, H, d, d}, f32);
    {
        auto state = text_state;
        for (int64_t f = 0; f < Fi; ++f) {
            state = torch::matmul(state, trans[f]) + inj[f];
            prefix[f].copy_(state);
        }
        state = text_state;
        for (int64_t f = Fi - 1; f >= 0; --f) {
            state = torch::matmul(state, trans[f]) + inj[f];
            suffix[f].copy_(state);
        }
    }

    // --- 4. boundary gather, decayed through the window ("alpha" bridge) ----
    // prefix[j] holds frames 0..j, suffix[j] holds j..Fi-1; a query frame t with
    // window [lo, hi] reads prefix[lo-1] and suffix[hi+1]. Past a clip end the
    // side reads the text state, decayed over the frames actually skipped.
    std::vector<int64_t> lo_v(static_cast<std::size_t>(Fi)), hi_v(static_cast<std::size_t>(Fi));
    for (int64_t t = 0; t < Fi; ++t) {
        lo_v[static_cast<std::size_t>(t)] = inner_bounds[static_cast<std::size_t>(t)].first;
        hi_v[static_cast<std::size_t>(t)] = inner_bounds[static_cast<std::size_t>(t)].second;
    }
    const auto i64 = torch::TensorOptions().dtype(torch::kLong).device(xv.device());
    auto lo_t = torch::tensor(lo_v, i64), hi_t = torch::tensor(hi_v, i64);
    auto last_before = lo_t - 1, first_after = hi_t + 1;
    auto before_idx = last_before.clamp_min(0);
    auto after_idx  = first_after.clamp_max(Fi - 1);
    auto has_before = (last_before >= 0).view({Fi, 1, 1, 1});
    auto has_after  = (first_after <= Fi - 1).view({Fi, 1, 1, 1});
    auto ts = text_state.unsqueeze(0);
    auto sb = torch::where(has_before, prefix.index_select(0, before_idx), ts);
    auto sa = torch::where(has_after,  suffix.index_select(0, after_idx),  ts);

    auto log_alpha = torch::log(alpha.clamp_min(1e-12));            // [Fi,H,d]
    auto lap = torch::cat({torch::zeros({1, H, d}, f32), log_alpha.cumsum(0)}, 0);  // [Fi+1,H,d]
    auto frames = torch::arange(Fi, i64);
    auto bridge_before = lo_t.clamp_min(0);                         // (lo-1)+1, clamped
    auto bridge_after  = first_after.clamp_max(Fi);
    auto a_before = torch::exp(lap.index_select(0, frames + 1) - lap.index_select(0, bridge_before));
    auto a_after  = torch::exp(lap.index_select(0, bridge_after) - lap.index_select(0, frames));
    // alpha is per KEY channel: broadcast over d_v (dim 2), not d_k.
    auto lin_state = (sb * a_before.unsqueeze(2) + sa * a_after.unsqueeze(2)).to(dt);  // [Fi,H,dv,dk]

    // --- 5. readout with q, RMSNorm, output gate ---------------------------
    auto q_f = qf.view({Fi, L, H, d}).permute({0, 2, 1, 3});        // [Fi,H,L,dk]
    auto readout = torch::matmul(q_f, lin_state.transpose(-1, -2)); // [Fi,H,L,dv]
    readout = readout.permute({0, 2, 1, 3}).reshape({Fi * L, H, d});
    auto ms = torch::linalg_vector_norm(readout, 2, /*dim=*/-1, /*keepdim=*/true,
                                        torch::kFloat32).pow(2) / static_cast<double>(d);
    auto normed = readout * torch::rsqrt(ms + 1e-6).to(dt) * norm_w.to(dt);
    auto gate = torch::sigmoid(torch::matmul(torch::matmul(xv, gate_down_w.t()),
                                             gate_up_w.t()) + gate_up_b)
                    .view({Fi * L, H, d});
    return (normed * gate).reshape({Fi * L, C});
}

// ---------------------------------------------------------------------------
H3VdnBranchImpl::Out H3VdnBranchImpl::forward(
        const torch::Tensor& x,
        const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
        const torch::Tensor& q_raw, const torch::Tensor& k_raw,
        const torch::Tensor& v_raw, const H3VdnCtx& ctx) {
    torch::NoGradGuard ng;
    const int64_t S = x.size(0);
    const int64_t F = ctx.num_frames, L = ctx.tokens_per_frame;
    const int64_t C = static_cast<int64_t>(heads_) * head_dim_;
    if (F <= 0 || L <= 0 || ctx.video_end() > S || ctx.grid_h * ctx.grid_w != L)
        throw std::runtime_error("h3-vdn: pack geometry does not describe this sequence");

    auto bounds = h3_vdn_window_bounds(F, ctx.radius, ctx.chunk);
    bool full_cover = true;
    for (const auto& [lo, hi] : bounds)
        if (!(lo <= 0 && hi >= F - 1)) { full_cover = false; break; }

    torch::Tensor softmax_out;                                      // [S,H,d]
    if (full_cover) {
        // A window that covers every frame IS the original attention; the
        // linear branch would double count and stays off.
        auto o = at::scaled_dot_product_attention(q.transpose(0, 1).unsqueeze(0),
                                                  k.transpose(0, 1).unsqueeze(0),
                                                  v.transpose(0, 1).unsqueeze(0));
        softmax_out = o.squeeze(0).transpose(0, 1);
    } else {
        softmax_out = window_softmax_(q, k, v, ctx, bounds);
    }
    // Per-(token, head) mass gate: the windowed softmax renormalises to 1 no
    // matter how little mass it saw; this scales it back to its share.
    auto gate = torch::sigmoid(torch::matmul(x, softmax_gate_w.t()) + softmax_gate_b)
                    .to(softmax_out.scalar_type());                 // [S,H]
    Out o;
    o.softmax_flat = (softmax_out * gate.unsqueeze(-1)).reshape({S, C});

    if (full_cover || F <= 2) return o;   // anchors are the clip: nothing outside

    // Linear branch over the INNER frames 1..F-2 (skip_ends): the softmax side
    // is exact on the anchors, so the branch drops them from its input and its
    // readout rows there are zero (not added at all).
    const int64_t Fi = F - 2;
    const int64_t row0 = ctx.video_start + L, rows = Fi * L;
    std::vector<std::pair<int64_t, int64_t>> inner_bounds;
    inner_bounds.reserve(static_cast<std::size_t>(Fi));
    for (int64_t t = 1; t <= F - 2; ++t)
        inner_bounds.emplace_back(bounds[static_cast<std::size_t>(t)].first - 1,
                                  bounds[static_cast<std::size_t>(t)].second - 1);
    torch::Tensor x_text, k_t, v_t;
    if (ctx.text_len > 0) {
        x_text = x.narrow(0, 0, ctx.text_len);
        k_t = k_raw.narrow(0, 0, ctx.text_len);
        v_t = v_raw.narrow(0, 0, ctx.text_len);
    }
    auto readout = linear_readout_(x.narrow(0, row0, rows),
                                   q_raw.narrow(0, row0, rows), k_raw.narrow(0, row0, rows),
                                   v_raw.narrow(0, row0, rows),
                                   x_text, k_t, v_t, Fi, ctx, inner_bounds);   // [rows, C]
    o.linear_rows = torch::matmul(readout, to_out_linear_w.to(readout.scalar_type()).t());
    o.linear_row0 = row0;
    return o;
}

// ---------------------------------------------------------------------------
int load_h3_vdn(MinimaxH3DiTImpl& dit, const std::filesystem::path& dir,
                torch::Device device, c10::ScalarType dtype) {
    torch::NoGradGuard ng;
    const auto& cfg = dit.config();
    const int64_t H = cfg.num_heads, d = cfg.head_dim, C = H * d;

    // --- branch weights ------------------------------------------------------
    const auto bpath = dir / "linear_branch" / "model.safetensors";
    auto bfile = SafetensorsFile::open(bpath);
    WeightSource bw(*bfile);
    auto want = [&](const std::string& key, std::initializer_list<int64_t> shape,
                    c10::ScalarType dt) {
        auto e = bw.get(key);
        if (!e) throw std::runtime_error("h3-vdn: missing tensor " + key + " in " + bpath.string());
        auto t = bw.materialize(key).to(device).to(dt);
        std::vector<int64_t> exp(shape);
        if (t.sizes().vec() != exp)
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
    const auto apath = dir / "adapters" / "default" / "adapter_model.safetensors";
    auto afile = SafetensorsFile::open(apath);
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

        auto A = aw.materialize(key).to(device).to(dtype);            // [r, in]
        auto B = aw.materialize(base + b_suf).to(device).to(dtype);   // [rows, r]
        if (A.dim() != 2 || B.dim() != 2 || A.size(0) != B.size(1))
            throw std::runtime_error("h3-vdn: adapter " + base + " rank mismatch");
        const int64_t rows_expected = row_size ? row_size : cfg.hidden;
        if (B.size(0) != rows_expected)
            throw std::runtime_error("h3-vdn: adapter " + base + " B has " +
                                     std::to_string(B.size(0)) + " rows, expected " +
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
