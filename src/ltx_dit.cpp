#include "foxburrow/model_base.hpp"   // kind_family, residency_strings
#include "foxburrow/weights.hpp"
#include "foxburrow/lora_keys.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/dtype.hpp"
#include "foxburrow/attention_plan.hpp"
#include "foxburrow/ltx_dit.hpp"
#include "foxburrow/lora_linear_attach.hpp"   // LyCORIS / full-delta adapters

#include "foxburrow/block_prefetcher.hpp"
#include "foxburrow/cuda_arena.hpp"   // LifetimeScope -- weights are not Transient
#include "foxburrow/resident_layout.hpp"  // DeclaredWeightFill -- the contiguous DiT slot
#include "foxburrow/nvfp4.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/nvfp4_native.hpp"
#include "foxburrow/sage_attention.hpp"   // SageAttention2++ for video self-attn
#include "foxburrow/fbcache.hpp"          // First-Block-Cache (dev schedule only)
#include "foxburrow/fused_norm.hpp"       // fused RMSNorm (H3's kernel, shared)
#include "foxburrow/runtime_tuning.hpp"   // [ltx] sage toggle
#include "foxburrow/pinned_staging.hpp"
#include <stdexcept>
#include <ATen/cuda/CUDAContext.h>
#include "foxburrow/cuda_graph_session.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/residency.hpp"
#include <utility>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAStream.h>

#include "foxburrow/dit_common.hpp"
#include "foxburrow/ltx_pipeline.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <atomic>
#include <cctype>
#include <cmath>
#include <cstring>
#include <optional>
#include <unordered_map>
#include <cstdio>
#include <fstream>
#include <regex>

namespace foxburrow {

using plan::Dim;

namespace {

// RMS norm with a learned gain, no bias — comfy.ldm.common_dit.rms_norm plus the
// q_norm/k_norm weight the checkpoint carries. Reduction in fp32 so the scale is
// stable at 4096 wide.
torch::Tensor rms_norm_w(const torch::Tensor& x, const torch::Tensor& w, double eps) {
    // One fused kernel on CUDA (H3's rms_norm_w_fused: fp32 accumulation, any
    // leading shape) — the torch chain below materialised three fp32
    // intermediates per call, ~5 calls per block, 48 blocks per step.
    if (x.is_cuda() || x.is_meta())
        return foxburrow::fused::rms_norm_w_fused(x, w, eps);
    auto xf = x.to(torch::kFloat32);
    auto n  = xf * torch::rsqrt(xf.pow(2).mean(-1, true) + eps);
    auto y  = n.to(x.scalar_type());
    return w.defined() ? y * w.to(x.scalar_type()) : y;
}

// Affine-free variant used for the block's pre-norms.
torch::Tensor rms_norm_plain(const torch::Tensor& x, double eps) {
    return rms_norm_w(x, torch::Tensor{}, eps);
}

// The feed-forward, out(gelu(in(y))) for y [B, N, D], kFeedForwardTokens
// tokens at a time.
//
// Both linears treat each token on its own (the packed ones scale per token
// too), so slicing the tokens changes no arithmetic. What it changes is the
// widest tensor of the block: in's output is four times the stream's width,
// and at 1920x1088 for twenty seconds (124k tokens) it and the packed linear's
// working copy of it were 3.9 GiB each, per block, of a plan that came to
// 27 GiB. In slices they are the slice's. A sequence of kFeedForwardTokens or
// fewer runs whole, as it always did.
constexpr int64_t kFeedForwardTokens = 8192;
torch::Tensor feed_forward_by_tokens(nn::Linear& in, nn::Linear& out, const torch::Tensor& y) {
    const auto whole = [&](const torch::Tensor& part) {
        // gelu_ IN PLACE on in's output: a fresh tensor nothing else holds.
        auto h = in->forward(part);
        torch::gelu_(h, "tanh");
        return out->forward(h);
    };
    if (fb::rank(y) != 3 || fb::dim(y, 1) <= kFeedForwardTokens) return whole(y);
    const auto tokens = fb::dim(y, 1);
    // The result is made before the loop, never by its first pass: every pass but the remainder then
    // allocates alike, and a plan has no pass count to split on (plan design E20; minimax_h3_dit.cpp has
    // the account). It is the layer's own output: `out`'s width, in its input's format.
    auto result = fb::empty({fb::dim(y, 0), tokens, out->output_width()}, y.options());
    fb::plan_chunks("ltx_feed_forward_tokens", tokens, kFeedForwardTokens, [&](const plan::Dim& at, const plan::Dim& count) {
        const auto part = whole(fb::narrow(y, 1, at, count).contiguous());
        if (part.scalar_type() != result.scalar_type())
            throw std::logic_error(std::string("ltx: ltx_feed_forward_tokens made its output as ")
                                   + c10::toString(result.scalar_type()) + ", a pass produced "
                                   + c10::toString(part.scalar_type()));
        fb::narrow(result, 1, at, count).copy_(part);
    });
    return result;
}

// [rows, K] -> [B, rows, K], materialised: the adaLN vectors are the same for every row of the batch (CFG
// batches cond and uncond), but the blocks reshape by B, so the rows have to exist.
torch::Tensor expand_batch(const torch::Tensor& t, const Dim& B) {
    const auto u = t.unsqueeze(0);
    return fb::expand(u, {B, fb::dim(u, 1), fb::dim(u, 2)}).contiguous();
}

// The I2V token split. LTX conditions by masking the timestep: a modulation [B, rows, ...] has one row, or two
// (row 0 the clean guide tokens', at the conditioning timestep; row 1 the live sigma's). With two, the leading
// `n0` tokens of the video stream take row 0 and the rest row 1 (the guide is latent frame 0, a contiguous
// prefix in the t-major token order, so slicing is exact). Two rows rather than the reference's per-token
// table: at 720p that tensor is 389 MiB. One copy for the blocks' adaLN, the cross-modal modulation and the
// output modulation.
struct TokenRows {
    Dim n0{0};
    bool split = false;
    // `whole_row`: the row an unsplit stream takes (the blocks' 0, the output modulation's last).
    std::int64_t whole_row = 0;
    TokenRows(std::int64_t rows, const Dim& cond_tokens, const Dim& tokens, std::int64_t whole = 0)
        : n0(plan::min(cond_tokens, tokens)), whole_row(whole) {
        split = rows > 1 && n0 > 0 && n0 < tokens;
    }
    // Parameter k of t4 [B, rows, K, D] at row r (the last row when t4 has fewer), shaped [B, 1, D].
    static torch::Tensor row(const torch::Tensor& t4, int k, std::int64_t r) {
        return t4.select(2, k).narrow(1, std::min(r, fb::raw_size(t4, 1) - 1), 1);
    }
    // f(part, row) over the stream's two parts, joined along the tokens; the whole stream at whole_row when
    // not split.
    template <class F> torch::Tensor apply(const torch::Tensor& y, F&& f) const {
        if (!split) return f(y, whole_row);
        return torch::cat({f(fb::narrow(y, 1, 0, n0), std::int64_t{0}),
                           f(fb::narrow(y, 1, n0, fb::dim(y, 1) - n0), std::int64_t{1})}, 1);
    }
    // y * (1 + scale) + shift and y * gate, with parameters k of the modulation m [B, rows, K, D].
    torch::Tensor affine(const torch::Tensor& y, const torch::Tensor& m, int kscale, int kshift) const {
        return apply(y, [&](const torch::Tensor& part, std::int64_t r) {
            return part * (1 + row(m, kscale, r)) + row(m, kshift, r);
        });
    }
    torch::Tensor gate(const torch::Tensor& y, const torch::Tensor& m, int kgate) const {
        return apply(y, [&](const torch::Tensor& part, std::int64_t r) { return part * row(m, kgate, r); });
    }
};

// The DiT's output modulation (forward and forward_av): scale_shift_table[None, None] + the raw timestep
// embedding (NOT the adaLN output, and NOT the table alone: without it the final projection is unmodulated),
// split as the blocks are, an unsplit stream at the live sigma's row.
torch::Tensor output_modulation(const torch::Tensor& xn, const torch::Tensor& table, const torch::Tensor& emb_ts,
                                const Dim& cond_tokens) {
    const auto ssv = table.to(xn.scalar_type()).unsqueeze(0).unsqueeze(0) + emb_ts.unsqueeze(2);   // [B,rows,2,dim]
    const auto rows = fb::raw_size(ssv, 1);
    return TokenRows(rows, cond_tokens, fb::dim(xn, 1), rows - 1).affine(xn, ssv, 1, 0);
}

}  // namespace

// Defined below, next to the rest of the rotary machinery.
std::vector<torch::Tensor> ltx_split_rope(const torch::Tensor& fractional, int64_t inner_dim,
                                          int heads, double theta, torch::Device dev,
                                          c10::ScalarType dt);
torch::Tensor apply_split_rope(const torch::Tensor& x, const torch::Tensor& cos,
                               const torch::Tensor& sin, int heads);

// ---------------------------------------------------------------------------
LtxAttentionImpl::LtxAttentionImpl(int64_t dim, int num_heads, double eps, int64_t ctx_dim)
    : dim_(dim), ctx_dim_(ctx_dim ? ctx_dim : dim), heads_(num_heads), eps_(eps) {
    LtxAttentionImpl::reset();
}

void LtxAttentionImpl::reset() {
    to_q    = register_module("to_q",    nn::Linear(dim_, dim_, true));
    to_k    = register_module("to_k",    nn::Linear(ctx_dim_, dim_, true));
    to_v    = register_module("to_v",    nn::Linear(ctx_dim_, dim_, true));
    to_out0 = register_module("to_out0", nn::Linear(dim_, dim_, true));
    to_gate_logits = register_module("to_gate_logits", nn::Linear(dim_, heads_, true));
    q_norm_w = register_parameter("q_norm_w", nn::construction_empty({dim_}));
    k_norm_w = register_parameter("k_norm_w", nn::construction_empty({dim_}));
}

torch::Tensor LtxAttentionImpl::forward(const torch::Tensor& x, const torch::Tensor& context,
                                        const std::vector<torch::Tensor>& pe) {
    const auto& ctx = context.defined() ? context : x;
    // q/k norm eps is 1e-5, NOT the block's 1e-6 — CrossAttention constructs
    // its RMSNorms with eps=1e-5 (av_model.py -> model.py CrossAttention).
    // Normalisation is over the FULL inner dim (4096), before the head split.
    auto q = rms_norm_w(to_q->forward(x),   q_norm_w, 1e-5);
    auto k = rms_norm_w(to_k->forward(ctx), k_norm_w, 1e-5);
    auto v = to_v->forward(ctx);

    if (pe.size() == 2 && pe[0].defined()) {
        q = apply_split_rope(q, pe[0], pe[1], heads_);
        k = apply_split_rope(k, pe[0], pe[1], heads_);
    }

    const auto B = fb::dim(x, 0), Lq = fb::dim(q, 1), Lk = fb::dim(k, 1);
    const int64_t hd = dim_ / heads_;
    auto qh = fb::view(q, {B, Lq, heads_, hd}).transpose(1, 2);
    auto kh = fb::view(k, {B, Lk, heads_, hd}).transpose(1, 2);
    auto vh = fb::view(v, {B, Lk, heads_, hd}).transpose(1, 2);
    // SageAttention2++ (INT8-QK / FP8-PV) for SELF-attention only. That is the
    // long, unmasked half — the video stream against itself — where attention is
    // quadratic and dominates. Cross-attention here has a short text kv and is
    // quality-sensitive, so it stays on bf16 SDPA, the same split Anima uses.
    //
    // RoPE and q/k RMSNorm are already applied above, so the kernel sees final
    // q/k/v. The per-head gating below happens AFTER attention and is untouched.
    // Long sequences only. This same forward() also serves the AUDIO self-attn,
    // whose 1D time axis is short, and a short clip's video stream is not much
    // longer -- there the INT8/FP8 quantisation costs more than the quadratic
    // term it saves, because that term is small. Sage wins where attention
    // dominates, which is exactly where the sequence is long.
    constexpr int64_t kSageMinTokens = 4096;
    torch::Tensor o;
    const bool self_attn = !context.defined();
    if (self_attn && Lq >= kSageMinTokens && runtime_tuning().ltx_sage
        && foxburrow::sage_fp8_supported(qh.device())
        && (qh.scalar_type() == torch::kBFloat16 || qh.scalar_type() == torch::kHalf)
        && (hd == 64 || hd == 128)) {
        o = foxburrow::sage_attn_fp8(qh, kh, vh, /*is_causal=*/false);
    } else {
        o = foxburrow::managed_attention(qh, kh, vh);          // [B,H,Lq,hd]
    }
    o = o.transpose(1, 2);                                          // [B,Lq,H,hd]

    // PER-HEAD GATING. 2*sigmoid so a zero-initialised gate is the identity —
    // dropping this leaves every head at unit weight, which looks fine and is
    // quietly wrong.
    auto gates = 2.0 * torch::sigmoid(to_gate_logits->forward(x));   // [B,Lq,H]
    o = o * gates.unsqueeze(-1);

    return to_out0->forward(fb::reshape(o, {B, Lq, dim_}));
}


// Cross-modal attention with SEPARATE rotaries on the query and key sides.
// The video side is a 3D grid and the audio side a 1D time axis, so they cannot
// share one `pe` the way self-attention does. Output width follows to_out0,
// which for a2v widens back to the video dim.
torch::Tensor LtxAttentionImpl::forward_cross(const torch::Tensor& x,
                                              const torch::Tensor& context,
                                              const std::vector<torch::Tensor>& q_pe,
                                              const std::vector<torch::Tensor>& k_pe) {
    auto q = rms_norm_w(to_q->forward(x),       q_norm_w, 1e-5);
    auto k = rms_norm_w(to_k->forward(context), k_norm_w, 1e-5);
    auto v = to_v->forward(context);

    if (q_pe.size() == 2 && q_pe[0].defined()) q = apply_split_rope(q, q_pe[0], q_pe[1], heads_);
    if (k_pe.size() == 2 && k_pe[0].defined()) k = apply_split_rope(k, k_pe[0], k_pe[1], heads_);

    const auto B = fb::dim(x, 0), Lq = fb::dim(q, 1), Lk = fb::dim(k, 1);
    const int64_t width = fb::raw_size(q, 2);   // (to_q's output width: the model's)
    const int64_t hd = width / heads_;
    auto qh = fb::view(q, {B, Lq, heads_, hd}).transpose(1, 2);
    auto kh = fb::view(k, {B, Lk, heads_, hd}).transpose(1, 2);
    auto vh = fb::view(v, {B, Lk, heads_, hd}).transpose(1, 2);
    auto o  = foxburrow::managed_attention(qh, kh, vh).transpose(1, 2);

    auto gates = 2.0 * torch::sigmoid(to_gate_logits->forward(x));
    o = o * gates.unsqueeze(-1);
    return to_out0->forward(fb::reshape(o, {B, Lq, width}));
}

// ---------------------------------------------------------------------------
LtxBlockImpl::LtxBlockImpl(const LtxDiTConfig& cfg) : cfg_(cfg) { LtxBlockImpl::reset(); }

void LtxBlockImpl::reset() {
    attn1 = register_module("attn1", LtxAttention(cfg_.dim, cfg_.num_heads, cfg_.eps, cfg_.dim));
    attn2 = register_module("attn2", LtxAttention(cfg_.dim, cfg_.num_heads, cfg_.eps, cfg_.text_dim));
    // LTX's own FeedForward: GELU_approx(dim, inner) then Linear(inner, dim).
    // NOT a GEGLU — see the header. inner is dim*4 and there is no chunking.
    ff_in  = register_module("ff_in",  nn::Linear(cfg_.dim, cfg_.ff_inner, true));
    ff_out = register_module("ff_out", nn::Linear(cfg_.ff_inner, cfg_.dim, true));
    scale_shift_table        = register_parameter("scale_shift_table",
                                                  nn::construction_empty({9, cfg_.dim}));
    prompt_scale_shift_table = register_parameter("prompt_scale_shift_table",
                                                  nn::construction_empty({2, cfg_.dim}));

    if (!cfg_.audio_branch) return;
    const int64_t ad = cfg_.audio_dim;
    audio_attn1 = register_module("audio_attn1", LtxAttention(ad, cfg_.audio_heads, cfg_.eps, ad));
    audio_attn2 = register_module("audio_attn2", LtxAttention(ad, cfg_.audio_heads, cfg_.eps, ad));
    audio_ff_in  = register_module("audio_ff_in",  nn::Linear(ad, cfg_.audio_ff_inner, true));
    audio_ff_out = register_module("audio_ff_out", nn::Linear(cfg_.audio_ff_inner, ad, true));
    audio_scale_shift_table = register_parameter("audio_scale_shift_table",
                                                 nn::construction_empty({9, ad}));
    audio_prompt_scale_shift_table = register_parameter("audio_prompt_scale_shift_table",
                                                        nn::construction_empty({2, ad}));
    // a2v: query comes from the VIDEO stream (dim 4096) and the output goes
    // back to it, while keys/values are audio (2048). v2a is the mirror.
    a2v_attn = register_module("a2v_attn", LtxAttention(ad, cfg_.audio_heads, cfg_.eps, ad));
    // REPLACE the three sub-linears, do not shadow them.
    //
    // LtxAttention's constructor has already registered to_q, to_out0 and
    // to_gate_logits INSIDE a2v_attn at the audio width. a2v needs three of them
    // at video width (query in 4096, output back to 4096, gates off 4096), and
    // this used to reassign the POINTERS while registering the replacements on
    // the BLOCK under different names. That left the constructor's originals
    // still registered inside a2v_attn: never loaded, never forwarded, and still
    // holding whatever torch::empty handed them.
    //
    // Cost: 8,458,272 parameters per block, 16.13 MiB in bf16, 774.4 MiB across
    // 48 blocks — on a card that has been OOMing at 4 MiB free.
    //
    // They also poison diagnostics. The full-parameter checksum reported
    // "3 of 4474 params moved; first='block0.a2v_attn.to_q.bias' delta=nan"
    // during a sample, which reads exactly like the shared module being written
    // mid-forward. It was these three orphans: uninitialised pages whose
    // contents shift as the allocator reuses the memory underneath them, in a
    // tensor nothing computes with. Three orphaned modules, three moved params.
    //
    // replace_module swaps the child in place under its own name, so there is no
    // second copy and named_parameters() describes what actually runs.
    a2v_attn->to_q    = a2v_attn->replace_module("to_q",
                            nn::Linear(cfg_.dim, ad, true));
    a2v_attn->to_out0 = a2v_attn->replace_module("to_out0",
                            nn::Linear(ad, cfg_.dim, true));
    a2v_attn->to_gate_logits = a2v_attn->replace_module("to_gate_logits",
                            nn::Linear(cfg_.dim, cfg_.audio_heads, true));
    v2a_attn = register_module("v2a_attn", LtxAttention(ad, cfg_.audio_heads, cfg_.eps, cfg_.dim));
    sst_a2v_ca_video = register_parameter("sst_a2v_ca_video", nn::construction_empty({5, cfg_.dim}));
    sst_a2v_ca_audio = register_parameter("sst_a2v_ca_audio", nn::construction_empty({5, ad}));
}

torch::Tensor LtxBlockImpl::forward(const torch::Tensor& x_in, const torch::Tensor& context,
                                    const torch::Tensor& ts, const torch::Tensor& prompt_ts,
                                    const std::vector<torch::Tensor>& pe,
                                    const Dim& cond_tokens) {
    auto x = x_in;
    const auto B = fb::dim(x, 0);
    const int64_t D = cfg_.dim;
    const auto dt = x.scalar_type();

    // ts is [B, Tt, 9*D]: one row, or the I2V pair (TokenRows).
    auto tsr = fb::view(ts, {B, fb::dim(ts, 1), 9, D});
    auto sst = scale_shift_table.to(dt).unsqueeze(0).unsqueeze(0);   // [1,1,9,D]
    auto m   = (sst + tsr.to(dt));
    const TokenRows rows(fb::raw_size(m, 1), cond_tokens, fb::dim(x, 1));
    const auto affine = [&](const torch::Tensor& y, int kscale, int kshift) { return rows.affine(y, m, kscale, kshift); };
    const auto gate = [&](const torch::Tensor& y, int kgate) { return rows.gate(y, m, kgate); };

    // Self-attention with RoPE.
    x = x + gate(attn1->forward(affine(rms_norm_plain(x, cfg_.eps), 1, 0),
                                torch::Tensor{}, pe), 2);

    // Cross-attention with adaLN on BOTH sides: the query stream and the text
    // key/value stream are each modulated (apply_cross_attention_adaln).
    auto pst = prompt_scale_shift_table.to(dt).unsqueeze(0).unsqueeze(0);   // [1,1,2,D]
    auto pm  = pst + fb::view(prompt_ts, {B, fb::dim(prompt_ts, 1), 2, D}).to(dt);
    auto shift_kv = pm.select(2, 0), scale_kv = pm.select(2, 1);
    auto ctx_mod  = context * (1 + scale_kv) + shift_kv;
    x = x + gate(attn2->forward(affine(rms_norm_plain(x, cfg_.eps), 7, 6), ctx_mod, {}), 8);

    // Feed-forward.
    auto y = affine(rms_norm_plain(x, cfg_.eps), 4, 3);
    // (ff inner 16384 against dim 4096: the widest thing in the block)
    y = feed_forward_by_tokens(ff_in, ff_out, y);
    return x + gate(y, 5);
}


// Joint audio+video block step (BasicAVTransformerBlock.forward, av_model.py:256).
// Order matters: video self-attn -> video text-CA -> audio self-attn ->
// audio text-CA -> a2v/v2a cross -> video FF -> audio FF.
std::pair<torch::Tensor, torch::Tensor>
LtxBlockImpl::forward_av(const torch::Tensor& vx_in, const torch::Tensor& ax_in,
                         const torch::Tensor& v_context, const torch::Tensor& a_context,
                         const torch::Tensor& ts, const torch::Tensor& prompt_ts,
                         const std::vector<torch::Tensor>& pe, const AVArgs& av,
                         const Dim& cond_tokens) {
    auto vx = vx_in, ax = ax_in;
    const auto B = fb::dim(vx, 0);
    const int64_t D = cfg_.dim, AD = cfg_.audio_dim;
    const auto dt = vx.scalar_type();

    // ---- video self-attention + text cross-attention ------------------------
    // IDENTICAL row handling to forward(): with an I2V guide frame `ts` carries
    // TWO timesteps (row 0 = the clean conditioning tokens, row 1 = the live
    // sigma) and the leading cond_tokens_ take row 0. Broadcasting the [B,2,D]
    // modulation straight onto [B,L,D] tokens is a shape error, not a silent
    // one -- I2V crashed outright until this used the same slicing.
    auto m = scale_shift_table.to(dt).unsqueeze(0).unsqueeze(0)
           + fb::view(ts, {B, fb::dim(ts, 1), 9, D}).to(dt);
    const TokenRows rows(fb::raw_size(m, 1), cond_tokens, fb::dim(vx, 1));
    const auto affine = [&](const torch::Tensor& y, int kscale, int kshift) { return rows.affine(y, m, kscale, kshift); };
    const auto gate = [&](const torch::Tensor& y, int kgate) { return rows.gate(y, m, kgate); };

    vx = vx + gate(attn1->forward(affine(rms_norm_plain(vx, cfg_.eps), 1, 0),
                                  torch::Tensor{}, pe), 2);
    {
        auto pst = prompt_scale_shift_table.to(dt).unsqueeze(0).unsqueeze(0);
        auto pm  = pst + fb::view(prompt_ts, {B, fb::dim(prompt_ts, 1), 2, D}).to(dt);
        auto ctx_mod = v_context * (1 + pm.select(2,1)) + pm.select(2,0);
        vx = vx + gate(attn2->forward(affine(rms_norm_plain(vx, cfg_.eps), 7, 6),
                                      ctx_mod, {}), 8);
    }

    // ---- audio self-attention + text cross-attention -----------------------
    torch::Tensor a_gate_mlp, a_scale_mlp, a_shift_mlp;
    const bool audio = fb::numel(ax) > 0;
    if (audio) {
        auto am = audio_scale_shift_table.to(dt).unsqueeze(0).unsqueeze(0)
                + fb::view(av.a_ts, {B, fb::dim(av.a_ts, 1), 9, AD}).to(dt);
        auto a_shift_msa = am.select(2,0), a_scale_msa = am.select(2,1), a_gate_msa = am.select(2,2);
        a_shift_mlp = am.select(2,3); a_scale_mlp = am.select(2,4); a_gate_mlp = am.select(2,5);
        auto a_shift_q = am.select(2,6), a_scale_q = am.select(2,7), a_gate_q = am.select(2,8);

        ax = ax + audio_attn1->forward(
                      rms_norm_plain(ax, cfg_.eps) * (1 + a_scale_msa) + a_shift_msa,
                      torch::Tensor{}, av.a_pe) * a_gate_msa;
        auto apst = audio_prompt_scale_shift_table.to(dt).unsqueeze(0).unsqueeze(0);
        auto apm  = apst + fb::view(av.a_prompt_ts, {B, fb::dim(av.a_prompt_ts, 1), 2, AD}).to(dt);
        auto actx = a_context * (1 + apm.select(2,1)) + apm.select(2,0);
        ax = ax + audio_attn2->forward(
                      rms_norm_plain(ax, cfg_.eps) * (1 + a_scale_q) + a_shift_q,
                      actx, {}) * a_gate_q;
    }

    // ---- cross-modal: a2v feeds the VIDEO stream ---------------------------
    if (audio) {
        auto vn = rms_norm_plain(vx, cfg_.eps);
        // v_cross_ss/gate follow the video stream, so they take the same token
        // split when a guide frame exists (their rows: TokenRows::row's clamp).
        auto an = rms_norm_plain(ax, cfg_.eps);

        auto vcs = sst_a2v_ca_video.narrow(0,0,4).to(dt).unsqueeze(0).unsqueeze(0)
                 + fb::view(av.v_cross_ss, {B, fb::dim(av.v_cross_ss, 1), 4, D}).to(dt);
        auto acs = sst_a2v_ca_audio.narrow(0,0,4).to(dt).unsqueeze(0).unsqueeze(0)
                 + fb::view(av.a_cross_ss, {B, fb::dim(av.a_cross_ss, 1), 4, AD}).to(dt);
        // get_ada_values(...)[:2] is (scale, shift) — scale first.
        auto v_scaled = rows.affine(vn, vcs, 0, 1);
        auto a_scaled = an * (1 + acs.select(2,0)) + acs.select(2,1);

        auto a2v_out = a2v_attn->forward_cross(v_scaled, a_scaled, av.v_cross_pe, av.a_cross_pe);
        auto vgate4 = sst_a2v_ca_video.narrow(0,4,1).to(dt).unsqueeze(0).unsqueeze(0)
                    + fb::view(av.v_cross_gate, {B, fb::dim(av.v_cross_gate, 1), 1, D}).to(dt);
        vx = vx + rows.gate(a2v_out, vgate4, 0);

        // v2a keeps the audio stream informed by the video.
        auto v2a_out = v2a_attn->forward_cross(a_scaled, v_scaled, av.a_cross_pe, av.v_cross_pe);
        auto agate = sst_a2v_ca_audio.narrow(0,4,1).to(dt).unsqueeze(0)
                   + fb::view(av.a_cross_gate, {B, fb::dim(av.a_cross_gate, 1), 1, AD}).to(dt).select(2,0);
        ax = ax + v2a_out * agate;
    }

    // ---- feed-forwards ------------------------------------------------------
    {
        auto y = affine(rms_norm_plain(vx, cfg_.eps), 4, 3);
        // The video FF at ff inner 16384, the widest tensor in the block.
        vx = vx + gate(feed_forward_by_tokens(ff_in, ff_out, y), 5);
    }
    if (audio) {
        auto y = rms_norm_plain(ax, cfg_.eps);
        y = y * (1 + a_scale_mlp) + a_shift_mlp;
        auto h = audio_ff_in->forward(y);
        torch::gelu_(h, "tanh");
        ax = ax + audio_ff_out->forward(h) * a_gate_mlp;
    }
    return {vx, ax};
}

// ---------------------------------------------------------------------------
LtxConnBlockImpl::LtxConnBlockImpl(const LtxDiTConfig& cfg, int64_t dim, int64_t ff,
                                   int heads)
    : cfg_(cfg), dim_(dim ? dim : cfg.dim), ff_(ff ? ff : cfg.ff_inner),
      heads_(heads ? heads : cfg.num_heads) {
    LtxConnBlockImpl::reset();
}

void LtxConnBlockImpl::reset() {
    if (dim_ == 0) { dim_ = cfg_.dim; ff_ = cfg_.ff_inner; heads_ = cfg_.num_heads; }
    attn1  = register_module("attn1",  LtxAttention(dim_, heads_, cfg_.eps, dim_));
    ff_in  = register_module("ff_in",  nn::Linear(dim_, ff_, true));
    ff_out = register_module("ff_out", nn::Linear(ff_, dim_, true));
}

torch::Tensor LtxConnBlockImpl::forward(const torch::Tensor& x_in,
                                        const std::vector<torch::Tensor>& pe) {
    // Affine-free pre-norms on both branches, plain residual adds — no adaLN
    // and no gate tensors, because this stack is timestep-independent.
    auto x = x_in + attn1->forward(rms_norm_plain(x_in, cfg_.eps), torch::Tensor{}, pe);
    return x + ff_out->forward(torch::gelu(ff_in->forward(rms_norm_plain(x, cfg_.eps)), "tanh"));
}

LtxConnectorImpl::LtxConnectorImpl(const LtxDiTConfig& cfg, int64_t dim, bool audio)
    : cfg_(cfg), dim_(dim ? dim : cfg.dim), audio_(audio) {
    const int64_t ff = audio ? cfg.audio_ff_inner : cfg.ff_inner;
    const int heads  = audio ? cfg.audio_heads    : cfg.num_heads;
    for (int i = 0; i < cfg_.conn_layers; ++i)
        blocks_.push_back(register_module("conn" + std::to_string(i),
                                          LtxConnBlock(cfg_, dim_, ff, heads)));
    learnable_registers = register_parameter("learnable_registers",
                                             nn::construction_empty({cfg_.conn_registers, dim_}));
}

torch::Tensor LtxConnectorImpl::forward(const torch::Tensor& context) {
    torch::NoGradGuard ng;
    const auto B = fb::dim(context, 0), T = fb::dim(context, 1);
    const auto dt = context.scalar_type();
    auto x = context;

    // Registers pad the sequence out to at least 1024. With the LTX tokenizer's
    // own min_length of 1024 this appends nothing — but a shorter context would
    // silently change sequence length without it, so the rule is implemented
    // rather than assumed away.
    if (learnable_registers.defined() && fb::weight_numel(learnable_registers) > 0) {
        const auto nreg = fb::weight_sizes(learnable_registers).at(0);
        const auto target = plan::max(Dim(1024), T);
        const auto dup = plan::ceildiv(target, nreg);
        if (dup * nreg > T) {
            auto tiled = fb::repeat(learnable_registers.to(dt), {dup, 1});
            auto tail  = fb::repeat(fb::narrow(tiled, 0, T, dup * nreg - T).unsqueeze(0), {B, 1, 1});
            x = torch::cat({x, tail}, 1);
        }
    }

    // 1D rotary over the token index, max_pos 4096.
    auto frac = (fb::arange(fb::dim(x, 1),
                     torch::TensorOptions().dtype(torch::kFloat64).device(x.device())) / 4096.0)
                    .unsqueeze(1);
    auto pe = ltx_split_rope(frac, dim_, audio_ ? cfg_.audio_heads : cfg_.num_heads,
                             10000.0, x.device(), dt);

    run_blocks(nullptr, 0, blocks_.size(), [&](std::size_t i) { x = blocks_[i]->forward(x, pe); });
    return rms_norm_plain(x, cfg_.eps);
}

void LtxConnectorImpl::load(const WeightSource& f, torch::Device device, c10::ScalarType dtype) {
    torch::NoGradGuard ng;
    const std::string P = std::string("model.diffusion_model.") +
        (audio_ ? "audio_embeddings_connector." : "video_embeddings_connector.");
    int loaded = 0, missing = 0;

    auto put = [&](torch::Tensor dst, const std::string& key) {
        auto e = f.get(key);
        if (!e) { spdlog::warn("[ltx-conn] missing {}", key); ++missing; return; }
        std::vector<int64_t> sizes(e->shape.begin(), e->shape.end());
        bind_inference_tensor(dst, at::empty(sizes, at::TensorOptions().device(device).dtype(dtype)));
        const auto& source = f.materialize_ready(key, dtype);
        if (!device.is_meta()) PinnedStagingRing::instance().copy_h2d(dst.data_ptr(), source.data_ptr(), fb::weight_bytes(source),
            at::cuda::getCurrentCUDAStream(device.index()).stream(), device.index());
        ++loaded;
    };
    // Same pinned-ring upload as the streaming loader — see load_block().
    auto stage = [&](torch::Tensor& dst, const std::string& key, c10::ScalarType dt) {
        const torch::Tensor& ready = f.materialize_ready(key, dt);
        if (!device.is_meta()) PinnedStagingRing::instance().copy_h2d(
            dst.data_ptr(), ready.data_ptr(), fb::weight_bytes(ready),
            at::cuda::getCurrentCUDAStream(device.index()).stream(), device.index());
    };
    auto put_lin = [&](nn::Linear& l, const std::string& base) {
        const std::string wk = P + base + ".weight";
        auto e   = f.get(wk);
        auto se  = f.get(P + base + ".weight_scale");
        auto se2 = f.get(P + base + ".weight_scale_2");
        // NVFP4 (the dev checkpoint): packed 4-bit weights, an F8_E4M3 per-16
        // block scale and one F32 global scale. Only SOME tensors carry it --
        // the file is mixed, block 0 is bf16 while block 10 is nvfp4 -- so the
        // dispatch is per tensor, never per file.
        //
        // The packed bytes go to the GPU and — on Blackwell — stay packed for a
        // native fp4 tensor-core GEMM. What crosses PCIe is 4 bits per weight,
        // half of fp8's 8, so a streamed block is the CHEAPEST of the three to
        // move; and the fp4 GEMM runs at fp4 rates. Dequantising to bf16 (the
        // fallback below, for pre-Blackwell cards) does neither: it inflates the
        // block 4x on the bus and drops to a bf16 GEMM, which is exactly what
        // made this checkpoint 2.2x SLOWER than the fp8 one instead of faster.
        if (e && se && se2 && e->dtype == "U8"
            && foxburrow::nvfp4::has_nvfp4_tensorcores(device)) {
            std::vector<int64_t> wsizes(e->shape.begin(), e->shape.end());
            auto packed = at::empty(wsizes, at::TensorOptions()
                                                .device(device).dtype(torch::kUInt8));
            stage(packed, wk, torch::kUInt8);
            // Block scale uploaded EXACTLY as stored (still swizzled + row-padded
            // to a multiple of 128) — that is the layout the tensor cores read.
            // Un-swizzling is only for the software dequant path below.
            std::vector<int64_t> ssizes(se->shape.begin(), se->shape.end());
            auto sc = at::empty(ssizes, at::TensorOptions()
                                            .device(device).dtype(c10::kFloat8_e4m3fn));
            stage(sc, P + base + ".weight_scale", c10::kFloat8_e4m3fn);
            auto g2 = transfer_prepared_tensor(
                f.materialize_ready(P + base + ".weight_scale_2", torch::kFloat32), device);
            l->use_nvfp4(std::move(packed), std::move(sc), std::move(g2));
            bind_inference_tensor(l->weight, at::empty({0},
                at::TensorOptions().device(device).dtype(dtype)));
            ++loaded;
            if (l->bias.defined()) put(l->bias, P + base + ".bias");
            return;
        }
        // The packed bytes go to the GPU and the dequant runs there, so what
        // crosses PCIe is 4 bits per weight rather than the 16 it expands to.
        // Pre-Blackwell only: no fp4 tensor cores, so unpack to bf16 and use the
        // ordinary GEMM.
        if (e && se && se2 && e->dtype == "U8") {
            // No out_dim here on purpose: the scale is passed WHOLE (see below),
            // so the row count is never needed. It used to be read for a narrow()
            // that turned out to be wrong.
            const int64_t in_dim = static_cast<int64_t>(e->shape[1]) * 2;
            // (the connector's load, under ModelLoader's Weights scope: the packed copies and the dequantisation
            //  are scratch, never the weight slot's -- a fill's bump cursor only moves forward, so a freed temporary
            //  there spends the slot, E29; the weight is made in the load's lifetime and written from the scratch
            //  result, its shape the packed weight's rows x in_dim)
            auto weight = at::empty({static_cast<int64_t>(e->shape[0]), in_dim},
                                    at::TensorOptions().device(device).dtype(dtype));
            {
                fb::LifetimeScope scratch(fb::Lifetime::Transient);
                auto u8 = transfer_prepared_tensor(f.materialize(wk), device);
                // Scale rows are padded up to a multiple of 128 in this checkpoint;
                // the dequant wants exactly out_dim rows.
                // Passed whole: the scale is in ComfyUI's blocked layout and the
                // dequant undoes the swizzle and the padding together. Narrowing the
                // rows here would silently keep the wrong 32 of 128.
                auto sc = transfer_prepared_tensor(f.materialize(P + base + ".weight_scale"), device);
                const float g = f.materialize_ready(P + base + ".weight_scale_2", torch::kFloat32).item<float>();
                const auto bf = dequant_nvfp4_to_bf16(u8, sc, g, in_dim, /*blocked_scale=*/true);
                if (bf.sizes() != weight.sizes())
                    throw std::logic_error("ltx dit: an NVFP4 weight dequantised to another shape: " + base);
                weight.copy_(bf);
            }
            bind_inference_tensor(l->weight, weight);
            l->weight_fp8   = torch::Tensor();
            l->weight_scale = torch::Tensor();
            l->fp8_gemm_    = false;
            ++loaded;
            if (l->bias.defined()) put(l->bias, P + base + ".bias");
            return;
        }
        if (e && se && e->dtype == "F8_E4M3") {
            std::vector<int64_t> sizes(e->shape.begin(), e->shape.end());
            const float sc = f.materialize_ready(P + base + ".weight_scale",
                                                 torch::kFloat32).item<float>();
            auto g8 = at::empty(sizes, at::TensorOptions().device(device)
                                           .dtype(c10::kFloat8_e4m3fn));
            // pin_memory() here allocated and filled a fresh page-locked buffer
            // on EVERY block load — 290 MiB per block, 48 blocks, every step.
            stage(g8, wk, c10::kFloat8_e4m3fn);
            l->weight_fp8        = std::move(g8);
            l->weight_scale      = torch::full({1}, sc, at::TensorOptions()
                                       .device(device).dtype(torch::kFloat32));
            l->weight_scale_host = sc;
            l->use_prequantized_fp8();
            bind_inference_tensor(l->weight, at::empty({0},
                at::TensorOptions().device(device).dtype(dtype)));
            ++loaded;
        } else {
            put(l->weight, wk);
        }
        if (l->bias.defined() && fb::weight_numel(l->bias) > 0) put(l->bias, P + base + ".bias");
    };

    put(learnable_registers, P + "learnable_registers");
    for (int i = 0; i < cfg_.conn_layers; ++i) {
        const std::string b = "transformer_1d_blocks." + std::to_string(i) + ".";
        auto& cb = blocks_[static_cast<std::size_t>(i)];
        put_lin(cb->attn1->to_q,   b + "attn1.to_q");
        put_lin(cb->attn1->to_k,   b + "attn1.to_k");
        put_lin(cb->attn1->to_v,   b + "attn1.to_v");
        put_lin(cb->attn1->to_out0, b + "attn1.to_out.0");
        put_lin(cb->attn1->to_gate_logits, b + "attn1.to_gate_logits");
        put(cb->attn1->q_norm_w, P + b + "attn1.q_norm.weight");
        put(cb->attn1->k_norm_w, P + b + "attn1.k_norm.weight");
        put_lin(cb->ff_in,  b + "ff.net.0.proj");
        put_lin(cb->ff_out, b + "ff.net.2");
    }
    spdlog::info("[ltx-conn] loaded {} tensors ({} missing)", loaded, missing);
    if (missing) throw std::runtime_error("ltx-conn: missing tensors");
}

// ---------------------------------------------------------------------------
LtxDiTImpl::LtxDiTImpl(const LtxDiTConfig& cfg) : cfg_(cfg) {
    patchify_proj = register_module("patchify_proj", nn::Linear(cfg_.latent_dim, cfg_.dim, true));
    proj_out      = register_module("proj_out",      nn::Linear(cfg_.dim, cfg_.latent_dim, true));
    ts_lin1   = register_module("ts_lin1",   nn::Linear(256, cfg_.dim, true));
    ts_lin2   = register_module("ts_lin2",   nn::Linear(cfg_.dim, cfg_.dim, true));
    adaln_lin = register_module("adaln_lin", nn::Linear(cfg_.dim, 9 * cfg_.dim, true));
    pts_lin1  = register_module("pts_lin1",  nn::Linear(256, cfg_.dim, true));
    pts_lin2  = register_module("pts_lin2",  nn::Linear(cfg_.dim, cfg_.dim, true));
    prompt_adaln_lin = register_module("prompt_adaln_lin",
                                       nn::Linear(cfg_.dim, 2 * cfg_.dim, true));
    scale_shift_table = register_parameter("scale_shift_table", nn::construction_empty({2, cfg_.dim}));
    blocks_.reserve(cfg_.num_layers);
    for (int i = 0; i < cfg_.num_layers; ++i)
        blocks_.push_back(register_module("block" + std::to_string(i), LtxBlock(cfg_)));

    if (cfg_.audio_branch) {
        const int64_t AD = cfg_.audio_dim;
        a_patchify = register_module("a_patchify", nn::Linear(LtxAudioGeom::kFeatures, AD, true));
        a_proj_out = register_module("a_proj_out", nn::Linear(AD, LtxAudioGeom::kFeatures, true));
        a_ts1   = register_module("a_ts1",   nn::Linear(256, AD, true));
        a_ts2   = register_module("a_ts2",   nn::Linear(AD, AD, true));
        a_adaln = register_module("a_adaln", nn::Linear(AD, 9 * AD, true));
        a_pts1  = register_module("a_pts1",  nn::Linear(256, AD, true));
        a_pts2  = register_module("a_pts2",  nn::Linear(AD, AD, true));
        a_prompt_adaln = register_module("a_prompt_adaln", nn::Linear(AD, 2 * AD, true));
        // av_ca scale/shift is 4 rows per side; the gates are 1 row each.
        avv_ss1 = register_module("avv_ss1", nn::Linear(256, cfg_.dim, true));
        avv_ss2 = register_module("avv_ss2", nn::Linear(cfg_.dim, cfg_.dim, true));
        avv_ss  = register_module("avv_ss",  nn::Linear(cfg_.dim, 4 * cfg_.dim, true));
        ava_ss1 = register_module("ava_ss1", nn::Linear(256, AD, true));
        ava_ss2 = register_module("ava_ss2", nn::Linear(AD, AD, true));
        ava_ss  = register_module("ava_ss",  nn::Linear(AD, 4 * AD, true));
        a2vg1 = register_module("a2vg1", nn::Linear(256, cfg_.dim, true));
        a2vg2 = register_module("a2vg2", nn::Linear(cfg_.dim, cfg_.dim, true));
        a2vg  = register_module("a2vg",  nn::Linear(cfg_.dim, cfg_.dim, true));
        v2ag1 = register_module("v2ag1", nn::Linear(256, AD, true));
        v2ag2 = register_module("v2ag2", nn::Linear(AD, AD, true));
        v2ag  = register_module("v2ag",  nn::Linear(AD, AD, true));
        audio_scale_shift_table = register_parameter("audio_scale_shift_table",
                                                     nn::construction_empty({2, AD}));
    }
}

LtxDiTConfig LtxDiTImpl::config_from(const WeightSource& f) {
    LtxDiTConfig c;
    const std::string P = "model.diffusion_model.";
    auto shape = [&](const std::string& k) -> std::vector<int64_t> {
        auto e = f.get(P + k);
        return e ? std::vector<int64_t>(e->shape.begin(), e->shape.end())
                 : std::vector<int64_t>{};
    };
    if (auto s = shape("patchify_proj.weight"); s.size() == 2) { c.dim = s[0]; c.latent_dim = s[1]; }
    if (auto s = shape("transformer_blocks.0.ff.net.0.proj.weight"); s.size() == 2) c.ff_inner = s[0];
    if (auto s = shape("transformer_blocks.0.attn1.to_gate_logits.weight"); s.size() == 2)
        c.num_heads = static_cast<int>(s[0]);          // one logit per head
    if (auto s = shape("transformer_blocks.0.attn2.to_k.weight"); s.size() == 2) c.text_dim = s[1];

    int maxb = -1;
    const std::string bp = P + "transformer_blocks.";
    for (const auto& k : f.keys()) {
        if (k.rfind(bp, 0) != 0) continue;
        const auto dot = k.find('.', bp.size());
        if (dot == std::string::npos) continue;
        try { maxb = std::max(maxb, std::stoi(k.substr(bp.size(), dot - bp.size()))); } catch (...) {}
    }
    if (maxb >= 0) c.num_layers = maxb + 1;

    spdlog::info("[ltx-dit] config from checkpoint: dim {} ff {} layers {} heads {} "
                 "latent {} text {}",
                 c.dim, c.ff_inner, c.num_layers, c.num_heads, c.latent_dim, c.text_dim);
    return c;
}

// SPLIT rotary, per the checkpoint's own config (`"rope_type": "split"`).
//
// `fractional` is [L, n_dims] with every axis already normalised into roughly
// [0,1] by its max_pos. The frequency ladder is a GEOMETRIC sweep from 1 to
// theta — theta^linspace(0,1,n) * pi/2 — not the usual 1/theta^(2i/d), and it
// is evaluated in double because the checkpoint asks for
// `"frequencies_precision": "float64"`: at theta=10000 the top of the ladder
// needs more than fp32's mantissa to stay monotone.
//
// Angles are laid out freq-major/axis-minor (index = f*n_dims + axis), padded
// at the FRONT to dim/2 with cos=1,sin=0, then split per head.
// Returns cos/sin shaped [heads, L, head_dim/2].
std::vector<torch::Tensor> ltx_split_rope(const torch::Tensor& fractional, int64_t inner_dim,
                                          int heads, double theta, torch::Device dev,
                                          c10::ScalarType dt) {
    const int64_t n_dims = fb::raw_size(fractional, 1);   // (the rotary's axes: 3 for video, 1 for time)
    const auto L         = fb::dim(fractional, 0);
    const int64_t n_freq = inner_dim / (2 * n_dims);

    auto f64 = torch::TensorOptions().dtype(torch::kFloat64).device(dev);
    auto lin = torch::linspace(0.0, 1.0, n_freq, f64);
    auto indices = torch::pow(theta, lin) * (M_PI / 2.0);              // [n_freq]

    // freqs[l, f, d] = indices[f] * (fractional[l,d]*2 - 1)
    auto frac = (fractional.to(f64) * 2.0 - 1.0).unsqueeze(-1);        // [L,n_dims,1]
    auto freqs = (frac * indices.view({1, 1, n_freq}))                 // [L,n_dims,n_freq]
                     .transpose(-1, -2);                                // [L,n_freq,n_dims]
    freqs = fb::reshape(freqs, {L, n_freq * n_dims});

    auto cosf = torch::cos(freqs), sinf = torch::sin(freqs);
    const int64_t want = inner_dim / 2;
    const int64_t pad  = want - n_freq * n_dims;
    if (pad > 0) {
        cosf = torch::cat({fb::ones({L, pad}, f64), cosf}, -1);
        sinf = torch::cat({fb::zeros({L, pad}, f64), sinf}, -1);
    }
    const int64_t half_hd = want / heads;
    return {fb::reshape(cosf, {L, heads, half_hd}).transpose(0, 1).to(dt).contiguous(),
            fb::reshape(sinf, {L, heads, half_hd}).transpose(0, 1).to(dt).contiguous()};
}

// Rotate-half over each head's two halves (apply_split_rotary_emb).
// x is [B, L, dim]; cos/sin are [heads, L, head_dim/2].
torch::Tensor apply_split_rope(const torch::Tensor& x, const torch::Tensor& cos,
                               const torch::Tensor& sin, int heads) {
    const auto B = fb::dim(x, 0), L = fb::dim(x, 1);
    const int64_t dim = fb::raw_size(x, 2);   // (the attention's width: the model's)
    const int64_t hd = dim / heads;
    auto xh = fb::view(x, {B, L, heads, hd}).transpose(1, 2);          // [B,H,L,hd]
    auto c = cos.unsqueeze(0), s = sin.unsqueeze(0);                   // [1,H,L,hd/2]
    auto x1 = xh.narrow(-1, 0, hd / 2), x2 = xh.narrow(-1, hd / 2, hd / 2);
    // Write both halves straight into the destination with fused multiply-adds.
    // The naive form built o1 and o2 as separate tensors, cat()ed them, and then
    // transpose().reshape()ed the result -- which is not free, because the
    // transpose makes it non-contiguous and reshape therefore copies the whole
    // thing again. That is four half-width temporaries plus two full-width
    // buffers, for q AND k, in every attention, across 48 blocks.
    //
    // Allocating [B,H,L,hd] here and filling its two halves in place leaves one
    // buffer and one copy. Same operations in the same order at the same dtype
    // -- bit-identical output, purely a traffic fix.
    auto oh   = torch::empty_like(xh);
    auto o1   = oh.narrow(-1, 0, hd / 2);
    auto o2   = oh.narrow(-1, hd / 2, hd / 2);
    torch::mul_out(o1, x1, c);
    o1.addcmul_(x2, s, -1.0);                                          // x1*c - x2*s
    torch::mul_out(o2, x2, c);
    o2.addcmul_(x1, s, 1.0);                                           // x2*c + x1*s
    return fb::reshape(oh.transpose(1, 2), {B, L, dim});
}

// (t,h,w) latent indices -> the fractional coordinates the rotary consumes.
//
// Positions are PIXEL coordinates, and the temporal axis is in SECONDS — so the
// frame rate is genuine conditioning, not bookkeeping. `use_middle_indices_grid`
// means each token sits at the CENTRE of the pixel block it covers, and
// `causal_temporal_positioning` pins the first latent frame to t=0 because it
// represents one frame while every later one represents eight.
torch::Tensor ltx_fractional_coords(const torch::Tensor& pos, double frame_rate,
                                    torch::Device dev) {
    auto opt = torch::TensorOptions().dtype(torch::kFloat64).device(dev);
    auto t = pos.select(0, 0).to(opt), y = pos.select(0, 1).to(opt), xx = pos.select(0, 2).to(opt);

    // Temporal scale 8: start = clamp(8t + 1 - 8, 0), end = 8(t+1) + 1 - 8.
    auto t_start = (t * 8.0 - 7.0).clamp_min(0.0);
    auto t_end   = t * 8.0 + 1.0;
    auto t_mid   = (t_start + t_end) / 2.0 / frame_rate;               // seconds

    auto y_mid = y * 32.0 + 16.0;
    auto x_mid = xx * 32.0 + 16.0;

    // Divide by positional_embedding_max_pos = [20, 2048, 2048].
    return torch::stack({t_mid / 20.0, y_mid / 2048.0, x_mid / 2048.0}, 1);   // [L,3]
}

std::vector<torch::Tensor> LtxDiTImpl::build_rope(const torch::Tensor& pos,
                                                  torch::Device dev, c10::ScalarType dt,
                                                  double frame_rate) {
    // frame_rate is a PER-CALL argument, not a member. It is the RoPE time base,
    // and reading it off the module made the DiT un-shareable: two lanes
    // denoising from one copy would overwrite each other's fps between enqueue
    // and use, silently giving one job the other's temporal coordinates.
    return ltx_split_rope(ltx_fractional_coords(pos, frame_rate, dev),
                          cfg_.dim, cfg_.num_heads, 10000.0, dev, dt);
}

// The configured depth ([ltx] prefetch_depth). The FOXBURROW_LTX_PREFETCH
// env override that used to live here was dead: the startup tripwire aborts
// the daemon on any FOXBURROW_* variable (no env-var tunables), so the only
// thing setting it could do was refuse to start.

torch::Tensor LtxDiTImpl::forward(const torch::Tensor& x_in, const torch::Tensor& context,
                                  double sigma, const torch::Tensor& pos, double frame_rate,
                                  const Dim& cond_tokens, double cond_sigma) {
    const auto dt = x_in.scalar_type();
    const auto B = fb::dim(x_in, 0);

    auto x = patchify_proj->forward(x_in);                        // [B,L,dim]

    // adaLN: sinusoidal timestep -> MLP -> per-block modulation vector.
    // Row 0 = conditioning timestep (0), row 1 = the live sigma. With no
    // conditioning only row 1 exists and everything broadcasts as before.
    const bool i2v = cond_tokens > 0;
    auto tvals = i2v ? torch::tensor({static_cast<float>(cond_sigma * 1000.0),
                                      static_cast<float>(sigma * 1000.0)},
                                     torch::TensorOptions().dtype(torch::kFloat32).device(x.device()))
                     : torch::full({1}, static_cast<float>(sigma * 1000.0),
                                   torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));
    auto emb = sinusoidal_timestep_embedding(tvals, 256).to(dt);
    emb = ts_lin2->forward(torch::silu(ts_lin1->forward(emb)));    // [rows,dim]
    // Expanded to the real batch: CFG batches cond+uncond so each streamed block
    // is pulled over PCIe ONCE per step instead of once per branch. The timestep
    // is identical across the batch, so this is a broadcast -- but the blocks
    // reshape by B, so the rows have to actually be there.
    auto ts = expand_batch(adaln_lin->forward(torch::silu(emb)), B);   // [B,rows,9*dim]
    auto emb_ts = expand_batch(emb, B);                               // [B,rows,dim]
    // The prompt stream runs its OWN adaLN (prompt_adaln_single) from the same
    // global timestep — compute_prompt_timestep takes a max over tokens, which
    // with one timestep for the whole clip is that value. Slicing the main adaLN
    // instead would feed the cross-attention the self-attention's shift/scale.
    // compute_prompt_timestep takes the MAX over tokens; with the I2V pair
    // {0, sigma} that is sigma, so the prompt stream stays single-valued even
    // when the video stream is masked.
    auto tmax = fb::full({B}, static_cast<float>(sigma * 1000.0),
                         torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));
    auto pemb = pts_lin2->forward(torch::silu(pts_lin1->forward(
                    sinusoidal_timestep_embedding(tmax, 256).to(dt))));
    auto prompt_ts = prompt_adaln_lin->forward(torch::silu(pemb)).unsqueeze(1);

    auto pe = build_rope(pos, x.device(), dt, frame_rate);
    // One walk, resident or streamed (the stage's session: block i+depth crosses PCIe on the copy stream
    // while block i computes).
    if (cfg_.stream_blocks && !stream_session_) throw std::logic_error("streamed LTX forward has no execution session");
    run_blocks(stream_session_.get(), 0, blocks_.size(), [&](std::size_t i) {
        x = blocks_[i]->forward(x, context, ts, prompt_ts, pe, cond_tokens);
    });

    // Final modulation then project back to latent channels.
    return proj_out->forward(output_modulation(rms_norm_plain(x, cfg_.eps), scale_shift_table, emb_ts, cond_tokens));
}

// ---------------------------------------------------------------------------
// Load exactly ONE transformer block's weights. Split out of load() so the
// streaming path can pull a block on demand and drop it again — the full model
// is 25 GiB of fp8 against a 15.4 GiB card once the audio branch exists, so
// holding all 48 resident is not an option.
void LtxDiTImpl::load_block_streamed_(int idx) {
    TORCH_CHECK(stream_host_, "ltx-dit: streamed execution requires a prepared host master");
    load_block(nullptr, idx, stream_device_, stream_dtype_);
}

void LtxDiTImpl::load_block(SafetensorsFile* f, int idx, torch::Device device,
                            c10::ScalarType dtype) {
    // A streamed block is still WEIGHTS -- it is read by every step until it is
    // freed again, so it must not sit in a band that resets at the stage
    // boundary. (The ring path brackets its own entry; this covers the blocks
    // loaded outside one.)
    fb::LifetimeScope _fb_weights(fb::Lifetime::Weights);
    // HOST-MASTER-FIRST source. Same lookups, RAM instead of the mmap when a
    // master exists. A miss against a present master is a REAL miss -- falling
    // back to the file would silently reintroduce the disk read the master
    // exists to remove and hide a mis-built master.
    // ONE source abstraction (weight_source.hpp) -- master first, file only
    // when there is no master. This used to be a private struct here that
    // duplicated WeightSource line for line; two copies of a hot per-block
    // lookup are two places for the same bug. The thin adapter keeps the
    // call sites below (S.has / S.raw / S.ready with value-typed Info)
    // exactly as they were.
    struct Src {
        WeightSource ws;
        struct Info {
            bool                 ok = false;
            std::vector<int64_t> shape;
            std::string          dtype;
            explicit operator bool() const { return ok; }
        };
        Info has(const std::string& k) const {
            Info o;
            if (auto e = ws.get(k)) { o.ok = true; o.shape = e->shape; o.dtype = e->dtype; }
            return o;
        }
        torch::Tensor raw(const std::string& k) const { return ws.materialize(k); }
        torch::Tensor ready(const std::string& k, c10::ScalarType dt) const {
            return ws.materialize_ready(k, dt);
        }
    } S{WeightSource(stream_host_.get(), f)};
    TORCH_CHECK(stream_host_ || f != nullptr, "ltx-dit load_block: no source");

    torch::NoGradGuard ng;
    const std::string P = "model.diffusion_model.";
    int loaded = 0, missing = 0, fp8n = 0;
    // Every upload goes through the pinned staging ring on the CURRENT stream.
    // This matters for more than tidiness: a copy out of PAGEABLE host memory
    // is synchronous no matter what non_blocking says, so the old
    // copy_(materialize(...)) form could never overlap with compute and made
    // the prefetcher strictly slower than sequential streaming. materialize_ready
    // memoises the dtype conversion, so after the first step each block is a
    // pure staged byte copy.
    // Stage through page-locked host memory. A copy out of PAGEABLE memory is
    // synchronous no matter what non_blocking says and runs at roughly half the
    // rate; pinning first measured 5.36 s/step against 6.84 for the plain
    // pageable copy at 960x544x73. The weights are the bulk of the bytes moved
    // (the whole 23.5 GiB checkpoint streams every denoise step), so this is
    // where the time is.
    // (The lambda now does what the comment above says: the previous form
    // converted, pinned a fresh buffer and copy_()'d on every block, memoising
    // nothing -- the connector loader's form, mirrored here.)
    auto stage = [&](torch::Tensor& dst, const std::string& key, c10::ScalarType dt) {
        const torch::Tensor& ready = S.ready(key, dt);
        if (!device.is_meta()) PinnedStagingRing::instance().copy_h2d(
            dst.data_ptr(), ready.data_ptr(), fb::weight_bytes(ready),
            at::cuda::getCurrentCUDAStream(device.index()).stream(), device.index());
    };
    auto put = [&](torch::Tensor dst, const std::string& key) {
        auto e = S.has(key);
        if (!e) { ++missing; return; }
        std::vector<int64_t> sizes(e.shape.begin(), e.shape.end());
        bind_inference_tensor(dst, at::empty(sizes, at::TensorOptions().device(device).dtype(dtype)));
        auto d = dst.data();
        stage(d, key, dtype);
        ++loaded;
    };
    auto put_lin = [&](nn::Linear& l, const std::string& base) {
        const std::string wk = P + base + ".weight";
        auto e   = S.has(wk);
        auto se  = S.has(P + base + ".weight_scale");
        auto se2 = S.has(P + base + ".weight_scale_2");
        // NVFP4 (the dev checkpoint): packed 4-bit weights, an F8_E4M3 per-16
        // block scale and one F32 global scale. Only SOME tensors carry it --
        // the file is mixed, block 0 is bf16 while block 10 is nvfp4 -- so the
        // dispatch is per tensor, never per file.
        //
        // The packed bytes go to the GPU and — on Blackwell — stay packed for a
        // native fp4 tensor-core GEMM. What crosses PCIe is 4 bits per weight,
        // half of fp8's 8, so a streamed block is the CHEAPEST of the three to
        // move; and the fp4 GEMM runs at fp4 rates. Dequantising to bf16 (the
        // fallback below, for pre-Blackwell cards) does neither: it inflates the
        // block 4x on the bus and drops to a bf16 GEMM, which is exactly what
        // made this checkpoint 2.2x SLOWER than the fp8 one instead of faster.
        if (e && se && se2 && e.dtype == "U8"
            && foxburrow::nvfp4::has_nvfp4_tensorcores(device)) {
            std::vector<int64_t> wsizes(e.shape.begin(), e.shape.end());
            auto packed = at::empty(wsizes, at::TensorOptions()
                                                .device(device).dtype(torch::kUInt8));
            stage(packed, wk, torch::kUInt8);
            // Block scale uploaded EXACTLY as stored (still swizzled + row-padded
            // to a multiple of 128) — that is the layout the tensor cores read.
            // Un-swizzling is only for the software dequant path below.
            std::vector<int64_t> ssizes(se.shape.begin(), se.shape.end());
            auto sc = at::empty(ssizes, at::TensorOptions()
                                            .device(device).dtype(c10::kFloat8_e4m3fn));
            stage(sc, P + base + ".weight_scale", c10::kFloat8_e4m3fn);
            auto g2 = transfer_prepared_tensor(
                S.ready(P + base + ".weight_scale_2", torch::kFloat32), device);
            l->use_nvfp4(std::move(packed), std::move(sc), std::move(g2));
            bind_inference_tensor(l->weight, at::empty({0},
                at::TensorOptions().device(device).dtype(dtype)));
            ++loaded;
            if (l->bias.defined()) put(l->bias, P + base + ".bias");
            return;
        }
        // The packed bytes go to the GPU and the dequant runs there, so what
        // crosses PCIe is 4 bits per weight rather than the 16 it expands to.
        // Pre-Blackwell only: no fp4 tensor cores, so unpack to bf16 and use the
        // ordinary GEMM.
        if (e && se && se2 && e.dtype == "U8") {
            // No out_dim here on purpose: the scale is passed WHOLE (see below),
            // so the row count is never needed. It used to be read for a narrow()
            // that turned out to be wrong.
            const int64_t in_dim = static_cast<int64_t>(e.shape[1]) * 2;
            // (load_block, under its own Weights scope: inside a ring fill a Weights allocation bumps the ring
            //  entry, inside a weight fill the slot -- so the weight is made in that lifetime and the packed copies
            //  and the dequantisation are Transient scratch, never spending the slot or the ring entry, whose
            //  declared layout holds only the block's own tensors)
            auto weight = at::empty({static_cast<int64_t>(e.shape[0]), in_dim},
                                    at::TensorOptions().device(device).dtype(dtype));
            {
                fb::LifetimeScope scratch(fb::Lifetime::Transient);
                auto u8 = transfer_prepared_tensor(S.raw(wk), device);
                // Scale rows are padded up to a multiple of 128 in this checkpoint;
                // the dequant wants exactly out_dim rows.
                // Passed whole: the scale is in ComfyUI's blocked layout and the
                // dequant undoes the swizzle and the padding together. Narrowing the
                // rows here would silently keep the wrong 32 of 128.
                auto sc = transfer_prepared_tensor(S.raw(P + base + ".weight_scale"), device);
                const float g = S.ready(P + base + ".weight_scale_2", torch::kFloat32).item<float>();
                const auto bf = dequant_nvfp4_to_bf16(u8, sc, g, in_dim, /*blocked_scale=*/true);
                if (bf.sizes() != weight.sizes())
                    throw std::logic_error("ltx dit: an NVFP4 weight dequantised to another shape: " + base);
                weight.copy_(bf);
            }
            bind_inference_tensor(l->weight, weight);
            l->weight_fp8   = torch::Tensor();
            l->weight_scale = torch::Tensor();
            l->fp8_gemm_    = false;
            ++loaded;
            if (l->bias.defined()) put(l->bias, P + base + ".bias");
            return;
        }
        if (e && se && e.dtype == "F8_E4M3") {
            std::vector<int64_t> sizes(e.shape.begin(), e.shape.end());
            const float sc = S.ready(P + base + ".weight_scale",
                                                 torch::kFloat32).item<float>();
            auto g8 = at::empty(sizes, at::TensorOptions().device(device)
                                           .dtype(c10::kFloat8_e4m3fn));
            // pin_memory() here allocated and filled a fresh page-locked buffer
            // on EVERY block load — 290 MiB per block, 48 blocks, every step.
            stage(g8, wk, c10::kFloat8_e4m3fn);
            l->weight_fp8        = std::move(g8);
            l->weight_scale      = torch::full({1}, sc, at::TensorOptions()
                                       .device(device).dtype(torch::kFloat32));
            l->weight_scale_host = sc;
            l->use_prequantized_fp8();
            bind_inference_tensor(l->weight, at::empty({0},
                at::TensorOptions().device(device).dtype(dtype)));
            ++loaded; ++fp8n;
        } else {
            put(l->weight, wk);
        }
        // NOT gated on numel(): free_block() leaves the bias as a defined but
        // EMPTY tensor, so a numel()>0 guard silently skips reloading it on the
        // next stream-in and the forward then broadcasts against size 0.
        if (l->bias.defined()) put(l->bias, P + base + ".bias");
    };

    const std::string b = "transformer_blocks." + std::to_string(idx) + ".";
    auto& blk = blocks_[static_cast<std::size_t>(idx)];
    for (auto* a : {&blk->attn1, &blk->attn2}) {
        const std::string an = (a == &blk->attn1) ? "attn1." : "attn2.";
        put_lin((*a)->to_q,   b + an + "to_q");
        put_lin((*a)->to_k,   b + an + "to_k");
        put_lin((*a)->to_v,   b + an + "to_v");
        put_lin((*a)->to_out0, b + an + "to_out.0");
        put_lin((*a)->to_gate_logits, b + an + "to_gate_logits");
        put((*a)->q_norm_w, P + b + an + "q_norm.weight");
        put((*a)->k_norm_w, P + b + an + "k_norm.weight");
    }
    put_lin(blk->ff_in,  b + "ff.net.0.proj");
    put_lin(blk->ff_out, b + "ff.net.2");
    put(blk->scale_shift_table,        P + b + "scale_shift_table");
    put(blk->prompt_scale_shift_table, P + b + "prompt_scale_shift_table");

    if (cfg_.audio_branch) {
        auto put_attn = [&](LtxAttention& a, const std::string& an) {
            put_lin(a->to_q,   b + an + "to_q");
            put_lin(a->to_k,   b + an + "to_k");
            put_lin(a->to_v,   b + an + "to_v");
            put_lin(a->to_out0, b + an + "to_out.0");
            put_lin(a->to_gate_logits, b + an + "to_gate_logits");
            put(a->q_norm_w, P + b + an + "q_norm.weight");
            put(a->k_norm_w, P + b + an + "k_norm.weight");
        };
        put_attn(blk->audio_attn1, "audio_attn1.");
        put_attn(blk->audio_attn2, "audio_attn2.");
        put_attn(blk->a2v_attn,    "audio_to_video_attn.");
        put_attn(blk->v2a_attn,    "video_to_audio_attn.");
        put_lin(blk->audio_ff_in,  b + "audio_ff.net.0.proj");
        put_lin(blk->audio_ff_out, b + "audio_ff.net.2");
        put(blk->audio_scale_shift_table,        P + b + "audio_scale_shift_table");
        put(blk->audio_prompt_scale_shift_table, P + b + "audio_prompt_scale_shift_table");
        put(blk->sst_a2v_ca_video, P + b + "scale_shift_table_a2v_ca_video");
        put(blk->sst_a2v_ca_audio, P + b + "scale_shift_table_a2v_ca_audio");
    }
    if (missing)
        throw std::runtime_error("ltx-dit: block " + std::to_string(idx) + " missing " +
                                 std::to_string(missing) + " tensors");
}

// Release a block's device weights. The module keeps its shape metadata so the
// next load_block() can refill it in place.
// Queue block `idx`'s weights on the copy stream. Out-of-range is a no-op so
// the tail of the loop simply stops issuing.
LtxDiTImpl::~LtxDiTImpl() {
    try { clear_graph_storage_(); } catch (...) {}
}

// The stage's streaming session over the host master: block i is every host tensor under
// "model.diffusion_model.transformer_blocks.<i>.", loaded by load_block_streamed_ and released by free_block.
void LtxDiTImpl::begin_stream_session() {
    if (!stream_host_ || stream_session_)
        throw std::logic_error("LTX streaming session requires an idle prepared host master");
    std::vector<std::string> prefixes;
    std::vector<StreamedBlockSequence::Block> sequence;
    for (std::size_t i = 0; i < blocks_.size(); ++i) {
        prefixes.push_back("model.diffusion_model.transformer_blocks." + std::to_string(i) + ".");
        const auto index = static_cast<int>(i);
        sequence.push_back({prefixes.back(), blocks_[i].ptr(), "ltx-block",
                            [this, index](const Weights&) { load_block_streamed_(index); },
                            [this, index] { free_block(index); }});
    }
    stream_session_ = std::make_unique<StreamedBlockSequence>(keyed_block_source(stream_host_, prefixes),
                                                              stream_device_, stream_dtype_, std::string{},
                                                              std::move(sequence));
    spdlog::info("[ltx-dit] streaming session over {} blocks", blocks_.size());
}

void LtxDiTImpl::end_stream_session() { stream_session_.reset(); }

// The block buffers are FILLED on the prefetcher's COPY stream and READ on the
// COMPUTE stream. The free below is observed by the caching allocator on
// whatever stream is current on this host thread, not the compute stream where
// the forward kernels may still be reading. Without this record the allocator
// can hand the storage straight back to the next copy-stream prefetch and the
// H->D overwrites memory an in-flight forward is still reading. Recording the
// compute stream defers reuse until it has passed the last enqueued read.
static inline void ltx_record_compute_stream(const torch::Tensor& t) {
    if (!t.defined() || !t.is_cuda() || fb::weight_numel(t) == 0) return;
    c10::cuda::CUDACachingAllocator::recordStream(
        t.storage().data_ptr(), at::cuda::getCurrentCUDAStream(t.device().index()));
}

void LtxDiTImpl::free_block(int idx) {
    auto& blk = blocks_[static_cast<std::size_t>(idx)];
    auto drop = [](nn::Linear& l) {
        ltx_record_compute_stream(l->weight_fp8);
        ltx_record_compute_stream(l->weight_scale);
        ltx_record_compute_stream(l->weight);
        ltx_record_compute_stream(l->bias);
        // NVFP4 packed weights live in their own slots, off the bf16 `weight`.
        // free_block must release them too or a streamed-out block keeps its
        // 4-bit blob resident and nvfp4_gemm_ stays set against a freed weight.
        ltx_record_compute_stream(l->weight_fp4);
        ltx_record_compute_stream(l->weight_scale_blocked);
        ltx_record_compute_stream(l->weight_scale_2);
        // RELEASE THE STORAGE, KEEP THE REGISTRATION.
        //
        // These are registered buffers now (see LinearNoInit::use_nvfp4), so
        // assigning an undefined Tensor here severs the member from the module's
        // buffer map — and the next load_block's set_data() then lands on an
        // undefined variable and throws "incompatible tensor type". That is
        // exactly what broke streaming: resident cards never call free_block, so
        // it only fired where blocks stream.
        //
        // set_data(empty) is what the surrounding code already does for the
        // registered `weight` and `bias` two lines down, for the same reason. It
        // drops the storage (0 elements) while leaving dtype, device and
        // registration intact.
        auto release = [](torch::Tensor& t) {
            if (t.defined()) bind_inference_tensor(t, torch::empty({0}, t.options()));
        };
        release(l->weight_fp8);
        release(l->weight_scale);
        release(l->weight_fp4);
        release(l->weight_scale_blocked);
        release(l->weight_scale_2);
        l->fp8_gemm_ = false;
        l->nvfp4_gemm_ = false;
        bind_inference_tensor(l->weight, torch::empty({0}, l->weight.options()));
        if (l->bias.defined()) bind_inference_tensor(l->bias, torch::empty({0}, l->bias.options()));
    };
    for (auto* a : {&blk->attn1, &blk->attn2}) {
        drop((*a)->to_q); drop((*a)->to_k); drop((*a)->to_v);
        drop((*a)->to_out0); drop((*a)->to_gate_logits);
        ltx_record_compute_stream((*a)->q_norm_w);
        ltx_record_compute_stream((*a)->k_norm_w);
        bind_inference_tensor((*a)->q_norm_w, torch::empty({0}, (*a)->q_norm_w.options()));
        bind_inference_tensor((*a)->k_norm_w, torch::empty({0}, (*a)->k_norm_w.options()));
    }
    drop(blk->ff_in); drop(blk->ff_out);
    auto clear = [](torch::Tensor& t) {
        ltx_record_compute_stream(t);
        bind_inference_tensor(t, torch::empty({0}, t.options()));
    };
    clear(blk->scale_shift_table);
    clear(blk->prompt_scale_shift_table);
    if (cfg_.audio_branch) {
        for (auto* a : {&blk->audio_attn1, &blk->audio_attn2, &blk->a2v_attn, &blk->v2a_attn}) {
            drop((*a)->to_q); drop((*a)->to_k); drop((*a)->to_v);
            drop((*a)->to_out0); drop((*a)->to_gate_logits);
            clear((*a)->q_norm_w); clear((*a)->k_norm_w);
        }
        drop(blk->audio_ff_in); drop(blk->audio_ff_out);
        clear(blk->audio_scale_shift_table);
        clear(blk->audio_prompt_scale_shift_table);
        clear(blk->sst_a2v_ca_video);
        clear(blk->sst_a2v_ca_audio);
    }
}

void LtxDiTImpl::load(const WeightSource& f, torch::Device device, c10::ScalarType dtype) {
    torch::NoGradGuard ng;
    // WEIGHTS, not Transient (section 0.1). This loader builds its device
    // tensors per-tensor rather than through allocate_storage_on -- the file is
    // mixed fp8/NVFP4/bf16 and a uniform walk cannot reproduce it -- which is a
    // reason for its own loop and no reason at all to inherit the enclosing
    // stage's lifetime. Tagged Transient, ~14 GiB of DiT is served from a lane
    // band sized in hundreds of MiB, misses, and falls through to the stock
    // allocator on a card whose arena holds nearly all the VRAM.
    fb::LifetimeScope _fb_weights(fb::Lifetime::Weights);
    // ONE contiguous weight slot for the resident load, at the plan's declared layout ("ltx-dit-base", the same walk
    // on Meta): ~10 GiB of per-tensor allocations otherwise scatter through the durable band, each its own arena
    // allocation, and no fill stream (E53) carries their copies (begin_weight_fill says when it cannot open the
    // slot). A streamed DiT has no fixed home. The LoRAs attach after this load, outside the slot.
    const DeclaredWeightFill dit_fill(device, "ltx-dit-base", DeclaredWeightFill::Covers::part,
                                      DeclaredWeightFill::Key::tenant, !cfg_.stream_blocks);
    const std::string P = "model.diffusion_model.";
    int loaded = 0, missing = 0, fp8n = 0;

    auto put = [&](torch::Tensor dst, const std::string& key) {
        auto e = f.get(key);
        if (!e) { spdlog::warn("[ltx-dit] missing {}", key); ++missing; return; }
        const auto stored = safetensors_dtype_to_torch(e->dtype);
        const auto tdt = at::isFloatingType(stored) ? dtype : stored;
        const auto cpu = f.materialize_ready(key, tdt);
        std::vector<int64_t> sizes(e->shape.begin(), e->shape.end());
        bind_inference_tensor(dst, at::empty(sizes, at::TensorOptions().device(device).dtype(tdt)));
        if (!device.is_meta()) PinnedStagingRing::instance().copy_h2d(dst.data_ptr(), cpu.data_ptr(), fb::weight_bytes(cpu),
            at::cuda::getCurrentCUDAStream(device.index()).stream(), device.index());
        ++loaded;
    };

    // Comfy mixed-precision fp8: an E4M3 weight beside an F32 scalar
    // `.weight_scale`, plus a `.comfy_quant` JSON blob that only restates the
    // format. Only 44 of the 48 blocks are quantised — the rest are plain BF16 —
    // so this has to branch per tensor rather than per model.
    auto put_lin = [&](nn::Linear& l, const std::string& base) {
        const std::string wk = P + base + ".weight";
        auto e = f.get(wk);
        auto se = f.get(P + base + ".weight_scale");
        if (e && se && e->dtype == "F8_E4M3") {
            std::vector<int64_t> sizes(e->shape.begin(), e->shape.end());
            const float sc = f.materialize_ready(P + base + ".weight_scale", torch::kFloat32).item<float>();
            auto g8 = at::empty(sizes, at::TensorOptions().device(device)
                                           .dtype(c10::kFloat8_e4m3fn));
            const auto source = f.materialize(wk);
            if (!device.is_meta()) PinnedStagingRing::instance().copy_h2d(g8.data_ptr(), source.data_ptr(), fb::weight_bytes(source),
                at::cuda::getCurrentCUDAStream(device.index()).stream(), device.index());
            l->weight_fp8        = std::move(g8);
            l->weight_scale      = torch::full({1}, sc, at::TensorOptions()
                                       .device(device).dtype(torch::kFloat32));
            l->weight_scale_host = sc;
            l->use_prequantized_fp8();
            bind_inference_tensor(l->weight, at::empty({0},
                at::TensorOptions().device(device).dtype(dtype)));
            ++loaded; ++fp8n;
        } else {
            put(l->weight, wk);
        }
        if (l->bias.defined() && fb::weight_numel(l->bias) > 0) put(l->bias, P + base + ".bias");
    };

    put_lin(patchify_proj, "patchify_proj");
    put_lin(proj_out,      "proj_out");
    put_lin(ts_lin1,   "adaln_single.emb.timestep_embedder.linear_1");
    put_lin(ts_lin2,   "adaln_single.emb.timestep_embedder.linear_2");
    put_lin(adaln_lin, "adaln_single.linear");
    put_lin(pts_lin1,  "prompt_adaln_single.emb.timestep_embedder.linear_1");
    put_lin(pts_lin2,  "prompt_adaln_single.emb.timestep_embedder.linear_2");
    put_lin(prompt_adaln_lin, "prompt_adaln_single.linear");
    put(scale_shift_table, P + "scale_shift_table");

    if (cfg_.audio_branch) {
        put_lin(a_patchify, "audio_patchify_proj");
        put_lin(a_proj_out, "audio_proj_out");
        put_lin(a_ts1,   "audio_adaln_single.emb.timestep_embedder.linear_1");
        put_lin(a_ts2,   "audio_adaln_single.emb.timestep_embedder.linear_2");
        put_lin(a_adaln, "audio_adaln_single.linear");
        put_lin(a_pts1,  "audio_prompt_adaln_single.emb.timestep_embedder.linear_1");
        put_lin(a_pts2,  "audio_prompt_adaln_single.emb.timestep_embedder.linear_2");
        put_lin(a_prompt_adaln, "audio_prompt_adaln_single.linear");
        put_lin(avv_ss1, "av_ca_video_scale_shift_adaln_single.emb.timestep_embedder.linear_1");
        put_lin(avv_ss2, "av_ca_video_scale_shift_adaln_single.emb.timestep_embedder.linear_2");
        put_lin(avv_ss,  "av_ca_video_scale_shift_adaln_single.linear");
        put_lin(ava_ss1, "av_ca_audio_scale_shift_adaln_single.emb.timestep_embedder.linear_1");
        put_lin(ava_ss2, "av_ca_audio_scale_shift_adaln_single.emb.timestep_embedder.linear_2");
        put_lin(ava_ss,  "av_ca_audio_scale_shift_adaln_single.linear");
        put_lin(a2vg1, "av_ca_a2v_gate_adaln_single.emb.timestep_embedder.linear_1");
        put_lin(a2vg2, "av_ca_a2v_gate_adaln_single.emb.timestep_embedder.linear_2");
        put_lin(a2vg,  "av_ca_a2v_gate_adaln_single.linear");
        put_lin(v2ag1, "av_ca_v2a_gate_adaln_single.emb.timestep_embedder.linear_1");
        put_lin(v2ag2, "av_ca_v2a_gate_adaln_single.emb.timestep_embedder.linear_2");
        put_lin(v2ag,  "av_ca_v2a_gate_adaln_single.linear");
        put(audio_scale_shift_table, P + "audio_scale_shift_table");
    }

    // Streaming keeps the per-block weights on the host and pulls them in
    // during forward. The non-block parameters above are small and stay
    // resident.
    stream_device_ = device;
    stream_dtype_  = dtype;
    if (!cfg_.stream_blocks) {
        // RESIDENT: all blocks land now. load_block reads the master when
        // stream_host_ is set (the pipeline installs it BEFORE calling load()
        // on a master-driven reload) and the file pointer otherwise -- which
        // is the cold path, where `f` wraps the transient file.
        SafetensorsFile* ff = stream_host_ ? nullptr : &f.file_or_throw("ltx-dit resident load");
        for (int i = 0; i < cfg_.num_layers; ++i) load_block(ff, i, device, dtype);
    } else {
        spdlog::info("[ltx-dit] block streaming ENABLED ({} blocks held on host)",
                     cfg_.num_layers);
    }

    spdlog::info("[ltx-dit] loaded {} tensors ({} missing) onto {} as {} — {} native fp8",
                 loaded, missing, device.str(), c10::toString(dtype), fp8n);
    if (missing) throw std::runtime_error("ltx-dit: " + std::to_string(missing) +
                                          " missing tensors");
    dit_fill.validate(*this);
}

// ---------------------------------------------------------------------------
// A module is found by its name in ONE spelling (lora_canon_module), and a
// low-rank pair by lora_down_stem / lora_up_key: lora_keys.hpp, shared with
// the other loaders and the registry's classifier.

torch::Tensor LtxDiTImpl::block0_forward(const torch::Tensor& x, const torch::Tensor& ctx,
                                         const torch::Tensor& ts, const torch::Tensor& pts,
                                         const std::vector<torch::Tensor>& pe) {
    return blocks_[0]->forward(x, ctx, ts, pts, pe, /*cond_tokens=*/Dim(0));
}

torch::Tensor LtxDiTImpl::block0_forward_cond(const torch::Tensor& x, const torch::Tensor& ctx,
                                              const torch::Tensor& ts, const torch::Tensor& pts,
                                              const std::vector<torch::Tensor>& pe,
                                              int64_t cond_tokens) {
    return blocks_[0]->forward(x, ctx, ts, pts, pe, Dim(cond_tokens));
}


// Joint audio+video forward. Mirrors LTXAVModel: both streams share the same
// sigma, each has its own adaLN stack, and the cross-modal modulation has its
// own four adaLN stacks (scale/shift per side, gate per direction).
std::pair<torch::Tensor, torch::Tensor>
LtxDiTImpl::forward_av(const torch::Tensor& x_in, const torch::Tensor& ax_in,
                       const torch::Tensor& v_context, const torch::Tensor& a_context,
                       double sigma, const torch::Tensor& pos, double frame_rate,
                       const Dim& cond_tokens, double cond_sigma,
                       const torch::Tensor& sigma_override) {
    const auto dt = x_in.scalar_type();
    const auto B = fb::dim(x_in, 0);

    auto x  = patchify_proj->forward(x_in);
    auto ax = a_patchify->forward(ax_in.to(dt));

    // Timestep embeddings. cond_sigma only affects the VIDEO stream (the guide
    // lives there); audio sees the plain sigma.
    const bool i2v = cond_tokens > 0;
    auto topts = torch::TensorOptions().dtype(torch::kFloat32).device(x.device());
    // tvals/t1/tmax normally materialise from the double args. The CUDA-graph path
    // passes a static [2] buffer {cond_sigma*1000, sigma*1000} instead, overwritten
    // before each replay, so no per-step host->device tensor is created INSIDE the
    // captured region — the single op that made this forward un-capturable.
    torch::Tensor tvals, t1, tmax;
    if (sigma_override.defined()) {
        const auto& so = sigma_override;                 // [2]
        tvals = i2v ? so : so.narrow(0, 1, 1);
        t1    = so.narrow(0, 1, 1);
        tmax  = fb::expand(so.narrow(0, 1, 1), {B}).contiguous();
    } else {
        tvals = i2v ? torch::tensor({static_cast<float>(cond_sigma * 1000.0),
                                     static_cast<float>(sigma * 1000.0)}, topts)
                    : torch::full({1}, static_cast<float>(sigma * 1000.0), topts);
        t1    = torch::full({1}, static_cast<float>(sigma * 1000.0), topts);
        tmax  = fb::full({B}, static_cast<float>(sigma * 1000.0), topts);
    }

    auto emb = ts_lin2->forward(torch::silu(ts_lin1->forward(
                   sinusoidal_timestep_embedding(tvals, 256).to(dt))));
    // Expanded to the real batch: CFG runs cond+uncond as ONE batch so each
    // streamed block crosses PCIe once per step rather than once per branch.
    // The timestep is the same for both, so this is a broadcast -- but the
    // blocks reshape by B, so the rows must exist.
    auto ts      = expand_batch(adaln_lin->forward(torch::silu(emb)), B);
    auto emb_ts  = expand_batch(emb, B);

    auto pemb = pts_lin2->forward(torch::silu(pts_lin1->forward(
                    sinusoidal_timestep_embedding(tmax, 256).to(dt))));
    auto prompt_ts = prompt_adaln_lin->forward(torch::silu(pemb)).unsqueeze(1);

    // Same reasoning as ts/emb_ts above: everything the blocks reshape by B has
    // to carry B rows.
    auto mk = [&](nn::Linear& l1, nn::Linear& l2, nn::Linear& out) {
        auto e = l2->forward(torch::silu(l1->forward(
                     sinusoidal_timestep_embedding(t1, 256).to(dt))));
        return expand_batch(out->forward(torch::silu(e)), B);     // [B,1,*]
    };
    LtxBlockImpl::AVArgs av;
    av.a_ts         = mk(a_ts1,  a_ts2,  a_adaln);
    av.a_prompt_ts  = mk(a_pts1, a_pts2, a_prompt_adaln);
    av.v_cross_ss   = mk(avv_ss1, avv_ss2, avv_ss);
    av.a_cross_ss   = mk(ava_ss1, ava_ss2, ava_ss);
    av.v_cross_gate = mk(a2vg1, a2vg2, a2vg);
    av.a_cross_gate = mk(v2ag1, v2ag2, v2ag);

    auto pe = build_rope(pos, x.device(), dt, frame_rate);

    // Audio rotary: 1D over latent index, max_pos 20 like the video time axis,
    // expressed in SECONDS (index / latents_per_second).
    auto afrac = (fb::arange(fb::dim(ax, 1),
                      torch::TensorOptions().dtype(torch::kFloat64).device(x.device()))
                      / LtxAudioGeom::kLatentsPerSecond / 20.0).unsqueeze(1);
    av.a_pe = ltx_split_rope(afrac, cfg_.audio_dim, cfg_.audio_heads, 10000.0, x.device(), dt);

    // Cross-modal rotaries: the video side collapses to its TIME axis only (no
    // spatial component), so both sides live on a common clock.
    auto vt = ltx_fractional_coords(pos, frame_rate, x.device()).narrow(1, 0, 1);
    av.v_cross_pe = ltx_split_rope(vt, cfg_.audio_dim, cfg_.audio_heads, 10000.0, x.device(), dt);
    av.a_cross_pe = av.a_pe;

    if (cfg_.stream_blocks && !stream_session_) throw std::logic_error("streamed LTX forward has no execution session");
    auto* const session = stream_session_.get();

    // FIRST-BLOCK CACHE (installed by the pipeline only for the NON-distilled
    // schedule; the 8-step distilled ladder never sees one). The joint AV
    // forward carries TWO streams, so residuals are cached as one flattened
    // concat [video || audio] and split back on forecast. Batched CFG (row 0
    // cond, row 1 uncond) rides inside the same tensors, so ONE decision
    // covers both branches -- conservatively: if either branch moves, the
    // relative-L1 is elevated and the step computes. Block 0 is a walk of its
    // own and the rest a second one, each pairing every prefetch with its wait:
    // a skip step costs block 0 only, resident or streamed.
    auto* fbc = foxburrow::current_fbcache();
    const bool fb_on = fbc && fbc->active && cfg_.num_layers > 1;
    bool fb_skipped = false;
    torch::Tensor after0_x, after0_ax;
    const auto run_block = [&](std::size_t i) {
        auto out = blocks_[i]->forward_av(x, ax, v_context, a_context, ts, prompt_ts, pe, av, cond_tokens);
        if (fb_on && i == 0) {
            fb_skipped = fbc->decide_skip(at::cat({(out.first - x).flatten(), (out.second - ax).flatten()}, 0));
            after0_x = out.first;
            after0_ax = out.second;
        }
        x = out.first; ax = out.second;
    };
    const auto first = fb_on ? std::size_t{1} : std::size_t{0};
    if (fb_on) run_blocks(session, 0, 1, run_block);
    if (fb_skipped) {
        // (in place: x and ax are block 0's outputs, after0_x and after0_ax the same tensors, read no more;
        //  the history is [video || audio], flattened)
        auto& branch = fbc->cur();
        branch.add_forecast(x, Dim(0), fbc->step, fbc->taylor_order);
        branch.add_forecast(ax, fb::numel(x), fbc->step, fbc->taylor_order);
        skip_blocks();
    } else {
        run_blocks(session, first, blocks_.size(), run_block);
    }
    if (fb_on && !fb_skipped) {
        auto& branch = fbc->cur();
        const auto slot = branch.next_slot();
        const auto nv = fb::numel(x);
        auto video = fb::view(fb::narrow(slot, 0, Dim(0), nv), fb::shape(x));
        auto audio = fb::view(fb::narrow(slot, 0, nv, fb::numel(ax)), fb::shape(ax));
        at::sub_out(video, x, after0_x);
        at::sub_out(audio, ax, after0_ax);
        branch.commit(fbc->step);
    }

    // Output modulation (video), as forward().
    auto v_out = proj_out->forward(output_modulation(rms_norm_plain(x, cfg_.eps), scale_shift_table, emb_ts, cond_tokens));

    // Audio output modulation + projection (discarded downstream, but it must
    // be produced so the branch is a real denoiser rather than a dead limb).
    auto aemb = a_ts2->forward(torch::silu(a_ts1->forward(
                    sinusoidal_timestep_embedding(t1, 256).to(dt))));
    auto assv = audio_scale_shift_table.to(dt).unsqueeze(0).unsqueeze(0)
              + aemb.unsqueeze(0).unsqueeze(2);
    auto an = rms_norm_plain(ax, cfg_.eps);
    an = an * (1 + assv.select(2, 1)) + assv.select(2, 0);
    auto a_out = a_proj_out->forward(an);

    return {v_out, a_out};
}

// ---- CUDA-graph capture for the resident forward_av (opt-in, self-verifying) --
// The toggle (ltx_cuda_graph_enabled) comes from the [ltx] cuda_graph INI knob via
// ltx_pipeline.hpp, set at startup — NOT an env var.
ContentKey ltx_graph_content_key(const ContentKey& weights, const ComponentPayloadHash& geometry) {
    ContentKey key = weights;
    key.ref.label += ":graph";
    key.hash = payload_hash_of(weights.hash.digest.hex() + ":cuda-graph:" + geometry.digest.hex());
    return key;
}

void LtxDiTImpl::begin_graph_stage(std::weak_ptr<LtxDiTImpl> owner,
    std::shared_ptr<std::shared_mutex> mutex, const ContentKey& weights, const ContentKey& graph, int device) {
    graph_owner_ = std::move(owner);
    graph_mutex_ = std::move(mutex);
    graph_weights_key_ = weights;
    graph_key_ = graph;
    graph_device_ = device;
    graph_in_use_.store(true, std::memory_order_release);
}

void LtxDiTImpl::end_graph_stage() noexcept {
    // A deferred/failed first capture must not leave an unadvertised idle pool.
    if (graph_ && !graph_token_) {
        try { clear_graph_storage_(); } catch (...) {}
    }
    graph_in_use_.store(false, std::memory_order_release);
}

void LtxDiTImpl::publish_graph_residency() {
    if (!graph_ || !graph_ready_ || graph_token_) return;
    if (!graph_mutex_ || graph_owner_.expired() || !graph_weights_key_.valid() || !graph_key_.valid() || graph_device_ < 0)
        throw std::logic_error("graph publication requires its component owner and the plan's graph component");
    // (the plan's name for this capture: one identity for the planner's retained component and the residency)
    const auto& key = graph_key_;
    const auto tenant = "ltx-graph:" + key.hash.digest.hex();
    std::vector<std::uintptr_t> io;
    for (const auto* tensor : {&g_x_, &g_ax_, &g_sig_, &g_ctx_, &g_actx_, &g_pos_, &g_v_out_, &g_a_out_})
        if (tensor->defined() && fb::numel(*tensor) > 0)
            io.push_back(reinterpret_cast<std::uintptr_t>(tensor->storage().data_ptr().get()));
    const auto bytes = graph_->publish_storage(tenant, io);
    if (!bytes) throw std::logic_error("captured graph has no funded storage");
    auto live = std::make_shared<std::atomic<bool>>(true);
    ComponentTenancy row;
    row.label = graph_weights_key_.ref.label + ":graph";
    row.kind = ModelSubkind::LtxGraph;
    {
        const auto names = residency_strings(row.kind);
        row.family = std::string(names.family);
        row.subkind = std::string(names.subkind);
    }
    row.tenant = tenant;
    row.payload = key.hash;
    row.bytes = bytes;
    row.unload = [owner = graph_owner_, mutex = graph_mutex_, live] {
        if (!live->load(std::memory_order_acquire)) return true;
        const auto model = owner.lock();
        if (!model) return true;
        if (model->graph_in_use_.load(std::memory_order_acquire)) return false;
        std::unique_lock lock(*mutex, std::try_to_lock);
        if (!lock.owns_lock() || model->graph_in_use_.load(std::memory_order_acquire)) return false;
        // Clear publication before calling the normal owner cleanup. The
        // residency retirement already owns this row and removes it on return.
        live->store(false, std::memory_order_release);
        model->graph_token_ = 0;
        model->clear_graph_storage_();
        return true;
    };
    const auto token = Gpus::instance().card(graph_device_).register_model(std::move(row));
    if (!token) throw std::logic_error("graph residency publication failed");
    graph_publication_live_ = std::move(live);
    graph_token_ = token;
    spdlog::info("[ltx-graph] cuda={} published token={} storage_mib={:.1f} payload={}",
        graph_device_, token, bytes / (1024.0 * 1024.0), key.hash.digest.hex());
}

void LtxDiTImpl::clear_graph_storage_() {
    if (graph_publication_live_) graph_publication_live_->store(false, std::memory_order_release);
    const auto token = std::exchange(graph_token_, 0);
    if (token && graph_device_ >= 0) (void)residency_of(graph_device_).forget(token);
    graph_publication_live_.reset();
    graph_ready_ = false;
    for (auto* tensor : {&g_x_, &g_ax_, &g_sig_, &g_ctx_, &g_actx_,
                         &g_pos_, &g_v_out_, &g_a_out_})
        *tensor = torch::Tensor{};
    graph_.reset();
    graph_stream_owner_.reset();
}

void LtxDiTImpl::record_graph_io_use_() {
    auto& allocator = fb::FbCudaAllocator::instance();
    for (auto* tensor : {&g_x_, &g_ax_, &g_sig_, &g_ctx_, &g_actx_,
                         &g_pos_, &g_v_out_, &g_a_out_}) {
        if (tensor->defined() && tensor->is_cuda()) {
            auto& data = tensor->storage().mutable_data_ptr();
            allocator.retain_allocation_resource(data, graph_stream_owner_);
            allocator.recordStream(data,
                c10::cuda::getCurrentCUDAStream(tensor->device().index()));
        }
    }
}

LtxDiTImpl::GraphCaptureResult LtxDiTImpl::ltx_graph_try_capture_(
        const torch::Tensor& x_in, const torch::Tensor& ax_in,
        const torch::Tensor& v_context, const torch::Tensor& a_context,
        double sigma, const torch::Tensor& pos, double frame_rate,
        int64_t cond_tokens, double cond_sigma,
        const std::pair<torch::Tensor, torch::Tensor>& eager_ref) {
    torch::NoGradGuard ng;
    const auto dev = x_in.device();
    try {
        c10::cuda::CUDAGuard dguard(dev.index());
        const bool new_session = !graph_;
        if (new_session) {
            graph_ = CudaGraphSession::try_create();
            if (!graph_) return GraphCaptureResult::Deferred;
            graph_stream_owner_ = graph_->stream_lifetime();
        }
        auto& capture = graph_;

        // Static I/O the graph reads/writes at FIXED addresses across replays.
        if (new_session) {
            g_x_   = torch::empty_like(x_in);
            g_ax_  = torch::empty_like(ax_in);
            g_sig_ = torch::empty({2}, torch::TensorOptions()
                                           .dtype(torch::kFloat32).device(dev));
        }
        auto set_sig = [&]() {
            float sv[2] = { static_cast<float>(cond_sigma * 1000.0),
                            static_cast<float>(sigma * 1000.0) };
            PinnedStagingRing::instance().copy_h2d(g_sig_.data_ptr(), sv, sizeof(sv),
                at::cuda::getCurrentCUDAStream(dev.index()).stream(), dev.index());
        };
        g_x_.copy_(x_in);
        g_ax_.copy_(ax_in);
        set_sig();

        // Persistent conditioning buffers. The graph binds whatever tensors the capture
        // sees BY POINTER, so capturing against the caller's transient context/RoPE made
        // every later replay re-read the capturing job's conditioning (wrong output) —
        // and read freed memory once that job's tensors died. Own them, capture against
        // them, refresh them before each replay.
        if (new_session) {
            g_ctx_ = torch::empty_like(v_context, v_context.options().device(dev));
            g_actx_ = a_context.defined()
                ? torch::empty_like(a_context, a_context.options().device(dev)) : torch::Tensor{};
            g_pos_ = torch::empty_like(pos, pos.options().device(dev));
        }
        g_ctx_.copy_(v_context);
        if (g_actx_.defined()) g_actx_.copy_(a_context);
        g_pos_.copy_(pos);

        // Flush ALL default-stream work (context/pos, the eager reference) before
        // capturing on a side stream, so the graph reads fully-materialised inputs.
        at::cuda::getCurrentCUDAStream(dev.index()).synchronize();

        bool captured = false;
        capture->on_capture_stream([&] {
            record_graph_io_use_();

            // Keep all three warmups: library setup and one-time numerical checks
            // must finish before capture. Their pool backing is retained for it.
            if (!capture->warmed()) capture->with_pool_warmup([&] {
                for (int w = 0; w < 3; ++w) {
                    auto warm = forward_av(g_x_, g_ax_, g_ctx_, g_actx_, sigma, g_pos_,
                                           frame_rate, cond_tokens, cond_sigma, g_sig_);
                    (void)warm;
                }
                capture->synchronize();
            });

            if (!capture->try_capture_begin()) return;
            auto cap = forward_av(g_x_, g_ax_, g_ctx_, g_actx_, sigma, g_pos_,
                                  frame_rate, cond_tokens, cond_sigma, g_sig_);
            capture->capture_end();
            captured = true;
            g_v_out_ = cap.first;
            g_a_out_ = cap.second;
            capture->synchronize();

            // Replay once and diff against the eager result for THIS step.
            record_graph_io_use_();
            capture->replay();
            capture->synchronize();
        });
        if (!captured) return GraphCaptureResult::Deferred;
        // Verification temporaries use the persistent lane stream. No ordinary
        // allocator cache may retain blocks keyed to the session's short-lived
        // stream after its private pool and IO owners have been released.
        record_graph_io_use_();
        const auto verify = [](const torch::Tensor& reference, const torch::Tensor& actual,
                               const char* output) {
            TORCH_CHECK(reference.defined() == actual.defined(), "LTX graph ", output, " presence mismatch");
            if (!reference.defined()) return 0.0;
            TORCH_CHECK(reference.sizes() == actual.sizes() &&
                        reference.scalar_type() == actual.scalar_type() &&
                        reference.device() == actual.device(), "LTX graph ", output, " representation mismatch");
            if (fb::numel(reference) == 0) return 0.0;
            auto expected = reference.to(torch::kFloat32);
            auto observed = actual.to(torch::kFloat32);
            const double difference = transfer_prepared_scalar<double>((observed - expected).abs().max());
            const double magnitude = transfer_prepared_scalar<double>(expected.abs().max());
            const double tolerance = 1e-2 * std::max(1.0, magnitude);
            TORCH_CHECK(std::isfinite(difference) && difference <= tolerance,
                        "LTX graph ", output, " verification failed: maximum difference ",
                        difference, " exceeds ", tolerance);
            return difference;
        };
        const double video_difference = verify(eager_ref.first, g_v_out_, "video");
        const double audio_difference = verify(eager_ref.second, g_a_out_, "audio");
        spdlog::info("[ltx-dit] CUDA graph verified: video max delta {}, audio max delta {}; {} blocks",
                     video_difference, audio_difference, cfg_.num_layers);
        return GraphCaptureResult::Ready;
    } catch (...) {
        clear_graph_storage_();
        throw;
    }
}

std::pair<torch::Tensor, torch::Tensor>
LtxDiTImpl::forward_av_graphed(const torch::Tensor& x_in, const torch::Tensor& ax_in,
                               const torch::Tensor& v_context, const torch::Tensor& a_context,
                               double sigma, const torch::Tensor& pos, double frame_rate,
                               const Dim& cond_tokens_dim, double cond_sigma) {
    // Streaming does per-step H2D + alloc/free → never capturable. Also bail if the
    // toggle is off, or when a
    // First-Block-Cache is active: a captured graph replays ALL blocks and cannot
    // skip, and the cache's ~40% step-skip is worth far more than the graph's
    // launch-overhead savings.
    //
    // A plan's trace (Meta) runs the eager forward: the graph alternative's storage is the trace's reuse
    // bytes and its component is named by the planner from the job's geometry (design B13), so nothing here
    // reads the capture layout's plain sizes.
    if (x_in.is_meta())
        return forward_av(x_in, ax_in, v_context, a_context, sigma, pos, frame_rate, cond_tokens_dim, cond_sigma);
    // (the capture's layout: plain numbers)
    const auto plain = [](const torch::Tensor& t) {
        std::vector<int64_t> sizes;
        for (const auto& size : fb::shape(t)) sizes.push_back(size.value());
        return sizes;
    };
    const int64_t cond_tokens = cond_tokens_dim.value();
    // The capture's identity is the plan's graph component (design B13: the planner names it from the job's
    // capture geometry and the switches baked into it): a capture made under another component is cleared, so
    // the resident row is always the one the stage's plan names and pins. (The shape and scalar checks below
    // still guard every replay.)
    // (no plan component, or the Sage switch reloaded since the capture: the capture is not this forward's)
    if (graph_ && (!graph_key_.valid() || graph_captured_ != graph_key_.hash ||
                   graph_sage_ != runtime_tuning().ltx_sage))
        clear_graph_storage_();
    auto* fb_ = foxburrow::current_fbcache();
    const auto execution_plan = StageResourcePlanScope::current();
    if (cfg_.stream_blocks || !ltx_cuda_graph_enabled()
        || !execution_plan || execution_plan->graph_storage_bytes == 0
        || (fb_ && fb_->active))
        return forward_av(x_in, ax_in, v_context, a_context, sigma, pos, frame_rate,
                          cond_tokens, cond_sigma);
    // (a plan that funds a graph names its component: begin_graph_stage was not called)
    if (!graph_key_.valid())
        throw std::logic_error("LTX DiT: the stage's plan funds a CUDA graph but names no graph component");

    const auto xs   = plain(x_in);
    const auto axs  = plain(ax_in);
    // Conditioning shapes are part of the capture identity: the replay copy_()s the
    // caller's context/RoPE into the captured buffers, which requires identical shapes.
    // A different prompt LENGTH (same latent shape) previously slipped through this
    // check entirely.
    const auto ctxs  = v_context.defined() ? plain(v_context) : std::vector<int64_t>{};
    const auto actxs = a_context.defined() ? plain(a_context) : std::vector<int64_t>{};
    const auto poss  = pos.defined()       ? plain(pos)       : std::vector<int64_t>{};
    if (graph_ && (xs != graph_x_shape_ || axs != graph_ax_shape_
                         || ctxs != graph_ctx_shape_ || actxs != graph_actx_shape_
                         || poss != graph_pos_shape_
                         // SCALARS: baked into the capture, unrefreshable on
                         // replay. frame_rate is the RoPE time base; cond_tokens
                         // decides which tokens are guide-conditioned. Same
                         // shapes with either of these different is a DIFFERENT
                         // computation, and replaying silently produced the
                         // capturing job's temporal coords / conditioning split.
                         || frame_rate  != graph_frame_rate_
                         || cond_tokens != graph_cond_tokens_
                         || x_in.device() != g_x_.device()
                         || x_in.scalar_type() != g_x_.scalar_type()
                         || ax_in.scalar_type() != g_ax_.scalar_type()
                         || v_context.scalar_type() != g_ctx_.scalar_type()
                         || pos.scalar_type() != g_pos_.scalar_type()
                         || a_context.defined() != g_actx_.defined()
                         || (a_context.defined() && a_context.scalar_type() != g_actx_.scalar_type()))) {
        clear_graph_storage_();            // changed capture geometry requires new storage
    }

    if (!graph_ready_) {
        auto eager = forward_av(x_in, ax_in, v_context, a_context, sigma, pos,
                                frame_rate, cond_tokens, cond_sigma);
        // Pending warmup is bound to this exact geometry just like a completed
        // graph. A shape change must release both before preparing a new one.
        graph_x_shape_ = xs;
        graph_ax_shape_ = axs;
        graph_ctx_shape_ = ctxs;
        graph_actx_shape_ = actxs;
        graph_pos_shape_ = poss;
        graph_frame_rate_ = frame_rate;
        graph_cond_tokens_ = cond_tokens;
        graph_captured_ = graph_key_.hash;
        graph_sage_ = runtime_tuning().ltx_sage;
        const auto result = ltx_graph_try_capture_(x_in, ax_in, v_context, a_context,
            sigma, pos, frame_rate, cond_tokens, cond_sigma, eager);
        graph_ready_ = result == GraphCaptureResult::Ready;
        return eager;
    }

    // Steady state: overwrite inputs in place, replay, return COPIES (the captured
    // output buffers are clobbered by the next replay).
    c10::cuda::CUDAGuard dguard(x_in.device().index());
    record_graph_io_use_();
    g_x_.copy_(x_in,  /*non_blocking=*/true);
    g_ax_.copy_(ax_in, /*non_blocking=*/true);
    // Refresh the CONDITIONING too — the graph reads these buffers by pointer. Without
    // this, every replay re-used the capturing job's text context / RoPE: a later job
    // with the same latent shape but a different prompt silently produced the FIRST
    // job's conditioning (and read freed memory once that job's tensors were released).
    g_ctx_.copy_(v_context, /*non_blocking=*/true);
    if (g_actx_.defined() && a_context.defined())
        g_actx_.copy_(a_context, /*non_blocking=*/true);
    g_pos_.copy_(pos, /*non_blocking=*/true);
    {
        float sv[2] = { static_cast<float>(cond_sigma * 1000.0),
                        static_cast<float>(sigma * 1000.0) };
        PinnedStagingRing::instance().copy_h2d(g_sig_.data_ptr(), sv, sizeof(sv),
            at::cuda::getCurrentCUDAStream(g_sig_.device().index()).stream(), g_sig_.device().index());
    }
    graph_->replay();
    return { g_v_out_.clone(), g_a_out_.clone() };
}

int LtxDiTImpl::apply_lora(const WeightSource& f, float scale, torch::Device device,
                           c10::ScalarType dtype) {
    torch::NoGradGuard ng;

    // Canonical name -> the linear it addresses.
    std::unordered_map<std::string, nn::Linear*> map;
    auto add = [&](const std::string& name, nn::Linear& l) { map[lora_canon_module(name)] = &l; };
    add("patchify_proj", patchify_proj);
    add("proj_out",      proj_out);
    for (int i = 0; i < cfg_.num_layers; ++i) {
        const std::string b = "transformer_blocks." + std::to_string(i) + ".";
        auto& blk = blocks_[static_cast<std::size_t>(i)];
        for (auto* ap : {&blk->attn1, &blk->attn2}) {
            const std::string an = (ap == &blk->attn1) ? "attn1." : "attn2.";
            add(b + an + "to_q",   (*ap)->to_q);
            add(b + an + "to_k",   (*ap)->to_k);
            add(b + an + "to_v",   (*ap)->to_v);
            add(b + an + "to_out.0", (*ap)->to_out0);
            add(b + an + "to_gate_logits", (*ap)->to_gate_logits);
        }
        add(b + "ff.net.0.proj", blk->ff_in);
        add(b + "ff.net.2",      blk->ff_out);
        // AUDIO BRANCH. Sulphur-era LoRAs train the audio and cross-modal
        // attentions too — the furry/physics community LoRAs carry ~65% of
        // their tensors here, and before these entries existed apply_lora
        // silently dropped every one of them ("864 unmatched keys" on a
        // 2-LoRA job): a partially-applied LoRA reads as broken output, not
        // as a weaker effect. Names mirror load_block's checkpoint spelling.
        if (cfg_.audio_branch) {
            auto add_attn = [&](LtxAttention& a, const std::string& an2) {
                add(b + an2 + "to_q",   a->to_q);
                add(b + an2 + "to_k",   a->to_k);
                add(b + an2 + "to_v",   a->to_v);
                add(b + an2 + "to_out.0", a->to_out0);
                add(b + an2 + "to_gate_logits", a->to_gate_logits);
            };
            add_attn(blk->audio_attn1, "audio_attn1.");
            add_attn(blk->audio_attn2, "audio_attn2.");
            add_attn(blk->a2v_attn,    "audio_to_video_attn.");
            add_attn(blk->v2a_attn,    "video_to_audio_attn.");
            add(b + "audio_ff.net.0.proj", blk->audio_ff_in);
            add(b + "audio_ff.net.2",      blk->audio_ff_out);
        }
    }

    int applied = 0, unmatched = 0;
    std::unordered_set<std::string> plain_stems;
    for (const auto& key : f.keys()) {
        const std::string base = lora_down_stem(key);
        if (base.empty()) continue;
        auto up = lora_up_key([&f](const std::string& k) { return static_cast<bool>(f.get(k)); }, base);
        if (!up) continue;
        // A DoRA magnitude makes the delta depend on W, and a Tucker mid
        // factor is a third term: the full-delta pass below applies both,
        // never this low-rank attach.
        if (lora_stem_needs_base(f, base) || f.get(base + ".lora_mid.weight")) continue;

        auto it = map.find(lora_canon_module(base));
        if (it == map.end()) { plain_stems.insert(base); ++unmatched; continue; }

        auto A = transfer_prepared_tensor(f.materialize(key), device).to(dtype);        // [r, in]
        auto B = transfer_prepared_tensor(f.materialize(*up), device).to(dtype);        // [out, r]
        // Factors that do not fit the low-rank form are NOT marked plain: the
        // full-delta pass reconstructs them (and names them if it cannot).
        if (fb::rank(A) != 2 || fb::rank(B) != 2 || fb::weight_sizes(A)[0] != fb::weight_sizes(B)[1]) continue;
        plain_stems.insert(base);

        // alpha/rank is the conventional extra factor; absent means 1.
        float s = scale;
        if (auto ae = f.get(base + ".alpha")) {
            const float alpha = f.materialize(base + ".alpha").to(torch::kFloat32).item<float>();
            s *= alpha / static_cast<float>(fb::weight_sizes(A)[0]);
        }

        nn::Linear& lin = *it->second;
        nn::LinearImpl::LoraRec rec;
        rec.A = A;
        rec.B = B;
        rec.scale = s;
        lin->loras.push_back(std::move(rec));
        ++applied;
    }

    // Every other adapter type (LyCORIS LoHa/LoKr/GLoRA/OFT/BOFT/IA3/full,
    // DoRA, and LoCon/Tucker) attaches as a full-delta record.
    const int lyco = apply_full_delta_loras(f, scale, device, dtype, plain_stems,
        [&](const std::string& stem) -> nn::Linear* {
            auto it = map.find(lora_canon_module(stem));
            return it == map.end() ? nullptr : it->second;
        }, "ltx-dit", unmatched);
    applied += lyco;

    spdlog::info("[ltx-dit] LoRA: {} modules attached ({} full-delta), {} unmatched keys",
                 applied, lyco, unmatched);
    if (applied == 0)
        spdlog::warn("[ltx-dit] LoRA matched NOTHING — check the key convention");
    return applied;
}


// Dump the rotary tables for a given latent geometry so they can be diffed
// against ComfyUI's own generate_freqs/split_freqs_cis output. The DiT is the
// one component never checked numerically; RoPE is the part of it most easily
// got wrong by hand, and a temporal error there reads as inter-frame jitter.








}  // namespace foxburrow
