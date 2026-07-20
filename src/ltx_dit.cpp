#include "foxburrow/ltx_dit.hpp"

#include "foxburrow/dit_common.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <cmath>
#include <regex>

namespace foxburrow {

namespace {

// RMS norm with a learned gain, no bias — comfy.ldm.common_dit.rms_norm plus the
// q_norm/k_norm weight the checkpoint carries. Reduction in fp32 so the scale is
// stable at 4096 wide.
torch::Tensor rms_norm_w(const torch::Tensor& x, const torch::Tensor& w, double eps) {
    auto xf = x.to(torch::kFloat32);
    auto n  = xf * torch::rsqrt(xf.pow(2).mean(-1, true) + eps);
    auto y  = n.to(x.scalar_type());
    return w.defined() ? y * w.to(x.scalar_type()) : y;
}

// Affine-free variant used for the block's pre-norms.
torch::Tensor rms_norm_plain(const torch::Tensor& x, double eps) {
    return rms_norm_w(x, torch::Tensor{}, eps);
}

// Interleaved rotary: view the last dim as pairs, rotate each pair.
//   t1,t2 = unbind(pairs);  rot = [-t2, t1];  out = x*cos + rot*sin
// This is model.py's DEFAULT (apply_interleaved_rotary_emb); a split variant
// exists behind freqs_cis[2] and is not what this checkpoint uses.
torch::Tensor apply_rope_interleaved(const torch::Tensor& x,
                                     const torch::Tensor& cos_f,
                                     const torch::Tensor& sin_f) {
    auto pairs = x.reshape({x.size(0), x.size(1), x.size(2) / 2, 2});
    auto t1 = pairs.select(-1, 0), t2 = pairs.select(-1, 1);
    auto rot = torch::stack({-t2, t1}, -1).reshape(x.sizes());
    return x * cos_f + rot * sin_f;
}

}  // namespace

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
    q_norm_w = register_parameter("q_norm_w", torch::empty({dim_}));
    k_norm_w = register_parameter("k_norm_w", torch::empty({dim_}));
}

torch::Tensor LtxAttentionImpl::forward(const torch::Tensor& x, const torch::Tensor& context,
                                        const std::vector<torch::Tensor>& pe) {
    const auto& ctx = context.defined() ? context : x;
    auto q = rms_norm_w(to_q->forward(x),   q_norm_w, eps_);
    auto k = rms_norm_w(to_k->forward(ctx), k_norm_w, eps_);
    auto v = to_v->forward(ctx);

    if (pe.size() == 2 && pe[0].defined()) {
        q = apply_rope_interleaved(q, pe[0], pe[1]);
        k = apply_rope_interleaved(k, pe[0], pe[1]);
    }

    const int64_t B = x.size(0), Lq = q.size(1), Lk = k.size(1);
    const int64_t hd = dim_ / heads_;
    auto qh = q.view({B, Lq, heads_, hd}).transpose(1, 2);
    auto kh = k.view({B, Lk, heads_, hd}).transpose(1, 2);
    auto vh = v.view({B, Lk, heads_, hd}).transpose(1, 2);
    auto o  = at::scaled_dot_product_attention(qh, kh, vh);        // [B,H,Lq,hd]
    o = o.transpose(1, 2);                                          // [B,Lq,H,hd]

    // PER-HEAD GATING. 2*sigmoid so a zero-initialised gate is the identity —
    // dropping this leaves every head at unit weight, which looks fine and is
    // quietly wrong.
    auto gates = 2.0 * torch::sigmoid(to_gate_logits->forward(x));   // [B,Lq,H]
    o = o * gates.unsqueeze(-1);

    return to_out0->forward(o.reshape({B, Lq, dim_}));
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
                                                  torch::empty({9, cfg_.dim}));
    prompt_scale_shift_table = register_parameter("prompt_scale_shift_table",
                                                  torch::empty({2, cfg_.dim}));
}

torch::Tensor LtxBlockImpl::forward(const torch::Tensor& x_in, const torch::Tensor& context,
                                    const torch::Tensor& ts, const torch::Tensor& prompt_ts,
                                    const std::vector<torch::Tensor>& pe) {
    auto x = x_in;
    const int64_t B = x.size(0), D = cfg_.dim;
    const auto dt = x.scalar_type();

    // ts is [B, Tt, 9*D]; the table broadcasts over tokens. Tt is 1 in the common
    // case (one timestep for the whole clip) and broadcasts against L.
    auto tsr = ts.view({B, ts.size(1), 9, D});
    auto sst = scale_shift_table.to(dt).unsqueeze(0).unsqueeze(0);   // [1,1,9,D]
    auto m   = (sst + tsr.to(dt));
    auto shift_msa = m.select(2, 0), scale_msa = m.select(2, 1), gate_msa = m.select(2, 2);
    auto shift_mlp = m.select(2, 3), scale_mlp = m.select(2, 4), gate_mlp = m.select(2, 5);
    auto shift_q   = m.select(2, 6), scale_q   = m.select(2, 7), gate_q   = m.select(2, 8);

    // Self-attention with RoPE.
    x = x + attn1->forward(rms_norm_plain(x, cfg_.eps) * (1 + scale_msa) + shift_msa,
                           torch::Tensor{}, pe) * gate_msa;

    // Cross-attention with adaLN on BOTH sides: the query stream and the text
    // key/value stream are each modulated (apply_cross_attention_adaln).
    auto pst = prompt_scale_shift_table.to(dt).unsqueeze(0).unsqueeze(0);   // [1,1,2,D]
    auto pm  = pst + prompt_ts.view({B, prompt_ts.size(1), 2, D}).to(dt);
    auto shift_kv = pm.select(2, 0), scale_kv = pm.select(2, 1);
    auto attn_in  = rms_norm_plain(x, cfg_.eps) * (1 + scale_q) + shift_q;
    auto ctx_mod  = context * (1 + scale_kv) + shift_kv;
    x = x + attn2->forward(attn_in, ctx_mod, {}) * gate_q;

    // Feed-forward.
    auto y = rms_norm_plain(x, cfg_.eps);
    y = y + y * scale_mlp + shift_mlp;
    y = ff_out->forward(torch::gelu(ff_in->forward(y), "tanh"));
    return x + y * gate_mlp;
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
    scale_shift_table = register_parameter("scale_shift_table", torch::empty({2, cfg_.dim}));
    blocks_.reserve(cfg_.num_layers);
    for (int i = 0; i < cfg_.num_layers; ++i)
        blocks_.push_back(register_module("block" + std::to_string(i), LtxBlock(cfg_)));
}

LtxDiTConfig LtxDiTImpl::config_from(SafetensorsFile& f) {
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

// 3D rotary over (t,h,w) positions. LTX splits the head dim across the three
// axes; positions arrive as an integer [3, L] grid.
std::vector<torch::Tensor> LtxDiTImpl::build_rope(const torch::Tensor& pos,
                                                  torch::Device dev, c10::ScalarType dt) {
    const int64_t D = cfg_.dim / cfg_.num_heads;      // 128
    const int64_t L = pos.size(1);
    const int64_t per = (D / 2) / 3;                  // pairs per axis
    auto opt = torch::TensorOptions().dtype(torch::kFloat32).device(dev);

    std::vector<torch::Tensor> parts;
    for (int64_t ax = 0; ax < 3; ++ax) {
        const int64_t n = (ax == 0) ? (D / 2 - 2 * per) : per;   // time takes the remainder
        auto idx  = torch::arange(n, opt);
        auto freq = 1.0 / torch::pow(10000.0, idx * 2.0 / static_cast<double>(D));
        auto p    = pos.select(0, ax).to(opt).unsqueeze(-1);      // [L,1]
        parts.push_back(p * freq.unsqueeze(0));                   // [L,n]
    }
    auto ang = torch::cat(parts, 1);                              // [L, D/2]
    // Interleave so each rotary PAIR shares an angle: [L, D/2] -> [L, D].
    auto ang2 = ang.unsqueeze(-1).expand({L, D / 2, 2}).reshape({L, D});
    // RoPE is applied to the FULL [B, L, dim] projection, not per head — the same
    // head_dim-wide angles repeat across all heads. Returning a head_dim-wide
    // table instead fails on the first multiply with 4096 vs 128.
    auto full = ang2.repeat({1, cfg_.num_heads});                 // [L, dim]
    return {torch::cos(full).unsqueeze(0).to(dt), torch::sin(full).unsqueeze(0).to(dt)};
}

torch::Tensor LtxDiTImpl::forward(const torch::Tensor& x_in, const torch::Tensor& context,
                                  double sigma, const torch::Tensor& pos) {
    const auto dt = x_in.scalar_type();
    const int64_t B = x_in.size(0);

    auto x = patchify_proj->forward(x_in);                        // [B,L,dim]

    // adaLN: sinusoidal timestep -> MLP -> per-block modulation vector.
    auto t = torch::full({B}, static_cast<float>(sigma * 1000.0),
                         torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));
    auto emb = sinusoidal_timestep_embedding(t, 256).to(dt);
    emb = ts_lin2->forward(torch::silu(ts_lin1->forward(emb)));    // [B,dim]
    auto ts = adaln_lin->forward(torch::silu(emb)).unsqueeze(1);   // [B,1,9*dim]
    // The prompt stream runs its OWN adaLN (prompt_adaln_single) from the same
    // global timestep — compute_prompt_timestep takes a max over tokens, which
    // with one timestep for the whole clip is that value. Slicing the main adaLN
    // instead would feed the cross-attention the self-attention's shift/scale.
    auto pemb = pts_lin2->forward(torch::silu(pts_lin1->forward(
                    sinusoidal_timestep_embedding(t, 256).to(dt))));
    auto prompt_ts = prompt_adaln_lin->forward(torch::silu(pemb)).unsqueeze(1);

    auto pe = build_rope(pos, x.device(), dt);
    for (auto& b : blocks_) x = b->forward(x, context, ts, prompt_ts, pe);

    // Final modulation then project back to latent channels.
    auto sst = scale_shift_table.to(dt).unsqueeze(0);              // [1,2,dim]
    auto shift = sst.select(1, 0).unsqueeze(1), scale = sst.select(1, 1).unsqueeze(1);
    x = rms_norm_plain(x, cfg_.eps) * (1 + scale) + shift;
    return proj_out->forward(x);
}

// ---------------------------------------------------------------------------
void LtxDiTImpl::load(SafetensorsFile& f, torch::Device device, c10::ScalarType dtype) {
    torch::NoGradGuard ng;
    const std::string P = "model.diffusion_model.";
    int loaded = 0, missing = 0, fp8n = 0;

    auto put = [&](torch::Tensor dst, const std::string& key) {
        auto e = f.get(key);
        if (!e) { spdlog::warn("[ltx-dit] missing {}", key); ++missing; return; }
        auto cpu = f.materialize(key);
        const auto tdt = at::isFloatingType(cpu.scalar_type()) ? dtype : cpu.scalar_type();
        std::vector<int64_t> sizes(e->shape.begin(), e->shape.end());
        dst.set_data(at::empty(sizes, at::TensorOptions().device(device).dtype(tdt)));
        dst.data().copy_(cpu.to(tdt), /*non_blocking=*/true);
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
            const float sc = f.materialize(P + base + ".weight_scale")
                                 .to(torch::kFloat32).item<float>();
            auto g8 = at::empty(sizes, at::TensorOptions().device(device)
                                           .dtype(c10::kFloat8_e4m3fn));
            g8.copy_(f.materialize(wk).pin_memory(), /*non_blocking=*/true);
            l->weight_fp8        = std::move(g8);
            l->weight_scale      = torch::full({1}, sc, at::TensorOptions()
                                       .device(device).dtype(torch::kFloat32));
            l->weight_scale_host = sc;
            l->fp8_gemm_         = true;
            l->weight.set_data(at::empty({0},
                at::TensorOptions().device(device).dtype(dtype)));
            ++loaded; ++fp8n;
        } else {
            put(l->weight, wk);
        }
        if (l->bias.defined() && l->bias.numel() > 0) put(l->bias, P + base + ".bias");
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

    for (int i = 0; i < cfg_.num_layers; ++i) {
        const std::string b = "transformer_blocks." + std::to_string(i) + ".";
        auto& blk = blocks_[static_cast<std::size_t>(i)];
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
    }

    spdlog::info("[ltx-dit] loaded {} tensors ({} missing) onto {} as {} — {} native fp8",
                 loaded, missing, device.str(), c10::toString(dtype), fp8n);
    if (missing) throw std::runtime_error("ltx-dit: " + std::to_string(missing) +
                                          " missing tensors");
}

int ltx_dit_selftest(const std::string& ckpt, int device_index, int tokens) {
    torch::NoGradGuard ng;
    const torch::Device dev(torch::kCUDA, device_index);
    c10::cuda::CUDAGuard guard(device_index);

    auto f = SafetensorsFile::open(ckpt);
    auto cfg = LtxDiTImpl::config_from(*f);

    std::size_t fb = 0, tb = 0;
    cudaMemGetInfo(&fb, &tb);
    const double before = (tb - fb) / 1073741824.0;

    LtxDiT dit(cfg);
    dit->load(*f, dev, torch::kBFloat16);
    cudaMemGetInfo(&fb, &tb);
    spdlog::info("[ltx-dit] resident {:.2f} GiB of {:.2f} GiB",
                 (tb - fb) / 1073741824.0 - before, tb / 1073741824.0);

    auto opts = torch::TensorOptions().dtype(torch::kBFloat16).device(dev);
    auto x   = torch::randn({1, tokens, cfg.latent_dim}, opts);
    auto ctx = torch::zeros({1, 128, cfg.text_dim}, opts);
    auto pos = torch::zeros({3, tokens},
                   torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    pos.select(0, 2).copy_(torch::arange(tokens,
                   torch::TensorOptions().dtype(torch::kFloat32).device(dev)));

    auto v = dit->forward(x, ctx, 1.0, pos);
    torch::cuda::synchronize(device_index);
    const bool finite = torch::isfinite(v.to(torch::kFloat32)).all().item<bool>();
    spdlog::info("[ltx-dit] forward -> [{},{},{}] finite={} mean={:.4f} std={:.4f}",
                 v.size(0), v.size(1), v.size(2), finite,
                 v.to(torch::kFloat32).mean().item<float>(),
                 v.to(torch::kFloat32).std().item<float>());
    const bool ok = finite && v.size(2) == cfg.latent_dim;
    spdlog::info("[ltx-dit] {}", ok ? "PASS" : "FAIL");
    return ok ? 0 : 3;
}

}  // namespace foxburrow
