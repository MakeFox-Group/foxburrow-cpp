#include "foxburrow/wan_dit.hpp"

#include "foxburrow/dit_common.hpp"
#include "foxburrow/sage_attention.hpp"

#include <c10/cuda/CUDAStream.h>   // RoPE-table cache is keyed by stream (GPU-split)

#include <spdlog/spdlog.h>

#include <cstdlib>
#include <list>
#include <map>
#include <optional>
#include <mutex>
#include <tuple>

namespace foxburrow {

// ---------------------------------------------------------------------------
// RMSNorm
// ---------------------------------------------------------------------------

WanDiTRMSNormImpl::WanDiTRMSNormImpl(int64_t dim, double eps) : dim_(dim), eps_(eps) {
    WanDiTRMSNormImpl::reset();
}

void WanDiTRMSNormImpl::reset() {
    weight = register_parameter("weight", torch::empty({dim_}));
}

torch::Tensor WanDiTRMSNormImpl::forward(const torch::Tensor& x) {
    // fp32 reduction, cast back. ComfyUI runs F::rms_norm at the input dtype and
    // the official repo forces fp32; the difference is well under a bf16 ULP, and
    // doing the reduction in fp32 costs nothing measurable on a [B,L,3072] tensor.
    auto xf = x.to(torch::kFloat32);
    auto v  = xf.pow(2).mean(-1, /*keepdim=*/true);
    auto n  = xf * torch::rsqrt(v + eps_);
    return (n.to(x.scalar_type()) * weight.to(x.scalar_type()));
}

// ---------------------------------------------------------------------------
// RoPE
// ---------------------------------------------------------------------------
namespace {

// One axis of the rotary table, as REAL 2x2 rotation matrices (ComfyUI's flux
// formulation) rather than complex numbers. pos: [N]. Returns [N, dim/2, 2, 2].
torch::Tensor rope_axis(const torch::Tensor& pos, int64_t dim, double theta) {
    auto opts_f64 = torch::TensorOptions().dtype(torch::kFloat64).device(pos.device());
    // scale = linspace(0, (dim-2)/dim, dim/2); omega = theta^-scale
    auto scale = torch::linspace(0.0, static_cast<double>(dim - 2) / static_cast<double>(dim),
                                 dim / 2, opts_f64);
    auto omega = 1.0 / torch::pow(theta, scale);                       // [dim/2]
    auto out   = torch::einsum("n,d->nd", {pos.to(torch::kFloat64), omega});  // [N, dim/2]
    auto c = torch::cos(out), s = torch::sin(out);
    // stack([cos, -sin, sin, cos]) -> [N, dim/2, 4] -> [N, dim/2, 2, 2]
    auto st = torch::stack({c, -s, s, c}, -1);
    return st.reshape({pos.size(0), dim / 2, 2, 2}).to(torch::kFloat32);
}

// Apply the rotation to [B, L, H, D]. freqs: [1, L, 1, D/2, 2, 2].
torch::Tensor apply_rope1(const torch::Tensor& x, const torch::Tensor& freqs) {
    const auto b = x.size(0), s = x.size(1), n = x.size(2), d = x.size(3);
    // x  -> [b, s, n, d/2, 1, 2]      (each adjacent pair is one 2-vector)
    // freqs -> [1, s, 1, d/2, 2, 2]   (each is one 2x2 rotation)
    // out[..., r] = sum_c freqs[..., r, c] * x[..., c]   — a 2x2 matvec, broadcast
    // over batch and heads. select(-1, c) keeps the ROW axis, giving
    // [1,s,1,d/2,2] * [b,s,n,d/2,1] -> [b,s,n,d/2,2].
    auto xf  = x.to(torch::kFloat32).reshape({b, s, n, d / 2, 1, 2});
    auto out = freqs.select(-1, 0) * xf.select(-1, 0)
             + freqs.select(-1, 1) * xf.select(-1, 1);
    return out.reshape({b, s, n, d}).to(x.scalar_type());
}

}  // namespace

torch::Tensor WanDiTImpl::build_rope(int64_t F, int64_t Hp, int64_t Wp, torch::Device dev) {
    // Memoised: the table depends only on the patch grid and device, and is
    // identical across every denoise step. Rebuilding it per step showed up as
    // pure overhead in the reference implementations.
    // Keyed by STREAM as well as device — same reasoning as the Z-Image RoPE
    // cache. The table is built by kernels on the building lane's current
    // stream; with parallel_stages > 1 two lanes share one device but not one
    // stream, so a device-only key would hand lane B a tensor whose producing
    // kernels are ordered only against lane A's stream.
    // BOUNDED, unlike its two siblings. dit_common's and s3_dit's RoPE caches key
    // on MODEL constants, so their keyspace is fixed; this one keys on (F, Hp, Wp)
    // derived from the REQUEST's width/height/frames, so sustained geometry
    // diversity grows it without limit — ~27 MiB per entry at the 27,280-token
    // geometry, in GPU tensors that are never evicted, never capped and never
    // registered with the ledger, and that survive an unload of the DiT itself
    // because this is a function-static. A denoise loop only ever needs the
    // CURRENT geometry, so a small LRU per (device, stream) is ample; the ledger
    // does see the shrinkage (available_bytes is fresh cudaMemGetInfo truth), so
    // the old behaviour degraded placement rather than faulting.
    using RopeKey = std::tuple<int64_t, int64_t, int64_t, int8_t, int8_t, long long>;
    constexpr std::size_t kMaxRopeEntries = 8;
    static std::mutex mu;
    static std::map<RopeKey, torch::Tensor> cache;
    static std::list<RopeKey> lru;                       // front = most recent
    static std::map<RopeKey, std::list<RopeKey>::iterator> lru_pos;
    const long long stream_id = dev.is_cuda()
        ? static_cast<long long>(c10::cuda::getCurrentCUDAStream(dev.index()).id()) : 0LL;
    const std::tuple<int64_t, int64_t, int64_t, int8_t, int8_t, long long> key{
        F, Hp, Wp, static_cast<int8_t>(dev.type()),
        static_cast<int8_t>(dev.has_index() ? dev.index() : -1), stream_id};
    {
        std::lock_guard<std::mutex> lk(mu);
        auto it = cache.find(key);
        if (it != cache.end()) {
            if (auto p = lru_pos.find(key); p != lru_pos.end())
                lru.splice(lru.begin(), lru, p->second);   // touch
            return it->second;
        }
    }

    const int64_t head_dim = cfg_.dim / cfg_.num_heads;      // 128
    const int64_t sixth    = head_dim / 6;                   // 21
    const int64_t d_t = head_dim - 4 * sixth;                // 44  (time gets the remainder)
    const int64_t d_h = 2 * sixth;                           // 42
    const int64_t d_w = 2 * sixth;                           // 42

    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    auto ids_t = torch::arange(F,  opts).view({-1, 1, 1}).expand({F, Hp, Wp}).reshape({-1});
    auto ids_h = torch::arange(Hp, opts).view({1, -1, 1}).expand({F, Hp, Wp}).reshape({-1});
    auto ids_w = torch::arange(Wp, opts).view({1, 1, -1}).expand({F, Hp, Wp}).reshape({-1});

    auto ft = rope_axis(ids_t, d_t, 10000.0);   // [L, 22, 2, 2]
    auto fh = rope_axis(ids_h, d_h, 10000.0);   // [L, 21, 2, 2]
    auto fw = rope_axis(ids_w, d_w, 10000.0);   // [L, 21, 2, 2]
    auto f  = torch::cat({ft, fh, fw}, /*dim=*/1);            // [L, 64, 2, 2]
    f = f.unsqueeze(0).unsqueeze(2);                          // [1, L, 1, 64, 2, 2]

    std::lock_guard<std::mutex> lk(mu);
    // A peer lane may have built the same key while this one was computing —
    // keep the existing tensor rather than replacing a table other kernels may
    // already be reading.
    if (auto it = cache.find(key); it != cache.end()) {
        if (auto p = lru_pos.find(key); p != lru_pos.end())
            lru.splice(lru.begin(), lru, p->second);
        return it->second;
    }
    auto& slot = cache.emplace(key, f).first->second;
    lru.push_front(key);
    lru_pos[key] = lru.begin();
    while (lru.size() > kMaxRopeEntries) {
        const RopeKey& victim = lru.back();
        cache.erase(victim);
        lru_pos.erase(victim);
        lru.pop_back();
    }
    return slot;
}

// ---------------------------------------------------------------------------
// Attention
// ---------------------------------------------------------------------------
namespace {

// [B, L, H*D] -> attention -> [B, L, H*D]
//
// Wan's self-attention is dense and unmasked over all F*Hp*Wp tokens, which at
// 1280x704x121f is 27280 of them — so this is the hottest thing in the model and
// the one place a better kernel pays for itself. SageAttention (INT8 QK / FP8 PV,
// already in this tree for the Cosmos DiT) applies directly: it wants exactly the
// [B,H,L,D] layout built below, head_dim 128 matches its supported set, and Wan
// needs no mask. Cross-attention qualifies too — the umT5 context is zero-padded
// and attended in full rather than masked.
//
// It is quantized, so it is a knob rather than the default: `use_sage` off keeps
// bit-for-bit SDPA behaviour.
torch::Tensor attend(const torch::Tensor& q, const torch::Tensor& k,
                     const torch::Tensor& v, int heads, bool use_sage) {
    const auto b = q.size(0), lq = q.size(1), lk = k.size(1);
    const auto d = q.size(2) / heads;
    auto qh = q.view({b, lq, heads, d}).transpose(1, 2);   // [B,H,Lq,D]
    auto kh = k.view({b, lk, heads, d}).transpose(1, 2);
    auto vh = v.view({b, lk, heads, d}).transpose(1, 2);

    torch::Tensor o;
    // The kernel requires a contiguous last dim and head_dim in {64,128}; the
    // transpose above leaves D contiguous, but be explicit rather than assume.
    if (use_sage && foxburrow::sage_fp8_supported(qh.device()) &&
        (d == 64 || d == 128) &&
        (qh.scalar_type() == torch::kHalf || qh.scalar_type() == torch::kBFloat16)) {
        o = sage_attn_fp8(qh.contiguous(), kh.contiguous(), vh.contiguous(),
                          /*is_causal=*/false);
    } else {
        o = at::scaled_dot_product_attention(qh, kh, vh);
    }
    return o.transpose(1, 2).reshape({b, lq, heads * d});
}

// Broadcast a per-FRAME modulation vector [B, T, C] across the tokens of each
// frame so it lines up with x [B, L, C], L == T * Hp * Wp.
torch::Tensor repeat_e(const torch::Tensor& e, const torch::Tensor& x) {
    if (e.size(1) <= 1 || e.size(1) == x.size(1)) return e;
    const int64_t reps = x.size(1) / e.size(1);
    if (reps * e.size(1) == x.size(1))
        return torch::repeat_interleave(e, reps, /*dim=*/1);
    return torch::repeat_interleave(e, reps + 1, /*dim=*/1).slice(1, 0, x.size(1));
}

}  // namespace

WanDiTSelfAttnImpl::WanDiTSelfAttnImpl(const WanDiTConfig& cfg) : cfg_(cfg) {
    WanDiTSelfAttnImpl::reset();
}

void WanDiTSelfAttnImpl::reset() {
    q = register_module("q", nn::Linear(cfg_.dim, cfg_.dim, true));
    k = register_module("k", nn::Linear(cfg_.dim, cfg_.dim, true));
    v = register_module("v", nn::Linear(cfg_.dim, cfg_.dim, true));
    o = register_module("o", nn::Linear(cfg_.dim, cfg_.dim, true));
    norm_q = register_module("norm_q", WanDiTRMSNorm(cfg_.dim, cfg_.eps));
    norm_k = register_module("norm_k", WanDiTRMSNorm(cfg_.dim, cfg_.eps));
}

torch::Tensor WanDiTSelfAttnImpl::forward(const torch::Tensor& x, const torch::Tensor& freqs) {
    const auto b = x.size(0), s = x.size(1);
    const int64_t n = cfg_.num_heads, d = cfg_.dim / cfg_.num_heads;
    // norm_q/norm_k normalise the FULL projection, then we view into heads and
    // rotate. Order matters: normalise -> view -> RoPE.
    auto qh = apply_rope1(norm_q->forward(q->forward(x)).view({b, s, n, d}), freqs);
    auto kh = apply_rope1(norm_k->forward(k->forward(x)).view({b, s, n, d}), freqs);
    auto out = attend(qh.reshape({b, s, n * d}), kh.reshape({b, s, n * d}),
                      v->forward(x).view({b, s, n * d}), cfg_.num_heads, cfg_.use_sage);
    return o->forward(out);
}

WanDiTCrossAttnImpl::WanDiTCrossAttnImpl(const WanDiTConfig& cfg) : cfg_(cfg) {
    WanDiTCrossAttnImpl::reset();
}

void WanDiTCrossAttnImpl::reset() {
    q = register_module("q", nn::Linear(cfg_.dim, cfg_.dim, true));
    k = register_module("k", nn::Linear(cfg_.dim, cfg_.dim, true));
    v = register_module("v", nn::Linear(cfg_.dim, cfg_.dim, true));
    o = register_module("o", nn::Linear(cfg_.dim, cfg_.dim, true));
    norm_q = register_module("norm_q", WanDiTRMSNorm(cfg_.dim, cfg_.eps));
    norm_k = register_module("norm_k", WanDiTRMSNorm(cfg_.dim, cfg_.eps));
}

torch::Tensor WanDiTCrossAttnImpl::forward(const torch::Tensor& x, const torch::Tensor& context) {
    auto qq = norm_q->forward(q->forward(x));
    auto kk = norm_k->forward(k->forward(context));
    auto vv = v->forward(context);
    return o->forward(attend(qq, kk, vv, cfg_.num_heads, cfg_.use_sage));
}

// ---------------------------------------------------------------------------
// Block
// ---------------------------------------------------------------------------

WanDiTBlockImpl::WanDiTBlockImpl(const WanDiTConfig& cfg) : cfg_(cfg) {
    WanDiTBlockImpl::reset();
}

void WanDiTBlockImpl::reset() {
    self_attn  = register_module("self_attn",  WanDiTSelfAttn(cfg_));
    cross_attn = register_module("cross_attn", WanDiTCrossAttn(cfg_));
    norm3 = register_module("norm3",
        torch::nn::LayerNorm(torch::nn::LayerNormOptions({cfg_.dim}).eps(cfg_.eps).elementwise_affine(true)));
    ffn0 = register_module("ffn0", nn::Linear(cfg_.dim, cfg_.ffn_dim, true));
    ffn2 = register_module("ffn2", nn::Linear(cfg_.ffn_dim, cfg_.dim, true));
    modulation = register_parameter("modulation", torch::empty({1, 6, cfg_.dim}));
}

torch::Tensor WanDiTBlockImpl::forward(const torch::Tensor& x_in, const torch::Tensor& e0,
                                             const torch::Tensor& freqs, const torch::Tensor& context) {
    auto x = x_in.contiguous();
    // e0 is [B,T,6,C]; modulation is [1,6,C]. unsqueeze(0) -> [1,1,6,C], add, unbind
    // the 6 along dim 2 -> six [B,T,C] tensors.
    auto e = (modulation.to(x.scalar_type()).unsqueeze(0) + e0).unbind(2);

    // BROADCAST the per-frame modulation instead of materialising it.
    //
    // Each e[i] is one vector PER LATENT FRAME that has to reach every token of
    // that frame. repeat_interleave did so by building a full [B,L,C] copy — 168
    // MiB at 1280x704x121f — and it was called SIX times per block, so ~1 GiB of
    // pure memcpy per block and ~30 GiB per forward, moving no information.
    //
    // The token axis is FRAME-MAJOR (x comes from [B,C,F,Hp,Wp].flatten(2)
    // .transpose(1,2), so token l = f*Hp*Wp + ...), which means a plain view to
    // [B,T,S,C] puts each frame's tokens on their own axis and e broadcasts along
    // it as [B,T,1,C] at zero cost. Same arithmetic, same result, no copy.
    const int64_t B = x.size(0), L = x.size(1), C = x.size(2);
    const int64_t T = e[0].size(1);
    // Escape hatch to force the old materialising path, for A/B verification that
    // the broadcast is arithmetically identical rather than merely plausible.
    static const bool kNoBcast = std::getenv("FOXBURROW_WAN_NO_BCAST") != nullptr;
    const bool frame_major = (T > 0 && L % T == 0) && !kNoBcast;
    const int64_t S = frame_major ? L / T : 0;

    // ev(i) is e[i] shaped to broadcast over the tokens of its own frame.
    auto ev = [&](int i) {
        return frame_major ? e[static_cast<std::size_t>(i)].unsqueeze(2)   // [B,T,1,C]
                           : repeat_e(e[static_cast<std::size_t>(i)], x);  // fallback
    };
    auto as_frames = [&](const torch::Tensor& t) {
        return frame_major ? t.view({B, T, S, C}) : t;
    };
    auto as_tokens = [&](const torch::Tensor& t) {
        return frame_major ? t.reshape({B, L, C}) : t;
    };

    auto y = self_attn->forward(
        as_tokens(torch::addcmul(ev(0), as_frames(layer_norm_no_affine(x, cfg_.eps)),
                                 1 + ev(1))),
        freqs);
    x = as_tokens(torch::addcmul(as_frames(x), as_frames(y), ev(2)));

    // Cross-attention is NOT modulated (matches the reference).
    x = x + cross_attn->forward(norm3->forward(x), context);

    auto h = as_tokens(torch::addcmul(ev(3), as_frames(layer_norm_no_affine(x, cfg_.eps)),
                                      1 + ev(4)));
    h = ffn_forward(h);
    x = as_tokens(torch::addcmul(as_frames(x), as_frames(h), ev(5)));
    return x;
}

// The FFN is the single largest transient in the model: ffn0 widens 3072 ->
// 14336, so at 1280x704x121f (27280 tokens) that intermediate is 782 MiB, and
// gelu produces a second one. 1.5 GiB live, per block, purely to be consumed
// immediately.
//
// The FFN is POINTWISE across tokens, so evaluating it in token slices is
// mathematically EXACT — not an approximation, not a quality trade. Only the
// [L, 3072] result has to be held in full. Measured: this is what brings
// 1280x704x121f sampling inside a 12 GiB card, where it previously died trying
// to allocate 1.46 GiB with 961 MiB free.
//
// The cost is a few extra kernel launches and one copy into the output buffer
// per slice, which is noise next to a 3072x14336 GEMM.
torch::Tensor WanDiTBlockImpl::ffn_forward(const torch::Tensor& h) {
    const int64_t L = h.size(1);
    const int64_t chunk = cfg_.ffn_chunk_tokens;
    if (chunk <= 0 || L <= chunk)
        return ffn2->forward(torch::gelu(ffn0->forward(h), "tanh"));

    auto out = torch::empty({h.size(0), L, cfg_.dim}, h.options());
    for (int64_t s = 0; s < L; s += chunk) {
        const int64_t n = std::min(chunk, L - s);
        auto seg = h.narrow(1, s, n);
        out.narrow(1, s, n).copy_(
            ffn2->forward(torch::gelu(ffn0->forward(seg), "tanh")));
    }
    return out;
}

// ---------------------------------------------------------------------------
// WanDiT
// ---------------------------------------------------------------------------

WanDiTImpl::WanDiTImpl(const WanDiTConfig& cfg) : cfg_(cfg) {
    patch_embedding = register_module("patch_embedding",
        torch::nn::Conv3d(torch::nn::Conv3dOptions(cfg_.in_dim, cfg_.dim,
                              {cfg_.patch_t, cfg_.patch_h, cfg_.patch_w})
                          .stride({cfg_.patch_t, cfg_.patch_h, cfg_.patch_w}).bias(true)));
    text_embedding0 = register_module("text_embedding0", nn::Linear(cfg_.text_dim, cfg_.dim, true));
    text_embedding2 = register_module("text_embedding2", nn::Linear(cfg_.dim, cfg_.dim, true));
    time_embedding0 = register_module("time_embedding0", nn::Linear(cfg_.freq_dim, cfg_.dim, true));
    time_embedding2 = register_module("time_embedding2", nn::Linear(cfg_.dim, cfg_.dim, true));
    time_projection1 = register_module("time_projection1", nn::Linear(cfg_.dim, 6 * cfg_.dim, true));
    blocks_.reserve(cfg_.num_layers);
    for (int i = 0; i < cfg_.num_layers; ++i) {
        blocks_.push_back(register_module("block" + std::to_string(i), WanDiTBlock(cfg_)));
    }
    const int64_t patch_prod = cfg_.patch_t * cfg_.patch_h * cfg_.patch_w;
    head_head = register_module("head_head", nn::Linear(cfg_.dim, patch_prod * cfg_.out_dim, true));
    head_modulation = register_parameter("head_modulation", torch::empty({1, 2, cfg_.dim}));
}

// Enumerate every Linear against the key it carries in the CHECKPOINT (and in
// LoRA files, which use the same Sequential-style paths). Single source of truth
// for the flattened-name -> file-key mapping so load() and apply_wan_lora()
// cannot drift apart.
void WanDiTImpl::visit_linears(const std::function<void(const std::string&, nn::Linear&)>& fn) {
    fn("text_embedding.0",  text_embedding0);
    fn("text_embedding.2",  text_embedding2);
    fn("time_embedding.0",  time_embedding0);
    fn("time_embedding.2",  time_embedding2);
    fn("time_projection.1", time_projection1);
    for (int i = 0; i < cfg_.num_layers; ++i) {
        const std::string b = "blocks." + std::to_string(i) + ".";
        auto& blk = blocks_[static_cast<std::size_t>(i)];
        fn(b + "self_attn.q",  blk->self_attn->q);
        fn(b + "self_attn.k",  blk->self_attn->k);
        fn(b + "self_attn.v",  blk->self_attn->v);
        fn(b + "self_attn.o",  blk->self_attn->o);
        fn(b + "cross_attn.q", blk->cross_attn->q);
        fn(b + "cross_attn.k", blk->cross_attn->k);
        fn(b + "cross_attn.v", blk->cross_attn->v);
        fn(b + "cross_attn.o", blk->cross_attn->o);
        fn(b + "ffn.0",        blk->ffn0);
        fn(b + "ffn.2",        blk->ffn2);
    }
    fn("head.head", head_head);
}

// Same idea for the norm GAINS, which LoRA files patch with a dense `.diff`
// rather than a low-rank pair (a [3072] vector has no useful factorisation).
void WanDiTImpl::visit_norm_gains(const std::function<void(const std::string&, torch::Tensor&)>& fn) {
    for (int i = 0; i < cfg_.num_layers; ++i) {
        const std::string b = "blocks." + std::to_string(i) + ".";
        auto& blk = blocks_[static_cast<std::size_t>(i)];
        fn(b + "self_attn.norm_q",  blk->self_attn->norm_q->weight);
        fn(b + "self_attn.norm_k",  blk->self_attn->norm_k->weight);
        fn(b + "cross_attn.norm_q", blk->cross_attn->norm_q->weight);
        fn(b + "cross_attn.norm_k", blk->cross_attn->norm_k->weight);
        fn(b + "norm3",             blk->norm3->weight);
    }
}

int WanDiTImpl::quantize_blocks_to_fp8() {
    // Quantize only the TRANSFORMER BLOCK linears (300 of them: 8 attention
    // projections + 2 FFN per block). That is where essentially all of the 5B
    // parameters live — the FFN pair alone is 3072x14336x2 per block — so this
    // captures the whole VRAM win.
    //
    // The embeddings, time projection and output head are deliberately left at
    // full precision. Together they are a rounding error in size, but they sit
    // at the very start and very end of the network where a per-tensor E4M3
    // scale has no neighbouring layers to absorb its error. Paying ~100 MiB to
    // keep them exact is the right trade, and it matches what the reference fp8
    // conversions ship.
    //
    // NOTE the dtype coupling: at::_scaled_mm emits bf16, so a DiT that will be
    // quantized MUST be loaded bf16, not fp16. Loading fp16 and quantizing here
    // yields bf16 GEMM outputs flowing into fp16 residuals — the same trap that
    // silently knocked umT5 off its fp8 path.
    int n = 0;
    for (auto& blk : blocks_) {
        for (nn::Linear* l : {&blk->self_attn->q, &blk->self_attn->k,
                              &blk->self_attn->v, &blk->self_attn->o,
                              &blk->cross_attn->q, &blk->cross_attn->k,
                              &blk->cross_attn->v, &blk->cross_attn->o,
                              &blk->ffn0, &blk->ffn2}) {
            (*l)->quantize_to_fp8();
            ++n;
        }
    }
    spdlog::info("[wan-dit] quantized {} block linears to fp8 E4M3", n);
    return n;
}

int apply_wan_lora(WanDiTImpl& dit, SafetensorsFile& f, float scale,
                   std::size_t* out_bytes) {
    torch::NoGradGuard ng;
    int patched = 0, low_rank = 0, bias_diffs = 0, gain_diffs = 0;
    std::size_t bytes = 0;

    // Wan LoRAs (Kijai's and the Comfy-Org conversions) use DOTTED module paths
    // under a "diffusion_model." prefix — NOT the kohya underscore mangling that
    // foxburrow::apply_lora expects, which is why that function cannot be reused
    // here and would silently patch nothing.
    //
    // They also carry no `alpha` tensors at all. That is not an omission to work
    // around: absent alpha means alpha == rank, so the conventional alpha/rank
    // factor is exactly 1 and the caller's `scale` is the whole story. Inventing
    // a default alpha here would silently rescale every Wan LoRA.
    const std::string P = "diffusion_model.";

    auto dev_of = [&](const torch::Tensor& t) { return t.device(); };
    auto fetch = [&](const std::string& key, torch::Device dev,
                     c10::ScalarType dt) -> torch::Tensor {
        auto cpu = f.materialize(key);
        return cpu.to(dev).to(dt);
    };

    dit.visit_linears([&](const std::string& base, nn::Linear& lin) {
        const std::string k = P + base;

        // TWO naming conventions in the wild, both common for Wan:
        //   kohya : lora_down / lora_up      (Kijai's turbo LoRA)
        //   PEFT  : lora_A    / lora_B       (most CivitAI community LoRAs)
        // Same math, same shapes — down/A is [r, in], up/B is [out, r]. Matching
        // only one silently applies NOTHING to files using the other, which reads
        // as "the LoRA had no effect" rather than as an error.
        std::string dn = k + ".lora_down.weight", up = k + ".lora_up.weight";
        if (!f.get(dn) || !f.get(up)) {
            dn = k + ".lora_A.weight";
            up = k + ".lora_B.weight";
        }
        const bool has_lr = f.get(dn) && f.get(up);
        const bool has_bd = static_cast<bool>(f.get(k + ".diff_b"));
        if (!has_lr && !has_bd) return;

        // Records go on the at-output list rather than into `weight`. For Wan
        // this is not merely a preference: the base may be fp8, whose GEMM never
        // reads a bf16 weight, so a baked delta would be silently discarded.
        // At-output also keeps the base pristine, so swapping LoRA sets is a
        // list clear rather than a 10 GiB checkpoint reload.
        nn::LinearImpl::LoraRec rec;
        rec.scale = scale;
        const auto dev = dev_of(lin->weight.defined() && lin->weight.numel()
                                    ? lin->weight : lin->bias);
        // Factors stay in the compute dtype the GEMM output uses.
        const auto dt = lin->bias.defined() && lin->bias.numel()
                            ? lin->bias.scalar_type() : torch::kFloat16;
        if (has_lr) {
            rec.A = fetch(dn, dev, dt);   // [r, in]
            rec.B = fetch(up, dev, dt);   // [out, r]
            bytes += static_cast<std::size_t>(rec.A.numel() + rec.B.numel())
                     * static_cast<std::size_t>(rec.A.element_size());
            ++low_rank;
        }
        if (has_bd) {
            rec.bias_delta = fetch(k + ".diff_b", dev, dt);
            bytes += static_cast<std::size_t>(rec.bias_delta.numel())
                     * static_cast<std::size_t>(rec.bias_delta.element_size());
            ++bias_diffs;
        }
        lin->loras.push_back(std::move(rec));
        ++patched;
    });

    // Norm gains and the patch-embedding bias have no at-output hook, so these
    // few small tensors ARE added in place. That dirties the base module: the
    // caller must reload the checkpoint before applying a different LoRA set,
    // which is what lora_dirty() reports.
    dit.visit_norm_gains([&](const std::string& base, torch::Tensor& gain) {
        auto e = f.get(P + base + ".diff");
        if (!e || !gain.defined()) return;
        gain.add_(fetch(P + base + ".diff", gain.device(), gain.scalar_type()), scale);
        ++gain_diffs;
    });
    dit.apply_patch_embed_bias_diff(f, P, scale, &gain_diffs);

    if (gain_diffs) dit.mark_lora_dirty();
    if (out_bytes) *out_bytes += bytes;

    spdlog::info("[wan-dit] LoRA applied at scale {:.2f}: {} modules "
                 "({} low-rank, {} bias diffs, {} dense diffs), {:.1f} MiB resident",
                 scale, patched, low_rank, bias_diffs, gain_diffs,
                 static_cast<double>(bytes) / (1024.0 * 1024.0));
    if (!patched)
        spdlog::warn("[wan-dit] LoRA matched NOTHING — wrong key convention for this file?");
    return patched;
}

void WanDiTImpl::apply_patch_embed_bias_diff(SafetensorsFile& f, const std::string& prefix,
                                             float scale, int* counter) {
    auto e = f.get(prefix + "patch_embedding.diff_b");
    if (!e || !patch_embedding->bias.defined()) return;
    auto d = f.materialize(prefix + "patch_embedding.diff_b")
                 .to(patch_embedding->bias.device())
                 .to(patch_embedding->bias.scalar_type());
    patch_embedding->bias.add_(d, scale);
    if (counter) ++*counter;
}

int WanDiTImpl::clear_wan_loras() {
    int n = 0;
    visit_linears([&](const std::string&, nn::Linear& lin) {
        if (!lin->loras.empty()) { n += static_cast<int>(lin->loras.size()); lin->loras.clear(); }
    });
    return n;
}

WanDiTConfig wan_dit_config_from(SafetensorsFile& f) {
    WanDiTConfig c;

    auto shape_of = [&](const char* key) -> std::vector<int64_t> {
        auto e = f.get(key);
        if (!e) return {};
        return std::vector<int64_t>(e->shape.begin(), e->shape.end());
    };

    // patch_embedding is Conv3d [dim, in_dim, pt, ph, pw] — it carries the model
    // width, the input channel count AND the patch size in one tensor.
    if (auto pe = shape_of("patch_embedding.weight"); pe.size() == 5) {
        c.dim     = pe[0];
        c.in_dim  = pe[1];
        c.patch_t = pe[2];
        c.patch_h = pe[3];
        c.patch_w = pe[4];
    }
    // head.head is [prod(patch) * out_dim, dim] — divide out the patch volume.
    if (auto hh = shape_of("head.head.weight"); hh.size() == 2) {
        const int64_t patch_prod = std::max<int64_t>(1, c.patch_t * c.patch_h * c.patch_w);
        c.out_dim = hh[0] / patch_prod;
    }
    if (auto ff = shape_of("blocks.0.ffn.0.weight"); ff.size() == 2) c.ffn_dim  = ff[0];
    if (auto te = shape_of("text_embedding.0.weight"); te.size() == 2) c.text_dim = te[1];

    // Layer count: highest blocks.<N>. index present.
    int max_block = -1;
    for (const auto& k : f.keys()) {
        if (k.rfind("blocks.", 0) != 0) continue;
        const auto dot = k.find('.', 7);
        if (dot == std::string::npos) continue;
        try { max_block = std::max(max_block, std::stoi(k.substr(7, dot - 7))); }
        catch (...) {}
    }
    if (max_block >= 0) c.num_layers = max_block + 1;

    // Wan fixes head_dim at 128 across every shipped variant, so the head count
    // follows from the width rather than being another thing to guess.
    c.num_heads = static_cast<int>(std::max<int64_t>(1, c.dim / 128));

    // in != out means the conditioning is concatenated on the channel axis
    // (A14B I2V: 4 mask + 16 cond + 16 noisy = 36 in, 16 out). Equal means the
    // 5B's frame-0 overwrite scheme.
    c.cond_mode = (c.in_dim != c.out_dim) ? WanCondMode::ChannelConcat
                                          : WanCondMode::FrameZero;

    spdlog::info("[wan-dit] config from checkpoint: dim {} ffn {} layers {} heads {} "
                 "in {} out {} ({})",
                 c.dim, c.ffn_dim, c.num_layers, c.num_heads, c.in_dim, c.out_dim,
                 c.cond_mode == WanCondMode::ChannelConcat ? "channel-concat I2V"
                                                           : "frame-0 T2V");
    return c;
}

void WanDiTImpl::load(SafetensorsFile& f, torch::Device device, c10::ScalarType dtype) {
    // HOST-MASTER-FIRST source. A miss against a present master is a REAL miss;
    // falling back to the file would reintroduce the disk read the master exists
    // to remove and hide a mis-built master.
    auto MAT = [&](const std::string& k) -> torch::Tensor {
        if (host_src_) {
            const torch::Tensor* t = host_src_->get(k);
            return t ? *t : torch::Tensor{};
        }
        return f.materialize(k);
    };

    torch::NoGradGuard ng;
    int missing = 0, loaded = 0;

    // Our module names are flattened (ffn0, text_embedding0) because libtorch
    // submodule names cannot contain '.', so map explicitly onto the file's
    // Sequential-style keys. Verified against the shipped
    // wan2.2_ti2v_5B_fp16.safetensors: 825 tensors = 30 blocks x 27 + 15.
    // `as` overrides the target dtype for the few tensors that must not follow the
    // model dtype (see patch_embedding below).
    auto put = [&](torch::Tensor dst, const std::string& key,
                   std::optional<c10::ScalarType> as = std::nullopt) {
        auto e = f.get(key);
        if (!e) { spdlog::warn("[wan-dit] missing key: {}", key); ++missing; return; }
        auto cpu = MAT(key);
        const auto want = as.value_or(dtype);
        const auto tdt = at::isFloatingType(cpu.scalar_type()) ? want : cpu.scalar_type();
        std::vector<int64_t> sizes(e->shape.begin(), e->shape.end());
        dst.set_data(at::empty(sizes, at::TensorOptions().device(device).dtype(tdt)));
        dst.data().copy_(cpu.to(tdt), /*non_blocking=*/true);
        ++loaded;
    };
    // Comfy "fp8_scaled": an E4M3 weight beside an F32 `<mod>.scale_weight`, and
    // for the A14B experts also a pre-calibrated `<mod>.scale_input` activation
    // scale. Wiring those straight onto LinearImpl's native _scaled_mm path is the
    // entire reason the file is 14.3 GiB rather than 28.6 — dequantising to bf16 on
    // load would throw that away and put a 14B expert back out of reach of a 32 GiB
    // card. Falls back to dequant when the device cannot do fp8 or the caller asked
    // for a non-fp8 dtype.
    int fp8_native = 0, fp8_dequant = 0;
    auto put_lin = [&](nn::Linear& l, const std::string& base) {
        const std::string wkey = base + ".weight";
        auto entry = f.get(wkey);
        auto scale_e = f.get(base + ".scale_weight");

        if (entry && scale_e && entry->dtype == "F8_E4M3" && cfg_.prefer_fp8_native) {
            std::vector<int64_t> sizes(entry->shape.begin(), entry->shape.end());
            const float wscale = MAT(base + ".scale_weight")
                                     .to(torch::kFloat32).item<float>();
            auto fp8_gpu = at::empty(sizes,
                at::TensorOptions().device(device).dtype(c10::kFloat8_e4m3fn));
            fp8_gpu.copy_(MAT(wkey).pin_memory(), /*non_blocking=*/true);

            l->weight_fp8        = std::move(fp8_gpu);
            l->weight_scale      = torch::full({1}, wscale,
                                       at::TensorOptions().device(device).dtype(torch::kFloat32));
            l->weight_scale_host = wscale;
            l->fp8_gemm_         = true;
            // The bf16 Parameter is dead weight once the fp8 GEMM owns the math;
            // releasing it is what keeps the expert at its on-disk size.
            l->weight.set_data(at::empty({0},
                at::TensorOptions().device(device).dtype(dtype)));

            // A shipped scale_input means the activation scale was calibrated at
            // export. Use it and skip calibration entirely — otherwise LinearImpl
            // would spend the first generation deriving a scale it was handed.
            if (f.get(base + ".scale_input")) {
                l->set_fp8_act_scale(
                    MAT(base + ".scale_input").to(torch::kFloat32).item<float>());
            }
            ++loaded; ++fp8_native;
            if (l->bias.defined() && l->bias.numel() > 0) put(l->bias, base + ".bias");
            return;
        }
        if (entry && entry->dtype == "F8_E4M3") ++fp8_dequant;
        put(l->weight, wkey);
        if (l->bias.defined() && l->bias.numel() > 0) put(l->bias, base + ".bias");
    };

    // patch_embedding stays in fp32. ComfyUI declares this Conv3d with
    // dtype=torch.float32 and feeds it x.float(), casting the result back to the
    // model dtype — the patch embed is the one place Wan wants full precision.
    // Loading it at the model dtype instead makes conv3d fail outright on the
    // input/weight type mismatch (and would silently change numerics if it didn't).
    put(patch_embedding->weight, "patch_embedding.weight", torch::kFloat32);
    put(patch_embedding->bias,   "patch_embedding.bias",   torch::kFloat32);
    put_lin(text_embedding0,  "text_embedding.0");
    put_lin(text_embedding2,  "text_embedding.2");
    put_lin(time_embedding0,  "time_embedding.0");
    put_lin(time_embedding2,  "time_embedding.2");
    put_lin(time_projection1, "time_projection.1");

    for (int i = 0; i < cfg_.num_layers; ++i) {
        const std::string b = "blocks." + std::to_string(i) + ".";
        auto& blk = blocks_[static_cast<std::size_t>(i)];
        put_lin(blk->self_attn->q,  b + "self_attn.q");
        put_lin(blk->self_attn->k,  b + "self_attn.k");
        put_lin(blk->self_attn->v,  b + "self_attn.v");
        put_lin(blk->self_attn->o,  b + "self_attn.o");
        put(blk->self_attn->norm_q->weight, b + "self_attn.norm_q.weight");
        put(blk->self_attn->norm_k->weight, b + "self_attn.norm_k.weight");
        put_lin(blk->cross_attn->q, b + "cross_attn.q");
        put_lin(blk->cross_attn->k, b + "cross_attn.k");
        put_lin(blk->cross_attn->v, b + "cross_attn.v");
        put_lin(blk->cross_attn->o, b + "cross_attn.o");
        put(blk->cross_attn->norm_q->weight, b + "cross_attn.norm_q.weight");
        put(blk->cross_attn->norm_k->weight, b + "cross_attn.norm_k.weight");
        put(blk->norm3->weight, b + "norm3.weight");
        put(blk->norm3->bias,   b + "norm3.bias");
        put_lin(blk->ffn0, b + "ffn.0");
        put_lin(blk->ffn2, b + "ffn.2");
        put(blk->modulation, b + "modulation");
    }

    put_lin(head_head, "head.head");
    put(head_modulation, "head.modulation");

    spdlog::info("[wan-dit] loaded {} tensors ({} missing) onto {} as {}"
                 "{}{}",
                 loaded, missing, device.str(), c10::toString(dtype),
                 fp8_native  ? fmt::format(" — {} linears NATIVE fp8", fp8_native) : "",
                 fp8_dequant ? fmt::format(" — {} fp8 DEQUANTISED (no native path)", fp8_dequant) : "");
    if (missing) throw std::runtime_error("wan-dit: " + std::to_string(missing) +
                                          " missing tensors — wrong checkpoint?");
}

torch::Tensor WanDiTImpl::forward(const torch::Tensor& x_in, const torch::Tensor& t,
                                  const torch::Tensor& context_in) {
    const auto dtype = x_in.scalar_type();

    // patch_embedding runs in fp32 (ComfyUI forces this) then casts back.
    auto x = patch_embedding->forward(x_in.to(torch::kFloat32)).to(dtype);  // [B,C,F,Hp,Wp]
    const int64_t B  = x.size(0);
    const int64_t F  = x.size(2), Hp = x.size(3), Wp = x.size(4);
    x = x.flatten(2).transpose(1, 2);                                        // [B, L, C]

    // Per-frame timestep -> [B, T, C], then the six modulation vectors.
    auto e = sinusoidal_timestep_embedding(t.flatten(), cfg_.freq_dim).to(dtype);
    e = time_embedding2->forward(torch::silu(time_embedding0->forward(e)));
    e = e.reshape({t.size(0), -1, cfg_.dim});                                // [B, T, C]
    auto e0 = time_projection1->forward(torch::silu(e)).unflatten(2, {6, cfg_.dim});

    auto context = text_embedding2->forward(
        torch::gelu(text_embedding0->forward(context_in.to(dtype)), "tanh"));

    auto freqs = build_rope(F, Hp, Wp, x.device());

    for (auto& blk : blocks_) x = blk->forward(x, e0, freqs, context);

    // Head: e is [B,T,C] -> [B,T,2,C] -> two [B,T,C].
    auto he = (head_modulation.to(dtype).unsqueeze(0) + e.unsqueeze(2)).unbind(2);
    x = head_head->forward(torch::addcmul(repeat_e(he[0], x),
                                          layer_norm_no_affine(x, cfg_.eps),
                                          1 + repeat_e(he[1], x)));

    // unpatchify: [B, L, pt*ph*pw*C] -> [B, C, F*pt, Hp*ph, Wp*pw]
    const int64_t c = cfg_.out_dim;
    x = x.slice(1, 0, F * Hp * Wp)
         .view({B, F, Hp, Wp, cfg_.patch_t, cfg_.patch_h, cfg_.patch_w, c});
    x = torch::einsum("bfhwpqrc->bcfphqwr", {x});
    return x.reshape({B, c, F * cfg_.patch_t, Hp * cfg_.patch_h, Wp * cfg_.patch_w});
}

}  // namespace foxburrow
