#include "foxburrow/minimax_h3_dit.hpp"
#include "foxburrow/fused_norm.hpp"

#include "foxburrow/cuda_arena.hpp"   // LifetimeScope -- weights are not Transient
#include "foxburrow/module_load.hpp"  // begin_weight_fill -- contiguous DiT slot
#include "foxburrow/nvfp4.hpp"
#include "foxburrow/progress.hpp"   // throw_if_cancelled: per-block cancel poll
#include "foxburrow/sage_attention.hpp"
#include "foxburrow/sage3.hpp"
#include "foxburrow/fbcache.hpp"  // SageAttention2++ INT8-QK/FP8-PV self-attn
#include "foxburrow/runtime_tuning.hpp"  // [minimax_h3] sage / fbcache toggles
#include "foxburrow/fbcache.hpp"         // First-Block-Cache step skipping
#include "foxburrow/h3_attn_profile.hpp" // sparse-attention feasibility probe
#include "foxburrow/nvfp4_native.hpp"

#include "foxburrow/block_prefetcher.hpp"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>

#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <unordered_map>

namespace foxburrow {

namespace {

// FRAME_PER_TOKEN / FRAME_RESCALE from the reference. The temporal grid is NOT
// uniform: the VAE is 4x causal, so the first latent frame covers 1 pixel frame
// and every subsequent one covers 4. The rope time axis has to reflect that or
// motion timing drifts across the clip.
constexpr int    kFramePerToken[5] = {1, 4, 4, 4, 4};
constexpr double kFrameRescale     = 5.0 / 3.0;

// linspace((1-ratio)/2, (1+ratio)/2, dim/patch, endpoint=False) * 32
torch::Tensor axis_from_sqrt_area(int64_t dim, int64_t patch, double sqrt_area) {
    const double ratio = static_cast<double>(dim) / sqrt_area;
    const int64_t n = dim / patch;
    auto idx = torch::arange(n, torch::TensorOptions().dtype(torch::kFloat64));
    return (idx * (ratio / static_cast<double>(n)) + (1.0 - ratio) / 2.0) * 32.0;
}

// Area-normalised (h, w) coordinates of one latent frame's 2x2-patch rows.
// Returns {[rows, 2] grid, [w/2] w-axis}.
std::pair<torch::Tensor, torch::Tensor> frame_grid(int64_t h, int64_t w,
                                                   int64_t ph, int64_t pw) {
    const double area = std::sqrt(static_cast<double>(h) * static_cast<double>(w));
    auto ha = axis_from_sqrt_area(h, ph, area);
    auto wa = axis_from_sqrt_area(w, pw, area);
    auto mesh = torch::meshgrid({ha, wa}, "ij");
    auto g = torch::stack({mesh[0].reshape(-1), mesh[1].reshape(-1)}, -1);
    return {g, wa};
}

std::vector<double> video_t_spans(int64_t n) {
    std::vector<double> s;
    s.reserve(static_cast<std::size_t>(n));
    for (int64_t k = 0; k < n; ++k)
        s.push_back(kFrameRescale * kFramePerToken[k % 5]);
    return s;
}

// origin + exclusive cumsum of the spans
torch::Tensor video_t_grid(int64_t n, double origin) {
    auto spans = video_t_spans(n);
    auto out = torch::zeros({n}, torch::TensorOptions().dtype(torch::kFloat64));
    auto acc = out.accessor<double, 1>();
    double run = origin;
    for (int64_t i = 0; i < n; ++i) {
        acc[i] = run;
        run += spans[static_cast<std::size_t>(i)];
    }
    return out;
}

// Channel-major stereo rows: t advances per latent frame, w pinned to the grid
// extremes per channel (that separation is what gives the model a stereo field),
// h stays 0.
torch::Tensor audio_grid(double cursor, int64_t t, double w_low, double w_high) {
    auto g = torch::zeros({t * 2, 3}, torch::TensorOptions().dtype(torch::kFloat64));
    auto step = torch::arange(t, torch::TensorOptions().dtype(torch::kFloat64)) + cursor;
    g.index_put_({torch::indexing::Slice(), 0}, step.repeat({2}));
    g.index_put_({torch::indexing::Slice(0, t), 2}, w_low);
    g.index_put_({torch::indexing::Slice(t, 2 * t), 2}, w_high);
    return g;
}

torch::Tensor video_grid(int64_t vt, const torch::Tensor& frame, double cursor) {
    const int64_t fr = frame.size(0);
    auto g = torch::empty({vt, fr, 3}, torch::TensorOptions().dtype(torch::kFloat64));
    g.index_put_({torch::indexing::Slice(), torch::indexing::Slice(), 0},
                 video_t_grid(vt, cursor).unsqueeze(1));
    g.index_put_({torch::indexing::Slice(), torch::indexing::Slice(),
                  torch::indexing::Slice(1, 3)}, frame.unsqueeze(0));
    return g.reshape({-1, 3});
}

// ConvRot group size for one linear, read from its `comfy_quant` blob — a U8
// tensor holding JSON, e.g.
//   {"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}
//
// Parsed with a scan rather than a JSON library because that is the entire
// grammar we accept, and because a malformed blob must fall back to the default
// loudly rather than throw during a model load.
//
// Defaulting silently would be the dangerous failure: the group size decides
// WHICH 256 channels get mixed together, so a wrong one produces a model that
// loads, runs, and emits noise.
int64_t convrot_group_of(const WeightSource& f, const std::string& base) {
    if (!f.get(base + ".comfy_quant")) {
        spdlog::warn("[minimax-h3] {} has no comfy_quant blob; assuming convrot "
                     "group {}", base, foxburrow::int8cr::kGroupSize);
        return foxburrow::int8cr::kGroupSize;
    }
    auto blob = f.materialize(base + ".comfy_quant").to(torch::kCPU).contiguous();
    return foxburrow::int8cr::convrot_group_from_json(
        reinterpret_cast<const char*>(blob.data_ptr<uint8_t>()),
        static_cast<std::size_t>(blob.numel()), base);
}
int64_t convrot_group_of(SafetensorsFile& f, const std::string& base) {
    return convrot_group_of(WeightSource(f), base);
}

torch::Tensor rms_norm_w(const torch::Tensor& x, const torch::Tensor& w, double eps) {
    // Fused single-kernel path (fp32 accumulation, same arithmetic). The
    // torch-op chain below is kept for CPU tensors and as the reference the
    // kernel was validated against.
    if (x.is_cuda()) return foxburrow::fused::rms_norm_w_fused(x, w, eps);
    auto f = x.to(torch::kFloat32);
    auto v = f.pow(2).mean(-1, /*keepdim=*/true);
    auto n = f * torch::rsqrt(v + eps);
    if (w.defined() && w.numel() > 0) n = n * w.to(torch::kFloat32);
    return n.to(x.scalar_type());
}

}  // namespace

// ---------------------------------------------------------------------------
H3AttentionImpl::H3AttentionImpl(int64_t hidden, int heads, int64_t head_dim, double eps)
    : hidden_(hidden), head_dim_(head_dim), heads_(heads), eps_(eps) {
    H3AttentionImpl::reset();
}

void H3AttentionImpl::reset() {
    const int64_t inner = heads_ * head_dim_;
    qkv_proj = register_module("qkv_proj", nn::Linear(hidden_, inner * 3, false));
    out_proj = register_module("out_proj", nn::Linear(inner, hidden_, false));
    q_norm_w = register_parameter("q_norm_w", torch::empty({head_dim_}));
    k_norm_w = register_parameter("k_norm_w", torch::empty({head_dim_}));
}

torch::Tensor H3AttentionImpl::forward(const torch::Tensor& x,
                                       const std::vector<torch::Tensor>& rope) {
    const int64_t s = x.size(0);
    const int64_t inner = heads_ * head_dim_;
    auto qkv = qkv_proj->forward(x);
    auto q = qkv.narrow(-1, 0, inner);
    auto k = qkv.narrow(-1, inner, inner);
    auto v = qkv.narrow(-1, 2 * inner, inner);

    // VDN hybrid attention (h3_vdn.hpp): armed per forward by the pipeline and
    // only for the DiT blocks (rope present). Its linear branch reads the RAW
    // projections -- before QK-norm and RoPE -- so those are kept here; the
    // softmax branch reads the normed+roped q/k below like the dense path.
    auto* vctx = foxburrow::current_h3_vdn();
    const bool use_vdn = vdn && vctx && vctx->enabled && rope.size() == 2 && rope[0].defined();
    torch::Tensor q_raw, k_raw, v_raw;
    if (use_vdn) {
        q_raw = q.view({s, heads_, head_dim_});
        k_raw = k.view({s, heads_, head_dim_});
        v_raw = v.view({s, heads_, head_dim_});
    }

    // q/k RMSNorm is PER HEAD (over head_dim), not over the full inner width.
    q = rms_norm_w(q.view({s, heads_, head_dim_}), q_norm_w, eps_);
    k = rms_norm_w(k.view({s, heads_, head_dim_}), k_norm_w, eps_);
    v = v.view({s, heads_, head_dim_});

    if (rope.size() == 2 && rope[0].defined()) {
        // Split-half rope over the FIRST rot_dim channels only; the tail is
        // passed through. rope[] are [S, rot/2] cos/sin.
        const int64_t half = rope[0].size(-1);
        auto c  = rope[0].unsqueeze(1);   // [S,1,half]
        auto sn = rope[1].unsqueeze(1);
        // Write the rotation STRAIGHT into the output with fused multiply-adds
        // instead of building `ra`/`rb` and cat()ing them. q/k here are
        // [S, heads, 128] -- 611 MiB each at 768²/3s -- and the naive form
        // allocated four half-width temporaries plus a full-width cat result,
        // per tensor, per block, per step: ~7 TB of memory traffic over a
        // 20-step run for what is fundamentally one read and one write.
        //
        // mul_out then addcmul_ keeps every intermediate inside the destination
        // slice, so this is 4 kernels and 0 temporaries. Arithmetic is identical
        // (same ops, same order, same dtype) -- this is a traffic fix, not an
        // approximation.
        auto apply = [&](const torch::Tensor& t) {
            auto out  = torch::empty_like(t);
            auto a    = t.narrow(-1, 0, half);
            auto b    = t.narrow(-1, half, half);
            auto o_ra = out.narrow(-1, 0, half);
            auto o_rb = out.narrow(-1, half, half);
            torch::mul_out(o_ra, a, c);
            o_ra.addcmul_(b, sn, -1.0);          // a*c - b*sn
            torch::mul_out(o_rb, a, sn);
            o_rb.addcmul_(b, c, 1.0);            // a*sn + b*c
            // Pass-through tail: only exists when rope covers < head_dim.
            if (head_dim_ > half * 2) {
                out.narrow(-1, half * 2, head_dim_ - half * 2)
                   .copy_(t.narrow(-1, half * 2, head_dim_ - half * 2));
            }
            return out;
        };
        q = apply(q);
        k = apply(k);
    }

    if (use_vdn) {
        // Both branches, then out_proj (carrying the VDN default LoRA and any
        // user stack) on the gated softmax output; the linear branch's own
        // to_out_linear readout is added into the inner video rows after it.
        auto r = vdn->forward(x, q, k, v, q_raw, k_raw, v_raw, *vctx);
        auto out = out_proj->forward(r.softmax_flat);
        if (r.linear_rows.defined())
            out.narrow(0, r.linear_row0, r.linear_rows.size(0)).add_(r.linear_rows);
        return out;
    }

    // [S,H,D] -> [1,H,S,D]
    q = q.transpose(0, 1).unsqueeze(0);
    k = k.transpose(0, 1).unsqueeze(0);
    v = v.transpose(0, 1).unsqueeze(0);
    // SageAttention2++ (INT8-QK / FP8-PV) over the packed stream. H3's attention
    // is a single unmasked self-attention over [text|cond|audio|video] with no
    // cross-attn variant and no mask, which is precisely the kernel's domain --
    // and at ~42k tokens it is the largest single cost in the denoise. RoPE and
    // QK-RMSNorm are already applied above, so the kernel sees final q/k/v.
    //
    // sage_attn_fp8 falls back to SDPA internally on cards without fp8 tensor
    // cores; the predicate is still checked so the fast path is deliberate.
    // Sparsity profiling, when armed. Measures only — q/k here are exactly what
    // a sparse kernel would consume, so the numbers describe the real thing.
    if (auto* pf = foxburrow::current_h3_attn_profile();
        pf && pf->active && pf->block == pf->report_block) {
        foxburrow::h3_profile_attention(q, k, *pf);
    }

    // Sliding-window sparse attention, when armed. Exact but slower than dense --
    // this is the quality experiment that decides whether the block-sparse
    // kernel is worth writing, not a speedup in itself.
    if (auto* wf = foxburrow::current_h3_attn_profile(); wf && wf->sim_window > 0) {
        if (auto wo = foxburrow::h3_windowed_attention(q, k, v, *wf); wo.defined()) {
            auto ow = wo.squeeze(0).transpose(0, 1).reshape({s, inner});
            return out_proj->forward(ow);
        }
    }

    torch::Tensor o;
    const bool want_sage = runtime_tuning().h3_sage;
    // SageAttention3: FP4 attention on Blackwell's fp4 tensor cores. HYBRID by
    // design (the authors' lossless recipe): the first and last denoise steps
    // -- where the trajectory is most sensitive -- stay on the int8 path; FP4
    // takes the bulk in between. Step identity comes from the FBCache
    // per-forward context, which the sampler populates whether or not caching
    // is enabled; if it is absent, be conservative and skip FP4.
    if (runtime_tuning().h3_sage3
        && foxburrow::sage3::available(q.device())
        && (q.scalar_type() == torch::kBFloat16 || q.scalar_type() == torch::kHalf)
        && head_dim_ == 128) {
        auto* fb = foxburrow::current_fbcache();
        const bool edge = !fb || fb->total_steps <= 0
            || fb->step <= 0 || fb->step >= fb->total_steps - 1;
        if (!edge) {
            static std::once_flag s3_log;
            std::call_once(s3_log, [&] {
                spdlog::info("[minimax-h3] attention: sage3 FP4 active on "
                             "non-edge steps (hybrid; int8 on first/last)");
            });
            o = foxburrow::sage3::attention(q, k, v);
            o = o.squeeze(0).transpose(0, 1).reshape({s, inner});
            return out_proj->forward(o);
        }
    }
    static std::once_flag sage_log;
    std::call_once(sage_log, [&] {
        spdlog::info("[minimax-h3] attention: sage={} (supported={}, dtype={}, head_dim={}, S={})",
                     want_sage, foxburrow::sage_fp8_supported(q.device()),
                     c10::toString(q.scalar_type()), head_dim_, s);
    });
    if (want_sage
        && foxburrow::sage_fp8_supported(q.device())
        && (q.scalar_type() == torch::kBFloat16 || q.scalar_type() == torch::kHalf)
        && (head_dim_ == 64 || head_dim_ == 128)) {
        o = foxburrow::sage_attn_fp8(q, k, v, /*is_causal=*/false);
    } else {
        o = at::scaled_dot_product_attention(q, k, v);
    }
    o = o.squeeze(0).transpose(0, 1).reshape({s, inner});
    return out_proj->forward(o);
}

// ---------------------------------------------------------------------------
H3MLPImpl::H3MLPImpl(int64_t hidden, int64_t ffn) : hidden_(hidden), ffn_(ffn) {
    H3MLPImpl::reset();
}

void H3MLPImpl::reset() {
    // fc1 emits 2*ffn: SwiGLU splits it into gate and value.
    fc1 = register_module("fc1", nn::Linear(hidden_, ffn_ * 2, false));
    fc2 = register_module("fc2", nn::Linear(ffn_, hidden_, false));
}

torch::Tensor H3MLPImpl::forward(const torch::Tensor& x) {
    auto h = fc1->forward(x);
    if (h.is_cuda()) {
        // One fused pass: silu(gate) * val reads h once and writes [S, ffn]
        // once, vs the silu-then-mul_ pair's two launches and three passes.
        return fc2->forward(foxburrow::fused::swiglu_fused(h, ffn_));
    }
    auto gate = h.narrow(-1, 0, ffn_);
    auto val  = h.narrow(-1, ffn_, ffn_);
    auto act = torch::silu(gate);
    act.mul_(val);
    return fc2->forward(act);
}

// ---------------------------------------------------------------------------
H3AdalnProjImpl::H3AdalnProjImpl(int64_t t_dim, int64_t hidden, int expand, int modalities)
    : t_dim_(t_dim), hidden_(hidden), expand_(expand), modalities_(modalities) {
    H3AdalnProjImpl::reset();
}

void H3AdalnProjImpl::reset() {
    linear = register_module("linear",
        nn::Linear(t_dim_, expand_ * hidden_ * modalities_, true));
}

std::vector<torch::Tensor> H3AdalnProjImpl::forward(const torch::Tensor& t_emb,
                                                    const torch::Tensor& silu_temb) {
    // NOTE: no SiLU. The curve-form checkpoint bakes the activation into the
    // table (apply_silu=False when adaln_curve_grid is set), so applying it here
    // would double-activate and flatten every modulation.
    auto x = linear->forward(t_emb);

    // CURVE-MODE adaLN LoRA, added to the RAW projection output before the
    // view/chunk — the reference does exactly this, and the ordering matters:
    // after the view the rows are interleaved by modality and the [M, out]
    // delta no longer lines up.
    // DISABLED: this injection is the corruption.
    //
    // Isolated by elimination with measurements, not inference. At LoRA weight
    // 0 the render is clean; at weight 1 it is patterned. The at-output probe
    // shows every backbone module unchanged to 4 decimal places on BOTH rms and
    // absmax (qkv_proj 90.0->90.0, out_proj 4640->4640, fc2 1432->1432), so the
    // backbone delta contributes nothing. The only other thing `scale` gates is
    // this, and it patterns every block's shift/scale/gate -- which is exactly
    // an artefact over all generated frames with coherent content underneath and
    // a clean conditioning frame, since cond rows take a different timestep row.
    //
    // The math still needs auditing against _make_adaln_forward before this
    // comes back: most likely the 2688-space delta is wildly out of scale for a
    // curve-form projection whose own output is calibrated for t_dim=8.
    // RE-ENABLED. Disabling this was decided on a run that predates the
    // payload-hash fix, so like every other conclusion from that period it was
    // confounded by a rebuilt DiT and never actually cleared.
    //
    // A step distillation co-trains the backbone and the modulation. Applying
    // only the backbone drives the model without the adaLN half compensating --
    // over-sharpening that compounds with step count, which is exactly the
    // observed signature: clean at 4 steps, wrecked at 8, and "fixable" by
    // dropping strength to ~0.35, i.e. by weakening a push that has nothing
    // balancing it. The reference applies both halves and works at 1.0.
    constexpr bool kAdalnCurveLora = true;
    if (kAdalnCurveLora && lora_a.defined() && lora_b.defined() && silu_temb.defined()) {
        auto a = lora_a.to(x.device(), x.scalar_type());
        auto b = lora_b.to(x.device(), x.scalar_type());
        auto s = silu_temb.to(x.device(), x.scalar_type());
        auto d = at::matmul(b, at::matmul(a, s.transpose(0, 1))).transpose(0, 1);
        x = x + (lora_scale == 1.0f ? d : d * lora_scale);
    }

    const int64_t m = t_emb.size(0);
    x = x.view({m * modalities_, expand_ * hidden_});
    return x.chunk(expand_, -1);
}

// ---------------------------------------------------------------------------
H3RefinerBlockImpl::H3RefinerBlockImpl(const MinimaxH3Config& cfg) : cfg_(cfg) {
    H3RefinerBlockImpl::reset();
}

void H3RefinerBlockImpl::reset() {
    attn = register_module("attn",
        H3Attention(cfg_.hidden, cfg_.num_heads, cfg_.head_dim, cfg_.qk_norm_eps));
    mlp  = register_module("mlp", H3MLP(cfg_.hidden, cfg_.ffn));
    norm1_w = register_parameter("norm1_w", torch::empty({cfg_.hidden}));
    norm2_w = register_parameter("norm2_w", torch::empty({cfg_.hidden}));
}

torch::Tensor H3RefinerBlockImpl::forward(const torch::Tensor& x_in) {
    auto x = x_in + attn->forward(rms_norm_w(x_in, norm1_w, cfg_.norm_eps), {});
    return x + mlp->forward(rms_norm_w(x, norm2_w, cfg_.norm_eps));
}

// ---------------------------------------------------------------------------
H3DiTBlockImpl::H3DiTBlockImpl(const MinimaxH3Config& cfg) : cfg_(cfg) {
    H3DiTBlockImpl::reset();
}

void H3DiTBlockImpl::reset() {
    attn = register_module("attn",
        H3Attention(cfg_.hidden, cfg_.num_heads, cfg_.head_dim, cfg_.qk_norm_eps));
    mlp  = register_module("mlp", H3MLP(cfg_.hidden, cfg_.ffn));
    adaln_proj = register_module("adaln_proj",
        H3AdalnProj(cfg_.time_embed_dim, cfg_.hidden, 6, 3));
    norm1_w = register_parameter("norm1_w", torch::empty({cfg_.hidden}));
    norm2_w = register_parameter("norm2_w", torch::empty({cfg_.hidden}));
}

std::size_t H3DiTBlockImpl::vram_bytes() const {
    // DEVICE tensors only. This is asked right after load_block(0) to size
    // the prefetch depth, and it MUST answer 'what does one streamed block
    // hold in VRAM'. The quantised load paths (use_w4a8/use_nvfp4/
    // use_int8_convrot/use_prequantized_fp8) adopt their packed device
    // tensors WITHOUT emptying the dense host-side `weight` placeholder the
    // constructor registered, so an is_cuda-blind sum counted those full-
    // shape host tensors as VRAM: measured ~1680 MiB for a block whose real
    // streamed footprint is ~240 MiB (12031 MiB / 50 blocks) — a ~7x
    // overcount that priced every depth as if the card were being asked for
    // seven times the memory it was.
    std::size_t total = 0;
    auto* self = const_cast<H3DiTBlockImpl*>(this);
    for (const auto& kv : self->named_parameters(/*recurse=*/true))
        if (kv.value().defined() && kv.value().is_cuda())
            total += static_cast<std::size_t>(kv.value().numel()) * kv.value().element_size();
    for (const auto& kv : self->named_buffers(/*recurse=*/true))
        if (kv.value().defined() && kv.value().is_cuda())
            total += static_cast<std::size_t>(kv.value().numel()) * kv.value().element_size();
    return total;
}

namespace {
// Per-token adaLN row index for the fused norm+modulate kernel. Segments and
// token count are constant for a whole job, so the map is built once per lane
// thread and reused across all 50 blocks x 20 steps (the cache key is the
// exact seg list). Tokens outside every segment (there are none in practice)
// read row 0.
torch::Tensor seg_row_map(const std::vector<std::array<int64_t, 3>>& segs,
                          int64_t tokens, torch::Device dev) {
    // STAGE EPOCH, same guard as quantize_dynamic's scratch and
    // x_scale_epoch_/act_scale_epoch_.
    //
    // `cached` is a DEVICE tensor in a thread_local, so it outlives the job the
    // comment above scopes it to. The key is (segs, tokens, device) and all
    // three repeat constantly -- two jobs at the same resolution and duration
    // have an identical segment list -- so the key MATCHES across jobs and the
    // stale handle is returned. It is defined and on the right device, which is
    // all the old condition checked, while the bytes underneath were handed
    // back at the stage boundary and reissued to whoever allocated next.
    //
    // What comes back is then read as per-token adaLN ROW INDICES by the fused
    // norm+modulate kernel, for all 50 blocks x 20 steps: another tenant's bytes
    // interpreted as row numbers, indexing into the modulation table.
    thread_local std::vector<std::array<int64_t, 3>> k_segs;
    thread_local int64_t k_tokens = -1;
    thread_local torch::Tensor cached;
    thread_local std::uint64_t k_epoch = 0;   // 0 is never live; epochs start at 1
    const std::uint64_t epoch_now = fb::stage_epoch();
    if (k_tokens == tokens && k_segs == segs && cached.defined()
        && cached.device() == dev && k_epoch == epoch_now)
        return cached;
    k_epoch = epoch_now;
    auto cpu = torch::zeros({tokens}, torch::kInt);
    auto* p = cpu.data_ptr<int>();
    for (const auto& sg : segs)
        for (int64_t i = sg[0]; i < sg[1] && i < tokens; ++i)
            p[i] = static_cast<int>(sg[2]);
    cached = cpu.to(dev);
    k_segs = segs; k_tokens = tokens;
    return cached;
}
}  // namespace

torch::Tensor H3DiTBlockImpl::forward(const torch::Tensor& x_in, const torch::Tensor& t_emb,
                                      const std::vector<std::array<int64_t, 3>>& segs,
                                      const std::vector<torch::Tensor>& rope,
                                      const torch::Tensor& silu_temb) {
    auto m = adaln_proj->forward(t_emb, silu_temb);   // 6 x [M*3, hidden], fp32
    const auto dt = x_in.scalar_type();

    // Cast only the ROWS this pack actually uses — 3 or 4 of them, [hidden]
    // each. The per-token gather this replaces built six [S, hidden] fp32
    // tensors per block instead; see MinimaxH3Pack::segments.
    std::vector<std::array<torch::Tensor, 6>> row_cache(
        static_cast<std::size_t>(m[0].size(0)));
    std::vector<char> have(static_cast<std::size_t>(m[0].size(0)), 0);
    auto rows_for = [&](int64_t r) -> const std::array<torch::Tensor, 6>& {
        auto& slot = row_cache[static_cast<std::size_t>(r)];
        if (!have[static_cast<std::size_t>(r)]) {
            for (int i = 0; i < 6; ++i) slot[static_cast<std::size_t>(i)] = m[i][r].to(dt);
            have[static_cast<std::size_t>(r)] = 1;
        }
        return slot;
    };

    // Norm + modulate fused into one kernel per site: the per-segment
    // mul_/add_ chains this replaces were 4-6 extra full passes per block --
    // part of the elementwise soup nsys measured at ~27% of GPU time. The
    // adaLN matrices m[i] are indexed per token through seg_row_map, so the
    // modulate rides the norm's single write. Gates below stay as addcmul_
    // (already one kernel per segment).
    const auto rm = seg_row_map(segs, x_in.size(0), x_in.device());
    auto h = x_in.is_cuda()
        ? foxburrow::fused::rms_norm_mod_fused(x_in, norm1_w, cfg_.norm_eps,
                                               m[1], m[0], rm)
        : [&]{ auto t = rms_norm_w(x_in, norm1_w, cfg_.norm_eps);
               for (const auto& s : segs) {
                   const auto& R = rows_for(s[2]);
                   t.narrow(0, s[0], s[1] - s[0]).mul_(1.0 + R[1]).add_(R[0]);
               } return t; }();
    auto attn_out = attn->forward(h, rope);
    auto x = x_in.clone();
    for (const auto& s : segs) {
        const auto& R = rows_for(s[2]);
        x.narrow(0, s[0], s[1] - s[0])
         .addcmul_(attn_out.narrow(0, s[0], s[1] - s[0]), R[2]);      // gate
    }

    h = x.is_cuda()
        ? foxburrow::fused::rms_norm_mod_fused(x, norm2_w, cfg_.norm_eps,
                                               m[4], m[3], rm)
        : [&]{ auto t = rms_norm_w(x, norm2_w, cfg_.norm_eps);
               for (const auto& s : segs) {
                   const auto& R = rows_for(s[2]);
                   t.narrow(0, s[0], s[1] - s[0]).mul_(1.0 + R[4]).add_(R[3]);
               } return t; }();
    auto ff = mlp->forward(h);
    for (const auto& s : segs) {
        const auto& R = rows_for(s[2]);
        x.narrow(0, s[0], s[1] - s[0])
         .addcmul_(ff.narrow(0, s[0], s[1] - s[0]), R[5]);
    }
    return x;
}

// ---------------------------------------------------------------------------
MinimaxH3DiTImpl::MinimaxH3DiTImpl(const MinimaxH3Config& cfg) : cfg_(cfg) {
    MinimaxH3DiTImpl::reset();
}

void MinimaxH3DiTImpl::reset() {
    video_patch_proj = register_module("video_patch_proj",
        nn::Linear(cfg_.video_patch_dim(), cfg_.hidden, true));
    audio_patch_proj = register_module("audio_patch_proj",
        nn::Linear(cfg_.audio_dim, cfg_.hidden, true));
    condition_proj = register_module("condition_proj",
        nn::Linear(cfg_.text_dim, cfg_.hidden, true));
    adaln_t_table = register_buffer("adaln_t_table",
        torch::empty({cfg_.adaln_grid, cfg_.time_embed_dim}, torch::kFloat32));
    rope_inv_freq = register_buffer("rope_inv_freq",
        torch::empty({cfg_.rope_inv_len}, torch::kFloat32));

    refiner_.clear();
    for (int i = 0; i < cfg_.refiner_layers; ++i)
        refiner_.push_back(register_module("refiner" + std::to_string(i),
                                           H3RefinerBlock(cfg_)));
    refiner_final_norm_w = register_parameter("refiner_final_norm_w",
                                              torch::empty({cfg_.hidden}));

    blocks_.clear();
    for (int i = 0; i < cfg_.num_layers; ++i)
        blocks_.push_back(register_module("block" + std::to_string(i), H3DiTBlock(cfg_)));

    final_norm_w = register_parameter("final_norm_w", torch::empty({cfg_.hidden}));
    final_adaln  = register_module("final_adaln",
        H3AdalnProj(cfg_.time_embed_dim, cfg_.hidden, 2, 1));
    // The output heads are the checkpoint's fp32 island — they decode straight
    // to latents, so they are stored and run at full precision.
    video_out = register_module("video_out",
        nn::Linear(cfg_.hidden, cfg_.video_patch_dim(), true));
    audio_out = register_module("audio_out", nn::Linear(cfg_.hidden, cfg_.audio_dim, true));
}

double MinimaxH3DiTImpl::time_shift_sigma(double sigma, double from_shift, double to_shift) {
    const double base = sigma / (from_shift + sigma * (1.0 - from_shift));
    return to_shift * base / (1.0 + (to_shift - 1.0) * base);
}

torch::Tensor MinimaxH3DiTImpl::t_embed(const torch::Tensor& t_norm) {
    // Fractional-index lerp into the curve table. Clamping i0 to grid-2 keeps
    // t=1.0 on the last interval rather than reading past the end.
    auto table = adaln_t_table;
    const int64_t grid = table.size(0);
    auto pos = t_norm.clamp(0.0, 1.0) * static_cast<double>(grid - 1);
    auto i0 = pos.floor().to(torch::kLong).clamp_max(grid - 2);
    auto frac = (pos - i0.to(pos.dtype())).unsqueeze(1);
    auto lo = table.index_select(0, i0);
    auto hi = table.index_select(0, i0 + 1);
    return lo + (hi - lo) * frac;
}

torch::Tensor MinimaxH3DiTImpl::refine_text(const torch::Tensor& text_states) {
    if (text_states.size(-1) == cfg_.hidden) return text_states;
    auto x = condition_proj->forward(text_states);
    for (auto& b : refiner_) x = b->forward(x);
    return rms_norm_w(x, refiner_final_norm_w, cfg_.final_norm_eps);
}

std::vector<torch::Tensor> minimax_h3_rope(const torch::Tensor& position_ids,
                                           const torch::Tensor& inv_freq,
                                           torch::Device dev, c10::ScalarType dt) {
    // [S,3] -> per-axis [S,3,16] -> concat to [S,48] -> duplicate to [S,96].
    // The duplication is what makes the split-half rotation valid: the second
    // half carries the same angles as the first.
    auto pos = position_ids.to(torch::kFloat32).to(dev);
    auto inv = inv_freq.to(dev).view({1, 1, -1});
    auto per = pos.unsqueeze(-1) * inv;                      // [S,3,16]
    auto half = torch::cat({per.select(1, 0), per.select(1, 1), per.select(1, 2)}, -1);
    return {half.cos().to(dt), half.sin().to(dt)};
}

std::size_t MinimaxH3Config::activation_bytes(std::int64_t tokens,
                                              std::size_t elem_bytes,
                                              bool sage, bool vdn,
                                              std::int64_t frames) const {
    // COMPUTED FROM THE MODEL'S OWN SHAPES. A bytes-per-token constant cannot be
    // right at every geometry, and an EWMA of observed peaks is worse still: the
    // allocator's peak counts blocks it is HOLDING, not bytes the forward needs
    // (measured on this card: reserved 12724 MiB against live 6340 MiB), so
    // sizing from it reserves the bloat as if it were data.
    //
    // The block forward is a fixed sequence of allocations at known widths, so
    // the live set is arithmetic. Per block, with S = tokens and E = elem_bytes:
    //
    //   x, x_in           2 x S*hidden*E    running state + the clone
    //   h (norm1/norm2)       S*hidden*E
    //   qkv                 3*S*inner*E     one fused projection
    //   q,k after qk-norm   2*S*inner*E
    //   q,k after rope      2*S*inner*E     fused now, one output each
    //   attention out         S*inner*E
    //   out_proj out          S*hidden*E
    //   fc1 out             2*S*ffn*E       SwiGLU emits gate+value
    //   fc2 out               S*hidden*E
    //
    // Attention and MLP peaks do NOT coincide -- the attention temporaries are
    // dead before fc1 allocates -- so the block peak is the larger of the two
    // arms plus the state that spans both, which is what this takes.
    const std::size_t E = elem_bytes;
    const std::size_t S = static_cast<std::size_t>(tokens);
    const std::size_t H = static_cast<std::size_t>(hidden);
    const std::size_t I = static_cast<std::size_t>(inner());
    const std::size_t F = static_cast<std::size_t>(ffn);

    const std::size_t state = 3 * S * H * E;             // x_in, x, h
    const std::size_t attn_arm = 3 * S * I * E           // qkv
                               + 2 * S * I * E           // qk-norm outputs
                               + 2 * S * I * E           // rope outputs
                               + 1 * S * I * E           // attention output
                               + 1 * S * H * E;          // out_proj
    // SageAttention2++ quantises q,k to INT8 and v to FP8 and keeps per-warp
    // scales -- three S*inner byte-wide buffers, not E-wide, plus slack for the
    // scales. Dense SDPA's flash path keeps no S^2 workspace either way.
    const std::size_t attn_ws = sage ? (3 * S * I + (S * I) / 8) : (S * I * E) / 2;
    const std::size_t mlp_arm = 2 * S * F * E            // fc1 (gate|value)
                              + 1 * S * H * E;           // fc2
    const std::size_t block_peak = state + std::max(attn_arm + attn_ws, mlp_arm);

    // Blocks run strictly one at a time and each block's temporaries die at its
    // return, so the stack does not accumulate -- one block's peak is the DiT's.
    // The residual `h` carried between blocks is already counted in `state`.
    //
    // FBCache holds two extra full-width tensors when it is on (the previous
    // block-0 residual and the cached rest-of-stack contribution, plus up to
    // three for the Taylor history); it is the caller's business whether that is
    // live, so the fixed term below covers it along with rope tables, the adaLN
    // rows and packing scratch, none of which scale with tokens.
    const std::size_t fbcache_hist = 4 * S * H * E;

    // VDN hybrid attention (h3_vdn.hpp) adds its own transients on top of the
    // attention arm. The term is the PEAK over the branch's phases, not their
    // sum: each phase drops its tensors before the next allocates (h3_vdn.cpp
    // frees at the points named here), so only one phase's live set exists at
    // a time. With T = S*inner (one token-major head tensor):
    //   window softmax:  q/k/v INT8 + v FP8 (3 T bytes) + the v transpose
    //                    scratch and the output (2 T*E); the kernel reads
    //                    [S,H,d] in place and the gate is applied in place.
    //   features:        gated softmax (1 T*E) + k, k*sqrt(beta), v-spatial,
    //                    v*beta (4 T*E) = 5 T*E; the later stages hold at most
    //                    q_f + readout + gate_pre + out + gated softmax = 5.
    //   state banks:     fp32 [F,H,d,d]; four live at the peak (A,B,inv,trans
    //                    -> B,inv,trans,inj -> trans,inj,prefix,suffix), when
    //                    only q_f + the gated softmax (2 T*E) are live.
    // Under-declaring is the trap the note above describes (the arena's budget
    // rung harvests for every allocation; measured 2026-09-05, 282 s vs ~215 s
    // at 5 s). Over-declaring is the other: the eager path's figure (8 T*E + 6
    // banks, summed) pushed a 15 s clip from RESIDENT to STREAM and paid the
    // branch's speed win back in weight traffic.
    std::size_t vdn_extra = 0;
    if (vdn) {
        const std::size_t Hh = static_cast<std::size_t>(num_heads);
        const std::size_t d  = static_cast<std::size_t>(head_dim);
        const std::size_t T  = S * I;
        const std::size_t bank = static_cast<std::size_t>(std::max<std::int64_t>(frames, 0)) * Hh * d * d * 4;
        vdn_extra = std::max({2 * T * E + 3 * T, 5 * T * E, 2 * T * E + 4 * bank});
    }
    return block_peak + fbcache_hist + vdn_extra + (256ull << 20);
}

MinimaxH3Config MinimaxH3DiTImpl::config_from_file(const WeightSource& f) {
    MinimaxH3Config c;
    auto dim = [&](const std::string& k, int axis) -> int64_t {
        auto e = f.get(k);
        if (!e) throw std::runtime_error("minimax-h3: checkpoint missing '" + k + "'");
        return static_cast<int64_t>(e->shape.at(static_cast<std::size_t>(axis)));
    };
    // Read the shapes rather than trusting defaults — the pruned/curve form
    // differs from the reference in time_embed_dim, and a silent mismatch there
    // produces a model that loads and generates noise.
    c.hidden   = dim("condition_proj.weight", 0);
    c.text_dim = dim("condition_proj.weight", 1);
    // OUT-dims are stored plainly in every format, so this needs no correction.
    c.inner_from_qkv = dim("blocks.0.attn.qkv_proj.weight", 0) / 3;
    c.num_heads      = static_cast<int>(c.inner_from_qkv / c.head_dim);

    // IN-dims are NOT format-independent. NVFP4 packs two 4-bit values per byte
    // and stores [out, in/2], so the in-dim reads HALF the real width and has to
    // be doubled. INT8 (and bf16) store [out, in] unpacked, where that same
    // doubling silently yields twice the true ffn -- which is not a load error:
    // the model builds, and H3MLPImpl::forward then narrows fc1's output at
    // 2*ffn into a tensor only 2*ffn wide and dies with
    // "start (28672) + length (28672) exceeds dimension size (28672)".
    //
    // Key off the STORED DTYPE rather than the filename or a config flag: the
    // dtype is the thing that actually determines the layout.
    const auto fc2 = f.get("blocks.0.mlp.fc2.weight");
    if (!fc2) throw std::runtime_error("minimax-h3: checkpoint missing "
                                       "'blocks.0.mlp.fc2.weight'");
    // U8 = NVFP4 nibbles. I8 WITH a weight_s_rel sibling = W4A8 nibbles (the
    // asym_w4a8_int8 export carries no dtype distinction from plain int8 --
    // the grouped-scale tensor is its signature). Plain I8/BF16 stay unpacked.
    const bool packed_in = (fc2->dtype == "U8")
        || (fc2->dtype == "I8"
            && f.get("blocks.0.mlp.fc2.weight_s_rel").has_value());
    c.ffn            = dim("blocks.0.mlp.fc2.weight", 1) * (packed_in ? 2 : 1);
    c.time_embed_dim = dim("adaln_t_table", 1);
    c.adaln_grid     = dim("adaln_t_table", 0);
    c.rope_inv_len   = dim("rope.inv_freq", 0);
    c.audio_dim      = dim("final_layer.audio_out.weight", 0);

    int layers = 0, refiners = 0;
    for (const auto& k : f.keys()) {
        if (k.rfind("blocks.", 0) == 0) {
            const auto rest = k.substr(7);
            const auto dot = rest.find('.');
            if (dot != std::string::npos)
                layers = std::max(layers, std::stoi(rest.substr(0, dot)) + 1);
        } else if (k.rfind("token_refiner.blocks.", 0) == 0) {
            const auto rest = k.substr(21);
            const auto dot = rest.find('.');
            if (dot != std::string::npos)
                refiners = std::max(refiners, std::stoi(rest.substr(0, dot)) + 1);
        }
    }
    c.num_layers     = layers;
    c.refiner_layers = refiners;
    return c;
}

void MinimaxH3DiTImpl::load(const WeightSource& f, const std::filesystem::path& path,
                            torch::Device device, c10::ScalarType dtype) {
    torch::NoGradGuard ng;
    // WEIGHTS, not Transient (section 0.1).
    //
    // This loader builds its device tensors with per-tensor .to(device) rather
    // than through allocate_storage_on -- the checkpoint is deliberately mixed
    // precision with NVFP4-packed triples, so a uniform walk cannot reproduce
    // it. That is a fair reason to have its own loop and NO reason to inherit
    // the enclosing stage's lifetime, which is what was happening: 12 GiB of
    // DiT weights were tagged Transient, so they were served from a ~384 MiB
    // lane band, missed, and fell through to the stock allocator on a card
    // where the arena holds 30 GiB. The stage then OOM'd against 336 MiB of
    // driver memory with gigabytes free INSIDE the arena.
    //
    // Lifetime is a property of the ALLOCATION, not of the scope that happens
    // to enclose it. The TENANT half is opened by the caller, which is the only
    // side that knows the checkpoint label the residency row is keyed by.
    fb::LifetimeScope _fb_weights(fb::Lifetime::Weights);
    int loaded = 0, missing = 0, quantised = 0;

    // Remembered so load_block() can place a streamed block exactly where the
    // resident ones went. The streaming source is the caller's file, which it
    // pins for this module's lifetime.
    device_ = device;
    dtype_  = dtype;
    if (cfg_.stream_blocks) stream_path_ = path;

    // CONTIGUOUS SLOT for the whole resident DiT. Without it the 900+ per-tensor
    // .to(device) loads below each take an independent Band::alloc that
    // reuses+splits freed blocks, scattering ~12 GiB across the middle band as
    // holes too small for the dit_sample activation -> OOM on the DiT's own card
    // (fragmentation, run233). One slot makes every load bump within a single
    // span, so the weights are contiguous and the free remainder is one run the
    // activation fits in. Streamed blocks have no fixed home -> skipped.
    const std::size_t _dit_slot_bytes =
        cfg_.stream_blocks ? 0 : f.sum_bytes_with_prefix("");
    WeightFillGuard _dit_fill = begin_weight_fill(
        device, weight_fill_key(fb::WeightTenantScope::current()),
        _dit_slot_bytes);

    // LOAD AT THE STORED PRECISION unless a caller insists otherwise.
    //
    // This checkpoint is deliberately MIXED and the mix is load-bearing: the
    // patch projections and output heads are fp32 (they read and write latents
    // directly), the adaLN tables are f16, and the transformer is bf16. Forcing
    // one dtype everywhere is not a rounding choice — it makes at::linear throw
    // on the first mismatched pair, and the version that silently "works" is the
    // one where a bias kept libtorch's default fp32 while its weight became
    // bf16.
    // H2D ACCOUNTING for this walk. This family's loader is bespoke -- it does
    // not go through load_module_from_weights and its copies are plain ATen
    // `.to(device)`, so it appears in NEITHER the per-component load line nor
    // the PinnedStagingRing census. H3 was consequently the one engine whose
    // link utilisation nothing measured. Counting the bytes and the wall clock
    // here costs nothing and makes it comparable with every other family.
    // TIMED INSIDE THE COPY, not around the whole walk. The first cut wrapped
    // the entire load and divided this path's bytes by that -- but the 200
    // NVFP4 layers are the checkpoint's bulk and they do NOT come through here
    // (they take the quantised branch below), so the denominator carried ~12 GiB
    // of somebody else's work and the result read 1.00 GB/s for a path that had
    // barely been measured at all.
    std::size_t h2d_bytes = 0, h2d_converted = 0;
    double h2d_ms = 0.0, cvt_ms = 0.0;
    auto put = [&](torch::Tensor dst, const std::string& key,
                   std::optional<c10::ScalarType> dt = std::nullopt) {
        auto e = f.get(key);
        if (!e) { ++missing; return; }
        auto t = f.materialize(key);
        // A dtype change here is a HOST-side conversion whose result is
        // pageable, so it both doubles the host work and drops the copy off the
        // DMA fast path. Counted separately: if this number is large the fix is
        // to store the master at the dtype the module wants, not to chase the
        // link.
        if (dt && t.scalar_type() != *dt) {
            const auto c0 = std::chrono::steady_clock::now();
            t = t.to(*dt);
            cvt_ms += std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - c0).count();
            ++h2d_converted;
        }
        h2d_bytes += static_cast<std::size_t>(t.nbytes());
        const auto x0 = std::chrono::steady_clock::now();
        dst.set_data(t.to(device));
        h2d_ms += std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - x0).count();
        ++loaded;
    };

    // A Linear whose weight may be NVFP4-packed. Identical triple to LTX:
    // weight U8 [out, in/2] + weight_scale F8_E4M3 (blocked, as stored) +
    // weight_scale_2 F32 scalar. Handing the block scale over unswizzled would
    // silently produce plausible-but-wrong numbers, so it is passed through
    // exactly as stored — that is the layout the tensor cores read.
    auto put_lin = [&](nn::Linear& l, const std::string& base,
                       std::optional<c10::ScalarType> force = std::nullopt) {
        l->debug_name = base;
        const std::string wk = base + ".weight";
        auto we  = f.get(wk);
        auto se  = f.get(base + ".weight_scale");
        auto se2 = f.get(base + ".weight_scale_2");
        auto srl = f.get(base + ".weight_s_rel");
        if (we && srl && foxburrow::int8cr::has_int8_tensorcores(device)) {
            // W4A8 (asym_w4a8_int8). Distinguished by weight_s_rel -- this
            // format carries NO comfy_quant blob at all (Kijai's experimental
            // exports), so detection is by sibling keys and the group size is
            // recovered from the shapes: K / s_rel_groups. ConvRot group stays
            // the format default (256); there is no metadata to say otherwise.
            auto qd   = f.materialize(wk).to(device);                       // I8 [N, K/2]
            auto srel = f.materialize(base + ".weight_s_rel").to(device);   // fp8 e4m3
            auto sch  = f.materialize(base + ".weight_s_channel")
                            .to(torch::kFloat32).to(device);
            torch::Tensor cb;
            if (f.get(base + ".weight_codebook"))
                cb = f.materialize(base + ".weight_codebook")
                         .to(torch::kFloat32).to(device);
            const int64_t gs = (qd.size(1) * 2) / srel.size(1);
            l->use_w4a8(std::move(qd), std::move(srel), std::move(sch),
                        std::move(cb), gs, foxburrow::int8cr::kGroupSize);
            l->weight.set_data(at::empty({0},
                at::TensorOptions().device(device).dtype(dtype)));
            ++quantised;
        } else if (we && se && se2 && we->dtype == "U8"
            && foxburrow::nvfp4::has_nvfp4_tensorcores(device)) {
            auto packed = f.materialize(wk).to(device);
            auto g2     = f.materialize(base + ".weight_scale_2").to(torch::kFloat32).to(device);
            // NATIVE W4A4 -- the same kernel load_block() uses for the streamed
            // path, so resident and streamed now run identical arithmetic.
            //
            // This was WEIGHT-ONLY (W4A16) on the theory that W4A4 quantises the
            // activation to 16 levels while an at-output LoRA adds its delta on
            // full-precision x, leaving the base's quantisation error
            // uncompensated. The artifact that justified it turned out to be
            // res_multistep overshooting H3's shift-12 ladder into the VAE's
            // clamp -- nothing to do with activation precision -- but the switch
            // was never revisited.
            //
            // It is expensive. Above ~64 tokens the weight-only path dequantises
            // the packed weights to bf16 and calls cuBLAS, so a resident DiT
            // re-expanded all 12 GiB EVERY STEP. That is why resident measured
            // 86 s against streamed 49 s for the same 768x768 20-step job: the
            // streamed path was quietly on the native kernel, and its ~10 GiB of
            // per-step PCIe traffic is cheaper than a per-step dequant. The
            // "resident vs streamed" comparison was never about residency.
            //
            // The block scale goes in AS STORED (swizzled) -- that is the layout
            // the tensor cores read, and unswizzling is only for the weight-only
            // path's plain [N, K/16] indexing.
            l->use_nvfp4(std::move(packed),
                         f.materialize(base + ".weight_scale").to(device),
                         std::move(g2));
            l->weight.set_data(at::empty({0},
                at::TensorOptions().device(device).dtype(dtype)));
            ++quantised;
        } else if (we && se && we->dtype == "I8"
                   && foxburrow::int8cr::has_int8_tensorcores(device)) {
            // INT8 + ConvRot. Distinguished from NVFP4 by dtype and by the ABSENCE
            // of weight_scale_2: NVFP4 is two-level (per-block fp8 + per-tensor
            // fp32), int8_tensorwise is one F32 per output channel.
            //
            // The rotation group comes from the layer's comfy_quant blob rather
            // than a constant, because it is per-layer metadata and a wrong group
            // does not fail -- it silently mixes the wrong channels together.
            const int64_t gs = convrot_group_of(f, base);
            auto packed = f.materialize(wk).to(device);
            auto sc     = f.materialize(base + ".weight_scale")
                              .to(torch::kFloat32).to(device);
            l->use_int8_convrot(std::move(packed), std::move(sc), gs);
            l->weight.set_data(at::empty({0},
                at::TensorOptions().device(device).dtype(dtype)));
            ++quantised;
        } else if (we && se && we->dtype == "F8_E4M3") {
            // FP8 E4M3 + ONE per-tensor F32 scale, comfy_quant
            // {"format":"float8_e4m3fn"} -- no rotation, unlike the int8 form.
            //
            // Distinguished from NVFP4 by dtype AND by the absence of
            // weight_scale_2, so it cannot be reached by the branch above: NVFP4
            // stores U8 nibble pairs with a BLOCKED e4m3 scale, this stores real
            // e4m3 values with a scalar scale.
            //
            // A bf16-sourced build is MIXED per block -- mlp.fc1/fc2 are NVFP4
            // while attn.qkv_proj beside them is FP8, and blocks 0-1/47-49 stay
            // bf16. Without this branch the 135 FP8 tensors fall through to the
            // plain loader, which reinterprets E4M3 bytes as bf16 and yields
            // noise rather than a load error.
            auto packed8 = f.materialize(wk).to(device);
            const float sc8 = f.materialize(base + ".weight_scale")
                                  .to(torch::kFloat32).item<float>();
            l->weight_fp8        = std::move(packed8);
            l->weight_scale      = torch::full({1}, sc8,
                at::TensorOptions().device(device).dtype(torch::kFloat32));
            l->weight_scale_host = sc8;
            // Dynamic (device-side) activation scale: the calibration pass that
            // would otherwise establish it never runs for a pre-quantised weight.
            l->use_prequantized_fp8();
            l->weight.set_data(at::empty({0},
                at::TensorOptions().device(device).dtype(dtype)));
            ++quantised;
        } else if (we) {
            if (we->dtype == "U8")   // same guard as the streamed loader's put_one
                throw std::runtime_error("minimax-h3: " + wk + " is NVFP4-packed and this card has no "
                                         "fp4 tensor cores; loading it as bf16 would render noise");
            put(l->weight, wk, force);
        } else {
            ++missing;
        }
        // THE BIAS MUST FOLLOW THE WEIGHT. It was loading at
        // l->bias.scalar_type() -- the dtype of the freshly-constructed empty
        // tensor, i.e. libtorch's fp32 default -- so every bf16 layer got an
        // fp32 bias and at::linear threw on the first one it reached.
        if (l->bias.defined()) {
            if (f.get(base + ".bias"))
                put(l->bias, base + ".bias",
                    force ? force : std::optional<c10::ScalarType>(l->weight.scalar_type()));
        }
    };

    // ---- embedders. video/audio patch projections and the output heads are
    // the checkpoint's fp32 island; they decode straight to/from latents.
    put_lin(video_patch_proj, "video_patch_proj");
    put_lin(audio_patch_proj, "audio_patch_proj");
    put_lin(condition_proj,   "condition_proj");
    put(adaln_t_table, "adaln_t_table", torch::kFloat32);
    put(rope_inv_freq, "rope.inv_freq", torch::kFloat32);

    // ---- token refiner (BF16 throughout; not part of the quantised 200)
    for (int i = 0; i < cfg_.refiner_layers; ++i) {
        const std::string p = "token_refiner.blocks." + std::to_string(i) + ".";
        auto& b = refiner_[static_cast<std::size_t>(i)];
        put_lin(b->attn->qkv_proj, p + "attn.qkv_proj");
        put_lin(b->attn->out_proj, p + "attn.out_proj");
        put(b->attn->q_norm_w, p + "attn.q_norm.weight", dtype);
        put(b->attn->k_norm_w, p + "attn.k_norm.weight", dtype);
        put_lin(b->mlp->fc1, p + "mlp.fc1");
        put_lin(b->mlp->fc2, p + "mlp.fc2");
        put(b->norm1_w, p + "norm1.weight", dtype);
        put(b->norm2_w, p + "norm2.weight", dtype);
    }
    put(refiner_final_norm_w, "token_refiner.final_norm.weight", dtype);

    // ---- 50 DiT blocks
    for (int i = 0; i < cfg_.num_layers; ++i) {
        const std::string p = "blocks." + std::to_string(i) + ".";
        auto& b = blocks_[static_cast<std::size_t>(i)];
        // The four quantised linears ARE the checkpoint's bulk (12.5 GiB packed
        // NVFP4, 21 GiB int8). When streaming they are left uninstalled here and
        // pulled in per block by the forward; the rest of the block is small and
        // stays resident.
        if (!cfg_.stream_blocks) {
            put_lin(b->attn->qkv_proj, p + "attn.qkv_proj");
            put_lin(b->attn->out_proj, p + "attn.out_proj");
            put_lin(b->mlp->fc1, p + "mlp.fc1");
            put_lin(b->mlp->fc2, p + "mlp.fc2");
        }
        put(b->attn->q_norm_w, p + "attn.q_norm.weight", dtype);
        put(b->attn->k_norm_w, p + "attn.k_norm.weight", dtype);
        put(b->norm1_w, p + "norm1.weight", dtype);
        put(b->norm2_w, p + "norm2.weight", dtype);
        // adaLN stays at its stored precision (F16 here) — it is tiny and its
        // error is multiplicative across every block and step.
        // Stored f16, but its INPUT is the fp32 curve table, so upcast once here
        // rather than casting on every block of every step.
        put_lin(b->adaln_proj->linear, p + "adaln_proj.linear", torch::kFloat32);
    }

    // ---- final layer
    put(final_norm_w, "final_layer.norm.weight", dtype);
    put_lin(final_adaln->linear, "final_layer.adaln_proj.linear", torch::kFloat32);
    put_lin(video_out, "final_layer.video_out");
    put_lin(audio_out, "final_layer.audio_out");

    // The copies above are synchronous per tensor (plain `.to(device)`), so
    // each interval measured really is that tensor's transfer -- no stream sync
    // is needed to make this honest.
    const double h2d_mib = h2d_bytes / (1024.0 * 1024.0);
    const double h2d_gbps = h2d_ms > 0.0
        ? (h2d_mib * 1048576.0 / 1e9) / (h2d_ms / 1000.0) : 0.0;
    const double h2d_ceil = device.is_cuda()
        ? PcieTopology::instance().leaf_achievable_bpms(device.index()) * 1000.0 / 1e9
        : 0.0;
    spdlog::info("[minimax-h3] loaded {} tensors ({} NVFP4 layers, {} missing) "
                 "onto {} — {} blocks, hidden {}, ffn {} | H2D {:.1f} MiB in "
                 "{:.0f} ms = {:.2f} GB/s{}{}",
                 loaded, quantised, missing, device.str(), cfg_.num_layers,
                 cfg_.hidden, cfg_.ffn, h2d_mib, h2d_ms, h2d_gbps,
                 h2d_ceil > 0.0 ? fmt::format(" [{:.0f}% of {:.2f} link]",
                                              100.0 * h2d_gbps / h2d_ceil, h2d_ceil)
                                : std::string{},
                 h2d_converted ? fmt::format(", {} host-converted costing {:.0f} ms",
                                             h2d_converted, cvt_ms)
                               : std::string{});
    if (missing > 0)
        throw std::runtime_error("minimax-h3: " + std::to_string(missing) +
                                 " tensors missing from the checkpoint");
}

MinimaxH3Pack MinimaxH3Pack::build(const MinimaxH3Config& cfg,
                                   const torch::Tensor& text_tags, int64_t text_len,
                                   int64_t lat_t, int64_t lat_h, int64_t lat_w,
                                   int64_t audio_t,
                                   const std::vector<int64_t>& keyframe_frames,
                                   int64_t frame_count, torch::Device device) {
    MinimaxH3Pack p;
    auto [frame, w_axis] = frame_grid(lat_h, lat_w, cfg.patch_h, cfg.patch_w);
    const int64_t frame_rows = frame.size(0);
    const double w_low  = w_axis[0].item<double>();
    const double w_high = w_axis[w_axis.size(0) - 1].item<double>();

    std::vector<torch::Tensor> pos;
    std::vector<int64_t> tags, tcls;
    auto add_rows = [&](int64_t tag, int64_t tc, int64_t n) {
        tags.insert(tags.end(), static_cast<std::size_t>(n), tag);
        tcls.insert(tcls.end(), static_cast<std::size_t>(n), tc);
    };

    // --- text ---
    auto g = torch::zeros({text_len, 3}, torch::TensorOptions().dtype(torch::kFloat64));
    g.index_put_({torch::indexing::Slice(), 0},
                 torch::arange(text_len, torch::TensorOptions().dtype(torch::kFloat64)));
    pos.push_back(g);
    // Text rows run the VIDEO timestep but carry per-token modality tags: a
    // vision block's pad rows are tagged video, everything else text.
    add_rows(kTagText, kTVideo, text_len);
    if (text_tags.defined() && text_tags.numel() == text_len) {
        auto host = text_tags.to(torch::kCPU).contiguous().to(torch::kLong);
        const auto* t = host.data_ptr<int64_t>();
        for (int64_t i = 0; i < text_len; ++i)
            tags[static_cast<std::size_t>(i)] = (t[i] == 0) ? kTagVideo : kTagText;
    }
    p.text_len = text_len;

    // --- fl2va keyframe conditioning rows ---
    // The first frame anchors at t = text_len; the last anchors at the END of
    // the video span minus one rescale step, so the model reads it as temporally
    // coincident with the final latent frame rather than as one frame past it.
    auto spans = video_t_spans(lat_t);
    double span_sum = 0.0;
    for (double s : spans) span_sum += s;
    for (int64_t pixel_index : keyframe_frames) {
        double cond_t;
        if (pixel_index == 0) {
            cond_t = static_cast<double>(text_len);
        } else if (frame_count > 0 && pixel_index == frame_count - 1) {
            cond_t = static_cast<double>(text_len) + span_sum - kFrameRescale;
        } else {
            throw std::runtime_error(
                "minimax-h3: only the first and last frame can anchor a keyframe "
                "(asked for pixel index " + std::to_string(pixel_index) + " of " +
                std::to_string(frame_count) + ")");
        }
        auto kg = torch::empty({frame_rows, 3}, torch::TensorOptions().dtype(torch::kFloat64));
        kg.index_put_({torch::indexing::Slice(), 0}, cond_t);
        kg.index_put_({torch::indexing::Slice(), torch::indexing::Slice(1, 3)}, frame);
        pos.push_back(kg);
        add_rows(kTagVideo, kTVisualCond, frame_rows);
        p.cond_rows += frame_rows;
    }
    p.has_visual_cond = !keyframe_frames.empty();

    const double cursor = static_cast<double>(text_len);

    // --- target audio, then target video: always the last two segments ---
    p.audio_start = text_len + p.cond_rows;
    pos.push_back(audio_grid(cursor, audio_t, w_low, w_high));
    add_rows(kTagAudio, kTAudio, audio_t * 2);
    p.audio_rows = audio_t * 2;

    p.video_start = p.audio_start + p.audio_rows;
    pos.push_back(video_grid(lat_t, frame, cursor));
    p.video_rows = lat_t * frame_rows;
    add_rows(kTagVideo, kTVideo, p.video_rows);

    // Contiguous runs of uniform (t_class, tag). The text span is the only one
    // that can split, and only where a vision block's pad tokens change the tag.
    for (std::size_t i = 0; i < tags.size();) {
        std::size_t j = i + 1;
        while (j < tags.size() && tags[j] == tags[i] && tcls[j] == tcls[i]) ++j;
        p.segments.push_back({static_cast<int64_t>(i), static_cast<int64_t>(j),
                              tcls[i], tags[i]});
        i = j;
    }

    p.total   = p.text_len + p.cond_rows + p.audio_rows + p.video_rows;
    p.lat_t   = lat_t;
    p.lat_h   = lat_h;
    p.lat_w   = lat_w;
    p.audio_t = audio_t;
    p.position_ids = torch::cat(pos);   // stays on the host; rope moves it once
    const auto lo = torch::TensorOptions().dtype(torch::kLong);
    p.mod_tag = torch::tensor(tags, lo).to(device);
    p.t_class = torch::tensor(tcls, lo).to(device);
    return p;
}

// ---------------------------------------------------------------------------
torch::Tensor minimax_h3_patchify_video(const torch::Tensor& latent,
                                        const MinimaxH3Config& cfg) {
    const int64_t b = latent.size(0), c = latent.size(1);
    const int64_t pt = cfg.patch_t, ph = cfg.patch_h, pw = cfg.patch_w;
    const int64_t t = latent.size(2) / pt, h = latent.size(3) / ph, w = latent.size(4) / pw;
    auto x = latent.reshape({b, c, t, pt, h, ph, w, pw});
    x = x.permute({0, 2, 4, 6, 1, 3, 5, 7});          // nctrhpwq -> nthwcrpq
    return x.reshape({b * t * h * w, c * pt * ph * pw});
}

torch::Tensor minimax_h3_unpatchify_video(const torch::Tensor& rows,
                                          int64_t t, int64_t h, int64_t w,
                                          const MinimaxH3Config& cfg) {
    const int64_t c = cfg.latents_dim;
    const int64_t pt = cfg.patch_t, ph = cfg.patch_h, pw = cfg.patch_w;
    auto x = rows.reshape({-1, t, h, w, c, pt, ph, pw});
    x = x.permute({0, 4, 1, 5, 2, 6, 3, 7});          // nthwcrpq -> nctrhpwq
    return x.reshape({-1, c, t * pt, h * ph, w * pw});
}

torch::Tensor minimax_h3_pack_audio(const torch::Tensor& latent) {
    // [1, C, ch, T] -> [ch*T, C], channel-major (ch0 t0..T-1, then ch1).
    const int64_t c = latent.size(1), ch = latent.size(2), t = latent.size(3);
    return latent[0].permute({1, 2, 0}).reshape({ch * t, c});
}

torch::Tensor minimax_h3_unpack_audio(const torch::Tensor& rows) {
    constexpr int64_t ch = MinimaxH3Geom::kAudioChannels;
    const int64_t t = rows.size(0) / ch;
    return rows.reshape({ch, t, rows.size(-1)}).permute({2, 0, 1}).unsqueeze(0);
}

// ---------------------------------------------------------------------------
std::pair<torch::Tensor, torch::Tensor>
MinimaxH3DiTImpl::forward(const torch::Tensor& video_latent,
                          const torch::Tensor& audio_latent,
                          const torch::Tensor& cond_rows,
                          const torch::Tensor& text_states,
                          const MinimaxH3Pack& pack,
                          const std::vector<torch::Tensor>& rope,
                          double sigma_v, double shift_v, double shift_a) {
    const auto device = video_latent.device();
    const auto dtype  = text_states.scalar_type();

    // ---- timesteps -------------------------------------------------------
    // The sampler hands over the VIDEO sigma; audio's own schedule is derived
    // in closed form. Both conditioning classes pin near t=1 so their rows are
    // read as clean rather than denoised.
    const double t_v = 1.0 - sigma_v;
    const double sig_a = time_shift_sigma(sigma_v, shift_v, shift_a);
    const double t_a = 1.0 - sig_a;

    // CARRIED AUDIO. The sampler holds the audio stream scaled onto the VIDEO
    // schedule, so the pack integrates as one ordinary single-schedule flow
    // latent. Undo that scale here, before anything reads it: the network only
    // ever sees the stream's own latent.
    //
    // This replaced the previous formulation, where the network returned the
    // audio velocity pre-multiplied by d(sigma_a)/d(sigma_v) and the sampler
    // integrated the audio directly. The two are identical in exact arithmetic
    // -- (1 + (scale-1)*sigma_a) == (4 - 3*sigma_v) * d(sigma_a)/d(sigma_v) for
    // shifts 12/3 -- but the slope form is badly conditioned at LOW STEP COUNTS,
    // where the slope changes sharply across a single Euler step. That is the
    // audio breakage a turbo/step-distilled LoRA runs straight into at 4-8
    // steps, and because the streams share one attention pack, a diverging audio
    // stream takes the video with it.
    // CARRIED AUDIO -- ComfyUI bdcb886 (kijai, 2026-08-06), "Fix sampler issues
    // for audio with minimax". That commit DELETED time_shift_slope and moved to
    // ModelSamplingAV: the sampler holds the audio stream scaled onto the VIDEO
    // schedule, so the pack integrates as one ordinary single-schedule flow
    // latent. Undo the scale here, before anything reads it -- the network only
    // ever sees the stream's own latent.
    //
    // TESTED BOTH WAYS, repeatedly, at 4 and 8 steps: this and larryvrh's
    // own-clock turbo sampler produce no visible difference. They are the same
    // ODE under a reparameterisation, and at these step counts the discretisation
    // gap is not what is wrong. Do not spend another cycle flipping this.
    const double a_scale = shift_v / shift_a;
    auto audio_in = (a_scale != 1.0 && sigma_v > 0.0)
        ? audio_latent * (sig_a / sigma_v)
        : audio_latent;
    double t_by_class[4] = {
        t_v, t_a,
        std::max(t_v, MinimaxH3Geom::kVisualCondTimestep),
        std::max(t_a, MinimaxH3Geom::kAudioCondTimestep),
    };
    // Only the classes actually present get a row, and they are SORTED: the row
    // index is the position in the sorted distinct set, exactly as the reference
    // builds it. Two classes that coincide numerically share one row, which is
    // what makes t=1 conditioning free when the sampler is already there.
    const bool present[4] = {true, true, pack.has_visual_cond, pack.has_audio_cond};
    std::vector<double> unique_t;
    for (int i = 0; i < 4; ++i)
        if (present[i]) unique_t.push_back(t_by_class[i]);
    std::sort(unique_t.begin(), unique_t.end());
    unique_t.erase(std::unique(unique_t.begin(), unique_t.end()), unique_t.end());
    std::vector<int64_t> row_of(4, 0);
    for (int i = 0; i < 4; ++i) {
        if (!present[i]) continue;
        row_of[static_cast<std::size_t>(i)] = static_cast<int64_t>(
            std::lower_bound(unique_t.begin(), unique_t.end(), t_by_class[i]) -
            unique_t.begin());
    }
    const int64_t n_t = static_cast<int64_t>(unique_t.size());

    auto t_vals = torch::tensor(unique_t,
                                torch::TensorOptions().dtype(torch::kFloat32)).to(device);
    auto t_emb = t_embed(t_vals);                       // [M, t_dim]

    // CURVE-MODE adaLN LoRA input: silu(t_emb) in the ORIGINAL 2688-dim space,
    // one row per timestep row, linearly interpolated out of the shipped grid.
    // Only built when an adaLN LoRA is actually attached — it is pure overhead
    // otherwise, and the grid is not loaded at all in that case.
    torch::Tensor silu_temb;
    if (adaln_curve_grid_.defined() && adaln_curve_grid_.numel() > 0) {
        const int64_t n = adaln_curve_grid_.size(0);
        std::vector<torch::Tensor> rows;
        rows.reserve(unique_t.size());
        for (double t : unique_t) {
            const double pos = std::min(std::max(t, 0.0), 1.0) * static_cast<double>(n - 1);
            int64_t i0 = static_cast<int64_t>(std::floor(pos));
            if (i0 > n - 2) i0 = n - 2;
            const double frac = pos - static_cast<double>(i0);
            auto lo = adaln_curve_grid_[i0].to(torch::kFloat32);
            auto hi = adaln_curve_grid_[i0 + 1].to(torch::kFloat32);
            rows.push_back(lo + (hi - lo) * frac);
        }
        silu_temb = torch::stack(rows).to(device);      // [M, 2688]
    }

    // Per-SEGMENT modulation row. The adaLN output is laid out
    // [timestep_row * modalities + modality], and every row of a segment shares
    // both — so one index per run, resolved on the host, replaces a per-token
    // gather of six [S, hidden] tensors per block.
    std::vector<std::array<int64_t, 3>> segs;
    segs.reserve(pack.segments.size());
    for (const auto& sg : pack.segments)
        segs.push_back({sg[0], sg[1],
                        row_of[static_cast<std::size_t>(sg[2])] * 3 + sg[3]});

    // ---- embed -----------------------------------------------------------
    auto video_rows = minimax_h3_patchify_video(video_latent.to(torch::kFloat32), cfg_);
    auto audio_rows = minimax_h3_pack_audio(audio_in.to(torch::kFloat32));
    auto all_video_rows = cond_rows.defined() && cond_rows.numel() > 0
        ? torch::cat({cond_rows.to(torch::kFloat32), video_rows}, 0)
        : video_rows;

    auto video_embed = video_patch_proj->forward(all_video_rows).to(dtype);
    auto audio_embed = audio_patch_proj->forward(audio_rows).to(dtype);

    auto h = torch::empty({pack.total, cfg_.hidden},
                          torch::TensorOptions().dtype(dtype).device(device));
    using torch::indexing::Slice;
    h.index_put_({Slice(0, pack.text_len)}, text_states);
    if (pack.cond_rows > 0)
        h.index_put_({Slice(pack.text_len, pack.text_len + pack.cond_rows)},
                     video_embed.narrow(0, 0, pack.cond_rows));
    h.index_put_({Slice(pack.audio_start, pack.audio_start + pack.audio_rows)}, audio_embed);
    h.index_put_({Slice(pack.video_start, pack.video_start + pack.video_rows)},
                 video_embed.narrow(0, pack.cond_rows, pack.video_rows));

    // ---- blocks ----------------------------------------------------------
    if (!streaming()) {
        // First-Block-Cache: run block 0, then use its residual to decide whether
        // the other 49 will change enough to be worth computing. H3's shift-12
        // ladder is extremely top-heavy, so the flat early region skips itself.
        //
        // The streamed loop below has its own skip variant: it keeps the
        // prefetch/wait pairing (one event per block) and omits only the
        // forwards, since jumping the walk entirely would strand the
        // prefetcher's queued events.
        auto* fb = foxburrow::current_fbcache();
        auto* pf0 = foxburrow::current_h3_attn_profile();
        const int64_t n_blocks = static_cast<int64_t>(blocks_.size());
        if (fb && fb->active && n_blocks > 1) {
            auto in0 = h;
            foxburrow::throw_if_cancelled();
            if (pf0) pf0->block = 0;
            h = blocks_[0]->forward(h, t_emb, segs, rope, silu_temb);
            auto first_residual = h - in0;
            auto after0 = h;
            if (fb->decide_skip(first_residual)) {
                h = after0 + fb->cur().forecast(fb->step, fb->taylor_order);
            } else {
                for (int64_t i = 1; i < n_blocks; ++i) {
                    foxburrow::throw_if_cancelled();
                    if (pf0) pf0->block = static_cast<int>(i);
                    h = blocks_[static_cast<std::size_t>(i)]
                            ->forward(h, t_emb, segs, rope, silu_temb);
                }
                fb->cur().push_computed(h - after0, fb->step);
            }
        } else {
            auto* pf = foxburrow::current_h3_attn_profile();
            int bi = 0;
            for (auto& b : blocks_) {
                foxburrow::throw_if_cancelled();   // ~95 ms granularity — see below
                if (pf) pf->block = bi;
                h = b->forward(h, t_emb, segs, rope, silu_temb);
                ++bi;
            }
        }
    } else {
        // Block streaming. Each block's four linears land on a dedicated copy
        // stream while the compute stream runs the previous block, so the PCIe
        // transfer hides behind arithmetic instead of serialising with it.
        const int N = cfg_.num_layers;
        if (!prefetch_) {
            prefetch_ = std::make_shared<BlockPrefetcher>(device_, dtype_);
            if (stream_host_) prefetch_->configure_host(stream_host_.get(), /*mapper=*/{});
            else              prefetch_->configure(stream_path_, /*mapper=*/{});
            // SIZE THE LOOKAHEAD FROM A REAL BLOCK, once per pipeline. Load
            // block 0 synchronously and ask it how big it is: vram_bytes()
            // measures the DEVICE tensors actually loaded, so a packed
            // NVFP4/W4A8 block reports its packed streamed bytes. Sizing from
            // an UNLOADED block measured full-shape dense weights that the
            // loader replaces -- 734 MiB against a real ~205 MiB -- and even a
            // LOADED block used to over-report ~7x (the dense host-side
            // `weight` placeholders the quantised paths never empty; see
            // vram_bytes), which fed the depth scan a footprint that made
            // lookahead=6 read as GiBs it never was.
            //
            // The schedule below still prefetches from j=0, so block 0 is loaded
            // once more and the one-event-per-block invariant that
            // wait_for_next() relies on is untouched. That costs a single extra
            // ~205 MiB transfer for the LIFE of the pipeline, not per step.
            load_block(0);
            prefetch_->configure_lookahead(blocks_[0]->vram_bytes(), cfg_.prefetch_depth);
        }
        prefetch_->reset();
        const int D = std::min(prefetch_->lookahead(), N);

        // STREAMED First-Block-Cache. The resident path's skip could not be
        // copied blind: every prefetch_via_loader() is paired with exactly one
        // wait_for_next(), and jumping over blocks 1..N-1 strands those
        // events. With the cache active, only block 0 is scheduled up front;
        // the decision after its forward either schedules the remaining walk
        // (compute step — the pipeline spins up one transfer late, ~50 ms) or
        // schedules nothing and a skip step costs one block of PCIe + math
        // (~0.35 s vs ~7 s at 240f: sampling 148 s -> ~85 s).
        auto* fbs = foxburrow::current_fbcache();
        const bool fb_on = fbs && fbs->active && N > 1;
        torch::Tensor after0;
        bool fb_skipped = false;
        const int up_front = fb_on ? 1 : D;
        for (int j = 0; j < up_front; ++j)
            prefetch_->prefetch_via_loader([this, j] { load_block(j); });

        for (int i = 0; i < N; ++i) {
            // PER-BLOCK cancel poll, not per-step. A step at 1024x1024 is ~14.6 s
            // but a block is ~95 ms, so this is the difference between a cancel
            // landing in a blink and one the user watches for a quarter minute.
            // `h` is the running hidden state and is consistent between blocks,
            // and the whole tensor is discarded on unwind anyway.
            foxburrow::throw_if_cancelled();
            prefetch_->wait_for_next();
            if (fb_on && i == 0) {
                auto in0 = h;
                h = blocks_[0]->forward(h, t_emb, segs, rope, silu_temb);
                after0 = h;
                fb_skipped = fbs->decide_skip(h - in0);
                free_block(0);
                if (fb_skipped) break;   // nothing else scheduled; queue is even
                for (int j = 1; j <= std::min(D, N - 1); ++j)
                    prefetch_->prefetch_via_loader([this, j] { load_block(j); });
                continue;
            }
            h = blocks_[static_cast<std::size_t>(i)]->forward(h, t_emb, segs, rope, silu_temb);
            if (i + D < N) {
                const int nx = i + D;
                prefetch_->prefetch_via_loader([this, nx] { load_block(nx); });
            }
            // Safe despite the forward still running asynchronously: free_block
            // records the compute stream on each storage first, so the allocator
            // defers reuse until those reads retire.
            free_block(i);
        }
        prefetch_->synchronize();
        if (fb_on) {
            if (fb_skipped)
                h = after0 + fbs->cur().forecast(fbs->step, fbs->taylor_order);
            else
                fbs->cur().push_computed(h - after0, fbs->step);
        }
    }

    // ---- final layer -----------------------------------------------------
    // modalities = 1 here, so the row index is the timestep row alone.
    auto m = final_adaln->forward(t_emb, silu_temb);
    auto shift = m[0], scale = m[1];
    const int64_t vrow = row_of[MinimaxH3Pack::kTVideo];
    const int64_t arow = row_of[MinimaxH3Pack::kTAudio];
    (void)n_t;

    // Modulate in fp32, the way the reference does (bf16 norm * fp32 scale
    // promotes, then the head runs in fp32). Rounding scale/shift to bf16 first
    // put ~2^-8 relative error directly on the tensor that becomes the velocity
    // -- harmless over 40 steps, not obviously so on a 4-8 step distilled ladder.
    // Peak memory is unchanged: the fp32 copy existed anyway for the head.
    auto normed = rms_norm_w(h, final_norm_w, cfg_.final_norm_eps);
    auto hv = normed.narrow(0, pack.video_start, pack.video_rows).to(torch::kFloat32)
                    * (1.0 + scale[vrow].to(torch::kFloat32)) + shift[vrow].to(torch::kFloat32);
    auto ha = normed.narrow(0, pack.audio_start, pack.audio_rows).to(torch::kFloat32)
                    * (1.0 + scale[arow].to(torch::kFloat32)) + shift[arow].to(torch::kFloat32);
    auto v = video_out->forward(hv);
    auto a = audio_out->forward(ha);

    auto video_o = minimax_h3_unpatchify_video(v, pack.lat_t,
                                               pack.lat_h / cfg_.patch_h,
                                               pack.lat_w / cfg_.patch_w, cfg_);
    auto audio_o = minimax_h3_unpack_audio(a);

    // Convert the audio velocity back to the CARRIED variable the sampler
    // integrates: d(X_a)/d(sigma_v) where X_a = (1 + (scale-1)*(1-sigma_v)) * x_a.
    //
    //     dX_a/dsigma_v = (1 - scale) * x_a + (1 + (scale-1)*sigma_a) * v_a
    //
    // The network's own velocity is -audio_o, on the audio stream's schedule.
    // Convert back to the CARRIED variable the sampler integrates (bdcb886):
    //   dX_a/dsigma_v = (1 - scale) * x_a + (1 + (scale-1)*sigma_a) * v_a
    // so ONE integration on the video schedule is correct for both streams.
    auto v_audio = -audio_o.to(audio_latent.scalar_type());
    if (a_scale != 1.0) {
        v_audio = (1.0 - a_scale) * audio_in.to(audio_latent.scalar_type())
                + (1.0 + (a_scale - 1.0) * sig_a) * v_audio;
    }
    return { -video_o.to(video_latent.scalar_type()), v_audio };
}

// ---------------------------------------------------------------------------
// LoRA
// ---------------------------------------------------------------------------
namespace {

// Collapse a module path to letters and digits so the naming conventions in the
// wild compare equal. The turbo LoRAs ship PEFT-style
// "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight", which already matches
// our module tree one-for-one, but kohya underscore form has to reduce to the
// same string. Splitting on '_' cannot work: "qkv_proj" and "out_proj" use the
// same separator as the path.
std::string h3_canon(std::string s) {
    for (const char* p : {"model.diffusion_model.", "diffusion_model.", "lora_unet_"}) {
        const std::string pre(p);
        if (s.rfind(pre, 0) == 0) { s = s.substr(pre.size()); break; }
    }
    std::string o;
    o.reserve(s.size());
    for (char c : s)
        if (std::isalnum(static_cast<unsigned char>(c))) o += static_cast<char>(std::tolower(c));
    return o;
}

std::string h3_lora_base(const std::string& k) {
    for (const char* suf : {".lora_A.weight", ".lora_down.weight", ".lora_A.default.weight"}) {
        const std::size_t n = std::strlen(suf);
        if (k.size() > n && k.compare(k.size() - n, n, suf) == 0)
            return k.substr(0, k.size() - n);
    }
    return {};
}

std::optional<std::string> h3_find_up(const WeightSource& f, const std::string& base) {
    for (const char* suf : {".lora_B.weight", ".lora_up.weight", ".lora_B.default.weight"})
        if (f.get(base + suf)) return base + suf;
    return std::nullopt;
}

}  // namespace

MinimaxH3DiTImpl::~MinimaxH3DiTImpl() = default;

// Install one block's four quantised linears. Dispatches on the STORED DTYPE,
// exactly as the bulk loader does, so a streamed block is byte-identical to a
// resident one in either format.
void MinimaxH3DiTImpl::load_block(int i) {
    if (!stream_host_ && stream_path_.empty()) return;
    torch::NoGradGuard ng;
    // A streamed block is still WEIGHTS. Its bytes outlive the allocation that
    // made them -- the block is read by every step until it is freed again --
    // so inheriting the enclosing stage's Transient lifetime would put them in
    // a lane band that resets at the stage boundary.
    fb::LifetimeScope _fb_weights(fb::Lifetime::Weights);
    // MASTER FIRST. Without one, open the file for THIS block and drop it at
    // the end of this function -- the fallback re-reads the file every block
    // and that cost is why a master always exists.
    std::shared_ptr<SafetensorsFile> fallback;
    if (!stream_host_) fallback = SafetensorsFile::open(stream_path_);
    const WeightSource f{stream_host_.get(), fallback.get()};
    const std::string p = "blocks." + std::to_string(i) + ".";
    auto& b = blocks_[static_cast<std::size_t>(i)];

    // THE STREAMING PATH'S OWN LINK METER.
    //
    // This is the H2D that matters for HQ: a checkpoint too large to sit
    // resident re-crosses the bus EVERY step, so on a 38 GiB DiT the whole job
    // is paced by it. Nothing measured it. The copies below are plain ATen
    // `.to(device_)`, so they appear in neither the PinnedStagingRing census nor
    // any per-component load line -- the census recorded literally zero bytes
    // across a full 20-step HQ sample.
    //
    // And the obvious substitute is wrong: dividing streamed bytes by sample
    // wall-clock gives an EFFECTIVE rate (6.75 GB/s on the run that prompted
    // this), not a link rate, because the prefetcher deliberately overlaps
    // these copies with compute. Only timing the copies themselves separates
    // "the link is slow" from "the link is busy while the GPU works".
    const auto blk_t0 = std::chrono::steady_clock::now();
    std::size_t blk_bytes = 0;

    auto put_one = [&](nn::Linear& l, const std::string& base) {
        l->debug_name = base;
        for (const char* sfx : {".weight", ".weight_scale", ".weight_scale_2",
                                ".weight_s_rel", ".weight_s_channel",
                                ".weight_codebook"})
            if (auto e = f.get(base + sfx)) blk_bytes += e->bytes;
        auto we  = f.get(base + ".weight");
        auto se  = f.get(base + ".weight_scale");
        auto se2 = f.get(base + ".weight_scale_2");
        auto srl = f.get(base + ".weight_s_rel");
        if (we && srl && foxburrow::int8cr::has_int8_tensorcores(device_)) {
            // W4A8 -- MUST mirror put_lin's branch (same reasoning as the FP8
            // mirror below: this dispatch is separate and a block streamed
            // through it must land on the same arithmetic).
            auto qd   = f.materialize(base + ".weight").to(device_);
            auto srel = f.materialize(base + ".weight_s_rel").to(device_);
            auto sch  = f.materialize(base + ".weight_s_channel")
                            .to(torch::kFloat32).to(device_);
            torch::Tensor cb;
            if (f.get(base + ".weight_codebook"))
                cb = f.materialize(base + ".weight_codebook")
                         .to(torch::kFloat32).to(device_);
            const int64_t gs = (qd.size(1) * 2) / srel.size(1);
            l->use_w4a8(std::move(qd), std::move(srel), std::move(sch),
                        std::move(cb), gs, foxburrow::int8cr::kGroupSize);
        } else if (we && se && se2 && we->dtype == "U8"
            && foxburrow::nvfp4::has_nvfp4_tensorcores(device_)) {
            l->use_nvfp4(f.materialize(base + ".weight").to(device_),
                         f.materialize(base + ".weight_scale").to(device_),
                         f.materialize(base + ".weight_scale_2")
                             .to(torch::kFloat32).to(device_));
        } else if (we && se && we->dtype == "I8"
                   && foxburrow::int8cr::has_int8_tensorcores(device_)) {
            l->use_int8_convrot(f.materialize(base + ".weight").to(device_),
                                f.materialize(base + ".weight_scale")
                                    .to(torch::kFloat32).to(device_),
                                convrot_group_of(f, base));
        } else if (we && se && we->dtype == "F8_E4M3") {
            // MUST mirror put_lin's FP8 branch. This dispatch is separate, and a
            // checkpoint that mixes NVFP4 and FP8 within one block streams through
            // HERE -- the plain fallback below would reinterpret E4M3 bytes as
            // bf16, which loads without error and renders noise.
            const float sc8 = f.materialize(base + ".weight_scale")
                                  .to(torch::kFloat32).item<float>();
            l->weight_fp8        = f.materialize(base + ".weight").to(device_);
            l->weight_scale      = torch::full({1}, sc8,
                at::TensorOptions().device(device_).dtype(torch::kFloat32));
            l->weight_scale_host = sc8;
            l->use_prequantized_fp8();
        } else if (we) {
            // Packed NVFP4 (U8) on a card without fp4 tensor cores: the plain
            // path would reinterpret nibble pairs as bf16 -- loads clean,
            // renders noise. Refuse loudly instead (h3 policy: fp4 cards only).
            if (we->dtype == "U8")
                throw std::runtime_error("minimax-h3: " + base + " is NVFP4-packed and this card has no "
                                         "fp4 tensor cores; dequantised H3 streaming is not supported");
            l->weight.set_data(f.materialize(base + ".weight").to(dtype_).to(device_));
        }
    };
    put_one(b->attn->qkv_proj, p + "attn.qkv_proj");
    put_one(b->attn->out_proj, p + "attn.out_proj");
    put_one(b->mlp->fc1,       p + "mlp.fc1");
    put_one(b->mlp->fc2,       p + "mlp.fc2");

    // `.to(device_)` is SYNCHRONOUS, so by here the block's bytes have landed
    // and the interval really is this block's transfer -- no stream sync needed
    // to make the number honest.
    {
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - blk_t0).count();
        auto& acc = stream_h2d_;
        const auto n = acc.blocks.fetch_add(1, std::memory_order_relaxed) + 1;
        acc.bytes.fetch_add(blk_bytes, std::memory_order_relaxed);
        acc.micros.fetch_add(static_cast<std::uint64_t>(ms * 1000.0),
                             std::memory_order_relaxed);
        // Once per 50 blocks -- one DiT's worth, i.e. roughly one step.
        if (n % 50 == 0) {
            const double mib = acc.bytes.load(std::memory_order_relaxed) / (1024.0 * 1024.0);
            const double sec = acc.micros.load(std::memory_order_relaxed) / 1e6;
            const double gbps = sec > 0.0 ? (mib * 1048576.0 / 1e9) / sec : 0.0;
            const double ceil_ = device_.is_cuda()
                ? PcieTopology::instance().leaf_achievable_bpms(device_.index()) * 1000.0 / 1e9
                : 0.0;
            spdlog::info("[minimax-h3] STREAM H2D: {} blocks, {:.0f} MiB in {:.1f} s "
                         "= {:.2f} GB/s{} (source: {})",
                         n, mib, sec, gbps,
                         ceil_ > 0.0 ? fmt::format(" [{:.0f}% of {:.2f} link]",
                                                   100.0 * gbps / ceil_, ceil_)
                                     : std::string{},
                         stream_host_ ? "pinned host master" : "FILE (no master!)");
        }
    }
}

// Drop a block's streamed weights. Re-seats to ZERO-ELEMENT tensors of the same
// device and dtype rather than clearing: use_nvfp4 / use_int8_convrot adopt via
// set_data only when both match, and that is what keeps the module's registered
// buffer map pointing at live storage across reloads.
//
// record_stream FIRST. These were filled on the copy stream and are read on the
// compute stream, which may still be mid-forward when the host drops them;
// without it the allocator can hand the same block to the next prefetch and
// overwrite weights still being read.
void MinimaxH3DiTImpl::free_block(int i) {
    torch::NoGradGuard ng;
    auto& b = blocks_[static_cast<std::size_t>(i)];
    auto drop = [](torch::Tensor& t) {
        if (!t.defined() || !t.is_cuda()) return;
        auto cs = at::cuda::getCurrentCUDAStream(t.device().index());
        c10::cuda::CUDACachingAllocator::recordStream(t.storage().data_ptr(), cs);
        t.set_data(at::empty({0}, t.options()));
    };
    for (auto* l : {&b->attn->qkv_proj, &b->attn->out_proj, &b->mlp->fc1, &b->mlp->fc2}) {
        drop((*l)->weight_fp4);
        drop((*l)->weight_scale_blocked);
        drop((*l)->weight_scale_plain);
        drop((*l)->weight_int8);
        drop((*l)->weight_int8_scale);
        // W4A8 + streamed-FP8 storage was MISSING from this list: free_block
        // freed nothing for those formats, so every streamed block's packed
        // weights stayed live in the weights band — 50 x ~219 MiB ≈ 10.9 GiB
        // by the end of one pass, which is the band-full state every
        // w4a8 240f attempt died in (run281 misses climbed ~207 MiB/block).
        drop((*l)->weight_w4);
        drop((*l)->weight_w4_srel);
        drop((*l)->weight_w4_schannel);
        drop((*l)->weight_w4_codebook);
        drop((*l)->weight_fp8);
        drop((*l)->weight);
    }
}

void MinimaxH3DiTImpl::clear_loras() {
    adaln_curve_grid_ = torch::Tensor{};
    final_adaln->lora_a = torch::Tensor{};
    final_adaln->lora_b = torch::Tensor{};
    for (auto& b : blocks_) {
        b->adaln_proj->lora_a = torch::Tensor{};
        b->adaln_proj->lora_b = torch::Tensor{};
        b->attn->qkv_proj->loras.clear();
        b->attn->out_proj->loras.clear();
        b->mlp->fc1->loras.clear();
        b->mlp->fc2->loras.clear();
    }
    for (auto& b : refiner_) {
        b->attn->qkv_proj->loras.clear();
        b->attn->out_proj->loras.clear();
        b->mlp->fc1->loras.clear();
        b->mlp->fc2->loras.clear();
    }
    // The VDN default adapter is architecture, not stack: put it back.
    for (auto& [lin, rec] : vdn_loras_) (*lin)->loras.push_back(rec);
}

int MinimaxH3DiTImpl::apply_lora(const WeightSource& f, float scale, torch::Device device,
                                 c10::ScalarType dtype,
                                 const torch::Tensor& adaln_curve_grid) {
    torch::NoGradGuard ng;

    // adaLN targets are kept SEPARATE from the at-output map below. They are not
    // an at-output LoRA on a Linear: the pruned checkpoint's adaln_proj.linear
    // takes 8 inputs while the adapter's A is [r, 2688], so there is nothing to
    // add it to. It is evaluated against the original-space curve and added to
    // the projection's output instead -- see H3AdalnProjImpl.
    std::unordered_map<std::string, H3AdalnProj*> adaln_map;
    for (int i = 0; i < cfg_.num_layers; ++i) {
        adaln_map[h3_canon("blocks." + std::to_string(i) + ".adaln_proj.linear")] =
            &blocks_[static_cast<std::size_t>(i)]->adaln_proj;
    }
    adaln_map[h3_canon("final_layer.adaln_proj.linear")] = &final_adaln;
    int adaln_hits = 0;

    std::unordered_map<std::string, nn::Linear*> map;
    auto add = [&](const std::string& name, nn::Linear& l) { map[h3_canon(name)] = &l; };
    for (int i = 0; i < cfg_.num_layers; ++i) {
        const std::string b = "blocks." + std::to_string(i) + ".";
        auto& blk = blocks_[static_cast<std::size_t>(i)];
        add(b + "attn.qkv_proj", blk->attn->qkv_proj);
        add(b + "attn.out_proj", blk->attn->out_proj);
        add(b + "mlp.fc1",       blk->mlp->fc1);
        add(b + "mlp.fc2",       blk->mlp->fc2);
    }
    for (int i = 0; i < cfg_.refiner_layers; ++i) {
        const std::string b = "token_refiner.blocks." + std::to_string(i) + ".";
        auto& blk = refiner_[static_cast<std::size_t>(i)];
        add(b + "attn.qkv_proj", blk->attn->qkv_proj);
        add(b + "attn.out_proj", blk->attn->out_proj);
        add(b + "mlp.fc1",       blk->mlp->fc1);
        add(b + "mlp.fc2",       blk->mlp->fc2);
    }

    int applied = 0, unmatched = 0, skipped = 0;
    for (const auto& key : f.keys()) {
        const std::string base = h3_lora_base(key);
        if (base.empty()) continue;
        auto up = h3_find_up(f, base);
        if (!up) continue;

        // adaLN first: its keys would never match the at-output map anyway, but
        // routing them explicitly keeps `unmatched` meaningful.
        if (auto ait = adaln_map.find(h3_canon(base)); ait != adaln_map.end()) {
            if (!adaln_curve_grid.defined() || adaln_curve_grid.numel() == 0) {
                spdlog::warn("[minimax-h3] lora {}: adaLN adapter present but no "
                             "silu(t_emb) curve grid is loaded; SKIPPED. The pruned "
                             "checkpoint cannot evaluate it without one.", base);
                ++skipped;
                continue;
            }
            auto A = f.materialize(key).to(device).to(dtype);      // [r, 2688]
            auto B = f.materialize(*up).to(device).to(dtype);      // [out, r]
            if (A.dim() != 2 || B.dim() != 2 || A.size(0) != B.size(1)
                || A.size(1) != adaln_curve_grid.size(1)) {
                spdlog::warn("[minimax-h3] lora {}: adaLN shape mismatch "
                             "(A {}x{}, B {}x{}, grid width {}); skipped", base,
                             A.size(0), A.size(1), B.size(0), B.size(1),
                             adaln_curve_grid.size(1));
                ++skipped;
                continue;
            }
            auto& proj = *ait->second;
            proj->lora_a = A;
            proj->lora_b = B;
            proj->lora_scale = scale;
            ++adaln_hits;
            ++applied;
            continue;
        }

        auto it = map.find(h3_canon(base));
        if (it == map.end()) { ++unmatched; continue; }

        auto A = f.materialize(key).to(device).to(dtype);      // [r, in]
        auto B = f.materialize(*up).to(device).to(dtype);      // [out, r]
        if (A.dim() != 2 || B.dim() != 2 || A.size(0) != B.size(1)) {
            spdlog::warn("[minimax-h3] lora {}: rank mismatch (A {}x{}, B {}x{}); skipped",
                         base, A.size(0), A.dim() > 1 ? A.size(1) : 0,
                         B.size(0), B.dim() > 1 ? B.size(1) : 0);
            ++skipped;
            continue;
        }

        nn::Linear& lin = *it->second;
        // Shape gate. At-output LoRA adds into the GEMM's result, so a B whose
        // rows do not match the layer's output width would either throw deep in
        // the forward or, worse, broadcast. Checking here names the offending
        // tensor instead.
        const int64_t out_w = lin->out_features_;
        if (B.size(0) != out_w) {
            spdlog::warn("[minimax-h3] lora {}: B has {} rows but the layer emits {}; skipped",
                         base, B.size(0), out_w);
            ++skipped;
            continue;
        }

        // alpha/rank is the conventional extra factor. These turbo files declare
        // "W_eff = W + lora_B @ lora_A" in their metadata and ship no alpha, so
        // the scale is the caller's weight unmodified.
        float s = scale;
        if (f.get(base + ".alpha")) {
            const float alpha = f.materialize(base + ".alpha").to(torch::kFloat32).item<float>();
            s *= alpha / static_cast<float>(A.size(0));
        }

        nn::LinearImpl::LoraRec rec;
        rec.A = A;
        rec.B = B;
        rec.scale = s;
        lin->loras.push_back(std::move(rec));
        ++applied;
    }

    if (adaln_hits > 0) adaln_curve_grid_ = adaln_curve_grid;
    spdlog::info("[minimax-h3] LoRA: {} modules attached ({} adaLN curve-mode), "
                 "{} unmatched, {} skipped (scale {:.3f})",
                 applied, adaln_hits, unmatched, skipped, scale);
    if (adaln_hits == 0)
        spdlog::warn("[minimax-h3] LoRA carries NO adaLN adapters. A step-distilled "
                     "LoRA co-adapts its backbone and modulation; applying only the "
                     "backbone leaves a structured artefact on every generated frame.");
    if (applied == 0)
        spdlog::warn("[minimax-h3] LoRA matched NOTHING — check the key convention");
    return applied;
}

}  // namespace foxburrow
