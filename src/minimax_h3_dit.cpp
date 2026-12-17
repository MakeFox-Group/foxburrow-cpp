#include <nlohmann/json.hpp>
#include "foxburrow/weights.hpp"
#include "foxburrow/lora_keys.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/attention_plan.hpp"
#include "foxburrow/minimax_h3_dit.hpp"
#include "foxburrow/model_source.hpp"
#include "foxburrow/lora_linear_attach.hpp"   // LyCORIS / full-delta adapters
#include "foxburrow/fused_norm.hpp"

#include "foxburrow/cuda_arena.hpp"   // LifetimeScope -- weights are not Transient
#include "foxburrow/module_load.hpp"  // begin_weight_fill -- contiguous DiT slot
#include "foxburrow/nvfp4.hpp"
#include "foxburrow/progress.hpp"   // throw_if_cancelled: per-block cancel poll
#include "foxburrow/sage_attention.hpp"
#include "foxburrow/sage3.hpp"
#include "foxburrow/fbcache.hpp"  // SageAttention2++ INT8-QK/FP8-PV self-attn
#include "foxburrow/runtime_tuning.hpp"  // [minimax_h3] sage / fbcache toggles
#include "foxburrow/stage_bus.hpp"       // active job identity for stream telemetry
#include "foxburrow/fbcache.hpp"         // First-Block-Cache step skipping
#include "foxburrow/h3_attn_profile.hpp" // sparse-attention feasibility probe
#include "foxburrow/nvfp4_native.hpp"
#include "foxburrow/plan_access.hpp"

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

using plan::Dim;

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
    const int64_t fr = fb::raw_size(frame, 0);
    auto g = nn::construction_empty({vt, fr, 3}, torch::TensorOptions().dtype(torch::kFloat64));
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
// Read by the shared comfy_quant reader (int8cr::convrot_group_from_json), which
// falls back to the default LOUDLY on a blob that is not JSON or names no group.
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
        static_cast<std::size_t>(fb::numel(blob).value()), base);
}
int64_t convrot_group_of(SafetensorsFile& f, const std::string& base) {
    return convrot_group_of(WeightSource(f), base);
}

// GROUPED INT8 WEIGHTS (comfy_kitchen's AsymW4A8Int8Layout): codes packed into int8 rows, an
// fp8 relative scale per group of `group` weights and an fp32 scale per row, decoded to int8 for
// the W8A8 ConvRot GEMM. The bit depth is the format's: "asym_w4a8_int8" 4 (16 levels, an
// optional learned codebook), "w6a8_int8" 6 (uniform, no codebook). Read from the layer's
// comfy_quant blob, and the packed width must agree with it -- the width, not the presence of
// weight_s_rel, is what separates the two, and a 6-bit layer read as 4-bit loads and renders
// noise. A blob naming any other grouped format is refused. Kijai's experimental W4A8 exports
// carry no blob: 4-bit, the group from the shapes, ConvRot at its default.
struct GroupedInt8Spec { int bits = 4; int64_t group = 16; int64_t convrot = foxburrow::int8cr::kGroupSize; };
// Everything is checked before a byte is uploaded: the format, the packed width against K and
// the bits, K against the layer's own input width (in_features, as ComfyUI checks _orig_shape),
// no codebook on a 6-bit layer, and a ConvRot group of 256, the only one the activation-side
// rotation runs (a different one used to load and fail at the first step).
// (in_features < 0: not checked -- the config reader, which is working out the width itself)
GroupedInt8Spec grouped_int8_spec_of(const WeightSource& f, const std::string& base,
                                     int64_t packed_cols, int64_t srel_cols, int64_t in_features = -1) {
    GroupedInt8Spec s;
    if (srel_cols <= 0) throw std::runtime_error("minimax-h3: " + base + ".weight_s_rel has no groups");
    if (!f.get(base + ".comfy_quant")) {
        if ((packed_cols * 2) % srel_cols != 0)
            throw std::runtime_error("minimax-h3: " + base + ": packed width " + std::to_string(packed_cols)
                                     + " is not a whole number of 4-bit groups over " + std::to_string(srel_cols));
        s.group = (packed_cols * 2) / srel_cols;
    } else {
        auto blob = f.materialize(base + ".comfy_quant").to(torch::kCPU).contiguous();
        const auto q = foxburrow::int8cr::parse_comfy_quant(
            reinterpret_cast<const char*>(blob.data_ptr<uint8_t>()), static_cast<std::size_t>(fb::numel(blob).value()), base);
        if (q.format == "asym_w4a8_int8")   s.bits = 4;
        else if (q.format == "w6a8_int8")   s.bits = 6;
        else throw std::runtime_error("minimax-h3: " + base + " is grouped-int8 format '" + q.format
                                      + "', which this engine does not run (asym_w4a8_int8, w6a8_int8)");
        s.group = q.group_size;
        s.convrot = q.convrot_group;
        if (s.bits == 6 && f.get(base + ".weight_codebook"))
            throw std::runtime_error("minimax-h3: " + base + " is w6a8_int8 but carries a codebook");
    }
    if (s.group <= 0 || s.group % 2 != 0)   // (both paths: the decode pairs two columns per byte)
        throw std::runtime_error("minimax-h3: " + base + ": group_size " + std::to_string(s.group) + " is not even");
    const int64_t k = srel_cols * s.group;
    if (packed_cols * 8 != k * s.bits)
        throw std::runtime_error("minimax-h3: " + base + ": packed width " + std::to_string(packed_cols)
                                 + " does not hold K=" + std::to_string(k) + " at " + std::to_string(s.bits)
                                 + " bits (group " + std::to_string(s.group) + ")");
    if (in_features >= 0 && k != in_features)
        throw std::runtime_error("minimax-h3: " + base + ": K=" + std::to_string(k)
                                 + " from its scales, the layer takes " + std::to_string(in_features));
    if (s.convrot != foxburrow::int8cr::kGroupSize)
        throw std::runtime_error("minimax-h3: " + base + ": ConvRot group " + std::to_string(s.convrot)
                                 + ", the activation-side rotation runs " + std::to_string(foxburrow::int8cr::kGroupSize));
    return s;
}

torch::Tensor rms_norm_w(const torch::Tensor& x, const torch::Tensor& w, double eps) {
    // Fused single-kernel path (fp32 accumulation, same arithmetic). The
    // torch-op chain below is kept for CPU tensors and as the reference the
    // kernel was validated against.
    if (x.is_cuda() || x.is_meta()) return foxburrow::fused::rms_norm_w_fused(x, w, eps);
    auto f = x.to(torch::kFloat32);
    auto v = f.pow(2).mean(-1, /*keepdim=*/true);
    auto n = f * torch::rsqrt(v + eps);
    if (w.defined() && fb::numel(w).value() > 0) n = n * w.to(torch::kFloat32);
    return n.to(x.scalar_type());
}

// Split-half rope over the first rot_dim channels of t ([n, heads, head_dim]);
// the tail passes through. c / sn: [n, 1, rot_dim/2] cos and sin. The same
// arithmetic, in the same order, as the rotation in H3AttentionImpl::forward.
torch::Tensor h3_rope_split_half(const torch::Tensor& t, const torch::Tensor& c,
                                 const torch::Tensor& sn, int64_t head_dim) {
    const int64_t half = fb::raw_size(c, -1);
    auto out  = torch::empty_like(t);
    auto a    = t.narrow(-1, 0, half);
    auto b    = t.narrow(-1, half, half);
    auto o_ra = out.narrow(-1, 0, half);
    auto o_rb = out.narrow(-1, half, half);
    torch::mul_out(o_ra, a, c);
    o_ra.addcmul_(b, sn, -1.0);          // a*c - b*sn
    torch::mul_out(o_rb, a, sn);
    o_rb.addcmul_(b, c, 1.0);            // a*sn + b*c
    if (head_dim > half * 2)
        out.narrow(-1, half * 2, head_dim - half * 2).copy_(t.narrow(-1, half * 2, head_dim - half * 2));
    return out;
}

// A ROW-WISE operation on [S, K] run kH3RowChunk rows at a time, its results
// written into one [S, N] tensor.
//
// Every linear of a DiT block treats each token's row on its own (the
// quantised ones scale and rotate per row too), so slicing the rows changes
// no arithmetic. What it changes is the working memory: the quantised linear
// makes an int32 accumulator of the OUTPUT's shape before its bf16 result,
// and the MLP's first layer is 28672 wide -- at 1920x1088 (75k tokens) that
// one accumulator is 8.6 GiB and the whole forward planned 38 GiB, more than
// a 32 GiB card places. In slices it is the slice's.
//
// A pack of kH3RowChunk rows or fewer runs whole, as it always did. The slice
// size sets what the largest accumulators cost (8192 rows of the 28672-wide
// layer: 0.9 GiB) against one more round of kernel launches per slice.
constexpr int64_t kH3RowChunk = 8192;
template <class RowWise>
torch::Tensor h3_by_rows(const torch::Tensor& x, RowWise&& op) {
    if (fb::rank(x) != 2) return op(x);
    const auto rows = fb::dim(x, 0);
    if (rows <= kH3RowChunk) return op(x);
    torch::Tensor out;
    fb::plan_chunks("h3_rows", rows, kH3RowChunk, [&](const Dim& at, const Dim& count) {
        const auto part = op(fb::narrow(x, 0, at, count));
        if (!out.defined()) out = fb::empty({rows, fb::dim(part, 1)}, part.options());
        fb::narrow(out, 0, at, count).copy_(part);
    });
    return out;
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
    q_norm_w = register_parameter("q_norm_w", nn::construction_empty({head_dim_}));
    k_norm_w = register_parameter("k_norm_w", nn::construction_empty({head_dim_}));
}

torch::Tensor H3AttentionImpl::forward(const torch::Tensor& x,
                                       const std::vector<torch::Tensor>& rope) {
    const auto s = fb::dim(x, 0);
    const int64_t inner = heads_ * head_dim_;
    // (the w4a8 weight is expanded once for a layer's slices, not per slice)
    const auto project_out = [&](const torch::Tensor& rows) {
        const auto expanded = fb::rank(rows) == 2 && fb::dim(rows, 0) > kH3RowChunk
            ? out_proj->hold_w4_expanded() : nn::LinearImpl::W4Hold{};
        return h3_by_rows(rows, [&](const torch::Tensor& part) { return out_proj->forward(part); });
    };
    torch::Tensor q, k, v;
    if (fb::rank(x) != 2 || s <= kH3RowChunk) {
        auto qkv = qkv_proj->forward(x);
        q = qkv.narrow(-1, 0, inner);
        k = qkv.narrow(-1, inner, inner);
        v = qkv.narrow(-1, 2 * inner, inner);
    } else {
        // In slices of rows (h3_by_rows has the account), and into THREE
        // tensors: as three views of one [S, 3*inner] projection, v kept the
        // raw q and k alive through the whole attention, after their normed
        // copies had replaced them (two thirds of 3.1 GiB at 1920x1088).
        const auto expanded = qkv_proj->hold_w4_expanded();
        fb::plan_chunks("h3_qkv", s, kH3RowChunk, [&](const Dim& at, const Dim& count) {
            const auto part = qkv_proj->forward(fb::narrow(x, 0, at, count));
            if (!q.defined()) {
                q = fb::empty({s, inner}, part.options());
                k = fb::empty({s, inner}, part.options());
                v = fb::empty({s, inner}, part.options());
            }
            fb::narrow(q, 0, at, count).copy_(part.narrow(-1, 0, inner));
            fb::narrow(k, 0, at, count).copy_(part.narrow(-1, inner, inner));
            fb::narrow(v, 0, at, count).copy_(part.narrow(-1, 2 * inner, inner));
        });
    }

    // VDN hybrid attention (h3_vdn.hpp): armed per forward by the pipeline and
    // only for the DiT blocks (rope present). Its linear branch reads the RAW
    // projections -- before QK-norm and RoPE -- so those are kept here; the
    // softmax branch reads the normed+roped q/k below like the dense path.
    auto* vctx = foxburrow::current_h3_vdn();
    const bool use_vdn = vdn && vctx && vctx->enabled && rope.size() == 2 && rope[0].defined();
    torch::Tensor q_raw, k_raw, v_raw;
    if (use_vdn) {
        q_raw = fb::view(q, {s, heads_, head_dim_});
        k_raw = fb::view(k, {s, heads_, head_dim_});
        v_raw = fb::view(v, {s, heads_, head_dim_});
    }

    // q/k RMSNorm is PER HEAD (over head_dim), not over the full inner width.
    q = rms_norm_w(fb::view(q, {s, heads_, head_dim_}), q_norm_w, eps_);
    k = rms_norm_w(fb::view(k, {s, heads_, head_dim_}), k_norm_w, eps_);
    v = fb::view(v, {s, heads_, head_dim_});

    if (rope.size() == 2 && rope[0].defined()) {
        // Split-half rope over the FIRST rot_dim channels only; the tail is
        // passed through. rope[] are [S, rot/2] cos/sin.
        const int64_t half = fb::raw_size(rope[0], -1);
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

    // Veda sparse attention (h3_veda.hpp): armed per denoise by the pipeline,
    // and only inside the DiT's block loop, which publishes the block index
    // (the token refiner never runs sparse). It consumes exactly what the
    // dense kernels below consume: q / k after QK-norm and RoPE.
    if (auto* veda = foxburrow::current_h3_veda();
        foxburrow::h3_veda_active(veda) && rope.size() == 2 && rope[0].defined()) {
        auto o = foxburrow::h3_veda_attention(q, k, v, *veda);   // [S, H, D]
        return project_out(fb::reshape(o, {s, inner}));
    }

    if (use_vdn) {
        // Both branches, then out_proj (carrying the VDN default LoRA and any
        // user stack) on the gated softmax output; the linear branch's own
        // to_out_linear readout is added into the inner video rows after it.
        auto r = vdn->forward(x, q, k, v, q_raw, k_raw, v_raw, *vctx);
        auto out = out_proj->forward(r.softmax_flat);
        if (r.linear_rows.defined())
            fb::narrow(out, 0, r.linear_row0, fb::dim(r.linear_rows, 0)).add_(r.linear_rows);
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
            auto ow = fb::reshape(wo.squeeze(0).transpose(0, 1), {s, inner});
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
            o = fb::reshape(o.squeeze(0).transpose(0, 1), {s, inner});
            return project_out(o);
        }
    }
    static std::once_flag sage_log;
    std::call_once(sage_log, [&] {
        spdlog::info("[minimax-h3] attention: sage={} (supported={}, dtype={}, head_dim={}, S={})",
                     want_sage, foxburrow::sage_fp8_supported(q.device()),
                     c10::toString(q.scalar_type()), head_dim_, s.scalar().as_scalar_argument());
    });
    if (want_sage
        && foxburrow::sage_fp8_supported(q.device())
        && (q.scalar_type() == torch::kBFloat16 || q.scalar_type() == torch::kHalf)
        && (head_dim_ == 64 || head_dim_ == 128)) {
        o = foxburrow::sage_attn_fp8(q, k, v, /*is_causal=*/false);
    } else {
        o = foxburrow::managed_attention(q, k, v);
    }
    o = fb::reshape(o.squeeze(0).transpose(0, 1), {s, inner});
    return project_out(o);
}

torch::Tensor H3AttentionImpl::forward_owned(torch::Tensor& x,
                                             const std::vector<torch::Tensor>& rope) {
    const auto fall_back = [&] {
        auto out = forward(x, rope);
        x = torch::Tensor{};
        return out;
    };
    const bool has_rope = rope.size() == 2 && rope[0].defined();
    if (fb::rank(x) != 2 || !(x.is_cuda() || x.is_meta())) return fall_back();
    // Everything that reads q/k/v in another form keeps the copying path.
    if (auto* veda = foxburrow::current_h3_veda(); foxburrow::h3_veda_active(veda) && has_rope) return fall_back();
    if (auto* vctx = foxburrow::current_h3_vdn(); vdn && vctx && vctx->enabled && has_rope) return fall_back();
    if (auto* probe = foxburrow::current_h3_attn_profile();
        probe && ((probe->active && probe->block == probe->report_block) || probe->sim_window > 0))
        return fall_back();
    // Which kernel this call runs, by forward()'s own rules: FP4 between the
    // first and last steps of the denoise, the int8 one on those two.
    const auto dtype = x.scalar_type();
    const bool half_width = dtype == torch::kBFloat16 || dtype == torch::kHalf;
    bool fp4 = false;
    if (runtime_tuning().h3_sage3 && half_width && head_dim_ == 128 && foxburrow::sage3::available(x.device())) {
        auto* fb = foxburrow::current_fbcache();
        fp4 = fb && fb->total_steps > 0 && fb->step > 0 && fb->step < fb->total_steps - 1;
    }
    const bool int8 = !fp4 && runtime_tuning().h3_sage && half_width && (head_dim_ == 64 || head_dim_ == 128)
                   && foxburrow::sage_fp8_supported(x.device());
    if (!fp4 && !int8) return fall_back();

    const auto s = fb::dim(x, 0);
    const int64_t inner = heads_ * head_dim_;
    // Head-major, as both kernels read it; the FP4 one in whole groups of 128
    // tokens, its padding rows zero.
    const auto length = fp4 ? plan::align_up(s, 128) : s;
    torch::Tensor q, k, v;   // [1, heads, length, head_dim]
    {
        const auto expanded = qkv_proj->hold_w4_expanded();
        fb::plan_chunks("h3_qkv_owned", s, kH3RowChunk, [&](const Dim& at, const Dim& count) {
            const auto part = qkv_proj->forward(fb::narrow(x, 0, at, count));   // [count, 3*inner]
            if (!q.defined()) {
                for (auto* target : {&q, &k, &v}) {
                    *target = fb::empty({1, heads_, length, head_dim_}, part.options());
                    if (length > s) fb::narrow(*target, 2, s, length - s).zero_();
                }
            }
            // q/k RMSNorm is PER HEAD (over head_dim), then the rotation, on
            // this slice alone.
            auto qs = rms_norm_w(fb::view(part.narrow(-1, 0, inner), {count, heads_, head_dim_}), q_norm_w, eps_);
            auto ks = rms_norm_w(fb::view(part.narrow(-1, inner, inner), {count, heads_, head_dim_}), k_norm_w, eps_);
            if (has_rope) {
                const auto c = fb::narrow(rope[0], 0, at, count).unsqueeze(1);
                const auto sn = fb::narrow(rope[1], 0, at, count).unsqueeze(1);
                qs = h3_rope_split_half(qs, c, sn, head_dim_);
                ks = h3_rope_split_half(ks, c, sn, head_dim_);
            }
            fb::narrow(q.select(0, 0), 1, at, count).copy_(qs.transpose(0, 1));
            fb::narrow(k.select(0, 0), 1, at, count).copy_(ks.transpose(0, 1));
            fb::narrow(v.select(0, 0), 1, at, count).copy_(
                fb::view(part.narrow(-1, 2 * inner, inner), {count, heads_, head_dim_}).transpose(0, 1));
        });
    }
    x = torch::Tensor{};

    const auto attended = fp4 ? foxburrow::sage3::attention_owned(q, k, v, s)   // [1, heads, length, head_dim]
                              : foxburrow::sage_attn_fp8_owned(q, k, v, /*is_causal=*/false);

    torch::Tensor out;
    const auto expanded = out_proj->hold_w4_expanded();
    fb::plan_chunks("h3_out_owned", s, kH3RowChunk, [&](const Dim& at, const Dim& count) {
        // This slice token-major: [count, inner].
        const auto rows = fb::reshape(fb::narrow(attended.select(0, 0), 1, at, count).transpose(0, 1), {count, inner});
        const auto part = out_proj->forward(rows);
        if (!out.defined()) out = fb::empty({s, fb::dim(part, 1)}, part.options());
        fb::narrow(out, 0, at, count).copy_(part);
    });
    return out;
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
    if (x.is_cuda() || x.is_meta()) {
        // One fused pass: silu(gate) * val reads h once and writes [S, ffn]
        // once, vs the silu-then-mul_ pair's two launches and three passes.
        // The whole layer per slice of rows (h3_by_rows): fc1's [S, 2*ffn]
        // output and its accumulator are the largest tensors of the forward.
        const bool sliced = fb::rank(x) == 2 && fb::dim(x, 0) > kH3RowChunk;
        const auto expanded1 = sliced ? fc1->hold_w4_expanded() : nn::LinearImpl::W4Hold{};
        const auto expanded2 = sliced ? fc2->hold_w4_expanded() : nn::LinearImpl::W4Hold{};
        return h3_by_rows(x, [&](const torch::Tensor& part) {
            return fc2->forward(foxburrow::fused::swiglu_fused(fc1->forward(part), ffn_));
        });
    }
    auto h = fc1->forward(x);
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
        auto d = fb::matmul(b, fb::matmul(a, s.transpose(0, 1))).transpose(0, 1);
        x = x + (lora_scale == 1.0f ? d : d * lora_scale);
    }

    const int64_t m = fb::raw_size(t_emb, 0);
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
    norm1_w = register_parameter("norm1_w", nn::construction_empty({cfg_.hidden}));
    norm2_w = register_parameter("norm2_w", nn::construction_empty({cfg_.hidden}));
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
    norm1_w = register_parameter("norm1_w", nn::construction_empty({cfg_.hidden}));
    norm2_w = register_parameter("norm2_w", nn::construction_empty({cfg_.hidden}));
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
            total += static_cast<std::size_t>(fb::numel(kv.value()).value()) * kv.value().element_size();
    for (const auto& kv : self->named_buffers(/*recurse=*/true))
        if (kv.value().defined() && kv.value().is_cuda())
            total += static_cast<std::size_t>(fb::numel(kv.value()).value()) * kv.value().element_size();
    return total;
}

namespace {
// One invocation owns the per-token adaLN row indices used by every block.
// Timesteps that coincide can share a modulation row, so the mapping is built
// from this forward's resolved segments. Tokens outside all segments read row 0.
torch::Tensor seg_row_map(const std::vector<H3RowSegment>& segs,
                          const Dim& tokens, torch::Device dev) {
    if (dev.is_meta()) return fb::empty({tokens}, torch::TensorOptions().dtype(torch::kInt).device(dev));
    const auto n = tokens.value();
    auto cpu = torch::zeros({n}, torch::kInt);
    auto* p = cpu.data_ptr<int>();
    for (const auto& sg : segs)
        for (int64_t i = sg.start.value(); i < sg.stop.value() && i < n; ++i)
            p[i] = static_cast<int>(sg.row);
    return transfer_prepared_tensor(cpu, dev);
}
}  // namespace

torch::Tensor H3DiTBlockImpl::forward(const torch::Tensor& x_in, const torch::Tensor& t_emb,
                                      const std::vector<H3RowSegment>& segs,
                                      const std::vector<torch::Tensor>& rope,
                                      const torch::Tensor& row_map,
                                      const torch::Tensor& silu_temb,
                                      bool consume_input) {
    auto m = adaln_proj->forward(t_emb, silu_temb);   // 6 x [M*3, hidden], fp32
    const auto dt = x_in.scalar_type();

    // Cast only the components actually consumed. The fused CUDA norms read
    // fp32 scale/shift directly, so only gates 2 and 5 need these rounded rows.
    // Eagerly casting all six launched four unused conversions per row/block.
    // The CPU reference still requests scale and shift through the same cache.
    std::vector<std::array<torch::Tensor, 6>> row_cache(
        static_cast<std::size_t>(fb::raw_size(m[0], 0)));
    auto row_for = [&](int64_t r, std::size_t component) -> const torch::Tensor& {
        auto& slot = row_cache[static_cast<std::size_t>(r)][component];
        if (!slot.defined()) slot = m[component][r].to(dt);
        return slot;
    };

    // Norm + modulate fused into one kernel per site: the per-segment
    // mul_/add_ chains this replaces were 4-6 extra full passes per block --
    // part of the elementwise soup nsys measured at ~27% of GPU time. The
    // adaLN matrices m[i] are indexed per token through seg_row_map, so the
    // modulate rides the norm's single write. Gates below stay as addcmul_
    // (already one kernel per segment).
    auto h = (x_in.is_cuda() || x_in.is_meta())
        ? foxburrow::fused::rms_norm_mod_fused(x_in, norm1_w, cfg_.norm_eps,
                                               m[1], m[0], row_map)
        : [&]{ auto t = rms_norm_w(x_in, norm1_w, cfg_.norm_eps);
               for (const auto& s : segs) {
                   fb::narrow(t, 0, s.start, s.stop - s.start)
                    .mul_(1.0 + row_for(s.row, 1)).add_(row_for(s.row, 0));
               } return t; }();
    // The normed input is the attention's to use up (it is done with it after
    // the projection), and the residuals go into the running state itself
    // when the caller gave it up.
    auto attn_out = attn->forward_owned(h, rope);
    auto x = consume_input ? x_in : x_in.clone();
    for (const auto& s : segs) {
        fb::narrow(x, 0, s.start, s.stop - s.start)
         .addcmul_(fb::narrow(attn_out, 0, s.start, s.stop - s.start), row_for(s.row, 2));
    }

    h = (x.is_cuda() || x.is_meta())
        ? foxburrow::fused::rms_norm_mod_fused(x, norm2_w, cfg_.norm_eps,
                                               m[4], m[3], row_map)
        : [&]{ auto t = rms_norm_w(x, norm2_w, cfg_.norm_eps);
               for (const auto& s : segs) {
                   fb::narrow(t, 0, s.start, s.stop - s.start)
                    .mul_(1.0 + row_for(s.row, 4)).add_(row_for(s.row, 3));
               } return t; }();
    auto ff = mlp->forward(h);
    for (const auto& s : segs) {
        fb::narrow(x, 0, s.start, s.stop - s.start)
         .addcmul_(fb::narrow(ff, 0, s.start, s.stop - s.start), row_for(s.row, 5));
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
        nn::construction_empty({cfg_.adaln_grid, cfg_.time_embed_dim}, torch::kFloat32));
    rope_inv_freq = register_buffer("rope_inv_freq",
        nn::construction_empty({cfg_.rope_inv_len}, torch::kFloat32));

    refiner_.clear();
    for (int i = 0; i < cfg_.refiner_layers; ++i)
        refiner_.push_back(register_module("refiner" + std::to_string(i),
                                           H3RefinerBlock(cfg_)));
    refiner_final_norm_w = register_parameter("refiner_final_norm_w",
                                              nn::construction_empty({cfg_.hidden}));

    blocks_.clear();
    for (int i = 0; i < cfg_.num_layers; ++i)
        blocks_.push_back(register_module("block" + std::to_string(i), H3DiTBlock(cfg_)));

    final_norm_w = register_parameter("final_norm_w", nn::construction_empty({cfg_.hidden}));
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
    const int64_t grid = fb::raw_size(table, 0);
    auto pos = t_norm.clamp(0.0, 1.0) * static_cast<double>(grid - 1);
    auto i0 = pos.floor().to(torch::kLong).clamp_max(grid - 2);
    auto frac = (pos - i0.to(pos.dtype())).unsqueeze(1);
    auto lo = table.index_select(0, i0);
    auto hi = table.index_select(0, i0 + 1);
    return lo + (hi - lo) * frac;
}

torch::Tensor MinimaxH3DiTImpl::refine_text(const torch::Tensor& text_states) {
    if (fb::raw_size(text_states, -1) == cfg_.hidden) return text_states;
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
    auto pos = transfer_prepared_tensor(position_ids.to(torch::kFloat32), dev);
    auto inv = transfer_prepared_tensor(inv_freq, dev).view({1, 1, -1});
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

// The layer whose packed fc2 width config_from_file turns into the FFN width,
// and, on grouped-int8 files, the comfy_quant blob it reads for the group size.
// One name for both readers: config_from_source selects exactly the bytes
// config_from_file will ask for.
constexpr const char* kFfnProbe = "blocks.0.mlp.fc2";

MinimaxH3Config MinimaxH3DiTImpl::config_from_source(const ModelSource& source) {
    const SafetensorsFile& header = source.header();
    const std::string blob = std::string(kFfnProbe) + ".comfy_quant";
    if (!header.get(blob)) return config_from_file(header);
    // The blob's bytes are needed, which the retained header does not hold. Read
    // once per file version (request preparation asks on every job) and kept,
    // with the version it was read from: the config must describe the same
    // bytes as the header and weights the job is bound to, so a file replaced
    // since the source captured it fails here, as content_tag() does, rather
    // than sizing the job from another file.
    //
    // Not funded or gated like a weight load: it is the index and a few hundred
    // bytes of data, read once, and waiting behind the loader gate's multi-GiB
    // loads would hold request preparation for nothing.
    struct Read { FileVersion version; MinimaxH3Config config; };
    static VersionedFileCache<Read> cache;
    const FileVersion& captured = header.source_version();
    // (checked before the cache, so a stale job neither evicts the current
    // version's entry nor reports differently depending on what is kept)
    std::error_code stat_error;
    const auto now = FileVersion::read(source.path(), stat_error);
    if (!now)
        throw std::runtime_error("cannot read model file " + source.path().string() + ": " + stat_error.message());
    if (*now != captured)
        throw std::runtime_error("model source changed after capture: " + source.path().string());
    const auto read = cache.get(source.path(), [&](const std::filesystem::path& path) {
        const auto file = SafetensorsFile::open_selected(path, {blob}, captured, {});
        return VersionedFileCache<Read>::Loaded{
            std::make_shared<const Read>(Read{captured, config_from_file(WeightSource(*file))}), 0};
    });
    if (!read || read->version != captured)   // (replaced between the stat above and the read)
        throw std::runtime_error("model source changed after capture: " + source.path().string());
    return read->config;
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
    const auto fc2 = f.get(std::string(kFfnProbe) + ".weight");
    if (!fc2) throw std::runtime_error("minimax-h3: checkpoint missing '"
                                       + std::string(kFfnProbe) + ".weight'");
    // fc2's ROWS are the model width and its input is ffn; its stored column
    // count is ffn only when unpacked. U8 = NVFP4 nibbles (ffn/2). I8 with a
    // weight_s_rel sibling = grouped int8, 4-bit (ffn/2) or 6-bit (3*ffn/4): its
    // input width is the scale grid, groups x group_size, so it is read from
    // there rather than from a bit depth assumed from the width. Plain I8/BF16
    // stay unpacked.
    if (auto srel = f.get(std::string(kFfnProbe) + ".weight_s_rel"); fc2->dtype == "I8" && srel) {
        const auto spec = grouped_int8_spec_of(f, kFfnProbe, fc2->shape.at(1), srel->shape.at(1));
        c.ffn = srel->shape.at(1) * spec.group;
    } else {
        c.ffn = dim(std::string(kFfnProbe) + ".weight", 1) * (fc2->dtype == "U8" ? 2 : 1);
    }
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

    // The metadata load has already resolved every packed representation and
    // final dtype. Its exact padded layout keeps this load contiguous without
    // stranding the tail of a raw-file-sized slot when the final tensor spills.
    // Auxiliary branches and LoRA factors are installed after this slot closes.
    std::size_t _dit_slot_bytes = 0;
    if (device.is_cuda() && !cfg_.stream_blocks) {
        const auto plan = StageResourcePlanScope::current();
        if (!plan) throw std::logic_error("H3 resident load requires its resource plan");
        const auto layout = std::find_if(plan->resident_load_layouts.begin(),
            plan->resident_load_layouts.end(), [](const auto& item) {
                return item.name == "h3-dit-base";
            });
        if (layout == plan->resident_load_layouts.end() || !layout->bytes)
            throw std::logic_error("H3 resident load requires its final base layout");
        _dit_slot_bytes = layout->bytes;
    }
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
    // Count the ordinary tensor staging/submission work separately from packed
    // block uploads. Completion is ordered on the active stream by the ring.
    std::size_t h2d_bytes = 0;
    double h2d_ms = 0.0;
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
        if (dt && t.scalar_type() != *dt) t = f.materialize_ready(key, *dt);
        h2d_bytes += static_cast<std::size_t>(fb::numel(t).value() * t.element_size());
        const auto x0 = std::chrono::steady_clock::now();
        bind_inference_tensor(dst, transfer_prepared_tensor(t, device));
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
            // GROUPED INT8: W4A8 (asym_w4a8_int8) or W6A8 (w6a8_int8), by the
            // layer's comfy_quant and its packed width (grouped_int8_spec_of).
            const auto spec = grouped_int8_spec_of(f, base, we->shape.at(1), srl->shape.at(1), l->in_features_);
            auto qd   = transfer_prepared_tensor(f.materialize(wk), device);                       // I8 [N, K*bits/8]
            auto srel = transfer_prepared_tensor(f.materialize(base + ".weight_s_rel"), device);   // fp8 e4m3
            auto sch  = transfer_prepared_tensor(f.materialize(base + ".weight_s_channel").to(torch::kFloat32), device);
            torch::Tensor cb;
            if (f.get(base + ".weight_codebook"))
                cb = transfer_prepared_tensor(f.materialize(base + ".weight_codebook").to(torch::kFloat32), device);
            l->use_w4a8(std::move(qd), std::move(srel), std::move(sch),
                        std::move(cb), spec.group, spec.convrot);
            bind_inference_tensor(l->weight, at::empty({0},
                at::TensorOptions().device(device).dtype(dtype)));
            ++quantised;
        } else if (we && se && se2 && we->dtype == "U8"
            && foxburrow::nvfp4::has_nvfp4_tensorcores(device)) {
            auto packed = transfer_prepared_tensor(f.materialize(wk), device);
            auto g2     = transfer_prepared_tensor(f.materialize(base + ".weight_scale_2").to(torch::kFloat32), device);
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
                         transfer_prepared_tensor(f.materialize(base + ".weight_scale"), device),
                         std::move(g2));
            bind_inference_tensor(l->weight, at::empty({0},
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
            auto packed = transfer_prepared_tensor(f.materialize(wk), device);
            auto sc     = transfer_prepared_tensor(f.materialize(base + ".weight_scale").to(torch::kFloat32), device);
            l->use_int8_convrot(std::move(packed), std::move(sc), gs);
            bind_inference_tensor(l->weight, at::empty({0},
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
            auto packed8 = transfer_prepared_tensor(f.materialize(wk), device);
            const float sc8 = f.materialize(base + ".weight_scale")
                                  .to(torch::kFloat32).item<float>();
            l->weight_fp8        = std::move(packed8);
            l->weight_scale      = torch::full({1}, sc8,
                at::TensorOptions().device(device).dtype(torch::kFloat32));
            l->weight_scale_host = sc8;
            // Dynamic (device-side) activation scale: the calibration pass that
            // would otherwise establish it never runs for a pre-quantised weight.
            l->use_prequantized_fp8();
            bind_inference_tensor(l->weight, at::empty({0},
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
    // (forced: the forward runs them in fp32 whatever the file holds. Comfy-Org's releases store them F32;
    // a merge such as 10Eros-Max stores them BF16, which as stored met an fp32 input: "mat1 and mat2 must
    // have the same dtype". BF16 -> F32 is exact.)
    put_lin(video_patch_proj, "video_patch_proj", torch::kFloat32);
    put_lin(audio_patch_proj, "audio_patch_proj", torch::kFloat32);
    put_lin(condition_proj,   "condition_proj");
    put(adaln_t_table, "adaln_t_table", torch::kFloat32);
    // ROPE AT FULL PRECISION. The frequencies are 10000^(-k/n); Comfy-Org's releases store them F32
    // (equal to 7e-8), a merge such as 10Eros-Max stores their BF16 rounding (up to 0.37% off), and
    // an error in a rotary frequency grows with the position it multiplies. A stored table within
    // BF16 precision of the formula (but not already equal to it) is taken as the formula; one
    // further off is the model's own and kept, said once. Decided on the host from the stored
    // values, so the table is uploaded once, as any other.
    {
        std::optional<torch::Tensor> exact_f32;
        if (!device.is_meta() && f.get("rope.inv_freq")) {
            auto stored = f.materialize("rope.inv_freq").to(torch::kFloat64);
            const int64_t n = fb::numel(stored).value();
            auto exact = torch::pow(torch::full({n}, 10000.0, torch::kFloat64),
                                    -torch::arange(n, torch::kFloat64) / static_cast<double>(n));
            const double worst = n ? ((stored.reshape({-1}) - exact).abs() / exact).max().item<double>() : 0.0;
            if (worst > 1e-6 && worst <= 1.0 / 256.0) {
                spdlog::info("[minimax-h3] rope.inv_freq is a rounded 10000^(-k/{}) (worst {:.2e} relative): "
                             "the exact values are used", n, worst);
                exact_f32 = fb::reshape(exact.to(torch::kFloat32), fb::shape(stored));
            } else if (worst > 1.0 / 256.0) {
                spdlog::warn("[minimax-h3] rope.inv_freq is not 10000^(-k/{}) (worst {:.2e} relative): "
                             "the checkpoint's own values are used", n, worst);
            }
        }
        if (exact_f32) {
            h2d_bytes += static_cast<std::size_t>(fb::numel(*exact_f32).value() * exact_f32->element_size());
            bind_inference_tensor(rope_inv_freq, transfer_prepared_tensor(*exact_f32, device));
            ++loaded;
        } else {
            put(rope_inv_freq, "rope.inv_freq", torch::kFloat32);
        }
    }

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
    put_lin(video_out, "final_layer.video_out", torch::kFloat32);   // (the fp32 island, as the patch projections)
    put_lin(audio_out, "final_layer.audio_out", torch::kFloat32);

    spdlog::info("[minimax-h3] loaded {} tensors ({} quantized layers, {} missing) "
                 "onto {} — {} blocks, hidden {}, ffn {} | ordinary H2D {:.1f} MiB "
                 "staged/submitted in {:.0f} ms",
                 loaded, quantised, missing, device.str(), cfg_.num_layers,
                 cfg_.hidden, cfg_.ffn, h2d_bytes / (1024.0 * 1024.0), h2d_ms);
    if (missing > 0)
        throw std::runtime_error("minimax-h3: " + std::to_string(missing) +
                                 " tensors missing from the checkpoint");
}

std::vector<std::array<int64_t, 2>> MinimaxH3Pack::text_runs(const torch::Tensor& text_tags, int64_t text_len) {
    // {end, tag} per run. Text rows carry per-token modality tags: a vision block's pad rows (tag 0 in the
    // encoder's presentation) are video, everything else text.
    std::vector<std::array<int64_t, 2>> runs;
    if (text_len <= 0) return runs;
    if (!text_tags.defined() || fb::numel(text_tags).value() != text_len) return {{text_len, kTagText}};
    auto host = text_tags.to(torch::kCPU).contiguous().to(torch::kLong);
    const auto* t = host.data_ptr<int64_t>();
    const auto tag_of = [&](int64_t i) -> int64_t { return t[i] == 0 ? kTagVideo : kTagText; };
    for (int64_t i = 0; i < text_len;) {
        int64_t j = i + 1;
        while (j < text_len && tag_of(j) == tag_of(i)) ++j;
        runs.push_back({j, tag_of(i)});
        i = j;
    }
    return runs;
}

MinimaxH3Pack MinimaxH3Pack::build(const MinimaxH3Config& cfg,
                                   const torch::Tensor& text_tags, Dim text_len,
                                   Dim lat_t, Dim lat_h, Dim lat_w,
                                   Dim audio_t,
                                   const std::vector<int64_t>& keyframe_frames,
                                   int64_t frame_count, torch::Device device,
                                   const std::vector<std::array<Dim, 2>>& ref_grids,
                                   const std::vector<Dim>& text_run_ends) {
    MinimaxH3Pack p;
    // (sizes in contents -- positions, tags -- need no guard: S1)
    const auto n = [](const Dim& d) { return d.scalar().as_scalar_argument(); };
    const auto frame_rows = plan::floordiv(lat_h, cfg.patch_h) * plan::floordiv(lat_w, cfg.patch_w);
    // Contiguous runs of uniform (t_class, tag), in pack order; an empty run is none, and a run like the one
    // before it joins it. The text span is the only one that can split, and only where a vision block's pad
    // tokens change the tag.
    const auto add_segment = [&](const Dim& start, const Dim& stop, int64_t t_class, int64_t tag) {
        if (!(stop > start)) return;
        if (!p.segments.empty() && p.segments.back().t_class == t_class && p.segments.back().tag == tag)
            p.segments.back().stop = stop;
        else
            p.segments.push_back({start, stop, t_class, tag});
    };

    // --- text: the video timestep, per-run modality tags ---
    const auto runs = text_runs(text_tags, n(text_len));
    if (!text_run_ends.empty() && text_run_ends.size() != runs.size())
        throw std::logic_error("minimax-h3: the declared text runs are not the prompt's");
    Dim start = 0;
    for (std::size_t i = 0; i < runs.size(); ++i) {
        const Dim end = !text_run_ends.empty() ? text_run_ends[i] : i + 1 == runs.size() ? text_len : Dim(runs[i][0]);
        if (n(end) != runs[i][0]) throw std::logic_error("minimax-h3: the declared text runs are not the prompt's");
        add_segment(start, end, kTVideo, runs[i][1]);
        start = end;
    }
    p.text_len = text_len;

    // --- fl2va keyframe conditioning rows ---
    for (int64_t pixel_index : keyframe_frames) {
        if (pixel_index != 0 && !(frame_count > 0 && pixel_index == frame_count - 1))
            throw std::runtime_error(
                "minimax-h3: only the first and last frame can anchor a keyframe "
                "(asked for pixel index " + std::to_string(pixel_index) + " of " +
                std::to_string(frame_count) + ")");
        p.cond_rows += frame_rows;
    }
    // --- ref2va reference pictures: one block each, on the picture's own grid ---
    for (const auto& grid : ref_grids) {
        const auto rows = plan::floordiv(grid[0], cfg.patch_h) * plan::floordiv(grid[1], cfg.patch_w);
        p.cond_rows += rows;
        p.ref_rows += rows;
    }
    p.has_visual_cond = p.cond_rows > 0;
    add_segment(text_len, text_len + p.cond_rows, kTVisualCond, kTagVideo);

    // --- target audio, then target video: always the last two segments ---
    p.audio_start = text_len + p.cond_rows;
    p.audio_rows = audio_t * 2;
    add_segment(p.audio_start, p.audio_start + p.audio_rows, kTAudio, kTagAudio);
    p.video_start = p.audio_start + p.audio_rows;
    p.video_rows = lat_t * frame_rows;
    add_segment(p.video_start, p.video_start + p.video_rows, kTVideo, kTagVideo);

    p.total   = p.text_len + p.cond_rows + p.audio_rows + p.video_rows;
    p.lat_t   = lat_t;
    p.lat_h   = lat_h;
    p.lat_w   = lat_w;
    p.audio_t = audio_t;

    const auto lo = torch::TensorOptions().dtype(torch::kLong);
    if (device.is_meta()) {
        p.position_ids = fb::empty({p.total, 3}, torch::TensorOptions().dtype(torch::kFloat64).device(device));
        p.mod_tag = fb::empty({p.total}, lo.device(device));
        p.t_class = fb::empty({p.total}, lo.device(device));
        return p;
    }

    // Positions. References pack between the text and the targets, one time unit each, so the target
    // timeline (and a keyframe's anchor on it) starts after them.
    const double origin = static_cast<double>(n(text_len)) + static_cast<double>(ref_grids.size());
    auto [frame, w_axis] = frame_grid(n(lat_h), n(lat_w), cfg.patch_h, cfg.patch_w);
    const double w_low  = w_axis[0].item<double>();
    const double w_high = w_axis[fb::raw_size(w_axis, 0) - 1].item<double>();
    std::vector<torch::Tensor> pos;
    auto g = torch::zeros({n(text_len), 3}, torch::TensorOptions().dtype(torch::kFloat64));
    g.index_put_({torch::indexing::Slice(), 0},
                 torch::arange(n(text_len), torch::TensorOptions().dtype(torch::kFloat64)));
    pos.push_back(g);
    // The first frame anchors at t = text_len; the last anchors at the END of the video span minus one
    // rescale step, so the model reads it as temporally coincident with the final latent frame rather than
    // as one frame past it.
    double span_sum = 0.0;
    for (double sp : video_t_spans(n(lat_t))) span_sum += sp;
    for (int64_t pixel_index : keyframe_frames) {
        const double cond_t = pixel_index == 0 ? origin : origin + span_sum - kFrameRescale;
        auto kg = nn::construction_empty({fb::raw_size(frame, 0), 3}, torch::TensorOptions().dtype(torch::kFloat64));
        kg.index_put_({torch::indexing::Slice(), 0}, cond_t);
        kg.index_put_({torch::indexing::Slice(), torch::indexing::Slice(1, 3)}, frame);
        pos.push_back(kg);
    }
    // A reference: all its rows at the block's place on the time axis, on its own area-normalised grid.
    for (std::size_t i = 0; i < ref_grids.size(); ++i) {
        auto ref_frame = frame_grid(n(ref_grids[i][0]), n(ref_grids[i][1]), cfg.patch_h, cfg.patch_w).first;
        auto rg = nn::construction_empty({fb::raw_size(ref_frame, 0), 3}, torch::TensorOptions().dtype(torch::kFloat64));
        rg.index_put_({torch::indexing::Slice(), 0}, static_cast<double>(n(text_len)) + static_cast<double>(i));
        rg.index_put_({torch::indexing::Slice(), torch::indexing::Slice(1, 3)}, ref_frame);
        pos.push_back(rg);
    }
    pos.push_back(audio_grid(origin, n(audio_t), w_low, w_high));
    pos.push_back(video_grid(n(lat_t), frame, origin));
    p.position_ids = torch::cat(pos);   // stays on the host; rope moves it once
    // The per-row maps, from the runs.
    std::vector<int64_t> tags(static_cast<std::size_t>(n(p.total)), kTagText), tcls(tags.size(), kTVideo);
    for (const auto& sg : p.segments)
        for (int64_t r = n(sg.start); r < n(sg.stop); ++r) {
            tags[static_cast<std::size_t>(r)] = sg.tag;
            tcls[static_cast<std::size_t>(r)] = sg.t_class;
        }
    p.mod_tag = transfer_prepared_tensor(torch::tensor(tags, lo), device);
    p.t_class = transfer_prepared_tensor(torch::tensor(tcls, lo), device);
    return p;
}

// ---------------------------------------------------------------------------
torch::Tensor minimax_h3_patchify_video(const torch::Tensor& latent,
                                        const MinimaxH3Config& cfg) {
    const auto b = fb::dim(latent, 0), c = fb::dim(latent, 1);
    const int64_t pt = cfg.patch_t, ph = cfg.patch_h, pw = cfg.patch_w;
    const auto t = plan::floordiv(fb::dim(latent, 2), pt), h = plan::floordiv(fb::dim(latent, 3), ph),
               w = plan::floordiv(fb::dim(latent, 4), pw);
    auto x = fb::reshape(latent, {b, c, t, pt, h, ph, w, pw});
    x = x.permute({0, 2, 4, 6, 1, 3, 5, 7});          // nctrhpwq -> nthwcrpq
    return fb::reshape(x, {b * t * h * w, c * pt * ph * pw});
}

torch::Tensor minimax_h3_unpatchify_video(const torch::Tensor& rows,
                                          const Dim& t, const Dim& h, const Dim& w,
                                          const MinimaxH3Config& cfg) {
    const int64_t c = cfg.latents_dim;
    const int64_t pt = cfg.patch_t, ph = cfg.patch_h, pw = cfg.patch_w;
    const auto batch = plan::floordiv(fb::numel(rows), t * h * w * (c * pt * ph * pw));
    auto x = fb::reshape(rows, {batch, t, h, w, c, pt, ph, pw});
    x = x.permute({0, 4, 1, 5, 2, 6, 3, 7});          // nthwcrpq -> nctrhpwq
    return fb::reshape(x, {batch, c, t * pt, h * ph, w * pw});
}

torch::Tensor minimax_h3_pack_audio(const torch::Tensor& latent) {
    // [1, C, ch, T] -> [ch*T, C], channel-major (ch0 t0..T-1, then ch1).
    const auto c = fb::dim(latent, 1), ch = fb::dim(latent, 2), t = fb::dim(latent, 3);
    return fb::reshape(latent[0].permute({1, 2, 0}), {ch * t, c});
}

torch::Tensor minimax_h3_unpack_audio(const torch::Tensor& rows) {
    constexpr int64_t ch = MinimaxH3Geom::kAudioChannels;
    const auto t = plan::floordiv(fb::dim(rows, 0), ch);
    return fb::reshape(rows, {ch, t, fb::dim(rows, -1)}).permute({2, 0, 1}).unsqueeze(0);
}

// ---------------------------------------------------------------------------
std::pair<torch::Tensor, torch::Tensor>
MinimaxH3DiTImpl::forward(const torch::Tensor& video_latent,
                          const torch::Tensor& audio_latent,
                          const torch::Tensor& cond_rows,
                          const torch::Tensor& text_states,
                          const MinimaxH3Pack& pack,
                          const std::vector<torch::Tensor>& rope,
                          double sigma_v, double shift_v, double shift_a, bool audio_kept) {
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
    // A kept sound is handed over clean, in its own scale, and its rows read
    // the conditioning timestep.
    auto audio_in = (!audio_kept && a_scale != 1.0 && sigma_v > 0.0)
        ? audio_latent * (sig_a / sigma_v)
        : audio_latent;
    double t_by_class[4] = {
        t_v, audio_kept ? std::max(t_a, MinimaxH3Geom::kAudioCondTimestep) : t_a,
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

    auto t_vals = transfer_prepared_tensor(torch::tensor(unique_t,
                                torch::TensorOptions().dtype(torch::kFloat32)), device);
    auto t_emb = t_embed(t_vals);                       // [M, t_dim]

    // CURVE-MODE adaLN LoRA input: silu(t_emb) in the ORIGINAL 2688-dim space,
    // one row per timestep row, linearly interpolated out of the shipped grid.
    // Only built when an adaLN LoRA is actually attached — it is pure overhead
    // otherwise, and the grid is not loaded at all in that case.
    torch::Tensor silu_temb;
    if (adaln_curve_grid_.defined() && fb::numel(adaln_curve_grid_) > 0) {
        const int64_t n = fb::raw_size(adaln_curve_grid_, 0);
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
        silu_temb = transfer_prepared_tensor(torch::stack(rows), device);      // [M, 2688]
    }

    // Per-SEGMENT modulation row. The adaLN output is laid out
    // [timestep_row * modalities + modality], and every row of a segment shares
    // both — so one index per run, resolved on the host, replaces a per-token
    // gather of six [S, hidden] tensors per block.
    std::vector<H3RowSegment> segs;
    segs.reserve(pack.segments.size());
    for (const auto& sg : pack.segments)
        segs.push_back({sg.start, sg.stop, row_of[static_cast<std::size_t>(sg.t_class)] * 3 + sg.tag});

    // ---- embed -----------------------------------------------------------
    auto video_rows = minimax_h3_patchify_video(video_latent.to(torch::kFloat32), cfg_);
    auto audio_rows = minimax_h3_pack_audio(audio_in.to(torch::kFloat32));
    auto all_video_rows = cond_rows.defined() && fb::numel(cond_rows) > 0
        ? torch::cat({cond_rows.to(torch::kFloat32), video_rows}, 0)
        : video_rows;

    auto video_embed = video_patch_proj->forward(all_video_rows).to(dtype);
    auto audio_embed = audio_patch_proj->forward(audio_rows).to(dtype);

    auto h = fb::empty({pack.total, cfg_.hidden}, torch::TensorOptions().dtype(dtype).device(device));
    // (each span written in place: a copy into a narrowed view is what index_put_ with a slice did)
    fb::narrow(h, 0, 0, pack.text_len).copy_(text_states);
    if (pack.cond_rows > 0)
        fb::narrow(h, 0, pack.text_len, pack.cond_rows).copy_(fb::narrow(video_embed, 0, 0, pack.cond_rows));
    fb::narrow(h, 0, pack.audio_start, pack.audio_rows).copy_(audio_embed);
    fb::narrow(h, 0, pack.video_start, pack.video_rows).copy_(fb::narrow(video_embed, 0, pack.cond_rows, pack.video_rows));

    // ---- blocks ----------------------------------------------------------
    const auto row_map = seg_row_map(segs, pack.total, device);
    // Tells Veda (h3_veda.hpp) which DiT block is running, and that none is
    // once the loop is left by any path -- a skip, a cancel, an exception.
    struct VedaBlock {
        foxburrow::H3VedaCtx* ctx = foxburrow::current_h3_veda();
        void set(int block) const { if (ctx) ctx->layer = block; }
        ~VedaBlock() { if (ctx) ctx->layer = -1; }
    } veda_block;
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
            veda_block.set(0);
            h = blocks_[0]->forward(h, t_emb, segs, rope, row_map, silu_temb);
            auto first_residual = h - in0;
            in0 = torch::Tensor{};   // not held through the other blocks
            auto after0 = h;
            if (fb->decide_skip(first_residual)) {
                h = after0 + fb->cur().forecast(fb->step, fb->taylor_order);
            } else {
                run_blocks(nullptr, 1, static_cast<std::size_t>(n_blocks), [&](std::size_t i) {
                    foxburrow::throw_if_cancelled();
                    if (pf0) pf0->block = static_cast<int>(i);
                    veda_block.set(static_cast<int>(i));
                    // (block 1's input is after0, which the cache keeps)
                    h = blocks_[i]->forward(h, t_emb, segs, rope, row_map, silu_temb, /*consume_input=*/i > 1);
                });
                fb->cur().push_computed(h - after0, fb->step, fb->taylor_order);
            }
        } else {
            auto* pf = foxburrow::current_h3_attn_profile();
            run_blocks(nullptr, 0, blocks_.size(), [&](std::size_t i) {
                foxburrow::throw_if_cancelled();   // ~95 ms granularity — see below
                const auto bi = static_cast<int>(i);
                if (pf) pf->block = bi;
                veda_block.set(bi);
                h = blocks_[i]->forward(h, t_emb, segs, rope, row_map, silu_temb, /*consume_input=*/true);
            });
        }
    } else {
        // Block streaming. Each block's four linears land on a dedicated copy
        // stream while the compute stream runs the previous block, so the PCIe
        // transfer hides behind arithmetic instead of serialising with it.
        const int N = cfg_.num_layers;
        if (!prefetch_) {
            prefetch_ = std::make_shared<BlockPrefetcher>(device_, dtype_);
            TORCH_CHECK(stream_host_, "h3-dit: missing prepared streaming source");
            prefetch_->configure_host(stream_host_.get(), /*mapper=*/{});
            prefetch_->configure_lookahead(0, cfg_.prefetch_depth);
        }
        prefetch_->reset();
        const int D = std::min(prefetch_->lookahead(), N);

        // STREAMED First-Block-Cache. The resident path's skip could not be
        // copied blind: every prefetch_via_loader("h3-block", ) is paired with exactly one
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
            prefetch_->prefetch_via_loader("h3-block", [this, j] { load_block(j); });

        for (int i = 0; i < N; ++i) {
            // PER-BLOCK cancel poll, not per-step. A step at 1024x1024 is ~14.6 s
            // but a block is ~95 ms, so this is the difference between a cancel
            // landing in a blink and one the user watches for a quarter minute.
            // `h` is the running hidden state and is consistent between blocks,
            // and the whole tensor is discarded on unwind anyway.
            foxburrow::throw_if_cancelled();
            prefetch_->wait_for_next();
            if (auto* profile = foxburrow::current_h3_attn_profile()) profile->block = i;
            veda_block.set(i);
            if (fb_on && i == 0) {
                const auto in0 = h;   // this scope's alone: gone before block 1
                h = blocks_[0]->forward(h, t_emb, segs, rope, row_map, silu_temb);
                after0 = h;
                fb_skipped = fbs->decide_skip(h - in0);
                free_block(0);
                if (fb_skipped) break;   // nothing else scheduled; queue is even
                for (int j = 1; j <= std::min(D, N - 1); ++j)
                    prefetch_->prefetch_via_loader("h3-block", [this, j] { load_block(j); });
                continue;
            }
            // (with the cache on, block 1's input is after0, which it keeps)
            h = blocks_[static_cast<std::size_t>(i)]->forward(h, t_emb, segs, rope, row_map, silu_temb,
                                                              /*consume_input=*/!(fb_on && i == 1));
            if (i + D < N) {
                const int nx = i + D;
                prefetch_->prefetch_via_loader("h3-block", [this, nx] { load_block(nx); });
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
                fbs->cur().push_computed(h - after0, fbs->step, fbs->taylor_order);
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
    //
    // The head treats each row on its own, so it runs kH3RowChunk rows at a
    // time: whole, the fp32 copy, its product and its sum were three tensors
    // of twice the running state's size each (4 GiB at 146k tokens).
    auto normed = rms_norm_w(h, final_norm_w, cfg_.final_norm_eps);
    h = torch::Tensor{};
    const auto head = [&](nn::Linear& out, const Dim& start, const Dim& rows, int64_t row) {
        const auto gain = 1.0 + scale[row].to(torch::kFloat32);
        const auto offset = shift[row].to(torch::kFloat32);
        const auto run = [&](const Dim& at, const Dim& count) {
            return out->forward(fb::narrow(normed, 0, start + at, count).to(torch::kFloat32) * gain + offset);
        };
        if (rows <= kH3RowChunk) return run(Dim(0), rows);
        torch::Tensor result;
        fb::plan_chunks("h3_head", rows, kH3RowChunk, [&](const Dim& at, const Dim& count) {
            const auto part = run(at, count);
            if (!result.defined()) result = fb::empty({rows, fb::dim(part, 1)}, part.options());
            fb::narrow(result, 0, at, count).copy_(part);
        });
        return result;
    };
    auto v = head(video_out, pack.video_start, pack.video_rows, vrow);
    auto a = head(audio_out, pack.audio_start, pack.audio_rows, arow);

    auto video_o = minimax_h3_unpatchify_video(v, pack.lat_t,
                                               plan::floordiv(pack.lat_h, cfg_.patch_h),
                                               plan::floordiv(pack.lat_w, cfg_.patch_w), cfg_);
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
    if (audio_kept)
        return { -video_o.to(video_latent.scalar_type()), torch::zeros_like(audio_latent) };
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
// A module is found by its name in ONE spelling (lora_canon_module), and a
// low-rank pair by lora_down_stem / lora_up_key: lora_keys.hpp, shared with
// the other loaders and the registry's classifier.

torch::Tensor minimax_h3_curve_grid_from_dit(const WeightSource& f) {
    if (!f.get("adaln_basis") || !f.get("adaln_mean") || !f.get("adaln_t_table")) return {};
    auto table = f.materialize("adaln_t_table").to(torch::kFloat32);   // [grid, 8]
    auto basis = f.materialize("adaln_basis").to(torch::kFloat32);     // [8, 2688]
    auto mean  = f.materialize("adaln_mean").to(torch::kFloat32);      // [2688]
    if (fb::rank(table) != 2 || fb::rank(basis) != 2 || fb::rank(mean) != 1 || fb::raw_size(table, 1) != fb::raw_size(basis, 0)
        || fb::raw_size(basis, 1) != fb::raw_size(mean, 0))
        throw std::runtime_error("minimax-h3: adaln_basis/adaln_mean/adaln_t_table do not fit together");
    return mean.unsqueeze(0) + fb::matmul(table, basis);
}

MinimaxH3DiTImpl::~MinimaxH3DiTImpl() = default;

// Install one block's four quantised linears. Dispatches on the STORED DTYPE,
// exactly as the bulk loader does, so a streamed block is byte-identical to a
// resident one in either format.
void MinimaxH3DiTImpl::load_block(int i) {
    TORCH_CHECK(stream_host_, "h3-dit: streamed execution requires a prepared host master");
    torch::NoGradGuard ng;
    // A streamed block is still WEIGHTS. Its bytes outlive the allocation that
    // made them -- the block is read by every step until it is freed again --
    // so inheriting the enclosing stage's Transient lifetime would put them in
    // a lane band that resets at the stage boundary.
    fb::LifetimeScope _fb_weights(fb::Lifetime::Weights);
    const WeightSource f{*stream_host_};
    const std::string p = "blocks." + std::to_string(i) + ".";
    auto& b = blocks_[static_cast<std::size_t>(i)];

    // Measure host staging/submission. BlockPrefetcher records the completion
    // event after this callback; return does not claim DMA has completed.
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
            // GROUPED INT8 -- MUST mirror put_lin's branch (same reasoning as the
            // FP8 mirror below: this dispatch is separate and a block streamed
            // through it must land on the same arithmetic).
            const auto spec = grouped_int8_spec_of(f, base, we->shape.at(1), srl->shape.at(1), l->in_features_);
            auto qd   = transfer_prepared_tensor(f.materialize(base + ".weight"), device_);
            auto srel = transfer_prepared_tensor(f.materialize(base + ".weight_s_rel"), device_);
            auto sch  = transfer_prepared_tensor(f.materialize(base + ".weight_s_channel").to(torch::kFloat32), device_);
            torch::Tensor cb;
            if (f.get(base + ".weight_codebook"))
                cb = transfer_prepared_tensor(f.materialize(base + ".weight_codebook").to(torch::kFloat32), device_);
            l->use_w4a8(std::move(qd), std::move(srel), std::move(sch),
                        std::move(cb), spec.group, spec.convrot);
        } else if (we && se && se2 && we->dtype == "U8"
            && foxburrow::nvfp4::has_nvfp4_tensorcores(device_)) {
            l->use_nvfp4(transfer_prepared_tensor(f.materialize(base + ".weight"), device_),
                         transfer_prepared_tensor(f.materialize(base + ".weight_scale"), device_),
                         transfer_prepared_tensor(f.materialize(base + ".weight_scale_2").to(torch::kFloat32), device_));
        } else if (we && se && we->dtype == "I8"
                   && foxburrow::int8cr::has_int8_tensorcores(device_)) {
            l->use_int8_convrot(transfer_prepared_tensor(f.materialize(base + ".weight"), device_),
                                transfer_prepared_tensor(f.materialize(base + ".weight_scale").to(torch::kFloat32), device_),
                                convrot_group_of(f, base));
        } else if (we && se && we->dtype == "F8_E4M3") {
            // MUST mirror put_lin's FP8 branch. This dispatch is separate, and a
            // checkpoint that mixes NVFP4 and FP8 within one block streams through
            // HERE -- the plain fallback below would reinterpret E4M3 bytes as
            // bf16, which loads without error and renders noise.
            const float sc8 = f.materialize(base + ".weight_scale")
                                  .to(torch::kFloat32).item<float>();
            l->weight_fp8        = transfer_prepared_tensor(f.materialize(base + ".weight"), device_);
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
            bind_inference_tensor(l->weight, transfer_prepared_tensor(f.materialize(base + ".weight").to(dtype_), device_));
        }
    };
    put_one(b->attn->qkv_proj, p + "attn.qkv_proj");
    put_one(b->attn->out_proj, p + "attn.out_proj");
    put_one(b->mlp->fc1,       p + "mlp.fc1");
    put_one(b->mlp->fc2,       p + "mlp.fc2");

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
            spdlog::info("[minimax-h3] STREAM H2D job={} attempt={} cuda={}: "
                         "{} blocks, {:.0f} MiB staged/submitted in {:.1f} s "
                         "through the boot transport ring",
                         stage_load_job_id(), stage_load_attempt_id(), device_.index(),
                         n, mib, sec);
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
        bind_inference_tensor(t, at::empty({0}, t.options()));
    };
    for (auto* l : {&b->attn->qkv_proj, &b->attn->out_proj, &b->mlp->fc1, &b->mlp->fc2}) {
        drop((*l)->weight_fp4);
        drop((*l)->weight_scale_blocked);
        drop((*l)->weight_scale_plain);
        drop((*l)->weight_scale_2);
        drop((*l)->weight_scale);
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
    for (auto* layer : {&condition_proj, &video_patch_proj, &audio_patch_proj, &video_out, &audio_out})
        (*layer)->loras.clear();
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
        adaln_map[lora_canon_module("blocks." + std::to_string(i) + ".adaln_proj.linear")] =
            &blocks_[static_cast<std::size_t>(i)]->adaln_proj;
    }
    adaln_map[lora_canon_module("final_layer.adaln_proj.linear")] = &final_adaln;
    int adaln_hits = 0;

    std::unordered_map<std::string, nn::Linear*> map;
    auto add = [&](const std::string& name, nn::Linear& l) { map[lora_canon_module(name)] = &l; };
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
    // The rest of the model's linears, by the names ComfyUI gives them (its
    // LoRA key map takes every "<module>.weight" of the model): the patch and
    // text projections in, and the two heads out. The projections of the
    // latents and both heads are the checkpoint's fp32 island, so an adapter
    // on one of them is held in fp32 too. (The time embedder is not here: the
    // curve-form checkpoint has none, and the adaLN adapters above are how a
    // LoRA reaches the modulation.)
    std::unordered_set<nn::Linear*> fp32_layers;
    add("condition_proj", condition_proj);
    for (auto [name, layer] : std::initializer_list<std::pair<const char*, nn::Linear*>>{
             {"video_patch_proj", &video_patch_proj}, {"audio_patch_proj", &audio_patch_proj},
             {"final_layer.video_out", &video_out}, {"final_layer.audio_out", &audio_out}}) {
        add(name, *layer);
        fp32_layers.insert(layer);
    }

    int applied = 0, unmatched = 0, skipped = 0;
    std::unordered_set<std::string> plain_stems;
    for (const auto& key : f.keys()) {
        const std::string base = lora_down_stem(key);
        if (base.empty()) continue;
        auto up = lora_up_key([&f](const std::string& k) { return static_cast<bool>(f.get(k)); }, base);
        if (!up) continue;
        const bool extra_terms = lora_stem_needs_base(f, base) || f.get(base + ".lora_mid.weight");

        // adaLN first: its keys would never match the at-output map anyway, but
        // routing them explicitly keeps `unmatched` meaningful. An adaLN
        // adapter is evaluated as a low-rank CURVE; a DoRA magnitude or Tucker
        // mid on it has no curve form, so it is named and not applied.
        if (auto ait = adaln_map.find(lora_canon_module(base)); ait != adaln_map.end()) {
            plain_stems.insert(base);
            if (extra_terms)
                spdlog::warn("[minimax-h3] lora {}: adaLN adapter carries a DoRA magnitude or "
                             "Tucker mid, which curve mode cannot apply; using its low-rank "
                             "factors only", base);
            if (!adaln_curve_grid.defined() || fb::numel(adaln_curve_grid).value() == 0) {
                spdlog::warn("[minimax-h3] lora {}: adaLN adapter present but no "
                             "silu(t_emb) curve grid is loaded; SKIPPED. The pruned "
                             "checkpoint cannot evaluate it without one.", base);
                ++skipped;
                continue;
            }
            auto A = transfer_prepared_tensor(f.materialize(key).to(dtype), device);      // [r, 2688]
            auto B = transfer_prepared_tensor(f.materialize(*up).to(dtype), device);      // [out, r]
            if (fb::rank(A) != 2 || fb::rank(B) != 2 || fb::raw_size(A, 0) != fb::raw_size(B, 1)
                || fb::raw_size(A, 1) != fb::raw_size(adaln_curve_grid, 1)) {
                spdlog::warn("[minimax-h3] lora {}: adaLN shape mismatch "
                             "(A {}x{}, B {}x{}, grid width {}); skipped", base,
                             fb::raw_size(A, 0), fb::raw_size(A, 1), fb::raw_size(B, 0), fb::raw_size(B, 1),
                             fb::raw_size(adaln_curve_grid, 1));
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

        // A DoRA magnitude makes the delta depend on W, and a Tucker mid is a
        // third factor: the full-delta pass below owns both (and names why a
        // base-dependent one cannot run on a rotated layer).
        if (extra_terms) continue;

        auto it = map.find(lora_canon_module(base));
        if (it == map.end()) { plain_stems.insert(base); ++unmatched; continue; }

        nn::Linear& lin = *it->second;
        const auto factor_dtype = fp32_layers.count(it->second) ? torch::kFloat32 : dtype;
        auto A = transfer_prepared_tensor(f.materialize(key).to(factor_dtype), device);      // [r, in]
        auto B = transfer_prepared_tensor(f.materialize(*up).to(factor_dtype), device);      // [out, r]
        // Shape gate. At-output LoRA adds into the GEMM's result, so a B whose
        // rows do not match the layer's output width would either throw deep in
        // the forward or, worse, broadcast. Factors that do not fit the
        // low-rank form are NOT marked plain: the full-delta pass reconstructs
        // them against the layer's shape, and names them if it cannot.
        if (fb::rank(A) != 2 || fb::rank(B) != 2 || fb::raw_size(A, 0) != fb::raw_size(B, 1) ||
            fb::raw_size(B, 0) != lin->out_features_) continue;
        plain_stems.insert(base);

        // alpha/rank is the conventional extra factor. These turbo files declare
        // "W_eff = W + lora_B @ lora_A" in their metadata and ship no alpha, so
        // the scale is the caller's weight unmodified.
        float s = scale;
        if (f.get(base + ".alpha")) {
            const float alpha = f.materialize(base + ".alpha").to(torch::kFloat32).item<float>();
            s *= alpha / static_cast<float>(fb::raw_size(A, 0));
        }

        nn::LinearImpl::LoraRec rec;
        rec.A = A;
        rec.B = B;
        rec.scale = s;
        lin->loras.push_back(std::move(rec));
        ++applied;
    }

    // Every other adapter type (LyCORIS LoHa/LoKr/GLoRA/OFT/BOFT/IA3/full,
    // DoRA, LoCon/Tucker) attaches as a full-delta record. adaLN adapters are
    // low-rank curve adapters only, so their stems never reach this pass.
    const int lyco = apply_full_delta_loras(f, scale, device, dtype, plain_stems,
        [&](const std::string& stem) -> nn::Linear* {
            if (adaln_map.count(lora_canon_module(stem))) return nullptr;
            auto it = map.find(lora_canon_module(stem));
            // (a full delta is built in the model's dtype: not for the fp32 layers)
            return it == map.end() || fp32_layers.count(it->second) ? nullptr : it->second;
        }, "minimax-h3", unmatched);
    applied += lyco;

    if (adaln_hits > 0) adaln_curve_grid_ = adaln_curve_grid;
    spdlog::info("[minimax-h3] LoRA: {} modules attached ({} adaLN curve-mode, {} full-delta), "
                 "{} unmatched, {} skipped (scale {:.3f})",
                 applied, adaln_hits, lyco, unmatched, skipped, scale);
    // (Normal for a style, character or motion LoRA, which trains the blocks'
    // linears only. A step-distilled one co-adapts its backbone and modulation,
    // and applied without its adaLN adapters leaves a structured artefact on
    // every generated frame.)
    if (adaln_hits == 0)
        spdlog::info("[minimax-h3] LoRA carries no adaLN adapters");
    if (applied == 0)
        spdlog::warn("[minimax-h3] LoRA matched NOTHING — check the key convention");
    return applied;
}

}  // namespace foxburrow
