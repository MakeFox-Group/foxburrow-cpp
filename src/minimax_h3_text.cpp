#include "foxburrow/rope_ops.hpp"
#include "foxburrow/block_prefetcher.hpp"   // run_blocks: the layer stack as a plan repeat
#include "foxburrow/plan_access.hpp"
#include "foxburrow/weights.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/attention_plan.hpp"
#include "foxburrow/minimax_h3_text.hpp"
#include "foxburrow/weight_transfer.hpp"
#include "foxburrow/module_load.hpp"
#include "foxburrow/meta_allocation_trace.hpp"

#include "foxburrow/cuda_arena.hpp"   // LifetimeScope -- weights are not Transient
#include "foxburrow/nvfp4.hpp"
#include "foxburrow/nvfp4_native.hpp"

#include <ATen/ATen.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>
#include <optional>

namespace foxburrow {

namespace {

using torch::indexing::Slice;

// Final weights have a separately declared contiguous layout. Exclude those
// allocations from the metadata load-workspace trace, while retaining every
// Workspace allocation used to transform packed scales.
template <typename Allocate>
torch::Tensor allocate_h3_weight(torch::Device device, Allocate&& allocate) {
    std::optional<MetaAllocationTracePause> pause;
    if (device.is_meta() && fb::LifetimeScope::current() == fb::Lifetime::Weights)
        pause.emplace();
    return allocate();
}

torch::Tensor upload_h3_weight(const torch::Tensor& source, torch::Device device) {
    return allocate_h3_weight(device, [&] { return upload_weight_tensor(source, device); });
}

torch::Tensor layer_norm_affine(const torch::Tensor& x, const torch::Tensor& w,
                                const torch::Tensor& b, double eps) {
    // (on Meta: the installed native_layer_norm kernel, CUDA's allocations; meta_operator_plan.cpp)
    return at::layer_norm(x, {fb::raw_size(x, -1)}, w, b, eps, /*cudnn_enable=*/true);
}


}  // namespace

// ---------------------------------------------------------------------------
std::vector<torch::Tensor> minimax_h3_mrope(const torch::Tensor& position_ids,
                                            int64_t head_dim, double theta,
                                            const std::vector<int64_t>& rope_dims,
                                            torch::Device dev, c10::ScalarType dt) {
    const int64_t half = head_dim / 2;
    auto num = torch::arange(0, head_dim, 2,
                             torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    auto inv = torch::pow(theta, -(num / static_cast<double>(head_dim)));   // [half]

    auto pos = transfer_prepared_tensor(position_ids.to(torch::kFloat32), dev);                    // [3, T]
    auto freqs = pos.unsqueeze(-1) * inv.view({1, 1, -1});                  // [3, T, half]

    // INTERLEAVED: the T axis owns every slot by default; H and W reclaim the
    // ones at offsets 1 and 2 within their own extent. Block-concatenating the
    // three axes instead rotates the wrong channels by the wrong axis.
    auto inter = freqs.select(0, 0).clone();                                // [T, half]
    for (int axis = 1; axis <= 2; ++axis) {
        const int64_t length = std::min(rope_dims[static_cast<std::size_t>(axis)] * 3, half);
        auto idx = torch::arange(axis, length, 3,
                                 torch::TensorOptions().dtype(torch::kLong).device(dev));
        inter.index_copy_(1, idx, freqs.select(0, axis).index_select(1, idx));
    }
    auto emb = torch::cat({inter, inter}, -1);                              // [T, head_dim]
    return {emb.cos().to(dt), emb.sin().to(dt)};
}

// ---------------------------------------------------------------------------
H3VisionBlockImpl::H3VisionBlockImpl(int64_t hidden, int heads, int64_t intermediate,
                                     double eps)
    : hidden_(hidden), intermediate_(intermediate), heads_(heads), eps_(eps) {
    H3VisionBlockImpl::reset();
}

void H3VisionBlockImpl::reset() {
    qkv  = register_module("qkv",  nn::Linear(hidden_, hidden_ * 3, true));
    proj = register_module("proj", nn::Linear(hidden_, hidden_, true));
    fc1  = register_module("fc1",  nn::Linear(hidden_, intermediate_, true));
    fc2  = register_module("fc2",  nn::Linear(intermediate_, hidden_, true));
    norm1_w = register_parameter("norm1_w", nn::construction_empty({hidden_}));
    norm1_b = register_parameter("norm1_b", nn::construction_empty({hidden_}));
    norm2_w = register_parameter("norm2_w", nn::construction_empty({hidden_}));
    norm2_b = register_parameter("norm2_b", nn::construction_empty({hidden_}));
}

torch::Tensor H3VisionBlockImpl::forward(const torch::Tensor& x_in,
                                         const std::vector<torch::Tensor>& rope) {
    const auto S = fb::dim(x_in, 0);
    const int64_t head_dim = hidden_ / heads_;

    auto h = layer_norm_affine(x_in, norm1_w, norm1_b, eps_);
    // [S, 3*hidden] -> [3, S, heads, head_dim]: the reference reshapes to
    // (S, 3, heads, -1) and permutes, so q/k/v are interleaved PER HEAD.
    auto qkv_t = fb::reshape(qkv->forward(h), {S, 3, heads_, head_dim}).permute({1, 0, 2, 3});
    auto q = qkv_t[0], k = qkv_t[1], v = qkv_t[2];

    auto cos = rope[0].unsqueeze(1);   // [S, 1, head_dim]
    auto sin = rope[1].unsqueeze(1);
    q = apply_split_half_rope(q, cos, sin);
    k = apply_split_half_rope(k, cos, sin);

    // Full attention over the whole image: one frame, one sequence.
    auto o = foxburrow::managed_attention(q.transpose(0, 1).unsqueeze(0),
                                              k.transpose(0, 1).unsqueeze(0),
                                              v.transpose(0, 1).unsqueeze(0));
    o = fb::reshape(o.squeeze(0).transpose(0, 1), {S, hidden_});
    auto x = x_in + proj->forward(o);

    // tanh-approximate GELU here; the MERGERS use the exact one. The reference
    // spells them differently and the difference is real at this width.
    auto m = layer_norm_affine(x, norm2_w, norm2_b, eps_);
    m = fc2->forward(at::gelu(fc1->forward(m), "tanh"));
    return x + m;
}

// ---------------------------------------------------------------------------
H3VisionMergerImpl::H3VisionMergerImpl(int64_t hidden, int64_t merge_dim,
                                       int64_t out_hidden, bool post_shuffle,
                                       double eps)
    : hidden_(hidden), merge_dim_(merge_dim), out_hidden_(out_hidden),
      post_shuffle_(post_shuffle), eps_(eps) {
    H3VisionMergerImpl::reset();
}

void H3VisionMergerImpl::reset() {
    const int64_t nw = post_shuffle_ ? merge_dim_ : hidden_;
    fc1 = register_module("fc1", nn::Linear(merge_dim_, merge_dim_, true));
    fc2 = register_module("fc2", nn::Linear(merge_dim_, out_hidden_, true));
    norm_w = register_parameter("norm_w", nn::construction_empty({nw}));
    norm_b = register_parameter("norm_b", nn::construction_empty({nw}));
}

torch::Tensor H3VisionMergerImpl::forward(const torch::Tensor& x) {
    // The ONE difference between the two merger flavours: whether the norm sees
    // per-patch features or the merged 2x2 block.
    auto h = post_shuffle_ ? layer_norm_affine(x.view({-1, merge_dim_}), norm_w, norm_b, eps_)
                           : layer_norm_affine(x, norm_w, norm_b, eps_).view({-1, merge_dim_});
    return fc2->forward(at::gelu(fc1->forward(h)));
}

// ---------------------------------------------------------------------------
MinimaxH3VisionImpl::MinimaxH3VisionImpl(const MinimaxH3TextConfig& cfg) : cfg_(cfg) {
    MinimaxH3VisionImpl::reset();
}

void MinimaxH3VisionImpl::reset() {
    const int64_t patch_in = 3 * cfg_.temporal_patch * cfg_.patch_size * cfg_.patch_size;
    patch_proj = register_module("patch_proj", nn::Linear(patch_in, cfg_.vis_hidden, true));
    pos_embed_w = register_buffer("pos_embed_w",
        nn::construction_empty({cfg_.num_pos_embed, cfg_.vis_hidden}));
    blocks_.clear();
    for (int i = 0; i < cfg_.vis_depth; ++i)
        blocks_.push_back(register_module("vblock" + std::to_string(i),
            H3VisionBlock(cfg_.vis_hidden, cfg_.vis_heads, cfg_.vis_intermediate,
                          cfg_.vis_eps)));
    merger = register_module("merger",
        H3VisionMerger(cfg_.vis_hidden, cfg_.merge_dim(), cfg_.hidden,
                       /*post_shuffle=*/false, cfg_.vis_eps));
    deepstack_mergers_.clear();
    for (std::size_t i = 0; i < cfg_.deepstack_layers.size(); ++i)
        deepstack_mergers_.push_back(register_module("dsmerger" + std::to_string(i),
            H3VisionMerger(cfg_.vis_hidden, cfg_.merge_dim(), cfg_.hidden,
                           /*post_shuffle=*/true, cfg_.vis_eps)));
}

std::pair<torch::Tensor, std::pair<int64_t, int64_t>>
MinimaxH3VisionImpl::preprocess(const torch::Tensor& image_hwc,
                                const MinimaxH3TextConfig& cfg) {
    constexpr double kMinPixels = 3136.0;
    constexpr double kMaxPixels = 12845056.0;
    const int64_t factor = cfg.patch_size * cfg.merge_size;
    const auto picture = fb::weight_sizes(image_hwc);   // (a host picture: preparation, never traced)
    const double H = static_cast<double>(picture[0]);
    const double W = static_cast<double>(picture[1]);

    auto snap = [&](double v) { return std::llround(v / factor) * factor; };
    int64_t hb = snap(H), wb = snap(W);
    if (static_cast<double>(hb) * static_cast<double>(wb) > kMaxPixels) {
        const double beta = std::sqrt(H * W / kMaxPixels);
        hb = std::max<int64_t>(factor, static_cast<int64_t>(std::floor(H / beta / factor)) * factor);
        wb = std::max<int64_t>(factor, static_cast<int64_t>(std::floor(W / beta / factor)) * factor);
    } else if (static_cast<double>(hb) * static_cast<double>(wb) < kMinPixels) {
        const double beta = std::sqrt(kMinPixels / (H * W));
        hb = static_cast<int64_t>(std::ceil(H * beta / factor)) * factor;
        wb = static_cast<int64_t>(std::ceil(W * beta / factor)) * factor;
    }

    auto img = image_hwc.permute({2, 0, 1}).unsqueeze(0).to(torch::kFloat32);
    img = at::upsample_bilinear2d(img, {hb, wb}, /*align_corners=*/false);
    // Qwen3-VL normalises to [-1, 1]; Qwen2.5-VL's CLIP statistics would be a
    // different, plausible-looking image.
    img = (img.squeeze(0) - 0.5) / 0.5;

    const int64_t gh = hb / cfg.patch_size, gw = wb / cfg.patch_size;
    const int64_t m = cfg.merge_size, p = cfg.patch_size, tp = cfg.temporal_patch;
    // The still frame fills the temporal patch by repetition.
    auto x = img.unsqueeze(0).repeat({tp, 1, 1, 1});               // [tp, 3, hb, wb]
    x = x.reshape({1, tp, 3, gh / m, m, p, gw / m, m, p});
    x = x.permute({0, 3, 6, 4, 7, 2, 1, 5, 8}).contiguous();
    return {x.reshape({gh * gw, 3 * tp * p * p}), {gh, gw}};
}

H3VisionOutput MinimaxH3VisionImpl::forward(const torch::Tensor& patches,
                                            int64_t grid_h, int64_t grid_w) {
    torch::NoGradGuard ng;
    const auto dev = patch_proj->weight.device();
    const auto dt  = patch_proj->weight.scalar_type();
    const int64_t m = cfg_.merge_size;
    const int64_t S = grid_h * grid_w;

    auto x = patch_proj->forward(transfer_prepared_tensor(patches.to(dt), dev));           // [S, 1152]

    // ---- learned positional grid, bilinearly resampled to this image -------
    // The table is a fixed 48x48 grid, so every non-48x48 image needs a real
    // interpolation rather than a lookup.
    const int64_t side = cfg_.grid_per_side();
    auto lin = [&](int64_t n) {
        return n == 1 ? torch::zeros({1}, torch::TensorOptions().dtype(torch::kFloat32).device(dev))
                      : torch::linspace(0.0, static_cast<double>(side - 1), n,
                                        torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    };
    auto hi = lin(grid_h), wi = lin(grid_w);
    auto hf = hi.floor().to(torch::kLong), wf = wi.floor().to(torch::kLong);
    auto hc = (hf + 1).clamp_max(side - 1), wc = (wf + 1).clamp_max(side - 1);
    auto dh = (hi - hf.to(torch::kFloat32)).unsqueeze(1);           // [gh,1]
    auto dw = (wi - wf.to(torch::kFloat32)).unsqueeze(0);           // [1,gw]
    auto gather = [&](const torch::Tensor& r, const torch::Tensor& c) {
        auto idx = (r.unsqueeze(1) * side + c.unsqueeze(0)).reshape({-1});
        return pos_embed_w.index_select(0, idx).to(torch::kFloat32);
    };
    auto pe = gather(hf, wf) * ((1 - dh) * (1 - dw)).reshape({-1, 1})
            + gather(hf, wc) * ((1 - dh) * dw).reshape({-1, 1})
            + gather(hc, wf) * (dh * (1 - dw)).reshape({-1, 1})
            + gather(hc, wc) * (dh * dw).reshape({-1, 1});          // [gh*gw, 1152]
    // Reorder row-major (h, w) into the merge-block order the patches use.
    pe = pe.view({grid_h / m, m, grid_w / m, m, -1})
           .permute({0, 2, 1, 3, 4}).reshape({S, -1});
    x = x + pe.to(dt);

    // ---- 2D rope over the (row, col) of each patch, in merge-block order ---
    const int64_t head_dim = cfg_.vis_hidden / cfg_.vis_heads;
    const int64_t rot = head_dim / 2;                               // per-axis width
    auto ar = [&](int64_t n) {
        return torch::arange(n, torch::TensorOptions().dtype(torch::kLong).device(dev));
    };
    auto rows = (ar(grid_h / m).view({-1, 1, 1, 1}) * m + ar(m).view({1, 1, -1, 1}))
                    .expand({grid_h / m, grid_w / m, m, m}).reshape({-1});
    auto cols = (ar(grid_w / m).view({1, -1, 1, 1}) * m + ar(m).view({1, 1, 1, -1}))
                    .expand({grid_h / m, grid_w / m, m, m}).reshape({-1});
    const int64_t max_hw = std::max(grid_h, grid_w);
    auto num = torch::arange(0, rot, 2,
                             torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    auto inv = torch::pow(10000.0, -(num / static_cast<double>(rot)));
    auto table = torch::outer(
        torch::arange(max_hw, torch::TensorOptions().dtype(torch::kFloat32).device(dev)),
        inv);                                                        // [max_hw, rot/2]
    auto ang = torch::cat({table.index_select(0, rows), table.index_select(0, cols)}, -1);
    auto emb = torch::cat({ang, ang}, -1);                           // [S, head_dim]
    std::vector<torch::Tensor> rope{emb.cos().to(dt), emb.sin().to(dt)};

    // ---- blocks, harvesting DeepStack features on the way -----------------
    H3VisionOutput out;
    out.grid_h = grid_h;
    out.grid_w = grid_w;
    run_blocks(nullptr, 0, blocks_.size(), [&](std::size_t index) {
        const auto i = static_cast<int>(index);
        x = blocks_[index]->forward(x, rope);
        const auto it = std::find(cfg_.deepstack_layers.begin(),
                                  cfg_.deepstack_layers.end(), i);
        if (it != cfg_.deepstack_layers.end()) {
            const auto k = static_cast<std::size_t>(it - cfg_.deepstack_layers.begin());
            out.deepstack.push_back(deepstack_mergers_[k]->forward(x));
        }
    });
    out.merged = merger->forward(x);
    return out;
}

void MinimaxH3VisionImpl::load(const WeightSource& f, torch::Device device,
                               c10::ScalarType dtype) {
    torch::NoGradGuard ng;
    // WEIGHTS, not Transient (section 0.1) -- same rule as load_llm_resident
    // below, and the vision tower loads through the same per-tensor path.
    fb::LifetimeScope _fb_weights(fb::Lifetime::Weights);
    int loaded = 0, missing = 0;
    auto put = [&](torch::Tensor dst, const std::string& key, c10::ScalarType dt) {
        auto e = f.get(key);
        if (!e) { ++missing; spdlog::warn("[h3-vision] missing {}", key); return; }
        bind_inference_tensor(dst, upload_h3_weight(f.materialize_ready(key, dt), device));
        ++loaded;
    };
    {
        // patch_embed is stored as a Conv3d kernel [1152, 3, 2, 16, 16]; its
        // memory layout is already the flattened patch order preprocess()
        // produces, so it flattens straight into a matmul weight.
        auto w = f.materialize("visual.patch_embed.proj.weight");
        bind_inference_tensor(patch_proj->weight,
            upload_h3_weight(w.reshape({fb::weight_sizes(w)[0], -1}).to(dtype), device));
        put(patch_proj->bias, "visual.patch_embed.proj.bias", dtype);
        ++loaded;
    }
    put(pos_embed_w, "visual.pos_embed.weight", dtype);

    auto put_plain_lin = [&](nn::Linear& l, const std::string& base) {
        put(l->weight, base + ".weight", dtype);
        if (l->bias.defined()) put(l->bias, base + ".bias", dtype);
    };
    for (int i = 0; i < static_cast<int>(blocks_.size()); ++i) {
        const std::string p = "visual.blocks." + std::to_string(i) + ".";
        auto& b = blocks_[static_cast<std::size_t>(i)];
        put_plain_lin(b->qkv,  p + "attn.qkv");
        put_plain_lin(b->proj, p + "attn.proj");
        put_plain_lin(b->fc1,  p + "mlp.linear_fc1");
        put_plain_lin(b->fc2,  p + "mlp.linear_fc2");
        put(b->norm1_w, p + "norm1.weight", dtype);
        put(b->norm1_b, p + "norm1.bias",   dtype);
        put(b->norm2_w, p + "norm2.weight", dtype);
        put(b->norm2_b, p + "norm2.bias",   dtype);
    }
    auto put_merger = [&](H3VisionMerger& m, const std::string& base) {
        put_plain_lin(m->fc1, base + ".linear_fc1");
        put_plain_lin(m->fc2, base + ".linear_fc2");
        put(m->norm_w, base + ".norm.weight", dtype);
        put(m->norm_b, base + ".norm.bias",   dtype);
    };
    put_merger(merger, "visual.merger");
    for (std::size_t i = 0; i < deepstack_mergers_.size(); ++i)
        put_merger(deepstack_mergers_[i],
                   "visual.deepstack_merger_list." + std::to_string(i));

    spdlog::info("[h3-vision] loaded {} tensors ({} missing) — {} blocks, {} deepstack",
                 loaded, missing, blocks_.size(), deepstack_mergers_.size());
    if (missing > 0)
        throw std::runtime_error("minimax-h3 vision: " + std::to_string(missing) +
                                 " tensors missing from the checkpoint");
}

// ---------------------------------------------------------------------------
MinimaxH3TextEncoderImpl::MinimaxH3TextEncoderImpl(const MinimaxH3TextConfig& cfg)
    : cfg_(cfg) {
    MinimaxH3TextEncoderImpl::reset();
}

void MinimaxH3TextEncoderImpl::reset() {
    embed_weight_i8 = register_buffer("embed_weight_i8",
        nn::construction_empty({cfg_.vocab, cfg_.hidden}, torch::kInt8));
    embed_scale = register_buffer("embed_scale",
        nn::construction_empty({cfg_.vocab, 1}, torch::kFloat32));
    llm = register_module("llm", Qwen3Model(
        static_cast<int>(cfg_.vocab), static_cast<int>(cfg_.hidden), cfg_.num_layers,
        cfg_.num_heads, cfg_.num_kv_heads, static_cast<int>(cfg_.head_dim),
        static_cast<int>(cfg_.intermediate), cfg_.rope_theta));
    // H3 supplies its own quantized embedding and deliberately has no final norm.
    bind_inference_tensor(llm->embed_tokens->weight, nn::construction_empty({0}));
    bind_inference_tensor(llm->norm->weight, nn::construction_empty({0}));
    if (cfg_.include_vision) visual = register_module("visual", MinimaxH3Vision(cfg_));
    else visual = MinimaxH3Vision{nullptr};
}

MinimaxH3TextConfig MinimaxH3TextEncoderImpl::config_from_file(const WeightSource& f) {
    MinimaxH3TextConfig c;
    auto dim = [&](const std::string& k, int axis) -> int64_t {
        auto e = f.get(k);
        if (!e) throw std::runtime_error("minimax-h3 text: missing '" + k + "'");
        return static_cast<int64_t>(e->shape.at(static_cast<std::size_t>(axis)));
    };
    c.vocab  = dim("model.embed_tokens.weight", 0);
    c.hidden = dim("model.embed_tokens.weight", 1);
    // NVFP4 packs the input dim in half, so q_proj's OUT dim is the honest one.
    c.num_heads = static_cast<int>(dim("model.layers.0.self_attn.q_proj.weight", 0) / c.head_dim);
    c.num_kv_heads = static_cast<int>(dim("model.layers.0.self_attn.k_proj.weight", 0) / c.head_dim);
    c.intermediate = dim("model.layers.0.mlp.gate_proj.weight", 0);
    int layers = 0;
    for (const auto& k : f.keys()) {
        if (k.rfind("model.layers.", 0) != 0) continue;
        const auto rest = k.substr(13);
        const auto dot = rest.find('.');
        if (dot != std::string::npos)
            layers = std::max(layers, std::stoi(rest.substr(0, dot)) + 1);
    }
    c.num_layers = layers;
    c.vis_hidden = dim("visual.blocks.0.attn.proj.weight", 0);
    c.vis_intermediate = dim("visual.blocks.0.mlp.linear_fc1.weight", 0);
    c.num_pos_embed = dim("visual.pos_embed.weight", 0);
    int vd = 0;
    for (const auto& k : f.keys()) {
        if (k.rfind("visual.blocks.", 0) != 0) continue;
        const auto rest = k.substr(14);
        const auto dot = rest.find('.');
        if (dot != std::string::npos)
            vd = std::max(vd, std::stoi(rest.substr(0, dot)) + 1);
    }
    c.vis_depth = vd;
    return c;
}

namespace {

// ConvRot group size for one linear, out of its comfy_quant blob. The grammar
// lives in int8_convrot.hpp so the DiT and the text encoder cannot drift.
int64_t int8_convrot_group_of(const WeightSource& f, const std::string& base) {
    if (!f.get(base + ".comfy_quant")) {
        spdlog::warn("[h3-text] {} has no comfy_quant blob; assuming convrot "
                     "group {}", base, foxburrow::int8cr::kGroupSize);
        return foxburrow::int8cr::kGroupSize;
    }
    auto blob = f.materialize(base + ".comfy_quant").to(torch::kCPU).contiguous();
    return foxburrow::int8cr::convrot_group_from_json(
        reinterpret_cast<const char*>(blob.data_ptr<uint8_t>()),
        static_cast<std::size_t>(fb::weight_bytes(blob)), base);
}

}  // namespace

torch::Tensor MinimaxH3TextEncoderImpl::embed_ids(const torch::Tensor& ids) const {
    // The embedding table is quantised differently across checkpoints, so branch
    // on the SCALE'S SHAPE rather than on the file. Three forms exist in the
    // wild, and all three are self-consistent:
    //
    //   none                -- int8_convrot stores the table at bf16
    //   [vocab, 1] per-row  -- Comfy-Org's NVFP4 build
    //   [] tensor-wide      -- e.g. the Heretic NVFP4 build
    if (!embed_scale.defined() || fb::weight_bytes(embed_scale) == 0)
        return embed_weight_i8.index_select(0, ids).to(dtype_);

    auto rows = embed_weight_i8.index_select(0, ids).to(torch::kFloat32);

    // PER-ROW only if the scale ACTUALLY HAS A ROW PER TOKEN. Testing that
    // directly, rather than testing for the scalar case and letting everything
    // else fall through, is deliberate: index_select on a scale that is not
    // row-shaped throws
    //   "index_select(): Index to scalar can have only 1 value, got N value(s)"
    // which kills the job on its first prompt, and the shape is not guaranteed
    // to survive the trip -- reset() registers a {vocab, 1} placeholder that a
    // cloned or cache-restored module re-runs, so what arrives here is whatever
    // the last set_data left behind.
    //
    // Anything that is not row-per-token is treated as ONE NUMBER for the whole
    // table, which covers the 0-dim form (the Heretic NVFP4 build) and any
    // [1]/[1,1] spelling of it.
    const bool per_row = fb::rank(embed_scale) >= 1
                      && fb::weight_sizes(embed_scale)[0] == fb::weight_sizes(embed_weight_i8)[0];
    if (!per_row)
        return (rows * embed_scale.reshape({-1})[0]).to(dtype_);

    // Per-ROW int8 scale: the dequantisation depends on which token was looked
    // up, so it cannot be folded into a single tensor-wide factor.
    auto sc = embed_scale.index_select(0, ids);
    return (rows * sc).to(dtype_);
}

// Load the 50 decoder layers RESIDENT: NVFP4 weights stay packed, the block
// scale is unswizzled once here so the kernel can index it per element, and the
// AWQ pre_quant_scale rides along on the layers that carry one.
void MinimaxH3TextEncoderImpl::load_llm_resident(const WeightSource& f,
                                                 torch::Device device,
                                                 c10::ScalarType dtype) {
    torch::NoGradGuard ng;
    // WEIGHTS, not Transient (section 0.1). This is the SINGLE LARGEST resident
    // object the fleet loads -- 14,956 MiB of Qwen3-VL text encoder -- and it
    // builds its device tensors with per-tensor upload_weight_tensor (AWQ/NVFP4-packed
    // triples, so the uniform allocate_storage_on walk cannot reproduce the
    // file). That is a reason for its own loop and NO reason to inherit the
    // enclosing stage's lifetime.
    //
    // Untagged it was Transient: ~15 GiB offered a ~384 MiB lane band, missing,
    // and falling through to the STOCK allocator on a card where the arena
    // holds 30 of 32 GiB. Measured on Glucose: device_free=84 MiB with
    // OOM-pre-teardown and OOM-post-teardown byte-identical, because none of
    // the memory was the arena's to return. The same workload runs fine on a
    // burrow with no arena, where stock owns the whole card -- which is exactly
    // the shape of "the allocator made it worse".
    fb::LifetimeScope _fb_weights(fb::Lifetime::Weights);
    int nvfp4 = 0, int8_convrot = 0, plain = 0, awq = 0, missing = 0;

    auto put = [&](torch::Tensor dst, const std::string& key, c10::ScalarType dt) {
        auto e = f.get(key);
        if (!e) { ++missing; spdlog::warn("[h3-text] missing {}", key); return; }
        bind_inference_tensor(dst, upload_h3_weight(f.materialize_ready(key, dt), device));
    };

    auto put_lin = [&](nn::Linear& l, const std::string& base) {
        auto we  = f.get(base + ".weight");
        auto se  = f.get(base + ".weight_scale");
        auto se2 = f.get(base + ".weight_scale_2");
        if (we && se && se2 && we->dtype == "U8") {
            const int64_t N = static_cast<int64_t>(we->shape[0]);
            const int64_t K = static_cast<int64_t>(we->shape[1]) * 2;
            auto wq = upload_h3_weight(f.materialize(base + ".weight"), device);
            // UNSWIZZLE ONCE. The stored scale is in ComfyUI's cuBLAS tile
            // layout; the kernel wants [N, K/16] so it can index per element.
            torch::Tensor plain_scale;
            {
                // Swizzle conversion temporaries are load workspace, not part
                // of the final weight slot. Only its completed result survives.
                fb::LifetimeScope scratch(fb::Lifetime::Workspace);
                plain_scale = foxburrow::nvfp4_unswizzle_scale(
                    upload_h3_weight(f.materialize(base + ".weight_scale"), device),
                    N, K / 16).contiguous();
            }
            auto sc = allocate_h3_weight(device, [&] { return plain_scale.clone(); });
            auto g2 = upload_h3_weight(f.materialize(base + ".weight_scale_2")
                          .to(torch::kFloat32), device);
            l->use_nvfp4_weight_only(std::move(wq), std::move(sc), std::move(g2),
                f.materialize(base + ".weight_scale_2").to(torch::kFloat32).item<float>());
            bind_inference_tensor(l->weight, at::empty({0},
                at::TensorOptions().device(device).dtype(dtype)));
            ++nvfp4;
        } else if (we && se && we->dtype == "I8"
                   && foxburrow::int8cr::has_int8_tensorcores(device)) {
            // INT8 + ConvRot. Told apart from NVFP4 by the I8 dtype and by having
            // no weight_scale_2 — NVFP4 is two-level, this is one F32 per output
            // channel. The stored weight is ALREADY rotated; the matching
            // activation rotation happens in the kernel.
            const int64_t gs = int8_convrot_group_of(f, base);
            auto wq = upload_h3_weight(f.materialize(base + ".weight"), device);
            auto sc = upload_h3_weight(f.materialize(base + ".weight_scale")
                          .to(torch::kFloat32), device);
            l->use_int8_convrot(std::move(wq), std::move(sc), gs);
            bind_inference_tensor(l->weight, at::empty({0},
                at::TensorOptions().device(device).dtype(dtype)));
            ++int8_convrot;
        } else if (we) {
            put(l->weight, base + ".weight", dtype);
            ++plain;
        } else {
            ++missing;
        }
        // AWQ moves per-input-channel scale out of the weight and into the
        // activation; the layers that carry one are meaningless without it.
        if (f.get(base + ".pre_quant_scale")) {
            auto scale = upload_h3_weight(
                f.materialize(base + ".pre_quant_scale").to(dtype), device);
            if (l->pre_quant_scale.defined()) bind_inference_tensor(l->pre_quant_scale, scale);
            else l->pre_quant_scale = l->register_buffer("pre_quant_scale", std::move(scale));
            ++awq;
        }
        if (l->bias.defined() && f.get(base + ".bias"))
            put(l->bias, base + ".bias", dtype);
    };

    for (int i = 0; i < cfg_.num_layers; ++i) {
        const std::string p = "model.layers." + std::to_string(i) + ".";
        auto* layer = llm->layers[static_cast<std::size_t>(i)]->as<Qwen3DecoderLayerImpl>();
        put_lin(layer->self_attn->q_proj, p + "self_attn.q_proj");
        put_lin(layer->self_attn->k_proj, p + "self_attn.k_proj");
        put_lin(layer->self_attn->v_proj, p + "self_attn.v_proj");
        put_lin(layer->self_attn->o_proj, p + "self_attn.o_proj");
        put_lin(layer->mlp->gate_proj,    p + "mlp.gate_proj");
        put_lin(layer->mlp->up_proj,      p + "mlp.up_proj");
        put_lin(layer->mlp->down_proj,    p + "mlp.down_proj");
        put(layer->self_attn->q_norm->weight, p + "self_attn.q_norm.weight", dtype);
        put(layer->self_attn->k_norm->weight, p + "self_attn.k_norm.weight", dtype);
        put(layer->input_layernorm->weight,   p + "input_layernorm.weight", dtype);
        put(layer->post_attention_layernorm->weight,
            p + "post_attention_layernorm.weight", dtype);
    }

    spdlog::info("[h3-text] LLM resident: {} NVFP4 weight-only, {} INT8 ConvRot, {} plain, "
                 "{} AWQ pre-scales, {} missing",
                 nvfp4, int8_convrot, plain, awq, missing);
    if (missing > 0)
        throw std::runtime_error("minimax-h3 text: " + std::to_string(missing) +
                                 " LLM tensors missing from the checkpoint");
}

// Arms per-forward streaming of the 50 decoder layers. Nothing is copied here:
// the layer parameters are re-seated CPU-empty so they hold no VRAM, and
// Qwen3Model is handed a source describing where the bytes are. The real work
// happens in encode_embeds_mrope, which prefetches layer i+D on a dedicated copy
// stream while the compute stream forwards layer i.
//
// nvfp4_weight_only is the load-bearing flag: without it the shared Qwen3 loader
// would take its dequant-to-bf16 branch, which is both ~4x the PCIe bytes and
// wrong for a full_precision_matrix_mult checkpoint.
void MinimaxH3TextEncoderImpl::load_llm_streaming(const WeightSource& f,
                                                  torch::Device device,
                                                  c10::ScalarType dtype,
                                                  int prefetch_depth,
                                                  std::shared_ptr<const Weights> stream_host) {
    torch::NoGradGuard ng;
    for (auto& kv : llm->named_parameters(/*recurse=*/true)) {
        auto& t = kv.value();
        if (!t.defined() || fb::weight_bytes(t) == 0) continue;
        if (kv.key().rfind("layers.", 0) != 0) continue;   // only the streamed span
        bind_inference_tensor(t, at::empty(fb::weight_sizes(t),
                             at::TensorOptions().device(torch::kMeta)
                                                .dtype(t.scalar_type())));
    }

    Qwen3StreamingSource src;
    // THE HOST MASTER IS THE SOURCE. It is built from the FILE (capture_file_to_
    // host over "model.layers."), not captured from this module -- which is why
    // the old "no host master, structurally" note here was wrong: `layers.*`
    // being CPU-empty only rules out a MODULE capture. It is the only source:
    // nothing pins the file, which dies when the pipeline's loader returns.
    if (!stream_host) throw std::logic_error("H3 text streaming requires its host master");
    src.host              = std::move(stream_host);
    src.device            = device;
    src.dtype             = dtype;
    src.prefetch_depth    = prefetch_depth;

    // Which quantisation the file actually carries, decided from layer 0 rather
    // than from the filename. Both releases are Qwen3-VL-32B with identical keys;
    // only the weight dtype differs (U8 packed fp4 vs I8), so the dtype IS the
    // discriminator. Guessing wrong does not fail the load — the loader would
    // simply install nothing and every layer would run against an empty weight.
    const std::string probe = "model.layers.0.self_attn.q_proj.weight";
    auto pe = f.get(probe);
    const std::string fmt = pe ? pe->dtype : std::string("?");
    src.nvfp4_weight_only = (fmt == "U8");
    src.int8_convrot      = (fmt == "I8");
    // UNQUANTISED WEIGHTS STREAM TOO -- they just take the direct path.
    //
    // This used to throw for anything that was not U8 or I8. That was
    // over-restrictive rather than a real limitation: the two flags select
    // EARLY-OUT branches in stream_load_qwen_layer, and with neither set every
    // tensor falls through to the block the loader itself labels "Direct load
    // (BF16, F32, norms, etc.)", which async-H2Ds straight from the pinned
    // safetensors buffer on the same-dtype fast path.
    //
    // It mattered the moment a bf16 encoder was configured. A bf16 Qwen3-VL-32B
    // is ~48 GiB against a ~29 GiB arena, so it can never be resident -- the fit
    // check correctly routes it to streaming, and then this threw, leaving the
    // build unable to run at all in either mode. Streamed it needs ~5.3 GiB
    // (2.6 GiB of non-layer weights plus a prefetch window of ~0.9 GiB layers),
    // which fits comfortably.
    if (!src.nvfp4_weight_only && !src.int8_convrot
        && fmt != "BF16" && fmt != "F16" && fmt != "F32") {
        throw std::runtime_error(
            "minimax-h3 text: cannot stream a checkpoint whose decoder weights are '"
            + fmt + "' — expected U8 (NVFP4), I8 (int8 ConvRot) or an unquantised "
            "BF16/F16/F32 build");
    }
    if (!src.nvfp4_weight_only && !src.int8_convrot)
        spdlog::info("[h3-text] decoder weights are {} (unquantised) — streaming via "
                     "the direct path, no dequant per layer", fmt);
    const bool was_nvfp4        = src.nvfp4_weight_only;   // read before the move
    const bool src_int8_convrot = src.int8_convrot;
    llm->set_streaming_source(std::move(src));

    // SAY WHAT IS ACTUALLY THERE. This was a two-way ternary on was_nvfp4, so
    // it could only ever print "NVFP4 weight-only" or "INT8 ConvRot" -- and an
    // unquantised build fell through to INT8, which is how the first successful
    // bf16 run logged "packed INT8 ConvRot" one line after correctly logging
    // "decoder weights are BF16 (unquantised)". Two lines, same load,
    // contradicting each other.
    const char* packed_as = was_nvfp4        ? "NVFP4 weight-only"
                          : src_int8_convrot ? "INT8 ConvRot"
                                             : "unquantised (direct)";
    spdlog::info("[h3-text] LLM streaming armed on {} — {} layers, weights {}, "
                 "prefetch_depth={}",
                 device.str(), cfg_.num_layers, packed_as,
                 prefetch_depth > 0 ? std::to_string(prefetch_depth)
                                    : std::string("auto"));
}

void MinimaxH3TextEncoderImpl::load(const WeightSource& f,
                                    torch::Device device,
                                    c10::ScalarType dtype, bool stream,
                                    int prefetch_depth,
                                    std::shared_ptr<const Weights> stream_host) {
    torch::NoGradGuard ng;
    fb::LifetimeScope weights(fb::Lifetime::Weights);
    device_ = device;
    dtype_  = dtype;

    const ResidentLoadLayoutPlan* declared_layout = nullptr;
    const auto resource_plan = StageResourcePlanScope::current();
    if (device.is_cuda() && !stream) {
        if (!resource_plan)
            throw std::logic_error("H3 resident text load requires its resource plan");
        const auto found = std::find_if(resource_plan->resident_load_layouts.begin(),
            resource_plan->resident_load_layouts.end(), [](const auto& layout) {
                return layout.name == "h3-text";
            });
        if (found == resource_plan->resident_load_layouts.end() || !found->bytes ||
            found->bytes != resource_plan->resident_weights_bytes)
            throw std::logic_error("H3 resident text load requires its exact packed layout");
        declared_layout = &*found;
    }
    const auto allocation_start = std::chrono::steady_clock::now();
    const auto fill = begin_weight_fill(device,
        declared_layout ? declared_layout->layout_hash : 0,
        declared_layout ? declared_layout->bytes : 0);
    if (declared_layout)
        add_stage_alloc_ms(std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - allocation_start).count());

    // The int8_convrot checkpoint ships the embedding table at bf16 with no
    // scale; the NVFP4 one ships int8 rows plus a per-row scale. Loading the
    // absent scale would throw, and defaulting it to 1.0 would be worse — it
    // would silently treat bf16 rows as if they had been quantised.
    bind_inference_tensor(embed_weight_i8, upload_h3_weight(f.materialize("model.embed_tokens.weight"), device));
    if (f.get("model.embed_tokens.weight_scale")) {
        bind_inference_tensor(embed_scale,
            upload_h3_weight(f.materialize("model.embed_tokens.weight_scale").to(torch::kFloat32), device));
    } else {
        bind_inference_tensor(embed_scale, at::empty({0},
            at::TensorOptions().device(device).dtype(torch::kFloat32)));
    }

    if (visual) visual->load(f, device, dtype);

    // THE 50 DECODER LAYERS ARE ALWAYS PACKED. Only their RESIDENCY varies.
    //
    // Dequantised to bf16 they are ~50 GiB and fit nothing; packed they are
    // ~14 GiB, which a 5090 holds comfortably once the DiT is evicted (the stage
    // DAG already does that between h3_text_encode and h3_dit_sample). Resident
    // is therefore the default and the right call on a big card: the weights
    // land once and every later job reuses them.
    //
    // Streaming exists for cards that cannot hold 14 GiB at all. It pulls each
    // layer in on a copy stream while the previous layer computes. It is NOT a
    // return to the old streaming path, which dequantised to bf16 — that moved
    // ~4x the bytes over PCIe and was wrong besides.
    //
    // The GEMM is weight-only (W4A16) on both paths: activations stay bf16 and
    // the 4-bit weights are unpacked in-register. That is REQUIRED rather than
    // preferred — every one of these layers carries full_precision_matrix_mult,
    // so the fp4 tensor-core path use_nvfp4 would take is off the table — and it
    // is also the fastest thing available, because a once-per-job encoder is
    // entirely weight-bandwidth bound and this moves ~4.5 bits per parameter
    // against dequant-then-cuBLAS's ~36.
    if (stream) load_llm_streaming(f, device, dtype, prefetch_depth, std::move(stream_host));
    else        load_llm_resident(f, device, dtype);
    if (declared_layout) {
        const auto actual = h3_text_resident_layout(*this);
        if (actual.hash != declared_layout->layout_hash || actual.bytes != declared_layout->bytes)
            throw std::logic_error("H3 text storage differs from its committed packed layout");
    }
    spdlog::info("[h3-text] ready on {} — {} layers, hidden {}, vision_enabled={} vision {}x{}",
                 device.str(), cfg_.num_layers, cfg_.hidden, cfg_.include_vision,
                 cfg_.vis_depth, cfg_.vis_hidden);
}

ModuleLayout h3_text_resident_layout(const torch::nn::Module& model) {
    std::vector<SlotTensor> tensors;
    std::unordered_set<const c10::StorageImpl*> storage;
    const auto add = [&](const std::string& name, const torch::Tensor& tensor) {
        if (!tensor.defined() || fb::weight_bytes(tensor) == 0 ||
            !storage.insert(tensor.storage().unsafeGetStorageImpl()).second) return;
        auto shape = fb::weight_sizes(tensor);
        if (fb::weight_storage_bytes(tensor) != fb::weight_bytes(tensor))
            shape = {static_cast<int64_t>(fb::weight_storage_bytes(tensor) / tensor.element_size())};
        tensors.push_back({name, tensor.scalar_type(), std::move(shape), 0, 0});
    };
    for (const auto& tensor : model.named_parameters(true)) add(tensor.key(), tensor.value());
    for (const auto& tensor : model.named_buffers(true)) add(tensor.key(), tensor.value());
    for (const auto& child : model.named_modules())
        if (const auto linear = std::dynamic_pointer_cast<nn::LinearImpl>(child.value()))
            add(child.key() + ".pre_quant_scale", linear->pre_quant_scale);
    return tensor_layout(tensors);
}

std::shared_ptr<const PreparedH3Text> prepare_h3_text(
    const std::string& prompt, const std::vector<torch::Tensor>& images,
    const MinimaxH3TextConfig& cfg_, const Qwen3Tokenizer& tokenizer) {
    torch::NoGradGuard ng;
    auto prepared = std::make_shared<PreparedH3Text>();
    auto& vis = prepared->images;
    for (const auto& image : images) {
        if (!image.device().is_cpu()) throw std::logic_error("H3 text image preparation requires CPU pixels");
        auto [patches, grid] = MinimaxH3VisionImpl::preprocess(image, cfg_);
        vis.push_back({std::move(patches), grid.first, grid.second});
    }
    // ---- assemble the presentation ----------------------------------------
    // RAW TEXT IDS, NO CHAT TEMPLATE, NO SPECIAL TOKENS. See the header.
    std::vector<PreparedH3Text::Piece> pieces;      // embedding rows, in order
    std::vector<int64_t> tags;              // 1 prose / 0 vision block
    struct ImageSpan { int64_t start, size; std::size_t which; };
    std::vector<ImageSpan> spans;
    int64_t cursor = 0;

    auto add_text = [&](const std::string& s) {
        auto ids = tokenizer.encode(s);
        if (ids.empty()) return;
        auto t = torch::tensor(ids, torch::TensorOptions().dtype(torch::kLong));
        pieces.push_back({t, -1});
        tags.insert(tags.end(), ids.size(), 1);
        cursor += static_cast<int64_t>(ids.size());
    };
    auto add_id = [&](std::int64_t id) {
        auto t = torch::tensor({id}, torch::TensorOptions().dtype(torch::kLong));
        pieces.push_back({t, -1});
        tags.push_back(0);          // the flanking tokens belong to the block
        cursor += 1;
    };

    for (std::size_t i = 0; i < vis.size(); ++i) {
        add_text("<Picture " + std::to_string(i + 1) + ">: ");
        add_id(kH3VisionStart);
        const int64_t n = vis[i].grid_h * vis[i].grid_w / (cfg_.merge_size * cfg_.merge_size);
        spans.push_back({cursor, n, i});
        pieces.push_back({{}, static_cast<int>(i)});
        tags.insert(tags.end(), static_cast<std::size_t>(n), 0);
        cursor += n;
        add_id(kH3VisionEnd);
    }
    add_text(prompt);
    if (pieces.empty()) add_id(kH3Pad);

    const int64_t L = cursor;

    // ---- MRoPE positions ---------------------------------------------------
    // Text runs sequentially; an image span takes a rectangle of (t, h, w) and
    // the text after it resumes past the rectangle's extent, not past its token
    // count — that difference is the whole point of MRoPE.
    auto pos = torch::arange(L, torch::TensorOptions().dtype(torch::kFloat32))
                   .unsqueeze(0).repeat({3, 1});
    torch::Tensor visual_mask;
    if (!spans.empty()) {
        visual_mask = torch::zeros({1, L}, torch::TensorOptions().dtype(torch::kBool));
        int64_t offset = 0;
        for (const auto& sp : spans) {
            const auto& v = vis[sp.which];
            const int64_t gh = v.grid_h / cfg_.merge_size;
            const int64_t gw = v.grid_w / cfg_.merge_size;
            const int64_t start = sp.start, end = sp.start + sp.size;
            const int64_t len_max = std::max(v.grid_h, v.grid_w) / cfg_.merge_size;

            pos.index_put_({Slice(), Slice(end, torch::indexing::None)},
                torch::arange(start + len_max + offset,
                              start + len_max + offset + (L - end),
                              torch::TensorOptions().dtype(torch::kFloat32))
                    .unsqueeze(0).repeat({3, 1}));
            pos.index_put_({0, Slice(start, end)}, static_cast<double>(start + offset));
            auto rowv = torch::arange(start + offset, start + offset + gh,
                                      torch::TensorOptions().dtype(torch::kFloat32))
                            .unsqueeze(1).repeat({1, (sp.size + gh - 1) / gh})
                            .reshape({-1}).narrow(0, 0, sp.size);
            auto colv = torch::arange(start + offset, start + offset + gw,
                                      torch::TensorOptions().dtype(torch::kFloat32))
                            .unsqueeze(0).repeat({(sp.size + gw - 1) / gw, 1})
                            .reshape({-1}).narrow(0, 0, sp.size);
            pos.index_put_({1, Slice(start, end)}, rowv);
            pos.index_put_({2, Slice(start, end)}, colv);
            offset += len_max - sp.size;

            visual_mask.index_put_({0, Slice(start, end)}, true);
        }
        visual_mask = visual_mask;
    }

    prepared->pieces = std::move(pieces);
    prepared->positions = std::move(pos);
    prepared->visual_mask = visual_mask.defined() ? visual_mask.nonzero().select(1, 1).contiguous() : torch::Tensor{};
    prepared->tags = torch::tensor(tags, torch::TensorOptions().dtype(torch::kLong));
    prepared->tokens = L;
    return prepared;
}

MinimaxH3TextEncoderImpl::Encoded
MinimaxH3TextEncoderImpl::encode(const PreparedH3Text& prepared) {
    torch::NoGradGuard ng;
    if (!prepared.images.empty() && !visual)
        throw std::logic_error("image conditioning requires the prepared H3 vision tower");
    // The prepared inputs' uploads, each an allocation of the stage's program: a plan's trace holds them as Meta
    // tensors already there and would make none for a plain transfer, where a run uploads into the stage's pool --
    // the run's extra allocations, matched to later planned instances of their size, put the offsets cursor's walk
    // out of step (9.6 (c7)). fb::prepared_input makes the trace's meta_input and the run's upload alike.
    const auto upload = [&](const torch::Tensor& host) { return fb::prepared_input(host, device_, fb::shape(host)); };
    std::vector<H3VisionOutput> vis;
    for (const auto& image : prepared.images) {
        // (uploaded as prepared, then cast on the card: a cast first was a Meta allocation of the trace's, on the
        //  host in a run -- one allocation apart; the fp32 upload ends at the cast, not held through the tower)
        const auto patches = upload(image.patches).to(dtype_);
        vis.push_back(visual->forward(patches, image.grid_h, image.grid_w));
    }
    std::vector<torch::Tensor> pieces;
    for (const auto& piece : prepared.pieces)
        pieces.push_back(piece.image >= 0 ? vis.at(piece.image).merged.to(dtype_)
                                         : embed_ids(upload(piece.ids)));
    auto embeds = torch::cat(pieces, 0).unsqueeze(0);
    std::vector<torch::Tensor> deepstack;
    if (!vis.empty()) {
        for (std::size_t k = 0; k < cfg_.deepstack_layers.size(); ++k) {
            std::vector<torch::Tensor> parts;
            for (const auto& image : vis) parts.push_back(image.deepstack.at(k));
            deepstack.push_back(torch::cat(parts, 0).to(dtype_));
        }
    }
    // (the positions are fp32 already: the helper's cast and transfer are no-ops on the uploaded tensor, both sides)
    auto rope = minimax_h3_mrope(upload(prepared.positions), cfg_.head_dim, cfg_.rope_theta,
                                cfg_.rope_dims, device_, dtype_);
    auto mask = prepared.visual_mask.defined() ? upload(prepared.visual_mask) : torch::Tensor{};
    auto states = llm->encode_embeds_mrope(embeds, rope[0], rope[1], deepstack, mask);
    return {states, upload(prepared.tags)};
}

}  // namespace foxburrow
