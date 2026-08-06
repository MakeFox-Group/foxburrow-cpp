#include "foxburrow/minimax_h3_dit.hpp"

#include "foxburrow/nvfp4.hpp"
#include "foxburrow/nvfp4_native.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <spdlog/spdlog.h>

#include <algorithm>
#include <map>
#include <set>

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

torch::Tensor rms_norm_w(const torch::Tensor& x, const torch::Tensor& w, double eps) {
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

    // q/k RMSNorm is PER HEAD (over head_dim), not over the full inner width.
    q = rms_norm_w(q.view({s, heads_, head_dim_}), q_norm_w, eps_);
    k = rms_norm_w(k.view({s, heads_, head_dim_}), k_norm_w, eps_);
    v = v.view({s, heads_, head_dim_});

    if (rope.size() == 2 && rope[0].defined()) {
        // Split-half rope over the FIRST rot_dim channels only; the tail is
        // passed through. rope[] are [S, rot/2] cos/sin.
        const int64_t half = rope[0].size(-1);
        auto apply = [&](torch::Tensor t) {
            auto rot = t.narrow(-1, 0, half * 2);
            auto pass = t.narrow(-1, half * 2, head_dim_ - half * 2);
            auto a = rot.narrow(-1, 0, half);
            auto b = rot.narrow(-1, half, half);
            auto c = rope[0].unsqueeze(1);   // [S,1,half]
            auto sn = rope[1].unsqueeze(1);
            auto ra = a * c - b * sn;
            auto rb = a * sn + b * c;
            return torch::cat({ra, rb, pass}, -1);
        };
        q = apply(q);
        k = apply(k);
    }

    // [S,H,D] -> [1,H,S,D]
    q = q.transpose(0, 1).unsqueeze(0);
    k = k.transpose(0, 1).unsqueeze(0);
    v = v.transpose(0, 1).unsqueeze(0);
    auto o = at::scaled_dot_product_attention(q, k, v);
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
    auto gate = h.narrow(-1, 0, ffn_);
    auto val  = h.narrow(-1, ffn_, ffn_);
    return fc2->forward(torch::silu(gate) * val);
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

std::vector<torch::Tensor> H3AdalnProjImpl::forward(const torch::Tensor& t_emb) {
    // NOTE: no SiLU. The curve-form checkpoint bakes the activation into the
    // table (apply_silu=False when adaln_curve_grid is set), so applying it here
    // would double-activate and flatten every modulation.
    auto x = linear->forward(t_emb);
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

torch::Tensor H3DiTBlockImpl::forward(const torch::Tensor& x_in, const torch::Tensor& t_emb,
                                      const torch::Tensor& mod_row, const torch::Tensor& mod_kind,
                                      const std::vector<torch::Tensor>& rope) {
    auto m = adaln_proj->forward(t_emb);   // 6 x [M*3, hidden]
    // Row selection: adaln output is [timestep_row * modalities + modality].
    // mod_row already carries that combined index per token, so a single
    // index_select gathers per-token modulation without a loop over segments.
    auto pick = [&](const torch::Tensor& t) { return t.index_select(0, mod_row); };
    auto shift_msa = pick(m[0]), scale_msa = pick(m[1]), gate_msa = pick(m[2]);
    auto shift_mlp = pick(m[3]), scale_mlp = pick(m[4]), gate_mlp = pick(m[5]);
    (void)mod_kind;

    auto h = rms_norm_w(x_in, norm1_w, cfg_.norm_eps);
    h = h * (1.0 + scale_msa.to(h.dtype())) + shift_msa.to(h.dtype());
    auto x = x_in + attn->forward(h, rope) * gate_msa.to(x_in.dtype());

    h = rms_norm_w(x, norm2_w, cfg_.norm_eps);
    h = h * (1.0 + scale_mlp.to(h.dtype())) + shift_mlp.to(h.dtype());
    return x + mlp->forward(h) * gate_mlp.to(x.dtype());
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

double MinimaxH3DiTImpl::time_shift_slope(double sigma, double from_shift, double to_shift) {
    const double base = sigma / (from_shift + sigma * (1.0 - from_shift));
    const double num = to_shift * std::pow(1.0 + (from_shift - 1.0) * base, 2.0);
    const double den = from_shift * std::pow(1.0 + (to_shift - 1.0) * base, 2.0);
    return num / den;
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

MinimaxH3Config MinimaxH3DiTImpl::config_from_file(SafetensorsFile& f) {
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
    // qkv/mlp weights are NVFP4-PACKED: the stored in-dim is half the real one.
    c.inner_from_qkv = dim("blocks.0.attn.qkv_proj.weight", 0) / 3;
    c.num_heads      = static_cast<int>(c.inner_from_qkv / c.head_dim);
    c.ffn            = dim("blocks.0.mlp.fc2.weight", 1) * 2;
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

void MinimaxH3DiTImpl::load(SafetensorsFile& f, torch::Device device, c10::ScalarType dtype) {
    torch::NoGradGuard ng;
    int loaded = 0, missing = 0, quantised = 0;

    auto put = [&](torch::Tensor dst, const std::string& key, c10::ScalarType dt) {
        auto e = f.get(key);
        if (!e) { ++missing; return; }
        dst.set_data(f.materialize(key).to(dt).to(device));
        ++loaded;
    };

    // A Linear whose weight may be NVFP4-packed. Identical triple to LTX:
    // weight U8 [out, in/2] + weight_scale F8_E4M3 (blocked, as stored) +
    // weight_scale_2 F32 scalar. Handing the block scale over unswizzled would
    // silently produce plausible-but-wrong numbers, so it is passed through
    // exactly as stored — that is the layout the tensor cores read.
    auto put_lin = [&](nn::Linear& l, const std::string& base) {
        const std::string wk = base + ".weight";
        auto we  = f.get(wk);
        auto se  = f.get(base + ".weight_scale");
        auto se2 = f.get(base + ".weight_scale_2");
        if (we && se && se2 && we->dtype == "U8"
            && foxburrow::nvfp4::has_nvfp4_tensorcores(device)) {
            auto packed = f.materialize(wk).to(device);
            auto sc     = f.materialize(base + ".weight_scale").to(device);
            auto g2     = f.materialize(base + ".weight_scale_2").to(torch::kFloat32).to(device);
            l->use_nvfp4(std::move(packed), std::move(sc), std::move(g2));
            l->weight.set_data(at::empty({0},
                at::TensorOptions().device(device).dtype(dtype)));
            ++quantised;
        } else if (we) {
            put(l->weight, wk, dtype);
        } else {
            ++missing;
        }
        if (l->bias.defined()) {
            auto be = f.get(base + ".bias");
            if (be) put(l->bias, base + ".bias", l->bias.scalar_type());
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
        put_lin(b->attn->qkv_proj, p + "attn.qkv_proj");
        put_lin(b->attn->out_proj, p + "attn.out_proj");
        put(b->attn->q_norm_w, p + "attn.q_norm.weight", dtype);
        put(b->attn->k_norm_w, p + "attn.k_norm.weight", dtype);
        put_lin(b->mlp->fc1, p + "mlp.fc1");
        put_lin(b->mlp->fc2, p + "mlp.fc2");
        put(b->norm1_w, p + "norm1.weight", dtype);
        put(b->norm2_w, p + "norm2.weight", dtype);
        // adaLN stays at its stored precision (F16 here) — it is tiny and its
        // error is multiplicative across every block and step.
        put_lin(b->adaln_proj->linear, p + "adaln_proj.linear");
    }

    // ---- final layer
    put(final_norm_w, "final_layer.norm.weight", dtype);
    put_lin(final_adaln->linear, "final_layer.adaln_proj.linear");
    put_lin(video_out, "final_layer.video_out");
    put_lin(audio_out, "final_layer.audio_out");

    spdlog::info("[minimax-h3] loaded {} tensors ({} NVFP4 layers, {} missing) "
                 "onto {} — {} blocks, hidden {}, ffn {}",
                 loaded, quantised, missing, device.str(), cfg_.num_layers,
                 cfg_.hidden, cfg_.ffn);
    if (missing > 0)
        throw std::runtime_error("minimax-h3: " + std::to_string(missing) +
                                 " tensors missing from the checkpoint");
}

MinimaxH3Pack MinimaxH3Pack::build(const MinimaxH3Config& cfg, int64_t text_len,
                                   int64_t lat_t, int64_t lat_h, int64_t lat_w,
                                   int64_t audio_t, int64_t keyframes,
                                   torch::Device device) {
    MinimaxH3Pack p;
    auto [frame, w_axis] = frame_grid(lat_h, lat_w, cfg.patch_h, cfg.patch_w);
    const int64_t frame_rows = frame.size(0);
    const double w_low  = w_axis[0].item<double>();
    const double w_high = w_axis[w_axis.size(0) - 1].item<double>();

    std::vector<torch::Tensor> pos;
    std::vector<int64_t> kinds;   // per row: 0 text, 1 audio, 2 video
    auto add_kind = [&](int64_t k, int64_t n) { kinds.insert(kinds.end(), n, k); };

    // --- text ---
    auto g = torch::zeros({text_len, 3}, torch::TensorOptions().dtype(torch::kFloat64));
    g.index_put_({torch::indexing::Slice(), 0},
                 torch::arange(text_len, torch::TensorOptions().dtype(torch::kFloat64)));
    pos.push_back(g);
    add_kind(0, text_len);
    p.text_len = text_len;

    // --- fl2va keyframe conditioning rows ---
    // First frame anchors at t = text_len; last frame anchors at the END of the
    // video span minus one rescale step, so the model sees it as temporally
    // coincident with the final latent frame rather than after it.
    auto spans = video_t_spans(lat_t);
    double span_sum = 0.0;
    for (double s : spans) span_sum += s;
    for (int64_t i = 0; i < keyframes; ++i) {
        const double cond_t = (i == 0)
            ? static_cast<double>(text_len)
            : static_cast<double>(text_len) + span_sum - kFrameRescale;
        auto kg = torch::empty({frame_rows, 3}, torch::TensorOptions().dtype(torch::kFloat64));
        kg.index_put_({torch::indexing::Slice(), 0}, cond_t);
        kg.index_put_({torch::indexing::Slice(), torch::indexing::Slice(1, 3)}, frame);
        pos.push_back(kg);
        add_kind(2, frame_rows);       // cond rows are the VIDEO modality
        p.cond_rows += frame_rows;
    }

    const double cursor = static_cast<double>(text_len);

    // --- target audio, then target video: always the last two segments ---
    p.audio_start = text_len + p.cond_rows;
    pos.push_back(audio_grid(cursor, audio_t, w_low, w_high));
    add_kind(1, audio_t * 2);
    p.audio_rows = audio_t * 2;

    p.video_start = p.audio_start + p.audio_rows;
    pos.push_back(video_grid(lat_t, frame, cursor));
    p.video_rows = lat_t * frame_rows;
    add_kind(2, p.video_rows);

    p.total = p.text_len + p.cond_rows + p.audio_rows + p.video_rows;
    p.position_ids = torch::cat(pos).to(device);
    p.mod_kind = torch::tensor(kinds, torch::TensorOptions().dtype(torch::kLong)).to(device);
    return p;
}

}  // namespace foxburrow
