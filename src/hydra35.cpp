#include "foxburrow/attention_plan.hpp"
#include "foxburrow/hydra35.hpp"

#include "foxburrow/state_dict_loader.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace foxburrow {

namespace {

constexpr double kNormEps = 1e-5;   // every norm in pool.py is eps=1e-5

// RMSNorm without learned scale, fp32 accumulation.
torch::Tensor rms_norm_no_affine35(const torch::Tensor& x) {
    auto x32 = x.to(torch::kFloat32);
    auto rms = torch::rsqrt(x32.pow(2).mean(-1, /*keepdim=*/true) + kNormEps);
    return (x32 * rms).to(x.scalar_type());
}

// SpGLU (glu.py): x @ W.T → chunk(2) → softplus(a) * b.
torch::Tensor spglu(const torch::Tensor& h) {
    auto chunks = h.chunk(2, /*dim=*/-1);
    return torch::softplus(chunks[0]) * chunks[1];
}

}  // namespace

// ---------- FeedForward ----------

Hydra35FeedForwardImpl::Hydra35FeedForwardImpl(int input_dim, int hidden_dim) {
    // mid_blocks > 0 ⇒ _FeedForward(affine=False, glu=SpGLU) in pool.py.
    norm = register_module("norm",
        foxburrow::nn::LayerNorm(std::vector<int64_t>{input_dim}, kNormEps,
                                 /*affine=*/false));
    proj_in = register_module("proj_in",
        foxburrow::nn::Linear(input_dim, 2 * hidden_dim, /*bias=*/false));
    proj_out = register_module("proj_out",
        foxburrow::nn::Linear(hidden_dim, input_dim, /*bias=*/false));
}

torch::Tensor Hydra35FeedForwardImpl::forward(const torch::Tensor& x) {
    auto h = norm->forward(x);
    h = proj_in->forward(h);
    h = spglu(h);
    return proj_out->forward(h);
}

// ---------- MidBlock ----------

Hydra35MidBlockImpl::Hydra35MidBlockImpl(int attn_dim, int head_dim, int ff_dim)
    : head_dim_(head_dim)
{
    q_proj = register_module("q_proj",
        foxburrow::nn::Linear(attn_dim, attn_dim, /*bias=*/false));
    o_proj = register_module("o_proj",
        foxburrow::nn::Linear(attn_dim, attn_dim, /*bias=*/false));
    ff = register_module("ff", Hydra35FeedForward(attn_dim, ff_dim));
}

torch::Tensor Hydra35MidBlockImpl::forward(const torch::Tensor& x,
                                           const torch::Tensor& k,
                                           const torch::Tensor& v,
                                           const torch::Tensor& attn_mask)
{
    // x: [B, C, attn_dim]. q_proj then split heads: [B, H, C, E], RMSNorm'd.
    const auto B = x.size(0);
    const auto C = x.size(1);
    const auto attn_dim = x.size(2);
    const auto H = attn_dim / head_dim_;

    auto q = q_proj->forward(x)
                 .view({B, C, H, head_dim_})
                 .permute({0, 2, 1, 3});           // [B, H, C, E]
    q = rms_norm_no_affine35(q);

    torch::Tensor mask_opt;
    if (attn_mask.defined()) mask_opt = attn_mask;

    auto a = foxburrow::managed_attention(
        q, k, v, /*attn_mask=*/mask_opt, /*dropout_p=*/0.0, /*is_causal=*/false);
    a = a.transpose(1, 2).contiguous().view({B, C, attn_dim});

    auto h = x + o_proj->forward(a);
    h = h + ff->forward(h);
    return h;
}

// ---------- Pool ----------

Hydra35PoolImpl::Hydra35PoolImpl(const Hydra35PoolConfig& cfg)
    : cfg_(cfg), n_heads_(cfg.attn_dim / cfg.head_dim)
{
    if (cfg.attn_dim % cfg.head_dim != 0)
        throw std::invalid_argument("Hydra35Pool: attn_dim % head_dim != 0");

    q = register_parameter("q",
        torch::empty({n_heads_, cfg.n_classes, cfg.head_dim}));
    kv = register_module("kv",
        foxburrow::nn::Linear(cfg.input_dim, 2 * cfg.attn_dim, /*bias=*/false));
    ff = register_module("ff", Hydra35FeedForward(cfg.attn_dim, cfg.ff_dim));
    mid_blocks = register_module("mid_blocks", torch::nn::ModuleList());
    for (int i = 0; i < cfg.mid_blocks; ++i)
        mid_blocks->push_back(
            Hydra35MidBlock(cfg.attn_dim, cfg.head_dim, cfg.ff_dim));
}

torch::Tensor Hydra35PoolImpl::forward(const torch::Tensor& x,
                                       const torch::Tensor& attn_mask)
{
    const auto B = x.size(0);
    const auto S = x.size(1);

    // Saved q carries its RMSNorm baked in (pool.py normalises q at init and
    // the checkpoint stores the result) — use as-is, same as JTP-3.
    auto q_b = q.unsqueeze(0)
                .expand({B, n_heads_, cfg_.n_classes, cfg_.head_dim})
                .to(x.dtype());

    auto kv_out = kv->forward(x);                       // [B, S, 2*attn_dim]
    // rearrange "B S (n h e) -> n B h S e", n=2
    auto kv_5d = kv_out.view({B, S, 2, n_heads_, cfg_.head_dim})
                       .permute({2, 0, 3, 1, 4});       // [2, B, H, S, E]
    auto k = rms_norm_no_affine35(kv_5d[0]);
    auto v = kv_5d[1];

    torch::Tensor mask_opt;
    if (attn_mask.defined()) mask_opt = attn_mask;

    auto a = foxburrow::managed_attention(
        q_b, k, v, /*attn_mask=*/mask_opt, /*dropout_p=*/0.0, /*is_causal=*/false);
    auto h = a.transpose(1, 2).contiguous()
              .view({B, cfg_.n_classes, cfg_.attn_dim});

    h = h + ff->forward(h);

    for (std::size_t i = 0; i < mid_blocks->size(); ++i)
        h = mid_blocks[i]->as<Hydra35MidBlockImpl>()->forward(h, k, v, mask_opt);

    return h;   // [B, C, attn_dim]
}

// ---------- Head ----------

Hydra35HeadImpl::Hydra35HeadImpl(int n_classes, int input_dim) {
    weight = register_parameter("weight",
        torch::empty({n_classes, input_dim}));
}

torch::Tensor Hydra35HeadImpl::forward(const torch::Tensor& x) {
    // vecdot per class: [B, C, D] · [C, D] → [B, C]
    return (x * weight.unsqueeze(0).to(x.dtype())).sum(-1);
}

// ---------- Full model ----------

Hydra35Impl::Hydra35Impl(const Hydra35PoolConfig& pool_cfg) {
    embeds = register_module("embeds", NaFlexEmbeds());
    blocks = register_module("blocks", torch::nn::ModuleList());
    for (int i = 0; i < kJTP3Depth; ++i)
        blocks->push_back(NaFlexBlock());
    norm = register_module("norm", foxburrow::nn::LayerNorm(
        std::vector<int64_t>{kJTP3EmbedDim}, kNormEps, /*affine=*/true));
    attn_pool = register_module("attn_pool", Hydra35Pool(pool_cfg));
    head = register_module("head",
        Hydra35Head(pool_cfg.n_classes, pool_cfg.attn_dim));
}

torch::Tensor Hydra35Impl::forward(const torch::Tensor& patches,
                                   const torch::Tensor& patch_coord,
                                   const torch::Tensor& patch_valid,
                                   int grid_h,
                                   int grid_w)
{
    auto x = embeds->forward(patches, patch_coord, grid_h, grid_w);
    auto attn_mask = patch_valid.unsqueeze(1).unsqueeze(2);
    for (std::size_t i = 0; i < blocks->size(); ++i)
        x = blocks[i]->as<NaFlexBlockImpl>()->forward(x, attn_mask);
    x = norm->forward(x);
    auto pooled = attn_pool->forward(x, attn_mask);   // [B, C, attn_dim]
    return head->forward(pooled);                     // [B, C] logits
}

// ---------- Loader ----------

LoadedHydra35 build_hydra35_tagger(const std::filesystem::path& weights_path,
                                   torch::Device device, c10::ScalarType dtype)
{
    auto wf = SafetensorsFile::open(weights_path);

    const auto& meta = wf->metadata();
    auto meta_get = [&](const std::string& k) -> std::string {
        auto it = meta.find(k);
        return it == meta.end() ? std::string{} : it->second;
    };

    const auto arch = meta_get("modelspec.architecture");
    if (arch != "naflexvit_so400m_patch16_siglip+rr_hydra2")
        throw std::runtime_error("Hydra35 loader: unsupported architecture '"
                                 + arch + "'");

    // Labels: newline-separated "tag category" lines — the tag is everything
    // before the first space (e621 tags never contain spaces).
    const auto labels_str = meta_get("classifier.labels");
    if (labels_str.empty())
        throw std::runtime_error("Hydra35 loader: missing classifier.labels");
    std::vector<std::string> tags;
    {
        std::string line;
        auto flush = [&] {
            if (line.empty()) return;
            const auto sp = line.find(' ');
            tags.push_back(sp == std::string::npos ? line : line.substr(0, sp));
            line.clear();
        };
        for (char c : labels_str) {
            if (c == '\n') flush();
            else           line += c;
        }
        flush();
    }

    // Derive the pool config from saved shapes (HydraPool.for_state).
    Hydra35PoolConfig cfg{};
    {
        auto q_e = wf->get("attn_pool.q");
        if (!q_e || q_e->shape.size() != 3)
            throw std::runtime_error("Hydra35: missing/bad attn_pool.q");
        const int n_heads = static_cast<int>(q_e->shape[0]);
        cfg.n_classes = static_cast<int>(q_e->shape[1]);
        cfg.head_dim  = static_cast<int>(q_e->shape[2]);
        cfg.attn_dim  = n_heads * cfg.head_dim;

        auto kv_e = wf->get("attn_pool.kv.weight");
        if (!kv_e) throw std::runtime_error("Hydra35: missing attn_pool.kv.weight");
        cfg.input_dim = static_cast<int>(kv_e->shape[1]);

        auto ff_e = wf->get("attn_pool.ff.proj_out.weight");
        if (!ff_e) throw std::runtime_error("Hydra35: missing attn_pool.ff.proj_out.weight");
        cfg.ff_dim = static_cast<int>(ff_e->shape[1]);

        int max_mid = -1;
        for (const auto& k : wf->keys()) {
            const std::string p = "attn_pool.mid_blocks.";
            if (k.rfind(p, 0) != 0) continue;
            std::size_t i = p.size();
            int n = 0;
            while (i < k.size() && std::isdigit(static_cast<unsigned char>(k[i])))
                n = n * 10 + (k[i++] - '0');
            max_mid = std::max(max_mid, n);
        }
        cfg.mid_blocks = max_mid + 1;
    }

    if (static_cast<int>(tags.size()) != cfg.n_classes)
        throw std::runtime_error("Hydra35: label count "
            + std::to_string(tags.size()) + " != n_classes "
            + std::to_string(cfg.n_classes));

    spdlog::info("Hydra35 head config: attn_dim={} head_dim={} n_classes={} "
                 "input_dim={} ff_dim={} mid_blocks={}",
                 cfg.attn_dim, cfg.head_dim, cfg.n_classes, cfg.input_dim,
                 cfg.ff_dim, cfg.mid_blocks);

    auto model = Hydra35(cfg);
    model->to(device, dtype);
    // The `validation.*` tensor group (embedded calibration data) is not part
    // of the module — load_state_dict simply never asks for it.
    auto stats = load_state_dict(*model, *wf, /*mapper=*/{}, device, dtype);
    if (!stats.missing.empty() || !stats.shape_mismatches.empty()) {
        spdlog::warn("Hydra35: load reported missing={} mismatched={}",
                     stats.missing.size(), stats.shape_mismatches.size());
        for (std::size_t i = 0; i < std::min<std::size_t>(stats.missing.size(), 5); ++i)
            spdlog::warn("  MISSING: {}", stats.missing[i]);
        for (std::size_t i = 0; i < std::min<std::size_t>(stats.shape_mismatches.size(), 5); ++i)
            spdlog::warn("  MISMATCH: {}", stats.shape_mismatches[i]);
    }
    model->eval();
    spdlog::info("Hydra35: loaded {} params ({:.1f} MiB), {} labels to {} @ {}",
                 stats.params_loaded, stats.bytes_copied / (1024.0 * 1024.0),
                 tags.size(), device.str(), c10::toString(dtype));
    return {model, std::move(tags)};
}

// ---------- Preprocessing ----------

namespace {

// sRGB <-> linear transfer (image.py srgb_to_rgb / rgb_to_srgb), on fp32.
torch::Tensor srgb_to_linear(const torch::Tensor& s) {
    return torch::where(s <= 0.04045f,
                        s * (1.0f / 12.92f),
                        torch::pow((s + 0.055f) * (1.0f / 1.055f), 2.4f));
}
torch::Tensor linear_to_srgb(const torch::Tensor& l) {
    return torch::where(l <= 0.0031308f,
                        l * 12.92f,
                        1.055f * torch::pow(l, 1.0f / 2.4f) - 0.055f);
}

// Magic Kernel Sharp 2013 (Costella; libvips VIPS_KERNEL_MKS2013):
//   magic kernel m(x): |x|<=0.5 → 3/4 − x²; 0.5<|x|<=1.5 → ½(|x|−3/2)²
//   mks2013(x) = (3/2)·m(x) − (1/4)·(m(x−1) + m(x+1)); support 2.5.
double mks2013(double x) {
    auto m = [](double t) {
        t = std::abs(t);
        if (t <= 0.5) return 0.75 - t * t;
        if (t <= 1.5) { const double u = t - 1.5; return 0.5 * u * u; }
        return 0.0;
    };
    return 1.5 * m(x) - 0.25 * (m(x - 1.0) + m(x + 1.0));
}

// One-axis resample weight matrix [out_n, in_n] for MKS2013. When
// downscaling, the kernel is stretched by the inverse scale (the standard
// anti-aliasing construction; vips reduce does the same).
torch::Tensor mks_weights(int in_n, int out_n) {
    const double scale = static_cast<double>(out_n) / in_n;   // <1 = downscale
    const double stretch = scale < 1.0 ? 1.0 / scale : 1.0;
    const double support = 2.5 * stretch;
    auto w = torch::zeros({out_n, in_n}, torch::kFloat64);
    auto acc = w.accessor<double, 2>();
    for (int o = 0; o < out_n; ++o) {
        const double center = (o + 0.5) / scale - 0.5;
        const int lo = std::max(0, static_cast<int>(std::ceil(center - support)));
        const int hi = std::min(in_n - 1, static_cast<int>(std::floor(center + support)));
        double sum = 0.0;
        for (int i = lo; i <= hi; ++i) {
            const double v = mks2013((i - center) / stretch);
            acc[o][i] = v;
            sum += v;
        }
        if (sum != 0.0)
            for (int i = lo; i <= hi; ++i) acc[o][i] /= sum;
    }
    return w.to(torch::kFloat32);
}

}  // namespace

JTP3Patches hydra35_preprocess(const torch::Tensor& rgba_or_rgb_u8_hwc,
                               torch::Device device, c10::ScalarType dtype,
                               int max_seq_len, int patch_size)
{
    if (rgba_or_rgb_u8_hwc.dim() != 3 ||
        rgba_or_rgb_u8_hwc.scalar_type() != torch::kUInt8)
        throw std::invalid_argument("hydra35_preprocess: input must be [H, W, C] uint8");
    const auto Hi = static_cast<int>(rgba_or_rgb_u8_hwc.size(0));
    const auto Wi = static_cast<int>(rgba_or_rgb_u8_hwc.size(1));
    const auto Ci = static_cast<int>(rgba_or_rgb_u8_hwc.size(2));
    if (Ci != 3 && Ci != 4)
        throw std::invalid_argument("hydra35_preprocess: expected 3 or 4 channels");

    auto [Hp, Wp] = jtp3_grid_for_image(Hi, Wi, patch_size, max_seq_len);
    const int th = Hp * patch_size;
    const int tw = Wp * patch_size;

    // 1. Flatten alpha over WHITE in sRGB space, BEFORE the resize — the
    //    vips pipeline order (flatten, then linear-light resize).
    auto f = rgba_or_rgb_u8_hwc.to(torch::kFloat32).div(255.0f);
    torch::Tensor srgb;
    if (Ci == 4) {
        auto alpha = f.slice(2, 3, 4);
        srgb = f.slice(2, 0, 3) * alpha + (1.0f - alpha);   // white background
    } else {
        srgb = f;
    }

    // 2. Linear light, separable MKS2013 resample, back to sRGB u8.
    auto lin = srgb_to_linear(srgb);                        // [H, W, 3]
    auto wh = mks_weights(Hi, th);                          // [th, Hi]
    auto ww = mks_weights(Wi, tw);                          // [tw, Wi]
    // rows: [th, Hi] @ [Hi, W*3]
    auto t = torch::matmul(wh, lin.reshape({Hi, Wi * 3}));
    t = t.reshape({th, Wi, 3});
    // cols: [th, 3, Wi] @ [Wi, tw]
    t = torch::matmul(t.permute({0, 2, 1}), ww.t());        // [th, 3, tw]
    t = t.permute({0, 2, 1}).contiguous();                  // [th, tw, 3]
    auto rgb = linear_to_srgb(t.clamp(0.0f, 1.0f))
                   .mul(255.0f).round().clamp(0.0f, 255.0f)
                   .to(torch::kUInt8);

    // 3. Patchify + pad + coords + valid — identical to JTP-3.
    auto packed = rgb.view({Hp, patch_size, Wp, patch_size, 3})
                     .permute({0, 2, 1, 3, 4})
                     .contiguous()
                     .view({Hp * Wp, kJTP3PatchInDim});

    auto patches = torch::zeros({max_seq_len, kJTP3PatchInDim},
                                torch::TensorOptions().dtype(torch::kUInt8));
    auto coords  = torch::zeros({max_seq_len, 2},
                                torch::TensorOptions().dtype(torch::kInt64));
    auto valid   = torch::zeros({max_seq_len},
                                torch::TensorOptions().dtype(torch::kBool));
    const int n = Hp * Wp;
    patches.slice(0, 0, n).copy_(packed);
    auto* cptr = coords.data_ptr<int64_t>();
    for (int idx = 0; idx < n; ++idx) {
        cptr[idx * 2 + 0] = idx / Wp;
        cptr[idx * 2 + 1] = idx % Wp;
    }
    valid.slice(0, 0, n).fill_(true);

    // 4. Same /127.5 − 1 normalization (from_srgb in siglip2.py).
    auto patches_f = patches.to(torch::kFloat32).div_(127.5f).sub_(1.0f)
                            .unsqueeze(0)
                            .to(device, dtype);
    auto coords_d  = coords.unsqueeze(0).to(device);
    auto valid_d   = valid.unsqueeze(0).to(device);

    return {patches_f, coords_d, valid_d, Hp, Wp};
}

}  // namespace foxburrow
