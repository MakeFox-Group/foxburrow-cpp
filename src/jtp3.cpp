#include "foxburrow/attention_plan.hpp"
#include "foxburrow/jtp3.hpp"

#include "foxburrow/image_io.hpp"
#include "foxburrow/state_dict_loader.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace foxburrow {

namespace {

// All LayerNorms in the reference instantiate as `LayerNorm(dim)` with no
// explicit eps → PyTorch's default 1e-5. Same for the backbone's final
// norm and HydraPool's ff_norm. Don't use 1e-6 here; the mid-rank
// activations drift if epsilon is too tight on small magnitudes (every
// LayerNorm output is squeezed by a slightly different factor, which
// compounds across 27 blocks and biases the per-class projection).
constexpr double kViTNormEps = 1e-5;
// RMSNorm in HydraPool is explicit: `RMSNorm(head_dim, eps=1e-5, …)`.
constexpr double kRmsNormEps = 1e-5;

foxburrow::nn::LayerNorm make_ln(int dim, bool affine = true) {
    return foxburrow::nn::LayerNorm(std::vector<int64_t>{dim}, kViTNormEps, affine);
}

// RMSNorm without learned scale (elementwise_affine=False in PyTorch).
//   x_norm = x / sqrt(mean(x^2, dim=-1) + eps)
torch::Tensor rms_norm_no_affine(const torch::Tensor& x, double eps = kRmsNormEps) {
    auto x32 = x.to(torch::kFloat32);
    auto rms = torch::rsqrt(x32.pow(2).mean(-1, /*keepdim=*/true) + eps);
    return (x32 * rms).to(x.scalar_type());
}

// SwiGLU activation along last dim: chunk(2) → silu(first) * second.
torch::Tensor swiglu(const torch::Tensor& x) {
    auto chunks = x.chunk(2, /*dim=*/-1);
    return torch::silu(chunks[0]) * chunks[1];
}

}  // namespace

// ---------- NaFlexEmbeds ----------

NaFlexEmbedsImpl::NaFlexEmbedsImpl() {
    pos_embed = register_parameter("pos_embed",
        torch::empty({1, kJTP3PosEmbedH, kJTP3PosEmbedW, kJTP3EmbedDim}));
    proj = register_module("proj",
        foxburrow::nn::Linear(kJTP3PatchInDim, kJTP3EmbedDim, /*bias=*/true));
}

torch::Tensor NaFlexEmbedsImpl::forward(const torch::Tensor& patches,
                                        const torch::Tensor& patch_coord,
                                        int grid_h,
                                        int grid_w)
{
    // patches: [B, S, 768]  (S = max_seq_len, padded with zeros)
    // patch_coord: [B, S, 2] (y, x); padding is (0, 0).
    if (patches.dim() != 3 || patches.size(2) != kJTP3PatchInDim) {
        throw std::invalid_argument("NaFlexEmbeds: expected [B, S, 768] patches");
    }
    auto x = proj->forward(patches);   // [B, S, 1152]
    const auto B = x.size(0);

    // Compute grid sizes (Hp, Wp) per batch — max coord + 1. For padding
    // entries the coord is (0, 0); they don't influence the max as long as
    // there's at least one valid patch (which is always true).
    //
    // Fast path: the single-image tagger already knows (Hp, Wp) on the host
    // from preprocess, so it passes them in and we skip the device amax + the
    // blocking D2H (`.cpu()`) entirely. By construction the coords run
    // 0..Hp-1 × 0..Wp-1, so amax+1 == (Hp, Wp) exactly — byte-identical.
    torch::Tensor gs;          // only materialised on the device-derived path
    const int64_t* gs_ptr = nullptr;
    const bool host_grid = (grid_h > 0 && grid_w > 0 && B == 1);
    if (!host_grid) {
        gs = patch_coord.amax(/*dim=*/1).add_(1).to(torch::kLong).cpu();  // [B, 2]
        gs_ptr = gs.data_ptr<int64_t>();
    }

    // Apply pos_embed per batch element. We add to the first y*x rows of x[b]
    // and leave the padded tail untouched (zero-pos_embed for padding).
    auto pe_chw = pos_embed.permute({0, 3, 1, 2});   // [1, 1152, 16, 16]
    for (int64_t b = 0; b < B; ++b) {
        const int64_t y      = host_grid ? grid_h : gs_ptr[2 * b + 0];
        const int64_t x_grid = host_grid ? grid_w : gs_ptr[2 * b + 1];
        const int64_t n = y * x_grid;
        if (n <= 0) continue;
        torch::Tensor pe_interp;
        if (y == kJTP3PosEmbedH && x_grid == kJTP3PosEmbedW) {
            // No resize needed — just reshape.
            pe_interp = pos_embed.view({kJTP3PosEmbedH * kJTP3PosEmbedW, kJTP3EmbedDim})
                                 .to(x.dtype());
        } else {
            namespace F = torch::nn::functional;
            auto pe_resized = F::interpolate(
                pe_chw.to(torch::kFloat32),
                F::InterpolateFuncOptions()
                    .size(std::vector<int64_t>{y, x_grid})
                    .mode(torch::kBilinear)
                    .align_corners(false)
                    .antialias(true)
            );  // [1, 1152, y, x_grid]
            pe_interp = pe_resized
                .permute({0, 2, 3, 1})              // [1, y, x_grid, 1152]
                .reshape({n, kJTP3EmbedDim})
                .to(x.dtype());
        }
        x[b].slice(0, 0, n).add_(pe_interp);
    }
    return x;
}

// ---------- NaFlexAttention ----------

NaFlexAttentionImpl::NaFlexAttentionImpl() {
    qkv  = register_module("qkv",  foxburrow::nn::Linear(kJTP3EmbedDim, 3 * kJTP3EmbedDim, true));
    proj = register_module("proj", foxburrow::nn::Linear(kJTP3EmbedDim, kJTP3EmbedDim, true));
}

torch::Tensor NaFlexAttentionImpl::forward(const torch::Tensor& x,
                                           const torch::Tensor& attn_mask)
{
    // x: [B, S, 1152]
    const auto B = x.size(0);
    const auto S = x.size(1);
    auto h = qkv->forward(x);                        // [B, S, 3456]
    auto chunks = h.chunk(3, /*dim=*/-1);            // 3 × [B, S, 1152]
    const int head_dim = kJTP3EmbedDim / kJTP3NumHeads;   // 72
    auto q = chunks[0].view({B, S, kJTP3NumHeads, head_dim}).transpose(1, 2);
    auto k = chunks[1].view({B, S, kJTP3NumHeads, head_dim}).transpose(1, 2);
    auto v = chunks[2].view({B, S, kJTP3NumHeads, head_dim}).transpose(1, 2);

    // SDPA accepts a bool mask broadcasting over heads. attn_mask is [B, 1, 1, S].
    torch::Tensor mask_opt;
    if (attn_mask.defined()) mask_opt = attn_mask;

    auto attn = foxburrow::managed_attention(
        q, k, v, /*attn_mask=*/mask_opt, /*dropout_p=*/0.0, /*is_causal=*/false);
    attn = attn.transpose(1, 2).contiguous().view({B, S, kJTP3EmbedDim});
    return proj->forward(attn);
}

// ---------- NaFlexMlp ----------

NaFlexMlpImpl::NaFlexMlpImpl() {
    fc1 = register_module("fc1", foxburrow::nn::Linear(kJTP3EmbedDim, kJTP3MlpHidden, true));
    fc2 = register_module("fc2", foxburrow::nn::Linear(kJTP3MlpHidden, kJTP3EmbedDim, true));
}

torch::Tensor NaFlexMlpImpl::forward(const torch::Tensor& x) {
    auto h = fc1->forward(x);
    h = torch::gelu(h, /*approximate=*/"tanh");
    return fc2->forward(h);
}

// ---------- NaFlexBlock ----------

NaFlexBlockImpl::NaFlexBlockImpl() {
    norm1 = register_module("norm1", make_ln(kJTP3EmbedDim));
    attn  = register_module("attn",  NaFlexAttention());
    norm2 = register_module("norm2", make_ln(kJTP3EmbedDim));
    mlp   = register_module("mlp",   NaFlexMlp());
}

torch::Tensor NaFlexBlockImpl::forward(const torch::Tensor& x,
                                       const torch::Tensor& attn_mask)
{
    auto h = x + attn->forward(norm1->forward(x), attn_mask);
    h = h + mlp->forward(norm2->forward(h));
    return h;
}

// ---------- HydraPool ----------

HydraPoolImpl::HydraPoolImpl(const HydraPoolConfig& cfg)
    : cfg_(cfg), n_heads_(cfg.attn_dim / cfg.head_dim)
{
    if (cfg.attn_dim % cfg.head_dim != 0)
        throw std::invalid_argument("HydraPool: attn_dim % head_dim != 0");
    if (cfg.mid_blocks != 0)
        throw std::invalid_argument("HydraPool: mid_blocks > 0 not implemented in this port");
    // forward() views the kv output as 2*attn_dim; a tied-kv checkpoint would
    // size it attn_dim and the view would be wrong, so refuse it explicitly.
    if (cfg.tie_kv)
        throw std::invalid_argument("HydraPool: tie_kv checkpoints are not supported by this port");

    q = register_parameter("q",
        torch::empty({n_heads_, cfg.n_classes, cfg.head_dim}));
    const int kv_out = cfg.tie_kv ? cfg.attn_dim : (2 * cfg.attn_dim);
    kv = register_module("kv",
        foxburrow::nn::Linear(cfg.input_dim, kv_out, /*bias=*/false));

    if (cfg.ff_ratio > 0.0) {
        has_ff = true;
        const int hidden = static_cast<int>(cfg.attn_dim * cfg.ff_ratio);
        ff_norm = register_module("ff_norm", make_ln(cfg.attn_dim, /*affine=*/true));
        ff_in   = register_module("ff_in",
            foxburrow::nn::Linear(cfg.attn_dim, 2 * hidden, /*bias=*/false));
        ff_out  = register_module("ff_out",
            foxburrow::nn::Linear(hidden, cfg.attn_dim, /*bias=*/false));
    }

    // BatchLinear weight as a raw parameter; no bias in JTP-3 hydra.
    out_proj_weight = register_parameter("out_proj_weight",
        torch::empty({cfg.n_classes, cfg.attn_dim, 2 * cfg.output_dim}));
}

torch::Tensor HydraPoolImpl::forward(const torch::Tensor& x,
                                     const torch::Tensor& attn_mask)
{
    // x: [B, S, input_dim]
    const auto B = x.size(0);
    const auto S = x.size(1);

    // q is pre-normalized in the saved state. The reference's app.py
    // injects `state_dict["attn_pool._extra_state"] = {"q_normed": True}`
    // before loading, so HydraPool's `_forward_q()` returns `self.q`
    // as-is. Empirically the saved tensor has RMS=1.0 ± 0.0004 per
    // (head, class) row, confirming the norm is already baked in.
    // q: [H, C, D] → [B, H, C, D]
    auto q_b = q.unsqueeze(0).expand({B, n_heads_, cfg_.n_classes, cfg_.head_dim})
                .to(x.dtype());

    // kv: [B, S, 2*attn_dim] → split → reshape to [B, H, S, D] each
    auto kv_out = kv->forward(x);
    // rearrange "B S (n h e) -> n B h S e" with n=2, h=n_heads, e=head_dim
    auto kv_5d = kv_out.view({B, S, 2, n_heads_, cfg_.head_dim})
                       .permute({2, 0, 3, 1, 4});       // [2, B, H, S, D]
    auto k = kv_5d[0];
    auto v = kv_5d[1];

    // RMSNorm on k (no learned scale).
    k = rms_norm_no_affine(k, kRmsNormEps);

    // attn_mask [B, 1, 1, S] applies on the K side (the patch dimension).
    torch::Tensor mask_opt;
    if (attn_mask.defined()) mask_opt = attn_mask;

    auto attn = foxburrow::managed_attention(
        q_b, k, v, /*attn_mask=*/mask_opt, /*dropout_p=*/0.0, /*is_causal=*/false);
    // attn: [B, H, n_classes, D] → [B, n_classes, attn_dim]
    auto a = attn.transpose(1, 2).contiguous()
                 .view({B, cfg_.n_classes, cfg_.attn_dim});

    // Feedforward sub-block with residual.
    if (has_ff) {
        auto f = ff_norm->forward(a);
        f = ff_in->forward(f);
        f = swiglu(f);
        f = ff_out->forward(f);
        a = a + f;
    }

    // BatchLinear: per-class matmul.
    //   a: [B, n_classes, attn_dim]
    //   weight: [n_classes, attn_dim, 2*output_dim]
    //   out: [B, n_classes, 2*output_dim]
    // Use einsum "bce, cef -> bcf".
    auto out = torch::einsum("bce,cef->bcf", {a, out_proj_weight.to(a.dtype())});
    out = swiglu(out);   // → [B, n_classes, output_dim]
    return out;
}

// ---------- NaFlexViTHydra ----------

NaFlexViTHydraImpl::NaFlexViTHydraImpl(const HydraPoolConfig& head_cfg) {
    embeds = register_module("embeds", NaFlexEmbeds());
    blocks = register_module("blocks", torch::nn::ModuleList());
    for (int i = 0; i < kJTP3Depth; ++i) {
        blocks->push_back(NaFlexBlock());
    }
    norm = register_module("norm", make_ln(kJTP3EmbedDim));
    attn_pool = register_module("attn_pool", HydraPool(head_cfg));
}

torch::Tensor NaFlexViTHydraImpl::forward(const torch::Tensor& patches,
                                          const torch::Tensor& patch_coord,
                                          const torch::Tensor& patch_valid,
                                          int grid_h,
                                          int grid_w)
{
    // patches: [B, S, 768]
    // patch_coord: [B, S, 2]
    // patch_valid: [B, S] bool
    auto x = embeds->forward(patches, patch_coord, grid_h, grid_w);   // [B, S, 1152]

    // Build attention mask [B, 1, 1, S]
    auto attn_mask = patch_valid.unsqueeze(1).unsqueeze(2);

    for (std::size_t i = 0; i < blocks->size(); ++i) {
        x = blocks[i]->as<NaFlexBlockImpl>()->forward(x, attn_mask);
    }
    x = norm->forward(x);
    auto pooled = attn_pool->forward(x, attn_mask);   // [B, n_classes, 1]
    return pooled.flatten(/*start_dim=*/-2);          // [B, n_classes]
}

// ---------- Loader ----------

namespace {

// Maps our register-name convention to the safetensors keys.
//   blocks.N.attn.qkv.weight     → blocks.N.attn.qkv.weight             (1:1)
//   blocks.N.attn.proj.weight    → blocks.N.attn.proj.weight            (1:1)
//   blocks.N.mlp.fc1.weight      → blocks.N.mlp.fc1.weight              (1:1)
//   norm.weight                  → norm.weight                          (1:1)
//   embeds.proj.weight           → embeds.proj.weight                   (1:1)
//   embeds.pos_embed             → embeds.pos_embed                     (1:1)
//   attn_pool.q                  → attn_pool.q                          (1:1)
//   attn_pool.kv.weight          → attn_pool.kv.weight                  (1:1)
//   attn_pool.out_proj_weight    → attn_pool.out_proj.weight    (REMAP)
//   attn_pool.ff_norm.{w,b}      → attn_pool.ff_norm.{weight,bias}      (1:1)
//   attn_pool.ff_in.weight       → attn_pool.ff_in.weight               (1:1)
//   attn_pool.ff_out.weight      → attn_pool.ff_out.weight              (1:1)
std::optional<std::string> jtp3_key_mapper(const std::string& name) {
    if (name == "attn_pool.out_proj_weight") return "attn_pool.out_proj.weight";
    return name;
}

// Read string metadata from a SafetensorsFile.
std::string read_meta(SafetensorsFile& f, const std::string& key,
                      const std::string& fallback = "")
{
    const auto& meta = f.metadata();
    auto it = meta.find(key);
    if (it == meta.end()) return fallback;
    return it->second;
}

}  // namespace

LoadedJTP3 build_jtp3_tagger(const std::filesystem::path& weights_path,
                             torch::Device device, c10::ScalarType dtype)
{
    auto wf = SafetensorsFile::open(weights_path);

    // Validate architecture.
    const auto arch = read_meta(*wf, "modelspec.architecture");
    if (arch.rfind("naflexvit_so400m_patch16_siglip", 0) != 0) {
        throw std::runtime_error("JTP-3 loader: unsupported architecture '" + arch + "'");
    }
    const std::string head_kind = (arch.size() > 31) ? arch.substr(31) : "";
    if (head_kind != "+rr_hydra") {
        throw std::runtime_error("JTP-3 loader: unsupported head '" + head_kind +
                                 "' (only +rr_hydra supported)");
    }

    // Parse labels (newline-separated).
    const auto labels_str = read_meta(*wf, "classifier.labels");
    if (labels_str.empty()) {
        throw std::runtime_error("JTP-3 loader: missing classifier.labels metadata");
    }
    std::vector<std::string> tags;
    {
        std::string cur;
        for (char c : labels_str) {
            if (c == '\n') { tags.push_back(std::move(cur)); cur.clear(); }
            else            { cur += c; }
        }
        if (!cur.empty()) tags.push_back(std::move(cur));
    }

    // Derive HydraPool config from saved tensor shapes — mirror
    // HydraPool.for_state(state_dict) in the python loader.
    HydraPoolConfig hcfg{};
    {
        auto q_e = wf->get("attn_pool.q");
        if (!q_e) throw std::runtime_error("JTP-3 loader: missing attn_pool.q");
        if (q_e->shape.size() != 3) throw std::runtime_error("JTP-3: bad q shape");
        const int n_heads = static_cast<int>(q_e->shape[0]);
        hcfg.n_classes  = static_cast<int>(q_e->shape[1]);
        hcfg.head_dim   = static_cast<int>(q_e->shape[2]);
        hcfg.attn_dim   = n_heads * hcfg.head_dim;

        auto kv_e = wf->get("attn_pool.kv.weight");
        if (!kv_e) throw std::runtime_error("JTP-3 loader: missing attn_pool.kv.weight");
        hcfg.input_dim = static_cast<int>(kv_e->shape[1]);
        hcfg.tie_kv = (static_cast<int>(kv_e->shape[0]) == hcfg.attn_dim);

        auto op_e = wf->get("attn_pool.out_proj.weight");
        if (!op_e) throw std::runtime_error("JTP-3 loader: missing attn_pool.out_proj.weight");
        if (op_e->shape.size() != 3) throw std::runtime_error("JTP-3: bad out_proj shape");
        hcfg.output_dim = static_cast<int>(op_e->shape[2]) / 2;

        // ff_ratio from ff_out (if present)
        auto ffout_e = wf->get("attn_pool.ff_out.weight");
        if (ffout_e) {
            // weight is [attn_dim, hidden]; hidden = shape[1]
            const double hidden = static_cast<double>(ffout_e->shape[1]) + 0.5;
            hcfg.ff_ratio = hidden / static_cast<double>(hcfg.attn_dim);
        } else {
            hcfg.ff_ratio = 0.0;
        }

        // mid_blocks: count any "attn_pool.mid_blocks.N.*" keys.
        int max_mid = -1;
        for (const auto& k : wf->keys()) {
            const std::string p = "attn_pool.mid_blocks.";
            if (k.rfind(p, 0) != 0) continue;
            std::size_t i = p.size();
            int n = 0;
            while (i < k.size() && std::isdigit(static_cast<unsigned char>(k[i]))) {
                n = n * 10 + (k[i] - '0'); ++i;
            }
            if (n > max_mid) max_mid = n;
        }
        hcfg.mid_blocks = max_mid + 1;
    }

    spdlog::info("JTP-3 head config: attn_dim={} head_dim={} n_classes={} input_dim={} ff_ratio={:.3f} output_dim={} mid_blocks={} tie_kv={}",
                 hcfg.attn_dim, hcfg.head_dim, hcfg.n_classes, hcfg.input_dim,
                 hcfg.ff_ratio, hcfg.output_dim, hcfg.mid_blocks, hcfg.tie_kv);

    // Build module and load weights.
    auto model = NaFlexViTHydra(hcfg);
    model->to(device, dtype);
    auto stats = load_state_dict(*model, *wf, jtp3_key_mapper, device, dtype);
    if (!stats.missing.empty() || !stats.shape_mismatches.empty()) {
        spdlog::warn("JTP-3: load reported missing={} mismatched={}",
                     stats.missing.size(), stats.shape_mismatches.size());
        for (std::size_t i = 0; i < std::min<std::size_t>(stats.missing.size(), 5); ++i) {
            spdlog::warn("  MISSING: {}", stats.missing[i]);
        }
        for (std::size_t i = 0; i < std::min<std::size_t>(stats.shape_mismatches.size(), 5); ++i) {
            spdlog::warn("  MISMATCH: {}", stats.shape_mismatches[i]);
        }
    }
    model->eval();
    spdlog::info("JTP-3: loaded {} params ({:.1f} MiB), {} labels to {} @ {}",
                 stats.params_loaded, stats.bytes_copied / (1024.0 * 1024.0),
                 tags.size(), device.str(), c10::toString(dtype));
    return {model, std::move(tags)};
}

// ---------- Preprocessing ----------

// Equivalent of get_image_size_for_seq in model.py — binary-search the
// largest scale ratio s ∈ (eps, 1] such that
//   ceil(h*s/16) * ceil(w*s/16) ≤ max_seq_len
// Returns (Hp, Wp) = (target_h / 16, target_w / 16).
// Non-static: Hydra 3.5 (hydra35.cpp) shares the identical sizing rule.
std::pair<int, int> jtp3_grid_for_image(int h, int w,
                                        int patch_size, int max_seq_len)
{
    constexpr double max_ratio = 1.0;
    constexpr double eps = 1e-5;
    // Maximum patch grid if we scale to <= 1x.
    int max_py = std::max(1, (h * 1) / patch_size);
    int max_px = std::max(1, (w * 1) / patch_size);
    if (max_py * max_px <= max_seq_len) {
        return {max_py, max_px};
    }
    auto patchify = [&](double ratio) {
        int py = std::min(static_cast<int>(std::ceil((h * ratio) / patch_size)), max_py);
        int px = std::min(static_cast<int>(std::ceil((w * ratio) / patch_size)), max_px);
        return std::make_pair(py, px);
    };
    auto [py, px] = patchify(eps);
    if (py * px > max_seq_len) {
        throw std::runtime_error("JTP-3 preprocess: image too large for max_seq_len");
    }
    double lo = eps, hi = max_ratio;
    while ((hi - lo) >= eps) {
        const double mid = 0.5 * (lo + hi);
        auto [mpy, mpx] = patchify(mid);
        const int seq = mpy * mpx;
        if (seq > max_seq_len) { hi = mid; continue; }
        lo = mid; py = mpy; px = mpx;
        if (seq == max_seq_len) break;
    }
    return {py, px};
}

JTP3Patches jtp3_preprocess(const torch::Tensor& rgba_or_rgb_u8_hwc,
                            torch::Device device, c10::ScalarType dtype,
                            int max_seq_len, int patch_size)
{
    if (rgba_or_rgb_u8_hwc.dim() != 3 ||
        rgba_or_rgb_u8_hwc.scalar_type() != torch::kUInt8)
    {
        throw std::invalid_argument("jtp3_preprocess: input must be [H, W, C] uint8");
    }
    const auto Hi = static_cast<int>(rgba_or_rgb_u8_hwc.size(0));
    const auto Wi = static_cast<int>(rgba_or_rgb_u8_hwc.size(1));
    const auto Ci = static_cast<int>(rgba_or_rgb_u8_hwc.size(2));
    if (Ci != 3 && Ci != 4) {
        throw std::invalid_argument("jtp3_preprocess: expected 3 or 4 channel input");
    }

    // 1. Pick the target patch grid (Hp, Wp) for this image.
    auto [Hp, Wp] = jtp3_grid_for_image(Hi, Wi, patch_size, max_seq_len);
    const int target_h = Hp * patch_size;
    const int target_w = Wp * patch_size;

    // 2. Lanczos-3 resize (PIL-compatible) to (target_h, target_w).
    auto resized = lanczos_resize_u8(rgba_or_rgb_u8_hwc, target_h, target_w);

    // 3. If RGBA, composite over transparent (zero RGB where alpha=0) and
    //    drop alpha — matches PIL's RGBa premultiplied conversion behaviour.
    //    The model.py uses np.asarray(img)[:, :, :3], i.e. takes only the
    //    first 3 channels of an RGBa-premultiplied tensor.
    torch::Tensor rgb;
    if (Ci == 4) {
        auto f = resized.to(torch::kFloat32).div(255.0f);
        auto alpha = f.slice(2, 3, 4);                  // [H, W, 1]
        auto rgb_f = f.slice(2, 0, 3) * alpha;          // RGBa premultiplied
        rgb = (rgb_f * 255.0f).clamp(0.0f, 255.0f).to(torch::kUInt8);
    } else {
        rgb = resized;
    }

    // 4. Patchify: rearrange "(Hp p1) (Wp p2) c -> Hp Wp (p1 p2 c)"
    //    using contiguous ops:
    //      reshape  [Hp, p1, Wp, p2, c]
    //      permute  [Hp, Wp, p1, p2, c]
    //      reshape  [Hp*Wp, p1*p2*c]
    auto packed = rgb
        .view({Hp, patch_size, Wp, patch_size, 3})
        .permute({0, 2, 1, 3, 4})
        .contiguous()
        .view({Hp * Wp, kJTP3PatchInDim});

    // 5. Pad to max_seq_len (zeros), build coords + valid mask.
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
        cptr[idx * 2 + 0] = idx / Wp;     // y
        cptr[idx * 2 + 1] = idx % Wp;     // x
    }
    valid.slice(0, 0, n).fill_(true);

    // 6. To model dtype/device, with [1, ...] batch dim. JTP-3 normalizes
    //    uint8 [0, 255] → fp [-1, 1] (the same shift the reference does:
    //    `patches.to(bfloat16).div_(127.5).sub_(1.0)`). This matches the
    //    SigLIP 2 NaFleX preconditioning the first patch-embed Linear was
    //    trained against; feeding [0, 1] instead of [-1, 1] biases every
    //    activation downstream and produces nonsense tags (e.g. "human"
    //    > 0.5 on a fox).
    auto patches_f = patches.to(torch::kFloat32).div_(127.5f).sub_(1.0f)
                            .unsqueeze(0)
                            .to(device, dtype);
    auto coords_d  = coords.unsqueeze(0).to(device);
    auto valid_d   = valid.unsqueeze(0).to(device);

    return {patches_f, coords_d, valid_d, Hp, Wp};
}

}  // namespace foxburrow
