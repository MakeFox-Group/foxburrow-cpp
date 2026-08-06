#include "foxburrow/minimax_h3_vae.hpp"

#include <ATen/ATen.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>

namespace foxburrow {

namespace {

using torch::indexing::Slice;

torch::Tensor rms_norm_affine(const torch::Tensor& x, const torch::Tensor& w, double eps) {
    auto f = x.to(torch::kFloat32);
    auto n = f * torch::rsqrt(f.pow(2).mean(-1, /*keepdim=*/true) + eps);
    if (w.defined() && w.numel() > 0) n = n * w.to(torch::kFloat32);
    return n.to(x.scalar_type());
}

torch::Tensor layer_norm_affine(const torch::Tensor& x, const torch::Tensor& w,
                                const torch::Tensor& b, double eps) {
    auto f = x.to(torch::kFloat32);
    auto mu = f.mean(-1, /*keepdim=*/true);
    auto var = f.var(-1, /*unbiased=*/false, /*keepdim=*/true);
    auto n = (f - mu) * torch::rsqrt(var + eps);
    n = n * w.to(torch::kFloat32) + b.to(torch::kFloat32);
    return n.to(x.scalar_type());
}

}  // namespace

std::vector<torch::Tensor> minimax_h3_vae_rope(int64_t t, int64_t h, int64_t w,
                                               int64_t suffix, int64_t rope_dim,
                                               double theta, torch::Device dev,
                                               c10::ScalarType dt) {
    // create_token_ids: cell CENTRES normalised to [-1, 1] per axis.
    auto axis = [&](int64_t n) {
        auto c = torch::arange(0.5, static_cast<double>(n), 1.0,
                               torch::TensorOptions().dtype(torch::kFloat32).device(dev));
        return 2.0 * (c / static_cast<double>(n)) - 1.0;
    };
    auto mesh = torch::meshgrid({axis(t), axis(h), axis(w)}, "ij");
    auto ids = torch::stack({mesh[0].reshape(-1), mesh[1].reshape(-1), mesh[2].reshape(-1)}, -1);
    if (suffix > 0) {
        // Register/sink tokens sit at the origin — they are not spatial, and
        // giving them real coordinates would let rope rotate a sink.
        ids = torch::cat({ids, torch::zeros({suffix, 3},
                                            torch::TensorOptions().dtype(torch::kFloat32).device(dev))}, 0);
    }
    // inv_freq = 1 / theta ** arange(0, 1, 2*n_dim/rope_dim)
    const int64_t n_dim = 3;
    const double step = 2.0 * static_cast<double>(n_dim) / static_cast<double>(rope_dim);
    std::vector<float> exps;
    for (double e = 0.0; e < 1.0 - 1e-12; e += step) exps.push_back(static_cast<float>(e));
    auto ex = torch::tensor(exps, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    auto inv = torch::pow(theta, -ex);                        // [rope_dim/(2*3)]

    // angle_scale 2*pi, then flatten (axis, freq) -> a single angle vector
    auto ang = (2.0 * M_PI) * ids.unsqueeze(-1) * inv.view({1, 1, -1});  // [S,3,F]
    ang = ang.flatten(1, 2);                                             // [S, 3F]
    return {ang.cos().to(dt), ang.sin().to(dt)};
}

// ---------------------------------------------------------------------------
H3VaeFeedForwardImpl::H3VaeFeedForwardImpl(int64_t dim, int64_t inner)
    : dim_(dim), inner_(inner) { H3VaeFeedForwardImpl::reset(); }

void H3VaeFeedForwardImpl::reset() {
    w1 = register_module("w1", nn::Linear(dim_, inner_ * 2, true));
    w2 = register_module("w2", nn::Linear(inner_, dim_, true));
}

torch::Tensor H3VaeFeedForwardImpl::forward(const torch::Tensor& x) {
    auto h = w1->forward(x);
    auto gate = h.narrow(-1, 0, inner_);
    auto val  = h.narrow(-1, inner_, inner_);
    return w2->forward(torch::silu(gate) * val);
}

// ---------------------------------------------------------------------------
H3VaeAttentionImpl::H3VaeAttentionImpl(int heads, int64_t dim_head, double eps)
    : heads_(heads), dim_head_(dim_head), eps_(eps) { H3VaeAttentionImpl::reset(); }

void H3VaeAttentionImpl::reset() {
    const int64_t inner = heads_ * dim_head_;
    to_qkv = register_module("to_qkv", nn::Linear(inner, inner * 3, true));
    to_out = register_module("to_out", nn::Linear(inner, inner, true));
}

torch::Tensor H3VaeAttentionImpl::forward(const torch::Tensor& x,
                                          const std::vector<torch::Tensor>& rope) {
    const int64_t b = x.size(0), s = x.size(1);
    // The reference views qkv as [B, S, heads, 3*dim_head] and chunks the LAST
    // dim — so q/k/v are interleaved PER HEAD, not three contiguous blocks.
    auto qkv = to_qkv->forward(x).view({b, s, heads_, 3 * dim_head_});
    auto q = qkv.narrow(-1, 0, dim_head_);
    auto k = qkv.narrow(-1, dim_head_, dim_head_);
    auto v = qkv.narrow(-1, 2 * dim_head_, dim_head_);

    // No affine: elementwise_affine=False, and the checkpoint has no weights.
    q = rms_norm_affine(q, torch::Tensor{}, eps_);
    k = rms_norm_affine(k, torch::Tensor{}, eps_);

    if (rope.size() == 2 && rope[0].defined()) {
        const int64_t half = rope[0].size(-1);      // rope covers 2*half channels
        auto apply = [&](torch::Tensor t) {
            auto rot  = t.narrow(-1, 0, half * 2);
            auto pass = t.narrow(-1, half * 2, dim_head_ - half * 2);
            auto a = rot.narrow(-1, 0, half);
            auto bb = rot.narrow(-1, half, half);
            auto c  = rope[0].view({1, s, 1, half});
            auto sn = rope[1].view({1, s, 1, half});
            return torch::cat({a * c - bb * sn, a * sn + bb * c, pass}, -1);
        };
        q = apply(q);
        k = apply(k);
    }

    auto o = at::scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                              v.transpose(1, 2));
    o = o.transpose(1, 2).reshape({b, s, heads_ * dim_head_});
    // The reference nan_to_num_s here: the zero sink row can produce NaN under
    // some attention kernels, and one NaN propagates to the whole frame.
    return to_out->forward(torch::nan_to_num(o, 0.0));
}

// ---------------------------------------------------------------------------
H3VaeBlockImpl::H3VaeBlockImpl(const MinimaxH3VaeConfig& cfg) : cfg_(cfg) {
    H3VaeBlockImpl::reset();
}

void H3VaeBlockImpl::reset() {
    attn = register_module("attn", H3VaeAttention(cfg_.heads, cfg_.dim_head, cfg_.eps));
    ff   = register_module("ff", H3VaeFeedForward(cfg_.dim, cfg_.ff_inner));
    norm1_w = register_parameter("norm1_w", torch::empty({cfg_.dim}));
    norm2_w = register_parameter("norm2_w", torch::empty({cfg_.dim}));
    scale1  = register_parameter("scale1",  torch::empty({cfg_.dim}));
    scale2  = register_parameter("scale2",  torch::empty({cfg_.dim}));
}

torch::Tensor H3VaeBlockImpl::forward(const torch::Tensor& x_in,
                                      const std::vector<torch::Tensor>& rope) {
    // Residuals are SCALED by learned per-channel vectors, not added plain.
    auto x = x_in + attn->forward(rms_norm_affine(x_in, norm1_w, cfg_.eps), rope)
                        * scale1.to(x_in.dtype());
    return x + ff->forward(rms_norm_affine(x, norm2_w, cfg_.eps)) * scale2.to(x.dtype());
}

// ---------------------------------------------------------------------------
MinimaxH3VideoVAEImpl::MinimaxH3VideoVAEImpl(const MinimaxH3VaeConfig& cfg) : cfg_(cfg) {
    MinimaxH3VideoVAEImpl::reset();
}

void MinimaxH3VideoVAEImpl::reset() {
    x_embedder = register_module("x_embedder", nn::Linear(cfg_.latent_ch, cfg_.dim, true));
    proj_out   = register_module("proj_out",
        nn::Linear(cfg_.dim, cfg_.out_ch * cfg_.patch_t * cfg_.patch * cfg_.patch, true));
    register_tokens = register_parameter("register_tokens",
        torch::empty({1, cfg_.register_tokens, cfg_.dim}));
    norm_out_w = register_parameter("norm_out_w", torch::empty({cfg_.dim}));
    norm_out_b = register_parameter("norm_out_b", torch::empty({cfg_.dim}));
    blocks_.clear();
    for (int i = 0; i < cfg_.num_layers; ++i)
        blocks_.push_back(register_module("block" + std::to_string(i), H3VaeBlock(cfg_)));
    latents_mean = register_buffer("latents_mean", torch::zeros({cfg_.latent_ch}));
    latents_std  = register_buffer("latents_std",  torch::ones({cfg_.latent_ch}));
    // Pixel de-normalisation. The reference keeps these as plain constants
    // rather than checkpoint tensors, so they default here and are overwritten
    // if the file happens to carry them.
    pixel_mean = register_buffer("pixel_mean", torch::full({1}, 0.5));
    pixel_std  = register_buffer("pixel_std",  torch::full({1}, 0.5));
}

MinimaxH3VaeConfig MinimaxH3VideoVAEImpl::config_from_file(SafetensorsFile& f) {
    MinimaxH3VaeConfig c;
    auto dim = [&](const std::string& k, int axis) -> int64_t {
        auto e = f.get(k);
        if (!e) throw std::runtime_error("minimax-h3 vae: missing '" + k + "'");
        return static_cast<int64_t>(e->shape.at(static_cast<std::size_t>(axis)));
    };
    c.dim        = dim("decoder.x_embedder.weight", 0);
    c.latent_ch  = dim("decoder.x_embedder.weight", 1);
    c.dim_head   = 64;
    c.heads      = static_cast<int>(c.dim / c.dim_head);
    c.ff_inner   = dim("decoder.transformer_blocks.0.ff.w2.weight", 1);
    // proj_out = out_ch * patch_t * patch^2; out_ch and patch_t are fixed by
    // the VAE's 16x/4x compression, so patch follows.
    const int64_t po = dim("decoder.proj_out.weight", 0);
    c.patch = static_cast<int64_t>(std::llround(std::sqrt(
        static_cast<double>(po) / static_cast<double>(c.out_ch * c.patch_t))));
    c.register_tokens = static_cast<int>(dim("decoder.register_tokens", 1));
    int layers = 0;
    for (const auto& k : f.keys()) {
        const std::string pre = "decoder.transformer_blocks.";
        if (k.rfind(pre, 0) == 0) {
            const auto rest = k.substr(pre.size());
            const auto dot = rest.find('.');
            if (dot != std::string::npos)
                layers = std::max(layers, std::stoi(rest.substr(0, dot)) + 1);
        }
    }
    c.num_layers = layers;
    return c;
}

void MinimaxH3VideoVAEImpl::load(SafetensorsFile& f, torch::Device device,
                                 c10::ScalarType dtype) {
    torch::NoGradGuard ng;
    int loaded = 0, missing = 0;
    auto put = [&](torch::Tensor dst, const std::string& key, c10::ScalarType dt) {
        auto e = f.get(key);
        if (!e) { ++missing; return; }
        dst.set_data(f.materialize(key).to(dt).to(device));
        ++loaded;
    };
    auto put_lin = [&](nn::Linear& l, const std::string& base) {
        put(l->weight, base + ".weight", dtype);
        if (l->bias.defined()) put(l->bias, base + ".bias", dtype);
    };

    put_lin(x_embedder, "decoder.x_embedder");
    put_lin(proj_out,   "decoder.proj_out");
    put(register_tokens, "decoder.register_tokens", dtype);
    put(norm_out_w, "decoder.norm_out.weight", dtype);
    put(norm_out_b, "decoder.norm_out.bias", dtype);
    for (int i = 0; i < cfg_.num_layers; ++i) {
        const std::string p = "decoder.transformer_blocks." + std::to_string(i) + ".";
        auto& b = blocks_[static_cast<std::size_t>(i)];
        put_lin(b->attn->to_qkv, p + "attn.to_qkv");
        put_lin(b->attn->to_out, p + "attn.to_out");
        put_lin(b->ff->w1, p + "ff.w1");
        put_lin(b->ff->w2, p + "ff.w2");
        put(b->norm1_w, p + "norm1.weight", dtype);
        put(b->norm2_w, p + "norm2.weight", dtype);
        put(b->scale1,  p + "scale1", dtype);
        put(b->scale2,  p + "scale2", dtype);
    }
    // Latent normalisation is NOT optional: the sampler works in normalised
    // space and these undo it. A missing pair decodes to grey.
    put(latents_mean, "latents_mean", torch::kFloat32);
    put(latents_std,  "latents_std",  torch::kFloat32);

    spdlog::info("[minimax-h3-vae] decoder loaded: {} tensors ({} missing), "
                 "{} blocks dim {} on {}",
                 loaded, missing, cfg_.num_layers, cfg_.dim, device.str());
    if (missing > 0)
        throw std::runtime_error("minimax-h3 vae: " + std::to_string(missing) +
                                 " tensors missing from the checkpoint");
}

torch::Tensor MinimaxH3VideoVAEImpl::decode_chunk(const torch::Tensor& z) {
    torch::NoGradGuard ng;
    const int64_t B = z.size(0), T = z.size(2), H = z.size(3), W = z.size(4);
    const int64_t patches = T * H * W;
    const int64_t suffix = cfg_.register_tokens + 1;   // registers + one zero sink

    // [B,C,T,H,W] -> [B, T*H*W, C]
    auto h = x_embedder->forward(z.flatten(2).transpose(1, 2));
    auto regs = register_tokens.to(h.dtype()).expand({B, -1, -1});
    auto sink = torch::zeros_like(h.narrow(1, 0, 1));
    h = torch::cat({h, regs, sink}, 1);

    const int64_t rope_dim = static_cast<int64_t>(
        std::llround(static_cast<double>(cfg_.dim_head) * cfg_.rope_dim_ratio));
    auto rope = minimax_h3_vae_rope(T, H, W, suffix, rope_dim, cfg_.rope_theta,
                                    z.device(), h.scalar_type());

    for (auto& b : blocks_) h = b->forward(h, rope);

    auto out = proj_out->forward(layer_norm_affine(h, norm_out_w, norm_out_b, cfg_.eps));
    out = out.narrow(1, 0, patches);   // drop the 5 non-pixel rows

    // [B, T,H,W, C, pt, ph, pw] -> [B, C, T*pt, H*ph, W*pw]
    out = out.view({B, T, H, W, cfg_.out_ch, cfg_.patch_t, cfg_.patch, cfg_.patch});
    out = out.permute({0, 4, 1, 5, 2, 6, 3, 7}).contiguous();
    return out.reshape({B, cfg_.out_ch, T * cfg_.patch_t, H * cfg_.patch, W * cfg_.patch});
}

torch::Tensor MinimaxH3VideoVAEImpl::decode(const torch::Tensor& z_in) {
    torch::NoGradGuard ng;
    // Undo the sampler's normalisation before the decoder sees the latents.
    auto lm = latents_mean.view({1, -1, 1, 1, 1}).to(z_in.options());
    auto ls = latents_std.view({1, -1, 1, 1, 1}).to(z_in.options());
    auto z = z_in * ls + lm;

    torch::Tensor dec;
    if (z.size(2) == 1) {
        dec = decode_chunk(z).narrow(2, -1, 1);
    } else {
        // Chunked temporal decode with overlap, so a long clip does not need one
        // allocation the size of the whole video.
        const int64_t chunk = cfg_.tokens_chunk();
        const int64_t ov    = cfg_.token_overlap();
        const int64_t T     = z.size(2);
        std::vector<torch::Tensor> parts;
        for (int64_t s = 0; s < T; s += chunk) {
            const int64_t e = std::min(T, s + chunk + ov);
            auto part = decode_chunk(z.narrow(2, s, e - s));
            // Drop the overlap tail so consecutive chunks abut exactly.
            const int64_t keep = std::min<int64_t>(part.size(2), chunk * cfg_.vae_ratio_t);
            parts.push_back(part.narrow(2, 0, keep));
            if (e >= T) break;
        }
        dec = parts.size() == 1 ? parts[0] : torch::cat(parts, 2);
    }

    dec = dec.to(torch::kFloat32)
              .mul(pixel_std.to(dec.device()))
              .add(pixel_mean.to(dec.device()))
              .clamp(0.0, 1.0)
              .mul(2.0)
              .sub(1.0);
    return dec;
}

}  // namespace foxburrow
