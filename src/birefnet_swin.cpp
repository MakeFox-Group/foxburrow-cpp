#include "foxburrow/birefnet_swin.hpp"
#include "foxburrow/block_prefetcher.hpp"   // run_blocks: the layer stack as a plan repeat
#include "foxburrow/plan_access.hpp"

#include <cmath>
#include <stdexcept>

namespace foxburrow {

namespace {

constexpr double kViTNormEps = 1e-5;   // matches PyTorch's nn.LayerNorm default

foxburrow::nn::LayerNorm make_ln(int dim) {
    return foxburrow::nn::LayerNorm(std::vector<int64_t>{dim}, kViTNormEps, /*affine=*/true);
}

torch::Tensor roll_spatial(const torch::Tensor& input, std::int64_t shift) {
    auto value = input;
    for (const std::int64_t axis : {1, 2}) {
        // The installed multi-axis CUDA roll executes the two single-axis
        // rolls in order, normalizing each input before allocating its output.
        if (value.is_meta()) {
            const auto contiguous = value.contiguous();
            value = at::empty_like(contiguous, {}, at::MemoryFormat::Contiguous);
        } else {
            value = torch::roll(value, {shift}, {axis});
        }
    }
    return value;
}

// window_partition: [B, H, W, C] → [B*nW, ws, ws, C]
torch::Tensor window_partition(const torch::Tensor& x, int ws) {
    const auto B = x.size(0), H = x.size(1), W = x.size(2), C = x.size(3);
    auto y = x.view({B, H / ws, ws, W / ws, ws, C});
    return y.permute({0, 1, 3, 2, 4, 5}).contiguous().view({-1, ws, ws, C});
}

// Inverse: [B*nW, ws, ws, C] → [B, H, W, C]
torch::Tensor window_reverse(const torch::Tensor& windows, int ws, int H, int W) {
    const auto nW_x_B = windows.size(0);
    const auto B = nW_x_B / ((H / ws) * (W / ws));
    auto x = windows.view({B, H / ws, W / ws, ws, ws, -1});
    return x.permute({0, 1, 3, 2, 4, 5}).contiguous().view({B, H, W, -1});
}

// Build the cyclic-shift attention mask for SW-MSA at a given (Hp, Wp).
torch::Tensor build_swmsa_mask(int Hp, int Wp, int ws, int shift,
                               torch::Device dev, c10::ScalarType dtype)
{
    // 1, Hp, Wp, 1 — region labels
    auto img_mask = torch::zeros({1, Hp, Wp, 1},
                                  torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    int cnt = 0;
    const std::vector<std::pair<int, int>> hs = {{0, Hp - ws}, {Hp - ws, Hp - shift}, {Hp - shift, Hp}};
    const std::vector<std::pair<int, int>> ws_ = {{0, Wp - ws}, {Wp - ws, Wp - shift}, {Wp - shift, Wp}};
    for (auto [h0, h1] : hs) {
        for (auto [w0, w1] : ws_) {
            img_mask.slice(1, h0, h1).slice(2, w0, w1).fill_(static_cast<float>(cnt));
            ++cnt;
        }
    }
    auto mask_windows = window_partition(img_mask, ws);            // [nW, ws, ws, 1]
    mask_windows = mask_windows.view({-1, ws * ws});               // [nW, ws*ws]
    auto attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2);  // [nW, ws*ws, ws*ws]
    attn_mask = attn_mask.masked_fill(attn_mask != 0, -100.0)
                          .masked_fill(attn_mask == 0, 0.0);
    return attn_mask.to(dtype);
}

}  // namespace

// ---------- SwinMlp ----------

SwinMlpImpl::SwinMlpImpl(int dim, int hidden) {
    fc1 = register_module("fc1", foxburrow::nn::Linear(dim, hidden, /*bias=*/true));
    fc2 = register_module("fc2", foxburrow::nn::Linear(hidden, dim, /*bias=*/true));
}

torch::Tensor SwinMlpImpl::forward(const torch::Tensor& x) {
    return fc2->forward(torch::gelu(fc1->forward(x)));
}

// ---------- WindowAttention ----------

WindowAttentionImpl::WindowAttentionImpl(int dim, int window_size, int num_heads)
    : dim_(dim), num_heads_(num_heads), head_dim_(dim / num_heads),
      window_size_(window_size), scale_(1.0 / std::sqrt(static_cast<double>(head_dim_)))
{
    if (dim % num_heads != 0)
        throw std::invalid_argument("WindowAttention: dim % heads != 0");

    relative_position_bias_table = register_parameter(
        "relative_position_bias_table",
        torch::empty({(2 * window_size - 1) * (2 * window_size - 1), num_heads}));

    // Precompute the relative_position_index buffer once. The loader writes
    // this exact value into the parameter slot too (it's in the .safetensors),
    // so we register as a buffer; load_state_dict will overwrite it.
    {
        auto coords_h = torch::arange(window_size, torch::TensorOptions().dtype(torch::kLong));
        auto coords_w = torch::arange(window_size, torch::TensorOptions().dtype(torch::kLong));
        auto coords = torch::stack(at::meshgrid({coords_h, coords_w}, "ij"));   // [2, Wh, Ww]
        coords = coords.flatten(1);   // [2, Wh*Ww]
        auto rel = coords.unsqueeze(2) - coords.unsqueeze(1);     // [2, Wh*Ww, Wh*Ww]
        rel = rel.permute({1, 2, 0}).contiguous();                 // [Wh*Ww, Wh*Ww, 2]
        rel.index({"...", 0}) += window_size - 1;
        rel.index({"...", 1}) += window_size - 1;
        rel.index({"...", 0}) *= 2 * window_size - 1;
        auto idx = rel.sum(-1);   // [Wh*Ww, Wh*Ww]
        relative_position_index = register_buffer("relative_position_index", idx);
    }

    qkv  = register_module("qkv",  foxburrow::nn::Linear(dim, 3 * dim, /*bias=*/true));
    proj = register_module("proj", foxburrow::nn::Linear(dim, dim, /*bias=*/true));
}

torch::Tensor WindowAttentionImpl::forward(const torch::Tensor& x,
                                           const torch::Tensor& mask)
{
    const auto B_ = x.size(0);   // = nW*B
    const auto N  = x.size(1);   // = Wh*Ww
    const auto C  = x.size(2);

    auto qkv_out = qkv->forward(x)
                       .view({B_, N, 3, num_heads_, head_dim_})
                       .permute({2, 0, 3, 1, 4});   // [3, B_, H, N, d]
    auto q = qkv_out[0] * scale_;
    auto k = qkv_out[1];
    auto v = qkv_out[2];

    auto attn = fb::matmul(q, k.transpose(-2, -1));    // [B_, H, N, N]

    // Relative position bias: [Wh*Ww*Wh*Ww, heads] → [Wh*Ww, Wh*Ww, heads] → [heads, Wh*Ww, Wh*Ww]
    auto rpi = relative_position_index.view({-1});
    auto bias = relative_position_bias_table.index_select(0, rpi)
                    .view({window_size_ * window_size_,
                           window_size_ * window_size_,
                           num_heads_})
                    .permute({2, 0, 1})
                    .contiguous();
    attn = attn + bias.unsqueeze(0).to(attn.dtype());

    if (mask.defined()) {
        const auto nW = mask.size(0);
        attn = attn.view({B_ / nW, nW, num_heads_, N, N})
                   + mask.unsqueeze(1).unsqueeze(0).to(attn.dtype());
        attn = attn.view({B_, num_heads_, N, N});
    }
    attn = torch::softmax(attn, -1);

    auto out = fb::matmul(attn, v)
                   .transpose(1, 2).contiguous()
                   .view({B_, N, C});
    return proj->forward(out);
}

// ---------- SwinBlock ----------

SwinBlockImpl::SwinBlockImpl(int dim, int num_heads, int window_size,
                             int shift_size, double mlp_ratio)
    : dim_(dim), num_heads_(num_heads),
      window_size_(window_size), shift_size_(shift_size)
{
    norm1 = register_module("norm1", make_ln(dim));
    attn  = register_module("attn",  WindowAttention(dim, window_size, num_heads));
    norm2 = register_module("norm2", make_ln(dim));
    mlp   = register_module("mlp",   SwinMlp(dim, static_cast<int>(dim * mlp_ratio)));
}

torch::Tensor SwinBlockImpl::forward(const torch::Tensor& x_in,
                                     const torch::Tensor& attn_mask, int H, int W)
{
    if (H <= 0 || W <= 0)
        throw std::runtime_error("SwinBlock: invalid invocation geometry");

    const auto B = x_in.size(0);
    const auto L = x_in.size(1);
    const auto C = x_in.size(2);
    if (L != H * W)
        throw std::runtime_error("SwinBlock: L != H*W");

    auto shortcut = x_in;
    auto x = norm1->forward(x_in).view({B, H, W, C});

    // Pad to multiples of window size.
    const int pad_r = (window_size_ - W % window_size_) % window_size_;
    const int pad_b = (window_size_ - H % window_size_) % window_size_;
    if (pad_r > 0 || pad_b > 0) {
        namespace F = torch::nn::functional;
        x = F::pad(x, F::PadFuncOptions({0, 0, 0, pad_r, 0, pad_b}));
    }
    const int Hp = static_cast<int>(x.size(1));
    const int Wp = static_cast<int>(x.size(2));

    // Cyclic shift.
    torch::Tensor shifted = x;
    if (shift_size_ > 0) {
        shifted = roll_spatial(x, -shift_size_);
    }

    // W-MSA / SW-MSA.
    auto x_windows = window_partition(shifted, window_size_);    // [B*nW, ws, ws, C]
    x_windows = x_windows.view({-1, window_size_ * window_size_, C});

    auto attn_windows = attn->forward(
        x_windows,
        shift_size_ > 0 ? attn_mask : torch::Tensor());
    attn_windows = attn_windows.view({-1, window_size_, window_size_, C});

    shifted = window_reverse(attn_windows, window_size_, Hp, Wp);
    auto y = (shift_size_ > 0)
        ? roll_spatial(shifted, shift_size_)
        : shifted;

    if (pad_r > 0 || pad_b > 0) y = y.slice(1, 0, H).slice(2, 0, W).contiguous();
    y = y.view({B, H * W, C});

    auto z = shortcut + y;
    z = z + mlp->forward(norm2->forward(z));
    return z;
}

// ---------- PatchMerging ----------

PatchMergingImpl::PatchMergingImpl(int dim) : dim_(dim) {
    reduction = register_module("reduction",
        foxburrow::nn::Linear(4 * dim, 2 * dim, /*bias=*/false));
    norm = register_module("norm", make_ln(4 * dim));
}

torch::Tensor PatchMergingImpl::forward(const torch::Tensor& x_in, int H, int W) {
    const auto B = x_in.size(0);
    const auto C = x_in.size(2);
    auto x = x_in.view({B, H, W, C});

    if (H % 2 == 1 || W % 2 == 1) {
        namespace F = torch::nn::functional;
        x = F::pad(x, F::PadFuncOptions({0, 0, 0, W % 2, 0, H % 2}));
    }
    auto x0 = x.slice(1, 0, x.size(1), 2).slice(2, 0, x.size(2), 2);
    auto x1 = x.slice(1, 1, x.size(1), 2).slice(2, 0, x.size(2), 2);
    auto x2 = x.slice(1, 0, x.size(1), 2).slice(2, 1, x.size(2), 2);
    auto x3 = x.slice(1, 1, x.size(1), 2).slice(2, 1, x.size(2), 2);
    auto y = torch::cat({x0, x1, x2, x3}, /*dim=*/-1);
    y = y.view({B, -1, 4 * C});
    y = norm->forward(y);
    return reduction->forward(y);
}

// ---------- BasicLayer ----------

BasicLayerImpl::BasicLayerImpl(int dim, int depth, int num_heads,
                               int window_size, bool downsample_flag)
    : window_size_(window_size), shift_size_(window_size / 2)
{
    blocks = register_module("blocks", torch::nn::ModuleList());
    for (int i = 0; i < depth; ++i) {
        const int shift = (i % 2 == 0) ? 0 : window_size / 2;
        blocks->push_back(SwinBlock(dim, num_heads, window_size, shift));
    }
    if (downsample_flag) {
        downsample = register_module("downsample", PatchMerging(dim));
    }
}

BasicLayerImpl::Out BasicLayerImpl::forward(const torch::Tensor& x_in, int H, int W) {
    // Pad-aware Hp/Wp for the SW-MSA mask.
    const int Hp = static_cast<int>(std::ceil(double(H) / window_size_)) * window_size_;
    const int Wp = static_cast<int>(std::ceil(double(W) / window_size_)) * window_size_;
    auto mask = build_swmsa_mask(Hp, Wp, window_size_, shift_size_,
                                 x_in.device(), x_in.scalar_type());

    auto x = x_in;
    // (the blocks: one plan repeat, run_blocks)
    run_blocks(nullptr, 0, blocks->size(), [&](std::size_t i) {
        auto* blk = blocks[i]->as<SwinBlockImpl>();
        x = blk->forward(x, mask, H, W);
    });
    Out o;
    o.x_out = x; o.H = H; o.W = W;
    if (downsample) {
        o.x_next = downsample->forward(x, H, W);
        o.Hn = (H + 1) / 2; o.Wn = (W + 1) / 2;
    } else {
        o.x_next = x; o.Hn = H; o.Wn = W;
    }
    return o;
}

// ---------- PatchEmbed ----------

SwinPatchEmbedImpl::SwinPatchEmbedImpl(int patch_size, int in_channels,
                                       int embed_dim, bool with_norm)
    : patch_size_(patch_size), embed_dim_(embed_dim), has_norm_(with_norm)
{
    proj = register_module("proj",
        foxburrow::nn::Conv2d(in_channels, embed_dim,
                              patch_size, patch_size, /*padding=*/0,
                              /*dilation=*/1, /*groups=*/1, /*bias=*/true));
    if (has_norm_) {
        norm = register_module("norm", make_ln(embed_dim));
    }
}

torch::Tensor SwinPatchEmbedImpl::forward(const torch::Tensor& x_in) {
    auto x = x_in;
    const auto H = x.size(2), W = x.size(3);
    namespace F = torch::nn::functional;
    if (W % patch_size_ != 0) {
        x = F::pad(x, F::PadFuncOptions({0, patch_size_ - W % patch_size_}));
    }
    if (H % patch_size_ != 0) {
        x = F::pad(x, F::PadFuncOptions({0, 0, 0, patch_size_ - H % patch_size_}));
    }
    x = proj->forward(x);    // [B, C, H/p, W/p]
    if (has_norm_) {
        const auto Wh = x.size(2), Ww = x.size(3);
        x = x.flatten(2).transpose(1, 2);   // [B, Wh*Ww, C]
        x = norm->forward(x);
        x = x.transpose(1, 2).view({-1, embed_dim_, Wh, Ww});
    }
    return x;
}

// ---------- SwinTransformer (backbone) ----------

SwinTransformerImpl::SwinTransformerImpl(int patch_size, int in_channels,
                                          int embed_dim,
                                          std::vector<int> depths,
                                          std::vector<int> num_heads,
                                          int window_size)
    : embed_dim_(embed_dim)
{
    patch_embed = register_module("patch_embed",
        SwinPatchEmbed(patch_size, in_channels, embed_dim, /*norm=*/true));

    const int n_layers = static_cast<int>(depths.size());
    layers = register_module("layers", torch::nn::ModuleList());
    for (int i = 0; i < n_layers; ++i) {
        const int dim_i = embed_dim * (1 << i);
        const bool ds = (i < n_layers - 1);
        layers->push_back(BasicLayer(dim_i, depths[i], num_heads[i], window_size, ds));
        num_features_.push_back(dim_i);
    }

    // One output norm per stage (matches Python's add_module("norm%d", ...)).
    norm0 = register_module("norm0", make_ln(num_features_[0]));
    norm1 = register_module("norm1", make_ln(num_features_[1]));
    norm2 = register_module("norm2", make_ln(num_features_[2]));
    norm3 = register_module("norm3", make_ln(num_features_[3]));
}

std::vector<torch::Tensor> SwinTransformerImpl::forward(const torch::Tensor& x_in) {
    auto x = patch_embed->forward(x_in);   // [B, C, Wh, Ww]
    int Wh = static_cast<int>(x.size(2));
    int Ww = static_cast<int>(x.size(3));
    x = x.flatten(2).transpose(1, 2);      // [B, Wh*Ww, C]

    std::vector<torch::Tensor> outs(4);
    foxburrow::nn::LayerNorm norms[4] = {norm0, norm1, norm2, norm3};

    for (int i = 0; i < 4; ++i) {
        auto* layer = layers[i]->as<BasicLayerImpl>();
        auto out = layer->forward(x, Wh, Ww);
        auto normed = norms[i]->forward(out.x_out);
        outs[i] = normed.view({-1, out.H, out.W, num_features_[i]})
                        .permute({0, 3, 1, 2}).contiguous();
        x = out.x_next;
        Wh = out.Hn; Ww = out.Wn;
    }
    return outs;
}

}  // namespace foxburrow
