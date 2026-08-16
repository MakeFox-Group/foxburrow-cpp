#include "foxburrow/ltx_vae.hpp"

#include "foxburrow/cuda_arena.hpp"   // LifetimeScope -- weights are not Transient
#include "foxburrow/image_io.hpp"
#include "foxburrow/png_writer.hpp"

#include <spdlog/spdlog.h>

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace foxburrow {
namespace {

// Conv3d with SPATIAL padding only — the temporal axis is padded causally by the
// caller, so padding here is (0, 1, 1).
torch::nn::Conv3d conv3d_k3(int64_t in_ch, int64_t out_ch) {
    return torch::nn::Conv3d(
        torch::nn::Conv3dOptions(in_ch, out_ch, {3, 3, 3})
            .stride({1, 1, 1})
            .padding({0, 1, 1})
            .bias(true));
}

// Temporal padding by REPLICATION (never zeros — zeros darken and destabilise
// the edge frames instead of failing).
//
// THIS DECODER IS NOT CAUSAL. The checkpoint config says
// "causal_decoder": false, and ComfyUI honours it
// (causal_video_autoencoder.py:1189). The two modes differ in every conv:
//
//   causal=true   front pad = kernel-1 = 2 copies of frame 0, NO tail pad
//   causal=false  front pad = (kernel-1)/2 = 1 copy of frame 0,
//                 PLUS 1 copy of the LAST frame at the tail
//
// Running the causal variant on a non-causal decoder shifts every temporal
// convolution half a frame and loses the right-hand context, which smears
// motion — the artefact is invisible on a static background and obvious on a
// moving subject.
torch::Tensor pad_t(const torch::Tensor& x, bool causal) {
    if (x.size(2) == 0) return x;
    const int64_t k = 3;
    const int64_t front = causal ? (k - 1) : ((k - 1) / 2);
    auto out = torch::cat({x.narrow(2, 0, 1).repeat({1, 1, front, 1, 1}), x}, 2);
    if (!causal) {
        const int64_t tail = (k - 1) / 2;
        out = torch::cat({out, x.narrow(2, x.size(2) - 1, 1).repeat({1, 1, tail, 1, 1})}, 2);
    }
    return out;
}

// The decoder is non-causal for this checkpoint; the ENCODER remains causal.
constexpr bool kDecoderCausal = false;

torch::Tensor causal_conv(torch::nn::Conv3d& c, const torch::Tensor& x, bool causal) {
    return c->forward(pad_t(x, causal));
}

// x / sqrt(mean(x^2, dim=1) + 1e-8) — parameter-free, over the CHANNEL axis.
torch::Tensor pixel_norm(const torch::Tensor& x) {
    auto x32 = x.to(torch::kFloat32);
    auto d = torch::sqrt(x32.pow(2).mean(1, /*keepdim=*/true) + 1e-8);
    return (x32 / d).to(x.scalar_type());
}

}  // namespace

// ---------------------------------------------------------------------------
LtxVaeResBlockImpl::LtxVaeResBlockImpl(int64_t ch, bool causal) : causal_(causal) {
    conv1 = register_module("conv1", conv3d_k3(ch, ch));
    conv2 = register_module("conv2", conv3d_k3(ch, ch));
}

torch::Tensor LtxVaeResBlockImpl::forward(const torch::Tensor& x) {
    auto h = causal_conv(conv1, torch::silu(pixel_norm(x)), causal_);
    h = causal_conv(conv2, torch::silu(pixel_norm(h)), causal_);
    // norm3 is Identity and there is no conv_shortcut (in == out), so the
    // residual is the raw input.
    return x + h;
}

// ---------------------------------------------------------------------------
LtxVaeUpsampleImpl::LtxVaeUpsampleImpl(int64_t in_ch, int64_t out_ch,
                                       int64_t st, int64_t sh, int64_t sw)
    : st_(st), sh_(sh), sw_(sw) {
    conv = register_module("conv", conv3d_k3(in_ch, out_ch));
}

torch::Tensor LtxVaeUpsampleImpl::forward(const torch::Tensor& x) {
    auto y = causal_conv(conv, x, kDecoderCausal);       // [B, C*st*sh*sw, T, H, W]
    const int64_t B = y.size(0), T = y.size(2), H = y.size(3), W = y.size(4);
    const int64_t C = y.size(1) / (st_ * sh_ * sw_);

    // "b (c p1 p2 p3) d h w -> b c (d p1) (h p2) (w p3)"
    y = y.view({B, C, st_, sh_, sw_, T, H, W})
         .permute({0, 1, 5, 2, 6, 3, 7, 4})              // b c d p1 h p2 w p3
         .reshape({B, C, T * st_, H * sh_, W * sw_});

    // The first temporal frame is the one the causal padding invented.
    if (st_ == 2 && y.size(2) > 0) y = y.narrow(2, 1, y.size(2) - 1);
    return y.contiguous();
}

// ---------------------------------------------------------------------------
namespace {
// (res_count, up: in, out, st, sh, sw) in checkpoint order. Derived from the
// config's decoder_blocks read in reverse, and cross-checked against every
// tensor shape in the file.
struct BlockSpec { int res; int64_t ch; int64_t up_in, up_out, st, sh, sw; };
const std::vector<BlockSpec>& decoder_spec() {
    static const std::vector<BlockSpec> spec = {
        {2, 1024, 0, 0, 0, 0, 0},              // 0: res x2 @1024
        {0, 0, 1024, 4096, 2, 2, 2},           // 1: up  -> 512
        {2,  512, 0, 0, 0, 0, 0},              // 2
        {0, 0,  512, 4096, 2, 2, 2},           // 3: up  -> 512
        {4,  512, 0, 0, 0, 0, 0},              // 4
        {0, 0,  512,  512, 2, 1, 1},           // 5: up  -> 256 (temporal)
        {6,  256, 0, 0, 0, 0, 0},              // 6
        {0, 0,  256,  512, 1, 2, 2},           // 7: up  -> 128 (spatial)
        {4,  128, 0, 0, 0, 0, 0},              // 8
    };
    return spec;
}
}  // namespace


// ---------------------------------------------------------------------------
LtxVaeDownsampleImpl::LtxVaeDownsampleImpl(int64_t in_ch, int64_t out_ch,
                                           int64_t st, int64_t sh, int64_t sw)
    : st_(st), sh_(sh), sw_(sw), out_ch_(out_ch) {
    const int64_t prod = st * sh * sw;
    group_size_ = in_ch * prod / out_ch;
    // The conv emits out/prod channels; space-to-depth multiplies them back up.
    conv = register_module("conv", conv3d_k3(in_ch, out_ch / prod));
}

// "b c (d p1) (h p2) (w p3) -> b (c p1 p2 p3) d h w"  — c slowest, p3 fastest.
static torch::Tensor space_to_depth(const torch::Tensor& x,
                                    int64_t st, int64_t sh, int64_t sw) {
    const int64_t B = x.size(0), C = x.size(1);
    const int64_t T = x.size(2) / st, H = x.size(3) / sh, W = x.size(4) / sw;
    return x.view({B, C, T, st, H, sh, W, sw})
            .permute({0, 1, 3, 5, 7, 2, 4, 6})               // b c p1 p2 p3 d h w
            .reshape({B, C * st * sh * sw, T, H, W})
            .contiguous();
}

torch::Tensor LtxVaeDownsampleImpl::forward(const torch::Tensor& x_in_raw) {
    auto x = x_in_raw;
    // Temporal causal pad for a stride-2 compression: duplicate the first frame.
    if (st_ == 2) x = torch::cat({x.narrow(2, 0, 1), x}, 2);

    // Skip: space-to-depth of the padded input, averaged down in groups.
    auto skip = space_to_depth(x, st_, sh_, sw_);
    const int64_t B = skip.size(0);
    skip = skip.view({B, out_ch_, group_size_, skip.size(2), skip.size(3), skip.size(4)})
               .mean(2);

    auto y = space_to_depth(causal_conv(conv, x, /*causal=*/true), st_, sh_, sw_);

    // add_exchange_cache with no prior cache is dest.add_(body), aligned from
    // the front and truncated to y's temporal length.
    const int64_t n = std::min(y.size(2), skip.size(2));
    y.narrow(2, 0, n).add_(skip.narrow(2, 0, n));
    return y;
}

namespace {
// Encoder blocks, checkpoint order; mirrors decoder_spec().
const std::vector<BlockSpec>& encoder_spec() {
    static const std::vector<BlockSpec> spec = {
        {4,  128, 0, 0, 0, 0, 0},              // 0: res x4 @128
        {0, 0,  128,  256, 1, 2, 2},           // 1: compress_space -> 256
        {6,  256, 0, 0, 0, 0, 0},              // 2
        {0, 0,  256,  512, 2, 1, 1},           // 3: compress_time  -> 512
        {4,  512, 0, 0, 0, 0, 0},              // 4
        {0, 0,  512, 1024, 2, 2, 2},           // 5: compress_all/2 -> 1024
        {2, 1024, 0, 0, 0, 0, 0},              // 6
        {0, 0, 1024, 1024, 2, 2, 2},           // 7: compress_all/1 -> 1024
        {2, 1024, 0, 0, 0, 0, 0},              // 8
    };
    return spec;
}
}  // namespace

torch::Tensor LtxVideoVAEImpl::encode(const torch::Tensor& px) {
    torch::NoGradGuard ng;
    TORCH_CHECK(px.dim() == 5, "ltx-vae encode: expected [B,T,3,H,W]");

    // [0,1] -> [-1,1], then [B,T,3,H,W] -> [B,3,T,H,W].
    auto x = (px.to(torch::kFloat32) * 2.0f - 1.0f).to(px.scalar_type())
                 .permute({0, 2, 1, 3, 4}).contiguous();

    // patchify: RGB -> 48 channels by space-to-depth of 4 in H and W. Mirrors
    // unpatchify, so h maps to the FASTEST channel index.
    const int64_t B = x.size(0), T = x.size(2), H = x.size(3), W = x.size(4);
    x = x.view({B, 3, T, H / kPatch, kPatch, W / kPatch, kPatch})   // b c d h q w r
         .permute({0, 1, 6, 4, 2, 3, 5})                            // b c r q d h w
         .reshape({B, 3 * kPatch * kPatch, T, H / kPatch, W / kPatch})
         .contiguous();

    x = causal_conv(enc_conv_in, x, /*causal=*/true);
    for (auto& [idx, m] : enc_blocks_) { (void)idx; x = m.forward<torch::Tensor>(x); }
    x = causal_conv(enc_conv_out, torch::silu(pixel_norm(x)), /*causal=*/true);   // [B,129,T,h,w]

    // latent_log_var "uniform": 128 means + 1 shared logvar. Only means are used.
    auto means = x.narrow(1, 0, kLatentChannels);

    // Into the DiT's NORMALISED space.
    if (mean_of_means_.defined()) {
        auto m = mean_of_means_.view({1, -1, 1, 1, 1}).to(means.options());
        auto s = std_of_means_.view({1, -1, 1, 1, 1}).to(means.options());
        means = (means - m) / s;
    }
    return means.permute({0, 2, 1, 3, 4}).contiguous();             // [B,T,128,h,w]
}

LtxVideoVAEImpl::LtxVideoVAEImpl() {
    conv_in  = register_module("conv_in",  conv3d_k3(kLatentChannels, 1024));
    int i = 0;
    for (const auto& b : decoder_spec()) {
        if (b.res > 0) {
            for (int r = 0; r < b.res; ++r) {
                auto m = LtxVaeResBlock(b.ch);
                register_module("b" + std::to_string(i) + "_r" + std::to_string(r), m);
                blocks_.emplace_back(i, torch::nn::AnyModule(m));
            }
        } else {
            auto m = LtxVaeUpsample(b.up_in, b.up_out, b.st, b.sh, b.sw);
            register_module("b" + std::to_string(i) + "_up", m);
            blocks_.emplace_back(i, torch::nn::AnyModule(m));
        }
        ++i;
    }
    // 48 = 3 * patch^2; the pixel-unshuffle to RGB happens after this conv.
    conv_out = register_module("conv_out", conv3d_k3(128, 3 * kPatch * kPatch));

    enc_conv_in = register_module("enc_conv_in", conv3d_k3(3 * kPatch * kPatch, 128));
    int j = 0;
    for (const auto& b : encoder_spec()) {
        if (b.res > 0) {
            for (int r = 0; r < b.res; ++r) {
                auto m = LtxVaeResBlock(b.ch, /*causal=*/true);
                register_module("e" + std::to_string(j) + "_r" + std::to_string(r), m);
                enc_blocks_.emplace_back(j, torch::nn::AnyModule(m));
            }
        } else {
            auto m = LtxVaeDownsample(b.up_in, b.up_out, b.st, b.sh, b.sw);
            register_module("e" + std::to_string(j) + "_dn", m);
            enc_blocks_.emplace_back(j, torch::nn::AnyModule(m));
        }
        ++j;
    }
    // 129 = 128 latent means + 1 uniform log-variance.
    enc_conv_out = register_module("enc_conv_out", conv3d_k3(1024, kLatentChannels + 1));

    // THE LATENT WHITENING STATS MUST BE REGISTERED BUFFERS.
    //
    // These were plain torch::Tensor members, assigned in load(). That works
    // only while every materialisation runs load() — and the LTX VAE passes a
    // BUILDER, so after its first eviction it comes back through the
    // host-master RESTORE path instead: builder() constructs a fresh module and
    // restore_module_from_host() pours it. Both capture_module_to_host and
    // restore walk named_parameters()/named_buffers(), so an unregistered member
    // is captured by neither. The restored VAE therefore had
    // mean_of_means_.defined() == FALSE and decode() silently skipped
    // un-normalisation altogether — `x * std + mean` never ran, the decoder got
    // latents in the wrong space, and the clip came out with blown-out colour.
    //
    // Silent by construction: the "no per_channel_statistics" warning lives in
    // load(), which the restore path does not call, so nothing said a word.
    // Measured: the FIRST decode after a cold load was fine and every decode
    // after an evict+restore was not, which is why it tracked memory pressure
    // (i.e. sharing the card) rather than anything about lanes.
    //
    // Defaults are the IDENTITY transform (mean 0, std 1), so a checkpoint
    // genuinely lacking the stats behaves as it did before rather than scaling
    // by garbage. fp32 deliberately: rounding a whitening transform into bf16
    // shifts the decoded range.
    mean_of_means_ = register_buffer(
        "per_channel_statistics_mean_of_means",
        torch::zeros({kLatentChannels}, torch::kFloat32));
    std_of_means_ = register_buffer(
        "per_channel_statistics_std_of_means",
        torch::ones({kLatentChannels}, torch::kFloat32));
}

// Linear 0..1 ramp of `n` values, used to feather a tile edge.
static torch::Tensor ramp_(int64_t n, const torch::TensorOptions& o) {
    if (n <= 1) return torch::ones({1}, o);
    return torch::arange(1, n + 1, o).div_(static_cast<double>(n + 1));
}

torch::Tensor LtxVideoVAEImpl::decode_tiled(const torch::Tensor& z,
                                            int64_t tile_lat, int64_t overlap_lat) {
    torch::NoGradGuard ng;
    TORCH_CHECK(z.dim() == 5, "ltx-vae: expected [B,T,C,h,w]");
    const int64_t lh = z.size(3), lw = z.size(4);
    if (tile_lat <= 0 || (lh <= tile_lat && lw <= tile_lat)) return decode(z);
    TORCH_CHECK(overlap_lat >= 0 && overlap_lat < tile_lat,
                "ltx-vae: overlap must be smaller than the tile");

    const int64_t S    = kSpatialScale;              // 32: latent -> pixel
    const int64_t step = tile_lat - overlap_lat;

    torch::Tensor out, wsum;
    for (int64_t y = 0; y < lh; y += step) {
        const int64_t th = std::min(tile_lat, lh - y);
        for (int64_t x = 0; x < lw; x += step) {
            const int64_t tw = std::min(tile_lat, lw - x);
            auto sub = z.narrow(3, y, th).narrow(4, x, tw).contiguous();
            auto dec = decode(sub);                  // [B,3,T,th*S,tw*S]

            // Feather only the edges that actually abut another tile, so the
            // outer border of the frame keeps full weight and cannot darken.
            const int64_t ph = dec.size(3), pw = dec.size(4);
            auto o1 = dec.options();
            auto wy = torch::ones({ph}, o1), wx = torch::ones({pw}, o1);
            const int64_t fo = overlap_lat * S;
            if (fo > 0) {
                if (y > 0)          wy.narrow(0, 0, std::min(fo, ph)).copy_(ramp_(std::min(fo, ph), o1));
                if (y + th < lh)    wy.narrow(0, ph - std::min(fo, ph), std::min(fo, ph))
                                      .copy_(ramp_(std::min(fo, ph), o1).flip(0));
                if (x > 0)          wx.narrow(0, 0, std::min(fo, pw)).copy_(ramp_(std::min(fo, pw), o1));
                if (x + tw < lw)    wx.narrow(0, pw - std::min(fo, pw), std::min(fo, pw))
                                      .copy_(ramp_(std::min(fo, pw), o1).flip(0));
            }
            auto w = wy.view({1, 1, 1, ph, 1}) * wx.view({1, 1, 1, 1, pw});

            if (!out.defined()) {
                out  = torch::zeros({dec.size(0), dec.size(1), dec.size(2), lh * S, lw * S},
                                    dec.options());
                wsum = torch::zeros({1, 1, 1, lh * S, lw * S}, dec.options());
            }
            out .narrow(3, y * S, ph).narrow(4, x * S, pw).add_(dec * w);
            wsum.narrow(3, y * S, ph).narrow(4, x * S, pw).add_(w);
            if (x + tw >= lw) break;
        }
        if (y + std::min(tile_lat, lh - y) >= lh) break;
    }
    return out / wsum.clamp_min(1e-6);
}

namespace {
// Scoped cuDNN autotune, same trade as the H3 VAE (minimax_h3_vae.cpp): the
// global benchmark mode stays OFF (SDXL-hires convs picked multi-GB
// workspaces under full residency), but a conv-heavy video decode with a
// small set of recurring shapes flips it — the prod LTX geometries are a
// handful of fixed sizes, so each shape autotunes once and every later
// decode of that shape hits the plan cache instead of cuDNN's heuristic
// pick. First decode of a NEW shape pays the benchmark pass.
struct ScopedCudnnBenchmark {
    bool prev;
    ScopedCudnnBenchmark() : prev(at::globalContext().benchmarkCuDNN()) {
        at::globalContext().setBenchmarkCuDNN(true);
    }
    ~ScopedCudnnBenchmark() { at::globalContext().setBenchmarkCuDNN(prev); }
};
}  // namespace

torch::Tensor LtxVideoVAEImpl::decode(const torch::Tensor& z) {
    torch::NoGradGuard ng;
    ScopedCudnnBenchmark _bench;
    TORCH_CHECK(z.dim() == 5, "ltx-vae: expected [B,T,C,h,w]");

    // [B,T,C,h,w] -> [B,C,T,h,w]; the decoder is channel-first in 3D.
    auto x = z.permute({0, 2, 1, 3, 4}).contiguous();

    // Latents arrive NORMALISED from the DiT. x*std + mean, per channel.
    if (mean_of_means_.defined()) {
        auto m = mean_of_means_.view({1, -1, 1, 1, 1}).to(x.options());
        auto s = std_of_means_.view({1, -1, 1, 1, 1}).to(x.options());
        x = x * s + m;
    }

    x = causal_conv(conv_in, x, kDecoderCausal);
    for (auto& [idx, m] : blocks_) {
        (void)idx;
        x = m.forward<torch::Tensor>(x);
    }
    x = causal_conv(conv_out, torch::silu(pixel_norm(x)), kDecoderCausal);   // [B,48,T,H,W]

    // 48 -> 3 by pixel-unshuffle of 4. The channel axis decomposes as
    // (c p r q) with p the temporal patch (1 here), and the output pairs
    // h with q — the FASTEST index — and w with r, the middle one.
    // Swapping those two is shape-compatible (both are 4) and transposes the
    // pixels inside every 4x4 patch, which reads as a checkerboard dither over
    // an otherwise plausible image.
    const int64_t B = x.size(0), T = x.size(2), H = x.size(3), W = x.size(4);
    x = x.view({B, 3, kPatch, kPatch, T, H, W})              // dim2 = r, dim3 = q
         .permute({0, 4, 1, 5, 3, 6, 2})                     // b f c h q w r
         .reshape({B, T, 3, H * kPatch, W * kPatch});

    // The decoder emits in [-1,1]; the encoder's input convention.
    return (x + 1.0f).mul_(0.5f).clamp_(0.0f, 1.0f);
}

void LtxVideoVAEImpl::load(SafetensorsFile& f, torch::Device device, c10::ScalarType dtype) {
    torch::NoGradGuard ng;
    // WEIGHTS, not Transient (section 0.1). Same defect the H3 and Gemma
    // encoders had: a per-tensor loader that never declared a lifetime, so its
    // weights inherited the enclosing stage's Transient bracket, were offered a
    // ~384 MiB lane band, missed, and fell through to the STOCK allocator on a
    // card where the arena holds 30 of 32 GiB.
    //
    // This one was reached in production, repeatedly. Job 31122269 failed SEVEN
    // consecutive times on ltx_vae_decode with `untiled decode needs 10.0 GiB,
    // 1.0 GiB free — evicting 9.0 GiB`, an eviction that returned 0 MiB, and
    // OOM-pre-teardown / OOM-post-teardown byte-identical -- because none of the
    // memory it was trying to reclaim was the arena's to give back.
    fb::LifetimeScope _fb_weights(fb::Lifetime::Weights);
    int loaded = 0, missing = 0;

    auto put = [&](torch::Tensor dst, const std::string& key) {
        auto e = f.get(key);
        if (!e) { spdlog::warn("[ltx-vae] missing {}", key); ++missing; return; }
        std::vector<int64_t> sizes(e->shape.begin(), e->shape.end());
        dst.set_data(at::empty(sizes, at::TensorOptions().device(device).dtype(dtype)));
        // Page-locked source so the H2D is a real pinned DMA, not a pageable
        // copy the driver silently double-buffers (measured ~0.25 GB/s pageable
        // vs ~0.85 GB/s pinned across the WSL bus). The VAE reloads every decode.
        dst.data().copy_(f.materialize(key).to(dtype).pin_memory(), /*non_blocking=*/true);
        ++loaded;
    };
    auto put_conv = [&](torch::nn::Conv3d& c, const std::string& base) {
        put(c->weight, base + ".weight");
        put(c->bias,   base + ".bias");
    };

    put_conv(conv_in,  "decoder.conv_in.conv");
    put_conv(conv_out, "decoder.conv_out.conv");

    // blocks_ is in checkpoint order and carries its up_block index, so the
    // per-block key prefix reconstructs directly.
    std::vector<int> res_seen(decoder_spec().size(), 0);
    for (auto& [idx, m] : blocks_) {
        const std::string p = "decoder.up_blocks." + std::to_string(idx);
        if (auto* rb = m.ptr()->as<LtxVaeResBlockImpl>()) {
            const int r = res_seen[static_cast<std::size_t>(idx)]++;
            put_conv(rb->conv1, p + ".res_blocks." + std::to_string(r) + ".conv1.conv");
            put_conv(rb->conv2, p + ".res_blocks." + std::to_string(r) + ".conv2.conv");
        } else if (auto* ub = m.ptr()->as<LtxVaeUpsampleImpl>()) {
            put_conv(ub->conv, p + ".conv.conv");
        }
    }

    put_conv(enc_conv_in,  "encoder.conv_in.conv");
    put_conv(enc_conv_out, "encoder.conv_out.conv");
    std::vector<int> eres_seen(encoder_spec().size(), 0);
    for (auto& [idx, m] : enc_blocks_) {
        const std::string p = "encoder.down_blocks." + std::to_string(idx);
        if (auto* rb = m.ptr()->as<LtxVaeResBlockImpl>()) {
            const int r = eres_seen[static_cast<std::size_t>(idx)]++;
            put_conv(rb->conv1, p + ".res_blocks." + std::to_string(r) + ".conv1.conv");
            put_conv(rb->conv2, p + ".res_blocks." + std::to_string(r) + ".conv2.conv");
        } else if (auto* db = m.ptr()->as<LtxVaeDownsampleImpl>()) {
            put_conv(db->conv, p + ".conv.conv");
        }
    }

    // Per-channel latent statistics. Kept in fp32: they are a whitening
    // transform, and rounding them into bf16 shifts the decoded range.
    if (f.get("per_channel_statistics.mean-of-means")) {
        // set_data, NOT assignment — these are REGISTERED BUFFERS and the module
        // must keep owning them (see the constructor for why).
        mean_of_means_.set_data(f.materialize("per_channel_statistics.mean-of-means")
                                    .to(torch::kFloat32).to(device));
        std_of_means_.set_data(f.materialize("per_channel_statistics.std-of-means")
                                   .to(torch::kFloat32).to(device));
        loaded += 2;
    } else {
        spdlog::warn("[ltx-vae] no per_channel_statistics — latents will NOT be "
                     "un-normalised and the clip will look washed out");
    }

    spdlog::info("[ltx-vae] loaded {} tensors ({} missing) onto {} as {}",
                 loaded, missing, device.str(), c10::toString(dtype));
    if (missing) throw std::runtime_error("ltx-vae: " + std::to_string(missing) +
                                          " missing tensors");
}



// Diff the decoder against ComfyUI's Decoder from causal_video_autoencoder.py.




}  // namespace foxburrow
