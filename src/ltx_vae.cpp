#include "foxburrow/ltx_vae.hpp"
#include "foxburrow/model_source.hpp"
#include "foxburrow/weights.hpp"

#include "foxburrow/pinned_staging.hpp"
#include "foxburrow/reduction_plan.hpp"
#include <ATen/cuda/CUDAContext.h>
#include "foxburrow/cuda_arena.hpp"   // LifetimeScope -- weights are not Transient
#include "foxburrow/image_io.hpp"
#include "foxburrow/png_writer.hpp"

#include <spdlog/spdlog.h>

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace foxburrow {
namespace {

// Conv3d with SPATIAL padding only — the temporal axis is padded causally by the
// caller, so padding here is (0, 1, 1).
LtxVaeConv conv3d_k3(int64_t in_ch, int64_t out_ch) {
    return LtxVaeConv(in_ch, out_ch);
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
    // One destination, with broadcast edge views: two successive cats kept
    // two near-full activations alive and fragmented the execution reuse pool.
    auto edge_shape = x.sizes().vec();
    edge_shape[2] = front;
    const auto first = x.narrow(2, 0, 1).expand(edge_shape);
    if (causal) return torch::cat({first, x}, 2);
    const auto last = x.narrow(2, x.size(2) - 1, 1);
    return torch::cat({first, x, last}, 2);
}

// The decoder is non-causal for this checkpoint; the ENCODER remains causal.
constexpr bool kDecoderCausal = false;

torch::Tensor causal_conv(LtxVaeConv& c, const torch::Tensor& x, bool causal) {
    return c->forward(pad_t(x, causal));
}

}  // namespace

// ---------------------------------------------------------------------------
LtxVaeResBlockImpl::LtxVaeResBlockImpl(int64_t ch, bool causal) : causal_(causal) {
    conv1 = register_module("conv1", conv3d_k3(ch, ch));
    conv2 = register_module("conv2", conv3d_k3(ch, ch));
}

torch::Tensor LtxVaeResBlockImpl::forward(const torch::Tensor& x) {
    auto h = conv1->forward(ltx_pixel_norm_silu(x, causal_ ? 2 : 1, causal_ ? 0 : 1));
    auto normalized = ltx_pixel_norm_silu(h, causal_ ? 2 : 1, causal_ ? 0 : 1);
    // Normalization has consumed h on this stream. Release its handle before
    // convolution so the execution pool can reuse that storage for the result.
    h = torch::Tensor{};
    h = conv2->forward(normalized);
    // norm3 is Identity and there is no conv_shortcut (in == out), so the
    // residual is the raw input.
    return h.add_(x);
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
// (res_count, up: in, out, st, sh, sw) in checkpoint order. Derived from the
// config's decoder_blocks read in reverse, and cross-checked against every
// tensor shape in the file.
const std::vector<LtxVaeBlockSpec>& ltx_vae_decoder_spec() {
    static const std::vector<LtxVaeBlockSpec> spec = {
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
    skip = reduce_tensor(skip.view({B, out_ch_, group_size_, skip.size(2), skip.size(3), skip.size(4)}),
                         2, Fp32Reduction::Mean);

    auto y = space_to_depth(causal_conv(conv, x, /*causal=*/true), st_, sh_, sw_);

    // add_exchange_cache with no prior cache is dest.add_(body), aligned from
    // the front and truncated to y's temporal length.
    const int64_t n = std::min(y.size(2), skip.size(2));
    y.narrow(2, 0, n).add_(skip.narrow(2, 0, n));
    return y;
}

// Encoder blocks, checkpoint order; mirrors ltx_vae_decoder_spec().
const std::vector<LtxVaeBlockSpec>& ltx_vae_encoder_spec() {
    static const std::vector<LtxVaeBlockSpec> spec = {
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

torch::Tensor ltx_crop_frames(const torch::Tensor& frames, int64_t out_height, int64_t out_width) {
    const auto h = frames.size(2), w = frames.size(3);
    if (out_height <= 0 || out_width <= 0 || (out_height == h && out_width == w)) return frames;
    if (out_height > h || out_width > w) throw std::logic_error("ltx: output size exceeds the decoded frames");
    return frames.narrow(2, (h - out_height) / 2, out_height).narrow(3, (w - out_width) / 2, out_width);
}

torch::Tensor ltx_encode_guide(LtxVideoVAEImpl& vae, const torch::Tensor& image, bool base_too) {
    if (!base_too) return vae.encode(image).narrow(1, 0, 1).contiguous().flatten();
    const auto h = image.size(3), w = image.size(4);
    const auto half = torch::avg_pool2d(image.view({1, 3, h, w}), std::vector<int64_t>{2, 2})
                          .view({1, 1, 3, h / 2, w / 2});
    const auto base = vae.encode(half).narrow(1, 0, 1).contiguous().flatten();
    const auto full = vae.encode(image).narrow(1, 0, 1).contiguous().flatten();
    return torch::cat({base, full});
}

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
    x = enc_conv_out->forward(ltx_pixel_norm_silu(x, 2, 0));   // [B,129,T,h,w]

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
    for (const auto& b : ltx_vae_decoder_spec()) {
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
    for (const auto& b : ltx_vae_encoder_spec()) {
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
        torch::zeros({kLatentChannels}, nn::construction_options(torch::TensorOptions().dtype(torch::kFloat32))));
    std_of_means_ = register_buffer(
        "per_channel_statistics_std_of_means",
        torch::ones({kLatentChannels}, nn::construction_options(torch::TensorOptions().dtype(torch::kFloat32))));
}

std::int64_t ltx_vae_spatial_halo() {
    // Each 3x3 convolution expands its input neighborhood by one pixel.
    // Pixel shuffle reduces that radius in latent units. One extra latent
    // pixel covers the asymmetric shuffle phase at either crop boundary.
    double radius = 1.0, scale = 1.0;
    for (const auto& spec : ltx_vae_decoder_spec()) {
        radius += (spec.res > 0 ? 2.0 * spec.res : 1.0) / scale;
        if (spec.res == 0) scale *= spec.sh;
    }
    radius += 1.0 / scale;
    return static_cast<std::int64_t>(std::ceil(radius)) + 1;
}

std::int64_t ltx_vae_temporal_halo() {
    double radius = 1.0, scale = 1.0;
    for (const auto& spec : ltx_vae_decoder_spec()) {
        radius += (spec.res > 0 ? 2.0 * spec.res : 1.0) / scale;
        if (spec.res == 0) scale *= spec.st;
    }
    radius += 1.0 / scale;
    return static_cast<std::int64_t>(std::ceil(radius)) + 1;
}

torch::Tensor LtxVideoVAEImpl::decode_tiled(const torch::Tensor& z,
                                           int64_t tile_lat, int64_t tile_frames) {
    torch::NoGradGuard ng;
    TORCH_CHECK(z.dim() == 5 && tile_lat >= 0 && tile_frames >= 0,
                "ltx-vae: invalid tiled decode geometry");
    const auto frames = z.size(1), height = z.size(3), width = z.size(4);
    const auto spatial_step = tile_lat ? tile_lat : std::max(height, width);
    const auto temporal_step = tile_frames ? tile_frames : frames;
    if (height <= spatial_step && width <= spatial_step && frames <= temporal_step)
        return decode(z);
    const auto halo = ltx_vae_spatial_halo();
    const auto temporal_halo = ltx_vae_temporal_halo();
    const auto output_frames = (frames - 1) * 8 + 1;
    // Keep every window's shape identical, including the edges. The stage's
    // asynchronous reuse pool then reuses the same buffers and library plans
    // instead of retaining several incompatible edge/interior working sets.
    const auto temporal_window = std::min(frames, temporal_step + 2 * temporal_halo);
    const auto height_window = std::min(height, spatial_step + 2 * halo);
    const auto width_window = std::min(width, spatial_step + 2 * halo);
    torch::Tensor result;
    for (int64_t t = 0; t < frames;) {
        const auto t0 = std::min(std::max<int64_t>(0, t - temporal_halo), frames - temporal_window);
        const auto t1 = t0 + temporal_window;
        // Each temporal shuffle drops one leading frame: three shuffles give
        // 8*T-7 frames. A window beginning at latent t0 has global offset 8*t0.
        const auto frame_begin = t * 8;
        const auto next_t = t1 == frames ? frames : t1 - temporal_halo;
        const auto frame_end = std::min(output_frames, next_t * 8);
        for (int64_t y = 0; y < height; y += spatial_step) {
            const auto y0 = std::min(std::max<int64_t>(0, y - halo), height - height_window);
            const auto y1 = y0 + height_window;
            const auto core_h = std::min(spatial_step, height - y);
            for (int64_t x = 0; x < width; x += spatial_step) {
                const auto x0 = std::min(std::max<int64_t>(0, x - halo), width - width_window);
                const auto x1 = x0 + width_window;
                const auto core_w = std::min(spatial_step, width - x);
                const auto tile = z.narrow(1, t0, t1 - t0)
                    .narrow(3, y0, y1 - y0).narrow(4, x0, x1 - x0).contiguous();
                const auto decoded = decode(tile);
                if (!result.defined()) result = torch::empty(
                    {decoded.size(0), output_frames, decoded.size(2),
                     height * kSpatialScale, width * kSpatialScale}, decoded.options());
                result.narrow(1, frame_begin, frame_end - frame_begin)
                      .narrow(3, y * kSpatialScale, core_h * kSpatialScale)
                      .narrow(4, x * kSpatialScale, core_w * kSpatialScale)
                      .copy_(decoded.narrow(1, frame_begin - t0 * 8, frame_end - frame_begin)
                                     .narrow(3, (y - y0) * kSpatialScale, core_h * kSpatialScale)
                                     .narrow(4, (x - x0) * kSpatialScale, core_w * kSpatialScale));
            }
        }
        t = next_t;
    }
    return result;
}

// NOTE on cuDNN autotune: MEASURED TWICE HERE (2026-08-16) and reverted both
// times — do not re-try blind. The H3 VAE's scoped benchmark won there because
// its decode is tiled at fixed shapes; the LTX decode is deliberately UNTILED
// (quality) with an unstable conv-shape set (causal temporal chunking), so:
//   * unlimited benchmark: first decode 39s vs 9.5s baseline, workspace spike
//     starved concurrent admissions;
//   * setBenchmarkLimitCuDNN(2): first decode 26.6s AND warm decodes 13s —
//     WORSE than the 9.5s heuristic pick, because the truncated trial list
//     lands on slower plans and the shape churn keeps re-tuning.
// A decode speedup here needs a different lever (fixed-shape tiled mode,
// channels-last, or a baked int8 decoder like H3's), not autotune.

torch::Tensor LtxVideoVAEImpl::decode(const torch::Tensor& z) {
    torch::NoGradGuard ng;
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
    x = conv_out->forward(ltx_pixel_norm_silu(x, 1, 1));   // [B,48,T,H,W]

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
    return x.add_(1.0f).mul_(0.5f).clamp_(0.0f, 1.0f);
}

Weights ltx_vae_host_weights(const ModelSource& source, c10::ScalarType dtype) {
    const auto file = source.read();
    Weights weights(source.path().stem().string(), "", dtype, file->home_node());
    weights.set_storage_allocator(file->storage_allocator());
    const auto bind = [&](const std::string& module, const std::string& key, c10::ScalarType type) {
        auto tensor = file->materialize_ready(key, type);
        weights.retain_storage(file->storage_for(tensor.const_data_ptr()));
        weights.insert(module, std::move(tensor));
    };
    const auto conv = [&](const std::string& module, const std::string& key) {
        bind(module + ".weight", key + ".weight", dtype);
        bind(module + ".bias", key + ".bias", dtype);
    };
    conv("conv_in", "decoder.conv_in.conv"); conv("conv_out", "decoder.conv_out.conv");
    conv("enc_conv_in", "encoder.conv_in.conv"); conv("enc_conv_out", "encoder.conv_out.conv");
    for (const bool encode : {false, true}) {
        const auto& specs = encode ? ltx_vae_encoder_spec() : ltx_vae_decoder_spec();
        int index = 0;
        for (const auto& spec : specs) {
            const auto module = std::string(encode ? "e" : "b") + std::to_string(index);
            const auto prefix = std::string(encode ? "encoder.down_blocks." : "decoder.up_blocks.") + std::to_string(index++);
            if (spec.res > 0) {
                for (int r = 0; r < spec.res; ++r) {
                    const auto mod = module + "_r" + std::to_string(r);
                    const auto key = prefix + ".res_blocks." + std::to_string(r);
                    conv(mod + ".conv1", key + ".conv1.conv");
                    conv(mod + ".conv2", key + ".conv2.conv");
                }
            } else conv(module + (encode ? "_dn.conv" : "_up.conv"), prefix + ".conv.conv");
        }
    }
    bind("per_channel_statistics_mean_of_means", "per_channel_statistics.mean-of-means", c10::kFloat);
    bind("per_channel_statistics_std_of_means", "per_channel_statistics.std-of-means", c10::kFloat);
    weights.finalize();
    return weights;
}

// Diff the decoder against ComfyUI's Decoder from causal_video_autoencoder.py.




}  // namespace foxburrow
