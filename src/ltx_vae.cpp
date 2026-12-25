#include "foxburrow/safetensors.hpp"   // master_from_file
#include "foxburrow/ltx_vae.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/video_frames.hpp"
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
// SIZES (design-unified-plan-system-2026-12-16.md §5.2a, §5.8): the spatial axes are read as Dims (fb::dim:
// formulas of the plan's symbols); the whole clip's time axis is a constant of the plan's key and is read
// plainly (fb::raw_size), as the H3 VAE's is; channels and the batch are the model's and the key's constants.
// A WINDOW of time is not the clip: its length is a formula of the spatial sizes (decode_window_frames), so
// code that runs on a window reads its frames as a Dim (E60: a plain read there pinned every window length).
using plan::Dim;
namespace {

// `made` (a window's or a tile's piece) about to be copied into `into` (its place in the result made before the
// loop): the same element type and sizes, else std::logic_error. The sizes are compared as formulas: equal
// ones are proven, anything else is a guard of the template. copy_ would cast or broadcast silently.
void require_piece_fits(const char* what, const torch::Tensor& made, const torch::Tensor& into) {
    bool same = made.scalar_type() == into.scalar_type() && fb::rank(made) == fb::rank(into);
    for (std::int64_t d = 0; same && d < fb::rank(made); ++d) same = fb::dim(made, d) == fb::dim(into, d);
    if (!same)
        throw std::logic_error(std::string("ltx-vae: ") + what + " made " + fb::sizes_text(made) + " " +
                               c10::toString(made.scalar_type()) + " for a place of " + fb::sizes_text(into) +
                               " " + c10::toString(into.scalar_type()));
}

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
// (x's frames are a Dim: a window's length is a formula. Every caller pads at least one frame: a window, a clip
// and a latent never have none, and an empty one fails LibTorch's bounds check at the first frame's narrow.)
torch::Tensor pad_t(const torch::Tensor& x, bool causal) {
    const int64_t k = 3;
    const int64_t front = causal ? (k - 1) : ((k - 1) / 2);
    // One destination, with broadcast edge views: two successive cats kept
    // two near-full activations alive and fragmented the execution reuse pool.
    auto edge_shape = fb::shape(x);
    edge_shape[2] = Dim(front);
    const auto first = fb::expand(x.narrow(2, 0, 1), edge_shape);
    if (causal) return torch::cat({first, x}, 2);
    const auto last = fb::narrow(x, 2, fb::dim(x, 2) - 1, 1);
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

torch::Tensor LtxVaeUpsampleImpl::expand(const torch::Tensor& x) {
    auto y = causal_conv(conv, x, kDecoderCausal);       // [B, C*st*sh*sw, T, H, W]
    const auto B = fb::dim(y, 0), T = fb::dim(y, 2), H = fb::dim(y, 3), W = fb::dim(y, 4);
    const Dim C = fb::raw_size(y, 1) / (st_ * sh_ * sw_);

    // "b (c p1 p2 p3) d h w -> b c (d p1) (h p2) (w p3)"
    return fb::reshape(fb::view(y, {B, C, st_, sh_, sw_, T, H, W})
                           .permute({0, 1, 5, 2, 6, 3, 7, 4}),   // b c d p1 h p2 w p3
                       {B, C, T * st_, H * sh_, W * sw_});
}

torch::Tensor LtxVaeUpsampleImpl::forward(const torch::Tensor& x) {
    auto y = expand(x);
    // The first temporal frame is the one the causal padding invented. (y's frames are a Dim: on a window of
    // tail_by_time they are a formula; expand makes st_ of each input frame, so a doubled clip has two or more.)
    if (st_ == 2) y = fb::narrow(y, 2, 1, fb::dim(y, 2) - 1);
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
    const auto B = fb::dim(x, 0), C = fb::dim(x, 1);
    const Dim T = fb::raw_size(x, 2) / st;
    const auto H = plan::floordiv(fb::dim(x, 3), sh), W = plan::floordiv(fb::dim(x, 4), sw);
    return fb::reshape(fb::view(x, {B, C, T, st, H, sh, W, sw})
                           .permute({0, 1, 3, 5, 7, 2, 4, 6}),   // b c p1 p2 p3 d h w
                       {B, C * st * sh * sw, T, H, W})
            .contiguous();
}

torch::Tensor LtxVaeDownsampleImpl::forward(const torch::Tensor& x_in_raw) {
    auto x = x_in_raw;
    // Temporal causal pad for a stride-2 compression: duplicate the first frame.
    if (st_ == 2) x = torch::cat({x.narrow(2, 0, 1), x}, 2);

    // Skip: space-to-depth of the padded input, averaged down in groups.
    auto skip = space_to_depth(x, st_, sh_, sw_);
    skip = reduce_tensor(fb::view(skip, {fb::dim(skip, 0), out_ch_, group_size_, fb::dim(skip, 2), fb::dim(skip, 3),
                                         fb::dim(skip, 4)}),
                         2, Fp32Reduction::Mean);

    auto y = space_to_depth(causal_conv(conv, x, /*causal=*/true), st_, sh_, sw_);

    // add_exchange_cache with no prior cache is dest.add_(body), aligned from
    // the front and truncated to y's temporal length.
    const int64_t n = std::min(fb::raw_size(y, 2), fb::raw_size(skip, 2));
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

torch::Tensor ltx_crop_frames(const torch::Tensor& frames, const plan::Dim& out_height, const plan::Dim& out_width) {
    // In place: a second copy of the decoded clip is what 1920x1080 for ten
    // seconds did not have room for (video_frames.hpp).
    return crop_frames_in_place(frames.contiguous(), out_height, out_width);
}

torch::Tensor ltx_encode_guide(LtxVideoVAEImpl& vae, const torch::Tensor& image, bool base_too) {
    if (!base_too) return vae.encode(image).narrow(1, 0, 1).contiguous().flatten();
    const auto h = fb::dim(image, 3), w = fb::dim(image, 4);
    const auto half = fb::view(torch::avg_pool2d(fb::view(image, {1, 3, h, w}), std::vector<int64_t>{2, 2}),
                               {1, 1, 3, plan::floordiv(h, 2), plan::floordiv(w, 2)});
    const auto base = vae.encode(half).narrow(1, 0, 1).contiguous().flatten();
    const auto full = vae.encode(image).narrow(1, 0, 1).contiguous().flatten();
    return torch::cat({base, full});
}

torch::Tensor LtxVideoVAEImpl::encode(const torch::Tensor& px) {
    torch::NoGradGuard ng;
    TORCH_CHECK(fb::rank(px) == 5, "ltx-vae encode: expected [B,T,3,H,W]");

    // [0,1] -> [-1,1], then [B,T,3,H,W] -> [B,3,T,H,W].
    auto x = (px.to(torch::kFloat32) * 2.0f - 1.0f).to(px.scalar_type())
                 .permute({0, 2, 1, 3, 4}).contiguous();

    // patchify: RGB -> 48 channels by space-to-depth of 4 in H and W. Mirrors
    // unpatchify, so h maps to the FASTEST channel index.
    const auto B = fb::dim(x, 0), T = fb::dim(x, 2);
    const auto H = plan::floordiv(fb::dim(x, 3), kPatch), W = plan::floordiv(fb::dim(x, 4), kPatch);
    x = fb::reshape(fb::view(x, {B, 3, T, H, kPatch, W, kPatch})   // b c d h q w r
                        .permute({0, 1, 6, 4, 2, 3, 5}),           // b c r q d h w
                    {B, 3 * kPatch * kPatch, T, H, W})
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

namespace {
// Where the decoder's last stage begins: its last upsample.
std::size_t tail_begin() {
    const auto& spec = ltx_vae_decoder_spec();
    std::size_t begin = 0;
    for (std::size_t i = 0; i < spec.size(); ++i)
        if (spec[i].res == 0) begin = i;
    return begin;
}
}  // namespace

std::int64_t ltx_vae_tail_halo() {
    // One frame for each convolution from the last upsample to conv_out.
    const auto& spec = ltx_vae_decoder_spec();
    std::int64_t halo = 1;   // conv_out
    for (std::size_t i = tail_begin(); i < spec.size(); ++i)
        halo += spec[i].res > 0 ? 2 * spec[i].res : 1;
    return halo;
}

torch::Tensor LtxVideoVAEImpl::decode_tiled(const torch::Tensor& z,
                                           int64_t tile_lat, int64_t tail_frames) {
    torch::NoGradGuard ng;
    TORCH_CHECK(fb::rank(z) == 5 && tile_lat >= 0 && tail_frames >= 0,
                "ltx-vae: invalid tiled decode geometry");
    const auto height = fb::dim(z, 3), width = fb::dim(z, 4);
    const Dim spatial_step = tile_lat ? Dim(tile_lat) : plan::max(height, width);
    if (height <= spatial_step && width <= spatial_step) return decode(z, tail_frames);
    const Dim halo = ltx_vae_spatial_halo();
    // Keep every window's shape identical, including the edges. The stage's
    // asynchronous reuse pool then reuses the same buffers and library plans
    // instead of retaining several incompatible edge/interior working sets.
    // (Rows and columns as chunks of the step: the core of each window, its start and length; §5.8's core
    // and halo. Every window allocates alike: the result is made before the loops.)
    const auto height_window = plan::min(height, spatial_step + halo * 2);
    const auto width_window = plan::min(width, spatial_step + halo * 2);
    // The result is made before the loops, never by the first window (plan design E20: a first pass that
    // allocates what no other does is a head pass of its own, and a variant per small pass count). It is
    // the decode's own output: every frame of the clip (the first latent frame is one, each later one
    // kTemporalScale), three channels, in the latent's format.
    auto result = fb::empty({fb::dim(z, 0), (fb::dim(z, 1) - 1) * kTemporalScale + 1, Dim(3),
                             height * kSpatialScale, width * kSpatialScale}, z.options());
    fb::plan_chunks("ltx_vae_tile_rows", height, spatial_step, [&](const Dim& y, const Dim& core_h) {
        const auto y0 = plan::min(plan::max(Dim(0), y - halo), height - height_window);
        fb::plan_chunks("ltx_vae_tile_columns", width, spatial_step, [&](const Dim& x, const Dim& core_w) {
            const auto x0 = plan::min(plan::max(Dim(0), x - halo), width - width_window);
            const auto tile = fb::narrow(fb::narrow(z, 3, y0, height_window), 4, x0, width_window).contiguous();
            const auto decoded = decode(tile, tail_frames);
            const auto place = fb::narrow(fb::narrow(result, 3, y * kSpatialScale, core_h * kSpatialScale),
                                          4, x * kSpatialScale, core_w * kSpatialScale);
            const auto core = fb::narrow(fb::narrow(decoded, 3, (y - y0) * kSpatialScale, core_h * kSpatialScale),
                                         4, (x - x0) * kSpatialScale, core_w * kSpatialScale);
            require_piece_fits("a tile", core, place);
            place.copy_(core);
        }, fb::RepeatPasses::InPlace);
    }, fb::RepeatPasses::InPlace);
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

// THE DECODER RUNS IN WINDOWS OF TIME, LAYER BY LAYER.
//
// Every layer here is a 3x3x3 convolution between per-position operations, so
// a frame of a layer's output depends on that frame of its input and one
// neighbour each side (two for a residual pair). A layer can therefore be run
// over a window of frames at a time and give exactly what running it over the
// whole clip gives, as long as the window carries that many extra frames at
// each end that is not an end of the clip: the frames the convolution's own
// edge padding has touched are the ones thrown away.
//
// What that buys is memory. Run whole, a residual pair holds four or five
// activations of the full clip at once, and at 1920x1088 for ten seconds one
// of the last stage's is 8 GiB: the decode planned 23 GiB live and 37 GiB of
// pool, more than a 32 GiB card places. In windows it holds ONE activation of
// the clip (the pair writes its result back over its input) and a window's
// worth of the rest. Whole-latent tiling cannot do this: the halo of the whole
// decoder is most of a 1080p latent, so its tiles were nearly the whole frame.
//
// A window is as many frames of the layer's widest activation as fit
// kLtxDecodeWindowBytes, and never so few that the extra frames outnumber the
// ones kept; a clip no longer than that runs whole, as it always did.
namespace {

constexpr int64_t kLtxDecodeWindowBytes = int64_t{1} << 30;

// A window's frames: as many of one frame of [B, channels, ., H, W] as fit kLtxDecodeWindowBytes, and never so
// few that the halo outnumbers the kept frames (a formula of the spatial sizes, §5.8).
Dim decode_window_frames(const torch::Tensor& x, int64_t channels, int64_t halo) {
    const auto frame_bytes = fb::dim(x, 0) * channels * fb::dim(x, 3) * fb::dim(x, 4) *
                             static_cast<int64_t>(x.element_size());
    return plan::max(plan::floordiv(Dim(kLtxDecodeWindowBytes), plan::max(frame_bytes, 1)), Dim(4 * halo));
}

// x = block(x), written back over x ([B, C, T, H, W], contiguous, the
// caller's alone).
void res_block_by_time(LtxVaeResBlockImpl& block, torch::Tensor& x) {
    constexpr int64_t halo = 2;   // two convolutions
    const int64_t frames = fb::raw_size(x, 2);
    const auto window = decode_window_frames(x, fb::raw_size(x, 1), halo);
    if (Dim(frames) <= window) {
        x = block.forward(x);
        return;
    }
    // The frames before a run have been overwritten by the time it runs, so
    // the last `halo` INPUT frames of each run are kept for the next.
    torch::Tensor kept;
    fb::plan_time_windows("ltx_res_block_by_time", frames, window, halo, [&](const fb::TimeWindow& w) {
        const auto input = w.first
            ? fb::narrow(x, 2, 0, w.window_end).contiguous()
            : torch::cat({kept, fb::narrow(x, 2, w.begin, w.window_end - w.begin)}, 2);
        if (!w.last) kept = fb::narrow(input, 2, w.end - Dim(halo) - w.window_begin, halo).contiguous();
        const auto output = block.forward(input);
        fb::narrow(x, 2, w.begin, w.end - w.begin).copy_(fb::narrow(output, 2, w.begin - w.window_begin, w.end - w.begin));
    });
}

// up(x): [B, C, T, H, W] -> [B, C', T*st (less the first frame when st is 2), H*sh, W*sw].
torch::Tensor upsample_by_time(LtxVaeUpsampleImpl& up, const torch::Tensor& x) {
    constexpr int64_t halo = 1;
    const int64_t frames = fb::raw_size(x, 2);
    const auto window = decode_window_frames(x, fb::weight_sizes(up.conv->weight).at(0), halo);
    if (Dim(frames) <= window) return up.forward(x);
    const int64_t stride = up.st_;
    const int64_t dropped = stride == 2 ? 1 : 0;   // the frame the edge padding invented
    // The result is made before the loop, never by the first window (§5.2a, E20; E60: the first window's result
    // made it a head pass, and every small window count a variant). What expand makes of the whole clip: the
    // conv's channels folded into time and space, less the invented frame.
    const auto channels = fb::weight_sizes(up.conv->weight).at(0) / (stride * up.sh_ * up.sw_);
    const auto result = fb::empty({fb::dim(x, 0), Dim(channels), Dim(frames * stride - dropped),
                                   fb::dim(x, 3) * up.sh_, fb::dim(x, 4) * up.sw_}, x.options());
    fb::plan_time_windows("ltx_upsample_by_time", frames, window, halo, [&](const fb::TimeWindow& w) {
        const auto expanded = up.expand(fb::narrow(x, 2, w.window_begin, w.window_end - w.window_begin).contiguous());
        // Frame f of the input is frames [f*stride, (f+1)*stride) of the fold.
        const auto first = w.first ? Dim(dropped) : w.begin * stride;   // (max(begin*stride, dropped))
        const auto count = w.end * stride - first;
        const auto place = fb::narrow(result, 2, first - dropped, count);
        const auto kept = fb::narrow(expanded, 2, first - w.window_begin * stride, count);
        require_piece_fits("an upsample window", kept, place);
        place.copy_(kept);
    }, fb::RepeatPasses::InPlace);
    return result;
}

}  // namespace

torch::Tensor LtxVideoVAEImpl::to_pixels(const torch::Tensor& y) {
    // 48 -> 3 by pixel-unshuffle of 4. The channel axis decomposes as
    // (c p r q) with p the temporal patch (1 here), and the output pairs
    // h with q — the FASTEST index — and w with r, the middle one.
    // Swapping those two is shape-compatible (both are 4) and transposes the
    // pixels inside every 4x4 patch, which reads as a checkerboard dither over
    // an otherwise plausible image.
    const auto B = fb::dim(y, 0), T = fb::dim(y, 2), H = fb::dim(y, 3), W = fb::dim(y, 4);
    auto pixels = fb::reshape(fb::view(y, {B, 3, kPatch, kPatch, T, H, W})   // dim2 = r, dim3 = q
                                  .permute({0, 4, 1, 5, 3, 6, 2}),           // b f c h q w r
                              {B, T, 3, H * kPatch, W * kPatch});
    // The decoder emits in [-1,1]; the encoder's input convention is [0,1].
    return pixels.add_(1.0f).mul_(0.5f).clamp_(0.0f, 1.0f);
}

namespace {
// The pixels of a run of windows over x's frames: `pixels(input, w)` gives a window's kept frames as pixels
// [B, kept, 3, H x scale_h, W x scale_w], the scales the picture's size over x's. The result [B, frames, 3, ...] is
// made before the loop, never by the first window (§5.2a, E20; E60). The first window keeps window - halo frames
// and a middle one window - 2 halo, so the first is the loop's head pass (InPlace: always run, never counted).
template <class Pixels>
torch::Tensor pixels_by_windows(const char* name, const torch::Tensor& x, const Dim& window, int64_t halo,
                                int64_t scale_h, int64_t scale_w, Pixels&& pixels) {
    const int64_t frames = fb::raw_size(x, 2);
    const auto result = fb::empty({fb::dim(x, 0), Dim(frames), Dim(3), fb::dim(x, 3) * scale_h,
                                   fb::dim(x, 4) * scale_w}, x.options());
    fb::plan_time_windows(name, frames, window, halo, [&](const fb::TimeWindow& w) {
        const auto kept = pixels(fb::narrow(x, 2, w.window_begin, w.window_end - w.window_begin).contiguous(), w);
        const auto place = fb::narrow(result, 1, w.begin, w.end - w.begin);
        require_piece_fits("a pixel window", kept, place);
        place.copy_(kept);
    }, fb::RepeatPasses::InPlace);
    return result;
}
}  // namespace

torch::Tensor LtxVideoVAEImpl::pixels_by_time(const torch::Tensor& x) {
    constexpr int64_t halo = 1;
    const int64_t frames = fb::raw_size(x, 2);
    const auto window = decode_window_frames(x, fb::raw_size(x, 1), halo);
    if (Dim(frames) <= window) return to_pixels(conv_out->forward(ltx_pixel_norm_silu(x, 1, 1)));
    return pixels_by_windows("ltx_pixels_by_time", x, window, halo, kPatch, kPatch,
                             [&](const torch::Tensor& input, const fb::TimeWindow& w) {
        const auto y = conv_out->forward(ltx_pixel_norm_silu(input, 1, 1));   // [B,48,T,H,W]
        return to_pixels(fb::narrow(y, 2, w.begin - w.window_begin, w.end - w.begin));
    });
}

// The whole last stage -- its upsample, its residual pairs and conv_out -- run
// over one window of frames at a time, `core_frames` of them kept from each.
// The stage's own activation, the largest of the decode (8 GiB at 1920x1088
// for ten seconds), then never exists for the whole clip: what does is the
// stage's input, a quarter of that size, and the pixels. The price is the
// halo, ltx_vae_tail_halo() frames at each end of a window computed and thrown
// away, so the plan asks for this only when the layer-by-layer form above does
// not fit.
torch::Tensor LtxVideoVAEImpl::tail_by_time(const torch::Tensor& x, int64_t core_frames) {
    const auto first = tail_begin();
    const int64_t halo = ltx_vae_tail_halo();
    const int64_t frames = fb::raw_size(x, 2);
    const auto pixels = [&](const torch::Tensor& input, const fb::TimeWindow& w) {
        auto y = input;
        for (auto& [idx, m] : blocks_) {
            if (static_cast<std::size_t>(idx) < first) continue;
            y = m.forward<torch::Tensor>(y);
        }
        y = conv_out->forward(ltx_pixel_norm_silu(y, 1, 1));   // [B,48,T,H,W]
        return to_pixels(fb::narrow(y, 2, w.begin - w.window_begin, w.end - w.begin));
    };
    // (a clip no longer than one window: the window is the clip)
    if (frames <= core_frames + 2 * halo) {
        fb::TimeWindow whole{Dim(0), Dim(frames), Dim(0), Dim(frames), true, true};
        return pixels(x, whole);
    }
    // (the stage's upsample keeps time, st 1: decode checks it; its space and the pixels' patch scale the picture)
    const auto& up = ltx_vae_decoder_spec()[first];
    return pixels_by_windows("ltx_tail_by_time", x, Dim(core_frames + 2 * halo), halo, up.sh * kPatch,
                             up.sw * kPatch, pixels);
}

torch::Tensor LtxVideoVAEImpl::decode(const torch::Tensor& z, int64_t tail_frames) {
    torch::NoGradGuard ng;
    TORCH_CHECK(fb::rank(z) == 5 && tail_frames >= 0, "ltx-vae: expected [B,T,C,h,w]");

    // [B,T,C,h,w] -> [B,C,T,h,w]; the decoder is channel-first in 3D.
    auto x = z.permute({0, 2, 1, 3, 4}).contiguous();

    // Latents arrive NORMALISED from the DiT. x*std + mean, per channel.
    if (mean_of_means_.defined()) {
        auto m = mean_of_means_.view({1, -1, 1, 1, 1}).to(x.options());
        auto s = std_of_means_.view({1, -1, 1, 1, 1}).to(x.options());
        x = x * s + m;
    }

    x = causal_conv(conv_in, x, kDecoderCausal);
    const auto& spec = ltx_vae_decoder_spec();
    const auto tail = tail_begin();
    TORCH_CHECK(tail_frames == 0 || spec[tail].st == 1, "ltx-vae: the last stage is windowed in its own frames");
    for (auto& [idx, m] : blocks_) {
        const auto at = static_cast<std::size_t>(idx);
        if (tail_frames > 0 && at == tail) return tail_by_time(x, tail_frames);
        if (spec[at].res > 0) res_block_by_time(m.get<LtxVaeResBlockImpl>(), x);
        else x = upsample_by_time(m.get<LtxVaeUpsampleImpl>(), x);
    }
    return pixels_by_time(x);
}

Weights ltx_vae_host_weights(const ModelSource& source, c10::ScalarType dtype) {
    const auto file = source.read();
    Weights weights(source.path().stem().string(), "", dtype, file->home_node());
    weights.set_storage_allocator(file->storage_allocator());
    const auto bind = [&](const std::string& module, const std::string& key, c10::ScalarType type) {
        take_file_tensor(weights, *file, module, key, type);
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
