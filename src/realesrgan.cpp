#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/realesrgan.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace foxburrow {

// ---------- ResidualDenseBlock ----------

ResidualDenseBlockImpl::ResidualDenseBlockImpl(int num_feat, int num_grow_ch) {
    conv1 = register_module("conv1",
        foxburrow::nn::Conv2d(num_feat,                    num_grow_ch, 3, 1, 1));
    conv2 = register_module("conv2",
        foxburrow::nn::Conv2d(num_feat + num_grow_ch,      num_grow_ch, 3, 1, 1));
    conv3 = register_module("conv3",
        foxburrow::nn::Conv2d(num_feat + 2 * num_grow_ch,  num_grow_ch, 3, 1, 1));
    conv4 = register_module("conv4",
        foxburrow::nn::Conv2d(num_feat + 3 * num_grow_ch,  num_grow_ch, 3, 1, 1));
    conv5 = register_module("conv5",
        foxburrow::nn::Conv2d(num_feat + 4 * num_grow_ch,  num_feat,    3, 1, 1));
}

torch::Tensor ResidualDenseBlockImpl::forward(const torch::Tensor& x) {
    auto x1 = conv1->forward(x);
    at::leaky_relu_(x1, 0.2);
    auto x2 = conv2->forward(torch::cat({x, x1}, 1));
    at::leaky_relu_(x2, 0.2);
    auto x3 = conv3->forward(torch::cat({x, x1, x2}, 1));
    at::leaky_relu_(x3, 0.2);
    auto x4 = conv4->forward(torch::cat({x, x1, x2, x3}, 1));
    at::leaky_relu_(x4, 0.2);
    auto x5 = conv5->forward(torch::cat({x, x1, x2, x3, x4}, 1));
    return x5.mul_(0.2).add_(x);
}

// ---------- RRDB ----------

RRDBImpl::RRDBImpl(int num_feat, int num_grow_ch) {
    rdb1 = register_module("rdb1", ResidualDenseBlock(num_feat, num_grow_ch));
    rdb2 = register_module("rdb2", ResidualDenseBlock(num_feat, num_grow_ch));
    rdb3 = register_module("rdb3", ResidualDenseBlock(num_feat, num_grow_ch));
}

torch::Tensor RRDBImpl::forward(const torch::Tensor& x) {
    auto out = rdb3->forward(rdb2->forward(rdb1->forward(x)));
    return out.mul_(0.2).add_(x);
}

// ---------- RRDBNet ----------

namespace {

// pixel_unshuffle: inverse of pixel_shuffle.
// [B, C, H*s, W*s] -> [B, C*s*s, H, W].
torch::Tensor pixel_unshuffle(const torch::Tensor& x, int scale) {
    auto b = x.size(0), c = x.size(1), h = x.size(2), w = x.size(3);
    auto out_c = c * scale * scale;
    auto out_h = h / scale;
    auto out_w = w / scale;
    auto y = x.view({b, c, out_h, scale, out_w, scale});
    return y.permute({0, 1, 3, 5, 2, 4}).contiguous().view({b, out_c, out_h, out_w});
}

}  // namespace

RRDBNetImpl::RRDBNetImpl(int scale, int num_in_ch, int num_out_ch,
                         int num_feat, int num_block, int num_grow_ch)
    : scale_(scale), num_feat_(num_feat), num_grow_ch_(num_grow_ch)
{
    // The first conv sees pre-unshuffled channels for scale=2.
    int conv_first_in = num_in_ch;
    if (scale == 2)      conv_first_in = num_in_ch * 4;
    else if (scale == 1) conv_first_in = num_in_ch * 16;

    conv_first = register_module("conv_first",
        foxburrow::nn::Conv2d(conv_first_in, num_feat, 3, 1, 1));

    body = register_module("body", torch::nn::Sequential());
    for (int i = 0; i < num_block; ++i) {
        body->push_back(RRDB(num_feat, num_grow_ch));
    }

    conv_body = register_module("conv_body",
        foxburrow::nn::Conv2d(num_feat, num_feat, 3, 1, 1));
    conv_up1  = register_module("conv_up1",
        foxburrow::nn::Conv2d(num_feat, num_feat, 3, 1, 1));
    conv_up2  = register_module("conv_up2",
        foxburrow::nn::Conv2d(num_feat, num_feat, 3, 1, 1));
    conv_hr   = register_module("conv_hr",
        foxburrow::nn::Conv2d(num_feat, num_feat, 3, 1, 1));
    conv_last = register_module("conv_last",
        foxburrow::nn::Conv2d(num_feat, num_out_ch, 3, 1, 1));
}

torch::Tensor RRDBNetImpl::forward(const torch::Tensor& x_in) {
    namespace F = torch::nn::functional;

    // pixel_unshuffle (below) views the input as [b,c,H/f,f,W/f,f], which is
    // only valid when H and W are divisible by the unshuffle factor f. An odd
    // input dimension (e.g. a 741-px tile from a non-/2 hires/ESRGAN source)
    // made the view fail: "shape '[1,3,370,2,522,2]' is invalid for input of
    // size 2320812" — and that threw out of the runner. Pad the input up to a
    // multiple of f (replicate so the border carries real edge pixels, not
    // zeros), then crop the padded margin off the output. The network always
    // upsamples the unshuffled feature map by 4×, so the overall upscale is
    // 4/f (x2plus→2, the scale=1 model→1, the scale=4 model→4); the crop uses
    // that to recover exactly orig_dim × net_scale.
    const int unshuffle = (scale_ == 2) ? 2 : (scale_ == 1) ? 4 : 1;
    const int net_scale = 4 / unshuffle;
    const int64_t H0 = x_in.size(2), W0 = x_in.size(3);
    const int64_t padH = (unshuffle - H0 % unshuffle) % unshuffle;
    const int64_t padW = (unshuffle - W0 % unshuffle) % unshuffle;
    torch::Tensor x = x_in;
    if (padH || padW) {
        x = F::pad(x, F::PadFuncOptions({0, padW, 0, padH})
                          .mode(torch::kReplicate));
    }

    torch::Tensor feat;
    if (scale_ == 2)      feat = pixel_unshuffle(x, 2);
    else if (scale_ == 1) feat = pixel_unshuffle(x, 4);
    else                  feat = x;

    feat = conv_first->forward(feat);
    {
        auto body_feat = conv_body->forward(body->forward(feat));
        feat.add_(body_feat);
    }

    // Two stages of 2× nearest-neighbour upsample + 3x3 conv + LeakyReLU.
    feat = F::interpolate(feat,
        F::InterpolateFuncOptions().scale_factor(std::vector<double>{2.0, 2.0})
            .mode(torch::kNearest));
    feat = conv_up1->forward(feat);
    at::leaky_relu_(feat, 0.2);
    feat = F::interpolate(feat,
        F::InterpolateFuncOptions().scale_factor(std::vector<double>{2.0, 2.0})
            .mode(torch::kNearest));
    feat = conv_up2->forward(feat);
    at::leaky_relu_(feat, 0.2);
    feat = conv_hr->forward(feat);
    at::leaky_relu_(feat, 0.2);
    auto out = conv_last->forward(feat);
    // Crop the upscaled padding margin so the result is exactly the original
    // dims × net_scale (no-op when the input was already aligned).
    if (padH || padW) {
        out = out.slice(2, 0, H0 * net_scale)
                 .slice(3, 0, W0 * net_scale)
                 .contiguous();
    }
    return out;
}

// ---------- Loader ----------

RRDBNet build_rrdbnet_from_state_dict(
    const std::unordered_map<std::string, torch::Tensor>& sd,
    const std::string& label) {
    auto it = sd.find("conv_first.weight");
    if (it == sd.end()) {
        throw std::runtime_error("rrdbnet: missing conv_first.weight in " + label);
    }
    if (it->second.dim() != 4)
        throw std::runtime_error("rrdbnet: conv_first.weight must have rank four");
    const int64_t in_ch = it->second.size(1);
    int scale = 0;
    if      (in_ch == 3)  scale = 4;
    else if (in_ch == 12) scale = 2;
    else if (in_ch == 48) scale = 1;
    else throw std::runtime_error("rrdbnet: unexpected conv_first in-channels " +
                                  std::to_string(in_ch));

    // num_feat = conv_first out-channels. The standard x2/x4plus is 64, but
    // compact/anime RRDBNet variants use a different width — read it from the
    // weights so the VRAM estimate budgets the real channel count (audit: the
    // tile picker used to assume 64 unconditionally).
    const int num_feat = static_cast<int>(it->second.size(0));

    // num_block from highest body.N
    int num_block = 0;
    for (const auto& [k, _] : sd) {
        if (k.rfind("body.", 0) != 0) continue;
        size_t dot = k.find('.', 5);
        if (dot == std::string::npos) continue;
        int n = std::atoi(k.substr(5, dot - 5).c_str());
        if (n + 1 > num_block) num_block = n + 1;
    }
    if (num_block == 0) throw std::runtime_error("RRDB source has no residual blocks");
    const auto growth = sd.find("body.0.rdb1.conv1.weight");
    if (growth == sd.end() || growth->second.dim() != 4)
        throw std::runtime_error("RRDB source has no growth-channel geometry");
    const auto num_grow_ch = static_cast<int>(growth->second.size(0));

    spdlog::info("RRDBNet: loading {} (scale={}, num_feat={}, num_block={}, params={})",
                 label, scale, num_feat, num_block, sd.size());

    ShapeModuleConstructionScope shape;
    auto net = RRDBNet(scale, /*num_in_ch=*/3, /*num_out_ch=*/3,
                       num_feat, num_block, num_grow_ch);

    // Copy weights into the freshly-constructed module by name. We didn't go
    // through SdxlComponentOwner — this is a small standalone net.
    torch::NoGradGuard ng;
    int loaded = 0, missing = 0;
    for (auto& kv : net->named_parameters(/*recurse=*/true)) {
        auto sit = sd.find(kv.key());
        if (sit == sd.end()) { ++missing; continue; }
        if (!sit->second.is_floating_point())
            throw std::runtime_error("rrdbnet: non-floating parameter " + kv.key());
        if (sit->second.sizes() != kv.value().sizes()) {
            throw std::runtime_error("rrdbnet: shape mismatch on " + kv.key());
        }
        bind_inference_tensor(kv.value(), sit->second);
        ++loaded;
    }
    if (missing > 0) {
        throw std::runtime_error("RRDB source is missing " + std::to_string(missing) + " parameters: " + label);
    }
    spdlog::info("  RRDBNet weight-load: {} params loaded", loaded);
    return net;
}

// ---------- Tiled forward ----------

namespace {

// Pick the net's compute dtype from one of its parameters. We need this so
// the caller can hand us fp32 input and we'll automatically downcast for an
// fp16 net (and re-cast the output back to fp32 before returning).
c10::ScalarType net_dtype(const RRDBNet& net) {
    for (const auto& kv : net->named_parameters()) {
        return kv.value().scalar_type();
    }
    return torch::kFloat32;
}

}  // namespace

RrdbTileGrid rrdb_tile_grid(std::int64_t height, std::int64_t width, int tile, int tile_pad) {
    RrdbTileGrid grid;
    grid.tiled = tile > 0 && (height > tile || width > tile);
    const auto axis = [&](std::int64_t size) {
        RrdbTileAxis a;
        a.extent = !grid.tiled || size <= std::int64_t(tile) + tile_pad ? size : std::int64_t(tile);
        a.count = a.extent > 0 ? (size + a.extent - 1) / a.extent : 1;
        a.margin = grid.tiled ? std::min<std::int64_t>(tile_pad, std::max<std::int64_t>(size - 1, 0)) : 0;
        return a;
    };
    grid.y = axis(height);
    grid.x = axis(width);
    return grid;
}

torch::Tensor rrdbnet_tiled_forward(RRDBNet& net,
                                    const torch::Tensor& img,
                                    const RrdbnetTiledOptions& opts)
{
    if (img.dim() != 4) throw std::invalid_argument("rrdbnet_tiled_forward: img must be [B,C,H,W]");
    const int scale = net->scale_;
    const int64_t B = img.size(0), C = img.size(1);
    const int64_t H = img.size(2), W = img.size(3);
    const int tile_size  = opts.tile_size;
    const int tile_pad   = opts.tile_pad;
    const int tile_batch = std::max(1, opts.tile_batch);
    const auto compute_dtype = net_dtype(net);
    const auto caller_dtype  = img.scalar_type();
    const auto mem_format    = opts.channels_last
        ? at::MemoryFormat::ChannelsLast : at::MemoryFormat::Contiguous;

    auto to_compute = [&](const torch::Tensor& t) {
        return t.to(compute_dtype).contiguous(mem_format);
    };
    auto forward_one = [&](const torch::Tensor& x) {
        return net->forward(x);
    };

    // No tiling if tile_size <= 0 or input fits inside a single tile.
    const auto grid = rrdb_tile_grid(H, W, tile_size, tile_pad);
    if (!grid.tiled) {
        torch::NoGradGuard ng;
        auto out = forward_one(to_compute(img));
        return out.to(caller_dtype);
    }

    namespace F = torch::nn::functional;

    // (rrdb_tile_grid: an axis no larger than a tile plus the margin is one tile
    // the size of the image, so a dimension that fits is never padded past its
    // content; the "+ tile_pad" guard keeps an axis a hair over a tile from
    // spawning a near-empty second tile whose fill pad would exceed the image.
    // The margin is clamped below the axis: reflect requires pad < dim.)
    const int64_t th = grid.y.extent, tw = grid.x.extent;
    const int tiles_y = static_cast<int>(grid.y.count), tiles_x = static_cast<int>(grid.x.count);
    const int64_t pmy = grid.y.margin, pmx = grid.x.margin;

    // Pad so every tile is exactly (th + 2*pmy) × (tw + 2*pmx) — uniform shape
    // lets a batch of tiles cat along dim 0 and forward in one shot. left/top =
    // margin; right/bottom = margin + how far the last tile runs past the image.
    const int64_t pad_right  = int64_t(tiles_x) * tw - W + pmx;
    const int64_t pad_bottom = int64_t(tiles_y) * th - H + pmy;
    auto padded = F::pad(img,
        F::PadFuncOptions({pmx, pad_right, pmy, pad_bottom}).mode(torch::kReflect));

    const int64_t tile_full_h = th + 2 * pmy;
    const int64_t tile_full_w = tw + 2 * pmx;

    // Accumulate the (padded, upscaled) output into `out_padded`, then crop
    // to the actual H*scale × W*scale at the end.
    const int64_t out_h_padded = int64_t(tiles_y) * th * scale;
    const int64_t out_w_padded = int64_t(tiles_x) * tw * scale;
    auto out_padded = at::empty({B, C, out_h_padded, out_w_padded},
        img.options().dtype(compute_dtype).memory_format(mem_format));

    const int64_t pad_out_y    = pmy * scale;
    const int64_t pad_out_x    = pmx * scale;
    const int64_t core_out_h   = th  * scale;
    const int64_t core_out_w   = tw  * scale;

    const int total_tiles = tiles_x * tiles_y;
    std::vector<torch::Tensor> batch_slices;
    batch_slices.reserve(static_cast<std::size_t>(tile_batch));

    auto flush_batch = [&](int batch_first_idx) {
        if (batch_slices.empty()) return;
        torch::NoGradGuard ng;
        // Each slice is [B, C, tile_full_h, tile_full_w] — cat along dim=0 gives
        // [B * n, ...]; the net is fully convolutional so the batch dim is free.
        auto stacked = to_compute(torch::cat(batch_slices, /*dim=*/0));
        auto stacked_out = forward_one(stacked);

        const int n_in_batch = static_cast<int>(batch_slices.size());
        for (int j = 0; j < n_in_batch; ++j) {
            const int idx = batch_first_idx + j;
            const int ty = idx / tiles_x;
            const int tx = idx % tiles_x;
            // Strip the pad margin and write the core_out_h × core_out_w patch
            // into the padded output canvas.
            auto piece = stacked_out
                .slice(0, int64_t(j) * B, int64_t(j + 1) * B)
                .slice(2, pad_out_y, pad_out_y + core_out_h)
                .slice(3, pad_out_x, pad_out_x + core_out_w);
            out_padded
                .slice(2, int64_t(ty) * core_out_h, int64_t(ty + 1) * core_out_h)
                .slice(3, int64_t(tx) * core_out_w, int64_t(tx + 1) * core_out_w)
                .copy_(piece);
        }
        batch_slices.clear();
    };

    for (int idx = 0; idx < total_tiles; ++idx) {
        const int ty = idx / tiles_x;
        const int tx = idx % tiles_x;
        const int64_t y0 = int64_t(ty) * th;
        const int64_t x0 = int64_t(tx) * tw;
        auto tile_in = padded.slice(2, y0, y0 + tile_full_h)
                             .slice(3, x0, x0 + tile_full_w);
        batch_slices.push_back(tile_in);
        if (static_cast<int>(batch_slices.size()) == tile_batch) {
            flush_batch(idx + 1 - tile_batch);
        }
    }
    flush_batch(total_tiles - static_cast<int>(batch_slices.size()));

    // Crop the padded canvas down to the actual output size, restore the
    // caller's memory format + dtype, return.
    auto out = out_padded
        .slice(2, 0, H * scale)
        .slice(3, 0, W * scale)
        .contiguous();
    return out.to(caller_dtype);
}

// ---------- VRAM-aware tile-size picker ----------

std::size_t estimate_rrdbnet_peak_bytes(int tile_in, int batch, int scale,
                                        int internal_ch)
{
    // RRDBNet's TRUE peak is the conv5 concat (num_feat + 4*num_grow_ch = 192 ch for the default
    // 64/32 config) at the UN-upsampled tile resolution. We model it with an equivalent calibrated
    // PROXY — internal_ch (= num_feat, derived from the loaded conv_first) channels at the
    // post-upsample [batch, ch, scale*tile, scale*tile] shape — and let kFudge absorb the
    // difference plus input/output liveness and cuDNN 3×3 workspace. fp16 = 2 bytes. The proxy +
    // fudge are calibrated (scripts/bench_tile_size.sh) for the standard config (num_feat=64,
    // num_grow_ch=32); other widths scale linearly with internal_ch here, which is the right
    // first-order correction (a non-64 net would still benefit from re-calibration of kFudge).
    constexpr double kBytesPerElem = 2.0;   // fp16
    constexpr double kFudge        = 3.0;
    const double out_spatial = double(scale) * double(tile_in);
    return static_cast<std::size_t>(
        double(batch) * double(internal_ch) *
        out_spatial * out_spatial *
        kBytesPerElem * kFudge);
}

std::size_t estimate_rrdbnet_canvas_bytes(int img_h, int img_w, int scale,
                                          int tile, int tile_pad,
                                          int batch, int channels)
{
    // rrdbnet_tiled_forward allocates three WHOLE-IMAGE buffers that no per-tile
    // estimate sees: out_padded ([B,C,tiles_y*th*scale, tiles_x*tw*scale], compute
    // dtype), the cropped `.contiguous()` copy at [B,C,H*scale,W*scale], and
    // `out.to(caller_dtype)` of that crop. Two are live at once at each hand-off
    // (canvas+crop while cropping, then crop+converted while converting), so the
    // peak is max of those two pairs.
    //
    // Compute dtype is the net's — fp16 in every shipped upscaler, the same 2 B
    // assumption estimate_rrdbnet_peak_bytes is calibrated against. The caller
    // dtype is fp32 on both live paths (upscale_op and the SDXL/Anima hires
    // tails hand in a float [0,1] image), so 4 B is the honest figure rather
    // than the optimistic one.
    constexpr double kComputeElem = 2.0;   // fp16 net weights/activations
    constexpr double kCallerElem  = 4.0;   // fp32 image in/out
    if (batch < 1) batch = 1;
    if (channels < 1) channels = 3;

    // (the forward's own grid: an axis no larger than tile+pad is ONE tile sized
    // exactly to the image, so it contributes no padding waste)
    const auto grid = rrdb_tile_grid(img_h, img_w, tile, tile_pad);
    const double th = double(grid.y.extent), ty = double(grid.y.count);
    const double tw = double(grid.x.extent), tx = double(grid.x.count);

    const double bc      = double(batch) * double(channels);
    const double canvas  = bc * (ty * th * scale) * (tx * tw * scale) * kComputeElem;
    const double crop    = bc * (double(img_h) * scale) * (double(img_w) * scale);
    const double peak    = std::max(canvas + crop * kComputeElem,
                                    crop * (kComputeElem + kCallerElem));
    return static_cast<std::size_t>(peak);
}

int pick_rrdbnet_tile_size(int scale, int img_h, int img_w, int batch,
                           std::size_t budget_bytes, int tile_pad, int num_feat,
                           int img_batch, int img_channels)
{
    if (batch < 1) batch = 1;
    const int max_img = std::max(img_h, img_w);

    // Biggest → smallest. 768 left out on purpose (cuDNN trap on both Ada
    // and Ampere — runs 2–3× slower than its neighbors).
    constexpr int kCandidates[] = {1024, 512, 256, 128};
    for (int tile : kCandidates) {
        // Skip candidates bigger than the image — otherwise we'd waste
        // memory padding past the image edge. (E.g. for a 768² input, this
        // skips tile=1024 and lands on tile=512, sidestepping the 768 cuDNN
        // trap that a naive `std::min(candidate, image)` cap would create.)
        if (tile > max_img) continue;

        // (the forward's own grid: an axis no larger than tile+pad is one tile of the image's size; the
        // square proxy below takes the larger side of a tile with its margins)
        const auto grid = rrdb_tile_grid(img_h, img_w, tile, tile_pad);
        const int tile_in = static_cast<int>(std::max(grid.y.extent + 2 * grid.y.margin,
                                                      grid.x.extent + 2 * grid.x.margin));
        const int total_tiles = static_cast<int>(grid.y.count * grid.x.count);
        const int eff_batch = std::min(batch, total_tiles);

        const auto peak = estimate_rrdbnet_peak_bytes(tile_in, eff_batch, scale,
                                                      num_feat);
        // The whole-image canvas/crop/convert buffers are live ACROSS the tile
        // loop, so they are additive with the per-tile activation rather than an
        // alternative to it. Charging only the tile is what let a large input
        // pick tile=1024 (~6.6 GiB for the default 64-feat net) and then need a
        // canvas the budget had never seen.
        const auto canvas = estimate_rrdbnet_canvas_bytes(img_h, img_w, scale, tile,
                                                          tile_pad, img_batch,
                                                          img_channels);
        if (peak + canvas <= budget_bytes) return tile;
    }
    // Image smaller than 128 OR even tile=128 doesn't fit the budget —
    // return 128 anyway so the caller gets an actual forward attempt
    // (will pad up to 128) instead of silently doing nothing. When the canvas
    // alone exceeds the budget no tile can help; the caller's OOM ladder is the
    // remaining line of defence, which is why the submit paths bound the output
    // edge before any of this runs.
    return 128;
}

}  // namespace foxburrow
