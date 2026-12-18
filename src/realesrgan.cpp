#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/realesrgan.hpp"
#include "foxburrow/plan_access.hpp"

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
    const auto b = fb::dim(x, 0), c = fb::dim(x, 1);
    const auto out_h = plan::floordiv(fb::dim(x, 2), plan::Dim(scale));
    const auto out_w = plan::floordiv(fb::dim(x, 3), plan::Dim(scale));
    auto y = fb::view(x, {b, c, out_h, scale, out_w, scale});
    return fb::view(y.permute({0, 1, 3, 5, 2, 4}).contiguous(), {b, c * (scale * scale), out_h, out_w});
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
    const auto H0 = fb::dim(x_in, 2), W0 = fb::dim(x_in, 3);
    const plan::Dim u(unshuffle);
    const auto padH = unshuffle > 1 ? plan::mod(u - plan::mod(H0, u), u) : plan::Dim(0);
    const auto padW = unshuffle > 1 ? plan::mod(u - plan::mod(W0, u), u) : plan::Dim(0);
    // (guards on the sides' residues: a template's sizes keep them, PlanRequest::size's modulus)
    const bool pad = unshuffle > 1 && (padH > 0 || padW > 0);
    torch::Tensor x = x_in;
    if (pad) x = fb::pad(x, {0, padW, 0, padH}, "replicate");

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
    const auto twice = [](const torch::Tensor& t) {
        return fb::interpolate(t, {fb::dim(t, 2) * 2, fb::dim(t, 3) * 2}, "nearest");
    };
    feat = twice(feat);
    feat = conv_up1->forward(feat);
    at::leaky_relu_(feat, 0.2);
    feat = twice(feat);
    feat = conv_up2->forward(feat);
    at::leaky_relu_(feat, 0.2);
    feat = conv_hr->forward(feat);
    at::leaky_relu_(feat, 0.2);
    auto out = conv_last->forward(feat);
    // Crop the upscaled padding margin so the result is exactly the original
    // dims × net_scale (no-op when the input was already aligned).
    if (pad) out = fb::narrow(fb::narrow(out, 2, 0, H0 * net_scale), 3, 0, W0 * net_scale).contiguous();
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
    const auto first = fb::weight_sizes(it->second);
    if (first.size() != 4)
        throw std::runtime_error("rrdbnet: conv_first.weight must have rank four");
    const int64_t in_ch = first[1];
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
    const int num_feat = static_cast<int>(first[0]);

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
    const auto growth_sizes = growth == sd.end() ? std::vector<int64_t>{} : fb::weight_sizes(growth->second);
    if (growth_sizes.size() != 4)
        throw std::runtime_error("RRDB source has no growth-channel geometry");
    const auto num_grow_ch = static_cast<int>(growth_sizes[0]);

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
        if (fb::weight_sizes(sit->second) != fb::weight_sizes(kv.value())) {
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

RrdbTileGrid rrdb_tile_grid(const plan::Dim& height, const plan::Dim& width, int tile, int tile_pad) {
    RrdbTileGrid grid;
    // (both sides compared: a short-circuit would record a different guard set for the same structure)
    if (tile > 0) {
        grid.tall = height > tile;
        grid.wide = width > tile;
        grid.tiled = grid.tall || grid.wide;
    }
    const auto axis = [&](const plan::Dim& size) {
        RrdbTileAxis a;
        if (!grid.tiled || size <= std::int64_t(tile) + tile_pad) {
            // one tile the size of the axis, its margin clamped below the axis (reflect requires pad < dim)
            a.core = size;
            if (grid.tiled) {
                a.margin = plan::min(plan::Dim(tile_pad), size - 1);
                // (which side of the min: the extent's residue, and so the net's pad guards, follow it)
                a.full_margin = size.traced_value() - 1 >= tile_pad;
            }
            a.tiles.extent = size + a.margin * 2;
            a.tiles.single = true;
            a.tiles.count = plan::Dim(1);
            return a;
        }
        // (the axis exceeds a tile plus the margin: its margin is the whole pad, below the axis)
        a.core = plan::Dim(tile);
        a.margin = plan::Dim(tile_pad);
        a.full_margin = true;
        a.tiles.count = plan::ceildiv(size, plan::Dim(tile));
        a.tiles.tile = std::int64_t(tile) + 2 * std::int64_t(tile_pad);
        a.tiles.stride = tile;
        a.tiles.single = false;
        a.tiles.extent = a.tiles.count * tile + 2 * std::int64_t(tile_pad);
        return a;
    };
    grid.y = axis(height);
    grid.x = axis(width);
    return grid;
}

// The forward, a plan's replay too (upscaler_resource_plans): the tile groups are one plan_tile_groups repeat.
torch::Tensor rrdbnet_tiled_forward(RRDBNet& net,
                                    const torch::Tensor& img,
                                    const RrdbnetTiledOptions& opts)
{
    if (fb::rank(img) != 4) throw std::invalid_argument("rrdbnet_tiled_forward: img must be [B,C,H,W]");
    const int scale = net->scale_;
    const auto B = fb::dim(img, 0), C = fb::dim(img, 1), H = fb::dim(img, 2), W = fb::dim(img, 3);
    const int tile_batch = std::max(1, opts.tile_batch);
    const auto compute_dtype = net_dtype(net);
    const auto caller_dtype  = img.scalar_type();
    const auto mem_format    = opts.channels_last
        ? at::MemoryFormat::ChannelsLast : at::MemoryFormat::Contiguous;
    const auto to_compute = [&](const torch::Tensor& t) { return t.to(compute_dtype).contiguous(mem_format); };
    torch::NoGradGuard ng;

    // No tiling if tile_size <= 0 or input fits inside a single tile.
    const auto grid = rrdb_tile_grid(H, W, opts.tile_size, opts.tile_pad);
    if (!grid.tiled) {
        fb::count_forwards(plan::Dim(1));
        return net->forward(to_compute(img)).to(caller_dtype);
    }
    const auto& y = grid.y;
    const auto& x = grid.x;
    // Pad so every tile is exactly (core + 2*margin) on each axis — uniform shape lets a group of tiles stack
    // on the batch axis and forward in one shot. left/top = margin; right/bottom = margin + how far the last
    // tile runs past the image.
    auto padded = fb::pad(img, {x.margin, x.tiles.count * x.core - W + x.margin,
                                y.margin, y.tiles.count * y.core - H + y.margin}, "reflect");
    // The upscaled cores land in `canvas`, which IS the result: the output's own size, each core clipped
    // to the picture as it is written (Real-ESRGAN's own tile_process). It is in the net's dtype while the
    // tiles run and converted for the caller once, after the last forward and after the padded input is
    // dropped: an fp16 net under an fp32 caller holds half the canvas beside each forward's working memory,
    // which is where the peak is, and the canvas with its fp32 copy only at the end. (A net wider than its
    // caller would hold the larger canvas during the forwards; the nets served are fp16.) There
    // is no padded canvas cropped at the end: that crop was the whole canvas exactly when the tile divided
    // both sides, so `.contiguous()` copied or did not by the picture's size, a decision LibTorch takes
    // before any operator runs and a plan could not see (glucose 2026-12-18 08:21: the rrdb template
    // discarded at 1632x1280; to-do plan 2.2c). The program is now the same at every size, and the end of
    // the forward holds the canvas and the caller's copy where the padded canvas, its crop and the copy were.
    auto canvas = fb::empty({B, C, H * scale, W * scale}, img.options().dtype(compute_dtype));
    const auto tile_h = y.tiles.length(), tile_w = x.tiles.length();
    // (a core's extent in the output: the tile's, but the last tile's runs only to the picture's edge)
    const auto core_extent = [&](const RrdbTileAxis& axis, const fb::TileStep& step, const plan::Dim& side) {
        return (step.last ? side - (axis.tiles.count - 1) * axis.core : axis.core) * scale;
    };
    fb::count_forwards(plan::ceildiv(y.tiles.count * x.tiles.count, plan::Dim(tile_batch)));
    fb::plan_tile_groups("rrdb_tile_groups", y.tiles, x.tiles, tile_batch,
                         [&](const plan::Dim& length, const std::vector<fb::TileCell>& cells) {
        // The group's tiles side by side on the batch axis: [B*K, C, tile_h, tile_w] (the net is fully
        // convolutional, so the batch axis is free).
        auto group = fb::empty({B * length, C, tile_h, tile_w}, img.options());
        for (std::size_t k = 0; k < cells.size(); ++k)
            fb::narrow(group, 0, B * static_cast<std::int64_t>(k), B)
                .copy_(fb::narrow(fb::narrow(padded, 2, cells[k].y.start, tile_h), 3, cells[k].x.start, tile_w));
        // (the caller-dtype group freed before the forward, as the cat temporary it replaced was)
        auto stacked = to_compute(group);
        group = torch::Tensor();
        const auto out = net->forward(stacked);
        stacked = torch::Tensor();   // (read by nothing after the forward)
        // Each tile's core (its margin stripped) into the canvas at its core's place (a channels-last
        // output is laid into the canvas's plain order as it is copied).
        for (std::size_t k = 0; k < cells.size(); ++k) {
            const auto core_h = core_extent(y, cells[k].y, H), core_w = core_extent(x, cells[k].x, W);
            const auto piece = fb::narrow(fb::narrow(fb::narrow(out, 0, B * static_cast<std::int64_t>(k), B),
                                                     2, y.margin * scale, core_h), 3, x.margin * scale, core_w);
            fb::narrow(fb::narrow(canvas, 2, cells[k].y.start * scale, core_h), 3, cells[k].x.start * scale,
                       core_w).copy_(piece);
        }
    });
    padded = torch::Tensor();   // (read by nothing after the last group)
    return canvas.to(caller_dtype);
}

}  // namespace foxburrow
