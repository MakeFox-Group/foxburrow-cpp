#pragma once

// Real-ESRGAN RRDBNet — exact architecture from BasicSR's
// `basicsr.archs.rrdbnet_arch.RRDBNet`. Two configs supported:
//
//   scale=4 : num_in_ch=3,  no pixel-unshuffle. RealESRGAN_x4plus etc.
//   scale=2 : num_in_ch=12, pixel-unshuffle(2) at the input. RealESRGAN_x2plus.
//
// The body always does a 4× spatial upsample (two `interpolate(scale=2)` +
// conv stages). scale=2 models compensate with a 2× pixel-unshuffle at the
// input so the net effect is 2×.
//
// Host preparation converts once into the retained inference representation.

#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/tile_starts.hpp"

#include <torch/torch.h>

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>

namespace foxburrow {

// 5-conv residual dense block (the building block of RRDB).
struct ResidualDenseBlockImpl : torch::nn::Module {
    ResidualDenseBlockImpl(int num_feat = 64, int num_grow_ch = 32);
    torch::Tensor forward(const torch::Tensor& x);
    foxburrow::nn::Conv2d conv1{nullptr}, conv2{nullptr}, conv3{nullptr},
                          conv4{nullptr}, conv5{nullptr};
};
TORCH_MODULE(ResidualDenseBlock);

// 3 RDBs in series + residual + 0.2 scale.
struct RRDBImpl : torch::nn::Module {
    RRDBImpl(int num_feat = 64, int num_grow_ch = 32);
    torch::Tensor forward(const torch::Tensor& x);
    ResidualDenseBlock rdb1{nullptr}, rdb2{nullptr}, rdb3{nullptr};
};
TORCH_MODULE(RRDB);

struct RRDBNetImpl : torch::nn::Module {
    // scale ∈ {2, 4}.
    RRDBNetImpl(int scale, int num_in_ch = 3, int num_out_ch = 3,
                int num_feat = 64, int num_block = 23, int num_grow_ch = 32);

    // x: [B, 3, H, W] in [0, 1]. Returns [B, 3, scale*H, scale*W].
    torch::Tensor forward(const torch::Tensor& x);

    int scale_;
    int num_feat_;   // internal channel width (conv_first out-channels)
    // Retained so the architecture can be REBUILT without re-reading the .pth.
    // The host master (plan §2) holds post-math weights only; phase B needs the
    // shape to pour them into, and num_grow_ch is the one ctor argument that
    // cannot be recovered from a built net (scale_/num_feat_ are members and
    // num_block is body->size()). Defaulting it to 32 "because that is what
    // RealESRGAN x2/x4plus use" would silently mis-build any other architecture.
    int num_grow_ch_;
    foxburrow::nn::Conv2d conv_first{nullptr};
    torch::nn::Sequential body{nullptr};
    foxburrow::nn::Conv2d conv_body{nullptr};
    foxburrow::nn::Conv2d conv_up1{nullptr}, conv_up2{nullptr};
    foxburrow::nn::Conv2d conv_hr{nullptr};
    foxburrow::nn::Conv2d conv_last{nullptr};
};
TORCH_MODULE(RRDBNet);

// Build the architecture from tensor geometry and bind the supplied immutable
// storage without cloning. Metadata dictionaries produce a metadata-only model.
RRDBNet build_rrdbnet_from_state_dict(
    const std::unordered_map<std::string, torch::Tensor>& state,
    const std::string& label);

// Tile-based forward — runs the net on overlapping `tile_size`-input-pixel
// tiles to bound activation memory. tile_pad is the overlap on each edge that
// gets cropped off the output (after multiplying by scale).
//
// `tile_batch` > 1 packs multiple uniform-sized tiles into a single
// `net->forward()` so the small per-tile launch overhead amortizes. We pad
// the input image with `reflect` so that EVERY tile becomes
// (tile_size + 2*tile_pad)² — that way every batched forward sees the same
// input shape and we can `torch::cat` safely along dim=0.
//
// `channels_last` runs the convolution stack in NHWC, which lets cuDNN pick
// Tensor-Core kernels on Ampere/Ada at fp16. Callers should also have
// converted the net's params to channels_last (UpscalerCache does this).
//
// The net's dtype determines the compute dtype — we cast the input to match,
// run the forward, then cast the output back to the input's dtype so callers
// never see a dtype change.
struct RrdbnetTiledOptions {
    int tile_size     = 256;
    int tile_pad      = 10;
    int tile_batch    = 1;          // tiles per net->forward()
    bool channels_last = false;
};

// The tile grid of a tiled RRDB forward: one rule for the forward and its plan (the plan replays the forward).
// The image tiles only when it is larger than a tile on some axis; an axis no larger than a tile plus the
// overlap margin is then one tile the size of the image (never padded past its content, and the reflect pad
// stays inside it). An axis's tiles are a TileAxis over the reflect-padded axis: count * core + 2 * margin
// long, each tile core + 2 * margin, stride core (so the last tile's start, extent - tile, is (count - 1) *
// core: every tile at its own core's start).
struct RrdbTileAxis {
    plan::Dim core;        // a tile's core along the axis
    plan::Dim margin{0};   // the reflected overlap on each side (below the axis's size)
    TileAxis tiles;
};
struct RrdbTileGrid { bool tiled = false; RrdbTileAxis y, x; };
RrdbTileGrid rrdb_tile_grid(const plan::Dim& height, const plan::Dim& width, int tile, int tile_pad);

torch::Tensor rrdbnet_tiled_forward(RRDBNet& net,
                                    const torch::Tensor& img,
                                    const RrdbnetTiledOptions& opts);

// Back-compat overload — keeps the old call sites working.
inline torch::Tensor rrdbnet_tiled_forward(RRDBNet& net,
                                           const torch::Tensor& img,
                                           int tile_size = 256,
                                           int tile_pad = 10)
{
    RrdbnetTiledOptions o; o.tile_size = tile_size; o.tile_pad = tile_pad;
    return rrdbnet_tiled_forward(net, img, o);
}

}  // namespace foxburrow
