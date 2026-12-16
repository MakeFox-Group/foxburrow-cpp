#include "foxburrow/tiled_vae.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/tile_starts.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace foxburrow {

namespace {

// Build a 1-D feather mask of length `n` with `overlap` units fading in/out on
// each side. Returns a [n] float tensor on `device`.
//
// Each tile has full weight in the center and drops to ~0 at the edges along a
// RAISED COSINE, 0.5 - 0.5 cos(pi t). A linear ramp (the forge/A1111 blend this
// replaced, 2026-12-15) has a slope that jumps where it starts and stops, and
// any tone difference between two tiles shows there as a line at both edges of
// the overlap; the cosine's slope is zero at both ends. The interior of a tile
// (away from any edge) is 1.0.
//
// Only a side with a neighbouring tile fades (`fade_start`, `fade_end`): a side
// on the picture's border keeps full weight. The cosine starts near (pi/o)^2/4,
// so two fading sides meeting in a picture corner, where no other tile adds
// weight, would fall under the divide's clamp and grey the corner.
torch::Tensor make_feather_1d(const plan::Dim& n, std::int64_t overlap, torch::Device device,
                              bool fade_start = true, bool fade_end = true) {
    const auto options = torch::TensorOptions().dtype(torch::kFloat32).device(device);
    auto mask = fb::ones({n}, options);
    if (overlap <= 0 || (!fade_start && !fade_end)) return mask;
    // (a side that fades has a neighbour: the axis has seams, so its tile length is a constant)
    const auto length = n.value();
    const auto o = std::min<std::int64_t>(overlap, length / 2);
    auto t = torch::linspace(0.0f, 1.0f, o + 1, options).slice(0, 1, o + 1);  // [o], excludes 0
    auto ramp = t.mul(std::numbers::pi).cos_().mul_(-0.5f).add_(0.5f);
    if (fade_start) mask.slice(0, 0, o) = ramp;
    if (fade_end) mask.slice(0, length - o, length) = ramp.flip({0});
    return mask;
}

// An axis's four masks (a neighbour before / after), indexed by a tile's step. An axis of one tile has no
// neighbour: its one mask is all ones, whatever the extent.
struct AxisFeathers {
    torch::Tensor masks[2][2];
    AxisFeathers(const TileAxis& axis, const plan::Dim& n, std::int64_t overlap, torch::Device device) {
        for (int start = 0; start < 2; ++start)
            for (int end = 0; end < 2; ++end)
                if (!axis.single || (!start && !end))
                    masks[start][end] = make_feather_1d(n, overlap, device, start, end);
    }
    const torch::Tensor& at(const fb::TileStep& step) const { return masks[!step.first][!step.last]; }
};

// ONE tiled pass of a VAE half, the decode's and the encode's: the input cut into tiles along its last two axes
// (`ys`, `xs`, in input units), each group of `batch` tiles run through `fn` as one batch, every output tile
// added into an fp32 canvas under its cosine feathers (`overlap` input units wide), then divided by the summed
// weights. Output sizes are the input's times `up` over `down` (decode 8/1, encode 1/8). The groups are a
// plan_tile_groups repeat, so a plan traces it once for every size.
template <typename Fn>
torch::Tensor tiled_pass(const torch::Tensor& in, const TileAxis& ys, const TileAxis& xs, std::int64_t overlap,
                         std::int64_t up, std::int64_t down, std::int64_t out_channels, int batch, Fn&& fn) {
    const auto scale = [&](const plan::Dim& d) { return plan::floordiv(d * up, plan::Dim(down)); };
    const auto B = fb::dim(in, 0);
    const auto device = in.device();
    const auto fp32 = torch::TensorOptions().dtype(torch::kFloat32).device(device);
    auto accum   = fb::zeros({B, out_channels, scale(ys.extent), scale(xs.extent)}, fp32);
    auto weights = fb::zeros({1, 1, scale(ys.extent), scale(xs.extent)}, fp32);
    const auto out_h = scale(ys.length()), out_w = scale(xs.length());
    const AxisFeathers feather_h(ys, out_h, overlap * up / down, device);
    const AxisFeathers feather_w(xs, out_w, overlap * up / down, device);
    fb::count_forwards(plan::ceildiv(ys.count * xs.count, plan::Dim(batch)));
    fb::plan_tile_groups("vae_tile_groups", ys, xs, batch,
                         [&](const plan::Dim& length, const std::vector<fb::TileCell>& cells) {
        // The group's tiles side by side on the batch axis: [B*K, C, tile_h, tile_w].
        auto group = fb::empty({B * length, fb::dim(in, 1), ys.length(), xs.length()}, in.options());
        for (std::size_t k = 0; k < cells.size(); ++k)
            fb::narrow(group, 0, B * static_cast<std::int64_t>(k), B)
                .copy_(fb::narrow(fb::narrow(in, 2, cells[k].y.start, ys.length()), 3, cells[k].x.start,
                                  xs.length()));
        const auto out = fn(group);
        fb::plan_repeat("vae_tile_blend", length, [&](std::int64_t k) {
            const auto& cell = cells[static_cast<std::size_t>(k)];
            const auto tile = fb::narrow(out, 0, B * k, B);
            const auto feather = (feather_h.at(cell.y).unsqueeze(1) * feather_w.at(cell.x).unsqueeze(0))
                                     .unsqueeze(0).unsqueeze(0);
            const auto oy = scale(cell.y.start), ox = scale(cell.x.start);
            fb::narrow(fb::narrow(accum, 2, oy, out_h), 3, ox, out_w) += tile * feather;
            fb::narrow(fb::narrow(weights, 2, oy, out_h), 3, ox, out_w) += feather;
        });
    });
    // IN PLACE: `accum / weights.clamp_min(1e-6f)` would hold four full-output buffers at once (accum,
    // weights, the clamp's temporary, the quotient); this holds two. `weights` is [1,1,H,W] and broadcasts
    // against accum's [B,C,H,W] (div_ broadcasts the other operand, so accum keeps its shape).
    return accum.div_(weights.clamp_min_(1e-6f));
}

template <typename DecodeFn>
torch::Tensor tiled_vae_decode_impl(const torch::Tensor& z,
                                    int tile_size, int overlap,
                                    DecodeFn&& decode_fn,
                                    torch::Device vae_device,
                                    int tile_batch,
                                    c10::ScalarType vae_dtype = c10::kFloat)
{
    if (fb::rank(z) != 4) throw std::invalid_argument("tiled_vae_decode: z must be 4-D [B,C,H,W]");
    if (tile_batch < 1) tile_batch = 1;

    // Match the VAE's parameter dtype so the conv inputs line up (the VAE
    // can be fp32, fp16-fix, or bf16). The accumulator stays fp32 for blend
    // precision regardless.
    auto z_in = z.to(vae_dtype);
    if (z_in.device() != vae_device) z_in = z_in.to(vae_device);
    const auto Hl = fb::dim(z_in, 2), Wl = fb::dim(z_in, 3);

    // Tiles are NOT required to be square: an axis no longer than the tile is one full-extent tile (a
    // 60-wide / 104-tall latent with tile 96 is 60x96 tiles), so each feather matches its decoded tile.
    const std::int64_t tile = tile_size <= 0 ? std::numeric_limits<int>::max() : tile_size;
    const bool single_h = Hl <= tile, single_w = Wl <= tile;
    if (single_h && single_w) {   // one tile covers the latent: no tiling
        fb::count_forwards(plan::Dim(1));
        return decode_fn(z_in);
    }
    // Overlap can't reach or exceed the SMALLER tile axis, else stride <= 0.
    std::int64_t lap = std::max(0, overlap);
    const auto min_tile_axis = plan::min(single_h ? Hl : plan::Dim(tile), single_w ? Wl : plan::Dim(tile));
    if (min_tile_axis <= lap) lap = plan::floordiv(min_tile_axis, plan::Dim(4)).value();
    // (latent lattice: a one-latent-unit stride floor)
    return tiled_pass(z_in, tile_axis(Hl, tile, lap, 1), tile_axis(Wl, tile, lap, 1), lap, 8, 1, 3, tile_batch,
                      decode_fn);
}

}  // namespace

torch::Tensor tiled_vae_decode(AutoencoderKL& vae, const torch::Tensor& z,
                               int tile_size, int overlap, int tile_batch) {
    auto params = vae->parameters();   // keep the vector alive
    auto dev = vae->stream_host ? vae->execution_device : params.front().device();
    auto dt  = params.front().scalar_type();
    return tiled_vae_decode_impl(
        z, tile_size, overlap,
        [&](const torch::Tensor& t) { return vae->decode(t); },
        dev, tile_batch, dt);
}

torch::Tensor tiled_vae_decode(FluxAutoencoderKL& vae, const torch::Tensor& z,
                               int tile_size, int overlap, int tile_batch) {
    auto params = vae->parameters();   // keep the vector alive
    auto dev = params.front().device();
    auto dt  = params.front().scalar_type();   // use the VAE's REAL dtype, not a
                                               // hardcoded kFloat. The Z-Image/Flux
                                               // VAE loads fp32 today (zimage_vae_cache
                                               // .get(..., c10::kFloat, ...)), so dt ==
                                               // kFloat here and the result is
                                               // byte-identical; this just stops the
                                               // tiled path silently forcing fp32 if the
                                               // VAE is ever loaded at another dtype.
    return tiled_vae_decode_impl(
        z, tile_size, overlap,
        [&](const torch::Tensor& t) { return vae->decode(t); },
        dev, tile_batch, dt);
}

torch::Tensor tiled_vae_decode(QwenImageVAE& vae, const torch::Tensor& z,
                               int tile_size, int overlap, int tile_batch) {
    auto params = vae->parameters();   // keep the vector alive
    auto dev = vae->stream_host ? vae->execution_device : params.front().device();
    auto dt  = params.front().scalar_type();   // Wan/Qwen VAE loads fp32
    return tiled_vae_decode_impl(
        z, tile_size, overlap,
        [&](const torch::Tensor& t) { return vae->decode(t); },
        dev, tile_batch, dt);
}

torch::Tensor tiled_vae_decode(Flux2VAE& vae, const torch::Tensor& z32,
                               int tile_size, int overlap, int tile_batch) {
    auto params = vae->parameters();   // keep the vector alive
    auto dev = params.front().device();
    auto dt  = params.front().scalar_type();
    return tiled_vae_decode_impl(
        z32, tile_size, overlap,
        // Streamed (Flux2VAEDecoderImpl::forward_streamed): the untiled decoder's
        // result with a fraction of its memory, so a whole picture fits as one
        // "tile" far more often, and a real tile is no worse than before.
        [&](const torch::Tensor& t) { return vae->decoder->forward_streamed(vae->post_quant_conv->forward(t)); },
        dev, tile_batch, dt);
}

// ── generic tiled encode-mean core (shared by AutoencoderKL 4-ch + Wan/Qwen 16-ch) ──
namespace {
int latent_extent_to_pixels(int extent) {
    if (extent > std::numeric_limits<int>::max() / 8)
        throw std::invalid_argument("VAE tile_size/tile_overlap out of range");
    return extent * 8;
}

template <typename EncodeFn>
torch::Tensor tiled_vae_encode_mean_impl(const torch::Tensor& img, int tile_size, int overlap,
                                         EncodeFn&& encode_fn, torch::Device dev,
                                         c10::ScalarType vae_dtype, int tile_batch,
                                         int latent_channels)
{
    if (fb::rank(img) != 4) throw std::invalid_argument("tiled_vae_encode_mean: img must be 4-D");
    if (tile_batch < 1) tile_batch = 1;
    auto x = img.to(vae_dtype);        // match the VAE's compute dtype
    if (x.device() != dev) x = x.to(dev);
    const auto Hi = fb::dim(x, 2), Wi = fb::dim(x, 3);
    if (plan::mod(Hi, plan::Dim(8)) != 0 || plan::mod(Wi, plan::Dim(8)) != 0)
        throw std::invalid_argument("tiled_vae_encode_mean: image dims must be multiples of 8");

    // tile_size / overlap arrive in LATENT units, the SAME contract as tiled_vae_decode (the VAE tile selector
    // emits a latent edge: 64 means a 512 px tile). This function once read them as pixels, which shattered a
    // 1024^2 encode into micro-tiles (the inpaint square-grid artifact). Compare against the latent extent,
    // then slice in pixels.
    if (tile_size <= 0 || (plan::floordiv(Hi, plan::Dim(8)) <= tile_size &&
                           plan::floordiv(Wi, plan::Dim(8)) <= tile_size)) {   // one tile: a single encode
        fb::count_forwards(plan::Dim(1));
        return encode_fn(x);
    }
    // Latent -> pixels, floored at 8 latent (64 px), the decode path's smallest tile.
    const std::int64_t tile = latent_extent_to_pixels(std::max(8, tile_size));
    std::int64_t lap = latent_extent_to_pixels(std::max(0, overlap));
    // A short axis is one full-extent tile; the feather follows each axis's tile.
    const bool single_h = Hi <= tile, single_w = Wi <= tile;
    const auto min_tile_axis = plan::min(single_h ? Hi : plan::Dim(tile), single_w ? Wi : plan::Dim(tile));
    // Degenerate overlap -> back off to ~1/4 of the tile, SNAPPED to a multiple of 8: this core scatters on the
    // /8 latent lattice, and a raw /4 (24/4 = 6) would misalign the pixel tile starts against it.
    if (min_tile_axis <= lap) lap = (plan::floordiv(min_tile_axis, plan::Dim(32)) * 8).value();
    // (pixels: the stride floor is 8, one latent unit)
    return tiled_pass(x, tile_axis(Hi, tile, lap, 8), tile_axis(Wi, tile, lap, 8), lap, 1, 8, latent_channels,
                      tile_batch, encode_fn);
}
}  // namespace

torch::Tensor tiled_vae_encode_mean(AutoencoderKL& vae, const torch::Tensor& img,
                                    int tile_size, int overlap, int tile_batch)
{
    auto params = vae->parameters();   // keep alive; avoid dangling iterator
    auto dev = vae->stream_host ? vae->execution_device : params.front().device();
    auto dt  = params.front().scalar_type();
    return tiled_vae_encode_mean_impl(
        img, tile_size, overlap,
        [&](const torch::Tensor& t) { return vae->encode_mean(t); },
        dev, dt, tile_batch, /*latent_channels=*/4);
}

torch::Tensor tiled_vae_encode_mean(QwenImageVAE& vae, const torch::Tensor& img,
                                    int tile_size, int overlap, int tile_batch)
{
    auto params = vae->parameters();   // keep alive
    auto dev = vae->stream_host ? vae->execution_device : params.front().device();
    auto dt  = params.front().scalar_type();   // Wan/Qwen VAE loads fp32
    return tiled_vae_encode_mean_impl(
        img, tile_size, overlap,
        [&](const torch::Tensor& t) { return vae->encode(t); },
        dev, dt, tile_batch, /*latent_channels=*/16);
}

torch::Tensor tiled_vae_encode_mean(Flux2VAE& vae, const torch::Tensor& img,
                                    int tile_size, int overlap, int tile_batch)
{
    auto params = vae->parameters();   // keep alive
    auto dev = params.front().device();
    auto dt  = params.front().scalar_type();
    return tiled_vae_encode_mean_impl(
        img, tile_size, overlap,
        [&](const torch::Tensor& t) {
            // Streamed, as the decode above.
            return vae->quant_conv->forward(vae->encoder->forward_streamed(t)).chunk(2, /*dim=*/1)[0];
        },
        dev, dt, tile_batch, /*latent_channels=*/32);
}

}  // namespace foxburrow
