#include "foxburrow/tiled_vae.hpp"
#include "foxburrow/meta_pool_state.hpp"
#include "foxburrow/meta_operator_plan.hpp"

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
torch::Tensor make_feather_1d(int n, int overlap, torch::Device device,
                              bool fade_start = true, bool fade_end = true) {
    auto mask = torch::ones({n}, torch::TensorOptions().dtype(torch::kFloat32).device(device));
    if (overlap <= 0) return mask;
    const int o = std::min(overlap, n / 2);
    auto t = torch::linspace(0.0f, 1.0f, o + 1,
                             torch::TensorOptions().dtype(torch::kFloat32).device(device))
                 .slice(0, 1, o + 1);  // [o], excludes 0
    auto ramp = t.mul(std::numbers::pi).cos_().mul_(-0.5f).add_(0.5f);
    if (fade_start) mask.slice(0, 0, o) = ramp;
    if (fade_end) mask.slice(0, n - o, n) = ramp.flip({0});
    return mask;
}

// The four 1-D feathers of one axis, by (fades at its start, fades at its end).
struct AxisFeathers {
    torch::Tensor masks[2][2];
    AxisFeathers(int n, int overlap, torch::Device device) {
        for (int start = 0; start < 2; ++start)
            for (int end = 0; end < 2; ++end)
                masks[start][end] = make_feather_1d(n, overlap, device, start, end);
    }
    // For the tile starting at `start` of `extent`, `tile` long: a side fades
    // only where another tile overlaps it.
    const torch::Tensor& at(int start, int tile, int extent) const {
        return masks[start > 0][start + tile < extent];
    }
};

// Per-axis tile starts, shared by the decode and encode cores (which had identical copies
// differing only in the stride floor: decode works on the LATENT lattice so its floor is 1,
// encode slices in PIXELS so its floor is 8 — the same one-latent-unit minimum expressed in
// each core's units). Each axis uses its own clamped tile length, so a short axis yields a
// single full-extent tile (no split, no overlap). The last start is shifted back to fit, so
// every emitted tile is exactly `tile` long — which is what keeps the feather the same shape
// as the tile.
static std::vector<int> compute_tile_starts(int extent, int tile, int overlap, int min_stride) {
    std::vector<int> starts;
    const int stride = std::max(min_stride, tile - overlap);
    for (int s = 0; s < extent; s += stride) {
        if (s + tile >= extent) {
            starts.push_back(std::max(0, extent - tile));
            break;
        }
        starts.push_back(s);
    }
    if (starts.size() >= 2 && starts[starts.size() - 1] == starts[starts.size() - 2]) {
        starts.pop_back();
    }
    return starts;
}

// Generic tiled decode core, parameterized on the VAE decode call.
//   tile_batch > 1: pack multiple tiles into the batch dim and call decode_fn
//   once per group. Trade: VRAM for fewer kernel launches and one weight read
//   per group. The batch dim grows × tile_batch — caller must ensure activation
//   budget can absorb that.
template <typename DecodeFn>
torch::Tensor tiled_vae_decode_impl(const torch::Tensor& z,
                                    int tile_size, int overlap,
                                    DecodeFn&& decode_fn,
                                    torch::Device vae_device,
                                    int tile_batch,
                                    c10::ScalarType vae_dtype = c10::kFloat)
{
    if (z.dim() != 4) throw std::invalid_argument("tiled_vae_decode: z must be 4-D [B,C,H,W]");
    if (tile_batch < 1) tile_batch = 1;

    // Match the VAE's parameter dtype so the conv inputs line up (the VAE
    // can be fp32, fp16-fix, or bf16). The accumulator below stays fp32
    // for blend precision regardless.
    auto z_in = z.to(vae_dtype);
    if (z_in.device() != vae_device) {
        z_in = z_in.to(vae_device);
    }

    const auto B = z_in.size(0);
    const auto Hl = static_cast<int>(z_in.size(2));
    const auto Wl = static_cast<int>(z_in.size(3));

    // Tiles are NOT required to be square. The nominal `tile_size` is the
    // edge the selector picked for cuDNN-tactic efficiency, but we clamp it
    // independently per axis to the latent extent: a 60-wide / 104-tall
    // latent with tile_size=96 becomes a 60×96 (full-width, tiled-height)
    // tile, never a degenerate 96×96 that overruns the 60-wide axis. This
    // is what keeps the per-tile feather the same shape as the decoded
    // tile (the source of the old 480-vs-768 mismatch crash).
    int tile_h = (tile_size <= 0) ? Hl : std::min(tile_size, Hl);
    int tile_w = (tile_size <= 0) ? Wl : std::min(tile_size, Wl);

    // A single tile covering the whole latent ⇒ no tiling needed.
    if (tile_h >= Hl && tile_w >= Wl) {
        if (z_in.is_meta())
            if (auto* planning = MetaOperatorPlanningScope::current())
                planning->plan().forward_count = checked_resource_add(planning->plan().forward_count, 1);
        return decode_fn(z_in);
    }

    if (overlap < 0) overlap = 0;
    // Overlap can't reach or exceed the SMALLER tile axis, else stride ≤ 0.
    const int min_tile_axis = std::min(tile_h, tile_w);
    if (overlap >= min_tile_axis) overlap = min_tile_axis / 4;

    // Per-axis tile starts (latent lattice → one-latent-unit stride floor).
    auto starts_h = compute_tile_starts(Hl, tile_h, overlap, /*min_stride=*/1);
    auto starts_w = compute_tile_starts(Wl, tile_w, overlap, /*min_stride=*/1);

    const int image_scale = 8;
    const int Hi = Hl * image_scale;
    const int Wi = Wl * image_scale;
    const auto device = z_in.device();

    auto accum   = torch::zeros({B, 3, Hi, Wi}, torch::TensorOptions().dtype(torch::kFloat32).device(device));
    auto weights = torch::zeros({1, 1, Hi, Wi}, torch::TensorOptions().dtype(torch::kFloat32).device(device));

    // Rectangular feather sized to the ACTUAL (tile_h × tile_w) tile. Every
    // emitted tile is exactly this size because compute_starts shifts the
    // last tile back to fit (the start clamps to extent-tile, never past).
    const AxisFeathers feather_h(tile_h * image_scale, overlap * image_scale, device);
    const AxisFeathers feather_w(tile_w * image_scale, overlap * image_scale, device);

    // Flatten the 2-D tile grid into a 1-D list so we can chunk it by tile_batch.
    struct TilePos { int sh, sw; };
    std::vector<TilePos> tiles;
    tiles.reserve(starts_h.size() * starts_w.size());
    for (int sh : starts_h)
        for (int sw : starts_w)
            tiles.push_back({sh, sw});

    const int64_t tile_img_h = static_cast<int64_t>(tile_h) * image_scale;
    const int64_t tile_img_w = static_cast<int64_t>(tile_w) * image_scale;
    const bool dev_meta = z_in.is_meta();
    if (dev_meta) {
        if (auto* planning = MetaOperatorPlanningScope::current())
            planning->plan().forward_count = checked_resource_add(planning->plan().forward_count,
                (tiles.size() + tile_batch - 1) / tile_batch);
    }
    for (size_t i = 0; i < tiles.size(); i += static_cast<size_t>(tile_batch)) {
        const size_t end = std::min(tiles.size(), i + static_cast<size_t>(tile_batch));
        auto* planning = MetaOperatorPlanningScope::current();
        const bool replay = planning && dev_meta;
        const auto before_pool = replay ? current_meta_pool_state() : MetaPoolState{};
        const auto before_operations = replay ? planning->plan().compute_operations : 0.0;
        const auto before_calls = replay ? planning->plan().operator_invocations : 0;
        {
            // Gather B*tile_batch slices of the input.
            std::vector<torch::Tensor> z_tiles;
            z_tiles.reserve(end - i);
            for (size_t t = i; t < end; ++t) {
                const int sh = tiles[t].sh, sw = tiles[t].sw;
                z_tiles.push_back(
                    z_in.slice(2, sh, sh + tile_h).slice(3, sw, sw + tile_w));
            }
            // cat on batch dim: [B*K, C, tile_h, tile_w]
            auto z_group = torch::cat(z_tiles, /*dim=*/0).contiguous();
            auto img_group = decode_fn(z_group);   // [B*K, 3, tile_h*8, tile_w*8]

            // Split back and scatter into accum/weights.
            for (size_t t = i; t < end; ++t) {
                const size_t k = t - i;
                auto img_tile = img_group.slice(0, k * B, (k + 1) * B);
                const int sh_i = tiles[t].sh * image_scale;
                const int sw_i = tiles[t].sw * image_scale;
                const auto feather_4d = (feather_h.at(tiles[t].sh, tile_h, Hl).unsqueeze(1)
                    * feather_w.at(tiles[t].sw, tile_w, Wl).unsqueeze(0)).unsqueeze(0).unsqueeze(0);
                accum.slice(2, sh_i, sh_i + tile_img_h).slice(3, sw_i, sw_i + tile_img_w)
                     += img_tile * feather_4d;
                weights.slice(2, sh_i, sh_i + tile_img_h).slice(3, sw_i, sw_i + tile_img_w)
                     += feather_4d;
            }
        }
        if (replay && end - i == static_cast<size_t>(tile_batch) &&
            before_pool == current_meta_pool_state()) {
            // All group-owned tensors have died and the exact free-size
            // multiset is unchanged. Remaining full groups repeat this state.
            const auto remaining = (tiles.size() - end) / static_cast<size_t>(tile_batch);
            auto& plan = planning->plan();
            plan.compute_operations += (plan.compute_operations - before_operations) * remaining;
            plan.operator_invocations += (plan.operator_invocations - before_calls) * remaining;
            i += remaining * static_cast<size_t>(tile_batch);
        }
    }
    // IN PLACE. `accum / weights.clamp_min(1e-6f)` holds FOUR full-output
    // buffers live simultaneously — accum (12 B/px), weights (4), the
    // clamp_min temporary (4) and the freshly allocated quotient (12) — 32
    // B/px. The in-place form holds 16, so this removes 16 B/px of output.
    //
    // WHETHER THIS MOMENT IS THE DECODE'S TRANSIENT HIGH-WATER IS UNMEASURED,
    // and the first version of this comment asserted it was ("at the exact
    // peak"). It depends on geometry and is often false: the in-loop live set
    // is per_tile x tile_batch, and at the shipped Anima coefficient (2048 B
    // per tile pixel) one 768x768 tile is ~1.13 GiB against ~134 MiB for the
    // whole 32 B/px divide at 2048^2 output. The divide only dominates when the
    // output is large AND the tile is small. So: this is a real 16 B/px
    // reduction at one point in the decode; it is NOT established as the fix
    // for the 1250-predicted-vs-2899-observed tile-selector gap, and it should
    // not be cited as one until a committed high-water is captured across a
    // tiled decode beside choice.predicted_peak_bytes.
    //
    // Both operands are function-local, both are already mutated in place by
    // the scatter loop above (so neither is autograd-tracked, or that loop
    // would already throw), and neither is read after this line. `weights` is
    // [1,1,H,W] and broadcasts against accum's [B,3,H,W]: div_ broadcasts the
    // OTHER operand, which does not change accum's shape, so this is a legal
    // in-place op rather than the shape-changing kind torch rejects.
    return accum.div_(weights.clamp_min_(1e-6f));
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
    if (img.dim() != 4) throw std::invalid_argument("tiled_vae_encode_mean: img must be 4-D");
    if (tile_batch < 1) tile_batch = 1;
    auto x = img.to(vae_dtype);        // match the VAE's compute dtype
    if (x.device() != dev) x = x.to(dev);

    const auto B = x.size(0);
    const auto Hi = static_cast<int>(x.size(2));
    const auto Wi = static_cast<int>(x.size(3));

    if (Hi % 8 || Wi % 8) {
        throw std::invalid_argument("tiled_vae_encode_mean: image dims must be multiples of 8");
    }

    // tile_size / overlap arrive in LATENT units — the SAME contract as
    // tiled_vae_decode (and what the VAE tile selector emits: choice.tile_size
    // is a latent edge, so 64 means a 512 px tile). This function historically
    // misread the value as image PIXELS, so a 64-latent selector pick ran as a
    // 64-PIXEL (8-latent) tile — 8× too small — shattering a 1024²+ encode into
    // hundreds of micro-tiles whose feather couldn't hide the seams. That
    // asymmetry (decode=latent, encode=pixels) was the inpaint square-grid
    // artifact. Compare against the LATENT extent, then convert to pixels for
    // the pixel-space slicing below.

    // No tiling — a tile spanning the whole latent ⇒ single encode.
    if (tile_size <= 0 || (tile_size >= Hi / 8 && tile_size >= Wi / 8)) {
        if (x.is_meta())
            if (auto* planning = MetaOperatorPlanningScope::current())
                planning->plan().forward_count = checked_resource_add(planning->plan().forward_count, 1);
        return encode_fn(x);
    }

    // Latent → pixels. A latent edge is always a clean multiple of 8 px, so no
    // rounding is needed; floor at 8 latent (64 px) — the smallest sane tile,
    // matching the decode path.
    tile_size = latent_extent_to_pixels(std::max(8, tile_size));
    overlap   = latent_extent_to_pixels(std::max(0, overlap));

    // Non-square clamp, in IMAGE pixels (Hi/Wi and tile_size are multiples of 8,
    // so min() stays latent-aligned). A short axis gets a single full-extent
    // tile; the long axis tiles. The feather is built from the actual per-axis
    // tile size so it matches the encoded latent.
    int tile_h = std::min(tile_size, Hi);
    int tile_w = std::min(tile_size, Wi);
    const int min_tile_axis = std::min(tile_h, tile_w);
    // Degenerate overlap → back off to ~1/4 of the tile, but SNAP to a multiple of 8:
    // this encode core scatters on the /8 latent lattice, and a raw /4 (e.g. 24/4=6)
    // would misalign the pixel tile starts against it.
    if (overlap >= min_tile_axis) overlap = (min_tile_axis / 4 / 8) * 8;

    // Per-axis tile starts. This core slices in PIXELS, so the stride floor is 8 — the same
    // one-latent-unit minimum the decode core spells as 1 on its latent lattice.
    auto starts_h = compute_tile_starts(Hi, tile_h, overlap, /*min_stride=*/8);
    auto starts_w = compute_tile_starts(Wi, tile_w, overlap, /*min_stride=*/8);

    const int Hl = Hi / 8, Wl = Wi / 8;
    auto accum   = torch::zeros({B, latent_channels, Hl, Wl},
                                torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    auto weights = torch::zeros({1, 1, Hl, Wl},
                                torch::TensorOptions().dtype(torch::kFloat32).device(dev));

    const AxisFeathers feather_h(tile_h / 8, overlap / 8, dev);
    const AxisFeathers feather_w(tile_w / 8, overlap / 8, dev);

    struct TilePos { int sh, sw; };
    std::vector<TilePos> tiles;
    tiles.reserve(starts_h.size() * starts_w.size());
    for (int sh : starts_h)
        for (int sw : starts_w)
            tiles.push_back({sh, sw});

    const int tile_lat_h = tile_h / 8;
    const int tile_lat_w = tile_w / 8;
    const bool dev_meta = x.is_meta();
    if (dev_meta) {
        if (auto* planning = MetaOperatorPlanningScope::current())
            planning->plan().forward_count = checked_resource_add(planning->plan().forward_count,
                (tiles.size() + tile_batch - 1) / tile_batch);
    }
    for (size_t i = 0; i < tiles.size(); i += static_cast<size_t>(tile_batch)) {
        const size_t end = std::min(tiles.size(), i + static_cast<size_t>(tile_batch));
        auto* planning = MetaOperatorPlanningScope::current();
        const bool replay = planning && dev_meta;
        const auto before_pool = replay ? current_meta_pool_state() : MetaPoolState{};
        const auto before_operations = replay ? planning->plan().compute_operations : 0.0;
        const auto before_calls = replay ? planning->plan().operator_invocations : 0;
        {
            std::vector<torch::Tensor> x_tiles;
            x_tiles.reserve(end - i);
            for (size_t t = i; t < end; ++t) {
                const int sh = tiles[t].sh, sw = tiles[t].sw;
                x_tiles.push_back(
                    x.slice(2, sh, sh + tile_h).slice(3, sw, sw + tile_w));
            }
            auto x_group = torch::cat(x_tiles, /*dim=*/0).contiguous();   // [B*K, 3, tile_h, tile_w]
            auto z_group = encode_fn(x_group);                            // [B*K, C, tile_h/8, tile_w/8]

            for (size_t t = i; t < end; ++t) {
                const size_t k = t - i;
                auto z_tile = z_group.slice(0, k * B, (k + 1) * B);
                const int sh_l = tiles[t].sh / 8;
                const int sw_l = tiles[t].sw / 8;
                const auto feather_4d = (feather_h.at(tiles[t].sh, tile_h, Hi).unsqueeze(1)
                    * feather_w.at(tiles[t].sw, tile_w, Wi).unsqueeze(0)).unsqueeze(0).unsqueeze(0);
                accum.slice(2, sh_l, sh_l + tile_lat_h).slice(3, sw_l, sw_l + tile_lat_w)
                     += z_tile * feather_4d;
                weights.slice(2, sh_l, sh_l + tile_lat_h).slice(3, sw_l, sw_l + tile_lat_w)
                     += feather_4d;
            }
        }
        if (replay && end - i == static_cast<size_t>(tile_batch) &&
            before_pool == current_meta_pool_state()) {
            // All group-owned tensors have died and the exact free-size
            // multiset is unchanged. Remaining full groups repeat this state.
            const auto remaining = (tiles.size() - end) / static_cast<size_t>(tile_batch);
            auto& plan = planning->plan();
            plan.compute_operations += (plan.compute_operations - before_operations) * remaining;
            plan.operator_invocations += (plan.operator_invocations - before_calls) * remaining;
            i += remaining * static_cast<size_t>(tile_batch);
        }
    }
    // In place, same reasoning as the decode core's final divide above: four
    // full-size buffers live at the peak becomes two.
    return accum.div_(weights.clamp_min_(1e-6f));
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
