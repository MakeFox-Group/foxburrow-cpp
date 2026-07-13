#include "foxburrow/tiled_vae.hpp"

#include <spdlog/spdlog.h>

#include <ATen/cuda/MemPool.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>

namespace foxburrow {

namespace {

// Build a 1-D linear feather mask of length `n` with `overlap` latent units
// fading in/out on each side. Returns a [n] float tensor on `device`.
//
// Each tile has full weight in the center and linearly drops to ~0 at the
// edges (matching forge/A1111-style alpha blending). The interior of a tile
// (away from any edge) is 1.0.
torch::Tensor make_feather_1d(int n, int overlap, torch::Device device) {
    auto mask = torch::ones({n}, torch::TensorOptions().dtype(torch::kFloat32).device(device));
    if (overlap <= 0) return mask;
    const int o = std::min(overlap, n / 2);
    auto ramp = torch::linspace(0.0f, 1.0f, o + 1,
                                torch::TensorOptions().dtype(torch::kFloat32).device(device))
                    .slice(0, 1, o + 1);  // [o], excludes 0
    mask.slice(0, 0, o) = ramp;
    mask.slice(0, n - o, n) = ramp.flip({0});
    return mask;
}

// RAII: for the scope, route THIS thread's CUDA allocations into a TRANSIENT,
// no-split private MemPool on `device`; on exit stop routing and hand every
// segment the pool reserved back to the driver in one shot (emptyCache(id)).
// Plain cudaMalloc backing (allocator=nullptr) — NOT the VMM/expandable path —
// so the pinned-host → device weight-load copies are untouched. Thread-id filter
// (same as tagger_cache.cpp's ScopedTaggerPool): the tiled VAE runs synchronously
// on the runner thread and shares the device default stream, so a stream filter
// would wrongly capture unrelated allocations.
//
// WHY this fixes the enhance/hires "OOM on a roomy card": the tiled VAE carves
// ~1.5 GiB tile activations that, in the SHARED pool, interleave with the hundreds
// of small allocations from resident weights + other stages. A small alloc splits a
// freed 1.5 GiB block, so the next tile can no longer find a whole 1.5 GiB block and
// faults with GBs "free" but fragmented. Routing the tile loop's allocations into a
// private pool makes that interleaving physically impossible; with no_split the
// uniform tiles reuse whole segments, and the entire pool is returned at scope exit.
//
// TRANSIENT (created + emptyCache'd every call) — unlike the tagger's RETAINED pool
// it leaves NO residual private segment at rest, so the defrag §2 invariant (the
// tagger is the ONLY retained private pool) and the default-pool ({0,0}) fragmentation
// detector are both untouched. use_on_oom=false keeps the isolation clean: a genuine
// driver-OOM stays a normal c10::OutOfMemoryError that the retriable-stage backstop
// catches (hard-teardown frees the global pool, retry re-cudaMalloc's the tile).
struct ScopedEncodePool {
    c10::cuda::OptionalCUDAGuard guard_;         // dtor runs LAST: dev stays current
    c10::DeviceIndex dev_{};                     //   while pool_ (below) releases
    std::optional<at::cuda::MemPool> pool_;
    c10::cuda::MempoolId_t id_{};
    bool active_ = false;

    explicit ScopedEncodePool(torch::Device device) {
        if (!device.is_cuda()) return;
        dev_ = static_cast<c10::DeviceIndex>(device.index());
        guard_.set_index(dev_);                  // MemPool ctor pools on the CURRENT device
        pool_.emplace(/*allocator=*/nullptr, /*is_user_created=*/true,
                      /*use_on_oom=*/false, /*no_split=*/true);
        id_ = pool_->id();
        const auto tid = std::this_thread::get_id();
        c10::cuda::CUDACachingAllocator::beginAllocateToPool(
            dev_, id_, [tid](cudaStream_t) { return std::this_thread::get_id() == tid; });
        active_ = true;
    }
    ~ScopedEncodePool() {
        if (!active_) return;
        c10::cuda::CUDACachingAllocator::endAllocateToPool(dev_, id_);
        // Every loop local has been freed back into the pool, so this returns 100%
        // of the pool's segments to the driver — done here (id_ still valid) BEFORE
        // pool_ destructs (member dtor order: active_, id_, pool_, dev_, guard_).
        c10::cuda::CUDACachingAllocator::emptyCache(id_);
    }
    ScopedEncodePool(const ScopedEncodePool&) = delete;
    ScopedEncodePool& operator=(const ScopedEncodePool&) = delete;
};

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
        return decode_fn(z_in);
    }

    if (overlap < 0) overlap = 0;
    // Overlap can't reach or exceed the SMALLER tile axis, else stride ≤ 0.
    const int min_tile_axis = std::min(tile_h, tile_w);
    if (overlap >= min_tile_axis) overlap = min_tile_axis / 4;

    // Per-axis tile starts. Each axis uses its own clamped tile length so a
    // short axis yields a single full-extent tile (no split, no overlap).
    auto compute_starts = [&](int extent, int tile) {
        std::vector<int> starts;
        const int stride = std::max(1, tile - overlap);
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
    };
    auto starts_h = compute_starts(Hl, tile_h);
    auto starts_w = compute_starts(Wl, tile_w);

    const int image_scale = 8;
    const int Hi = Hl * image_scale;
    const int Wi = Wl * image_scale;
    const auto device = z_in.device();

    auto accum   = torch::zeros({B, 3, Hi, Wi}, torch::TensorOptions().dtype(torch::kFloat32).device(device));
    auto weights = torch::zeros({1, 1, Hi, Wi}, torch::TensorOptions().dtype(torch::kFloat32).device(device));

    // Rectangular feather sized to the ACTUAL (tile_h × tile_w) tile. Every
    // emitted tile is exactly this size because compute_starts shifts the
    // last tile back to fit (the start clamps to extent-tile, never past).
    auto feather_h = make_feather_1d(tile_h * image_scale, overlap * image_scale, device);
    auto feather_w = make_feather_1d(tile_w * image_scale, overlap * image_scale, device);
    auto feather_2d = feather_h.unsqueeze(1) * feather_w.unsqueeze(0);
    auto feather_4d = feather_2d.unsqueeze(0).unsqueeze(0);

    // Flatten the 2-D tile grid into a 1-D list so we can chunk it by tile_batch.
    struct TilePos { int sh, sw; };
    std::vector<TilePos> tiles;
    tiles.reserve(starts_h.size() * starts_w.size());
    for (int sh : starts_h)
        for (int sw : starts_w)
            tiles.push_back({sh, sw});

    const int64_t tile_img_h = static_cast<int64_t>(tile_h) * image_scale;
    const int64_t tile_img_w = static_cast<int64_t>(tile_w) * image_scale;
    {
        // Route the tile loop's ~1.5 GiB activations into a transient private pool
        // (see ScopedEncodePool) so they never fragment the shared pool. accum/
        // weights/feathers (above) and the final division (below) stay on the MAIN
        // pool — nothing pool-allocated escapes this scope.
        ScopedEncodePool encode_pool(device);
        for (size_t i = 0; i < tiles.size(); i += static_cast<size_t>(tile_batch)) {
            const size_t end = std::min(tiles.size(), i + static_cast<size_t>(tile_batch));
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
                accum.slice(2, sh_i, sh_i + tile_img_h).slice(3, sw_i, sw_i + tile_img_w)
                     += img_tile * feather_4d;
                weights.slice(2, sh_i, sh_i + tile_img_h).slice(3, sw_i, sw_i + tile_img_w)
                     += feather_4d;
            }
        }
    }
    return accum / weights.clamp_min(1e-6f);
}

}  // namespace

torch::Tensor tiled_vae_decode(AutoencoderKL& vae, const torch::Tensor& z,
                               int tile_size, int overlap, int tile_batch) {
    auto params = vae->parameters();   // keep the vector alive
    auto dev = params.front().device();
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
    auto dev = params.front().device();
    auto dt  = params.front().scalar_type();   // Wan/Qwen VAE loads fp32
    return tiled_vae_decode_impl(
        z, tile_size, overlap,
        [&](const torch::Tensor& t) { return vae->decode(t); },
        dev, tile_batch, dt);
}

// ── generic tiled encode-mean core (shared by AutoencoderKL 4-ch + Wan/Qwen 16-ch) ──
namespace {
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
        return encode_fn(x);
    }

    // Latent → pixels. A latent edge is always a clean multiple of 8 px, so no
    // rounding is needed; floor at 8 latent (64 px) — the smallest sane tile,
    // matching the decode path.
    tile_size = std::max(8, tile_size) * 8;
    overlap   = std::max(0, overlap) * 8;

    // Non-square clamp, in IMAGE pixels (Hi/Wi and tile_size are multiples of 8,
    // so min() stays latent-aligned). A short axis gets a single full-extent
    // tile; the long axis tiles. The feather is built from the actual per-axis
    // tile size so it matches the encoded latent.
    int tile_h = std::min(tile_size, Hi);
    int tile_w = std::min(tile_size, Wi);
    const int min_tile_axis = std::min(tile_h, tile_w);
    if (overlap >= min_tile_axis) overlap = min_tile_axis / 4;

    auto compute_starts = [&](int extent, int tile) {
        std::vector<int> starts;
        const int stride = std::max(8, tile - overlap);
        for (int s = 0; s < extent; s += stride) {
            if (s + tile >= extent) {
                starts.push_back(std::max(0, extent - tile));
                break;
            }
            starts.push_back(s);
        }
        if (starts.size() >= 2 && starts.back() == starts[starts.size() - 2]) {
            starts.pop_back();
        }
        return starts;
    };
    auto starts_h = compute_starts(Hi, tile_h);
    auto starts_w = compute_starts(Wi, tile_w);

    const int Hl = Hi / 8, Wl = Wi / 8;
    auto accum   = torch::zeros({B, latent_channels, Hl, Wl},
                                torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    auto weights = torch::zeros({1, 1, Hl, Wl},
                                torch::TensorOptions().dtype(torch::kFloat32).device(dev));

    auto feather_h = make_feather_1d(tile_h / 8, overlap / 8, dev);
    auto feather_w = make_feather_1d(tile_w / 8, overlap / 8, dev);
    auto feather_2d = feather_h.unsqueeze(1) * feather_w.unsqueeze(0);
    auto feather_4d = feather_2d.unsqueeze(0).unsqueeze(0);

    struct TilePos { int sh, sw; };
    std::vector<TilePos> tiles;
    tiles.reserve(starts_h.size() * starts_w.size());
    for (int sh : starts_h)
        for (int sw : starts_w)
            tiles.push_back({sh, sw});

    const int tile_lat_h = tile_h / 8;
    const int tile_lat_w = tile_w / 8;
    {
        // Route the tile loop's ~1.5 GiB activations into a transient private pool
        // (see ScopedEncodePool) so they never fragment the shared pool. accum/
        // weights/feathers (above) and the final division (below) stay on the MAIN
        // pool — nothing pool-allocated escapes this scope.
        ScopedEncodePool encode_pool(dev);
        for (size_t i = 0; i < tiles.size(); i += static_cast<size_t>(tile_batch)) {
            const size_t end = std::min(tiles.size(), i + static_cast<size_t>(tile_batch));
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
                accum.slice(2, sh_l, sh_l + tile_lat_h).slice(3, sw_l, sw_l + tile_lat_w)
                     += z_tile * feather_4d;
                weights.slice(2, sh_l, sh_l + tile_lat_h).slice(3, sw_l, sw_l + tile_lat_w)
                     += feather_4d;
            }
        }
    }
    return accum / weights.clamp_min(1e-6f);
}
}  // namespace

torch::Tensor tiled_vae_encode_mean(AutoencoderKL& vae, const torch::Tensor& img,
                                    int tile_size, int overlap, int tile_batch)
{
    auto params = vae->parameters();   // keep alive; avoid dangling iterator
    auto dev = params.front().device();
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
    auto dev = params.front().device();
    auto dt  = params.front().scalar_type();   // Wan/Qwen VAE loads fp32
    return tiled_vae_encode_mean_impl(
        img, tile_size, overlap,
        [&](const torch::Tensor& t) { return vae->encode(t); },
        dev, dt, tile_batch, /*latent_channels=*/16);
}

}  // namespace foxburrow
