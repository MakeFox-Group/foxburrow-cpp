#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace foxburrow {

// Per-axis tile starts, the one tiling rule of every tiled decode (the SDXL-class decode and
// encode cores in tiled_vae.cpp, and the H3 video VAE's spatial tiles). Every tile is exactly
// `tile` long: the stride is `max(min_stride, tile - overlap)`, and the last start is moved back
// to `extent - tile` so the last tile ends on the edge (its seam overlaps more than `overlap`).
// A tile that covers the extent gives the single start 0 (the caller clamps that tile's length).
// `min_stride` is one latent cell in the caller's units, which keeps every start on the lattice
// when `extent`, `tile` and `overlap` are on it.
inline std::vector<std::int64_t> tile_starts(std::int64_t extent, std::int64_t tile,
                                             std::int64_t overlap, std::int64_t min_stride) {
    std::vector<std::int64_t> starts;
    // (at least 1: a stride of 0 would never reach the edge)
    const std::int64_t stride = std::max<std::int64_t>({1, min_stride, tile - overlap});
    for (std::int64_t s = 0; s < extent; s += stride) {
        if (s + tile >= extent) {
            starts.push_back(std::max<std::int64_t>(0, extent - tile));
            break;
        }
        starts.push_back(s);
    }
    if (starts.size() >= 2 && starts[starts.size() - 1] == starts[starts.size() - 2]) starts.pop_back();
    return starts;
}

}  // namespace foxburrow
