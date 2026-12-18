#pragma once

#include "foxburrow/plan_dim.hpp"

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

// An axis's tile count as a plan key's structure (1, 2, 3, or 4 for four or more): what a template cannot hold
// as one variant. A tile loop runs count - 1 repeated tiles and the last; under four tiles that repeat is too
// short to fold into a head, a middle and a tail (plan_template.cpp decide: head + tail + 2 passes), so each
// count is its own exact loop, and two nested axes multiply (H3's decode at prod's sizes: 4 x 4 classes, past
// the 8 variants a key holds, plan_cache.hpp kMaxVariants). From four tiles on, one variant serves every count.
inline std::int64_t tile_count_class(std::int64_t extent, std::int64_t tile, std::int64_t overlap,
                                     std::int64_t min_stride) {
    return std::min<std::int64_t>(4, static_cast<std::int64_t>(tile_starts(extent, tile, overlap, min_stride).size()));
}

// The one tile ladder of every tiled VAE and upscaler plan: the powers of two and their halves again (1, 2, 3,
// 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, ...: neighbours at most 1.5x apart). Every tile edge a plan
// offers is a rung, never a size's own number: halved edges are each size's own (76, 38, 19 at a 152 side), so
// every size keyed its own (tile, batch) plans and none was shared (glucose round 32, 2026-12-17: 177 of 224 SDXL
// decode traces were new keys). This is Tiled VAE's own ladder (decoder tiles 64/96/128/192 by card memory;
// ComfyUI's VAEDecodeTiled steps tiles by 32 px).
// The smallest rung at or above v (1 for v <= 1).
inline std::int64_t tile_rung_at_or_above(std::int64_t v) {
    std::int64_t power = 1;
    while (power * 2 <= v) power *= 2;
    if (power >= v) return power;
    return power + power / 2 >= v ? power + power / 2 : power * 2;   // (power >= 2 here: v > 1)
}
// The shrinking fallback: every rung from the largest at most half the longest side (at least two tiles a
// side, three once the tiles overlap) down to the smallest at least `minimum`, largest first; none when no
// rung lies between.
inline std::vector<int> tile_ladder(std::int64_t longest, std::int64_t minimum) {
    std::vector<int> out;
    const std::int64_t half = longest / 2;
    for (std::int64_t rung = tile_rung_at_or_above(std::max<std::int64_t>(1, minimum)); rung <= half;
         rung = tile_rung_at_or_above(rung + 1))
        out.push_back(static_cast<int>(rung));
    std::reverse(out.begin(), out.end());
    return out;
}

// The same rule with the extent a formula (a plan traces a tiled decode once for every size). For an extent
// past one tile, the regular starts are i*stride while they are below `extent - tile`, then the last start
// `extent - tile`: ceildiv(extent - tile, stride) + 1 tiles, which is tile_starts' count (its dedup never
// fires: the regular starts stay below the last). One tile covers an extent of `tile` or less.
struct TileAxis {
    plan::Dim extent;
    std::int64_t tile = 0, stride = 1;
    bool single = true;            // decided by a guarded comparison of the extent with the tile
    plan::Dim count{1};
    // Tile i's start: i*stride for every tile but the last, which starts at extent - tile (0 when single).
    plan::Dim start(std::int64_t i, bool last) const {
        if (single) return plan::Dim(0);
        return last ? extent - tile : plan::Dim(i * stride);
    }
    plan::Dim length() const { return single ? extent : plan::Dim(tile); }
    // How far the tile after tile i reaches back into it: tile - stride at every seam but the last, which
    // overlaps more (the last tile moved back to end on the edge).
    // (the last seam's is a formula in the count: the tile before the last starts at (count - 2) * stride)
    plan::Dim overlap_after(bool last_seam) const {
        if (!last_seam) return plan::Dim(tile - stride);
        return (count - 2) * stride + tile - (extent - tile);
    }
};
inline TileAxis tile_axis(const plan::Dim& extent, std::int64_t tile, std::int64_t overlap,
                          std::int64_t min_stride) {
    TileAxis a;
    a.extent = extent;
    a.tile = tile;
    a.stride = std::max<std::int64_t>({1, min_stride, tile - overlap});
    a.single = extent <= tile;
    a.count = a.single ? plan::Dim(1) : plan::ceildiv(extent - tile, a.stride) + 1;
    return a;
}

}  // namespace foxburrow
