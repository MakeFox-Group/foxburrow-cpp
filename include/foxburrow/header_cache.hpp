// header_cache — every safetensors INDEX, parsed once and held for the life of
// the process, while the source file remains the same version.
//
// WHY. A header answers "what tensors, what shapes, what dtypes" — which is
// every sizing question the daemon has, and the ones it currently answers by
// guessing or by remembering. The arena carve wants a component footprint
// before anything is loaded; admission wants one model's bytes; the placement
// scorer wants to know what a switch would cost. All of it is arithmetic over
// tensor shapes, and the shapes are sitting on disk in a few hundred KB per
// file.
//
// It is cheap, and measured rather than assumed: 53 SDXL checkpoints on glucose
// carry 22.1 MB of header JSON in total, mean 407 KB, largest 814 KB. Against a
// 502 GB host that is free, and it buys the ability to answer a sizing question
// at any moment without touching a disk.
//
// NOT THE MODEL POOL. These are held outside it deliberately (owner, 2026-08-20):
// the pool is an LRU under a byte budget, and a header evicted to make room for
// weights is a header that has to be re-read exactly when something is trying to
// decide whether those weights fit. Permanent residency is the point.
//
// COSTS NO FILE HANDLES. SafetensorsFile::open_header copies what it needs and
// closes the descriptor before returning — no fd and no mapping outlives the
// call — so retaining thousands is safe. That property is load-bearing here and
// is documented in safetensors.cpp (prod 2026-08-16: 1022/1024 descriptors used
// and every job failing "Too many open files", back when handles were retained).
//
// LoRAs ARE EXCLUDED. There are ~60k of them on the big burrows (owner), and
// unlike checkpoints they are individually tiny and rarely re-asked — the
// arithmetic that makes checkpoints worth caching inverts. Their headers are
// read from disk on demand as before. Call header_cache_exclude() with the LoRA
// directory so a stray cached_header() on one cannot quietly populate the map.

#pragma once

#include "foxburrow/safetensors.hpp"

#include <cstddef>
#include <filesystem>
#include <memory>

namespace foxburrow {

// The parsed header for `path`, opened header-only on first ask and retained
// thereafter. Every lookup checks file identity, size, mtime and ctime; a changed
// file replaces the cached version. Concurrent readers share one physical parse.
// Returns nullptr if the file cannot be read. Paths under an
// excluded directory are opened WITHOUT being retained, so callers need no
// special case.
std::shared_ptr<const SafetensorsFile> cached_header(
    const std::filesystem::path& path);

// Never retain headers under `dir` (the LoRA tree). Call before warming.
void header_cache_exclude(const std::filesystem::path& dir);

// Parse and retain every *.safetensors header directly under `dir`. Returns how
// many landed. Safe to call repeatedly; unchanged cached files are skipped.
std::size_t warm_header_cache(const std::filesystem::path& dir);

struct HeaderCacheStats {
    std::size_t files        = 0;
    std::size_t header_bytes = 0;   // sum of the on-disk index lengths
};
[[nodiscard]] HeaderCacheStats header_cache_stats();

}  // namespace foxburrow
