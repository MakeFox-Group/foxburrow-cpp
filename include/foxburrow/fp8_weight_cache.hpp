#pragma once

// Persisted fp8 WEIGHTS, content-addressed on disk. The companion to
// fp8_calib_cache.hpp: that one persists the activation scales, this one
// persists the quantised weights themselves.
//
// WHY. Promotion reads ~6.9 GB of bf16 off disk and converts it to ~3.2 GB of
// e4m3 on the card, every time. sdxl_components.cpp already captures the result
// to system RAM (ModelCache::system(), keyed by unet_fp8_key) so a second card
// or a re-load after eviction reuses it -- but that pool dies with the process.
// Every restart re-reads the bf16 and re-quantises it. First-touch load p90 was
// measured at 4956 ms against ~1600 for a warm one.
//
// This is the third level: L1 the card, L2 the system-RAM pool, L3 this. A hit
// reads 3.2 GB instead of 6.9 and does no conversion at all.
//
// STORED AS SAFETENSORS, not a private format, because the loaders already read
// it: WeightSource and safetensors_dtype_to_torch speak "F8_E4M3" and
// load_module_from_weights does not care where a Weights bag came from. See
// safetensors_writer.hpp.
//
// KEYED BY CONTENT AND POLICY. NOT BY ARCH.
//
// Content, so renaming a checkpoint keeps the entry and editing one byte of it
// can never find the stale one.
//
// NOT arch, because the e4m3 bits do not depend on it. quantize_to_fp8 is an
// absmax, a divide, a clamp and a cast: amax is a max, which is exact and
// order-independent (unlike a float sum it cannot vary with reduction order),
// and the rest is elementwise IEEE. Two cards handed one checkpoint produce the
// same bytes, so one file serves sm_86, sm_89 and sm_120 alike -- which is what
// makes this useful on a mixed burrow instead of storing N identical copies.
// unet_fp8_key drops arch for the same reason and the two levels agree.
//
// The activation CALIBRATION cache DOES keep its arch, and the asymmetry is the
// point: those scales come from observing real forwards, whose matmuls can
// genuinely differ between architectures. Weights are computed; activations are
// measured.
//
// Policy, which unet_fp8_key does NOT include -- a latent bug in the RAM pool
// that this cache must not inherit. Flip fp8_per_channel and the same key
// returns a bag quantised the other way: per-channel stores a weight_scale_res
// the per-tensor shell has no slot for, so the restore silently drops it and
// every promoted GEMM loses its per-row correction. In RAM that lasts until
// eviction; on disk it would outlive restarts.

#include "foxburrow/host_storage_claim.hpp"

#include <c10/core/ScalarType.h>

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>

namespace foxburrow {
class Weights;
}

namespace foxburrow::fp8w {

// Where the cache lives. Shares [dirs] cache with the calibration cache; set
// once by main().
void set_weight_cache_dir(std::filesystem::path dir);
[[nodiscard]] std::filesystem::path weight_cache_dir();

// ENABLE + SIZE CAP, from [caches] fp8_disk_cache_gib. The cache is OFF unless a
// burrow asks for it: an entry is ~3.2 GiB and there is exactly one per
// checkpoint, so on glucose 23 checkpoints came to 65 GB and the 53-checkpoint
// library would be ~178. How much disk that is worth is a per-host question
// about spare space, and a feature that quietly eats 178 GB because nobody
// configured it is the wrong way to fail.
//
// `enabled` false: nothing is written and nothing is read.
// `budget_bytes` 0 with enabled true: no limit.
// Otherwise the cap is enforced after each successful save, evicting
// least-recently-USED first. A hit touches the entry's mtime, so recency tracks
// real use -- a checkpoint that keeps being served keeps its entry, a one-off
// ages out.
void configure(bool enabled, std::size_t budget_bytes);
[[nodiscard]] bool        enabled();
[[nodiscard]] std::size_t weight_cache_budget();

// Current on-disk total and entry count, for logging and for tests.
[[nodiscard]] std::pair<std::size_t, std::size_t> weight_cache_usage();

struct WeightId {
    std::string content;   // checkpoint sha256 hex, or the content key's digest
    std::string variant;   // which component: "unet", "dit", ...
    std::string policy;    // promotion policy fingerprint, e.g. "pc=1,ffn=1"
};

// The cache file for an id. Exposed so callers can log it and so a sweeper can
// find entries without duplicating the naming rule.
[[nodiscard]] std::filesystem::path weight_path(const WeightId& id);

// Read the cached fp8 form, or nullptr on ANY miss: no file, unreadable,
// metadata that does not match `id` exactly, or a tensor count of zero. Never
// throws -- a corrupt cache entry must cost a slow load, never a failed one.
//
// `label`, `prefix` and `dtype` are the bag's own metadata and are not part of
// the key; they describe the component the caller is about to fill.
[[nodiscard]] std::shared_ptr<const Weights>
load(const WeightId& id, const std::string& label, const std::string& prefix,
     c10::ScalarType dtype,
     const std::function<std::shared_ptr<HostStorageClaim>(std::size_t)>& allocate);

// Persist a captured fp8 bag. Best-effort: returns false and logs on any
// failure, and never throws. Writing is atomic (see safetensors_write), so a
// crash mid-save leaves no half-file for the next start to trust.
//
// SINGLE-FLIGHT per destination. Two cards of the same architecture promoting
// one checkpoint produce the same id, and nothing upstream serialises them --
// the model pool's latch is deliberately per-card. A losing caller returns true
// without writing.
bool save(const WeightId& id, const Weights& w);

// save() on a detached thread, with the exception net and the shutdown
// accounting that a raw std::thread at a call site would not have. Use this from
// a load path: writing ~3.2 GB synchronously puts that time in front of the
// first generation on the lane that triggered the load.
void save_async(const WeightId& id, std::shared_ptr<const Weights> w);

// Block until every save_async started so far has finished. Called from the
// daemon's shutdown path: without it main() can return, run static destruction
// over spdlog and this file's own function-local statics, and race a writer
// thread still using both.
void drain();

}  // namespace foxburrow::fp8w
