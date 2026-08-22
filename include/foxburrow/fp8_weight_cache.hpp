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
// KEYED BY CONTENT, ARCH AND POLICY.
//
// Content, so renaming a checkpoint keeps the entry and editing one byte of it
// can never find the stale one.
//
// Arch, matching unet_fp8_key. The e4m3 BITS are architecture-independent and
// in principle one file could serve every card; the arch stays in the key
// because that is what the in-RAM pool is already keyed by, and having the two
// levels disagree about identity is a worse bug than storing a file twice.
// Revisit together or not at all.
//
// Policy, which unet_fp8_key does NOT include -- and that is a latent bug in the
// RAM pool, recorded here because this cache must not inherit it. Flip
// fp8_per_channel and the same key returns a bag quantised the other way:
// per-channel stores a weight_scale_res the per-tensor form has no shell slot
// for, so the restore silently drops it and every promoted GEMM loses its
// per-row correction. On disk that survives restarts, so the policy is in the
// key here.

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
    int         arch = 0;  // sm major*10+minor, as unet_fp8_key uses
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
     c10::ScalarType dtype);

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
