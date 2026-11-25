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
// AN INSTANCE OF THE SHARED DISK CACHE (weight_disk_cache.hpp): the file format,
// the identity check, the least-recently-used budget, the single-flight
// background save and the shutdown drain are that class's, shared with every
// other cache of derived weights. This file is the fp8 cache's own part: what
// its key is made of, and why.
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

#include "foxburrow/weight_disk_cache.hpp"

namespace foxburrow::fp8w {

// The fp8 weight cache: files "fp8w-<content>-<variant>-<policy>.safetensors" in
// [dirs] cache, enabled and capped by [caches] fp8_disk_cache_gib (OFF unless a
// burrow asks for it: an entry is ~3.2 GiB and there is one per checkpoint, so
// on glucose 23 checkpoints came to 65 GB and the 53-checkpoint library would
// be ~178). Its Id: content = the checkpoint's sha256 (or the content key's
// digest), variant = the component ("unet", "dit"), policy = the promotion
// policy fingerprint ("pc=1,ffn=1").
[[nodiscard]] WeightDiskCache& cache();

}  // namespace foxburrow::fp8w
