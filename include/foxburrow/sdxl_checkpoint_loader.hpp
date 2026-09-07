#pragma once

#include "foxburrow/sdxl_checkpoint.hpp"

#include <c10/core/ScalarType.h>

#include <filesystem>
#include <functional>
#include <memory>

namespace foxburrow {

// Load an SDXL .safetensors file into a fully-materialised
// `SDXLCheckpoint`. The file is opened, parsed, walked once, sliced by
// component prefix into four `Weights` bags (UNet / CLIP-L / CLIP-G /
// optional VAE) at `target_dtype`, and CLOSED before this function
// returns. The returned checkpoint contains no fd, no mmap, no handle
// to the source file — only malloc'd CPU tensors.
//
// Two-phase implementation. PHASE 1 (under loader gate, serial): open
// the file, parse header, sequentially read all data bytes into the
// kernel page cache via prefetch_data(). PHASE 2 (gate released,
// parallel): per-tensor clone + dtype convert across a thread pool,
// merging results into the Weights bags. The optional
// `release_disk_gate` callback (provided by Cache<T>::get_or_load) is
// invoked at the phase boundary so other cold loads aren't blocked by
// our CPU-bound conversion.
//
// `want_embedded_vae` controls whether the `first_stage_model.*` keys
// are materialised into `out.vae`. Pass `false` when the dispatcher
// already knows a standalone VAE override will be used; the loader
// skips reading + cloning those tensors entirely (~160 MiB saved per
// cached checkpoint).
//
// Throws `std::runtime_error` if the file isn't a valid safetensors
// archive or doesn't contain at least one tensor for each required
// component (UNet, CLIP-L, CLIP-G). VAE is only required when
// `want_embedded_vae` is true.
// `cached_payloads` (optional) lets the caller supply the per-component content
// payloads read from the .fpcache so the loader skips recomputing them. When
// null/incomplete the loader computes them from the materialised Weights (the
// caller then persists them). Either way the returned checkpoint's *_payload
// fields are populated.
// `source_identity` binds cached payloads and disk bytes to one verified file;
// when omitted, the loader resolves the full file digest before reading.
SDXLCheckpoint load_sdxl_checkpoint(
    const std::filesystem::path& path,
    c10::ScalarType target_dtype,
    bool want_embedded_vae,
    std::function<void()> release_disk_gate = {},
    const SDXLCheckpointPayloads* cached_payloads = nullptr,
    std::optional<FileContentIdentity> source_identity = std::nullopt);

// Set the worker-thread count load_sdxl_checkpoint's phase-2 fans out
// to. Read once per load_sdxl_checkpoint call. 0 = auto (min(8,
// hw_threads)). Wired from `[caches] materialise_threads` in
// foxburrow.ini at startup. Range [1, 64]; out-of-range values clamp.
void set_materialise_threads(int n);
int  materialise_threads();

}  // namespace foxburrow
