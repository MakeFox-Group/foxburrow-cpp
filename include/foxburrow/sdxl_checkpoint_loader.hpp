#pragma once

#include "foxburrow/sdxl_checkpoint.hpp"
#include "foxburrow/model_cache.hpp"

#include <c10/core/ScalarType.h>

#include <filesystem>
#include <functional>
#include <memory>

namespace foxburrow {

struct SdxlHostReadOptions {
    unsigned threads = 0;
    std::size_t chunk_bytes = 0;
};

// Prepare immutable SDXL component masters from a verified source. Compatible
// components share preparation and surviving storage across checkpoint names
// and embedded-VAE selections. Only missing tensor ranges are read; conversion
// writes directly into final component slabs. No file ownership escapes.
// The winning pool preparation receives the selected read/conversion peak
// before allocation. Disk permits cover payload reads, ending before conversion
// or waiting for another producer. Every owned component publishes before the
// loader waits for any other component, avoiding overlapping-load deadlocks.
// `want_embedded_vae` selects whether the returned checkpoint includes its VAE.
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
// `include_unet=false` loads only conditioning/VAE masters and returns a null
// UNet with a distinct verified descriptor commitment, never a partial tensor bag.
// `source_identity` binds cached payloads and disk bytes to one verified file;
// when omitted, the loader resolves the full file digest before reading.
SDXLCheckpoint load_sdxl_checkpoint(
    const std::filesystem::path& path,
    c10::ScalarType target_dtype,
    bool want_embedded_vae,
    ModelPool::Preparation& preparation,
    const SDXLCheckpointPayloads* cached_payloads = nullptr,
    std::optional<FileContentIdentity> source_identity = std::nullopt,
    bool include_unet = true, SdxlHostReadOptions read_options = {});

// Set the worker-thread count load_sdxl_checkpoint's phase-2 fans out
// to. Read once per load_sdxl_checkpoint call. 0 = auto (min(8,
// hw_threads)). Wired from `[caches] materialise_threads` in
// foxburrow.ini at startup. Range [1, 64]; out-of-range values clamp.
void set_materialise_threads(int n);
int  materialise_threads();

}  // namespace foxburrow
