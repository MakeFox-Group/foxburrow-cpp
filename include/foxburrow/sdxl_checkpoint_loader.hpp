#pragma once

#include "foxburrow/sdxl_checkpoint.hpp"

#include <c10/core/ScalarType.h>

#include <filesystem>
#include <memory>

namespace foxburrow {

// Load an SDXL .safetensors file into a fully-materialised
// `SDXLCheckpoint`. The file is opened, parsed, walked once, sliced by
// component prefix into four `Weights` bags (UNet / CLIP-L / CLIP-G /
// optional VAE) at `target_dtype`, and CLOSED before this function
// returns. The returned checkpoint contains no fd, no mmap, no handle
// to the source file — only malloc'd CPU tensors.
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
//
// Suitable for use as the `Cache<SDXLCheckpoint>` loader closure:
//
//   auto ckpt = cache.get_or_load(path, [&]{
//       return std::make_shared<const SDXLCheckpoint>(
//           load_sdxl_checkpoint(path, dtype, want_vae));
//   });
SDXLCheckpoint load_sdxl_checkpoint(
    const std::filesystem::path& path,
    c10::ScalarType target_dtype,
    bool want_embedded_vae);

}  // namespace foxburrow
