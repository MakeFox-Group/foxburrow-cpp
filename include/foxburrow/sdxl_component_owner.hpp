#pragma once

#include <memory>
#include <mutex>

#include "foxburrow/model_base.hpp"   // LoraScope — shared-copy access guard
#include "foxburrow/clip_g.hpp"
#include "foxburrow/clip_l.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/sdxl_checkpoint.hpp"
#include "foxburrow/unet.hpp"
#include "foxburrow/vae.hpp"
#include "foxburrow/vram_ledger.hpp"   // VRAMReservation / AdmissionResult / Token

#include <torch/torch.h>

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_set>

namespace foxburrow {

class Gpu;

enum class ComponentKind { CLIP_L, CLIP_G, UNet, VAE };

inline constexpr int kComponentCount = 4;

// Fallback param-byte estimates used by the predictor when the safetensors
// index hasn't been scanned yet (or for tests). The PRIMARY source of truth
// is SdxlComponentOwner::real_size_for(), which sums the actual safetensors
// entries under each component's prefix scaled by the GPU-side dtype.
struct ComponentSizes {
    static constexpr std::size_t clip_l_bytes    = 250ULL * 1024 * 1024;
    static constexpr std::size_t clip_g_bytes    = 1400ULL * 1024 * 1024;
    static constexpr std::size_t unet_bytes      = 5100ULL * 1024 * 1024;
    static constexpr std::size_t vae_bytes_fp32  = 340ULL * 1024 * 1024;
};

class SafetensorsFile;

// Walk a SafetensorsFile and sum bytes of every tensor whose key
// matches the prefix corresponding to `kind`, with target-dtype
// conversion applied (floats convert to inference_dtype; the VAE
// is always fp32). Returns 0 if nothing matches. Mirrors the logic
// inside SdxlComponentOwner::real_size_for but as a free function so
// stage builders can predict per-component VRAM at graph-build
// time without instantiating a SdxlComponentOwner.
//
// `vae_from_override`: when querying the VAE component, set true to
// indicate the file is a standalone VAE override (no prefix) rather
// than an embedded VAE inside a full SDXL checkpoint
// (`first_stage_model.` prefix).
std::size_t sdxl_component_bytes_on_device(
    const SafetensorsFile& file,
    ComponentKind kind,
    c10::ScalarType inference_dtype,
    bool vae_from_override = false);

// Per-GPU manager of one SDXL checkpoint's four components (CLIP-L, CLIP-G,
// UNet, VAE). Multiple ComponentManagers can co-exist on the same device —
// the Worker holds a map keyed by checkpoint name so different checkpoints'
// components can co-reside in VRAM when memory allows. All eviction is
// delegated to the per-device GpuLedger.
//
// Threading: one SdxlComponentOwner is touched only by its owning worker
// thread for the lifecycle methods (set_checkpoint, get_*, unload_*). The
// GpuLedger coordinates cross-checkpoint and cross-cache eviction; its
// unload hooks may invoke unload_* on this manager from the registry's
// thread of choice. Those hooks acquire no locks of their own — they
// simply drop the torch::nn module to release VRAM.
// (class SdxlComponentOwner DISSOLVED into SDXLPipeline -- this header now
//  carries only the shared SDXL component vocabulary.)


}  // namespace foxburrow
