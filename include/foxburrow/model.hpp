// Model — base class for every weight set the daemon can load.
//
// Per ARCHITECTURE.md §1.3 / COMPONENTS.md §B. One concrete subclass per
// (family, subkind) tuple. Each subclass owns its load/unload logic and
// reports honest VRAM + host-pinned costs. The catalog (see models.hpp)
// dispatches `Models::resolve(ref)` to the right subclass factory.
//
// Step 1.B status: scaffold + adapter subclasses. The concrete subclasses
// that ship in this step (RealESRGAN, …) wrap the existing per-cache
// load logic (UpscalerCache, etc.) so consumers can migrate to the new
// API without the whole cache layer changing in one commit. Future steps
// replace each adapter with a native implementation that owns its load
// path end-to-end, then deletes the corresponding cache class.

#pragma once

#include "foxburrow/gpu.hpp"
#include "foxburrow/model_family.hpp"

#include <c10/core/ScalarType.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>

namespace foxburrow {

// What kind of model is this? Used for subclass dispatch, eviction
// policy hints, and human-readable status output.
enum class ModelSubkind : std::uint8_t {
    Unknown        = 0,
    // SDXL components
    SdxlUnet       = 10,
    SdxlClipL      = 11,
    SdxlClipG      = 12,
    SdxlVae        = 13,
    // SD15 components (placeholder; not hosted on burrows today)
    Sd15Unet       = 20,
    Sd15Vae        = 21,
    Sd15Clip       = 22,
    // Z-Image
    ZImageQwen3    = 30,
    ZImageS3Dit    = 31,
    ZImageVae      = 32,
    // Flux2
    Flux2Qwen3     = 40,
    Flux2Dit       = 41,
    Flux2Vae       = 42,
    // Anima (Cosmos-Predict2-2B)
    AnimaQwen3     = 43,
    AnimaDit       = 44,
    AnimaVae       = 45,
    // Wan 2.2 TI2V-5B (video)
    WanUmT5        = 46,
    WanDit         = 47,
    WanVae         = 48,
    // VLM (JoyCaption)
    JoyCapLlama3   = 50,
    JoyCapProjector= 51,
    JoyCapSiglip   = 52,
    // LTX-2.3 22B (video). Four independently-evictable components — on a
    // 16 GiB card the text encoder and the DiT cannot be resident together.
    LtxGemma       = 53,
    LtxConnector   = 54,
    LtxDit         = 55,
    LtxTae         = 56,
    // Auxiliary
    Upscaler       = 60,    // RealESRGAN-family
    Tagger         = 61,    // PILOT2 / JTP-3
    Bgremover      = 62,    // BiRefNet
    Lora           = 70,
    // Standalone VAE override (shared across SDXL checkpoints)
    VaeOverride    = 80,
};

std::string_view to_string(ModelSubkind k);

// The lookup key used by Models::resolve(). For most models the label
// is the file stem (e.g. "RealESRGAN_x2plus", "yiffymix_v61XL"). For
// composite checkpoints (SDXL) the same checkpoint label is used for
// every component subkind belonging to it.
struct ModelRef {
    ModelFamily  family  = ModelFamily::Unknown;
    ModelSubkind subkind = ModelSubkind::Unknown;
    std::string  label;

    bool operator==(const ModelRef& o) const noexcept {
        return family == o.family && subkind == o.subkind && label == o.label;
    }
};

struct ModelRefHash {
    std::size_t operator()(const ModelRef& r) const noexcept;
};

// Returned by Gpu::register_resident() so consumers can later `evict()`
// or `touch()` their resident entries. Opaque to callers.
using ResidencyToken = std::uint64_t;
constexpr ResidencyToken kInvalidResidencyToken = 0;

// Common base for every concrete model. Subclasses MUST implement the
// pure-virtuals; everything else has a sensible default.
class Model {
public:
    Model(ModelRef ref, std::filesystem::path path);
    virtual ~Model();

    // Non-copyable, non-movable — Model instances are referenced via
    // shared_ptr handed out by Models::resolve().
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    // ---- Identity -----------------------------------------------------
    const ModelRef&             ref()      const { return ref_; }
    ModelFamily                 family()   const { return ref_.family; }
    ModelSubkind                subkind()  const { return ref_.subkind; }
    const std::string&          label()    const { return ref_.label; }
    const std::filesystem::path& path()    const { return path_; }

    // ---- Costs (true values; see ARCHITECTURE.md §2) ------------------
    //
    // VRAM cost of just the weights on `g`, at the given dtype. For
    // composite checkpoints, this is the per-subkind cost (the catalog
    // sums across subkinds when an entire checkpoint is needed).
    //
    // Implementations must consult the safetensors header (not a hardcoded
    // constant) once the header has been scanned. Until then the
    // implementation may return a documented pessimistic estimate.
    virtual std::size_t vram_cost_weights(const Gpu& g, c10::ScalarType dtype) const = 0;

    // System-RAM cost when held in the pinned host slot pool. Typically
    // the file's on-disk byte size (mmap + cudaHostRegister or
    // pinned-slot copy lands one byte per byte).
    virtual std::size_t host_pinned_cost() const = 0;

    // Spec §1 wording: "Every Model exposes its VRAM cost and system-RAM
    // cost as properties." `host_pinned_cost()` IS the system-RAM cost;
    // `sys_ram_cost()` is the spec-aligned name kept as an alias so the
    // audit suite + any external code keying off the spec wording finds
    // it. Both return the same value.
    std::size_t sys_ram_cost() const { return host_pinned_cost(); }

    // ---- Lifecycle ----------------------------------------------------
    //
    // Bring this model's weights into VRAM on `g` at the requested dtype.
    // Caller must have already ensured headroom (typically by querying
    // expected cost + running the eviction planner). Idempotent.
    virtual void load_to(Gpu& g, c10::ScalarType dtype) = 0;

    // Drop this model's weights from `g`. Idempotent (no-op if not
    // resident).
    virtual void unload_from(Gpu& g) = 0;

    // ---- Residency ----------------------------------------------------
    virtual bool resident_on(const Gpu& g) const = 0;

    // ---- Telemetry (default implementations are fine) -----------------
    std::chrono::steady_clock::time_point loaded_at()  const { return loaded_at_; }
    std::chrono::steady_clock::time_point last_used_at() const { return last_used_at_; }
    void touch();   // updates last_used_at_ + bumps access_count_
    std::uint64_t access_count() const { return access_count_; }

protected:
    void note_load();    // subclass calls this from load_to() on success
    void note_unload();  // subclass calls this from unload_from() on success

private:
    ModelRef               ref_;
    std::filesystem::path  path_;
    std::chrono::steady_clock::time_point loaded_at_{};
    std::chrono::steady_clock::time_point last_used_at_{};
    std::uint64_t          access_count_ = 0;
};

}  // namespace foxburrow
