// cost_model — activation-memory formulas + measurement-backed store.
//
// Architecture (per ARCHITECTURE.md §2):
//   - Each Job / Stage's `expected_vram_cost` consults this module.
//   - First check the MeasurementStore for an existing measured peak for
//     this (op_tag, shape, arch, dtype) tuple.
//   - If absent, fall back to a per-op formula. Formulas are intentionally
//     pessimistic (better to over-reserve and not OOM than to under-reserve
//     and crash). The first successful run with StagePeakMeter records the
//     true peak, which then replaces the formula's estimate for future
//     placements.
//
// Step 0 scope: API + three representative formulas (SDXL UNet, SDXL VAE
// decode, CLIP-L text encode) + JSON-backed MeasurementStore. The rest of
// the formula table lands as the corresponding Stage subclasses get built
// in Step 1.

#pragma once

#include "foxburrow/gpu.hpp"
#include "foxburrow/model_family.hpp"

#include <c10/core/ScalarType.h>

#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

namespace foxburrow {

// Canonical key for caching measurements / formula results. Each Stage
// subclass builds its own key from its runtime params.
struct CostKey {
    std::string     op_tag;       // "sdxl_unet_sample", "sdxl_vae_decode", ...
    std::string     shape_hash;   // canonical "B=1,H=1024,W=1024,dtype=fp16"
    GpuArch         arch;
    c10::ScalarType dtype;

    bool operator==(const CostKey&) const noexcept;
};

struct CostKeyHash {
    std::size_t operator()(const CostKey& k) const noexcept;
};

// JSON-backed store of measured activation peaks. Singleton; init at
// daemon startup with the path to measurements.json, recorded incrementally
// by StagePeakMeter as each (op, shape) tuple is first executed.
class MeasurementStore {
public:
    static void              init(std::filesystem::path path);
    static MeasurementStore& instance();
    static bool              initialised();
    static void              reset_for_tests();

    // Returns nullopt if no measurement recorded for this key.
    std::optional<std::size_t> lookup(const CostKey& key) const;

    // Record a peak. Persisted to JSON synchronously (cheap; the file
    // grows by one entry on first-of-shape runs only).
    void record(const CostKey& key, std::size_t bytes);

    // Test introspection.
    std::size_t size() const;

private:
    explicit MeasurementStore(std::filesystem::path path);
    void load_from_disk();
    void flush_to_disk_locked();

    std::filesystem::path path_;
    mutable std::mutex    mu_;
    std::unordered_map<CostKey, std::size_t, CostKeyHash> data_;

    static std::unique_ptr<MeasurementStore>& holder();
};

// Resolve activation bytes for `key`. If the store has a measurement, use
// it. Otherwise call `formula_fn` (caller-supplied lambda that runs the
// per-op formula). Returns the size_t to reserve.
std::size_t resolve_activation_bytes(
    const CostKey& key,
    const std::function<std::size_t()>& formula_fn);

// ---- Concrete formula implementations ----
namespace cost_formulas {

// SDXL UNet sample step. Pessimistic empirical formula:
// bytes_per_pixel × batch × H × W, with an hires bump. Within ~2× of
// measured at 1024² batch=1 fp16; measurement corrects later.
std::size_t sdxl_unet_activation_bytes(int batch, int height, int width,
                                       c10::ScalarType dtype, bool hires);

// SDXL VAE decode. Per-tile cost scaled by tile_batch.
std::size_t sdxl_vae_decode_activation_bytes(
    int latent_h, int latent_w, int tile_size, int tile_batch,
    c10::ScalarType dtype);

// CLIP-L text encode (also covers CLIP-G with the larger-channel constant).
// Small, near-trivial; included as a sanity-check baseline.
std::size_t clip_text_encode_activation_bytes(int batch, int seq,
                                              c10::ScalarType dtype,
                                              bool is_clip_g);

}  // namespace cost_formulas

// Helpers shared by formulas (and by Stage subclasses building shape_hash).
std::size_t scalar_type_size(c10::ScalarType dtype);
std::string canonical_shape_hash(int batch, int height, int width,
                                 c10::ScalarType dtype);

}  // namespace foxburrow
