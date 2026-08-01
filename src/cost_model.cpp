#include "foxburrow/cost_model.hpp"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <fstream>
#include <sstream>
#include <stdexcept>

namespace foxburrow {

// ============================================================================
// Helpers
// ============================================================================

std::size_t scalar_type_size(c10::ScalarType dtype) {
    switch (dtype) {
        case c10::ScalarType::Float:    return 4;
        case c10::ScalarType::Half:     return 2;
        case c10::ScalarType::BFloat16: return 2;
        case c10::ScalarType::Double:   return 8;
        case c10::ScalarType::Int:      return 4;
        case c10::ScalarType::Long:     return 8;
        case c10::ScalarType::Short:    return 2;
        case c10::ScalarType::Byte:     return 1;
        case c10::ScalarType::Char:     return 1;
        case c10::ScalarType::Bool:     return 1;
        default:                        return 2;  // fp16 / bf16 default
    }
}

static std::string dtype_short_name(c10::ScalarType dtype) {
    switch (dtype) {
        case c10::ScalarType::Float:    return "fp32";
        case c10::ScalarType::Half:     return "fp16";
        case c10::ScalarType::BFloat16: return "bf16";
        case c10::ScalarType::Double:   return "fp64";
        case c10::ScalarType::Int:      return "i32";
        case c10::ScalarType::Long:     return "i64";
        case c10::ScalarType::Bool:     return "bool";
        default:                        return "unk";
    }
}

std::string canonical_shape_hash(int batch, int height, int width,
                                 c10::ScalarType dtype) {
    std::ostringstream os;
    os << "B=" << batch << ",H=" << height << ",W=" << width
       << ",dtype=" << dtype_short_name(dtype);
    return os.str();
}

bool CostKey::operator==(const CostKey& other) const noexcept {
    return op_tag == other.op_tag
        && shape_hash == other.shape_hash
        && arch == other.arch
        && dtype == other.dtype;
}

std::size_t CostKeyHash::operator()(const CostKey& k) const noexcept {
    // FNV-1a style hash combining each field. Cheap and adequate.
    std::size_t h = std::hash<std::string>{}(k.op_tag);
    h ^= std::hash<std::string>{}(k.shape_hash) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(static_cast<int>(k.arch)) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(static_cast<int>(k.dtype)) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

// ============================================================================
// MeasurementStore
// ============================================================================

std::unique_ptr<MeasurementStore>& MeasurementStore::holder() {
    static std::unique_ptr<MeasurementStore> ptr;
    return ptr;
}

MeasurementStore::MeasurementStore(std::filesystem::path path)
    : path_(std::move(path)) {
    load_from_disk();
}

void MeasurementStore::init(std::filesystem::path path) {
    auto& h = holder();
    if (h) {
        throw std::runtime_error("MeasurementStore::init called twice");
    }
    h.reset(new MeasurementStore(std::move(path)));
}

MeasurementStore& MeasurementStore::instance() {
    auto& h = holder();
    if (!h) throw std::runtime_error("MeasurementStore::instance called before init");
    return *h;
}

bool MeasurementStore::initialised() {
    return static_cast<bool>(holder());
}

void MeasurementStore::reset_for_tests() {
    holder().reset();
}

void MeasurementStore::load_from_disk() {
    std::lock_guard<std::mutex> lk(mu_);
    data_.clear();
    if (!std::filesystem::exists(path_)) {
        spdlog::info("MeasurementStore: no file at {}, starting fresh",
                     path_.string());
        return;
    }
    std::ifstream f(path_);
    if (!f) {
        spdlog::warn("MeasurementStore: failed to open {}", path_.string());
        return;
    }
    nlohmann::json doc;
    try {
        f >> doc;
    } catch (const std::exception& e) {
        spdlog::warn("MeasurementStore: parse error in {}: {}",
                     path_.string(), e.what());
        return;
    }
    if (!doc.is_array()) {
        spdlog::warn("MeasurementStore: {} root is not an array; ignoring",
                     path_.string());
        return;
    }
    for (const auto& entry : doc) {
        try {
            CostKey k;
            k.op_tag     = entry.at("op_tag").get<std::string>();
            k.shape_hash = entry.at("shape").get<std::string>();
            k.arch       = static_cast<GpuArch>(entry.at("arch").get<int>());
            k.dtype      = static_cast<c10::ScalarType>(entry.at("dtype").get<int>());
            std::size_t bytes = entry.at("bytes").get<std::size_t>();
            data_[k] = bytes;
        } catch (const std::exception& e) {
            spdlog::warn("MeasurementStore: skipping malformed entry: {}", e.what());
        }
    }
    spdlog::info("MeasurementStore: loaded {} entries from {}",
                 data_.size(), path_.string());
}

void MeasurementStore::flush_to_disk_locked() {
    // Caller holds mu_. Serialise full state; the store is small (hundreds
    // of entries at most), and writing on every record keeps the file
    // honest with no debouncing fuss.
    nlohmann::json doc = nlohmann::json::array();
    for (const auto& [k, bytes] : data_) {
        doc.push_back({
            {"op_tag", k.op_tag},
            {"shape",  k.shape_hash},
            {"arch",   static_cast<int>(k.arch)},
            {"dtype",  static_cast<int>(k.dtype)},
            {"bytes",  bytes},
        });
    }
    // Atomic write: write to .tmp, rename.
    auto tmp = path_;
    tmp += ".tmp";
    try {
        std::filesystem::create_directories(path_.parent_path());
    } catch (...) {}
    {
        std::ofstream f(tmp);
        if (!f) {
            spdlog::error("MeasurementStore: cannot open {} for write",
                          tmp.string());
            return;
        }
        f << doc.dump(2);
        // CHECK THE STREAM before renaming. "Atomic write: write to .tmp,
        // rename" is only atomic about the swap — it says nothing about whether
        // what is being swapped in is valid. On ENOSPC or a quota hit the stream
        // sets failbit with a truncated JSON array on disk, and renaming that
        // over the good store destroys every accumulated measurement. This runs
        // at every stage completion, so a full disk quietly wiped the whole
        // table (recoverable — load_from_disk warns and callers fall back to the
        // conservative formula seed — but the history is gone).
        f.flush();
        if (!f) {
            spdlog::error("MeasurementStore: write to {} failed (disk full?) — "
                          "keeping the previous measurements", tmp.string());
            std::error_code rm;
            std::filesystem::remove(tmp, rm);
            return;
        }
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path_, ec);
    if (ec) {
        spdlog::error("MeasurementStore: rename {} -> {} failed: {}",
                      tmp.string(), path_.string(), ec.message());
    }
}

std::optional<std::size_t> MeasurementStore::lookup(const CostKey& key) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = data_.find(key);
    if (it == data_.end()) return std::nullopt;
    return it->second;
}

void MeasurementStore::record(const CostKey& key, std::size_t bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    data_[key] = bytes;
    flush_to_disk_locked();
}

std::size_t MeasurementStore::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return data_.size();
}

// ============================================================================
// resolve
// ============================================================================

std::size_t resolve_activation_bytes(
    const CostKey& key,
    const std::function<std::size_t()>& formula_fn) {
    if (MeasurementStore::initialised()) {
        if (auto m = MeasurementStore::instance().lookup(key)) {
            return *m;
        }
    }
    return formula_fn ? formula_fn() : 0;
}

// ============================================================================
// Formulas
//
// Each formula is intentionally pessimistic (overshoots actual peak by
// ~1.5-2x) so a never-before-seen (op, shape) tuple does not OOM. After
// the first run, StagePeakMeter records the true peak and the formula's
// pessimism is replaced by reality for that tuple.
// ============================================================================

namespace cost_formulas {

std::size_t sdxl_unet_activation_bytes(int batch, int height, int width,
                                       c10::ScalarType dtype, bool hires) {
    // Linear-in-pixels with a per-pixel constant (vram_coeff::kSdxlUnetSeedBpp,
    // ≈2.6 GiB at 1024² fp16). Pessimistic on purpose — this is the
    // first-run reservation SEED; the measured max supersedes it via ratchet.
    // bf16/fp16 same size; fp32 doubles.
    std::size_t bytes_per_pixel =
        static_cast<std::size_t>(vram_coeff::kSdxlUnetSeedBpp);
    if (scalar_type_size(dtype) == 4) bytes_per_pixel *= 2;
    std::size_t pixels = static_cast<std::size_t>(batch)
                       * static_cast<std::size_t>(height)
                       * static_cast<std::size_t>(width);
    std::size_t base = pixels * bytes_per_pixel;
    // Hires: larger spatial extent + bigger keep-alive of skip connections.
    if (hires) base = (base * 3) / 2;
    return base;
}

std::size_t sdxl_vae_decode_activation_bytes(
    int latent_h, int latent_w, int tile_size, int tile_batch,
    c10::ScalarType dtype) {
    // VAE decode upsamples 8x. Empirical 1024² output (latent 128²) full-tile
    // peak ≈ 700 MiB fp16. That's ~700 bytes per output pixel for the full
    // image. Tile-batched, scale by tile_batch.
    int effective_tile = std::min(tile_size, std::max(latent_h, latent_w));
    if (effective_tile <= 0) effective_tile = std::max(latent_h, latent_w);
    std::size_t output_pixels = static_cast<std::size_t>(effective_tile) * 8
                              * static_cast<std::size_t>(effective_tile) * 8;
    std::size_t bytes_per_output_pixel =
        static_cast<std::size_t>(vram_coeff::kSdxlVaeDecodeSeedBpp);
    if (scalar_type_size(dtype) == 4) bytes_per_output_pixel *= 2;
    std::size_t batch = (tile_batch <= 0 ? 1 : static_cast<std::size_t>(tile_batch));
    return output_pixels * bytes_per_output_pixel * batch;
}

std::size_t ltx_vae_decode_activation_bytes(
    int px_frames, int latent_h, int latent_w, c10::ScalarType dtype) {
    // Peak scales with the decoded volume: output frames x output area. The
    // spatial scale is 32 (LtxVideoVAEImpl::kSpatialScale) -- not hardcoded 8
    // like SDXL, which is why this needs its own formula rather than reusing
    // the image path.
    constexpr std::size_t kScale = 32;
    if (px_frames <= 0 || latent_h <= 0 || latent_w <= 0) return 0;
    const std::size_t out_px = static_cast<std::size_t>(px_frames)
                             * static_cast<std::size_t>(latent_h) * kScale
                             * static_cast<std::size_t>(latent_w) * kScale;
    std::size_t bpp = static_cast<std::size_t>(vram_coeff::kLtxVaeDecodeSeedBpp);
    if (scalar_type_size(dtype) == 4) bpp *= 2;
    return out_px * bpp;
}

std::size_t clip_text_encode_activation_bytes(int batch, int seq,
                                              c10::ScalarType dtype,
                                              bool is_clip_g) {
    // CLIP-L: 12 layers × 768 channels × seq tokens × bf16. CLIP-G: 32 ×
    // 1280. Plus attention KV (heads × seq² for self-attention, but
    // flash-attention skips materialising it; assume flash-attention).
    int channels = is_clip_g ? 1280 : 768;
    int layers   = is_clip_g ? 32   : 12;
    std::size_t bytes_per_value = scalar_type_size(dtype);
    std::size_t base = static_cast<std::size_t>(batch)
                     * static_cast<std::size_t>(seq)
                     * static_cast<std::size_t>(channels)
                     * static_cast<std::size_t>(layers)
                     * bytes_per_value;
    // 2x for residual stream + workspace headroom
    return base * 2;
}

}  // namespace cost_formulas

}  // namespace foxburrow
