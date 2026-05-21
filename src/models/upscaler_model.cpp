#include "foxburrow/models/upscaler_model.hpp"

#include "foxburrow/models.hpp"
#include "foxburrow/upscaler_cache.hpp"

#include <spdlog/spdlog.h>

#include <system_error>

namespace foxburrow {

UpscalerModel::UpscalerModel(ModelRef ref, std::filesystem::path path)
    : Model(std::move(ref), std::move(path)) {}

std::size_t UpscalerModel::vram_cost_weights(const Gpu&,
                                             c10::ScalarType dtype) const {
    // Step 1.B adapter: use on-disk size as a pessimistic upper bound.
    // RealESRGAN x2plus / x4plus are typically 64-256 MiB on disk; the
    // VRAM footprint after loading at fp16 is within 1.2x of that. The
    // future native implementation will sum the safetensors / .pth
    // header tensors precisely.
    std::error_code ec;
    auto sz = std::filesystem::file_size(path(), ec);
    if (ec) return 0;
    // bf16/fp16: 2 bytes/elem (typical .pth is fp32, halve it on load).
    // fp32: keep as-is.
    if (dtype == c10::ScalarType::Float) return sz;
    return sz / 2;
}

std::size_t UpscalerModel::host_pinned_cost() const {
    std::error_code ec;
    auto sz = std::filesystem::file_size(path(), ec);
    return ec ? 0 : sz;
}

void UpscalerModel::load_to(Gpu& g, c10::ScalarType /*dtype*/) {
    // Delegate to the existing UpscalerCache. The cache resolves the
    // file by name; our ref.label is that file stem.
    global_upscaler_cache().get(label(), g.device());
    note_load();
}

void UpscalerModel::unload_from(Gpu& g) {
    // Existing UpscalerCache evicts per-device; per-name eviction
    // isn't exposed. Until the cache gains a per-(name, device) evict
    // API (or is replaced entirely), Model::unload_from is a no-op
    // for the adapter — the cache's LRU + the pinning surface keep
    // residency correct in the current daemon. Documented for
    // follow-up.
    (void)g;
    note_unload();
}

bool UpscalerModel::resident_on(const Gpu& g) const {
    return global_upscaler_cache().has(label(), g.device());
}

void UpscalerModel::register_factory() {
    Models::instance().register_factory(
        ModelSubkind::Upscaler,
        [](const ModelRef& ref) -> std::shared_ptr<Model> {
            auto path = global_upscaler_cache().resolve(ref.label);
            if (path.empty()) {
                spdlog::debug("UpscalerModel: no on-disk match for '{}'",
                              ref.label);
                return nullptr;
            }
            return std::make_shared<UpscalerModel>(ref, std::move(path));
        });
}

}  // namespace foxburrow
