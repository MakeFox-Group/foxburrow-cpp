// UpscalerModel — Model adapter for RealESRGAN-family weights.
//
// Step 1.B status: thin adapter over the existing UpscalerCache. The
// adapter pattern lets consumers migrate to `Models::resolve()` without
// the UpscalerCache itself changing. A later step replaces the wrapped
// cache with a native load path owned entirely by this class, then
// deletes UpscalerCache.

#pragma once

#include "foxburrow/model.hpp"

namespace foxburrow {

class UpscalerModel : public Model {
public:
    UpscalerModel(ModelRef ref, std::filesystem::path path);

    std::size_t vram_cost_weights(const Gpu& g, c10::ScalarType dtype) const override;
    std::size_t host_pinned_cost() const override;

    void load_to(Gpu& g, c10::ScalarType dtype) override;
    void unload_from(Gpu& g) override;
    bool resident_on(const Gpu& g) const override;

    // Factory registration helper — called from main() at startup.
    // (Step 1.B keeps registration explicit; static initialisers are
    // documented as a follow-up.)
    static void register_factory();
};

}  // namespace foxburrow
