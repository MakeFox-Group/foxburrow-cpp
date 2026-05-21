// Auxiliary model adapters — wrap the existing per-cache singletons
// (TaggerCache, BgremoverCache, VLMCache) in the new Model interface
// from include/foxburrow/model.hpp.
//
// Same adapter pattern as UpscalerModel — consumers can migrate to
// Models::resolve() now; the native implementation that takes over
// load/unload end-to-end lands when the corresponding cache is
// retired (in lockstep with Step 1.C's Pipeline/Stage rewrite).
//
// SDXL UNet / Z-Image S3-DiT / Flux2 DiT / LoRA / per-checkpoint VAE
// adapters are NOT here — those load paths live inside the Pipeline
// objects today and only become standalone in Step 1.C when Stage
// builders own the load directly.

#pragma once

#include "foxburrow/model.hpp"

namespace foxburrow {

class TaggerModel : public Model {
public:
    TaggerModel(ModelRef ref, std::filesystem::path path);
    std::size_t vram_cost_weights(const Gpu& g, c10::ScalarType dtype) const override;
    std::size_t host_pinned_cost() const override;
    void load_to(Gpu& g, c10::ScalarType dtype) override;
    void unload_from(Gpu& g) override;
    bool resident_on(const Gpu& g) const override;
    static void register_factory();
};

class BgremoverModel : public Model {
public:
    BgremoverModel(ModelRef ref, std::filesystem::path path);
    std::size_t vram_cost_weights(const Gpu& g, c10::ScalarType dtype) const override;
    std::size_t host_pinned_cost() const override;
    void load_to(Gpu& g, c10::ScalarType dtype) override;
    void unload_from(Gpu& g) override;
    bool resident_on(const Gpu& g) const override;
    static void register_factory();
};

// JoyCaption VLM. The VLMCache today exposes only a single hardcoded
// model name (kModelName = "joycaption-beta-one-nf4") — the adapter
// honours that contract; resolve() returns nullptr for any other
// label.
class VlmModel : public Model {
public:
    VlmModel(ModelRef ref, std::filesystem::path path);
    std::size_t vram_cost_weights(const Gpu& g, c10::ScalarType dtype) const override;
    std::size_t host_pinned_cost() const override;
    void load_to(Gpu& g, c10::ScalarType dtype) override;
    void unload_from(Gpu& g) override;
    bool resident_on(const Gpu& g) const override;
    static void register_factory();
};

// Register all auxiliary adapters with Models::instance(). Call once
// at daemon startup (after Models::init).
void register_all_aux_model_factories();

}  // namespace foxburrow
