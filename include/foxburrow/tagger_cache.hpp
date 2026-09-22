#pragma once

#include "foxburrow/residency.hpp"
#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/hydra35.hpp"
#include "foxburrow/jtp3.hpp"
#include "foxburrow/tagger.hpp"

#include <torch/torch.h>

#include <filesystem>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace foxburrow {

class ModelBase;
class Weights;
class Gpu;

struct PreparedTaggerInput {
    torch::Tensor image;
    torch::Tensor coordinates;
    torch::Tensor valid;
    int grid_height = 0, grid_width = 0;
};

// Polymorphic tagger handle — wraps either a JTP_PILOT2 (SigLIP1 + GatedHead)
// or a JTP-3 Hydra (SigLIP2 NaFleX + HydraPool). The HTTP layer holds one of
// these without caring which architecture is inside.
class Tagger {
public:
    virtual ~Tagger() = default;
    virtual const std::vector<std::string>& tags() const = 0;
    virtual const std::string& architecture() const = 0;

    // Run inference on a [H, W, C] uint8 image (RGBA or RGB). Returns a 1-D
    // [num_classes] CPU float32 tensor of probabilities (sigmoid applied).
    torch::Tensor forward_image(const torch::Tensor& image, torch::Device device, c10::ScalarType);
    virtual PreparedTaggerInput prepare_image(const torch::Tensor& image) const = 0;
    virtual torch::Tensor forward_prepared(const PreparedTaggerInput& input, torch::Device device) = 0;

    // Total parameter bytes resident on the GPU. Used to size the load
    // footprint and to report per-device tagger residency.
    virtual std::size_t parameter_bytes() const { return bytes_; }
    virtual torch::nn::Module& module() = 0;
    virtual std::shared_ptr<Tagger> make_structure() const = 0;
    void restore(const Weights& source, torch::Device device);
protected:
    std::size_t bytes_ = 0;
};

// PILOT2 wrapper (CLI-tested via test_tagger).
class PILOT2Tagger : public Tagger {
public:
    PILOT2Tagger(LoadedTagger&& inner);
    const std::vector<std::string>& tags() const override { return tags_; }
    const std::string& architecture() const override { return arch_; }
    PreparedTaggerInput prepare_image(const torch::Tensor& image) const override;
    torch::Tensor forward_prepared(const PreparedTaggerInput&, torch::Device) override;
    torch::nn::Module& module() override { return *model_; }
    std::shared_ptr<Tagger> make_structure() const override;
private:
    SigLIPViTTagger model_;
    std::vector<std::string> tags_;
    std::string arch_ = "jtp_pilot2";
};

// JTP-3 Hydra wrapper (CLI-tested via test_jtp3).
class JTP3Tagger : public Tagger {
public:
    JTP3Tagger(LoadedJTP3&& inner);
    const std::vector<std::string>& tags() const override { return tags_; }
    const std::string& architecture() const override { return arch_; }
    PreparedTaggerInput prepare_image(const torch::Tensor& image) const override;
    torch::Tensor forward_prepared(const PreparedTaggerInput&, torch::Device) override;
    torch::nn::Module& module() override { return *model_; }
    std::shared_ptr<Tagger> make_structure() const override;
private:
    NaFlexViTHydra model_;
    std::vector<std::string> tags_;
    std::string arch_ = "jtp3_hydra";
};

// Hydra 3.5 wrapper (+rr_hydra2 head). Scores are plain sigmoid(logit) —
// 3.5's own calibration axis — with NO JTP-3-style 2σ−1 rescale, so a
// caller's threshold is interpreted in 3.5's convention.
class Hydra35Tagger : public Tagger {
public:
    Hydra35Tagger(LoadedHydra35&& inner);
    const std::vector<std::string>& tags() const override { return tags_; }
    const std::string& architecture() const override { return arch_; }
    PreparedTaggerInput prepare_image(const torch::Tensor& image) const override;
    torch::Tensor forward_prepared(const PreparedTaggerInput&, torch::Device) override;
    torch::nn::Module& module() override { return *model_; }
    std::shared_ptr<Tagger> make_structure() const override;
private:
    Hydra35 model_;
    std::vector<std::string> tags_;
    std::string arch_ = "hydra35";
};

// Process-wide cache of loaded tagger models, one per (model_name, device).
// Lazy-loaded on first use. Picks the right architecture by inspecting the
// directory layout:
//   <dir>/<name>/model.safetensors + tags.json       → PILOT2 (legacy layout)
//   <dir>/<name>/jtp-3-hydra.safetensors             → JTP-3
//   <dir>/<name>/*.safetensors with naflex metadata  → JTP-3
class TaggerCache {
public:
    // Total tagger bytes resident on `device` (0 if none). Used as a
    // residency proxy (TaggerModel::resident_on).
    std::size_t bytes_on_device(torch::Device device) const;

    void set_dirs(std::vector<std::filesystem::path> dirs);
    std::vector<std::filesystem::path> dirs() const;

    std::vector<std::string> available_names() const;

    std::shared_ptr<ModelBase> prepare(const std::string& name);
    // True when prepare(name) will not read the disk: the master is pooled or
    // a peer is producing it. Answers from the key this cache last prepared
    // for the name (the content digest needs the files), so a name never
    // prepared since boot is cold.
    bool is_warm(const std::string& name) const;

    // Acquire the prepared source's independently placed device copy.
    // Throws if not found.
    std::shared_ptr<Tagger> get(const std::string& name, torch::Device device,
                                c10::ScalarType dtype = c10::kHalf);

    // Per-device pinning — pinned (name, device) pairs are marked
    // non-evictable in the GpuLedger. Wired from each
    // GpuConfig::pinned_models at startup.
    void pin_model(const std::string& name, torch::Device device);
    bool is_pinned(const std::string& name, torch::Device device) const;

private:
    mutable std::shared_mutex meta_mu_;
    std::vector<std::filesystem::path> dirs_;
    std::unordered_set<std::string> pinned_;   // "name|device" keys
    std::unordered_map<std::string, ContentKey> prepared_keys_;   // name -> last pooled key
};

TaggerCache& global_tagger_cache();
PreparedTaggerInput prepare_tagger_image(const std::shared_ptr<ModelBase>& prepared,
    const torch::Tensor& image);
StageResourcePlan tagger_resource_plan(const std::shared_ptr<ModelBase>& prepared,
    const Gpu& card, std::int64_t image_height, std::int64_t image_width);

}  // namespace foxburrow
