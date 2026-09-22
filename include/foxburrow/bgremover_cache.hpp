#pragma once

#include "foxburrow/residency.hpp"
#include "foxburrow/birefnet.hpp"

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
struct StageResourcePlan;
class Gpu;
StageResourcePlan bgremover_resource_plan(const std::shared_ptr<ModelBase>& prepared, const Gpu& card);

// Process-wide cache of loaded background-remover models. Currently the only
// supported architecture is BiRefNet (RMBG-2.0). Models are discovered by
// directory layout:
//   <root>/<name>/model.safetensors    (BiRefNet single-file)
// Lazy-loaded on first /bgremove request; one copy per (name, device).
class BgremoverCache {
public:
    // Total bgremover bytes resident on `device` (0 if none). Used as a
    // residency proxy (BgremoverModel::resident_on).
    std::size_t bytes_on_device(torch::Device device) const;

    void set_dirs(std::vector<std::filesystem::path> dirs);
    std::vector<std::filesystem::path> dirs() const;

    // Names of all discoverable bgremover models.
    std::vector<std::string> available_names() const;

    // CPU preparation resolves and admits the immutable source and transforms.
    std::shared_ptr<ModelBase> prepare(const std::string& name,
                                      c10::ScalarType dtype = c10::kHalf);
    // True when prepare(name) will not read the disk: pooled, or a peer is
    // producing it. Keyed by what this cache last prepared for the name.
    bool is_warm(const std::string& name) const;

    // GPU access consumes this stage's prepared owner and returns an owning copy.
    std::shared_ptr<LoadedBiRefNet> get(const std::string& name, torch::Device device,
                                        c10::ScalarType dtype = c10::kHalf);

    void pin_model(const std::string& name, torch::Device device);
    bool is_pinned(const std::string& name, torch::Device device) const;

private:
    // GPU-resident load/register/evict bookkeeping (single-flight + register-
    // Residency + single-flight belong to ModelPool + Model<LoadedBiRefNet>
    // now; what remains here is disk inventory and pin state.

    mutable std::shared_mutex meta_mu_;
    std::vector<std::filesystem::path> dirs_;
    std::unordered_set<std::string> pinned_;
    std::unordered_map<std::string, ContentKey> prepared_keys_;   // name -> last pooled key
};

BgremoverCache& global_bgremover_cache();

}  // namespace foxburrow
