#pragma once

#include "foxburrow/residency.hpp"
#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/hydra35.hpp"
#include "foxburrow/jtp3.hpp"
#include "foxburrow/tagger.hpp"

#include <torch/torch.h>

#include <c10/cuda/CUDAStream.h>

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
// THE CARD'S TAGGER SEAT (see Gpu, "THE CARD'S TAGGER").
//
// What the standing reservation of `prepared` on `card` holds: its weights,
// and the working memory of one tag job of the largest input the burrow
// reads. From the tagger's own resource plans at the inputs that make them
// largest, never a constant.
fb::VmmSpace::ExecutionBudget tagger_seat_budget(const std::shared_ptr<ModelBase>& prepared,
    const Gpu& card);
// THE SEAT'S PLAN, made by tagger_seat_budget: the plan every tag job on this
// card commits (Gpu::claim_tag_stage), so a tag job is never planned. Every
// token grid a picture can make runs the same operators at the same
// geometries (the NaFlex sequence is padded to its whole length; only the
// position embedding's resize differs), so the plan of the grid with the most
// working memory, each byte field raised to its largest over every grid,
// serves every picture and is the seat's budget. The plan of the card's
// seat once a load under it has succeeded (load_seated_tagger); null before
// that, and from when the card sizes its seat again until the next load.
std::shared_ptr<const StageResourcePlan> tagger_seat_plan(const Gpu& card);
// Every card's seat record dropped (main's teardown, once every stage has stopped and before the deferred
// releases settle): the prepared tagger a record holds through its plan is freed while CUDA certainly lives,
// not left to the order statics are destroyed in.
void release_tagger_seats() noexcept;
// Whether the card's last seat was sized for this tagger source (its payload
// digest): a held seat is kept for a source that has not changed, without
// sizing it again.
bool tagger_seat_sized_for(const Gpu& card, const ModelBase& prepared);
// Loads the tagger into the reservation the card has claimed
// (Gpu::claim_tagger_seat) and runs one forward of the largest input on
// `stream` (the picture whose plan tagger_seat_budget found to hold the most
// working memory), so that the weights and the working memory are both on
// the card, and known to work there, before the card is counted as a tagger.
// On the tagger lane's thread. Throws on any failure; the caller takes what
// reached the card off again and KEEPS the seat (Gpu::tagger_load_failed).
void load_seated_tagger(Gpu& card, const std::shared_ptr<ModelBase>& prepared,
    c10::cuda::CUDAStream stream);
// Unloads the card's tagger and closes its workspace pool. On the tagger
// lane's thread, with no tag job on the card: when the seat leaves
// (Gpu::begin_tagger_leave), and after a load that failed, to take off what
// reached the card. True: nothing of the tagger is on the card; a seat that
// is leaving is then released by the caller. False: the unload was declined,
// the weights are still on the card (pinned as before) and the seat, which
// pays for them, is kept (Gpu::tagger_leave_declined when it was leaving).
[[nodiscard]] bool unload_seated_tagger(Gpu& card);

}  // namespace foxburrow
