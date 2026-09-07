#pragma once

#include "foxburrow/component_id.hpp"
#include "foxburrow/model_base.hpp"
#include "foxburrow/model_cache.hpp"
#include "foxburrow/model_source.hpp"
#include "foxburrow/weight_source.hpp"
#include "foxburrow/weights.hpp"

#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace foxburrow {

// A LoRA's delta tensors, IN RAM WE OWN, in the [cache-N] pool.
//
// This is what a resolved LoRA is now: a Weights bag read from the file ONCE
// (file closed before this publishes), keyed by content, budgeted and LRU'd by
// the same pool as its family's checkpoints ("sdxl-loras" / "ltx-loras" ...,
// or the family's own pool by the implicit sub-role claim). Every applier --
// SDXL bake, LTX at-output, H3 at-output, Z-Image per-block -- reads it
// through a WeightSource, exactly as it would read a file.
//
// It replaces `shared_ptr<SafetensorsFile>` in every LoRA stack. That object
// was opened per LoRA per stage in the dispatcher and captured into the SDXL
// bake closure that the master stores forever -- 478 of maltose's 1,022 open
// descriptors were LoRA files pinned that way, and once SafetensorsFile
// became a full RAM read that same retention became ~gigabytes of duplicate
// host memory per baked variant. A LoRA is a small, hot, heavily re-requested
// asset; it belongs in the RAM cache with an identity, not re-read per stage
// and not pinned per closure.
//
// Host-only: no device copy exists (appliers upload what they need per call),
// so the device-side ModelBase surface is honestly empty here.
class LoraMasterModel final : public ModelBase {
public:
    LoraMasterModel(ContentKey key, std::string label, Weights bag)
        : ModelBase(std::move(key)), label_(std::move(label)),
          bag_(std::make_shared<const Weights>(std::move(bag))) {}

    // ADOPT an existing bag instead of copying one. The fp8 weight disk cache
    // returns a shared_ptr that its caller also holds as the component's master;
    // sharing it means the pool entry and that master are one object, which is
    // what the capture path above already gets for free by moving.
    LoraMasterModel(ContentKey key, std::string label,
                    std::shared_ptr<const Weights> bag)
        : ModelBase(std::move(key)), label_(std::move(label)), bag_(std::move(bag)) {}

    const std::string& label() const noexcept { return label_; }
    std::shared_ptr<const Weights> bag() const noexcept { return bag_; }

    // ---- host accounting: this IS the pool's charge for a LoRA ----------
    [[nodiscard]] std::size_t host_bytes() const noexcept override { return bag_->bytes(); }
    void for_each_host_alloc(
        const std::function<void(const void*, std::size_t)>& fn) const override {
        fn(bag_.get(), bag_->bytes());
    }
    [[nodiscard]] std::string alloc_owner_name() const override { return "lora:" + label_; }

    // ---- device surface: none. A LoRA has no resident device copy of its
    // own; the applier that reads it puts the delta where it needs it. ----
    DeviceCopy& on(Gpu&, int = 0) override {
        throw std::logic_error("LoraMasterModel::on: LoRAs have no device copy");
    }
    DeviceCopy copy_on(Gpu&, int = 0) override { return {}; }
    void drop_from(Gpu&) override {}
    [[nodiscard]] bool resident_on(const Gpu&) const noexcept override { return false; }
    [[nodiscard]] std::size_t device_bytes_on(const Gpu&) const noexcept override { return 0; }
    [[nodiscard]] std::uint64_t device_token_on(const Gpu&) const noexcept override { return 0; }
    [[nodiscard]] std::size_t holders_on(const Gpu&) const noexcept override { return 0; }
    bool drop_copy_idx(int) override { return false; }

private:
    std::string                    label_;
    std::shared_ptr<const Weights> bag_;
};

// One RESOLVED LoRA in a stack: its RAM bag + the user's scale.
struct ResolvedLora {
    std::shared_ptr<const Weights> bag;
    float                          scale = 1.0f;
    std::string                    name;   // registry name, for logs and rows
    std::filesystem::path          path;   // for labels / content identity only
    WeightSource source() const { return WeightSource(*bag); }
};
using LoraStack = std::vector<ResolvedLora>;

// Fetch (or read once and cache) the LoRA at `path` for family `family_str`
// ("sdxl", "ltx", "h3", "zimage", "anima", ...). Reads the whole file into an
// owned Weights bag under the model loader gate, publishes it into the family's
// LoRA pool, and returns the shared bag. Subsequent calls for the same content
// hit the pool. The SafetensorsFile is transient inside this call.
std::shared_ptr<const Weights> lora_master(const std::filesystem::path& path,
                                           const std::string& family_str,
                                           const std::string& name);

// Preserve the pool owner through a job's preparation. cached_only never hashes,
// reads tensor bytes or waits for an in-flight producer; a miss returns null.
std::shared_ptr<LoraMasterModel> lora_master_handle(const std::filesystem::path& path,
    const std::string& family_str, const std::string& name, bool cached_only = false);

}  // namespace foxburrow
