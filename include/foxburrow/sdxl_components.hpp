#pragma once

// SDXL text encoders as poolable content-keyed models.
//
// Replaces the two ComponentModuleCache<T> instances that used to live in
// component_manager.cpp. Identity is the CHECKPOINT'S PAYLOAD, not the
// requesting checkpoint's label -- an SDXL finetune that ships a re-serialised
// text encoder gets its own master, and the (rare) shared one is shared.
//
// The master here is a device-copy holder: the host-side weights live in the
// SDXLCheckpoint that Cache<Checkpoint> owns, so host_bytes() is 0 and these
// are not charged to a RAM pool.

#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#include <c10/core/ScalarType.h>

#include "foxburrow/content_key.hpp"
#include "foxburrow/model_base.hpp"
#include "foxburrow/sdxl_checkpoint.hpp"
#include "foxburrow/clip_g.hpp"
#include "foxburrow/clip_l.hpp"

namespace foxburrow {

class Gpu;

// One master per (payload, dtype) for a single encoder slot.
template <class Encoder>
class ClipModel final : public Model<Encoder> {
public:
    ClipModel(ContentKey key, std::string label, c10::ScalarType dtype, double evict_priority,
              std::shared_ptr<const SDXLCheckpoint> ckpt_pin, const char* subkind);

    std::size_t host_bytes() const noexcept override { return 0; }
    double      evict_priority() const noexcept { return evict_priority_; }

    const std::string& label() const noexcept { return label_; }
    c10::ScalarType    dtype() const noexcept { return dtype_; }

protected:
    DeviceCopy materialise(Gpu& g) override;

private:
    std::string                           label_;
    c10::ScalarType                       dtype_;
    double                                evict_priority_;
    std::shared_ptr<const SDXLCheckpoint> ckpt_pin_;
    const char*                           subkind_;
};

using ClipLModel = ClipModel<CLIPLEncoder>;
using ClipGModel = ClipModel<CLIPGEncoder>;

// Content-keyed store for one encoder slot. Single-flight per key, like the
// ComponentModuleCache it replaces.
template <class Encoder>
class ClipStore {
public:
    std::shared_ptr<ClipModel<Encoder>> get_or_produce(
        const ContentKey& key, const std::string& label, c10::ScalarType dtype,
        double evict_priority, const std::shared_ptr<const SDXLCheckpoint>& ckpt,
        const char* subkind);

    void drop(const ContentKey& key);

private:
    std::mutex                                                                  mu_;
    std::unordered_map<ContentKey, std::shared_ptr<ClipModel<Encoder>>, ContentKeyHash> models_;
};

ClipStore<CLIPLEncoder>& clip_l_store();
ClipStore<CLIPGEncoder>& clip_g_store();

}  // namespace foxburrow
