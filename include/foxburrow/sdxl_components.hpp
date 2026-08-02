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
#include <utility>
#include <vector>

#include <c10/core/ScalarType.h>

#include "foxburrow/content_key.hpp"
#include "foxburrow/model_base.hpp"
#include "foxburrow/sdxl_checkpoint.hpp"
#include "foxburrow/clip_g.hpp"
#include "foxburrow/clip_l.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/unet.hpp"

namespace foxburrow {

class Gpu;

// One master per (payload, dtype) for a single encoder slot.
template <class Encoder>
class ClipModel final : public Model<Encoder> {
public:
    ClipModel(ContentKey key, std::string label, c10::ScalarType dtype, double evict_priority,
              std::shared_ptr<const SDXLCheckpoint> ckpt_pin, const char* subkind);

    std::size_t host_bytes() const noexcept override { return 0; }
    // INNER refcount: callers adopt the Encoder holder out of the copy, so the
    // outer pointer stays unique and Model<>'s generic reading would report zero
    // holders mid-forward. See inner_holders_of.
    [[nodiscard]] std::size_t holders_on(const Gpu& g) const noexcept override {
        return inner_holders_of<Encoder>(this->try_copy_on(g));
    }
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

    // Erase masters that nothing is using and that hold no device copy.
    //
    // These stores only ever INSERT, and every master owns a
    // shared_ptr<const SDXLCheckpoint> so it can re-materialise after eviction.
    // That pin outlives the checkpoint pool's own accounting: evict_to_fit_
    // debits host_bytes() and reports the RAM reclaimed while the immortal
    // masters still reference the bag, so after cycling N checkpoints RSS is
    // ~N x bag size while /caches shows the pool inside its budget. Distinct
    // bake signatures multiply it and pin their whole LoRA file set too, on a
    // keyspace this header itself calls unbounded.
    //
    // Called from the checkpoint pool's on_evict. The two conditions make it
    // safe: use_count()==1 means only this store holds the master, and no
    // resident copy means nothing on any card is serving from it — so it is
    // pure host ballast. Anything in use is untouched, and a later request
    // simply re-produces it.
    std::size_t sweep_unreferenced();

private:
    std::mutex                                                                  mu_;
    std::unordered_map<ContentKey, std::shared_ptr<ClipModel<Encoder>>, ContentKeyHash> models_;
};

ClipStore<CLIPLEncoder>& clip_l_store();
ClipStore<CLIPGEncoder>& clip_g_store();

// ---------------------------------------------------------------------------
// UNet, clean or LoRA-baked.
//
// A bake mutates the weights irreversibly, so a baked variant is a DIFFERENT
// model with its own key -- base payload + the canonical stack signature -- not
// a mutation applied on top of the clean master. That is what lets two LoRA
// stacks stay resident at once: today ComponentManager sees the sig change and
// logs "reloading clean + rebaking", paying a full ~5 GiB reload plus a ~2.1 s
// bake EVERY time the stack flips. Keyed variants make the second visit a
// resident hit.
//
// Baked variants carry evict_priority 0.10 (they are first out under pressure)
// and an unbounded keyspace, so they must never live in a `forever` pool.
//
// At-output LoRA is deliberately NOT part of the key: it is derived state on a
// device copy with replace-per-slot semantics, and keying on it would give two
// stacks two resident 5 GiB copies where they can share one.
class UnetModel final : public Model<SDXLUNet> {
public:
    using BakeStack = std::vector<std::pair<std::shared_ptr<SafetensorsFile>, float>>;

    UnetModel(ContentKey key, std::string label, c10::ScalarType dtype, double evict_priority,
              std::shared_ptr<const SDXLCheckpoint> ckpt_pin,
              BakeStack bake_stack, std::string bake_sig);

    std::size_t host_bytes() const noexcept override { return 0; }
    // INNER refcount — see ClipModel above and inner_holders_of.
    [[nodiscard]] std::size_t holders_on(const Gpu& g) const noexcept override {
        return inner_holders_of<SDXLUNet>(this->try_copy_on(g));
    }

    const std::string& label() const noexcept { return label_; }
    const std::string& bake_sig() const noexcept { return bake_sig_; }

protected:
    DeviceCopy materialise(Gpu& g) override;

private:
    std::string                           label_;
    c10::ScalarType                       dtype_;
    double                                evict_priority_;
    std::shared_ptr<const SDXLCheckpoint> ckpt_pin_;
    BakeStack                             bake_stack_;
    std::string                           bake_sig_;
};

class UnetStore {
public:
    // `bake_sig` empty => the clean UNet.
    std::shared_ptr<UnetModel> get_or_produce(
        const ContentKey& key, const std::string& label, c10::ScalarType dtype,
        double evict_priority, const std::shared_ptr<const SDXLCheckpoint>& ckpt,
        const UnetModel::BakeStack& bake_stack, const std::string& bake_sig);

    // See ClipStore::sweep_unreferenced. A UnetModel pins the checkpoint bag AND
    // every LoRA SafetensorsFile in its bake stack, so an immortal one here is
    // the most expensive version of that leak.
    std::size_t sweep_unreferenced();

private:
    std::mutex                                                            mu_;
    std::unordered_map<ContentKey, std::shared_ptr<UnetModel>, ContentKeyHash> models_;
};

UnetStore& unet_store();

// Identity of a UNet variant: base weights + what is baked into them.
ContentKey unet_content_key(const ComponentPayloadHash& unet_payload,
                            const std::string& bake_sig,
                            c10::ScalarType dtype,
                            const std::string& label);

// ---------------------------------------------------------------------------
// The materialised SDXL checkpoint as a poolable HOST master.
//
// This is what `Cache<Checkpoint>` holds today and what has to move into a
// ModelPool for `[cache-N] size_gib` to govern anything: every device-copy
// master (CLIP, UNet, VAE) reports host_bytes() == 0 precisely because the host
// weights live here.
//
// Host-only by construction -- the four Weights bags are read to BUILD device
// copies, they are never themselves a device copy. See HostOnlyModel for why
// on() throws rather than returning an empty one.
class SdxlCheckpointModel final : public HostOnlyModel {
public:
    // Holds the BASE type: SDXL checkpoints and Anima's baked-DiT bags both
    // live here, as they both did in Cache<Checkpoint>. Readers that need a
    // family-specific field dynamic_cast, which is what the status endpoint
    // already did.
    SdxlCheckpointModel(ContentKey key, std::shared_ptr<const Checkpoint> ckpt)
        : HostOnlyModel(std::move(key)), ckpt_(std::move(ckpt)) {}

    // Materialised bag: unet + clip_l + clip_g + optional vae. Deliberately not
    // the on-disk file size -- the safetensors file is closed before the
    // checkpoint publishes, so file bytes would budget memory nobody holds.
    [[nodiscard]] std::size_t host_bytes() const noexcept override {
        return ckpt_ ? ckpt_->bytes() : 0;
    }

    [[nodiscard]] const std::shared_ptr<const Checkpoint>& checkpoint() const noexcept {
        return ckpt_;
    }
    // The status endpoint's warm_baked reads THIS, not the key: a baked
    // variant's key stem collapses to the clean stem, so the sig is the only
    // thing that distinguishes them on the wire.
    // SDXL only -- the field lives on SDXLCheckpoint, not the base. Empty for a
    // non-SDXL master, which is what the status endpoint wants: it advertises
    // SDXL warm_baked and skips everything else.
    [[nodiscard]] const std::string& baked_lora_sig() const noexcept {
        static const std::string kEmpty;
        auto* s = dynamic_cast<const SDXLCheckpoint*>(ckpt_.get());
        return s ? s->baked_lora_sig : kEmpty;
    }

private:
    std::shared_ptr<const Checkpoint> ckpt_;
};

// Pooled replacement for `Cache<Checkpoint>::get_or_load`.
//
// RETURN TYPE IS PRESERVED ON PURPOSE. Callers keep receiving the same
// shared_ptr they always did, so the store moves into ModelPool without the
// handle type rippling through the dispatcher, the bake path,
// ComponentManager::bind and Anima's baked_cache. That is what turns a
// handle-type migration into a store swap.
//
// `bake_sig` empty = the clean checkpoint; a non-empty canonical stack sig
// gives the baked variant its own key, its own pool entry and its own
// eviction priority.
//
// Goes through get_or_produce_gated, NOT get_or_produce: this produce parses a
// multi-GiB safetensors off disk and must hold a model_loader_gate permit while
// it does, exactly as Cache<T> did.
using SdxlCheckpointLoader =
    std::function<std::shared_ptr<const Checkpoint>(std::function<void()>)>;

// Family-parameterised: SDXL checkpoints AND Anima's baked-DiT bags share this
// store, exactly as they shared Cache<Checkpoint>. `family` decides which pool
// the master is charged to, so an Anima bake can never be evicted by SDXL
// traffic accounting.
std::shared_ptr<const Checkpoint> load_checkpoint_pooled(
    ModelFamily                  family,
    const std::filesystem::path& base_path,
    const std::string&           bake_sig,
    const SdxlCheckpointLoader&  loader);

// Presence check WITHOUT producing -- Anima's baked-DiT path asks "is the host
// bag already there?" before deciding to re-capture from VRAM. Returns null on
// a miss; never runs a loader and never takes a gate permit.
std::shared_ptr<const Checkpoint> get_checkpoint_pooled_if_present(
    ModelFamily                  family,
    const std::filesystem::path& base_path,
    const std::string&           bake_sig);

inline std::shared_ptr<const Checkpoint> load_sdxl_checkpoint_pooled(
    const std::filesystem::path& base_path,
    const std::string&           bake_sig,
    const SdxlCheckpointLoader&  loader) {
    return load_checkpoint_pooled(ModelFamily::SDXL, base_path, bake_sig, loader);
}

}  // namespace foxburrow
