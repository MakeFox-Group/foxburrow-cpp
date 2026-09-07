#pragma once

// SDXL text encoders as poolable content-keyed models.
//
// Replaces the two ComponentModuleCache<T> instances that used to live in
// component_manager.cpp. Identity is the CHECKPOINT'S PAYLOAD, not the
// requesting checkpoint's label -- an SDXL finetune that ships a re-serialised
// text encoder gets its own master, and the (rare) shared one is shared.
//
// These masters OWN their host slice (ModelBase::master_) and live in ModelPool
// like every other family, so each charges its own bytes and can be evicted
// independently. They used to be device-copy holders reporting host_bytes() == 0,
// with the weights owned by an SDXLCheckpoint bag that could only be dropped
// whole -- plan defect D2.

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

class Weights;

class Gpu;

// One spelling for the residency payload of a GPU-baked UNet. Host-baked
// checkpoints supply their actual changed payload with an empty GPU signature.
ComponentPayloadHash sdxl_unet_residency_payload(
    const ComponentPayloadHash& clean, const std::string& gpu_bake_sig);

// One master per (payload, dtype) for a single encoder slot.
template <class Encoder>
class ClipModel final : public Model<Encoder> {
public:
    ClipModel(ContentKey key, std::string label, c10::ScalarType dtype, double evict_priority,
              std::shared_ptr<const SDXLCheckpoint> ckpt_pin, const char* subkind);

    // host_bytes() is Model<>'s amortised default now: this master OWNS its
    // CLIP slice (ModelBase::master_) rather than pinning the whole checkpoint
    // bag, so it charges real RAM and can be evicted without taking the UNet
    // beside it. It used to hard-return 0 because the bag was the only owner.
    //
    // INNER refcount: callers adopt the Encoder holder out of the copy, so the
    // outer pointer stays unique and Model<>'s generic reading would report zero
    // holders mid-forward. See inner_holders_of.
    [[nodiscard]] std::size_t holders_on(const Gpu& g) const noexcept override {
        return inner_holders_of<Encoder>(this->try_copy_on(g));
    }
    double      evict_priority() const noexcept { return evict_priority_; }

    const std::string& label() const noexcept { return label_; }
    c10::ScalarType    dtype() const noexcept { return dtype_; }

    // ONE key space (mirrors ComponentModel's override): the owner name is
    // the residency composition from the registration strings, so Ledger
    // lookups keyed by residency tenants ('label.clip_l') hit these
    // components instead of missing on the enum spelling.
    [[nodiscard]] std::string alloc_owner_name() const override {
        return component_tenant(label_, subkind_);
    }

protected:
    DeviceCopy materialise(Gpu& g) override;

private:
    std::string                           label_;
    c10::ScalarType                       dtype_;
    double                                evict_priority_;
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


    // No map and no mutex: masters live in ModelPool now, under its budget,
    // its LRU and its single-flight latch. This class is just the typed door.
};

ClipStore<CLIPLEncoder>& clip_l_store();
ClipStore<CLIPGEncoder>& clip_g_store();

// ---------------------------------------------------------------------------
// UNet, clean or LoRA-baked.
//
// A bake mutates the weights irreversibly, so a baked variant is a DIFFERENT
// model with its own key -- base payload + the canonical stack signature -- not
// a mutation applied on top of the clean master. That is what lets two LoRA
// stacks stay resident at once: today SdxlComponentOwner sees the sig change and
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
    using BakeStack = std::vector<std::pair<std::shared_ptr<const Weights>, float>>;

    UnetModel(ContentKey key, std::string label, c10::ScalarType dtype, double evict_priority,
              std::shared_ptr<const SDXLCheckpoint> ckpt_pin,
              BakeStack bake_stack, std::string bake_sig);

    // host_bytes() is Model<>'s amortised default — see ClipModel.
    // INNER refcount — see ClipModel above and inner_holders_of.
    [[nodiscard]] std::size_t holders_on(const Gpu& g) const noexcept override {
        return inner_holders_of<SDXLUNet>(this->try_copy_on(g));
    }

    const std::string& label() const noexcept { return label_; }
    const std::string& bake_sig() const noexcept { return bake_sig_; }

    // ONE key space — see ClipModel above; a UNet's subkind is always
    // 'unet', the same string residency registers.
    [[nodiscard]] std::string alloc_owner_name() const override {
        return component_tenant(label_, "unet");
    }

protected:
    DeviceCopy materialise(Gpu& g) override;

private:
    std::string                           label_;
    c10::ScalarType                       dtype_;
    double                                evict_priority_;
    // Captured at construction rather than read back off the bag: this master no
    // longer pins the checkpoint, and the ledger entry needs the clean payload to
    // derive its own (clean, or clean+":bake:"+sig for a baked variant).
    ComponentPayloadHash                  unet_payload_{};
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


    // No map and no mutex -- see ClipStore.
};

UnetStore& unet_store();

// Identity of a UNet variant: base weights + what is baked into them.
ContentKey unet_content_key(const ComponentPayloadHash& unet_payload,
                            const std::string& bake_sig,
                            c10::ScalarType dtype,
                            const std::string& label);

// The bytes a UNet will ACTUALLY transfer to `dev`, when that is knowable:
// the pooled fp8 master's size if this checkpoint has been promoted for this
// card's architecture, else 0 meaning "nothing measured — use your own bag".
//
// Reservation sizing must not read the CLEAN checkpoint bag once fp8 is in
// play. Measured on the glucose 5070: sdxl_ckpt_->unet->bytes() is 4897 MiB
// (bf16) while the bag that actually lands is 3204.9 MiB, so every UNet load
// reserved 1693 MiB it did not need and evicted the VAE and CLIPs to get it —
// which is what then made them reload. Same class of error as the slot carve
// that sized an fp8 module at the inference dtype.
std::size_t unet_fp8_master_bytes(const ContentKey& clean_key,
                                  const torch::Device& dev);

// THE ONE SPELLING of the clean fp8 UNet's tenant name (round-6 audit). A
// clean fp8 UNet's residency row and arena slot carry the fp8 master bag's
// label, "unet-fp8:<label>", NOT component_tenant(label, "unet") — the bare
// name is used only for baked stacks (fill_tenant) and the bf16 path.
// ensure_vram_for_stage's by-name pin/guard resolved the bare name and was
// therefore inert for every clean fp8 UNet on the fleet (false DISPLACED
// warns, warm copy unpinned across make_room). Both sides now derive the
// string here so the two spellings cannot drift.
inline std::string unet_fp8_tenant(const std::string& label) {
    return "unet-fp8:" + label;
}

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
    // The FULL bag -- what this checkpoint costs. Sharing is handled by the pool
    // deduping ALLOCATIONS (for_each_host_alloc), not by each entry guessing its
    // share, so this can stay the honest per-entry answer.
    [[nodiscard]] std::size_t host_bytes() const noexcept override {
        return ckpt_ ? ckpt_->bytes() : 0;
    }

    // The four slices, by identity. A CLIP or UNet master carved out of this bag
    // reports the SAME pointer, so the pool counts those bytes exactly once no
    // matter how many entries hold them.
    void for_each_host_alloc(
        const std::function<void(const void*, std::size_t)>& fn) const override {
        auto* sd = dynamic_cast<const SDXLCheckpoint*>(ckpt_.get());
        if (!sd) { if (ckpt_) fn(ckpt_.get(), ckpt_->bytes()); return; }
        for (const auto* w : {&sd->unet, &sd->clip_l, &sd->clip_g, &sd->vae})
            if (*w) fn(w->get(), (*w)->bytes());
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
// SdxlComponentOwner::bind and Anima's baked_cache. That is what turns a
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

// Family-parameterised, though SDXL is now the only family that bags. Anima's
// baked-DiT bag used to share this store; it became a ComponentModel host master
// instead, since a per-file bag beside a per-component master charges the same
// bytes to two pools. `family` decides which pool the master is charged to and
// stays parameterised because that is the property a future bag would need --
// not because one exists.
//
// get_checkpoint_pooled_if_present() was deleted with the Anima bag: it existed
// so that path could ask "is the host bag already there?" before re-capturing
// from VRAM, and the generic master answers that question itself.
std::shared_ptr<const Checkpoint> load_checkpoint_pooled(
    ModelFamily                  family,
    const std::filesystem::path& base_path,
    const std::string&           bake_sig,
    const SdxlCheckpointLoader&  loader);

// The SAME produce, returning the POOL'S OWN handle (the SdxlCheckpointModel
// master) instead of the inner Checkpoint. This is what a job holds for its
// lifetime (Job::add_hold): the pool's never-evict-a-held-master rule tests the
// master's use_count, and the inner pointer the pipeline keeps does not move it.
// load_checkpoint_pooled is this plus `->checkpoint()`.
std::shared_ptr<ModelBase> load_checkpoint_pooled_master(
    ModelFamily                  family,
    const std::filesystem::path& base_path,
    const std::string&           bake_sig,
    const SdxlCheckpointLoader&  loader);

// The pool key a checkpoint masters under: (family, clean-or-bake subkind, stem)
// + digest(full_file_digest + ":ckpt:" + resolved_bake_sig). Verified file
// digests are memoized by file version, so unchanged warm probes perform no
// model-data reads. Exposed for the host warmer + claim gate.
ContentKey sdxl_checkpoint_pool_key(ModelFamily family,
                                    const std::filesystem::path& base_path,
                                    const std::string& bake_sig);

inline std::shared_ptr<const Checkpoint> load_sdxl_checkpoint_pooled(
    const std::filesystem::path& base_path,
    const std::string&           bake_sig,
    const SdxlCheckpointLoader&  loader) {
    return load_checkpoint_pooled(ModelFamily::SDXL, base_path, bake_sig, loader);
}

}  // namespace foxburrow
