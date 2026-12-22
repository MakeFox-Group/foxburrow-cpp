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
#include <array>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <c10/core/ScalarType.h>

#include "foxburrow/content_key.hpp"
#include "foxburrow/model_base.hpp"
#include "foxburrow/model_cache.hpp"
#include "foxburrow/sdxl_checkpoint.hpp"
#include "foxburrow/clip_g.hpp"
#include "foxburrow/clip_l.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/unet.hpp"
#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/size_class.hpp"

namespace foxburrow {
class HostBlockManifest;


class Weights;

class Gpu;

// An SDXL text encoder's master (CLIPLEncoder or CLIPGEncoder) for `key` (the encoder payload's representation,
// labelled by the checkpoint, its baked label for a baked checkpoint; the streamed key for the streamed form),
// holding its slice of `ckpt`'s bag. Pooled; every device copy is the one loader's.
template <class Encoder>
std::shared_ptr<Model<Encoder>> sdxl_clip_model(const ContentKey& key, const std::shared_ptr<const SDXLCheckpoint>& ckpt,
                                                c10::ScalarType dtype, bool streamed);
ContentKey sdxl_clip_streamed_key(ContentKey resident);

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
// Baked variants carry evict_priority 0.10 (first out of the host pool under
// pressure; a card weighs nothing) and an unbounded keyspace, so they must never live in a `forever` pool.
//
// At-output LoRA is deliberately NOT part of the key: it is derived state on a
// device copy with replace-per-slot semantics, and keying on it would give two
// stacks two resident 5 GiB copies where they can share one.
//
// The UNet's master for `key` (unet_content_key, or its streamed key), its host form `representation` or the
// execution attempt's host `blocks`. Pooled; every device copy is the one loader's.
std::shared_ptr<Model<SDXLUNet>> sdxl_unet_model(const ContentKey& key, c10::ScalarType dtype,
                                                 std::shared_ptr<const Weights> representation, SdxlTuning tuning,
                                                 bool streamed, std::shared_ptr<const HostBlockManifest> blocks);

SDXLUNet make_sdxl_unet_shape(const Weights& representation, c10::ScalarType dtype,
                             const SdxlTuning& tuning);
ModuleLayout sdxl_unet_layout(SDXLUNet& model);
std::size_t sdxl_unet_convolution_repack_bytes(SDXLUNet& model);
// Each half / bf16 convolution weight repacked channels-last in place of its storage (the resident loader's finish,
// once, instead of a copy on every forward; on Meta, a plan's model made as the card holds it).
void pack_sdxl_convolutions_channels_last(SDXLUNet& unet);
ContentKey sdxl_unet_streamed_key(ContentKey resident);


// Identity of a UNet variant: base weights + what is baked into them.
ContentKey unet_content_key(const ComponentPayloadHash& unet_payload,
                            const std::string& bake_sig,
                            c10::ScalarType dtype,
                            const std::string& label);

struct SdxlFp8HostPlan {
    std::size_t destination_bytes = 0, scratch_bytes = 0;
};
bool sdxl_fp8_selected(const std::string& name, const torch::Tensor&, const SdxlTuning&);
// [sdxl] fp8_conv's convolutions (the ResBlocks' in_layers.2 / out_layers.3), which the
// promote stores as e4m3 [Cout, k, k, Cin] `weight_fp8` with fp32 [Cout] `weight_scale`.
bool sdxl_fp8_conv_selected(const std::string& name, const torch::Tensor&, const SdxlTuning&);
// [sdxl] linear_int8's linears (a subset of sdxl_fp8_selected's), which the promote stores as
// s8 [N, K] `weight_int8` with fp32 [N] `weight_scale` (per row).
bool sdxl_linear_int8_selected(const std::string& name, const torch::Tensor&, const SdxlTuning&);
// The promote's float -> e4m3 for convolution weights (exposed for fp8_host_quant_check).
std::uint8_t sdxl_e4m3_bits(float x);
// {fp8 matrix, fp32 scale, per-row residual or undefined}. `into`, when given,
// receives the matrix in place (a contiguous e4m3 tensor of the source's
// shape) and is returned as element 0.
std::array<torch::Tensor, 3> quantize_sdxl_host_tensor(const torch::Tensor&, const SdxlTuning&,
                                                       const torch::Tensor& into = {});
// Per-row weight scales apply: per-channel on, more than one row, and any
// elements at all (an empty matrix has no rows to measure).
bool sdxl_fp8_rowwise(at::IntArrayRef shape, const SdxlTuning& tuning);
class HostTensorScratch;
// The promote's work, into `storage` (reserved at plan_sdxl_fp8_host's
// destination_bytes): every transformer linear (and fp8_conv convolution)
// quantised, every other tensor copied as it is; finalizes storage. `scratch` (plan.scratch_bytes) serves
// the torch-expression paths only and may be null when none is taken.
void fill_sdxl_fp8_host(Weights& storage, const Weights& clean, const SdxlTuning& tuning,
                        HostTensorScratch* scratch, const std::string& label);
SdxlFp8HostPlan plan_sdxl_fp8_tensor(const torch::Tensor&, const SdxlTuning&);
SdxlFp8HostPlan plan_sdxl_fp8_host(const Weights& clean, const SdxlTuning& tuning);
std::shared_ptr<ModelBase> find_sdxl_fp8_host(const ContentKey& base, const SdxlTuning& tuning);

std::shared_ptr<ModelBase> prepare_sdxl_fp8_host(
    const ContentKey& base, const std::string& label, c10::ScalarType dtype, const Weights& clean,
    const SdxlTuning& tuning, const SdxlFp8HostPlan& plan);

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

    // Visit physical storage identities and their funding authority. Component
    // and checkpoint entries can share allocations without duplicating charges,
    // including when a baked checkpoint lives in another pool.
    void for_each_host_alloc(
        const HostAllocationVisitor& fn) const override {
        auto* sd = dynamic_cast<const SDXLCheckpoint*>(ckpt_.get());
        if (!sd) { if (ckpt_) fn(ckpt_.get(), ckpt_->bytes(), nullptr); return; }
        for (const auto* w : {&sd->unet, &sd->clip_l, &sd->clip_g, &sd->vae})
            if (*w) (*w)->for_each_host_alloc(fn);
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

// A clean loader is invoked only by the pool's winning preparation. It selects
// shared components and declares its read/conversion layout before allocating.
using SdxlCheckpointLoader =
    std::function<std::shared_ptr<const Checkpoint>(ModelPool::Preparation&)>;

// Exact host representation identity, shared by preparation and the warmer.
// Component selection and precision are part of the value being cached.
ContentKey sdxl_checkpoint_pool_key(const FileContentIdentity& source,
    c10::ScalarType dtype, bool embedded_vae, const std::string& bake_sig, bool include_unet = true);

std::shared_ptr<ModelBase> load_sdxl_checkpoint_master(
    const FileContentIdentity& source, c10::ScalarType dtype, bool embedded_vae,
    const SdxlCheckpointLoader& loader, bool include_unet = true);

}  // namespace foxburrow
