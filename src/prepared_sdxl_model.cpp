#include "foxburrow/prepared_sdxl_model.hpp"
#include <bit>

#include "foxburrow/job.hpp"
#include "foxburrow/lora.hpp"
#include "foxburrow/lora_master.hpp"
#include "foxburrow/component_id.hpp"
#include "foxburrow/progress.hpp"
#include "foxburrow/sdxl_components.hpp"
#include "foxburrow/vae_cache.hpp"

#include <bit>
#include <cmath>
#include <stdexcept>

namespace foxburrow {

std::string lora_request_identity(const std::vector<LoraRequest>& requests) {
    ContentDigest digest;
    digest.field("foxburrow-lora-request-v1");
    digest.integer(requests.size());
    for (const auto& request : requests) {
        if (!std::isfinite(request.scale)) throw std::invalid_argument("non-finite LoRA scale");
        digest.field(request.name);
        digest.integer(std::bit_cast<std::uint32_t>(request.scale));
    }
    return digest.finish();
}

PreparedSdxlModel::PreparedSdxlModel(std::uint64_t attempt, std::string label)
    : attempt_(attempt), label_(std::move(label)),
      commitment_("sdxl:unresolved:" + std::to_string(attempt)) {}

std::shared_ptr<const PreparedSdxlWeights> PreparedSdxlModel::snapshot() const {
    std::lock_guard lock(mu_);
    return weights_.lock();
}

void PreparedSdxlModel::prepare_image_inputs(Job& owner, const GenerateParams& req, const ClipBPE& tokenizer) {
    if (owner.attempt_id() != attempt_) throw std::logic_error("image preparation attempt changed");
    const auto weights = snapshot();
    if (!weights) throw std::logic_error("image preparation preceded model metadata");
    const auto prepared = prepare_sdxl_inpaint_host(req, weights->inference_dtype);
    const auto prompts = prepare_sdxl_prompts_host(req, tokenizer);
    owner.add_hold(std::const_pointer_cast<PreparedSdxlPrompts>(prompts));
    owner.add_hold(std::const_pointer_cast<PreparedInpaint>(prepared));
    std::lock_guard lock(mu_);
    image_inputs_ = prepared;
    prompt_inputs_ = prompts;
}

std::shared_ptr<const PreparedSdxlPrompts> PreparedSdxlModel::prompt_inputs() const {
    std::lock_guard lock(mu_);
    return prompt_inputs_.lock();
}

std::shared_ptr<const PreparedInpaint> PreparedSdxlModel::image_inputs() const {
    std::lock_guard lock(mu_);
    return image_inputs_.lock();
}

std::shared_ptr<const PreparedSdxlWeights> PreparedSdxlModel::prepare(
    Job& owner, bool cached_only, bool require_bake, const Builder& build) {
    if (owner.attempt_id() != attempt_)
        throw std::logic_error("prepared SDXL identity belongs to another attempt");
    std::unique_lock preparing(prepare_mu_, std::defer_lock);
    if (cached_only) {
        if (!preparing.try_lock()) return snapshot();
    } else {
        preparing.lock();
    }
    const auto state = owner.state();
    if (state == JobState::Done || state == JobState::Failed || state == JobState::Cancelled) {
        if (cached_only) return nullptr;
        throw CancelledSignal{};
    }
    auto old = snapshot();
    if (old && (cached_only || old->metadata_ready) && (!require_bake || old->baked || old->stack.empty())) return old;
    auto next = build(old);
    if (!next) return old;
    if (!next->checkpoint || !next->checkpoint_master ||
        next->checkpoint->source_sha256 != next->base.sha256 ||
        (next->baked ? next->checkpoint->resolved_lora_sig != next->stack_sig
                     : resolved_stack_sig(next->stack) != next->stack_sig))
        throw std::logic_error("prepared SDXL weights do not match their identity");
    if (old && (old->base.sha256 != next->base.sha256 ||
                old->stack_sig != next->stack_sig || old->request_sig != next->request_sig))
        throw std::logic_error("prepared SDXL attempt changed content");
    if (!cached_only && next->metadata_ready && (next->baked || next->stack.empty())) {
        next->unet_tuning = runtime_tuning().sdxl;
        const auto base = unet_content_key(next->checkpoint->unet_payload, {}, next->inference_dtype, next->label);
        next->unet_representation_owner = prepare_sdxl_fp8_host(base, next->label,
            next->inference_dtype, *next->checkpoint->unet, next->unet_tuning);
        if (auto promoted = std::dynamic_pointer_cast<LoraMasterModel>(next->unet_representation_owner))
            next->unet_representation = promoted->bag();
        else next->unet_representation = next->checkpoint->unet;
        next->unet_key = base;
        if (next->unet_representation_owner)
            next->unet_key.hash = payload_hash_of(next->unet_representation_owner->key().hash.digest.hex() + ":device:" + std::to_string(static_cast<int>(next->inference_dtype)));
        ContentDigest device_identity;
        device_identity.field(next->unet_key.hash.digest.hex());
        device_identity.integer(std::bit_cast<std::uint32_t>(next->unet_tuning.fp8_act_headroom));
        device_identity.integer(next->unet_tuning.fp8_dynamic_act);
        device_identity.integer(next->unet_tuning.fp8_calib_forwards);
        next->unet_key.hash = payload_hash_of(device_identity.finish());
    }
    ContentDigest commitment;
    commitment.field("foxburrow-sdxl-commit-v1");
    commitment.field(next->base.sha256);
    commitment.field(next->stack_sig);
    commitment.field(next->vae_commitment);
    commitment.field(next->unet_key.hash.digest.hex());
    commitment.integer(static_cast<std::uint64_t>(next->vae_dtype));
    auto key = commitment.finish();
    // All allocating metadata copies precede ownership publication.
    std::string label = next->label;
    std::string sig = next->stack_sig;
    std::string vae_label = next->vae_label;
    SDXLCheckpointPayloads payloads;
    if (next->baked || next->stack.empty()) {
        payloads.unet = next->unet_key.hash;
        payloads.clip_l = component_representation_hash(next->checkpoint->clip_l_payload, next->inference_dtype, "clip_l");
        payloads.clip_g = component_representation_hash(next->checkpoint->clip_g_payload, next->inference_dtype, "clip_g");
        if (next->embedded_vae)
            payloads.vae = vae_residency_payload(next->checkpoint->vae_payload,
                                               "embedded", next->vae_dtype);
        else if (next->verified_vae_source && next->metadata_ready)
            payloads.vae = vae_residency_payload(
                payload_hash_of(next->vae_commitment + ":vae"), "", next->vae_dtype);
    }
    owner.add_hold(next);
    {
        std::lock_guard lock(mu_);
        weights_ = next;
        label_.swap(label);
        stack_sig_.swap(sig);
        vae_label_.swap(vae_label);
        commitment_.swap(key);
        baked_ = next->baked;
        payloads_ = payloads;
    }
    if (old) owner.drop_hold(std::const_pointer_cast<PreparedSdxlWeights>(old));
    return next;
}

std::size_t PreparedSdxlModel::component_bytes(
    ModelSubkind component, const torch::Device& device) const {
    const auto weights = snapshot();
    if (!weights || !weights->metadata_ready)
        throw std::logic_error("SDXL component storage requested before CPU preparation");
    switch (component) {
        case ModelSubkind::SdxlClipL: return weights->component_bytes[0];
        case ModelSubkind::SdxlClipG: return weights->component_bytes[1];
        case ModelSubkind::SdxlUnet: {
            // A GPU-baked stack owns a distinct representation; its clean
            // sibling's promoted bag cannot supply its size or sharing credit.
            if (weights->unet_representation) {
                const auto key = unet_content_key(weights->checkpoint->unet_payload,
                    {}, weights->inference_dtype, weights->label);
                if (const auto promoted = unet_fp8_master_bytes(key, device)) return promoted;
            }
            return weights->component_bytes[2];
        }
        case ModelSubkind::SdxlVae: return weights->component_bytes[3];
        default: throw std::invalid_argument("not an SDXL component");
    }
}

std::string PreparedSdxlModel::commitment() const {
    std::lock_guard lock(mu_);
    return commitment_;
}

ModelRef PreparedSdxlModel::model_ref(const ModelRef& declared) const {
    std::lock_guard lock(mu_);
    ModelRef out = declared;
    out.label = (baked_ && declared.subkind != ModelSubkind::SdxlVae)
        ? baked_label(label_, stack_sig_) : label_;
    if (declared.subkind == ModelSubkind::SdxlVae && !vae_label_.empty())
        out.label = vae_label_;
    return out;
}

std::vector<ContentKey> PreparedSdxlModel::component_keys(
    const std::vector<ModelSubkind>& components) const {
    std::lock_guard lock(mu_);
    std::vector<ContentKey> out;
    for (const auto component : components) {
        ComponentPayloadHash hash;
        switch (component) {
            case ModelSubkind::SdxlUnet: hash = payloads_.unet; break;
            case ModelSubkind::SdxlClipL: hash = payloads_.clip_l; break;
            case ModelSubkind::SdxlClipG: hash = payloads_.clip_g; break;
            case ModelSubkind::SdxlVae: hash = payloads_.vae; break;
            default: continue;
        }
        if (hash.valid()) out.push_back({ModelRef{ModelFamily::SDXL, component,
            component == ModelSubkind::SdxlVae && !vae_label_.empty() ? vae_label_ : label_}, hash});
    }
    return out;
}

}  // namespace foxburrow
