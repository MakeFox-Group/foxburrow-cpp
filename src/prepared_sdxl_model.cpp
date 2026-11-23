#include "foxburrow/prepared_sdxl_model.hpp"
#include "foxburrow/host_block_source.hpp"
#include "foxburrow/job.hpp"
#include "foxburrow/lora.hpp"
#include "foxburrow/lora_master.hpp"
#include "foxburrow/component_id.hpp"
#include "foxburrow/dtype.hpp"
#include "foxburrow/progress.hpp"
#include "foxburrow/sdxl_components.hpp"
#include "foxburrow/vae_cache.hpp"
#include "foxburrow/stage_resource_plan.hpp"

#include <spdlog/spdlog.h>

#include <array>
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

namespace {

ContentKey sdxl_vae_host_key(const PreparedSdxlWeights& prepared) {
    ContentKey key;
    key.ref = ModelRef{ModelFamily::SDXL, ModelSubkind::VaeOverride, prepared.vae_label};
    key.hash = payload_hash_of(vae_residency_payload(prepared.checkpoint->vae_payload,
        "embedded", prepared.vae_dtype).digest.hex() + ":host-storage");
    return key;
}

void prepare_sdxl_vae_host(PreparedSdxlWeights& prepared) {
    if (!prepared.embedded_vae) {
        if (!prepared.external_vae_master)
            throw std::logic_error("SDXL external VAE source has no prepared owner");
        const auto file = prepared.verified_vae_source.read();
        auto weights = std::make_shared<Weights>(prepared.vae_label, "",
            prepared.vae_dtype, file->home_node());
        for (const auto& name : file->keys()) {
            if (!prepared.verified_vae_source.includes_tensor(name)) continue;
            const auto entry = file->get(name);
            if (!entry) throw std::logic_error("prepared VAE tensor disappeared: " + name);
            const auto source_dtype = safetensors_dtype_to_torch(entry->dtype);
            const auto dtype = at::isFloatingType(source_dtype) ? prepared.vae_dtype : source_dtype;
            const auto& tensor = file->materialize_ready(name, dtype);
            weights->retain_storage(file->storage_for(tensor.const_data_ptr()));
            weights->insert(name, tensor);
        }
        weights->finalize();
        prepared.vae_representation = std::move(weights);
        return;
    }
    const auto source = prepared.checkpoint->vae;
    if (!source) throw std::logic_error("SDXL embedded VAE has no prepared weights");
    bool conversion = false;
    std::size_t destination = 0;
    const auto names = source->keys();
    for (const auto& name : names) {
        const auto& tensor = *source->get(name);
        const auto dtype = at::isFloatingType(tensor.scalar_type())
            ? prepared.vae_dtype : tensor.scalar_type();
        conversion |= dtype != tensor.scalar_type();
        destination = checked_resource_add(destination, HostWeightSlab::aligned_bytes(
            checked_resource_mul(static_cast<std::size_t>(tensor.numel()), c10::elementSize(dtype))));
    }
    if (!conversion) {
        prepared.vae_representation = source;
        return;
    }
    const auto key = sdxl_vae_host_key(prepared);
    auto& pool = ModelCache::system().pool_for(key.type());
    prepared.vae_representation_owner = pool.get_or_prepare(key,
        [&](ModelPool::Preparation& preparation) -> std::shared_ptr<ModelBase> {
            torch::NoGradGuard no_grad;
            preparation.reserve(destination);
            Weights weights(prepared.vae_label, source->prefix(), prepared.vae_dtype, source->home_node());
            weights.retain_preparation(preparation.storage(destination));
            if (!weights.reserve_storage(destination))
                throw std::runtime_error("SDXL VAE host representation allocation refused");
            for (const auto& name : names)
                weights.insert(name, weights.stage_host(*source->get(name), prepared.vae_dtype));
            weights.finalize();
            return std::make_shared<LoraMasterModel>(key, prepared.vae_label, std::move(weights));
        });
    const auto master = std::dynamic_pointer_cast<LoraMasterModel>(prepared.vae_representation_owner);
    if (!master) throw std::logic_error("SDXL VAE host representation has the wrong pool type");
    prepared.vae_representation = master->bag();
}

} // namespace

PreparedSdxlModel::PreparedSdxlModel(std::uint64_t attempt, std::string label)
    : attempt_(attempt), label_(std::move(label)),
      commitment_("sdxl:unresolved:" + std::to_string(attempt)) {}

std::shared_ptr<const PreparedSdxlWeights> PreparedSdxlModel::snapshot() const {
    std::lock_guard lock(mu_);
    return weights_.lock();
}

void PreparedSdxlModel::prepare_image_inputs(Job& owner, const GenerateParams& req, const ClipBPE& tokenizer) {
    if (owner.attempt_id() != attempt_) throw std::logic_error("image preparation attempt changed");
    const auto require_live = [&] {
        const auto state = owner.state();
        if (state == JobState::Done || state == JobState::Failed || state == JobState::Cancelled)
            throw CancelledSignal{};
    };
    require_live();
    const auto weights = snapshot();
    if (!weights) {
        require_live();
        throw std::logic_error("image preparation preceded model metadata");
    }
    const auto prepared = prepare_sdxl_inpaint_host(req, weights->inference_dtype);
    require_live();
    // The textual-inversion embeddings bundled in this request's LoRAs can be
    // named in its prompts. They come with the baked checkpoint: the LoRA
    // files themselves are released by now. The standalone ones the prompts
    // name by hash (their tags swapped for their words, and their vectors
    // read, at submit) come after them.
    std::shared_ptr<const std::vector<SdxlPromptEmbedding>> embeddings =
        weights->checkpoint ? weights->checkpoint->prompt_embeddings : nullptr;
    if (!req.embeddings.empty()) {
        if (!req.embedding_vectors || req.embedding_vectors->size() != req.embeddings.size())
            throw std::logic_error("the request names embeddings whose vectors were not read at submit");
        auto merged = std::make_shared<std::vector<SdxlPromptEmbedding>>();
        if (embeddings) *merged = *embeddings;
        merged->insert(merged->end(), req.embedding_vectors->begin(), req.embedding_vectors->end());
        embeddings = std::move(merged);
    }
    const auto prompts = prepare_sdxl_prompts_host(req, tokenizer, /*weights_used=*/true, embeddings);
    require_live();
    // (one line per attempt that names any, once its prompts are prepared with
    // them: which ones a picture was made with, for a user's report or an
    // alias that did not do what was meant)
    if (!req.embeddings.empty()) {
        std::string named;
        for (const auto& hash : req.embeddings) {
            if (!named.empty()) named += ' ';
            named += hash.substr(0, 12);
        }
        // (attempt= is the attempt's id, as the other lines that name one spell it)
        spdlog::info("[embeddings] job={} attempt={} embeddings={}: {}", owner.id(), attempt_,
                     req.embeddings.size(), named);
    }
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
    // The promise outlives every derived producer, and unwinds after temporary
    // output owners. Freed scratch remains available to subsequent producers.
    std::optional<ModelPool::Transaction> transaction;
    SdxlFp8HostPlan fp8_plan;
    const ReserveDerived reserve_derived = [&](PreparedSdxlWeights& prepared,
                                               std::size_t bake_destination,
                                               std::size_t bake_peak,
                                               const SdxlFp8HostPlan& planned_fp8) {
        if (transaction) throw std::logic_error("SDXL derived preparation reserved twice");
        if (!bake_destination && !prepared.unet_blocks) {
            const auto base = unet_content_key(prepared.checkpoint->unet_payload, {},
                prepared.inference_dtype, sdxl_unet_host_label(prepared));
            prepared.unet_representation_owner = find_sdxl_fp8_host(base, prepared.unet_tuning);
        }
        if (!prepared.unet_representation_owner && !prepared.unet_blocks)
            fp8_plan = planned_fp8;
        std::size_t vae_destination = 0;
        if (prepared.embedded_vae && prepared.checkpoint->vae) {
            bool conversion = false;
            for (const auto& name : prepared.checkpoint->vae->keys()) {
                const auto& tensor = *prepared.checkpoint->vae->get(name);
                const auto dtype = at::isFloatingType(tensor.scalar_type())
                    ? prepared.vae_dtype : tensor.scalar_type();
                conversion |= dtype != tensor.scalar_type();
                vae_destination = checked_resource_add(vae_destination, HostWeightSlab::aligned_bytes(
                    checked_resource_mul(static_cast<std::size_t>(tensor.numel()), c10::elementSize(dtype))));
            }
            if (!conversion) vae_destination = 0;
            else {
                const auto key = sdxl_vae_host_key(prepared);
                prepared.vae_representation_owner = ModelCache::system().pool_for(key.type()).get(key);
                if (prepared.vae_representation_owner) vae_destination = 0;
            }
        }
        const auto derived_peak = std::max(bake_peak, checked_resource_add(bake_destination,
            checked_resource_add(vae_destination,
                checked_resource_add(fp8_plan.destination_bytes, fp8_plan.scratch_bytes))));
        const auto key = prepared.checkpoint_master->key();
        auto& pool = ModelCache::system().pool_for(key.type());
        if (!prepared.unet_blocks) transaction.emplace(pool, derived_peak);
        else {
            // Prefer overlap and the configured conversion chunk. Admission
            // may instead select one slot and then the minimum legal chunk;
            // each quote precedes every block-window allocation and read.
            const std::array<std::pair<std::size_t, std::size_t>, 3> choices{{
                {prepared.unet_source_slots, prepared.unet_source_window_bytes},
                {1, prepared.unet_source_window_bytes},
                {1, prepared.unet_blocks->minimum_window_bytes()}}};
            for (std::size_t i = 0; i < choices.size(); ++i) {
                const auto [slots, window] = choices[i];
                const auto peak = checked_resource_add(derived_peak,
                    prepared.unet_blocks->funded_bytes(slots, window));
                if (peak > pool.capacity_snapshot().limit_bytes && i + 1 < choices.size()) continue;
                try {
                    transaction.emplace(pool, peak);
                    prepared.unet_source_slots = slots;
                    prepared.unet_source_window_bytes = window;
                    break;
                } catch (const HostCapacityUnavailable&) {
                    if (i + 1 == choices.size()) throw;
                }
            }
        }
    };
    auto next = build(old, reserve_derived);
    if (!next) return old;
    // Probes and the clean-load prerequisite may warm cache entries, but must
    // not retain an unfinished representation on the job. Otherwise several
    // jobs can pin every clean source while each waits for its bake/convert
    // peak, leaving no reclaimable capacity and no executable GPU consumer.
    // A failed final preparation unwinds its temporary handles completely.
    if (cached_only || (!next->baked && !next->stack.empty())) return next;
    if (!next->checkpoint || !next->checkpoint_master ||
        next->checkpoint->source_sha256 != next->base.sha256 ||
        (next->baked ? next->checkpoint->resolved_lora_sig != next->stack_sig
                     : resolved_stack_sig(next->stack) != next->stack_sig))
        throw std::logic_error("prepared SDXL weights do not match their identity");
    if (old && (old->base.sha256 != next->base.sha256 ||
                old->stack_sig != next->stack_sig || old->request_sig != next->request_sig))
        throw std::logic_error("prepared SDXL attempt changed content");
    if (!cached_only && next->metadata_ready && (next->baked || next->stack.empty())) {
        prepare_sdxl_vae_host(*next);
        const auto host_label = sdxl_unet_host_label(*next);
        const auto base = unet_content_key(next->checkpoint->unet_payload, {}, next->inference_dtype, host_label);
        if (!next->unet_blocks) {
            next->unet_representation_owner = prepare_sdxl_fp8_host(base, host_label,
                next->inference_dtype, *next->checkpoint->unet, next->unet_tuning,
                fp8_plan);
            if (auto promoted = std::dynamic_pointer_cast<LoraMasterModel>(next->unet_representation_owner))
                next->unet_representation = promoted->bag();
            else next->unet_representation = next->checkpoint->unet;
        } else if (!next->unet_source || !next->stack.empty()) {
            throw std::logic_error("bounded SDXL source changed its declared representation");
        }
        next->unet_key = base;
        if (next->unet_blocks)
            next->unet_key.hash = payload_hash_of(next->unet_blocks->identity());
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

void PreparedSdxlModel::set_gpu_bake_plan(const std::array<std::size_t, 3>& device_scratch_bytes,
                                          std::size_t upload_bytes) {
    std::lock_guard lock(mu_);
    gpu_bake_plan_ = {device_scratch_bytes, upload_bytes, true};
}

PreparedSdxlModel::GpuBakePlan PreparedSdxlModel::gpu_bake_plan() const {
    std::lock_guard lock(mu_);
    return gpu_bake_plan_;
}

void PreparedSdxlModel::set_gpu_bake_fund(std::shared_ptr<ModelPool::HostReservation> fund,
                                          std::vector<std::shared_ptr<ModelBase>> sources) {
    GpuBakeFund previous;
    {
        std::lock_guard lock(mu_);
        previous = std::exchange(gpu_bake_fund_, GpuBakeFund{std::move(fund), std::move(sources)});
    }
    // A replaced fund releases outside mu_ (its retirement takes the pool ledger).
}

PreparedSdxlModel::GpuBakeFund PreparedSdxlModel::take_gpu_bake_fund() {
    std::lock_guard lock(mu_);
    return std::exchange(gpu_bake_fund_, GpuBakeFund{});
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
