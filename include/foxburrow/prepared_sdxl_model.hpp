#pragma once

#include "foxburrow/content_digest.hpp"
#include "foxburrow/model_cache.hpp"
#include "foxburrow/pipeline.hpp"
#include "foxburrow/sdxl_checkpoint.hpp"
#include "foxburrow/stage_model_identity.hpp"
#include "foxburrow/tokenization.hpp"
#include "foxburrow/runtime_tuning.hpp"

#include <array>
#include <functional>
#include <mutex>
#include <map>

namespace foxburrow {

class Job;
class ModelBase;
class PreparedLoraFactors;
class HostBlockSource;
class HostBlockManifest;
struct SdxlFp8HostPlan;

struct PreparedSdxlPrompt {
    std::vector<PromptChunk> clip_l, clip_g;
    // What the chunks' overrides index. Null for a prompt that names none.
    std::shared_ptr<const std::vector<SdxlPromptEmbedding>> embeddings;
};
struct PreparedSdxlPrompts {
    std::map<std::string, PreparedSdxlPrompt> by_text;
};
// `weights_used`: the prompt's part weights (a trailing ":number") guide the
// picture, and one no picture can be computed at is refused here
// (require_computable_weights). False for prompts that are only encoded: a
// training job's preview prompts.
// `embeddings`: the textual-inversion embeddings the prompts may name (the
// request's LoRAs' bundled ones); null when there are none.
std::shared_ptr<const PreparedSdxlPrompts> prepare_sdxl_prompts_host(
    const GenerateParams& req, const ClipBPE& tokenizer, bool weights_used = true,
    std::shared_ptr<const std::vector<SdxlPromptEmbedding>> embeddings = nullptr);
// The same refusal for a request, before any of its stages has done work
// (the first preparation stage of an SDXL job calls it: a job with LoRAs
// would otherwise bake them on a card first).
void require_computable_guidance(const GenerateParams& req);
// The same token chunks for a text taken literally: no emphasis syntax, so
// "(", ")", "[" and "]" are tokens like any other. What a training caption
// is: the tags a base model learnt were written that way ("name (series)").
PreparedSdxlPrompt prepare_sdxl_prompt_literal(const std::string& text, const ClipBPE& tokenizer);

struct PreparedSdxlWeights {
    FileContentIdentity base;
    std::string label;
    std::string stack_sig;
    std::string request_sig;
    bool baked = false;
    bool embedded_vae = true;
    std::string vae_commitment;
    std::string vae_label;
    bool metadata_ready = false;
    c10::ScalarType inference_dtype = c10::kHalf;
    // CLIP-L, CLIP-G, UNet, VAE. Values describe prepared tensor storage.
    std::array<std::size_t, 4> component_bytes{};
    ModelSource verified_vae_source;
    c10::ScalarType vae_dtype = c10::kFloat;
    // Actual pool handles keep their allocations accounted for and prevent
    // eviction between CPU preparation and the last consumer of this attempt.
    std::shared_ptr<ModelBase> checkpoint_master;
    std::shared_ptr<ModelBase> external_vae_master;
    std::shared_ptr<ModelBase> vae_representation_owner;
    std::shared_ptr<const Weights> vae_representation;
    std::shared_ptr<const SDXLCheckpoint> checkpoint;
    std::vector<std::shared_ptr<ModelBase>> lora_masters;
    std::vector<std::pair<std::shared_ptr<const Weights>, float>> stack;
    std::shared_ptr<ModelBase> unet_representation_owner;
    std::shared_ptr<const Weights> unet_representation;
    std::shared_ptr<const HostBlockManifest> unet_blocks;
    std::shared_ptr<HostBlockSource> unet_source;
    std::size_t unet_source_slots = 0;
    std::size_t unet_source_window_bytes = 0;
    ContentKey unet_key;
    SdxlTuning unet_tuning;
};

// The label of this checkpoint's UNet host representations (fp8 forms). A
// baked stack carries the bake label, so ModelType::of routes them to the
// bake pool like the baked components they are derived from; a clean one
// keeps its stem. Every producer and probe of those keys uses this.
inline std::string sdxl_unet_host_label(const PreparedSdxlWeights& weights) {
    return baked_label(weights.label, weights.stack_sig);
}

// Metadata survives for scheduling/diagnostics; all weight ownership belongs to
// Job::add_hold and disappears at terminal transition (apart from active users).
class PreparedSdxlModel final : public StageModelIdentity {
public:
    PreparedSdxlModel(std::uint64_t attempt, std::string label);
    using ReserveDerived = std::function<void(PreparedSdxlWeights&, std::size_t, std::size_t, const SdxlFp8HostPlan&)>;
    using Builder = std::function<std::shared_ptr<PreparedSdxlWeights>(
        const std::shared_ptr<const PreparedSdxlWeights>&, const ReserveDerived&)>;
    std::shared_ptr<const PreparedSdxlWeights> prepare(
        Job& owner, bool cached_only, bool require_bake, const Builder& build);
    std::shared_ptr<const PreparedSdxlWeights> snapshot() const;
    std::string commitment() const;
    void prepare_image_inputs(Job& owner, const GenerateParams& req, const ClipBPE& tokenizer);
    std::shared_ptr<const PreparedSdxlPrompts> prompt_inputs() const;
    std::shared_ptr<const PreparedInpaint> image_inputs() const;
    ModelRef model_ref(const ModelRef& declared) const override;
    std::vector<ContentKey> component_keys(
        const std::vector<ModelSubkind>& components) const override;

    // GPU LoRA bake of this attempt's stack, planned by the CPU load stage from
    // the host recipe: the card's scratch (largest row: upload + merge + cast)
    // and the bytes of the rows it uploads. The GPU bake stage declares both.
    // device_scratch_bytes is per BakeMirror mode (lora_bake.hpp), in order.
    struct GpuBakePlan { std::array<std::size_t, 3> device_scratch_bytes{}; std::size_t upload_bytes = 0; bool ready = false; };
    void set_gpu_bake_plan(const std::array<std::size_t, 3>& device_scratch_bytes, std::size_t upload_bytes);
    GpuBakePlan gpu_bake_plan() const;
    // Host RAM the CPU warm stage funded for the baked master (and the bake's
    // scratch), held across the gap until the GPU bake stage spends it. A
    // full pool defers the warm stage on its cpu_load lane, never a card. The
    // fund dies with this attempt if the job never reaches its bake.
    // The fund pays for the bake's OUTPUT; `sources` are its inputs (clean
    // checkpoint, LoRA masters, external VAE), held so a thrashing pool
    // cannot evict them in the gap -- a missing source makes the GPU stage's
    // quote larger than the fund, and that growth is what bounced sucrose
    // 2026-09-22 03:34 (requested 3.96 GB in a full domain).
    struct GpuBakeFund {
        std::shared_ptr<ModelPool::HostReservation> fund;
        std::vector<std::shared_ptr<ModelBase>> sources;
    };
    void set_gpu_bake_fund(std::shared_ptr<ModelPool::HostReservation> fund,
                           std::vector<std::shared_ptr<ModelBase>> sources);
    GpuBakeFund take_gpu_bake_fund();

private:
    GpuBakePlan gpu_bake_plan_;
    GpuBakeFund gpu_bake_fund_;
    const std::uint64_t attempt_;
    std::mutex prepare_mu_;
    mutable std::mutex mu_;
    std::weak_ptr<PreparedSdxlWeights> weights_;
    std::weak_ptr<const PreparedInpaint> image_inputs_;
    std::weak_ptr<const PreparedSdxlPrompts> prompt_inputs_;
    std::string label_;
    std::string commitment_;
    std::string stack_sig_;
    std::string vae_label_;
    bool baked_ = false;
    SDXLCheckpointPayloads payloads_;
};

// Request equality guard: ordered names and exact accepted scale bits. This
// guards a frozen attempt; it never authorizes sharing without resolved bytes.
std::string lora_request_identity(const std::vector<LoraRequest>& requests);

}  // namespace foxburrow
