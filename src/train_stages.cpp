// Training job stages. See train_job.hpp for how a training job relates to a
// generation job, and train_state.hpp for the trainable state.

#include "foxburrow/train_job.hpp"

#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/dispatcher.hpp"
#include "foxburrow/fp8_native.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/image_io.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/noise_blend.hpp"
#include "foxburrow/png_writer.hpp"
#include "foxburrow/prepared_sdxl_model.hpp"
#include "foxburrow/progress.hpp"
#include "foxburrow/safetensors_writer.hpp"
#include "foxburrow/sampler.hpp"
#include "foxburrow/sdxl_checkpoint.hpp"
#include "foxburrow/sdxl_components.hpp"
#include "foxburrow/sdxl_helpers.hpp"
#include "foxburrow/sdxl_host_blocks.hpp"
#include "foxburrow/sdxl_pipeline.hpp"
#include "foxburrow/sdxl_resource_plan.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/stage.hpp"
#include "foxburrow/stage_decomposers.hpp"
#include "foxburrow/train_autograd.hpp"
#include "foxburrow/train_state.hpp"
#include "foxburrow/unet.hpp"
#include "foxburrow/weights.hpp"
#include "foxburrow/work_queue.hpp"

#include <ATen/Context.h>
#include <spdlog/spdlog.h>

#include <chrono>
#include <cmath>
#include <fstream>
#include <random>
#include <set>

namespace foxburrow {

std::vector<std::string> train_caption_variants(const TrainParams& params, const TrainImage& image,
                                                std::uint64_t image_index);

GenerateParams train_base_request(const TrainParams& params) {
    GenerateParams request;
    request.model = params.model;
    request.width = params.resolution;
    request.height = params.resolution;
    request.steps = 1;
    request.seed = static_cast<std::int64_t>(params.seed & 0x7fffffffffffffffULL);
    return request;
}

TrainJob::TrainJob(JobId id, TrainParams params, std::shared_ptr<const TrainDataset> dataset)
    : GenerateJob(std::move(id), JobKind::Train, SchedulingClass::Train, params.family,
                  train_base_request(params)),
      train_(std::move(params)), run_(std::make_shared<TrainRun>()) {
    run_->dataset = std::move(dataset);
    segment_steps_ = train_.segment_steps > 0 ? train_.segment_steps
                                              : std::max(1, training_tuning().segment_steps);
}

namespace {

std::shared_ptr<TrainJob> train_job_for(const Stage& stage) {
    auto job = WorkQueue::instance().get_job_for_stage(stage.id());
    auto train = std::dynamic_pointer_cast<TrainJob>(job);
    if (!train)
        throw std::runtime_error("stage " + stage.id() + ": parent job is not a training job");
    return train;
}

// The base request as a generation stage would see it: dispatcher defaults
// applied and the prepared identity's inputs attached.
GenerateParams train_request(const TrainJob& job) {
    auto request = job.params();
    if (const auto* dispatcher = dispatcher_for_generate())
        dispatcher->apply_generate_defaults(request);
    if (request.prepared_sdxl) {
        request.prepared_inpaint = request.prepared_sdxl->image_inputs();
        request.prepared_prompts = request.prepared_sdxl->prompt_inputs();
    }
    return request;
}

SDXLPipeline* sdxl_pipeline_for(Lane& lane, GenerateParams& request) {
    auto* dispatcher = dispatcher_for_generate();
    if (!dispatcher) throw std::runtime_error("training stage has no dispatcher");
    auto* pipeline = dynamic_cast<SDXLPipeline*>(
        dispatcher->prepare_pipeline_for_generate(lane.index(), request));
    if (!pipeline) throw std::runtime_error("training stage: prepared pipeline is not SDXL");
    pipeline->set_lane_slot(lane.split_slot());
    return pipeline;
}

std::vector<ContentKey> identity_keys(const Stage& stage, std::vector<ModelSubkind> kinds) {
    if (const auto& identity = stage.model_identity()) return identity->component_keys(kinds);
    return {};
}

StageResourcePlan host_plan(const char* representation) {
    StageResourcePlan plan;
    plan.representation = representation;
    plan.complete = true;
    return plan;
}

std::int64_t elements(const std::vector<std::int64_t>& shape) {
    std::int64_t count = 1;
    for (const auto extent : shape) count *= extent;
    return count;
}

// ---------------------------------------------------------------------------
// Dataset preparation (CPU lane): decode, resize and crop every image into its
// bucket, build the caption variants, tokenise them, and lay out and
// initialise the trainable state from the prepared base model's shapes.
// ---------------------------------------------------------------------------
class TrainPrepStage final : public Stage {
public:
    TrainPrepStage(JobId job, SchedulingClass scheduling, ModelRef model, OutputRef base_ready)
        : Stage(std::move(job), std::string("train_") + std::string(family_to_string(model.family)) + "_prep",
                scheduling, model) {
        declare_after(base_ready);
    }
    StageRole role() const override { return StageRole::Prep; }
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    std::vector<StageResourcePlan> resource_plans(const Gpu&,
        const std::vector<torch::Tensor>&) const override { return {host_plan("train-dataset-preparation")}; }

    void run(Lane&, StageBus&) override {
        const auto job = train_job_for(*this);
        const auto& params = job->train();
        const auto& run = job->run();
        const auto& dataset = *run->dataset;
        std::ifstream in(dataset.path, std::ios::binary);
        if (!in) throw std::runtime_error("training dataset disappeared before preparation");

        std::vector<torch::Tensor> pixels(dataset.images.size());
        std::vector<std::vector<std::string>> variants(dataset.images.size());
        std::vector<std::uint8_t> encoded;
        for (std::size_t index = 0; index < dataset.images.size(); ++index) {
            throw_if_cancelled();
            const auto& image = dataset.images[index];
            const auto& bucket = dataset.buckets[static_cast<std::size_t>(image.bucket)];
            encoded.resize(image.length);
            in.seekg(static_cast<std::streamoff>(dataset.blob_offset + image.offset));
            in.read(reinterpret_cast<char*>(encoded.data()), static_cast<std::streamsize>(image.length));
            if (!in) throw std::runtime_error("invalid training dataset: truncated image bytes");
            torch::Tensor decoded;
            try { decoded = to_rgb_hwc(decode_image_bytes(encoded.data(), encoded.size(), false)); }
            catch (const std::exception& e) {
                throw std::runtime_error("invalid training dataset: image " + std::to_string(index)
                    + " cannot be decoded (" + e.what() + ")");
            }
            if (decoded.size(0) != image.height || decoded.size(1) != image.width)
                throw std::runtime_error("invalid training dataset: image " + std::to_string(index)
                    + " does not have its manifest dimensions");
            auto resized = (decoded.size(0) == image.resized_height && decoded.size(1) == image.resized_width)
                ? decoded : lanczos_resize_u8(decoded, image.resized_height, image.resized_width);
            pixels[index] = resized.narrow(0, image.crop_top, bucket.height)
                                   .narrow(1, image.crop_left, bucket.width).contiguous();
            variants[index] = train_caption_variants(params, image, index);
            report_step(static_cast<int>(index + 1), static_cast<int>(dataset.images.size()));
        }

        TrainState state;
        std::shared_ptr<PreparedSdxlPrompts> prompts;
        if (params.family == ModelFamily::SDXL) {
            const auto request = train_request(*job);
            const auto prepared = request.prepared_sdxl ? request.prepared_sdxl->snapshot() : nullptr;
            if (!prepared || (!prepared->unet_representation && !prepared->unet_blocks))
                throw std::logic_error("training preparation preceded base model preparation");
            auto shape = prepared->unet_blocks
                ? make_sdxl_unet_shape(*prepared->unet_blocks, prepared->inference_dtype, prepared->unet_tuning)
                : make_sdxl_unet_shape(*prepared->unet_representation, prepared->inference_dtype,
                                       prepared->unet_tuning);
            train::layout_adapters(*shape, params, state);
            train::initialise_state(state, params.seed);
            // One token preparation per distinct caption text, plus the empty
            // caption used for dropped captions and for padding short ones.
            prompts = std::make_shared<PreparedSdxlPrompts>();
            const auto& tokenizer = dispatcher_for_generate()->clip_tokenizer();
            const auto add = [&](const std::string& text) {
                if (prompts->by_text.count(text)) return;
                GenerateParams one;
                one.positive_prompt = text;
                const auto prepared_text = prepare_sdxl_prompts_host(one, tokenizer);
                prompts->by_text[text] = prepared_text->by_text.at(text);
            };
            add("");
            for (const auto& image_variants : variants)
                for (const auto& text : image_variants) add(text);
            for (const auto& sample : params.samples) { add(sample.prompt); add(sample.negative); }
        } else {
            throw std::runtime_error("training for this model family is not implemented yet");
        }

        std::lock_guard lock(run->mu);
        run->pixels = std::move(pixels);
        run->latents.assign(dataset.images.size(), {});
        run->text.assign(dataset.images.size(), {});
        run->caption_variants = std::move(variants);
        run->sdxl_prompts = std::move(prompts);
        run->state = std::move(state);
        spdlog::info("[train] job={} prepared images={} buckets={} steps={} adapters={} parameters={}",
                     job->id(), dataset.images.size(), dataset.buckets.size(), dataset.steps.size(),
                     run->state.adapters.size(), run->state.numel);
    }
};

// ---------------------------------------------------------------------------
// Latent cache: one stage per bucket geometry, so each is planned by the same
// VAE encode replay a generation job's image encode uses.
// ---------------------------------------------------------------------------
class SdxlTrainCacheLatentsStage final : public Stage {
public:
    SdxlTrainCacheLatentsStage(JobId job, SchedulingClass scheduling, ModelRef model,
                               OutputRef prepared, int bucket, int width, int height)
        : Stage(std::move(job), "train_sdxl_cache_latents", scheduling, std::move(model)),
          bucket_(bucket), width_(width), height_(height) {
        declare_after(prepared);
    }
    StageRole role() const override { return StageRole::Atomic; }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return identity_keys(*this, {ModelSubkind::SdxlVae});
    }
    std::size_t footprint_pixels() const override {
        return static_cast<std::size_t>(width_) * static_cast<std::size_t>(height_);
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        const auto job = train_job_for(*this);
        auto request = train_request(*job);
        const auto prepared = request.prepared_sdxl ? request.prepared_sdxl->snapshot() : nullptr;
        if (!prepared || !prepared->metadata_ready) return {};
        auto* dispatcher = dispatcher_for_generate();
        int max_batch = request.vae_enc_tile_batch > 0 ? request.vae_enc_tile_batch : request.vae_tile_batch;
        if (max_batch <= 0) {
            max_batch = dispatcher->defaults().vae_tile_batch;
            for (const auto* lane : Gpus::instance().all_lanes()) {
                if (lane->card().cuda_index() != card.cuda_index()) continue;
                max_batch = eff_vae_tile_batch(dispatcher->gpu_config(lane->index()), dispatcher->defaults());
                break;
            }
        }
        const auto key = card.uuid() + ":train-latents:" + request.prepared_sdxl->commitment()
            + ":" + std::to_string(width_) + "x" + std::to_string(height_)
            + ":" + std::to_string(max_batch) + ":" + std::to_string(request.vae_tile_size)
            + ":" + std::to_string(request.vae_tile_overlap)
            + ":" + std::to_string(fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index()))
            + ":" + std::to_string(at::globalContext().deterministicCuDNN())
            + ":" + std::to_string(at::globalContext().allowTF32CuDNN());
        return cached_resource_plans(key, [&] {
            // The encode replay reads only this tensor's layout: one image of
            // this bucket, as the host prepares it for upload.
            auto pixels = std::make_shared<PreparedInpaint>();
            pixels->encode_image = at::empty({1, 3, height_, width_},
                at::TensorOptions().dtype(prepared->inference_dtype));
            request.prepared_inpaint = std::move(pixels);
            return sdxl_vae_resource_plans(*prepared, card, keep_set(card), width_, height_,
                /*encode=*/true, request.vae_tile_overlap, max_batch, request.vae_tile_size, request,
                /*source_prepared_pixels=*/true);
        });
    }
    void run(Lane& lane, StageBus&) override {
        const auto job = train_job_for(*this);
        const auto& run = job->run();
        auto request = train_request(*job);
        auto* pipeline = sdxl_pipeline_for(lane, request);
        pipeline->set_stage_keep(keep_tokens(lane.card()));
        SDXLPipeline::HandleScope handles{pipeline};
        const auto dtype = pipeline->inference_dtype();
        const auto& images = run->dataset->buckets[static_cast<std::size_t>(bucket_)].images;
        const bool flips = job->train().flip;
        int done = 0;
        for (const int index : images) {
            throw_if_cancelled();
            torch::Tensor pixels;
            {
                std::lock_guard lock(run->mu);
                pixels = run->pixels[static_cast<std::size_t>(index)];
            }
            if (!pixels.defined()) continue;   // an in-place retry: this image is already cached
            const auto encode = [&](const torch::Tensor& hwc) {
                const auto host = hwc.to(torch::kFloat32).div_(255.0f).permute({2, 0, 1})
                    .contiguous().unsqueeze(0).to(dtype);
                const auto image = transfer_prepared_tensor(host, pipeline->device());
                const auto latent = sdxl_vae_encode_to_latent(*pipeline, image, dtype,
                    request.vae_tile_overlap, {ComponentKind::VAE});
                return transfer_prepared_tensor(latent, torch::Device(torch::kCPU)).squeeze(0);
            };
            auto latent = encode(pixels);
            torch::Tensor flipped;
            if (flips) flipped = encode(pixels.flip({1}).contiguous());
            std::lock_guard lock(run->mu);
            run->latents[static_cast<std::size_t>(index)] = std::move(latent);
            if (flips) {
                if (run->latents_flipped.size() != run->latents.size())
                    run->latents_flipped.assign(run->latents.size(), {});
                run->latents_flipped[static_cast<std::size_t>(index)] = std::move(flipped);
            }
            run->pixels[static_cast<std::size_t>(index)] = torch::Tensor();
            report_step(++done, static_cast<int>(images.size()));
        }
    }
private:
    int bucket_, width_, height_;
};

// ---------------------------------------------------------------------------
// Text cache: every caption variant through CLIP-L and CLIP-G once.
// ---------------------------------------------------------------------------
class SdxlTrainCacheTextStage final : public Stage {
public:
    SdxlTrainCacheTextStage(JobId job, SchedulingClass scheduling, ModelRef model, OutputRef prepared)
        : Stage(std::move(job), "train_sdxl_cache_text", scheduling, std::move(model)) {
        declare_after(prepared);
    }
    StageRole role() const override { return StageRole::Atomic; }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return identity_keys(*this, {ModelSubkind::SdxlClipL, ModelSubkind::SdxlClipG});
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        const auto job = train_job_for(*this);
        const auto request = train_request(*job);
        const auto prepared = request.prepared_sdxl ? request.prepared_sdxl->snapshot() : nullptr;
        std::shared_ptr<const PreparedSdxlPrompts> prompts;
        {
            std::lock_guard lock(job->run()->mu);
            prompts = job->run()->sdxl_prompts;
        }
        if (!prepared || !prompts) return {};
        return cached_resource_plans(card.uuid() + ":train-text:" + request.prepared_sdxl->commitment(), [&] {
            return sdxl_text_resource_plans(*prepared, *prompts, card, keep_set(card));
        });
    }
    void run(Lane& lane, StageBus&) override {
        const auto job = train_job_for(*this);
        const auto& run = job->run();
        const auto& params = job->train();
        auto request = train_request(*job);
        {
            std::lock_guard lock(run->mu);
            request.prepared_prompts = run->sdxl_prompts;
        }
        auto* pipeline = sdxl_pipeline_for(lane, request);
        pipeline->set_stage_keep(keep_tokens(lane.card()));
        const auto encoded = pipeline->encode_prompts_only(request);
        const auto& empty = encoded.by_text.at("");
        if (empty.num_chunks != 1) throw std::logic_error("empty caption did not encode to one chunk");
        // Every cached sequence has exactly max_chunks chunks, so a batch
        // stacks: short captions are padded with the empty caption's chunk
        // (what the encoder produces for an empty 77-token window) and long
        // ones are truncated.
        const auto fixed = [&](const SDXLPipeline::EncodedPrompt& prompt) {
            std::vector<torch::Tensor> pieces;
            const int kept = std::min(prompt.num_chunks, params.max_chunks);
            pieces.push_back(prompt.sequence.narrow(1, 0, 77 * kept));
            for (int chunk = kept; chunk < params.max_chunks; ++chunk) pieces.push_back(empty.sequence);
            return TrainRun::TextRow{torch::cat(pieces, 1).squeeze(0).contiguous(),
                                     prompt.pooled.squeeze(0).contiguous(), {}};
        };
        std::vector<std::vector<TrainRun::TextRow>> text(run->caption_variants.size());
        for (std::size_t image = 0; image < run->caption_variants.size(); ++image)
            for (const auto& caption : run->caption_variants[image])
                text[image].push_back(fixed(encoded.by_text.at(caption)));
        // Preview prompts keep their own length; the two sides of one
        // classifier-free-guidance pair are padded to the longer of the two.
        std::vector<TrainRun::SampleText> samples;
        for (const auto& sample : params.samples) {
            const auto& positive = encoded.by_text.at(sample.prompt);
            const auto& negative = encoded.by_text.at(sample.negative);
            const int chunks = std::max(positive.num_chunks, negative.num_chunks);
            const auto padded = [&](const SDXLPipeline::EncodedPrompt& prompt) {
                std::vector<torch::Tensor> pieces{prompt.sequence};
                for (int chunk = prompt.num_chunks; chunk < chunks; ++chunk) pieces.push_back(empty.sequence);
                return TrainRun::TextRow{torch::cat(pieces, 1).squeeze(0).contiguous(),
                                         prompt.pooled.squeeze(0).contiguous(), {}};
            };
            samples.push_back({padded(positive), padded(negative)});
        }
        std::lock_guard lock(run->mu);
        run->text = std::move(text);
        run->empty_text = fixed(empty);
        run->sample_text = std::move(samples);
    }
};

// The clean shared UNet copy of this card, pinned for the stage and held
// read-only: adapters live in the stage's thread-local scope, never in the
// module, so the copy stays the one generation uses.
class ResidentSdxlUnet {
public:
    explicit ResidentSdxlUnet(SDXLPipeline& pipeline)
        : hold_(pipeline.ensure_vram_for_stage(0, {ComponentKind::UNet})), unet_(pipeline.unet_slot()) {
        (void)pipeline.get_unet();
        const auto token = pipeline.token_unet();
        if (token == kNoTenant) throw std::logic_error("training UNet load published no residency token");
        hold_.adopt(pipeline.device().index(), token);
        if (!hold_.holds(token))
            throw std::runtime_error("training UNet residency retired before execution pin");
        access_ = pipeline.access_unet({});
        if (unet_->streaming()) throw std::logic_error("training requires a resident UNet");
    }
    SDXLUNet& unet() { return unet_; }
private:
    TenancyPins hold_;
    SDXLUNet& unet_;
    LoraScope access_;
};

// Weight bookkeeping of the resident UNet for a training-side plan: the same
// figures a denoise plan declares for the same prepared representation.
SDXLUNet sdxl_unet_plan_model(const PreparedSdxlWeights& prepared, const Gpu& card,
                              StageResourcePlan& plan) {
    auto model = prepared.unet_blocks
        ? make_sdxl_unet_shape(*prepared.unet_blocks, prepared.inference_dtype, prepared.unet_tuning)
        : make_sdxl_unet_shape(*prepared.unet_representation, prepared.inference_dtype, prepared.unet_tuning);
    const auto unet_layout = sdxl_unet_layout(model);
    plan.representation = "layout:" + std::to_string(unet_layout.hash);
    plan.retained_components = {prepared.unet_key};
    plan.resident_weights_bytes = unet_layout.bytes;
    if (prepared.unet_blocks) {
        for (const auto& block : prepared.unet_blocks->blocks())
            for (const auto& tensor : block.tensors)
                plan.initial_h2d_bytes = checked_resource_add(plan.initial_h2d_bytes, tensor.bytes);
    } else {
        for (const auto& entry : prepared.unet_representation->keys())
            plan.initial_h2d_bytes = checked_resource_add(plan.initial_h2d_bytes,
                prepared.unet_representation->get(entry)->nbytes());
    }
    if (!fp8::has_fp8_tensorcores(card.device())) {
        for (const auto& entry : model->named_modules()) {
            auto* linear = dynamic_cast<nn::LinearImpl*>(entry.value().get());
            if (!linear || !linear->weight_fp8.defined() || !linear->weight_fp8.numel()) continue;
            MetaAllocationTraceScope expansion(512);
            linear->expand_fp8_to_dense(prepared.inference_dtype);
            const auto retained = expansion.live_bytes();
            plan.resident_weights_bytes = checked_resource_add(plan.resident_weights_bytes, retained);
            plan.transient_load_bytes = std::max(plan.transient_load_bytes,
                expansion.peak_bytes() - retained);
        }
    }
    plan.transient_load_bytes = checked_resource_add(plan.transient_load_bytes,
        sdxl_unet_convolution_repack_bytes(model));
    return model;
}

// ---------------------------------------------------------------------------
// One optimizer step of SDXL. The same expressions run on the resident UNet
// during a segment and on the Meta shape module while planning it.
// ---------------------------------------------------------------------------
struct SdxlTrainBatch {
    at::Tensor latents;      // [B, 4, h, w] fp32
    at::Tensor context;      // [B, T, 2048] compute dtype
    at::Tensor added;        // [B, 2816] compute dtype
    at::Tensor noise;        // [B, 4, h, w] fp32
    at::Tensor sigma;        // [B, 1, 1, 1] fp32
    at::Tensor timestep;     // [B] fp32
    at::Tensor weight;       // [B] fp32 loss weight
};

at::Tensor sdxl_train_loss(SDXLUNet& unet, const SdxlTrainBatch& batch, bool v_prediction,
                           c10::ScalarType dtype) {
    const auto scale = (batch.sigma * batch.sigma + 1.0).rsqrt();
    const auto noised = batch.latents + batch.noise * batch.sigma;
    const auto input = (noised * scale).to(dtype);
    const auto prediction = unet->forward(input, batch.timestep, batch.context, batch.added, nullptr)
        .to(at::kFloat);
    const auto target = v_prediction ? (batch.noise - batch.sigma * batch.latents) * scale : batch.noise;
    const auto per_sample = (prediction - target).pow(2).mean(std::vector<std::int64_t>{1, 2, 3});
    return (per_sample * batch.weight).mean();
}

struct SdxlSegmentShape {
    int width = 0, height = 0, batch = 0;
    bool operator<(const SdxlSegmentShape& other) const {
        return std::tie(width, height, batch) < std::tie(other.width, other.height, other.batch);
    }
};

std::set<SdxlSegmentShape> sdxl_segment_shapes(const TrainDataset& dataset, int begin, int end) {
    std::set<SdxlSegmentShape> shapes;
    for (int index = begin; index < end; ++index) {
        const auto& step = dataset.steps[static_cast<std::size_t>(index)];
        const auto& bucket = dataset.buckets[static_cast<std::size_t>(step.bucket)];
        shapes.insert({bucket.width, bucket.height, static_cast<int>(step.images.size())});
    }
    return shapes;
}

// Replays one complete optimizer step (forward, loss, backward, update) for
// every distinct batch shape of the segment on Meta, with the trainable state
// inside the trace. The peak over shapes is the segment's working set.
std::vector<StageResourcePlan> sdxl_train_segment_plans(const PreparedSdxlWeights& prepared,
    const TrainJob& job, const Gpu& card, int begin, int end) {
    const auto& params = job.train();
    const auto& run = *job.run();
    TrainState layout;
    {
        std::lock_guard lock(job.run()->mu);
        if (!run.state.initialised) return {};
        layout.slots = run.state.slots;
        layout.adapters = run.state.adapters;
        layout.numel = run.state.numel;
    }
    const auto dtype = prepared.inference_dtype;
    StageResourcePlan plan;
    auto model = sdxl_unet_plan_model(prepared, card, plan);
    plan.representation = "sdxl-train:" + plan.representation
        + ":adapter=" + params.adapter.type + ":rank=" + std::to_string(params.adapter.rank);
    plan.forward_count = static_cast<std::uint64_t>(std::max(1, end - begin));
    const auto modules = train::adapter_modules(*model, layout);
    const std::int64_t tokens = 77LL * params.max_chunks;
    {
        MetaAllocationTraceScope trace(512, true);
        MetaOperatorPlanningScope operators(card.cuda_index(), plan,
            fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index()));
        const auto meta = at::TensorOptions().device(at::kMeta);
        auto device = train::make_meta_state(layout);
        for (const auto& shape : sdxl_segment_shapes(*run.dataset, begin, end)) {
            const std::int64_t batch = shape.batch, h = shape.height / 8, w = shape.width / 8;
            SdxlTrainBatch inputs;
            inputs.latents = at::empty({batch, 4, h, w}, meta.dtype(at::kFloat));
            inputs.context = at::empty({batch, tokens, 2048}, meta.dtype(dtype));
            std::vector<at::Tensor> rows;
            for (std::int64_t row = 0; row < batch; ++row)
                rows.push_back(make_added_cond(at::empty({1, 1280}, meta.dtype(dtype)),
                    shape.height, shape.width, 0, 0, shape.height, shape.width));
            inputs.added = at::cat(rows, 0).to(dtype);
            inputs.noise = at::empty({batch, 4, h, w}, meta.dtype(at::kFloat));
            inputs.sigma = at::empty({batch, 1, 1, 1}, meta.dtype(at::kFloat));
            inputs.timestep = at::empty({batch}, meta.dtype(at::kFloat));
            inputs.weight = at::empty({batch}, meta.dtype(at::kFloat));
            at::Tensor loss;
            {
                train::StageThreadAutograd autograd;
                const auto table = train::bind_adapters(layout, device, modules, dtype);
                train::AdapterScope scope(&table);
                loss = sdxl_train_loss(model, inputs, prepared.checkpoint->v_pred, dtype);
                (loss * 1.0).backward();
            }
            at::Tensor finite;
            train::adamw_step(params.optimizer, device, params.optimizer.lr, 0, 1.0, finite);
            const auto report = at::stack({loss.detach(), finite});
        }
        const auto separated = plan.library_workspace_bytes;
        plan.activation_bytes = trace.peak_bytes() > separated ? trace.peak_bytes() - separated : 0;
        plan.workspace_reuse_bytes = trace.graph_pool_bytes();
    }
    plan.complete = true;
    return {std::move(plan)};
}

class SdxlTrainSegmentStage final : public Stage {
public:
    SdxlTrainSegmentStage(JobId job, SchedulingClass scheduling, ModelRef model,
                          const std::vector<OutputRef>& after, int begin, int end)
        : Stage(std::move(job), "train_sdxl_segment", scheduling, std::move(model)),
          begin_(begin), end_(end) {
        for (const auto& ref : after) declare_after(ref);
    }
    StageRole role() const override { return StageRole::Atomic; }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return identity_keys(*this, {ModelSubkind::SdxlUnet});
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        const auto job = train_job_for(*this);
        const auto request = train_request(*job);
        const auto prepared = request.prepared_sdxl ? request.prepared_sdxl->snapshot() : nullptr;
        if (!prepared || (!prepared->unet_representation && !prepared->unet_blocks)) return {};
        std::string shapes;
        for (const auto& shape : sdxl_segment_shapes(*job->run()->dataset, begin_, end_))
            shapes += ":" + std::to_string(shape.width) + "x" + std::to_string(shape.height)
                + "x" + std::to_string(shape.batch);
        const auto key = card.uuid() + ":train-segment:" + request.prepared_sdxl->commitment() + shapes
            + ":" + std::to_string(fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index()))
            + ":" + std::to_string(at::globalContext().deterministicCuDNN())
            + ":" + std::to_string(at::globalContext().allowTF32CuDNN());
        return cached_resource_plans(key, [&] {
            return sdxl_train_segment_plans(*prepared, *job, card, begin_, end_);
        });
    }

    void run(Lane& lane, StageBus&) override {
        const auto job = train_job_for(*this);
        const auto& params = job->train();
        const auto& run = job->run();
        const auto& dataset = *run->dataset;
        auto request = train_request(*job);
        auto* pipeline = sdxl_pipeline_for(lane, request);
        pipeline->set_stage_keep(keep_tokens(lane.card()));
        SDXLPipeline::HandleScope handles{pipeline};
        const auto prepared = request.prepared_sdxl->snapshot();
        if (!prepared) throw std::logic_error("training segment lost its prepared base model");
        const auto device = pipeline->device();
        const auto dtype = pipeline->inference_dtype();

        ResidentSdxlUnet resident(*pipeline);
        auto& unet = resident.unet();
        for (const auto& parameter : unet->parameters())
            if (parameter.requires_grad())
                throw std::logic_error("frozen base parameter still records gradients");

        TrainState host;
        {
            std::lock_guard lock(run->mu);
            host = run->state;
        }
        if (host.step != begin_)
            throw std::logic_error("training segment does not start at the committed step");
        auto state = train::make_device_state(host, device);
        const auto modules = train::adapter_modules(*unet, host);

        DDPMSchedule schedule;
        if (prepared->checkpoint->ztsnr) {
            schedule.sigmas = rescale_zero_terminal_snr_sigmas(schedule.sigmas);
            schedule.log_sigmas = torch::log(schedule.sigmas);
        }
        const bool v_prediction = prepared->checkpoint->v_pred;
        const bool scaled = dtype == at::kHalf;
        if (!scaled) host.loss_scale = 1.0;
        const auto total_steps = static_cast<std::int64_t>(dataset.steps.size());
        const std::int64_t tokens = 77LL * params.max_chunks;
        const auto segment_begin = std::chrono::steady_clock::now();

        for (int index = begin_; index < end_; ++index) {
            throw_if_cancelled();
            const auto& step = dataset.steps[static_cast<std::size_t>(index)];
            const auto& bucket = dataset.buckets[static_cast<std::size_t>(step.bucket)];
            const auto batch = static_cast<std::int64_t>(step.images.size());

            // Host side of the step: gather cached rows, sample timesteps.
            std::vector<torch::Tensor> latents, sequences, pooled;
            std::vector<float> sigmas, timesteps, weights;
            std::mt19937_64 rng(step.seed ^ 0x7153d5a5ULL);
            {
                std::lock_guard lock(run->mu);
                for (std::size_t row = 0; row < step.images.size(); ++row) {
                    const auto image = static_cast<std::size_t>(step.images[row]);
                    const bool flipped = step.flipped[row] && run->latents_flipped.size() > image
                        && run->latents_flipped[image].defined();
                    latents.push_back(flipped ? run->latents_flipped[image] : run->latents[image]);
                    const auto& text = step.variants[row] < 0 ? run->empty_text
                        : run->text[image].at(static_cast<std::size_t>(step.variants[row]));
                    sequences.push_back(text.sequence);
                    pooled.push_back(text.pooled);
                }
            }
            for (std::int64_t row = 0; row < batch; ++row) {
                const auto t = static_cast<int>(rng() % DDPMSchedule::num_timesteps);
                const double sigma = schedule.sigmas[t].item<float>();
                sigmas.push_back(static_cast<float>(sigma));
                timesteps.push_back(static_cast<float>(t));
                // Min-SNR weighting: SNR = 1/sigma^2; eps target weight
                // min(SNR, g)/SNR, v target weight min(SNR, g)/(SNR + 1).
                double weight = 1.0;
                if (params.noise.min_snr_gamma > 0.0) {
                    const double snr = 1.0 / (sigma * sigma);
                    const double clipped = std::min(snr, params.noise.min_snr_gamma);
                    weight = v_prediction ? clipped / (snr + 1.0) : clipped / snr;
                }
                weights.push_back(static_cast<float>(weight));
            }

            SdxlTrainBatch inputs;
            inputs.latents = transfer_prepared_tensor(torch::stack(latents, 0), device).to(at::kFloat);
            inputs.context = transfer_prepared_tensor(torch::stack(sequences, 0), device).to(dtype);
            if (inputs.context.size(1) != tokens)
                throw std::logic_error("cached caption does not have the training sequence length");
            const auto pooled_device = transfer_prepared_tensor(torch::stack(pooled, 0), device);
            std::vector<at::Tensor> rows;
            for (std::size_t row = 0; row < step.images.size(); ++row) {
                const auto& image = dataset.images[static_cast<std::size_t>(step.images[row])];
                rows.push_back(make_added_cond(pooled_device.narrow(0, static_cast<std::int64_t>(row), 1),
                    image.height, image.width, image.crop_top, image.crop_left, bucket.height, bucket.width));
            }
            inputs.added = at::cat(rows, 0).to(dtype);
            auto generator = make_job_generator(device, step.seed);
            const auto fp32 = at::TensorOptions().device(device).dtype(at::kFloat);
            inputs.noise = at::randn(inputs.latents.sizes(), generator, fp32);
            if (params.noise.offset > 0.0)
                inputs.noise = inputs.noise + params.noise.offset
                    * at::randn({batch, inputs.latents.size(1), 1, 1}, generator, fp32);
            inputs.sigma = transfer_prepared_tensor(
                torch::tensor(sigmas).view({batch, 1, 1, 1}), device);
            inputs.timestep = transfer_prepared_tensor(torch::tensor(timesteps), device);
            inputs.weight = transfer_prepared_tensor(torch::tensor(weights), device);

            at::Tensor loss;
            {
                train::StageThreadAutograd autograd;
                const auto table = train::bind_adapters(host, state, modules, dtype);
                train::AdapterScope scope(&table);
                loss = sdxl_train_loss(unet, inputs, v_prediction, dtype);
                (loss * host.loss_scale).backward();
            }
            at::Tensor finite;
            const double lr = train::learning_rate(params.optimizer, host.step, total_steps);
            train::adamw_step(params.optimizer, state, lr, host.step, host.loss_scale, finite);
            const auto report = transfer_prepared_tensor(at::stack({loss.detach(), finite}),
                                                         torch::Device(torch::kCPU));
            const double loss_value = report[0].item<float>();
            const bool stepped = report[1].item<float>() > 0.5f;
            if (stepped) {
                ++host.step;
                host.loss_ema = host.loss_ema == 0.0 ? loss_value : 0.98 * host.loss_ema + 0.02 * loss_value;
                // Dynamic loss scale for fp16: double after 2000 clean steps,
                // halve and skip the update when a gradient overflowed.
                if (scaled && ++host.scale_growth >= 2000) {
                    host.loss_scale *= 2.0;
                    host.scale_growth = 0;
                }
            } else {
                if (!scaled) throw std::runtime_error("training produced a non-finite gradient");
                host.loss_scale *= 0.5;
                host.scale_growth = 0;
                if (host.loss_scale < 1.0)
                    throw std::runtime_error("training loss scale collapsed: gradients are not finite");
                --index;   // the scheduled step has not been taken; run it again at the lower scale
            }
            if ((index - begin_) % 10 == 0 || index + 1 == end_)
                spdlog::info("[train] job={} step={}/{} epoch={} loss={:.5f} loss_ema={:.5f} lr={:.3e} scale={}",
                             job->id(), host.step, total_steps, step.epoch, loss_value, host.loss_ema, lr,
                             host.loss_scale);
            report_step(index + 1 - begin_, end_ - begin_);
        }

        // Commit: the host master becomes the state after this segment.
        train::commit_device_state(host, state);
        const double elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - segment_begin).count();
        std::lock_guard lock(run->mu);
        run->state = std::move(host);
        run->segment_step_ms.push_back(elapsed_ms / std::max(1, end_ - begin_));
        spdlog::info("[train] job={} segment steps={}..{} elapsed_ms={:.0f} ms_per_step={:.1f} cuda={}",
                     job->id(), begin_, end_, elapsed_ms, run->segment_step_ms.back(),
                     lane.card().cuda_index());
    }
private:
    int begin_, end_;
};

// ---------------------------------------------------------------------------
// Preview sampling: one image of a sample prompt, denoised here with the
// current adapter (or without it for the baseline), decoded by the stage below.
// ---------------------------------------------------------------------------

// One classifier-free-guidance UNet evaluation: the unconditional and
// conditional rows as one batch of two.
at::Tensor sdxl_sample_model(SDXLUNet& unet, const at::Tensor& x, const at::Tensor& timestep,
    const at::Tensor& context, const at::Tensor& added, double input_scale, double cfg,
    c10::ScalarType dtype) {
    const auto scaled = (x * input_scale).to(dtype);
    const auto out = unet->forward(at::cat({scaled, scaled}, 0), timestep, context, added, nullptr);
    const auto halves = out.chunk(2, 0);
    return (halves[0] + cfg * (halves[1] - halves[0])).to(x.scalar_type());
}

class SdxlTrainSampleStage final : public Stage {
public:
    SdxlTrainSampleStage(JobId job, SchedulingClass scheduling, ModelRef model,
                         const std::vector<OutputRef>& after, int sample, bool baseline)
        : Stage(std::move(job), "train_sdxl_preview", scheduling, std::move(model)),
          sample_(sample), baseline_(baseline) {
        for (const auto& ref : after) declare_after(ref);
        declare_output({0, 1});
    }
    StageRole role() const override { return StageRole::Atomic; }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return identity_keys(*this, {ModelSubkind::SdxlUnet});
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>&) const override {
        const auto job = train_job_for(*this);
        const auto request = train_request(*job);
        const auto prepared = request.prepared_sdxl ? request.prepared_sdxl->snapshot() : nullptr;
        if (!prepared || (!prepared->unet_representation && !prepared->unet_blocks)) return {};
        const auto& sample = job->train().samples.at(static_cast<std::size_t>(sample_));
        std::int64_t tokens = 0;
        TrainState layout;
        {
            std::lock_guard lock(job->run()->mu);
            const auto& run = *job->run();
            if (run.sample_text.size() <= static_cast<std::size_t>(sample_) || !run.state.initialised)
                return {};
            tokens = run.sample_text[static_cast<std::size_t>(sample_)].positive.sequence.size(0);
            layout.slots = run.state.slots;
            layout.adapters = run.state.adapters;
            layout.numel = run.state.numel;
        }
        const auto key = card.uuid() + ":train-preview:" + request.prepared_sdxl->commitment()
            + ":" + std::to_string(sample.width) + "x" + std::to_string(sample.height)
            + ":" + std::to_string(tokens) + ":" + std::to_string(baseline_)
            + ":" + std::to_string(fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index()))
            + ":" + std::to_string(at::globalContext().deterministicCuDNN())
            + ":" + std::to_string(at::globalContext().allowTF32CuDNN());
        return cached_resource_plans(key, [&] {
            StageResourcePlan plan;
            auto model = sdxl_unet_plan_model(*prepared, card, plan);
            plan.representation = "sdxl-train-preview:" + plan.representation;
            plan.forward_count = static_cast<std::uint64_t>(sample.steps);
            const auto dtype = prepared->inference_dtype;
            const auto modules = train::adapter_modules(*model, layout);
            torch::NoGradGuard no_grad;
            MetaAllocationTraceScope trace(512, true);
            MetaOperatorPlanningScope operators(card.cuda_index(), plan,
                fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index()));
            const auto meta = at::TensorOptions().device(at::kMeta);
            const std::int64_t h = sample.height / 8, w = sample.width / 8;
            train::DeviceState device;
            train::AdapterTable table;
            if (!baseline_) {
                device.params = at::empty({layout.numel}, meta.dtype(at::kFloat));
                table = train::bind_adapters(layout, device, modules, dtype);
            }
            train::AdapterScope scope(baseline_ ? nullptr : &table);
            const auto context = at::empty({2, tokens, 2048}, meta.dtype(dtype));
            const auto added = at::cat({
                make_added_cond(at::empty({1, 1280}, meta.dtype(dtype)), sample.height, sample.width, 0, 0,
                                sample.height, sample.width),
                make_added_cond(at::empty({1, 1280}, meta.dtype(dtype)), sample.height, sample.width, 0, 0,
                                sample.height, sample.width)}, 0).to(dtype);
            auto x = at::empty({1, 4, h, w}, meta.dtype(at::kFloat));
            const auto timestep = at::empty({2}, meta.dtype(at::kFloat));
            // One sampler step: the model evaluation and the Euler update.
            const auto out = sdxl_sample_model(model, x, timestep, context, added, 1.0, sample.cfg, dtype);
            const auto denoised = x - out;
            x = x + (x - denoised) * 1.0;
            const auto output = x.to(dtype);
            plan.output_bytes = aligned_device_tensor_bytes(output.nbytes());
            const auto separated = checked_resource_add(plan.output_bytes, plan.library_workspace_bytes);
            plan.activation_bytes = trace.peak_bytes() > separated ? trace.peak_bytes() - separated : 0;
            plan.workspace_reuse_bytes = trace.graph_pool_bytes();
            plan.complete = true;
            return std::vector<StageResourcePlan>{std::move(plan)};
        });
    }
    void run(Lane& lane, StageBus& bus) override {
        const auto job = train_job_for(*this);
        const auto& run = job->run();
        const auto& sample = job->train().samples.at(static_cast<std::size_t>(sample_));
        auto request = train_request(*job);
        auto* pipeline = sdxl_pipeline_for(lane, request);
        pipeline->set_stage_keep(keep_tokens(lane.card()));
        SDXLPipeline::HandleScope handles{pipeline};
        const auto prepared = request.prepared_sdxl->snapshot();
        if (!prepared) throw std::logic_error("training preview lost its prepared base model");
        const auto device = pipeline->device();
        const auto dtype = pipeline->inference_dtype();
        ResidentSdxlUnet resident(*pipeline);
        auto& unet = resident.unet();

        TrainState host;
        TrainRun::SampleText text;
        {
            std::lock_guard lock(run->mu);
            host = run->state;
            text = run->sample_text.at(static_cast<std::size_t>(sample_));
        }
        train::DeviceState state;
        train::AdapterTable table;
        if (!baseline_) {
            state.params = transfer_prepared_tensor(host.params, device);
            table = train::bind_adapters(host, state, train::adapter_modules(*unet, host), dtype);
        }
        train::AdapterScope scope(baseline_ ? nullptr : &table);

        DDPMSchedule schedule;
        if (prepared->checkpoint->ztsnr) {
            schedule.sigmas = rescale_zero_terminal_snr_sigmas(schedule.sigmas);
            schedule.log_sigmas = torch::log(schedule.sigmas);
        }
        const bool v_prediction = prepared->checkpoint->v_pred;
        const auto sigmas = build_sigmas(SigmaScheduler::Karras, sample.steps, schedule,
                                         torch::Device(torch::kCPU)).to(torch::kFloat32);
        const auto context = transfer_prepared_tensor(
            torch::stack({text.negative.sequence, text.positive.sequence}, 0), device).to(dtype);
        const auto pooled = transfer_prepared_tensor(
            torch::stack({text.negative.pooled, text.positive.pooled}, 0), device);
        const auto added = at::cat({
            make_added_cond(pooled.narrow(0, 0, 1), sample.height, sample.width, 0, 0, sample.height, sample.width),
            make_added_cond(pooled.narrow(0, 1, 1), sample.height, sample.width, 0, 0, sample.height, sample.width)},
            0).to(dtype);
        auto generator = make_job_generator(device, sample.seed);
        const auto fp32 = at::TensorOptions().device(device).dtype(at::kFloat);
        auto x = at::randn({1, 4, sample.height / 8, sample.width / 8}, generator, fp32)
            * static_cast<double>(sigmas[0].item<float>());
        // Euler steps over the Karras schedule.
        for (int step = 0; step < sample.steps; ++step) {
            throw_if_cancelled();
            const double sigma = sigmas[step].item<float>();
            const double next = sigmas[step + 1].item<float>();
            const float t = schedule.sigma_to_t(torch::tensor({static_cast<float>(sigma)})).item<float>();
            const auto timestep = at::full({2}, t, fp32);
            const auto out = sdxl_sample_model(unet, x, timestep, context, added,
                1.0 / std::sqrt(sigma * sigma + 1.0), sample.cfg, dtype);
            const auto denoised = v_prediction
                ? x * (1.0 / (sigma * sigma + 1.0)) - out * (sigma / std::sqrt(sigma * sigma + 1.0))
                : x - out * sigma;
            x = x + (x - denoised) * ((next - sigma) / sigma);
            report_step(step + 1, sample.steps);
        }
        bus.publish(id(), 0, x.to(dtype), device);
    }
private:
    int sample_;
    bool baseline_;
};

class SdxlTrainSampleDecodeStage final : public Stage {
public:
    SdxlTrainSampleDecodeStage(JobId job, SchedulingClass scheduling, ModelRef model,
                               OutputRef latent, int sample, std::string tag)
        : Stage(std::move(job), "train_sdxl_preview_decode", scheduling, std::move(model)),
          sample_(sample), tag_(std::move(tag)) {
        declare_input(latent);
    }
    StageRole role() const override { return StageRole::Atomic; }
    std::vector<ContentKey> keep_set(const Gpu&) const override {
        return identity_keys(*this, {ModelSubkind::SdxlVae});
    }
    std::vector<StageResourcePlan> resource_plans(const Gpu& card,
        const std::vector<torch::Tensor>& inputs) const override {
        const auto job = train_job_for(*this);
        auto request = train_request(*job);
        const auto prepared = request.prepared_sdxl ? request.prepared_sdxl->snapshot() : nullptr;
        if (!prepared || !prepared->metadata_ready || inputs.size() != 1 || !inputs.front().defined())
            return {};
        const auto& sample = job->train().samples.at(static_cast<std::size_t>(sample_));
        auto* dispatcher = dispatcher_for_generate();
        int max_batch = request.vae_tile_batch;
        if (max_batch <= 0) {
            max_batch = dispatcher->defaults().vae_tile_batch;
            for (const auto* lane : Gpus::instance().all_lanes()) {
                if (lane->card().cuda_index() != card.cuda_index()) continue;
                max_batch = eff_vae_tile_batch(dispatcher->gpu_config(lane->index()), dispatcher->defaults());
                break;
            }
        }
        // Rebuilt per call: the replay depends on the latent's device and
        // layout, which are only known once the producer has published.
        request.width = sample.width;
        request.height = sample.height;
        return sdxl_vae_resource_plans(*prepared, card, keep_set(card), sample.width, sample.height,
            /*encode=*/false, request.vae_tile_overlap, max_batch, request.vae_tile_size, request,
            /*source_prepared_pixels=*/false, inputs.front());
    }
    void run(Lane& lane, StageBus& bus) override {
        const auto job = train_job_for(*this);
        const auto& sample = job->train().samples.at(static_cast<std::size_t>(sample_));
        auto latent = take_or_cached(bus, 0, lane.card().device());
        auto request = train_request(*job);
        request.width = sample.width;
        request.height = sample.height;
        auto* pipeline = sdxl_pipeline_for(lane, request);
        pipeline->set_stage_keep(keep_tokens(lane.card()));
        const auto image = pipeline->vae_decode_x_final(latent, sample.width, sample.height, request);
        const auto directory = train_data_root() / "jobs" / job->id() / "previews";
        std::filesystem::create_directories(directory);
        const auto path = directory / (tag_ + "_" + std::to_string(sample_) + ".png");
        const auto png = encode_png_rgb(image.width, image.height,
            std::span<const std::uint8_t>(image.rgb.data(), image.rgb.size()));
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
        if (!out) throw std::runtime_error("cannot write training preview image");
        std::lock_guard lock(job->run()->mu);
        job->run()->sample_files.push_back(path.string());
        spdlog::info("[train] job={} preview {} sample={} -> {}", job->id(), tag_, sample_, path.string());
    }
private:
    int sample_;
    std::string tag_;
};

// ---------------------------------------------------------------------------
// Export (CPU lane): write the adapter file and publish it as the job result.
// ---------------------------------------------------------------------------
class TrainExportStage final : public Stage {
public:
    TrainExportStage(JobId job, SchedulingClass scheduling, ModelRef model,
                     const std::vector<OutputRef>& after)
        : Stage(std::move(job), std::string("train_") + std::string(family_to_string(model.family)) + "_export",
                scheduling, model) {
        for (const auto& ref : after) declare_after(ref);
    }
    StageRole role() const override { return StageRole::Prep; }
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    std::vector<StageResourcePlan> resource_plans(const Gpu&,
        const std::vector<torch::Tensor>&) const override { return {host_plan("train-export")}; }

    void run(Lane&, StageBus&) override {
        const auto job = train_job_for(*this);
        const auto& params = job->train();
        TrainState state;
        {
            std::lock_guard lock(job->run()->mu);
            state = job->run()->state;
        }
        if (state.step != static_cast<std::int64_t>(job->run()->dataset->steps.size()))
            throw std::logic_error("training export preceded the final optimizer step");
        std::map<std::string, torch::Tensor> tensors;
        for (const auto& slot : state.slots)
            tensors[slot.key] = state.params.narrow(0, slot.offset, elements(slot.shape))
                .view(slot.shape).to(torch::kHalf).contiguous();
        for (const auto& adapter : state.adapters)
            tensors[adapter.stem + ".alpha"] = torch::tensor(static_cast<float>(adapter.alpha)).to(torch::kHalf);
        std::map<std::string, std::string> metadata{
            {"ss_network_module", "networks.lora"},
            {"ss_network_dim", std::to_string(params.adapter.rank)},
            {"ss_network_alpha", std::to_string(params.adapter.alpha)},
            {"ss_base_model", params.model},
            {"ss_steps", std::to_string(state.step)},
            {"ss_dataset_sha256", params.dataset_sha256},
            {"modelspec.architecture", params.family == ModelFamily::SDXL
                ? "stable-diffusion-xl-v1-base/lora" : "anima/lora"},
        };
        const auto directory = train_data_root() / "jobs" / job->id();
        std::filesystem::create_directories(directory);
        const auto stem = params.output_name.empty() ? std::string("lora") : params.output_name;
        const auto path = directory / (stem + ".safetensors");
        safetensors_write(path, tensors, metadata);
        std::ifstream in(path, std::ios::binary);
        JobResult result;
        result.content_type = "application/octet-stream";
        result.bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        if (result.bytes.empty()) throw std::runtime_error("training export produced an empty file");
        spdlog::info("[train] job={} exported {} tensors bytes={} path={}", job->id(), tensors.size(),
                     result.bytes.size(), path.string());
        set_job_result(std::move(result));
    }
};

}  // namespace

std::vector<std::shared_ptr<Stage>> TrainJob::decompose(const StageDecomposerCtx& ctx) {
    const auto& dataset = *run_->dataset;
    const auto label = train_.model;
    const auto scheduling = sched_class();
    std::vector<std::shared_ptr<Stage>> stages;
    if (family() != ModelFamily::SDXL)
        throw std::runtime_error("training for this model family is not implemented yet");
    const auto ref = [&](ModelSubkind kind) { return ModelRef{ModelFamily::SDXL, kind, label}; };
    const auto push = [&](std::shared_ptr<Stage> stage) {
        stage->set_model_identity(params().prepared_sdxl);
        stages.push_back(std::move(stage));
        return static_cast<int>(stages.size()) - 1;
    };
    const int load = push(make_sdxl_load_prep_stage(ctx.job_id, scheduling, ref(ModelSubkind::SdxlUnet)));
    const int prep = push(std::make_shared<TrainPrepStage>(ctx.job_id, scheduling,
        ref(ModelSubkind::SdxlUnet), OutputRef{load, 0}));
    std::vector<OutputRef> caches;
    for (std::size_t bucket = 0; bucket < dataset.buckets.size(); ++bucket)
        caches.push_back({push(std::make_shared<SdxlTrainCacheLatentsStage>(ctx.job_id, scheduling,
            ref(ModelSubkind::SdxlVae), OutputRef{prep, 0}, static_cast<int>(bucket),
            dataset.buckets[bucket].width, dataset.buckets[bucket].height)), 0});
    caches.push_back({push(std::make_shared<SdxlTrainCacheTextStage>(ctx.job_id, scheduling,
        ref(ModelSubkind::SdxlClipL), OutputRef{prep, 0})), 0});
    // A preview set: one denoise + one decode stage per sample prompt. Returns
    // the denoise stages (what the next segment waits for, so a preview shows
    // the state it is named after) and appends the decodes to `finals`.
    std::vector<OutputRef> finals;
    const auto preview_set = [&](const std::vector<OutputRef>& after, const std::string& tag, bool baseline) {
        std::vector<OutputRef> denoises;
        for (std::size_t sample = 0; sample < train_.samples.size(); ++sample) {
            const int denoise = push(std::make_shared<SdxlTrainSampleStage>(ctx.job_id, scheduling,
                ref(ModelSubkind::SdxlUnet), after, static_cast<int>(sample), baseline));
            denoises.push_back({denoise, 0});
            finals.push_back({push(std::make_shared<SdxlTrainSampleDecodeStage>(ctx.job_id, scheduling,
                ref(ModelSubkind::SdxlVae), OutputRef{denoise, 0}, static_cast<int>(sample), tag)), 0});
        }
        return denoises;
    };
    const int total = static_cast<int>(dataset.steps.size());
    std::vector<OutputRef> ready = caches;
    if (train_.sample_baseline && !train_.samples.empty()) {
        const auto baseline = preview_set(caches, "base", true);
        ready.insert(ready.end(), baseline.begin(), baseline.end());
    }
    int next_preview_epoch = train_.sample_every_epochs;
    for (int begin = 0; begin < total; begin += segment_steps_) {
        const int end = std::min(total, begin + segment_steps_);
        const int segment = push(std::make_shared<SdxlTrainSegmentStage>(ctx.job_id, scheduling,
            ref(ModelSubkind::SdxlUnet), ready, begin, end));
        ready = {OutputRef{segment, 0}};
        // Preview after the segment that completes a preview epoch, and after the last step.
        const int epochs_done = dataset.steps_per_epoch > 0 ? end / dataset.steps_per_epoch : 0;
        const bool last = end == total;
        const bool epoch_preview = train_.sample_every_epochs > 0 && epochs_done >= next_preview_epoch;
        if (!train_.samples.empty() && (last || epoch_preview)) {
            const auto previews = preview_set(ready, last ? "final" : "epoch" + std::to_string(epochs_done), false);
            ready.insert(ready.end(), previews.begin(), previews.end());
            while (train_.sample_every_epochs > 0 && next_preview_epoch <= epochs_done)
                next_preview_epoch += train_.sample_every_epochs;
        }
    }
    finals.insert(finals.end(), ready.begin(), ready.end());
    push(std::make_shared<TrainExportStage>(ctx.job_id, scheduling, ref(ModelSubkind::SdxlUnet), finals));
    for (auto& stage : stages) {
        stage->set_service_tier(service_tier());
        stage->set_urgency_budget_ms(urgency_budget_ms());
    }
    return stages;
}

}  // namespace foxburrow
