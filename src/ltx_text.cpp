#include "foxburrow/module_load.hpp"
#include "foxburrow/resident_layout.hpp"   // DeclaredWeightFill: the text load's one slot
#include "foxburrow/failure.hpp"
#include "foxburrow/failure_throw.hpp"
#include "foxburrow/ltx_text.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/reduction_plan.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/block_prefetcher.hpp"
#include "foxburrow/pinned_staging.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include <ATen/cuda/CUDAContext.h>
#include <deque>

#include "foxburrow/cuda_arena.hpp"   // LifetimeScope -- weights are not Transient
#include "foxburrow/model_source.hpp"
#include "foxburrow/model_cache.hpp"
#include "foxburrow/model_base.hpp"
#include "foxburrow/weights.hpp"
#include "foxburrow/vmm_space.hpp"

#include <spdlog/spdlog.h>

#include <c10/cuda/CUDAGuard.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <fstream>
#include <stdexcept>

namespace foxburrow {

namespace {
// The two aggregate-embed heads are 1.44 GiB (video) and 0.72 GiB (audio) and
// each is used exactly ONCE per generation. Holding them on the card alongside
// Gemma's 10.9 GiB does not fit on 16 GiB, so they stay host-resident and are
// streamed in for their single matmul. At ~5 GB/s that is ~0.3 s, against 2.2
// GiB of VRAM that the DiT needs far more than we do.
torch::Tensor linear_streamed(nn::Linear& layer, const torch::Tensor& input,
                              BlockPrefetcher* projections) {
    const auto* metadata = MetaOperatorPlanningScope::current();
    const auto selected = StageResourcePlanScope::current();
    const StageResourcePlan* plan = metadata ? &metadata->plan() : selected.get();
    TORCH_CHECK(plan, "LTX projection requires a committed resource plan");
    const auto rows = plan->linear_output_tile;
    const auto weight = layer->weight, bias = layer->bias;
    if (metadata) {
        fb::count_work(fb::numel(input) * (2 * fb::weight_sizes(weight)[0]), 1);
    }
    if (rows == 0) {
        TORCH_CHECK(weight.device() == input.device(), "LTX resident projection has no resident weights");
        return fb::linear(input, weight, bias);
    }
    const auto out_features = fb::weight_sizes(weight)[0];
    auto shape = fb::shape(input); shape.back() = out_features;
    auto result = fb::empty(shape, input.options());
    if (input.is_meta()) {
        fb::plan_chunks("ltx_text_projection_tiles", out_features, rows, [&](const plan::Dim& offset, const plan::Dim& count) {
            // The declared streaming ring owns these weights outside the
            // transient trace, just as a resident module owns its parameters.
            const auto tile = fb::linear(input, fb::narrow(weight, 0, offset, count),
                                                            fb::narrow(bias, 0, offset, count));
            fb::narrow(result, -1, offset, count).copy_(tile);
        }, fb::RepeatPasses::InPlace);
        return result;
    }
    TORCH_CHECK(weight.device().is_cpu() && bias.device().is_cpu() && weight.is_contiguous() && bias.is_contiguous(),
                "LTX projection streaming requires final contiguous CPU rows");
    struct Slice { torch::Tensor weight, bias; std::int64_t offset = 0, rows = 0; };
    TORCH_CHECK(projections, "LTX streamed projections require their stage-owned ring");
    auto& prefetch = *projections;
    prefetch.configure_lookahead();
    std::deque<std::shared_ptr<Slice>> pending;
    const auto count = (out_features + rows - 1) / rows;
    const auto issue = [&](std::int64_t index) {
        if (index >= count) return;
        auto slice = std::make_shared<Slice>();
        slice->offset = index * rows; slice->rows = std::min(rows, out_features - slice->offset);
        prefetch.prefetch_via_loader("ltx-projection", [slice, weight, bias, input] {
            slice->weight = torch::empty({slice->rows, fb::weight_sizes(weight)[1]}, input.options());
            slice->bias = torch::empty({slice->rows}, input.options());
            const auto stream = at::cuda::getCurrentCUDAStream(input.get_device()).stream();
            PinnedStagingRing::instance().copy_h2d(slice->weight.mutable_data_ptr(),
                weight.narrow(0, slice->offset, slice->rows).const_data_ptr(), fb::weight_bytes(slice->weight), stream, input.get_device());
            PinnedStagingRing::instance().copy_h2d(slice->bias.mutable_data_ptr(),
                bias.narrow(0, slice->offset, slice->rows).const_data_ptr(), fb::weight_bytes(slice->bias), stream, input.get_device());
        });
        pending.push_back(std::move(slice));
    };
    const auto depth = std::max(1, plan->prefetch_depth);
    for (int index = 0; index < depth; ++index) issue(index);
    // (the tiles as the plan's own loop, the trace's "ltx_text_projection_tiles": a run that did not announce it
    //  left the stage's cursor stopped at that loop, every allocation after the first projection the pool's --
    //  9.6 (c10'), 12-21: 1.1 GiB of run-only peak in every LTX text encode)
    std::int64_t index = 0;
    fb::plan_chunks("ltx_text_projection_tiles", out_features, rows, [&](const plan::Dim& offset, const plan::Dim&) {
        prefetch.wait_for_next();
        const auto slice = pending.front(); pending.pop_front();
        if (offset.traced_value() != slice->offset)
            throw std::logic_error("LTX projection: the plan's tile is not the slice streamed for it");
        issue(index + depth);
        ++index;
        const auto tile = fb::linear(input, slice->weight, slice->bias);
        result.narrow(-1, slice->offset, slice->rows).copy_(tile);
        const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
        auto& allocator = fb::FbCudaAllocator::instance();
        allocator.recordStream(slice->weight.storage().mutable_data_ptr(), stream);
        allocator.recordStream(slice->bias.storage().mutable_data_ptr(), stream);
    }, fb::RepeatPasses::InPlace);
    return result;
}

}  // namespace

namespace {
class LtxPreparedTextModel final : public HostOnlyModel {
public:
    LtxPreparedTextModel(ContentKey key, std::shared_ptr<const PreparedLtxText> value)
        : HostOnlyModel(std::move(key)), text(std::move(value)) {}
    std::size_t host_bytes() const noexcept override { return text->storage->capacity(); }
    void for_each_host_alloc(const HostAllocationVisitor& visit) const override {
        visit(text->storage.get(), text->storage->capacity(), text->storage->accounting_owner());
    }
    const std::shared_ptr<const PreparedLtxText> text;
};
} // namespace

LtxTextPreparationPlan plan_ltx_text(const ModelSource& source,
    const std::string& positive, const std::optional<std::string>& negative) {
    if (fb::ExecutionScope::current())
        throw std::logic_error("LTX text planning cannot occupy a GPU execution lane");
    torch::NoGradGuard no_grad;
    LtxTextPreparationPlan plan;
    plan.source_content = source.content_tag();
    // Tokenizer bytes are a small selected metadata prerequisite; no Gemma
    // matrix is acquired before the complete source-plus-gather promise.
    const auto tokenizer_source = source.selected({"spiece_model"});
    const auto tokenizer_owner = tokenizer_source.prepare(
        ModelRef{ModelFamily::LTX, ModelSubkind::LtxGemma, "LTX tokenizer"});
    const auto file = tokenizer_source.read();
    const auto tokenizer = file->prepare_metadata<Gemma3Tokenizer>([&]() {
        const auto proto = file->materialize("spiece_model");
        if (proto.scalar_type() != torch::kUInt8 || !fb::is_contiguous(proto))
            throw JobFailure(ErrorReason::ModelUnusable, "LTX tokenizer source must be contiguous bytes");
        return std::make_shared<const Gemma3Tokenizer>(Gemma3Tokenizer::from_spiece_proto(
            proto.data_ptr<uint8_t>(), fb::weight_bytes(proto)));
    });
    plan.positive = tokenizer->encode(positive, true, LtxTextEncoderImpl::kMinTokens);
    if (negative) plan.negative = tokenizer->encode(*negative, true, LtxTextEncoderImpl::kMinTokens);
    const auto embedding = source.get("model.embed_tokens.weight");
    if (!embedding || embedding->shape.size() != 2 || embedding->shape[0] <= 0 || embedding->shape[1] <= 0)
        throw std::runtime_error("LTX embedding header must describe a nonempty matrix");
    plan.vocabulary = embedding->shape[0]; plan.hidden = embedding->shape[1];
    const auto checked_product = [](std::size_t a, std::size_t b) {
        if (b && a > std::numeric_limits<std::size_t>::max() / b)
            throw std::overflow_error("LTX prepared text storage overflow");
        return a * b;
    };
    const auto row_bytes = checked_product(static_cast<std::size_t>(plan.hidden),
                                           sizeof(at::BFloat16));
    std::size_t bytes = 0;
    const auto account = [&](const Gemma3Tokenizer::Encoded& tokens) {
        if (tokens.ids.size() != tokens.mask.size() || tokens.ids.empty() ||
            tokens.ids.size() > static_cast<std::size_t>(std::numeric_limits<int64_t>::max()))
            throw std::logic_error("LTX tokenizer returned an invalid token layout");
        for (const auto size : {checked_product(tokens.ids.size(), row_bytes),
                               checked_product(tokens.mask.size(), sizeof(int64_t))}) {
            const auto aligned = HostWeightSlab::aligned_bytes(size);
            if (bytes > std::numeric_limits<std::size_t>::max() - aligned)
                throw std::overflow_error("LTX prepared text storage overflow");
            bytes += aligned;
        }
    };
    account(plan.positive);
    if (plan.negative) account(*plan.negative);
    plan.destination_bytes = bytes;
    ContentDigest identity;
    identity.field("ltx-prompt-gather-v1"); identity.field(plan.source_content);
    identity.field(positive); identity.integer(negative.has_value());
    if (negative) identity.field(*negative);
    plan.key = {ModelRef{ModelFamily::LTX, ModelSubkind::LtxGemma, "LTX prompt gather"},
                payload_hash_of(identity.finish())};
    return plan;
}

std::shared_ptr<const PreparedLtxText> prepare_ltx_text(
    const ModelSource& source, const LtxTextPreparationPlan& plan) {
    if (fb::ExecutionScope::current())
        throw std::logic_error("LTX text preparation cannot occupy a GPU execution lane");
    if (source.content_tag() != plan.source_content)
        throw std::logic_error("LTX prompt gather source differs from its plan");
    auto& pool = ModelCache::system().pool_for(plan.key.type());
    auto owner = pool.get_or_prepare(plan.key, [&](ModelPool::Preparation& preparation) -> std::shared_ptr<ModelBase> {
        torch::NoGradGuard no_grad;
        const auto file = source.read();
        const auto embedding = file->materialize_ready("model.embed_tokens.weight", torch::kBFloat16);
        const auto table = fb::weight_sizes(embedding);   // (the host table's)
        if (table.size() != 2 || !fb::is_contiguous(embedding) ||
            table[0] != plan.vocabulary || table[1] != plan.hidden)
            throw std::runtime_error("LTX embedding source differs from its metadata plan");
        const auto row_bytes = static_cast<std::size_t>(plan.hidden) * sizeof(at::BFloat16);
        preparation.reserve(plan.destination_bytes);
        auto slab = HostWeightSlab::make(plan.destination_bytes, preparation.storage(plan.destination_bytes));
        if (!slab) throw std::runtime_error("LTX prepared text host storage allocation failed");
        const auto gather = [&](const Gemma3Tokenizer::Encoded& tokens) {
            PreparedLtxPrompt prompt;
            const auto count = tokens.ids.size();
            const auto tensor_tokens = static_cast<int64_t>(count);
            auto* data = slab->take(count * row_bytes);
            auto* mask = slab->take(count * sizeof(int64_t));
            if (!data || !mask) throw std::logic_error("LTX prepared text exceeded its declared layout");
            const auto* rows = static_cast<const uint8_t*>(embedding.const_data_ptr());
            for (std::size_t i = 0; i < count; ++i) {
                if (tokens.ids[i] < 0 || tokens.ids[i] >= table[0])
                    throw std::runtime_error("LTX tokenizer produced a token outside the embedding vocabulary");
                if (tokens.mask[i] != 0 && tokens.mask[i] != 1)
                    throw std::logic_error("LTX tokenizer produced an invalid attention mask");
                std::memcpy(data + i * row_bytes, rows + static_cast<std::size_t>(tokens.ids[i]) * row_bytes,
                            row_bytes);
                prompt.real_tokens += tokens.mask[i];
            }
            if (!prompt.real_tokens) throw std::runtime_error("LTX text has no real tokens");
            std::memcpy(mask, tokens.mask.data(), count * sizeof(int64_t));
            prompt.embedding = torch::from_blob(data, {1, tensor_tokens, table[1]},
                [slab](void*) {}, torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCPU));
            prompt.mask = torch::from_blob(mask, {1, tensor_tokens}, [slab](void*) {},
                torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
            return prompt;
        };
        auto result = std::make_shared<PreparedLtxText>();
        result->source_content = plan.source_content;
        result->storage = slab;
        result->positive = gather(plan.positive);
        if (plan.negative) result->negative = gather(*plan.negative);
        return std::make_shared<LtxPreparedTextModel>(plan.key, std::move(result));
    });
    const auto master = std::dynamic_pointer_cast<LtxPreparedTextModel>(owner);
    if (!master) throw std::logic_error("LTX prompt gather key collided with another host model");
    return std::shared_ptr<const PreparedLtxText>(master, master->text.get());
}


LtxTextEncoderImpl::LtxTextEncoderImpl() = default;

void LtxTextEncoderImpl::load(const WeightSource& gemma_f, const WeightSource& proj_f,
                              torch::Device device, c10::ScalarType dtype) {
    torch::NoGradGuard ng;
    // WEIGHTS, not Transient (section 0.1). The nested gemma->load() carries its
    // own scope, but the aggregate-embedding projections loaded further down do
    // not -- they allocate here, directly, and without this they inherit the
    // stage's Transient bracket. Declaring it at the top covers both.
    fb::LifetimeScope _fb_weights(fb::Lifetime::Weights);
    // One weight slot for every resident tensor of the load (E29: the per-tensor Gemma walk into a fragmented
    // durable band passed the budget inside its plan, 12-20), at the plan's declared layout, validated after (E57).
    const auto declared = StageResourcePlanScope::current();
    const bool projections_resident = !declared || declared->linear_output_tile == 0;
    const DeclaredWeightFill fill(device, "ltx-text", DeclaredWeightFill::Covers::stage,
                                  DeclaredWeightFill::Key::tenant, declared != nullptr);

    auto cfg = Gemma3EncoderImpl::config_from(gemma_f);
    { MetaAllocationTracePause pause; gemma = register_module("gemma", Gemma3Encoder(cfg)); }
    gemma->load(gemma_f, device, dtype);

    const std::string base = "text_embedding_projection.video_aggregate_embed";
    auto we = proj_f.get(base + ".weight");
    if (!we || we->shape.size() != 2)
        throw std::runtime_error("ltx-text: missing " + base + ".weight");
    const int64_t out_f = we->shape[0], in_f = we->shape[1];
    if (in_f != cfg.hidden * (cfg.layers + 1))
        throw std::runtime_error("ltx-text: projection expects " + std::to_string(in_f) +
                                 " inputs but the encoder produces " +
                                 std::to_string(cfg.hidden * (cfg.layers + 1)));

    const auto* metadata = MetaOperatorPlanningScope::current();
    const auto selected = StageResourcePlanScope::current();
    const auto* plan = metadata ? &metadata->plan() : selected.get();
    TORCH_CHECK(plan, "LTX text load requires its selected projection representation");
    const auto make_projection = [&](const std::string& key, nn::Linear& linear, bool registered) {
        const auto entry = proj_f.get(key + ".weight");
        FB_CHECK_REASON(entry && entry->shape.size() == 2, ::foxburrow::ErrorReason::ModelUnusable,
                        "missing LTX text projection: ", key);
        {
            MetaAllocationTracePause pause;
            ShapeModuleConstructionScope shape;
            linear = nn::Linear(entry->shape[1], entry->shape[0], true);
        }
        if (registered) register_module("video_aggregate_embed", linear);
        const auto install = [&] {
            for (auto* tensor : {&linear->weight, &linear->bias}) {
                const auto source = proj_f.materialize_ready(key + (tensor == &linear->weight ? ".weight" : ".bias"), dtype);
                if (device.is_meta()) bind_inference_tensor(*tensor, torch::empty(fb::weight_sizes(source), source.options().device(torch::kMeta)));
                else if (plan->linear_output_tile > 0) bind_inference_tensor(*tensor, source);
                else {
                    bind_inference_tensor(*tensor, torch::empty(fb::weight_sizes(source), source.options().device(device)));
                    PinnedStagingRing::instance().copy_h2d(tensor->mutable_data_ptr(), source.const_data_ptr(), fb::weight_bytes(source),
                        at::cuda::getCurrentCUDAStream(device.index()).stream(), device.index());
                }
            }
        };
        if (device.is_meta() && plan->linear_output_tile > 0) { MetaAllocationTracePause pause; install(); }
        else install();
    };
    make_projection(base, video_aggregate_embed, true);
    make_projection("text_embedding_projection.audio_aggregate_embed", audio_aggregate_embed, false);

    spdlog::info("[ltx-text] projection {} -> {} loaded ({} states x {})",
                 in_f, out_f, cfg.layers + 1, cfg.hidden);
    if (fill.active()) {
        ResidentTensors resident(device);
        add_resident(resident, projections_resident);
        fill.validate(resident);
    }
}

void LtxTextEncoderImpl::add_resident(ResidentTensors& tensors, bool projections) const {
    tensors.module(*gemma, "gemma.");
    if (!projections) return;
    for (const auto& [name, linear] : {std::pair{"video_aggregate_embed", video_aggregate_embed},
                                       std::pair{"audio_aggregate_embed", audio_aggregate_embed}}) {
        tensors.add(std::string(name) + ".weight", linear->weight);
        tensors.add(std::string(name) + ".bias", linear->bias);
    }
}

torch::Tensor LtxTextEncoderImpl::project(const torch::Tensor& hidden, BlockPrefetcher* projections,
                                          const torch::Tensor& mask) {
    TORCH_CHECK(hidden.dim() == 4, "ltx-text: expected [B,states,T,H]");
    const int64_t source_dim = fb::raw_size(hidden, 3);   // (one state's width: the model's)
    const auto dt = hidden.scalar_type();

    // [B,states,T,H] -> [B,T,H,states]: the concatenation is HIDDEN-major and
    // state-minor, so feature index = h * states + state. Flattening the other
    // way round runs and produces garbage the DiT will happily denoise.
    auto x = hidden.movedim(1, -1).to(torch::kFloat32);

    // RMS-normalise each state's own 3840-vector independently (dim 2 is H).
    auto r = torch::rsqrt(reduce_tensor(x.pow(2).contiguous(), 2, Fp32Reduction::Mean, true) + 1e-6);
    x = (x * r).flatten(2);                       // [B, T, H*states]

    // Zero the PADDING positions. Left padding means the pad block is the
    // PREFIX, so without this the first ~1000 context tokens carry real
    // activations instead of zeros.
    if (mask.defined() && fb::numel(mask) > 0) {
        auto m = transfer_prepared_tensor(mask, x.device()).to(torch::kBool).unsqueeze(-1);   // [B,T,1]
        x = torch::where(m, x, torch::zeros_like(x));
    }

    // sqrt(out_features / source_dim) — source_dim is ONE state's width.
    const double scale = std::sqrt(static_cast<double>(kContextDim) /
                                   static_cast<double>(source_dim));
    return linear_streamed(video_aggregate_embed, (x * scale).to(dt), projections);
}

// Takes the hidden stack EXPLICITLY rather than reading it back off the module.
//
// It used to consume a `last_hidden_` member that encode() left behind, with the
// "call me right after encode() with the same prompt" precondition enforced by
// nothing at all — the prompt and device parameters were ignored, and the only
// check was `last_hidden_.defined()`. That module is a per-CARD shared
// ComponentStore copy, so with parallel_stages > 1 two lanes running
// stage_text_encode concurrently would interleave: lane A's encode() stores its
// stack, lane B's encode() overwrites it, and lane A's encode_audio() then
// builds an audio context from B'S PROMPT. Silently — same shapes, no error, a
// video whose audio branch was conditioned on someone else's text.
//
// Passing it as an argument makes the handoff a data dependency the compiler
// enforces, which no amount of commenting could.
torch::Tensor LtxTextEncoderImpl::encode_audio(const torch::Tensor& hidden,
                                               c10::ScalarType dtype, BlockPrefetcher* projections) {
    torch::NoGradGuard ng;
    TORCH_CHECK(audio_aggregate_embed, "ltx-text: no audio_aggregate_embed loaded");
    TORCH_CHECK(hidden.defined(), "ltx-text: encode_audio needs encode()'s hidden stack");
    auto x = hidden.movedim(1, -1).to(torch::kFloat32);
    auto r = torch::rsqrt(reduce_tensor(x.pow(2).contiguous(), 2, Fp32Reduction::Mean, true) + 1e-6);
    x = (x * r).flatten(2);
    const double sc = std::sqrt(2048.0 / static_cast<double>(fb::raw_size(hidden, 3)));
    return linear_streamed(audio_aggregate_embed, (x * sc).to(dtype), projections);
}

std::pair<torch::Tensor, torch::Tensor>
LtxTextEncoderImpl::encode(const LtxPromptTensors& prompt, torch::Device device,
                           c10::ScalarType dtype, BlockPrefetcher* projections) {
    torch::NoGradGuard ng;
    if (!gemma) throw std::runtime_error("ltx-text: encode() before load()");
    const auto T = fb::dim(prompt.embedding, 1);   // (the real-token range: encode_all_hidden's check)
    auto hidden = gemma->encode_all_hidden(prompt.embedding, prompt.mask,
                                           prompt.real_tokens, device, dtype);
    // (log only: no guard)
    spdlog::info("[ltx-text] {} real tokens of {} (trimmed)", prompt.real_tokens.scalar().as_scalar_argument(),
                 T.scalar().as_scalar_argument());

    // Return the hidden stack ALONGSIDE the projected context. It used to be
    // stashed in a member for encode_audio() to pick up; see there for why that
    // was unsafe on a shared per-card module. `.second` is empty when the caller
    // does not need it — the audio branch is the only consumer.
    return {project(hidden, projections), hidden};
}

torch::Tensor LtxTextEncoderImpl::encode_context(const LtxPromptTensors& positive, const LtxPromptTensors* negative,
        torch::Device device, c10::ScalarType dtype, BlockPrefetcher* projections) {
    // (each branch's hidden stack is freed before the next branch encodes)
    const auto branch = [&](const LtxPromptTensors& prompt) {
        auto [context, hidden] = encode(prompt, device, dtype, projections);
        auto audio = encode_audio(hidden, dtype, projections);
        return std::pair<torch::Tensor, torch::Tensor>{std::move(context), std::move(audio)};
    };
    auto [video, audio] = branch(positive);
    if (negative) {
        auto [negative_video, negative_audio] = branch(*negative);
        // (the two decisions once each: the video and audio contexts share their prompt's length)
        const auto positive_tokens = fb::dim(video, 1), negative_tokens = fb::dim(negative_video, 1);
        const auto tokens = plan::max(positive_tokens, negative_tokens);
        const bool pad_positive = positive_tokens != tokens, pad_negative = negative_tokens != tokens;
        const auto pad = [&tokens](const torch::Tensor& tensor, bool short_prompt) {
            return short_prompt ? fb::pad(tensor, {0, 0, 0, tokens - fb::dim(tensor, 1)}) : tensor;
        };
        video = torch::cat({pad(video, pad_positive), pad(negative_video, pad_negative)}, 0);
        audio = torch::cat({pad(audio, pad_positive), pad(negative_audio, pad_negative)}, 0);
    }
    return torch::cat({video, audio}, 2).contiguous();
}




}  // namespace foxburrow
