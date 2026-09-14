#include "foxburrow/ltx_text.hpp"
#include "foxburrow/reduction_plan.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/block_prefetcher.hpp"
#include "foxburrow/pinned_staging.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include <ATen/cuda/CUDAContext.h>
#include <deque>

#include "foxburrow/cuda_arena.hpp"   // LifetimeScope -- weights are not Transient
#include "foxburrow/model_source.hpp"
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
torch::Tensor linear_streamed(nn::Linear& layer, const torch::Tensor& input) {
    const auto* metadata = MetaOperatorPlanningScope::current();
    const auto selected = StageResourcePlanScope::current();
    const StageResourcePlan* plan = metadata ? &metadata->plan() : selected.get();
    TORCH_CHECK(plan, "LTX projection requires a committed resource plan");
    const auto rows = plan->linear_output_tile;
    const auto weight = layer->weight, bias = layer->bias;
    if (metadata) {
        metadata->plan().compute_operations += 2.0 * input.numel() * weight.size(0);
        ++metadata->plan().operator_invocations;
    }
    if (rows == 0) {
        TORCH_CHECK(weight.device() == input.device(), "LTX resident projection has no resident weights");
        return torch::nn::functional::linear(input, weight, bias);
    }
    auto shape = input.sizes().vec(); shape.back() = weight.size(0);
    auto result = torch::empty(shape, input.options());
    if (input.is_meta()) {
        for (std::int64_t offset = 0; offset < weight.size(0); offset += rows) {
            const auto count = std::min(rows, weight.size(0) - offset);
            // The declared streaming ring owns these weights outside the
            // transient trace, just as a resident module owns its parameters.
            const auto tile = torch::nn::functional::linear(input, weight.narrow(0, offset, count), bias.narrow(0, offset, count));
            result.narrow(-1, offset, count).copy_(tile);
        }
        return result;
    }
    TORCH_CHECK(weight.device().is_cpu() && bias.device().is_cpu() && weight.is_contiguous() && bias.is_contiguous(),
                "LTX projection streaming requires final contiguous CPU rows");
    struct Slice { torch::Tensor weight, bias; std::int64_t offset = 0, rows = 0; };
    BlockPrefetcher prefetch(input.device(), input.scalar_type());
    prefetch.configure_lookahead(0, plan->prefetch_depth);
    std::deque<std::shared_ptr<Slice>> pending;
    const auto count = (weight.size(0) + rows - 1) / rows;
    const auto issue = [&](std::int64_t index) {
        if (index >= count) return;
        auto slice = std::make_shared<Slice>();
        slice->offset = index * rows; slice->rows = std::min(rows, weight.size(0) - slice->offset);
        prefetch.prefetch_via_loader("ltx-projection", [slice, weight, bias, input] {
            slice->weight = torch::empty({slice->rows, weight.size(1)}, input.options());
            slice->bias = torch::empty({slice->rows}, input.options());
            const auto stream = at::cuda::getCurrentCUDAStream(input.get_device()).stream();
            PinnedStagingRing::instance().copy_h2d(slice->weight.mutable_data_ptr(),
                weight.narrow(0, slice->offset, slice->rows).const_data_ptr(), slice->weight.nbytes(), stream, input.get_device());
            PinnedStagingRing::instance().copy_h2d(slice->bias.mutable_data_ptr(),
                bias.narrow(0, slice->offset, slice->rows).const_data_ptr(), slice->bias.nbytes(), stream, input.get_device());
        });
        pending.push_back(std::move(slice));
    };
    const auto depth = std::max(1, plan->prefetch_depth);
    for (int index = 0; index < depth; ++index) issue(index);
    for (std::int64_t index = 0; index < count; ++index) {
        prefetch.wait_for_next();
        const auto slice = pending.front(); pending.pop_front();
        issue(index + depth);
        const auto tile = torch::nn::functional::linear(input, slice->weight, slice->bias);
        result.narrow(-1, slice->offset, slice->rows).copy_(tile);
        const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
        auto& allocator = fb::FbCudaAllocator::instance();
        allocator.recordStream(slice->weight.storage().mutable_data_ptr(), stream);
        allocator.recordStream(slice->bias.storage().mutable_data_ptr(), stream);
    }
    return result;
}

}  // namespace

std::shared_ptr<const PreparedLtxText> prepare_ltx_text(
    const ModelSource& source, const std::string& positive,
    const std::optional<std::string>& negative) {
    if (fb::ExecutionScope::current())
        throw std::logic_error("LTX text preparation cannot occupy a GPU execution lane");
    torch::NoGradGuard no_grad;
    auto file = source.read();
    const auto tokenizer = file->prepare_metadata<Gemma3Tokenizer>([&]() {
        const auto proto = file->materialize("spiece_model");
        if (proto.scalar_type() != torch::kUInt8 || !proto.is_contiguous())
            throw std::runtime_error("LTX tokenizer source must be contiguous bytes");
        return std::make_shared<const Gemma3Tokenizer>(Gemma3Tokenizer::from_spiece_proto(
            proto.data_ptr<uint8_t>(), static_cast<std::size_t>(proto.nbytes())));
    });
    auto positive_tokens = tokenizer->encode(positive, true, LtxTextEncoderImpl::kMinTokens);
    std::optional<Gemma3Tokenizer::Encoded> negative_tokens;
    if (negative) negative_tokens = tokenizer->encode(*negative, true, LtxTextEncoderImpl::kMinTokens);
    const auto embedding = file->materialize_ready("model.embed_tokens.weight", torch::kBFloat16);
    if (embedding.dim() != 2 || !embedding.is_contiguous())
        throw std::runtime_error("LTX embedding source must be a contiguous matrix");
    const auto checked_product = [](std::size_t a, std::size_t b) {
        if (b && a > std::numeric_limits<std::size_t>::max() / b)
            throw std::overflow_error("LTX prepared text storage overflow");
        return a * b;
    };
    const auto row_bytes = checked_product(static_cast<std::size_t>(embedding.size(1)),
                                           embedding.element_size());
    std::size_t bytes = 0;
    const auto account = [&](const Gemma3Tokenizer::Encoded& tokens) {
        if (tokens.ids.size() != tokens.mask.size() || tokens.ids.empty() ||
            tokens.ids.size() > static_cast<std::size_t>(std::numeric_limits<int64_t>::max()))
            throw std::runtime_error("LTX tokenizer returned an invalid token layout");
        for (const auto size : {checked_product(tokens.ids.size(), row_bytes),
                               checked_product(tokens.mask.size(), sizeof(int64_t))}) {
            const auto aligned = HostWeightSlab::aligned_bytes(size);
            if (bytes > std::numeric_limits<std::size_t>::max() - aligned)
                throw std::overflow_error("LTX prepared text storage overflow");
            bytes += aligned;
        }
    };
    account(positive_tokens);
    if (negative_tokens) account(*negative_tokens);
    const auto allocator = file->storage_allocator();
    if (!allocator) throw std::logic_error("LTX prepared text source has no host admission owner");
    auto slab = HostWeightSlab::make(bytes, allocator(bytes));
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
            if (tokens.ids[i] < 0 || tokens.ids[i] >= embedding.size(0))
                throw std::runtime_error("LTX tokenizer produced a token outside the embedding vocabulary");
            if (tokens.mask[i] != 0 && tokens.mask[i] != 1)
                throw std::runtime_error("LTX tokenizer produced an invalid attention mask");
            std::memcpy(data + i * row_bytes, rows + static_cast<std::size_t>(tokens.ids[i]) * row_bytes,
                        row_bytes);
            prompt.real_tokens += tokens.mask[i];
        }
        if (!prompt.real_tokens) throw std::runtime_error("LTX text has no real tokens");
        std::memcpy(mask, tokens.mask.data(), count * sizeof(int64_t));
        prompt.embedding = torch::from_blob(data, {1, tensor_tokens, embedding.size(1)},
            [slab](void*) {}, torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCPU));
        prompt.mask = torch::from_blob(mask, {1, tensor_tokens}, [slab](void*) {},
            torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
        return prompt;
    };
    auto result = std::make_shared<PreparedLtxText>();
    result->source_content = source.content_tag();
    result->positive = gather(positive_tokens);
    if (negative_tokens) result->negative = gather(*negative_tokens);
    return result;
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
        TORCH_CHECK(entry && entry->shape.size() == 2, "missing LTX text projection: ", key);
        { MetaAllocationTracePause pause; linear = nn::Linear(entry->shape[1], entry->shape[0], true); }
        if (registered) register_module("video_aggregate_embed", linear);
        const auto install = [&] {
            for (auto* tensor : {&linear->weight, &linear->bias}) {
                const auto source = proj_f.materialize_ready(key + (tensor == &linear->weight ? ".weight" : ".bias"), dtype);
                if (device.is_meta()) tensor->set_data(torch::empty(source.sizes(), source.options().device(torch::kMeta)));
                else if (plan->linear_output_tile > 0) tensor->set_data(source);
                else {
                    tensor->set_data(torch::empty(source.sizes(), source.options().device(device)));
                    PinnedStagingRing::instance().copy_h2d(tensor->mutable_data_ptr(), source.const_data_ptr(), source.nbytes(),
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
}

torch::Tensor LtxTextEncoderImpl::project(const torch::Tensor& hidden,
                                          const torch::Tensor& mask) {
    TORCH_CHECK(hidden.dim() == 4, "ltx-text: expected [B,states,T,H]");
    const int64_t source_dim = hidden.size(3);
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
    if (mask.defined() && mask.numel() > 0) {
        auto m = mask.to(x.device()).to(torch::kBool).unsqueeze(-1);   // [B,T,1]
        x = torch::where(m, x, torch::zeros_like(x));
    }

    // sqrt(out_features / source_dim) — source_dim is ONE state's width.
    const double scale = std::sqrt(static_cast<double>(kContextDim) /
                                   static_cast<double>(source_dim));
    return linear_streamed(video_aggregate_embed, (x * scale).to(dt));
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
                                               c10::ScalarType dtype) {
    torch::NoGradGuard ng;
    TORCH_CHECK(audio_aggregate_embed, "ltx-text: no audio_aggregate_embed loaded");
    TORCH_CHECK(hidden.defined(), "ltx-text: encode_audio needs encode()'s hidden stack");
    auto x = hidden.movedim(1, -1).to(torch::kFloat32);
    auto r = torch::rsqrt(reduce_tensor(x.pow(2).contiguous(), 2, Fp32Reduction::Mean, true) + 1e-6);
    x = (x * r).flatten(2);
    const double sc = std::sqrt(2048.0 / static_cast<double>(hidden.size(3)));
    return linear_streamed(audio_aggregate_embed, (x * sc).to(dtype));
}

std::pair<torch::Tensor, torch::Tensor>
LtxTextEncoderImpl::encode(const PreparedLtxPrompt& prompt, torch::Device device,
                           c10::ScalarType dtype) {
    torch::NoGradGuard ng;
    if (!gemma) throw std::runtime_error("ltx-text: encode() before load()");
    const int64_t T = prompt.embedding.size(1);
    if (prompt.real_tokens < 1 || prompt.real_tokens > T)
        throw std::logic_error("LTX prepared text has an invalid real-token count");
    auto hidden = gemma->encode_all_hidden(prompt.embedding, prompt.mask, device, dtype);

    // TRIM the padding off before projecting (comfy/text_encoders/lt.py:167:
    //   out = out[:, :, -sum(attention_mask):]
    // ). Padding is on the LEFT, so the real tokens are the suffix.
    //
    // This is not cosmetic. Keeping all 1024 tokens hands the DiT ~1000 context
    // vectors derived from PAD positions; trimming lets the connector pad back
    // out to 1024 with its LEARNED REGISTERS instead, which is what the model
    // was trained to attend to.
    const int64_t n_real = prompt.real_tokens;
    if (n_real > 0 && n_real < hidden.size(2))
        hidden = hidden.narrow(2, hidden.size(2) - n_real, n_real).contiguous();
    spdlog::info("[ltx-text] {} real tokens of {} (trimmed)", n_real, T);

    // Return the hidden stack ALONGSIDE the projected context. It used to be
    // stashed in a member for encode_audio() to pick up; see there for why that
    // was unsafe on a shared per-card module. `.second` is empty when the caller
    // does not need it — the audio branch is the only consumer.
    return {project(hidden), hidden};
}




}  // namespace foxburrow
