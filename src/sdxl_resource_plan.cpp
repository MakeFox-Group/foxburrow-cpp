#include "foxburrow/sdxl_resource_plan.hpp"

#include "foxburrow/convolution_plan.hpp"
#include "foxburrow/attention_plan.hpp"
#include "foxburrow/resource_liveness.hpp"
#include "foxburrow/reduction_plan.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/prepared_sdxl_model.hpp"
#include "foxburrow/sdxl_checkpoint.hpp"
#include "foxburrow/lora.hpp"
#include "foxburrow/sdxl_components.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/fp8_native.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/sdxl_vae_execution.hpp"
#include "foxburrow/dispatcher.hpp"
#include "foxburrow/job.hpp"
#include "foxburrow/runtime_tuning.hpp"

#include <ATen/Context.h>

#include <algorithm>
#include <charconv>
#include <functional>
#include <string_view>
#include <unordered_map>

namespace foxburrow {
namespace {
using Shape = std::vector<std::int64_t>;
using PlannedValue = ResourceLiveness::Value;

AutoencoderKL make_sdxl_vae_shape(const PreparedSdxlWeights& prepared,
                                 std::size_t& resident, std::size_t& upload) {
    std::unordered_map<std::string, Shape> shapes;
    const auto add = [&](std::string key, Shape shape) {
        if (key.starts_with("first_stage_model.")) key.erase(0, 18);
        shapes.emplace(std::move(key), std::move(shape));
    };
    if (!prepared.embedded_vae && prepared.verified_vae_source) {
        for (const auto& key : prepared.verified_vae_source.keys())
            if (const auto entry = prepared.verified_vae_source.get(key)) add(key, entry->shape);
    } else if (prepared.checkpoint && prepared.checkpoint->vae) {
        for (const auto& key : prepared.checkpoint->vae->keys())
            if (const auto* tensor = prepared.checkpoint->vae->get(key)) add(key, tensor->sizes().vec());
    } else throw std::logic_error("VAE planning preceded prepared source metadata");
    ShapeModuleConstructionScope construction;
    AutoencoderKL model(true);
    const auto bind = [&](const std::string& name, const torch::Tensor& target) {
        const auto found = shapes.find(name);
        if (found == shapes.end() || found->second != target.sizes().vec())
            throw std::logic_error("VAE prepared tensor topology mismatch: " + name);
        const auto storage = at::empty(found->second,
            at::TensorOptions().device(at::kMeta).dtype(prepared.vae_dtype));
        bind_inference_tensor(target, storage);
        resident = checked_resource_add(resident, aligned_device_tensor_bytes(storage.nbytes()));
        upload = checked_resource_add(upload, storage.nbytes());
    };
    for (const auto& entry : model->named_parameters()) bind(entry.key(), entry.value());
    for (const auto& entry : model->named_buffers()) bind(entry.key(), entry.value());
    model->eval();
    return model;
}
}

std::vector<StageResourcePlan> sdxl_vae_resource_plans(
    const PreparedSdxlWeights& prepared, const Gpu& card,
    const std::vector<ContentKey>& components, int width, int height,
    bool encode, int overlap, int max_tile_batch, int requested_tile,
    const GenerateParams& request, bool source_prepared_pixels, const torch::Tensor& latent) {
    if (width <= 0 || height <= 0 || width % 8 || height % 8)
        throw std::invalid_argument("VAE resource plan requires positive pixel dimensions divisible by eight");
    max_tile_batch = std::max(1, max_tile_batch);
    std::vector<int> tiles;
    if (requested_tile > 0) tiles.push_back(encode ? std::max(8, requested_tile) : requested_tile);
    else {
        tiles.push_back(0);
        const int minimum = encode ? 8 : 1;
        for (int tile = std::max(width, height) / 16; tile >= minimum; tile /= 2)
            tiles.push_back(tile);
        if (tiles.back() != minimum) tiles.push_back(minimum);
    }
    torch::NoGradGuard no_grad;
    std::size_t resident = 0, upload = 0;
    auto model = make_sdxl_vae_shape(prepared, resident, upload);
    // Bus latents are already physically charged; CPU image sources have no
    // device storage until the exact upload expression below executes.
    torch::Tensor external;
    if (encode) external = at::empty({height, width, 3},
        at::TensorOptions().device(at::kMeta).dtype(at::kByte));
    else {
        if (!latent.defined() || latent.sizes().vec() != Shape{1, 4, height / 8, width / 8})
            throw std::logic_error("VAE decode planning requires the actual latent geometry");
        // A same-card bus take preserves strides. Cross-card transport makes
        // the source contiguous before its peer copy.
        external = latent.device() == card.device()
            ? at::empty_strided(latent.sizes(), latent.strides(), latent.options().device(at::kMeta))
            : at::empty(latent.sizes(), latent.options().device(at::kMeta));
    }
    std::vector<StageResourcePlan> alternatives;
    for (const int tile : tiles) {
        for (int batch = tile ? max_tile_batch : 1;; batch = std::max(1, batch / 2)) {
            StageResourcePlan plan;
            plan.representation = std::string("sdxl-vae-") + (encode ? "encode-" : "decode-")
                + std::to_string(static_cast<int>(prepared.vae_dtype));
            plan.retained_components = components;
            plan.tile_width = plan.tile_height = tile;
            plan.tile_batch = batch;
            plan.resident_weights_bytes = resident;
            plan.initial_h2d_bytes = upload;
            MetaAllocationTraceScope trace(512, true);
            MetaOperatorPlanningScope operators(card.cuda_index(), plan,
                fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index()));
            torch::Tensor output;
            if (encode) {
                torch::Tensor input;
                if (source_prepared_pixels) {
                    if (!request.prepared_inpaint || !request.prepared_inpaint->encode_image.defined())
                        throw std::logic_error("VAE encode planning preceded CPU image preparation");
                    input = request.prepared_inpaint->encode_image.to(at::kMeta, prepared.inference_dtype);
                } else input = sdxl_hires_encode_pixels(external, at::kMeta, prepared.inference_dtype);
                output = sdxl_vae_encode_tensor(model, input, prepared.inference_dtype, tile, overlap, batch);
            } else {
                const auto placed = external.to(prepared.inference_dtype);
                const auto image = sdxl_vae_decode_tensor(model, placed, tile, overlap, batch);
                output = sdxl_vae_decode_pixels(image, request);
            }
            plan.output_bytes = aligned_device_tensor_bytes(output.nbytes());
            plan.activation_bytes = trace.peak_bytes();
            plan.workspace_reuse_bytes = trace.graph_pool_bytes();
            plan.complete = true;
            alternatives.push_back(std::move(plan));
            if (batch == 1) break;
        }
    }
    return alternatives;
}

namespace {
class ClipStorageTrace {
public:
    ClipStorageTrace(StageResourcePlan& plan, const PreparedSdxlWeights& prepared, const Gpu& card)
        : plan(plan), dtype(prepared.inference_dtype), card(card),
          left(*prepared.checkpoint->clip_l), right(*prepared.checkpoint->clip_g) {
        register_clip(false);
        register_clip(true);
    }
    ResourceLiveness memory{true};
    PlannedValue pointwise(const PlannedValue& input) {
        ++plan.operator_invocations;
        plan.compute_operations += ResourceLiveness::bytes(input.shape, c10::kByte);
        return memory.like(input);
    }
    PlannedValue norm(const PlannedValue& input, const Weights&, const std::string&) {
        auto result = memory.like(input);
        const auto rows = input.shape[0] * input.shape[1];
        const auto mean = memory.tensor({rows}, c10::kFloat);
        const auto rstd = memory.tensor({rows}, c10::kFloat);
        ++plan.operator_invocations;
        plan.compute_operations += ResourceLiveness::bytes(input.shape, c10::kByte) * 8.0;
        return result;
    }
    PlannedValue linear(const PlannedValue& input, const Weights& weights, const std::string& name,
                         bool fused = false) {
        const auto& shape = weight(weights, name + (fused ? "_weight" : ".weight"));
        if (shape.size() != 2 || shape[1] != input.shape.back())
            throw std::logic_error("CLIP linear representation mismatch: " + name);
        auto out_shape = input.shape;
        out_shape.back() = shape[0];
        auto output = memory.tensor(out_shape, dtype);
        ++plan.operator_invocations;
        plan.compute_operations += ResourceLiveness::bytes(out_shape, c10::kByte) * shape[1] * 2.0;
        return output;
    }
    PlannedValue attention(const PlannedValue& input, const Weights& weights,
                           const std::string& name, bool g) {
        const auto hidden = input.shape.back();
        const auto heads = hidden / 64;
        PlannedValue fused, q, k, v;
        if (g) {
            fused = linear(input, weights, name + ".in_proj", true);
            q = memory.like(input); k = memory.like(input); v = memory.like(input);
        } else {
            q = linear(input, weights, name + ".q_proj");
            k = linear(input, weights, name + ".k_proj");
            v = linear(input, weights, name + ".v_proj");
        }
        AttentionGeometry geometry;
        geometry.batch = 1; geometry.heads = geometry.kv_heads = heads;
        geometry.query_tokens = geometry.key_tokens = input.shape[1];
        geometry.query_width = geometry.value_width = 64;
        geometry.dtype = dtype; geometry.causal = true;
        geometry.normalize_inputs = false;
        const auto selected = prepare_attention(card.cuda_index(), geometry);
        plan.attention_plans.push_back(selected);
        plan.library_workspace_bytes = std::max(plan.library_workspace_bytes, selected->workspace_bytes());
        ++plan.operator_invocations;
        plan.compute_operations += 4.0 * heads * input.shape[1] * input.shape[1] * 64;
        auto output = memory.like(input);
        {
            std::vector<PlannedValue> scratch;
            for (const auto bytes : selected->storage_allocations())
                scratch.push_back(memory.tensor({static_cast<std::int64_t>(bytes)}, c10::kByte));
        }
        output = memory.like(output); // transpose then contiguous
        return linear(output, weights, name + ".out_proj");
    }
    PlannedValue mlp(const PlannedValue& input, const Weights& weights, const std::string& name, bool g) {
        auto h = linear(input, weights, name + (g ? ".c_fc" : ".fc1"));
        if (g) h = pointwise(h);
        else h = pointwise(pointwise(pointwise(h))); // h * sigmoid(1.702*h)
        return linear(h, weights, name + (g ? ".c_proj" : ".fc2"));
    }
    PlannedValue layer(const PlannedValue& input, const Weights& weights, const std::string& name, bool g) {
        auto h = pointwise(attention(norm(input, weights, name + (g ? ".ln_1" : ".layer_norm1")), weights, name + (g ? ".attn" : ".self_attn"), g));
        h = pointwise(mlp(norm(h, weights, name + (g ? ".ln_2" : ".layer_norm2")), weights, name + ".mlp", g));
        return h;
    }
    std::pair<PlannedValue, PlannedValue> encode(bool g, std::int64_t tokens) {
        const auto& weights = g ? right : left;
        const auto& embedding = weight(weights, g ? "token_embedding.weight" : "embeddings.token_embedding.weight");
        const auto hidden = embedding[1];
        const auto ids = memory.tensor({1, tokens}, c10::kLong);
        PlannedValue positions;
        if (!g) positions = memory.tensor({tokens}, c10::kLong);
        auto x = memory.tensor({1, tokens, hidden}, dtype);
        if (g) x = pointwise(x);
        else {
            const auto pos_embed = memory.like(x);
            x = pointwise(x);
        }
        auto h = x;
        if (!g) x = {};
        PlannedValue sequence;
        const auto layers = g ? right_layers : left_layers - 1;
        for (int layer_index = 0; layer_index < layers; ++layer_index) {
            const auto name = (g ? "transformer.resblocks." : "encoder.layers.") + std::to_string(layer_index);
            h = layer(h, weights, name, g);
            if (g && layer_index + 1 == right_layers - 1) sequence = h;
        }
        if (!g) return {h, {}};
        const auto last = norm(h, weights, "ln_final");
        // One 77-token argmax row uses a single native block, no global
        // reduction staging; both index tensors and selected EOS row remain.
        const auto eos = memory.tensor({1}, c10::kLong);
        const auto batch = memory.tensor({1}, c10::kLong);
        const auto selected = memory.tensor({1, hidden}, dtype);
        const auto pooled = memory.like(selected);
        ++plan.operator_invocations;
        plan.compute_operations += hidden * hidden * 2.0;
        return {sequence, pooled};
    }
    PlannedValue emphasis(const PlannedValue& input) {
        const auto weights = memory.tensor({input.shape[1]}, c10::kFloat);
        const auto fp32 = memory.cast(input, c10::kFloat);
        const auto workspace = fp32_reduction_workspace(card.cuda_index(), input.shape, -1);
        plan.library_workspace_bytes = std::max(plan.library_workspace_bytes, workspace);
        const auto reduce = [&] {
            const auto scalar = memory.tensor({}, c10::kFloat);
            trace_reduction_storage(memory, card.cuda_index(), input.shape, -1, c10::kFloat);
        };
        reduce();
        auto weighted = pointwise(fp32);
        reduce();
        weighted = pointwise(weighted);
        if (dtype == c10::kHalf) {
            const auto mask = memory.tensor(input.shape, c10::kBool);
            weighted = pointwise(pointwise(weighted));
        }
        return memory.cast(weighted, input.dtype);
    }
    void prompt(const PreparedSdxlPrompt& prepared) {
        std::vector<PlannedValue> left_pieces, right_pieces;
        PlannedValue pooled;
        std::int64_t tokens = 0;
        for (std::size_t i = 0; i < prepared.clip_l.size(); ++i) {
            const auto count = static_cast<std::int64_t>(prepared.clip_l[i].tokens.size());
            if (count != 77 || prepared.clip_g[i].tokens.size() != static_cast<std::size_t>(count))
                throw std::logic_error("CLIP prepared chunk differs from positional embedding geometry");
            auto l = encode(false, count).first;
            auto [g, p] = encode(true, count);
            l = emphasis(l); g = emphasis(g);
            left_pieces.push_back(l); right_pieces.push_back(g);
            if (!i) pooled = p;
            tokens += count;
        }
        const auto left_cat = memory.tensor({1, tokens, 768}, dtype);
        const auto right_cat = memory.tensor({1, tokens, 1280}, dtype);
        const auto sequence = memory.tensor({1, tokens, 2048}, dtype);
        memory.scratch(aligned_device_tensor_bytes(sizeof(std::int32_t)));
    }
private:
    Shape weight(const Weights& weights, const std::string& name) const {
        const auto* tensor = weights.get(name);
        if (!tensor || !tensor->defined()) throw std::logic_error("CLIP prepared tensor missing: " + name);
        return tensor->sizes().vec();
    }
    void add(const Weights& weights, const std::string& name) {
        const auto shape = weight(weights, name);
        const auto bytes = ResourceLiveness::bytes(shape, dtype);
        plan.resident_weights_bytes = checked_resource_add(plan.resident_weights_bytes,
            aligned_device_tensor_bytes(bytes));
        plan.initial_h2d_bytes = checked_resource_add(plan.initial_h2d_bytes, bytes);
    }
    void affine(const Weights& weights, const std::string& name) {
        add(weights, name + ".weight"); add(weights, name + ".bias");
    }
    void register_clip(bool g) {
        const auto& weights = g ? right : left;
        if (g) {
            add(weights, "token_embedding.weight"); add(weights, "positional_embedding");
            add(weights, "text_projection"); affine(weights, "ln_final");
        } else {
            add(weights, "embeddings.token_embedding.weight");
            add(weights, "embeddings.position_embedding.weight");
            affine(weights, "final_layer_norm");
        }
        int count = 0;
        for (;; ++count) {
            const auto name = (g ? "transformer.resblocks." : "encoder.layers.") + std::to_string(count);
            const auto probe = name + (g ? ".attn.in_proj_weight" : ".self_attn.q_proj.weight");
            if (!weights.get(probe)) break;
            if (g) {
                add(weights, probe); add(weights, name + ".attn.in_proj_bias");
                affine(weights, name + ".attn.out_proj");
                affine(weights, name + ".ln_1"); affine(weights, name + ".ln_2");
                affine(weights, name + ".mlp.c_fc"); affine(weights, name + ".mlp.c_proj");
            } else {
                for (const auto* projection : {"q_proj", "k_proj", "v_proj", "out_proj"})
                    affine(weights, name + ".self_attn." + projection);
                affine(weights, name + ".layer_norm1"); affine(weights, name + ".layer_norm2");
                affine(weights, name + ".mlp.fc1"); affine(weights, name + ".mlp.fc2");
            }
        }
        if (count != (g ? 32 : 12)) throw std::logic_error("CLIP prepared layer count differs from executable architecture");
        if (g) right_layers = count; else left_layers = count;
    }
    StageResourcePlan& plan;
    c10::ScalarType dtype;
    const Gpu& card;
    const Weights& left;
    const Weights& right;
    int left_layers = 0, right_layers = 0;
};
}

std::vector<StageResourcePlan> sdxl_text_resource_plans(const PreparedSdxlWeights& prepared,
    const PreparedSdxlPrompts& prompts, const Gpu& card, const std::vector<ContentKey>& components) {
    if (!prepared.checkpoint || !prepared.checkpoint->clip_l || !prepared.checkpoint->clip_g)
        throw std::logic_error("CLIP resource plan preceded host weights");
    StageResourcePlan plan;
    plan.representation = "sdxl-clip-" + std::to_string(static_cast<int>(prepared.inference_dtype));
    plan.retained_components = components;
    ClipStorageTrace trace(plan, prepared, card);
    for (const auto& [text, prompt] : prompts.by_text) { (void)text; trace.prompt(prompt); }
    plan.activation_bytes = trace.memory.peak_bytes();
    plan.workspace_reuse_bytes = trace.memory.graph_pool_bytes();
    plan.complete = prepared.baked || prepared.stack.empty();
    return {std::move(plan)};
}

}  // namespace foxburrow

namespace foxburrow {
std::vector<StageResourcePlan> sdxl_denoise_resource_plans(
    const PreparedSdxlWeights& prepared, const SDXLPipeline::EncodedPrompts& conditioning,
    const GenerateParams& request, const Gpu& card, bool hires, int width, int height,
    const std::vector<torch::Tensor>& inputs, const ClipBPE& tokenizer) {
    if (!prepared.unet_representation || !conditioning.valid()) return {};
    torch::NoGradGuard no_grad;
    std::vector<StageResourcePlan> alternatives;
    for (const std::int64_t query_tile : {std::int64_t{0}, std::int64_t{128}}) {
        auto model = make_sdxl_unet_shape(*prepared.unet_representation,
            prepared.inference_dtype, prepared.unet_tuning);
        StageResourcePlan plan;
        plan.representation = "sdxl-unet:" + prepared.unet_key.hash.digest.hex()
            + ":attention-tile=" + std::to_string(query_tile);
        plan.attention_query_tile = query_tile;
        plan.retained_components = {prepared.unet_key};
        plan.resident_weights_bytes = sdxl_unet_layout(model).bytes;
        std::size_t maximum_block = 0;
        bool unsupported_stream_representation = false;
        for (const auto& [prefix, block] : model->stream_blocks()) {
            std::vector<SlotTensor> descriptors;
            std::size_t upload = 0;
            const auto add = [&](auto entries) {
                for (const auto& entry : entries) {
                    const auto& tensor = entry.value();
                    if (!tensor.defined() || !tensor.numel()) continue;
                    descriptors.push_back({entry.key(), tensor.scalar_type(), tensor.sizes().vec()});
                    upload = checked_resource_add(upload, tensor.nbytes());
                    if (tensor.scalar_type() == c10::kFloat8_e4m3fn && !fp8::has_fp8_tensorcores(card.device()))
                        unsupported_stream_representation = true;
                }
            };
            add(block->named_parameters(true)); add(block->named_buffers(true));
            maximum_block = std::max(maximum_block, tensor_layout(descriptors).bytes);
            model->planned_block_uploads.push_back(upload);
        }
        for (const auto& entry : prepared.unet_representation->keys())
            plan.initial_h2d_bytes = checked_resource_add(plan.initial_h2d_bytes,
                prepared.unet_representation->get(entry)->nbytes());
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
        torch::Tensor input;
        if (!inputs.empty()) input = at::empty(inputs.front().sizes(),
            inputs.front().options().device(at::kMeta));
        MetaAllocationTraceScope trace(512, true);
        MetaOperatorPlanningScope operators(card.cuda_index(), plan,
            fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index()));
        auto output = sdxl_denoise_metadata_forward(prepared, request, conditioning,
            model, hires, width, height, input, tokenizer);
        plan.output_bytes = aligned_device_tensor_bytes(output.nbytes());
        const auto separated = checked_resource_add(plan.output_bytes, plan.library_workspace_bytes);
        plan.activation_bytes = trace.peak_bytes() > separated ? trace.peak_bytes() - separated : 0;
        plan.workspace_reuse_bytes = trace.graph_pool_bytes();
        plan.complete = true;
        const bool force_streamed = runtime_tuning().stream_always("sdxl_unet");
        if (force_streamed && unsupported_stream_representation)
            throw std::runtime_error("SDXL FP8 streaming requires native FP8 support on the selected device");
        if (!force_streamed) alternatives.push_back(plan);
        if (!unsupported_stream_representation && maximum_block) {
            const auto* dispatcher = dispatcher_for_generate();
            const int maximum_depth = runtime_tuning().prefetch_depth_override > 0
                ? runtime_tuning().prefetch_depth_override
                : (dispatcher ? std::max(1, dispatcher->defaults().prefetch_depth) : 1);
            const auto layout = tensor_layout({{"sdxl-unet-block", c10::kByte,
                {static_cast<std::int64_t>(maximum_block)}}});
            for (int depth = runtime_tuning().prefetch_depth_override > 0 ? maximum_depth : 1;
                 depth <= maximum_depth; ++depth) {
                auto streamed = plan;
                streamed.streamed = true;
                streamed.prefetch_depth = depth;
                streamed.representation += ":stream=" + std::to_string(depth);
                streamed.retained_components = {sdxl_unet_streamed_key(prepared.unet_key)};
                streamed.resident_weights_bytes = 0;
                streamed.initial_h2d_bytes = 0;
                streamed.h2d_bytes_per_forward = model->planned_upload_bytes;
                streamed.forward_count = 1;
                streamed.streaming_layouts = {{"sdxl-unet-block", layout.hash, maximum_block}};
                streamed.streaming_ring_bytes = checked_resource_mul(maximum_block,
                    static_cast<std::size_t>(depth + 1));
                alternatives.push_back(std::move(streamed));
            }
        }
        if (!query_tile) {
            MetaAllocationTracePause descriptors;
            bool dominated = true;
            for (const auto& native : plan.attention_plans) {
                const auto tiled = prepare_attention(card.cuda_index(), native->geometry(), 128);
                if (tiled->workspace_bytes() < native->workspace_bytes()) {
                    dominated = false;
                    break;
                }
            }
            if (dominated) break;
        }
    }
    return alternatives;
}
}
