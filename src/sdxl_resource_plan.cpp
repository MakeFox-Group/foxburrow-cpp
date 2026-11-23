#include "foxburrow/vae_cache.hpp"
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
#include "foxburrow/sdxl_host_blocks.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/fp8_native.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/sdxl_vae_execution.hpp"
#include "foxburrow/dispatcher.hpp"
#include "foxburrow/job.hpp"
#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/pixel_ceiling.hpp"

#include <ATen/Context.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <functional>
#include <future>
#include <mutex>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <spdlog/spdlog.h>

namespace foxburrow {
namespace {
using Shape = std::vector<std::int64_t>;
using PlannedValue = ResourceLiveness::Value;

struct SdxlVaeShape {
    AutoencoderKL model;
    std::size_t resident = 0;
    std::size_t upload = 0;
    std::size_t streamed_forward = 0;
};

SdxlVaeShape make_sdxl_vae_shape(const PreparedSdxlWeights& prepared, bool encode) {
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
    SdxlVaeShape result{AutoencoderKL(true)};
    const auto bind = [&](const std::string& name, const torch::Tensor& target) {
        const auto found = shapes.find(name);
        if (found == shapes.end() || found->second != target.sizes().vec())
            throw std::logic_error("VAE prepared tensor topology mismatch: " + name);
        const auto storage = at::empty(found->second,
            at::TensorOptions().device(at::kMeta).dtype(prepared.vae_dtype));
        bind_inference_tensor(target, storage);
        result.resident = checked_resource_add(
            result.resident, aligned_device_tensor_bytes(storage.nbytes()));
        result.upload = checked_resource_add(result.upload, storage.nbytes());
    };
    for (const auto& entry : result.model->named_parameters()) bind(entry.key(), entry.value());
    for (const auto& entry : result.model->named_buffers()) bind(entry.key(), entry.value());
    result.model->eval();
    for (const auto& [prefix, block] : result.model->stream_blocks(encode)) {
        (void)prefix;
        for (const auto& parameter : block->parameters())
            result.streamed_forward = checked_resource_add(
                result.streamed_forward, parameter.nbytes());
        for (const auto& buffer : block->buffers())
            result.streamed_forward = checked_resource_add(
                result.streamed_forward, buffer.nbytes());
    }
    if (!result.upload || !result.streamed_forward)
        throw std::logic_error("constructed VAE transfer representation has an empty branch");
    return result;
}
}

SdxlVaeTransferBytes sdxl_vae_transfer_bytes(
    const PreparedSdxlWeights& prepared, bool encode) {
    const auto shape = make_sdxl_vae_shape(prepared, encode);
    return {shape.upload, shape.streamed_forward};
}

std::vector<StageResourcePlan> sdxl_vae_resource_plans(
    const PreparedSdxlWeights& prepared, const Gpu& card,
    const std::vector<ContentKey>& components, int width, int height,
    bool encode, int overlap, int max_tile_batch, int requested_tile,
    const GenerateParams& request, bool source_prepared_pixels, const torch::Tensor& latent) {
    if (width <= 0 || height <= 0 || width % 8 || height % 8)
        throw std::invalid_argument("VAE resource plan requires positive pixel dimensions divisible by eight");
    const auto replay_started = std::chrono::steady_clock::now();
    max_tile_batch = std::max(1, max_tile_batch);
    std::vector<int> tiles;
    if (requested_tile > 0) tiles.push_back(encode ? std::max(8, requested_tile) : requested_tile);
    else {
        tiles.push_back(0);
        const int minimum = encode ? 8 : 1;
        for (int tile = std::max(width, height) / 16; tile >= minimum; tile /= 2)
            tiles.push_back(tile);
        if (tiles.back() != minimum) tiles.push_back(minimum);
        // Halving alone misses the edges at which a whole tile row/column
        // disappears. For a 256-latent axis with overlap 8, edge 128 still
        // needs three tiles; 136 needs two, while 96 retains three with less
        // work. Sample a logarithmic grid-count ladder (2,3,4,6,...) on both
        // axes, then replay the actual clamped geometry and batch sizes.
        // Keep the shrinking fallback above: a tighter budget may require an
        // edge between efficient grid breakpoints, including sub-8 decodes.
        const int latent_h = height / 8, latent_w = width / 8;
        const int largest = std::max(latent_h, latent_w);
        const int shortest = std::min(latent_h, latent_w);
        const int requested_overlap = std::max(0, overlap);
        for (const int extent : {latent_h, latent_w}) {
            for (std::int64_t base = 2; base <= extent; base *= 2) {
                for (const auto count : {base, base + base / 2}) {
                    if (count > extent) continue;
                    const std::int64_t active_overlap = requested_overlap >= shortest
                        ? shortest / 4 : requested_overlap;
                    const auto edge = (extent + (count - 1) * active_overlap + count - 1) / count;
                    const auto aligned = ((edge + 7) / 8) * 8;
                    // Smaller candidates use the existing fallback, where
                    // overlap clamps change the grid instead of this formula.
                    if (aligned <= active_overlap || aligned >= largest) continue;
                    tiles.push_back(static_cast<int>(aligned));
                }
            }
        }
        std::sort(tiles.begin() + 1, tiles.end(), std::greater<int>());
        tiles.erase(std::unique(tiles.begin(), tiles.end()), tiles.end());
    }
    torch::NoGradGuard no_grad;
    auto shape = make_sdxl_vae_shape(prepared, encode);
    auto model = std::move(shape.model);
    const auto resident = shape.resident;
    const auto upload = shape.upload;
    const auto branch_upload = shape.streamed_forward;
    std::size_t maximum_block = 0;
    for (const auto& [prefix, block] : model->stream_blocks(encode)) {
        (void)prefix;
        const auto layout = module_layout(*block, prepared.vae_dtype);
        maximum_block = std::max(maximum_block, layout.bytes);
    }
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
            plan.forward_count = 0;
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
            // SDXL runs RESIDENT. A streamed plan (block-by-block from host
            // RAM every step) is offered only when the INI opts in with
            // always_stream: left as a free alternative, value() picked it for
            // a 4.9 GB UNet on a 32 GB card whenever peers held another UNet
            // (sucrose 2026-09-21 23:07, 47 s denoise vs ~5 s). Owner: SDXL
            // must not even be capable of streaming by default.
            if (!runtime_tuning().stream_always("sdxl_vae")) { alternatives.push_back(plan); if (batch == 1) break; continue; }
            const auto* dispatcher = dispatcher_for_generate();
            const int forced_depth = runtime_tuning().prefetch_depth_override;
            const int maximum_depth = forced_depth > 0 ? forced_depth
                : (dispatcher ? std::max(1, dispatcher->defaults().prefetch_depth) : 1);
            const auto layout = tensor_layout({{"sdxl-vae-block", c10::kByte,
                {static_cast<std::int64_t>(maximum_block)}}});
            for (int depth = forced_depth > 0 ? maximum_depth : 1; depth <= maximum_depth; ++depth) {
                auto streamed = plan;
                streamed.compute_reference = plan.representation;
                streamed.streamed = true;
                streamed.prefetch_depth = depth;
                streamed.representation += ":stream=" + std::to_string(depth);
                for (auto& key : streamed.retained_components) key = sdxl_vae_streamed_key(key);
                streamed.resident_weights_bytes = 0;
                streamed.initial_h2d_bytes = 0;
                streamed.h2d_bytes_per_forward = branch_upload;
                // Tiled replay compresses identical allocation cycles. Its
                // plan count describes actual execution groups; counting the
                // model calls made during replay would underprice streaming.
                streamed.forward_count = plan.forward_count;
                streamed.streaming_layouts = {{"sdxl-vae-block", layout.hash, maximum_block}};
                streamed.streaming_ring_bytes = checked_resource_mul(maximum_block,
                    static_cast<std::size_t>(depth + 1));
                alternatives.push_back(std::move(streamed));
            }
            if (batch == 1) break;
        }
    }
    spdlog::info("[resource-replay] family=sdxl op=vae_{} cuda={} width={} height={} tile_candidates={} plans={} elapsed_ms={:.3f}",
        encode ? "encode" : "decode", card.cuda_index(), width, height, tiles.size(), alternatives.size(),
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - replay_started).count());
    return alternatives;
}

namespace {
class ClipStorageTrace {
public:
    std::size_t block_resident_bytes = 0, block_initial_upload = 0, block_stage_upload = 0;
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
    // `overridden`: the chunk puts textual-inversion vectors in place of some
    // token embeddings (pipeline.cpp chunk_override): two more tensors that
    // live for the whole pass, and a multiply and an add on the embeddings.
    std::pair<PlannedValue, PlannedValue> encode(bool g, std::int64_t tokens, bool overridden) {
        const auto& weights = g ? right : left;
        const auto& embedding = weight(weights, g ? "token_embedding.weight" : "embeddings.token_embedding.weight");
        const auto hidden = embedding[1];
        const auto ids = memory.tensor({1, tokens}, c10::kLong);
        PlannedValue keep, replace;
        if (overridden) {
            keep = memory.tensor({1, tokens, 1}, dtype);
            replace = memory.tensor({1, tokens, hidden}, dtype);
        }
        PlannedValue positions;
        if (!g) positions = memory.tensor({tokens}, c10::kLong);
        auto x = memory.tensor({1, tokens, hidden}, dtype);
        if (overridden) x = pointwise(pointwise(x));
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
            block_stage_upload = checked_resource_add(block_stage_upload,
                layer_uploads[g ? 1 : 0].at(layer_index));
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
    PlannedValue emphasis(const PlannedValue& input, bool token_rows) {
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
        if (token_rows) {
            // The token rows' sums (apply_emphasis reads them on the host).
            const auto rows = memory.tensor({input.shape[0], input.shape[1]}, c10::kFloat);
            plan.library_workspace_bytes = std::max(plan.library_workspace_bytes,
                fp32_reduction_workspace(card.cuda_index(), input.shape, 2));
            trace_reduction_storage(memory, card.cuda_index(), input.shape, 2, c10::kFloat);
        }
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
            auto l = encode(false, count, !prepared.clip_l[i].overrides.empty()).first;
            auto [g, p] = encode(true, count, !prepared.clip_g[i].overrides.empty());
            l = emphasis(l, emphasis_reads_token_rows(prepared.clip_l[i].weights));
            g = emphasis(g, emphasis_reads_token_rows(prepared.clip_g[i].weights));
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
            const auto before_resident = plan.resident_weights_bytes;
            const auto before_upload = plan.initial_h2d_bytes;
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
            block_resident_bytes = checked_resource_add(block_resident_bytes,
                plan.resident_weights_bytes - before_resident);
            const auto upload = plan.initial_h2d_bytes - before_upload;
            block_initial_upload = checked_resource_add(block_initial_upload, upload);
            layer_uploads[g ? 1 : 0].push_back(upload);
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
    std::vector<std::size_t> layer_uploads[2];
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
    std::vector<StageResourcePlan> alternatives;
    // Resident unless the INI opts in to streaming (see the VAE note above).
    if (!runtime_tuning().stream_always("sdxl_clip")) { alternatives.push_back(plan); return alternatives; }
    ModuleLayout left, right;
    {
        ShapeModuleConstructionScope shape;
        // One representative layer per fixed SDXL encoder architecture; do
        // not construct both complete encoders on the scheduler's CPU path.
        CLIPLEncoderLayer l(768, 12, 3072);
        CLIPGResBlock g(1280, 20, 5120);
        left = module_layout(*l, prepared.inference_dtype);
        right = module_layout(*g, prepared.inference_dtype);
    }
    const auto* dispatcher = dispatcher_for_generate();
    const auto forced_depth = runtime_tuning().prefetch_depth_override;
    const int maximum_depth = forced_depth > 0 ? forced_depth
        : (dispatcher ? std::max(1, dispatcher->defaults().prefetch_depth) : 1);
    for (int depth = forced_depth > 0 ? maximum_depth : 1; depth <= maximum_depth; ++depth) {
        auto streamed = plan;
        streamed.streamed = true;
        streamed.prefetch_depth = depth;
        streamed.representation += ":stream=" + std::to_string(depth);
        for (auto& key : streamed.retained_components) key = sdxl_clip_streamed_key(key);
        streamed.resident_weights_bytes -= trace.block_resident_bytes;
        streamed.initial_h2d_bytes -= trace.block_initial_upload;
        streamed.h2d_bytes_per_forward = trace.block_stage_upload;
        streamed.streaming_layouts = {{"clip-l-layer", left.hash, left.bytes},
                                     {"clip-g-layer", right.hash, right.bytes}};
        streamed.streaming_ring_bytes = checked_resource_mul(
            checked_resource_add(left.bytes, right.bytes), static_cast<std::size_t>(depth + 1));
        alternatives.push_back(std::move(streamed));
    }
    return alternatives;
}

}  // namespace foxburrow

namespace foxburrow {
static std::vector<StageResourcePlan> build_sdxl_denoise_resource_plans(
    const PreparedSdxlWeights& prepared, const SDXLPipeline::EncodedPrompts& conditioning,
    const GenerateParams& request, const Gpu& card, bool hires, int width, int height,
    const std::vector<torch::Tensor>& inputs, const ClipBPE& tokenizer, int batch_width) {
    if ((!prepared.unet_representation && !prepared.unet_blocks) || !conditioning.valid()) return {};
    torch::NoGradGuard no_grad;
    std::vector<StageResourcePlan> alternatives;
    for (const std::int64_t query_tile : {std::int64_t{0}, std::int64_t{128}}) {
        auto model = prepared.unet_blocks ? make_sdxl_unet_shape(*prepared.unet_blocks,
                prepared.inference_dtype, prepared.unet_tuning)
            : make_sdxl_unet_shape(*prepared.unet_representation,
                prepared.inference_dtype, prepared.unet_tuning);
        StageResourcePlan plan;
        const auto layout = sdxl_unet_layout(model);
        // ARCHITECTURE identity (the layout hash: tensor names, shapes and
        // dtypes), not the weights' content hash. The representation keys the
        // learned compute priors (compute_fit_key) and the template cache;
        // every SDXL UNet of one layout runs the same kernels on the same
        // shapes, so a content hash only made each checkpoint and each baked
        // LoRA stack learn its timing and rebuild its plan from scratch.
        plan.representation = "sdxl-unet-layout:" + std::to_string(layout.hash)
            + ":attention-tile=" + std::to_string(query_tile)
            + ":batch=" + std::to_string(batch_width);
        plan.tile_batch = batch_width;
        plan.attention_query_tile = query_tile;
        plan.retained_components = {prepared.unet_key};
        plan.resident_weights_bytes = layout.bytes;
        const auto convolution_repack_bytes = sdxl_unet_convolution_repack_bytes(model);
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
                auto* convolution = dynamic_cast<nn::Conv2dImpl*>(entry.value().get());
                const bool fp8_linear = linear && linear->weight_fp8.defined() && linear->weight_fp8.numel();
                if (!fp8_linear && !(convolution && convolution->fp8_ready())) continue;
                MetaAllocationTraceScope expansion(512);
                if (fp8_linear) linear->expand_fp8_to_dense(prepared.inference_dtype);
                else convolution->expand_fp8_to_dense(prepared.inference_dtype);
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
            model, hires, width, height, input, tokenizer, batch_width);
        plan.output_bytes = aligned_device_tensor_bytes(output.nbytes());
        const auto separated = checked_resource_add(plan.output_bytes, plan.library_workspace_bytes);
        plan.activation_bytes = trace.peak_bytes() > separated ? trace.peak_bytes() - separated : 0;
        plan.workspace_reuse_bytes = trace.graph_pool_bytes();
        plan.complete = true;
        const bool force_streamed = runtime_tuning().stream_always("sdxl_unet");
        if (force_streamed && unsupported_stream_representation)
            throw std::runtime_error("SDXL FP8 streaming requires native FP8 support on the selected device");
        if (!force_streamed) {
            auto resident = plan;
            resident.transient_load_bytes = checked_resource_add(resident.transient_load_bytes,
                convolution_repack_bytes);
            alternatives.push_back(std::move(resident));
        }
        // Streamed UNet only when the INI opts in: offered freely, value()
        // chose it whenever peers pinned another UNet (sucrose 23:07, 47 s).
        if (force_streamed && !unsupported_stream_representation && maximum_block) {
            const auto* dispatcher = dispatcher_for_generate();
            const int maximum_depth = runtime_tuning().prefetch_depth_override > 0
                ? runtime_tuning().prefetch_depth_override
                : (dispatcher ? std::max(1, dispatcher->defaults().prefetch_depth) : 1);
            const auto layout = tensor_layout({{"sdxl-unet-block", c10::kByte,
                {static_cast<std::int64_t>(maximum_block)}}});
            for (int depth = runtime_tuning().prefetch_depth_override > 0 ? maximum_depth : 1;
                 depth <= maximum_depth; ++depth) {
                auto streamed = plan;
                streamed.compute_reference = plan.representation;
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

namespace {
// Length-prefixed strings and exact scalar bits avoid delimiter collisions and
// rounded float keys. This describes a metadata replay, never a live claim.
struct DenoiseTemplateKey {
    std::string bytes;
    template<class T> void scalar(T value) {
        static_assert(std::is_trivially_copyable_v<T>);
        bytes.append(reinterpret_cast<const char*>(&value), sizeof(value));
    }
    void text(const std::string& value) {
        scalar(value.size());
        bytes.append(value);
    }
    void tensor(const at::Tensor& value) {
        scalar(value.defined());
        if (!value.defined()) return;
        scalar(value.scalar_type()); scalar(value.layout());
        scalar(value.device().type()); scalar(value.device().index());
        scalar(value.storage_offset()); scalar(value.dim());
        for (const auto extent : value.sizes()) scalar(extent);
        for (const auto stride : value.strides()) scalar(stride);
    }
};

std::string sdxl_denoise_template_key(const PreparedSdxlWeights& prepared,
    const SDXLPipeline::EncodedPrompts& conditioning, const GenerateParams& request,
    const Gpu& card, bool hires, int width, int height,
    const std::vector<torch::Tensor>& inputs, int batch_width) {
    DenoiseTemplateKey key;
    key.text("sdxl-denoise-template-v1");
    key.text(card.uuid()); key.scalar(card.cuda_index());
    key.scalar(fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index()));
    key.scalar(at::globalContext().deterministicCuDNN());
    key.scalar(at::globalContext().allowTF32CuDNN());
    key.scalar(at::globalContext().allowTF32CuBLAS());
    key.scalar(runtime_tuning().stream_always("sdxl_unet"));
    key.scalar(runtime_tuning().prefetch_depth_override);
    const auto* dispatcher = dispatcher_for_generate();
    key.scalar(dispatcher ? dispatcher->defaults().prefetch_depth : 1);
    // ARCHITECTURE, not bytes. The plan is a replay over tensor SHAPES; every
    // SDXL UNet of one layout (names, shapes, dtypes) produces the identical
    // plan whatever checkpoint or baked LoRA stack fills it. Keying on the
    // content hash (which carries the bake signature) missed on every new
    // stack: maltose 2026-09-21 built 1,590 plans for 310 reuses at 133 ms
    // each, per candidate card, on the single scheduler thread -- the
    // 15-20 s gaps between a LoRA job's stages. The UNet's layout hash is
    // what the arena's slot fill keys on too (begin_weight_fill).
    {
        auto shape = prepared.unet_blocks ? make_sdxl_unet_shape(*prepared.unet_blocks,
                prepared.inference_dtype, prepared.unet_tuning)
            : make_sdxl_unet_shape(*prepared.unet_representation,
                prepared.inference_dtype, prepared.unet_tuning);
        key.scalar(sdxl_unet_layout(shape).hash);
    }
    key.scalar(prepared.inference_dtype);
    key.scalar(prepared.checkpoint->v_pred); key.scalar(prepared.checkpoint->ztsnr);
    const auto& tuning = prepared.unet_tuning;
    key.scalar(tuning.fp8_enabled); key.scalar(tuning.fp8_per_channel);
    key.scalar(tuning.fp8_protect_ffn_down); key.scalar(tuning.fp8_act_headroom);
    key.scalar(tuning.fp8_dynamic_act); key.scalar(tuning.fp8_calib_forwards);
    key.scalar(hires); key.scalar(width); key.scalar(height);
    key.scalar(batch_width);
    key.scalar(request.width); key.scalar(request.height);
    key.scalar(request.steps); key.scalar(request.cfg_scale);
    key.text(request.sampler); key.text(request.scheduler);
    key.scalar(request.prediction); key.scalar(request.zsnr);
    key.scalar(request.hires_upscale); key.scalar(request.hires_steps);
    key.scalar(request.hires_denoise); key.text(request.hires_upscaler);
    key.scalar(request.cache_interval); key.scalar(request.cache_branch_id);
    key.scalar(request.hires_cache_interval);
    key.text(request.positive_prompt); key.text(request.negative_prompt);
    key.text(request.regional_mode); key.scalar(request.regional_base_ratio);
    key.scalar(request.denoising_strength); key.scalar(request.inpaint_full_res);
    // Only unmasked/no-variation requests reach this function. Seed changes
    // tensor contents but cannot change their shapes or this sampler's graph.
    key.scalar(request.subseed_strength);
    key.scalar(inputs.size());
    for (const auto& input : inputs) key.tensor(input);
    std::vector<std::string> prompts;
    for (const auto& [text, encoded] : conditioning.by_text) {
        (void)encoded;
        prompts.push_back(text);
    }
    std::sort(prompts.begin(), prompts.end());
    key.scalar(prompts.size());
    // The prompt TEXT is not a shape. What the graph sees is the chunk count
    // and the encoded tensors' shapes, both kept; two prompts that encode to
    // the same shapes replay the same plan. (Prompts are sorted by text above
    // only to make the ordering deterministic.)
    for (const auto& text : prompts) {
        const auto& encoded = conditioning.by_text.at(text);
        key.scalar(encoded.num_chunks);
        key.tensor(encoded.sequence); key.tensor(encoded.pooled);
    }
    return std::move(key.bytes);
}

using DenoiseTemplates = std::vector<StageResourcePlan>;
struct DenoiseTemplateEntry {
    std::shared_future<std::shared_ptr<const DenoiseTemplates>> ready;
};
}

std::vector<StageResourcePlan> sdxl_denoise_resource_plans(
    const PreparedSdxlWeights& prepared, const SDXLPipeline::EncodedPrompts& conditioning,
    const GenerateParams& request, const Gpu& card, bool hires, int width, int height,
    const std::vector<torch::Tensor>& inputs, const ClipBPE& tokenizer, int batch_width) {
    if ((!prepared.unet_representation && !prepared.unet_blocks) || !conditioning.valid()) return {};
    const auto build = [&] {
        return build_sdxl_denoise_resource_plans(prepared, conditioning, request,
            card, hires, width, height, inputs, tokenizer, batch_width);
    };
    // Complex prompt graphs, crop/mask preparation and variation blending keep
    // per-attempt replay until their exact structural signatures are defined.
    // Never widen this eligibility using only dimensions or a checkpoint name.
    const bool plain = request.init_image.empty() && request.init_mask.empty()
        && request.end_image.empty() && request.resolved_loras.empty()
        && request.subseed_strength == 0.0f && !generate_needs_advanced_cond(request)
        && (!request.prepared_inpaint ||
            (!request.prepared_inpaint->active && !request.prepared_inpaint->full_res));
    if (!plain) return build();
    const auto key = sdxl_denoise_template_key(prepared, conditioning, request,
        card, hires, width, height, inputs, batch_width);
    static std::mutex cache_mu;
    static std::unordered_map<std::string, std::shared_ptr<DenoiseTemplateEntry>> cache;
    constexpr std::size_t max_templates = 128;
    std::shared_ptr<DenoiseTemplateEntry> entry;
    std::shared_ptr<std::promise<std::shared_ptr<const DenoiseTemplates>>> producer;
    {
        std::lock_guard lock(cache_mu);
        if (const auto found = cache.find(key); found != cache.end()) entry = found->second;
        else {
            producer = std::make_shared<std::promise<std::shared_ptr<const DenoiseTemplates>>>();
            entry = std::make_shared<DenoiseTemplateEntry>();
            entry->ready = producer->get_future().share();
            if (cache.size() == max_templates) {
                const auto victim = std::find_if(cache.begin(), cache.end(), [](const auto& candidate) {
                    return candidate.second->ready.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
                });
                if (victim != cache.end()) cache.erase(victim);
            }
            // Do not evict an in-flight publication or let metadata grow
            // unbounded. At a fully busy ceiling this caller builds uncached.
            if (cache.size() < max_templates) cache.emplace(key, entry);
        }
    }
    const auto begin = std::chrono::steady_clock::now();
    if (producer) {
        try {
            auto plans = build();
            for (auto& plan : plans) {
                if (!plan.prepared_models.empty() || plan.retained_input_bytes || plan.input_copy_bytes)
                    throw std::logic_error("shared denoise template captured attempt ownership");
                plan.retained_components.clear();
            }
            producer->set_value(std::make_shared<const DenoiseTemplates>(std::move(plans)));
        } catch (...) {
            producer->set_exception(std::current_exception());
            std::lock_guard lock(cache_mu);
            const auto found = cache.find(key);
            if (found != cache.end() && found->second == entry) cache.erase(found);
            throw;
        }
    }
    auto plans = *entry->ready.get();
    // SHAPE-EQUIVALENCE GUARD. The key claims two jobs share a plan; every
    // 64th reuse rebuilds and compares the byte figures the allocator will
    // enforce. A mismatch means the key is too loose: log it loudly and use
    // the fresh build, so a wrong key costs a warning, never an overrun.
    if (!producer) {
        static std::atomic<std::uint32_t> reuse_counter{0};
        if (reuse_counter.fetch_add(1, std::memory_order_relaxed) % 64 == 0) {
            const auto fresh = build();
            const auto same_bytes = [](const StageResourcePlan& a, const StageResourcePlan& b) {
                return a.representation == b.representation && a.durable_bytes() == b.durable_bytes()
                    && a.workspace_bytes() == b.workspace_bytes() && a.h2d_bytes() == b.h2d_bytes()
                    && a.output_bytes == b.output_bytes && a.activation_bytes == b.activation_bytes;
            };
            bool equal = fresh.size() == plans.size();
            std::string diff;
            for (std::size_t i = 0; equal && i < plans.size(); ++i) {
                equal = same_bytes(plans[i], fresh[i]);
                if (!equal) {
                    const auto& a = plans[i]; const auto& b = fresh[i];
                    diff = fmt::format("alt {} cached/fresh durable={}/{} workspace={}/{} h2d={}/{} output={}/{} activation={}/{} rep='{}'/'{}'",
                        i, a.durable_bytes(), b.durable_bytes(), a.workspace_bytes(), b.workspace_bytes(),
                        a.h2d_bytes(), b.h2d_bytes(), a.output_bytes, b.output_bytes,
                        a.activation_bytes, b.activation_bytes, a.representation, b.representation);
                }
            }
            if (!equal) {
                spdlog::error("[resource-template] family=sdxl op={} cuda={}: cached plan differs from a "
                              "fresh build (key too loose) -- using the fresh plan; cached={} fresh={} alternatives; {}",
                              hires ? "denoise_hires" : "denoise_base", card.cuda_index(), plans.size(), fresh.size(), diff);
                plans = fresh;
            }
        }
    }
    for (auto& plan : plans)
        plan.retained_components = {plan.streamed ? sdxl_unet_streamed_key(prepared.unet_key) : prepared.unet_key};
    const double elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - begin).count();
    spdlog::info("[resource-template] family=sdxl op={} cuda={} width={} height={} steps={} outcome={} elapsed_ms={:.3f}",
        hires ? "denoise_hires" : "denoise_base", card.cuda_index(), width, height,
        hires && request.hires_steps > 0 ? request.hires_steps : request.steps,
        producer ? "build" : "reuse", elapsed);
    return plans;
}

void sdxl_request_pixel_ceiling(std::shared_ptr<const PreparedSdxlWeights> prepared,
    const SDXLPipeline::EncodedPrompts& conditioning, const GenerateParams& request,
    const Gpu& card, const std::string& commitment, const ClipBPE& tokenizer) {
    if (!prepared || (!prepared->unet_representation && !prepared->unet_blocks) || !conditioning.valid()) return;
    // Only the lightest denoise says where nothing fits any more: anything
    // else would put the ceiling below what a lighter job can run.
    const bool lightest = request.init_image.empty() && request.init_mask.empty()
        && request.end_image.empty() && request.resolved_loras.empty()
        && request.subseed_strength == 0.0f && !generate_needs_advanced_cond(request)
        && (!request.prepared_inpaint ||
            (!request.prepared_inpaint->active && !request.prepared_inpaint->full_res))
        && std::ranges::all_of(conditioning.by_text, [](const auto& entry) {
               return entry.second.num_chunks == 1;
           });
    if (!lightest) return;
    // (asked before anything a request holds is gathered: this runs in every
    // plain denoise's plan build)
    (void)card;   // (every card is worked out, not only the one whose plan build asked)
    const auto text_weight = conditioning.by_text.size();
    const auto architecture = [prepared] {
        auto shape = prepared->unet_blocks
            ? make_sdxl_unet_shape(*prepared->unet_blocks, prepared->inference_dtype, prepared->unet_tuning)
            : make_sdxl_unet_shape(*prepared->unet_representation, prepared->inference_dtype, prepared->unet_tuning);
        return std::to_string(sdxl_unet_layout(shape).hash) + ":"
             + std::to_string(static_cast<int>(prepared->inference_dtype));
    };
    // THE FIRST PASS AND THE HIRES PASS, each with its own figure. A hires
    // denoise is not a first pass at the hires size: on a 12 GB card a first
    // pass of 8 megapixels has a complete plan that fits, and a hires pass
    // stops at 2048x2048 (maltose 2026-11-17: 10,135 MiB of 10,446 there, and
    // no plan at 2304x2304). One figure for both, taken from the first pass,
    // advertised every size the hires pass cannot run.
    for (const bool hires : {false, true}) {
        // (asked before anything a request holds is gathered: this runs in
        // every plain denoise's plan build)
        if (!pixel_ceiling_wanted(ModelFamily::SDXL, hires, commitment, text_weight)) continue;
        PixelCeilingRequest asking;
        asking.family = ModelFamily::SDXL;
        asking.hires = hires;
        asking.op = hires ? "sdxl_denoise_hires" : "sdxl_denoise_base";
        asking.weights = commitment;
        asking.text_weight = text_weight;
        // (a hires picture's sides are whole multiples of 64, as the pipeline
        // rounds them from the first pass's)
        asking.step = hires ? 64 : 8;
        asking.architecture = architecture;
        // The lightest picture of the size asked: no source, and none of what
        // the job in hand chose that makes a denoise heavier (a feature cache
        // keeps deep features; some samplers keep earlier steps). The hires
        // pass starts, as the real one does, from the upscaled latent.
        asking.smallest_plan = [prepared, conditioning, request, hires, tokenizer = &tokenizer]
                               (const Gpu& on, int width, int height) {
            auto sized = request;
            sized.width = hires ? width / 2 : width;
            sized.height = hires ? height / 2 : height;
            sized.hires_upscale = hires ? 2.0f : 1.0f;
            if (hires && !(sized.hires_denoise > 0.0f)) sized.hires_denoise = 0.33f;
            sized.cache_interval = 1;
            sized.hires_cache_interval = 0;
            sized.sampler = "euler";
            sized.scheduler = "normal";
            std::vector<torch::Tensor> inputs;
            if (hires)
                inputs.push_back(torch::empty({1, 4, height / 8, width / 8},
                    torch::TensorOptions().dtype(prepared->inference_dtype)));
            const auto plans = build_sdxl_denoise_resource_plans(*prepared, conditioning, sized,
                on, hires, width, height, inputs, *tokenizer, /*batch_width=*/1);
            std::size_t smallest = 0;
            for (const auto& plan : plans)
                if (plan.complete && (smallest == 0 || plan.total_bytes() < smallest)) smallest = plan.total_bytes();
            return smallest;
        };
        request_pixel_ceiling(std::move(asking));
    }
}
}
