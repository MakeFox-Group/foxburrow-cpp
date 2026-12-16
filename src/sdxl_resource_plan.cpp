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
#include "foxburrow/content_digest.hpp"
#include "foxburrow/plan_trace.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/plan_cache.hpp"

#include <ATen/Context.h>

#include <algorithm>
#include <array>
#include <bit>
#include <optional>
#include <atomic>
#include <charconv>
#include <chrono>
#include <functional>
#include <string_view>
#include <utility>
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

namespace {
void key_prepared_inpaint(plan::PlanKey& key, const GenerateParams& request) {
    // A full-resolution inpaint's crop follows the mask's content (its box), not the settings: the prepared
    // pictures' box and sizes are structure of every plan that pastes or crops them.
    const auto& inpaint = request.prepared_inpaint;
    key.flag("inpaint", inpaint != nullptr);
    if (!inpaint) return;
    key.flag("inpaint.active", inpaint->active).flag("inpaint.full_res", inpaint->full_res)
       .count("inpaint.x1", inpaint->x1).count("inpaint.y1", inpaint->y1)
       .count("inpaint.x2", inpaint->x2).count("inpaint.y2", inpaint->y2);
    const std::pair<const char*, const torch::Tensor*> pictures[] = {
        {"orig_img", &inpaint->orig_img}, {"overlay_mask", &inpaint->overlay_mask},
        {"img_proc_hwc", &inpaint->img_proc_hwc}, {"mask_proc", &inpaint->mask_proc},
        {"encode_image", &inpaint->encode_image}};
    for (const auto& [name, t] : pictures) {
        const std::string n = std::string("inpaint.") + name;
        key.flag(n, t->defined());
        if (!t->defined()) continue;
        const auto sizes = fb::weight_sizes(*t);
        for (std::size_t d = 0; d < sizes.size(); ++d) key.count(n + "." + std::to_string(d), sizes[d]);
    }
}

// The SDXL VAE's layout: the names, shapes and dtype of the tensors the module binds (never the contents).
// (each source's hash remembered while it lives: plan::layout_of)
std::uint64_t sdxl_vae_layout(const PreparedSdxlWeights& prepared) {
    plan::LayoutHash h;
    if (!prepared.embedded_vae && prepared.verified_vae_source)
        h.add("source", plan::layout_of(prepared.verified_vae_source.header_handle()));
    else if (prepared.checkpoint && prepared.checkpoint->vae)
        h.add("source", plan::layout_of(std::shared_ptr<const Weights>(prepared.checkpoint->vae)));
    else throw std::logic_error("VAE planning preceded prepared source metadata");
    h.add("dtype", static_cast<std::uint64_t>(prepared.vae_dtype));
    return h.value();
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
    // The candidates: plain arithmetic per job (§5.2a). Each (tile, batch) is looked up on its own below, the
    // tile and batch as bindings, so a size with 9 candidates and one with 15 share their stored plans.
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
    const auto workspace = fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index());
    const bool streamed = runtime_tuning().stream_always("sdxl_vae");
    const auto* dispatcher = dispatcher_for_generate();
    const int forced_depth = runtime_tuning().prefetch_depth_override;
    const int maximum_depth = forced_depth > 0 ? forced_depth
        : (dispatcher ? std::max(1, dispatcher->defaults().prefetch_depth) : 1);
    const auto layout_hash = sdxl_vae_layout(prepared);
    if (!encode && (!latent.defined() || fb::weight_sizes(latent) != Shape{1, 4, height / 8, width / 8}))
        throw std::logic_error("VAE decode planning requires the actual latent geometry");
    // The VAE module and its constants, made once per call and only when some candidate is traced.
    std::optional<SdxlVaeShape> shape;
    std::size_t maximum_block = 0;
    const auto model_shape = [&]() -> SdxlVaeShape& {
        if (!shape) {
            shape.emplace(make_sdxl_vae_shape(prepared, encode));
            for (const auto& [prefix, block] : shape->model->stream_blocks(encode)) {
                (void)prefix;
                maximum_block = std::max(maximum_block, module_layout(*block, prepared.vae_dtype).bytes);
            }
        }
        return *shape;
    };
    std::vector<StageResourcePlan> alternatives;
    for (const int tile : tiles) {
        for (int batch = tile ? max_tile_batch : 1;; batch = std::max(1, batch / 2)) {
            plan::PlanRequest plan_request{plan::PlanKey("sdxl", encode ? "vae_encode" : "vae_decode",
                                                          card.cuda_index(), workspace)};
            auto& key = plan_request.key;
            plan_request.detail = "width=" + std::to_string(width) + " height=" + std::to_string(height) +
                                  " tile=" + std::to_string(tile) + " batch=" + std::to_string(batch);
            key.layout("vae", layout_hash).count("inference_dtype", static_cast<std::int64_t>(prepared.inference_dtype));
            key.flag("prepared_pixels", source_prepared_pixels).count("overlap", overlap);
            key.flag("stream_always", streamed).count("prefetch_depth", maximum_depth).flag("prefetch_forced", forced_depth > 0);
            // The decode's paste-back (hires off) and the crop follow the prepared inpaint.
            key.flag("hires", request.hires_upscale > 1.001f);
            key_prepared_inpaint(key, request);
            // (the tile and the batch are constants of the tiling code, TileAxis: key fields)
            key.count("tile", tile).count("batch", batch);
            const auto width_size = plan_request.size("width", width, 8);
            const auto height_size = plan_request.size("height", height, 8);
            // (the full-res paste-back scales by the decoded size over the request's)
            (void)plan_request.size("request_width", request.width);
            (void)plan_request.size("request_height", request.height);
            // The source: a bus latent keeps its strides on the same card (cross-card transport makes it
            // contiguous); a prepared CPU picture; or the hires pass's HWC bytes of width x height.
            torch::Tensor source;
            if (encode && source_prepared_pixels) {
                if (!request.prepared_inpaint || !request.prepared_inpaint->encode_image.defined())
                    throw std::logic_error("VAE encode planning preceded CPU image preparation");
                source = request.prepared_inpaint->encode_image;
            } else if (!encode) source = latent;
            const bool local = source.defined() && source.device() == card.device();
            key.flag("local", local);
            std::vector<plan::PlanSize> source_sizes;
            if (source.defined()) {
                // ([1, C, H, W]: the batch and the channels are structure)
                source_sizes = plan_request.tensor("source", source, {0, 1});
                // (the encode's copy to Meta keeps a source's strides, local or not: they pick the convolution's
                // memory format; a non-local decode latent is traced contiguous, so for it this only over-keys)
                if (!fb::is_contiguous(source))
                    for (std::int64_t d = 0; d < source.dim(); ++d)
                        key.count("source.stride." + std::to_string(d), fb::stride(source, d).value());
            }
            // (templated: the tiled VAE is on TileAxis, every size a formula of the width and height)
            plan_request.templated = true;
            plan_request.alignment = 512;
            plan_request.graph_pool = true;
            plan_request.finish = [&](std::vector<StageResourcePlan>& plans) {
                for (auto& plan : plans) {
                    plan.retained_components = components;
                    if (plan.streamed) for (auto& k : plan.retained_components) k = sdxl_vae_streamed_key(k);
                }
            };
            StageResourcePlan plan;   // (alive until the trace returns: draft_of)
            plan_request.trace = [&](std::span<const plan::Dim> symbols) {
                auto& vae = model_shape();
                plan.representation = std::string("sdxl-vae-") + (encode ? "encode-" : "decode-")
                    + std::to_string(static_cast<int>(prepared.vae_dtype));
                plan.tile_width = plan.tile_height = tile;
                plan.tile_batch = batch;
                plan.resident_weights_bytes = vae.resident;
                plan.initial_h2d_bytes = vae.upload;
                plan.forward_count = 0;
                MetaOperatorPlanningScope operators(card.cuda_index(), plan, workspace);
                MetaAllocationTraceScope trace(512, true);
                torch::Tensor output;
                // (the inputs at the job's symbols: fb::meta_input checks them against the job's tensor)
                const auto source_meta = [&] {
                    if (fb::is_contiguous(source)) return fb::meta_input(source, plan::dims_of(source_sizes, symbols));
                    // (a strided bus latent: its strides follow the producer's layout, not this key's symbols)
                    fb::exact_only("a non-contiguous SDXL VAE source");
                    return at::empty_strided(fb::weight_sizes(source), fb::weight_strides(source),
                                             source.options().device(at::kMeta));
                };
                if (encode) {
                    const auto input = source_prepared_pixels
                        ? source_meta().to(prepared.inference_dtype)
                        : sdxl_hires_encode_pixels(fb::empty({height_size.in(symbols), width_size.in(symbols), 3},
                              at::TensorOptions().device(at::kMeta).dtype(at::kByte)), at::kMeta, prepared.inference_dtype);
                    output = sdxl_vae_encode_tensor(vae.model, input, prepared.inference_dtype, tile, overlap, batch);
                } else {
                    const auto external = source_meta();
                    const auto image = sdxl_vae_decode_tensor(vae.model, external.to(prepared.inference_dtype),
                                                              tile, overlap, batch);
                    output = sdxl_vae_decode_pixels(image, request);
                }
                auto draft = fb::draft_of(plan);
                // (the one output / pool / activation arithmetic: the old builder counted the output inside the
                // activation as well, twice)
                fb::finish_trace(draft, trace, {output});
                std::vector<plan::PlanDraft> drafts;
                // SDXL runs RESIDENT. A streamed plan (block-by-block from host
                // RAM every step) is offered only when the INI opts in with
                // always_stream: left as a free alternative, value() picked it for
                // a 4.9 GB UNet on a 32 GB card whenever peers held another UNet
                // (sucrose 2026-09-21 23:07, 47 s denoise vs ~5 s). Owner: SDXL
                // must not even be capable of streaming by default.
                if (!streamed) { drafts.push_back(std::move(draft)); return drafts; }
                const auto block_layout = tensor_layout({{"sdxl-vae-block", c10::kByte,
                    {static_cast<std::int64_t>(maximum_block)}}});
                for (int depth = forced_depth > 0 ? maximum_depth : 1; depth <= maximum_depth; ++depth) {
                    auto copy = draft;
                    auto& p = copy.plan;
                    p.compute_reference = plan.representation;
                    p.streamed = true;
                    p.prefetch_depth = depth;
                    p.representation += ":stream=" + std::to_string(depth);
                    p.resident_weights_bytes = 0;
                    p.initial_h2d_bytes = 0;
                    p.h2d_bytes_per_forward = vae.streamed_forward;
                    // Tiled replay compresses identical allocation cycles. Its
                    // plan count describes actual execution groups; counting the
                    // model calls made during replay would underprice streaming.
                    p.streaming_layouts = {{"sdxl-vae-block", block_layout.hash, maximum_block}};
                    p.streaming_ring_bytes = checked_resource_mul(maximum_block, static_cast<std::size_t>(depth + 1));
                    drafts.push_back(std::move(copy));
                }
                return drafts;
            };
            auto plans = plan::plan_stage(plan_request);
            alternatives.insert(alternatives.end(), std::make_move_iterator(plans.begin()),
                                std::make_move_iterator(plans.end()));
            if (batch == 1) break;
        }
    }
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
    plan::PlanRequest request{plan::PlanKey("sdxl", "text_encode", card.cuda_index(),
                                            fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index()))};
    auto& key = request.key;
    // The encoders' layouts and dtype, whether the stack is baked, which alternatives exist, and the prompts'
    // structure: every chunk is 77 tokens, so the structure is the chunk counts and, per chunk, whether it
    // carries textual-inversion overrides and whether its emphasis reads the token rows. Never the text.
    key.layout("clip_l", plan::layout_of(std::shared_ptr<const Weights>(prepared.checkpoint->clip_l)))
       .layout("clip_g", plan::layout_of(std::shared_ptr<const Weights>(prepared.checkpoint->clip_g)));
    key.count("dtype", static_cast<std::int64_t>(prepared.inference_dtype));
    key.flag("complete", prepared.baked || prepared.stack.empty());
    const bool streamed = runtime_tuning().stream_always("sdxl_clip");
    const auto* dispatcher = dispatcher_for_generate();
    const auto forced_depth = runtime_tuning().prefetch_depth_override;
    const int maximum_depth = forced_depth > 0 ? forced_depth
        : (dispatcher ? std::max(1, dispatcher->defaults().prefetch_depth) : 1);
    key.flag("stream_always", streamed).count("prefetch_depth", maximum_depth).flag("prefetch_forced", forced_depth > 0);
    key.count("prompts", static_cast<std::int64_t>(prompts.by_text.size()));
    std::size_t index = 0;
    for (const auto& [text, prompt] : prompts.by_text) {
        (void)text;
        const auto name = "prompt." + std::to_string(index++);
        key.count(name + ".chunks", static_cast<std::int64_t>(prompt.clip_l.size()));
        for (std::size_t i = 0; i < prompt.clip_l.size(); ++i) {
            const auto chunk = name + "." + std::to_string(i);
            key.count(chunk + ".tokens", static_cast<std::int64_t>(prompt.clip_l[i].tokens.size()))
               .flag(chunk + ".l_overrides", !prompt.clip_l[i].overrides.empty())
               .flag(chunk + ".l_rows", emphasis_reads_token_rows(prompt.clip_l[i].weights));
            if (i < prompt.clip_g.size())
                key.count(chunk + ".g_tokens", static_cast<std::int64_t>(prompt.clip_g[i].tokens.size()))
                   .flag(chunk + ".g_overrides", !prompt.clip_g[i].overrides.empty())
                   .flag(chunk + ".g_rows", emphasis_reads_token_rows(prompt.clip_g[i].weights));
        }
    }
    // (a hand-written simulation, not a trace: the exact tier, until §9 moves it onto the traced encoder)
    request.templated = false;
    request.finish = [&](std::vector<StageResourcePlan>& plans) {
        for (auto& plan : plans) {
            plan.retained_components = components;
            if (plan.streamed) for (auto& k : plan.retained_components) k = sdxl_clip_streamed_key(k);
        }
    };
    request.trace = [&](std::span<const plan::Dim>) {
        StageResourcePlan plan;
        plan.representation = "sdxl-clip-" + std::to_string(static_cast<int>(prepared.inference_dtype));
        ClipStorageTrace trace(plan, prepared, card);
        for (const auto& [text, prompt] : prompts.by_text) { (void)text; trace.prompt(prompt); }
        plan.activation_bytes = trace.memory.peak_bytes();
        plan.workspace_reuse_bytes = trace.memory.graph_pool_bytes();
        plan.complete = prepared.baked || prepared.stack.empty();
        std::vector<plan::PlanDraft> alternatives;
        // Resident unless the INI opts in to streaming (see the VAE note above).
        if (!streamed) { alternatives.push_back(plan::PlanDraft{plan}); return alternatives; }
        ModuleLayout left_layer, right_layer;
        {
            ShapeModuleConstructionScope shape;
            // One representative layer per fixed SDXL encoder architecture; do
            // not construct both complete encoders on the scheduler's CPU path.
            CLIPLEncoderLayer l(768, 12, 3072);
            CLIPGResBlock g(1280, 20, 5120);
            left_layer = module_layout(*l, prepared.inference_dtype);
            right_layer = module_layout(*g, prepared.inference_dtype);
        }
        for (int depth = forced_depth > 0 ? maximum_depth : 1; depth <= maximum_depth; ++depth) {
            auto copy = plan;
            copy.streamed = true;
            copy.prefetch_depth = depth;
            copy.representation += ":stream=" + std::to_string(depth);
            copy.resident_weights_bytes -= trace.block_resident_bytes;
            copy.initial_h2d_bytes -= trace.block_initial_upload;
            copy.h2d_bytes_per_forward = trace.block_stage_upload;
            copy.streaming_layouts = {{"clip-l-layer", left_layer.hash, left_layer.bytes},
                                      {"clip-g-layer", right_layer.hash, right_layer.bytes}};
            copy.streaming_ring_bytes = checked_resource_mul(
                checked_resource_add(left_layer.bytes, right_layer.bytes), static_cast<std::size_t>(depth + 1));
            alternatives.push_back(plan::PlanDraft{std::move(copy)});
        }
        return alternatives;
    };
    return plan::plan_stage(request);
}

}  // namespace foxburrow

namespace foxburrow {
namespace {
// Every SdxlTuning field picks code or a weights representation: all of them are in the key. A field added to
// the struct fails this assertion until it is keyed below.
// Its field count: an aggregate takes at most as many initialisers as it has fields, so a new field of any type
// trips this (a sizeof check missed a bool landing in padding: audit 5).
struct AnyField { template <class T> operator T() const; };
template <class T, class... A> concept BraceInitialisable = requires { T{std::declval<A>()...}; };
static_assert(BraceInitialisable<SdxlTuning, AnyField, AnyField, AnyField, AnyField, AnyField, AnyField, AnyField,
                                 AnyField, AnyField, AnyField, AnyField, AnyField> &&
              !BraceInitialisable<SdxlTuning, AnyField, AnyField, AnyField, AnyField, AnyField, AnyField, AnyField,
                                  AnyField, AnyField, AnyField, AnyField, AnyField, AnyField>,
              "a new SdxlTuning field must be added to key_sdxl_tuning (and this count of 12)");
void key_sdxl_tuning(plan::PlanKey& key, const SdxlTuning& t) {
    key.flag("fp8", t.fp8_enabled).flag("fp8_per_channel", t.fp8_per_channel)
       .flag("fp8_protect_ffn_down", t.fp8_protect_ffn_down)
       .count("fp8_act_headroom", std::bit_cast<std::int32_t>(t.fp8_act_headroom))
       .flag("fp8_dynamic_act", t.fp8_dynamic_act).count("fp8_calib_forwards", t.fp8_calib_forwards)
       .flag("fp8_geglu_interleave", t.fp8_geglu_interleave).flag("sage", t.sage_enabled)
       .flag("fp8_conv", t.fp8_conv).flag("fp8_conv_int8", t.fp8_conv_int8).flag("fp8_conv_probe", t.fp8_conv_probe)
       .flag("linear_int8", t.linear_int8);
}

SDXLUNet sdxl_unet_shape(const PreparedSdxlWeights& prepared) {
    return prepared.unet_blocks
        ? make_sdxl_unet_shape(*prepared.unet_blocks, prepared.inference_dtype, prepared.unet_tuning)
        : make_sdxl_unet_shape(*prepared.unet_representation, prepared.inference_dtype, prepared.unet_tuning);
}

// The UNet's layout hash: a module build (sdxl_unet_shape), so worked out once per representation, dtype and
// tuning and remembered while the representation lives (every placement pass asks for it: audit 5).
std::uint64_t sdxl_unet_layout_hash(const PreparedSdxlWeights& prepared) {
    plan::PlanKey tuning("sdxl", "unet_layout", -1, 0);
    tuning.count("dtype", static_cast<std::int64_t>(prepared.inference_dtype));
    key_sdxl_tuning(tuning, prepared.unet_tuning);
    const std::shared_ptr<const void> owner = prepared.unet_blocks
        ? std::shared_ptr<const void>(prepared.unet_blocks) : std::shared_ptr<const void>(prepared.unet_representation);
    return plan::memo_layout(owner, tuning.text(), [&] { return sdxl_unet_layout(sdxl_unet_shape(prepared)).hash; });
}
}

bool sdxl_denoise_is_plain(const GenerateParams& request) {
    return request.init_image.empty() && request.init_mask.empty()
        && request.end_image.empty() && request.resolved_loras.empty()
        && request.subseed_strength == 0.0f && !generate_needs_advanced_cond(request)
        && (!request.prepared_inpaint ||
            (!request.prepared_inpaint->active && !request.prepared_inpaint->full_res));
}

std::vector<StageResourcePlan> sdxl_denoise_resource_plans(
    const PreparedSdxlWeights& prepared, const SDXLPipeline::EncodedPrompts& conditioning,
    const GenerateParams& request, const Gpu& card, bool hires, int width, int height,
    const std::vector<torch::Tensor>& inputs, const ClipBPE& tokenizer, int batch_width) {
    if ((!prepared.unet_representation && !prepared.unet_blocks) || !conditioning.valid()) return {};
    torch::NoGradGuard no_grad;
    const auto workspace = fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index());
    plan::PlanRequest plan_request{plan::PlanKey("sdxl", hires ? "denoise_hires" : "denoise_base",
                                                  card.cuda_index(), workspace)};
    auto& key = plan_request.key;
    plan_request.detail = "width=" + std::to_string(width) + " height=" + std::to_string(height);

    // The weights: the UNet's layout (every SDXL UNet of one layout runs the same kernels on the same shapes,
    // whatever checkpoint or baked LoRA stack fills it: maltose 2026-09-21 built 1,590 plans for 310 reuses
    // keyed on contents), its representation settings, the checkpoint markers the request inherits.
    key.layout("unet", sdxl_unet_layout_hash(prepared));
    key.count("dtype", static_cast<std::int64_t>(prepared.inference_dtype));
    key_sdxl_tuning(key, prepared.unet_tuning);
    // (the UNet's forward reads these two from the live settings, not the snapshot: unet.cpp)
    key.flag("live_sage", runtime_tuning().sdxl.sage_enabled)
       .flag("live_fp8_conv_probe", runtime_tuning().sdxl.fp8_conv_probe);
    const bool v_pred = request.prediction == PredictionType::VPrediction
        || (request.prediction == PredictionType::Epsilon && prepared.checkpoint->v_pred);
    key.count("prediction", static_cast<std::int64_t>(request.prediction)).flag("v_pred", v_pred);
    key.flag("zsnr", request.zsnr < 0 ? prepared.checkpoint->ztsnr : request.zsnr != 0);
    // Which alternatives exist.
    const bool force_streamed = runtime_tuning().stream_always("sdxl_unet");
    const auto* dispatcher = dispatcher_for_generate();
    const int maximum_depth = runtime_tuning().prefetch_depth_override > 0
        ? runtime_tuning().prefetch_depth_override
        : (dispatcher ? std::max(1, dispatcher->defaults().prefetch_depth) : 1);
    key.flag("stream_always", force_streamed).count("prefetch_depth", maximum_depth)
       .flag("prefetch_forced", runtime_tuning().prefetch_depth_override > 0);
    // The sampling loop's structure: the sampler and schedule pick the sigmas (their count is the loop's), the
    // feature cache its rails. Steps are a key field, as H3's: the first and last steps and the cache rails
    // differ, so the loop is not one repeated body.
    key.flag("hires", hires).count("batch_width", batch_width);
    key.choice("sampler", to_string(parse_sampler(request.sampler).value_or(Sampler::EulerA)));
    key.choice("scheduler", to_string(parse_scheduler(request.scheduler).value_or(SigmaScheduler::Karras)));
    key.count("steps", request.steps).count("hires_steps", request.hires_steps);
    key.count("hires_denoise", std::bit_cast<std::int32_t>(request.hires_denoise));
    key.count("hires_upscale", std::bit_cast<std::int32_t>(request.hires_upscale));
    key.count("cache_interval", std::max(1, request.cache_interval))
       .count("cache_branch_id", std::clamp(request.cache_branch_id, 0, 2))
       .count("hires_cache_interval", request.hires_cache_interval);
    // The job's sizes.
    const auto width_size = plan_request.size("width", width, 8);
    const auto height_size = plan_request.size("height", height, 8);
    (void)plan_request.size("request_width", request.width);
    (void)plan_request.size("request_height", request.height);
    key.count("inputs", static_cast<std::int64_t>(inputs.size()));
    std::vector<plan::PlanSize> input_sizes;
    // ([B, 4, h, w]: the batch and the channels are structure)
    if (!inputs.empty()) input_sizes = plan_request.tensor("input", inputs.front(), {0, 1});
    // The prompts: plain ones by their encoded structure (chunks, tensors), never their text. Regional,
    // scheduled and composable prompts, masks, sources and variation re-derive structure from the text and
    // the pictures inside the forward: their key is a digest of all of it (exact tier, over-specific).
    const bool plain = sdxl_denoise_is_plain(request);
    key.flag("plain", plain);
    if (plain) {
        key.flag("same_prompt", request.positive_prompt == request.negative_prompt);
        for (const auto* text : {&request.positive_prompt, &request.negative_prompt}) {
            const auto found = conditioning.by_text.find(*text);
            const std::string role = text == &request.positive_prompt ? "positive" : "negative";
            key.count(role + ".chunks", found == conditioning.by_text.end() ? -1 : found->second.num_chunks);
            if (found == conditioning.by_text.end()) continue;
            // (the trace feeds the job's own encoded tensors: their sizes are structure, all key counts; the
            // chunk count above fixes them)
            (void)plan_request.tensor(role + ".sequence", found->second.sequence, {0, 1, 2});
            (void)plan_request.tensor(role + ".pooled", found->second.pooled, {0, 1});
        }
        key.count("prompts", static_cast<std::int64_t>(conditioning.by_text.size()));
    } else {
        ContentDigest digest;
        digest.field(generate_plan_signature(request));
        digest.field(request.positive_prompt);
        digest.field(request.negative_prompt);
        std::vector<std::string> texts;
        for (const auto& [text, encoded] : conditioning.by_text) texts.push_back(text);
        std::sort(texts.begin(), texts.end());
        for (const auto& text : texts) {
            const auto& encoded = conditioning.by_text.at(text);
            digest.field(text);
            digest.integer(static_cast<std::uint64_t>(encoded.num_chunks));
            for (const auto* t : {&encoded.sequence, &encoded.pooled}) {
                digest.integer(t->defined());
                if (t->defined()) for (const auto d : fb::weight_sizes(*t)) digest.integer(static_cast<std::uint64_t>(d));
            }
        }
        key.digest("request", digest.finish());
        key_prepared_inpaint(key, request);
    }
    // Plain requests are templated (the UNet, sampler and pipeline are on Dims; the latent follows the width
    // and height symbols). The others are keyed by a digest of their text: the exact tier.
    plan_request.templated = plain;
    plan_request.alignment = 512;
    plan_request.graph_pool = true;

    plan_request.finish = [&](std::vector<StageResourcePlan>& plans) {
        for (auto& plan : plans)
            plan.retained_components = {plan.streamed ? sdxl_unet_streamed_key(prepared.unet_key) : prepared.unet_key};
    };
    // Both query-tile alternatives' plan objects live until the trace returns (draft_of).
    std::array<StageResourcePlan, 2> traced_plans;
    plan_request.trace = [&](std::span<const plan::Dim> symbols) {
        std::vector<plan::PlanDraft> alternatives;
        for (std::size_t alternative = 0; alternative < traced_plans.size(); ++alternative) {
            const std::int64_t query_tile = alternative ? 128 : 0;
            auto model = sdxl_unet_shape(prepared);
            auto& plan = traced_plans[alternative];
            const auto layout = sdxl_unet_layout(model);
            plan.representation = "sdxl-unet-layout:" + std::to_string(layout.hash)
                + ":attention-tile=" + std::to_string(query_tile)
                + ":batch=" + std::to_string(batch_width);
            plan.tile_batch = batch_width;
            plan.attention_query_tile = query_tile;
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
                        if (!tensor.defined() || fb::weight_bytes(tensor) == 0) continue;
                        descriptors.push_back({entry.key(), tensor.scalar_type(), fb::weight_sizes(tensor)});
                        upload = checked_resource_add(upload, fb::weight_bytes(tensor));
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
                        fb::weight_bytes(*prepared.unet_representation->get(entry)));
            }
            if (!fp8::has_fp8_tensorcores(card.device())) {
                // (constant work of the weights: measured in its own scope, never in the stage's trace)
                const plan::PlanTracePause untraced;
                const MetaAllocationTracePause unpooled;
                for (const auto& entry : model->named_modules()) {
                    auto* linear = dynamic_cast<nn::LinearImpl*>(entry.value().get());
                    auto* convolution = dynamic_cast<nn::Conv2dImpl*>(entry.value().get());
                    const bool fp8_linear = linear && linear->weight_fp8.defined() && fb::weight_bytes(linear->weight_fp8);
                    if (!fp8_linear && !(convolution && convolution->fp8_ready())) continue;
                    MetaAllocationTraceScope expansion(512);
                    if (fp8_linear) linear->expand_fp8_to_dense(prepared.inference_dtype);
                    else convolution->expand_fp8_to_dense(prepared.inference_dtype);
                    const auto retained = expansion.live_bytes();
                    plan.resident_weights_bytes = checked_resource_add(plan.resident_weights_bytes, retained);
                    plan.transient_load_bytes = std::max(plan.transient_load_bytes, expansion.peak_bytes() - retained);
                }
            }
            torch::Tensor input;
            if (!inputs.empty()) input = fb::meta_input(inputs.front(), plan::dims_of(input_sizes, symbols));
            MetaOperatorPlanningScope operators(card.cuda_index(), plan, workspace);
            MetaAllocationTraceScope trace(512, true);
            const auto output = sdxl_denoise_metadata_forward(prepared, request, conditioning,
                model, hires, width, height, input, tokenizer, batch_width,
                plan::Shape{plan::floordiv(height_size.in(symbols), 8), plan::floordiv(width_size.in(symbols), 8)});
            auto draft = fb::draft_of(plan);
            fb::finish_trace(draft, trace, {output});
            if (force_streamed && unsupported_stream_representation)
                throw std::runtime_error("SDXL FP8 streaming requires native FP8 support on the selected device");
            // SDXL runs RESIDENT; the streamed UNet only when the INI opts in: offered freely, value() chose it
            // whenever peers pinned another UNet (sucrose 2026-09-21 23:07, 47 s denoise vs ~5 s).
            if (!force_streamed) {
                auto resident = draft;
                resident.plan.transient_load_bytes = checked_resource_add(resident.plan.transient_load_bytes,
                                                                          convolution_repack_bytes);
                alternatives.push_back(std::move(resident));
            }
            if (force_streamed && !unsupported_stream_representation && maximum_block) {
                const auto block_layout = tensor_layout({{"sdxl-unet-block", c10::kByte,
                    {static_cast<std::int64_t>(maximum_block)}}});
                for (int depth = runtime_tuning().prefetch_depth_override > 0 ? maximum_depth : 1;
                     depth <= maximum_depth; ++depth) {
                    auto streamed = draft;
                    auto& p = streamed.plan;
                    p.compute_reference = plan.representation;
                    p.streamed = true;
                    p.prefetch_depth = depth;
                    p.representation += ":stream=" + std::to_string(depth);
                    p.resident_weights_bytes = 0;
                    p.initial_h2d_bytes = 0;
                    p.h2d_bytes_per_forward = model->planned_upload_bytes;
                    p.forward_count = 1;
                    p.streaming_layouts = {{"sdxl-unet-block", block_layout.hash, maximum_block}};
                    p.streaming_ring_bytes = checked_resource_mul(maximum_block, static_cast<std::size_t>(depth + 1));
                    alternatives.push_back(std::move(streamed));
                }
            }
            // The tiled-query alternative only where it needs less library workspace than the native one.
            if (!query_tile) {
                const plan::PlanTracePause untraced;
                const MetaAllocationTracePause descriptors;
                bool dominated = true;
                for (const auto& native : plan.attention_plans) {
                    const auto tiled = prepare_attention(card.cuda_index(), native->geometry(), 128);
                    if (tiled->workspace_bytes() < native->workspace_bytes()) { dominated = false; break; }
                }
                if (dominated) break;
            }
        }
        return alternatives;
    };
    return plan::plan_stage(plan_request);
}

void sdxl_request_pixel_ceiling(std::shared_ptr<const PreparedSdxlWeights> prepared,
    const SDXLPipeline::EncodedPrompts& conditioning, const GenerateParams& request,
    const Gpu& card, const std::string& commitment, const ClipBPE& tokenizer) {
    if (!prepared || (!prepared->unet_representation && !prepared->unet_blocks) || !conditioning.valid()) return;
    // Only the lightest denoise says where nothing fits any more: anything
    // else would put the ceiling below what a lighter job can run.
    const bool lightest = sdxl_denoise_is_plain(request)
        && std::ranges::all_of(conditioning.by_text, [](const auto& entry) {
               return entry.second.num_chunks == 1;
           });
    if (!lightest) return;
    // (asked before anything a request holds is gathered: this runs in every
    // plain denoise's plan build)
    (void)card;   // (every card is worked out, not only the one whose plan build asked)
    const auto text_weight = conditioning.by_text.size();
    const auto architecture = [prepared] {
        return std::to_string(sdxl_unet_layout_hash(*prepared)) + ":"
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
            const auto plans = sdxl_denoise_resource_plans(*prepared, conditioning, sized,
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
