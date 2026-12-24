#include "foxburrow/vae_kind.hpp"
#include "foxburrow/sdxl_resource_plan.hpp"
#include "foxburrow/pixel_encoding.hpp"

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
#include "foxburrow/sampler.hpp"
#include "foxburrow/pixel_ceiling.hpp"
#include "foxburrow/plan_trace.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/plan_cache.hpp"
#include "foxburrow/aggregate_fields.hpp"
#include "foxburrow/regional.hpp"
#include "foxburrow/tokenization.hpp"
#include "foxburrow/sdxl_pipeline.hpp"
#include "foxburrow/clip_l.hpp"
#include "foxburrow/clip_g.hpp"
#include "foxburrow/module_bytes.hpp"
#include "foxburrow/weights.hpp"
#include "foxburrow/tile_starts.hpp"

#include <ATen/Context.h>

#include <algorithm>
#include <array>
#include <bit>
#include <deque>
#include <mutex>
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

struct SdxlVaeShape {
    AutoencoderKL model;
    std::size_t resident = 0;
    std::size_t upload = 0;
    std::size_t streamed_forward = 0;
};

SdxlVaeShape make_sdxl_vae_shape(const PreparedSdxlWeights& prepared, bool encode) {
    std::unordered_map<std::string, Shape> shapes;
    const auto add = [&](std::string key, Shape shape) {
        if (key.starts_with(kSdxlPrefixVae)) key.erase(0, std::string_view{kSdxlPrefixVae}.size());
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
// The prepared inpaint: its structure (active, full-res, which pictures exist and their layouts) in the key.
// Its pictures are at the request's size (the width and height symbols; fb::prepared_input checks them), and
// a full-resolution inpaint's box follows the mask's content: four symbols, returned for the trace.
std::optional<std::array<plan::PlanSize, 4>> key_prepared_inpaint(plan::PlanRequest& plan_request,
                                                                  const GenerateParams& request) {
    auto& key = plan_request.key;
    const auto& inpaint = request.prepared_inpaint;
    key.flag("inpaint", inpaint != nullptr);
    if (!inpaint) return std::nullopt;
    key.flag("inpaint.active", inpaint->active).flag("inpaint.full_res", inpaint->full_res);
    const std::pair<const char*, const torch::Tensor*> pictures[] = {
        {"orig_img", &inpaint->orig_img}, {"overlay_mask", &inpaint->overlay_mask},
        {"img_proc_hwc", &inpaint->img_proc_hwc}, {"mask_proc", &inpaint->mask_proc},
        {"encode_image", &inpaint->encode_image}};
    for (const auto& [name, t] : pictures) plan_request.key_layout(std::string("inpaint.") + name, *t);
    // (the decode pastes only without hires: sdxl_vae_decode_pixels)
    const bool pastes = inpaint->active && inpaint->full_res && !request.wants_hires();
    key.flag("inpaint.pastes", pastes);
    if (!pastes) return std::nullopt;
    return std::array<plan::PlanSize, 4>{plan_request.size("inpaint.box.x1", inpaint->x1),
                                         plan_request.size("inpaint.box.y1", inpaint->y1),
                                         plan_request.size("inpaint.box.height", inpaint->y2 - inpaint->y1),
                                         plan_request.size("inpaint.box.width", inpaint->x2 - inpaint->x1)};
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
    const GenerateParams& request, bool source_prepared_pixels, const torch::Tensor& latent, int published_slot,
    const std::string& repeat) {
    if (!repeat.empty() && !encode) throw std::logic_error("SDXL VAE planning: only an encode repeats");
    if (width <= 0 || height <= 0 || width % 8 || height % 8)
        throw std::invalid_argument("VAE resource plan requires positive pixel dimensions divisible by eight");
    max_tile_batch = std::max(1, max_tile_batch);
    // The candidates: plain arithmetic per job (§5.2a). Each (tile, batch) is looked up on its own below, the
    // tile and batch as bindings, so a size with 9 candidates and one with 15 share their stored plans.
    std::vector<int> tiles;
    if (requested_tile > 0) tiles.push_back(encode ? std::max(8, requested_tile) : requested_tile);
    else {
        tiles.push_back(0);
        // (the shrinking fallback, tile_ladder, always ending on the minimum)
        const int minimum = encode ? 8 : 1;
        for (const int tile : tile_ladder(std::max(width, height) / 8, minimum)) tiles.push_back(tile);
        if (tiles.back() != minimum) tiles.push_back(minimum);
        // The ladder alone misses the edges at which a whole tile row/column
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
                    // (the breakpoint on the ladder: the rung at or above it keeps the grid at `count` tiles or
                    // fewer, and every size's breakpoints are rungs, so their keys are shared: tile_ladder)
                    const auto rung = tile_rung_at_or_above(edge);
                    // Smaller candidates use the existing fallback, where
                    // overlap clamps change the grid instead of this formula.
                    // (and never under the minimum: an overlap under 8 lets a breakpoint reach rungs 1-7)
                    if (rung <= active_overlap || rung >= largest || rung < minimum) continue;
                    tiles.push_back(static_cast<int>(rung));
                }
            }
        }
        std::sort(tiles.begin() + 1, tiles.end(), std::greater<int>());
        tiles.erase(std::unique(tiles.begin(), tiles.end()), tiles.end());
    }
    torch::NoGradGuard no_grad;
    const auto workspace = fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index());
    const bool streamed = runtime_tuning().stream_always("sdxl_vae");
    const auto depths = card_streaming_depths(card);
    const auto layout_hash = sdxl_vae_layout(prepared);
    if (!encode && (!latent.defined() || fb::weight_sizes(latent) != Shape{1, 4, height / 8, width / 8}))
        throw std::logic_error("VAE decode planning requires the actual latent geometry");
    // The VAE module and its constants, made once per call and only when some candidate is traced. The
    // candidates are planned at once (plan::plan_each), so the first trace to ask makes it, the others wait
    // for it, and all read it after: nothing of it changes once made (a forward on Meta reads the module).
    struct SharedShape {
        std::once_flag made;
        std::optional<SdxlVaeShape> shape;
        std::size_t maximum_block = 0;
    };
    const auto shared = std::make_shared<SharedShape>();
    const auto model_shape = [&prepared, encode, shared]() -> const SdxlVaeShape& {
        std::call_once(shared->made, [&] {
            // (the model's layout: constant work of the key's weights, never the trace or its pool. Built in
            // the first candidate's trace, its allocations counted in no trace: two traces of one key
            // differed by them, 496 nonzero allocations, and R4 discarded twelve templates, glucose 12-16)
            const plan::PlanTracePause untraced;
            const MetaAllocationTracePause unpooled;
            shared->shape.emplace(make_sdxl_vae_shape(prepared, encode));
            for (const auto& [prefix, block] : shared->shape->model->stream_blocks(encode)) {
                (void)prefix;
                shared->maximum_block =
                    std::max(shared->maximum_block, module_layout(*block, prepared.vae_dtype).bytes);
            }
        });
        return *shared->shape;
    };
    // One request per (tile, batch) candidate, each owning what its trace writes; what they share of this
    // call (the prepared weights, the job's request, the settings read above) none of them changes.
    std::vector<plan::PlanRequest> requests;
    {
        for (const auto [tile, batch] : tile_candidates(tiles, max_tile_batch)) {
            plan::PlanRequest plan_request{plan::PlanKey("sdxl", encode ? "vae_encode" : "vae_decode",
                                                          card.cuda_index(), workspace)};
            auto& key = plan_request.key;
            plan_request.detail = "width=" + std::to_string(width) + " height=" + std::to_string(height) +
                                  " tile=" + std::to_string(tile) + " batch=" + std::to_string(batch);
            key.layout("vae", layout_hash).count("inference_dtype", static_cast<std::int64_t>(prepared.inference_dtype));
            key.flag("prepared_pixels", source_prepared_pixels).count("overlap", overlap);
            key.flag("stream_always", streamed).count("prefetch_depth", depths.maximum).flag("prefetch_forced", depths.forced);
            // The decode's paste-back (hires off) and the crop follow the prepared inpaint.
            key.flag("hires", request.wants_hires());
            const auto inpaint_box_sizes = key_prepared_inpaint(plan_request, request);
            // (the tile and the batch are constants of the tiling code, TileAxis: key fields)
            key.count("tile", tile).count("batch", batch);
            // (an encode stage publishes the trace's own output, its latent, at this slot: the stage after
            // it is planned from it while the encode runs. A decode's picture leaves through the host and is
            // declared by its stage, declare_image_output; a training caller publishes nothing of it.)
            key.count("published_slot", published_slot);
            if (!repeat.empty()) key.flag("repeated_" + repeat, true);   // (every other key as it was)
            if (published_slot >= 0) plan_request.output_slots = {published_slot};
            const auto width_size = plan_request.size("width", width, 8);
            const auto height_size = plan_request.size("height", height, 8);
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
                // (its layout is keyed and rebuilt by fb::meta_input: a strided source's strides pick the
                // convolution's memory format)
                source_sizes = plan_request.tensor("source", source, {0, 1});
            }
            // (templated: the tiled VAE is on TileAxis, every size a formula of the width and height)
            plan_request.templated = true;
            plan_request.alignment = 512;
            plan_request.graph_pool = true;
            plan_request.finish = [&components](std::vector<StageResourcePlan>& plans) {
                for (auto& plan : plans) {
                    plan.retained_components = components;
                    if (plan.streamed) for (auto& k : plan.retained_components) k = sdxl_vae_streamed_key(k);
                }
            };
            // (the plan the trace's operators are recorded against: the request's own, alive with it: draft_of)
            const auto traced_plan = std::make_shared<StageResourcePlan>();
            plan_request.trace = [&prepared, &card, &request, model_shape, shared, traced_plan, source, source_sizes,
                                  inpaint_box_sizes, width_size, height_size, tile, batch, encode, overlap,
                                  source_prepared_pixels, workspace, streamed, depths, repeat](
                                     std::span<const plan::Dim> symbols) {
                const auto& vae = model_shape();
                auto model = vae.model;   // (the holder: the one module, which a forward only reads)
                auto& plan = *traced_plan;
                plan = StageResourcePlan{};   // (each trace of the request from nothing)
                const auto maximum_block = shared->maximum_block;
                plan.representation = std::string("sdxl-vae-") + (encode ? "encode-" : "decode-")
                    + std::to_string(static_cast<int>(prepared.vae_dtype));
                plan.tile_width = plan.tile_height = tile;
                plan.tile_batch = batch;
                plan.resident_weights_bytes = vae.resident;
                plan.initial_h2d_bytes = vae.upload;
                plan.forward_count = 0;
                MetaOperatorPlanningScope operators(card.cuda_index(), plan, workspace);
                // (the host picture a hires encode uploads: made before the trace, as the run's is made on the host)
                const auto host_picture = encode && !source_prepared_pixels
                    ? fb::empty({height_size.in(symbols), width_size.in(symbols), 3},
                                at::TensorOptions().device(at::kMeta).dtype(at::kByte))
                    : torch::Tensor{};
                MetaAllocationTraceScope trace(512, true);
                torch::Tensor output;
                // (the inputs at the job's symbols: fb::meta_input checks them against the job's tensor)
                const auto source_meta = [&] { return fb::meta_input(source, plan::dims_of(source_sizes, symbols)); };
                if (encode) {
                    const auto encode_one = [&] {
                        const auto input = source_prepared_pixels
                            ? source_meta().to(prepared.inference_dtype)
                            : host_rgb_to_unit(host_picture, at::kMeta, prepared.inference_dtype,
                                               c10::MemoryFormat::Contiguous);
                        output = sdxl_vae_encode_tensor(model, input, prepared.inference_dtype, tile, overlap,
                                                        batch);
                    };
                    // (a caller's loop of encodes: one pass traced, its input arriving in it, as the run's)
                    if (repeat.empty()) encode_one();
                    else fb::plan_repeat(repeat, plan::Dim(1), [&](std::int64_t) { encode_one(); });
                } else {
                    const auto external = source_meta();
                    const auto image = sdxl_vae_decode_tensor(model, external.to(prepared.inference_dtype),
                                                              tile, overlap, batch);
                    std::optional<InpaintBox> box;
                    if (inpaint_box_sizes) {
                        const auto& b = *inpaint_box_sizes;
                        box = InpaintBox{b[0].in(symbols), b[1].in(symbols), b[2].in(symbols), b[3].in(symbols)};
                    }
                    output = sdxl_vae_decode_pixels(image, request, box ? &*box : nullptr);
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
                for (int depth = depths.first(); depth <= depths.maximum; ++depth) {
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
                    p.streaming_ring_bytes = streaming_ring_bytes(p.streaming_layouts, depth, depths.ring_granule);
                    drafts.push_back(std::move(copy));
                }
                return drafts;
            };
            requests.push_back(std::move(plan_request));
        }
    }
    std::vector<StageResourcePlan> alternatives;
    for (auto& plans : plan::plan_each(requests))
        alternatives.insert(alternatives.end(), std::make_move_iterator(plans.begin()),
                            std::make_move_iterator(plans.end()));
    return alternatives;
}

namespace {
// The two SDXL text encoders, shape-only on Meta, bound to the prepared masters' tensors as the loader binds them
// (restore_module_from_host): the modules the text stage runs.
struct SdxlClipShape {
    CLIPLEncoder left{nullptr};
    CLIPGEncoder right{nullptr};
};
SdxlClipShape make_sdxl_clip_shape(const PreparedSdxlWeights& prepared) {
    ShapeModuleConstructionScope shape;
    SdxlClipShape result{CLIPLEncoder(), CLIPGEncoder()};
    const auto restore = [&](torch::nn::Module& module, const Weights& master, const char* name) {
        const auto loaded = restore_module_from_host(module, master, torch::kMeta, prepared.inference_dtype);
        if (!loaded.missing.empty() || !loaded.shape_mismatches.empty())
            throw std::logic_error(std::string("SDXL ") + name + " master does not match its module");
    };
    restore(*result.left, *prepared.checkpoint->clip_l, "CLIP-L");
    restore(*result.right, *prepared.checkpoint->clip_g, "CLIP-G");
    return result;
}
}

std::vector<StageResourcePlan> sdxl_text_resource_plans(const PreparedSdxlWeights& prepared,
    const PreparedSdxlPrompts& prompts, const Gpu& card, const std::vector<ContentKey>& components) {
    if (!prepared.checkpoint || !prepared.checkpoint->clip_l || !prepared.checkpoint->clip_g)
        throw std::logic_error("CLIP resource plan preceded host weights");
    const auto workspace = fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index());
    plan::PlanRequest request{plan::PlanKey("sdxl", "text_encode", card.cuda_index(), workspace)};
    std::deque<StageResourcePlan> traced;   // (the trace's plan: its draft points at it until plan_stage returns)
    auto& key = request.key;
    // The encoders' layouts and dtype, whether the stack is baked, which alternatives exist, and the prompts'
    // structure: every chunk is 77 tokens, so the structure is the chunk counts and, per chunk, whether it
    // carries textual-inversion overrides and whether its emphasis reads the token rows. Never the text.
    key.layout("clip_l", plan::layout_of(std::shared_ptr<const Weights>(prepared.checkpoint->clip_l)))
       .layout("clip_g", plan::layout_of(std::shared_ptr<const Weights>(prepared.checkpoint->clip_g)));
    key.count("dtype", static_cast<std::int64_t>(prepared.inference_dtype));
    key.flag("complete", prepared.baked || prepared.stack.empty());
    const bool streamed = runtime_tuning().stream_always("sdxl_clip");
    const auto depths = card_streaming_depths(card);
    key.flag("stream_always", streamed).count("prefetch_depth", depths.maximum).flag("prefetch_forced", depths.forced);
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
    // Templated: every chunk is 77 tokens, so the key's structure fixes every size (no symbol).
    request.templated = true;
    request.alignment = 512;
    request.graph_pool = true;
    request.finish = [&](std::vector<StageResourcePlan>& plans) {
        for (auto& plan : plans) {
            plan.retained_components = components;
            if (plan.streamed) for (auto& k : plan.retained_components) k = sdxl_clip_streamed_key(k);
        }
    };
    request.trace = [&](std::span<const plan::Dim>) {
        const auto dtype = prepared.inference_dtype;
        auto& plan = traced.emplace_back();
        plan.representation = "sdxl-clip-" + std::to_string(static_cast<int>(dtype));
        // The stage's encoders, shape-only on Meta, bound to the masters (constant work of the key's layouts:
        // never the stage's trace or pool).
        SdxlClipShape encoders;
        {
            const plan::PlanTracePause untraced;
            const MetaAllocationTracePause unpooled;
            encoders = make_sdxl_clip_shape(prepared);
        }
        // The weights: each tensor's aligned storage (module_layout: the loader's slot size) and its
        // bytes (the upload), and the streamed alternatives' blocks. A chunk streams every CLIP-L layer (the
        // module holds only the layers SDXL reads, clip_l.hpp) and every CLIP-G layer (the pooled output reads
        // the final one).
        plan.resident_weights_bytes = checked_resource_add(module_layout(*encoders.left, dtype).bytes,
                                                           module_layout(*encoders.right, dtype).bytes);
        plan.initial_h2d_bytes = checked_resource_add(resident_module_bytes(*encoders.left, torch::kMeta),
                                                      resident_module_bytes(*encoders.right, torch::kMeta));
        std::size_t block_resident = 0, block_upload = 0, chunk_upload = 0;
        const auto blocks = [&](torch::nn::ModuleList& layers, std::size_t per_chunk) {
            for (std::size_t i = 0; i < layers->size(); ++i) {
                const auto upload = resident_module_bytes(*layers[i], torch::kMeta);
                block_resident = checked_resource_add(block_resident, module_layout(*layers[i], dtype).bytes);
                block_upload = checked_resource_add(block_upload, upload);
                if (i < per_chunk) chunk_upload = checked_resource_add(chunk_upload, upload);
            }
        };
        auto& left_layers = encoders.left->encoder->layers;
        auto& right_layers = encoders.right->transformer->resblocks;
        blocks(left_layers, left_layers->size());
        blocks(right_layers, right_layers->size());
        const auto left_layer = module_layout(*left_layers[0], dtype);
        const auto right_layer = module_layout(*right_layers[0], dtype);
        // The stage's encode, traced: every prompt's chunks through both encoders, the emphasis and the finite
        // check, each prompt's conditioning copied to the host as it finishes (none stays on the card).
        std::size_t chunks = 0;
        MetaOperatorPlanningScope operators(card.cuda_index(), plan, workspace);
        MetaAllocationTraceScope trace(512, true);
        for (const auto& [text, prompt] : prompts.by_text) {
            (void)text;
            (void)encode_prepared_prompt(encoders.left, encoders.right, prompt, torch::Device(torch::kMeta));
            chunks += prompt.clip_l.size();
        }
        auto draft = fb::draft_of(plan);
        fb::finish_trace(draft, trace, {});
        // (after the finish, which marks a trace's plan complete: an unbaked LoRA stack's is not)
        draft.plan.complete = prepared.baked || prepared.stack.empty();
        std::vector<plan::PlanDraft> alternatives;
        // Resident unless the INI opts in to streaming (see the VAE note above).
        if (!streamed) { alternatives.push_back(std::move(draft)); return alternatives; }
        for (int depth = depths.first(); depth <= depths.maximum; ++depth) {
            auto copy = draft;
            auto& p = copy.plan;
            p.streamed = true;
            p.prefetch_depth = depth;
            p.representation += ":stream=" + std::to_string(depth);
            p.resident_weights_bytes -= block_resident;
            p.initial_h2d_bytes -= block_upload;
            p.h2d_bytes_per_forward = checked_resource_mul(chunk_upload, chunks);
            p.streaming_layouts = {{"clip-l-layer", left_layer.hash, left_layer.bytes},
                                   {"clip-g-layer", right_layer.hash, right_layer.bytes}};
            p.streaming_ring_bytes = streaming_ring_bytes(p.streaming_layouts, depth, depths.ring_granule);
            alternatives.push_back(std::move(copy));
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
// Its field count (aggregate_fields: a sizeof check missed a bool landing in padding, audit 5).
static_assert(aggregate_fields<SdxlTuning> == 12,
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

}  // namespace

SDXLUNet sdxl_unet_shape(const PreparedSdxlWeights& prepared) {
    return prepared.unet_blocks
        ? make_sdxl_unet_shape(*prepared.unet_blocks, prepared.inference_dtype, prepared.unet_tuning)
        : make_sdxl_unet_shape(*prepared.unet_representation, prepared.inference_dtype, prepared.unet_tuning);
}

namespace {
// (sdxl_unet_plan_card_weights' work beside the trace: the fp8 expansion and the resident pack)
void sdxl_unet_plan_card_weights_untraced(SDXLUNet& model, const PreparedSdxlWeights& prepared, const Gpu& card,
                                          StageResourcePlan& plan, bool resident);
}  // namespace

SdxlUnetPlanModel sdxl_unet_plan_model(const PreparedSdxlWeights& prepared, StageResourcePlan& plan) {
    SdxlUnetPlanModel unet{sdxl_unet_shape(prepared)};
    const auto layout = sdxl_unet_layout(unet.model);
    unet.layout_hash = layout.hash;
    plan.resident_weights_bytes = layout.bytes;
    if (prepared.unet_blocks) {
        for (const auto& block : prepared.unet_blocks->blocks())
            for (const auto& tensor : block.tensors)
                plan.initial_h2d_bytes = checked_resource_add(plan.initial_h2d_bytes, tensor.bytes);
    } else {
        plan.initial_h2d_bytes = checked_resource_add(plan.initial_h2d_bytes,
            prepared.unet_representation->bytes_under(""));
    }
    return unet;
}

void sdxl_unet_plan_card_weights(SDXLUNet& model, const PreparedSdxlWeights& prepared, const Gpu& card,
                                 StageResourcePlan& plan, bool resident) {
    sdxl_unet_plan_card_weights_untraced(model, prepared, card, plan, resident);
    // (the weights were rebound beside the trace, which keeps each by its TensorImpl: a trace that knew one from
    //  the model's construction is told its new strides -- else every operator after reads the layout it had
    //  before, as the convolution's planned use read a packed weight as contiguous, 12-21 22:03: every SDXL
    //  denoise refused `convolution geometry omitted`)
    if (auto* trace = plan::PlanTrace::active()) {
        for (const auto& entry : model->named_parameters(true)) (void)trace->resync_rebound(entry.value());
        for (const auto& entry : model->named_buffers(true)) (void)trace->resync_rebound(entry.value());
    }
    if (!resident) return;
    // (said, never assumed, and read as the TRACE reads it (fb::is_contiguous asks the active trace's layout):
    //  a convolution left unpacked in either would put (c5g)'s copies, or a geometry the card never runs, back)
    if (sdxl_unet_convolution_repack_bytes(model) != 0)
        throw std::logic_error("SDXL plan: a UNet convolution weight is not channels-last as the trace reads it");
}

namespace {
void sdxl_unet_plan_card_weights_untraced(SDXLUNet& model, const PreparedSdxlWeights& prepared, const Gpu& card,
                                          StageResourcePlan& plan, bool resident) {
    // (constant work of the weights: measured in its own scope, never in the stage's trace)
    const plan::PlanTracePause untraced;
    const MetaAllocationTracePause unpooled;
    // The resident loader's finish, in its order and in one load measure (sdxl_components' recipe.finish): every fp8
    // linear's expansion, then every fp8 convolution's, on a card without fp8 tensor cores, then the channels-last
    // pack of every convolution (Transient, as the run scopes it). The stage's pool keeps each one's freed blocks
    // for the next that fits them, so their scratch is the pool they grow together (E42).
    const bool expand = !fp8::has_fp8_tensorcores(card.device());
    const auto finish = measure_meta_load([&] {
        if (expand) {
            for (const auto& entry : model->named_modules()) {
                auto* linear = dynamic_cast<nn::LinearImpl*>(entry.value().get());
                if (linear && linear->weight_fp8.defined() && fb::weight_bytes(linear->weight_fp8))
                    linear->expand_fp8_to_dense(prepared.inference_dtype);
            }
            for (const auto& entry : model->named_modules()) {
                auto* convolution = dynamic_cast<nn::Conv2dImpl*>(entry.value().get());
                if (convolution && convolution->fp8_ready()) convolution->expand_fp8_to_dense(prepared.inference_dtype);
            }
        }
        // (the card's forwards copy no convolution weight; a streamed UNet's blocks arrive as the host holds them:
        //  unpacked, as here. A model left contiguous traced a weight copy before every convolution the card never
        //  makes -- 9.6 (c5g): those planned instances, where a size coincided, took the card's next allocation and
        //  the cursor went off its plan.)
        if (resident) {
            const fb::LifetimeScope temporary(fb::Lifetime::Transient);
            pack_sdxl_convolutions_channels_last(model);
        }
    });
    plan.resident_weights_bytes = checked_resource_add(plan.resident_weights_bytes, finish.live);
    plan.transient_load_bytes = std::max(plan.transient_load_bytes, finish.transient());
}
}  // namespace

namespace {

// The UNet's layout hash: a module build (sdxl_unet_shape), so worked out once per representation, dtype and
// tuning and remembered while the representation lives (every placement pass asks for it: audit 5).
std::uint64_t sdxl_unet_layout_hash(const PreparedSdxlWeights& prepared) {
    plan::PlanKey tuning("sdxl", "unet_layout", -1, 0);
    tuning.count("dtype", static_cast<std::int64_t>(prepared.inference_dtype));
    key_sdxl_tuning(tuning, prepared.unet_tuning);
    const std::shared_ptr<const void> owner = prepared.unet_blocks
        ? std::shared_ptr<const void>(prepared.unet_blocks) : std::shared_ptr<const void>(prepared.unet_representation);
    return plan::memo_layout(owner, tuning.text(), [&] {
        auto shape = sdxl_unet_shape(prepared);
        return sdxl_unet_layout(shape).hash;
    });
}
}

bool sdxl_denoise_is_plain(const GenerateParams& request) {
    return request.init_image.empty() && request.init_mask.empty()
        && request.subseed_strength == 0.0f && !generate_needs_advanced_cond(request)
        && (!request.prepared_inpaint ||
            (!request.prepared_inpaint->active && !request.prepared_inpaint->full_res));
}

namespace {
// The structure a regional, scheduled or composable prompt gives the denoise, never its text: what
// sdxl_generate_impl derives from the same parsers (pipeline.cpp), each looked-up text by its role and
// chunk count (the encoded tensors' sizes follow the chunks; the padding to the longest is the impl's).
void key_sdxl_prompt_structure(plan::PlanKey& key, const GenerateParams& request,
                               const SDXLPipeline::EncodedPrompts& conditioning) {
    // (a text the conditioning lacks: the impl throws "undeclared SDXL conditioning text"; keyed as -1, as
    // the positive and negative counts are)
    const auto chunks = [&](const std::string& text) -> std::int64_t {
        const auto found = conditioning.by_text.find(text);
        return found == conditioning.by_text.end() ? -1 : found->second.num_chunks;
    };
    key.count("prompt.empty.chunks", chunks(""));   // (the padding's text)
    const bool regional = detect_regional_keywords(request.positive_prompt);
    key.flag("prompt.regional", regional);
    if (regional) {
        // (a regional prompt is never also scheduled or composable: the impl derives those only without it)
        if (request.regional_mode == "off") return;
        const auto parsed = parse_regional_prompt(request.positive_prompt, request.negative_prompt);
        // (two or more regions: latent mode runs a UNet forward per region and composites, any other mode
        // attends per region in one forward, sdxl_generate_impl)
        key.count("prompt.regions", static_cast<std::int64_t>(parsed.regions.size()))
           .flag("prompt.regional_latent", request.regional_mode == "latent")
           .flag("prompt.region_negatives", parsed.has_per_region_neg)
           .count("prompt.base.chunks", parsed.base_prompt.empty() ? -1 : chunks(parsed.base_prompt));
        // (the rectangles are contents: build_region_masks fills masks at the latent's sizes whatever they
        // are, as the Anima key says)
        for (std::size_t i = 0; i < parsed.regions.size(); ++i) {
            const auto& r = parsed.regions[i];
            const auto at = "prompt.region." + std::to_string(i);
            key.count(at + ".chunks", chunks(r.prompt))
               .count(at + ".negative.chunks", parsed.has_per_region_neg ? chunks(r.negative) : -1);
        }
        return;
    }
    // Composable terms, each with its base and hires schedules; the negative's schedules (the hires one
    // with Forge's offsets, as the impl parses it).
    const int base_steps = std::max(1, request.steps);
    const int hires_steps = request.hires_steps > 0 ? request.hires_steps : request.steps;
    const auto schedules = [&](const std::string& name, std::string_view text) {
        const std::pair<const char*, std::vector<ScheduledPrompt>> passes[] = {
            {".base", parse_prompt_schedule(text, base_steps)},
            {".hires", parse_prompt_schedule(text, hires_steps, base_steps, 1.0)}};
        for (const auto& [pass, schedule] : passes) {
            std::vector<std::pair<int, std::size_t>> entries;
            for (const auto& e : schedule) entries.emplace_back(e.end_at_step, static_cast<std::size_t>(chunks(e.text)));
            key_schedule(key, name + pass, entries);
        }
    };
    const auto terms = parse_composable(request.positive_prompt);
    key.count("prompt.terms", static_cast<std::int64_t>(terms.size()));
    for (std::size_t t = 0; t < terms.size(); ++t) {
        key.real("prompt.term." + std::to_string(t) + ".weight", terms[t].weight);
        schedules("prompt.term." + std::to_string(t), terms[t].text);
    }
    schedules("prompt.negative", request.negative_prompt);
}
// A denoise plan's UNet in its key: its layout (every SDXL UNet of one layout runs the same kernels on the same
// shapes, whatever checkpoint or baked LoRA stack fills it: maltose 2026-09-21 built 1,590 plans for 310 reuses
// keyed on contents), its dtype and representation settings, and the live settings its forward reads.
void key_sdxl_unet(plan::PlanKey& key, const PreparedSdxlWeights& prepared) {
    key.layout("unet", sdxl_unet_layout_hash(prepared));
    key.count("dtype", static_cast<std::int64_t>(prepared.inference_dtype));
    key_sdxl_tuning(key, prepared.unet_tuning);
    // (the UNet's forward reads these two from the live settings, not the snapshot: unet.cpp)
    key.flag("live_sage", runtime_tuning().sdxl.sage_enabled)
       .flag("live_fp8_conv_probe", runtime_tuning().sdxl.fp8_conv_probe);
}

// One query tile's alternative of a denoise plan's UNet (0: native attention; 128: tiled queries): the
// shape-only UNet's weights (and their FP8 expansion where the card has no FP8 tensor cores), traced, resident,
// or streamed at every depth when the INI opts in (`streamable` plans only: the fused cohort path runs
// resident). `forward` makes the stage's inputs (before the trace: retained inputs) and returns the traced run
// (its outputs). `plan` is the request's own, which the trace's operators are recorded against (draft_of). One
// routine for the single denoise planner and the cohort planner; sdxl_unet_plans asks both tiles.
struct SdxlUnetOptions {
    int batch_width = 1;
    bool streamable = true;
    bool force_streamed = false;
    StreamingDepths depths;
};
using SdxlUnetRun = std::function<std::vector<torch::Tensor>()>;
std::vector<plan::PlanDraft> sdxl_unet_alternative(const PreparedSdxlWeights& prepared, const Gpu& card,
    std::size_t workspace, const SdxlUnetOptions& options, std::int64_t query_tile, StageResourcePlan& plan,
    const std::function<SdxlUnetRun(SDXLUNet& model)>& forward) {
    const bool force_streamed = options.streamable && options.force_streamed;
    std::vector<plan::PlanDraft> alternatives;
    plan = StageResourcePlan{};   // (each trace of the request from nothing)
    {
        auto unet = sdxl_unet_plan_model(prepared, plan);
        auto& model = unet.model;
        plan.representation = "sdxl-unet-layout:" + std::to_string(unet.layout_hash)
            + ":attention-tile=" + std::to_string(query_tile)
            + ":batch=" + std::to_string(options.batch_width);
        plan.tile_batch = options.batch_width;
        plan.attention_query_tile = query_tile;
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
        sdxl_unet_plan_card_weights(model, prepared, card, plan, !force_streamed);
        // (the stage's inputs, made before the trace: retained inputs, never its activations)
        const auto run = forward(model);
        MetaOperatorPlanningScope operators(card.cuda_index(), plan, workspace);
        MetaAllocationTraceScope trace(512, true);
        const auto outputs = run();
        auto draft = fb::draft_of(plan);
        fb::finish_trace(draft, trace, outputs);
        if (force_streamed && unsupported_stream_representation)
            throw std::runtime_error("SDXL FP8 streaming requires native FP8 support on the selected device");
        // SDXL runs RESIDENT; the streamed UNet only when the INI opts in: offered freely, value() chose it
        // whenever peers pinned another UNet (sucrose 2026-09-21 23:07, 47 s denoise vs ~5 s).
        if (!force_streamed) alternatives.push_back(draft);   // (its pack's scratch: in the load measure, E42)
        if (force_streamed && !unsupported_stream_representation && maximum_block) {
            const auto block_layout = tensor_layout({{"sdxl-unet-block", c10::kByte,
                {static_cast<std::int64_t>(maximum_block)}}});
            for (int depth = options.depths.first(); depth <= options.depths.maximum; ++depth) {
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
                p.streaming_ring_bytes = streaming_ring_bytes(p.streaming_layouts, depth, options.depths.ring_granule);
                alternatives.push_back(std::move(streamed));
            }
        }
    }
    return alternatives;
}

// A UNet request's plans: its two query-tile alternatives as one request each (the tile a key count), planned
// at once (plan::plan_each), the native one's first. `trace_of` gives a tile's trace, which records against
// the plan it is handed (the request's own). The tiled alternative is offered only where it needs less
// library workspace than the native one: decided here from the native answer's attention plans, per job,
// so that neither template holds a choice its sizes do not show.
using SdxlUnetTrace = std::function<std::vector<plan::PlanDraft>(std::span<const plan::Dim>)>;
std::vector<StageResourcePlan> sdxl_unet_plans(const Gpu& card, const plan::PlanRequest& base,
    const std::function<SdxlUnetTrace(std::int64_t query_tile,
                                      const std::shared_ptr<StageResourcePlan>& traced_plan)>& trace_of) {
    std::vector<plan::PlanRequest> requests;
    for (const std::int64_t query_tile : {std::int64_t{0}, std::int64_t{128}}) {
        auto request = base;
        request.key.count("attention_query_tile", query_tile);
        request.detail += " attention_tile=" + std::to_string(query_tile);
        request.trace = trace_of(query_tile, std::make_shared<StageResourcePlan>());
        requests.push_back(std::move(request));
    }
    // The tiled-query alternative only where it needs less library workspace than the native one: decided
    // from the native answer's attention plans, once per request identity, and remembered (each call prepared
    // every geometry again, on the scheduler's thread too: audit 2.4-1 F7). Where the verdict is not known
    // the native request is answered FIRST and the tiled one asked only if it can win: its trace is 4 to
    // 10 times the native one's operators, and most sizes never need it. (glucose 12-18: asked beside the
    // native one at every new size, plan_each, a cold denoise build went from 1.2 s to 14-127 s and prod's
    // SDXL jobs waited 19 s at the median.) Both at once, plan_each, only where the tiled one is known to be
    // offered.
    static std::mutex verdict_mu;
    static std::unordered_map<std::string, bool> verdicts;   // (request identity -> dominated; under verdict_mu)
    const auto identity = plan::request_identity(requests[0]);
    std::optional<bool> known;
    {
        std::lock_guard lock(verdict_mu);
        if (const auto found = verdicts.find(identity); found != verdicts.end()) known = found->second;
    }
    if (known && !*known) {
        auto answers = plan::plan_each(requests);
        auto plans = std::move(answers[0]);
        if (plans.empty()) return plans;   // (no native answer: nothing is offered)
        plans.insert(plans.end(), std::make_move_iterator(answers[1].begin()), std::make_move_iterator(answers[1].end()));
        return plans;
    }
    auto plans = plan::plan_stage(requests[0]);
    if (plans.empty() || known) return plans;
    bool dominated = true;
    for (const auto& native : plans.front().attention_plans) {
        const auto tiled = prepare_attention(card.cuda_index(), native->geometry(), 128);
        if (tiled->workspace_bytes() < native->workspace_bytes()) { dominated = false; break; }
    }
    {
        std::lock_guard lock(verdict_mu);
        // (bounded: forgotten whole, each then decided again from its native answer)
        if (verdicts.size() >= 4096) verdicts.clear();
        verdicts[identity] = dominated;
    }
    if (dominated) return plans;
    auto tiled = plan::plan_stage(requests[1]);
    plans.insert(plans.end(), std::make_move_iterator(tiled.begin()), std::make_move_iterator(tiled.end()));
    return plans;
}
}  // namespace

std::vector<StageResourcePlan> sdxl_denoise_resource_plans(
    const PreparedSdxlWeights& prepared, const SDXLPipeline::EncodedPrompts& conditioning,
    const GenerateParams& request, const Gpu& card, bool hires, int width, int height,
    const std::vector<torch::Tensor>& inputs, const ClipBPE& tokenizer) {
    if ((!prepared.unet_representation && !prepared.unet_blocks) || !conditioning.valid()) return {};
    torch::NoGradGuard no_grad;
    const auto workspace = fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index());
    plan::PlanRequest plan_request{plan::PlanKey("sdxl", hires ? "denoise_hires" : "denoise_base",
                                                  card.cuda_index(), workspace)};
    // (the trace finishes with the latent the stage publishes: kSlotSdxlXFinal)
    plan_request.output_slots = {0};
    auto& key = plan_request.key;
    plan_request.detail = "width=" + std::to_string(width) + " height=" + std::to_string(height);

    key_sdxl_unet(key, prepared);
    const bool v_pred = request.prediction == PredictionType::VPrediction
        || (request.prediction == PredictionType::Epsilon && prepared.checkpoint->v_pred);
    key.count("prediction", static_cast<std::int64_t>(request.prediction)).flag("v_pred", v_pred);
    key.flag("zsnr", request.zsnr < 0 ? prepared.checkpoint->ztsnr : request.zsnr != 0);
    // Which alternatives exist.
    const bool force_streamed = runtime_tuning().stream_always("sdxl_unet");
    const auto depths = card_streaming_depths(card);
    key.flag("stream_always", force_streamed).count("prefetch_depth", depths.maximum)
       .flag("prefetch_forced", depths.forced);
    // The sampling loop's structure: the sampler and schedule pick the sigmas (their count is the loop's), the
    // feature cache its rails. The step count is a SYMBOL where the step loop's passes follow only their
    // places from the loop's ends (the first steps' warm-up in its head, the zero last sigma in its tail):
    // one template for every step count. It stays a key field where a pass's behaviour follows the step count itself: a
    // scheduled prompt's switch step, img2img's and the hires pass's truncated schedule, DDIM's own
    // discretisation (its pass count is not the step count), DeepCache (its refresh steps, step % interval,
    // may fall in a short trace's head or tail and fit a false middle; and an exact loop answers one count
    // only, so every step count would spend one of the key's variants), the SDE samplers (their Brownian
    // tree's allocations follow each step's sigma pair, not its place) and the INI's always-stream (the
    // streamed alternative's uploads per forward are summed over the traced steps, a plain number).
    key.flag("hires", hires);
    // (a request SDXL refuses is planned as the default and refused by its run, sdxl_scheduler / request_sampler)
    const auto sampler = family_sampler(request, ModelFamily::SDXL, Sampler::EulerA).value_or(Sampler::EulerA);
    key.choice("sampler", to_string(sampler));
    key.choice("scheduler", to_string(sdxl_scheduler_of(request).value_or(SigmaScheduler::Karras)));
    const bool advanced = generate_needs_advanced_cond(request);
    const bool steps_symbol = !hires && !advanced && request.init_image.empty() && sampler != Sampler::DDIM &&
                              sampler != Sampler::DPMPP_SDE && sampler != Sampler::DPMPP_2M_SDE &&
                              request.cache_interval <= 1 && !force_streamed;
    std::optional<plan::PlanSize> steps_size;
    if (steps_symbol) steps_size = plan_request.size("steps", request.steps);
    else key.count("steps", request.steps);
    key.count("hires_steps", request.hires_steps);
    key.count("hires_denoise", std::bit_cast<std::int32_t>(request.hires_denoise));
    key.count("hires_upscale", std::bit_cast<std::int32_t>(request.hires_upscale));
    key.count("cache_interval", std::max(1, request.cache_interval))
       .count("cache_branch_id", std::clamp(request.cache_branch_id, 0, 2))
       .count("hires_cache_interval", request.hires_cache_interval);
    // The job's sizes.
    const auto width_size = plan_request.size("width", width, 8);
    const auto height_size = plan_request.size("height", height, 8);
    key.count("inputs", static_cast<std::int64_t>(inputs.size()));
    std::vector<plan::PlanSize> input_sizes;
    // ([B, 4, h, w]: the batch and the channels are structure)
    if (!inputs.empty()) input_sizes = plan_request.tensor("input", inputs.front(), {0, 1});
    // The prompts by their encoded structure (chunks, tensors), never their text; a regional, scheduled or
    // composable prompt by the structure its parse gives (key_sdxl_prompt_structure). (LoRAs never reach
    // here: an SDXL stack is baked into the UNet before planning, the dispatcher clears resolved_loras, and
    // the UNet's layout is keyed above.)
    {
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
        key.flag("advanced_prompt", advanced);
        if (advanced) key_sdxl_prompt_structure(key, request, conditioning);
    }
    // The source and the mask: an img2img source's latent is the stage's input (its sizes declared above);
    // the strength fixes the truncated schedule, the fill mode its noise. The base pass reads the mask with an
    // active mask, the hires pass (resume) whenever the request has one. (The paste is the decode's.)
    key.flag("init_image", !request.init_image.empty()).flag("init_mask", !request.init_mask.empty())
       .real("denoising_strength", request.denoising_strength).count("inpaint_fill", request.inpaint_fill)
       .flag("soft_inpainting", request.soft_inpainting)
       .flag("variation", request.subseed_strength > 0.0f);   // (a second noise draw and its slerp)
    const auto& inpaint = request.prepared_inpaint;
    const bool reads_mask = inpaint && inpaint->mask_proc.defined() &&
        (hires ? !request.init_mask.empty() : !request.init_image.empty() && inpaint->active);
    key.flag("mask", reads_mask);
    // The mask is [1, 1, H, W] at the request's canvas (prepare_inpaint, a full-res crop resized back to it).
    // The base pass's canvas is the stage's width and height: the mask enters at those symbols. The hires
    // pass's is the base canvas, which no hires size is a formula of (hires_ratio_size rounds to 64), and that
    // pass reads the mask only through an interpolate to the hires latent: its two sizes are key counts (as
    // symbols nothing would read them, and C2 refuses such a template).
    plan::Shape hires_mask_sizes;
    if (reads_mask && hires) {
        hires_mask_sizes = {1, 1, plan::Dim(fb::raw_size(inpaint->mask_proc, 2)),
                            plan::Dim(fb::raw_size(inpaint->mask_proc, 3))};
        key.count("mask.height", hires_mask_sizes[2].traced_value())
           .count("mask.width", hires_mask_sizes[3].traced_value());
    }
    // Every request is templated: the UNet, sampler and pipeline are on Dims, the latent follows the width
    // and height symbols, the source and mask their own.
    plan_request.templated = true;
    plan_request.alignment = 512;
    plan_request.graph_pool = true;

    plan_request.finish = [&](std::vector<StageResourcePlan>& plans) {
        for (auto& plan : plans)
            plan.retained_components = {plan.streamed ? sdxl_unet_streamed_key(prepared.unet_key) : prepared.unet_key};
    };
    // (what the traces share of this call none of them changes; each records against its request's own plan)
    return sdxl_unet_plans(card, plan_request, [&](std::int64_t query_tile,
                                                    const std::shared_ptr<StageResourcePlan>& traced_plan) {
      return SdxlUnetTrace([&, query_tile, traced_plan](std::span<const plan::Dim> symbols) {
        return sdxl_unet_alternative(prepared, card, workspace, {1, true, force_streamed, depths}, query_tile,
                                     *traced_plan, [&](SDXLUNet& model) -> SdxlUnetRun {
            torch::Tensor input;
            if (!inputs.empty()) input = fb::meta_input(inputs.front(), plan::dims_of(input_sizes, symbols));
            // (the mask at the canvas symbols or the keyed sizes, in a copy of the prepared pixels the trace
            // reads it from; fb::meta_input checks them against the job's mask)
            auto traced_request = request;
            if (reads_mask) {
                auto traced_inpaint = std::make_shared<PreparedInpaint>(*inpaint);
                traced_inpaint->mask_proc = fb::meta_input(inpaint->mask_proc, hires ? hires_mask_sizes
                    : plan::Shape{1, 1, height_size.in(symbols), width_size.in(symbols)});
                traced_request.prepared_inpaint = std::move(traced_inpaint);
            }
            const plan::Shape latent_hw{plan::floordiv(height_size.in(symbols), 8),
                                        plan::floordiv(width_size.in(symbols), 8)};
            const auto steps = steps_size ? steps_size->in(symbols) : plan::Dim(request.steps);
            return [&, model_ptr = &model, input, traced_request, latent_hw, steps] {
                // (the step loop's count: the steps symbol, when it is one)
                std::optional<fb::PlanRepeatCount> steps_count;
                if (steps_size) steps_count.emplace("sampler_steps", steps);
                return std::vector<torch::Tensor>{sdxl_denoise_metadata_forward(prepared, traced_request,
                    conditioning, *model_ptr, hires, width, height, input, tokenizer, latent_hw)};
            };
        });
      });
    });
}

std::vector<StageResourcePlan> sdxl_cohort_resource_plans(const PreparedSdxlWeights& prepared,
    const std::vector<SdxlCohortMember>& members, const Gpu& card, bool hires, int width, int height,
    const std::vector<torch::Tensor>& inputs, const ClipBPE& tokenizer) {
    if ((!prepared.unet_representation && !prepared.unet_blocks) || members.size() < 2) return {};
    for (const auto& member : members)
        if (!member.request || !member.conditioning || !member.conditioning->valid()) return {};
    // The fused path runs the UNet resident: under the INI's always-stream there is no cohort plan.
    if (runtime_tuning().stream_always("sdxl_unet")) return {};
    torch::NoGradGuard no_grad;
    const auto& first = *members.front().request;
    const auto workspace = fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index());
    plan::PlanRequest plan_request{plan::PlanKey("sdxl", hires ? "cohort_hires" : "cohort_base",
                                                  card.cuda_index(), workspace)};
    auto& key = plan_request.key;
    plan_request.detail = "width=" + std::to_string(width) + " height=" + std::to_string(height)
                        + " members=" + std::to_string(members.size());
    // The cohort's structure only (what every member shares, by the fusion rules; never a member's own
    // prompt, seed or guidance): the UNet, the resolved prediction and zSNR, the pass's schedule, the
    // width, the padded chunk count, and the canvas as symbols.
    key_sdxl_unet(key, prepared);
    const bool v_pred = first.prediction == PredictionType::VPrediction
        || (first.prediction == PredictionType::Epsilon && prepared.checkpoint->v_pred);
    const bool zsnr = first.zsnr < 0 ? prepared.checkpoint->ztsnr : first.zsnr != 0;
    key.flag("v_pred", v_pred).flag("zsnr", zsnr);
    key.choice("scheduler", to_string(sdxl_scheduler_of(first).value_or(SigmaScheduler::Karras)));
    // (the steps a symbol on the base pass, as the single job's denoise has them: the full schedule's loop;
    //  the hires pass's truncated schedule keeps them a key field)
    std::optional<plan::PlanSize> steps_size;
    if (hires) key.count("steps", first.hires_steps > 0 ? first.hires_steps : first.steps);
    else steps_size = plan_request.size("steps", first.steps);
    if (hires) key.count("hires_denoise", std::bit_cast<std::int32_t>(first.hires_denoise));
    key.count("members", static_cast<std::int64_t>(members.size()));
    int chunks = 1;
    for (const auto& member : members) {
        // (the fused run pads with the empty prompt's conditioning: without it there is nothing to plan)
        if (!member.conditioning->by_text.contains("")) return {};
        for (const auto* text : {&member.request->positive_prompt, &member.request->negative_prompt}) {
            const auto found = member.conditioning->by_text.find(*text);
            if (found == member.conditioning->by_text.end()) return {};
            chunks = std::max(chunks, found->second.num_chunks);
        }
    }
    key.count("chunks", chunks);
    // The canvas: the base pass's width and height (its latent their eighths); the hires pass's latents, every
    // member's at the first's sizes (their layouts keyed: fb::meta_input checks the sizes).
    std::optional<plan::PlanSize> width_size, height_size;
    std::vector<plan::PlanSize> latent_sizes;
    key.count("inputs", static_cast<std::int64_t>(inputs.size()));
    if (hires) {
        if (inputs.size() != members.size()) return {};
        latent_sizes = plan_request.tensor("latent", inputs.front(), {0, 1});
        for (std::size_t i = 1; i < inputs.size(); ++i)
            plan_request.key_layout("latent." + std::to_string(i), inputs[i]);
    } else {
        width_size = plan_request.size("width", width, 8);
        height_size = plan_request.size("height", height, 8);
    }
    plan_request.templated = true;
    plan_request.alignment = 512;
    plan_request.graph_pool = true;
    plan_request.finish = [&](std::vector<StageResourcePlan>& plans) {
        for (auto& plan : plans) plan.retained_components = {prepared.unet_key};
    };
    // (what the traces share of this call none of them changes; each records against its request's own plan)
    return sdxl_unet_plans(card, plan_request, [&](std::int64_t query_tile,
                                                    const std::shared_ptr<StageResourcePlan>& traced_plan) {
      return SdxlUnetTrace([&, query_tile, traced_plan](std::span<const plan::Dim> symbols) {
        const SdxlUnetOptions options{static_cast<int>(members.size()), false, false, {}};
        return sdxl_unet_alternative(prepared, card, workspace, options, query_tile, *traced_plan,
                                     [&](SDXLUNet& model) -> SdxlUnetRun {
            std::vector<torch::Tensor> latents;
            plan::Shape latent_hw;
            if (hires) {
                const auto dims = plan::dims_of(latent_sizes, symbols);
                for (const auto& input : inputs) latents.push_back(fb::meta_input(input, dims));
            } else {
                latent_hw = {plan::floordiv(height_size->in(symbols), 8), plan::floordiv(width_size->in(symbols), 8)};
            }
            const auto steps = steps_size ? steps_size->in(symbols) : plan::Dim(first.steps);
            return [&, model_ptr = &model, latents, latent_hw, steps] {
                // (the step loop's count: the steps symbol, when it is one)
                std::optional<fb::PlanRepeatCount> steps_count;
                if (steps_size) steps_count.emplace("sampler_steps", steps);
                // The cohort's run itself, on Meta: each member's request with the checkpoint's markers resolved
                // (a Meta pipeline has no checkpoint to detect them from).
                SDXLPipeline pipeline(torch::Device(torch::kMeta), prepared.inference_dtype, tokenizer);
                std::vector<GenerateParams> resolved;
                resolved.reserve(members.size());
                for (const auto& member : members) {
                    auto request = *member.request;
                    if (request.prediction == PredictionType::Epsilon && prepared.checkpoint->v_pred)
                        request.prediction = PredictionType::VPrediction;
                    if (request.zsnr < 0) request.zsnr = prepared.checkpoint->ztsnr ? 1 : 0;
                    resolved.push_back(std::move(request));
                }
                std::vector<SDXLPipeline::BaseDenoiseBatchItem> items;
                for (std::size_t i = 0; i < members.size(); ++i)
                    items.push_back({&resolved[i], members[i].conditioning, {}, {}});
                const auto results = pipeline.generate_batch_no_decode(items, hires, latents, model_ptr,
                                                                       hires ? nullptr : &latent_hw);
                std::vector<torch::Tensor> outputs;
                for (const auto& result : results) outputs.push_back(result.x_final);
                return outputs;
            };
        });
      });
    });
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
        asking.op = StageOp{ModelFamily::SDXL, hires ? StageStep::DenoiseHires : StageStep::DenoiseBase};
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
            sized.sampler = Sampler::Euler;
            sized.sampler_word.clear();
            sized.scheduler = SigmaScheduler::Normal;
            sized.scheduler_word.clear();
            std::vector<torch::Tensor> inputs;
            if (hires)
                inputs.push_back(torch::empty({1, 4, height / 8, width / 8},
                    torch::TensorOptions().dtype(prepared->inference_dtype)));
            // (the phantom latent is the stage input the real hires stage receives on its card, never a
            //  CPU-prepared upload: meta_input reads that from its stage boundary)
            const fb::PlanInputArrival arriving(inputs, std::vector<at::Device>(inputs.size(), on.device()));
            const auto plans = sdxl_denoise_resource_plans(*prepared, conditioning, sized,
                on, hires, width, height, inputs, *tokenizer);
            std::size_t smallest = 0;
            for (const auto& plan : plans)
                if (plan.complete && (smallest == 0 || plan.total_bytes() < smallest)) smallest = plan.total_bytes();
            return smallest;
        };
        request_pixel_ceiling(std::move(asking));
    }
}
}
