#include "foxburrow/plan_cache.hpp"
#include "foxburrow/model_registry.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/cuda_arena.hpp"   // LifetimeScope / WeightTenantScope
#include "foxburrow/residency.hpp"
#include "foxburrow/upscaler_kind.hpp"
#include "foxburrow/esrgan_common.hpp"
#include "foxburrow/model_loader.hpp"

#include "foxburrow/content_digest.hpp"
#include "foxburrow/convolution_plan.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/size_class.hpp"
#include <mutex>
#include <climits>
#include "foxburrow/gpus.hpp"
#include "foxburrow/model_cache.hpp"

#include "foxburrow/model_loader_gate.hpp"   // bound concurrent cold disk reads
#include "foxburrow/module_bytes.hpp"
#include "foxburrow/realesrgan.hpp"
#include "foxburrow/pth_loader.hpp"
#include "foxburrow/stage_bus.hpp"   // ComponentLoadScope (LOAD_ESRGAN timing)
#include "foxburrow/tile_starts.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <set>

namespace foxburrow {

namespace {

// THE KIND (plan 9.1): an RRDB net from one Ready .pth unit. Its master is made in preparation (one funded
// peak: the pickle's storages and the final channels-last fp16 slab together, before the first weight read),
// and every device copy is built and poured from it by the one loader (model_loader.hpp).
ContentKey upscaler_key(const ModelEntry& unit) {
    return unit_key(unit, ModelSubkind::Upscaler, torch::kHalf, "rrdbnet:channels-last");
}

std::shared_ptr<ModelBase> produce_upscaler(ModelPool::Preparation& preparation, const ModelEntry& unit,
                                            const ContentKey& key) {
    const auto source = content_identity(unit);
    const std::string& label = unit.name;
    // Inspect pickle tensor geometry without reading any weight payload. All source storages and final
    // channels-last fp16 storage must fit together before the first physical weight allocation or disk read.
    const auto plan = inspect_pth_state_dict(source.path, source.version);
    const auto shape = build_rrdbnet_from_state_dict(plan.tensors, label);
    // (the constructor arguments a device copy rebuilds the shape from: the master holds weights, not structure)
    const int scale = shape->scale_, num_feat = shape->num_feat_, num_grow_ch = shape->num_grow_ch_;
    const int num_block = static_cast<int>(shape->body->size());
    // (once a master: the builder runs twice here, on the geometry and on the read weights)
    spdlog::info("RRDBNet: loading {} (scale={}, num_feat={}, num_block={}, params={})", label, scale, num_feat,
                 num_block, plan.tensors.size());
    std::size_t destination_bytes = 0;
    const auto measure = [&](const auto& named) {
        for (const auto& kv : named) {
            const auto elements = static_cast<std::size_t>(fb::weight_numel(kv.value()));
            if (elements > SIZE_MAX / sizeof(std::uint16_t))
                throw std::overflow_error("upscaler master geometry overflow");
            const auto bytes = HostWeightSlab::aligned_bytes(elements * sizeof(std::uint16_t));
            if (bytes > SIZE_MAX - destination_bytes)
                throw std::overflow_error("upscaler master layout overflow");
            destination_bytes += bytes;
        }
    };
    measure(shape->named_parameters());
    measure(shape->named_buffers());
    if (plan.storage_bytes > SIZE_MAX - destination_bytes)
        throw std::overflow_error("upscaler preparation peak overflow");
    preparation.reserve(plan.storage_bytes + destination_bytes);
    auto state = load_pth_state_dict(source.path, source.version,
        [&](std::size_t bytes) { return preparation.storage(bytes); });
    const auto net = build_rrdbnet_from_state_dict(state, label);
    auto weights = std::make_shared<Weights>(label, "", torch::kHalf, -1);
    weights->retain_preparation(preparation.storage(destination_bytes));
    if (!weights->reserve_storage(destination_bytes))
        throw std::runtime_error("upscaler master allocation failed");
    const auto stash = [&](const auto& named) {
        for (const auto& kv : named) {
            // Copy and convert directly into the final slab. NHWC staging followed by a view produces
            // channels-last without a second fp16 tensor or an unfunded temporary layout conversion.
            const auto& tensor = kv.value();
            auto stored = fb::weight_sizes(tensor).size() == 4
                ? weights->stage_host(tensor.permute({0, 2, 3, 1}), torch::kHalf).permute({0, 3, 1, 2})
                : weights->stage_host(tensor, torch::kHalf);
            weights->insert(kv.key(), std::move(stored));
        }
    };
    stash(net->named_parameters());
    stash(net->named_buffers());
    weights->finalize();

    LoadRecipe<RRDBNet> recipe;
    recipe.build = [=](RRDBNet& model, const LoadContext&) {
        ShapeModuleConstructionScope construction;
        model = RRDBNet(scale, 3, 3, num_feat, num_block, num_grow_ch);
        model->eval();
    };
    // Weights::load_into, NOT a hand-rolled copy_ loop: it DMAs through PinnedStagingRing::copy_h2d (the path
    // this master exists to make fast) into tensors bound at the master's own (channels-last) strides, and says
    // what is missing instead of silently half-filling the module.
    recipe.pour = [label](RRDBNet& model, const LoadContext& ctx) {
        for (auto& parameter : model->named_parameters()) {
            const auto* tensor = ctx.master->get(parameter.key());
            if (!tensor) throw std::runtime_error("upscaler '" + label + "' host master is missing " + parameter.key());
            bind_inference_tensor(parameter.value(), at::empty_strided(fb::weight_sizes(*tensor),
                fb::weight_strides(*tensor), tensor->options().device(ctx.device)));
        }
        auto stats = ctx.master->load_into(*model, ctx.device, torch::kHalf);
        if (!stats.missing.empty())
            throw std::runtime_error("upscaler '" + label + "': host master is missing " +
                                     std::to_string(stats.missing.size()) + " tensor(s), first '" +
                                     stats.missing.front() + "': the master and the module disagree on its shape");
        return stats;
    };
    auto model = std::make_shared<Model<RRDBNet>>(key,
        LoadSpec{.subkind = ModelSubkind::Upscaler, .label = label, .dtype = torch::kHalf,
                 .load_stage = StageKind::LOAD_ESRGAN},
        std::move(recipe));
    model->set_master(std::move(weights));
    return model;
}

}  // namespace

std::shared_ptr<ModelBase> prepare_upscaler(const std::string& name) {
    require_preparation_thread("upscaler disk");
    const auto unit = ready_unit_named(ModelKind::Upscaler, name, "upscaler");
    if (unit.path.extension() != ".pth" && unit.path.extension() != ".pt")
        throw std::runtime_error("unsupported RRDB source format: " + unit.path.string());
    const auto key = upscaler_key(unit);
    return ModelCache::system().pool_for(key.type()).get_or_prepare(
        key, [&](ModelPool::Preparation& preparation) -> std::shared_ptr<ModelBase> {
            // (the .pth reader takes no ModelSource, so the disk gate is taken here)
            auto gate_token = model_loader_gate().acquire();
            return produce_upscaler(preparation, unit, key);
        });
}

bool upscaler_is_warm(const std::string& name) {
    const auto unit = ready_unit_or_default(ModelKind::Upscaler, name);
    return unit && prepared_is_warm(upscaler_key(*unit));
}

UpscalerSlot upscaler_on(torch::Device device, const std::string& name) {
    if (!device.is_cuda()) throw std::invalid_argument("upscaler device copy requires CUDA");
    const auto master = model_of<RRDBNet>(prepared_from_plan(ModelSubkind::Upscaler, name));
    // An OWNING copy: the master's map node may be erased by an eviction the moment its lock is released.
    const DeviceCopy copy = device_copy(master, Gpus::instance().card(device.index()));
    return {copy.as<RRDBNet>(), copy.token(), copy.tenant()};
}

std::vector<StageResourcePlan> upscaler_resource_plans(
    const std::shared_ptr<ModelBase>& prepared, const Gpu& card,
    std::int64_t h, std::int64_t w, c10::ScalarType input_dtype, const UpscaleIo& requested,
    int max_tile_batch, int tile_override) {
    UpscaleIo io = requested;
    const int tile_pad = io.tile_pad;
    const auto model = std::dynamic_pointer_cast<Model<RRDBNet>>(prepared);
    const auto weights = model ? model->master() : nullptr;
    if (!weights) throw std::logic_error("RRDB planning requires its prepared host master");
    if (tile_pad < 0 || max_tile_batch < 1) throw std::invalid_argument("invalid RRDB stage geometry");
    for (const auto dimension : {h, w})
        if (dimension <= 0 || dimension > INT_MAX)
            throw std::invalid_argument("RRDB dimension outside native geometry range");
    const auto* first = weights->get("conv_first.weight");
    const auto* growth = weights->get("body.0.rdb1.conv1.weight");
    const auto first_sizes = first ? fb::weight_sizes(*first) : std::vector<std::int64_t>{};
    const auto growth_sizes = growth ? fb::weight_sizes(*growth) : std::vector<std::int64_t>{};
    if (first_sizes.size() != 4 || growth_sizes.size() != 4)
        throw std::logic_error("RRDB host master is missing architecture tensors");
    const auto f = first_sizes[0], g = growth_sizes[0];
    const int unshuffle = first_sizes[1] == 3 ? 1 : first_sizes[1] == 12 ? 2 : first_sizes[1] == 48 ? 4 : 0;
    if (!unshuffle) throw std::invalid_argument("unsupported RRDB input channel geometry");
    const int scale = 4 / unshuffle;
    settle_upscale_target(io, h, w, scale);   // (the run's rule: resized, and keyed so, only when it will be)
    // The alternatives: each tile candidate (the override, else untiled then tile_ladder's edges) with its
    // tile-batch halvings. Structure, from the request's sizes: each candidate is its own request (its tile,
    // its batch and its grid structure -- tiled; each axis one tile or many -- in its key, which the forward's
    // guards decide), planned at once (plan::plan_each): sizes whose ladders differ share every candidate
    // they have in common.
    std::vector<std::pair<int, int>> candidates;   // (tile, tile batch)
    std::vector<std::int64_t> structure;   // per candidate: tiled, single row/column, full row/column margin, tall, wide bits
    {
        std::vector<int> tiles;
        if (tile_override <= 0) {
            tiles.push_back(0);
            // (down to the tile halo and no further: a tile of side t computes (t + 2 pad)^2 pixels for t^2,
            // so below t = pad every smaller tile saves at most (3/2)^2 of memory in all while the work grows
            // from 9x without bound. The model's own halo, not a chosen number; a pad of 0 goes down to 1 px.)
            // (the shrinking fallback, tile_ladder: its smallest edge the first rung at or above the halo)
            for (const int tile : tile_ladder(std::max(h, w), std::max(tile_pad, 1))) tiles.push_back(tile);
        } else {
            tiles.push_back(tile_override);
        }
        for (const int tile : tiles) {
            const auto grid = rrdb_tile_grid(plan::Dim(h), plan::Dim(w), tile, tile_pad);
            const auto tile_count = (grid.y.tiles.count * grid.x.tiles.count).traced_value();
            const std::int64_t shape_of = (grid.tiled ? 1 : 0) + (grid.y.tiles.single ? 2 : 0) +
                                          (grid.x.tiles.single ? 4 : 0) + (grid.y.full_margin ? 8 : 0) +
                                          (grid.x.full_margin ? 16 : 0) + (grid.tall ? 32 : 0) +
                                          (grid.wide ? 64 : 0);
            for (int batch = static_cast<int>(std::min<std::int64_t>(max_tile_batch, tile_count));;
                 batch = std::max(1, batch / 2)) {
                candidates.emplace_back(tile, batch);
                structure.push_back(shape_of);
                if (!grid.tiled || batch == 1) break;
            }
        }
    }
    // The picture's sides are the template's symbols (their residue mod the unshuffle factor fixed: the
    // net pads to it); the rest are key counts.
    // (the batch limit and the override only choose the candidates: neither is in a candidate's key)
    // The net's module and its resident bytes, made once per call and only when some candidate is traced: the
    // candidates are planned at once (plan::plan_each), the first trace to ask makes it, the others wait for
    // it, and all read it after (as the SDXL VAE's, sdxl_resource_plan.cpp: the net's forward, realesrgan.cpp,
    // is convolutions over its parameters and writes no member).
    struct SharedShape {
        std::once_flag made;
        std::pair<RRDBNet, std::size_t> shape{RRDBNet{nullptr}, 0};
    };
    const auto shared = std::make_shared<SharedShape>();
    const auto model_shape = [shared, weights, scale, f, g]() -> const std::pair<RRDBNet, std::size_t>& {
        std::call_once(shared->made, [&] {
            // (the model's layout: constant work of the key's weights, never the trace or its pool)
            const plan::PlanTracePause untraced;
            const MetaAllocationTracePause unpooled;
            // (into locals: a throw leaves nothing half made for the candidate that asks next)
            RRDBNet shape_model{nullptr};
            std::size_t resident = 0;
            int blocks = 0;
            while (weights->get("body." + std::to_string(blocks) + ".rdb1.conv1.weight")) ++blocks;
            if (!blocks) throw std::logic_error("RRDB host master has no dense blocks");
            ShapeModuleConstructionScope construction;
            shape_model = RRDBNet(scale, 3, 3, static_cast<int>(f), blocks, static_cast<int>(g));
            for (auto& parameter : shape_model->named_parameters()) {
                const auto* source = weights->get(parameter.key());
                if (!source || fb::weight_sizes(*source) != fb::weight_sizes(parameter.value()))
                    throw std::logic_error("RRDB prepared shape mismatch: " + parameter.key());
                bind_inference_tensor(parameter.value(), fb::meta_like(*source));
            }
            shape_model->eval();
            for (const auto& name : weights->keys())
                resident = checked_resource_add(resident, aligned_device_tensor_bytes(fb::weight_bytes(*weights->get(name))));
            shared->shape = {shape_model, resident};
        });
        return shared->shape;
    };
    std::vector<plan::PlanRequest> requests;
    requests.reserve(candidates.size());
    for (std::size_t alternative = 0; alternative < candidates.size(); ++alternative) {
      const auto [tile, tile_batch] = candidates[alternative];
      const bool tiled = structure[alternative] & 1;   // (keyed: the grid's structure, never a guard in the trace)
      // (dims: these entries' order; the target's sides last, symbols of their own, when the picture is resized)
      ModelPlanShape sizes{{"height", h, unshuffle}, {"width", w, unshuffle},
                           {"dtype", static_cast<std::int64_t>(input_dtype)},
                           {"compute", static_cast<std::int64_t>(io.compute_dtype)},
                           {"input", static_cast<std::int64_t>(io.input)},
                           {"output", static_cast<std::int64_t>(io.output)}, {"tile_pad", tile_pad},
                           {"channels_last", io.channels_last}, {"tile", tile}, {"tile_batch", tile_batch},
                           {"grid", structure[alternative]}, {"resized", io.target.has_value()}};
      const auto target_at = sizes.size();
      if (io.target) {
          sizes.push_back({"target_height", io.target->first.value(), 1});
          sizes.push_back({"target_width", io.target->second.value(), 1});
      }
      requests.push_back(shared_model_request("upscale", "rrdb", prepared, card, sizes,
        [=, &card](std::size_t limit, std::span<const plan::Dim> dims, std::deque<StageResourcePlan>& traced) {
        torch::NoGradGuard no_grad;
        const auto& made = model_shape();
        auto shape_model = made.first;   // (the holder: one module, read by every candidate's forward)
        const auto resident = made.second;
        // The stage's picture as it arrives (a host picture: uint8 HWC; else [1,3,H,W] on the card).
        const auto options = at::TensorOptions().dtype(input_dtype).device(at::kMeta);
        const auto input = io.input == PictureEncoding::HostRgb ? fb::empty({dims[0], dims[1], 3}, options)
                                                                 : fb::empty({1, 3, dims[0], dims[1]}, options);
        UpscaleIo traced_io = io;
        if (io.target) traced_io.target = std::pair{dims[target_at], dims[target_at + 1]};
        std::vector<plan::PlanDraft> alternatives;
        {
            auto& plan = traced.emplace_back();
            plan.representation = "rrdb-fp16";
            plan.resident_weights_bytes = resident;
            plan.initial_h2d_bytes = weights->bytes();
            plan.tile_width = tiled ? tile : 0;
            plan.tile_height = tiled ? tile : 0;
            plan.tile_batch = tile_batch;
            plan.forward_count = 0;   // (the forward counts its own: fb::count_forwards)
            MetaAllocationTraceScope trace(512, true);
            MetaOperatorPlanningScope operators(card.cuda_index(), plan, limit);
            // The stage's whole device work: upscale_picture, the run's own body (its tile groups a repeat; its
            // forwards counted).
            RrdbnetTiledOptions tiling;
            tiling.tile_size = tile;
            tiling.tile_pad = tile_pad;
            tiling.tile_batch = tile_batch;
            tiling.channels_last = io.channels_last;
            auto output = upscale_picture(shape_model, input, at::kMeta, traced_io, tiling, std::nullopt);
            auto draft = fb::draft_of(plan);
            fb::finish_trace(draft, trace, {output});
            alternatives.push_back(std::move(draft));
        }
        return alternatives;
      }));
    }
    std::vector<StageResourcePlan> plans;
    for (auto& answer : plan::plan_each(requests))
        plans.insert(plans.end(), std::make_move_iterator(answer.begin()), std::make_move_iterator(answer.end()));
    return plans;
}

}  // namespace foxburrow
