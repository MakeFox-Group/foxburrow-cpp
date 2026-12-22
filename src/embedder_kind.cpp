#include "foxburrow/plan_cache.hpp"
#include "foxburrow/embedder_kind.hpp"

#include "foxburrow/dtype.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/model_loader.hpp"
#include "foxburrow/model_registry.hpp"
#include "foxburrow/model_source.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/weights.hpp"

#include <spdlog/spdlog.h>

namespace foxburrow {

// THE VISION-EMBEDDER KIND (plan 9.1): the Gemma 4 vision tower from one Ready unit, its bf16 master made in
// preparation with the encoder identity the encodings carry (its facts), every device copy built and poured by
// the one loader (model_loader.hpp).

namespace {

gemma4::Gemma4VisionTower shape_tower() {
    ShapeModuleConstructionScope construction;
    return gemma4::Gemma4VisionTower();
}

struct EmbedderFacts { std::string identity; };

ContentKey embedder_key(const ModelEntry& unit) { return unit_key(unit, ModelSubkind::Gemma4Vision, c10::kBFloat16); }

std::shared_ptr<ModelBase> produce_embedder(const ModelEntry& unit, const ContentKey& key) {
    const ModelSource source(content_identity(unit));
    SafetensorsFile::TensorPreparations transforms;
    for (const auto& name : source.keys())
        if (c10::isFloatingType(safetensors_dtype_to_torch(source.get(name)->dtype)))
            transforms.emplace_back(name, c10::kBFloat16);
    auto source_owner = source.prepare(key.ref, transforms);
    const auto file = source.read();
    const auto shape = shape_tower();
    auto weights = std::make_shared<Weights>(master_from_module(*file, *shape, unit.name, c10::kBFloat16,
        [](const std::string&, const torch::Tensor&) { return c10::kBFloat16; }, /*buffers=*/false));
    // The identity the encodings carry: the same digest the LLM card makes from its checkpoint's tower.
    EmbedderFacts facts{gemma4::vision_encoder_identity([&](const std::string& name) {
        const auto* tensor = weights->get(name);
        if (!tensor) throw std::runtime_error("vision tower tensor missing: " + name);
        return *tensor;
    })};
    spdlog::info("embedder: '{}' prepared, encoder identity {}", unit.name, facts.identity);
    LoadRecipe<gemma4::Gemma4VisionTower> recipe;
    recipe.build = [](gemma4::Gemma4VisionTower& tower, const LoadContext&) { tower = shape_tower(); };
    recipe.finish = [](gemma4::Gemma4VisionTower& tower, const LoadContext&) { tower->eval(); };
    auto model = std::make_shared<Model<gemma4::Gemma4VisionTower>>(key,
        LoadSpec{.subkind = ModelSubkind::Gemma4Vision, .label = unit.name, .dtype = c10::kBFloat16,
                 .load_stage = StageKind::LOAD_EMBED},
        std::move(recipe), std::move(facts));
    model->set_master(std::move(weights));
    return model;
}

}  // namespace

const std::string& embedder_identity(const std::shared_ptr<ModelBase>& prepared) {
    return facts_of<EmbedderFacts>(prepared).identity;
}

StageResourcePlan embedder_resource_plan(const std::shared_ptr<ModelBase>& prepared, const Gpu& card,
                                         std::int64_t patches_high, std::int64_t patches_wide,
                                         const std::vector<torch::Tensor>& inputs) {
    gemma4::VisionInput job;
    job.patches = inputs.at(0);
    job.positions = inputs.at(1);
    job.rope_cos = inputs.at(2);
    job.rope_sin = inputs.at(3);
    try {
        gemma4::check_vision_grid(patches_high, patches_wide);
    } catch (const std::invalid_argument& e) {   // (a planning invariant, never the picture's fault)
        throw std::logic_error(std::string("embed planning: ") + e.what());
    }
    const auto source = model_of<gemma4::Gemma4VisionTower>(prepared)->master();
    if (!source) throw std::logic_error("embed planning requires the prepared vision tower");
    // The patch grid's sides are the template's symbols (whole 3x3 blocks: their residue mod 3 is 0).
    auto plans = shared_model_plans("embed", "gemma4_vision", prepared, card,
        {{"patches_high", patches_high, gemma4::kVisionPool}, {"patches_wide", patches_wide, gemma4::kVisionPool}},
        [&](std::size_t limit, std::span<const plan::Dim> sizes, std::deque<StageResourcePlan>& traced) {
            torch::NoGradGuard no_grad;
            auto& plan = traced.emplace_back();
            plan.representation = "gemma4-vision-bf16";
            gemma4::Gemma4VisionTower tower{nullptr};
            {
                // (the tower and its layout: constant work of the key's weights, never the trace or its pool)
                const plan::PlanTracePause untraced;
                {
                    const MetaAllocationTracePause unpooled;
                    tower = shape_tower();
                }
                LoadStats loaded;
                const auto weights = measure_meta_load(
                    [&] { loaded = restore_module_from_host(*tower, *source, torch::kMeta, c10::kBFloat16); });
                if (!loaded.missing.empty() || !loaded.shape_mismatches.empty())
                    throw std::logic_error("vision tower prepared source does not match its module");
                plan.resident_weights_bytes = weights.live;
                plan.transient_load_bytes = weights.transient();
            }
            plan.initial_h2d_bytes = source->bytes();
            return std::vector<plan::PlanDraft>{
                gemma4::plan_vision_encode(plan, tower->weights(), card.cuda_index(), sizes[0], sizes[1], limit, job)};
        });
    return std::move(plans.front());
}

std::shared_ptr<ModelBase> prepare_embedder(const std::string& name) {
    require_preparation_thread("vision tower");
    const auto unit = ready_unit_named(ModelKind::VisionEmbedder, name, "vision encoder");
    const auto key = embedder_key(unit);
    return ModelCache::system().pool_for(key.type()).get_or_produce(
        key, [&]() -> std::shared_ptr<ModelBase> { return produce_embedder(unit, key); });
}

bool embedder_is_warm(const std::string& name) {
    const auto unit = ready_unit_or_default(ModelKind::VisionEmbedder, name);
    return unit && prepared_is_warm(embedder_key(*unit));
}

gemma4::Gemma4VisionTower embedder_on(torch::Device device, const std::string& name) {
    if (!device.is_cuda()) throw std::invalid_argument("vision tower device copy requires CUDA");
    const auto master = model_of<gemma4::Gemma4VisionTower>(prepared_from_plan(ModelSubkind::Gemma4Vision, name));
    return device_copy(master, Gpus::instance().card(device.index())).as<gemma4::Gemma4VisionTower>();
}

}  // namespace foxburrow
