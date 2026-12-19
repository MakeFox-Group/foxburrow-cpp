#include "foxburrow/bgremover_cache.hpp"

#include "foxburrow/dtype.hpp"
#include "foxburrow/model_loader.hpp"
#include "foxburrow/model_registry.hpp"
#include "foxburrow/model_source.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/shape_module_construction.hpp"

#include <spdlog/spdlog.h>

namespace foxburrow {

// THE BACKGROUND-REMOVER KIND (plan 9.1): BiRefNet from one Ready unit, its fp16 master made in preparation and
// every device copy built and poured from it by the one loader (model_loader.hpp). The fixed architecture and
// preprocessing consume only the unit's model.safetensors: its registered content names the master.

namespace {

BiRefNet shape_birefnet() {
    ShapeModuleConstructionScope construction;
    return BiRefNet();
}

ContentKey bgremover_key(const ModelEntry& unit) { return unit_key(unit, ModelSubkind::Bgremover, c10::kHalf); }

std::shared_ptr<ModelBase> produce_bgremover(const ModelEntry& unit, const ContentKey& key) {
    const ModelSource source(content_identity(unit));
    SafetensorsFile::TensorPreparations transforms;
    for (const auto& name : source.keys())
        if (c10::isFloatingType(safetensors_dtype_to_torch(source.get(name)->dtype)))
            transforms.emplace_back(name, c10::kHalf);
    auto source_owner = source.prepare(key.ref, transforms);
    const auto file = source.read();
    const auto shape = shape_birefnet();
    auto weights = std::make_shared<Weights>(master_from_module(*file, *shape, unit.name, c10::kHalf,
        [](const std::string&, const torch::Tensor& like) {
            return like.is_floating_point() ? c10::kHalf : like.scalar_type();
        }, /*buffers=*/true));
    LoadRecipe<BiRefNet> recipe;
    recipe.build = [](BiRefNet& model, const LoadContext&) { model = shape_birefnet(); };
    recipe.finish = [](BiRefNet& model, const LoadContext&) { model->eval(); };
    auto model = std::make_shared<Model<BiRefNet>>(key,
        LoadSpec{.subkind = ModelSubkind::Bgremover, .label = unit.name, .dtype = c10::kHalf,
                 .load_stage = StageKind::LOAD_BGREMOVE},
        std::move(recipe));
    model->set_master(std::move(weights));
    return model;
}

}  // namespace

std::shared_ptr<ModelBase> prepare_bgremover(const std::string& name) {
    require_preparation_thread("background-remover");
    const auto unit = ready_unit_named(ModelKind::BgRemover, name, "background remover");
    const auto key = bgremover_key(unit);
    // Filled in the producer, so the pool charges the master's bytes at insert. The read is gated through
    // ModelSource::read; the pool's single flight runs it once per key.
    return ModelCache::system().pool_for(key.type()).get_or_produce(
        key, [&]() -> std::shared_ptr<ModelBase> { return produce_bgremover(unit, key); });
}

bool bgremover_is_warm(const std::string& name) {
    const auto unit = ready_unit_or_default(ModelKind::BgRemover, name);
    return unit && prepared_is_warm(bgremover_key(*unit));
}

BiRefNet bgremover_on(torch::Device device, const std::string& name) {
    if (!device.is_cuda()) throw std::invalid_argument("BiRefNet device copy requires CUDA");
    const auto master = model_of<BiRefNet>(prepared_from_plan(ModelSubkind::Bgremover, name));
    return device_copy(master, Gpus::instance().card(device.index())).as<BiRefNet>();
}

}  // namespace foxburrow
