#include "foxburrow/bgremover_cache.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/model_base.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/weights.hpp"
#include "foxburrow/stage_resource_plan.hpp"
#include <ATen/Context.h>
#include <map>
#include <mutex>

namespace foxburrow {
StageResourcePlan bgremover_resource_plan(const std::shared_ptr<ModelBase>& prepared, const Gpu& card) {
    const auto model = std::dynamic_pointer_cast<Model<LoadedBiRefNet>>(prepared);
    if (!model || !model->master()) throw std::logic_error("BiRefNet planning requires its prepared source");
    const auto source = model->master();
    const auto limit = fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index());
    const auto cache_key = prepared->key().hash.digest.hex() + ":" + std::to_string(limit) + ":" +
        std::to_string(at::globalContext().deterministicCuDNN()) + ":" + std::to_string(at::globalContext().allowTF32CuDNN());
    struct Cached { std::string key; StageResourcePlan plan; };
    static std::mutex cache_mutex;
    static std::map<int, Cached> cache;
    {
        std::lock_guard lock(cache_mutex);
        const auto found = cache.find(card.cuda_index());
        if (found != cache.end() && found->second.key == cache_key) {
            auto result = found->second.plan;
            result.prepared_models = {prepared}; result.retained_components = {prepared->key()};
            return result;
        }
    }
    torch::NoGradGuard no_grad;
    StageResourcePlan plan;
    plan.representation = "birefnet-fp16";
    plan.prepared_models = {prepared}; plan.retained_components = {prepared->key()};
    BiRefNet metadata{nullptr};
    { ShapeModuleConstructionScope shapes; metadata = BiRefNet(); }
    {
        MetaAllocationTraceScope weights(512);
        const auto loaded = restore_module_from_host(*metadata, *source, torch::kMeta, c10::kHalf);
        TORCH_CHECK(loaded.missing.empty() && loaded.shape_mismatches.empty(),
                    "BiRefNet prepared source does not match its module");
        plan.resident_weights_bytes = weights.live_bytes();
    }
    metadata->eval();
    plan.initial_h2d_bytes = source->bytes();

    // The prepared image is a retained stage input. Replay the actual forward
    // expressions and their storage aliases: decoder feature locals survive
    // several levels, while deformable branches retain all sampled patches.
    const auto input = torch::empty({1, 3, 1024, 1024},
        torch::TensorOptions().device(torch::kMeta).dtype(torch::kHalf));
    MetaOperatorPlanningScope operators(card.cuda_index(), plan, limit);
    MetaAllocationTraceScope trace(512, true);
    const auto outputs = metadata->forward(input);
    const auto output = outputs.back().squeeze(0).squeeze(0);
    const auto nonfinite = torch::empty({1}, output.options().dtype(torch::kInt32));
    plan.output_bytes = aligned_device_tensor_bytes(output.storage().nbytes());
    plan.workspace_reuse_bytes = trace.graph_pool_bytes();
    const auto named = checked_resource_add(plan.output_bytes, plan.library_workspace_bytes);
    plan.activation_bytes = trace.peak_bytes() > named ? trace.peak_bytes() - named : 0;
    plan.complete = true;
    Cached stored{cache_key, plan}, retired;
    stored.plan.prepared_models.clear();
    {
        std::lock_guard lock(cache_mutex);
        auto& entry = cache[card.cuda_index()];
        retired = std::move(entry); entry = std::move(stored);
    }
    return plan;
}
}
