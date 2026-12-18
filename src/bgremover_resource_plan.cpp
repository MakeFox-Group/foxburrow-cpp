#include "foxburrow/plan_access.hpp"
#include "foxburrow/plan_cache.hpp"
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

namespace foxburrow {
StageResourcePlan bgremover_resource_plan(const std::shared_ptr<ModelBase>& prepared, const Gpu& card) {
    const auto model = std::dynamic_pointer_cast<Model<LoadedBiRefNet>>(prepared);
    if (!model || !model->master()) throw std::logic_error("BiRefNet planning requires its prepared source");
    const auto source = model->master();
    // (both sides are key counts, never symbols: BiRefNet's forward reads sizes plainly, and its sources are
    // not under the S1 size check; they must be before a side is made a symbol)
    auto plans = shared_model_plans("bgremove", "birefnet", prepared, card, {{"height", 1024}, {"width", 1024}},
                                    [&](std::size_t limit, std::span<const plan::Dim>,
                                        std::deque<StageResourcePlan>& traced) {
        torch::NoGradGuard no_grad;
        // (the plan its operators' uses are recorded against lives in `traced`, and its draft is what is
        // returned: a template is compiled from it, and a draft made anew from a moved plan names no uses)
        auto& plan = traced.emplace_back();
        plan.representation = "birefnet-fp16";
        // (the model and its key: attached by shared_model_plans to this call's copy, never to the shared plan)
        BiRefNet metadata{nullptr};
        {
            // (the module and its weights' layout: constant work of the key's weights, never the trace or its
            // pool, as the other standalone models' builders have it)
            const plan::PlanTracePause untraced;
            {
                const MetaAllocationTracePause unpooled;
                ShapeModuleConstructionScope shapes;
                metadata = BiRefNet();
            }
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
        (void)nonfinite;
        auto draft = fb::draft_of(plan);
        fb::finish_trace(draft, trace, {output});
        return std::vector<plan::PlanDraft>{std::move(draft)};
    });
    return std::move(plans.front());
}
}
