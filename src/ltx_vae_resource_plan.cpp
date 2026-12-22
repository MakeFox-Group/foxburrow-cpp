#include "foxburrow/failure_throw.hpp"
#include "foxburrow/ltx_vae.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/model_source.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/weights.hpp"
#include "foxburrow/tile_starts.hpp"
#include <spdlog/spdlog.h>

namespace foxburrow {

LtxVaeShape ltx_vae_shape(const ModelSource& source, c10::ScalarType dtype) {
    if (!source) throw std::invalid_argument("LTX VAE planning has no prepared source");
    torch::NoGradGuard no_grad;
    const auto weights = ltx_vae_host_weights(source, dtype);
    LtxVaeShape shape;
    { ShapeModuleConstructionScope shapes; shape.model = LtxVideoVAE(); }
    LoadStats loaded;
    const auto measured = measure_meta_load(
        [&] { loaded = restore_module_from_host(*shape.model, weights, torch::kMeta, dtype); });
    FB_CHECK_REASON(loaded.missing.empty() && loaded.shape_mismatches.empty(), ::foxburrow::ErrorReason::ModelUnusable,
                    "LTX VAE prepared storage does not match its module");
    shape.resident = measured.live;
    shape.transient = measured.transient();
    return shape;
}

std::vector<LtxVaeTiling> ltx_vae_tilings(const torch::Tensor& latent) {
    const auto shape = fb::weight_sizes(latent);   // (the job's tensor, outside any trace)
    if (shape.size() != 5) throw std::invalid_argument("LTX VAE tilings need a [1, T, 128, h, w] latent");
    std::vector<int> tiles{0}, temporal_tiles{0};
    for (const int tile : tile_ladder(std::max(shape[3], shape[4]), 1))
        if (tile + 2 * ltx_vae_spatial_halo() < std::max(shape[3], shape[4])) tiles.push_back(tile);
    // The last stage in windows of its own frames (LtxVideoVAEImpl::decode), from as many kept per window as
    // the halo costs twice over, down to as few as the halo itself.
    const auto output_frames = (shape[1] - 1) * LtxVideoVAEImpl::kTemporalScale + 1;
    for (auto kept = 4 * ltx_vae_tail_halo(); kept >= ltx_vae_tail_halo(); kept /= 2)
        if (kept + 2 * ltx_vae_tail_halo() < output_frames)
            temporal_tiles.push_back(static_cast<int>(kept));
    std::vector<LtxVaeTiling> out;
    for (const auto frames : temporal_tiles) for (const auto tile : tiles) out.push_back({tile, frames});
    return out;
}

plan::PlanDraft ltx_vae_plan_draft(const LtxVaeShape& shape, const Gpu& card, const torch::Tensor& input,
    bool encode, bool base_guide, const plan::Dim& out_height, const plan::Dim& out_width,
    LtxVaeTiling tiling, StageResourcePlan& plan) {
    torch::NoGradGuard no_grad;
    const auto workspace = fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index());
    plan.representation = encode ? "ltx-vae-encode" : "ltx-vae-decode";
    plan.resident_weights_bytes = shape.resident;
    plan.initial_h2d_bytes = shape.resident;
    plan.transient_load_bytes = shape.transient;
    plan.tile_width = tiling.tile; plan.tile_height = tiling.tile; plan.tile_frames = tiling.frames;
    MetaOperatorPlanningScope operators(card.cuda_index(), plan, workspace);
    MetaAllocationTraceScope trace(512, true);
    auto& model = *shape.model.ptr();   // (the module is shared: its planning forward is not const)
    torch::Tensor output;
    if (encode) {
        output = ltx_encode_guide(model, input, base_guide);
    } else {
        auto pixels = (tiling.tile || tiling.frames)
            ? model.decode_tiled(input, tiling.tile, tiling.frames)
            : model.decode(input);
        output = ltx_crop_frames(pixels.squeeze(0), out_height, out_width).contiguous();
        // forward_count stays one: the tiles' compute is the trace's own (a recording trace runs every tile;
        // an exact plan counts the repeating ones, plan_repeat), so multiplying would double-charge it.
    }
    const auto flag = torch::empty({1}, output.options().dtype(torch::kInt32));   // (the stage's finite check)
    (void)flag;
    auto draft = fb::draft_of(plan);
    fb::finish_trace(draft, trace, {output});
    spdlog::info("[ltx-vae-plan] cuda={} encode={} input={} tile={}x{} weights_mib={:.1f} workspace_mib={:.1f} "
                 "peak_mib={:.1f} output_mib={:.1f} library_mib={:.1f}",
                 card.cuda_index(), encode, fb::sizes_text(input), tiling.tile, tiling.frames,
                 shape.resident / 1048576.0, draft.plan.workspace_bytes() / 1048576.0,
                 trace.peak_bytes() / 1048576.0, draft.plan.output_bytes / 1048576.0,
                 draft.plan.library_workspace_bytes / 1048576.0);
    return draft;
}

}  // namespace foxburrow
