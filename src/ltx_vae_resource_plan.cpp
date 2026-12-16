#include "foxburrow/ltx_vae.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/model_source.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/weights.hpp"
#include <spdlog/spdlog.h>

namespace foxburrow {
std::vector<plan::PlanDraft> ltx_vae_plan_drafts(const ModelSource& source, const Gpu& card,
    const torch::Tensor& input, c10::ScalarType dtype, bool encode, bool base_guide,
    int64_t out_height, int64_t out_width, std::deque<StageResourcePlan>& traced) {
    // (exact traces: the job's sizes; LTX's VAE is not on Dims yet)
    const auto shape = fb::weight_sizes(input);
    if (!source || input.dim() != 5 || shape[0] <= 0 || shape[1] <= 0 || shape[3] <= 0 || shape[4] <= 0 ||
        shape[2] != (encode ? 3 : LtxVideoVAEImpl::kLatentChannels) || input.scalar_type() != dtype)
        throw std::invalid_argument("invalid LTX VAE input declaration");
    // (its one caller, ltx_resource_plans, keys it in the plan cache)
    const auto workspace = fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index());
    torch::NoGradGuard no_grad;
    const auto weights = ltx_vae_host_weights(source, dtype);
    LtxVideoVAE model{nullptr};
    { ShapeModuleConstructionScope shapes; model = LtxVideoVAE(); }
    std::size_t resident = 0;
    {
        MetaAllocationTraceScope trace(512);
        const auto loaded = restore_module_from_host(*model, weights, torch::kMeta, dtype);
        TORCH_CHECK(loaded.missing.empty() && loaded.shape_mismatches.empty(),
                    "LTX VAE prepared storage does not match its module");
        resident = trace.live_bytes();
    }
    // Retained stage inputs are external to the new execution's reuse pool.
    const auto metadata_input = torch::empty_strided(shape, fb::weight_strides(input),
        input.options().device(torch::kMeta));
    std::vector<plan::PlanDraft> drafts;
    std::vector<int> tiles{0}, temporal_tiles{0};
    if (!encode) {
        for (auto tile = std::max(shape[3], shape[4]) / 2; tile > 0; tile /= 2)
            if (tile + 2 * ltx_vae_spatial_halo() < std::max(shape[3], shape[4]))
                tiles.push_back(static_cast<int>(tile));
        // The last stage in windows of its own frames (LtxVideoVAEImpl::decode),
        // from as many kept per window as the halo costs twice over, down to
        // as few as the halo itself.
        const auto output_frames = (shape[1] - 1) * LtxVideoVAEImpl::kTemporalScale + 1;
        for (auto kept = 4 * ltx_vae_tail_halo(); kept >= ltx_vae_tail_halo(); kept /= 2)
            if (kept + 2 * ltx_vae_tail_halo() < output_frames)
                temporal_tiles.push_back(static_cast<int>(kept));
    }
    for (const auto temporal_tile : temporal_tiles) for (const auto tile : tiles) {
        auto& plan = traced.emplace_back();
        plan.representation = encode ? "ltx-vae-encode" : "ltx-vae-decode";
        plan.resident_weights_bytes = resident;
        plan.initial_h2d_bytes = resident;
        plan.tile_width = tile; plan.tile_height = tile; plan.tile_frames = temporal_tile;
        MetaOperatorPlanningScope operators(card.cuda_index(), plan, workspace);
        MetaAllocationTraceScope trace(512, true);
        torch::Tensor output;
        if (encode) {
            output = ltx_encode_guide(*model, metadata_input, base_guide);
        } else {
            auto pixels = (tile || temporal_tile)
                ? model->decode_tiled(metadata_input, tile, temporal_tile)
                : model->decode(metadata_input);
            output = ltx_crop_frames(pixels.squeeze(0), out_height, out_width).contiguous();
            // The trace already executes every tile, so forward_count remains
            // one; multiplying it again would double-charge tiled compute.
        }
        const auto flag = torch::empty({1}, output.options().dtype(torch::kInt32));
        auto draft = fb::draft_of(plan);
        fb::finish_trace(draft, trace, {output},
                         plan::Dim(static_cast<std::int64_t>(aligned_device_tensor_bytes(input.storage().nbytes()))));
        spdlog::info("[ltx-vae-plan] cuda={} encode={} frames={} height={} width={} tile={}x{} weights_mib={:.1f} workspace_mib={:.1f} peak_mib={:.1f} output_mib={:.1f} library_mib={:.1f}",
            card.cuda_index(), encode, shape[1], shape[3], shape[4], tile, temporal_tile,
            resident / 1048576.0, draft.plan.workspace_bytes() / 1048576.0,
            trace.peak_bytes() / 1048576.0, draft.plan.output_bytes / 1048576.0,
            draft.plan.library_workspace_bytes / 1048576.0);
        drafts.push_back(std::move(draft));
    }
    return drafts;
}
}
