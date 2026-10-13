#include "foxburrow/ltx_vae.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/model_source.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/weights.hpp"
#include <ATen/Context.h>
#include <map>
#include <mutex>
#include <sstream>
#include <spdlog/spdlog.h>

namespace foxburrow {
std::vector<StageResourcePlan> ltx_vae_resource_plans(const ModelSource& source,
    const Gpu& card, const std::vector<ContentKey>& components,
    const torch::Tensor& input, c10::ScalarType dtype, bool encode, bool base_guide,
    int64_t out_height, int64_t out_width) {
    const auto shape = input.sizes();
    if (!source || input.dim() != 5 || shape[0] <= 0 || shape[1] <= 0 || shape[3] <= 0 || shape[4] <= 0 ||
        shape[2] != (encode ? 3 : LtxVideoVAEImpl::kLatentChannels) || input.scalar_type() != dtype)
        throw std::invalid_argument("invalid LTX VAE input declaration");
    const auto workspace = fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index());
    std::ostringstream key;
    key << source.content_tag() << ':' << static_cast<int>(dtype) << ':' << encode << base_guide << ':'
        << out_height << 'x' << out_width << ':' << workspace << ':' <<
        at::globalContext().deterministicCuDNN() << ':' << at::globalContext().allowTF32CuDNN();
    for (const auto value : shape) key << ':' << value;
    for (const auto value : input.strides()) key << '/' << value;
    struct Cached { std::string key; std::vector<StageResourcePlan> plans; };
    static std::mutex mutex;
    static std::map<int, Cached> cache;
    {
        std::lock_guard lock(mutex);
        const auto found = cache.find(card.cuda_index());
        if (found != cache.end() && found->second.key == key.str()) {
            auto plans = found->second.plans;
            for (auto& plan : plans) plan.retained_components = components;
            return plans;
        }
    }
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
    const auto metadata_input = torch::empty_strided(input.sizes(), input.strides(),
        input.options().device(torch::kMeta));
    std::vector<StageResourcePlan> plans;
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
        StageResourcePlan plan;
        plan.representation = encode ? "ltx-vae-encode" : "ltx-vae-decode";
        plan.retained_components = components;
        plan.resident_weights_bytes = resident;
        plan.initial_h2d_bytes = resident;
        plan.retained_input_bytes = aligned_device_tensor_bytes(input.storage().nbytes());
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
        plan.output_bytes = aligned_device_tensor_bytes(output.storage().nbytes());
        plan.workspace_reuse_bytes = trace.graph_pool_bytes();
        const auto named = checked_resource_add(plan.output_bytes, plan.library_workspace_bytes);
        plan.activation_bytes = trace.peak_bytes() > named ? trace.peak_bytes() - named : 0;
        plan.complete = true;
        spdlog::info("[ltx-vae-plan] cuda={} encode={} frames={} height={} width={} tile={}x{} weights_mib={:.1f} workspace_mib={:.1f} peak_mib={:.1f} output_mib={:.1f} library_mib={:.1f}",
            card.cuda_index(), encode, shape[1], shape[3], shape[4], tile, temporal_tile,
            resident / 1048576.0, plan.workspace_bytes() / 1048576.0,
            trace.peak_bytes() / 1048576.0, plan.output_bytes / 1048576.0,
            plan.library_workspace_bytes / 1048576.0);
        plans.push_back(std::move(plan));
    }
    Cached stored{key.str(), plans}, retired;
    for (auto& plan : stored.plans) plan.retained_components.clear();
    {
        std::lock_guard lock(mutex);
        auto& entry = cache[card.cuda_index()]; retired = std::move(entry); entry = std::move(stored);
    }
    return plans;
}
}
