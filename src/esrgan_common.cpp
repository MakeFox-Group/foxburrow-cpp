#include "foxburrow/failure.hpp"
#include "foxburrow/residency.hpp"
#include "foxburrow/esrgan_common.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/fp8_quant.hpp"
#include "foxburrow/weights.hpp"
#include <climits>

#include <spdlog/spdlog.h>


#include <algorithm>

namespace foxburrow {

EsrganTiledResult esrgan_tiled_upscale(torch::Device dev,
                                       Gpu* card,
                                       const UpscalerSlot& slot,
                                       RRDBNet& net,
                                       const torch::Tensor& img01,
                                       const std::unordered_set<TenantId>& keep,
                                       std::size_t budget,
                                       int tile_batch,
                                       int tile_pad,
                                       bool channels_last,
                                       int tile_size_override,
                                       TenancyPins* self_pin)
{
    EsrganTiledResult out;

    const auto plan = StageResourcePlanScope::current();
    if (dev.is_cuda() && !plan)
        throw std::logic_error("RRDB execution requires a committed stage plan");
    (void)keep;
    (void)budget;
    out.tile_size = plan ? plan->tile_width : tile_size_override;
    RrdbnetTiledOptions opts;
    opts.tile_size = out.tile_size;
    opts.tile_pad = tile_pad;
    opts.tile_batch = plan ? plan->tile_batch : std::max(1, tile_batch);
    opts.channels_last = channels_last;

    if (card && dev.is_cuda()) {
        out.img01 = ([&] {
            return rrdbnet_tiled_forward(net, img01, opts).clamp(0.0f, 1.0f);
        })();
    } else {
        out.img01 = rrdbnet_tiled_forward(net, img01, opts).clamp(0.0f, 1.0f);
    }

    bool nonfinite;
    if (dev.is_cuda()) {
        auto flag = torch::full({1}, INT_MAX, out.img01.options().dtype(torch::kInt32));
        fp8::nan_flag_first(out.img01, 0, flag);
        nonfinite = transfer_prepared_scalar<int>(flag) != INT_MAX;
    } else {
        nonfinite = !out.img01.isfinite().all().item<bool>();
    }
    if (nonfinite) {
        bool evicted = false;
        if (card && dev.is_cuda() && !slot.tenant.empty() &&
            card->has_residency()) {
            // Our own pin blocks the retire (forget() declines at pins > 0)
            // — drop it first. The tensors stay alive through slot.net's
            // shared_ptr; only the registry row and its slot are released.
            if (self_pin) *self_pin = TenancyPins{};
            evicted = card->retire_tenant(slot.tenant) > 0;
            if (!evicted)
                spdlog::warn("esrgan: retire_tenant('{}') evicted nothing "
                             "(still pinned or already gone) — the corrupt "
                             "copy may survive for the retry", slot.tenant);
        }
        throw JobFailure(ErrorReason::OutputNonFinite,
            std::string("esrgan: ") +
            "non-finite output" +
            std::string(" — corrupt resident weights suspected; ") +
            (evicted ? "copy evicted, retry will reload"
                     : "copy NOT evicted, retry may repeat"));
    }
    return out;
}

}  // namespace foxburrow
