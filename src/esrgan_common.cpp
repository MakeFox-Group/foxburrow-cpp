#include "foxburrow/residency.hpp"
#include "foxburrow/esrgan_common.hpp"
#include "foxburrow/gpu.hpp"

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

    const int in_h = static_cast<int>(img01.size(2));
    const int in_w = static_cast<int>(img01.size(3));
    const int eff_batch = std::max(1, tile_batch);

    // tile_size_override > 0 means the caller already resolved the tile (the upscale op
    // honours an explicit request param); otherwise size it from the caller's budget.
    out.tile_size = (tile_size_override > 0)
        ? tile_size_override
        : pick_rrdbnet_tile_size(net->scale_, in_h, in_w, eff_batch,
                                 budget, tile_pad, net->num_feat_,
                                 static_cast<int>(img01.size(0)),
                                 static_cast<int>(img01.size(1)));

    RrdbnetTiledOptions opts;
    opts.tile_size     = out.tile_size;
    opts.tile_pad      = tile_pad;
    opts.tile_batch    = eff_batch;
    opts.channels_last = channels_last;

    // Backstop: pick_rrdbnet_tile_size can fall back to a tile that still won't fit, so
    // guard the forward. The upscaler's own token joins `keep` so an OOM retry can never
    // evict the weights this forward is running on.
    std::unordered_set<TenantId> keep_all = keep;
    if (slot.registry_token != kNoTenant)
        keep_all.insert(slot.registry_token);

    if (card && dev.is_cuda()) {
        out.img01 = ([&] {
            return rrdbnet_tiled_forward(net, img01, opts).clamp(0.0f, 1.0f);
        })();
    } else {
        out.img01 = rrdbnet_tiled_forward(net, img01, opts).clamp(0.0f, 1.0f);
    }

    // OUTPUT SANITY — the self-heal bgremove got after the torn-slab
    // incident, applied to the other victim. A torn or clobbered resident
    // RRDBNet does not throw: it ships a structurally damaged upscale at
    // HTTP 200, and in the enhance DAG (no base denoise — this forward IS
    // the enhance) the 0.33 hires polish cannot repair it. Non-finite
    // values survive the clamp (clamp propagates NaN), and a flat output
    // from a textured input is the torn-weights signature. On either,
    // retire the resident copy so the retry reloads from the host master.
    const bool nonfinite = !out.img01.isfinite().all().item<bool>();
    bool flat = false;
    if (!nonfinite) {
        const double in_sd  = img01.std().item<double>();
        const double out_sd = out.img01.std().item<double>();
        flat = in_sd > 0.05 && out_sd < 0.01;
    }
    if (nonfinite || flat) {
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
        throw std::runtime_error(
            std::string("esrgan: ") +
            (nonfinite ? "non-finite output" : "flat output from textured input") +
            std::string(" — corrupt resident weights suspected; ") +
            (evicted ? "copy evicted, retry will reload"
                     : "copy NOT evicted, retry may repeat"));
    }
    return out;
}

}  // namespace foxburrow
