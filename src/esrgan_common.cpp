#include "foxburrow/esrgan_common.hpp"

#include "foxburrow/oom_recovery.hpp"

#include <algorithm>

namespace foxburrow {

EsrganTiledResult esrgan_tiled_upscale(torch::Device dev,
                                       Gpu* card,
                                       const UpscalerSlot& slot,
                                       RRDBNet& net,
                                       const torch::Tensor& img01,
                                       const std::unordered_set<ledger::Token>& keep,
                                       std::size_t budget,
                                       int tile_batch,
                                       int tile_pad,
                                       bool channels_last,
                                       int tile_size_override)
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
    std::unordered_set<ledger::Token> keep_all = keep;
    if (slot.registry_token != ledger::kInvalidToken)
        keep_all.insert(slot.registry_token);

    if (card && dev.is_cuda()) {
        out.img01 = with_oom_recovery(dev, *card, keep_all, [&] {
            return rrdbnet_tiled_forward(net, img01, opts).clamp(0.0f, 1.0f);
        });
    } else {
        out.img01 = rrdbnet_tiled_forward(net, img01, opts).clamp(0.0f, 1.0f);
    }
    return out;
}

}  // namespace foxburrow
