#include "foxburrow/vae_tile_selector.hpp"
#include "foxburrow/stage_resource_plan.hpp"

#include <stdexcept>

namespace foxburrow {
VAETileChoice selected_vae_tiles() {
    const auto plan = StageResourcePlanScope::current();
    if (!plan || !plan->complete)
        throw std::logic_error("VAE execution has no complete committed resource plan");
    if (plan->tile_width != plan->tile_height)
        throw std::logic_error("VAE tile implementation requires a square latent tile");
    if (plan->tile_batch <= 0 || plan->tile_width < 0)
        throw std::logic_error("VAE committed invalid tile geometry");
    return {plan->tile_width, plan->tile_batch};
}
}
