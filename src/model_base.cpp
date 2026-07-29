#include "foxburrow/model_base.hpp"

#include "foxburrow/gpu.hpp"

namespace foxburrow {

// Out-of-line so model_base.hpp stays independent of gpu.hpp. See the
// declaration there for why this is the physical ordinal and not a lane.
int model_card_index(const Gpu& g) noexcept { return g.cuda_index(); }

}  // namespace foxburrow
