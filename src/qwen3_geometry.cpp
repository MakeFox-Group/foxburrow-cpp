#include "foxburrow/qwen3_geometry.hpp"

#include <stdexcept>

namespace foxburrow {
Qwen3Geometry diffusion_qwen3_geometry(ModelFamily family) {
    Qwen3Geometry geometry;
    if (family == ModelFamily::Flux2) {
        geometry.hidden = 4096;
        geometry.intermediate = 12288;
    } else if (family == ModelFamily::Anima) {
        geometry.hidden = 1024;
        geometry.intermediate = 3072;
        geometry.layers = 28;
        geometry.heads = 16;
    } else if (family != ModelFamily::ZImage) {
        throw std::invalid_argument("unsupported diffusion text family");
    }
    return geometry;
}

}  // namespace foxburrow
