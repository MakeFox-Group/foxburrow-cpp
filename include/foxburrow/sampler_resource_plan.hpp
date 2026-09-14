#pragma once

#include "foxburrow/sampler.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace foxburrow {
enum class SamplerConvention { Diffusion, FlowEulerAncestral, FlowErSde };
struct SamplerDenoisePoint {
    double sigma = 0;
    std::size_t retained_bytes = 0;
};
struct SamplerResourcePlan {
    // Includes the initial latent and returned output. Existing input credit
    // is deducted by the caller only when that allocation is actually retained.
    std::size_t peak_bytes = 0;
    std::size_t input_bytes = 0;
    std::size_t output_bytes = 0;
    std::size_t allocations = 0;
    std::size_t allocated_bytes = 0;
    std::vector<SamplerDenoisePoint> denoise;
};
SamplerResourcePlan prepare_sampler_resources(Sampler sampler,
    SamplerConvention convention, const std::vector<std::int64_t>& shape,
    c10::ScalarType dtype, const at::Tensor& cpu_sigmas,
    double eta = 1.0, double s_noise = 1.0, double s_churn = 0.0,
    double s_tmin = 0.0, double s_tmax = std::numeric_limits<double>::infinity(),
    int er_max_stage = 3);
}
