#include "foxburrow/sampler_resource_plan.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/size_class.hpp"
#include <ATen/CPUGeneratorImpl.h>
#include <stdexcept>

namespace foxburrow {
SamplerResourcePlan prepare_sampler_resources(Sampler sampler,
    SamplerConvention convention, const std::vector<std::int64_t>& shape,
    c10::ScalarType dtype, const at::Tensor& cpu_sigmas,
    double eta, double s_noise, double s_churn, double s_tmin, double s_tmax,
    int er_max_stage) {
    if (!cpu_sigmas.device().is_cpu() || cpu_sigmas.dim() != 1 || cpu_sigmas.numel() < 2)
        throw std::invalid_argument("sampler planning requires a prepared CPU sigma trajectory");
    torch::NoGradGuard no_grad;
    MetaAllocationTraceScope trace(512);
    const auto input = at::empty(shape, at::TensorOptions().device(at::kMeta).dtype(dtype));
    SamplerResourcePlan result;
    result.input_bytes = aligned_device_tensor_bytes(input.nbytes());
    auto generator = at::detail::createCPUGenerator(0);
    const DenoiseFn denoise = [&](const at::Tensor& value, double sigma) {
        result.denoise.push_back({sigma, trace.live_bytes()});
        return at::empty_like(value);
    };
    at::Tensor output;
    if (convention == SamplerConvention::FlowErSde)
        output = sample_er_sde_rf(input, cpu_sigmas, denoise, &generator, s_noise, er_max_stage);
    else if (convention == SamplerConvention::FlowEulerAncestral)
        output = sample_euler_ancestral_rf(input, cpu_sigmas, denoise, &generator, eta, s_noise);
    else
        output = sample(sampler, input, cpu_sigmas, denoise, &generator,
                        eta, s_noise, s_churn, s_tmin, s_tmax);
    result.output_bytes = aligned_device_tensor_bytes(output.nbytes());
    result.peak_bytes = trace.peak_bytes();
    result.allocations = trace.allocation_count();
    result.allocated_bytes = trace.allocated_bytes();
    return result;
}
}
