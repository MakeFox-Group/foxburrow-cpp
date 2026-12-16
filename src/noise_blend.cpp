#include "foxburrow/noise_blend.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/reduction_plan.hpp"

#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/CPUGeneratorImpl.h>

#include <algorithm>
#include <mutex>

namespace foxburrow {

at::Generator make_job_generator(c10::Device device, uint64_t seed) {
    auto gen = device.is_cuda() ? at::cuda::detail::createCUDAGenerator(device.index())
                                : at::detail::createCPUGenerator(seed);
    {
        std::lock_guard<std::mutex> lock(gen.mutex());
        gen.set_current_seed(seed);
    }
    return gen;
}

// Verbatim port of forge/modules/rng.py::slerp. The colinear-fallback
// branch (`low*val + high*(1-val)`) is asymmetric to the slerp formula —
// that's how upstream wrote it; we replicate exactly. In practice the
// fallback only fires for near-aligned vectors which independent random
// gaussians never produce.
torch::Tensor slerp_noise(float val,
                          const torch::Tensor& low,
                          const torch::Tensor& high)
{
    auto low_norm  = low  / reduce_fp32(low, 2, Fp32Reduction::NormTwo, true)
                                .clamp_min(1e-12f);
    auto high_norm = high / reduce_fp32(high, 2, Fp32Reduction::NormTwo, true)
                                .clamp_min(1e-12f);
    auto dot = reduce_fp32(low_norm * high_norm, 2, Fp32Reduction::Sum);
    const auto mean = reduce_fp32(dot, -1, Fp32Reduction::Mean);
    const float dot_mean = mean.is_meta() ? 0 : mean.item<float>();
    if (dot_mean > 0.9995f) {
        return low * val + high * (1.0f - val);
    }
    auto omega = torch::acos(dot.clamp(-1.0f, 1.0f));
    auto so    = torch::sin(omega);
    auto a = (torch::sin((1.0 - val) * omega) / so).unsqueeze(2);
    auto b = (torch::sin(val * omega) / so).unsqueeze(2);
    return a * low + b * high;
}

torch::Tensor build_init_noise_for(at::Generator&   gen,
                                   int64_t          subseed,
                                   float            subseed_strength,
                                   const plan::Shape& shape,
                                   c10::Device      device)
{
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);
    // ALWAYS draw from `gen` so its Philox state advances by the same
    // count as the legacy code path, regardless of whether we end up
    // blending. Callers reuse `gen` for ancestral noise in the sampler
    // loop; if `gen` isn't advanced here, ancestral noise correlates
    // with the init noise and produces visible artifacts.
    auto noise = fb::randn(shape, gen, opts);
    // A1111/Forge accepts ANY int seed (positive or negative — it just
    // feeds it into the RNG). We previously rejected `subseed < 0` which
    // broke the bot's re-roll path: makefoxsrv calls GetRandomInt32()
    // which returns signed int32 (50% chance of negative). Only the
    // strength gate matters.
    if (subseed_strength > 0.0f) {
        auto sub_gen = make_job_generator(device, static_cast<uint64_t>(subseed));
        auto subnoise = fb::randn(shape, sub_gen, opts);
        noise = slerp_noise(std::clamp(subseed_strength, 0.0f, 1.0f),
                            noise, subnoise);
    }
    return noise;
}

}  // namespace foxburrow
