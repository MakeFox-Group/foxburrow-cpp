#include "foxburrow/flow_match_sampler.hpp"

#include "foxburrow/plan_access.hpp"

#include <cmath>

namespace foxburrow {

namespace {

// time_shift from the Z-Image / FlowMatchEulerDiscreteScheduler reference:
//
//   shifted(t) = exp(mu) / (exp(mu) + (1/t - 1))
//
// Equivalent (with shift = exp(mu)) to:
//   shifted(t) = shift * t / (1 + (shift - 1) * t)
//
// Critically, shifted(1.0) = 1.0 and shifted(0) = 0 — sigmas stay in [0, 1].
// The earlier formula I had `(exp(mu)*t) / (t + (1-t)*exp(mu))` gives sigmas
// up to exp(mu)=~3.158 for t=1, which makes the Euler step 3x too large and
// causes the velocity to diverge across steps.
double time_shift(double mu, double t) {
    return std::exp(mu) / (std::exp(mu) + (1.0 / t - 1.0));
}

}  // namespace

FlowMatchSchedule make_flow_match_schedule(
    int num_steps,
    int image_seq_len,
    double base_shift,
    double max_shift,
    int base_seq_len,
    int max_seq_len)
{
    // Linear map of mu against image_seq_len (FLUX/Z-Image calculate_shift): NOT clamped --
    // the reference extrapolates beyond [base_seq_len, max_seq_len] on purpose. Guard the
    // degenerate config where the two seq-len anchors coincide (div-by-zero) by falling back
    // to base_shift. (Numerically identical to the old m*x+b form for the normal case.)
    const double denom = static_cast<double>(max_seq_len - base_seq_len);
    const double mu = (denom != 0.0)
        ? base_shift + (max_shift - base_shift) / denom * (image_seq_len - base_seq_len)
        : base_shift;

    // Two parallel tracks per Z-Image's diffusers pipeline:
    //   sigmas[i]     — SHIFTED (in [0, ~exp(mu)]) — used for the Euler step.
    //   timesteps[i]  — NORMALIZED to [0, 1] for the model. Per diffusers,
    //                   raw scheduler timestep t_raw[i] = num_train * (1 - i/N)
    //                   and the model receives (num_train - t_raw)/num_train
    //                   = i/N.  Then the model's TimestepEmbedder multiplies
    //                   by its internal t_scale (1000) before sincos.
    FlowMatchSchedule out;
    out.sigmas.reserve(num_steps + 1);
    out.timesteps.reserve(num_steps);

    // Linear t values in [1, 1/N], shifted via time_shift, give sigmas in
    // [shifted(1)=1, ~0]. The normalized timestep passed to the model is
    // `1 - shifted_sigma` per the Tongyi-MAI pipeline's
    // `timestep = (1000 - sigma*1000) / 1000` transformation.
    for (int i = 0; i < num_steps; ++i) {
        const double raw = 1.0 - static_cast<double>(i) / num_steps;
        const double sig = time_shift(mu, raw);
        out.sigmas.push_back(sig);
        out.timesteps.push_back(static_cast<float>(1.0 - sig));
    }
    out.sigmas.push_back(0.0);
    return out;
}

torch::Tensor sample_flow_match_euler(
    torch::Tensor x,
    const FlowMatchSchedule& schedule,
    const std::function<torch::Tensor(const torch::Tensor&, float, double)>& denoise)
{
    const auto n = static_cast<std::int64_t>(schedule.timesteps.size());
    // (the step loop: a plan repeat, as sampler.cpp's "Step loops")
    fb::plan_repeat("sampler_steps", plan::Dim(n), [&](std::int64_t i) {
        const auto k = static_cast<std::size_t>(i);
        const double sigma      = schedule.sigmas[k];
        const double sigma_next = schedule.sigmas[k + 1];
        const float  t_val      = schedule.timesteps[k];
        auto v = denoise(x, t_val, sigma);
        // Euler step on velocity field.
        x = x + (sigma_next - sigma) * v;
    });
    return x;
}

}  // namespace foxburrow
