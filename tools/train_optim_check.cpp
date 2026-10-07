// train_optim_check -- the training optimizers against independent references.
//
// Runs train::optimizer_step on the CPU for a fixed number of steps on a small
// quadratic, f(p) = 1/2 sum c_i (p_i - t_i)^2, whose gradient is recomputed
// from the parameters every step, and prints the parameters an inference
// would read (train::inference_params) as one JSON object per optimizer.
// tools/train/optim_reference.py computes the same runs in float64 numpy from
// the reference implementations' update rules and compares. Host-only.
#include "foxburrow/train_state.hpp"

#include <torch/torch.h>

#include <cstdio>
#include <string>
#include <vector>

namespace {

constexpr std::int64_t kElements = 64;
constexpr int kSteps = 300;

torch::Tensor series(double scale, double offset, bool cosine) {
    std::vector<float> values;
    for (std::int64_t index = 0; index < kElements; ++index) {
        const double x = static_cast<double>(index) * scale + offset;
        values.push_back(static_cast<float>(cosine ? std::cos(x) : std::sin(x)));
    }
    return torch::tensor(values);
}

void run(const std::string& label, foxburrow::TrainOptimizerSpec spec) {
    using namespace foxburrow;
    torch::NoGradGuard no_grad;
    TrainState host;
    host.numel = kElements;
    host.params = series(0.37, 0.0, false);
    train::initialise_optimizer_state(host, spec);
    const auto target = series(0.11, 0.5, true);
    std::vector<float> curvature;
    for (std::int64_t index = 0; index < kElements; ++index)
        curvature.push_back(1.0f + static_cast<float>(index % 7) * 0.5f);
    const auto c = torch::tensor(curvature);

    train::DeviceState device;
    device.params = host.params.clone();
    device.m = host.m.clone();
    device.v = host.v.clone();
    device.grads = torch::zeros({kElements});
    device.decay = torch::ones({kElements});
    device.hyper = torch::zeros({5}, torch::kFloat64);
    for (const auto& aux : host.aux) device.aux.push_back(aux.clone());
    if (!host.scalars.empty()) device.scalars = torch::tensor(host.scalars, torch::kFloat64);

    for (int step = 0; step < kSteps; ++step) {
        device.grads.copy_(c * (device.params - target));
        const double lr = train::learning_rate(spec, step, kSteps);
        at::Tensor finite;
        train::optimizer_step(spec, device, lr, step, 1.0, finite);
    }
    host.params = device.params;
    host.m = device.m;
    const auto result = train::inference_params(spec, host);
    std::printf("{\"optimizer\":\"%s\",\"steps\":%d,\"params\":[", label.c_str(), kSteps);
    for (std::int64_t index = 0; index < kElements; ++index)
        std::printf("%s%.9g", index ? "," : "", static_cast<double>(result[index].item<float>()));
    std::printf("]}\n");
}

}  // namespace

int main() {
    foxburrow::TrainOptimizerSpec base;
    base.max_grad_norm = 0.0;
    base.weight_decay = 0.01;
    base.schedule = "constant";
    base.warmup_steps = 0;

    auto adamw = base;
    adamw.name = "adamw";
    adamw.lr = 1e-2;
    run("adamw", adamw);

    auto schedulefree = base;
    schedulefree.name = "adamw_schedulefree";
    schedulefree.lr = 1e-2;
    schedulefree.warmup_steps = 20;
    run("adamw_schedulefree", schedulefree);

    auto prodigy = base;
    prodigy.name = "prodigy";
    prodigy.lr = 1.0;
    run("prodigy", prodigy);

    auto prodigy_safe = prodigy;
    prodigy_safe.bias_correction = true;
    prodigy_safe.safeguard_warmup = true;
    prodigy_safe.d_coef = 2.0;
    prodigy_safe.growth_rate = 1.02;
    run("prodigy_bias_safeguard_growth", prodigy_safe);
    return 0;
}
