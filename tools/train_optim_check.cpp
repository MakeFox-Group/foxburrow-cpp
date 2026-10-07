// train_optim_check -- the training optimizers against independent references.
//
// Runs train::optimizer_step_reference on the CPU for a fixed number of steps
// on a small quadratic, f(p) = 1/2 sum c_i (p_i - t_i)^2, whose gradient is
// recomputed from the parameters every step, and prints the parameters an
// inference would read (train::inference_params) as one JSON object per
// optimizer. tools/train/optim_reference.py computes the same runs in float64
// numpy from the reference implementations' update rules and compares.
// The 64 parameters are two trained tensors, [4, 8] and [8, 4], so the
// factored optimizers keep row and column statistics per tensor. Host-only.
//
// (The fused update a card runs is compared with this operator form on live
// steps by [training] optimizer_check.)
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
    host.slots = {TrainSlot{"first", {4, 8}, 0, true}, TrainSlot{"second", {8, 4}, 32, true}};
    host.params = series(0.37, 0.0, false);
    train::initialise_optimizer_state(host, spec);
    const auto target = series(0.11, 0.5, true);
    std::vector<float> curvature;
    for (std::int64_t index = 0; index < kElements; ++index)
        curvature.push_back(1.0f + static_cast<float>(index % 7) * 0.5f);
    const auto c = torch::tensor(curvature);

    train::DeviceState device;
    device.layout = &host;
    device.params = host.params.clone();
    device.m = host.m.clone();
    device.v = host.v.clone();
    device.grads = torch::zeros({kElements});
    device.decay = torch::ones({kElements});
    device.hyper = torch::zeros({train::kHyperWords}, torch::kFloat64);
    device.status = torch::zeros({train::kStatusWords}, torch::kFloat64);
    device.status[train::kStatusLossScale] = 1.0;
    for (const auto& aux : host.aux) device.aux.push_back(aux.clone());
    if (host.ema.defined()) device.ema = host.ema.clone();
    if (!host.scalars.empty()) device.scalars = torch::tensor(host.scalars, torch::kFloat64);

    for (int step = 0; step < kSteps; ++step) {
        const auto difference = device.params - target;
        device.grads.copy_(c * difference);
        const auto loss = (c * difference * difference).sum() * 0.5;
        train::set_step_hyper(spec, device, train::learning_rate(spec, step, kSteps), step);
        train::optimizer_step_reference(spec, device, loss);
    }
    host.params = device.params;
    host.m = device.m;
    host.ema = device.ema;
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

    // The weight average, of the weights and of schedule-free's evaluation point.
    auto adamw_ema = adamw;
    adamw_ema.ema_decay = 0.98;
    run("adamw_ema", adamw_ema);
    auto schedulefree_ema = schedulefree;
    schedulefree_ema.ema_decay = 0.98;
    run("adamw_schedulefree_ema", schedulefree_ema);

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

    auto prodigy_schedulefree = base;
    prodigy_schedulefree.name = "prodigy_schedulefree";
    prodigy_schedulefree.lr = 1.0;
    prodigy_schedulefree.beta2 = 0.99;
    run("prodigy_schedulefree", prodigy_schedulefree);

    auto adopt = base;
    adopt.name = "adopt";
    adopt.lr = 1e-2;
    adopt.beta2 = 0.9999;
    adopt.eps = 1e-6;
    run("adopt", adopt);

    auto adafactor = base;
    adafactor.name = "adafactor";
    adafactor.lr = 1e-2;
    adafactor.eps = 1e-30;
    run("adafactor", adafactor);

    auto came = base;
    came.name = "came";
    came.lr = 1e-2;
    came.eps = 1e-30;
    run("came", came);
    return 0;
}
