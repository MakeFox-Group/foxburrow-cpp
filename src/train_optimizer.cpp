// The optimizer step: the operator form of every optimizer, and the choice
// between it and the fused update (train_optimizer.hpp).

#include "foxburrow/train_state.hpp"

#include "foxburrow/weights.hpp"

#include <spdlog/spdlog.h>

#include <atomic>
#include <cmath>
#include <stdexcept>

namespace foxburrow::train {

namespace {

std::int64_t elements(const std::vector<std::int64_t>& shape) {
    std::int64_t count = 1;
    for (const auto extent : shape) count *= extent;
    return count;
}

// The per-step values an update reads from device.hyper and device.status:
// fp64 scalars and their fp32 casts.
struct Hyper {
    at::Tensor lr, correction1, correction2, prodigy_correction, first, adopt_clip, factor_decay;
    at::Tensor inverse_scale32, lr32, correction1_32, correction2_32;
    // The step each element takes: lr32, times the element's own rate where
    // tensors train at different rates (`rate` is then per element).
    at::Tensor step32, rate;
    Hyper(const at::Tensor& hyper, const at::Tensor& status, const at::Tensor& element_rate)
        : lr(hyper.select(0, kHyperLr)), correction1(hyper.select(0, kHyperCorrection1)),
          correction2(hyper.select(0, kHyperCorrection2)), prodigy_correction(hyper.select(0, kHyperProdigy)),
          first(hyper.select(0, kHyperFirst)), adopt_clip(hyper.select(0, kHyperAdoptClip)),
          factor_decay(hyper.select(0, kHyperFactorDecay)),
          inverse_scale32(status.select(0, kStatusLossScale).reciprocal().to(at::kFloat)),
          lr32(lr.to(at::kFloat)), correction1_32(correction1.to(at::kFloat)),
          correction2_32(correction2.to(at::kFloat)),
          step32(element_rate.defined() ? lr32 * element_rate : lr32), rate(element_rate) {}
};

// Schedule-free AdamW (facebookresearch/schedule_free, AdamWScheduleFree.step
// with r = 0, weight_lr_power = 2, no inner momentum). params is y, m is z.
void schedulefree_update(const TrainOptimizerSpec& spec, DeviceState& device, const Hyper& hyper,
                         const at::Tensor& finite) {
    const auto& g = device.grads;
    auto y = device.params.detach();
    auto weight_sum = device.scalars.select(0, 0);
    auto lr_max = device.scalars.select(0, 1);
    const auto gate = finite.to(at::kDouble);
    const auto new_lr_max = at::maximum(lr_max, hyper.lr);
    const auto weight = new_lr_max * new_lr_max;
    const auto new_weight_sum = weight_sum + weight;
    const auto ckp1 = (weight / new_weight_sum).to(at::kFloat);

    device.v.add_((g * g - device.v) * finite, 1.0 - spec.beta2);
    const auto denominator = (device.v / hyper.correction2_32).sqrt_().add_(spec.eps);
    auto normalized = g / denominator;
    if (spec.weight_decay > 0.0) normalized.add_(y * device.decay, spec.weight_decay);
    // y <- lerp(y, z, c) + lr (beta1 (1 - c) - 1) n ;  z <- z - lr n
    const auto moved = (device.m - y) * ckp1
        + normalized * (((1.0 - ckp1) * spec.beta1 - 1.0) * hyper.step32);
    y.add_(moved * finite);
    device.m.sub_(normalized * (finite * hyper.step32));
    lr_max.add_((new_lr_max - lr_max) * gate);
    weight_sum.add_(weight * gate);
}

// Prodigy (konstmish/prodigy, Prodigy.step with decoupled weight decay and
// slice_p = 1). m and v are its exp_avg and exp_avg_sq, already scaled by d
// and d^2; aux[0] is s and aux[1] the starting point p0.
void prodigy_update(const TrainOptimizerSpec& spec, DeviceState& device, const Hyper& hyper,
                    const at::Tensor& finite) {
    const auto& g = device.grads;
    const double beta3 = std::sqrt(spec.beta2);
    auto p = device.params.detach();
    auto& s = device.aux.at(0);
    const auto& p0 = device.aux.at(1);
    auto d = device.scalars.select(0, 0);
    auto d_max = device.scalars.select(0, 1);
    auto numerator = device.scalars.select(0, 2);
    const auto gate = finite.to(at::kDouble);
    const auto d32 = d.to(at::kFloat);
    const auto dlr = d * (hyper.lr * hyper.prodigy_correction);   // with the d this step started from
    const auto dlr32 = dlr.to(at::kFloat);
    const auto ratio = d / spec.d0;

    // A tensor training at a multiple of the rate has that multiple in its
    // d lr: in its term of the numerator, in what s gains, and in its step.
    const auto product = g * (p0 - p);
    const auto new_numerator = numerator * beta3
        + ratio * dlr * (hyper.rate.defined() ? product * hyper.rate : product).sum().to(at::kDouble);
    device.m.add_((g * d32 - device.m) * finite, 1.0 - spec.beta1);
    device.v.add_((g * g * (d32 * d32) - device.v) * finite, 1.0 - spec.beta2);
    auto s_gain = (ratio * (spec.safeguard_warmup ? d : dlr)).to(at::kFloat);
    if (hyper.rate.defined() && !spec.safeguard_warmup) s_gain = s_gain * hyper.rate;
    s.add_((g * s_gain - s * (1.0 - beta3)) * finite);
    const auto denominator_sum = s.abs().sum().to(at::kDouble);
    // No signal yet (every gradient so far was zero): the reference returns
    // before touching d or the parameters.
    const auto live = gate * (denominator_sum > 0).to(at::kDouble);

    const auto d_hat = new_numerator * spec.d_coef / denominator_sum.clamp_min(1e-300);
    const auto first = (d == spec.d0).to(at::kDouble);
    const auto raised = at::maximum(d, d_hat) * first + d * (1.0 - first);
    const auto new_d_max = at::maximum(d_max, d_hat);
    // d <- min(d_max, d * growth_rate); with no growth limit that is d_max.
    const auto new_d = spec.growth_rate > 0.0
        ? at::minimum(new_d_max, raised * spec.growth_rate) : new_d_max;

    const auto live32 = live.to(at::kFloat);
    const auto denominator = device.v.sqrt().add_((new_d * spec.eps).to(at::kFloat));
    auto update = device.m / denominator;
    if (spec.weight_decay > 0.0) update.add_(p * device.decay, spec.weight_decay);
    const auto step = dlr32 * live32;
    p.add_(update * (hyper.rate.defined() ? step * hyper.rate : step), -1.0);

    numerator.add_((new_numerator - numerator) * live);
    d_max.add_((new_d_max - d_max) * live);
    d.add_((new_d - d) * live);
}

// A tensor's elements of a flat vector.
at::Tensor slot_elements(const at::Tensor& flat, const TrainSlot& slot) {
    return flat.narrow(0, slot.offset, elements(slot.shape));
}

// Prodigy schedule-free (LoganBooker/prodigy-plus-schedule-free,
// ProdigyPlusScheduleFree.step_param_schedulefree with its defaults except an
// unfactored second moment: StableAdamW scaling, the d limiter, one d for all
// tensors, weight decay multiplied by the step). params is y, m is z, v the
// second moment scaled by d^2; aux[0] is s and aux[1] the starting point p0,
// both read at every kProdigySlice-th element of each tensor as the reference
// slices them. Kept in fp32 here; the reference keeps s and p0 in bf16.
void prodigy_schedulefree_update(const TrainOptimizerSpec& spec, const TrainState& layout,
                                 DeviceState& device, const Hyper& hyper, const at::Tensor& finite) {
    const auto& g = device.grads;
    const double beta3 = std::sqrt(spec.beta2);
    auto y = device.params.detach();
    auto& z = device.m;
    auto& s = device.aux.at(0);
    const auto& p0 = device.aux.at(1);
    auto d = device.scalars.select(0, 0);
    auto numerator = device.scalars.select(0, 1);
    auto weight_sum = device.scalars.select(0, 2);
    const auto gate = finite.to(at::kDouble);
    const auto taken = finite > 0.5;
    const auto d32 = d.to(at::kFloat);
    // The averaging weight is (d lr)^2 over the sum of such weights.
    const auto dlr = d * hyper.lr;
    const auto weight = dlr * dlr;
    const auto new_weight_sum = weight_sum + weight;
    const auto c = at::where(new_weight_sum > 0, weight / new_weight_sum.clamp_min(1e-300),
                             at::zeros_like(weight));
    const auto c32 = c.to(at::kFloat);
    const auto xy32 = (1.0 - (1.0 - c) * spec.beta1).to(at::kFloat);
    const auto gain = d * d / std::sqrt(spec.d0);
    const auto gain32 = gain.to(at::kFloat);

    device.v.add_((g * g * (d32 * d32) - device.v) * finite, 1.0 - spec.beta2);
    auto update = (g * d32) / (device.v.sqrt() + d32 * spec.eps);
    // Per tensor: s and the step-size statistics at the sliced elements (z
    // has not moved yet), and the update scaled by 1 / sqrt(max(1, its rms)).
    auto inner = at::zeros({}, numerator.options());
    auto magnitude = at::zeros({}, numerator.options());
    for (const auto& slot : layout.slots) {
        const auto count = elements(slot.shape);
        const auto slice = [&](const at::Tensor& flat) {
            return slot_elements(flat, slot).slice(0, 0, count, kProdigySlice);
        };
        auto s_slice = slice(s);
        const auto g_slice = slice(g);
        s_slice.add_((g_slice * gain32 - s_slice * (1.0 - beta3)) * finite);
        inner = inner + (g_slice.to(at::kDouble) * (slice(p0) - slice(z)).to(at::kDouble)).sum();
        magnitude = magnitude + s_slice.to(at::kDouble).abs().sum();
        auto direction = slot_elements(update, slot);
        const auto rms = (direction.to(at::kDouble).square().sum() / static_cast<double>(count))
            .sqrt().to(at::kFloat);
        direction.mul_(rms.clamp_min(1.0).rsqrt());
    }
    if (spec.weight_decay > 0.0) update.add_(y * device.decay, spec.weight_decay);
    // y <- lerp(y, z, c) - d lr (1 - beta1 (1 - c)) u ;  z <- z - d lr u
    const auto dlr32 = dlr.to(at::kFloat);
    const auto step = hyper.rate.defined() ? dlr32 * hyper.rate : dlr32;
    const auto zero = at::zeros({}, g.options());
    const auto moved = y + (z - y) * c32;
    z.sub_(at::where(taken, update * step, zero));
    y.copy_(at::where(taken, moved - update * (step * xy32), y));

    // d for the next step: the numerator averages d^2 / sqrt(d0) <g, p0 - z>,
    // leaving negative contributions out until d has first grown; the
    // denominator is this step's sum of |s|; d rises to d_coef times their
    // ratio, by at most 2^(1/4) a step.
    const auto proposed = gain * inner;
    const auto counted = ((d > spec.d0).logical_or(proposed > 0)).to(at::kDouble);
    const auto new_numerator = numerator * beta3 + proposed * counted;
    const auto d_hat = at::minimum(d * 1.189207115002721, new_numerator / magnitude.clamp_min(1e-300));
    const auto has_signal = (magnitude > 0).to(at::kDouble);
    const auto new_d = at::maximum(d, d_hat * spec.d_coef) * has_signal + d * (1.0 - has_signal);
    weight_sum.add_(weight * gate);
    numerator.add_((new_numerator - numerator) * gate);
    d.add_((new_d - d) * gate);
}

// ADOPT (iShohei220/adopt, _single_tensor_adopt with decoupled weight decay
// and the default clip t^0.25). The first step only seeds the second moment:
// the update is normalised by the previous step's.
void adopt_update(const TrainOptimizerSpec& spec, DeviceState& device, const Hyper& hyper,
                  const at::Tensor& finite) {
    const auto& g = device.grads;
    auto p = device.params.detach();
    const auto first = hyper.first.to(at::kFloat);
    const auto later = 1.0 - first;
    const auto step = finite * hyper.step32 * later;
    const auto square = g * g;
    if (spec.weight_decay > 0.0) p.sub_(p * device.decay * (step * spec.weight_decay));
    const auto denominator = device.v.sqrt().clamp_min_(spec.eps);
    const auto clip = hyper.adopt_clip.to(at::kFloat);
    const auto normed = at::minimum(at::maximum(g / denominator, -clip), clip);
    device.m.add_((normed - device.m) * (finite * later), 1.0 - spec.beta1);
    p.sub_(device.m * step);
    // v <- v + g^2 on the first step, the usual average afterwards.
    device.v.add_(square * (finite * first) + (square - device.v) * (finite * later * (1.0 - spec.beta2)));
}

// A tensor's slice of a flat vector, in the tensor's shape.
at::Tensor slot_view(const at::Tensor& flat, const TrainSlot& slot) {
    return flat.narrow(0, slot.offset, elements(slot.shape)).view(slot.shape);
}

// r * c of the factored second moment (Adafactor / CAME _approx_sq_grad):
// rsqrt(row / mean of the rows) outer rsqrt(col).
at::Tensor approximate_rsqrt(const at::Tensor& row, const at::Tensor& col) {
    const auto r = (row / row.mean(std::vector<std::int64_t>{-1}, true)).rsqrt().unsqueeze(-1);
    return r * col.unsqueeze(-2).rsqrt();
}

at::Tensor root_mean_square(const at::Tensor& value) {
    return at::linalg_vector_norm(value) / std::sqrt(static_cast<double>(value.numel()));
}

// Adafactor (the transformers implementation, with relative_step and
// scale_parameter off and no first moment -- how it is run for adapters) and
// CAME (yangluo7/CAME). Both keep the second moment as one value per row and
// per column of every trained tensor; CAME adds a first moment of the clipped
// update and scales it by a factored estimate of its own instability.
// aux = {row, column} statistics, and for CAME {instability row, column}.
void factored_update(const TrainOptimizerSpec& spec, const TrainState& layout, DeviceState& device,
                     const Hyper& hyper, const at::Tensor& finite) {
    const bool came = spec.name == "came";
    const auto& g = device.grads;
    auto p = device.params.detach();
    const auto taken = finite > 0.5;
    const auto zero = at::zeros({}, g.options());
    // Adafactor's second-moment rate comes from the step; CAME's is fixed.
    const auto rate = came ? finite * (1.0 - spec.beta2)
                           : finite * (1.0 - hyper.factor_decay).to(at::kFloat);
    const auto common_step = finite * hyper.lr32;
    std::int64_t row_base = 0, col_base = 0;
    for (const auto& slot : layout.slots) {
        const auto step = hyper.rate.defined() ? common_step * static_cast<float>(slot.lr_scale) : common_step;
        const auto geometry = factor_geometry(slot);
        auto row_shape = slot.shape, col_shape = slot.shape;
        row_shape.pop_back();
        col_shape.erase(col_shape.end() - 2);
        const auto rows = geometry.lead * geometry.rows, cols = geometry.lead * geometry.cols;
        const auto statistic = [&](std::size_t index, std::int64_t base, std::int64_t count,
                                   const std::vector<std::int64_t>& shape) {
            return device.aux.at(index).narrow(0, base, count).view(shape);
        };
        const auto gradient = slot_view(g, slot);
        auto row = statistic(0, row_base, rows, row_shape), col = statistic(1, col_base, cols, col_shape);
        const auto square = gradient * gradient + spec.eps;
        row.add_((square.mean(std::vector<std::int64_t>{-1}) - row) * rate);
        col.add_((square.mean(std::vector<std::int64_t>{-2}) - col) * rate);
        auto update = approximate_rsqrt(row, col) * gradient;
        update = update / (root_mean_square(update) / spec.clip_threshold).clamp_min(1.0);
        auto parameter = slot_view(p, slot);
        const auto decayed = [&] {
            if (spec.weight_decay > 0.0)
                parameter.sub_(at::where(taken, parameter * slot_view(device.decay, slot)
                                                    * (step * spec.weight_decay), zero));
        };
        if (came) {
            auto moment = slot_view(device.m, slot);
            // A skipped step leaves the statistics untouched; with nothing
            // accumulated yet they are zero and the update is undefined, so
            // it is selected away rather than multiplied by zero.
            moment.add_(at::where(taken, (update - moment) * (1.0 - spec.beta1), zero));
            const auto instability = (update - moment).square() + spec.eps2;
            auto res_row = statistic(2, row_base, rows, row_shape), res_col = statistic(3, col_base, cols, col_shape);
            res_row.add_(at::where(taken, (instability.mean(std::vector<std::int64_t>{-1}) - res_row)
                                              * (1.0 - spec.beta3), zero));
            res_col.add_(at::where(taken, (instability.mean(std::vector<std::int64_t>{-2}) - res_col)
                                              * (1.0 - spec.beta3), zero));
            decayed();
            parameter.sub_(at::where(taken, approximate_rsqrt(res_row, res_col) * moment * step, zero));
        } else {
            decayed();
            parameter.sub_(at::where(taken, update * step, zero));
        }
        row_base += rows;
        col_base += cols;
    }
}

// The step's record in device.status, as the fused update's finalize writes it.
void record_step(DeviceState& device, const at::Tensor& loss, const at::Tensor& finite) {
    auto status = device.status;
    const auto taken = finite.to(at::kDouble);
    const auto value = loss.detach().to(at::kDouble).reshape({});
    auto ema = status.select(0, kStatusLossEma);
    status.select(0, kStatusLoss).copy_(value);
    status.select(0, kStatusFinite).copy_(taken);
    ema.copy_(at::where(taken > 0.5, at::where(ema == 0, value, ema * 0.98 + value * 0.02), ema));
    status.select(0, kStatusTaken).add_(taken);
    status.select(0, kStatusSkipped).add_(1.0 - taken);
    if (!device.scaled) return;
    // Double after 2000 clean steps; halve when a gradient overflowed.
    auto scale = status.select(0, kStatusLossScale);
    auto growth = status.select(0, kStatusGrowth);
    const auto grown = (growth + 1.0) * taken;
    const auto doubles = (grown >= 2000.0).to(at::kDouble);
    scale.copy_(scale * (taken * (1.0 + doubles) + (1.0 - taken) * 0.5));
    growth.copy_(grown * (1.0 - doubles));
}

FusedOptimizerKind fused_kind(const std::string& name) {
    if (name == "adamw") return FusedOptimizerKind::AdamW;
    if (name == "adamw_schedulefree") return FusedOptimizerKind::ScheduleFree;
    if (name == "prodigy") return FusedOptimizerKind::Prodigy;
    if (name == "prodigy_schedulefree") return FusedOptimizerKind::ProdigyScheduleFree;
    if (name == "adopt") return FusedOptimizerKind::Adopt;
    if (name == "adafactor") return FusedOptimizerKind::Adafactor;
    if (name == "came") return FusedOptimizerKind::Came;
    throw std::logic_error("unknown optimizer '" + name + "'");
}

std::atomic<int> optimizer_checks_remaining{0};

bool take_optimizer_check() {
    int left = optimizer_checks_remaining.load(std::memory_order_relaxed);
    while (left > 0)
        if (optimizer_checks_remaining.compare_exchange_weak(left, left - 1)) return true;
    return false;
}

DeviceState clone_state(const DeviceState& device) {
    DeviceState copy = device;
    copy.params = device.params.detach().clone();
    copy.grads = device.grads.clone();
    copy.m = device.m.clone();
    copy.v = device.v.clone();
    for (auto& aux : copy.aux) aux = aux.clone();
    for (auto& scratch : copy.scratch) scratch = scratch.clone();
    if (copy.scalars.defined()) copy.scalars = copy.scalars.clone();
    if (copy.ema.defined()) copy.ema = copy.ema.clone();
    copy.status = device.status.clone();
    return copy;
}

double relative_difference(const at::Tensor& got, const at::Tensor& want) {
    const auto a = got.detach().to(at::kDouble), b = want.detach().to(at::kDouble);
    const double scale = b.abs().max().item<double>();
    const double error = (a - b).abs().max().item<double>();
    return scale > 0.0 ? error / scale : error;
}

}  // namespace

void set_optimizer_checks(int count) { optimizer_checks_remaining.store(std::max(0, count)); }

void set_step_hyper(const TrainOptimizerSpec& spec, DeviceState& device, double lr, std::int64_t step) {
    at::AutoGradMode no_grad(false);
    const double t = static_cast<double>(step + 1);
    const double correction1 = 1.0 - std::pow(spec.beta1, t);
    const double correction2 = 1.0 - std::pow(spec.beta2, t);
    std::vector<double> values(kHyperWords, 0.0);
    values[kHyperLr] = lr;
    values[kHyperCorrection1] = correction1;
    values[kHyperCorrection2] = correction2;
    values[kHyperProdigy] = spec.bias_correction ? std::sqrt(correction2) / correction1 : 1.0;
    values[kHyperFirst] = step == 0 ? 1.0 : 0.0;
    values[kHyperAdoptClip] = std::pow(static_cast<double>(step), 0.25);
    values[kHyperFactorDecay] = 1.0 - std::pow(t, spec.decay_rate);
    // The average's decay rises to the request's as steps accumulate, so its
    // start does not weigh for thousands of steps.
    values[kHyperEmaRate] = spec.ema_decay > 0.0 ? 1.0 - std::min(spec.ema_decay, (1.0 + t) / (10.0 + t)) : 0.0;
    const auto host = torch::tensor(values, torch::kFloat64);
    if (!device.hyper.defined()) throw std::logic_error("training device state has no step values");
    if (device.hyper.is_meta()) {
        // The staged upload the device path makes.
        [[maybe_unused]] const auto staged = at::empty({kHyperWords}, device.hyper.options());
        return;
    }
    // Into the same device words every step: a captured update reads them there.
    device.hyper.copy_(device.hyper.is_cuda() ? transfer_prepared_tensor(host, device.hyper.device()) : host);
}

void optimizer_step_reference(const TrainOptimizerSpec& spec, DeviceState& device, const at::Tensor& loss) {
    at::AutoGradMode no_grad(false);
    const Hyper hyper(device.hyper, device.status, device.rate);
    auto& g = device.grads;
    // 1 when every element is finite. A non-finite gradient is replaced by
    // zero and the whole update is multiplied by 0, so the step is a no-op
    // without a host read.
    const auto finite = at::isfinite(g).all().to(at::kFloat);
    g.nan_to_num_(0.0, 0.0, 0.0);
    g.mul_(hyper.inverse_scale32);
    if (spec.max_grad_norm > 0.0) {
        const auto norm = at::linalg_vector_norm(g);
        g.mul_((spec.max_grad_norm / (norm + 1e-6)).clamp_max(1.0));
    }
    g.mul_(finite);
    if (spec.name == "adamw_schedulefree") {
        schedulefree_update(spec, device, hyper, finite);
    } else if (spec.name == "prodigy") {
        prodigy_update(spec, device, hyper, finite);
    } else if (spec.name == "prodigy_schedulefree") {
        if (!device.layout)
            throw std::logic_error("Prodigy schedule-free's operator form needs the tensor layout");
        prodigy_schedulefree_update(spec, *device.layout, device, hyper, finite);
    } else if (spec.name == "adopt") {
        adopt_update(spec, device, hyper, finite);
    } else if (spec.name == "adafactor" || spec.name == "came") {
        if (!device.layout)
            throw std::logic_error("a factored optimizer's operator form needs the tensor layout");
        factored_update(spec, *device.layout, device, hyper, finite);
    } else {
        // A skipped step must not decay the moments either: m' = m + f*(1-b1)*(g-m).
        device.m.add_((g - device.m) * finite, 1.0 - spec.beta1);
        device.v.add_((g * g - device.v) * finite, 1.0 - spec.beta2);
        const auto denominator = (device.v / hyper.correction2_32).sqrt_().add_(spec.eps);
        auto update = (device.m / hyper.correction1_32).div_(denominator);
        if (spec.weight_decay > 0.0) update.add_(device.params.detach() * device.decay, spec.weight_decay);
        device.params.detach().sub_(update * (finite * hyper.step32));
    }
    if (device.ema.defined()) {
        // The average of what an inference reads (train::inference_params).
        const auto p = device.params.detach();
        const auto value = spec.name == "adamw_schedulefree" || spec.name == "prodigy_schedulefree"
            ? p + (device.m - p) * (1.0 - 1.0 / spec.beta1) : p;
        device.ema.add_((value - device.ema) * (finite * device.hyper.select(0, kHyperEmaRate).to(at::kFloat)));
    }
    g.zero_();
    record_step(device, loss, finite);
}

void optimizer_step(const TrainOptimizerSpec& spec, DeviceState& device, const at::Tensor& loss) {
    if (!training_tuning().optimizer_kernel || (!device.params.is_cuda() && !device.params.is_meta())) {
        optimizer_step_reference(spec, device, loss);
        return;
    }
    // A replay of the fused update: its only allocation is the loss as fp32.
    if (device.params.is_meta()) {
        [[maybe_unused]] const auto loss32 = loss.detach().to(at::kFloat).reshape({1});
        return;
    }
    const auto fused = [&] {
        FusedOptimizer step;
        step.kind = fused_kind(spec.name);
        step.params = device.params.detach();
        step.grads = device.grads;
        step.m = device.m;
        step.v = device.v;
        step.decay = device.decay;
        step.rate = device.rate;
        step.ema = device.ema;
        step.hyper = device.hyper;
        step.status = device.status;
        step.partial = device.partial;
        step.derived = device.derived;
        step.scalars = device.scalars;
        step.table = device.table;
        step.aux = device.aux;
        step.scratch = device.scratch;
        step.loss = loss.detach().to(at::kFloat).reshape({1});
        step.scaled = device.scaled;
        step.safeguard_warmup = spec.safeguard_warmup;
        step.max_grad_norm = spec.max_grad_norm;
        step.beta1 = spec.beta1;
        step.beta2 = spec.beta2;
        step.beta3 = step.kind == FusedOptimizerKind::Prodigy
            || step.kind == FusedOptimizerKind::ProdigyScheduleFree ? std::sqrt(spec.beta2) : spec.beta3;
        step.eps = spec.eps;
        step.eps2 = spec.eps2;
        step.weight_decay = spec.weight_decay;
        step.d0 = spec.d0;
        step.d_coef = spec.d_coef;
        step.growth_rate = spec.growth_rate;
        step.clip_threshold = spec.clip_threshold;
        fused_optimizer_step(step);
    };
    if (!take_optimizer_check()) {
        fused();
        return;
    }
    auto reference = clone_state(device);
    fused();
    optimizer_step_reference(spec, reference, loss);
    at::AutoGradMode no_grad(false);
    std::string extra;
    for (std::size_t index = 0; index < device.aux.size(); ++index)
        extra += fmt::format(" aux{}={:.2e}", index, relative_difference(device.aux[index], reference.aux[index]));
    if (device.scalars.defined())
        extra += fmt::format(" scalars={:.2e}", relative_difference(device.scalars, reference.scalars));
    if (device.ema.defined())
        extra += fmt::format(" average={:.2e}", relative_difference(device.ema, reference.ema));
    spdlog::info("[train-optimizer-check] optimizer={} relative difference params={:.2e} m={:.2e} v={:.2e} "
                 "status={:.2e}{} gradient_left={:.2e}",
                 spec.name, relative_difference(device.params, reference.params),
                 relative_difference(device.m, reference.m), relative_difference(device.v, reference.v),
                 relative_difference(device.status, reference.status), extra,
                 device.grads.abs().max().item<float>());
}

}  // namespace foxburrow::train
