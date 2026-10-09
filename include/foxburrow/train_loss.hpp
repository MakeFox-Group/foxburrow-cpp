#pragma once

// The two ends of a training step around the denoiser, each as one kernel
// (LORA-TRAINING-TODO.md 4.12, K-11).
//
// Before the model: the noised input and the regression target from the
// clean latent, the noise and each sample's noise level. After it: the
// weighted mean squared error and its gradient with respect to the
// prediction, already multiplied by the loss scale. Backward then starts at
// the model's output with that gradient; there is no loss graph, and the
// loss is a device scalar the optimizer's status words record.
//
// CUDA tensors run the kernels. Meta tensors return outputs of the right
// shape and allocate exactly what the CUDA path allocates, so a planning
// replay sees the same storage. Host tensors run the same arithmetic as
// stock operators.
//
// (C++17: also included by the device compiler.)

#include <ATen/core/Tensor.h>

namespace foxburrow::train {

// What the denoiser is trained to predict.
//   Epsilon   x_t = (x0 + s n) / sqrt(s^2 + 1)    target = n
//   Velocity  the same x_t                        target = (n - s x0) / sqrt(s^2 + 1)
//   Flow      x_t = (1 - s) x0 + s n              target = n - x0
// x0 and n are fp32 [B, ...]; s is fp32 [B], one noise level per sample.
enum class Prediction : int { Epsilon = 0, Velocity, Flow };

struct NoisedInput {
    at::Tensor input;      // x_t in `dtype`, shaped like x0
    at::Tensor target;     // fp32, shaped like x0
};
NoisedInput noise_inputs(Prediction kind, const at::Tensor& x0, const at::Tensor& noise,
                         const at::Tensor& sigma, c10::ScalarType dtype);

// What an element's error d = prediction - target costs. The two Huber kinds
// are the reference trainer's (sd-scripts' conditional_loss): quadratic for
// errors well under the sample's threshold c and linear above it, so a few
// badly wrong pixels (a watermark, a signature) pull less than they do
// squared.
//   L2        d^2
//   L1        |d|
//   Huber     2 c (sqrt(d^2 + c^2) - c)
//   SmoothL1  2 (sqrt(d^2 + c^2) - c)
enum class LossKind : int { L2 = 0, L1, Huber, SmoothL1 };

struct LossGradient {
    at::Tensor loss;       // fp32 [1]: mean over samples of weight_b * mean(loss of the sample's errors)
    at::Tensor gradient;   // d loss / d prediction, times `scale`; the prediction's dtype and shape
};
// `weight` is fp32 [B], or undefined for 1; or, for a masked run, fp32
// [B, h * w]: one weight per sample and position of the prediction's last
// two dimensions, shared by every channel (the mean is still over all
// elements: a masked-out position counts as an error of nothing, as in
// sd-scripts' masked loss). `threshold` is fp32 [B], one c a
// sample, for the two Huber kinds and undefined for the others. `scale` is a
// device scalar (the fp16 loss scale, read where the optimizer keeps it), or
// undefined for 1. The sum is taken in a fixed order.
LossGradient weighted_loss(LossKind kind, const at::Tensor& prediction, const at::Tensor& target,
                           const at::Tensor& weight, const at::Tensor& threshold, const at::Tensor& scale);

// An adapter tensor's gradient into the step's flat fp32 gradient (K-8, the
// write half): flat[offset, offset + n) += scale * gradient, with the
// gradient in whatever dtype the step computes in, as one launch that
// allocates nothing. The stock form is a cast to fp32 into a temporary and
// an add: two launches for each of the two factors of every adapter.
void accumulate_gradient(const at::Tensor& flat, std::int64_t offset, const at::Tensor& gradient,
                         double scale);
// Two such writes as one launch: the two factors of a low-rank adapter. The
// gradients share a dtype and are dense.
void accumulate_gradients(const at::Tensor& flat, std::int64_t first_offset, const at::Tensor& first,
                          double first_scale, std::int64_t second_offset, const at::Tensor& second,
                          double second_scale);

// The input gradient of a nearest-neighbour upsample by whole factors (K-13):
// each input pixel's gradient is the sum of the gradient over the output
// pixels that copied it. `grad` is the channels-last gradient of the
// upsampled tensor [n, c, ky * in_h, kx * in_w]; the result is channels-last
// [n, c, in_h, in_w] in its dtype, summed in fp32 in a fixed order. One
// launch on the layout the convolutions around it already use; the stock
// backward works on the channels-first layout.
at::Tensor nearest_upsample_backward(const at::Tensor& grad, std::int64_t in_h, std::int64_t in_w);

}  // namespace foxburrow::train
