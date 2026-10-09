// Noise/target and loss kernels of a training step. See train_loss.hpp.

#include "foxburrow/train_loss.hpp"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <climits>
#include <stdexcept>

namespace foxburrow::train {

namespace {

constexpr int kThreads = 256;

template <typename T>
__device__ __forceinline__ float to_f32(T v);
template <> __device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
template <> __device__ __forceinline__ float to_f32<__half>(__half v) { return __half2float(v); }
template <> __device__ __forceinline__ float to_f32<float>(float v) { return v; }

template <typename T>
__device__ __forceinline__ T from_f32(float v);
template <> __device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) { return __float2bfloat16(v); }
template <> __device__ __forceinline__ __half from_f32<__half>(float v) { return __float2half(v); }
template <> __device__ __forceinline__ float from_f32<float>(float v) { return v; }

// The stock operators compute each product and sum as its own fp32 operator;
// these keep the compiler from contracting them.
__device__ __forceinline__ float mul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float add(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float sub(float a, float b) { return __fsub_rn(a, b); }

template <typename T>
__global__ void noise_inputs_kernel(int kind, const float* x0, const float* noise, const float* sigma,
                                    long long n, long long per_sample, T* input, float* target) {
    const long long i = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    if (i >= n) return;
    const float s = sigma[i / per_sample];
    const float clean = x0[i], e = noise[i];
    if (kind == static_cast<int>(Prediction::Flow)) {
        input[i] = from_f32<T>(add(mul(clean, sub(1.f, s)), mul(e, s)));
        target[i] = sub(e, clean);
        return;
    }
    const float scale = rsqrtf(add(mul(s, s), 1.f));
    input[i] = from_f32<T>(mul(add(clean, mul(e, s)), scale));
    target[i] = kind == static_cast<int>(Prediction::Velocity) ? mul(sub(e, mul(s, clean)), scale) : e;
}

// Sum of one double per thread over the block, in a fixed order.
__device__ __forceinline__ double block_sum(double value, double* scratch) {
    scratch[threadIdx.x] = value;
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        __syncthreads();
    }
    return scratch[0];
}

// With d = prediction - target, w_b the sample's weight and c_b its threshold:
//   L2        loss d^2                          slope 2 d
//   L1        loss |d|                          slope sign(d)
//   Huber     loss 2 c (sqrt(d^2 + c^2) - c)    slope 2 c d / sqrt(d^2 + c^2)
//   SmoothL1  loss 2 (sqrt(d^2 + c^2) - c)      slope 2 d / sqrt(d^2 + c^2)
// gradient = slope * w_b scale / (elements per sample * batch);
// partial[block] = sum of w_b loss over the block. (L2 keeps the arithmetic
// it had as the only kind: a run without the option is unchanged bit for bit.)
//
// `spatial` is 0 for a weight per sample, or the positions of a masked run's
// weight per sample and position (h * w, the prediction's last two
// dimensions): every channel of a position shares its weight.
template <typename T>
__global__ void weighted_loss_kernel(int kind, const T* prediction, const float* target, const float* weight,
                                     const float* threshold, const double* scale, long long n,
                                     long long per_sample, long long spatial, T* gradient, double* partial) {
    __shared__ double scratch[kThreads];
    const long long i = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    double value = 0.0;
    if (i < n) {
        const float w = !weight ? 1.f
            : spatial ? weight[(i / per_sample) * spatial + (i % per_sample) % spatial]
            : weight[i / per_sample];
        const float difference = sub(to_f32<T>(prediction[i]), target[i]);
        const double per_element = static_cast<double>(w) * (scale ? *scale : 1.0) / static_cast<double>(n);
        if (kind == 0) {
            gradient[i] = from_f32<T>(mul(difference, static_cast<float>(2.0 * per_element)));
            value = static_cast<double>(w) * static_cast<double>(difference) * static_cast<double>(difference);
        } else if (kind == 1) {
            // (a prediction that is not a number stays one in the gradient,
            // as it does squared: the step's finite check reads the gradient)
            const double d = static_cast<double>(difference);
            const double slope = d > 0.0 ? 1.0 : d < 0.0 ? -1.0 : d;
            gradient[i] = from_f32<T>(static_cast<float>(slope * per_element));
            value = static_cast<double>(w) * fabs(d);
        } else {
            // c > 0 (the request's huber_c has a floor), so the root is not 0.
            const double d = static_cast<double>(difference);
            const double c = static_cast<double>(threshold[i / per_sample]);
            const double root = sqrt(d * d + c * c);
            const double outer = kind == 2 ? 2.0 * c : 2.0;
            gradient[i] = from_f32<T>(static_cast<float>(outer * d / root * per_element));
            value = static_cast<double>(w) * outer * (root - c);
        }
    }
    const double total = block_sum(value, scratch);
    if (threadIdx.x == 0) partial[blockIdx.x] = total;
}

__global__ void finish_loss_kernel(const double* partial, int blocks, long long n, float* loss) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    double total = 0.0;
    for (int block = 0; block < blocks; ++block) total += partial[block];
    loss[0] = static_cast<float>(total / static_cast<double>(n));
}

// flat[i] += scale * gradient[i], the gradient widened to fp32 first, as the
// stock cast and add do.
template <typename T>
__global__ void accumulate_kernel(float* flat, const T* gradient, long long n, float scale) {
    const long long i = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    if (i >= n) return;
    flat[i] = __fadd_rn(flat[i], __fmul_rn(to_f32<T>(gradient[i]), scale));
}

// The same for two gradients in one launch: threads [0, first_n) take the
// first, the rest the second.
template <typename T>
__global__ void accumulate_pair_kernel(float* first_flat, const T* first, long long first_n, float first_scale,
                                       float* second_flat, const T* second, long long second_n,
                                       float second_scale) {
    const long long i = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    if (i < first_n) {
        first_flat[i] = __fadd_rn(first_flat[i], __fmul_rn(to_f32<T>(first[i]), first_scale));
    } else if (i - first_n < second_n) {
        const long long k = i - first_n;
        second_flat[k] = __fadd_rn(second_flat[k], __fmul_rn(to_f32<T>(second[k]), second_scale));
    }
}

unsigned grid_for(long long threads) {
    const long long blocks = (threads + kThreads - 1) / kThreads;
    if (blocks > 0x7fffffffLL) throw std::overflow_error("training loss: too many elements for one launch");
    return static_cast<unsigned>(blocks > 0 ? blocks : 1);
}

void check_inputs(const at::Tensor& x0, const at::Tensor& noise, const at::Tensor& sigma) {
    if (x0.dim() < 2 || x0.scalar_type() != at::kFloat || noise.scalar_type() != at::kFloat
        || noise.sizes() != x0.sizes() || sigma.scalar_type() != at::kFloat || sigma.dim() != 1
        || sigma.size(0) != x0.size(0) || x0.numel() == 0)
        throw std::logic_error("noise_inputs: expected fp32 x0 and noise [B, ...] and fp32 sigma [B]");
}

std::vector<std::int64_t> per_sample_shape(const at::Tensor& like) {
    std::vector<std::int64_t> shape(static_cast<std::size_t>(like.dim()), 1);
    shape[0] = like.size(0);
    return shape;
}

}  // namespace

NoisedInput noise_inputs(Prediction kind, const at::Tensor& x0, const at::Tensor& noise,
                         const at::Tensor& sigma, c10::ScalarType dtype) {
    check_inputs(x0, noise, sigma);
    if (!x0.is_cuda() && !x0.is_meta()) {
        // The same arithmetic as stock operators.
        const auto s = sigma.view(per_sample_shape(x0));
        if (kind == Prediction::Flow)
            return {(x0 * (1.0 - s) + noise * s).to(dtype), noise - x0};
        const auto scale = (s * s + 1.0).rsqrt();
        return {((x0 + noise * s) * scale).to(dtype),
                kind == Prediction::Velocity ? (noise - s * x0) * scale : noise.clone()};
    }
    const auto clean = x0.contiguous(), e = noise.contiguous(), s = sigma.contiguous();
    NoisedInput out;
    out.input = at::empty(clean.sizes(), clean.options().dtype(dtype));
    out.target = at::empty(clean.sizes(), clean.options());
    if (clean.is_meta()) return out;
    c10::cuda::CUDAGuard guard(clean.device());
    const auto stream = at::cuda::getCurrentCUDAStream(clean.device().index()).stream();
    const long long n = clean.numel(), per_sample = n / clean.size(0);
    const auto launch = [&](auto element) {
        using T = decltype(element);
        noise_inputs_kernel<T><<<grid_for(n), kThreads, 0, stream>>>(static_cast<int>(kind),
            clean.const_data_ptr<float>(), e.const_data_ptr<float>(), s.const_data_ptr<float>(), n, per_sample,
            reinterpret_cast<T*>(out.input.mutable_data_ptr()), out.target.mutable_data_ptr<float>());
    };
    switch (dtype) {
        case at::kBFloat16: launch(__nv_bfloat16{}); break;
        case at::kHalf:     launch(__half{}); break;
        case at::kFloat:    launch(0.f); break;
        default: throw std::logic_error("noise_inputs: unsupported compute dtype");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

LossGradient weighted_loss(LossKind kind, const at::Tensor& prediction, const at::Tensor& target,
                           const at::Tensor& weight, const at::Tensor& threshold, const at::Tensor& scale) {
    const bool thresholded = kind == LossKind::Huber || kind == LossKind::SmoothL1;
    // A weight per sample [B], or per sample and position [B, h * w] over the
    // prediction's last two dimensions.
    const bool positions = weight.defined() && weight.dim() == 2;
    const bool weight_fits = !weight.defined()
        || (weight.scalar_type() == at::kFloat && weight.dim() >= 1 && weight.size(0) == prediction.size(0)
            && (weight.dim() == 1
                || (positions && prediction.dim() >= 3
                    && weight.size(1) == prediction.size(-2) * prediction.size(-1))));
    if (prediction.dim() < 2 || prediction.sizes() != target.sizes() || target.scalar_type() != at::kFloat
        || prediction.numel() == 0
        || !weight_fits
        || (thresholded != threshold.defined())
        || (threshold.defined() && (threshold.scalar_type() != at::kFloat || threshold.dim() != 1
                                    || threshold.size(0) != prediction.size(0)))
        || (scale.defined() && (scale.scalar_type() != at::kDouble || scale.numel() != 1)))
        throw std::logic_error("weighted_loss: expected a prediction and fp32 target [B, ...], fp32 weight [B] "
                               "or [B, h * w], an fp32 threshold [B] for the Huber kinds only, fp64 scalar scale");
    // The weight as the stock operators below broadcast it: [B, 1, ...] per
    // sample, [B, 1, ..., h, w] per position.
    auto weight_shape = per_sample_shape(prediction);
    if (positions) {
        weight_shape[weight_shape.size() - 2] = prediction.size(-2);
        weight_shape[weight_shape.size() - 1] = prediction.size(-1);
    }
    if (!prediction.is_cuda() && !prediction.is_meta()) {
        const auto shape = per_sample_shape(prediction);
        const auto difference = prediction.to(at::kFloat) - target;
        const auto n = static_cast<double>(prediction.numel());
        at::Tensor weighted, gradient;
        if (kind == LossKind::L2) {
            weighted = difference * difference;
            gradient = difference * (2.0 / n);
        } else if (kind == LossKind::L1) {
            weighted = difference.abs();
            gradient = difference.sign() / n;
        } else {
            const auto c = threshold.view(shape);
            const auto root = (difference * difference + c * c).sqrt();
            const auto outer = kind == LossKind::Huber ? c * 2.0 : at::ones_like(c) * 2.0;
            weighted = outer * (root - c);
            gradient = outer * difference / root / n;
        }
        if (weight.defined()) {
            weighted = weighted * weight.view(weight_shape);
            gradient = gradient * weight.view(weight_shape);
        }
        if (scale.defined()) gradient = gradient * scale.to(at::kFloat).reshape({});
        return {(weighted.sum() / n).reshape({1}), gradient.to(prediction.scalar_type())};
    }
    const auto predicted = prediction.contiguous(), wanted = target.contiguous();
    const long long n = predicted.numel(), per_sample = n / predicted.size(0);
    const unsigned blocks = grid_for(n);
    LossGradient out;
    out.gradient = at::empty(predicted.sizes(), predicted.options());
    out.loss = at::empty({1}, predicted.options().dtype(at::kFloat));
    const auto partial = at::empty({static_cast<std::int64_t>(blocks)}, predicted.options().dtype(at::kDouble));
    if (predicted.is_meta()) return out;
    const auto weights = weight.defined() ? weight.contiguous() : at::Tensor();
    const auto thresholds = threshold.defined() ? threshold.contiguous() : at::Tensor();
    c10::cuda::CUDAGuard guard(predicted.device());
    const auto stream = at::cuda::getCurrentCUDAStream(predicted.device().index()).stream();
    const float* weight_data = weights.defined() ? weights.const_data_ptr<float>() : nullptr;
    const float* threshold_data = thresholds.defined() ? thresholds.const_data_ptr<float>() : nullptr;
    const double* scale_data = scale.defined() ? scale.const_data_ptr<double>() : nullptr;
    const auto launch = [&](auto element) {
        using T = decltype(element);
        weighted_loss_kernel<T><<<blocks, kThreads, 0, stream>>>(static_cast<int>(kind),
            reinterpret_cast<const T*>(predicted.const_data_ptr()), wanted.const_data_ptr<float>(),
            weight_data, threshold_data, scale_data, n, per_sample,
            positions ? static_cast<long long>(weights.size(1)) : 0LL,
            reinterpret_cast<T*>(out.gradient.mutable_data_ptr()), partial.mutable_data_ptr<double>());
    };
    switch (predicted.scalar_type()) {
        case at::kBFloat16: launch(__nv_bfloat16{}); break;
        case at::kHalf:     launch(__half{}); break;
        case at::kFloat:    launch(0.f); break;
        default: throw std::logic_error("weighted_loss: unsupported prediction dtype");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    finish_loss_kernel<<<1, 1, 0, stream>>>(partial.const_data_ptr<double>(), static_cast<int>(blocks), n,
                                           out.loss.mutable_data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

void accumulate_gradient(const at::Tensor& flat, std::int64_t offset, const at::Tensor& gradient,
                         double scale) {
    const auto n = gradient.numel();
    if (!flat.defined() || flat.dim() != 1 || flat.scalar_type() != at::kFloat || offset < 0
        || offset > flat.numel() - n || flat.device() != gradient.device())
        throw std::logic_error("accumulate_gradient: the gradient has no place in the flat gradient");
    if (n == 0) return;
    if (!flat.is_cuda() && !flat.is_meta()) {
        flat.narrow(0, offset, n).add_(gradient.reshape({-1}).to(at::kFloat), scale);
        return;
    }
    // (A gradient that is not dense is made so, on a card and in a replay alike.)
    const auto source = gradient.contiguous();
    if (flat.is_meta()) return;
    c10::cuda::CUDAGuard guard(flat.device());
    const auto stream = at::cuda::getCurrentCUDAStream(flat.device().index()).stream();
    float* target = flat.mutable_data_ptr<float>() + offset;
    const auto launch = [&](auto element) {
        using T = decltype(element);
        accumulate_kernel<T><<<grid_for(n), kThreads, 0, stream>>>(
            target, reinterpret_cast<const T*>(source.const_data_ptr()), n, static_cast<float>(scale));
    };
    switch (source.scalar_type()) {
        case at::kBFloat16: launch(__nv_bfloat16{}); break;
        case at::kHalf:     launch(__half{}); break;
        case at::kFloat:    launch(0.f); break;
        default: throw std::logic_error("accumulate_gradient: unsupported gradient dtype");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void accumulate_gradients(const at::Tensor& flat, std::int64_t first_offset, const at::Tensor& first,
                          double first_scale, std::int64_t second_offset, const at::Tensor& second,
                          double second_scale) {
    // Anything but two dense gradients of one dtype on a card: one at a time.
    if (!flat.is_cuda() || first.scalar_type() != second.scalar_type() || !first.is_contiguous()
        || !second.is_contiguous() || first.numel() == 0 || second.numel() == 0) {
        accumulate_gradient(flat, first_offset, first, first_scale);
        accumulate_gradient(flat, second_offset, second, second_scale);
        return;
    }
    const auto first_n = first.numel(), second_n = second.numel();
    if (flat.dim() != 1 || flat.scalar_type() != at::kFloat || first_offset < 0 || second_offset < 0
        || first_offset > flat.numel() - first_n || second_offset > flat.numel() - second_n
        || flat.device() != first.device() || flat.device() != second.device())
        throw std::logic_error("accumulate_gradients: a gradient has no place in the flat gradient");
    c10::cuda::CUDAGuard guard(flat.device());
    const auto stream = at::cuda::getCurrentCUDAStream(flat.device().index()).stream();
    float* base = flat.mutable_data_ptr<float>();
    const auto launch = [&](auto element) {
        using T = decltype(element);
        accumulate_pair_kernel<T><<<grid_for(first_n + second_n), kThreads, 0, stream>>>(
            base + first_offset, reinterpret_cast<const T*>(first.const_data_ptr()), first_n,
            static_cast<float>(first_scale), base + second_offset,
            reinterpret_cast<const T*>(second.const_data_ptr()), second_n, static_cast<float>(second_scale));
    };
    switch (first.scalar_type()) {
        case at::kBFloat16: launch(__nv_bfloat16{}); break;
        case at::kHalf:     launch(__half{}); break;
        case at::kFloat:    launch(0.f); break;
        default: throw std::logic_error("accumulate_gradients: unsupported gradient dtype");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {

// out[n, h, w, c] = sum of grad over the ky x kx output pixels that read
// input pixel (h, w), channels-last, summed in fp32 in a fixed order.
template <typename T>
__global__ void nearest_upsample_backward_kernel(const T* grad, T* out, long long elements, int channels,
                                                 int in_h, int in_w, int ky, int kx) {
    const long long index = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    if (index >= elements) return;
    const int c = static_cast<int>(index % channels);
    long long rest = index / channels;
    const int w = static_cast<int>(rest % in_w);
    rest /= in_w;
    const int h = static_cast<int>(rest % in_h);
    const long long n = rest / in_h;
    const long long out_w = static_cast<long long>(in_w) * kx;
    const long long row0 = (n * in_h + h) * ky;      // first output row of this input pixel, over samples
    float sum = 0.f;
    for (int i = 0; i < ky; ++i)
        for (int j = 0; j < kx; ++j)
            sum = add(sum, to_f32(grad[((row0 + i) * out_w + static_cast<long long>(w) * kx + j) * channels + c]));
    out[index] = from_f32<T>(sum);
}

}  // namespace

at::Tensor nearest_upsample_backward(const at::Tensor& grad, std::int64_t in_h, std::int64_t in_w) {
    if (grad.dim() != 4 || in_h <= 0 || in_w <= 0 || grad.size(2) % in_h || grad.size(3) % in_w
        || !(grad.is_cuda() || grad.is_meta()) || !grad.is_contiguous(at::MemoryFormat::ChannelsLast))
        throw std::logic_error("nearest_upsample_backward: not a channels-last gradient of a whole-number upsample");
    const auto n = grad.size(0), c = grad.size(1);
    const auto ky = grad.size(2) / in_h, kx = grad.size(3) / in_w;
    auto out = at::empty({n, c, in_h, in_w}, grad.options(), at::MemoryFormat::ChannelsLast);
    if (grad.is_meta() || out.numel() == 0) return out;
    if (c > INT_MAX || in_h > INT_MAX || in_w > INT_MAX || ky > 64 || kx > 64)
        throw std::logic_error("nearest_upsample_backward: geometry out of range");
    c10::cuda::CUDAGuard guard(grad.device());
    const auto stream = at::cuda::getCurrentCUDAStream(grad.device().index()).stream();
    const auto elements = out.numel();
    const auto launch = [&](auto element) {
        using T = decltype(element);
        nearest_upsample_backward_kernel<T><<<grid_for(elements), kThreads, 0, stream>>>(
            reinterpret_cast<const T*>(grad.const_data_ptr()), reinterpret_cast<T*>(out.mutable_data_ptr()),
            elements, static_cast<int>(c), static_cast<int>(in_h), static_cast<int>(in_w),
            static_cast<int>(ky), static_cast<int>(kx));
    };
    switch (grad.scalar_type()) {
        case at::kBFloat16: launch(__nv_bfloat16{}); break;
        case at::kHalf:     launch(__half{}); break;
        case at::kFloat:    launch(0.f); break;
        default: throw std::logic_error("nearest_upsample_backward: unsupported gradient dtype");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace foxburrow::train
