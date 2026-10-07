#include "foxburrow/group_norm_nhwc.hpp"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/detail/IntegerDivider.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <climits>
#include <cmath>

namespace foxburrow::fused {
namespace {
constexpr int kThreads = 256;
constexpr int kTile = 4096;
template<class I> using Divider = at::cuda::detail::IntDivider<I>;
struct Moments { float mean, m2; unsigned count; };
__device__ Moments combine(Moments a, Moments b) {
    if (!b.count) return a;
    if (!a.count) return b;
    const unsigned count = a.count + b.count;
    const float delta = b.mean - a.mean;
    const float ratio = static_cast<float>(b.count) / count;
    return {a.mean + delta * ratio,
            a.m2 + b.m2 + delta * delta * (static_cast<float>(a.count) * ratio), count};
}
__device__ Moments warp_reduce(Moments value) {
    const int lane = threadIdx.x & 31;
    for (int offset = 16; offset; offset /= 2) {
        Moments other{__shfl_down_sync(0xffffffff, value.mean, offset),
                      __shfl_down_sync(0xffffffff, value.m2, offset),
                      __shfl_down_sync(0xffffffff, value.count, offset)};
        if (lane + offset < 32) value = combine(value, other);
    }
    return value;
}
__device__ Moments block_reduce(Moments value) {
    __shared__ float mean[kThreads / 32], m2[kThreads / 32];
    __shared__ unsigned count[kThreads / 32];
    value = warp_reduce(value);
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    if (!lane) { mean[warp] = value.mean; m2[warp] = value.m2; count[warp] = value.count; }
    __syncthreads();
    if (!warp) {
        value = lane < kThreads / 32 ? Moments{mean[lane], m2[lane], count[lane]} : Moments{0,0,0};
        value = warp_reduce(value);
    }
    return value;
}
template<class T> __device__ float read(T value);
template<> __device__ float read(__half value) { return __half2float(value); }
template<> __device__ float read(__nv_bfloat16 value) { return __bfloat162float(value); }
template<class T> __device__ T rounded(float value);
template<> __device__ __half rounded(float value) { return __float2half_rn(value); }
template<> __device__ __nv_bfloat16 rounded(float value) { return __float2bfloat16_rn(value); }

template<class T, class I>
__global__ void partial_moments(const T* input, float* partial,
    int64_t channels, int64_t spatial, int64_t groups, int64_t tiles,
    Divider<I> tile_div, Divider<I> group_div, Divider<I> width_div) {
    // Neighboring blocks consume neighboring channel groups of the same
    // spatial tile, so their sector reads can share L2 cache lines.
    const auto location = group_div.divmod(static_cast<I>(blockIdx.x));
    const int64_t group = location.mod;
    const auto tile_row = tile_div.divmod(location.div);
    const int64_t batch = tile_row.div, tile = tile_row.mod;
    const int64_t group_row = batch * groups + group;
    const int64_t width = channels / groups, length = spatial * width;
    const int64_t begin = tile * kTile;
    Moments moments{0,0,0};
    for (int64_t position = begin + threadIdx.x;
         position < length && position < begin + kTile; position += kThreads) {
        const auto coordinate = width_div.divmod(static_cast<I>(position));
        const int64_t pixel = coordinate.div, channel = group * width + coordinate.mod;
        const float value = read(input[(batch * spatial + pixel) * channels + channel]);
        const float delta = value - moments.mean;
        ++moments.count;
        moments.mean += delta / moments.count;
        moments.m2 += delta * (value - moments.mean);
    }
    moments = block_reduce(moments);
    if (!threadIdx.x) {
        const int64_t index = (group_row * tiles + tile) * 3;
        partial[index] = moments.mean;
        partial[index + 1] = moments.m2;
        partial[index + 2] = static_cast<float>(moments.count);
    }
}

__global__ void finish_moments(const float* partial, float* statistics,
    int64_t tiles, float eps) {
    const int64_t row = blockIdx.x;
    Moments moments{0,0,0};
    for (int64_t tile = threadIdx.x; tile < tiles; tile += kThreads) {
        const int64_t index = (row * tiles + tile) * 3;
        moments = combine(moments, {partial[index], partial[index + 1],
            static_cast<unsigned>(partial[index + 2])});
    }
    moments = block_reduce(moments);
    if (!threadIdx.x) {
        statistics[row * 2] = moments.mean;
        statistics[row * 2 + 1] = rsqrtf(moments.m2 / moments.count + eps);
    }
}

template<class T, bool Silu, class I>
__global__ void apply_norm(const T* input, const T* weight, const T* bias,
    const float* statistics, T* output, int64_t elements,
    int64_t channels, int64_t spatial, int64_t groups,
    Divider<I> channel_div, Divider<I> batch_div, Divider<I> group_div) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= elements) return;
    const int64_t channel = channel_div.mod(static_cast<I>(index));
    const int64_t batch = batch_div.div(static_cast<I>(index));
    const int64_t group = group_div.div(static_cast<I>(channel));
    const float mean = statistics[(batch * groups + group) * 2];
    const float rstd = statistics[(batch * groups + group) * 2 + 1];
    const float scale = rstd * (weight ? read(weight[channel]) : 1.0f);
    const float shift = (bias ? read(bias[channel]) : 0.0f) - mean * scale;
    const T normalized = rounded<T>(read(input[index]) * scale + shift);
    if constexpr (Silu) {
        const float value = read(normalized);
        output[index] = rounded<T>(value / (1.0f + expf(-value)));
    } else output[index] = normalized;
}

template<class T, class I>
void launch(const at::Tensor& input, const at::Tensor& weight, const at::Tensor& bias,
    at::Tensor& partial, at::Tensor& statistics, at::Tensor& output,
    int64_t groups, int64_t tiles, double eps, bool silu) {
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
    const auto n = input.size(0), c = input.size(1), spatial = input.size(2) * input.size(3);
    const auto* x = reinterpret_cast<const T*>(input.const_data_ptr());
    const auto* w = weight.defined() ? reinterpret_cast<const T*>(weight.const_data_ptr()) : nullptr;
    const auto* b = bias.defined() ? reinterpret_cast<const T*>(bias.const_data_ptr()) : nullptr;
    auto* y = reinterpret_cast<T*>(output.mutable_data_ptr());
    const Divider<I> channel_div(static_cast<I>(c)), batch_div(static_cast<I>(spatial * c));
    const Divider<I> width_div(static_cast<I>(c / groups));
    partial_moments<T,I><<<static_cast<unsigned>(n * groups * tiles), kThreads, 0, stream>>>(
        x, partial.data_ptr<float>(), c, spatial, groups, tiles,
        Divider<I>(static_cast<I>(tiles)), Divider<I>(static_cast<I>(groups)), width_div);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    finish_moments<<<static_cast<unsigned>(n * groups), kThreads, 0, stream>>>(
        partial.data_ptr<float>(), statistics.data_ptr<float>(), tiles, static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const auto blocks = static_cast<unsigned>((input.numel() + kThreads - 1) / kThreads);
    if (silu) apply_norm<T,true,I><<<blocks,kThreads,0,stream>>>(
        x,w,b,statistics.data_ptr<float>(),y,input.numel(),c,spatial,groups,
        channel_div,batch_div,width_div);
    else apply_norm<T,false,I><<<blocks,kThreads,0,stream>>>(
        x,w,b,statistics.data_ptr<float>(),y,input.numel(),c,spatial,groups,
        channel_div,batch_div,width_div);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------
// Backward: the input gradient (the affine parameters are frozen). With
//   xh = (x - mean) * rstd,  n = xh * w + b  (stored in T, as the forward
//   stores it),  g = dY * silu'(n) when SiLU is fused, else dY,  gh = g * w,
// and per (sample, group) S1 = sum gh, S2 = sum gh * xh over its m elements:
//   dX = rstd * (gh - S1 / m - xh * S2 / m).
// n is recomputed from x and the forward's statistics, so the forward keeps
// nothing but those. Three phases as the forward: per-tile sums, combine,
// apply; no block waits on another.
// ---------------------------------------------------------------------------
__device__ float block_sum(float value, float* scratch) {
    for (int offset = 16; offset; offset /= 2) value += __shfl_down_sync(0xffffffff, value, offset);
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    if (!lane) scratch[warp] = value;
    __syncthreads();
    if (!warp) {
        value = lane < kThreads / 32 ? scratch[lane] : 0.0f;
        for (int offset = 16; offset; offset /= 2) value += __shfl_down_sync(0xffffffff, value, offset);
    }
    __syncthreads();
    return value;   // valid on thread 0
}

// gh and xh of one element.
template<class T, bool Silu>
__device__ __forceinline__ void element_backward(float x, float dy, float mean, float rstd,
    float w, float b, float& gh, float& xh) {
    xh = (x - mean) * rstd;
    float g = dy;
    if constexpr (Silu) {
        const float scale = rstd * w;
        const float n = read(rounded<T>(x * scale + (b - mean * scale)));
        const float sigmoid = 1.0f / (1.0f + expf(-n));
        g *= sigmoid * (1.0f + n * (1.0f - sigmoid));
    }
    gh = g * w;
}

template<class T, bool Silu, class I>
__global__ void partial_backward_sums(const T* input, const T* grad, const T* weight, const T* bias,
    const float* statistics, float* partial,
    int64_t channels, int64_t spatial, int64_t groups, int64_t tiles,
    Divider<I> tile_div, Divider<I> group_div, Divider<I> width_div) {
    __shared__ float scratch[kThreads / 32];
    const auto location = group_div.divmod(static_cast<I>(blockIdx.x));
    const int64_t group = location.mod;
    const auto tile_row = tile_div.divmod(location.div);
    const int64_t batch = tile_row.div, tile = tile_row.mod;
    const int64_t group_row = batch * groups + group;
    const int64_t width = channels / groups, length = spatial * width;
    const int64_t begin = tile * kTile;
    const float mean = statistics[group_row * 2], rstd = statistics[group_row * 2 + 1];
    float s1 = 0.0f, s2 = 0.0f;
    for (int64_t position = begin + threadIdx.x;
         position < length && position < begin + kTile; position += kThreads) {
        const auto coordinate = width_div.divmod(static_cast<I>(position));
        const int64_t pixel = coordinate.div, channel = group * width + coordinate.mod;
        const int64_t index = (batch * spatial + pixel) * channels + channel;
        float gh, xh;
        element_backward<T, Silu>(read(input[index]), read(grad[index]), mean, rstd,
            weight ? read(weight[channel]) : 1.0f, bias ? read(bias[channel]) : 0.0f, gh, xh);
        s1 += gh;
        s2 += gh * xh;
    }
    s1 = block_sum(s1, scratch);
    s2 = block_sum(s2, scratch);
    if (!threadIdx.x) {
        const int64_t index = (group_row * tiles + tile) * 2;
        partial[index] = s1;
        partial[index + 1] = s2;
    }
}

__global__ void finish_backward_sums(const float* partial, float* sums, int64_t tiles) {
    __shared__ float scratch[kThreads / 32];
    const int64_t row = blockIdx.x;
    float s1 = 0.0f, s2 = 0.0f;
    for (int64_t tile = threadIdx.x; tile < tiles; tile += kThreads) {
        s1 += partial[(row * tiles + tile) * 2];
        s2 += partial[(row * tiles + tile) * 2 + 1];
    }
    s1 = block_sum(s1, scratch);
    s2 = block_sum(s2, scratch);
    if (!threadIdx.x) {
        sums[row * 2] = s1;
        sums[row * 2 + 1] = s2;
    }
}

template<class T, bool Silu, class I>
__global__ void apply_backward(const T* input, const T* grad, const T* weight, const T* bias,
    const float* statistics, const float* sums, T* output, int64_t elements,
    int64_t channels, int64_t groups, float group_elements,
    Divider<I> channel_div, Divider<I> batch_div, Divider<I> group_div) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= elements) return;
    const int64_t channel = channel_div.mod(static_cast<I>(index));
    const int64_t batch = batch_div.div(static_cast<I>(index));
    const int64_t group = group_div.div(static_cast<I>(channel));
    const int64_t row = batch * groups + group;
    const float mean = statistics[row * 2], rstd = statistics[row * 2 + 1];
    float gh, xh;
    element_backward<T, Silu>(read(input[index]), read(grad[index]), mean, rstd,
        weight ? read(weight[channel]) : 1.0f, bias ? read(bias[channel]) : 0.0f, gh, xh);
    output[index] = rounded<T>(rstd * (gh - sums[row * 2] / group_elements
                                       - xh * sums[row * 2 + 1] / group_elements));
}

template<class T, class I>
void launch_backward(const at::Tensor& input, const at::Tensor& grad, const at::Tensor& weight,
    const at::Tensor& bias, const at::Tensor& statistics, at::Tensor& partial, at::Tensor& sums,
    at::Tensor& output, int64_t groups, int64_t tiles, bool silu) {
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
    const auto n = input.size(0), c = input.size(1), spatial = input.size(2) * input.size(3);
    const auto* x = reinterpret_cast<const T*>(input.const_data_ptr());
    const auto* dy = reinterpret_cast<const T*>(grad.const_data_ptr());
    const auto* w = weight.defined() ? reinterpret_cast<const T*>(weight.const_data_ptr()) : nullptr;
    const auto* b = bias.defined() ? reinterpret_cast<const T*>(bias.const_data_ptr()) : nullptr;
    auto* out = reinterpret_cast<T*>(output.mutable_data_ptr());
    const auto* stats = statistics.const_data_ptr<float>();
    const Divider<I> channel_div(static_cast<I>(c)), batch_div(static_cast<I>(spatial * c));
    const Divider<I> width_div(static_cast<I>(c / groups));
    const Divider<I> tile_div(static_cast<I>(tiles)), group_div(static_cast<I>(groups));
    const auto tile_blocks = static_cast<unsigned>(n * groups * tiles);
    if (silu) partial_backward_sums<T,true,I><<<tile_blocks, kThreads, 0, stream>>>(
        x, dy, w, b, stats, partial.data_ptr<float>(), c, spatial, groups, tiles, tile_div, group_div, width_div);
    else partial_backward_sums<T,false,I><<<tile_blocks, kThreads, 0, stream>>>(
        x, dy, w, b, stats, partial.data_ptr<float>(), c, spatial, groups, tiles, tile_div, group_div, width_div);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    finish_backward_sums<<<static_cast<unsigned>(n * groups), kThreads, 0, stream>>>(
        partial.data_ptr<float>(), sums.data_ptr<float>(), tiles);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const auto blocks = static_cast<unsigned>((input.numel() + kThreads - 1) / kThreads);
    const auto group_elements = static_cast<float>(spatial * (c / groups));
    if (silu) apply_backward<T,true,I><<<blocks, kThreads, 0, stream>>>(
        x, dy, w, b, stats, sums.data_ptr<float>(), out, input.numel(), c, groups, group_elements,
        channel_div, batch_div, width_div);
    else apply_backward<T,false,I><<<blocks, kThreads, 0, stream>>>(
        x, dy, w, b, stats, sums.data_ptr<float>(), out, input.numel(), c, groups, group_elements,
        channel_div, batch_div, width_div);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}

at::Tensor group_norm_nhwc_backward(const at::Tensor& input, const at::Tensor& weight,
    const at::Tensor& bias, const at::Tensor& statistics, const at::Tensor& grad,
    int64_t groups, bool silu) {
    TORCH_CHECK((input.is_cuda() || input.is_meta()) && input.dim() == 4 &&
        input.is_contiguous(at::MemoryFormat::ChannelsLast) &&
        (input.scalar_type() == at::kHalf || input.scalar_type() == at::kBFloat16) &&
        grad.sizes() == input.sizes(),
        "NHWC group norm backward requires the forward's channels-last input and a gradient of its shape");
    const auto n = input.size(0), c = input.size(1), spatial = input.size(2) * input.size(3);
    const auto length = spatial * (c / groups), tiles = (length + kTile - 1) / kTile;
    const auto upstream = grad.to(input.scalar_type()).contiguous(at::MemoryFormat::ChannelsLast);
    auto partial = at::empty({n, groups, tiles, 2}, input.options().dtype(at::kFloat));
    auto sums = at::empty({n, groups, 2}, input.options().dtype(at::kFloat));
    auto output = at::empty_like(input, input.options(), at::MemoryFormat::ChannelsLast);
    if (input.is_meta()) return output;
    TORCH_CHECK(statistics.numel() == n * groups * 2 && statistics.scalar_type() == at::kFloat,
        "NHWC group norm backward: statistics do not belong to this input");
    c10::cuda::CUDAGuard guard(input.device());
    const bool narrow = input.numel() <= INT_MAX;
    if (input.scalar_type() == at::kHalf) {
        if (narrow) launch_backward<__half,unsigned>(input,upstream,weight,bias,statistics,partial,sums,output,groups,tiles,silu);
        else launch_backward<__half,int64_t>(input,upstream,weight,bias,statistics,partial,sums,output,groups,tiles,silu);
    } else {
        if (narrow) launch_backward<__nv_bfloat16,unsigned>(input,upstream,weight,bias,statistics,partial,sums,output,groups,tiles,silu);
        else launch_backward<__nv_bfloat16,int64_t>(input,upstream,weight,bias,statistics,partial,sums,output,groups,tiles,silu);
    }
    return output;
}

at::Tensor group_norm_nhwc(const at::Tensor& input, const at::Tensor& weight,
    const at::Tensor& bias, int64_t groups, double eps, bool silu, at::Tensor* statistics_out) {
    TORCH_CHECK((input.is_cuda() || input.is_meta()) && input.dim() == 4 &&
        input.is_contiguous(at::MemoryFormat::ChannelsLast) &&
        (input.scalar_type() == at::kHalf || input.scalar_type() == at::kBFloat16),
        "NHWC group norm requires rank-four CUDA/meta FP16/BF16 channels-last input");
    const auto n = input.size(0), c = input.size(1), spatial = input.size(2) * input.size(3);
    TORCH_CHECK(n > 0 && c > 0 && spatial > 0 && groups > 0 && c % groups == 0,
        "invalid NHWC group norm geometry");
    const auto length = spatial * (c / groups), tiles = (length + kTile - 1) / kTile;
    TORCH_CHECK(length <= UINT_MAX && n * groups * tiles <= INT_MAX &&
        (input.numel() + kThreads - 1) / kThreads <= INT_MAX,
        "NHWC group norm geometry exceeds kernel index range");
    for (const auto& parameter : {weight, bias})
        TORCH_CHECK(!parameter.defined() || (parameter.device() == input.device() &&
            parameter.scalar_type() == input.scalar_type() && parameter.numel() == c &&
            parameter.is_contiguous()), "invalid NHWC group norm affine parameter");
    auto partial = at::empty({n, groups, tiles, 3}, input.options().dtype(at::kFloat));
    auto statistics = at::empty({n, groups, 2}, input.options().dtype(at::kFloat));
    auto output = at::empty_like(input, input.options(), at::MemoryFormat::ChannelsLast);
    if (statistics_out) *statistics_out = statistics;
    if (input.is_meta()) return output;
    c10::cuda::CUDAGuard guard(input.device());
    // The fast divider's documented dividend bound is INT_MAX, not UINT_MAX.
    // Larger tensors keep exact 64-bit indexing rather than truncate coordinates.
    const bool narrow = input.numel() <= INT_MAX;
    if (input.scalar_type() == at::kHalf) {
        if (narrow) launch<__half,unsigned>(input,weight,bias,partial,statistics,output,groups,tiles,eps,silu);
        else launch<__half,int64_t>(input,weight,bias,partial,statistics,output,groups,tiles,eps,silu);
    } else {
        if (narrow) launch<__nv_bfloat16,unsigned>(input,weight,bias,partial,statistics,output,groups,tiles,eps,silu);
        else launch<__nv_bfloat16,int64_t>(input,weight,bias,partial,statistics,output,groups,tiles,eps,silu);
    }
    return output;
}
}
