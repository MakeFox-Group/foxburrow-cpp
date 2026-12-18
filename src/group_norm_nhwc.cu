#include "foxburrow/plan_access.hpp"
#include "foxburrow/group_norm_nhwc.hpp"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/detail/IntegerDivider.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <climits>
#include <cmath>
#include <map>
#include <mutex>
#include <utility>

// Forward and backward each have three phases -- per-tile sums, the tiles of
// a (sample, group) combined, the elementwise pass -- written once as device
// functions and run in one of three ways (K-1):
//   tiles        three launches, any geometry;
//   block        one launch, one block per (sample, group), when a group is a
//                single tile: the phases are separated by a block barrier;
//   cooperative  one launch for any geometry the card can hold co-resident:
//                the phases are separated by a grid barrier.
// The arithmetic and the order of every sum are the same in all three, so
// they give the same bits.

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
    // (A caller may run this again, or another reduction, in the same block.)
    __syncthreads();
    return value;
}
template<class T> __device__ float read(T value);
template<> __device__ float read(__half value) { return __half2float(value); }
template<> __device__ float read(__nv_bfloat16 value) { return __bfloat162float(value); }
template<class T> __device__ T rounded(float value);
template<> __device__ __half rounded(float value) { return __float2half_rn(value); }
template<> __device__ __nv_bfloat16 rounded(float value) { return __float2bfloat16_rn(value); }

// The geometry every phase reads.
template<class I>
struct Geometry {
    int64_t channels, spatial, groups, tiles, elements;
    Divider<I> tile_div, group_div, width_div, channel_div, batch_div;
};

// Phase 1 of the forward: the moments of tile `item` of its (sample, group),
// by this block's threads. `item` runs over [n * tiles * groups).
template<class T, class I>
__device__ __forceinline__ void tile_moments(const T* input, float* partial, int64_t item,
                                             const Geometry<I>& g) {
    // Neighboring blocks consume neighboring channel groups of the same
    // spatial tile, so their sector reads can share L2 cache lines.
    const auto location = g.group_div.divmod(static_cast<I>(item));
    const int64_t group = location.mod;
    const auto tile_row = g.tile_div.divmod(location.div);
    const int64_t batch = tile_row.div, tile = tile_row.mod;
    const int64_t group_row = batch * g.groups + group;
    const int64_t width = g.channels / g.groups, length = g.spatial * width;
    const int64_t begin = tile * kTile;
    Moments moments{0,0,0};
    for (int64_t position = begin + threadIdx.x;
         position < length && position < begin + kTile; position += kThreads) {
        const auto coordinate = g.width_div.divmod(static_cast<I>(position));
        const int64_t pixel = coordinate.div, channel = group * width + coordinate.mod;
        const float value = read(input[(batch * g.spatial + pixel) * g.channels + channel]);
        const float delta = value - moments.mean;
        ++moments.count;
        moments.mean += delta / moments.count;
        moments.m2 += delta * (value - moments.mean);
    }
    moments = block_reduce(moments);
    if (!threadIdx.x) {
        const int64_t index = (group_row * g.tiles + tile) * 3;
        partial[index] = moments.mean;
        partial[index + 1] = moments.m2;
        partial[index + 2] = static_cast<float>(moments.count);
    }
}

// Phase 2: the tiles of (sample, group) `row` combined into its mean and
// reciprocal deviation.
__device__ __forceinline__ void finish_row(const float* partial, float* statistics, int64_t row,
                                           int64_t tiles, float eps) {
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

// Phase 3: one element.
template<class T, bool Silu, class I>
__device__ __forceinline__ void apply_element(const T* input, const T* weight, const T* bias,
    const float* statistics, T* output, int64_t index, const Geometry<I>& g) {
    const int64_t channel = g.channel_div.mod(static_cast<I>(index));
    const int64_t batch = g.batch_div.div(static_cast<I>(index));
    const int64_t group = g.width_div.div(static_cast<I>(channel));
    const float mean = statistics[(batch * g.groups + group) * 2];
    const float rstd = statistics[(batch * g.groups + group) * 2 + 1];
    const float scale = rstd * (weight ? read(weight[channel]) : 1.0f);
    const float shift = (bias ? read(bias[channel]) : 0.0f) - mean * scale;
    const T normalized = rounded<T>(read(input[index]) * scale + shift);
    if constexpr (Silu) {
        const float value = read(normalized);
        output[index] = rounded<T>(value / (1.0f + expf(-value)));
    } else output[index] = normalized;
}

template<class T, class I>
__global__ void partial_moments(const T* input, float* partial, Geometry<I> g) {
    tile_moments<T, I>(input, partial, blockIdx.x, g);
}

__global__ void finish_moments(const float* partial, float* statistics, int64_t tiles, float eps) {
    finish_row(partial, statistics, blockIdx.x, tiles, eps);
}

template<class T, bool Silu, class I>
__global__ void apply_norm(const T* input, const T* weight, const T* bias,
    const float* statistics, T* output, Geometry<I> g) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= g.elements) return;
    apply_element<T, Silu, I>(input, weight, bias, statistics, output, index, g);
}

// One block per (sample, group) whose elements are one tile: all three phases
// in the block, which then applies to the elements it summed.
template<class T, bool Silu, class I>
__global__ void norm_block(const T* input, const T* weight, const T* bias, float* partial,
    float* statistics, T* output, Geometry<I> g, float eps) {
    tile_moments<T, I>(input, partial, blockIdx.x, g);      // tiles == 1: item == group row order below
    __syncthreads();
    // (With one tile the items are [batch][group]: the item is the row.)
    const auto location = g.group_div.divmod(static_cast<I>(blockIdx.x));
    const int64_t group = location.mod, batch = location.div;
    const int64_t row = batch * g.groups + group;
    finish_row(partial, statistics, row, 1, eps);
    __syncthreads();
    const int64_t width = g.channels / g.groups, length = g.spatial * width;
    for (int64_t position = threadIdx.x; position < length; position += kThreads) {
        const auto coordinate = g.width_div.divmod(static_cast<I>(position));
        const int64_t pixel = coordinate.div, channel = group * width + coordinate.mod;
        apply_element<T, Silu, I>(input, weight, bias, statistics, output,
                                  (batch * g.spatial + pixel) * g.channels + channel, g);
    }
}

// One launch for any geometry: every block takes its share of each phase and
// the grid meets between them.
template<class T, bool Silu, class I>
__global__ void norm_cooperative(const T* input, const T* weight, const T* bias, float* partial,
    float* statistics, T* output, Geometry<I> g, int64_t rows, float eps) {
    auto grid = cooperative_groups::this_grid();
    for (int64_t item = blockIdx.x; item < rows * g.tiles; item += gridDim.x)
        tile_moments<T, I>(input, partial, item, g);
    grid.sync();
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x)
        finish_row(partial, statistics, row, g.tiles, eps);
    grid.sync();
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; index < g.elements;
         index += static_cast<int64_t>(gridDim.x) * kThreads)
        apply_element<T, Silu, I>(input, weight, bias, statistics, output, index, g);
}

// ---------------------------------------------------------------------------
// Backward: the input gradient (the affine parameters are frozen). With
//   xh = (x - mean) * rstd,  n = xh * w + b  (stored in T, as the forward
//   stores it),  g = dY * silu'(n) when SiLU is fused, else dY,  gh = g * w,
// and per (sample, group) S1 = sum gh, S2 = sum gh * xh over its m elements:
//   dX = rstd * (gh - S1 / m - xh * S2 / m).
// n is recomputed from x and the forward's statistics, so the forward keeps
// nothing but those. Three phases as the forward: per-tile sums, combine,
// apply.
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
__device__ __forceinline__ void tile_backward_sums(const T* input, const T* grad, const T* weight,
    const T* bias, const float* statistics, float* partial, int64_t item, const Geometry<I>& g,
    float* scratch) {
    const auto location = g.group_div.divmod(static_cast<I>(item));
    const int64_t group = location.mod;
    const auto tile_row = g.tile_div.divmod(location.div);
    const int64_t batch = tile_row.div, tile = tile_row.mod;
    const int64_t group_row = batch * g.groups + group;
    const int64_t width = g.channels / g.groups, length = g.spatial * width;
    const int64_t begin = tile * kTile;
    const float mean = statistics[group_row * 2], rstd = statistics[group_row * 2 + 1];
    float s1 = 0.0f, s2 = 0.0f;
    for (int64_t position = begin + threadIdx.x;
         position < length && position < begin + kTile; position += kThreads) {
        const auto coordinate = g.width_div.divmod(static_cast<I>(position));
        const int64_t pixel = coordinate.div, channel = group * width + coordinate.mod;
        const int64_t index = (batch * g.spatial + pixel) * g.channels + channel;
        float gh, xh;
        element_backward<T, Silu>(read(input[index]), read(grad[index]), mean, rstd,
            weight ? read(weight[channel]) : 1.0f, bias ? read(bias[channel]) : 0.0f, gh, xh);
        s1 += gh;
        s2 += gh * xh;
    }
    s1 = block_sum(s1, scratch);
    s2 = block_sum(s2, scratch);
    if (!threadIdx.x) {
        const int64_t index = (group_row * g.tiles + tile) * 2;
        partial[index] = s1;
        partial[index + 1] = s2;
    }
}

__device__ __forceinline__ void finish_backward_row(const float* partial, float* sums, int64_t row,
                                                    int64_t tiles, float* scratch) {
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
__device__ __forceinline__ void apply_backward_element(const T* input, const T* grad, const T* weight,
    const T* bias, const float* statistics, const float* sums, T* output, int64_t index,
    float group_elements, const Geometry<I>& g) {
    const int64_t channel = g.channel_div.mod(static_cast<I>(index));
    const int64_t batch = g.batch_div.div(static_cast<I>(index));
    const int64_t group = g.width_div.div(static_cast<I>(channel));
    const int64_t row = batch * g.groups + group;
    const float mean = statistics[row * 2], rstd = statistics[row * 2 + 1];
    float gh, xh;
    element_backward<T, Silu>(read(input[index]), read(grad[index]), mean, rstd,
        weight ? read(weight[channel]) : 1.0f, bias ? read(bias[channel]) : 0.0f, gh, xh);
    output[index] = rounded<T>(rstd * (gh - sums[row * 2] / group_elements
                                       - xh * sums[row * 2 + 1] / group_elements));
}

template<class T, bool Silu, class I>
__global__ void partial_backward_sums(const T* input, const T* grad, const T* weight, const T* bias,
    const float* statistics, float* partial, Geometry<I> g) {
    __shared__ float scratch[kThreads / 32];
    tile_backward_sums<T, Silu, I>(input, grad, weight, bias, statistics, partial, blockIdx.x, g, scratch);
}

__global__ void finish_backward_sums(const float* partial, float* sums, int64_t tiles) {
    __shared__ float scratch[kThreads / 32];
    finish_backward_row(partial, sums, blockIdx.x, tiles, scratch);
}

template<class T, bool Silu, class I>
__global__ void apply_backward(const T* input, const T* grad, const T* weight, const T* bias,
    const float* statistics, const float* sums, T* output, float group_elements, Geometry<I> g) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= g.elements) return;
    apply_backward_element<T, Silu, I>(input, grad, weight, bias, statistics, sums, output, index,
                                       group_elements, g);
}

template<class T, bool Silu, class I>
__global__ void backward_block(const T* input, const T* grad, const T* weight, const T* bias,
    const float* statistics, float* partial, float* sums, T* output, float group_elements, Geometry<I> g) {
    __shared__ float scratch[kThreads / 32];
    tile_backward_sums<T, Silu, I>(input, grad, weight, bias, statistics, partial, blockIdx.x, g, scratch);
    __syncthreads();
    const auto location = g.group_div.divmod(static_cast<I>(blockIdx.x));
    const int64_t group = location.mod, batch = location.div;
    finish_backward_row(partial, sums, batch * g.groups + group, 1, scratch);
    __syncthreads();
    const int64_t width = g.channels / g.groups, length = g.spatial * width;
    for (int64_t position = threadIdx.x; position < length; position += kThreads) {
        const auto coordinate = g.width_div.divmod(static_cast<I>(position));
        const int64_t pixel = coordinate.div, channel = group * width + coordinate.mod;
        apply_backward_element<T, Silu, I>(input, grad, weight, bias, statistics, sums, output,
            (batch * g.spatial + pixel) * g.channels + channel, group_elements, g);
    }
}

template<class T, bool Silu, class I>
__global__ void backward_cooperative(const T* input, const T* grad, const T* weight, const T* bias,
    const float* statistics, float* partial, float* sums, T* output, float group_elements,
    Geometry<I> g, int64_t rows) {
    __shared__ float scratch[kThreads / 32];
    auto grid = cooperative_groups::this_grid();
    for (int64_t item = blockIdx.x; item < rows * g.tiles; item += gridDim.x)
        tile_backward_sums<T, Silu, I>(input, grad, weight, bias, statistics, partial, item, g, scratch);
    grid.sync();
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x)
        finish_backward_row(partial, sums, row, g.tiles, scratch);
    grid.sync();
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; index < g.elements;
         index += static_cast<int64_t>(gridDim.x) * kThreads)
        apply_backward_element<T, Silu, I>(input, grad, weight, bias, statistics, sums, output, index,
                                           group_elements, g);
}

// ---------------------------------------------------------------------------
// FP8 output (group_norm_silu_nhwc_fp8): the same normalization and SiLU, written as e4m3
// with one per-tensor scale, for a convolution that reads e4m3 (sdxl_fp8_gemm_kernels.cuh).
// The scale must be known before any element is written, and a pass that measured the
// output first would read the input twice. Instead the moments pass also keeps each tile's
// input min and max, and the statistics pass turns a (sample, group)'s input range into a
// bound on its outputs: per channel the affine maps [min, max] onto an interval, and SiLU's
// largest magnitude on an interval is at an end or at its minimum (-0.2785 at -1.2785),
// rounded to T as the values are stored. The largest bound over all rows (atomicMax on the
// float bits; the bound is >= 0) is the tensor's, so scale = bound / 448 >= the stored
// amax / 448: nothing saturates (to the last bit of the fp32 divide, which the saturating
// conversion rounds to 448, as round-to-nearest would), and e4m3's precision is relative, so
// the margin costs no precision above the subnormal range.
// ---------------------------------------------------------------------------
template<class T, class I>
__global__ void partial_moments_bounds(const T* input, float* partial, Geometry<I> g) {
    __shared__ float lo[kThreads / 32], hi[kThreads / 32];
    const auto location = g.group_div.divmod(static_cast<I>(blockIdx.x));
    const int64_t group = location.mod;
    const auto tile_row = g.tile_div.divmod(location.div);
    const int64_t batch = tile_row.div, tile = tile_row.mod;
    const int64_t group_row = batch * g.groups + group;
    const int64_t width = g.channels / g.groups, length = g.spatial * width;
    const int64_t begin = tile * kTile;
    Moments moments{0,0,0};
    float low = INFINITY, high = -INFINITY;
    for (int64_t position = begin + threadIdx.x;
         position < length && position < begin + kTile; position += kThreads) {
        const auto coordinate = g.width_div.divmod(static_cast<I>(position));
        const int64_t pixel = coordinate.div, channel = group * width + coordinate.mod;
        const float value = read(input[(batch * g.spatial + pixel) * g.channels + channel]);
        const float delta = value - moments.mean;
        ++moments.count;
        moments.mean += delta / moments.count;
        moments.m2 += delta * (value - moments.mean);
        low = fminf(low, value);
        high = fmaxf(high, value);
    }
    moments = block_reduce(moments);
    for (int offset = 16; offset; offset /= 2) {
        low = fminf(low, __shfl_down_sync(0xffffffff, low, offset));
        high = fmaxf(high, __shfl_down_sync(0xffffffff, high, offset));
    }
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    if (!lane) { lo[warp] = low; hi[warp] = high; }
    __syncthreads();
    if (!threadIdx.x) {
        for (int w = 1; w < kThreads / 32; ++w) { low = fminf(low, lo[w]); high = fmaxf(high, hi[w]); }
        const int64_t index = (group_row * g.tiles + tile) * 5;
        partial[index] = moments.mean;
        partial[index + 1] = moments.m2;
        partial[index + 2] = static_cast<float>(moments.count);
        partial[index + 3] = low;
        partial[index + 4] = high;
    }
}

__device__ __forceinline__ float silu_magnitude_bound(float lo, float hi) {
    const auto silu = [](float v) { return v / (1.0f + expf(-v)); };
    float bound = fmaxf(fabsf(silu(lo)), fabsf(silu(hi)));
    if (lo < -1.2784645f && hi > -1.2784645f) bound = fmaxf(bound, 0.2784645f);
    return bound;
}

template<class T, class I>
__global__ void finish_moments_bounds(const float* partial, float* statistics, const T* weight, const T* bias,
    unsigned* amax_bits, int64_t tiles, float eps, Geometry<I> g) {
    __shared__ float scratch_lo[kThreads / 32], scratch_hi[kThreads / 32], shared_stat[4];
    const int64_t row = blockIdx.x;
    Moments moments{0,0,0};
    float low = INFINITY, high = -INFINITY;
    for (int64_t tile = threadIdx.x; tile < tiles; tile += kThreads) {
        const int64_t index = (row * tiles + tile) * 5;
        moments = combine(moments, {partial[index], partial[index + 1], static_cast<unsigned>(partial[index + 2])});
        low = fminf(low, partial[index + 3]);
        high = fmaxf(high, partial[index + 4]);
    }
    moments = block_reduce(moments);
    for (int offset = 16; offset; offset /= 2) {
        low = fminf(low, __shfl_down_sync(0xffffffff, low, offset));
        high = fmaxf(high, __shfl_down_sync(0xffffffff, high, offset));
    }
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    if (!lane) { scratch_lo[warp] = low; scratch_hi[warp] = high; }
    __syncthreads();
    if (!threadIdx.x) {
        for (int w = 1; w < kThreads / 32; ++w) { low = fminf(low, scratch_lo[w]); high = fmaxf(high, scratch_hi[w]); }
        const float rstd = rsqrtf(moments.m2 / moments.count + eps);
        statistics[row * 2] = moments.mean;
        statistics[row * 2 + 1] = rstd;
        shared_stat[0] = moments.mean; shared_stat[1] = rstd; shared_stat[2] = low; shared_stat[3] = high;
    }
    __syncthreads();
    const float mean = shared_stat[0], rstd = shared_stat[1];
    low = shared_stat[2]; high = shared_stat[3];
    // This (sample, group)'s channels: the affine of [low, high], rounded as the normalized
    // value is stored, then SiLU's largest magnitude on the result.
    const int64_t group = row % g.groups, width = g.channels / g.groups;
    float bound = 0.0f;
    for (int64_t j = threadIdx.x; j < width; j += kThreads) {
        const int64_t channel = group * width + j;
        const float scale = rstd * (weight ? read(weight[channel]) : 1.0f);
        const float shift = (bias ? read(bias[channel]) : 0.0f) - mean * scale;
        const float a = read(rounded<T>(low * scale + shift)), b = read(rounded<T>(high * scale + shift));
        // (Rounded as the SiLU value is stored: rounding is monotone, so the rounded
        // largest magnitude bounds every rounded value -- given that the fp32 SiLU is
        // monotone across the stored inputs, which sit on T's grid, far coarser than the
        // ulp or so of error in expf and the divide. The saturating conversion clamps
        // regardless.)
        bound = fmaxf(bound, read(rounded<T>(silu_magnitude_bound(fminf(a, b), fmaxf(a, b)))));
    }
    for (int offset = 16; offset; offset /= 2) bound = fmaxf(bound, __shfl_down_sync(0xffffffff, bound, offset));
    if (!lane) scratch_hi[warp] = bound;
    __syncthreads();
    if (!threadIdx.x) {
        for (int w = 1; w < kThreads / 32; ++w) bound = fmaxf(bound, scratch_hi[w]);
        if (!isfinite(bound)) bound = 448.0f * 65504.0f;   // a non-finite input: saturate, never poison
        atomicMax(amax_bits, __float_as_uint(bound));
    }
}

// INT8: s8 output instead, value / scale rounded to nearest even, scale = bound / 127 (the
// symmetric range, so a convolution's zero padding is the value 0).
template<class T, class I, bool INT8 = false>
__global__ void apply_norm_silu_fp8(const T* input, const T* weight, const T* bias, const float* statistics,
    const unsigned* amax_bits, uint8_t* output, float* out_scale, Geometry<I> g) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const float amax = __uint_as_float(*amax_bits);
    const float scale = amax > 0.0f ? amax / (INT8 ? 127.0f : 448.0f) : 1.0f;
    if (index == 0) *out_scale = scale;
    if (index >= g.elements) return;
    const int64_t channel = g.channel_div.mod(static_cast<I>(index));
    const int64_t batch = g.batch_div.div(static_cast<I>(index));
    const int64_t group = g.width_div.div(static_cast<I>(channel));
    const float mean = statistics[(batch * g.groups + group) * 2];
    const float rstd = statistics[(batch * g.groups + group) * 2 + 1];
    const float s = rstd * (weight ? read(weight[channel]) : 1.0f);
    const float shift = (bias ? read(bias[channel]) : 0.0f) - mean * s;
    // As apply_element stores it: the normalized value and its SiLU each rounded to T.
    const float normalized = read(rounded<T>(read(input[index]) * s + shift));
    const float value = read(rounded<T>(normalized / (1.0f + expf(-normalized))));
    if constexpr (INT8) {
        // (s8 has no NaN: a NaN value is stored as 0, explicitly -- fmaxf would make it -127.
        // The bound keeps |value / scale| <= 127 up to the divide's last bit.)
        const float units = value / scale;
        const int q = units != units ? 0 : __float2int_rn(fminf(fmaxf(units, -127.0f), 127.0f));
        output[index] = static_cast<uint8_t>(static_cast<int8_t>(q));
    } else {
        output[index] = __nv_cvt_float_to_fp8(value / scale, __NV_SATFINITE, __NV_E4M3);
    }
}

template<class I>
Geometry<I> geometry_of(const at::Tensor& input, int64_t groups, int64_t tiles) {
    const auto c = fb::launch_size(input, 1), spatial = fb::launch_size(input, 2) * fb::launch_size(input, 3);
    return {c, spatial, groups, tiles, fb::launch_numel(input),
            Divider<I>(static_cast<I>(tiles)), Divider<I>(static_cast<I>(groups)),
            Divider<I>(static_cast<I>(c / groups)), Divider<I>(static_cast<I>(c)),
            Divider<I>(static_cast<I>(spatial * c))};
}

// How many blocks of `kernel` the card runs at once: the largest grid a
// cooperative launch of it may have. Found once per kernel and card.
unsigned cooperative_grid(const void* kernel, int device) {
    static std::mutex mu;
    static std::map<std::pair<const void*, int>, unsigned> known;
    std::lock_guard lock(mu);
    const auto found = known.find({kernel, device});
    if (found != known.end()) return found->second;
    int per_processor = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_processor, kernel, kThreads, 0));
    const auto blocks = static_cast<unsigned>(std::max(0, per_processor))
        * static_cast<unsigned>(at::cuda::getDeviceProperties(device)->multiProcessorCount);
    known.emplace(std::pair<const void*, int>{kernel, device}, blocks);
    return blocks;
}

// The form a call takes when it names none: one block per group where a
// group is one tile, else the three launches. (The cooperative form is taken
// only by a caller that asks for it: its grid must be co-resident on the
// card, which a card running several lanes does not promise.)
GroupNormLaunch resolve(GroupNormLaunch form, int64_t tiles) {
    if (form != GroupNormLaunch::Automatic) return form;
    return tiles == 1 ? GroupNormLaunch::Block : GroupNormLaunch::Tiles;
}

template<class T, class I>
void launch(const at::Tensor& input, const at::Tensor& weight, const at::Tensor& bias,
    at::Tensor& partial, at::Tensor& statistics, at::Tensor& output,
    int64_t groups, int64_t tiles, double eps, bool silu, GroupNormLaunch form) {
    const auto device = static_cast<int>(input.get_device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
    const auto n = fb::launch_size(input, 0);
    const auto* x = reinterpret_cast<const T*>(input.const_data_ptr());
    const auto* w = weight.defined() ? reinterpret_cast<const T*>(weight.const_data_ptr()) : nullptr;
    const auto* b = bias.defined() ? reinterpret_cast<const T*>(bias.const_data_ptr()) : nullptr;
    auto* y = reinterpret_cast<T*>(output.mutable_data_ptr());
    auto* part = partial.data_ptr<float>();
    auto* stats = statistics.data_ptr<float>();
    auto g = geometry_of<I>(input, groups, tiles);
    auto e = static_cast<float>(eps);
    int64_t rows = n * groups;
    form = resolve(form, tiles);
    if (form == GroupNormLaunch::Block) {
        TORCH_CHECK(tiles == 1, "NHWC group norm: the block form needs groups of one tile");
        if (silu) norm_block<T,true,I><<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(x,w,b,part,stats,y,g,e);
        else norm_block<T,false,I><<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(x,w,b,part,stats,y,g,e);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }
    if (form == GroupNormLaunch::Cooperative) {
        void* kernel = silu ? reinterpret_cast<void*>(&norm_cooperative<T,true,I>)
                            : reinterpret_cast<void*>(&norm_cooperative<T,false,I>);
        const auto wanted = static_cast<unsigned>((fb::launch_numel(input) + kThreads - 1) / kThreads);
        const auto blocks = std::min(wanted, cooperative_grid(kernel, device));
        if (blocks > 0) {
            void* arguments[] = {&x, &w, &b, &part, &stats, &y, &g, &rows, &e};
            C10_CUDA_CHECK(cudaLaunchCooperativeKernel(kernel, dim3(blocks), dim3(kThreads), arguments, 0, stream));
            return;
        }
        // (No block of it fits the card: the three launches.)
    }
    partial_moments<T,I><<<static_cast<unsigned>(rows * tiles), kThreads, 0, stream>>>(x, part, g);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    finish_moments<<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(part, stats, tiles, e);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const auto blocks = static_cast<unsigned>((fb::launch_numel(input) + kThreads - 1) / kThreads);
    if (silu) apply_norm<T,true,I><<<blocks,kThreads,0,stream>>>(x,w,b,stats,y,g);
    else apply_norm<T,false,I><<<blocks,kThreads,0,stream>>>(x,w,b,stats,y,g);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template<class T, class I>
void launch_backward(const at::Tensor& input, const at::Tensor& grad, const at::Tensor& weight,
    const at::Tensor& bias, const at::Tensor& statistics, at::Tensor& partial, at::Tensor& sums,
    at::Tensor& output, int64_t groups, int64_t tiles, bool silu, GroupNormLaunch form) {
    const auto device = static_cast<int>(input.get_device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
    const auto n = fb::launch_size(input, 0), c = fb::launch_size(input, 1);
    const auto spatial = fb::launch_size(input, 2) * fb::launch_size(input, 3);
    const auto* x = reinterpret_cast<const T*>(input.const_data_ptr());
    const auto* dy = reinterpret_cast<const T*>(grad.const_data_ptr());
    const auto* w = weight.defined() ? reinterpret_cast<const T*>(weight.const_data_ptr()) : nullptr;
    const auto* b = bias.defined() ? reinterpret_cast<const T*>(bias.const_data_ptr()) : nullptr;
    auto* out = reinterpret_cast<T*>(output.mutable_data_ptr());
    const auto* stats = statistics.const_data_ptr<float>();
    auto* part = partial.data_ptr<float>();
    auto* sum = sums.data_ptr<float>();
    auto g = geometry_of<I>(input, groups, tiles);
    auto group_elements = static_cast<float>(spatial * (c / groups));
    int64_t rows = n * groups;
    form = resolve(form, tiles);
    if (form == GroupNormLaunch::Block) {
        TORCH_CHECK(tiles == 1, "NHWC group norm backward: the block form needs groups of one tile");
        if (silu) backward_block<T,true,I><<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(
            x, dy, w, b, stats, part, sum, out, group_elements, g);
        else backward_block<T,false,I><<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(
            x, dy, w, b, stats, part, sum, out, group_elements, g);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }
    if (form == GroupNormLaunch::Cooperative) {
        void* kernel = silu ? reinterpret_cast<void*>(&backward_cooperative<T,true,I>)
                            : reinterpret_cast<void*>(&backward_cooperative<T,false,I>);
        const auto wanted = static_cast<unsigned>((fb::launch_numel(input) + kThreads - 1) / kThreads);
        const auto blocks = std::min(wanted, cooperative_grid(kernel, device));
        if (blocks > 0) {
            void* arguments[] = {&x, &dy, &w, &b, &stats, &part, &sum, &out, &group_elements, &g, &rows};
            C10_CUDA_CHECK(cudaLaunchCooperativeKernel(kernel, dim3(blocks), dim3(kThreads), arguments, 0, stream));
            return;
        }
    }
    const auto tile_blocks = static_cast<unsigned>(rows * tiles);
    if (silu) partial_backward_sums<T,true,I><<<tile_blocks, kThreads, 0, stream>>>(x, dy, w, b, stats, part, g);
    else partial_backward_sums<T,false,I><<<tile_blocks, kThreads, 0, stream>>>(x, dy, w, b, stats, part, g);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    finish_backward_sums<<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(part, sum, tiles);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const auto blocks = static_cast<unsigned>((fb::launch_numel(input) + kThreads - 1) / kThreads);
    if (silu) apply_backward<T,true,I><<<blocks, kThreads, 0, stream>>>(
        x, dy, w, b, stats, sum, out, group_elements, g);
    else apply_backward<T,false,I><<<blocks, kThreads, 0, stream>>>(
        x, dy, w, b, stats, sum, out, group_elements, g);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}

namespace {
// The scratch tensors' sizes as Dims (formulas inside a PlanTrace): the batch, and the tiles of one group.
struct ScratchDims {
    foxburrow::plan::Dim n, length, tiles;   // (length: one group's elements)
};
ScratchDims scratch_dims(const at::Tensor& input, int64_t groups) {
    const auto length = fb::dim(input, 2) * fb::dim(input, 3) * floordiv(fb::dim(input, 1), groups);
    return {fb::dim(input, 0), length, foxburrow::plan::ceildiv(length, kTile)};
}
}  // namespace

at::Tensor group_norm_nhwc_backward(const at::Tensor& input, const at::Tensor& weight,
    const at::Tensor& bias, const at::Tensor& statistics, const at::Tensor& grad,
    int64_t groups, bool silu, GroupNormLaunch form) {
    TORCH_CHECK((input.is_cuda() || input.is_meta()) && input.dim() == 4 &&
        input.is_contiguous(at::MemoryFormat::ChannelsLast) &&
        (input.scalar_type() == at::kHalf || input.scalar_type() == at::kBFloat16) &&
        grad.sizes() == input.sizes(),
        "NHWC group norm backward requires the forward's channels-last input and a gradient of its shape");
    // (the forward's geometry checks, as Dims: inside a PlanTrace each bound is a guard)
    const auto n = fb::dim(input, 0), c = fb::dim(input, 1), spatial = fb::dim(input, 2) * fb::dim(input, 3);
    TORCH_CHECK(n > 0 && c > 0 && spatial > 0 && groups > 0 && mod(c, groups) == 0,
        "invalid NHWC group norm backward geometry");
    const auto upstream = grad.to(input.scalar_type()).contiguous(at::MemoryFormat::ChannelsLast);
    const auto dims = scratch_dims(input, groups);
    TORCH_CHECK(dims.length <= UINT_MAX && n * groups * dims.tiles <= INT_MAX && n * groups <= INT_MAX &&
        ceildiv(fb::numel(input), kThreads) <= INT_MAX,
        "NHWC group norm backward geometry exceeds kernel index range");
    for (const auto& parameter : {weight, bias})
        TORCH_CHECK(!parameter.defined() || (parameter.device() == input.device() &&
            parameter.scalar_type() == input.scalar_type() && fb::weight_numel(parameter) == c &&
            parameter.is_contiguous()), "invalid NHWC group norm backward affine parameter");
    // (the statistics against this input, a plan's trace included: a formula's guard there)
    TORCH_CHECK(statistics.defined() && statistics.device() == input.device() && statistics.is_contiguous() &&
        fb::numel(statistics) == n * groups * 2 && statistics.scalar_type() == at::kFloat,
        "NHWC group norm backward: statistics do not belong to this input (dense fp32 [N, groups, 2] on its card)");
    auto partial = fb::empty({dims.n, groups, dims.tiles, 2}, input.options().dtype(at::kFloat));
    auto sums = fb::empty({dims.n, groups, 2}, input.options().dtype(at::kFloat));
    auto output = at::empty_like(input, input.options(), at::MemoryFormat::ChannelsLast);
    if (input.is_meta()) return output;
    const auto tiles = dims.tiles.value();   // (a real input: a constant, no guard)
    c10::cuda::CUDAGuard guard(input.device());
    const bool narrow = fb::launch_numel(input) <= INT_MAX;
    if (input.scalar_type() == at::kHalf) {
        if (narrow) launch_backward<__half,unsigned>(input,upstream,weight,bias,statistics,partial,sums,output,groups,tiles,silu,form);
        else launch_backward<__half,int64_t>(input,upstream,weight,bias,statistics,partial,sums,output,groups,tiles,silu,form);
    } else {
        if (narrow) launch_backward<__nv_bfloat16,unsigned>(input,upstream,weight,bias,statistics,partial,sums,output,groups,tiles,silu,form);
        else launch_backward<__nv_bfloat16,int64_t>(input,upstream,weight,bias,statistics,partial,sums,output,groups,tiles,silu,form);
    }
    return output;
}

namespace {
template<class T, class I>
void launch_fp8(const at::Tensor& input, const at::Tensor& weight, const at::Tensor& bias,
    at::Tensor& partial, at::Tensor& statistics, at::Tensor& amax, at::Tensor& output, at::Tensor& scale,
    int64_t groups, int64_t tiles, double eps, bool int8) {
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
    const auto* x = reinterpret_cast<const T*>(input.const_data_ptr());
    const auto* w = weight.defined() ? reinterpret_cast<const T*>(weight.const_data_ptr()) : nullptr;
    const auto* b = bias.defined() ? reinterpret_cast<const T*>(bias.const_data_ptr()) : nullptr;
    auto* bits = reinterpret_cast<unsigned*>(amax.data_ptr<int32_t>());
    const auto g = geometry_of<I>(input, groups, tiles);
    const auto rows = static_cast<unsigned>(fb::launch_size(input, 0) * groups);
    C10_CUDA_CHECK(cudaMemsetAsync(bits, 0, sizeof(unsigned), stream));
    partial_moments_bounds<T,I><<<static_cast<unsigned>(rows * tiles), kThreads, 0, stream>>>(
        x, partial.data_ptr<float>(), g);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    finish_moments_bounds<T,I><<<rows, kThreads, 0, stream>>>(partial.data_ptr<float>(),
        statistics.data_ptr<float>(), w, b, bits, tiles, static_cast<float>(eps), g);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const auto blocks = static_cast<unsigned>((fb::launch_numel(input) + kThreads - 1) / kThreads);
    auto* out = reinterpret_cast<uint8_t*>(output.mutable_data_ptr());
    if (int8) apply_norm_silu_fp8<T,I,true><<<blocks, kThreads, 0, stream>>>(x, w, b, statistics.data_ptr<float>(),
        bits, out, scale.data_ptr<float>(), g);
    else apply_norm_silu_fp8<T,I,false><<<blocks, kThreads, 0, stream>>>(x, w, b, statistics.data_ptr<float>(),
        bits, out, scale.data_ptr<float>(), g);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}

std::pair<at::Tensor, at::Tensor> group_norm_silu_nhwc_fp8(const at::Tensor& input,
    const at::Tensor& weight, const at::Tensor& bias, int64_t groups, double eps, bool int8) {
    TORCH_CHECK((input.is_cuda() || input.is_meta()) && input.dim() == 4 &&
        input.is_contiguous(at::MemoryFormat::ChannelsLast) &&
        (input.scalar_type() == at::kHalf || input.scalar_type() == at::kBFloat16),
        "NHWC group norm (fp8 out) requires rank-four CUDA/meta FP16/BF16 channels-last input");
    // (the geometry as Dims: in a trace each bound is a guard, so a template serves only sizes the kernels index)
    const auto n = fb::dim(input, 0), c = fb::dim(input, 1), spatial = fb::dim(input, 2) * fb::dim(input, 3);
    TORCH_CHECK(n > 0 && c > 0 && spatial > 0 && groups > 0 && mod(c, groups) == 0,
        "invalid NHWC group norm geometry");
    const auto dims = scratch_dims(input, groups);
    TORCH_CHECK(dims.length <= UINT_MAX && n * groups * dims.tiles <= INT_MAX && n * groups <= INT_MAX &&
        ceildiv(fb::numel(input), kThreads) <= INT_MAX,
        "NHWC group norm geometry exceeds kernel index range");
    for (const auto& parameter : {weight, bias})
        TORCH_CHECK(!parameter.defined() || (parameter.device() == input.device() &&
            parameter.scalar_type() == input.scalar_type() && fb::weight_numel(parameter) == c &&
            parameter.is_contiguous()), "invalid NHWC group norm affine parameter");
    const auto floats = input.options().dtype(at::kFloat);
    auto partial = fb::empty({dims.n, groups, dims.tiles, 5}, floats);
    auto statistics = fb::empty({dims.n, groups, 2}, floats);
    auto amax = at::empty({1}, input.options().dtype(at::kInt));
    auto output = at::empty_like(input, input.options().dtype(int8 ? at::kChar : at::kFloat8_e4m3fn),
                                 at::MemoryFormat::ChannelsLast);
    auto scale = at::empty({1}, floats);
    if (input.is_meta()) return {output, scale};
    const auto tiles = dims.tiles.value();   // (a real input: a constant, no guard)
    c10::cuda::CUDAGuard guard(input.device());
    const bool narrow = fb::launch_numel(input) <= INT_MAX;
    if (input.scalar_type() == at::kHalf) {
        if (narrow) launch_fp8<__half,unsigned>(input,weight,bias,partial,statistics,amax,output,scale,groups,tiles,eps,int8);
        else launch_fp8<__half,int64_t>(input,weight,bias,partial,statistics,amax,output,scale,groups,tiles,eps,int8);
    } else {
        if (narrow) launch_fp8<__nv_bfloat16,unsigned>(input,weight,bias,partial,statistics,amax,output,scale,groups,tiles,eps,int8);
        else launch_fp8<__nv_bfloat16,int64_t>(input,weight,bias,partial,statistics,amax,output,scale,groups,tiles,eps,int8);
    }
    return {output, scale};
}

at::Tensor group_norm_nhwc(const at::Tensor& input, const at::Tensor& weight,
    const at::Tensor& bias, int64_t groups, double eps, bool silu, at::Tensor* statistics_out,
    GroupNormLaunch form) {
    TORCH_CHECK((input.is_cuda() || input.is_meta()) && input.dim() == 4 &&
        input.is_contiguous(at::MemoryFormat::ChannelsLast) &&
        (input.scalar_type() == at::kHalf || input.scalar_type() == at::kBFloat16),
        "NHWC group norm requires rank-four CUDA/meta FP16/BF16 channels-last input");
    // (the geometry as Dims: in a trace each bound is a guard, so a template serves only sizes the kernels index)
    const auto n = fb::dim(input, 0), c = fb::dim(input, 1), spatial = fb::dim(input, 2) * fb::dim(input, 3);
    TORCH_CHECK(n > 0 && c > 0 && spatial > 0 && groups > 0 && mod(c, groups) == 0,
        "invalid NHWC group norm geometry");
    const auto dims = scratch_dims(input, groups);
    TORCH_CHECK(dims.length <= UINT_MAX && n * groups * dims.tiles <= INT_MAX &&
        ceildiv(fb::numel(input), kThreads) <= INT_MAX,
        "NHWC group norm geometry exceeds kernel index range");
    for (const auto& parameter : {weight, bias})
        TORCH_CHECK(!parameter.defined() || (parameter.device() == input.device() &&
            parameter.scalar_type() == input.scalar_type() && fb::weight_numel(parameter) == c &&
            parameter.is_contiguous()), "invalid NHWC group norm affine parameter");
    auto partial = fb::empty({dims.n, groups, dims.tiles, 3}, input.options().dtype(at::kFloat));
    auto statistics = fb::empty({dims.n, groups, 2}, input.options().dtype(at::kFloat));
    auto output = at::empty_like(input, input.options(), at::MemoryFormat::ChannelsLast);
    if (statistics_out) *statistics_out = statistics;
    if (input.is_meta()) return output;
    const auto tiles = dims.tiles.value();   // (a real input: a constant, no guard)
    c10::cuda::CUDAGuard guard(input.device());
    // The fast divider's documented dividend bound is INT_MAX, not UINT_MAX.
    // Larger tensors keep exact 64-bit indexing rather than truncate coordinates.
    const bool narrow = fb::launch_numel(input) <= INT_MAX;
    if (input.scalar_type() == at::kHalf) {
        if (narrow) launch<__half,unsigned>(input,weight,bias,partial,statistics,output,groups,tiles,eps,silu,form);
        else launch<__half,int64_t>(input,weight,bias,partial,statistics,output,groups,tiles,eps,silu,form);
    } else {
        if (narrow) launch<__nv_bfloat16,unsigned>(input,weight,bias,partial,statistics,output,groups,tiles,eps,silu,form);
        else launch<__nv_bfloat16,int64_t>(input,weight,bias,partial,statistics,output,groups,tiles,eps,silu,form);
    }
    return output;
}
}
