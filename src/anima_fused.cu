// Region kernels for the Anima (Cosmos) DiT block. See anima_fused.hpp.
//
// Rounding. The operator chains these replace compute in fp32 and store in
// the activation dtype between operators, so a value passes through the
// 16-bit type several times. Each kernel rounds at the same points: the
// conversions below are the same round-to-nearest-even the stock operators
// use, and the fp32 products and sums that the chain performs as separate
// operators are written with __fmul_rn / __fadd_rn so the compiler cannot
// contract them into a fused multiply-add the chain does not have.

#include "foxburrow/plan_access.hpp"
#include "foxburrow/anima_fused.hpp"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace foxburrow::fused {

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxPerLane = 8;   // head width up to 256: 8 elements per lane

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

// v stored in T and read back: the value the next operator of a chain sees.
template <typename T>
__device__ __forceinline__ float stored(float v) { return to_f32<T>(from_f32<T>(v)); }

// Sum of one float per thread over the block; every thread gets the total.
__device__ __forceinline__ float block_sum(float value, float* scratch) {
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_down_sync(0xffffffffu, value, offset);
    if ((threadIdx.x & 31) == 0) scratch[threadIdx.x >> 5] = value;
    __syncthreads();
    if (threadIdx.x < 32) {
        float total = threadIdx.x < kWarps ? scratch[threadIdx.x] : 0.f;
        for (int offset = 16; offset > 0; offset >>= 1)
            total += __shfl_down_sync(0xffffffffu, total, offset);
        if (threadIdx.x == 0) scratch[kWarps] = total;
    }
    __syncthreads();
    const float total = scratch[kWarps];
    __syncthreads();   // scratch is reused by the next reduction
    return total;
}

// Sum of one float per lane over the warp; every lane gets the total.
__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    return value;
}

// ---------------------------------------------------------------------------
// LayerNorm + modulate, one block per row.
//   kResidual: the row is x + gate * update, which is also written out
//     (x + update when gate is null).
//   stats (may be null): per row, the mean and the reciprocal deviation.
//   affine: scale and shift are LayerNorm's own weight and bias, applied as
//     the stock operator applies them (fp32 throughout, one store).
// scale / shift / gate rows are `mod_stride` elements apart (they are views
// of one [B, 1, 3D] tensor; 0 for one row shared by every batch).
// ---------------------------------------------------------------------------
template <typename T, bool kResidual>
__global__ void layer_norm_mod_kernel(const T* __restrict__ x,
                                      const T* __restrict__ gate, long long gate_stride,
                                      const T* __restrict__ update,
                                      T* __restrict__ x_out,
                                      const T* __restrict__ scale, long long scale_stride,
                                      const T* __restrict__ shift, long long shift_stride,
                                      T* __restrict__ out, float* __restrict__ stats,
                                      long long rows, long long rows_per_batch, int cols, float eps,
                                      bool affine)
{
    __shared__ float scratch[kWarps + 1];
    const long long row = blockIdx.x;
    if (row >= rows) return;
    const long long batch = row / rows_per_batch;
    const T* xr = x + row * cols;
    T* yr = out + row * cols;
    const T* sc = scale + batch * scale_stride;
    const T* sh = shift + batch * shift_stride;

    float sum = 0.f;
    if constexpr (kResidual) {
        const T* gr = gate != nullptr ? gate + batch * gate_stride : nullptr;
        const T* ur = update + row * cols;
        T* xo = x_out + row * cols;
        for (int c = threadIdx.x; c < cols; c += kThreads) {
            // addcmul computes x + gate * update in fp32 and stores once.
            const float product = gr != nullptr ? __fmul_rn(to_f32<T>(gr[c]), to_f32<T>(ur[c]))
                                                : to_f32<T>(ur[c]);
            const T value = from_f32<T>(__fadd_rn(to_f32<T>(xr[c]), product));
            xo[c] = value;
            sum += to_f32<T>(value);
        }
        xr = xo;
    } else {
        for (int c = threadIdx.x; c < cols; c += kThreads) sum += to_f32<T>(xr[c]);
    }
    const float mean = block_sum(sum, scratch) / static_cast<float>(cols);

    float squares = 0.f;
    for (int c = threadIdx.x; c < cols; c += kThreads) {
        const float centred = to_f32<T>(xr[c]) - mean;
        squares += centred * centred;
    }
    const float deviation = sqrtf(block_sum(squares, scratch) / static_cast<float>(cols) + eps);
    if (stats != nullptr && threadIdx.x == 0) {
        stats[2 * row] = mean;
        stats[2 * row + 1] = 1.f / deviation;
    }

    if (affine) {
        for (int c = threadIdx.x; c < cols; c += kThreads) {
            const float normalised = (to_f32<T>(xr[c]) - mean) / deviation;
            yr[c] = from_f32<T>(__fadd_rn(__fmul_rn(normalised, to_f32<T>(sc[c])), to_f32<T>(sh[c])));
        }
        return;
    }
    for (int c = threadIdx.x; c < cols; c += kThreads) {
        const float normalised = stored<T>((to_f32<T>(xr[c]) - mean) / deviation);
        const float gain = stored<T>(__fadd_rn(to_f32<T>(sc[c]), 1.f));
        const float scaled = stored<T>(__fmul_rn(normalised, gain));
        yr[c] = from_f32<T>(__fadd_rn(scaled, to_f32<T>(sh[c])));
    }
}

// d/dx: with xh = (x - mean) * rstd and dxh = grad * (1 + scale) (grad *
// weight when `affine`),
//   dx = rstd * (dxh - mean(dxh) - xh * mean(dxh * xh)).
// The backward of the fused residual (x is then the residual's sum) also
// adds `carry`, the gradient the sum receives from its other reader, and
// writes that total times gate to `by_gate`: the gradients of the residual's
// two operands. Either may be null.
template <typename T>
__global__ void layer_norm_mod_backward_input_kernel(const T* __restrict__ x,
                                                     const T* __restrict__ scale, long long scale_stride,
                                                     const float* __restrict__ stats,
                                                     const T* __restrict__ grad,
                                                     const T* __restrict__ carry,
                                                     const T* __restrict__ gate, long long gate_stride,
                                                     T* __restrict__ out, T* __restrict__ by_gate,
                                                     long long rows, long long rows_per_batch, int cols,
                                                     bool affine)
{
    __shared__ float scratch[kWarps + 1];
    const long long row = blockIdx.x;
    if (row >= rows) return;
    const long long batch = row / rows_per_batch;
    const T* xr = x + row * cols;
    const T* gr = grad + row * cols;
    const T* sc = scale + batch * scale_stride;
    const float mean = stats[2 * row];
    const float rstd = stats[2 * row + 1];

    const auto gain = [&](int c) {
        return affine ? to_f32<T>(sc[c]) : stored<T>(to_f32<T>(sc[c]) + 1.f);
    };
    float sum = 0.f, dot = 0.f;
    for (int c = threadIdx.x; c < cols; c += kThreads) {
        const float normalised = (to_f32<T>(xr[c]) - mean) * rstd;
        const float upstream = to_f32<T>(gr[c]) * gain(c);
        sum += upstream;
        dot += upstream * normalised;
    }
    const float mean_upstream = block_sum(sum, scratch) / static_cast<float>(cols);
    const float mean_dot = block_sum(dot, scratch) / static_cast<float>(cols);

    T* yr = out + row * cols;
    const T* cr = carry != nullptr ? carry + row * cols : nullptr;
    const T* tr = gate != nullptr ? gate + batch * gate_stride : nullptr;
    T* br = by_gate != nullptr ? by_gate + row * cols : nullptr;
    for (int c = threadIdx.x; c < cols; c += kThreads) {
        const float normalised = (to_f32<T>(xr[c]) - mean) * rstd;
        const float upstream = to_f32<T>(gr[c]) * gain(c);
        float value = rstd * (upstream - mean_upstream - normalised * mean_dot);
        // Two operators would store the norm's gradient before adding.
        if (cr != nullptr) value = __fadd_rn(stored<T>(value), to_f32<T>(cr[c]));
        const T total = from_f32<T>(value);
        yr[c] = total;
        if (br != nullptr) br[c] = from_f32<T>(__fmul_rn(to_f32<T>(total), to_f32<T>(tr[c])));
    }
}

// d/dscale and d/dshift: one thread per (batch, column), summing over the
// batch's rows in row order (a fixed order, so the result is reproducible).
template <typename T>
__global__ void layer_norm_mod_backward_mod_kernel(const T* __restrict__ x,
                                                   const float* __restrict__ stats,
                                                   const T* __restrict__ grad,
                                                   T* __restrict__ dscale, T* __restrict__ dshift,
                                                   long long batches, long long rows_per_batch, int cols)
{
    const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= batches * cols) return;
    const long long batch = index / cols;
    const int c = static_cast<int>(index - batch * cols);
    float by_scale = 0.f, by_shift = 0.f;
    for (long long local = 0; local < rows_per_batch; ++local) {
        const long long row = batch * rows_per_batch + local;
        const float g = to_f32<T>(grad[row * cols + c]);
        const float normalised = stored<T>((to_f32<T>(x[row * cols + c]) - stats[2 * row]) * stats[2 * row + 1]);
        by_scale += g * normalised;
        by_shift += g;
    }
    dscale[index] = from_f32<T>(by_scale);
    dshift[index] = from_f32<T>(by_shift);
}

// ---------------------------------------------------------------------------
// q/k RMSNorm * weight (+ split-half rotation), one warp per (batch, token,
// head) row. Lane `t` holds elements t, t + 32, ...; the rotation pairs
// element i with i +- Dh/2, which is the same lane, so no exchange is needed.
// Input [B, L, H, Dh], output [B, H, L, Dh].
// ---------------------------------------------------------------------------
template <typename T, bool kRope>
__global__ void qk_norm_rope_kernel(const T* __restrict__ x, const T* __restrict__ weight,
                                    const float* __restrict__ cos, const float* __restrict__ sin,
                                    T* __restrict__ out,
                                    long long rows, int tokens, int heads, int width, float eps)
{
    const long long row = static_cast<long long>(blockIdx.x) * kWarps + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int per_lane = width / 32;
    const int head = static_cast<int>(row % heads);
    const long long token_index = row / heads;            // batch * tokens + token
    const int token = static_cast<int>(token_index % tokens);
    const long long batch = token_index / tokens;
    const T* xr = x + row * width;
    T* yr = out + ((batch * heads + head) * tokens + token) * static_cast<long long>(width);

    float value[kMaxPerLane];
    float squares = 0.f;
    for (int j = 0; j < per_lane; ++j) {
        value[j] = to_f32<T>(xr[lane + 32 * j]);
        squares += value[j] * value[j];
    }
    const float inverse = rsqrtf(warp_sum(squares) / static_cast<float>(width) + eps);
    for (int j = 0; j < per_lane; ++j) {
        // (x32 * rms).to(T) * weight: two stores.
        const float normalised = stored<T>(__fmul_rn(value[j], inverse));
        value[j] = stored<T>(__fmul_rn(normalised, to_f32<T>(weight[lane + 32 * j])));
    }
    if constexpr (kRope) {
        const float* cr = cos + static_cast<long long>(token) * width;
        const float* sr = sin + static_cast<long long>(token) * width;
        const int half = per_lane / 2;
        for (int j = 0; j < per_lane; ++j) {
            const int i = lane + 32 * j;
            // rotate_half([a, b]) = [-b, a]
            const float rotated = j < half ? -value[j + half] : value[j - half];
            yr[i] = from_f32<T>(__fadd_rn(__fmul_rn(value[j], cr[i]), __fmul_rn(rotated, sr[i])));
        }
    } else {
        for (int j = 0; j < per_lane; ++j) yr[lane + 32 * j] = from_f32<T>(value[j]);
    }
}

// d/dx. With n = x * inv, a = n * w and y = R a (R orthogonal):
//   da = R^T dy,  dn = da * w,  dx = inv * (dn - n * mean(dn * n)).
// grad [B, H, L, Dh], output [B, L, H, Dh]. `grad_as_input` says the
// gradient's storage is already laid out [B, L, H, Dh] (attention's backward
// returns a transposed view of such storage), so it is read in place.
template <typename T, bool kRope>
__global__ void qk_norm_rope_backward_kernel(const T* __restrict__ x, const T* __restrict__ weight,
                                             const float* __restrict__ cos, const float* __restrict__ sin,
                                             const T* __restrict__ grad, T* __restrict__ out,
                                             long long rows, int tokens, int heads, int width, float eps,
                                             bool grad_as_input)
{
    const long long row = static_cast<long long>(blockIdx.x) * kWarps + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int per_lane = width / 32;
    const int head = static_cast<int>(row % heads);
    const long long token_index = row / heads;
    const int token = static_cast<int>(token_index % tokens);
    const long long batch = token_index / tokens;
    const T* xr = x + row * width;
    const T* gr = grad_as_input
        ? grad + row * width
        : grad + ((batch * heads + head) * tokens + token) * static_cast<long long>(width);
    T* yr = out + row * width;

    float normalised[kMaxPerLane], upstream[kMaxPerLane];
    float squares = 0.f;
    for (int j = 0; j < per_lane; ++j) {
        normalised[j] = to_f32<T>(xr[lane + 32 * j]);
        squares += normalised[j] * normalised[j];
        upstream[j] = to_f32<T>(gr[lane + 32 * j]);
    }
    const float inverse = rsqrtf(warp_sum(squares) / static_cast<float>(width) + eps);

    float by_norm[kMaxPerLane];
    float dot = 0.f;
    if constexpr (kRope) {
        const float* cr = cos + static_cast<long long>(token) * width;
        const float* sr = sin + static_cast<long long>(token) * width;
        const int half = per_lane / 2;
        for (int j = 0; j < per_lane; ++j) {
            const int i = lane + 32 * j;
            // y_i = a_i c_i - a_{i+h} s_i (i < h);  y_i = a_i c_i + a_{i-h} s_i (i >= h)
            const float other = j < half
                ? upstream[j + half] * sr[i + 32 * half]
                : -upstream[j - half] * sr[i - 32 * half];
            by_norm[j] = upstream[j] * cr[i] + other;
        }
    } else {
        for (int j = 0; j < per_lane; ++j) by_norm[j] = upstream[j];
    }
    for (int j = 0; j < per_lane; ++j) {
        normalised[j] *= inverse;
        by_norm[j] *= to_f32<T>(weight[lane + 32 * j]);
        dot += by_norm[j] * normalised[j];
    }
    const float mean_dot = warp_sum(dot) / static_cast<float>(width);
    for (int j = 0; j < per_lane; ++j)
        yr[lane + 32 * j] = from_f32<T>(inverse * (by_norm[j] - normalised[j] * mean_dot));
}

// A [B, 1, D] modulate tensor as a pointer to its first row and the distance
// between rows. The rows themselves must be dense (they are chunks of one
// contiguous tensor along the last dimension).
struct ModRows {
    torch::Tensor keep;
    const void* data = nullptr;
    long long stride = 0;
};
ModRows mod_rows(const torch::Tensor& value, const torch::Tensor& like) {
    // (the decisions on Dims: inside a PlanTrace each is a formula's guard; like is [B, T, D]. The stride is the
    // launch's, read only from a real tensor)
    const auto batches = fb::dim(like, 0), cols = fb::dim(like, -1);
    ModRows rows;
    if (fb::rank(value) == 1 && fb::numel(value) == cols && value.scalar_type() == like.scalar_type()) {
        // One row for every batch: a LayerNorm's weight or bias.
        rows.keep = value.contiguous();
        if (!rows.keep.is_meta()) rows.data = rows.keep.const_data_ptr();
        return rows;
    }
    TORCH_CHECK(fb::numel(value) == batches * cols && value.scalar_type() == like.scalar_type(),
                "anima fused: modulate tensor must be [B, 1, D] in the activation dtype");
    rows.keep = fb::rank(value) == 3 && fb::stride(value, -1) == 1 ? value : value.contiguous();
    const auto shaped = fb::reshape(rows.keep, {batches, cols});
    const bool strided = fb::stride(shaped, -1) != 1;
    rows.keep = strided ? value.contiguous() : shaped;
    if (like.is_meta() || rows.keep.is_meta()) return rows;
    const auto width = fb::launch_size(like, -1);
    rows.stride = !strided && fb::launch_size(like, 0) > 1 ? fb::launch_stride(shaped, 0) : width;
    rows.data = rows.keep.const_data_ptr();
    return rows;
}

// `update` (with `x_out`) makes the launch the residual form; `gate` is then
// optional.
template <typename T>
void launch_layer_norm_mod(const torch::Tensor& x, const ModRows* gate, const torch::Tensor* update,
                           torch::Tensor* x_out, const ModRows& scale, const ModRows& shift,
                           torch::Tensor& out, torch::Tensor* stats, long long rows_per_batch, double eps,
                           bool affine)
{
    const auto cols = static_cast<int>(fb::launch_size(x, -1));
    const long long rows = fb::launch_numel(x) / cols;
    const auto stream = at::cuda::getCurrentCUDAStream(x.device().index());
    const dim3 grid(static_cast<unsigned>(rows));
    float* stats_data = stats ? stats->mutable_data_ptr<float>() : nullptr;
    if (update) {
        layer_norm_mod_kernel<T, true><<<grid, kThreads, 0, stream.stream()>>>(
            reinterpret_cast<const T*>(x.const_data_ptr()),
            gate ? static_cast<const T*>(gate->data) : nullptr, gate ? gate->stride : 0,
            reinterpret_cast<const T*>(update->const_data_ptr()),
            reinterpret_cast<T*>(x_out->mutable_data_ptr()),
            static_cast<const T*>(scale.data), scale.stride,
            static_cast<const T*>(shift.data), shift.stride,
            reinterpret_cast<T*>(out.mutable_data_ptr()), stats_data,
            rows, rows_per_batch, cols, static_cast<float>(eps), affine);
    } else {
        layer_norm_mod_kernel<T, false><<<grid, kThreads, 0, stream.stream()>>>(
            reinterpret_cast<const T*>(x.const_data_ptr()), nullptr, 0, nullptr, nullptr,
            static_cast<const T*>(scale.data), scale.stride,
            static_cast<const T*>(shift.data), shift.stride,
            reinterpret_cast<T*>(out.mutable_data_ptr()), stats_data,
            rows, rows_per_batch, cols, static_cast<float>(eps), affine);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void check_rows(const torch::Tensor& x) {
    // (Dims: inside a PlanTrace the row bound is a guard, so a template serves only sizes one launch takes)
    TORCH_CHECK(fb::rank(x) == 3 && fb::dim(x, -1) > 0 && fb::dim(x, -1) <= 65536,
                "anima fused: expected a [B, L, D] activation");
    TORCH_CHECK(fb::leading_rows(x) <= 0x7fffffffLL, "anima fused: too many rows for one launch");
}

// Every forward: the norm alone, or (with `update`) the residual ahead of
// it, whose sum is returned first.
std::pair<torch::Tensor, torch::Tensor> norm_forward(
    const torch::Tensor& x, const torch::Tensor& gate, const torch::Tensor* update,
    const torch::Tensor& scale, const torch::Tensor& shift, double eps, torch::Tensor* stats, bool affine)
{
    check_rows(x);
    TORCH_CHECK(!update || (update->sizes() == x.sizes() && update->scalar_type() == x.scalar_type()),
                "anima fused: the residual's update must match x");
    c10::cuda::OptionalCUDAGuard guard;
    if (x.is_cuda()) guard.set_device(x.device());
    const auto input = x.contiguous();
    const auto delta = update ? update->contiguous() : torch::Tensor();
    const bool gated = update && gate.defined();
    const auto gt = gated ? mod_rows(gate, input) : ModRows{};
    const auto sc = mod_rows(scale, input);
    const auto sh = mod_rows(shift, input);
    auto summed = update ? torch::empty_like(input) : torch::Tensor();
    auto out = torch::empty_like(input);
    if (stats) *stats = fb::empty({fb::dim(input, 0) * fb::dim(input, 1), 2}, input.options().dtype(torch::kFloat32));
    if (input.is_meta()) return {summed, out};
    const auto rows_per_batch = fb::launch_size(input, 1);
    if (fb::launch_size(input, 0) * rows_per_batch == 0) return {summed, out};
    const auto launch = [&](auto element) {
        using T = decltype(element);
        launch_layer_norm_mod<T>(input, gated ? &gt : nullptr, update ? &delta : nullptr,
                                 update ? &summed : nullptr, sc, sh, out, stats, rows_per_batch, eps, affine);
    };
    switch (input.scalar_type()) {
        case torch::kBFloat16: launch(__nv_bfloat16{}); break;
        case torch::kHalf:     launch(__half{}); break;
        case torch::kFloat:    launch(0.f); break;
        default: TORCH_CHECK(false, "anima fused: unsupported dtype ", input.scalar_type());
    }
    return {summed, out};
}

}  // namespace

bool anima_fused_supported(const torch::Tensor& x) {
    if (!x.is_cuda() && !x.is_meta()) return false;
    return x.scalar_type() == torch::kBFloat16 || x.scalar_type() == torch::kHalf
        || x.scalar_type() == torch::kFloat;
}

bool qk_norm_rope_supported(const torch::Tensor& x) {
    // (the head width: a constant of the model, pinned inside a PlanTrace)
    return anima_fused_supported(x) && fb::rank(x) == 4 && fb::raw_size(x, -1) % 64 == 0
        && fb::raw_size(x, -1) <= 32 * kMaxPerLane;
}

torch::Tensor layer_norm_mod(const torch::Tensor& x, const torch::Tensor& scale,
                             const torch::Tensor& shift, double eps, torch::Tensor* stats)
{
    return norm_forward(x, {}, nullptr, scale, shift, eps, stats, /*affine=*/false).second;
}

std::pair<torch::Tensor, torch::Tensor> residual_layer_norm_mod(
    const torch::Tensor& x, const torch::Tensor& gate, const torch::Tensor& update,
    const torch::Tensor& scale, const torch::Tensor& shift, double eps, torch::Tensor* stats)
{
    return norm_forward(x, gate, &update, scale, shift, eps, stats, /*affine=*/false);
}

std::pair<torch::Tensor, torch::Tensor> residual_layer_norm_affine(
    const torch::Tensor& x, const torch::Tensor& update, const torch::Tensor& weight,
    const torch::Tensor& bias, double eps, torch::Tensor* stats)
{
    return norm_forward(x, {}, &update, weight, bias, eps, stats, /*affine=*/true);
}

std::pair<torch::Tensor, torch::Tensor> residual_layer_norm_backward(
    const torch::Tensor& x, const torch::Tensor& scale, bool affine, const torch::Tensor& stats,
    const torch::Tensor& grad, const torch::Tensor& carry, const torch::Tensor& gate)
{
    check_rows(x);
    c10::cuda::OptionalCUDAGuard guard;
    if (x.is_cuda()) guard.set_device(x.device());
    const auto input = x.contiguous();
    const auto upstream = grad.to(input.scalar_type()).contiguous();
    const auto carried = carry.defined() ? carry.to(input.scalar_type()).contiguous() : torch::Tensor();
    TORCH_CHECK(!carried.defined() || carried.sizes() == input.sizes(),
                "residual_layer_norm_backward: the carried gradient must match x");
    const auto sc = mod_rows(scale, input);
    const auto gt = gate.defined() ? mod_rows(gate, input) : ModRows{};
    auto out = torch::empty_like(input);
    auto by_gate = gate.defined() ? torch::empty_like(input) : torch::Tensor();
    if (input.is_meta()) return {out, by_gate};
    const auto rows_per_batch = fb::launch_size(input, 1), cols = fb::launch_size(input, 2);
    const auto rows = fb::launch_size(input, 0) * rows_per_batch;
    if (rows == 0) return {out, by_gate};
    TORCH_CHECK(stats.numel() == 2 * rows && stats.scalar_type() == torch::kFloat32,
                "residual_layer_norm_backward: stats do not belong to this input");
    const auto stream = at::cuda::getCurrentCUDAStream(input.device().index());
    const dim3 grid(static_cast<unsigned>(rows));
    const auto launch = [&](auto element) {
        using T = decltype(element);
        layer_norm_mod_backward_input_kernel<T><<<grid, kThreads, 0, stream.stream()>>>(
            reinterpret_cast<const T*>(input.const_data_ptr()),
            static_cast<const T*>(sc.data), sc.stride, stats.const_data_ptr<float>(),
            reinterpret_cast<const T*>(upstream.const_data_ptr()),
            carried.defined() ? reinterpret_cast<const T*>(carried.const_data_ptr()) : nullptr,
            gate.defined() ? static_cast<const T*>(gt.data) : nullptr, gt.stride,
            reinterpret_cast<T*>(out.mutable_data_ptr()),
            gate.defined() ? reinterpret_cast<T*>(by_gate.mutable_data_ptr()) : nullptr,
            rows, rows_per_batch, static_cast<int>(cols), affine);
    };
    switch (input.scalar_type()) {
        case torch::kBFloat16: launch(__nv_bfloat16{}); break;
        case torch::kHalf:     launch(__half{}); break;
        case torch::kFloat:    launch(0.f); break;
        default: TORCH_CHECK(false, "residual_layer_norm_backward: unsupported dtype ", input.scalar_type());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, by_gate};
}

torch::Tensor layer_norm_mod_backward_input(const torch::Tensor& x, const torch::Tensor& scale,
                                            const torch::Tensor& stats, const torch::Tensor& grad)
{
    return residual_layer_norm_backward(x, scale, /*affine=*/false, stats, grad, {}, {}).first;
}

std::pair<torch::Tensor, torch::Tensor> layer_norm_mod_backward_mod(
    const torch::Tensor& x, const torch::Tensor& stats, const torch::Tensor& grad)
{
    check_rows(x);
    c10::cuda::OptionalCUDAGuard guard;
    if (x.is_cuda()) guard.set_device(x.device());
    const auto input = x.contiguous();
    const auto upstream = grad.to(input.scalar_type()).contiguous();
    auto dscale = fb::empty({fb::dim(input, 0), 1, fb::dim(input, 2)}, input.options());
    auto dshift = fb::empty({fb::dim(input, 0), 1, fb::dim(input, 2)}, input.options());
    if (input.is_meta() || fb::launch_numel(input) == 0) return {dscale, dshift};
    const auto batches = fb::launch_size(input, 0), tokens = fb::launch_size(input, 1);
    const auto cols = fb::launch_size(input, 2);
    TORCH_CHECK(stats.numel() == 2 * batches * tokens && stats.scalar_type() == torch::kFloat32,
                "layer_norm_mod_backward_mod: stats do not belong to this input");
    const auto stream = at::cuda::getCurrentCUDAStream(input.device().index());
    const auto total = batches * cols;
    const auto blocks = static_cast<unsigned>((total + kThreads - 1) / kThreads);
    const auto launch = [&](auto element) {
        using T = decltype(element);
        layer_norm_mod_backward_mod_kernel<T><<<blocks, kThreads, 0, stream.stream()>>>(
            reinterpret_cast<const T*>(input.const_data_ptr()), stats.const_data_ptr<float>(),
            reinterpret_cast<const T*>(upstream.const_data_ptr()),
            reinterpret_cast<T*>(dscale.mutable_data_ptr()),
            reinterpret_cast<T*>(dshift.mutable_data_ptr()),
            batches, tokens, static_cast<int>(cols));
    };
    switch (input.scalar_type()) {
        case torch::kBFloat16: launch(__nv_bfloat16{}); break;
        case torch::kHalf:     launch(__half{}); break;
        case torch::kFloat:    launch(0.f); break;
        default: TORCH_CHECK(false, "layer_norm_mod_backward_mod: unsupported dtype ", input.scalar_type());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dscale, dshift};
}

namespace {

struct QkInputs {
    torch::Tensor x, weight, cos, sin;
    bool rope = false;
};
// The launch's geometry, read from the real input after the Meta branch's return.
struct QkGeometry {
    long long rows = 0;
    int tokens = 0, heads = 0, width = 0;
};
QkGeometry qk_geometry(const torch::Tensor& x) {
    const auto sizes = fb::launch_sizes(x);
    return {sizes[0] * sizes[1] * sizes[2], static_cast<int>(sizes[1]), static_cast<int>(sizes[2]),
            static_cast<int>(sizes[3])};
}

QkInputs qk_inputs(const torch::Tensor& x, const torch::Tensor& weight,
                   const torch::Tensor& cos, const torch::Tensor& sin) {
    TORCH_CHECK(qk_norm_rope_supported(x), "qk_norm_rope: unsupported input");
    QkInputs in;
    in.x = x.contiguous();
    // (Dims: inside a PlanTrace the row bound is a guard, and the tables' sizes are formulas, never constants)
    const auto tokens = fb::dim(x, 1), width = fb::dim(x, 3);
    TORCH_CHECK(fb::dim(x, 0) * tokens * fb::dim(x, 2) <= 0x7fffffffLL * kWarps,
                "qk_norm_rope: too many rows for one launch");
    TORCH_CHECK(weight.defined() && fb::weight_numel(weight) == width, "qk_norm_rope: weight must be [Dh]");
    in.weight = weight.to(x.device()).to(x.scalar_type()).contiguous();
    in.rope = cos.defined();
    if (in.rope) {
        TORCH_CHECK(sin.defined() && fb::numel(cos) == tokens * width && fb::numel(sin) == fb::numel(cos),
                    "qk_norm_rope: cos/sin must be [L, Dh]");
        in.cos = cos.to(torch::kFloat32).contiguous();
        in.sin = sin.to(torch::kFloat32).contiguous();
    }
    return in;
}

}  // namespace

torch::Tensor qk_norm_rope(const torch::Tensor& x, const torch::Tensor& weight,
                           const torch::Tensor& cos, const torch::Tensor& sin, double eps)
{
    c10::cuda::OptionalCUDAGuard guard;
    if (x.is_cuda()) guard.set_device(x.device());
    const auto in = qk_inputs(x, weight, cos, sin);
    auto out = fb::empty({fb::dim(x, 0), fb::dim(x, 2), fb::dim(x, 1), fb::dim(x, 3)}, in.x.options());
    if (in.x.is_meta()) return out;
    const auto geo = qk_geometry(in.x);
    if (geo.rows == 0) return out;
    const auto stream = at::cuda::getCurrentCUDAStream(in.x.device().index());
    const auto blocks = static_cast<unsigned>((geo.rows + kWarps - 1) / kWarps);
    const auto launch = [&](auto element) {
        using T = decltype(element);
        if (in.rope)
            qk_norm_rope_kernel<T, true><<<blocks, kThreads, 0, stream.stream()>>>(
                reinterpret_cast<const T*>(in.x.const_data_ptr()),
                reinterpret_cast<const T*>(in.weight.const_data_ptr()),
                in.cos.const_data_ptr<float>(), in.sin.const_data_ptr<float>(),
                reinterpret_cast<T*>(out.mutable_data_ptr()),
                geo.rows, geo.tokens, geo.heads, geo.width, static_cast<float>(eps));
        else
            qk_norm_rope_kernel<T, false><<<blocks, kThreads, 0, stream.stream()>>>(
                reinterpret_cast<const T*>(in.x.const_data_ptr()),
                reinterpret_cast<const T*>(in.weight.const_data_ptr()), nullptr, nullptr,
                reinterpret_cast<T*>(out.mutable_data_ptr()),
                geo.rows, geo.tokens, geo.heads, geo.width, static_cast<float>(eps));
    };
    switch (in.x.scalar_type()) {
        case torch::kBFloat16: launch(__nv_bfloat16{}); break;
        case torch::kHalf:     launch(__half{}); break;
        case torch::kFloat:    launch(0.f); break;
        default: TORCH_CHECK(false, "qk_norm_rope: unsupported dtype ", in.x.scalar_type());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor qk_norm_rope_backward(const torch::Tensor& x, const torch::Tensor& weight,
                                    const torch::Tensor& cos, const torch::Tensor& sin,
                                    const torch::Tensor& grad, double eps)
{
    c10::cuda::OptionalCUDAGuard guard;
    if (x.is_cuda()) guard.set_device(x.device());
    const auto in = qk_inputs(x, weight, cos, sin);
    TORCH_CHECK(fb::rank(grad) == 4 && fb::dim(grad, 0) == fb::dim(x, 0) && fb::dim(grad, 1) == fb::dim(x, 2)
                && fb::dim(grad, 2) == fb::dim(x, 1) && fb::dim(grad, 3) == fb::dim(x, 3),
                "qk_norm_rope_backward: grad must be [B, H, L, Dh]");
    // Attention's backward returns the gradient as a transposed view of
    // [B, L, H, Dh] storage. Read that storage as it lies rather than copy it
    // into [B, H, L, Dh] order.
    const auto typed = grad.to(in.x.scalar_type());
    const bool grad_as_input = !fb::is_contiguous(typed) && fb::is_contiguous(typed.transpose(1, 2));
    const auto upstream = grad_as_input ? typed.transpose(1, 2) : typed.contiguous();
    auto out = torch::empty_like(in.x);
    if (in.x.is_meta()) return out;
    const auto geo = qk_geometry(in.x);
    if (geo.rows == 0) return out;
    const auto stream = at::cuda::getCurrentCUDAStream(in.x.device().index());
    const auto blocks = static_cast<unsigned>((geo.rows + kWarps - 1) / kWarps);
    const auto launch = [&](auto element) {
        using T = decltype(element);
        if (in.rope)
            qk_norm_rope_backward_kernel<T, true><<<blocks, kThreads, 0, stream.stream()>>>(
                reinterpret_cast<const T*>(in.x.const_data_ptr()),
                reinterpret_cast<const T*>(in.weight.const_data_ptr()),
                in.cos.const_data_ptr<float>(), in.sin.const_data_ptr<float>(),
                reinterpret_cast<const T*>(upstream.const_data_ptr()),
                reinterpret_cast<T*>(out.mutable_data_ptr()),
                geo.rows, geo.tokens, geo.heads, geo.width, static_cast<float>(eps), grad_as_input);
        else
            qk_norm_rope_backward_kernel<T, false><<<blocks, kThreads, 0, stream.stream()>>>(
                reinterpret_cast<const T*>(in.x.const_data_ptr()),
                reinterpret_cast<const T*>(in.weight.const_data_ptr()), nullptr, nullptr,
                reinterpret_cast<const T*>(upstream.const_data_ptr()),
                reinterpret_cast<T*>(out.mutable_data_ptr()),
                geo.rows, geo.tokens, geo.heads, geo.width, static_cast<float>(eps), grad_as_input);
    };
    switch (in.x.scalar_type()) {
        case torch::kBFloat16: launch(__nv_bfloat16{}); break;
        case torch::kHalf:     launch(__half{}); break;
        case torch::kFloat:    launch(0.f); break;
        default: TORCH_CHECK(false, "qk_norm_rope_backward: unsupported dtype ", in.x.scalar_type());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace foxburrow::fused
