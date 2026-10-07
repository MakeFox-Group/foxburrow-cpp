// Fused RMSNorm(+weight) for the H3 DiT hot loop.
//
// rms_norm_w() as torch ops is ~7 kernel launches and 4 full tensor passes:
// upcast copy, pow(2), mean-reduce, add-eps+rsqrt, two multiplies, downcast.
// Profiled on the 5090 (768x768x85f H3 job, nsys): the elementwise soup this
// belongs to was ~27% of ALL GPU time -- pow_tensor_scalar alone had 36k
// launches. This kernel is ONE launch, ONE read and ONE write per element,
// fp32 accumulation in registers -- the same arithmetic to the same precision
// (fp32 math on bf16 inputs, bf16 store), so outputs are bit-comparable.
//
// One thread block per row; rows up to 16k elements handled by a strided
// register loop with a shared-memory tree reduction for the sum of squares.

#include "foxburrow/fused_norm.hpp"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <climits>

namespace foxburrow::fused {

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

template <typename T, bool kHasW>
__global__ void rms_norm_w_kernel(const T* __restrict__ x,
                                  const float* __restrict__ w,
                                  T* __restrict__ out,
                                  long long rows, int cols, float eps)
{
    __shared__ float red[kThreads / 32];
    const long long row = blockIdx.x;
    if (row >= rows) return;
    const T* xr = x + row * cols;
    T* yr = out + row * cols;

    float ss = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = to_f32<T>(xr[c]);
        ss += v * v;
    }
    // warp reduce then block reduce
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < blockDim.x / 32) ? red[threadIdx.x] : 0.f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float inv = rsqrtf(red[0] / static_cast<float>(cols) + eps);

    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = to_f32<T>(xr[c]) * inv;
        if constexpr (kHasW) v *= w[c];
        yr[c] = from_f32<T>(v);
    }
}

// Variant with the adaLN modulate fused as an epilogue: after the norm (and
// optional affine), y = y * (1 + scale[m, c]) + shift[m, c] where m =
// row_map[row] selects the segment's adaLN row. This removes the per-segment
// mul_/add_ passes entirely -- the modulate rides the norm's single write.
template <typename T, bool kHasW>
__global__ void rms_norm_mod_kernel(const T* __restrict__ x,
                                    const float* __restrict__ w,
                                    const float* __restrict__ scale,   // [M, cols]
                                    const float* __restrict__ shift,   // [M, cols]
                                    const int* __restrict__ row_map,   // [rows]
                                    T* __restrict__ out,
                                    long long rows, int cols, float eps)
{
    __shared__ float red[kThreads / 32];
    const long long row = blockIdx.x;
    if (row >= rows) return;
    const T* xr = x + row * cols;
    T* yr = out + row * cols;
    const int m = row_map[row];
    const float* sc = scale + static_cast<long long>(m) * cols;
    const float* sh = shift + static_cast<long long>(m) * cols;

    float ss = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = to_f32<T>(xr[c]);
        ss += v * v;
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < blockDim.x / 32) ? red[threadIdx.x] : 0.f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float inv = rsqrtf(red[0] / static_cast<float>(cols) + eps);

    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = to_f32<T>(xr[c]) * inv;
        if constexpr (kHasW) v *= w[c];
        v = v * (1.f + sc[c]) + sh[c];
        yr[c] = from_f32<T>(v);
    }
}

template <typename T>
torch::Tensor launch(const torch::Tensor& x2d, const torch::Tensor& w_f32,
                     double eps)
{
    const auto rows = x2d.size(0);
    const auto cols = static_cast<int>(x2d.size(1));
    auto out = at::empty_like(x2d);
    if (rows == 0) return out;   // a zero-row grid is an invalid launch, not an empty result
    auto stream = at::cuda::getCurrentCUDAStream(x2d.device().index());
    const dim3 grid(static_cast<unsigned>(rows));
    const bool has_w = w_f32.defined();
    if (has_w) {
        rms_norm_w_kernel<T, true><<<grid, kThreads, 0, stream.stream()>>>(
            reinterpret_cast<const T*>(x2d.const_data_ptr()),
            w_f32.const_data_ptr<float>(),
            reinterpret_cast<T*>(out.mutable_data_ptr()),
            rows, cols, static_cast<float>(eps));
    } else {
        rms_norm_w_kernel<T, false><<<grid, kThreads, 0, stream.stream()>>>(
            reinterpret_cast<const T*>(x2d.const_data_ptr()),
            nullptr,
            reinterpret_cast<T*>(out.mutable_data_ptr()),
            rows, cols, static_cast<float>(eps));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

template <typename T>
torch::Tensor launch_mod(const torch::Tensor& x2d, const torch::Tensor& w_f32,
                         const torch::Tensor& sc, const torch::Tensor& sh,
                         const torch::Tensor& row_map, double eps)
{
    const auto rows = x2d.size(0);
    const auto cols = static_cast<int>(x2d.size(1));
    auto out = at::empty_like(x2d);
    if (rows == 0) return out;   // a zero-row grid is an invalid launch, not an empty result
    auto stream = at::cuda::getCurrentCUDAStream(x2d.device().index());
    const dim3 grid(static_cast<unsigned>(rows));
    if (w_f32.defined()) {
        rms_norm_mod_kernel<T, true><<<grid, kThreads, 0, stream.stream()>>>(
            reinterpret_cast<const T*>(x2d.const_data_ptr()),
            w_f32.const_data_ptr<float>(),
            sc.const_data_ptr<float>(), sh.const_data_ptr<float>(),
            row_map.const_data_ptr<int>(),
            reinterpret_cast<T*>(out.mutable_data_ptr()),
            rows, cols, static_cast<float>(eps));
    } else {
        rms_norm_mod_kernel<T, false><<<grid, kThreads, 0, stream.stream()>>>(
            reinterpret_cast<const T*>(x2d.const_data_ptr()),
            nullptr,
            sc.const_data_ptr<float>(), sh.const_data_ptr<float>(),
            row_map.const_data_ptr<int>(),
            reinterpret_cast<T*>(out.mutable_data_ptr()),
            rows, cols, static_cast<float>(eps));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace

torch::Tensor rms_norm_mod_fused(const torch::Tensor& x, const torch::Tensor& w,
                                 double eps, const torch::Tensor& scale_rows,
                                 const torch::Tensor& shift_rows,
                                 const torch::Tensor& row_map)
{
    if (x.is_meta()) {
        auto input = x.contiguous();
        auto scale = scale_rows.to(torch::kFloat32).contiguous();
        auto shift = shift_rows.to(torch::kFloat32).contiguous();
        auto weight = w.defined() && w.numel() ? w.to(x.device()).to(torch::kFloat32).contiguous() : torch::Tensor();
        return torch::empty_like(input);
    }
    TORCH_CHECK(x.is_cuda(), "rms_norm_mod_fused: CUDA only");
    c10::cuda::CUDAGuard guard(x.device());
    auto xc = x.contiguous();
    const auto cols = xc.size(-1);
    auto x2d = xc.view({-1, cols});
    TORCH_CHECK(row_map.dtype() == torch::kInt && row_map.is_cuda()
                && row_map.numel() == x2d.size(0),
                "rms_norm_mod_fused: row_map must be int32 [rows] on device");
    auto sc = scale_rows.to(torch::kFloat32).contiguous();
    auto sh = shift_rows.to(torch::kFloat32).contiguous();
    TORCH_CHECK(sc.size(-1) == cols && sh.size(-1) == cols,
                "rms_norm_mod_fused: scale/shift width mismatch");
    torch::Tensor w_f32;
    if (w.defined() && w.numel() > 0)
        w_f32 = w.to(x.device()).to(torch::kFloat32).contiguous();
    torch::Tensor out;
    switch (x.scalar_type()) {
        case torch::kBFloat16: out = launch_mod<__nv_bfloat16>(x2d, w_f32, sc, sh, row_map, eps); break;
        case torch::kHalf:     out = launch_mod<__half>(x2d, w_f32, sc, sh, row_map, eps); break;
        case torch::kFloat:    out = launch_mod<float>(x2d, w_f32, sc, sh, row_map, eps); break;
        default: TORCH_CHECK(false, "rms_norm_mod_fused: unsupported dtype");
    }
    return out.view(xc.sizes());
}

namespace {

// SwiGLU in one pass: out[i, j] = silu(h[i, j]) * h[i, F + j]. The torch
// version (silu kernel + in-place mul) launches twice and traverses [S, F]
// three times; this reads h once and writes once. fp32 math on bf16 values,
// matching torch's opmath behaviour for silu on reduced dtypes.
template <typename T>
__global__ void swiglu_kernel(const T* __restrict__ h, T* __restrict__ out,
                              long long rows, long long f)
{
    const long long total = rows * f;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += stride) {
        const long long r = i / f, c = i - r * f;
        const float g = to_f32<T>(h[r * (2 * f) + c]);
        const float v = to_f32<T>(h[r * (2 * f) + f + c]);
        const float sg = g / (1.f + expf(-g));   // precise expf: matches torch opmath, keeps the trajectory near reference
        out[i] = from_f32<T>(sg * v);
    }
}

template <typename T>
__global__ void geglu_kernel(const T* __restrict__ h, T* __restrict__ out,
                             long long total, int width)
{
    const long long stride = static_cast<long long>(blockDim.x) * gridDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += stride) {
        const long long row = i / width;
        const long long source = row * width + i;
        const float value = to_f32<T>(h[source]);
        const float gate = to_f32<T>(h[source + width]);
        constexpr float alpha = 0.70710678118654752440f;
        // Match native exact GELU, including its stored low-precision
        // intermediate. Keeping the unrounded GELU in float here would
        // change the denoising trajectory.
        const T activated = from_f32<T>(gate * 0.5f * (1.f + erff(gate * alpha)));
        out[i] = from_f32<T>(value * to_f32<T>(activated));
    }
}

// d/dh of geglu_kernel's out = value * gelu(gate), h = [value | gate]:
//   dValue = dY * gelu(gate)            (gelu rounded as the forward stores it)
//   dGate  = dY * value * (Phi(gate) + gate * phi(gate))
// One thread per output element writes both halves of its row.
template <typename T>
__global__ void geglu_backward_kernel(const T* __restrict__ h, const T* __restrict__ grad,
                                      T* __restrict__ out, long long total, int width)
{
    const long long stride = static_cast<long long>(blockDim.x) * gridDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += stride) {
        const long long row = i / width;
        const long long source = row * width + i;
        const float value = to_f32<T>(h[source]);
        const float gate = to_f32<T>(h[source + width]);
        const float upstream = to_f32<T>(grad[i]);
        constexpr float alpha = 0.70710678118654752440f;       // 1 / sqrt(2)
        constexpr float density = 0.39894228040143267794f;     // 1 / sqrt(2 pi)
        const float cumulative = 0.5f * (1.f + erff(gate * alpha));
        const float activated = to_f32<T>(from_f32<T>(gate * cumulative));
        out[source] = from_f32<T>(upstream * activated);
        out[source + width] = from_f32<T>(
            upstream * value * (cumulative + gate * density * expf(-0.5f * gate * gate)));
    }
}

}  // namespace

torch::Tensor geglu_fused_backward(const torch::Tensor& h, const torch::Tensor& grad, int64_t ffn)
{
    TORCH_CHECK(h.dim() > 0 && ffn > 0 && ffn <= INT_MAX / 2 && h.size(-1) == 2 * ffn
                && grad.numel() * 2 == h.numel(),
                "geglu_fused_backward: expected h [..., 2*ffn] and grad [..., ffn]");
    TORCH_CHECK(h.is_cuda() || h.is_meta(), "geglu_fused_backward: CUDA or Meta only");
    c10::cuda::OptionalCUDAGuard guard;
    if (h.is_cuda()) guard.set_device(h.device());
    const auto input = h.contiguous();
    const auto upstream = grad.to(h.scalar_type()).contiguous();
    auto output = torch::empty_like(input);
    if (h.is_meta() || output.numel() == 0) return output;
    const auto stream = at::cuda::getCurrentCUDAStream(h.get_device());
    const auto total = upstream.numel();
    const auto blocks = static_cast<int>(std::min<int64_t>((total + kThreads - 1) / kThreads, 65535));
    switch (h.scalar_type()) {
        case torch::kHalf:
            geglu_backward_kernel<__half><<<blocks, kThreads, 0, stream.stream()>>>(
                reinterpret_cast<const __half*>(input.const_data_ptr()),
                reinterpret_cast<const __half*>(upstream.const_data_ptr()),
                reinterpret_cast<__half*>(output.mutable_data_ptr()), total, static_cast<int>(ffn));
            break;
        case torch::kBFloat16:
            geglu_backward_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream.stream()>>>(
                reinterpret_cast<const __nv_bfloat16*>(input.const_data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(upstream.const_data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(output.mutable_data_ptr()), total, static_cast<int>(ffn));
            break;
        case torch::kFloat:
            geglu_backward_kernel<float><<<blocks, kThreads, 0, stream.stream()>>>(
                input.const_data_ptr<float>(), upstream.const_data_ptr<float>(),
                output.mutable_data_ptr<float>(), total, static_cast<int>(ffn));
            break;
        default: TORCH_CHECK(false, "geglu_fused_backward: unsupported dtype ", h.scalar_type());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

torch::Tensor geglu_fused(const torch::Tensor& h, int64_t ffn)
{
    TORCH_CHECK(h.dim() > 0 && ffn > 0 && ffn <= INT_MAX / 2 && h.size(-1) == 2 * ffn,
                "geglu_fused: expected [..., 2*ffn] tensor");
    auto shape = h.sizes().vec();
    shape.back() = ffn;
    // The CPU path is used for host execution only, never CUDA admission.
    if (!h.is_meta() && !h.is_cuda()) {
        return h.narrow(-1, 0, ffn) * torch::gelu(h.narrow(-1, ffn, ffn));
    }
    c10::cuda::OptionalCUDAGuard guard;
    if (h.is_cuda()) guard.set_device(h.device());
    auto input = h.contiguous();
    auto output = torch::empty(shape, h.options());
    if (h.is_meta() || output.numel() == 0) return output;
    const auto stream = at::cuda::getCurrentCUDAStream(h.get_device());
    const auto total = output.numel();
    const auto blocks = static_cast<int>(std::min<int64_t>((total + kThreads - 1) / kThreads, 65535));
    switch (h.scalar_type()) {
        case torch::kHalf:
            geglu_kernel<__half><<<blocks, kThreads, 0, stream.stream()>>>(
                reinterpret_cast<const __half*>(input.const_data_ptr()),
                reinterpret_cast<__half*>(output.mutable_data_ptr()), total, static_cast<int>(ffn));
            break;
        case torch::kBFloat16:
            geglu_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream.stream()>>>(
                reinterpret_cast<const __nv_bfloat16*>(input.const_data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(output.mutable_data_ptr()), total, static_cast<int>(ffn));
            break;
        case torch::kFloat:
            geglu_kernel<float><<<blocks, kThreads, 0, stream.stream()>>>(
                input.const_data_ptr<float>(), output.mutable_data_ptr<float>(), total, static_cast<int>(ffn));
            break;
        default: TORCH_CHECK(false, "geglu_fused: unsupported dtype ", h.scalar_type());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

torch::Tensor swiglu_fused(const torch::Tensor& h, int64_t ffn)
{
    if (h.is_meta()) {
        auto input = h.contiguous();
        auto shape = input.sizes().vec();
        TORCH_CHECK(!shape.empty() && shape.back() == 2 * ffn, "SwiGLU shape mismatch");
        shape.back() = ffn;
        return torch::empty(shape, input.options());
    }
    TORCH_CHECK(h.is_cuda() && h.size(-1) == 2 * ffn,
                "swiglu_fused: expected [..., 2*ffn] CUDA tensor");
    c10::cuda::CUDAGuard guard(h.device());
    auto hc = h.contiguous();
    auto h2d = hc.view({-1, 2 * ffn});
    const long long rows = h2d.size(0);
    auto out = at::empty({rows, ffn}, h.options());
    if (rows == 0) return out;   // zero blocks is an invalid launch, not an empty result
    auto stream = at::cuda::getCurrentCUDAStream(h.device().index());
    const long long total = rows * ffn;
    const int blocks = static_cast<int>(std::min<long long>(
        (total + kThreads - 1) / kThreads, 65535));
    switch (h.scalar_type()) {
        case torch::kBFloat16:
            swiglu_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream.stream()>>>(
                reinterpret_cast<const __nv_bfloat16*>(h2d.const_data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(out.mutable_data_ptr()), rows, ffn);
            break;
        case torch::kHalf:
            swiglu_kernel<__half><<<blocks, kThreads, 0, stream.stream()>>>(
                reinterpret_cast<const __half*>(h2d.const_data_ptr()),
                reinterpret_cast<__half*>(out.mutable_data_ptr()), rows, ffn);
            break;
        default: TORCH_CHECK(false, "swiglu_fused: unsupported dtype");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    // sizes.back() only after proving there IS a back(): the compiler cannot
    // see that a tensor always has at least one dimension, so under -Werror
    // it reads the unguarded call as a possible index of -1.
    auto sizes = hc.sizes().vec();
    TORCH_CHECK(!sizes.empty(), "swiglu_fused: input has no dimensions");
    sizes.back() = ffn;
    return out.view(sizes);
}

torch::Tensor rms_norm_w_fused(const torch::Tensor& x, const torch::Tensor& w,
                               double eps)
{
    if (x.is_meta()) {
        const auto input = x.contiguous();
        const auto weight = w.defined() && w.numel() ? w.to(x.device()).to(torch::kFloat32).contiguous() : torch::Tensor();
        return torch::empty_like(input);
    }
    TORCH_CHECK(x.is_cuda(), "rms_norm_w_fused: CUDA tensors only");
    c10::cuda::CUDAGuard guard(x.device());
    auto xc = x.contiguous();
    const auto cols = xc.size(-1);
    auto x2d = xc.view({-1, cols});
    torch::Tensor w_f32;
    if (w.defined() && w.numel() > 0)
        w_f32 = w.to(x.device()).to(torch::kFloat32).contiguous();
    torch::Tensor out;
    switch (x.scalar_type()) {
        case torch::kBFloat16: out = launch<__nv_bfloat16>(x2d, w_f32, eps); break;
        case torch::kHalf:     out = launch<__half>(x2d, w_f32, eps); break;
        case torch::kFloat:    out = launch<float>(x2d, w_f32, eps); break;
        default:
            TORCH_CHECK(false, "rms_norm_w_fused: unsupported dtype ",
                        x.scalar_type());
    }
    return out.view(xc.sizes());
}

}  // namespace foxburrow::fused
