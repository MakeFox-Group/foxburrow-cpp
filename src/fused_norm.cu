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
// Wide rows: one thread block per row; rows up to 16k elements handled by a
// strided register loop with a shared-memory tree reduction for the sum of
// squares. Narrow rows (a q/k norm has 64- or 128-wide rows and millions of
// them): one warp per row, eight rows per block, the same sum in the same
// order (rms_norm_w_narrow_kernel).
//
// The weight, and the modulate's scale and shift, are read in the dtype they
// are stored in: converting them to fp32 first was an allocation and a launch
// per operand on every call.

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
// Rows this wide or narrower have at most one element per thread of a wide
// block, which is what lets one warp reproduce that block's sum exactly.
constexpr int kNarrowCols = 256;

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

// Sum over the block of one float per thread: each warp's lanes by a shuffle
// tree, then the warp sums the same way. Every thread gets the result.
__device__ __forceinline__ float block_sum(float value, float* red) {
    for (int o = 16; o > 0; o >>= 1) value += __shfl_down_sync(0xffffffffu, value, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = value;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < blockDim.x / 32) ? red[threadIdx.x] : 0.f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    return red[0];
}

template <typename T, typename W, bool kHasW>
__global__ void rms_norm_w_kernel(const T* __restrict__ x,
                                  const W* __restrict__ w,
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
    const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(cols) + eps);

    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = to_f32<T>(xr[c]) * inv;
        if constexpr (kHasW) v *= to_f32<W>(w[c]);
        yr[c] = from_f32<T>(v);
    }
}

// The same for rows of at most kNarrowCols elements, one warp per row. The
// wide kernel gives such a row one element per thread, sums each of its
// eight warps by a shuffle tree and then the eight warp sums by the same
// tree. Here lane l of the row's warp holds the elements the wide block's
// lane l of every warp holds, runs the same tree once per segment of 32, and
// lane 0 combines the segment sums in the order the second tree does:
// ((s0 + s4) + (s2 + s6)) + ((s1 + s5) + (s3 + s7)). The bits are the same.
template <typename T, typename W, bool kHasW>
__global__ void rms_norm_w_narrow_kernel(const T* __restrict__ x,
                                         const W* __restrict__ w,
                                         T* __restrict__ out,
                                         long long rows, int cols, float eps)
{
    constexpr int kSegments = kNarrowCols / 32;
    const long long row = static_cast<long long>(blockIdx.x) * (kThreads / 32) + (threadIdx.x >> 5);
    if (row >= rows) return;   // the whole warp leaves together
    const int lane = threadIdx.x & 31;
    const T* xr = x + row * cols;
    T* yr = out + row * cols;

    float value[kSegments], sum[kSegments];
    for (int s = 0; s < kSegments; ++s) {
        const int c = s * 32 + lane;
        value[s] = c < cols ? to_f32<T>(xr[c]) : 0.f;
        float ss = value[s] * value[s];
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        sum[s] = ss;
    }
    float total = ((sum[0] + sum[4]) + (sum[2] + sum[6])) + ((sum[1] + sum[5]) + (sum[3] + sum[7]));
    total = __shfl_sync(0xffffffffu, total, 0);
    const float inv = rsqrtf(total / static_cast<float>(cols) + eps);

    for (int s = 0; s < kSegments; ++s) {
        const int c = s * 32 + lane;
        if (c >= cols) break;
        float v = value[s] * inv;
        if constexpr (kHasW) v *= to_f32<W>(w[c]);
        yr[c] = from_f32<T>(v);
    }
}

// Variant with the adaLN modulate fused as an epilogue: after the norm (and
// optional affine), y = y * (1 + scale[m, c]) + shift[m, c] where m =
// row_map[row] selects the segment's adaLN row. This removes the per-segment
// mul_/add_ passes entirely -- the modulate rides the norm's single write.
template <typename T, typename W, typename S, bool kHasW>
__global__ void rms_norm_mod_kernel(const T* __restrict__ x,
                                    const W* __restrict__ w,
                                    const S* __restrict__ scale,   // [M, cols]
                                    const S* __restrict__ shift,   // [M, cols]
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
    const S* sc = scale + static_cast<long long>(m) * cols;
    const S* sh = shift + static_cast<long long>(m) * cols;

    float ss = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = to_f32<T>(xr[c]);
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(cols) + eps);

    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = to_f32<T>(xr[c]) * inv;
        if constexpr (kHasW) v *= to_f32<W>(w[c]);
        v = v * (1.f + to_f32<S>(sc[c])) + to_f32<S>(sh[c]);
        yr[c] = from_f32<T>(v);
    }
}

// ---------------------------------------------------------------------------
// Backward: the input gradient (the weight, scale and shift are frozen).
// With inv = rsqrt(mean(x^2) + eps), xh = x * inv, and g the gradient of the
// normalised row before its affine parts (g = dY * w for the plain norm,
// g = dY * (1 + scale) * w with the modulate):
//   dX = inv * (g - xh * sum(g * xh) / cols).
// inv is recomputed from x as the forward computed it; the second sum is
// taken by the same fixed tree. One block per row, any width.
// ---------------------------------------------------------------------------
template <typename T, typename W, typename S, bool kHasW, bool kModulated>
__global__ void rms_norm_backward_kernel(const T* __restrict__ x,
                                         const W* __restrict__ w,
                                         const S* __restrict__ scale,
                                         const int* __restrict__ row_map,
                                         const T* __restrict__ grad,
                                         T* __restrict__ out,
                                         long long rows, int cols, float eps)
{
    __shared__ float red[kThreads / 32];
    const long long row = blockIdx.x;
    if (row >= rows) return;
    const T* xr = x + row * cols;
    const T* gr = grad + row * cols;
    T* yr = out + row * cols;
    const S* sc = nullptr;
    if constexpr (kModulated) sc = scale + static_cast<long long>(row_map[row]) * cols;

    float ss = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = to_f32<T>(xr[c]);
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(cols) + eps);

    const auto upstream = [&](int c) {
        float g = to_f32<T>(gr[c]);
        if constexpr (kModulated) g *= 1.f + to_f32<S>(sc[c]);
        if constexpr (kHasW) g *= to_f32<W>(w[c]);
        return g;
    };
    float dot = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) dot += upstream(c) * (to_f32<T>(xr[c]) * inv);
    const float mean = block_sum(dot, red) / static_cast<float>(cols);

    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        yr[c] = from_f32<T>(inv * (upstream(c) - to_f32<T>(xr[c]) * inv * mean));
}

// Calls `f` with a value of the device element type of `dtype`.
template <typename F>
void with_element(c10::ScalarType dtype, const char* what, F&& f) {
    switch (dtype) {
        case torch::kBFloat16: f(__nv_bfloat16{}); break;
        case torch::kHalf:     f(__half{}); break;
        case torch::kFloat:    f(0.f); break;
        default: TORCH_CHECK(false, what, ": unsupported dtype ", dtype);
    }
}

bool floating_element(const torch::Tensor& value) {
    return value.scalar_type() == torch::kBFloat16 || value.scalar_type() == torch::kHalf
        || value.scalar_type() == torch::kFloat;
}

// A weight (or scale, or shift) as the kernels read it: on the row's device,
// dense, in its own dtype (fp32 for one the kernels have no reader for).
// Converts only what is not already that.
torch::Tensor as_stored(const torch::Tensor& value, const torch::Device& device) {
    const auto local = value.device() == device ? value : value.to(device);
    return (floating_element(local) ? local : local.to(torch::kFloat32)).contiguous();
}

}  // namespace

torch::Tensor rms_norm_mod_fused(const torch::Tensor& x, const torch::Tensor& w,
                                 double eps, const torch::Tensor& scale_rows,
                                 const torch::Tensor& shift_rows,
                                 const torch::Tensor& row_map)
{
    TORCH_CHECK(x.is_cuda() || x.is_meta(), "rms_norm_mod_fused: CUDA only");
    const bool has_w = w.defined() && w.numel() > 0;
    // Scale and shift of one dtype are read as stored; a mixed pair goes
    // through fp32 as before.
    const bool same = scale_rows.scalar_type() == shift_rows.scalar_type() && floating_element(scale_rows);
    const auto input = x.contiguous();
    const auto sc = as_stored(same ? scale_rows : scale_rows.to(torch::kFloat32), x.device());
    const auto sh = as_stored(same ? shift_rows : shift_rows.to(torch::kFloat32), x.device());
    const auto weight = has_w ? as_stored(w, x.device()) : torch::Tensor();
    auto out = torch::empty_like(input);
    if (x.is_meta()) return out;
    c10::cuda::CUDAGuard guard(x.device());
    const auto cols = input.size(-1);
    const auto rows = cols ? input.numel() / cols : 0;
    TORCH_CHECK(row_map.dtype() == torch::kInt && row_map.is_cuda() && row_map.numel() == rows,
                "rms_norm_mod_fused: row_map must be int32 [rows] on device");
    TORCH_CHECK(sc.size(-1) == cols && sh.size(-1) == cols && sc.sizes() == sh.sizes(),
                "rms_norm_mod_fused: scale/shift width mismatch");
    TORCH_CHECK(!has_w || weight.numel() == cols, "rms_norm_mod_fused: weight width mismatch");
    if (rows == 0) return out;   // a zero-row grid is an invalid launch, not an empty result
    TORCH_CHECK(rows <= INT_MAX && cols <= INT_MAX, "rms_norm_mod_fused: geometry out of range");
    const auto stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();
    const dim3 grid(static_cast<unsigned>(rows));
    with_element(input.scalar_type(), "rms_norm_mod_fused", [&](auto element) {
        using T = decltype(element);
        with_element(sc.scalar_type(), "rms_norm_mod_fused scale", [&](auto modulate) {
            using S = decltype(modulate);
            const auto* xp = reinterpret_cast<const T*>(input.const_data_ptr());
            const auto* scp = reinterpret_cast<const S*>(sc.const_data_ptr());
            const auto* shp = reinterpret_cast<const S*>(sh.const_data_ptr());
            auto* op = reinterpret_cast<T*>(out.mutable_data_ptr());
            if (!has_w) {
                rms_norm_mod_kernel<T, float, S, false><<<grid, kThreads, 0, stream>>>(
                    xp, nullptr, scp, shp, row_map.const_data_ptr<int>(), op, rows,
                    static_cast<int>(cols), static_cast<float>(eps));
                return;
            }
            with_element(weight.scalar_type(), "rms_norm_mod_fused weight", [&](auto gain) {
                using W = decltype(gain);
                rms_norm_mod_kernel<T, W, S, true><<<grid, kThreads, 0, stream>>>(
                    xp, reinterpret_cast<const W*>(weight.const_data_ptr()), scp, shp,
                    row_map.const_data_ptr<int>(), op, rows, static_cast<int>(cols), static_cast<float>(eps));
            });
        });
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor rms_norm_backward(const torch::Tensor& x, const torch::Tensor& w, double eps,
                                const torch::Tensor& grad, const torch::Tensor& scale_rows,
                                const torch::Tensor& row_map)
{
    TORCH_CHECK(x.is_cuda() || x.is_meta(), "rms_norm_backward: CUDA or Meta only");
    TORCH_CHECK(grad.sizes() == x.sizes(), "rms_norm_backward: the gradient is not of the input's shape");
    const bool has_w = w.defined() && w.numel() > 0;
    const bool modulated = scale_rows.defined();
    const auto input = x.contiguous();
    const auto upstream = grad.to(x.scalar_type()).contiguous();
    const auto sc = modulated
        ? as_stored(floating_element(scale_rows) ? scale_rows : scale_rows.to(torch::kFloat32), x.device())
        : torch::Tensor();
    const auto weight = has_w ? as_stored(w, x.device()) : torch::Tensor();
    auto out = torch::empty_like(input);
    if (x.is_meta()) return out;
    c10::cuda::CUDAGuard guard(x.device());
    const auto cols = input.size(-1);
    const auto rows = cols ? input.numel() / cols : 0;
    TORCH_CHECK(!has_w || weight.numel() == cols, "rms_norm_backward: weight width mismatch");
    TORCH_CHECK(!modulated || (sc.size(-1) == cols && row_map.dtype() == torch::kInt && row_map.is_cuda()
                               && row_map.numel() == rows),
                "rms_norm_backward: the modulate's scale or row map does not fit the rows");
    if (rows == 0) return out;
    TORCH_CHECK(rows <= INT_MAX && cols <= INT_MAX, "rms_norm_backward: geometry out of range");
    const auto stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();
    const dim3 grid(static_cast<unsigned>(rows));
    const int* map = modulated ? row_map.const_data_ptr<int>() : nullptr;
    with_element(input.scalar_type(), "rms_norm_backward", [&](auto element) {
        using T = decltype(element);
        const auto* xp = reinterpret_cast<const T*>(input.const_data_ptr());
        const auto* gp = reinterpret_cast<const T*>(upstream.const_data_ptr());
        auto* op = reinterpret_cast<T*>(out.mutable_data_ptr());
        const auto with_weight = [&](auto&& launch) {
            if (!has_w) { launch(0.f, static_cast<const float*>(nullptr), false); return; }
            with_element(weight.scalar_type(), "rms_norm_backward weight", [&](auto gain) {
                launch(gain, reinterpret_cast<const decltype(gain)*>(weight.const_data_ptr()), true);
            });
        };
        if (!modulated) {
            with_weight([&](auto gain, const auto* wp, bool weighted) {
                using W = decltype(gain);
                if (weighted) rms_norm_backward_kernel<T, W, float, true, false><<<grid, kThreads, 0, stream>>>(
                    xp, wp, nullptr, nullptr, gp, op, rows, static_cast<int>(cols), static_cast<float>(eps));
                else rms_norm_backward_kernel<T, W, float, false, false><<<grid, kThreads, 0, stream>>>(
                    xp, wp, nullptr, nullptr, gp, op, rows, static_cast<int>(cols), static_cast<float>(eps));
            });
            return;
        }
        with_element(sc.scalar_type(), "rms_norm_backward scale", [&](auto modulate) {
            using S = decltype(modulate);
            const auto* scp = reinterpret_cast<const S*>(sc.const_data_ptr());
            with_weight([&](auto gain, const auto* wp, bool weighted) {
                using W = decltype(gain);
                if (weighted) rms_norm_backward_kernel<T, W, S, true, true><<<grid, kThreads, 0, stream>>>(
                    xp, wp, scp, map, gp, op, rows, static_cast<int>(cols), static_cast<float>(eps));
                else rms_norm_backward_kernel<T, W, S, false, true><<<grid, kThreads, 0, stream>>>(
                    xp, wp, scp, map, gp, op, rows, static_cast<int>(cols), static_cast<float>(eps));
            });
        });
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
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

// d/dh of swiglu_kernel's out = silu(g) * v, h = [g | v]:
//   dG = dY * v * sigmoid(g) * (1 + g * (1 - sigmoid(g))),   dV = dY * silu(g).
// One thread per output element writes both halves of its row.
template <typename T>
__global__ void swiglu_backward_kernel(const T* __restrict__ h, const T* __restrict__ grad,
                                       T* __restrict__ out, long long rows, long long f)
{
    const long long total = rows * f;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += stride) {
        const long long r = i / f, c = i - r * f;
        const long long gate = r * (2 * f) + c;
        const float g = to_f32<T>(h[gate]);
        const float v = to_f32<T>(h[gate + f]);
        const float upstream = to_f32<T>(grad[i]);
        const float sigmoid = 1.f / (1.f + expf(-g));
        out[gate] = from_f32<T>(upstream * v * sigmoid * (1.f + g * (1.f - sigmoid)));
        out[gate + f] = from_f32<T>(upstream * (g * sigmoid));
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
    with_element(h.scalar_type(), "swiglu_fused", [&](auto element) {
        using T = decltype(element);
        swiglu_kernel<T><<<blocks, kThreads, 0, stream.stream()>>>(
            reinterpret_cast<const T*>(h2d.const_data_ptr()),
            reinterpret_cast<T*>(out.mutable_data_ptr()), rows, ffn);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    // sizes.back() only after proving there IS a back(): the compiler cannot
    // see that a tensor always has at least one dimension, so under -Werror
    // it reads the unguarded call as a possible index of -1.
    auto sizes = hc.sizes().vec();
    TORCH_CHECK(!sizes.empty(), "swiglu_fused: input has no dimensions");
    sizes.back() = ffn;
    return out.view(sizes);
}

torch::Tensor swiglu_fused_backward(const torch::Tensor& h, const torch::Tensor& grad, int64_t ffn)
{
    TORCH_CHECK(h.dim() > 0 && ffn > 0 && h.size(-1) == 2 * ffn && grad.numel() * 2 == h.numel(),
                "swiglu_fused_backward: expected h [..., 2*ffn] and grad [..., ffn]");
    TORCH_CHECK(h.is_cuda() || h.is_meta(), "swiglu_fused_backward: CUDA or Meta only");
    c10::cuda::OptionalCUDAGuard guard;
    if (h.is_cuda()) guard.set_device(h.device());
    const auto input = h.contiguous();
    const auto upstream = grad.to(h.scalar_type()).contiguous();
    auto output = torch::empty_like(input);
    if (h.is_meta() || output.numel() == 0) return output;
    const auto stream = at::cuda::getCurrentCUDAStream(h.get_device());
    const long long rows = input.numel() / (2 * ffn);
    const long long total = rows * ffn;
    const int blocks = static_cast<int>(std::min<long long>((total + kThreads - 1) / kThreads, 65535));
    with_element(h.scalar_type(), "swiglu_fused_backward", [&](auto element) {
        using T = decltype(element);
        swiglu_backward_kernel<T><<<blocks, kThreads, 0, stream.stream()>>>(
            reinterpret_cast<const T*>(input.const_data_ptr()),
            reinterpret_cast<const T*>(upstream.const_data_ptr()),
            reinterpret_cast<T*>(output.mutable_data_ptr()), rows, ffn);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

torch::Tensor rms_norm_w_fused(const torch::Tensor& x, const torch::Tensor& w,
                               double eps, RmsNormRows form)
{
    TORCH_CHECK(x.is_cuda() || x.is_meta(), "rms_norm_w_fused: CUDA tensors only");
    const bool has_w = w.defined() && w.numel() > 0;
    const auto input = x.contiguous();
    const auto weight = has_w ? as_stored(w, x.device()) : torch::Tensor();
    auto out = torch::empty_like(input);
    if (x.is_meta()) return out;
    c10::cuda::CUDAGuard guard(x.device());
    const auto cols = input.size(-1);
    const auto rows = cols ? input.numel() / cols : 0;
    TORCH_CHECK(!has_w || weight.numel() == cols, "rms_norm_w_fused: weight width mismatch");
    if (rows == 0) return out;   // a zero-row grid is an invalid launch, not an empty result
    const bool narrow = form == RmsNormRows::Narrow || (form == RmsNormRows::Automatic && cols <= kNarrowCols);
    TORCH_CHECK(!narrow || cols <= kNarrowCols, "rms_norm_w_fused: rows too wide for the narrow form");
    const auto blocks = narrow ? (rows + kThreads / 32 - 1) / (kThreads / 32) : rows;
    TORCH_CHECK(blocks <= INT_MAX && cols <= INT_MAX, "rms_norm_w_fused: geometry out of range");
    const auto stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();
    const dim3 grid(static_cast<unsigned>(blocks));
    with_element(input.scalar_type(), "rms_norm_w_fused", [&](auto element) {
        using T = decltype(element);
        const auto* xp = reinterpret_cast<const T*>(input.const_data_ptr());
        auto* op = reinterpret_cast<T*>(out.mutable_data_ptr());
        const auto launch = [&](auto gain, const auto* wp, bool weighted) {
            using W = decltype(gain);
            const auto c = static_cast<int>(cols);
            const auto e = static_cast<float>(eps);
            if (narrow && weighted)
                rms_norm_w_narrow_kernel<T, W, true><<<grid, kThreads, 0, stream>>>(xp, wp, op, rows, c, e);
            else if (narrow)
                rms_norm_w_narrow_kernel<T, W, false><<<grid, kThreads, 0, stream>>>(xp, wp, op, rows, c, e);
            else if (weighted)
                rms_norm_w_kernel<T, W, true><<<grid, kThreads, 0, stream>>>(xp, wp, op, rows, c, e);
            else
                rms_norm_w_kernel<T, W, false><<<grid, kThreads, 0, stream>>>(xp, wp, op, rows, c, e);
        };
        if (!has_w) { launch(0.f, static_cast<const float*>(nullptr), false); return; }
        with_element(weight.scalar_type(), "rms_norm_w_fused weight", [&](auto gain) {
            launch(gain, reinterpret_cast<const decltype(gain)*>(weight.const_data_ptr()), true);
        });
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace foxburrow::fused
