#include "foxburrow/plan_access.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/plan_offsets.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/plan_trace.hpp"
#include "foxburrow/weights.hpp"
// INT8 W8A8 + ConvRot. See include/foxburrow/int8_convrot.hpp for the format and
// why the rotation is mathematically free.
//
// Two custom kernels, and both exist to avoid materialising a large intermediate:
//
//   convrot_quantize_rows_kernel  — fused fast Hadamard transform + per-row int8
//     quantisation. The rotated activation stays in shared memory and is never
//     written to global. Composing this out of torch ops instead
//     (reshape -> matmul by a [256,256] H -> abs -> amax -> div -> round -> to(int8))
//     would write and re-read a full [tokens, K] tensor three times over.
//
//   int8_rescale_kernel — the GEMM epilogue. at::_int_mm returns int32 [M, N] and
//     the result needs out = acc * row_scale * col_scale + bias. Expressing that
//     as broadcasting torch ops materialises an fp32 [M, N] temporary; on a packed
//     H3 sequence (M ~ 22600, N = 14336) that single temporary is 1.3 GB, per
//     linear, per block, per step. This reads the int32 once and writes the output
//     dtype once.

#include "foxburrow/int8_convrot.hpp"
#include "foxburrow/sdxl_fp8_gemm.hpp"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <spdlog/spdlog.h>

#include <atomic>
#include <map>
#include <mutex>
#include <stdexcept>
#include <tuple>

namespace foxburrow::int8cr {

namespace {

constexpr int kThreads = 256;
// The grouped (large-K) quantise kernel maps ONE thread to ONE element of a
// 256-wide ConvRot group and loads a whole group per iteration; both facts
// require this equality. Compile-time so it cannot drift silently.
static_assert(kThreads == kGroupSize, "convrot grouped kernel assumes kThreads == kGroupSize");

// One radix-4 butterfly against the REGULAR Hadamard h4:
//
//   n0 =  o0 + o1 + o2 - o3      n0 = S - 2*o3
//   n1 =  o0 + o1 - o2 + o3  ==  n1 = S - 2*o2      with S = o0+o1+o2+o3
//   n2 =  o0 - o1 + o2 + o3      n2 = S - 2*o1
//   n3 = -o0 + o1 + o2 + o3      n3 = S - 2*o0
//
// The right-hand form is 3 adds for S plus 4 fma, against 12 adds for the naive
// form. Note the REVERSAL: output k depends on input 3-k. That is a property of
// this matrix, not a transcription slip -- h4 has -1 on the anti-diagonal and +1
// everywhere else, i.e. h4 = J - 2*I_anti.
__device__ __forceinline__ void butterfly4(float& o0, float& o1, float& o2, float& o3) {
    const float s = o0 + o1 + o2 + o3;
    const float n0 = fmaf(-2.0f, o3, s);
    const float n1 = fmaf(-2.0f, o2, s);
    const float n2 = fmaf(-2.0f, o1, s);
    const float n3 = fmaf(-2.0f, o0, s);
    o0 = n0; o1 = n1; o2 = n2; o3 = n3;
}

template <typename T>
__device__ __forceinline__ float to_f(T v);
template <>
__device__ __forceinline__ float to_f<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
template <>
__device__ __forceinline__ float to_f<__half>(__half v) { return __half2float(v); }
template <>
__device__ __forceinline__ float to_f<float>(float v) { return v; }

template <typename T>
__device__ __forceinline__ T from_f(float v);
template <>
__device__ __forceinline__ __nv_bfloat16 from_f<__nv_bfloat16>(float v) { return __float2bfloat16(v); }
template <>
__device__ __forceinline__ __half from_f<__half>(float v) { return __float2half(v); }
template <>
__device__ __forceinline__ float from_f<float>(float v) { return v; }

// Fused ConvRot + per-row int8 quantisation.
//
// One block per row. The whole row lives in shared memory as fp32 for the
// duration: the four butterfly stages run in place, then the row's absmax is
// reduced and the scale applied in the same pass. fp32 rather than the input
// dtype is deliberate -- the eager reference rotates and divides in bf16, and
// carrying 8 mantissa bits through four accumulate stages before an 8-bit
// quantisation throws away precision for nothing. The rotation is orthogonal, so
// this cannot change magnitudes; it only stops rounding from compounding.
// Per-group ConvRot on one 256-float tile held in shared memory. The transform
// is a Kronecker product of four radix-4 stages and is INDEPENDENT per 256-wide
// group -- only the row's absmax couples groups -- which is what makes the
// large-K path below possible without staging the whole row.
__device__ __forceinline__ void convrot_group_tile(float* tile) {
    #pragma unroll
    for (int stride = 1; stride <= 64; stride <<= 2) {
        // 64 quads per group; each of the first 64 threads takes one.
        if (threadIdx.x < 64) {
            const int r   = threadIdx.x;
            const int lo  = r % stride;
            const int hi  = r / stride;
            const int base = hi * (stride << 2) + lo;
            float a = tile[base];
            float b = tile[base + stride];
            float c = tile[base + 2 * stride];
            float d = tile[base + 3 * stride];
            butterfly4(a, b, c, d);
            tile[base]              = a;
            tile[base + stride]     = b;
            tile[base + 2 * stride] = c;
            tile[base + 3 * stride] = d;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float block_max(float v, float* red) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < kThreads / 32) ? red[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            w = fmaxf(w, __shfl_down_sync(0xffffffffu, w, off));
        if (lane == 0) red[0] = w;
    }
    __syncthreads();
    return red[0];
}

// One block per row, the whole row staged in dynamic shared memory (K floats).
// This is the fast path and it is byte-identical to what shipped; it needs
// K*4 bytes of opt-in smem, which every model here fits EXCEPT the 32B text
// encoder's down_proj (K = 25600 -> 100 KiB), which is over sm_120's opt-in
// ceiling (~99 KiB) and made cudaFuncSetAttribute fail with invalid argument.
template <typename T>
__global__ void convrot_quantize_rows_kernel(
    const T* __restrict__ x, int8_t* __restrict__ q, float* __restrict__ scale,
    int64_t K, int64_t groups)
{
    extern __shared__ float row[];
    const int64_t m = blockIdx.x;
    const T* __restrict__ xr = x + m * K;

    for (int64_t i = threadIdx.x; i < K; i += kThreads)
        row[i] = to_f<T>(xr[i]);
    __syncthreads();

    // Four radix-4 stages at strides 1, 4, 16, 64 -- the Kronecker factorisation
    // of the 256-point transform. Every stage touches K/4 quads; with 256 threads
    // that is K/1024 quads each.
    const int64_t quads = K >> 2;
    #pragma unroll
    for (int stride = 1; stride <= 64; stride <<= 2) {
        for (int64_t t = threadIdx.x; t < quads; t += kThreads) {
            const int64_t per_group = 64;                 // quads per group
            const int64_t g   = t / per_group;
            const int64_t r   = t - g * per_group;
            const int64_t lo  = r % stride;
            const int64_t hi  = r / stride;
            const int64_t base = g * kGroupSize + hi * (stride << 2) + lo;
            float a = row[base];
            float b = row[base + stride];
            float c = row[base + 2 * stride];
            float d = row[base + 3 * stride];
            butterfly4(a, b, c, d);
            row[base]              = a;
            row[base + stride]     = b;
            row[base + 2 * stride] = c;
            row[base + 3 * stride] = d;
        }
        __syncthreads();
    }

    constexpr float kNorm = 1.0f / 16.0f;
    float amax = 0.0f;
    for (int64_t i = threadIdx.x; i < K; i += kThreads) {
        const float v = row[i] * kNorm;
        row[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    __shared__ float red[kThreads / 32];
    const float rmax = block_max(amax, red);

    const float s = fmaxf(rmax / 127.0f, 1e-30f);
    if (threadIdx.x == 0) scale[m] = s;
    const float inv = 1.0f / s;

    int8_t* __restrict__ qr = q + m * K;
    for (int64_t i = threadIdx.x; i < K; i += kThreads) {
        const float v = fminf(fmaxf(rintf(row[i] * inv), -128.0f), 127.0f);
        qr[i] = static_cast<int8_t>(v);
    }
    (void)groups;
}

// LARGE-K path: one block per row, NO whole-row staging. Two passes over the
// row's 256-wide groups through a single 1 KiB static tile:
//   pass 1: transform each group, accumulate the row absmax;
//   pass 2: transform each group AGAIN and quantise with the row scale.
// The transform is recomputed rather than stored because storing it IS the
// whole-row buffer this path exists to avoid. It is four radix-4 stages over
// 256 floats per group -- trivially cheap next to the GEMM it feeds. Numerics
// are identical to the fast path: same butterflies, same normalisation, same
// absmax->scale->rint, in the same order per element.
template <typename T>
__global__ void convrot_quantize_rows_grouped_kernel(
    const T* __restrict__ x, int8_t* __restrict__ q, float* __restrict__ scale,
    int64_t K, int64_t groups)
{
    __shared__ float tile[kGroupSize];
    __shared__ float red[kThreads / 32];
    const int64_t m = blockIdx.x;
    const T* __restrict__ xr = x + m * K;
    constexpr float kNorm = 1.0f / 16.0f;

    // Pass 1: absmax over the transformed row.
    float amax = 0.0f;
    for (int64_t g = 0; g < groups; ++g) {
        const int64_t base = g * kGroupSize;
        // kThreads == kGroupSize == 256: one element per thread.
        tile[threadIdx.x] = to_f<T>(xr[base + threadIdx.x]);
        __syncthreads();
        convrot_group_tile(tile);
        amax = fmaxf(amax, fabsf(tile[threadIdx.x] * kNorm));
        __syncthreads();
    }
    const float rmax = block_max(amax, red);
    const float s = fmaxf(rmax / 127.0f, 1e-30f);
    if (threadIdx.x == 0) scale[m] = s;
    const float inv = 1.0f / s;

    // Pass 2: recompute and quantise.
    int8_t* __restrict__ qr = q + m * K;
    for (int64_t g = 0; g < groups; ++g) {
        const int64_t base = g * kGroupSize;
        tile[threadIdx.x] = to_f<T>(xr[base + threadIdx.x]);
        __syncthreads();
        convrot_group_tile(tile);
        const float v = fminf(fmaxf(rintf(tile[threadIdx.x] * kNorm * inv), -128.0f), 127.0f);
        qr[base + threadIdx.x] = static_cast<int8_t>(v);
        __syncthreads();
    }
}

// acc[M,N] int32 -> out[M,N] T, applying the rank-1 rescale and bias.
// Vectorised 4-wide along N; the tail is handled scalar.
template <typename T>
__global__ void int8_rescale_kernel(
    const int32_t* __restrict__ acc, const float* __restrict__ row_scale,
    const float* __restrict__ col_scale, const float* __restrict__ bias,
    T* __restrict__ out, int64_t M, int64_t N)
{
    const int64_t total = M * N;
    int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x * 4;
    for (; i < total; i += step) {
        const int64_t m = i / N;
        const int64_t n = i - m * N;
        const float rs = row_scale[m];
        if (n + 4 <= N && m == (i + 3) / N) {
            const int4 a = *reinterpret_cast<const int4*>(acc + i);
            const int32_t* av = reinterpret_cast<const int32_t*>(&a);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v = static_cast<float>(av[k]) * rs * col_scale[n + k];
                if (bias) v += bias[n + k];
                out[i + k] = from_f<T>(v);
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int64_t j = i + k;
                if (j >= total) break;
                const int64_t mm = j / N;
                const int64_t nn = j - mm * N;
                float v = static_cast<float>(acc[j]) * row_scale[mm] * col_scale[nn];
                if (bias) v += bias[nn];
                out[j] = from_f<T>(v);
            }
        }
    }
}

// Shared-memory opt-in is per (function, device) and sticky, so do it once.
// Without it a row wider than 48 KiB of fp32 -- i.e. K > 12288, which the H3 MLP
// hits at K = 14336 -- fails to launch with cudaErrorInvalidValue.
// Returns false (instead of throwing) when the driver refuses — the caller
// falls back to the grouped kernel (round-6 audit). The refusal is not only
// "bytes > opt-in cap": the cap applies to dynamic PLUS the kernel's static
// shared (`red[kThreads/32]`), so a K whose K*4 lands within that static
// footprint of the cap passed the caller's gate and used to throw here,
// killing the job for a legal K (K = cap/4 is always a group multiple).
bool ensure_dynamic_smem(const void* fn, int device, std::size_t bytes) noexcept {
    static std::mutex mu;
    static std::map<std::pair<const void*, int>, std::size_t> done;
    std::lock_guard<std::mutex> lk(mu);
    auto key = std::make_pair(fn, device);
    auto it = done.find(key);
    if (it != done.end() && it->second >= bytes) return true;
    auto err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(bytes));
    if (err != cudaSuccess) {
        (void)cudaGetLastError();   // non-sticky; clear so the fallback launch is clean
        static std::atomic<int> warned{0};
        if (warned.fetch_add(1) < 4)
            spdlog::warn("int8-convrot: cannot reserve {} bytes of dynamic shared memory "
                         "({}) — using the grouped kernel", bytes, cudaGetErrorString(err));
        return false;
    }
    done[key] = bytes;
    return true;
}

}  // namespace

bool has_int8_tensorcores(torch::Device device) {
    if (device.is_meta()) {
        const auto* scope = MetaOperatorPlanningScope::current();
        if (!scope) throw std::logic_error("INT8 Meta capability query requires a native target");
        device = torch::Device(torch::kCUDA, scope->cuda_index());
    }
    if (!device.is_cuda()) return false;
    const auto* p = at::cuda::getDeviceProperties(device.index());
    // int8 tensor cores (mma.s8) land on sm_75; every card in the fleet is well
    // past that. The check exists so a CPU/older path can be chosen rather than
    // failing inside cuBLASLt.
    return p->major > 7 || (p->major == 7 && p->minor >= 5);
}

bool has_hand_written_int8_gemm(torch::Device device) {
    if (device.is_meta()) {
        const auto* scope = MetaOperatorPlanningScope::current();
        if (!scope) throw std::logic_error("INT8 Meta capability query requires a native target");
        device = torch::Device(torch::kCUDA, scope->cuda_index());
    }
    if (!device.is_cuda()) return false;
    const auto* p = at::cuda::getDeviceProperties(device.index());
    return p->major * 10 + p->minor >= 89;   // (sdxl_fp8::gemm's own floor)
}

namespace {
std::atomic<bool> g_force_grouped{false};
}
void set_convrot_force_grouped(bool on) { g_force_grouped.store(on, std::memory_order_relaxed); }

std::pair<torch::Tensor, torch::Tensor>
rotate_and_quantize_rows(const torch::Tensor& x, int64_t group_size, int64_t row_align) {
    TORCH_CHECK(x.dim() == 2, "int8-convrot: expected a 2-D activation, got ", x.dim(), "-D");
    TORCH_CHECK(group_size == kGroupSize,
                "int8-convrot: only group size ", kGroupSize, " is implemented, got ", group_size);
    const int64_t K = fb::raw_size(x, 1);   // (the layer's input features: a constant of the key, pinned)
    TORCH_CHECK(K % group_size == 0,
                "int8-convrot: input features ", K, " not divisible by group size ", group_size);

    auto xc = x.contiguous();
    const auto dim_m = fb::dim(x, 0), dim_k = fb::dim(x, 1);   // (formulas inside a PlanTrace)
    TORCH_CHECK(row_align >= 1, "int8-convrot: row alignment ", row_align);
    // The rows the GEMM wants (a multiple of `row_align`) are made here, in the one allocation, whatever M
    // is: a pad that only aligns never decides anything (an aligned M and an unaligned one allocate alike,
    // so a plan has no "is M a multiple" branch to split on: plan design E20).
    const auto padded_m = foxburrow::plan::align_up(dim_m, row_align);
    auto q     = fb::empty({padded_m, dim_k}, xc.options().dtype(torch::kInt8));
    auto scale = fb::empty({dim_m, 1}, xc.options().dtype(torch::kFloat32));
    if (x.is_meta() || dim_m == 0) return {q, scale};
    const int64_t M = dim_m.value();   // (a real input: a constant, no guard)

    const c10::cuda::CUDAGuard guard(xc.device());
    auto stream = at::cuda::getCurrentCUDAStream(xc.device().index());
    // (the pad rows are zeros: they contribute nothing to the products that survive. The kernels below
    // write rows < M only.)
    if (const int64_t pad_rows = padded_m.value() - M; pad_rows > 0)
        AT_CUDA_CHECK(cudaMemsetAsync(q.data_ptr<int8_t>() + M * K, 0,
                                      static_cast<std::size_t>(pad_rows) * static_cast<std::size_t>(K), stream));
    const std::size_t smem = static_cast<std::size_t>(K) * sizeof(float);
    const int64_t groups = K / group_size;

    // Whole-row staging needs K*4 bytes of opt-in dynamic smem. Ask the DEVICE
    // what it allows rather than assuming: sm_120 consumer parts cap opt-in at
    // ~99 KiB, so the 32B text encoder's K = 25600 down_proj (100 KiB) failed
    // cudaFuncSetAttribute with "invalid argument" and killed every H3 HIGH
    // job that selected the int8_convrot encoder. Past the ceiling, use the
    // grouped two-pass kernel (1 KiB static smem, any K). Cached per device.
    static std::mutex cap_mu;
    static std::map<int, std::size_t> smem_cap;
    std::size_t cap = 0;
    {
        std::lock_guard<std::mutex> lk(cap_mu);
        auto it = smem_cap.find(xc.device().index());
        if (it == smem_cap.end()) {
            int v = 0;
            if (cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                                       xc.device().index()) != cudaSuccess || v <= 0)
                v = 48 * 1024;   // conservative if the query fails
            it = smem_cap.emplace(xc.device().index(), static_cast<std::size_t>(v)).first;
        }
        cap = it->second;
    }
    const bool grouped = smem > cap || g_force_grouped.load(std::memory_order_relaxed);

    AT_DISPATCH_SWITCH(xc.scalar_type(), "int8_convrot_quantize",
        AT_DISPATCH_CASE(at::ScalarType::BFloat16, [&] {
            auto fn = convrot_quantize_rows_kernel<__nv_bfloat16>;
            // Grouped when the gate says so OR when the opt-in is refused
            // (static + dynamic over the cap — see ensure_dynamic_smem).
            if (grouped || !ensure_dynamic_smem(reinterpret_cast<const void*>(fn),
                                                xc.device().index(), smem)) {
                convrot_quantize_rows_grouped_kernel<__nv_bfloat16><<<M, kThreads, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr()),
                    q.data_ptr<int8_t>(), scale.data_ptr<float>(), K, groups);
                return;
            }
            fn<<<M, kThreads, smem, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr()),
                q.data_ptr<int8_t>(), scale.data_ptr<float>(), K, groups);
        })
        AT_DISPATCH_CASE(at::ScalarType::Half, [&] {
            auto fn = convrot_quantize_rows_kernel<__half>;
            // Grouped when the gate says so OR when the opt-in is refused
            // (static + dynamic over the cap — see ensure_dynamic_smem).
            if (grouped || !ensure_dynamic_smem(reinterpret_cast<const void*>(fn),
                                                xc.device().index(), smem)) {
                convrot_quantize_rows_grouped_kernel<__half><<<M, kThreads, 0, stream>>>(
                    reinterpret_cast<const __half*>(xc.data_ptr()),
                    q.data_ptr<int8_t>(), scale.data_ptr<float>(), K, groups);
                return;
            }
            fn<<<M, kThreads, smem, stream>>>(
                reinterpret_cast<const __half*>(xc.data_ptr()),
                q.data_ptr<int8_t>(), scale.data_ptr<float>(), K, groups);
        })
        AT_DISPATCH_CASE(at::ScalarType::Float, [&] {
            auto fn = convrot_quantize_rows_kernel<float>;
            // Grouped when the gate says so OR when the opt-in is refused
            // (static + dynamic over the cap — see ensure_dynamic_smem).
            if (grouped || !ensure_dynamic_smem(reinterpret_cast<const void*>(fn),
                                                xc.device().index(), smem)) {
                convrot_quantize_rows_grouped_kernel<float><<<M, kThreads, 0, stream>>>(
                    xc.data_ptr<float>(),
                    q.data_ptr<int8_t>(), scale.data_ptr<float>(), K, groups);
                return;
            }
            fn<<<M, kThreads, smem, stream>>>(
                xc.data_ptr<float>(),
                q.data_ptr<int8_t>(), scale.data_ptr<float>(), K, groups);
        })
    );
    AT_CUDA_CHECK(cudaGetLastError());
    return {q, scale};
}

torch::Tensor int8_convrot_transposed(const torch::Tensor& weight) {
    TORCH_CHECK(weight.scalar_type() == torch::kInt8 && weight.dim() == 2,
                "int8-convrot: weight must be int8 [N, K]");
    const auto stored = fb::weight_sizes(weight);
    const int64_t N = stored[0], K = stored[1];
    const int64_t Kp = ((K + 7) / 8) * 8, Np = ((N + 7) / 8) * 8;
    auto wb = weight.t();                    // [K, N]
    if (Kp != K || Np != N) wb = at::pad(wb, {0, Np - N, 0, Kp - K});
    return wb.contiguous();
}

torch::Tensor int8_convrot_linear(const torch::Tensor& input,
                                  const torch::Tensor& weight,
                                  const torch::Tensor& weight_scale,
                                  const torch::Tensor& bias,
                                  int64_t group_size,
                                  bool weight_transposed,
                                  Int8Gemm gemm) {
    TORCH_CHECK(weight.scalar_type() == torch::kInt8,
                "int8-convrot: weight must be int8, got ", weight.scalar_type());
    TORCH_CHECK(weight.dim() == 2, "int8-convrot: weight must be [N, K]");

    // A transposed weight is [Kp, Np], padded; the true N is the scale's
    // length and the true K the input's width.
    // (the weight's sizes are constants of the key; the input's features too, pinned)
    const auto weight_shape = fb::weight_sizes(weight);
    const int64_t N = weight_transposed
        ? (fb::weight_numel(weight_scale) > 1 ? fb::weight_numel(weight_scale) : weight_shape[1])
        : weight_shape[0];
    const int64_t K = weight_transposed ? fb::raw_size(input, -1) : weight_shape[1];
    TORCH_CHECK(!weight_transposed ||
                (weight.size(0) == ((K + 7) / 8) * 8 && weight.size(1) == ((N + 7) / 8) * 8),
                "int8-convrot: transposed weight ", weight.size(0), "x", weight.size(1),
                " does not belong to a [", N, ", ", K, "] layer");
    TORCH_CHECK(input.size(-1) == K,
                "int8-convrot: input features ", input.size(-1), " != weight K ", K);

    using foxburrow::plan::Dim;
    auto shape = fb::shape(input);
    auto x2d = fb::gemm_rows(input, K);
    const auto dim_m = fb::dim(x2d, 0);
    if (dim_m == 0) { shape.back() = N; return fb::reshape(fb::empty({0, N}, input.options()), shape); }   // a 0-block launch is invalid, not empty

    // Named rather than a structured binding: these are captured by the dispatch
    // lambdas below, which is only legal for structured bindings from C++20.
    // (cuBLASLt's int8 GEMM wants M a multiple of 32; the hand-written one takes any M)
    constexpr int64_t kIntMmRowAlign = 32;
    auto qr = rotate_and_quantize_rows(x2d, group_size, gemm == Int8Gemm::HandWritten ? 1 : kIntMmRowAlign);
    auto q  = qr.first;
    auto rs = qr.second;

    if (gemm == Int8Gemm::HandWritten) {
        // One kernel: s8 x s8 summed in s32, scaled by the row and column scales, biased and
        // rounded to the output's format in its epilogue. The allocations below are the real
        // run's and the planning trace's alike (the kernel itself allocates nothing).
        const auto dtype = input.scalar_type();
        if (weight_transposed)
            throw std::logic_error("int8-convrot: the hand-written GEMM reads the weight as stored, [N, K]");
        if (dtype != at::kHalf && dtype != at::kBFloat16)
            throw std::logic_error("int8-convrot: the hand-written GEMM stores fp16 or bf16, not " +
                                   std::string(c10::toString(dtype)));
        if (K % 128 || N % 8 || fb::weight_numel(weight_scale) != N)
            throw std::logic_error("int8-convrot: the hand-written GEMM does not cover K=" + std::to_string(K) +
                                   " N=" + std::to_string(N) + " with " + std::to_string(fb::weight_numel(weight_scale)) +
                                   " weight scale(s)");
        if (!has_hand_written_int8_gemm(input.device()))
            throw std::runtime_error("int8-convrot: the hand-written GEMM needs an sm_89 or newer card");
        // The kernel reads the bias in the output's format and adds it in fp32 before the one
        // rounding. A bias in another format would be rounded to it first (cuBLASLt's path adds
        // an fp32 bias unrounded): refused rather than computed differently.
        const bool biased = bias.defined() && fb::weight_numel(bias) > 0;
        if (biased && bias.scalar_type() != dtype)
            throw std::logic_error("int8-convrot: the hand-written GEMM takes its bias in the output's format (" +
                                   std::string(c10::toString(dtype)) + "), not " +
                                   std::string(c10::toString(bias.scalar_type())));
        auto column_scale = weight_scale.to(torch::kFloat32).reshape({-1}).contiguous();
        auto out = fb::empty({dim_m, N}, input.options());
        torch::Tensor bias_out;
        if (biased) bias_out = bias.contiguous();
        if (!input.is_meta()) {
            const torch::Tensor none;
            const auto stored = weight.contiguous();
            if (!sdxl_fp8::gemm(q, stored, rs.reshape({-1}), column_scale, bias_out, none,
                                sdxl_fp8::Epilogue::Plain, out)) {
                // What is left of sdxl_fp8::gemm's conditions once the checks above passed: an
                // operand on another device, or one not 16-byte aligned (the arena places every
                // allocation on kAlign = 512). Named, so a refusal says which.
                const auto at16 = [](const torch::Tensor& t) {
                    return reinterpret_cast<std::uintptr_t>(t.const_data_ptr()) % 16;
                };
                throw std::logic_error(
                    "int8-convrot: the hand-written GEMM refused a call its conditions cover: activation on " +
                    q.device().str() + " (address mod 16 = " + std::to_string(at16(q)) + "), weight on " +
                    stored.device().str() + " (" + std::to_string(at16(stored)) + "), output on " +
                    out.device().str() + " (" + std::to_string(at16(out)) + "), scales on " +
                    rs.device().str() + " / " + column_scale.device().str());
            }
        }
        shape.back() = N;
        return fb::reshape(out, shape);
    }

    // at::_int_mm is cuBLASLt's int8 GEMM. It is picky about shapes -- M a
    // multiple of 32, K and N of 8 -- so pad rather than fall off the tensor-core
    // path. The padding rows/cols are dropped before the epilogue, and zeros
    // contribute nothing to the dot products that survive. The rows are padded where `q` is made
    // (rotate_and_quantize_rows), for every M alike; K and N are the layer's, constants.
    const auto dim_mp = fb::dim(q, 0);
    const int64_t Kp = ((K + 7) / 8) * 8;
    const int64_t Np = ((N + 7) / 8) * 8;
    auto qa = q;
    auto wb = weight_transposed ? weight : weight.t();   // [K, N]
    if (Kp != K)
        qa = fb::pad(qa, {0, Kp - K, 0, 0});
    if (!weight_transposed && (Kp != K || Np != N))
        wb = at::pad(wb, {0, Np - N, 0, Kp - K});
    auto acc = [&] {
        auto qa_dense = qa.contiguous();
        auto wb_dense = wb.contiguous();
        return input.is_meta()
            ? fb::empty({dim_mp, Np}, input.options().dtype(at::kInt))
            : at::_int_mm(qa_dense, wb_dense);
    }();
    // (the pad rows off, for every M alike: a view, all of it when M is aligned)
    acc = fb::narrow(acc, 0, 0, dim_m);
    if (Np != N)
        acc = fb::narrow(acc, 1, 0, N);
    acc = acc.contiguous();

    auto cs = weight_scale.to(torch::kFloat32).reshape({-1}).contiguous();
    TORCH_CHECK(cs.numel() == N || cs.numel() == 1,
                "int8-convrot: weight scale must be scalar or per-output-channel, got ",
                cs.numel(), " for N=", N);
    if (fb::weight_numel(cs) == 1) cs = cs.expand({N}).contiguous();

    auto out = fb::empty({dim_m, N}, input.options());
    torch::Tensor bf;
    if (bias.defined() && fb::weight_numel(bias) > 0) bf = bias.to(torch::kFloat32).contiguous();

    if (input.is_meta()) { shape.back() = N; return fb::reshape(out, shape); }
    const int64_t M = dim_m.value();   // (a real input: a constant, no guard)
    const c10::cuda::CUDAGuard guard(input.device());
    auto stream = at::cuda::getCurrentCUDAStream(input.device().index());
    const int64_t total = M * N;
    const int threads = 256;
    const int64_t want = (total + threads * 4 - 1) / (threads * 4);
    const int blocks = static_cast<int>(std::min<int64_t>(want, 65535));

    AT_DISPATCH_SWITCH(input.scalar_type(), "int8_convrot_rescale",
        AT_DISPATCH_CASE(at::ScalarType::BFloat16, [&] {
            int8_rescale_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
                acc.data_ptr<int32_t>(), rs.data_ptr<float>(), cs.data_ptr<float>(),
                bf.defined() ? bf.data_ptr<float>() : nullptr,
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, N);
        })
        AT_DISPATCH_CASE(at::ScalarType::Half, [&] {
            int8_rescale_kernel<__half><<<blocks, threads, 0, stream>>>(
                acc.data_ptr<int32_t>(), rs.data_ptr<float>(), cs.data_ptr<float>(),
                bf.defined() ? bf.data_ptr<float>() : nullptr,
                reinterpret_cast<__half*>(out.data_ptr()), M, N);
        })
        AT_DISPATCH_CASE(at::ScalarType::Float, [&] {
            int8_rescale_kernel<float><<<blocks, threads, 0, stream>>>(
                acc.data_ptr<int32_t>(), rs.data_ptr<float>(), cs.data_ptr<float>(),
                bf.defined() ? bf.data_ptr<float>() : nullptr,
                out.data_ptr<float>(), M, N);
        })
    );
    AT_CUDA_CHECK(cudaGetLastError());

    shape.back() = N;
    return fb::reshape(out, shape);
}

namespace {
using HadamardKey = std::tuple<int64_t, int, int, int>;
std::mutex& hadamard_mu() {
    static std::mutex mu;
    return mu;
}
std::map<HadamardKey, torch::Tensor>& hadamard_cache() {
    static std::map<HadamardKey, torch::Tensor> cache;
    return cache;
}
HadamardKey hadamard_key(int64_t size, torch::Device device, c10::ScalarType dtype) {
    return std::make_tuple(size, static_cast<int>(device.type()), static_cast<int>(device.index()),
                           static_cast<int>(dtype));
}
// The normalised regular Hadamard of `size` on `device` -- under the caller's scopes: a card's is made at boot in
// its own named weight slot (make_card_constants), never inside a stage.
torch::Tensor build_hadamard(int64_t size, torch::Device device, c10::ScalarType dtype) {
    TORCH_CHECK(size >= 4 && (size & (size - 1)) == 0,
                "int8-convrot: Hadamard size must be a power of two, got ", size);
    int64_t n = 4;
    while (n < size) { n *= 4; }
    TORCH_CHECK(n == size, "int8-convrot: Hadamard size must be a power of FOUR, got ", size);

    // (a constant: outside any plan's trace and Meta pool -- 9.6 (c10'): an embedding dequantised inside a traced
    //  plan built it there, and aten::kron, which has no shape rule, discarded moss_text_encode's template,
    //  12-22 01:32)
    const plan::PlanTracePause untraced;
    const MetaAllocationTracePause unpooled;
    // (its values made on the host -- no kernel on any stage's stream -- then put on the device once; on a card the
    //  upload is waited for BEFORE the matrix is published, so another lane's stream never reads it half-written
    //  (the cache is shared by every lane of the card))
    const auto host = at::TensorOptions().dtype(torch::kFloat32);
    auto h4 = at::tensor({1.f, 1.f, 1.f, -1.f,
                          1.f, 1.f, -1.f, 1.f,
                          1.f, -1.f, 1.f, 1.f,
                          -1.f, 1.f, 1.f, 1.f}, host).reshape({4, 4});
    auto h = h4;
    for (int64_t cur = 4; cur < size; cur *= 4) h = at::kron(h, h4);
    h = (h / std::sqrt(static_cast<double>(size))).to(dtype).contiguous();
    if (device.is_cuda()) {
        h = transfer_prepared_tensor(h, device);
        // (the copy alone waited for -- an event recorded behind it on the stream transfer_prepared_tensor used,
        //  the thread's current one)
        at::cuda::CUDAEvent copied;
        copied.record(at::cuda::getCurrentCUDAStream(device.index()));
        copied.synchronize();
    } else if (!device.is_cpu()) {
        h = h.to(device);
    }
    return h;
}
}  // namespace

void make_card_constants(torch::Device device) {
    TORCH_CHECK(device.is_cuda(), "int8-convrot: a card's constants are made on a CUDA device");
    std::lock_guard<std::mutex> lk(hadamard_mu());
    const auto key = hadamard_key(kGroupSize, device, torch::kFloat32);
    if (hadamard_cache().count(key)) return;
    hadamard_cache().emplace(key, build_hadamard(kGroupSize, device, torch::kFloat32));
}

const torch::Tensor& hadamard_regular(int64_t size, torch::Device device,
                                      c10::ScalarType dtype) {
    std::lock_guard<std::mutex> lk(hadamard_mu());
    const auto key = hadamard_key(size, device, dtype);
    if (const auto it = hadamard_cache().find(key); it != hadamard_cache().end()) return it->second;
    // (a card's rotation is its boot's: made inside a stage it was a block of that stage's pool held for the
    //  process, the stage's off-program work its plan never declared -- E35, moss_text_encode's 0.25 MiB)
    if (device.is_cuda())
        throw std::logic_error("int8-convrot: the Hadamard rotation (size " + std::to_string(size) + ", dtype " +
                               std::string(c10::toString(dtype)) + ") on cuda:" + std::to_string(device.index()) +
                               " was not made at boot (make_card_constants)");
    return hadamard_cache().emplace(key, build_hadamard(size, device, dtype)).first->second;
}

torch::Tensor dequantize_weight(const torch::Tensor& weight_i8,
                                const torch::Tensor& weight_scale,
                                int64_t group_size, c10::ScalarType dtype) {
    TORCH_CHECK(weight_i8.dim() == 2, "int8-convrot: weight must be [N, K]");
    // (the sizes as traced code reads them: a weight's are constants, an embedding's gathered rows a symbol in
    //  the token count -- one dequantisation for both, so a plan's trace makes what the card makes; 9.6 (c10'))
    const auto N = fb::dim(weight_i8, 0), K = fb::dim(weight_i8, 1);
    TORCH_CHECK(K.value() % group_size == 0,
                "int8-convrot: K ", K.value(), " not divisible by group size ", group_size);
    auto w = weight_i8.to(torch::kFloat32) *
             fb::reshape(weight_scale.to(torch::kFloat32), {N, plan::Dim(1)}).to(weight_i8.device());
    // R is symmetric, so rotating again returns the original basis.
    const auto& h = hadamard_regular(group_size, weight_i8.device(), torch::kFloat32);
    const auto groups = plan::floordiv(K, plan::Dim(group_size));
    return fb::reshape(fb::matmul(fb::reshape(w, {N, groups, plan::Dim(group_size)}), h), {N, K}).to(dtype);
}


namespace {

// W4A8 dequant: two output columns per byte. Bandwidth-bound; the LUT lives in
// shared memory (16 floats), the fp8 group scale is decoded in-register. rintf
// is round-half-to-even, matching comfy_kitchen's libdevice.rint exactly.
__global__ void w4_dequant_kernel(const std::uint8_t* __restrict__ q,
                                  const __nv_fp8_e4m3* __restrict__ srel,
                                  const float* __restrict__ cb,
                                  bool has_cb,
                                  std::int8_t* __restrict__ out,
                                  long long n, long long k_half,
                                  long long groups_per_row, long long group_size)
{
    __shared__ float lut[16];
    if (threadIdx.x < 16)
        lut[threadIdx.x] = has_cb ? cb[threadIdx.x]
                                  : static_cast<float>(static_cast<int>(threadIdx.x) - 8);
    __syncthreads();
    const long long total = n * k_half;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const long long row = idx / k_half;
        const long long col = idx - row * k_half;          // packed byte column
        const std::uint8_t byte = q[idx];
        const float s = static_cast<float>(srel[row * groups_per_row
                                                + (2 * col) / group_size]);
        const float vl = lut[byte & 0xF] * s;
        const float vh = lut[(byte >> 4) & 0xF] * s;
        const long long o = row * (2 * k_half) + 2 * col;
        out[o]     = static_cast<std::int8_t>(fminf(fmaxf(rintf(vl), -127.f), 127.f));
        out[o + 1] = static_cast<std::int8_t>(fminf(fmaxf(rintf(vh), -127.f), 127.f));
    }
}

// W6A8 dequant (comfy_kitchen's 6-bit storage): a row is the K/2-byte nibble
// plane of each code's low 4 bits (even column = low nibble), then a K/4-byte
// plane of its top 2 bits (column c in byte c/4 at bit 2*(c%4)). Codes are
// uniform, value = code - 32, times the group's fp8 scale, rounded half-to-even
// and clamped to [-127, 127] -- _dequant_int4_grouped_to_int8 in
// comfy_kitchen/backends/eager/w4a8_int8.py. Two columns per thread, as above.
__global__ void w6_dequant_kernel(const std::uint8_t* __restrict__ q,
                                  const __nv_fp8_e4m3* __restrict__ srel,
                                  std::int8_t* __restrict__ out,
                                  long long n, long long k,
                                  long long groups_per_row, long long group_size)
{
    const long long k_half = k / 2, row_bytes = (3 * k) / 4;
    const long long total = n * k_half;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const long long row = idx / k_half;
        const long long j = idx - row * k_half;            // nibble byte: columns 2j, 2j+1
        const std::uint8_t* r = q + row * row_bytes;
        const std::uint8_t low = r[j];
        const long long c0 = 2 * j, c1 = c0 + 1;
        const std::uint8_t top = r[k_half + (c0 >> 2)];    // c0 and c1 share the byte
        const int code0 = (low & 0xF) | (((top >> (2 * (c0 & 3))) & 3) << 4);
        const int code1 = ((low >> 4) & 0xF) | (((top >> (2 * (c1 & 3))) & 3) << 4);
        const float s = static_cast<float>(srel[row * groups_per_row + c0 / group_size]);
        const float v0 = static_cast<float>(code0 - 32) * s;
        const float v1 = static_cast<float>(code1 - 32) * s;
        const long long o = row * k + c0;
        out[o]     = static_cast<std::int8_t>(fminf(fmaxf(rintf(v0), -127.f), 127.f));
        out[o + 1] = static_cast<std::int8_t>(fminf(fmaxf(rintf(v1), -127.f), 127.f));
    }
}

}  // namespace

torch::Tensor dequant_grouped_to_int8(const torch::Tensor& qdata,
                                      const torch::Tensor& s_rel,
                                      const torch::Tensor& codebook,
                                      int64_t group_size)
{
    TORCH_CHECK((qdata.is_cuda() || qdata.is_meta()) && qdata.dim() == 2 && qdata.dtype() == torch::kInt8,
                "grouped int8: qdata must be CUDA int8 [N, K*bits/8]");
    TORCH_CHECK((s_rel.is_cuda() || s_rel.is_meta()) && s_rel.dim() == 2
                && s_rel.scalar_type() == at::kFloat8_e4m3fn,
                "grouped int8: s_rel must be CUDA float8_e4m3fn [N, K/group]");
    TORCH_CHECK(group_size > 0 && (group_size % 2) == 0,
                "grouped int8: group_size must be even (two columns of one byte share a group)");
    const auto packed = fb::weight_sizes(qdata), scales = fb::weight_sizes(s_rel);   // (a weight's: constants)
    const auto n = packed[0], cols = packed[1];
    TORCH_CHECK(scales[0] == n, "grouped int8: s_rel rows mismatch");
    // K from the scale grid, the bit depth from the packed width (comfy_kitchen's _w4a8_geometry).
    const auto k = scales[1] * group_size;
    const int bits = (cols * 2 == k) ? 4 : (cols * 4 == 3 * k) ? 6 : 0;
    TORCH_CHECK(bits != 0, "grouped int8: packed width ", cols, " holds K=", k,
                " at neither 4 nor 6 bits");
    TORCH_CHECK(bits == 4 || k % 4 == 0, "grouped int8: 6-bit K=", k, " is not a multiple of 4");
    const bool has_cb = codebook.defined() && fb::weight_numel(codebook) == 16;
    TORCH_CHECK(bits == 4 || !codebook.defined() || codebook.numel() == 0,
                "grouped int8: 6-bit storage is uniform and takes no codebook");
    auto qc = qdata.contiguous();
    auto sc = s_rel.contiguous();
    auto out = at::empty({n, k}, qdata.options());
    if (qdata.is_meta()) return out;
    c10::cuda::CUDAGuard guard(qdata.device());
    const long long total = static_cast<long long>(n) * (k / 2);
    const int blocks = static_cast<int>(std::min<long long>(
        (total + kThreads - 1) / kThreads, 65535));
    auto stream = at::cuda::getCurrentCUDAStream(qdata.device().index());
    if (bits == 4) {
        auto cb = has_cb ? codebook.to(torch::kFloat32).contiguous() : torch::Tensor();
        w4_dequant_kernel<<<blocks, kThreads, 0, stream.stream()>>>(
            reinterpret_cast<const std::uint8_t*>(qc.data_ptr<std::int8_t>()),
            reinterpret_cast<const __nv_fp8_e4m3*>(sc.data_ptr()),
            has_cb ? cb.data_ptr<float>() : nullptr,
            has_cb,
            out.data_ptr<std::int8_t>(),
            n, cols, scales[1], group_size);
    } else {
        w6_dequant_kernel<<<blocks, kThreads, 0, stream.stream()>>>(
            reinterpret_cast<const std::uint8_t*>(qc.data_ptr<std::int8_t>()),
            reinterpret_cast<const __nv_fp8_e4m3*>(sc.data_ptr()),
            out.data_ptr<std::int8_t>(),
            n, k, scales[1], group_size);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace foxburrow::int8cr
