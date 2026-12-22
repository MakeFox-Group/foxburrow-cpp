// Fused fp8 (E4M3) activation quantisation. See fp8_quant.hpp for why this replaced an
// ATen chain, and nvfp4_quant.cu for the same story told about NVFP4.

#include "foxburrow/plan_access.hpp"
#include <torch/types.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <atomic>
#include <cstdio>

#include "foxburrow/cuda_arena.hpp"   // fb::stage_epoch — the scratch guard below
#include "foxburrow/fp8_quant.hpp"

namespace foxburrow::fp8 {

namespace {
// An order-free scan of a whole tensor (a flag, a count, a maximum: no element's position read) reads a tensor laid
// out densely in ANY order as its storage holds it; only another layout is copied first. (9.6 (c10): the upscale's
// non-finite check copied its channels-last picture whole -- 14-28 MB a run, made by no plan -- to read it in the
// order this scan never needed.)
at::Tensor scan_storage(const at::Tensor& t) { return fb::is_non_overlapping_and_dense(t) ? t : t.contiguous(); }

constexpr float kE4M3Max = 448.0f;
constexpr int   kThreads = 256;

// Widen a kernel element to float. Plain overloads on the exact element types (not a
// generic template) so an unsupported T fails to compile instead of silently
// reinterpreting. float is here so count_nonfinite can see the fp8 SCALES, which are
// float32 -- it used to ignore them.
__device__ __forceinline__ float widen(const __nv_bfloat16& v) { return __bfloat162float(v); }
__device__ __forceinline__ float widen(const __half& v)        { return __half2float(v); }
__device__ __forceinline__ float widen(const float& v)         { return v; }

__device__ __forceinline__ __nv_fp8_storage_t to_e4m3(float v) {
    // SATFINITE clamps to +-448 in hardware, which is exactly what the .clamp() in the
    // old chain did, so the clamp is not a separate step here.
    return __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}

// ---- static scale: one pass, grid-stride ------------------------------------------
template <typename T>
__global__ void quant_static_kernel(const T* __restrict__ x,
                                    __nv_fp8_storage_t* __restrict__ out,
                                    float inv, int64_t n) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        out[i] = to_e4m3(widen(x[i]) * inv);
}

// ---- dynamic: fused abs-max, then quantise with a device-side scale ----------------
//
// NO EARLY RETURN BEFORE THE WARP REDUCTION. This is the bug nvfp4_quant.cu's
// blockamax_kernel documents at length and paid for: a thread that returns early has
// exited, and __shfl_down_sync naming it in a full mask is undefined behaviour. The
// result there was not a crash but a too-large amax, every activation quantised toward
// zero, and a finite, plausible, wrong latent. Inactive lanes carry 0.0 instead, which
// is the identity for a max over non-negative magnitudes, and every lane reaches the
// shuffle.
//
// TWO LAUNCHES (LORA-TRAINING-TODO.md 4.12, K-7). This was four: a zero fill
// of the running maximum, an atomicMax reduction into it, one thread deriving
// the scale, and the quantise. Now each block of the first launch writes its
// own maximum to a row of `partial` -- no atomics, so nothing to initialise --
// and every block of the second finishes the maximum over those rows itself,
// derives the scale and quantises its slice; block 0 writes the scale the
// GEMM reads. A maximum does not depend on the order it is taken in, so the
// scale and every quantised byte are what the four launches produced.

// Rows of `partial`: one per thread of a quantising block, so finishing the
// maximum there costs each thread one read.
constexpr int kPartialBlocks = kThreads;

// The maximum of one float per thread over the block; every thread gets it.
__device__ __forceinline__ float block_max(float a, float* warp_max) {
    for (int off = 16; off > 0; off >>= 1)
        a = fmaxf(a, __shfl_down_sync(0xffffffffu, a, off));
    if ((threadIdx.x & 31) == 0) warp_max[threadIdx.x >> 5] = a;
    __syncthreads();
    float total = 0.0f;
    for (int warp = 0; warp < kThreads / 32; ++warp) total = fmaxf(total, warp_max[warp]);
    return total;
}

template <typename T>
__global__ void block_amax_kernel(const T* __restrict__ x, float* __restrict__ partial, int64_t n) {
    __shared__ float warp_max[kThreads / 32];
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    float a = 0.0f;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        a = fmaxf(a, fabsf(widen(x[i])));
    a = block_max(a, warp_max);
    if (threadIdx.x == 0) partial[blockIdx.x] = a;
}

// The scale an activation maximum gives, and its reciprocal for the quantise.
__device__ __forceinline__ float scale_from_amax(float gmax, float* inv) {
    // CLAMP DOWN AS WELL AS UP. This clamped only the bottom (1e-12, so an
    // all-zero activation cannot give a 0 scale) and let the top run away.
    //
    // An amax of INF makes inv = 448/inf = 0, and then the quantise below
    // evaluates inf * 0 for the very element that was infinite. That is NaN.
    // So a single inf anywhere in an activation does not saturate -- it
    // POISONS THE WHOLE TENSOR through the scale, and every finite element
    // quantises to zero at the same time.
    //
    // This is also why no inf has ever been seen in this investigation. The
    // quantiser eats inf and emits NaN, so by the time anything downstream
    // looks, there is no inf left to find -- an observation that stood
    // unexplained through nine hypotheses.
    //
    // Clamping to a finite amax makes an inf element saturate to +-448 like
    // any other out-of-range value (SATFINITE, see to_e4m3) and leaves the
    // finite elements correctly scaled. Degraded, but finite and recoverable,
    // which is the difference between one bad pixel and a dead generation.
    if (!isfinite(gmax) || gmax <= 0.0f) gmax = 1.0f;
    gmax = fmaxf(gmax, 1e-12f);
    *inv = kE4M3Max / gmax;        // == 1/s, computed without a second division
    return gmax / kE4M3Max;
}

template <typename T>
__global__ void quant_dynamic_kernel(const T* __restrict__ x,
                                     __nv_fp8_storage_t* __restrict__ out,
                                     const float* __restrict__ partial, int partial_blocks,
                                     float* __restrict__ scale, int64_t n) {
    __shared__ float warp_max[kThreads / 32];
    // (Every thread reaches the reduction; see block_amax_kernel's note above.)
    const float gmax = block_max(threadIdx.x < partial_blocks ? partial[threadIdx.x] : 0.0f, warp_max);
    float k;
    const float s = scale_from_amax(gmax, &k);
    if (blockIdx.x == 0 && threadIdx.x == 0) *scale = s;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        out[i] = to_e4m3(widen(x[i]) * k);
}

// ---- NaN birthplace, device-side ---------------------------------------------------
//
// One kernel per promoted linear, NO host sync. Each block reduces "does my slice
// contain a NaN" and, if so, atomicMin's this layer's index into a single int. The
// host reads that int once, only when the forward has already been found bad.
//
// The sync-per-layer version could only be armed on a RETRY, and retries usually
// succeed -- three consecutive firings reported "the retry produced no NaN" and named
// nothing. This records on the ORIGINAL forward, which is the one that actually fails.
template <typename T>
__global__ void nan_first_kernel(const T* __restrict__ x, int64_t n, int idx,
                                 int* __restrict__ first_bad) {
    // NO EARLY RETURN before the reduction, for the reason block_amax_kernel documents:
    // a thread that has exited is still named by a full-mask shuffle, which is UB.
    bool bad = false;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = widen(x[i]);
        // NON-FINITE, not just NaN. This was `v != v`, which is blind to inf,
        // and inf is precisely what an fp16 overflow produces BEFORE anything
        // turns it into NaN. With the quantiser now saturating (SATFINITE) an
        // inf in the activation quantises to a finite 448, so a linear whose
        // INPUT carried inf reads "CLEAN IN" on the fp8 flag and then "NaN
        // OUT" when its fp16 output overflows and the next op does inf-inf.
        // That is the exact signature of the residual firing, and it would
        // send the hunt to the GEMM when the origin is an upstream overflow.
        // "Zero inf ever seen" in this investigation was measured with this
        // NaN-only test and therefore never tested for inf at all.
        bad = bad || !isfinite(v);
    }
    unsigned mask = __ballot_sync(0xffffffffu, bad);
    if ((threadIdx.x & 31) == 0 && mask != 0u) atomicMin(first_bad, idx);
}

// fp8 flavour of the same check. e4m3 NaN is the all-ones exponent AND all-ones
// mantissa, i.e. the byte 0x7F or 0xFF -- there is no inf encoding to confuse it
// with. Lets the trace see whether a linear's INPUT was already bad, which the
// bf16/half overload cannot do because the input has already been quantised.
__global__ void nan_first_fp8_kernel(const unsigned char* __restrict__ x, int64_t n,
                                     int idx, int* __restrict__ first_bad) {
    bool bad = false;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const unsigned char b = x[i] & 0x7F;
        bad = bad || (b == 0x7F);
    }
    unsigned mask = __ballot_sync(0xffffffffu, bad);
    if ((threadIdx.x & 31) == 0 && mask != 0u) atomicMin(first_bad, idx);
}

int blocks_for(int64_t n) {
    const int64_t want = (n + kThreads - 1) / kThreads;
    return (int)(want < 1 ? 1 : (want > 65535 ? 65535 : want));   // grid-stride handles the rest
}

at::Tensor make_out(const at::Tensor& x) {
    return fb::empty(fb::shape(x), x.options().dtype(at::kFloat8_e4m3fn));
}

void check_in(const at::Tensor& x) {
    TORCH_CHECK(x.is_cuda(), "fp8 quantise: input must be CUDA");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf,
                "fp8 quantise: input must be bf16 or fp16, got ", x.scalar_type());
}

}  // namespace

at::Tensor quantize_static(const at::Tensor& x_in, float inv_scale) {
    check_in(x_in);
    // SAME HAZARD FROM THE OTHER DIRECTION, guarded at the boundary rather than
    // trusted from the caller. `inv` is 1/(scale * headroom); a denormal-tiny
    // frozen scale overflows that to inf, and then every ZERO element of the
    // activation quantises as 0 * inf = NaN -- the failure fp8_calib_cache's
    // kMinPersistedActScale exists to keep off disk. The layer-level guards
    // catch it upstream; this makes the kernel itself incapable of turning a
    // bad scale into NaN, which is worth having in the one place every fp8
    // activation in the daemon passes through.
    if (!std::isfinite(inv_scale) || inv_scale == 0.0f) inv_scale = 1.0f;
    auto x = x_in.contiguous();
    auto out = make_out(x);
    const int64_t n = fb::launch_numel(x);
    if (n == 0) return out;
    const c10::cuda::CUDAGuard g(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = blocks_for(n);
    if (x.scalar_type() == at::kBFloat16) {
        quant_static_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr()),
            reinterpret_cast<__nv_fp8_storage_t*>(out.data_ptr()), inv_scale, n);
    } else {
        quant_static_kernel<__half><<<blocks, kThreads, 0, stream>>>(
            reinterpret_cast<const __half*>(x.const_data_ptr()),
            reinterpret_cast<__nv_fp8_storage_t*>(out.data_ptr()), inv_scale, n);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

DynQuant quantize_dynamic(const at::Tensor& x_in) {
    if (x_in.is_meta()) {
        const auto x = x_in.contiguous();
        const auto out = fb::empty(fb::shape(x), x.options().dtype(c10::kFloat8_e4m3fn));
        const auto scratch = at::empty({kPartialBlocks + 1}, x.options().dtype(at::kFloat));
        return {out, scratch.narrow(0, kPartialBlocks, 1)};
    }
    check_in(x_in);
    auto x = x_in.contiguous();
    auto out = make_out(x);
    auto f32 = x.options().dtype(at::kFloat);
    if (fb::launch_numel(x) == 0) { auto z = at::empty({1}, f32); z.fill_(1.0f); return {out, z}; }

    const c10::cuda::CUDAGuard g(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int64_t n = fb::launch_numel(x);
    const int partial_blocks = std::min(blocks_for(n), kPartialBlocks);
    // The quantising blocks each finish the maximum first (one read and a
    // block reduction per thread), so a thread there takes several elements
    // rather than one.
    const int quant_blocks = blocks_for((n + 7) / 8);

    // One invocation owns the rows of per-block maxima and the scale. The
    // returned scale view retains this allocation until its last GEMM
    // consumer has completed; no thread-local storage or fixed-size reuse
    // ring crosses stage boundaries. Nothing here needs initialising: the
    // first launch writes every row the second reads.
    auto scratch = at::empty({kPartialBlocks + 1}, f32);
    auto scale = scratch.narrow(0, kPartialBlocks, 1);

    if (x.scalar_type() == at::kBFloat16) {
        block_amax_kernel<__nv_bfloat16><<<partial_blocks, kThreads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr()), scratch.data_ptr<float>(), n);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        quant_dynamic_kernel<__nv_bfloat16><<<quant_blocks, kThreads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr()),
            reinterpret_cast<__nv_fp8_storage_t*>(out.data_ptr()),
            scratch.const_data_ptr<float>(), partial_blocks, scale.data_ptr<float>(), n);
    } else {
        block_amax_kernel<__half><<<partial_blocks, kThreads, 0, stream>>>(
            reinterpret_cast<const __half*>(x.const_data_ptr()), scratch.data_ptr<float>(), n);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        quant_dynamic_kernel<__half><<<quant_blocks, kThreads, 0, stream>>>(
            reinterpret_cast<const __half*>(x.const_data_ptr()),
            reinterpret_cast<__nv_fp8_storage_t*>(out.data_ptr()),
            scratch.const_data_ptr<float>(), partial_blocks, scale.data_ptr<float>(), n);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, scale};
}

// ---- LayerNorm written as e4m3 (layer_norm_dynamic) --------------------------------
//
// LayerNorm (affine) of fp16 rows, then quantize_dynamic of its fp16 output, without the
// fp16 output: one launch finds every row's mean and reciprocal deviation and the |max|
// of its fp16-rounded outputs (per block, into `partial` rows as block_amax_kernel), the
// second finishes the maximum, recomputes each row with the same arithmetic and writes
// e4m3 -- two reads of the input instead of LayerNorm's read and write plus the quantise's
// two reads. One warp per row, eight halves per lane per step, a row of at most
// kLnMaxVec * 256 halves (SDXL's are 640 and 1280).
namespace {
constexpr int kLnMaxVec = 8;

// One output, unfused (no contraction), so both launches give the same bits.
__device__ __forceinline__ float ln_value(float x, float mean, float rstd, float g, float b) {
    return __fadd_rn(__fmul_rn(__fmul_rn(__fsub_rn(x, mean), rstd), g), b);
}

__device__ __forceinline__ float warp_sum(float a) {
    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
    return a;
}

__global__ void ln_stats_amax_kernel(const __half* __restrict__ x, const __half* __restrict__ gamma,
                                     const __half* __restrict__ beta, float* __restrict__ stats,
                                     float* __restrict__ partial, int64_t rows, int C, float eps) {
    __shared__ float warp_max[kThreads / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int vecs = C / 8;
    float amax = 0.0f;
    // (Rows are warp-uniform, so every lane of a warp reaches each shuffle.)
    for (int64_t row = (int64_t)blockIdx.x * (kThreads / 32) + warp; row < rows;
         row += (int64_t)gridDim.x * (kThreads / 32)) {
        const uint4* src = reinterpret_cast<const uint4*>(x + row * C);
        uint4 v[kLnMaxVec];
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < kLnMaxVec; ++i) {
            const int c = lane + i * 32;
            if (c < vecs) {
                v[i] = src[c];
                const __half* h = reinterpret_cast<const __half*>(&v[i]);
#pragma unroll
                for (int e = 0; e < 8; ++e) sum += __half2float(h[e]);
            }
        }
        const float mean = warp_sum(sum) / C;
        float squares = 0.0f;
#pragma unroll
        for (int i = 0; i < kLnMaxVec; ++i) {
            if (lane + i * 32 < vecs) {
                const __half* h = reinterpret_cast<const __half*>(&v[i]);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float d = __half2float(h[e]) - mean;
                    squares += d * d;
                }
            }
        }
        const float rstd = rsqrtf(warp_sum(squares) / C + eps);
#pragma unroll
        for (int i = 0; i < kLnMaxVec; ++i) {
            const int c = lane + i * 32;
            if (c < vecs) {
                const __half* h = reinterpret_cast<const __half*>(&v[i]);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int col = c * 8 + e;
                    const float y = __half2float(__float2half_rn(ln_value(
                        __half2float(h[e]), mean, rstd, __half2float(gamma[col]), __half2float(beta[col]))));
                    amax = fmaxf(amax, fabsf(y));
                }
            }
        }
        if (lane == 0) {
            stats[row * 2] = mean;
            stats[row * 2 + 1] = rstd;
        }
    }
    amax = block_max(amax, warp_max);
    if (threadIdx.x == 0) partial[blockIdx.x] = amax;
}

__global__ void ln_quant_kernel(const __half* __restrict__ x, const __half* __restrict__ gamma,
                                const __half* __restrict__ beta, const float* __restrict__ stats,
                                const float* __restrict__ partial, int partial_blocks, float* __restrict__ scale,
                                __nv_fp8_storage_t* __restrict__ out, int64_t rows, int C) {
    __shared__ float warp_max[kThreads / 32];
    // (Every thread reaches the reduction; see block_amax_kernel's note above.)
    const float gmax = block_max(threadIdx.x < partial_blocks ? partial[threadIdx.x] : 0.0f, warp_max);
    float k;
    const float s = scale_from_amax(gmax, &k);
    if (blockIdx.x == 0 && threadIdx.x == 0) *scale = s;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int vecs = C / 8;
    for (int64_t row = (int64_t)blockIdx.x * (kThreads / 32) + warp; row < rows;
         row += (int64_t)gridDim.x * (kThreads / 32)) {
        const float mean = stats[row * 2], rstd = stats[row * 2 + 1];
        const uint4* src = reinterpret_cast<const uint4*>(x + row * C);
        uint2* dst = reinterpret_cast<uint2*>(out + row * C);
        for (int c = lane; c < vecs; c += 32) {
            const uint4 v = src[c];
            const __half* h = reinterpret_cast<const __half*>(&v);
            uint2 packed;
            __nv_fp8_storage_t* q = reinterpret_cast<__nv_fp8_storage_t*>(&packed);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int col = c * 8 + e;
                // The fp16 LayerNorm output, then quantize_dynamic's arithmetic on it.
                const __half y = __float2half_rn(ln_value(__half2float(h[e]), mean, rstd, __half2float(gamma[col]),
                                                          __half2float(beta[col])));
                q[e] = to_e4m3(widen(y) * k);
            }
            dst[c] = packed;
        }
    }
}

}  // namespace

DynQuant layer_norm_dynamic(const at::Tensor& x, const at::Tensor& gamma, const at::Tensor& beta, double eps) {
    TORCH_CHECK(x.scalar_type() == at::kHalf && x.is_contiguous() && x.dim() >= 1, "fp8 LayerNorm: contiguous fp16 input");
    // (sizes as Dims: formulas inside a PlanTrace, the geometry's bounds guards)
    const auto dim_c = fb::dim(x, -1);
    TORCH_CHECK(dim_c > 0 && mod(dim_c, 8) == 0 && dim_c <= kLnMaxVec * 256, "fp8 LayerNorm: rows of 8k <= 2048 halves");
    const auto dim_rows = fb::leading_rows(x);   // (after the width check: it divides by the width)
    TORCH_CHECK(dim_rows > 0, "fp8 LayerNorm: rows of 8k <= 2048 halves");
    for (const auto* p : {&gamma, &beta})
        TORCH_CHECK(p->defined() && p->scalar_type() == at::kHalf && fb::weight_numel(*p) == dim_c && p->is_contiguous() &&
                        p->device() == x.device(),
                    "fp8 LayerNorm: fp16 affine parameters of the row's width");
    const auto f32 = x.options().dtype(at::kFloat);
    // (The metadata replay also declares the unfused path's fp16 output, alive beside the
    // outputs below: the plan covers the LayerNorm step's peak either way. Over the whole
    // block, the replay and the run take the same path: the caller's predicates are the same
    // on both.)
    at::Tensor unfused;
    if (x.is_meta()) unfused = fb::empty({dim_rows, dim_c}, x.options());
    const auto out = fb::empty({dim_rows, dim_c}, x.options().dtype(c10::kFloat8_e4m3fn));
    const auto stats = fb::empty({dim_rows, 2}, f32);
    auto scratch = at::empty({kPartialBlocks + 1}, f32);
    auto scale = scratch.narrow(0, kPartialBlocks, 1);
    if (x.is_meta()) return {out, scale};
    const int64_t C = dim_c.value(), rows = dim_rows.value();   // (a real input: constants, no guard)
    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(x.const_data_ptr()) % 16 == 0, "fp8 LayerNorm: 16-byte aligned input");
    const c10::cuda::CUDAGuard g(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    // One warp a row: the stats launch at most kPartialBlocks blocks (one partial row each),
    // both striding over the rows.
    const int64_t row_blocks = (rows + kThreads / 32 - 1) / (kThreads / 32);
    const int stats_blocks = static_cast<int>(std::min<int64_t>(row_blocks, kPartialBlocks));
    const int quant_blocks = static_cast<int>(std::min<int64_t>(row_blocks, 65535));
    const auto* xp = reinterpret_cast<const __half*>(x.const_data_ptr());
    const auto* gp = reinterpret_cast<const __half*>(gamma.const_data_ptr());
    const auto* bp = reinterpret_cast<const __half*>(beta.const_data_ptr());
    ln_stats_amax_kernel<<<stats_blocks, kThreads, 0, stream>>>(xp, gp, bp, stats.data_ptr<float>(),
                                                               scratch.data_ptr<float>(), rows, static_cast<int>(C),
                                                               static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    ln_quant_kernel<<<quant_blocks, kThreads, 0, stream>>>(xp, gp, bp, stats.const_data_ptr<float>(),
                                                          scratch.const_data_ptr<float>(), stats_blocks,
                                                          scale.data_ptr<float>(),
                                                          reinterpret_cast<__nv_fp8_storage_t*>(out.data_ptr()), rows,
                                                          static_cast<int>(C));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, scale};
}

// ---- per-row s8 (the per-token s8 linears) -------------------------------------------
//
// One warp per row, the row held in registers (at most kLnMaxVec * 256 halves): its |max|,
// scale = max / 127, and each value * (127 / max) rounded half to even -- one read, one
// write, one launch. With `layer_norm`, the row is first that row's LayerNorm, rounded to
// fp16 as at::layer_norm stores it (ln_value, as layer_norm_dynamic).
namespace {
__device__ __forceinline__ int8_t to_s8(float v) {
    // (NaN: 0; the clamp keeps the cast defined.)
    return v != v ? int8_t{0} : static_cast<int8_t>(__float2int_rn(fminf(fmaxf(v, -127.0f), 127.0f)));
}

template <bool LAYER_NORM>
__global__ void rows_s8_kernel(const __half* __restrict__ x, const __half* __restrict__ gamma,
                               const __half* __restrict__ beta, int8_t* __restrict__ out, float* __restrict__ scale,
                               int64_t rows, int C, float eps) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int vecs = C / 8;
    for (int64_t row = (int64_t)blockIdx.x * (kThreads / 32) + warp; row < rows;
         row += (int64_t)gridDim.x * (kThreads / 32)) {
        const uint4* src = reinterpret_cast<const uint4*>(x + row * C);
        float v[kLnMaxVec][8];
#pragma unroll
        for (int i = 0; i < kLnMaxVec; ++i) {
            const int c = lane + i * 32;
            if (c < vecs) {
                const uint4 raw = src[c];
                const __half* h = reinterpret_cast<const __half*>(&raw);
#pragma unroll
                for (int e = 0; e < 8; ++e) v[i][e] = __half2float(h[e]);
            }
        }
        if constexpr (LAYER_NORM) {
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < kLnMaxVec; ++i)
                if (lane + i * 32 < vecs)
#pragma unroll
                    for (int e = 0; e < 8; ++e) sum += v[i][e];
            const float mean = warp_sum(sum) / C;
            float squares = 0.0f;
#pragma unroll
            for (int i = 0; i < kLnMaxVec; ++i)
                if (lane + i * 32 < vecs)
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float d = v[i][e] - mean;
                        squares += d * d;
                    }
            const float rstd = rsqrtf(warp_sum(squares) / C + eps);
#pragma unroll
            for (int i = 0; i < kLnMaxVec; ++i) {
                const int c = lane + i * 32;
                if (c < vecs)
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int col = c * 8 + e;
                        v[i][e] = __half2float(__float2half_rn(
                            ln_value(v[i][e], mean, rstd, __half2float(gamma[col]), __half2float(beta[col]))));
                    }
            }
        }
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < kLnMaxVec; ++i)
            if (lane + i * 32 < vecs)
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    if (isfinite(v[i][e])) amax = fmaxf(amax, fabsf(v[i][e]));
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        // (The finite values' |max|: an Inf saturates to +-127 alone and a NaN writes 0, the
        // rest of their row keeps its scale. A row with no finite non-zero value: scale 1.)
        const float top = amax > 0.0f ? amax : 1.0f;
        const float inv = 127.0f / top;
        if (lane == 0) scale[row] = top / 127.0f;
        uint2* dst = reinterpret_cast<uint2*>(out + row * C);
#pragma unroll
        for (int i = 0; i < kLnMaxVec; ++i) {
            const int c = lane + i * 32;
            if (c < vecs) {
                uint2 packed;
                int8_t* q = reinterpret_cast<int8_t*>(&packed);
#pragma unroll
                for (int e = 0; e < 8; ++e) q[e] = to_s8(v[i][e] * inv);
                dst[c] = packed;
            }
        }
    }
}

DynQuant rows_s8(const at::Tensor& x, const at::Tensor* gamma, const at::Tensor* beta, double eps) {
    TORCH_CHECK(x.scalar_type() == at::kHalf && x.is_contiguous() && x.dim() >= 1, "s8 rows: contiguous fp16 input");
    // (sizes as Dims: formulas inside a PlanTrace, the geometry's bounds guards)
    const auto dim_c = fb::dim(x, -1);
    TORCH_CHECK(dim_c > 0 && mod(dim_c, 8) == 0 && dim_c <= kLnMaxVec * 256, "s8 rows: rows of 8k <= 2048 halves");
    const auto dim_rows = fb::leading_rows(x);   // (after the width check: it divides by the width)
    TORCH_CHECK(dim_rows > 0, "s8 rows: rows of 8k <= 2048 halves");
    if (gamma)
        for (const auto* p : {gamma, beta})
            TORCH_CHECK(p->defined() && p->scalar_type() == at::kHalf && fb::weight_numel(*p) == dim_c && p->is_contiguous() &&
                            p->device() == x.device(),
                        "s8 LayerNorm rows: fp16 affine parameters of the row's width");
    // (The LayerNorm form's metadata replay also declares the unfused path's fp16 output, as
    // layer_norm_dynamic's does: the plan covers the step's peak either way.)
    at::Tensor unfused;
    if (gamma && x.is_meta()) unfused = fb::empty({dim_rows, dim_c}, x.options());
    const auto out = fb::empty({dim_rows, dim_c}, x.options().dtype(at::kChar));
    const auto scale = fb::empty({dim_rows}, x.options().dtype(at::kFloat));
    if (x.is_meta()) return {out, scale};
    const int64_t C = dim_c.value(), rows = dim_rows.value();   // (a real input: constants, no guard)
    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(x.const_data_ptr()) % 16 == 0, "s8 rows: 16-byte aligned input");
    const c10::cuda::CUDAGuard g(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = static_cast<int>(std::min<int64_t>((rows + kThreads / 32 - 1) / (kThreads / 32), 65535));
    const auto* xp = reinterpret_cast<const __half*>(x.const_data_ptr());
    if (gamma)
        rows_s8_kernel<true><<<blocks, kThreads, 0, stream>>>(
            xp, reinterpret_cast<const __half*>(gamma->const_data_ptr()),
            reinterpret_cast<const __half*>(beta->const_data_ptr()), out.data_ptr<int8_t>(), scale.data_ptr<float>(),
            rows, static_cast<int>(C), static_cast<float>(eps));
    else
        rows_s8_kernel<false><<<blocks, kThreads, 0, stream>>>(xp, nullptr, nullptr, out.data_ptr<int8_t>(),
                                                              scale.data_ptr<float>(), rows, static_cast<int>(C), 0.0f);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, scale};
}
}  // namespace

DynQuant quantize_rows_s8(const at::Tensor& x) { return rows_s8(x, nullptr, nullptr, 0.0); }

DynQuant layer_norm_rows_s8(const at::Tensor& x, const at::Tensor& gamma, const at::Tensor& beta, double eps) {
    return rows_s8(x, &gamma, &beta, eps);
}

DynQuant quantize_with_amax(const at::Tensor& x_in, const at::Tensor& amax) {
    // The quantise launch of quantize_dynamic alone, its maximum one "partial row": the
    // block reduction over one value is that value, so the scale and every byte are what
    // the two launches give over the same tensor.
    const auto x = x_in.contiguous();
    const auto out = fb::empty(fb::shape(x), x.options().dtype(c10::kFloat8_e4m3fn));
    // (The metadata replay declares quantize_dynamic's scratch, not just the scale: a real
    // run whose producer did not supply the maximum falls back to quantize_dynamic, and the
    // plan must cover either.)
    if (x_in.is_meta()) {
        const auto scratch = at::empty({kPartialBlocks + 1}, x.options().dtype(at::kFloat));
        return {out, scratch.narrow(0, kPartialBlocks, 1)};
    }
    auto scale = at::empty({1}, x.options().dtype(at::kFloat));
    check_in(x);
    TORCH_CHECK(amax.device() == x.device() && amax.scalar_type() == at::kFloat && amax.numel() == 1,
                "fp8 quantise: amax must be one fp32 on the input's device");
    const int64_t n = fb::launch_numel(x);
    if (n == 0) { scale.fill_(1.0f); return {out, scale}; }
    const c10::cuda::CUDAGuard g(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int quant_blocks = blocks_for((n + 7) / 8);
    if (x.scalar_type() == at::kBFloat16) {
        quant_dynamic_kernel<__nv_bfloat16><<<quant_blocks, kThreads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr()),
            reinterpret_cast<__nv_fp8_storage_t*>(out.data_ptr()), amax.const_data_ptr<float>(), 1,
            scale.data_ptr<float>(), n);
    } else {
        quant_dynamic_kernel<__half><<<quant_blocks, kThreads, 0, stream>>>(
            reinterpret_cast<const __half*>(x.const_data_ptr()),
            reinterpret_cast<__nv_fp8_storage_t*>(out.data_ptr()), amax.const_data_ptr<float>(), 1,
            scale.data_ptr<float>(), n);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, scale};
}

namespace {

__device__ __forceinline__ void narrow(__nv_bfloat16& out, float v) { out = __float2bfloat16(v); }
__device__ __forceinline__ void narrow(__half& out, float v)        { out = __float2half(v); }

// values <- values * scale, the product formed in fp32 and rounded once. The
// scale is read from the device: a 16-bit copy of it would carry a relative
// error of up to 2^-9 into every element alike.
template <typename T>
__global__ void scale_inplace_kernel(T* values, const float* scale, int64_t n) {
    const float s = *scale;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        narrow(values[i], widen(values[i]) * s);
}

}  // namespace

namespace {

__device__ __forceinline__ float e4m3_to_float(__nv_fp8_storage_t v) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(v, __NV_E4M3)));
}

// One e4m3 byte per element to a 16-bit float, exactly (every e4m3 value is
// an fp16 and a bf16 value).
template <typename T>
__global__ void decode_e4m3_kernel(const __nv_fp8_storage_t* __restrict__ in, T* __restrict__ out, int64_t n) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        narrow(out[i], e4m3_to_float(in[i]));
}

}  // namespace

at::Tensor decode_e4m3(const at::Tensor& values, c10::ScalarType dtype) {
    TORCH_CHECK(values.scalar_type() == at::kFloat8_e4m3fn, "fp8::decode_e4m3: expected an e4m3 tensor");
    TORCH_CHECK(dtype == at::kBFloat16 || dtype == at::kHalf, "fp8::decode_e4m3: unsupported dtype ", dtype);
    const auto in = values.contiguous();
    auto out = fb::empty(fb::shape(in), in.options().dtype(dtype));
    if (in.is_meta() || fb::launch_numel(in) == 0) return out;
    TORCH_CHECK(in.is_cuda(), "fp8::decode_e4m3: expected a CUDA tensor");
    const c10::cuda::CUDAGuard g(in.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int64_t n = fb::launch_numel(in);
    const int blocks = blocks_for(n);
    const auto* source = reinterpret_cast<const __nv_fp8_storage_t*>(in.const_data_ptr());
    if (dtype == at::kBFloat16)
        decode_e4m3_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
            source, reinterpret_cast<__nv_bfloat16*>(out.mutable_data_ptr()), n);
    else
        decode_e4m3_kernel<__half><<<blocks, kThreads, 0, stream>>>(
            source, reinterpret_cast<__half*>(out.mutable_data_ptr()), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

void scale_inplace(at::Tensor& values, const at::Tensor& scale) {
    TORCH_CHECK(scale.numel() == 1 && scale.scalar_type() == at::kFloat,
                "fp8::scale_inplace: the scale must be one fp32 value");
    if (values.is_meta() || fb::launch_numel(values) == 0) return;
    TORCH_CHECK(values.is_cuda() && values.is_contiguous() && scale.device() == values.device(),
                "fp8::scale_inplace: expected contiguous CUDA values and a scale on the same card");
    const c10::cuda::CUDAGuard g(values.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int64_t n = fb::launch_numel(values);
    const int blocks = blocks_for(n);
    if (values.scalar_type() == at::kBFloat16) {
        scale_inplace_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(values.mutable_data_ptr()), scale.const_data_ptr<float>(), n);
    } else if (values.scalar_type() == at::kHalf) {
        scale_inplace_kernel<__half><<<blocks, kThreads, 0, stream>>>(
            reinterpret_cast<__half*>(values.mutable_data_ptr()), scale.const_data_ptr<float>(), n);
    } else {
        TORCH_CHECK(false, "fp8::scale_inplace: unsupported dtype ", values.scalar_type());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace foxburrow::fp8

namespace foxburrow::fp8 {
// PER THREAD, i.e. per lane. A process-global was wrong and the trace caught
// it itself: the UNet has 630 promoted linears and single firings reported 483
// and 1028. Anything over 630 is peer traffic -- while lane A had the flag
// armed, every OTHER lane's fp8_forward saw `armed` too and incremented the
// counters, so layers_seen was contaminated and `first_layer` could name a
// layer from a forward that never failed.
//
// A lane arms this around its own retry and reads it on the same thread, so
// thread_local is exactly the scope the diagnostic always meant.
NanTrace& nan_trace() { thread_local NanTrace t; return t; }
}  // namespace foxburrow::fp8

namespace foxburrow::fp8 {

// Flag, on device and without syncing, whether `t` contains a NaN — recording
// `idx` into `first_bad` if it does and `idx` is the lowest so far. Supports the
// two half types the fp8 path produces; anything else is ignored rather than
// forcing a conversion that would allocate on a hot path. On Meta (a plan's trace) it makes what the run makes --
// the copy of a tensor not dense in any order, nothing else -- and launches nothing.
void nan_flag_first(const at::Tensor& t, int idx, at::Tensor& first_bad) {
    // (emptiness read as traced code reads it, fb::numel: the plan and the run take one branch)
    if (!t.defined() || !(t.is_cuda() || t.is_meta()) || !first_bad.defined() || fb::numel(t) == 0) return;
    const auto dt = t.scalar_type();
    if (dt == at::kFloat8_e4m3fn) {
        auto x8 = scan_storage(t);
        if (x8.is_meta()) return;
        const int64_t n8 = fb::launch_numel(x8);
        const c10::cuda::CUDAGuard g8(x8.device());
        auto st8 = at::cuda::getCurrentCUDAStream();
        const int b8 = (int)std::min<int64_t>((n8 + 255) / 256, 1024);
        nan_first_fp8_kernel<<<b8 < 1 ? 1 : b8, 256, 0, st8>>>(
            reinterpret_cast<const unsigned char*>(x8.const_data_ptr()), n8, idx,
            first_bad.data_ptr<int>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }
    if (dt != at::kBFloat16 && dt != at::kHalf && dt != at::kFloat) return;
    auto x = scan_storage(t);
    if (x.is_meta()) return;
    const int64_t n = fb::launch_numel(x);
    const c10::cuda::CUDAGuard g(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)std::min<int64_t>((n + 255) / 256, 1024);
    if (dt == at::kBFloat16) {
        nan_first_kernel<__nv_bfloat16><<<blocks < 1 ? 1 : blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr()), n, idx,
            first_bad.data_ptr<int>());
    } else if (dt == at::kHalf) {
        nan_first_kernel<__half><<<blocks < 1 ? 1 : blocks, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(x.const_data_ptr()), n, idx,
            first_bad.data_ptr<int>());
    } else {
        nan_first_kernel<float><<<blocks < 1 ? 1 : blocks, 256, 0, stream>>>(
            x.const_data_ptr<float>(), n, idx, first_bad.data_ptr<int>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace foxburrow::fp8

namespace foxburrow::fp8 {
namespace {
// Count non-finite elements and remember the LOWEST slot that had any. Two
// ints: [0] = total non-finite seen this forward, [1] = first slot (atomicMin).
// NON-FINITE = inf OR NaN, counted into out[slot]. Each slot is an INDEPENDENT
// counter, so several tensors can be checked in one forward and the report can
// say which of them went bad rather than only which was lowest-indexed.
template <typename T>
__global__ void count_nonfinite_kernel(const T* __restrict__ x, int64_t n,
                                       int slot, int* __restrict__ out) {
    int local = 0;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = widen(x[i]);
        if (!isfinite(v)) ++local;
    }
    for (int off = 16; off > 0; off >>= 1)
        local += __shfl_down_sync(0xffffffffu, local, off);
    if ((threadIdx.x & 31) == 0 && local > 0) atomicAdd(out + slot, local);
}
}  // namespace

void count_nonfinite(const at::Tensor& t, at::Tensor& counter, int slot) {
    if (!t.defined() || !t.is_cuda() || fb::launch_numel(t) == 0 || !counter.defined()) return;
    if (slot < 0 || slot >= fb::launch_numel(counter)) return;   // the only slot-indexed probe without the guard
    const auto dt = t.scalar_type();
    // FLOAT32 TOO. This accepted only the two half types and silently
    // returned for anything else -- and the fp8 SCALES are float32. The GEMM
    // SCALE SCAN that counts non-finite x_scale/weight_scale was therefore
    // going to report 0 on every firing for the life of the branch, and read
    // as "both scales finite everywhere -- the corruption is not the scale
    // operand". An instrument that cannot see its operand is not an
    // instrument; it is a reassurance generator. Caught on read before it ran.
    if (dt != at::kBFloat16 && dt != at::kHalf && dt != at::kFloat) return;
    auto x = scan_storage(t);
    const int64_t n = fb::launch_numel(x);
    const c10::cuda::CUDAGuard g(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)std::min<int64_t>((n + 255) / 256, 1024);
    if (dt == at::kBFloat16) {
        count_nonfinite_kernel<__nv_bfloat16><<<blocks < 1 ? 1 : blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr()), n, slot,
            counter.data_ptr<int>());
    } else if (dt == at::kHalf) {
        count_nonfinite_kernel<__half><<<blocks < 1 ? 1 : blocks, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(x.const_data_ptr()), n, slot,
            counter.data_ptr<int>());
    } else {
        count_nonfinite_kernel<float><<<blocks < 1 ? 1 : blocks, 256, 0, stream>>>(
            x.const_data_ptr<float>(), n, slot, counter.data_ptr<int>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace foxburrow::fp8

namespace foxburrow::fp8 {
namespace {
// Max |x| into out[slot], as an ordered int bit-pattern (amax is non-negative,
// so atomicMax on the bits is a correct max on the float).
template <typename T>
__global__ void amax_slot_kernel(const T* __restrict__ x, int64_t n, int slot,
                                 int* __restrict__ out) {
    float a = 0.0f;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = fabsf(widen(x[i]));
        if (isfinite(v)) a = fmaxf(a, v);        // ignore inf/NaN: we want the
                                                 // largest FINITE magnitude
    }
    for (int off = 16; off > 0; off >>= 1)
        a = fmaxf(a, __shfl_down_sync(0xffffffffu, a, off));
    if ((threadIdx.x & 31) == 0) atomicMax(out + slot, __float_as_int(a));
}
}  // namespace

void amax_into(const at::Tensor& t, at::Tensor& out, int slot) {
    if (!t.defined() || !t.is_cuda() || fb::launch_numel(t) == 0 || !out.defined()) return;
    if (slot < 0 || slot >= fb::launch_numel(out)) return;   // every sibling probe checks; this one wrote past the buffer
    const auto dt = t.scalar_type();
    if (dt != at::kBFloat16 && dt != at::kHalf) return;
    auto x = scan_storage(t);
    const int64_t n = fb::launch_numel(x);
    const c10::cuda::CUDAGuard g(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (int)std::min<int64_t>((n + 255) / 256, 1024);
    if (dt == at::kBFloat16)
        amax_slot_kernel<__nv_bfloat16><<<blocks < 1 ? 1 : blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr()), n, slot,
            out.data_ptr<int>());
    else
        amax_slot_kernel<__half><<<blocks < 1 ? 1 : blocks, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(x.const_data_ptr()), n, slot,
            out.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
// AMAX OF AN fp8 OPERAND, decoded. e4m3 tops out at 448 by construction, so a
// value above it means the bytes are not a valid quantised activation/weight --
// i.e. something wrote into the buffer. NaN bytes (0x7F/0xFF) are skipped so a
// poisoned element cannot mask the magnitude question.
__global__ void amax_fp8_kernel(const unsigned char* __restrict__ x, int64_t n,
                                int slot, int* __restrict__ out) {
    float a = 0.0f;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const unsigned char b = x[i];
        if ((b & 0x7F) == 0x7F) continue;               // e4m3 NaN
        const float v = __half2float(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3));
        a = fmaxf(a, fabsf(v));
    }
    for (int off = 16; off > 0; off >>= 1)
        a = fmaxf(a, __shfl_down_sync(0xffffffffu, a, off));
    if ((threadIdx.x & 31) == 0) atomicMax(out + slot, __float_as_int(a));
}
}  // namespace

namespace {
// 0x7E00 — an fp16 quiet NaN with a distinctive payload. Deliberately NOT
// 0x7C00 (the inf an overflow produces) so a survivor cannot be mistaken for a
// computed result, and NOT zero so it cannot be mistaken for an untouched
// zero-init buffer.
constexpr unsigned short kPoison16 = 0x7E00;

__global__ void poison_kernel(unsigned short* __restrict__ p, int64_t n) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        p[i] = kPoison16;
}

__global__ void count_poison_kernel(const unsigned short* __restrict__ p, int64_t n,
                                    int slot, int* __restrict__ out) {
    int local = 0;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        if (p[i] == kPoison16) ++local;
    for (int off = 16; off > 0; off >>= 1)
        local += __shfl_down_sync(0xffffffffu, local, off);
    if ((threadIdx.x & 31) == 0 && local > 0) atomicAdd(out + slot, local);
}
}  // namespace

void poison_fp16(at::Tensor& t) {
    if (!t.defined() || !t.is_cuda() || fb::launch_numel(t) == 0) return;
    if (t.scalar_type() != at::kHalf) return;   // bf16 path is not the failing one
    const c10::cuda::CUDAGuard g(t.device());
    const int64_t n = fb::launch_numel(t);
    const int blocks = (int)std::min<int64_t>((n + 255) / 256, 1024);
    poison_kernel<<<blocks < 1 ? 1 : blocks, 256, 0,
                    at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<unsigned short*>(t.data_ptr()), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void count_poison_fp16(const at::Tensor& t, at::Tensor& out, int slot) {
    if (!t.defined() || !t.is_cuda() || fb::launch_numel(t) == 0 || !out.defined()) return;
    if (t.scalar_type() != at::kHalf) return;
    if (slot < 0 || slot >= fb::launch_numel(out)) return;
    auto x = scan_storage(t);
    const c10::cuda::CUDAGuard g(x.device());
    const int64_t n = fb::launch_numel(x);
    const int blocks = (int)std::min<int64_t>((n + 255) / 256, 1024);
    count_poison_kernel<<<blocks < 1 ? 1 : blocks, 256, 0,
                          at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const unsigned short*>(x.const_data_ptr()), n, slot,
        out.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void amax_fp8_into(const at::Tensor& t, at::Tensor& out, int slot) {
    if (!t.defined() || !t.is_cuda() || fb::launch_numel(t) == 0 || !out.defined()) return;
    if (t.scalar_type() != at::kFloat8_e4m3fn) return;
    if (slot < 0 || slot >= fb::launch_numel(out)) return;
    auto x = scan_storage(t);
    const int64_t n = fb::launch_numel(x);
    const c10::cuda::CUDAGuard g(x.device());
    const int blocks = (int)std::min<int64_t>((n + 255) / 256, 1024);
    amax_fp8_kernel<<<blocks < 1 ? 1 : blocks, 256, 0,
                      at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const unsigned char*>(x.const_data_ptr()), n, slot,
        out.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
// One thread. Copies the two scalars the GEMM is about to consume.
__global__ void record_scales_kernel(const float* __restrict__ xs,
                                     const float* __restrict__ ws,
                                     int idx, float* __restrict__ out) {
    // NaN, NOT 0, when an operand could not be read. A rejected operand
    // recorded as 0.0 is indistinguishable from a genuine zero scale, and the
    // first run of this probe printed "w_scale=0" for all 630 layers -- a dead
    // column that read as data. NaN cannot be mistaken for a measurement.
    out[2 * idx]     = (xs != nullptr) ? *xs : __int_as_float(0x7fc00000);
    out[2 * idx + 1] = (ws != nullptr) ? *ws : __int_as_float(0x7fc00000);
}
}  // namespace

namespace {
std::atomic<bool> g_nan_trace{false};
std::atomic<bool> g_nan_trace_amax{false};
}  // namespace

void set_nan_trace(bool on, bool amax) noexcept {
    g_nan_trace.store(on, std::memory_order_relaxed);
    g_nan_trace_amax.store(on && amax, std::memory_order_relaxed);
}
bool nan_trace_on()      noexcept { return g_nan_trace.load(std::memory_order_relaxed); }
bool nan_trace_amax_on() noexcept { return g_nan_trace_amax.load(std::memory_order_relaxed); }

void record_gemm_scales(const at::Tensor& x_scale, const at::Tensor& w_scale,
                        int idx, at::Tensor& out) {
    if (!out.defined() || idx < 0 || 2 * idx + 1 >= fb::launch_numel(out)) return;
    // Both scales are float32 by construction (DynQuant::scale and the
    // registered weight_scale buffer). A non-float scale means the caller
    // changed something this recorder has not been taught, and recording a
    // reinterpreted value would be worse than recording none.
    const float* xp = (x_scale.defined() && x_scale.is_cuda()
                       && fb::launch_numel(x_scale) > 0
                       && x_scale.scalar_type() == at::kFloat)
                          ? x_scale.const_data_ptr<float>() : nullptr;
    const float* wp = (w_scale.defined() && w_scale.is_cuda()
                       && fb::launch_numel(w_scale) > 0
                       && w_scale.scalar_type() == at::kFloat)
                          ? w_scale.const_data_ptr<float>() : nullptr;
    // Do NOT early-return when both are unreadable: the slot must show NaN so
    // the report says "not read" instead of leaving a stale zero in place.
    const c10::cuda::CUDAGuard g(out.device());
    record_scales_kernel<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(
        xp, wp, idx, out.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace foxburrow::fp8
