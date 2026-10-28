#pragma once
// Activation producers for the block-scaled FP8 GEMMs (sdxl_fp8_gemm_kernels.cuh, ASCALE = 1):
// each writes e4m3 values with one fp32 scale per row per kActBlock (64) columns,
// value ~= e4m3 * scale. No global amax pass: a block's scale is its own amax / 448, so
// one pass over the input both measures and quantises. Scales are stored TRANSPOSED,
// [K/64][Mp] with Mp = M rounded up to 4 (scale_stride), so a GEMM tile reads one block's
// scales for its rows as contiguous 16-byte chunks.
//
//   layernorm_quant -- LayerNorm (fp32 statistics, affine, rounded to fp16 as the layer
//                      stores its output) quantised straight from registers: the fp16
//                      output is never written.
//   quant_rows      -- an fp16 activation [M, K] -> e4m3 [M, K] + scales [M, K/64].
//
// One warp per row; each lane holds two adjacent columns of every 64-column block, so a
// block's amax is a 5-step shuffle reduction and every load and store is coalesced.
// Standalone (no torch), for tools/sdxl_kernels and sdxl_fp8_act.cu alike.
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace sdxlk {

constexpr int kQuantBlock = 64;            // == kActBlock in sdxl_fp8_gemm_kernels.cuh
constexpr float kE4M3Max = 448.f;
// Rows per scale block in the transposed scale layout: M rounded up to 4.
__host__ __device__ constexpr int scale_stride(int M) { return (M + 3) & ~3; }

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Two fp16-rounded values of one block -> two e4m3 bytes, given the block's amax (all lanes
// hold it). A zero block gets scale 1; a non-finite amax saturates (SATFINITE) rather than
// poisoning the block through a zero or infinite scale.
__device__ __forceinline__ uint16_t quant_pair(float a, float b, float amax, float* scale_out) {
    float scale = amax > 0.f ? amax / kE4M3Max : 1.f;
    if (!(scale > 0.f) || !isfinite(scale)) scale = 1.f;
    if (scale_out) *scale_out = scale;
    const float inv = 1.f / scale;
    const __nv_fp8x2_storage_t pair =
        __nv_cvt_float2_to_fp8x2(make_float2(a * inv, b * inv), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint16_t>(pair);
}

// x [M, C] fp16 (row-major, C % 64 == 0) -> q [M, C] e4m3, scales [M, C/64].
// gamma/beta fp16 [C] (affine) or null; eps as the layer's.
template <int C>
__global__ void __launch_bounds__(256) layernorm_quant_kernel(const __half* __restrict__ x,
                                                              const __half* __restrict__ gamma,
                                                              const __half* __restrict__ beta, float eps,
                                                              uint8_t* __restrict__ q, float* __restrict__ scales,
                                                              int M) {
    static_assert(C % kQuantBlock == 0, "whole 64-column blocks");
    constexpr int BLOCKS = C / kQuantBlock;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (row >= M) return;   // whole warps only: every lane of a warp shares the row
    const __half2* xr = reinterpret_cast<const __half2*>(x + static_cast<size_t>(row) * C);
    float2 v[BLOCKS];
    float sum = 0.f;
#pragma unroll
    for (int b = 0; b < BLOCKS; ++b) {
        v[b] = __half22float2(xr[b * 32 + lane]);
        sum += v[b].x + v[b].y;
    }
    const float mean = warp_sum(sum) / C;
    float var = 0.f;
#pragma unroll
    for (int b = 0; b < BLOCKS; ++b) {
        const float dx = v[b].x - mean, dy = v[b].y - mean;
        var += dx * dx + dy * dy;
    }
    const float rstd = rsqrtf(warp_sum(var) / C + eps);
    uint16_t* qr = reinterpret_cast<uint16_t*>(q + static_cast<size_t>(row) * C);
    const int stride = scale_stride(M);
#pragma unroll
    for (int b = 0; b < BLOCKS; ++b) {
        const int c = b * kQuantBlock + 2 * lane;
        float y0 = (v[b].x - mean) * rstd, y1 = (v[b].y - mean) * rstd;
        if (gamma) {
            const float2 g = __half22float2(*reinterpret_cast<const __half2*>(gamma + c));
            y0 *= g.x;
            y1 *= g.y;
        }
        if (beta) {
            const float2 bb = __half22float2(*reinterpret_cast<const __half2*>(beta + c));
            y0 += bb.x;
            y1 += bb.y;
        }
        // The layer's output is fp16: quantise what it would have stored.
        y0 = __half2float(__float2half_rn(y0));
        y1 = __half2float(__float2half_rn(y1));
        const float amax = warp_max(fmaxf(fabsf(y0), fabsf(y1)));
        float s;
        qr[b * 32 + lane] = quant_pair(y0, y1, amax, lane == 0 ? &s : nullptr);
        if (lane == 0) scales[static_cast<size_t>(b) * stride + row] = s;
    }
}

// x [M, K] fp16 -> q [M, K] e4m3 + scales [M, K/64]; K % 64 == 0, any K.
__global__ void __launch_bounds__(256) quant_rows_kernel(const __half* __restrict__ x, uint8_t* __restrict__ q,
                                                         float* __restrict__ scales, int M, int K) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (row >= M) return;
    const int blocks = K / kQuantBlock, stride = scale_stride(M);
    const __half2* xr = reinterpret_cast<const __half2*>(x + static_cast<size_t>(row) * K);
    uint16_t* qr = reinterpret_cast<uint16_t*>(q + static_cast<size_t>(row) * K);
    for (int b = 0; b < blocks; ++b) {
        const float2 v = __half22float2(xr[b * 32 + lane]);
        const float amax = warp_max(fmaxf(fabsf(v.x), fabsf(v.y)));
        float s;
        qr[b * 32 + lane] = quant_pair(v.x, v.y, amax, lane == 0 ? &s : nullptr);
        if (lane == 0) scales[static_cast<size_t>(b) * stride + row] = s;
    }
}

inline cudaError_t launch_layernorm_quant(const __half* x, const __half* gamma, const __half* beta, float eps,
                                          uint8_t* q, float* scales, int M, int C, cudaStream_t stream) {
    constexpr int warps = 8;
    const dim3 grid((M + warps - 1) / warps), block(warps * 32);
    switch (C) {
        case 320: layernorm_quant_kernel<320><<<grid, block, 0, stream>>>(x, gamma, beta, eps, q, scales, M); break;
        case 640: layernorm_quant_kernel<640><<<grid, block, 0, stream>>>(x, gamma, beta, eps, q, scales, M); break;
        case 1280: layernorm_quant_kernel<1280><<<grid, block, 0, stream>>>(x, gamma, beta, eps, q, scales, M); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

inline cudaError_t launch_quant_rows(const __half* x, uint8_t* q, float* scales, int M, int K, cudaStream_t stream) {
    if (K % kQuantBlock) return cudaErrorInvalidValue;
    constexpr int warps = 8;
    quant_rows_kernel<<<(M + warps - 1) / warps, warps * 32, 0, stream>>>(x, q, scales, M, K);
    return cudaGetLastError();
}

}  // namespace sdxlk
