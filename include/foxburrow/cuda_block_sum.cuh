#pragma once

// The block sum the fused norm kernels use (fused_norm.cu), shared so a kernel
// that must reproduce their scale bit for bit (gemma4_gemv.cu's router) sums
// in exactly the same order.

namespace foxburrow::cuda {

// Sum over the block of one float per thread: each warp's lanes by a shuffle
// tree, then the warp sums the same way. Every thread gets the result. `red`
// holds one float per warp; blockDim.x is a multiple of 32, at most 1024.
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

}  // namespace foxburrow::cuda
