// RGB -> NV12 colour conversion, on-GPU.
//
// WHY a hand-written kernel instead of letting NVENC eat ABGR directly:
// NVENC will accept packed RGB input, but its internal RGB->YUV matrix is fixed
// and NOT selectable. It converts with a full-range-ish BT.601-flavoured matrix
// while the bitstream's VUI is whatever we tag it with. The pixels and the tag
// then disagree, and every player applies the tagged matrix — that is exactly the
// classic "NVENC output looks washed out / grey blacks" failure. Doing the
// conversion ourselves means the matrix in the pixels and the matrix in the VUI
// are the same by construction.
//
// We emit BT.709 LIMITED range (Y in [16,235], chroma in [16,240]) and
// src/video_encoder.cpp tags the VUI to match:
//   videoSignalTypePresentFlag=1, videoFullRangeFlag=0,
//   colourDescriptionPresentFlag=1, colourPrimaries=1,
//   transferCharacteristics=1, colourMatrix=1.
//
// This file is deliberately free of any libtorch dependency so it compiles with a
// bare nvcc invocation (`nvcc -std=c++17 -arch=sm_XX -c src/rgb_to_nv12.cu`).
// The host-side declaration lives in an extern block in src/video_encoder.cpp.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace foxburrow {

// Keep these in sync with the mirrored enum in src/video_encoder.cpp.
enum RgbSrcDtype : int { kRgbU8 = 0, kRgbF16 = 1, kRgbBF16 = 2, kRgbF32 = 3 };
enum RgbLayout : int { kLayoutNHWC = 0, kLayoutNCHW = 1 };

namespace {

// Per-dtype load returning a float already normalised to [0,1].
template <typename T>
struct Loader;

template <>
struct Loader<std::uint8_t> {
    __device__ static float load(const std::uint8_t* p, std::size_t i) {
        return static_cast<float>(p[i]) * (1.0f / 255.0f);
    }
};
template <>
struct Loader<__half> {
    __device__ static float load(const __half* p, std::size_t i) { return __half2float(p[i]); }
};
template <>
struct Loader<__nv_bfloat16> {
    __device__ static float load(const __nv_bfloat16* p, std::size_t i) {
        return __bfloat162float(p[i]);
    }
};
template <>
struct Loader<float> {
    __device__ static float load(const float* p, std::size_t i) { return p[i]; }
};

__device__ __forceinline__ std::uint8_t clamp_u8(float v, float lo, float hi) {
    v = fminf(fmaxf(v, lo), hi);
    // +0.5 round-to-nearest; v is already inside [16,240] so no overflow possible.
    return static_cast<std::uint8_t>(v + 0.5f);
}

// BT.709 limited-range coefficients for R,G,B given in [0,1].
//   Y  =  16.0 +  46.559*R + 156.629*G +  15.812*B
//   Cb = 128.0 -  25.664*R -  86.336*G + 112.000*B
//   Cr = 128.0 + 112.000*R - 101.730*G -  10.270*B
__device__ __forceinline__ float bt709_y(float r, float g, float b) {
    return 16.0f + 46.559f * r + 156.629f * g + 15.812f * b;
}
__device__ __forceinline__ float bt709_cb(float r, float g, float b) {
    return 128.0f - 25.664f * r - 86.336f * g + 112.000f * b;
}
__device__ __forceinline__ float bt709_cr(float r, float g, float b) {
    return 128.0f + 112.000f * r - 101.730f * g - 10.270f * b;
}

// One thread per 2x2 luma quad: 4 Y samples plus one averaged (Cb,Cr) pair.
// LAYOUT is a template parameter (not a runtime branch) so the index arithmetic
// folds away — this kernel runs once per frame per pixel and is pure overhead
// relative to the encode, so it should stay as cheap as possible.
template <typename T, int LAYOUT>
__global__ void rgb_to_nv12_kernel(const T* __restrict__ src,
                                   int width,
                                   int height,
                                   int surface_height,
                                   std::uint8_t* __restrict__ nv12,
                                   std::size_t pitch) {
    const int qx = blockIdx.x * blockDim.x + threadIdx.x;  // quad coords
    const int qy = blockIdx.y * blockDim.y + threadIdx.y;
    if (qx * 2 >= width || qy * 2 >= height) return;

    const std::size_t plane = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);

    float sum_r = 0.0f, sum_g = 0.0f, sum_b = 0.0f;
    std::uint8_t* y_plane = nv12;

#pragma unroll
    for (int dy = 0; dy < 2; ++dy) {
#pragma unroll
        for (int dx = 0; dx < 2; ++dx) {
            const int x = qx * 2 + dx;
            const int y = qy * 2 + dy;
            const std::size_t px = static_cast<std::size_t>(y) * width + x;

            float r, g, b;
            if (LAYOUT == kLayoutNHWC) {
                const std::size_t base = px * 3u;
                r = Loader<T>::load(src, base + 0);
                g = Loader<T>::load(src, base + 1);
                b = Loader<T>::load(src, base + 2);
            } else {
                r = Loader<T>::load(src, px);
                g = Loader<T>::load(src, px + plane);
                b = Loader<T>::load(src, px + 2u * plane);
            }

            sum_r += r;
            sum_g += g;
            sum_b += b;

            y_plane[static_cast<std::size_t>(y) * pitch + x] = clamp_u8(bt709_y(r, g, b), 16.0f, 235.0f);
        }
    }

    // Box-filtered chroma from the 2x2 average — the standard 4:2:0 downsample.
    const float ar = sum_r * 0.25f;
    const float ag = sum_g * 0.25f;
    const float ab = sum_b * 0.25f;

    // NV12: full-height luma plane at `pitch` stride, then a half-height plane of
    // interleaved Cb,Cr pairs at the SAME pitch. NVENC derives the chroma plane
    // offset from the registered surface height. That retained allocation can
    // be larger than this job's active image after encoder reconfiguration.
    std::uint8_t* uv_plane = nv12 + pitch * static_cast<std::size_t>(surface_height);
    std::uint8_t* uv = uv_plane + static_cast<std::size_t>(qy) * pitch + static_cast<std::size_t>(qx) * 2u;
    uv[0] = clamp_u8(bt709_cb(ar, ag, ab), 16.0f, 240.0f);
    uv[1] = clamp_u8(bt709_cr(ar, ag, ab), 16.0f, 240.0f);
}

// A chunk's moments: every sample normalised (uint8 over 255, floats as they are), its sum and its sum of
// squares added into `state[0]` and `state[1]`. One strided pass with no scratch memory on the card: each thread
// sums its own samples in double, the block folds its threads' totals in shared memory, and one thread of the
// block adds the two totals to `state`.
template <typename T>
__global__ void rgb_moments_kernel(const T* __restrict__ src, std::size_t count, double* state) {
    __shared__ double sums[256];
    __shared__ double squares[256];
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    double sum = 0.0, square = 0.0;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        const double v = static_cast<double>(Loader<T>::load(src, i));
        sum += v;
        square += v * v;
    }
    sums[threadIdx.x] = sum;
    squares[threadIdx.x] = square;
    __syncthreads();
    for (unsigned half = blockDim.x / 2; half > 0; half /= 2) {
        if (threadIdx.x < half) {
            sums[threadIdx.x] += sums[threadIdx.x + half];
            squares[threadIdx.x] += squares[threadIdx.x + half];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(&state[0], sums[0]);
        atomicAdd(&state[1], squares[0]);
    }
}

template <typename T>
cudaError_t dispatch_moments(const void* src, std::size_t count, double* state, cudaStream_t stream) {
    // (256 threads a block, a power of two as the fold needs, and the shared arrays' size)
    constexpr unsigned kThreads = 256, kMostBlocks = 1024;
    const std::size_t wanted = (count + kThreads - 1) / kThreads;
    const unsigned blocks = static_cast<unsigned>(wanted < 1 ? 1 : (wanted > kMostBlocks ? kMostBlocks : wanted));
    rgb_moments_kernel<T><<<blocks, kThreads, 0, stream>>>(static_cast<const T*>(src), count, state);
    return cudaGetLastError();
}

template <typename T>
cudaError_t dispatch_layout(const void* src,
                            int layout,
                            int width,
                            int height,
                            int surface_height,
                            void* nv12,
                            std::size_t pitch,
                            cudaStream_t stream) {
    const dim3 block(16, 16);
    const dim3 grid((width / 2 + block.x - 1) / block.x, (height / 2 + block.y - 1) / block.y);
    const T* typed = static_cast<const T*>(src);
    auto* dst = static_cast<std::uint8_t*>(nv12);

    if (layout == kLayoutNHWC) {
        rgb_to_nv12_kernel<T, kLayoutNHWC><<<grid, block, 0, stream>>>(typed, width, height, surface_height, dst, pitch);
    } else {
        rgb_to_nv12_kernel<T, kLayoutNCHW><<<grid, block, 0, stream>>>(typed, width, height, surface_height, dst, pitch);
    }
    return cudaGetLastError();
}

}  // namespace

// Convert one frame of packed/planar RGB into the caller's NV12 surface.
//
// `src` points at a CONTIGUOUS single-frame view: NHWC => [H, W, 3],
// NCHW => [3, H, W]. `nv12` is a cuMemAllocPitch'd surface of
// pitch * (height * 3 / 2) bytes. Everything is enqueued on `stream`, which is
// the same stream NVENC is told about via nvEncSetIOCudaStreams, so the encoder's
// internal input copy is ordered after this kernel with no explicit sync.
//
// Returns a cudaError_t (cudaSuccess on a successful launch); the caller turns a
// failure into a std::runtime_error.
int rgb_to_nv12_launch(const void* src,
                       int dtype,
                       int layout,
                       int width,
                       int height,
                       int surface_height,
                       void* nv12,
                       std::size_t pitch,
                       cudaStream_t stream) {
    if ((width & 1) != 0 || (height & 1) != 0) return static_cast<int>(cudaErrorInvalidValue);

    cudaError_t err;
    switch (dtype) {
        case kRgbU8:
            err = dispatch_layout<std::uint8_t>(src, layout, width, height, surface_height, nv12, pitch, stream);
            break;
        case kRgbF16:
            err = dispatch_layout<__half>(src, layout, width, height, surface_height, nv12, pitch, stream);
            break;
        case kRgbBF16:
            err = dispatch_layout<__nv_bfloat16>(src, layout, width, height, surface_height, nv12, pitch, stream);
            break;
        case kRgbF32:
            err = dispatch_layout<float>(src, layout, width, height, surface_height, nv12, pitch, stream);
            break;
        default:
            err = cudaErrorInvalidValue;
            break;
    }
    return static_cast<int>(err);
}

// Add a chunk's sum and sum of squares (samples normalised: uint8 over 255, floats as they are) into `state`,
// two doubles on the chunk's card. `count` is every sample of the chunk, whatever its layout.
int rgb_moments_launch(const void* src, int dtype, std::size_t count, double* state, cudaStream_t stream) {
    cudaError_t err;
    switch (dtype) {
        case kRgbU8:   err = dispatch_moments<std::uint8_t>(src, count, state, stream); break;
        case kRgbF16:  err = dispatch_moments<__half>(src, count, state, stream); break;
        case kRgbBF16: err = dispatch_moments<__nv_bfloat16>(src, count, state, stream); break;
        case kRgbF32:  err = dispatch_moments<float>(src, count, state, stream); break;
        default:       err = cudaErrorInvalidValue; break;
    }
    return static_cast<int>(err);
}

}  // namespace foxburrow
