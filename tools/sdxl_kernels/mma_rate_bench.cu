// mma_rate_bench: the tensor-core rate of each mma.sync form a hand-written SDXL kernel could
// use, on this card -- e4m3 with fp32 and with fp16 accumulators, s8 with s32 (exact), f16
// with f32 and f16. GeForce parts run some forms at half rate; this measures which.
//
// nvcc -O3 -std=c++20 -arch=sm_89 mma_rate_bench.cu -o mma_rate_bench   (sm_120a on Blackwell)
// mma_rate_bench <cuda index>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

constexpr int kChains = 8;      // independent accumulators per warp (hides mma latency)
constexpr int kIters = 4096;

template <int FORM>
__global__ void rate(uint32_t seed, float* sink) {
    uint32_t a[4], b[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) a[i] = seed * (threadIdx.x + 3 * i + 1) | 0x01010101u;
    b[0] = seed ^ threadIdx.x;
    b[1] = seed + threadIdx.x;
    float facc[kChains][4] = {};
    uint32_t hacc[kChains][2] = {};
    int iacc[kChains][4] = {};
    for (int it = 0; it < kIters; ++it) {
#pragma unroll
        for (int c = 0; c < kChains; ++c) {
            if constexpr (FORM == 0) {   // e4m3 x e4m3 -> f32, k32
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                    "{%0,%1,%2,%3};\n"
                    : "+f"(facc[c][0]), "+f"(facc[c][1]), "+f"(facc[c][2]), "+f"(facc[c][3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
            } else if constexpr (FORM == 1) {   // e4m3 x e4m3 -> f16, k32
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, "
                    "{%0,%1};\n"
                    : "+r"(hacc[c][0]), "+r"(hacc[c][1])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
            } else if constexpr (FORM == 2) {   // s8 x s8 -> s32, k32
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                    "{%0,%1,%2,%3};\n"
                    : "+r"(iacc[c][0]), "+r"(iacc[c][1]), "+r"(iacc[c][2]), "+r"(iacc[c][3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
            } else if constexpr (FORM == 3) {   // f16 x f16 -> f32, k16
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                    "{%0,%1,%2,%3};\n"
                    : "+f"(facc[c][0]), "+f"(facc[c][1]), "+f"(facc[c][2]), "+f"(facc[c][3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
            } else if constexpr (FORM == 5) {   // Blackwell's own form: kind::f8f6f4 e4m3 -> f32, k32
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, "
                    "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(facc[c][0]), "+f"(facc[c][1]), "+f"(facc[c][2]), "+f"(facc[c][3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
                __trap();   // (needs -arch=sm_120a)
#endif
            } else if constexpr (FORM == 6) {   // kind::mxf8f6f4 block-scaled, every scale 2^0: e4m3 -> f32
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
                const uint32_t unit = 0x7f7f7f7fu;   // ue8m0 127 = 2^0
                asm volatile(
                    "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %10, {0, 0};\n"
                    : "+f"(facc[c][0]), "+f"(facc[c][1]), "+f"(facc[c][2]), "+f"(facc[c][3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(unit));
#else
                __trap();   // (needs -arch=sm_120a)
#endif
            } else {   // f16 x f16 -> f16, k16
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                    : "+r"(hacc[c][0]), "+r"(hacc[c][1])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
            }
        }
    }
    float s = 0;
#pragma unroll
    for (int c = 0; c < kChains; ++c)
#pragma unroll
        for (int i = 0; i < 4; ++i) s += facc[c][i] + static_cast<float>(iacc[c][i]) + (i < 2 ? hacc[c][i] : 0u);
    if (s == 1.2345f) *sink = s;
}

int main(int argc, char** argv) {
    const int dev = argc > 1 ? std::atoi(argv[1]) : 0;
    cudaSetDevice(dev);
    cudaDeviceProp p{};
    cudaGetDeviceProperties(&p, dev);
    std::printf("# %s sm%d%d x%d\n", p.name, p.major, p.minor, p.multiProcessorCount);
    float* sink;
    cudaMalloc(&sink, 4);
    const int blocks = p.multiProcessorCount * 8, threads = 128;
    const char* names[] = {"e4m3->f32 k32", "e4m3->f16 k32", "s8->s32 k32", "f16->f32 k16", "f16->f16 k16",
                           "f8f6f4 e4m3->f32", "mxf8f6f4 bs e4m3->f32"};
    const double flops_per_mma[] = {2.0 * 16 * 8 * 32, 2.0 * 16 * 8 * 32, 2.0 * 16 * 8 * 32, 2.0 * 16 * 8 * 16,
                                    2.0 * 16 * 8 * 16, 2.0 * 16 * 8 * 32, 2.0 * 16 * 8 * 32};
    void (*kernels[])(uint32_t, float*) = {rate<0>, rate<1>, rate<2>, rate<3>, rate<4>, rate<5>, rate<6>};
    // (The last two, Blackwell's kind::f8f6f4 and block-scaled kind::mxf8f6f4 forms, only in an
    // sm_120a build and on such a card.)
    const int forms = p.major >= 12 ? 7 : 5;
    for (int f = 0; f < forms; ++f) {
        kernels[f]<<<blocks, threads>>>(7, sink);
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        cudaEventRecord(a);
        for (int r = 0; r < 5; ++r) kernels[f]<<<blocks, threads>>>(7 + r, sink);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms;
        cudaEventElapsedTime(&ms, a, b);
        const auto err = cudaGetLastError();
        const double mmas = 5.0 * blocks * (threads / 32) * double(kIters) * kChains;
        std::printf("%-16s %8.1f T(FL)OPS  %s\n", names[f], mmas * flops_per_mma[f] / (ms * 1e-3) / 1e12,
                    err == cudaSuccess ? "" : cudaGetErrorString(err));
    }
    return 0;
}
