#pragma once
// Hand-written FP8 (e4m3) GEMM for Ada (sm_89): D[M,N] = alpha * A[M,K] . B[N,K]^T (+ bias[N]) (+ R[M,N]),
// fp32 accumulate, fp16 out. A = activations (row-major, K contiguous), B = weights (row-major
// [N,K], K contiguous) -- the layout every SDXL linear has.
//
// Multi-stage cp.async pipeline, XOR-swizzled shared memory, ldmatrix fragments double-
// buffered across the k32 steps, mma.sync.m16n8k32.e4m3, partial sums promoted to true fp32
// (see PROMOTE), grouped block order for L2 reuse, and an epilogue staged through shared
// memory so every global store (and residual load) is a coalesced 16-byte access.
//
// No torch or foxburrow headers: tools/sdxl_kernels' benchmarks build it standalone, and
// sdxl_fp8_gemm.cu instantiates the variants the per-card tables name.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <mutex>
#include <type_traits>

namespace sdxlk {

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// 16-byte async copy; src_bytes 0 zero-fills (rows past M or N).
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

// e4m3 x e4m3 -> f32, k32. On Blackwell GeForce (sm_120a) the block-scaled form with every
// scale 2^0 (ue8m0 127): the same products (2^0 is exact) into an fp32 accumulator -- the
// ISA does not promise its internal summation order matches the plain form's, so results may
// differ from an Ada card's in the last bits (within the same exact-reference bound) -- at
// full rate: that card runs the plain form, and Blackwell's unscaled kind::f8f6f4 form, at
// half rate with an fp32 accumulator (RTX 5070: 139 T plain, 277 T block-scaled;
// mma_rate_bench). The unlocked Ada cards run the plain form at full rate.
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
#define SDXLK_E4M3_MMA                                                                                         \
    "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
// (The scale register: every byte in every lane ue8m0 127 = 2^0, so whichever byte and
// thread the {byte-id, thread-id} selectors pick, every row of A and column of B gets 2^0.)
#define SDXLK_E4M3_UNIT_SCALES ", %10, {0, 0}, %10, {0, 0}"
#define SDXLK_E4M3_SCALE_INPUT , "r"(0x7f7f7f7fu)
#else
#define SDXLK_E4M3_MMA "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
#define SDXLK_E4M3_UNIT_SCALES ""
#define SDXLK_E4M3_SCALE_INPUT
#endif

__device__ __forceinline__ void mma_e4m3(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 890
    asm volatile(
        SDXLK_E4M3_MMA "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}" SDXLK_E4M3_UNIT_SCALES ";\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1) SDXLK_E4M3_SCALE_INPUT);
#else
    // No e4m3 tensor cores below sm_89; the dispatcher never launches there.
    __trap();
#endif
}
// The same, starting from zero (C = 0): the first step of a partial sum after a promotion,
// so nothing has to clear the accumulators (the sum is the same: 0 + a.b). The zero is the
// last operand: %10 after the six fragments, %11 after the block-scaled form's scale.
__device__ __forceinline__ void mma_e4m3_first(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 890
    const float zero = 0.f;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
#define SDXLK_E4M3_ZERO "{%11,%11,%11,%11}"
#else
#define SDXLK_E4M3_ZERO "{%10,%10,%10,%10}"
#endif
    asm volatile(
        SDXLK_E4M3_MMA "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, " SDXLK_E4M3_ZERO SDXLK_E4M3_UNIT_SCALES ";\n"
        : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1) SDXLK_E4M3_SCALE_INPUT, "f"(zero));
#undef SDXLK_E4M3_ZERO
#else
    __trap();
#endif
}
#undef SDXLK_E4M3_MMA
#undef SDXLK_E4M3_UNIT_SCALES
#undef SDXLK_E4M3_SCALE_INPUT

// s8 x s8 -> s32 (INT8 = 1): GeForce Ada runs it at twice e4m3's fp32-accumulate rate, and
// its accumulator is exact.
__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    __trap();
#endif
}

// A tile row is BK bytes = BK/16 chunks of 16 bytes. Chunk c of row r is stored at a
// swizzled chunk so the eight rows one ldmatrix phase reads cover all 32 banks once:
// 128-byte rows XOR with (r & 7); 64-byte rows (two per 128-byte line) with ((r >> 1) & 3).
template <int BK>
__device__ __forceinline__ int swz(int row, int chunk) {
    if constexpr (BK == 128) return row * 128 + ((chunk ^ (row & 7)) << 4);
    else return row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4);
}

// kGeglu: the GEMM is SDXL's GEGLU projection (K -> 2W) with its weight rows interleaved in
// groups of kGegluGroup -- [value 0..63 | gate 0..63 | value 64..127 | gate 64..127 | ...] --
// so every 128-column tile holds whole value/gate pairs. The epilogue rounds both halves to
// fp16 exactly as the separate linear stores them, applies geglu_kernel's arithmetic
// (fused_norm.cu) and writes only D[M, W]: the 2W-wide intermediate never reaches DRAM.
// kGegluQuant: kGeglu, then each row's 64-column output block quantised to e4m3 with its own
// scale (amax / 448) into Dq [M, N/2] and Ds [M, N/2 / 64] -- the next layer's block-scaled
// input (ASCALE = 1), with no fp16 output and no separate quantise pass.
enum Epilogue : int { kPlain = 0, kResidual = 1, kGeglu = 2, kGegluQuant = 3 };
constexpr int kGegluGroup = 64;
// Columns per activation scale block (ASCALE == 1): one fp32 scale per row per 64 of K.
constexpr int kActBlock = 64;

// geglu_kernel's arithmetic, element for element (fused_norm.cu): exact GELU with its
// fp16-rounded intermediate, then value * gelu(gate) rounded to fp16.
__device__ __forceinline__ __half geglu_value(__half value, __half gate) {
    const float g = __half2float(gate);
    const __half activated = __float2half_rn(g * 0.5f * (1.f + erff(g * 0.70710678118654752440f)));
    return __float2half_rn(__half2float(value) * __half2float(activated));
}

// PROMOTE: k32 mma steps the tensor cores accumulate before the partial sum is added into
// true fp32 registers. Ada's e4m3 mma keeps fewer bits than fp32 across a long accumulate
// chain (measured: 10x cuBLAS's error at K=5120 without promotion), as Hopper's does
// (DeepSeek-V3's "promotion to CUDA cores"). 0 = never promote.
// GROUP: block rows (of BM) walked together before moving to the next BN column, so the
// weight tiles a group shares stay in L2.
// MINB: blocks per SM the register budget must allow (__launch_bounds__' second argument);
// two or more resident blocks hide the ldmatrix->mma and barrier latency one block cannot.
// ASCALE: 0 -- scale_a is one fp32 for the whole activation (per tensor).
//         1 -- scale_a is [M, K/kActBlock] fp32: one scale per row per 64-wide block of K
//              (per token and channel block). A promotion never spans two blocks (PROMOTE
//              divides 2 k32 steps), so each partial sum is multiplied by its own block's
//              scale as it is promoted: exact for the scaled values, one multiply instead
//              of an add. Ada has no block-scaled mma; this is the DeepGEMM arrangement.
//              64, not 128: the GEGLU epilogue's 128-column tile holds exactly 64 output
//              columns of a row, so it can quantise its own output block in place.
//         2 -- scale_a is [M] fp32, one scale per row (per token), applied in the epilogue
//              (a row's scale is constant along K, so it factors out of the sum): the
//              per-token s8 linears' form (INT8 = 1, nothing to promote).
// A convolution as an implicit GEMM (CONV = 1): A is the NHWC e4m3 input [batch, h, w, c],
// rows are output pixels (M = batch * oh * ow, NHWC order), K runs (tap, input channel) with
// taps = ks * ks, and B is the weight [Cout, ks, ks, c] -- K-contiguous like a linear's.
// c % BK == 0, so a K tile is BK consecutive channels of ONE tap: contiguous input bytes,
// zero-filled where the tap falls in the padding.
// uh, uw (> 0): the convolution reads the input nearest-upsampled to uh x uw, without that
// tensor existing: a tap at upsampled (y, x) reads input row min(floor(y * sh), h - 1),
// PyTorch's nearest rule (sh = h / uh as float, or 1 / scale_factor); oh/ow are then the
// upsampled grid's outputs.
// rbcast: the residual (kResidual) is [batch, N], one row per sample broadcast over its
// output pixels -- a ResBlock's time embedding, `h + emb[:, :, None, None]`.
struct ConvGeom {
    int batch = 0, h = 0, w = 0, c = 0, oh = 0, ow = 0, ks = 1, stride = 1, pad = 0;
    int uh = 0, uw = 0;
    float sh = 1.f, sw = 1.f;
    int rbcast = 0;
};

// WCOL: scale_b is per output column ([N] fp32, a convolution's per-channel weight scales)
// rather than one value.
// INT8: A and B are s8 rather than e4m3 (same layouts, same bytes per element), summed in
// exact s32 -- no promotion -- and converted to fp32 once in the epilogue.
// OUT16: the 16-bit float D and the bias are in -- 0 fp16, 1 bf16 (the pointers stay typed
// __half; kPlain only). The models that run bf16 (MOSS) take the same kernel: the sum is
// scaled in fp32 either way and rounded once to the output's format.
template <int OUT16>
__device__ __forceinline__ uint32_t pack_out2(float a, float b) {
    if constexpr (OUT16 == 1) {
        const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&v);
    } else {
        const __half2 v = __floats2half2_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&v);
    }
}

template <int BM, int BN, int BK, int WM, int WN, int STAGES, int EPI, int PROMOTE, int GROUP, int MINB = 1,
          int ASCALE = 0, int CONV = 0, int WCOL = 0, int INT8 = 0, int OUT16 = 0>
__global__ void __launch_bounds__((BM / WM) * (BN / WN) * 32, MINB)
fp8_gemm_kernel(const uint8_t* __restrict__ A, const uint8_t* __restrict__ B, __half* __restrict__ D,
                const __half* __restrict__ bias, const __half* __restrict__ R, const float* __restrict__ scale_a,
                const float* __restrict__ scale_b, int M, int N, int K, uint8_t* __restrict__ Dq,
                float* __restrict__ Ds, ConvGeom geom) {
    static_assert(ASCALE != 1 || (PROMOTE > 0 && (kActBlock / 32) % (PROMOTE > 0 ? PROMOTE : 1) == 0),
                  "block scales need promotion within a block");
    static_assert(INT8 == 0 || (PROMOTE == 0 && ASCALE != 1), "s32 accumulates exactly: nothing to promote");
    static_assert(OUT16 == 0 || EPI == kPlain, "the residual and GEGLU epilogues read their staged tile as fp16");
    constexpr int CHUNKS = BK / 16;
    constexpr int KSTEPS = BK / 32;
    constexpr int WARPS_N = BN / WN;
    constexpr int THREADS = (BM / WM) * WARPS_N * 32;
    constexpr int MT = WM / 16;  // m16 tiles per warp
    constexpr int NT = WN / 8;   // n8 tiles per warp
    static_assert(NT % 2 == 0, "B fragments load two n-tiles per ldmatrix.x4");
    constexpr int A_CHUNKS = BM * CHUNKS, B_CHUNKS = BN * CHUNKS;
    static_assert(A_CHUNKS % THREADS == 0 && B_CHUNKS % THREADS == 0, "tile/thread mismatch");

    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* sA = smem;
    uint8_t* sB = smem + STAGES * BM * BK;
    // Block scales ride the pipeline beside A: per stage, BK/64 blocks of BM rows' scales.
    // They arrive transposed, [K/64][Mp] with Mp = M rounded up to 4, so one block's scales
    // for this tile's rows are BM contiguous floats: 16-byte chunks like everything else.
    constexpr int SBLOCKS = BK / kActBlock;
    float* sS = reinterpret_cast<float*>(smem + STAGES * (BM + BN) * BK);
    const int Mp = (M + 3) & ~3;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int warp_m = warp / WARPS_N, warp_n = warp % WARPS_N;

    // Grouped block order: consecutive blocks walk GROUP block-rows down one block-column.
    const int tiles_m = (M + BM - 1) / BM, tiles_n = (N + BN - 1) / BN;
    const int linear = blockIdx.x;
    const int per_group = GROUP * tiles_n;
    const int group = linear / per_group, first_m = group * GROUP;
    const int group_rows = min(tiles_m - first_m, GROUP);
    const int tile_m = first_m + (linear % per_group) % group_rows;
    const int tile_n = (linear % per_group) / group_rows;
    const int block_m = tile_m * BM, block_n = tile_n * BN;
    const int k_tiles = K / BK;

    // A convolution's rows are output pixels and never change across the K loop: each
    // thread's (b, oy, ox) are worked out once, here, not with divides on every tile.
    constexpr int AROWS = A_CHUNKS / THREADS;
    int conv_b[CONV == 1 ? AROWS : 1], conv_y[CONV == 1 ? AROWS : 1], conv_x[CONV == 1 ? AROWS : 1];
    if constexpr (CONV == 1) {
        const int plane = geom.oh * geom.ow;
#pragma unroll
        for (int i = 0; i < AROWS; ++i) {
            const int gm = block_m + (tid + i * THREADS) / CHUNKS;
            const int rem = gm % plane;
            conv_b[i] = gm < M ? gm / plane : -1;
            conv_y[i] = (rem / geom.ow) * geom.stride - geom.pad;
            conv_x[i] = (rem % geom.ow) * geom.stride - geom.pad;
        }
    }

    const auto load_stage = [&](int stage, int kt) {
        const int k0 = kt * BK;
        uint8_t* a = sA + stage * BM * BK;
        uint8_t* b = sB + stage * BN * BK;
        // (A convolution tile is one tap's channels: the tap is the same for every row.)
        const int tap = CONV == 1 ? k0 / geom.c : 0, c0 = CONV == 1 ? k0 - tap * geom.c : 0;
        const int tap_y = CONV == 1 ? tap / geom.ks : 0, tap_x = CONV == 1 ? tap - tap_y * geom.ks : 0;
        // (Bounds on the grid the taps index: the upsampled one when there is one.)
        const int grid_h = geom.uh ? geom.uh : geom.h, grid_w = geom.uw ? geom.uw : geom.w;
#pragma unroll
        for (int i = 0; i < AROWS; ++i) {
            const int idx = tid + i * THREADS, row = idx / CHUNKS, chunk = idx % CHUNKS;
            const int gm = block_m + row;
            if constexpr (CONV == 1) {
                int iy = conv_y[i] + tap_y, ix = conv_x[i] + tap_x;
                const bool valid = conv_b[i] >= 0 && iy >= 0 && iy < grid_h && ix >= 0 && ix < grid_w;
                if (geom.uh) {
                    iy = min(static_cast<int>(floorf(static_cast<float>(iy) * geom.sh)), geom.h - 1);
                    ix = min(static_cast<int>(floorf(static_cast<float>(ix) * geom.sw)), geom.w - 1);
                }
                const uint8_t* src = valid
                    ? A + ((static_cast<size_t>(conv_b[i]) * geom.h + iy) * geom.w + ix) * geom.c + c0 + chunk * 16
                    : A;
                cp_async16(smem_u32(a + swz<BK>(row, chunk)), src, valid ? 16 : 0);
            } else {
                const uint8_t* src = A + static_cast<size_t>(gm < M ? gm : 0) * K + k0 + chunk * 16;
                cp_async16(smem_u32(a + swz<BK>(row, chunk)), src, gm < M ? 16 : 0);
            }
        }
        if constexpr (ASCALE == 1) {
            constexpr int SCHUNKS = SBLOCKS * BM / 4;   // four scales per 16-byte chunk
            for (int idx = tid; idx < SCHUNKS; idx += THREADS) {
                const int blk = idx / (BM / 4), r4 = (idx % (BM / 4)) * 4;
                const int gm = block_m + r4, kb = k0 / kActBlock + blk;
                // Rows past M read as zeros (their outputs are never stored).
                const int valid = gm < M ? min(4, M - gm) : 0;
                const float* src = scale_a + static_cast<size_t>(kb) * Mp + (valid ? gm : 0);
                cp_async16(smem_u32(sS + (stage * SBLOCKS + blk) * BM + r4), src, valid * 4);
            }
        }
#pragma unroll
        for (int i = 0; i < B_CHUNKS / THREADS; ++i) {
            const int idx = tid + i * THREADS, row = idx / CHUNKS, chunk = idx % CHUNKS;
            const int gn = block_n + row;
            const uint8_t* src = B + static_cast<size_t>(gn < N ? gn : 0) * K + k0 + chunk * 16;
            cp_async16(smem_u32(b + swz<BK>(row, chunk)), src, gn < N ? 16 : 0);
        }
    };

    using Acc = typename std::conditional<INT8 == 1, int, float>::type;
    Acc acc[MT][NT][4];      // the tensor cores' running partial sum
    float total[MT][NT][4];  // true fp32 sum (PROMOTE > 0)
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc[i][j][e] = 0;
                total[i][j][e] = 0.f;
            }

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < k_tiles) load_stage(s, s);
        cp_async_commit();
    }

    uint32_t af[2][MT][4];
    uint32_t bf[2][NT][2];
    const auto load_frags = [&](int buf, const uint8_t* a, const uint8_t* b, int kk) {
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            const int row = warp_m * WM + i * 16 + (lane & 15);
            ldmatrix_x4(af[buf][i], smem_u32(a + swz<BK>(row, 2 * kk + (lane >> 4))));
        }
#pragma unroll
        for (int j = 0; j < NT; j += 2) {
            const int row = warp_n * WN + j * 8 + ((lane >> 4) << 3) + (lane & 7);
            uint32_t r[4];
            ldmatrix_x4(r, smem_u32(b + swz<BK>(row, 2 * kk + ((lane >> 3) & 1))));
            bf[buf][j][0] = r[0];
            bf[buf][j][1] = r[1];
            bf[buf][j + 1][0] = r[2];
            bf[buf][j + 1][1] = r[3];
        }
    };

    int steps = 0;  // k32 steps since the last promotion
    // Where a k tile holds whole promotion intervals, they sit at fixed steps of the unrolled
    // loop: promote after steps PROMOTE-1, 2*PROMOTE-1, ... and begin each interval with a
    // C = 0 mma (FIXED). Otherwise the running count above decides.
    constexpr bool FIXED = INT8 == 0 && ASCALE != 1 && PROMOTE > 0 && KSTEPS % (PROMOTE > 0 ? PROMOTE : 1) == 0;
    for (int kt = 0; kt < k_tiles; ++kt) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        // Refill the stage consumed STAGES-1 tiles ago (everyone has passed the barrier).
        const int next = kt + STAGES - 1;
        if (next < k_tiles) load_stage(next % STAGES, next);
        cp_async_commit();

        const int stage = kt % STAGES;
        const uint8_t* a = sA + stage * BM * BK;
        const uint8_t* b = sB + stage * BN * BK;
        load_frags(0, a, b, 0);
#pragma unroll
        for (int kk = 0; kk < KSTEPS; ++kk) {
            if (kk + 1 < KSTEPS) load_frags((kk + 1) & 1, a, b, kk + 1);
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    if constexpr (INT8 == 1) mma_s8(acc[i][j], af[kk & 1][i], bf[kk & 1][j][0], bf[kk & 1][j][1]);
                    else if (FIXED && kk % (PROMOTE > 0 ? PROMOTE : 1) == 0)
                        mma_e4m3_first(acc[i][j], af[kk & 1][i], bf[kk & 1][j][0], bf[kk & 1][j][1]);
                    else mma_e4m3(acc[i][j], af[kk & 1][i], bf[kk & 1][j][0], bf[kk & 1][j][1]);
                }
            if constexpr (FIXED) {
                if (kk % PROMOTE == PROMOTE - 1) {
#pragma unroll
                    for (int i = 0; i < MT; ++i)
#pragma unroll
                        for (int j = 0; j < NT; ++j)
#pragma unroll
                            for (int e = 0; e < 4; ++e) total[i][j][e] += acc[i][j][e];
                }
            } else if constexpr (PROMOTE > 0) {
                if (++steps == PROMOTE) {
                    steps = 0;
                    if constexpr (ASCALE == 1) {
                        // The block (of this stage's) the steps just finished lie in; this
                        // thread's rows are g and g + 8 of each m16 tile (accumulator
                        // elements 0-1 and 2-3).
                        const float* scales = sS + (stage * SBLOCKS + (kk * 32) / kActBlock) * BM;
#pragma unroll
                        for (int i = 0; i < MT; ++i) {
                            const int r0 = warp_m * WM + i * 16 + (lane >> 2);
                            const float s0 = scales[r0], s1 = scales[r0 + 8];
#pragma unroll
                            for (int j = 0; j < NT; ++j) {
                                total[i][j][0] += acc[i][j][0] * s0;
                                total[i][j][1] += acc[i][j][1] * s0;
                                total[i][j][2] += acc[i][j][2] * s1;
                                total[i][j][3] += acc[i][j][3] * s1;
#pragma unroll
                                for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;
                            }
                        }
                    } else {
#pragma unroll
                        for (int i = 0; i < MT; ++i)
#pragma unroll
                            for (int j = 0; j < NT; ++j)
#pragma unroll
                                for (int e = 0; e < 4; ++e) {
                                    total[i][j][e] += acc[i][j][e];
                                    acc[i][j][e] = 0.f;
                                }
                    }
                }
            }
        }
    }
    cp_async_wait<0>();
    __syncthreads();  // every warp is done reading the pipeline: its smem becomes the epilogue's

    // (Block scales were applied at promotion; only the weight's remains. Per-column weight
    // scales multiply in per column below.)
    // (Per-row scales, ASCALE 2, multiply in per row below.)
    const float alpha = (ASCALE != 0 ? 1.f : scale_a[0]) * (WCOL == 1 ? 1.f : scale_b[0]);
    const int g = lane >> 2, t = lane & 3;
    // Stage alpha * sum + bias as fp16 (OUT16 1: bf16) in shared memory, [BM][BN + 8] (the pad breaks
    // bank conflicts between the row pairs a thread writes).
    constexpr int SP = BN + 8;
    static_assert(BM * SP * 2 <= STAGES * (BM + BN) * BK, "epilogue tile must fit the pipeline smem");
    __half* sD = reinterpret_cast<__half*>(smem);
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        const int cl = warp_n * WN + j * 8 + 2 * t;
        float b0 = 0.f, b1 = 0.f, a0 = alpha, a1 = alpha;
        if (bias && block_n + cl < N) {
            if constexpr (OUT16 == 1) {
                const float2 bb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + block_n + cl));
                b0 = bb.x;
                b1 = bb.y;
            } else {
                const __half2 bb = *reinterpret_cast<const __half2*>(bias + block_n + cl);
                b0 = __low2float(bb);
                b1 = __high2float(bb);
            }
        }
        if constexpr (WCOL == 1) {
            if (block_n + cl < N) {
                a0 *= scale_b[block_n + cl];
                a1 *= scale_b[block_n + cl + 1];
            }
        }
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int rl = warp_m * WM + i * 16 + g + h * 8;
                // (FIXED: every k tile ended on a promotion, so the sum is all in `total`.)
                const float s0 = FIXED ? total[i][j][2 * h]
                                 : PROMOTE > 0 ? total[i][j][2 * h] + acc[i][j][2 * h]
                                               : static_cast<float>(acc[i][j][2 * h]);
                const float s1 = FIXED ? total[i][j][2 * h + 1]
                                 : PROMOTE > 0 ? total[i][j][2 * h + 1] + acc[i][j][2 * h + 1]
                                               : static_cast<float>(acc[i][j][2 * h + 1]);
                if constexpr (ASCALE == 2) {
                    // sum * (row scale * column scale) + bias. (Rows past M are never stored.)
                    const float ra = scale_a[min(block_m + rl, M - 1)];
                    *reinterpret_cast<uint32_t*>(sD + rl * SP + cl) =
                        pack_out2<OUT16>(s0 * (ra * a0) + b0, s1 * (ra * a1) + b1);
                } else {
                    *reinterpret_cast<uint32_t*>(sD + rl * SP + cl) = pack_out2<OUT16>(s0 * a0 + b0, s1 * a1 + b1);
                }
            }
    }
    __syncthreads();
    if constexpr (EPI == kGegluQuant) {
        static_assert(BN % (2 * kGegluGroup) == 0, "a GEGLU tile holds whole value/gate groups");
        constexpr int OUT = BN / 2, OVEC = OUT / 8;
        static_assert(OVEC % 8 == 0 && THREADS % 32 == 0, "eight consecutive lanes hold one 64-column block");
        const int width = N / 2;
        // Every thread runs the same trip count so the block reductions' shuffles converge.
        for (int base = 0; base < BM * OVEC; base += THREADS) {
            const int idx = base + tid;
            const int rl = idx / OVEC, oc = (idx % OVEC) * 8;
            const int row = block_m + rl, col = block_n / 2 + oc;
            const bool live = idx < BM * OVEC && row < M && col < width;
            float y[8];
            float amax = 0.f;
            if (live) {
                const int group = oc / kGegluGroup, j = oc % kGegluGroup;
                const __half* value = sD + rl * SP + group * 2 * kGegluGroup + j;
                const __half* gate = value + kGegluGroup;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    y[e] = __half2float(geglu_value(value[e], gate[e]));
                    amax = fmaxf(amax, fabsf(y[e]));
                }
            }
            // The eight lanes of one row's 64-column block (aligned: OVEC % 8 == 0).
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            if (!live) continue;
            float scale = amax > 0.f ? amax / 448.f : 1.f;
            if (!(scale > 0.f) || !isfinite(scale)) scale = 1.f;
            const float inv = 1.f / scale;
            uint2 packed;
            uint16_t* p = reinterpret_cast<uint16_t*>(&packed);
#pragma unroll
            for (int e = 0; e < 4; ++e)
                p[e] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(y[2 * e] * inv, y[2 * e + 1] * inv),
                                                                      __NV_SATFINITE, __NV_E4M3));
            *reinterpret_cast<uint2*>(Dq + static_cast<size_t>(row) * width + col) = packed;
            // (Transposed, [W/64][Mp]: the next GEMM's tile reads a block's rows contiguously.)
            if (col % kActBlock == 0) Ds[static_cast<size_t>(col / kActBlock) * ((M + 3) & ~3) + row] = scale;
        }
        return;
    }
    if constexpr (EPI == kGeglu) {
        static_assert(BN % (2 * kGegluGroup) == 0, "a GEGLU tile holds whole value/gate groups");
        // Output columns of this tile: BN/2, starting at block_n/2, in D[M, N/2].
        // Ds, when given, is the output's |max| as float bits (zeroed by the caller): the
        // quantise of the next linear's input then skips its own max pass. fmaxf drops a
        // NaN and keeps an Inf, as that pass (fp8_quant.cu block_amax_kernel) does.
        constexpr int OUT = BN / 2, OVEC = OUT / 8;
        const int width = N / 2;
        float amax = 0.f;
#pragma unroll 4
        for (int idx = tid; idx < BM * OVEC; idx += THREADS) {
            const int rl = idx / OVEC, oc = (idx % OVEC) * 8;
            const int row = block_m + rl, col = block_n / 2 + oc;
            if (row >= M || col >= width) continue;
            const int group = oc / kGegluGroup, j = oc % kGegluGroup;
            const __half* value = sD + rl * SP + group * 2 * kGegluGroup + j;
            const __half* gate = value + kGegluGroup;
            uint4 v;
            __half* out = reinterpret_cast<__half*>(&v);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                out[e] = geglu_value(value[e], gate[e]);
                amax = fmaxf(amax, fabsf(__half2float(out[e])));
            }
            *reinterpret_cast<uint4*>(D + static_cast<size_t>(row) * width + col) = v;
        }
        if (Ds) {
            // EVERY THREAD MUST REACH THIS: the shuffle names the full warp and the barriers
            // the whole block. The loop above only `continue`s; never add an early exit to
            // it (Ds is uniform per launch, so the branch itself is).
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, off));
            __syncthreads();   // sD is done with; its first words hold the warps' maxima
            float* warp_max = reinterpret_cast<float*>(smem);
            if (lane == 0) warp_max[warp] = amax;
            __syncthreads();
            if (tid == 0) {
                for (int w = 1; w < THREADS / 32; ++w) amax = fmaxf(amax, warp_max[w]);
                atomicMax(reinterpret_cast<unsigned*>(Ds), __float_as_uint(amax));
            }
        }
        return;
    }
    // Coalesced: each thread moves 8 halves (16 bytes) per step.
    constexpr int VEC = BN / 8;
#pragma unroll 4
    for (int idx = tid; idx < BM * VEC; idx += THREADS) {
        const int rl = idx / VEC, cl = (idx % VEC) * 8;
        const int row = block_m + rl, col = block_n + cl;
        if (row >= M || col >= N) continue;
        uint4 v = *reinterpret_cast<const uint4*>(sD + rl * SP + cl);
        const size_t o = static_cast<size_t>(row) * N + col;
        if constexpr (EPI == kResidual) {
            // fp16 + fp16 summed in fp32 and rounded to fp16: ATen's eager add of two fp16
            // tensors, so the fused residual gives the same bytes as the separate add.
            // (A broadcast residual -- CONV rbcast -- is the row's sample's [N] row.)
            const size_t ro = CONV == 1 && geom.rbcast
                ? static_cast<size_t>(row / (geom.oh * geom.ow)) * N + col : o;
            const uint4 r = *reinterpret_cast<const uint4*>(R + ro);
            __half2* hv = reinterpret_cast<__half2*>(&v);
            const __half2* hr = reinterpret_cast<const __half2*>(&r);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 x = __half22float2(hv[e]), y = __half22float2(hr[e]);
                hv[e] = __floats2half2_rn(x.x + y.x, x.y + y.y);
            }
        }
        *reinterpret_cast<uint4*>(D + o) = v;
    }
}

template <int BM, int BN, int BK, int WM, int WN, int STAGES, int EPI, int PROMOTE, int GROUP, int MINB, int ASCALE,
          int CONV, int WCOL, int INT8 = 0, int OUT16 = 0>
cudaError_t launch_fp8_impl(const uint8_t* A, const uint8_t* B, __half* D, const __half* bias, const __half* R,
                            const float* sa, const float* sb, int M, int N, int K, cudaStream_t stream,
                            uint8_t* Dq, float* Ds, const ConvGeom& geom) {
    if (EPI == kGegluQuant && (!Dq || !Ds || (N / 2) % kActBlock)) return cudaErrorInvalidValue;
    constexpr int threads = (BM / WM) * (BN / WN) * 32;
    constexpr int smem = STAGES * (BM + BN) * BK + (ASCALE == 1 ? STAGES * BM * (BK / kActBlock) * 4 : 0);
    if (K % BK || N % 8 || (ASCALE == 1 && K % kActBlock)) return cudaErrorInvalidValue;
    if (CONV == 1 && (geom.c % BK || K != geom.ks * geom.ks * geom.c)) return cudaErrorInvalidValue;
    if (CONV == 1 && (geom.uh < 0 || geom.uw < 0 || (geom.uh > 0) != (geom.uw > 0))) return cudaErrorInvalidValue;
    auto kernel = fp8_gemm_kernel<BM, BN, BK, WM, WN, STAGES, EPI, PROMOTE, GROUP, MINB, ASCALE, CONV, WCOL, INT8, OUT16>;
    // More than 48 KiB of dynamic shared memory is a per-device opt-in: every GPU loads its
    // own copy of the kernel, so each one is configured once, and a failure is remembered
    // and returned rather than retried on every call.
    constexpr int kMaxDevices = 64;
    static std::once_flag configured[kMaxDevices];
    static cudaError_t configuration[kMaxDevices];
    int device = 0;
    if (const auto e = cudaGetDevice(&device); e != cudaSuccess) return e;
    if (device < 0 || device >= kMaxDevices) return cudaErrorInvalidDevice;
    std::call_once(configured[device], [&] {
        configuration[device] = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    });
    if (configuration[device] != cudaSuccess) return configuration[device];
    // An error some earlier launch left pending is not this kernel's: report it as found
    // instead of launching and taking the blame.
    if (const auto pending = cudaPeekAtLastError(); pending != cudaSuccess) return pending;
    const int blocks = ((M + BM - 1) / BM) * ((N + BN - 1) / BN);
    kernel<<<blocks, threads, smem, stream>>>(A, B, D, bias, R, sa, sb, M, N, K, Dq, Ds, geom);
    return cudaGetLastError();
}

// The per-token s8 linear: A = s8 [M, K] with one fp32 scale per row (sa, [M]), B = s8 [N, K]
// with one per output row (sb, [N]); D = sum * sa[m] * sb[n] (+ bias) (+ R), summed exactly in
// s32. (PROMOTE is ignored.) Dq/Ds as launch_fp8_gemm's (Ds: kGeglu's |max| output).
// OUT16 1: D and the bias are bf16 (kPlain only; see the kernel).
template <int BM, int BN, int BK, int WM, int WN, int STAGES, int EPI, int PROMOTE, int GROUP, int MINB = 1,
          int OUT16 = 0>
cudaError_t launch_int8_gemm(const uint8_t* A, const uint8_t* B, __half* D, const __half* bias, const __half* R,
                             const float* sa, const float* sb, int M, int N, int K, cudaStream_t stream,
                             uint8_t* Dq = nullptr, float* Ds = nullptr) {
    return launch_fp8_impl<BM, BN, BK, WM, WN, STAGES, EPI, 0, GROUP, MINB, 2, 0, 1, 1, OUT16>(
        A, B, D, bias, R, sa, sb, M, N, K, stream, Dq, Ds, ConvGeom{});
}

// D[M,N] = A . B^T as above (linears).
template <int BM, int BN, int BK, int WM, int WN, int STAGES, int EPI, int PROMOTE, int GROUP, int MINB = 1,
          int ASCALE = 0>
cudaError_t launch_fp8_gemm(const uint8_t* A, const uint8_t* B, __half* D, const __half* bias, const __half* R,
                            const float* sa, const float* sb, int M, int N, int K, cudaStream_t stream,
                            uint8_t* Dq = nullptr, float* Ds = nullptr) {
    return launch_fp8_impl<BM, BN, BK, WM, WN, STAGES, EPI, PROMOTE, GROUP, MINB, ASCALE, 0, 0>(
        A, B, D, bias, R, sa, sb, M, N, K, stream, Dq, Ds, ConvGeom{});
}

// An NHWC convolution, implicit GEMM (see ConvGeom): A = e4m3 input [batch, h, w, c] with one
// per-tensor scale (sa), B = e4m3 weight [cout, ks, ks, c] with per-output-channel scales
// (sb, [cout]), D = fp16 output [batch, oh, ow, cout] (+ bias[cout]) (+ R, same shape).
template <int BM, int BN, int BK, int WM, int WN, int STAGES, int EPI, int PROMOTE, int GROUP, int MINB = 1>
cudaError_t launch_fp8_conv(const uint8_t* A, const uint8_t* B, __half* D, const __half* bias, const __half* R,
                            const float* sa, const float* sb, int cout, const ConvGeom& geom, cudaStream_t stream) {
    const int M = geom.batch * geom.oh * geom.ow, K = geom.ks * geom.ks * geom.c;
    return launch_fp8_impl<BM, BN, BK, WM, WN, STAGES, EPI, PROMOTE, GROUP, MINB, 0, 1, 1>(
        A, B, D, bias, R, sa, sb, M, cout, K, stream, nullptr, nullptr, geom);
}

// launch_fp8_conv with s8 operands (INT8): A = s8 input with one per-tensor scale, B = s8
// weight [cout, ks, ks, c] with per-output-channel scales. (PROMOTE is ignored: s32 is exact.)
template <int BM, int BN, int BK, int WM, int WN, int STAGES, int EPI, int PROMOTE, int GROUP, int MINB = 1>
cudaError_t launch_int8_conv(const uint8_t* A, const uint8_t* B, __half* D, const __half* bias, const __half* R,
                             const float* sa, const float* sb, int cout, const ConvGeom& geom, cudaStream_t stream) {
    const int M = geom.batch * geom.oh * geom.ow, K = geom.ks * geom.ks * geom.c;
    return launch_fp8_impl<BM, BN, BK, WM, WN, STAGES, EPI, 0, GROUP, MINB, 0, 1, 1, 1>(
        A, B, D, bias, R, sa, sb, M, cout, K, stream, nullptr, nullptr, geom);
}

}  // namespace sdxlk
