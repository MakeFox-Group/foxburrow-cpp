// W4A16 kernels for few-token steps (see gemma4_gemv.hpp).

#include "foxburrow/gemma4_gemv.hpp"
#include "foxburrow/cuda_block_sum.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace foxburrow::gemma4 {

namespace {

constexpr int kWarps = 4;   // output rows per block
// Weight words a lane loads before using any. One a loop pass made a lane's
// loads one DRAM round trip after another: a word in flight a lane, about
// 4 KB an SM, 600 GB/s at most. The sums keep their order.
constexpr int kAhead = 4;

// q - 8 as a float, exactly, for the nibble q at bit B of w: q ORed into the
// mantissa (bits 0-22) of 2^23 is the float 2^23 + q 2^B, which one fused
// multiply-add scales by 2^-B and offsets, its result exact. The nibble must
// end below bit 23, the exponent's first. An int-to-float conversion per
// nibble (with the shift, mask and subtraction around it) made the GEMVs
// bound by the integer pipe.
template <int B>
__device__ __forceinline__ float nibble_minus_8(std::uint32_t w) {
    static_assert(B >= 0 && B % 4 == 0 && B + 4 <= 23, "the nibble must sit inside the mantissa");
    const float m = __uint_as_float((w & (0xFu << B)) | 0x4B000000u);
    if constexpr (B == 0) return __fsub_rn(m, 8388616.f);
    else return __fmaf_rn(m, 1.f / static_cast<float>(1 << B), -(static_cast<float>(1 << (23 - B)) + 8.f));
}

// The 8 int4 weights of one packed int32 (nibble n at bits 4n, stored q+8),
// each q - 8, into q[n].
__device__ __forceinline__ void unpack8(std::uint32_t w, float (&q)[8]) {
    const std::uint32_t hi = w >> 16;   // nibbles 4-7, now at bits 0-15
    q[0] = nibble_minus_8<0>(w);
    q[1] = nibble_minus_8<4>(w);
    q[2] = nibble_minus_8<8>(w);
    q[3] = nibble_minus_8<12>(w);
    q[4] = nibble_minus_8<0>(hi);
    q[5] = nibble_minus_8<4>(hi);
    q[6] = nibble_minus_8<8>(hi);
    q[7] = nibble_minus_8<12>(hi);
}

// Unpacked weights against 8 bf16 activations: the one sum every GEMV makes
// of a word, so a word unpacked once serves every token alike.
__device__ __forceinline__ float dot8(const float (&q)[8], const uint4 xv) {
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 xf = __bfloat1622float2(x2[j]);
        s += q[2 * j] * xf.x;
        s += q[2 * j + 1] * xf.y;
    }
    return s;
}

__device__ __forceinline__ float dot8(std::uint32_t w, const uint4 xv) {
    float q[8];
    unpack8(w, q);
    return dot8(q, xv);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ void store(__nv_bfloat16* y, long long i, float v) { y[i] = __float2bfloat16(v); }
__device__ __forceinline__ void store(float* y, long long i, float v) { y[i] = v; }

__device__ __forceinline__ unsigned smem_u32(const void* p) { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
    // src-size 0 fills the 16 bytes with zeros (rows past the expert's end).
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(smem)), "l"(gmem), "r"(valid ? 16 : 0));
}
// cp_async16 for a stream read once (an expert's weights): first out of L2,
// so what is read again (the pairs' inputs, the scales) stays there. Its
// `policy` from evict_first_policy().
__device__ __forceinline__ std::uint64_t evict_first_policy() {
    std::uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    return policy;
}
__device__ __forceinline__ void cp_async16_stream(void* smem, const void* gmem, bool valid, std::uint64_t policy) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" ::"r"(smem_u32(smem)), "l"(gmem),
                 "r"(valid ? 16 : 0), "l"(policy));
}
__device__ __forceinline__ void cp_async4(void* smem, const void* gmem, bool valid) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(smem_u32(smem)), "l"(gmem), "r"(valid ? 4 : 0));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}

// C += A B: A 16x16 bf16 (row), B 16x8 bf16 (col), C 16x8 fp32. Not volatile:
// a pure function of its operands, which the compiler may interleave with
// other work (volatile, every mma kept its place in the source order).
__device__ __forceinline__ void mma_bf16(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Where the output rows go: part p holds rows [start[p], start[p + 1]) as a
// contiguous [M, start[p + 1] - start[p]]. One part is the plain [M, N].
template <typename Out>
struct GemvOut {
    static_assert(kGemvMaxParts == 3, "gemv_kernel chooses among three parts by constant index");
    Out* y[kGemvMaxParts];
    int start[kGemvMaxParts + 1];
    int parts;
};

// Row n's part: its output, the part's width, n's column in it. Chosen by
// constant indices only: indexing the parameter's arrays by a value computed
// here puts the whole parameter in local memory (a 48-byte stack frame in
// every thread, which cost decode about a fifth of its speed).
template <typename Out>
__device__ __forceinline__ void part_of(const GemvOut<Out>& out, int n, Out*& y, long long& width, long long& col) {
    y = out.y[0];
    int first = out.start[0], end = out.start[1];
    if (out.parts > 1 && n >= out.start[1]) {
        y = out.y[1];
        first = out.start[1];
        end = out.start[2];
    }
    if (out.parts > 2 && n >= out.start[2]) {
        y = out.y[2];
        first = out.start[2];
        end = out.start[3];
    }
    width = end - first;
    col = n - first;
}

// y[m, n] = sum_k x[m, k] W[n, k], one warp per n, every m < M <= MT at
// once. MT bounds the accumulators a thread holds: the 16 of the widest made
// a one-token launch 72 registers a thread, too few warps an SM.
template <typename Out, int MT>
__global__ void gemv_kernel(const __nv_bfloat16* __restrict__ x, const std::uint32_t* __restrict__ packed,
                            const __nv_bfloat16* __restrict__ scales, const GemvOut<Out> out,
                            int M, int N, int K) {
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * kWarps + (threadIdx.x >> 5);
    if (n >= N) return;
    const int words = K / 8;
    const std::uint32_t* wrow = packed + static_cast<long long>(n) * words;
    const __nv_bfloat16* srow = scales + static_cast<long long>(n) * (K / 32);
    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.f;
    for (int i0 = lane; i0 < words; i0 += 32 * kAhead) {
        // (the first token's activations load with the weights: loaded at
        // their use, each waited on its own)
        std::uint32_t w[kAhead];
        float s[kAhead];
        uint4 x0[kAhead];
#pragma unroll
        for (int u = 0; u < kAhead; ++u) {
            const int i = i0 + 32 * u;
            const bool in = i < words;
            w[u] = in ? wrow[i] : 0u;
            s[u] = in ? __bfloat162float(srow[i >> 2]) : 0.f;
            x0[u] = in ? *reinterpret_cast<const uint4*>(x + 8 * i) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int u = 0; u < kAhead; ++u) {
            const int i = i0 + 32 * u;
            if (i >= words) break;
            // The word unpacked once for every token (unpacked per token, a
            // four-token launch took twice a one-token one's time). A token's
            // activations load whether or not it exists (no branch between a
            // word's loads); only tokens below M sum (the branch is uniform).
            float q[8];
            unpack8(w[u], q);
            acc[0] += s[u] * dot8(q, x0[u]);
#pragma unroll
            for (int m = 1; m < MT; ++m) {
                const uint4 xv = m < M ? *reinterpret_cast<const uint4*>(x + static_cast<long long>(m) * K + 8 * i)
                                       : make_uint4(0, 0, 0, 0);
                if (m < M) acc[m] += s[u] * dot8(q, xv);
            }
        }
    }
    Out* y;
    long long width, col;
    part_of(out, n, y, width, col);
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m >= M) break;
        const float v = warp_sum(acc[m]);
        if (lane == 0) store(y, static_cast<long long>(m) * width + col, v);
    }
}

// ---- Tensor cores for 2 to 32 tokens ------------------------------------------
//
// mma.sync m16n8k16 (bf16 in, fp32 accumulate): A is 16 weight rows, B 8
// tokens. A lane (g = lane / 4, t = lane % 4) holds word t of each 32-column
// group of rows g and g + 8 (columns 8t..8t+7), unpacked by pairs (j, j + 4)
// into bf16x2 (q - 8, a small integer: exact); the mma's k positions are mapped
// onto those pairs and the activations are paired alike (a dot product's
// terms may come in any order, so long as both operands share it). A group's
// two mma steps sum into a zeroed fragment, which its scale then adds to the
// row's fp32 sum: acc += s_g * (sum over the group), the scalar kernel's form
// with another order of sums (so not bit for bit it: one token keeps the
// scalar kernel). A block's warps split K by units of 4 pairs of groups, as
// many as K alone decides, and add their parts in warp order: a row's
// arithmetic depends on its row, its token and K only, so a stacked launch
// and the per-projection ones agree bit for bit. At four tokens the scalar
// kernel spends about 130 instructions a weight word (a conversion and a
// multiply-add per value per token), this one about 31 (the LM head, ncu).
//
// The weights reach shared memory 128 bytes of a row at a time (8 lanes a
// row, a unit of its 4 pairs: whole lines), as the scalar kernel reads them.
// Any load narrower, a sector a row (the mma's word t of a group, or a pair a
// copy), had DRAM read 1.6-1.8x the LM head's weights (this kernel 1.3x, the
// scalar one 1.2x): a line's sectors, asked for one by one, came from DRAM
// more than once.
constexpr int kTcUnit = 4;      // pairs of groups (64 columns) a stage holds: 128 bytes a row
constexpr int kTcMaxWarps = 8;  // warps splitting K in a block

// A stage: a unit of 16 rows (row r's 16-byte chunk c at c ^ (r % 8), so
// ldmatrix's eight rows of a chunk fall in distinct banks).
struct TcStage {
    std::uint32_t w[16][8 * kTcUnit];
};

// A warp's scale words of a tile (a pair's two groups a word): its pairs of
// each of the 16 rows, a row at this stride (odd: the eight rows a read
// takes fall in distinct banks).
__host__ __device__ inline int tc_scale_stride(int pairs, int warps) {
    const int units = (pairs + kTcUnit - 1) / kTcUnit, most = (units + warps - 1) / warps;
    return (kTcUnit * most < pairs ? kTcUnit * most : pairs) | 1;
}

// Pair j of the word as bf16x2 (column j low, column j + 4 high), each q - 8:
// the nibble ORed into bf16 128 (whose step is 1) is 128 + q, less 136.
__device__ __forceinline__ void unpack8_bf16(std::uint32_t w, std::uint32_t (&p)[4]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        std::uint32_t t;
        asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(t) : "r"(w >> (4 * j)), "n"(0x000F000F), "n"(0x43004300));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(p[j]) : "r"(t), "r"(0x3F803F80u), "r"(0xC308C308u));
    }
}

// Eight activations (columns 8t..8t+7 of a group) paired as the weights:
// (0, 4), (1, 5) for the first mma step, (2, 6), (3, 7) for the second.
__device__ __forceinline__ void pair_x(const uint4 v, std::uint32_t (&b)[4]) {
    b[0] = __byte_perm(v.x, v.z, 0x5410);
    b[1] = __byte_perm(v.x, v.z, 0x7632);
    b[2] = __byte_perm(v.y, v.w, 0x5410);
    b[3] = __byte_perm(v.y, v.w, 0x7632);
}

// Warps splitting a row tile's K: from K alone, the most (at least two units
// a warp) that split its units evenly, else one. A warp with more than its
// share holds the block's others at the sums: K = 2816's 11 units on 5 warps
// (3, 2, 2, 2, 2) took the 4-token qkv 24.8 µs and gate_up 15.4, one warp
// 23.2 and 14.6 (the LM head the other way, 576 against 607, which 30
// layers of the two outweigh).
inline int tc_warps(int K) {
    const int units = (K / 64 + kTcUnit - 1) / kTcUnit;
    for (int w = std::min(units / 2, kTcMaxWarps); w > 1; --w)
        if (units % w == 0) return w;
    return 1;
}

// The dynamic shared memory of a block of `warps` with rings of S stages and
// T tiles: their rings, then their scale words (two tiles' when there are
// more). The parts of a tile's sums reuse a warp's ring once it is done.
inline int tc_smem_bytes(int warps, int S, int T, int K) {
    const int buffers = T > 1 ? 2 : 1;
    return warps * (S * static_cast<int>(sizeof(TcStage))
                    + buffers * 16 * tc_scale_stride(K / 64, warps) * static_cast<int>(sizeof(std::uint32_t)));
}

// A block: its warps split K by units, each over the block's T row tiles (16 T
// rows), a stage (a tile's unit) at a time through its ring of S stages
// (S - 1 in flight while one is summed). A tile's scale words go to a buffer
// of the warp's: kWholeScales, all of the warp's share with the tile's first
// stage (with one warp the tile's 16 rows' are contiguous, whole lines);
// else each stage's own, 16 bytes a row. Each way wins somewhere: copied a
// stage at a time the LM head's 46 MB of scales cost 91 MB of DRAM and a
// sixth of its time, but a whole tile's before its first stage held back
// the shapes with few blocks an SM (gate_up and o, about 0.65 µs each).
// With more tiles than one, a tile's go to the other of two buffers, while
// the one before is summed: safe while a tile has at least S - 1 stages
// (the launch sees to it).
template <typename Out, int NT, int T, int S, bool kWholeScales>
__global__ void __launch_bounds__(32 * kTcMaxWarps) tc_gemv_kernel(const __nv_bfloat16* __restrict__ x,
                                                                   const std::uint32_t* __restrict__ packed,
                                                                   const __nv_bfloat16* __restrict__ scales,
                                                                   const GemvOut<Out> out, int M, int N, int K) {
    static_assert(S * sizeof(TcStage) >= NT * 4 * 32 * sizeof(float), "a warp's part of a tile's sums fits its ring");
    constexpr int kBuffers = T > 1 ? 2 : 1;
    extern __shared__ __align__(16) unsigned char tc_smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = static_cast<int>(blockDim.x) / 32;
    const int g = lane >> 2, t = lane & 3;
    const int words = K / 8, pairs = K / 64, units = (pairs + kTcUnit - 1) / kTcUnit;
    const int base = units / warps, extra = units % warps;
    const int u0 = warp * base + min(warp, extra), u1 = u0 + base + (warp < extra ? 1 : 0);
    const int items = T * (u1 - u0);
    const int row0 = blockIdx.x * 16 * T;
    const int sstride = tc_scale_stride(pairs, warps);
    TcStage* ring = reinterpret_cast<TcStage*>(tc_smem) + warp * S;
    std::uint32_t* scale_buf = reinterpret_cast<std::uint32_t*>(tc_smem + static_cast<std::size_t>(warps) * S * sizeof(TcStage))
                             + warp * kBuffers * 16 * sstride;
    const auto* scale_words = reinterpret_cast<const std::uint32_t*>(scales);
    // The stages in order: tile by tile, each tile's units. A lane copies 16
    // bytes of rows 4c + lane / 8 (chunk lane % 8); past N or past K, zeros.
    // The next stage to issue is counted along, not divided out of its index.
    const int chunk = lane & 7, wr = lane >> 3;
    int next = 0, next_tile = 0, next_unit = u0;
    auto issue = [&] {
        if (next < items) {
            const int next_row = row0 + 16 * next_tile;
            std::uint32_t* tile_scales = scale_buf + (next_tile % kBuffers) * 16 * sstride;
            if constexpr (kWholeScales) {
                // The warp's `wpr` words a row from pair 4 u0: lane l copies
                // the words l, l + 32, ... of them taken row after row.
                if (next_unit == u0) {
                    const int wpr = min(kTcUnit * u1, pairs) - kTcUnit * u0;
                    const int r_step = 32 / wpr, c_step = 32 % wpr;
                    int r = lane / wpr, c = lane % wpr;
                    for (int f = lane; f < 16 * wpr; f += 32) {
                        const bool valid = next_row + r < N;
                        cp_async4(tile_scales + r * sstride + c,
                                  valid ? scale_words + static_cast<long long>(next_row + r) * pairs + kTcUnit * u0 + c
                                        : scale_words,
                                  valid);
                        r += r_step;
                        c += c_step;
                        if (c >= wpr) {
                            c -= wpr;
                            ++r;
                        }
                    }
                }
            } else {
                // The stage's own: rows lane / 4 and lane / 4 + 8, pair lane % 4
                // (a pair past K left alone: no stage sums it).
                const int sr = lane >> 2, sp = lane & 3;
                if (kTcUnit * next_unit + sp < pairs) {
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = 8 * c + sr;
                        const bool valid = next_row + r < N;
                        cp_async4(tile_scales + r * sstride + kTcUnit * (next_unit - u0) + sp,
                                  valid ? scale_words + static_cast<long long>(next_row + r) * pairs + kTcUnit * next_unit + sp
                                        : scale_words,
                                  valid);
                    }
                }
            }
            TcStage& st = ring[next % S];
            const bool in_k = kTcUnit * next_unit + (chunk >> 1) < pairs;
            const std::uint32_t* src = packed + static_cast<long long>(next_row + wr) * words
                                     + 8 * kTcUnit * next_unit + 4 * chunk;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int r = 4 * c + wr;
                const bool valid = in_k && next_row + r < N;
                cp_async16(&st.w[r][4 * (chunk ^ (r & 7))], valid ? src + 4 * c * words : packed, valid);
            }
        }
        ++next;
        if (++next_unit == u1) {
            next_unit = u0;
            ++next_tile;
        }
    };
#pragma unroll
    for (int i = 0; i < S - 1; ++i) {
        issue();
        cp_async_commit();
    }
    // The ldmatrix rows lane l gives: row l % 8 + 8 (l / 8 % 2) of chunk
    // 2u + l / 16, so the four matrices are rows g and g + 8 of each group.
    const int lr = (lane & 7) + 8 * ((lane >> 3) & 1), lh = lane >> 4;
    float acc[T][NT][4];
#pragma unroll
    for (int j = 0; j < T; ++j)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[j][nt][e] = 0.f;
    int i = 0;
#pragma unroll
    for (int j = 0; j < T; ++j) {
        for (int unit = u0; unit < u1; ++unit, ++i) {
            issue();   // stage i + S - 1
            cp_async_commit();
            // The stage's activations, loaded before the wait so they arrive
            // under it (loaded at their mma, each was waited on in turn):
            // token 8 nt + g's columns 8t..8t+7 of each group.
            uint4 xv[kTcUnit][2][NT];
#pragma unroll
            for (int u = 0; u < kTcUnit; ++u)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const int p = kTcUnit * unit + u, m = 8 * nt + g;
                        xv[u][h][nt] = p < pairs && m < M
                                           ? *reinterpret_cast<const uint4*>(x + static_cast<long long>(m) * K + 64 * p
                                                                             + 32 * h + 8 * t)
                                           : make_uint4(0, 0, 0, 0);
                    }
            cp_async_wait<S - 1>();
            __syncwarp();
            const TcStage& st = ring[i % S];
            const std::uint32_t* sc = scale_buf + (j % kBuffers) * 16 * sstride + kTcUnit * (unit - u0);
            // w[u]: rows g and g + 8, word t of each group of pair u (a pair
            // past K reads the stage's zeros, and is not summed).
            unsigned w[kTcUnit][4];
#pragma unroll
            for (int u = 0; u < kTcUnit; ++u) ldsm_x4(w[u], &st.w[lr][4 * ((2 * u + lh) ^ (lr & 7))]);
#pragma unroll
            for (int u = 0; u < kTcUnit; ++u) {
                if (kTcUnit * unit + u >= pairs) break;
                const std::uint32_t s_a = sc[g * sstride + u], s_b = sc[(g + 8) * sstride + u];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    std::uint32_t qa[4], qb[4];
                    unpack8_bf16(w[u][2 * h], qa);
                    unpack8_bf16(w[u][2 * h + 1], qb);
                    const float sa = __uint_as_float(h ? (s_a & 0xffff0000u) : (s_a << 16));
                    const float sb = __uint_as_float(h ? (s_b & 0xffff0000u) : (s_b << 16));
                    const unsigned a0[4] = {qa[0], qb[0], qa[1], qb[1]}, a1[4] = {qa[2], qb[2], qa[3], qb[3]};
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        std::uint32_t b[4];
                        pair_x(xv[u][h][nt], b);
                        float c[4] = {0.f, 0.f, 0.f, 0.f};
                        mma_bf16(c, a0, b[0], b[1]);
                        mma_bf16(c, a1, b[2], b[3]);
                        acc[j][nt][0] = fmaf(sa, c[0], acc[j][nt][0]);
                        acc[j][nt][1] = fmaf(sa, c[1], acc[j][nt][1]);
                        acc[j][nt][2] = fmaf(sb, c[2], acc[j][nt][2]);
                        acc[j][nt][3] = fmaf(sb, c[3], acc[j][nt][3]);
                    }
                }
            }
            __syncwarp();   // (every lane has read the stage before it is refilled)
        }
    }
    // The warps' parts, a tile at a time, added in warp order; a warp's in
    // its own ring (its copies all landed and read: the last stage waited on
    // them, and the groups after it are empty). Fragment element e of lane l
    // is row l / 4 (e < 2) or l / 4 + 8, token 8 nt + 2 (l % 4) + e % 2.
    auto part = [&](int w2) { return reinterpret_cast<float*>(tc_smem + static_cast<std::size_t>(w2) * S * sizeof(TcStage)); };
#pragma unroll
    for (int j = 0; j < T; ++j) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) part(warp)[(4 * nt + e) * 32 + lane] = acc[j][nt][e];
        __syncthreads();
        for (int i = static_cast<int>(threadIdx.x); i < NT * 4 * 32; i += static_cast<int>(blockDim.x)) {
            float v = 0.f;
            for (int w2 = 0; w2 < warps; ++w2) v += part(w2)[i];
            const int l = i & 31, e = (i >> 5) & 3, nt = i >> 7;
            const int n = row0 + 16 * j + (l >> 2) + (e < 2 ? 0 : 8), m = 8 * nt + 2 * (l & 3) + (e & 1);
            if (n >= N || m >= M) continue;
            Out* y;
            long long width, col;
            part_of(out, n, y, width, col);
            store(y, static_cast<long long>(m) * width + col, v);
        }
        __syncthreads();
    }
}

// One token: gemv_kernel (the scalar sums every check is pinned to). More:
// the tensor-core kernel when K is whole pairs of groups (64 columns), else
// gemv_kernel with the fewest accumulators that hold them.
template <typename Out>
void launch_gemv(const __nv_bfloat16* x, const std::uint32_t* packed, const __nv_bfloat16* scales,
                 const GemvOut<Out>& out, int M, int N, int K, cudaStream_t stream) {
    static_assert(kGemvWideTokens == 32, "launch_gemv's widths end at kGemvWideTokens");
    static_assert(kGemvMaxTokens == 16, "the scalar kernel's widths end at kGemvMaxTokens");
    const int warps = tc_warps(K);
    // One or two warps keep three stages in flight, more keep one each (a
    // block within the 48 KB of shared memory a launch has unasked).
    const auto stages = [&](bool deep) { return deep ? 4 : 2; };
    // The tensor cores or not from M, K and alignment alone (with one tile a
    // block, its smallest), so a stacked launch and the per-projection ones
    // take the same path (T, S and the scales' copying change no sum): a K
    // whose block would pass 48 KB, past this model's, takes the scalar
    // kernel.
    if (M >= 2 && K % 64 == 0 && reinterpret_cast<std::uintptr_t>(packed) % 16 == 0
        && reinterpret_cast<std::uintptr_t>(scales) % 4 == 0 && reinterpret_cast<std::uintptr_t>(x) % 16 == 0
        && tc_smem_bytes(warps, stages(warps <= 2), 1, K) <= 48 * 1024) {
        // T, the row tiles a block takes (it does not change a sum): four
        // where there are thousands of blocks regardless (the LM head) and
        // the block fits, else a tile a block, as many blocks as the rows
        // give. With several tiles a block, three stages in flight only where
        // a tile has at least three (its scale buffers' condition).
        bool wide = N >= 16 * 4 * 1024;
        bool deep = warps <= 2 && (!wide || (K / 64 + kTcUnit - 1) / kTcUnit / warps >= 3);
        if (wide && tc_smem_bytes(warps, stages(deep), 4, K) > 48 * 1024) {
            wide = false;
            deep = warps <= 2;
        }
        const int T = wide ? 4 : 1, S = stages(deep);
        const dim3 tc_grid(static_cast<unsigned>((N + 16 * T - 1) / (16 * T))), tc_block(32 * warps);
        auto launch = [&](auto kernel) {
            kernel<<<tc_grid, tc_block, tc_smem_bytes(warps, S, T, K), stream>>>(x, packed, scales, out, M, N, K);
        };
        // Whole tiles' scales where they won (measured, 4 tokens): the LM
        // head 603 → 576 µs, qkv 22.9 → 22.2; a stage's own elsewhere.
        const bool whole = N >= 8192;
        auto pick = [&](auto nt) {
            constexpr int NT = decltype(nt)::value;
            if (wide) deep ? launch(tc_gemv_kernel<Out, NT, 4, 4, true>) : launch(tc_gemv_kernel<Out, NT, 4, 2, true>);
            else if (whole) deep ? launch(tc_gemv_kernel<Out, NT, 1, 4, true>) : launch(tc_gemv_kernel<Out, NT, 1, 2, true>);
            else deep ? launch(tc_gemv_kernel<Out, NT, 1, 4, false>) : launch(tc_gemv_kernel<Out, NT, 1, 2, false>);
        };
        // (a token's sums are the same whatever NT: each 8-token group is
        // summed on its own, in the same order)
        if (M <= 8) pick(std::integral_constant<int, 1>{});
        else if (M <= 16) pick(std::integral_constant<int, 2>{});
        else if (M <= 24) pick(std::integral_constant<int, 3>{});
        else pick(std::integral_constant<int, 4>{});
        return;
    }
    // The scalar kernel holds at most kGemvMaxTokens tokens' sums: more in
    // slices of that many, each slice's rows of every part offset (a slice's
    // x and outputs keep the alignment the whole had, so every slice takes
    // this kernel too).
    if (M > kGemvMaxTokens) {
        for (int m0 = 0; m0 < M; m0 += static_cast<int>(kGemvMaxTokens)) {
            GemvOut<Out> slice = out;
            for (int p = 0; p < out.parts; ++p)
                slice.y[p] += static_cast<long long>(m0) * (out.start[p + 1] - out.start[p]);
            launch_gemv(x + static_cast<long long>(m0) * K, packed, scales, slice,
                        std::min(static_cast<int>(kGemvMaxTokens), M - m0), N, K, stream);
        }
        return;
    }
    const dim3 grid(static_cast<unsigned>((N + kWarps - 1) / kWarps)), block(32 * kWarps);
    if (M <= 1) gemv_kernel<Out, 1><<<grid, block, 0, stream>>>(x, packed, scales, out, M, N, K);
    else if (M <= 2) gemv_kernel<Out, 2><<<grid, block, 0, stream>>>(x, packed, scales, out, M, N, K);
    else if (M <= 4) gemv_kernel<Out, 4><<<grid, block, 0, stream>>>(x, packed, scales, out, M, N, K);
    else if (M <= 8) gemv_kernel<Out, 8><<<grid, block, 0, stream>>>(x, packed, scales, out, M, N, K);
    else gemv_kernel<Out, 16><<<grid, block, 0, stream>>>(x, packed, scales, out, M, N, K);
}

// torch::gelu(gate, "tanh") * up on bf16, its arithmetic step for step: the
// GELU in fp32 as ATen's kernel writes it (x cubed, then 0.5x(1 + tanh(beta
// (x + kappa x^3)))), rounded to bf16, then the bf16 product.
__global__ void gelu_tanh_mul_kernel(const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
                                     __nv_bfloat16* __restrict__ out, long long n) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    constexpr float kBeta = static_cast<float>(1.4142135623730951 * 1.1283791670955126 * 0.5);
    constexpr float kKappa = 0.044715f;
    const float x = __bfloat162float(gate[i]);
    const float x_cube = x * x * x;
    const float inner = kBeta * (x + kKappa * x_cube);
    const float g = __bfloat162float(__float2bfloat16(0.5f * x * (1.f + tanhf(inner))));
    out[i] = __float2bfloat16(g * __bfloat162float(up[i]));
}

// ---- The expert stacks' layout (gemma4_gemv.hpp: to_expert_layout) --------
//
// Each block of 16 rows of a stack (kExpertTileRows; [E, N, words], N a
// multiple of 16, so no block spans two experts) holds its columns in units
// of 256 (kExpertUnitWords packed words, 128 bytes a row; the last unit
// narrower when K is not a multiple of 256), a unit's 16 rows one after
// another, so a tensor-core stage (16 rows, one unit) is one contiguous 2 KB
// read. The scales alike, kExpertUnitScales a row a unit. Rows are counted
// over the whole stack (expert e's row n is e * N + n).
// Word i of row `row`:
__device__ __forceinline__ long long et_word(long long row, int i, int words) {
    const int u = i >> 5;
    return (row & ~15LL) * words + 512 * u + (row & 15) * min(32, words - 32 * u) + (i & 31);
}
// The scale of group s (32 columns) of row `row`, `groups` a row:
__device__ __forceinline__ long long et_scale(long long row, int s, int groups) {
    const int u = s >> 3;
    return (row & ~15LL) * groups + 128 * u + (row & 15) * min(8, groups - 8 * u) + (s & 7);
}
// Scale word j (groups 2j and 2j + 1, the scales read as 32-bit words,
// `scale_words` a row): K a multiple of 64, so no unit splits a word.
__device__ __forceinline__ long long et_scale_word(long long row, int j, int scale_words) {
    const int u = j >> 2;
    return (row & ~15LL) * scale_words + 64 * u + (row & 15) * min(4, scale_words - 4 * u) + (j & 3);
}

// One (token, slot) pair per blockIdx.y: rows of that pair's expert against
// that pair's input row. `x_div` maps a pair to its input row (top_k for the
// gate/up input shared by a token's slots, 1 for the per-pair down input).
// With `route_weights`, the fp32 output is scaled by the pair's weight.
// One warp's sum for one row (`row` of the stack) against one input row: a
// lane's words in order, then the warp's shuffle tree (every lane holds the
// result). Every few-token CUDA-core expert kernel sums through this, so
// they agree.
__device__ __forceinline__ float expert_row_sum(const std::uint32_t* __restrict__ packed,
                                                const __nv_bfloat16* __restrict__ scales, long long row,
                                                const __nv_bfloat16* __restrict__ xrow, int words, int lane) {
    float acc = 0.f;
    for (int i0 = lane; i0 < words; i0 += 32 * kAhead) {
        std::uint32_t w[kAhead];
        float s[kAhead];
        uint4 xv[kAhead];
#pragma unroll
        for (int u = 0; u < kAhead; ++u) {
            const int i = i0 + 32 * u;
            w[u] = i < words ? packed[et_word(row, i, words)] : 0u;
            s[u] = i < words ? __bfloat162float(scales[et_scale(row, i >> 2, words / 4)]) : 0.f;
            xv[u] = i < words ? *reinterpret_cast<const uint4*>(xrow + 8 * i) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int u = 0; u < kAhead; ++u) {
            if (i0 + 32 * u >= words) break;
            acc += s[u] * dot8(w[u], xv[u]);
        }
    }
    return warp_sum(acc);
}

// A pair whose expert id lies outside [0, E) is no expert's: zero (its slot
// adds nothing), as in every few-token path and the reference path of
// routed_experts; the grouped prompt path takes ids in range only.
__global__ void expert_gemv_kernel(const __nv_bfloat16* __restrict__ x, int x_div, const std::int64_t* __restrict__ experts,
                                   int E, const std::uint32_t* __restrict__ packed, const __nv_bfloat16* __restrict__ scales,
                                   int N, int K, __nv_bfloat16* __restrict__ y_bf16, float* __restrict__ y_f32,
                                   const float* __restrict__ route_weights) {
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * kWarps + (threadIdx.x >> 5);
    const int pair = blockIdx.y;
    if (n >= N) return;
    const long long e = experts[pair];
    const int words = K / 8;
    if (e < 0 || e >= E) {   // (the whole block: one pair)
        if (lane == 0) {
            if (y_f32) y_f32[static_cast<long long>(pair) * N + n] = 0.f;
            else y_bf16[static_cast<long long>(pair) * N + n] = __float2bfloat16(0.f);
        }
        return;
    }
    const float acc = expert_row_sum(packed, scales, e * N + n, x + static_cast<long long>(pair / x_div) * K, words, lane);
    if (lane == 0) {
        if (y_f32) y_f32[static_cast<long long>(pair) * N + n] = __fmul_rn(acc, route_weights[pair]);
        else y_bf16[static_cast<long long>(pair) * N + n] = __float2bfloat16(acc);
    }
}

// GELU-tanh(gate) * up of bf16 gate and up (the reference's bf16 matmul
// outputs), the activation rounded to bf16 before the product: one function
// for every kernel that applies it, so they agree bit for bit.
__device__ __forceinline__ __nv_bfloat16 geglu(__nv_bfloat16 gate, __nv_bfloat16 up) {
    const float g = __bfloat162float(gate);
    const float u = __bfloat162float(up);
    const float c = 0.7978845608028654f * (g + 0.044715f * g * g * g);
    const float act = __bfloat162float(__float2bfloat16(0.5f * g * (1.f + tanhf(c))));
    return __float2bfloat16(act * u);
}

// h[p, i] = GELU-tanh(gate[p, i]) * up[p, i].
__global__ void geglu_kernel(const __nv_bfloat16* __restrict__ gate_up, __nv_bfloat16* __restrict__ h, int pairs, int I) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(pairs) * I) return;
    const long long p = idx / I, i = idx % I;
    h[idx] = geglu(gate_up[p * 2 * I + i], gate_up[p * 2 * I + I + i]);
}

// The few-token experts in two launches with the per-pair kernels' warps
// regrouped, not reduced (a version with a warp a row over every slot was 8x
// fewer warps and slower): gate/up rows with their GeGLU, then down rows with
// the slots' weighted sum, the parts meeting in shared memory.
constexpr int kExpertMaxTopK = 8;

// The two kernels read a row's scales as 32-bit words (two bf16 each), a
// word a lane, and pass each to the lanes that use it by shuffle: a 2-byte
// load a weight word asked for every scale sector two or three times. Word
// i of a lane (i = lane + 32 k) uses scale i / 4, in word 4 k + lane / 8
// (never across a multiple of 32: the register is the same for the whole
// warp), its high half when lane & 4. The same scale values: bit for bit.
constexpr int kScaleRegs = 2;   // scale words a lane holds: K <= 32 * 64 * 2
// The largest word index a lane reaches at K = 4096 (the experts' cap) still
// selects a register it holds.
static_assert((4 * ((4096 / 8 + 31) / 32 - 1)) >> 5 < kScaleRegs, "scale registers must cover K = 4096");
__device__ __forceinline__ float scale_of_word(const std::uint32_t (&sc)[kScaleRegs], int k, int lane) {
    const int m = 4 * k + (lane >> 3);
    std::uint32_t src = sc[0];
#pragma unroll
    for (int c = 1; c < kScaleRegs; ++c)
        if ((4 * k) >> 5 == c) src = sc[c];
    const std::uint32_t v = __shfl_sync(0xffffffffu, src, m & 31);
    return __uint_as_float((lane & 4) ? (v & 0xffff0000u) : (v << 16));
}

__device__ __forceinline__ void load_scale_words(const std::uint32_t* __restrict__ scales32, long long row, int scale_words,
                                                 int lane, std::uint32_t (&sc)[kScaleRegs]) {
#pragma unroll
    for (int c = 0; c < kScaleRegs; ++c) {
        const int j = lane + 32 * c;
        sc[c] = j < scale_words ? scales32[et_scale_word(row, j, scale_words)] : 0u;
    }
}

// expert_row_sum with the scales by shuffle: the same words in the same order
// a lane, the same shuffle tree. Every lane of the warp calls it (shuffles).
__device__ __forceinline__ float expert_row_sum_words(const std::uint32_t* __restrict__ packed,
                                                      const std::uint32_t* __restrict__ scales32, long long row,
                                                      const __nv_bfloat16* __restrict__ xrow, int words, int lane) {
    std::uint32_t sc[kScaleRegs];
    load_scale_words(scales32, row, words / 8, lane, sc);
    float acc = 0.f;
    for (int b0 = 0; b0 < words; b0 += 32 * kAhead) {   // the same for every lane
        std::uint32_t w[kAhead];
        float s[kAhead];
        uint4 xv[kAhead];
#pragma unroll
        for (int u = 0; u < kAhead; ++u) {
            const int k = b0 / 32 + u, i = lane + 32 * k;
            s[u] = scale_of_word(sc, k, lane);
            w[u] = i < words ? packed[et_word(row, i, words)] : 0u;
            xv[u] = i < words ? *reinterpret_cast<const uint4*>(xrow + 8 * i) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int u = 0; u < kAhead; ++u) {
            if (lane + b0 + 32 * u >= words) break;
            acc += s[u] * dot8(w[u], xv[u]);
        }
    }
    return warp_sum(acc);
}

// Gate and up rows of two intermediate indices a block (warps: gate i, up i,
// gate i+1, up i+1), each rounded to bf16, then their GeGLU: h[pair, i].
// Pairs are blockIdx.x, the fastest: the blocks of every pair for the same
// rows run together, so an expert two tokens share is read from DRAM once
// and from L2 again.
// `live` (may be null): tokens from first + live[0] on pad a captured step and
// are skipped (their h left as it is: only their own rows read it).
__global__ void __launch_bounds__(128) expert_gate_up_geglu_kernel(const __nv_bfloat16* __restrict__ x, int top_k,
                                                                   const std::int64_t* __restrict__ experts, int E,
                                                                   const std::uint32_t* __restrict__ packed,
                                                                   const __nv_bfloat16* __restrict__ scales,
                                                                   int I, int K, __nv_bfloat16* __restrict__ h,
                                                                   const int* __restrict__ live, int first) {
    __shared__ __nv_bfloat16 rows[4];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int i = blockIdx.y * 2 + (warp >> 1);
    const int pair = blockIdx.x;
    if (live && first + pair / top_k >= *live) return;   // (the whole block)
    const long long e = experts[pair];
    if (i < I) {   // (the whole warp: the scales pass by shuffle)
        float acc = 0.f;   // (no expert's pair: zero, as expert_gemv_kernel)
        if (e >= 0 && e < E) {
            const long long row = e * 2 * I + ((warp & 1) ? I + i : i);
            acc = expert_row_sum_words(packed, reinterpret_cast<const std::uint32_t*>(scales), row,
                                       x + static_cast<long long>(pair / top_k) * K, K / 8, lane);
        }
        if (lane == 0) rows[warp] = __float2bfloat16(acc);
    }
    __syncthreads();
    const int ii = blockIdx.y * 2 + static_cast<int>(threadIdx.x);
    if (threadIdx.x < 2 && ii < I)
        h[static_cast<long long>(pair) * I + ii] = geglu(rows[2 * threadIdx.x], rows[2 * threadIdx.x + 1]);
}

// Output rows [n0, n0 + kDownRows) of token t: warp j takes slot j, its
// expert's down rows against that slot's h, times the slot's weight (each
// product rounded as the per-pair kernel stores it); the slots add in order.
// The warp holds h in registers for all its rows and loads every row's
// weights before summing any: a block a row re-read the slot's expert and h
// for three weight words a lane. Each row sums as expert_row_sum does (a
// lane's words in order, the warp's shuffle tree).
constexpr int kDownRows = 4;
constexpr int kDownMaxWords = 4;   // weight words a lane a row: an intermediate of at most 1024

// `live` as for expert_gate_up_geglu_kernel: a padding token's output rows are zero.
__global__ void __launch_bounds__(32 * kExpertMaxTopK) expert_down_slots_kernel(
    const __nv_bfloat16* __restrict__ h, int top_k, const std::int64_t* __restrict__ experts,
    const float* __restrict__ weights, int E, const std::uint32_t* __restrict__ packed,
    const __nv_bfloat16* __restrict__ scales, int H, int K, __nv_bfloat16* __restrict__ out, const int* __restrict__ live,
    int first) {
    __shared__ float part[kExpertMaxTopK][kDownRows];
    const int lane = threadIdx.x & 31, j = threadIdx.x >> 5;
    // (tokens fastest: an expert two tokens share is read from DRAM once)
    const int n0 = blockIdx.y * kDownRows, t = blockIdx.x;
    const int words = K / 8;
    if (live && first + t >= *live) {   // (the whole block)
        const int r = static_cast<int>(threadIdx.x);
        if (r < kDownRows && n0 + r < H) out[static_cast<long long>(t) * H + n0 + r] = __float2bfloat16(0.f);
        return;
    }
    const long long e = j < top_k ? experts[static_cast<long long>(t) * top_k + j] : -1;
    if (j < top_k && (e < 0 || e >= E)) {   // (no expert's pair: zero, as expert_gemv_kernel)
        if (lane < kDownRows) part[j][lane] = 0.f;
    } else if (j < top_k) {   // (the whole warp: the scales pass by shuffle)
        const long long pair = static_cast<long long>(t) * top_k + j;
        const long long row0 = e * H + n0;
        const __nv_bfloat16* hrow = h + pair * K;
        uint4 xv[kDownMaxWords];
#pragma unroll
        for (int u = 0; u < kDownMaxWords; ++u) {
            const int i = lane + 32 * u;
            xv[u] = i < words ? *reinterpret_cast<const uint4*>(hrow + 8 * i) : make_uint4(0, 0, 0, 0);
        }
        std::uint32_t w[kDownRows][kDownMaxWords];
        std::uint32_t sc[kDownRows][kScaleRegs];
#pragma unroll
        for (int r = 0; r < kDownRows; ++r) {
            if (n0 + r < H) {
                load_scale_words(reinterpret_cast<const std::uint32_t*>(scales), row0 + r, words / 8, lane, sc[r]);
            } else {
#pragma unroll
                for (int c = 0; c < kScaleRegs; ++c) sc[r][c] = 0u;
            }
#pragma unroll
            for (int u = 0; u < kDownMaxWords; ++u) {
                const int i = lane + 32 * u;
                const bool in = n0 + r < H && i < words;
                w[r][u] = in ? packed[et_word(row0 + r, i, words)] : 0u;
            }
        }
        float s[kDownRows][kDownMaxWords];
#pragma unroll
        for (int r = 0; r < kDownRows; ++r)
#pragma unroll
            for (int u = 0; u < kDownMaxWords; ++u) s[r][u] = scale_of_word(sc[r], u, lane);
        const float wt = weights[pair];
#pragma unroll
        for (int r = 0; r < kDownRows; ++r) {
            float acc = 0.f;
#pragma unroll
            for (int u = 0; u < kDownMaxWords; ++u) {
                if (lane + 32 * u >= words) break;
                acc += s[r][u] * dot8(w[r][u], xv[u]);
            }
            acc = warp_sum(acc);
            if (lane == 0) part[j][r] = __fmul_rn(acc, wt);
        }
    }
    __syncthreads();
    const int r = static_cast<int>(threadIdx.x);
    if (r >= kDownRows || n0 + r >= H) return;
    float s = 0.f;
    for (int k = 0; k < top_k; ++k) s += part[k][r];
    out[static_cast<long long>(t) * H + n0 + r] = __float2bfloat16(s);
}

// out[t, c] = sum over the token's slots of the scaled expert outputs.
__global__ void slot_sum_kernel(const float* __restrict__ parts, __nv_bfloat16* __restrict__ out, int M, int top_k, int H) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(M) * H) return;
    const long long t = idx / H, c = idx % H;
    float s = 0.f;
    for (int j = 0; j < top_k; ++j) s += parts[(t * top_k + j) * H + c];
    out[idx] = __float2bfloat16(s);
}

// ---- The few-token experts by expert: each routed expert read once a step --
//
// The kernels above take a (token, slot) pair at a time: an expert's rows are
// read once for every pair routed to it (from L2 again at best), and each
// block re-reads its pair's whole input row for four weight rows. At 32
// tokens (256 pairs over about 112 distinct experts) that ran at 378 GB/s of
// the distinct experts' bytes, at 16 at 572. The kernels below take the
// pairs by expert, so each routed expert's weights leave DRAM once a step.
// (CUDA-core kernels doing so, bit for bit the pair kernels', ran at 600 GB/s
// at 16 to 32 tokens, as busy computing as reading: the tensor-core ones
// replaced them, 32 tokens 709 → 488 µs.)
constexpr int kRouteMaxPairs = 512;   // routing: pairs a launch (64 tokens of 8)
constexpr int kRouteMaxExperts = 256;
static_assert(kRouteMaxPairs >= kExpertsTcTokens * kExpertMaxTopK, "the routing kernel holds every pair of the most tokens");
static_assert(kExpertUnitWords == 32 && kExpertUnitScales == 8 && kExpertTileRows == 16,
              "et_word and et_scale spell the expert layout out");

// The step's pairs by expert, on the card: for each expert routed to, in
// expert order, its pairs (a captured step's padding tokens, from first +
// live on, left out), in no fixed order: a pair's result does not depend on
// its place among its expert's (expert_tc_kernel). One block of
// kRouteMaxExperts threads, a thread an expert.
// active: [0] the experts routed to, then those experts; starts, counts: each
// one's place in `pairs` and its pairs. done [groups] zeroed (the down
// kernel's row groups' count of finished blocks).
__global__ void __launch_bounds__(kRouteMaxExperts) route_lists_kernel(const std::int64_t* __restrict__ experts, int P,
                                                                        int top_k, int E, const int* __restrict__ live,
                                                                        int first, int* __restrict__ active,
                                                                        int* __restrict__ starts, int* __restrict__ counts,
                                                                        int* __restrict__ pairs, int* __restrict__ done,
                                                                        int groups) {
    __shared__ short pair_expert[kRouteMaxPairs];
    __shared__ int count_of[kRouteMaxExperts], start_of[kRouteMaxExperts], warp_total[kRouteMaxExperts / 32];
    const int e = static_cast<int>(threadIdx.x), lane = e & 31, warp = e >> 5;
    for (int i = e; i < groups; i += kRouteMaxExperts) done[i] = 0;
    const int tokens = P / top_k;
    const long long live_tokens = live ? static_cast<long long>(*live) - first : tokens;
    const int routed = static_cast<int>(max(0LL, min(static_cast<long long>(tokens), live_tokens))) * top_k;
    count_of[e] = 0;
    __syncthreads();
    for (int p = e; p < routed; p += kRouteMaxExperts) {
        const long long x = experts[p];   // (an id outside [0, E) is no expert's: its pair is left out)
        pair_expert[p] = static_cast<short>(x >= 0 && x < E ? x : -1);
        if (pair_expert[p] >= 0) atomicAdd(&count_of[pair_expert[p]], 1);
    }
    __syncthreads();
    // Exclusive scans of the counts (low 16 bits) and of the routed flags
    // (high), together: a warp's by shuffle, then the warps' totals.
    const int c = count_of[e];
    const int v = c | (c > 0 ? 1 << 16 : 0);
    int incl = v;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int o = __shfl_up_sync(0xffffffffu, incl, d);
        if (lane >= d) incl += o;
    }
    if (lane == 31) warp_total[warp] = incl;
    __syncthreads();
    int before = 0;
    for (int w = 0; w < warp; ++w) before += warp_total[w];
    const int excl = before + incl - v;
    if (e == kRouteMaxExperts - 1) active[0] = (before + incl) >> 16;
    start_of[e] = excl & 0xffff;
    count_of[e] = 0;   // (now each expert's fill)
    if (c > 0) {
        const int slot = excl >> 16;
        active[1 + slot] = e;
        starts[slot] = excl & 0xffff;
        counts[slot] = c;
    }
    __syncthreads();
    for (int p = e; p < routed; p += kRouteMaxExperts) {
        const int x = pair_expert[p];
        if (x >= 0) pairs[start_of[x] + atomicAdd(&count_of[x], 1)] = p;
    }
}

// ---- The experts by expert on the tensor cores ---------------------------
//
// tc_gemv_kernel's arithmetic (mma.sync m16n8k16 on the int4 weights
// unpacked to bf16 pairs, a group's two mma steps summed into a zeroed
// fragment, added to the row's fp32 sum times the group's scale) for one
// routed expert a block (blockIdx.x: its place in `active`), against that
// expert's pairs' inputs, 8 a pass (more pass again). The CUDA-core kernels
// above do a weight word's unpacking and products once per pair; here the
// tensor cores do a word's products for 8 pairs. A pair's sums depend on its
// row, its input and K only, never on the batch, its pass or its column in
// the pass (not the CUDA-core kernels' bits: another order of sums).
//
// A warp a row tile of 16, all of K (2,816 for gate/up, 704 for down: 11
// units of the expert layout, 3; too short to split, and so no warp's parts
// are added to another's), with its own ring of stages, a stage the tile's
// unit (one contiguous 2 KB of the layout) and its scale words. Rows split
// across warps change no sum. (One warp a block carrying a block's tiles in
// lockstep, sharing one load of the pairs' inputs, was bound by its
// instructions' latency: 1 token 50.3 → 44.7 µs, 8 236 → 229, 64 583 →
// 569.) Every tile is whole: widths multiples of 64.
//
// Gate/up (kGeglu, two warps): warp 0 the gate rows of 16 intermediate
// indices, warp 1 the up rows of the same 16 (`half` = I apart); warp 1
// hands its sums over in shared memory and warp 0 makes h[pair, i] = GeGLU
// of an (index, pair)'s two, each rounded to bf16 first. Down (kEtDownTiles
// warps, consecutive tiles): parts[pair, row] = the sum times the pair's
// routing weight (rounded as expert_down_slots_kernel rounds it); then the
// last block of a row group to finish (counted in `done`, which
// route_lists_kernel zeroes) adds the group's rows of every token's slots in
// slot order, as slot_sum_kernel does, into out (a captured step's padding
// tokens zero). With no expert routed (every token padding, or its ids no
// expert's) the first block of each group writes its rows. `half`, the up
// rows' offset, is N / 2.
// A stage in use, one in flight: more blocks on an SM (three stages, 1 token
// 44.7 → 42.8 µs, 8 tokens 229 → 224, 32 481 → 474; 2 tokens 79.0 → 80.5
// until the registers were capped; four or five slower still).
// (Down, slower at its few units: three stages, all of a 704-wide K's units
// in flight at once, fewer blocks an SM, the experts' launches together at 2
// tokens 74.8 → 76.3 µs, at 4 129.9 → 132.7; a block's warps taking two row
// groups' tiles in turn, fewer and longer-lived blocks, the down kernel alone
// at 2 tokens 31.5 → 35.4 µs (ncu), the experts at 64 tokens 564 → 602.)
constexpr int kEtStages = 2;
constexpr int kEtDownTiles = 4;    // down: warps (tiles of 16 rows) a block
// Blocks an SM, the registers capped for them (at most 112 and 102 a thread;
// on the 3090 Ti gate/up takes 85, down 92, no spills): uncapped (123 and
// 117), 8 and 4 fit, and 2 tokens' 678 gate/up blocks or 1 token's 352 down
// blocks ran a second wave of a few (2 tokens 80.5 → 74.8 µs).
constexpr int kEtGateUpBlocks = 9, kEtDownBlocks = 5;
constexpr int kEtUnit = kExpertUnitWords / 8;   // pairs of groups (64 columns) a stage: the layout's unit

// A tile's unit (row r's 16-byte chunk c at c ^ (r % 8), so ldmatrix's eight
// rows of a chunk fall in distinct banks) and its scale words (a pair's two
// groups a word). (Half a unit a stage was no faster.)
struct EtStage {
    std::uint32_t w[16][8 * kEtUnit];
    std::uint32_t s[16][kEtUnit];
};

__host__ __device__ constexpr int et_warps(bool geglu) { return geglu ? 2 : kEtDownTiles; }
// (gate/up: and warp 1's sums, a float a lane a fragment element)
__host__ __device__ constexpr int et_smem_bytes(bool geglu) {
    return et_warps(geglu) * kEtStages * static_cast<int>(sizeof(EtStage)) + (geglu ? 4 * 32 * static_cast<int>(sizeof(float)) : 0);
}

// The down rows [row0, row0 + rows) of every token: the slots' parts in slot
// order (read from L2: other blocks wrote them), or zero for padding. A slot
// of no expert (an id outside [0, E): route_lists_kernel left its pair out,
// its part never made) adds zero, as in expert_down_slots_kernel; whether
// each pair is an expert's is read once into `expert_of` (shared memory of
// kRouteMaxPairs bytes the block no longer uses: the stages'). Every thread
// of the block calls it.
__device__ __forceinline__ void et_slot_sums(const float* __restrict__ parts, const std::int64_t* __restrict__ experts,
                                             int E, __nv_bfloat16* __restrict__ out, int M, int top_k, int H, int row0,
                                             int rows, const int* __restrict__ live, int first, bool* expert_of) {
    for (int p = static_cast<int>(threadIdx.x); p < M * top_k; p += static_cast<int>(blockDim.x))
        expert_of[p] = experts[p] >= 0 && experts[p] < E;
    __syncthreads();
    for (int idx = static_cast<int>(threadIdx.x); idx < M * rows; idx += static_cast<int>(blockDim.x)) {
        const long long t = idx / rows, c = row0 + idx % rows;
        float s = 0.f;
        if (!live || first + t < *live)
            for (int j = 0; j < top_k; ++j) {
                const long long pair = t * top_k + j;
                s += expert_of[pair] ? __ldcg(&parts[pair * H + c]) : 0.f;
            }
        out[t * H + c] = __float2bfloat16(s);
    }
}

template <bool kGeglu>
__global__ void __launch_bounds__(32 * et_warps(kGeglu), kGeglu ? kEtGateUpBlocks : kEtDownBlocks) expert_tc_kernel(
    const __nv_bfloat16* __restrict__ x, int x_div, const int* __restrict__ active, const int* __restrict__ starts,
    const int* __restrict__ counts, const int* __restrict__ pairs, const std::uint32_t* __restrict__ packed,
    const __nv_bfloat16* __restrict__ scales, int N, int K, const float* __restrict__ weights,
    __nv_bfloat16* __restrict__ h, float* __restrict__ parts, const std::int64_t* __restrict__ experts, int E, int M,
    int top_k, const int* __restrict__ live, int first, int* __restrict__ done, __nv_bfloat16* __restrict__ out) {
    constexpr int S = kEtStages;
    constexpr int kGroupRows = 16 * kEtDownTiles;   // down: a block's rows
    extern __shared__ __align__(16) unsigned char et_smem[];
    const int a = static_cast<int>(blockIdx.x), routed = active[0];
    if (a >= routed) {   // (the whole block)
        if constexpr (!kGeglu)
            if (routed == 0 && a == 0)
                et_slot_sums(parts, experts, E, out, M, top_k, N, static_cast<int>(blockIdx.y) * kGroupRows, kGroupRows,
                             live, first, reinterpret_cast<bool*>(et_smem));
        return;
    }
    const int half = N / 2;   // (gate/up: the up rows I = N / 2 after the gate rows)
    const int e = active[1 + a], start = starts[a], n = counts[a];
    const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2, t = lane & 3;
    const int words = K / 8, pairs_k = K / 64, units = (pairs_k + kEtUnit - 1) / kEtUnit;
    EtStage* ring = reinterpret_cast<EtStage*>(et_smem) + warp * S;
    // This warp's tile: its first row of the expert, and of the stack.
    const int i0 = static_cast<int>(blockIdx.y) * 16;
    const int tile = kGeglu ? i0 + warp * half : static_cast<int>(blockIdx.y) * kGroupRows + 16 * warp;
    const long long row0 = static_cast<long long>(e) * N + tile;
    const std::uint32_t* scales32 = reinterpret_cast<const std::uint32_t*>(scales);
    constexpr int kRowsPerCopy = 32 / (2 * kEtUnit), kScaleRowsPerCopy = 32 / kEtUnit;
    const int chunk = lane % (2 * kEtUnit), wr = lane / (2 * kEtUnit);
    const int sr = lane / kEtUnit, sp = lane % kEtUnit;
    const int lr = (lane & 7) + 8 * ((lane >> 3) & 1), lh = lane >> 4;
    const std::uint64_t stream_policy = evict_first_policy();

    for (int g0 = 0; g0 < n; g0 += 8) {
        // This lane's pair (token column g of the mma's 8): its input row.
        const __nv_bfloat16* xrow = g0 + g < n ? x + static_cast<long long>(pairs[start + g0 + g] / x_div) * K : nullptr;
        // The tile's units in order (scales with each, 16 bytes a row).
        int next = 0;
        auto issue = [&] {
            if (next < units) {
                EtStage& st = ring[next % S];
                const bool in_k = kEtUnit * next + (chunk >> 1) < pairs_k;
                const int uw = min(kExpertUnitWords, words - kExpertUnitWords * next);   // the unit's words a row
                const int sw = min(kEtUnit, pairs_k - kEtUnit * next);                   // and scale words
                if (sp < sw) {
#pragma unroll
                    for (int c = 0; c < 16 / kScaleRowsPerCopy; ++c) {
                        const int r = kScaleRowsPerCopy * c + sr;
                        cp_async4(&st.s[r][sp], scales32 + et_scale_word(row0 + r, kEtUnit * next + sp, pairs_k), true);
                    }
                }
                // (rows wr, wr + kRowsPerCopy, ... of the tile: uw words apart)
                const std::uint32_t* src = packed + et_word(row0 + wr, kExpertUnitWords * next + 4 * chunk, words);
#pragma unroll
                for (int c = 0; c < 16 / kRowsPerCopy; ++c) {
                    const int r = kRowsPerCopy * c + wr;
                    cp_async16_stream(&st.w[r][4 * (chunk ^ (r & 7))], in_k ? src + kRowsPerCopy * c * uw : packed, in_k,
                                      stream_policy);
                }
            }
            ++next;
        };
        __syncwarp();   // (the pass before has read every stage)
#pragma unroll
        for (int i = 0; i < S - 1; ++i) {
            issue();
            cp_async_commit();
        }
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int unit = 0; unit < units; ++unit) {
            issue();   // stage unit + S - 1
            cp_async_commit();
            // The pair's columns 8t..8t+7 of each group of the stage, loaded
            // before the wait so they arrive under it.
            std::uint32_t b[kEtUnit][2][4];
#pragma unroll
            for (int u = 0; u < kEtUnit; ++u)
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const int p = kEtUnit * unit + u;
                    const uint4 xv = p < pairs_k && xrow ? *reinterpret_cast<const uint4*>(xrow + 64 * p + 32 * hh + 8 * t)
                                                         : make_uint4(0, 0, 0, 0);
                    pair_x(xv, b[u][hh]);
                }
            cp_async_wait<S - 1>();
            __syncwarp();
            const EtStage& st = ring[unit % S];
            unsigned w[kEtUnit][4];
#pragma unroll
            for (int u = 0; u < kEtUnit; ++u) ldsm_x4(w[u], &st.w[lr][4 * ((2 * u + lh) ^ (lr & 7))]);
#pragma unroll
            for (int u = 0; u < kEtUnit; ++u) {
                if (kEtUnit * unit + u >= pairs_k) break;
                const std::uint32_t s_a = st.s[g][u], s_b = st.s[g + 8][u];
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    std::uint32_t qa[4], qb[4];
                    unpack8_bf16(w[u][2 * hh], qa);
                    unpack8_bf16(w[u][2 * hh + 1], qb);
                    const float sa = __uint_as_float(hh ? (s_a & 0xffff0000u) : (s_a << 16));
                    const float sb = __uint_as_float(hh ? (s_b & 0xffff0000u) : (s_b << 16));
                    const unsigned a0[4] = {qa[0], qb[0], qa[1], qb[1]}, a1[4] = {qa[2], qb[2], qa[3], qb[3]};
                    float c[4] = {0.f, 0.f, 0.f, 0.f};
                    mma_bf16(c, a0, b[u][hh][0], b[u][hh][1]);
                    mma_bf16(c, a1, b[u][hh][2], b[u][hh][3]);
                    acc[0] = fmaf(sa, c[0], acc[0]);
                    acc[1] = fmaf(sa, c[1], acc[1]);
                    acc[2] = fmaf(sb, c[2], acc[2]);
                    acc[3] = fmaf(sb, c[3], acc[3]);
                }
            }
            __syncwarp();   // (every lane has read the stage before it is refilled)
        }
        cp_async_wait<0>();   // (no copy of this pass lands in the next one's stages)
        // Fragment element q of lane l: row l / 4 (q < 2) or l / 4 + 8, pair
        // column 2 (l % 4) + q % 2 of the pass.
        if constexpr (kGeglu) {
            float* up = reinterpret_cast<float*>(et_smem + 2 * S * sizeof(EtStage));   // [q][lane]
            if (warp == 1)
#pragma unroll
                for (int q = 0; q < 4; ++q) up[32 * q + lane] = acc[q];
            __syncthreads();
            if (warp == 0)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int r = g + (q < 2 ? 0 : 8), m = 2 * t + (q & 1);
                    if (g0 + m < n)
                        h[static_cast<long long>(pairs[start + g0 + m]) * half + i0 + r] =
                            geglu(__float2bfloat16(acc[q]), __float2bfloat16(up[32 * q + lane]));
                }
            __syncthreads();   // (warp 0 has read them before the next pass writes)
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int r = g + (q < 2 ? 0 : 8), m = 2 * t + (q & 1);
                if (g0 + m >= n) continue;
                const long long pair = pairs[start + g0 + m];
                parts[pair * N + tile + r] = __fmul_rn(acc[q], weights[pair]);
            }
        }
    }
    if constexpr (!kGeglu) {
        // The row group's last block adds its slots (every block's parts
        // made visible before it counts itself done).
        __shared__ int last;
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) last = atomicAdd(&done[blockIdx.y], 1) == routed - 1;
        __syncthreads();
        if (last) {
            __threadfence();
            // (every warp's passes done, their copies waited for: the
            // stages' memory is free)
            et_slot_sums(parts, experts, E, out, M, top_k, N, static_cast<int>(blockIdx.y) * kGroupRows, kGroupRows, live,
                         first, reinterpret_cast<bool*>(et_smem));
        }
    }
}

// ---- Prompt-read experts: one grouped W4A16 GEMM per projection ----------
//
// The (token, slot) pairs are sorted by expert, so each expert's rows are
// contiguous. A block computes a 64-row tile of one expert's rows against a
// 128-row tile of that expert's int4 weights (dequantised into shared memory
// per 32-wide K step, one scale a row), bf16 mma.sync with fp32 accumulation,
// cp.async double-buffered. Blocks find their (expert, row tile) from the
// tile offsets; the grid is the bound sum(ceil(n_e / 64)) <= P / 64 + E.

constexpr int kBM = 64, kBN = 128, kBK = 32, kAStride = kBK + 8;   // padded rows: conflict-free ldmatrix

__device__ __forceinline__ float geglu(float gate, float up) {
    // As geglu_kernel: gate and up rounded to bf16 first, the activation too.
    const float g = __bfloat162float(__float2bfloat16(gate));
    const float u = __bfloat162float(__float2bfloat16(up));
    const float c = 0.7978845608028654f * (g + 0.044715f * g * g * g);
    const float act = __bfloat162float(__float2bfloat16(0.5f * g * (1.f + tanhf(c))));
    return act * u;
}

// Expert offsets and row-tile offsets from the per-expert pair counts.
__global__ void route_offsets_kernel(const std::int64_t* __restrict__ counts, int E, int* __restrict__ offsets,
                                     int* __restrict__ tiles) {
    if (threadIdx.x != 0) return;
    int rows = 0, t = 0;
    for (int e = 0; e < E; ++e) {
        offsets[e] = rows;
        tiles[e] = t;
        const int n = static_cast<int>(counts[e]);
        rows += n;
        t += (n + kBM - 1) / kBM;
    }
    offsets[E] = rows;
    tiles[E] = t;
}

// kGeglu: A = the sorted gate/up inputs [P, K]; B rows interleaved gate j, up
// j, so each thread holds both halves of its outputs; out = GeGLU, bf16
// [P, N/2] in sorted order. Otherwise: A = the sorted GeGLU outputs, out =
// fp32 [P, N] scaled by each pair's routing weight, at the pair's own index.
template <bool kGeglu>
__global__ void __launch_bounds__(128) grouped_gemm_kernel(
    const __nv_bfloat16* __restrict__ a, const std::uint32_t* __restrict__ packed, const __nv_bfloat16* __restrict__ scales,
    const int* __restrict__ offsets, const int* __restrict__ tiles, int E, int N, int K,
    __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32, const std::int64_t* __restrict__ order,
    const float* __restrict__ route_weights) {
    __shared__ __align__(128) __nv_bfloat16 as[2][kBM * kAStride];
    __shared__ __align__(128) std::uint32_t braw[2][kBN * 4];
    __shared__ __align__(128) __nv_bfloat16 bs[kBN * kAStride];

    // This block's expert and row tile (blockIdx.y; the column tiles fastest:
    // a row tile's A, read by every column tile, comes from DRAM once and
    // from L2 after, as does an expert's B for its next row tiles. Row tiles
    // fastest, the gate/up launch of a 2,048-token chunk read 2.65 GB from
    // DRAM for its 254 MB of weights).
    const int tile = blockIdx.y;
    if (tile >= tiles[E]) return;
    int lo = 0, hi = E - 1;
    while (lo < hi) {   // the last e with tiles[e] <= tile
        const int mid = (lo + hi + 1) / 2;
        if (tiles[mid] <= tile) lo = mid;
        else hi = mid - 1;
    }
    const int e = lo;
    const int row0 = offsets[e] + (tile - tiles[e]) * kBM, row_end = offsets[e + 1];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 1, wn = warp & 1;   // 2 x 2 warps of 32 rows x 64 columns

    // B rows of this tile.
    const int n_tile = blockIdx.x;
    const int brow = kGeglu ? (tid & 1 ? N / 2 : 0) + n_tile * (kBN / 2) + tid / 2 : n_tile * kBN + tid;
    const long long bstack = static_cast<long long>(e) * N + brow;   // (its row of the stack, in the expert layout)

    auto load = [&](int stage, int kt) {
        // A: 64 rows x 32 bf16 = 256 chunks of 16 bytes, two a thread.
        for (int c = tid; c < kBM * 4; c += 128) {
            const int r = c >> 2, ch = c & 3;
            const bool valid = row0 + r < row_end;
            const auto* src = a + static_cast<long long>(valid ? row0 + r : row0) * K + kt * kBK + ch * 8;
            cp_async16(&as[stage][r * kAStride + ch * 8], src, valid);
        }
        // B: this thread's row, 4 packed words (never across a unit).
        cp_async16(&braw[stage][tid * 4], packed + et_word(bstack, kt * 4, K / 8), true);
    };

    float acc[2][8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[i][j][k] = 0.f;

    const int KT = K / kBK;
    load(0, 0);
    cp_async_commit();
    for (int kt = 0; kt < KT; ++kt) {
        const int stage = kt & 1;
        if (kt + 1 < KT) {
            load(stage ^ 1, kt + 1);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        {
            // Dequantise this thread's B row: 32 weights, one scale.
            const float s = __bfloat162float(scales[et_scale(bstack, kt, K / 32)]);
            __nv_bfloat162 v[16];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const std::uint32_t q = braw[stage][tid * 4 + w];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    v[w * 4 + j] = __floats2bfloat162_rn(static_cast<float>(static_cast<int>((q >> (8 * j)) & 0xF) - 8) * s,
                                                         static_cast<float>(static_cast<int>((q >> (8 * j + 4)) & 0xF) - 8) * s);
            }
            auto* dst = reinterpret_cast<uint4*>(&bs[tid * kAStride]);
            const auto* srcv = reinterpret_cast<const uint4*>(v);
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[i] = srcv[i];
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kBK; kk += 16) {
            unsigned af[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                ldsm_x4(af[mt], &as[stage][(wm * 32 + mt * 16 + (lane & 15)) * kAStride + kk + (lane >> 4) * 8]);
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                unsigned bf[4];
                ldsm_x4(bf, &bs[(wn * 64 + np * 16 + (lane & 7) + ((lane >> 4) << 3)) * kAStride + kk + ((lane >> 3) & 1) * 8]);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    mma_bf16(acc[mt][2 * np], af[mt], bf[0], bf[1]);
                    mma_bf16(acc[mt][2 * np + 1], af[mt], bf[2], bf[3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = row0 + wm * 32 + mt * 16 + (lane >> 2) + half * 8;
            if (row >= row_end) continue;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const float x = acc[mt][nt][2 * half], y = acc[mt][nt][2 * half + 1];
                const int n = wn * 64 + nt * 8 + (lane & 3) * 2;   // even: (gate, up) of one output when kGeglu
                if constexpr (kGeglu) {
                    const int col = n_tile * (kBN / 2) + n / 2;
                    out_bf16[static_cast<long long>(row) * (N / 2) + col] = __float2bfloat16(geglu(x, y));
                } else {
                    const long long pair = order[row];
                    const float w = route_weights[pair];
                    *reinterpret_cast<float2*>(out_f32 + pair * N + n_tile * kBN + n) = make_float2(x * w, y * w);
                }
            }
        }
    }
}

// ---- The router for few tokens: two launches instead of about ten --------

// (the norm's scale sums as the fused norm kernels do, cuda_block_sum.cuh, so
// it is bit for bit the separate kernel's)
using foxburrow::cuda::block_sum;

// One router logit's sum: a lane's words of the row against the routed
// input, in order, then the warp's shuffle tree. Every word a lane reads
// (11 at the model's 2,816) is loaded before any is used: one at a time,
// each a DRAM round trip after the last, the projection took 9.9 µs a
// layer for 720 KB. Both router kernels sum through this.
constexpr int kRouterAhead = 12;

__device__ __forceinline__ float router_row_sum(const __nv_bfloat16* __restrict__ row, const __nv_bfloat16* __restrict__ r,
                                                int H, int lane) {
    float acc = 0.f;
    for (int c0 = lane * 8; c0 < H; c0 += 256 * kRouterAhead) {
        uint4 wv[kRouterAhead], rv[kRouterAhead];
#pragma unroll
        for (int u = 0; u < kRouterAhead; ++u) {
            const int c = c0 + 256 * u;
            if (c < H) {
                wv[u] = *reinterpret_cast<const uint4*>(row + c);
                rv[u] = *reinterpret_cast<const uint4*>(r + c);
            }
        }
#pragma unroll
        for (int u = 0; u < kRouterAhead; ++u) {
            if (c0 + 256 * u >= H) break;
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv[u]);
            const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv[u]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 a = __bfloat1622float2(w2[j]), b = __bfloat1622float2(r2[j]);
                acc += a.x * b.x + a.y * b.y;
            }
        }
    }
    return warp_sum(acc);
}

// One token's router logits, 8 experts a block: x / rms(x), times
// router_scale, times 1/sqrt(hidden), each step rounded to bf16 as the op
// chain's bf16 tensors are; then the bf16 projection rows, fp32 sums rounded
// to bf16 as the bf16 matmul's output is.
__global__ void __launch_bounds__(256) router_logits_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ scale,
                                                            float inv_sqrt_hidden, const __nv_bfloat16* __restrict__ proj,
                                                            __nv_bfloat16* __restrict__ logits, int H, int E, float eps) {
    extern __shared__ __align__(16) __nv_bfloat16 routed[];   // [H]
    __shared__ float red[8];
    const int t = blockIdx.y;
    const __nv_bfloat16* xr = x + static_cast<long long>(t) * H;
    float ss = 0.f;
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        const float v = __bfloat162float(xr[c]);
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(H) + eps);
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        const float n = __bfloat162float(__float2bfloat16(__bfloat162float(xr[c]) * inv));
        const float s = __bfloat162float(__float2bfloat16(n * __bfloat162float(scale[c])));
        routed[c] = __float2bfloat16(s * inv_sqrt_hidden);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int e = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (e >= E) return;
    const float acc = router_row_sum(proj + static_cast<long long>(e) * H, routed, H, lane);
    if (lane == 0) logits[static_cast<long long>(t) * E + e] = __float2bfloat16(acc);
}

// router_logits_kernel's projection alone, on its input already made
// (attention_tail's r): one warp an expert, 4 a block, so a token's 128
// experts are 32 blocks and no block repeats the norm. Each logit's sum is
// the other kernel's (router_row_sum).
__global__ void __launch_bounds__(128) router_logits_routed_kernel(const __nv_bfloat16* __restrict__ routed,
                                                                   const __nv_bfloat16* __restrict__ proj,
                                                                   __nv_bfloat16* __restrict__ logits, int H, int E) {
    const int lane = threadIdx.x & 31;
    const int e = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int t = blockIdx.y;
    if (e >= E) return;
    const float acc = router_row_sum(proj + static_cast<long long>(e) * H, routed + static_cast<long long>(t) * H, H, lane);
    if (lane == 0) logits[static_cast<long long>(t) * E + e] = __float2bfloat16(acc);
}

// One token's top-k, one warp a token: softmax in fp32 over the bf16 logits,
// the k largest probabilities in descending order (ties to the lower expert),
// renormalised over the k, times each chosen expert's scale. A NaN
// probability (a NaN or all -inf logits) ranks above every number, as in
// torch.topk, so k in-range experts are always chosen and the NaN reaches the
// weights as it would through the op chain.
constexpr int kRouterMaxExperts = 128;
constexpr int kRouterMaxTokens = 65535;   // router_logits_kernel's grid.y

__global__ void router_topk_kernel(const __nv_bfloat16* __restrict__ logits, const __nv_bfloat16* __restrict__ expert_scale,
                                   int E, int k, std::int64_t* __restrict__ top_i, float* __restrict__ top_w) {
    constexpr int J = kRouterMaxExperts / 32;
    const int t = blockIdx.x, lane = threadIdx.x;
    float p[J];
    float m = -INFINITY;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int e = lane + 32 * j;
        p[j] = e < E ? __bfloat162float(logits[static_cast<long long>(t) * E + e]) : -INFINITY;
        m = fmaxf(m, p[j]);
    }
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        p[j] = lane + 32 * j < E ? expf(p[j] - m) : 0.f;
        sum += p[j];
    }
    sum = warp_sum(sum);
    // rank: what the choice compares (NaN above every probability; -1 out of
    // range or taken); p: the probability itself.
    float rank[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const bool in = lane + 32 * j < E;
        p[j] = in ? p[j] / sum : 0.f;
        rank[j] = !in ? -1.f : isnan(p[j]) ? 2.f : p[j];
    }
    float chosen_p = 0.f, chosen_sum = 0.f;
    int chosen_e = 0;
    for (int r = 0; r < k; ++r) {
        // (k <= E: an untaken in-range expert always outranks -1)
        float best = -1.f, best_p = 0.f;
        int best_e = 0;
#pragma unroll
        for (int j = 0; j < J; ++j)
            if (rank[j] > best) { best = rank[j]; best_p = p[j]; best_e = lane + 32 * j; }
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, o);
            const float op = __shfl_xor_sync(0xffffffffu, best_p, o);
            const int oe = __shfl_xor_sync(0xffffffffu, best_e, o);
            if (ob > best || (ob == best && oe < best_e)) { best = ob; best_p = op; best_e = oe; }
        }
        if (best_e % 32 == lane) rank[best_e / 32] = -1.f;   // taken
        if (lane == r) { chosen_p = best_p; chosen_e = best_e; }
        chosen_sum += best_p;
    }
    if (lane < k) {
        top_i[static_cast<long long>(t) * k + lane] = chosen_e;
        top_w[static_cast<long long>(t) * k + lane] = chosen_p / chosen_sum * __bfloat162float(expert_scale[chosen_e]);
    }
}

// Each thread expands one packed int32: its 8 weights, one 16-byte store.
// (q - 8) * scale in fp32, rounded to bf16, as the op chain did.
__global__ void dequantize_kernel(const std::uint32_t* __restrict__ packed, const __nv_bfloat16* __restrict__ scales,
                                  __nv_bfloat16* __restrict__ out, long long words) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const std::uint32_t w = packed[i];
    const float s = __bfloat162float(scales[i / 4]);   // 4 words (32 weights) a scale
    __nv_bfloat162 v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        v[j] = __floats2bfloat162_rn(static_cast<float>(static_cast<int>((w >> (8 * j)) & 0xF) - 8) * s,
                                     static_cast<float>(static_cast<int>((w >> (8 * j + 4)) & 0xF) - 8) * s);
    *reinterpret_cast<uint4*>(out + i * 8) = *reinterpret_cast<const uint4*>(v);
}

// y [M, N] = x [M, K] W^T for a bf16 W (the heretic o_proj matrices; any
// bf16 Linear on the fast path) and few tokens: one warp a row of W, 4 rows
// a block, a lane's words of the row all in flight before any is used
// (kBf16Ahead a pass), each multiplied with the M rows of x (from L1, read
// by every warp); fp32 sums of exact products, a lane's in order then the
// warp's tree, rounded to bf16, a row's the same at any M (gemma4_gemv_bench
// checks it). cuBLAS's GEMM took 40.5 µs for a
// 2,816 x 4,096 matrix and one token in a traced decode step (570 GB/s),
// 35.8 in gemma4_gemv_bench.
constexpr int kBf16Ahead = 8;

template <int M>
__global__ void __launch_bounds__(128) bf16_gemv_kernel(const __nv_bfloat16* __restrict__ x,
                                                        const __nv_bfloat16* __restrict__ w,
                                                        __nv_bfloat16* __restrict__ y, int N, int K) {
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (n >= N) return;
    const __nv_bfloat16* row = w + static_cast<long long>(n) * K;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.f;
    for (int c0 = lane * 8; c0 < K; c0 += 256 * kBf16Ahead) {
        uint4 wv[kBf16Ahead];
#pragma unroll
        for (int u = 0; u < kBf16Ahead; ++u) {
            const int c = c0 + 256 * u;
            if (c < K) wv[u] = __ldcs(reinterpret_cast<const uint4*>(row + c));   // (read once a step: the streaming hint)
        }
#pragma unroll
        for (int u = 0; u < kBf16Ahead; ++u) {
            const int c = c0 + 256 * u;
            if (c >= K) break;
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv[u]);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = *reinterpret_cast<const uint4*>(x + static_cast<long long>(m) * K + c);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    // (spelled out: a product of two bf16 values is exact
                    // in fp32 barring underflow, so fused or not it is the
                    // same; the explicit intrinsics, in one order a row
                    // whatever M, make every width round alike even there)
                    const float2 a = __bfloat1622float2(w2[j]), b = __bfloat1622float2(x2[j]);
                    acc[m] = __fadd_rn(acc[m], __fmaf_rn(a.x, b.x, __fmul_rn(a.y, b.y)));
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float s = warp_sum(acc[m]);
        if (lane == 0) y[static_cast<long long>(m) * N + n] = __float2bfloat16(s);
    }
}

const __nv_bfloat16* bf(const torch::Tensor& t) { return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr<at::BFloat16>()); }
__nv_bfloat16* bf_mut(torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>()); }
const std::uint32_t* u32(const torch::Tensor& t) { return reinterpret_cast<const std::uint32_t*>(t.data_ptr<std::int32_t>()); }

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("gemma4 gemv: ") + what);
}

}  // namespace

torch::Tensor int4_gemv(const torch::Tensor& x, const torch::Tensor& packed, const torch::Tensor& scales, bool fp32_out) {
    require(x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "x must be contiguous bf16 [M, K]");
    const auto M = x.size(0), K = x.size(1), N = packed.size(0);
    require(M >= 1 && M <= kGemvWideTokens, "M out of range");
    require(K % 32 == 0 && packed.scalar_type() == torch::kInt32 && packed.is_contiguous()
            && packed.sizes() == torch::IntArrayRef({N, K / 8}), "packed must be contiguous int32 [N, K/8]");
    require(scales.scalar_type() == torch::kBFloat16 && scales.is_contiguous()
            && scales.sizes() == torch::IntArrayRef({N, K / 32}), "scales must be contiguous bf16 [N, K/32]");
    auto y = torch::empty({M, N}, x.options().dtype(fp32_out ? torch::kFloat32 : torch::kBFloat16));
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    if (fp32_out) {
        const GemvOut<float> out{{y.data_ptr<float>()}, {0, static_cast<int>(N)}, 1};
        launch_gemv(bf(x), u32(packed), bf(scales), out, static_cast<int>(M), static_cast<int>(N),
                    static_cast<int>(K), stream);
    } else {
        const GemvOut<__nv_bfloat16> out{{bf_mut(y)}, {0, static_cast<int>(N)}, 1};
        launch_gemv(bf(x), u32(packed), bf(scales), out, static_cast<int>(M), static_cast<int>(N),
                    static_cast<int>(K), stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

bool bf16_gemv_fits(const torch::Tensor& x, const torch::Tensor& w) {
    return x.dim() == 2 && w.dim() == 2 && x.is_cuda() && w.device() == x.device() && x.scalar_type() == torch::kBFloat16
        && w.scalar_type() == torch::kBFloat16 && w.is_contiguous() && x.size(1) == w.size(1) && x.size(1) % 8 == 0
        && x.size(0) >= 1 && x.size(0) <= kBf16GemvTokens && w.size(0) >= 1 && w.size(0) <= INT_MAX / 2
        && x.size(1) <= INT_MAX / 2 && reinterpret_cast<std::uintptr_t>(w.data_ptr()) % 16 == 0
        && (!x.is_contiguous() || reinterpret_cast<std::uintptr_t>(x.data_ptr()) % 16 == 0);
}

torch::Tensor bf16_gemv(const torch::Tensor& x, const torch::Tensor& w) {
    require(bf16_gemv_fits(x, w), "x must be bf16 [M <= 4, K] and W contiguous bf16 [N, K] on its card, K a multiple of 8");
    const auto xc = x.contiguous();
    const auto M = xc.size(0), K = xc.size(1), N = w.size(0);
    auto y = torch::empty({M, N}, xc.options());
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    const dim3 grid(static_cast<unsigned>((N + 3) / 4));
    const auto launch = [&](auto tokens) {
        constexpr int kM = decltype(tokens)::value;
        bf16_gemv_kernel<kM><<<grid, 128, 0, stream>>>(bf(xc), bf(w), bf_mut(y), static_cast<int>(N), static_cast<int>(K));
    };
    static_assert(kBf16GemvTokens == 4, "a kernel for each token count");
    switch (M) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        default: launch(std::integral_constant<int, 4>{}); break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

std::vector<torch::Tensor> int4_gemv_split(const torch::Tensor& x, const torch::Tensor& packed,
                                           const torch::Tensor& scales, const std::vector<std::int64_t>& sizes) {
    require(x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.is_contiguous() && x.is_cuda(),
            "x must be contiguous bf16 [M, K] on the card");
    const auto M = x.size(0), K = x.size(1), N = packed.size(0);
    require(M >= 1 && M <= kGemvWideTokens, "M out of range");
    require(K % 32 == 0 && packed.scalar_type() == torch::kInt32 && packed.is_contiguous()
            && packed.sizes() == torch::IntArrayRef({N, K / 8}) && packed.device() == x.device(),
            "packed must be contiguous int32 [N, K/8] on x's card");
    require(scales.scalar_type() == torch::kBFloat16 && scales.is_contiguous()
            && scales.sizes() == torch::IntArrayRef({N, K / 32}) && scales.device() == x.device(),
            "scales must be contiguous bf16 [N, K/32] on x's card");
    require(!sizes.empty() && sizes.size() <= kGemvMaxParts, "one to three parts");
    std::int64_t total = 0;
    for (const auto s : sizes) {
        require(s >= 1, "every part has rows");
        total += s;
    }
    require(total == N && N <= std::numeric_limits<int>::max(), "the parts must cover the rows exactly");
    std::vector<torch::Tensor> parts;
    GemvOut<__nv_bfloat16> out{};
    out.parts = static_cast<int>(sizes.size());
    std::int64_t start = 0;
    for (std::size_t p = 0; p < sizes.size(); ++p) {
        parts.push_back(torch::empty({M, sizes[p]}, x.options()));
        out.y[p] = bf_mut(parts.back());
        out.start[p] = static_cast<int>(start);
        start += sizes[p];
    }
    for (std::size_t p = sizes.size(); p <= kGemvMaxParts; ++p) out.start[p] = static_cast<int>(N);
    const c10::cuda::CUDAGuard guard(x.device());
    launch_gemv(bf(x), u32(packed), bf(scales), out, static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return parts;
}

torch::Tensor gelu_tanh_mul(const torch::Tensor& gate, const torch::Tensor& up) {
    require(gate.scalar_type() == torch::kBFloat16 && up.scalar_type() == torch::kBFloat16 && gate.is_cuda()
            && gate.sizes() == up.sizes() && up.device() == gate.device(),
            "gate and up must be bf16 of one shape on one card");
    const auto g = gate.contiguous(), u = up.contiguous();
    auto out = torch::empty_like(g);
    const auto n = g.numel();
    if (n == 0) return out;
    const c10::cuda::CUDAGuard guard(gate.device());
    gelu_tanh_mul_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        bf(g), bf(u), bf_mut(out), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// The shapes both few-token expert paths take, checked.
struct ExpertShape {
    std::int64_t M, H, top_k, I2, I;
};
static ExpertShape check_experts(const torch::Tensor& x, const torch::Tensor& experts, const torch::Tensor& weights,
                                 const torch::Tensor& gate_up_packed, const torch::Tensor& gate_up_scales,
                                 const torch::Tensor& down_packed, const torch::Tensor& down_scales) {
    require(x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "x must be contiguous bf16 [M, hidden]");
    const auto M = x.size(0), H = x.size(1);
    require(experts.dim() == 2 && experts.size(0) == M && experts.scalar_type() == torch::kInt64 && experts.is_contiguous(),
            "experts must be contiguous int64 [M, top_k]");
    const auto top_k = experts.size(1);
    require(weights.sizes() == experts.sizes() && weights.scalar_type() == torch::kFloat32 && weights.is_contiguous(),
            "weights must be contiguous fp32 [M, top_k]");
    const auto E = gate_up_packed.size(0), I2 = gate_up_packed.size(1), I = I2 / 2;
    require(gate_up_packed.sizes() == torch::IntArrayRef({E, I2, H / 8}) && gate_up_packed.is_contiguous()
            && gate_up_scales.sizes() == torch::IntArrayRef({E, I2, H / 32}) && gate_up_scales.is_contiguous()
            && down_packed.sizes() == torch::IntArrayRef({E, H, I / 8}) && down_packed.is_contiguous()
            && down_scales.sizes() == torch::IntArrayRef({E, H, I / 32}) && down_scales.is_contiguous(),
            "expert stacks have unexpected shapes");
    require(H % 64 == 0 && I % 64 == 0 && H >= 64 && I >= 64,
            "expert widths must be multiples of 64 (the expert layout's blocks of 16 rows, whole scale words)");
    return {M, H, top_k, I2, I};
}

// (Only the places within each block of 16 rows move: [B, blocks, 16, W]
// with W split at the last whole unit.)
static torch::Tensor expert_layout(const torch::Tensor& t, bool to_layout) {
    require(t.dim() >= 2 && (t.scalar_type() == torch::kInt32 || t.scalar_type() == torch::kBFloat16),
            "an expert stack is int32 packed words or bf16 scales, [..., rows, width]");
    const auto N = t.size(-2), W = t.size(-1);
    const std::int64_t unit = t.scalar_type() == torch::kInt32 ? kExpertUnitWords : kExpertUnitScales;
    require(N % kExpertTileRows == 0, "an expert stack's rows must be a multiple of 16");
    const auto blocks = N / kExpertTileRows, full = W / unit * unit, tail = W - full;
    const auto v = t.contiguous().reshape({-1, blocks, kExpertTileRows * W});
    const auto B = v.size(0);
    std::vector<torch::Tensor> parts;
    if (to_layout) {
        const auto rows = v.reshape({B, blocks, kExpertTileRows, W});
        parts.push_back(rows.narrow(3, 0, full).reshape({B, blocks, kExpertTileRows, full / unit, unit})
                            .permute({0, 1, 3, 2, 4}).reshape({B, blocks, kExpertTileRows * full}));
        if (tail > 0) parts.push_back(rows.narrow(3, full, tail).reshape({B, blocks, kExpertTileRows * tail}));
        return torch::cat(parts, 2).reshape(t.sizes());
    }
    parts.push_back(v.narrow(2, 0, kExpertTileRows * full).reshape({B, blocks, full / unit, kExpertTileRows, unit})
                        .permute({0, 1, 3, 2, 4}).reshape({B, blocks, kExpertTileRows, full}));
    if (tail > 0) parts.push_back(v.narrow(2, kExpertTileRows * full, kExpertTileRows * tail).reshape({B, blocks, kExpertTileRows, tail}));
    return torch::cat(parts, 3).reshape(t.sizes());
}

torch::Tensor to_expert_layout(const torch::Tensor& rows) { return expert_layout(rows, true); }
torch::Tensor from_expert_layout(const torch::Tensor& stack) { return expert_layout(stack, false); }

torch::Tensor int4_experts(const torch::Tensor& x, const torch::Tensor& experts, const torch::Tensor& weights,
                           const torch::Tensor& gate_up_packed, const torch::Tensor& gate_up_scales,
                           const torch::Tensor& down_packed, const torch::Tensor& down_scales,
                           const torch::Tensor& live, std::int64_t first) {
    const auto shape = check_experts(x, experts, weights, gate_up_packed, gate_up_scales, down_packed, down_scales);
    require(!live.defined() || (live.scalar_type() == torch::kInt32 && live.numel() == 1 && live.device() == x.device()),
            "live must be one int32 on x's card");
    const int* live_ptr = live.defined() ? live.data_ptr<int>() : nullptr;
    const auto M = shape.M, H = shape.H, top_k = shape.top_k, I = shape.I;
    require(top_k >= 1 && top_k <= kExpertMaxTopK, "top_k out of range");
    require(I / 8 <= 32 * kDownMaxWords, "expert intermediate wider than the down kernel holds");
    // Scales read a 32-bit word (two of them) a lane: whole words a row, at
    // most kScaleRegs a lane.
    require(H % 64 == 0 && I % 64 == 0 && H / 64 <= 32 * kScaleRegs && I / 64 <= 32 * kScaleRegs,
            "expert widths must be multiples of 64 (scale words), at most 4096");
    require(reinterpret_cast<std::uintptr_t>(gate_up_scales.data_ptr()) % 4 == 0
                && reinterpret_cast<std::uintptr_t>(down_scales.data_ptr()) % 4 == 0,
            "expert scales must start 4-byte aligned (they are read as 32-bit words)");
    const auto pairs = M * top_k;
    auto out = torch::empty({M, H}, x.options());
    if (M == 0) return out;
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    auto h = torch::empty({pairs, I}, x.options());
    const auto E = static_cast<int>(gate_up_packed.size(0));
    expert_gate_up_geglu_kernel<<<dim3(static_cast<unsigned>(pairs), static_cast<unsigned>((I + 1) / 2)), 128, 0, stream>>>(
        bf(x), static_cast<int>(top_k), experts.data_ptr<std::int64_t>(), E, u32(gate_up_packed), bf(gate_up_scales),
        static_cast<int>(I), static_cast<int>(H), bf_mut(h), live_ptr, static_cast<int>(first));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    expert_down_slots_kernel<<<dim3(static_cast<unsigned>(M), static_cast<unsigned>((H + kDownRows - 1) / kDownRows)),
                               32 * kExpertMaxTopK, 0, stream>>>(
        bf(h), static_cast<int>(top_k), experts.data_ptr<std::int64_t>(), weights.data_ptr<float>(), E, u32(down_packed),
        bf(down_scales), static_cast<int>(H), static_cast<int>(I), bf_mut(out), live_ptr, static_cast<int>(first));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}


torch::Tensor int4_experts_tc(const torch::Tensor& x, const torch::Tensor& experts, const torch::Tensor& weights,
                              const torch::Tensor& gate_up_packed, const torch::Tensor& gate_up_scales,
                              const torch::Tensor& down_packed, const torch::Tensor& down_scales, const torch::Tensor& live,
                              std::int64_t first) {
    const auto shape = check_experts(x, experts, weights, gate_up_packed, gate_up_scales, down_packed, down_scales);
    require(!live.defined() || (live.scalar_type() == torch::kInt32 && live.numel() == 1 && live.device() == x.device()),
            "live must be one int32 on x's card");
    const int* live_ptr = live.defined() ? live.data_ptr<int>() : nullptr;
    const auto M = shape.M, H = shape.H, top_k = shape.top_k, I = shape.I, E = gate_up_packed.size(0);
    // (beside the dynamic part, down's static flag `last`, an int; the slot
    // sums' flags in the dynamic part, once the stages are done with it)
    static_assert(et_smem_bytes(true) <= 48 * 1024 && et_smem_bytes(false) + static_cast<int>(sizeof(int)) <= 48 * 1024,
                  "a block within the shared memory a launch has unasked");
    static_assert(et_smem_bytes(false) >= kRouteMaxPairs, "the slot sums' flags fit down's stages");
    static_assert(16 * kEtDownTiles == 64, "down's row groups whole at widths multiples of 64");
    require(top_k >= 1 && top_k <= kExpertMaxTopK, "top_k out of range");
    require(reinterpret_cast<std::uintptr_t>(gate_up_packed.data_ptr()) % 16 == 0
                && reinterpret_cast<std::uintptr_t>(down_packed.data_ptr()) % 16 == 0
                && reinterpret_cast<std::uintptr_t>(gate_up_scales.data_ptr()) % 4 == 0
                && reinterpret_cast<std::uintptr_t>(down_scales.data_ptr()) % 4 == 0
                && reinterpret_cast<std::uintptr_t>(x.data_ptr()) % 16 == 0,
            "expert weights and x must start 16-byte aligned, scales 4-byte aligned");
    require(E >= 1 && E <= kRouteMaxExperts && M * top_k <= kRouteMaxPairs,
            "more experts or (token, slot) pairs than the routing kernel holds");
    require(first >= 0 && first <= INT_MAX, "first out of range");
    const auto P = M * top_k;
    auto out = torch::empty({M, H}, x.options());
    if (M == 0) return out;
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    // (active [1 + E], starts [E], counts [E], pairs [P], done [groups]: one
    // allocation)
    const auto groups = H / (16 * kEtDownTiles);
    auto lists = torch::empty({1 + 3 * E + P + groups}, x.options().dtype(torch::kInt32));
    int* active = lists.data_ptr<int>();
    int* starts = active + 1 + E;
    int* counts = starts + E;
    int* pairs = counts + E;
    int* done = pairs + P;
    route_lists_kernel<<<1, kRouteMaxExperts, 0, stream>>>(experts.data_ptr<std::int64_t>(), static_cast<int>(P),
                                                            static_cast<int>(top_k), static_cast<int>(E), live_ptr,
                                                            static_cast<int>(first), active, starts, counts, pairs, done,
                                                            static_cast<int>(groups));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    // (a block for every expert that may be routed to: the rest return at once)
    const auto routed = static_cast<unsigned>(std::min(E, P));
    auto h = torch::empty({P, I}, x.options());
    expert_tc_kernel<true><<<dim3(routed, static_cast<unsigned>(I / 16)), 32 * et_warps(true),
                             static_cast<std::size_t>(et_smem_bytes(true)), stream>>>(
        bf(x), static_cast<int>(top_k), active, starts, counts, pairs, u32(gate_up_packed), bf(gate_up_scales),
        static_cast<int>(2 * I), static_cast<int>(H), nullptr, bf_mut(h), nullptr, nullptr, 0, 0, 0, nullptr, 0, nullptr,
        nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto parts = torch::empty({P, H}, x.options().dtype(torch::kFloat32));
    expert_tc_kernel<false><<<dim3(routed, static_cast<unsigned>(groups)), 32 * et_warps(false),
                              static_cast<std::size_t>(et_smem_bytes(false)), stream>>>(
        bf(h), 1, active, starts, counts, pairs, u32(down_packed), bf(down_scales), static_cast<int>(H), static_cast<int>(I),
        weights.data_ptr<float>(), nullptr, parts.data_ptr<float>(), experts.data_ptr<std::int64_t>(), static_cast<int>(E),
        static_cast<int>(M), static_cast<int>(top_k), live_ptr, static_cast<int>(first), done, bf_mut(out));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor int4_experts_per_pair(const torch::Tensor& x, const torch::Tensor& experts, const torch::Tensor& weights,
                                    const torch::Tensor& gate_up_packed, const torch::Tensor& gate_up_scales,
                                    const torch::Tensor& down_packed, const torch::Tensor& down_scales) {
    const auto shape = check_experts(x, experts, weights, gate_up_packed, gate_up_scales, down_packed, down_scales);
    const auto M = shape.M, H = shape.H, top_k = shape.top_k, I2 = shape.I2, I = shape.I;
    require(top_k >= 1, "top_k out of range");
    const auto pairs = M * top_k;
    if (M == 0) return torch::empty({0, H}, x.options());
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    const auto E = static_cast<int>(gate_up_packed.size(0));
    auto gate_up = torch::empty({pairs, I2}, x.options());
    expert_gemv_kernel<<<dim3(static_cast<unsigned>((I2 + kWarps - 1) / kWarps), static_cast<unsigned>(pairs)), 32 * kWarps, 0, stream>>>(
        bf(x), static_cast<int>(top_k), experts.data_ptr<std::int64_t>(), E, u32(gate_up_packed), bf(gate_up_scales),
        static_cast<int>(I2), static_cast<int>(H), bf_mut(gate_up), nullptr, nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto h = torch::empty({pairs, I}, x.options());
    const auto n_h = pairs * I;
    geglu_kernel<<<static_cast<unsigned>((n_h + 255) / 256), 256, 0, stream>>>(bf(gate_up), bf_mut(h), static_cast<int>(pairs), static_cast<int>(I));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto parts = torch::empty({pairs, H}, x.options().dtype(torch::kFloat32));
    expert_gemv_kernel<<<dim3(static_cast<unsigned>((H + kWarps - 1) / kWarps), static_cast<unsigned>(pairs)), 32 * kWarps, 0, stream>>>(
        bf(h), 1, experts.data_ptr<std::int64_t>(), E, u32(down_packed), bf(down_scales),
        static_cast<int>(H), static_cast<int>(I), nullptr, parts.data_ptr<float>(), weights.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto out = torch::empty({M, H}, x.options());
    const auto n_out = M * H;
    slot_sum_kernel<<<static_cast<unsigned>((n_out + 255) / 256), 256, 0, stream>>>(
        parts.data_ptr<float>(), bf_mut(out), static_cast<int>(M), static_cast<int>(top_k), static_cast<int>(H));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

bool router_few_fits(std::int64_t experts, std::int64_t top_k, std::int64_t hidden) {
    return experts <= kRouterMaxExperts && top_k >= 1 && top_k <= 32 && top_k <= experts && hidden % 8 == 0;
}

std::pair<torch::Tensor, torch::Tensor> router_few(const torch::Tensor& x, const torch::Tensor& router_scale,
                                                   const torch::Tensor& proj, const torch::Tensor& expert_scale,
                                                   int top_k, double eps) {
    require(x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "x must be contiguous bf16 [T, hidden]");
    require(x.is_cuda() && router_scale.device() == x.device() && proj.device() == x.device()
            && expert_scale.device() == x.device(), "router tensors must be on one CUDA device");
    const auto T = x.size(0), H = x.size(1), E = proj.size(0);
    require(T <= kRouterMaxTokens, "too many tokens for the router kernel");
    require(proj.dim() == 2 && proj.sizes() == torch::IntArrayRef({E, H}) && proj.scalar_type() == torch::kBFloat16
            && proj.is_contiguous(), "router projection must be contiguous bf16 [experts, hidden]");
    require(router_scale.numel() == H && router_scale.scalar_type() == torch::kBFloat16 && router_scale.is_contiguous()
            && expert_scale.numel() == E && expert_scale.scalar_type() == torch::kBFloat16 && expert_scale.is_contiguous(),
            "router scales must be contiguous bf16 [hidden] and [experts]");
    require(router_few_fits(E, top_k, H), "router shape out of range");
    auto top_i = torch::empty({T, top_k}, x.options().dtype(torch::kInt64));
    auto top_w = torch::empty({T, top_k}, x.options().dtype(torch::kFloat32));
    if (T == 0) return {top_i, top_w};
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    auto logits = torch::empty({T, E}, x.options());
    router_logits_kernel<<<dim3(static_cast<unsigned>((E + 7) / 8), static_cast<unsigned>(T)), 256,
                           static_cast<std::size_t>(H) * sizeof(__nv_bfloat16), stream>>>(
        bf(x), bf(router_scale), static_cast<float>(1.0 / std::sqrt(static_cast<double>(H))), bf(proj), bf_mut(logits),
        static_cast<int>(H), static_cast<int>(E), static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    router_topk_kernel<<<static_cast<unsigned>(T), 32, 0, stream>>>(bf(logits), bf(expert_scale), static_cast<int>(E), top_k,
                                                                    top_i.data_ptr<std::int64_t>(), top_w.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {top_i, top_w};
}

std::pair<torch::Tensor, torch::Tensor> router_routed(const torch::Tensor& routed, const torch::Tensor& proj,
                                                      const torch::Tensor& expert_scale, int top_k) {
    require(routed.dim() == 2 && routed.scalar_type() == torch::kBFloat16 && routed.is_contiguous() && routed.is_cuda()
            && routed.size(1) % 8 == 0, "the router input must be contiguous bf16 [T, hidden] on the card, hidden 8k");
    require(proj.device() == routed.device() && expert_scale.device() == routed.device(),
            "router tensors must be on one CUDA device");
    const auto T = routed.size(0), H = routed.size(1), E = proj.size(0);
    require(T <= kRouterMaxTokens, "too many tokens for the router kernel");
    require(proj.dim() == 2 && proj.sizes() == torch::IntArrayRef({E, H}) && proj.scalar_type() == torch::kBFloat16
            && proj.is_contiguous(), "router projection must be contiguous bf16 [experts, hidden]");
    require(expert_scale.numel() == E && expert_scale.scalar_type() == torch::kBFloat16 && expert_scale.is_contiguous(),
            "the expert scale must be contiguous bf16 [experts]");
    require(router_few_fits(E, top_k, H), "router shape out of range");
    auto top_i = torch::empty({T, top_k}, routed.options().dtype(torch::kInt64));
    auto top_w = torch::empty({T, top_k}, routed.options().dtype(torch::kFloat32));
    if (T == 0) return {top_i, top_w};
    const c10::cuda::CUDAGuard guard(routed.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    auto logits = torch::empty({T, E}, routed.options());
    router_logits_routed_kernel<<<dim3(static_cast<unsigned>((E + 3) / 4), static_cast<unsigned>(T)), 128, 0, stream>>>(
        bf(routed), bf(proj), bf_mut(logits), static_cast<int>(H), static_cast<int>(E));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    router_topk_kernel<<<static_cast<unsigned>(T), 32, 0, stream>>>(bf(logits), bf(expert_scale), static_cast<int>(E), top_k,
                                                                    top_i.data_ptr<std::int64_t>(), top_w.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {top_i, top_w};
}

bool int4_experts_grouped_fits(std::int64_t hidden, std::int64_t intermediate) {
    return intermediate % (kBN / 2) == 0 && hidden % kBN == 0 && hidden % kBK == 0 && intermediate % kBK == 0;
}

ExpertScratch expert_scratch(std::int64_t max_pairs, std::int64_t hidden, std::int64_t intermediate,
                             const torch::Device& device) {
    require(max_pairs > 0 && hidden > 0 && intermediate > 0, "an expert scratch holds a pair at least");
    const auto bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
    return {torch::empty({max_pairs, hidden}, bf16), torch::empty({max_pairs, intermediate}, bf16),
            torch::empty({max_pairs, hidden}, bf16.dtype(torch::kFloat32))};
}

torch::Tensor int4_experts_grouped(const torch::Tensor& x, const torch::Tensor& experts, const torch::Tensor& weights,
                                   const torch::Tensor& gate_up_packed, const torch::Tensor& gate_up_scales,
                                   const torch::Tensor& down_packed, const torch::Tensor& down_scales,
                                   const ExpertScratch* scratch) {
    require(x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "x must be contiguous bf16 [M, hidden]");
    const auto M = x.size(0), H = x.size(1);
    require(experts.dim() == 2 && experts.size(0) == M && experts.scalar_type() == torch::kInt64 && experts.is_contiguous(),
            "experts must be contiguous int64 [M, top_k]");
    const auto top_k = experts.size(1);
    require(weights.sizes() == experts.sizes() && weights.scalar_type() == torch::kFloat32 && weights.is_contiguous(),
            "weights must be contiguous fp32 [M, top_k]");
    const auto E = gate_up_packed.size(0), I2 = gate_up_packed.size(1), I = I2 / 2;
    require(gate_up_packed.sizes() == torch::IntArrayRef({E, I2, H / 8}) && gate_up_packed.is_contiguous()
            && gate_up_scales.sizes() == torch::IntArrayRef({E, I2, H / 32}) && gate_up_scales.is_contiguous()
            && down_packed.sizes() == torch::IntArrayRef({E, H, I / 8}) && down_packed.is_contiguous()
            && down_scales.sizes() == torch::IntArrayRef({E, H, I / 32}) && down_scales.is_contiguous(),
            "expert stacks have unexpected shapes");
    require(int4_experts_grouped_fits(H, I), "expert widths do not fit the tiles");
    const auto P = M * top_k;
    if (scratch)
        require(scratch->xs.dim() == 2 && scratch->xs.size(0) >= P && scratch->xs.size(1) == H
                && scratch->h.dim() == 2 && scratch->h.size(0) >= P && scratch->h.size(1) == I
                && scratch->parts.dim() == 2 && scratch->parts.size(0) >= P && scratch->parts.size(1) == H
                && scratch->xs.scalar_type() == torch::kBFloat16 && scratch->h.scalar_type() == torch::kBFloat16
                && scratch->parts.scalar_type() == torch::kFloat32 && scratch->xs.device() == x.device(),
                "the lane's expert scratch does not hold this step's pairs");
    auto out = torch::empty({M, H}, x.options());
    if (M == 0) return out;
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = at::cuda::getCurrentCUDAStream();

    // Routing on the card: pairs in expert order (stable), each expert's
    // offsets and row tiles. No value comes back to the host.
    const auto flat = experts.reshape({-1});
    const auto order = std::get<1>(torch::sort(flat, /*stable=*/true, /*dim=*/0, /*descending=*/false)).contiguous();
    const auto counts = torch::zeros({E}, flat.options()).scatter_add_(0, flat, torch::ones_like(flat));
    auto offsets = torch::empty({E + 1}, flat.options().dtype(torch::kInt32));
    auto tiles = torch::empty({E + 1}, flat.options().dtype(torch::kInt32));
    route_offsets_kernel<<<1, 32, 0, stream>>>(counts.data_ptr<std::int64_t>(), static_cast<int>(E),
                                                offsets.data_ptr<int>(), tiles.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    // [P, H], expert order
    // (the scratch's view is named: index_select_out takes its out as a Tensor&)
    torch::Tensor xs;
    if (scratch) {
        xs = scratch->xs.narrow(0, 0, P);
        at::index_select_out(xs, x, 0, order.floor_divide(top_k));
    } else {
        xs = x.index_select(0, order.floor_divide(top_k)).contiguous();
    }

    const auto max_tiles = static_cast<unsigned>((P + kBM - 1) / kBM + E);
    require(max_tiles <= 65535, "too many (token, expert) pairs for one grouped launch (row tiles past the grid's y)");
    auto h = scratch ? scratch->h.narrow(0, 0, P) : torch::empty({P, I}, x.options());
    grouped_gemm_kernel<true><<<dim3(static_cast<unsigned>(I / (kBN / 2)), max_tiles), 128, 0, stream>>>(
        bf(xs), u32(gate_up_packed), bf(gate_up_scales), offsets.data_ptr<int>(), tiles.data_ptr<int>(),
        static_cast<int>(E), static_cast<int>(I2), static_cast<int>(H), bf_mut(h), nullptr, nullptr, nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto parts = scratch ? scratch->parts.narrow(0, 0, P) : torch::empty({P, H}, x.options().dtype(torch::kFloat32));
    grouped_gemm_kernel<false><<<dim3(static_cast<unsigned>(H / kBN), max_tiles), 128, 0, stream>>>(
        bf(h), u32(down_packed), bf(down_scales), offsets.data_ptr<int>(), tiles.data_ptr<int>(),
        static_cast<int>(E), static_cast<int>(H), static_cast<int>(I), nullptr, parts.data_ptr<float>(),
        order.data_ptr<std::int64_t>(), weights.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const auto n_out = M * H;
    slot_sum_kernel<<<static_cast<unsigned>((n_out + 255) / 256), 256, 0, stream>>>(
        parts.data_ptr<float>(), bf_mut(out), static_cast<int>(M), static_cast<int>(top_k), static_cast<int>(H));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor dequantize_int4_cuda(const torch::Tensor& packed, const torch::Tensor& scales) {
    require(packed.is_cuda() && packed.scalar_type() == torch::kInt32 && packed.is_contiguous() && packed.dim() >= 1,
            "packed must be contiguous int32 on the card");
    auto sizes = packed.sizes().vec();
    auto scale_sizes = sizes;
    scale_sizes.back() = sizes.back() / 4;
    require(sizes.back() % 4 == 0 && scales.scalar_type() == torch::kBFloat16 && scales.is_contiguous()
            && scales.device() == packed.device() && scales.sizes() == torch::IntArrayRef(scale_sizes),
            "scales must be contiguous bf16 [..., in/32] on the same card");
    sizes.back() *= 8;
    auto out = torch::empty(sizes, scales.options());
    const auto words = packed.numel();
    if (words == 0) return out;
    const c10::cuda::CUDAGuard guard(packed.device());
    dequantize_kernel<<<static_cast<unsigned>((words + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        u32(packed), bf(scales), bf_mut(out), words);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace foxburrow::gemma4
