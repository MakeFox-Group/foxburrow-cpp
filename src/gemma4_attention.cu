// Paged attention for the Gemma 4 engine (see gemma4_attention.hpp).
//
// The tensor-core kernels (§7 items 1-2): FlashAttention-2-style online
// softmax over KV tiles read straight from the paged pool, bf16 mma.sync with
// fp32 accumulation. A block owns one KV head and a query tile whose rows are
// (token, query head of that KV head) pairs, so one tile load of keys and
// values serves the whole GQA group: all 8 query heads of a global layer's KV
// head, both of a sliding layer's. The key range of a tile may be split over
// several blocks (flash-decoding); a combine pass merges the parts.
//
// The simple first kernels stay as the reference the new ones are checked
// against: one block per (query token, query head), four warps sharing the
// token's key range, fp32 scores and online softmax.

#include "foxburrow/gemma4_attention.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace foxburrow::gemma4 {

namespace {

constexpr int kHeads = 16;
constexpr int kSlidingKv = 8, kSlidingD = 256, kSlidingPage = 16;
constexpr int kGlobalKv = 2, kGlobalD = 512, kGlobalPage = 64;
constexpr int kSlots = 5;
constexpr int kWarps = 4;
constexpr float kLog2e = 1.4426950408889634f;

// The pool's element (LLM_DESIGN §5.2, [llm] kv_dtype): bf16 as the step
// computes it, or fp8 (e4m3 or e5m2), twice the tokens in the same bytes. A
// value is rounded to fp8 once, as it is written (round to nearest; past the
// largest finite value, infinities included, saturating; a NaN stays one),
// and read back widened to bf16, exactly: every fp8 value is a bf16 value. The card has no fp8 arithmetic (sm_86): the
// kernels compute in bf16 and fp32 as with bf16 pages.
struct KvBf16 {
    using T = __nv_bfloat16;
    static constexpr bool kWide = true;
    __device__ static T enc(__nv_bfloat16 x) { return x; }
    __device__ static __nv_bfloat16 dec(T v) { return v; }
};
template <__nv_fp8_interpretation_t I>
struct KvFp8 {
    using T = __nv_fp8_storage_t;
    static constexpr bool kWide = false;
    // Exponent and mantissa bits, and the exponent bias's difference from bf16's.
    static constexpr unsigned kMant = I == __NV_E4M3 ? 3 : 2;
    static constexpr unsigned kRebias = I == __NV_E4M3 ? 127 - 7 : 127 - 15;
    // (an infinity or a value past the largest saturates to the largest; a
    // NaN stays a NaN)
    __device__ static T enc(__nv_bfloat16 x) { return __nv_cvt_float_to_fp8(__bfloat162float(x), __NV_SATFINITE, I); }
    // The bf16 of the same value, in integer operations (the card has no fp8
    // conversion; cuda_fp8.h's went by way of fp16 and fp32): a normal value's
    // exponent rebiased and mantissa moved up; a subnormal one, m units of
    // the least step, is m times that step, exactly representable in fp32 and
    // in bf16. A NaN (e4m3fn's S.1111.111, e5m2's exponent 31 with a
    // mantissa) is a bf16 NaN, e5m2's infinity an infinity: a NaN that
    // reached the cache must surface as it does from a bf16 pool, not read
    // back as 480 (e4m3fn) or 114,688 (e5m2) taking the softmax over.
    __device__ static __nv_bfloat16 dec(T v) {
        const unsigned b = v, sign = (b & 0x80u) << 8, em = b & 0x7Fu;
        constexpr float kStep = I == __NV_E4M3 ? 0x1p-9f : 0x1p-16f;   // 2^(1 - bias - mantissa bits)
        unsigned bits = em >> kMant ? sign | ((em << (7 - kMant)) + (kRebias << 7))
                                    : sign | (__float_as_uint(static_cast<float>(em) * kStep) >> 16);
        if constexpr (I == __NV_E4M3) {
            if (em == 0x7Fu) bits = sign | 0x7FC0u;
        } else {
            if (em >= 0x7Cu) bits = sign | (em == 0x7Cu ? 0x7F80u : 0x7FC0u);
        }
        return __ushort_as_bfloat16(static_cast<unsigned short>(bits));
    }
};
using KvE4m3 = KvFp8<__NV_E4M3>;
using KvE5m2 = KvFp8<__NV_E5M2>;

// A chunk's eight elements (8 bytes, loaded as one) widened to eight bf16,
// the 16 bytes a bf16 chunk is.
template <class C>
__device__ __forceinline__ uint4 widen8(uint2 raw) {
    static_assert(sizeof(typename C::T) == 1, "the bf16 pool copies its chunks as they are");
    const auto* b = reinterpret_cast<const typename C::T*>(&raw);
    uint4 out;
    auto* o = reinterpret_cast<__nv_bfloat16*>(&out);
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = C::dec(b[k]);
    return out;
}

// The pool's elements widened as the kernels read them, for the checks.
template <class C>
__global__ void widen_kernel(const typename C::T* in, __nv_bfloat16* out, long long n) {
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x)
        out[i] = C::dec(in[i]);
}

template <class C>
__global__ void write_sliding_kernel(typename C::T* pool, int group, int slot, const __nv_bfloat16* k,
                                     const __nv_bfloat16* v, const int* positions, const int* rows,
                                     const int* tables, int table_rows, int table_pages) {
    const int i = blockIdx.x;
    const int pos = positions[i];
    const int page = tables[(static_cast<long long>(group) * table_rows + rows[i]) * table_pages + pos / kSlidingPage];
    if (page < 0) return;
    const int t = pos % kSlidingPage;
    typename C::T* base = pool + (static_cast<long long>(page) * kSlots + slot) * kRegion;
    for (int e = threadIdx.x; e < kSlidingKv * kSlidingD; e += blockDim.x) {
        const int head = e / kSlidingD, d = e % kSlidingD;
        const long long off = (static_cast<long long>(head) * kSlidingPage + t) * kSlidingD + d;
        base[off] = C::enc(k[static_cast<long long>(i) * kSlidingKv * kSlidingD + e]);
        base[kSlidingKv * kSlidingPage * kSlidingD + off] = C::enc(v[static_cast<long long>(i) * kSlidingKv * kSlidingD + e]);
    }
}

template <class C>
__global__ void write_global_kernel(typename C::T* pool, int slot, const __nv_bfloat16* n, const int* positions,
                                    const int* rows, const int* tables, int table_rows, int table_pages) {
    const int i = blockIdx.x;
    const int pos = positions[i];
    const int page = tables[static_cast<long long>(rows[i]) * table_pages + pos / kGlobalPage];   // group 0
    if (page < 0) return;
    const int t = pos % kGlobalPage;
    typename C::T* base = pool + (static_cast<long long>(page) * kSlots + slot) * kRegion;
    for (int e = threadIdx.x; e < kGlobalKv * kGlobalD; e += blockDim.x) {
        const int head = e / kGlobalD, d = e % kGlobalD;
        base[(static_cast<long long>(head) * kGlobalPage + t) * kGlobalD + d] =
            C::enc(n[static_cast<long long>(i) * kGlobalKv * kGlobalD + e]);
    }
    (void)table_rows;
}

template <bool kGlobal, class C>
__global__ void reference_kernel(__nv_bfloat16* out, const __nv_bfloat16* q, const typename C::T* pool,
                                 int group, int slot, const int* positions, const int* rows,
                                 const int* visible_end, const int* tables, int table_rows, int table_pages,
                                 int window, const __nv_bfloat16* k_norm, const float* inv_freq) {
    constexpr int D = kGlobal ? kGlobalD : kSlidingD;
    constexpr int KV = kGlobal ? kGlobalKv : kSlidingKv;
    constexpr int PAGE = kGlobal ? kGlobalPage : kSlidingPage;
    constexpr int E = D / 32;   // elements per lane: lane L holds d = L + 32 j
    const int i = blockIdx.x, h = blockIdx.y;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int kv = h / (kHeads / KV);
    const int pos = positions[i];
    const int row = rows[i];
    const int lo = kGlobal ? 0 : max(0, pos - (window - 1));
    const int hi = kGlobal ? pos : visible_end[i];
    const int* table = tables + (static_cast<long long>(group) * table_rows + row) * table_pages;

    float qv[E], acc[E];
    [[maybe_unused]] float w[E], freq[E / 2];   // global layers only: k_norm and RoPE frequencies
    for (int j = 0; j < E; ++j) {
        const int d = lane + 32 * j;
        qv[j] = __bfloat162float(q[(static_cast<long long>(i) * kHeads + h) * D + d]);
        acc[j] = 0.f;
        if constexpr (kGlobal) w[j] = __bfloat162float(k_norm[d]);
    }
    if constexpr (kGlobal) {
        for (int j = 0; j < E / 2; ++j) freq[j] = inv_freq[lane + 32 * j];
    }
    float m = -INFINITY, l = 0.f;
    for (int key = lo + warp; key <= hi; key += kWarps) {
        const int page = table[key / PAGE];
        const int t = key % PAGE;
        const typename C::T* base = pool + (static_cast<long long>(page) * kSlots + slot) * kRegion;
        float kx[E], vx[E];
        if constexpr (kGlobal) {
            const typename C::T* nrow = base + (static_cast<long long>(kv) * PAGE + t) * D;
            for (int j = 0; j < E; ++j) {
                vx[j] = __bfloat162float(C::dec(nrow[lane + 32 * j]));
                kx[j] = vx[j] * w[j];
            }
            // rotate_half pairing: d with d + 256, i.e. register j with j + E/2.
            for (int j = 0; j < E / 2; ++j) {
                if (freq[j] == 0.f) continue;
                float s, c;
                sincosf(static_cast<float>(key) * freq[j], &s, &c);
                const float a = kx[j], b = kx[j + E / 2];
                kx[j] = a * c - b * s;
                kx[j + E / 2] = b * c + a * s;
            }
        } else {
            const typename C::T* krow = base + (static_cast<long long>(kv) * PAGE + t) * D;
            const typename C::T* vrow = krow + static_cast<long long>(KV) * PAGE * D;
            for (int j = 0; j < E; ++j) {
                kx[j] = __bfloat162float(C::dec(krow[lane + 32 * j]));
                vx[j] = __bfloat162float(C::dec(vrow[lane + 32 * j]));
            }
        }
        float s = 0.f;
        for (int j = 0; j < E; ++j) s += qv[j] * kx[j];
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        const float m_new = fmaxf(m, s);
        const float scale = __expf(m - m_new);
        const float p = __expf(s - m_new);
        l = l * scale + p;
        for (int j = 0; j < E; ++j) acc[j] = acc[j] * scale + p * vx[j];
        m = m_new;
    }

    __shared__ float sm[kWarps], sl[kWarps];
    __shared__ float sacc[kWarps][D];
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    for (int j = 0; j < E; ++j) sacc[warp][lane + 32 * j] = acc[j];
    __syncthreads();
    float M = -INFINITY;
    for (int w2 = 0; w2 < kWarps; ++w2) M = fmaxf(M, sm[w2]);
    float L = 0.f, f[kWarps];
    for (int w2 = 0; w2 < kWarps; ++w2) {
        f[w2] = sm[w2] == -INFINITY ? 0.f : __expf(sm[w2] - M);
        L += sl[w2] * f[w2];
    }
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float o = 0.f;
        for (int w2 = 0; w2 < kWarps; ++w2) o += sacc[w2][d] * f[w2];
        out[(static_cast<long long>(i) * kHeads + h) * D + d] = __float2bfloat16(o / L);
    }
}

// ---- Tensor-core kernels -------------------------------------------------

__device__ __forceinline__ unsigned smem_u32(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldsm_x2(unsigned (&r)[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldsm_x4_t(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}

// C += A B: A 16x16 bf16 (row), B 16x8 bf16 (col), C 16x8 fp32.
__device__ __forceinline__ void mma_bf16(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(smem)), "l"(gmem));
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::);
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

// Until at most `kPending` of this thread's committed groups are in flight.
template <int kPending>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending));
}

// A global key's pair (d, d + 256) at position `pos`: K = RoPE(n * k_norm),
// rotate_half pairing; a pair whose frequency is 0 does not rotate
// (proportional RoPE). The one formation every tensor-core kernel uses, so
// a key formed ahead of the flash kernel is the key it would form; every
// step rounded as written (no multiply-add the compiler could fuse one way
// at one call and another at the next).
__device__ __forceinline__ void form_key_pair(__nv_bfloat16 n_lo, __nv_bfloat16 n_hi, float kn_lo, float kn_hi, float freq,
                                              float pos, __nv_bfloat16& k_lo, __nv_bfloat16& k_hi) {
    const float x = __fmul_rn(__bfloat162float(n_lo), kn_lo);
    const float y = __fmul_rn(__bfloat162float(n_hi), kn_hi);
    float kx = x, ky = y;
    if (freq != 0.f) {
        float s, c;
        sincosf(__fmul_rn(pos, freq), &s, &c);
        kx = __fsub_rn(__fmul_rn(x, c), __fmul_rn(y, s));
        ky = __fadd_rn(__fmul_rn(y, c), __fmul_rn(x, s));
    }
    k_lo = __float2bfloat16(kx);
    k_hi = __float2bfloat16(ky);
}

// A prompt step's global keys formed once: keys 0 .. gridDim.x - 1 of the
// page-table row `table` points at, [key][KV head][D], a block a (key, KV
// head), a thread a pair. A key without a page is zeros (the flash kernel
// masks it). Formed in the flash kernel instead, every key was formed again
// for every 4-token query tile that read it.
template <class C>
__global__ void __launch_bounds__(kGlobalD / 2) form_keys_kernel(const typename C::T* __restrict__ pool, int slot,
                                                                  const int* __restrict__ table,
                                                                  const __nv_bfloat16* __restrict__ k_norm,
                                                                  const float* __restrict__ inv_freq,
                                                                  __nv_bfloat16* __restrict__ keys) {
    const int key = blockIdx.x, kvh = blockIdx.y, p = threadIdx.x;
    __nv_bfloat16* dst = keys + (static_cast<long long>(key) * kGlobalKv + kvh) * kGlobalD;
    const int page = table[key / kGlobalPage];
    if (page < 0) {
        dst[p] = dst[p + kGlobalD / 2] = __float2bfloat16(0.f);
        return;
    }
    const typename C::T* n = pool + (static_cast<long long>(page) * kSlots + slot) * kRegion
                           + (static_cast<long long>(kvh) * kGlobalPage + key % kGlobalPage) * kGlobalD;
    form_key_pair(C::dec(n[p]), C::dec(n[p + kGlobalD / 2]), __bfloat162float(k_norm[p]),
                  __bfloat162float(k_norm[p + kGlobalD / 2]), inv_freq[p], static_cast<float>(key), dst[p],
                  dst[p + kGlobalD / 2]);
}

// Element offset in a [rows][D] bf16 tile whose 16-byte chunks are XOR-swizzled
// by row, so ldmatrix's eight row reads land in eight different bank groups.
template <int D>
__device__ __forceinline__ int swz(int row, int col) {
    return row * D + ((((col >> 3) ^ (row & 7)) << 3) | (col & 7));
}

// The shape of one kernel instantiation. MT query tokens per tile, N keys per
// KV tile, eight warps; kRegs: an fp8 pool's next tile fetched into
// registers while this one computes (flash_kernel), one stage then.
template <bool kGlobal, int MT, int N, bool kRegs = false>
struct Flash {
    static constexpr int D = kGlobal ? kGlobalD : kSlidingD;
    static constexpr int KV = kGlobal ? kGlobalKv : kSlidingKv;
    static constexpr int G = kHeads / KV;               // query heads per KV head
    static constexpr int PAGE = kGlobal ? kGlobalPage : kSlidingPage;
    static constexpr int ROWS = MT * G;
    static constexpr int M = (ROWS + 15) / 16 * 16;     // query rows, padded to the MMA's 16
    static constexpr int WARPS = 8, THREADS = 32 * WARPS;
    static constexpr int MTILES = M / 16, NTILES = N / 8;
    // QK^T is cut into (m tile, n tile, slice of D) items, at least one per warp.
    static constexpr int DPARTS = WARPS > MTILES * NTILES ? WARPS / (MTILES * NTILES) : 1;
    static constexpr int ITEMS = MTILES * NTILES * DPARTS;
    static constexpr int ITEMS_PER_WARP = ITEMS / WARPS;
    static constexpr int DSPAN = D / DPARTS;
    static constexpr int DW = D / WARPS;                // output columns per warp in PV
    static constexpr int TPR = THREADS / M;             // softmax threads per row
    static constexpr int KPT = N / TPR;                 // keys per softmax thread
    static constexpr int SP = N + 4;                    // S row stride, fp32
    static constexpr int PP = N + 8;                    // P row stride, bf16 (conflict-free ldmatrix)
    static constexpr int Q_BYTES = M * D * 2;
    static constexpr int KV_BYTES = N * D * 2;
    static constexpr int S_BYTES = DPARTS * M * SP * 4;
    static constexpr int P_BYTES = M * PP * 2;
    // KV tiles a block holds: a prompt tile's next keys and values load while
    // it computes on these, where two fit in the 99 KB a block may have (the
    // sliding prompt kernel: 0.848 → 0.785 ms a 2048-token chunk at 28,672);
    // else one at a time. (The global prompt kernel, two stages of 16 keys:
    // 52.0 → 52.7 ms, no faster, its MMAs and softmax taking turns behind
    // the block's barriers; it keeps one stage of 32.) A kernel prefetching
    // into registers has the next tile in them, not in a second stage.
    static constexpr int STAGES = MT > 1 && !kRegs && Q_BYTES + 4 * KV_BYTES + M * 16 + 2 * N * 4 <= 99 * 1024 ? 2 : 1;
    // per row lo, hi, alpha, l; per stage's key: present
    static constexpr int META_BYTES = M * 4 * 4 + STAGES * N * 4;
    // Q | per stage: K (S and P once QK^T is done), V (n for a global layer) | row metadata
    static constexpr int SMEM = Q_BYTES + STAGES * 2 * KV_BYTES + META_BYTES;
    static_assert(ITEMS % WARPS == 0, "QK items must divide over the warps");
    static_assert(DSPAN % 16 == 0 && DW % 16 == 0, "MMA tiles must divide D");
    static_assert(TPR <= 32 && THREADS % M == 0 && N % TPR == 0, "softmax rows must sit inside a warp");
    static_assert(S_BYTES + P_BYTES <= KV_BYTES, "S and P must fit in the K tile's place");
    static_assert(N % 16 == 0 && (PAGE % N == 0 || N % PAGE == 0), "KV tiles must align with pages");
};

struct FlashArgs {
    __nv_bfloat16* out;            // [T, 16, D], when splits == 1
    float* part_o;                 // [splits, T, 16, D], when splits > 1
    float* part_lse;               // [splits, T, 16]: log2-sum-exp of each part, -inf when empty
    const __nv_bfloat16* q;
    const void* pool;              // the codec's elements (flash_kernel's C)
    const int* positions;
    const int* rows;
    const int* visible_end;
    const int* tables;
    const int* tiles;              // [n, 2] (first token, count); null: one token per tile
    const __nv_bfloat16* k_norm;   // global layers
    const float* inv_freq;         // global layers
    // A global prompt step's keys formed ahead (form_keys_kernel): a row's
    // first in `keys` at key_offsets[row] (-1 for a row whose tiles form
    // their own), key_counts[row] of them; null: every tile forms its own.
    const __nv_bfloat16* keys;
    const int* key_offsets;
    const int* key_counts;
    int T, group, slot, table_rows, table_pages, window, splits;
    int device;                    // host side: the card the launch runs on
};

// Whether flash_kernel<kGlobal, MT, N, C> fetches its next tile into
// registers (Flash's kRegs; why not the global prompt kernel: kPrefetch).
template <bool kGlobal, int MT, class C>
constexpr bool kPrefetches = !C::kWide && !(kGlobal && MT > 1);

template <bool kGlobal, int MT, int N, class C>
__global__ void __launch_bounds__(256) flash_kernel(FlashArgs a) {
    using F = Flash<kGlobal, MT, N, kPrefetches<kGlobal, MT, C>>;
    constexpr int D = F::D, G = F::G, M = F::M;
    extern __shared__ __align__(128) unsigned char smem[];
    auto* sq = reinterpret_cast<__nv_bfloat16*>(smem);
    // A stage's K tile (S and P in its place once QK^T is done) and V tile.
    const auto stage = [&](int s) { return smem + F::Q_BYTES + s * 2 * F::KV_BYTES; };
    auto* row_lo = reinterpret_cast<int*>(smem + F::Q_BYTES + F::STAGES * 2 * F::KV_BYTES);
    auto* row_hi = row_lo + M;
    auto* row_alpha = reinterpret_cast<float*>(row_hi + M);
    auto* row_l = row_alpha + M;
    auto* key_present = reinterpret_cast<int*>(row_l + M);   // per stage: its KV tile's keys that were read

    const int tile = blockIdx.x, kvh = blockIdx.y, split = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int t0 = tile, cnt = 1;
    if (a.tiles) {
        t0 = a.tiles[2 * tile];
        cnt = a.tiles[2 * tile + 1];
    }
    const int* table = a.tables + (static_cast<long long>(a.group) * a.table_rows + a.rows[t0]) * a.table_pages;

    // The tile's key range: the union of its tokens' ranges.
    int lo_t = INT_MAX, hi_t = -1;
    for (int k = 0; k < cnt; ++k) {
        const int pos = a.positions[t0 + k];
        lo_t = min(lo_t, kGlobal ? 0 : max(0, pos - (a.window - 1)));
        hi_t = max(hi_t, kGlobal ? pos : a.visible_end[t0 + k]);
    }
    for (int r = tid; r < M; r += F::THREADS) {
        int lo = INT_MAX, hi = -1;   // padding rows see nothing
        if (r < F::ROWS && r / G < cnt) {
            const int i = t0 + r / G;
            const int pos = a.positions[i];
            lo = kGlobal ? 0 : max(0, pos - (a.window - 1));
            hi = kGlobal ? pos : a.visible_end[i];
        }
        row_lo[r] = lo;
        row_hi[r] = hi;
    }
    for (int c = tid; c < M * (D / 8); c += F::THREADS) {
        const int r = c / (D / 8), ch = c % (D / 8);
        auto* dst = sq + swz<D>(r, ch * 8);
        if (r < F::ROWS && r / G < cnt) {
            const int head = kvh * G + r % G;
            cp_async16(dst, a.q + (static_cast<long long>(t0 + r / G) * kHeads + head) * D + ch * 8);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        }
    }
    cp_async_wait_all();
    __syncthreads();

    // This block's share of the KV tiles.
    const int first = lo_t / N, last = hi_t / N;
    const int per = (last - first + 1 + a.splits - 1) / a.splits;
    const int kb = first + split * per, ke = min(last + 1, kb + per);

    float o[F::MTILES][F::DW / 8][4];
    for (int mt = 0; mt < F::MTILES; ++mt)
        for (int nt = 0; nt < F::DW / 8; ++nt)
            for (int e = 0; e < 4; ++e) o[mt][nt][e] = 0.f;
    const int srow = tid / F::TPR, ssub = tid % F::TPR;   // this thread's softmax row
    float m = -INFINITY, l = 0.f;                          // log2 domain

    // A global layer's key formation (below): thread tid takes pairs
    // p_r = tid / 8 + (THREADS / 8) r of keys 8 g + tid % 8, in every tile
    // alike, so the pairs' norm weights, frequencies and swizzled offsets are
    // read once here. Computed per element in the loop they were 43
    // instructions an element and two thirds of the kernel's (Nsight Compute,
    // 4 x 32K).
    constexpr int kPairs = kGlobal ? 8 : 1;
    constexpr int kPairStride = F::THREADS / 8;
    [[maybe_unused]] float kn_lo[kPairs], kn_hi[kPairs], freq[kPairs];
    [[maybe_unused]] int pair_off[kPairs];
    if constexpr (kGlobal) {
        // Every pair of D / 2 exactly once: THREADS / 8 threads a key, kPairs
        // pairs each; the partner at + D / 2 keeps the swizzle's XOR bits.
        static_assert(kPairStride * kPairs == D / 2 && N % 8 == 0 && (D / 2) % 64 == 0,
                      "key formation maps a thread to 8 pairs of every 8th key");
#pragma unroll
        for (int r = 0; r < kPairs; ++r) {
            const int p = tid / 8 + kPairStride * r;
            kn_lo[r] = __bfloat162float(a.k_norm[p]);
            kn_hi[r] = __bfloat162float(a.k_norm[p + D / 2]);
            freq[r] = a.inv_freq[p];
            pair_off[r] = swz<D>(tid % 8, p);   // + 8 g D for key 8 g + tid % 8; + D / 2 for the partner
        }
    }

    const auto* region = static_cast<const typename C::T*>(a.pool) + static_cast<long long>(a.slot) * kRegion;
    // A global tile whose sequence's keys were formed ahead, all it reads,
    // copies them as it copies V (the tile's tokens share one sequence);
    // else it forms them.
    [[maybe_unused]] const int koff =
        kGlobal && a.keys && hi_t < a.key_counts[a.rows[t0]] ? a.key_offsets[a.rows[t0]] : -1;
    // KV tile kt's keys and values into stage s, by cp.async (the caller
    // commits them). An fp8 pool's chunks go through registers instead,
    // widened to bf16 on their way (cp.async copies bytes as they are):
    // fetched into registers (fetch), the next tile's while this one
    // computes, and widened into its stage once this one is done with (put).
    // (Loaded and widened in one go, a tile at a time, half the bf16 tile's
    // bytes were in flight in the same time, and the fp8 kernels were the
    // slower: 1.13x the global decode's time at 4 x 64K, 1.08x the prompt
    // read's at 28K; a chunk at a time, one load in flight a thread, 1.2-1.6x.)
    // Keys outside the tile's range are zero, never read: a page there may
    // already belong to another sequence. A key without a page is masked as
    // well as zeroed (never expected: the KV manager holds every page of a
    // step's range).
    constexpr int kPer = N * (D / 8) / F::THREADS;   // chunks a thread, of K and of V (n)
    static_assert(kPer * F::THREADS == N * (D / 8), "a tile's chunks divide over the threads");
    constexpr long long kValue = static_cast<long long>(F::KV) * F::PAGE * D;   // a sliding slot's V, past its K
    // fp8: two chunks a load, 16 bytes as a bf16 chunk's cp.async is.
    constexpr int kLoadPairs = kPer / 2;
    static_assert(kLoadPairs * 2 == kPer && (D / 8) % 2 == 0, "a thread's chunks go in pairs");
    constexpr int kParts = kGlobal ? 1 : 2;   // n; or K and V
    // fp8: the next tile fetched while this one computes, but in the global
    // prompt kernel, which forms keys between: its registers held across
    // that took it from 66.5 to 73.3 ms a 2048-token chunk at 28K (the
    // decode kernels at 4 x 64K, 0.94 → 0.86 ms; a 5070); it fetches and
    // widens a tile in one go, where the bf16 kernel loads one.
    constexpr bool kPrefetch = kPrefetches<kGlobal, MT, C>;
    [[maybe_unused]] uint4 raw[kLoadPairs][kParts];   // fp8: a fetched tile's bytes, this thread's
    [[maybe_unused]] bool raw_present[kLoadPairs];
    // Chunk c's key, its 8 elements from ch * 8, and its source in the region
    // (-1 page: none).
    const auto where = [&](int key0, int c, int& j, int& ch, int& page) {
        j = c / (D / 8);
        ch = c % (D / 8);
        const int key = key0 + j;
        page = key >= lo_t && key <= hi_t ? table[key / F::PAGE] : -1;
        return static_cast<long long>(page) * kSlots * kRegion + (static_cast<long long>(kvh) * F::PAGE + key % F::PAGE) * D
             + ch * 8;
    };
    // fp8: tile kt's bytes into raw, its loads left in flight.
    [[maybe_unused]] const auto fetch = [&](int kt) {
#pragma unroll
        for (int i = 0; i < kLoadPairs; ++i) {
            int j, ch, page;
            // (pair c is chunks 2c and 2c + 1 of a key: both its, consecutive)
            const long long src = where(kt * N, 2 * (tid + i * F::THREADS), j, ch, page);
            raw_present[i] = page >= 0;
#pragma unroll
            for (int p = 0; p < kParts; ++p)   // (a zero byte is a zero in either fp8)
                raw[i][p] = raw_present[i] ? *reinterpret_cast<const uint4*>(region + src + p * kValue)
                                           : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    // The tile's keys' presence, then (fp8) its fetched bytes widened into
    // stage s, or (bf16) its chunks by cp.async; a global layer's keys
    // formed ahead by cp.async, as they are.
    const auto load = [&](int kt, int s, bool fetched) {
        auto* sk = reinterpret_cast<__nv_bfloat16*>(stage(s));
        auto* sv = reinterpret_cast<__nv_bfloat16*>(stage(s) + F::KV_BYTES);
        const int key0 = kt * N;
        for (int j = tid; j < N; j += F::THREADS) {
            const int key = key0 + j;
            key_present[s * N + j] = key >= lo_t && key <= hi_t && table[key / F::PAGE] >= 0;
        }
        const auto formed_key = [&](int j, int ch, bool present) {
            auto* kd = sk + swz<D>(j, ch * 8);
            if (present) cp_async16(kd, a.keys + (static_cast<long long>(koff + key0 + j) * F::KV + kvh) * D + ch * 8);
            else *reinterpret_cast<uint4*>(kd) = make_uint4(0, 0, 0, 0);
        };
        (void)fetched;
        if constexpr (C::kWide) {
            const auto copy = [&](__nv_bfloat16* dst, long long src, bool present) {
                if (present) cp_async16(dst, region + src);
                else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            };
            for (int c = tid; c < N * (D / 8); c += F::THREADS) {
                int j, ch, page;
                const long long src = where(key0, c, j, ch, page);
                if constexpr (kGlobal) {
                    copy(sv + swz<D>(j, ch * 8), src, page >= 0);
                    if (koff >= 0) formed_key(j, ch, page >= 0);
                } else {
                    copy(sk + swz<D>(j, ch * 8), src, page >= 0);
                    copy(sv + swz<D>(j, ch * 8), src + kValue, page >= 0);
                }
            }
        } else {
            if (!fetched) fetch(kt);
#pragma unroll
            for (int i = 0; i < kLoadPairs; ++i) {
                const int c = 2 * (tid + i * F::THREADS), j = c / (D / 8), ch = c % (D / 8);
                const auto put = [&](__nv_bfloat16* dst, const uint4& r) {
                    *reinterpret_cast<uint4*>(dst + swz<D>(j, ch * 8)) = widen8<C>(make_uint2(r.x, r.y));
                    *reinterpret_cast<uint4*>(dst + swz<D>(j, ch * 8 + 8)) = widen8<C>(make_uint2(r.z, r.w));
                };
                if constexpr (kGlobal) {
                    put(sv, raw[i][0]);
                    if (koff >= 0) {
                        formed_key(j, ch, raw_present[i]);
                        formed_key(j, ch + 1, raw_present[i]);
                    }
                } else {
                    put(sk, raw[i][0]);
                    put(sv, raw[i][1]);
                }
            }
        }
    };
    if (kb < ke) load(kb, 0, false);
    cp_async_commit();
    for (int kt = kb; kt < ke; ++kt) {
        const int key0 = kt * N;
        const int s = (kt - kb) % F::STAGES;
        auto* sk = reinterpret_cast<__nv_bfloat16*>(stage(s));
        auto* ss = reinterpret_cast<float*>(stage(s));
        auto* sp = reinterpret_cast<__nv_bfloat16*>(stage(s) + F::S_BYTES);
        auto* sv = reinterpret_cast<__nv_bfloat16*>(stage(s) + F::KV_BYTES);
        const int* present = key_present + s * N;
        // The next tile in flight beside this one (its stage's last tile was
        // done with at the end of the iteration before); then this one's.
        // (fp8 prefetching: the next tile's bytes into registers, widened
        // into its stage at the end, below; this one's were, at the end of
        // the iteration before.)
        if constexpr (kPrefetch) {
            if (kt + 1 < ke) fetch(kt + 1);
            cp_async_wait<0>();
        } else if constexpr (F::STAGES > 1) {
            if (kt + 1 < ke) load(kt + 1, (s + 1) % F::STAGES, false);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        if constexpr (kGlobal) {
            if (koff < 0) {
                // K = RoPE(n * k_norm), rotate_half pairing d with d + 256; V is n itself.
                // Only the first pairs rotate (proportional RoPE): pair-fastest gave
                // them, all 16 keys' sines, to the first two warps alone while six
                // waited (Nsight Compute: 8x the sliding kernel's instructions, 57
                // us a layer). Here a warp takes 8 keys (the swizzle's 8 distinct
                // rows: no bank conflict) by 4 consecutive pairs (never split
                // between rotating and not), and every thread meets both kinds:
                // element e = tid + THREADS (8 g + r) is key 8 g + tid % 8, pair
                // tid / 8 + (THREADS / 8) r. Each element is computed as before. (Two
                // key groups unroll; four stayed a loop: unrolled, their eight
                // sincosf sites a group spilled.)
#pragma unroll(N / 8 <= 2 ? N / 8 : 1)
                for (int g = 0; g < N / 8; ++g) {
                    const float pos = static_cast<float>(key0 + 8 * g + tid % 8);
#pragma unroll
                    for (int r = 0; r < kPairs; ++r) {
                        const int o = pair_off[r] + 8 * g * D;
                        form_key_pair(sv[o], sv[o + D / 2], kn_lo[r], kn_hi[r], freq[r], pos, sk[o], sk[o + D / 2]);
                    }
                }
                __syncthreads();
            }
        }

        // S = Q K^T, held in registers until every warp is done with K.
        float sacc[F::ITEMS_PER_WARP][4];
        for (int w = 0; w < F::ITEMS_PER_WARP; ++w) {
            const int it = warp + w * F::WARPS;
            const int dp = it % F::DPARTS, nt = (it / F::DPARTS) % F::NTILES, mt = it / (F::DPARTS * F::NTILES);
            for (int e = 0; e < 4; ++e) sacc[w][e] = 0.f;
            for (int k0 = dp * F::DSPAN; k0 < (dp + 1) * F::DSPAN; k0 += 16) {
                unsigned af[4], bf[2];
                ldsm_x4(af, sq + swz<D>(mt * 16 + (lane & 15), k0 + (lane >> 4) * 8));
                ldsm_x2(bf, sk + swz<D>(nt * 8 + (lane & 7), k0 + ((lane >> 3) & 1) * 8));
                mma_bf16(sacc[w], af, bf[0], bf[1]);
            }
        }
        __syncthreads();
        for (int w = 0; w < F::ITEMS_PER_WARP; ++w) {
            const int it = warp + w * F::WARPS;
            const int dp = it % F::DPARTS, nt = (it / F::DPARTS) % F::NTILES, mt = it / (F::DPARTS * F::NTILES);
            const int r = mt * 16 + (lane >> 2), col = nt * 8 + (lane & 3) * 2;
            float* s0 = ss + (dp * M + r) * F::SP + col;
            s0[0] = sacc[w][0];
            s0[1] = sacc[w][1];
            s0[8 * F::SP] = sacc[w][2];
            s0[8 * F::SP + 1] = sacc[w][3];
        }
        __syncthreads();

        // Online softmax, one row per group of TPR threads.
        {
            const int lo = row_lo[srow], hi = row_hi[srow];
            float sv2[F::KPT];
            float mx = -INFINITY;
            for (int k = 0; k < F::KPT; ++k) {
                const int j = ssub + k * F::TPR;
                float s = 0.f;
                for (int dp = 0; dp < F::DPARTS; ++dp) s += ss[(dp * M + srow) * F::SP + j];
                const int key = key0 + j;
                s = key >= lo && key <= hi && present[j] ? s * kLog2e : -INFINITY;
                sv2[k] = s;
                mx = fmaxf(mx, s);
            }
            for (int off = F::TPR / 2; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            const float m_new = fmaxf(m, mx);
            const bool none = m_new == -INFINITY;
            const float alpha = none ? 1.f : exp2f(m - m_new);
            float sum = 0.f;
            for (int k = 0; k < F::KPT; ++k) {
                const float p = none ? 0.f : exp2f(sv2[k] - m_new);
                sum += p;
                sp[srow * F::PP + ssub + k * F::TPR] = __float2bfloat16(p);
            }
            for (int off = F::TPR / 2; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            l = l * alpha + sum;
            m = m_new;
            if (ssub == 0) row_alpha[srow] = alpha;
        }
        __syncthreads();

        // O = O * alpha + P V; this warp owns output columns [c0, c0 + DW).
        {
            const int c0 = warp * F::DW;
            for (int mt = 0; mt < F::MTILES; ++mt) {
                const float a0 = row_alpha[mt * 16 + (lane >> 2)], a1 = row_alpha[mt * 16 + (lane >> 2) + 8];
                for (int nt = 0; nt < F::DW / 8; ++nt) {
                    o[mt][nt][0] *= a0;
                    o[mt][nt][1] *= a0;
                    o[mt][nt][2] *= a1;
                    o[mt][nt][3] *= a1;
                }
            }
            for (int k0 = 0; k0 < N; k0 += 16) {
                unsigned af[F::MTILES][4];
                for (int mt = 0; mt < F::MTILES; ++mt)
                    ldsm_x4(af[mt], sp + (mt * 16 + (lane & 15)) * F::PP + k0 + (lane >> 4) * 8);
                for (int np = 0; np < F::DW / 16; ++np) {
                    unsigned bf[4];
                    ldsm_x4_t(bf, sv + swz<D>(k0 + (lane & 7) + ((lane >> 3) & 1) * 8, c0 + np * 16 + (lane >> 4) * 8));
                    for (int mt = 0; mt < F::MTILES; ++mt) {
                        mma_bf16(o[mt][2 * np], af[mt], bf[0], bf[1]);
                        mma_bf16(o[mt][2 * np + 1], af[mt], bf[2], bf[3]);
                    }
                }
            }
        }
        __syncthreads();
        // One stage: the next tile once this one is done with. (fp8
        // prefetching: its fetched bytes, into the stage the next iteration
        // reads.)
        if constexpr (kPrefetch) {
            if (kt + 1 < ke) load(kt + 1, (s + 1) % F::STAGES, true);
            cp_async_commit();
        } else if constexpr (F::STAGES == 1) {
            if (kt + 1 < ke) load(kt + 1, 0, false);
            cp_async_commit();
        }
    }

    if (ssub == 0) {
        row_l[srow] = l;
        if (a.splits > 1 && srow < F::ROWS && srow / G < cnt) {
            const int i = t0 + srow / G, head = kvh * G + srow % G;
            a.part_lse[(static_cast<long long>(split) * a.T + i) * kHeads + head] = l > 0.f ? m + log2f(l) : -INFINITY;
        }
    }
    __syncthreads();
    const int c0 = warp * F::DW;
    for (int mt = 0; mt < F::MTILES; ++mt) {
        for (int half = 0; half < 2; ++half) {
            const int r = mt * 16 + (lane >> 2) + half * 8;
            if (r >= F::ROWS || r / G >= cnt) continue;
            const int i = t0 + r / G, head = kvh * G + r % G;
            const float L = row_l[r];
            const float inv = L > 0.f ? 1.f / L : 0.f;
            for (int nt = 0; nt < F::DW / 8; ++nt) {
                const int col = c0 + nt * 8 + (lane & 3) * 2;
                const float x = o[mt][nt][2 * half] * inv, y = o[mt][nt][2 * half + 1] * inv;
                if (a.splits == 1) {
                    *reinterpret_cast<__nv_bfloat162*>(a.out + (static_cast<long long>(i) * kHeads + head) * D + col) =
                        __floats2bfloat162_rn(x, y);
                } else {
                    *reinterpret_cast<float2*>(a.part_o + ((static_cast<long long>(split) * a.T + i) * kHeads + head) * D + col) =
                        make_float2(x, y);
                }
            }
        }
    }
}

// ---- Per-head RMSNorm then RoPE, one block a (token, head) row -----------

// The fused norm kernels' block sum: each warp's lanes by a shuffle tree,
// then the warp sums the same way (fused_norm.cu block_sum), so the row's
// scale is bit for bit the separate norm's.
__device__ __forceinline__ float norm_block_sum(float value, float* red) {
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

// One head row of D in a 256-thread block: x / rms(x) (times w if given),
// rounded to bf16, then, if `rotate`, RoPE at `pos` as ops::rope computes it
// (fp32 angle pos * inv_freq, x * cos + rotate_half(x) * sin with each
// product rounded, one bf16 rounding at the end), into dst (D contiguous).
// The norm sums as the fused norm kernels do (256 threads, the shared block
// sum; the narrow RMSNorm reproduces that sum): without w and rotation it is
// rms_norm's row bit for bit. Every kernel that norms a head row calls this.
// dst takes the codec's elements: a pool row of fp8 gets each bf16 result
// rounded once more (C::enc), a bf16 row the result itself.
template <int D, class C = KvBf16>
__device__ __forceinline__ void norm_rope_row(const __nv_bfloat16* __restrict__ xr, const __nv_bfloat16* __restrict__ w,
                                              bool rotate, float pos, const float* __restrict__ inv_freq,
                                              typename C::T* __restrict__ dst, float eps, float* red,
                                              __nv_bfloat16* normed) {
    constexpr int E = D / 256;
    float v[E];
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < E; ++e) {
        v[e] = __bfloat162float(xr[threadIdx.x + 256 * e]);
        ss += v[e] * v[e];
    }
    const float inv = rsqrtf(norm_block_sum(ss, red) / static_cast<float>(D) + eps);
#pragma unroll
    for (int e = 0; e < E; ++e) {
        const int d = threadIdx.x + 256 * e;
        float n = v[e] * inv;
        if (w) n *= __bfloat162float(w[d]);
        normed[d] = __float2bfloat16(n);
    }
    __syncthreads();
#pragma unroll
    for (int e = 0; e < E; ++e) {
        const int d = threadIdx.x + 256 * e;
        if (!rotate) {
            dst[d] = C::enc(normed[d]);
            continue;
        }
        const int pair = d % (D / 2);
        const float angle = __fmul_rn(pos, inv_freq[pair]);
        const float c = cosf(angle), s = sinf(angle);
        const float own = __bfloat162float(normed[d]);
        const float other = __bfloat162float(normed[d < D / 2 ? d + D / 2 : d - D / 2]);
        const float rotated = d < D / 2 ? -other : other;
        dst[d] = C::enc(__float2bfloat16(__fadd_rn(__fmul_rn(own, c), __fmul_rn(rotated, s))));
    }
}

template <int D>
__global__ void __launch_bounds__(256) norm_rope_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                                        const std::int64_t* __restrict__ positions, const float* __restrict__ inv_freq,
                                                        __nv_bfloat16* __restrict__ out, int heads, float eps) {
    __shared__ float red[8];
    __shared__ __nv_bfloat16 normed[D];
    const long long row = blockIdx.x;
    norm_rope_row<D>(x + row * D, w, true, static_cast<float>(positions[row / heads]), inv_freq, out + row * D, eps, red,
                     normed);
}

// A decode layer's attention prologue in one launch, a block a head row of a
// token (blockIdx.y): the 16 query heads normed (q_norm) and rotated into
// q_out; then the keys and values written straight into the step's pages,
// where write_sliding_kernel / write_global_kernel write them:
//   sliding: k heads normed (k_norm) and rotated, v heads normed (no weight);
//   global:  n = t / rms(t) per head (no weight, no RoPE: keys form at read).
// What norm_rope, rms_norm and the write kernels did as four launches (three
// on a global layer).
template <bool kGlobal, class C>
__global__ void __launch_bounds__(256) prologue_kernel(
    const __nv_bfloat16* __restrict__ qp, const __nv_bfloat16* __restrict__ kp, const __nv_bfloat16* __restrict__ vp,
    const __nv_bfloat16* __restrict__ q_norm, const __nv_bfloat16* __restrict__ k_norm,
    const std::int64_t* __restrict__ positions64, const float* __restrict__ inv_freq, __nv_bfloat16* __restrict__ q_out,
    typename C::T* __restrict__ pool, int group, int slot, const int* __restrict__ positions, const int* __restrict__ rows,
    const int* __restrict__ tables, int table_rows, int table_pages, float eps) {
    constexpr int D = kGlobal ? kGlobalD : kSlidingD;
    constexpr int KV = kGlobal ? kGlobalKv : kSlidingKv;
    constexpr int PAGE = kGlobal ? kGlobalPage : kSlidingPage;
    __shared__ float red[8];
    __shared__ __nv_bfloat16 normed[D];
    const int i = blockIdx.x, y = blockIdx.y;
    const float rope_pos = static_cast<float>(positions64[i]);
    if (y < kHeads) {
        norm_rope_row<D>(qp + (static_cast<long long>(i) * kHeads + y) * D, q_norm, true, rope_pos, inv_freq,
                         q_out + (static_cast<long long>(i) * kHeads + y) * D, eps, red, normed);
        return;
    }
    // (a key or value head: its place in the step's page; a token without
    // one writes nothing, as the write kernels do)
    const bool value = y >= kHeads + KV;
    const int head = (y - kHeads) % KV;
    const int pos = positions[i];
    const long long table_row = kGlobal ? rows[i] : static_cast<long long>(group) * table_rows + rows[i];
    const int page = tables[table_row * table_pages + pos / PAGE];
    if (page < 0) return;
    typename C::T* base = pool + (static_cast<long long>(page) * kSlots + slot) * kRegion
                        + (value ? static_cast<long long>(KV) * PAGE * D : 0)
                        + (static_cast<long long>(head) * PAGE + pos % PAGE) * D;
    const __nv_bfloat16* src = (value ? vp : kp) + (static_cast<long long>(i) * KV + head) * D;
    if constexpr (kGlobal) norm_rope_row<D, C>(src, nullptr, false, 0.f, nullptr, base, eps, red, normed);
    else if (value) norm_rope_row<D, C>(src, nullptr, false, 0.f, nullptr, base, eps, red, normed);
    else norm_rope_row<D, C>(src, k_norm, true, rope_pos, inv_freq, base, eps, red, normed);
}

// Merges the split parts of each (token, head) by their log-sum-exp. A block
// takes kCombineCols columns of one (token, head): a decode step's 16 heads
// as one block each left the card all but idle (0.03 of a wave, 11-58 µs a
// layer, Nsight Compute). Each part's log-sum-exp is read once, into shared
// memory, and an empty part's output is never read. The arithmetic and its
// order are the first version's: the maximum over every part, each kept
// part's weight exp2(lse - max), the parts summed in order.
constexpr int kCombineCols = 64;
constexpr int kMaxSplits = 64;   // splits_for's cap

template <int D>
__global__ void __launch_bounds__(kCombineCols) combine_kernel(__nv_bfloat16* out, const float* part_o,
                                                               const float* part_lse, int splits, int T) {
    static_assert(D % kCombineCols == 0, "a block takes whole column groups");
    __shared__ float lse_of[kMaxSplits], weight[kMaxSplits];
    const int i = blockIdx.x, h = blockIdx.y, d = blockIdx.z * kCombineCols + threadIdx.x;
    for (int s = threadIdx.x; s < splits; s += kCombineCols)
        lse_of[s] = part_lse[(static_cast<long long>(s) * T + i) * kHeads + h];
    __syncthreads();
    float mx = -INFINITY;
    for (int s = 0; s < splits; ++s) mx = fmaxf(mx, lse_of[s]);
    for (int s = threadIdx.x; s < splits; s += kCombineCols)
        weight[s] = lse_of[s] == -INFINITY ? 0.f : exp2f(lse_of[s] - mx);
    __syncthreads();
    float num = 0.f, den = 0.f;
    for (int s = 0; s < splits; ++s) {
        if (lse_of[s] == -INFINITY) continue;
        num += weight[s] * part_o[((static_cast<long long>(s) * T + i) * kHeads + h) * D + d];
        den += weight[s];
    }
    out[(static_cast<long long>(i) * kHeads + h) * D + d] = __float2bfloat16(den > 0.f ? num / den : 0.f);
}

// The prompt-key list as attach_prompt_keys left it (FNV-1a over each row,
// first and count): key_rows was built from that list.
std::uint64_t prompt_keys_fingerprint(const std::vector<AttentionStep::PromptKeys>& keys) {
    std::uint64_t h = 1469598103934665603ull;
    auto mix = [&](std::uint64_t v) {
        for (int b = 0; b < 8; ++b) {
            h ^= (v >> (8 * b)) & 0xffu;
            h *= 1099511628211ull;
        }
    };
    for (const auto& pk : keys) {
        mix(static_cast<std::uint64_t>(pk.row));
        mix(static_cast<std::uint64_t>(pk.first));
        mix(static_cast<std::uint64_t>(pk.count));
    }
    return h;
}

void check_step(const AttentionStep& s, std::int64_t tokens) {
    for (const auto* t : {&s.positions, &s.rows, &s.visible_end})
        if (t->scalar_type() != torch::kInt32 || t->dim() != 1 || t->size(0) != tokens || !t->is_contiguous())
            throw std::invalid_argument("gemma4 attention: per-token metadata must be contiguous int32 [T]");
    if (s.page_tables.scalar_type() != torch::kInt32 || s.page_tables.dim() != 3 || s.page_tables.size(0) != 6
        || !s.page_tables.is_contiguous())
        throw std::invalid_argument("gemma4 attention: page tables must be contiguous int32 [6, rows, pages]");
    for (const auto* t : {&s.sliding_tiles, &s.global_tiles})
        if (t->defined() && (t->scalar_type() != torch::kInt32 || t->dim() != 2 || t->size(1) != 2 || !t->is_contiguous()))
            throw std::invalid_argument("gemma4 attention: query tiles must be contiguous int32 [n, 2]");
    if (s.prompt_keys.empty()) return;
    std::int64_t keys = 0;
    std::vector<bool> seen(static_cast<std::size_t>(s.page_tables.size(1)), false);
    for (const auto& pk : s.prompt_keys) {
        if (pk.row < 0 || pk.row >= s.page_tables.size(1) || pk.count < 1 || pk.count > s.page_tables.size(2) * kGlobalPage)
            throw std::invalid_argument("gemma4 attention: a prompt row's keys outside its table");
        if (seen[static_cast<std::size_t>(pk.row)]) throw std::invalid_argument("gemma4 attention: a prompt row twice");
        if (pk.first != keys) throw std::invalid_argument("gemma4 attention: prompt keys out of their scratch order");
        seen[static_cast<std::size_t>(pk.row)] = true;
        keys += pk.count;
    }
    if (keys > s.prompt_keys_max) throw std::invalid_argument("gemma4 attention: more prompt keys than the step allows");
    const auto& scratch = s.prompt_key_scratch;
    if (!scratch.defined() || scratch.scalar_type() != torch::kBFloat16 || scratch.dim() != 3
        || scratch.size(0) < s.prompt_keys_max || scratch.size(1) != kGlobalKv || scratch.size(2) != kGlobalD
        || !scratch.is_contiguous() || scratch.device() != s.page_tables.device())
        throw std::invalid_argument("gemma4 attention: prompt keys without their lane's scratch");
    // key_rows holds what attach_prompt_keys set for this very list.
    const auto& r = s.key_rows;
    if (!r.defined() || r.scalar_type() != torch::kInt32 || r.dim() != 2 || r.size(0) != 2
        || r.size(1) != s.page_tables.size(1) || !r.is_contiguous() || r.device() != s.page_tables.device()
        || s.key_rows_of != prompt_keys_fingerprint(s.prompt_keys))
        throw std::invalid_argument("gemma4 attention: prompt keys changed since attach_prompt_keys set key_rows");
}

void check_pool(const torch::Tensor& pool) {
    const auto dtype = pool.scalar_type();
    if ((dtype != torch::kBFloat16 && dtype != torch::kFloat8_e4m3fn && dtype != torch::kFloat8_e5m2) || pool.dim() != 3
        || pool.size(1) != kSlots || pool.size(2) != kRegion || !pool.is_contiguous())
        throw std::invalid_argument("gemma4 attention: pool must be contiguous bf16, fp8 e4m3fn or fp8 e5m2 [pages, 5, 65536]");
}

const __nv_bfloat16* bf(const torch::Tensor& t) { return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr<at::BFloat16>()); }
__nv_bfloat16* bf_mut(torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>()); }

// The pool's elements as its codec's (check_pool has seen its dtype).
template <class C>
const typename C::T* kv(const torch::Tensor& pool) { return static_cast<const typename C::T*>(pool.data_ptr()); }
template <class C>
typename C::T* kv_mut(torch::Tensor& pool) { return static_cast<typename C::T*>(pool.data_ptr()); }

// f called with the codec of the pool's dtype.
template <class Fn>
decltype(auto) with_codec(const torch::Tensor& pool, Fn&& f) {
    switch (pool.scalar_type()) {
    case torch::kFloat8_e4m3fn: return f(KvE4m3{});
    case torch::kFloat8_e5m2: return f(KvE5m2{});
    default: return f(KvBf16{});
    }
}

// Keys a KV tile, by kernel: decode and prompt, sliding and global.
constexpr int kSlidingDecodeN = 32, kSlidingPromptN = 32, kGlobalDecodeN = 16, kGlobalPromptN = 32;
// The most shared memory any of the four kernels takes.
constexpr int kMaxSmem = std::max({Flash<false, 1, kSlidingDecodeN>::SMEM,
                                   Flash<false, kSlidingTileTokens, kSlidingPromptN>::SMEM,
                                   Flash<true, 1, kGlobalDecodeN>::SMEM,
                                   Flash<true, kGlobalTileTokens, kGlobalPromptN>::SMEM});

// Splits of each tile's key range so the launch fills the card's two blocks
// an SM (the decode kernels' shared memory allows two) once, never past it:
// rounded up, four conversations' 32 sliding (token, head) blocks took 6
// splits, 192 blocks for 168 places, and the 24 left over ran as a second
// wave. (A card's split counts depend on its SM count: on the 3090 Ti's 84
// one conversation's are the same either way; on a 5090's 170, sliding is
// 42 rounded down where it was 43.)
int splits_for(std::int64_t blocks) {
    const std::int64_t target = 2 * at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    if (blocks >= target) return 1;
    return static_cast<int>(std::min<std::int64_t>(kMaxSplits, target / blocks));
}

template <bool kGlobal, int MT, int N, class C>
void launch_flash(FlashArgs a, std::int64_t tiles) {
    using F = Flash<kGlobal, MT, N, kPrefetches<kGlobal, MT, C>>;   // (the kernel's own shape)
    // The shared-memory opt-in is per card: set once on each.
    static std::atomic<std::uint64_t> configured{0};
    const int device = a.device;
    if (device < 0 || device >= 64) throw std::out_of_range("gemma4 attention: card index outside 0-63");
    if (!(configured.load(std::memory_order_acquire) & (1ull << device))) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(flash_kernel<kGlobal, MT, N, C>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            F::SMEM));
        configured.fetch_or(1ull << device, std::memory_order_acq_rel);
    }
    flash_kernel<kGlobal, MT, N, C><<<dim3(static_cast<unsigned>(tiles), F::KV, static_cast<unsigned>(a.splits)),
                                      F::THREADS, F::SMEM, at::cuda::getCurrentCUDAStream()>>>(a);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Decode steps (no tiles: one token each) and prompt steps (tiles of MT tokens).
template <bool kGlobal, int kDecodeN, int kPromptMT, int kPromptN, class C>
torch::Tensor flash(const torch::Tensor& q, const torch::Tensor& pool, int group, int slot, const AttentionStep& step,
                    int window, const torch::Tensor& k_norm, const torch::Tensor& inv_freq) {
    constexpr int D = kGlobal ? kGlobalD : kSlidingD;
    constexpr int KV = kGlobal ? kGlobalKv : kSlidingKv;
    const auto T = q.size(0);
    auto out = torch::empty_like(q);
    if (T == 0) return out;
    const auto& tiles = kGlobal ? step.global_tiles : step.sliding_tiles;
    const std::int64_t n = tiles.defined() ? tiles.size(0) : T;
    FlashArgs a{};
    a.q = bf(q);
    a.pool = pool.data_ptr();
    a.positions = step.positions.data_ptr<int>();
    a.rows = step.rows.data_ptr<int>();
    a.visible_end = step.visible_end.data_ptr<int>();
    a.tables = step.page_tables.data_ptr<int>();
    a.tiles = tiles.defined() ? tiles.data_ptr<int>() : nullptr;
    a.k_norm = kGlobal ? bf(k_norm) : nullptr;
    a.inv_freq = kGlobal ? inv_freq.data_ptr<float>() : nullptr;
    a.T = static_cast<int>(T);
    a.group = group;
    a.slot = slot;
    a.table_rows = static_cast<int>(step.page_tables.size(1));
    a.table_pages = static_cast<int>(step.page_tables.size(2));
    a.window = window;
    a.device = q.device().index();
    a.splits = splits_for(n * KV);
    // A global prompt step forms its prompt rows' keys once (form_keys_kernel)
    // for the tiles to copy, each row's at its `first` (step.key_rows holds
    // the same offsets and the counts, for the kernel: check_step).
    torch::Tensor keys;
    if (kGlobal && tiles.defined() && !step.prompt_keys.empty()) {
        const auto& last = step.prompt_keys.back();
        TORCH_CHECK(q.scalar_type() == torch::kBFloat16, "gemma4 attention: prompt keys are formed in bf16");
        keys = step.prompt_key_scratch.narrow(0, 0, last.first + last.count);   // (check_step: within it)
        for (const auto& pk : step.prompt_keys) {
            form_keys_kernel<C><<<dim3(static_cast<unsigned>(pk.count), kGlobalKv), kGlobalD / 2, 0,
                                  at::cuda::getCurrentCUDAStream()>>>(
                kv<C>(pool), slot, a.tables + static_cast<long long>(pk.row) * a.table_pages, a.k_norm, a.inv_freq,
                bf_mut(keys) + pk.first * kGlobalKv * kGlobalD);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        a.keys = bf(keys);
        a.key_offsets = step.key_rows.data_ptr<int>();
        a.key_counts = a.key_offsets + a.table_rows;
    }
    torch::Tensor part_o, part_lse;
    if (a.splits > 1) {
        part_o = torch::empty({a.splits, T, kHeads, D}, q.options().dtype(torch::kFloat32));
        part_lse = torch::empty({a.splits, T, kHeads}, q.options().dtype(torch::kFloat32));
        a.part_o = part_o.data_ptr<float>();
        a.part_lse = part_lse.data_ptr<float>();
    } else {
        a.out = bf_mut(out);
    }
    if (tiles.defined()) launch_flash<kGlobal, kPromptMT, kPromptN, C>(a, n);
    else launch_flash<kGlobal, 1, kDecodeN, C>(a, n);
    if (a.splits > 1) {
        // (the merge's shared arrays hold kMaxSplits parts)
        TORCH_CHECK(a.splits <= kMaxSplits, "gemma4 attention: more splits than the merge holds");
        combine_kernel<D><<<dim3(static_cast<unsigned>(T), kHeads, D / kCombineCols), kCombineCols, 0,
                            at::cuda::getCurrentCUDAStream()>>>(bf_mut(out), a.part_o, a.part_lse, a.splits, a.T);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

void check_sliding(const torch::Tensor& q, const torch::Tensor& pool, const AttentionStep& step) {
    const auto T = q.size(0);
    check_pool(pool);
    check_step(step, T);
    if (q.sizes() != torch::IntArrayRef({T, kHeads, kSlidingD}) || !q.is_contiguous() || q.scalar_type() != torch::kBFloat16)
        throw std::invalid_argument("gemma4 attention: sliding q must be contiguous bf16 [T, 16, 256]");
}

void check_global(const torch::Tensor& q, const torch::Tensor& pool, const torch::Tensor& k_norm,
                  const torch::Tensor& inv_freq, const AttentionStep& step) {
    const auto T = q.size(0);
    check_pool(pool);
    check_step(step, T);
    if (q.sizes() != torch::IntArrayRef({T, kHeads, kGlobalD}) || !q.is_contiguous() || q.scalar_type() != torch::kBFloat16)
        throw std::invalid_argument("gemma4 attention: global q must be contiguous bf16 [T, 16, 512]");
    if (k_norm.scalar_type() != torch::kBFloat16 || k_norm.numel() != kGlobalD || !k_norm.is_contiguous()
        || inv_freq.scalar_type() != torch::kFloat32 || inv_freq.numel() != kGlobalD / 2 || !inv_freq.is_contiguous())
        throw std::invalid_argument("gemma4 attention: k_norm must be bf16 [512] and inv_freq fp32 [256]");
}

}  // namespace

torch::Tensor norm_rope(const torch::Tensor& x, const torch::Tensor& weight, const torch::Tensor& positions,
                        const torch::Tensor& inv_freq, double eps) {
    if (x.dim() != 3 || x.scalar_type() != torch::kBFloat16 || !x.is_cuda())
        throw std::invalid_argument("gemma4 norm_rope: x must be bf16 [T, heads, D] on the card");
    const auto T = x.size(0), H = x.size(1), D = x.size(2);
    if (D != 256 && D != 512) throw std::invalid_argument("gemma4 norm_rope: head width must be 256 or 512");
    if (positions.scalar_type() != torch::kInt64 || positions.numel() != T || inv_freq.scalar_type() != torch::kFloat32
        || inv_freq.numel() != D / 2)
        throw std::invalid_argument("gemma4 norm_rope: positions int64 [T] and inv_freq fp32 [D/2] expected");
    if (weight.defined() && (weight.scalar_type() != torch::kBFloat16 || weight.numel() != D))
        throw std::invalid_argument("gemma4 norm_rope: weight must be bf16 [D]");
    if (positions.device() != x.device() || inv_freq.device() != x.device()
        || (weight.defined() && weight.device() != x.device()))
        throw std::invalid_argument("gemma4 norm_rope: every tensor must be on x's card");
    // (one block a row; gridDim.x holds 2^31 - 1)
    if (T * H > std::numeric_limits<int>::max())
        throw std::invalid_argument("gemma4 norm_rope: too many rows");
    const auto xc = x.contiguous(), pc = positions.contiguous(), fc = inv_freq.contiguous();
    const auto wc = weight.defined() ? weight.contiguous() : weight;
    auto out = torch::empty_like(xc);
    if (T * H == 0) return out;
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    const auto* wp = wc.defined() ? bf(wc) : nullptr;
    if (D == 256)
        norm_rope_kernel<256><<<static_cast<unsigned>(T * H), 256, 0, stream>>>(bf(xc), wp, pc.data_ptr<std::int64_t>(),
            fc.data_ptr<float>(), bf_mut(out), static_cast<int>(H), static_cast<float>(eps));
    else
        norm_rope_kernel<512><<<static_cast<unsigned>(T * H), 256, 0, stream>>>(bf(xc), wp, pc.data_ptr<std::int64_t>(),
            fc.data_ptr<float>(), bf_mut(out), static_cast<int>(H), static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

bool attention_tensor_cores_supported(const torch::Device& device) {
    if (!device.is_cuda()) return false;
    const auto* props = at::cuda::getDeviceProperties(device.index());
    return props->major >= 8 && props->sharedMemPerBlockOptin >= static_cast<std::size_t>(kMaxSmem);
}

torch::Tensor prompt_key_scratch(std::int64_t max_keys, const torch::Device& device) {
    if (max_keys < 1) throw std::invalid_argument("gemma4 attention: a prompt-key scratch holds a key at least");
    return torch::empty({max_keys, kGlobalKv, kGlobalD}, torch::TensorOptions().dtype(torch::kBFloat16).device(device));
}

void attach_prompt_keys(AttentionStep& step, std::vector<std::array<std::int64_t, 3>> candidates,
                        const torch::Tensor& scratch, std::int64_t rows, const torch::Device& device) {
    static_assert(kPromptKeyBytes == kGlobalKv * kGlobalD * 2, "a formed key is 2 heads of 512 bf16");
    if (!scratch.defined() || scratch.dim() != 3)
        throw std::invalid_argument("gemma4 attention: prompt keys are formed only into a lane's scratch");
    const auto max_keys = scratch.size(0);
    // Only a row of two query tiles or more gains (one tile forms its keys
    // once either way); the most work saved first, (tiles - 1) x keys, so a
    // short part deep in a long conversation never crowds out a long one.
    candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
                                    [](const auto& c) { return c[2] <= kGlobalTileTokens; }),
                     candidates.end());
    const auto saved = [](const std::array<std::int64_t, 3>& c) {
        return ((c[2] + kGlobalTileTokens - 1) / kGlobalTileTokens - 1) * c[1];
    };
    std::stable_sort(candidates.begin(), candidates.end(), [&](const auto& x, const auto& y) { return saved(x) > saved(y); });
    step.prompt_keys.clear();
    step.prompt_keys_max = max_keys;
    step.prompt_key_scratch = scratch;
    step.key_rows = torch::Tensor();
    std::vector<std::int32_t> host(static_cast<std::size_t>(2 * rows), 0);
    std::fill(host.begin(), host.begin() + rows, -1);
    std::int64_t total = 0;
    for (const auto& [row, keys, tokens] : candidates) {
        if (row < 0 || row >= rows || total + keys > max_keys) continue;
        host[static_cast<std::size_t>(row)] = static_cast<std::int32_t>(total);
        host[static_cast<std::size_t>(rows + row)] = static_cast<std::int32_t>(keys);
        step.prompt_keys.push_back({static_cast<int>(row), total, keys});
        total += keys;
    }
    step.key_rows_of = prompt_keys_fingerprint(step.prompt_keys);
    // (from pageable memory: staged before the call returns; on the current
    // stream, the step's)
    if (!step.prompt_keys.empty())
        step.key_rows = torch::from_blob(host.data(), {2, rows}, torch::kInt32).to(device, true);
}

std::vector<std::int32_t> attention_tiles(const std::vector<std::pair<std::int32_t, std::int32_t>>& runs, int per_tile) {
    std::vector<std::int32_t> tiles;
    for (const auto& [first, count] : runs)
        for (std::int32_t at = 0; at < count; at += per_tile) {
            tiles.push_back(first + at);
            tiles.push_back(std::min(per_tile, count - at));
        }
    return tiles;
}

namespace {

// The checks both prologues share: the projections' rows, the norms, the
// positions and the RoPE table.
void check_prologue(const torch::Tensor& qp, const torch::Tensor& kp, const torch::Tensor& q_norm,
                    const torch::Tensor& positions64, const torch::Tensor& inv_freq, int D, int KV) {
    const auto T = qp.size(0);
    const auto rows_like = [&](const torch::Tensor& t, std::int64_t width) {
        return t.dim() == 2 && t.size(0) == T && t.size(1) == width && t.scalar_type() == torch::kBFloat16
            && t.is_contiguous() && t.device() == qp.device();
    };
    if (!qp.is_cuda() || !rows_like(qp, kHeads * D) || !rows_like(kp, KV * D))
        throw std::invalid_argument("gemma4 attention prologue: q and k projections must be contiguous bf16 [T, heads * D]");
    if (q_norm.scalar_type() != torch::kBFloat16 || q_norm.numel() != D || !q_norm.is_contiguous()
        || q_norm.device() != qp.device())
        throw std::invalid_argument("gemma4 attention prologue: q_norm must be bf16 [D] on the card");
    if (positions64.scalar_type() != torch::kInt64 || positions64.numel() != T || positions64.device() != qp.device()
        || !positions64.is_contiguous() || inv_freq.scalar_type() != torch::kFloat32 || inv_freq.numel() != D / 2
        || !inv_freq.is_contiguous() || inv_freq.device() != qp.device())
        throw std::invalid_argument("gemma4 attention prologue: positions int64 [T] and inv_freq fp32 [D/2] on the card");
}

}  // namespace

torch::Tensor sliding_prologue(const torch::Tensor& qp, const torch::Tensor& kp, const torch::Tensor& vp,
                               const torch::Tensor& q_norm, const torch::Tensor& k_norm, const torch::Tensor& positions64,
                               const torch::Tensor& inv_freq, double eps, torch::Tensor& pool, int group, int slot,
                               const AttentionStep& step) {
    check_prologue(qp, kp, q_norm, positions64, inv_freq, kSlidingD, kSlidingKv);
    const auto T = qp.size(0);
    if (vp.sizes() != kp.sizes() || vp.scalar_type() != torch::kBFloat16 || !vp.is_contiguous() || vp.device() != qp.device())
        throw std::invalid_argument("gemma4 attention prologue: the v projection must be shaped as k");
    if (k_norm.scalar_type() != torch::kBFloat16 || k_norm.numel() != kSlidingD || !k_norm.is_contiguous()
        || k_norm.device() != qp.device())
        throw std::invalid_argument("gemma4 attention prologue: k_norm must be bf16 [256] on the card");
    check_pool(pool);
    check_step(step, T);
    auto q = torch::empty({T, kHeads, kSlidingD}, qp.options());
    if (T == 0) return q;
    const c10::cuda::CUDAGuard guard(qp.device());
    with_codec(pool, [&](auto codec) {
        using C = decltype(codec);
        prologue_kernel<false, C><<<dim3(static_cast<unsigned>(T), kHeads + 2 * kSlidingKv), 256, 0,
                                    at::cuda::getCurrentCUDAStream()>>>(
            bf(qp), bf(kp), bf(vp), bf(q_norm), bf(k_norm), positions64.data_ptr<std::int64_t>(),
            inv_freq.data_ptr<float>(), bf_mut(q), kv_mut<C>(pool), group, slot, step.positions.data_ptr<int>(),
            step.rows.data_ptr<int>(), step.page_tables.data_ptr<int>(), static_cast<int>(step.page_tables.size(1)),
            static_cast<int>(step.page_tables.size(2)), static_cast<float>(eps));
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return q;
}

torch::Tensor global_prologue(const torch::Tensor& qp, const torch::Tensor& kp, const torch::Tensor& q_norm,
                              const torch::Tensor& positions64, const torch::Tensor& inv_freq, double eps,
                              torch::Tensor& pool, int slot, const AttentionStep& step) {
    check_prologue(qp, kp, q_norm, positions64, inv_freq, kGlobalD, kGlobalKv);
    const auto T = qp.size(0);
    check_pool(pool);
    check_step(step, T);
    auto q = torch::empty({T, kHeads, kGlobalD}, qp.options());
    if (T == 0) return q;
    const c10::cuda::CUDAGuard guard(qp.device());
    with_codec(pool, [&](auto codec) {
        using C = decltype(codec);
        prologue_kernel<true, C><<<dim3(static_cast<unsigned>(T), kHeads + kGlobalKv), 256, 0,
                                   at::cuda::getCurrentCUDAStream()>>>(
            bf(qp), bf(kp), nullptr, bf(q_norm), nullptr, positions64.data_ptr<std::int64_t>(),
            inv_freq.data_ptr<float>(), bf_mut(q), kv_mut<C>(pool), 0, slot, step.positions.data_ptr<int>(),
            step.rows.data_ptr<int>(), step.page_tables.data_ptr<int>(), static_cast<int>(step.page_tables.size(1)),
            static_cast<int>(step.page_tables.size(2)), static_cast<float>(eps));
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return q;
}

void kv_write_sliding(torch::Tensor& pool, int group, int slot, const torch::Tensor& k, const torch::Tensor& v,
                      const AttentionStep& step) {
    const auto T = k.size(0);
    check_pool(pool);
    check_step(step, T);
    if (k.sizes() != torch::IntArrayRef({T, kSlidingKv, kSlidingD}) || v.sizes() != k.sizes()
        || !k.is_contiguous() || !v.is_contiguous() || k.scalar_type() != torch::kBFloat16 || v.scalar_type() != torch::kBFloat16)
        throw std::invalid_argument("gemma4 attention: sliding k/v must be contiguous bf16 [T, 8, 256]");
    if (T == 0) return;
    const c10::cuda::CUDAGuard guard(pool.device());
    with_codec(pool, [&](auto codec) {
        using C = decltype(codec);
        write_sliding_kernel<C><<<static_cast<unsigned>(T), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            kv_mut<C>(pool), group, slot, bf(k), bf(v), step.positions.data_ptr<int>(), step.rows.data_ptr<int>(),
            step.page_tables.data_ptr<int>(), static_cast<int>(step.page_tables.size(1)),
            static_cast<int>(step.page_tables.size(2)));
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void kv_write_global(torch::Tensor& pool, int slot, const torch::Tensor& n, const AttentionStep& step) {
    const auto T = n.size(0);
    check_pool(pool);
    check_step(step, T);
    if (n.sizes() != torch::IntArrayRef({T, kGlobalKv, kGlobalD}) || !n.is_contiguous() || n.scalar_type() != torch::kBFloat16)
        throw std::invalid_argument("gemma4 attention: global n must be contiguous bf16 [T, 2, 512]");
    if (T == 0) return;
    const c10::cuda::CUDAGuard guard(pool.device());
    with_codec(pool, [&](auto codec) {
        using C = decltype(codec);
        write_global_kernel<C><<<static_cast<unsigned>(T), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            kv_mut<C>(pool), slot, bf(n), step.positions.data_ptr<int>(), step.rows.data_ptr<int>(),
            step.page_tables.data_ptr<int>(), static_cast<int>(step.page_tables.size(1)),
            static_cast<int>(step.page_tables.size(2)));
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor attention_sliding(const torch::Tensor& q, const torch::Tensor& pool, int group, int slot,
                                const AttentionStep& step, int window) {
    check_sliding(q, pool, step);
    if (!attention_tensor_cores_supported(q.device())) return attention_sliding_reference(q, pool, group, slot, step, window);
    const c10::cuda::CUDAGuard guard(pool.device());
    return with_codec(pool, [&](auto codec) {
        return flash<false, kSlidingDecodeN, kSlidingTileTokens, kSlidingPromptN, decltype(codec)>(
            q, pool, group, slot, step, window, torch::Tensor(), torch::Tensor());
    });
}

torch::Tensor attention_global(const torch::Tensor& q, const torch::Tensor& pool, int slot,
                               const torch::Tensor& k_norm, const torch::Tensor& inv_freq,
                               const AttentionStep& step) {
    check_global(q, pool, k_norm, inv_freq, step);
    if (!attention_tensor_cores_supported(q.device())) return attention_global_reference(q, pool, slot, k_norm, inv_freq, step);
    const c10::cuda::CUDAGuard guard(pool.device());
    return with_codec(pool, [&](auto codec) {
        return flash<true, kGlobalDecodeN, kGlobalTileTokens, kGlobalPromptN, decltype(codec)>(q, pool, 0, slot, step, 0,
                                                                                              k_norm, inv_freq);
    });
}

torch::Tensor attention_sliding_reference(const torch::Tensor& q, const torch::Tensor& pool, int group, int slot,
                                          const AttentionStep& step, int window) {
    check_sliding(q, pool, step);
    const auto T = q.size(0);
    auto out = torch::empty_like(q);
    if (T == 0) return out;
    const c10::cuda::CUDAGuard guard(pool.device());
    with_codec(pool, [&](auto codec) {
        using C = decltype(codec);
        reference_kernel<false, C><<<dim3(static_cast<unsigned>(T), kHeads), 32 * kWarps, 0,
                                     at::cuda::getCurrentCUDAStream()>>>(
            bf_mut(out), bf(q), kv<C>(pool), group, slot, step.positions.data_ptr<int>(), step.rows.data_ptr<int>(),
            step.visible_end.data_ptr<int>(), step.page_tables.data_ptr<int>(), static_cast<int>(step.page_tables.size(1)),
            static_cast<int>(step.page_tables.size(2)), window, nullptr, nullptr);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor attention_global_reference(const torch::Tensor& q, const torch::Tensor& pool, int slot,
                                         const torch::Tensor& k_norm, const torch::Tensor& inv_freq,
                                         const AttentionStep& step) {
    check_global(q, pool, k_norm, inv_freq, step);
    const auto T = q.size(0);
    auto out = torch::empty_like(q);
    if (T == 0) return out;
    const c10::cuda::CUDAGuard guard(pool.device());
    with_codec(pool, [&](auto codec) {
        using C = decltype(codec);
        reference_kernel<true, C><<<dim3(static_cast<unsigned>(T), kHeads), 32 * kWarps, 0,
                                    at::cuda::getCurrentCUDAStream()>>>(
            bf_mut(out), bf(q), kv<C>(pool), 0, slot, step.positions.data_ptr<int>(), step.rows.data_ptr<int>(),
            step.visible_end.data_ptr<int>(), step.page_tables.data_ptr<int>(), static_cast<int>(step.page_tables.size(1)),
            static_cast<int>(step.page_tables.size(2)), 0, bf(k_norm), inv_freq.data_ptr<float>());
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor kv_widen(const torch::Tensor& elements) {
    const auto dtype = elements.scalar_type();
    if ((dtype != torch::kBFloat16 && dtype != torch::kFloat8_e4m3fn && dtype != torch::kFloat8_e5m2) || !elements.is_cuda()
        || !elements.is_contiguous())
        throw std::invalid_argument("gemma4 kv_widen: elements must be contiguous bf16, fp8 e4m3fn or fp8 e5m2 on the card");
    auto out = torch::empty(elements.sizes(), elements.options().dtype(torch::kBFloat16));
    const long long n = elements.numel();
    if (n == 0) return out;
    const c10::cuda::CUDAGuard guard(elements.device());
    with_codec(elements, [&](auto codec) {
        using C = decltype(codec);
        widen_kernel<C><<<static_cast<unsigned>(std::min<long long>((n + 255) / 256, 4096)), 256, 0,
                          at::cuda::getCurrentCUDAStream()>>>(kv<C>(elements), bf_mut(out), n);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace foxburrow::gemma4
