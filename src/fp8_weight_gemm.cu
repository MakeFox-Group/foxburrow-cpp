// Fused fp8-weight × bf16-activation GEMM for SDXL UNet Linears.
//
// Workload shape: Y[M, N] = X[M, K] @ W[N, K].T + bias[N].
//   X, bias, Y: __nv_bfloat16
//   W:          __nv_fp8_e4m3 (e4m3fn) — half the HBM bytes of bf16
//
// Why hand-rolled: at the B=1 SDXL workload, the matmul is memory-bandwidth
// bound on the weight stream. Reading the weight as fp8 instead of bf16
// halves HBM bytes per matmul — the actual mathematical work runs on
// bf16 tensor cores at full rate after a cheap in-register cast.
//
// Layout
// ------
//   Block tile : BM × BN = 64 × 64 of C (= Y).
//   K-step     : BK = 32. K is sliced into BK-sized chunks.
//   Warps      : 4 per block (2 row-tiles × 2 col-tiles), one (32,32) C
//                sub-tile per warp.
//   MMA        : m16n16k16 bf16 (sm_80+). Per warp: 2×2 fragments over
//                the warp sub-tile, with 2 K-fragments per BK iter.
//   Accumulate : fp32 (precision-safe for 20-step diffusion).
//
// Memory traffic per K iter (BK=32):
//   • A (bf16) global → smem      : 64 × 32 × 2 B = 4 KB  (cp.async-grade)
//   • W (fp8)  global → smem      : 64 × 32 × 1 B = 2 KB
//   • W (smem) fp8 → bf16 in smem : 4 KB write (one full pass)
// Followed by 2 WMMA k-fragments per warp.
//
// Tail handling
// -------------
// M (= token count) can be < BM at deep UNet levels (cfg=2 × 30 tokens at
// the mid-block). Block walks all 64 rows; out-of-range loads return zero
// and the WMMA harmlessly accumulates 0×anything. N is enforced multiple-
// of-64 (every SDXL Linear satisfies this), so we don't pay tail overhead
// on the column dim.
//
// Not pipelined (yet)
// -------------------
// A 3-stage cp.async pipeline would hide the dequant pass behind the next
// K iter's HBM fetch. Skipped here to keep the first cut auditable; the
// single-stage version is already memory-bandwidth bound on the W load
// because that's the whole point of fp8.

#include "foxburrow/fp8_weight_gemm.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <cstdint>

#include <spdlog/spdlog.h>

namespace foxburrow {

namespace {

using namespace nvcuda;

// Trait to map at::ScalarType → CUDA type used in the kernel.
template <typename T> struct WmmaTrait;
template <> struct WmmaTrait<__nv_bfloat16> {
    static __device__ __forceinline__ __nv_bfloat16 from_float(float f) {
        return __float2bfloat16(f);
    }
    static __device__ __forceinline__ float to_float(__nv_bfloat16 v) {
        return __bfloat162float(v);
    }
};
template <> struct WmmaTrait<__half> {
    static __device__ __forceinline__ __half from_float(float f) {
        return __float2half(f);
    }
    static __device__ __forceinline__ float to_float(__half v) {
        return __half2float(v);
    }
};

constexpr int BM    = 64;
constexpr int BN    = 64;
constexpr int BK    = 32;
constexpr int MMA_M = 16;
constexpr int MMA_N = 16;
constexpr int MMA_K = 16;
constexpr int WARP_M = 32;
constexpr int WARP_N = 32;
constexpr int WARPS_M = BM / WARP_M;            // 2
constexpr int WARPS_N = BN / WARP_N;            // 2
constexpr int NUM_WARPS = WARPS_M * WARPS_N;    // 4
constexpr int THREADS = NUM_WARPS * 32;         // 128
constexpr int MMAS_M = WARP_M / MMA_M;          // 2 — MMAs per warp along M
constexpr int MMAS_N = WARP_N / MMA_N;          // 2 — MMAs per warp along N
constexpr int K_FRAGS = BK / MMA_K;             // 2 — K-fragments per BK iter

// FragA / FragB depend on activation dtype (T): bf16 OR fp16 (both have
// hardware tensor-core MMA on sm_80+). Templated below.
template <typename T>
using FragA_t = wmma::fragment<wmma::matrix_a, MMA_M, MMA_N, MMA_K,
                                T, wmma::row_major>;
template <typename T>
using FragB_t = wmma::fragment<wmma::matrix_b, MMA_M, MMA_N, MMA_K,
                                T, wmma::col_major>;
using FragC   = wmma::fragment<wmma::accumulator, MMA_M, MMA_N, MMA_K, float>;

// ---- cp.async helpers (sm_80+) ------------------------------------------
// 16-byte global → shared async copy. The .cg variant bypasses L1 (we
// don't reuse), reducing tag-table pressure. The issuing thread is NOT
// stalled — work queues on the copy hardware and runs in parallel.
__device__ __forceinline__ void cp_async_16(void* dst_smem,
                                            const void* src_gmem)
{
    const uint32_t s = __cvta_generic_to_shared(dst_smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(s), "l"(src_gmem));
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n");
}
// Wait until at most N commit-groups are still in flight (0 = all done).
// The argument must be a literal; templated so we can pass an int constant.
template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

template <typename T>
__global__ __launch_bounds__(THREADS)
void fp8_weight_gemm_kernel(
    const T*             __restrict__ X,    // [M, K]
    const __nv_fp8_e4m3* __restrict__ W,    // [N, K]
    const T*             __restrict__ bias, // [N] or nullptr
    T*                   __restrict__ Y,    // [M, N]
    int M, int N, int K,
    float scale)
{
    const int bm  = blockIdx.y * BM;
    const int bn  = blockIdx.x * BN;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int wm   = warp / WARPS_N;   // 0..WARPS_M-1
    const int wn   = warp % WARPS_N;   // 0..WARPS_N-1

    // Double-buffered smem. While buf[cur] is being WMMA'd, buf[next]
    // streams in via cp.async on the copy hardware — that's the win.
    //
    //   A_smem    [2][BM*BK]  : 2 × 64 × 32 × sizeof(T) =  8 KB (T=bf16/fp16)
    //   W_fp8_smem[2][BN*BK]  : 2 × 64 × 32 × 1         =  4 KB (raw fp8)
    //   W_smem    [2][BN*BK]  : 2 × 64 × 32 × sizeof(T) =  8 KB (post-dequant)
    //                                                    ───────
    //                                                     20 KB during K loop
    //   C_smem (later)        : BM × BN × 4             = 16 KB (post-loop)
    __shared__ __align__(16) T              A_smem    [2][BM * BK];
    __shared__ __align__(16) __nv_fp8_e4m3  W_fp8_smem[2][BN * BK];
    __shared__ __align__(16) T              W_smem    [2][BN * BK];

    using FragA = FragA_t<T>;
    using FragB = FragB_t<T>;

    // Fragment accumulators initialized to zero.
    FragC C_frag[MMAS_M][MMAS_N];
    #pragma unroll
    for (int mi = 0; mi < MMAS_M; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < MMAS_N; ++ni) {
            wmma::fill_fragment(C_frag[mi][ni], 0.0f);
        }
    }

    // Vectorised cp.async issue counts.
    //   A tile = BM × BK × sizeof(T) bytes. T = bf16/fp16 → sizeof(T) = 2.
    //            For BM=BK=64,32 → 4096 B → 128 thr × 16 B × 2 issues each.
    //   W tile = BN × BK × 1 (fp8) = 2048 B → 128 thr × 16 B × 1 issue each.
    constexpr int kA_BYTES   = BM * BK * (int)sizeof(T);
    constexpr int kW_BYTES   = BN * BK * 1;
    constexpr int kA_ISSUES  = kA_BYTES / (THREADS * 16);
    constexpr int kW_ISSUES  = kW_BYTES / (THREADS * 16);
    constexpr int kA_ELEMS16 = 16 / (int)sizeof(T);      // elems per 16-B load
    constexpr int kA_CHUNKS_PER_ROW = BK / kA_ELEMS16;   // 16-B chunks per A row
    constexpr int kW_CHUNKS_PER_ROW = BK / 16;           // 16-B chunks per W row (16 fp8/chunk)
    static_assert(kA_ISSUES * THREADS * 16 == kA_BYTES, "A tile not 16-B aligned for 128T");
    static_assert(kW_ISSUES * THREADS * 16 == kW_BYTES, "W tile not 16-B aligned for 128T");

    // Issue cp.async loads for tile (k0) into smem buffer `buf`.
    // Stays on the same warp; cp.async runs on the copy hardware in
    // parallel with whatever the issuing warp does next.
    auto issue_loads = [&](int buf, int k0) {
        #pragma unroll
        for (int i = 0; i < kA_ISSUES; ++i) {
            const int chunk = tid + i * THREADS;
            const int row = chunk / kA_CHUNKS_PER_ROW;
            const int col = (chunk % kA_CHUNKS_PER_ROW) * kA_ELEMS16;
            const int gr  = bm + row;
            const int gc  = k0 + col;
            T* dst = &A_smem[buf][row * BK + col];
            if (gr < M) {  // K-tail unreachable (K % BK == 0 enforced)
                cp_async_16(dst, &X[gr * K + gc]);
            } else {
                // M-tail zero-fill (rare; deepest UNet block with cfg=2
                // has M=60 < BM=64 so 4 zero rows).
                #pragma unroll
                for (int e = 0; e < kA_ELEMS16; ++e) {
                    dst[e] = WmmaTrait<T>::from_float(0.0f);
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < kW_ISSUES; ++i) {
            const int chunk = tid + i * THREADS;
            const int row = chunk / kW_CHUNKS_PER_ROW;
            const int col = (chunk % kW_CHUNKS_PER_ROW) * 16;
            const int gr  = bn + row;
            const int gc  = k0 + col;
            __nv_fp8_e4m3* dst = &W_fp8_smem[buf][row * BK + col];
            // N is guaranteed % BN == 0 by the host check; just cp.async.
            cp_async_16(dst, &W[gr * K + gc]);
        }
        cp_async_commit();
    };

    // Dequant W_fp8_smem[buf] → W_smem[buf] (fp8 → T, scale folded in).
    // Each thread converts 16 contiguous elements per pass.
    auto dequant_w = [&](int buf) {
        constexpr int kElemsPerThread = (BN * BK) / THREADS;   // 16
        #pragma unroll
        for (int i = 0; i < kElemsPerThread; ++i) {
            const int idx = tid * kElemsPerThread + i;
            const int row = idx / BK;
            const int col = idx % BK;
            const float f =
                static_cast<float>(W_fp8_smem[buf][row * BK + col]) * scale;
            W_smem[buf][row * BK + col] = WmmaTrait<T>::from_float(f);
        }
    };

    // WMMA on buf: 2 K-fragments × MMAS_M × MMAS_N MMAs per warp.
    auto wmma_compute = [&](int buf) {
        FragA A_frag[MMAS_M];
        FragB B_frag[MMAS_N];
        #pragma unroll
        for (int kf = 0; kf < K_FRAGS; ++kf) {
            const int kk = kf * MMA_K;
            #pragma unroll
            for (int mi = 0; mi < MMAS_M; ++mi) {
                wmma::load_matrix_sync(A_frag[mi],
                    &A_smem[buf][(wm * WARP_M + mi * MMA_M) * BK + kk], BK);
            }
            #pragma unroll
            for (int ni = 0; ni < MMAS_N; ++ni) {
                wmma::load_matrix_sync(B_frag[ni],
                    &W_smem[buf][(wn * WARP_N + ni * MMA_N) * BK + kk], BK);
            }
            #pragma unroll
            for (int mi = 0; mi < MMAS_M; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < MMAS_N; ++ni) {
                    wmma::mma_sync(C_frag[mi][ni], A_frag[mi],
                                   B_frag[ni], C_frag[mi][ni]);
                }
            }
        }
    };

    // ---- Pipelined K loop ------------------------------------------------
    // Prologue: load tile 0 into buf 0, dequant, then the main loop kicks
    // off tile 1's prefetch and overlaps it with tile 0's WMMA.
    const int K_ITERS = K / BK;
    issue_loads(/*buf*/0, /*k0*/0);
    cp_async_wait_group<0>();
    __syncthreads();
    dequant_w(0);
    __syncthreads();

    int cur = 0;
    for (int k = 0; k < K_ITERS - 1; ++k) {
        const int next = 1 - cur;
        // Prefetch tile k+1 (non-blocking; copy hardware works in parallel).
        issue_loads(next, (k + 1) * BK);
        // Crunch tile k on the data already in W_smem[cur].
        wmma_compute(cur);
        // Now sync on the prefetch we just issued and dequant it.
        cp_async_wait_group<0>();
        __syncthreads();
        dequant_w(next);
        __syncthreads();
        cur = next;
    }

    // Tail: WMMA on the last buffered tile, no successor to prefetch.
    wmma_compute(cur);
    __syncthreads();

    // ---- Store fp32 accumulator to smem, then convert + write Y ----
    // Reuse the same smem region — the K loop is done so A/W tiles are
    // dead. A 16 KB float scratch fits in BM*BK*2B + BN*BK*1B + BN*BK*2B =
    // 4 + 2 + 4 = 10 KB; we need 16 KB, so spill onto the W_bf16 region
    // *and* the union of A + W_fp8 (which are contiguous in launch order
    // because we declared them next to each other in the kernel body).
    //
    // Easier: use a separate static smem buffer the host already
    // accounts for. Total static smem this kernel uses: 4 + 2 + 4 + 16 =
    // 26 KB — well below the 48 KB default limit.
    __shared__ __align__(16) float C_smem[BM * BN];

    #pragma unroll
    for (int mi = 0; mi < MMAS_M; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < MMAS_N; ++ni) {
            const int cr = wm * WARP_M + mi * MMA_M;
            const int cc = wn * WARP_N + ni * MMA_N;
            wmma::store_matrix_sync(&C_smem[cr * BN + cc],
                                    C_frag[mi][ni], BN,
                                    wmma::mem_row_major);
        }
    }
    __syncthreads();

    // 128 threads cooperatively write 64×64 bf16 = 4096 elements → 32
    // elements per thread. Add bias here.
    constexpr int kOutPerThread = (BM * BN) / THREADS;   // 32
    #pragma unroll
    for (int i = 0; i < kOutPerThread; ++i) {
        const int idx = tid * kOutPerThread + i;
        const int r   = idx / BN;
        const int c   = idx % BN;
        const int gr  = bm + r;
        const int gc  = bn + c;
        if (gr < M && gc < N) {
            float v = C_smem[r * BN + c];
            if (bias) v += WmmaTrait<T>::to_float(bias[gc]);
            Y[gr * N + gc] = WmmaTrait<T>::from_float(v);
        }
    }
}

}  // namespace

void fp8_weight_gemm(
    const at::Tensor& x,
    const at::Tensor& w_fp8,
    const at::Tensor& bias,
    at::Tensor& y,
    float scale)
{
    TORCH_CHECK(x.is_cuda() && w_fp8.is_cuda() && y.is_cuda(),
                "fp8_weight_gemm: all tensors must be CUDA");
    TORCH_CHECK(x.is_contiguous() && w_fp8.is_contiguous() && y.is_contiguous(),
                "fp8_weight_gemm: tensors must be contiguous");
    const auto in_dtype = x.scalar_type();
    TORCH_CHECK(in_dtype == at::kBFloat16 || in_dtype == at::kHalf,
                "x must be bf16 or fp16 (got ", in_dtype, ")");
    TORCH_CHECK(w_fp8.scalar_type() == at::kFloat8_e4m3fn, "w must be fp8_e4m3");
    TORCH_CHECK(y.scalar_type() == in_dtype, "y must match x dtype");

    const int64_t K = x.size(-1);
    const int64_t N = w_fp8.size(0);
    TORCH_CHECK(w_fp8.size(1) == K, "x/w K mismatch");
    const int64_t M = x.numel() / K;
    TORCH_CHECK(K % BK == 0, "K must be a multiple of ", BK, " (got ", K, ")");
    TORCH_CHECK(N % BN == 0, "N must be a multiple of ", BN, " (got ", N, ")");
    TORCH_CHECK(y.numel() == M * N, "y shape mismatch");

    if (bias.defined()) {
        TORCH_CHECK(bias.is_cuda() && bias.is_contiguous(),
                    "bias must be CUDA + contiguous");
        TORCH_CHECK(bias.scalar_type() == in_dtype,
                    "bias must match x dtype");
        TORCH_CHECK(bias.numel() == N, "bias shape mismatch");
    }

    const dim3 grid(N / BN, (M + BM - 1) / BM, 1);
    const dim3 block(THREADS, 1, 1);

    c10::cuda::CUDAGuard g(x.device());
    auto stream = at::cuda::getCurrentCUDAStream(x.device().index());

    if (in_dtype == at::kBFloat16) {
        fp8_weight_gemm_kernel<__nv_bfloat16>
            <<<grid, block, 0, stream.stream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const __nv_fp8_e4m3*>(w_fp8.data_ptr()),
            bias.defined()
                ? reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr())
                : nullptr,
            reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
            static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
            scale);
    } else {
        fp8_weight_gemm_kernel<__half>
            <<<grid, block, 0, stream.stream()>>>(
            reinterpret_cast<const __half*>(x.data_ptr()),
            reinterpret_cast<const __nv_fp8_e4m3*>(w_fp8.data_ptr()),
            bias.defined()
                ? reinterpret_cast<const __half*>(bias.data_ptr())
                : nullptr,
            reinterpret_cast<__half*>(y.data_ptr()),
            static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
            scale);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace foxburrow
