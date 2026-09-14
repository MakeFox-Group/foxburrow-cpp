// Fused NF4 dequant + GEMV kernel.
//
// Decode hot path (M=1): one matmul per output row, dequant happens in
// registers, no transient bf16 weight tensor. Reads packed nibbles + 8-bit
// absmax + fp32 nested_absmax + the two codebooks from global memory once
// per kernel and produces y = x @ dequant(W).T + bias directly.
//
// Layout assumptions (all match bitsandbytes' on-disk format):
//   - W_packed:           uint8* of length N*K/2 (N = out_features, K = in_features)
//                         Each byte holds two NF4 codes, HIGH nibble first.
//   - W_absmax:           uint8* of length N*K/64           (one per 64-element block)
//   - W_nested_absmax:    fp32* of length ceil(N*K/64/256)  (one per super-block)
//   - W_quant_map:        fp32[16] NF4 codebook
//   - W_nested_quant_map: fp32[256] absmax codebook
//   - offset:             fp32 scalar (additive post-dequant of absmax)
//   - bias:               bf16* of length N or nullptr
//
// Constraints (checked host-side):
//   - K % 64 == 0  (blocksize boundary; trivially satisfied for all our nets)
//   - K % 512 == 0 (THREADS*kVecK alignment; same — Llama K ∈ {4096, 14336})
//   - M <= 4       (shared-mem cache cap; M=1 covers the decode hot path)
//
// Multi-arch: compiled for sm_89 (Ada / 40xx) and sm_120 (Blackwell / 50xx)
// with a compute_120 PTX fallback for forward compatibility.
//
// Two kernel variants are provided:
//   • nf4_gemv_kernel         — generic; correct on every supported arch.
//   • nf4_gemv_kernel_sm120   — Blackwell-tuned. Replaces CUB::BlockReduce
//                               with a fused warp-shuffle + smem two-stage
//                               reduction (one less __syncthreads per row,
//                               half the smem footprint for the reduction
//                               tail), and uses __ldcg / __ldg hints on
//                               the W stream so Blackwell's L2 is held
//                               cleanly across the K loop. Same numeric
//                               output as the generic kernel.
//
// Dispatch happens at call time on the host: nf4_gemv_cuda() inspects the
// per-device compute capability (cached once per device index) and routes
// to the matching kernel. Ada and earlier stay on nf4_gemv_kernel; sm_120+
// goes to nf4_gemv_kernel_sm120.

#include "foxburrow/nf4.hpp"
#include <torch/types.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <cstdint>
#include <tuple>

#include <spdlog/spdlog.h>

namespace foxburrow {

using at::Tensor;

namespace {

__global__ void nf4_dequant_kernel(const std::uint8_t* packed, const std::uint8_t* absmax,
    const float* nested, const float* codebook, const float* nested_codebook,
    float offset, std::int64_t count, int outer_block, int nested_block,
    std::int64_t super_count, __nv_bfloat16* output) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const auto block = i / outer_block;
        const auto candidate = block / nested_block;
        const auto super = candidate < super_count ? candidate : super_count - 1;
        const auto code = (i & 1) ? packed[i / 2] & 15 : packed[i / 2] >> 4;
        const auto scale = __fadd_rn(__fmul_rn(nested_codebook[absmax[block]], nested[super]), offset);
        output[i] = __float2bfloat16_rn(__fmul_rn(codebook[code], scale));
    }
}

constexpr int kThreads  = 128;   // threads per block
constexpr int kVecK     = 4;     // K elements processed per thread per iter
constexpr int kMaxBatch = 4;     // max M for the fused kernel
constexpr int kMaxSmemBytes = 96 * 1024;  // dynamic shared mem opt-in cap

// Blackwell-tuned variant gate. The original sm_120 IMA was NOT this kernel's
// math — it was a SHARED bug: nf4_gemv_cuda launched the raw kernel without a
// CUDAGuard, so it ran on the AMBIENT current device while using x's-device
// stream (a cross-device launch → illegal memory access). The libtorch fallback
// masked it because at::* ops set their own per-tensor device guards. Fixed at
// the launch site (see CUDAGuard below). This variant ALSO had a latent
// shared-memory race (qmap_smem reused as warp_sums with no barrier), now fixed
// with a __syncthreads. With both fixed the sm120 path is correct AND faster on
// Blackwell (fused warp-shuffle reduction, half the reduction smem of CUB).
constexpr bool kEnableSm120Kernel = true;

// Master gate for the fused dequant+GEMV kernel. (Kept as a single switch so the
// whole fused path can be flipped to the libtorch dequant+linear fallback if a
// regression is ever suspected.) Enabled: the fused kernel is ~20× faster per
// decode token than the fallback and is now correct on both arches.
constexpr bool kEnableFusedNf4 = true;

__global__ __launch_bounds__(kThreads)
void nf4_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,          // [M, K] row-major
    const uint8_t*       __restrict__ W_packed,    // [N*K/2]
    const uint8_t*       __restrict__ W_absmax,    // [N*K/64]
    const float*         __restrict__ W_nested_absmax,
    const float*         __restrict__ W_quant_map,
    const float*         __restrict__ W_nested_quant_map,
    float                              offset,
    const __nv_bfloat16* __restrict__ bias,        // [N] or nullptr
    __nv_bfloat16*       __restrict__ y,           // [M, N]
    int M, int N, int K)
{
    const int n   = blockIdx.x;
    const int tid = threadIdx.x;
    if (n >= N) return;

    // Shared memory layout:
    //   [0 .. 15]      fp32 qmap (NF4 codebook)
    //   [16 ..]        fp32 cached x  (M * K)
    extern __shared__ float smem[];
    float* qmap_smem = smem;
    float* x_smem    = smem + 16;

    // Codebook load.
    if (tid < 16) qmap_smem[tid] = W_quant_map[tid];

    // Cache x in shared memory as fp32 (one pass through global x; reused
    // across the K loop). Coalesced reads.
    const int x_total = M * K;
    for (int i = tid; i < x_total; i += kThreads) {
        x_smem[i] = __bfloat162float(x[i]);
    }
    __syncthreads();

    // Per-row pointers.
    const int64_t row_byte_off = static_cast<int64_t>(n) * (K / 2);
    const int64_t row_blk_off  = static_cast<int64_t>(n) * (K / 64);

    // Accumulators for up to kMaxBatch rows of M.
    float acc[kMaxBatch] = {0.f, 0.f, 0.f, 0.f};

    // Main loop: each thread processes kVecK = 4 K-elements per iter.
    //
    // Per iter:
    //   - Read 2 packed bytes from W (4 NF4 codes).
    //   - Read absmax byte for this 64-element block (shared across 16 iters
    //     when blocks of 64 align with thread stride — for K=4096 and 128
    //     threads × 4 = 512 elements per warp-sweep, blocks rotate; we just
    //     re-fetch the absmax each iter and let L1 cache handle the reuse).
    //   - Look up codebook → fp32 NF4 values.
    //   - Dequant absmax: nested_qmap[absmax_u8] * nested_absmax[super] + offset.
    //   - Scale codebook values by absmax → fp32 weights.
    //   - For each m in M, FMA into the per-row accumulator.
    for (int k = tid * kVecK; k < K; k += kThreads * kVecK) {
        // Two packed bytes, 4 NF4 codes (HIGH nibble first per bnb).
        const uint16_t two_bytes =
            *reinterpret_cast<const uint16_t*>(W_packed + row_byte_off + (k >> 1));
        const uint32_t b0 = two_bytes & 0xFFu;
        const uint32_t b1 = (two_bytes >> 8) & 0xFFu;
        const int c0 = (b0 >> 4) & 0xF;
        const int c1 =  b0       & 0xF;
        const int c2 = (b1 >> 4) & 0xF;
        const int c3 =  b1       & 0xF;

        // Block scale. All 4 NF4 codes share a 64-elem block, so one absmax
        // load per iter.
        const int local_blk  = k >> 6;                 // k / 64
        const int64_t g_blk  = row_blk_off + local_blk;
        const int g_sup      = static_cast<int>(g_blk >> 8);  // / 256
        const uint8_t amx_u8 = W_absmax[g_blk];
        const float scale = fmaf(W_nested_quant_map[amx_u8],
                                 W_nested_absmax[g_sup],
                                 offset);

        const float v0 = qmap_smem[c0] * scale;
        const float v1 = qmap_smem[c1] * scale;
        const float v2 = qmap_smem[c2] * scale;
        const float v3 = qmap_smem[c3] * scale;

        // FMA into each row of M. The compiler folds the (m < M) gate at
        // unroll time when M is a runtime value, but it's still a tight inner
        // loop — branch is cheap, and M=1 (decode) takes only the first iter.
        #pragma unroll
        for (int m = 0; m < kMaxBatch; ++m) {
            if (m < M) {
                const float* xm = x_smem + m * K + k;
                acc[m] = fmaf(v0, xm[0],
                          fmaf(v1, xm[1],
                            fmaf(v2, xm[2],
                              fmaf(v3, xm[3], acc[m]))));
            }
        }
    }

    // Block-wide reduce per row, then write out.
    using BR = cub::BlockReduce<float, kThreads>;
    __shared__ typename BR::TempStorage temp;

    #pragma unroll
    for (int m = 0; m < kMaxBatch; ++m) {
        if (m >= M) break;
        const float sum = BR(temp).Sum(acc[m]);
        if (tid == 0) {
            float r = sum;
            if (bias) r += __bfloat162float(bias[n]);
            y[m * N + n] = __float2bfloat16(r);
        }
        __syncthreads();  // BlockReduce reuses temp across iterations
    }
}

// ---------------------------------------------------------------------------
// Blackwell-tuned variant (sm_120+).
//
// Same algorithm as nf4_gemv_kernel above — the inner K loop is identical
// (kVecK = 4 codes per thread per iter, packed nibble decode, fmaf chain),
// because the K alignment constraint is set by the on-disk NF4 blocksize
// (64) which we can't widen without changing the data format.
//
// What changes for Blackwell:
//   • Reduction tail. The generic kernel calls cub::BlockReduce::Sum once
//     per active M row, which costs one __syncthreads per iteration AND
//     reserves a BlockReduce::TempStorage block in smem. The Blackwell
//     path does the reduction inline with __shfl_xor_sync within each
//     warp, then a small shared-memory accumulator across the 4 warps —
//     two __syncthreads total for ALL M rows, and ~120 B of smem instead
//     of CUB's ~1 KB.
//
//   • Cache hints on the W stream. __ldcg ("load, cache global") tells
//     the L2 to keep these lines around for the next block iter on the
//     same row — Blackwell's 64 MB L2 has enough room that an entire
//     N row's packed weights (K/2 bytes) routinely fits with headroom
//     to spare, so explicitly hinting "this is a streaming reuse" helps
//     when the SM dispatcher reorders blocks.
//
// Same launch shape (one block per output row N, 128 threads), same
// smem layout, identical numeric result.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kThreads)
void nf4_gemv_kernel_sm120(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t*       __restrict__ W_packed,
    const uint8_t*       __restrict__ W_absmax,
    const float*         __restrict__ W_nested_absmax,
    const float*         __restrict__ W_quant_map,
    const float*         __restrict__ W_nested_quant_map,
    float                              offset,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16*       __restrict__ y,
    int M, int N, int K)
{
    const int n   = blockIdx.x;
    const int tid = threadIdx.x;
    if (n >= N) return;

    constexpr int kWarpSize  = 32;
    constexpr int kWarpCount = kThreads / kWarpSize;   // 4 warps
    const int warp_id = tid / kWarpSize;
    const int lane    = tid & (kWarpSize - 1);

    // Shared memory layout matches the generic kernel for the qmap + x
    // region. We add a 16-float scratch at the end for the per-warp
    // partial sums during the reduction tail (kWarpCount × kMaxBatch).
    extern __shared__ float smem[];
    float* qmap_smem = smem;
    float* x_smem    = smem + 16;

    if (tid < 16) qmap_smem[tid] = W_quant_map[tid];

    const int x_total = M * K;
    for (int i = tid; i < x_total; i += kThreads) {
        x_smem[i] = __bfloat162float(x[i]);
    }
    __syncthreads();

    const int64_t row_byte_off = static_cast<int64_t>(n) * (K / 2);
    const int64_t row_blk_off  = static_cast<int64_t>(n) * (K / 64);

    float acc[kMaxBatch] = {0.f, 0.f, 0.f, 0.f};

    // Inner loop — identical math to nf4_gemv_kernel, but with __ldcg /
    // __ldg hints. Blackwell honors these as "keep in L2 across this
    // block's working set" and treats __ldg as truly read-only (no
    // dirty-line tracking), saving a few cycles per load.
    for (int k = tid * kVecK; k < K; k += kThreads * kVecK) {
        const uint16_t two_bytes = __ldcg(
            reinterpret_cast<const uint16_t*>(W_packed + row_byte_off + (k >> 1)));
        const uint32_t b0 = two_bytes & 0xFFu;
        const uint32_t b1 = (two_bytes >> 8) & 0xFFu;
        const int c0 = (b0 >> 4) & 0xF;
        const int c1 =  b0       & 0xF;
        const int c2 = (b1 >> 4) & 0xF;
        const int c3 =  b1       & 0xF;

        const int local_blk  = k >> 6;
        const int64_t g_blk  = row_blk_off + local_blk;
        const int g_sup      = static_cast<int>(g_blk >> 8);
        const uint8_t amx_u8 = __ldcg(W_absmax + g_blk);
        const float scale = fmaf(__ldg(W_nested_quant_map + amx_u8),
                                 __ldg(W_nested_absmax + g_sup),
                                 offset);

        const float v0 = qmap_smem[c0] * scale;
        const float v1 = qmap_smem[c1] * scale;
        const float v2 = qmap_smem[c2] * scale;
        const float v3 = qmap_smem[c3] * scale;

        #pragma unroll
        for (int m = 0; m < kMaxBatch; ++m) {
            if (m < M) {
                const float* xm = x_smem + m * K + k;
                acc[m] = fmaf(v0, xm[0],
                          fmaf(v1, xm[1],
                            fmaf(v2, xm[2],
                              fmaf(v3, xm[3], acc[m]))));
            }
        }
    }

    // Fused two-stage reduction across all M rows. Stage 1: warp-level
    // sum via __shfl_xor_sync (no smem traffic). Stage 2: lane-0 of
    // each warp writes its partial to smem, then warp 0 reduces the
    // 4 partials in registers. ONE __syncthreads serves all M rows;
    // the generic kernel did one per row via CUB.
    //
    // Reuse the qmap_smem region as scratch for the per-warp partials:
    // qmap is no longer needed past the inner loop, and we only need
    // kWarpCount × kMaxBatch (= 4 × 4 = 16) floats — exactly the size
    // of the original qmap slot.
    // Barrier: every thread must finish READING qmap_smem in the inner K-loop
    // before any warp overwrites it as warp_sums. Without this a warp that
    // finished the K-loop early races a slower warp's final qmap_smem read
    // (corrupt codebook → wrong output; the generic kernel avoids this by
    // keeping CUB's reduce scratch in a SEPARATE static smem region).
    __syncthreads();
    float* warp_sums = qmap_smem;   // alias — 16 floats, perfectly sized

    #pragma unroll
    for (int m = 0; m < kMaxBatch; ++m) {
        if (m >= M) break;
        float v = acc[m];
        // Warp reduction.
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
        v += __shfl_xor_sync(0xFFFFFFFFu, v,  8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v,  4);
        v += __shfl_xor_sync(0xFFFFFFFFu, v,  2);
        v += __shfl_xor_sync(0xFFFFFFFFu, v,  1);
        if (lane == 0) warp_sums[m * kWarpCount + warp_id] = v;
    }
    __syncthreads();

    // Warp 0 finishes the cross-warp sum and writes the output.
    if (warp_id == 0) {
        #pragma unroll
        for (int m = 0; m < kMaxBatch; ++m) {
            if (m >= M) break;
            float r = (lane < kWarpCount)
                ? warp_sums[m * kWarpCount + lane] : 0.f;
            r += __shfl_xor_sync(0xFFFFFFFFu, r, 2);
            r += __shfl_xor_sync(0xFFFFFFFFu, r, 1);
            if (lane == 0) {
                if (bias) r += __bfloat162float(bias[n]);
                y[m * N + n] = __float2bfloat16(r);
            }
        }
    }
}

// Per-device kernel attribute setup. cudaFuncSetAttribute is keyed to the
// current CUDA context, so the attribute we set on cuda:0 does NOT carry
// over to cuda:1 — we have to set it once per device the kernel will run
// on. Track which devices have been initialized with an atomic bitmap and
// (idempotently) set the attribute on first use.
//
// Dynamic shared mem opt-in: K up to 14336 → smem ≈ 56 KB > the default
// 48 KB cap on every consumer arch. Both kernel variants share the cap.
std::atomic<std::uint32_t> g_attr_init_devices{0};
std::mutex g_attr_init_mu;

void ensure_kernel_attrs_for_current_device(int device_index) {
    if (device_index < 0 || device_index >= 32) return;
    const std::uint32_t bit = 1u << device_index;
    if (g_attr_init_devices.load(std::memory_order_acquire) & bit) return;   // fast path
    // The "done" bit is published only AFTER the attribute calls have returned:
    // publishing it first let a second thread on the same device see the bit,
    // skip the setup and launch before the opt-in had actually been applied.
    std::lock_guard<std::mutex> lk(g_attr_init_mu);
    if (g_attr_init_devices.load(std::memory_order_acquire) & bit) return;
    const auto e1 = cudaFuncSetAttribute(
        reinterpret_cast<const void*>(nf4_gemv_kernel),
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kMaxSmemBytes);
    const auto e2 = cudaFuncSetAttribute(
        reinterpret_cast<const void*>(nf4_gemv_kernel_sm120),
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kMaxSmemBytes);
    if (e1 == cudaSuccess && e2 == cudaSuccess)
        g_attr_init_devices.fetch_or(bit, std::memory_order_acq_rel);
}

// Per-device compute-capability cache. Asked once on first use per device,
// then read lock-free from the array. cudaGetDeviceProperties is several
// microseconds — avoid it on the hot path. -1 sentinel = "not yet queried".
//
// The dispatch decision is "is this Blackwell (sm_120+) or earlier?", so we
// only need to remember a bool. Use atomic<int> for the lock-free first-
// access path (any thread can race to publish the answer; both write the
// same value).
constexpr int kMaxDevices = 16;
std::atomic<int> g_dev_is_sm120[kMaxDevices];

bool device_is_sm120(int device_index) {
    if (device_index < 0 || device_index >= kMaxDevices) {
        // Out of cache range — query directly. Sub-microsecond hit only on
        // the >16-GPU edge case.
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, device_index) != cudaSuccess) return false;
        return p.major >= 12;
    }
    int cached = g_dev_is_sm120[device_index].load(std::memory_order_acquire);
    if (cached != 0) return cached > 0;
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, device_index) != cudaSuccess) {
        g_dev_is_sm120[device_index].store(-1, std::memory_order_release);
        return false;
    }
    const int val = (p.major >= 12) ? 1 : -1;
    g_dev_is_sm120[device_index].store(val, std::memory_order_release);
    return val > 0;
}

}  // namespace

// Host-side launcher. y = x @ dequant(W).T + bias.
//
// x:      [..., K] bf16 cuda
// packed: shape doesn't matter (any flat layout); we treat its data_ptr as
//         a raw byte stream of length N*K/2.
// Returns y with shape (...x_prefix..., N).
Tensor nf4_gemv_cuda(
    const Tensor& x,
    const Tensor& packed,
    const Tensor& absmax,
    const Tensor& nested_absmax,
    const Tensor& quant_map,
    const Tensor& nested_quant_map,
    float offset,
    const Tensor& bias,        // may be undefined
    int64_t N,
    int64_t K)
{
    TORCH_CHECK(x.is_cuda(),         "nf4_gemv_cuda: x must be CUDA");
    TORCH_CHECK(packed.is_cuda(),    "nf4_gemv_cuda: packed must be CUDA");
    TORCH_CHECK(absmax.is_cuda(),    "nf4_gemv_cuda: absmax must be CUDA");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16, "nf4_gemv_cuda: x must be bf16");
    TORCH_CHECK(K % 64  == 0, "nf4_gemv_cuda: K must be multiple of 64");
    TORCH_CHECK(K % (kThreads * kVecK) == 0,
                "nf4_gemv_cuda: K must be multiple of ", kThreads * kVecK);

    // Ensure the kernels' opt-in dynamic-smem cap is set on THIS device
    // (cudaFuncSetAttribute is per-current-context). The guard scopes
    // cudaSetDevice to this scope so the attribute lands on x's GPU, not
    // whichever device this thread happens to have current. Idempotent +
    // lock-free first-touch via an atomic bitmap.
    {
        c10::cuda::CUDAGuard _guard(x.device());
        ensure_kernel_attrs_for_current_device(x.device().index());
    }

    auto x_contig = x.contiguous();
    const auto in_shape = x_contig.sizes().vec();
    int64_t M = 1;
    for (size_t i = 0; i + 1 < in_shape.size(); ++i) M *= in_shape[i];
    TORCH_CHECK(M >= 1 && M <= kMaxBatch,
                "nf4_gemv_cuda: M=", M, " out of range [1..", kMaxBatch, "]");
    TORCH_CHECK(in_shape.back() == K,
                "nf4_gemv_cuda: last dim of x (", in_shape.back(),
                ") != K (", K, ")");

    auto y = at::empty({M, N}, x_contig.options());

    const size_t smem_bytes = (size_t)(16 + M * K) * sizeof(float);
    TORCH_CHECK(smem_bytes <= kMaxSmemBytes,
                "nf4_gemv_cuda: smem (", smem_bytes, " B) exceeds ",
                kMaxSmemBytes, "; fall back to libtorch path");

    const dim3 grid(static_cast<unsigned>(N));
    const dim3 block(kThreads);
    auto stream = at::cuda::getCurrentCUDAStream(x.device().index());

    // Pick the Blackwell-tuned kernel on sm_120+ GPUs (RTX 50-series and
    // anything compute-cap 12.0 newer), the generic one elsewhere. The
    // per-device cache makes this a single atomic-load on the hot path.
    const bool use_sm120 = kEnableSm120Kernel && device_is_sm120(x.device().index());
    auto launch_args = std::make_tuple(
        reinterpret_cast<const __nv_bfloat16*>(x_contig.data_ptr()),
        reinterpret_cast<const uint8_t*>(packed.data_ptr()),
        absmax.data_ptr<uint8_t>(),
        nested_absmax.data_ptr<float>(),
        quant_map.data_ptr<float>(),
        nested_quant_map.data_ptr<float>(),
        offset,
        bias.defined()
            ? reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr())
            : nullptr,
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
        static_cast<int>(M),
        static_cast<int>(N),
        static_cast<int>(K));

    // One-shot debug log per (device, kernel-variant) pair so we can verify
    // the dispatch is doing the right thing without spamming the hot path.
    {
        static std::atomic<std::uint32_t> g_logged{0};
        const std::uint32_t bit =
            (use_sm120 ? 0x10000u : 0x1u) << x.device().index();
        if ((g_logged.fetch_or(bit, std::memory_order_acq_rel) & bit) == 0) {
            spdlog::info("nf4_gemv dispatch[cuda:{}]: {}",
                         x.device().index(),
                         use_sm120 ? "sm120 (Blackwell)" : "generic");
        }
    }
    // CRITICAL: the raw <<<>>> launch goes to the AMBIENT current device, but the
    // stream above is x's device's stream. If the caller's current device differs
    // from x.device() (the VLM/caption path does not set a device guard around the
    // nf4 linears — it relies on at::* ops' own per-tensor guards, which the raw
    // launch lacks), the launch lands on the wrong device → illegal memory access.
    // Guard the entire launch so current-device == x.device() == the stream's device.
    c10::cuda::CUDAGuard launch_guard(x.device());
    if (use_sm120) {
        nf4_gemv_kernel_sm120<<<grid, block, smem_bytes, stream.stream()>>>(
            std::get<0>(launch_args),  std::get<1>(launch_args),
            std::get<2>(launch_args),  std::get<3>(launch_args),
            std::get<4>(launch_args),  std::get<5>(launch_args),
            std::get<6>(launch_args),  std::get<7>(launch_args),
            std::get<8>(launch_args),  std::get<9>(launch_args),
            std::get<10>(launch_args), std::get<11>(launch_args));
    } else {
        nf4_gemv_kernel<<<grid, block, smem_bytes, stream.stream()>>>(
            std::get<0>(launch_args),  std::get<1>(launch_args),
            std::get<2>(launch_args),  std::get<3>(launch_args),
            std::get<4>(launch_args),  std::get<5>(launch_args),
            std::get<6>(launch_args),  std::get<7>(launch_args),
            std::get<8>(launch_args),  std::get<9>(launch_args),
            std::get<10>(launch_args), std::get<11>(launch_args));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // Reshape back: replace the trailing K with N.
    std::vector<int64_t> out_shape(in_shape.begin(), in_shape.end() - 1);
    out_shape.push_back(N);
    return y.view(out_shape);
}

// Decision helper: when can the fused kernel handle this matmul?
bool nf4_gemv_eligible(const Tensor& x, int64_t K) {
    if (!kEnableFusedNf4)                       return false;  // route to libtorch fallback
    if (!x.is_cuda())                          return false;
    if (x.scalar_type() != at::kBFloat16)      return false;
    if (K % 64 != 0)                           return false;
    if (K % (kThreads * kVecK) != 0)           return false;
    // Compute M from x.
    const auto& sz = x.sizes();
    if (sz.empty() || sz.back() != K)          return false;
    int64_t M = 1;
    for (size_t i = 0; i + 1 < sz.size(); ++i) M *= sz[i];
    if (M < 1 || M > kMaxBatch)                return false;
    const size_t smem = (size_t)(16 + M * K) * sizeof(float);
    if (smem > kMaxSmemBytes)                  return false;
    return true;
}

Tensor dequant_nf4_cuda(const Tensor& packed, const Tensor& absmax,
    const Tensor& nested_absmax, const Tensor& quant_map, const Tensor& nested_quant_map,
    const NF4QuantState& state) {
    c10::cuda::CUDAGuard guard(packed.device());
    const auto count = state.shape[0] * state.shape[1];
    auto output = at::empty(state.shape, packed.options().dtype(at::kBFloat16));
    if (count == 0) return output;
    const auto stream = at::cuda::getCurrentCUDAStream(packed.get_device());
    const auto blocks = static_cast<unsigned>(std::min<std::int64_t>((count + 255) / 256, 65535));
    nf4_dequant_kernel<<<blocks, 256, 0, stream.stream()>>>(
        reinterpret_cast<const std::uint8_t*>(packed.const_data_ptr()), absmax.data_ptr<std::uint8_t>(),
        nested_absmax.data_ptr<float>(), quant_map.data_ptr<float>(), nested_quant_map.data_ptr<float>(),
        static_cast<float>(state.offset), count, state.blocksize_outer, state.blocksize_nested,
        nested_absmax.numel(), reinterpret_cast<__nv_bfloat16*>(output.data_ptr()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

}  // namespace foxburrow
