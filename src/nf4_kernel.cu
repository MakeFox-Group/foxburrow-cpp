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
// with a compute_120 PTX fallback for forward compatibility. Uses only
// generic bf16 + integer instructions — no arch-specific MMA — so the
// same kernel runs on both card generations. A Blackwell-specific path
// using 5th-gen tensor cores can be added later for full peak there.

#include <torch/types.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>

#include <cstdint>

namespace foxburrow {

using at::Tensor;

namespace {

constexpr int kThreads  = 128;   // threads per block
constexpr int kVecK     = 4;     // K elements processed per thread per iter
constexpr int kMaxBatch = 4;     // max M for the fused kernel
constexpr int kMaxSmemBytes = 96 * 1024;  // dynamic shared mem opt-in cap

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

// One-time launch attribute setup so dynamic shared mem can exceed 48 KB on
// Ada/Blackwell. K up to 14336 → smem ≈ 56 KB.
struct KernelAttrInit {
    KernelAttrInit() {
        cudaFuncSetAttribute(
            reinterpret_cast<const void*>(nf4_gemv_kernel),
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            kMaxSmemBytes);
    }
};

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

    static KernelAttrInit _attr_init;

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

    nf4_gemv_kernel<<<grid, block, smem_bytes, stream.stream()>>>(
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
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // Reshape back: replace the trailing K with N.
    std::vector<int64_t> out_shape(in_shape.begin(), in_shape.end() - 1);
    out_shape.push_back(N);
    return y.view(out_shape);
}

// Decision helper: when can the fused kernel handle this matmul?
bool nf4_gemv_eligible(const Tensor& x, int64_t K) {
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

}  // namespace foxburrow
