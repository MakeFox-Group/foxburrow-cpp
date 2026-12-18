// Weight-only NVFP4 GEMM (W4A16): y = x @ dequant(W)^T + bias.
//
// WHY THIS EXISTS. A checkpoint tagged {"format":"nvfp4",
// "full_precision_matrix_mult":true} must NOT go through the fp4 tensor cores:
// that path quantises the ACTIVATION to 4 bits as well, and the flag is the
// quantiser telling us this model was not calibrated for it. Qwen3-VL-32B is
// the case in point — AWQ pre-scaled, and visibly wrong under W4A4.
//
// The obvious way to honour that is dequantise-then-cuBLAS, which is what the
// streaming loader did. It costs a lot of memory traffic per parameter:
//
//     read packed 4.5 bits + write bf16 16 + read bf16 16  = ~36.5 bits
//
// against 4.5 bits if the unpack happens in-register inside the GEMM. For a
// text encoder that runs ONCE per job every weight is touched exactly once, so
// the whole stage is weight-bandwidth-bound and that ratio is the runtime.
//
// It also removes the reason the encoder streamed at all. Dequantised, 25B
// parameters are ~50 GiB and fit on nothing; PACKED they are ~14 GiB and fit on
// a 5090 with the DiT evicted, so the layers can simply stay resident and the
// per-layer H2D disappears with them.
//
// SHAPE ASSUMPTION: M (tokens) is small — 11-13 for a bare prompt, low
// thousands with a vision block — while N and K are 5120-25600. That is the
// skinny-GEMM regime, where reading W dominates and there is nothing to gain
// from tensor cores on the activation side. Callers fall back to
// dequant + at::matmul above a threshold, where the arithmetic starts to matter
// and cuBLAS wins.
//
// Multi-arch: plain CUDA cores and bf16/fp8 conversion intrinsics only, so it
// builds and runs anywhere in CMAKE_CUDA_ARCHITECTURES rather than needing
// Blackwell — unlike the fp4 tensor-core path this replaces.

#include <torch/types.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "foxburrow/nvfp4.hpp"
#include "foxburrow/nvfp4_native.hpp"
#include "foxburrow/plan_access.hpp"

namespace foxburrow::nvfp4 {

namespace {

constexpr int kBlock  = 16;    // NVFP4 scale block, in input elements
constexpr int kPerThr = 8;     // input elements each thread consumes per step
                               // (4 packed bytes; 8 divides kBlock so a step
                               //  never straddles two block scales)
constexpr int kThreads = 256;
constexpr int kMTile   = 8;    // output rows held in registers at once
// Above this many tokens the weight re-reads (ceil(M/kMTile) passes) cost more
// than dequantising once and handing it to cuBLAS. See nvfp4_w4a16_linear.
constexpr int64_t kMaxSkinnyM = 64;

// e2m1 decode, sign in bit 3. Indexed by the raw nibble.
__device__ __constant__ float c_lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float fp8_e4m3_to_float(unsigned char raw) {
    __half_raw h = __nv_cvt_fp8_to_halfraw(raw, __NV_E4M3);
    return __half2float(*reinterpret_cast<__half*>(&h));
}

// One block computes a [kMTile, 1] slice of y: output column n = blockIdx.x,
// token rows m0 .. m0+kMTile-1 = blockIdx.y * kMTile.
//
// Each thread walks its own strided slice of K, so every packed byte of row n
// is read EXACTLY ONCE by the block. The x reads are shared across all n
// blocks and are served from L2.
__global__ void __launch_bounds__(kThreads)
nvfp4_w4a16_kernel(const __nv_bfloat16* __restrict__ x,      // [M, K]
                   const unsigned char* __restrict__ wq,     // [N, K/2]
                   const unsigned char* __restrict__ ws,     // [N, K/16] e4m3, UNswizzled
                   float gscale,
                   const __nv_bfloat16* __restrict__ bias,   // [N] or null
                   __nv_bfloat16* __restrict__ y,            // [M, N]
                   int M, int N, int K)
{
    const int n  = blockIdx.x;
    const int m0 = blockIdx.y * kMTile;
    if (n >= N) return;

    const int rows = (M - m0) < kMTile ? (M - m0) : kMTile;

    const unsigned char* wrow = wq + static_cast<long long>(n) * (K / 2);
    const unsigned char* srow = ws + static_cast<long long>(n) * (K / kBlock);

    float acc[kMTile];
#pragma unroll
    for (int i = 0; i < kMTile; ++i) acc[i] = 0.0f;

    for (int k = threadIdx.x * kPerThr; k < K; k += kThreads * kPerThr) {
        // 4 packed bytes = 8 weights, all inside one scale block.
        const uchar4 packed = *reinterpret_cast<const uchar4*>(wrow + (k >> 1));
        const float  bs = fp8_e4m3_to_float(srow[k / kBlock]) * gscale;

        float w[kPerThr];
        const unsigned char bytes[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            // HIGH nibble is the EVEN column, LOW the odd — the packing order
            // dequant_nvfp4_to_bf16 assumes, read from the other side.
            w[2 * b]     = c_lut[bytes[b] >> 4]  * bs;
            w[2 * b + 1] = c_lut[bytes[b] & 0xF] * bs;
        }

        for (int r = 0; r < rows; ++r) {
            const __nv_bfloat16* xr = x + static_cast<long long>(m0 + r) * K + k;
#pragma unroll
            for (int j = 0; j < kPerThr; ++j)
                acc[r] = fmaf(__bfloat162float(xr[j]), w[j], acc[r]);
        }
    }

    // Block reduction, one lane-0 partial per warp then a final warp pass.
    __shared__ float smem[kMTile][kThreads / 32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int r = 0; r < rows; ++r) {
        float v = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) smem[r][warp] = v;
    }
    __syncthreads();

    if (threadIdx.x < static_cast<unsigned>(rows)) {
        const int r = threadIdx.x;
        float v = 0.0f;
#pragma unroll
        for (int w2 = 0; w2 < kThreads / 32; ++w2) v += smem[r][w2];
        if (bias) v += __bfloat162float(bias[n]);
        y[static_cast<long long>(m0 + r) * N + n] = __float2bfloat16(v);
    }
}

// Fused NVFP4 -> bf16 dequantisation. One thread per 8 weights.
//
// Replaces the ATen chain in dequant_nvfp4_to_bf16 for the large-M path. That
// chain is correct but allocation-bound rather than bandwidth-bound: it casts
// the packed u8 to int64 (an 8x blowup — ~1 GiB for a single 25600x5120 layer),
// index_selects a 16-entry LUT over 131M elements, then stacks and expands.
// Done 350 times it dominated the whole encode. This is two reads and one
// write, so a layer costs what its bytes cost.
__global__ void nvfp4_dequant_kernel(const unsigned char* __restrict__ wq,
                                     const unsigned char* __restrict__ ws,
                                     float gscale,
                                     __nv_bfloat16* __restrict__ out,
                                     long long total_bytes, int K)
{
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total_bytes / 4) return;

    const long long byte0 = i * 4;          // 4 packed bytes = 8 weights
    const long long k0    = byte0 * 2;      // first output element
    const int row  = static_cast<int>(k0 / K);
    const int kcol = static_cast<int>(k0 % K);

    const uchar4 p = *reinterpret_cast<const uchar4*>(wq + byte0);
    const float bs = fp8_e4m3_to_float(ws[static_cast<long long>(row) * (K / kBlock)
                                          + kcol / kBlock]) * gscale;

    __nv_bfloat16* o = out + k0;
    const unsigned char b[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        o[2 * j]     = __float2bfloat16(c_lut[b[j] >> 4]  * bs);
        o[2 * j + 1] = __float2bfloat16(c_lut[b[j] & 0xF] * bs);
    }
}

[[maybe_unused]] at::Tensor nvfp4_dequant_fast(const at::Tensor& w_fp4,
                              const at::Tensor& w_scale_plain,
                              float global_scale)
{
    const auto weight_sizes = fb::weight_sizes(w_fp4);   // (a weight: constants of the key)
    const int64_t N = weight_sizes.at(0);
    const int64_t K = weight_sizes.at(1) * 2;
    auto out = at::empty({N, K}, w_fp4.options().dtype(torch::kBFloat16));

    if (w_fp4.is_meta()) return out;
    const c10::cuda::CUDAGuard guard(w_fp4.device());
    auto stream = at::cuda::getCurrentCUDAStream(w_fp4.device().index());

    const long long total_bytes = N * (K / 2);
    const long long quads = total_bytes / 4;
    const int threads = 256;
    const long long blocks = (quads + threads - 1) / threads;

    nvfp4_dequant_kernel<<<static_cast<unsigned>(blocks), threads, 0, stream>>>(
        reinterpret_cast<const unsigned char*>(w_fp4.data_ptr()),
        reinterpret_cast<const unsigned char*>(w_scale_plain.data_ptr()),
        global_scale,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        total_bytes, static_cast<int>(K));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// ---------------------------------------------------------------------------
// Tiled W4A16 GEMM for the general-M case.
//
// The skinny kernel above keeps accumulators in registers, so it covers only
// kMTile rows per block and re-reads all of W once per m-tile. This one stages
// tiles in SHARED memory instead, so it handles any M while STILL never
// materialising a bf16 copy of the weights: the 4-bit values are read from
// global exactly ceil(M/BM) times and unpacked on the way into shared.
//
// That distinction is the whole point. Dequantising to global would write ~3.5x
// the packed size to VRAM and read it back — for a 25B-parameter encoder that is
// ~50 GiB of traffic and ~50 GiB of allocation that never needs to exist.
// ---------------------------------------------------------------------------
constexpr int BM = 64, BN = 64, BK = 64;
constexpr int kTileThreads = 256;          // 16x16, each thread owns a 4x4 tile

// [[maybe_unused]]: the tiled variant is kept beside the shipping kernel as a
// measured alternative, not dead code to delete -- but nothing dispatches to
// it today, and the build contract turns "declared but never referenced"
// into an error.
[[maybe_unused]] __global__ void __launch_bounds__(kTileThreads)
nvfp4_w4a16_tiled(const __nv_bfloat16* __restrict__ x,    // [M, K]
                  const unsigned char* __restrict__ wq,   // [N, K/2]
                  const unsigned char* __restrict__ ws,   // [N, K/16]
                  float gscale,
                  const __nv_bfloat16* __restrict__ bias,
                  __nv_bfloat16* __restrict__ y,          // [M, N]
                  int M, int N, int K)
{
    __shared__ float xs[BM][BK];
    __shared__ float wsh[BN][BK];

    const int tid = threadIdx.x;
    const int tx  = tid % 16, ty = tid / 16;      // 4x4 sub-tile coordinates
    const int m0  = blockIdx.y * BM;
    const int n0  = blockIdx.x * BN;

    float acc[4][4] = {};

    for (int k0 = 0; k0 < K; k0 += BK) {
        // ---- x tile: BM*BK elements over kTileThreads threads ----
        for (int idx = tid; idx < BM * BK; idx += kTileThreads) {
            const int r = idx / BK, c = idx % BK;
            const int gm = m0 + r, gk = k0 + c;
            xs[r][c] = (gm < M && gk < K)
                ? __bfloat162float(x[static_cast<long long>(gm) * K + gk]) : 0.0f;
        }
        // ---- w tile: BN*BK weights = BN*BK/2 packed bytes, unpacked here ----
        for (int idx = tid; idx < BN * BK / 2; idx += kTileThreads) {
            const int r = idx / (BK / 2), c2 = idx % (BK / 2);
            const int gn = n0 + r, gk = k0 + c2 * 2;
            float v0 = 0.0f, v1 = 0.0f;
            if (gn < N && gk < K) {
                const unsigned char byte =
                    wq[static_cast<long long>(gn) * (K / 2) + gk / 2];
                const float bs = fp8_e4m3_to_float(
                    ws[static_cast<long long>(gn) * (K / kBlock) + gk / kBlock]) * gscale;
                v0 = c_lut[byte >> 4]  * bs;      // HIGH nibble = even column
                v1 = c_lut[byte & 0xF] * bs;
            }
            wsh[r][c2 * 2]     = v0;
            wsh[r][c2 * 2 + 1] = v1;
        }
        __syncthreads();

        for (int kk = 0; kk < BK; ++kk) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float xv = xs[ty * 4 + i][kk];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fmaf(xv, wsh[tx * 4 + j][kk], acc[i][j]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = m0 + ty * 4 + i;
        if (gm >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gn = n0 + tx * 4 + j;
            if (gn >= N) continue;
            float v = acc[i][j];
            if (bias) v += __bfloat162float(bias[gn]);
            y[static_cast<long long>(gm) * N + gn] = __float2bfloat16(v);
        }
    }
}

}  // namespace

at::Tensor nvfp4_w4a16_linear(const at::Tensor& x_bf16,
                              const at::Tensor& w_fp4,
                              const at::Tensor& w_scale_plain,
                              float global_scale,
                              const at::Tensor& bias)
{
    TORCH_CHECK((x_bf16.is_cuda() && w_fp4.is_cuda()) || (x_bf16.is_meta() && w_fp4.is_meta()), "nvfp4_w4a16: CUDA only");
    TORCH_CHECK(w_fp4.dim() == 2, "nvfp4_w4a16: weight must be 2-D");

    // (the weights' sizes are constants of the key; the input's through fb::, so its row count stays a formula in
    //  a plan: read plainly it froze the traced token count into every H3 text template, E10)
    const auto weight_sizes = fb::weight_sizes(w_fp4);
    const int64_t N = weight_sizes.at(0);
    const int64_t K = weight_sizes.at(1) * 2;
    TORCH_CHECK(x_bf16.size(-1) == K, "nvfp4_w4a16: x inner ", x_bf16.size(-1),
                " != weight K ", K);
    TORCH_CHECK(K % (kThreads * kPerThr) == 0 || K % kPerThr == 0,
                "nvfp4_w4a16: K=", K, " must be a multiple of ", kPerThr);
    TORCH_CHECK(w_scale_plain.size(0) == N && w_scale_plain.size(1) == K / kBlock,
                "nvfp4_w4a16: scale must be [N, K/16] and UNswizzled");

    auto sizes = fb::shape(x_bf16);
    auto x2 = fb::gemm_rows(x_bf16, K).contiguous();
    if (x2.scalar_type() != torch::kBFloat16) x2 = x2.to(torch::kBFloat16);
    const auto M = fb::dim(x2, 0);   // (the path below is a decision on it: a guard in a plan)
    const bool has_bias = bias.defined() && fb::weight_numel(bias) > 0;

    // ABOVE A FEW DOZEN TOKENS, DEQUANTISE AND LET cuBLAS DO IT.
    //
    // This kernel holds its accumulators in registers, so it covers kMTile
    // output rows per block and re-reads the whole weight matrix ceil(M/kMTile)
    // times. At M=13 that is twice and the 4-bit read wins outright; at M=901 —
    // a prompt with a vision block — it is 113 times, and a 23.8 s text encode
    // is what that looks like.
    //
    // The dequant path moves ~8x the packed size ONCE (read packed, write bf16,
    // read bf16 back), so it overtakes this kernel at ceil(M/kMTile) > 8, i.e.
    // around M = 64. Measured rather than assumed would be better, but the
    // crossover is not sharp and being on the right side of it by 2x is what
    // matters.
    if (M > kMaxSkinnyM) {
        // FUSED DEQUANT INTO A TRANSIENT BUFFER, THEN cuBLAS.
        //
        // Both hand-written kernels here run on CUDA cores. That is fine while
        // the GEMM is bandwidth-bound (small M) and hopeless once it is not: at
        // M=901 the arithmetic is ~68 TFLOPs, which cuBLAS does on tensor cores
        // in well under a second and a scalar fp32 FMA loop took 32.
        //
        // So above the crossover the weights are unpacked ONCE into a bf16
        // buffer and handed to cuBLAS. The buffer is per-layer and dies
        // immediately — at most 25600x5120x2 = 262 MiB, against the 50 GiB a
        // permanently dequantised encoder would need. The RESIDENT weights stay
        // 4-bit, which is what keeps the encoder on the card and off the PCIe
        // bus; only a single layer is ever expanded, transiently.
        auto w_bf16 = nvfp4_dequant_fast(w_fp4, w_scale_plain, global_scale);
        auto y = fb::matmul(x2, w_bf16.t());
        if (has_bias) y = y + bias.to(y.scalar_type());
        sizes.back() = N;
        return fb::reshape(y, sizes);
    }

    sizes.back() = N;
    auto y = fb::empty({M, N}, x2.options());

    if (x_bf16.is_meta()) {
        auto bias_bf16 = has_bias ? bias.to(torch::kBFloat16).contiguous() : at::Tensor();
        return fb::reshape(y, sizes);
    }
    const int64_t m = M.value();   // (a launch: never in a plan, which returned above)
    const c10::cuda::CUDAGuard guard(x_bf16.device());
    auto stream = at::cuda::getCurrentCUDAStream(x_bf16.device().index());

    // NAMED, not a temporary in the launch expression: the launch is async, so a
    // temporary destroyed at the end of the statement would free the bias out
    // from under a kernel that has not run yet.
    at::Tensor bias_bf16;
    const __nv_bfloat16* bias_ptr = nullptr;
    if (has_bias) {
        bias_bf16 = bias.to(torch::kBFloat16).contiguous();
        bias_ptr  = reinterpret_cast<const __nv_bfloat16*>(bias_bf16.data_ptr());
    }

    const dim3 grid(static_cast<unsigned>(N),
                    static_cast<unsigned>((m + kMTile - 1) / kMTile));
    nvfp4_w4a16_kernel<<<grid, kThreads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x2.data_ptr()),
        reinterpret_cast<const unsigned char*>(w_fp4.data_ptr()),
        reinterpret_cast<const unsigned char*>(w_scale_plain.data_ptr()),
        global_scale,
        bias_ptr,
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
        static_cast<int>(m), static_cast<int>(N), static_cast<int>(K));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return fb::reshape(y, sizes);
}

}  // namespace foxburrow::nvfp4
