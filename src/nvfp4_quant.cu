// Fused NVFP4 activation quantisation.
//
// Replaces the ~10-op ATen chain in dynamic_quant_bf16_to_nvfp4 (upcast to
// fp32, blockwise amax, global amax, two divisions, searchsorted-based e2m1
// packing, e4m3 block-scale cast) with two passes over the activation. That
// chain ran on EVERY quantised linear -- ~20 per LTX-DiT block x 48 blocks x
// 8 steps ~= 7,700 times per video, each materialising several tensors 4x the
// bf16 size -- and was the whole reason the NVFP4 checkpoint ran 2.2x SLOWER
// than the fp8 one instead of faster. fp8's activation quant is a single fused
// cast; this brings NVFP4's down to the same order.
//
// Numerically identical target to the reference (same e2m1 grid, same
// round-half-down searchsorted semantics, same e4m3 block scale, same global
// scale); the swizzle of the small [M,NB] block-scale tensor stays in ATen
// (to_blocked) because it is cheap and already correct.
//
// Multi-arch: compiled for sm_89 and sm_120 (see CMAKE_CUDA_ARCHITECTURES),
// though NVFP4 only runs where has_nvfp4_tensorcores() is true (Blackwell).

#include "foxburrow/failure_throw.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/nvfp4_native.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include <algorithm>
#include <torch/types.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "foxburrow/nvfp4_native.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include <algorithm>

namespace foxburrow::nvfp4 {

namespace {

constexpr int   kBlock    = 16;      // NVFP4 block size
constexpr float kE2M1Max  = 6.0f;
constexpr float kE4M3Max  = 448.0f;
constexpr float kGlobalDen = kE2M1Max * kE4M3Max;   // 2688

// e2m1 magnitude grid {0,.5,1,1.5,2,3,4,6}; the 7 midpoints between levels.
// searchsorted(mid, mag, right=False) == count of midpoints strictly < mag,
// which rounds a value sitting exactly on a midpoint DOWN — matched here with
// a strict `<` so the packed output is bit-identical to the ATen path.
__device__ __forceinline__ int e2m1_code(float mag) {
    mag = fminf(fmaxf(mag, 0.0f), kE2M1Max);
    int idx = 0;
    idx += (0.25f < mag);
    idx += (0.75f < mag);
    idx += (1.25f < mag);
    idx += (1.75f < mag);
    idx += (2.50f < mag);
    idx += (3.50f < mag);
    idx += (5.00f < mag);
    return idx;                       // 0..7
}

// Pass 1: per-16-element block amax, plus a global amax via atomicMax. amax is
// non-negative, so the int reinterpretation preserves ordering.
__global__ void blockamax_kernel(const __nv_bfloat16* __restrict__ x,
                                 float* __restrict__ amax,
                                 int* __restrict__ gmax_bits,
                                 int64_t total_blocks, int64_t K) {
    const int64_t bidx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;

    // NO EARLY RETURN BEFORE THE WARP REDUCTION.
    //
    // This used to `return` when bidx >= total_blocks and then reduce with
    // __shfl_down_sync(0xffffffffu, ...). A full mask names every lane of the
    // warp, but in the tail warp some of those lanes have already retired, and
    // shuffling against exited lanes is undefined behaviour — CUDA requires
    // every non-exited lane named in the mask to reach the same intrinsic. The
    // undefined result went straight into atomicMax for the PER-TENSOR
    // activation scale.
    //
    // The consequence is not a crash. gmax comes out too large, so
    // global_scale = gmax/2688 is too large, every activation quantises toward
    // zero, and the GEMM returns systematically small values — a denoised
    // latent at std 0.39-0.79 against a healthy ~1.05, finite and plausible and
    // wrong. It reproduces bit-exactly on an idle card and diverges the moment a
    // second lane runs, because what an exited lane's shuffle returns depends on
    // the warp state co-resident kernels leave behind.
    //
    // Only the tail warp is affected, which is why it hid for so long: with
    // K=4096, total_blocks = M*256 is always a multiple of 32 and there is no
    // partial warp, so attn1 measured clean. It bites at small K / odd M — the
    // timestep MLPs run K=256, M=1, i.e. 16 live lanes out of 32.
    //
    // Inactive lanes now carry 0.0 through the reduction, which is the identity
    // for a max over non-negative magnitudes, and every lane reaches the shuffle.
    float a = 0.0f;
    if (bidx < total_blocks) {
        const int64_t base = bidx * kBlock;
#pragma unroll
        for (int i = 0; i < kBlock; ++i)
            a = fmaxf(a, fabsf(__bfloat162float(x[base + i])));
        amax[bidx] = a;
    }
    // Warp-reduce before hitting the global atomic to cut contention.
    for (int off = 16; off > 0; off >>= 1)
        a = fmaxf(a, __shfl_down_sync(0xffffffffu, a, off));
    if ((threadIdx.x & 31) == 0)
        atomicMax(gmax_bits, __float_as_int(a));
    (void)K;
}

__global__ void global_scale_kernel(const int* __restrict__ gmax_bits,
                                    float* __restrict__ global_scale) {
    // Clamp BOTH ways (fp8's scale_from_amax_kernel lesson): an inf/NaN amax
    // made the scale inf/NaN and poisoned the whole tensor from one element.
    float g = __int_as_float(*gmax_bits);
    if (!isfinite(g)) g = 1.0f;      // inf/NaN: saturate like fp8 does
    g = fmaxf(g, 1e-12f);            // all-zero tensor keeps its previous 1e-12 floor
    *global_scale = g / kGlobalDen;
}

// Pass 2: one thread per OUTPUT byte (two adjacent columns, always in the same
// 16-block since 16 is even). Computes the block's e4m3 scale, divides, rounds
// to e2m1, packs HIGH nibble = even column / LOW = odd column, and — once per
// block — writes the e4m3 block scale.
__global__ void pack_kernel(const __nv_bfloat16* __restrict__ x,
                            const float* __restrict__ amax,
                            const float* __restrict__ global_scale,
                            uint8_t* __restrict__ packed,
                            __nv_fp8_storage_t* __restrict__ bs,
                            int64_t M, int64_t K, int64_t NB, int64_t scale_stride) {
    const int64_t tid = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    const int64_t Kh  = K >> 1;                 // output bytes per row
    const int64_t total = M * Kh;
    if (tid >= total) return;

    const int64_t m = tid / Kh;
    const int64_t j = tid - m * Kh;             // output-byte column, 0..K/2-1
    const int64_t col_even = j << 1;            // input column 2j
    const int64_t nb = col_even / kBlock;       // 2j and 2j+1 share a block

    const float gs = *global_scale;
    const float A  = amax[m * NB + nb];
    // e4m3 block scale, exactly as the reference: cast the clamped ratio to
    // e4m3, then read it back to float for the divisor (the rounding matters).
    const float bs_val = fminf(A / kE2M1Max / gs, kE4M3Max);
    const __nv_fp8_e4m3 bs_f8(bs_val);
    const float bs_f = fmaxf(float(bs_f8), 1e-12f);
    const float denom = gs * bs_f;

    const int64_t xbase = m * K + col_even;
    const float ve = __bfloat162float(x[xbase])     / denom;
    const float vo = __bfloat162float(x[xbase + 1]) / denom;

    auto nib = [](float v) -> int {
        int code = e2m1_code(fabsf(v));
        return (v < 0.0f) ? (code | 8) : code;
    };
    // HIGH nibble = even column, LOW = odd column — matches dequant_nvfp4_to_bf16.
    packed[m * Kh + j] = (uint8_t)((nib(ve) << 4) | nib(vo));

    // First byte of each block writes that block's scale (plain [M,NB] layout;
    // the swizzle to the hardware's blocked layout is done in ATen).
    if ((col_even % kBlock) == 0)
        bs[m * scale_stride + nb] = bs_f8.__x;   // (a row of scales is `scale_stride` wide, NB or more)
}

}  // namespace

// Returns {packed [M,K/2] u8, block_scale [M,NB] e4m3 (UNswizzled), global_scale [1] f32}; with `tiles`,
// the block scale at whole 128 x 4 tiles (see the header).
std::tuple<at::Tensor, at::Tensor, at::Tensor>
quant_activation_cuda(const at::Tensor& x_bf16, ScaleTiles* tiles) {
    constexpr int64_t kTileRows = 128, kTileColumns = 4;
    if (x_bf16.is_meta()) {
        // (sizes as Dims: formulas inside a PlanTrace, plain numbers otherwise)
        const auto width = fb::dim(x_bf16, -1);
        const auto input = fb::gemm_rows(x_bf16, width).contiguous();
        const auto rows = fb::dim(input, 0);
        const auto blocks = foxburrow::plan::floordiv(width, 16);
        const auto packed = fb::empty({rows, foxburrow::plan::floordiv(width, 2)}, input.options().dtype(at::kByte));
        if (tiles) *tiles = {foxburrow::plan::ceildiv(rows, kTileRows), foxburrow::plan::ceildiv(blocks, kTileColumns)};
        const auto scales = tiles
            ? fb::empty({tiles->row_tiles * kTileRows, tiles->column_tiles * kTileColumns},
                        input.options().dtype(c10::kFloat8_e4m3fn))
            : fb::empty({rows, blocks}, input.options().dtype(c10::kFloat8_e4m3fn));
        const auto amax = fb::empty({rows, blocks}, input.options().dtype(at::kFloat));
        const auto global = at::empty({1}, input.options().dtype(at::kFloat));
        const auto bits = at::zeros({1}, input.options().dtype(at::kInt));
        return {packed, scales, global};
    }
    TORCH_CHECK(x_bf16.scalar_type() == torch::kBFloat16,
                "quant_activation_cuda: input must be bf16");
    const int64_t K = fb::launch_size(x_bf16, -1);
    TORCH_CHECK(K % kBlock == 0, "quant_activation_cuda: K=", K,
                " must be a multiple of ", kBlock);

    auto x = x_bf16.reshape({-1, K}).contiguous();
    const int64_t M  = fb::launch_size(x, 0);
    const int64_t NB = K / kBlock;
    const auto dev = x.device();

    // CRITICAL: raw <<<>>> launches go to the AMBIENT current device, not x's.
    // Without this guard a job on cuda:1 launches on cuda:0 and reads x's
    // pointer as a wild address — a single IMA bricks the daemon's context.
    c10::cuda::CUDAGuard guard(dev);
    auto stream = at::cuda::getCurrentCUDAStream(dev.index());

    auto packed  = at::empty({M, K / 2}, at::TensorOptions().device(dev)
                                             .dtype(torch::kUInt8));
    const int64_t scale_rows   = tiles ? (M + kTileRows - 1) / kTileRows * kTileRows : M;
    const int64_t scale_stride = tiles ? (NB + kTileColumns - 1) / kTileColumns * kTileColumns : NB;
    if (tiles) *tiles = {foxburrow::plan::Dim(scale_rows / kTileRows), foxburrow::plan::Dim(scale_stride / kTileColumns)};
    auto bs      = at::empty({scale_rows, scale_stride}, at::TensorOptions().device(dev)
                                          .dtype(torch::kFloat8_e4m3fn));
    // (what the kernel below does not write is zeros: the rows past M, one run at the end; and, where
    // the layer's NB is not whole tiles, the columns past NB, for which the whole tensor is cleared.
    // The scales are one byte each.)
    if (scale_stride != NB)
        AT_CUDA_CHECK(cudaMemsetAsync(bs.data_ptr(), 0, static_cast<std::size_t>(scale_rows * scale_stride),
                                      stream.stream()));
    else if (scale_rows != M)
        AT_CUDA_CHECK(cudaMemsetAsync(static_cast<char*>(bs.data_ptr()) + M * scale_stride, 0,
                                      static_cast<std::size_t>((scale_rows - M) * scale_stride), stream.stream()));
    auto amax    = at::empty({M, NB}, at::TensorOptions().device(dev)
                                          .dtype(torch::kFloat32));
    auto global_scale = at::empty({1}, at::TensorOptions().device(dev)
                                           .dtype(torch::kFloat32));
    auto gmax_bits = at::zeros({1}, at::TensorOptions().device(dev)
                                        .dtype(torch::kInt32));

    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const int64_t total_blocks = M * NB;
    const int threads = 256;

    const int64_t blk1 = (total_blocks + threads - 1) / threads;
    blockamax_kernel<<<blk1, threads, 0, stream.stream()>>>(
        xp, amax.data_ptr<float>(), gmax_bits.data_ptr<int>(), total_blocks, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    global_scale_kernel<<<1, 1, 0, stream.stream()>>>(
        gmax_bits.data_ptr<int>(), global_scale.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int64_t total_bytes = M * (K / 2);
    const int64_t blk2 = (total_bytes + threads - 1) / threads;
    pack_kernel<<<blk2, threads, 0, stream.stream()>>>(
        xp, amax.data_ptr<float>(), global_scale.data_ptr<float>(),
        packed.data_ptr<uint8_t>(),
        reinterpret_cast<__nv_fp8_storage_t*>(bs.data_ptr()),
        M, K, NB, scale_stride);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {packed, bs, global_scale};
}

}  // namespace foxburrow::nvfp4

namespace foxburrow::nvfp4 {
namespace {
__global__ void dequantize_weight_kernel(const uint8_t* packed,
    const __nv_fp8_e4m3* scale, __nv_bfloat16* output, float global,
    int64_t rows, int64_t width, bool blocked) {
    const int64_t columns = width / 16, column_blocks = (columns + 3) / 4;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < rows * width; index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const auto row = index / width, column = index % width;
        const auto byte = packed[row * (width / 2) + column / 2];
        const int code = column % 2 ? byte & 15 : byte >> 4;
        const int magnitude = code & 7;
        float value = magnitude <= 4 ? magnitude * 0.5f : (magnitude == 5 ? 3.0f : (magnitude == 6 ? 4.0f : 6.0f));
        if (code & 8) value = -value;
        const auto scale_column = column / 16;
        const auto scale_index = blocked
            ? ((row / 128 * column_blocks + scale_column / 4) * 32 + row % 32) * 16
                + row % 128 / 32 * 4 + scale_column % 4
            : row * columns + scale_column;
        output[index] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(value, static_cast<float>(scale[scale_index])), global));
    }
}
}
at::Tensor dequantize_cuda(const at::Tensor& packed, const at::Tensor& scale,
    float global, std::int64_t width, bool blocked) {
    TORCH_CHECK(fb::rank(packed) == 2, "NVFP4 dequantization requires its exact packed layout");
    if (packed.is_meta())
        return at::empty({fb::weight_sizes(packed)[0], width}, packed.options().dtype(at::kBFloat16));   // (a weight's)
    TORCH_CHECK(packed.is_cuda() && packed.dim() == 2 && packed.scalar_type() == at::kByte &&
                packed.is_contiguous() && scale.device() == packed.device() && scale.is_contiguous() &&
                scale.scalar_type() == c10::kFloat8_e4m3fn && width > 0 && width % 16 == 0 &&
                packed.size(1) * 2 == width, "NVFP4 dequantization requires its exact packed layout");
    const auto rows = fb::launch_size(packed, 0), columns = width / 16;
    const auto scales = blocked ? ((rows + 127) / 128 * 128) * ((columns + 3) / 4 * 4) : rows * columns;
    TORCH_CHECK(scale.numel() == scales, "NVFP4 block-scale storage has the wrong padded layout");
    const c10::cuda::CUDAGuard device(packed.device());
    auto* arena = fb::FbCudaAllocator::instance().arena(packed.get_device());
    TORCH_CHECK(arena, "NVFP4 dequantization has no managed arena");
    auto claim = arena->device_claim();
    FB_CHECK_REASON(claim, ::foxburrow::ErrorReason::CardUnavailable, "NVFP4 dequantization device is unavailable");
    auto output = at::empty({rows, width}, packed.options().dtype(at::kBFloat16));
    if (rows) {
        const auto blocks = static_cast<unsigned>(std::min<int64_t>(65535, (rows * width + 255) / 256));
        dequantize_weight_kernel<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream(packed.get_device()).stream()>>>(
            packed.data_ptr<uint8_t>(), reinterpret_cast<const __nv_fp8_e4m3*>(scale.const_data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(output.mutable_data_ptr()), global, rows, width, blocked);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return output;
}
}
