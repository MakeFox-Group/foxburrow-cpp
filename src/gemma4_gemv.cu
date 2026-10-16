// W4A16 kernels for few-token steps (see gemma4_gemv.hpp).

#include "foxburrow/gemma4_gemv.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>

#include <stdexcept>

namespace foxburrow::gemma4 {

namespace {

constexpr int kWarps = 4;   // output rows per block

// The 8 int4 weights of one packed int32 (nibble n at bits 4n, stored q+8)
// against 8 bf16 activations.
__device__ __forceinline__ float dot8(std::uint32_t w, const uint4 xv) {
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 xf = __bfloat1622float2(x2[j]);
        s += static_cast<float>(static_cast<int>((w >> (8 * j)) & 0xF) - 8) * xf.x;
        s += static_cast<float>(static_cast<int>((w >> (8 * j + 4)) & 0xF) - 8) * xf.y;
    }
    return s;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ void store(__nv_bfloat16* y, long long i, float v) { y[i] = __float2bfloat16(v); }
__device__ __forceinline__ void store(float* y, long long i, float v) { y[i] = v; }

// y[m, n] = sum_k x[m, k] W[n, k], one warp per n, every m at once.
template <typename Out>
__global__ void gemv_kernel(const __nv_bfloat16* __restrict__ x, const std::uint32_t* __restrict__ packed,
                            const __nv_bfloat16* __restrict__ scales, Out* __restrict__ y,
                            int M, int N, int K) {
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * kWarps + (threadIdx.x >> 5);
    if (n >= N) return;
    const int words = K / 8;
    const std::uint32_t* wrow = packed + static_cast<long long>(n) * words;
    const __nv_bfloat16* srow = scales + static_cast<long long>(n) * (K / 32);
    float acc[kGemvMaxTokens];
#pragma unroll
    for (int m = 0; m < kGemvMaxTokens; ++m) acc[m] = 0.f;
    for (int i = lane; i < words; i += 32) {
        const std::uint32_t w = wrow[i];
        const float s = __bfloat162float(srow[i >> 2]);
#pragma unroll
        for (int m = 0; m < kGemvMaxTokens; ++m) {
            if (m >= M) break;
            const uint4 xv = *reinterpret_cast<const uint4*>(x + static_cast<long long>(m) * K + 8 * i);
            acc[m] += s * dot8(w, xv);
        }
    }
#pragma unroll
    for (int m = 0; m < kGemvMaxTokens; ++m) {
        if (m >= M) break;
        const float v = warp_sum(acc[m]);
        if (lane == 0) store(y, static_cast<long long>(m) * N + n, v);
    }
}

// One (token, slot) pair per blockIdx.y: rows of that pair's expert against
// that pair's input row. `x_div` maps a pair to its input row (top_k for the
// gate/up input shared by a token's slots, 1 for the per-pair down input).
// With `route_weights`, the fp32 output is scaled by the pair's weight.
__global__ void expert_gemv_kernel(const __nv_bfloat16* __restrict__ x, int x_div, const std::int64_t* __restrict__ experts,
                                   const std::uint32_t* __restrict__ packed, const __nv_bfloat16* __restrict__ scales,
                                   int N, int K, __nv_bfloat16* __restrict__ y_bf16, float* __restrict__ y_f32,
                                   const float* __restrict__ route_weights) {
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * kWarps + (threadIdx.x >> 5);
    const int pair = blockIdx.y;
    if (n >= N) return;
    const long long e = experts[pair];
    const int words = K / 8;
    const std::uint32_t* wrow = packed + (e * N + n) * words;
    const __nv_bfloat16* srow = scales + (e * N + n) * (K / 32);
    const __nv_bfloat16* xrow = x + static_cast<long long>(pair / x_div) * K;
    float acc = 0.f;
    for (int i = lane; i < words; i += 32) {
        const uint4 xv = *reinterpret_cast<const uint4*>(xrow + 8 * i);
        acc += __bfloat162float(srow[i >> 2]) * dot8(wrow[i], xv);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if (y_f32) y_f32[static_cast<long long>(pair) * N + n] = acc * route_weights[pair];
        else y_bf16[static_cast<long long>(pair) * N + n] = __float2bfloat16(acc);
    }
}

// h[p, i] = GELU-tanh(gate[p, i]) * up[p, i], the gate/up rows rounded to
// bf16 first as the reference's bf16 matmul output is.
__global__ void geglu_kernel(const __nv_bfloat16* __restrict__ gate_up, __nv_bfloat16* __restrict__ h, int pairs, int I) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(pairs) * I) return;
    const long long p = idx / I, i = idx % I;
    const float g = __bfloat162float(gate_up[p * 2 * I + i]);
    const float u = __bfloat162float(gate_up[p * 2 * I + I + i]);
    const float c = 0.7978845608028654f * (g + 0.044715f * g * g * g);
    const float act = __bfloat162float(__float2bfloat16(0.5f * g * (1.f + tanhf(c))));
    h[idx] = __float2bfloat16(act * u);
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
    require(M >= 1 && M <= kGemvMaxTokens, "M out of range");
    require(K % 32 == 0 && packed.scalar_type() == torch::kInt32 && packed.is_contiguous()
            && packed.sizes() == torch::IntArrayRef({N, K / 8}), "packed must be contiguous int32 [N, K/8]");
    require(scales.scalar_type() == torch::kBFloat16 && scales.is_contiguous()
            && scales.sizes() == torch::IntArrayRef({N, K / 32}), "scales must be contiguous bf16 [N, K/32]");
    auto y = torch::empty({M, N}, x.options().dtype(fp32_out ? torch::kFloat32 : torch::kBFloat16));
    const c10::cuda::CUDAGuard guard(x.device());
    const dim3 grid(static_cast<unsigned>((N + kWarps - 1) / kWarps));
    const auto stream = at::cuda::getCurrentCUDAStream();
    if (fp32_out)
        gemv_kernel<float><<<grid, 32 * kWarps, 0, stream>>>(bf(x), u32(packed), bf(scales), y.data_ptr<float>(),
            static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
    else
        gemv_kernel<__nv_bfloat16><<<grid, 32 * kWarps, 0, stream>>>(bf(x), u32(packed), bf(scales), bf_mut(y),
            static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

torch::Tensor int4_experts(const torch::Tensor& x, const torch::Tensor& experts, const torch::Tensor& weights,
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
    const auto pairs = M * top_k;
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    auto gate_up = torch::empty({pairs, I2}, x.options());
    expert_gemv_kernel<<<dim3(static_cast<unsigned>((I2 + kWarps - 1) / kWarps), static_cast<unsigned>(pairs)), 32 * kWarps, 0, stream>>>(
        bf(x), static_cast<int>(top_k), experts.data_ptr<std::int64_t>(), u32(gate_up_packed), bf(gate_up_scales),
        static_cast<int>(I2), static_cast<int>(H), bf_mut(gate_up), nullptr, nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto h = torch::empty({pairs, I}, x.options());
    const auto n_h = pairs * I;
    geglu_kernel<<<static_cast<unsigned>((n_h + 255) / 256), 256, 0, stream>>>(bf(gate_up), bf_mut(h), static_cast<int>(pairs), static_cast<int>(I));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto parts = torch::empty({pairs, H}, x.options().dtype(torch::kFloat32));
    expert_gemv_kernel<<<dim3(static_cast<unsigned>((H + kWarps - 1) / kWarps), static_cast<unsigned>(pairs)), 32 * kWarps, 0, stream>>>(
        bf(h), 1, experts.data_ptr<std::int64_t>(), u32(down_packed), bf(down_scales),
        static_cast<int>(H), static_cast<int>(I), nullptr, parts.data_ptr<float>(), weights.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto out = torch::empty({M, H}, x.options());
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
            && scales.sizes() == torch::IntArrayRef(scale_sizes), "scales must be contiguous bf16 [..., in/32]");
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
