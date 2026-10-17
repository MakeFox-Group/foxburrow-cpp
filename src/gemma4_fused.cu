#include "foxburrow/gemma4_fused.hpp"

#include "foxburrow/cuda_block_sum.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace foxburrow::gemma4 {

namespace {

using foxburrow::cuda::block_sum;

// The fused norm kernels' block (fused_norm.cu rms_norm_w_kernel, the form for
// rows wider than 256): 256 threads, thread t holding columns t, t + 256, ...,
// summing its squares in that order, then the shared block sum. So each norm's
// scale here is bit for bit theirs, and so is each output: x * inv, times the
// weight, rounded to bf16. A residual add is the bf16 add's: both in fp32, the
// sum rounded; the layer scalar multiplies in fp32 as a scalar operand does.
constexpr int kThreads = 256;
constexpr int kPerThread = 16;
constexpr int kMaxHidden = kThreads * kPerThread;
constexpr int kMinHidden = kThreads + 1;   // narrower rows take the warp form there

__device__ __forceinline__ float rnd(float v) { return __bfloat162float(__float2bfloat16(v)); }

// One row's slice: v[i] is column threadIdx.x + i * kThreads (0 past the row,
// which adds nothing to a sum of squares).
__device__ __forceinline__ void load(const __nv_bfloat16* __restrict__ row, int H, float (&v)[kPerThread]) {
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
        const int c = threadIdx.x + i * kThreads;
        v[i] = c < H ? __bfloat162float(row[c]) : 0.f;
    }
}

// The row's norm scale. Each call gets its own `red`: a second block sum on
// the same words could overwrite them before every thread has read the first.
__device__ __forceinline__ float scale_of(const float (&v)[kPerThread], int H, float eps, float* red) {
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) ss += v[i] * v[i];
    return rsqrtf(block_sum(ss, red) / static_cast<float>(H) + eps);
}

// Every input of a tail, its norm weights too, is read before the first block
// sum: a load the compiler leaves after a barrier waited a DRAM round trip of
// its own, one a phase (the weights are cold: a step streams the whole model
// through L2).
__global__ void __launch_bounds__(kThreads) attention_tail_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ o,
    const __nv_bfloat16* __restrict__ post_attention_norm, const __nv_bfloat16* __restrict__ pre_ffw_norm,
    const __nv_bfloat16* __restrict__ pre_ffw_norm_2, const __nv_bfloat16* __restrict__ router_scale,
    float inv_sqrt_hidden, __nv_bfloat16* __restrict__ x_out, __nv_bfloat16* __restrict__ m_out,
    __nv_bfloat16* __restrict__ u_out, __nv_bfloat16* __restrict__ r_out, int H, float eps) {
    __shared__ float red[2][kThreads / 32];
    const long long base = static_cast<long long>(blockIdx.x) * H;
    float ov[kPerThread], xv[kPerThread], w_post[kPerThread], w_m[kPerThread], w_u[kPerThread], w_r[kPerThread];
    load(o + base, H, ov);
    load(x + base, H, xv);
    load(post_attention_norm, H, w_post);
    load(pre_ffw_norm, H, w_m);
    load(pre_ffw_norm_2, H, w_u);
    if (r_out != nullptr) load(router_scale, H, w_r);
    const float inv_o = scale_of(ov, H, eps, red[0]);
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
        const int c = threadIdx.x + i * kThreads;
        xv[i] = c < H ? rnd(xv[i] + rnd(ov[i] * inv_o * w_post[i])) : 0.f;
    }
    const float inv = scale_of(xv, H, eps, red[1]);
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
        const int c = threadIdx.x + i * kThreads;
        if (c >= H) break;
        x_out[base + c] = __float2bfloat16(xv[i]);
        m_out[base + c] = __float2bfloat16(xv[i] * inv * w_m[i]);
        u_out[base + c] = __float2bfloat16(xv[i] * inv * w_u[i]);
        // The router's input, its kernel's steps (router_logits_kernel): the
        // weightless norm (this same scale), times router_scale, times
        // 1/sqrt(hidden), each rounded to bf16.
        if (r_out != nullptr) {
            const float n = rnd(xv[i] * inv);
            const float s = rnd(n * w_r[i]);
            r_out[base + c] = __float2bfloat16(s * inv_sqrt_hidden);
        }
    }
}

__global__ void __launch_bounds__(kThreads) feed_forward_tail_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ dense,
    const __nv_bfloat16* __restrict__ experts, const __nv_bfloat16* __restrict__ post_ffw_norm_1,
    const __nv_bfloat16* __restrict__ post_ffw_norm_2, const __nv_bfloat16* __restrict__ post_ffw_norm,
    float layer_scalar, const __nv_bfloat16* __restrict__ next_input_norm, __nv_bfloat16* __restrict__ x_out,
    __nv_bfloat16* __restrict__ h_out, int H, float eps) {
    __shared__ float red[4][kThreads / 32];
    const long long base = static_cast<long long>(blockIdx.x) * H;
    float dv[kPerThread], ev[kPerThread], xv[kPerThread];
    float w_d[kPerThread], w_e[kPerThread], w_m[kPerThread], w_next[kPerThread];
    load(dense + base, H, dv);
    load(experts + base, H, ev);
    load(x + base, H, xv);
    load(post_ffw_norm_1, H, w_d);
    load(post_ffw_norm_2, H, w_e);
    load(post_ffw_norm, H, w_m);
    if (next_input_norm != nullptr) load(next_input_norm, H, w_next);
    const float inv_d = scale_of(dv, H, eps, red[0]);
    const float inv_e = scale_of(ev, H, eps, red[1]);
    // mixed = norm(dense) + norm(experts), into dv
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
        const int c = threadIdx.x + i * kThreads;
        dv[i] = c < H ? rnd(rnd(dv[i] * inv_d * w_d[i]) + rnd(ev[i] * inv_e * w_e[i])) : 0.f;
    }
    const float inv_m = scale_of(dv, H, eps, red[2]);
    // x2 = (x + norm(mixed)) * layer_scalar
    float x2[kPerThread];
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
        const int c = threadIdx.x + i * kThreads;
        x2[i] = c < H ? rnd(rnd(xv[i] + rnd(dv[i] * inv_m * w_m[i])) * layer_scalar) : 0.f;
    }
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
        const int c = threadIdx.x + i * kThreads;
        if (c >= H) break;
        x_out[base + c] = __float2bfloat16(x2[i]);
    }
    if (next_input_norm == nullptr) return;
    const float inv = scale_of(x2, H, eps, red[3]);
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
        const int c = threadIdx.x + i * kThreads;
        if (c >= H) break;
        h_out[base + c] = __float2bfloat16(x2[i] * inv * w_next[i]);
    }
}

const __nv_bfloat16* bf(const torch::Tensor& t) { return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr<at::BFloat16>()); }
__nv_bfloat16* bf_mut(torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>()); }

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("gemma4 fused tail: ") + what);
}

// x-like activations: contiguous bf16 [T, H] on x's card.
void require_rows(const torch::Tensor& t, const torch::Tensor& x, const char* what) {
    require(t.dim() == 2 && t.sizes() == x.sizes() && t.scalar_type() == torch::kBFloat16 && t.is_contiguous()
            && t.device() == x.device(), what);
}

// A norm weight: contiguous bf16 [H] on x's card.
void require_weight(const torch::Tensor& w, const torch::Tensor& x, const char* what) {
    require(w.defined() && w.numel() == x.size(1) && w.scalar_type() == torch::kBFloat16 && w.is_contiguous()
            && w.device() == x.device(), what);
}

}  // namespace

bool fused_tails_fit(const torch::Tensor& x) {
    return x.is_cuda() && x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.size(1) >= kMinHidden
        && x.size(1) <= kMaxHidden && x.size(0) <= std::numeric_limits<int>::max();
}

AttentionTail attention_tail(const torch::Tensor& x, const torch::Tensor& o, const torch::Tensor& post_attention_norm,
                             const torch::Tensor& pre_ffw_norm, const torch::Tensor& pre_ffw_norm_2, double eps,
                             const torch::Tensor& router_scale) {
    require(fused_tails_fit(x) && x.is_contiguous(), "x must be contiguous bf16 [T, hidden] on the card, hidden 257..4096");
    require_rows(o, x, "the attention output must be contiguous bf16 like x");
    require_weight(post_attention_norm, x, "post-attention norm must be bf16 [hidden] on x's card");
    require_weight(pre_ffw_norm, x, "pre-feed-forward norm must be bf16 [hidden] on x's card");
    require_weight(pre_ffw_norm_2, x, "second pre-feed-forward norm must be bf16 [hidden] on x's card");
    if (router_scale.defined()) require_weight(router_scale, x, "router scale must be bf16 [hidden] on x's card");
    AttentionTail out{torch::empty_like(x), torch::empty_like(x), torch::empty_like(x),
                      router_scale.defined() ? torch::empty_like(x) : torch::Tensor()};
    const auto T = x.size(0), H = x.size(1);
    if (T == 0) return out;
    const c10::cuda::CUDAGuard guard(x.device());
    // (the router kernel's own 1/sqrt(hidden): router_few)
    const auto inv_sqrt_hidden = static_cast<float>(1.0 / std::sqrt(static_cast<double>(H)));
    attention_tail_kernel<<<static_cast<unsigned>(T), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        bf(x), bf(o), bf(post_attention_norm), bf(pre_ffw_norm), bf(pre_ffw_norm_2),
        router_scale.defined() ? bf(router_scale) : nullptr, inv_sqrt_hidden, bf_mut(out.x), bf_mut(out.m),
        bf_mut(out.u), out.r.defined() ? bf_mut(out.r) : nullptr, static_cast<int>(H), static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

FeedForwardTail feed_forward_tail(const torch::Tensor& x, const torch::Tensor& dense, const torch::Tensor& experts,
                                  const torch::Tensor& post_ffw_norm_1, const torch::Tensor& post_ffw_norm_2,
                                  const torch::Tensor& post_ffw_norm, float layer_scalar,
                                  const torch::Tensor& next_input_norm, double eps) {
    require(fused_tails_fit(x) && x.is_contiguous(), "x must be contiguous bf16 [T, hidden] on the card, hidden 257..4096");
    require_rows(dense, x, "the dense MLP output must be contiguous bf16 like x");
    require_rows(experts, x, "the experts' output must be contiguous bf16 like x");
    require_weight(post_ffw_norm_1, x, "first post-feed-forward norm must be bf16 [hidden] on x's card");
    require_weight(post_ffw_norm_2, x, "second post-feed-forward norm must be bf16 [hidden] on x's card");
    require_weight(post_ffw_norm, x, "post-feed-forward norm must be bf16 [hidden] on x's card");
    if (next_input_norm.defined()) require_weight(next_input_norm, x, "next input norm must be bf16 [hidden] on x's card");
    FeedForwardTail out{torch::empty_like(x), next_input_norm.defined() ? torch::empty_like(x) : torch::Tensor()};
    const auto T = x.size(0), H = x.size(1);
    if (T == 0) return out;
    const c10::cuda::CUDAGuard guard(x.device());
    feed_forward_tail_kernel<<<static_cast<unsigned>(T), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        bf(x), bf(dense), bf(experts), bf(post_ffw_norm_1), bf(post_ffw_norm_2), bf(post_ffw_norm), layer_scalar,
        next_input_norm.defined() ? bf(next_input_norm) : nullptr, bf_mut(out.x),
        out.h.defined() ? bf_mut(out.h) : nullptr, static_cast<int>(H), static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace foxburrow::gemma4
