// Fused kernels for the MOSS-Image family (moss_kernels.hpp).
//
// GATED DELTANET PREFILL. Qwen3.5's linear-attention layers carry a 128x128
// fp32 state per value head that every token rewrites. The reference runs the
// chunked WY form in ~60 small tensor ops per chunk; a prompt is a few hundred
// tokens, so the honest cost there is launch count, not arithmetic. This kernel
// runs the exact recurrence instead: one block per value head, thread j owns
// column j of the state (128 fp32 in registers), and each token is three short
// reductions. q/k L2 normalisation, the beta/g gates and the gated RMSNorm on
// the output are folded into the same pass, so the layer's whole core is one
// launch reading conv/ab/z once and writing bf16 once.
//
// SITU and the q/k norm+RoPE chains replace 6-8 elementwise launches each on
// the DiT's [tokens, 3072..16384] tensors.

#include "foxburrow/plan_access.hpp"
#include "foxburrow/moss_kernels.hpp"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>

namespace foxburrow::moss {

namespace {

constexpr int kHeadWidth = 128;

__device__ __forceinline__ float load_f32(const void* p, long long i, c10::ScalarType t) {
    switch (t) {
        case c10::ScalarType::BFloat16: return __bfloat162float(static_cast<const __nv_bfloat16*>(p)[i]);
        case c10::ScalarType::Half:     return __half2float(static_cast<const __half*>(p)[i]);
        default:                        return static_cast<const float*>(p)[i];
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

// Sum over a 128-thread block (four warps). `scratch` holds 4 floats per value;
// the trailing sync makes the scratch reusable by the next call.
__device__ __forceinline__ float block128_sum(float v, float* scratch) {
    v = warp_sum(v);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    const float total = scratch[0] + scratch[1] + scratch[2] + scratch[3];
    __syncthreads();
    return total;
}

__device__ __forceinline__ float2 block128_sum2(float a, float b, float* scratch) {
    a = warp_sum(a);
    b = warp_sum(b);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { scratch[warp] = a; scratch[4 + warp] = b; }
    __syncthreads();
    const float2 total{scratch[0] + scratch[1] + scratch[2] + scratch[3],
                       scratch[4] + scratch[5] + scratch[6] + scratch[7]};
    __syncthreads();
    return total;
}

__global__ void __launch_bounds__(kHeadWidth)
gated_delta_prefill_kernel(const __nv_bfloat16* __restrict__ conv, long long conv_stride,
                           const __nv_bfloat16* __restrict__ ab, long long ab_stride,
                           const void* __restrict__ z, long long z_stride, c10::ScalarType z_type,
                           const void* __restrict__ a_log, c10::ScalarType a_log_type,
                           const void* __restrict__ dt_bias, c10::ScalarType dt_type,
                           const void* __restrict__ norm_w, c10::ScalarType norm_type,
                           __nv_bfloat16* __restrict__ out,
                           long long tokens, int key_heads, int value_heads, float eps)
{
    const int head = blockIdx.x;
    const int j = threadIdx.x;
    const int key_head = head / (value_heads / key_heads);
    const long long q_col = static_cast<long long>(key_head) * kHeadWidth;
    const long long k_col = static_cast<long long>(key_heads) * kHeadWidth + q_col;
    const long long v_col = 2LL * key_heads * kHeadWidth + static_cast<long long>(head) * kHeadWidth;
    const float decay_rate = -expf(load_f32(a_log, head, a_log_type));
    const float bias = load_f32(dt_bias, head, dt_type);
    const float weight_j = load_f32(norm_w, j, norm_type);
    const float query_scale = rsqrtf(static_cast<float>(kHeadWidth));

    __shared__ float sq[kHeadWidth];
    __shared__ float sk[kHeadWidth];
    __shared__ float scratch[8];

    float state[kHeadWidth];
    #pragma unroll
    for (int i = 0; i < kHeadWidth; ++i) state[i] = 0.f;

    for (long long t = 0; t < tokens; ++t) {
        const __nv_bfloat16* row = conv + t * conv_stride;
        const float qv = __bfloat162float(row[q_col + j]);
        const float kv = __bfloat162float(row[k_col + j]);
        const float vv = __bfloat162float(row[v_col + j]);
        const float2 norms = block128_sum2(qv * qv, kv * kv, scratch);
        sq[j] = qv * rsqrtf(norms.x + 1e-6f) * query_scale;
        sk[j] = kv * rsqrtf(norms.y + 1e-6f);
        __syncthreads();

        const float a = __bfloat162float(ab[t * ab_stride + head]);
        const float b = __bfloat162float(ab[t * ab_stride + value_heads + head]);
        const float softplus = a + bias > 20.f ? a + bias : log1pf(expf(a + bias));
        const float decay = expf(decay_rate * softplus);
        const float beta = 1.f / (1.f + expf(-b));

        float memory = 0.f;
        #pragma unroll
        for (int i = 0; i < kHeadWidth; ++i) {
            state[i] *= decay;
            memory = fmaf(state[i], sk[i], memory);
        }
        const float delta = (vv - memory) * beta;
        float o = 0.f;
        #pragma unroll
        for (int i = 0; i < kHeadWidth; ++i) {
            state[i] = fmaf(sk[i], delta, state[i]);
            o = fmaf(state[i], sq[i], o);
        }
        // The reference rounds the core output to bf16 before its gated norm.
        o = __bfloat162float(__float2bfloat16(o));
        const float variance = block128_sum(o * o, scratch) / static_cast<float>(kHeadWidth);
        const float normed = __bfloat162float(__float2bfloat16(o * rsqrtf(variance + eps)));
        const float gate = load_f32(z, t * z_stride + static_cast<long long>(head) * kHeadWidth + j, z_type);
        const float silu = gate / (1.f + expf(-gate));
        const float scaled = weight_j * normed;
        out[t * value_heads * kHeadWidth + static_cast<long long>(head) * kHeadWidth + j] =
            __float2bfloat16(scaled * silu);
        __syncthreads();   // sq/sk are rewritten by the next token
    }
}

template <int K>
__global__ void causal_conv_silu_kernel(const __nv_bfloat16* __restrict__ x, long long stride,
                                        const void* __restrict__ w, c10::ScalarType w_type,
                                        __nv_bfloat16* __restrict__ out,
                                        long long tokens, int channels)
{
    const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= tokens * channels) return;
    const long long t = index / channels;
    const int c = static_cast<int>(index % channels);
    float acc = 0.f;
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        const long long source = t - (K - 1) + k;
        if (source < 0) continue;
        acc = fmaf(load_f32(w, static_cast<long long>(c) * K + k, w_type),
                   __bfloat162float(x[source * stride + c]), acc);
    }
    // conv1d writes bf16, then SiLU runs on that bf16 value.
    const float rounded = __bfloat162float(__float2bfloat16(acc));
    out[index] = __float2bfloat16(rounded / (1.f + expf(-rounded)));
}

template <typename T>
__device__ __forceinline__ float as_f32(T v);
template <> __device__ __forceinline__ float as_f32<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
template <> __device__ __forceinline__ float as_f32<__half>(__half v) { return __half2float(v); }
template <> __device__ __forceinline__ float as_f32<float>(float v) { return v; }
template <typename T>
__device__ __forceinline__ T from_f32(float v);
template <> __device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) { return __float2bfloat16(v); }
template <> __device__ __forceinline__ __half from_f32<__half>(float v) { return __float2half(v); }
template <> __device__ __forceinline__ float from_f32<float>(float v) { return v; }

template <typename T>
__global__ void situ_kernel(const T* __restrict__ hg, T* __restrict__ out, long long rows, int width)
{
    const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= rows * width) return;
    const long long r = index / width;
    const int c = static_cast<int>(index % width);
    const float hidden = as_f32(hg[r * 2LL * width + c]);
    const float gate = as_f32(hg[r * 2LL * width + width + c]);
    const float sig = 1.f / (1.f + expf(-gate));
    out[index] = from_f32<T>((4.f * tanhf(gate * 0.25f) * sig) * (25.f * tanhf(hidden * 0.04f)));
}

// One warp per (token, head): 128 columns, four per lane, lane l holding
// columns l, l+32 (first half) and l+64, l+96 (their rotary partners).
template <typename T>
__global__ void qk_norm_rope_kernel(const T* __restrict__ x, long long stride, long long col,
                                    const void* __restrict__ weight, c10::ScalarType weight_type,
                                    const float* __restrict__ cosine, const float* __restrict__ sine,
                                    T* __restrict__ out, long long tokens, int heads, float eps)
{
    const long long warp = (static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= tokens * heads) return;
    const long long n = warp / heads;
    const int h = static_cast<int>(warp % heads);
    const T* row = x + n * stride + col + static_cast<long long>(h) * kHeadWidth;
    float v[4];
    float squares = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = as_f32(row[lane + 32 * i]);
        squares += v[i] * v[i];
    }
    const float inverse = rsqrtf(warp_sum(squares) / static_cast<float>(kHeadWidth) + eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        v[i] = as_f32(from_f32<T>(v[i] * inverse)) * load_f32(weight, lane + 32 * i, weight_type);
    T* target = out + (static_cast<long long>(h) * tokens + n) * kHeadWidth;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int column = lane + 32 * i;           // < 64
        const float c = cosine[n * (kHeadWidth / 2) + column];
        const float s = sine[n * (kHeadWidth / 2) + column];
        const float first = as_f32(from_f32<T>(v[i]));
        const float second = as_f32(from_f32<T>(v[i + 2]));
        target[column] = from_f32<T>(first * c - second * s);
        target[column + 64] = from_f32<T>(second * c + first * s);
    }
}


template <typename In, typename Out>
__global__ void rms_norm_modulate_kernel(const In* __restrict__ x, const void* __restrict__ weight,
                                         c10::ScalarType weight_type, const void* __restrict__ scale,
                                         c10::ScalarType scale_type, const void* __restrict__ shift,
                                         c10::ScalarType shift_type, Out* __restrict__ out,
                                         int cols, float eps, bool round_bf16)
{
    const long long row = blockIdx.x;
    const In* source = x + row * cols;
    float squares = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = as_f32(source[c]);
        squares += v * v;
    }
    __shared__ float partial[32];
    squares = warp_sum(squares);
    if ((threadIdx.x & 31) == 0) partial[threadIdx.x >> 5] = squares;
    __syncthreads();
    if (threadIdx.x < 32) {
        float total = threadIdx.x < (blockDim.x >> 5) ? partial[threadIdx.x] : 0.f;
        total = warp_sum(total);
        if (threadIdx.x == 0) partial[0] = total;
    }
    __syncthreads();
    const float inverse = rsqrtf(partial[0] / static_cast<float>(cols) + eps);
    Out* target = out + row * cols;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float normed = as_f32(from_f32<In>(as_f32(source[c]) * inverse));
        float weighted;
        if (round_bf16) {
            // The release's bf16 RMSNorm: y.to(bf16) * weight, a bf16 product.
            normed = __bfloat162float(__float2bfloat16(normed));
            weighted = __bfloat162float(__float2bfloat16(normed * load_f32(weight, c, weight_type)));
        } else {
            weighted = normed * load_f32(weight, c, weight_type);
        }
        const float value = weighted * (1.f + load_f32(scale, c, scale_type)) + load_f32(shift, c, shift_type);
        target[c] = from_f32<Out>(value);
    }
}

template <typename F>
void with_float_type(c10::ScalarType type, const char* who, F&& body) {
    switch (type) {
        case c10::ScalarType::BFloat16: body(__nv_bfloat16{}); break;
        case c10::ScalarType::Half:     body(__half{}); break;
        case c10::ScalarType::Float:    body(float{}); break;
        default: TORCH_CHECK(false, who, ": unsupported dtype ", type);
    }
}

}  // namespace

torch::Tensor causal_conv_silu(const torch::Tensor& x, const torch::Tensor& weight) {
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.stride(1) == 1,
                "causal_conv_silu: x must be bf16 [T, C] with unit column stride");
    TORCH_CHECK(fb::rank(weight) >= 1, "causal_conv_silu: the weight must be [C, ...]");
    const auto channels = fb::weight_sizes(weight)[0];   // (a weight's: constants of the key)
    const auto width = fb::weight_numel(weight) / channels;
    TORCH_CHECK(width == 4 && x.size(1) >= channels, "causal_conv_silu: kernel width 4 over the first channels");
    auto out = fb::empty({fb::dim(x, 0), channels}, x.options());   // (Dims: formulas in a PlanTrace)
    if (x.is_meta()) return out;
    const auto tokens = fb::launch_size(x, 0);
    if (!tokens) return out;
    TORCH_CHECK(x.is_cuda() && weight.device() == x.device(), "causal_conv_silu: CUDA tensors on one device");
    c10::cuda::CUDAGuard guard(x.device());
    const auto w = weight.contiguous();
    const long long total = tokens * channels;
    const int threads = 256;
    causal_conv_silu_kernel<4><<<static_cast<unsigned>((total + threads - 1) / threads), threads, 0,
        at::cuda::getCurrentCUDAStream(x.device().index()).stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr()), fb::launch_stride(x, 0),
        w.const_data_ptr(), w.scalar_type(),
        reinterpret_cast<__nv_bfloat16*>(out.mutable_data_ptr()), tokens, static_cast<int>(channels));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor gated_delta_prefill(const torch::Tensor& conv, const torch::Tensor& ab,
                                  const torch::Tensor& z, const torch::Tensor& A_log,
                                  const torch::Tensor& dt_bias, const torch::Tensor& norm_weight,
                                  int64_t key_heads, int64_t value_heads, double eps) {
    TORCH_CHECK(conv.dim() == 2 && conv.scalar_type() == torch::kBFloat16 && conv.stride(1) == 1,
                "gated_delta_prefill: conv must be bf16 [T, C]");
    TORCH_CHECK(conv.size(1) >= 2 * key_heads * kHeadWidth + value_heads * kHeadWidth,
                "gated_delta_prefill: conv width does not hold q, k and v");
    TORCH_CHECK(ab.dim() == 2 && ab.scalar_type() == torch::kBFloat16 && ab.stride(1) == 1 &&
                ab.size(1) >= 2 * value_heads, "gated_delta_prefill: ab must be bf16 [T, 2*Hv]");
    TORCH_CHECK(z.dim() == 2 && z.stride(1) == 1 && z.size(1) >= value_heads * kHeadWidth,
                "gated_delta_prefill: z must be [T, Hv*Dv]");
    TORCH_CHECK(value_heads % key_heads == 0, "gated_delta_prefill: value heads must be a multiple of key heads");
    TORCH_CHECK(norm_weight.numel() == kHeadWidth, "gated_delta_prefill: head width 128 only");
    auto out = fb::empty({fb::dim(conv, 0), value_heads * kHeadWidth}, conv.options());
    if (conv.is_meta() || !fb::launch_size(conv, 0)) return out;
    for (const auto* t : {&ab, &z, &A_log, &dt_bias, &norm_weight})
        TORCH_CHECK(conv.is_cuda() && t->device() == conv.device(), "gated_delta_prefill: CUDA tensors on one device");
    c10::cuda::CUDAGuard guard(conv.device());
    const auto a_log = A_log.contiguous(), bias = dt_bias.contiguous(), norm = norm_weight.contiguous();
    gated_delta_prefill_kernel<<<static_cast<unsigned>(value_heads), kHeadWidth, 0,
        at::cuda::getCurrentCUDAStream(conv.device().index()).stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(conv.const_data_ptr()), fb::launch_stride(conv, 0),
        reinterpret_cast<const __nv_bfloat16*>(ab.const_data_ptr()), fb::launch_stride(ab, 0),
        z.const_data_ptr(), fb::launch_stride(z, 0), z.scalar_type(),
        a_log.const_data_ptr(), a_log.scalar_type(),
        bias.const_data_ptr(), bias.scalar_type(),
        norm.const_data_ptr(), norm.scalar_type(),
        reinterpret_cast<__nv_bfloat16*>(out.mutable_data_ptr()),
        fb::launch_size(conv, 0), static_cast<int>(key_heads), static_cast<int>(value_heads), static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor situ(const torch::Tensor& hg) {
    TORCH_CHECK(hg.dim() >= 1 && hg.size(-1) % 2 == 0, "situ: expected [..., 2F]");
    const auto input = hg.contiguous();
    auto shape = fb::shape(input);
    shape.back() = floordiv(shape.back(), 2);
    auto out = fb::empty(shape, input.options());
    if (hg.is_meta() || !fb::launch_numel(out)) return out;
    TORCH_CHECK(hg.is_cuda(), "situ: CUDA only");
    c10::cuda::CUDAGuard guard(hg.device());
    const long long width = fb::launch_size(input, -1) / 2;
    const long long rows = fb::launch_numel(input) / (2 * width);
    const long long total = rows * width;
    const int threads = 256;
    with_float_type(input.scalar_type(), "situ", [&](auto element) {
        using T = decltype(element);
        situ_kernel<T><<<static_cast<unsigned>((total + threads - 1) / threads), threads, 0,
            at::cuda::getCurrentCUDAStream(hg.device().index()).stream()>>>(
            reinterpret_cast<const T*>(input.const_data_ptr()),
            reinterpret_cast<T*>(out.mutable_data_ptr()), rows, static_cast<int>(width));
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor qk_norm_rope(const torch::Tensor& x, int64_t col, int64_t heads,
                           const torch::Tensor& weight, const torch::Tensor& cos,
                           const torch::Tensor& sin, double eps) {
    TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1 && col + heads * kHeadWidth <= x.size(1),
                "qk_norm_rope: x must be [N, >= col + H*128] with unit column stride");
    TORCH_CHECK(weight.numel() == kHeadWidth, "qk_norm_rope: head width 128 only");
    // (the token count a Dim: inside a PlanTrace the tables' rows are a formula of it)
    TORCH_CHECK(fb::rank(cos) == 2 && fb::dim(cos, 0) == fb::dim(x, 0) && fb::dim(cos, 1) == kHeadWidth / 2 &&
                sin.sizes() == cos.sizes() && cos.scalar_type() == torch::kFloat &&
                sin.scalar_type() == torch::kFloat, "qk_norm_rope: cos/sin must be fp32 [N, 64]");
    auto out = fb::empty({1, heads, fb::dim(x, 0), kHeadWidth}, x.options());
    if (x.is_meta()) return out;
    const auto tokens = fb::launch_size(x, 0);
    if (!tokens) return out;
    TORCH_CHECK(x.is_cuda() && weight.device() == x.device() && cos.device() == x.device() &&
                sin.device() == x.device(), "qk_norm_rope: CUDA tensors on one device");
    c10::cuda::CUDAGuard guard(x.device());
    const auto c = cos.contiguous(), s = sin.contiguous(), w = weight.contiguous();
    const long long warps = tokens * heads;
    const int threads = 256;
    with_float_type(x.scalar_type(), "qk_norm_rope", [&](auto element) {
        using T = decltype(element);
        qk_norm_rope_kernel<T><<<static_cast<unsigned>((warps * 32 + threads - 1) / threads), threads, 0,
            at::cuda::getCurrentCUDAStream(x.device().index()).stream()>>>(
            reinterpret_cast<const T*>(x.const_data_ptr()), fb::launch_stride(x, 0), col,
            w.const_data_ptr(), w.scalar_type(), c.const_data_ptr<float>(), s.const_data_ptr<float>(),
            reinterpret_cast<T*>(out.mutable_data_ptr()), tokens, static_cast<int>(heads),
            static_cast<float>(eps));
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor rms_norm_modulate(const torch::Tensor& x, const torch::Tensor& weight,
                                const torch::Tensor& scale, const torch::Tensor& shift,
                                double eps, c10::ScalarType out_dtype, bool round_normed_bf16) {
    TORCH_CHECK(x.dim() == 2 && x.is_contiguous(), "rms_norm_modulate: x must be contiguous [N, C]");
    const auto dim_cols = fb::dim(x, 1);
    TORCH_CHECK(fb::weight_numel(weight) == dim_cols && fb::numel(scale) == dim_cols && fb::numel(shift) == dim_cols,
                "rms_norm_modulate: weight/scale/shift must hold C values");
    auto out = fb::empty({fb::dim(x, 0), dim_cols}, x.options().dtype(out_dtype));
    if (x.is_meta()) return out;
    const auto rows = fb::launch_size(x, 0), cols = fb::launch_size(x, 1);
    if (!rows) return out;
    TORCH_CHECK(x.is_cuda() && weight.device() == x.device() && scale.device() == x.device() &&
                shift.device() == x.device(), "rms_norm_modulate: CUDA tensors on one device");
    c10::cuda::CUDAGuard guard(x.device());
    const auto w = weight.contiguous(), sc = scale.contiguous(), sh = shift.contiguous();
    const auto stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();
    with_float_type(x.scalar_type(), "rms_norm_modulate", [&](auto input) {
        using In = decltype(input);
        with_float_type(out_dtype, "rms_norm_modulate", [&](auto output) {
            using Out = decltype(output);
            rms_norm_modulate_kernel<In, Out><<<static_cast<unsigned>(rows), 256, 0, stream>>>(
                reinterpret_cast<const In*>(x.const_data_ptr()), w.const_data_ptr(), w.scalar_type(),
                sc.const_data_ptr(), sc.scalar_type(), sh.const_data_ptr(), sh.scalar_type(),
                reinterpret_cast<Out*>(out.mutable_data_ptr()), static_cast<int>(cols), static_cast<float>(eps),
                round_normed_bf16);
        });
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace foxburrow::moss
