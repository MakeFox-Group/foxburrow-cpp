// Paged attention for the Gemma 4 engine: the simple, correct first kernels
// (see gemma4_attention.hpp). One block per (query token, query head), four
// warps sharing the token's key range, fp32 scores and online softmax, the
// warps merged in shared memory at the end.

#include "foxburrow/gemma4_attention.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>

#include <stdexcept>

namespace foxburrow::gemma4 {

namespace {

constexpr int kHeads = 16;
constexpr int kSlidingKv = 8, kSlidingD = 256, kSlidingPage = 16;
constexpr int kGlobalKv = 2, kGlobalD = 512, kGlobalPage = 64;
constexpr int kSlots = 5;
constexpr int kWarps = 4;

__global__ void write_sliding_kernel(__nv_bfloat16* pool, int group, int slot, const __nv_bfloat16* k,
                                     const __nv_bfloat16* v, const int* positions, const int* rows,
                                     const int* tables, int table_rows, int table_pages) {
    const int i = blockIdx.x;
    const int pos = positions[i];
    const int page = tables[(static_cast<long long>(group) * table_rows + rows[i]) * table_pages + pos / kSlidingPage];
    if (page < 0) return;
    const int t = pos % kSlidingPage;
    __nv_bfloat16* base = pool + (static_cast<long long>(page) * kSlots + slot) * kRegion;
    for (int e = threadIdx.x; e < kSlidingKv * kSlidingD; e += blockDim.x) {
        const int head = e / kSlidingD, d = e % kSlidingD;
        const long long off = (static_cast<long long>(head) * kSlidingPage + t) * kSlidingD + d;
        base[off] = k[static_cast<long long>(i) * kSlidingKv * kSlidingD + e];
        base[kSlidingKv * kSlidingPage * kSlidingD + off] = v[static_cast<long long>(i) * kSlidingKv * kSlidingD + e];
    }
}

__global__ void write_global_kernel(__nv_bfloat16* pool, int slot, const __nv_bfloat16* n, const int* positions,
                                    const int* rows, const int* tables, int table_rows, int table_pages) {
    const int i = blockIdx.x;
    const int pos = positions[i];
    const int page = tables[static_cast<long long>(rows[i]) * table_pages + pos / kGlobalPage];   // group 0
    if (page < 0) return;
    const int t = pos % kGlobalPage;
    __nv_bfloat16* base = pool + (static_cast<long long>(page) * kSlots + slot) * kRegion;
    for (int e = threadIdx.x; e < kGlobalKv * kGlobalD; e += blockDim.x) {
        const int head = e / kGlobalD, d = e % kGlobalD;
        base[(static_cast<long long>(head) * kGlobalPage + t) * kGlobalD + d] = n[static_cast<long long>(i) * kGlobalKv * kGlobalD + e];
    }
    (void)table_rows;
}

template <bool kGlobal>
__global__ void attention_kernel(__nv_bfloat16* out, const __nv_bfloat16* q, const __nv_bfloat16* pool,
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
        const __nv_bfloat16* base = pool + (static_cast<long long>(page) * kSlots + slot) * kRegion;
        float kx[E], vx[E];
        if constexpr (kGlobal) {
            const __nv_bfloat16* nrow = base + (static_cast<long long>(kv) * PAGE + t) * D;
            for (int j = 0; j < E; ++j) {
                vx[j] = __bfloat162float(nrow[lane + 32 * j]);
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
            const __nv_bfloat16* krow = base + (static_cast<long long>(kv) * PAGE + t) * D;
            const __nv_bfloat16* vrow = krow + static_cast<long long>(KV) * PAGE * D;
            for (int j = 0; j < E; ++j) {
                kx[j] = __bfloat162float(krow[lane + 32 * j]);
                vx[j] = __bfloat162float(vrow[lane + 32 * j]);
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

void check_step(const AttentionStep& s, std::int64_t tokens) {
    for (const auto* t : {&s.positions, &s.rows, &s.visible_end})
        if (t->scalar_type() != torch::kInt32 || t->dim() != 1 || t->size(0) != tokens || !t->is_contiguous())
            throw std::invalid_argument("gemma4 attention: per-token metadata must be contiguous int32 [T]");
    if (s.page_tables.scalar_type() != torch::kInt32 || s.page_tables.dim() != 3 || s.page_tables.size(0) != 6
        || !s.page_tables.is_contiguous())
        throw std::invalid_argument("gemma4 attention: page tables must be contiguous int32 [6, rows, pages]");
}

void check_pool(const torch::Tensor& pool) {
    if (pool.scalar_type() != torch::kBFloat16 || pool.dim() != 3 || pool.size(1) != kSlots || pool.size(2) != kRegion
        || !pool.is_contiguous())
        throw std::invalid_argument("gemma4 attention: pool must be contiguous bf16 [pages, 5, 65536]");
}

const __nv_bfloat16* bf(const torch::Tensor& t) { return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr<at::BFloat16>()); }
__nv_bfloat16* bf_mut(torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>()); }

}  // namespace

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
    write_sliding_kernel<<<static_cast<unsigned>(T), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        bf_mut(pool), group, slot, bf(k), bf(v), step.positions.data_ptr<int>(), step.rows.data_ptr<int>(),
        step.page_tables.data_ptr<int>(), static_cast<int>(step.page_tables.size(1)), static_cast<int>(step.page_tables.size(2)));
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
    write_global_kernel<<<static_cast<unsigned>(T), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        bf_mut(pool), slot, bf(n), step.positions.data_ptr<int>(), step.rows.data_ptr<int>(),
        step.page_tables.data_ptr<int>(), static_cast<int>(step.page_tables.size(1)), static_cast<int>(step.page_tables.size(2)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor attention_sliding(const torch::Tensor& q, const torch::Tensor& pool, int group, int slot,
                                const AttentionStep& step, int window) {
    const auto T = q.size(0);
    check_pool(pool);
    check_step(step, T);
    if (q.sizes() != torch::IntArrayRef({T, kHeads, kSlidingD}) || !q.is_contiguous() || q.scalar_type() != torch::kBFloat16)
        throw std::invalid_argument("gemma4 attention: sliding q must be contiguous bf16 [T, 16, 256]");
    auto out = torch::empty_like(q);
    if (T == 0) return out;
    const c10::cuda::CUDAGuard guard(pool.device());
    attention_kernel<false><<<dim3(static_cast<unsigned>(T), kHeads), 32 * kWarps, 0, at::cuda::getCurrentCUDAStream()>>>(
        bf_mut(out), bf(q), bf(pool), group, slot, step.positions.data_ptr<int>(), step.rows.data_ptr<int>(),
        step.visible_end.data_ptr<int>(), step.page_tables.data_ptr<int>(), static_cast<int>(step.page_tables.size(1)),
        static_cast<int>(step.page_tables.size(2)), window, nullptr, nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor attention_global(const torch::Tensor& q, const torch::Tensor& pool, int slot,
                               const torch::Tensor& k_norm, const torch::Tensor& inv_freq,
                               const AttentionStep& step) {
    const auto T = q.size(0);
    check_pool(pool);
    check_step(step, T);
    if (q.sizes() != torch::IntArrayRef({T, kHeads, kGlobalD}) || !q.is_contiguous() || q.scalar_type() != torch::kBFloat16)
        throw std::invalid_argument("gemma4 attention: global q must be contiguous bf16 [T, 16, 512]");
    if (k_norm.scalar_type() != torch::kBFloat16 || k_norm.numel() != kGlobalD || !k_norm.is_contiguous()
        || inv_freq.scalar_type() != torch::kFloat32 || inv_freq.numel() != kGlobalD / 2 || !inv_freq.is_contiguous())
        throw std::invalid_argument("gemma4 attention: k_norm must be bf16 [512] and inv_freq fp32 [256]");
    auto out = torch::empty_like(q);
    if (T == 0) return out;
    const c10::cuda::CUDAGuard guard(pool.device());
    attention_kernel<true><<<dim3(static_cast<unsigned>(T), kHeads), 32 * kWarps, 0, at::cuda::getCurrentCUDAStream()>>>(
        bf_mut(out), bf(q), bf(pool), 0, slot, step.positions.data_ptr<int>(), step.rows.data_ptr<int>(),
        step.visible_end.data_ptr<int>(), step.page_tables.data_ptr<int>(), static_cast<int>(step.page_tables.size(1)),
        static_cast<int>(step.page_tables.size(2)), 0, bf(k_norm), inv_freq.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace foxburrow::gemma4
