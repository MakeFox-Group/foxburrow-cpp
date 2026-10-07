// The low-rank path of an adapted linear layer (K-8). See train_adapter_gemm.hpp.

#include "foxburrow/train_adapter_gemm.hpp"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <atomic>
#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace foxburrow::train {

namespace {

// One warp per 16 rows, four warps a block.
constexpr int kWarps = 4;
constexpr int kBlockRows = 16 * kWarps;
constexpr int kMaxRank = 128;
constexpr int kFragments = kMaxRank / 8;

// The 16-bit elements travel as raw bits; these give their values.
template <bool Bf16>
__device__ __forceinline__ float value_of(unsigned bits) {
    if constexpr (Bf16) {
        __nv_bfloat16 element;
        *reinterpret_cast<unsigned short*>(&element) = static_cast<unsigned short>(bits);
        return __bfloat162float(element);
    } else {
        __half element;
        *reinterpret_cast<unsigned short*>(&element) = static_cast<unsigned short>(bits);
        return __half2float(element);
    }
}

template <bool Bf16>
__device__ __forceinline__ unsigned bits_of(float value) {
    if constexpr (Bf16) {
        const __nv_bfloat16 element = __float2bfloat16(value);
        return *reinterpret_cast<const unsigned short*>(&element);
    } else {
        const __half element = __float2half(value);
        return *reinterpret_cast<const unsigned short*>(&element);
    }
}

// d[16 x 8] += a[16 x 16] b[16 x 8] on the tensor cores, 16-bit operands and
// fp32 accumulation. The fragments are the instruction's own: with g = lane /
// 4 and t = lane % 4, a thread holds
//   a: rows {g, g + 8}, columns {2t, 2t + 1, 2t + 8, 2t + 9}
//      as a[0] = (g; 2t, 2t+1), a[1] = (g+8; 2t, 2t+1), a[2] = (g; 2t+8, 2t+9), a[3] = (g+8; 2t+8, 2t+9)
//   b: rows {2t, 2t + 1, 2t + 8, 2t + 9}, column g
//      as b[0] = (2t, 2t+1; g), b[1] = (2t+8, 2t+9; g)
//   d: rows {g, g + 8}, columns {2t, 2t + 1}
//      as d[0], d[1] = (g; 2t, 2t+1), d[2], d[3] = (g+8; 2t, 2t+1)
// with the lower-indexed element of a pair in the low half of its word.
template <bool Bf16>
__device__ __forceinline__ void multiply_add(float d[4], const unsigned a[4], const unsigned b[2]) {
    const float c0 = d[0], c1 = d[1], c2 = d[2], c3 = d[3];
    float r0, r1, r2, r3;
    if constexpr (Bf16) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                     : "=f"(r0), "=f"(r1), "=f"(r2), "=f"(r3)
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
                       "f"(c0), "f"(c1), "f"(c2), "f"(c3));
    } else {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                     : "=f"(r0), "=f"(r1), "=f"(r2), "=f"(r3)
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
                       "f"(c0), "f"(c1), "f"(c2), "f"(c3));
    }
    d[0] = r0; d[1] = r1; d[2] = r2; d[3] = r3;
}

// middle = s1 * rows W1, rounded to the dtype;  dest (+)= s2 * middle W2.
//
//   rows    [m, k1]   dense, read in pairs (k1 a multiple of 16)
//   w1      the first factor as a [k1, r] matrix: stored [k1, r], or with
//           w1_transposed stored [r, k1]
//   w2      the second factor as an [r, n2] matrix: stored [r, n2], or with
//           w2_transposed stored [n2, r]            (n2 a multiple of 8)
//   middle  [m, r]    written (r even, at most kMaxRank)
//   dest    [m, n2]   read and written in pairs; nullptr for the middle alone
//
// A warp owns 16 rows. It carries them through the first factor 16 columns at
// a time into fp32 accumulators in registers, one fragment per 8 columns of
// the middle; scales and rounds those; and uses the rounded values, which are
// laid out exactly as the instruction's first operand wants them, for the
// second product, 8 destination columns at a time. Every element of `rows` is
// read once and nothing but the two results is written. Fixed order: the same
// bits every run.
template <bool Bf16>
__global__ void __launch_bounds__(32 * kWarps)
lowrank_chain_kernel(const unsigned short* __restrict__ rows,
                     const unsigned short* __restrict__ w1, bool w1_transposed,
                     const unsigned short* __restrict__ w2, bool w2_transposed,
                     unsigned short* __restrict__ middle, unsigned short* __restrict__ dest,
                     long long m, int k1, int r, int n2, float s1, float s2, bool accumulate)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const long long row_a = static_cast<long long>(blockIdx.x) * kBlockRows + warp * 16 + g;
    const long long row_b = row_a + 8;
    const bool has_a = row_a < m, has_b = row_b < m;
    const int fragments = (r + 7) / 8;

    float sum[kFragments][4];
    for (int j = 0; j < fragments; ++j)
        for (int i = 0; i < 4; ++i) sum[j][i] = 0.f;

    // rows W1.
    for (int k0 = 0; k0 < k1; k0 += 16) {
        const int column = k0 + 2 * t;
        unsigned a[4];
        a[0] = has_a ? *reinterpret_cast<const unsigned*>(rows + row_a * k1 + column) : 0u;
        a[1] = has_b ? *reinterpret_cast<const unsigned*>(rows + row_b * k1 + column) : 0u;
        a[2] = has_a ? *reinterpret_cast<const unsigned*>(rows + row_a * k1 + column + 8) : 0u;
        a[3] = has_b ? *reinterpret_cast<const unsigned*>(rows + row_b * k1 + column + 8) : 0u;
        for (int j = 0; j < fragments; ++j) {
            const int n = j * 8 + g;
            unsigned b[2] = {0u, 0u};
            if (n < r) {
                const auto factor = [&](int k) -> unsigned {
                    return w1_transposed ? w1[static_cast<long long>(n) * k1 + k]
                                         : w1[static_cast<long long>(k) * r + n];
                };
                b[0] = factor(column) | (factor(column + 1) << 16);
                b[1] = factor(column + 8) | (factor(column + 9) << 16);
            }
            multiply_add<Bf16>(sum[j], a, b);
        }
    }

    // The middle, as it is stored: (row g; n, n + 1) and (row g + 8; n, n + 1)
    // for n = 8 j + 2 t.
    unsigned upper[kFragments], lower[kFragments];
    for (int j = 0; j < fragments; ++j) {
        upper[j] = bits_of<Bf16>(sum[j][0] * s1) | (bits_of<Bf16>(sum[j][1] * s1) << 16);
        lower[j] = bits_of<Bf16>(sum[j][2] * s1) | (bits_of<Bf16>(sum[j][3] * s1) << 16);
        const int n = j * 8 + 2 * t;
        if (n < r) {
            if (has_a) *reinterpret_cast<unsigned*>(middle + row_a * r + n) = upper[j];
            if (has_b) *reinterpret_cast<unsigned*>(middle + row_b * r + n) = lower[j];
        } else {
            upper[j] = lower[j] = 0u;
        }
    }
    if (!dest) return;

    // middle W2, into the destination. Chunk q of the middle's columns is
    // fragments 2q and 2q + 1, already in first-operand layout.
    const int chunks = (r + 15) / 16;
    for (int n0 = 0; n0 < n2; n0 += 8) {
        const int n = n0 + g;
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        for (int q = 0; q < chunks; ++q) {
            const bool second = 2 * q + 1 < fragments;
            const unsigned a[4] = {upper[2 * q], lower[2 * q],
                                   second ? upper[2 * q + 1] : 0u, second ? lower[2 * q + 1] : 0u};
            const int k = 16 * q + 2 * t;
            const auto factor = [&](int kk) -> unsigned {
                if (kk >= r) return 0u;
                return w2_transposed ? w2[static_cast<long long>(n) * r + kk]
                                     : w2[static_cast<long long>(kk) * n2 + n];
            };
            const unsigned b[2] = {factor(k) | (factor(k + 1) << 16), factor(k + 8) | (factor(k + 9) << 16)};
            multiply_add<Bf16>(d, a, b);
        }
        const int column = n0 + 2 * t;
        const auto write = [&](long long row, float first, float second) {
            auto* place = reinterpret_cast<unsigned*>(dest + row * n2 + column);
            float low = s2 * first, high = s2 * second;
            if (accumulate) {
                const unsigned old = *place;
                low += value_of<Bf16>(old & 0xffffu);
                high += value_of<Bf16>(old >> 16);
            }
            *place = bits_of<Bf16>(low) | (bits_of<Bf16>(high) << 16);
        };
        if (has_a) write(row_a, d[0], d[1]);
        if (has_b) write(row_b, d[2], d[3]);
    }
}

bool sixteen_bit(const at::Tensor& tensor) {
    return tensor.scalar_type() == at::kBFloat16 || tensor.scalar_type() == at::kHalf;
}

bool word_aligned(const at::Tensor& tensor) {
    return tensor.is_meta() || reinterpret_cast<std::uintptr_t>(tensor.const_data_ptr()) % 4 == 0;
}

// One chain: `rows` [..., k1] through w1 into a fresh [m, r], and on into
// dest [..., n2] when given.
at::Tensor run_chain(const char* what, const at::Tensor& rows, const at::Tensor& w1, bool w1_transposed,
                     const at::Tensor& w2, bool w2_transposed, const at::Tensor& dest, std::int64_t r,
                     std::int64_t n2, double s1, double s2, bool accumulate) {
    const auto k1 = rows.size(-1);
    const auto m = k1 ? rows.numel() / k1 : 0;
    if (!lowrank_chain_supported(rows, r, n2) || w1.scalar_type() != rows.scalar_type()
        || w2.scalar_type() != rows.scalar_type() || !w1.is_contiguous() || !w2.is_contiguous()
        || w1.numel() != k1 * r || w2.numel() != r * n2 || w1.device() != rows.device()
        || w2.device() != rows.device()
        || (dest.defined() && (dest.scalar_type() != rows.scalar_type() || !dest.is_contiguous()
                               || dest.numel() != m * n2 || dest.device() != rows.device()
                               || !word_aligned(dest))))
        throw std::logic_error(std::string(what) + ": operands the low-rank chain kernel does not take");
    auto middle = at::empty({m, r}, rows.options());
    if (rows.is_meta() || m == 0) return middle;
    if ((m + kBlockRows - 1) / kBlockRows > INT_MAX || k1 > INT_MAX || n2 > INT_MAX)
        throw std::logic_error(std::string(what) + ": geometry out of range");
    c10::cuda::CUDAGuard guard(rows.device());
    const auto stream = at::cuda::getCurrentCUDAStream(rows.device().index()).stream();
    const dim3 grid(static_cast<unsigned>((m + kBlockRows - 1) / kBlockRows));
    const auto* source = reinterpret_cast<const unsigned short*>(rows.const_data_ptr());
    const auto* first = reinterpret_cast<const unsigned short*>(w1.const_data_ptr());
    const auto* second = reinterpret_cast<const unsigned short*>(w2.const_data_ptr());
    auto* between = reinterpret_cast<unsigned short*>(middle.mutable_data_ptr());
    auto* target = dest.defined() ? reinterpret_cast<unsigned short*>(dest.mutable_data_ptr()) : nullptr;
    if (rows.scalar_type() == at::kBFloat16)
        lowrank_chain_kernel<true><<<grid, 32 * kWarps, 0, stream>>>(source, first, w1_transposed, second,
            w2_transposed, between, target, m, static_cast<int>(k1), static_cast<int>(r),
            static_cast<int>(n2), static_cast<float>(s1), static_cast<float>(s2), accumulate);
    else
        lowrank_chain_kernel<false><<<grid, 32 * kWarps, 0, stream>>>(source, first, w1_transposed, second,
            w2_transposed, between, target, m, static_cast<int>(k1), static_cast<int>(r),
            static_cast<int>(n2), static_cast<float>(s1), static_cast<float>(s2), accumulate);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return middle;
}

}  // namespace

bool lowrank_chain_supported(const at::Tensor& rows, std::int64_t rank, std::int64_t out_width) {
    return rows.defined() && (rows.is_cuda() || rows.is_meta()) && sixteen_bit(rows) && rows.dim() >= 1
        && rows.is_contiguous() && rows.size(-1) > 0 && rows.size(-1) % 16 == 0 && out_width > 0
        && out_width % 16 == 0 && rank >= 2 && rank <= kMaxRank && rank % 2 == 0 && word_aligned(rows);
}

at::Tensor lowrank_forward(const at::Tensor& x, const at::Tensor& down, const at::Tensor& up,
                           const at::Tensor& y, double scale) {
    // T = x A^T: the first factor is A^T [in, r], stored as A [r, in].
    // y += s T B^T: the second is B^T [r, out], stored as B [out, r].
    return run_chain("lowrank_forward", x, down, /*w1_transposed=*/true, up, /*w2_transposed=*/true, y,
                     down.size(0), up.size(0), 1.0, scale, /*accumulate=*/true);
}

at::Tensor lowrank_backward(const at::Tensor& grad, const at::Tensor& down, const at::Tensor& up,
                            double scale, const at::Tensor& dx, bool accumulate) {
    // U = s G B: the first factor is B [out, r] as stored.
    // dx (+)= U A: the second is A [r, in] as stored.
    return run_chain("lowrank_backward", grad, up, /*w1_transposed=*/false, down, /*w2_transposed=*/false,
                     dx, down.size(0), down.size(1), scale, 1.0, accumulate);
}

bool accumulate_product(const at::Tensor& flat, std::int64_t offset, const at::Tensor& a,
                        const at::Tensor& b, double alpha) {
    if (a.dim() != 2 || b.dim() != 2 || a.size(0) != b.size(0))
        throw std::logic_error("accumulate_product: the operands are not two matrices of the same rows");
    const auto m = a.size(0), p = a.size(1), q = b.size(1);
    if (!flat.defined() || flat.dim() != 1 || flat.scalar_type() != at::kFloat || offset < 0
        || offset > flat.numel() - p * q || flat.device() != a.device() || flat.device() != b.device())
        throw std::logic_error("accumulate_product: the product has no place in the flat gradient");
    if (flat.is_meta() || m == 0 || p == 0 || q == 0) return true;
    if (!flat.is_cuda()) {
        flat.narrow(0, offset, p * q).view({p, q}).add_(at::mm(a.t().to(at::kFloat), b.to(at::kFloat)), alpha);
        return true;
    }
    // The library is not asked again once it has refused the combination.
    static std::atomic<bool> refused{false};
    if (refused.load(std::memory_order_relaxed) || !sixteen_bit(a) || a.scalar_type() != b.scalar_type()
        || !a.is_contiguous() || !b.is_contiguous() || m > INT_MAX || p > INT_MAX || q > INT_MAX)
        return false;
    c10::cuda::CUDAGuard guard(flat.device());
    const auto handle = at::cuda::getCurrentCUDABlasHandle();
    const auto type = a.scalar_type() == at::kBFloat16 ? CUDA_R_16BF : CUDA_R_16F;
    const float scale = static_cast<float>(alpha), one = 1.f;
    // Row-major [p, q] at the destination is a column-major [q, p]: b^T a,
    // with b's storage read as b^T [q, m] and a's as a^T [p, m].
    const auto status = cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_T, static_cast<int>(q), static_cast<int>(p),
        static_cast<int>(m), &scale, b.const_data_ptr(), type, static_cast<int>(q), a.const_data_ptr(), type,
        static_cast<int>(p), &one, flat.mutable_data_ptr<float>() + offset, CUDA_R_32F, static_cast<int>(q),
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_INVALID_VALUE) {
        refused.store(true, std::memory_order_relaxed);
        return false;
    }
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("accumulate_product: the library's mixed-precision GEMM failed ("
                                 + std::to_string(static_cast<int>(status)) + ")");
    return true;
}

}  // namespace foxburrow::train
