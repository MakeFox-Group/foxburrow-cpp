// The batched sampler's top-k draw (see gemma4_sample.hpp).

#include "foxburrow/gemma4_sample.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace foxburrow::gemma4 {

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kPerThread = 32;                  // keys a thread holds
constexpr int kSlice = kThreads * kPerThread;   // a block's keys: a slice of a row, or a row's candidates
static_assert(kTopkMaxK == kThreads, "a block sorts a row's candidates, one a thread");

// A float's order as an unsigned key (the larger float, the larger key;
// -inf's above 0; -0 as +0, equal values being taken by token), 0 for none
// (only the NaN 0xFFFFFFFF has it, and logits are not NaN).
__device__ __forceinline__ std::uint32_t order_key(float f) {
    const std::uint32_t b = __float_as_uint(f == 0.f ? 0.f : f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ float key_value(std::uint32_t key) {
    return __uint_as_float((key & 0x80000000u) ? (key & 0x7FFFFFFFu) : ~key);
}

struct Shared {
    unsigned hist[256];
    unsigned ties[kPerThread][kWarps];   // keys equal to the threshold a (round, warp), then their offsets
    unsigned digit, above, count;        // a pass's bin, the keys above it, and its own (thread 0's)
    unsigned slots;
    std::uint32_t key[kThreads];         // the selected keys, then sorted
    std::int32_t index[kThreads];
    double pr[kThreads];
    double z;
};

// Which of the block's keys (a thread's kPerThread: round j's at position
// j * kThreads + thread; key 0: none) are among its k largest, equal keys
// taken in position order: bit j of the result for round j. A radix select,
// a byte at a time from the top, done as soon as the bin the k-th largest
// falls in is taken whole.
__device__ unsigned block_select(const std::uint32_t (&keys)[kPerThread], unsigned k, Shared& sh) {
    const int t = static_cast<int>(threadIdx.x), lane = t & 31, warp = t >> 5;
    std::uint32_t prefix = 0, mask = 0;
    unsigned need = k;   // of the keys under the prefix, how many are taken
    bool all = false;    // fewer keys than k: every one
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += kThreads) sh.hist[i] = 0;
        __syncthreads();
        // (a warp's lanes of one bin counted by one add: logits share their
        // top byte, and lanes adding to one address one at a time were most
        // of the kernel's time)
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            const bool in = keys[j] != 0 && (keys[j] & mask) == prefix;
            if (!__any_sync(0xffffffffu, in)) continue;
            const unsigned d = in ? (keys[j] >> shift) & 255u : 256u;
            const unsigned peers = __match_any_sync(0xffffffffu, d);
            if (in && __ffs(static_cast<int>(peers)) - 1 == lane)
                atomicAdd(&sh.hist[d], static_cast<unsigned>(__popc(peers)));
        }
        __syncthreads();
        // The bin the need-th largest falls in, from the top: a lane's eight
        // bins (lane 0 the highest), the lanes' sums scanned.
        if (warp == 0) {
            unsigned local[8], sum = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                local[i] = sh.hist[255 - 8 * lane - i];
                sum += local[i];
            }
            unsigned through = sum;   // this lane's bins and every higher one
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned v = __shfl_up_sync(0xffffffffu, through, o);
                if (lane >= o) through += v;
            }
            const unsigned before = through - sum;
            if (before < need && need <= through) {
                unsigned above = before;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (above + local[i] >= need) {
                        sh.digit = static_cast<unsigned>(255 - 8 * lane - i);
                        sh.above = above;
                        sh.count = local[i];
                        break;
                    }
                    above += local[i];
                }
            }
            // (none: fewer keys than k, at the first pass only, a later
            // pass's keys being a bin that held enough; only in a row's last
            // slice, past the vocabulary's last whole one: the merge's
            // candidates are at least k)
            if (__shfl_sync(0xffffffffu, through, 31) < need && lane == 0) {
                sh.digit = 256u;
                sh.above = 0;
                sh.count = 0;
            }
        }
        __syncthreads();
        if (sh.digit == 256u) {
            all = true;
            break;
        }
        need -= sh.above;
        prefix |= sh.digit << shift;
        mask |= 255u << shift;
        // (the bin taken whole: every key at or above the prefix)
        if (sh.count == need) break;
    }
    unsigned result = 0;
    if (all) {
#pragma unroll
        for (int j = 0; j < kPerThread; ++j)
            if (keys[j] != 0) result |= 1u << j;
        return result;
    }
    // (every key at or above it, none: the prefix of a masked row's -inf
    // keys is 0)
    const std::uint32_t threshold = prefix;
    if (need >= sh.count) {
#pragma unroll
        for (int j = 0; j < kPerThread; ++j)
            if (keys[j] != 0 && keys[j] >= threshold) result |= 1u << j;
        return result;
    }
    // (past here every pass ran: the threshold is a whole key, above 0)
    // Only some of the keys equal to the threshold: the first `need` by position.
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const unsigned equal = __ballot_sync(0xffffffffu, keys[j] == threshold);
        if (lane == 0) sh.ties[j][warp] = static_cast<unsigned>(__popc(equal));
    }
    __syncthreads();
    if (t == 0) {
        unsigned run = 0;
        for (int j = 0; j < kPerThread; ++j)
            for (int w = 0; w < kWarps; ++w) {
                const unsigned c = sh.ties[j][w];
                sh.ties[j][w] = run;
                run += c;
            }
    }
    __syncthreads();
    const unsigned below = (1u << lane) - 1u;
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const unsigned equal = __ballot_sync(0xffffffffu, keys[j] == threshold);
        if (keys[j] > threshold
            || (keys[j] == threshold && sh.ties[j][warp] + static_cast<unsigned>(__popc(equal & below)) < need))
            result |= 1u << j;
    }
    return result;
}

// The selected keys (block_select's) in sh.key/sh.index, sorted: the larger
// key first, of equal ones the lower index. Returns how many.
__device__ unsigned gather_sorted(const std::uint32_t (&keys)[kPerThread], const std::int32_t (&index)[kPerThread],
                                  unsigned selected, Shared& sh) {
    const unsigned t = threadIdx.x;
    if (t == 0) sh.slots = 0;
    // (the rest sort last)
    sh.key[t] = 0;
    sh.index[t] = INT_MAX;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < kPerThread; ++j)
        if ((selected >> j) & 1u) {
            const unsigned s = atomicAdd(&sh.slots, 1u);
            sh.key[s] = keys[j];
            sh.index[s] = index[j];
        }
    __syncthreads();
    // A bitonic sort, one entry a thread; thread i orders its pair (i, i ^ stride).
    for (unsigned size = 2; size <= kThreads; size <<= 1)
        for (unsigned stride = size >> 1; stride > 0; stride >>= 1) {
            const unsigned p = t ^ stride;
            if (p > t) {
                const bool p_first = sh.key[p] > sh.key[t] || (sh.key[p] == sh.key[t] && sh.index[p] < sh.index[t]);
                // (the pair's half of the merge runs forward where t's bit `size` is clear)
                if (((t & size) == 0) == p_first) {
                    const auto k = sh.key[t];
                    const auto i = sh.index[t];
                    sh.key[t] = sh.key[p];
                    sh.index[t] = sh.index[p];
                    sh.key[p] = k;
                    sh.index[p] = i;
                }
            }
            __syncthreads();
        }
    return sh.slots;
}

// A slice of a row (blockIdx.x) scaled by its inverse temperature: its k
// largest, sorted, at out[row][slice] (past them -inf, index -1).
__global__ void __launch_bounds__(kThreads)
    topk_slices_kernel(const float* __restrict__ logits, const float* __restrict__ inverse_temperature,
                       const long long* __restrict__ k, int vocab, int slices, int kmax, float* __restrict__ out_values,
                       int* __restrict__ out_index) {
    __shared__ Shared sh;
    const int row = static_cast<int>(blockIdx.y), slice = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    const float* in = logits + static_cast<long long>(row) * vocab;
    const float scale = inverse_temperature[row];
    const int base = slice * kSlice;
    std::uint32_t keys[kPerThread];
    std::int32_t index[kPerThread];
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const int i = base + j * kThreads + t;
        index[j] = i;
        keys[j] = i < vocab ? order_key(in[i] * scale) : 0u;
    }
    const auto want = static_cast<unsigned>(min(max(k[row], 1LL), static_cast<long long>(kmax)));
    const unsigned n = gather_sorted(keys, index, block_select(keys, want, sh), sh);
    const long long out = (static_cast<long long>(row) * slices + slice) * kmax;
    for (int s = t; s < kmax; s += kThreads) {
        const bool kept = static_cast<unsigned>(s) < n;
        out_values[out + s] = kept ? key_value(sh.key[s]) : -INFINITY;
        out_index[out + s] = kept ? sh.index[s] : -1;
    }
}

// A row (blockIdx.x): its slices' candidates merged to its k largest,
// sorted, then the pick as emit() makes it (in double; the exponentials and
// divisions a thread each, the sums in order on one).
__global__ void __launch_bounds__(kThreads)
    topk_merge_kernel(const float* __restrict__ slice_values, const int* __restrict__ slice_index, int slices, int kmax,
                      const long long* __restrict__ k, const double* __restrict__ top_p, const double* __restrict__ u,
                      float* __restrict__ values, long long* __restrict__ indices, long long* __restrict__ tokens,
                      long long* __restrict__ picks) {
    __shared__ Shared sh;
    const int row = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    const int total = slices * kmax;
    const long long in = static_cast<long long>(row) * total;
    std::uint32_t keys[kPerThread];
    std::int32_t index[kPerThread];
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const int p = j * kThreads + t;
        const int i = p < total ? slice_index[in + p] : -1;
        index[j] = i;
        keys[j] = i >= 0 ? order_key(slice_values[in + p]) : 0u;
    }
    const auto want = static_cast<unsigned>(min(max(k[row], 1LL), static_cast<long long>(kmax)));
    const unsigned n = gather_sorted(keys, index, block_select(keys, want, sh), sh);
    const long long out = static_cast<long long>(row) * kmax;
    for (int s = t; s < kmax; s += kThreads) {
        const bool kept = static_cast<unsigned>(s) < n;
        values[out + s] = kept ? key_value(sh.key[s]) : -INFINITY;
        indices[out + s] = kept ? sh.index[s] : 0;
    }
    const double top = static_cast<double>(key_value(sh.key[0]));
    if (static_cast<unsigned>(t) < n) {
        const float v = key_value(sh.key[t]);
        sh.pr[t] = v == -INFINITY ? 0.0 : exp(static_cast<double>(v) - top);
    }
    __syncthreads();
    // (a double division is long on this card: one a thread, after the sum)
    if (t == 0) {
        double z = 0;
        for (unsigned i = 0; i < n; ++i) z += sh.pr[i];
        sh.z = z;
    }
    __syncthreads();
    if (static_cast<unsigned>(t) < n) sh.pr[t] /= sh.z;
    __syncthreads();
    if (t != 0) return;
    double kept = 0;
    unsigned prefix = 0;
    while (prefix < n && (prefix == 0 || kept < top_p[row])) kept += sh.pr[prefix++];
    const double target = u[row] * kept;
    double acc = 0;
    unsigned pick = 0;
    for (unsigned i = 0; i < prefix; ++i) {
        if (sh.pr[i] <= 0) continue;
        pick = i;
        acc += sh.pr[i];
        if (target < acc) break;
    }
    tokens[row] = sh.index[pick];
    picks[row] = pick;
}

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("topk_sample: ") + what);
}

std::int64_t slices_of(std::int64_t vocab) { return (vocab + kSlice - 1) / kSlice; }

}  // namespace

bool topk_sample_fits(std::int64_t vocab, std::int64_t kmax) {
    return vocab >= 1 && vocab <= INT_MAX - kSlice && kmax >= 1 && kmax <= kTopkMaxK
        && slices_of(vocab) * kmax <= kSlice;
}

TopkDraw topk_sample(const torch::Tensor& logits, const torch::Tensor& inverse_temperature, const torch::Tensor& k,
                     const torch::Tensor& top_p, const torch::Tensor& u, std::int64_t kmax) {
    require(logits.dim() == 2 && logits.scalar_type() == torch::kFloat32 && logits.is_contiguous() && logits.is_cuda(),
            "logits must be contiguous fp32 [S, V] on the card");
    const auto S = logits.size(0), V = logits.size(1);
    require(topk_sample_fits(V, kmax), "this vocabulary or k is past the kernels");
    const auto device = logits.device();
    const auto one_a_row = [&](const torch::Tensor& t, torch::ScalarType type) {
        return t.dim() == 1 && t.size(0) == S && t.scalar_type() == type && t.is_contiguous() && t.device() == device;
    };
    require(one_a_row(inverse_temperature, torch::kFloat32) && one_a_row(k, torch::kInt64)
                && one_a_row(top_p, torch::kFloat64) && one_a_row(u, torch::kFloat64),
            "inverse_temperature (fp32), k (int64), top_p and u (double) must be one a row, on the logits' card");
    const auto slices = slices_of(V);
    const auto f32 = logits.options();
    const auto i64 = f32.dtype(torch::kInt64);
    TopkDraw out;
    out.values = torch::empty({S, kmax}, f32);
    out.indices = torch::empty({S, kmax}, i64);
    out.tokens = torch::empty({S}, i64);
    out.picks = torch::empty({S}, i64);
    if (S == 0) return out;
    require(S <= 65535, "too many rows for one launch");
    auto slice_values = torch::empty({S, slices, kmax}, f32);
    auto slice_index = torch::empty({S, slices, kmax}, f32.dtype(torch::kInt32));
    const c10::cuda::CUDAGuard guard(device);
    const auto stream = at::cuda::getCurrentCUDAStream();
    topk_slices_kernel<<<dim3(static_cast<unsigned>(slices), static_cast<unsigned>(S)), kThreads, 0, stream>>>(
        logits.data_ptr<float>(), inverse_temperature.data_ptr<float>(),
        reinterpret_cast<const long long*>(k.data_ptr<std::int64_t>()), static_cast<int>(V), static_cast<int>(slices),
        static_cast<int>(kmax), slice_values.data_ptr<float>(), slice_index.data_ptr<std::int32_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    topk_merge_kernel<<<static_cast<unsigned>(S), kThreads, 0, stream>>>(
        slice_values.data_ptr<float>(), slice_index.data_ptr<std::int32_t>(), static_cast<int>(slices),
        static_cast<int>(kmax), reinterpret_cast<const long long*>(k.data_ptr<std::int64_t>()), top_p.data_ptr<double>(),
        u.data_ptr<double>(), out.values.data_ptr<float>(),
        reinterpret_cast<long long*>(out.indices.data_ptr<std::int64_t>()),
        reinterpret_cast<long long*>(out.tokens.data_ptr<std::int64_t>()),
        reinterpret_cast<long long*>(out.picks.data_ptr<std::int64_t>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace foxburrow::gemma4
