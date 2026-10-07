// The fused optimizer step. See train_optimizer.hpp.
//
// Every formula below is the operator form's (train_optimizer.cpp), written
// with the same fp32 operations in the same order; products and sums the
// operator form performs as separate operators use __fmul_rn / __fadd_rn where
// the compiler could otherwise contract them into a fused multiply-add.

#include "foxburrow/train_optimizer.hpp"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cmath>
#include <stdexcept>

namespace foxburrow::train {

namespace {

constexpr int kThreads = 256;

enum Optimizer : int { kAdamW = 0, kScheduleFree, kProdigy, kAdopt, kAdafactor, kCame, kProdigyScheduleFree };

// Derived words (fp64), written by finalize_kernel.
enum Derived : int {
    kFinite = 0,            // 1 when every gradient element was finite
    kGradientFactor,        // 1 / loss scale * clip factor, or 0 for a skipped step
    kStep,                  // learning rate, or 0 for a skipped step
    kWord3, kWord4, kWord5, kWord6, kWord7,   // per optimizer, see finalize_kernel
    kNumerator,             // Prodigy: the numerator this step proposes
    kWeightSum,             // Prodigy schedule-free: the averaging weight sum after this step
};

// What the host knows once per segment.
struct Constants {
    int optimizer = 0;
    int blocks = 0;                 // rows of `partial` in use
    int scaled = 0;                 // a dynamic loss scale is in force (fp16)
    int safeguard_warmup = 0;
    double max_grad_norm = 0, beta1 = 0, beta2 = 0, beta3 = 0, eps = 0, eps2 = 0;
    double weight_decay = 0, d0 = 0, d_coef = 0, growth_rate = 0, clip_threshold = 0;
};

__device__ __forceinline__ float mul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float add(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float sub(float a, float b) { return __fsub_rn(a, b); }

// The gradient an update reads: non-finite elements as zero, unscaled and
// clipped. A skipped step's factor is zero.
__device__ __forceinline__ float prepared(float g, float factor) {
    return isfinite(g) ? mul(g, factor) : 0.f;
}

// An element's step: the step's, times the element's own rate where tensors
// train at different rates (`rate` is null when they all train at one).
__device__ __forceinline__ float element_step(float step, const float* rate, long long i) {
    return rate ? mul(step, rate[i]) : step;
}

// Sum of one double per thread over the block, in a fixed order.
__device__ __forceinline__ double block_sum(double value, double* scratch) {
    scratch[threadIdx.x] = value;
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        __syncthreads();
    }
    const double total = scratch[0];
    __syncthreads();
    return total;
}

// Launch 1. Block b reduces elements [b n / blocks, (b + 1) n / blocks):
// squared norm of the finite gradient elements, how many are not finite, and
// (Prodigy) the inner product of the gradient with p0 - p, each element's term
// weighted by its rate.
__global__ void reduce_gradient_kernel(const float* g, const float* p, const float* p0, const float* rate,
                                       long long n, int blocks, double* partial) {
    __shared__ double scratch[kThreads];
    const long long begin = n * blockIdx.x / blocks, end = n * (blockIdx.x + 1) / blocks;
    double squares = 0.0, bad = 0.0, inner = 0.0;
    for (long long i = begin + threadIdx.x; i < end; i += kThreads) {
        const float value = g[i];
        if (!isfinite(value)) {
            bad += 1.0;
            continue;
        }
        squares += static_cast<double>(value) * static_cast<double>(value);
        if (p0) {
            const double term = static_cast<double>(value) * static_cast<double>(sub(p0[i], p[i]));
            inner += rate ? term * static_cast<double>(rate[i]) : term;
        }
    }
    squares = block_sum(squares, scratch);
    bad = block_sum(bad, scratch);
    inner = block_sum(inner, scratch);
    if (threadIdx.x == 0) {
        double* out = partial + blockIdx.x * kPartialWords;
        out[0] = squares;
        out[1] = bad;
        out[2] = inner;
    }
}

// Prodigy's second reduction: sum of |s| per block, into partial word 3.
__global__ void reduce_abs_kernel(const float* s, long long n, int blocks, double* partial) {
    __shared__ double scratch[kThreads];
    const long long begin = n * blockIdx.x / blocks, end = n * (blockIdx.x + 1) / blocks;
    double total = 0.0;
    for (long long i = begin + threadIdx.x; i < end; i += kThreads) total += fabs(static_cast<double>(s[i]));
    total = block_sum(total, scratch);
    if (threadIdx.x == 0) partial[blockIdx.x * kPartialWords + 3] = total;
}

// Launch 2, one thread: finishes the reductions and derives what the update
// reads. `phase` 0 follows the gradient reduction and also records the step
// (status words); phase 1 is Prodigy's, after its |s| reduction.
__global__ void finalize_kernel(Constants c, int phase, const double* partial, const double* hyper,
                                double* scalars, double* status, const float* loss, double* derived) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if (phase == 2) {
        // Prodigy schedule-free, after its statistics: the numerator is an
        // average of d^2 / sqrt(d0) <g, p0 - z> (negative contributions are
        // left out until d has first grown), the denominator this step's sum
        // of |s|; d rises to d_coef numerator / denominator, by at most
        // 2^(1/4) a step. A skipped step leaves all of it alone.
        if (derived[kFinite] == 0.0) return;
        double inner = 0.0, denominator = 0.0;
        for (int block = 0; block < c.blocks; ++block) {
            inner += partial[block * kPartialWords + 2];
            denominator += partial[block * kPartialWords + 3];
        }
        const double d = scalars[0];
        const double proposed = derived[kWord4] * inner;
        double numerator = scalars[1] * c.beta3;
        if (d > c.d0 || proposed > 0.0) numerator += proposed;
        double new_d = d;
        if (denominator > 0.0) {
            const double limit = d * 1.189207115002721;   // 2^(1/4)
            const double estimate = numerator / denominator;
            const double d_hat = estimate < limit ? estimate : limit;
            const double raised = d_hat * c.d_coef;
            new_d = d > raised ? d : raised;
        }
        scalars[0] = new_d;
        scalars[1] = numerator;
        scalars[2] = derived[kWeightSum];
        return;
    }
    if (phase == 1) {
        // d_hat = d_coef numerator / sum |s|; d grows to it (bounded by the
        // growth rate after the first rise). No signal yet -- every gradient
        // so far was zero -- leaves d and the parameters alone.
        double denominator = 0.0;
        for (int block = 0; block < c.blocks; ++block) denominator += partial[block * kPartialWords + 3];
        const double d = scalars[0], d_max = scalars[1];
        const double numerator = derived[kNumerator];
        const bool live = derived[kFinite] != 0.0 && denominator > 0.0;
        const double d_hat = numerator * c.d_coef / (denominator > 1e-300 ? denominator : 1e-300);
        const double raised = d == c.d0 ? (d > d_hat ? d : d_hat) : d;
        const double new_d_max = d_max > d_hat ? d_max : d_hat;
        double new_d = new_d_max;
        if (c.growth_rate > 0.0) {
            const double grown = raised * c.growth_rate;
            new_d = new_d_max < grown ? new_d_max : grown;
        }
        derived[kWord6] = new_d * c.eps;
        derived[kWord7] = live ? derived[kWord5] : 0.0;
        if (live) {
            scalars[0] = new_d;
            scalars[1] = new_d_max;
            scalars[2] = numerator;
        }
        return;
    }
    double squares = 0.0, bad = 0.0, inner = 0.0;
    for (int block = 0; block < c.blocks; ++block) {
        squares += partial[block * kPartialWords];
        bad += partial[block * kPartialWords + 1];
        inner += partial[block * kPartialWords + 2];
    }
    const bool finite = bad == 0.0;
    const double scale = status[kStatusLossScale];
    const double unscale = 1.0 / scale;
    // The clip is decided on the unscaled gradient in fp32, as the operator
    // form does: factor = min(1, max_norm / (norm + 1e-6)).
    double clip = 1.0;
    if (c.max_grad_norm > 0.0) {
        const float norm = static_cast<float>(sqrt(squares) * unscale);
        const float ratio = static_cast<float>(c.max_grad_norm) / (norm + 1e-6f);
        clip = ratio < 1.f ? static_cast<double>(ratio) : 1.0;
    }
    const double lr = hyper[kHyperLr];
    derived[kFinite] = finite ? 1.0 : 0.0;
    derived[kGradientFactor] = finite ? unscale * clip : 0.0;
    derived[kStep] = finite ? lr : 0.0;
    switch (c.optimizer) {
        case kAdamW:
            derived[kWord3] = hyper[kHyperCorrection1];
            derived[kWord4] = hyper[kHyperCorrection2];
            break;
        case kScheduleFree: {
            // weight = lr_max^2, c = weight / sum of weights.
            const double lr_max = scalars[1] > lr ? scalars[1] : lr;
            const double weight = lr_max * lr_max;
            const double weight_sum = scalars[0] + weight;
            derived[kWord3] = weight / weight_sum;
            derived[kWord4] = hyper[kHyperCorrection2];
            if (finite) {
                scalars[0] = weight_sum;
                scalars[1] = lr_max;
            }
            break;
        }
        case kProdigy: {
            const double d = scalars[0];
            const double dlr = d * (lr * hyper[kHyperProdigy]);   // with the d this step started from
            const double ratio = d / c.d0;
            derived[kWord3] = d;
            derived[kWord4] = ratio * (c.safeguard_warmup ? d : dlr);
            derived[kWord5] = dlr;
            derived[kNumerator] = scalars[2] * c.beta3 + ratio * dlr * (inner * derived[kGradientFactor]);
            break;
        }
        case kAdopt:
            derived[kWord3] = hyper[kHyperFirst];
            derived[kWord4] = hyper[kHyperAdoptClip];
            break;
        case kAdafactor:
            derived[kWord3] = finite ? 1.0 - hyper[kHyperFactorDecay] : 0.0;
            break;
        case kProdigyScheduleFree: {
            // The averaging weight is (d lr)^2 over the sum of such weights.
            const double d = scalars[0];
            const double dlr = d * lr;
            const double weight_sum = scalars[2] + dlr * dlr;
            const double weight = weight_sum > 0.0 ? dlr * dlr / weight_sum : 0.0;
            derived[kWord3] = d;
            derived[kWord4] = d * d / sqrt(c.d0);
            derived[kWord5] = finite ? dlr : 0.0;
            derived[kWord6] = weight;
            derived[kWord7] = 1.0 - c.beta1 * (1.0 - weight);
            derived[kWeightSum] = weight_sum;
            break;
        }
        default:
            break;
    }
    // The step's record.
    const double value = static_cast<double>(*loss);
    status[kStatusLoss] = value;
    status[kStatusFinite] = finite ? 1.0 : 0.0;
    if (finite) {
        status[kStatusLossEma] = status[kStatusLossEma] == 0.0 ? value
            : 0.98 * status[kStatusLossEma] + 0.02 * value;
        status[kStatusTaken] += 1.0;
    } else {
        status[kStatusSkipped] += 1.0;
    }
    if (c.scaled) {
        // Double after 2000 clean steps; halve when a gradient overflowed.
        if (finite) {
            const double growth = status[kStatusGrowth] + 1.0;
            if (growth >= 2000.0) {
                status[kStatusLossScale] = scale * 2.0;
                status[kStatusGrowth] = 0.0;
            } else {
                status[kStatusGrowth] = growth;
            }
        } else {
            status[kStatusLossScale] = scale * 0.5;
            status[kStatusGrowth] = 0.0;
        }
    }
}

// AdamW with decoupled weight decay.
__global__ void adamw_kernel(float* p, float* g, float* m, float* v, const float* decay, const float* rate,
                             long long n, const double* derived, float rate1, float rate2, float eps,
                             float weight_decay) {
    const long long i = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    if (i >= n) return;
    const float finite = static_cast<float>(derived[kFinite]);
    const float gradient = prepared(g[i], static_cast<float>(derived[kGradientFactor]));
    const float step = element_step(static_cast<float>(derived[kStep]), rate, i);
    const float correction1 = static_cast<float>(derived[kWord3]);
    const float correction2 = static_cast<float>(derived[kWord4]);
    // A skipped step must not decay the moments either.
    const float first = add(m[i], mul(mul(sub(gradient, m[i]), finite), rate1));
    const float second = add(v[i], mul(mul(sub(mul(gradient, gradient), v[i]), finite), rate2));
    const float denominator = add(sqrtf(second / correction2), eps);
    float update = (first / correction1) / denominator;
    if (weight_decay > 0.f) update = add(update, mul(mul(p[i], decay[i]), weight_decay));
    m[i] = first;
    v[i] = second;
    p[i] = sub(p[i], mul(update, step));
    g[i] = 0.f;
}

// Schedule-free AdamW: p is y, m is z.
__global__ void schedulefree_kernel(float* y, float* g, float* z, float* v, const float* decay,
                                    const float* rate, long long n, const double* derived, float beta1,
                                    float rate2, float eps, float weight_decay) {
    const long long i = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    if (i >= n) return;
    const float finite = static_cast<float>(derived[kFinite]);
    const float gradient = prepared(g[i], static_cast<float>(derived[kGradientFactor]));
    const float lr = static_cast<float>(derived[kStep]);   // 0 for a skipped step
    const float ckp1 = static_cast<float>(derived[kWord3]);
    const float correction2 = static_cast<float>(derived[kWord4]);
    const float second = add(v[i], mul(mul(sub(mul(gradient, gradient), v[i]), finite), rate2));
    const float denominator = add(sqrtf(second / correction2), eps);
    float normalized = gradient / denominator;
    if (weight_decay > 0.f) normalized = add(normalized, mul(mul(y[i], decay[i]), weight_decay));
    // y <- lerp(y, z, c) + lr (beta1 (1 - c) - 1) n ;  z <- z - lr n
    const float full_lr = finite != 0.f ? element_step(lr, rate, i) : 0.f;
    const float moved = add(mul(sub(z[i], y[i]), ckp1),
                            mul(normalized, mul(sub(mul(1.f - ckp1, beta1), 1.f), full_lr)));
    v[i] = second;
    y[i] = add(y[i], mul(moved, finite));
    z[i] = sub(z[i], mul(normalized, full_lr));
    g[i] = 0.f;
}

// Prodigy, first half: the moments (scaled by d and d^2) and s. `rate` scales
// what s gains where that is the step (null under safeguard_warmup, where it
// is d alone).
__global__ void prodigy_moments_kernel(const float* g, float* m, float* v, float* s, const float* rate,
                                       long long n, const double* derived, float rate1, float rate2,
                                       float rate3) {
    const long long i = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    if (i >= n) return;
    const float finite = static_cast<float>(derived[kFinite]);
    const float gradient = prepared(g[i], static_cast<float>(derived[kGradientFactor]));
    const float d = static_cast<float>(derived[kWord3]);
    const float gain = element_step(static_cast<float>(derived[kWord4]), rate, i);
    m[i] = add(m[i], mul(mul(sub(mul(gradient, d), m[i]), finite), rate1));
    v[i] = add(v[i], mul(mul(sub(mul(mul(gradient, gradient), mul(d, d)), v[i]), finite), rate2));
    s[i] = add(s[i], mul(sub(mul(gradient, gain), mul(s[i], rate3)), finite));
}

// Prodigy, second half: the parameters, with the d the reduction settled on.
__global__ void prodigy_apply_kernel(float* p, float* g, const float* m, const float* v, const float* decay,
                                     const float* rate, long long n, const double* derived,
                                     float weight_decay) {
    const long long i = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    if (i >= n) return;
    const float floor = static_cast<float>(derived[kWord6]);   // d eps
    const float step = element_step(static_cast<float>(derived[kWord7]), rate, i);    // d lr, or 0
    const float denominator = add(sqrtf(v[i]), floor);
    float update = m[i] / denominator;
    if (weight_decay > 0.f) update = add(update, mul(mul(p[i], decay[i]), weight_decay));
    p[i] = sub(p[i], mul(update, step));
    g[i] = 0.f;
}

// ADOPT. Its first step only seeds the second moment.
__global__ void adopt_kernel(float* p, float* g, float* m, float* v, const float* decay, const float* rate,
                             long long n, const double* derived, float rate1, float rate2, float eps,
                             float weight_decay) {
    const long long i = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    if (i >= n) return;
    const float finite = static_cast<float>(derived[kFinite]);
    const float gradient = prepared(g[i], static_cast<float>(derived[kGradientFactor]));
    const float step = element_step(static_cast<float>(derived[kStep]), rate, i);
    const bool first = derived[kWord3] != 0.0;
    const float clip = static_cast<float>(derived[kWord4]);
    const float square = mul(gradient, gradient);
    g[i] = 0.f;
    if (first) {
        v[i] = add(v[i], mul(square, finite));
        return;
    }
    float value = p[i];
    if (weight_decay > 0.f) value = sub(value, mul(mul(value, decay[i]), mul(weight_decay, step)));
    const float denominator = fmaxf(sqrtf(v[i]), eps);
    const float normed = fminf(fmaxf(gradient / denominator, -clip), clip);
    const float moment = add(m[i], mul(mul(sub(normed, m[i]), finite), rate1));
    m[i] = moment;
    p[i] = sub(value, mul(moment, step));
    v[i] = add(v[i], mul(mul(sub(square, v[i]), finite), rate2));
}

// ---------------------------------------------------------------------------
// Factored second moments (Adafactor, CAME).
// ---------------------------------------------------------------------------

struct Slot {
    long long offset, numel, lead, rows, cols, row_base, col_base, group_base;
};

__device__ __forceinline__ Slot load_slot(const long long* table, int index) {
    const long long* row = table + static_cast<long long>(index) * kTableColumns;
    return {row[kTableOffset], row[kTableNumel], row[kTableLead], row[kTableRows], row[kTableCols],
            row[kTableRowBase], row[kTableColBase], row[kTableGroupBase]};
}

// The last tensor whose `column` value is not above `value`.
__device__ __forceinline__ int find_slot(const long long* table, int slots, int column, long long value) {
    int low = 0, high = slots - 1;
    while (low < high) {
        const int middle = (low + high + 1) >> 1;
        if (table[static_cast<long long>(middle) * kTableColumns + column] <= value) low = middle;
        else high = middle - 1;
    }
    return low;
}

// The factored update direction of one element before the per-tensor clip:
// rsqrt(row / mean of the rows) * rsqrt(col) * value.
__device__ __forceinline__ float direction(float row, float row_mean, float col, float value) {
    return mul(mul(rsqrtf(row / row_mean), rsqrtf(col)), value);
}

struct Factored {
    const long long* table;
    int slots;
    const float* g;             // gradient
    const float* row;           // squared-gradient statistics per row
    const float* col;           // ... per column
    const float* group;         // mean of `row` over each (tensor, lead) group
    const float* slot_scale;    // per-tensor clip, 1 / max(1, rms(update) / threshold)
    const float* m;             // CAME's first moment
    const double* derived;      // the step's derived words
};

__device__ __forceinline__ float gradient_factor(const Factored& f) {
    return static_cast<float>(f.derived[kGradientFactor]);
}

// The clipped update of element (lead, r, c) of a tensor.
__device__ __forceinline__ float clipped_update(const Factored& f, const Slot& slot, int index,
                                                long long lead, long long r, long long c, float factor) {
    const long long element = slot.offset + (lead * slot.rows + r) * slot.cols + c;
    const float value = direction(f.row[slot.row_base + lead * slot.rows + r], f.group[slot.group_base + lead],
                                  f.col[slot.col_base + lead * slot.cols + c], prepared(f.g[element], factor));
    return mul(value, f.slot_scale[index]);
}

// Row and column statistics, one thread each: thread t < total_rows owns row
// statistic t, the others column statistic t - total_rows.
//   residual == 0:  mean of g^2 + eps over the row / column (both optimizers)
//   residual == 1:  mean of (update - m)^2 + eps (CAME's instability)
// stat <- stat + rate (mean - stat). The rate is derived word 3 when
// `derived_rate` (Adafactor's 1 - beta2_t), else `constant_rate`; it is 0 for
// a skipped step either way.
__global__ void factor_statistics_kernel(Factored f, int residual, float eps, float constant_rate,
                                         int derived_rate, long long total_rows, long long total_cols,
                                         float* out_row, float* out_col) {
    const long long t = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    const float rate = derived_rate ? static_cast<float>(f.derived[kWord3])
        : (f.derived[kFinite] != 0.0 ? constant_rate : 0.f);
    if (t >= total_rows + total_cols || rate == 0.f) return;
    const float factor = gradient_factor(f);
    const bool by_row = t < total_rows;
    const long long position = by_row ? t : t - total_rows;
    const int index = find_slot(f.table, f.slots, by_row ? kTableRowBase : kTableColBase, position);
    const Slot slot = load_slot(f.table, index);
    const long long local = position - (by_row ? slot.row_base : slot.col_base);
    const long long span = by_row ? slot.rows : slot.cols, count = by_row ? slot.cols : slot.rows;
    const long long lead = local / span, fixed = local % span;
    float sum = 0.f;
    for (long long k = 0; k < count; ++k) {
        const long long r = by_row ? fixed : k, c = by_row ? k : fixed;
        float value;
        if (residual) {
            const long long element = slot.offset + (lead * slot.rows + r) * slot.cols + c;
            const float difference = sub(clipped_update(f, slot, index, lead, r, c, factor), f.m[element]);
            value = add(mul(difference, difference), eps);
        } else {
            const long long element = slot.offset + (lead * slot.rows + r) * slot.cols + c;
            const float gradient = prepared(f.g[element], factor);
            value = add(mul(gradient, gradient), eps);
        }
        sum = add(sum, value);
    }
    const float mean = sum / static_cast<float>(count);
    float* out = by_row ? out_row : out_col;
    out[position] = add(out[position], mul(sub(mean, out[position]), rate));
}

// Mean of the row statistics of each (tensor, lead) group.
__global__ void group_means_kernel(const long long* table, int slots, const float* row, float* group,
                                   long long groups) {
    const long long t = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    if (t >= groups) return;
    const Slot slot = load_slot(table, find_slot(table, slots, kTableGroupBase, t));
    const long long lead = t - slot.group_base;
    float sum = 0.f;
    for (long long r = 0; r < slot.rows; ++r) sum = add(sum, row[slot.row_base + lead * slot.rows + r]);
    group[t] = sum / static_cast<float>(slot.rows);
}

// Sum of the squared unclipped update over each row.
__global__ void row_squares_kernel(Factored f, float* row_squares, long long total_rows) {
    const long long t = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    if (t >= total_rows) return;
    const int index = find_slot(f.table, f.slots, kTableRowBase, t);
    const Slot slot = load_slot(f.table, index);
    const long long local = t - slot.row_base, lead = local / slot.rows, r = local % slot.rows;
    const float row = f.row[t], mean = f.group[slot.group_base + lead];
    const float factor = gradient_factor(f);
    double sum = 0.0;
    for (long long c = 0; c < slot.cols; ++c) {
        const long long element = slot.offset + (lead * slot.rows + r) * slot.cols + c;
        const float value = direction(row, mean, f.col[slot.col_base + lead * slot.cols + c],
                                      prepared(f.g[element], factor));
        sum += static_cast<double>(value) * static_cast<double>(value);
    }
    row_squares[t] = static_cast<float>(sum);
}

// Per tensor: 1 / max(1, rms(update) / threshold).
__global__ void slot_scale_kernel(const long long* table, int slots, const float* row_squares,
                                  float* slot_scale, float threshold) {
    const int index = blockIdx.x * kThreads + threadIdx.x;
    if (index >= slots) return;
    const Slot slot = load_slot(table, index);
    double sum = 0.0;
    for (long long k = 0; k < slot.lead * slot.rows; ++k) sum += static_cast<double>(row_squares[slot.row_base + k]);
    const float rms = static_cast<float>(sqrt(sum / static_cast<double>(slot.numel)));
    slot_scale[index] = 1.f / fmaxf(rms / threshold, 1.f);
}

struct Position {
    Slot slot;
    int index;
    long long lead, r, c;
};

__device__ __forceinline__ Position locate(const long long* table, int slots, long long element) {
    Position at;
    at.index = find_slot(table, slots, kTableOffset, element);
    at.slot = load_slot(table, at.index);
    const long long local = element - at.slot.offset;
    at.c = local % at.slot.cols;
    const long long row = local / at.slot.cols;
    at.r = row % at.slot.rows;
    at.lead = row / at.slot.rows;
    return at;
}

// Adafactor (relative_step and scale_parameter off, no first moment).
__global__ void adafactor_apply_kernel(Factored f, float* p, float* g, const float* decay, const float* rate,
                                       long long n, const double* derived, float weight_decay) {
    const long long i = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    if (i >= n) return;
    if (derived[kStep] != 0.0) {
        const float step = element_step(static_cast<float>(derived[kStep]), rate, i);
        const Position at = locate(f.table, f.slots, i);
        const float update = clipped_update(f, at.slot, at.index, at.lead, at.r, at.c, gradient_factor(f));
        float value = p[i];
        if (weight_decay > 0.f) value = sub(value, mul(mul(value, decay[i]), mul(weight_decay, step)));
        p[i] = sub(value, mul(update, step));
    }
    g[i] = 0.f;
}

// CAME: the first moment of the clipped update.
__global__ void came_moment_kernel(Factored f, float* m, long long n, const double* derived, float rate1) {
    const long long i = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    if (i >= n || derived[kFinite] == 0.0) return;
    const Position at = locate(f.table, f.slots, i);
    const float update = clipped_update(f, at.slot, at.index, at.lead, at.r, at.c, gradient_factor(f));
    m[i] = add(m[i], mul(sub(update, m[i]), rate1));
}

// CAME: the parameters, from the first moment scaled by the factored
// instability statistics (`row`, `col`, `group` of `f` are those here).
__global__ void came_apply_kernel(Factored f, float* p, float* g, const float* decay, const float* rate,
                                  long long n, const double* derived, float weight_decay) {
    const long long i = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    if (i >= n) return;
    if (derived[kStep] != 0.0) {
        const float step = element_step(static_cast<float>(derived[kStep]), rate, i);
        const Position at = locate(f.table, f.slots, i);
        const Slot& slot = at.slot;
        const float update = direction(f.row[slot.row_base + at.lead * slot.rows + at.r],
                                       f.group[slot.group_base + at.lead],
                                       f.col[slot.col_base + at.lead * slot.cols + at.c], f.m[i]);
        float value = p[i];
        if (weight_decay > 0.f) value = sub(value, mul(mul(value, decay[i]), mul(weight_decay, step)));
        p[i] = sub(value, mul(update, step));
    }
    g[i] = 0.f;
}

// ---------------------------------------------------------------------------
// Prodigy schedule-free (LoganBooker/prodigy-plus-schedule-free with an
// unfactored second moment). p is y, m is z, v the second moment scaled by
// d^2; s and p0 are read at every kProdigySlice-th element of each tensor.
// Derived words: 3 = d, 4 = d^2 / sqrt(d0), 5 = d lr (0 for a skipped step),
// 6 = the averaging weight c, 7 = 1 - beta1 (1 - c), kWeightSum.
// ---------------------------------------------------------------------------

__device__ __forceinline__ bool sliced(const Position& at, long long element) {
    return (element - at.slot.offset) % kProdigySlice == 0;
}

// The second moment, and s where it is kept.
__global__ void prodigy_sf_moments_kernel(const float* g, float* v, float* s, const long long* table,
                                          int slots, long long n, const double* derived, float rate2,
                                          float rate3) {
    const long long i = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    if (i >= n) return;
    const float finite = static_cast<float>(derived[kFinite]);
    const float gradient = prepared(g[i], static_cast<float>(derived[kGradientFactor]));
    const float d = static_cast<float>(derived[kWord3]);
    v[i] = add(v[i], mul(mul(sub(mul(mul(gradient, gradient), mul(d, d)), v[i]), finite), rate2));
    if (!sliced(locate(table, slots, i), i)) return;
    const float gain = static_cast<float>(derived[kWord4]);
    s[i] = add(s[i], mul(sub(mul(gradient, gain), mul(s[i], rate3)), finite));
}

// Over the sliced elements: the inner product of the gradient with p0 - z
// (partial word 2) and the sum of |s| (word 3), per block.
__global__ void prodigy_sf_statistics_kernel(const float* g, const float* z, const float* p0, const float* s,
                                             const long long* table, int slots, long long n, int blocks,
                                             const double* derived, double* partial) {
    __shared__ double scratch[kThreads];
    const long long begin = n * blockIdx.x / blocks, end = n * (blockIdx.x + 1) / blocks;
    const float factor = static_cast<float>(derived[kGradientFactor]);
    double inner = 0.0, magnitude = 0.0;
    for (long long i = begin + threadIdx.x; i < end; i += kThreads) {
        if (!sliced(locate(table, slots, i), i)) continue;
        inner += static_cast<double>(prepared(g[i], factor)) * static_cast<double>(sub(p0[i], z[i]));
        magnitude += fabs(static_cast<double>(s[i]));
    }
    inner = block_sum(inner, scratch);
    magnitude = block_sum(magnitude, scratch);
    if (threadIdx.x == 0) {
        partial[blockIdx.x * kPartialWords + 2] = inner;
        partial[blockIdx.x * kPartialWords + 3] = magnitude;
    }
}

// The update direction of one element before its tensor's scale:
// d g / (sqrt(v) + d eps).
__device__ __forceinline__ float prodigy_sf_direction(float gradient, float second, float d, float eps) {
    return mul(gradient, d) / add(sqrtf(second), mul(d, eps));
}

// One block per tensor: 1 / sqrt(max(1, rms of its update)), the reference's
// StableAdamW scaling.
__global__ void prodigy_sf_scale_kernel(const float* g, const float* v, const long long* table,
                                        const double* derived, float eps, float* slot_scale) {
    __shared__ double scratch[kThreads];
    const Slot slot = load_slot(table, static_cast<int>(blockIdx.x));
    const float factor = static_cast<float>(derived[kGradientFactor]);
    const float d = static_cast<float>(derived[kWord3]);
    double squares = 0.0;
    for (long long k = threadIdx.x; k < slot.numel; k += kThreads) {
        const long long i = slot.offset + k;
        const float value = prodigy_sf_direction(prepared(g[i], factor), v[i], d, eps);
        squares += static_cast<double>(value) * static_cast<double>(value);
    }
    squares = block_sum(squares, scratch);
    if (threadIdx.x == 0) {
        const float rms = static_cast<float>(sqrt(squares / static_cast<double>(slot.numel)));
        slot_scale[blockIdx.x] = rsqrtf(fmaxf(rms, 1.f));
    }
}

// The parameters: y <- lerp(y, z, c) - d lr (1 - beta1 (1 - c)) u ; z <- z - d lr u.
__global__ void prodigy_sf_apply_kernel(float* y, float* g, float* z, const float* v, const float* decay,
                                        const float* rate, const long long* table, int slots,
                                        const float* slot_scale, long long n, const double* derived,
                                        float eps, float weight_decay) {
    const long long i = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    if (i >= n) return;
    if (derived[kFinite] != 0.0) {
        const float d = static_cast<float>(derived[kWord3]);
        const float step = element_step(static_cast<float>(derived[kWord5]), rate, i);
        const float c = static_cast<float>(derived[kWord6]);
        const float xy = static_cast<float>(derived[kWord7]);
        const Position at = locate(table, slots, i);
        float update = mul(prodigy_sf_direction(prepared(g[i], static_cast<float>(derived[kGradientFactor])),
                                                v[i], d, eps), slot_scale[at.index]);
        if (weight_decay > 0.f) update = add(update, mul(mul(y[i], decay[i]), weight_decay));
        const float moved = add(y[i], mul(sub(z[i], y[i]), c));
        z[i] = sub(z[i], mul(update, step));
        y[i] = sub(moved, mul(update, mul(step, xy)));
    }
    g[i] = 0.f;
}

// The average of the weights an inference reads, after the update: those are
// the parameters, or for schedule-free (`z` given) the point between its two
// sequences, y + (z - y) `evaluate` with evaluate = 1 - 1 / beta1. A skipped
// step leaves the average alone.
__global__ void average_kernel(const float* p, const float* z, float* average, long long n,
                               const double* derived, const double* hyper, float evaluate) {
    const long long i = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    if (i >= n || derived[kFinite] == 0.0) return;
    float value = p[i];
    if (z) value = add(value, mul(sub(z[i], value), evaluate));
    average[i] = add(average[i], mul(sub(value, average[i]), static_cast<float>(hyper[kHyperEmaRate])));
}

unsigned grid_for(long long threads) {
    const long long blocks = (threads + kThreads - 1) / kThreads;
    if (blocks > 0x7fffffffLL) throw std::overflow_error("fused optimizer: too many elements for one launch");
    return static_cast<unsigned>(blocks > 0 ? blocks : 1);
}

float* f32(const at::Tensor& tensor) { return tensor.mutable_data_ptr<float>(); }

void require(const at::Tensor& tensor, c10::ScalarType dtype, std::int64_t numel, const char* what) {
    if (!tensor.defined() || !tensor.is_cuda() || tensor.scalar_type() != dtype || !tensor.is_contiguous()
        || tensor.numel() != numel)
        throw std::logic_error(std::string("fused optimizer: device state has no valid ") + what);
}

}  // namespace

void fused_optimizer_step(const FusedOptimizer& step) {
    const auto n = step.params.numel();
    require(step.params, at::kFloat, n, "parameters");
    require(step.grads, at::kFloat, n, "gradient");
    require(step.m, at::kFloat, n, "first moment");
    require(step.v, at::kFloat, n, "second moment");
    require(step.decay, at::kFloat, n, "decay mask");
    require(step.hyper, at::kDouble, kHyperWords, "step values");
    require(step.status, at::kDouble, kStatusWords, "status");
    require(step.partial, at::kDouble, kReduceBlocks * kPartialWords, "partial sums");
    require(step.derived, at::kDouble, kDerivedWords, "derived values");
    require(step.loss, at::kFloat, 1, "loss");

    Constants c;
    c.optimizer = static_cast<int>(step.kind);
    // One block per 2^16 elements, at most kReduceBlocks.
    c.blocks = static_cast<int>(std::max<std::int64_t>(1, std::min<std::int64_t>(kReduceBlocks, (n + 65535) / 65536)));
    c.scaled = step.scaled ? 1 : 0;
    c.safeguard_warmup = step.safeguard_warmup ? 1 : 0;
    c.max_grad_norm = step.max_grad_norm;
    c.beta1 = step.beta1;
    c.beta2 = step.beta2;
    c.beta3 = step.beta3;
    c.eps = step.eps;
    c.eps2 = step.eps2;
    c.weight_decay = step.weight_decay;
    c.d0 = step.d0;
    c.d_coef = step.d_coef;
    c.growth_rate = step.growth_rate;
    c.clip_threshold = step.clip_threshold;

    const int scalars_needed = c.optimizer == kScheduleFree ? 2
        : c.optimizer == kProdigy || c.optimizer == kProdigyScheduleFree ? 3 : 0;
    if (scalars_needed) require(step.scalars, at::kDouble, scalars_needed, "optimizer scalars");
    double* scalars = scalars_needed ? step.scalars.mutable_data_ptr<double>() : nullptr;

    c10::cuda::CUDAGuard guard(step.params.device());
    const auto stream = at::cuda::getCurrentCUDAStream(step.params.device().index()).stream();
    float* p = f32(step.params);
    float* g = f32(step.grads);
    float* m = f32(step.m);
    float* v = f32(step.v);
    const float* decay = step.decay.const_data_ptr<float>();
    const float* rate = nullptr;
    if (step.rate.defined()) {
        require(step.rate, at::kFloat, n, "learning-rate multiples");
        rate = step.rate.const_data_ptr<float>();
    }
    double* partial = step.partial.mutable_data_ptr<double>();
    double* derived = step.derived.mutable_data_ptr<double>();
    double* status = step.status.mutable_data_ptr<double>();
    const double* hyper = step.hyper.const_data_ptr<double>();
    const float* loss = step.loss.const_data_ptr<float>();
    const unsigned elements = grid_for(n);
    // The averaging rates 1 - beta are formed in fp64 and then rounded, as the
    // operator form's are: 1 - 0.999f is off by 5e-5 of itself.
    const auto beta1 = static_cast<float>(step.beta1);
    const auto rate1 = static_cast<float>(1.0 - step.beta1), rate2 = static_cast<float>(1.0 - step.beta2);
    const auto rate3 = static_cast<float>(1.0 - step.beta3);
    const auto eps = static_cast<float>(step.eps), weight_decay = static_cast<float>(step.weight_decay);

    const float* p0 = nullptr;
    if (c.optimizer == kProdigy) {
        if (step.aux.size() != 2) throw std::logic_error("fused optimizer: Prodigy state is incomplete");
        require(step.aux[0], at::kFloat, n, "Prodigy s");
        require(step.aux[1], at::kFloat, n, "Prodigy starting point");
        p0 = step.aux[1].const_data_ptr<float>();
    }
    reduce_gradient_kernel<<<c.blocks, kThreads, 0, stream>>>(g, p, p0, rate, n, c.blocks, partial);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    finalize_kernel<<<1, 1, 0, stream>>>(c, 0, partial, hyper, scalars, status, loss, derived);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // After the update, whichever it is: the weight average, when one is kept.
    if (step.ema.defined()) require(step.ema, at::kFloat, n, "weight average");
    const auto average = [&] {
        if (!step.ema.defined()) return;
        const bool schedule_free = c.optimizer == kScheduleFree || c.optimizer == kProdigyScheduleFree;
        average_kernel<<<elements, kThreads, 0, stream>>>(p, schedule_free ? m : nullptr, f32(step.ema), n,
            derived, hyper, static_cast<float>(1.0 - 1.0 / step.beta1));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };

    switch (c.optimizer) {
        case kAdamW:
            adamw_kernel<<<elements, kThreads, 0, stream>>>(p, g, m, v, decay, rate, n, derived, rate1, rate2,
                                                             eps, weight_decay);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            average();
            return;
        case kScheduleFree:
            schedulefree_kernel<<<elements, kThreads, 0, stream>>>(p, g, m, v, decay, rate, n, derived, beta1,
                                                                    rate2, eps, weight_decay);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            average();
            return;
        case kProdigy: {
            float* s = f32(step.aux[0]);
            prodigy_moments_kernel<<<elements, kThreads, 0, stream>>>(
                g, m, v, s, step.safeguard_warmup ? nullptr : rate, n, derived, rate1, rate2, rate3);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            reduce_abs_kernel<<<c.blocks, kThreads, 0, stream>>>(s, n, c.blocks, partial);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            finalize_kernel<<<1, 1, 0, stream>>>(c, 1, partial, hyper, scalars, status, loss, derived);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            prodigy_apply_kernel<<<elements, kThreads, 0, stream>>>(p, g, m, v, decay, rate, n, derived,
                                                                     weight_decay);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            average();
            return;
        }
        case kAdopt:
            adopt_kernel<<<elements, kThreads, 0, stream>>>(p, g, m, v, decay, rate, n, derived, rate1, rate2,
                                                             eps, weight_decay);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            average();
            return;
        case kProdigyScheduleFree: {
            if (step.aux.size() != 2 || step.scratch.size() != 1 || !step.table.defined()
                || step.table.dim() != 2 || step.table.size(1) != kTableColumns)
                throw std::logic_error("fused optimizer: Prodigy schedule-free state is incomplete");
            const auto slots = static_cast<int>(step.table.size(0));
            require(step.table, at::kLong, static_cast<std::int64_t>(slots) * kTableColumns, "slot table");
            require(step.aux[0], at::kFloat, n, "Prodigy s");
            require(step.aux[1], at::kFloat, n, "Prodigy starting point");
            require(step.scratch[0], at::kFloat, slots, "tensor scratch");
            const auto* table = reinterpret_cast<const long long*>(step.table.const_data_ptr<std::int64_t>());
            float* s = f32(step.aux[0]);
            float* slot_scale = f32(step.scratch[0]);
            // The second moment and s; the step-size statistics from them
            // (they read z before it moves); each tensor's update scale;
            // then the new d for the next step and the parameters.
            prodigy_sf_moments_kernel<<<elements, kThreads, 0, stream>>>(g, v, s, table, slots, n, derived,
                                                                          rate2, rate3);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            prodigy_sf_statistics_kernel<<<c.blocks, kThreads, 0, stream>>>(
                g, m, step.aux[1].const_data_ptr<float>(), s, table, slots, n, c.blocks, derived, partial);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            prodigy_sf_scale_kernel<<<static_cast<unsigned>(slots), kThreads, 0, stream>>>(
                g, v, table, derived, eps, slot_scale);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            finalize_kernel<<<1, 1, 0, stream>>>(c, 2, partial, hyper, scalars, status, loss, derived);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            prodigy_sf_apply_kernel<<<elements, kThreads, 0, stream>>>(p, g, m, v, decay, rate, table, slots,
                                                                        slot_scale, n, derived, eps, weight_decay);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            average();
            return;
        }
        default:
            break;
    }

    // Adafactor and CAME.
    const bool came = c.optimizer == kCame;
    if (step.aux.size() != (came ? 4u : 2u) || step.scratch.size() != 3
        || !step.table.defined() || step.table.dim() != 2 || step.table.size(1) != kTableColumns)
        throw std::logic_error("fused optimizer: factored state is incomplete");
    const auto total_rows = step.aux[0].numel(), total_cols = step.aux[1].numel();
    const auto groups = step.scratch[0].numel();
    const auto slots = static_cast<int>(step.table.size(0));
    require(step.table, at::kLong, static_cast<std::int64_t>(slots) * kTableColumns, "slot table");
    require(step.aux[0], at::kFloat, total_rows, "row statistics");
    require(step.aux[1], at::kFloat, total_cols, "column statistics");
    require(step.scratch[0], at::kFloat, groups, "group scratch");
    require(step.scratch[1], at::kFloat, total_rows, "row scratch");
    require(step.scratch[2], at::kFloat, slots, "tensor scratch");
    if (came) {
        require(step.aux[2], at::kFloat, total_rows, "instability rows");
        require(step.aux[3], at::kFloat, total_cols, "instability columns");
    }
    Factored f;
    f.table = reinterpret_cast<const long long*>(step.table.const_data_ptr<std::int64_t>());
    f.slots = slots;
    f.g = g;
    f.row = step.aux[0].const_data_ptr<float>();
    f.col = step.aux[1].const_data_ptr<float>();
    f.group = step.scratch[0].const_data_ptr<float>();
    f.slot_scale = step.scratch[2].const_data_ptr<float>();
    f.m = m;
    f.derived = derived;
    float* group = f32(step.scratch[0]);
    float* row_squares = f32(step.scratch[1]);
    float* slot_scale = f32(step.scratch[2]);
    const unsigned statistics = grid_for(total_rows + total_cols);

    // Second-moment statistics of the gradient per row and column, then what
    // the update reads from them: each group's mean row statistic and each
    // tensor's clip.
    factor_statistics_kernel<<<statistics, kThreads, 0, stream>>>(f, 0, eps, rate2, came ? 0 : 1,
        total_rows, total_cols, f32(step.aux[0]), f32(step.aux[1]));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    group_means_kernel<<<grid_for(groups), kThreads, 0, stream>>>(f.table, slots, f.row, group, groups);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    row_squares_kernel<<<grid_for(total_rows), kThreads, 0, stream>>>(f, row_squares, total_rows);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    slot_scale_kernel<<<grid_for(slots), kThreads, 0, stream>>>(f.table, slots, row_squares, slot_scale,
                                                                static_cast<float>(step.clip_threshold));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (!came) {
        adafactor_apply_kernel<<<elements, kThreads, 0, stream>>>(f, p, g, decay, rate, n, derived, weight_decay);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        average();
        return;
    }
    // CAME: the first moment of the clipped update, the instability
    // statistics of (update - moment), their group means (the gradient's are
    // no longer needed, so they take the same scratch), and the parameters.
    came_moment_kernel<<<elements, kThreads, 0, stream>>>(f, m, n, derived, rate1);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    factor_statistics_kernel<<<statistics, kThreads, 0, stream>>>(f, 1, static_cast<float>(step.eps2),
        rate3, 0, total_rows, total_cols, f32(step.aux[2]), f32(step.aux[3]));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    Factored instability = f;
    instability.row = step.aux[2].const_data_ptr<float>();
    instability.col = step.aux[3].const_data_ptr<float>();
    group_means_kernel<<<grid_for(groups), kThreads, 0, stream>>>(f.table, slots, instability.row, group, groups);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    came_apply_kernel<<<elements, kThreads, 0, stream>>>(instability, p, g, decay, rate, n, derived,
                                                          weight_decay);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    average();
}

}  // namespace foxburrow::train
