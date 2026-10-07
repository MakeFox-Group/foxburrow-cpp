#pragma once

// K-8: the low-rank path of an adapted linear layer as owned kernels.
//
// A low-rank adapter beside a frozen layer is a chain of two small GEMMs --
// rows through one factor, the result through the other -- whose middle is
// only `rank` wide. The library runs it as two launches and a third to fold
// the result into its destination. Here the chain is one tensor-core kernel:
// each block takes 64 rows through the first factor into registers, rounds
// them as the stored middle is rounded, and carries them through the second
// factor straight into the destination.
//
//   forward    T = x A^T              Y += s T B^T          (A [r, in], B [out, r])
//   backward   U = s G B              dX (+)= U A
//
// The two factor gradients are reductions over the rows and stay with the
// library, written by it directly into the step's flat fp32 gradient
// (accumulate_product): dB = G^T T (times s) and dA = U^T x.
//
// Measured on an RTX 5090 with captured steps, SDXL at 1024: a step is 95 ms
// with 22 adapters and 120 ms with 722, about 3.5 microseconds per launch at
// nine launches an adapter. This form is six.

#include <ATen/core/Tensor.h>

namespace foxburrow::train {

// Whether the chain kernel takes these operands: 16-bit dense rows on a card
// (or Meta), both layer widths multiples of 16, an even rank of at most 128,
// and storage aligned for paired loads. `rows` is the tensor the first factor
// multiplies, `rows_width`/`out_width` the widths before and after the chain.
bool lowrank_chain_supported(const at::Tensor& rows, std::int64_t rank, std::int64_t out_width);

// T = x A^T, rounded to x's dtype, and y += scale * T B^T, in place. x is
// [..., in] and y [..., out] with the same leading shape, both dense; down is
// [r, in], up [out, r]. Returns T as [M, r].
at::Tensor lowrank_forward(const at::Tensor& x, const at::Tensor& down, const at::Tensor& up,
                           const at::Tensor& y, double scale);

// U = scale * G B, rounded to G's dtype, and into dx (dense [..., in], G's
// leading shape) either dx += U A or, with `accumulate` false, dx = U A.
// Returns U as [M, r]. dx may be undefined: only U is formed then.
at::Tensor lowrank_backward(const at::Tensor& grad, const at::Tensor& down, const at::Tensor& up,
                            double scale, const at::Tensor& dx, bool accumulate);

// flat[offset, offset + p * q) viewed as [p, q] += alpha * a^T b, with a
// [M, p] and b [M, q] dense in one 16-bit dtype and flat fp32: the library's
// mixed-precision GEMM, accumulated in fp32 straight into the flat gradient.
// False when the library refuses the combination (the caller then takes the
// form that goes through a temporary); nothing was written.
bool accumulate_product(const at::Tensor& flat, std::int64_t offset, const at::Tensor& a,
                        const at::Tensor& b, double alpha);

}  // namespace foxburrow::train
