#pragma once
// Hand-written FP8 (e4m3) GEMMs for SDXL's UNet linears on Ada (sm_89) and newer.
//
// D[M,N] = (a_scale * w_scale) * A[M,K] . W[N,K]^T (+ bias) (+ residual), fp32 accumulate
// with the partial sums promoted to true fp32 every 64-128 bytes of K (Ada's e4m3 mma keeps
// a 22-bit accumulator; promoted, these match or beat cuBLASLt's error), fp16 out.
//
// Epilogues:
//   Plain    -- alpha * acc + bias, rounded to fp16 (as cuBLASLt's bias epilogue).
//   Residual -- that, plus residual[M,N] in fp32, rounded once more to fp16: byte for byte
//               the separate GEMM followed by ATen's fp16 add, with one kernel fewer.
//   Geglu    -- the GEGLU projection, its weight rows interleaved in groups of 64 (see
//               interleave_geglu_rows): both halves rounded to fp16 as the linear stores
//               them, then geglu_kernel's arithmetic; writes D[M, N/2] only.
//
// Each (card model, shape, epilogue) runs the variant the offline table names
// (tools/sdxl_kernels, measured on that card); a shape the table lacks takes the nearest
// M's choice, and anything no variant covers returns false so the caller keeps cuBLASLt.
#include <torch/torch.h>

#include <filesystem>

namespace foxburrow::sdxl_fp8 {

enum class Epilogue : int { Plain = 0, Residual = 1, Geglu = 2 };
// Rows per value / gate group in the interleaved GEGLU projection.
inline constexpr int64_t kGegluGroup = 64;

// [sdxl] fp8_kernels: "cublas" (default) or "handwritten"; the table path is the INI's.
void configure(bool handwritten, const std::filesystem::path& table);
bool enabled() noexcept;

// out must be a contiguous fp16 [M, N] (or [M, N/2] for Geglu) on x's device. Returns false
// (out untouched) when the call is outside what the kernels cover: non-fp16 output, K not a
// multiple of 128, N not a multiple of 8 (Geglu: of 128), operands not 16-byte aligned or
// not all on x's device, scales other than one fp32 each, a card below sm_89.
bool gemm(const at::Tensor& x_fp8, const at::Tensor& w_fp8, const at::Tensor& x_scale,
          const at::Tensor& w_scale, const at::Tensor& bias, const at::Tensor& residual, Epilogue epilogue,
          at::Tensor& out);

// The GEGLU projection's weight rows (and bias) in the order the Geglu epilogue reads:
// [value 0..63 | gate 0..63 | value 64..127 | gate 64..127 | ...]. rows = 2W, W % 64 == 0.
at::Tensor interleave_geglu_rows(const at::Tensor& rows);

}  // namespace foxburrow::sdxl_fp8
