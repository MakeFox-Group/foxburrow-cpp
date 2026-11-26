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
// The table also holds the convolutions' choices (conv below, which has no cuBLAS form;
// [sdxl] fp8_conv needs fp8_kernels = handwritten, so its table is always loaded).
void configure(bool handwritten, const std::filesystem::path& table);
bool enabled() noexcept;

// Or s8 operands (both kChar): x_scale [M] (one per activation row), w_scale [N] (one per
// weight row), summed exactly in s32 -- the per-token s8 linears. Those also store bf16
// (Plain only, the bias then bf16 as well): the INT8 ConvRot linears of the models that run
// bf16 (int8_convrot.hpp, Int8Gemm::HandWritten).
// out must be a contiguous fp16 [M, N] (or [M, N/2] for Geglu) on x's device. Returns false
// (out untouched) when the call is outside what the kernels cover: an output that is neither
// fp16 nor an s8 Plain call's bf16, a bias not in the output's format, K not a
// multiple of 128, N not a multiple of 8 (Geglu: of 128), operands not 16-byte aligned or
// not all on x's device, scales other than one fp32 each (e4m3) or per row (s8), a card
// below sm_89.
// geglu_amax (Geglu only, optional): receives a new fp32 [1] holding the largest |out|, the
// value fp8::quantize_dynamic's max pass would find, for fp8::quantize_with_amax.
bool gemm(const at::Tensor& x_fp8, const at::Tensor& w_fp8, const at::Tensor& x_scale,
          const at::Tensor& w_scale, const at::Tensor& bias, const at::Tensor& residual, Epilogue epilogue,
          at::Tensor& out, at::Tensor* geglu_amax = nullptr);

// A convolution as an implicit GEMM on the same tensor cores (sm_89+). x_fp8: the e4m3
// input, logical [N, C, H, W] in channels-last storage, with one fp32 scale (x_scale [1]);
// w_fp8: the weight as e4m3 [Cout, ks, ks, C] (K-contiguous) with per-output-channel fp32
// scales (w_scale [Cout]) -- or both s8 (kChar), summed exactly in s32; bias: fp16 [Cout] or undefined; residual: fp16 channels-last
// [N, Cout, OH, OW] -- or [N, Cout], each sample's row broadcast over its pixels -- added in
// fp32 and rounded once (Epilogue::Residual), or undefined; out:
// fp16 channels-last [N, Cout, OH, OW] = conv(x, w) * scales (+ bias) (+ residual), with
// OH = (H + 2 pad - ks) / stride + 1. Each (card, shape, epilogue) runs the variant the
// offline table names (fp8conv lines), the nearest M's otherwise, else one default. Returns
// false (out untouched) outside what the kernel covers: C % 64, Cout % 8, a card below
// sm_89, operands not on x's device or not 16-byte aligned, shapes that disagree.
// upsample_h/w (> 0): x is read nearest-upsampled to that size, without the upsampled tensor
// existing (PyTorch's nearest rule; the output is the upsampled grid's convolution).
bool conv(const at::Tensor& x_fp8, const at::Tensor& x_scale, const at::Tensor& w_fp8,
          const at::Tensor& w_scale, const at::Tensor& bias, const at::Tensor& residual, int64_t stride,
          int64_t pad, at::Tensor& out, int64_t upsample_h = 0, int64_t upsample_w = 0);

// The GEGLU projection's weight rows (and bias) in the order the Geglu epilogue reads:
// [value 0..63 | gate 0..63 | value 64..127 | gate 64..127 | ...]. rows = 2W, W % 64 == 0.
at::Tensor interleave_geglu_rows(const at::Tensor& rows);

}  // namespace foxburrow::sdxl_fp8
