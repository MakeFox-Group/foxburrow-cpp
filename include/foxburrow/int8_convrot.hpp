#pragma once

// INT8 W8A8 with ConvRot — ComfyUI's `{"format": "int8_tensorwise",
// "convrot": true, "convrot_groupsize": 256}` checkpoints.
//
// THE ROTATION IS THE WHOLE POINT. Plain per-tensor int8 dies on transformer
// activations because a handful of channels carry outliers ~100x the median, and
// one shared scale then spends its entire 8-bit range on them. ConvRot inserts an
// orthogonal rotation R that mixes each group of 256 channels together, spreading
// those outliers across the group before quantisation. Since R is orthogonal,
//
//     x @ W^T  ==  (x @ R) @ (W @ R)^T
//
// so the rotation costs nothing mathematically: the quantiser folded `W @ R` into
// the stored weight offline, and the runtime only has to apply `x @ R` to the
// activation before quantising it. Skipping that rotation does not degrade the
// output, it computes a different function entirely.
//
// R is block-diagonal with 256x256 blocks, each a NORMALISED REGULAR HADAMARD —
// NOT the usual Sylvester one. comfy_kitchen builds it as a 4-fold Kronecker
// power of
//
//     h4 = [[ 1,  1,  1, -1],
//           [ 1,  1, -1,  1],
//           [ 1, -1,  1,  1],
//           [-1,  1,  1,  1]]
//
// divided by sqrt(256) = 16. Because it is a Kronecker power, it factors into
// four radix-4 butterfly stages at strides 1, 4, 16, 64 — a fast transform of
// ~4 x 256 x 4 adds per group instead of the 256x256 multiply-accumulate a
// literal matmul would do. Every entry is +-1, so there are no multiplies in the
// transform at all beyond the single final scale.
//
// Storage per linear:
//   weight        I8  [N, K]     already rotated, then row-wise quantised
//   weight_scale  F32 [N, 1]     per-OUTPUT-channel (despite "tensorwise")
//
// The activation is quantised per ROW (per token) at call time, so the GEMM is
// genuinely W8A8 on int8 tensor cores and the output needs a rank-1 rescale by
// the outer product of the row and column scales.

#include <torch/torch.h>

#include <spdlog/spdlog.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace foxburrow::int8cr {

// The only group size ComfyUI emits, and the only one the fused kernel handles.
// A power of 4 is required for the radix-4 factorisation.
inline constexpr int64_t kGroupSize = 256;

// True iff `device` can run the int8 tensor-core GEMM this path needs.
bool has_int8_tensorcores(torch::Device device);

// A layer's `comfy_quant` blob: a U8 tensor holding JSON, e.g.
//   {"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}
//   {"format": "w6a8_int8", "group_size": 16, "convrot": true, "convrot_groupsize": 256}
// Each value is read at the top level, then from a "params" object, as ComfyUI's
// loader does (comfy/ops.py). The one reader of the blob for every loader.
struct ComfyQuant {
    std::string format;                 // "" when the blob names none
    int64_t convrot_group = kGroupSize; // the ConvRot rotation group
    bool    convrot_given = false;      // false: the blob names none, the default above
    int64_t group_size    = 16;         // the grouped formats' scale group
    bool    group_given   = false;
};
// Throws std::runtime_error naming `who` on JSON that is not an object or a value
// of the wrong type (a group given as "16" or 16.0).
ComfyQuant parse_comfy_quant(const char* data, std::size_t len, const std::string& who);

// The ConvRot group alone, for the plain int8 loaders: a blob that is not JSON or
// names no group falls back to kGroupSize LOUDLY (a warning naming the layer),
// because the group decides WHICH channels get mixed together -- a wrong value
// does not fail, it loads, runs and emits noise.
int64_t convrot_group_from_json(const char* data, std::size_t len, const std::string& who);

// FUSED online rotation + per-row int8 quantisation, one kernel, one pass.
//
// The rotated activation is NEVER written to global memory: each block keeps a
// row resident, runs the four butterfly stages in place, reduces the row's absmax
// and emits int8 directly. Materialising it instead would cost an extra write and
// read of a [tokens, K] bf16 tensor per linear — on a packed H3 sequence that is
// hundreds of MB of pure traffic per layer.
//
// `x` must be 2-D, contiguous, and its last dim divisible by kGroupSize.
// Returns {q [M rounded up to `row_align`, K] int8, scale [M, 1] float32}, scale = row_absmax / 127.
// The rows past M are zeros (a GEMM that wants aligned rows gets them with no second copy).
std::pair<torch::Tensor, torch::Tensor>
rotate_and_quantize_rows(const torch::Tensor& x, int64_t group_size = kGroupSize, int64_t row_align = 1);

// TEST HOOK. Force the grouped (large-K, two-pass) quantise kernel regardless
// of whether the row would fit whole-row shared memory, so the two kernels can
// be run on the same input and diffed. Off by default; nothing in production
// sets it. See tools/convrot_check.cpp.
void set_convrot_force_grouped(bool on);

// The GEMM of an INT8 ConvRot linear.
//   CublasLt    -- at::_int_mm (cuBLASLt's s8 GEMM) into an s32 [M, N], then the rescale
//                  kernel. Any shape, any float dtype, any card with int8 tensor cores.
//   HandWritten -- the hand-written s8 kernel SDXL's per-token linears run
//                  (sdxl_fp8::gemm): scale and bias applied in its epilogue, the output
//                  rounded once and stored, no s32 intermediate and no cuBLASLt workspace.
//                  Measured on MOSS's four linear shapes (tools/int8_gemm_bench): 2.6-3.0x
//                  cuBLASLt's path on a 4070 SUPER (53-59 -> 139-177 T-ops/s), 2.8-3.4x on a
//                  4070 Ti. It reads the weight as stored, [N, K] with K contiguous: never
//                  `weight_transposed`. fp16 or bf16 activations, K a multiple of 128, N of
//                  8, a per-output-channel scale ([N]; cuBLASLt's path also takes one scale
//                  for the tensor), a bias already in the activations' format, sm_89 or newer. A call outside that is an
//                  error, not a quiet cuBLASLt run: a model asks for this kernel by name.
enum class Int8Gemm { CublasLt, HandWritten };

// Whether `device` runs Int8Gemm::HandWritten (sm_89 or newer).
bool has_hand_written_int8_gemm(torch::Device device);

// y = (x @ R) @ W^T * (row_scale (x) col_scale) + bias
//
// `weight` is the stored I8 [N, K] (already rotated offline), `weight_scale` its
// F32 per-output-channel scale, shape [N] or [N, 1]. `input` may be any rank; the
// leading dims are flattened for the GEMM and restored on the way out.
//
// `weight_transposed`: `weight` is already the contiguous [K, N] the GEMM
// multiplies by, made once by the caller (int8_convrot_transposed) for several
// calls in a row; otherwise each call makes that copy for itself.
//
// `gemm`: which kernel multiplies (Int8Gemm above).
torch::Tensor int8_convrot_linear(const torch::Tensor& input,
                                  const torch::Tensor& weight,
                                  const torch::Tensor& weight_scale,
                                  const torch::Tensor& bias,
                                  int64_t group_size = kGroupSize,
                                  bool weight_transposed = false,
                                  Int8Gemm gemm = Int8Gemm::CublasLt);
// The [K, N] form of an I8 [N, K] weight that int8_convrot_linear's
// `weight_transposed` takes (padded as the GEMM needs it).
torch::Tensor int8_convrot_transposed(const torch::Tensor& weight);

// GROUPED INT8 (comfy_kitchen's AsymW4A8Int8Layout): expand a packed 4- or
// 6-bit weight into the int8 [N, K] form int8_convrot_linear consumes. K comes
// from the scale grid (s_rel columns x group_size), the bit depth from the packed
// width, as comfy_kitchen reads them.
//
//   W4A8 (`asym_w4a8_int8`):
//   qdata     I8  [N, K/2]   two nibbles per byte: low = column 2j, high = 2j+1
//   codebook  F32 [16]       Lloyd-Max levels; undefined -> uniform (q - 8)
//   W6A8 (`w6a8_int8`):
//   qdata     I8  [N, 3K/4]  the nibble plane of the low 4 bits, then a K/4-byte
//                            plane of the top 2 (column c: byte c/4, bit 2*(c%4))
//   codebook  none           uniform, level = code - 32
//   both:
//   s_rel     F8_E4M3 [N, K/group_size]  per-row per-group scale (stays fp8
//                                        resident; the kernel decodes it)
//
//   int8[n,k] = clamp(rint(level(code) * s_rel[n, k/group_size]), -127, 127)
//
// This is bit-identical to comfy_kitchen's fused Triton/CUDA dequant (rint =
// round-half-to-even there and here). The result feeds int8_convrot_linear with
// the file's F32 per-channel scale -- the weight was ConvRot-rotated offline by
// the SAME regular-Hadamard convention as int8_tensorwise, so the activation
// path needs nothing new. Cost is one bandwidth-bound pass per call; the packed
// weight stays resident at 0.5 or 0.75 B/elem, which is the point -- a
// resident-int8 copy of the whole DiT would double its footprint.
torch::Tensor dequant_grouped_to_int8(const torch::Tensor& qdata,
                                      const torch::Tensor& s_rel,
                                      const torch::Tensor& codebook,
                                      int64_t group_size);

// The dense [group_size, group_size] rotation, cached per (size, device, dtype).
// Only needed to un-rotate a stored weight back into its original basis — the
// forward path uses the fast transform and never forms this matrix. On a card it
// is the card's process constant (kGroupSize, fp32), made at boot by
// make_card_constants -- any other CUDA key throws; a host or Meta one is made
// on first use.
const torch::Tensor& hadamard_regular(int64_t size, torch::Device device,
                                      c10::ScalarType dtype);
// Makes `device`'s process constants -- the rotation above at kGroupSize, fp32 --
// once, at boot, under the caller's scopes (main: a named weight slot of the card,
// never a stage's pool, E35).
void make_card_constants(torch::Device device);

// Dequantise a stored ConvRot weight back to `dtype` in the ORIGINAL basis:
// rotates by R again (R is symmetric here, so R^-1 == R^T == R). For debugging
// and for any consumer that cannot take the int8 path.
torch::Tensor dequantize_weight(const torch::Tensor& weight_i8,
                                const torch::Tensor& weight_scale,
                                int64_t group_size, c10::ScalarType dtype);

}  // namespace foxburrow::int8cr
