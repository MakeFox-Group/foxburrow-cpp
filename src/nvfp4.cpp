#include "foxburrow/nvfp4.hpp"
#include "foxburrow/failure_throw.hpp"
#include "foxburrow/nvfp4_native.hpp"
#include "foxburrow/meta_operator_plan.hpp"

#include <stdexcept>
#include <string>

namespace foxburrow {

// Dequantize a ComfyUI nvfp4-format weight to BF16 on CPU.
//   weight_u8:    U8       [out, in/2] — packed fp4 (HIGH nibble = even col, LOW = odd)
//   weight_scale: F8_E4M3  [out, in/16] — per-block scale (block_size = 16)
//   global_scale: F32 scalar (weight_scale_2)
//
// Per ComfyUI/comfy/float.py: quantize divides by (per_tensor_scale * block_scale_fp8),
// so dequant multiplies them back: x = fp4_val * block_scale * global_scale.
// FP4_E2M1 LUT: {0, 0.5, 1, 1.5, 2, 3, 4, 6} with sign bit 8..15 flipping signs.
// Device-agnostic NVFP4 dequant. The original ran exclusively on CPU and got
// called inside the prefetcher's loader callback — which executes on the
// caller's thread → stalled the main compute thread for hundreds of ms per
// layer (311 NVFP4 weights × 36 layers in Qwen3-8B = a lot). Calling this
// with GPU tensors keeps the work on the prefetcher's copy stream, so it
// pipelines properly with the previous layer's compute.
// Inverse of ComfyUI float.to_blocked(): undo the (32,16) tile rearrangement and
// crop the 128-row / 4-column padding back to the real [rows, cols].
//
// Forward is
//     blocks     = padded.view(nrb,128,ncb,4).permute(0,2,1,3)
//     rearranged = blocks.reshape(-1,4,32,4).transpose(1,2).reshape(-1,32,16)
// so this walks it backwards exactly.
static torch::Tensor from_blocked_scale(const torch::Tensor& stored,
                                        int64_t rows, int64_t cols) {
    const int64_t nrb = (rows + 127) / 128;
    const int64_t ncb = (cols + 3) / 4;
    const int64_t padded_rows = nrb * 128;
    const int64_t padded_cols = ncb * 4;
    FB_CHECK_REASON(stored.numel() == padded_rows * padded_cols, ::foxburrow::ErrorReason::ModelUnusable,
                "nvfp4: blocked scale has ", stored.numel(), " elements, expected ",
                padded_rows * padded_cols, " for [", rows, ",", cols, "]");

    auto t = stored.reshape({nrb * ncb, 32, 4, 4})
                   .transpose(1, 2)                       // [nrb*ncb, 4, 32, 4]
                   .reshape({nrb, ncb, 128, 4})
                   .permute({0, 2, 1, 3})                 // [nrb, 128, ncb, 4]
                   .reshape({padded_rows, padded_cols});
    return t.narrow(0, 0, rows).narrow(1, 0, cols).contiguous();
}

torch::Tensor nvfp4_unswizzle_scale(const torch::Tensor& stored_scale,
                                    int64_t rows, int64_t cols) {
    return from_blocked_scale(stored_scale, rows, cols);
}

torch::Tensor dequant_nvfp4_to_bf16(const torch::Tensor& weight_u8,
                                    const torch::Tensor& weight_scale_fp8_in,
                                    float global_scale,
                                    int64_t expected_in_dim,
                                    bool blocked_scale)
{
    if (weight_u8.is_cuda() || (weight_u8.is_meta() && MetaOperatorPlanningScope::current()))
        return nvfp4::dequantize_cuda(weight_u8, weight_scale_fp8_in, global_scale,
                                    expected_in_dim, blocked_scale);
    static const float kFp4Lut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };

    const auto out_dim = weight_u8.size(0);
    const auto in_half = weight_u8.size(1);
    // Undo the cuBLAS tile swizzle before anything reads the scale positionally.
    auto weight_scale_fp8 = blocked_scale
        ? from_blocked_scale(weight_scale_fp8_in, out_dim, expected_in_dim / 16)
        : weight_scale_fp8_in;
    if (in_half * 2 != expected_in_dim) {
        throw std::runtime_error("nvfp4: packed inner dim " + std::to_string(in_half) +
                                 "*2 != expected " + std::to_string(expected_in_dim));
    }
    const auto scale_blocks = weight_scale_fp8.size(1);
    const auto block_size = expected_in_dim / scale_blocks;
    if (block_size * scale_blocks != expected_in_dim) {
        throw std::runtime_error("nvfp4: in_dim not divisible by scale_blocks");
    }

    const auto device = weight_u8.device();

    // Unpack nibbles. HIGH = even col (2i), LOW = odd col (2i+1).
    auto u8_long = weight_u8.to(torch::kLong);
    auto high = u8_long.bitwise_right_shift(4).bitwise_and(0x0F);  // [out, in/2]
    auto low  = u8_long.bitwise_and(0x0F);                         // [out, in/2]

    // LUT on the same device as the inputs so the index_select doesn't
    // implicitly cross device.
    auto lut = torch::from_blob(
        const_cast<float*>(kFp4Lut), {16},
        torch::TensorOptions().dtype(torch::kFloat32)
    ).to(device, torch::kFloat32, /*non_blocking=*/false, /*copy=*/true);

    auto fp_even = lut.index_select(0, high.flatten()).view({out_dim, in_half});
    auto fp_odd  = lut.index_select(0, low.flatten()).view({out_dim, in_half});

    // Interleave even/odd columns: result[r, 2i] = fp_even[r,i], result[r, 2i+1] = fp_odd[r,i].
    auto stacked = torch::stack({fp_even, fp_odd}, /*dim=*/-1);    // [out, in/2, 2]
    auto fp32 = stacked.contiguous().view({out_dim, expected_in_dim});

    // Per-block scale broadcast: [out, scale_blocks] -> [out, in_dim].
    auto scale_f32 = weight_scale_fp8.to(torch::kFloat32);          // [out, scale_blocks]
    auto scale_expanded = scale_f32.unsqueeze(-1)
                                   .expand({out_dim, scale_blocks, block_size})
                                   .reshape({out_dim, expected_in_dim});

    fp32.mul_(scale_expanded).mul_(global_scale);
    return fp32.to(torch::kBFloat16);
}

}  // namespace foxburrow
