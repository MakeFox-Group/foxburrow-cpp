#pragma once

// Lightweight image decoding wrapper around stb_image. Handles PNG/JPEG/WebP
// from raw bytes; always returns a contiguous [H, W, C] uint8 tensor on CPU.
// C is 4 (RGBA) when the source has an alpha channel, otherwise 3 (RGB).
//
// The implementation lives in `image_io.cpp` (which includes stb_image with
// STB_IMAGE_IMPLEMENTATION). Avoid double-inclusion by NOT including stb in
// any other translation unit.

#include <torch/torch.h>

#include <cstdint>
#include <string>
#include <vector>

namespace foxburrow {

// Decode an image from in-memory bytes. Returns [H, W, C] uint8 tensor.
// `prefer_rgba`: if true, force C=4 even when the source has no alpha.
// Throws std::runtime_error on decode failure.
torch::Tensor decode_image_bytes(const std::uint8_t* data, std::size_t len,
                                 bool prefer_rgba = false);

// Convenience: decode from a std::vector<uint8_t>.
inline torch::Tensor decode_image_bytes(const std::vector<std::uint8_t>& bytes,
                                        bool prefer_rgba = false)
{
    return decode_image_bytes(bytes.data(), bytes.size(), prefer_rgba);
}

// Resize a uint8 [H, W, C] image (C ∈ {1, 3, 4}) using Lanczos-3 sampling that
// closely matches PIL's `Image.resize(..., Image.Resampling.LANCZOS)`. Filters
// in straight-alpha sRGB space (NO gamma decode, NO premultiplication) — the
// same convention PIL uses. Returns a contiguous uint8 [new_h, new_w, C]
// tensor on CPU.
//
// Expected to be within ±1 LSB of PIL on uint8 output; the residual comes
// from stb's internal float32 vs PIL's fp64+Q0.22 fixed-point.
torch::Tensor lanczos_resize_u8(const torch::Tensor& src_hwc,
                                int new_h, int new_w);

}  // namespace foxburrow
