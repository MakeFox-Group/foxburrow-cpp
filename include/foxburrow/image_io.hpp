#pragma once

// Image decoding wrapper around the bundled stb_image formats. Returns a
// contiguous [H, W, C] uint8 tensor on CPU with native channel count, or RGBA
// when explicitly requested.
//
// The implementation lives in `image_io.cpp` (which includes stb_image with
// STB_IMAGE_IMPLEMENTATION). Avoid double-inclusion by NOT including stb in
// any other translation unit.

#include <torch/torch.h>

#include <cstdint>
#include <string>
#include <vector>
#include <functional>
#include <memory>
#include "foxburrow/encoded_image.hpp"

namespace foxburrow {

// Install the fleet-wide input-edge ceiling (`max_input_edge`): the LARGEST
// eff_max_input_edge across enabled cards. Call once at startup, and only when
// an INI was actually read — 0 or negative leaves the gate OFF, which is the
// config-less behaviour.
//
// Enforced inside decode_image_bytes, because that is the ONE boundary every
// uploaded image crosses (~20 call sites across upscale, image ops, inpaint,
// the video families and both captioners). A submit-side validator would have
// to be repeated at each of them and would miss any new one.
void set_max_input_edge_limit(int edge);
int  max_input_edge_limit();

// Exact native allocation plan for the bundled supported decoders. Planning reads
// encoded metadata and DEFLATE symbols, never allocates a decoded pixel image.
struct ImageDecodePlan {
    enum class Codec { Png, Jpeg, Bmp, Tga, Pnm, Gif, Psd, Hdr, Pic };
    Codec codec;
    int width = 0, height = 0, channels = 0;
    bool prefer_rgba = false;
    std::size_t peak_bytes = 0, output_bytes = 0;
};
class HostStorageClaim;
using ImageStorageAllocator = std::function<std::shared_ptr<HostStorageClaim>(std::size_t)>;
ImageDecodePlan plan_image_decode(const std::uint8_t* data, std::size_t len,
                                  bool prefer_rgba = false);
// Caller reserves peak_bytes before entering; each native allocation splits
// that promise and its tensor-owned output keeps the physical claim alive.
torch::Tensor decode_image_bytes(const std::uint8_t* data, std::size_t len,
                                 const ImageDecodePlan& plan,
                                 const ImageStorageAllocator& allocate);

// Decode an image from in-memory bytes. Returns [H, W, C] uint8 tensor.
// `prefer_rgba`: if true, force C=4 even when the source has no alpha.
// Throws std::runtime_error on decode failure, or if either source edge
// exceeds max_input_edge_limit() (checked from the header, before any pixel
// buffer is allocated).
torch::Tensor decode_image_bytes(const std::uint8_t* data, std::size_t len,
                                 bool prefer_rgba = false);

// Convenience: decode from a std::vector<uint8_t>.
inline torch::Tensor decode_image_bytes(const std::vector<std::uint8_t>& bytes,
                                        bool prefer_rgba = false)
{
    return decode_image_bytes(bytes.data(), bytes.size(), prefer_rgba);
}

inline torch::Tensor decode_image_bytes(const EncodedImageBytes& bytes,
                                        bool prefer_rgba = false)
{
    return decode_image_bytes(bytes.data(), bytes.size(), prefer_rgba);
}

// Normalise a decoded [H, W, C] uint8 image to exactly 3 channels (RGB).
//
// decode_image_bytes(prefer_rgba=false) passes desired=0 to stb, so C is
// whatever the FILE has: 1 for greyscale, 2 for grey+alpha, 3 RGB, 4 RGBA. Every
// consumer that then reads H*W*3 bytes must normalise first — one that only
// handled `C > 3` read two MiB past a one MiB allocation for a 1024² greyscale
// upload, and several that handled 1 and 4 still missed 2. Non-RGB uploads
// demonstrably reach this daemon: anima_pipeline documents a production incident
// caused by a 2-channel LA PNG.
//
//   1 (grey)      -> broadcast to RGB
//   2 (grey+alpha)-> drop alpha, broadcast to RGB
//   3 (RGB)       -> unchanged
//   4 (RGBA)      -> drop alpha
//
// Always returns a CONTIGUOUS tensor, so data_ptr + H*W*3 is in bounds.
inline torch::Tensor to_rgb_hwc(torch::Tensor hwc) {
    if (hwc.dim() != 3) return hwc;                 // caller validates the rank
    const auto c = hwc.size(2);
    if (c == 3) return hwc.contiguous();
    if (c > 3)  return hwc.slice(2, 0, 3).contiguous();
    // 1 or 2 channels: keep the luminance plane and broadcast it.
    return hwc.slice(2, 0, 1)
              .expand({hwc.size(0), hwc.size(1), 3})
              .contiguous();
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

std::size_t plan_lanczos_resize_u8(int height, int width, int channels, int new_h, int new_w);
torch::Tensor lanczos_resize_u8(const torch::Tensor& src, int new_h, int new_w,
                                const ImageStorageAllocator& allocate, std::size_t scratch_bytes);

}  // namespace foxburrow
