#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace foxburrow {

// Encode an RGB row-major buffer (uint8) into a PNG byte stream.
// `rgb` must have size width*height*3.
// Returns the PNG bytes ready to be written to a file or sent over HTTP.
std::vector<uint8_t> encode_png_rgb(int width, int height, std::span<const uint8_t> rgb);

// Encode an RGBA row-major buffer (uint8) into a PNG byte stream.
// `rgba` must have size width*height*4. Used by /bgremove (foreground + alpha).
std::vector<uint8_t> encode_png_rgba(int width, int height, std::span<const uint8_t> rgba);

}  // namespace foxburrow
