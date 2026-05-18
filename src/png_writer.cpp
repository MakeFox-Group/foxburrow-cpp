#include "foxburrow/png_writer.hpp"

#include <png.h>

#include <cstring>
#include <stdexcept>

namespace foxburrow {

namespace {

struct WriteSink {
    std::vector<uint8_t>* out;
};

void png_write_to_vector(png_structp png_ptr, png_bytep data, png_size_t length) {
    auto* sink = static_cast<WriteSink*>(png_get_io_ptr(png_ptr));
    sink->out->insert(sink->out->end(), data, data + length);
}

void png_flush_noop(png_structp) {}

}  // namespace

std::vector<uint8_t> encode_png_rgb(int width, int height, std::span<const uint8_t> rgb) {
    if (static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3u != rgb.size()) {
        throw std::invalid_argument("encode_png_rgb: rgb size doesn't match width*height*3");
    }

    std::vector<uint8_t> out;
    out.reserve(static_cast<std::size_t>(width) * height * 3 / 2);  // rough upper bound

    png_structp png_ptr = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png_ptr) throw std::runtime_error("png_create_write_struct failed");

    png_infop info_ptr = png_create_info_struct(png_ptr);
    if (!info_ptr) {
        png_destroy_write_struct(&png_ptr, nullptr);
        throw std::runtime_error("png_create_info_struct failed");
    }

    if (setjmp(png_jmpbuf(png_ptr))) {
        png_destroy_write_struct(&png_ptr, &info_ptr);
        throw std::runtime_error("libpng encountered an error during encoding");
    }

    WriteSink sink{&out};
    png_set_write_fn(png_ptr, &sink, png_write_to_vector, png_flush_noop);

    png_set_IHDR(
        png_ptr, info_ptr,
        static_cast<png_uint_32>(width),
        static_cast<png_uint_32>(height),
        /*bit_depth=*/8,
        PNG_COLOR_TYPE_RGB,
        PNG_INTERLACE_NONE,
        PNG_COMPRESSION_TYPE_DEFAULT,
        PNG_FILTER_TYPE_DEFAULT);
    png_set_compression_level(png_ptr, 4);  // fast — we'll be sending these over the wire

    png_write_info(png_ptr, info_ptr);

    std::vector<png_bytep> row_pointers(height);
    const png_bytep base = const_cast<png_bytep>(rgb.data());
    const std::size_t row_bytes = static_cast<std::size_t>(width) * 3;
    for (int y = 0; y < height; ++y) {
        row_pointers[y] = base + (static_cast<std::size_t>(y) * row_bytes);
    }
    png_write_image(png_ptr, row_pointers.data());
    png_write_end(png_ptr, info_ptr);
    png_destroy_write_struct(&png_ptr, &info_ptr);
    return out;
}

std::vector<uint8_t> encode_png_rgba(int width, int height, std::span<const uint8_t> rgba) {
    if (static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4u != rgba.size()) {
        throw std::invalid_argument("encode_png_rgba: rgba size doesn't match width*height*4");
    }

    std::vector<uint8_t> out;
    out.reserve(static_cast<std::size_t>(width) * height * 4 / 2);

    png_structp png_ptr = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png_ptr) throw std::runtime_error("png_create_write_struct failed");

    png_infop info_ptr = png_create_info_struct(png_ptr);
    if (!info_ptr) {
        png_destroy_write_struct(&png_ptr, nullptr);
        throw std::runtime_error("png_create_info_struct failed");
    }

    if (setjmp(png_jmpbuf(png_ptr))) {
        png_destroy_write_struct(&png_ptr, &info_ptr);
        throw std::runtime_error("libpng encountered an error during encoding");
    }

    WriteSink sink{&out};
    png_set_write_fn(png_ptr, &sink, png_write_to_vector, png_flush_noop);

    png_set_IHDR(
        png_ptr, info_ptr,
        static_cast<png_uint_32>(width),
        static_cast<png_uint_32>(height),
        /*bit_depth=*/8,
        PNG_COLOR_TYPE_RGB_ALPHA,
        PNG_INTERLACE_NONE,
        PNG_COMPRESSION_TYPE_DEFAULT,
        PNG_FILTER_TYPE_DEFAULT);
    png_set_compression_level(png_ptr, 4);

    png_write_info(png_ptr, info_ptr);

    std::vector<png_bytep> row_pointers(height);
    const png_bytep base = const_cast<png_bytep>(rgba.data());
    const std::size_t row_bytes = static_cast<std::size_t>(width) * 4;
    for (int y = 0; y < height; ++y) {
        row_pointers[y] = base + (static_cast<std::size_t>(y) * row_bytes);
    }
    png_write_image(png_ptr, row_pointers.data());
    png_write_end(png_ptr, info_ptr);
    png_destroy_write_struct(&png_ptr, &info_ptr);
    return out;
}

}  // namespace foxburrow
