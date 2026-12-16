#include "foxburrow/gemma4_vision.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/rope_ops.hpp"

#include "foxburrow/attention_plan.hpp"
#include "foxburrow/gemma4_ops.hpp"
#include "foxburrow/image_io.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/stage_resource_plan.hpp"

#include <jpeglib.h>
#include <jerror.h>   // after jpeglib.h: the message codes (JWRN_JPEG_EOF)
#include <stb_image.h>   // declarations only (image_io.cpp holds the implementation)
#include <climits>
#include <nlohmann/json.hpp>
#include <openssl/evp.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <csetjmp>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>

namespace foxburrow::gemma4 {

namespace {

[[noreturn]] void refuse(const std::string& what) { throw std::runtime_error("gemma4 vision: " + what); }

// libjpeg reports fatal errors through error_exit, which must not return:
// it jumps back to the decode call with the message.
struct JpegError {
    jpeg_error_mgr manager;
    std::jmp_buf jump;
    char message[JMSG_LENGTH_MAX];
    bool truncated;   // libjpeg met the end of the data before the image's end
};

void jpeg_error_exit(j_common_ptr cinfo) {
    auto* error = reinterpret_cast<JpegError*>(cinfo->err);
    (*cinfo->err->format_message)(cinfo, error->message);
    std::longjmp(error->jump, 1);
}

// Warnings are silent, except that a truncated file is noted: libjpeg fills
// the missing rows with grey and goes on, where PIL refuses the image.
void jpeg_emit(j_common_ptr cinfo, int level) {
    if (level < 0 && cinfo->err->msg_code == JWRN_JPEG_EOF) reinterpret_cast<JpegError*>(cinfo->err)->truncated = true;
}

// The Orientation tag (1-8; 1 when absent or unreadable) of an EXIF block,
// `t` pointing at its TIFF header. vLLM turns every image upright with it
// (ImageOps.exif_transpose) before encoding.
int tiff_orientation(const std::uint8_t* t, std::size_t n) {
    if (n < 8) return 1;
    const bool little = t[0] == 'I' && t[1] == 'I';
    if (!little && !(t[0] == 'M' && t[1] == 'M')) return 1;
    auto u16 = [&](std::size_t at) -> std::uint32_t {
        return little ? static_cast<std::uint32_t>(t[at] | (t[at + 1] << 8))
                      : static_cast<std::uint32_t>((t[at] << 8) | t[at + 1]);
    };
    auto u32 = [&](std::size_t at) -> std::uint32_t {
        return little ? static_cast<std::uint32_t>(t[at]) | (static_cast<std::uint32_t>(t[at + 1]) << 8)
                            | (static_cast<std::uint32_t>(t[at + 2]) << 16) | (static_cast<std::uint32_t>(t[at + 3]) << 24)
                      : (static_cast<std::uint32_t>(t[at]) << 24) | (static_cast<std::uint32_t>(t[at + 1]) << 16)
                            | (static_cast<std::uint32_t>(t[at + 2]) << 8) | static_cast<std::uint32_t>(t[at + 3]);
    };
    const std::size_t ifd = u32(4);
    if (ifd + 2 > n) return 1;
    const std::size_t entries = u16(ifd);
    for (std::size_t e = 0; e < entries; ++e) {
        const std::size_t at = ifd + 2 + e * 12;
        if (at + 12 > n) return 1;
        if (u16(at) == 0x0112) {   // Orientation, a SHORT
            const auto value = static_cast<int>(u16(at + 8));
            return value >= 1 && value <= 8 ? value : 1;
        }
    }
    return 1;
}

// From a JPEG's APP1 "Exif" marker, which jpeg_save_markers kept.
int exif_orientation(const jpeg_decompress_struct& cinfo) {
    for (auto* m = cinfo.marker_list; m; m = m->next) {
        if (m->marker != JPEG_APP0 + 1 || m->data_length < 14 || std::memcmp(m->data, "Exif\0\0", 6) != 0) continue;
        return tiff_orientation(m->data + 6, m->data_length - 6);
    }
    return 1;
}

// From a PNG's eXIf chunk (its data is the TIFF block itself); 1 for any
// other file.
int png_orientation(const std::uint8_t* data, std::size_t len) {
    static constexpr std::uint8_t kSignature[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    if (len < 8 || std::memcmp(data, kSignature, 8) != 0) return 1;
    for (std::size_t at = 8; at + 12 <= len;) {
        const std::size_t length = (static_cast<std::size_t>(data[at]) << 24) | (static_cast<std::size_t>(data[at + 1]) << 16)
                                   | (static_cast<std::size_t>(data[at + 2]) << 8) | static_cast<std::size_t>(data[at + 3]);
        if (length > len - at - 12) return 1;
        if (std::memcmp(data + at + 4, "eXIf", 4) == 0) return tiff_orientation(data + at + 8, length);
        if (std::memcmp(data + at + 4, "IEND", 4) == 0) return 1;
        at += 12 + length;
    }
    return 1;
}

// Decodes a JPEG to malloc'ed RGB bytes; only C objects live between setjmp
// and longjmp here. The size limit (`max_edge`, 0: none) is checked from the
// header, before anything is allocated. False with `message` set on failure.
bool decode_jpeg_rgb(const std::uint8_t* data, std::size_t len, int max_edge, unsigned char** out, int* width,
                     int* height, int* orientation, char* message, std::size_t message_size) {
    jpeg_decompress_struct cinfo{};
    JpegError error{};
    unsigned char* volatile pixels = nullptr;
    cinfo.err = jpeg_std_error(&error.manager);
    error.manager.error_exit = jpeg_error_exit;
    error.manager.emit_message = jpeg_emit;
    if (setjmp(error.jump)) {
        std::snprintf(message, message_size, "%s", error.message);
        jpeg_destroy_decompress(&cinfo);
        std::free(pixels);
        return false;
    }
    jpeg_create_decompress(&cinfo);
    jpeg_mem_src(&cinfo, data, static_cast<unsigned long>(len));
    jpeg_save_markers(&cinfo, JPEG_APP0 + 1, 0xFFFF);
    jpeg_read_header(&cinfo, TRUE);
    *orientation = exif_orientation(cinfo);
    if (max_edge > 0 && (cinfo.image_width > static_cast<JDIMENSION>(max_edge)
                         || cinfo.image_height > static_cast<JDIMENSION>(max_edge))) {
        std::snprintf(message, message_size, "%ux%u exceeds max_input_edge %d", cinfo.image_width, cinfo.image_height,
                      max_edge);
        jpeg_destroy_decompress(&cinfo);
        return false;
    }
    // CMYK and YCCK JPEGs are refused: PIL converts them with its own CMYK
    // arithmetic, which this decoder does not reproduce, and an encoding of
    // pixels PIL would not have made is worse than a clear refusal. Such files
    // are rare (print workflows); chat images are RGB.
    if (cinfo.jpeg_color_space == JCS_CMYK || cinfo.jpeg_color_space == JCS_YCCK) {
        std::snprintf(message, message_size, "CMYK JPEG is not supported");
        jpeg_destroy_decompress(&cinfo);
        return false;
    }
    // PIL's decode: RGB out (a grey JPEG replicated, as convert("RGB") does),
    // the accurate integer DCT, smooth chroma upsampling.
    cinfo.out_color_space = JCS_RGB;
    cinfo.dct_method = JDCT_ISLOW;
    cinfo.do_fancy_upsampling = TRUE;
    jpeg_start_decompress(&cinfo);
    const std::size_t row = static_cast<std::size_t>(cinfo.output_width) * 3;
    pixels = static_cast<unsigned char*>(std::malloc(row * cinfo.output_height));
    if (!pixels) {
        std::snprintf(message, message_size, "out of memory");
        jpeg_destroy_decompress(&cinfo);
        return false;
    }
    while (cinfo.output_scanline < cinfo.output_height) {
        JSAMPROW line = pixels + row * cinfo.output_scanline;
        jpeg_read_scanlines(&cinfo, &line, 1);
    }
    jpeg_finish_decompress(&cinfo);
    if (error.truncated) {
        std::snprintf(message, message_size, "the image file is truncated");
        jpeg_destroy_decompress(&cinfo);
        std::free(pixels);
        return false;
    }
    *width = static_cast<int>(cinfo.output_width);
    *height = static_cast<int>(cinfo.output_height);
    jpeg_destroy_decompress(&cinfo);
    *out = pixels;
    return true;
}

// A JPEG's size and EXIF orientation from its header alone (same setjmp
// discipline as above).
bool jpeg_header_size(const std::uint8_t* data, std::size_t len, int* width, int* height, int* orientation,
                      char* message, std::size_t message_size) {
    jpeg_decompress_struct cinfo{};
    JpegError error{};
    cinfo.err = jpeg_std_error(&error.manager);
    error.manager.error_exit = jpeg_error_exit;
    error.manager.emit_message = jpeg_emit;
    if (setjmp(error.jump)) {
        std::snprintf(message, message_size, "%s", error.message);
        jpeg_destroy_decompress(&cinfo);
        return false;
    }
    jpeg_create_decompress(&cinfo);
    jpeg_mem_src(&cinfo, data, static_cast<unsigned long>(len));
    jpeg_save_markers(&cinfo, JPEG_APP0 + 1, 0xFFFF);
    jpeg_read_header(&cinfo, TRUE);
    // Refused here as the decode refuses it, so a request is turned away
    // before anything is encoded.
    if (cinfo.jpeg_color_space == JCS_CMYK || cinfo.jpeg_color_space == JCS_YCCK) {
        std::snprintf(message, message_size, "CMYK JPEG is not supported");
        jpeg_destroy_decompress(&cinfo);
        return false;
    }
    *width = static_cast<int>(cinfo.image_width);
    *height = static_cast<int>(cinfo.image_height);
    *orientation = exif_orientation(cinfo);
    jpeg_destroy_decompress(&cinfo);
    return true;
}

// The image turned upright as PIL's ImageOps.exif_transpose does:
// 2 FLIP_LEFT_RIGHT, 3 ROTATE_180, 4 FLIP_TOP_BOTTOM, 5 TRANSPOSE,
// 6 ROTATE_270, 7 TRANSVERSE, 8 ROTATE_90. `hwc` is uint8 [H, W, C].
torch::Tensor apply_orientation(const torch::Tensor& hwc, int orientation) {
    switch (orientation) {
        case 2: return hwc.flip(1);
        case 3: return hwc.flip({0, 1});
        case 4: return hwc.flip(0);
        case 5: return hwc.permute({1, 0, 2});
        case 6: return hwc.permute({1, 0, 2}).flip(1);
        case 7: return hwc.permute({1, 0, 2}).flip({0, 1});
        case 8: return hwc.permute({1, 0, 2}).flip(0);
        default: return hwc;
    }
}

// Transparency composited onto white, as vLLM converts a transparent image
// to RGB (rgba_to_rgb: a paste through the alpha mask, PIL's integer blend
// DIV255(white * (255 - a) + pixel * a)). `hwc` has 2 or 4 channels.
torch::Tensor composite_on_white(const torch::Tensor& hwc) {
    const auto rgb = to_rgb(hwc.narrow(2, 0, hwc.size(2) - 1)).to(torch::kInt32);
    const auto alpha = hwc.narrow(2, hwc.size(2) - 1, 1).to(torch::kInt32);
    const auto blended = (rgb * alpha + 255 * (255 - alpha)) + 128;
    return ((blended.bitwise_right_shift(8) + blended).bitwise_right_shift(8)).to(torch::kByte).contiguous();
}

}  // namespace

std::pair<std::int64_t, std::int64_t> image_size_for_vision(const std::uint8_t* data, std::size_t len) {
    if (!data || len < 3) throw std::invalid_argument("empty image");
    int width = 0, height = 0;
    if (data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF) {
        char message[JMSG_LENGTH_MAX] = {};
        int orientation = 1;
        if (!jpeg_header_size(data, len, &width, &height, &orientation, message, sizeof message))
            throw std::invalid_argument(std::string("cannot read the JPEG: ") + message);
        if (orientation >= 5) {
            // (the edge limit applies to the stored image, so it is checked first)
            if (const int limit = max_input_edge_limit(); limit > 0 && (width > limit || height > limit))
                throw std::invalid_argument("image " + std::to_string(width) + "x" + std::to_string(height)
                                            + " exceeds max_input_edge " + std::to_string(limit));
            return {width, height};   // turned upright, the sides swap
        }
    } else {
        int channels = 0;
        if (len > static_cast<std::size_t>(INT_MAX)
            || !stbi_info_from_memory(data, static_cast<int>(len), &width, &height, &channels))
            throw std::invalid_argument("cannot read the image's size (JPEG, PNG, GIF and BMP are accepted)");
    }
    if (const int limit = max_input_edge_limit(); limit > 0 && (width > limit || height > limit))
        throw std::invalid_argument("image " + std::to_string(width) + "x" + std::to_string(height)
                                    + " exceeds max_input_edge " + std::to_string(limit));
    if (png_orientation(data, len) >= 5) return {width, height};   // turned upright, the sides swap
    return {height, width};
}

torch::Tensor decode_image_for_vision(const std::uint8_t* data, std::size_t len) {
    if (!data || len < 3) throw std::invalid_argument("empty image");
    const bool jpeg = data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF;
    if (!jpeg) {
        torch::Tensor decoded;
        try {
            decoded = decode_image_bytes(data, len, false);
        } catch (const std::invalid_argument&) {
            throw;
        } catch (const std::exception& e) {
            throw std::invalid_argument(std::string("cannot decode the image: ") + e.what());
        }
        // A transparent image (alpha, or a PNG/GIF transparency key, which
        // the decoder gives as alpha) goes onto white, as vLLM does
        // (convert_image_mode: any transparency, RGBA or not).
        auto rgb = decoded.size(2) == 2 || decoded.size(2) == 4 ? composite_on_white(decoded) : to_rgb(decoded);
        const int orientation = png_orientation(data, len);
        return (orientation == 1 ? rgb : apply_orientation(rgb, orientation)).contiguous();
    }
    // The burrow's edge limit applies to JPEG as to every other decode,
    // checked from the header before any pixel is allocated.
    unsigned char* pixels = nullptr;
    int width = 0, height = 0, orientation = 1;
    char message[JMSG_LENGTH_MAX] = {};
    if (!decode_jpeg_rgb(data, len, max_input_edge_limit(), &pixels, &width, &height, &orientation, message, sizeof message))
        throw std::invalid_argument(std::string("cannot decode the JPEG: ") + message);
    std::shared_ptr<unsigned char> owner(pixels, [](unsigned char* p) { std::free(p); });
    const auto rgb = torch::from_blob(pixels, {height, width, 3}, [owner](void*) {}, torch::TensorOptions().dtype(torch::kByte));
    return orientation == 1 ? rgb : apply_orientation(rgb, orientation).contiguous();
}

// ---- Preprocessing (Gemma4ImageProcessor) ------------------------------------

std::pair<std::int64_t, std::int64_t> vision_resize(std::int64_t height, std::int64_t width, int max_soft_tokens) {
    if (height <= 0 || width <= 0) throw std::invalid_argument("image has no pixels");
    // get_aspect_ratio_preserving_size, in Python's double arithmetic.
    const std::int64_t max_patches = static_cast<std::int64_t>(max_soft_tokens) * kVisionPool * kVisionPool;
    const double target_px = static_cast<double>(max_patches * kVisionPatch * kVisionPatch);
    const double factor = std::sqrt(target_px / (static_cast<double>(height) * static_cast<double>(width)));
    const std::int64_t side = kVisionPool * kVisionPatch;
    std::int64_t h = static_cast<std::int64_t>(std::floor(factor * static_cast<double>(height) / static_cast<double>(side))) * side;
    std::int64_t w = static_cast<std::int64_t>(std::floor(factor * static_cast<double>(width) / static_cast<double>(side))) * side;
    if (h == 0 && w == 0) throw std::invalid_argument("image too small to encode");
    const std::int64_t max_side = (max_patches / (kVisionPool * kVisionPool)) * side;
    if (h == 0) {
        h = side;
        w = std::min(static_cast<std::int64_t>(std::floor(static_cast<double>(width) / static_cast<double>(height))) * side, max_side);
    } else if (w == 0) {
        w = side;
        h = std::min(static_cast<std::int64_t>(std::floor(static_cast<double>(height) / static_cast<double>(width))) * side, max_side);
    }
    if (static_cast<double>(h * w) > target_px)
        throw std::invalid_argument("image of " + std::to_string(height) + "x" + std::to_string(width) + " exceeds the patch budget");
    return {h, w};
}

std::int64_t vision_tokens(std::int64_t height, std::int64_t width, int max_soft_tokens) {
    const auto [h, w] = vision_resize(height, width, max_soft_tokens);
    const auto [rows, columns] = vision_patch_grid(h, w);
    return vision_grid_tokens(rows, columns);
}

torch::Tensor to_rgb(const torch::Tensor& hwc) {
    if (hwc.dim() != 3 || hwc.scalar_type() != torch::kByte) throw std::invalid_argument("expected uint8 [H, W, C]");
    switch (hwc.size(2)) {
        case 3: return hwc;
        case 4: return hwc.narrow(2, 0, 3);                                 // alpha dropped, as PIL does
        case 1: return hwc.expand({hwc.size(0), hwc.size(1), 3});
        case 2: return hwc.narrow(2, 0, 1).expand({hwc.size(0), hwc.size(1), 3});
        default: throw std::invalid_argument("unexpected channel count");
    }
}

VisionInput preprocess_image(const torch::Tensor& rgb, int max_soft_tokens) {
    if (rgb.dim() != 3 || rgb.size(2) != 3 || rgb.scalar_type() != torch::kByte || rgb.is_cuda())
        throw std::invalid_argument("expected a host uint8 [H, W, 3] image");
    if (max_soft_tokens != 70 && max_soft_tokens != 140 && max_soft_tokens != 280 && max_soft_tokens != 560
        && max_soft_tokens != 1120)
        throw std::invalid_argument("max_soft_tokens must be one of 70, 140, 280, 560, 1120");
    const auto H = rgb.size(0), W = rgb.size(1);
    const auto [th, tw] = vision_resize(H, W, max_soft_tokens);
    // [1, 3, H, W] over the HWC bytes (channels-last), the layout torchvision
    // hands its resize for a decoded image; uint8 in, uint8 out, as there.
    auto image = rgb.contiguous().permute({2, 0, 1}).unsqueeze(0);
    if (th != H || tw != W) {
        namespace F = torch::nn::functional;
        image = F::interpolate(image, F::InterpolateFuncOptions()
                                          .size(std::vector<std::int64_t>{th, tw})
                                          .mode(torch::kBicubic)
                                          .align_corners(false)
                                          .antialias(true));
    }
    // Rescale by 1/255 in float32; no normalisation.
    const auto pixels = image[0].to(torch::kFloat32) * static_cast<float>(1.0 / 255.0);
    VisionInput in;
    const auto [rows, columns] = vision_patch_grid(th, tw);
    in.patches_high = rows;
    in.patches_wide = columns;
    in.patches = pixels.reshape({3, rows, kVisionPatch, columns, kVisionPatch})
                     .permute({1, 3, 2, 4, 0})
                     .reshape({rows * columns, 3 * kVisionPatch * kVisionPatch})
                     .contiguous();
    const auto ys = torch::arange(rows, torch::kInt64).unsqueeze(1).expand({rows, columns});
    const auto xs = torch::arange(columns, torch::kInt64).unsqueeze(0).expand({rows, columns});
    in.positions = torch::stack({xs.reshape(-1), ys.reshape(-1)}, 1).contiguous();
    // Gemma4VisionRotaryEmbedding: inv_freq = 1 / 100^(2i/36), i in 0..17,
    // angles in fp32, laid out [x, x, y, y] by 18s.
    const auto half = kVisionHeadDim / 2;
    const auto inv_freq = 1.0f / torch::pow(static_cast<float>(kVisionRopeTheta),
                                            torch::arange(0, half, 2, torch::kFloat32) / static_cast<float>(half));
    const auto angles = in.positions.to(torch::kFloat32).unsqueeze(2) * inv_freq.view({1, 1, -1});   // [P, 2, 18]
    const auto ax = angles.select(1, 0), ay = angles.select(1, 1);
    in.rope_cos = torch::cat({ax.cos(), ax.cos(), ay.cos(), ay.cos()}, 1).unsqueeze(1).contiguous();
    in.rope_sin = torch::cat({ax.sin(), ax.sin(), ay.sin(), ay.sin()}, 1).unsqueeze(1).contiguous();
    return in;
}

// ---- Weights -----------------------------------------------------------------

std::size_t VisionWeights::device_bytes() const {
    auto n = [](const torch::Tensor& t) { return t.defined() ? t.nbytes() : std::size_t{0}; };
    std::size_t total = n(patch_proj) + n(position_table) + n(std_bias) + n(std_scale);
    for (const auto& L : layers)
        for (const auto* t : {&L.q, &L.k, &L.v, &L.o, &L.q_norm, &L.k_norm, &L.input_norm, &L.post_attention_norm,
                              &L.pre_ffw_norm, &L.post_ffw_norm, &L.gate, &L.up, &L.down})
            total += n(*t);
    return total;
}

const std::vector<std::pair<std::string, std::vector<std::int64_t>>>& vision_tensor_shapes() {
    static const auto table = [] {
        const std::int64_t C = kVisionWidth, I = kVisionIntermediate, D = kVisionHeadDim;
        std::vector<std::pair<std::string, std::vector<std::int64_t>>> t = {
            {"patch_embedder.input_proj.weight", {C, 3 * kVisionPatch * kVisionPatch}},
            {"patch_embedder.position_embedding_table", {2, kVisionPositions, C}},
            {"std_bias", {C}},
            {"std_scale", {C}},
        };
        for (int l = 0; l < kVisionLayers; ++l) {
            const std::string p = "encoder.layers." + std::to_string(l) + ".";
            for (const char* n : {"q", "k", "v", "o"}) t.push_back({p + "self_attn." + n + "_proj.linear.weight", {C, C}});
            t.push_back({p + "self_attn.q_norm.weight", {D}});
            t.push_back({p + "self_attn.k_norm.weight", {D}});
            for (const char* n : {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"})
                t.push_back({p + n + ".weight", {C}});
            t.push_back({p + "mlp.gate_proj.linear.weight", {I, C}});
            t.push_back({p + "mlp.up_proj.linear.weight", {I, C}});
            t.push_back({p + "mlp.down_proj.linear.weight", {C, I}});
        }
        return t;
    }();
    return table;
}

VisionWeights vision_weights(const std::function<torch::Tensor(const std::string&)>& get) {
    VisionWeights w;
    w.patch_proj = get("patch_embedder.input_proj.weight");
    w.position_table = get("patch_embedder.position_embedding_table");
    w.std_bias = get("std_bias");
    w.std_scale = get("std_scale");
    for (int l = 0; l < kVisionLayers; ++l) {
        const std::string p = "encoder.layers." + std::to_string(l) + ".";
        VisionLayer L;
        L.q = get(p + "self_attn.q_proj.linear.weight");
        L.k = get(p + "self_attn.k_proj.linear.weight");
        L.v = get(p + "self_attn.v_proj.linear.weight");
        L.o = get(p + "self_attn.o_proj.linear.weight");
        L.q_norm = get(p + "self_attn.q_norm.weight");
        L.k_norm = get(p + "self_attn.k_norm.weight");
        L.input_norm = get(p + "input_layernorm.weight");
        L.post_attention_norm = get(p + "post_attention_layernorm.weight");
        L.pre_ffw_norm = get(p + "pre_feedforward_layernorm.weight");
        L.post_ffw_norm = get(p + "post_feedforward_layernorm.weight");
        L.gate = get(p + "mlp.gate_proj.linear.weight");
        L.up = get(p + "mlp.up_proj.linear.weight");
        L.down = get(p + "mlp.down_proj.linear.weight");
        w.layers.push_back(std::move(L));
    }
    return w;
}

Gemma4VisionTowerImpl::Gemma4VisionTowerImpl() {
    // The checkpoint's dotted names as a module tree, so the burrow's host
    // master and device restore bind every tensor by name.
    std::map<std::string, std::shared_ptr<torch::nn::Module>> nodes;
    for (const auto& [name, shape] : vision_tensor_shapes()) {
        torch::nn::Module* parent = this;
        std::string path;
        std::size_t at = 0;
        for (auto dot = name.find('.'); dot != std::string::npos; at = dot + 1, dot = name.find('.', at)) {
            const auto part = name.substr(at, dot - at);
            path += (path.empty() ? "" : ".") + part;
            auto& node = nodes[path];
            if (!node) node = parent->register_module(part, std::make_shared<torch::nn::Module>());
            parent = node.get();
        }
        parent->register_parameter(name.substr(at), nn::construction_empty(shape, torch::kBFloat16), false);
    }
}

VisionWeights Gemma4VisionTowerImpl::weights() const {
    const auto params = named_parameters(true);
    return vision_weights([&](const std::string& name) { return params[name]; });
}

VisionWeights load_gemma4_vision(const std::vector<std::filesystem::path>& files, torch::Device device) {
    static const std::string kPrefix = "model.vision_tower.";
    std::map<std::string, torch::Tensor> t;
    for (const auto& path : files) {
        auto file = SafetensorsFile::open(path);
        for (const auto& key : file->keys()) {
            if (key.rfind(kPrefix, 0) != 0) continue;
            t.emplace(key.substr(kPrefix.size()), file->materialize(key).to(device, torch::kBFloat16));
        }
    }
    if (t.empty()) refuse("no vision tower tensors in the given files");
    for (const auto& [name, shape] : vision_tensor_shapes()) {
        const auto it = t.find(name);
        if (it == t.end()) refuse("missing tensor " + name);
        if (it->second.sizes() != torch::IntArrayRef(shape)) refuse("unexpected shape of " + name);
    }
    if (t.size() != vision_tensor_shapes().size()) refuse("unexpected extra vision tower tensors");
    return vision_weights([&](const std::string& name) { return t.at(name); });
}

std::string vision_encoder_identity(const std::function<torch::Tensor(const std::string&)>& get) {
    // Every tensor in name order: name, shape, bf16 bytes; then the
    // preprocessing the encodings depend on.
    auto names = vision_tensor_shapes();
    std::sort(names.begin(), names.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    const std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    if (!ctx || EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1) refuse("sha256 is unavailable");
    auto feed = [&](const void* data, std::size_t n) {
        if (EVP_DigestUpdate(ctx.get(), data, n) != 1) refuse("sha256 update failed");
    };
    for (const auto& [name, shape] : names) {
        const auto t = get(name).to(torch::kCPU, torch::kBFloat16).contiguous();
        if (t.sizes() != torch::IntArrayRef(shape)) refuse("unexpected shape of " + name);
        feed(name.data(), name.size() + 1);
        feed(shape.data(), shape.size() * sizeof(std::int64_t));
        feed(t.data_ptr(), t.nbytes());
    }
    // The preprocessing method, not the token budget: an encoding carries its
    // own token count and budget, and the projector accepts every budget.
    const std::string preprocessing = kVisionPreprocessing;
    feed(preprocessing.data(), preprocessing.size());
    unsigned char digest[EVP_MAX_MD_SIZE];
    unsigned int length = 0;
    if (EVP_DigestFinal_ex(ctx.get(), digest, &length) != 1 || length == 0) refuse("sha256 final failed");
    std::string hex;
    char b[3];
    for (unsigned int i = 0; i < length; ++i) {
        std::snprintf(b, sizeof b, "%02x", digest[i]);
        hex += b;
    }
    return hex;
}

// ---- Encoder -------------------------------------------------------------------

torch::Tensor encode_image(const VisionWeights& w, const VisionInput& input, std::vector<torch::Tensor>* trace,
                           bool planned) {
    torch::NoGradGuard no_grad;
    const auto device = w.patch_proj.device();
    const auto P = fb::dim(input.patches, 0);
    const auto C = kVisionWidth, NH = w.heads, D = w.head_dim;
    const auto& ph = input.patches_high;
    const auto& pw = input.patches_wide;
    // (the caller's invariant, as traced: no guard; a plan's sides keep their residue, PlanRequest::size)
    check_vision_grid(ph.traced_value(), pw.traced_value());
    if (P.traced_value() != ph.traced_value() * pw.traced_value())
        throw std::invalid_argument("gemma4 vision: patch count disagrees with its grid");

    // Patch embedding: Linear on 2 (p - 0.5), plus the x and y position rows.
    const auto pixels = (input.patches.to(device) - 0.5f) * 2.0f;
    auto x = torch::matmul(pixels.to(torch::kBFloat16), w.patch_proj.t());
    const auto pos = input.positions.to(device);
    // (Indexing, not index_select: the planning replay needs its meta kernel; aten::index has a shape rule for
    // one integer index on the first dimension, plan_rules.cpp.)
    x = x + (w.position_table[0].index({pos.select(1, 0)}) + w.position_table[1].index({pos.select(1, 1)}));

    // 2D axial RoPE, its tables made in preprocessing.
    const auto half = D / 2;
    const auto rope_cos = input.rope_cos.to(device), rope_sin = input.rope_sin.to(device);
    auto rope = [&](const torch::Tensor& t) {
        const auto f = t.to(torch::kFloat32);
        const auto parts = f.split(half, -1);
        std::vector<torch::Tensor> rotated;
        for (const auto& part : parts) rotated.push_back(rotate_half(part));
        // (each axis's half rotated on its own: 2D axial)
        const auto whole = torch::cat(rotated, -1);
        return apply_rotated_rope(f, whole, rope_cos, rope_sin).to(t.scalar_type());
    };

    const double eps = w.rms_eps;
    for (const auto& L : w.layers) {
        auto h = ops::rms_norm(x, L.input_norm, eps);
        auto q = rope(ops::rms_norm(fb::view(torch::matmul(h, L.q.t()), {P, NH, D}), L.q_norm, eps));
        auto k = rope(ops::rms_norm(fb::view(torch::matmul(h, L.k.t()), {P, NH, D}), L.k_norm, eps));
        auto v = ops::rms_norm(fb::view(torch::matmul(h, L.v.t()), {P, NH, D}), torch::Tensor(), eps);
        // Bidirectional over the image's patches, scale 1 (q and k are normed),
        // through the attention the stage's plan committed to.
        const auto qh = q.transpose(0, 1).unsqueeze(0), kh = k.transpose(0, 1).unsqueeze(0), vh = v.transpose(0, 1).unsqueeze(0);
        auto attn = planned ? managed_attention(qh, kh, vh, {}, 0.0, false, 1.0)
                            : at::scaled_dot_product_attention(qh, kh, vh, std::nullopt, 0.0, false, 1.0);
        attn = fb::reshape(attn.squeeze(0).transpose(0, 1), {P, NH * D});
        x = x + ops::rms_norm(torch::matmul(attn, L.o.t()), L.post_attention_norm, eps);
        h = ops::rms_norm(x, L.pre_ffw_norm, eps);
        const auto act = torch::gelu(torch::matmul(h, L.gate.t()), "tanh") * torch::matmul(h, L.up.t());
        x = x + ops::rms_norm(torch::matmul(act, L.down.t()), L.post_ffw_norm, eps);
        if (trace) trace->push_back(x);
    }

    // Pooler: each 3x3 block of patches averaged in fp32 and returned in the
    // working dtype, then scaled by sqrt(1152) and standardised in fp32, then
    // cast to bf16 (Gemma4VisionPooler, Gemma4VisionModel.forward).
    const auto pooled_high = plan::floordiv(ph, plan::Dim(kVisionPool));
    const auto pooled_wide = plan::floordiv(pw, plan::Dim(kVisionPool));
    auto pooled = fb::view(x, {pooled_high, kVisionPool, pooled_wide, kVisionPool, C})
                      .to(torch::kFloat32).sum({1, 3}) / static_cast<float>(kVisionPool * kVisionPool);
    pooled = fb::reshape(pooled, {pooled_high * pooled_wide, C}).to(x.scalar_type()).to(torch::kFloat32) * static_cast<float>(std::sqrt(static_cast<double>(C)));
    pooled = (pooled - w.std_bias.to(torch::kFloat32)) * w.std_scale.to(torch::kFloat32);
    return pooled.to(torch::kBFloat16).contiguous();
}

std::string vision_encoder_identity_of_checkpoint(const std::filesystem::path& dir) {
    static const std::string kPrefix = "model.vision_tower.";
    std::ifstream index_in(dir / "model.safetensors.index.json");
    if (!index_in) refuse("cannot read the safetensors index in " + dir.string());
    const auto index = nlohmann::json::parse(index_in).at("weight_map");
    std::set<std::string> shards;
    for (auto it = index.begin(); it != index.end(); ++it)
        if (it.key().rfind(kPrefix, 0) == 0) shards.insert(it.value().get<std::string>());
    if (shards.empty()) return {};   // a text-only checkpoint: no images served
    std::map<std::string, torch::Tensor> tensors;
    for (const auto& shard : shards) {
        auto file = SafetensorsFile::open(dir / shard);
        for (const auto& key : file->keys())
            if (key.rfind(kPrefix, 0) == 0) tensors.emplace(key.substr(kPrefix.size()), file->materialize(key).clone());
    }
    return vision_encoder_identity([&](const std::string& name) {
        const auto it = tensors.find(name);
        if (it == tensors.end()) refuse("the checkpoint has no vision tower tensor " + name);
        return it->second;
    });
}

plan::PlanDraft plan_vision_encode(StageResourcePlan& plan, const VisionWeights& meta, int cuda_index,
                        const plan::Dim& patches_high, const plan::Dim& patches_wide, std::size_t workspace_limit) {
    torch::NoGradGuard no_grad;
    const auto P = patches_high * patches_wide;
    const auto f32 = torch::TensorOptions().device(torch::kMeta).dtype(torch::kFloat32);
    MetaOperatorPlanningScope operators(cuda_index, plan, workspace_limit);
    MetaAllocationTraceScope trace(512, true);
    // The stage's inputs are on the card for the whole encode.
    VisionInput input;
    input.patches_high = patches_high;
    input.patches_wide = patches_wide;
    input.patches = fb::empty({P, 3 * kVisionPatch * kVisionPatch}, f32);
    input.positions = fb::empty({P, 2}, f32.dtype(torch::kInt64));
    input.rope_cos = fb::empty({P, 1, kVisionHeadDim}, f32);
    input.rope_sin = fb::empty({P, 1, kVisionHeadDim}, f32);
    const auto output = encode_image(meta, input);
    auto draft = fb::draft_of(plan);
    fb::finish_trace(draft, trace, {output});
    return draft;
}

std::int64_t VisionInput::tokens() const {
    return vision_grid_tokens(patches_high.traced_value(), patches_wide.traced_value());
}

void check_vision_grid(std::int64_t patches_high, std::int64_t patches_wide) {
    if (patches_high <= 0 || patches_wide <= 0 || patches_high % kVisionPool || patches_wide % kVisionPool)
        throw std::invalid_argument("gemma4 vision: patches do not form a grid of whole 3x3 blocks");
}

}  // namespace foxburrow::gemma4
