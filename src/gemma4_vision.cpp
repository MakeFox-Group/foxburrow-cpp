#include "foxburrow/gemma4_vision.hpp"

#include "foxburrow/gemma4_ops.hpp"
#include "foxburrow/image_io.hpp"
#include "foxburrow/safetensors.hpp"

#include <jpeglib.h>
#include <spdlog/spdlog.h>

#include <cmath>
#include <csetjmp>
#include <cstdlib>
#include <map>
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
};

void jpeg_error_exit(j_common_ptr cinfo) {
    auto* error = reinterpret_cast<JpegError*>(cinfo->err);
    (*cinfo->err->format_message)(cinfo, error->message);
    std::longjmp(error->jump, 1);
}

void jpeg_quiet(j_common_ptr) {}

// Decodes a JPEG to malloc'ed RGB bytes; only C objects live between setjmp
// and longjmp here. False with `message` set on failure.
bool decode_jpeg_rgb(const std::uint8_t* data, std::size_t len, unsigned char** out, int* width, int* height,
                     char* message, std::size_t message_size) {
    jpeg_decompress_struct cinfo{};
    JpegError error{};
    unsigned char* volatile pixels = nullptr;
    cinfo.err = jpeg_std_error(&error.manager);
    error.manager.error_exit = jpeg_error_exit;
    error.manager.output_message = jpeg_quiet;
    if (setjmp(error.jump)) {
        std::snprintf(message, message_size, "%s", error.message);
        jpeg_destroy_decompress(&cinfo);
        std::free(pixels);
        return false;
    }
    jpeg_create_decompress(&cinfo);
    jpeg_mem_src(&cinfo, data, static_cast<unsigned long>(len));
    jpeg_read_header(&cinfo, TRUE);
    if (cinfo.jpeg_color_space == JCS_CMYK || cinfo.jpeg_color_space == JCS_YCCK) {
        std::snprintf(message, message_size, "CMYK JPEG");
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
    *width = static_cast<int>(cinfo.output_width);
    *height = static_cast<int>(cinfo.output_height);
    jpeg_destroy_decompress(&cinfo);
    *out = pixels;
    return true;
}

}  // namespace

torch::Tensor decode_image_for_vision(const std::uint8_t* data, std::size_t len) {
    if (!data || len < 3) throw std::invalid_argument("empty image");
    const bool jpeg = data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF;
    if (!jpeg) {
        try {
            return to_rgb(decode_image_bytes(data, len, false)).contiguous();
        } catch (const std::invalid_argument&) {
            throw;
        } catch (const std::exception& e) {
            throw std::invalid_argument(std::string("cannot decode the image: ") + e.what());
        }
    }
    // The burrow's edge limit applies to JPEG as to every other decode.
    unsigned char* pixels = nullptr;
    int width = 0, height = 0;
    char message[JMSG_LENGTH_MAX] = {};
    if (!decode_jpeg_rgb(data, len, &pixels, &width, &height, message, sizeof message))
        throw std::invalid_argument(std::string("cannot decode the JPEG: ") + message);
    std::shared_ptr<unsigned char> owner(pixels, [](unsigned char* p) { std::free(p); });
    if (const int limit = max_input_edge_limit(); limit > 0 && (width > limit || height > limit))
        throw std::invalid_argument("image " + std::to_string(width) + "x" + std::to_string(height)
                                    + " exceeds max_input_edge " + std::to_string(limit));
    return torch::from_blob(pixels, {height, width, 3}, [owner](void*) {}, torch::TensorOptions().dtype(torch::kByte));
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
    return (h / kVisionPatch) * (w / kVisionPatch) / (kVisionPool * kVisionPool);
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
    in.patches_high = th / kVisionPatch;
    in.patches_wide = tw / kVisionPatch;
    in.patches = pixels.reshape({3, in.patches_high, kVisionPatch, in.patches_wide, kVisionPatch})
                     .permute({1, 3, 2, 4, 0})
                     .reshape({in.patches_high * in.patches_wide, 3 * kVisionPatch * kVisionPatch})
                     .contiguous();
    const auto ys = torch::arange(in.patches_high, torch::kInt64).unsqueeze(1).expand({in.patches_high, in.patches_wide});
    const auto xs = torch::arange(in.patches_wide, torch::kInt64).unsqueeze(0).expand({in.patches_high, in.patches_wide});
    in.positions = torch::stack({xs.reshape(-1), ys.reshape(-1)}, 1).contiguous();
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
    auto take = [&](const std::string& name, torch::IntArrayRef shape) {
        const auto it = t.find(name);
        if (it == t.end()) refuse("missing tensor " + name);
        if (it->second.sizes() != shape) refuse("unexpected shape of " + name);
        auto value = std::move(it->second);
        t.erase(it);
        return value;
    };
    VisionWeights w;
    const std::int64_t C = kVisionWidth, I = 4304, D = w.head_dim;
    w.patch_proj = take("patch_embedder.input_proj.weight", {C, 3 * kVisionPatch * kVisionPatch});
    w.position_table = take("patch_embedder.position_embedding_table", {2, 10240, C});
    w.std_bias = take("std_bias", {C});
    w.std_scale = take("std_scale", {C});
    for (int l = 0;; ++l) {
        const std::string p = "encoder.layers." + std::to_string(l) + ".";
        if (!t.contains(p + "input_layernorm.weight")) break;
        VisionLayer L;
        L.q = take(p + "self_attn.q_proj.linear.weight", {C, C});
        L.k = take(p + "self_attn.k_proj.linear.weight", {C, C});
        L.v = take(p + "self_attn.v_proj.linear.weight", {C, C});
        L.o = take(p + "self_attn.o_proj.linear.weight", {C, C});
        L.q_norm = take(p + "self_attn.q_norm.weight", {D});
        L.k_norm = take(p + "self_attn.k_norm.weight", {D});
        L.input_norm = take(p + "input_layernorm.weight", {C});
        L.post_attention_norm = take(p + "post_attention_layernorm.weight", {C});
        L.pre_ffw_norm = take(p + "pre_feedforward_layernorm.weight", {C});
        L.post_ffw_norm = take(p + "post_feedforward_layernorm.weight", {C});
        L.gate = take(p + "mlp.gate_proj.linear.weight", {I, C});
        L.up = take(p + "mlp.up_proj.linear.weight", {I, C});
        L.down = take(p + "mlp.down_proj.linear.weight", {C, I});
        w.layers.push_back(std::move(L));
    }
    if (w.layers.size() != 27) refuse("expected 27 encoder layers, found " + std::to_string(w.layers.size()));
    if (!t.empty()) refuse("unused tensor " + t.begin()->first);
    return w;
}

// ---- Encoder -------------------------------------------------------------------

torch::Tensor encode_image(const VisionWeights& w, const VisionInput& input, std::vector<torch::Tensor>* trace) {
    torch::NoGradGuard no_grad;
    const auto device = w.patch_proj.device();
    const auto P = input.patches.size(0);
    const auto C = kVisionWidth, NH = w.heads, D = w.head_dim;
    if (P != input.patches_high * input.patches_wide || input.patches_high % kVisionPool || input.patches_wide % kVisionPool)
        throw std::invalid_argument("gemma4 vision: patches do not form a grid of whole 3x3 blocks");

    // Patch embedding: Linear on 2 (p - 0.5), plus the x and y position rows.
    const auto pixels = (input.patches.to(device) - 0.5f) * 2.0f;
    auto x = torch::matmul(pixels.to(torch::kBFloat16), w.patch_proj.t());
    const auto pos = input.positions.to(device);
    x = x + (w.position_table[0].index_select(0, pos.select(1, 0)) + w.position_table[1].index_select(0, pos.select(1, 1)));

    // 2D axial RoPE: the head's first 36 dimensions turn with x, the last 36
    // with y, each by the same 18 frequencies, rotate_half within its 36.
    const auto half = D / 2;
    const auto inv_freq = 1.0f / torch::pow(static_cast<float>(w.rope_theta),
                                            torch::arange(0, half, 2, torch::TensorOptions().dtype(torch::kFloat32)) / static_cast<float>(half));
    const auto angles = pos.to(torch::kFloat32).cpu().unsqueeze(2) * inv_freq.view({1, 1, -1});   // [P, 2, 18]
    const auto ax = angles.select(1, 0), ay = angles.select(1, 1);
    const auto rope_cos = torch::cat({ax.cos(), ax.cos(), ay.cos(), ay.cos()}, 1).to(device).unsqueeze(1);   // [P, 1, 72]
    const auto rope_sin = torch::cat({ax.sin(), ax.sin(), ay.sin(), ay.sin()}, 1).to(device).unsqueeze(1);
    auto rope = [&](const torch::Tensor& t) {
        const auto f = t.to(torch::kFloat32);
        const auto parts = f.split(half, -1);
        std::vector<torch::Tensor> rotated;
        for (const auto& part : parts) {
            const auto pair = part.split(half / 2, -1);
            rotated.push_back(torch::cat({-pair[1], pair[0]}, -1));
        }
        return (f * rope_cos + torch::cat(rotated, -1) * rope_sin).to(t.scalar_type());
    };

    const double eps = w.rms_eps;
    for (const auto& L : w.layers) {
        auto h = ops::rms_norm(x, L.input_norm, eps);
        auto q = rope(ops::rms_norm(torch::matmul(h, L.q.t()).view({P, NH, D}), L.q_norm, eps));
        auto k = rope(ops::rms_norm(torch::matmul(h, L.k.t()).view({P, NH, D}), L.k_norm, eps));
        auto v = ops::rms_norm(torch::matmul(h, L.v.t()).view({P, NH, D}), torch::Tensor(), eps);
        // Bidirectional over the image's patches, scale 1 (q and k are normed).
        auto attn = at::scaled_dot_product_attention(q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0),
                                                     v.transpose(0, 1).unsqueeze(0), std::nullopt, 0.0, false, 1.0);
        attn = attn.squeeze(0).transpose(0, 1).reshape({P, NH * D});
        x = x + ops::rms_norm(torch::matmul(attn, L.o.t()), L.post_attention_norm, eps);
        h = ops::rms_norm(x, L.pre_ffw_norm, eps);
        const auto act = torch::gelu(torch::matmul(h, L.gate.t()), "tanh") * torch::matmul(h, L.up.t());
        x = x + ops::rms_norm(torch::matmul(act, L.down.t()), L.post_ffw_norm, eps);
        if (trace) trace->push_back(x);
    }

    // Pooler: each 3x3 block of patches averaged in fp32 and returned in the
    // working dtype, then scaled by sqrt(1152) and standardised in fp32, then
    // cast to bf16 (Gemma4VisionPooler, Gemma4VisionModel.forward).
    const auto ph = input.patches_high, pw = input.patches_wide;
    auto pooled = x.view({ph / kVisionPool, kVisionPool, pw / kVisionPool, kVisionPool, C})
                      .to(torch::kFloat32).sum({1, 3}) / static_cast<float>(kVisionPool * kVisionPool);
    pooled = pooled.reshape({-1, C}).to(x.scalar_type()).to(torch::kFloat32) * static_cast<float>(std::sqrt(static_cast<double>(C)));
    pooled = (pooled - w.std_bias.to(torch::kFloat32)) * w.std_scale.to(torch::kFloat32);
    return pooled.to(torch::kBFloat16).contiguous();
}

}  // namespace foxburrow::gemma4
