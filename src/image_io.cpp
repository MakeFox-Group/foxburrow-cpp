#include "foxburrow/image_io.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_FAILURE_USERMSG
#include "stb_image.h"

#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "stb_image_resize2.h"

#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace foxburrow {

// ---------- decode ----------

namespace {
// Fleet-wide input-edge ceiling, installed at startup from the widest enabled
// card's `max_input_edge`. 0 = unset (no INI) → no gate, matching how the
// output-edge ceiling behaves in that mode.
std::atomic<int> g_max_input_edge{0};
}  // namespace

void set_max_input_edge_limit(int edge) {
    g_max_input_edge.store(edge > 0 ? edge : 0, std::memory_order_relaxed);
}
int max_input_edge_limit() {
    return g_max_input_edge.load(std::memory_order_relaxed);
}

torch::Tensor decode_image_bytes(const std::uint8_t* data, std::size_t len,
                                 bool prefer_rgba)
{
    int W = 0, H = 0, C_in = 0;
    const int desired = prefer_rgba ? 4 : 0;   // 0 = use source channels

    // PROBE BEFORE DECODING. `max_input_edge` is documented, parsed from
    // [defaults] and every [GPU-<uuid>] section, has an eff_* resolver, and the
    // shipped example promises it is "the maximum image edge the daemon will
    // accept" — and nothing read it, exactly as nothing read max_output_edge
    // before it was wired. stb's own ceiling is 1<<24, and the request body cap
    // is 64 MiB, so a ~2 MB flat-colour 21000x21000 PNG decodes to a 1.32 GB
    // host tensor. stbi_info parses only the header, so the rejection costs
    // nothing and happens before any pixel buffer is allocated.
    if (const int lim = max_input_edge_limit(); lim > 0) {
        int pw = 0, ph = 0, pc = 0;
        if (stbi_info_from_memory(data, static_cast<int>(len), &pw, &ph, &pc)
            && (pw > lim || ph > lim)) {
            throw std::runtime_error(
                "image_io: input " + std::to_string(pw) + "x" + std::to_string(ph) +
                " exceeds max_input_edge " + std::to_string(lim));
        }
    }

    unsigned char* raw = stbi_load_from_memory(
        data, static_cast<int>(len), &W, &H, &C_in, desired);
    if (!raw) {
        throw std::runtime_error(std::string("image_io: stbi_load failed: ") +
                                 stbi_failure_reason());
    }
    // RAII the stb buffer so torch::empty (which can throw on CPU OOM) and
    // the memcpy can't leak the decoded H*W*C image on the exception path.
    std::unique_ptr<unsigned char, void(*)(void*)> pixels(raw, stbi_image_free);
    const int C_out = (desired > 0) ? desired : C_in;
    auto t = torch::empty({H, W, C_out}, torch::TensorOptions().dtype(torch::kByte));
    std::memcpy(t.data_ptr<std::uint8_t>(), pixels.get(),
                static_cast<std::size_t>(H) * W * C_out);
    return t;
}

// ---------- Lanczos-3 (PIL-compatible) resize ----------

namespace {

// PIL's lanczos_filter() in C (Resample.c L56-61). Returned in float because
// stb's callback API is float; we evaluate in double internally for the small
// extra precision near the kernel edges.
constexpr double kPi = 3.14159265358979323846;

inline double sinc_pi(double x) {
    if (x == 0.0) return 1.0;
    const double px = kPi * x;
    return std::sin(px) / px;
}

float lanczos3_kernel(float x, float /*scale*/, void* /*ud*/) {
    const double dx = static_cast<double>(x);
    // PIL's half-open interval [-3, 3): matters only at the exact ±3.0 sample,
    // which never appears in float arithmetic anyway, but mirror it for parity.
    if (dx >= -3.0 && dx < 3.0) {
        return static_cast<float>(sinc_pi(dx) * sinc_pi(dx / 3.0));
    }
    return 0.0f;
}

float lanczos3_support(float /*scale*/, void* /*ud*/) {
    return 3.0f;   // half-width in output-pixel units (stb scales by 1/s for downsamples)
}

}  // namespace

torch::Tensor lanczos_resize_u8(const torch::Tensor& src, int new_h, int new_w) {
    if (src.dim() != 3 || src.scalar_type() != torch::kUInt8) {
        throw std::invalid_argument("lanczos_resize_u8: expected uint8 [H, W, C]");
    }
    const int H = static_cast<int>(src.size(0));
    const int W = static_cast<int>(src.size(1));
    const int C = static_cast<int>(src.size(2));
    if (new_h <= 0 || new_w <= 0) {
        throw std::invalid_argument("lanczos_resize_u8: new_h/new_w must be > 0");
    }
    if (new_h == H && new_w == W) {
        return src.contiguous().clone();
    }

    stbir_pixel_layout layout;
    switch (C) {
        case 1: layout = STBIR_1CHANNEL; break;
        case 3: layout = STBIR_RGB;      break;
        case 4: layout = STBIR_RGBA;     break;   // straight alpha — matches PIL
        default:
            throw std::invalid_argument("lanczos_resize_u8: unsupported channel count");
    }

    auto src_c = src.contiguous();
    auto dst   = torch::empty({new_h, new_w, C},
                              torch::TensorOptions().dtype(torch::kByte));

    STBIR_RESIZE r;
    stbir_resize_init(
        &r,
        src_c.data_ptr<std::uint8_t>(), W, H, /*input_stride_bytes=*/0,
        dst.data_ptr<std::uint8_t>(),   new_w, new_h, /*output_stride_bytes=*/0,
        layout, STBIR_TYPE_UINT8);

    // Zero-edge + truncate-and-renormalize matches PIL's clamp-and-renormalize
    // (out-of-bounds taps drop out, surviving taps are rescaled to sum to 1).
    stbir_set_edgemodes(&r, STBIR_EDGE_ZERO, STBIR_EDGE_ZERO);

    // Replace the built-in CATMULLROM/MITCHELL defaults with our Lanczos-3
    // kernel (same callback for both axes — Lanczos is symmetric).
    stbir_set_filter_callbacks(
        &r,
        lanczos3_kernel, lanczos3_support,
        lanczos3_kernel, lanczos3_support);

    if (!stbir_resize_extended(&r)) {
        throw std::runtime_error("stbir_resize_extended failed");
    }
    return dst;
}

}  // namespace foxburrow
