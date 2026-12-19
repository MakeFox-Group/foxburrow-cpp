#include "foxburrow/image_io.hpp"
#include "foxburrow/weights.hpp"
#include "foxburrow/failure.hpp"
#include <unordered_map>
#include <exception>
#include <limits>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace {
struct CodecAllocationScope {
    foxburrow::ImageStorageAllocator allocate;
    std::unordered_map<void*, std::shared_ptr<foxburrow::HostWeightSlab>> live;
    std::exception_ptr failure;
    std::size_t bytes = 0, limit = 0;
};
thread_local CodecAllocationScope* codec_allocations = nullptr;
// Set when an unfunded decode's own allocation (the plain heap) came back empty: the host's failure, read by
// throw_decode_failure. (stb's "out of memory" words cannot say it: stb uses them for a picture's own overflow
// too, and keeps them in a global shared by every thread.)
thread_local bool unfunded_allocation_failed = false;
void* codec_malloc(std::size_t bytes) noexcept {
    if (!codec_allocations) {
        void* pointer = std::malloc(bytes);
        if (pointer == nullptr && bytes != 0) unfunded_allocation_failed = true;
        return pointer;
    }
    auto& scope = *codec_allocations;
    try {
        const auto aligned = foxburrow::HostWeightSlab::aligned_bytes(bytes);
        if (aligned > scope.limit - scope.bytes)
            throw std::logic_error("image decoder exceeded its native allocation plan");
        auto claim = scope.allocate(aligned);
        if (!claim) throw std::logic_error("image decoder received an unfunded allocation claim");
        auto slab = foxburrow::HostWeightSlab::make(aligned, std::move(claim));
        if (!slab) throw std::bad_alloc();
        void* pointer = slab->data();
        scope.live.emplace(pointer, std::move(slab));
        scope.bytes += aligned;
        return pointer;
    } catch (...) { if (!scope.failure) scope.failure = std::current_exception(); return nullptr; }
}
void codec_free(void* pointer) noexcept {
    if (!pointer) return;
    if (!codec_allocations) { std::free(pointer); return; }
    auto& scope = *codec_allocations;
    const auto found = scope.live.find(pointer);
    if (found == scope.live.end()) std::terminate();
    scope.bytes -= found->second->capacity();
    scope.live.erase(found);
}
void* codec_realloc(void* pointer, std::size_t old_bytes, std::size_t bytes) noexcept {
    if (!codec_allocations) {
        void* result = std::realloc(pointer, bytes);
        if (result == nullptr && bytes != 0) unfunded_allocation_failed = true;
        return result;
    }
    void* result = codec_malloc(bytes);
    if (result) { if (pointer) std::memcpy(result, pointer, std::min(old_bytes, bytes)); codec_free(pointer); }
    return result;
}
}

#define STBI_MALLOC(bytes) codec_malloc(bytes)
#define STBI_FREE(pointer) codec_free(pointer)
#define STBI_REALLOC_SIZED(pointer,old_bytes,bytes) codec_realloc(pointer,old_bytes,bytes)

#define STB_IMAGE_IMPLEMENTATION
#define STBI_FAILURE_USERMSG
#include "stb_image.h"

namespace {
// A decode stb could not finish: the picture's own fault, unless `host` (the heap refused an unfunded decode's
// allocation: unfunded_allocation_failed, consumed by the caller), which is the host's. (A funded decode's
// allocator failure is rethrown from its scope before this is reached; it passes false.)
[[noreturn]] void throw_decode_failure(const char* what, bool host) {
    const char* reason = stbi_failure_reason();
    const std::string text = std::string(what) + (reason != nullptr ? reason : "unknown");
    if (host) throw foxburrow::JobFailure(foxburrow::ErrorReason::HostFull, text);
    throw foxburrow::RequestInvalid(text);
}
thread_local std::size_t* resize_allocation_query = nullptr;
void* resize_malloc(std::size_t bytes) noexcept {
    if (resize_allocation_query) { *resize_allocation_query = bytes; return nullptr; }
    return codec_malloc(bytes);
}
}
#define STBIR_MALLOC(bytes,user_data) resize_malloc(bytes)
#define STBIR_FREE(pointer,user_data) codec_free(pointer)
#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "stb_image_resize2.h"

#include <atomic>
#include <array>
#include <climits>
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
    if (!data || len == 0 || len > static_cast<std::size_t>(INT_MAX))
        throw std::invalid_argument("image_io: invalid encoded image length");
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
            throw foxburrow::RequestInvalid(
                "image_io: input " + std::to_string(pw) + "x" + std::to_string(ph) +
                " exceeds max_input_edge " + std::to_string(lim));
        }
    }

    unfunded_allocation_failed = false;
    unsigned char* raw = stbi_load_from_memory(
        data, static_cast<int>(len), &W, &H, &C_in, desired);
    if (!raw) {
        throw_decode_failure("image_io: stbi_load failed: ", std::exchange(unfunded_allocation_failed, false));
    }
    // Adopt native pixels directly; shared ownership also covers exceptions
    // while constructing the tensor's storage object.
    std::shared_ptr<unsigned char> pixels(raw, [](void* pointer) { std::free(pointer); });
    const int C_out = (desired > 0) ? desired : C_in;
    auto t = torch::from_blob(raw, {H, W, C_out},
        [pixels = std::move(pixels)](void*) {}, torch::TensorOptions().dtype(torch::kByte));
    return t;
}

#include "image_codec_plan.inc"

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

std::size_t plan_lanczos_resize_u8(int height, int width, int channels, int new_h, int new_w) {
    if (height <= 0 || width <= 0 || new_h <= 0 || new_w <= 0 ||
        (channels != 1 && channels != 3 && channels != 4))
        throw std::invalid_argument("invalid Lanczos geometry");
    if (height == new_h && width == new_w) return 0;
    STBIR_RESIZE r;
    stbir_resize_init(&r, nullptr, width, height, 0, nullptr, new_w, new_h, 0,
        channels == 1 ? STBIR_1CHANNEL : channels == 3 ? STBIR_RGB : STBIR_RGBA, STBIR_TYPE_UINT8);
    stbir_set_edgemodes(&r, STBIR_EDGE_ZERO, STBIR_EDGE_ZERO);
    stbir_set_filter_callbacks(&r, lanczos3_kernel, lanczos3_support, lanczos3_kernel, lanczos3_support);
    std::size_t bytes = 0;
    if (resize_allocation_query) throw std::logic_error("nested resize allocation query");
    resize_allocation_query = &bytes;
    const auto built = stbir_build_samplers(&r);
    resize_allocation_query = nullptr;
    if (built || !bytes || r.samplers) throw std::logic_error("resize sampler query did not stop at allocation");
    return HostWeightSlab::aligned_bytes(bytes);
}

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
    auto dst   = torch::empty({new_h, new_w, C}, src.options());
    if (src.is_meta()) return dst;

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

    unfunded_allocation_failed = false;
    if (!stbir_resize_extended(&r)) {
        // (its arguments were checked above, and its sizes are bounded by the engine's edge limits, far below
        // what its int arithmetic refuses: what it can still fail on is its own allocation, the host's)
        if (std::exchange(unfunded_allocation_failed, false))
            throw foxburrow::JobFailure(foxburrow::ErrorReason::HostFull, "image resize: out of host memory");
        throw std::logic_error("stbir_resize_extended failed with its arguments checked and its memory given");
    }
    return dst;
}

torch::Tensor lanczos_resize_u8(const torch::Tensor& src, int new_h, int new_w,
                                const ImageStorageAllocator& allocate, std::size_t scratch_bytes) {
    if (src.is_meta()) return lanczos_resize_u8(src, new_h, new_w);
    if (!allocate || codec_allocations) throw std::logic_error("invalid funded resize scope");
    CodecAllocationScope scope{allocate, {}, {}, 0, scratch_bytes};
    struct Active { explicit Active(CodecAllocationScope& s) { codec_allocations = &s; } ~Active() { codec_allocations = nullptr; } } active(scope);
    try {
        auto output = lanczos_resize_u8(src, new_h, new_w);
        if (scope.failure) std::rethrow_exception(scope.failure);
        if (!scope.live.empty()) throw std::logic_error("resize retained native scratch");
        return output;
    } catch (...) {
        if (scope.failure) std::rethrow_exception(scope.failure);
        throw;
    }
}

}  // namespace foxburrow
