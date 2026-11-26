// Hand-written FP8 GEMMs for SDXL's UNet linears: the variant registry, the per-card table
// and the dispatch. The kernels are sdxl_fp8_gemm_kernels.cuh; tools/sdxl_kernels measures
// every variant on every census shape per card and writes the table this reads.
#include "foxburrow/sdxl_fp8_gemm.hpp"

#include "sdxl_fp8_gemm_kernels.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>

#include <atomic>
#include <cmath>
#include <fstream>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace foxburrow::sdxl_fp8 {
static_assert(kGegluGroup == sdxlk::kGegluGroup, "the layer's fallback and the epilogue read one interleave");
namespace {

using Launch = cudaError_t (*)(const uint8_t*, const uint8_t*, __half*, const __half*, const __half*, const float*,
                               const float*, int, int, int, cudaStream_t, uint8_t*, float*);

struct Variant {
    const char* name;
    Launch plain, residual, geglu;   // geglu is null where a tile cannot hold whole value/gate groups
    // The same tiles on s8 operands with per-row scales (launch_int8_gemm).
    Launch int8_plain, int8_residual, int8_geglu;
    // ... storing bf16 (the plain epilogue: the linears of the models that run bf16).
    Launch int8_plain_bf16;
};

template <int BM, int BN, int BK, int WM, int WN, int ST, int PR, int GR, int MB>
constexpr Variant make_variant(const char* name) {
    Launch geglu = nullptr, int8_geglu = nullptr;
    if constexpr (BN % (2 * sdxlk::kGegluGroup) == 0) {
        geglu = &sdxlk::launch_fp8_gemm<BM, BN, BK, WM, WN, ST, sdxlk::kGeglu, PR, GR, MB>;
        int8_geglu = &sdxlk::launch_int8_gemm<BM, BN, BK, WM, WN, ST, sdxlk::kGeglu, PR, GR, MB>;
    }
    return {name, &sdxlk::launch_fp8_gemm<BM, BN, BK, WM, WN, ST, sdxlk::kPlain, PR, GR, MB>,
            &sdxlk::launch_fp8_gemm<BM, BN, BK, WM, WN, ST, sdxlk::kResidual, PR, GR, MB>, geglu,
            &sdxlk::launch_int8_gemm<BM, BN, BK, WM, WN, ST, sdxlk::kPlain, PR, GR, MB>,
            &sdxlk::launch_int8_gemm<BM, BN, BK, WM, WN, ST, sdxlk::kResidual, PR, GR, MB>, int8_geglu,
            &sdxlk::launch_int8_gemm<BM, BN, BK, WM, WN, ST, sdxlk::kPlain, PR, GR, MB, 1>};
}

// The variants the 4070 SUPER censuses picked (tools/sdxl_kernels: the greedy cover of the
// plain GEMM census plus every GEGLU winner and the small cross-attention shapes' winners).
// A table naming a variant not listed here is a startup warning and that line is ignored.
#define FB_V(BM, BN, BK, WM, WN, ST, PR, GR, MB)                                                           \
    make_variant<BM, BN, BK, WM, WN, ST, PR, GR, MB>("t" #BM "x" #BN "_k" #BK "_w" #WM "x" #WN "_s" #ST \
                                                     "_p" #PR "_g" #GR "_b" #MB)
const Variant kVariants[] = {
    FB_V(256, 128, 64, 64, 64, 3, 2, 8, 1),
    FB_V(128, 128, 64, 64, 32, 3, 2, 8, 2),
    FB_V(128, 256, 64, 64, 64, 3, 2, 8, 1),
    FB_V(128, 128, 64, 64, 64, 3, 2, 8, 2),
    FB_V(128, 128, 128, 32, 64, 3, 4, 8, 1),
    FB_V(128, 256, 128, 64, 64, 2, 4, 8, 1),
    FB_V(256, 128, 128, 64, 64, 2, 4, 8, 1),
    FB_V(64, 128, 64, 32, 64, 3, 2, 8, 2),
    FB_V(64, 64, 128, 32, 32, 4, 4, 8, 1),
    FB_V(64, 128, 64, 32, 32, 4, 2, 8, 1),   // residual epilogue, 640-wide outputs
};
#undef FB_V
// The GEGLU projection has no cuBLAS fallback (its rows are interleaved): a shape the table
// lacks entirely runs this one, the census's most frequent GEGLU winner.
constexpr const char* kDefaultGeglu = "t128x128_k64_w64x64_s3_p2_g8_b2";
// An s8 call whose shape the table lacks (there is no cuBLASLt path behind it) -- also every M
// with no census M within nearest_m's factor of two among its own (card, epilogue, N, K,
// bias) lines: past twice that key's largest M, under half its smallest (about 400 for the
// keys with the smallest), or in a gap between its census Ms wider than 4x. It is the s8
// timings' winner at the largest shapes; below a key's census it is merely a working choice.
constexpr const char* kDefaultInt8 = "t128x128_k64_w64x64_s3_p2_g8_b2";

const Variant* find_variant(const std::string& name) {
    for (const auto& v : kVariants)
        if (name == v.name) return &v;
    return nullptr;
}

// The convolution variants (implicit GEMM, BK = 64: a K tile is 64 channels of one tap).
using ConvLaunch = cudaError_t (*)(const uint8_t*, const uint8_t*, __half*, const __half*, const __half*,
                                   const float*, const float*, int, const sdxlk::ConvGeom&, cudaStream_t);
struct ConvVariant {
    const char* name;
    ConvLaunch plain, residual;             // e4m3 operands
    ConvLaunch int8_plain, int8_residual;   // s8 operands (the same tiles, s32 accumulate)
};
template <int BM, int BN, int BK, int WM, int WN, int ST, int PR, int GR, int MB>
constexpr ConvVariant make_conv_variant(const char* name) {
    return {name, &sdxlk::launch_fp8_conv<BM, BN, BK, WM, WN, ST, sdxlk::kPlain, PR, GR, MB>,
            &sdxlk::launch_fp8_conv<BM, BN, BK, WM, WN, ST, sdxlk::kResidual, PR, GR, MB>,
            &sdxlk::launch_int8_conv<BM, BN, BK, WM, WN, ST, sdxlk::kPlain, PR, GR, MB>,
            &sdxlk::launch_int8_conv<BM, BN, BK, WM, WN, ST, sdxlk::kResidual, PR, GR, MB>};
}
// The variants the conv censuses picked (tools/sdxl_kernels/fp8_conv_bench over every
// ResBlock and resampling convolution at the 80 heaviest prod image sizes, 18 variants each).
// The first four: the 4070 SUPER's greedy cover (the per-shape best of all 18 is 0.8% under
// the first alone). The last three: the greedy cover's next over both cards once the 4070 Ti
// was measured -- its compiled best-of was 2.0% over all 18's, now 0.08% (the 4070 SUPER's
// 0.12% -> 0.05%).
#define FB_CV(BM, BN, BK, WM, WN, ST, PR, GR, MB)                                                               \
    make_conv_variant<BM, BN, BK, WM, WN, ST, PR, GR, MB>("t" #BM "x" #BN "_k" #BK "_w" #WM "x" #WN "_s" #ST \
                                                          "_p" #PR "_g" #GR "_b" #MB)
const ConvVariant kConvVariants[] = {
    FB_CV(128, 128, 64, 64, 64, 3, 2, 8, 2),
    FB_CV(128, 256, 64, 64, 64, 3, 2, 8, 1),
    FB_CV(128, 128, 64, 64, 32, 3, 2, 4, 2),
    FB_CV(64, 64, 64, 32, 32, 4, 2, 8, 3),
    FB_CV(256, 64, 64, 64, 32, 2, 2, 8, 2),
    FB_CV(128, 128, 64, 64, 32, 3, 2, 8, 2),
    FB_CV(128, 128, 64, 32, 64, 3, 2, 8, 2),
};
#undef FB_CV
// A convolution the table lacks entirely runs this one.
constexpr const char* kDefaultConv = "t128x128_k64_w64x64_s3_p2_g8_b2";

const ConvVariant* find_conv_variant(const std::string& name) {
    for (const auto& v : kConvVariants)
        if (name == v.name) return &v;
    return nullptr;
}

struct Key {
    std::string card;
    int epilogue, n, k, bias;
    bool operator<(const Key& o) const {
        return std::tie(card, epilogue, n, k, bias) < std::tie(o.card, o.epilogue, o.n, o.k, o.bias);
    }
};

struct ConvKey {
    std::string card;
    int epilogue, cout, cin, ks, stride, bias;
    int up = 0;   // the Upsample's convolution, over a nearest-upsampled grid (fp8convup lines)
    bool operator<(const ConvKey& o) const {
        return std::tie(card, epilogue, cout, cin, ks, stride, bias, up) <
               std::tie(o.card, o.epilogue, o.cout, o.cin, o.ks, o.stride, o.bias, o.up);
    }
};

std::atomic<bool> g_enabled{false};
std::shared_mutex g_mutex;
std::map<Key, std::map<int, const Variant*>> g_table;   // (card, epi, N, K, bias) -> M -> variant
std::map<Key, std::map<int, const Variant*>> g_s8_table;   // ... for the s8 linears (s8gemm lines)
std::map<ConvKey, std::map<int, const ConvVariant*>> g_conv_table;   // (card, epi, geometry) -> M -> variant

const std::string& card_identity(int device) {
    thread_local std::unordered_map<int, std::string> cache;
    if (const auto it = cache.find(device); it != cache.end()) return it->second;
    const auto* p = at::cuda::getDeviceProperties(static_cast<c10::DeviceIndex>(device));
    auto identity = std::string(p->name) + " sm" + std::to_string(p->major) + std::to_string(p->minor) + " x" +
                    std::to_string(p->multiProcessorCount);
    return cache.emplace(device, std::move(identity)).first->second;
}

// Exact M, else the nearest M within a factor of two (log distance); else none.
template <class V>
const V* nearest_m(const std::map<int, const V*>& by_m, int m) {
    if (const auto exact = by_m.find(m); exact != by_m.end()) return exact->second;
    const V* best = nullptr;
    double distance = std::log(2.0) + 1e-9;
    for (const auto& [mm, v] : by_m) {
        const double d = std::fabs(std::log(static_cast<double>(mm) / m));
        if (d < distance) distance = d, best = v;
    }
    return best;
}

// The table's choice for this shape: nearest_m among the same card, epilogue, N, K and bias.
// (int8: the s8 timings' table -- the e4m3 one's choices were timed on e4m3.)
const Variant* lookup(const std::string& card, Epilogue epilogue, int m, int n, int k, bool bias, bool int8) {
    std::shared_lock lock(g_mutex);
    const auto& table = int8 ? g_s8_table : g_table;
    const auto it = table.find(Key{card, static_cast<int>(epilogue), n, k, bias ? 1 : 0});
    if (it == table.end()) return nullptr;
    return nearest_m(it->second, m);
}

// A residual-epilogue call with no line of its own (a ResBlock's conv1 taking the time
// embedding) takes the same geometry's plain-epilogue choice: the main loop decides. An
// upsampled call with no fp8convup line within reach takes the same GEMM shape's ordinary
// choice (the same tiles over the same M, N, K; only the input's addressing differs).
const ConvVariant* lookup_conv(const ConvKey& key, int m) {
    std::shared_lock lock(g_mutex);
    const auto find = [&](ConvKey k) -> const ConvVariant* {
        auto it = g_conv_table.find(k);
        if (it == g_conv_table.end() && k.epilogue == 1) {
            k.epilogue = 0;
            it = g_conv_table.find(k);
        }
        return it == g_conv_table.end() ? nullptr : nearest_m(it->second, m);
    };
    if (const auto* v = find(key)) return v;
    if (!key.up) return nullptr;
    auto ordinary = key;
    ordinary.up = 0;
    return find(ordinary);
}

}  // namespace

void configure(bool handwritten, const std::filesystem::path& table) {
    std::map<Key, std::map<int, const Variant*>> loaded, loaded_s8;
    std::map<ConvKey, std::map<int, const ConvVariant*>> loaded_conv;
    std::size_t lines = 0, s8_lines = 0, conv_lines = 0, unknown = 0, malformed = 0;
    if (handwritten && !table.empty()) {
        std::ifstream in(table);
        if (!in) spdlog::warn("[fp8-kernels] table {} could not be read; every shape keeps cuBLASLt", table.string());
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            std::vector<std::string> f;
            std::stringstream ss(line);
            for (std::string cell; std::getline(ss, cell, '\t');) f.push_back(cell);
            // fp8conv <card> <epilogue> <M> <Cout> <Cin> <ks> <stride> <bias> <variant>, and
            // fp8convup (the same fields) for the Upsamples' convolutions.
            if (f.size() == 10 && (f[0] == "fp8conv" || f[0] == "fp8convup")) {
                const auto* v = find_conv_variant(f[9]);
                if (!v) {
                    ++unknown;
                    continue;
                }
                int field[7] = {};
                try {
                    for (int i = 0; i < 7; ++i) field[i] = std::stoi(f[2 + i]);
                } catch (const std::exception&) {
                    ++malformed;
                    continue;
                }
                const auto [epilogue, m, cout, cin, ks, stride, bias] = field;
                if (epilogue < 0 || epilogue > 1 || m <= 0 || cout <= 0 || cin <= 0 || ks <= 0 || stride <= 0 ||
                    (bias != 0 && bias != 1)) {
                    ++malformed;
                    continue;
                }
                loaded_conv[ConvKey{f[1], epilogue, cout, cin, ks, stride, bias, f[0] == "fp8convup" ? 1 : 0}][m] = v;
                ++conv_lines;
                continue;
            }
            // fp8gemm <card> <epilogue> <M> <N> <K> <bias> <variant>, and s8gemm (the same
            // fields) for the s8 linears.
            if (f.size() != 8 || (f[0] != "fp8gemm" && f[0] != "s8gemm")) continue;
            const bool s8 = f[0] == "s8gemm";
            const auto* v = find_variant(f[7]);
            if (!v) {
                ++unknown;
                continue;
            }
            int epilogue = 0, m = 0, n = 0, k = 0, bias = 0;
            try {
                epilogue = std::stoi(f[2]);
                m = std::stoi(f[3]);
                n = std::stoi(f[4]);
                k = std::stoi(f[5]);
                bias = std::stoi(f[6]);
            } catch (const std::exception&) {
                ++malformed;
                continue;
            }
            if (epilogue < 0 || epilogue > 2 || m <= 0 || n <= 0 || k <= 0 || (bias != 0 && bias != 1)) {
                ++malformed;
                continue;
            }
            (s8 ? loaded_s8 : loaded)[Key{f[1], epilogue, n, k, bias}][m] = v;
            ++(s8 ? s8_lines : lines);
        }
        if (unknown) spdlog::warn("[fp8-kernels] {} table lines name variants this build lacks", unknown);
        if (malformed) spdlog::warn("[fp8-kernels] {} table lines in {} are malformed and ignored", malformed,
                                    table.string());
    }
    {
        std::unique_lock lock(g_mutex);
        g_table = std::move(loaded);
        g_s8_table = std::move(loaded_s8);
        g_conv_table = std::move(loaded_conv);
    }
    g_enabled.store(handwritten, std::memory_order_relaxed);
    spdlog::info("[fp8-kernels] {} ({} GEMM, {} s8 GEMM and {} convolution table choices)",
                 handwritten ? "hand-written" : "cuBLASLt", lines, s8_lines, conv_lines);
}

bool enabled() noexcept { return g_enabled.load(std::memory_order_relaxed); }

bool gemm(const at::Tensor& x_fp8, const at::Tensor& w_fp8, const at::Tensor& x_scale, const at::Tensor& w_scale,
          const at::Tensor& bias, const at::Tensor& residual, Epilogue epilogue, at::Tensor& out,
          at::Tensor* geglu_amax) {
    // e4m3 operands with one scale each, or s8 operands (int8: kChar) with one scale per
    // activation row and one per weight row.
    const bool int8 = x_fp8.scalar_type() == at::kChar;
    if (!x_fp8.is_cuda() || (!int8 && x_fp8.scalar_type() != at::kFloat8_e4m3fn) ||
        w_fp8.scalar_type() != x_fp8.scalar_type())
        return false;
    // fp16 out; the s8 linears' plain epilogue also stores bf16 (the bias is then bf16 too).
    const bool bf16 = out.scalar_type() == at::kBFloat16;
    if (bf16 && (!int8 || epilogue != Epilogue::Plain)) return false;
    if ((!bf16 && out.scalar_type() != at::kHalf) || !out.is_contiguous() || !x_fp8.is_contiguous() ||
        !w_fp8.is_contiguous())
        return false;
    if (x_scale.scalar_type() != at::kFloat || w_scale.scalar_type() != at::kFloat || !x_scale.is_contiguous() ||
        !w_scale.is_contiguous())
        return false;
    if (!int8 && (x_scale.numel() != 1 || w_scale.numel() != 1)) return false;
    // Every operand on x's device, and 16-byte aligned for the kernels' cp.async and
    // vector loads and stores (the bias is read in half2 pairs).
    const auto device = x_fp8.device();
    const auto on_device = [&](const at::Tensor& t) { return !t.defined() || t.device() == device; };
    if (!on_device(w_fp8) || !on_device(x_scale) || !on_device(w_scale) || !on_device(bias) ||
        !on_device(residual) || !on_device(out))
        return false;
    const auto aligned = [](const at::Tensor& t, std::uintptr_t to) {
        return !t.defined() || t.numel() == 0 || reinterpret_cast<std::uintptr_t>(t.const_data_ptr()) % to == 0;
    };
    if (!aligned(x_fp8, 16) || !aligned(w_fp8, 16) || !aligned(out, 16) || !aligned(residual, 16) ||
        !aligned(bias, 4))
        return false;
    const auto* props = at::cuda::getDeviceProperties(x_fp8.get_device());
    if (props->major * 10 + props->minor < 89) return false;
    const int64_t K = x_fp8.size(-1), M = x_fp8.numel() / K, N = w_fp8.size(0);
    if (w_fp8.size(1) != K || K % 128 || N % 8 || M <= 0 || M > INT32_MAX || N > INT32_MAX) return false;
    if (int8 && (x_scale.numel() != M || w_scale.numel() != N)) return false;
    if (epilogue == Epilogue::Geglu && (N % (2 * sdxlk::kGegluGroup) || out.numel() != M * (N / 2))) return false;
    if (epilogue != Epilogue::Geglu && out.numel() != M * N) return false;
    const bool has_bias = bias.defined() && bias.numel() > 0;
    if (has_bias && (bias.scalar_type() != out.scalar_type() || bias.numel() != N || !bias.is_contiguous()))
        return false;
    if (epilogue == Epilogue::Residual &&
        (!residual.defined() || residual.scalar_type() != at::kHalf || residual.numel() != M * N ||
         !residual.is_contiguous()))
        return false;

    const c10::cuda::CUDAGuard guard(x_fp8.device());
    const auto* variant = lookup(card_identity(x_fp8.get_device()), epilogue, static_cast<int>(M),
                                 static_cast<int>(N), static_cast<int>(K), has_bias, int8);
    // s8 has no cuBLASLt path to fall back to: a shape its table lacks runs the default (the
    // s8 timings' winner on every large linear shape).
    if (!variant && int8) variant = find_variant(kDefaultInt8);
    if (!variant && epilogue == Epilogue::Geglu) variant = find_variant(kDefaultGeglu);
    if (!variant) return false;
    const Launch launch = bf16                             ? variant->int8_plain_bf16
                          : epilogue == Epilogue::Plain    ? (int8 ? variant->int8_plain : variant->plain)
                          : epilogue == Epilogue::Residual ? (int8 ? variant->int8_residual : variant->residual)
                                                           : (int8 ? variant->int8_geglu : variant->geglu);
    if (!launch) return false;
    const auto stream = at::cuda::getCurrentCUDAStream(x_fp8.get_device()).stream();
    // The GEGLU epilogue's |max| (float bits, atomicMax from zero) rides in the kernel's Ds.
    float* amax = nullptr;
    at::Tensor amax_tensor;   // (handed out only after a successful launch)
    if (geglu_amax && epilogue == Epilogue::Geglu) {
        amax_tensor = at::empty({1}, x_fp8.options().dtype(at::kFloat));
        amax = amax_tensor.data_ptr<float>();
        if (const auto e = cudaMemsetAsync(amax, 0, sizeof(float), stream); e != cudaSuccess)
            throw std::runtime_error(std::string("fp8 GEGLU amax: ") + cudaGetErrorString(e));
    }
    const auto status = launch(
        reinterpret_cast<const uint8_t*>(x_fp8.const_data_ptr()), reinterpret_cast<const uint8_t*>(w_fp8.const_data_ptr()),
        reinterpret_cast<__half*>(out.mutable_data_ptr()),
        has_bias ? reinterpret_cast<const __half*>(bias.const_data_ptr()) : nullptr,
        epilogue == Epilogue::Residual ? reinterpret_cast<const __half*>(residual.const_data_ptr()) : nullptr,
        x_scale.const_data_ptr<float>(), w_scale.const_data_ptr<float>(), static_cast<int>(M), static_cast<int>(N),
        static_cast<int>(K), stream, nullptr, amax);
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("fp8 GEMM ") + variant->name + ": " + cudaGetErrorString(status));
    if (amax) *geglu_amax = std::move(amax_tensor);
    return true;
}

bool conv(const at::Tensor& x_fp8, const at::Tensor& x_scale, const at::Tensor& w_fp8, const at::Tensor& w_scale,
          const at::Tensor& bias, const at::Tensor& residual, int64_t stride, int64_t pad, at::Tensor& out,
          int64_t upsample_h, int64_t upsample_w) {
    constexpr auto kChannelsLast = at::MemoryFormat::ChannelsLast;
    // e4m3 operands, or s8 operands (both the same).
    const bool int8 = x_fp8.scalar_type() == at::kChar;
    if (!x_fp8.is_cuda() || (!int8 && x_fp8.scalar_type() != at::kFloat8_e4m3fn) || x_fp8.dim() != 4 ||
        !x_fp8.is_contiguous(kChannelsLast))
        return false;
    if (w_fp8.scalar_type() != x_fp8.scalar_type() || w_fp8.dim() != 4 || !w_fp8.is_contiguous()) return false;
    const int64_t n = x_fp8.size(0), c = x_fp8.size(1), h = x_fp8.size(2), w = x_fp8.size(3);
    const int64_t cout = w_fp8.size(0), ks = w_fp8.size(1);
    if (w_fp8.size(2) != ks || w_fp8.size(3) != c || ks <= 0 || stride <= 0 || pad < 0) return false;
    // (Upsampled: the taps index the uh x uw grid.)
    const bool upsampled = upsample_h > 0 || upsample_w > 0;
    if (upsampled && (upsample_h <= 0 || upsample_w <= 0 || upsample_h > INT32_MAX || upsample_w > INT32_MAX))
        return false;
    const int64_t gh = upsampled ? upsample_h : h, gw = upsampled ? upsample_w : w;
    const int64_t oh = (gh + 2 * pad - ks) / stride + 1, ow = (gw + 2 * pad - ks) / stride + 1;
    if (n <= 0 || c % 64 || cout % 8 || oh <= 0 || ow <= 0) return false;
    if (x_scale.scalar_type() != at::kFloat || x_scale.numel() != 1 || w_scale.scalar_type() != at::kFloat ||
        w_scale.numel() != cout || !w_scale.is_contiguous())
        return false;
    const std::vector<int64_t> out_sizes{n, cout, oh, ow};
    if (out.scalar_type() != at::kHalf || out.sizes() != at::IntArrayRef(out_sizes) ||
        !out.is_contiguous(kChannelsLast))
        return false;
    const bool has_residual = residual.defined();
    // The residual: the output's shape, channels-last -- or [N, Cout] contiguous, one row
    // per sample broadcast over its pixels (rbcast).
    const bool broadcast = has_residual && residual.dim() == 2;
    if (has_residual && residual.scalar_type() != at::kHalf) return false;
    if (has_residual && !broadcast &&
        (residual.sizes() != at::IntArrayRef(out_sizes) || !residual.is_contiguous(kChannelsLast)))
        return false;
    if (broadcast && (residual.size(0) != n || residual.size(1) != cout || !residual.is_contiguous())) return false;
    const bool has_bias = bias.defined() && bias.numel() > 0;
    if (has_bias && (bias.scalar_type() != at::kHalf || bias.numel() != cout || !bias.is_contiguous())) return false;
    const auto device = x_fp8.device();
    const auto on_device = [&](const at::Tensor& t) { return !t.defined() || t.device() == device; };
    if (!on_device(x_scale) || !on_device(w_fp8) || !on_device(w_scale) || !on_device(bias) ||
        !on_device(residual) || !on_device(out))
        return false;
    const auto aligned = [](const at::Tensor& t, std::uintptr_t to) {
        return !t.defined() || t.numel() == 0 || reinterpret_cast<std::uintptr_t>(t.const_data_ptr()) % to == 0;
    };
    if (!aligned(x_fp8, 16) || !aligned(w_fp8, 16) || !aligned(out, 16) || !aligned(residual, 16) ||
        !aligned(bias, 4) || !aligned(w_scale, 4))
        return false;
    // (The kernel's row, column and K indices are int; its memory offsets are size_t.)
    const int64_t m = n * oh * ow;
    if (m > INT32_MAX || ks * ks * c > INT32_MAX || h > INT32_MAX || w > INT32_MAX || cout > INT32_MAX)
        return false;
    const auto* props = at::cuda::getDeviceProperties(x_fp8.get_device());
    if (props->major * 10 + props->minor < 89) return false;

    const c10::cuda::CUDAGuard guard(device);
    const ConvKey key{card_identity(x_fp8.get_device()), has_residual ? 1 : 0, static_cast<int>(cout),
                      static_cast<int>(c), static_cast<int>(ks), static_cast<int>(stride), has_bias ? 1 : 0,
                      upsampled ? 1 : 0};
    const auto* variant = lookup_conv(key, static_cast<int>(m));
    if (!variant) variant = find_conv_variant(kDefaultConv);
    if (!variant) return false;
    sdxlk::ConvGeom geom;
    geom.batch = static_cast<int>(n);
    geom.h = static_cast<int>(h);
    geom.w = static_cast<int>(w);
    geom.c = static_cast<int>(c);
    geom.oh = static_cast<int>(oh);
    geom.ow = static_cast<int>(ow);
    geom.ks = static_cast<int>(ks);
    geom.stride = static_cast<int>(stride);
    geom.pad = static_cast<int>(pad);
    geom.rbcast = broadcast ? 1 : 0;
    if (upsampled) {
        // PyTorch's nearest scale for a target size: input / output, as float.
        geom.uh = static_cast<int>(upsample_h);
        geom.uw = static_cast<int>(upsample_w);
        geom.sh = static_cast<float>(h) / static_cast<float>(upsample_h);
        geom.sw = static_cast<float>(w) / static_cast<float>(upsample_w);
    }
    // (s8 runs the e4m3 table's choice of tiles: the same kernel, the same memory traffic.)
    const auto launch = int8 ? (has_residual ? variant->int8_residual : variant->int8_plain)
                             : (has_residual ? variant->residual : variant->plain);
    const auto stream = at::cuda::getCurrentCUDAStream(x_fp8.get_device()).stream();
    const auto status = launch(
        reinterpret_cast<const uint8_t*>(x_fp8.const_data_ptr()), reinterpret_cast<const uint8_t*>(w_fp8.const_data_ptr()),
        reinterpret_cast<__half*>(out.mutable_data_ptr()),
        has_bias ? reinterpret_cast<const __half*>(bias.const_data_ptr()) : nullptr,
        has_residual ? reinterpret_cast<const __half*>(residual.const_data_ptr()) : nullptr,
        x_scale.const_data_ptr<float>(), w_scale.const_data_ptr<float>(), static_cast<int>(cout), geom, stream);
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("fp8 convolution ") + variant->name + ": " + cudaGetErrorString(status));
    return true;
}

at::Tensor interleave_geglu_rows(const at::Tensor& rows) {
    const int64_t total = rows.size(0), width = total / 2, group = sdxlk::kGegluGroup;
    TORCH_CHECK(total % 2 == 0 && width % group == 0, "GEGLU interleave needs 2W rows with W a multiple of ", group);
    // [value | gate] -> per group of 64: value rows then gate rows.
    auto shaped = rows.reshape({2, width / group, group, -1});   // [half, g, j, ...]
    return shaped.transpose(0, 1).contiguous().reshape(rows.sizes());
}

}  // namespace foxburrow::sdxl_fp8
