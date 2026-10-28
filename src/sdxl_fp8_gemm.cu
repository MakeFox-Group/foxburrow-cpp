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
};

template <int BM, int BN, int BK, int WM, int WN, int ST, int PR, int GR, int MB>
constexpr Variant make_variant(const char* name) {
    Launch geglu = nullptr;
    if constexpr (BN % (2 * sdxlk::kGegluGroup) == 0)
        geglu = &sdxlk::launch_fp8_gemm<BM, BN, BK, WM, WN, ST, sdxlk::kGeglu, PR, GR, MB>;
    return {name, &sdxlk::launch_fp8_gemm<BM, BN, BK, WM, WN, ST, sdxlk::kPlain, PR, GR, MB>,
            &sdxlk::launch_fp8_gemm<BM, BN, BK, WM, WN, ST, sdxlk::kResidual, PR, GR, MB>, geglu};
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

const Variant* find_variant(const std::string& name) {
    for (const auto& v : kVariants)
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

std::atomic<bool> g_enabled{false};
std::shared_mutex g_mutex;
std::map<Key, std::map<int, const Variant*>> g_table;   // (card, epi, N, K, bias) -> M -> variant

const std::string& card_identity(int device) {
    thread_local std::unordered_map<int, std::string> cache;
    if (const auto it = cache.find(device); it != cache.end()) return it->second;
    const auto* p = at::cuda::getDeviceProperties(static_cast<c10::DeviceIndex>(device));
    auto identity = std::string(p->name) + " sm" + std::to_string(p->major) + std::to_string(p->minor) + " x" +
                    std::to_string(p->multiProcessorCount);
    return cache.emplace(device, std::move(identity)).first->second;
}

// The table's choice for this shape: exact M, else the nearest M within a factor of two
// (log distance) for the same card, epilogue, N, K and bias; else none.
const Variant* lookup(const std::string& card, Epilogue epilogue, int m, int n, int k, bool bias) {
    std::shared_lock lock(g_mutex);
    const auto it = g_table.find(Key{card, static_cast<int>(epilogue), n, k, bias ? 1 : 0});
    if (it == g_table.end() || it->second.empty()) return nullptr;
    const auto& by_m = it->second;
    if (const auto exact = by_m.find(m); exact != by_m.end()) return exact->second;
    const Variant* best = nullptr;
    double distance = std::log(2.0) + 1e-9;
    for (const auto& [mm, v] : by_m) {
        const double d = std::fabs(std::log(static_cast<double>(mm) / m));
        if (d < distance) distance = d, best = v;
    }
    return best;
}

}  // namespace

void configure(bool handwritten, const std::filesystem::path& table) {
    std::map<Key, std::map<int, const Variant*>> loaded;
    std::size_t lines = 0, unknown = 0, malformed = 0;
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
            // fp8gemm <card> <epilogue> <M> <N> <K> <bias> <variant>
            if (f.size() != 8 || f[0] != "fp8gemm") continue;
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
            loaded[Key{f[1], epilogue, n, k, bias}][m] = v;
            ++lines;
        }
        if (unknown) spdlog::warn("[fp8-kernels] {} table lines name variants this build lacks", unknown);
        if (malformed) spdlog::warn("[fp8-kernels] {} table lines in {} are malformed and ignored", malformed,
                                    table.string());
    }
    {
        std::unique_lock lock(g_mutex);
        g_table = std::move(loaded);
    }
    g_enabled.store(handwritten, std::memory_order_relaxed);
    spdlog::info("[fp8-kernels] {} ({} table choices)", handwritten ? "hand-written" : "cuBLASLt", lines);
}

bool enabled() noexcept { return g_enabled.load(std::memory_order_relaxed); }

bool gemm(const at::Tensor& x_fp8, const at::Tensor& w_fp8, const at::Tensor& x_scale, const at::Tensor& w_scale,
          const at::Tensor& bias, const at::Tensor& residual, Epilogue epilogue, at::Tensor& out) {
    if (!x_fp8.is_cuda() || x_fp8.scalar_type() != at::kFloat8_e4m3fn || w_fp8.scalar_type() != at::kFloat8_e4m3fn)
        return false;
    if (out.scalar_type() != at::kHalf || !out.is_contiguous() || !x_fp8.is_contiguous() || !w_fp8.is_contiguous())
        return false;
    if (x_scale.scalar_type() != at::kFloat || w_scale.scalar_type() != at::kFloat || x_scale.numel() != 1 ||
        w_scale.numel() != 1)
        return false;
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
    if (epilogue == Epilogue::Geglu && (N % (2 * sdxlk::kGegluGroup) || out.numel() != M * (N / 2))) return false;
    if (epilogue != Epilogue::Geglu && out.numel() != M * N) return false;
    const bool has_bias = bias.defined() && bias.numel() > 0;
    if (has_bias && (bias.scalar_type() != at::kHalf || bias.numel() != N || !bias.is_contiguous())) return false;
    if (epilogue == Epilogue::Residual &&
        (!residual.defined() || residual.scalar_type() != at::kHalf || residual.numel() != M * N ||
         !residual.is_contiguous()))
        return false;

    const c10::cuda::CUDAGuard guard(x_fp8.device());
    const auto* variant = lookup(card_identity(x_fp8.get_device()), epilogue, static_cast<int>(M),
                                 static_cast<int>(N), static_cast<int>(K), has_bias);
    if (!variant && epilogue == Epilogue::Geglu) variant = find_variant(kDefaultGeglu);
    if (!variant) return false;
    const Launch launch = epilogue == Epilogue::Plain      ? variant->plain
                          : epilogue == Epilogue::Residual ? variant->residual
                                                           : variant->geglu;
    if (!launch) return false;
    const auto stream = at::cuda::getCurrentCUDAStream(x_fp8.get_device()).stream();
    const auto status = launch(
        reinterpret_cast<const uint8_t*>(x_fp8.const_data_ptr()), reinterpret_cast<const uint8_t*>(w_fp8.const_data_ptr()),
        reinterpret_cast<__half*>(out.mutable_data_ptr()),
        has_bias ? reinterpret_cast<const __half*>(bias.const_data_ptr()) : nullptr,
        epilogue == Epilogue::Residual ? reinterpret_cast<const __half*>(residual.const_data_ptr()) : nullptr,
        x_scale.const_data_ptr<float>(), w_scale.const_data_ptr<float>(), static_cast<int>(M), static_cast<int>(N),
        static_cast<int>(K), stream, nullptr, nullptr);
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("fp8 GEMM ") + variant->name + ": " + cudaGetErrorString(status));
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
