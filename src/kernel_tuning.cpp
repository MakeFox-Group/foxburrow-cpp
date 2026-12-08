#include "foxburrow/kernel_tuning.hpp"
#include "foxburrow/vmm_space.hpp"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/core/GradMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cudnn.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace foxburrow::kernel_tuning {
namespace {

std::atomic<bool> g_enabled{false};
std::atomic<bool> g_measure{false};
std::filesystem::path g_file;   // set once by configure(), before any GPU work
thread_local bool t_active = false;

// One measured choice. `aten` = ATen's own path measured fastest. Otherwise the
// cuBLASLt configuration, as the attributes that rebuild it (an algo struct is
// opaque and not promised to survive a library update; these are).
struct Config {
    bool aten = true;
    std::int32_t algo_id = 0;
    std::uint32_t tile = 0, stages = 0, reduction = 0, swizzle = 0, custom = 0;
    std::int32_t splitk = 1;
    std::uint16_t inner = 0, cluster = 0;
};

struct Key {
    int card = -1;   // index into g_cards
    c10::ScalarType dtype = c10::ScalarType::Half;
    std::int64_t m = 0, n = 0, k = 0;
    bool bias = false;
    bool operator==(const Key&) const = default;
};

struct KeyHash {
    std::size_t operator()(const Key& key) const noexcept {
        std::size_t h = std::hash<int>{}(key.card);
        const auto mix = [&h](std::size_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
        mix(static_cast<std::size_t>(key.dtype));
        mix(static_cast<std::size_t>(key.m));
        mix(static_cast<std::size_t>(key.n));
        mix(static_cast<std::size_t>(key.k));
        mix(key.bias ? 1 : 0);
        return h;
    }
};

std::shared_mutex g_mutex;   // guards g_cards, g_choices, g_measuring, g_convolutions
std::vector<std::string> g_cards;
std::unordered_map<Key, Config, KeyHash> g_choices;
std::unordered_set<Key, KeyHash> g_measuring;
// card identity + '\t' + convolution geometry -> (candidate count, chosen index)
std::unordered_map<std::string, std::pair<std::size_t, std::size_t>> g_convolutions;
std::mutex g_file_mutex;

std::string version_tag() { return std::to_string(cublasLtGetVersion()); }
std::string cudnn_version_tag() { return std::to_string(cudnnGetVersion()); }

int card_index_locked(const std::string& identity) {
    const auto it = std::find(g_cards.begin(), g_cards.end(), identity);
    if (it != g_cards.end()) return static_cast<int>(it - g_cards.begin());
    g_cards.push_back(identity);
    return static_cast<int>(g_cards.size() - 1);
}

// The card MODEL a device is: every card of one model shares its measurements.
int card_index(int device) {
    thread_local std::vector<int> cache;
    if (device >= 0 && static_cast<std::size_t>(device) < cache.size() && cache[device] >= 0) return cache[device];
    const auto* p = at::cuda::getDeviceProperties(static_cast<c10::DeviceIndex>(device));
    const std::string identity = std::string(p->name) + " sm" + std::to_string(p->major) +
                                 std::to_string(p->minor) + " x" + std::to_string(p->multiProcessorCount);
    int index;
    {
        std::unique_lock lock(g_mutex);
        index = card_index_locked(identity);
    }
    if (cache.size() <= static_cast<std::size_t>(device)) cache.resize(device + 1, -1);
    cache[device] = index;
    return index;
}

std::string card_identity(int device) {
    const int index = card_index(device);
    std::shared_lock lock(g_mutex);
    return g_cards.at(index);
}

cudaDataType_t cuda_type(c10::ScalarType dtype) {
    return dtype == c10::ScalarType::BFloat16 ? CUDA_R_16BF : CUDA_R_16F;
}

// Descriptors for one shape, owned by one thread (the bias pointer is set per
// call, so a descriptor is never shared between threads).
struct Plan {
    Config config;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulAlgo_t algo{};

    Plan() = default;
    Plan(const Plan&) = delete;
    Plan& operator=(const Plan&) = delete;
    ~Plan() {
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (c) cublasLtMatrixLayoutDestroy(c);
        if (desc) cublasLtMatmulDescDestroy(desc);
    }

    // Column-major view of at::linear: D[n, m] = W^T... i.e. op(W)[n, k] * X[k, m], with
    // W stored [n, k] row-major (= [k, n] column-major, transposed) and X stored [m, k]
    // row-major (= [k, m] column-major). The epilogue adds the bias per output column n.
    bool describe(const Key& key) {
        const auto t = cuda_type(key.dtype);
        const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
        if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
        if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) != CUBLAS_STATUS_SUCCESS)
            return false;
        if (key.bias) {
            const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
            if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)) !=
                CUBLAS_STATUS_SUCCESS)
                return false;
        }
        return cublasLtMatrixLayoutCreate(&a, t, key.k, key.n, key.k) == CUBLAS_STATUS_SUCCESS &&
               cublasLtMatrixLayoutCreate(&b, t, key.k, key.m, key.k) == CUBLAS_STATUS_SUCCESS &&
               cublasLtMatrixLayoutCreate(&c, t, key.n, key.m, key.n) == CUBLAS_STATUS_SUCCESS;
    }

    cublasStatus_t run(cublasLtHandle_t handle, const cublasLtMatmulAlgo_t& with, const at::Tensor& input,
                       const at::Tensor& weight, const at::Tensor& bias, at::Tensor& output, cudaStream_t stream) {
        if (bias.defined()) {
            const void* pointer = bias.const_data_ptr();
            const auto status = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &pointer,
                                                               sizeof(pointer));
            if (status != CUBLAS_STATUS_SUCCESS) return status;
        }
        const float alpha = 1.0f, beta = 0.0f;
        return cublasLtMatmul(handle, desc, &alpha, weight.const_data_ptr(), a, input.const_data_ptr(), b, &beta,
                              output.data_ptr(), c, output.data_ptr(), c, &with, nullptr, 0, stream);
    }
};

Config read_config(const cublasLtMatmulAlgo_t& algo) {
    Config config;
    config.aten = false;
    std::size_t written = 0;
    cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_ID, &config.algo_id, sizeof(config.algo_id), &written);
    cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &config.tile, sizeof(config.tile), &written);
    cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &config.stages, sizeof(config.stages), &written);
    cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &config.splitk, sizeof(config.splitk), &written);
    cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &config.reduction,
                                         sizeof(config.reduction), &written);
    cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &config.swizzle, sizeof(config.swizzle), &written);
    cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &config.custom, sizeof(config.custom), &written);
    cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, &config.inner, sizeof(config.inner), &written);
    cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &config.cluster,
                                         sizeof(config.cluster), &written);
    return config;
}

// Rebuild a configuration and confirm the library still accepts it for this
// shape with zero workspace.
bool build_algo(cublasLtHandle_t handle, const Key& key, Plan& plan, const Config& config, cublasLtMatmulAlgo_t& algo) {
    const auto t = cuda_type(key.dtype);
    if (cublasLtMatmulAlgoInit(handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, t, t, t, t, config.algo_id, &algo) !=
        CUBLAS_STATUS_SUCCESS)
        return false;
    const auto set = [&algo](cublasLtMatmulAlgoConfigAttributes_t attribute, const auto& value) {
        return cublasLtMatmulAlgoConfigSetAttribute(&algo, attribute, &value, sizeof(value)) == CUBLAS_STATUS_SUCCESS;
    };
    if (!set(CUBLASLT_ALGO_CONFIG_TILE_ID, config.tile) || !set(CUBLASLT_ALGO_CONFIG_STAGES_ID, config.stages) ||
        !set(CUBLASLT_ALGO_CONFIG_SPLITK_NUM, config.splitk) ||
        !set(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, config.reduction) ||
        !set(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, config.swizzle) ||
        !set(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, config.custom) ||
        !set(CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, config.inner) ||
        !set(CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, config.cluster))
        return false;
    cublasLtMatmulHeuristicResult_t check{};
    return cublasLtMatmulAlgoCheck(handle, plan.desc, plan.a, plan.b, plan.c, plan.c, &algo, &check) ==
               CUBLAS_STATUS_SUCCESS &&
           check.workspaceSize == 0;
}

// Every zero-workspace configuration the library offers for this shape: its
// heuristic list, then each algorithm's tiles x stages x swizzles.
std::vector<cublasLtMatmulAlgo_t> candidates(cublasLtHandle_t handle, const Key& key, Plan& plan) {
    std::vector<cublasLtMatmulAlgo_t> result;
    const auto t = cuda_type(key.dtype);
    cublasLtMatmulPreference_t preference = nullptr;
    if (cublasLtMatmulPreferenceCreate(&preference) == CUBLAS_STATUS_SUCCESS) {
        const std::size_t none = 0;
        cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &none, sizeof(none));
        std::vector<cublasLtMatmulHeuristicResult_t> heuristic(32);
        int found = 0;
        if (cublasLtMatmulAlgoGetHeuristic(handle, plan.desc, plan.a, plan.b, plan.c, plan.c, preference,
                                           static_cast<int>(heuristic.size()), heuristic.data(), &found) ==
            CUBLAS_STATUS_SUCCESS)
            for (int i = 0; i < found; ++i)
                if (heuristic[i].state == CUBLAS_STATUS_SUCCESS && heuristic[i].workspaceSize == 0)
                    result.push_back(heuristic[i].algo);
        cublasLtMatmulPreferenceDestroy(preference);
    }
    std::vector<int> ids(256);
    int count = 0;
    if (cublasLtMatmulAlgoGetIds(handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, t, t, t, t, static_cast<int>(ids.size()),
                                 ids.data(), &count) != CUBLAS_STATUS_SUCCESS)
        return result;
    for (int i = 0; i < count; ++i) {
        cublasLtMatmulAlgo_t algo;
        if (cublasLtMatmulAlgoInit(handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, t, t, t, t, ids[i], &algo) !=
            CUBLAS_STATUS_SUCCESS)
            continue;
        const auto cap_list = [&algo](cublasLtMatmulAlgoCapAttributes_t attribute) {
            std::size_t bytes = 0;
            std::vector<std::uint32_t> values;
            if (cublasLtMatmulAlgoCapGetAttribute(&algo, attribute, nullptr, 0, &bytes) == CUBLAS_STATUS_SUCCESS &&
                bytes >= sizeof(std::uint32_t)) {
                values.resize(bytes / sizeof(std::uint32_t));
                cublasLtMatmulAlgoCapGetAttribute(&algo, attribute, values.data(), bytes, &bytes);
            }
            if (values.empty()) values.push_back(0);
            return values;
        };
        const auto tiles = cap_list(CUBLASLT_ALGO_CAP_TILE_IDS);
        const auto stages = cap_list(CUBLASLT_ALGO_CAP_STAGES_IDS);
        std::uint32_t swizzle_max = 0;
        std::size_t written = 0;
        cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT, &swizzle_max,
                                          sizeof(swizzle_max), &written);
        for (const auto tile : tiles)
            for (const auto stage : stages)
                for (std::uint32_t swizzle = 0; swizzle <= swizzle_max; ++swizzle) {
                    cublasLtMatmulAlgo_t candidate = algo;
                    cublasLtMatmulAlgoConfigSetAttribute(&candidate, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile));
                    cublasLtMatmulAlgoConfigSetAttribute(&candidate, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stage, sizeof(stage));
                    cublasLtMatmulAlgoConfigSetAttribute(&candidate, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &swizzle,
                                                         sizeof(swizzle));
                    cublasLtMatmulHeuristicResult_t check{};
                    if (cublasLtMatmulAlgoCheck(handle, plan.desc, plan.a, plan.b, plan.c, plan.c, &candidate, &check) ==
                            CUBLAS_STATUS_SUCCESS &&
                        check.workspaceSize == 0)
                        result.push_back(candidate);
                }
    }
    return result;
}

struct Events {
    cudaEvent_t start = nullptr, stop = nullptr;
    bool ready() {
        if (!start && cudaEventCreate(&start) != cudaSuccess) start = nullptr;
        if (!stop && cudaEventCreate(&stop) != cudaSuccess) stop = nullptr;
        return start && stop;
    }
    ~Events() {
        if (start) cudaEventDestroy(start);
        if (stop) cudaEventDestroy(stop);
    }
};

// Mean milliseconds of `reps` back-to-back runs after one unmeasured run, or
// infinity if any run is refused. Synchronizes only this stream's event.
double time_runs(Events& events, cudaStream_t stream, int reps, const std::function<bool()>& run) {
    constexpr double refused = std::numeric_limits<double>::infinity();
    if (!run()) return refused;
    if (cudaEventRecord(events.start, stream) != cudaSuccess) return refused;
    for (int i = 0; i < reps; ++i)
        if (!run()) return refused;
    if (cudaEventRecord(events.stop, stream) != cudaSuccess || cudaEventSynchronize(events.stop) != cudaSuccess)
        return refused;
    float ms = 0;
    if (cudaEventElapsedTime(&ms, events.start, events.stop) != cudaSuccess) return refused;
    return static_cast<double>(ms) / reps;
}

std::string describe(const Config& config) {
    if (config.aten) return "aten";
    std::ostringstream text;
    text << "lt " << config.algo_id << ' ' << config.tile << ' ' << config.stages << ' ' << config.splitk << ' '
         << config.reduction << ' ' << config.swizzle << ' ' << config.custom << ' ' << config.inner << ' '
         << config.cluster;
    return text.str();
}

void persist(const std::string& card, const Key& key, const Config& config) {
    if (g_file.empty()) return;
    std::lock_guard lock(g_file_mutex);
    std::ofstream out(g_file, std::ios::app);
    if (!out) {
        spdlog::warn("[kernel-tuning] cannot append to {}", g_file.string());
        return;
    }
    out << "gemm\t" << version_tag() << '\t' << card << '\t' << c10::toString(key.dtype) << '\t' << key.m << '\t'
        << key.n << '\t' << key.k << '\t' << (key.bias ? 1 : 0) << '\t' << describe(config) << '\n';
}

// Time ATen's path and every zero-workspace cuBLASLt configuration on the
// call's own buffers, leaving the fastest one's result in `output`.
Config measure(const Key& key, int device, cublasLtHandle_t handle, cudaStream_t stream, const at::Tensor& input,
               const at::Tensor& weight, const at::Tensor& bias, at::Tensor& output) {
    const auto began = std::chrono::steady_clock::now();
    thread_local Events events;
    Config fallback;   // aten
    Plan plan;
    const auto aten = [&] {
        if (bias.defined()) at::addmm_out(output, bias, input, weight.t());
        else at::mm_out(output, input, weight.t());
        return true;
    };
    if (!events.ready() || !plan.describe(key)) {
        aten();
        return fallback;
    }
    auto list = candidates(handle, key, plan);
    // Screen with two runs each, then time the closest few and ATen's path properly.
    std::vector<std::pair<double, std::size_t>> screened;
    for (std::size_t i = 0; i < list.size(); ++i) {
        const double ms = time_runs(events, stream, 2, [&] {
            return plan.run(handle, list[i], input, weight, bias, output, stream) == CUBLAS_STATUS_SUCCESS;
        });
        if (std::isfinite(ms)) screened.emplace_back(ms, i);
    }
    std::sort(screened.begin(), screened.end());
    const double aten_ms = time_runs(events, stream, 5, aten);
    double best_ms = aten_ms;
    std::size_t best = list.size();   // list.size() = ATen
    for (std::size_t j = 0; j < std::min<std::size_t>(4, screened.size()); ++j) {
        const auto i = screened[j].second;
        const double ms = time_runs(events, stream, 5, [&] {
            return plan.run(handle, list[i], input, weight, bias, output, stream) == CUBLAS_STATUS_SUCCESS;
        });
        if (ms < best_ms) {
            best_ms = ms;
            best = i;
        }
    }
    Config chosen = best < list.size() ? read_config(list[best]) : fallback;
    if (!chosen.aten && plan.run(handle, list[best], input, weight, bias, output, stream) != CUBLAS_STATUS_SUCCESS)
        chosen = fallback;
    if (chosen.aten) aten();
    const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
    spdlog::info("[kernel-tuning] cuda:{} {} M={} N={} K={}{}: aten {:.4f} ms, chosen {} {:.4f} ms ({:+.0f}%), "
                 "{} of {} candidates ran, measured in {:.0f} ms",
                 device, c10::toString(key.dtype), key.m, key.n, key.k, key.bias ? " +bias" : "", aten_ms,
                 describe(chosen), best_ms, std::isfinite(aten_ms) ? (aten_ms / best_ms - 1) * 100 : 0.0,
                 screened.size(), list.size(), elapsed);
    return chosen;
}

bool eligible(const at::Tensor& input, const at::Tensor& weight, const at::Tensor& bias) {
    if (!input.is_cuda() || !weight.is_cuda() || input.device() != weight.device()) return false;
    const auto dtype = input.scalar_type();
    if ((dtype != at::kHalf && dtype != at::kBFloat16) || weight.scalar_type() != dtype) return false;
    if (weight.dim() != 2 || !weight.is_contiguous() || input.dim() < 2 || !input.is_contiguous()) return false;
    const auto n = weight.size(0), k = weight.size(1);
    if (input.size(-1) != k || n % 8 || k % 8 || input.numel() == 0) return false;
    if (bias.defined() && (!bias.is_cuda() || bias.device() != input.device() || bias.scalar_type() != dtype ||
                           bias.dim() != 1 || bias.size(0) != n || !bias.is_contiguous()))
        return false;
    const auto aligned = [](const at::Tensor& tensor) {
        return reinterpret_cast<std::uintptr_t>(tensor.const_data_ptr()) % 16 == 0;
    };
    if (!aligned(input) || !aligned(weight) || (bias.defined() && !aligned(bias))) return false;
    if (c10::GradMode::is_enabled() &&
        (input.requires_grad() || weight.requires_grad() || (bias.defined() && bias.requires_grad())))
        return false;
    return true;
}

// The nearest choice for a shape not in the table: the same card model, dtype,
// N, K and bias, at the M closest on a log scale (a UNet layer at another
// image size), and no further than a factor of two: a choice for a very
// different M says little about this one, so beyond that ATen's path. The
// configuration is checked for this exact shape when its plan is built
// (build_algo); one the library refuses falls back to ATen's.
std::optional<Config> nearest(const Key& key) {
    std::shared_lock lock(g_mutex);
    std::optional<Config> best;
    double distance = std::log(2.0) + 1e-9;
    for (const auto& [k, config] : g_choices) {
        if (k.card != key.card || k.dtype != key.dtype || k.n != key.n || k.k != key.k || k.bias != key.bias) continue;
        const double d = std::abs(std::log(static_cast<double>(k.m)) - std::log(static_cast<double>(key.m)));
        if (d < distance) {
            distance = d;
            best = config;
        }
    }
    return best;
}

struct Loaded {
    bool opened = false;
    std::size_t gemm = 0, convolutions = 0, other_library = 0;
};

// One choices file (the shipped table or the measured cache) into g_choices
// and g_convolutions; a later line for the same shape wins.
Loaded load(const std::filesystem::path& path) {
    Loaded n;
    if (path.empty()) return n;
    std::ifstream in(path);
    n.opened = static_cast<bool>(in);
    const auto version = version_tag();
    const auto cudnn_version = cudnn_version_tag();
    std::string line;
    std::unique_lock lock(g_mutex);
    std::size_t& loaded = n.gemm;
    std::size_t& loaded_convolutions = n.convolutions;
    std::size_t& other_library = n.other_library;
    {
        while (std::getline(in, line)) {
            std::vector<std::string> fields;
            std::string field;
            std::istringstream split(line);
            while (std::getline(split, field, '\t')) fields.push_back(field);
            if (fields.size() == 6 && fields[0] == "conv") {
                if (fields[1] != cudnn_version) {
                    ++other_library;
                    continue;
                }
                try {
                    const auto count = static_cast<std::size_t>(std::stoull(fields[4]));
                    const auto chosen = static_cast<std::size_t>(std::stoull(fields[5]));
                    if (chosen >= count) continue;
                    g_convolutions[fields[2] + '\t' + fields[3]] = {count, chosen};
                    ++loaded_convolutions;
                } catch (const std::exception&) {
                }
                continue;
            }
            if (fields.size() != 9 || fields[0] != "gemm") continue;
            if (fields[1] != version) {
                ++other_library;
                continue;
            }
            Key key;
            key.card = card_index_locked(fields[2]);
            if (fields[3] == c10::toString(at::kHalf)) key.dtype = at::kHalf;
            else if (fields[3] == c10::toString(at::kBFloat16)) key.dtype = at::kBFloat16;
            else continue;
            Config config;
            try {
                key.m = std::stoll(fields[4]);
                key.n = std::stoll(fields[5]);
                key.k = std::stoll(fields[6]);
                key.bias = fields[7] == "1";
                std::istringstream choice(fields[8]);
                std::string kind;
                choice >> kind;
                if (kind == "lt") {
                    config.aten = false;
                    std::uint32_t inner = 0, cluster = 0;
                    choice >> config.algo_id >> config.tile >> config.stages >> config.splitk >> config.reduction >>
                        config.swizzle >> config.custom >> inner >> cluster;
                    std::string extra;
                    if (!choice || (choice >> extra)) continue;   // (exactly the nine fields)
                    config.inner = static_cast<std::uint16_t>(inner);
                    config.cluster = static_cast<std::uint16_t>(cluster);
                } else if (kind != "aten") {
                    continue;
                }
            } catch (const std::exception&) {
                continue;
            }
            g_choices[key] = config;   // a later line for the same shape wins
            ++loaded;
        }
    }
    return n;
}

}  // namespace

std::string card_model(int device) { return card_identity(device); }

void configure(bool enabled, bool measure, const std::filesystem::path& table, std::filesystem::path file) {
    g_file = measure ? std::move(file) : std::filesystem::path{};
    const auto from_table = load(table);
    const auto from_cache = load(g_file);
    g_measure.store(enabled && measure, std::memory_order_release);
    g_enabled.store(enabled, std::memory_order_release);
    spdlog::info("[kernel-tuning] {}{}: table {} ({} GEMM choices{}), measured cache {} ({} GEMM, {} convolution)",
                 enabled ? "on" : "off", enabled && measure ? ", measuring unseen shapes" : "",
                 table.empty() ? std::string("none") : table.string(), from_table.gemm,
                 from_table.other_library + from_cache.other_library
                     ? ", " + std::to_string(from_table.other_library + from_cache.other_library) +
                           " lines for another library version ignored"
                     : "",
                 g_file.empty() ? std::string("not used") : g_file.string(), from_cache.gemm,
                 from_cache.convolutions);
    // On with nothing to use is a mistake to say out loud: every linear then
    // quietly takes ATen's path.
    if (enabled && !measure && !table.empty() && !from_table.opened)
        spdlog::warn("[kernel-tuning] on, but the table {} cannot be read: every linear takes ATen's choice",
                     table.string());
    else if (enabled && !measure && from_table.gemm == 0)
        spdlog::warn("[kernel-tuning] on, but no table line is for this cuBLASLt ({}): every linear takes ATen's "
                     "choice (tools/kernel_tuning makes a table for it)", version_tag());
}

bool enabled() noexcept { return g_enabled.load(std::memory_order_relaxed); }
bool measuring() noexcept { return g_measure.load(std::memory_order_relaxed); }

std::optional<std::size_t> convolution_choice(int device, const std::string& geometry, std::size_t candidates) {
    const auto key = card_identity(device) + '\t' + geometry;
    std::shared_lock lock(g_mutex);
    const auto it = g_convolutions.find(key);
    if (it == g_convolutions.end() || it->second.first != candidates) return std::nullopt;
    return it->second.second;
}

void record_convolution_choice(int device, const std::string& geometry, std::size_t candidates, std::size_t chosen) {
    const auto card = card_identity(device);
    {
        std::unique_lock lock(g_mutex);
        g_convolutions[card + '\t' + geometry] = {candidates, chosen};
    }
    if (g_file.empty()) return;
    std::lock_guard lock(g_file_mutex);
    std::ofstream out(g_file, std::ios::app);
    if (!out) {
        spdlog::warn("[kernel-tuning] cannot append to {}", g_file.string());
        return;
    }
    out << "conv\t" << cudnn_version_tag() << '\t' << card << '\t' << geometry << '\t' << candidates << '\t' << chosen
        << '\n';
}

double time_on_stream(void* stream, int reps, const std::function<bool()>& run) {
    thread_local Events events;
    if (!events.ready()) return std::numeric_limits<double>::infinity();
    return time_runs(events, static_cast<cudaStream_t>(stream), reps, run);
}

Scope::Scope() noexcept : previous_(t_active) { t_active = true; }
Scope::~Scope() { t_active = previous_; }

bool active() noexcept { return t_active && g_enabled.load(std::memory_order_relaxed); }

at::Tensor linear(const at::Tensor& input, const at::Tensor& weight, const at::Tensor& bias) {
    if (!active() || !eligible(input, weight, bias)) return at::linear(input, weight, bias);
    // (the Lt handle is the current device's: make that the input's, as the
    // dispatcher does for at::linear)
    const c10::cuda::CUDAGuard device_guard(input.device());
    const int device = input.device().index();
    const auto n = weight.size(0), k = weight.size(1);
    Key key{card_index(device), input.scalar_type(), input.numel() / k, n, k, bias.defined()};
    auto out_shape = input.sizes().vec();
    out_shape.back() = n;

    thread_local std::unordered_map<Key, std::unique_ptr<Plan>, KeyHash> plans;
    auto found = plans.find(key);
    const auto stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    if (found == plans.end()) {
        std::optional<Config> config;
        {
            std::shared_lock lock(g_mutex);
            if (const auto it = g_choices.find(key); it != g_choices.end()) config = it->second;
        }
        // Not in the table: the nearest size's choice for the same layer; with none,
        // ATen's own path. Measured during a job only where [kernel_tuning] measure
        // is set (off by default: timing a new shape held its first job seconds).
        if (!config && !measuring()) config = nearest(key).value_or(Config{});
        if (!config) {
            // Unmeasured: measure now, on this call's buffers, unless this stream is
            // capturing, another thread holds a capture (an event wait would break it),
            // or another lane is already measuring this shape.
            cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess || capture != cudaStreamCaptureStatusNone ||
                fb::VmmSpace::capture_gate_up())
                return at::linear(input, weight, bias);
            std::string card;
            {
                std::unique_lock lock(g_mutex);
                if (const auto it = g_choices.find(key); it != g_choices.end()) config = it->second;
                else if (!g_measuring.insert(key).second) return at::linear(input, weight, bias);
                card = g_cards.at(key.card);
            }
            if (!config) {
                auto output = at::empty({key.m, key.n}, input.options());
                Config measured;
                try {
                    measured = measure(key, device, at::cuda::getCurrentCUDABlasLtHandle(), stream,
                                       input.view({key.m, key.k}), weight, bias, output);
                } catch (...) {
                    std::unique_lock lock(g_mutex);
                    g_measuring.erase(key);
                    throw;
                }
                {
                    std::unique_lock lock(g_mutex);
                    g_choices[key] = measured;
                    g_measuring.erase(key);
                }
                persist(card, key, measured);
                return output.view(out_shape);
            }
        }
        auto plan = std::make_unique<Plan>();
        plan->config = *config;
        if (!plan->config.aten &&
            (!plan->describe(key) ||
             !build_algo(at::cuda::getCurrentCUDABlasLtHandle(), key, *plan, plan->config, plan->algo))) {
            spdlog::warn("[kernel-tuning] cuda:{} M={} N={} K={}: the measured {} is not accepted by this "
                         "cuBLASLt; using ATen's choice", device, key.m, key.n, key.k, describe(plan->config));
            plan->config.aten = true;
        }
        found = plans.emplace(key, std::move(plan)).first;
    }
    auto& plan = *found->second;
    if (plan.config.aten) return at::linear(input, weight, bias);
    auto output = at::empty({key.m, key.n}, input.options());
    const auto status = plan.run(at::cuda::getCurrentCUDABlasLtHandle(), plan.algo, input.view({key.m, key.k}), weight,
                                 bias, output, stream);
    if (status != CUBLAS_STATUS_SUCCESS) {
        spdlog::warn("[kernel-tuning] cuda:{} M={} N={} K={}: cuBLASLt refused the measured {} (status {}); "
                     "using ATen's choice for this shape on this thread",
                     device, key.m, key.n, key.k, describe(plan.config), static_cast<int>(status));
        plan.config.aten = true;
        return at::linear(input, weight, bias);
    }
    return output.view(out_shape);
}

}  // namespace foxburrow::kernel_tuning
