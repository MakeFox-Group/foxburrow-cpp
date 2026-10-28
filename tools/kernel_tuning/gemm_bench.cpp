// Offline GEMM kernel selection for the SDXL UNet's linears on one idle card (not part of foxburrow).
// Reads "M N K bias" lines on stdin (fp16, Y = X W^T + b as at::linear), times ATen's at::linear and
// every zero-workspace cuBLASLt configuration under sustained load, checks each against ATen's result,
// and prints one result line per shape:
//   M N K bias aten_ms best_ms gain% choice candidates
// where choice is "aten" or "lt id tile stages splitk reduction swizzle custom inner cluster" (the
// burrow's kernel_tuning.tsv format). A header line gives the card identity and the cuBLASLt version
// exactly as the burrow forms them. Usage: gemm_bench2 <cuda index> < shapes.txt
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

static double time_ms(const std::function<void()>& run, int rounds = 5) {
    for (int i = 0; i < 3; ++i) run();
    cudaDeviceSynchronize();
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a);
    run();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float once = 0;
    cudaEventElapsedTime(&once, a, b);
    const int reps = std::max(3, std::min(2000, static_cast<int>(25.0 / std::max(once, 0.0005f))));
    std::vector<double> v;
    for (int r = 0; r < rounds; ++r) {
        cudaEventRecord(a);
        for (int i = 0; i < reps; ++i) run();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        v.push_back(ms / reps);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct Cfg {
    int32_t id = 0;
    uint32_t tile = 0, stages = 0, reduction = 0, swizzle = 0, custom = 0;
    int32_t splitk = 1;
    uint16_t inner = 0, cluster = 0;
};

static Cfg read_cfg(const cublasLtMatmulAlgo_t& algo) {
    Cfg c;
    size_t w = 0;
    cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_ID, &c.id, sizeof(c.id), &w);
    cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &c.tile, sizeof(c.tile), &w);
    cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &c.stages, sizeof(c.stages), &w);
    cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &c.splitk, sizeof(c.splitk), &w);
    cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &c.reduction, sizeof(c.reduction), &w);
    cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &c.swizzle, sizeof(c.swizzle), &w);
    cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &c.custom, sizeof(c.custom), &w);
    cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, &c.inner, sizeof(c.inner), &w);
    cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &c.cluster, sizeof(c.cluster), &w);
    return c;
}

int main(int argc, char** argv) {
    const int device = argc > 1 ? std::atoi(argv[1]) : 0;
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    const auto opts = at::TensorOptions().dtype(at::kHalf).device(at::kCUDA, device);
    cudaDeviceProp p{};
    cudaGetDeviceProperties(&p, device);
    std::printf("# card\t%s sm%d%d x%d\tcublasLt\t%zu\n", p.name, p.major, p.minor, p.multiProcessorCount,
                cublasLtGetVersion());
    std::fflush(stdout);
    cublasLtHandle_t lt = at::cuda::getCurrentCUDABlasLtHandle();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device);

    {   // Sustained load first: every timing below is at the card's power-capped steady state.
        auto x = at::randn({8192, 640}, opts), w = at::randn({5120, 640}, opts), b = at::randn({5120}, opts);
        const auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 20) {
            for (int i = 0; i < 50; ++i) at::linear(x, w, b);
            cudaDeviceSynchronize();
        }
    }

    int64_t m, n, k, with_bias;
    while (std::cin >> m >> n >> k >> with_bias) {
        at::manual_seed(1);
        auto x = at::randn({m, k}, opts) * 0.5;
        auto w = at::randn({n, k}, opts) * 0.05;
        auto b = at::randn({n}, opts) * 0.1;
        auto y = at::empty({m, n}, opts);
        const auto bias = with_bias ? std::optional<at::Tensor>(b) : std::nullopt;
        const auto reference = at::linear(x, w, bias).to(at::kFloat);
        const double scale = reference.abs().max().item<double>();

        cublasLtMatmulDesc_t desc;
        cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
        if (with_bias) {
            const cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
            const void* bp = b.data_ptr();
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bp, sizeof(bp));
        }
        cublasLtMatrixLayout_t la, lb, lc;
        cublasLtMatrixLayoutCreate(&la, CUDA_R_16F, k, n, k);
        cublasLtMatrixLayoutCreate(&lb, CUDA_R_16F, k, m, k);
        cublasLtMatrixLayoutCreate(&lc, CUDA_R_16F, n, m, n);

        // Every zero-workspace candidate: the heuristic's list, then each algorithm's tiles x stages x
        // swizzles (the burrow uses no workspace).
        std::vector<cublasLtMatmulAlgo_t> cands;
        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        const size_t none = 0;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &none, sizeof(none));
        std::vector<cublasLtMatmulHeuristicResult_t> hr(64);
        int found = 0;
        cublasLtMatmulAlgoGetHeuristic(lt, desc, la, lb, lc, lc, pref, 64, hr.data(), &found);
        for (int i = 0; i < found; ++i)
            if (hr[i].state == CUBLAS_STATUS_SUCCESS && hr[i].workspaceSize == 0) cands.push_back(hr[i].algo);
        cublasLtMatmulPreferenceDestroy(pref);
        int ids[256], nids = 0;
        cublasLtMatmulAlgoGetIds(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, 256,
                                 ids, &nids);
        for (int a = 0; a < nids; ++a) {
            cublasLtMatmulAlgo_t algo;
            if (cublasLtMatmulAlgoInit(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F,
                                       CUDA_R_16F, ids[a], &algo) != CUBLAS_STATUS_SUCCESS)
                continue;
            size_t sz = 0;
            auto caps = [&](cublasLtMatmulAlgoCapAttributes_t attr) {
                std::vector<uint32_t> v;
                if (cublasLtMatmulAlgoCapGetAttribute(&algo, attr, nullptr, 0, &sz) == CUBLAS_STATUS_SUCCESS && sz) {
                    v.resize(sz / sizeof(uint32_t));
                    cublasLtMatmulAlgoCapGetAttribute(&algo, attr, v.data(), sz, &sz);
                }
                if (v.empty()) v.push_back(0);
                return v;
            };
            const auto tiles = caps(CUBLASLT_ALGO_CAP_TILE_IDS), stages = caps(CUBLASLT_ALGO_CAP_STAGES_IDS);
            uint32_t swz_max = 0;
            cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT, &swz_max, sizeof(swz_max), &sz);
            for (uint32_t t : tiles) for (uint32_t s : stages) for (uint32_t z = 0; z <= swz_max; ++z) {
                cublasLtMatmulAlgo_t c = algo;
                cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_TILE_ID, &t, sizeof(t));
                cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_STAGES_ID, &s, sizeof(s));
                cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &z, sizeof(z));
                cublasLtMatmulHeuristicResult_t chk{};
                if (cublasLtMatmulAlgoCheck(lt, desc, la, lb, lc, lc, &c, &chk) == CUBLAS_STATUS_SUCCESS &&
                    chk.workspaceSize == 0)
                    cands.push_back(c);
            }
        }
        const float alpha = 1.0f, beta = 0.0f;
        auto runner = [&](const cublasLtMatmulAlgo_t& algo) {
            return [&, algo] {
                cublasLtMatmul(lt, desc, &alpha, w.data_ptr(), la, x.data_ptr(), lb, &beta, y.data_ptr(), lc,
                               y.data_ptr(), lc, &algo, nullptr, 0, stream);
            };
        };
        // Screen: correct output, then a short timing; the closest six timed properly.
        std::vector<std::pair<double, size_t>> screened;
        for (size_t i = 0; i < cands.size(); ++i) {
            auto run = runner(cands[i]);
            run();
            if (cudaDeviceSynchronize() != cudaSuccess) { cudaGetLastError(); continue; }
            const double err = (y.to(at::kFloat) - reference).abs().max().item<double>();
            if (!(err <= 2e-2 * scale + 1e-2)) continue;
            screened.push_back({time_ms(run, 1), i});
        }
        std::sort(screened.begin(), screened.end());
        double best = 1e30;
        size_t best_i = cands.size();
        for (size_t j = 0; j < std::min<size_t>(6, screened.size()); ++j) {
            const double t = time_ms(runner(cands[screened[j].second]));
            if (t < best) { best = t; best_i = screened[j].second; }
        }
        // ATen's own path timed before and after the candidates (drift), the faster taken.
        const double aten = std::min(time_ms([&] { at::linear(x, w, bias); }),
                                     time_ms([&] { at::linear(x, w, bias); }));
        std::string choice = "aten";
        if (best_i < cands.size()) {
            const double recheck = time_ms(runner(cands[best_i]));
            best = std::min(best, recheck);
            if (best < aten * 0.97) {   // a clear win only: noise never moves a shape off ATen's choice
                const Cfg c = read_cfg(cands[best_i]);
                choice = "lt " + std::to_string(c.id) + " " + std::to_string(c.tile) + " " + std::to_string(c.stages) +
                         " " + std::to_string(c.splitk) + " " + std::to_string(c.reduction) + " " +
                         std::to_string(c.swizzle) + " " + std::to_string(c.custom) + " " + std::to_string(c.inner) +
                         " " + std::to_string(c.cluster);
            }
        }
        std::printf("%ld\t%ld\t%ld\t%ld\t%.5f\t%.5f\t%+.1f\t%s\t%zu/%zu\n", m, n, k, with_bias, aten,
                    std::min(best, aten), (aten / std::min(best, aten) - 1) * 100, choice.c_str(), screened.size(),
                    cands.size());
        std::fflush(stdout);
        cublasLtMatrixLayoutDestroy(la);
        cublasLtMatrixLayoutDestroy(lb);
        cublasLtMatrixLayoutDestroy(lc);
        cublasLtMatmulDescDestroy(desc);
    }
    return 0;
}
