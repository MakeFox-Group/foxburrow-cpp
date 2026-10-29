// fp8_gemm_bench: every hand-written FP8 GEMM variant (fp8_gemm.cuh) against cuBLASLt's best
// FP8 algorithm, on every shape in a census file ("M N K bias" per line). Each variant's
// output is checked against cuBLASLt's before its time counts. Output: one TSV line per
// (shape, variant) plus a per-shape winner line.
//
// nvcc -O3 -std=c++20 -arch=sm_89 fp8_gemm_bench.cu -o fp8_gemm_bench -lcublasLt
// fp8_gemm_bench <cuda index> <shapes file> [min M] [residual | blockscale | int8 | int8-residual]
#include "../../src/sdxl_fp8_gemm_kernels.cuh"

#include <cublasLt.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

#define CHECK(x)                                                                            \
    do {                                                                                    \
        auto e_ = (x);                                                                      \
        if (e_ != cudaSuccess) {                                                            \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

using Launch = std::function<cudaError_t(const uint8_t*, const uint8_t*, __half*, const __half*, const float*,
                                         const float*, int, int, int, cudaStream_t)>;
struct Variant {
    const char* name;
    Launch run;
};

// Residual mode (argv[4] == "residual"): every variant runs the kResidual epilogue against
// g_R, and cuBLAS's time includes the separate fp16 add ATen would run after it.
static bool g_residual = false;
static const __half* g_R = nullptr;
// Block-scale mode (argv[4] == "blockscale"): activations carry one scale per row per
// kActBlock-wide K block (g_SA, [M, K/kActBlock]); every variant runs ASCALE=1.
static bool g_blockscale = false;
static const float* g_SA = nullptr;
// s8 mode (argv[4] == "int8" or "int8-residual"): the per-token s8 linear ([sdxl]
// linear_int8, launch_int8_gemm) -- s8 operands, one scale per activation row (g_SA8, [M]) and
// one per weight row (g_SB8, [N]), exact s32 sums. cuBLAS still runs its e4m3 GEMM on the same
// bytes, for time only (some, s8 127 and -1, are e4m3 NaN patterns): the reference is the
// exact s8 product.
static bool g_int8 = false;
static const float* g_SA8 = nullptr;
static const float* g_SB8 = nullptr;

template <int BM, int BN, int BK, int WM, int WN, int ST, int PR, int GR, int MB>
Variant variant(const char* name) {
    return {name, [](const uint8_t* A, const uint8_t* B, __half* D, const __half* bias, const float* sa,
                     const float* sb, int M, int N, int K, cudaStream_t s) {
                if (g_int8 && g_residual)
                    return sdxlk::launch_int8_gemm<BM, BN, BK, WM, WN, ST, sdxlk::kResidual, PR, GR, MB>(
                        A, B, D, bias, g_R, g_SA8, g_SB8, M, N, K, s);
                if (g_int8)
                    return sdxlk::launch_int8_gemm<BM, BN, BK, WM, WN, ST, sdxlk::kPlain, PR, GR, MB>(
                        A, B, D, bias, nullptr, g_SA8, g_SB8, M, N, K, s);
                if (g_residual)
                    return sdxlk::launch_fp8_gemm<BM, BN, BK, WM, WN, ST, sdxlk::kResidual, PR, GR, MB>(
                        A, B, D, bias, g_R, sa, sb, M, N, K, s);
                if (g_blockscale) {
                    if constexpr (PR > 0 && (sdxlk::kActBlock / 32) % PR == 0)
                        return sdxlk::launch_fp8_gemm<BM, BN, BK, WM, WN, ST, sdxlk::kPlain, PR, GR, MB, 1>(
                            A, B, D, bias, nullptr, g_SA, sb, M, N, K, s);
                    return cudaErrorInvalidValue;   // promotes across a scale block
                }
                return sdxlk::launch_fp8_gemm<BM, BN, BK, WM, WN, ST, sdxlk::kPlain, PR, GR, MB>(
                    A, B, D, bias, nullptr, sa, sb, M, N, K, s);
            }};
}

// ATen's fp16 add as the unfused path runs it: two reads and a write per element, fp32 sum.
__global__ void add_half_kernel(const __half2* a, const __half2* b, __half2* out, long long n2) {
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n2;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const float2 x = __half22float2(a[i]), y = __half22float2(b[i]);
        out[i] = __floats2half2_rn(x.x + y.x, x.y + y.y);
    }
}

static float time_ms(const std::function<void()>& run) {
    for (int i = 0; i < 3; ++i) run();
    CHECK(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    std::vector<float> v;
    for (int r = 0; r < 7; ++r) {
        cudaEventRecord(a);
        for (int i = 0; i < 20; ++i) run();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms;
        cudaEventElapsedTime(&ms, a, b);
        v.push_back(ms / 20);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    std::sort(v.begin(), v.end());
    return v[3];
}

// cuBLASLt reference: D[M,N] (row-major) = A[M,K] . B[N,K]^T, fp32 accumulate, fp16 out, + bias.
// Column-major view: D^T[N,M] = B[N,K] . A^T, i.e. op(B)=T on a K x N matrix, op(A)=N on K x M.
struct Lt {
    cublasLtHandle_t h;
    Lt() { cublasLtCreate(&h); }
    float best(const uint8_t* A, const uint8_t* B, __half* D, const __half* bias, int M, int N, int K) {
        cublasLtMatmulDesc_t desc;
        cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
        if (bias) {
            const cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
            const cudaDataType_t bt = CUDA_R_16F;
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof(bt));
        }
        cublasLtMatrixLayout_t la, lb, lc;
        cublasLtMatrixLayoutCreate(&la, CUDA_R_8F_E4M3, K, N, K);
        cublasLtMatrixLayoutCreate(&lb, CUDA_R_8F_E4M3, K, M, K);
        cublasLtMatrixLayoutCreate(&lc, CUDA_R_16F, N, M, N);
        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        const size_t ws = 0;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
        std::vector<cublasLtMatmulHeuristicResult_t> r(32);
        int found = 0;
        cublasLtMatmulAlgoGetHeuristic(h, desc, la, lb, lc, lc, pref, 32, r.data(), &found);
        const float alpha = 1.f, beta = 0.f;
        float best = 1e30f;
        int best_i = -1;
        for (int i = 0; i < found; ++i) {
            if (r[i].state != CUBLAS_STATUS_SUCCESS) continue;
            const auto run = [&] {
                cublasLtMatmul(h, desc, &alpha, B, la, A, lb, &beta, D, lc, D, lc, &r[i].algo, nullptr, 0, 0);
            };
            if (cublasLtMatmul(h, desc, &alpha, B, la, A, lb, &beta, D, lc, D, lc, &r[i].algo, nullptr, 0, 0) !=
                CUBLAS_STATUS_SUCCESS)
                continue;
            const float t = time_ms(run);
            if (t < best) best = t, best_i = i;
        }
        // Leave the best algorithm's output in D for the correctness reference.
        if (best_i >= 0)
            cublasLtMatmul(h, desc, &alpha, B, la, A, lb, &beta, D, lc, D, lc, &r[best_i].algo, nullptr, 0, 0);
        cudaDeviceSynchronize();
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(la);
        cublasLtMatrixLayoutDestroy(lb);
        cublasLtMatrixLayoutDestroy(lc);
        cublasLtMatmulDescDestroy(desc);
        return best;
    }
};

int main(int argc, char** argv) {
    const int dev = argc > 1 ? std::atoi(argv[1]) : 0;
    const char* shapes_file = argc > 2 ? argv[2] : "sdxl_gemm_shapes.txt";
    const int min_m = argc > 3 ? std::atoi(argv[3]) : 16;
    const std::string mode = argc > 4 ? argv[4] : "";
    g_residual = mode == "residual" || mode == "int8-residual";
    g_blockscale = mode == "blockscale";
    g_int8 = mode == "int8" || mode == "int8-residual";
    CHECK(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    std::printf("# %s sm%d%d x%d\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    const std::vector<Variant> variants = {
#define V(BM, BN, BK, WM, WN, ST, PR, GR, MB)                                                               \
    variant<BM, BN, BK, WM, WN, ST, PR, GR, MB>("t" #BM "x" #BN "_k" #BK "_w" #WM "x" #WN "_s" #ST "_p" #PR \
                                                "_g" #GR "_b" #MB),
#include "fp8_variants.inc"
#undef V
    };

    std::ifstream in(shapes_file);
    struct Shape { int m, n, k, bias; };
    std::vector<Shape> shapes;
    for (Shape s; in >> s.m >> s.n >> s.k >> s.bias;)
        if (s.m >= min_m && s.k % 64 == 0 && s.n % 8 == 0) shapes.push_back(s);
    std::printf("# %zu shapes\n", shapes.size());

    size_t max_a = 0, max_b = 0, max_d = 0, max_m = 0, max_n = 0;
    for (const auto& s : shapes) {
        max_m = std::max(max_m, size_t(s.m));
        max_n = std::max(max_n, size_t(s.n));
        max_a = std::max(max_a, size_t(s.m) * s.k);
        max_b = std::max(max_b, size_t(s.n) * s.k);
        max_d = std::max(max_d, size_t(s.m) * s.n);
    }
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-2.f, 2.f);
    std::vector<__nv_fp8_e4m3> ha(max_a), hb(max_b);
    std::vector<float> fa(max_a), fb(max_b);   // the operands' values, for the exact reference
    if (g_int8) {
        // s8 bytes in [-127, 127] (the quantisers' range), stored in the same byte buffers.
        std::uniform_int_distribution<int> q(-127, 127);
        for (size_t i = 0; i < max_a; ++i) {
            const auto v = static_cast<int8_t>(q(rng));
            std::memcpy(&ha[i], &v, 1);
            fa[i] = v;
        }
        for (size_t i = 0; i < max_b; ++i) {
            const auto v = static_cast<int8_t>(q(rng));
            std::memcpy(&hb[i], &v, 1);
            fb[i] = v;
        }
    } else {
        for (auto& x : ha) x = __nv_fp8_e4m3(u(rng));
        for (auto& x : hb) x = __nv_fp8_e4m3(u(rng) * 0.05f);
        for (size_t i = 0; i < max_a; ++i) fa[i] = float(ha[i]);
        for (size_t i = 0; i < max_b; ++i) fb[i] = float(hb[i]);
    }
    std::vector<__half> hbias(16384);
    for (auto& x : hbias) x = __float2half(u(rng) * 0.1f);
    uint8_t *A, *B;
    __half *D, *Dref, *bias;
    float* one;
    CHECK(cudaMalloc(&A, max_a));
    CHECK(cudaMalloc(&B, max_b));
    CHECK(cudaMalloc(&D, max_d * 2));
    CHECK(cudaMalloc(&Dref, max_d * 2));
    CHECK(cudaMalloc(&bias, hbias.size() * 2));
    CHECK(cudaMalloc(&one, 4));
    CHECK(cudaMemcpy(A, ha.data(), max_a, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(B, hb.data(), max_b, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(bias, hbias.data(), hbias.size() * 2, cudaMemcpyHostToDevice));
    const float f1 = 1.f;
    CHECK(cudaMemcpy(one, &f1, 4, cudaMemcpyHostToDevice));
    std::vector<__half> hR(g_residual ? max_d : 0);
    __half* R = nullptr;
    if (g_residual) {
        for (auto& x : hR) x = __float2half(u(rng));
        CHECK(cudaMalloc(&R, max_d * 2));
        CHECK(cudaMemcpy(R, hR.data(), max_d * 2, cudaMemcpyHostToDevice));
        g_R = R;
    }
    // Block scales: positive, spread over two orders of magnitude, as real per-token
    // activations' are. Sized for the largest M x K/kActBlock.
    constexpr int SB = sdxlk::kActBlock;
    size_t max_blocks = 0;
    // (Transposed, [K/SB][Mp] with Mp = M rounded up to 4, as the producers write them.)
    const auto Mp = [](int m) { return size_t((m + 3) & ~3); };
    for (const auto& s : shapes) max_blocks = std::max(max_blocks, Mp(s.m) * (s.k / SB));
    std::vector<float> hSA(g_blockscale ? max_blocks : 0);
    if (g_blockscale) {
        std::uniform_real_distribution<float> e(-1.f, 1.f);
        for (auto& x : hSA) x = std::pow(10.f, e(rng));
        float* SA;
        CHECK(cudaMalloc(&SA, max_blocks * 4));
        CHECK(cudaMemcpy(SA, hSA.data(), max_blocks * 4, cudaMemcpyHostToDevice));
        g_SA = SA;
    }
    // s8 scales: per activation row and per weight row, spread as real ones are, sized so
    // the outputs land near the fp8 mode's magnitudes.
    std::vector<float> hSA8(g_int8 ? max_m : 0), hSB8(g_int8 ? max_n : 0);
    if (g_int8) {
        std::uniform_real_distribution<float> e(-0.5f, 0.5f);
        for (auto& x : hSA8) x = std::pow(10.f, e(rng)) * (2.f / 127);
        for (auto& x : hSB8) x = std::pow(10.f, e(rng)) * (0.1f / 127);
        float *SA8, *SB8;
        CHECK(cudaMalloc(&SA8, max_m * 4));
        CHECK(cudaMalloc(&SB8, max_n * 4));
        CHECK(cudaMemcpy(SA8, hSA8.data(), max_m * 4, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(SB8, hSB8.data(), max_n * 4, cudaMemcpyHostToDevice));
        g_SA8 = SA8;
        g_SB8 = SB8;
    }

    // Exact reference on 4096 sampled outputs: the dot product in double from the same
    // operand bytes, plus bias. Both cuBLAS and every variant are scored against it; a variant
    // passes if it is no further from exact than cuBLAS is (plus half an fp16 ulp's worth).
    const auto exact_error = [&](const std::vector<__half>& out, const Shape& s, const std::vector<size_t>& at,
                                 double& scale) {
        double worst = 0;
        scale = 0;
        for (const auto idx : at) {
            const size_t r = idx / s.n, c = idx % s.n;
            double v = s.bias ? __half2float(hbias[c]) : 0.0;
            if (g_blockscale) {
                for (int kb = 0; kb < s.k / SB; ++kb) {
                    double part = 0;
                    for (int k = kb * SB; k < kb * SB + SB; ++k) part += double(fa[r * s.k + k]) * fb[c * s.k + k];
                    v += part * hSA[kb * Mp(s.m) + r];
                }
            } else if (g_int8) {
                double sum = 0;   // (exact: an integer below 2^53)
                for (int k = 0; k < s.k; ++k) sum += double(fa[r * s.k + k]) * fb[c * s.k + k];
                v += sum * hSA8[r] * hSB8[c];
            } else {
                for (int k = 0; k < s.k; ++k) v += double(fa[r * s.k + k]) * fb[c * s.k + k];
            }
            if (g_residual) v += __half2float(hR[idx]);
            scale = std::max(scale, std::fabs(v));
            worst = std::max(worst, std::fabs(double(__half2float(out[idx])) - v));
        }
        return worst;
    };

    Lt lt;
    std::vector<__half> got(max_d), ref(max_d);
    std::printf("M\tN\tK\tbias\tvariant\tms\tcublas_ms\tspeedup\terr_ours\terr_cublas\n");
    double total_cublas = 0, total_best = 0;
    for (const auto& s : shapes) {
        const __half* b = s.bias ? bias : nullptr;
        float tc = lt.best(A, B, Dref, b, s.m, s.n, s.k);
        const size_t nd = size_t(s.m) * s.n;
        if (g_residual) {
            // Unfused: cuBLAS's GEMM, then ATen's fp16 add (its time joins cuBLAS's).
            const long long n2 = static_cast<long long>(nd / 2);
            const int blocks = static_cast<int>(std::min<long long>((n2 + 255) / 256, 65535));
            tc += time_ms([&] {
                add_half_kernel<<<blocks, 256>>>(reinterpret_cast<const __half2*>(Dref),
                                                 reinterpret_cast<const __half2*>(R), reinterpret_cast<__half2*>(D),
                                                 n2);
            });
            add_half_kernel<<<blocks, 256>>>(reinterpret_cast<const __half2*>(Dref), reinterpret_cast<const __half2*>(R),
                                             reinterpret_cast<__half2*>(Dref), n2);
            CHECK(cudaDeviceSynchronize());
        }
        CHECK(cudaMemcpy(ref.data(), Dref, nd * 2, cudaMemcpyDeviceToHost));
        std::vector<size_t> at(4096);
        std::uniform_int_distribution<size_t> pick(0, nd - 1);
        for (auto& i : at) i = pick(rng);
        double scale = 0;
        const double cublas_err = exact_error(ref, s, at, scale) / std::max(scale, 1e-9);
        float best = 1e30f;
        const char* best_name = "-";
        for (const auto& v : variants) {
            CHECK(cudaMemset(D, 0, nd * 2));
            if (v.run(A, B, D, b, one, one, s.m, s.n, s.k, 0) != cudaSuccess) continue;
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaMemcpy(got.data(), D, nd * 2, cudaMemcpyDeviceToHost));
            const double ours_err = exact_error(got, s, at, scale) / std::max(scale, 1e-9);
            float t = 1e30f;
            // (cuBLAS cannot apply block scales, and in s8 mode it multiplies other numbers:
            // there the bar is absolute -- an fp16 output's rounding plus, for block scales,
            // the promoted accumulation's.)
            const double limit = g_blockscale ? 1.5e-3 : g_int8 ? 1e-3 : cublas_err + 3e-4;
            if (ours_err <= limit) t = time_ms([&] { v.run(A, B, D, b, one, one, s.m, s.n, s.k, 0); });
            // (In s8 mode cuBLAS multiplied the bytes as e4m3: its error means nothing, "-".)
            char cublas_cell[32] = "-";
            if (!g_int8) std::snprintf(cublas_cell, sizeof cublas_cell, "%.2e", cublas_err);
            std::printf("%d\t%d\t%d\t%d\t%s\t%.4f\t%.4f\t%.3f\t%.2e\t%s\n", s.m, s.n, s.k, s.bias, v.name,
                        t < 1e29f ? t : -1.f, tc, t < 1e29f ? tc / t : 0.f, ours_err, cublas_cell);
            if (t < best) best = t, best_name = v.name;
        }
        std::printf("BEST\t%d\t%d\t%d\t%d\t%s\t%.4f\t%.4f\t%.3f\n", s.m, s.n, s.k, s.bias, best_name, best, tc,
                    tc / best);
        std::fflush(stdout);
        total_cublas += tc;
        total_best += std::min(best, tc);
    }
    std::printf("# sum over shapes: cublas %.3f ms, best-of(ours,cublas) %.3f ms\n", total_cublas, total_best);
    return 0;
}
