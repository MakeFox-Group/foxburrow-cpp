// fp8_geglu_bench: SDXL's feed-forward input stage, two ways, on every GEGLU shape in a
// census file ("M N K bias" where N = 2W is the projection width):
//   today:  cuBLASLt's best FP8 GEMM -> fp16 [M, 2W] -> geglu_kernel (fused_norm.cu) -> [M, W]
//   fused:  every kGeglu variant of fp8_gemm.cuh (weights interleaved) -> [M, W] directly
// Correctness: the fused output must equal, BYTE FOR BYTE, the same variant's plain GEMM
// followed by geglu_kernel's arithmetic -- the fusion moves no rounding.
//
// nvcc -O3 -std=c++20 -arch=sm_89 fp8_geglu_bench.cu -o fp8_geglu_bench -lcublasLt
// fp8_geglu_bench <cuda index> <shapes file>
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
#include <vector>

#define CHECK(x)                                                                            \
    do {                                                                                    \
        auto e_ = (x);                                                                      \
        if (e_ != cudaSuccess) {                                                            \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

// geglu_kernel from fused_norm.cu, verbatim arithmetic and launch shape (256 threads,
// grid-stride, <= 65535 blocks), on the standard [value W | gate W] layout.
__global__ void geglu_kernel(const __half* __restrict__ h, __half* __restrict__ out, long long total, int width) {
    const long long stride = static_cast<long long>(blockDim.x) * gridDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
        const long long row = i / width;
        const long long source = row * width + i;
        const float value = __half2float(h[source]);
        const float gate = __half2float(h[source + width]);
        constexpr float alpha = 0.70710678118654752440f;
        const __half activated = __float2half_rn(gate * 0.5f * (1.f + erff(gate * alpha)));
        out[i] = __float2half_rn(value * __half2float(activated));
    }
}
// The same arithmetic on the interleaved layout the fused variants use (reference only).
__global__ void geglu_interleaved_ref(const __half* __restrict__ h, __half* __restrict__ out, int M, int W) {
    const long long total = static_cast<long long>(M) * W;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += static_cast<long long>(blockDim.x) * gridDim.x) {
        const long long row = i / W;
        const int o = static_cast<int>(i % W);
        const int pair = o / sdxlk::kGegluGroup, j = o % sdxlk::kGegluGroup;
        const __half* r = h + row * 2LL * W + pair * 2 * sdxlk::kGegluGroup + j;
        out[i] = sdxlk::geglu_value(r[0], r[sdxlk::kGegluGroup]);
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
    std::sort(v.begin(), v.end());
    return v[3];
}

using Launch = std::function<cudaError_t(const uint8_t*, const uint8_t*, __half*, const __half*, const float*, int,
                                         int, int)>;
struct Variant {
    const char* name;
    Launch plain, fused;
};
template <int BM, int BN, int BK, int WM, int WN, int ST, int PR, int GR, int MB>
Variant variant(const char* name) {
    return {name,
            [](const uint8_t* A, const uint8_t* B, __half* D, const __half* bias, const float* one, int M, int N,
               int K) {
                return sdxlk::launch_fp8_gemm<BM, BN, BK, WM, WN, ST, sdxlk::kPlain, PR, GR, MB>(
                    A, B, D, bias, nullptr, one, one, M, N, K, 0);
            },
            [](const uint8_t* A, const uint8_t* B, __half* D, const __half* bias, const float* one, int M, int N,
               int K) {
                return sdxlk::launch_fp8_gemm<BM, BN, BK, WM, WN, ST, sdxlk::kGeglu, PR, GR, MB>(
                    A, B, D, bias, nullptr, one, one, M, N, K, 0);
            }};
}

// cuBLASLt's best FP8 GEMM with bias into fp16, timed.
static float cublas_best(cublasLtHandle_t h, const uint8_t* A, const uint8_t* B, __half* D, const __half* bias,
                         int M, int N, int K) {
    cublasLtMatmulDesc_t desc;
    cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
    const cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
    const cudaDataType_t bt = CUDA_R_16F;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof(bt));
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
    for (int i = 0; i < found; ++i) {
        if (r[i].state != CUBLAS_STATUS_SUCCESS) continue;
        if (cublasLtMatmul(h, desc, &alpha, B, la, A, lb, &beta, D, lc, D, lc, &r[i].algo, nullptr, 0, 0) !=
            CUBLAS_STATUS_SUCCESS)
            continue;
        best = std::min(best, time_ms([&] {
            cublasLtMatmul(h, desc, &alpha, B, la, A, lb, &beta, D, lc, D, lc, &r[i].algo, nullptr, 0, 0);
        }));
    }
    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(la);
    cublasLtMatrixLayoutDestroy(lb);
    cublasLtMatrixLayoutDestroy(lc);
    cublasLtMatmulDescDestroy(desc);
    return best;
}

int main(int argc, char** argv) {
    const int dev = argc > 1 ? std::atoi(argv[1]) : 0;
    const char* shapes_file = argc > 2 ? argv[2] : "geglu_shapes.txt";
    CHECK(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    std::printf("# %s sm%d%d x%d\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    const std::vector<Variant> variants = {
#define V(BM, BN, BK, WM, WN, ST, PR, GR, MB)                                                               \
    variant<BM, BN, BK, WM, WN, ST, PR, GR, MB>("t" #BM "x" #BN "_k" #BK "_w" #WM "x" #WN "_s" #ST "_p" #PR \
                                                "_g" #GR "_b" #MB),
#include "fp8_geglu_variants.inc"
#undef V
    };

    struct Shape { int m, n, k, bias; };
    std::vector<Shape> shapes;
    std::ifstream in(shapes_file);
    for (Shape s; in >> s.m >> s.n >> s.k >> s.bias;) shapes.push_back(s);
    size_t max_a = 0, max_b = 0, max_d = 0;
    for (const auto& s : shapes) {
        max_a = std::max(max_a, size_t(s.m) * s.k);
        max_b = std::max(max_b, size_t(s.n) * s.k);
        max_d = std::max(max_d, size_t(s.m) * s.n);
    }
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<__nv_fp8_e4m3> ha(max_a), hb(max_b);
    for (auto& x : ha) x = __nv_fp8_e4m3(nd(rng));
    for (auto& x : hb) x = __nv_fp8_e4m3(nd(rng) * 0.04f);
    std::vector<__half> hbias(20480);
    for (auto& x : hbias) x = __float2half(nd(rng) * 0.1f);
    uint8_t *A, *B;
    __half *H, *O, *Oref, *bias;
    float* one;
    CHECK(cudaMalloc(&A, max_a));
    CHECK(cudaMalloc(&B, max_b));
    CHECK(cudaMalloc(&H, max_d * 2));
    CHECK(cudaMalloc(&O, max_d));       // [M, W] fp16 = max_d/2 halves = max_d bytes
    CHECK(cudaMalloc(&Oref, max_d));
    CHECK(cudaMalloc(&bias, hbias.size() * 2));
    CHECK(cudaMalloc(&one, 4));
    CHECK(cudaMemcpy(A, ha.data(), max_a, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(B, hb.data(), max_b, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(bias, hbias.data(), hbias.size() * 2, cudaMemcpyHostToDevice));
    const float f1 = 1.f;
    CHECK(cudaMemcpy(one, &f1, 4, cudaMemcpyHostToDevice));
    cublasLtHandle_t lt;
    cublasLtCreate(&lt);

    std::vector<uint8_t> got(max_d), ref(max_d);
    double sum_today = 0, sum_fused = 0;
    std::printf("M\tN\tK\tvariant\tfused_ms\ttoday_ms\tspeedup\tidentical\n");
    for (const auto& s : shapes) {
        const int W = s.n / 2;
        const long long outs = static_cast<long long>(s.m) * W;
        const int geglu_blocks = static_cast<int>(std::min<long long>((outs + 255) / 256, 65535));
        // Today: the best cuBLAS GEMM, then geglu_kernel as fused_norm.cu launches it.
        const float t_gemm = cublas_best(lt, A, B, H, bias, s.m, s.n, s.k);
        const float t_geglu = time_ms([&] { geglu_kernel<<<geglu_blocks, 256>>>(H, O, outs, W); });
        const float today = t_gemm + t_geglu;
        float best = 1e30f;
        const char* best_name = "-";
        for (const auto& v : variants) {
            // Reference: the same variant's plain GEMM, then geglu's arithmetic on the interleaved rows.
            if (v.plain(A, B, H, bias, one, s.m, s.n, s.k) != cudaSuccess) continue;
            geglu_interleaved_ref<<<geglu_blocks, 256>>>(H, Oref, s.m, W);
            CHECK(cudaMemset(O, 0xff, outs * 2));
            if (v.fused(A, B, O, bias, one, s.m, s.n, s.k) != cudaSuccess) continue;
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaMemcpy(got.data(), O, outs * 2, cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(ref.data(), Oref, outs * 2, cudaMemcpyDeviceToHost));
            const bool same = std::memcmp(got.data(), ref.data(), outs * 2) == 0;
            float t = 1e30f;
            if (same) t = time_ms([&] { v.fused(A, B, O, bias, one, s.m, s.n, s.k); });
            std::printf("%d\t%d\t%d\t%s\t%.4f\t%.4f\t%.3f\t%s\n", s.m, s.n, s.k, v.name, same ? t : -1.f, today,
                        same ? today / t : 0.f, same ? "yes" : "NO");
            if (t < best) best = t, best_name = v.name;
        }
        std::printf("BEST\t%d\t%d\t%d\t%s\t%.4f\ttoday %.4f (gemm %.4f + geglu %.4f)\t%.3f\n", s.m, s.n, s.k,
                    best_name, best, today, t_gemm, t_geglu, today / best);
        std::fflush(stdout);
        sum_today += today;
        sum_fused += std::min(best, today);
    }
    std::printf("# sum: today %.3f ms, fused %.3f ms\n", sum_today, sum_fused);
    return 0;
}
