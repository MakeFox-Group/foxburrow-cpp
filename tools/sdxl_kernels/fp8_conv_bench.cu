// fp8_conv_bench: SDXL UNet convolutions (NHWC), hand-written FP8 implicit GEMM
// (sdxl_fp8_gemm_kernels.cuh, CONV=1) against cuDNN's fastest fp16 algorithm.
// Shapes file: "batch h w cin cout ks stride" per line. Correctness: every variant against an
// exact double reference of the same e4m3 operands on sampled outputs (cuDNN's fp16 operands
// differ, so it is timed, not compared).
//
// nvcc -O3 -std=c++20 -arch=sm_89 fp8_conv_bench.cu -o fp8_conv_bench -lcudnn
// fp8_conv_bench <cuda index> <shapes file> [plain|residual] [cudnn 1|0] [fp8|int8] [up]
//   up: the Upsample's convolution (nearest upsampling in the taps' addressing); shape lines
//   "batch h w cin cout ks stride uh uw" with h w the source, uh uw the upsampled grid.
//   int8: s8 operands on the same kernels (launch_int8_conv), checked exactly as fp8.
//   residual: the Residual epilogue (+ R, the output's shape), as a ResBlock's second
//   convolution takes its skip; cudnn 0: no cuDNN timing (a census for the table only).
#include "../../src/sdxl_fp8_gemm_kernels.cuh"

#include <cuda_fp8.h>
#include <cudnn.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <random>
#include <sstream>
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
#define DNN(x)                                                                                  \
    do {                                                                                        \
        auto s_ = (x);                                                                          \
        if (s_ != CUDNN_STATUS_SUCCESS) {                                                       \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudnnGetErrorString(s_));    \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

static float time_ms(const std::function<void()>& run) {
    for (int i = 0; i < 3; ++i) run();
    CHECK(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    std::vector<float> v;
    for (int r = 0; r < 7; ++r) {
        cudaEventRecord(a);
        for (int i = 0; i < 10; ++i) run();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms;
        cudaEventElapsedTime(&ms, a, b);
        v.push_back(ms / 10);
    }
    std::sort(v.begin(), v.end());
    return v[3];
}

using Launch = std::function<cudaError_t(const uint8_t*, const uint8_t*, __half*, const __half*, const __half*,
                                         const float*, const float*, int, const sdxlk::ConvGeom&)>;
struct Variant {
    const char* name;
    Launch plain, residual, int8_plain, int8_residual;
};
template <int BM, int BN, int BK, int WM, int WN, int ST, int PR, int GR, int MB>
Variant variant(const char* name) {
    return {name,
            [](const uint8_t* A, const uint8_t* B, __half* D, const __half* bias, const __half*, const float* sa,
               const float* sb, int cout, const sdxlk::ConvGeom& g) {
                return sdxlk::launch_fp8_conv<BM, BN, BK, WM, WN, ST, sdxlk::kPlain, PR, GR, MB>(A, B, D, bias, nullptr,
                                                                                                sa, sb, cout, g, 0);
            },
            [](const uint8_t* A, const uint8_t* B, __half* D, const __half* bias, const __half* R, const float* sa,
               const float* sb, int cout, const sdxlk::ConvGeom& g) {
                return sdxlk::launch_fp8_conv<BM, BN, BK, WM, WN, ST, sdxlk::kResidual, PR, GR, MB>(A, B, D, bias, R,
                                                                                                   sa, sb, cout, g, 0);
            },
            [](const uint8_t* A, const uint8_t* B, __half* D, const __half* bias, const __half*, const float* sa,
               const float* sb, int cout, const sdxlk::ConvGeom& g) {
                return sdxlk::launch_int8_conv<BM, BN, BK, WM, WN, ST, sdxlk::kPlain, PR, GR, MB>(A, B, D, bias, nullptr,
                                                                                                 sa, sb, cout, g, 0);
            },
            [](const uint8_t* A, const uint8_t* B, __half* D, const __half* bias, const __half* R, const float* sa,
               const float* sb, int cout, const sdxlk::ConvGeom& g) {
                return sdxlk::launch_int8_conv<BM, BN, BK, WM, WN, ST, sdxlk::kResidual, PR, GR, MB>(A, B, D, bias, R,
                                                                                                    sa, sb, cout, g, 0);
            }};
}

// cuDNN's fastest fp16 NHWC forward (fp32 accumulate) within the burrow's 256 MiB workspace.
static float cudnn_best(cudnnHandle_t h, int n, int hh, int ww, int c, int k, int ks, int stride, int pad,
                        const __half* x, const __half* w, __half* y, void* ws, size_t ws_bytes) {
    cudnnTensorDescriptor_t xd, yd;
    cudnnFilterDescriptor_t wd;
    cudnnConvolutionDescriptor_t cd;
    DNN(cudnnCreateTensorDescriptor(&xd));
    DNN(cudnnCreateTensorDescriptor(&yd));
    DNN(cudnnCreateFilterDescriptor(&wd));
    DNN(cudnnCreateConvolutionDescriptor(&cd));
    DNN(cudnnSetTensor4dDescriptor(xd, CUDNN_TENSOR_NHWC, CUDNN_DATA_HALF, n, c, hh, ww));
    DNN(cudnnSetFilter4dDescriptor(wd, CUDNN_DATA_HALF, CUDNN_TENSOR_NHWC, k, c, ks, ks));
    DNN(cudnnSetConvolution2dDescriptor(cd, pad, pad, stride, stride, 1, 1, CUDNN_CROSS_CORRELATION,
                                        CUDNN_DATA_FLOAT));
    DNN(cudnnSetConvolutionMathType(cd, CUDNN_TENSOR_OP_MATH));
    int on, oc, oh, ow;
    DNN(cudnnGetConvolution2dForwardOutputDim(cd, xd, wd, &on, &oc, &oh, &ow));
    DNN(cudnnSetTensor4dDescriptor(yd, CUDNN_TENSOR_NHWC, CUDNN_DATA_HALF, on, oc, oh, ow));
    cudnnConvolutionFwdAlgoPerf_t perf[16];
    int found = 0;
    DNN(cudnnFindConvolutionForwardAlgorithmEx(h, xd, x, wd, w, cd, yd, y, 16, &found, perf, ws, ws_bytes));
    float best = 1e30f;
    const float alpha = 1.f, beta = 0.f;
    for (int i = 0; i < found; ++i) {
        if (perf[i].status != CUDNN_STATUS_SUCCESS || perf[i].memory > ws_bytes) continue;
        const auto algo = perf[i].algo;
        best = std::min(best, time_ms([&] {
            cudnnConvolutionForward(h, &alpha, xd, x, wd, w, cd, algo, ws, ws_bytes, &beta, yd, y);
        }));
    }
    cudnnDestroyTensorDescriptor(xd);
    cudnnDestroyTensorDescriptor(yd);
    cudnnDestroyFilterDescriptor(wd);
    cudnnDestroyConvolutionDescriptor(cd);
    return best;
}

int main(int argc, char** argv) {
    const int dev = argc > 1 ? std::atoi(argv[1]) : 0;
    const char* shapes_file = argc > 2 ? argv[2] : "conv_shapes.txt";
    const bool residual = argc > 3 && std::string(argv[3]) == "residual";
    const bool up = argc > 6 && std::string(argv[6]) == "up";
    const bool with_cudnn = (argc > 4 ? std::atoi(argv[4]) != 0 : true) && !up;
    const bool int8 = argc > 5 && std::string(argv[5]) == "int8";   // s8 operands (launch_int8_conv)
    // up: the Upsample's convolution -- nearest upsampling folded into the taps' addressing
    // (ConvGeom uh/uw/sh/sw, as sdxl_fp8::conv sets it). Shape lines carry two more fields,
    // "... uh uw", the upsampled grid; h w are the source. Output lines print uh uw in h w's
    // place (the grid the convolution runs over, as M is computed from); no cuDNN (`up` is
    // read above, with the cuDNN flag).
    CHECK(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    std::printf("# %s sm%d%d x%d\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    const std::vector<Variant> variants = {
#define V(BM, BN, BK, WM, WN, ST, PR, GR, MB)                                                               \
    variant<BM, BN, BK, WM, WN, ST, PR, GR, MB>("t" #BM "x" #BN "_k" #BK "_w" #WM "x" #WN "_s" #ST "_p" #PR \
                                                "_g" #GR "_b" #MB),
#include "fp8_conv_variants.inc"
#undef V
    };

    struct Shape { int n, h, w, c, k, ks, stride, uh = 0, uw = 0; };
    std::vector<Shape> shapes;
    std::ifstream in(shapes_file);
    if (!in) {
        std::fprintf(stderr, "%s: cannot be read\n", shapes_file);
        return 1;
    }
    // One shape a line, exactly the mode's fields (7; 9 in up mode, the grid no smaller than
    // the source): a file of the other mode would otherwise be read out of step.
    int line_no = 0;
    for (std::string line; std::getline(in, line);) {
        ++line_no;
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        std::istringstream fields(line);
        std::vector<int> v;
        for (int x; fields >> x;) v.push_back(x);
        const size_t want = up ? 9 : 7;
        const bool positive = std::all_of(v.begin(), v.end(), [](int x) { return x > 0; });
        if (v.size() != want || !fields.eof() || !positive || v[5] % 2 == 0 ||
            (up && (v[7] < v[1] || v[8] < v[2]))) {
            std::fprintf(stderr, "%s:%d: want %zu positive integer fields, ks odd%s\n", shapes_file, line_no, want,
                         up ? " (batch h w cin cout ks stride uh uw, uh >= h, uw >= w)" : "");
            return 1;
        }
        Shape s{v[0], v[1], v[2], v[3], v[4], v[5], v[6]};
        if (up) s.uh = v[7], s.uw = v[8];
        shapes.push_back(s);
    }
    // The grid the taps index: the upsampled one in up mode.
    const auto grid_h = [&](const Shape& s) { return up ? s.uh : s.h; };
    const auto grid_w = [&](const Shape& s) { return up ? s.uw : s.w; };
    size_t max_x = 0, max_w = 0, max_y = 0;
    for (const auto& s : shapes) {
        const int oh = (grid_h(s) + 2 * (s.ks / 2) - s.ks) / s.stride + 1,
                  ow = (grid_w(s) + 2 * (s.ks / 2) - s.ks) / s.stride + 1;
        max_x = std::max(max_x, size_t(s.n) * s.h * s.w * s.c);
        max_w = std::max(max_w, size_t(s.k) * s.ks * s.ks * s.c);
        max_y = std::max(max_y, size_t(s.n) * oh * ow * s.k);
    }
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint8_t> hx(max_x), hw(max_w);   // e4m3 or s8 bytes
    std::vector<float> fx(max_x), fw(max_w);       // their values
    std::vector<__half> hx16(max_x), hw16(max_w);
    const auto byte = [&](float v, float* value) -> uint8_t {
        if (int8) {
            const int q = std::max(-127, std::min(127, static_cast<int>(std::lrint(v))));
            *value = static_cast<float>(q);
            return static_cast<uint8_t>(static_cast<int8_t>(q));
        }
        const __nv_fp8_e4m3 q(v);
        *value = float(q);
        return q.__x;
    };
    for (size_t i = 0; i < max_x; ++i) {
        hx[i] = byte(nd(rng) * (int8 ? 40.f : 1.f), &fx[i]);
        hx16[i] = __float2half(fx[i] / (int8 ? 40.f : 1.f));
    }
    for (size_t i = 0; i < max_w; ++i) {
        hw[i] = byte(nd(rng) * (int8 ? 40.f : 4.f), &fw[i]);
        hw16[i] = __float2half(fw[i] / (int8 ? 640.f : 64.f));
    }
    std::vector<float> hsb(4096);
    for (auto& v : hsb) v = 0.01f * (1.f + 0.5f * std::fabs(nd(rng)));
    std::vector<__half> hbias(4096);
    for (auto& v : hbias) v = __float2half(nd(rng) * 0.1f);
    std::vector<__half> hr(residual ? max_y : 0);
    for (auto& v : hr) v = __float2half(nd(rng));
    uint8_t *X, *W;
    __half *X16, *W16, *Y, *Y16, *bias, *R = nullptr;
    float *sa, *sb;
    void* ws;
    const size_t ws_bytes = size_t(256) << 20;
    CHECK(cudaMalloc(&X, max_x));
    CHECK(cudaMalloc(&W, max_w));
    CHECK(cudaMalloc(&X16, max_x * 2));
    CHECK(cudaMalloc(&W16, max_w * 2));
    CHECK(cudaMalloc(&Y, max_y * 2));
    CHECK(cudaMalloc(&Y16, max_y * 2));
    CHECK(cudaMalloc(&bias, hbias.size() * 2));
    CHECK(cudaMalloc(&sa, 4));
    CHECK(cudaMalloc(&sb, hsb.size() * 4));
    CHECK(cudaMalloc(&ws, ws_bytes));
    if (residual) {
        CHECK(cudaMalloc(&R, max_y * 2));
        CHECK(cudaMemcpy(R, hr.data(), max_y * 2, cudaMemcpyHostToDevice));
    }
    CHECK(cudaMemcpy(X, hx.data(), max_x, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(W, hw.data(), max_w, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(X16, hx16.data(), max_x * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(W16, hw16.data(), max_w * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(bias, hbias.data(), hbias.size() * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(sb, hsb.data(), hsb.size() * 4, cudaMemcpyHostToDevice));
    const float one = 1.f;
    CHECK(cudaMemcpy(sa, &one, 4, cudaMemcpyHostToDevice));
    cudnnHandle_t dnn;
    DNN(cudnnCreate(&dnn));

    std::vector<__half> got(max_y);

    std::printf("n\th\tw\tc\tk\tks\tstride\tvariant\tms\tcudnn_ms\tspeedup\trel_err\toutput_hash\n");
    double sum_dnn = 0, sum_best = 0;
    int no_variant = 0;
    for (const auto& s : shapes) {
        const int pad = s.ks / 2;
        sdxlk::ConvGeom g;
        g.batch = s.n; g.h = s.h; g.w = s.w; g.c = s.c; g.ks = s.ks; g.stride = s.stride; g.pad = pad;
        g.oh = (grid_h(s) + 2 * pad - s.ks) / s.stride + 1;
        g.ow = (grid_w(s) + 2 * pad - s.ks) / s.stride + 1;
        if (up) {
            // (PyTorch's nearest scale for a target size, as sdxl_fp8::conv computes it.)
            g.uh = s.uh;
            g.uw = s.uw;
            g.sh = static_cast<float>(s.h) / static_cast<float>(s.uh);
            g.sw = static_cast<float>(s.w) / static_cast<float>(s.uw);
        }
        const size_t ny = size_t(s.n) * g.oh * g.ow * s.k;
        const float t_dnn = with_cudnn
            ? cudnn_best(dnn, s.n, s.h, s.w, s.c, s.k, s.ks, s.stride, pad, X16, W16, Y16, ws, ws_bytes) : 0.f;
        // Exact reference on sampled outputs.
        std::uniform_int_distribution<size_t> pick(0, ny - 1);
        std::vector<size_t> at(1024);
        for (auto& i : at) i = pick(rng);
        std::vector<double> want(at.size());
        double scale = 0;
        for (size_t t = 0; t < at.size(); ++t) {
            const size_t idx = at[t];
            const int co = idx % s.k;
            const size_t pix = idx / s.k;
            const int ox = pix % g.ow, oy = (pix / g.ow) % g.oh, b = pix / (size_t(g.ow) * g.oh);
            double v = 0;
            for (int r = 0; r < s.ks; ++r)
                for (int q = 0; q < s.ks; ++q) {
                    int iy = oy * s.stride + r - pad, ix = ox * s.stride + q - pad;
                    if (iy < 0 || iy >= grid_h(s) || ix < 0 || ix >= grid_w(s)) continue;
                    if (up) {   // (the source pixel nearest upsampling repeats there, as the kernel finds it)
                        iy = std::min(static_cast<int>(std::floor(static_cast<float>(iy) * g.sh)), s.h - 1);
                        ix = std::min(static_cast<int>(std::floor(static_cast<float>(ix) * g.sw)), s.w - 1);
                    }
                    const float* xp = &fx[((size_t(b) * s.h + iy) * s.w + ix) * s.c];
                    const float* wp = &fw[((size_t(co) * s.ks + r) * s.ks + q) * s.c];
                    for (int c = 0; c < s.c; ++c) v += double(xp[c]) * wp[c];
                }
            want[t] = v * hsb[co] + __half2float(hbias[co]);
            if (residual) want[t] += __half2float(hr[idx]);
            scale = std::max(scale, std::fabs(want[t]));
        }
        float best = 1e30f;
        const char* best_name = "-";
        for (const auto& v : variants) {
            const auto& run = int8 ? (residual ? v.int8_residual : v.int8_plain) : (residual ? v.residual : v.plain);
            CHECK(cudaMemset(Y, 0, ny * 2));
            if (run(X, W, Y, bias, R, sa, sb, s.k, g) != cudaSuccess) {
                cudaGetLastError();
                continue;
            }
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaMemcpy(got.data(), Y, ny * 2, cudaMemcpyDeviceToHost));
            double err = 0;
            for (size_t t = 0; t < at.size(); ++t)
                err = std::max(err, std::fabs(double(__half2float(got[at[t]])) - want[t]));
            const double rel = err / std::max(scale, 1e-9);
            // FNV-1a of every output byte: two builds of the kernel give the same bytes exactly
            // when this column agrees.
            std::uint64_t hash = 1469598103934665603ull;
            const auto* bytes = reinterpret_cast<const uint8_t*>(got.data());
            for (size_t i = 0; i < ny * 2; ++i) hash = (hash ^ bytes[i]) * 1099511628211ull;
            float ms = -1.f;
            if (rel < 2e-3) ms = time_ms([&] { run(X, W, Y, bias, R, sa, sb, s.k, g); });
            std::printf("%d\t%d\t%d\t%d\t%d\t%d\t%d\t%s\t%.4f\t%.4f\t%.3f\t%.2e\t%016llx\n", s.n, grid_h(s),
                        grid_w(s), s.c, s.k, s.ks, s.stride, v.name, ms, t_dnn,
                        ms > 0 && t_dnn > 0 ? t_dnn / ms : 0.f, rel, static_cast<unsigned long long>(hash));
            if (ms > 0 && ms < best) best = ms, best_name = v.name;
        }
        // (Without cuDNN timing the speedup is "-", not 0.)
        char speedup[32] = "-";
        if (with_cudnn) std::snprintf(speedup, sizeof speedup, "%.3f", t_dnn / best);
        std::printf("BEST\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%s\t%.4f\t%.4f\t%s\n", s.n, grid_h(s), grid_w(s), s.c, s.k,
                    s.ks, s.stride, best_name, best, t_dnn, speedup);
        std::fflush(stdout);
        sum_dnn += t_dnn;
        // (A shape no variant passed: counted apart, not as its 1e30 sentinel.)
        if (best_name[0] == '-' && !with_cudnn)
            ++no_variant;
        else
            sum_best += with_cudnn ? std::min(best, t_dnn) : best;
    }
    if (with_cudnn)
        std::printf("# sum: cudnn fp16 %.3f ms, best-of(fp8 ours, cudnn) %.3f ms\n", sum_dnn, sum_best);
    else
        std::printf("# sum: best of ours %.3f ms (no cuDNN timing); %d shapes with no passing variant\n",
                    sum_best, no_variant);
    return 0;
}
