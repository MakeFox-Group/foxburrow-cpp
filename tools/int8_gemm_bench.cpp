// int8_gemm_bench — the INT8 ConvRot linear's two GEMMs on one card, end to end, on a
// shape list ("M N K" per line): cuBLASLt's (at::_int_mm into an s32 [M, N], then the
// rescale kernel) against the hand-written s8 kernel (sdxl_fp8::gemm, which scales and
// stores fp16 in its epilogue). Both start from the same fp16 activation and include the
// rotation and row quantisation, timed separately as well. The two outputs are compared.
//
// int8_gemm_bench <cuda index> <shapes file>
// Output: M N K | quantise ms | cuBLASLt ms | hand-written ms | speedup | T-ops/s each | max |diff|

#include "foxburrow/card_lock.hpp"
#include "foxburrow/int8_convrot.hpp"
#include "foxburrow/sdxl_fp8_gemm.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <vector>

namespace {

double median_ms(const torch::Device& device, const std::function<void()>& run) {
    for (int i = 0; i < 3; ++i) run();
    torch::cuda::synchronize(device.index());
    std::vector<double> times;
    for (int i = 0; i < 9; ++i) {
        const auto start = std::chrono::steady_clock::now();
        run();
        torch::cuda::synchronize(device.index());
        times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: int8_gemm_bench <cuda index> <shapes file>\n");
        return 2;
    }
    const torch::Device device(torch::kCUDA, static_cast<c10::DeviceIndex>(std::atoi(argv[1])));
    foxburrow::hold_card_for_tool(device.index());   // (one process per card, before its first context)
    torch::NoGradGuard no_grad;
    std::ifstream in(argv[2]);
    if (!in) {
        std::fprintf(stderr, "cannot read %s\n", argv[2]);
        return 2;
    }
    std::printf("M\tN\tK\tquantise_ms\tcublas_ms\thand_ms\tspeedup\tcublas_tops\thand_tops\tmax_diff\tout_scale\n");
    double total_cublas = 0, total_hand = 0;
    for (int64_t m, n, k; in >> m >> n >> k;) {
        torch::manual_seed(7);
        const auto x = torch::randn({m, k}, torch::TensorOptions().device(device).dtype(torch::kHalf));
        const auto weight = torch::randint(-127, 128, {n, k}, torch::TensorOptions().device(device).dtype(torch::kInt8));
        const auto weight_scale =
            (torch::rand({n, 1}, torch::TensorOptions().device(device).dtype(torch::kFloat32)) + 0.5) * (0.02 / 127);
        const auto transposed = foxburrow::int8cr::int8_convrot_transposed(weight);
        const auto column_scale = weight_scale.reshape({-1}).contiguous();
        const torch::Tensor none;

        torch::Tensor by_cublas, by_hand = torch::empty({m, n}, x.options());
        const double quantise = median_ms(device, [&] { foxburrow::int8cr::rotate_and_quantize_rows(x); });
        const double cublas = median_ms(device, [&] {
            by_cublas = foxburrow::int8cr::int8_convrot_linear(x, transposed, weight_scale, none,
                                                              foxburrow::int8cr::kGroupSize, true);
        });
        bool ran = true;
        const double hand = median_ms(device, [&] {
            const auto rows = foxburrow::int8cr::rotate_and_quantize_rows(x);
            ran = ran && foxburrow::sdxl_fp8::gemm(rows.first, weight, rows.second.reshape({-1}).contiguous(),
                                                   column_scale, none, none, foxburrow::sdxl_fp8::Epilogue::Plain,
                                                   by_hand);
        });
        if (!ran) {
            std::printf("%lld\t%lld\t%lld\t%.3f\t%.3f\t(the hand-written kernel does not cover this shape)\n",
                        static_cast<long long>(m), static_cast<long long>(n), static_cast<long long>(k), quantise, cublas);
            continue;
        }
        const double diff = (by_cublas.to(torch::kFloat32) - by_hand.to(torch::kFloat32)).abs().max().item<double>();
        const double scale = by_cublas.to(torch::kFloat32).abs().max().item<double>();
        const double tops = 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k) / 1e12;
        std::printf("%lld\t%lld\t%lld\t%.3f\t%.3f\t%.3f\t%.2f\t%.1f\t%.1f\t%.4g\t%.4g\n", static_cast<long long>(m),
                    static_cast<long long>(n), static_cast<long long>(k), quantise, cublas, hand, cublas / hand,
                    tops / (cublas / 1e3), tops / (hand / 1e3), diff, scale);
        total_cublas += cublas;
        total_hand += hand;
    }
    std::printf("# total cuBLASLt %.2f ms, hand-written %.2f ms\n", total_cublas, total_hand);
    return 0;
}
