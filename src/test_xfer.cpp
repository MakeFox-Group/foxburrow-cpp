// test_xfer — measures cross-GPU tensor transfer cost.
//
// No NVLink on this box: cuda:0 ↔ cuda:1 transfers route through host
// pinned RAM (two PCIe hops). We benchmark a range of payload sizes that
// match the actual tensors moved in a split-pipeline SDXL request:
//
//   ~0.5 MB — latent at 1024² fp16 (1×4×128×128)
//   ~1.2 MB — latent at 1536² fp16 (1×4×192×192)
//   ~6 MB   — decoded image 1024² fp16
//   ~14 MB  — decoded image 1536² fp16
//   ~25 MB  — upscaled image 2048² fp16
//   ~96 MB  — upscaled image 4096² fp16
//
// Each size is run after a 3-iter warmup with N timed iterations.
// Reports per-direction wall-clock latency, plus effective bandwidth.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>
#include <torch/torch.h>

#include <chrono>
#include <cstdio>
#include <vector>

namespace {
double ms(std::chrono::steady_clock::time_point a,
          std::chrono::steady_clock::time_point b)
{
    return std::chrono::duration<double, std::milli>(b - a).count();
}
}  // namespace

int main() {
    spdlog::set_pattern("[%H:%M:%S.%e] [%^%l%$] %v");
    if (!torch::cuda::is_available() || torch::cuda::device_count() < 2) {
        std::fprintf(stderr, "need >=2 CUDA devices\n");
        return 1;
    }
    const int N0 = 0, N1 = 1;

    // P2P probe — tells us whether transfers will go GPU→GPU directly or
    // bounce through host pinned RAM.
    int can_p2p_01 = 0, can_p2p_10 = 0;
    cudaDeviceCanAccessPeer(&can_p2p_01, N0, N1);
    cudaDeviceCanAccessPeer(&can_p2p_10, N1, N0);
    std::printf("CUDA P2P  cuda:0 → cuda:1: %s\n", can_p2p_01 ? "yes" : "NO (host staging)");
    std::printf("CUDA P2P  cuda:1 → cuda:0: %s\n", can_p2p_10 ? "yes" : "NO (host staging)");
    cudaDeviceProp p0, p1;
    cudaGetDeviceProperties(&p0, N0); cudaGetDeviceProperties(&p1, N1);
    std::printf("cuda:0  %s  (PCIe gen=%d width=x%d)\n", p0.name,
                p0.pciDomainID, p0.pciDeviceID);
    std::printf("cuda:1  %s  (PCIe gen=%d width=x%d)\n", p1.name,
                p1.pciDomainID, p1.pciDeviceID);
    std::printf("\n");

    torch::Device d0(torch::kCUDA, N0);
    torch::Device d1(torch::kCUDA, N1);

    struct Case { std::string label; std::vector<int64_t> shape; };
    const std::vector<Case> cases = {
        {"latent 128² (1×4×128×128)",  {1, 4, 128, 128}},
        {"latent 192² (1×4×192×192)",  {1, 4, 192, 192}},
        {"image  1024² (1×3×1024×1024)", {1, 3, 1024, 1024}},
        {"image  1536² (1×3×1536×1536)", {1, 3, 1536, 1536}},
        {"image  2048² (1×3×2048×2048)", {1, 3, 2048, 2048}},
        {"image  4096² (1×3×4096×4096)", {1, 3, 4096, 4096}},
    };

    auto bench_dir = [](torch::Tensor src, torch::Device dst, int N) {
        // Warmup.
        for (int i = 0; i < 3; ++i) {
            auto t = src.to(dst, /*non_blocking=*/true);
            torch::cuda::synchronize(dst.index());
        }
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < N; ++i) {
            auto t = src.to(dst, /*non_blocking=*/true);
            torch::cuda::synchronize(dst.index());   // wait per-iter for honest wall-clock
        }
        return ms(t0, std::chrono::steady_clock::now()) / N;
    };

    std::printf("%-32s %10s %10s %10s %10s %10s\n",
                "shape", "MB", "0→1 ms", "0→1 MB/s", "1→0 ms", "1→0 MB/s");
    std::printf("---------------------------------------------------------------------------------------\n");
    for (const auto& c : cases) {
        c10::cuda::CUDAGuard g(d0);
        auto src0 = torch::empty(c.shape,
            torch::TensorOptions().dtype(torch::kHalf).device(d0));
        c10::cuda::CUDAGuard g1(d1);
        auto src1 = torch::empty(c.shape,
            torch::TensorOptions().dtype(torch::kHalf).device(d1));
        const std::size_t bytes = static_cast<std::size_t>(src0.numel()) * 2;
        const double mb = bytes / (1024.0 * 1024.0);

        // Bigger payloads are slow — fewer iters.
        const int N = (mb > 50) ? 5 : (mb > 5 ? 10 : 20);
        const double ms01 = bench_dir(src0, d1, N);
        const double ms10 = bench_dir(src1, d0, N);
        const double bw01 = mb / (ms01 / 1000.0);
        const double bw10 = mb / (ms10 / 1000.0);
        std::printf("%-32s %10.3f %10.3f %10.0f %10.3f %10.0f\n",
                    c.label.c_str(), mb, ms01, bw01, ms10, bw10);
    }
    return 0;
}
