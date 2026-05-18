// H→D bandwidth micro-benchmark.
// Allocates a pinned host buffer, copies it to GPU, reports throughput.

#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>

int main(int argc, char** argv) {
    spdlog::set_pattern("[%H:%M:%S.%e] [%^%l%$] %v");

    int device = argc >= 2 ? std::atoi(argv[1]) : 0;
    std::size_t mb = argc >= 3 ? std::atoll(argv[2]) : 5120;  // 5 GiB
    std::size_t bytes = mb * 1024 * 1024;

    cudaSetDevice(device);

    int devices = 0;
    cudaGetDeviceCount(&devices);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, device);
    spdlog::info("device {}: {} (PCIe Gen{} x{})",
                 device, prop.name, prop.pciBusID ? 4 : 4, prop.pciDeviceID ? 16 : 16);

    void* gpu = nullptr;
    if (cudaMalloc(&gpu, bytes) != cudaSuccess) {
        spdlog::error("cudaMalloc {} bytes failed", bytes);
        return 1;
    }

    auto bench = [&](const char* label, void* host, std::size_t b) {
        cudaDeviceSynchronize();
        auto t0 = std::chrono::steady_clock::now();
        cudaMemcpy(gpu, host, b, cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();
        auto t1 = std::chrono::steady_clock::now();
        double s = std::chrono::duration<double>(t1 - t0).count();
        spdlog::info("{}: {:.2f} GiB in {:.3f}s = {:.2f} GiB/s",
                     label, b / (1024.0 * 1024.0 * 1024.0), s,
                     (b / (1024.0 * 1024.0 * 1024.0)) / s);
    };

    // Pageable
    {
        void* host_pageable = std::malloc(bytes);
        std::memset(host_pageable, 0x42, bytes);
        bench("pageable", host_pageable, bytes);
        std::free(host_pageable);
    }

    // Pinned (cudaHostAlloc)
    {
        void* host_pinned = nullptr;
        if (cudaHostAlloc(&host_pinned, bytes, cudaHostAllocPortable) == cudaSuccess) {
            std::memset(host_pinned, 0x42, bytes);
            bench("cudaHostAlloc-portable", host_pinned, bytes);

            // Also benchmark cudaMemcpyAsync to confirm async path bandwidth.
            cudaStream_t s;
            cudaStreamCreate(&s);
            cudaDeviceSynchronize();
            auto t0 = std::chrono::steady_clock::now();
            cudaMemcpyAsync(gpu, host_pinned, bytes, cudaMemcpyHostToDevice, s);
            cudaStreamSynchronize(s);
            auto t1 = std::chrono::steady_clock::now();
            double secs = std::chrono::duration<double>(t1 - t0).count();
            spdlog::info("cudaMemcpyAsync-stream: {:.2f} GiB in {:.3f}s = {:.2f} GiB/s",
                         bytes / (1024.0 * 1024.0 * 1024.0), secs,
                         (bytes / (1024.0 * 1024.0 * 1024.0)) / secs);

            // Many small copies to test launch latency.
            const std::size_t small_count = 1680;
            const std::size_t small_bytes = bytes / small_count;
            cudaDeviceSynchronize();
            t0 = std::chrono::steady_clock::now();
            for (std::size_t i = 0; i < small_count; ++i) {
                cudaMemcpyAsync(
                    static_cast<char*>(gpu) + i * small_bytes,
                    static_cast<char*>(host_pinned) + i * small_bytes,
                    small_bytes, cudaMemcpyHostToDevice, s);
            }
            cudaStreamSynchronize(s);
            t1 = std::chrono::steady_clock::now();
            secs = std::chrono::duration<double>(t1 - t0).count();
            spdlog::info("{} small async copies ({:.2f} MiB each): {:.3f}s = {:.2f} GiB/s",
                         small_count, small_bytes / (1024.0 * 1024.0), secs,
                         (bytes / (1024.0 * 1024.0 * 1024.0)) / secs);

            cudaStreamDestroy(s);
            cudaFreeHost(host_pinned);
        } else {
            spdlog::warn("cudaHostAlloc failed");
        }
    }

    cudaFree(gpu);
    return 0;
}
