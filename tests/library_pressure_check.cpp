#include "foxburrow/card_lock.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/cuda_arena.hpp"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <boost/property_tree/ini_parser.hpp>
#include <cuda.h>
#include <torch/torch.h>
#include <iostream>

namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
void snapshot(const char* phase, fb::Arena& arena) {
    std::size_t free = 0, total = 0;
    const auto status = cudaMemGetInfo(&free, &total);
    const auto stats = arena.space_stats();
    std::cout << phase << " driver_status=" << static_cast<int>(status)
              << " free_mib=" << (free >> 20) << " owned_mib=" << (stats.physical >> 20)
              << " available_mib=" << (stats.available_bytes() >> 20) << std::endl;
}
}
int main(int argc, char** argv) {
    if (argc != 3 || std::string(argv[1]) != "--config") return 2;
    try {
        torch::NoGradGuard no_grad;
        boost::property_tree::ptree config;
        boost::property_tree::read_ini(argv[2], config);
        torch::set_num_threads(config.get<int>("pressure.cpu_threads"));
        require(cuLogsRegisterCallback([](void*, CUlogLevel, char* message, std::size_t length) noexcept {
            // No CUDA calls inside this callback.
            try { std::cerr << "[cuda-driver] " << std::string_view(message, length) << std::endl; }
            catch (...) {}
        }, nullptr, nullptr) == CUDA_SUCCESS, "cannot register driver error log");
        const int device = config.get<int>("pressure.device");
        foxburrow::hold_card(device);   // (one process per card, before the first context on it)
        const bool prime = config.get<bool>("pressure.prime");
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
        const auto stream = c10::cuda::getStreamFromPool(false, device);
        c10::cuda::CUDAStreamGuard stream_guard(stream);
        fb::FbCudaAllocator::install(fb::AllocatorMode::Own);
        fb::FbCudaAllocator::set_serve_weights(true);
        fb::Arena::CarveRequest request;
        request.capacity = config.get<std::size_t>("pressure.arena_mib") << 20;
        request.lanes = 1;
        request.lane_band = request.job_band = request.workspace = request.pool_reserve = std::size_t(16) << 20;
        for (const auto& result : fb::FbCudaAllocator::carve_all(request, {device}))
            require(result.ok, "cannot carve arena");
        auto& arena = *fb::FbCudaAllocator::instance().arena(device);
        const auto options = torch::TensorOptions().device(torch::Device(torch::kCUDA, device)).dtype(torch::kHalf);
        {
            fb::AllocOwnerScope owner("library boot");
            fb::LifetimeScope lifetime(fb::Lifetime::Workspace);
            (void)at::cuda::getCurrentCUDABlasHandle();
            (void)at::cuda::getCUDABlasLtWorkspace();
            auto small = torch::ones({16, 16}, options);
            auto result = small.matmul(small);
            stream.synchronize();
        }
        fb::AllocOwnerScope owner("library pressure check");
        fb::LifetimeScope lifetime(fb::Lifetime::Job);
        const auto m = config.get<int64_t>("pressure.m");
        const auto n = config.get<int64_t>("pressure.n");
        const auto k = config.get<int64_t>("pressure.k");
        const auto heads = config.get<int64_t>("pressure.heads");
        const auto tokens = config.get<int64_t>("pressure.tokens");
        const auto head_dim = config.get<int64_t>("pressure.head_dim");
        require(std::min({m, n, k, heads, tokens, head_dim}) > 0, "invalid geometry");
        auto input = torch::full({m, k}, 0.125, options);
        auto weight = torch::full({n, k}, 0.125, options);
        auto bias = torch::full({n}, 0.25, options);
        const auto attention_options = options.dtype(torch::kBFloat16);
        auto q = torch::full({1, heads, tokens, head_dim}, 0.125, attention_options);
        auto key = torch::full_like(q, 0.125);
        auto value = torch::full_like(q, 0.125);
        auto linear = [&] { return at::linear(input, weight, bias); };
        auto attention = [&] { return torch::scaled_dot_product_attention(q, key, value); };
        if (prime) {
            auto a = linear();
            auto b = attention();
            stream.synchronize();
        }
        stream.synchronize();
        (void)arena.settle_pending();
        // The same one-time boot measurement as the daemon. Runtime occupancy
        // below uses the internal ledger; driver-free snapshots are telemetry.
        std::size_t free = 0, total = 0;
        require(cudaMemGetInfo(&free, &total) == cudaSuccess, "cannot measure boot capacity");
        arena.seal_boot_budget(std::min(total, free + arena.space_stats().physical));
        snapshot(prime ? "primed boot" : "cold boot", arena);
        const auto output_bytes = static_cast<std::size_t>(std::max(m * n, heads * tokens * head_dim)) * 2;
        const auto available = arena.space_stats().available_bytes();
        const auto slack = config.get<std::size_t>("pressure.slack_mib") << 20;
        require(available > output_bytes + slack, "configured operations do not fit arena");
        auto occupancy = torch::empty({static_cast<int64_t>(available - output_bytes - slack)}, options.dtype(torch::kUInt8));
        snapshot("occupied", arena);
        auto a = linear();
        stream.synchronize();
        snapshot("linear complete", arena);
        // Release the completed first output before allocating the next. The
        // arena reuses its physical pages, keeping pressure at each launch.
        const auto a_cpu = a.to(torch::kCPU).to(torch::kFloat32);
        a = torch::Tensor{};
        (void)arena.settle_pending();
        auto b = attention();
        stream.synchronize();
        snapshot("attention complete", arena);
        // Compare on CPU so validation introduces no additional GPU scratch.
        const auto b_cpu = b.to(torch::kCPU).to(torch::kFloat32);
        require(a_cpu.eq(k * 0.015625 + 0.25).all().item<bool>(), "incorrect linear result");
        require(b_cpu.eq(0.125).all().item<bool>(), "incorrect attention result");
        std::cout << "library pressure check: PASS" << std::endl;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
