#include "foxburrow/card_lock.hpp"
#include "foxburrow/nvfp4_native.hpp"
#include "foxburrow/nvfp4.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/cuda_arena.hpp"
#include <ATen/cuda/detail/BLASConstants.h>
#include <boost/property_tree/ini_parser.hpp>
#include <c10/cuda/CUDAGuard.h>
#include <barrier>
#include <future>
#include <iostream>
#include <sstream>

namespace {
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
struct Shape { int64_t m, n, k; };
void inspect_library_scalars(const std::vector<int>& devices) {
    // Inspect pointer ownership only. Never launch a kernel through the foreign
    // addresses: the production NVFP4 path no longer uses these helpers.
    for (const int device : devices) {
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
        for (auto* pointer : {at::cuda::detail::get_user_alpha_ptr(), at::cuda::detail::get_cublas_device_zero()}) {
            cudaPointerAttributes attributes{};
            require(cudaPointerGetAttributes(&attributes, pointer) == cudaSuccess, "cannot inspect library scalar owner");
            std::cout << "library scalar: requested cuda:" << device << " owner cuda:" << attributes.device
                      << " address=" << pointer << '\n';
        }
    }
}
torch::Tensor decode_reference(const torch::Tensor& packed, const torch::Tensor& scales,
                               float global, bool blocked) {
    const auto raw = packed.to(torch::kCPU).contiguous();
    const auto scale = scales.to(torch::kFloat32).to(torch::kCPU).contiguous();
    const int64_t rows = raw.size(0), columns = raw.size(1) * 2;
    auto decoded = torch::empty({rows, columns}, torch::kFloat32);
    const auto* bytes = raw.data_ptr<std::uint8_t>();
    const auto* factors = scale.data_ptr<float>();
    auto* output = decoded.data_ptr<float>();
    constexpr float grid[] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const int64_t scale_columns = (columns / 16 + 3) / 4 * 4;
    for (int64_t row = 0; row < rows; ++row) for (int64_t col = 0; col < columns; ++col) {
        const auto byte = bytes[row * (columns / 2) + col / 2];
        const int code = col % 2 ? byte & 15 : byte >> 4;
        const int64_t block = col / 16;
        const auto index = blocked ? (row / 128) * scale_columns * 128 + (block / 4) * 512 +
                                    (row % 32) * 16 + ((row % 128) / 32) * 4 + block % 4
                                   : row * (columns / 16) + block;
        output[row * columns + col] = (code & 8 ? -grid[code & 7] : grid[code & 7]) * factors[index] * global;
    }
    return decoded;
}

void run(int device, int lane, const std::vector<Shape>& shapes,
         const boost::property_tree::ptree& config, std::barrier<>& start) {
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    const auto stream = c10::cuda::getStreamFromPool(false, device);
    c10::cuda::CUDAStreamGuard stream_guard(stream);
    fb::AllocOwnerScope owner("nvfp4_ownership_check");
    fb::LifetimeScope lifetime(fb::Lifetime::Job);
    const auto dev = torch::Device(torch::kCUDA, device);
    const int iterations = config.get<int>("nvfp4.iterations");
    const double tolerance = config.get<double>("nvfp4.max_relative_rms");
    const double output_delta = config.get<double>("nvfp4.output_delta");
    start.arrive_and_wait();
    for (const auto shape : shapes) {
        const auto [m, n, k] = shape;
        auto cpu_weight = torch::empty({n, k / 2}, torch::kUInt8);
        auto* bytes = cpu_weight.data_ptr<std::uint8_t>();
        for (int64_t i = 0; i < cpu_weight.numel(); ++i)
            bytes[i] = static_cast<std::uint8_t>((((i * 7 + 11) % 16) << 4) | ((i * 13 + 3) % 16));
        const int64_t rows = (n + 127) / 128 * 128, cols = (k / 16 + 3) / 4 * 4;
        auto cpu_scales = torch::ones({rows, cols}, torch::kFloat32);
        auto* scales = cpu_scales.data_ptr<float>();
        for (int64_t row = 0; row < n; ++row) for (int64_t col = 0; col < k / 16; ++col) {
            const auto offset = (row / 128) * cols * 128 + (col / 4) * 512 +
                                (row % 32) * 16 + ((row % 128) / 32) * 4 + col % 4;
            scales[offset] = (row + col) % 3 == 0 ? 0.5f : ((row + col) % 3 == 1 ? 1.0f : 2.0f);
        }
        auto weight = cpu_weight.to(dev);
        auto blocks = cpu_scales.to(c10::kFloat8_e4m3fn).to(dev);
        const float global_value = static_cast<float>(lane + device + 1) / 64.0f;
        auto global = torch::full({1}, global_value, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
        auto input = (torch::arange(m * k, torch::TensorOptions().dtype(torch::kFloat32).device(dev))
                          .mul_(0.03125).sin_().mul_(0.25 * (1 + lane * 5 + device)))
                          .reshape({m, k}).to(torch::kBFloat16);
        auto bias = torch::full({n}, 0.125 * (lane + 1), input.options());
        auto [packed, plain_blocks, activation_global] = foxburrow::nvfp4::quant_activation_cuda(input);
        // Decode quantized operands directly into fp32. Rounding them through
        // bf16 first creates a different reference, especially under cancellation.
        auto decoded_input = decode_reference(packed, plain_blocks, activation_global.item<float>(), false).to(dev);
        auto decoded_weight = decode_reference(cpu_weight, cpu_scales, global_value, true).to(dev);
        auto reference = decoded_input.matmul(decoded_weight.t()).to(torch::kCPU);
        auto biased_reference = reference + bias.to(torch::kFloat32).to(torch::kCPU);
        std::vector<torch::Tensor> results;
        for (int iteration = 0; iteration < iterations; ++iteration) {
            auto result = foxburrow::nvfp4::nvfp4_linear(
                input, weight, blocks, global, iteration % 2 ? bias : torch::Tensor{});
            // A linear result owns writable storage. Exercise accumulation
            // while other streams continue submitting GEMMs and reusing scratch.
            if (iteration % 4 >= 2) result.add_(output_delta);
            results.push_back(std::move(result));
        }
        // No synchronization between submissions. Independent lanes vary both
        // activation and weight globals while every result remains observable.
        double worst_relative = 0;
        for (std::size_t iteration = 0; iteration < results.size(); ++iteration) {
            auto actual = results[iteration].to(torch::kFloat32).to(torch::kCPU);
            auto expected = iteration % 2 ? biased_reference : reference;
            if (iteration % 4 >= 2)
                expected = expected.to(torch::kBFloat16).to(torch::kFloat32) + output_delta;
            const double rms = expected.square().mean().sqrt().item<double>();
            require(rms > 0, "empty reference signal");
            require(actual.isfinite().all().item<bool>(), "non-finite native NVFP4 result");
            const double relative = (actual - expected).square().mean().sqrt().item<double>() / rms;
            worst_relative = std::max(worst_relative, relative);
            if (relative >= tolerance) {
                std::cerr << "cuda:" << device << " lane=" << lane << " shape=" << m << 'x' << n << 'x' << k
                          << " iteration=" << iteration << " reference_rms=" << rms << " relative_rms=" << relative << '\n';
                throw std::runtime_error("native NVFP4 differs from quantized-operand reference");
            }
        }
        std::ostringstream report;
        report << "cuda:" << device << " lane=" << lane << " shape=" << m << 'x' << n << 'x' << k
               << " worst_relative_rms=" << worst_relative << '\n';
        std::cout << report.str();
    }
    stream.synchronize();
}
}
int main(int argc, char** argv) {
    if (argc != 3 || std::string(argv[1]) != "--config") return 2;
    try {
        boost::property_tree::ptree config;
        boost::property_tree::read_ini(argv[2], config);
        std::istringstream devices_text(config.get<std::string>("nvfp4.devices"));
        std::vector<int> devices;
        for (int device; devices_text >> device;) devices.push_back(device);
        std::vector<Shape> shapes;
        std::istringstream shape_text(config.get<std::string>("nvfp4.shapes"));
        for (std::string text; std::getline(shape_text, text, ';');) {
            std::replace(text.begin(), text.end(), ',', ' ');
            std::istringstream values(text);
            Shape shape{};
            require(static_cast<bool>(values >> shape.m >> shape.n >> shape.k), "invalid shape");
            shapes.push_back(shape);
        }
        const int lanes = config.get<int>("nvfp4.lanes");
        require(devices.size() >= 2 && lanes >= 2 && !shapes.empty(), "check requires multiple devices and streams");
        torch::set_num_threads(config.get<int>("nvfp4.cpu_threads"));
        for (const int device : devices) foxburrow::hold_card(device);   // (before the first context on each)
        inspect_library_scalars(devices);
        fb::FbCudaAllocator::install(fb::AllocatorMode::Own);
        fb::FbCudaAllocator::set_serve_weights(true);
        fb::Arena::CarveRequest request;
        request.capacity = config.get<std::size_t>("nvfp4.arena_mib") << 20;
        request.lanes = lanes;
        request.lane_band = std::size_t(16) << 20;
        request.job_band = std::size_t(16) << 20;
        request.workspace = std::size_t(16) << 20;
        request.pool_reserve = std::size_t(16) << 20;
        for (const auto& result : fb::FbCudaAllocator::carve_all(request, devices)) require(result.ok, "cannot carve check arenas");
        std::barrier start(static_cast<std::ptrdiff_t>(devices.size() * lanes));
        std::vector<std::future<void>> futures;
        for (int device : devices) for (int lane = 0; lane < lanes; ++lane)
            futures.push_back(std::async(std::launch::async, [&, device, lane] { run(device, lane, shapes, config, start); }));
        for (auto& future : futures) future.get();
        std::cout << "native NVFP4 multi-device/concurrent-stream checks: PASS\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
