#include <boost/asio.hpp>
#include <boost/beast.hpp>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>
#include <torch/torch.h>

#include <cstdint>
#include <cstdlib>

namespace asio = boost::asio;
namespace beast = boost::beast;

int main() {
    spdlog::set_pattern("[%H:%M:%S.%e] [%^%l%$] %v");
    spdlog::info("foxburrow-cpp smoke test");
    spdlog::info("libtorch {}.{}.{} (cuda build={})",
                 TORCH_VERSION_MAJOR, TORCH_VERSION_MINOR, TORCH_VERSION_PATCH,
                 TORCH_VERSION);

    if (!torch::cuda::is_available()) {
        spdlog::error("CUDA not available via libtorch");
        return EXIT_FAILURE;
    }

    const auto n = torch::cuda::device_count();
    spdlog::info("CUDA devices: {}", n);

    for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
        const auto dev = torch::Device(torch::kCUDA, i);
        const auto a = torch::randn({1024, 1024}, dev);
        const auto b = torch::randn({1024, 1024}, dev);
        const auto c = torch::matmul(a, b);
        torch::cuda::synchronize(i);
        const auto sum = c.sum().item<float>();
        spdlog::info("  gpu {}: matmul 1024x1024 sum={:.3f}", i, sum);
    }

    asio::io_context ioc;
    asio::ip::tcp::acceptor acceptor(ioc);
    beast::flat_buffer buf;
    spdlog::info("boost.asio + beast linked ({} bytes scratch)", buf.size());

    const nlohmann::json info = {
        {"torch", TORCH_VERSION},
        {"cuda_devices", n},
    };
    spdlog::info("nlohmann::json: {}", info.dump());

    spdlog::info("smoke test passed");
    return EXIT_SUCCESS;
}
