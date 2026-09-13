#include "foxburrow/video_encoder.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/cuda_arena.hpp"
#include <boost/property_tree/ini_parser.hpp>
#include <c10/cuda/CUDAGuard.h>
#include <torch/torch.h>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <sstream>

namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
void write_bytes(const std::filesystem::path& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    require(file.good(), "cannot write encoder check artifact");
}
void run(int device, int lane, const boost::property_tree::ptree& config) {
    const int width = config.get<int>("video.width"), height = config.get<int>("video.height");
    const int count = config.get<int>("video.frames"), chunk = config.get<int>("video.chunk");
    const int rounds = config.get<int>("video.rounds");
    const std::filesystem::path output(config.get<std::string>("video.output_dir"));
    require(width > 0 && height > 0 && count > 4 && chunk > 0 && rounds > 0,
            "invalid video check geometry or iteration count");
    c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(device));
    const auto encoder_stream = c10::cuda::getStreamFromPool(false, device);
    const auto producer_stream = c10::cuda::getStreamFromPool(false, device);
    c10::cuda::CUDAStreamGuard encoder_guard(encoder_stream);
    fb::AllocOwnerScope owner("video_encoder_check");
    fb::LifetimeScope lifetime(fb::Lifetime::Job);
    const foxburrow::VideoEncodeParams params{
        width, height, config.get<int>("video.fps"), 1, config.get<int>("video.cq")};
    for (int round = 0; round < rounds; ++round) {
        std::vector<std::uint8_t> expected(static_cast<std::size_t>(count) * height * width * 3);
        for (int frame = 0; frame < count; ++frame)
            for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x)
                for (int channel = 0; channel < 3; ++channel) {
                    const auto index = ((static_cast<std::size_t>(frame) * height + y) * width + x) * 3 + channel;
                    // Broad spatial regions and strong frame-to-frame differences
                    // expose surface overwrite/reordering after independent decoding.
                    expected[index] = static_cast<std::uint8_t>(32 +
                        (frame * (37 + 16 * channel) + lane * 19 + round * 13 +
                         (x / 16) * 11 + (y / 16) * 7 + channel * 43) % 192);
                }
        auto cpu = torch::from_blob(expected.data(), {count, height, width, 3}, torch::kUInt8);
        // Destroy with outstanding frames, then immediately open another session.
        // Teardown must drain the abandoned session before releasing its surfaces.
        {
            foxburrow::VideoEncoderSession cancelled(params, device);
            c10::cuda::CUDAStreamGuard producer_guard(producer_stream);
            cancelled.submit(cpu.narrow(0, 0, 2).to(torch::Device(torch::kCUDA, device)));
        }
        {
            foxburrow::VideoEncoderSession constant(params, device);
            auto flat = torch::full({2, height, width, 3}, 128,
                torch::TensorOptions().device(torch::Device(torch::kCUDA, device)).dtype(torch::kUInt8));
            constant.submit(flat);
            constant.submit(flat.to(torch::kFloat32) / 255.0);
            bool refused = false;
            try { (void)constant.finish(); }
            catch (const std::runtime_error& error) {
                if (std::string(error.what()).find("degenerate video output") == std::string::npos) throw;
                refused = true;
            }
            require(refused, "constant clip disguised by mixed representations was accepted");
        }
        foxburrow::VideoEncoderSession session(params, device);
        for (int begin = 0, part = 0; begin < count; begin += chunk, ++part) {
            c10::cuda::CUDAStreamGuard producer_guard(part % 2 ? encoder_stream : producer_stream);
            auto input = cpu.narrow(0, begin, std::min(chunk, count - begin))
                             .to(torch::Device(torch::kCUDA, device));
            const auto* arena = fb::FbCudaAllocator::instance().arena(device);
            require(arena && arena->owns_address(reinterpret_cast<std::uintptr_t>(input.data_ptr())),
                    "video input must use managed VMM memory");
            if (part % 4 == 1) input = input.permute({0, 3, 1, 2});
            if (part % 4 == 2) input = input.to(torch::kFloat32) / 255.0;
            if (part % 4 == 3) input = (input.to(torch::kFloat32) / 255.0).to(torch::kBFloat16);
            session.submit(input);
            input = torch::Tensor{};
            // Exercise prompt allocator reuse while the session stream may still
            // be reading a chunk produced on the other stream.
            auto churn = torch::full({chunk, height, width, 3}, 211,
                torch::TensorOptions().device(torch::Device(torch::kCUDA, device)).dtype(torch::kUInt8));
        }
        require(session.frames_submitted() == count, "submitted frame count changed");
        auto encoded = session.finish();
        require(!encoded.empty(), "encoder returned an empty payload");
        const std::string stem = "device-" + std::to_string(device) + "-lane-" + std::to_string(lane) +
                                 "-round-" + std::to_string(round);
        write_bytes(output / (stem + ".mp4"), encoded);
        write_bytes(output / (stem + ".rgb"), expected);
    }
    producer_stream.synchronize();
    encoder_stream.synchronize();
}
}
int main(int argc, char** argv) {
    if (argc != 3 || std::string(argv[1]) != "--config") return 2;
    try {
        boost::property_tree::ptree config;
        boost::property_tree::read_ini(argv[2], config);
        std::istringstream list(config.get<std::string>("video.devices"));
        std::vector<int> devices;
        for (int device; list >> device;) devices.push_back(device);
        const int lanes = config.get<int>("video.lanes");
        require(!devices.empty() && lanes > 0, "no encoder check devices/lanes");
        std::filesystem::create_directories(config.get<std::string>("video.output_dir"));
        fb::FbCudaAllocator::install(fb::AllocatorMode::Own);
        fb::FbCudaAllocator::set_serve_weights(true);
        fb::Arena::CarveRequest request;
        request.capacity = config.get<std::size_t>("video.arena_mib") << 20;
        request.lanes = lanes;
        request.lane_band = std::size_t(16) << 20;
        request.job_band = std::size_t(16) << 20;
        request.workspace = std::size_t(16) << 20;
        request.pool_reserve = std::size_t(16) << 20;
        for (const auto& result : fb::FbCudaAllocator::carve_all(request, devices))
            require(result.ok, "encoder check arena carve failed");
        std::vector<std::future<void>> runs;
        for (int device : devices) for (int lane = 0; lane < lanes; ++lane)
            runs.push_back(std::async(std::launch::async, [&, device, lane] { run(device, lane, config); }));
        for (auto& result : runs) result.get();
        require(foxburrow::nvenc_sessions_in_use() == 0, "encoder sessions leaked or quarantined");
        std::cout << "encoder submission/teardown checks: PASS; decoded-frame validation still required\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
