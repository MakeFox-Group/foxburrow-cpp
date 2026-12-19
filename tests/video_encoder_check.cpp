#include "foxburrow/card_lock.hpp"
#include "foxburrow/video_encoder.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/cuda_arena.hpp"
#include "foxburrow/pinned_staging.hpp"
#include <boost/property_tree/ini_parser.hpp>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/torch.h>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <chrono>
#include <optional>
#include <sstream>
#include <thread>

namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
// What the scheduler gives an encode before it runs (Gpu::take_encode_hold_): the card's encoder session,
// by earmark, and the encode's memory, as an execution claim; the encode then runs inside that execution.
// Lanes of one card share its sessions: an earmark refused because another lane holds the session is asked
// again, as the scheduler's next pass would, for up to two minutes.
class HeldEncode {
public:
    HeldEncode(int device, int width, int height, int frames, const std::string& name)
        : arena_(fb::FbCudaAllocator::instance().arena(device)),
          owner_(std::make_shared<const std::string>(name)) {
        require(arena_, "encoder check has no arena for its card");
        std::string reason;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(2);
        for (;;) {
            if (const auto earmark = foxburrow::earmark_video_encoder(device, width, height, *owner_, reason)) {
                earmark_ = earmark->id;
                break;
            }
            // (only a session another lane holds is waited for; any other refusal is the check's failure)
            if (reason.find("leased") == std::string::npos || std::chrono::steady_clock::now() >= deadline)
                throw std::runtime_error("no NVENC earmark for " + name + ": " + reason);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        try {
            foxburrow::StageResourcePlan plan;
            {
                // (the plan reads this execution's earmark: a reused session brings no new external bytes)
                const fb::ExecutionScope planning(owner_);
                plan = foxburrow::video_encoder_resource_plan(
                    {torch::empty({frames, height, width, 3}, torch::kUInt8)}, device);
            }
            // (the check's own clips and churn are allocated inside the execution too: three clips' worth)
            const auto clips = static_cast<std::size_t>(frames) * height * width * 3 * 3;
            if (!arena_->claim_execution_settled(owner_, fb::VmmSpace::ExecutionBudget{{plan.durable_bytes(),
                    plan.workspace_bytes() + clips, plan.external_bytes}}, {}))
                throw std::runtime_error("no room for " + name);
            scope_.emplace(owner_);
        } catch (...) {
            foxburrow::release_video_encoder_earmark(earmark_);
            arena_->release_execution(*owner_);
            throw;
        }
    }
    ~HeldEncode() {
        scope_.reset();
        foxburrow::release_video_encoder_earmark(earmark_);   // (leased by the session: nothing left to release)
        arena_->release_execution(*owner_);
    }
    HeldEncode(const HeldEncode&) = delete;
    HeldEncode& operator=(const HeldEncode&) = delete;
private:
    fb::Arena* arena_;
    std::shared_ptr<const std::string> owner_;
    std::uint64_t earmark_ = 0;
    std::optional<fb::ExecutionScope> scope_;
};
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
    const auto held_name = [&](int round, const char* part) {
        return "video_encoder_check:cuda" + std::to_string(device) + ":lane" + std::to_string(lane) + ":round"
            + std::to_string(round) + ":" + part;
    };
    // An encode with no earmark is refused: nothing reaches the card's encoder outside a hold.
    {
        bool refused = false;
        try { foxburrow::VideoEncoderSession unheld(params, device); }
        catch (const std::exception&) { refused = true; }
        require(refused, "a session was opened with no earmark");
    }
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
            const HeldEncode held(device, width, height, count, held_name(round, "cancelled"));
            foxburrow::VideoEncoderSession cancelled(params, device);
            c10::cuda::CUDAStreamGuard producer_guard(producer_stream);
            cancelled.submit(cpu.narrow(0, 0, 2).to(torch::Device(torch::kCUDA, device)));
        }
        {
            const HeldEncode held(device, width, height, count, held_name(round, "constant"));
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
        const HeldEncode held(device, width, height, count, held_name(round, "encode"));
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
        for (const int device : devices) foxburrow::hold_card(device);   // (before the first context on each)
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
        // As the daemon's boot: each card's encoder pool is configured (one session a lane, at the check's
        // clip size) and its physical budget sealed, before any encode asks for an earmark or a claim.
        for (int device : devices) {
            foxburrow::initialize_video_encoder_pool(device, config.get<int>("video.width"),
                                                     config.get<int>("video.height"), lanes);
            auto* arena = fb::FbCudaAllocator::instance().arena(device);
            require(arena, "encoder check has no arena for its card");
            c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
            std::size_t free_bytes = 0, total_bytes = 0;
            require(cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess, "cannot measure boot capacity");
            arena->seal_boot_budget(std::min(total_bytes, free_bytes + arena->space_stats().physical));
        }
        // As the daemon's boot: the staging rings the encode's frames cross through, one ring a card.
        {
            std::vector<int> device_nodes;
            for (int device : devices) {
                if (static_cast<std::size_t>(device) >= device_nodes.size())
                    device_nodes.resize(static_cast<std::size_t>(device) + 1, -1);
                device_nodes[static_cast<std::size_t>(device)] = 0;
            }
            foxburrow::PinnedStagingRing::instance().configure(2, std::size_t(32) << 20, 1, std::size_t(8) << 20);
            foxburrow::PinnedStagingRing::instance().preallocate(device_nodes);
        }
        std::vector<std::future<void>> runs;
        for (int device : devices) for (int lane = 0; lane < lanes; ++lane)
            runs.push_back(std::async(std::launch::async, [&, device, lane] { run(device, lane, config); }));
        for (auto& result : runs) result.get();
        // (the pool keeps its sessions open between clips: closed first, then none may be left)
        require(foxburrow::shutdown_video_encoder_pool(), "the encoder pool did not shut down");
        require(foxburrow::nvenc_sessions_in_use() == 0, "encoder sessions leaked or quarantined");
        std::cout << "encoder submission/teardown checks: PASS; decoded-frame validation still required\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        // (the pool's sessions are closed before exit: the encoder library's own exit handler waits on them)
        foxburrow::shutdown_video_encoder_pool();
        return 1;
    }
}
