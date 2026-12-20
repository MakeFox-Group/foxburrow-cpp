#include "foxburrow/card_lock.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/event_bus.hpp"
#include "foxburrow/model_base.hpp"
#include "foxburrow/model_loader.hpp"   // Model<>::materialise (the one load)
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/cuda_arena.hpp"
#include "foxburrow/stage_bus.hpp"
#include "foxburrow/stage.hpp"
#include <ATen/Context.h>
#include <c10/cuda/CUDAGuard.h>

#include <boost/property_tree/ini_parser.hpp>
#include <torch/torch.h>
#include <atomic>
#include <cstring>
#include <iostream>
#include <future>
#include <condition_variable>
#include <sstream>
#include <thread>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* message) {
    if (!ok) { ++failures; std::cerr << "FAIL: " << message << '\n'; }
}

// CPU tensors keep the copies off the card's memory (the loader still syncs and fences on the card's device);
// the actual native card identity still exercises per-card/per-lane indexing.
// A model through the one loader (Model<> is final: its recipe is the seam): a cold load that makes a CPU
// Linear, measured as 80 bytes; `separate` asks for one copy per lane.
std::shared_ptr<foxburrow::Model<torch::nn::Linear>> test_model(bool separate = false) {
    foxburrow::LoadSpec spec;
    spec.label = "ownership-check";
    spec.private_copy = separate;
    foxburrow::LoadRecipe<torch::nn::Linear> recipe;
    recipe.cold_load = [](torch::nn::Linear& module, const foxburrow::LoadContext&) {
        module = torch::nn::Linear(4, 4);
    };
    recipe.measure = [](torch::nn::Linear&, torch::Device) -> std::size_t { return 80; };
    return std::make_shared<foxburrow::Model<torch::nn::Linear>>(foxburrow::ContentKey{}, std::move(spec),
                                                                 std::move(recipe));
}

void ownership(foxburrow::Gpu& card) {
    // Before any carve (main runs this first): with no arena the loader registers no residency row, so
    // drop_copy, which forgets no row, leaks none and no copy reads as stale on the next copy_on.
    check(!card.has_residency(), "ownership runs before the card is carved");
    const auto owned = test_model();
    auto& model = *owned;
    auto copy = model.copy_on(card);
    auto mirror = copy;
    copy = {};
    check(!model.drop_copy_idx(card.cuda_index()), "copied handoff protects unpublished adoption");
    auto holder = mirror.as<torch::nn::Linear>();
    mirror = {};
    check(!model.drop_copy_idx(card.cuda_index()), "inner holder protects after handoff ends");
    check(holder->forward(torch::ones({1, 4})).isfinite().all().item<bool>(),
          "adopted holder remains usable");
    holder = nullptr;
    check(model.drop_copy_idx(card.cuda_index()), "last adopter release permits retirement");

    auto outer = model.copy_on(card).ptr_as<torch::nn::Linear>();
    check(!model.drop_copy_idx(card.cuda_index()), "outer holder protects after temporary handoff");
    outer.reset();
    check(model.drop_copy_idx(card.cuda_index()), "outer release permits retirement");

    { auto loaded = model.copy_on(card); }
    auto warm = model.try_copy_on(card);
    check(!model.drop_copy_idx(card.cuda_index()), "warm lookup has the same handoff protection");
    warm = {};
    check(model.drop_copy_idx(card.cuda_index()), "warm lookup release permits retirement");

    const auto owned_separate = test_model(true);
    auto& separate = *owned_separate;
    { auto first = separate.copy_on(card, 0); }
    auto second = separate.copy_on(card, 1);
    check(!separate.drop_copy_idx(card.cuda_index()), "a later lane protects card-wide retirement");
    second = {};
    check(separate.drop_copy_idx(card.cuda_index()), "all lane copies retire after final handoff");

    // Force both sides of the publish -> adopt -> erase ordering in each round.
    for (int round = 0; round < 200; ++round) {
        std::atomic<int> phase{0};
        std::thread consumer([&] {
            auto handoff = model.copy_on(card);
            phase.store(1, std::memory_order_release);
            while (phase.load(std::memory_order_acquire) != 2) std::this_thread::yield();
            auto adopted = handoff.as<torch::nn::Linear>();
            handoff = {};
            phase.store(3, std::memory_order_release);
            while (phase.load(std::memory_order_acquire) != 4) std::this_thread::yield();
        });
        while (phase.load(std::memory_order_acquire) != 1) std::this_thread::yield();
        check(!model.drop_copy_idx(card.cuda_index()), "concurrent publication cannot be erased");
        phase.store(2, std::memory_order_release);
        while (phase.load(std::memory_order_acquire) != 3) std::this_thread::yield();
        check(!model.drop_copy_idx(card.cuda_index()), "concurrent adopted holder cannot be erased");
        phase.store(4, std::memory_order_release);
        consumer.join();
        check(model.drop_copy_idx(card.cuda_index()), "completed concurrent owner releases retirement");
    }
}
void stream_pins(int device) {
    c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(device));
    const auto producer = c10::cuda::getStreamFromPool(false, device);
    auto& residency = foxburrow::residency_of(device);
    foxburrow::ComponentTenancy tenant;
    tenant.label = "pin-completion-check";
    tenant.unload = [] { return true; };
    const auto token = residency.adopt(std::move(tenant));
    foxburrow::TenancyPins pins;
    {
        c10::cuda::CUDAStreamGuard guard(producer);
        pins.adopt(device, token);
    }
    check(pins.holds(token), "pin acquired on producer stream");
    struct Gate {
        std::mutex mutex;
        std::condition_variable cv;
        bool open = false;
    } gate;
    const auto queued = cudaLaunchHostFunc(producer.stream(), [](void* context) {
        auto& gate = *static_cast<Gate*>(context);
        std::unique_lock lock(gate.mutex);
        gate.cv.wait(lock, [&] { return gate.open; });
    }, &gate);
    if (queued != cudaSuccess) throw std::runtime_error("cannot enqueue completion gate");
    std::promise<void> entered, completed;
    auto begun = entered.get_future();
    auto finished = completed.get_future();
    std::thread releaser([&, held = std::move(pins)]() mutable {
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
        entered.set_value();
        held.release();
        completed.set_value();
    });
    begun.wait();
    check(finished.wait_for(std::chrono::milliseconds(200)) == std::future_status::timeout,
          "foreign-thread release waits for captured producer stream");
    check(!residency.forget(token), "eviction declines while producer completion is blocked");
    {
        std::lock_guard lock(gate.mutex);
        gate.open = true;
    }
    gate.cv.notify_one();
    releaser.join();
    check(residency.forget(token), "producer completion releases pin for retirement");
}

class InputStage final : public foxburrow::Stage {
public:
    InputStage() : Stage("transfer-check", foxburrow::kTagOp,
                           foxburrow::SchedulingClass::Tag, {}) {
        declare_input({0, 0, "transfer-producer"});
    }
    using Stage::take_or_cached;
    std::vector<foxburrow::ContentKey> keep_set(const foxburrow::Gpu&) const override { return {}; }
    void run(foxburrow::Lane&, foxburrow::StageBus&) override {}
};

void bus_transfer(int source, int destination, bool strided, std::chrono::milliseconds timeout) {
    foxburrow::StageBus bus;
    InputStage stage;
    bus.declare("transfer-producer", 0, 1);
    const auto producer = c10::cuda::getStreamFromPool(false, source);
    const auto consumer = c10::cuda::getStreamFromPool(false, destination);
    struct Gate {
        std::mutex mutex;
        std::condition_variable cv;
        bool open = false;
        bool timed_out = false;
        std::chrono::milliseconds timeout;
    } gate{{}, {}, false, false, timeout};
    {
        c10::cuda::CUDAStreamGuard guard(producer);
        auto input = torch::zeros({513, 2048},
            torch::TensorOptions().dtype(torch::kInt32).device(torch::Device(torch::kCUDA, source)));
        // Load the actual add kernel before blocking its stream. CUDA lazy
        // loading can synchronously wait during the first launch; placing that
        // first launch behind an indefinite host gate would deadlock the test.
        input.add_(1);
        input.add_(-1);
        producer.synchronize();
        TORCH_CHECK(cudaLaunchHostFunc(producer.stream(), [](void* context) {
            auto& gate = *static_cast<Gate*>(context);
            std::unique_lock lock(gate.mutex);
            gate.timed_out = !gate.cv.wait_for(lock, gate.timeout, [&] { return gate.open; });
        }, &gate) == cudaSuccess, "cannot queue transfer producer gate");
        input.add_(37);
        if (strided) input = input.t();
        bus.publish("transfer-producer", 0, std::move(input), torch::Device(torch::kCUDA, source));
    }
    // The bus now holds the last source reference. Consumer completion must
    // wait for a producer on another stream, including the same-device case.
    auto taken = std::async(std::launch::async, [&] {
        c10::cuda::CUDAStreamGuard guard(consumer);
        fb::AllocOwnerScope owner("bus_transfer_check");
        fb::LifetimeScope lifetime(fb::Lifetime::Job);
        return stage.take_or_cached(bus, 0, torch::Device(torch::kCUDA, destination))
            .to(torch::kCPU);
    });
    bool transfer_queued = false;
    {
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(destination));
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < deadline) {
            if (cudaStreamQuery(consumer.stream()) == cudaErrorNotReady) {
                transfer_queued = true;
                break;
            }
            std::this_thread::yield();
        }
    }
    check(transfer_queued, "consumer reached its producer dependency");
    auto cleared = std::async(std::launch::async, [&] { stage.clear_input_cache(); });
    check(cleared.wait_for(std::chrono::milliseconds(100)) == std::future_status::ready,
          "cache cancellation does not wait behind the transfer");
    check(taken.wait_for(std::chrono::milliseconds(100)) == std::future_status::timeout,
          "bus transfer respects the actual producer completion event");
    {
        std::lock_guard lock(gate.mutex);
        gate.open = true;
    }
    gate.cv.notify_one();
    auto result = taken.get();
    cleared.get();
    producer.synchronize();
    check(!gate.timed_out, "producer test gate did not expire");
    check(result.size(0) == (strided ? 2048 : 513) && result.size(1) == (strided ? 513 : 2048),
          "bus transfer preserves strided source geometry");
    check(result.eq(37).all().item<bool>(), "bus transfer preserves last-owner source through completion");
    bus.clear();
    bool cache_absent = false;
    try { (void)stage.take_or_cached(bus, 0, torch::Device(torch::kCPU)); }
    catch (const std::runtime_error&) { cache_absent = true; }
    check(cache_absent, "completed transfer cannot resurrect a cancelled input cache");
}

void transfers(const std::vector<int>& devices, std::chrono::milliseconds timeout) {
    if (devices.size() < 2) throw std::runtime_error("transfer coverage requires two configured devices");
    fb::Arena::CarveRequest request;
    request.capacity = std::size_t(256) << 20;
    request.lanes = 1;
    request.lane_band = std::size_t(16) << 20;
    request.job_band = std::size_t(16) << 20;
    request.workspace = std::size_t(16) << 20;
    request.pool_reserve = std::size_t(16) << 20;
    for (const auto& outcome : fb::FbCudaAllocator::carve_all(request, devices))
        if (!outcome.ok) throw std::runtime_error("transfer arena carve failed: " + outcome.detail);
    const auto expected = torch::arange(1048583, torch::TensorOptions().dtype(torch::kInt32));
    fb::AllocOwnerScope owner("transfer_check");
    fb::LifetimeScope lifetime(fb::Lifetime::Job);
    for (const int source : devices) for (const int destination : devices) {
        if (source == destination) continue;
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(source));
        auto input = expected.to(torch::Device(torch::kCUDA, source));
        const auto* arena = fb::FbCudaAllocator::instance().arena(source);
        check(arena && arena->owns_address(reinterpret_cast<std::uintptr_t>(input.data_ptr())),
              "transfer source uses managed VMM backing");
        for (int round = 0; round < 20; ++round) {
            auto output = input.to(torch::Device(torch::kCUDA, destination), true);
            check(output.to(torch::kCPU).equal(expected),
                  "cross-device VMM copy preserves every value across granules");
        }
    }
    for (const int source : devices) for (const int destination : devices) {
        bus_transfer(source, destination, false, timeout);
        bus_transfer(source, destination, true, timeout);
    }
    for (const int device : devices) {
        stream_pins(device);
        auto* arena = fb::FbCudaAllocator::instance().arena(device);
        arena->mark_completion_failed();
        check(arena->failed_completion(), "failed completion remains visible to recovery");
        const auto allocation = arena->allocate(4096, fb::Lifetime::Job, 0, {}, nullptr);
        check(allocation.fail == fb::VmmSpace::Fail::poisoned,
              "failed completion refuses allocation as a device fault");
    }

}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3 || std::strcmp(argv[1], "--config") != 0) {
        std::cerr << "usage: model_ownership_check --config tools/testset/vmm_check.ini\n";
        return 2;
    }
    try {
        boost::property_tree::ptree config;
        boost::property_tree::read_ini(argv[2], config);
        std::istringstream devices(config.get<std::string>("vmm_check.devices"));
        int dev;
        bool any = false;
        std::vector<int> native_devices;
        foxburrow::EventBus bus;
        // Every card held before any runs (one process per card, before the first context on each).
        std::vector<int> cards;
        for (int card; devices >> card;) {
            foxburrow::hold_card_for_tool(card);   // (a card held elsewhere: said, exit 2, as every tool)
            cards.push_back(card);
        }
        // PyTorch's CUDA state, initialised as the daemon's first CUDA use does (lazily, through its usual entry points;
        // this tool reaches the caching allocator before any of them, which refused it: "Invalid device argument: did
        // you call init?"), after the cards are held. Then the daemon's allocator, before any CUDA work, as every GPU
        // check does. The cards are carved only for the transfers: the ownership checks run on uncarved cards on
        // purpose.
        at::globalContext().lazyInitDevice(at::kCUDA);
        fb::FbCudaAllocator::install(fb::AllocatorMode::Own);
        fb::FbCudaAllocator::set_serve_weights(true);
        for (const int index : cards) {
            dev = index;
            cudaDeviceProp props{};
            if (cudaGetDeviceProperties(&props, dev) != cudaSuccess)
                throw std::runtime_error("cannot enumerate configured CUDA device");
            foxburrow::Gpu card(dev, "ownership-check-" + std::to_string(dev), props.name, props, &bus);
            ownership(card);
            native_devices.push_back(dev);
            any = true;
        }
        if (!any) throw std::runtime_error("no configured devices");
        torch::set_num_threads(config.get<int>("ownership_check.cpu_threads"));
        transfers(native_devices, std::chrono::milliseconds(config.get<int>("ownership_check.gate_timeout_ms")));
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    std::cout << "model ownership checks: " << (failures ? "FAIL" : "PASS") << '\n';
    return failures ? 1 : 0;
}
