#include "foxburrow/gpu.hpp"
#include "foxburrow/event_bus.hpp"
#include "foxburrow/model_base.hpp"

#include <boost/property_tree/ini_parser.hpp>
#include <torch/torch.h>
#include <atomic>
#include <cstring>
#include <iostream>
#include <sstream>
#include <thread>

namespace {
int failures = 0;
void check(bool ok, const char* message) {
    if (!ok) { ++failures; std::cerr << "FAIL: " << message << '\n'; }
}

// CPU tensors isolate publication and ownership from driver allocation.
// The actual native card identity still exercises per-card/per-lane indexing.
class TestModel final : public foxburrow::Model<torch::nn::Linear> {
public:
    explicit TestModel(bool separate = false)
        : Model(foxburrow::ContentKey{}), separate_(separate) {}
    bool needs_private_copy() const noexcept override { return separate_; }
protected:
    foxburrow::DeviceCopy materialise(foxburrow::Gpu&) override {
        return {std::make_shared<torch::nn::Linear>(4, 4), 80};
    }
private:
    bool separate_;
};

void ownership(foxburrow::Gpu& card) {
    TestModel model;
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

    TestModel separate(true);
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
        foxburrow::EventBus bus;
        while (devices >> dev) {
            cudaDeviceProp props{};
            if (cudaGetDeviceProperties(&props, dev) != cudaSuccess)
                throw std::runtime_error("cannot enumerate configured CUDA device");
            foxburrow::Gpu card(dev, "ownership-check-" + std::to_string(dev), props.name, props, &bus);
            ownership(card);
            any = true;
        }
        if (!any) throw std::runtime_error("no configured devices");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    std::cout << "model ownership checks: " << (failures ? "FAIL" : "PASS") << '\n';
    return failures ? 1 : 0;
}
