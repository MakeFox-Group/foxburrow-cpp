#include "foxburrow/stage.hpp"

#include <c10/cuda/CUDAGuard.h>

#include <stdexcept>

namespace foxburrow {

void StageBus::declare(const std::string& stage_id, int slot,
                       int consumer_count)
{
    std::unique_lock lk(mu_);
    auto& s = slots_[{stage_id, slot}];
    s.refcount = consumer_count;
    s.published = false;
}

void StageBus::publish(const std::string& stage_id, int slot,
                       torch::Tensor tensor, torch::Device device)
{
    {
        std::unique_lock lk(mu_);
        auto& s = slots_[{stage_id, slot}];
        s.tensor = std::move(tensor);
        s.device = device;
        s.published = true;
        if (s.refcount == 0) s.tensor.reset();
    }
    cv_.notify_all();
}

torch::Tensor StageBus::take(const std::string& stage_id, int slot,
                             torch::Device want_device)
{
    std::unique_lock lk(mu_);
    cv_.wait(lk, [&]{
        auto it = slots_.find({stage_id, slot});
        return it != slots_.end() && it->second.published;
    });
    auto it = slots_.find({stage_id, slot});
    if (it == slots_.end() || !it->second.published) {
        throw std::runtime_error("StageBus::take: slot vanished after wait");
    }
    Slot& s = it->second;
    torch::Tensor t;
    const bool last = (s.refcount <= 1);
    if (last) {
        t = std::move(s.tensor);
    } else {
        t = s.tensor;
    }
    if (s.refcount > 0) --s.refcount;
    if (s.refcount == 0) s.tensor.reset();
    if (t.defined() && t.device() != want_device) {
        lk.unlock();
        t = t.to(want_device, /*non_blocking=*/true);
        if (want_device.is_cuda()) {
            c10::cuda::CUDAGuard g(want_device);
            torch::cuda::synchronize(want_device.index());
        }
        return t;
    }
    return t;
}

bool StageBus::published(const std::string& stage_id, int slot) const
{
    std::shared_lock lk(mu_);
    auto it = slots_.find({stage_id, slot});
    return it != slots_.end() && it->second.published;
}

void StageBus::clear()
{
    std::unique_lock lk(mu_);
    slots_.clear();
}

}  // namespace foxburrow
