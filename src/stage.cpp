#include "foxburrow/stage.hpp"

#include "foxburrow/event_bus.hpp"
#include "foxburrow/events.hpp"

#include <c10/cuda/CUDAGuard.h>

#include <mutex>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace foxburrow {

// Optional EventBus wiring for StageBus. main.cpp calls
// set_stage_bus_event_bus(&bus) once after construction. nullptr =
// events dropped silently (default; non-CUDA / unit-test builds).
namespace {
EventBus*  g_stage_bus_event_bus = nullptr;
std::mutex g_stage_bus_event_bus_mu;
}  // namespace

void set_stage_bus_event_bus(EventBus* bus) {
    std::lock_guard lk(g_stage_bus_event_bus_mu);
    g_stage_bus_event_bus = bus;
}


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
        auto it = slots_.find({stage_id, slot});
        if (it == slots_.end()) {
            // Slot was reaped (the job went terminal >= ttl ago and a
            // cascade-failed sibling stage is only now finishing) or was
            // never declared. Do NOT operator[]-resurrect an orphan Slot the
            // reaper can never revisit — admit_stage_dag always declare()s
            // every output before a stage can run, so a missing slot means
            // the whole job is gone and there is no consumer to satisfy.
            return;   // tensor frees on scope exit
        }
        auto& s = it->second;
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
    // Wake on EITHER the producer publishing OR the slot being removed
    // (clear()/clear_stages() now notify_all). A removed slot means the owning
    // job was reaped/force-failed by the stall watchdog while this consumer
    // waited — abort instead of blocking forever. The wait_for deadline is a
    // final backstop for the pathological "never published, never cleared"
    // case so one wedged cross-GPU handoff can't park a GPU runner thread for
    // the life of the process.
    constexpr auto kTakeBackstop = std::chrono::minutes(10);
    cv_.wait_for(lk, kTakeBackstop, [&]{
        auto it = slots_.find({stage_id, slot});
        return it == slots_.end() || it->second.published;
    });
    auto it = slots_.find({stage_id, slot});
    if (it == slots_.end()) {
        // Reaped out from under us — the owning job went terminal. Throwing
        // routes through the GpuRunner catch → on_stage_failed (idempotent if
        // the watchdog already failed the job) and frees this runner thread.
        throw std::runtime_error(
            "StageBus::take: slot " + stage_id + " reaped (job aborted)");
    }
    if (!it->second.published) {
        throw std::runtime_error(
            "StageBus::take: slot " + stage_id +
            " timed out waiting for producer");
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
        const torch::Device source_device = t.device();
        const std::size_t bytes = static_cast<std::size_t>(t.nbytes());
        lk.unlock();
        t = t.to(want_device, /*non_blocking=*/true);
        if (want_device.is_cuda()) {
            c10::cuda::CUDAGuard g(want_device);
            torch::cuda::synchronize(want_device.index());
        }
        // Publish TransferDone (events.hpp). Subscribers (http_server WS
        // forwarder + future scheduler observers) see cross-GPU handoff
        // costs. The condvar above already woke this consumer; the event
        // is for observers, not synchronisation.
        EventBus* bus = nullptr;
        {
            std::lock_guard ebmu(g_stage_bus_event_bus_mu);
            bus = g_stage_bus_event_bus;
        }
        if (bus) {
            bus->publish(TransferDone{
                /*stage_id=*/std::string{},     // consumer's id not tracked by StageBus
                /*source_stage_id=*/stage_id,
                /*source_gpu=*/source_device.is_cuda() ? source_device.index() : -1,
                /*dest_gpu=*/  want_device.is_cuda()   ? want_device.index()   : -1,
                /*bytes=*/     bytes});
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
    {
        std::unique_lock lk(mu_);
        slots_.clear();
    }
    // Wake any consumer parked in take(): its slot is gone now, so it will
    // re-check the predicate, find the slot absent, and throw (abort) rather
    // than sleep forever.
    cv_.notify_all();
}

void StageBus::clear_stages(const std::vector<std::string>& stage_ids)
{
    if (stage_ids.empty()) return;
    std::unordered_set<std::string> ids(stage_ids.begin(), stage_ids.end());
    {
        std::unique_lock lk(mu_);
        for (auto it = slots_.begin(); it != slots_.end(); ) {
            // Erasing the Slot drops its held tensor (host + any CUDA storage).
            if (ids.count(it->first.first)) it = slots_.erase(it);
            else                            ++it;
        }
    }
    // Wake any consumer parked in take() on one of the erased slots so it
    // throws (abort) instead of blocking forever — the path that frees a GPU
    // runner thread wedged behind a force-failed job.
    cv_.notify_all();
}

}  // namespace foxburrow
