#include "foxburrow/stage.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>

#include <unordered_set>
#include <stdexcept>
#include <sstream>

namespace foxburrow {

// ---------- StageBus ----------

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
        if (s.refcount == 0) {
            // No declared consumers — nothing to wake, drop the tensor
            // immediately. This shouldn't normally happen (stages
            // without consumers should be result stages handled
            // out-of-band) but guard against it.
            s.tensor.reset();
        }
    }
    cv_.notify_all();
}

torch::Tensor StageBus::take(const std::string& stage_id, int slot,
                             torch::Device want_device)
{
    std::unique_lock lk(mu_);
    // Wait for publish.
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
    // If this is the last consumer, move; else clone.
    const bool last = (s.refcount <= 1);
    if (last) {
        t = std::move(s.tensor);
    } else {
        t = s.tensor;
    }
    if (s.refcount > 0) --s.refcount;
    if (s.refcount == 0) {
        // Drop any leftover storage now that nobody else will read it.
        s.tensor.reset();
    }
    // Transfer to want_device if different.
    if (t.defined() && t.device() != want_device) {
        // Drop the lock around the cross-device copy — copy_ can block
        // on a stream sync; other producers/consumers shouldn't wait.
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

// ---------- StageContext ----------

void StageContext::output(torch::Tensor t)
{
    bus->publish(stage->id, 0, std::move(t), device);
}

void StageContext::output_slot(int slot, torch::Tensor t)
{
    bus->publish(stage->id, slot, std::move(t), device);
}

// ---------- StageGraph ----------

void StageGraph::validate() const
{
    // 1. All IDs unique.
    std::unordered_set<std::string> ids;
    for (const auto& s : stages) {
        if (s.id.empty())
            throw std::runtime_error("StageGraph: stage with empty id");
        if (!ids.insert(s.id).second) {
            throw std::runtime_error("StageGraph: duplicate stage id '" + s.id + "'");
        }
        if (!s.run)
            throw std::runtime_error("StageGraph: stage '" + s.id + "' has no run function");
    }
    // 2. Every input refers to a known stage + a declared slot.
    for (const auto& s : stages) {
        for (const auto& in : s.inputs) {
            if (!ids.count(in.stage_id)) {
                throw std::runtime_error(
                    "StageGraph: stage '" + s.id + "' references unknown producer '" +
                    in.stage_id + "'");
            }
            // We can't validate slot count without a forward lookup —
            // do that in a second pass.
        }
    }
    auto find_stage = [&](const std::string& id) -> const Stage* {
        for (const auto& s : stages) if (s.id == id) return &s;
        return nullptr;
    };
    for (const auto& s : stages) {
        for (const auto& in : s.inputs) {
            const Stage* prod = find_stage(in.stage_id);
            if (!prod) continue;   // already errored above
            if (in.slot < 0 ||
                static_cast<std::size_t>(in.slot) >= prod->output_consumers.size())
            {
                throw std::runtime_error(
                    "StageGraph: stage '" + s.id + "' references slot " +
                    std::to_string(in.slot) + " of '" + in.stage_id +
                    "' which declares " +
                    std::to_string(prod->output_consumers.size()) + " outputs");
            }
        }
    }
    // 3. No cycles. Topological sort attempt.
    std::unordered_map<std::string, int> in_degree;
    for (const auto& s : stages) in_degree[s.id] = 0;
    for (const auto& s : stages) {
        for (std::size_t i = 0; i < s.inputs.size(); ++i) in_degree[s.id]++;
    }
    std::vector<std::string> ready;
    for (const auto& [id, deg] : in_degree) if (deg == 0) ready.push_back(id);
    std::size_t visited = 0;
    while (!ready.empty()) {
        std::string id = ready.back();
        ready.pop_back();
        ++visited;
        // Find every stage that consumes this one and decrement its in_degree.
        for (const auto& s : stages) {
            for (const auto& in : s.inputs) {
                if (in.stage_id != id) continue;
                if (--in_degree[s.id] == 0) ready.push_back(s.id);
            }
        }
    }
    if (visited != stages.size()) {
        throw std::runtime_error("StageGraph: cycle detected (visited " +
            std::to_string(visited) + " of " + std::to_string(stages.size()) +
            " stages)");
    }
    // 4. Refcounts on outputs ≥ actual consumer counts.
    struct LocalKeyHash {
        std::size_t operator()(const std::pair<std::string,int>& k) const noexcept {
            return std::hash<std::string>{}(k.first) ^ (std::hash<int>{}(k.second) << 1);
        }
    };
    std::unordered_map<std::pair<std::string,int>, int, LocalKeyHash> use;
    for (const auto& s : stages) {
        for (const auto& in : s.inputs) {
            use[{in.stage_id, in.slot}]++;
        }
    }
    for (const auto& s : stages) {
        for (std::size_t slot = 0; slot < s.output_consumers.size(); ++slot) {
            int declared = s.output_consumers[slot];
            int actual = use[{s.id, static_cast<int>(slot)}];
            if (declared < actual) {
                throw std::runtime_error("StageGraph: stage '" + s.id +
                    "' slot " + std::to_string(slot) +
                    " declares " + std::to_string(declared) +
                    " consumers but graph has " + std::to_string(actual));
            }
        }
    }
}

}  // namespace foxburrow
