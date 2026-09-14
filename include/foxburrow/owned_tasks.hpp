#pragma once

#include <atomic>
#include <list>
#include <memory>
#include <thread>
#include <utility>
#include "foxburrow/vmm_space.hpp"
#include "foxburrow/stage_resource_plan.hpp"

namespace foxburrow {

// Single-owner task group: the scheduling thread starts tasks; after that
// thread has joined, its owner drains this group before destroying resources
// captured by the tasks. Completed thread handles are reaped on each start.
class OwnedTasks {
public:
    OwnedTasks() = default;
    ~OwnedTasks() { join(); }
    OwnedTasks(const OwnedTasks&) = delete;
    OwnedTasks& operator=(const OwnedTasks&) = delete;

    template<class Task>
    void start(Task&& task) {
        for (auto it = workers_.begin(); it != workers_.end();) {
            if (it->finished->load(std::memory_order_acquire)) {
                it->thread.join();
                it = workers_.erase(it);
            } else {
                ++it;
            }
        }

        // Allocate the node and completion flag before creating a thread.
        // A failed allocation/spawn leaves no unowned joinable thread.
        auto finished = std::make_shared<std::atomic<bool>>(false);
        workers_.emplace_back();
        try {
            auto& worker = workers_.back();
            worker.finished = finished;
            worker.thread = std::thread(
                [finished, execution = fb::ExecutionScope::current(),
                 plan = StageResourcePlanScope::current(),
                 task = std::forward<Task>(task)]() mutable {
                    fb::ExecutionScope scope(execution);
                    StageResourcePlanScope plan_scope(plan);
                    // Task entry points own exception reporting and recovery.
                    task();
                    finished->store(true, std::memory_order_release);
                });
        } catch (...) {
            workers_.pop_back();
            throw;
        }
    }

    void join() {
        for (auto& worker : workers_)
            if (worker.thread.joinable()) worker.thread.join();
        workers_.clear();
    }

private:
    struct Worker {
        std::shared_ptr<std::atomic<bool>> finished;
        std::thread thread;
    };
    std::list<Worker> workers_;
};

}  // namespace foxburrow
