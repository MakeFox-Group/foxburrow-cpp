#include "foxburrow/event_bus.hpp"

#include <algorithm>

namespace foxburrow {

EventBus::EventBus()
    : dispatcher_([this] { dispatcher_loop(); }) {}

EventBus::~EventBus() {
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        shutdown_.store(true, std::memory_order_release);
    }
    queue_cv_.notify_all();
    if (dispatcher_.joinable()) dispatcher_.join();
}

void EventBus::unsubscribe(SubscriberId id) {
    std::lock_guard<std::mutex> lk(subs_mu_);
    for (auto& [type, vec] : subs_) {
        auto new_end = std::remove_if(
            vec.begin(), vec.end(),
            [id](const SubscriberEntry& e) { return e.id == id; });
        vec.erase(new_end, vec.end());
    }
}

void EventBus::enqueue_dispatch(std::function<void()> work) {
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        queue_.push(std::move(work));
        in_flight_.fetch_add(1, std::memory_order_acq_rel);
    }
    queue_cv_.notify_one();
}

void EventBus::flush() {
    std::unique_lock<std::mutex> lk(queue_mu_);
    drained_cv_.wait(lk, [this] {
        return queue_.empty() && in_flight_.load(std::memory_order_acquire) == 0;
    });
}

void EventBus::dispatcher_loop() {
    for (;;) {
        std::function<void()> work;
        {
            std::unique_lock<std::mutex> lk(queue_mu_);
            queue_cv_.wait(lk, [this] {
                return !queue_.empty()
                    || shutdown_.load(std::memory_order_acquire);
            });
            if (queue_.empty()
                && shutdown_.load(std::memory_order_acquire)) return;
            work = std::move(queue_.front());
            queue_.pop();
        }

        // Invoke off-lock so subscribers can publish further events without
        // deadlocking.
        work();

        if (in_flight_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> lk(queue_mu_);
            if (queue_.empty()) drained_cv_.notify_all();
        }
    }
}

std::size_t EventBus::subscriber_count_for(std::type_index type) const {
    std::lock_guard<std::mutex> lk(subs_mu_);
    auto it = subs_.find(type);
    return it == subs_.end() ? 0 : it->second.size();
}

std::size_t EventBus::pending_event_count() const {
    std::lock_guard<std::mutex> lk(queue_mu_);
    return queue_.size();
}

}  // namespace foxburrow
