// EventBus — typed in-process pub/sub for the redesign.
//
// Design:
//   - One bus, one dispatcher thread. Publishers enqueue events; the
//     dispatcher pops and invokes subscriber callbacks on its own thread.
//     Slow subscribers cannot block publishers.
//   - Typed by event struct. publish<E>(e) finds subscribers registered
//     against typeid(E); subscribe<E>(cb) registers a callback.
//   - Subscriber list is snapshotted at publish time. Subscriptions
//     created after a publish but before the dispatcher drains the event
//     will NOT see that event — standard pub/sub semantics.
//
// Step 0 status: scaffold only. No subsystem subscribes or publishes yet.
// Event struct definitions live in `events.hpp` (to be added with the
// first real publisher in Step 1).

#pragma once

#include <any>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <typeindex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace foxburrow {

// Stable handle returned by subscribe(). Pass to unsubscribe() to detach.
// A SubscriberId is unique across the whole bus and never reused.
using SubscriberId = std::uint64_t;

class EventBus {
public:
    EventBus();
    ~EventBus();

    EventBus(const EventBus&) = delete;
    EventBus& operator=(const EventBus&) = delete;

    // Register a callback to be invoked (on the dispatcher thread) for every
    // future publish<E>(...). Returns a SubscriberId for unsubscribe().
    template <class E>
    SubscriberId subscribe(std::function<void(const E&)> cb);

    // Detach a previously-registered subscriber. Safe to call from any
    // thread, including from inside a subscriber callback (the detach takes
    // effect on the NEXT publish; any in-flight dispatch already snapshotted
    // the callback list).
    void unsubscribe(SubscriberId id);

    // Snapshot the current subscriber list for E, queue an invocation of
    // each on the dispatcher thread. Returns immediately.
    template <class E>
    void publish(const E& evt);

    // Block until the dispatcher has finished processing every event
    // enqueued at the moment of the call. Useful in tests and in
    // shutdown sequencing. Does NOT block new events; just drains
    // what's already queued.
    void flush();

    // For tests / introspection.
    std::size_t subscriber_count_for(std::type_index type) const;
    std::size_t pending_event_count() const;

private:
    struct SubscriberEntry {
        SubscriberId id;
        std::any callback;  // std::function<void(const E&)>
    };

    // Lookup once per publish; copy out callbacks while holding subs_mu_,
    // release lock, then enqueue.
    template <class E>
    std::vector<std::function<void(const E&)>> snapshot_subscribers();

    void enqueue_dispatch(std::function<void()> work);
    void dispatcher_loop();

    mutable std::mutex subs_mu_;
    std::unordered_map<std::type_index, std::vector<SubscriberEntry>> subs_;
    std::atomic<SubscriberId> next_id_{1};

    mutable std::mutex                                  queue_mu_;
    std::condition_variable                             queue_cv_;
    std::queue<std::function<void()>>                   queue_;
    std::atomic<std::size_t>                            in_flight_{0};
    std::condition_variable                             drained_cv_;

    std::atomic<bool> shutdown_{false};
    std::thread       dispatcher_;
};

// ============================================================================
// Template implementations (must live in the header).
// ============================================================================

template <class E>
SubscriberId EventBus::subscribe(std::function<void(const E&)> cb) {
    SubscriberId id = next_id_.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(subs_mu_);
    subs_[std::type_index(typeid(E))].push_back(
        SubscriberEntry{id, std::any{std::move(cb)}});
    return id;
}

template <class E>
std::vector<std::function<void(const E&)>>
EventBus::snapshot_subscribers() {
    std::vector<std::function<void(const E&)>> out;
    std::lock_guard<std::mutex> lk(subs_mu_);
    auto it = subs_.find(std::type_index(typeid(E)));
    if (it == subs_.end()) return out;
    out.reserve(it->second.size());
    for (const auto& entry : it->second) {
        out.push_back(
            std::any_cast<const std::function<void(const E&)>&>(entry.callback));
    }
    return out;
}

template <class E>
void EventBus::publish(const E& evt) {
    auto callbacks = snapshot_subscribers<E>();
    if (callbacks.empty()) return;
    enqueue_dispatch(
        [evt_copy = evt, cbs = std::move(callbacks)]() mutable {
            for (auto& cb : cbs) {
                try {
                    cb(evt_copy);
                } catch (...) {
                    // Swallow — a misbehaving subscriber must not take down
                    // the dispatcher. The subscriber owns its own error
                    // reporting (logs, metrics, etc.).
                }
            }
        });
}

}  // namespace foxburrow
