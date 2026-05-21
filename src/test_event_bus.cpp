// test_event_bus — covers EventBus pub/sub semantics, thread safety,
// type isolation, unsubscribe, and flush.
//
// Standalone binary (no test framework). Exits non-zero on first failure.

#include "foxburrow/event_bus.hpp"
#include "foxburrow/events.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {

int failures = 0;

#define EXPECT(cond)                                                        \
    do {                                                                    \
        if (!(cond)) {                                                      \
            ++failures;                                                     \
            std::fprintf(stderr, "FAIL %s:%d  %s\n",                        \
                         __FILE__, __LINE__, #cond);                        \
        }                                                                   \
    } while (0)

#define EXPECT_EQ(a, b)                                                     \
    do {                                                                    \
        auto _a = (a);                                                      \
        auto _b = (b);                                                      \
        if (_a != _b) {                                                     \
            ++failures;                                                     \
            std::fprintf(stderr, "FAIL %s:%d  %s == %s  (%s != %s)\n",      \
                         __FILE__, __LINE__, #a, #b,                        \
                         std::to_string(_a).c_str(),                        \
                         std::to_string(_b).c_str());                       \
        }                                                                   \
    } while (0)

struct EvA { int v; };
struct EvB { std::string s; };

void test_no_subscribers_no_crash() {
    foxburrow::EventBus bus;
    bus.publish(EvA{42});
    bus.flush();
}

void test_single_subscriber_receives() {
    foxburrow::EventBus bus;
    std::atomic<int> got{0};
    bus.subscribe<EvA>([&](const EvA& e) { got.store(e.v); });
    bus.publish(EvA{7});
    bus.flush();
    EXPECT_EQ(got.load(), 7);
}

void test_multiple_subscribers_all_receive() {
    foxburrow::EventBus bus;
    std::atomic<int> count{0};
    for (int i = 0; i < 5; ++i) {
        bus.subscribe<EvA>([&](const EvA&) { count.fetch_add(1); });
    }
    bus.publish(EvA{1});
    bus.flush();
    EXPECT_EQ(count.load(), 5);
}

void test_unsubscribe_takes_effect() {
    foxburrow::EventBus bus;
    std::atomic<int> count{0};
    foxburrow::SubscriberId a =
        bus.subscribe<EvA>([&](const EvA&) { count.fetch_add(1); });
    bus.subscribe<EvA>([&](const EvA&) { count.fetch_add(10); });
    bus.publish(EvA{1});
    bus.flush();
    EXPECT_EQ(count.load(), 11);

    bus.unsubscribe(a);
    bus.publish(EvA{1});
    bus.flush();
    EXPECT_EQ(count.load(), 21);  // 11 + 10 from remaining subscriber only
}

void test_type_isolation() {
    foxburrow::EventBus bus;
    std::atomic<int> a_count{0};
    std::atomic<int> b_count{0};
    bus.subscribe<EvA>([&](const EvA&) { a_count.fetch_add(1); });
    bus.subscribe<EvB>([&](const EvB&) { b_count.fetch_add(1); });
    bus.publish(EvA{1});
    bus.publish(EvA{2});
    bus.publish(EvB{"hi"});
    bus.flush();
    EXPECT_EQ(a_count.load(), 2);
    EXPECT_EQ(b_count.load(), 1);
}

void test_event_payload_preserved() {
    foxburrow::EventBus bus;
    std::string seen;
    bus.subscribe<EvB>([&](const EvB& e) { seen = e.s; });
    bus.publish(EvB{"hello world"});
    bus.flush();
    EXPECT(seen == "hello world");
}

void test_subscriber_added_after_publish_misses_event() {
    foxburrow::EventBus bus;
    std::atomic<int> count{0};
    bus.subscribe<EvA>([&](const EvA&) { count.fetch_add(1); });
    bus.publish(EvA{1});
    bus.flush();
    EXPECT_EQ(count.load(), 1);

    // New subscriber added after the publish should NOT see the event,
    // since the subscriber list is snapshotted at publish time.
    std::atomic<int> late_count{0};
    bus.subscribe<EvA>([&](const EvA&) { late_count.fetch_add(1); });
    bus.flush();
    EXPECT_EQ(late_count.load(), 0);

    // But it sees the NEXT event.
    bus.publish(EvA{2});
    bus.flush();
    EXPECT_EQ(late_count.load(), 1);
    EXPECT_EQ(count.load(), 2);
}

void test_concurrent_publish_from_many_threads() {
    foxburrow::EventBus bus;
    std::atomic<int> total{0};
    bus.subscribe<EvA>([&](const EvA& e) { total.fetch_add(e.v); });

    constexpr int kThreads = 16;
    constexpr int kPerThread = 500;
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&] {
            for (int i = 0; i < kPerThread; ++i) bus.publish(EvA{1});
        });
    }
    for (auto& th : threads) th.join();
    bus.flush();
    EXPECT_EQ(total.load(), kThreads * kPerThread);
}

void test_subscriber_throwing_does_not_break_bus() {
    foxburrow::EventBus bus;
    std::atomic<int> good_count{0};
    bus.subscribe<EvA>([&](const EvA&) { throw std::runtime_error("boom"); });
    bus.subscribe<EvA>([&](const EvA&) { good_count.fetch_add(1); });
    bus.publish(EvA{1});
    bus.publish(EvA{2});
    bus.flush();
    EXPECT_EQ(good_count.load(), 2);
}

void test_flush_blocks_until_drained() {
    foxburrow::EventBus bus;
    std::atomic<int> count{0};
    bus.subscribe<EvA>([&](const EvA&) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        count.fetch_add(1);
    });
    for (int i = 0; i < 5; ++i) bus.publish(EvA{1});
    bus.flush();
    EXPECT_EQ(count.load(), 5);
}

void test_pending_count_and_subscriber_count() {
    foxburrow::EventBus bus;
    EXPECT_EQ(bus.subscriber_count_for(std::type_index(typeid(EvA))),
              static_cast<std::size_t>(0));
    bus.subscribe<EvA>([&](const EvA&) {});
    bus.subscribe<EvA>([&](const EvA&) {});
    EXPECT_EQ(bus.subscriber_count_for(std::type_index(typeid(EvA))),
              static_cast<std::size_t>(2));
}

// PLAN.md §8 Q3: every value in the foxburrow::ErrorClass enum must
// produce a non-empty, distinct string via to_string(), AND those
// strings are the contract the C# side mirrors in ErrorClass.cs.
// If you add a value here, add it on the bot side too.
void test_error_class_strings_distinct_and_non_empty() {
    using foxburrow::ErrorClass;
    constexpr ErrorClass kAll[] = {
        ErrorClass::Unknown,
        ErrorClass::Retryable,
        ErrorClass::ParamInvalid,
        ErrorClass::ModelNotFound,
        ErrorClass::OutOfMemoryHard,
        ErrorClass::GpuFault,
        ErrorClass::Cancelled,
    };
    std::set<std::string> seen;
    for (auto ec : kAll) {
        std::string s = foxburrow::to_string(ec);
        EXPECT(!s.empty());
        EXPECT(seen.insert(s).second);   // distinct
    }
    EXPECT(seen.size() == sizeof(kAll) / sizeof(kAll[0]));
}

}  // namespace

int main() {
    test_no_subscribers_no_crash();
    test_single_subscriber_receives();
    test_multiple_subscribers_all_receive();
    test_unsubscribe_takes_effect();
    test_type_isolation();
    test_event_payload_preserved();
    test_subscriber_added_after_publish_misses_event();
    test_concurrent_publish_from_many_threads();
    test_subscriber_throwing_does_not_break_bus();
    test_flush_blocks_until_drained();
    test_pending_count_and_subscriber_count();
    test_error_class_strings_distinct_and_non_empty();

    if (failures == 0) {
        std::printf("test_event_bus: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "test_event_bus: %d failure(s)\n", failures);
    return 1;
}
