// test_gpu — exercises Gpu / Gpus identity, status, state transitions,
// memory APIs, NUMA detection.
//
// Requires at least one CUDA device. Skips with PASS-no-cuda if cudart
// reports no devices.
//
// Standalone (no test framework). Exit non-zero on failure.

#include "foxburrow/event_bus.hpp"
#include "foxburrow/events.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/gpus.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string>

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

#define EXPECT_EQ_INT(a, b)                                                 \
    do {                                                                    \
        long long _a = static_cast<long long>(a);                           \
        long long _b = static_cast<long long>(b);                           \
        if (_a != _b) {                                                     \
            ++failures;                                                     \
            std::fprintf(stderr, "FAIL %s:%d  %s == %s  (%lld != %lld)\n",  \
                         __FILE__, __LINE__, #a, #b, _a, _b);               \
        }                                                                   \
    } while (0)

bool has_cuda() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

void test_init_then_enumerate() {
    foxburrow::EventBus bus;
    foxburrow::Gpus::reset_for_tests();
    foxburrow::Gpus::init(bus);

    auto& gpus = foxburrow::Gpus::instance();
    EXPECT(gpus.count() >= 1);

    for (std::size_t i = 0; i < gpus.count(); ++i) {
        auto& g = gpus[static_cast<int>(i)];
        EXPECT_EQ_INT(g.index(), static_cast<int>(i));
        EXPECT(!g.name().empty());
        EXPECT(g.uuid().find("GPU-") == 0);
        EXPECT(g.compute_capability() > 0);
        EXPECT(g.total_vram_bytes() > 0);
        // free <= total is the only invariant we can assume here
        EXPECT(g.free_vram_bytes() <= g.total_vram_bytes());
        // power on, ready by default
        EXPECT(g.power_status() == foxburrow::Gpu::Power::Online);
        EXPECT(g.busy_status()  == foxburrow::Gpu::Busy::Ready);
        EXPECT_EQ_INT(g.error_count(), 0);
        // numa_node should be >= 0 on Linux (sysfs returns -1 → mapped to 0)
        EXPECT(g.cpu_numa_node() >= 0);
    }
}

void test_double_init_throws() {
    foxburrow::EventBus bus;
    foxburrow::Gpus::reset_for_tests();
    foxburrow::Gpus::init(bus);
    bool threw = false;
    try { foxburrow::Gpus::init(bus); }
    catch (const foxburrow::GpusError&) { threw = true; }
    EXPECT(threw);
}

void test_by_uuid_roundtrip() {
    foxburrow::EventBus bus;
    foxburrow::Gpus::reset_for_tests();
    foxburrow::Gpus::init(bus);
    auto& gpus = foxburrow::Gpus::instance();
    auto& g0   = gpus[0];
    auto* lookup = gpus.by_uuid(g0.uuid());
    EXPECT(lookup == &g0);
    EXPECT(gpus.by_uuid("GPU-does-not-exist") == nullptr);
}

void test_filter() {
    foxburrow::EventBus bus;
    foxburrow::Gpus::reset_for_tests();
    foxburrow::Gpus::init(bus);
    auto& gpus = foxburrow::Gpus::instance();

    auto all = gpus.filter([](const foxburrow::Gpu&) { return true; });
    EXPECT_EQ_INT(all.size(), gpus.count());

    auto none = gpus.filter([](const foxburrow::Gpu&) { return false; });
    EXPECT_EQ_INT(none.size(), 0);

    auto blackwell = gpus.filter([](const foxburrow::Gpu& g) {
        return g.arch() == foxburrow::GpuArch::Blackwell;
    });
    // Just exercise the path; count not asserted (depends on hardware).
    (void)blackwell;
}

void test_state_transitions_publish_events() {
    foxburrow::EventBus bus;
    foxburrow::Gpus::reset_for_tests();
    foxburrow::Gpus::init(bus);

    auto& g = foxburrow::Gpus::instance()[0];

    std::atomic<int> offlines{0};
    std::atomic<int> onlines{0};
    std::atomic<int> busys{0};
    std::atomic<int> readys{0};
    bus.subscribe<foxburrow::GpuOffline>([&](const auto& e) {
        if (e.index == 0) offlines.fetch_add(1);
    });
    bus.subscribe<foxburrow::GpuOnline>([&](const auto& e) {
        if (e.index == 0) onlines.fetch_add(1);
    });
    bus.subscribe<foxburrow::GpuBusy>([&](const auto& e) {
        if (e.index == 0) busys.fetch_add(1);
    });
    bus.subscribe<foxburrow::GpuReady>([&](const auto& e) {
        if (e.index == 0) readys.fetch_add(1);
    });

    g.go_offline("test fault");
    g.go_offline("redundant — should not double-fire");
    g.go_online();
    g.go_online();           // idempotent
    g.set_busy();
    g.set_busy();            // idempotent
    g.set_ready();
    g.set_ready();           // idempotent
    bus.flush();

    EXPECT_EQ_INT(offlines.load(), 1);
    EXPECT_EQ_INT(onlines.load(),  1);
    EXPECT_EQ_INT(busys.load(),    1);
    EXPECT_EQ_INT(readys.load(),   1);

    EXPECT(g.power_status() == foxburrow::Gpu::Power::Online);
    EXPECT(g.busy_status()  == foxburrow::Gpu::Busy::Ready);
    EXPECT(g.offline_reason().empty());
    EXPECT(g.error_count() >= 1);  // go_offline bumps error_count
}

void test_throttle_producer_emits_on_transition() {
    foxburrow::EventBus bus;
    foxburrow::Gpus::reset_for_tests();
    foxburrow::Gpus::init(bus);
    auto& g = foxburrow::Gpus::instance()[0];

    std::atomic<int> throttle_starts{0};
    std::atomic<int> throttle_ends{0};
    std::atomic<int> last_temp{-1};
    bus.subscribe<foxburrow::GpuThrottle>([&](const auto& e) {
        if (e.index != 0) return;
        last_temp.store(e.temperature_c);
        if (e.throttling) throttle_starts.fetch_add(1);
        else              throttle_ends.fetch_add(1);
    });

    g.set_throttling(false, 35);   // initial false — idempotent (already false)
    g.set_throttling(true,  88);   // transition → 1 start
    g.set_throttling(true,  90);   // idempotent on value, temp updates
    g.set_throttling(false, 70);   // transition → 1 end
    g.set_throttling(false, 65);   // idempotent
    bus.flush();

    EXPECT_EQ_INT(throttle_starts.load(), 1);
    EXPECT_EQ_INT(throttle_ends.load(),   1);
    // last_temp came from the transition event (set_throttling(false,70));
    // the subsequent (false,65) is idempotent on value so doesn't emit but
    // still updates the underlying atomic.
    EXPECT_EQ_INT(last_temp.load(),       70);
    EXPECT(!g.throttled_now());
    EXPECT_EQ_INT(g.temperature_c(),      65);
}

void test_record_error_bumps_counter() {
    foxburrow::EventBus bus;
    foxburrow::Gpus::reset_for_tests();
    foxburrow::Gpus::init(bus);
    auto& g = foxburrow::Gpus::instance()[0];
    auto before = g.error_count();
    g.record_error();
    g.record_error();
    EXPECT_EQ_INT(g.error_count(), before + 2);
}

void test_instance_before_init_throws() {
    foxburrow::Gpus::reset_for_tests();
    bool threw = false;
    try { (void)foxburrow::Gpus::instance(); }
    catch (const foxburrow::GpusError&) { threw = true; }
    EXPECT(threw);
}

}  // namespace

int main() {
    if (!has_cuda()) {
        std::printf("test_gpu: SKIP no CUDA device\n");
        return 0;
    }

    test_instance_before_init_throws();
    test_init_then_enumerate();
    test_double_init_throws();
    test_by_uuid_roundtrip();
    test_filter();
    test_state_transitions_publish_events();
    test_throttle_producer_emits_on_transition();
    test_record_error_bumps_counter();

    foxburrow::Gpus::reset_for_tests();

    if (failures == 0) {
        std::printf("test_gpu: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "test_gpu: %d failure(s)\n", failures);
    return 1;
}
