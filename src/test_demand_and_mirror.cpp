// test_demand_and_mirror — DemandTracker + PinnedHostCache policy.

#include "foxburrow/demand_tracker.hpp"
#include "foxburrow/event_bus.hpp"
#include "foxburrow/events.hpp"
#include "foxburrow/model.hpp"
#include "foxburrow/pinned_host_cache.hpp"

#include <cstdio>
#include <thread>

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

void test_demand_zero_initial() {
    foxburrow::DemandTracker::reset_for_tests();
    auto& d = foxburrow::DemandTracker::instance();
    EXPECT(d.demand("anything") == 0.0);
    EXPECT(d.tracked_label_count() == 0);
}

void test_demand_grows_with_requests() {
    foxburrow::DemandTracker::reset_for_tests();
    auto& d = foxburrow::DemandTracker::instance();
    d.record_request("model_a");
    d.record_request("model_a");
    d.record_request("model_a");
    // Just-recorded → exp(0) = 1 each → total ≈ 3.
    auto val = d.demand("model_a");
    EXPECT(val > 2.9 && val <= 3.0);
}

void test_demand_top_orders_descending() {
    foxburrow::DemandTracker::reset_for_tests();
    auto& d = foxburrow::DemandTracker::instance();
    for (int i = 0; i < 5; ++i) d.record_request("hot");
    for (int i = 0; i < 2; ++i) d.record_request("warm");
    d.record_request("cold");
    auto t = d.top(3);
    EXPECT(t.size() == 3);
    EXPECT(t[0].first == "hot");
    EXPECT(t[1].first == "warm");
    EXPECT(t[2].first == "cold");
    EXPECT(t[0].second > t[1].second);
    EXPECT(t[1].second > t[2].second);
}

void test_demand_subscribes_to_event_bus() {
    foxburrow::EventBus bus;
    foxburrow::DemandTracker::reset_for_tests();
    auto& d = foxburrow::DemandTracker::instance();
    d.attach(bus);

    foxburrow::DemandUpdated e{
        foxburrow::ModelRef{foxburrow::ModelFamily::SDXL,
                            foxburrow::ModelSubkind::SdxlUnet, "xavier"},
        3.0};
    bus.publish(e);
    bus.flush();
    // Weight=3.0 → 3 record_requests → demand ≈ 3.
    EXPECT(d.demand("xavier") > 2.9);
    d.detach();
}

void test_pin_state_tracks_mirror_events() {
    foxburrow::EventBus bus;
    foxburrow::DemandTracker::reset_for_tests();
    foxburrow::PinnedHostCache::reset_for_tests();
    auto& d = foxburrow::DemandTracker::instance();
    auto& c = foxburrow::PinnedHostCache::instance();
    c.attach(bus, &d);

    EXPECT(c.pin_state("xavier") == foxburrow::PinnedHostCache::Pin::None);

    bus.publish(foxburrow::PinnedMirrorAdded{"xavier", 0, 1ull << 20});
    bus.flush();
    EXPECT(c.pin_state("xavier") == foxburrow::PinnedHostCache::Pin::N0);

    bus.publish(foxburrow::PinnedMirrorAdded{"xavier", 1, 1ull << 20});
    bus.flush();
    EXPECT(c.pin_state("xavier") == foxburrow::PinnedHostCache::Pin::Both);

    bus.publish(foxburrow::PinnedMirrorEvicted{"xavier", 0, 1ull << 20});
    bus.flush();
    EXPECT(c.pin_state("xavier") == foxburrow::PinnedHostCache::Pin::N1);

    c.detach();
}

void test_should_mirror_requires_demand_threshold() {
    foxburrow::EventBus bus;
    foxburrow::DemandTracker::reset_for_tests();
    foxburrow::PinnedHostCache::reset_for_tests();
    auto& d = foxburrow::DemandTracker::instance();
    auto& c = foxburrow::PinnedHostCache::instance();
    foxburrow::PinnedHostCacheConfig cfg;
    cfg.mirror_demand_threshold = 3.0;
    cfg.cap_n0_bytes = 100ull << 30;
    cfg.cap_n1_bytes = 100ull << 30;
    c.configure(cfg);
    c.attach(bus, &d);

    EXPECT(!c.should_mirror("low_demand", 0, 1, 1 << 20));

    for (int i = 0; i < 5; ++i) d.record_request("hot");
    EXPECT(c.should_mirror("hot", 0, 1, 1 << 20));

    c.detach();
}

void test_pick_mirror_to_drop_respects_hysteresis() {
    foxburrow::EventBus bus;
    foxburrow::DemandTracker::reset_for_tests();
    foxburrow::PinnedHostCache::reset_for_tests();
    auto& d = foxburrow::DemandTracker::instance();
    auto& c = foxburrow::PinnedHostCache::instance();
    foxburrow::PinnedHostCacheConfig cfg;
    cfg.mirror_demand_threshold = 3.0;
    cfg.drop_ratio              = 0.5;   // drop below 1.5
    c.configure(cfg);
    c.attach(bus, &d);

    // Mirror two models: "stillhot" (demand 5, > drop threshold) and
    // "cooling" (demand 1, < drop threshold).
    bus.publish(foxburrow::PinnedMirrorAdded{"stillhot", 0, 1ull << 20});
    bus.publish(foxburrow::PinnedMirrorAdded{"stillhot", 1, 1ull << 20});
    bus.publish(foxburrow::PinnedMirrorAdded{"cooling", 0, 1ull << 20});
    bus.publish(foxburrow::PinnedMirrorAdded{"cooling", 1, 1ull << 20});
    bus.flush();

    for (int i = 0; i < 5; ++i) d.record_request("stillhot");
    d.record_request("cooling");

    // Pick from node 1: should choose "cooling" (low demand) over
    // "stillhot" (still above hysteresis).
    auto victim = c.pick_mirror_to_drop(1);
    EXPECT(victim == "cooling");

    c.detach();
}

void test_pick_mirror_to_drop_never_drops_only_copy() {
    foxburrow::EventBus bus;
    foxburrow::DemandTracker::reset_for_tests();
    foxburrow::PinnedHostCache::reset_for_tests();
    auto& d = foxburrow::DemandTracker::instance();
    auto& c = foxburrow::PinnedHostCache::instance();
    foxburrow::PinnedHostCacheConfig cfg;
    cfg.mirror_demand_threshold = 3.0;
    cfg.drop_ratio              = 0.5;
    c.configure(cfg);
    c.attach(bus, &d);

    // Only one copy on node 1.
    bus.publish(foxburrow::PinnedMirrorAdded{"loner", 1, 1ull << 20});
    bus.flush();
    EXPECT(c.pick_mirror_to_drop(1) == "");

    c.detach();
}

// register_primary + DemandUpdated subscriber installs a mirror when
// demand crosses threshold. Uses no real PinnedSlotPool (pool is null),
// so the mirror install bails before acquiring — but the bookkeeping
// path (primaries_ tracking + immediate-check on register) is covered.
void test_register_primary_tracks_and_unregisters() {
    foxburrow::EventBus bus;
    foxburrow::DemandTracker::reset_for_tests();
    foxburrow::PinnedHostCache::reset_for_tests();
    auto& d = foxburrow::DemandTracker::instance();
    auto& c = foxburrow::PinnedHostCache::instance();
    foxburrow::PinnedHostCacheConfig cfg;
    cfg.mirror_demand_threshold = 3.0;
    cfg.cap_n0_bytes = 100ull << 30;
    cfg.cap_n1_bytes = 100ull << 30;
    c.configure(cfg);
    c.attach(bus, &d);

    EXPECT(c.registered_primary_count() == 0);

    // Register with pool=nullptr → maybe_install_mirror_locked bails
    // at the pool-null check (returns false). Registration itself
    // succeeds.
    char fake_buf[16];
    c.register_primary("warm_label",
                       static_cast<const void*>(fake_buf),
                       sizeof(fake_buf), 0,
                       /*pool=*/nullptr,
                       /*source_id=*/&fake_buf[0]);
    EXPECT(c.registered_primary_count() == 1);

    // Drive demand high — subscriber wakes up but still bails on null pool.
    for (int i = 0; i < 5; ++i) d.record_request("warm_label");
    bus.publish(foxburrow::DemandUpdated{
        foxburrow::ModelRef{foxburrow::ModelFamily::SDXL,
                            foxburrow::ModelSubkind::SdxlUnet, "warm_label"},
        1.0});
    bus.flush();
    // Still no mirror because pool was null.
    EXPECT(c.pin_state("warm_label") == foxburrow::PinnedHostCache::Pin::None);

    c.unregister_primary("warm_label", &fake_buf[0]);
    EXPECT(c.registered_primary_count() == 0);

    c.detach();
}

// release_mirror publishes PinnedMirrorEvicted. (The full try_mirror
// path needs a real PinnedSlotPool with two NUMA nodes — covered by
// test_pinned_pool_numa + the live daemon soak harness. Here we just
// exercise the bookkeeping + emit path so a regression in
// release_mirror surfaces as a unit-test failure.)
void test_release_mirror_publishes_evicted() {
    foxburrow::EventBus bus;
    foxburrow::DemandTracker::reset_for_tests();
    foxburrow::PinnedHostCache::reset_for_tests();
    auto& d = foxburrow::DemandTracker::instance();
    auto& c = foxburrow::PinnedHostCache::instance();
    c.attach(bus, &d);

    int evicted_seen = 0;
    bus.subscribe<foxburrow::PinnedMirrorEvicted>(
        [&](const foxburrow::PinnedMirrorEvicted&) { ++evicted_seen; });

    // Seed an "added" copy so release_mirror has something to bookkeep
    // (otherwise the publish still fires but pin_state stays None).
    bus.publish(foxburrow::PinnedMirrorAdded{"hot", 1, 100ull << 20});
    bus.flush();
    EXPECT(c.pin_state("hot") == foxburrow::PinnedHostCache::Pin::N1);

    // Fake slot — release_mirror only uses ptr/bytes/node fields.
    foxburrow::PinnedSlotPool::Slot fake{
        reinterpret_cast<void*>(0xDEADBEEF), 100ull << 20, 0, 1};
    c.release_mirror("hot", fake);
    bus.flush();

    EXPECT(evicted_seen == 1);
    EXPECT(c.pin_state("hot") == foxburrow::PinnedHostCache::Pin::None);

    c.detach();
}

}  // namespace

int main() {
    test_demand_zero_initial();
    test_demand_grows_with_requests();
    test_demand_top_orders_descending();
    test_demand_subscribes_to_event_bus();
    test_pin_state_tracks_mirror_events();
    test_should_mirror_requires_demand_threshold();
    test_pick_mirror_to_drop_respects_hysteresis();
    test_pick_mirror_to_drop_never_drops_only_copy();
    test_release_mirror_publishes_evicted();
    test_register_primary_tracks_and_unregisters();

    foxburrow::DemandTracker::reset_for_tests();
    foxburrow::PinnedHostCache::reset_for_tests();

    if (failures == 0) {
        std::printf("test_demand_and_mirror: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "test_demand_and_mirror: %d failure(s)\n", failures);
    return 1;
}
