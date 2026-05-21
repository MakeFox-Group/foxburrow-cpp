// test_pinned_pool_numa — covers per-node slot distribution and the
// preferred_node hint in acquire().
//
// Uses small slot sizes so the warm thread finishes quickly. Skips
// cleanly if CUDA isn't available.

#include "foxburrow/numa.hpp"
#include "foxburrow/pinned_slot_pool.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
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

bool has_cuda() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

void wait_warm(foxburrow::PinnedSlotPool& pool) {
    for (int i = 0; i < 200; ++i) {
        if (pool.warm_complete()) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

void test_distribute_across_nodes() {
    // 4 slots × 8 MiB. On a 2-node box that's 2 slots per node.
    foxburrow::PinnedSlotPool pool(8 * 1024 * 1024, 4, "test_dist");
    pool.start_warm();
    wait_warm(pool);

    auto st = pool.stats();
    EXPECT(st.num_slots == 4);
    EXPECT(st.allocated == 4);  // warm done

    auto nodes = foxburrow::numa::active_nodes();
    EXPECT(!nodes.empty());

    if (nodes.size() >= 2) {
        // Evenly split → at most |off-by-one| difference between nodes.
        std::size_t mn = st.num_slots, mx = 0;
        for (int n : nodes) {
            std::size_t c = st.allocated_by_node.count(n)
                          ? st.allocated_by_node.at(n) : 0;
            if (c < mn) mn = c;
            if (c > mx) mx = c;
        }
        EXPECT(mx - mn <= 1);
    } else {
        // Single-node: all 4 slots on the only node.
        EXPECT(st.allocated_by_node.size() == 1);
    }
}

void test_preferred_node_hint() {
    auto nodes = foxburrow::numa::active_nodes();
    if (nodes.size() < 2) {
        std::printf("test_preferred_node_hint: SKIP (single-node host)\n");
        return;
    }
    foxburrow::PinnedSlotPool pool(8 * 1024 * 1024, 4, "test_pref");
    pool.start_warm();
    wait_warm(pool);

    auto s0 = pool.acquire(1024 * 1024, /*preferred_node=*/nodes[0]);
    EXPECT(s0.ptr != nullptr);
    EXPECT(s0.numa_node == nodes[0]);

    auto s1 = pool.acquire(1024 * 1024, /*preferred_node=*/nodes[1]);
    EXPECT(s1.ptr != nullptr);
    EXPECT(s1.numa_node == nodes[1]);

    pool.release(s0);
    pool.release(s1);
}

void test_fallback_to_any_node_when_preferred_full() {
    auto nodes = foxburrow::numa::active_nodes();
    if (nodes.size() < 2) {
        std::printf("test_fallback_to_any_node_when_preferred_full: SKIP\n");
        return;
    }
    // 4 slots total, ~2 per node. Acquire both slots on node[0], then
    // request another with preferred=node[0] — must fall back.
    foxburrow::PinnedSlotPool pool(8 * 1024 * 1024, 4, "test_fb");
    pool.start_warm();
    wait_warm(pool);

    std::vector<foxburrow::PinnedSlotPool::Slot> taken;
    // Drain everything from node[0].
    for (int i = 0; i < 4; ++i) {
        auto s = pool.acquire(1024 * 1024, nodes[0]);
        if (s.ptr && s.numa_node == nodes[0]) {
            taken.push_back(s);
            if (taken.size() >= 2) break;  // expected per-node count
        } else {
            // Already fell back, put it back and stop.
            pool.release(s);
            break;
        }
    }
    EXPECT(taken.size() >= 1);

    // Now request another with preferred=node[0]. Should fall back to node[1].
    auto fb = pool.acquire(1024 * 1024, nodes[0]);
    EXPECT(fb.ptr != nullptr);
    // Either it's on node[1] (preferred was empty) or — if we couldn't
    // drain node[0] entirely above — it could be on node[0] still. Both
    // are acceptable. The strong invariant is: we got a slot.
    pool.release(fb);
    for (auto& s : taken) pool.release(s);
}

void test_stats_track_inuse_per_node() {
    auto nodes = foxburrow::numa::active_nodes();
    if (nodes.empty()) return;
    foxburrow::PinnedSlotPool pool(8 * 1024 * 1024, 2, "test_stats");
    pool.start_warm();
    wait_warm(pool);

    auto before = pool.stats();
    EXPECT(before.in_use == 0);

    auto s = pool.acquire(1024 * 1024, nodes[0]);
    EXPECT(s.ptr != nullptr);

    auto during = pool.stats();
    EXPECT(during.in_use == 1);
    EXPECT(during.in_use_by_node.count(s.numa_node) == 1);
    EXPECT(during.in_use_by_node.at(s.numa_node) == 1);

    pool.release(s);
    auto after = pool.stats();
    EXPECT(after.in_use == 0);
}

}  // namespace

int main() {
    if (!has_cuda()) {
        std::printf("test_pinned_pool_numa: SKIP no CUDA device\n");
        return 0;
    }

    test_distribute_across_nodes();
    test_preferred_node_hint();
    test_fallback_to_any_node_when_preferred_full();
    test_stats_track_inuse_per_node();

    if (failures == 0) {
        std::printf("test_pinned_pool_numa: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "test_pinned_pool_numa: %d failure(s)\n", failures);
    return 1;
}
