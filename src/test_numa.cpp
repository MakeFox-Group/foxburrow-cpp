// test_numa — covers the sysfs-based NUMA helpers.

#include "foxburrow/numa.hpp"

#include <sched.h>

#include <cstdio>
#include <set>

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

void test_topology_visible() {
    EXPECT(foxburrow::numa::available());
    EXPECT(foxburrow::numa::num_nodes() >= 1);
    auto nodes = foxburrow::numa::active_nodes();
    EXPECT(!nodes.empty());
    // active_nodes() should be sorted with no duplicates
    for (std::size_t i = 1; i < nodes.size(); ++i) {
        EXPECT(nodes[i] > nodes[i-1]);
    }
}

void test_bind_changes_affinity() {
    auto nodes = foxburrow::numa::active_nodes();
    if (nodes.empty()) return;

    EXPECT(foxburrow::numa::bind_thread_to_node(nodes[0]));

    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        // At least one CPU should be set.
        int count = 0;
        for (int c = 0; c < CPU_SETSIZE; ++c) if (CPU_ISSET(c, &set)) ++count;
        EXPECT(count >= 1);
    }

    EXPECT(foxburrow::numa::unbind_thread());
}

void test_bind_each_node() {
    for (int node : foxburrow::numa::active_nodes()) {
        EXPECT(foxburrow::numa::bind_thread_to_node(node));
    }
    EXPECT(foxburrow::numa::unbind_thread());
}

}  // namespace

int main() {
    test_topology_visible();
    test_bind_changes_affinity();
    test_bind_each_node();

    if (failures == 0) {
        std::printf("test_numa: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "test_numa: %d failure(s)\n", failures);
    return 1;
}
