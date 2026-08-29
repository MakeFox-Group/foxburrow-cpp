// numa.hpp — minimal NUMA helpers.
//
// We don't link libnuma. Two reasons:
//   1. libnuma-devel isn't always installed on prod boxes; the runtime is.
//   2. Everything we need is reachable via /sys + POSIX sched_setaffinity.
//
// Linux first-touch policy guarantees that pages allocated by a thread
// bound to NUMA node N land on N's memory controller. cudaHostAlloc
// internally allocates + mlocks pages on the caller's thread, so binding
// the caller to a node before the call lands the pinned region on that
// node. That's the whole NUMA story for the pinned pool.

#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace foxburrow::numa {

// True if /sys/devices/system/node exists and reports ≥ 1 node.
bool        available();

// Number of NUMA nodes the kernel exposes. 1 on single-socket systems
// (where node0 is the only node). 0 if NUMA isn't visible at all (rare;
// most modern kernels expose at least one).
int         num_nodes();

// Indices of nodes that have CPUs and memory (filters out pure-memory
// or pure-CPU nodes — rare on x86, common on heterogeneous arch).
std::vector<int> active_nodes();

// Bind the calling thread's CPU affinity to the cpulist of `node`. After
// this call, kernel allocations (cudaHostAlloc, malloc with first-touch,
// mmap+touch) made by this thread land on `node`'s memory. Returns true
// on success; logs + returns false if /sys can't be read or
// sched_setaffinity fails.
//
// Idempotent: re-binding to the same node is fine.
bool        bind_thread_to_node(int node);

// Release any explicit affinity so the kernel scheduler can move the
// thread freely. Sets affinity to the union of all NUMA cpulists.
bool        unbind_thread();

// NUMA node the calling thread is currently running on (via sched_getcpu()),
// or -1 if it can't be determined. For a thread bound via bind_thread_to_node()
// this returns that node. Used to label a host allocation's home node.
int         current_node();

// NUMA node owning CPU `cpu` (scan of node cpulists), or -1 if unknown.
int         node_of_cpu(int cpu);

// PHYSICAL memory behind `node`, and FREE memory on it right now, from
// /sys/.../node<N>/meminfo. 0 if unreadable.
//
// NODES ARE NOT EQUAL. Maltose carries 516 GB on node 0 and 258 GB on node 1
// after an upgrade that filled one socket, with five GPUs on each — and a
// GpuRunner is bound to its GPU's node for life, so demand splits by GPU
// COUNT while capacity does not. Half the host cache tried to live on a node
// that received none of the new RAM.
std::size_t node_memory_bytes(int node);
std::size_t node_free_bytes(int node);

// Sum of node_memory_bytes over active_nodes(). 0 if unknown.
std::size_t total_node_memory_bytes();

// The active node with the most free memory, or -1 if that can't be told.
int         roomiest_node();

// RAII: for the lifetime of this object, land big host allocations made by
// this thread on a node that has room, then put the thread back.
//
// This is about EXHAUSTION, not locality. Cross-node reads are cheap here —
// UPI vastly outruns a Gen3 x16 link — and the model cache is keyed by content
// with no node in the key, so any GPU may already use any master wherever it
// sits. Nothing needs isolating, and capping a node's share and evicting to
// hold the cap would only partition GPUs away from models.
//
// What actually hurts is a node with no free pages: every allocation by a
// thread bound to it enters reclaim, and our pages are PINNED, so they can be
// neither reclaimed nor migrated. kcompactd then retries compaction that can
// never succeed — measured on maltose at ~40% of a core against 29.9 billion
// failed migrations — and everything touching that node stalls behind it.
//
// So when this thread's own node lacks room for `want_bytes` plus a margin,
// the allocation is placed on the roomiest node instead. The master stays
// usable by every GPU, and the starved node stops accumulating pinned pages.
//
// No-op on single-node boxes, when the home node has room, or when no other
// node has more.
class AllocSteer {
public:
    explicit AllocSteer(std::size_t want_bytes);
    ~AllocSteer();
    AllocSteer(const AllocSteer&)            = delete;
    AllocSteer& operator=(const AllocSteer&) = delete;

    // Node the allocation was steered TO, or -1 if it was left alone.
    [[nodiscard]] int steered_to() const noexcept { return steered_to_; }

private:
    int restore_to_ = -1;   // home node to rebind on destruction, -1 = untouched
    int steered_to_ = -1;
};

}  // namespace foxburrow::numa
