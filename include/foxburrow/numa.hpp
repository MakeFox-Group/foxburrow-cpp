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

// PHYSICAL MEMORY behind `node`, from /sys/.../node<N>/meminfo MemTotal.
// 0 if it cannot be read.
//
// Needed because NODES ARE NOT EQUAL and sizing a host pool as if they were
// is how maltose wedged: 528 GB on node 0, 264 GB on node 1, five GPUs on
// each. A master is first-touched by the GpuRunner that loads it, so half the
// pool wants to live on the half-sized node. A 590 GiB pool therefore asked
// ~295 GiB of a 264 GB node, node 1 ran out, and because pinned pages are
// immovable kcompactd1 burned 40% of a core against 29.9 BILLION failed page
// migrations while every host allocation touching that node stalled.
std::size_t node_memory_bytes(int node);

// Sum of node_memory_bytes over active_nodes(). 0 if unknown.
std::size_t total_node_memory_bytes();

}  // namespace foxburrow::numa
