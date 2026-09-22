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

// How many CPUs `node` has, from its cpulist. 0 if unknown.
//
// Exists so a caller that is about to bind N worker threads to ONE node can
// decline the steer when N exceeds that node's CPU count — binding more workers
// than a node has CPUs oversubscribes it for the whole operation. Reuses the
// same cpulist parse AllocSteer already performs; no new file is read.
int         node_cpu_count(int node);

// NUMA node owning CPU `cpu` (scan of node cpulists), or -1 if unknown.
int         node_of_cpu(int cpu);

// PHYSICAL memory behind `node`, and FREE memory on it right now, from
// /sys/.../node<N>/meminfo. 0 if unreadable.
//
// NODES ARE NOT EQUAL. Maltose carries 503.77 GiB on node 0 and 252.00 GiB on
// node 1 after an upgrade that filled one socket.
//
// THE SECOND HALF OF THIS COMMENT USED TO BE WRONG and it misdirected a whole
// investigation on 2026-08-30. It claimed a GpuRunner is bound to its GPU's
// node for life so demand splits by GPU COUNT. Cold loads do NOT run on a
// GpuRunner: scheduler_driver.cpp dispatches them on a DETACHED, UNBOUND
// std::thread, so first touch splits by CPU count (24/24) and the measured
// pool split is 52.5/47.5 — not the 5/9 = 56% a GPU-count story predicts.
//
// And the imbalance is NOT what makes maltose slow. Measured over a live 60 s
// window: maltose kcompactd1 burned 0 ticks and 0 failed migrations, while
// GLUCOSE — the fast reference host, 4 SYMMETRIC nodes — burned 804 ticks and
// 1,948,288 failed migrations, with 1538 s of memory PSI against maltose's
// 14.26 s. Single-node lactose carries 222,435 compact_stalls. The maltose
// gap is memory bandwidth (504-1008 GB/s vs 1792) plus VRAM pressure, and
// `ps` reporting kcompactd1 at "39.1% CPU" is TIME/ELAPSED over the process
// lifetime — arithmetic, not activity. Measure ticks/60s from /proc/<pid>/stat.
std::size_t node_memory_bytes(int node);
std::size_t node_free_bytes(int node);

// Sum of node_memory_bytes over active_nodes(). 0 if unknown.
std::size_t total_node_memory_bytes();

// Give a populated, immutable anonymous range an explicit all-allowed-nodes
// MPOL_BIND policy. Omitting MPOL_F_NUMA_BALANCING is intentional: it prevents
// automatic NUMA balancing from invalidating and migrating a multi-GiB master
// toward whichever GPU staging workers happen to read it later. Existing pages
// are not moved. Returns false when NUMA is absent or the range cannot safely be
// policied; callers retain correct ordinary pageable storage in that case.
bool stabilize_immutable_pages(void* address, std::size_t bytes) noexcept;

// Choose the node for a NOT-YET-TOUCHED page-aligned range: MPOL_PREFERRED on
// the node with the largest free fraction of its own capacity, so masters fill
// every node in proportion to its size instead of the faulting thread's local
// node first. maltose 2026-09-22: local-first put 583 GB on a 516 GB node 0
// while node 1 sat at 206 GB free, and the kernel killed the daemon.
// PREFERRED falls back when its node is full, so it can never OOM on one node.
// Also excludes the range from automatic NUMA balancing, like
// stabilize_immutable_pages, which a placed range no longer needs. Returns
// false when NUMA is absent or the range cannot be policied; `chosen` gets
// the node on success.
bool place_untouched_pages(void* address, std::size_t bytes, int* chosen = nullptr) noexcept;

// The active node with the largest free FRACTION OF ITS OWN CAPACITY, or -1 if
// that can't be told. Not "most free bytes": that converges on equal ABSOLUTE
// headroom, which is a non-proportional split when nodes differ in size.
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
    // min_cpus: if non-zero, DECLINE the steer when the node this would bind to
    // has fewer than that many CPUs. Pass the number of worker threads that will
    // inherit this affinity. It is checked inside, against the node actually
    // chosen — a caller cannot do it, because the target is picked by free
    // FRACTION and has no relationship to the caller's own node's CPU count.
    explicit AllocSteer(std::size_t want_bytes, int min_cpus = 0);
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
