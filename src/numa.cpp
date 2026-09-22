#include "foxburrow/numa.hpp"

#include <spdlog/spdlog.h>

#include <sched.h>
#include <pthread.h>
#include <linux/mempolicy.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace foxburrow::numa {

namespace {

constexpr const char* kSysNodeDir = "/sys/devices/system/node";

// Parse a kernel cpulist string like "0-9,20-29" into a vector of CPU IDs.
std::vector<int> parse_cpulist(std::string_view s) {
    std::vector<int> out;
    std::string token;
    for (char c : s) {
        if (c == ',' || c == '\n' || c == '\r') {
            if (!token.empty()) {
                auto dash = token.find('-');
                if (dash == std::string::npos) {
                    out.push_back(std::stoi(token));
                } else {
                    int a = std::stoi(token.substr(0, dash));
                    int b = std::stoi(token.substr(dash + 1));
                    for (int v = a; v <= b; ++v) out.push_back(v);
                }
                token.clear();
            }
        } else if (c != ' ') {
            token.push_back(c);
        }
    }
    if (!token.empty()) {
        auto dash = token.find('-');
        if (dash == std::string::npos) {
            out.push_back(std::stoi(token));
        } else {
            int a = std::stoi(token.substr(0, dash));
            int b = std::stoi(token.substr(dash + 1));
            for (int v = a; v <= b; ++v) out.push_back(v);
        }
    }
    return out;
}

std::string read_first_line(const std::filesystem::path& p) {
    std::ifstream f(p);
    if (!f) return {};
    std::string s;
    std::getline(f, s);
    return s;
}

std::vector<int> cpulist_for_node(int node) {
    auto path = std::filesystem::path(kSysNodeDir)
              / ("node" + std::to_string(node)) / "cpulist";
    auto raw = read_first_line(path);
    if (raw.empty()) return {};
    try {
        return parse_cpulist(raw);
    } catch (...) {
        return {};
    }
}

}  // namespace

bool available() {
    std::error_code ec;
    return std::filesystem::is_directory(kSysNodeDir, ec);
}

int num_nodes() {
    if (!available()) return 0;
    std::error_code ec;
    int max_node = -1;
    for (const auto& entry : std::filesystem::directory_iterator(kSysNodeDir, ec)) {
        const auto name = entry.path().filename().string();
        if (name.rfind("node", 0) != 0) continue;  // not "nodeN"
        try {
            int n = std::stoi(name.substr(4));
            if (n > max_node) max_node = n;
        } catch (...) {}
    }
    return max_node < 0 ? 0 : max_node + 1;
}

std::vector<int> active_nodes() {
    std::vector<int> out;
    if (!available()) return out;
    const int n = num_nodes();
    out.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        auto cpus = cpulist_for_node(i);
        if (!cpus.empty()) out.push_back(i);
    }
    std::sort(out.begin(), out.end());
    return out;
}

bool bind_thread_to_node(int node) {
    auto cpus = cpulist_for_node(node);
    if (cpus.empty()) {
        spdlog::warn("numa::bind_thread_to_node({}): no CPUs in cpulist", node);
        return false;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c : cpus) {
        if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &set);
    }
    if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0) {
        spdlog::warn("numa::bind_thread_to_node({}): pthread_setaffinity_np failed: {}",
                     node, std::strerror(errno));
        return false;
    }
    return true;
}

int node_of_cpu(int cpu) {
    if (cpu < 0) return -1;
    for (int node : active_nodes()) {
        for (int c : cpulist_for_node(node)) {
            if (c == cpu) return node;
        }
    }
    return -1;
}

int current_node() {
    const int cpu = ::sched_getcpu();
    if (cpu < 0) return -1;
    return node_of_cpu(cpu);
}

int node_cpu_count(int node) {
    if (node < 0) return 0;
    return static_cast<int>(cpulist_for_node(node).size());
}

namespace {
// MemTotal and MemFree both come out of one per-node file, one line each.
std::size_t node_meminfo_field(int node, const char* field) {
    if (node < 0) return 0;
    std::ifstream f(std::filesystem::path(kSysNodeDir) /
                    ("node" + std::to_string(node)) / "meminfo");
    if (!f) return 0;
    std::string line;
    while (std::getline(f, line)) {
        const auto at = line.find(field);
        if (at == std::string::npos) continue;
        std::istringstream is(line.substr(at + std::strlen(field)));
        unsigned long long kb = 0;
        if (!(is >> kb)) return 0;
        return static_cast<std::size_t>(kb) * 1024ULL;
    }
    return 0;
}
}  // namespace

std::size_t node_memory_bytes(int node) { return node_meminfo_field(node, "MemTotal:"); }
std::size_t node_free_bytes(int node)   { return node_meminfo_field(node, "MemFree:"); }

std::size_t total_node_memory_bytes() {
    std::size_t n = 0;
    for (int node : active_nodes()) n += node_memory_bytes(node);
    return n;
}

bool stabilize_immutable_pages(void* address, std::size_t bytes) noexcept {
    if (!address || !bytes) return false;
    const auto nodes = active_nodes();
    if (nodes.size() < 2) return false;
    const long page = ::sysconf(_SC_PAGESIZE);
    if (page <= 0 || reinterpret_cast<std::uintptr_t>(address) % static_cast<std::size_t>(page))
        return false;
    const int count = num_nodes();
    if (count <= 0) return false;
    constexpr auto word_bits = sizeof(unsigned long) * 8;
    std::vector<unsigned long> mask((static_cast<std::size_t>(count) + word_bits - 1) / word_bits);
    for (const int node : nodes)
        mask[static_cast<std::size_t>(node) / word_bits] |=
            1UL << (static_cast<std::size_t>(node) % word_bits);
    // An explicit MPOL_BIND range is excluded from automatic balancing unless
    // MPOL_F_NUMA_BALANCING is supplied. All active nodes remain legal, so this
    // freezes no placement choice and performs no migration; it preserves the
    // pages where the funded preparation first touched them.
    //
    // maxnode is NOT the bit count. The kernel's get_nodes() decrements it
    // before masking, so `count` (2 on maltose) kept only bit 0: every master
    // was MPOL_BIND to node 0 alone, strict, no fallback, and on 2026-09-22
    // maltose was OOM-killed (CONSTRAINT_MEMORY_POLICY, nodemask=0) with 583 GB
    // anon on a 755 GB box and 206 GB free on node 1. libnuma passes
    // highest_node + 2 for the same reason.
    return ::syscall(SYS_mbind, address, bytes, MPOL_BIND, mask.data(),
                     static_cast<unsigned long>(count) + 1, 0U) == 0;
}

bool place_untouched_pages(void* address, std::size_t bytes, int* chosen) noexcept {
    if (chosen) *chosen = -1;
    if (!address || !bytes) return false;
    const auto nodes = active_nodes();
    if (nodes.size() < 2) return false;
    const long page = ::sysconf(_SC_PAGESIZE);
    if (page <= 0 || reinterpret_cast<std::uintptr_t>(address) % static_cast<std::size_t>(page))
        return false;
    const int count = num_nodes();
    const int node = roomiest_node();
    if (count <= 0 || node < 0) return false;
    constexpr auto word_bits = sizeof(unsigned long) * 8;
    std::vector<unsigned long> mask((static_cast<std::size_t>(count) + word_bits - 1) / word_bits);
    mask[static_cast<std::size_t>(node) / word_bits] |= 1UL << (static_cast<std::size_t>(node) % word_bits);
    // jemalloc recycles large extents within its decay window, so the range
    // may still be resident on whatever node its previous owner faulted it
    // on -- and a policy never moves existing pages. Drop them first: the
    // caller owns nothing in this memory yet, and a zap is far cheaper than
    // migrating pages nobody wants.
    if (::madvise(address, bytes, MADV_DONTNEED) != 0) return false;
    // MPOL_PREFERRED, never MPOL_BIND: a preferred node that runs out falls
    // back to the others instead of reclaiming, compacting and finally
    // OOM-killing against pinned pages. The range still carries an explicit
    // policy, so automatic NUMA balancing leaves it alone (no MPOL_F_MOF).
    // maxnode: see stabilize_immutable_pages.
    if (::syscall(SYS_mbind, address, bytes, MPOL_PREFERRED, mask.data(),
                  static_cast<unsigned long>(count) + 1, 0U) != 0)
        return false;
    if (chosen) *chosen = node;
    return true;
}

// Largest free FRACTION OF ITS OWN CAPACITY, not largest absolute free bytes.
// "Most free bytes" converges on EQUAL ABSOLUTE HEADROOM, which on a box whose
// nodes differ in size is by construction a non-proportional split.
//
// HONEST SCOPE: on this fleet as it stands, this picks the SAME node as the old
// predicate in every state measurable on 2026-08-30, so it is not a performance
// change and must not be reported as one. What actually caps the small node is
// the cliff guard in AllocSteer below, and that already works. This is
// correctness for a future 3+-node asymmetric host, where "most free bytes" can
// keep selecting a large node that is proportionally fuller than a small one.
int roomiest_node() {
    int best = -1;
    double most = 0.0;   // NOT -1.0: a node with ZERO free bytes must not beat
                         // the "nothing to tell" sentinel. Seeded at -1.0, a
                         // frac of 0.0 won, so on a host where every node is
                         // completely full this returned a valid index while
                         // the header promised -1 — a contract the old
                         // absolute-bytes version did honour. Harmless today
                         // (AllocSteer re-checks absolute free bytes before
                         // acting) but a future caller reading -1 as "nowhere
                         // has room" would have been handed a full node.
    for (int n : active_nodes()) {
        const std::size_t cap  = node_memory_bytes(n);
        const std::size_t free = node_free_bytes(n);
        if (cap == 0 || free == 0) continue;
        const double frac = static_cast<double>(free) / static_cast<double>(cap);
        if (frac > most) { most = frac; best = n; }
    }
    return best;
}

AllocSteer::AllocSteer(std::size_t want_bytes, int min_cpus) {
    if (want_bytes == 0) return;
    const auto nodes = active_nodes();
    if (nodes.size() < 2) return;              // nothing to steer between
    const int home = current_node();
    if (home < 0) return;                      // unbound thread: kernel decides

    // Leave a slice of the node genuinely free rather than filling it to the
    // brim: a node at zero free IS the failure state this exists to avoid, and
    // the last allocation that fits is still the one that starts the endless
    // compaction. Sized as a FRACTION OF THE NODE, never a byte constant, so it
    // scales with whatever hardware this is (5% is ~13 GB on maltose's small
    // node, ~26 GB on its large one).
    const std::size_t keep_free = node_memory_bytes(home) / 20;
    if (node_free_bytes(home) >= want_bytes + keep_free) return;   // home has room

    const int alt = roomiest_node();
    if (alt < 0 || alt == home) return;
    if (node_free_bytes(alt) < want_bytes + keep_free) return;     // nowhere better
    // OVERSUBSCRIPTION CAP, CHECKED AGAINST THE NODE WE WOULD ACTUALLY BIND TO.
    //
    // A caller that is about to spawn N workers inheriting this affinity passes
    // N here. The check MUST be against `alt`, not the caller's home node: the
    // caller cannot know `alt` — roomiest_node() picks by free FRACTION, which
    // has no relationship to CPU count — so a guard written on the caller's side
    // tests the wrong node's CPUs and would still happily pack N workers onto a
    // node with fewer than N. Declining the steer is the safe direction: the
    // allocation simply lands where the kernel would have put it.
    if (min_cpus > 0 && node_cpu_count(alt) < min_cpus) return;
    if (!bind_thread_to_node(alt)) return;

    restore_to_ = home;
    steered_to_ = alt;
    spdlog::info("numa: steering a {} MiB host allocation from node {} ({} MiB free) "
                 "to node {} ({} MiB free)",
                 want_bytes >> 20, home, node_free_bytes(home) >> 20,
                 alt, node_free_bytes(alt) >> 20);
}

AllocSteer::~AllocSteer() {
    // Put the thread back even if the allocation threw. NOT because "a GpuRunner
    // is bound to its GPU's node for life" — that was the old wording and it is
    // FALSE: cold loads run on a DETACHED, UNBOUND std::thread, as this header's
    // corrected note already records. The real reason is narrower and
    // sufficient: this object BORROWS a thread it does not own, and a borrowed
    // thread is handed back with the affinity it arrived with.
    if (restore_to_ >= 0) bind_thread_to_node(restore_to_);
}

bool unbind_thread() {
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int node : active_nodes()) {
        for (int c : cpulist_for_node(node)) {
            if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &set);
        }
    }
    // If we couldn't read any cpulist, allow everything.
    if (CPU_COUNT(&set) == 0) {
        for (int c = 0; c < CPU_SETSIZE; ++c) CPU_SET(c, &set);
    }
    if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0) {
        spdlog::warn("numa::unbind_thread: pthread_setaffinity_np failed: {}",
                     std::strerror(errno));
        return false;
    }
    return true;
}

}  // namespace foxburrow::numa
