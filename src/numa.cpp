#include "foxburrow/numa.hpp"

#include <spdlog/spdlog.h>

#include <sched.h>
#include <pthread.h>

#include <algorithm>
#include <cerrno>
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

std::size_t node_memory_bytes(int node) {
    if (node < 0) return 0;
    // "Node 1 MemTotal:       264226896 kB" — take the field after the colon.
    std::ifstream f(std::filesystem::path(kSysNodeDir) /
                    ("node" + std::to_string(node)) / "meminfo");
    if (!f) return 0;
    std::string line;
    while (std::getline(f, line)) {
        const auto mt = line.find("MemTotal:");
        if (mt == std::string::npos) continue;
        std::istringstream is(line.substr(mt + std::strlen("MemTotal:")));
        unsigned long long kb = 0;
        if (!(is >> kb)) return 0;
        return static_cast<std::size_t>(kb) * 1024ULL;
    }
    return 0;
}

std::size_t total_node_memory_bytes() {
    std::size_t n = 0;
    for (int node : active_nodes()) n += node_memory_bytes(node);
    return n;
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
