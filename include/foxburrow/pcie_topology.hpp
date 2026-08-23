#pragma once

// pcie_topology.hpp — the FULL PCIe path between the CPU root complex and each GPU,
// detected from Linux sysfs. Records EVERY hop's negotiated link (width × generation),
// not just the GPU's leaf link — so a narrow shared switch uplink (e.g. 3-4 GPUs behind
// one x8 upstream port) is modeled as (a) the real bandwidth BOTTLENECK for CPU↔GPU
// transfers and (b) a CONTENTION GROUP whose members share that uplink's ledger.
//
// The theoretical bottleneck (bottleneck_bpms) seeds the per-switch bandwidth ledger
// (§7.6.1) until real load samples calibrate it. The whole topology is exposed via the
// daemon API (http /topology) so the bot — and a future visualizer — can render the tree.
//
// Detection is Linux/sysfs only; on any other platform (or a sysfs read failure) the
// chain is empty and every accessor falls back to the legacy per-GPU leaf values that
// register_gpu() still supplies (NVML width/gen + NUMA-node switch proxy).

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace foxburrow {

// GB/s per PCIe lane, one direction, with the line-encoding overhead folded in
// (Gen1/2 = 8b/10b, Gen3+ = 128b/130b).
inline double pcie_lane_gbps(int gen) {
    switch (gen) {
        case 1: return 0.250;
        case 2: return 0.500;
        case 3: return 0.985;
        case 4: return 1.969;
        case 5: return 3.938;
        case 6: return 7.563;
        default: return 0.985;   // assume Gen3 (the fleet's permanent ceiling)
    }
}

// WHAT A LINK ACTUALLY DELIVERS, as opposed to what it signals.
//
// pcie_lane_gbps() above is the SIGNALLING rate: 8 GT/s with 128b/130b encoding
// is 0.985 GB/s per lane, so Gen3 x16 = 15.76 GB/s. No transfer ever reaches
// that, because payload rides in TLPs that carry 12-16 byte headers and share
// the link with DLLP acks and flow-control credits. The residue is real and
// stable, and it is worth ~12%.
//
// MEASURED, on this box, both cards, pure pinned H2D with nothing else running
// (192 MiB buffer, 24 iterations, one contiguous cudaMemcpyAsync per iteration):
//
//     RTX 5090 (Gen3 x16):  13.87 GB/s  = 88.0% of 15.76
//     RTX 5070 (Gen3 x16):  13.81 GB/s  = 87.6% of 15.76
//
// Splitting the same buffer into 170 chunks (the LTX VAE's tensor count) costs
// another ~7%: 12.85 / 12.99 GB/s. So per-transfer setup is real but second
// order next to the protocol floor.
//
// This matters beyond reporting. leaf_ceiling_bpms() seeds the bandwidth ledger
// before real samples land, and everything that prices a reload off that seed
// was being told the link is 14% faster than it can be -- so every cold-vs-warm
// placement decision was made against a transfer time that could not happen.
constexpr double kPciePayloadEfficiency = 0.88;

// A sysfs current_link_speed string ("8.0 GT/s PCIe") → PCIe generation.
inline int pcie_gen_from_speed(const std::string& s) {
    if (s.find("64.0") != std::string::npos) return 6;
    if (s.find("32.0") != std::string::npos) return 5;
    if (s.find("16.0") != std::string::npos) return 4;
    if (s.find("8.0")  != std::string::npos) return 3;
    if (s.find("5.0")  != std::string::npos) return 2;
    if (s.find("2.5")  != std::string::npos) return 1;
    return 0;   // unknown
}

// One hop on a GPU's path to the CPU root complex. `width`/`gen` describe the
// NEGOTIATED link on this device's UPSTREAM side (toward the root).
struct PcieHop {
    std::string bdf;              // PCI address domain:bus:dev.fn (e.g. 0000:86:00.0)
    bool        is_bridge = false;   // PCIe switch / root-port (class 0x0604) vs the GPU endpoint
    int         width     = 0;    // negotiated lanes (0 = unknown/skip)
    int         gen        = 0;   // negotiated generation (0 = unknown/skip)
};

// The full CPU→GPU path and its derived bottleneck.
struct GpuChain {
    int         gpu_index = -1;
    std::string gpu_bdf;
    std::vector<PcieHop> hops;        // ordered root-port … GPU (upstream → downstream)
    int         bottleneck_width = 16;
    int         bottleneck_gen   = 3;
    std::string bottleneck_bdf;      // device whose upstream link is the narrowest (the choke)
    bool        detected = false;    // false ⇒ sysfs walk failed / non-Linux → legacy fallback
};

namespace detail {

inline std::string read_first_line(const std::string& path) {
    std::ifstream f(path);
    std::string s;
    if (f) std::getline(f, s);
    return s;
}

// The PCI-BDF path components of a GPU, ordered root-port … GPU. Derived from the
// canonical sysfs path (/sys/bus/pci/devices/<bdf> → /sys/devices/pciDDDD:BB/<bdf>/…).
inline std::vector<std::string> pcie_path_components(const std::string& gpu_bdf) {
    namespace fs = std::filesystem;
    std::vector<std::string> comps;
    std::error_code ec;
    fs::path real = fs::canonical("/sys/bus/pci/devices/" + gpu_bdf, ec);
    if (ec) return comps;
    for (const auto& part : real) {
        const std::string p = part.string();
        // A BDF component is exactly "DDDD:BB:DD.F" — 12 chars, ':' at 4 & 7, '.' at 10.
        if (p.size() == 12 && p[4] == ':' && p[7] == ':' && p[10] == '.')
            comps.push_back(p);
    }
    return comps;
}

inline PcieHop read_hop(const std::string& bdf) {
    PcieHop h;
    h.bdf = bdf;
    const std::string base = "/sys/bus/pci/devices/" + bdf + "/";
    h.is_bridge = (read_first_line(base + "class").rfind("0x0604", 0) == 0);
    const std::string w = read_first_line(base + "current_link_width");
    const std::string s = read_first_line(base + "current_link_speed");
    h.width = w.empty() ? 0 : std::atoi(w.c_str());
    h.gen   = pcie_gen_from_speed(s);
    return h;
}

// Walk sysfs and build the chain + bottleneck for a GPU. `detected` stays false if the
// walk yields no hops (non-Linux / permission / unusual topology) so callers fall back.
inline GpuChain detect_chain(int gpu_index, const std::string& gpu_bdf) {
    GpuChain c;
    c.gpu_index = gpu_index;
    c.gpu_bdf   = gpu_bdf;
    for (const auto& comp : pcie_path_components(gpu_bdf))
        c.hops.push_back(read_hop(comp));
    double best_bpms = -1.0;
    for (const auto& h : c.hops) {
        if (h.width <= 0 || h.gen <= 0) continue;   // internal/undetectable link — skip
        const double bpms = static_cast<double>(h.width) * pcie_lane_gbps(h.gen);
        if (best_bpms < 0.0 || bpms < best_bpms) {
            best_bpms            = bpms;
            c.bottleneck_width   = h.width;
            c.bottleneck_gen     = h.gen;
            c.bottleneck_bdf     = h.bdf;
        }
    }
    c.detected = !c.hops.empty() && best_bpms > 0.0;
    return c;
}

}  // namespace detail

class PcieTopology {
public:
    static PcieTopology& instance() {
        static PcieTopology t;
        return t;
    }

    // FULL-CHAIN registration (preferred): walk sysfs from the GPU's PCI address up to
    // the root complex, storing every hop. Falls back to a legacy leaf entry if the
    // walk fails, so switch_of()/leaf_ceiling_bpms() always answer.
    void register_chain(int gpu_index, const std::string& gpu_bdf) {
        GpuChain c = detail::detect_chain(gpu_index, gpu_bdf);
        std::lock_guard<std::mutex> lk(mu_);
        chains_[gpu_index] = std::move(c);
        recompute_groups_locked();
    }

    // LEGACY registration (leaf link + a coarse switch proxy, e.g. the NUMA node). Used
    // as the seed/fallback when the sysfs walk is unavailable. If a full chain was already
    // registered for this GPU it wins; this only fills the leaf fallback fields.
    void register_gpu(int gpu_index, int pcie_width, int pcie_gen, int switch_id) {
        std::lock_guard<std::mutex> lk(mu_);
        legacy_[gpu_index] = GpuTopo{gpu_index, pcie_width > 0 ? pcie_width : 16,
                                     pcie_gen > 0 ? pcie_gen : 3, switch_id};
        recompute_groups_locked();
    }

    // Ledger key: GPUs that CONTEND on a shared switch uplink return the same id, so the
    // per-switch bandwidth ledger (§7.6.3) sums their demand against the real uplink —
    // NOT a NUMA proxy. A GPU with no shared bridge gets a private id.
    [[nodiscard]] int switch_of(int gpu_index) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (auto it = switch_id_.find(gpu_index); it != switch_id_.end())
            return it->second;
        if (auto it = legacy_.find(gpu_index); it != legacy_.end())
            return it->second.switch_id;
        return gpu_index;
    }

    // One-direction ceiling for the CPU↔GPU path, in BYTES/MS: the BOTTLENECK hop's
    // width × gen (a narrow shared uplink, not just the GPU leaf). Legacy fallback uses
    // the leaf link. Seeds the ledger before real samples land (§7.6.4).
    [[nodiscard]] double leaf_ceiling_bpms(int gpu_index) const {
        std::lock_guard<std::mutex> lk(mu_);
        int w = 16, g = 3;
        if (auto it = chains_.find(gpu_index); it != chains_.end() && it->second.detected) {
            w = it->second.bottleneck_width;
            g = it->second.bottleneck_gen;
        } else if (auto it2 = legacy_.find(gpu_index); it2 != legacy_.end()) {
            w = it2->second.pcie_width;
            g = it2->second.pcie_gen;
        }
        return static_cast<double>(w) * pcie_lane_gbps(g) * 1e9 / 1000.0;   // GB/s → bytes/ms
    }

    // The same path's ACHIEVABLE one-direction throughput, in BYTES/MS: the
    // signalling ceiling derated by the measured protocol efficiency above.
    // This is the number to compare a real transfer against -- a copy running
    // at 99% of THIS is saturated, while the same copy looks like it is
    // "only 88%" of the signalling rate and invites a hunt for bandwidth that
    // does not exist.
    [[nodiscard]] double leaf_achievable_bpms(int gpu_index) const {
        return leaf_ceiling_bpms(gpu_index) * kPciePayloadEfficiency;
    }

    // The number of GPUs that share this GPU's bottleneck switch uplink (≥1). A transfer
    // that must cross a shared uplink can only expect ~1/N of it under full contention;
    // callers may divide leaf_ceiling_bpms() by this for a worst-case sustained estimate.
    [[nodiscard]] int contention_group_size(int gpu_index) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (auto it = group_size_.find(gpu_index); it != group_size_.end())
            return it->second > 0 ? it->second : 1;
        return 1;
    }

    // BDF of the bridge this GPU actually contends on, or "" when it has a private
    // uplink. switch_of() returns an opaque ledger key (kBase+n, so "switch=100000"
    // in a log tells an operator nothing); this returns the thing they can look up
    // in lspci and physically move a card off of.
    [[nodiscard]] std::string shared_uplink_bdf(int gpu_index) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (auto it = shared_bdf_.find(gpu_index); it != shared_bdf_.end())
            return it->second;
        return {};
    }

    [[nodiscard]] bool known(int gpu_index) const {
        std::lock_guard<std::mutex> lk(mu_);
        return chains_.count(gpu_index) > 0 || legacy_.count(gpu_index) > 0;
    }
    [[nodiscard]] std::size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return chains_.empty() ? legacy_.size() : chains_.size();
    }
    [[nodiscard]] GpuChain chain(int gpu_index) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (auto it = chains_.find(gpu_index); it != chains_.end()) return it->second;
        return GpuChain{gpu_index, {}, {}, 16, 3, {}, false};
    }

    // Legacy struct kept for the register_gpu() fallback + old callers of get().
    struct GpuTopo { int gpu_index = -1; int pcie_width = 16; int pcie_gen = 3; int switch_id = 0; };
    [[nodiscard]] GpuTopo get(int gpu_index) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (auto it = chains_.find(gpu_index); it != chains_.end() && it->second.detected)
            return GpuTopo{gpu_index, it->second.bottleneck_width, it->second.bottleneck_gen,
                           switch_id_.count(gpu_index) ? switch_id_.at(gpu_index) : gpu_index};
        if (auto it = legacy_.find(gpu_index); it != legacy_.end()) return it->second;
        return GpuTopo{gpu_index, 16, 3, gpu_index};
    }

    // JSON for the daemon API / visualizer: per-GPU chain (every hop), bottleneck, and
    // the contention group. Self-contained (no external json dep) so any http handler
    // can embed it.
    [[nodiscard]] std::string to_json() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::string out = "{\"gpus\":[";
        bool first = true;
        auto emit = [&](int idx, const GpuChain* c, const GpuTopo* lg) {
            if (!first) out += ",";
            first = false;
            out += "{\"gpu\":" + std::to_string(idx);
            const int sw = switch_id_.count(idx) ? switch_id_.at(idx)
                          : (lg ? lg->switch_id : idx);
            const int gs = group_size_.count(idx) ? group_size_.at(idx) : 1;
            out += ",\"switch\":" + std::to_string(sw);
            out += ",\"contention\":" + std::to_string(gs);
            if (c && c->detected) {
                out += ",\"bottleneck\":{\"width\":" + std::to_string(c->bottleneck_width)
                     + ",\"gen\":" + std::to_string(c->bottleneck_gen)
                     + ",\"bdf\":\"" + c->bottleneck_bdf + "\"}";
                out += ",\"gbps\":" + std::to_string(c->bottleneck_width
                                          * pcie_lane_gbps(c->bottleneck_gen));
                out += ",\"hops\":[";
                for (std::size_t i = 0; i < c->hops.size(); ++i) {
                    const auto& h = c->hops[i];
                    if (i) out += ",";
                    out += "{\"bdf\":\"" + h.bdf + "\",\"bridge\":"
                         + (h.is_bridge ? "true" : "false")
                         + ",\"width\":" + std::to_string(h.width)
                         + ",\"gen\":" + std::to_string(h.gen) + "}";
                }
                out += "]";
            } else if (lg) {
                out += ",\"bottleneck\":{\"width\":" + std::to_string(lg->pcie_width)
                     + ",\"gen\":" + std::to_string(lg->pcie_gen) + ",\"bdf\":\"\"}";
                out += ",\"gbps\":" + std::to_string(lg->pcie_width * pcie_lane_gbps(lg->pcie_gen));
                out += ",\"hops\":[],\"detected\":false";
            }
            out += "}";
        };
        for (const auto& [idx, c] : chains_) emit(idx, &c, legacy_.count(idx) ? &legacy_.at(idx) : nullptr);
        for (const auto& [idx, lg] : legacy_)
            if (!chains_.count(idx)) emit(idx, nullptr, &lg);
        out += "]}";
        return out;
    }

private:
    PcieTopology() = default;

    // Group GPUs by shared bridge and assign each GPU the id of its shared UPLINK — the
    // ROOT-most bridge that ≥2 GPUs' chains have in common (that's the uplink all of them
    // contend on). GPUs with no shared bridge get a private id derived from their leaf.
    void recompute_groups_locked() {
        switch_id_.clear();
        group_size_.clear();
        shared_bdf_.clear();
        // bridge BDF → the set of GPUs whose chain passes through it.
        std::unordered_map<std::string, std::unordered_set<int>> bridge_gpus;
        for (const auto& [idx, c] : chains_) {
            if (!c.detected) continue;
            for (const auto& h : c.hops)
                if (h.is_bridge) bridge_gpus[h.bdf].insert(idx);
        }
        // stable string→int id (first-seen order is deterministic enough for a ledger key).
        auto id_of = [&](const std::string& bdf) {
            static constexpr int kBase = 100000;   // keep clear of raw gpu indices
            auto it = bdf_id_.find(bdf);
            if (it != bdf_id_.end()) return it->second;
            const int id = kBase + static_cast<int>(bdf_id_.size());
            bdf_id_[bdf] = id;
            return id;
        };
        for (const auto& [idx, c] : chains_) {
            if (!c.detected) { switch_id_[idx] = idx; group_size_[idx] = 1; continue; }
            // hops are root-port … GPU, so scan front→back for the FIRST (root-most)
            // bridge shared by >1 GPU: that is the contended uplink.
            std::string shared;
            int shared_n = 1;
            for (const auto& h : c.hops) {
                if (!h.is_bridge) continue;
                const auto bit = bridge_gpus.find(h.bdf);
                if (bit != bridge_gpus.end() && bit->second.size() > 1) {
                    shared   = h.bdf;
                    shared_n = static_cast<int>(bit->second.size());
                    break;
                }
            }
            if (!shared.empty()) {
                switch_id_[idx]  = id_of(shared);
                group_size_[idx] = shared_n;
                shared_bdf_[idx] = shared;
            } else {
                switch_id_[idx]  = idx;   // private — no shared uplink
                group_size_[idx] = 1;
            }
        }
    }

    mutable std::mutex mu_;
    std::unordered_map<int, GpuChain>  chains_;      // full sysfs-detected paths
    std::unordered_map<int, GpuTopo>   legacy_;      // NVML leaf + NUMA fallback
    std::unordered_map<int, int>       switch_id_;   // gpu → shared-uplink ledger key
    std::unordered_map<int, int>       group_size_;  // gpu → #GPUs on its shared uplink
    std::unordered_map<int, std::string> shared_bdf_; // gpu → contended bridge BDF ("" = private)
    std::unordered_map<std::string,int> bdf_id_;     // bridge BDF → stable int id
};

}  // namespace foxburrow
