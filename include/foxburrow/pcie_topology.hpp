#pragma once

// pcie_topology.hpp — the PCIe topology the bandwidth sub-ledger (§7.6.1) is keyed
// on: per-GPU leaf width (x8/x16) + generation (Gen3/4/5), and the per-switch
// shared upstream link. GPUs that share an upstream switch contend on one
// bandwidth ledger; the divisor (§7.6.3) sums their demand. The map is populated
// at startup from NVML (link width/gen) + the GPU's PCI/NUMA placement; the
// theoretical width×gen ceiling seeds the ledger until real samples calibrate it
// (the fleet's real Gen3 ceiling is ~5.7 GB/s, well under the 15.75 theoretical).

#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace foxburrow {

// GB/s per PCIe lane per generation (one direction). Gen3 ≈ 0.985, Gen4 ≈ 1.969,
// Gen5 ≈ 3.938 (8b/10b vs 128/130 encoding folded in).
inline double pcie_lane_gbps(int gen) {
    switch (gen) {
        case 1: return 0.250;
        case 2: return 0.500;
        case 3: return 0.985;
        case 4: return 1.969;
        case 5: return 3.938;
        default: return 0.985;   // assume Gen3 (the fleet's permanent ceiling)
    }
}

struct GpuTopo {
    int gpu_index = -1;
    int pcie_width = 16;     // lanes (x8 / x16)
    int pcie_gen = 3;        // generation
    int switch_id = 0;       // GPUs sharing an upstream switch share this id
};

class PcieTopology {
public:
    static PcieTopology& instance() {
        static PcieTopology t;
        return t;
    }

    void register_gpu(int gpu_index, int pcie_width, int pcie_gen, int switch_id) {
        std::lock_guard<std::mutex> lk(mu_);
        gpus_[gpu_index] = GpuTopo{gpu_index, pcie_width > 0 ? pcie_width : 16,
                                   pcie_gen > 0 ? pcie_gen : 3, switch_id};
    }

    // The switch ledger key for a GPU (GPUs sharing an upstream → same key).
    [[nodiscard]] int switch_of(int gpu_index) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = gpus_.find(gpu_index);
        return it == gpus_.end() ? gpu_index : it->second.switch_id;
    }

    // Theoretical one-direction ceiling for a GPU's leaf link, in BYTES/MS.
    // Used as the ledger seed before real samples land (§7.6.4).
    [[nodiscard]] double leaf_ceiling_bpms(int gpu_index) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = gpus_.find(gpu_index);
        const int w = it == gpus_.end() ? 16 : it->second.pcie_width;
        const int g = it == gpus_.end() ? 3  : it->second.pcie_gen;
        // GB/s → bytes/ms: gbps * 1e9 / 1000.
        return static_cast<double>(w) * pcie_lane_gbps(g) * 1e9 / 1000.0;
    }

    [[nodiscard]] bool known(int gpu_index) const {
        std::lock_guard<std::mutex> lk(mu_);
        return gpus_.count(gpu_index) > 0;
    }
    [[nodiscard]] std::size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return gpus_.size();
    }
    [[nodiscard]] GpuTopo get(int gpu_index) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = gpus_.find(gpu_index);
        return it == gpus_.end() ? GpuTopo{gpu_index, 16, 3, gpu_index} : it->second;
    }

private:
    PcieTopology() = default;
    mutable std::mutex mu_;
    std::unordered_map<int, GpuTopo> gpus_;
};

}  // namespace foxburrow
