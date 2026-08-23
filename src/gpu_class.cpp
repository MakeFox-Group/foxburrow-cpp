#include "foxburrow/gpu_class.hpp"

#include "foxburrow/gpu.hpp"

namespace foxburrow {

GpuClass GpuClass::of(const Gpu& g) {
    const auto& p = g.properties();
    GpuClass c;
    c.cc_major = p.major;
    c.cc_minor = p.minor;

    // fp8 MMA arrives with Ada (sm_89). Ampere (8.6) can STORE fp8 but has no
    // tensor-core path for it, so treating "cc_major >= 8" as fp8-capable would
    // route a 3090 Ti down a kernel that is slower than bf16 and produce a
    // weight-bytes estimate 1.64x under the truth.
    c.fp8_tensorcores = (p.major > 8) || (p.major == 8 && p.minor >= 9);
    // fp4 is Blackwell-only (sm_100 datacentre / sm_120 consumer). Off
    // Blackwell an NVFP4 checkpoint must be dequantised on load, which COSTS
    // VRAM rather than saving it.
    c.fp4_tensorcores = (p.major >= 10);

    c.vram_bytes = g.total_vram_bytes();

    // Topology, not a compiled-in assumption. leaf_ceiling_bpms() reports the
    // BOTTLENECK hop on the CPU<->GPU path -- which on this fleet is usually a
    // shared switch uplink, not the GPU's own leaf link.
    auto& topo = PcieTopology::instance();
    // ACHIEVABLE, not signalling. The field says "measured one-direction
    // ceiling" and is published verbatim as `link_gbps` / `h2d_gbps` on the
    // topology API, but it carried the raw Gen3 x16 signalling figure
    // (15.76 GB/s) -- a rate no transfer can reach, because payload rides in
    // TLPs alongside headers and DLLP acks. Both cards here top out at
    // 13.81-13.87 GB/s on a pure pinned copy with the box idle. Only reporting
    // reads this (h2d_gbps() has no scheduling consumer), so the change is
    // purely one of honesty.
    c.link_gbps        = topo.leaf_achievable_bpms(g.cuda_index()) * 1000.0 / 1e9;
    c.contention_group = topo.contention_group_size(g.cuda_index());
    return c;
}

}  // namespace foxburrow
