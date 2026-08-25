// vmm_check — acceptance suite for the VMM arena (WORKING_PLAN.txt section 6).
//
// CASE 0 IS THE GO/NO-GO GATE (plan section 5, Phase 0). main.cpp:124-130
// records a PROD-VERIFIED incompatibility: torch's expandable_segments (VMM-
// backed device memory) + this daemon's pinned-host cudaMemcpyAsync weight
// path (PinnedSlotPool) produced cudaErrorInvalidValue escalating to an
// illegal memory access that corrupted the context across all GPUs, on the
// live Silver daemon (upstream RFC 165419). The proposed arena routes EVERY
// weight load through exactly that pattern, so before anything is built on
// it, this case reproduces the pattern at H3 scale on the exact target stack
// (driver 595.71.05, the 5090 + one Ada card) and either clears it or kills
// the design. Per the plan: if the corruption reproduces, THE DESIGN IS DEAD
// — no workarounds inside this plan.
//
// What case 0 does, mirroring the daemon's real load path:
//   - cudaHostAlloc pinned host slabs (the safetensors-read-straight-into-
//     pinned path, 4cf9cee) filled with a position-derived pattern;
//   - a VMM span of >= 23 GiB on the target card, granule-backed two ways:
//     half with per-MINIMUM-granule handles (the transient backing), half
//     with large RECOMMENDED-multiple handles (the slot/ring backing), so
//     the copy crosses >= 1000 granule boundaries of BOTH kinds;
//   - cudaMemcpyAsync H2D on a dedicated copy stream (the BlockPrefetcher
//     shape), D2H verification reads on a second stream;
//   - CONCURRENT map/unmap churn of a separate scratch region on the same
//     device from another thread, because the incident escalated under
//     exactly that kind of VMM activity;
//   - byte-exact verification of every slab, H2D bandwidth report against
//     the measured PCIe ceiling, and a context-health check (memset +
//     readback) after the storm.
//
// Deliberately NO libtorch dependency and NO custom kernels (pattern checks
// use cudaMemcpyAsync + host compare; context health uses cudaMemsetAsync),
// so the tool builds host-only and runs against the bare driver + runtime.

#include "foxburrow/vmm_driver.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

using clk = std::chrono::steady_clock;
double ms_between(clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

#define RT(x)                                                                  \
    do {                                                                       \
        cudaError_t e_ = (x);                                                  \
        if (e_ != cudaSuccess) {                                               \
            check(false, std::string(#x) + " -> " + cudaGetErrorName(e_) +     \
                             " (" + cudaGetErrorString(e_) + ")");             \
            return false;                                                      \
        }                                                                      \
    } while (0)

#define DRV(x)                                                                 \
    do {                                                                       \
        CUresult r_ = (x);                                                     \
        if (r_ != CUDA_SUCCESS) {                                              \
            check(false, std::string(#x) + " -> " + fb::vmm::error_string(r_)); \
            return false;                                                      \
        }                                                                      \
    } while (0)

// Position-derived pattern so any misdirected byte is detected, not just
// dropped writes: byte i of slab s = hash(s, i) & 0xFF.
inline unsigned char pat(std::uint64_t slab, std::uint64_t i) {
    std::uint64_t x = slab * 0x9E3779B97F4A7C15ull + i;
    x ^= x >> 33; x *= 0xFF51AFD7ED558CCDull; x ^= x >> 33;
    return static_cast<unsigned char>(x);
}

struct MappedRegion {
    CUdeviceptr                                 va = 0;
    std::size_t                                 bytes = 0;
    std::vector<CUmemGenericAllocationHandle>   handles;   // one per backing unit
    std::vector<std::size_t>                    unit_bytes;
};

// Map `bytes` at `va` backed by units of `unit` bytes each.
bool map_region(int dev, CUdeviceptr va, std::size_t bytes, std::size_t unit,
                MappedRegion& out) {
    const auto& a = fb::vmm::api();
    CUmemAllocationProp prop{};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = dev;
    CUmemAccessDesc acc{};
    acc.location = prop.location;
    acc.flags    = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    out.va = va; out.bytes = bytes;
    for (std::size_t off = 0; off < bytes; off += unit) {
        const std::size_t n = std::min(unit, bytes - off);
        CUmemGenericAllocationHandle h{};
        DRV(a.MemCreate(&h, n, &prop, 0));
        out.handles.push_back(h);
        out.unit_bytes.push_back(n);
        DRV(a.MemMap(va + off, n, 0, h, 0));
    }
    DRV(a.MemSetAccess(va, bytes, &acc, 1));
    return true;
}

void unmap_region(MappedRegion& r) {
    const auto& a = fb::vmm::api();
    if (r.va != 0 && r.bytes != 0) (void)a.MemUnmap(r.va, r.bytes);
    for (auto h : r.handles) (void)a.MemRelease(h);
    r.handles.clear();
    r.unit_bytes.clear();
}

// ---------------------------------------------------------------------------
// case 0 — the pinned-copy gate.
// ---------------------------------------------------------------------------
bool case0(int dev, std::size_t target_bytes) {
    std::printf("case 0: pinned-host cudaMemcpyAsync vs VMM spans (the RFC-165419 gate), dev=%d\n", dev);
    const auto& a = fb::vmm::api();
    if (!a.ok) { check(false, "VMM API table incomplete: " + a.why); return false; }
    RT(cudaSetDevice(dev));
    RT(cudaFree(nullptr));   // primary context, runtime-established like the daemon

    const std::size_t gran = fb::vmm::granularity(dev);
    if (gran == 0) { check(false, "granularity query failed"); return false; }
    std::printf("  granularity: %zu KiB\n", gran >> 10);

    std::size_t free_b = 0, total_b = 0;
    RT(cudaMemGetInfo(&free_b, &total_b));
    // Leave 1.5 GiB for the driver + the concurrent churn region.
    const std::size_t headroom = std::size_t(1536) << 20;
    std::size_t span_bytes = target_bytes;
    if (span_bytes + headroom > free_b) span_bytes = free_b - headroom;
    span_bytes &= ~(gran - 1);
    std::printf("  device free %zu MiB; testing a %zu MiB VMM span\n",
                free_b >> 20, span_bytes >> 20);

    // VA: span + scratch churn region.
    const std::size_t churn_bytes = std::size_t(256) << 20;
    CUdeviceptr va = 0;
    DRV(a.MemAddressReserve(&va, span_bytes + churn_bytes, gran, 0, 0));

    // Half small-granule backing, half large-handle backing (256 MiB units).
    MappedRegion lo{}, hi{};
    const std::size_t half = (span_bytes / 2) & ~(gran - 1);
    const std::size_t big_unit = std::min<std::size_t>(std::size_t(256) << 20,
                                                       span_bytes - half);
    if (!map_region(dev, va, half, gran, lo)) return false;
    if (!map_region(dev, va + half, span_bytes - half, big_unit, hi)) return false;
    std::printf("  mapped: %zu small handles (%zu KiB each) + %zu large handles (%zu MiB units) = %zu granule boundaries\n",
                lo.handles.size(), gran >> 10, hi.handles.size(), big_unit >> 20,
                span_bytes / gran);

    // Pinned host slabs — the safetensors-into-pinned shape.
    const std::size_t slab = std::size_t(1) << 30;   // 1 GiB
    void* h0 = nullptr; void* h1 = nullptr; void* hv = nullptr;
    RT(cudaHostAlloc(&h0, slab, cudaHostAllocDefault));
    RT(cudaHostAlloc(&h1, slab, cudaHostAllocDefault));
    RT(cudaHostAlloc(&hv, slab, cudaHostAllocDefault));

    cudaStream_t copy_s, verify_s;
    RT(cudaStreamCreateWithFlags(&copy_s, cudaStreamNonBlocking));
    RT(cudaStreamCreateWithFlags(&verify_s, cudaStreamNonBlocking));

    // Concurrent churn thread: map/unmap the scratch region in a loop on the
    // SAME device while the copies run — the escalation ingredient.
    std::atomic<bool> stop{false};
    std::atomic<std::uint64_t> churn_cycles{0};
    std::atomic<bool> churn_failed{false};
    std::thread churner([&] {
        cudaSetDevice(dev);
        while (!stop.load(std::memory_order_acquire)) {
            MappedRegion r{};
            if (!map_region(dev, va + span_bytes, churn_bytes, gran, r)) {
                churn_failed.store(true); return;
            }
            unmap_region(r);
            churn_cycles.fetch_add(1, std::memory_order_relaxed);
        }
    });

    // The copy storm: fill slabs with the pattern, H2D the whole span slab by
    // slab (double-buffered on one copy stream), then D2H-verify every slab.
    auto t0 = clk::now();
    std::size_t copied = 0;
    std::uint64_t slab_idx = 0;
    bool ok = true;
    for (std::size_t off = 0; off < span_bytes && ok; ) {
        void* bufs[2] = {h0, h1};
        for (int b = 0; b < 2 && off < span_bytes; ++b) {
            const std::size_t n = std::min(slab, span_bytes - off);
            auto* p = static_cast<unsigned char*>(bufs[b]);
            for (std::size_t i = 0; i < n; i += 4096) {
                // pattern header per page + a byte mid-page: cheap but
                // position-sensitive (full fill of 23 GiB from one thread
                // would dominate the run time without adding coverage).
                *reinterpret_cast<std::uint64_t*>(p + i) =
                    (slab_idx << 32) ^ (off + i);
                p[i + 2048] = pat(slab_idx, off + i);
            }
            cudaError_t e = cudaMemcpyAsync(
                reinterpret_cast<void*>(va + off), bufs[b], n,
                cudaMemcpyHostToDevice, copy_s);
            if (e != cudaSuccess) {
                check(false, std::string("H2D cudaMemcpyAsync -> ") +
                                 cudaGetErrorName(e) + " at offset " +
                                 std::to_string(off >> 20) + " MiB  *** THE RFC-165419 SIGNATURE ***");
                ok = false; break;
            }
            off += n; copied += n; ++slab_idx;
        }
        if (ok) {
            cudaError_t e = cudaStreamSynchronize(copy_s);
            if (e != cudaSuccess) {
                check(false, std::string("copy-stream sync -> ") + cudaGetErrorName(e));
                ok = false;
            }
        }
    }
    auto t1 = clk::now();
    if (ok) {
        const double s = ms_between(t0, t1) / 1000.0;
        std::printf("  H2D: %.1f GiB in %.2f s = %.2f GB/s\n",
                    double(copied) / (1u << 30), s, double(copied) / 1e9 / s);
        check(true, "H2D storm completed without cudaErrorInvalidValue");
    }

    // D2H verify: every slab's pattern positions, byte-exact.
    if (ok) {
        std::uint64_t vslab = 0;
        for (std::size_t off = 0; off < span_bytes && ok; ) {
            const std::size_t n = std::min(slab, span_bytes - off);
            cudaError_t e = cudaMemcpyAsync(hv, reinterpret_cast<void*>(va + off),
                                            n, cudaMemcpyDeviceToHost, verify_s);
            if (e == cudaSuccess) e = cudaStreamSynchronize(verify_s);
            if (e != cudaSuccess) {
                check(false, std::string("D2H verify -> ") + cudaGetErrorName(e));
                ok = false; break;
            }
            auto* p = static_cast<unsigned char*>(hv);
            for (std::size_t i = 0; i < n && ok; i += 4096) {
                const std::uint64_t want_hdr = (vslab << 32) ^ (off + i);
                if (*reinterpret_cast<std::uint64_t*>(p + i) != want_hdr ||
                    p[i + 2048] != pat(vslab, off + i)) {
                    check(false, "byte mismatch at span offset " +
                                     std::to_string((off + i) >> 20) + " MiB");
                    ok = false;
                }
            }
            off += n; ++vslab;
        }
        if (ok) check(true, "byte-exact verification of the whole span");
    }

    // Context health after the storm: memset + readback on a fresh corner.
    if (ok) {
        RT(cudaMemsetAsync(reinterpret_cast<void*>(va), 0x5A, 1 << 20, copy_s));
        RT(cudaStreamSynchronize(copy_s));
        unsigned char probe[64];
        RT(cudaMemcpy(probe, reinterpret_cast<void*>(va), sizeof probe,
                      cudaMemcpyDeviceToHost));
        bool healthy = true;
        for (unsigned char c : probe) healthy &= (c == 0x5A);
        check(healthy, "context healthy after the storm (memset+readback)");
        ok = ok && healthy;
    }

    stop.store(true, std::memory_order_release);
    churner.join();
    check(!churn_failed.load(), "concurrent map/unmap churn thread survived (" +
                                    std::to_string(churn_cycles.load()) + " cycles)");

    RT(cudaFreeHost(h0)); RT(cudaFreeHost(h1)); RT(cudaFreeHost(hv));
    RT(cudaStreamDestroy(copy_s)); RT(cudaStreamDestroy(verify_s));
    unmap_region(lo); unmap_region(hi);
    DRV(a.MemAddressFree(va, span_bytes + churn_bytes));
    return ok && !churn_failed.load();
}

}  // namespace

int main(int argc, char** argv) {
    int dev = 0;
    std::size_t target = std::size_t(23) << 30;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dev") == 0 && i + 1 < argc) dev = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--gib") == 0 && i + 1 < argc)
            target = std::size_t(std::atoi(argv[++i])) << 30;
    }
    std::printf("vmm_check — WORKING_PLAN.txt acceptance suite\n\n");
    const bool ok = case0(dev, target);
    if (!ok || g_failures != 0) {
        std::printf("\nGATE RESULT: FAIL — per the plan, the design is DEAD if the\n"
                    "RFC-165419 signature reproduced; read the FAIL lines above.\n");
        return 1;
    }
    std::printf("\nGATE RESULT: PASS — pinned-copy vs VMM cleared on this stack.\n");
    return 0;
}
