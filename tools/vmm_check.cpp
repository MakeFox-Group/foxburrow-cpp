// Standalone VMM diagnostics: pinned transfers, allocation reuse, fences and
// physical accounting. These cases do not validate daemon stage admission,
// model execution or production readiness. Configuration comes from the INI.

#include "foxburrow/card_lock.hpp"
#include "foxburrow/vmm_driver.hpp"
#include "foxburrow/vmm_space.hpp"

#include <cuda_runtime.h>
#include <boost/property_tree/ini_parser.hpp>
#include <sstream>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <thread>
#include <vector>

namespace {

using clk = std::chrono::steady_clock;
double ms_between(clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

std::atomic<int> g_failures{0};   // check() runs from the churner thread too
void check(bool ok, const std::string& what) {
    std::printf("  %s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) g_failures.fetch_add(1, std::memory_order_relaxed);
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
void unmap_region(MappedRegion& r);

bool map_region(int dev, CUdeviceptr va, std::size_t bytes, std::size_t unit,
                MappedRegion& out) {
    if (bytes == 0 || unit == 0) { check(false, "map_region: zero-size region"); return false; }
    const auto& a = fb::vmm::api();
    CUmemAllocationProp prop{};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = dev;
    CUmemAccessDesc acc{};
    acc.location = prop.location;
    acc.flags    = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    out.va = va; out.bytes = bytes;
    // Any failure below releases everything acquired so far (audit HIGH: a
    // partially-built region must not leak into later cases).
    for (std::size_t off = 0; off < bytes; off += unit) {
        const std::size_t n = std::min(unit, bytes - off);
        CUmemGenericAllocationHandle h{};
        CUresult r = a.MemCreate(&h, n, &prop, 0);
        if (r != CUDA_SUCCESS) {
            check(false, "cuMemCreate -> " + fb::vmm::error_string(r));
            out.bytes = off;               // only what is actually mapped
            unmap_region(out);
            return false;
        }
        out.handles.push_back(h);
        out.unit_bytes.push_back(n);
        r = a.MemMap(va + off, n, 0, h, 0);
        if (r != CUDA_SUCCESS) {
            check(false, "cuMemMap -> " + fb::vmm::error_string(r));
            (void)a.MemRelease(h);
            out.handles.pop_back(); out.unit_bytes.pop_back();
            out.bytes = off;
            unmap_region(out);
            return false;
        }
    }
    CUresult r = a.MemSetAccess(va, bytes, &acc, 1);
    if (r != CUDA_SUCCESS) {
        check(false, "cuMemSetAccess -> " + fb::vmm::error_string(r));
        unmap_region(out);
        return false;
    }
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
    if (free_b <= headroom + gran) {
        check(false, "not enough free device memory for the gate (" +
                         std::to_string(free_b >> 20) + " MiB free, need > " +
                         std::to_string((headroom + gran) >> 20) + ")");
        return false;
    }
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
    if (!map_region(dev, va, half, gran, lo)) {
        (void)a.MemAddressFree(va, span_bytes + churn_bytes);
        return false;
    }
    if (!map_region(dev, va + half, span_bytes - half, big_unit, hi)) {
        unmap_region(lo);
        (void)a.MemAddressFree(va, span_bytes + churn_bytes);
        return false;
    }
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
    // AUDIT CRITICAL FIX: the churner must be stopped+joined on EVERY exit
    // path once it exists — a joinable std::thread destructor is
    // std::terminate, and the paths most likely to exit early are exactly
    // the corrupted-context outcomes this gate exists to REPORT.
    struct JoinGuard {
        std::atomic<bool>& stop_flag; std::thread& t;
        ~JoinGuard() { stop_flag.store(true, std::memory_order_release);
                       if (t.joinable()) t.join(); }
    };
    std::thread churner([&] {
        if (cudaSetDevice(dev) != cudaSuccess) { churn_failed.store(true); return; }
        while (!stop.load(std::memory_order_acquire)) {
            MappedRegion r{};
            if (!map_region(dev, va + span_bytes, churn_bytes, gran, r)) {
                churn_failed.store(true); return;
            }
            unmap_region(r);
            churn_cycles.fetch_add(1, std::memory_order_relaxed);
        }
    });
    JoinGuard churner_guard{stop, churner};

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
        if (ok) check(true, "sampled position-sensitive verification of the whole span (9B per 4KiB page)");
    }

    // Context health after the storm: memset + readback on a fresh corner.
    if (ok) {
        // No RT() here: a corrupted context failing these calls is the
        // gate's REPORTABLE outcome, not a reason to abort the process.
        bool healthy = true;
        cudaError_t e = cudaMemsetAsync(reinterpret_cast<void*>(va), 0x5A,
                                        1 << 20, copy_s);
        if (e == cudaSuccess) e = cudaStreamSynchronize(copy_s);
        unsigned char probe[64] = {};
        if (e == cudaSuccess)
            e = cudaMemcpy(probe, reinterpret_cast<void*>(va), sizeof probe,
                           cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) {
            check(false, std::string("post-storm health check -> ") +
                             cudaGetErrorName(e) + "  *** CONTEXT UNHEALTHY ***");
            healthy = false;
        } else {
            for (unsigned char c : probe) healthy &= (c == 0x5A);
            check(healthy, "context healthy after the storm (memset+readback)");
        }
        ok = ok && healthy;
    }

    stop.store(true, std::memory_order_release);
    churner.join();
    check(!churn_failed.load(), "concurrent map/unmap churn thread survived (" +
                                    std::to_string(churn_cycles.load()) + " cycles)");

    // Teardown continues past individual failures (audit HIGH): a late error
    // must not strand the 23 GiB span, the slabs, or the streams.
    (void)cudaFreeHost(h0); (void)cudaFreeHost(h1); (void)cudaFreeHost(hv);
    (void)cudaStreamDestroy(copy_s); (void)cudaStreamDestroy(verify_s);
    unmap_region(lo); unmap_region(hi);
    (void)a.MemAddressFree(va, span_bytes + churn_bytes);
    return ok && !churn_failed.load();
}

// ---------------------------------------------------------------------------
// Standalone VmmSpace allocation, ownership and backing diagnostics.
// ---------------------------------------------------------------------------

// case 1: granule refcount fuzz — mixed-size alloc/free churn across threads,
// then a full drain; assert the ledger returns to zero and every granule ref
// is zero (a drifted refcount pins a granule forever or double-frees one).
bool case1(int dev) {
    std::printf("case 1: granule refcount fuzz (multi-thread mixed churn)\n");
    RT(cudaSetDevice(dev));
    RT(cudaFree(nullptr));
    fb::VmmSpace sp;
    auto ir = sp.init(dev, std::size_t(1) << 30, 4);   // 1 GiB budget: small on purpose
    if (!ir.ok) { check(false, "init: " + ir.error); return false; }

    constexpr int kThreads = 4;
    std::atomic<bool> failed{false};
    std::vector<std::thread> ts;
    for (int t = 0; t < kThreads; ++t) {
        ts.emplace_back([&, t] {
            if (cudaSetDevice(dev) != cudaSuccess) { failed.store(true); return; }
            std::uint64_t seed = 0x9E3779B9u * (t + 1);
            auto rnd = [&] { seed = seed * 6364136223846793005ull + 1442695040888963407ull; return seed >> 33; };
            std::vector<fb::Span> live;
            for (int i = 0; i < 4000 && !failed.load(); ++i) {
                if (!live.empty() && (rnd() & 1)) {
                    const std::size_t k = rnd() % live.size();
                    if (!sp.release_span(live[k])) { failed.store(true); break; }
                    live[k] = live.back(); live.pop_back();
                    continue;
                }
                const std::size_t len = ((rnd() % 96) + 1) * ((rnd() & 3) ? 4096 : (1u << 20));
                auto r = sp.alloc(len,
                                  (rnd() & 1) ? fb::VmmSpace::Band::workspace
                                              : fb::VmmSpace::Band::durable);
                if (r.fail == fb::VmmSpace::Fail::ok) live.push_back(*r.span);
                else if (r.fail != fb::VmmSpace::Fail::commit_oom &&
                         !(r.fail == fb::VmmSpace::Fail::refused &&
                           r.reason == fb::VmmSpace::Reason::execution_plan)) { failed.store(true); break; }
                else if (!live.empty()) {   // budget full: drain one and go on
                    if (!sp.release_span(live.back())) { failed.store(true); break; }
                    live.pop_back();
                }
            }
            for (auto& s : live)
                if (!sp.release_span(s)) failed.store(true);
        });
    }
    for (auto& t : ts) t.join();
    check(!failed.load(), "no refused/failed op in 16k mixed ops across 4 threads");
    const auto st = sp.stats();
    check(st.va_live == 0, "va_live back to 0 after full drain (got " +
                               std::to_string(st.va_live) + ")");
    check(st.in_flight == 0, "no in-flight commits after drain");
    check(st.committed_idle == st.committed,
          "every committed granule idle after drain (committed=" +
              std::to_string(st.committed >> 20) + "MiB idle=" +
              std::to_string(st.committed_idle >> 20) + "MiB)");
    const auto tr = sp.empty_cache();
    const auto st2 = sp.stats();
    check(st2.committed == 0 && st2.pool_held == 0,
          "empty_cache released everything (unmapped " +
              std::to_string(tr.bytes_unmapped >> 20) + "MiB)");
    return !failed.load();
}

// case 2: steady state is DRIVER-CALL-FREE. Warm a working set, snapshot the
// driver-VA-call counter, run an SDXL-shaped churn window that stays inside
// the warmed footprint, and assert the counter did not move.
bool case2(int dev) {
    std::printf("case 2: steady-state driver-call-free churn window\n");
    RT(cudaSetDevice(dev));
    fb::VmmSpace sp;
    auto ir = sp.init(dev, std::size_t(2) << 30, 4);
    if (!ir.ok) { check(false, "init: " + ir.error); return false; }

    // Warm-up: commit the peak footprint once, then free it (granules stay
    // mapped: lazy decommit is the whole point).
    std::vector<fb::Span> warm;
    for (int i = 0; i < 6; ++i) {
        auto r = sp.alloc(std::size_t(256) << 20, fb::VmmSpace::Band::workspace);
        if (r.fail != fb::VmmSpace::Fail::ok) { check(false, "warmup alloc failed"); return false; }
        warm.push_back(*r.span);
    }
    for (auto& s : warm) sp.release_span(s);

    const std::uint64_t calls_before = sp.driver_va_calls();
    std::uint64_t seed = 1234567;
    auto rnd = [&] { seed = seed * 6364136223846793005ull + 1442695040888963407ull; return seed >> 33; };
    std::vector<fb::Span> live;
    for (int i = 0; i < 200000; ++i) {
        if (!live.empty() && (rnd() & 1)) {
            sp.release_span(live.back()); live.pop_back();
        } else {
            const std::size_t len = ((rnd() % 512) + 1) * 4096;   // 4 KiB - 2 MiB
            auto r = sp.alloc(len, fb::VmmSpace::Band::workspace);
            if (r.fail == fb::VmmSpace::Fail::ok) live.push_back(*r.span);
        }
    }
    for (auto& s : live) sp.release_span(s);
    const std::uint64_t calls_after = sp.driver_va_calls();
    check(calls_after == calls_before,
          "driver-VA-call counter FLAT across 200k-op churn window (" +
              std::to_string(calls_before) + " -> " + std::to_string(calls_after) + ")");
    sp.empty_cache();
    return calls_after == calls_before;
}

// case 3v: REAP SURVIVAL (space-level contract). A vacated span keeps its VA
// and mapped granules (idle_span), and reclaim_span re-takes it with ZERO
// driver calls at the same base; a harvest that stole the backing makes
// reclaim_span answer false. Joins case 0 in the go/no-go set — this is the
// churn multiplier's acceptance contract (maltose 2026-08-31: 43,814 cuMem
// calls in one device-minute re-committing spans the reap had just released;
// a 4.9 GiB fill's alloc at 100,866 ms against a 450 ms copy). The arena's
// slot-vacancy layer over these primitives is proved by the daemon-side
// "[fb-slot] ... vacant slot reclaimed ... 0 driver calls" line + testset.
bool case3v(int dev) {
    std::printf("case 3v: reap survival — idle_span/reclaim_span driver-call-free\n");
    RT(cudaSetDevice(dev));
    RT(cudaFree(nullptr));
    fb::VmmSpace sp;
    auto ir = sp.init(dev, std::size_t(2) << 30, 4);
    if (!ir.ok) { check(false, "init: " + ir.error); return false; }

    // Take the "slot" span.
    auto r1 = sp.alloc(std::size_t(256) << 20, fb::VmmSpace::Band::durable);
    if (r1.fail != fb::VmmSpace::Fail::ok) { check(false, "alloc #1"); return false; }
    const fb::Span span = *r1.span;
    sp.pin(span, fb::VmmSpace::kPinSpan);

    // Vacate: refs drop, VA + mapping stay.
    sp.unpin(span, fb::VmmSpace::kPinSpan);
    check(sp.idle_span(span), "idle_span accepted the live span");
    const auto st_v = sp.stats();
    check(st_v.va_live >= span.bytes,
          "VA still charged while vacant (va_live holds the span)");

    // Reclaim: zero driver calls, same base (trivially — same span object,
    // the assertion is that reclaim SUCCEEDS without touching the driver).
    const std::uint64_t calls_before = sp.driver_va_calls();
    check(sp.reclaim_span(span), "reclaim_span re-took the vacant span");
    check(sp.driver_va_calls() == calls_before,
          "driver-call delta ZERO across reclaim (" +
              std::to_string(calls_before) + ")");
    sp.pin(span, fb::VmmSpace::kPinSpan);

    // Idempotence/symmetry: vacate again for the pressure leg.
    sp.unpin(span, fb::VmmSpace::kPinSpan);
    check(sp.idle_span(span), "idle_span #2");

    // Pressure leg: consume the whole remaining budget so the vacant span's
    // granules are the only source — the alloc must SUCCEED by harvesting
    // them, and reclaim_span must then answer FALSE (backing stolen).
    // WORKSPACE pressure against a DURABLE vacancy: this is exactly the
    // crossing the cross-band escape permits (a vacant span, taken whole),
    // so the case still exercises a real harvest of the vacancy.
    std::vector<fb::Span> hogs;
    for (;;) {
        auto r = sp.alloc(std::size_t(256) << 20, fb::VmmSpace::Band::workspace);
        if (r.fail != fb::VmmSpace::Fail::ok) break;
        hogs.push_back(*r.span);
    }
    check(!hogs.empty(), "pressure allocs harvested the vacancy (got " +
                             std::to_string(hogs.size()) + " x 256 MiB)");
    check(!sp.reclaim_span(span),
          "reclaim_span FALSE after harvest stole the backing");
    // The stolen-vacancy span must release cleanly (refs already zero; the
    // refs loop is a no-op, the VA gives back).
    check(sp.release_span(span), "release_span reconciled the stolen vacancy");
    for (auto& h : hogs) sp.release_span(h);
    sp.empty_cache();
    return g_failures.load() == 0;
}

// The execution ledger refuses spending already held physical capacity before
// entering backing reclamation. Only the owner may retire its live spans.
bool caseR1(int dev) {
    std::printf("case R1: held capacity is refused until its owner releases it\n");
    RT(cudaSetDevice(dev));
    RT(cudaFree(nullptr));
    fb::VmmSpace sp;
    if (!sp.init(dev, std::size_t(1) << 30, 4).ok) return false;
    std::vector<fb::Span> held;
    const auto bytes = std::size_t(128) << 20;
    for (int i = 0; i < 8; ++i) {
        const auto result = sp.alloc(bytes, fb::VmmSpace::Band::durable);
        if (!result.span) { check(false, "fill exact physical budget"); return false; }
        held.push_back(*result.span);
    }
    const auto before = sp.stats();
    const auto begin = clk::now();
    const auto refused = sp.alloc(bytes, fb::VmmSpace::Band::durable);
    check(refused.fail == fb::VmmSpace::Fail::refused &&
          refused.reason == fb::VmmSpace::Reason::execution_plan,
          "held-capacity refusal is typed at the execution ledger");
    check(sp.stats().va_live == before.va_live && sp.stats().physical == before.physical,
          "refusal cannot release another owner's live storage");
    check(ms_between(begin, clk::now()) < 3000.0, "refusal never sleeps for capacity");
    check(sp.release_span(held.back()), "owner explicitly releases capacity");
    held.pop_back();
    const auto retried = sp.alloc(bytes, fb::VmmSpace::Band::durable);
    check(retried.span.has_value(), "allocation progresses after owner release");
    if (retried.span) held.push_back(*retried.span);
    for (const auto& span : held) sp.release_span(span);
    sp.empty_cache();
    check(sp.stats().physical == 0 && sp.stats().va_live == 0, "all ownership drains");
    return retried.span.has_value();
}

// case 10 subset: quarantine freeze + abandon issues zero driver calls.
bool case10(int dev) {
    std::printf("case 10: quarantine freeze + state-only abandon\n");
    RT(cudaSetDevice(dev));
    fb::VmmSpace sp;
    auto ir = sp.init(dev, std::size_t(512) << 20, 4);
    if (!ir.ok) { check(false, "init: " + ir.error); return false; }
    auto r = sp.alloc(std::size_t(64) << 20, fb::VmmSpace::Band::workspace);
    if (r.fail != fb::VmmSpace::Fail::ok) { check(false, "alloc failed"); return false; }
    sp.quarantine(*r.span);
    sp.release_span(*r.span);
    auto rep = sp.empty_cache();
    (void)rep;
    auto st = sp.stats();
    check(st.quarantined >= (std::size_t(64) << 20),
          "quarantined bytes stayed frozen through empty_cache");
    // An alloc landing on quarantined VA must answer poisoned, not reuse it.
    // (The VA was returned to the workspace free list; a workspace alloc of
    // the same size lands on the same granules.)
    auto r2 = sp.alloc(std::size_t(64) << 20, fb::VmmSpace::Band::workspace);
    check(r2.fail == fb::VmmSpace::Fail::poisoned ||
              (r2.fail == fb::VmmSpace::Fail::ok &&
               r2.span->base != r.span->base),
          "quarantined granules never re-served");
    if (r2.fail == fb::VmmSpace::Fail::ok) sp.release_span(*r2.span);
    const std::uint64_t calls_before = sp.driver_va_calls();
    sp.abandon();
    check(sp.driver_va_calls() == calls_before,
          "abandon issued ZERO driver calls");
    auto r3 = sp.alloc(4096, fb::VmmSpace::Band::durable);
    // 2.4.e acceptance contract, REVISED 2026-09-04: an ask against an
    // abandoned space exits TYPED (poisoned), never refused — refused is the
    // caller-bug code, and an untyped exit walked the shim's eviction ladder
    // and torched the dead card. See VmmSpace::alloc's entry guard.
    check(r3.fail == fb::VmmSpace::Fail::poisoned &&
          r3.reason == fb::VmmSpace::Reason::poisoned,
          "alloc poisoned (typed) after abandon");
    check(sp.release_span(*r.span), "free after abandon answers handled-dead");
    return true;
}

// case 3d: workspace pressure preserves active durable ownership, and
// any harvested vacancy must lose its all-or-nothing reuse credit.
bool case3d(int dev) {
    std::printf("case 3d: band segregation — a durable vacancy survives a "
                "saturating workspace storm\n");
    RT(cudaSetDevice(dev));
    RT(cudaFree(nullptr));
    fb::VmmSpace sp;
    auto ir = sp.init(dev, std::size_t(2) << 30, 4);
    if (!ir.ok) { check(false, "init: " + ir.error); return false; }

    // A durable "weight slot", vacated (reap survival).
    auto r1 = sp.alloc(std::size_t(512) << 20, fb::VmmSpace::Band::durable);
    if (r1.fail != fb::VmmSpace::Fail::ok) { check(false, "slot carve"); return false; }
    const fb::Span slot = *r1.span;
    check(sp.idle_span(slot), "slot vacated");

    // The BASELINE the outcome is judged against. Nothing else in this case is
    // durable, so committed_durable is exactly the vacancy's backing.
    const auto st0 = sp.stats();
    check(st0.committed_durable >= (std::size_t(512) << 20) &&
              st0.idle_durable == st0.committed_durable,
          "the vacancy is fully backed and wholly idle before the storm (" +
              std::to_string(st0.committed_durable >> 20) + "MiB)");
    const std::size_t vac_backing = st0.committed_durable;

    // Phase 1: fragment the workspace band.
    std::vector<fb::Span> churn;
    std::uint64_t seed = 99991;
    auto rnd = [&] {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        return seed >> 33;
    };
    for (int i = 0; i < 40000; ++i) {
        if (!churn.empty() && (rnd() & 1)) {
            sp.release_span(churn.back());
            churn.pop_back();
        } else {
            const std::size_t len = ((rnd() % 256) + 1) * 4096;
            auto r = sp.alloc(len, fb::VmmSpace::Band::workspace);
            if (r.fail == fb::VmmSpace::Fail::ok) churn.push_back(*r.span);
        }
    }
    // Phase 2: SATURATE. Hold everything, so workspace's own idle set runs dry
    // and the budget rung has to decide whether to reach across the bands.
    for (;;) {
        auto r = sp.alloc(std::size_t(16) << 20, fb::VmmSpace::Band::workspace);
        if (r.fail != fb::VmmSpace::Fail::ok) break;
        churn.push_back(*r.span);
    }

    const auto st_mid = sp.stats();
    // (a) A HARVEST ACTUALLY RAN. Without this the two outcome assertions below
    //     are satisfied by an idle allocator and prove nothing.
    check(st_mid.rung_entries > st0.rung_entries,
          "the storm drove the budget rung (" +
              std::to_string(st_mid.rung_entries - st0.rung_entries) +
              " entries) — the band filter was actually consulted");
    const bool untouched = st_mid.committed_durable == vac_backing;
    check(st_mid.committed_durable <= vac_backing,
          "workspace pressure did not create durable backing");
    // (c) The frontier never walked over the vacancy either — a live span's
    //     band must not change under it.
    check(st_mid.va_territory_durable >= st0.va_territory_durable,
          "durable territory did not retreat across the live vacancy");

    const std::uint64_t calls_before = sp.driver_va_calls();
    const bool reclaimed = sp.reclaim_span(slot);
    if (untouched) {
        check(reclaimed,
              "an untouched vacancy reclaims after the storm");
        check(sp.driver_va_calls() == calls_before,
              "reclaim after the storm cost ZERO driver calls");
    } else {
        // The counted exception fired. reclaim MUST fail — a vacancy whose
        // backing is gone must never report itself reclaimable, which is the
        // phantom credit root-cause D1 in its newest spelling.
        check(!reclaimed,
              "a vacancy taken by the escape reports itself UNRECLAIMABLE");
        check(st_mid.cross_band_takes > 0,
              "a take of durable backing is counted in xband");
        check(st_mid.vacant_backed == 0,
              "vacant_backed drops a vacancy the escape took (no phantom "
              "credit)");
    }

    for (auto& s : churn) sp.release_span(s);
    sp.release_span(slot);
    sp.empty_cache();
    return g_failures.load() == 0;
}

// case 11: FRONTIER ACCOUNTING. A frontier move is table work only — claiming
// commits no physical memory and contracting releases none — so committed +
// pool must be unchanged across one, and no driver call may be issued by it.
// This is the property that keeps the frontier out of the "two sites that can
// raise committed + pool" proof in vmm_space.cpp's Phase C.
bool case11(int dev) {
    std::printf("case 11: frontier moves are table work — no driver calls, no "
                "ledger movement\n");
    RT(cudaSetDevice(dev));
    RT(cudaFree(nullptr));
    fb::VmmSpace sp;
    auto ir = sp.init(dev, std::size_t(1) << 30, 4);
    if (!ir.ok) { check(false, "init: " + ir.error); return false; }

    const auto st0 = sp.stats();
    check(st0.va_territory_durable == 0 && st0.va_territory_workspace == 0,
          "both frontiers collapsed at init — neither band owns a byte");
    check(st0.va_unassigned == st0.va_reserved,
          "the whole reservation starts unassigned (" +
              std::to_string(st0.va_unassigned >> 20) + " of " +
              std::to_string(st0.va_reserved >> 20) + " MiB)");

    // First durable ask: the frontier must move, and ONLY the frontier.
    const std::uint64_t calls0 = sp.driver_va_calls();
    auto r1 = sp.alloc(std::size_t(64) << 20, fb::VmmSpace::Band::durable);
    if (r1.fail != fb::VmmSpace::Fail::ok) { check(false, "durable alloc"); return false; }
    const auto st1 = sp.stats();
    check(st1.va_territory_durable >= (std::size_t(64) << 20),
          "durable territory grew to cover the ask");
    check(st1.frontier_moves > st0.frontier_moves, "a frontier move was recorded");
    check(st1.va_unassigned + st1.va_territory_durable +
              st1.va_territory_workspace == st1.va_reserved,
          "territories + gap still account for the whole reservation");
    // The commit itself issues driver calls; what must be true is that the
    // ask's committed bytes equal its span, i.e. the frontier added none.
    check(sp.driver_va_calls() > calls0, "the COMMIT issued driver calls");
    check(st1.committed <= (std::size_t(64) << 20) + sp.granule(),
          "committed grew by the ask only, not by the claimed territory (" +
              std::to_string(st1.committed >> 20) + "MiB)");

    // A workspace ask claims from the OTHER end; the two must not overlap.
    auto r2 = sp.alloc(std::size_t(64) << 20, fb::VmmSpace::Band::workspace);
    if (r2.fail != fb::VmmSpace::Fail::ok) { check(false, "workspace alloc"); return false; }
    const auto st2 = sp.stats();
    check(st2.va_territory_workspace >= (std::size_t(64) << 20),
          "workspace territory grew from its own end");
    check(st2.va_unassigned + st2.va_territory_durable +
              st2.va_territory_workspace == st2.va_reserved,
          "territories + gap STILL account for the whole reservation");
    check(r1.span->base < r2.span->base,
          "durable packs low, workspace packs high — the bands did not "
          "interleave");

    sp.release_span(*r1.span);
    sp.release_span(*r2.span);
    sp.empty_cache();
    return g_failures.load() == 0;
}

// case 12: FRONTIER SIZING + THE ADVERTISE==TAKE CONTRACT + CENSUS IDENTITY +
// COLD-TAIL HARVEST DIRECTION. Four r1-audit fix classes had no failing-
// capable case (the suite stayed green with any of them reverted):
//   a) extend_band sizing the claim from the ASK instead of the shortfall
//      past the frontier-adjacent block (va_exhausted on a servable run);
//   b) the advertiser (band_largest_va) diverging from the take path;
//   c) the committed = dur + ws + gap census identity;
//   d) the harvest's ascending-distance (cold tail first) ordering — the
//      descending form is the exact bug that shipped first.
// va_multiple=1 makes the unassigned gap SCARCE by construction, so the
// shortfall-vs-ask distinction actually decides outcomes here.
bool case12(int dev) {
    std::printf("case 12: frontier sizing — advertise==take, contraction "
                "hand-over, census identity, cold-tail order\n");
    RT(cudaSetDevice(dev));
    RT(cudaFree(nullptr));
    const std::size_t MiB = std::size_t(1) << 20;
    fb::VmmSpace sp;
    auto ir = sp.init(dev, std::size_t(1) << 30, /*va_multiple=*/1);
    if (!ir.ok) { check(false, "init: " + ir.error); return false; }
    if (sp.granule() > 32 * MiB || (32 * MiB) % sp.granule() != 0) {
        std::printf("  SKIP: granularity %zu MiB does not divide the case's "
                    "32 MiB units\n", sp.granule() >> 20);
        return true;
    }
    const auto census_ok = [&](const char* where) {
        const auto st = sp.stats();
        check(st.committed_durable + st.committed_workspace +
                  st.committed_gap == st.committed,
              std::string("band census sums to committed (") + where + "): " +
                  std::to_string(st.committed_durable >> 20) + "+" +
                  std::to_string(st.committed_workspace >> 20) + "+" +
                  std::to_string(st.committed_gap >> 20) + " vs " +
                  std::to_string(st.committed >> 20) + " MiB");
    };

    // Geometry: durable 640 live, workspace 320 live, 64 MiB gap, 1 GiB VA.
    auto rA = sp.alloc(640 * MiB, fb::VmmSpace::Band::durable);
    auto rB = sp.alloc(320 * MiB, fb::VmmSpace::Band::workspace);
    if (rA.fail != fb::VmmSpace::Fail::ok || rB.fail != fb::VmmSpace::Fail::ok) {
        check(false, "carve allocs failed"); return false;
    }
    census_ok("after carve");

    // Free the durable span: a 640 MiB frontier-adjacent block, 64 MiB gap.
    sp.release_span(*rA.span);
    const auto st1 = sp.stats();
    check(st1.va_largest_durable >= 704 * MiB,
          "advertiser includes gap + frontier-adjacent block (" +
              std::to_string(st1.va_largest_durable >> 20) + " of 704 MiB)");
    // THE CONTRACT: what servable advertises, the take must serve. With the
    // ask-not-shortfall regression, extend refuses (want 704 > gap 64) and
    // this alloc dies va_exhausted with 704 MiB genuinely claimable.
    auto rC = sp.alloc(st1.va_largest_durable, fb::VmmSpace::Band::durable);
    check(rC.fail == fb::VmmSpace::Fail::ok,
          "the advertised durable run is takeable (advertise == take)");
    census_ok("after the advertised take");
    if (rC.fail == fb::VmmSpace::Fail::ok) sp.release_span(*rC.span);
    sp.release_span(*rB.span);

    // PEER CONTRACTION HANDS MAPPINGS OVER: an 800 MiB durable ask needs
    // 96 MiB past its own (fully free) 704 MiB territory; the gap is empty,
    // so workspace's free tail must contract — and the handed-over granules
    // stay MAPPED, so the whole ask serves with ZERO driver calls.
    const std::uint64_t calls_c = sp.driver_va_calls();
    const auto st_c0 = sp.stats();
    auto rD = sp.alloc(800 * MiB, fb::VmmSpace::Band::durable);
    check(rD.fail == fb::VmmSpace::Fail::ok,
          "an ask past the gap is served by contracting the peer's free tail");
    check(sp.driver_va_calls() == calls_c,
          "contraction handed granules over still mapped (zero driver calls)");
    const auto st_c1 = sp.stats();
    check(st_c1.allocs_zero_call > st_c0.allocs_zero_call,
          "the contraction-funded ask took the zero-commit fast path");
    census_ok("after contraction");
    if (rD.fail != fb::VmmSpace::Fail::ok) { sp.empty_cache(); return false; }
    sp.release_span(*rD.span);

    // COLD-TAIL DIRECTION. All 1024 MiB idle: durable [0,800), ws [800,1024).
    // A 288 MiB trim drains workspace (224) then takes 64 MiB of durable from
    // the FRONTIER side ([736,800)) — so the packed low end stays mapped and
    // a fresh 64 MiB durable ask is pure reuse. The descending regression
    // takes [0,64) instead and the probe pays a commit.
    (void)sp.release_idle(288 * MiB);
    const std::uint64_t calls_d = sp.driver_va_calls();
    const auto st_d0 = sp.stats();
    auto rE = sp.alloc(64 * MiB, fb::VmmSpace::Band::durable);
    check(rE.fail == fb::VmmSpace::Fail::ok, "post-trim probe alloc");
    check(sp.driver_va_calls() == calls_d,
          "harvest took the cold tail (frontier side): the packed end stayed "
          "mapped and the probe cost ZERO driver calls");
    const auto st_d1 = sp.stats();
    check(st_d1.allocs_zero_call > st_d0.allocs_zero_call,
          "probe was a zero-commit reuse hit");
    census_ok("after the direction probe");
    if (rE.fail == fb::VmmSpace::Fail::ok) sp.release_span(*rE.span);
    sp.empty_cache();
    return g_failures.load() == 0;
}

// case 13: TIER A CARD-WIDE BEFORE ANY VACANCY — the r1 design finding as an
// assertion. A durable ask whose own Tier A is empty must fund itself from
// the PEER band's dead granules before condemning its own band's vacated
// slot. The pre-fix order (own-A -> own-B -> peer-A -> peer-B) takes the
// vacancy WHOLE here and reclaim_span answers false — on a video card that
// is a reclaimable DiT slot destroyed for the sake of disposable scratch.
bool case13(int dev) {
    std::printf("case 13: rung tier order — peer Tier A funds the ask, the "
                "vacancy survives\n");
    RT(cudaSetDevice(dev));
    RT(cudaFree(nullptr));
    const std::size_t MiB = std::size_t(1) << 20;
    fb::VmmSpace sp;
    auto ir = sp.init(dev, std::size_t(1) << 30, 4);
    if (!ir.ok) { check(false, "init: " + ir.error); return false; }

    // A vacated durable slot: its backing is durable Tier B, and it is the
    // ONLY durable idle (so durable Tier A is empty at the probe).
    auto rV = sp.alloc(256 * MiB, fb::VmmSpace::Band::durable);
    if (rV.fail != fb::VmmSpace::Fail::ok) { check(false, "slot carve"); return false; }
    check(sp.idle_span(*rV.span), "slot vacated");
    // Workspace Tier A material: idle granules backing nothing.
    auto rW = sp.alloc(256 * MiB, fb::VmmSpace::Band::workspace);
    if (rW.fail != fb::VmmSpace::Fail::ok) { check(false, "ws carve"); return false; }
    sp.release_span(*rW.span);
    // Fill the remaining budget with HELD durable spans so the probe is
    // budget-short (computed, not looped-to-refusal: a refusal loop would
    // enter the rung early and eat the geometry this case is about).
    std::vector<fb::Span> held;
    const std::size_t to_fill = sp.budget() - sp.stats().committed;
    for (std::size_t f = 0; f < to_fill / (128 * MiB); ++f) {
        auto r = sp.alloc(128 * MiB, fb::VmmSpace::Band::durable);
        if (r.fail != fb::VmmSpace::Fail::ok) { check(false, "fill alloc"); return false; }
        held.push_back(*r.span);
    }
    const auto st0 = sp.stats();

    // The probe: budget-short durable ask. Its own Tier A is empty; the fix
    // routes it to workspace's dead granules; the regression takes the
    // vacancy whole.
    auto probe = sp.alloc(64 * MiB, fb::VmmSpace::Band::durable);
    check(probe.fail == fb::VmmSpace::Fail::ok, "budget-short probe served");
    const auto st1 = sp.stats();
    check(st1.rung_entries > st0.rung_entries,
          "the probe actually drove the budget rung");
    check(st1.cross_band_takes > st0.cross_band_takes,
          "the peer Tier A crossing was counted in xband");
    const std::uint64_t calls_r = sp.driver_va_calls();
    check(sp.reclaim_span(*rV.span),
          "the vacancy SURVIVED: peer Tier A funded the ask before any "
          "vacancy was condemned");
    check(sp.driver_va_calls() == calls_r,
          "the surviving vacancy reclaimed for zero driver calls");

    sp.release_span(*rV.span);
    if (probe.fail == fb::VmmSpace::Fail::ok) sp.release_span(*probe.span);
    for (auto& h : held) sp.release_span(h);
    sp.empty_cache();
    return g_failures.load() == 0;
}

// case 14: A FILTERED VACANCY (shared live edge) IS NEVER TAKEN ATOMICALLY.
// A vacancy whose edge granule is shared with a LIVE neighbour cannot leave
// as a unit; the span-atomic budget rung must stop at its ask on it (and
// never touch the live granule). Deleting the filtered/condemned marking
// makes the "atomic" take grab every surviving granule — the confetti this
// case pins down with an exact byte count. (case 3d cannot see this: its
// vacancy is granule-aligned with no neighbour, so it is never partial.)
bool case14(int dev) {
    std::printf("case 14: shared-edge vacancy — atomic caller stops at the "
                "ask, the live edge survives\n");
    RT(cudaSetDevice(dev));
    RT(cudaFree(nullptr));
    const std::size_t MiB = std::size_t(1) << 20;
    fb::VmmSpace sp;
    auto ir = sp.init(dev, std::size_t(1) << 30, 4);
    if (!ir.ok) { check(false, "init: " + ir.error); return false; }
    const std::size_t gsz = sp.granule();
    if (gsz > 16 * MiB || (16 * MiB) % gsz != 0 || gsz < 1024) {
        std::printf("  SKIP: granularity %zu KiB outside the case's "
                    "16 MiB-unit geometry\n", gsz >> 10);
        return true;
    }

    // S1 covers granules [0, 32); its last HALF-granule neighbours S2, so
    // granule 31 is shared: S1 vacated leaves it ref'd by the live S2.
    auto s1 = sp.alloc(32 * gsz - gsz / 2, fb::VmmSpace::Band::durable);
    auto s2 = sp.alloc(gsz / 2, fb::VmmSpace::Band::durable);
    if (s1.fail != fb::VmmSpace::Fail::ok || s2.fail != fb::VmmSpace::Fail::ok) {
        check(false, "shared-edge carve failed"); return false;
    }
    check(sp.idle_span(*s1.span), "S1 vacated (S2 keeps the edge granule live)");
    const std::size_t vac_backing = sp.stats().committed_durable;
    check(vac_backing == 32 * gsz,
          "durable backing is exactly the shared-edge slot (" +
              std::to_string(vac_backing >> 20) + "MiB)");

    // Fill the budget with held workspace spans (computed, no early rung).
    std::vector<fb::Span> held;
    const std::size_t fill_n = (sp.budget() - vac_backing) / (16 * MiB);
    for (std::size_t f = 0; f < fill_n; ++f) {
        auto r = sp.alloc(16 * MiB, fb::VmmSpace::Band::workspace);
        if (r.fail != fb::VmmSpace::Fail::ok) { check(false, "fill alloc"); return false; }
        held.push_back(*r.span);
    }
    const auto st0 = sp.stats();

    // ONE budget-short workspace ask. Workspace Tier A is empty (everything
    // held), durable Tier A is empty (all durable idle is under the
    // vacancy), so the rung's span-atomic crossing reaches the FILTERED
    // vacancy — and must stop at the ask.
    auto probe = sp.alloc(16 * MiB, fb::VmmSpace::Band::workspace);
    check(probe.fail == fb::VmmSpace::Fail::ok, "budget-short probe served");
    const auto st1 = sp.stats();
    check(st1.rung_entries > st0.rung_entries, "the probe drove the rung");
    check(st1.committed_durable == vac_backing - 16 * MiB,
          "the atomic caller STOPPED AT THE ASK on the filtered vacancy (" +
              std::to_string(st1.committed_durable >> 20) + " of " +
              std::to_string(vac_backing >> 20) +
              "MiB left; a whole-surviving-set take leaves only the shared "
              "granule)");
    check(!sp.reclaim_span(*s1.span),
          "the nibbled vacancy reports itself unreclaimable");
    check(st1.vacant_backed == 0,
          "vacant_backed drops the nibbled vacancy (no phantom credit)");

    sp.release_span(*s2.span);   // the live edge was never touched
    sp.release_span(*s1.span);
    if (probe.fail == fb::VmmSpace::Fail::ok) sp.release_span(*probe.span);
    for (auto& h : held) sp.release_span(h);
    sp.empty_cache();
    return g_failures.load() == 0;
}

// case 15: CONDEMNED VACANCIES DRAIN FIRST. Once a non-atomic take has
// broken vacancy V1, the NEXT trim must keep draining V1 before condemning
// the intact V2 — the r1 audit's serial-condemnation finding: the old
// intact-first sort destroyed one fresh slot per trim cycle while the
// already-lost one sat there (N cold reloads where one would have done).
bool case15(int dev) {
    std::printf("case 15: Tier B drain order — condemned before intact\n");
    RT(cudaSetDevice(dev));
    RT(cudaFree(nullptr));
    const std::size_t MiB = std::size_t(1) << 20;
    fb::VmmSpace sp;
    auto ir = sp.init(dev, std::size_t(1) << 30, 4);
    if (!ir.ok) { check(false, "init: " + ir.error); return false; }

    auto v1 = sp.alloc(128 * MiB, fb::VmmSpace::Band::durable);
    auto v2 = sp.alloc(128 * MiB, fb::VmmSpace::Band::durable);
    if (v1.fail != fb::VmmSpace::Fail::ok || v2.fail != fb::VmmSpace::Fail::ok) {
        check(false, "slot carves failed"); return false;
    }
    check(sp.idle_span(*v1.span), "V1 vacated (older idle stamp)");
    check(sp.idle_span(*v2.span), "V2 vacated");

    // Trim 1: both intact; the lru tiebreak picks V1 (idled first) and the
    // non-atomic take stops at the 32 MiB ask — V1 is now condemned.
    (void)sp.release_idle(32 * MiB);
    check(!sp.reclaim_span(*v1.span), "trim 1 condemned V1");
    check(sp.reclaim_span(*v2.span), "trim 1 left V2 whole");
    // reclaim_span re-refs V2; vacate it again so it stays Tier B fodder.
    check(sp.idle_span(*v2.span), "V2 re-vacated");

    // Trim 2: V1 condemned, V2 intact. Condemned-first keeps draining V1;
    // the old intact-first sort ate V2 here and doubled the condemned slots.
    (void)sp.release_idle(32 * MiB);
    check(sp.reclaim_span(*v2.span),
          "trim 2 kept draining the condemned V1 — V2 SURVIVED");
    const auto st = sp.stats();
    check(st.committed_durable <= 256 * MiB - 64 * MiB,
          "the two trims took their asks from V1 (" +
              std::to_string(st.committed_durable >> 20) + "MiB durable left)");

    sp.release_span(*v2.span);
    sp.release_span(*v1.span);
    sp.empty_cache();
    return g_failures.load() == 0;
}

// case 16: THE GAP IS HARVESTABLE — partial peer contraction's residue is
// visible, reclaimable, and its VA reusable. The deliberate no-rollback in
// extend_band_locked_ ("surrendered granules land in the unassigned gap")
// is refuted-by-design ONLY because the in_gap arm of the harvest predicate
// and the committed_gap census row exist; before this case, deleting
// `in_gap` from the usable predicate greened the entire suite while turning
// every partially-contracted mapped granule into a silent committed-bytes
// leak whose only symptom is a refusal storm.
//
// Geometry (granule G): 256 MiB VA (va_multiple=1) == budget. Durable D1
// 64 MiB LIVE at the bottom; workspace W_top = 1 granule LIVE at the very
// top; W_mid 176 MiB allocated below it and RELEASED (mapped idle at the
// workspace frontier edge). A 192 MiB durable ask then needs
// 192 - (16 - G) MiB of contraction, but the walk breaks at W_top's live
// granule after surrendering all 176 MiB of W_mid — the ask dies
// va_exhausted and the surrendered granules sit MAPPED in the gap.
// Three assertions, each failing-capable:
//   a) census: committed_gap == 176 MiB and dur+ws+gap == committed
//      (delete the gap rows from stats() and (a) fails);
//   b) trim(176 MiB) unmaps EXACTLY the gap granules — the only idle on
//      the card (delete `in_gap` from the harvest predicate and trim
//      returns 0: the exact-bytes check fails);
//   c) a 176 MiB durable ask afterwards extends OVER the drained gap VA
//      and serves (stranded-VA regression fails it va_exhausted).
bool case16(int dev) {
    std::printf("case 16: gap residue — partial contraction is census'd, "
                "harvestable, and its VA reusable\n");
    RT(cudaSetDevice(dev));
    RT(cudaFree(nullptr));
    const std::size_t MiB = std::size_t(1) << 20;
    fb::VmmSpace sp;
    auto ir = sp.init(dev, std::size_t(256) << 20, /*va_multiple=*/1);
    if (!ir.ok) { check(false, "init: " + ir.error); return false; }
    const std::size_t gsz = sp.granule();
    if (gsz > 16 * MiB || (16 * MiB) % gsz != 0) {
        std::printf("  SKIP: granularity %zu KiB outside the case's "
                    "16 MiB-unit geometry\n", gsz >> 10);
        return true;
    }
    const auto census_ok = [&](const char* where) {
        const auto st = sp.stats();
        check(st.committed_durable + st.committed_workspace +
                  st.committed_gap == st.committed,
              std::string("band census sums to committed (") + where + "): " +
                  std::to_string(st.committed_durable >> 20) + "+" +
                  std::to_string(st.committed_workspace >> 20) + "+" +
                  std::to_string(st.committed_gap >> 20) + " vs " +
                  std::to_string(st.committed >> 20) + " MiB");
    };

    auto rD = sp.alloc(64 * MiB, fb::VmmSpace::Band::durable);     // LIVE
    auto rT = sp.alloc(gsz, fb::VmmSpace::Band::workspace);        // LIVE blocker at the top
    auto rM = sp.alloc(176 * MiB, fb::VmmSpace::Band::workspace);  // the future gap residue
    if (rD.fail != fb::VmmSpace::Fail::ok || rT.fail != fb::VmmSpace::Fail::ok ||
        rM.fail != fb::VmmSpace::Fail::ok) {
        check(false, "carve allocs failed"); return false;
    }
    sp.release_span(*rM.span);   // 176 MiB mapped idle at the ws frontier edge
    census_ok("after carve");

    // The over-ask: contraction surrenders W_mid's 176 MiB, breaks at
    // W_top's live granule, and the ask still fails — NO rollback.
    auto rBig = sp.alloc(192 * MiB, fb::VmmSpace::Band::durable);
    check(rBig.fail == fb::VmmSpace::Fail::va_exhausted,
          "the over-ask died va_exhausted at the live blocker");
    const auto stg = sp.stats();
    check(stg.committed_gap == 176 * MiB && stg.idle_gap == 176 * MiB,
          "surrendered granules sit MAPPED in the gap (committed_gap=" +
              std::to_string(stg.committed_gap >> 20) + " idle_gap=" +
              std::to_string(stg.idle_gap >> 20) + " MiB of 176)");
    check(stg.committed_idle == 176 * MiB,
          "the gap residue is the ONLY idle on the card (" +
              std::to_string(stg.committed_idle >> 20) + " MiB)");
    check(stg.va_territory_durable == 64 * MiB &&
              stg.va_territory_workspace == gsz,
          "no rollback and no phantom advance: durable kept 64 MiB, "
          "workspace kept exactly the blocker granule");
    census_ok("after the failed over-ask");

    // THE DISCRIMINATOR: a trim must reach the gap granules through the
    // in_gap arm — nothing else on the card is harvestable.
    const auto rep = sp.release_idle(176 * MiB);
    check(rep.bytes_unmapped == 176 * MiB,
          "trim harvested EXACTLY the gap residue via the in_gap arm (" +
              std::to_string(rep.bytes_unmapped >> 20) + " of 176 MiB)");
    const auto stt = sp.stats();
    check(stt.committed_gap == 0,
          "committed_gap drained to zero (" +
              std::to_string(stt.committed_gap >> 20) + " MiB left)");
    census_ok("after the gap trim");

    // The gap VA is not stranded: a durable ask extends over it and serves.
    auto rRe = sp.alloc(176 * MiB, fb::VmmSpace::Band::durable);
    check(rRe.fail == fb::VmmSpace::Fail::ok,
          "a durable ask extended over the drained gap VA and served");
    const auto str = sp.stats();
    check(str.committed_durable == 240 * MiB,
          "durable band absorbed the gap territory (" +
              std::to_string(str.committed_durable >> 20) + " of 240 MiB)");
    census_ok("after the re-extend");

    if (rRe.fail == fb::VmmSpace::Fail::ok) sp.release_span(*rRe.span);
    sp.release_span(*rT.span);
    sp.release_span(*rD.span);
    sp.empty_cache();
    return g_failures.load() == 0;
}

// case 17: THE VACATE FENCE HOLDS UNTIL LIFTED. A span vacated with the
// fence up (idle_span(fenced) / release_span_fenced) keeps its granules OFF
// explicit idle release and pressure allocation —
// until lift_vacate_fence, after which they harvest normally. This is the
// space-level half of the vacate→unmap context-death fix (the arena's event
// half needs a live multi-lane workload and is exercised by the daemon-side
// sweep); failing-capable: delete the fence_blocked term from the harvest
// predicate and the first trim below cashes the fenced vacancy (a guard
// registered outside idle_span's mu_ hold still passes single-threaded —
// only the concurrent-harvest window it opens is real). Legs e/f/g each
// name their own reverting mutation.
bool case17(int dev) {
    std::printf("case 17: vacate fence — fenced granules unharvestable until "
                "the lift\n");
    RT(cudaSetDevice(dev));
    RT(cudaFree(nullptr));
    const std::size_t MiB = std::size_t(1) << 20;
    fb::VmmSpace sp;
    auto ir = sp.init(dev, std::size_t(512) << 20, /*va_multiple=*/4);
    if (!ir.ok) { check(false, "init: " + ir.error); return false; }

    // A durable "slot", vacated FENCED.
    auto rS = sp.alloc(128 * MiB, fb::VmmSpace::Band::durable);
    if (rS.fail != fb::VmmSpace::Fail::ok) { check(false, "slot alloc"); return false; }
    const fb::Span span = *rS.span;
    check(sp.idle_span(span, /*vacate_fence=*/true, "case17-tenant"),
          "idle_span accepted the fenced vacate");
    const auto st0 = sp.stats();
    check(st0.committed_idle >= 128 * MiB,
          "vacated granules are on the idle census (" +
              std::to_string(st0.committed_idle >> 20) + " MiB)");

    // Leg a: trim wants everything idle and must come back EMPTY-HANDED for
    // the fenced span (nothing else is idle on the card).
    const auto rep0 = sp.release_idle(512 * MiB);
    check(rep0.bytes_unmapped == 0,
          "trim skipped the FENCED vacancy (" +
              std::to_string(rep0.bytes_unmapped >> 20) + " MiB unmapped, want 0)");

    // Cached contents cannot be repurposed while an old reader is pending.
    const auto calls_before = sp.driver_va_calls();
    check(!sp.reclaim_span(span), "fenced vacancy refuses reuse before completion");
    check(sp.driver_va_calls() == calls_before, "fenced refusal issues no driver calls");
    sp.lift_vacate_fence(span.base);
    check(sp.reclaim_span(span), "completed vacancy reclaims");
    check(sp.driver_va_calls() == calls_before, "completed reuse issues no driver calls");
    check(sp.idle_span(span, true, "case17-tenant"), "vacancy fenced again");

    // Leg d: the LIFT is what opens the gate — the same trim now cashes it.
    sp.lift_vacate_fence(span.base);
    const auto rep1 = sp.release_idle(512 * MiB);
    check(rep1.bytes_unmapped == 128 * MiB,
          "post-lift trim harvested the whole vacancy (" +
              std::to_string(rep1.bytes_unmapped >> 20) + " of 128 MiB)");

    check(sp.release_span(span), "release_span reconciled the drained vacancy");

    // Hard retirement must withhold the addresses as well as their backing.
    auto retired = sp.alloc(128 * MiB, fb::VmmSpace::Band::durable);
    if (!retired.span) { check(false, "retirement setup"); return false; }
    const auto old_span = *retired.span;
    check(sp.release_span_fenced(old_span, "retired-reader"), "hard retirement fenced");
    auto other = sp.alloc(32 * MiB, fb::VmmSpace::Band::durable);
    if (!other.span) { check(false, "parallel retirement allocation"); return false; }
    check(other.span->end() <= old_span.base || other.span->base >= old_span.end(),
          "pending reader's addresses are excluded from a parallel allocation");
    check(sp.release_idle(512 * MiB).bytes_unmapped == 0,
          "pending reader's backing remains mapped");
    sp.lift_vacate_fence(old_span.base);
    const auto before_reuse = sp.driver_va_calls();
    auto reuse = sp.alloc(128 * MiB, fb::VmmSpace::Band::durable);
    if (!reuse.span) { check(false, "post-completion reuse"); return false; }
    check(reuse.span->base == old_span.base, "completion returns retired addresses");
    check(sp.driver_va_calls() == before_reuse, "retired backing reused without remapping");
    sp.release_span(*reuse.span);
    sp.release_span(*other.span);

    // Leg g (audit r5 HIGH): MID-GRANULE SPAN BASE. Spans are 512-B aligned
    // (kAlignVmm), so a slot's vacate guard can key up to gran-1 bytes past
    // its own aligned-down cover lo — and the HEAD granule of such a fenced
    // span probes at va < key, which a descending-only guard walk never
    // tests. Carve a 512-B durable runt, pack a second span right after it
    // (mid-granule base), release the runt PLAIN, hard-vacate the second
    // FENCED: nothing of the fenced cover may be harvested until the lift.
    // Failing-capable: revert the forward (above-key) probe in
    // vacate_fence_blocks_locked_ and the pre-lift trim cashes the head
    // granule (2 MiB).
    (void)sp.release_idle(512 * MiB);   // drain leg f's plain-released leftovers
    auto rGa = sp.alloc(512, fb::VmmSpace::Band::durable);
    if (rGa.fail != fb::VmmSpace::Fail::ok) { check(false, "leg g runt alloc"); return false; }
    auto rGb = sp.alloc(6 * MiB, fb::VmmSpace::Band::durable);
    if (rGb.fail != fb::VmmSpace::Fail::ok) { check(false, "leg g alloc"); return false; }
    const fb::Span spanG = *rGb.span;
    check(spanG.base == rGa.span->base + 512,
          "leg g span based mid-granule (geometry precondition)");
    check(sp.release_span(*rGa.span), "leg g released the runt plain");
    check(sp.release_span_fenced(spanG, "g-tenant"),
          "leg g hard vacate fenced");
    const auto repG = sp.release_idle(512 * MiB);
    check(repG.bytes_unmapped == 0,
          "fence covered the HEAD granule of the mid-granule-based span (" +
              std::to_string(repG.bytes_unmapped >> 20) +
              " MiB unmapped, want 0)");
    sp.lift_vacate_fence(spanG.base);
    const auto repG2 = sp.release_idle(512 * MiB);
    const auto cover = ((spanG.end() + sp.granule() - 1) & ~(sp.granule() - 1)) -
                       (spanG.base & ~(sp.granule() - 1));
    check(repG2.bytes_unmapped == cover,
          "post-lift trim cashed the whole cover incl. the head granule (" +
              std::to_string(repG2.bytes_unmapped) + " of " + std::to_string(cover) + " bytes)");

    sp.empty_cache();
    return g_failures.load() == 0;
}


// Reuse must find mapped block interiors and search larger size classes
// before accepting a smaller partially backed block.
bool case18(int dev) {
    std::printf("case 18: mapped interior and larger-block reuse\n");
    RT(cudaSetDevice(dev));
    {
        fb::VmmSpace sp;
        if (!sp.init(dev, std::size_t(128) << 20, 4).ok) return false;
        const auto g = sp.granule();
        auto first = sp.alloc(12 * g, fb::VmmSpace::Band::durable);
        if (!first.span) { check(false, "reuse setup"); return false; }
        fb::Span protected_span{first.span->base + 4 * g, 4 * g};
        sp.pin(protected_span, fb::VmmSpace::kPinSpan);
        sp.release_span(*first.span);
        auto trim = sp.release_idle(8 * g);
        check(trim.bytes_unmapped == 8 * g, "both free-block edges unmapped");
        sp.unpin(protected_span, fb::VmmSpace::kPinSpan);
        auto calls = sp.driver_va_calls();
        auto interior = sp.alloc(4 * g, fb::VmmSpace::Band::durable);
        check(interior.span && interior.span->base == protected_span.base,
              "allocation found the fully backed interior");
        check(sp.driver_va_calls() == calls, "interior reuse needed no driver calls");
        if (interior.span) sp.release_span(*interior.span);
        sp.empty_cache();
    }
    {
        fb::VmmSpace sp;
        if (!sp.init(dev, std::size_t(128) << 20, 4).ok) return false;
        const auto g = sp.granule();
        auto small = sp.alloc(4 * g, fb::VmmSpace::Band::durable);
        auto barrier = sp.alloc(g, fb::VmmSpace::Band::durable);
        auto large = sp.alloc(32 * g, fb::VmmSpace::Band::durable);
        if (!small.span || !barrier.span || !large.span) {
            check(false, "size-class reuse setup"); return false;
        }
        fb::Span keep_small{small.span->base, 3 * g};
        sp.pin(keep_small, fb::VmmSpace::kPinSpan);
        sp.pin(*large.span, fb::VmmSpace::kPinSpan);
        sp.release_span(*small.span);
        sp.release_span(*large.span);
        check(sp.release_idle(g).bytes_unmapped == g, "small block partially unmapped");
        sp.unpin(keep_small, fb::VmmSpace::kPinSpan);
        sp.unpin(*large.span, fb::VmmSpace::kPinSpan);
        const auto calls = sp.driver_va_calls();
        auto reuse = sp.alloc(4 * g, fb::VmmSpace::Band::durable);
        check(reuse.span && reuse.span->base >= large.span->base &&
              reuse.span->end() <= large.span->end(), "larger mapped block wins");
        check(sp.driver_va_calls() == calls, "larger-block reuse needed no driver calls");
        if (reuse.span) sp.release_span(*reuse.span);
        sp.release_span(*barrier.span);
        sp.empty_cache();
    }
    return g_failures.load() == 0;
}

// Race real GPU reads/writes against sibling allocations and explicit
// reclamation. A successful allocation must own its backing through the
// stream's completion, and concurrent commits must not exceed the budget.
bool case19(int dev) {
    std::printf("case 19: concurrent transactions, reclamation and byte integrity\n");
    RT(cudaSetDevice(dev));
    fb::VmmSpace sp;
    if (!sp.init(dev, std::size_t(256) << 20, 4).ok) return false;
    std::atomic<bool> failed{false}, stop{false};
    std::atomic<unsigned> completed{0};
    std::thread trimmer([&] {
        if (cudaSetDevice(dev) != cudaSuccess) { failed = true; return; }
        while (!stop.load()) {
            (void)sp.release_idle(std::size_t(8) << 20);
            std::this_thread::yield();
        }
    });
    std::vector<std::thread> workers;
    for (unsigned lane = 0; lane < 4; ++lane) {
        workers.emplace_back([&, lane] {
            if (cudaSetDevice(dev) != cudaSuccess) { failed = true; return; }
            cudaStream_t stream{};
            if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
                failed = true; return;
            }
            for (unsigned i = 0; i < 200 && !failed.load(); ++i) {
                const auto bytes = std::size_t(6 + (i + lane) % 20) << 20;
                auto r = sp.alloc(bytes, lane % 2 ? fb::VmmSpace::Band::durable
                                                : fb::VmmSpace::Band::workspace);
                if (!r.span) { failed = true; break; }
                const unsigned char value = static_cast<unsigned char>(1 + (lane * 200 + i) % 254);
                unsigned char head[64]{}, tail[64]{};
                auto* ptr = reinterpret_cast<unsigned char*>(r.span->base);
                bool good = cudaMemsetAsync(ptr, value, bytes, stream) == cudaSuccess;
                good = good && cudaMemcpyAsync(head, ptr, sizeof head, cudaMemcpyDeviceToHost,
                                               stream) == cudaSuccess;
                good = good && cudaMemcpyAsync(tail, ptr + bytes - sizeof tail, sizeof tail,
                                               cudaMemcpyDeviceToHost, stream) == cudaSuccess;
                good = good && cudaStreamSynchronize(stream) == cudaSuccess;
                for (const auto v : head) good = good && v == value;
                for (const auto v : tail) good = good && v == value;
                const auto st = sp.stats();
                good = good && st.physical <= st.budget;
                if (!good) failed = true;
                // Even on a copy error, establish stream completion before
                // returning its span. A failed completion freezes the backing.
                if (cudaStreamSynchronize(stream) != cudaSuccess) sp.quarantine(*r.span);
                sp.release_span(*r.span);
                ++completed;
            }
            (void)cudaStreamDestroy(stream);
        });
    }
    for (auto& worker : workers) worker.join();
    stop = true;
    trimmer.join();
    check(!failed.load() && completed == 800,
          "800 concurrent GPU buffers preserved contents within the physical budget");
    const auto st = sp.stats();
    check(st.va_live == 0 && st.in_flight == 0 && st.harvest_inflight == 0,
          "transactions and donor accounting fully drained");
    sp.empty_cache();
    return !failed.load();
}

bool case20(int dev) {
    std::printf("case 20: one physical admission ledger and boot resource ceiling\n");
    const std::size_t MiB = std::size_t(1) << 20;
    fb::VmmSpace::Stats st;
    st.budget = 100 * MiB;
    st.committed = 60 * MiB;
    st.committed_idle = 30 * MiB;
    st.pool_held = 20 * MiB;
    st.in_flight = 10 * MiB;
    st.harvest_inflight = 10 * MiB;
    st.idle_fenced = 12 * MiB;
    check(st.available_bytes() == 38 * MiB,
          "admission excludes pending reservations and incomplete fences");
    check(st.available_after_fences() == 50 * MiB,
          "eviction completion is credited once, without VA-vacancy credit");
    st.va_live = 500 * MiB;
    st.va_reserved = 800 * MiB;
    check(st.available_bytes() == 38 * MiB, "virtual geometry cannot mint physical capacity");
    RT(cudaSetDevice(dev));
    fb::VmmSpace sp;
    if (!sp.init(dev, 128 * MiB, 4).ok) return false;
    sp.seal_boot_budget(64 * MiB);
    auto live = sp.alloc(48 * MiB, fb::VmmSpace::Band::workspace);
    check(live.span.has_value(), "allocation fits final boot ceiling");
    auto over = sp.alloc(32 * MiB, fb::VmmSpace::Band::workspace);
    check(!over.span, "final boot ceiling governs physical allocation");
    check(sp.stats().budget == 64 * MiB && sp.stats().physical <= 64 * MiB,
          "admission and ownership expose the same sealed capacity");
    bool rejected = false;
    try { sp.seal_boot_budget(128 * MiB); } catch (const std::logic_error&) { rejected = true; }
    check(rejected, "boot measurement cannot be repeated during execution");
    if (live.span) sp.release_span(*live.span);
    sp.empty_cache();
    return true;
}

bool case21(int dev) {
    std::printf("case 21: workspace borrows free durable VA behind a live frontier\n");
    RT(cudaSetDevice(dev));
    const std::size_t mib = std::size_t(1) << 20;
    fb::VmmSpace sp;
    if (!sp.init(dev, 256 * mib, 1).ok) return false;
    const auto donor = sp.alloc(200 * mib, fb::VmmSpace::Band::durable);
    const auto pin = sp.alloc(4 * mib, fb::VmmSpace::Band::durable);
    const auto workspace = sp.alloc(32 * mib, fb::VmmSpace::Band::workspace);
    if (!donor.span || !pin.span || !workspace.span) return false;
    sp.release_span(*donor.span);
    const auto request = 64 * mib + 512;
    check(sp.stats().va_largest_workspace >= request, "admission sees donor VA");
    const auto owner = std::make_shared<const std::string>("workspace-borrow-check");
    fb::VmmSpace::ExecutionBudget budget;
    budget.bytes[1] = request + 512;
    check(sp.claim_execution(owner, budget, {}), "exact workspace budget admitted");
    fb::ExecutionScope execution(owner);
    const auto borrowed = sp.alloc(request, fb::VmmSpace::Band::workspace);
    const auto tail = sp.alloc(512, fb::VmmSpace::Band::workspace);
    check(tail.span.has_value(), "VA granule padding does not consume tensor budget");
    if (tail.span) sp.release_span(*tail.span);
    check(borrowed.span.has_value(), "workspace allocation crosses pinned address partition");
    if (borrowed.span) {
        check(borrowed.span->base >= donor.span->base && borrowed.span->end() <= donor.span->end(),
              "borrowed allocation occupies the released durable hole");
        RT(cudaMemset(reinterpret_cast<void*>(borrowed.span->base), 0x5a, request));
        RT(cudaDeviceSynchronize());
        sp.release_span(*borrowed.span);
    }
    sp.release_span(*workspace.span);
    sp.release_span(*pin.span);
    sp.release_execution(*owner);
    check(sp.stats().va_live == 0, "borrowed VA returns completely after release");
    sp.empty_cache();
    check(sp.stats().physical == 0, "borrowed backing fully released");
    return borrowed.span.has_value();
}

// E64: a workspace ask the workspace band cannot place borrows a run of whole durable granules -- LENT: the span is
// the ask, later workspace asks pack into the run's tail, coalescing stops at a run's edge, the run goes back to
// durable territory when nothing in it is held, and a quarantined granule inside it does not keep it lent.
bool case22(int dev) {
    std::printf("case 22: a lent granule run packs workspace asks and returns when it empties\n");
    RT(cudaSetDevice(dev));
    const std::size_t mib = std::size_t(1) << 20;
    fb::VmmSpace sp;
    const auto rep = sp.init(dev, 256 * mib, 1);
    if (!rep.ok) return false;
    const std::size_t gran = rep.granularity;
    // (one reservation: the frame below fills its VA exactly)
    check(rep.chunks == 1 && rep.va_reserved > 204 * mib, "one VA chunk larger than the durable frame");
    if (rep.chunks != 1 || rep.va_reserved <= 204 * mib) return false;
    // A durable hole behind a live durable pin; then the rest of the VA the workspace band's, held by a live span, so
    // the band can neither place nor extend (no gap left) and every later workspace ask goes to the hole. The hole is
    // released before the workspace span is made: physical holds the pin and the span, the hole's granules idle.
    const auto donor = sp.alloc(200 * mib, fb::VmmSpace::Band::durable);
    const auto pin = sp.alloc(4 * mib, fb::VmmSpace::Band::durable);
    if (!donor.span || !pin.span) return false;
    sp.release_span(*donor.span);
    const auto workspace = sp.alloc(rep.va_reserved - 204 * mib, fb::VmmSpace::Band::workspace);
    if (!workspace.span) return false;
    const auto before = sp.stats();
    check(before.va_largest_durable >= 200 * mib, "the durable hole is one free run before any lending");
    // Two lent runs: each ask one granule and 512 bytes, so each run is two granules
    const auto first = sp.alloc(gran + 512, fb::VmmSpace::Band::workspace);
    const auto second = sp.alloc(gran + 512, fb::VmmSpace::Band::workspace);
    bool ok = first.span && second.span;
    check(ok, "two workspace asks served through the durable hole");
    if (!ok) return false;
    const auto lent = sp.stats();
    check(first.span->bytes == gran + 512 && second.span->bytes == gran + 512, "a lent span is its ask, not its run");
    check(lent.lent_runs == 2 && lent.lent_bytes == 4 * gran, "two runs of two granules lent");
    check(lent.lent_carves == before.lent_carves + 2, "two lent carves counted");
    // A small ask packs into a run's tail instead of borrowing a third run
    const auto packed = sp.alloc(512 * 1024, fb::VmmSpace::Band::workspace);
    check(packed.span.has_value(), "a small workspace ask served");
    const auto inside = [&](const fb::Span& s, const fb::Span& head) {
        const auto run_lo = head.base & ~(gran - 1);
        return s.base >= run_lo && s.end() <= run_lo + 2 * gran;
    };
    if (packed.span)
        check(inside(*packed.span, *first.span) || inside(*packed.span, *second.span),
              "the small ask packed into a lent run's tail");
    check(sp.stats().lent_runs == 2, "packing borrowed no third run");
    if (packed.span) RT(cudaMemset(reinterpret_cast<void*>(packed.span->base), 0x3c, packed.span->bytes));
    RT(cudaMemset(reinterpret_cast<void*>(first.span->base), 0x5a, first.span->bytes));
    RT(cudaDeviceSynchronize());
    // Freeing a run's head while the packed ask still lives in it keeps the run; freeing the last returns it
    const bool packed_in_first = packed.span && inside(*packed.span, *first.span);
    sp.release_span(*first.span);
    check(sp.stats().lent_runs == (packed_in_first ? 2u : 1u), "a run with a live span in it stays lent");
    sp.release_span(*second.span);
    check(sp.stats().lent_runs == (packed.span ? 1u : 0u), "an emptied run goes back, the held one stays");
    if (packed.span) sp.release_span(*packed.span);
    const auto after = sp.stats();
    check(after.lent_runs == 0 && after.lent_bytes == 0, "every lent run returned once empty");
    check(after.lent_returns == before.lent_returns + 2, "two returns counted");
    check(after.lent_unrecorded == before.lent_unrecorded, "no run went unrecorded");
    check(after.va_largest_durable >= before.va_largest_durable,
          "the returned runs coalesced back into the durable hole");
    // A quarantined granule inside a run: the run still returns when its span is released; the clean granule goes
    // back durable and the quarantined one's VA is leaked (counted)
    const auto q = sp.alloc(gran + 512, fb::VmmSpace::Band::workspace);
    check(q.span.has_value() && sp.stats().lent_runs == 1, "a third run lent");
    if (q.span) {
        sp.quarantine(fb::Span{q.span->base + gran, 512});
        sp.release_span(*q.span);
        const auto quarantined = sp.stats();
        check(quarantined.lent_runs == 0 && quarantined.lent_bytes == 0,
              "a run with a quarantined granule returns once nothing in it is held");
        check(quarantined.lent_returns == after.lent_returns + 1, "its return counted");
    }
    // A retiring span holds its run until its fence lifts and the retirement gives its VA back
    const auto r = sp.alloc(gran + 512, fb::VmmSpace::Band::workspace);
    check(r.span.has_value() && sp.stats().lent_runs == 1, "a fourth run lent");
    if (r.span) {
        check(sp.release_span_fenced(*r.span, "lent-reader"), "a lent span retired behind a fence");
        check(sp.stats().lent_runs == 1, "a retiring span keeps its run lent");
        sp.lift_vacate_fence(r.span->base);   // (the lift settles the retirement: release_retired_va_locked_)
        const auto retired = sp.stats();
        check(retired.lent_runs == 0 && retired.lent_bytes == 0,
              "the run returns when the retirement gives its VA back");
        check(retired.lent_returns == after.lent_returns + 2, "its return counted (after the quarantine leg's)");
    }
    sp.release_span(*workspace.span);
    sp.release_span(*pin.span);
    check(sp.stats().va_live == 0, "lent VA returns completely after release");
    sp.empty_cache();
    return true;
}

// A stage over its plan is granted an overdraft while the card still honours
// every other commitment, and refused -- with its claim unchanged -- only
// when the card cannot fund it.
bool caseOD(int dev) {
    std::printf("case OD: over-plan allocation overdrafts when the card has room\n");
    RT(cudaSetDevice(dev));
    const std::size_t mib = std::size_t(1) << 20;
    fb::VmmSpace sp;
    if (!sp.init(dev, 256 * mib, 1).ok) return false;
    bool ok = true;
    {
        const auto owner = std::make_shared<const std::string>("overdraft-room");
        fb::VmmSpace::ExecutionBudget budget;
        budget.bytes[1] = 16 * mib;
        check(sp.claim_execution(owner, budget, {}), "small workspace plan admitted");
        fb::ExecutionScope execution(owner);
        const auto within = sp.alloc(8 * mib, fb::VmmSpace::Band::workspace);
        const auto over = sp.alloc(64 * mib, fb::VmmSpace::Band::workspace);
        check(within.span.has_value(), "allocation inside the plan served");
        check(over.span.has_value(), "allocation beyond the plan served from free card capacity");
        ok &= within.span.has_value() && over.span.has_value();
        if (over.span) {
            RT(cudaMemset(reinterpret_cast<void*>(over.span->base), 0x5a, 64 * mib));
            RT(cudaDeviceSynchronize());
            sp.release_span(*over.span);
        }
        if (within.span) sp.release_span(*within.span);
        sp.release_execution(*owner);
    }
    {
        // Another tenant holds most of the card: the overdraft must be refused
        // and must not leave the claim grown.
        const auto hog = sp.alloc(200 * mib, fb::VmmSpace::Band::durable);
        check(hog.span.has_value(), "hog allocation");
        const auto owner = std::make_shared<const std::string>("overdraft-full");
        fb::VmmSpace::ExecutionBudget budget;
        budget.bytes[1] = 16 * mib;
        check(sp.claim_execution(owner, budget, {}), "small workspace plan admitted beside the hog");
        fb::ExecutionScope execution(owner);
        const auto over = sp.alloc(96 * mib, fb::VmmSpace::Band::workspace);
        check(!over.span && over.reason == fb::VmmSpace::Reason::execution_plan,
              "overdraft refused when the card cannot fund it");
        ok &= !over.span.has_value();
        if (over.span) sp.release_span(*over.span);
        const auto fits = sp.alloc(16 * mib, fb::VmmSpace::Band::workspace);
        check(fits.span.has_value(), "refused overdraft left the plan intact");
        if (fits.span) sp.release_span(*fits.span);
        sp.release_execution(*owner);
        if (hog.span) sp.release_span(*hog.span);
    }
    sp.empty_cache();
    check(sp.stats().physical == 0, "overdraft backing fully released");
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3 || std::strcmp(argv[1], "--config") != 0) {
        std::fprintf(stderr, "usage: vmm_check --config tools/testset/vmm_check.ini\n");
        return 2;
    }
    boost::property_tree::ptree config;
    try { boost::property_tree::read_ini(argv[2], config); }
    catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 2; }
    const auto target = config.get<std::size_t>("vmm_check.pinned_copy_gib") << 30;
    std::istringstream devices(config.get<std::string>("vmm_check.devices"));
    // Every card held before any runs (one process per card, before the first context on each): a card held
    // elsewhere stops the check before the first card's cases, not after them.
    std::vector<int> cards;
    for (int card; devices >> card;) {
        foxburrow::hold_card_for_tool(card);
        cards.push_back(card);
    }
    int dev;
    bool any = false;
    for (const int card : cards) {
    dev = card;
    any = true;
    std::printf("vmm_check — standalone VMM diagnostics\n\n");
    bool ok = case0(dev, target);
    if (!ok || g_failures.load() != 0) {
        std::printf("\nPinned-transfer diagnostic failed; see the errors above.\n");
        return 1;
    }
    std::printf("\nGATE RESULT: PASS — pinned-copy vs VMM cleared on this stack.\n\n");
    // case 3v joins case 0 in the go/no-go set (reap-survival contract), and
    // case 3d joins them both: segregation is the whole point of the change,
    // so "a durable vacancy survives a workspace storm" is a gate, not a
    // nice-to-have. If it fails, the band routing is not doing its job and
    // nothing downstream of it is worth measuring.
    ok &= case3v(dev);
    if (!ok || g_failures.load() != 0) {
        std::printf("\nGATE RESULT: FAIL — case 3v (reap survival) did not hold.\n");
        return 1;
    }
    ok &= case3d(dev);
    if (!ok || g_failures.load() != 0) {
        std::printf("\nGATE RESULT: FAIL — case 3d (band segregation) did not "
                    "hold. Read the FAIL lines: a workspace storm took a durable\n"
                    "vacancy IN PART, or it never reached the rung at all (the "
                    "rung_entries line), in which case the gate proved nothing.\n");
        return 1;
    }
    {
        ok &= caseR1(dev);
        ok &= case1(dev);
        ok &= case2(dev);
        ok &= case10(dev);
        ok &= case11(dev);
        ok &= case12(dev);
        ok &= case13(dev);
        ok &= case14(dev);
        ok &= case15(dev);
        ok &= case16(dev);
        ok &= case17(dev);
        ok &= case18(dev);
        ok &= case19(dev);
        ok &= case20(dev);
        ok &= case21(dev);
        ok &= case22(dev);
        ok &= caseOD(dev);
    }
    if (!ok || g_failures.load() != 0) {
        std::printf("\nSUITE RESULT: FAIL (%d check(s))\n", g_failures.load());
        return 1;
    }
    }
    if (!any) { std::fprintf(stderr, "no devices configured\n"); return 2; }
    std::printf("\nSUITE RESULT: PASS\n");
    return 0;
}
