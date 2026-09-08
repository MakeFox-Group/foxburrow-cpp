// foxburrow-cpp daemon entry point.
//
//   foxburrowd [--models-dir DIR ...]
//              [--loras-dir DIR ...]
//              [--port 15888]
//              [--devices cuda:0,cuda:1]
//              [--io-threads 4]
//              [--hasher-threads 4]
//              [--ckpt-cache-gib 20]
//              [--lora-cache-gib 4]
//              [--assets <path/to/assets/tokenizer>]
//
// Models and LoRAs are enumerated on startup; SHA-256 + safetensors header
// inspection runs on a background thread pool. The daemon is ready to serve
// requests as soon as listening begins; per-model hashing finishes
// in the background. Requests that hit a still-hashing model block until
// it's done.

#include "foxburrow/shared_module_guard.hpp"   // poison_device from the D52 reaper
#include "foxburrow/ltx_tae.hpp"
#include "foxburrow/ltx_vae.hpp"
#include "foxburrow/ltx_upsampler.hpp"
#include "foxburrow/ltx_dit.hpp"
#include "foxburrow/cuda_graph_session.hpp"
#include "foxburrow/gemma3_tokenizer.hpp"
#include "foxburrow/gemma3_encoder.hpp"
#include "foxburrow/ltx_text.hpp"
#include "foxburrow/ltx_pipeline.hpp"
#include "foxburrow/minimax_h3_pipeline.hpp"
#include "foxburrow/broker.hpp"
#include "foxburrow/header_cache.hpp"
#include "foxburrow/config.hpp"
#include "foxburrow/fp8_quant.hpp"
#include "foxburrow/fp8_calib_cache.hpp"
#include "foxburrow/fp8_weight_cache.hpp"
#include <ATen/cuda/CUDAContextLight.h>
#include <c10/cuda/CUDAGuard.h>
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/dispatcher.hpp"
#include "foxburrow/lora_bake.hpp"
#include "foxburrow/model_loader_gate.hpp"
#include "foxburrow/sdxl_checkpoint_loader.hpp"
#include "foxburrow/dtype.hpp"
#include "foxburrow/fp8_native.hpp"
#include "foxburrow/host_monitor.hpp"
#include "foxburrow/http_server.hpp"
#include "foxburrow/planner_shadow.hpp"
#include "foxburrow/stage_profiler.hpp"
#include "foxburrow/image_io.hpp"      // set_max_input_edge_limit()
#include "foxburrow/vae_cache.hpp"
#include "foxburrow/demand_tracker.hpp"
#include "foxburrow/event_bus.hpp"
#include "foxburrow/owned_tasks.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/cpu_meter.hpp"
#include "foxburrow/pcie_topology.hpp"   // §7.6.1 per-GPU PCIe leaf + switch map
#include "foxburrow/tuning_manifest.hpp" // §D/§18 operator-knob manifest + lints

#include <nvml.h>

// Terminate diagnostics (see the std::set_terminate handler at the top of main).
#include "foxburrow/crash_context.hpp"
#include <cxxabi.h>      // __cxa_current_exception_type / __cxa_demangle
#include <execinfo.h>    // backtrace / backtrace_symbols_fd
#include <unistd.h>      // _exit, STDERR_FILENO
#include <exception>
#include <typeinfo>
#include <cstdio>
#include <cstdlib>
#include "foxburrow/family_traits.hpp"
#include "foxburrow/model_cache.hpp"
#include "foxburrow/pinned_staging.hpp"
#include "foxburrow/stage.hpp"
#include "foxburrow/traffic_stats.hpp"
#include "foxburrow/stage_decomposers.hpp"
#include "foxburrow/scheduler_driver.hpp"
#include "foxburrow/work_queue.hpp"
#include "foxburrow/runtime_tuning.hpp"   // process-global INI-backed tunables (formerly env vars)

#include <set>
#include <spdlog/spdlog.h>
#include <torch/torch.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cuda_runtime.h>

#include <chrono>
#include <array>
#include <csignal>
#include <cstdlib>
#include <unistd.h>   // write / STDERR_FILENO for the async-signal-safe SIGINT handler
#include <filesystem>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, sep)) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

void usage() {
    std::cerr <<
        "foxburrowd [--models-dir DIR]... [--loras-dir DIR]...\n"
        "           [--port 15888]\n"
        "           [--devices cuda:0,cuda:1]   (default: all visible CUDA devices)\n"
        "           [--io-threads 4]\n"
        "           [--hasher-threads 4]\n"
        "           [--ckpt-cache-gib 20] [--lora-cache-gib 4]\n"
        "           [--assets /home/makefoxbot/foxburrow-cpp/assets/tokenizer]\n";
}

void quiesce_device(int device) {
    try {
        using namespace std::chrono;
        const auto deadline = steady_clock::now() + seconds(120);
        auto& gpus = foxburrow::Gpus::instance();
        for (;;) {
            bool busy = false;
            for (std::size_t lane = 0; lane < gpus.lane_count(); ++lane) {
                const auto& current = gpus.lane(static_cast<int>(lane));
                if (current.card().device().index() == device
                    && current.busy_status() == foxburrow::Gpu::Busy::Busy) {
                    busy = true;
                    break;
                }
            }
            if (!busy) break;
            if (steady_clock::now() > deadline) {
                spdlog::error("[fb-alloc] dev={} quiesce deadline: a lane never reached its boundary — abandoning DIRTY", device);
                break;
            }
            std::this_thread::sleep_for(milliseconds(500));
        }
        (void)fb::FbCudaAllocator::instance().abandon_device(device);
        // Hook-free retirement: never enqueue unload work on the dead context.
        (void)foxburrow::residency_of(device).abandon_all();
    } catch (const std::exception& e) {
        spdlog::error("[fb-alloc] dev={} quiesce/abandon failed; card remains offline: {}", device, e.what());
    } catch (...) {
        spdlog::error("[fb-alloc] dev={} quiesce/abandon failed; card remains offline", device);
    }
}

}

int main(int argc, char** argv) {
    // ── CUDA caching-allocator configuration (compiled-in, no launch-line env) ──
    //
    // Do NOT enable expandable_segments or backend:cudaMallocAsync:
    //   • expandable_segments backs device allocations with the CUDA VMM API,
    //     which is incompatible with this daemon's pinned-host → device
    //     cudaMemcpyAsync weight-load path (PinnedSlotPool). It triggers
    //     cudaErrorInvalidValue on the weight copies and escalates to an
    //     "illegal memory access" that corrupts the context across all GPUs.
    //     (Verified failing on the live Silver daemon; upstream RFC #165419.)
    //   • cudaMallocAsync hard-fails attachOutOfMemoryObserver (TORCH_CHECK),
    //     which our whole reactive OOM strategy depends on, and cannot be
    //     switched on the compiled-in way (backend is locked post-init).
    //
    // The real problem is intra-pool fragmentation: the tiled-VAE encode carves
    // ~1.5 GiB tile blocks that get split/interleaved with hundreds of small
    // allocations, so a later 1.5 GiB contiguous tile alloc faults with GBs
    // "free" — the free remainder is trapped inside segments still pinned by a
    // live sub-block and cannot be cudaFree'd back to the driver at fault time.
    //
    // setAllocatorSettings() is a first-class runtime API: it re-parses the conf
    // and OVERWRITES max_split_size / gc_threshold live (no once-guard), and the
    // allocator reads those getters at every allocation decision — so a call here
    // wins over the too-late load-time env parse, WITHOUT touching the segment
    // backing (fully compatible with the pinned-host copy path). Must run once,
    // single-threaded, before any CUDA tensor work / model load.
    //
    //   max_split_size_mb:512  — blocks ≥512 MiB are never split. Our ~1.5 GiB
    //     tile blocks become non-splittable → a freed tile is cached and reused
    //     WHOLE by the next tile, and small allocs can never carve into it. It
    //     removes fragmentation in the GLOBAL pool and arms the targeted
    //     release_available_cached_blocks reclaim rung (a no-op when unset). This
    //     is the coarse safety net; the real fix is the per-encode ScopedEncodePool
    //     in tiled_vae.cpp, which isolates the tile churn into a private, no-split
    //     pool so it never touches the shared pool at all.
    //   expandable_segments:False — defensive; keep the VMM path permanently OFF.
    //   We deliberately OMIT garbage_collection_threshold: parseArgs resets it to 0
    //     on entry, so this ALSO neutralizes any launch-line GC setting. GC only
    //     arms behind setMemoryFraction() (a silent no-op otherwise — and calling
    //     setMemoryFraction this early aborts with "Allocator not initialized"),
    //     and even armed it can't free the intra-segment-trapped remainder and
    //     risks an inactive-split wedge. Rejected.
    //   TUNABLE FROM THE INI ([defaults] cuda_alloc_conf), because the value
    //   above is not universally right. It was chosen for tiled-VAE churn, where
    //   the allocations are many blocks of ONE size. H3's DiT is the opposite: a
    //   handful of DISTINCT large sizes per block (fc1 ~2.5 GiB, qkv ~1.9 GiB,
    //   rope 635 MiB, hidden 476 MiB), and with splitting disabled above 512 MiB
    //   a freed block of one size cannot serve a request of another -- every
    //   size needs its own segment. Measured on a 241-frame 768x768 clip:
    //   reserved 30528 MiB against live 14011 MiB, driver-free down to 806 MiB,
    //   and a denoise that should take ~50 s taking 99 s in the OOM-retry path.
    //
    //   expandable_segments stays OFF regardless of what the INI says -- see
    //   above; it backs allocations with the CUDA VMM API and corrupts the
    //   pinned-host load path. The setter below is given the INI string as-is,
    //   so that is a rule about what to put in the INI, not one this enforces.
    // The FLEET-SAFE default, applied before the config exists. A burrow that
    // wants something else sets [defaults] cuda_alloc_conf and the re-apply
    // after the INI load overrides this. See config.hpp for why the cap is the
    // default rather than the H3-friendly value.
    if (!std::getenv("PYTORCH_CUDA_ALLOC_CONF")) {
        c10::cuda::CUDACachingAllocator::setAllocatorSettings(
            "max_split_size_mb:512,expandable_segments:False");
    }

    // Materialise ATen's intra-op thread pool NOW, while num_threads is still the full
    // configured value. The pool is created LAZILY on first parallel region and keeps
    // whatever size was current at that moment — so if the first one happened inside a
    // LoRA bake (BakeIntraopGuard forces at::set_num_threads(1) for the bake window),
    // the pool was pinned to a single thread for the rest of the process, silently
    // serialising every later CPU-parallel op. init_num_threads() binds it up front.
    at::init_num_threads();

    spdlog::set_pattern("[%H:%M:%S.%e] [%^%l%$] %v");
    // Default info; bump via FOXBURROW_LOG=debug for connection-level traces.
    if (const char* lvl = std::getenv("FOXBURROW_LOG")) {
        spdlog::set_level(spdlog::level::from_str(lvl));
    }

    // ---- ENV-VAR TUNABLE BAN (owner rule: INI tunes ONLY) ------------------
    // FOXBURROW_LOG above is the single grandfathered exception (a log level,
    // not a tunable). Any other FOXBURROW_* in the environment is someone
    // sneaking a config knob past the INI; this happened once (an fbcache
    // kill-switch) and the owner's response was unambiguous. Die loudly at
    // startup so the sneak is caught in testing, never silently steering prod.
    {
        extern char** environ;
        for (char** e = environ; e && *e; ++e) {
            const std::string_view v(*e);
            if (v.rfind("FOXBURROW_", 0) == 0
                && v.rfind("FOXBURROW_LOG=", 0) != 0) {
                spdlog::critical(
                    "NO. BAD. NO FUCKING ENV VARS. '{}' is not a config "
                    "mechanism — INI tunes ONLY (owner rule). Remove it and "
                    "add a proper key to foxburrow.ini instead.",
                    std::string(v.substr(0, v.find('='))));
                return 1;
            }
        }
    }

    // StageProfile journal (redesign P1): every stage execution persists its
    // measured working set to data/profiles/, which is what the Planner's
    // cost model reads instead of static constants. Relative to the launch
    // directory on purpose — the daemon is always launched from the repo
    // root (restart_burrow.sh cd's there), same convention as models/.
    foxburrow::StageProfiler::instance().set_directory("data/profiles");
    // Host-domain telemetry into the same journal (P1 §5.7): budget,
    // refault and swap pressure as measured inputs, not surprises.
    foxburrow::start_host_monitor();
    // The monitor owns a GLOBAL std::thread that nothing stopped on ANY exit
    // path: destroying it joinable at static destruction is std::terminate, so
    // every normal return from main -- --help, a bad INI, server disabled --
    // ended in the FATAL terminate report (exit code 134). A systemd stop is
    // different: the crash handler records SIGTERM by design and re-raises.
    // RAII covers every return from main.
    struct HostMonitorGuard { ~HostMonitorGuard() { foxburrow::stop_host_monitor(); } } host_monitor_guard;

    // Wire the vmm commit-ladder's idle-wait sleeps into the per-stage
    // vram-wait meter (dead 2026-08-26 → 2026-08-31: 54,017 silent 500 ms
    // sleeps in one maltose boot billed as compute). The hook keeps
    // vmm_space torch-free for the standalone tools.
    fb::set_idle_wait_notify(&foxburrow::add_stage_vram_wait_ms);
    // R1: the ladder's starvation rung evicts residency IMMEDIATELY instead
    // of sleeping for a peer's step boundary. Guarded inside the hook by
    // Gpus::initialised(), so wiring it this early is safe.
    fb::set_reclaim_hook(&foxburrow::vmm_immediate_reclaim);
    // Round-6: the rung terminals sweep vacate fences BEFORE they decide
    // whether an eviction could serve the ask (fence_blocked classification
    // ahead of reclaim_now). Arena-null-safe inside the hook.
    fb::set_fence_sweep_hook(&foxburrow::vmm_fence_sweep);

    // EVENT REAPER (P4, bridge form): a dedicated thread sweeps every carved
    // device's pending-free queue on a short cadence, so bytes freed behind
    // stream events return to the bands CONTINUOUSLY instead of only when an
    // allocation misses (step 0/4) or a pipeline reaches an unload boundary.
    // Non-blocking sweeps only — cudaEventQuery per stream front, never a
    // synchronize — so it can never stall a lane. The measured disease it
    // retires: multi-GiB pending pools sitting "free in every sense except
    // the event has retired" while requests fell through to stock.
    static std::atomic<bool> g_reaper_stop{false};
    std::atomic<bool> allocator_retirement_ready{false};
    // The reaper is the sole task producer. Declare its children first so
    // every early-return path joins the producer before draining children.
    foxburrow::OwnedTasks quiesce_tasks;
    // RAII: main() has many early returns (--help, bad INI, no CUDA...); a
    // joinable std::thread destroyed on any of them is std::terminate.
    struct ReaperGuard {
        std::thread t;
        ~ReaperGuard() { g_reaper_stop.store(true, std::memory_order_relaxed); if (t.joinable()) t.join(); }
    } event_reaper_guard;
    event_reaper_guard.t = std::thread([&quiesce_tasks, &allocator_retirement_ready] {
        unsigned tick = 0;
        std::array<bool, fb::kMaxDevices> quiesce_started{};
        while (!g_reaper_stop.load(std::memory_order_relaxed)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            if (allocator_retirement_ready.load(std::memory_order_acquire))
                foxburrow::CudaGraphSession::settle_retirement();
            const bool ab_tick = (++tick % 240) == 0;   // ~60 s
            // ONCE PER TICK, not once per device: stats() builds a vector
            // covering every ring, so calling it inside the device loop threw
            // away N-1 of every N it constructed.
            const auto ring_stats = ab_tick
                ? foxburrow::PinnedStagingRing::instance().stats()
                : std::vector<foxburrow::PinnedStagingRing::RingStats>{};
            for (int d = 0; d < fb::kMaxDevices; ++d) {
                if (auto* a = fb::FbCudaAllocator::instance().arena(d);
                    a != nullptr && a->carved()) {
                    // SLOT-INVARIANT DETECTOR, on the minute tick (an error
                    // line per 250 ms would be spam; a violation is a
                    // permanent state, not a transient). Duplicate tenant
                    // names and orphaned stage pins are both bug reports —
                    // the pin-by-base + rename-refusal fixes close them at
                    // the source, and this says so if they ever leak. The
                    // reaper thread has no exception handler, so nothing
                    // may escape here.
                    if (ab_tick) {
                        try {
                            (void)a->audit_slot_invariants(
                                [d](const std::string& n) {
                                    return foxburrow::residency_of(d)
                                        .has_live_row(n);
                                });
                        } catch (const std::exception& e) {
                            spdlog::error("[fb-slot] dev={} invariant audit "
                                          "threw: {}", d, e.what());
                        } catch (...) {}
                    }
                    if (ab_tick && !a->abandoned()) {
                        // Outcome metrics, one line per device per minute.
                        // On a carved device ANY stock_falls delta is now a
                        // bug report — the stock fall-through is deleted —
                        // and oom counts genuine budget refusals. The space
                        // ledger terms beside them say why.
                        static std::array<std::uint64_t, fb::kMaxDevices>
                            prev_falls{}, prev_bytes{}, prev_oom{};
                        const auto ss =
                            fb::FbCudaAllocator::instance().stock_stats(d);
                        const auto st = a->space_stats();
                        spdlog::info(
                            "[alloc-outcomes] dev={} stock_falls=+{} "
                            "arena_oom=+{} stock_bytes=+{}MiB "
                            // servable_WS, not servable_now: max_contiguous_bytes()
                            // with no lifetime answers for the WORKSPACE band
                            // (its tile-sizer callers), and this line has no
                            // lifetime to scope it by. Labelling it generically
                            // invited reading it as a card-wide figure on the
                            // one census line an operator watches.
                            "servable_ws={}MiB committed={}MiB (idle {}MiB) "
                            "pool={}MiB squeeze={}MiB (granted {}MiB) "
                            "pending_free={}MiB "
                            // BAND CENSUS. dur/ws/gap are committed(idle) per
                            // band, and they SUM TO committed — the gap is a
                            // real third row, because a frontier contraction
                            // hands granules over still mapped. gap_va is the
                            // unassigned VA either band may still claim.
                            // xband counts CROSSINGS THAT TOOK SOMETHING, not
                            // allocations: harvest_peer_locked_ increments once
                            // per call that returned a granule, and a rung
                            // entry makes up to TWO such calls (a Tier A
                            // crossing and a Tier B crossing are separate
                            // since the card-wide-Tier-A reorder). There is NO
                            // fixed per-allocation ceiling — an earlier
                            // version claimed 4, which was wrong even then:
                            // trim_attempts is shared across both rungs, but
                            // theft refunds hand back up to 4 attempts and a
                            // productive immediate-reclaim resets the count to
                            // 0, so a tight-card alloc can legally re-enter
                            // the rungs many times. Sanity-check xband against
                            // rung= in this same line, never against allocs=.
                            // (trim and yield_to_driver visit both bands by
                            // design and are deliberately not counted at all.)
                            //
                            // "IT MUST BE ~FLAT IN STEADY STATE, AND A CLIMBING
                            // ONE MEANS THE FRONTIER IS MIS-PLACED" IS THE WRONG
                            // READING ON A VIDEO CARD, and acting on it would
                            // send an operator to move a frontier that has
                            // nothing to do with the number.
                            //
                            // MEASURED, glucose (one 5090, 3 lanes, h3 + ltx +
                            // sdxl, 2026-09-02 22:04-22:08), per 60 s interval:
                            //
                            //   xband      106 -> 1549 -> 1550 -> 1583
                            //   frontier   261 ->  611 ->  611 ->  611
                            //   committed 30546 -> 12982 -> 30546 -> 30546 MiB
                            //
                            // It is BURSTY, not flat, and the burst is an
                            // eviction: the interval where committed collapsed
                            // to 12982 MiB is the interval that took 1,443 of
                            // the 1,477 crossings and 350 of the 350 frontier
                            // moves. Between bursts it is genuinely flat (1549
                            // -> 1550 across a whole quiet minute).
                            //
                            // That is the design working, not failing. Physical
                            // is ONE shared ledger while bands partition VA and
                            // granule OWNERSHIP, so when a 12 GiB DiT is evicted
                            // its granules must reach the band that now needs
                            // them, and the escape is the only mechanism that
                            // moves them — the frontier moves for VA pressure,
                            // and workspace has ~60-90 GiB of unassigned gap to
                            // extend into, so it rarely has to ask durable for
                            // VA at all. Nothing live is touched on the way:
                            // Tier A takes granules that back nothing, Tier B
                            // takes vacancies whole.
                            //
                            // So read xband against the EVICTION/SWAP rate. The
                            // real signal is xband climbing on a card that is
                            // NOT swapping models; there the frontier genuinely
                            // is in the wrong place.
                            //
                            // dur_ns = durable-band allocations that got NO ring
                            // entry and NO slot bump — traffic living in the
                            // weights band that is not a weight slot. Same
                            // window, same intervals:
                            //
                            //   dur_ns  23217x3395 -> 27901x28987 ->
                            //           27901x28987 -> 29657x29146 (MiB)
                            //
                            // ONE 60 s INTERVAL PUT 25.5 GiB THROUGH THE DURABLE
                            // BAND that never touched a slot, then two quiet
                            // intervals added 159 MiB between them. That burst
                            // shape and that magnitude are the video sampling
                            // run: fbcache's per-step residual clones (~535 MiB
                            // a step at H3 shapes, rotating depth 3) and h3's
                            // per-job setup scope (rope tables ~1.1 GiB at 44k
                            // tokens). See Arena::durable_unslotted() for why
                            // they carry a Weights tag and why retagging them is
                            // a video-path behaviour change rather than a
                            // rider. This is the measurement that decision was
                            // waiting on.
                            //
                            // A FIRST, COLDER SAMPLE (21:54-21:57, ~180 MiB a
                            // minute at a ~93 KiB average) was committed here
                            // and read as "NOT dominated by the two big
                            // video-path sites". It was a cold-start window
                            // before any h3 sampling run and it undersold the
                            // steady figure by ~50x. Corrected rather than
                            // quietly replaced, because that comment was already
                            // being cited. CUMULATIVE — delta two lines.
                            //
                            "dur={}({})MiB ws={}({})MiB gap={}({})MiB "
                            "gap_va={}MiB frontier={} xband={} "
                            "dur_ns={}x{}MiB "
                            "drv_calls={} allocs={} zero_call={} "
                            "rung={} rings={}x{}MiB",
                            d, ss.falls - prev_falls[d],
                            ss.oom - prev_oom[d],
                            (ss.bytes - prev_bytes[d]) >> 20,
                            a->max_contiguous_bytes() >> 20,
                            st.committed >> 20, st.committed_idle >> 20,
                            st.pool_held >> 20, st.budget_squeeze >> 20,
                            // granted = high water of physical the driver has
                            // served this space. TELEMETRY: it saturates within
                            // the first minute of a boot, so it is NOT a
                            // measure of the permanent deficit — it is here to
                            // show when a card genuinely cannot be filled.
                            st.phys_granted_hw >> 20,
                            a->pending_free_bytes() >> 20,
                            st.committed_durable >> 20, st.idle_durable >> 20,
                            st.committed_workspace >> 20,
                            st.idle_workspace >> 20,
                            st.committed_gap >> 20, st.idle_gap >> 20,
                            st.va_unassigned >> 20,
                            st.frontier_moves, st.cross_band_takes,
                            a->durable_unslotted().first,
                            a->durable_unslotted().second >> 20,
                            // CUMULATIVE, like drv_calls — delta two lines to
                            // get rates. zero_call/allocs is the reuse hit
                            // rate; rung/interval is the self-trim churn the
                            // reuse path exists to remove.
                            st.driver_va_calls, st.allocs, st.allocs_zero_call,
                            st.rung_entries,
                            a->ring_summary().first,
                            a->ring_summary().second >> 20);
                        prev_falls[d] = ss.falls;
                        prev_bytes[d] = ss.bytes;
                        prev_oom[d]   = ss.oom;

                        // H2D ROUTE CENSUS, one line per device per minute.
                        //
                        // Every engine's host->device traffic passes through
                        // PinnedStagingRing::copy_h2d, streaming block
                        // prefetch included, so this is the only place that
                        // sees ALL of it -- including components that emit no
                        // load line of their own. `pageable` is the number
                        // that matters: it is bytes that did NOT come out of
                        // a page-locked host master, and each one costs a
                        // full extra host pass plus roughly two thirds of the
                        // link. In steady state it should be flat at zero.
                        static std::array<std::uint64_t, fb::kMaxDevices>
                            prev_dir{}, prev_pag{};
                        for (const auto& rs : ring_stats) {
                            if (rs.device != static_cast<int>(d)) continue;
                            const std::uint64_t dd = rs.bytes_direct - prev_dir[d];
                            const std::uint64_t pp = rs.bytes_pageable - prev_pag[d];
                            if (dd || pp) {
                                spdlog::info(
                                    "[h2d] dev={} pinned=+{}MiB in {} xfer(s) | "
                                    "PAGEABLE=+{}MiB in {} xfer(s) | lifetime "
                                    "{}MiB pinned / {}MiB pageable ({:.1f}% pinned)",
                                    d, dd >> 20, rs.direct_xfers, pp >> 20,
                                    rs.pageable_xfers,
                                    rs.bytes_direct >> 20, rs.bytes_pageable >> 20,
                                    100.0 * static_cast<double>(rs.bytes_direct) /
                                        std::max<double>(
                                            1.0, static_cast<double>(rs.bytes_direct +
                                                                     rs.bytes_pageable)));
                            }
                            prev_dir[d] = rs.bytes_direct;
                            prev_pag[d] = rs.bytes_pageable;
                        }
                    }
                    // D51 wire: quarantined deferred frees (D52) are the one
                    // unambiguous device-is-dying signal — a deferred-free
                    // event on this context errored, so bytes are already
                    // being withheld from reuse. Announce the death through
                    // the existing offline authority so clients stop being
                    // routed at a poisoned card. Guarded on power so the
                    // 250 ms cadence cannot spam error_count with cascades.
                    if (a->poisoned_bytes() > 0) {
                        auto& card = foxburrow::Gpus::instance().card(d);
                        if (card.power_status() == foxburrow::Gpu::Power::Online) {
                            // Tell the shared-module guard FIRST: its event
                            // quarantine is keyed on this flag, this reaper
                            // is the observer that measurably sees a death
                            // before any fence does (49 ms on glucose
                            // 09-03), and no fence may ever run on this
                            // card again to latch it itself. The events at
                            // risk are slots that expired BEFORE the death
                            // (shed/evicted components) and get destroyed
                            // by the guard's sweep from any thread. Note
                            // the fb_simulate_poison_device test hook now
                            // also quarantines that card's events for the
                            // process life — expected in a test config.
                            foxburrow::poison_device(d);
                            card.go_offline(
                                "poisoned context: deferred-free event errored, " +
                                    std::to_string(a->poisoned_bytes() >> 20) +
                                    " MiB quarantined (D52)",
                                /*announce=*/true);
                        }
                        if (!quiesce_started[d]) {
                            // QUIESCE THEN TEARDOWN (design steps 2 + 4-6,
                            // docs/redesign/ABANDON_DEVICE_QUIESCE.md).
                            // Owned background work keeps the reaper sweeping
                            // healthy devices. Offline already stops new
                            // placements; this waits for every lane of the
                            // dying card to reach a stage boundary — bounded,
                            // because a wedged kernel on a poisoned context
                            // never returns — then abandons the carve.
                            // A failed spawn leaves this latch unset so the
                            // next sweep retries with the card still offline.
                            try {
                                quiesce_tasks.start([d] { quiesce_device(d); });
                                quiesce_started[d] = true;
                            } catch (const std::exception& e) {
                                spdlog::error("[fb-alloc] dev={} could not start quiesce task; retrying next sweep: {}", d, e.what());
                            }
                        }
                    }
                }
            }
        }
    });

    // ---- SIGPIPE: ignore, process-wide -----------------------------------
    // A network daemon must NEVER take the default SIGPIPE action, which is to
    // terminate — with no core, no message, and no handler invoked. Ignoring it
    // turns a write to a closed peer into a plain EPIPE return that the caller
    // (Beast/Asio, spdlog, whatever) already knows how to handle.
    //
    // This is not theoretical. Maltose died silently at 2026-07-19 23:45:37
    // mid-generation: no core, no terminate message, no shutdown line, nothing in
    // the kernel log. It was launched as `foxburrowd | tee foxburrowd.log` from a
    // tmux pane, and when the tee went away the next stdout write killed the
    // daemon outright. Every log line the process writes was a loaded gun.
    //
    // The socket path is the same bug and matters more: the bot's WS session, an
    // HTTP client that hangs up mid-response, a /status subscriber that
    // disconnects while we push a frame — any of those can raise SIGPIPE on
    // write. That would look exactly like this: an instant, silent, coreless
    // death with a log that simply stops.
    //
    // Installed FIRST, before any socket or logging exists, so there is no window.
    std::signal(SIGPIPE, SIG_IGN);

    // ---- Terminate diagnostics -------------------------------------------
    // Prod has SIGABRT'd repeatedly (2026-05-26, 05-30, 06-29 x2, 07-19) leaving
    // nothing to work with: nine bare "terminate called recursively" lines, no
    // "terminate called after throwing an instance of X", and a truncated core
    // with a corrupted shared-library list that gdb cannot walk. That is the
    // signature of a THROW OUT OF A DESTRUCTOR (or any noexcept violation): the
    // exception never becomes active, so libstdc++ has no type to print, and when
    // it happens mid-unwind on several runner threads at once every one of them
    // re-enters the handler.
    //
    // This makes the next occurrence self-diagnosing: name the active exception if
    // there is one, say so explicitly if there ISN'T (which itself identifies the
    // destructor/noexcept class), and dump a backtrace. Re-entrancy is latched so
    // this handler can never be the thing that recurses.
    std::set_terminate([] {
        static std::atomic<bool> in_handler{false};
        if (in_handler.exchange(true)) {
            // A SECOND thread reached terminate while the first is still writing
            // its report. It must NOT _exit here: that kills the process out from
            // under the reporter mid-sentence. That is not hypothetical — a real
            // production crash printed exactly
            //     FATAL terminate: active exception type: c10::Error
            // and nothing more. No what(), no backtrace, no in-flight dump: the
            // race truncated the report between the first line and the second,
            // discarding the only two fields that identify the bug.
            //
            // So park instead. The first thread ends with _exit(134), which tears
            // down every thread including this one, so this loop is bounded by
            // the reporter finishing. The timeout is a backstop in case the
            // reporter itself wedges (e.g. a backtrace over a corrupt stack) —
            // dying late is better than hanging forever, but only after giving
            // the report a real chance to land.
            for (int i = 0; i < 10000; ++i) ::usleep(1000);   // ≤10 s
            _exit(134);
        }

        // EVERY line goes through crash::raw so it lands in the crash LOG FILE as
        // well as stderr. This handler used to fprintf straight to stderr, and on
        // a box where the daemon runs inside tmux that is a volatile buffer: a
        // real overnight c10::Error was lost because the pane had scrolled past
        // it by morning, leaving only the crash file — which at the time received
        // the in-flight dump and nothing else. The exception type, what() and
        // backtrace are precisely the parts worth keeping, so they are precisely
        // the parts that must not go only to a terminal.
        char buf[1024];
        auto say = [&](const char* s) { foxburrow::crash::raw(STDERR_FILENO, s); };

        say("\n================ FATAL: foxburrowd terminate ================\n");
        if (const std::type_info* t = abi::__cxa_current_exception_type()) {
            int st = 0;
            char* dem = abi::__cxa_demangle(t->name(), nullptr, nullptr, &st);
            std::snprintf(buf, sizeof buf, "active exception type: %s\n",
                          (st == 0 && dem) ? dem : t->name());
            say(buf);
            std::free(dem);
            try {
                if (auto ep = std::current_exception()) std::rethrow_exception(ep);
            } catch (const std::exception& e) {
                // what() on a c10::Error carries the file:line and the whole
                // torch-side stack — the single most useful string in the dump.
                std::snprintf(buf, sizeof buf, "what(): %s\n", e.what());
                say(buf);
            } catch (...) {
                say("non-std exception\n");
            }
        } else {
            say("NO active exception — this is a throw out of a destructor or a "
                "noexcept violation, not an uncaught throw.\n");
        }

        std::fflush(stderr);
        foxburrow::crash::dump(STDERR_FILENO);   // which GPU was doing what

        void* frames[64];
        const int n = ::backtrace(frames, 64);
        std::snprintf(buf, sizeof buf, "--- backtrace (%d frames) ---\n", n);
        say(buf);
        std::fflush(stderr);
        // backtrace_symbols_fd writes to ONE fd, so emit it to the crash file too.
        ::backtrace_symbols_fd(frames, n, STDERR_FILENO);
        if (const int cf = foxburrow::crash::crash_fd().load(std::memory_order_acquire);
            cf >= 0)
            ::backtrace_symbols_fd(frames, n, cf);
        say("============================================================\n");
        std::fflush(stderr);
        _exit(134);
    });

    // Second net: SIGSEGV / SIGBUS / SIGILL / SIGFPE / SIGABRT never reach the
    // terminate handler above, so they get their own — on an alternate stack so a
    // stack-overflow segfault can still report itself. Both nets print the same
    // per-GPU in-flight snapshot.
    // Post-mortems go to a real file as well as stderr. The daemon is usually run
    // as `foxburrowd | tee foxburrowd.log`, which captures STDOUT only — so a
    // report written to stderr ends up on a tmux pane nobody is reading and is
    // lost the moment it scrolls. This file is append-only and survives however
    // the process was launched.
    foxburrow::crash::open_crash_log("foxburrowd.crash.log");
    foxburrow::crash::install_fatal_signal_handlers();

    // cuDNN tuning. By default cuDNN's benchmark mode tries every algorithm
    // for each unique conv shape and picks the fastest — but "fastest" can
    // require multi-GB workspace scratch that doesn't show up in our memory
    // accounting. At hires resolutions with full residency (UNet + CLIPs +
    // VAE + upscaler), this causes OOM on the conv even when the *output*
    // tensor is small. Disabling benchmark forces cuDNN's heuristic
    // algorithm choice, which picks lower-workspace tactics. The perf cost
    // is small (a few % on conv-heavy stages) and the predictability is
    // worth it for production stability.
    at::globalContext().setBenchmarkCuDNN(false);

    // FP32 ACCUMULATION IN THE SDPA MATH FALLBACK.
    //
    // This is where the fp8 multilane NaN is born, and the trace named it:
    // execution #309 of 630, 'output_blocks.0.1...attn1.to_out.0', input
    // ALREADY NaN. to_out's input is the attention output, and to_q/to_k/to_v
    // (executions #306-308) go through the same flagged path and were NOT
    // flagged -- so q, k and v were finite and scaled_dot_product_attention
    // turned them into NaN.
    //
    // SDPA picks a backend by shape and available memory: flash first, then
    // mem-efficient, then MATH. The first two accumulate in fp32 internally.
    // The math fallback does not, unless told: with reduced-precision reduction
    // enabled (the libtorch default) it runs the softmax accumulation in fp16,
    // whose range ends at 65504, and a large enough logit row overflows and
    // becomes NaN.
    //
    // That explains every property this bug has that nothing else did. It needs
    // MULTILANE because co-tenancy changes free VRAM, which changes which
    // backend SDPA selects; it RECOVERS ON RETRY because the retry may select a
    // different one; it is born in ATTENTION-BEARING BLOCKS ONLY because that is
    // where SDPA runs; and it needs FP8 because the promoted q/k/v GEMMs shift
    // the logit magnitudes enough to reach the cliff.
    //
    // Costs nothing when flash or mem-efficient is chosen, since this only
    // affects the math path. Not a dtype change: everything still computes in
    // fp16, the softmax accumulator does not.
    at::globalContext().setAllowFP16BF16ReductionMathSDP(false);

    std::string config_path = "./foxburrow.ini";
    bool config_required = false;   // set true via --config <path>

    std::vector<std::string> models_dirs;
    std::vector<std::string> loras_dirs;
    std::vector<std::string> zimage_dirs;
    std::vector<std::string> flux2_dirs;
    std::vector<std::string> anima_dirs;
    std::vector<std::string> ltx_dirs;
    std::vector<std::string> h3_dirs;
    std::string t5_tokenizer_dir;
    std::vector<std::string> upscalers_dirs;
    std::vector<std::string> taggers_dirs;
    std::vector<std::string> bgremovers_dirs;
    std::string vlm_dir;
    int port = 15888;
    int io_threads = 4;
    int hasher_threads = 4;
    // Which of the three the operator actually typed. Needed because the INI is
    // loaded AFTER argv is parsed and used to fill in what the CLI did not set —
    // without these flags the INI silently overwrote an explicit --port, making
    // the documented "CLI flags override the INI" contract false for exactly the
    // three settings that appear in both places.
    bool port_from_cli = false, io_threads_from_cli = false,
         hasher_threads_from_cli = false;
    // Same contract for the batch knobs. They used to be assigned to
    // Dispatcher::Config::batch_*, which NOTHING read — so `--batch-max 4` was
    // accepted, logged and silently ignored. They now override the DEFAULTS the
    // fusion coalescer actually resolves through.
    bool batch_window_ms_from_cli = false, batch_max_from_cli = false;
    std::string vaes_dir;
    std::string vae_sdxl_default;
    std::string vae_sd15_default;
    std::string vae_zimage_default;
    std::string vae_standalone_dtype = "bf16";
    std::string vae_embedded_dtype   = "bf16";
    int batch_window_ms = 0;   // 0 = no batching
    int batch_max = 1;
    std::string devices_str;
    std::string assets_dir = "/home/makefoxbot/foxburrow-cpp/assets/tokenizer";
    std::string qwen3_tokenizer_dir = "/home/makefoxbot/foxburrow-cpp/assets/qwen3_tokenizer";

    // A usage error RETURNS from main, never std::exit (round-6 audit): the
    // host monitor and the event reaper are already running by here and are
    // joined by RAII guards in this scope; std::exit skips them, static
    // destruction then destroys a joinable std::thread -> terminate -> the
    // FATAL report and exit 134 for a typo on the command line.
    struct UsageError {};
    try {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* opt) {
            if (i + 1 >= argc) { spdlog::error("{} needs an arg", opt); usage(); throw UsageError{}; }
            return std::string(argv[++i]);
        };
        auto need_int = [&](const char* opt) -> int {   // audit: bare std::stoi threw out of main → terminate
            const std::string v = need(opt);
            try { return std::stoi(v); }
            catch (const std::exception&) {
                spdlog::error("{} expects an integer, got '{}'", opt, v); usage(); throw UsageError{};
            }
        };
        if      (a == "--config")          { config_path = need("--config"); config_required = true; }
        else if (a == "--models-dir")      models_dirs.push_back(need("--models-dir"));
        else if (a == "--loras-dir")       loras_dirs.push_back(need("--loras-dir"));
        else if (a == "--port")            { port = need_int("--port"); port_from_cli = true; }
        else if (a == "--devices")         devices_str = need("--devices");
        else if (a == "--io-threads")      { io_threads = need_int("--io-threads"); io_threads_from_cli = true; }
        else if (a == "--hasher-threads")  { hasher_threads = need_int("--hasher-threads"); hasher_threads_from_cli = true; }
        else if (a == "--assets")          assets_dir = need("--assets");
        else if (a == "--zimage-dir")      zimage_dirs.push_back(need("--zimage-dir"));
        else if (a == "--flux2-dir")       flux2_dirs.push_back(need("--flux2-dir"));
        else if (a == "--anima-dir")       anima_dirs.push_back(need("--anima-dir"));
        else if (a == "--ltx-dir")         ltx_dirs.push_back(need("--ltx-dir"));
        else if (a == "--h3-dir")          h3_dirs.push_back(need("--h3-dir"));
        else if (a == "--upscalers-dir")   upscalers_dirs.push_back(need("--upscalers-dir"));
        else if (a == "--taggers-dir")     taggers_dirs.push_back(need("--taggers-dir"));
        else if (a == "--bgremovers-dir")  bgremovers_dirs.push_back(need("--bgremovers-dir"));
        else if (a == "--vlm-dir")         vlm_dir = need("--vlm-dir");
        else if (a == "--qwen3-tokenizer") qwen3_tokenizer_dir = need("--qwen3-tokenizer");
        else if (a == "--batch-window-ms") { batch_window_ms = need_int("--batch-window-ms"); batch_window_ms_from_cli = true; }
        else if (a == "--batch-max")       { batch_max = need_int("--batch-max"); batch_max_from_cli = true; }
        else if (a == "-h" || a == "--help") { usage(); return 0; }
        else { spdlog::error("unknown arg: {}", a); usage(); return 2; }
    }
    } catch (const UsageError&) {
        return 2;
    }

    // ----------------------------------------------------------------------
    // Load INI config (foxburrow.ini). CLI flags above can override.
    // ----------------------------------------------------------------------
    foxburrow::Config ini;
    bool have_ini = std::filesystem::exists(config_path);
    if (config_required && !have_ini) {
        spdlog::error("--config '{}': file not found", config_path);
        return 2;
    }
    // INSTALL THE ARENA — ON BOTH PATHS.
    //
    // This used to live inside `if (have_ini)`, which meant a config-less start
    // (`--devices` with no INI, a supported mode warned about immediately below)
    // never called install() at all. g_mode then stayed at its initial
    // AllocatorMode::Off for the life of the process: no arena, every card's
    // available_bytes() answering SIZE_MAX, and the admission gate admitting
    // without bound -- the exact failure the `off` refusal inside exists to
    // prevent, reached without anyone writing `off` anywhere. The refusal
    // closed the door for operators who ask for the broken mode and left it
    // open for operators who never mention it.
    //
    // Returns 0 to continue, or a process exit code.
    const auto install_allocator = [&]() -> int {
        const std::string& m = ini.defaults.fb_allocator;
        if (m == "off") {
            // OFF CANNOT WORK ANY MORE, so say so instead of limping.
            //
            // Gpu::available_bytes() answers SIZE_MAX when a card has no
            // arena -- a deliberate "unknown, do not gate" sentinel that is
            // correct for one transient card and catastrophic as a steady
            // state. With the allocator off EVERY card answers it, so the
            // admission gate believes each one has unlimited room and admits
            // without bound. Measured on glucose: `available=17592186044416
            // MiB` in the ensure_vram line (that is SIZE_MAX bytes rendered
            // as MiB) and then every SDXL job failing at device_free=60 MiB.
            //
            // The planner, the residency ledger and the working-set gate all
            // read the arena now; `off` predates all three. Refusing is the
            // honest answer -- a mode that cannot succeed must not start
            // quietly and fail as an OOM storm an hour later. Use `shadow`
            // for the "stock does the allocating" comparison; it installs
            // the arena for accounting and forwards every allocation.
            spdlog::error("[defaults] fb_allocator = 'off' is no longer a "
                          "supportable mode: the admission gate, planner and "
                          "residency ledger all read the arena, and without "
                          "one every card reports unlimited free VRAM and the "
                          "burrow over-commits until it OOMs. Use 'shadow' "
                          "(stock allocates, arena accounts) or 'own'.");
            return 2;
        } else if (m == "shadow") {
            fb::FbCudaAllocator::install(fb::AllocatorMode::Shadow);
        } else if (m == "own") {
            fb::FbCudaAllocator::install(fb::AllocatorMode::Own);
        } else {
            spdlog::error("[defaults] fb_allocator = '{}' is not a known mode "
                          "(off | shadow | own) — refusing to start rather than "
                          "silently running a different allocator than asked", m);
            return 2;
        }
        allocator_retirement_ready.store(true, std::memory_order_release);
        return 0;
    };

    if (!have_ini) {
        // The [server] enabled master switch — the deliberate "I have reviewed
        // this file" gate, which defaults to FALSE — is only consulted when a
        // config actually exists. Started without --config from the wrong
        // directory, the daemon therefore skips it entirely and comes up on
        // built-in defaults: default dirs, no api_token. Say so, loudly and with
        // the path that was tried, rather than letting a mistyped cwd look
        // identical to a working start. (Running config-less remains supported —
        // `--devices` with no INI is a real mode — so this warns rather than
        // refuses; the UNAUTHENTICATED warning below covers the auth half.)
        spdlog::warn("no config at '{}' — starting on BUILT-IN DEFAULTS. The "
                     "[server] enabled review gate is not consulted when there is "
                     "no file to review. Pass --config <path> to load one.",
                     config_path);
        // Built-in defaults include the allocator mode. Without this call the
        // config-less path ran with no arena at all; see install_allocator.
        if (const int rc = install_allocator(); rc != 0) return rc;
    }
    if (have_ini) {
        spdlog::info("loading config from {}", config_path);
        try {
            ini = foxburrow::load_config_from_ini(config_path);
        } catch (const std::exception& e) {
            spdlog::error("config: {}", e.what());
            return 2;
        }
        // Re-apply the caching-allocator settings now that the INI has been
        // read. The early call above runs before the config exists, so it can
        // only use the built-in default; this second call is what makes the
        // setting operator-changeable without a rebuild. Safe to call twice --
        // setAllocatorSettings re-parses and overwrites live with no once-guard
        // (see the note at the first call), and this still precedes every model
        // load and CUDA tensor allocation.
        //
        // Skipped when PYTORCH_CUDA_ALLOC_CONF is set, same as the early call:
        // an operator who set the env var meant it to win.
        if (!std::getenv("PYTORCH_CUDA_ALLOC_CONF")
            && !ini.defaults.cuda_alloc_conf.empty()) {
            // HARD GUARD (D58): the two settings documented above as
            // corruption-on-this-workload are refused no matter what the INI
            // says. expandable_segments backs allocations with the VMM API
            // (the cross-GPU black-image class, :114-121) and cudaMallocAsync
            // bypasses the interposer entirely. Refusing beats warning: an
            // operator can plausibly copy a PyTorch forum suggestion into the
            // INI without knowing this codebase's history with it.
            const std::string& conf = ini.defaults.cuda_alloc_conf;
            if (conf.find("expandable_segments:True") != std::string::npos ||
                conf.find("cudaMallocAsync") != std::string::npos) {
                spdlog::error("[alloc] REFUSING [defaults] cuda_alloc_conf='{}': "
                              "expandable_segments:True and backend:cudaMallocAsync "
                              "are forbidden on this workload (documented corruption; "
                              "see src/main.cpp:114-121). Keeping the built-in "
                              "defaults instead.", conf);
            } else {
                c10::cuda::CUDACachingAllocator::setAllocatorSettings(conf);
                spdlog::info("[alloc] CUDA caching allocator (from INI): {}", conf);
            }
        }
        // Install foxburrow's own CUDAAllocator, if enabled. This MUST happen
        // before the first device allocation of any kind -- the prewarm below
        // is the first, so this is the last safe moment. A mid-run swap would
        // strand every allocation stock already handed out: torch freezes the
        // deleter into each DataPtr as a bare function pointer and never
        // re-resolves it, so a pointer minted by stock must keep being freed by
        // stock. Installing here means the fallback we capture is stock itself,
        // and both paths stay coherent for the whole process lifetime.
        if (const int rc = install_allocator(); rc != 0) return rc;

        if (!ini.server.enabled) {
            spdlog::error("{}: [server] enabled=false — refusing to start. Set "
                          "`enabled = true` once you've reviewed the file.", config_path);
            return 2;
        }
        // Apply INI server settings — but ONLY where the CLI did not already
        // set them. These three assignments used to be unconditional, directly
        // contradicting the comment above and the usage text: `--port 9999`
        // alongside any INI listened on the INI's port instead.
        if (!port_from_cli)           port           = ini.server.port;
        if (!io_threads_from_cli)     io_threads     = ini.server.io_threads;
        if (!hasher_threads_from_cli) hasher_threads = ini.server.hasher_threads;
        // Populate the process-global runtime tuning from the INI (the single home for what used
        // to be env vars: Anima Sage/fp8/CFG-interval/FBCache knobs + the prefetch/test overrides).
        {
            auto& rt = foxburrow::runtime_tuning();
            rt.anima.sage_enabled           = ini.anima.sage;
            rt.anima.fp8_enabled            = ini.anima.fp8;
            rt.anima.fp8_per_channel        = ini.anima.fp8_per_channel;
            rt.anima.fp8_protect_ffn_down   = ini.anima.fp8_protect_ffn_down;
            rt.anima.fp8_act_headroom       = static_cast<float>(ini.anima.fp8_act_headroom);
            rt.anima.fp8_dynamic_act        = ini.anima.fp8_dynamic_act;
            rt.anima.fp8_calib_forwards     = ini.anima.fp8_calib_forwards;
            rt.sdxl.fp8_enabled             = ini.sdxl.fp8;
            rt.sdxl.fp8_per_channel         = ini.sdxl.fp8_per_channel;
            rt.sdxl.fp8_protect_ffn_down    = ini.sdxl.fp8_protect_ffn_down;
            rt.sdxl.fp8_act_headroom        = static_cast<float>(ini.sdxl.fp8_act_headroom);
            rt.sdxl.fp8_dynamic_act         = ini.sdxl.fp8_dynamic_act;
            rt.sdxl.fp8_calib_forwards      = ini.sdxl.fp8_calib_forwards;
            rt.safetensors_read_threads     = ini.defaults.safetensors_read_threads;
            rt.safetensors_read_chunk_mib   = ini.defaults.safetensors_read_chunk_mib;
            rt.checkpoints_dir              = ini.dirs.checkpoints.string();
            // Where persisted fp8 calibration lives. Default is a `cache` sibling of the
            // checkpoints directory, so a burrow that never sets [dirs] cache still gets
            // persistence rather than silently recalibrating forever.
            {
                std::filesystem::path cdir = ini.dirs.cache;
                if (cdir.empty() && !ini.dirs.checkpoints.empty())
                    cdir = ini.dirs.checkpoints.parent_path() / "cache";
                if (!cdir.empty()) {
                    std::error_code _ec;
                    std::filesystem::create_directories(cdir, _ec);
                    foxburrow::fp8::set_calib_cache_dir(cdir);
                    spdlog::info("[fp8] calibration cache: {}", cdir.string());
                    // The promoted WEIGHTS, beside the activation scales they
                    // were calibrated with. Same directory for the same reason:
                    // both are things measured once from a checkpoint's content
                    // that should not be recomputed on every restart.
                    foxburrow::fp8w::set_weight_cache_dir(cdir);
                    // OFF unless this burrow asked for it -- one entry is the
                    // whole fp8 UNet (~3.2 GiB) and there is one per checkpoint,
                    // so the size of this cache is a per-host decision about
                    // spare disk. See [caches] fp8_disk_cache_gib.
                    {
                        const int g = ini.caches.fp8_disk_cache_gib;
                        const bool on = g >= 0;
                        const std::size_t cap =
                            (g > 0) ? static_cast<std::size_t>(g) << 30 : 0;
                        foxburrow::fp8w::configure(on, cap);
                        const auto [used, n] = foxburrow::fp8w::weight_cache_usage();
                        if (!on) {
                            spdlog::info("[fp8] weight cache: DISABLED "
                                         "([caches] fp8_disk_cache_gib unset)");
                        } else {
                            spdlog::info("[fp8] weight cache: {} — {}, holding {} "
                                         "entr{} / {} MiB",
                                         cdir.string(),
                                         cap ? fmt::format("cap {} GiB", g)
                                             : std::string("NO LIMIT"),
                                         n, n == 1 ? "y" : "ies", used >> 20);
                        }
                    }
                    // (The band-hint directory registration that lived here is
                    // deleted with the persisted-hint machinery, WORKING_PLAN
                    // 2.11.c. Old hint files in this cache dir are simply
                    // never read again; they stay on disk untouched until the
                    // fleet-wide success cleanup.)
                }
                // EVERY CHECKPOINT HEADER, RESIDENT FOR THE PROCESS (owner,
                // 2026-08-20). A header answers every sizing question the
                // daemon has — component footprints, what a model switch costs
                // — and measures 22.1 MB across the 53 checkpoints here, mean
                // 407 KB, with NO file descriptors retained (open_header closes
                // before returning). Held outside the model pool deliberately:
                // an LRU that evicts a header evicts it exactly when something
                // is trying to decide whether the weights fit.
                //
                // LoRAs are EXCLUDED — ~60k of them on the big burrows, each
                // tiny and rarely re-asked, so the arithmetic that justifies
                // checkpoints inverts. Register the exclusion BEFORE warming so
                // nothing can slip in.
                foxburrow::header_cache_exclude(ini.dirs.loras);
                foxburrow::warm_header_cache(ini.dirs.checkpoints);
                foxburrow::warm_header_cache(ini.dirs.vaes);
            }
            rt.anima.cfg_interval_enabled   = ini.anima.cfg_interval;
            rt.anima.fbcache_enabled        = ini.anima.fbcache;
            rt.anima.fbcache_threshold      = static_cast<float>(ini.anima.fbcache_threshold);
            rt.anima.fbcache_warmup         = ini.anima.fbcache_warmup;
            rt.anima.fbcache_max_consec_skips = ini.anima.fbcache_max_consec_skips;
            rt.anima.fbcache_taylor_order   = ini.anima.fbcache_taylor_order;
            rt.prefetch_depth_override      = ini.defaults.prefetch_depth_override;
            rt.block_probe                  = ini.defaults.block_probe;
            rt.arena_verify                 = ini.defaults.arena_verify;
            // video_mode_dwell_ms / video_oom_reclaim_ms retired (card-state machine).
            rt.video_model_sticky_jobs      = ini.defaults.video_model_sticky_jobs;
            rt.video_model_sticky_ms        = ini.defaults.video_model_sticky_ms;
            rt.test_fault_inject            = ini.defaults.test_fault_inject;
            rt.nvenc_max_sessions           = ini.defaults.nvenc_max_sessions;
            rt.thermal_trace_path           = ini.defaults.thermal_trace;
            rt.always_stream                = ini.defaults.always_stream;
            rt.h3_text_encoder              = ini.minimax_h3.text_encoder;
            rt.h3_dit                       = ini.minimax_h3.dit;
            rt.h3_sage                      = ini.minimax_h3.sage;
            rt.h3_sage3                     = ini.minimax_h3.sage3;
            rt.h3_vdn                       = ini.minimax_h3.vdn;
            rt.h3_vdn_dir                   = ini.minimax_h3.vdn_dir;
            rt.h3_vdn_fp8_out               = ini.minimax_h3.vdn_fp8_out;
            rt.h3_vdn_split_window          = ini.minimax_h3.vdn_split_window;
            rt.h3_vdn_fused_window          = ini.minimax_h3.vdn_fused_window;
            rt.h3_vdn_min_frames            = ini.minimax_h3.vdn_min_frames;
            rt.ltx_sage                     = ini.ltx.sage;
            rt.ltx_eta                      = ini.ltx.eta;
            rt.ltx_audio                    = ini.ltx.audio;
            rt.ltx_fbcache                  = ini.ltx.fbcache;
            rt.ltx_fbcache_threshold        = ini.ltx.fbcache_threshold;
            rt.ltx_fbcache_warmup           = ini.ltx.fbcache_warmup;
            rt.ltx_fbcache_max_consec_skips = ini.ltx.fbcache_max_consec_skips;
            rt.ltx_fbcache_taylor_order     = ini.ltx.fbcache_taylor_order;
            rt.ltx_sched_base_shift         = ini.ltx.sched_base_shift;
            rt.ltx_sched_max_shift          = ini.ltx.sched_max_shift;
            rt.ltx_sched_terminal           = ini.ltx.sched_terminal;
            rt.ltx_sched_stretch            = ini.ltx.sched_stretch;
            rt.h3_text_cache_entries        = ini.minimax_h3.text_cache_entries;
            rt.h3_stream_text_encoder       = ini.minimax_h3.stream_text_encoder;
            rt.h3_text_prefetch_depth       = ini.minimax_h3.text_prefetch_depth;
            rt.h3_attn_profile              = ini.minimax_h3.attn_profile;
            rt.h3_attn_profile_block        = ini.minimax_h3.attn_profile_block;
            rt.h3_attn_window               = ini.minimax_h3.attn_window;
            rt.h3_fbcache                   = ini.minimax_h3.fbcache;
            rt.h3_fbcache_threshold         = ini.minimax_h3.fbcache_threshold;
            rt.h3_fbcache_warmup            = ini.minimax_h3.fbcache_warmup;
            rt.h3_fbcache_max_consec_skips  = ini.minimax_h3.fbcache_max_consec_skips;
            rt.h3_fbcache_taylor_order      = ini.minimax_h3.fbcache_taylor_order;
            spdlog::info("[anima] sage={} fp8={} cfg_interval={} fbcache={} (thr={:.3f} warmup={} "
                         "maxskip={} taylor={})",
                         rt.anima.sage_enabled, rt.anima.fp8_enabled, rt.anima.cfg_interval_enabled,
                         rt.anima.fbcache_enabled, rt.anima.fbcache_threshold, rt.anima.fbcache_warmup,
                         rt.anima.fbcache_max_consec_skips, rt.anima.fbcache_taylor_order);
        }
        // Dirs from INI.
        if (!ini.dirs.checkpoints.empty()) models_dirs.push_back(ini.dirs.checkpoints.string());
        if (!ini.dirs.loras.empty())       loras_dirs.push_back(ini.dirs.loras.string());
        if (!ini.dirs.zimage.empty())      zimage_dirs.push_back(ini.dirs.zimage.string());
        if (!ini.dirs.flux2.empty())       flux2_dirs.push_back(ini.dirs.flux2.string());
        if (!ini.dirs.anima.empty())       anima_dirs.push_back(ini.dirs.anima.string());
        if (!ini.dirs.ltx.empty())       { ltx_dirs.push_back(ini.dirs.ltx.string());
                                           foxburrow::set_ltx_dir(ini.dirs.ltx); }
        foxburrow::ltx_set_cuda_graph(ini.ltx.cuda_graph);
        if (!ini.dirs.h3.empty())        { h3_dirs.push_back(ini.dirs.h3.string());
                                           foxburrow::set_h3_dir(ini.dirs.h3); }
        if (!ini.dirs.upscalers.empty())   upscalers_dirs.push_back(ini.dirs.upscalers.string());
        if (!ini.dirs.taggers.empty())     taggers_dirs.push_back(ini.dirs.taggers.string());
        if (!ini.dirs.bgremovers.empty())  bgremovers_dirs.push_back(ini.dirs.bgremovers.string());
        if (!ini.dirs.vlm.empty())         vlm_dir = ini.dirs.vlm.string();
        if (!ini.dirs.vaes.empty())        vaes_dir = ini.dirs.vaes.string();
        if (!ini.tokenizers.clip.empty())  assets_dir = ini.tokenizers.clip.string();
        if (!ini.tokenizers.qwen3.empty()) qwen3_tokenizer_dir = ini.tokenizers.qwen3.string();
        if (!ini.tokenizers.t5.empty())    t5_tokenizer_dir    = ini.tokenizers.t5.string();
        vae_sdxl_default   = ini.vae.sdxl;
        vae_sd15_default   = ini.vae.sd15;
        vae_zimage_default = ini.vae.zimage;
        vae_standalone_dtype = ini.vae.standalone_dtype;
        vae_embedded_dtype   = ini.vae.embedded_dtype;

        // Configure the global model-disk-loader concurrency gate before
        // any caches are touched. Caps how many DIFFERENT-key cold reads
        // can stream from disk at once (default 3); same-key dedup is
        // handled separately by each cache's single-flight latch.
        foxburrow::model_loader_gate().set_permits(ini.caches.max_parallel_loads);
        spdlog::info("model loader gate: max {} concurrent disk loads",
                     foxburrow::model_loader_gate().permits());

        // Phase-2 (parallel dtype convert) worker count for SDXL loads.
        foxburrow::set_materialise_threads(ini.caches.materialise_threads);
        const int eff = foxburrow::materialise_threads();
        if (eff > 0) {
            spdlog::info("sdxl loader: materialise phase using {} worker threads", eff);
        } else {
            spdlog::info("sdxl loader: materialise phase using auto (min(8, hw_threads))");
        }
    }

    // Sensible defaults if no dirs given — but ONLY if they exist, exactly as
    // the zimage/flux2 defaults just below already do.
    //
    // These two pushed their path unconditionally, so a host that deliberately
    // omits the key got a fabricated one instead of nothing. carbohydrate is
    // tag/upscale/bgremove only and its INI says so in as many words ("every
    // other dir key ... is INTENTIONALLY OMITTED ... so the registry never
    // scans for weights this box does not have"); it nevertheless logged
    //   registry: configured model directory does not exist ... models/sdxl
    //   registry: configured model directory does not exist ... models/loras
    // at [error] on every single boot, for directories nobody configured and
    // no capability on that host needs. An error that fires on a correct
    // configuration trains people to ignore the error class.
    //
    // Absent key + absent directory now means what carbohydrate's config says
    // it means: don't scan. An absent key whose conventional directory DOES
    // exist still auto-discovers, so nothing that relied on the default to
    // find real models changes.
    if (models_dirs.empty()) {
        const std::filesystem::path def = "/home/makefoxbot/foxburrow-cpp/models/sdxl";
        if (std::filesystem::is_directory(def)) models_dirs.push_back(def.string());
    }
    if (loras_dirs.empty()) {
        const std::filesystem::path def = "/home/makefoxbot/foxburrow-cpp/models/loras";
        if (std::filesystem::is_directory(def)) loras_dirs.push_back(def.string());
    }
    if (zimage_dirs.empty()) {
        // Default: only auto-discover if the directory actually exists, so
        // people without Z-Image installed don't get warnings.
        const std::filesystem::path def = "/home/makefoxbot/foxburrow-cpp/models/zimage";
        if (std::filesystem::is_directory(def)) {
            zimage_dirs.push_back(def.string());
        }
    }
    if (flux2_dirs.empty()) {
        // Conventional install location: ~/dev/foxburrow-cpp/models/flux2/
        // also covered by canonical /home/makefoxbot/foxburrow-cpp path.
        for (const auto& p : {"/home/makefoxbot/dev/foxburrow-cpp/models/flux2",
                              "/home/makefoxbot/foxburrow-cpp/models/flux2"}) {
            if (std::filesystem::is_directory(p)) {
                flux2_dirs.push_back(p);
                break;
            }
        }
    }
    if (upscalers_dirs.empty()) {
        const std::filesystem::path def = "/home/makefoxbot/foxburrow-cpp/models/upscalers";
        if (std::filesystem::is_directory(def)) {
            upscalers_dirs.push_back(def.string());
        }
    }
    if (taggers_dirs.empty()) {
        const std::filesystem::path def = "/home/makefoxbot/foxburrow-cpp/models/taggers";
        if (std::filesystem::is_directory(def)) {
            taggers_dirs.push_back(def.string());
        }
    }
    if (bgremovers_dirs.empty()) {
        const std::filesystem::path def = "/home/makefoxbot/foxburrow-cpp/models/bgremovers";
        if (std::filesystem::is_directory(def)) {
            bgremovers_dirs.push_back(def.string());
        }
    }
    if (vlm_dir.empty()) {
        const std::filesystem::path def = "/home/makefoxbot/foxburrow-cpp/models/vlm";
        if (std::filesystem::is_directory(def)) {
            vlm_dir = def.string();
        }
    }

    std::vector<torch::Device> devices;
    std::vector<foxburrow::GpuConfig> per_gpu;
    // GPU-split: physical-device UUID -> parallel_stages. Passed to Gpus::init so
    // it expands each card into N logical lanes in the SAME cuda order the
    // devices/per_gpu vectors are expanded below (they must stay index-aligned:
    // runners_ index by logical Gpu, dispatcher by per_gpu[i]).
    std::unordered_map<std::string, int> split_by_uuid;
    std::unordered_map<int, std::uint32_t> lanes_by_dev;   // cuda index -> parallel_stages (per-card carve)

    // Confine CUDA to ONLY the enabled cards, by UUID, BEFORE the first CUDA
    // call. The UUID is unambiguous across CUDA / NVML / PCI orderings (unlike
    // the device index). Effect: the CUDA runtime cannot enumerate, create a
    // primary context on, run a GpuRunner for, or schedule work onto a disabled
    // card — so a disabled GPU shows ZERO foxburrowd footprint. Previously,
    // nothing confined CUDA, so runtime init created a ~190 MiB primary context
    // on the default device (cuda:0), which under FASTEST_FIRST ordering was
    // often a *disabled* card. Only when an INI drives the device set, and only
    // if the operator hasn't already pinned CUDA_VISIBLE_DEVICES themselves.
    // NOTE: this renumbers CUDA indices to 0..N-1 over the enabled set, in
    // [GPU-...] INI order — `?gpu=N` and device-index references are now 0-based
    // over the enabled cards.
    if (have_ini && ::getenv("CUDA_VISIBLE_DEVICES") == nullptr) {
        // Enumerate the UUIDs that are PHYSICALLY PRESENT first, via NVML — it does not
        // create a CUDA context and is not affected by CUDA_VISIBLE_DEVICES, so it is
        // safe to call before the confinement below.
        //
        // WHY THIS MATTERS: CUDA_VISIBLE_DEVICES is TRUNCATED AT THE FIRST INVALID
        // ENTRY. A stale [GPU-...] section for a card that has been pulled does not just
        // waste its own slot — it makes every card listed AFTER it invisible. On a
        // 8-GPU host with one removed card sitting 7th in the list, the daemon came up
        // with SIX workers and cheerfully logged "set to 9 enabled card(s)", with two
        // perfectly healthy GPUs dark and nothing in the log to explain it. Filter the
        // list to cards that actually exist and WARN about the rest.
        std::unordered_set<std::string> present_uuids;
        bool nvml_ok = false;
        if (nvmlInit_v2() == NVML_SUCCESS) {
            nvml_ok = true;
            unsigned int ndev = 0;
            if (nvmlDeviceGetCount_v2(&ndev) == NVML_SUCCESS) {
                for (unsigned int i = 0; i < ndev; ++i) {
                    nvmlDevice_t dev{};
                    char uuid[NVML_DEVICE_UUID_V2_BUFFER_SIZE] = {0};
                    if (nvmlDeviceGetHandleByIndex_v2(i, &dev) == NVML_SUCCESS
                        && nvmlDeviceGetUUID(dev, uuid, sizeof(uuid)) == NVML_SUCCESS)
                        present_uuids.insert(uuid);
                }
            }
            nvmlShutdown();
        }
        if (!nvml_ok)
            spdlog::warn("NVML unavailable — cannot verify configured GPU UUIDs exist; "
                         "a stale [GPU-...] entry will hide every card listed after it");

        std::string vis;
        int n_enabled = 0;
        std::vector<std::string> missing;
        for (const auto& g : ini.gpus) {
            if (!g.enabled) continue;
            if (nvml_ok && !present_uuids.count(g.uuid)) {
                missing.push_back(g.uuid + (g.name.empty() ? "" : " ('" + g.name + "')"));
                continue;   // MUST be dropped, not just skipped-later: see truncation note
            }
            if (!vis.empty()) vis += ',';
            vis += g.uuid;
            ++n_enabled;
        }
        for (const auto& m : missing)
            spdlog::warn("configured GPU {} is enabled but NOT PRESENT on this host — "
                         "dropping it from CUDA_VISIBLE_DEVICES (leaving it in would hide "
                         "every card listed after it). Remove or disable its [GPU-...] "
                         "section.", m);
        if (!vis.empty()) {
            ::setenv("CUDA_VISIBLE_DEVICES", vis.c_str(), /*overwrite=*/1);
            spdlog::info("CUDA_VISIBLE_DEVICES set to {} enabled card(s) by UUID: {}",
                         n_enabled, vis);
        }
    } else if (have_ini) {
        spdlog::info("CUDA_VISIBLE_DEVICES already set in environment ({}); "
                     "not overriding from INI", ::getenv("CUDA_VISIBLE_DEVICES"));
    }

    if (!torch::cuda::is_available()) {
        spdlog::error("no CUDA devices available");
        return 1;
    }
    const int n_cuda = static_cast<int>(torch::cuda::device_count());

    if (have_ini) {
        // INI is authoritative — only enable cards whose UUID matches a
        // [GPU-...] section AND has enabled=true.
        std::unordered_map<std::string, const foxburrow::GpuConfig*> by_uuid;
        for (const auto& g : ini.gpus) by_uuid[g.uuid] = &g;
        for (int i = 0; i < n_cuda; ++i) {
            std::string uuid;
            try { uuid = foxburrow::cuda_device_uuid(i); }
            catch (const std::exception& e) {
                spdlog::warn("device {}: {} — skipping", i, e.what()); continue;
            }
            auto it = by_uuid.find(uuid);
            if (it == by_uuid.end()) {
                spdlog::info("device {} ({}): not in config, skipping", i, uuid);
                continue;
            }
            if (!it->second->enabled) {
                spdlog::info("device {} ({}): [GPU-...] enabled=false, skipping", i, uuid);
                continue;
            }
            // Expand into parallel_stages logical lanes (default 1). N torch::Device
            // + N GpuConfig entries per physical card, matching the N logical Gpu
            // siblings Gpus::init builds for this cuda_index.
            const int splits = std::max(1, it->second->parallel_stages);
            split_by_uuid[uuid] = splits;
            lanes_by_dev[i] = static_cast<std::uint32_t>(splits);
            for (int s = 0; s < splits; ++s) {
                devices.emplace_back(torch::Device(torch::kCUDA, i));
                per_gpu.push_back(*it->second);
            }
        }
        if (devices.empty()) {
            spdlog::error("no enabled GPUs from config — exiting");
            return 1;
        }
    } else if (!devices_str.empty()) {
        for (const auto& s : split(devices_str, ',')) {
            devices.emplace_back(s);
        }
    } else {
        // Default: all visible CUDA devices.
        for (int i = 0; i < n_cuda; ++i) {
            devices.emplace_back(torch::Device(torch::kCUDA, i));
        }
    }

    spdlog::info("devices: {}", [&]{
        std::string s;
        for (size_t i = 0; i < devices.size(); ++i) { if (i) s += ", "; s += devices[i].str(); }
        return s;
    }());

    // Finding E's negative-GiB flooring went with the knobs it guarded: the
    // file-cache budgets no longer exist, and [cache-N] size_gib is floored at
    // its own parse boundary.

    foxburrow::Dispatcher::Config cfg;
    for (const auto& d : models_dirs)    cfg.checkpoint_dirs.emplace_back(d);
    for (const auto& d : loras_dirs)     cfg.lora_dirs.emplace_back(d);
    for (const auto& d : zimage_dirs)    cfg.zimage_dirs.emplace_back(d);
    for (const auto& d : flux2_dirs)     cfg.flux2_dirs.emplace_back(d);
    for (const auto& d : anima_dirs)     cfg.anima_dirs.emplace_back(d);
    for (const auto& d : ltx_dirs)       cfg.ltx_dirs.emplace_back(d);
    for (const auto& d : h3_dirs)        cfg.h3_dirs.emplace_back(d);
    for (const auto& d : upscalers_dirs) cfg.upscaler_dirs.emplace_back(d);
    for (const auto& d : taggers_dirs)   cfg.tagger_dirs.emplace_back(d);
    for (const auto& d : bgremovers_dirs) cfg.bgremover_dirs.emplace_back(d);
    if (!vlm_dir.empty()) cfg.vlm_dir = vlm_dir;
    cfg.sdxl_baked_evict_priority = ini.caches.sdxl_baked_evict_priority;
    if (!vaes_dir.empty()) cfg.vaes_dir = vaes_dir;
    cfg.vae_sdxl_default   = vae_sdxl_default;
    cfg.vae_sd15_default   = vae_sd15_default;
    cfg.vae_zimage_default = vae_zimage_default;
    cfg.hasher_threads = hasher_threads;
    cfg.reconcile_minutes = ini.dirs.reconcile_minutes;
    cfg.per_gpu = std::move(per_gpu);
    cfg.defaults = ini.defaults;
    // CLI beats INI, and lands on the fields the coalescer resolves through
    // (eff_batch_max / eff_batch_window_ms over [defaults] + [GPU-<uuid>]).
    if (batch_window_ms_from_cli) cfg.defaults.batch_window_ms = batch_window_ms;
    if (batch_max_from_cli)       cfg.defaults.batch_max       = batch_max;
    cfg.overprovision_slots = ini.scheduler.overprovision_slots;
    cfg.cold_claim_refuse   = ini.scheduler.cold_claim_refuse;
    if (cfg.defaults.batch_window_ms > 0 && cfg.defaults.batch_max > 1) {
        spdlog::info("batching: window={}ms, max={} (fusion {})",
                     cfg.defaults.batch_window_ms, cfg.defaults.batch_max,
                     ini.scheduler.fusion ? "ENABLED" : "off — set [scheduler] fusion = true");
    }
    cfg.devices = std::move(devices);
    cfg.inference_dtype = c10::kHalf;
    cfg.tokenizer_vocab  = std::filesystem::path(assets_dir) / "vocab.json";
    cfg.tokenizer_merges = std::filesystem::path(assets_dir) / "merges.txt";
    // PRE-VALIDATE, like the qwen3/t5 tokenizers below already do. Without
    // this the CLIP tokenizer's absence surfaces as a throw out of the
    // Dispatcher constructor, which escapes main into std::terminate — an
    // ordinary "you pointed me at the wrong assets dir" reported as a crash
    // dump and exit 134. The config-less mode main documents as supported uses
    // a BUILT-IN default assets path, so a fresh checkout hits exactly this.
    if (!std::filesystem::exists(cfg.tokenizer_vocab)
        || !std::filesystem::exists(cfg.tokenizer_merges)) {
        spdlog::error("CLIP tokenizer not found at '{}' — need both vocab.json and "
                      "merges.txt. Set [tokenizers] clip in the INI, or pass "
                      "--assets <dir>.", assets_dir);
        return 1;
    }
    auto qwen_tok_path = std::filesystem::path(qwen3_tokenizer_dir) / "tokenizer.json";
    if (std::filesystem::exists(qwen_tok_path)) {
        cfg.qwen3_tokenizer_json = qwen_tok_path;
    }
    // T5 tokenizer for Anima. Explicit [tokenizers] t5 dir, else default to a
    // `t5_tokenizer` sibling of the qwen3 tokenizer dir (assets/t5_tokenizer/).
    std::filesystem::path t5_tok_path =
        !t5_tokenizer_dir.empty()
            ? std::filesystem::path(t5_tokenizer_dir) / "tokenizer.json"
            : std::filesystem::path(qwen3_tokenizer_dir).parent_path()
                  / "t5_tokenizer" / "tokenizer.json";
    if (std::filesystem::exists(t5_tok_path)) {
        cfg.t5_tokenizer_json = t5_tok_path;
    }

    // Per-device VRAM budget anchor: free_post.
    //
    // "Start CUDA, then ask the driver how much VRAM is left." We force our
    // primary context to come up, wait for the card to go quiescent (a
    // gracefully-restarting predecessor may still be releasing memory), then
    // read cudaMemGetInfo.free. That number — free_post — already excludes the
    // CUDA context AND anything another process holds, so the budget is
    // anchored to reality instead of (total − a-guessed-overhead). Every prior
    // negative-budget regression came from the latter: cudaMemGetInfo is
    // system-wide on Linux, so subtracting a modeled context from total folds
    // in foreign occupants and a constant can't track them. free_post sidesteps
    // both. ctx is still measured, but only for telemetry.
    //
    // The CONTEXT is the one byte count below the PyTorch caching allocator
    // (getDeviceStats can't see it). free_post captures it for free; everything
    // above the context — tensors, cuBLAS/cuDNN workspace, every load — flows
    // through the allocator and gets exact per-allocation attribution.
    std::vector<std::size_t> per_device_free_post(cfg.devices.size(), 0);
    std::vector<std::size_t> per_device_ctx_bytes(cfg.devices.size(), 0);
    // Capture the CUDA device index for each ENABLED position now, while
    // cfg.devices is still alive (it is std::move'd into the Dispatcher below).
    // On a partially-enabled box cfg.devices is a SUBSET of all CUDA devices, so
    // the enabled-position index i (which also keys per_device_* and
    // dispatcher.vram_registry(i)) is NOT the same as the position in the
    // Gpus collection — Gpus::init enumerates ALL CUDA devices. This vector lets
    // the per-card wiring loop below resolve the matching Gpu by UUID (the shared
    // identity), never by raw position. Identical to i when every card is enabled.
    std::vector<int> enabled_cuda_index(cfg.devices.size(), -1);
    for (std::size_t i = 0; i < cfg.devices.size(); ++i)
        enabled_cuda_index[i] = cfg.devices[i].index();
    for (std::size_t i = 0; i < cfg.devices.size(); ++i) {
        const auto& dev = cfg.devices[i];
        if (!dev.is_cuda()) continue;
        if (cudaError_t e = cudaSetDevice(dev.index()); e != cudaSuccess) {
            // audit: an unchecked failure leaves the PREVIOUS device current and anchors THIS
            // device's budget to the wrong card's free memory — a silent mis-budget. Skip + warn.
            spdlog::warn("[main] cudaSetDevice({}) failed ({}) — skipping its VRAM anchor",
                         dev.index(), cudaGetErrorString(e));
            continue;
        }

        std::size_t card_total = 0;
        auto free_now = [&]() -> std::size_t {
            std::size_t f = 0, t = 0;
            if (cudaMemGetInfo(&f, &t) != cudaSuccess) return 0;
            card_total = t;
            return f;
        };

        // Anchor immediately — no quiescence wait.
        //
        // There was a 20 s poll here that waited for the card to be both stable
        // and >= 85% free before anchoring, to avoid picking up a budget while a
        // PREDECESSOR foxburrowd was mid-shutdown (tensors freed, CUDA context
        // not yet torn down). It is gone for two reasons.
        //
        // It could never be SATISFIED on a card with a long-lived co-tenant —
        // Plex, a game, a notebook, any number of unrelated CUDA processes — so
        // on those boxes it burned its full 20 s cap on every single launch and
        // then anchored conservatively anyway.
        //
        // And it is now redundant for a better reason than the re-anchor tick
        // that used to justify it (that tick is deleted -- it re-armed the
        // allocator fence 90 times a minute and caused far more OOMs than it
        // prevented). The budget is card_total − safety, a STATIC figure that
        // does not depend on what was free at startup at all, and
        // available_bytes() folds a fresh cudaMemGetInfo on every call. A
        // still-draining predecessor therefore depresses only the live reading,
        // which recovers by itself the instant it exits -- no anchor to be stuck
        // at, so nothing for a quiescence wait to protect.
        //
        // The call populates card_total for the telemetry below.
        (void)free_now();

        // VRAM pre-warm: create the one-time, OFF-POOL cuBLAS/cuDNN HANDLE
        // scratch NOW — on a settled card, with the current device already
        // selected by cudaSetDevice above — so it folds into the free_post
        // anchor below. The first inference GEMM would otherwise allocate it
        // lazily, and on a card filled to the fence that fails at cublasCreate
        // (CUBLAS_STATUS_ALLOC_FAILED). The transient warm tensors are
        // emptyCache'd; only the handle scratch survives in the anchor. The
        // runtime physical-floor ledger catches any later off-pool growth.
        if (ini.defaults.vram_prewarm) {
            try {
                auto opt = torch::TensorOptions().dtype(torch::kHalf)
                               .device(torch::kCUDA, dev.index());
                auto a = torch::randn({256, 256}, opt);
                auto b = torch::randn({256, 256}, opt);
                auto c = torch::mm(a, b);                      // cuBLAS-Lt handle (addmm path)
                auto x = torch::randn({1, 8, 64, 64}, opt);
                auto w = torch::randn({8, 8, 3, 3}, opt);
                auto y = torch::conv2d(x, w, /*bias=*/{}, /*stride=*/1, /*pad=*/1);  // cuDNN handle
                c.sum().item<float>();
                y.sum().item<float>();                         // sync so the handle allocs happen
                // fp8 (_scaled_mm) requires compute capability >= 8.9 (Ada/Hopper+).
                // ASK FIRST rather than attempt-and-catch: on an Ampere card (a 3090 Ti
                // is sm_86) the throw is guaranteed, and libtorch puts a full C++
                // backtrace in what() — so every restart dumped a dozen stack frames
                // into the log for a condition we can read off the device properties.
                int cc_major = 0, cc_minor = 0;
                cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev.index());
                cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, dev.index());
                const int cc = cc_major * 10 + cc_minor;
                const bool fp8_capable = cc >= 89;
                if (ini.defaults.vram_prewarm_fp8 && !fp8_capable) {
                    spdlog::info("gpu[{}] fp8 pre-warm skipped: sm_{} has no _scaled_mm "
                                 "(needs sm_89+); cuBLAS/cuDNN scratch still anchored",
                                 i, cc);
                }
                if (ini.defaults.vram_prewarm_fp8 && fp8_capable) {
                    try {
                        auto fa = torch::randn({64, 64}, opt).to(torch::kFloat8_e4m3fn);
                        auto fb = torch::randn({64, 64}, opt).to(torch::kFloat8_e4m3fn);
                        auto sc = torch::ones({1}, torch::TensorOptions()
                                      .dtype(torch::kFloat32).device(torch::kCUDA, dev.index()));
                        auto fc = at::_scaled_mm(fa, fb.t(), sc, sc,
                                                 /*bias=*/std::nullopt,
                                                 /*scale_result=*/std::nullopt,
                                                 /*out_dtype=*/torch::kBFloat16,
                                                 /*use_fast_accum=*/false);
                        fc.sum().item<float>();
                    } catch (const std::exception& fe) {
                        spdlog::warn("gpu[{}] fp8 pre-warm skipped: {}", i, fe.what());
                    }
                }
                c10::cuda::CUDACachingAllocator::emptyCache();  // pooled warm → driver; handle scratch survives
                spdlog::info("gpu[{}] VRAM pre-warm done (cuBLAS/cuDNN{} handle scratch folded into anchor)",
                             i, ini.defaults.vram_prewarm_fp8 ? "+fp8" : "");
            } catch (const std::exception& we) {
                spdlog::warn("gpu[{}] VRAM pre-warm failed (non-fatal): {}", i, we.what());
            }
        }

        const std::size_t free_before = free_now();
        void* probe = nullptr;
        const cudaError_t e = cudaMalloc(&probe, 1);   // forces primary context
        const std::size_t free_after = free_now();
        if (probe) cudaFree(probe);

        // free_post = free with our context up. Use free_after (probe still
        // counted) → a few-MiB-conservative anchor, which is safe.
        (void)e;
        per_device_free_post[i] = (free_after > 0) ? free_after : free_before;
        // Telemetry: bytes the card is NOT giving us = context (+ any foreign
        // occupant). On a single-tenant card this is the real CUDA context.
        // (The cudaMalloc(1) probe delta is unreliable for this — the context
        // is usually already up by now, so the delta reads ~0; total − free_post
        // is the honest number.)
        per_device_ctx_bytes[i] = (card_total > per_device_free_post[i])
            ? (card_total - per_device_free_post[i]) : 0;

        spdlog::info("gpu[{}] free_post={:.0f} MiB (CUDA context up; budget anchor); "
                     "context+foreign held {:.0f} MiB (telemetry)",
                     i, per_device_free_post[i] / (1024.0 * 1024.0),
                     per_device_ctx_bytes[i] / (1024.0 * 1024.0));
    }

    // Initialize the PyTorch caching allocator for ALL visible devices now.
    // The per-device GpuLedger's set_ceiling() calls
    // CUDACachingAllocator::setMemoryFraction() to fence the pool at the budget;
    // that throws "Allocator not initialized for device" if nothing has yet
    // allocated a tensor on the device (the allocator is lazy-initialised on
    // first use). On a worker with an eager pinned-tagger load the load happens
    // to initialise it first, but a box with NO taggers (e.g. the 9-GPU Maltose
    // worker) never touches the allocator before set_ceiling → hard crash at
    // startup. init() is idempotent and only sizes the per-device structures.
    {
        int dev_count = 0;
        if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
            c10::cuda::CUDACachingAllocator::init(dev_count);
        }
    }

    // In-allocator OOM telemetry net (Honest Ledger §2 layer 5). These fire
    // from inside the allocator at the exact moment it can't satisfy a malloc —
    // BEFORE the c10::OutOfMemoryError propagates. With the allocator-true
    // admission denominator + verified-freed eviction in place, the steady
    // state should NEVER trip these; if one fires it is the authoritative
    // signal of a residual cold-shape/interior-malloc undershoot, logged with
    // the exact device + size + free so the drift dashboard (step 11) and the
    // operator can see precisely what near-OOMed. Pure logging — no locks, so
    // no risk of the allocator-lock ↔ registry-lock inversion the design's
    // FreeMemoryCallback analysis warned about (that active-eviction callback
    // is deliberately deferred; the runner hard-evict+retry backstop covers
    // the recovery half). Registered once, globally on the allocator.
    // Arg semantics depend on WHICH allocator fires the observer: arg2 is
    // always the FAILED ASK, but args 3/4 are (va_live, committed) when the
    // arena's throw_oom fires it, and (setMemoryFraction ceiling, real
    // cudaMemGetInfo free) when torch's native path does (Shadow mode /
    // uncarved devices). The old "device_total/device_free" labels asserted
    // the native meaning universally and printed free > total on maltose
    // (committed > va_live under lazy decommit), sending the triage toward
    // a phantom 10 GiB card. The one number that is trustworthy on BOTH
    // paths is the driver query made right here (log-path telemetry, not
    // policy) — lead with it, print args 3/4 under path-qualified names.
    c10::cuda::CUDACachingAllocator::attachOutOfMemoryObserver(
        [](int64_t device, std::size_t ask, std::size_t obs_a3,
           std::size_t obs_a4) {
            std::size_t drv_free = 0, drv_total = 0;
            if (cudaMemGetInfo(&drv_free, &drv_total) != cudaSuccess) {
                drv_free = drv_total = 0;
                (void)cudaGetLastError();
            }
            spdlog::error("[cuda:{}] ALLOCATOR OOM about to throw — failed "
                          "ask={:.0f} MiB, driver free={:.0f} of {:.0f} MiB; "
                          "observer args a3={:.0f} a4={:.0f} MiB (arena path: "
                          "va_live/committed; native path: capped-total/"
                          "driver-free). Admission/eviction failed to keep "
                          "this card under budget; runner backstop will "
                          "hard-evict + retry.",
                          device, ask / (1024.0 * 1024.0),
                          drv_free / (1024.0 * 1024.0),
                          drv_total / (1024.0 * 1024.0),
                          obs_a3 / (1024.0 * 1024.0),
                          obs_a4 / (1024.0 * 1024.0));
        });
    // OomRejectionObserver's signature is
    // (device, alloc_size, total_allocated, device_total) — the last two were
    // named device_total/device_free here and PRINTED under those names, so the
    // line reported our own allocated bytes as the card's capacity and the
    // card's capacity as free memory. It also described itself as firing "at the
    // memory fence", which is the wrong mechanism: this observer belongs to the
    // throw_on_cudamalloc_oom policy (default off, and nothing in this tree
    // enables it), while the fence this daemon actually arms is
    // setMemoryFraction, whose rejections surface through the correctly-labelled
    // attachOutOfMemoryObserver above.
    c10::cuda::CUDACachingAllocator::attachOomRejectionObserver(
        [](int64_t device, std::size_t alloc_size, std::size_t total_allocated,
           std::size_t device_total) {
            spdlog::warn("[cuda:{}] allocator rejected a {:.0f} MiB alloc "
                         "(allocated={:.0f}, device_total={:.0f} MiB) — "
                         "throw_on_cudamalloc_oom policy, caught as "
                         "c10::OutOfMemoryError rather than a driver OOM",
                         device, alloc_size / (1024.0 * 1024.0),
                         total_allocated / (1024.0 * 1024.0),
                         device_total / (1024.0 * 1024.0));
        });

    // Pinned staging ring — the ONLY pinned host memory in the process when
    // pin_model_cache is off. A fixed handful of page-locked buffers allocated
    // once here; cached (pageable) models stream to the GPUs through them. Init
    // unconditionally: it's the H2D path for the unpinned default and harmless
    // (a small fixed reservation) when legacy pinning is on.
    {
        const std::size_t cnt = std::max<int>(2, ini.caches.staging_ring_count);
        const std::size_t bb  = static_cast<std::size_t>(std::max<int>(32, ini.caches.staging_buffer_mib))
                                * 1024 * 1024;
        foxburrow::PinnedStagingRing::instance().configure(cnt, bb);
    }

    // THIS COMMENT WAS FALSE AND COST AN INVESTIGATION. It used to claim the
    // PinnedStagingRing is "the ONLY page-locked host memory in the process"
    // and that the pinned MODEL cache "has been removed". The bilateral NUMA
    // MIRRORS were removed; the pinned model cache was not. safetensors.cpp
    // cudaHostAlloc's whole data sections and reads straight into them (see
    // [[safetensors-pinned-at-read]] — peak host is 1x the file, never 2x), and
    // that is hundreds of GiB of page-locked memory on maltose. Reading this
    // paragraph in 2026-08-30 sent a NUMA investigation to the wrong file
    // entirely, looking for a pool that main.cpp said did not exist.
    //
    // What DID stay true: the ring is the only pinned memory main.cpp itself
    // configures, and mirroring the cache across nodes was the wrong trade — a
    // ~15 GB/s host memcpy into a small pinned buffer hides fully behind the
    // ~5.7 GB/s PCIe ceiling, so it bought no bandwidth while locking tens of
    // GB away from the page cache / ZFS ARC that make the next cold load fast.

    // -------- foxburrow event bus must outlive Dispatcher so that its
    // ModelRegistry can attach before scanning. ----------------------
    foxburrow::EventBus bus;

    // Configure VAE compute dtypes (fp16-fix VAE → fp16 by default, embedded
    // → bf16). A per-request `vae_dtype` API param can still override these.
    foxburrow::global_vae_cache().set_dtypes(
        foxburrow::compute_dtype_from_string(vae_standalone_dtype, c10::kFloat),
        foxburrow::compute_dtype_from_string(vae_embedded_dtype,   c10::kFloat));
    spdlog::info("VAE dtypes: standalone={} embedded={}",
                 vae_standalone_dtype, vae_embedded_dtype);

    // MUST precede the Dispatcher: its constructor builds the Workers, and each
    // Worker borrows its card's ledger from the Gpu that owns it. This used to
    // run after, which is why the ledger lived in a process-global table instead
    // of on the card -- the Dispatcher had nowhere to get one from. Gpus::init
    // depends only on CUDA visibility (already set above) and these two
    // arguments, never on the Dispatcher, so the order was incidental.
    foxburrow::Gpus::init(bus, split_by_uuid);

    // LANE/CONFIG ALIGNMENT — asserted, not assumed.
    //
    // Gpus::init enumerates every VISIBLE CUDA device and builds a Gpu + Lane
    // for each; cfg.devices is the ENABLED subset. Everything downstream indexes
    // by LANE — SchedulerDriver builds one runner per lane, Scheduler::place
    // ranges over lane_count(), and a stage resolves its pipeline with
    // prepare_pipeline_for_generate(lane.index(), ...) where the argument is a
    // WORKER index. Their agreement holds only because the startup path above
    // rewrites CUDA_VISIBLE_DEVICES to exactly the enabled UUIDs.
    //
    // Two paths skip that rewrite: `--devices` with no INI, and a pre-set
    // CUDA_VISIBLE_DEVICES in the environment. On those, lane i and
    // cfg.devices[i] can name DIFFERENT cards — which means work placed on an
    // excluded card, admission against the wrong ledger, and deny_ops evaluated
    // for the wrong GPU, all silently.
    //
    // Refusing to start is the honest response: a burrow that mis-wires its
    // cards produces wrong results indefinitely, and every symptom points
    // somewhere else. (Removing the divergence structurally — not constructing
    // lanes for disabled ordinals — also requires relaxing Gpus' dense-cards_
    // invariant and assert_lane_card_consistency; that is the follow-up, this is
    // the guard that makes the current state safe.)
    {
        auto& gp = foxburrow::Gpus::instance();
        bool aligned = (gp.lane_count() == cfg.devices.size());
        for (std::size_t i = 0; aligned && i < cfg.devices.size(); ++i)
            aligned = (gp.lane(static_cast<int>(i)).card().cuda_index()
                       == cfg.devices[i].index());
        if (!aligned) {
            std::string lanes, want;
            for (std::size_t i = 0; i < gp.lane_count(); ++i)
                lanes += (i ? ", " : "") + std::to_string(
                    gp.lane(static_cast<int>(i)).card().cuda_index());
            for (std::size_t i = 0; i < cfg.devices.size(); ++i)
                want += (i ? ", " : "") + std::to_string(cfg.devices[i].index());
            spdlog::error("FATAL: lane/config device mismatch — Gpus lanes map to "
                          "cuda [{}] but the configured devices are cuda [{}]. Every "
                          "downstream index is a LANE index, so this would place work "
                          "on the wrong card. Set CUDA_VISIBLE_DEVICES to the enabled "
                          "cards, or use an INI instead of --devices.", lanes, want);
            return 1;
        }
    }

    // Build the [cache-N] pools BEFORE the Dispatcher, because the Dispatcher's
    // constructor eager-loads pinned/preload upscalers, taggers and bgremovers
    // THROUGH these pools. This used to run ~300 lines later, so on any burrow
    // that pins one, every eager load at startup failed — silently, since the
    // lazy path reloads it on first use and the only symptom is a cold first
    // request on a model the operator explicitly asked to be hot.
    //
    // Safe to hoist: it depends only on ini.caches (fully parsed far above) and
    // on nothing the Dispatcher creates, and the pool-eviction path it feeds
    // guards on Gpus::initialised(), which is true by here.
    //
    // Validation already happened at config parse (unknown type, a type claimed
    // twice, any producible type nobody claims — all fatal there, naming the
    // section), so this only wires what was accepted. A config with no
    // [cache-N] sections leaves the cache empty and the per-kind caches in force.
    foxburrow::ModelCache::init(ini.caches);

    foxburrow::Dispatcher dispatcher(std::move(cfg));
    dispatcher.registry().attach(bus);
    // Expand allow_models / deny_models group aliases. This first pass is
    // deliberately PREMATURE: the Dispatcher ctor's registry start() does the
    // synchronous stat-scan and then spawns hashers without a barrier, and a
    // group only expands over entries whose status is Ready. On a box with no
    // .fpcache every entry is still Pending here, so every group expands to
    // nothing. Run it anyway so gates are never wider than configured in the
    // startup window, with warnings off (every real token would look unknown),
    // then refresh on each registry settle below.
    dispatcher.finalize_model_gates(/*warn=*/false);
    // The refresh. Fires when the discovery walk completes (a warm box hashes
    // nothing, so this is the only settle it ever sees), when the hash queue
    // drains — the cold-start scan and every hot-drop batch — and on live
    // removal. Registering after a walk that already finished delivers that
    // settle immediately. Without it a group alias
    // resolved once, against an empty catalog, and stayed wrong until restart:
    // `allow_models = sdxl_checkpoints` denied every model on the card, and a
    // hot-dropped model was never added to an existing allow set.
    dispatcher.registry().set_on_inventory_settled(
        [&dispatcher]() { dispatcher.finalize_model_gates(); });

    // Start NVML thermal/power probe per GPU. Drives the GpuThrottle
    // event (EXPECTATIONS.md §4 line 181). Silently no-ops on hosts
    // where NVML init fails.
    //
    // Also populate per-card reserved_vram_bytes from (a) the INI's
    // cuDNN workspace budget and (b) the pre-measured CUDA context
    // overhead. SdxlComponentOwner already has its own cuDNN budget;
    // this exposes the same numbers at the Gpu level for
    // EvictionPlanner + status callers.
    // Iterate the ENABLED positions (the index i that also keys per_device_* and
    // dispatcher.vram_registry(i)) and resolve the matching Gpu by UUID — NOT by
    // positional index into the Gpus collection, which enumerates ALL CUDA
    // devices and so is mis-aligned on a partially-enabled box. On a fully-enabled
    // box enabled_cuda_index[i] == i == the Gpus position, so this is unchanged.
    // Collected during the loop, logged after it: the PCIe grouping is only
    // correct once EVERY card has registered its chain (see the deferral note at
    // the register_chain call below).
    struct PcieTopoLogEntry { int cuda_idx; std::string bdf; int width; int gen; };
    std::vector<PcieTopoLogEntry> pcie_topo_log;
    for (std::size_t i = 0; i < enabled_cuda_index.size(); ++i) {
        std::string g_uuid;
        try { g_uuid = foxburrow::cuda_device_uuid(enabled_cuda_index[i]); }
        catch (const std::exception& e) {
            spdlog::warn("per-card wiring: cuda_device_uuid({}) failed: {} — skipping",
                         enabled_cuda_index[i], e.what());
            continue;
        }
        // by_uuid resolves the CARD, which is what per-card wiring wants. This
        // used to need a positional workaround because Gpu was per-lane: every
        // split sibling shared a uuid, so by_uuid always returned lane 0 and
        // lanes >=1 never got set_reserved_overhead (their reserved_vram_bytes
        // stayed 0, over-stating the activation budget). With one Gpu per card
        // there is exactly one object per uuid and the ambiguity is gone.
        foxburrow::Gpu* gp = foxburrow::Gpus::initialised()
            ? foxburrow::Gpus::instance().by_uuid(g_uuid) : nullptr;
        if (!gp) {
            spdlog::warn("per-card wiring: enabled device cuda:{} ({}) not found in "
                         "Gpus collection — skipping", enabled_cuda_index[i], g_uuid);
            continue;
        }
        auto& g = *gp;
        g.start_nvml_probe();
        // Host-wide, idempotent: the CPU meter starts with the first card's
        // probe and stops with the probes.
        foxburrow::CpuMeter::instance().start();

        // §7.6.1 PCIe topology: per-GPU leaf width/gen (NVML, by canonical UUID) +
        // switch grouping (NUMA node = shared-upstream proxy; GPUs on one node
        // contend on one bandwidth ledger). Seeds the per-switch ledger; the real
        // throughput samples from component loads (§7.6.4) calibrate it thereafter.
        {
            int width = 16, gen = 3;
            std::string bdf;
            nvmlDevice_t ndev{};
            if (nvmlDeviceGetHandleByUUID(g.uuid().c_str(), &ndev) == NVML_SUCCESS) {
                unsigned int w = 0, ge = 0;
                if (nvmlDeviceGetMaxPcieLinkWidth(ndev, &w) == NVML_SUCCESS && w) width = static_cast<int>(w);
                if (nvmlDeviceGetMaxPcieLinkGeneration(ndev, &ge) == NVML_SUCCESS && ge) gen = static_cast<int>(ge);
                nvmlPciInfo_t pci{};
                if (nvmlDeviceGetPciInfo(ndev, &pci) == NVML_SUCCESS) {
                    bdf = pci.busIdLegacy;   // "0000:86:00.0" — matches sysfs (lowercase)
                    for (auto& ch : bdf) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                }
            }
            // §P.2.1 / GPU-id-resolution: register under the GPU's CUDA DEVICE index
            // (g.device().index()) — the SAME key every switch_of()/leaf_ceiling_bpms()
            // query uses — NOT the enumeration position i. On a partially-enabled box the
            // Gpus collection position i != the device index, so keying by i silently lost
            // the topology. Identical to i when every card is enabled.
            const int cuda_idx = g.device().index();
            const int sw = g.cpu_numa_node() >= 0 ? g.cpu_numa_node() : cuda_idx;
            // Seed the legacy leaf + NUMA proxy (fallback), then walk the FULL sysfs PCIe
            // chain — every bridge/switch hop up to the root complex — so a narrow shared
            // switch uplink (prod: 3-4 GPUs behind one x8) becomes the real CPU↔GPU
            // bottleneck + a contention group, not the GPU's x16 leaf link.
            auto& topo = foxburrow::PcieTopology::instance();
            topo.register_gpu(cuda_idx, width, gen, sw);
            if (!bdf.empty()) topo.register_chain(cuda_idx, bdf);
            // Logging is DEFERRED to after every card has registered — see the
            // pcie_topo_log pass below. switch_of()/contention_group_size() are
            // derived from the set of chains registered SO FAR, so logging here
            // reported a partial view: on Maltose cuda:0 and cuda:3 both hang off
            // switch 88:00.0, but cuda:0 registered first, saw no peer, and logged
            // "switch=0 contention=1" while cuda:3 logged "contention=2" for the
            // same uplink. The stored grouping was always right (every register
            // rebuilds it from all chains) — only the line was stale.
            pcie_topo_log.push_back({cuda_idx, bdf, width, gen});
        }
        // PER-CARD, not the fleet default. `cudnn_workspace_mib` is settable
        // under [GPU-<uuid>] and the DISPATCHER already honours the override
        // when it caps cuDNN's workspace (dispatcher.cpp) — but this, the
        // ledger's matching RESERVATION, read [defaults] only. So a card raised
        // to 512 would let cuDNN take 512 while the ledger held back 256 and
        // handed the difference out as activation budget: admission over-promises
        // by exactly the override, on precisely the card an operator raised
        // because it was already tight. Both sides now resolve through the same
        // eff_ helper.
        const foxburrow::GpuConfig* gcfg = nullptr;
        for (const auto& c : ini.gpus) {
            if (c.uuid == g_uuid) { gcfg = &c; break; }
        }
        // Per-card LTX tiled-decode permission. Resolved once here so the
        // decode stage asks a cheap map instead of reaching into Config on
        // the hot path. Default false: evict rather than tile.
        foxburrow::ltx_set_tiled_decode_allowed(
            enabled_cuda_index[i],
            gcfg ? foxburrow::eff_ltx_tiled_decode(*gcfg, ini.defaults)
                 : ini.defaults.ltx_tiled_decode);
        // Per-job-type lane caps, [defaults] merged under [GPU-...]. A type with
        // no entry stays uncapped and inherits parallel_stages.
        g.set_max_parallel(gcfg ? foxburrow::eff_max_parallel(*gcfg, ini.defaults)
                                : ini.defaults.max_parallel);
        const int ws_mib = gcfg ? foxburrow::eff_cudnn_workspace_mib(*gcfg, ini.defaults)
                                : ini.defaults.cudnn_workspace_mib;
        const std::size_t cudnn_ws_bytes =
            static_cast<std::size_t>(ws_mib) * 1024ULL * 1024ULL;
        // This is the PRE-warm figure; the post-warm re-anchor below the carve
        // raises it to whatever startup actually cost driver-side.
        const std::size_t ctx_bytes = (i < per_device_ctx_bytes.size())
            ? per_device_ctx_bytes[i] : 0;
        g.set_reserved_overhead(cudnn_ws_bytes, ctx_bytes);
        spdlog::info("gpu[{}] reserved overhead: cuDNN={:.0f} MiB, CUDA ctx={:.0f} MiB",
                     i, cudnn_ws_bytes / (1024.0 * 1024.0),
                     ctx_bytes / (1024.0 * 1024.0));

        // Per-card OUTPUT-EDGE policy, resolved from this card's own [GPU-<uuid>]
        // section (falling back to [defaults]). Nothing read the per-card value
        // before: the submit ceiling installed only the fleet-wide MAXIMUM, so a
        // card configured smaller than its widest peer had no protection at all,
        // while three comments asserted it "gates placement". With no INI there is
        // no section to resolve and the gate stays off, matching the submit path.
        for (const auto& gc : ini.gpus) {
            if (gc.uuid != g_uuid) continue;
            const int edge = foxburrow::eff_max_output_edge(gc, ini.defaults);
            g.set_max_output_edge(edge);
            spdlog::info("gpu[{}] max_output_edge: {} px", i, edge);
            break;
        }

        // The per-card budget seeding that used to close this loop is gone.
        //
        // It anchored a ledger budget to free_post (real free VRAM measured just
        // after our context came up on a quiescent card), subtracted an INI
        // safety margin for caching-allocator fragmentation, and armed the
        // allocator fence at the result. Three separate footguns lived in it: a
        // card that missed the call kept BudgetState::Unset and then admitted
        // EVERYTHING with a zero reservation; the lookup had to be by UUID
        // because positional `lane(i)` diverges from cfg.devices whenever a
        // visible device is not INI-enabled; and with GPU-split the budget had
        // to be the whole card rather than free_post/N, or one lane's ordinary
        // working set threw over-budget against a fence set at 1/N.
        //
        // None of it has a successor. The arena takes its span from the driver
        // below (see carve_all) and that span IS the budget -- measured, not
        // modelled, per physical card by construction, and impossible to leave
        // unset because a card with no arena serves nothing at all.
    }
    // PCIe topology, logged only now that EVERY enabled card has registered its
    // chain. switch_of()/contention_group_size() answer against the full set from
    // here on, so two GPUs sharing an uplink report the SAME switch id and the
    // SAME contention count — which is what makes the line usable for diagnosing
    // a shared-switch bottleneck.
    {
        auto& topo = foxburrow::PcieTopology::instance();
        for (const auto& e : pcie_topo_log) {
            const auto chain = topo.chain(e.cuda_idx);
            if (!chain.detected) {
                spdlog::info("[pcie-topo] cuda:{} sysfs walk unavailable (bdf='{}') — using "
                             "NVML leaf x{} gen{} switch={}",
                             e.cuda_idx, e.bdf, e.width, e.gen, topo.switch_of(e.cuda_idx));
                continue;
            }
            std::string hops;
            for (const auto& h : chain.hops) {
                if (!hops.empty()) hops += " -> ";
                hops += (h.is_bridge ? "sw:" : "gpu:") + h.bdf
                      + " x" + std::to_string(h.width) + "/gen" + std::to_string(h.gen);
            }
            const int  grp    = topo.contention_group_size(e.cuda_idx);
            const auto shared = topo.shared_uplink_bdf(e.cuda_idx);
            spdlog::info("[pcie-topo] cuda:{} [{}] bottleneck x{} gen{} ({:.2f} GB/s) "
                         "uplink={} contention={}{}",
                         e.cuda_idx, hops, chain.bottleneck_width, chain.bottleneck_gen,
                         chain.bottleneck_width * foxburrow::pcie_lane_gbps(chain.bottleneck_gen),
                         shared.empty() ? std::string("private") : shared, grp,
                         grp > 1 ? " — SHARED, this uplink splits under concurrent load" : "");
        }
    }
    // Carve the VRAM arena, if we own allocation. This must run:
    //   AFTER  Gpus::init, so we know which cards are enabled and how many
    //          lanes each carries;
    //   BEFORE the GpuRunners start, because capture_begin() with
    //          cudaStreamCaptureModeGlobal makes ANY later driver allocation on
    //          ANY thread fatal, and a lane can capture as soon as it runs.
    //
    // In this step the arena serves scratch only -- Transient/Job/Workspace/Pool
    // -- while weights still come from stock. So the carve deliberately does NOT
    // take the whole card: it takes fb_arena_mib and leaves the rest to stock,
    // which keeps a working oracle to compare against and means a sizing mistake
    // degrades to stock rather than failing the job.
    if (fb::FbCudaAllocator::mode() == fb::AllocatorMode::Own) {
        std::vector<int> devs;
        const auto ncards = foxburrow::Gpus::instance().card_count();
        for (std::size_t i = 0; i < ncards; ++i) {
            devs.push_back(foxburrow::Gpus::instance().card(static_cast<int>(i)).cuda_index());
        }
        std::sort(devs.begin(), devs.end());
        devs.erase(std::unique(devs.begin(), devs.end()), devs.end());

        // Auto-size per card. Weights still come from stock in this step, so
        // the arena must leave room for them: it is a fraction of what is free
        // NOW, not a fraction of the card. An explicit fb_arena_mib overrides.
        std::size_t arena_bytes = 0;
        std::size_t auto_reserve_bytes = 0;   // the per-card reserve when auto-sizing (may legitimately be 0)
        bool        auto_size_per_card = false;   // the DECISION, carried on its own: a 0 reserve is not "no auto-size"
        if (ini.defaults.fb_arena_mib > 0) {
            arena_bytes = static_cast<std::size_t>(ini.defaults.fb_arena_mib) << 20;
        } else {
            std::size_t smallest_free = SIZE_MAX, smallest_total = SIZE_MAX;
            for (const int d : devs) {
                std::size_t fr = 0, tot = 0;
                c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(d));
                if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) {
                    smallest_free = std::min(smallest_free, fr);
                    smallest_total = std::min(smallest_total, tot);
                }
                cudaGetLastError();
            }
            if (smallest_free == SIZE_MAX) smallest_free = std::size_t(4) << 30;
            if (smallest_total == SIZE_MAX) smallest_total = smallest_free;
            // What we leave behind depends on WHAT we serve.
            //
            // Serving scratch only, stock still has to hold every checkpoint's
            // weights, so it needs most of the card -- taking 85% there starves
            // it exactly as a fixed 8 GiB carve did, which turned a 24-job churn
            // into 24 failures. That case stays a fraction.
            //
            // Holding weights too, the arena is the only thing placing memory,
            // and what must remain outside it is a roughly CONSTANT set (CUDA
            // context, warmed cuBLAS/cuDNN handles, NVENC sessions) -- so the
            // reserve is an amount, not a fraction. The fraction stranded 15%
            // of every card: 1.9 GiB here, 7.2 GiB on a 48 GiB card, for the
            // same few hundred MiB of real need. Stranded bytes are not free
            // either -- they come straight off the honest pixel ceiling, so the
            // burrow rejects work the card could have run.
            if (ini.defaults.fb_arena_weights) {
                // 0 = PER CARD, sized inside carve_all from that card's own
                // free. The fleet minimum computed above is deliberately not
                // used: it is only correct on a uniform box, and on this one --
                // a 12 GiB 4070S beside a 32 GiB 5090 -- it gave the 5090 a
                // 10,496 MiB arena and stranded 21 GiB, which is why LTX came
                // back cold_infeasible on a card that can hold it several times
                // over. An arena is a property of a card, not of the fleet.
                const std::size_t reserve =
                    static_cast<std::size_t>(std::max(0, ini.defaults.fb_arena_reserve_mib)) << 20;
                // Kept ONLY to size the bands, which are fleet-wide by nature
                // (a band is sized for a typical stage). The arena itself is
                // carved per card inside carve_all -- see auto_reserve.
                // TOTAL-based, matching the per-card carve below: the bands must be sized from
                // the arena the card will ACTUALLY get, and that is now (total - reserve). Sizing
                // them from FREE meant a card sharing its GPU with another process got bands
                // scaled to whatever that process happened to be holding at boot.
                arena_bytes = smallest_total > reserve ? smallest_total - reserve : 0;
                if (arena_bytes > smallest_free) arena_bytes = smallest_free;
                arena_bytes &= ~((std::size_t(256) << 20) - 1);
                auto_reserve_bytes = reserve;
                auto_size_per_card = true;
                spdlog::info("[fb-carve] auto-size: PER CARD (own total - {} MiB reserve, capped "
                             "by own free); bands sized from the fleet minimum total {} MiB "
                             "(free {} MiB)",
                             reserve >> 20, smallest_total >> 20, smallest_free >> 20);
            } else {
                // [defaults] fb_arena_pct -- documented and parsed, but this path
                // had a hardcoded 30 and never read it.
                const int pct = std::clamp(ini.defaults.fb_arena_pct, 1, 100);
                arena_bytes = (smallest_free / 100) * static_cast<std::size_t>(pct);
                arena_bytes &= ~((std::size_t(256) << 20) - 1);
                spdlog::info("[fb-carve] auto-size: smallest free {} MiB x {}% => {} MiB/card "
                             "(scratch-only; stock still holds the weights)",
                             smallest_free >> 20, pct, arena_bytes >> 20);
            }
        }
        if (arena_bytes < (std::size_t(512) << 20)) arena_bytes = std::size_t(512) << 20;

        fb::Arena::CarveRequest req;
        // 0 hands the sizing to carve_all, which asks each card for its own
        // free. Bands below still use arena_bytes, which is the fleet figure.
        // Keyed on the decision, not on the reserve: fb_arena_reserve_mib = 0 is a
        // valid per-card auto-size and used to fall back to the fleet-minimum carve
        // while the log line above still claimed PER CARD.
        req.capacity     = auto_size_per_card ? 0 : arena_bytes;
        req.auto_reserve = auto_reserve_bytes;
        // Bands are LOCALITY HINTS, not budgets. The middle carries the bulk.
        //
        // This follows directly from placement being a bias rather than a
        // fence: anything that overflows its band takes from the middle, so a
        // large middle makes the arena behave as ONE shared pool -- which is
        // what stock does, and what a card with 6.6 GiB of weights and ~3 GiB
        // of scratch on 11.6 GiB physically requires. Sizing the bands
        // generously instead partitions the card and reproduces the failure it
        // was meant to avoid: an early attempt gave weights 2,967 MiB, which an
        // SDXL checkpoint overflows immediately.
        //
        // Each band is sized to the COMMON case so the hot path usually hits it
        // and stays contiguous; the tail spills to the middle and still lands.
        // Deliberately SMALL. Every byte in a band is a byte only one kind of
        // traffic can use; every byte in the middle is a byte anything can use.
        // On a card that is genuinely tight -- 11.6 GiB holding 6.6 GiB of
        // weights and a ~3 GiB 2048^2 decode -- partitioning is what turns
        // "fits" into "OOM", and it is why stock survives loads the arena did
        // not: stock has one pool. Bands exist to keep the COMMON case
        // contiguous, not to reserve capacity, so they are sized for a typical
        // stage and everything else lives in the shared middle.
        // ONE TRANSIENT BAND PER LANE THAT ACTUALLY EXISTS.
        //
        // This was hardcoded to 2 while the fleet runs four. A lane with no band
        // is not a slow lane -- Arena::allocate's Transient case is
        // `if (lane < lanes_.size())`, so lanes 2 and 3 matched nothing, missed
        // the arena entirely and fell through to the STOCK allocator for every
        // scratch allocation they ever made. Half the card's lanes were never
        // using the arena at all, which is also where the OOMs were being thrown
        // from: "96 MiB did NOT fit the arena -- falling through to stock",
        // then CUDACachingAllocator failing against 28 MiB of driver memory on a
        // card whose arena had room.
        //
        // Taken from the configured splits, so it follows the machine rather
        // than a constant somebody has to remember to change. Max across cards:
        // the carve request is shared, and a band too many costs a few hundred
        // MiB of locality hint while a band too few costs correctness.
        {
            std::uint32_t max_splits = 1;
            for (const auto& [uuid, n] : split_by_uuid) {
                (void)uuid;
                max_splits = std::max(max_splits, static_cast<std::uint32_t>(std::max(1, n)));
            }
            req.lanes = max_splits;
            req.lanes_by_device = lanes_by_dev;   // the per-card carve narrows to its own count
        }
        // Lane band cap raised 384 → 1536 MiB. The 384 cap made video decode
        // structurally impossible on the big card: tiled LTX decode allocates
        // 300–1200 MiB per tile, the 5090's four 384 MiB bands could never
        // hold one, every tile fell through to the ~600 MiB stock remainder
        // and OOMed against a carve that had room. arena/24 self-scales
        // (5090 → ~1.3 GiB per lane, 4070S → ~460 MiB); the cap only bounds
        // pathological cards. The Ledger's elastic regions (P3) replace this
        // static split outright.
        req.lane_band    = std::min<std::size_t>(arena_bytes / 24, 1536ull << 20);
        req.job_band     = std::min<std::size_t>(arena_bytes / 48, 192ull << 20);
        req.pool_reserve = std::min<std::size_t>(arena_bytes / 96, 128ull << 20);
        req.workspace    = std::min<std::size_t>(arena_bytes / 96, 128ull << 20);
        // Cards whose pool/weights bands must hold a pinned tagger — see the
        // carve_all floors. The dispatcher knows which pins name a tagger.
        req.tagger_devices = dispatcher.devices_with_pinned_tagger();

        // Pin cacheInfo to a CONSTANT before the first conv runs.
        //
        // cuDNN reads cacheInfo as a budget grant and keeps the largest plan
        // that fits, caching the choice for the process lifetime. Forwarding it
        // to stock means the answer is stock's free pool -- so carving the arena
        // shrinks that pool, cuDNN picks a smaller-workspace algorithm, and the
        // SAME prompt+seed renders slightly different pixels. Observed exactly
        // that: identical composition, differing IDAT, purely because the free
        // pool moved. A constant makes the plan choice independent of arena
        // size, of peer lanes, and of anything else happening on the card.
        // PER CARD (round-6 audit): the ledger reservation above resolves
        // cudnn_workspace_mib through eff_ (a [GPU-<uuid>] override), and
        // this grant is the ONLY figure cuDNN ever sees — handing every
        // card the fleet default let a lowered card's plan exceed its
        // reservation by the override and a raised card strand the
        // difference. Same uuid match as the wiring loop.
        {
            auto& gpus = foxburrow::Gpus::instance();
            for (std::size_t ci = 0; ci < gpus.card_count(); ++ci) {
                const auto& card = gpus.card(static_cast<int>(ci));
                const foxburrow::GpuConfig* gcfg = nullptr;
                for (const auto& c : ini.gpus)
                    if (c.uuid == card.uuid()) { gcfg = &c; break; }
                const int ws_mib = gcfg
                    ? foxburrow::eff_cudnn_workspace_mib(*gcfg, ini.defaults)
                    : ini.defaults.cudnn_workspace_mib;
                fb::FbCudaAllocator::instance().set_workspace_grant(
                    card.cuda_index(),
                    static_cast<std::size_t>(std::max(1, ws_mib)) << 20);
                if (ws_mib != ini.defaults.cudnn_workspace_mib)
                    spdlog::info("[fb-alloc] cuDNN workspace grant on cuda:{} = {} MiB "
                                 "(per-card override)", card.cuda_index(), ws_mib);
            }
        }

        // cacheInfo pins cuDNN only. cuBLAS and cuBLASLt take their workspace
        // from a SEPARATE pair of setters, read by getNewWorkspace() /
        // getNewCUDABlasLtWorkspace() immediately before they allocate. Leave
        // these unpinned and GEMM kernel choice still moves with whatever else
        // is on the card -- which showed up as the same prompt+seed rendering
        // bit-differently while a peer lane ran an H3 job. Both levers have to
        // be constant for a render to be reproducible.
        {
            // A CONSTANT is what reproducibility needs, not a LARGE one. cuBLAS
            // and cuBLASLt were pinned to cudnn_workspace_mib (256 MiB) each,
            // and every lane thread holds both for the process lifetime: 2 GiB
            // on a four-lane video card. PyTorch's own default is 32 MiB, and
            // that is what LLM-scale GEMMs run on everywhere else. Pinning to
            // fb::kBlasWorkspaceBytes keeps kernel choice constant across jobs
            // and peers (the reproducibility argument, intact) while the carve
            // sizes the ws band from the same constant -- which is what lets the
            // lane heaps stay 512 MiB: with 128 MiB heaps every SDXL transient
            // overflowed into the event-gated middle and each miss blocked in
            // cudaEventSynchronize (measured: 4-lane 5090 at 25% util, 12 s
            // denoises against prod's 3-5 s). cuDNN keeps cudnn_workspace_mib.
            const auto ws = fb::kBlasWorkspaceBytes;
            at::cuda::setChosenWorkspaceSize(ws);
            at::cuda::setCUDABlasLtWorkspaceSize(ws);
            spdlog::info("[fb-alloc] workspace grants pinned: cuDNN = {} MiB, "
                         "cuBLAS/cuBLASLt = {} MiB each (constant, not live occupancy)",
                         std::max(1, ini.defaults.cudnn_workspace_mib), ws >> 20);
        }

        fb::FbCudaAllocator::set_serve_weights(ini.defaults.fb_arena_weights);
        fb::FbCudaAllocator::set_use_slots(ini.defaults.fb_arena_slots);
        // P2 admission authority ([defaults] fb_planner = shadow|authority).
        foxburrow::planner_set_authority(ini.defaults.fb_planner == "authority");
        // P6 steps d + D18, UNCONDITIONAL since the demolition: the map
        // serves from the shadow Ledger and the Tracer's per-op accounting
        // mutexes are retired (fb_map_source / fb_tracer deleted with the
        // branches they gated).
        fb::Tracer::instance().set_enabled(false);

        // Keep slot tenancy and ledger residency ONE fact.
        //
        // A slot refill physically overwrites its previous tenant, but the
        // ledger owns residency and never saw an eviction -- so without this it
        // keeps reporting the displaced checkpoint as resident, skips its next
        // load, and runs the job on whatever now occupies those bytes. That is
        // a fully black render, and it is byte-identical every time, so an md5
        // check passes it.
        //
        // A function pointer rather than a std::function so cuda_arena.cpp stays
        // free of foxburrow and libtorch types. This whole bridge disappears
        // when the ledger does: then the slot IS residency.
        // Everything resident and unpinned, so the allocator can evict by NEED
        // rather than by which loader happened to give a component a slot.
        // Policy pins (a config-pinned tagger) are excluded because nothing
        // releases them; a stage pin is excluded because a live forward is
        // reading those bytes right now. Nothing else is protected -- not the
        // family, not the engine, not which cache is holding it.
        fb::set_evictable_lister([](int device,
                                    std::vector<std::pair<std::string, std::size_t>>& out) {
            if (!foxburrow::Gpus::initialised()) return;
            auto& gpus = foxburrow::Gpus::instance();
            for (std::size_t i = 0; i < gpus.card_count(); ++i) {
                auto& card = gpus.card(static_cast<int>(i));
                if (card.cuda_index() != device) continue;
                for (const auto& e : card.residency_snapshot()) {
                    if (e.pinned || e.policy_pinned) continue;
                    // NEVER offer a component that was loaded or used seconds ago:
                    // it is in (or just past) its load->pin window, about to be
                    // forwarded through. The cheapest-cover reclaim prefers the
                    // SMALLEST covering tenant, which made freshly-loaded CLIPs
                    // the prime victim -- measured on the 3-lane prod 5090:
                    // 52 "DISPLACED between load and pin" reloads in 31 jobs,
                    // two escalating to job re-queues. A tenant idle >= 5 s is
                    // genuinely cold; one younger is somebody's working set.
                    if (e.idle_s < 5.0) continue;
                    // TENANT, not label. retire_tenant matches on the tenant,
                    // and a label is not unique -- an SDXL checkpoint's three
                    // components share one. Passing the label matched nothing
                    // and every band-backed component stayed resident: reclaim
                    // only ever freed SDXL's slots, which is precisely the
                    // blindness this hook exists to remove.
                    if (e.tenant.empty()) continue;
                    // PRICE THE RINGS TOO. Evicting a component drops its
                    // module, which destroys its BlockPrefetcher, which hands
                    // back every ring it claimed -- so what this eviction is
                    // WORTH is the residency bytes plus that span, and the
                    // rings are the larger half for a streamed DiT (measured:
                    // 3,744 MiB across four rings on an 11.8 GiB card).
                    //
                    // Reported as one number because reclaim sorts victims by
                    // it and stops once the target is met. Under-reporting made
                    // it take several components when one would have done.
                    std::size_t bytes = e.bytes;
                    if (auto* a = card.arena())
                        bytes += a->ring_bytes_for_tenant(e.tenant);
                    out.emplace_back(e.tenant, bytes);
                }
                return;
            }
        });
        // Vacate-fence stream source: every lane stream on the device, so a
        // vacated slot's granules stay unharvestable until the kernels those
        // streams had enqueued at vacate time have retired (the slot-span
        // unmap-under-kernels context-death class). Duplicates are fine —
        // the arena dedupes; an unsplit card's lanes all report the default
        // stream.
        fb::set_lane_stream_lister([](int device,
                                      std::vector<cudaStream_t>& out) {
            if (!foxburrow::Gpus::initialised()) return;
            auto& gpus = foxburrow::Gpus::instance();
            for (std::size_t i = 0; i < gpus.lane_count(); ++i) {
                auto& lane = gpus.lane(static_cast<int>(i));
                if (lane.card().cuda_index() != device) continue;
                out.push_back(lane.stream().stream());
            }
        });
        fb::set_arena_verify(ini.defaults.arena_verify);
        // The NaN birthplace trace. Off by default: it is a reproducer's tool,
        // not something to charge real traffic for. See config.hpp.
        foxburrow::fp8::set_nan_trace(ini.defaults.fp8_nan_trace,
                                      ini.defaults.fp8_nan_trace_amax);
        if (ini.defaults.fp8_nan_trace)
            spdlog::warn("[fp8-trace] fp8_nan_trace is ON — every promoted linear "
                         "pays whole-tensor reductions for the NaN birthplace trace{}",
                         ini.defaults.fp8_nan_trace_amax
                             ? " (plus per-layer output amax)" : "");
        if (ini.defaults.arena_verify)
            spdlog::warn("[fb-arena] arena_verify is ON but currently a NO-OP: "
                         "the band overlap verify died with the bands and the "
                         "VMM ledger cross-check that replaces it has not been "
                         "written yet (audit finding, WORKING_PLAN log). Do "
                         "not rely on it during the soak.");
        fb::set_slot_evict_hook([](int device, const std::string& tenant) -> bool {
            if (!foxburrow::Gpus::initialised()) return false;
            auto& gpus = foxburrow::Gpus::instance();
            for (std::size_t i = 0; i < gpus.card_count(); ++i) {
                auto& card = gpus.card(static_cast<int>(i));
                if (card.cuda_index() != device) continue;
                // DECLINED and ABSENT are NOT the same thing (root-cause D3).
                // Declined = a live module still points into the bytes; the
                // caller must not touch them. Absent = nothing in the process
                // has any record of them — no tenancy, no unload hook,
                // nothing forwarding — and vetoing that case made an orphaned
                // slot unreclaimable by EVERY rung (plan_reclaim exists
                // precisely to find these; this hook was killing its answer)
                // for the life of the process.
                switch (card.release_tenant_row(tenant)) {
                case foxburrow::Gpu::RowRelease::gone:
                    spdlog::debug("[fb-slot] dev={} retired residency row for "
                                  "displaced tenant {}", device, tenant);
                    return true;
                case foxburrow::Gpu::RowRelease::absent:
                    // ORPHANED SLOT. Nothing holds these bytes; let the caller
                    // reclaim. The slot's own pin count and fresh_unpinned()
                    // guards still apply inside plan_reclaim and evict_tenant
                    // — this does not bypass them. Fix 3 should make this
                    // line NEVER fire; if it does, Fix 3 has a hole and this
                    // names it.
                    spdlog::warn("[fb-slot] dev={} ORPHAN slot tenant '{}' has "
                                 "no residency row — reclaiming",
                                 device, tenant);
                    return true;
                case foxburrow::Gpu::RowRelease::declined:
                    return false;
                }
                return false;
            }
            return false;
        });
        const auto outcomes = fb::FbCudaAllocator::carve_all(req, devs);
        bool carve_failed = false;
        for (const auto& oc : outcomes) {
            if (!oc.ok) {
                // NOT a benign fallback (round-6 audit). An uncarved card has
                // no arena: Gpu::available_bytes() answers SIZE_MAX ("unknown,
                // do not gate"), has_residency() is false so the structural
                // feasibility check is skipped, and the load metric reads it
                // as EMPTY — placement PREFERS the broken card and admits
                // without bound on it, an OOM storm beside healthy siblings.
                // The same condition when configured (fb_allocator=off) is a
                // refused boot above; a runtime carve failure gets the same
                // answer.
                spdlog::error("[fb-carve] device {} FAILED: {} — an uncarved "
                              "card cannot be placed on (admission would be "
                              "unbounded); refusing to start",
                              oc.device, oc.detail);
                carve_failed = true;
            }
        }
        if (carve_failed) {
            // Same teardown as the lint-failure exit: probes are already
            // running and publish into `bus`, an automatic in this scope.
            if (foxburrow::Gpus::initialised()) foxburrow::Gpus::instance().stop_probes();
            foxburrow::CpuMeter::instance().stop();
            return 2;
        }
        // Slot authority reverted to the slot table's own state with the
        // shadow ledger's deletion (WORKING_PLAN 2.11.b): pins land on the
        // slots via residency's pin_tenant propagation, occupancy is
        // occupied(), generation is the slot's own counter. derive-ab had
        // measured the two views identical before the shadow ever took the
        // seat, so this is a return, not a change.
        // Test hook (AFTER carve — the counter lives on the arena): fake the
        // D52 dying-device signal on one card so the poison→offline
        // announcement (and later the quiesce sequence) can be demonstrated
        // without killing real hardware. The reaper picks the counter up
        // within 250 ms and drives go_offline exactly as it would for a
        // genuine deferred-free event error.
        if (const int pd = ini.defaults.fb_simulate_poison_device; pd >= 0) {
            if (auto* a = fb::FbCudaAllocator::instance().arena(pd)) {
                a->debug_poison(1u << 20);
                spdlog::warn("[debug] fb_simulate_poison_device={}: injected "
                             "1 MiB fake quarantine — this card WILL go "
                             "offline; test configs only", pd);
            } else {
                spdlog::warn("[debug] fb_simulate_poison_device={}: no carved "
                             "arena on that device, nothing injected", pd);
            }
        }
    }

    // Preallocate the per-GPU pinned staging rings — each on its GPU's NUMA
    // node — now that Gpus are initialised (nodes known) and before the
    // SchedulerDriver starts the GpuRunners. These fixed buffers are the only
    // pinned host memory in the process; the hot H2D path indexes them
    // lock-free. (The pinned-tagger warm now runs AFTER this block — see
    // warm_pinned_models below — so its load uses the rings too. The
    // diffusion checkpoints that the node-affinity scheduler actually
    // routes are loaded later on the node-bound GpuRunner threads.)
    {
        // Index by PHYSICAL cuda_index, not by logical-lane position: ring_for() is
        // called with real CUDA device indices, and with GPU-split there are more
        // lanes than devices — sizing by lane count made preallocate CUDAGuard a
        // non-existent ordinal (uncaught c10::Error -> std::terminate at startup) and
        // mis-keyed every later ring lookup. Slots for absent devices stay -1 (skipped);
        // split siblings share their card's single ring.
        std::vector<int> device_nodes;
        const auto ngpu = foxburrow::Gpus::instance().card_count();
        for (std::size_t i = 0; i < ngpu; ++i) {
            auto& g = foxburrow::Gpus::instance().card(static_cast<int>(i));
            const int ci = g.cuda_index();
            if (ci < 0) continue;
            if (static_cast<std::size_t>(ci) >= device_nodes.size())
                device_nodes.resize(static_cast<std::size_t>(ci) + 1, -1);
            // Clamp to >=0: a present device must never look like the -1 "absent"
            // sentinel (cpu_numa_node() returns -1 when sysfs is unreadable, which
            // would otherwise silently skip a real card's ring). 0 = "the only node".
            device_nodes[static_cast<std::size_t>(ci)] = std::max(0, g.cpu_numa_node());
        }
        // A staging-ring failure must never take the daemon down — copy_h2d already
        // falls back to pageable copies.
        try {
            foxburrow::PinnedStagingRing::instance().preallocate(device_nodes);
        } catch (const std::exception& e) {
            spdlog::error("PinnedStagingRing::preallocate failed: {} — H2D falls back "
                          "to pageable copies", e.what());
        }
    }

    // Warm the pinned aux models NOW — after the carve and the staging rings,
    // before anything can submit work. Moved out of the Dispatcher ctor: run
    // there (pre-carve) the pinned tagger's weights and retained MemPool
    // landed in STOCK and stayed outside the arena for the process lifetime
    // (2.5 GiB unaccounted on the 5070, mis-reported as FOREIGN DRIFT).
    dispatcher.warm_pinned_models();

    // RE-ANCHOR each card's reserved overhead now that the pinned models are
    // warm: everything startup has cost driver-side — context plus the
    // cubins/cuDNN plans the warmup forwards made the driver materialise —
    // is total − free − carve at this instant. The per-card wiring above
    // stored the pre-warm figure; ratchet up to the measurement so the
    // foreign-fence watchdog charges our own startup to the reserve.
    if (foxburrow::Gpus::initialised()) {
        const auto ncards = foxburrow::Gpus::instance().card_count();
        for (std::size_t ci = 0; ci < ncards; ++ci) {
            auto& g = foxburrow::Gpus::instance().card(static_cast<int>(ci));
            const int d = g.cuda_index();
            if (d < 0) continue;
            const auto* ar = fb::FbCudaAllocator::instance().arena(d);
            // Under lazy decommit our driver-side footprint is COMMITTED
            // physical, not the budget — the same terms the drift watchdog
            // models against.
            std::size_t ours = 0;
            if (ar != nullptr && ar->carved()) {
                const auto st = ar->space_stats();
                // + in_flight + stash: a sibling card's warm thread
                // mid-commit or mid-trim at re-anchor time is ours; missing
                // either inflates this card's ctx-overhead reserve for the
                // whole process lifetime.
                ours = st.committed + st.pool_held + st.in_flight + st.stash;
            }
            std::size_t free_b = 0, total_b = 0;
            if (cudaSetDevice(d) != cudaSuccess ||
                cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                cudaGetLastError();
                continue;
            }
            if (total_b <= free_b + ours) continue;
            const std::size_t measured = total_b - free_b - ours;
            // THIS RUN's measurement only: the persisted high-water is
            // deleted with the reserve model (2.11.c) — a poisoned figure
            // shrinking a boot's budget was incident class 2.
            g.raise_ctx_overhead(measured);
            spdlog::info("gpu[cuda:{}] post-warm reserve re-anchor: {} MiB "
                         "driver-side outside our committed set "
                         "(ctx+cubins+plans), measured fresh this boot",
                         d, measured >> 20);
        }
    }

    // §D/§18 tuning manifest: validate the cross-knob ordering lints at startup so
    // a jointly-invalid operator config (e.g. k_soft >= k_hard, keeper_top_n >
    // prewarm_top_n) is caught here, not as a silent perf cliff at runtime.
    if (auto bad = foxburrow::tuning_manifest().lint()) {
        spdlog::error("[tuning] manifest lint FAILED: {} — refusing to start", *bad);
        // Same reason as the teardown at the end of main: the probes are already
        // running by here (start_nvml_probe ran during per-card wiring) and they
        // publish into `bus`, an automatic in this scope.
        if (foxburrow::Gpus::initialised()) foxburrow::Gpus::instance().stop_probes();
        foxburrow::CpuMeter::instance().stop();
        return EXIT_FAILURE;
    }
    spdlog::info("[tuning] manifest lints OK (keeper_top_n={} prewarm_top_n={} "
                 "k_soft={:.0f}ms k_hard={:.0f}ms fused_max={})",
                 foxburrow::tuning_manifest().keeper_top_n.get(),
                 foxburrow::tuning_manifest().prewarm_top_n.get(),
                 foxburrow::tuning_manifest().k_soft_ms.get(),
                 foxburrow::tuning_manifest().k_hard_ms.get(),
                 foxburrow::tuning_manifest().max_fused_width.get());

    // Fail here, loudly, rather than as capacity drift later: a family missing
    // its defining stage cannot have its lanes counted, and one missing a keep
    // estimate makes every residency decision about it blind. Both are silent
    // at runtime — the symptom is jobs that never get placed.
    foxburrow::FamilyRegistry::instance().validate();

    // (ModelCache::init moved ABOVE the Dispatcher — see there. It used to run
    //  here, ~300 lines after the constructor that eager-loads through it.)
    // Pools exist now: hook the checkpoint-eviction -> pipeline-drop path that
    // the dispatcher could not wire in its own constructor.
    dispatcher.wire_pool_eviction();

    foxburrow::register_all_stage_decomposers();
    foxburrow::DemandTracker::instance().attach(bus);

    foxburrow::WorkQueue::instance().attach(bus);
    // Residency events (ModelLoaded / ModelEvicted) still publish; the object
    // that raises them is the arena's slot table rather than a ledger.
    foxburrow::set_residency_event_bus(&bus);

    // THE RESIDENCY POLICY BLOCK IS GONE, and with it eleven INI knobs.
    //
    // Every one of them tuned a subsystem that no longer exists:
    // defrag_fragmentation_threshold / frag_enabled / frag_min_inactive_mib /
    // frag_min_teardown_interval_s drove the teardown escalation;
    // vram_emptycache_min_reclaim_mib gated a pool reclaim that has nothing to
    // reclaim; vram_prefetch_reserve_mib held back headroom for a prefetch that
    // now allocates from a band; and vram_admission_reject / _defer /
    // _max_defers / _mode configured the admission ladder.
    //
    // They are not being carried forward as accepted-and-ignored, because a
    // knob that silently does nothing is worse than one that is gone: the
    // operator who sets it believes it took effect. The config parser reports
    // them as unknown, which is the honest outcome.
    // Scheduler deny_ops enforcement (auto-route + pin): map atomic-job kinds to
    // their op tag (stage op_tags pass through), then consult per-card gpu_allows_op.
    foxburrow::install_gpu_op_allowed([&dispatcher](int idx, const std::string& op) -> bool {
        static const std::unordered_map<std::string, std::string> kindop = {
            {"tag", "tag"}, {"caption", "vlm_caption"}, {"upscale", "esrgan"},
            {"bgremove", "bgremove"}, {"generate", "unet_sample"}, {"img2img", "unet_sample"}};
        auto it = kindop.find(op);
        const std::string tag = (it != kindop.end()) ? it->second : op;
        // FAIL CLOSED. gpu_config throws out_of_range for an index outside the
        // worker set, and returning true there means "allow every op on a card
        // we cannot identify" — the opposite of what a deny gate is for, and
        // silent. A gate that cannot evaluate must refuse, and say so once.
        try { return foxburrow::gpu_allows_op(dispatcher.gpu_config(idx), tag); }
        catch (const std::exception& e) {
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true))
                spdlog::error("op gate: cannot resolve GPU config for lane {} ({}) — "
                              "denying '{}' and every later unresolvable op. This means "
                              "a lane index escaped the worker set; placement is not "
                              "trustworthy until it is fixed.", idx, e.what(), tag);
            return false;
        }
    });
    foxburrow::set_dispatcher_for_generate(&dispatcher);
    // Shared StageBus for stage handoffs (uses the existing
    // foxburrow::StageBus type from include/foxburrow/stage.hpp).
    foxburrow::StageBus stage_bus;
    foxburrow::WorkQueue::instance().attach_stage_bus(stage_bus);
    // SDXL per-job base context (CPU latents + hires host RGB) is freed by
    // FinalizeStage on success; subscribe the terminal failure/cancel paths
    // so OOM / error / cancel free it too (else one context leaks per failed
    // SDXL job). release() no-ops for non-SDXL / already-freed ids.
    bus.subscribe<foxburrow::JobFailed>([](const foxburrow::JobFailed& ev) {
        foxburrow::sdxl_release_base_context(ev.attempt_id);
    });
    bus.subscribe<foxburrow::JobCancelled>([](const foxburrow::JobCancelled& ev) {
        foxburrow::sdxl_release_base_context(ev.attempt_id);
    });
    // Wire StageBus to the event bus so cross-GPU handoffs publish
    // TransferDone (events.hpp).
    foxburrow::set_stage_bus_event_bus(&bus);
    foxburrow::SchedulerDriver driver(
        bus, stage_bus,
        std::chrono::seconds(ini.scheduler.metadata_ttl_seconds),
        std::chrono::seconds(ini.scheduler.job_stall_deadline_seconds),
        ini.scheduler.cpu_bake_slots,
        ini.scheduler.cpu_load_slots);
    // LoRA bake backend (cpu / gpu / auto). auto → GPU on hosts whose CPU lacks AVX512 (old prod boxes
    // that host-merge at ~20s/LoRA), CPU on AVX512 hosts (Silver). Resolved once here for the whole daemon.
    foxburrow::set_bake_backend(foxburrow::parse_bake_backend(ini.scheduler.bake_backend));
    spdlog::info("lora-bake backend: config='{}' → {}", ini.scheduler.bake_backend,
                 foxburrow::bake_on_gpu() ? "GPU (inline on worker card)" : "CPU (off-GPU bake lane)");
    foxburrow::set_use_predicted_free_ms(ini.scheduler.use_predicted_free_ms);   // §S.3.1 (default off)
    // §U.7 SLA force budgets → urgency broker (no premium > 2 min, no free > 5 min by default).
    foxburrow::broker_instance().set_urgency_budgets(ini.scheduler.urgency_premium_budget_ms,
                                                     ini.scheduler.urgency_free_budget_ms);
    // §7.10.7 micro-batch fusion. Without this the switch could not be turned on
    // at all: BrokerConfig is only default-constructed, so fusion_enabled was
    // stuck false and batch_max / batch_window_ms were unreachable knobs.
    foxburrow::broker_instance().set_fusion_enabled(ini.scheduler.fusion);
    // Point TrafficStats' in_flight/queue_depth columns at the WorkQueue's live
    // job map. Its incremental counters were never wired (on_submit/on_assigned/
    // on_cancelled have no callers), so those fields read a permanent 0 on
    // /capacity, /status and every status_update.
    foxburrow::install_live_occupancy_provider([] {
        std::array<std::pair<std::size_t, std::size_t>, 5> out{};
        const auto live = foxburrow::WorkQueue::instance().live_kind_counts();
        auto put = [&](foxburrow::JobKind k, std::size_t idx) {
            if (auto it = live.find(k); it != live.end())
                out[idx] = {it->second.queued, it->second.in_flight};
        };
        // Index order must match TrafficKind (traffic_stats.hpp).
        put(foxburrow::JobKind::Generate, 0);
        put(foxburrow::JobKind::Upscale,  1);
        put(foxburrow::JobKind::Tag,      2);
        put(foxburrow::JobKind::Bgremove, 3);
        put(foxburrow::JobKind::Caption,  4);
        return out;
    });
    // Request-validation ceiling = the LARGEST max_output_edge any enabled card
    // allows. Anything bigger cannot be produced anywhere on this burrow, so it
    // is rejected at submit; the per-card value gates placement (Scheduler skips
    // a card whose configured edge is smaller than the stage's product). Until
    // this, nothing read the key at all and every request was checked against a
    // hardcoded 8192.
    //
    // Installed ONLY when an INI was actually read. Without one, `ini` is
    // default-constructed and ini.gpus is never populated (--devices does not add
    // entries), so widest==0 fell through to the built-in [defaults] 4096 and
    // SILENTLY narrowed a config-less daemon from the 8192 hard bound — rejecting
    // 4097..8192 px requests that previously ran, in a mode main() calls "a real
    // mode". An operator who supplied no policy gets the hard bound, which is what
    // the ceiling's own comment promises.
    if (have_ini) {
        int widest = 0, widest_in = 0;
        for (const auto& g : ini.gpus) {
            if (!g.enabled) continue;
            widest = std::max(widest, foxburrow::eff_max_output_edge(g, ini.defaults));
            widest_in = std::max(widest_in, foxburrow::eff_max_input_edge(g, ini.defaults));
        }
        if (widest == 0)    widest    = ini.defaults.max_output_edge;   // no enabled cards
        if (widest_in == 0) widest_in = ini.defaults.max_input_edge;
        foxburrow::set_max_output_edge_limit(widest);
        // `max_input_edge` had the same shape of bug as max_output_edge did:
        // documented, parsed from [defaults] and every per-GPU section, with an
        // eff_* resolver — and NO reader anywhere, so decoded uploads had no
        // dimension ceiling at all. Enforced in decode_image_bytes, the single
        // boundary every uploaded image crosses.
        foxburrow::set_max_input_edge_limit(widest_in);
        spdlog::info("http: request input-edge ceiling set to {} px (largest "
                     "max_input_edge across enabled cards)", widest_in);
    }
    if (ini.scheduler.fusion)
        spdlog::info("[scheduler] micro-batch fusion ENABLED — cards with "
                     "batch_max >= 2 will coalesce compatible generates");
    driver.start();
    foxburrow::set_scheduler_driver_instance(&driver);   // §S.6.2 expose pool demand to credit builder
    spdlog::info("WorkQueue + SchedulerDriver wired");
    // Escalation ladder (verifiable at startup): force budgets (stage evicts to run locally) + the stall
    // watchdog (absolute force-fail ceiling). Logged so the applied INI values are confirmable at a glance.
    spdlog::info("[escalation] force budgets: premium={}ms free={}ms | stall-deadline={}s",
                 ini.scheduler.urgency_premium_budget_ms, ini.scheduler.urgency_free_budget_ms,
                 ini.scheduler.job_stall_deadline_seconds);

    // Real hot-reload handler — POST /admin/reload_config invokes this.
    // Re-reads the INI from the original path and applies runtime-safe
    // knobs: PinnedHostCache caps + mirror threshold, scheduler scoring
    // weights. Returns the list of applied keys so the HTTP response
    // can echo them; publishes ConfigReloaded with the same list.
    {
        const std::string ini_path = config_path;
        foxburrow::register_reload_handler([ini_path, &driver, &dispatcher]() {
            (void)driver;
            std::vector<std::string> applied;
            try {
                auto new_ini = foxburrow::load_config_from_ini(ini_path);
                // The four fragmentation knobs that used to be re-applied here
                // are gone with the subsystem they tuned. Nothing about the
                // arena is runtime-tunable by design: its geometry is fixed at
                // carve, and a mid-flight change to a frontier would move
                // addresses that live tensors are already using.
                // The claim-time host-cache gate IS runtime-safe: one atomic
                // read per claim, so an operator can flip the cold policy on a
                // live burrow without a restart.
                if (new_ini.scheduler.cold_claim_refuse != dispatcher.cold_claim_refuse()) {
                    dispatcher.set_cold_policy(new_ini.scheduler.cold_claim_refuse);
                    applied.push_back("scheduler.cold_claim_refuse");
                    spdlog::info("[scheduler] cold_claim_refuse={} (reloaded)",
                                 new_ini.scheduler.cold_claim_refuse);
                }
                // The loader gate's permit count IS runtime-safe: set_permits takes the
                // gate's own mutex and wakes waiters when the cap grows; a shrink only
                // stops NEW acquires until in-flight loads drain. It matters live because
                // a single-permit host never runs a map prefetch or a hint read (a
                // forecast never takes the last permit), so raising it is how the bot's
                // cache map reaches such a host without a restart and its cold storm.
                // The welcome.features advert (hint/cold_model need >= 2) is re-read at
                // the bot's next connect, not here.
                if (new_ini.caches.max_parallel_loads != foxburrow::model_loader_gate().permits()) {
                    foxburrow::model_loader_gate().set_permits(new_ini.caches.max_parallel_loads);
                    applied.push_back("caches.max_parallel_loads");
                    spdlog::info("model loader gate: max {} concurrent disk loads (reloaded)",
                                 foxburrow::model_loader_gate().permits());
                }
                spdlog::info("config reload from '{}': {} key(s) applied",
                             ini_path, applied.size());
            } catch (const std::exception& e) {
                // RETHROW. Swallowing this to a warning made
                // POST /admin/reload_config answer {"status":"ok"} for a config
                // that failed to parse — the operator's only signal that their
                // edit was rejected was a line in a log they were not reading.
                spdlog::warn("config reload failed: {}", e.what());
                throw;
            }
            return applied;
        });
    }

    // THE END-OF-MAIN TEARDOWN, shared by the normal return and the
    // HTTP-server-failed exit below (round-6 audit): driver.start() has
    // already run, so a failed bind must unwind everything the normal path
    // does or static destruction runs over live threads.
    const auto teardown = [&]() {
        driver.stop();
        // Background fp8 weight-cache writes outlive the stage that started
        // them -- 3.2 GB takes a second or two -- and driver.stop() only
        // drains the stages, not their grandchildren. Without this, main()
        // can return and run static destruction over spdlog and the cache's
        // own function-local statics while a writer thread is still using
        // both.
        foxburrow::fp8w::drain();
        // The Gpus collection is a function-local STATIC holding raw pointers
        // to the EventBus, and its per-card NVML/recovery probe threads
        // publish into it on a 5 s tick. Static destruction runs long after
        // this scope, and every static created after Gpus is torn down first
        // — so without this the probes would keep publishing into a
        // destroyed bus for the whole of that. Joined here, with the other
        // bus detaches.
        if (foxburrow::Gpus::initialised()) foxburrow::Gpus::instance().stop_probes();
        // The event reaper dereferences Gpus / the arena / spdlog every
        // 250 ms; a detached copy kept doing so through static destruction.
        // Stop and join it HERE, before the objects it reads go away (the
        // guard's destructor would otherwise do it at scope exit, later).
        g_reaper_stop.store(true, std::memory_order_relaxed);
        if (event_reaper_guard.t.joinable()) event_reaper_guard.t.join();
        quiesce_tasks.join();
        foxburrow::CpuMeter::instance().stop();
        foxburrow::DemandTracker::instance().detach();
        foxburrow::set_residency_event_bus(nullptr);
        foxburrow::set_stage_bus_event_bus(nullptr);
        foxburrow::WorkQueue::instance().detach_stage_bus();
        foxburrow::WorkQueue::instance().detach();
    };

    // A bad [server] address or a port held by a LIVE process throws out of
    // the constructor (std::runtime_error / boost::system_error); uncaught
    // that was a FATAL terminate report and exit 134 for a config problem.
    std::optional<foxburrow::HttpServer> server_opt;
    try {
        server_opt.emplace(dispatcher, bus,
                           static_cast<uint16_t>(port), io_threads,
                           ini.server.api_token,
                           ini.server.address);
    } catch (const std::exception& e) {
        spdlog::error("HTTP server failed to start on {}:{}: {}",
                      ini.server.address, port, e.what());
        teardown();
        return 2;
    }
    foxburrow::HttpServer& server = *server_opt;
    if (ini.server.api_token.empty()) {
        spdlog::warn("foxburrow is running UNAUTHENTICATED — set [server] api_token = "
                     "<secret> in foxburrow.ini to require Bearer / ?apikey= on /api/v1");
    } else {
        spdlog::info("API authentication enabled (token configured)");
    }

    // SIGINT (CTRL+C) / SIGTERM are handled by the crash reporter installed at the
    // top of main — NOT by a separate silent fast-exit handler as they used to be.
    //
    // The old handler printed one line and _Exit(0)'d. That is precisely why
    // Maltose's 2026-07-19 23:45 death was unattributable: an externally-delivered
    // signal was indistinguishable from any other quiet exit, with no record of
    // WHO sent it. The crash reporter writes the signal, the sending pid/uid, the
    // in-flight GPU work and a stack trace to both stderr and foxburrowd.crash.log,
    // then re-raises with the default disposition.
    //
    // The shutdown SEMANTICS are unchanged: it still does NOT drain in-flight work
    // or run the graceful teardown below (that path joins runner/probe threads and
    // can hang or race a live thread — the "futex facility returned an unexpected
    // error" seen under load). Re-raising terminates the process immediately; the
    // OS reaps every thread and the CUDA driver does per-process cleanup. The
    // handler is async-signal-safe throughout (write + backtrace_symbols_fd, no
    // spdlog, no locks), so it cannot deadlock against a logging thread.

    server.run();
    teardown();   // see the lambda above the HttpServer construction
    return 0;
}
