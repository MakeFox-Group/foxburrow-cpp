#include "foxburrow/residency.hpp"
#include "foxburrow/block_prefetcher.hpp"

#include "foxburrow/runtime_tuning.hpp"   // INI prefetch_depth_override (was FOXBURROW_PREFETCH_DEPTH)
#include "foxburrow/cuda_allocator.hpp"   // the arena that owns the ring
#include "foxburrow/module_load.hpp"   // THE shared allocate_storage_on
#include "foxburrow/size_class.hpp"       // module_layout — the ring's key
#include "foxburrow/dtype.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/pinned_staging.hpp"
#include "foxburrow/gpus.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <thread>

namespace foxburrow {

namespace {

}  // namespace

BlockPrefetcher::BlockPrefetcher(torch::Device device, c10::ScalarType inference_dtype)
    : device_(device), dtype_(inference_dtype) {}

// GIVE THE RINGS BACK HERE, and only here.
//
// The prefetcher dies with the module whose blocks it streams -- it is a member
// of the DiT/encoder impl, so the component store dropping that module destroys
// this. At that moment, and at no earlier one, the tensors pointing into these
// ring entries are gone.
//
// That is the whole difference from the reclaim this replaces. A reclaiming
// thread could only ask "is anyone filling this ring right now", which is true
// for the few milliseconds of a block walk and false for the rest of a job --
// so it freed spans a CACHED module was still reading, another family allocated
// over them, and the next job sampled through somebody else's weights. Nan down
// the step ladder and a black PNG at HTTP 200.
//
// Ownership answers the question the flag could not. Without this the rings are
// simply never returned: four of them held 3,744 MiB of an 11.8 GiB card, which
// is what made Flux2 OOM once the unsafe reclaim was removed.
BlockPrefetcher::~BlockPrefetcher() {
    if (!device_.is_cuda() || ring_bytes_.empty()) return;
    auto* arena = fb::FbCudaAllocator::instance().arena(device_.index());
    if (arena == nullptr) return;
    // Retire OUR OWN copy stream before the rings go back. release_ring's
    // vacate fence covers the LANE streams' readers, but the H2D writes into
    // ring entries run on this prefetcher's private copy stream — a torched
    // job can die with a prefetch mid-flight, and an unmapped granule under
    // that copy is the same context-death class. DEADLINE-BOUNDED, never a
    // bare cudaStreamSynchronize (r-dc Q1c / bounded_event_wait doctrine):
    // this destructor runs on the evicting or unwinding thread of exactly
    // the cards that get into trouble, and on a wedged-but-not-errored
    // device (driver starvation — kernels queued for minutes, no sticky
    // error) an unbounded sync here wedges that thread with it, which is
    // the 8-of-9-lanes shape. Event + 2000 ms poll, the same bound every
    // other wait in the tree uses. Outcomes:
    //   fired       — copies landed; release the rings (the normal path).
    //   query error — the DEVICE said the event errored: positive evidence
    //                 of a dying context (the sweep's D52 shape). Release
    //                 anyway, matching the old sync's error arm — queued
    //                 work on a faulted context does not execute, and the
    //                 fence/sweep/abandon chain owns what follows.
    //   create/record failure — NO EVIDENCE either way: we never got to ask
    //                 the stream. This is NOT proof of a dying context —
    //                 event creation fails exactly in the driver-distress
    //                 regime this dtor runs in (the reasoning that makes the
    //                 reap arms keep the slot on ANY degraded vacate
    //                 record), a failed cudaSetDevice above cascades here
    //                 too, and a torch exists to SAVE the card, so the
    //                 queued fills may well still execute. Releasing on no
    //                 evidence is the same bet as releasing unfenced. Treat
    //                 it exactly like the timeout arm: keep the rings. On a
    //                 genuinely dying card the keep costs nothing — abandon
    //                 writes the span off either way.
    //   timeout     — an H2D write may still be IN FLIGHT and no fence
    //                 covers the copy stream (the vacate fence's events
    //                 live on the LANE streams), so releasing would re-open
    //                 the unmap-under-write death class. SKIP the release:
    //                 the rings stay carved and pinned; ensure_ring is
    //                 idempotent, so the next same-layout job adopts them,
    //                 and on a card this wedged the bytes were not coming
    //                 back anyway.
    // RAW device guard, not c10's CUDAGuard: this is a destructor on a card
    // that may be in trouble, and CUDAGuard THROWS on a failed set-device —
    // a terminate() in unwind. Same swallow-and-restore shape as the
    // arena's record_vacate_events_locked_.
    if (copy_stream_.has_value()) {
        int prev = -1;
        if (cudaGetDevice(&prev) != cudaSuccess) { prev = -1; cudaGetLastError(); }
        const int want = static_cast<int>(device_.index());
        if (prev != want && cudaSetDevice(want) != cudaSuccess)
            cudaGetLastError();
        bool timed_out   = false;
        bool no_evidence = false;   // create/record failed: could not measure
        cudaEvent_t e = nullptr;
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming)
            != cudaSuccess) {
            cudaGetLastError();
            e = nullptr;
            no_evidence = true;   // see the outcomes note: keep, don't bet
        } else if (cudaEventRecord(e, copy_stream_->stream())
                   != cudaSuccess) {
            cudaGetLastError();
            no_evidence = true;   // same no-evidence arm
        } else {
            const auto deadline = std::chrono::steady_clock::now()
                                + std::chrono::milliseconds(2000);
            for (;;) {
                const cudaError_t st = cudaEventQuery(e);
                if (st == cudaSuccess) break;
                if (st != cudaErrorNotReady) { cudaGetLastError(); break; }
                if (std::chrono::steady_clock::now() >= deadline) {
                    timed_out = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
        }
        // A failing destroy latches the thread's sticky error — clear it,
        // like every other failure arm in this dtor.
        if (e != nullptr) { (void)cudaEventDestroy(e); cudaGetLastError(); }
        if (prev >= 0 && prev != want && cudaSetDevice(prev) != cudaSuccess)
            cudaGetLastError();
        if (timed_out || no_evidence) {
            spdlog::warn("BlockPrefetcher[{}]: copy-stream drain {} — rings "
                         "NOT released (an in-flight H2D write has no fence; "
                         "the next same-layout job re-adopts them via "
                         "ensure_ring)",
                         device_.str(),
                         timed_out ? "hit the 2000 ms deadline"
                                   : "could not be measured (event "
                                     "create/record failed)");
            return;
        }
    }
    std::size_t freed = 0;
    for (const auto& [key, bytes] : ring_bytes_) {
        (void)bytes;
        freed += arena->release_ring(key);
    }
    if (freed > 0)
        spdlog::info("BlockPrefetcher[{}]: released {} MiB of ring span on drop",
                     device_.str(), freed >> 20);
}

void BlockPrefetcher::configure(std::filesystem::path file, KeyMapper mapper) {
    file_   = std::move(file);
    host_   = nullptr;
    mapper_ = std::move(mapper);
}

void BlockPrefetcher::configure_host(const Weights* host, KeyMapper mapper) {
    // Same mapper, same copy loop, same pinned staging ring -- only the byte
    // source changes. file_ is cleared on purpose: with a master present no
    // file may be touched on the hot path, and an empty path makes that a
    // hard error rather than a silent fallback to disk.
    host_   = host;
    file_.clear();
    mapper_ = std::move(mapper);
}

// ---------------------------------------------------------------------------
// Headroom-capped depth selection.
//
// We pick the depth D in [1..6] with the best bench-derived pipeline gain
// AMONG THE DEPTHS THAT FIT IN MEASURED FREE BYTES. Depth never buys the
// right to displace residents — that was the old eviction-cost formula
// (net(D) = gain − would_need()-as-ms), and it was wrong in the dangerous
// direction: would_need() counts everything reclaimable-without-eviction as
// already 'have', so it answered 0 at job start, every over-headroom depth
// priced as free, and lookahead=6 burst-allocated GiBs in ~100-400 ms. The
// bursts were the trigger amplifier for the backstop's hot-tenant evictions
// (the vacate→unmap context-death class). Genuine shortage is the per-block
// reserve path's job, one block at a time.
//
// pipeline_gain(D) — bench-derived, this fleet (z_image_turbo_bf16 / 1024²
//   / 10-step / PCIe Gen3):
//     • D=1: 0 (no overlap — sequential load + forward)
//     • D=2: ~6 s (full 2-way PCIe/compute overlap, saturates the bus)
//     • D=3+: 0 incremental at bench-sized blocks; scales up for larger
//       blocks (see estimated_pipeline_gain_ms).
// ---------------------------------------------------------------------------

namespace {

// Bench-derived pipeline gain estimate. Keyed to D=2 being the steady-
// state win; D=3+ saturated (CUDA allocator overhead dominates any
// variance-smoothing benefit). Numbers are in ms saved over the
// no-prefetch (D=1) baseline.
double estimated_pipeline_gain_ms(int D, std::size_t block_bytes) {
    // From bench: 5080 went 10.32s with D=2, vs 16.74s baseline (D=1) —
    // 6.4 s saved. 4070S went 17.11s with D=2 vs 28.5s baseline —
    // 11.4 s saved. Take the SMALLER of the two as conservative.
    constexpr double kFullPipelineGainMs = 6000.0;
    if (D <= 1) return 0.0;
    double gain = kFullPipelineGainMs;

    // THE SATURATION POINT IS NOT A CONSTANT -- IT SCALES WITH BLOCK SIZE.
    //
    // This function returned kFullPipelineGainMs flat for every D >= 2, and the
    // scan below keeps a deeper D only when its net is STRICTLY greater. A flat
    // gain therefore made D=2 unbeatable: depth could never exceed 2 no matter
    // how much headroom the card had. The log said so plainly and nobody read
    // it that way -- "lookahead=2 ... headroom=18.3 GiB; INI cap=16".
    //
    // The bench behind the constant was z_image_turbo_bf16 at 1024^2, where a
    // block is small enough that two in flight already cover the gap between
    // one block's transfer and the next block's launch. That premise does not
    // survive a bigger block: H3's bf16 DiT is ~737 MiB per block, 3x the
    // NVFP4 build the streaming path was tuned on, and at that size the copy
    // engine drains its queue before the next request is posted.
    //
    // So scale the extra depth's worth by how much larger this block is than
    // the bench's, and let it asymptote: D=2 keeps the measured win outright,
    // and deeper earns a fraction of it that goes to zero for bench-sized
    // blocks. Headroom and eviction cost still decide in the scan -- this only
    // stops a constant from vetoing the question.
    constexpr double kBenchBlockBytes = 256.0 * 1024 * 1024;   // z-image class
    const double ratio = static_cast<double>(block_bytes) / kBenchBlockBytes;
    if (D > 2 && ratio > 1.0)
        gain += kFullPipelineGainMs * std::min(ratio - 1.0, 3.0)
                                    * (1.0 - 2.0 / static_cast<double>(D));
    return gain;
}

}  // namespace

void BlockPrefetcher::configure_lookahead(torch::nn::Module& loaded_block, int requested)
{
    // EXACT bytes, measured from the DEVICE tensors when the block is
    // actually loaded: every CUDA parameter and buffer at ITS OWN dtype and
    // numel. Correct for any format without knowing the format -- a packed
    // NVFP4 linear contributes its U8 weight + e4m3 scales + fp32 global
    // scale. The is_cuda preference is load-bearing, not belt-and-braces:
    // 'its dense weight, emptied to [0] by the loader, contributes nothing'
    // is only true of loaders that set_data the dense param — the quantised
    // adopt paths leave the full-shape HOST placeholder defined, and
    // counting it measured H3's ~240 MiB streamed block as ~1680 MiB (~7x):
    // a depth decision made against a fiction. When NOTHING is on the device
    // yet (S3/Qwen3/LTX configure before block 0 has ever streamed), fall
    // back to the old all-defined sum — an over-estimate, but the ring claim
    // below must not be skipped for want of a measurement, and the first
    // real measurement this family gets is the streamed load itself.
    std::size_t total = 0;
    std::size_t any_defined = 0;
    for (auto& kv : loaded_block.named_parameters(/*recurse=*/true))
        if (kv.value().defined()) {
            const auto b = static_cast<std::size_t>(kv.value().numel())
                         * kv.value().element_size();
            any_defined += b;
            if (kv.value().is_cuda()) total += b;
        }
    for (auto& kv : loaded_block.named_buffers(/*recurse=*/true))
        if (kv.value().defined()) {
            const auto b = static_cast<std::size_t>(kv.value().numel())
                         * kv.value().element_size();
            any_defined += b;
            if (kv.value().is_cuda()) total += b;
        }
    if (total == 0) total = any_defined;
    configure_lookahead(total, requested);

    // CLAIM THE RING (plan section 1.13). Keyed by the block's LAYOUT, so it is
    // stable across cycles and shared by every block of the same shape, and
    // sized depth+1 x this block's footprint -- the +1 because block k+depth is
    // prefetched while block k is still being read.
    //
    // Engine-agnostic on purpose: this is the prefetcher, not any one family, so
    // whatever streams gets the ring. A failure here is not fatal -- the arena
    // could not place the span -- and the loader falls back to ordinary band
    // allocations, which is slower but correct.
    if (!device_.is_cuda() || largest_block_bytes_ == 0) return;
    auto* arena = fb::FbCudaAllocator::instance().arena(device_.index());
    if (arena == nullptr) return;
    // ONE RING PER BLOCK SHAPE, not one remembered key per prefetcher.
    //
    // configure_lookahead is called once per shape -- Z-Image's S3-DiT has two,
    // context_refiner and noise_refiner -- and this used to assign a single
    // ring_key_, so the SECOND call silently replaced the first. Every block
    // then went into whichever ring won, at entry slots indexed by a shared
    // block_seq_: two different shapes writing over each other's weights, one
    // cycle apart.
    //
    // That is the second half of the black-frame bug and it is NOT the half the
    // Lifetime::Ring guard fixed. The guard stopped a block claiming a weight
    // SLOT; this stops two shapes sharing one RING. Measured on Z-Image bf16 at
    // four lanes: "step=0 v mean=nan", a decode of nan, and a 3,129-byte black
    // 1024x1024 PNG returned at HTTP 200.
    //
    // Each shape is now sized by ITS OWN footprint too. largest_block_bytes_ is
    // the max across shapes and is right for the depth formula (it prices the
    // worst case) but wrong for the entry: it made the smaller shape's ring
    // twice the size it needed, which on an 11 GiB card is memory taken from
    // the thing that was about to need it.
    const auto lay = foxburrow::module_layout(loaded_block, dtype_);
    const auto depth = static_cast<std::uint32_t>(lookahead_ + 1);
    const std::size_t entry = std::max<std::size_t>(lay.bytes, 1);
    if (arena->ensure_ring(lay.hash, depth, entry, tenant_)) {
        ring_bytes_[lay.hash] = entry;
    } else {
        ring_bytes_.erase(lay.hash);
        spdlog::warn("BlockPrefetcher[{}]: no ring for layout 0x{:x} "
                     "({} x {} MiB) — streaming from the bands instead",
                     device_.str(), lay.hash, depth, entry >> 20);
    }
}

void BlockPrefetcher::configure_lookahead(std::size_t block_bytes, int requested)
{
    largest_block_bytes_ = std::max(largest_block_bytes_, block_bytes);

    // Resolution order: INI override ([defaults] prefetch_depth_override) > net-benefit formula.
    if (const int n = runtime_tuning().prefetch_depth_override; n >= 1 && n <= 32) {
        lookahead_ = n;
        spdlog::info("BlockPrefetcher[{}]: lookahead={} (INI override)",
                     device_.str(), lookahead_);
        return;
    }

    if (!device_.is_cuda() || largest_block_bytes_ == 0) {
        lookahead_ = std::max(1, requested);
        return;
    }

    // Headroom the prefetch must NOT consume, so a block landing early cannot
    // take room the in-flight forward is about to need. The tunable that used
    // to size this (vram_prefetch_reserve_mib) is gone with the ledger: it
    // existed because prefetched blocks and stage activations came from one
    // undifferentiated pool, so the only way to keep them apart was to hold
    // bytes back by hand. They are separate bands now -- a ring entry lives
    // inside its model's slot and a transient lives in the lane band -- so the
    // reserve is a locality margin rather than a correctness fence, and a small
    // fixed one is honest where a config knob would imply it still gates.
    constexpr std::size_t kReserveBytes = 512ULL << 20;
    Gpu& card = Gpus::instance().card(device_.index());
    const bool reg = card.has_residency();
    // The arena's own free figure, not a cudaMemGetInfo poll. It is exact --
    // every byte counted is one we handed out -- so the fallback poll below only
    // runs on a card we are not the allocator for.
    std::size_t free_b = 0;
    if (reg && card.available_bytes() != SIZE_MAX) {
        free_b = card.available_bytes();
    } else {
        std::size_t total_b = 0;
        c10::cuda::CUDAGuard g(device_);
        cudaMemGetInfo(&free_b, &total_b);
    }
    const std::size_t headroom = (free_b > kReserveBytes) ? (free_b - kReserveBytes) : 0;

    // Operator's requested upper bound. 0 = no ceiling (let formula pick freely).
    const int max_d = (requested > 0) ? std::min(requested, 6) : 6;

    // Net-benefit scan over the depths that FIT IN REAL FREE BYTES. Walk in
    // increasing order; the first D that exceeds the running max is kept.
    //
    // A depth that does not fit the measured headroom is INFEASIBLE, not
    // merely priced. The old eviction-cost pricing (would_need()-as-ms)
    // answered 0 at job start — would_need counts reclaimable-without-
    // eviction bytes as 'have' — so an over-headroom depth read as free, and
    // lookahead=6 burst-allocated GiBs in ~100-400 ms into a card with no
    // room. Those bursts are what drove the backstop's hot-tenant evictions
    // (the vacate->unmap context-death amplifier). A prefetch depth is a
    // locality optimisation; it never gets to displace residents — the
    // per-block reserve path handles genuine shortage one block at a time.
    // (D=1 is exempt: streaming needs one block in flight to run at all.)
    int best_d = 1;
    double best_net = 0.0;
    std::string best_reason = "D=1 baseline";

    for (int D = 1; D <= max_d; ++D) {
        // Price the CLAIM, not the depth (audit r5 F1): an admitted D
        // carves a ring of (D+1) slot-aligned entries — depth is
        // lookahead+1 (block k+D in flight while block k is read) and
        // ensure_ring aligns each entry up to kSlotAlign — so pricing
        // D*raw under-asked by one block plus alignment. On a packed card
        // the shortfall walked ensure_ring's alloc into the immediate-
        // reclaim hook and market-evicted warm residents for a locality
        // optimisation, the displacement this scan exists to rule out.
        // D=1 stays exempt below: streaming needs one block in flight to
        // run at all, so its 2-entry claim is the one unpriced ask.
        const std::size_t needed = static_cast<std::size_t>(D + 1)
            * fb::align_up(largest_block_bytes_, fb::kSlotAlign);
        if (D > 1 && needed > headroom) break;   // deeper only costs more

        const double gain = estimated_pipeline_gain_ms(D, largest_block_bytes_);
        if (gain > best_net + 1e-3) {   // small epsilon so we DON'T flip on ties
            best_net = gain;
            best_d   = D;
            best_reason = "fits in headroom";
        }
    }

    lookahead_ = best_d;
    spdlog::info("BlockPrefetcher[{}]: lookahead={} (block≈{:.1f} MiB, "
                 "free={:.1f} GiB, reserve={:.1f} GiB, headroom={:.1f} GiB; "
                 "INI cap={}; reason: {})",
                 device_.str(), lookahead_,
                 largest_block_bytes_ / (1024.0 * 1024.0),
                 free_b   / (1024.0 * 1024.0 * 1024.0),
                 kReserveBytes / (1024.0 * 1024.0 * 1024.0),
                 headroom / (1024.0 * 1024.0 * 1024.0),
                 requested > 0 ? std::to_string(requested) : std::string("auto"),
                 best_reason);
}

void BlockPrefetcher::set_lookahead(int n) {
    lookahead_ = std::max(1, n);
}

void BlockPrefetcher::reset() {
    // Drain in-flight events so a new block-group starts with an empty
    // pipeline. Synchronize first (it's cheap when there's nothing to
    // wait on) so we don't keep stale events that point at storage
    // that's about to be reassigned.
    if (!events_.empty()) {
        synchronize();
    }
}

void BlockPrefetcher::synchronize() {
    while (!events_.empty()) {
        events_.front().synchronize();
        events_.pop_front();
    }
}

void BlockPrefetcher::allocate_storage_(torch::nn::Module& block) {
    torch::NoGradGuard ng;

    // Ring lifetime for the whole walk, and the ring ENTRY for this block's
    // sequence number. Between begin/end, every allocation below comes out of
    // that entry at the same offset it used last cycle, so a steady-state
    // streamed forward performs no allocation at all.
    //
    // The scope is RAII because the walk can throw (a shape mismatch, a host
    // allocator failure): leaving ring_filling_ set would send the NEXT
    // component's weights into this component's ring entry.
    struct RingScope {
        fb::Arena* a = nullptr;
        ~RingScope() { if (a != nullptr) a->end_ring_block(); }
    } _ring;
    fb::LifetimeScope _lt(fb::Lifetime::Ring);
    if (device_.is_cuda()) {
        if (auto* arena = fb::FbCudaAllocator::instance().arena(device_.index())) {
            // THIS BLOCK'S OWN LAYOUT decides the ring, computed here rather
            // than remembered. A prefetcher serves every shape its component
            // has, and a single remembered key sent two shapes into one ring.
            const auto lay = foxburrow::module_layout(block, dtype_);
            auto it = ring_bytes_.find(lay.hash);
            if (it != ring_bytes_.end()) {
                // RE-CLAIM, every block. The ring can be released underneath us
                // -- it is idle memory between jobs and the reclaim ladder is
                // entitled to take it (plan section 0.3) -- so asking again is
                // what makes that safe. ensure_ring is idempotent: when the ring
                // is still there this is a lock and a scan over a few entries.
                //
                // GATED on the result (audit r5): a refused ensure — no room
                // to re-carve, or a shallower ownerless leftover holds the
                // key — must not be followed by begin_ring_block, which finds
                // rings by KEY alone and would happily start filling the
                // mismatched leftover (entry reuse inside the in-flight
                // window: torn weights). No ring scope sends this block to
                // the bands, the documented safe direction.
                if (arena->ensure_ring(lay.hash,
                                       static_cast<std::uint32_t>(lookahead_ + 1),
                                       it->second, tenant_)) {
                    // min_depth = the same in-flight window the ensure asked
                    // for: the bracket re-checks it under ITS OWN mu_ hold,
                    // closing the ensure→begin gap a peer's release+re-carve
                    // can race through.
                    arena->begin_ring_block(
                        lay.hash, block_seq_,
                        static_cast<std::uint32_t>(lookahead_ + 1));
                    _ring.a = arena;
                }
            }
        }
    }
    ++block_seq_;

    // THE shared loading path -- this walk used to be a third copy of it.
    //
    // Per-family loaders are how the two black-render bugs happened: Z-Image's
    // private copy opened neither scope, and VAECache opened no tenant scope, so
    // each missed an invariant the shared path had. This one differed only in
    // leaving BUFFER dtypes alone (a RoPE cache built in fp32 stays fp32), which
    // is now the convert_buffers=false argument rather than a reason to keep a
    // separate function.
    //
    // The ring entry opened above is what the storage comes from:
    // allocate_storage_on sees a live ring fill and stands its slot claim down.
    foxburrow::allocate_storage_on(block, device_, dtype_,
                                   /*convert_buffers=*/false);
}

void BlockPrefetcher::issue_copies_(torch::nn::Module& block,
                                    const std::string& block_prefix)
{
    // Per-param: read from the file's pinned host buffer, cudaMemcpyAsync
    // to GPU storage. The CUDAStreamGuard above this scope has redirected
    // the current stream to copy_stream_ so libtorch's at::Tensor::copy_
    // and any aten ops we hit (dtype conversions) all run on copy_stream_.
    std::shared_ptr<SafetensorsFile> fallback;   // opened only if a block needs it
    for (auto& kv : block.named_parameters(/*recurse=*/true)) {
        auto& dst = kv.value();
        if (!dst.defined() || dst.numel() == 0) continue;
        const std::string rel = kv.key();
        const std::string full_relkey = block_prefix + rel;
        auto mapped = mapper_ ? mapper_(full_relkey) : std::optional<std::string>(full_relkey);
        if (!mapped) continue;
        if (host_) {
            // HOST MASTER path: the bag already holds this block at the ready
            // dtype, so the copy is RAM->VRAM with no file touch and no convert.
            const torch::Tensor* ht = host_->get(*mapped);
            if (!ht || !ht->defined()) continue;
            if (ht->nbytes() != dst.nbytes())   // master/module mismatch: a device-side overrun otherwise, and a skip leaves the parameter uninitialised
                throw std::runtime_error("prefetch: " + *mapped + ": host master " + std::to_string(ht->nbytes())
                                         + " B vs module " + std::to_string(dst.nbytes()) + " B");
            const auto stream = at::cuda::getCurrentCUDAStream(device_.index());
            PinnedStagingRing::instance().copy_h2d(dst.data_ptr(), ht->data_ptr(),
                                                   ht->nbytes(), stream.stream(),
                                                   device_.index());
            continue;
        }
        // FALLBACK, no master: open the file for THIS block, read, drop. One
        // open per block rather than per tensor -- opened lazily on the first
        // tensor this block actually needs, released when the loop ends.
        if (!fallback) {
            TORCH_CHECK(!file_.empty(),
                        "BlockPrefetcher: no host master and no fallback path");
            fallback = SafetensorsFile::open(file_);
        }
        auto entry = fallback->get(*mapped);
        if (!entry) continue;
        const auto stream = at::cuda::getCurrentCUDAStream(device_.index());
        // materialize_ready() handles convert and same-dtype identically. The
        // upload is synchronous relative to the fallback's lifetime: the ring
        // copy completes into pinned staging before copy_h2d returns, so the
        // file can be dropped at the end of this call.
        const torch::Tensor& ready = fallback->materialize_ready(*mapped, dst.scalar_type());
        if (ready.nbytes() != dst.nbytes())
            throw std::runtime_error("prefetch: " + *mapped + ": file tensor " + std::to_string(ready.nbytes())
                                     + " B vs module " + std::to_string(dst.nbytes()) + " B");
        PinnedStagingRing::instance().copy_h2d(dst.data_ptr(), ready.data_ptr(),
                                               ready.nbytes(), stream.stream(),
                                               device_.index());
    }
}

void BlockPrefetcher::prefetch(torch::nn::Module& block,
                               const std::string& block_prefix,
                               std::function<void()> post_load_hook)
{
    if (file_.empty() && !host_) return;

    // Lazy stream creation — needs a CUDA context, which only exists
    // after the first CUDAGuard has run on this device.
    if (!copy_stream_.has_value()) {
        c10::cuda::CUDAGuard g(device_);
        copy_stream_ = at::cuda::getStreamFromPool(/*isHighPriority=*/false,
                                                    device_.index());
    }

    // Allocate the block's GPU storage. Doing the alloc on the COPY
    // stream is important — set_data + at::empty submit work to the
    // current stream, and we want subsequent copies (also on copy_stream)
    // to see those allocations as ordered before them.
    c10::cuda::CUDAStreamGuard guard(*copy_stream_);
    // The copy stream waits for the compute stream's last consumed block
    // BEFORE this block's storage (a ring entry the compute stream may
    // still be reading) is touched — see last_compute_ev_. A stream wait,
    // not a host sync; the D-deep overlap is kept.
    if (last_compute_ev_ && last_compute_ev_->isCreated())
        last_compute_ev_->block(*copy_stream_);
    allocate_storage_(block);
    issue_copies_(block, block_prefix);
    if (post_load_hook) post_load_hook();

    // Record an event so the compute side knows when the load is done.
    at::cuda::CUDAEvent ev;
    ev.record(*copy_stream_);
    events_.push_back(std::move(ev));
}

void BlockPrefetcher::prefetch_via_loader(std::function<void()> loader) {
    if (!loader) return;
    // Lazy stream — same shape as the in-class prefetch().
    if (!copy_stream_.has_value()) {
        c10::cuda::CUDAGuard g(device_);
        copy_stream_ = at::cuda::getStreamFromPool(/*isHighPriority=*/false,
                                                    device_.index());
    }
    c10::cuda::CUDAStreamGuard guard(*copy_stream_);
    loader();
    at::cuda::CUDAEvent ev;
    ev.record(*copy_stream_);
    events_.push_back(std::move(ev));
}

void BlockPrefetcher::wait_for_next() {
    if (events_.empty()) return;
    // Make the CURRENT compute stream wait for the front-of-queue event.
    // Note: block(stream) is the cuda-stream-wait-for-event op — submits
    // a wait to the compute stream, doesn't sync the host.
    const auto compute = at::cuda::getCurrentCUDAStream(device_.index());
    events_.front().block(compute);
    events_.pop_front();
    // Mark where the compute stream is now: everything it enqueued so far
    // (the previous blocks' forwards) precedes this point. The NEXT
    // prefetch's ring-entry reuse waits on it (see last_compute_ev_).
    at::cuda::CUDAEvent cev;
    cev.record(compute);
    last_compute_ev_ = std::move(cev);
}

}  // namespace foxburrow
