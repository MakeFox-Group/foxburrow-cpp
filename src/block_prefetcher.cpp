#include "foxburrow/residency.hpp"
#include "foxburrow/block_prefetcher.hpp"

#include "foxburrow/stage_resource_plan.hpp"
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
#include <atomic>

namespace foxburrow {

namespace {
std::atomic<std::uint64_t> next_ring_owner{1};
}  // namespace

BlockPrefetcher::BlockPrefetcher(torch::Device device, c10::ScalarType inference_dtype)
    : device_(device), dtype_(inference_dtype),
      ring_owner_(next_ring_owner.fetch_add(1, std::memory_order_relaxed)) {}

// Relinquish this owner's rings. The arena keeps their storage references and
// records copy/compute retirement events; destruction never waits for the GPU.
BlockPrefetcher::~BlockPrefetcher() {
    if (!device_.is_cuda() || ring_bytes_.empty()) return;
    auto* arena = fb::FbCudaAllocator::instance().arena(device_.index());
    if (arena == nullptr) return;
    const std::optional<cudaStream_t> copy = copy_stream_
        ? std::optional<cudaStream_t>(copy_stream_->stream()) : std::nullopt;
    for (const auto& [key, bytes] : ring_bytes_) {
        (void)bytes;
        (void)arena->release_ring(ring_owner_, key, copy);
    }
}

void BlockPrefetcher::configure_host(const Weights* host, KeyMapper mapper) {
    TORCH_CHECK(host, "BlockPrefetcher: prepared host source is required");
    host_ = host;
    mapper_ = std::move(mapper);
}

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
    ring_bytes_[lay.hash] = entry;
    if (!arena->ensure_ring(ring_owner_, lay.hash, depth, entry, tenant_)) {
        spdlog::warn("BlockPrefetcher[{}]: no ring for layout 0x{:x} "
                     "({} x {} MiB) — streaming from the bands instead",
                     device_.str(), lay.hash, depth, entry >> 20);
    }
}

void BlockPrefetcher::configure_lookahead(std::size_t block_bytes, int requested)
{
    (void)requested;
    largest_block_bytes_ = std::max(largest_block_bytes_, block_bytes);
    const auto* plan = current_stage_resource_plan();
    if (!plan || !plan->complete || !plan->streamed || plan->prefetch_depth < 1)
        throw std::logic_error("block streaming requires a committed prefetch depth");
    lookahead_ = plan->prefetch_depth;

}

void BlockPrefetcher::set_lookahead(int n) {
    const auto* plan = current_stage_resource_plan();
    if (!plan || !plan->complete || !plan->streamed || n != plan->prefetch_depth)
        throw std::logic_error("block lookahead differs from committed resource plan");
    lookahead_ = n;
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
                // Retry a previously refused claim without surrendering this
                // owner's identity. An existing compatible ring is reused.
                //
                // Both calls validate this owner's layout and in-flight
                // depth. A refused claim leaves the block on ordinary
                // allocations; it never adopts another owner's storage.
                if (arena->ensure_ring(ring_owner_, lay.hash,
                                       static_cast<std::uint32_t>(lookahead_ + 1),
                                       it->second, tenant_)) {
                    // min_depth = the same in-flight window the ensure asked
                    // for: the bracket re-checks it under ITS OWN mu_ hold,
                    // closing the ensure→begin gap with owner retirement.
                    if (arena->begin_ring_block(
                        ring_owner_, lay.hash, block_seq_,
                        static_cast<std::uint32_t>(lookahead_ + 1)))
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
    TORCH_CHECK(host_, "BlockPrefetcher: prepared host source is missing");
    for (auto& entry : block.named_parameters(/*recurse=*/true)) {
        auto& destination = entry.value();
        if (!destination.defined() || destination.numel() == 0) continue;
        const auto full_key = block_prefix + entry.key();
        const auto mapped = mapper_ ? mapper_(full_key) : std::optional<std::string>(full_key);
        if (!mapped) continue;
        const auto* source = host_->get(*mapped);
        TORCH_CHECK(source && source->defined(), "prefetch: missing prepared tensor ", *mapped);
        TORCH_CHECK(source->sizes() == destination.sizes() && source->scalar_type() == destination.scalar_type(),
                    "prefetch: prepared tensor representation differs from module: ", *mapped);
        const auto stream = at::cuda::getCurrentCUDAStream(device_.index());
        PinnedStagingRing::instance().copy_h2d(destination.data_ptr(), source->data_ptr(), source->nbytes(),
                                             stream.stream(), device_.index());
    }
}

void BlockPrefetcher::prefetch(torch::nn::Module& block,
                               const std::string& block_prefix,
                               std::function<void()> post_load_hook)
{
    TORCH_CHECK(host_, "BlockPrefetcher: prepared host source is required");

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
