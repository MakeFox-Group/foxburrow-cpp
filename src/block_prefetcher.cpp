#include "foxburrow/cuda_thread.hpp"
#include "foxburrow/failure.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/residency.hpp"
#include "foxburrow/shared_module_guard.hpp"
#include "foxburrow/block_prefetcher.hpp"

#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/stage_bus.hpp"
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
#include <stdexcept>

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
    // (destroyed on whatever thread drops the module's last reference -- one that never entered CUDA among them:
    //  its stream and ring releases need a context current, made so first)
    if (device_.is_cuda()) attach_cuda_thread_or_say(device_.index(), "a block prefetcher's teardown");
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

void BlockPrefetcher::configure_lookahead(torch::nn::Module& block) {
    const auto layout = module_layout(block, dtype_);
    configure_lookahead();
    const auto plan = StageResourcePlanScope::current();
    const auto declared = std::find_if(plan->streaming_layouts.begin(), plan->streaming_layouts.end(),
        [&](const auto& candidate) { return candidate.layout_hash == layout.hash; });
    if (declared == plan->streaming_layouts.end() || declared->entry_bytes < layout.bytes)
        throw std::logic_error("streaming module layout differs from committed representation");
    ring_bytes_[layout.hash] = declared->entry_bytes;
}

void BlockPrefetcher::configure_lookahead()
{
    const auto plan = StageResourcePlanScope::current();
    if (!plan || !plan->complete || !plan->streamed || plan->prefetch_depth < 1)
        throw std::logic_error("block streaming requires a committed prefetch depth");
    lookahead_ = plan->prefetch_depth;

}

void BlockPrefetcher::set_lookahead(int n) {
    const auto plan = StageResourcePlanScope::current();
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
    torch::NoGradGuard no_grad;
    configure_lookahead(block);
    const auto layout = module_layout(block, dtype_);
    auto* arena = fb::FbCudaAllocator::instance().arena(device_.index());
    if (!arena) throw std::logic_error("streaming module has no managed arena");
    const auto depth = static_cast<std::uint32_t>(lookahead_ + 1);
    // (two failures: the ring's memory refused is the card's state at that instant and re-routes as capacity,
    // StreamRingUnfunded; an entry the arena will not hand out is a guard or an abandoned arena, an invariant)
    if (!arena->ensure_ring(ring_owner_, layout.hash, depth, ring_bytes_.at(layout.hash), tenant_))
        throw JobFailure(ErrorReason::StreamRingUnfunded, "committed streaming module ring could not be materialized");
    if (!arena->begin_ring_block(ring_owner_, layout.hash, block_seq_, depth))
        throw std::logic_error("committed streaming module ring entry is unavailable");
    struct RingScope {
        fb::Arena* arena;
        ~RingScope() { arena->end_ring_block(); }
    } ring_scope{arena};
    ++block_seq_;
    fb::LifetimeScope lifetime(fb::Lifetime::Ring);
    allocate_storage_on(block, device_, dtype_, false);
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

void BlockPrefetcher::prefetch_via_loader(std::string_view layout_name,
    std::function<void()> loader) {
    if (!loader) throw std::logic_error("stream loader callback is missing");
    const auto plan = StageResourcePlanScope::current();
    if (!plan || !plan->complete || !plan->streamed || plan->prefetch_depth < 1)
        throw std::logic_error("callback streaming requires a committed resource plan");
    const auto found = std::find_if(plan->streaming_layouts.begin(), plan->streaming_layouts.end(),
        [&](const auto& layout) { return layout.name == layout_name; });
    if (found == plan->streaming_layouts.end() || !found->layout_hash || !found->entry_bytes)
        throw std::logic_error("undeclared streaming callback layout: " + std::string(layout_name));
    configure_lookahead();
    auto* arena = fb::FbCudaAllocator::instance().arena(device_.index());
    if (!arena) throw std::logic_error("streaming callback has no managed arena");
    ring_bytes_[found->layout_hash] = found->entry_bytes;
    const auto depth = static_cast<std::uint32_t>(lookahead_ + 1);
    if (!arena->ensure_ring(ring_owner_, found->layout_hash, depth, found->entry_bytes, tenant_))
        throw JobFailure(ErrorReason::StreamRingUnfunded, "committed streaming ring could not be materialized");
    if (!copy_stream_) {
        c10::cuda::CUDAGuard device_guard(device_);
        copy_stream_ = at::cuda::getStreamFromPool(false, device_.index());
    }
    c10::cuda::CUDAStreamGuard guard(*copy_stream_);
    if (last_compute_ev_ && last_compute_ev_->isCreated()) last_compute_ev_->block(*copy_stream_);
    if (!arena->begin_ring_block(ring_owner_, found->layout_hash, block_seq_, depth))
        throw std::logic_error("committed streaming ring entry is unavailable");
    struct RingScope {
        fb::Arena* arena;
        ~RingScope() { arena->end_ring_block(); }
    } ring_scope{arena};
    ++block_seq_;
    fb::LifetimeScope lifetime(fb::Lifetime::Ring);
    loader();
    at::cuda::CUDAEvent event;
    event.record(*copy_stream_);
    events_.push_back(std::move(event));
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


namespace {
std::shared_ptr<HostBlockSource> resident_block_source(const std::shared_ptr<const Weights>& host,
    const std::vector<StreamedBlockSequence::Block>& blocks, const BlockPrefetcher::KeyMapper& mapper) {
    if (!host) throw std::logic_error("streaming requires prepared host storage");
    std::vector<HostBlockDescriptor> descriptors;
    for (const auto& block : blocks) {
        HostBlockDescriptor descriptor{block.prefix, {}};
        const auto add = [&](auto entries) {
            for (const auto& entry : entries) {
                const auto& value = entry.value();
                if (!value.defined() || !value.numel()) continue;
                const auto module_key = block.prefix + entry.key();
                const auto mapped = mapper ? mapper(module_key) : std::optional<std::string>(module_key);
                if (!mapped) continue;   // (a key the mapper leaves unstreamed, as the prefetcher's copy does)
                const auto* stored = host->get(*mapped);
                if (!stored) throw std::logic_error("streamed block's host tensor missing: " + *mapped);
                descriptor.tensors.push_back({*mapped, *mapped, stored->scalar_type()});
            }
        };
        add(block.module->named_parameters(true)); add(block.module->named_buffers(true));
        descriptors.push_back(std::move(descriptor));
    }
    auto manifest = std::make_shared<HostBlockManifest>(host->label(), *host, descriptors);
    return HostBlockSource::resident(std::move(manifest), host);
}
}

void BlockPrefetcher::retain_host_source(std::shared_ptr<const Weights> source) {
    if (!copy_stream_) throw std::logic_error("host source retained before its copy stream exists");
    at::cuda::CUDAEvent copied;
    copied.record(*copy_stream_);
    host_sources_.push_back({std::move(source), std::move(copied)});
}
void BlockPrefetcher::retire_host_sources(bool wait_all) {
    while (!host_sources_.empty()) {
        if (wait_all) host_sources_.front().copied.synchronize();
        else if (!host_sources_.front().copied.query()) break;
        host_sources_.pop_front();
    }
}

std::shared_ptr<HostBlockSource> keyed_block_source(const std::shared_ptr<const Weights>& host,
                                                    const std::vector<std::string>& prefixes) {
    if (!host || prefixes.empty()) throw std::logic_error("keyed block source requires prepared host storage");
    const auto keys = host->keys();
    const auto& component = host->prefix();
    std::vector<HostBlockDescriptor> descriptors;
    const auto under = [&](const std::string& prefix) {
        HostBlockDescriptor descriptor{prefix, {}};
        for (const auto& key : keys)
            if (key.rfind(prefix, 0) == 0) descriptor.tensors.push_back({key, key, host->get(key)->scalar_type()});
        return descriptor;
    };
    for (const auto& given : prefixes) {
        // A host holds the keys its loader inserted: the file's own (diffusion Qwen3: prefix "model.", keys
        // "model.layers.0. ...") or with the component prefix removed. The given form first, then the stripped.
        auto descriptor = under(given);
        if (descriptor.tensors.empty() && !component.empty() && given.rfind(component, 0) == 0)
            descriptor = under(given.substr(component.size()));
        if (descriptor.tensors.empty())
            throw std::logic_error("keyed block source: no host tensor under " + given + " in " + host->label());
        descriptors.push_back(std::move(descriptor));
    }
    auto manifest = std::make_shared<HostBlockManifest>(host->label(), *host, descriptors);
    return HostBlockSource::resident(std::move(manifest), host);
}

StreamedBlockSequence::StreamedBlockSequence(std::shared_ptr<const Weights> host,
    torch::Device device, c10::ScalarType dtype, std::string tenant,
    std::vector<Block> blocks, BlockPrefetcher::KeyMapper mapper)
    : StreamedBlockSequence(resident_block_source(host, blocks, mapper), device, dtype,
                            std::move(tenant), blocks, mapper) {}

StreamedBlockSequence::StreamedBlockSequence(std::shared_ptr<HostBlockSource> source,
    torch::Device device, c10::ScalarType dtype, std::string tenant,
    std::vector<Block> blocks, BlockPrefetcher::KeyMapper mapper)
    : source_(std::move(source)), device_(device), blocks_(std::move(blocks)), mapper_(std::move(mapper)),
      prefetcher_(device, dtype) {
    if (!source_ || !device_.is_cuda() || source_->manifest().blocks().size() != blocks_.size())
        throw std::logic_error("streamed block sequence requires a matching owned host source and CUDA device");
    for (const auto& block : blocks_) {
        if (!block.module || (block.load && (block.layout_name.empty() || !block.release)))
            throw std::logic_error("streamed block representation is incomplete");
        if (!block.load) for (const auto& entry : block.module->named_buffers())
            if (entry.value().defined() && entry.value().numel())
                throw std::logic_error("buffered streaming block requires an explicit representation loader");
    }
    prefetcher_.set_tenant(tenant);

    prefetcher_.configure_lookahead();
    session_job_ = stage_load_job_id();
    session_stage_ = stage_load_stage_id();
    session_attempt_ = stage_load_attempt_id();
    session_tenant_ = std::move(tenant);
    const auto lane = session_tenant_.rfind(":lane=");
    session_lane_ = lane == std::string::npos ? "shared" : session_tenant_.substr(lane + 6);
    spdlog::info("[stream-session] action=begin job={} stage={} attempt={} cuda={} lane={} owner={} tenant={}",
        session_job_, session_stage_, session_attempt_, device_.index(), session_lane_,
        prefetcher_.ring_owner(), session_tenant_);

}

StreamedBlockSequence::~StreamedBlockSequence() {
    // (first: its host sources' events synchronise and are destroyed below, on whatever thread drops the sequence)
    if (device_.is_cuda()) attach_cuda_thread_or_say(device_.index(), "a streamed block sequence's teardown");
    try { prefetcher_.retire_host_sources(true); }
    catch (...) { source_->retain_after_failed_copy(); }
    // Logical session retirement precedes the prefetcher's fenced ring release.
    // The component guard still protects its mutable shell throughout both.
    spdlog::info("[stream-session] action=end job={} stage={} attempt={} cuda={} lane={} owner={} tenant={}",
        session_job_, session_stage_, session_attempt_, device_.index(), session_lane_,
        prefetcher_.ring_owner(), session_tenant_);
}

StreamedBlockSequence::Block StreamedBlockSequence::exact_tensors(std::string prefix,
    std::shared_ptr<torch::nn::Module> module, std::string layout_name, torch::Device device, const Weights* host,
    const std::string& who) {
    std::vector<std::pair<torch::Tensor, std::string>> tensors;
    const auto same = [](const at::Tensor* source, const at::Tensor& target) {
        return source && source->sizes() == target.sizes() && source->scalar_type() == target.scalar_type();
    };
    const auto collect = [&](auto entries) {
        for (const auto& entry : entries) {
            const auto& target = entry.value();
            if (!target.defined() || !target.numel()) continue;
            if (host && !same(host->get(prefix + entry.key()), target))
                throw std::logic_error(who + " streaming source differs: " + prefix + entry.key());
            tensors.emplace_back(target, prefix + entry.key());
        }
    };
    collect(module->named_parameters(true));
    collect(module->named_buffers(true));
    Block block{std::move(prefix), std::move(module), std::move(layout_name), {}, {}};
    block.load = [tensors, device, same](const Weights& weights) {
        for (const auto& [target, key] : tensors) {
            const auto* source = weights.get(key);
            if (!same(source, target))
                throw std::logic_error("stream block lease differs from its exact representation: " + key);
            bind_inference_tensor(target, transfer_prepared_tensor(*source, device));
        }
    };
    block.release = [tensors] {
        for (const auto& [target, key] : tensors) {
            (void)key;
            bind_inference_tensor(target, fb::meta_like(target));
        }
    };
    return block;
}

void StreamedBlockSequence::load(std::size_t index) {
    auto& block = blocks_.at(index);
    auto weights = source_->resident_weights();
    if (!weights) {
        prefetcher_.retire_host_sources(false);
        if (prefetcher_.retained_host_sources() >= source_->capacity())
            prefetcher_.retire_host_sources(true);
        // The future dies here; only the copy-flight lease retains the slot.
        weights = source_->request(index).get().weights;
    }
    if (!weights) throw std::logic_error("host block source returned no prepared weights");
    prefetcher_.configure_host(weights.get(), mapper_);
    try {
        if (block.load) prefetcher_.prefetch_via_loader(block.layout_name,
            [&] { block.load(*weights); });
        else prefetcher_.prefetch(*block.module, block.prefix);
        if (source_->paged()) prefetcher_.retain_host_source(std::move(weights));
    } catch (...) {
        // A partial copy may have been submitted before the loader failed.
        // No successful completion event means its funded source cannot retire.
        if (source_->paged()) source_->retain_after_failed_copy();
        throw;
    }
}

void StreamedBlockSequence::release(std::size_t index) {
    auto& block = blocks_.at(index);
    record_module_stream(*block.module, device_);
    if (block.release) { block.release(); return; }
    for (auto& entry : block.module->named_parameters()) {
        auto tensor = entry.value();
        if (!tensor.defined() || !tensor.numel() || tensor.is_meta()) continue;
        bind_inference_tensor(tensor, fb::meta_like(tensor));
    }
}

void StreamedBlockSequence::run(std::size_t begin, std::size_t end,
    const std::function<void(std::size_t)>& forward) {
    if (begin > end || end > blocks_.size() || !forward)
        throw std::logic_error("invalid streamed block range");
    if (begin == end) return;
    torch::NoGradGuard no_grad;
    prefetcher_.reset();
    const auto depth = std::min(static_cast<std::size_t>(prefetcher_.lookahead()), end - begin);
    std::size_t submitted = begin;
    try {
        for (; submitted < begin + depth; ++submitted) load(submitted);
        // (the blocks as one plan repeat: run_blocks)
        fb::plan_repeat("blocks", static_cast<std::int64_t>(end - begin), [&](std::int64_t pass) {
            const auto index = begin + static_cast<std::size_t>(pass);
            prefetcher_.wait_for_next();
            forward(index);
            release(index);
            if (submitted < end) { load(submitted); ++submitted; }
        });
    } catch (...) {
        // An interrupted forward can leave prefetched, unconsumed blocks.
        // Retire their copies before dropping bindings; ring destruction also
        // retains the actual compute and copy completion obligations.
        prefetcher_.synchronize();
        for (std::size_t index = begin; index < std::min(end, submitted + 1); ++index)
            release(index);
        throw;
    }
}

void run_blocks(StreamedBlockSequence* session, std::size_t begin, std::size_t end,
                const std::function<void(std::size_t)>& forward) {
    if (session) {
        session->run(begin, end, forward);
        return;
    }
    if (begin > end) throw std::logic_error("invalid block range");
    fb::plan_repeat("blocks", static_cast<std::int64_t>(end - begin),
                    [&](std::int64_t pass) { forward(begin + static_cast<std::size_t>(pass)); });
}

void skip_blocks() {
    fb::plan_repeat("blocks", std::int64_t{0}, [](std::int64_t) {});
}

}  // namespace foxburrow
