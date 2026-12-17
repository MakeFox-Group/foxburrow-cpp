#pragma once

#include "foxburrow/weights.hpp"
#include "foxburrow/host_block_source.hpp"

// BlockPrefetcher — multi-slot async stream-ahead for layer-by-layer
// streaming models (Z-Image S3-DiT, Qwen3 text encoder).
//
// The streaming pattern these models use ("load block N, forward block N,
// drop block N, repeat") wastes the PCIe bus during compute and the GPU
// SMs during transfer. With this prefetcher, the next K block weights are
// loaded asynchronously on a dedicated copy CUDA stream while the
// compute stream forwards the current block. cudaEvents synchronize
// "weights ready" before the compute stream actually starts forward on
// that block.
//
// Auto-sized lookahead:
//   At startup the prefetcher measures the largest block's byte
//   footprint (param sizes × inference dtype), queries free VRAM via
//   cudaMemGetInfo, and picks the depth with the best net benefit,
//   leaving vram_prefetch_reserve_bytes() of headroom for activations
//   and the rest of the runtime's working set. Pin it from the INI with
//   `[defaults] prefetch_depth_override` (clamped to [1..32]).
//
// Memory cost: `lookahead × per_block_bytes` of additional resident
// GPU storage relative to non-prefetched streaming. e.g. DiT with
// 325 MiB blocks at depth=3 ≈ 1 GiB extra. Cheap for what it buys.

#include <torch/torch.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAStream.h>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <unordered_map>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace foxburrow {


class BlockPrefetcher {
public:
    using KeyMapper = std::function<std::optional<std::string>(const std::string&)>;

    BlockPrefetcher(torch::Device device, c10::ScalarType inference_dtype);
    ~BlockPrefetcher();

    BlockPrefetcher(const BlockPrefetcher&) = delete;
    BlockPrefetcher& operator=(const BlockPrefetcher&) = delete;

    // Stream blocks from a HOST MASTER. Same mapper, same copy loop; only the
    // byte source changes. This is THE source: these are the largest models in
    // the fleet and the master exists precisely so no per-step read ever goes
    // near a file. A missing key against a present master is a real miss.
    void configure_host(const Weights* host, KeyMapper mapper);

    // Pre-flight: pick a lookahead depth. Resolution order:
    //   1. `[defaults] prefetch_depth_override` (runtime_tuning), clamped to
    //      [1..32]. Wins outright — no VRAM cap applied.
    //   2. Otherwise a net-benefit scan over D in [1 .. min(requested, 6)],
    //      bounded by `floor((free_vram - vram_prefetch_reserve_bytes()) /
    //      block_bytes)`. `requested` (the INI's [defaults]/[GPU-...]
    //      prefetch_depth, resolved by the dispatcher) is an UPPER BOUND only,
    //      never a value: the estimated pipeline gain saturates around D=2, so
    //      `prefetch_depth = 4` typically still yields 2. `requested == 0`
    //      means "no ceiling beyond the built-in 6".
    //
    // The reserve is vram_prefetch_reserve_bytes() — 512 MiB by default, set by
    // `[defaults] vram_prefetch_reserve_mib`. (This block previously documented
    // a FOXBURROW_PREFETCH_DEPTH env var that is not read anywhere, `requested`
    // as a value rather than a ceiling, and 2 GiB / 3 GiB reserves that no
    // longer exist.)
    // May be called more than once with different sample blocks; the
    // largest seen block_bytes wins (covers the worst-case slot size).
    // Pure read; no GPU allocation.
    // `block_bytes` is the EXACT resident size of one loaded block — ask the
    // model for it (e.g. H3DiTBlockImpl::vram_bytes()), which measures its own
    // tensors at their own dtypes. The prefetcher does not inspect modules: it
    // used to walk one and project every float parameter onto an inference
    // dtype, which for a quantised block described a layout that never runs.
    void configure_lookahead(std::size_t block_bytes, int requested = 0);

    // Convenience for callers whose block is already loaded: measures the
    // module's own tensors at their own dtypes. Same rule as the byte overload
    // -- only meaningful once the weights are actually there.
    void configure_lookahead(torch::nn::Module& loaded_block, int requested = 0);

    // Name the component whose blocks this prefetcher streams, so the rings it
    // claims are attributable instead of anonymous standing reservations.
    //
    // Must be the SAME string residency files the component under --
    // component_tenant(label, subkind) -- because that is what reclaim matches
    // on when it prices a victim. Set it BEFORE the first block loads; rings are
    // claimed lazily on the first configure_lookahead and a ring that is
    // anonymous when carved adopts the name on the next call, but until then it
    // is invisible to the accounting.
    //
    // Optional. Empty leaves the rings unattributed, which is the pre-existing
    // behaviour and costs only accuracy in what an eviction is worth.
    void set_tenant(std::string t) { tenant_ = std::move(t); }

    std::uint64_t ring_owner() const noexcept { return ring_owner_; }
    int  lookahead() const { return lookahead_; }
    void set_lookahead(int n);   // manual override (mostly for benching)

    // Reset prefetch state when switching block groups (e.g. moving
    // from context_refiner.* to layers.*). Drains any in-flight cuda
    // events so the new group starts with an empty pipeline.
    void reset();

    // Issue an async load: allocate fresh GPU storage on each of `block`'s
    // params (sized for the dtype), then queue cudaMemcpyAsync from the
    // file's pinned host buffer on the copy stream. Records a cudaEvent
    // so a later wait_for() knows when the load is complete.
    //
    // The `block_prefix` is the per-block path component (e.g.
    // "layers.5." or "context_refiner.0.") — the mapper composes it
    // with each relative param name to produce the full file key.
    //
    // After calling this, the host thread can safely move on to compute
    // OTHER blocks; the load proceeds in parallel on the copy stream.
    //
    // `post_load_hook` (optional): runs on the copy stream AFTER the
    // generic per-param copies and BEFORE the cudaEvent is recorded.
    // Work submitted by the hook is sequenced into the same copy stream
    // as the bf16 copies, so it overlaps with prior-block compute on
    // the compute stream instead of stalling it after wait_for_next().
    // (MXFP8 install used to live here; removed 2026-05-22 along with
    // the rest of MXFP8 support.)
    void prefetch(torch::nn::Module& block,
                  const std::string& block_prefix,
                  std::function<void()> post_load_hook = {});

    // Callback variant — for callers with custom per-tensor load logic
    // (e.g. Qwen3's FP8/NVFP4 dispatch that needs per-param dtype
    // conversion or special-cased dequant). The prefetcher sets up the
    // copy stream + records an event around `loader`; the loader runs
    // on the copy stream's current CUDA context and is responsible for
    // its own GPU allocations + cudaMemcpyAsync calls.
    //
    // IMPORTANT: `loader` must NOT call cudaStreamSynchronize. The
    // prefetcher's event records when its host-submitted work
    // completes; if the loader blocks the host, the whole point of
    // prefetching is gone.
    void prefetch_via_loader(std::string_view layout_name, std::function<void()> loader);

    // Make the current compute stream wait until the OLDEST queued
    // prefetch completes. Pops it from the queue. Call this once per
    // forward iteration, just before `block.forward(...)`.
    void wait_for_next();

    // Block until ALL pending prefetches complete. Used at end-of-group
    // cleanup if the caller wants synchronous-looking behavior.
    void synchronize();
    void retain_host_source(std::shared_ptr<const Weights> source);
    void retire_host_sources(bool wait_all);
    std::size_t retained_host_sources() const noexcept { return host_sources_.size(); }

private:
    void allocate_storage_(torch::nn::Module& block);
    void issue_copies_(torch::nn::Module& block, const std::string& block_prefix);

    torch::Device      device_;
    c10::ScalarType    dtype_;
    const Weights*        host_ = nullptr;
    struct HostFlight {
        std::shared_ptr<const Weights> source;
        at::cuda::CUDAEvent copied;
    };
    std::deque<HostFlight> host_sources_;
    KeyMapper          mapper_;
    int                lookahead_ = 2;

    // THE RING (plan section 1.13). Streaming is an allocator property, not an
    // engine feature: the window of in-flight blocks is depth x max_block_bytes
    // of fixed sub-slots in the arena, indexed by block sequence, so the same
    // block index always lands on the same bytes.
    //
    // Before this, allocate_storage_ called at::empty per parameter per block:
    // a streaming LTX forward is 5,664 weight allocations and 5,664 frees, and
    // over a job ~283,000 alloc/free pairs -- freed OUT OF ORDER by construction
    // (block k+2 is allocated before block k is freed) and on a different stream
    // from the one that reads them. The ring makes that zero allocations after
    // the first cycle and gives the streamed footprint an exact figure that
    // admission can use.
    //
    // ONE ENTRY PER BLOCK SHAPE: layout hash -> that shape's entry bytes.
    //
    // This was a single ring_key_, which was wrong for any component with more
    // than one block shape -- Z-Image's S3-DiT has two (context_refiner and
    // noise_refiner), configure_lookahead is called once per shape, and the
    // second call overwrote the first. Both shapes then streamed into ONE ring,
    // at entry indices from a shared counter, overwriting each other's weights
    // one cycle apart. It rendered a fully black image at HTTP 200.
    //
    // A layout hash is stable across cycles and shared by every block of the
    // same shape, so it is the right key; there just has to be one per shape.
    // The map retains requested shapes after allocation refusal so later
    // blocks can retry, and so destruction relinquishes every acquired ring.
    // The owner ID distinguishes independent prefetchers with equal layouts.
    //
    // Keyed as the underlying integer type so this header pulls in no allocator
    // dependency.
    std::string        tenant_;   // component these rings belong to; may be empty
    const std::uint64_t ring_owner_;
    std::unordered_map<std::uint64_t, std::size_t> ring_bytes_;
    std::uint64_t      block_seq_ = 0;
    std::optional<at::cuda::CUDAStream> copy_stream_;  // lazy: needs a CUDA context
    std::deque<at::cuda::CUDAEvent> events_;  // FIFO of in-flight loads
    // COMPUTE -> COPY FENCE (round-6 audit). The ring has D+1 entries and
    // prefetch(i+D) lands in the entry forward(i-1) reads. The only ordering
    // was HOST order: the copy stream is free-running while the compute
    // stream is serial, so whenever compute per block exceeded copy per
    // block for a few blocks (high-res attention, a peer lane's SM
    // contention) the copy stream ran > D blocks ahead and overwrote weights
    // still being read — torn blocks, NaN/black frames at HTTP 200, healed
    // by any host sync (the "correct with probes on, NaN with them off"
    // symptom). wait_for_next() records this on the compute stream AFTER
    // the compute stream has been ordered behind the block it is about to
    // run; prefetch() makes the copy stream wait on it before it touches
    // storage. Also covers the pre-prime loop at each group start (the
    // previous group's last forwards are what the event stands behind).
    std::optional<at::cuda::CUDAEvent> last_compute_ev_;
};


// Executes an admitted range of blocks with the shared ring allocator. The
// immutable source remains owned until every queued upload has retired. A
// custom representation can supply its exact loader/release pair; dense
// parameter-only modules use the ordinary prefix-based loader.
class StreamedBlockSequence {
public:
    struct Block {
        std::string prefix;
        std::shared_ptr<torch::nn::Module> module;
        std::string layout_name;
        std::function<void(const Weights&)> load;
        std::function<void()> release;
    };
    // A block bound tensor by tensor from an exact host representation (every parameter and buffer under its
    // own name, same shape and dtype): its load binds each, its release puts back Meta tensors of the same
    // strides. `host`, when given, is checked now (`who` names the model in the error).
    static Block exact_tensors(std::string prefix, std::shared_ptr<torch::nn::Module> module,
                               std::string layout_name, torch::Device device, const Weights* host,
                               const std::string& who);
    // `mapper`: a module key's host key (BlockPrefetcher::configure_host's), for blocks loaded by prefix
    // whose host names differ from the module's (Z-Image's); empty, the same names.
    StreamedBlockSequence(std::shared_ptr<const Weights> host, torch::Device device,
                         c10::ScalarType dtype, std::string tenant,
                         std::vector<Block> blocks, BlockPrefetcher::KeyMapper mapper = {});
    StreamedBlockSequence(std::shared_ptr<HostBlockSource> source, torch::Device device,
                         c10::ScalarType dtype, std::string tenant,
                         std::vector<Block> blocks, BlockPrefetcher::KeyMapper mapper = {});
    ~StreamedBlockSequence();
    void run(std::size_t begin, std::size_t end,
             const std::function<void(std::size_t)>& forward);
private:
    void load(std::size_t index);
    void release(std::size_t index);
    std::shared_ptr<HostBlockSource> source_;
    torch::Device device_;
    std::vector<Block> blocks_;
    BlockPrefetcher::KeyMapper mapper_;
    BlockPrefetcher prefetcher_;
    std::string session_job_, session_stage_, session_tenant_, session_lane_;
    std::uint64_t session_attempt_ = 0;
};

// A resident host source whose block i is every host tensor under prefixes[i] (a file key, or the host's
// stripped form): for streamed blocks whose loader reads the host by name in the file's own representation
// (packed or quantised tensors the module's parameters do not mirror). Throws when a block has no tensor.
std::shared_ptr<HostBlockSource> keyed_block_source(const std::shared_ptr<const Weights>& host,
                                                    const std::vector<std::string>& prefixes);

// Runs forward(index) for every index in [begin, end): through `session` (weights streamed block by block)
// when there is one, else directly. Either way the blocks are one plan repeat (fb::plan_repeat, kind Kept):
// a plan trace records every block, the template compiler stores alike blocks once (a transformer's
// layers: the first and last, or a block with a LoRA of its own, differ and are kept apart or make the
// stack exact), and a template's replay runs a few of them and counts the rest.
void run_blocks(StreamedBlockSequence* session, std::size_t begin, std::size_t end,
                const std::function<void(std::size_t)>& forward);

}  // namespace foxburrow
