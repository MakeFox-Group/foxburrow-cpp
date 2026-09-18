# Runtime research notes — 2026-09-18

Scope: findings that directly affect the remaining production-restoration work
in `TODO.txt`. Sources are vendor documentation, upstream implementation, model
repositories, and original papers. These notes do not change the acceptance
criteria in `docs/REQUIREMENTS.md`.

## Immediate recommendations

### Treat every VMM unmap as a cross-stream lifetime boundary

NVIDIA's Xid catalog routes a solo Xid 31 MMU fault to application/CUDA
investigation; repeated faults on one PCI ID add hardware diagnostics, while
faults across GPUs point back to the application/CUDA path. This makes a stale
or prematurely unmapped address the leading software hypothesis, not proof of
bad hardware. [NVIDIA Xid Errors, workflow for Xid 31](https://docs.nvidia.com/deploy/pdf/XID_Errors.pdf)

CUDA requires a free to occur after *every* use, with events or stream ordering
joining uses from other streams before release. A synchronous-looking API call
does not establish that application dependency. The VMM API also requires the
complete mapped range to be unmapped, then the physical handle released, then
the virtual address reservation freed. [CUDA stream-ordered allocation](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html),
[CUDA VMM reference](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__VA.html)

The release gate should therefore keep these invariants explicit:

- Route deallocation by the allocation's recorded device, install that device
  context before querying its events or calling `cuMemUnmap`, and never derive
  the device from the calling thread's current device.
- Record every compute, copy, library, graph-replay, and peer-transfer stream
  that can touch a span. Reclaim may begin only after events from all of them
  have retired. Cancellation drops logical ownership but cannot bypass these
  events.
- Keep the VMM mapping and handle quarantined after an uncertain event query,
  context error, or failed unmap. Reusing its address is less safe than leaking
  it until process exit.
- Log allocation device, current device, VA, mapping generation, last-use
  streams/events, and the reclaim reason at the unmap boundary. That evidence
  discriminates stale-pointer faults from a repeat same-card hardware fault.

Current audit target: `VmmSpace::unmap_or_restore_()` issues `cuMemUnmap`
without installing `VmmSpace::device_` as the current CUDA device, while
`DriverClaim` protects lifetime/capture admission but does not change the CUDA
context. `FbCudaAllocator::emptyCache()` also walks all carved devices without
a per-device guard. Reclaim paths must prove that a surrounding guard always
covers each VMM driver transaction or install the owning-device guard at the
transaction boundary.

This matches PyTorch's allocator contract: allocations and frees are themselves
stream uses, and `recordStream()` prevents reuse until all registered streams
finish. A current upstream defect report also demonstrates the exact class of
multi-GPU failure to guard against: synchronizing a null/default stream while
the wrong device is current, then unmapping VMM pages still used on the owning
device. It is evidence for an audit target, not evidence that Foxburrow has the
same bug. [PyTorch caching allocator source](https://github.com/pytorch/pytorch/blob/main/c10/cuda/CUDACachingAllocator.cpp),
[upstream wrong-device VMM report](https://github.com/pytorch/pytorch/issues/196258)

Do not add a second CUDA memory pool as a quick fix. CUDA mempools can safely
reuse cross-stream frees by following event dependencies, and their release
threshold can avoid operating-system allocation churn, but layering one behind
an independently reclaiming VMM arena would create two authorities over the
same capacity. If the implementation ever changes to a driver mempool, it must
replace the corresponding arena population and expose the pool's used and
reserved counters to the same ledger. [CUDA memory-pool attributes](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MALLOC__ASYNC.html)

### Keep exact SDXL cohorts as the primary 5090 throughput mechanism

Upstream diffusion guidance identifies batching as the way to improve
throughput when one image underutilizes a GPU, at the cost of batch latency and
activation memory. It also uses one generator per image to retain independent
random streams. That supports the current exact-cohort design: shared UNet
forwards, per-member seeds and conditioning, and a bounded collection window.
[Diffusers batch inference](https://huggingface.co/docs/diffusers/main/using-diffusers/batched_inference),
[SDXL pipeline implementation](https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/stable_diffusion_xl/pipeline_stable_diffusion_xl.py)

For the pending 4-wide workload:

- Admit the widest exact cohort that fits, descending 4 -> 3 -> 2 -> 1 from
  one current physical-card snapshot. Cohort identity must include every value
  that changes tensor shape, weights, denoise schedule, precision, or semantics.
- Decode outputs individually or with VAE slicing when a 4-wide VAE activation
  peak would evict useful denoise residency. Upstream VAE slicing exists for
  exactly this multi-image peak and does not alter each image's requested
  denoise path. [Diffusers VAE slicing](https://huggingface.co/docs/diffusers/optimization/memory)
- Use separate nonblocking streams only for work with independent storage and
  admitted combined peaks. CUDA streams express possible concurrency; the
  runtime does not promise kernels will overlap when registers, shared memory,
  or SM occupancy are exhausted. The RTX 5090's compute-capability-12.0 limits
  also differ from data-center Blackwell, including 48 concurrent warps and
  128 KiB shared memory per SM. [CUDA asynchronous execution](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html),
  [Blackwell tuning guide](https://docs.nvidia.com/cuda/archive/13.0.3/blackwell-tuning-guide/index.html)

Thus a single fused 4-wide UNet should be the first acceptance path. Four
independent UNet lanes remain useful only when measurements show they improve
completed images per second without memory pressure or phase interference.

### Restrict CUDA graphs to stable, fully owned executions

CUDA graphs reduce CPU launch overhead, but graph replay requires stable virtual
addresses. Graph memory must remain ordered after all users, and captured
allocations can persist beyond a launch. PyTorch consequently gives captures a
private pool whose high-water mark stays reserved while the graph survives.
[CUDA graph memory nodes](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html),
[PyTorch CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html)

For LTX, retain a graph only under a key covering physical device, exact model
representation, LoRA state, tensor shapes, dtype, scheduler, guidance mode, and
all captured output layouts. Static input/output tensors, graph storage, RNG
state, and the replay stream must share the graph lifetime. Destroy or quarantine
the graph before its addresses can return to general allocation. Do not capture
the path when first-block caching or cancellation can change which kernels run;
the current choice between graph replay and block skipping is sound.

Graphs are a later SDXL optimization. The immediate throughput proof should use
exact batching first because variable geometry and cohort width would multiply
graph pools and strand each pool's high-water memory.

### Preserve H3 and LTX as explicit memory phases

The official H3 deployment material confirms that the text encoder, DiT, and
VAEs are separate components and that consumer-card offload performance is
dominated by repeated transfers. Its 5090 recipe gives the repeatedly executed
DiT blocks different residency treatment from the one-pass text encoder and
decoder. It specifically warns that layerwise VAE decode offload can restream
about 9 GiB for each of 167 decode tiles, while retaining decoder weights turns
decode from a 54–96 second stage into roughly 10 seconds in its measured setup.
[MiniMax H3 deployment and benchmarks](https://docs.sglang.io/cookbook/diffusion/MiniMax/MiniMax-H3)

The production path should therefore remain:

1. Load and execute the H3 text encoder once, publish owned conditioning, wait
   for its streams, then unload it completely.
2. Load the selected pruned/quantized DiT representation and keep the full DiT
   resident for five-second jobs whenever the exact plan fits.
3. Preserve the VAEs across their contiguous encode/decode phases. Tile only
   when activation geometry requires it; never stream decoder weights once per
   tile.
4. Retain exact prompt embeddings as a content-keyed cache when valid, because
   avoiding an entire encoder phase is materially different from streaming it
   faster.

LTX's original design uses a highly compressed video latent representation,
and its reference pipeline defaults to keeping transformer, text encoder, and
VAE on device; it enables CPU offload only on GPUs below 30 GiB. That supports
resident execution on the 5090 and explains why block streaming should lose
unless another admitted stage truly needs the space. [LTX-Video paper](https://arxiv.org/abs/2501.00103),
[official LTX inference pipeline](https://github.com/Lightricks/LTX-Video/blob/main/ltx_video/inference.py)

## Optimizations that require separate semantic approval

Several current techniques are fast because they change the requested
calculation. They cannot be used to make an acceptance number pass silently:

- LTX distilled checkpoints use fewer steps and may remove CFG/STG; they are
  different model variants. [LTX-Video releases](https://github.com/Lightricks/LTX-Video)
- H3 FastH3, sparse attention, step caching, and alternate schedules change
  weights, attention, or denoiser evaluations. The official H3 recipes label
  these separately from the lossless path and bind distilled adapters to their
  exact step and sigma schedule.
- `torch.compile` and CUDA graphs are not automatically numerical no-ops for
  every model. The current H3 reference explicitly leaves compilation disabled
  for its lossless presets because its compiled path changes numerical output.
- FP8/NVFP4 results from another checkpoint do not establish correctness or
  speed for the production W4A8 mixed checkpoint. Representation identity and
  backend must stay in placement, residency, and graph keys.

## What the published numbers do not establish

External H3 measurements mostly use full BF16 weights, multiple GPUs, different
step counts, or different quantized/pruned artifacts. They validate phase and
transfer-cost conclusions, but they neither prove nor disprove Foxburrow's
30-second five-second target for its pruned W4A8 model. Likewise, data-center
Blackwell results do not predict RTX 5090 latency. Only the pending real daemon
workloads on this host can close the performance gates.

Upstream recipes also rely heavily on environment variables. They are research
examples only; any adopted control must be represented through Foxburrow's INI
or API/WebSocket settings.
