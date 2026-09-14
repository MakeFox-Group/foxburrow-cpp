# Stage resource planning progress

Source checkpoint: 2026-09-14. The third accumulated build compiled the SDXL
pipeline, resource planners, preparation, component owners and typed reductions.
Its only reported compiler failure was the separately owned H3 tokenizer cache.
Subsequent shared Linear and SDXL metadata fixes need the next accumulated build.
No production-protocol workload has passed this rewrite yet.

Implemented:

- Stage plans split durable weights, rings and graph storage from private input
  copies, outputs, activations, library scratch, loading scratch and external
  resources. Scalar Job/Stage memory estimates and their overrides are removed;
  a leaf with no executable alternatives is deferred.
- Placement compares current exact residency, shared allocation identities,
  transfers, compute and eviction costs. Committed alternatives carry their own
  retained components, streaming depth, tile geometry and native operator plans.
  Existing input storage is distinct from future destination copies.
- All generation DAGs have CPU source preparation. Shared streamed callbacks use
  named exact layouts and bounded ring brackets; they cannot allocate an
  unbounded sequence of layers outside the selected ring depth.
- SDXL CPU preparation resolves every distinct prompt and image/mask/crop input.
  CLIP encoding publishes immutable conditioning once for both denoise passes.
  Initial-image VAE encoding is a separate independently placed stage.
- SDXL LoRA variants use one funded shared CPU bake. The obsolete GPU-bake setting,
  pending-bake state and mutable SDXL at-output factor paths are removed.
- SDXL FP8 UNet representations are prepared into funded immutable CPU artifacts
  keyed by exact source and quantization policy. Device identities also include
  activation policy. Loaders preserve each tensor's actual dtype and slot layout.
  Dense expansion on cards without FP8 cores separates durable final weights
  from FP32 conversion scratch.
- SDXL denoise plans replay the actual pipeline, sampler and UNet on Meta tensors,
  including CFG, regional/composable conditioning, DeepCache, inpainting and hires.
  Metadata execution does not publish job progress or freeze calibration scalars.
  Resident and native attention-query-tile alternatives share cached geometry.
- SDXL VAE plans enumerate full-frame and tile/batch alternatives with actual
  convolution/attention descriptors and geometry-derived ownership. Execution
  consumes the selected alternative without an independent OOM tile search.
- Meta allocation tracing accounts for aligned tensor storage and optional graph
  best-fit pool retention. Native LayerNorm/GroupNorm and typed reduction hooks
  account for the reviewed installed kernel allocations, including FP64 inpaint.
- Component acquisition uses exact residency identities and completion fences.
  Removed SDXL diagnostic GPU weight hashing and stage-end idle host/source holds.

Remaining production gates:

- Complete the coordinated build and resolve actual daemon/protocol failures.
- Run concurrent production-shaped work on the local host, including LoRA,
  hires/inpaint, alternating models, cancellation and sustained pressure.
- Establish correctness, latency, throughput and unnecessary H2D from real runs.
- SDXL block streaming is still missing; resident and attention-tile alternatives
  do not satisfy the universal streaming requirement by themselves.
- Audit any operator or host allocation discrepancies exposed by real execution;
  source replay alone is not evidence that all admission declarations are exact.

H3, LTX and auxiliary model integration have separate coordinated owners. The
root checklist remains the authority for completed acceptance gates.

First protocol run after the rewrite (2026-09-14):

- The daemon started and completed real SDXL text-encoding stages. The canonical
  278-job workload was stopped after 7 structural errors and 4 interrupted jobs;
  267 jobs were not run. This is a failed integration run, not acceptance.
- Fixed CPU image publications carrying GPU StageBus device tags.
- UNet materialization exposed the prohibition on Meta-to-CUDA set_data.
  The shared inference binding helper now preserves module tensor identities
  while binding prepared physical storage; SDXL and common Linear use it.
- Concurrent CLIP loads exposed weight-slot capacity rounded above the declared
  tensor layout. The allocator owner removed unnecessary 2MiB padding for weight
  slots; streaming rings retain their separate implemented alignment.
- VAE attention now explicitly normalizes its projection input to the contiguous
  layout already represented in its convolution declaration.
- The seventh accumulated build completed compilation, linking and the direct
  StageBus consumption tripwire. Native planning context initialization fixes
  are in the final incremental build; real protocol acceptance remains open.
- Cancellation cleanup now checks terminal state around image/prompt preparation
  and before diagnosing a missing weak metadata publication. This prevents a
  completed checkpoint read from reporting missing metadata after cancellation
  has already released that attempt's ownership. The source needs rebuilding.
- Concurrent component-load telemetry still uses a process-wide allocation delta,
  which can include another lane's allocations. Replace it with component-owned
  allocation accounting before trusting residency-size and H2D cost telemetry.

Second protocol run (`02d379a0bae74a81aca557302593f68b`):

- UNet materialization and concurrent CLIP loading passed their former failure
  points. The canonical workload was stopped after 6 errors, 4 interruptions and
  268 unrun jobs. No completed generation passed acceptance.
- SDXL and LTX workspace commitments were exceeded during ordinary forward
  allocations. Native convolution scratch is present in the SDXL Meta replay.
  The allocator retains every ordinary free behind an event, including storage
  used only by the same lane stream; immediate logical storage reuse represented
  by the replay is currently implemented only for private graph pools. The
  allocator owner is correcting this lifetime mismatch; no family margin was
  added to conceal it.
- SDXL text, denoise and VAE plans now declare the best-fit workspace-pool
  capacity reached by their allocation replay. Native scratch participates in
  that replay, with individual buffers and actual lifetimes. Retained inputs
  remain outside the pool; stage-specific input copies are separately funded.
- RRDB plans now execute the actual prepared-stride network on Meta tensors,
  replacing the previous residual/dense/upsample coefficient arithmetic. Uniform
  tile groups are replayed until the free-size multiset repeats, after which
  identical groups add compute cost without redundant metadata execution.
- Shared convolution metadata now mirrors the installed backend's input memory
  format selection and normalization copy. These changes need the next combined
  build and real workload; the previous failed run remains the latest evidence.

Third protocol run (`ae16eda32c64496ea7fc8c6a1edb8850`, build 11):

- The execution workspace pool and the SDXL/RRDB pool declarations compiled and
  ran through the real daemon. SDXL still failed deterministically on both cards:
  a convolution requested 44,851,216 bytes while the 350,224,384-byte workspace
  commitment had 313,595,392 bytes charged. The run stopped with 3 errors,
  4 interrupted jobs and 271 unrun jobs; generation acceptance remains open.
- The shared attention Meta path declares contiguous BHSD output and synthetic
  normalization copies, while native Flash preserves compatible input views and
  returns a BSHD-backed view. The post-attention transpose consequently has
  different aliasing and allocation behavior. Exact workspace-pool replay needs
  the native allocation sequence; an eager upper bound does not establish the
  same best-fit pool capacity. The shared attention owner is correcting this.
- Installed native GroupNorm, LayerNorm and contiguous SDXL nearest-upsample
  paths were compared with their declarations. Convolution bias is an in-place
  add through a reshaped view and introduces no additional allocation. No extra
  SDXL reserve or arbitrary margin was added.

## Fourth protocol run and VAE replay correction

The build-12 canonical run (`e090e6bed96848d7beca3e4d2cc03ea3`) completed multiple SDXL denoise stages after the shared attention allocation-layout correction. Final VAE decodes then rejected convolution geometry missing from the manually mirrored VAE graph; RRDB planning stopped at the missing installed Meta reflection-padding kernel.

The VAE planner now executes the actual AutoencoderKL and the actual tiled encode/decode wrappers on Meta tensors. Physical execution and planning share latent scaling, nonfinite validation storage, image upload normalization, and final inpaint/pixel conversion. The former manual VAE graph and its unused convolution enumeration are removed. Repeated full tile groups are skipped only after their exact pool capacity, live bytes, and sorted free-size multiset repeat; remaining operation costs are retained and remainder batches still execute.

The reflection-padding Meta boundary now follows the installed CUDA order: contiguous output allocation, then any input-contiguous normalization. These changes await the accumulated build and real daemon workload; they do not constitute a passing production gate.

Build-14 canonical run `242538243fa8417cad121b8924d12c26` completed RealESRGAN index 9 and wrote a 3,660,513-byte PNG (`ef9bc46da3254e98494bd39ed43a2655b829e3cf434ba7e2654ac7003e24329f`). SDXL index 0 passed denoising but its tiled VAE metadata replay reached the next missing installed Meta kernel, `aten::flip`, used by feather-mask reversal. The added boundary follows installed TensorTransformations.cpp: one preserve-format output and no input scratch. This correction awaits the next accumulated build/workload.

Build-15 canonical run `8daf480ca3074225a8426015b65a87c6` again completed the RRDB job. SDXL passed denoising and VAE metadata preparation, then physical tiled decode rejected convolution geometry. The managed CUDA convolution output allocator selected channels-last strides whenever the input channel stride was one; the Meta boundary instead used the upstream suggested format. Those differ for degenerate tile dimensions. CUDA and Meta now share the exact output-stride function. Convolution matching ignores strides only along size-one axes, which cannot change any element address; output layout remains part of plan identity. Failure diagnostics now include requested shapes, strides, precision, convolution arguments, and the selected tile/batch.

Cold stage scoring previously priced arithmetic but assigned no cost to repeated operator calls, favoring tiny tiles with thousands of forwards. Successful real stage observations now seed a per-device effective service-time prior using the fastest observed compute duration per declared operator. Arithmetic and service estimates combine by maximum to avoid counting arithmetic twice. Before any device observation, service cost is explicitly unknown: known transfer/eviction cost is compared first, then fewer unpriced calls, then the nonzero arithmetic estimate. This cold uncertainty policy can choose a tiled stage to avoid model reloads and can choose untiled when movement costs match; it introduces no timing constant or memory margin. These corrections await the next accumulated build and workload.

Build-16 continuation `a116aa112c7346d0a2c9e0747be32b12` completed SDXL indices 0–5, RRDB index 9, and background removal index 17 through the real protocol. Six later errors stopped the run; H3/LTX/Anima still have separate operator/storage defects. SDXL indices 6 and 7 failed after driver physical OOM: the first `cuMemCreate` failure occurs at captured daemon line 45492, followed by native `cuModuleGetFunction` OOM at line 64256 and hundreds of further function-loading failures. A later linspace launch reports its function was not loaded, then cuDNN execution fails. The root kernel-log check found no new Xid in this run. These failures do not erase the completed images, but they leave sustained-pressure acceptance open.

The daemon now records CUDA runtime function registrations from dependency constructors while forwarding the installed registration ABI unchanged. Before the final boot budget measurement, it calls `cudaFuncGetAttributes` on every registered host stub for each physical card, loading native code without launching kernels or uploading models. Unsupported card architectures are counted separately; any other loading error or an incomplete registry aborts startup. Logs report the loaded function count and elapsed time, and the following boot measurement accounts for actual resident code. This follows the explicit-loading mechanism in the [CUDA lazy-loading documentation](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/lazy-loading.html). cuDNN sub-library version checks also run before that measurement. Driver-loaded libraries and future runtime-compiled engines are not covered by the runtime registration inventory; their preparation/accounting remains an explicit limitation to verify, not a claim of complete native coverage. The combined build and next real workload are pending.

Build 17 preloaded 22,438 runtime functions on each card, with no unsupported functions (3.362s on card 0, 0.918s on card 1). The measured native storage reduced the sealed budgets to 28,672 and 13,984MiB. Run `c2332700391445a89e0f7c0f0cce2eda` still reached physical OOM followed by private driver function-loading failures. Runtime function registration does not include the driver loaders used by cuDNN and cuBLASLt.

The next source batch installs native module/library callbacks before CUDA initialization. Callbacks only copy successful load/unload handles and context identities; outside callbacks, boot preparation enumerates their functions and explicitly loads them until no new handles appear. It logs the observed library/module/function counts before capacity is measured. A single boot-owned BLASLt metadata-query handle per physical card replaces implicit handle creation on CPU planner threads. Libraries first created after boot, vendor-private loaders that bypass public callbacks, and context resources outside this inventory remain limits to check against the real workload.

The default build also exposed stale standalone VMM cases. Tests of the deleted driver-free/retained-floor policy are removed; remaining ownership, fence and reuse diagnostics call the current requested-byte `release_idle` API. The mid-granule fence case derives its physical cover from the queried granularity. No compatibility methods were restored, and no standalone diagnostic was run.

The resumed default build 18 passed all targets and the StageBus tripwire. Daemon startup reached its listener at 05:00:06 CDT. The native inventory discovered 501 CUDA libraries; card 0 loaded 25,228 driver functions across 548 context modules, and card 1 loaded 25,096 across 522. Both also loaded the 22,438 runtime-registered functions, with zero unsupported functions. Total loading took 3.044s/1.053s. The measured budgets are now 28,560/13,874MiB, accounting for another 112/110MiB of native storage. These startup results establish inventory operation and build readiness; sustained workload acceptance remains open.

Run 18 (`cc07f8f227fe4cae80e92d9bd5afe54d`) again exhausted physical capacity. About 190MiB of device storage appeared after boot on each card. Card 1's VMM backing remained 34MiB while its driver usage climbed in the same increments as card 0, so VMM granule growth alone cannot explain it. Cumulative host pinning reached 68.8GiB by 05:00:57 and 104.8GiB by 05:01:27, strongly correlating with the per-card growth. The host-memory correction uses pageable model masters and the existing bounded boot-created staging ring instead of per-model driver mappings. This awaits workload proof; the correlation is not a direct measurement of driver page-table bytes.

Native inventory telemetry now reports changed library/module counts and unload totals outside CUDA callbacks, without driver-memory queries or admission effects. The remaining explicit LibTorch pinned allocation was in SDXL's obsolete auxiliary-card ESRGAN branch; the actual stage caller always supplied its already selected local device. That branch, its pinned-hop helper, and its unused auxiliary API fields are removed. No active `.pin_memory()` or `pinned_memory(true)` calls remain in the production source. Ordinary blocking CPU transfers do not request LibTorch pinned destinations. The combined correction still requires a build and real workload.

SDXL's prepared prompt, token, emphasis, image and mask uploads now also use the shared staging boundary, including size conditioning and hires inputs. CPU-to-device dtype conversions occur before that boundary; dense tensor strides are preserved, and the actual Meta replay follows the same destination allocation. Weight materialization for SDXL, RRDB and background removal already consumes the shared prepared-weight loader. This closes the audited SDXL upload bypasses without adding another pinned cache or changing image operations. Source checks passed; the combined build and protocol workload are still pending.

Default build 19 passed. Canonical run `33356e405e68473db913835f10fb892f` completed five jobs, including SDXL, RRDB and background removal, then stopped with six errors. The large host-mapping growth is removed: the remaining driver usage outside VMM backing and external claims rose by only 4MiB on each card. Card 0 reached physical exhaustion at 05:22:42.937, followed by native function-loading and execution errors. Native library handles grew from 501 to 631, but handle counts are not physical code sizes and do not establish that those libraries caused the remaining growth.

The installed driver's page-table allocation path is the leading remaining explanation. NVIDIA documents that VMM access changes update device page tables, and the local driver source uses separate physical pools for that metadata. CUPTI memory activity records describe requested user/library allocations; they do not supply a complete authoritative account of driver instruction storage and local-memory backing. The [NVIDIA allocation discussion](https://forums.developer.nvidia.com/t/global-memory-usage-profiling-and-tracking/279264/6) and [local-memory discussion](https://forums.developer.nvidia.com/t/management-of-global-memory-used-by-kernels/331346/4) explain those omissions. No guessed native reserve or runtime free-memory admission rule has been added. Driver mapping preparation/accounting and another sustained protocol run remain required.

The persistent VA-backing implementation was independently source-reviewed for ownership, permissions and rollback. One permanently charged granule backs read-only aliases across otherwise unmapped reserved addresses; alias flags remain separate from real allocation state. Real mapping replacement grants access before advancing, and reclamation restores the alias before publishing reusable VA. Failed unmaps retain the real handle; failed alias restoration after a successful real unmap releases only the proven-unmapped handle and quarantines that address. Boot prepares all cards before measuring any final budget. This establishes the inspected source invariants, not passing runtime or performance evidence; full-window preparation and additional remap calls must still be measured in the daemon.
