# Execution lifetime implementation

Checkpoint 2026-09-13. Source changes only; no build or workload has run. The
production-readiness checklist remains open until its stated evidence exists.

Implemented in this batch:

- Graph creation and retirement use the physical arena's driver claim. Capture,
  synchronization and replay hold its reentrant device-abandonment claim.
  Sessions and streams retire through the arena's preallocated deferred queue;
  failed graph or stream release preserves ownership and poisons the device.
- A deferred warmed graph can be adopted by another execution lane. Active
  capture remains within one capture-stream callback, which closes it before
  returning or unwinding. The replaced global graph and stream queues are gone.
- StageBus performs CUDA operations and resource destruction outside its mutex.
  Consumers require an already published dependency instead of waiting ten
  minutes on a GPU lane. Publication generations restrict failed-copy rollback
  to the actual source publication; cancellation cannot recreate a removed slot.
- Input snapshots retain actual tensors for admission without consuming them.
  Retry-cache entries override the bus snapshot. Cache nodes are allocated
  before consuming an input, avoiding loss if a later hash-map insertion fails.
- Same-card retry inputs register the new consumer stream. Transfer failure
  waits both participating streams while owning source, contiguous scratch and
  destination, marking uncertain completion before those owners unwind.
- Retry publication moves after the previous runner's completion barrier,
  resource-claim release and lane readiness. The same Stage can no longer become
  Ready while its previous executor still unwinds. Observer failure cannot
  discard a prepared final result before WorkQueue installs it.
- Runners install the selected resource plan. Owned task groups and joined
  helper pools propagate both immutable execution identity and that plan.
  Partial helper-thread creation joins launched workers before destroying their
  shared state.
- Encoder initialization, submission and completion use the same physical
  device-abandonment protection as deferred teardown.

Remaining implementation in this area:

- Complete convolution geometry enumeration for every family against the new
  managed planning/execution boundary described below.
- Complete ordinary BLAS persistent-workspace sharing and enumerate native
  NVFP4 M/N/K geometry in every relevant stage declaration.
- Complete graph private-pool/static-I/O resource declarations and sharing.
- Resolve opaque NVENC session/internal allocations. Input surfaces are explicit
  physical charges; their byte count does not include driver-owned session data.
- Audit general shared-module event destruction against the new device gate;
  its existing park/probe path still has an allocation-dependent quarantine.
- Build the accumulated implementation, then prove cancellation, retry, graph
  reuse, transfers and concurrent operation through the real local workload.

## Managed convolution plans

The new convolution_plan interface accepts payload-free geometry, dtype and
storage strides. It builds a cuDNN operation graph, filters engine numerical
properties, finalizes a fitting executable and queries that executable's actual
workspace size before allocating outputs or scratch. The selected metadata is
shared across identical preparation requests and retained by stage plans.

Runtime CUDA convolution and transposed convolution use that same interface.
A complete stage declaration must contain each executed geometry. There is no
allocation-driven algorithm fallback. Each host execution thread gets a native
descriptor reconstructed from the selected plan serialization, since cuDNN does
not guarantee concurrent use of every execution-plan engine. Output allocation
ownership retains the executable metadata through actual stream completion;
retirement uses the physical device's deferred driver gate.

The API contract was checked against the installed cuDNN 9.25 headers, NVIDIA's
[backend descriptor documentation](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-graph-library.html)
and the installed dependency revision's
[convolution implementation](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/cudnn/Conv_v8.cpp).
This is source-level integration, not runtime validation. Geometry enumeration,
library compatibility, strict-plan coverage, selected-kernel correctness and
performance still need the real daemon build/workload gate.

Per-stage CPU source preparation now attaches typed PreparedHostStorage to its
target stage. The runner retains an independent owner until stream completion.
Cancellation clears the stage's reference; uncertain completion uses the source
bundle's preallocated self-retention field so failure cannot release RAM still
being read by H2D. A healthy retry keeps the preparation for its next attempt.

Native NVFP4 now has a payload-free prepare_linear interface. It selects and
validates a cuBLASLt algorithm before activation quantization, output or scratch
allocation, retains the exact algorithm in the stage plan, and allocates only
its queried workspace through the managed allocator. The previous borrowed
full-size per-stream Lt workspace and launch-time heuristic selection are
removed from this path. Complete stage declarations require the exact native
M/N/K and bias variant. Family enumeration and numerical/workload validation
remain required; no changed library call has been executed yet.

## Auxiliary execution and cost observations

Standalone upscaling now has a CPU image/model preparation stage and an
independently placed GPU stage. Its host master is converted once to final
FP16/NHWC storage; device materialization allocates those exact strides and
uploads directly. An explicitly requested missing upscaler fails without
substituting another model. GPU cache access requires the source owner retained
in the committed stage plan.

RRDB alternatives enumerate full-image and tiled/batched execution from actual
weight shapes and request geometry. Native convolution choices and workspace
sizes are queried before execution; weight declarations include tensor-layout
alignment. Scoped, in-place residual and activation updates remove overlapping
intermediates whose values are no longer needed. The common execution helper
uses the committed tile choice; its separate byte polling, make-room call,
constant-factor sizing and internal tile reselection are removed from this path.
The planner retains only the latest immutable geometry per device, while active
stages retain their selected plans. Cached metadata does not retain host source
owners. An abandoned device cannot be restarted inside this process; the daemon must
restart, so native plan metadata never crosses a recreated device context.

The flat-output heuristic and whole-image standard-deviation reductions are
removed: a flat image does not establish corruption. Non-finite validation uses
one int32 device flag with the existing scan kernel, extended to float32,
without a full-image mask or variable reduction workspace.

Successful runner completion feeds the selected plan's cost learner only after
its CUDA stream completes. The observed duration excludes measured component
loads and StageBus transfer time, includes the final completion wait, and
retains CPU submission and real concurrent execution overhead. This is wall
service time under observed load, not isolated device-kernel time. Transfers
inside arbitrary helper code and load context not propagated into a helper are
not separately measured by this hook. Failed attempts, retries and already
cancelled stages do not publish observations.

All changes remain unbuilt and untested. Tagging and background-removal source
preparation/operator declarations remain under implementation; this checkpoint
does not establish auxiliary production readiness.


## Tagger and background removal

Tagging now prepares decoded/normalized model inputs on CPU, retains one shared
host source through actual upload completion and declares GPU operators before
placement. PILOT2, JTP-3 and Hydra 3.5 declarations follow their actual module
geometry: convolution, masked attention, projections, normalization, positional
interpolation and head storage. The old private CUDA memory pool and device-wide
tagging mutex are removed. GPU model lookup consumes the prepared source owner.
Host source admission is receiving a final source-view conversion audit.

Background removal now has CPU source/image preparation, independently placed
GPU forward and CPU resizing/PNG finalization. Original image dimensions no
longer create an undeclared full-size GPU alpha canvas. The all-zero-alpha
heuristic is removed because legitimate transparent output is valid; non-finite
raw logits are rejected using the shared one-int32 validation kernel. Its Swin
blocks receive H/W as invocation arguments, removing shared mutable geometry
that raced concurrent full/half backbone passes. Inference batch normalization
uses the native inference operator without an opaque cuDNN algorithm selection.

The BiRefNet declaration mirrors both Swin passes, window padding/rolls/masks,
manual window attention, deformable sampling/stacking, ASPP branches, decoder
injections and overlapping outputs. It queries every executed convolution's
native workspace from exact source shapes. Immutable declaration metadata is
cached per physical device/source/selected library settings; cached metadata
does not hold source memory. These declarations still need compiler and real
workload verification before their completeness flag establishes evidence.

## Private device copies

Component device-copy identity now includes the exact payload and, for private
copies, its physical-card split slot. Materialization receives that invocation
identity through a restoring thread-local scope. Residency exposes copy_lane
(-1 shared); a private copy's unload removes only that slot. This fixes the old
same-tenant registration that replaced a sibling copy's row and combined its
allocation census. The final copy is destroyed after releasing the copy-map
mutex. Admission must select a compatible physical lane before granting private
copy sharing credit; that scheduler integration is separate ongoing work.

No accumulated changes have been built or exercised yet. Remaining work includes
LTX exact stage declarations and mode migration, shared-event retirement audit,
opaque encoder workspace accounting and the coordinated real-workload gate.

LTX source checkpoint (2026-09-14, unbuilt and untested):
- Replaced VAE decode's free-space guesses, private eviction and OOM-driven tile changes with the committed stage alternative. VAE plans enumerate actual source convolution shapes and selected native workspaces, full intermediates and output ownership for untiled and halo-expanded spatial tiling.
- Spatial tiles now copy valid cores after the complete decoder receptive-field halo; removed feathering and its second output-sized accumulation canvas. The decoder has channel-only normalization, so this does not discard spatial-global statistics. Numerical parity and convolution API integration remain workload release gates.
- Fused VAE PixelNorm and SiLU into a one-output CUDA operator with float accumulation and inference-dtype rounding between the operations. Removed random VAE parameter initialization and GPU-to-host master capture; prepared CPU source views retain the actual mixed dtype storage.
- LTX text tokenization/gather runs in its CPU storage stage and its immutable prompt object survives through the runner's completion/quarantine owner. Image decoding, resizing and normalization now run in the CPU preparation stage and publish an explicit tensor input to the VAE encoder.
- Replaced the LTX leaf group's scalar family constants and private reserve/eviction calls with exact resource-plan delegation. VAE leaves are implemented; Gemma/projection, connectors, DiT/graph/Sage and encoder internal-resource declarations remain unfinished. No partial plan is marked complete.

LTX native planning checkpoint (2026-09-14 06:14 UTC):
- Text, dual connectors and DiT now replay their actual mixed-representation loaders and tensor expressions on Meta. Their allocation traces retain final weight bytes separately from transient load peaks and operator workspace. The DiT sampler is one shared implementation for execution and planning.
- Native FP8 quantization, NVFP4 quantization/dequantization/GEMM and configured Sage attention now expose matching Meta storage and selected operator plans. Dynamic FP8 scalar storage belongs to its invocation; no private reuse ring survives a stage. NVFP4 device dequantization uses one fused output rather than wide integer unpack/index intermediates.
- Projection alternatives select resident weights or declared shared row-streaming rings. DiT alternatives select resident blocks or shared block rings whose bump-storage requirement is traced from each actual mixed-precision block loader. All ring entries include physical entry alignment and the active-plus-prefetch ownership count.
- Guidance rescale keeps its mean/variance scalars on device with explicit native reductions, eliminating the former repeated host synchronizations. FBCache histories remain stage-owned and are included in the actual sampler trace.
- Removed the DiT source-byte-based private weight-slot carve and its execution-time eviction fallback. Removed the unused latent upsampler and obsolete per-card VAE tiling permission.
- The first accumulated build exposed integration errors; the assigned auxiliary and LTX C++ API/const-holder errors are fixed. A second accumulated build and real daemon workloads remain required. Resident graph alternatives, Gemma layer streaming on devices where the resident representation cannot fit, and opaque encoder-session accounting remain unfinished.

NVENC retained-resource implementation checkpoint (2026-09-14):
- Native sessions, four registered NV12 surfaces per session and bitstream buffers are created and primed before the final boot-capacity measurement. The pool owns exact external surface claims; the measured boot overhead retains codec-owned allocations that the SDK does not expose by size.
- Runtime jobs borrow initialized sessions and reconfigure dimensions, frame rate and CQ with resetEncoder/forceIDR. They never reopen native sessions. Fixed registrations use the maximum configured surface height for the chroma-plane offset, including smaller reconfigured images.
- Pool entries return only after successful output locks/unmaps and stream completion. Failed submissions quarantine the resource bundle and mark the device unhealthy; pool availability uses an atomic health flag. Deferred retirement retains the entire pool entry.
- The encoder's full-clip Float32 statistics and flat-color rejection were removed. Validation uses the shared one-int32 non-finite flag; a legitimate uniform clip is accepted. The encoder resource plan declares contiguous normalization only when required and otherwise only the validation flag, because codec/surface resources are already retained at boot.
- First-launch conversion and validation kernels are included in boot priming. Two complete initialization/encode/EOS/reconfigure cycles are primed before sealing.
- The SDK documents the maximum-dimension reconfiguration interface but does not provide a no-growth guarantee for all later jobs. Driver-specific validation must establish EOS reuse, output colors and geometry, stable repeated-job native memory, and cancellation/recovery behavior. These are still pending real-workload gates, not proven by source completion.

First accumulated daemon workload (2026-09-14 07:28 UTC):
- The complete binary linked and started. Both retained NVENC pools initialized at 4096x4096 (three sessions on cuda:0, one on cuda:1), each completing two encode/EOS/reconfigure cycles before the API opened. This proves startup and maximum-envelope session reuse on the installed driver; actual reconfigured result colors, dimensions and long-run allocation stability remain unverified.
- Fresh runner threads produced missing-current-context diagnostics before native library initialization recovered automatically. Startup now explicitly calls checked cudaSetDevice before the handle queries; this source fix awaits the next accumulated build.
- Actual LTX requests reached Gemma resource planning and failed native NVFP4 algorithm selection because the descriptor-only query omitted mandatory vector-scale pointers. The query now supplies non-null, arena-aligned pointer metadata; execution still uses its actual owned device addresses. Selection failures now report device, exact geometry, bias and workspace limit. This fix awaits the next actual daemon workload.
- LTX and auxiliary StageBus publications were checked against their returned tensor devices; their CPU and GPU tags match the current source paths.
- The workload exposed a shared Meta-to-CUDA parameter-binding error. LTX connector/DiT/Gemma and upscaler/RRDB loaders now use the shared inference-storage binding helper, preserving registered TensorImpl identity when replacing storage across the Meta boundary. The shared restore path and other production families receive the same migration in the combined batch.
- The first systemd stop exposed an existing fatal SIGTERM route that bypassed graceful teardown. SIGTERM/SIGINT now notify an eventfd from the signal handler; a normal control thread requests HTTP shutdown. Admission closes before existing jobs are cancelled, HTTP handler/I/O threads drain under one teardown owner, and main then joins scheduler/preparation/GPU work and retires resource helpers. The signal handler performs no CUDA work, allocation, logging or locks. This replacement still needs the next real daemon shutdown to verify complete process retirement.
- Normal teardown now performs a final healthy-card deferred-owner sweep after joining all runners, reaper children and graph retirement. This covers an encoder return queued after the reaper's last polling interval. Retained codec sessions and quarantined native bundles have process-lifetime ownership, as does the allocator; static GPU-card destruction cannot free their registered surfaces or invoke cleanup on an abandoned context.

Second real-workload follow-up (2026-09-14):
- The native NVFP4 query fix passed actual LTX text encoding: the second daemon completed the text stage in 23.295 seconds (7.011 seconds compute, 16.284 seconds loading). Connector execution then exposed workspace exhaustion; allocation admission remains a release blocker, even where internal reclaim allowed the text stage to complete.
- Removed the remaining Dispatcher family-switch eviction. The observed connector stage had independently destroyed four SDXL pipelines using a 27,016 MiB whole-family estimate after stage admission. Pipeline creation no longer makes that competing capacity decision. Removed the associated FamilyTraits callbacks, worker family-LRU fields and unused LTX/H3 whole-family sizing helpers.
- LTX and H3 actual Meta execution traces now declare the best-fit retained workspace high-water for the shared per-execution reuse pool. This is workspace ownership, separate from graph storage. Native operation counts remain native operation counts; H3 no longer overwrites them with allocation counts or byte totals.
- Replaced the manual LTX VAE declaration with actual prepared-module Meta execution, including native convolution/reduction storage, exact spatial-tile iteration order, output transforms and non-finite validation storage. The skip-branch mean uses the same explicit native reduction in planning and execution. VAE shape construction allocates no host weight storage; its shared PixelNorm has a matching Meta result.
- SIGTERM now closes admission and drains application workers; the observed stop logged scheduler termination and application teardown within one second. The process then hung inside libnvcuvid exit handlers with retained codec sessions still open. A read-only thread backtrace established that location. Added explicit healthy-pool destruction after all stage/deferred owners retire and before library exit handlers. Quarantined native resources remain untouched, and that failure path skips native exit handlers after application teardown and log flushing. Successful process exit with this correction still needs verification.
- This follow-up source batch has not yet been rebuilt or exercised. Video EOS reuse, geometry/color correctness and stable repeated-job codec memory remain unproved by production-shaped video completion.
- The final dispatcher audit also removed its separate whole-SDXL-checkpoint free-memory shedding block and unused checkpoint-recency fields. LTX projection loaders now use the shared storage-binding helper for all pointer-form bindings as well.
- The observed 385,351,680-byte Gemma request was the full 49×1,024×3,840 BF16 hidden-state stack immediately trimmed to ten real tokens. Gemma now writes each layer's required suffix directly into its final 49×real-token history. Attention still sees the complete padded sequence; the projection receives the same suffix values without retaining every full layer activation or allocating a throwaway full stack. Actual Meta execution traces this same path.

Accumulated build 11 and real daemon evidence (2026-09-14):
- Build 11 linked successfully with the final execution-pool exception cleanup. A lane-accounting allocation failure now unwinds every pool index before releasing the unissued VMM span, preventing stale pool ownership when its address is reused.
- New daemon PID 411956 accepted the canonical mixed workload and a separate 12-job tag workload. All 12 tag jobs passed. The canonical run stopped after three SDXL workspace declaration errors; four jobs were interrupted and 271 were not run. This remains a failed release workload.
- LTX text encoding completed on CUDA 0 with [1,10,6144] output in 2,343 ms wall (653 ms compute and 1,690 ms load), without the previous plan overrun. The same job's connector stage migrated to CUDA 1 and completed [1,1024,6144] output in 1,060 ms wall (141 ms compute and 918 ms load), also without a plan overrun.
- LTX streamed DiT loading and native execution began on CUDA 1. The workload cancellation arrived at 03:28:29.024 local; the stage safely unwound at 03:28:32.384. Video decode/encoding did not run, so no MP4 completion or long-run codec-memory claim follows from this evidence.
- Graceful process termination now passed: SIGTERM at 03:28:46.348, application teardown at 03:28:47.300, final retained ring release at 03:28:50.918, and systemd reported ExecMainCode=1/ExecMainStatus=0 with PID 411956 gone. Explicit healthy NVENC pool shutdown removed the previous libnvcuvid exit-handler hang.
- Follow-up context audit: the first Gemma Meta forward still emitted repeated invalid-current-context driver probes on the scheduler thread. Individual native query functions established their devices only when reached; Stage::resource_plans_for_inputs did not establish a context for the preceding replay. Planning now holds the physical device's abandonment claim and explicitly establishes the target CUDA device before invoking the resource-plan builder. Geometry and algorithm selection are unchanged. Elimination of all probe messages remains awaiting the next daemon window.

Accumulated build 12 follow-up (2026-09-14):
- Tagging again completed all 12 requested jobs. The mixed workload remained unsuccessful; background removal failed while allocating a 503,316,480-byte decoder concatenation, and LTX text on CUDA 1 failed on a 31,457,280-byte Gemma MLP result. Video result validation remains outstanding.
- Replaced the BiRefNet hand-maintained lifetime/shape simulator with execution of the actual prepared model on Meta. The plan now follows real tensor layouts, aliases, decoder locals, all deformable samples, the four returned logits and the final nonfinite flag. Native convolutions are selected by the shared operator scope and all allocations feed the same best-fit pool simulation.
- BiRefNet's local metadata boundaries reproduce the installed CUDA implementations: inference batch normalization allocates output followed by separate float channel statistics; spatial rolls normalize and allocate once per axis; grid sampling receives explicit dense inputs and produces the same dense result. Global average pooling uses the shared queried native reduction, so its scratch is visible in both execution and planning. Source reference for BN/roll is installed build cf30153c4c131c8164ee7798e5022d810682e2cb.
- The shared Flash review found supported no-mask GQA single-query layout and allocation order consistent with the installed implementation. Gemma supplies an explicit mask and expands KV heads, selecting Efficient attention instead. The new planning context boundary reduced the observed probes to one early workload event, but has not eliminated every native probe. This source batch has not yet been built or run.
- Build 14 compiled all BiRefNet changes. Its mixed workload stopped before standalone background removal reached GPU execution, so background-removal correctness remains unvalidated. Anima's next observed error was a missing native_layer_norm Meta boundary: its generic composite fallback attempted native_batch_norm, which is not the CUDA execution path. Added the native layer-normalization boundary with installed CUDA input/affine normalization, output allocation, independent accumulation-type statistics and returned statistic views; this correction is awaiting the next accumulated build.
- Build 15 admitted standalone background removal after matching client concurrency to the four accepted-job slots. Its actual model replay reached the decoder and exposed missing Meta ReLU dispatch. Added both ordinary and in-place ReLU routes to the exact clamp_min operations used by the installed native implementation; no alternate arithmetic or buffer estimate was introduced. GPU background removal remains awaiting that corrected replay.
- The same run's Anima replay subsequently reached FBCache and exposed missing abs.out Meta dispatch. Its shared hook now uses the installed native TensorIterator output-resize/layout path, including the separate complex temporary for complex-to-real output. FBCache's surrounding subtraction, queried mean reductions, scalar clamp, division and forecast expressions already traverse their actual Meta paths; its data-dependent host scalar read is excluded during planning. This operator correction is unbuilt and untested until the next combined batch.
- Run 16 reached the H3 video-VAE attention path and exposed missing nan_to_num.out Meta dispatch. Added its installed native unary TensorIterator path, including integral resize/copy behavior, without extra scratch. Background removal and Anima were interrupted before validation when repeated LTX failures exhausted the global error bound.
- The canonical workload driver now supports INI max_errors_per_model, currently one for diagnosis. After an accepted failure, remaining queued fixtures naming that exact model receive explicit not_run records linked to the failed job; other models continue and already-submitted work retains its real result. The 278 canonical fixtures and every failure remain represented. This is not a passing confirmation workload; the bound must be disabled for full confirmation. No independent tests or builds were run for these changes.
- The unchanged build-16 diagnostic continuation, run a116aa112c7346d0a2c9e0747be32b12, completed standalone background-removal fixture 17 with an actual output. This is the first successful GPU validation of the actual BiRefNet replay plan. It also completed SDXL fixtures 0 through 3; the full release workload remains incomplete.
- That continuation exposed FBCache passing BF16 absolute values to its FP32-only reduction. The shared decision path now explicitly converts those values to contiguous Float32 before calculating its two means, preserving the documented accumulation precision and exposing the conversion storage in the same actual Meta replay.
- Added the native_group_norm Meta boundary for H3's direct native normalization calls. It follows installed CUDA output/statistic allocation order, independent Float32 accumulator tensors for Half/BFloat16, and the affine a/b tensors used only with spatial extent greater than one. No scratch is allocated for empty batches. The shared group-normalization, nonfinite conversion and FBCache corrections await the next accumulated build and workload.
- The remaining Anima VAE source audit found channel-wise L2 normalization still using an opaque native reduction. WanRMSNorm now uses the shared queried Float32 NormTwo implementation on an explicitly contiguous input, matching the installed native NormTwoOps kernel while exposing its exact workspace. This source change is not yet built or exercised. Ordinary convolution, attention, nearest resize, padding and tile scatter paths were inspected; that inspection is not runtime validation.
- Removed Anima's unused private ESRGAN free-memory budget and its redundant local pin. The committed upscaler alternative remains the execution authority. Anima cost plans now preserve actual native operation counts and arithmetic work instead of replacing them with allocation counts and allocated bytes.
- Anima inpaint no longer loads and executes the VAE inside DiT sampling. Init publishes its noised input, the original clean latent, and the keep mask as independent declared outputs; both conditioning tensors become explicit retained inputs of the base denoiser. The original clean latent also seeds init directly unless fill mode requires encoding a modified image. Inpaint hires has a separate VAE conditioning stage after its hires-input producer, at the exact hires geometry, and publishes the two additional inputs consumed by hires denoise. The shared Meta replay retains and charges all published outputs, and the denoise plan receives all six actual input layouts. This replacement and the source-audit fixes await the combined build and real workload.
- Build 17 compiled the complete Anima changes. Fresh run c2332700391445a89e0f7c0f0cce2eda completed background-removal fixture 17 with a 2,457,830-byte PNG in 22.990 seconds wall; its GPU stage took 10.700 seconds. Anima fixture 58 completed init, text and DiT; DiT took 11.692 seconds wall, including 11.263 seconds compute and 430 milliseconds loading. Its VAE then failed with CUDNN_STATUS_EXECUTION_FAILED_CUDART at 04:44:01.943, with driver-free=1 MiB and arena committed=28,138 MiB. Physical cuMemCreate failures on that card had begun at 04:43:48.795. No local Anima plan-overrun or missing operator preceded this failure. The run remains unsuccessful, and neither full Anima output nor inpaint DAG execution is validated by it.


## Run 18 physical pressure and pageable upload migration

The canonical run `cc07f8f227fe4cae80e92d9bd5afe54d` started September 14 at
05:00:20 local time (manifest log offset 1220609691). Background-removal fixture
17 completed with a real 2,457,830-byte PNG. Anima fixture 58 completed its DiT
stage in 34.087 seconds; its VAE then failed with native execution failure after
the first physical allocation failure and approximately 1 MiB driver free
memory. This run does not establish a valid Anima final image or production
readiness.

The initial and failure telemetry differ by 190 MiB of storage outside tracked
VMM and external claims. Native-library inspection showed that all runner lane
and default-stream BLAS workspaces were already initialized before the boot
budget seal. Actual stages use those same execution streams. Convolution
planning uses context-free descriptors; execution still instantiates its exact
native descriptor on the owning runner thread. Separate host-memory inspection
correlated the 190 MiB increase on both cards with 104.8 GiB of dynamically
pinned host masters. Host masters now use ordinary host storage, with transfers
routed through the fixed staging ring allocated before the budget seal.

Gemma embeddings, masks and quantization scales, LTX packed weights, scales,
LoRA factors and graph sigma updates, Anima prompt/image/mask inputs, and tagger
prepared inputs now use staged H2D. The common StageBus transfer normalizes
non-dense publications before staging and preserves its existing completion and
quarantine sequence. Qwen loading now recognizes CUDA default stream zero as a
valid transfer stream. Existing block prefetcher completion events continue to
order subsequent computation; the ring snapshots each source chunk on the host
and retains staging storage through DMA completion. No independent builds or
workload runs were performed for this source batch; validation belongs to the
next combined real-daemon workload.


## Run 19 transfer validation and remaining physical allocation gap

The combined build passed. Canonical run
`33356e405e68473db913835f10fb892f` used log offset 1234156280 and started
September 14 at 05:22:26 local time alongside the tagger workload. It finished
with 5 successes, 6 errors, 2 interrupted fixtures and 265 not run. These counts
are failed validation, not a production acceptance result.

Background-removal fixture 17 produced a 2,457,819-byte PNG. Anima fixture 58
completed denoising in 5,657 ms (4,428 ms compute, 1,228 ms load), then failed
native VAE convolution at 05:22:47.356. The first physical `cuMemCreate` failure
preceded that at 05:22:42.937; VAE loading subsequently reported repeated
physical allocation failures. No staging-buffer failure or new input/metadata
mismatch was present in this captured window.

The prior large host-pinning drift is absent, but both cards gained approximately
4 MiB outside tracked VMM and external claims. On cuda:0 the telemetry residual
changed from `4527 - 194 - 288 = 4045 MiB` to
`32605 - 28268 - 288 = 4049 MiB`; cuda:1 changed from 2428 MiB to 2432 MiB.
The remaining driver/native ownership gap still exhausts physical capacity and
must be resolved. Ring migration alone has not established safe pressure
handling or successful Anima/VAE completion.


## Run 20 rejects retained placeholder address-space backing

Commit `df77ca5` introduced one permanently retained driver allocation whose
read-only aliases covered every idle granule in the reserved virtual address
space. Real data mappings replaced those aliases and restored them on release.
The purpose was to provision driver page-table storage before sealing capacity.
Build 20 compiled and the daemon completed full alias coverage on both cards:
62,675 aliases across 125,672 MiB on cuda:0 in 2.1 seconds, and 30,832 aliases
across 61,824 MiB on cuda:1 in 1.1 seconds. The two allocation anchors were
tracked as exactly one granule each, and no alias transition failure was logged.

Canonical run `1c277c3581a8401089fa97ea5db0c299`, started September 14 at
05:53:54 local time with log offset 1248052852, still failed: 7 successes,
6 errors, 1 interrupted fixture and 264 not run, with 5 tripwires. Background
removal fixture 17 produced a real 2,457,830-byte PNG in 7.623 seconds. Anima
fixture 58 reached its VAE and failed native convolution after physical memory
was exhausted. The first physical allocation failure was at 05:54:15.753.
The cuda:0 residual outside VMM and external claims increased from 4045 MiB to
4051 MiB; cuda:1 increased from 2428 MiB to 2430 MiB. Full retained alias coverage
did not eliminate the driver/native allocation gap or establish readiness.

The placeholder implementation, its boot API, extra anchor ownership and all
runtime alias replacement/restoration calls have therefore been removed. Normal
mapping, failure quarantine, deferred physical release and the earlier lifetime
fixes remain. Batched access grants for contiguous real mapping runs are restored.
The independent staging-ring initialization remains: its retained transfer
buffers, DMA state and events serve actual uploads and are provisioned before
the final boot measurement. No tests were run during this bounded removal; the
next combined build and real workload must validate the remaining native
allocation corrections.

## September 17 administrative lifecycle audit

History reviewed included the original dispatcher recovery loop before
`602a3b56`, polite shutdown in `7ec740c1`, scheduler administration in `22def4ea`,
and the reservation/retry corrections through `d2c12ecc`. Replaced private
worker admission and allocator-reset paths remain removed; CUDA context recovery
is not inferred from a small allocation while managed execution owners survive.

The queued-video drain introduced in `30acfc1e` rejected later stages of image
jobs already holding a reservation. Those jobs could not finish, and their
reservations prevented the waiting video from starting. Both placement policy
and physical admission now exempt only the exact existing `job@attempt` owner
from the new-image drain. Admission uses the authoritative whole-job family,
including auxiliary/tail stages whose model reference has an unknown family.
Drain selection honors logical lane pins and the next unfinished GPU stage's
policy; it no longer requires every DAG operation to be legal on one card.

An execution thread that escaped its per-stage handlers previously left queued
inbox entries and their pending counts/physical claims permanently owned. Thread
failure now closes admission, fails those never-started stages using their
immutable attempt IDs, and retires their claims outside the inbox lock. A card
with an exited runner cannot be reopened by an already-running recovery probe.
Running CUDA work retains its existing completion/quarantine requirements.

Job completion, GPU offlining and applied config reloads now wake scheduling.
In particular, `GpuReady` can be delivered before the subsequent whole-job
reservation release; `JobDone` must provide another wake after that release.
Unexpected scheduler death fails its accepted owners instead of leaving live
jobs with no scheduling thread. Explicit stop also cancels outstanding owners
when used without HTTP teardown. Normal teardown unregisters the reload callback
before the driver and dispatcher captured by it can be destroyed.

These are source and history audit findings. No workloads, builds or standalone
tests were run for this batch; runtime cancellation, thread-failure and mixed
image/video drain acceptance remain required.

GPU policy reload now preflights every unfinished GPU stage belonging to an
accepted job against the complete replacement policy. Operation, raw-stage,
engine/capability and model bans are evaluated together, with an explicit GPU
pin restricting the check to its logical lane. A reload that would leave an
accepted stage with no legal destination is rejected before any worker policy
or physical-card family cap changes. This preserves the accept-to-terminal
ownership promise while still allowing safe preference, gate and `video:1`
changes without restarting the daemon.

History audit also found that the all-staged conversion retained an atomic
JobAssigned-to-first-GPU record indefinitely, so a later card failure could
cancel a job whose active stage had already migrated. Offline handling now
derives current Assigned and Running placements from WorkQueue, with the lane
recorded in the inbox assignment transaction. Cancellation verifies the exact
immutable Job owner and, for offline events, the still-current lane under the
same queue lock. A delayed event or administrative snapshot therefore cannot
cancel a replacement attempt or a stage that moved after observation. REST,
WebSocket and shutdown use the same exact-owner cancellation API. Existing
lifetime-test source covers old-attempt cancellation, Assigned-before-Started
visibility and old-card rejection after migration; those cases await the next
consolidated test run.

The audit also removed the remaining writes for the former timestamp-based
video dwell. `mark_video_active`, `note_video_streamed` and their two atomics
had no reader after commit `7bb984b0` retired dwell and the later staged
reservation design replaced the old card-state machine. The old writes could
not enforce video exclusion or OOM recovery; those guarantees now come from
the `video:1` group cap, whole-job card reservations, image/video mutual
exclusion, queued-video drain and exact stage admission. Deployed INI keys are
still called out as retired during parsing rather than silently presented as
working controls.
