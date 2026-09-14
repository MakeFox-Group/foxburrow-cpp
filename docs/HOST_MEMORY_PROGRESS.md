# Host preparation replacement

Source checkpoint, 2026-09-13. No build or workload has run for this batch.

Implemented in source:

- Host reservations and publication now check the actual surviving ledger
  under the admission mutex after bounded eviction. Unresolved capacity raises
  a typed result containing pool, requested bytes, retained bytes and limit;
  it never authorizes an over-budget allocation.
- CPU preparation releases its execution permit on this result. The scheduler
  retains the stage as ready and probes current host ownership before retrying;
  it does not repeat reads or eviction while the pool cannot admit the bytes.
- Generic generation resolves registry/hash waits, LoRAs, frozen source versions
  and the bundle on CPU. Physical full-file sources are pooled and shared, with
  allocation leases attached before reading. GPU ModelSource reads require the
  prepared source and perform no disk operation. Generic DAG publication is
  being integrated separately in stage_decomposers.cpp.
- Source capture takes physical views for both pinned and pageable storage.
  Losing page locking no longer causes an additional whole-file master copy.
  Allocation visitors identify the source slab itself, including its original
  funding ledger.
- Converted source tensors use funded destination storage and same-dtype calls
  return source views. A bulk conversion operation allocates one exact aligned
  slab for the requested key/dtype pairs. Z-Image/Flux2 DiT conversions and H3
  fp32 conditioning/rotary metadata are prepared before GPU execution.
- LoRA file reads reserve their exact validated source layout and share it with
  the immutable master instead of allocating another copy.
- Module capture funds the exact aligned destination layout before D2H and
  copies directly into its final host slab. Generic components, standalone VAE
  and SDXL promoted UNet captures use the pool allocator. SDXL FP8 disk-cache
  reads moved into CPU preparation, preserve source ownership and are checked
  for identity before allocating their data section.

Still required before checklist 05/06/07 can be closed:

- Complete per-stage preparation lifecycle integration and bounded streamed
  source windows for an individual intrinsically oversized component, with
  progress under active competing jobs. Deferral alone cannot satisfy arbitrary
  host geometry.
- Remove remaining generic module-shape capture and CPU transforms from GPU
  lanes, including library/module-specific parameter transformations and helper
  assets (VDN, VLM, Qwen shards, taggers, upscalers and background removal).
- Replace the SDXL CPU LoRA bake's clean-checkpoint estimate with the actual
  selected touched destinations and simultaneous factor/reconstruction workspace
  plan. Ordinary tensor temporaries in that math are not all funded yet.
- Review source/host retention through job cancellation, producer failures and
  pipeline closure captures. Confirm every direct Safetensors full reader has a
  declared preparation owner and every conversion is prepared before execution.
- Integrate exact prompt token counts with resource planning, and verify all
  source ABI changes in the accumulated build checkpoint after implementation.

Second source tranche:

- Generic preparation now resolves metadata/LoRAs only. The new per-stage API
  selects source owners by required component; Stage/runner lifecycle integration
  retains those owners through actual GPU completion and quarantines them on
  uncertain completion. Whole-family source pins are removed.
- LTX Gemma preparation includes its separate projection; connector preparation
  reads only compact video/audio connector ranges from the DiT checkpoint.
  Immutable source selections share a full source already resident or being
  prepared. They allocate only selected ranges when a full source is absent.
- A process source future deduplicates first preparation across different pools.
  Completed source indices are weak; allocation lifetime belongs to actual
  cache, stage and streaming consumers, never the index.
- Per-block disk fallbacks and BlockPrefetcher's path-based configuration were
  removed from Qwen, LTX, H3, Flux2 and S3 loaders. Streaming requires its prepared
  host master. Missing mapped weights and representation mismatches now fail
  explicitly instead of leaving device parameters uninitialized.
- LTX CPU preparation funds embedding/projection/connector conversions. The
  Gemma source capture uses its bf16 embedding view, projection loading uses
  prepared tensors, and connector loading no longer pin_memory-copies each
  parameter independently.

No checklist item is marked complete by this source checkpoint.

Third source tranche:

- Caption models now prepare an immutable shard/tokenizer master on a CPU
  stage. A single pool producer validates every header and reserves the complete
  exact selected source layout before the first shard allocation. GPU copies
  share that host storage; directory discovery, hashing and full shard reads
  were removed from materialisation. Root integration owns CaptionJob's CPU DAG.
- Caption sequence planning and execution now call the same tokenizer template
  and image-grid functions. The plan exposes exact prompt/vision geometry and
  KV storage for the requested token limit. The former silent upper token clamp
  was removed. This does not establish complete caption activation admission.
- H3 VDN branch/default-adapter and adaLN curve-grid files are frozen bundle
  sources, prepared with the denoise source stage. GPU loaders use resident
  source views. VDN contents and output representation distinguish DiT cache
  identity; curve-grid contents distinguish the mutable LoRA state. Existing
  malformed curve-grid files fail explicitly instead of silently dropping them.
- VDN representation sizing reads retained source headers and accounts for
  explicit fp32 controls and quantized output scales rather than reopening files.

Remaining host work still includes scoped exact LoRA reconstruction planning,
other auxiliary family CPU transforms, and oversized source streaming. No build
or workload validation has run for these changes.

Fourth source tranche:

- CPU SDXL LoRA baking now runs its actual per-row reconstruction over metadata
  tensors before physical work. A scoped Meta-device allocator records tensor
  allocation lifetimes; known source aliases remain uncharged. The selected
  destination slabs and simultaneous worker temporary peak are reserved before
  fan-out. Physical workers execute the same row function and convert directly
  into the final owned host slab. Metadata backend coverage and opaque library
  workspace still require validation in the accumulated workload batch.
- FP32 accumulators always get private storage, including an already-FP32 clean
  checkpoint. This prevents in-place updates from modifying immutable clean
  weights. The obsolete GPU-to-host bulk bake and OOM fallback are removed;
  the separate resident GPU in-place bake remains.
- Host bake sanitization scans storage directly, without whole-tensor boolean
  temporaries. Shared clean slab identities follow only retained source views.
- Weights::load_into no longer allocates a private host packing slab or keeps
  a device scatter scratch for every batch. It uses the shared transfer ring
  directly into final tensors on the stage's tracked stream. Prepared source
  dtype/strides must match destination storage; per-upload CPU conversion is
  removed. Auxiliary/family preparation must satisfy that contract.

The trace runs only in the host checkpoint's single preparation producer;
cache hits and GPU lanes do not trace. Preservation across eviction is still
being considered separately from this physical preparation batch.

Fifth source tranche (2026-09-14, source implementation only):

- Component residency publishes the same dtype/slot-qualified representation
  hash as its host master. The public helper lets admission derive that identity
  without materializing the component; private-copy lifetime changes are handled
  separately in the shared model layer.
- ModelSource hot header queries reuse their captured immutable header without
  repeated stat calls. Source selections participate in source equality. Source
  preparation now takes an explicit ModelRef, so auxiliary models use their
  configured pools instead of an Unknown-family checkpoint pool.
- A cold source computes its selected raw layout and every requested dtype
  conversion before its first data allocation. One producer reserves the whole
  same-source peak and publishes only after conversions complete. Warm source
  consumers reuse those final views. materialize_ready no longer silently casts
  missing representations on GPU execution paths.
- LTX and image-family Qwen sources share explicit packed/plain representation
  rules between CPU preparation and loaders. Packed payloads remain packed;
  embeddings, norms and scalar controls are prepared in their actual required
  dtype. LTX VAE channel statistics are explicitly Float32.
- Tagger and BiRefNet CPU preparation now resolve versioned sources, fund raw and
  converted storage, and bind CPU module parameters directly to final source
  views. Module masters retain the physical slabs. GPU materialisation requires
  a committed prepared owner; the cold getter fallback is removed. Old tagger
  file-opening factories and BiRefNet direct builders are removed.
- Anima CPU preparation tokenizes every distinct base, hires, scheduled,
  composable and regional prompt with the same T5/Qwen semantics as execution.
  Its text stage produces packed Qwen/T5/weight outputs once, and denoise uses
  offset views and memoized adapter contexts. Denoise no longer reloads Qwen or
  re-tokenizes prompts. Exact per-prompt and packed token geometry is exposed to
  resource plans.
- LTX text CPU preparation caches the tokenizer with the exact pooled source
  and gathers positive/required negative embeddings directly into an admitted
  final host slab. Gemma's GPU module no longer holds the vocabulary embedding
  or parses/tokenizes/gathers during loading/execution. The text stage consumes
  immutable prepared embeddings, masks and real-token counts; DAG publication
  and completion ownership are being integrated with the execution work.

The tagger's declared tensor source storage is funded; this is not a claim that
all C++ metadata containers or temporary module constructor allocations have
exact physical host accounting. Intrinsically oversized components still need
bounded source windows, and a stage needing several sources still needs an
aggregate capacity/progress strategy. Same-source strict admission alone does
not close checklist 05/06/07. The unused captioning/VLM work was stopped under
the owner's explicit scope correction; completed source edits remain preserved.
No build or workload validation has run for these changes.


Sixth source tranche (2026-09-14, accumulated build integration):

- Immutable CPU LoRA factors now share target descriptors, actual reconstructed
  factor layouts and the same metadata allocation trace as physical preparation.
  GPU consumers attach prepared factors directly; SDXL uses one funded CPU bake
  path before producing the immutable selected FP8 representation.
- H3 text/image/noise/sigma metadata is prepared before GPU work. H3 resource
  declarations execute the actual model and sampler over metadata tensors with
  native attention/convolution/quantization workspace hooks. Resident and staged
  block layouts derive from actual loaded mixed-precision tensors; the final
  encode leaf uses the shared persistent video encoder plan.
- H3 GPU construction creates only module shapes, then loads actual prepared
  representations. Streamed text placeholders no longer allocate a full CPU
  decoder. Cached DiT loaders retain model-specific sources rather than complete
  job pixels, noise and prompt inputs.
- Tagger default resolution and capability advertisement now use available
  source inventory plus current GPU operation/model policy. JTP-3 remains the
  unnamed default when permitted. Tags use the ordinary admitted stage queue;
  pinning controls retention only. The obsolete off-queue placement, startup
  private-pool warmup and loaded-only capability gates are removed.
- Accumulated compilation is in progress under the main process. Build4 exposed
  a signed lane-index comparison in the new tag policy helpers, corrected in
  source. No independent workload was launched for this tranche.

Remaining H3 concerns require actual workload evidence and subsequent coherent
fixes: optional VDN native metadata coverage, exact temporary load transforms,
source/factor host aggregate admission, and stage-local replacement of the
adaLN row-map thread cache. Existing model source funding does not yet account
for every auxiliary CPU pixel/noise/token allocation. Production readiness is
not established by the resource declarations or compilation alone.


First accumulated workload evidence, 2026-09-14:

- The daemon compiled, started all four GPU runners and served the canonical
  protocol workload. Source reads progressed without a host-capacity failure in
  the observed window; the H3 text checkpoint read 25.3 GiB in 6.19 seconds.
- The run exposed a missing standalone-LibTorch Meta index_select kernel in H3
  text planning. Shared metadata registration now derives and validates the
  exact output shape and dtype for that operator.
- SDXL execution exposed PyTorch's rejection of Meta-to-CUDA set_data. The
  inference-only binding helper now preserves registered/member TensorImpl
  identity while installing final dense storage across that backend boundary;
  shared restoration and H3 loaders use it. Other family loader migrations are
  coordinated in the same fix batch.
- This run did not establish successful H3 or tagger output. The source fixes
  above still require the next accumulated build and protocol workload.


Second accumulated workload correction, 2026-09-14:

- The rebuilt daemon progressed past source binding. Actual SDXL and LTX work
  exposed a mismatch between metadata tensor liveness and asynchronous frees:
  the allocator retained dead temporary storage until completion and allocated
  fresh storage for subsequent operations on the same stream.
- The arena now uses an execution-owned best-fit workspace pool when the
  committed plan declares its replayed cache high-water. Same-stream reuse
  preserves CUDA submission ordering; other streams retain completion fences.
  Graph pools retain their separate identity and placement, while execution
  pools remain workspace allocations. Closing an execution retires each dead
  block independently, so a published output cannot retain all sibling scratch.
- The real tagger workload also exposed a missing tag branch in the WebSocket
  claim parser. That branch now constructs the ordinary admitted TagJob with
  the requested model, image, threshold and result limit.
- These are source corrections awaiting the next accumulated build and real
  protocol workload. Neither feature is recorded as production-validated yet.


Build11 real workload evidence, 2026-09-14:

- All 12 JTP-3 tagging jobs passed through WebSocket claims, CPU preparation,
  ordinary admitted GPU stages and JSON result delivery. The workload exercised
  three concurrent lanes on the 5090, then reused the resident 956 MiB model.
  Result checks verified finite, ordered scores and requested thresholds/limits;
  the captured daemon window contained no tripwires. Evidence:
  logs/testset/d34f7b76a6434de7a0313209621f143c/.
- The concurrent canonical workload still failed three SDXL stages before H3
  ran. Tagger success does not establish generation readiness or universal
  resource-plan completeness. An apparent slot-rename error was traced to an
  older section of the cumulative daemon log, outside this workload window.
- Installed dispatch headers exposed an unsupported Meta variance path in H3
  VAE normalization. The helper now uses native FP32 layer normalization and
  explicitly replays its output/mean/rstd allocations for metadata planning;
  H3 text normalization has the same explicit metadata boundary. These H3
  changes await accumulated compilation and an actual generation result.


Build12 real workload evidence, 2026-09-14:

- JTP-3 passed all 12 jobs again in the simultaneous tagger workload:
  logs/testset/7df53737259d4b35aa602930a4adf2f2/.
- H3 reached actual text execution and exposed unnecessary per-entry 2 MiB
  ring padding. Two entries required exactly 1,238,016 bytes beyond the declared
  tensor layout, on both cold and warm attempts. Ring entries now use the same
  512-byte alignment as their loader plans; VMM still owns and accounts for the
  full backing span and physical granules.
- The failed H3 stage also retained its pipeline handle and blocked subsequent
  cache eviction. Component handles now release through scope guards after
  their stream/tenancy guards on success, exceptions and cancellation. Cached
  device copies remain available for reuse.
- These corrections await the next accumulated build. H3 output and the other
  failing generation/auxiliary paths have not yet passed the real workload.

Build14 real workload evidence, 2026-09-14:

- JTP-3 passed all 12 concurrent jobs again, with a valid captured daemon
  window and no tripwires: logs/testset/fa31ff1762204796aba6dd8e107188c7/.
- H3 passed the corrected ring allocation, then failed its first streamed
  Qwen layer. The host tensor adapter omitted the Int8 dtype spelling, so
  packed ConvRot weights were reported as OTHER and incorrectly fell through
  to the ordinary BF16 loader. The adapter now preserves the I8 spelling;
  source tensors and the declared packed layout are unchanged. This narrow
  correction still requires the next accumulated build and real workload.
- LTX's first-Gemma-MLP workspace deficit remains unresolved. Build12 already
  contained the Efficient attention output-layout correction; that correction
  is not an explanation for the later failure. The bounded ordinary-operation
  source audit found no additional proven Meta/CUDA allocation divergence.

Build15 real workload evidence, 2026-09-14:

- H3 completed its actual text stage in 4,563 ms: 816 ms loading and 3,747 ms
  compute, including INT8 ConvRot layer streaming through the corrected ring.
  The workload stopped at its configured six-error limit in other paths and
  interrupted H3 before full generation. This validates progress beyond the
  dtype and ring failures, not an end-to-end H3 result. Evidence:
  logs/testset/8daf480ca3074225a8426015b65a87c6/.
- Comparing native scalar-power execution with its Meta implementation exposed
  an omitted temporary device scalar. The shared Meta correction now replays
  output allocation, wrapped scalar creation and tensor-power redispatch in
  native order. LTX still hit the same first-MLP deficit in build15, so this
  source correction has not resolved that workload failure.

Build16 H3 corrective batch, 2026-09-14:

- H3 again completed text encoding, then DiT planning failed in Sage3 with
  "Meta reduction lacks physical-device planning context". The physical-device
  scope was present; the same error also covered a noncontiguous input. Sage3
  received transposed keys and sent them directly to a contiguous-only
  reduction. Keys now normalize once before the unchanged mean/subtract
  expression, identically during planning and CUDA execution. Captured evidence:
  logs/testset/adbc9b6a292244db8287a81a0bfd3585/.
- DiT modulation row maps now belong to one forward and are shared across its
  blocks. The former thread-local GPU cache retained execution storage across
  stages while Meta allocated and freed a different map for every block.
  Both paths now use the same explicit lifetime; timestep-dependent row
  coalescing is preserved.
- Source review found that video VAE attention needs the shared native
  nan_to_num Meta boundary and keyframe encoding needs native group-norm
  metadata. Those shared corrections are coordinated with the native-operator
  batch. BF16 FBCache reductions are also being corrected in that shared batch.
- No independent build or workload was run for these changes. Full H3 DiT,
  VAE and final encoded output remain unproven until the accumulated daemon run.

Native library boot preparation, 2026-09-14:

- Each enabled managed device now initializes the cuDNN CNN, operations and
  graph sub-libraries through their supported VersionCheck entry points before
  the final physical-memory budget measurement. Initialization failure is
  fatal. This includes their boot allocations in the existing measured budget;
  it does not establish that every future compiled engine is already resident.
- CUDA 13.3 supports enumerating functions in a known module and explicitly
  loading each with cuFuncLoad. The public APIs do not provide a global module
  catalog or a query for physical kernel-code storage. CUPTI module callbacks
  report cubin metadata, not resident device bytes, and cannot safely invoke
  arbitrary CUDA APIs from inside the callback. Registration observation and
  complete late-module accounting remain separate work.
- This is a source change for the next accumulated build, not evidence that
  the observed physical-memory exhaustion has been resolved.

Build17 real workload and H3 slot correction, 2026-09-14:

- The concurrent tagger workload completed 12/12 jobs with a valid captured
  daemon window and zero tripwires. Evidence:
  logs/testset/a8a444129bec4550bb924d81b76460a5/.
- H3 completed text encoding and DiT resource planning, then failed during
  resident DiT loading. Its contiguous slot used raw source bytes while the
  resource plan counted the final device tensors with individual 512-byte
  padding. The last 688,128-byte output weight spilled out of that undersized
  slot; its stranded tail made the exact claim short by 27,648 bytes. Evidence:
  logs/testset/c2332700391445a89e0f7c0f0cce2eda/.
- The resource plan now publishes the exact final base-model load layout from
  its existing Meta model. The CUDA loader requires that layout for the
  contiguous slot. VDN and LoRA additions remain outside the base slot and
  retain their separately declared storage. No extra allowance was added.
- Native module inventory installation now precedes the first CUDA
  initialization in main. Its boot preload implementation is coordinated with
  the shared native-residency work. Build17 still encountered late native
  module memory exhaustion; the first preload tranche did not resolve it.
- The slot correction has not yet been built or exercised. H3 denoising,
  decoding and final encoded output still require complete workload proof.

Build18 evidence and pageable-master correction, 2026-09-14:

- H3 completed all 20 diffusion steps in 36.422 seconds, using streamed
  NVFP4 blocks and ten FBCache forecasts. Video VAE planning and its complete
  2,666 MiB weight load then passed. Its first convolution failed with driver
  memory already exhausted; cuMemCreate failures had begun 25 seconds earlier.
  Evidence: logs/testset/cc07f8f227fe4cae80e92d9bd5afe54d/.
- During CPU source preparation, cuda:1's driver memory grew by about 130 MiB
  while VMM backing stayed exactly 34 MiB and external surfaces stayed 96 MiB.
  Both cards gained similar unowned storage as large host slabs were pinned.
  The process reported 68.8 GiB of pinning by 05:00:57. CUDA's automatic
  device mappings for pinned host allocations explain an uncharged storage
  category that the full-source slab implementation had omitted. This finding
  is stronger than attributing all late growth to native kernel code.
- HostWeightSlab now allocates only funded pageable memory. The old dynamic
  pinning, failed-pin fallback, CUDA host-free quarantine, pin-refusal shedding
  and related obsolete APIs were removed. HostStorageClaim ownership remains
  attached to the allocation and all tensor views.
- Shared and H3 CPU uploads now snapshot through the boot-owned staging ring.
  Dense strides are preserved; sliced/expanded CPU tensors compact directly
  through contiguous runs without an undeclared whole-input temporary.
  Transport completion protects the staging source. Native GPU storage layouts
  remain unchanged. Other family callers are coordinated in the same batch.
- Every card finishes native initialization before any card's final budget
  measurement. Missing staging storage is fatal at boot. Runtime native module
  inventory reporting is diagnostic only and does not adjust admission budgets.
- These corrective sources have not yet been exercised. Full H3 output and
  removal of the observed physical exhaustion require the next daemon run.

Build19 evidence and retained native initialization, 2026-09-14:

- The pageable-master batch compiled and ran through the real daemon. The
  concurrent tagger workload again completed 12/12 jobs with zero tripwires.
  Evidence: logs/testset/c2642ff02c034de1ba53004590144b3f/.
- H3 completed text encoding and its resident DiT load, including the exact
  contiguous-slot correction. The first DiT projection then failed after
  physical device memory was exhausted. This run did not produce an H3 output.
  Evidence: logs/testset/33356e405e68473db913835f10fb892f/.
- After 99.0 GiB of source reads, telemetry reported zero runtime host pinning
  and 96.3 GiB of staged H2D. The former roughly 190 MiB unowned growth was
  removed. The remaining driver-minus-owned delta rose by approximately 4 MiB
  on each card, still enough to break a fully occupied physical budget.
- Source audit found no missing VMM data-handle charge or upward budget
  rounding. Driver page-table backing and first-use transfer/event state remain
  distinct native costs. Installed NVIDIA UVM code releases fully unused
  page-table allocation roots, so temporary mapping followed by unmapping is
  not proof that capacity remains available for later mappings.
- The next boot sequence initializes transfers through every retained staging
  buffer and event, then retains read-only placeholder mappings across each
  arena's reserved address space before measuring any card. Placeholder and
  data mappings use matching allocation properties; the separate allocator
  implementation replaces and restores aliases while retaining their backing.
  Main integration is present. The underlying preparation APIs and their real
  workload verification are still part of the pending coherent batch.
