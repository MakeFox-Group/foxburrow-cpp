# LoRA training in foxburrow — design and TODO

Status: **design only, nothing implemented.** Every statement about existing
behaviour below was established by reading the source at commit `f2f4f923`
and is cited `file:line`. Design documents were deliberately not used as a
source; where this file proposes something, it says so.

Goal: native C++ LoRA training for **SDXL** and **Anima**, executed by the
existing burrow as ordinary queued work: claimed over the existing WebSocket,
decomposed into stages, placed by the existing scheduler, admitted by the
existing exact resource plans, funded by the one VRAM arena, and retried,
cancelled, reaped and reported exactly like generation. No side engine, no
private memory manager, no exclusive card.

---

## 1. How the burrow works today (read from code)

### 1.1 Job → stage DAG

- A job is a `Job` subclass with a `JobKind` (`include/foxburrow/job.hpp:44-51`:
  `Generate`, `Upscale`, `Tag`, `Bgremove`, `Caption`). Every job declares its
  **complete** stage graph before any GPU work via `decompose()`
  (`job.hpp:248-250`).
- The scheduler thread decomposes undecomposed jobs and admits the whole DAG
  (`src/scheduler_driver.cpp:297-314`, `WorkQueue::admit_stage_dag`,
  `src/work_queue.cpp:226`). Stage ids are positional (`job_id#index`,
  `include/foxburrow/stage.hpp:51-59`).
- Edges are either data (`declare_input`, a bus slot) or control-only
  (`declare_after`, `stage.hpp:120-124`, `:366-367`). Outputs are refcounted by declared
  consumer count (`stage.hpp:63-66`).
- Roles (`Prep`/`Head`/`Denoise`/`TailDrain`/`Atomic`) drive routing; `Prep`
  stages run on bounded CPU lanes, not GPUs (`scheduler_driver.cpp:577-649`).
- Example DAGs: SDXL `prep → text_encode → denoise → vae_decode → finalize`
  (`src/stage_decomposers.cpp:1719-1815`); Anima `host_prep → (storage prep per
  stage) → text_encode → init_latent → dit_sample → vae_decode → finalize`
  (`stage_decomposers.cpp:2892-2954`).

### 1.2 Placement and admission

- Loop: every wake or 5 s (`scheduler_driver.cpp:277-324`): decompose, video
  drain reconciliation, one stage-pool tick, host warmer pump, reap terminal,
  **reap stalled**.
- Tick (`scheduler_driver.cpp:564-1142`): ready stages are pooled, resource
  plans are pre-built in parallel for every candidate card
  (`prewarm_resource_plans`, `:514-561`), ordered by urgency
  (`:654-667`), placed (`Scheduler::place`, `:898`), then **claimed on the
  physical card** (`Gpu::try_claim_stage`, `:980`), then pushed to that lane's
  runner (`:1111`).
- A stage offers alternatives (`Stage::resource_plans`, `stage.hpp:174-176`):
  each is a `StageResourcePlan` (`include/foxburrow/stage_resource_plan.hpp:72-157`)
  with durable bytes (resident weights, streaming ring, **graph storage**),
  workspace bytes (input copies, transient load, activation/output or the
  best-fit replay pool, library workspace), retained input bytes and external
  bytes. A plan is usable only when `complete == true` (`:126-129`,
  checked at `src/stage_resource_plan.cpp:428`).
- Selection prices compute (learned per representation,
  `stage_resource_plan.cpp:195-271`), H2D transfer (`:273-284`), eviction cost
  as a Pareto frontier over unpinned residents (`:286-328`), phase exclusions,
  peer-completion waits and future component demand (`:330-576`).
- Commitment: `Gpu::try_claim_stage` enforces job-level family caps and
  video/image exclusion (`src/gpu.cpp:1091-1137`), pins the plan's retained
  components (`:1212-1226`), credits only exact pinned allocations as shared
  (`:1235-1247`), and calls `arena()->claim_execution(owner, budget, shared)`
  with `budget = {durable, workspace, external}` (`:1175-1176`, `:1248-1256`).
  The committed plan is installed on the stage (`:1257`) and reinstalled on the
  runner thread (`src/gpu_runner.cpp:393-395`).
- While running, every allocation is tagged with the execution owner
  (`fb::ExecutionScope`, `include/foxburrow/vmm_space.hpp:124-133`). An
  allocation beyond the plan is an overdraft that is allowed only from card
  headroom left after every commitment (`gpu.cpp:1358-1372`); otherwise the
  allocator throws "stage allocation exceeds its committed resource plan …
  execution must be replanned" (`src/cuda_allocator.cpp:464-467`).
- Job reservations: the first claim of a job on a card inserts a
  `job@attempt` reservation that survives **between** that job's stages until
  the job moves or goes terminal (`gpu.cpp:1138-1144`, `:1380-1414`,
  `:1548-1592`). `image_families` and per-family `max_parallel` count these
  reservations (`gpu.cpp:1096-1137`, `:1504-1546`). Image families are SDXL,
  SD15, ZImage, Flux2, Anima (`include/foxburrow/model_family.hpp:65-69`);
  queued video drains image work off a card unless the image job already holds
  a reservation there (`gpu.cpp:1091-1095`).

### 1.3 How plans are measured (the rule training must obey)

- Planning executes the **real model code on Meta tensors** with shape-only
  modules, inside `MetaAllocationTraceScope(512, /*graph_pool=*/true)` and
  `MetaOperatorPlanningScope` (SDXL denoise: `src/sdxl_resource_plan.cpp:587-596`;
  VAE: `:185-205`; Anima: `src/anima_pipeline.cpp:1805-1833`).
- The trace allocator replays best-fit slot reuse and records peak, live and
  graph-pool bytes (`src/lora.cpp:52-112`). Custom Meta kernels reproduce the
  **exact CUDA allocation order** of ops whose stock Meta kernels differ:
  `resize_`, `convolution`, `index_select`, `reflection_pad2d`, `flip`,
  `native_layer_norm`, `native_group_norm`, `relu`, `abs.out`, `pow.Scalar`,
  `nan_to_num.out` (`src/meta_operator_plan.cpp:319-335`).
- Convolutions and attentions encountered during the replay become prepared
  native plans (`meta_operator_plan.cpp:258-292`, `src/attention_plan.cpp:357-377`).
  At execution a convolution or attention whose geometry was not declared in
  the committed plan **throws** (`src/convolution_plan.cpp:614-655`,
  `attention_plan.cpp:378-382`).
- The managed cuDNN override replaces only the **forward** ops
  `cudnn_convolution` / `cudnn_convolution_transpose` on the CUDA key
  (`convolution_plan.cpp:673-678`).
- Plans are cached per (stage, key) (`stage_resource_plan.cpp:80-97`); SDXL
  denoise plans are shared through a template cache keyed on architecture
  layout, not content, with a periodic fresh-build equality guard
  (`sdxl_resource_plan.cpp:752-856`).
- Streaming alternatives exist only when the INI opts in (`stream_always`,
  `sdxl_resource_plan.cpp:597-632`).
- CUDA graphs: offered as a **separate alternative** with
  `graph_storage_bytes = workspace_reuse_bytes` and a content key for the graph
  itself (`src/ltx_resource_plan.cpp:205-220`), using `CudaGraphSession`
  (`include/foxburrow/cuda_graph_session.hpp`).

### 1.4 Arena, lifetimes, residency

- One VMM space per device; two granule populations that never share a
  granule: `durable` (weight slots, rings, graph pools) and `workspace`
  (per-job churn, library scratch) (`vmm_space.hpp:163-197`).
- Allocation lifetimes: `Weights`, `Ring`, `Workspace`, `Pool`, `Transient`
  (`include/foxburrow/cuda_arena.hpp:62-84`). Everything a stage allocates
  defaults to `Transient` (`gpu_runner.cpp:734-738`).
- **Stage epoch**: bumped at every stage boundary; any device tensor cached
  across stages must be revalidated, because transient bytes are reissued
  (`cuda_arena.hpp:217-231`, bumped at `gpu_runner.cpp:661`).
- Residency: what is on the card is the arena's tenancy table
  (`include/foxburrow/residency.hpp`). A tenancy has a content `payload`, exact
  `bytes`, an unload hook that **must** return whether the bytes are really gone
  (`residency.hpp:57-109`). Pins keep a tenancy alive across a stage
  (`residency.hpp:229-250`, `TenancyPins`, `:319-387`). Policy pins are
  permanent and distinct from stage pins (`:83-89`, `:123-131`).
- Shared component copies: SDXL UNet/CLIP copies are content-addressed masters
  with one device copy per card, shared by all lanes
  (`src/sdxl_component_owner.cpp:219-564`). At-output LoRA mutates the shared
  copy under a `LoraScope` that is **exclusive** whenever the applied signature
  differs, or while any fp8 layer is still calibrating
  (`sdxl_component_owner.cpp:573-611`).
- Text-encoder LoRA factors are already modelled as part of the plan: their
  device bytes go into `resident_weights_bytes` and their uploads into
  `initial_h2d_bytes` (`src/image_family_resource_plan.cpp:194-198`).

### 1.5 Execution, retry, cancellation, watchdog

- The runner wraps **every** stage in `torch::NoGradGuard`
  (`gpu_runner.cpp:434-441`).
- Per-stage hooks: `report_step(step, total)` drives stage progress and the
  cancel poll (`gpu_runner.cpp:595-625`, `include/foxburrow/progress.hpp:37-42`).
- Success: stream synchronise, learned compute observation, claim release,
  `on_stage_complete` (`gpu_runner.cpp:314-391`).
- OOM: the stage is retried **in place** from its cached inputs
  (`retriable`/`take_or_cached`, `stage.hpp:278-292`, `:375`), then requeued to
  another card (`kMaxRequeues = 2`, `stage.hpp:302-310`). Byte-gate refusals are never
  destructive (`gpu_runner.cpp:932-947`, `cuda_allocator.cpp:557-600`).
- Stall watchdog (`src/work_queue.cpp:1228-1369`): a job is reaped if no stage
  transition happened within `job_stall_deadline_seconds` (default 300,
  `include/foxburrow/config.hpp:883`); a **running** stage is instead bounded by
  `max(5 × observed p95 of its op_tag, 1800 s)`.

### 1.6 Protocol and storage

- WS `claim` carries `kind`, `params`, `job_id`, `attempt_epoch`, and an
  optional single binary frame of `payload_bytes` (`src/http_server.cpp:4410-4501`).
  Inbound frames are capped at 64 MiB (`include/foxburrow/inbound_frame_budget.hpp:11`).
- Results: `result_ready`; payloads over 64 MiB use the REST transport with a
  capability token (`http_server.cpp:1529-1586`).
- The only streamed upload route is `PUT /api/v1/loras/<name>`, written to disk
  in chunks with a 16 GiB ceiling and atomic no-clobber publish
  (`http_server.cpp:3844-3940`, routed at `:4646-4661`). All other bodies are
  capped at 64 MiB (`:4664-4676`).
- Request bytes are charged to the host ledger through a `HostStorageClaim`
  bound to the receive allocation and released when preparation is done
  (`include/foxburrow/encoded_image.hpp:66-102`, e.g. `src/job.cpp:296-298`).
- Per-GPU op gating uses a fixed leaf vocabulary and groups
  (`src/config.cpp:20-60`); atomic job kinds map to a leaf op in
  `src/main.cpp:2275-2278`.
- LoRA key conventions the loader understands (kohya `lora_unet_`/`lora_te1_`/
  `lora_te2_`, `lora_down/up`, `lora_A/B`, `.alpha`, DoRA magnitudes):
  `include/foxburrow/lora_keys.hpp:13-60`, `src/lora.cpp:217-290`, `:582-670`;
  Anima `lora_unet_blocks_N_` / `diffusion_model.blocks.N.` and `lora_te_`
  (`anima_pipeline.cpp:421-427`, `:492-493`, `:910`). A safetensors writer
  exists (`include/foxburrow/safetensors_writer.hpp:47-49`).

### 1.7 Model forward paths relevant to backward

- `LinearImpl::forward_impl` (`include/foxburrow/no_init_layers.hpp:270-398`):
  w4a8 / int8-ConvRot / NVFP4 / native fp8 `_scaled_mm` / bf16 `at::linear`
  base, then at-output LoRA records (`LoraRec`, `:185-199`) accumulated **in
  place** into the GEMM output (`addmm_`, `:347-352`).
- fp8 path: activation quantised by a native kernel, `_scaled_mm`, and
  calibration **mutates shared layer state** on every forward until frozen
  (`no_init_layers.hpp:408-435`, `:478-521`, `:687-729`).
- Defaults: Anima `sage_enabled = true`, `fp8_enabled = true`; SDXL UNet
  `fp8_enabled = false` (`include/foxburrow/runtime_tuning.hpp:15-16`, `:98`).
- Anima self-attention uses `sage_attn_fp8` when enabled
  (`src/cosmos_dit.cpp:167-173`), otherwise `managed_attention`.
- `managed_attention` backends (`attention_plan.cpp:259-350`):
  Flash calls `_scaled_dot_product_flash_attention` (`:294`); Efficient calls
  `_scaled_dot_product_efficient_attention(..., compute_log_sumexp=false, ...)`
  (`:329`); Math (query-tiled) runs `softmax` then `nan_to_num_` **in place**
  on its output (`:343-346`). `managed_attention` refuses dropout (`:354`).
- SDXL UNet feed-forward uses `fused::geglu_fused` (`src/unet.cpp:362`,
  `include/foxburrow/fused_norm.hpp:30`); GroupNorm on channels-last uses
  `fused::group_norm_nhwc` (`no_init_layers.hpp:1880-1889`,
  `include/foxburrow/group_norm_nhwc.hpp:8`).
- Per-job deterministic RNG: `make_job_generator(device, seed)`
  (`src/pipeline.cpp:1135`).

---

## 2. Design (proposed)

### 2.1 Job and DAG shape

- **TODO-J1** Add `JobKind::Train` (`job.hpp:44-51`) and `class TrainJob : Job`
  with `decompose()` returning the full DAG up front, as every job must
  (`job.hpp:248-250`).
- **TODO-J2** The DAG is **segmented**, not one stage per step and not one
  stage for the whole run:

  ```
  train_dataset_prep  (Prep, CPU)            decode, validate, bucket, tokenize
    ├─ train_cache_latents_b0..bN  (GPU)     VAE encode, one per bucket batch
    ├─ train_cache_text_c0..cM     (GPU)     CLIP-L/G or Qwen3, caption variants
    └─ train_segment_0 → … → train_segment_S-1   (GPU, chained by `after`)
         └─ train_export (Atomic, CPU)       kohya-format safetensors + result
  ```

  Why segments:
  - The DAG must be complete at admission (`job.hpp:248-250`). A per-step DAG
    would be thousands of stages, each paying a placement tick
    (`scheduler_driver.cpp:564-1142`) and a physical claim
    (`gpu.cpp:1155-1257`).
  - A whole-run stage would exceed the running-stage bound
    (`work_queue.cpp:1228`, `:1347-1359`) and block every other lane's
    rebalancing for its whole duration.
  - Segments keep each optimizer step identical in shape inside a stage, so one
    plan and optionally one captured graph serve every step in it.
- **TODO-J3** Segment length K is chosen at decompose so that one segment's
  predicted wall time is well under the 300 s gap deadline and far under the
  1800 s running floor. It is recomputed only from the learned
  per-representation compute cost (`stage_resource_plan.cpp:195-271`), never a
  constant per family.
- **TODO-J4** Segments are ordered by control edges (`declare_after`,
  `stage.hpp:366-367`). Training state does **not** travel on the stage bus; it
  lives in residency (§2.3).
- **TODO-J5** Segments stay on the job's exclusive card (TODO-A2b). Each one is
  still a normal, independently admitted stage whose state is restorable from
  its host master (§2.3), so a failure requeue can move it.
- **TODO-J6** Per-epoch samples are generated as ordinary `Generate` jobs that
  reference the epoch checkpoint published into the LoRA directory (§2.7). No
  sampler code is duplicated inside training.

### 2.2 Frozen base weights: share the inference copy, never mutate it

- **TODO-W1** A training segment's plan retains exactly the inference
  component keys (`retained_components`, as SDXL denoise does with
  `prepared.unet_key`, `sdxl_resource_plan.cpp:541`, `:847-848`; Anima DiT key,
  `anima_pipeline.cpp:1777-1778`). Claim admission then credits the already
  resident copy as shared (`gpu.cpp:1235-1247`). No second copy of the UNet/DiT
  is ever loaded for training.
- **TODO-W2** Training must never write into the shared module. In particular
  it must not use `LinearImpl::loras` (`no_init_layers.hpp:1697`) or a
  `LoraScope`, because a differing signature takes the copy **exclusive**
  (`sdxl_component_owner.cpp:573-601`) and would serialise every inference lane
  on that card behind a training segment.
  - Add a **call-scoped, thread-local `TrainingAdapterScope`** consulted by
    `LinearImpl::forward_impl` (after the base GEMM, `no_init_layers.hpp:336`),
    by `Conv2dImpl` (`:1779`), and by the affine norm layers (`:1842`, `:1934`).
  - It maps a module identity to that segment's adapter tensors and computes
    the delta functionally (no in-place write into a tensor autograd still
    needs).
  - With no scope installed, the inference hot path is byte-for-byte
    unchanged.
- **TODO-W3** fp8 calibration on the shared copy mutates layer state per
  forward (`no_init_layers.hpp:478-521`, `:687-729`). Training forwards must
  not advance calibration. Admission of a training segment against a copy that
  is still calibrating must be refused (the same predicate as
  `access_unet`, `sdxl_component_owner.cpp:590-599`), or the training path must
  use the frozen/dynamic scale without touching counters.
- **TODO-W4** Representation per card, decided by plan alternatives, not by
  family constants:
  - bf16/fp16 dense base: `at::linear` (`no_init_layers.hpp:327`) is
    differentiable with respect to its input with frozen weights.
  - fp8 base (cards with fp8 tensor cores, the same test
    `fp8::has_fp8_tensorcores` used at `sdxl_resource_plan.cpp:555`, `:572`):
    add `FrozenScaledLinear`, a custom autograd `Function`. The forward is the
    existing `fp8_forward` output. The backward computes only
    `dX = dY · Wᵀ` (one GEMM: fp8 `_scaled_mm` against the transposed weight
    where supported, else per-layer dequantised bf16 inside the plan's
    workspace). No weight gradient.
  - Owner ruling: the fp8 base is allowed only when the result needs no
    conversion anywhere else (TODO-F5). The adapter is always trained and
    stored in the 16-bit compute dtype against the original module names. No
    fp8 scales, calibration values or quantised-layout facts may enter the
    adapter or its file.
  - nvfp4 / int8 / w4a8 bases: the same pattern with dequant-backward, or
    excluded from training alternatives. This is decided per representation
    and recorded in the plan's `representation` string so learned costs stay
    separate.

### 2.3 Training state: an evictable, host-mastered resident component

- **TODO-S1** The adapter parameters, their gradients, optimizer state (AdamW
  `m`,`v`; Adafactor row/col factors; Prodigy state) and the EMA copy form one
  **training-state tenancy** per (job, attempt). It is registered through the
  existing residency API (`ComponentTenancy`, `residency.hpp:57-109`):
  - `payload` is unique to (job, attempt, committed step), so it can never
    receive false sharing credit.
  - `bytes` is computed exactly from the adapter shapes × dtypes.
  - `pinned_by_policy = false`.
  - `unload` writes back to the host master (if dirty) on the lane stream,
    then frees, returning true only when the bytes are really gone.
- **TODO-S2** It is allocated in the **durable** band with the `Weights`
  lifetime (`vmm_space.hpp:163-197`, `cuda_arena.hpp:62-84`). That way it never
  shares a granule with transient churn and it survives the stage-epoch reset
  (`cuda_arena.hpp:217-231`). Nothing about training is cached in a stage-local
  transient across stage boundaries.
- **TODO-S3** Every segment plan lists it in `retained_components` and counts
  it:
  - its bytes in `resident_weights_bytes`;
  - its restore upload in `initial_h2d_bytes` and in `component_transfers`;

  exactly as text-LoRA factors are counted (`image_family_resource_plan.cpp:194-198`).
  When it is already resident on the chosen card, claim credits it as shared
  (`gpu.cpp:1235-1247`). When it was evicted, the plan pays the upload. The
  scheduler therefore naturally prefers the card that holds it without ever
  pinning it between segments (no retention pins).
- **TODO-S4** Host master: the authoritative state lives in host RAM charged
  through a `HostStorageClaim`, the same ledger used for request bytes
  (`encoded_image.hpp:66-102`). It is also persisted to disk at every committed
  segment (§2.6).
- **TODO-S5** Commit protocol, so the in-place OOM retry
  (`stage.hpp:278-292`) is idempotent:
  - a segment starts from the committed version `v`;
  - optimizer steps update the device copy in place;
  - at segment end, after `TraceBracket::complete()`'s stream synchronise
    (`gpu_runner.cpp:666-678`), the state is written back to the host master
    and version `v+1` is committed.
  - A retry or requeue that finds the device copy's version ≠ `v` restores
    from the host master. A failed segment therefore never leaves a half-applied
    segment visible.
- **TODO-S6** The write-back's device→host bytes and the host copy are charged:
  D2H transfer in the plan's transfer accounting, host bytes in the host ledger.

### 2.4 Cached latents and text embeddings: resident components

- **TODO-C1** Cached VAE latents (per image, per bucket) and caption embeddings
  form a **dataset-cache tenancy**. Its `payload` is the content hash of
  (dataset bytes, base model VAE/text-encoder payloads, bucket table, caption
  variants), so a second job on the same dataset and base model gets a genuine
  shared credit.
- **TODO-C2** It is computed by the `train_cache_*` stages using the
  **existing** encoders and their **existing** plans: SDXL VAE encode
  (`sdxl_vae_resource_plans`, `sdxl_resource_plan.cpp:101-245`), SDXL CLIP
  (`sdxl_text_resource_plans`, `:466-511`), Anima Qwen-Image VAE and Qwen3 text
  (`anima_pipeline.cpp:1693-1833`, `image_family_resource_plan.cpp:101-201`).
  Outputs are published to the host master. Training segments never load a VAE
  or a text encoder.
- **TODO-C3** Segments retain the dataset-cache component and pay its upload
  only when it is not resident, exactly like the training state.
- **TODO-C4** Caption shuffle / tag dropout: pre-encode K variants per caption
  in `train_cache_text`, chosen per step by the deterministic RNG (§2.5). The
  text encoder never enters a training segment's working set. K is part of the
  cache payload.

### 2.5 The training step (inside `TrainSegmentStage::run`)

- **TODO-T1** Re-enable autograd **inside** the segment
  (`torch::AutoGradMode enable(true)`), since the runner disables it for every
  stage (`gpu_runner.cpp:441`). Base weights stay `requires_grad == false`;
  only adapter tensors are leaves.
- **TODO-T2** Deterministic RNG per (job seed, global step) via
  `make_job_generator` (`pipeline.cpp:1135`). Timesteps, noise, caption-variant
  choice and bucket order are reproducible. An in-place retry recomputes the
  identical step.
- **TODO-T3** Objectives:
  - SDXL: ε-prediction and v-prediction (+ zero-terminal-SNR), matching the
    inference sigma schedule code the sampler already uses.
  - Anima: flow matching with the same shift/timestep convention as
    `stage_dit_sample`.
  - Both: min-SNR weighting, noise offset, multires noise, optional
    logit-normal timestep sampling.
- **TODO-T4** Mixed precision follows the resident representation. SDXL
  resident weights use the dispatcher's inference dtype
  (`image_family_resource_plan.cpp:215`, SDXL plans use
  `prepared.inference_dtype`). If that is fp16, the segment carries a dynamic
  loss scale in the training-state component (skip-step on overflow). Anima is
  bf16 (`anima_pipeline.cpp:1697`) and needs no scaling.
- **TODO-T5** Cancellation and progress: call `report_step(step, total)` every
  optimizer step (`progress.hpp:42`, wired at `gpu_runner.cpp:595-622`). Cancel
  is observed at step boundaries; the committed version is untouched.
- **TODO-T6** Gradient checkpointing: a per-block custom autograd `Function`
  (save block input; recompute the block forward with grad in backward). The
  checkpoint granularity — none, every block, every Nth block, attention-only
  — is offered as **plan alternatives**, each replayed and priced. This is
  exactly how tiling and attention-tile alternatives are already offered and
  chosen (`sdxl_resource_plan.cpp:523-645`, `stage_resource_plan.cpp:330-576`).
  A roomy card picks no recompute; a 12 GiB card picks the cheapest one that
  fits.
- **TODO-T7** Optimizers as fused multi-tensor CUDA kernels (one launch per
  step over all adapter tensors): AdamW, Adafactor, Prodigy (schedule-free
  variant), plus fused global-norm gradient clipping and EMA update. Their
  scratch is declared in the plan's workspace.

### 2.6 Planning a segment exactly (no estimates)

- **TODO-P1** `TrainSegmentStage::resource_plans` replays **one full optimizer
  step** on Meta, following the existing pattern (shape modules,
  `MetaAllocationTraceScope(512, true)`, `MetaOperatorPlanningScope`):
  - forward with the `TrainingAdapterScope`;
  - loss;
  - `backward()` on Meta;
  - the optimizer step.

  This yields `activation_bytes`, `workspace_reuse_bytes` (best-fit pool) and
  every native convolution and attention plan
  (`sdxl_resource_plan.cpp:587-596` is the model). The forward/backward
  activation peak is therefore measured from the actual autograd graph, not
  estimated.
- **TODO-P2** Every backward op that executes on CUDA must have a Meta
  implementation reproducing its **exact CUDA allocation order**, registered
  alongside `install_meta_operator_planning` (`meta_operator_plan.cpp:319-335`).
  Minimum set, each verified against its installed CUDA kernel:
  - `convolution_backward` (data gradient; weight gradient only for LoCon);
  - `native_group_norm_backward`, `native_layer_norm_backward`;
  - `_scaled_dot_product_flash_attention_backward`,
    `_scaled_dot_product_efficient_attention_backward`;
  - the cuDNN SDPA backward if that backend is adopted;
  - `gelu_backward`, `silu_backward`, `_softmax_backward_data`;
  - `mm`/`addmm`/`bmm` gradient forms;
  - `sum`/`mean` reductions;
  - the custom `FrozenScaledLinear` and checkpoint functions;
  - the fused GeGLU / NHWC GroupNorm backward kernels (§2.8).

  A missing mirror means an unknown allocation, so the plan must stay
  `complete = false` (`stage_resource_plan.hpp:126-129`).
- **TODO-P3** Managed backward convolutions. Today only the forward cuDNN ops
  are overridden (`convolution_plan.cpp:673-678`); backward would run stock
  `cudnn_convolution_backward*` with unplanned workspace. Override the
  backward-data (and, for LoCon, backward-filter) ops the same way:
  - prepared from geometries recorded during the Meta replay;
  - executed from the committed plan;
  - throwing on an undeclared geometry, exactly as the forward does
    (`convolution_plan.cpp:614-655`).
- **TODO-P4** Attention for training:
  - **Flash:** the call is already differentiable (`attention_plan.cpp:294`).
    Its backward geometry and workspace must be part of the plan.
  - **Efficient:** must request `compute_log_sumexp = true` for training
    (today `false`, `attention_plan.cpp:329`). Add a training flag to
    `AttentionGeometry` so inference plans are unchanged.
  - **Math (query-tiled):** its in-place `nan_to_num_` on the softmax output
    (`attention_plan.cpp:345`) breaks autograd. The training variant uses an
    out-of-place form.
  - **Sage** (`cosmos_dit.cpp:167-171`) has no backward. Training segments
    plan and execute Anima self-attention through `managed_attention`
    regardless of `[anima] sage`.
- **TODO-P5** Plan cache key = (card, layout hash of the base architecture, base
  representation, adapter type/rank/targets signature, bucket shape, batch,
  checkpoint granularity, dtype, loss scaling on/off). Reuse the
  template-with-guard pattern including the periodic fresh-build equality check
  (`sdxl_resource_plan.cpp:752-856`).
- **TODO-P6** One segment = one bucket shape and batch. The decomposer orders
  steps so each segment draws from a single bucket. Every step in a segment is
  then covered by one exact plan, and graph capture (TODO-P7) applies.
- **TODO-P7** CUDA graph alternative: capture one full optimizer step per
  segment with `CudaGraphSession` and replay it K times. Offered exactly as LTX
  offers it: a separate alternative whose `graph_storage_bytes =
  workspace_reuse_bytes`, retaining a graph content key, with
  `operator_invocations` collapsed to the step count
  (`ltx_resource_plan.cpp:205-220`). The eager alternative is always offered
  too.
- **TODO-P8** No streaming alternative unless the INI's `stream_always` opts in,
  mirroring SDXL (`sdxl_resource_plan.cpp:597-632`).
- **TODO-P9** `complete = true` only once every allocation family above (state,
  dataset cache, activations, library workspace, graph pool, optimizer scratch,
  D2H staging) is declared.

### 2.7 Protocol

- **TODO-R1** `claim` kind `"train"` (`http_server.cpp:4440`). The params
  object carries:
  - base model and the SDXL/Anima family;
  - adapter type, rank, alpha and targets;
  - optimizer settings and schedule;
  - total steps or epochs, buckets and resolution;
  - caption variant count;
  - seed;
  - dataset content hash;
  - resume token (§2.8).
- **TODO-R2** Dataset upload: add a streamed, authenticated, content-addressed
  `PUT /api/v1/datasets/<sha256>` modelled on the LoRA PUT. It streams to disk,
  verifies the hash, and publishes atomically without clobbering
  (`http_server.cpp:3844-3940`, routing beside `:4646-4661`). Datasets do not
  fit the 64 MiB claim payload cap (`inbound_frame_budget.hpp:11`). Reading the
  dataset into RAM during `train_dataset_prep` charges a `HostStorageClaim`,
  released when preparation is done (`encoded_image.hpp:66-102`).
- **TODO-R3** Progress: extend `job_event` beyond `progress_pct`
  (frame described at `http_server.cpp:555`, built at `:6782`, `:7027`) with `step`, `total_steps`, `loss` (EMA), `lr` and
  `epoch` while keeping the existing fields.
- **TODO-R4** Checkpoints: at each epoch boundary `train_export`-style write a
  kohya-format safetensors (`safetensors_write`, `safetensors_writer.hpp:47-49`)
  into the LoRA directory, using the same atomic publish as the PUT route, so
  the existing inventory advertises it and ordinary generate jobs can sample
  it. Announce it with a new `train_checkpoint` frame (name, epoch, sha256).
- **TODO-R5** Final result through `result_ready` (REST transport above
  64 MiB, `http_server.cpp:1575-1586`) plus the published LoRA-dir file.
- **TODO-R7** Dataset limits and cleanup (owner ruling):
  - `train_dataset_prep` rejects a dataset over 1000 images as a terminal,
    non-retryable job error.
  - The uploaded dataset, the persisted training-state checkpoints and the
    per-epoch checkpoint files are deleted from disk when the bot acknowledges
    the final result (the existing `result_ack` path, `http_server.cpp:4405-4409`)
    or when the job is cancelled or fails terminally.
  - Literal paths only, derived from the job's own content hashes. Never a
    wildcard.
- **TODO-R6** Advertise `train` in the welcome `job_kinds`
  (`include/foxburrow/dispatcher.hpp:757-768`).

### 2.8 Writer formats

- **TODO-F1** SDXL: write kohya `lora_unet_*` stems with `lora_down`/`lora_up`
  and `.alpha`. Text-encoder adapters (optional) use `lora_te1_`/`lora_te2_`.
  CLIP-G's fused `in_proj` must be written as split q/k/v the loader expects.
  Names are generated as the exact inverse of the loader's mapping
  (`lora_keys.hpp:13-60`, `lora.cpp:217-290`).
- **TODO-F2** Anima: write `lora_unet_blocks_N_*` (DiT) and `lora_te_*` (Qwen3)
  as recognised at `anima_pipeline.cpp:492-493`, `:910`. Record the block count,
  since the 40-block variant re-addresses 28-block files.
- **TODO-F3** LoHa/LoKr/DoRA/LoCon tensors use the suffixes the loader already
  accepts (`lora_keys.hpp:53-60`, `lora.cpp:582-670`). Metadata records base
  model payload hash, steps, rank, alpha, optimizer and dataset hash.
- **TODO-F5** Cross-worker compatibility (owner condition for fp8 training).
  The file must load and apply with no conversion step on every worker, on any
  base representation:
  - standard kohya/ComfyUI keys and fp16/bf16 tensors only;
  - no foxburrow-private metadata required to apply it.

  Acceptance: a LoRA trained on an fp8 base, applied to the 16-bit base on
  another worker, must match the same LoRA applied on the training card within
  the tolerance used for 16-bit-trained LoRAs. Run both the bake path and the
  at-output path.
- **TODO-F4** Round-trip test: every written file is re-loaded through the
  existing LoRA loader in the same build. The trained adapter's forward output
  must match the at-output application within tolerance.

### 2.9 Scheduling policy integration

- **TODO-A1** Op gating: add the leaf op `train_step` to `known_op_tags`, a
  `train` group (`config.cpp:20-60`), op-tag normalisation for
  `sdxl_train_segment` / `anima_train_segment`, and `{"train","train_step"}` in
  the kind table (`main.cpp:2275-2278`). A card can then be allowed or denied
  training by INI.
- **TODO-A2** Whole-card exclusivity (owner decision 2026-10-06, §3). A training
  job owns its card for the whole run, the way a video job does today
  (`video:1`, exclusive against image families, `gpu.cpp:1109-1118`,
  `:1528-1543`), but stricter: **nothing else** may hold a job reservation on
  that card while a training reservation exists, and a training job may not
  take a card that holds any other reservation.
  - Add a policy family `train` (stage policy family for `TrainJob`,
    `scheduler_driver.cpp:490-499`) with an INI cap `train:1`. Extend
    `Gpu::try_claim_stage` (`gpu.cpp:1091-1137`) and `Gpu::accepts_job_family`
    (`:1504-1546`) with that two-way exclusion.
  - The reservation persists across segment gaps, as reservations already do
    (`gpu.cpp:1138-1144`, `:1548-1592`), so no other job can slip onto the
    card between segments.
  - **Video waits.** Video demand must not interrupt a training job:
    - `video_demanded()` must not refuse the training job's own later segments
      (`gpu.cpp:1091-1095` already exempts a job that holds its reservation);
    - the video-drain chooser (`scheduler_driver.cpp:326-482`) must treat a
      training-reserved card as unavailable rather than draining toward it.
  - Exclusivity is **job admission only**. Every byte is still admitted through
    exact plans and the arena (§2.2–2.6). Idle residents of other models on the
    card stay ordinary evictable rows: a training plan may evict them through
    the normal priced path (`stage_resource_plan.cpp:286-328`). They are never
    force-flushed, and nothing is reserved.
- **TODO-A2b** Card affinity. Because the card is exclusive, every segment of a
  job is placed on the card that holds its reservation (the existing
  reservation-follow behaviour, `scheduler_driver.cpp:1079-1082`). Migration
  happens only through failure handling (requeue after OOM,
  `stage.hpp:302-310`), restoring state from the host master.
- **TODO-A2c** Use the whole card: run at full speed with no co-tenant.
  - Plans may choose the largest batch and the least recompute the arena admits
    (TODO-T6).
  - Parallelise within the one GPU wherever it helps:
    - latent-cache and text-cache stages run concurrently on the card's
      parallel lanes (independent DAG roots, `parallel_stages`);
    - the next batch's cached tensors are staged on a copy stream during the
      current step;
    - the per-segment state write-back (TODO-S5) overlaps the next segment's
      first steps on a separate stream, fenced before the next commit;
    - dataset decode/bucketing uses parallel CPU threads in
      `train_dataset_prep`.
  - Nothing crosses to a second GPU.
- **TODO-A3** Urgency: training jobs carry a low service tier and the bot's
  `urgency_budget_ms` (`job.hpp:162-173`), so the urgency sort
  (`scheduler_driver.cpp:654-667`) keeps interactive generation first.
- **TODO-A4** Watchdog: segment K (TODO-J3) keeps every running segment far
  below `max(5 × p95, 1800 s)`. A segment waiting more than the 300 s gap
  deadline for placement reaps the attempt (`work_queue.cpp:1336-1369`). The
  bot's re-claim then resumes from the persisted checkpoint (TODO-S4) instead
  of restarting.

### 2.10 Kernels to add or borrow

- **TODO-K1** GeGLU backward (fused) for `fused::geglu_fused`
  (`unet.cpp:362`): straightforward elementwise kernel, written here.
- **TODO-K2** NHWC GroupNorm (+SiLU) backward for `fused::group_norm_nhwc`
  (`no_init_layers.hpp:1880-1889`): port a BSD-licensed NHWC group-norm
  backward (NVIDIA Apex `group_norm` contrib), adapted to the arena (no private
  allocations; scratch declared in the plan). Owner approved copying Apex's
  kernel source into the tree (2026-10-06); keep its BSD license notice with
  the file.
- **TODO-K3** Fused multi-tensor optimizers and clip/EMA (TODO-T7).
- **TODO-K4** `FrozenScaledLinear` backward GEMM (TODO-W4).
- **TODO-K5** Fused LoRA epilogue: forward `X·W + s·(X·A)·B` and backward
  `dX += s·(dY·Bᵀ)·Aᵀ`, `dA`, `dB` reusing the already-materialised `X·A`. The
  existing forward is two GEMMs (`no_init_layers.hpp:347-352`).

---

## 3. Owner decisions

Answered 2026-10-06:

1. **No co-running.** While a training job runs, nothing else runs on its card.
   Training uses the card as hard as possible to finish quickly, and
   parallelises whatever benefits from it on that same GPU only (TODO-A2,
   TODO-A2c).
2. **Video waits** for the whole training job; training does not yield
   (TODO-A2).
3. **Test cards: glucose RTX 5090 and RTX 5080.** Gate training on with
   `allow_ops` on those two only for now (TODO-A1).
4. **Copy Apex's NHWC GroupNorm backward kernel** into the tree, adapted to the
   arena (TODO-K2).

5. **fp8 base allowed** when the plan measures it faster, **on condition** that
   the trained LoRA is fully compatible on every other worker without any
   runtime conversion (TODO-W4, TODO-F5).
6. **Datasets: at most 1000 images.** The dataset and the intermediate
   checkpoints are deleted from the burrow once the bot has acknowledged the
   final result (TODO-R2, TODO-R7).

## 4. Known unknowns (not yet read)

- `Scheduler::score_and_pick` body (`src/scheduler.cpp:422`) and the placement
  scoring weights: needed to confirm segment migration pricing.
- `VmmSpace::claim_execution` / `project_execution` internals
  (`src/vmm_space.cpp`): needed to confirm how a durable tenancy registered
  mid-stage is funded against the claim.
- The sampler/sigma code paths used by SDXL and Anima for exact
  objective parity (TODO-T3).
- `CudaGraphSession` capture constraints with autograd (capture of backward
  and optimizer in one graph).
- Host ledger internals (`HostStorageClaim`, host domains) for TODO-S4/S6.

## 5. Implementation order

1. Autograd-capable training path with no memory integration shortcuts:
   `TrainingAdapterScope`, `FrozenScaledLinear`, out-of-place training
   attention variants, managed backward convolutions, checkpoint function.
2. Meta mirrors for every backward op (TODO-P2) and the full-step Meta replay
   (TODO-P1). Plans are `complete` only after this.
3. Training-state and dataset-cache tenancies with host masters and the commit
   protocol (TODO-S*, TODO-C*).
4. `TrainJob`, DAG, segment stage, cache stages, export (TODO-J*).
5. Protocol: claim kind, dataset PUT, progress, checkpoints, welcome
   (TODO-R*).
6. Policy: op gate, families, urgency (TODO-A*).
7. Performance alternatives: graph capture, checkpoint granularities, fused
   kernels (TODO-P7, TODO-T6, TODO-K*).
8. Validation through the real daemon protocol: train on a fixed dataset and
   compare loss curves and sampled outputs against a reference trainer on the
   same data, steps and seed. Then run it concurrently with production-shaped
   generation on the same cards and verify zero plan overdrafts
   (`cuda_allocator.cpp:464-467`), no inference lane serialised behind training
   (TODO-W2), and identical inference outputs with and without a concurrent
   training job.
