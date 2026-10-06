# LoRA training in foxburrow — implementation plan

Status: **design complete, nothing implemented.** Every statement about
existing behaviour was established by reading the source at commit
`f2f4f923` and is cited `file:line`. Design documents were deliberately not
used as a source. Owner decisions are recorded in §3.

Goal: native C++ LoRA training for **SDXL** and **Anima**, built into the
burrow as ordinary queued work:
- claimed over the existing WebSocket;
- decomposed into stages and placed by the existing scheduler;
- admitted by exact resource plans and funded by the one VRAM arena;
- retried, cancelled, reaped and reported exactly like generation.

A training job owns its card for its whole run (owner decision), but every
byte it uses still goes through the same plans and arena as SDXL.

---

## 1. How the burrow works today (read from code)

### 1.1 Job → stage DAG

- A job is a `Job` subclass with a `JobKind`
  (`include/foxburrow/job.hpp:44-51`). It declares its **complete** stage graph
  in `decompose()` before any GPU work (`job.hpp:248-250`).
- The scheduler thread decomposes jobs and admits the whole DAG
  (`src/scheduler_driver.cpp:297-314`, `WorkQueue::admit_stage_dag`,
  `src/work_queue.cpp:226`). Stage ids are positional (`stage.hpp:51-59`).
- Edges are data (`declare_input`) or control-only (`declare_after`,
  `stage.hpp:120-124`, `:366-367`). Outputs are refcounted by declared consumer
  count (`stage.hpp:63-66`).
- `Prep`-role stages run on bounded CPU lanes, not GPUs. A Prep stage refused
  for host capacity is deferred and retried (`scheduler_driver.cpp:577-649`).
- Example DAGs:
  - SDXL (`src/stage_decomposers.cpp:1719-1815`);
  - Anima (`stage_decomposers.cpp:2892-2954`), where every GPU stage depends on
    a per-stage storage-preparation stage.

### 1.2 Placement

- **Loop** (`scheduler_driver.cpp:277-324`), every wake or 5 s: decompose,
  video-drain reconciliation, pool tick, reap terminal, reap stalled.
- **Tick** (`scheduler_driver.cpp:564-1142`): pool ready stages, pre-build plans
  for every candidate card in parallel (`:514-561`), sort by urgency
  (`:654-667`), call `Scheduler::place` (`:898`), then commit physically with
  `Gpu::try_claim_stage` (`:980`), move the job reservation to that card
  (`:1079-1082`), and push to the lane runner (`:1111`).
- **`Scheduler::score_and_pick`** (`src/scheduler.cpp:422-1055`):
  1. Hard gates: lane online, op allowed (`gpu_op_allowed`), model allowed,
     `accepts_job_family(model_ref.family, job, attempt)` (`:615`, `:686`),
     edge cap, and an admissible plan selection (`:532-546`).
  2. One stage per lane: a busy lane or one with pending work is skipped
     (`:708-712`).
  3. Rank: `value()` over eviction, compute, transfer and residency credit
     (`:714-814`), with forcing for urgent jobs (`:875-920`).
- **Plan selection** prices each alternative's compute (learned per
  representation, with a FLOP-based cold prior,
  `src/stage_resource_plan.cpp:195-271`), transfer (`:273-284`), and eviction
  (Pareto frontier over unpinned residents, `:286-328`), then projects it
  against the arena (`:330-576`).

### 1.3 Admission and funding

- `Gpu::try_claim_stage` (`src/gpu.cpp:1039-1356`):
  - family/parallelism gates against job reservations (`:1091-1137`);
  - reservation insert (`:1138-1144`);
  - plan re-selection (`:1154-1174`);
  - pins on retained components (`:1212-1226`);
  - shared credit from exact live allocations of pinned rows (`:1235-1247`);
  - `arena()->claim_execution(owner, {durable, workspace, external}, shared)`
    with one settle-and-retry (`:1248-1256`);
  - commit of the plan onto the stage (`:1257`).
- `VmmSpace` accounting (`src/vmm_space.cpp`):
  - A claim's remaining budget per kind is
    `budget − shared − (usage − usage already shared)` (`:2471-2481`).
  - Total held = funded spans + every claim's unspent remainder, rounded to
    granules (`:2483-2515`).
  - Each span is funded to the current `ExecutionScope` owner, in the kind given
    by its band (`:2554-2593`).
  - Overdraft beyond the plan is allowed only from free card headroom
    (`:2517-2552`); otherwise the allocator throws "exceeds its committed
    resource plan" (`src/cuda_allocator.cpp:464-467`).
  - `release_execution` drops the claim, but **funded spans outlive it** —
    outputs, residents, graph pools (`vmm_space.cpp:2709-2722`).
- Sharing: a claim may name live published spans; they reduce what the claim
  can still allocate, so nothing is counted twice
  (`vmm_space.cpp:2646-2669`, `:2681-2707`).

### 1.4 Arena bands, lifetimes, residency

- Two granule populations, `durable` and `workspace`, which never share a
  granule (`include/foxburrow/vmm_space.hpp:163-197`).
- Lifetimes (`include/foxburrow/cuda_arena.hpp:62-84`); stage default
  `Transient` (`src/gpu_runner.cpp:734-738`).
  - `Weights`, `Ring` and `Pool` route **durable**.
  - A `Weights` allocation outside a slot fill or ring becomes a durable span
    whose resource name is `WeightTenantScope::current()`
    (`src/cuda_arena.cpp:2992-3106`).
- Stage epoch is bumped at every stage boundary. Device tensors cached across
  stages are invalid unless durable (`cuda_arena.hpp:217-231`;
  `gpu_runner.cpp:661`).
- Residency rows (`include/foxburrow/residency.hpp:57-131`):
  - `CardResidency::adopt` snapshots the arena spans named with the row's tenant
    and keeps the newest up to `bytes` (`src/residency.cpp:86-113`).
  - `allocation_refs` returns them for claim sharing (`residency.cpp:162-169`).
  - Unload hooks must return true only when the bytes are really gone.
  - Stage pins vs policy pins (`residency.hpp:83-131`, `:229-250`);
    `TenancyPins` (`:354-420`).
- Shared SDXL copies are one per card for all lanes; at-output LoRA takes a
  `LoraScope`, which is exclusive when the signature differs or fp8 is
  calibrating (`src/sdxl_component_owner.cpp:219-611`).
- Text-encoder LoRA factors are counted inside plans: resident bytes plus
  uploads (`src/image_family_resource_plan.cpp:194-198`).

### 1.5 How plans are measured

- The real model code runs on Meta with shape-only modules under
  `MetaAllocationTraceScope(512, graph_pool=true)` + `MetaOperatorPlanningScope`:
  - SDXL denoise (`src/sdxl_resource_plan.cpp:516-647`), VAE (`:101-245`),
    CLIP (`:466-511`);
  - Anima (`src/anima_pipeline.cpp:1693-1833`), Qwen3 text
    (`image_family_resource_plan.cpp:101-201`).
- The trace allocator replays best-fit reuse and reports peak, live and pool
  bytes (`src/lora.cpp:52-112`).
- Custom Meta kernels reproduce the exact CUDA allocation order for the ops
  listed at `src/meta_operator_plan.cpp:319-335`.
- Convolution and attention geometries seen during the replay become prepared
  native plans. At runtime, an undeclared geometry **throws**
  (`src/convolution_plan.cpp:614-655`; `src/attention_plan.cpp:357-382`).
- Only the **forward** cuDNN convolution ops are overridden
  (`convolution_plan.cpp:673-678`).
- Plans are cached per stage/key (`stage_resource_plan.cpp:80-97`). SDXL denoise
  uses a layout-keyed template cache with a periodic fresh-build equality guard
  (`sdxl_resource_plan.cpp:752-856`).
- Streaming alternatives exist only when the INI opts in
  (`sdxl_resource_plan.cpp:597-632`).
- A CUDA graph is a separate alternative: `graph_storage_bytes =
  workspace_reuse_bytes`, retaining a graph content key
  (`src/ltx_resource_plan.cpp:205-220`).
  - Capture holds a process-wide capture gate (`vmm_space.hpp:440-457`).
  - A session is bound to its creating thread and stream
    (`src/cuda_graph_session.cpp:150-154`).

### 1.6 Execution, retry, watchdog

- The runner wraps **every** stage in `torch::NoGradGuard`
  (`gpu_runner.cpp:434-441`).
- `report_step(step, total)` drives progress and the cancel poll
  (`gpu_runner.cpp:595-625`; `include/foxburrow/progress.hpp:37-42`).
- **Failure handling:**
  - OOM → in-place retry from cached inputs (`stage.hpp:278-292`, `:375`), then
    a cross-card requeue (`kMaxRequeues = 2`, `stage.hpp:302-310`).
  - Byte-gate refusals never torch (`gpu_runner.cpp:932-947`).
  - Host-pool exhaustion bounces the job as capacity (`gpu_runner.cpp:995-1008`).
- **Watchdog** (`src/work_queue.cpp:1228-1369`):
  - gap between stage transitions: `job_stall_deadline_seconds`, default 300
    (`include/foxburrow/config.hpp:883`);
  - running stage: `max(5 × p95 of its op_tag, 1800 s)`.

### 1.7 Protocol, host memory, config

- **WS `claim`:** `kind`, `params`, `job_id`, `attempt_epoch`, and one optional
  binary frame (`src/http_server.cpp:4410-4501`). Frames are capped at 64 MiB
  (`include/foxburrow/inbound_frame_budget.hpp:11`).
- **`result_ready`:** REST transport above 64 MiB (`http_server.cpp:1529-1586`).
  `result_ack` is at `:4405-4409`.
- **Streamed upload:** only `PUT /api/v1/loras/<name>` streams to disk; it has a
  16 GiB cap, atomic no-clobber publish, and inotify advertising
  (`http_server.cpp:3844-3940`, routed `:4646-4661`). Other bodies are capped at
  64 MiB (`:4664-4676`).
- **`job_event`:** frames built at `http_server.cpp:6782`, `:7027`. Welcome
  `job_kinds` comes from `include/foxburrow/dispatcher.hpp:757-768`.
- **Host memory:** `ModelPool::reserve_host` returns a `HostReservation`
  (a `HostStorageClaim`), with `top_up` funds, transactions, and
  `adopt_existing_host` (`include/foxburrow/model_cache.hpp:196-300`). Request
  bytes are funded through it (`src/job.cpp:60-67`).
- **Gating:**
  - Stage op tags with a family prefix (`sdxl_`, `anima_`, …) are fenced by
    that family's `deny_capabilities` entry (`src/config.cpp:111-122`).
  - Bare leaf tags are fenced by aux capabilities (`config.cpp:141-162`).
  - `canonical_gate_op` maps tags to leaf ops by substring (`config.cpp:78-107`).
  - Capabilities are derived from ops and then minus `deny_capabilities`
    (`config.cpp:230-311`); the vocabulary is at `:315-327`.
- **`accepts_job_family`:** returns `true` immediately for `ModelFamily::Unknown`
  (`gpu.cpp:1504-1506`). Tag, bgremove and upscale jobs therefore bypass family
  exclusion.
- **Glucose config:**
  - 5090 is `parallel_stages = 4`, `max_parallel = sdxl:3, ltx:1, h3:1, anima:1,
    video:1, image_families:1` and serves tag and bgremove;
  - 5080 denies `anima`, `tag` and `bgremove`, with one lane
    (`conf/foxburrow.ini:467-491`, `:497-584`).

### 1.8 Model code relevant to training

- **`LinearImpl::forward_impl`** (`include/foxburrow/no_init_layers.hpp:270-398`):
  - quantised bases: w4a8, int8-ConvRot, NVFP4, fp8 `_scaled_mm`, else bf16/fp16
    `at::linear`;
  - at-output `LoraRec` (`:185-199`) accumulated in place with `addmm_`
    (`:347-352`);
  - fp8 calibration mutates shared layer state (`:478-521`, `:687-729`).
- **Defaults:** Anima `sage_enabled = true`, `fp8_enabled = true`; SDXL UNet
  `fp8_enabled = false` (`include/foxburrow/runtime_tuning.hpp:15-16`, `:98`).
- **Attention:**
  - `managed_attention` backends (`attention_plan.cpp:259-350`): Flash (`:294`),
    Efficient with `compute_log_sumexp=false` (`:329`), Math with in-place
    `nan_to_num_` on the softmax output (`:343-346`); it refuses dropout
    (`:354`).
  - Anima self-attention uses `sage_attn_fp8` when enabled
    (`src/cosmos_dit.cpp:167-173`).
- **Custom kernels without backward:** `fused::geglu_fused`
  (`src/unet.cpp:362`), `fused::group_norm_nhwc`
  (`no_init_layers.hpp:1880-1889`).
- **SDXL:**
  - `SDXLUNetImpl::forward(x, t, context, y)`; blocks are `input_blocks`,
    `middle_block` and `output_blocks` (`include/foxburrow/unet.hpp:60-110`).
  - Size conditioning comes from `make_added_cond(pooled, orig_h, orig_w,
    crop_top, crop_left, target_h, target_w)` (`unet.hpp:125-139`).
  - With fp8 active and no at-output records, SDXL attention quantises once and
    calls `fp8_prequantize`/`fp8_gemm_pre` directly on q/k/v, **bypassing
    `LinearImpl::forward`** (`src/unet.cpp:321-337`). Anima's projections always
    go through `forward()` (`src/cosmos_dit.cpp:150-152`).
  - The UNet and DiT forward bodies contain no in-place tensor ops. In-place
    ops exist only in:
    - the Math attention backend (`attention_plan.cpp:337-346`);
    - at-output LoRA accumulation (`no_init_layers.hpp:350-393`);
    - fp8 per-channel post-scaling (`:594`).
  - Schedule: `DDPMSchedule` (1000 steps, scaled-linear
    0.00085–0.012, `include/foxburrow/sampler.hpp:16-36`), with the zSNR rescale
    `rescale_zero_terminal_snr_sigmas` (`src/pipeline.cpp:947-954`).
  - Preconditioning: `c_in = 1/√(σ²+1)`, a continuous `t = sigma_to_t(σ)`, and
    the eps/v denoised forms (`pipeline.cpp:1330-1350`).
  - v-pred and ztsnr come from checkpoint markers (`pipeline.cpp:562-580`).
- **Anima:**
  - `AnimaDiTImpl::forward(x, sigma, qwen_hidden, t5_ids, t5_weights)` returns
    velocity; `compute_context` + `forward_with_context` reuse one LLM-adapter
    output per conditioning (`include/foxburrow/cosmos_dit.hpp:226-246`).
  - 28 or 40 blocks (`:197-203`).
  - Flow schedule `time_snr_shift(3, t)`; the DiT is fed σ directly; denoised
    x0 = x − σ·v (`anima_pipeline.cpp:99-113`, `:1257-1258`).
- **Parameters are created with `requires_grad = true`:**
  - `register_parameter` is called with the default (e.g.
    `no_init_layers.hpp:160-165`), and `construction_empty` only allocates
    (`include/foxburrow/shape_module_construction.hpp:35-37`);
  - nothing in the tree turns gradients off on parameters; inference relies
    solely on the runner's `NoGradGuard`.
- **Custom fused kernels have explicit Meta branches** that allocate their
  outputs (`src/fused_norm.cu:191`, `:308`, `:353`;
  `src/group_norm_nhwc.cu:177`). This is the pattern any new backward kernel
  must follow.
- **Shared pieces:** per-job RNG `make_job_generator` (`pipeline.cpp:1135`);
  LoRA key conventions (`include/foxburrow/lora_keys.hpp:13-60`;
  `src/lora.cpp:217-290`, `:582-670`; `anima_pipeline.cpp:421-427`, `:492-493`,
  `:910`); writer `safetensors_write` (`include/foxburrow/safetensors_writer.hpp:47-49`).

### 1.9 libtorch 2.13 facts (installed headers, `~/libtorch-2.13/include`)

- **Autograd threads:**
  - The engine runs CUDA work on its own **device threads** ("start device
    threads (CUDA, XLA, etc.) … does NOT start CPU thread",
    `torch/csrc/autograd/engine.h:222-226`, `device_ready_queues_` at `:237`).
  - A `GraphTask` carries only libtorch's own thread-local state
    (`at::ThreadLocalState`, `graph_task.h:125-126`).
  - **Consequence:** every foxburrow thread-local scope is absent on the
    thread that executes CUDA backward. That covers `ExecutionScope`,
    `StageResourcePlanScope`, `LifetimeScope`, the lane, `AllocOwnerScope`,
    `WeightTenantScope`, the Meta trace and planning scopes, and the planned
    adapter scope. Allocations there would be funded to no owner, and managed
    convolutions would find no plan.
- **But the engine can run CUDA backward on the calling thread** (verified in
  the v2.13.0 source, `~/dev/reference/pytorch`, tag `v2.13.0`, `cf30153`):
  - `Engine::ready_queue` returns the caller's CPU ready queue — so the node
    executes on the thread that called `backward()` — whenever
    `c10::AutogradState::get_tls_state().get_multithreading_enabled()` is false
    (`torch/csrc/autograd/engine.cpp:1549-1557`);
  - and always for Meta tensors (`should_run_in_cpu_ready_queue`,
    `engine.cpp:67-73`).
  - The flag is thread-local and settable
    (`c10/core/AutogradState.h:39-40`, `:67-68`).
- **Replaceable engine and executable nodes:**
  - `set_default_engine_stub` (`engine.h:287-288`) can replace the engine.
  - Node execution is public: `Node::operator()(variable_list&&)`,
    `next_edges`, `topological_nr`, `sequence_nr`
    (`torch/csrc/autograd/node.h:116-119`, `:155`, `:282-290`).
  - Gradient accumulation: `InputBuffer::add` (`input_buffer.h:40-66`).
- **Backward ops** that exist as dispatcher ops:
  - `convolution_backward` (with a CUDA dispatch); there is **no**
    `cudnn_convolution_backward` op;
  - `native_group_norm_backward`, `native_layer_norm_backward`;
  - `_scaled_dot_product_{flash,efficient,cudnn}_attention_backward`;
  - `_softmax_backward_data`, `gelu_backward`, `silu_backward`;
  - `_fused_adamw`, `_scaled_mm`/`_scaled_mm_v2` (`ATen/ops/*.h`).

---

## 2. What users can train (style, concept, character)

Yes, all three. The trainer is one engine; the difference is the dataset, the
captions and the settings. The **bot owns the presets**; the burrow exposes
every setting a preset needs.

| Setting (claim params) | Character | Style | Concept |
|---|---|---|---|
| `trigger` + `keep_tokens` (trigger always first, never shuffled) | yes | optional | yes |
| caption mode (tags / natural / both, K variants per image) | tags | tags or natural | tags |
| tag shuffle, caption dropout rate | on | on | on |
| rank, alpha (rsLoRA optional) | 8–32 | 16–64 | 8–32 |
| adapter type (LoRA, LoCon, LoHa, LoKr, DoRA) | LoRA | LoCon (conv layers matter for style) | LoRA |
| target modules (attention / +feed-forward / +conv / text encoder) | attn+ff | attn+ff+conv | attn+ff |
| learning rates (DiT/UNet, text encoder, Anima LLM adapter) | per preset | per preset | per preset |
| optimizer (AdamW, Adafactor, Prodigy schedule-free), schedule, warmup | per preset | per preset | per preset |
| steps or epochs × repeats | per preset | longer | per preset |
| resolution and bucket range, flip augmentation | no flip | flip ok | per preset |
| noise offset, multires noise, min-SNR γ, timestep sampling | per preset | per preset | per preset |
| regularisation images (prior preservation) with weight | optional | — | recommended |

Every row is a parameter the burrow implements (§4). Captions come **with the
dataset**: the bot tags or captions images before upload. The burrow does not
caption.

---

## 2b. Governing rules for this work (owner, 2026-10-06)

1. **Fix the burrow, don't work around it.**
   - When burrow code is missing functionality, has bad functionality, or stands
     in the way of making training possible or better, change that burrow code
     in the most performant way possible.
   - Never break existing or new functionality.
   - Every change listed in §4 (stage-thread autograd, `requires_grad` at
     materialise, `fp8_share` guard, managed `convolution_backward`, public
     preparation entry points, capability gating) follows this rule.
2. **Never drop a capability because something blocks it.** Redesign the
   blocking mechanism until the capability works (graph capture, fp8 backward,
   fused kernels, exact plans).
3. **Bleeding-edge research, continuously.**
   - Do extensive web research for every component, during design **and
     throughout implementation**, so each piece uses the best-quality and
     fastest known method.
   - Copying approaches from other codebases is encouraged, rewritten in our
     own code.
   - Download reference copies of everything used, outside this repository,
     and look at them directly while developing (§7 lists them with their exact
     commits).
   - Third-party source enters the tree only by explicit owner approval (the
     Apex kernel so far).
4. **Code is the only authority** about the burrow; design documents are not a
   source.
5. **Kernels are not sacred.** Modify or completely rewrite any kernel —
   foxburrow's own (`fused_norm.cu`, `group_norm_nhwc.cu`, fp8, attention,
   convolution plans) or one adapted from a reference — whenever that gives
   correct training support, better speed, or support on a required
   architecture (Ada, consumer Blackwell, and Ampere at lower priority).
   Inference behaviour must stay correct and at least as fast.

## 3. Owner decisions (2026-10-06)

1. **Exclusive card.** While a training job runs, nothing else runs on its card.
   It uses the card as hard as possible and parallelises within that one GPU
   only.
2. **Video waits** for the whole training job.
3. **Test on glucose 5090 and 5080.**
4. **Per-engine training capabilities.** `sdxl_train` and `anima_train` are
   separate. They are opt-in per card: not every card trains, and not every
   card trains every model type.
5. **Apex kernel** (NHWC GroupNorm backward) may be copied in with its BSD
   notice.
6. **fp8 base allowed** only if the trained LoRA works on every other worker
   with no runtime conversion.
7. **Datasets ≤ 1000 images.** The dataset and checkpoints are deleted once
   the bot acknowledges the final result, or on cancel/terminal failure.
8. **Code-only research.** Design documents are not a source.
9. **Hardware targets:** RTX 40-series (Ada, sm_89) and RTX 50-series (consumer
   Blackwell, sm_120) are required. The RTX 3090 Ti (Ampere, sm_86) is desired,
   at lower priority.

### 3.1 Hardware matrix (decision 9)

The build already compiles every kernel for `86-real 89-real 120-real
120-virtual` (`CMakeLists.txt:21-34`, reasserted after Torch at `:184-187`).
Every new kernel in this plan is built for those same targets. Capability is
decided per card at plan time from the device, never from a card-name table.

| Feature | Ampere sm_86 (3090 Ti) | Ada sm_89 (4070/4070 Ti/4070 S/4090) | Blackwell sm_120 (5070/5080/5090) |
|---|---|---|---|
| bf16 compute, autograd, all dense paths | yes | yes | yes |
| fp8 frozen base (`FrozenScaledLinear`) | no — dense base only; `has_fp8_tensorcores` is false below sm_89 (`include/foxburrow/fp8_native.hpp:27-29`, `src/fp8_native.cpp:55-64`) | yes; per-tensor `_scaled_mm` only (no rowwise on sm_89, `no_init_layers.hpp:400-401`) | yes |
| Attention: ATen Flash / Efficient / cuDNN fwd+bwd | yes | yes | yes |
| cuDNN-frontend SM120 SDPA backward (WP-16b) | — | — | yes |
| SageBwd INT8 attention (WP-16c) | INT8 tensor cores: yes (validate) | yes (the paper's measurements are on the RTX 4090) | yes (validate) |
| Apex `group_norm_v2` NHWC fwd/bwd | software virtual-cluster sync (validate) | software virtual-cluster sync (validate) | hardware clusters if supported, else software (validate) |
| NVFP4 base | — | — | dequant-in-workspace only (training never uses the fp4 GEMM) |
| fp16 SDXL inference dtype | dynamic loss scaling (§4.7) | same | same |

- **12 GB cards** (4070, 4070 Ti, 4070 S, 5070) are in scope. They run whatever
  exact plan the arena admits: batch 1, checkpointing, checkpoint-input offload
  and the dense/fp8 base are all alternatives (WP-11). No card is excluded by
  size; a card is excluded only if no complete plan fits its arena, which is the
  existing structural rule (`scheduler.cpp:557-575`).
- **Validation:** each "validate" row is proven correct and fast on that
  architecture. If a kernel (borrowed or existing) is wrong, unsupported or
  slower than it should be on an architecture, **modify or completely rewrite
  it** for that architecture (§2b rule 5). The goal is every feature on every
  required architecture, not a reduced set on some.
- **Test hardware:**
  - Glucose (5090, 5080) covers sm_120 and is the authorised test host now.
  - Ada (maltose 4070 Ti / 4070 S) and Ampere (maltose 3090 Ti) acceptance
    needs the owner's go to run there. Remote machines are read-only until
    authorised.

---

## 4. Design

### 4.1 Job, stages and DAG

**WP-1 `TrainJob` (`JobKind::Train`).**
- Add `Train` to `JobKind` (`job.hpp:44-51`) and `to_string`, plus
  `SchedulingClass::Train` (`job.hpp:57-64`).
- `TrainJob` holds:
  - the parsed `TrainParams` (§4.8);
  - the dataset content hash;
  - its `HostReservation`s (§4.4), held with `Job::add_hold` (`job.hpp:197-218`)
    so they live exactly until terminal.
- `fund_request_storage()` / `release_request_storage()` follow the existing
  pattern (`job.hpp:132-139`).

**WP-2 `TrainJob::decompose`.** It returns the complete DAG up front, as every
job must (`job.hpp:248-250`):

```
0  train_<fam>_prep            Prep (CPU)  decode, validate, bucket, schedule, host funding
1  train_<fam>_cache_latents   GPU   VAE encode of every image (all buckets)
2  train_<fam>_cache_text      GPU   text encode of every caption variant
                                     (Anima: + llm_adapter context, §4.6)
3..3+S-1  train_<fam>_segment_i GPU  K_i optimizer steps each, after(i-1)
3+S       train_<fam>_export   CPU/Atomic  final file + result
```

- Stages 1 and 2 are independent roots after prep. On a multi-lane card
  (`parallel_stages`) they run concurrently, which is parallelism on the same
  GPU.
- Segments depend on both cache stages and on the previous segment through
  `declare_after` (`stage.hpp:366-367`). State is not carried on the bus (§4.4).
- **Segment count S** must be known at decompose, which runs before prep
  (`scheduler_driver.cpp:305-314`). At that point neither the dataset nor a
  card is known, so a FLOP-based prior (which needs a card and a shape replay,
  `stage_resource_plan.cpp:195-271`) cannot be used.
  - The claim must carry the exact optimizer-step count, `params.steps`
    (required). The bot computes it from images × repeats × epochs / batch.
  - `S = ceil(steps / K)`. K comes from the observed per-step runtime of this
    stage op tag: `global_traffic_stats().observed_op_runtime_ms(op, …, 0.95)`
    (the same statistic the watchdog uses, `work_queue.cpp:1347-1349`) divided by
    the previous segment's step count, targeting `[training]
    segment_target_seconds`.
  - With no history, K = `[training] segment_steps`.
  - Both are new INI settings (INI only).
- A segment covers a contiguous range of scheduled steps and may span several
  bucket shapes. The prep schedule orders batches to minimise shape changes.
  The segment's plan is the exact replay of **every distinct shape** in its
  range: memory is the maximum over shapes, and there is one convolution and
  attention plan set per shape. With graphs (WP-17) there is one captured graph
  per shape, and graph storage is the sum of their pools.
- **Epoch checkpoints** are taken at the exact step where an epoch ends, inside
  whichever segment contains it. At that step, the adapter parameters (not the
  optimizer state) are copied D2H into a pinned host buffer and written (§4.9).
  Segments are not aligned to epochs.

**WP-3 Stage classes** (new `src/train_stages.cpp`):
- **`TrainPrepStage`** (role `Prep`):
  - decode with the existing image decoder; reject over 1000 images or
    undecodable inputs as terminal `ParamInvalid`;
  - assign aspect buckets; build the deterministic step schedule (§4.3);
  - fund host bytes (§4.4);
  - publish a `PreparedTrainModel` identity snapshot (pattern:
    `PreparedGenerateModel`, `stage_decomposers.cpp:2910-2921`) for later
    stages' planning.
- **`TrainCacheLatentsStage`**, **`TrainCacheTextStage`**,
  **`TrainSegmentStage`**, **`TrainExportStage`**.
- All of them:
  - declare `keep_set` (`stage.hpp:142`);
  - implement `resource_plans` (§4.5) and `retriable()` true;
  - take inputs via `take_or_cached`;
  - report progress with `report_step`.

### 4.2 Policy, capabilities, exclusivity

**WP-4 Capabilities and gating** (owner decision 4):
- Op tags carry a `train_` prefix, never a family prefix: `train_sdxl_*`,
  `train_anima_*`. The generation fence (`config.cpp:115-122`) therefore never
  applies: a card that denies `anima` generation (the 5080) may still be allowed
  `anima_train`.
- Add a training fence in `gpu_allows_op` beside the family fence:
  `train_sdxl_` maps to `sdxl_train`, `train_anima_` maps to `anima_train`.
- Training capabilities are **opt-in**. They are derived only when listed in a
  new per-GPU key, `allow_capabilities = sdxl_train, anima_train`. Then
  `deny_capabilities` subtracts as usual (`config.cpp:297-299`).
- Add both to `known_capabilities` (`config.cpp:315-327`) and to the advertised
  capability lists, so the bot routes training only to cards that have the
  capability.
- `canonical_gate_op`: map `train_*` to a new leaf `train_step`, checked
  **before** the generic `encode`/`decode`/`sample` substring rules
  (`config.cpp:78-107`), so a training cache stage is never mistaken for a
  generation VAE op. Add `train_step` to `known_op_tags` and a `train` group
  (`config.cpp:20-60`).
- Kind table entry `{"train","train_step"}` (`src/main.cpp:2275-2278`).
- Glucose config for testing:
  - 5090: `allow_capabilities = sdxl_train, anima_train`;
  - 5080: `allow_capabilities = sdxl_train, anima_train`.

**WP-5 Policy family and whole-card exclusivity:**
- `stage_policy_family` (`scheduler_driver.cpp:490-499`) returns `"train"` for
  `TrainJob`. Move it to a shared header, so `Scheduler::place` can fill a new
  `Schedulable::policy_family` and both gates use one string.
- `Gpu::accepts_job_family` takes the policy family string (it converts to a
  string anyway, `gpu.cpp:1507`). Both it and `try_claim_stage`
  (`gpu.cpp:1091-1137`) add, **before** the `Unknown` early return
  (`gpu.cpp:1506`):
  - incoming `train`: refuse if any reservation exists on the card other than
    this job's own;
  - incoming anything else: refuse if the card holds a `train` reservation.
- `scheduler.cpp:615`, `:686` pass `sch.policy_family`.
- The reservation persists across segment gaps (existing behaviour,
  `gpu.cpp:1138-1144`, `:1548-1592`), so the card stays exclusive between
  segments.
- **Video waits:**
  - `video_demanded()` does not refuse later segments of an already-reserved job
    (`gpu.cpp:1091-1095` exempts reserved jobs).
  - `reconcile_video_demand`'s `eligible` (`scheduler_driver.cpp:333-393`)
    treats a card holding a `train` reservation as ineligible, so a queued video
    drains toward another card or waits.
- **Card affinity:** after the first GPU claim, `TrainJob` pins itself to that
  lane with `set_pinned_gpu` (`job.hpp:161`), and the rest of the DAG runs
  there. A new `Job::clear_pinned_gpu` is called by the OOM-requeue path
  (`gpu_runner.cpp:355-370`) so a failure can move the job.
- **Urgency:** training jobs are `ServiceTier::Free` with the bot's
  `urgency_budget_ms`, so a waiting training job never forces placement ahead of
  interactive work (`scheduler.cpp:837`, `:875-920`).

### 4.3 Dataset and schedule (prep stage)

- **Transfer, WP-6:** add `PUT /api/v1/datasets/<sha256>`, a copy of the LoRA
  route's streaming logic (`http_server.cpp:3844-3940`):
  - authenticated; streamed to `<data>/train/datasets/<sha256>.fbds.tmp`;
  - SHA-256 verified on close; atomic no-clobber link; size ceiling from INI.
- **Container format `.fbds`:** a JSON manifest followed by concatenated image
  bytes. The manifest holds, per image: offset, length, caption variants
  (tags and/or natural), optional per-image repeats, and a regularisation flag.
  No new library is needed: images are decoded with the existing decoder.
- **Schedule** (deterministic from `seed`):
  - per epoch, shuffle images within buckets;
  - expand repeats; group into batches of one bucket;
  - order the batches;
  - assign batches to segments: consecutive same-bucket batches, cut at K steps
    and at epoch boundaries;
  - per step, record image ids, caption-variant index, timestep sample index
    and noise seed.

  Every step's inputs (images, caption variant, timestep, noise) are fully
  determined, so a retry replays the same steps (§4.7). Results are bit-identical
  only with `params.deterministic`, which selects deterministic kernels:
  - cuDNN deterministic convolution, already a plan geometry field
    (`meta_operator_plan.cpp:258-292` reads `deterministicCuDNN`);
  - deterministic attention backward.

  Otherwise atomic-accumulating backward kernels make retries equivalent, but
  not bitwise equal.
- **Buckets:** SDXL /64-aligned area-preserving buckets around
  `params.resolution` (the UNet requires /64, `stage_decomposers.cpp:1779-1786`).
  Anima uses /16 pixels (`stage_decomposers.cpp:2928-2929`). Images are resized
  and cropped on CPU; original size and crop offsets are recorded for SDXL
  `make_added_cond` (`unet.hpp:125-139`).
- **SDXL caption chunks:** inference encodes captions in 77-token chunks and
  concatenates them (`sdxl_resource_plan.cpp:383-401`). A training batch needs
  one sequence length, so every caption is encoded as exactly
  `params.caption.max_chunks` chunks (default 3, i.e. 225 tokens), padding with
  the empty-chunk encoding and truncating beyond that. Anima has no such issue:
  its cached LLM-adapter context is always `pad_to = 512` long
  (`cosmos_dit.hpp:177-180`).

### 4.4 Memory model (same rules as SDXL)

**Frozen base weights, WP-7:**
- Segment and cache plans retain exactly the inference component keys:
  - SDXL UNet `prepared.unet_key` (`sdxl_resource_plan.cpp:541`, `:847-848`);
  - CLIP-L/G and VAE keys (`sdxl_component_owner.cpp:256-258`, `:362-365`);
  - Anima DiT/VAE/Qwen3 (`anima_pipeline.cpp:1777-1802`,
    `image_family_resource_plan.cpp:178-180`).
- Loads go through the same component stores (`get_unet`, `get_clip_*`,
  `get_vae` in `sdxl_component_owner.cpp`; the Anima pipeline equivalents), so
  an already-resident copy is shared and credited (`gpu.cpp:1235-1247`). There
  is never a second copy.
- Base preparation: the existing prep **stages** cannot be reused, because they
  look up a `GenerateJob` (`generate_job_for`, `stage_decomposers.cpp:90-105`).
  The preparation **functions** take a plain `Job&`:
  - `Dispatcher::prepare_generate_host(GenerateParams&, Job&)`
    (`dispatcher.hpp:193`), used for Anima;
  - `prepare_sdxl_identity(const GenerateParams&, Job&, …)`
    (`dispatcher.hpp:426-427`, currently private), made public.

  `TrainPrepStage` builds a clean base `GenerateParams` (model, family, dtype,
  no LoRAs, so **never baked**) and calls them. The resulting
  `PreparedSdxlWeights` / `PreparedGenerateHost` are published in the job's
  prepared identity for every later stage's planning and execution. Host
  masters and job holds then work exactly as for generation.
- **Base parameters must not receive gradients.** Parameters are created with
  `requires_grad = true` (§1.8). Set `requires_grad_(false)` on every
  parameter of every component module when it is materialised: once, at the
  single materialise site in `component_model.hpp`, and in the shape-module
  builders used by planning. Inference never depends on the flag (it always
  runs under `NoGradGuard`), so behaviour is unchanged, and training can never
  allocate a gradient for a base weight.

**Training-state component (`ModelSubkind::TrainState`, new), WP-8:**
- Contents:
  - adapter tensors (fp32 master params);
  - gradients (compute dtype, or fp32 when the loss scaler is active);
  - optimizer state (AdamW `m`/`v` fp32; Adafactor row/col factors; Prodigy
    state);
  - EMA copy (optional);
  - loss-scale state;
  - committed step counter.
- Bytes = Σ over adapter tensors of (numel × dtype size × copies), computed
  from the adapter spec and the base layer shapes. No constants.
- **Allocation**, in the segment's `run`, when the row is absent:
  1. allocate under `fb::LifetimeScope(Weights)` +
     `fb::WeightTenantScope(tenant)`, giving durable-band spans named `tenant`
     (`cuda_arena.cpp:3087-3106`);
  2. register with
     `residency_of(dev).adopt(ComponentTenancy{label=job label,
     family="sdxl"|"anima", subkind="train_state", tenant, payload, bytes,
     evict_priority, unload})` (`residency.cpp:86-113`);
  3. pin through the stage's `TenancyPins::adopt` (`residency.hpp:374-385`).
- `tenant = "train:" + job + "@" + attempt`.
  `payload = payload_hash_of("train-state:" + job + "@" + attempt)`: unique to
  the attempt, never shareable by anyone else.
- **Unload hook:** declines while the row is pinned. Otherwise it frees after
  confirming the host master already holds the last committed version, which is
  always true between segments (WP-10). It returns true only when the spans are
  freed.
- **Plans:**
  - `retained_components` includes `ContentKey{ModelRef{fam, TrainState,
    label}, payload}`;
  - `resident_weights_bytes` += state bytes;
  - `initial_h2d_bytes` += state bytes, as the restore upload when absent;
  - `component_transfers` declares it.

  When resident on the card, the claim credits its spans as shared
  (`gpu.cpp:1235-1247`, `vmm_space.cpp:2646-2669`), so it is never
  double-counted.
- Because funded spans outlive a claim (`vmm_space.cpp:2709-2722`), state
  allocated in segment *i* stays charged as a resident between segments and is
  credited to segment *i+1*. Card exclusivity means nothing else needs those
  bytes in between. If the arena does need them, they are an ordinary
  evictable row.

**Dataset-cache component (`ModelSubkind::TrainCache`, new), WP-9:**
- Contents:
  - SDXL: per-image latents `[4, h/8, w/8]`; per caption variant the 77-token
    chunks of the CLIP-L/G concatenated sequence `[tokens, 2048]` and the pooled
    `[1280]`.
  - Anima: per-image latents `[16, h/8, w/8]`; per caption variant the
    LLM-adapter context `[512, 1024]` (frozen adapter, §4.6).
  - Dtype is the inference dtype.
- `payload` = hash(dataset sha256, VAE payload, text-encoder payload(s),
  bucket table, caption variants, dtype). A second job on the same dataset and
  base gets real sharing credit.
- Allocated by the cache stages exactly as in WP-8 (durable, named tenant,
  `adopt`).
- Host master: written D2H at the end of each cache stage, so an eviction costs
  a re-upload, not a re-encode.
- Segment plans retain it like the state.

**Host masters, WP-10:**
- `TrainPrepStage` reserves, inside a `ModelPool::Transaction`
  (`model_cache.hpp:228-246`), on the training pool:
  - decoded-pixel working memory (released when the cache stages finish);
  - the dataset-cache master;
  - the training-state master;
  - a second state buffer for commit double-buffering.

  Refusal raises `HostCapacityUnavailable`, which the Prep deferral path
  already handles (`scheduler_driver.cpp:584-604`).
- The reservations are held by `TrainJob` (`add_hold`, `job.hpp:214`, wrapped
  in `shared_ptr`).
- Masters are pinned so D2H write-back is asynchronous. `HostReservation` is
  only an accounting claim (`model_cache.hpp:196-226`), so the physical buffers
  are allocated with `cudaHostAlloc` (as the LoRA bake does,
  `src/lora.cpp:2167-2193`) and bound to their reservation with
  `HostReservation::bind`.

**Activations and workspace:** measured exactly by the plan replay (§4.5).

### 4.5 Exact plans for training stages

**WP-11 `TrainSegmentStage::resource_plans`:** a Meta replay of **one complete
optimizer step**, following `build_sdxl_denoise_resource_plans`
(`sdxl_resource_plan.cpp:516-647`):
1. Construct shape modules for the base (`make_sdxl_unet_shape` / Anima
   `AnimaDiT` on Meta), and attach Meta adapter tensors through the
   `TrainingAdapterScope` (§4.6).
2. Run inside `MetaAllocationTraceScope trace(512, true)` +
   `MetaOperatorPlanningScope(card, plan, workspace_grant)`, with
   `torch::AutoGradMode(true)`:
   - build the noised input; forward; loss;
   - `backward()` on the planning thread. Both scopes are thread-local
     (`src/lora.cpp:60`, `meta_operator_plan.cpp:52`). Meta autograd nodes run on
     the calling thread (`engine.cpp:67-73`), and the same `StageThreadAutograd`
     scope as execution (WP-22) is applied anyway, so planning and execution
     follow one code path;
   - fused optimizer step; EMA; clip.
3. Fill:
   - `activation_bytes = trace.peak − output − library`;
   - `workspace_reuse_bytes = trace.graph_pool_bytes()`;
   - `convolution_plans` / `attention_plans` from the replay, including
     backward geometries (WP-12);
   - `operator_invocations` / `compute_operations` (forward + backward ≈ 3×
     forward, counted from the actual replay, not estimated).
4. `resident_weights_bytes` = base layout bytes (as SDXL) + state + cache.
   `complete = true` only when every op in the replay has an exact Meta mirror
   (WP-12).
5. **Alternatives** (each replayed and priced; selection picks the cheapest
   admissible, `stage_resource_plan.cpp:330-576`):
   - checkpoint granularity: none / every block / every 2nd block / attention-only;
   - batch size: the segment's bucket batch, plus halvings down to 1. The
     schedule groups batches of size B; if only a smaller B fits, the segment
     runs its steps as gradient accumulation of micro-batches, so steps stay
     identical;
   - base representation: dense, or fp8 where `fp8::has_fp8_tensorcores` and
     owner decision 6 allows it;
   - graph capture (WP-17).
6. **Cache key:** card, base layout hash, base representation, adapter-spec
   hash, bucket shape, batch, micro-batch, checkpoint granularity, dtype,
   loss-scaler flag, graph flag. Use the template pattern with the 1-in-64
   fresh-build guard (`sdxl_resource_plan.cpp:752-856`).
7. No streaming alternative unless `stream_always` opts in.

**Cache stages:** the existing plan builders describe **one** image or one
prompt set:
- `sdxl_vae_resource_plans(encode=true)` for one geometry
  (`sdxl_resource_plan.cpp:101-245`);
- `sdxl_text_resource_plans` over a `PreparedSdxlPrompts` set (`:466-511`);
- Anima `resource_plans` / `text_plans`.

The cache stage plan is assembled from them:
- **memory:** for each distinct bucket geometry, replay that builder. The
  stage's activation and workspace are the maximum over geometries, because
  images are encoded one batch at a time and outputs move straight into the
  cache component.
- **text:** replay the caption set with the prompts encoded sequentially. The
  trace's peak already reflects that sequence.
- the cache component's full bytes are added as durable (its allocation).
- `forward_count` = the number of encode batches.
- The Anima `train_anima_cache_text` plan also retains the DiT component,
  because `compute_context` runs the DiT's internal LLM adapter
  (`cosmos_dit.hpp:244-246`). The same DiT copy is then credited to the
  segments.

**WP-12 Exact Meta mirrors for backward.** Register beside
`install_meta_operator_planning` (`meta_operator_plan.cpp:319-335`). Each one
reproduces its installed CUDA kernel's allocation order:
- `convolution_backward` — the only backward convolution op in libtorch 2.13
  (§1.9). Data gradient always; filter gradient for LoCon. **WP-4** overrides
  this op on the CUDA key, exactly as the forward `cudnn_convolution` is
  overridden (`convolution_plan.cpp:673-678`). It executes prepared cuDNN
  backward-data / backward-filter plans from the committed stage plan, selected
  by `output_mask`, and throws on undeclared geometry like the forward
  (`:614-655`).
- `native_group_norm_backward`, `native_layer_norm_backward`;
- `_scaled_dot_product_flash_attention_backward` /
  `_scaled_dot_product_efficient_attention_backward`;
- `_softmax_backward_data`, `gelu_backward`, `silu_backward`;
- `mm`/`bmm`/`addmm` gradient forms, reductions;
- the custom functions in WP-13–WP-16.

Until a mirror exists, any plan using that op stays `complete = false`.

### 4.6 Model changes for training

**WP-13 `TrainingAdapterScope`** (thread-local, call-scoped):
- It maps a module pointer to adapter tensors. `LinearImpl::forward_impl` adds
  the delta after the base result (`no_init_layers.hpp:336`), and so do
  `Conv2dImpl` (LoCon, `:1779`) and affine norms (`:1842`, `:1934`).
- **SDXL fp8 q/k/v path:** the shared-quantise branch calls `fp8_gemm_pre`
  directly and never reaches `forward_impl` (`unet.cpp:321-337`). Its guard
  already excludes live at-output records (`:322-323`). Extend it to also
  exclude a q/k/v that has an active training adapter, so those layers take the
  `forward()` branch (`:333-336`). Inference behaviour is unchanged when no
  scope is installed.
- It is functional: out-of-place add, so autograd sees a clean graph.
- It never touches `LinearImpl::loras` and never takes a `LoraScope`, so the
  shared base copy is never mutated.
- Supported forms: LoRA (A/B), LoCon, LoHa, LoKr, DoRA (magnitude), with rsLoRA
  scaling.
- With no scope installed, the inference path is unchanged.

**WP-14 Frozen-base autograd:**
- Base parameters have `requires_grad = false` (set at materialise, §4.4); only
  adapter leaves require grad.
- Dense base: `at::linear` / `at::conv2d` give the input gradient natively.
- `FrozenScaledLinear` (custom `torch::autograd::Function`) for fp8:
  - **forward** quantises the activation with the existing dynamic
    per-call path (`fp8::quantize_dynamic`, `no_init_layers.hpp:688-704`). It
    **never** runs the calibration path (`:705-729`), whose running-max and
    freeze counters are shared module state. A training-mode branch in
    `quantize_act_` selects this; the inference paths are untouched. A copy
    that is still calibrating needs no special handling: training simply
    doesn't participate in calibration.
  - **backward** computes `dX = dY · W` with no weight gradient. `_scaled_mm`
    takes its second operand column-major; the forward passes `weight_fp8.t()`
    (`no_init_layers.hpp:580-583`), which is exactly the forward GEMM's
    requirement. The backward needs the opposite orientation, so it is offered
    as two exact plan alternatives:
    - (a) a resident transposed fp8 copy of each promoted weight. Its bytes are
      added to the training plan's durable bytes and built once per segment
      plan;
    - (b) per-layer dequant to the compute dtype in plan workspace, followed by
      a dense GEMM.

    Selection prices both (`stage_resource_plan.cpp:330-576`).
- NVFP4/int8/w4a8 bases get the same treatment as (b), per-layer dequant in
  workspace. A dequant kernel already exists for each (`no_init_layers.hpp:283-317`).

**WP-15 Fused-kernel backward:**
- `GegluFunction`: forward = `fused::geglu_fused`; backward is a new fused
  elementwise kernel (written here).
- `GroupNormNhwcFunction`: forward = `fused::group_norm_nhwc` (+SiLU).
  - The backward is copied from NVIDIA Apex **`group_norm_v2`**, BSD notice
    kept (§7.1, `~/dev/reference/apex/apex/contrib/csrc/group_norm_v2`).
  - Use `REQUIRES_WGRAD=false`: frozen GroupNorm needs no weight gradient.
  - Adapted so the reduction buffer comes from the arena and is declared in the
    plan, with a Meta branch that mirrors its allocations.
  - The forward must save mean/var in the layout v2's backward consumes. Either
    switch the forward to v2 as well (if it measures at least as fast) or add a
    mean/var output to `fused::group_norm_nhwc`.

**WP-16 Attention for training:**
- Add `training` to `AttentionGeometry`:
  - Efficient: `compute_log_sumexp = true` when training (`attention_plan.cpp:329`);
  - Math: out-of-place `nan_to_num` when training (`:345`);
  - Flash: unchanged (`:294`).
- Backward workspaces are declared in the plan.
- Anima: training ignores `[anima] sage` (`cosmos_dit.cpp:167-173`) and uses
  `managed_attention`.

**Anima LLM adapter:**
- Frozen by default: its context per caption is precomputed in
  `train_anima_cache_text` with `compute_context` (`cosmos_dit.hpp:244-246`), and
  segments call `forward_with_context` (`:236-238`).
- If `params.train_llm_adapter` is set, the adapter is in the adapter scope and
  the cache holds `qwen_hidden`/`t5_ids`/`t5_weights` instead; segments run the
  5-argument forward.

**Gradient checkpointing:** a `CheckpointFunction` per block. Forward runs under
`NoGradGuard` and saves the block input; backward recomputes with grad.
Granularity is a plan alternative (WP-11). Recompute runs under the same
committed plan scope, so its convolution and attention geometries are already
declared.

### 4.7 The step and the segment

`TrainSegmentStage::run`:

1. `torch::AutoGradMode enable(true)`, since the runner disabled it
   (`gpu_runner.cpp:441`).
2. Pin the base, state and cache rows. If the state is absent or its device
   version differs from the committed host version, restore it from the host
   master (an in-place retry or a requeue lands here).
3. For each step in the segment's schedule:
   - gather the batch from the cache component on device; build SDXL
     `added_cond` per sample;
   - noise and timesteps from `make_job_generator(device, hash(seed, step))`
     (`pipeline.cpp:1135`);
   - **SDXL:**
     - t ~ the configured distribution over 0..999; σ from `DDPMSchedule`
       (zSNR-rescaled when the checkpoint is ztsnr, `pipeline.cpp:947-954`);
     - `x_t = x0 + σ·ε`, input `x_t · 1/√(σ²+1)`, `t_cont = sigma_to_t(σ)`
       (identical to inference, `pipeline.cpp:1330-1340`);
     - target ε (eps models) or v (v-pred: `v = (ε − σ·x0) / √(σ²+1)`, matching
       the denoised form at `pipeline.cpp:1342-1350`);
     - loss MSE with min-SNR γ weighting, noise offset and multires noise.
   - **Anima:**
     - t ~ logit-normal or uniform; `σ = time_snr_shift(shift, t)`
       (`anima_pipeline.cpp:99`);
     - `x_t = (1 − σ)·x0 + σ·ε`, target `v = ε − x0`, DiT fed σ.
   - Backward; gradient accumulation over micro-batches.
   - **Fused optimizer step (WP-18):** clip, step, EMA, loss-scale update with
     skip on overflow (fp16 SDXL only).
   - `report_step(global_step, total_steps)`. The cancel poll happens there.
4. **Commit:**
   - a D2H copy of the state into the inactive host buffer on a side stream, so
     it overlaps the next segment's first step;
   - fence; flip the committed version; write the checkpoint file (§4.9).
   - An in-place OOM retry of this segment restarts from the committed version
     with the same steps and seeds. The result is bit-identical when
     `params.deterministic` is set (§4.3).
5. **Parallelism on the one GPU:**
   - the next batch's gather on a copy stream;
   - the write-back on a side stream;
   - cache stages concurrent on separate lanes;
   - prep decode on CPU threads.

### 4.8 Protocol (WP-19)

- **`claim` kind `"train"`** (`http_server.cpp:4440`) with `params`:
  - `family` (`sdxl`|`anima`), `model`, `dataset_sha256`;
  - `adapter{type, rank, alpha, rslora, targets[], te, llm_adapter}`;
  - `optimizer{name, lr_unet, lr_te, lr_adapter, weight_decay, betas, eps,
    prodigy…}`, `schedule{name, warmup, restarts}`;
  - `steps|epochs`, `repeats_default`, `batch`, `resolution`, `bucket{min,
    max, step}`, `flip`;
  - `caption{mode, variants, shuffle, keep_tokens, dropout, trigger}`;
  - `noise{offset, multires, min_snr_gamma, timestep_dist, shift}`;
  - `precision{allow_fp8_base}`, `ema`, `seed`;
  - `checkpoint_every_epochs`, `resume` (§4.9).
- **Welcome:** `job_kinds.train` and the per-card capabilities `sdxl_train` /
  `anima_train` (`dispatcher.hpp:757-768`).
- **`job_event`** adds `step`, `total_steps`, `epoch`, `loss_ema`, `lr` and
  `samples_per_s` to the existing fields (`http_server.cpp:6782`, `:7027`).
- **`train_checkpoint`** frame: `{job_id, epoch, step, name, sha256, bytes}`,
  sent when an epoch file is published (§4.9).
- **Result:** the final LoRA through `result_ready` (REST above 64 MiB).
  `result_ack` triggers cleanup (§4.10).

### 4.9 Files (WP-20 writer, checkpoints, resume)

- **Writer:** `safetensors_write` with names generated as the exact inverse of
  the loader's mapping:
  - SDXL kohya `lora_unet_*` and `lora_te1_*`/`lora_te2_*`, with CLIP-G's fused
    `in_proj` split into q/k/v (`lora_keys.hpp:13-60`; `lora.cpp:217-290`,
    `:582-670`);
  - Anima `lora_unet_blocks_N_*` and `lora_te_*`
    (`anima_pipeline.cpp:492-493`, `:910`);
  - LyCORIS suffixes as the loader accepts them;
  - fp16/bf16 tensors only. Metadata: base payload, steps, rank/alpha,
    optimizer, dataset hash, block count.
- **Cross-worker compatibility** (owner decision 6): a file trained on an fp8
  base must load on the 16-bit base of another worker, through both the bake and
  the at-output paths, and match within the tolerance used for 16-bit-trained
  files. This is an acceptance test.
- **Round trip:** every written file is re-loaded by the existing loader in the
  same build; the forward output matches the training adapter.
- **Checkpoints:**
  - per epoch: written into the LoRA directory as `<job>-e<epoch>.safetensors`
    with the PUT route's atomic publish, so inventory advertises it and ordinary
    generate jobs can sample it;
  - training state: written with the dataset to `<data>/train/<job>/` at every
    commit.
- **Resume:** `params.resume = {job, step}`. Prep finds the state file, and the
  DAG starts at that step's segment. A watchdog reap or burrow restart therefore
  loses at most one segment.

### 4.10 Cleanup (owner decision 7)

On `result_ack` of the final result, or on cancel/terminal failure, delete by
**literal paths derived from the job's own hashes**, never by pattern:
- `<data>/train/datasets/<sha256>.fbds`;
- `<data>/train/<job>/state-*.bin`;
- the `<job>-e*.safetensors` epoch files, deleted by the exact names recorded
  when published.

Prep rejects more than 1000 images as terminal `ParamInvalid`.

### 4.11 Performance (designed in; measured against a reference trainer)

- No second copy of the base: the shared resident copy is credited.
- Cached latents and text in VRAM; no VAE or text encoder in segments.
- Batch, micro-batch and checkpoint granularity chosen by exact plans for the
  whole card.
- WP-17 CUDA graph per segment: one optimizer step (forward, backward,
  optimizer, EMA) captured and replayed K times, offered as a separate
  alternative (`ltx_resource_plan.cpp:205-220`).

  **Owner rule: whatever blocks this is redesigned. "Not offered" is not an
  acceptable outcome.**

  The blocker visible in the code: capture ownership and pool routing are
  **thread-keyed**.
  - `check_stream()` requires the creating thread
    (`cuda_graph_session.cpp:150-154`).
  - The pool-routing filter accepts only allocations from the owner thread
    (`cuda_graph_session.cpp:303-304`), evaluated per allocation by
    `pool_for_stream` (`src/cuda_allocator.cpp:107-124`).
  - libtorch runs CUDA backward on its autograd engine's device thread, so
    backward allocations would bypass the graph pool and the capture would be
    invalid.

  The audit (§1.9) showed the engine-thread problem is not only about graphs.
  libtorch runs CUDA backward on its own device threads, where none of
  foxburrow's thread-local scopes exist. Eager backward would therefore also
  break:
  - execution funding: an allocation with no `ExecutionScope` is funded to the
    empty owner (`vmm_space.cpp:2521`, `:2572`);
  - managed convolutions, which find no plan (`convolution_plan.cpp:612-660`);
  - lifetime routing, lane bands, the Meta planning trace, and the adapter
    scope.

  **WP-22 stage-thread backward (used for every training backward: planning,
  eager and capture).**
  - A RAII `StageThreadAutograd` scope saves the thread's `c10::AutogradState`,
    sets `multithreading_enabled = false`, and restores it on exit. Every
    training `backward()` call runs inside it.
  - libtorch's own engine then queues CUDA nodes to the calling thread's ready
    queue and executes them there (`engine.cpp:1549-1557`); Meta nodes already
    run there (`engine.cpp:67-73`).
  - Result: every foxburrow scope is live during backward. Meta replay of
    backward is traced exactly, eager backward is funded to the stage's claim,
    managed convolution/attention find their committed plan, and graph capture
    needs no cross-thread participation. `CheckpointFunction` recompute runs on
    the same thread.
  - The libtorch engine itself is unchanged.
  - **Fallback:** if any node type still escapes the calling thread, replace the
    engine for training with a foxburrow executor built on the public node API
    (`node.h` `operator()`, `next_edges`, `topological_nr`;
    `input_buffer.h` `InputBuffer::add`), installed per call. Reference: the
    engine's own `evaluate_function` / `thread_main` in
    `~/dev/reference/pytorch/torch/csrc/autograd/engine.cpp`.

  With WP-22 in place, WP-17 needs only:
  1. a `CudaGraphSession` used from the stage thread, which already satisfies
     its creating-thread check (`cuda_graph_session.cpp:150-154`) and
     thread-keyed pool filter (`:303-304`);
  2. static input/output buffers per captured shape, published with
     `publish_storage` (`cuda_graph_session.cpp:324-329`);
  3. plan accounting as LTX: `graph_storage_bytes = workspace_reuse_bytes` of
     the full-step replay plus a graph content key.

  If capture still exposes a blocker, `CudaGraphSession` is redesigned:
  - stream-keyed routing (`pool_for_stream`, `src/cuda_allocator.cpp:107-124`);
  - thread-local capture mode under the process-wide gate
    (`vmm_space.hpp:440-457`).

  The graph alternative ships either way.

  General rule for this project: any mechanism found to block a planned
  capability (graphs, fp8 backward, fused kernels, exact plans) is redesigned
  until the capability works. Blockers are never worked around by dropping the
  feature.
- WP-18 fused multi-tensor optimizer, clip and EMA (one launch each per step).
  The optimizer is **capturable**: step count, learning rate (schedule
  evaluated on device), loss scale and found-inf flag all live in device
  tensors in the training-state component. A graph-replayed step then updates
  correctly; a replay that reads build-time host values is a known silent
  failure (`tracel-ai/burn#5779`). libtorch's `_fused_adamw` already supports
  this form (`~/dev/reference/pytorch/aten/src/ATen/native/cuda/fused_adamw_impl.cu`).
- WP-21 fused LoRA epilogue: forward `X·W + s·(X·A)·B`; backward `dA`, `dB`, and
  `dX += s·(dY·Bᵀ)·Aᵀ`, reusing `X·A`.
- fp8 base on fp8-capable cards where it measures faster (owner decision 6).
- Overlapped copy and compute streams (§4.7).

---

## 5. Work packages (implementation order)

| # | Work | Files |
|---|---|---|
| 1 | `TrainingAdapterScope`, adapter forms | `no_init_layers.hpp`, new `train_adapter.{hpp,cpp}` |
| 1b | WP-22 `StageThreadAutograd` scope (multithreading disabled → libtorch engine runs CUDA backward on the stage thread) | new `train_autograd.{hpp,cpp}` |
| 1c | Base parameters `requires_grad=false` at materialise and in shape builders | `component_model.hpp`, shape-module builders |
| 2 | Frozen-base autograd: `FrozenScaledLinear` (dynamic-quant forward, transposed-fp8 or dequant backward), `GegluFunction`, `GroupNormNhwcFunction` (+Apex kernel), `CheckpointFunction`; SDXL `fp8_share` guard | new `train_autograd.{hpp,cpp}`, `group_norm_nhwc_bwd.cu`, `geglu_bwd.cu`, `unet.cpp`, `no_init_layers.hpp` |
| 3 | Attention training mode: Flash / Efficient (LSE) / cuDNN backends as alternatives; out-of-place Math | `attention_plan.{hpp,cpp}`, `cosmos_dit.cpp` |
| 3b | WP-16b: C++-callable SM120 cuDNN-frontend SDPA backward, if faster than the ATen backends | new `attention_sm120_bwd.*` |
| 3c | WP-16c: native CUDA SageBwd (INT8 trainable attention) with accuracy gate | new `sage_bwd.cu`, `attention_plan.cpp` |
| 4 | Managed `aten::convolution_backward` on the CUDA key (cuDNN backward-data/filter plans) | `convolution_plan.cpp` |
| 9b | Make `prepare_sdxl_identity` public; clean-base `GenerateParams` preparation for `TrainJob` | `dispatcher.hpp/cpp` |
| 5 | Meta mirrors for every backward op | `meta_operator_plan.cpp` |
| 6 | Capturable fused optimizers (AdamW, schedule-free AdamW, Prodigy(+SF), Adafactor, CAME; ADOPT to evaluate), clip, EMA, loss scaler | new `train_optim.{hpp,cpp,cu}` |
| 6b | WP-21: fused LoRA epilogue + fused LoRA/GEGLU feed-forward + fused DoRA compose (forward and backward) | new `train_fused_lora.cu` |
| 6c | Selective per-op checkpointing and checkpoint-input offload as plan alternatives | `train_autograd.cpp`, `train_resource_plan.cpp` |
| 7 | Training objectives (SDXL eps/v/zSNR, Anima flow) | new `train_objective.{hpp,cpp}` (reuses `DDPMSchedule`, `time_snr_shift`) |
| 8 | `TrainState` / `TrainCache` subkinds and tenancies, host masters, commit protocol | `model.hpp` (subkinds), new `train_state.{hpp,cpp}`, `model_cache.*` use |
| 9 | `TrainJob`, params, DAG, stages, plans | `job.hpp`, new `train_job.{hpp,cpp}`, `train_stages.cpp`, `train_resource_plan.cpp` |
| 10 | Capabilities, op gate, policy family, exclusivity, video, affinity | `config.cpp/hpp`, `gpu.cpp/hpp`, `scheduler.cpp/hpp`, `scheduler_driver.cpp`, `main.cpp`, `job.hpp` |
| 11 | Protocol: claim kind, dataset PUT, events, checkpoint frame, welcome | `http_server.cpp`, `dispatcher.hpp` |
| 12 | Writer, checkpoints, resume, cleanup | new `train_export.cpp`, `safetensors_writer` use |
| 13 | Graph capture alternative for training segments (on WP-22; redesign `CudaGraphSession` routing/capture mode only if capture exposes a further blocker) | `train_resource_plan.cpp`, `cuda_graph_session.{hpp,cpp}`, `cuda_allocator.cpp` |
| 14 | Config for glucose testing | `conf/foxburrow.ini` (`allow_capabilities`, `[training]`) |

## 6. Acceptance

All acceptance runs go through the real daemon and protocol: on glucose
(sm_120: 5090, 5080) now, and on Ada and Ampere cards once the owner authorises
testing there (§3.1). Every item below must pass on a 12 GB card of each
required architecture (4070-class Ada, 5070-class Blackwell) as well as on the
large cards.

1. **Correctness:** train SDXL and Anima LoRAs on a fixed dataset. Compare loss
   curves and sampled outputs with a reference trainer at the same data, steps,
   rank and seed.
2. **Compatibility:** files load on another worker's 16-bit base (bake and
   at-output) and match within tolerance, including fp8-trained files.
3. **Memory:** zero `[execution-overdraft]` lines (`vmm_space.cpp:2603-2607`)
   and no plan-exceeded throws over full runs on the 5090 and 5080.
4. **Exclusivity:**
   - no other job's stage claims the training card during a run;
   - a queued video waits or goes elsewhere;
   - the 5080 trains Anima only when `anima_train` is allowed, while Anima
     generation stays denied there.
5. **Resilience:**
   - an in-place retry restarts from the committed state, and is bit-identical
     with `params.deterministic`;
   - cancel stops at a step boundary;
   - a burrow restart resumes from the last committed segment;
   - cleanup removes exactly the job's files.
6. **Performance:** samples/s at least equal to the reference trainer on the
   same card and settings. The graph alternative must capture and replay
   successfully on both test cards and be measured against eager; a capture
   failure is a defect to redesign (WP-17), not an accepted fallback.

---

## 7. Research findings and reference copies (2026-10-06)

Research continues throughout implementation (§2b rule 3). Each work package
starts by re-checking its component against the current state of the art.

### 7.1 What the research changed in this plan

- **Attention backward on SM120 (RTX 5090/5080):**
  - FlashAttention-4 does not run on SM120.
  - cuDNN Frontend has a native SM120 SDPA backward (CuTe DSL; fp16/bf16; head
    dims to 256; prepared launches that support CUDA-graph replay). It is
    exposed through Python only.
  - libtorch's built-in Flash and Efficient (CUTLASS) backward run on SM120;
    a reported RTX 5090 measurement puts Efficient backward at 0.767 ms against
    0.885 ms for the alternative.
  - Deterministic backward is not supported on SM120 for some backends.
  - **Plan:** attention alternatives = ATen Flash, ATen Efficient, ATen cuDNN
    (`_scaled_dot_product_cudnn_attention(_backward)`, cuDNN 9.25 linked).
    Selection is by measured cost.
  - **Research item (WP-16b):** port the cudnn-frontend SM120 backward kernels
    to a C++-callable form (compile the CuTe-DSL kernels ahead of time and
    launch them through the managed attention plan) if they measure faster than
    the ATen backends.
- **SageBwd** (INT8 trainable attention; arXiv 2603.02170 and SageAttention3):
  - six of seven attention matmuls are INT8; `dP = dO·Vᵀ` stays FP16;
  - lossless in fine-tuning, and in pre-training at small tokens per step,
    which is exactly LoRA's regime (batch 1–4);
  - QK-norm stabilises it; Anima has QK-norm (`cosmos_dit.cpp:153-154`), SDXL
    does not;
  - up to 1.67× over FlashAttention-2 for forward + backward on an RTX 4090;
  - **no released code** (the downloaded SageAttention repo has no backward).
  - **Plan (WP-16c):** implement SageBwd natively in CUDA from the paper
    (Appendix A pseudocode) as an attention alternative, gated by an accuracy
    acceptance test (gradient cosine against full precision per layer, plus
    end-to-end LoRA quality), default on for Anima once it passes.
- **GroupNorm NHWC backward:** Apex `group_norm_v2` supersedes v1:
  - coalesced, with fused SiLU;
  - a compile-time `REQUIRES_WGRAD` that skips the weight gradient for a frozen
    GroupNorm (`apex/contrib/csrc/group_norm_v2/gn_cuda_host_template.cuh:355-515`);
  - instantiations for exactly the SDXL channel counts (320/640/960/1280/1920).

  **WP-15 copies group_norm_v2** (owner-approved) instead of v1.
- **fp8 frozen base:** torchao and Unsloth use the same scheme as WP-14:
  dynamic fp8 activation quantisation forward; backward dequantises the weight
  and computes only `grad_input`, skipping the weight gradient for frozen
  weights (pytorch/ao#4471). This confirms option (b); option (a), a transposed
  fp8 copy, stays as a measured alternative.
- **Fused LoRA kernels:**
  - Unsloth fuses LoRA with the base GEMM and the MLP activation, forward and
    backward, including an **exact GEGLU** variant
    (`unsloth/kernels/fast_lora.py:281`). That matches SDXL's GEGLU feed-forward,
    so **WP-21 adds a fused LoRA+GEGLU feed-forward path** (CUDA, rewritten).
  - Fused DoRA ("Scaling DoRA", arXiv 2603.22276; `dorafactors`): factored norm
    `O(d_out·r + r²)` instead of `O(d_out·d_in)`, one compose kernel
    `(g−1)⊙base + g⊙s⊙lora`, backward fused, magnitude gradient via a
    deterministic reduction. **WP-1 implements DoRA this way.**
- **Optimizers:** AdamW stays the default (a controlled diffusion-optimizer
  benchmark finds Adam best at long horizons). Schedule-free AdamW, Prodigy
  (and Prodigy+schedule-free) and CAME are fast-converging,
  low-tuning options that suit short LoRA runs, so WP-6 implements all of them
  as fused multi-tensor CUDA kernels. ADOPT is a candidate to evaluate.
- **Timestep sampling and loss weighting:**
  - **Anima** (sd-scripts reference): samplers `uniform`, `sigmoid(scale)`,
    `shift`, `flux_shift`, density-based logit-normal/mode, plus a per-sample
    offset (`library/flux_train_utils.py:473-513`); weightings `none`,
    `sigma_sqrt`, `cosmap` (`library/anima_train_utils.py:228-242`); target
    `noise − latents` (`anima_train_network.py:268-347`).
  - **SDXL:** min-SNR γ, debiased estimation, v-pred loss scaling and
    zero-terminal SNR (`library/custom_train_functions.py:30-112`); pyramid
    (multires) noise and noise offset (`:458-485`).
  - **New candidate:** adaptive timestep sampling (per-bin loss EMA). All of
    these are `params.noise.*` options (§4.8).
- **Activation memory:**
  - per-operation selective checkpointing (TorchTitan SAC: keep matmul
    outputs, recompute elementwise and norms);
  - checkpoint-input offload to pinned host with prefetch (Unsloth offloaded
    checkpointing; sd-scripts `cpu_offload_checkpointing`);
  - selective checkpointing for Anima (`ruwwww/sd-scripts`).

  These become **additional plan alternatives** in WP-11, each priced exactly;
  offload pays PCIe transfer in the plan.
- **Graph capture of training:** capture forward + backward + capturable
  optimizer per bucket shape; on small models, replay is reported 6–10× faster
  than eager. Optimizer correctness under replay requires device-resident state
  (above).

### 7.2 Reference copies (outside the repo: `~/dev/reference`)

Shallow clones at the recorded commits. They are for reading during
implementation; nothing is copied into this tree except owner-approved code.

| Reference | Commit | Used for |
|---|---|---|
| pytorch (sparse, tag v2.13.0) | `cf30153` | autograd engine and threading, `derivatives.yaml`, cuDNN conv backward, SDPA backends, fused AdamW, `CUDAGraph` |
| kohya-ss/sd-scripts | `690ea7f` | SDXL and Anima training loops, bucketing, losses, LoRA/LyCORIS key formats |
| ruwwww/sd-scripts | `77c9de4` | selective checkpointing for the Anima DiT |
| tdrussell/diffusion-pipe | `334106c` | Anima/Cosmos training by the Anima author; ComfyUI-format output |
| ostris/ai-toolkit | `ecee894` | the trainer CivitAI uses; Anima support; LoRA export |
| Nerogar/OneTrainer | `23df383` | Anima loader, training features |
| bghira/SimpleTuner | `d6b5939` | Anima, training features |
| KohakuBlueleaf/LyCORIS | `4a6a333` | LoCon/LoHa/LoKr/DoRA math and key names |
| comfyanonymous/ComfyUI | `0752bcb` | LoRA loading conventions, Anima model reference |
| NVIDIA/apex | `575968b` | `group_norm_v2` NHWC forward/backward (approved for copy) |
| NVIDIA/cudnn-frontend | `faa5dc9` | SM120 SDPA backward kernels |
| Dao-AILab/flash-attention | `76d9331` | attention backward reference |
| thu-ml/SageAttention | `d1a57a5` | INT8 attention kernels (forward; basis for SageBwd) |
| unslothai/unsloth | `c17ca64` | fused LoRA forward/backward, GEGLU, offloaded checkpointing |
| sockeye44/dorafactors | `897baec` | fused DoRA |
| linkedin/Liger-Kernel | `2024b7d` | fused norm/activation backward kernels |
| latentCall145/channels-last-groupnorm | `32a569a` | alternative NHWC GroupNorm kernel |
| facebookresearch/schedule_free | `70785b5` | schedule-free AdamW |
| konstmish/prodigy | `3efb213` | Prodigy |
| LoganBooker/prodigy-plus-schedule-free | `338cf40` | Prodigy + schedule-free |
| yangluo7/CAME | `e77c5c0` | CAME |
| iShohei220/adopt | `6468572` | ADOPT |

### 7.3 Sources

- kohya sd-scripts Anima merge and features: https://github.com/kohya-ss/sd-scripts,
  https://deepwiki.com/kohya-ss/sd-scripts/7.3-anima-training
- cuDNN SDPA backward SM120: https://docs.nvidia.com/deeplearning/cudnn/latest/fe-oss-apis/attention/sdpa_bwd_sm120.html,
  https://github.com/NVIDIA/cudnn-frontend/releases/tag/v1.30.0
- FlashAttention-4 on SM120: https://gist.github.com/solatticus/aab6ec3a0436748b021cbbdd12e8c739
- SageBwd: https://arxiv.org/abs/2603.02170; SageAttention3: https://arxiv.org/abs/2505.11594
- Apex group_norm_v2: https://github.com/NVIDIA/apex/pull/1887
- fp8 frozen-base backward: https://github.com/pytorch/ao/pull/4471, https://docs.unsloth.ai/new/fp8-reinforcement-learning
- Fused DoRA: https://arxiv.org/html/2603.22276
- Unsloth / fused LoRA kernels: https://axolotlai.substack.com/p/accelerating-lora-fine-tuning-with
- Optimizer benchmark for diffusion: https://arxiv.org/pdf/2609.23055
- Min-SNR: https://openaccess.thecvf.com/content/ICCV2023/papers/Hang_Efficient_Diffusion_Training_via_Min-SNR_Weighting_Strategy_ICCV_2023_paper.pdf
- Flow-matching weighting: https://arxiv.org/pdf/2603.06454
- Selective checkpointing: https://arxiv.org/pdf/2410.06511
- Training-step graph capture pitfalls: https://github.com/tracel-ai/burn/issues/5779,
  https://github.com/pytorch/torchtitan/pull/4660
