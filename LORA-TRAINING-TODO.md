# LoRA training in foxburrow — implementation plan

Status: **the trainer itself is built and runs (§8). How a training job is
queued, placed, fed, reported and resumed is being REDESIGNED: §9 (owner,
2026-10-09) is the current design for all of that, and for the queue changes
that came out of the same discussion and concern every job type. Where §3,
§4 or §8 said otherwise they have been cut down to what still holds and point
at §9.** Statements about the burrow's behaviour in §1 were established by
reading the source at commit `f2f4f923` and are cited `file:line`. Design
documents were deliberately not used as a source. Owner decisions are
recorded in §3 and §9.1.

Goal: native C++ LoRA training for **SDXL** and **Anima**, built into the
burrow and the bot as ordinary queued work:
- one row of the bot's one queue, sorted and placed like any other job (§9.2);
- assigned by the bot only to a card the burrow says can start it now (§9.3);
- fed and reported over the normal burrow connection (§9.4);
- decomposed into stages and placed by the existing burrow scheduler;
- admitted by exact resource plans and funded by the one VRAM arena;
- timed stage by stage in `queue_stages` like generation (§9.7).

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
2. **A started training run is never paused for other work** (confirmed
   2026-10-09): a video that needs its card waits until the run ends. Which
   of a waiting video and a waiting training job goes first is the queue's
   order, decided by the bot (§9.2).
3. **Test on glucose 5090 and 5080.**
4. **Per-engine training capabilities.** `sdxl_train` and `anima_train` are
   separate. They are opt-in per card: not every card trains, and not every
   card trains every model type.
5. **Apex kernel** (NHWC GroupNorm backward) may be copied in with its BSD
   notice. (Reading it showed it runs on none of our cards, so K-1 in §4.12 is
   our own kernel; only its barrier lines would be copied, if at all.)
6. **fp8 base allowed** only if the trained LoRA works on every other worker
   with no runtime conversion.
7. **Datasets ≤ 1000 images.** (What is kept and for how long changed on
   2026-10-09: the bot keeps every epoch's LoRA, and a burrow's copies of
   pictures and LoRAs are housekeeping. See §9.4.)
8. **Code-only research.** Design documents are not a source.
9. **Hardware targets:** RTX 40-series (Ada, sm_89) and RTX 50-series (consumer
   Blackwell, sm_120) are required. The RTX 3090 Ti (Ampere, sm_86) is desired,
   at lower priority.
10. **Training is rare; generation is the card's normal job.** When a training
    job ends (done, failed or cancelled), the card returns to image and video
    work immediately. Nothing of training stays on the card or in host memory
    after the job (§4.10), and nothing is reserved for training while no
    training job exists.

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
| GroupNorm NHWC fwd/bwd (our K-1, §4.12; Apex v2 itself runs only on sm_100) | yes | yes | yes |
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
3..3+S-1  train_<fam>_segment   GPU  K_i optimizer steps each, after(i-1)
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
  - `S = ceil(steps / K)`.
  - Every segment of a family uses **one op tag**, `train_<fam>_segment` (the
    index is only in the stage id), so the watchdog's per-tag statistic
    (`work_queue.cpp:1347-1349`) aggregates across segments.
  - K targets `[training] segment_target_seconds`. The per-step time comes from
    a new traffic statistic recorded by each finished segment (segment runtime
    ÷ its step count, keyed `train_<fam>_step`). The existing
    `observed_op_runtime_ms` is per stage, not per step, so it cannot be used
    for this directly.
  - With no history, K = `[training] segment_steps`.
  - Both are new INI settings (INI only).
  - `segment_target_seconds` must stay far below the running-stage watchdog
    floor of 1800 s (`work_queue.cpp:1228`, `:1347-1355`); the config loader
    rejects a value above a third of it.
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
- **Roles are overridden explicitly.** `Stage::role()` is virtual and defaults
  to a substring scan of the op tag (`stage.hpp:249`, `stage_role.hpp:12-25`).
  By that scan no `train_*` tag is `Prep` (it needs `bake` or `_load`), so:
  - `TrainPrepStage` and `TrainExportStage` return `StageRole::Prep` (CPU lane;
    they count against the bake lane, `scheduler_driver.cpp:606-608`);
  - the cache and segment stages return `StageRole::Atomic`.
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
- The fence is **default-deny**: a `train_sdxl_*` / `train_anima_*` stage is
  refused unless the card's `allow_capabilities` lists that capability. This
  matters because an empty `allow_ops` allows every leaf op
  (`config.cpp:168`), so without the fence every card would accept training.
- Add both to `known_capabilities` (`config.cpp:315-327`) and to
  `conditional_capabilities` (`config.cpp:341-344`), so a card without the
  capability does not advertise it at all, and the bot routes training only to
  cards that have it.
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
- **Getting the card: REDESIGNED, see §9.3.** As built, the burrow accepts a
  training claim whenever it likes the request, then itself picks a card
  (`reconcile_train_demand`), marks it, stops placing new work there and
  waits for what is on it to finish. The bot learns whether a card was free
  only by claiming and being refused. That goes: the burrow advertises, per
  card, that it can start a training run now, and the bot assigns a run only
  against that. What stays of the mechanism is the card's exclusivity while
  a run holds it, and letting image jobs already on the card finish.
- **Giving the card back (owner decision 10):** at the training job's terminal
  transition, in this order: clear `train_demanded`, release the reservation
  (`mark_job_reservation_terminal`, `gpu.cpp:1573-1592`), free the training
  components (§4.10), wake the scheduler. The base model the job trained on
  stays resident as an ordinary evictable copy, which is what generation would
  want next anyway.
- **Video waits while a run holds the card:**
  - `video_demanded()` does not refuse later segments of an already-reserved job
    (`gpu.cpp:1091-1095` exempts reserved jobs).
  - `reconcile_video_demand`'s `eligible` (`scheduler_driver.cpp:333-393`)
    treats a card holding a `train` reservation as ineligible, so a queued video
    drains toward another card or waits.
  - Before a run has the card, video and training compete only through the
    bot's queue order (§9.2); the burrow does not arbitrate between them.
- **Card affinity:** after the first GPU claim, `TrainJob` pins itself to that
  lane with `set_pinned_gpu` (`job.hpp:161`), and the rest of the DAG runs
  there. A new `Job::clear_pinned_gpu` is called by the OOM-requeue path
  (`gpu_runner.cpp:355-370`) so a failure can move the job.
- **Urgency:** decided by the bot (§9.2): a training job sorts by its user's
  tier like any job, and its "waited too long" budget is hours, not minutes.

### 4.3 Dataset and schedule (prep stage)

- **Transfer: REDESIGNED, see §9.4.** As built, the bot packs every picture
  into one `.fbds` container (a JSON manifest followed by the image bytes)
  and sends it with an HTTP `PUT /api/v1/datasets/<sha256>`. That goes:
  pictures travel one by one over the normal burrow connection, each named by
  its own hash, and the burrow asks only for those it does not hold. What the
  manifest carries per image stays the same and moves into the claim:
  captions (tags and/or natural), optional per-image repeats, the
  regularisation flag, and the alpha channel as the mask.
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
     unload})` (the row's evict_priority was removed 12-19: a card weighs nothing) (`residency.cpp:86-113`);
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
  bucket table, caption variants, dtype). It is freed when its job ends
  (decision 10), so it is not kept for a later job.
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
  - The backward is **our own kernel, K-1 in §4.12**. Reading Apex
    `group_norm_v2` showed it cannot be copied as it stands: it dispatches only
    for sm_100 with ≥148 SMs, has compile-time shapes without SDXL-1024's, and
    its backward is always cooperative. K-1 takes its tiling ideas and, as an
    optional variant, its barrier (BSD notice kept for those lines).
  - Input gradient only: frozen GroupNorm needs no weight gradient.
  - The forward returns its `statistics` (mean, rstd), which it already
    computes; scratch is plan-declared with a Meta mirror.
- All other fused kernels and their backward forms are specified in §4.12.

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

**The transport is REDESIGNED, see §9.3 and §9.4**: the claim comes over the
bot's normal burrow connection with the run's queue id as its job id, names
its pictures by hash instead of a dataset container, and everything the
burrow reports (progress, previews, every epoch's LoRA, the result) goes back
over that same connection. The training parameters below are unchanged.

- **`claim` kind `"train"`** (`http_server.cpp:4440`) with `params`:
  - `family` (`sdxl`|`anima`), `model`, the pictures (§9.4);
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
- **`train_validation`** frame (§8.1 item 93): `{job_id, tag, step, images,
  loss, levels, losses}`, sent for each measurement of a request with
  `validation{images, levels}`; `tag` is `base`, `epoch<N>` or `final`.
- `resolutions` (§8.1 item 92): one to four resolutions every image is
  trained at; `resolution`, if also named, is the largest of them.
- **Result:** the final LoRA is pushed to the bot like every epoch's (§9.4).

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
- **Checkpoints and resume: see §9.4 and §9.5.** In short: every epoch's LoRA
  is written in the background and pushed to the bot, which keeps it; the
  burrow's own training state on disk is keyed by the run's queue id and
  serves a resume on the same burrow; a resume anywhere else starts from the
  last epoch's LoRA.

### 4.10 Cleanup

**What a burrow may delete is REDESIGNED, see §9.4.** A burrow's copies (the
pictures it holds by hash, its training state, its private LoRAs) are
housekeeping, removed by literal paths derived from hashes and ids, never by
pattern. Nothing of a run is deleted from the bot.

Prep rejects more than 1000 images as terminal `ParamInvalid`.

**Immediate release at terminal (owner decision 10).** At the job's terminal
transition, without waiting for `result_ack` or for eviction pressure:
- the `TrainState` and `TrainCache` rows are unloaded and their spans freed
  (they are not left as evictable residents);
- published graph pools for the job's captured steps are released;
- the pinned host masters are freed (`cudaFreeHost`) and the job's holds drop,
  which returns the host reservations;
- the drain flag and reservation are released (§4.2), and the scheduler is
  woken.

There is no standing training pool, no
reserved VRAM and no reserved host memory while no training job exists; the
`[training]` INI section holds limits and targets only.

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

### 4.12 Kernel design (every kernel on the training path)

Owner directive: all kernels, the best version of each; fix gaps in existing
kernels; add training support by small additions where that works; consider one
megakernel. This section is design only. Every kernel below obeys the same
contract.

**Contract for every training kernel (K-0):**
- Builds for sm_86, sm_89 and sm_120 from one source; per-arch variants are
  selected at call time from the cached compute capability (the pattern
  `nf4_kernel.cu` and `sage_fp8_supported` already use).
- No allocation inside the kernel wrapper that the plan cannot see. Scratch is
  an explicit tensor from the arena; the wrapper has a Meta branch that
  allocates the same tensors in the same order (the pattern at
  `group_norm_nhwc.cu:174-177`, `fp8_quant.cu:213-218`).
- No host synchronisation, no host-read scalars, no thread-local device state:
  a kernel must replay correctly from a captured graph (WP-17).
- No early return before a full-mask warp shuffle (`fp8_quant.cu:54-60`).
- Forward kernels shared with inference keep inference's rounding points, so
  inference output does not change. Each change to a shared kernel is verified
  with the testset before and after, and timed; inference must be at least as
  fast.
- Each backward kernel is tested against libtorch autograd of the unfused op
  chain in fp32 (gradient cosine and max relative error per kernel), on each
  architecture.
- Deterministic reductions (fixed tree order; no `atomicAdd` on floats), so
  `params.deterministic` holds.

#### 4.12.1 What the code shows today

Per denoiser block, the ops between library calls (GEMM, convolution,
attention) are:

| Model | Op chain (code) | Launches today | Fused kernel today |
|---|---|---|---|
| SDXL ResBlock | GroupNorm+SiLU (`unet.cpp:119`, `:124`, `:899`) | 3 + 2 allocations (`group_norm_nhwc.cu:139-153`, `:174-175`) | yes, forward only |
| SDXL transformer | LayerNorm ×3, residual add ×3 (`unet.cpp:410-412`) | ATen | no |
| SDXL feed-forward | GEGLU (`unet.cpp:362`) | 1 | yes, forward only |
| fp8 linear, dynamic path (training, WP-14) | dynamic activation quantise (`fp8_quant.cu:212-266`) | 4 (zero-fill, amax, scale, quantise); activation read twice | partly |
| Anima block ×3 | fp32 LayerNorm + modulate (`cosmos_dit.cpp:275`, `:282`, `:289`; `dit_common.cpp:44-47`) | upcast, layer_norm, downcast, add, mul, add | **none** |
| Anima attention | q/k RMSNorm (`qwen3_encoder.hpp:28-34`) then RoPE (`cosmos_dit.cpp:44-56`) | ~8 + ~8 per tensor, several fp32 temporaries 2× the activation | **none** |
| Anima residual | `addcmul` gate (`cosmos_dit.cpp:277`) | 1 | native |
| Anima MLP | exact GELU (`cosmos_dit.cpp:188`) | 1 | native |

Anima has no fused kernels at all, in inference or training. That is the
largest gap found, and fixing it speeds up inference as well.

#### 4.12.2 Gaps in existing kernels (fixed as part of this work)

1. **`group_norm_nhwc.cu`:**
   - three launches, and the input is read from global memory twice;
   - `partial` and `statistics` are allocated per call;
   - one thread per element with per-element divides in `apply_norm` (`:111-124`),
     no vector loads;
   - no backward, and the statistics are not returned.
2. **`fused_norm.cu`:**
   - `rms_norm_w_fused` and `rms_norm_mod_fused` convert the weight, scale and
     shift to fp32 on every call (`:193-195`, `:206-212`, `:355`, `:365`): one
     allocation and one cast launch each, per call;
   - one 256-thread block per row (`:133`), which is wrong for narrow rows:
     Anima's q/k norm has 64- or 128-wide rows and millions of them;
   - `swiglu_fused` has no fp32 case while `geglu_fused` does (`:327-339`);
   - no backward for any of them.
3. **`fp8_quant.cu` `quantize_dynamic`:** four launches and two reads of the
   activation per call. SDXL and Anima inference normally use the calibrated
   static scale (one launch), so they do not pay this; training does, because
   WP-14 uses the dynamic path for every promoted linear (a code comment at
   `fp8_quant.cu:272` puts the SDXL count at 630, to be re-counted).
4. **`attention_kernel_plan.cu`:** mirrors only the forward CUTLASS kernel
   candidates (`:27-29`). Backward candidates (`kernels/cutlassB.h`,
   `kernel_backward.h` in the installed libtorch) are not mirrored, so backward
   workspace cannot be planned yet.
5. **`sage/`:** forward only, and only for cards with fp8 tensor cores
   (`sage_attention.cu:66-67`).
6. **Anima:** no fused norm, modulate, RoPE or gated-residual kernels (above).
7. **fp8 base on sm_86:** the weights are expanded to 16-bit after load
   (`sdxl_components.cpp:503`), so a 3090 Ti gets no memory benefit from an fp8
   file.

#### 4.12.3 The megakernel question

Evaluated: one persistent kernel for the whole training step (the MPK / Hazy
Research style). **Not chosen as a single kernel**, for reasons in the code:

- The step's time is in GEMM, convolution and attention. Those run in cuBLAS,
  cuDNN and CUTLASS kernels tuned per architecture. A megakernel would have to
  re-implement all three at that quality for sm_86, sm_89 and sm_120.
- SDXL is convolutional; the published megakernels are transformer inference
  only.
- What a megakernel removes is launch and scheduling overhead. A captured graph
  per bucket shape (WP-17) removes the same overhead: one submission per step.

**What is built instead, which gets the same result:**
1. **One graph per step and shape** (WP-17): forward, backward, optimizer and
   EMA replayed as one submission.
2. **Region kernels:** every chain of non-library ops between two library calls
   becomes exactly one kernel forward and one backward (K-1 to K-7).
3. **Owned GEMMs where the library cannot fuse:** the low-rank adapter path and
   the fp8-weight GEMM (K-8, K-9) are written here, with the adapter math in
   the epilogue.
4. **One optimizer megakernel** (K-10): clip, every optimizer, EMA and the loss
   scaler for all adapter tensors in one launch.

A single persistent step kernel is revisited only if profiling of the captured
graph shows scheduling gaps between nodes that region fusion cannot close.

#### 4.12.4 Kernel designs

**K-1 GroupNorm NHWC (+SiLU), forward and backward — rewritten.**
- Finding: Apex `group_norm_v2` cannot be used as it stands.
  - It dispatches only for runtime arch 1000 with at least 148 SMs and throws
    otherwise (`gn_cuda_host_template.cuh:40-48`), so it runs on none of
    sm_86/89/120.
  - HW and C are compile-time and limited to a fixed list
    (`gn_dispatch_hw_c.hpp`); the list has no 16384 (SDXL at 1024²) and no
    bucket shapes.
  - Its backward is always a cooperative (persistent) launch
    (`gn_cuda_host_template.cuh:413-415`), and the weight-gradient-free case is
    an unimplemented TODO there.
- Design: our own kernel family, runtime shapes, using v2's two tiling ideas.
  - **Forward:**
    - *block mode*, when one group of one sample fits one block's registers
      (v2's rule, `:95-107`): a single launch that loads once, reduces in the
      block, applies and writes;
    - *tile mode* otherwise: the existing three-phase scheme, with vector
      loads, loop-carried indices instead of per-element divides, and scratch
      taken from one plan-declared buffer.
    - Both return `statistics` (`[n, groups, 2]` = mean, rstd), which the tile
      mode already computes (`group_norm_nhwc.cu:101-102`). This is the small
      training hook; inference ignores it.
  - **Backward (input gradient only; GroupNorm is frozen):**
    - `g = dY · silu'(n)` when SiLU is fused, with `n` recomputed from `x`,
      mean, rstd, weight and bias, so the forward saves no extra activation;
    - `ĝ = g · w`; per (sample, group) sums `S1 = Σĝ`, `S2 = Σĝ·x̂`;
    - `dX = rstd · (ĝ − S1/m − x̂ · S2/m)`.
    - Same two modes as forward. Tile mode needs no cross-block barrier: sums
      in phase 1, combine in phase 2, apply in phase 3.
    - A cooperative single-launch variant (v2's barrier,
      `gn_cuda_kernel.cuh:68-98`) is a measured alternative on cards where it
      wins. The barrier counter works from any starting value, so it is plain
      plan workspace. NVIDIA's guide permits cooperative launches in graphs
      without MPS; capture is verified at implementation before this variant
      is offered.
  - **LyCORIS norm adapters:** a weight/bias-gradient variant (two extra
    per-channel sums) selected only when the adapter scope targets the norm.
- Any lines taken from Apex (the barrier) keep the BSD notice; the rest is
  written here.

**K-2 LayerNorm + modulate (Anima), forward and backward — new.**
- Forward: one launch per row batch: fp32 mean/variance in registers,
  normalise, round to the activation dtype at the point inference rounds
  (`dit_common.cpp:46`), then `· (1 + scale) + shift` with the three `chunk`
  views read directly. Saves rstd per row (fp32, `[B·L]`).
- Backward: `dX` by the LayerNorm formula with the modulate scale folded in;
  `dScale = Σ_rows dY · x̂` and `dShift = Σ_rows dY` reduced deterministically
  (they feed the adaLN linears, which may carry adapters).
- Row layout: 2048-wide rows use one block per row; the same source has the
  narrow-row form of K-3.
- Inference switches to the same forward once the testset shows identical
  output.

**K-3 RMSNorm, forward and backward — existing kernel extended, plus a
narrow-row form.**
- Fix gap 2: weight, scale and shift are read in their stored dtype inside the
  kernel (or from an fp32 copy cached with the module), so no per-call cast.
- Narrow-row form: one warp per row, many rows per block, for q/k norm.
- Backward for `rms_norm_w`, `rms_norm_mod`: `dX = inv·(w·dY − x̂·mean(w·dY·x̂))`,
  with weight/scale/shift gradients only when an adapter targets them.
- `swiglu_fused` gets its fp32 case and a backward (not used by SDXL or Anima;
  it closes the gap for later families).

**K-4 q/k RMSNorm + RoPE in one kernel (Anima), forward and backward — new.**
- Forward: per (token, head) row: fp32 RMS, normalise, round, `· weight`
  (rounding points as `qwen3_encoder.hpp:32-33`), then the split-half rotation
  (`cosmos_dit.cpp:50-55`) with cos/sin read per token, and write directly in
  the `[B, H, L, Dh]` layout attention needs. That also removes the transpose
  copy. Cross-attention uses the same kernel with rotation off.
- Backward: the rotation is orthogonal, so `d(pre-rot) = Rᵀ·dOut`; then the
  RMSNorm backward of K-3. One launch.
- Replaces about 16 launches and several fp32 temporaries per tensor.

**K-5 Gated residual (Anima) and plain residual+norm (SDXL).**
- Anima: `x + gate·attn` (`cosmos_dit.cpp:277`) is fused into the next
  sub-block's K-2 forward (it reads `x` and `attn`, writes both the new `x` and
  the normalised, modulated output). Backward mirrors it. This is the
  "residual + LayerNorm + modulate" fusion measured at 22.7% of DiT stream time
  in FastVideo's Wan profile (§7.3).
- SDXL: `h + attn` followed by affine LayerNorm (`unet.cpp:410-412`) gets the
  same fused residual+LayerNorm kernel, forward and backward.

**K-6 GEGLU, forward and backward.**
- Forward: the existing `geglu_kernel` unchanged (`fused_norm.cu:245-263`).
- Backward: one kernel reading `h` and `dY`, writing `dH` for both halves:
  `dValue = dY · gelu(gate)`, `dGate = dY · value · (Φ(gate) + gate·φ(gate))`,
  with `gelu(gate)` rounded exactly as the forward rounds it (`:260`).
- Exact GELU (Anima MLP, `cosmos_dit.cpp:188`) gets the same pair, and is
  folded into the adapter epilogue of K-8 when the first linear has an adapter.

**K-7 fp8 dynamic quantise — two launches instead of four.**
- Launch 1: each block writes its own abs-max to `partial[block]` (no atomics,
  so no zero-fill launch and no initialised state).
- Launch 2: each block reduces `partial[]` in its prologue (the grid is capped,
  so this is a few hundred floats), derives the scale with the same clamp logic
  as `scale_from_amax_kernel` (`:75-102`), quantises, and block 0 writes the
  scale for the GEMM.
- When the producer is one of our kernels (K-2, K-5, K-6), the per-block
  abs-max is written by that kernel's epilogue, leaving one launch. NaN/inf
  guards are kept exactly (`:79-101`, `:191`).
- Inference gets the same reduction.

**K-8 Adapter kernel: low-rank path fused, forward and backward — new, owned
GEMM.**
- Forward, one kernel per adapted linear: `T = X·A` (rank r ≤ 128, so `T` is
  small), `Y = Y_base + s·T·B`, written into the base GEMM's output buffer.
  `T` is kept for backward.
- Backward, one kernel: `U = dY·Bᵀ` (`[M, r]`), then `dB = s·Tᵀ·dY`,
  `dA = s·Xᵀ·U`, and `dX += s·U·Aᵀ` accumulated into the base path's `dX`.
- Tensor-core `mma` for bf16/fp16 on all three architectures (m16n8k16 exists
  from sm_80), fp32 accumulation, deterministic.
- Variants from the same source:
  - DoRA compose `(g−1)⊙base + g⊙s⊙lora` with the factored norm
    (`dorafactors`), magnitude gradient by deterministic reduction;
  - LoHa / LoKr: the small factor products are formed first (they are tiny),
    then the same kernel;
  - LoCon 1×1 as a linear; LoCon 3×3 stays on cuDNN (two convolutions).
  - GEGLU / GELU epilogue for feed-forward layers (Unsloth's fused form).
- Planning: `T` and `U` are plan-declared; the Meta branch mirrors them.

**K-9 fp8-weight × 16-bit-activation GEMM — new, owned GEMM.**
- Purpose: keep the base at fp8 size in VRAM while activations **and
  gradients** stay 16-bit. `_scaled_mm` needs both operands in fp8, so backward
  option (a) of WP-14 would quantise the gradient to e4m3; that must not be
  assumed safe.
- Design: a CUTLASS-style GEMM whose weight tile is loaded as e4m3 bytes and
  decoded to bf16 in shared memory (table or bit decode, as
  `nvfp4_w4a16.cu` decodes in-register), then standard bf16 `mma`. The weight
  scale is applied in the epilogue. It reads the weight in either orientation,
  so backward `dX = dY·W` needs **no transposed copy and no dequantised
  workspace**.
- Needs no fp8 tensor cores, so it runs on sm_86: the 3090 Ti and 12 GB cards
  can keep an fp8 base resident for training (fixes gap 7 for training; the
  same kernel is then available to inference there).
- WP-14's backward alternatives become, each priced exactly and measured:
  - (a) transposed fp8 copy + `_scaled_mm` with quantised gradient — offered
    only if it passes the gradient-cosine gate;
  - (b) per-layer dequant in workspace + dense GEMM;
  - (c) K-9, no extra bytes.
- Forward alternatives: existing fp8×fp8 `_scaled_mm` (K-7), or K-9 with
  unquantised activations.

**K-10 Optimizer megakernel — new.**
- One launch per step over a packed parameter table (offset, length, group id,
  per-group lr/decay) covering every adapter tensor:
  - global gradient norm (deterministic two-stage sum) and clip factor;
  - the update for the selected optimizer: AdamW, schedule-free AdamW,
    Prodigy(+SF), Adafactor/CAME (factored second moment needs row/column sums:
    a second small launch), ADOPT;
  - EMA of the weights; loss-scale update and skip-on-overflow.
- All scalars (step, lr schedule, `d` for Prodigy, found-inf) are device
  words in the TrainState component (capturable, WP-18).
- Two launches where a global reduction must precede the update (norm, Prodigy
  statistics): reduce, then update.

**K-11 Loss and noise kernel — new.**
- One kernel: read `x0`, noise, per-sample σ/weights; write `x_t` and the
  target (ε, v or flow `ε − x0`) for the forward. A second kernel after the
  model: weighted MSE (min-SNR, debiased, v-pred scaling, masks) to a
  per-sample loss and the `dPred` gradient directly, so autograd starts at the
  model output with no loss graph.
- Noise offset and multires (pyramid) noise are generated in the first kernel's
  wrapper from the job generator, on device.

**K-12 Attention.**
- 16-bit path: ATen Flash / Efficient / cuDNN backends as alternatives (WP-16).
  Fix gap 4: mirror the backward kernel candidates from `kernels/cutlassB.h`
  in `attention_kernel_plan.cu`, so backward workspace is planned exactly.
- K-4 writes q/k in attention layout, removing the transposes.
- SageBwd (WP-16c) is built from the existing vendored forward
  (`src/sage/qattn`), which keeps its quantisation recipe; sm_89 and sm_120.
  sm_86 uses the 16-bit backends.
- cuDNN-frontend SM120 backward (WP-16b) remains a measured candidate for
  sm_120 only.

**K-13 Convolution (SDXL).**
- cuDNN stays (managed `convolution_backward`, WP-4). No library offers input
  fusion for convolution (§7.1), so the gain here is: NHWC end to end,
  backward-data only for frozen convolutions (no backward-filter unless LoCon
  targets the layer), and algorithm choice priced in the plan.
- Nearest upsample backward (`unet.cpp:489`) is fused into the following
  convolution's input-gradient consumer as one small kernel (sum of 2×2).

**Not on the SDXL/Anima training path** (no change planned, listed for
completeness): `int8_convrot.cu`, `nvfp4_quant.cu`, `nvfp4_w4a16.cu`,
`nf4_kernel.cu`, `h3_vdn_kernels.cu`, `ltx_pixel_norm.cu`, `rgb_to_nv12.cu`.
A base in one of those formats trains through WP-14 option (b).

#### 4.12.5 Per-architecture summary

| Kernel | sm_86 | sm_89 | sm_120 |
|---|---|---|---|
| K-1 to K-6, K-10, K-11, K-13 | yes | yes | yes |
| K-7 fp8 quantise (+ `_scaled_mm`) | — (no fp8 tensor cores) | yes | yes |
| K-8 adapter GEMM | yes | yes | yes |
| K-9 fp8-weight GEMM | yes | yes | yes |
| K-12 SageBwd | — | yes | yes |
| K-12 cuDNN-frontend backward | — | — | candidate |
| K-1 cooperative variant | measured | measured | measured |

#### 4.12.6 Order and acceptance for kernels

1. Inference-neutral additions first (statistics output, backward kernels,
   plan mirrors): no inference change.
2. Shared-forward rewrites (K-1 forward, K-3 cast removal, K-7, Anima K-2/K-4/
   K-5 in inference) one at a time, each with testset identity and a timing
   comparison.
3. Each kernel passes its gradient test (K-0) on sm_120 on glucose; sm_89 and
   sm_86 when testing there is authorised.
4. End-to-end: samples/s and loss curves against the reference trainer (§6),
   eager and graph-replayed.

---

## 5. Work packages (implementation order)

| # | Work | Files |
|---|---|---|
| 1 | `TrainingAdapterScope`, adapter forms | `no_init_layers.hpp`, new `train_adapter.{hpp,cpp}` |
| 1b | WP-22 `StageThreadAutograd` scope (multithreading disabled → libtorch engine runs CUDA backward on the stage thread) | new `train_autograd.{hpp,cpp}` |
| 1c | Base parameters `requires_grad=false` at materialise and in shape builders | `component_model.hpp`, shape-module builders |
| 2 | Frozen-base autograd: `FrozenScaledLinear` (dynamic-quant forward, transposed-fp8 or dequant backward), `GegluFunction`, `GroupNormNhwcFunction` (K-1 kernel, §4.12), `CheckpointFunction`; SDXL `fp8_share` guard | new `train_autograd.{hpp,cpp}`, `group_norm_nhwc_bwd.cu`, `geglu_bwd.cu`, `unet.cpp`, `no_init_layers.hpp` |
| 3 | Attention training mode: Flash / Efficient (LSE) / cuDNN backends as alternatives; out-of-place Math | `attention_plan.{hpp,cpp}`, `cosmos_dit.cpp` |
| 3b | WP-16b: C++-callable SM120 cuDNN-frontend SDPA backward, if faster than the ATen backends | new `attention_sm120_bwd.*` |
| 3c | WP-16c: native CUDA SageBwd (INT8 trainable attention) with accuracy gate | new `sage_bwd.cu`, `attention_plan.cpp` |
| 4 | Managed `aten::convolution_backward` on the CUDA key (cuDNN backward-data/filter plans) | `convolution_plan.cpp` |
| 9b | Make `prepare_sdxl_identity` public; clean-base `GenerateParams` preparation for `TrainJob` | `dispatcher.hpp/cpp` |
| 5 | Meta mirrors for every backward op | `meta_operator_plan.cpp` |
| 6 | Capturable fused optimizers (AdamW, schedule-free AdamW, Prodigy(+SF), Adafactor, CAME; ADOPT to evaluate), clip, EMA, loss scaler | new `train_optim.{hpp,cpp,cu}` |
| 6b | WP-21: fused LoRA epilogue + fused LoRA/GEGLU feed-forward + fused DoRA compose (forward and backward) | new `train_fused_lora.cu` |
| K | §4.12 kernels, in the order of §4.12.6: K-1 GroupNorm fwd/bwd; K-2/K-4/K-5 Anima region kernels; K-3 RMSNorm fixes + bwd; K-6 GEGLU/GELU bwd; K-7 fp8 quantise; K-8 adapter GEMM; K-9 fp8-weight GEMM; K-10 optimizer; K-11 loss/noise; K-12 attention backward plan mirror | `group_norm_nhwc.cu`, `fused_norm.cu`, `fp8_quant.cu`, `attention_kernel_plan.cu`, new `anima_fused.cu`, `train_adapter_gemm.cu`, `fp8w_gemm.cu`, `train_optim.cu`, `train_loss.cu`; call sites in `cosmos_dit.cpp`, `unet.cpp`, `no_init_layers.hpp` |
| 6c | Selective per-op checkpointing and checkpoint-input offload as plan alternatives | `train_autograd.cpp`, `train_resource_plan.cpp` |
| 7 | Training objectives (SDXL eps/v/zSNR, Anima flow) | new `train_objective.{hpp,cpp}` (reuses `DDPMSchedule`, `time_snr_shift`) |
| 8 | `TrainState` / `TrainCache` subkinds and tenancies, host masters, commit protocol | `model.hpp` (subkinds), new `train_state.{hpp,cpp}`, `model_cache.*` use |
| 9 | `TrainJob`, params, DAG, stages, plans | `job.hpp`, new `train_job.{hpp,cpp}`, `train_stages.cpp`, `train_resource_plan.cpp` |
| 10 | Capabilities, op gate, policy family, exclusivity, video, affinity | `config.cpp/hpp`, `gpu.cpp/hpp`, `scheduler.cpp/hpp`, `scheduler_driver.cpp`, `main.cpp`, `job.hpp` |
| 10b | Train drain (`reconcile_train_demand`, `train_demanded` gates) and immediate release at terminal (decision 10). The drain after an accepted claim is replaced by §9.3 | `scheduler_driver.cpp`, `gpu.cpp/hpp`, `train_job.cpp`, `train_state.cpp` |
| 11 | Protocol: claim kind, events, checkpoint frame, welcome. The dataset PUT and the trainer's own session are replaced by §9.3 and §9.4 | `http_server.cpp`, `dispatcher.hpp` |
| 12 | Writer, checkpoints, resume, cleanup (the last three as §9.4 and §9.5 now have them) | new `train_export.cpp`, `safetensors_writer` use |
| 15 | The redesign of §9, in the order of §9.13 | burrow and bot |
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
   - a bot restart re-attaches to a run that is still going, and a run whose
     burrow is gone for more than ten minutes resumes elsewhere from its last
     epoch (§9.5);
   - nothing but the user or a fault that cannot be retried ends a run
     (§9.5's list, each tested);
   - a burrow's housekeeping removes exactly the files it names.
6. **Getting and returning the card (decision 10):**
   - a training row is assigned only to a card the burrow has advertised as
     able to start it, in queue order, with no trial claim and no sleep
     (§9.3);
   - on a card with continuous generation traffic, the run starts once the
     image jobs already on the card finish, and no new ones are placed there
     after the assignment;
   - from taking the card to releasing it, the run's stage rows cover 100 %
     of the time (§9.7);
   - after the training job ends, the next generation stage claims the card
     without any eviction of training state, and no training bytes remain in
     the arena or the host pool.
7. **Performance:** samples/s at least equal to the reference trainer on the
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

  **Correction after reading the source (kernel design pass):** v2 runs only
  on sm_100 with ≥148 SMs, with a fixed compile-time shape list, so it cannot
  be copied for our cards. WP-15 uses our own K-1 (§4.12), built on v2's tiling
  ideas.
- **Kernel design pass (§4.12):**
  - megakernels (MPK, Hazy Research) are transformer-inference designs; their
    gain is launch/scheduling overhead, which a captured graph also removes;
  - cuDNN runtime fusion offers no input fusion for convolution;
  - fused residual + LayerNorm + modulate is an established DiT fusion
    (FastVideo Wan profile: 22.7% of DiT stream time in that chain; forward
    only there, so the backward is written here);
  - Liger has fused RMSNorm / RoPE / GEGLU backward forms to check ours
    against;
  - NVIDIA's guide permits cooperative launches in graphs when MPS is not in
    use (stated for conditional nodes and device graphs).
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
| NVIDIA/apex | `575968b` | `group_norm_v2` tiling and barrier ideas for K-1 (copy approved; not usable as-is, §4.12) |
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
- CUDA graphs and cooperative launches: https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html
- Fused residual + LayerNorm + modulate (Wan): https://github.com/hao-ai-lab/FastVideo/pull/1708
- Training-step graph capture pitfalls: https://github.com/tracel-ai/burn/issues/5779,
  https://github.com/pytorch/torchtitan/pull/4660

---

## 8. Implementation status (kept current; newest first)

Implementation began 2026-10-06 on the owner's instruction. This section is
the hand-off for the burrow's trainer: what exists, what has been proven by a
real run, what changed from §4 while implementing, and what remains. The bot
side (the trainer page, `FoxLoraTraining.cs`) was built from 2026-10-07 as a
side channel beside the queue; §9 replaces how it reaches the burrow.

### 8.1 Design changes made while implementing (these supersede §4 where they differ)

1. **`TrainJob` is a `GenerateJob`** (`train_job.hpp`). Its request is the
   clean base model, so host preparation, component identity, pipelines and the
   existing VAE/CLIP plan builders are used unchanged, and the frozen base is
   the same shared resident copy. This replaces the separate prep entry points
   of §4.4 (`prepare_sdxl_identity` stays private). Policy sites that test for
   `GenerateJob` check `JobKind::Train` first.
2. **The dataset manifest is read at claim time**, so `decompose` knows the
   buckets and the whole step schedule: there is one latent-cache stage per
   bucket geometry (each planned by the ordinary VAE-encode replay), and the
   claim does not need to carry a step count.
3. **Caches are host tensors, not a VRAM-resident component.** A step's rows
   are about 1 MiB (latents plus text); uploading them per step is negligible
   beside a step, and it leaves the VRAM for batch size. This removes the
   `TrainCache` component of §4.4.
4. **The trainable state is on the card only inside a segment.** The host
   master (three flat fp32 vectors) is the committed truth; a segment uploads
   it, steps, and writes it back. Its device bytes are ordinary stage working
   memory inside the segment's replayed plan. This removes the `TrainState`
   resident component and its eviction/unload machinery, and makes "nothing of
   training stays on the card" (decision 10) true by construction.
5. **All trainable tensors are slices of one flat fp32 vector**
   (`train_state.hpp`): one cast per step, per-slot views for the adapters, one
   concatenating backward, and an optimizer that is a fixed handful of launches
   whatever the adapter count.
6. **Custom operators get their backward through one wrapper**
   (`train::differentiable`, `train_autograd.hpp`) that works on CUDA and Meta
   alike, so a planning replay traces backward of operators whose forward is a
   custom kernel.
7. **Convolution input gradient reuses the managed transposed-convolution
   plan** (cuDNN backward-data is what a transposed convolution runs), on CUDA
   and Meta, by overriding `convolution_backward`. Filter gradient (LoCon 3×3)
   still needs a backward-filter plan.
8. **Exclusivity is a per-card training owner** (`Gpu::set_training_owner`,
   `SchedulerDriver::reconcile_train_demand`): the designated card starts
   nothing new for other jobs, finishes what it holds, admits only that
   training job's stages, and is released the moment the job is terminal.
9. **Sampling is done inside the training job**: glucose's LoRA directory is
   the production one, so a trained file must not be dropped there to test it.
   A request may carry `samples` (prompt, size, steps, cfg, seed); the job
   renders them before training (`sample_baseline`), every
   `sample_every_epochs`, and at the end, with the training adapters bound,
   into `<train root>/jobs/<job>/previews/`. Each preview is one denoise stage
   and one decode stage with their own replayed plans.
10. **The export stage round-trips its file through the production loader**
    (`verify_export`). The written file is read back from disk and merged by
    the production host bake (`baked_lora_row_delta`, which is
    `bake_host_row`) into a zero weight for every adapted layer; the result
    must equal the weight change the training forward applied, obtained by
    pushing an identity through the training adapter built from the same file
    tensors. An unrecognised layer or a different delta fails the job. DoRA is
    recognised but its deltas are not compared (they depend on the base
    weight).
11. **A segment has two plan alternatives**: every block's activations kept
    for backward, or blocks checkpointed (`train::checkpoint_block`, wrapped
    around each SDXL transformer/res block and each Anima block). The stage
    reads which one was committed from the plan representation
    (`:checkpoint=0/1`). Anima at 1024 needs 28-37 GiB of workspace without
    checkpointing and 2.3-3.1 GiB with it.
12. **A checkpointed block puts its adapter gradients straight into the
    step's flat gradient** (`GradientSink`, bound with the adapters). Returned
    to the engine instead, they are one small tensor per adapter tensor per
    block held until the step's graph finishes, and in the stage's block pool
    (which never splits a block) each pinned a slot sized for an activation:
    about 580 MiB per Anima block, 16 GiB over the model.
13. **A segment plan replays the steps in schedule order**
    (`replay_segment_schedule`) until the pool stops changing for every shape
    still to come. The stage's working memory is one best-fit pool for the
    whole stage, so its size depends on the order batch shapes arrive in; one
    replay per shape in set order was not the same pool. The plan cache key is
    the run-length-coded shape sequence.
14. **Anima reuses the generation planner** through
    `AnimaPipeline::component_plans`, which takes the body to replay; the
    text-encoder context is cached per caption variant by its own stage
    (`train_anima_cache_context`), so a step uploads a context row and never
    runs the LLM adapter.
15. **The arena's pool reuse index holds only cached blocks**
    (`PrivatePool::cached_by_size`). The old index held every block, and a
    step that keeps thousands live for backward walked them on every
    allocation (27% of the training thread).
16. **Protocol as built** (supersedes §4.8 where they differ):
    - `job_event` (`new_state: running`, `stage: TRAIN`) carries `step`,
      `total_steps`, `epoch`, `loss`, `loss_ema`, `lr`, `samples_per_s` and a
      `progress_pct` that is the share of optimizer steps taken. Published
      every 10 steps and at each segment's end (`TrainProgress`).
    - `train_preview` to the submitting session: `{job_id, tag, sample, name,
      step, width, height, bytes, content_type}` followed at once by the PNG
      as one binary frame (`TrainPreview`). This replaces the
      `train_checkpoint` frame and the per-epoch files in the LoRA directory.
    - (`GET /api/v1/datasets/<sha256>`, the dataset container's presence
      query, goes with the container: §9.4.)
    - `params.resume = {"job": "<id>"}` continues from that job's committed
      state; a claim with no such state is refused `no_resume_state`. (The
      id becomes the run's queue id: §9.3. The refusal stays as the burrow's
      answer to a resume it has no state for; the bot then resumes from the
      last epoch's LoRA, §9.5.)
    - Stage kinds `TRAIN_PREP` and `TRAIN` are new; **the bot's queue_stages
      ENUM needs both** (and the kinds for a run's disk work, §9.7). As of
      2026-10-09 neither database has them, and every timing record a
      training run sent was dropped by the bot, which did not know the job.
    - The result file is `<train root>/jobs/<job>/result.safetensors`; the
      request's `output_name` is kept as metadata only (`ss_output_name`), and
      the job id must be a plain name before it names a directory.
17. **Files and their release** (as built; the rules change with §9.4 and
    §9.5): a job writes only under `<train root>/jobs/<job>/` (previews,
    `state.safetensors`, `result.safetensors`). As built they and the dataset
    are removed when the result is acknowledged, when the client cancels, or
    when the job fails with `param_invalid` / `model_not_found`; a cancel
    the burrow issues itself (shutdown, a card going offline) and a
    retryable failure keep the state and the dataset for the claim that
    resumes; whatever is never released is removed after `[training]
    retention_hours` (72) by a sweep at startup and at each training claim.
    Under §9: the directory is named by the run's queue id; a paused run's
    LoRA is pushed before anything is removed; the pictures are held by hash
    apart from any one run; the state is kept for the ten minutes a run
    stays "hot" for its burrow and for a same-burrow resume.
18. **Committed state**: every segment commit replaces `state.safetensors`
    (the flat vectors, the optimizer's extra vectors and scalars, step and
    loss-scale state, the request digest and a layout digest) before the
    state is published in memory.
19. **Optimizers**: `adamw`, `adamw_schedulefree` and `prodigy` run on the
    flat vectors with their scalars on the device (`TrainState::aux`,
    `::scalars`), gated by the same finite flag, so a step still reads nothing
    back. Previews and the export read `inference_params` (schedule-free is
    evaluated at a different point than it trains at). CAME and Adafactor keep
    per-tensor factored statistics; without the K-10 kernel that is tens of
    thousands of launches a step, so they wait for it.
20. **Segment length**: the request's `segment_steps`, else
    `segment_target_seconds` over the step time last observed on this burrow
    for the same family, batch and resolution, else `[training]
    segment_steps`.
21. **Anima region kernels** (`anima_fused.{hpp,cu}`, §4.12 K-2, K-4, K-5).
    `layer_norm_mod` (LayerNorm + adaLN modulate), `residual_layer_norm_mod`
    (the gated residual ahead of it fused in; generation only -- a training
    step keeps the residual as a stock operator), `qk_norm_rope` (per-head
    RMSNorm, weight, RoPE, written as [B, H, L, Dh]). Each rounds where the
    operator chain rounds. Backward kernels for the first and third are
    recorded through `train::differentiable` in `cosmos_dit.cpp`.
    `[anima] fused_kernels` switches them; `fused_kernels_check = N` compares N
    live calls with the chains.
22. **SDXL training runs the same fused forwards generation runs**, with
    backward kernels: `geglu_fused_backward`, `group_norm_nhwc_backward` (tile
    mode; the forward now returns its per-group statistics and the backward
    recomputes the activation from them). `[training] kernel_check = N`
    compares N live backward calls with autograd over the operators.
23. **The low-rank adapter of a linear layer is one recorded operator**
    (`lora_linear_recorded`, `train_adapter.cpp`): `T = x A^T`, `Y = base + s T
    B^T`; backward `U = G B`, `dB = s G^T T`, `dA = s U^T x`, `dX = s U A`, with
    dA and dB added straight into the step's flat gradient. This is K-8's
    structure with stock GEMMs. It replaced four autograd nodes per layer and,
    more importantly, the two small gradients per layer the engine held until
    the end of the step. LoHa, LoKr and DoRA still go through autograd.
24. **A step is its inputs plus `train_step`.** A family supplies
    `make_inputs(step)` (uploads, noise, timesteps: eager) and
    `loss(inputs)`; `train_step` is forward, loss, backward, update, and reads
    everything that changes per step from device tensors (`DeviceState::hyper`
    holds the learning rate, 1/loss scale and bias corrections, written by
    `set_step_hyper`). The stage and its plan replay run the same function.
25. **Graph capture (WP-17) is built and off.** `[training] cuda_graph`
    adds plan alternatives in which each batch shape's `train_step` is
    captured once (first step of the shape warms the graph's pool, second is
    captured, the rest replay), with the graph's pool priced by its own replay
    and the plan's cost figures set to one submission per step. It ran: SDXL
    218-223 ms/step against 300-340 eager at the time, same losses. **It then
    took glucose down** (2026-10-06 22:21, about 20 s): the second captured
    Anima segment ended in `CUDA_ERROR_OUT_OF_MEMORY` from
    `cuModuleGetFunction`, `CUBLAS_STATUS_INTERNAL_ERROR`, exit 75. An
    instantiated graph takes driver memory outside the arena that no plan
    declares, and the graphs were rebuilt for every segment with the old ones
    retired lazily. Before it is turned on anywhere that serves other work:
    graphs kept for the job (one per shape, not per segment), their driver
    memory measured and declared as the plan's external bytes, and a bound on
    the number of shapes captured. Anima gains nothing from it (its step is
    bound by the card).
26. **Plan diagnostics.** `[training] pool_trace` logs the block-size
    histogram of a segment's pool from the plan's replay and from the stage
    (`[train-pool]`), the live blocks after the first forward on both sides,
    and probes through the cross-attention path (`[train-probe]`). Arena has
    read-only accessors for them.
27. **What the pool model can and cannot promise.** A stage's workspace is
    one best-fit pool that never splits a block. Which block a small tensor
    lands in depends on what happens to be free, so two runs that allocate
    the same tensors in a slightly different order end with different pools;
    a plan is exact only while the replay and the stage make the same choices.
    Two measures removed the differences found (long-lived small gradients:
    8.1.12, 8.1.23; the flash mirror's two small outputs). An experiment with
    exact-size reuse plus a fresh pool per batch shape gave smaller,
    order-independent plans (Anima unchecked 13.7 GiB against 19.4) but showed
    the library mirrors are not exact per size (a 64 MiB block per pool the
    replay does not have), and was backed out rather than change the
    production allocator further. It is the direction to take if overdrafts
    return: exact-size reuse for training pools, per-shape pools bounded by
    the largest, and per-size mirrors for the library calls.
28. **A training job leaves a card that can never hold it.** When none of a
    stage's plans fits the designated card's arena, placement records it on
    the card and the driver designates another training card.
29. **DoRA magnitudes** start as each layer's weight norm, written on the card
    by the first segment (the frozen weights are only there) and mirrored in
    that segment's plan. They started at zero before, which zeroed the layer.
30. **Every adapter form is one recorded operator** (`adapter_linear_recorded`,
    `adapter_conv_recorded`, `train_adapter.cpp`): LoRA, LoHa, LoKr, a full
    delta, each with or without DoRA, and LoCon. Each computes its own
    gradients and adds them to the step's flat gradient; none leaves tensors
    with the autograd engine. `tools/train_adapter_check` compares all of them
    with autograd over the plain expressions (14 cases, worst 6e-7 relative).
    This supersedes 8.1.23's "LoHa, LoKr and DoRA still go through autograd".
31. **DoRA's norm is formed from the factors.** `|W + s B A|^2 = |W|^2 +
    2 s rowsum(B * (W A^T)) + s^2 rowsum((B (A A^T)) * B)`: two `[out, r]`
    products per layer instead of a dense `[out, in]` fp32 sum. `|W|^2` per
    output feature is computed once per segment (`prepare_dora`,
    `DeviceState::base_norm_sq`). The magnitude gradient is a GEMM with a row
    of ones. DoRA went from 519 to 384-395 ms/step (Anima, 5090).
32. **LoCon.** SDXL target `conv` (with `conv_rank`, `conv_alpha`): the residual
    blocks' convolutions and shortcuts and the resamplers take a low-rank pair
    with the layer's own kernel. Forward is the managed convolution with the
    rank-r kernel and a GEMM over channels. The **filter gradient is one GEMM
    per kernel tap** (the input's strided window against `U^T`), so no
    backward-filter algorithm or plan is needed; this supersedes "LoCon needs
    the backward-filter plan" (8.1.7, §4.12 K-13). The input gradient is the
    managed transposed convolution. DoRA is not applied to convolution adapters.
33. **The stock reductions' hidden storage is planned.** The installed CUDA
    `sum`, `mean` and vector norm take staging buffers from the allocator
    whenever one output is reduced by more than one block (`gpu_reduce_kernel`'s
    global reduce): up to the input's element count in fp32. A Meta replay
    declared only the output. A training step cannot avoid the stock
    operators, because the autograd engine sums a broadcast operand's gradient
    back to its shape with them (`InputMetadata::reduce_grad`). Inside a
    step's replay (`StockReductionMirror`; since 12-21, 1eb676fd, in every planning trace) their Meta kernels now replay the
    same buffers through the `reduction_plan` machinery inference already uses
    for its own reductions; outside one they behave as before, so inference
    plans are unchanged. The result's shape and dtype come from the operators'
    own structured meta functions either way. **This was the batch-4 Anima
    shortfall**: 32 MiB at batch 1 was absorbed by free blocks, 128 MiB at
    batch 4 was not. Earlier "exact" batch-1 plans were exact by that margin.
34. **A training step uses the differentiable attention in every pass.** A
    checkpointed Anima block ran the quantised Sage attention in its first
    pass (nothing is recorded there) and the exact one in the recorded re-run:
    the gradient was taken at slightly different activations than the forward
    produced, and the two passes used different workspace.
    `StageThreadAutograd::active()` is what model code asks.
35. **Finding a plan shortfall**: `[training] pool_trace_mib` logs the call
    stack of every pool growth at least that large, on the planning replay
    (`[pool-growth] side=plan`) and in the stage (`side=stage`). The stage-side
    stack that has no plan-side twin names the unplanned allocation. It found
    33 and 34 in one run each. (It logs for every pooled planning trace in the
    process, generation plans included, and symbolising is slow: diagnostic
    only.)
36. **The optimizer update is a handful of kernels** (§4.12 K-10,
    `train_optimizer.{hpp,cu,cpp}`): one reduction over the gradient, one
    single-thread launch that derives the clip, the finite gate and the
    optimizer's scalars and records the step, and the update. Prodigy has a
    second reduction between two element launches; Adafactor adds four small
    launches over rows, columns and tensors, CAME eight. No allocation: the
    partial sums, derived values and per-row scratch live in `DeviceState`.
    `[training] optimizer_kernel = false` runs the operator form instead
    (also what the host tool and a plan replay with the switch off run), and
    `optimizer_check = N` compares N live fused updates with it.
37. **ADOPT, Adafactor and CAME** are implemented, both as kernels and as
    operators. Adafactor is the transformers form with `relative_step` and
    `scale_parameter` off and no first moment (how it is run for adapters);
    statistics are per row and column of each trained tensor's last two
    dimensions, as the references keep them. All seven optimizer
    configurations pass `train_optim_check | optim_reference.py` against
    float64 references written from the reference sources.
38. **The host no longer waits for each step.** The loss scale, its growth
    counter, the loss average and the taken/skipped counters are device words
    (`DeviceState::status`) the update itself maintains. The host reads them
    every tenth step and at the end of a segment. **Behaviour change**: a step
    whose gradient is not finite is skipped and the schedule moves on (what a
    gradient scaler does); it used to be retried at half the scale. On bf16 a
    skipped step still fails the job, at the next read.
39. **The step's two ends are kernels** (§4.12 K-11, `train_loss.{hpp,cu}`).
    `noise_inputs` writes the noised input (in the dtype the denoiser reads)
    and the fp32 target for epsilon, v or flow prediction in one launch.
    `weighted_mse` writes the gradient at the model's output, already times
    the loss scale, and the loss (two-stage sum in a fixed order). Backward
    starts at the prediction with that gradient: there is no loss graph. A
    family now supplies a `StepObjective` (parameterisation, input dtype,
    `predict`) instead of a loss function, and every family's step inputs
    begin with the same four (clean latents, noise, noise level, weight).
    `[training] kernel_check` compares them with the operator expressions.
    Noise offset stays in the wrapper that builds a step's inputs; multires
    noise is not a request option and is not built.
40. **A segment of several batch shapes starts with a prewarmed pool**
    (`segment_pool_prewarm`, `StageResourcePlan::workspace_prewarm`). Left to
    grow as steps arrive, the best-fit pool that never splits a block ends up
    holding a full set of blocks per shape whenever a smaller shape runs
    before a larger one: three Anima buckets of one resolution planned at
    32 GiB against 19 GiB for the largest alone, did not fit the 5090, and
    the segment fell back to checkpointing (430 against 318 ms/step). The plan
    now replays the shapes largest first in a pool of its own, records the
    blocks that pool grew, and both the replay and the stage allocate and
    release exactly those blocks before the first step. Measured after:
    Anima three buckets 19.2 GiB unchecked on every segment; SDXL three
    buckets 13.7 GiB (was 17.0); Anima batch 4 checkpointed 6.8 GiB (was
    10.1-11.6). This is the order-independence 8.1.27 asked for, without
    touching the allocator.
41. **The frozen fp8 base trains** (WP-14, option (b)):
    `LinearImpl::fp8_forward_recorded`. Inside a training step a promoted
    linear quantises its activation with a per-call scale computed on the
    device (never the calibration branch, whose running maximum and counter
    are shared module state), runs the same fp8 GEMM, and records
    `dX = (dY * r) W8 * s`: the e4m3 weight decoded to the compute dtype by
    one kernel (`fp8::decode_e4m3`, exact), a stock GEMM, and the weight scale
    applied in fp32 on the device (`fp8::scale_inplace`). SDXL's shared
    quantise for q/k/v is bypassed inside a step. DoRA on a promoted layer
    reads the dequantised weight. Verified on SDXL with `[sdxl] fp8 = true`:
    3,262 live backward checks against the fp32 weight, worst 1.25e-3 of the
    peak (fp16 rounding); resident base 3,205 MiB against 4,897; plans exact
    at batch 1 and 4; 313-344 ms/step, the same as the 16-bit base.
    Option (a) (a transposed fp8 copy and a quantised gradient) is not
    offered. Option (c), the owned GEMM that reads e4m3 directly (K-9),
    would save the transient 16-bit copy of one weight; not built.
42. **Three faults in the fp8 path found on the way, all in generation
    code** (fp8 is off on the fleet, so none was live):
    - `quantize_sdxl_host_tensor` called the stock full maximum in its
      planning replay, which has no Meta kernel: every fp8 SDXL load failed.
    - The same function divided by a host number, which the CPU and the Meta
      replay wrap in a different number of tensors: the replay sized the
      scratch 256 bytes short and the load failed its funded layout.
    - `calib_observable_` called the stock `where` on Meta: every plan that
      forwards a calibrating UNet failed.
    - **Anima fp8 is not plannable**: `AnimaPipeline::component_plans` marks
      every denoise plan incomplete when `[anima] fp8` is on (since a8cad493),
      and placement drops incomplete plans, so no Anima stage can be placed.
      Not changed here; the training path for a promoted Anima linear is the
      same code as SDXL's and will run once generation plans it.
43. **`Arena::drain_pool_caches_locked_` no longer walks a pool whose
    remaining blocks are all live.** A finished stage's pool stays registered
    while anything allocated in it is alive; fp8 calibration keeps one small
    tensor per promoted layer on its module. The drain runs on every pool
    free and walked those blocks each time: a training step frees about
    twenty thousand tensors, and fp8 training ran at 920-1,120 ms/step
    against 290. With the check it is 313-344.
44. **Request options added from §2**: regularisation images (manifest flag
    `regularisation`; each epoch uses as many of them as training images,
    balanced as the reference trainers do; their captions get no trigger;
    `regularisation.weight` is their loss weight, 0 leaves them out),
    multi-resolution noise (`noise.multires_iterations`, `multires_discount`,
    after the noise offset, as in the reference), and `max_steps` (the run is
    that many steps; `epochs` is then ignored). `train_client.py pack --reg`.
45. **`deterministic`** (`train::DeterministicScope`). Measured with
    `[training] step_digest`, which runs a step's forward and backward three
    times from one state and compares digests: the forward repeats bit for
    bit; the backward did not, in either family. The cause is the attention
    kernels' backward (flash and memory-efficient both accumulate with
    atomics). A deterministic request therefore takes the matrix-form
    attention, cuDNN's deterministic engines, and offers only the
    checkpointed plan (the matrix form keeps a [heads, tokens, tokens] fp32
    matrix per attention, and a retry must not land on another alternative).
    With that every step is `repeatable=true` on SDXL and Anima. Cost: the
    matrix-form attention is several times slower than flash.
    **What it does not give**: two separate jobs of one request do not
    produce the same file, because their caches differ. On one card, in one
    process, SDXL's latent and text caches came out as one of two byte
    patterns per bucket across runs and Anima's latents differed every run
    (contexts were identical). **Traced and fixed (2026-10-07):** the latent
    stage offered generation's whole ladder of VAE tile sizes and the
    scheduler took whichever suited the card at that moment (whole image,
    77, 64, 38 or 32 latent pixels in three runs of one request), and a
    tiled encode is a different latent. A latent cache stage now offers one
    plan, the least tiled one the card can hold (`least_tiled_plan`): the
    whole image on every card tested. Three runs of one Anima request then
    cache identical latents in all three buckets. The guarantee is the one §6
    asks for: a retry of a segment from the same committed state and the same
    host caches gives the same bytes.
46. **Logged for comparison**: every cache stage logs a digest of what it
    cached and every segment a digest of the state it commits.
47. **K-7**: `fp8::quantize_dynamic` is two launches (per-block maxima, then
    each quantising block finishes the maximum, derives the scale and
    quantises; block 0 writes the scale) instead of four. A maximum does not
    depend on order, so the bytes are unchanged. Also used by generation
    (LTX, Gemma, fp8 calibration).
48. **Text-encoder adapters** (SDXL, adapter target `te`). Every attention
    projection and MLP linear of both encoders gets an adapter of the
    requested type, under the keys the loader already reads
    (`lora_te1_text_model_encoder_layers_N_...`, `lora_te2_...`). CLIP-L's
    last layer gets none: SDXL reads the penultimate state, so that layer
    never runs. CLIP-G keeps q, k and v as one fused projection; they are
    three adapters, each found in the step's scope by a tag of the attention
    module (`CLIPGAttentionImpl::adapter_tags`).
    The captions are then **not cached**. There is no text-cache stage;
    every stage that conditions the UNet (segments, and previews including
    the baseline) keeps both encoders resident beside it and encodes token
    rows itself. A step's inputs carry the token ids of `batch x max_chunks`
    windows, a one-hot end-of-text mask and the size conditioning, instead
    of a context and a pooled embedding. CLIP-G picks its pooled row with
    that mask (`forward_masked`: multiply and sum) rather than argmax and a
    gather, so the selection is stock differentiable operators a replay can
    run. The plan adds the encoders' resident bytes from the text stage's own
    plan and replays Meta twins of both encoders in the step.
    Emphasis (2026-10-07): a caption's `(text:1.2)` weights are applied in
    the step after the encoders, as generation applies them (scale each
    token's state in fp32, restore the window's mean), with stock operators
    so the gradient passes through; previews likewise. The step carries the
    rows' weights as one more input, and a job none of whose texts carries a
    weight runs none of it. A weighted text-encoder job: 265-277 ms/step
    against 242-246 unweighted, plans exact, export round trip passes.
    Checkpointed UNet blocks now take the time embedding and the context as
    inputs of the recorded node, so their gradients reach the encoders; with
    nothing upstream needing one they cost nothing.
49. **Per-group learning rates**: `optimizer.te_lr` (SDXL text encoders) and
    `optimizer.llm_lr` (Anima LLM adapter), 0 meaning the request's `lr`. A
    slot carries its rate as a multiple of the step's (`TrainSlot::lr_scale`);
    when any differs from 1 the device state holds one fp32 value per element
    (`DeviceState::rate`) and every update multiplies its step by it -- the
    fused kernels and the operator form alike (`optimizer_check` agrees to
    rounding for all six optimizers). The decoupled weight decay scales with
    it, as a parameter group's does. Schedule-free's averaging weight is a
    ratio of rates and is unchanged. Prodigy: a group's rate is in its `d lr`,
    which enters its term of the numerator, what `s` gains (not under
    `safeguard_warmup`, where that is `d` alone) and its step.
50. **Anima LLM-adapter adapters** (adapter target `llm`): the linears of the
    DiT's six LLM-adapter blocks (attention projections and MLP), named
    `lora_unet_llm_adapter_blocks_N_...` as the reference trainer names them.
    The context is then not cached: there is no context stage, the text rows
    (Qwen3 hidden states, T5 ids and weights) stay on the host, and segments
    and previews run the adapter themselves, each caption at its own token
    counts. A step's inputs are the common four and three text tensors per
    sample.
    Planning: the adapter's attention geometry follows the caption's token
    counts, so the segment plan declares it for every caption's lengths (a
    forward of the adapter alone, in a pool of its own, run as a training
    step runs it -- generation may take another attention there). The step
    itself is replayed for two input sets per batch shape that bound every
    caption: the longest Qwen3 and T5 rows, and the longest Qwen3 row with
    the shortest T5 row (the context is padded to 512 tokens, so the
    shortest T5 row has the largest padding tensor). No captured-graph
    alternative is offered: a graph's inputs are fixed.
    Checkpointed DiT blocks take the context as an input of the recorded
    node, as above.
51. **Meta kernels for `logical_and.out` and `where.self`**, which this
    libtorch lacks and the engine's backward of `clamp` runs (the LLM
    adapter saturates its weighted output). They are registered for Meta
    process-wide: a planning replay that reached either used to throw.
52. **`ema`** (request, a decay in [0, 1); 0 = none): an exponential average
    of the weights an inference reads -- the parameters, or for schedule-free
    the point between its two sequences -- kept as one more fp32 vector in
    the state (committed, resumed) and updated after every taken step by one
    more launch of the fused update (`average_kernel`). The decay rises to
    the request's as `min(decay, (1 + t) / (10 + t))`, as diffusers'
    `EMAModel` warms up, so the start does not weigh for thousands of steps.
    Previews and the exported file use the average
    (`train::inference_params`). `train_optim_check` compares it with a
    float64 reference for AdamW and schedule-free.
53. **A request no card can hold is refused at once.** Placement marks a
    card that can never hold one of a training job's stages
    (`Gpu::note_training_misfit`) and the driver moves the job. When every
    card that may train the job is so marked, the driver now fails it with a
    capacity answer (`accept: no card of this burrow that may train this
    request can hold it`) instead of leaving it between stages until the
    stall watchdog (300 s). The driver also reconciles again in the same pass
    when placement marks a card, and treats a card whose training job has
    just ended as free in that pass; both used to wait for the 5 s heartbeat.
54. **The Anima preview decode plan includes the image packing.** That
    stage decodes and packs in one stage (generation packs in a stage of its
    own) but its plan replayed only the decode. With the smallest VAE tiles
    the decode leaves no free block of the image's size, and the packed copy
    was 4.7 MiB over plan (seen on the 5080 when the card was tight).
55. **`[training] step_digest` checks checkpointing.** When the committed
    plan keeps the whole graph, the step's gradient is also computed with
    every block checkpointed and compared with the whole-graph gradient, per
    adapter group (denoiser, text encoders, LLM adapter), beside the
    difference between two whole-graph passes. Measured: SDXL with text
    encoders 3e-4 (denoiser) and 7e-4..1.9e-3 (text encoders) of the group's
    largest gradient, against 3e-4 and 7e-4..1.5e-3 between two whole
    passes; Anima with the LLM adapter 1.0e-2..1.6e-2 in both groups against
    0.8e-2..1.6e-2. Checkpointing gives the whole-graph gradient to within
    the card's own run-to-run difference (the attention backward's atomics),
    including the gradient that reaches the encoders and the LLM adapter
    through checkpointed blocks.
56. **Prodigy schedule-free** (`optimizer.name = "prodigy_schedulefree"`),
    after LoganBooker/prodigy-plus-schedule-free (`338cf40`),
    `step_param_schedulefree` with that optimizer's defaults: betas (0.9,
    0.99), beta3 = sqrt(beta2), the per-tensor StableAdamW scale
    `1 / sqrt(max(1, rms(update)))`, the d limiter (d grows by at most
    2^(1/4) a step), weight decay multiplied by the step, and the step-size
    statistics taken at every 11th element of each tensor. Requests default
    to no weight decay and no gradient clipping, as the reference advises.
    Differences from the reference, each deliberate:
    - the second moment is kept whole (`factored=False`, a configuration the
      reference supports); its factorisation saves memory on full models and
      an adapter's state is small;
    - s and p0 are fp32 (the reference keeps them in bf16);
    - one d for all tensors (the reference's `split_groups=False`); a group
      trained at another rate (`te_lr`, `llm_lr`) has that rate in its `d lr`.
    State: `m` is z, `v` the second moment scaled by d^2, aux {s, p0},
    scalars {d, numerator, weight sum}. Fused: the common gradient reduction
    and finalize, then moments, statistics (block-reduced), one block per
    tensor for its scale, a second finalize for the next d, and the update
    (`prodigy_sf_*` kernels). Evaluated like schedule-free AdamW
    (`inference_params`). `train_optim_check` compares the operator form with
    a float64 reference: 1.2e-3 after 300 steps, which is the amplification
    of fp32 rounding by the step-size adaptation (the same reference run in
    fp32 arithmetic differs from fp64 by 1.0e-3).
57. **Graph capture (WP-17) reworked; still opt-in** (`[training]
    cuda_graph`, default off). This supersedes 8.1.25. What changed:
    - **A graph lives for one segment and is destroyed on the stage's thread
      before the stage returns** (`CudaGraphSession::retire_now`). Graphs left
      to deferred retirement were still alive when the next segment built its
      own; that was the 2026-10-06 outage.
    - **Thread-local capture.** LibTorch captures in CUDA's global mode,
      which holds every thread of the process to what a capture permits. A
      stream synchronize on the other card's lane while a step was being
      captured failed with `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`, poisoned
      that card and the burrow exited 75 (glucose, 2026-10-07 05:05, about
      15 s). The session now captures in thread-local mode
      (`cuda_graph_session.cpp`; LTX's capture uses the same session). 128
      graphs captured under production traffic afterwards with no driver
      error.
    - **Driver memory is claimed.** An instantiated graph holds driver memory
      outside the arena: 46-54 MiB for an SDXL step of 18,400-21,200 nodes,
      0-30 MiB for an Anima step of 11,900-12,800 (the driver reuses what
      earlier graphs of the process freed, so only the first of a kind
      measures in full). The plan declares it as external bytes -- the figure
      measured in this process for the same request, alternative and shape,
      and `cuda_graph_unmeasured_mib` (128) until there is one -- and the
      stage claims it (`Arena::claim_external`) before it captures, so the
      arena hands that much back to the driver. A graph that measures larger
      than could be funded is destroyed at once and its shape runs eagerly.
    - **A bound on shapes**: the `cuda_graph_shapes` (3) shapes with the most
      steps in the segment, and only shapes with at least three steps there.
    - **A lifetime per card**: destroying a graph does not return all of its
      driver memory. The driver's free memory beyond the arena's account fell
      by 0.55 MiB per graph, linearly, over 128 graphs built and destroyed
      (96 -> 26 MiB), and by nothing over the same segments run without
      graphs; 512 raw streams and 512 graphs of 2,000 memset nodes left
      nothing, graphs of kernel nodes did. A card therefore builds at most
      `cuda_graph_lifetime` (256) graphs between burrow restarts and is
      offered no graph alternative after that.
    - **The graph's fixed inputs live in its own pool.** In the stage's
      workspace they held blocks for the rest of the segment that later eager
      steps of other shapes did not find free: 126 MiB over plan on the 5080
      with one shape of three captured.
    What it costs and gives (measured, 1024, three buckets, batch 1): each
    graph has a pool of its own beside the eager workspace, so the whole-graph
    alternative with graphs is 31 GiB for SDXL and fits no card here; the
    checkpointed one is 11-16 GiB. RTX 5090, SDXL: **203 ms/step
    checkpointed with graphs**, 343 checkpointed without, 285 whole without.
    Anima: 424 against 417 and 303 (bound by the card; the scheduler keeps
    the whole-graph eager plan). RTX 5080 with one shape of three captured:
    SDXL 348-364 against 392, Anima 783-787 against 782.
    **Not done:** one pool shared by all of a segment's graphs and its eager
    steps (the whole-graph alternative would then cost what the eager plan
    costs and should run SDXL well under 200 ms/step), and graphs that
    outlive a segment (which needs the device state and that pool to be a
    resident tenant of the job, and would spend the lifetime budget per job
    instead of per segment).
    `[training] plan_only` (diagnostic) offers one alternative only, to
    measure it. Every segment's log line carries the driver's free memory
    and the arena's headroom.
    Two outages happened while doing this (8.1.59).
58. **Host memory of a training attempt is funded through the model pool.**
    Preparation reserves the attempt's working set in the pool the base
    model's host masters live in (`ModelPool::reserve_host`, grown with
    `top_up`) before it allocates: every image's pixels in bucket geometry,
    then the latents (both orientations with flip), the text rows (SDXL: one
    context and pooled row per caption variant at `max_chunks` windows, and
    each preview prompt pair; Anima: each distinct prompt's Qwen3 states, T5
    ids and weights, and its context; nothing where the encoders or the LLM
    adapter run in the step), and the state twice (a commit builds the new
    master while the old one is published). All from shapes. The pool makes
    room by dropping idle masters or answers that it cannot, which reaches the
    bot as a capacity refusal. The reservation is held by the run and given
    back, with the caches themselves, when the attempt's files are released
    (result acknowledged, cancelled, or failed beyond resuming).
59. **Outages caused by this work on 2026-10-07, both mine.** 04:27:53: a
    temporary probe at the end of a segment created raw CUDA streams, ran
    operators on them and destroyed them; the arena later recorded an event
    on a destroyed stream and the burrow died (SIGSEGV), back at 04:30:17.
    05:05:50: the global-mode capture conflict of 8.1.57, exit 75, back at
    05:06:05.
60. **The plain low-rank adapter is eight launches instead of thirteen**
    (K-8, with the library's GEMMs). A profile of the SDXL step's thread
    showed it fully occupied and no single cost: launches, the libraries'
    per-call setup and the framework's per-operator work, spread over about
    14,000 small operations of which the 722 adapters were two thirds.
    - Forward: `T = x A^T`, then one GEMM that accumulates `s T B^T` into the
      base layer's output in place (`addmm_` with the library's alpha; that
      output is read by nothing else). The delta, its scale and the sum were
      four launches. The same two GEMMs serve the unrecorded forward
      (previews, a checkpointed block's first pass).
    - Backward: `s U = s G B` as one GEMM (alpha again), so `dA = (sU)^T x`
      and `dX = (sU) A` need no scaling pass; and each factor's gradient goes
      into the flat fp32 gradient with one kernel that widens, scales and
      adds (`train::accumulate_gradient`) instead of a cast into a temporary
      and an add. Nine launches became six.
    One part of CLIP-G's fused projection is a strided view and keeps the
    out-of-place form; DoRA and the dense forms keep theirs, with the new
    gradient write. `train_adapter_check`: all 14 cases still agree with
    autograd (2.5e-7 for the low-rank case).
    Measured on the 5090, same jobs before and after: SDXL LoRA whole graph
    **285 -> 204 ms/step**, with text encoders 384-400 -> 316-335, LoCon
    290-370 -> 250-298, Anima 303 -> 291. The eager SDXL step is now as fast
    as the checkpointed step replayed from a graph.
    Then two more launches and one engine node per adapter:
    - the frozen dense layer is part of the adapter's operator
      (`adapted_linear_recorded`, taken in `LinearImpl::forward` when
      `adapter_owns_base` holds): `dX = G W` and `(s U) A` accumulated into it
      by the library, where the frozen layer was a node of its own and the
      engine added the two input gradients;
    - both factors' gradients go into the flat gradient in one launch
      (`accumulate_gradients`).
    An adapted linear layer is now three launches forward and six backward.
    SDXL LoRA whole graph **204 -> 186 ms/step**, with text encoders 281-312,
    LoCon 228-263, Anima 285. `train_adapter_check` has the combined form as
    a case of its own (2.3e-7).
61. **Graph capture is on by default; a segment's graphs share one pool**
    (2026-10-07; supersedes the storage and "not done" parts of 8.1.57).
    - **One capture session per segment**: one stream and one pool that holds
      the trained state, every step's inputs, the steps that run operator by
      operator and every graph (`CudaGraphSession::run_in_pool`, and further
      captures into the same pool on the same stream). A graph's temporaries
      are blocks the next step of any kind reuses; the graphs replay one at a
      time and none relies on a tensor another's replay could write (the state
      is live throughout, and each graph's fixed inputs are refilled before
      every replay). The alternative therefore costs what the uncaptured one
      costs plus the fixed inputs: SDXL whole-graph with graphs is **13.1
      GiB** at 1024 in three buckets (it was 31 GiB and fit no card). The
      plan declares the replayed pool as graph storage and no workspace.
    - **The arena cannot grow a pool while a capture is in progress** (it
      maps no memory then). Anima's first capture needed a block and failed.
      A shape's steps now run in full until one leaves the pool's block count
      unchanged (`pool_block_count`), and the next is captured; a shape's
      fixed inputs are made before its first step, in the plan's replay too.
    - **A capture that fails** closes the session and with it the pool the
      state lives in: the stage fails and is retried from the committed
      state, and that request is offered no graph again in this process.
    - **Segments are long and commit as they go.** Every segment builds its
      graphs anew and each destroyed graph leaves driver memory behind
      (8.1.57), so short segments were the wrong shape: the 5080 run of
      8.3 was 39 segments. A segment now ends where a preview is due and at
      the last step, and the steps between are cut into equal pieces of at
      most `segment_steps` (default 200 before a step time is known,
      `segment_target_seconds` 300 after). Inside a segment the state is
      committed to the host master and to disk every `[training]
      commit_seconds` (60), and a retry or a resumed job starts at the
      committed step inside the segment. Verified by restarting the burrow in
      the middle of a 240-step segment after three commits: the resumed job
      ran 165..240, then the two remaining segments, and exported.
    - Measured, RTX 5090, 1024 in three buckets, batch 1, rank 16: SDXL
      **115-117 ms/step** over a 353-step segment (10,200-11,100 nodes per
      graph, 26-28 MiB of driver memory each) against 157-250 without graphs;
      the loss follows the uncaptured run of the same request to four digits
      (0.09090 and 0.09091 against 0.09093 after 400 steps). Anima 294
      against 284-300: bound by the card, as before. Seven other jobs (text
      encoders, DoRA, LoCon, LLM adapter, batch 4, Prodigy schedule-free,
      EMA) with every alternative offered: no overdraft, every export round
      trip passes.
    - Still true: a graph lives for one segment; a card builds at most
      `cuda_graph_lifetime` graphs between restarts and runs without them
      after that; graphs kept for a whole job (the pool as a tenant of the
      card between stages) are not built.
    - **A third outage while testing this, also mine**: 08:09:57-08:16:58
      (7 minutes). My test script wrote `plan_only = graph` into the local
      INI, which the daemon refuses, and then waited for a health answer
      while systemd restarted a process that could not start. The script now
      checks the value before writing it and stops at once when the daemon
      is not running after a restart.
62. **K-1, K-3 and K-13** (2026-10-07). All three change kernels inference
    shares, so each keeps inference's bits, and that is checked on the card
    by `[training] kernel_selftest` (run before the first segment after a
    start; one `[train-kernel-selftest]` line per case).
    - **K-1 GroupNorm.** The forward's and the backward's three phases
      (per-tile sums, the tiles of a group combined, the elementwise pass) are
      device functions, launched three ways: three launches (as before); one
      launch with one block per (sample, group), separated by a block barrier,
      when a group is a single tile; one cooperative launch whose blocks meet
      at a grid barrier, for any geometry the card holds co-resident. The
      arithmetic and the order of every sum are the same, so the bits are:
      28 cases (two dtypes, five geometries, with and without SiLU; output,
      statistics and input gradient) compare equal.
      What it gives: a call that names no form takes the block form where it
      applies, which is groups of at most 4,096 elements; SDXL's smallest
      group at 1024 is 40,960, so SDXL takes the three launches as before.
      The cooperative form is taken by recorded group norms under `[training]
      group_norm_cooperative`. It captures and replays inside a step graph
      (156 fewer nodes per graph) and measures no different on the RTX 5090:
      eager 160-182 ms/step against 157-204, captured 121.5-122.9 against
      122-125. It stays off, and it is never taken by inference, where a card
      runs several lanes and a cooperative grid has to be co-resident.
      Not done because it cannot keep the bits: vector loads in tile mode
      (they change which thread sums which element, and with that the order
      of the fp32 sums). The norm-adapter variant with weight and bias
      gradients has no caller: no adapter type here targets a norm.
    - **K-3 RMSNorm and SwiGLU** (`fused_norm.cu`; H3 and LTX call these).
      The weight, and the modulate's scale and shift, are read in the dtype
      they are stored in: converting them to fp32 was an allocation and a
      launch per operand on every call. Rows of at most 256 elements take one
      warp per row, eight rows per block, with the sum taken in the wide
      kernel's order (a q/k norm has 64- or 128-wide rows and millions of
      them, each of which had a 256-thread block): 189 geometries compare
      equal, bit for bit, with the wide form. `rms_norm_backward` (plain and
      modulated), SwiGLU's fp32 case and its backward, and recorded forms of
      all three: forwards agree with the operator chains and backwards with
      autograd over them to 1.7e-7 in fp32. No family that trains today runs
      them.
    - **K-13**: the SDXL UNet's nearest upsample is recorded with its own
      backward, one launch on the channels-last gradient the convolution
      hands back (`nearest_upsample_backward`); a ratio that is not a whole
      number keeps the stock operator. It agrees exactly with autograd in
      live steps (`kernel_check`: eight calls, difference 0). The other two
      points of K-13 were already so: frozen convolutions take backward-data
      only (8.1.32), and the plan prices the algorithm the managed
      convolution chose.
63. **A generation fault found by the testset on the way, fixed** (not a
    training change). Three of 556 canonical testset jobs failed on
    2026-10-07 with "stage allocation exceeds its committed resource plan ...
    cannot fund the overdraft after reclaim" on a cold VAE or UNet load of a
    few MiB (09:19:26, 09:40:20, 09:40:21); the same signature is in the log
    on earlier days for H3 loads. Every one follows "1 tenant(s) evicted, 0
    MiB settled": the allocator evicted a tenant for the allocation, retried
    before the evicted storage had come back (it waits behind stream events
    and the slot's vacate fence), and only asks of 256 MiB or more had a
    waiting rung. An ask of any size that a tenant was just evicted for now
    takes the bounded settle and then polls for up to 2 s
    (`cuda_allocator.cpp`, `[evict-rescue]`). The next testset run passed
    278 of 278 with no eviction in it, so the new rung itself has not been
    seen to fire yet.
64. **K-12, the efficient-attention backward is mirrored exactly**
    (`attention_kernel_plan.cu`, `efficient_attention_backward_storage`):
    the installed dispatcher's backward candidates in its order (eleven for
    fp16 and bf16, six for fp32, the extra 128x64 k96 kernel on sm_86 and
    sm_89), its compatibility tests and its key-splitting heuristic, with the
    workspace taken from the selected kernel's own parameter block. The Meta
    replay then allocates what the operator allocates, in its order: the
    output gradient made dense, the three gradients, the output/gradient dot
    product (the kernel's own on these cards for 16-bit dtypes, stock
    operators before the launch for fp32) and the accumulation workspace. It
    allocated the three gradients only. Text-encoder jobs, which take this
    backend for CLIP's masked attention: no overdraft, as before.
65. **Selective checkpointing (WP-6c).** The checkpointing scope is a period:
    no block, every fourth, every second, three of every four, every block
    (`train::CheckpointingScope`, the denoisers number their blocks in forward
    order). Each is a plan alternative, with and without graphs; the plan
    tag is `checkpoint=0|4|2|-4|1`. Measured without graphs, 1024 in three
    buckets, batch 1, rank 16:

    | | RTX 5090 plan, ms/step | |
    |---|---|---|
    | | SDXL | Anima |
    | none | 12.8 GiB, 157-204 | 17.8 GiB, 284-300 |
    | every 4th | 11.8 GiB, 175-186 | 16.1 GiB, 314 |
    | every 2nd | 10.8 GiB, 185-188 | 14.4 GiB, 341 |
    | 3 of 4 | - | 11.0 GiB (5080: 681-699) |
    | every | 7.8 GiB, 214 | 6.1 GiB, 395 (5080: 732-738) |

    The saving is not linear in the number of blocks (the pool keeps whole
    blocks and is prewarmed for three shapes). What it gives today: Anima on
    the RTX 5080 takes three-of-four on its own, 681-699 ms/step against
    732-738 with every block checkpointed (the every-second plan is 14.4 GiB
    and is not admissible on that card beside what it must keep). SDXL on a
    12 GiB card would take every-second (10.8 GiB) instead of every block.
    Not built: per-operation selective checkpointing inside a block, and
    offloading checkpoint inputs to the host (a block's input is one token or
    feature tensor; with every block checkpointed the inputs come to a few
    hundred MiB, which no card here is short of).
66. **A captured step no longer fails the other card's allocations.** While
    a capture is in progress the arena maps no memory on any card (the
    process-wide gate of `VmmSpace`), and an allocation that needed new
    granules was refused `capture_gated`, walked the eviction ladder for
    bytes the card already had, and was retried at once into the same gate:
    on 2026-10-07 10:55:22 a production tag stage on the just-restarted 5090
    was refused six times in 10 ms with 29 GiB free while a step was being
    captured on the 5080, and its job was reassigned. Such an allocation now
    waits for the other thread's capture to end (at most 2 s, four rounds)
    and asks again, before any eviction (`wait_out_capture`). A capture this
    thread is making itself is not waited for.

67. **A streaming ring waits for memory that is on its way back** (467ea19c,
    generation code). `ensure_ring` failed "committed streaming ring could
    not be materialized" when the bytes it was promised were still pending
    release, behind a slot fence or behind the capture gate (1 of 278 in the
    testset on 7c1a5a43; 22 times in the log before training existed). It
    now waits up to 2 s while any of the three holds and asks again
    (`[ring-rescue]`).

68. **K-8, measured.** A captured SDXL step on the 5090 costs about 3.5 µs
    per graph node: 95 ms with 22 adapters, 110.6 with 560, 120 with 722,
    nine nodes per low-rank adapter.
    - The two gradient products are now written straight into the flat fp32
      gradient by `cublasGemmEx` from the 16-bit operands
      (`accumulate_product`): 11,094 nodes became 10,376, 119-121 ms/step.
    - The owned tensor-core kernel (`lowrank_chain_kernel`, `mma.m16n8k16`,
      down-projection, up-projection and scale in one launch, forward and
      backward) is correct against the library to the self-test's tolerance
      and slower in the step: 465 ms against 120. One warp per sixteen rows
      is latency-bound at rank 8-32 where the library's GEMM is not. It
      stays in the build behind `[training] adapter_kernel = false` and the
      self-test keeps checking it.
    - K-9 (fp8-weight GEMM) is not built: with the base decoded per layer
      (8.1.41) it would save the one decoded weight alive at a time, at most
      26 MiB of transient.

69. **Micro-batches (WP-11's last rung).** Below every block checkpointed, a
    step of more than one sample is offered in micro-batches of half the
    batch, a quarter, down to one: each through the denoiser on its own, its
    loss scaled by its share of the batch, the gradients adding up in the
    flat gradient before the one optimizer step (`MicroBatchScope`, plan tag
    `:micro=N`, `StepObjective::slice` for inputs that are not one row per
    sample). The same step, less memory, more launches.
    - Batch 4, RTX 5090, eager, every block checkpointed (whole / micro 2 /
      micro 1): SDXL 11.3 / 8.6 / 7.4 GiB at 566-599 / 597-630 / 899-934
      ms/step; SDXL with the text encoders 15.2 / 11.5 / 9.8 GiB; Anima 9.9
      / 7.1 / 5.8 GiB at 1,225-1,294 / 1,219-1,284 / 1,308-1,372; Anima with
      the LLM adapter 10.0 / 7.3 / 6.0 GiB. Final losses agree to four
      digits (0.13288 / 0.13288 / 0.13288; 0.09101 / 0.09102 / 0.09100).
    - RTX 5080, normal selection: all four batch-4 jobs train (1,148-1,163,
      1,722, 2,452-2,570 and 2,425 ms/step). The text-encoder one was
      refused there before (8.1.53).
    - The segment pool is prewarmed by largest micro-batch, not largest
      batch: ordered by batch, a batch of four in a smaller bucket came
      before a batch of two in a larger one, whose micro-batch is the larger,
      and the pool grew both sets (6.3 GiB against 3.1).

70. **The remaining request options (§4.8, §7.1).**
    - `noise.timestep` for Anima: `flux_shift`, `logit_normal`
      (`logit_mean`, `logit_std`), `mode` (`mode_scale`), as the reference
      draws them; the two density samplers take one of the thousand shifted
      training levels (`noise.shift`, 3 here, 1 in the reference). An image's
      `timestep_offset` in the dataset manifest moves its draw.
    - `noise.weighting` for Anima: `sigma_sqrt`, `cosmap`.
    - SDXL: `noise.debiased`, `noise.v_pred_like_loss`,
      `noise.scale_v_pred_loss`, in the reference's order after min-SNR, with
      its SNR cap of 1000. All of them are per-sample factors of the weight
      input, so no kernel changed.
    - `optimizer.restarts` (cosine), `bucket.step`, `caption.mode` (`tags`,
      `natural`, `both`; an image's `natural` captions in the manifest are
      never split or shuffled), `precision.allow_fp8_base` (a burrow whose
      SDXL base is fp8 refuses a request that says no).
    - Run on the 5090 (2 epochs of 8 images, batch 2): learning rates at the
      restarts as computed by hand, bucket widths on the requested step,
      losses finite, no overdraft; four invalid requests refused at claim.
    - Adaptive timestep sampling (the "new candidate") is not built.

71. **Fourth outage of mine, and its cause fixed.** 2026-10-07
    12:26-12:36: `plan_only = micro2` was left set while batch-2 jobs ran. No
    alternative of theirs has that name, the segment was offered no plan,
    was never placed, and held the 5090 for the 300 s stall deadline, twice;
    production tag stages (denied on the 5080) waited up to 266 s. A
    `plan_only` that names no alternative of a request now offers all of
    them and logs it.

72. **K-12 SageBwd and WP-16b are not built, on a measurement.** The
    self-test now times attention at the largest geometries of a 1024 step
    (RTX 5090, bf16, mean of eight launches):

    | Geometry | Flash forward / backward | Efficient forward / backward |
    |---|---|---|
    | Anima self, 16 heads, 4096 x 4096, width 128 | 0.83 / 1.77 ms | 1.70 / 7.93 ms |
    | Anima cross, 4096 x 512 | 0.12 / 0.33 ms | 0.24 / 1.12 ms |
    | SDXL self 64x64, 10 heads, width 64 | 0.20 / 0.52 ms | 0.46 / 1.41 ms |
    | SDXL self 32x32, 20 heads | 0.03 / 0.08 ms | 0.08 / 0.20 ms |

    Anima's 28 blocks spend about 85 ms of a 287 ms step in Flash attention,
    forward and backward. The paper's 1.67x, reached in full, would save 34
    ms, 12% of the step; it is measured against the same Flash kernels on an
    RTX 4090, and the one owned tensor-core kernel written here (8.1.68)
    came out four times slower than the library it replaced. SDXL's
    attention is a few milliseconds of a 120 ms step. Flash is the backend
    training takes; Efficient is 2-4.5x slower at these geometries.

73. **A deadlock inside the NVIDIA libraries stopped glucose for 20
    minutes** (2026-10-07 12:47:40-13:07:21, 62 s after a restart, no
    training running). One lane spun in `cublasLtMatmulAlgoGetHeuristic` ->
    `cuOccupancyMaxActiveBlocksPerMultiprocessor` (an H3 `linear` on the
    5090) while a plan replay on the 5080 waited for the context's write
    lock in `cublasLtCreate`, called by cuDNN's engine heuristics
    (`prepare_convolution`); every other lane then waited for the read
    lock. No foxburrow lock is in the stacks
    (`/home/makefoxbot/dev/tmp/hang_2026-10-07_1300_bt80.txt`). SIGTERM did
    not end the process. Not fixed: one occurrence, and the cause is inside
    the libraries. It is a risk of every restart, of which this work made
    many.

74. **K-5 in a training step** (30be9408). Until now only generation fused
    the residual into the next norm; a training step kept the residual as
    its own operator.
    - `train::residual_norm_recorded`: `x' = x + gate·update` and the norm of
      `x'` as one launch, and one launch backward that adds the gradient
      `x'` receives from its other reader and writes both operands'
      gradients. The kernels are `anima_fused`'s, with an affine form for a
      LayerNorm's own weight and bias (fp32 throughout, one store, as the
      stock operator) and a shared row for `[D]` operands.
    - **SDXL** takes it in every transformer block: 280 graph nodes fewer
      (10,376 → 10,096 at 1024x1024), 126.4 against 127.5-128.0 ms/step
      captured and 157.6 against 160.3-160.9 uncaptured, RTX 5090, runs
      alternated. `[training] fused_residual`.
    - **Anima** does not. The one-node form measured 302-309 ms/step against
      291-297 in four alternating runs, with 280 nodes fewer and kernels
      that time faster by themselves (0.022 / 0.023 ms against 0.030 / 0.039
      at 4096x2048). The same held with the forward, then the backward, then
      both launched as the separate kernels inside the one node, and without
      the gate's gradient; the old code under the same flag measured 291-297
      again. So it is not the kernels. What it is was not found.
    - The self-test checks both forms in three dtypes, both outputs and
      every gradient, against the operator chain, and times them.
    - Found on the way: a reference cycle (the node held the output that
      points at it). The plan showed it at once: 586 GiB for a checkpointed
      Anima segment.

75. **A checkpointed block's first pass attaches no nodes of ours.** The
    pass runs below the autograd keys, so stock operators record nothing,
    but every operator recorded through `train::differentiable` still
    attached its node and kept what it saved alive through the chain of such
    nodes until the block's output took the checkpoint's node. A stock
    residual used to cut that chain at every sub-block; with the fused
    residual the chain spanned the block and the every-block plan of Anima
    at batch 2 went from 3.0 to 5.5 GiB. The first pass now records nothing
    at all (`unrecorded_pass`); the plan is 3.0 GiB again.

76. **Plan selection no longer tries each slower alternative in turn.** An
    alternative that has not run is priced from its arithmetic, far below a
    launch-bound step's real cost, so beside a measured one it looked
    cheaper: after a captured first segment at 127 ms/step, SDXL's second
    ran uncaptured at 160, and the checkpointed ones were next in line
    (one job took every-second with graphs for 300 steps at 138).
    - Every alternative of a segment names each faster one of its kind
      (captured, uncaptured) as a compute floor
      (`StageResourcePlan::compute_floors`): priced no faster than any of
      them measured, at its own work. The first captured and the first
      uncaptured stay free of each other, so which is faster on a card is
      found by one segment of each: on the 5090 SDXL then stays captured
      (124-127 against 152-160) and Anima uncaptured (292 against 299).
    - A captured plan counts one invocation a step. As the first stage a
      card completed after a restart it set the card's per-operator price to
      125 ms, and every plan there (generation's too, and LTX's captured
      plan does the same) was priced by it until an ordinary stage
      finished. Captured plans no longer set that price.

77. **A trained LoRA is usable at once, as a private LoRA** (owner,
    2026-10-07). Every burrow creates `<loras>/private` at startup. The
    export stage copies its result there as `<sha256>.safetensors`
    (`install_private_lora`; under a `.partial` name until whole, so the
    registry never hashes half a file), and the result still goes back to
    whoever claimed the job.
    - Nothing new resolves it: the registry walks the LoRA directory
      recursively, so the file is hashed like any other and
      `<lora:sha256=HEX:w>` finds it (`validate_models_ready`). There is no
      owner check; whoever has the hash may use it, which is how one is
      shared.
    - What is new is that it is listed nowhere. The name listings
      (`lora_names`, `list_loras_of_arch`, `list_lora_identities_of_arch`,
      the `loras` model group, an `inventory_delta`'s `added`) leave out
      every file under `<lora dir>/private`, since those are what a bot
      catalogues and shows.
    - A bot routes by the hashes instead: `inventory_done` and every
      `inventory_delta` carry the whole set as `private_loras`, and the
      feature is advertised as `lora_private`. A bot that predates it
      ignores the field and never learns of the files.
    - It lives only on the burrow that trained it. Nothing copies it to
      the others.
    - `DELETE /api/v1/loras/private/<sha256>` removes it (private LoRAs
      only, by full hash) FROM THE BURROW. The bot called it when a job was
      deleted or trained again, and deleted its own copy too; since
      2026-10-09 the bot never deletes its own copy (§9.4), and the
      burrow's is housekeeping.
    - The listings and REST routes that name files (`/loras`, its detail
      and `/file`, `?include_unhashed`, registry stats) leave private LoRAs
      out; the `loras` gate group covers them.

78. **Tag dropout** (`caption.tag_dropout`, 0 to 0.9, default 0). Measured
    on a 20-image character set captioned by the tagger (about 20 tags an
    image after the shared ones were removed): the LoRA drew the character
    exactly for "trigger, solo, sitting, park bench, outside, ..." and not
    at all for "trigger, sitting on a park bench". A model trained only on
    full tag lists answers only to prompts that look like one.
    - Each shuffled variant of a tag caption now draws its own rate
      between none and twice the setting, and leaves out each tag after
      the kept ones at that rate. So one variant keeps nearly everything
      and another little more than the trigger, as prompts do.
    - kohya's `caption_tag_dropout_rate` is one fixed rate (0.1 is usual);
      the spread is ours, for the short-prompt case above.
    - The bot's trainer sends 0.35 over 8 variants by default, and leaves
      out of the captions the tags at least 80% of the images share (the
      subject's own features: with them left in, the same data trained a
      LoRA whose trigger drew the base model's idea of the subject).

79. **A LoRA per preview epoch** (`save_epoch_loras`, default off). TO BE
    REPLACED by §9.4 and §9.8: a LoRA at EVERY epoch, whatever the request
    says, written in the background from a copy taken at the epoch's
    boundary, and its file pushed to the bot. As built: after each preview
    epoch but the last, a host stage writes the adapter as it stands
    (`epoch<N>.safetensors` in the job's directory, read back through the
    loader as the result is), installs it as a private LoRA and publishes
    `TrainCheckpoint`; the submitting session gets a `train_checkpoint`
    frame (tag, epoch, step, sha256, bytes) and no file.
    - The next segment waits for that stage, so the state it reads is that
      epoch's. (Measured 2026-10-09: 3 to 4 s of an idle card per epoch.
      This is what the copy at the boundary removes.)
    - A snapshot that cannot be written or installed is logged and the job
      goes on.
    - Only at preview epochs: a job without preview prompts or with
      `sample_every_epochs` 0 keeps none.
    - `GET /api/v1/loras/private/<sha256>/file` sends a private LoRA to
      whoever names its full hash (the bot passes an epoch's file through to
      its user so).

80. **Continuing a LoRA** (`init_lora`: the sha256 of a private LoRA on this
    burrow). Preparation lays the adapter out and initialises it as always,
    then replaces each trained tensor with the tensor of the same name from
    that file. A file without one of them, or with another shape for it, is
    another adapter (type, rank or layers) and the request is refused. The
    optimizer starts anew from those weights; the schedule is this
    request's. This is kohya's `network_weights`, not its `resume`: the
    optimizer's moments are not carried over. (`resume.job` still restores
    the whole committed state of an interrupted job.)
81. **Captions are literal text** (2026-10-08, from a line-by-line comparison
    with kohya sd-scripts and LyCORIS). SDXL and Anima training captions went
    through the prompt emphasis parser, so `name (series)` lost its brackets
    and trained at weight 1.1, and an unclosed bracket re-weighted the rest
    of a caption. They are now tokenised as one literal fragment
    (`prepare_sdxl_prompt_literal`, `prepare_anima_prompt_literal`; Anima's
    cut at the 512 tokens its text adapter takes). Preview prompts keep
    prompt syntax. With fewer than 8 caption variants every variant is
    shuffled and thinned (the full unshuffled caption was a quarter of all
    draws at 4, and one variant switched both off). Bucket heights are
    clamped to the range as the reference does. The same comparison found
    the step itself (noise, target, loss, min-SNR, clipping, AdamW, schedule,
    key names) identical or equivalent to kohya's.
82. **Stopping with the state kept, and a durable state file.** `cancel`
    (websocket) and `DELETE /jobs/<id>` take `keep_training_state`: the
    client lost contact or restarted and will claim again with `resume`, so
    the committed state and dataset stay. `state.safetensors` is fsynced
    before its rename and its directory after (`safetensors_write(...,
    durable)`), so after a power loss it is the whole old state or the whole
    new one. The bot uses both to pick a run up again after a restart or a
    hard crash of either side (tested by `kill -9` of the bot at step 585 and
    of the burrow at step 731 of 2,360: continued from steps 585 and 409).
83. **CLOSED 2026-10-09: it was not the graph lifetime limit. Training slowed
    with a burrow's uptime because of the arena's leaked pools (f18f1194).**
    What follows below this paragraph is the entry as first written, and its
    diagnosis was wrong. Read back from the burrow's own segment lines
    (`[train] ... segment steps=... graphs=N driver_free_mib=...`) for every
    training segment of 2026-10-08 on glucose:
    - No card came near the limit. The most step graphs any burrow run had
      built was 51 of 256, and the "has built 256 step graphs" line was never
      logged. A job of a kind the burrow has not timed yet is cut into
      200-step segments and builds about 27 graphs; every later job of that
      kind (family, batch, resolutions, text encoders in the step) gets
      segments of five minutes and builds 6.
    - The same committed plan (`checkpoint=0:graph=1`, the same three graphs
      of 9,042 to 9,883 nodes) ran at 205-215 ms a step at 21:30 and at
      134-147 ms at 22:03. Between them the burrow was restarted onto a build
      with f18f1194. The 21:30 run was on the build that leaked one arena pool
      per finished stage and walked all of them, under the arena's lock, on
      every block freed: 76 minutes of production stages by then. The
      uncaptured segment of the same job, which frees far more blocks a step,
      was hit harder: 361 ms against 153. The 690 ms a step first blamed on
      "graphs used up" (11:17, `graphs=0`) was the same build after a longer
      uptime. That is the fault that took maltose from 9 s to 62 s an image.
    - On the fixed build, 2.5 hours after its restart and under production
      traffic: 1,640 SDXL steps in 287 s, 139-144 ms a step captured, 157 ms
      for the one uncaptured segment a job runs to price that alternative.
      The same as on a burrow just started (260-336 s).
    - What the limit does cost, when a card does reach it: the uncaptured
      step, 157 ms against 141 (11 %) for SDXL, and nothing for Anima (252 ms
      uncaptured, 254-258 captured).
    - The driver memory a destroyed graph leaves behind, measured again over
      the same lines (the driver's free memory less the arena's headroom, at
      the end of each captured segment): nothing over 39 SDXL graphs in one
      run and over 27 in another, 0.14-0.17 MiB a graph in two more, and
      0.19-0.33 MiB a graph for Anima's. The 0.55 MiB of the first
      measurement was not seen again; the two larger drops in the day's data
      (12 and 16 MiB at once) fall where a job with a new kind of step
      began, not on a graph. The limit stays as it is: 256 graphs are some
      forty jobs between restarts, at most about 80 MiB of a card's 256 MiB
      driver fence, and reaching it costs 11 %.

    *As first written:* the graph lifetime limit makes training 5.7x slower
    after about 15 jobs a card. A card stops being offered captured step
    graphs after
    `[training] cuda_graph_lifetime` (256) of them, because each leaves
    0.55 MiB of driver memory behind; a 2,360-step job builds about 18 (three
    shapes in each of six segments). Measured 2026-10-08 on glucose: SDXL
    rank 16 at 120 ms/step with graphs, 690 ms/step once the 5090 had used
    its 256 (and the scheduler still placed jobs there rather than on the
    5080, which had graphs left and runs at about 200 ms). A burrow restart
    resets it. Options, none taken yet: keep a job's graphs across its
    segments (about 3 a job instead of 18); price the uncaptured alternative
    from its measured step time so the card with graphs left wins; raise the
    limit (each 256 graphs cost about 141 MiB of driver memory until the next
    restart).
84. **Reference comparison and settings search (2026-10-08).** Three test
    sets (style: 59 Hiroshige prints; concept: 32 "unicycle" pictures, which
    the base model cannot draw; character: 41 pictures of a 2025 character it
    does not know), base `xavier_v10`, each variant rendered on six prompts
    and two seeds through the bot's generator and scored (DINOv2 and CLIP
    similarity to the training set, CLIP similarity to the prompt, CLIP
    similarity to the no-LoRA picture). kohya sd-scripts with our default
    settings, same data, captions and seed: style 0.416 / ours 0.450 (before
    item 81) and 0.410 (after); character 0.658 / ours 0.675; concept: both
    draw the unicycle in every picture. Run-to-run noise is about 0.03-0.04
    in those scores. What held beyond it: learning rate 1e-4, alpha at half
    the rank, no tag dropout and no min-SNR weighting are worse for every
    type; 1e-3 destroys the style run; a character loses a third of its
    likeness at 3e-4; a concept follows prompts a little better at 3e-4 than
    at 5e-4 (two seeds). DoRA, text-encoder training, Prodigy, rank 32,
    convolution layers, flip and noise offset gave no gain worth their cost
    (text encoders: +0.06 character likeness at three times the time). The
    page's starting values per type follow from this.

85. **The tagger comes first; a training card still tags** (2026-10-08,
    owner's ruling after training cards had held tag jobs off for the length
    of a job while the burrow kept advertising its tagger, and the bot's
    moderation timed out on them). Supersedes "exclusive card" for tag jobs
    only: a card designated to a training job admits tag stages throughout;
    every plan of every training stage leaves the tagger its room (the
    weights of the tagger a tag request gets, JTP-3 when installed, and one
    tag job's working memory, from the tagger's own plan: 1,514 MiB on an
    RTX 5090). Where the tagger cannot run beside the job (a single-lane
    card, or the stage's fastest fitting plan needs the room) the card's
    tagger is withheld for the job: taken out of every advertisement at once,
    tag requests refused in milliseconds, restored when the job has left the
    card. A tag stage with no card after one second is refused. Work that
    only training cards could run is refused at the door, not parked.
    **SUPERSEDED the same day by the tagger rebuild (docs/REQUIREMENTS.md 40,
    f7cb0886 and after):** the tagger is no stage of the card's lanes. A card
    that pins a tagger holds a standing reservation for it and runs it on a
    lane of its own; a training job's plans are those that fit beside that
    reservation (`leave_tagger_room`, the seat's size from `Gpu`), and the
    tagger is withheld only when NO plan of the job fits beside it and one
    fits the card whole (it was: when the fastest fitting plan did not; and
    the single-lane case is gone, the tagger having its own lane). Nothing is
    refused after a second any more: tag jobs queue on the tagger. Measured
    on glucose, see 8.3 (2026-10-08, tagger rebuild).
86. **Plan replays run on their own threads** (2026-10-08). A training
    segment's first plan on a card is an 8 s replay, and the scheduler's one
    thread built it itself: nothing was placed for those 8 s at every segment
    boundary. Replays now belong to plan workers; a pass places only stages
    whose replays are done. One key is built once (placement asks once a lane,
    and four lanes replayed a segment four times). `[tick-slow]` names what
    still holds a pass over 250 ms. Measured through a 1,640-step job: 111 of
    111 tag requests answered, slowest 212 ms (was 6-10 s at each boundary).
    Open: a segment's replay is still repeated for every segment of a job
    (8 s of an idle card each); the SDXL cohort's composite plan is built on
    the tick.
87. **Anima is compared with its author's trainer, not only kohya's port**
    (2026-10-08, owner's challenge). diffusion-pipe (tdrussell, the model's
    author) is the reference for Anima; sd-scripts' Anima support is a
    third-party port. Read against it line by line: objective, noising,
    target, loss, latents (VAE mean, normalised), text conditioning, init,
    alpha scaling and clipping agree. Run on the same data and settings
    (rank 32, AdamW 2e-5 betas 0.9/0.99, constant after 100 warmup steps,
    unshifted logit-normal timesteps, modulation layers included), the mean
    size of the learned update per layer group agrees to about 1 % with ours
    (attention 0.1316 / 0.1313, MLP 0.2188 / 0.2173, modulation 0.1919 /
    0.1908). What the comparison changed: the bot's Anima preset had taken
    flow shift 3 from a remark of the port's author (the author's trainer and
    the port's own default do not shift) and an SDXL-scale rate. Measured on
    the character set (DINOv2 likeness, 1,640 steps): the author's settings
    are under-trained at that length (0.43 from diffusion-pipe itself, 0.50
    ours) and twice the steps does not help; a constant rate of 5e-5 or more
    leaves the pictures washed out (mean brightness 0.70 against the base
    model's 0.54) where the cosine schedule to zero does not (0.57-0.60), with
    or without the modulation layers. Shift 3 with 1e-4 to 2e-4, cosine, is
    the better use of a short run (0.59-0.62).
88. **Anima's text encoder trains** (the `te` target, 2026-10-08). kohya's
    Anima LoRAs carry a LoRA on the Qwen3 text encoder by default, and that
    half was the whole of its lead over ours: its file scored 0.665 with it
    and 0.596 with those keys removed (ours, DiT only: 0.587). With `te`
    (196 adapters, the encoder inside every step from each caption's token
    ids, checkpointed like the DiT) ours scores 0.681, follows the prompt
    best of all runs and keeps the base model's brightness. 327 ms a step on
    an RTX 5090 against 290. No captured step graphs with it.
89. **Captions in the model's own order** (`caption.sections`, off unless
    asked). Anima's captions were written quality/meta/safety tags, subject
    count, character, series, artist, general tags, free only within a
    section; ours shuffled the whole list behind the trigger. With the option
    the leading sections go back to the front and the trigger sits after the
    subject count. `tools/train_caption_check` prints and checks it. Its
    effect on results is not measured yet.
90. **Options the newer trainers have that kohya's defaults hide**
    (2026-10-08, from reading OneTrainer, ai-toolkit and SimpleTuner):
    `adapter.loraplus_ratio` (LoRA+); SDXL `noise.timestep` `logit_normal`,
    `cubic_high`, `cubic_low` with `min_timestep`, `max_timestep` and
    `shift`; `noise.p2_gamma`. Built, not yet exercised by a training run.
    Still missing against those trainers (after items 91 to 94): masked
    loss (it needs a mask per image in the dataset container, which the
    bot does not make), and dropout on the adapter's input activations
    (sd-scripts' network_dropout; rank and module dropout are item 94).
91. **Loss kinds, and the segment plan made ahead** (2026-10-08).
    `noise.loss` l2 (default) | l1 | huber | smooth_l1 with
    `noise.huber_schedule` constant | snr (SDXL, its default) | exponential
    (Anima, its default), `noise.huber_c` (0.1) and `noise.huber_scale` (1),
    as sd-scripts defines them; one kernel (`weighted_loss`), L2 unchanged
    bit for bit. Not yet run on a card with a kind other than L2.
    `[training] kernel_check` now arms at the first segment of every job (it
    was the daemon's first calls only) and takes no check inside a graph
    capture. The plan workers replay a job's next segment once the running
    one is a quarter done (its graph captures made, their measurements
    recorded), so the next segment starts within a second of the last
    (was 8-10 s of an idle card at every boundary); a replay made ahead that
    fails is made again in the ordinary way when the stage is ready.
    Measured after it: the replay itself is 8-12 s of one CPU core for an
    Anima segment and 20-25 s with the text encoder in the step (five plan
    alternatives of 150,000 to 270,000 operators each); it no longer holds
    the card. Declaring the text encoder's attention geometries from one
    layer instead of the whole encoder did not shorten it (tried, reverted).
92. **Multi-resolution training** (`resolutions`, one to four, 2026-10-08).
    ai-toolkit trains every image at 512, 768 and 1024 by default and
    diffusion-pipe takes a list; ours had one resolution. With the list every
    image is one dataset entry per resolution, each with its own bucket,
    latent and caption variants, so an epoch is the dataset once per
    resolution (the references count it so). `resolution` is the largest of
    them; the bucket range is stated for it and is in proportion at the
    others. Nothing downstream changed: an entry is an image to every stage.
    A request without the list buckets and schedules exactly as before.
    `tools/train_bucket_check` checks the buckets, the schedule, the
    regularisation balance and the refusals on the host.
93. **Held-out validation loss** (`validation.images`, 2026-10-08;
    diffusion-pipe, OneTrainer, SimpleTuner and sd-scripts have one). That
    many images, drawn by the seed, never regularisation images, are kept
    out of every step. A validation stage (`train_sdxl_validate`,
    `train_anima_validate`) measures the plain squared error on them at
    fixed noise levels (`validation.levels`, default 0.2 0.4 0.6 0.8: Anima's
    noise level, SDXL's share of its thousand timesteps) with fixed noise:
    before the first step without the adapter, wherever a preview set is due
    (`sample_every_epochs`), and after the last step, with the weights an
    export would write. Each is a `train_validation` frame (`tag`, `step`,
    `images`, `loss`, `levels`, `losses`) and a `[train] ... validation` log
    line. It is a stage of its own beside the previews, planned by its own
    replay, so a segment's plan and pool are untouched. The forward is the
    one a training step runs, with nothing recorded, so the figure compares
    with the training loss. A measurement that fails is logged and the job
    goes on. The bot does not record the frames yet. First run (SDXL,
    xavier_v10, 4 of 41 images held out, 592 steps, RTX 5090): 0.1178 before
    the first step, 0.1090 after two epochs, 0.1084 at the end; 1.4 s a
    measurement.
94. **Rank and module dropout, input perturbation** (2026-10-08).
    `adapter.rank_dropout` and `adapter.module_dropout` (lora and locon;
    sd-scripts' options): every step draws, from its seed, which ranks of
    each adapter and which whole adapters it leaves out, and the adapter's
    scale is 1 / (1 - rank_dropout) while training. The draw is a small
    device vector written before each step (one a step, for the whole
    batch); the step's adapters are bound through it adapter by adapter,
    down by row and up by column, so a rank left out is a zero row of down
    and a zero column of up, gets no gradient from the recorded operators,
    and a captured step reads the draw at a fixed address. Not with DoRA
    (refused): its magnitude would rescale a layer whose adapter is left
    out. `noise.input_perturbation` (SDXL, epsilon models; sd-scripts'
    ip_noise_gamma): added to the clean latents on the host, in fp32, as
    sigma gamma xi, which is the input noised with n + gamma xi and the
    target left n; a v model is refused. `tools/train_dropout_check` checks
    the draws, the bound tensors, the gradient against autograd (both
    linear forms and the convolution: 1.8e-7) and the perturbation.
    Both have now trained LoRAs on a card: see 95.
95. **On-card results of 91 to 94** (2026-10-08, RTX 5090 on glucose under
    production traffic; one run each, twelve pictures a checkpoint, scored
    with `score.py`: `dino` is likeness to the training set, DINOv2 nearest
    five; a difference under about 0.03 is noise at this sample size).
    SDXL character (`char_banyue`, 41 images, rank 16, 1,640 steps; `n_base`
    0.676, kohya's sd-scripts on the same set 0.658):

    | Setting | dino | wall |
    |---|---|---|
    | `resolutions` 1024+768 (2 repeats) | 0.745 | 429 s |
    | `noise.timestep` cubic_high | 0.738 | 332 s |
    | `noise.input_perturbation` 0.1 | 0.732 | 260 s |
    | EMA 0.999 | 0.704 | 263 s |
    | LoRA+ ratio 4 / ratio 16 at lr 1e-4 | 0.702 / 0.700 | 472 / 462 s |
    | rank and module dropout 0.1 | 0.689 | 297 s |
    | p2 weighting (gamma 1, no min-SNR) | 0.682 | 280 s |
    | Huber / smooth L1 loss | 0.615 / 0.615 | 336 / 332 s |
    | logit-normal timesteps | 0.614 | 477 s |

    Anima character (same set, text encoder trained; `ae_te_1e4` 0.680):
    three resolutions 1024+768+512 for 13 epochs 0.755 (738 s), rank and
    module dropout 0.730 (811 s), two resolutions 0.610 (632 s), with four
    images held out for validation 0.681 (707 s). Without the text encoder
    (baseline about 0.53): Huber 0.549, L1 0.527 (160 s each, 2 epochs).
    Anima style and concept with the text encoder at lr 1e-4: 0.434 against
    0.467 at the default, and 0.584 against 0.591: no gain, the default
    stays.

    Read at full size, not from the scores alone: the multi-resolution
    pictures of both families are clean and on the character. The input
    perturbation pictures carry the set's own artefacts (a page border in
    one, a block of pseudo-text in another) that the baseline's same seeds do
    not, and the Anima multi-resolution and dropout pictures draw the
    artists' seal of the source pictures more boldly than the baseline does:
    part of their likeness gain is the set's furniture, learned harder.
    **No default is changed on these**: one run each, and the two-resolution
    Anima run went the other way. What they establish is that every option
    of 91 to 94 trains and exports on a card, and which ones are worth a
    second set (multi-resolution first).

    The same forty-one-image job took 462 to 480 s before 22:01 and 260 to
    336 s after it: the burrow had been restarted (83: a card that has used
    its captured-graph allowance trains several times slower until the next
    restart). 83 is still open and is the largest thing between this
    trainer and its reference timings on a long-lived burrow.

    Anima at 768 alone (`Resolution` 768, text encoder trained, otherwise the
    baseline): 0.681 in 436 s, the baseline's likeness (0.680) in a little
    over half its time (801 s; pictures rendered at 832x1216 as for all the
    others). The
    first attempt at it did not run: it sent `resolutions: [768]` beside the
    page's `Resolution` 1024, and the burrow refuses a list whose largest is
    not `resolution`, as it should.
96. **"The NaN job" was a prompt, not a training job** (2026-10-09).
    Production job 33133821 (listed here once as a NaN training job: it was
    an SDXL picture) failed "SDXL denoise produced nonfinite latent" five
    times over three burrows. Its prompt was `seed: 1940085106`. A trailing
    `:number` is that part's weight, with or without an `AND`, as in A1111;
    1.9 billion times the guidance scale overflows half precision. Reproduced
    on glucose with any model, seed, sampler, size and negative prompt; `seed`,
    `seed:`, `1940085106` and `seed: 19` alone all render. Now refused by the
    job's first preparation stage as an invalid request (terminal, 55 ms, the
    message names the number and what to do), and a smaller weight that still
    overflows is refused by the denoise the same way. The bound up front is
    half precision's largest value for weight times guidance scale: a policy
    for weights nobody meant, not the point where pictures stop.
97. **The validation loss reaches the bot** (2026-10-09). `train_validation`
    frames were dropped by the bot. They are rows of
    `lora_training_validations` now (one a moment of a run: before training,
    each preview epoch, the end), a line of the job's log, and on the trainer
    page the last figure among the run's and each beside that moment's
    previews with its change against the loss before training. The table
    exists on the test database; production needs its DDL (the bot runs
    without it: no validation figures, said once in its log).
98. **Masked loss** (2026-10-09; it was the one thing 90 still listed as
    missing). The request's `mask`:
    - `source: alpha`: the picture's own alpha channel, through the picture's
      resize and crop; a picture without one is trained whole. A request in
      which no trained picture has one, or every alpha is zero, is refused.
    - (`source: subject`, masks made by the training burrow's own background
      remover in a stage of the job, existed for half a day and is GONE,
      burrow `18b0b95a`: it tied masked training to cards that may remove
      backgrounds, and the owner trains on a card that may not. The bot has
      the backgrounds removed instead, as ordinary jobs in the user's queue
      that any burrow serves, within the user's queue limit, and sends the
      result as the picture's alpha: bot `c65178e2`.)
    - `unmasked_weight` (0.1): what the loss outside the mask still counts.
    A picture's mask becomes a weight per latent position (the mean coverage
    of its 8x8 pixels, from the unmasked weight to 1), flipped when the
    latent is. A masked step's weight input is `[B, h*w]` in place of `[B]`
    and the loss kernel reads it per position, shared by the channels; the
    mean stays over all elements, as in sd-scripts' masked loss, so a picture
    that is mostly background pulls less. Without the option nothing changes,
    bit for bit. Validation is measured unmasked.
    Where it may run: on any card that trains (each advertises `train_mask`,
    which says the build knows masks; it can be denied by name).
    The bot: "Learn the subject, not the background" and its background
    weight on the trainer page, offered only to burrows that advertise
    `train_mask`; a set in which the remover finds no subject at all fails
    as the request's. Results: see 99 (its "subject mask" runs were made
    with the burrow-made masks, the same remover on the same crops).
99. **Multi-resolution and masked loss, tried again** (2026-10-09; RTX 5090
    on glucose under production traffic, a new seed, each set with its own
    baseline in the same session, twelve pictures a run; `dino` likeness to
    the training set; two baselines of one set differ by up to 0.04).

    | Set | Baseline | 1024+768 | 1024+768+512 | Subject mask | Both |
    |---|---|---|---|---|---|
    | SDXL character (banyue, 41) | 0.625 | 0.758 | | 0.692 (0.671 at background weight 0) | |
    | SDXL character (mitya, 44) | 0.448 | 0.479 | | 0.415 | 0.543 |
    | SDXL style (59) | 0.476 | 0.442 | | | |
    | SDXL concept (32) | 0.547 | 0.543 | | | |
    | Anima character, `te` (banyue) | 0.724 | 0.637 | 0.677 | 0.736 | |
    | Anima style, `te` | 0.476 | 0.468 | 0.436 | | |
    | Anima concept, `te` | 0.578 | 0.538 | 0.612 | | |

    What it says, with 95's first runs beside it:
    - **SDXL, a character: two resolutions help.** +0.07 (95), +0.13 and
      +0.03: three runs, two sets, none worse, for 10 to 15 % more time
      (328 s against 287; 316 against 279). **On by default** on the
      trainer's page for an SDXL character since bot `cf582b51`
      (2026-10-09, owner: "if it's an improvement, do it"): a "Second
      resolution" field (768; 0 = none), and the recommended values halve
      the repeats beside it. A style, a concept and Anima stay at one.
    - **Nothing for a style or a concept**, on either family.
    - **Nothing for Anima.** Two resolutions were worse both times (0.610 and
      0.637 against 0.680 and 0.724), and the three-resolution gain of 95
      (0.755) did not come back (0.677): it was the seed.
    - **Masked loss is not shown to help by itself**: +0.07 on one character,
      -0.03 on the other, +0.01 on Anima. With two resolutions on the second
      character it gave the best run of that set (0.543 against 0.448), once.
      It costs no time (283 s against 287) and trains with captured graphs
      (134-139 ms a step); mean coverage of the masks 0.65-0.70.
    Read at full size (the first character, one prompt and seed, three
    ways): all three draw the character; the two-resolution picture is the
    cleanest, the baseline carries a strip of pseudo-text, the masked one a
    small scribble and untidier arms.

### 8.2 What exists

| Area | State |
|---|---|
| Frozen base parameters (`requires_grad=false` at registration) | done for the shared layers, CLIP-G, Qwen3 RMSNorm, Anima VAE; other families' private layers still default |
| `StageThreadAutograd`, `differentiable` | done |
| Managed `convolution_backward` (input gradient), CUDA + Meta | done |
| Flash / Efficient attention with recorded backward + Meta mirrors; Math out-of-place | done; the Efficient backward is mirrored from the installed kernels (8.1.64) |
| Training adapter scope in `nn::Linear` and `nn::Conv2d`; LoRA / LoHa / LoKr / DoRA / LoCon, each one recorded operator (`train_adapter_check`) | done |
| GroupNorm / GEGLU under gradients | fused forward with backward kernels (8.1.22) |
| Bucketing, schedule, caption variants | done |
| Dataset container and its HTTP upload route | built; TO BE REPLACED by pictures sent by hash over the burrow connection (§9.4) |
| `TrainJob`, SDXL stages (prep, latent cache per bucket, text cache, segments, export) | done |
| AdamW on the flat vector, fp16 dynamic loss scale, min-SNR, noise offset | done |
| Capabilities (`allow_capabilities`, default-deny fence, `train_step` op), `[training]` INI | done |
| Whole-card training owner | done; stays |
| The burrow choosing the card and draining it after accepting the claim | built; TO BE REPLACED: the burrow advertises a card that can start training now and the bot assigns against that (§9.3). Measured 2026-10-09: 33 s of a held, idle card at the start of a run while image jobs kept being placed on it |
| Claim kind `train` | done; moves onto the bot's normal connection with the queue id as job id (§9.3) |
| Anima training (text, context and latent caches, rectified-flow segments, previews) | done |
| In-job sampling (baseline, per-epoch, final) | done |
| Export round trip through the production LoRA bake | done, DoRA and convolution adapters included (DoRA against a stand-in base weight given to both sides) |
| Gradient checkpointing per block, as plan alternatives | done: no block, every fourth, every second, three of four, every block (8.1.65). Per-operation checkpointing and host offload of block inputs: not built |
| Segment plans exact (zero overdraft), both families, batch 1 and 4, every adapter form | done on the 5090 after 8.1.33/34 (4ba067a0) and on the 5080 at 444e73df (checkpointed plans; text-encoder and LLM-adapter steps included) |
| Progress in `job_event`, `train_preview` frames | done; to be sent over the normal connection (§9.4) |
| Committed state on disk, resume on the same burrow | done; exercised 2026-10-09 through four bot restarts in one run (§9.5) |
| File release and retention sweep on the burrow | done; rules change (§9.4) |
| Stage timing rows for a run's disk and CPU work; a row per file | not built (§9.7) |
| Background epoch saves and state writes; parallel picture decode and component reads | not built (§9.8) |
| AdamW, schedule-free AdamW, Prodigy, Prodigy schedule-free, ADOPT, Adafactor, CAME (`train_optim_check` against float64 references) | done (Prodigy schedule-free: 8.1.56) |
| K-10 optimizer kernels, loss scale and skip-on-overflow on the device, no per-step host read | done; `optimizer_check` compares live. The weight average (`ema`) is one more launch (8.1.52) |
| Segment length from observed step time | done |
| Batch sizes above 1 | done at batch 4 on both families, plans exact |
| K-2 / K-4 / K-5 Anima region kernels, forward (generation and training) and backward | done; `[anima] fused_kernels`, verified by `fused_kernels_check`. K-5's residual is fused in generation only: in a training step it measures slower (8.1.74) |
| K-5 SDXL residual + LayerNorm, forward and backward | done (8.1.74), `[training] fused_residual` |
| Plan alternatives priced down their ladder | done (8.1.76) |
| K-1 GroupNorm(+SiLU) forward and backward, K-6 GEGLU backward | done; verified by `[training] kernel_check` and `kernel_selftest`. K-1 has the block and cooperative one-launch forms (8.1.62); the cooperative form measures no gain and is off |
| K-3 RMSNorm (stored-dtype operands, narrow rows, backward), SwiGLU fp32 and backward; K-13 upsample backward | done (8.1.62) |
| K-8 adapter as one operator writing into the flat gradient | done with the library's GEMMs, mixed-precision into the fp32 gradient (8.1.60, 8.1.68); the owned tensor-core kernel is built, correct and slower, and off |
| Micro-batch gradient accumulation as plan alternatives | done (8.1.69) |
| Timestep samplers, loss weightings, debiased / v-prediction scaling, cosine restarts, `bucket.step`, `caption.mode`, `allow_fp8_base` | done (8.1.70); adaptive timestep sampling not built |
| Device-side step values (learning rate, loss scale, bias corrections) | done |
| WP-17 graph capture of a step | done, on by default (8.1.57, 8.1.61): per-segment graphs in one pool shared with the segment's other work, destroyed synchronously, thread-local capture, driver memory claimed, lifetime cap. Graphs kept for a whole job are not built |
| In-segment commits, preview-aligned segments | done (8.1.61): `commit_seconds`; a retry or resume starts at the committed step inside a segment |
| K-11 noise/target and loss kernels | done (8.1.39); verified live on Anima (flow), SDXL epsilon and SDXL v-prediction |
| fp8 frozen base (WP-14) | done for SDXL by per-layer decode + stock GEMM (8.1.41), same speed as the 16-bit base; Anima waits on generation planning its fp8 (8.1.42) |
| Multi-shape segments' pool (8.1.27) | done by prewarming (8.1.40) |
| Regularisation images, multires noise, `max_steps`, `deterministic` (8.1.44, 8.1.45) | done |
| K-7 fp8 quantise in two launches | done (8.1.47) |
| K-9 owned fp8-weight GEMM, K-12 SageBwd | not built: K-9 would save at most 26 MiB of transient (8.1.68); SageBwd's ceiling is 12% of the Anima step (8.1.72) |
| Per-group learning rates (denoiser / text encoder / LLM adapter) | done (8.1.49): `te_lr`, `llm_lr`, every optimizer, fused and operator form |
| LoCon (SDXL convolutions, any kernel) | done (8.1.32); no backward-filter plan needed |
| Text-encoder adapters (SDXL `te`) | done (8.1.48): CLIP-L and CLIP-G in the step, every adapter type, plans exact, export round trip through the loader's CLIP paths |
| Anima LLM-adapter adapters (`llm`) | done (8.1.50): the adapter in the step at each caption's own lengths, plans exact on both cards |
| Weight average (`ema`) | done (8.1.52) |
| DoRA (linear layers) | done: trains, plan exact, merged deltas compared at export |
| A training job moves off a card none of its plans fit | done and exercised (8.1.53): a batch-4 text-encoder job designated to the 5080 moved to the 5090 when it came free; with no card left it is refused at once |
| Host RAM funding of caches through the model pool | done (8.1.58) |
| RTX 3090 Ti / 4090 and 12 GiB cards | not run (no such card on glucose); Anima's checkpointed plan is 6.3-7.1 GiB and SDXL's 8.9 GiB at 1024, batch 1 |

### 8.3 Validation log

(Each entry: date, commit, card, what ran, result, runtime. All on glucose
while it served production traffic; the training card is exclusive to the job.)

- 2026-10-06, e33815e6, RTX 5090 (cuda:0). SDXL style LoRA `ppcstyle_v1`:
  xavier_v10, 24 images at 1024, rank 16, 8 epochs x 10 repeats = 1920 steps,
  batch 1, fp16, cosine 1e-4. **946 s wall, 463 ms/step**, no overdraft,
  85.4 MB file. Previews (base, epochs 2/4/6, final) show the papercut style
  on prompts outside the dataset.
- 2026-10-06, ce207229, RTX 5090 (cuda:0). Anima character LoRA `foxpilot_v1`:
  homosimileAnima_v10, 20 images in 3 buckets, rank 16, 8 x 10 = 1600 steps,
  batch 1, bf16, cosine 2e-4, shift 3. **877 s wall, 460 ms/step**
  (checkpointed), 69.4 MB file. Previews show the character (blue fox, flight
  goggles, red jacket, yellow scarf, braids) in scenes outside the dataset.
  The prompt without the trigger also drifts to the character: 20 images of
  one subject with a shared class word. This run still overdrafted (fixed by
  8.1.12 and 8.1.13).
- 2026-10-06, 086ee26d, RTX 5080 (cuda:1), training denied on the 5090 in the
  INI for the test. Anima smoke (20 steps, rank 8, one preview): **70.9 s
  wall, 924-934 ms/step**, plan 6.3-7.1 GiB of the card's 15.6, no overdraft,
  round trip 448/448. SDXL smoke (24 steps, rank 8, one preview): **52.3 s
  wall, 432-459 ms/step** (checkpointed, plan 8.9 GiB), no overdraft, round
  trip 722/722.
- 2026-10-06, 086ee26d, RTX 5090. Anima smoke: 55.8 s wall, 481-494 ms/step,
  no overdraft, round trip 448/448. SDXL smoke: 60.1 s wall, 619 ms/step
  unchecked, 451-469 checkpointed, round trip 722/722. SDXL was no faster
  than on the 5080: the step was bound by the host thread (8.1.15).
- 2026-10-06, 22616451, RTX 5090. SDXL 120 steps, rank 16: **306 ms/step
  without checkpointing (was 498), 356 checkpointed (was 372)**, 77.1 s wall,
  no overdraft, round trip 722/722.
- 2026-10-06, 22616451, both cards under production traffic. Canonical
  inference testset (`tools/testset/testset.ini`, 278 jobs): **278 ok, 0
  tripwires**, as the regression gate for the arena change.
- 2026-10-06, 32449896, RTX 5090. Anima smoke with the protocol client:
  progress frames, both previews delivered over the WebSocket, job directory
  and dataset gone after the acknowledgement. Export round trip 2.5 s (was
  26 s). 30.9 s wall.
- 2026-10-06, fa68e86a, RTX 5090. Resume: Anima 40 steps, burrow restarted
  after step 20; the re-claim with `resume` ran steps 20-40 and exported.
  Against an uninterrupted run: max difference 0.0026 on values up to 8; two
  uninterrupted runs differ by 0.0022 (GPU nondeterminism, not the resume).
- 2026-10-06, fa68e86a, RTX 5090. Batch 4: Anima 24 steps, 1576-1790
  ms/step (2.1 samples/s, same as batch 1: bound by the card), plan 9.5-11.0
  GiB workspace; SDXL 18 steps, 688-717 ms/step (5.9 samples/s against 3.3
  at batch 1), plan 10.1 GiB. Round trips pass. SDXL had no overdraft; **the
  Anima run finished 60.8 MB over its plan in one allocation** (this entry
  first said none: the check filtered the log on `job=`, and overdraft lines
  carry `owner=`). Not re-run since 8.1.23.
- 2026-10-06, 4ebab624, RTX 5090. Anima 200 steps, rank 8, one final preview:
  schedule-free AdamW (3e-4, 20 warmup) 110 s wall, 474 ms/step, the preview
  already shows the character; Prodigy (lr 1, bias correction, safeguard
  warmup) 114 s wall, 474 ms/step, the preview is still close to the base
  model (its step size had not grown in 200 steps; the same settings move a
  quadratic 45x less than the defaults in `train_optim_check`).
- 2026-10-06, 4ebab624, RTX 5090. Client cancel after the first segment: card
  released 3 s later, files and dataset removed.
- 2026-10-06, 5272074d, RTX 5090. Anima region kernels. Generation, 30 steps
  at 1024, same seeds: **about 5.9 s -> 4.75 s wall** per job
  (`fused_kernels` false / true). `fused_kernels_check`: values differ from
  the operator chains on at most 0.014% of elements, by one rounding unit;
  the fused residual is bit-identical; backward kernels agree with autograd
  over the chains at bf16 rounding (thousands of live calls each). Images:
  same composition and quality, small content drift (ancestral sampling
  amplifies last-bit differences; two chain runs differ less). Training:
  **475 -> 353 ms/step unchecked** (the unchecked plan fell from 28-37 GiB to
  19 GiB and now fits), 422 checkpointed. Canonical inference testset on this
  build: 278 ok, 0 tripwires.
- 2026-10-06, 5fff8704, RTX 5090. SDXL GEGLU / GroupNorm backward kernels:
  `kernel_check` over 2,616 live calls, worst difference 1.1e-3 of the peak
  value (fp16 rounding). Step time unchanged (the step was bound by the host).
- 2026-10-06, e8afdf99, RTX 5090, graph capture off. Anima 160 steps in 3
  buckets: **309-318 ms/step unchecked, 410 checkpointed**, no overdraft on any
  segment, round trip 448/448, 69.7 s wall. SDXL 360 steps in 3 buckets:
  **239-258 ms/step unchecked, 300 checkpointed**, no overdraft, round trip
  722/722, 109.7 s wall. RTX 5080 (one run, 086ee26d..e8afdf99 in between):
  Anima checkpointed 755-765 ms/step.
- 2026-10-06 22:21, working tree before e8afdf99, RTX 5090. **Outage**: graph
  capture starved the driver and the burrow exited 75; down about 20 s,
  restarted by hand with `cuda_graph = false`. See 8.1.25.
- 2026-10-06/07, b4500e34..886013b5, RTX 5090. Adapter forms, optimizers and
  kernels (8.1.30-47), short runs of 12-48 steps each, batch 1 unless noted.
  Step times: Anima LoRA 318 ms/step (3 buckets, whole graph, 19.2 GiB),
  Anima DoRA 355-395, Anima batch 4 1,237-1,380 (checkpointed, 6.8 GiB);
  SDXL LoRA 270-340 (13.7 GiB), SDXL LoCon 290-370, SDXL batch 4 608-662,
  SDXL on the fp8 base 313-344 (3.2 GiB resident). A matrix of 11 jobs
  covering every adapter form on both families: no overdraft, every export
  round trip passes. `train_adapter_check` 14 cases, `train_optim_check` 7
  runs. Canonical inference testset: 278 ok, 0 tripwires on d10f3307, on
  a13fda27 and on 886013b5.
- 2026-10-07, 8c17ee1b, RTX 5090. SDXL with text-encoder adapters (`te`,
  980 adapters: 722 UNet, 66 CLIP-L, 192 CLIP-G), `te_lr` 5e-5, 1024, 3
  buckets. LoRA rank 16, 48 steps and a baseline and a final preview:
  **45.2 s wall, 384-400 ms/step** (whole graph; 270-340 without the
  encoders). DoRA 24 steps 681 ms/step; text encoders only (258 adapters)
  207 ms/step; batch 4 759 ms/step (checkpointed); `deterministic` 693
  ms/step; LoHa 495, LoKr 415. No overdraft on any stage, every export round
  trip passes (worst relative delta error 1.5e-6), every `lora_up` tensor of
  both encoders is non-zero after training. `optimizer_check` with `te_lr`:
  the fused update and the operator form agree to 1e-7 (CAME 2e-6) for
  AdamW, schedule-free, Prodigy (with and without `safeguard_warmup`), ADOPT,
  Adafactor and CAME.
- 2026-10-07, 8c17ee1b, RTX 5090. Anima with LLM-adapter adapters (`llm`,
  508 adapters: 448 DiT, 60 LLM adapter), `llm_lr` 5e-5, 3 buckets. LoRA rank
  8, 40 steps and two previews: **36.1 s wall, 326-332 ms/step** (whole
  graph; 318 without). Batch 4 1,391 ms/step (checkpointed), DoRA 313, LLM
  adapter only 243. No overdraft, round trips pass, every `lora_up` tensor
  non-zero.
- 2026-10-07, 8c17ee1b and 444e73df, RTX 5080 (cuda:1), training denied on
  the 5090 in the INI for the test. Anima LoRA 20 steps **46.4 s wall, 785
  ms/step** (checkpointed); Anima with `llm` 40 steps 65.0 s, 796-803
  ms/step; Anima `llm` batch 4 2,624 ms/step; SDXL LoRA 24 steps 35.7 s,
  359-417 ms/step; SDXL with `te` 48 steps **50.5 s wall, 450-456 ms/step**
  (plan 11.6 of the card's 15.2 GiB); SDXL with `ema` 399-428 ms/step. No
  overdraft on any training stage. One overdraft of 4.7 MiB in the Anima
  preview decode on 8c17ee1b (fixed, 8.1.54). SDXL `te` at batch 4 fits no
  plan on this card (19.7 GiB checkpointed): the job waited for the stall
  watchdog (307 s) on 8c17ee1b and is refused in 10.8 s on 444e73df
  (8.1.53).
- 2026-10-07, 444e73df, both cards. A `te` job training on the 5090 and a
  batch-4 `te` job started beside it: the second was given the 5080, cached
  its latents there, was found to fit no plan on it, released the card in
  the same pass, and took the 5090 the moment the first job ended (same
  reconcile pass). Both exported; 48.1 s and 53.5 s wall.
- 2026-10-07, 444e73df, RTX 5090. `ema` 0.9, 8 steps: AdamW and
  schedule-free on SDXL, Prodigy and CAME on Anima, SDXL DoRA. The fused
  average agrees with the operator form to 1e-7 in every `optimizer_check`
  line; round trips pass. `train_optim_check`: 9 runs, 0 failed (the average
  against a float64 reference: 6.8e-7 and 8.0e-7).
- 2026-10-07, 444e73df, both cards under production traffic. Canonical
  inference testset: **278 ok, 0 tripwires** (covers the CLIP-G construction
  change, the Meta kernels of 8.1.51 and the driver changes of 8.1.53).
- 2026-10-07, working tree after 444e73df, RTX 5090. Prodigy schedule-free.
  `optimizer_check`: the fused update agrees with the operator form to 1e-7
  on SDXL with text encoders at `te_lr` 0.5 and on Anima DoRA with `ema`.
  Anima LoRA rank 8, 200 steps, lr 1, one final preview: **75.9 s wall, 302
  ms/step** (whole graph, one segment), no overdraft; d rose from 1e-6 to
  1.07e-4 by step 120 and held; loss average 0.116 -> 0.096; the preview has
  moved from the base model's rendering to the dataset's style and palette
  (plain Prodigy had not left the base model in 200 steps).
- 2026-10-07, working tree after 1dc79107, graph capture (8.1.57), 1024,
  three buckets, batch 1, rank 16, one alternative forced with `plan_only`.
  RTX 5090: SDXL 96 steps in one segment, checkpointed with three graphs
  **202.9 ms/step** (19.5 s), checkpointed eager 342.7, whole eager 285.1;
  Anima 100 steps, checkpointed with three graphs 423.7, checkpointed eager
  416.6, whole eager 303.1. RTX 5080 (one shape of three captured): SDXL
  348.1-363.7 against 392.0 checkpointed eager; Anima 783.4-786.6 against
  781.7. Graphs: 18,404-21,236 nodes and 46-54 MiB of driver memory for SDXL,
  11,858-12,812 nodes and 0-30 MiB for Anima. With every alternative offered
  the scheduler took the graph alternative for SDXL and whole-graph eager for
  Anima. 128 graphs built and destroyed in one process after the thread-local
  change: no driver error, no overdraft, driver memory outside the arena
  96 -> 26 MiB. The two outages of this work are in 8.1.59.
- 2026-10-07, 640bdff0, RTX 5090. DoRA after the one-GEMM forward: Anima
  DoRA 349.5-375.0 ms/step (350.6-356.6 before: no measurable change), SDXL
  DoRA with text encoders 597.7, SDXL DoRA with `ema` 467.9-795.5 over two
  4-step segments; Anima DoRA with `llm` on the RTX 5080 743.7. Round trips
  pass (448, 980, 722 and 284 adapters), no overdraft.
  `train_adapter_check`: 16 forms agree with autograd.
- 2026-10-07, full-length runs, graph capture off (the shipped default),
  under production traffic on the other card. LoRA rank 16, 1024 in three
  buckets, batch 1, cosine schedule, a baseline and four preview rounds of
  four images each.
  - SDXL style, 24 images, 1920 steps, `xavier_v10`, 85.4 MB.
    RTX 5090, f553912a: **600.2 s** wall, 256-335 ms/step.
    RTX 5090, 3cfc745c: **585.2 s**, first segment checkpointed at 343.7
    ms/step, the other five whole-graph at 245.5-250.5.
    RTX 5080, 640bdff0: **617.8 s**, 38 of 39 segments whole-graph at
    200.7-223.9 ms/step (one at 293.7). The whole-graph plan fits this card
    since 8.1.60; before it the card ran checkpointed at 392.
  - Anima character, 20 images, 1600 steps, `homosimileAnima_v10`, 69.4 MB.
    RTX 5090, f553912a: **607.6 s**, 301-303 ms/step (last segment 415).
    RTX 5090, 3cfc745c: **599.5 s**, 284.1-299.3 ms/step (one segment 335.3).
    RTX 5080, 640bdff0: **1502.9 s**, checkpointed (the whole-graph plan is
    17.9 GiB, the card 15.2), 743.4-796.6 ms/step.
  No overdraft in any of them; every export passes the loader round trip
  (722 and 448 adapters, worst relative error 1.2e-6). The SDXL previews take
  the dataset's flat inked style from epoch 2 on, the prompt without the
  trigger too; the Anima previews hold the character (colours, goggles,
  jacket, scarf, braids) across three unseen scenes.
  **With graph capture on by default (8.1.61), RTX 5090, same requests:**
  SDXL style **320.3 s** wall, twelve 160-step segments all whole-graph with
  three graphs each, 122.2-125.3 ms/step (the first job after a restart: no
  step time was known, so segments were 160 steps; with one known they are
  480). Anima character **568.7 s**: the first segment with graphs at 294.4
  ms/step, the scheduler then kept the uncaptured whole-graph plan at
  286.8-289.7. No overdraft; round trips pass; previews as before.
  The SDXL step on the 5090 is not one number: 245-250 ms in the long run
  above, and on 640bdff0 an hour later 165.0-203.6 over 300 steps in 50-step
  segments (76.3 s wall) and **156.9 ms/step** over one 353-step segment
  (72.7 s wall for 400 steps). Segment length is not the cause (flat within
  a segment in every run). The step is launch-bound, so it moves with what
  the host is doing for the other card; which part of that (processor time
  or the driver's lock) is not isolated.
- 2026-10-07, 30be9408 (final build of this round; generation testset 278/278,
  0 tripwires on it). The same two requests as above, back to back, normal
  plan selection, production traffic on both cards:
  - SDXL style, 1920 steps, RTX 5080 (the scheduler's choice of card):
    **545.1 s** wall, twelve 160-step segments at 199.3-225.9 ms/step, nine
    uncaptured and three captured (the two forms measure the same there).
  - Anima character, 1600 steps, RTX 5090: **620.8 s** wall, eight 200-step
    segments at 285.8-309.7 ms/step (one at 391.0), three captured.
  No overdraft; round trips 722 and 448 adapters, worst relative error
  1.2e-6. Previews read at full size: the style run redraws all three
  prompts in the dataset's flat inked look; the character holds (blue fur,
  goggles, red jacket with star patches, yellow scarf, braids) in three
  unseen scenes, against a baseline that shows none of it.
- 2026-10-07, 30be9408, **maltose** (rolled from f2f4f923 at 16:49; training
  enabled on one RTX 4070 Ti and one RTX 5070, both 12 GiB, both serving
  production beside it). Jobs submitted from glucose over the WebSocket. The
  same two requests as above:

  | Run | Card | Wall | ms/step | Plan taken |
  |---|---|---|---|---|
  | SDXL style, 1920 steps | RTX 4070 Ti (Ada) | 988.4 s | 390-408 | three of four blocks checkpointed (9.2 GiB) |
  | SDXL style, 1920 steps | RTX 5070 (Blackwell) | 1069.3 s | 451-460 | three of four (9.1 GiB) |
  | Anima character, 1600 steps | RTX 4070 Ti | 1984.7 s | 1023-1035 | three of four (10.3 GiB) |
  | Anima character, 1600 steps | RTX 5070 | 2385.6 s | 1208-1273 | every block (6.1 GiB) |

  No overdraft, no error line; every export passes the loader round trip;
  previews from all four show the style and the character as on glucose.
  Graphs were captured on the Ada card (11,110-11,793 nodes) and measured
  slower there (407.5 against 390), so the uncaptured plan was kept. The
  5070 is the slower card in generation too (median SDXL base denoise 4.1-4.8
  s against 3.7 s on the 4070 Ti, mixed jobs). The 5070 took every-block
  checkpointing for Anima because the three-of-four plan (10,297 MiB) does
  not fit it: the arena's budget sealed at boot is 9,592 MiB on the 5070s
  (2,273 MiB of the card excluded: driver fence plus the native footprint
  measured then) against 10,424 MiB on the 4070 Ti (1,530 MiB excluded),
  where the same plan fits by 109 MiB. The plan log printed the carved size
  (11,352 MiB) as `card_mib`, which read as "fits"; it now prints the sealed
  budget and a fits column.
  First runs on Ada and on 12 GiB cards (the "not run" row of 8.2).
- 2026-10-08, 849191d1, **tagger rebuild** (docs/REQUIREMENTS.md 40), glucose
  under production traffic. The tagger (JTP-3) seated at boot: 956 MiB of
  weights and 565 MiB of working memory for the largest token grid, the size
  taken from all 5,044 grids in about 640 ms, loaded in about 280 ms.
  - Tags alone: 120 of 120.
  - Tags beside SDXL generation on the same card (RTX 5090): 150 of 150,
    round trip median 81 ms, 90th percentile 158 ms.
  - Tags beside a training job on the same card (RTX 5080, SDXL rank 16 at
    1024, a plan that fits beside the tagger): 121 of 121, median 120 ms;
    the job trained to the end and its export passes the round trip.
  - The exception (RTX 5080, SDXL rank 32 at 2048, no plan of which fits
    beside the tagger): tagger withheld, unloaded in 2-3 ms, the burrow
    advertising no tagger from that moment, the job trained on the whole
    card, the tagger seated again about 160 ms after it left. Run twice.
  No overdraft, contention or refusal line in any of them. Since moved: the
  tagger on glucose is pinned on the RTX 5090, the 5080 carries none (LTX
  does not fit that card resident beside it).
  Run again on a9b2e106 (2026-10-09, four audit rounds later: a failed load
  keeps its seat, a load in progress is a state of the seat): tags alone 120
  of 120, tags beside SDXL on the RTX 5090 150 of 150, round trip median 72
  ms, 90th percentile 143 ms over 309 tag jobs (the test bot's among them).
  NOT run on that build: the
  exception (the tagger is on the 5090 now, and no training job that needs
  that card whole can be made up without displacing production), and a load
  that fails (nothing makes one fail short of a code change).
- 2026-10-08, the option rounds of 95, RTX 5090 on glucose: SDXL character
  1,640 steps in 260-336 s on a freshly started burrow and 462-480 s on one
  that had used its captured-graph allowance (83); Anima character with the
  text encoder 632-811 s (13 epochs, one to three resolutions); Anima
  without it, 2 epochs, 151-226 s. Every run exported and passed the loader
  round trip. `[training] kernel_check = 6` was on for all of them: 141
  `loss kernels` lines over every loss kind, input and target identical to
  the operator expressions, loss within 1.0e-7, gradient identical in 125,
  within 2.9e-7 in 6 (fp32 rounding) and within 6.7e-4 of the reference's
  peak in 10, all SDXL (a half-precision gradient: one unit in the last
  place at the peak is 9.8e-4). The setting is off again.

---

## 9. Redesign of 2026-10-09: a training run is a queue job

Agreed with the owner in one long discussion on 2026-10-09. **Nothing in this
section is built unless §9.13 says so.** It is the current design; where §3,
§4 and §8 disagreed they have been cut back and point here. It also records
decisions from that discussion that are not about training (§9.10), in this
file on the owner's instruction.

### 9.0 What was wrong

The trainer (§8) works. How the bot reaches it was built as a side channel,
and every part of that is replaced:

- The bot's trainer opened **its own WebSocket** to a burrow, beside the
  normal burrow connection, and sent the dataset by a separate **HTTP
  upload** of one container file.
- It found a card by **claiming and being refused** ("every training card is
  busy"), then slept 5 to 30 s and tried again, for up to six hours. Owner:
  "this was never acceptable". **Sleeps are not allowed.**
- **The burrow picked the card** and decided when it was free. The bot's
  scheduler knew nothing of training: not that a card was taken, not the
  image or video backlog.
- Runs had made-up ids (`lt189a1`, `…r3`), so nothing that keys on the queue
  id (stage timing, re-attach after a restart, the orphan check) applied.
  Every stage timing record a training run sent was dropped.
- The bot **deleted** earlier LoRAs when a job was trained again or removed.

### 9.1 Owner rulings (2026-10-09, his words where quoted)

1. Training is sorted "into the full queue… treat the training job like ANY
   OTHER JOB, sorting it by user's paid priority level". "Internally, they
   should be managed as ONE queue." "The new training job gets its own
   timeslot."
2. "The bot must NOT send [work] until the burrow can accept it
   IMMEDIATELY." "Let the bot make all decisions." "Jobs CANNOT be assigned
   until a burrow is ready to run it (with the exception of the few
   overprovision slots…)."
3. Image jobs do not hold up training: "Re: SDXL, we don't care about that";
   "Images have plenty of small cards to route to."
4. A started run is not paused by the scheduler. (Yielding to video every few
   minutes was discussed and shelved: "Lets actually hold back on this
   stop-and-run-video idea.")
5. "The idea is that LORA training can run overnight, during the off-peak
   hours when our GPUs are idle."
6. "One queue ID per job. If a job is altered/continued, it gets a new
   'queue' entry and thus a new queue id. We never wake back up completed
   queue items, EVER."
7. "CANCELLED means 'stop trying'; resumable errors should use the PENDING or
   … ERROR states."
8. "We should be keeping every epoch in the bot's lora repository anyway.
   REGARDLESS OF THE USER'S CHOICES." (No wording about this goes into any
   user-facing text for now.)
9. Optimizer state: "probably best to throw this away instead of trying to
   save it. Resume the best you can."
10. "Don't make up alphanumeric ids like 'lt189a1'; use an auto-incrementing
    integer ID in the training tables. You can freely destroy all existing
    training rows on the test bot and re-invent the schema."
11. "The card must not be allowed to be reserved but idle." Disk work is
    "recorded as its own stage to cover that gap… One stage per file
    read/written."
12. On a bot restart, "if the burrow finished or still has the job, there's
    NO reason to discard it" (all job types).
13. Telegram: "DO message them when the training job STARTS, and then start
    updating the progress by editing that single message." "At most one edit
    per 8 seconds for status updates, and ONLY if the message/status has
    changed." "Don't try to make any time estimate."
14. "For now run training only on the 5080."
15. The trainer "needs to have all the features AND THEN SOME of civitai's
    best trainers". Not met; set aside as its own work (§9.12).

### 9.2 One queue

- **A training run is a row of `queue`, type `TRAIN`.** It is sorted by the
  dispatch pass exactly like any other job: band (admin, forced, normal),
  then tier (premium before free), then the time it was queued.
- **Its place is taken at the Start command.** Videos already waiting then
  are older and go first; videos that arrive later are behind it. No special
  "is a video waiting" test exists or is needed.
- **Jobs compete only for the same opening.** A video kind the training card
  does not serve (H3 on glucose's 5080) is never ahead of a training job for
  that card. Images never hold up training.
- **Parent and children.** The queue learns that a job may wait for others
  (`queue.parent_id`). A run's background removals (masks) are its children:
  they run under their own limit (source `TRAINING`: 1 free, 3 premium, 5
  administrator at a time), the parent is not dispatchable while any is
  unfinished, and becomes dispatchable, with its original place, when the
  last one finishes. A child that fails for good fails the parent with that
  reason; cancelling the parent cancels its children. This replaces the
  trainer's own polling of its removals.
- **One row per run.** Start, "Train again", "Continue", a resume after a
  pause: each is a new row and a new id. A row that reached `FINISHED` or
  `CANCELLED` is never touched again. An interrupted run still being retried
  is the same row.
- **Statuses.** Waiting: `PENDING`. Training: `PROCESSING`. A fault that will
  be retried: `ERROR`, with a retry, like any job. Done: `FINISHED`. Stopped
  for good (cancelled while queued, paused by the user, failed for good):
  `CANCELLED`. The queue row's status is the truth for scheduling; the run's
  own record (§9.6) says which of those endings it was.
- **Budgets.**
  - "Waited too long, go ahead of fresher work" for a training job: 6 hours
    premium, 12 hours free (two settings). Ordinary jobs keep theirs.
  - The "unplaceable" rule (no online burrow can run this at all): raised to
    **one hour for every job**, **three days for training**. Its hard cap of
    one hour in the code goes.
  - After the bot has assigned a run to a burrow it must be processing within
    **three minutes**, or it is a fault: `ERROR`, retried.
  - The retry counter that cancels a job after too many errors counts, for
    training, only attempts that made no progress; it resets whenever a new
    epoch is saved.
  - No six-hour "no card came free" failure: a training job waits in the
    queue until served.
- **Cancel, Pause, Delete.**
  - *Cancel*: only while queued (the web page). Nothing was trained.
  - *Pause*: once training has started. Training stops at the current step,
    the LoRA as it stands is written and pushed like an epoch's and becomes
    the run's result (marked stopped at step N of M), earlier epochs stay
    available, the card is freed, the row goes `CANCELLED`. Resuming is on
    the web page only and is a new run (new row, new place in line) that
    starts from the paused LoRA.
  - *Delete*: web page only. The job leaves the user's view; the bot keeps
    the files (§9.4).
  - `/cancel` never touches a training job, queued or running, nor its
    children (the children: built 2026-10-09).
- A run that fails for a reason not the user's leaves its pushed epochs to
  the user, as a pause does.

### 9.3 The bot decides; the burrow advertises

- **The burrow says, per card, that it can start a training run now**, in the
  same per-card openings it already reports for image and video work
  (`slot_openings` / the readiness advert): the training capability appears
  in a card's opening when that card is online, is not training, and is not
  running or holding a video. **Image jobs on the card do not count.**
- **The bot assigns a training row only against such an opening**, in the
  ordinary dispatch pass, in queue order. No trial claims.
- **From the assignment on, the bot sends that card no new image work**; the
  burrow lets the image jobs already there finish. (Reserve-then-assign as a
  separate step was considered and is not needed once images are ignored.)
- The burrow reports a card held by training as such, so the bot's capacity
  figures for that burrow stay honest.
- **The run's job id on the burrow is its queue id**, so the running-jobs
  list in the welcome and status frames, the unacknowledged-results list and
  the orphan check all cover training with no special case.
- **Everything goes over the bot's one normal connection to the burrow.** The
  trainer's own socket and the HTTP dataset route go.
- **No sleeps anywhere.** The trainer waits for the scheduler to dispatch its
  row and for frames from the burrow. The other timed waits in the trainer go
  the same way (the mask step polls its removals every half second today; the
  parent/child relation replaces that).
- **The burrow picker is gone from the trainer page** (built, bot
  `d9f574a7`): which burrow trains a job is the bot's to decide.
- Training runs on glucose's 5080 only for now (ruling 14; glucose's
  `conf/foxburrow.ini` says how to give it back to the 5090).

### 9.4 Pictures, results, and what is kept

- **Pictures travel one by one over the burrow connection, each named by its
  content hash**, like an input image. The claim lists the hashes with their
  captions (and repeats, regularisation flag); the burrow answers with the
  hashes it does not hold; the bot sends only those. A second run, a resumed
  run or a variant with a few pictures changed sends only what is new.
  (Measured 2026-10-09: 117 MB for a 41-picture masked set, about two seconds
  on the LAN, so sending at dispatch is fine; six variants of one dataset
  each re-sent everything under the container scheme.)
- The burrow tags the pictures it holds with the **training job id**, for
  housekeeping only (drop them when the job is deleted or long unused). The
  job id does not identify a picture; its hash does.
- **Masks stay as built on 2026-10-09** (bot `c65178e2`…`659544e7`, burrow
  `18b0b95a`, `199b23af`): "Learn the subject, not the background" has each
  picture's background removed as an ordinary queue job that any burrow
  serves, and what is left goes to the training burrow as the picture's alpha
  channel (`mask.source: alpha`). The burrow that trains makes no mask. What
  changes is only that those jobs become the run's children (§9.2).
- **The burrow pushes; the bot never fetches.** Progress, previews, every
  epoch's LoRA file and the result are sent by the burrow as they are made.
  (As built, epoch LoRAs stay on the burrow and only their hashes are
  announced; the final result alone is pushed.)
- **A LoRA at every epoch, whatever the request says**, and at a pause.
- **The bot keeps every one of them**, in a private part of the LoRA store it
  already maintains, by hash, with a row per file beside the other training
  data. Deleting a job or training it again only hides things from the user
  and lets the burrow drop its copy. The sweep that deleted earlier LoRAs
  from the bot's disk goes. No retention limit for now. (About 84 MB per
  epoch at rank 16: under a gigabyte per ten-epoch run.)
- A LoRA is usable by its hash as soon as the burrow has saved it, on the
  burrow that trained it (§8.1 item 77).

### 9.5 Faults, restarts, resume

- **A burrow that cannot be reached:**

  | Job | While unreachable | It comes back and still has the job | It comes back without it |
  |---|---|---|---|
  | Image (SDXL, Anima) | re-queued at once to another burrow | the late result is dropped | n/a |
  | Video | held up to 4 minutes | kept; result collected | re-queued at once |
  | Training | held 10 minutes as that burrow's own | re-attached, or resumed from its disk | resumed from the last epoch |

  The wait lasts only as long as the uncertainty: a burrow that reconnects
  says at once what it is running and what it finished.
- **A burrow that is shut down on purpose says so** as it stops ("these jobs
  are abandoned"), and then nothing waits, videos included.
- **Ten minutes "hot".** While its burrow is away, a training run stays that
  burrow's. If the burrow is back within ten minutes the run is the first
  thing it does on that card, ahead of anything waiting, resuming from its
  own state on disk, exactly (optimizer included; this exists and was
  exercised on 2026-10-09: one run through four bot restarts, each time
  continuing from the step it stopped at, all checkpoints delivered). After
  ten minutes the run goes back into the queue at its original place and any
  burrow may take it.
- **Resume anywhere else: from the last epoch's LoRA**, which the bot holds,
  plus a few numbers kept with the run (step, epoch, position in the
  learning-rate schedule, the seed that orders the pictures, and for the
  self-tuning optimizers their learned step size). **The optimizer's moments
  are not stored anywhere**; it starts cold, with the learning rate ramped
  back up over a short stretch. Up to one epoch of work is repeated. Not
  pinned to a card: nothing in what is kept depends on the card.
  - To measure before calling it good: one run interrupted mid-way and
    resumed from the epoch LoRA, against the same run uninterrupted.
  - A move between two burrows cannot be tested while only glucose trains;
    the mechanism is tested by forcing a from-LoRA resume on glucose.
- **A bot restart discards nothing** (see §9.10 for all job types). For
  training: the bot re-attaches to a run that is still going. Today it tells
  the burrow to stop the run and resumes it, about a minute and a half each
  time (measured: a 650 s run took 1,087 s through four restarts).
- **Nothing else may end a training run.** Each of these gets an explicit
  rule for type `TRAIN` and a deliberate test: the stuck-processing reaper,
  the unplaceable rule, the retry counter, `/cancel`, the startup sweep of
  old rows, the trainer's own timers.

### 9.6 Schema

Follow FoxDB's conventions (`[DbColumn]` on the class, enums stored by name,
`SaveObjectAsync` / `LoadObject`); no hand-rolled SQL for mapped objects. Every
column carries a comment. Each change on the test database first; each on
production only on the owner's go, with its lock risk stated (appending an
ENUM value and adding a nullable column are both instant; no index is added
to the 33-million-row `queue`).

- `queue.type`: add `TRAIN`.
- `queue.parent_id` (nullable): the job this one must finish before. No
  index: the scheduler holds the relation in memory, and restart recovery
  finds the few live rows by user and status.
- `queue.training_job_id` (nullable): the training job a `TRAIN` row is a run
  of. Only the training row carries it; its children reach the job through
  their parent.
- `queue_stages.stage`: add `TRAIN`, `TRAIN_PREP`, and the kinds for a run's
  disk work (§9.7). Neither database has any of them today.
- **The training tables are redesigned from scratch** (ruling 10; the test
  bot's rows may be destroyed; production's are empty but for
  `lora_training_validations`, created 2026-10-09). All ids are
  auto-increment integers. Sketch:
  - *jobs*: the user's project (owner, name, settings).
  - *images*: a job's pictures, with captions.
  - *runs* (new): one row per run. The job, **the queue row (so job ↔ run ↔
    queue row are linked both ways)**, what it was started with, which run or
    LoRA it continues, how it ended (finished, paused, cancelled, failed),
    the step and epoch it reached, the burrow and card, and what a resume
    needs (§9.5). Free-text ending, so "Paused" needs no schema change later.
  - *checkpoints*: every epoch's LoRA and the result, per run, by hash.
  - *previews*, *validation figures*: per run and epoch.
- `queue.source = 'TRAINING'` exists on both databases since 2026-10-09.

### 9.7 Accounting: every stage, every device

How it works today (read 2026-10-09): for every stage that runs on a card the
burrow sends a `stage_timing` record; the bot stores one `queue_stages` row,
keyed by queue id, with the stage kind, model, burrow, exact card, start and
end, pure compute time, and separately load time, memory waits and time
sharing the card. Energy is per device: GPU energy and the card's power cap
on card rows; CPU energy and the CPU's cap on every row; a stage that used no
card is recorded with device "CPU" and no GPU figures. Component loads are
their own rows.

For training:

- **Every training stage gets a row.** Card stages already send records
  (picture and caption encoding, each segment, each preview and its decode);
  they are stored once the run has a queue id and the stage kinds exist.
- **Off-card stages send none today and must**: dataset preparation, each
  epoch's save, the final export. The burrow leaves prep stages out because
  for image jobs their work is covered by component-load rows; for training
  it is not. They are CPU-device rows with CPU energy.
- **One row per file read or written**: each model component, each state
  write, each LoRA, each preview picture, the export. For the dataset
  pictures, which are decoded together across all cores, one row for the
  batch carrying the count, the bytes and the CPU time and energy.
- **A segment is one row** (half a minute to three minutes), not a row per
  step.
- **Background disk work overlaps card work in time.** Different devices, so
  the CPU row and the GPU row each carry their own energy and nothing is
  counted twice.
- A run that moves keeps its queue id; each row names the burrow and card it
  ran on.
- **The card is never reserved but idle** (ruling 11): from taking the card to
  releasing it, every instant is covered by a stage. The burrow checks this
  itself: while a run holds a card and none of its stages is active for more
  than a fraction of a second, it logs a warning with the duration and what
  came before and after.
- The timers on the queue row (added, queued, assigned, ended) are written as
  for any job. With stages and timers right, a paused run being `CANCELLED`
  loses nothing: what it used is on record whatever its status.
- **Acceptance:** on a real run, the stages cover 100 % of the interval the
  card was held, and their sum agrees with the burrow's own log.

### 9.8 Time lost today, and the fixes

One run measured second by second (2026-10-09, 130 pictures, 2,600 steps, the
5080; 623 s on the burrow):

| What | Seconds | Card working? |
|---|---|---|
| Training steps | 447 | yes |
| Loading the base model, decoding the pictures | 14 | no (disk, one CPU core) |
| Waiting for the card after the claim was accepted | about 33 | no |
| Encoding pictures and captions before the first step | about 20 | yes |
| Previews (six rounds of three) | about 70 | yes, not training |
| Saving each epoch's LoRA: write, verify, hash, announce | about 15 | no |
| Re-planning and hand-offs between stages | about 20 | mostly no |

To fix (previews stay as they are: owner, "Previews are fine"):

1. **No wait for the card.** The burrow went on placing image jobs on the
   card for 40 s after accepting the run. Under §9.3 the bot stops sending
   them at assignment; the burrow must also stop placing them at once.
2. **Epoch saves in the background.** Take a copy of the LoRA in memory at
   the epoch's boundary; training goes on while the copy is written,
   verified, hashed and pushed. Today training waits 3 to 4 s per epoch.
3. **The burrow's state writes in the background**, the same way.
4. **Decode the pictures on every core**, not one after another.
5. **Read the model's components in parallel**, and beside the decoding:
   neither needs the other.
6. **Start encoding pictures as soon as the VAE is loaded**, while the main
   network is still being read; encode the size groups in larger batches.

Expected: about 50 s of that run, 8 %.

### 9.9 Messages

- **Telegram**, to the user's private chat with the bot (a run is started
  from the web page; if the bot cannot write there the run goes on silently):
  - nothing while the run waits in the queue, and no guess at when it starts;
  - one message when training **starts**, then that same message edited:
    step and total, epoch, percent. **No time estimate of any kind** (a run
    may move to a slower card, and how much a tier is throttled is not to be
    readable from it);
  - changes of state in that message: paused (and why), resumed, failed with
    the reason, finished. The finished and paused texts give the trigger word
    and the `<lora:…>` tag;
  - a **Pause** button while training. No Cancel and no Resume button there;
  - **at most one edit per 8 seconds per message, and only when the text has
    changed.** What that needs is held in memory only and removed when the
    run finishes, fails or is cancelled.
- **Previews go to the web page only.**
- **Web status updates** are sent at once; bursts are coalesced to about one
  per 200 ms per job where that is cheap (one small timer per active job,
  gone with the job).
- New user-facing strings exist in all five languages.

### 9.10 Decided in the same discussion, for every job type

1. **One set of functions answers "can the fleet, or this burrow, run this
   job at this size"**, used by job creation (`FoxGenerate`), the dispatch
   pass, the waiting message and the unplaceable rule. Today those are four
   pieces of logic; creation checks only fixed limits (per-tier maximum edge,
   2048×2048), not what the burrows report. A size no burrow has ever
   advertised for that family is refused at creation; the last-known figures
   stand in for a burrow that is briefly offline; with nothing ever
   advertised the job is accepted and waits.
2. **The unplaceable rule waits an hour** (three days for training), §9.2.
   "IF burrows go down in JUST THE WRONG WAY and the job NOW can't be
   completed… presumably I'll fix the burrow in an hour or the job will be
   cancelled."
3. **The message for a job waiting on a worker** (owner's text):

   > This task is waiting for a compatible worker, and will resume as soon as
   > one is available.
   >
   > If no suitable worker appears within [time remaining] it will be
   > cancelled automatically, or you can cancel it now.
   >
   > This is usually a temporary failure.

   With the existing Cancel button. Shown only after the job has been
   unplaceable for a steady 30 seconds, and taken back only after it has been
   placeable for a steady stretch (today the text flips with every blink of a
   burrow). The remaining time is shown in coarse steps. The 8-second,
   changed-only rule of §9.9 applies: today the status pass re-sends an
   unchanged text every time and relies on Telegram rejecting it, and sleeps
   half a second between edits. Both go.
4. **A bot restart re-attaches** (ruling 12). The burrow already keeps a
   dropped connection's jobs running, lists what it is running in its welcome
   and status frames, and keeps finished results it has not been told were
   received. The bot ignores all of that at startup: it resets every
   processing row without a saved result to pending and runs it again, then
   drops the burrow's original result as an unknown job. Instead: read each
   burrow's lists on reconnect, collect what finished, stay attached to what
   is running, re-queue only the rest. No timers are needed for this case.
   The existing guard against delivering a result twice must hold for an
   adopted job.
5. **A burrow keeps a result nobody has collected for 5 minutes** (120 s
   today), enough to cover the video window of §9.5.
6. **The burrow-unreachable rules of §9.5** apply to image and video jobs as
   written there.

### 9.11 What exists from 2026-10-09 and stays

- Masks made by the bot through the queue; the burrow-made mask stage is
  deleted (§9.4).
- Queue source `TRAINING` with its own limit of 1/3/5, outside the user's
  queue limit, the wait estimate, the usage notice, `/cancel` and the admin
  status message; held, not failed, when no burrow can take it; never in the
  admin band; its wait counted from its turn within its run (bot `9f302162`,
  `a4299817`, `ea4daf82`).
- A background removal's input larger than the burrow's input limit is
  scaled to fit (bot `5c804dc0`).
- Auto-tag captions keep only tags the tagger gives 0.8 or more (it had no
  threshold at all); a warning on the page for a learning rate far from the
  recommended one; negative seeds refused (bot `9ce2bca1`).
- A second resolution (1024 + 768) by default for an SDXL character (bot
  `cf582b51`…`e9e0815a`).
- Web thumbnails draw transparency as a checkerboard (bot `350f913d`).
- The trainer's job list: running jobs first, then by last change.
- Validation loss recorded and shown.
- Timings on the 5080 (2026-10-09, page defaults): SDXL character 367 s and
  398 s, style 560 s, concept 466 s; Anima character with the text encoder
  1,356 s, style 1,549 s, concept 1,273 s.

### 9.12 Set aside

- **Trainer quality against the state of the art** (ruling 15). Not met and
  not claimed. Known gaps: two model families only (SDXL, Anima); tag
  captions only, no natural-language captioning; the recommended settings
  rest on one or two datasets each; no proper comparison of ranks, adapter
  types and text-encoder training on good datasets (today's rank-32 run on a
  poor dataset scored the same as rank 16 and proves little); no recent
  feature-by-feature audit against CivitAI's trainers. To do, as its own
  work: that audit, then each gap, then the settings comparison.
- The Raww test LoRA (test-bot jobs 189 to 196): limited by its source
  pictures, not by settings; to be redone from the film when it is available.

### 9.13 Order of building

Each piece tested before the next; each production schema change on the
owner's go.

- **(a) Training as a queue job:** the `TRAIN` type, `parent_id`,
  `training_job_id`, the redesigned training tables; parent and children;
  the burrow's training opening and the bot assigning against it; the claim,
  pictures by hash and all of the burrow's reports over the normal
  connection; the Telegram and web messages; the budgets and exemptions of
  §9.2; stage rows and the fixes of §9.7 and §9.8.
- **(b) State:** every epoch pushed and kept; pause; resume from the last
  epoch on any burrow; ten minutes hot.
- **(c) Every job type:** the shared "can this run at this size" functions;
  re-attach after a bot restart; the burrow-unreachable rules and the
  shutdown notice; the one-hour unplaceable rule; the waiting message.

### 9.14 Built (kept current)

2026-10-09, burrow `948bf0cf` `4304dbc5` `84bdea80`, bot `1bf9db92`
`370048f5` `050740d2`. On the test bot and glucose only. **Production has
none of the schema** (the queue columns, `TRAIN`, `lora_training_runs`, the
run-keyed training tables): no bot build from `1bf9db92` on may be started
against production before that DDL is run.

Built and seen working once (a short run from the page, started and
cancelled; no whole run yet, on the owner's instruction to test only briefly
while building):

- (a) A run is a `queue` row of type `TRAIN` (source `TRAINING`), with
  `lora_training_runs` linking job, run and queue row; job rows hold only the
  project. Children by `queue.parent_id`; the scheduler holds the run until
  they finish. The burrow says per card which training could start now
  (`readiness[].train_caps`, `train_lane`) and which video kinds the card
  serves (`video_caps`); the bot assigns only against that, names the lane in
  the claim, and holds a run back from a card for an older waiting video that
  card could run. Pictures by hash over the websocket
  (`train_pictures_check`, `train_picture`), only the missing ones; the claim
  lists them. Reports (progress, previews, epoch LoRAs, validation, result)
  arrive on the bot's one connection by the run's queue id. The trainer's own
  socket, the HTTP dataset upload from the bot, trial claims and every sleep
  are gone from the bot. Budgets: forced after 6 h / 12 h; three days
  unplaceable for training; three minutes from assignment to training;
  retries count only between saved epochs; twenty minutes of silence before a
  run counts as stuck. One Telegram message per run with the 8-second rule.
  Stage rows: the card stages are stored now (they have a queue id), and the
  file work has rows of its own (`TRAIN_DECODE`, `TRAIN_SAVE`,
  `TRAIN_STATE`, `TRAIN_EXPORT`). Pictures are decoded on every core
  (20 pictures: 161 ms).
- (b) A LoRA at every epoch, saved beside the training (the segment does not
  stop; the state file is written the same way). Each is taken by the bot at
  once and kept. Pause (page and Telegram button); Resume is a new run from
  the paused LoRA. Ten minutes "hot": an interrupted run goes back to its
  burrow first, with `resume.if_any`.

Deviations from the text above, to be put to the owner:

- **Large files are announced by push and collected by the bot**, not sent
  through the websocket: a LoRA is 84 MB at rank 16 and several hundred at
  higher ranks, the burrow's websocket hands anything over 64 MiB to its
  retained-result route by design, and one such frame would hold up every
  other frame of the connection (heartbeats included). So: the result uses
  the standard result transport (websocket up to 64 MiB, the retained-result
  fetch above), and an epoch's LoRA is fetched from the burrow's private-LoRA
  route the moment its `train_checkpoint` frame arrives. Nothing is fetched
  later or on demand.
- A run's own row has source `TRAINING`, so an administrator's run ranks as a
  premium one (as its children do) rather than in the admin band.
- (The old trainer protocol was first kept on the burrow "because
  production's bot speaks it". Owner, 2026-10-10: "prod does not run training
  jobs. Remove all legacy support immediately." Removed in burrow `70b5ad97`:
  the dataset container and its HTTP routes, a resume of another job's state,
  the refusal for want of a state, and the client tool that spoke it. A
  training claim lists its pictures and nothing else.)

Added later the same day (burrow `3132d52b` `5bc73c72` `970b2a7c`
`98bc877e`, bot `824fbbd7` … `43c1b1f7`):

- (b) **Going on from the last epoch on any burrow.** A claim names the last
  epoch's LoRA the bot holds and the step it was saved at (`init_lora`,
  `start: {step, ramp_steps}`); a burrow with the run's own state continues
  from that, exactly, and any other starts from the LoRA with a cold
  optimizer and the learning rate ramped up. The bot sends the LoRA to a
  burrow that lacks it (`PUT /api/v1/loras/private/<sha256>`). Not yet
  exercised between two burrows (only glucose trains), and the comparison
  against an uninterrupted run (§9.5) has not been made.
- **Pause** frees the card at once: the LoRA as it stands is written beside,
  and its announcement reaches the bot after the job has ended. The Telegram
  message loses its button and says "pausing" the moment it is pressed.
- **A run's Telegram message is on its queue row** (`queue.msg_id`), so a
  run found again after a bot restart edits it instead of sending another.
  It goes to the user's private chat only, and where it landed is checked.
- **Bot restart in the middle of a run**: seen working. The run is found
  again, claimed on its burrow (which never stopped), and the epochs the
  burrow saved meanwhile are announced again straight after the claim and
  taken. (Two faults found doing this and fixed: the bot did not listen to a
  burrow it was only just claiming on, and the card named in a claim was
  part of the request's identity, so a run claimed again without one could
  not have continued from its saved state.)
- (c) **One answer to "can this run here"** (bot `FoxPlacement`): what a job
  needs of a burrow and what a burrow or the fleet lacks for it, asked by
  the dispatch pass, the unplaceable rule, the waiting message and job
  creation. A size no burrow takes is refused when the job is made; what a
  burrow last said stands in for it while it is away.
- (c) **The unplaceable rule waits an hour** (`DispatchStructuralFailSec`
  3600); training three days.
- (c) **The waiting message**, in the owner's words, after a steady 30 s
  without a worker and taken back after a steady 30 s with one; time left in
  coarse steps. The status pass sends a message only when its text changed
  and no longer sleeps between edits.
- (c) **Re-attach for every job type.** A job that was running when the bot
  restarted is held for its burrow until the burrow says what it has
  (running jobs and `kept_results`, in the welcome and every status frame);
  one it has is claimed there again (kept running, or its kept result
  delivered again), one it lacks is placed afresh, and a burrow that cannot
  be reached ends the hold. The burrow does not count such a claim against
  the room the job already occupies.
- (c) **Burrow unreachable.** Pictures go elsewhere at once (as before). A
  video is held four minutes for a burrow that fell silent
  (`VideoHeldForBurrowSeconds`) and kept if the burrow is back with it. A
  burrow that is stopped says so first (`shutting_down`), and then nothing
  is held for it, a training run included.
- (c) A burrow keeps an uncollected result for 5 minutes
  (`metadata_ttl_seconds` 300).

Third pass, the same night (burrow `b4cb9b7c` `85666ae2`, bot `932db84b`
`ea419584` `6bc0ec2f`):

- **Preview pictures have file rows** (`TRAIN_PREVIEW`), and **the burrow
  checks its own card for idle gaps**: a run's stages, on the card and beside
  it, are watched, and when none has been under way for more than half a
  second the next one logs how long and between which two (§9.7).
- **Web push of status**: the bot tells the user's open trainer pages the
  moment a job changes (`LoraTraining:Changed`), bursts about five times a
  second; the page's own timer is ten seconds and only covers a lost
  connection (§9.9).
- **A burrow restart in the middle of a run**: seen working. The burrow says
  it is shutting down, the run goes back into the queue, and when the burrow
  is back the run continues from its saved state at the exact step (the first
  step after it had the same loss to five digits as in the run before). The
  list of the LoRAs a run saved is kept beside its state (`saved.json`) and
  said again on that claim, so the epoch written as the burrow went down
  reaches the bot.
- **Re-attach with a picture job**: seen working. The bot was killed while a
  picture was being made; the burrow finished it alone and kept it; the bot,
  started again twenty seconds later, held the job for its burrow, claimed it
  there and was handed the kept result. Nothing ran twice.
- **A claim for a job the burrow already has** is taken up before anything
  of the claim is checked (`WorkQueue::reclaim`): no model, payload or
  capacity check can refuse the collection of a kept result.
- **Going on from an epoch's LoRA, corrected.** The optimizer's own clock
  counts from the step the run goes on from (its moments are empty there);
  fed the schedule's step, the first updates came out several times too
  large (AdamW) or never settled (ADOPT). Prodigy's learned step size
  travels in the epoch LoRA's metadata. The schedule-free optimizers'
  averaging starts afresh, as a cold start does. A state on a burrow that is
  older than where the run had got to elsewhere is not gone on from. The
  comparison against an uninterrupted run (§9.5) is still to be made.
- Every claim names the LoRA the run was started from (`origin_lora`), which
  is what the burrow knows the run by.
- The hold of a job that was running at a bot restart ends after a minute at
  the latest (`RestartHeldForBurrowSeconds`). A video is held only for a
  burrow whose daemon says when it shuts down (the fleet's older daemons do
  not, and a restart of one would otherwise cost its videos minutes).
- A size is refused at creation only when every enabled burrow is known to
  the bot and none takes it.

After midnight (burrow `9ea19c32` `b97562ae`, bot `3d07cb4c` `fa6f6f69`):

- **A masked run through its children**: seen working (twenty background
  removals as child jobs, the run held until they were done, then trained).
- **A run's pictures are made in parallel and ahead**: as soon as its
  children are done, half the cores at a time, once per run. They were made
  one after another at the moment a card had come free (eleven seconds for
  twenty masked pictures; a very large set would have run past the
  assignment's three minutes).
- **The first segment's plan is built while the stages before it run**
  (burrow `55d51b88`), from the moment the job's preparation has made its
  state. The idle check's first finding: 3 to 4 s of idle card at the start
  of every run and continuation, the segment's plan being replayed only once
  the segment was ready (later segments were already planned ahead). Seen
  after the change: the plan built on a plan worker during the caching
  stages, and no idle warning for the run. (A first attempt asked for it
  from the job's first stage on, before the state existed; the last audit
  caught that it gained nothing and could, with unlucky timing, have left a
  segment with "no plan" for good. It was live on glucose for about twenty
  minutes of test runs.)
- A run is offered to a burrow only once its pictures are made, and a set
  that cannot be made ends the run at once (bot `4f4baa23`).
- Three rounds of adversarial audits of everything above, all findings fixed
  (burrow `85666ae2` `b97562ae` `55d51b88` `075715f3`, bot `6bc0ec2f`
  `fa6f6f69` `4f4baa23`).
  The ones that changed behaviour: the optimizer clock (above); a burrow's
  "no limit" during warm-up no longer wipes the size limit it had said; the
  saved-LoRA list is read only by a job that really continues the state it
  stands beside; the start ramp is kept in the run's state; a run's message
  that its user deleted is replaced by a new one; pushes to the page also
  reach an administrator who has someone else's job open.
- **One Telegram message per queue id** (owner, during the tests: "this is
  the correct behavior"): every run of a job, a resume included, is a new
  row and has its own message.

The trainer page, 2026-10-10 (bot `5ec0a85a` `d20d675a` `7a94d509`; owner:
"this isn't acceptable. Use the websocket", then "Test it. Completely."):

- **The page reads nothing on a timer.** `LoraTraining:Changed` carries what
  the list shows of a job (status, pausing, step, total), so a list line is
  rewritten in place from the frame; the open job is read on that frame; the
  list is read again only when a job changes status or is new, renamed or
  removed (`Listed`); both are read once when the connection is made anew.
- **Two pages on one job.** A page saves only the settings its user changed
  (`Patch`, `Removed`), every edit of a job's form (settings, pictures,
  captions) is told to the other pages that show it (`Form`, with `Own` for
  the page that made it), and they show it. Before this a page with an older
  copy put back everything another page had changed (a job's preview prompts
  were lost that way during the tests).
- **A page names its scripts and stylesheets by their versions**
  (`js/x.js?v=size-time`, added by the bot as it serves any `.html`). The
  cache in front of the site tells browsers to keep `.js`/`.css` four hours,
  whatever the bot says, so a browser ran an old script against the new page
  after a release.
- Tested in a real browser with two tabs and a second account
  (`~/dev/tmp/trainer-test/`: `live.sh`, `checks.sh`, `finish.sh`,
  `edits.sh`, `others.sh`), every websocket frame recorded: an idle page
  sends only its keep-alive; a run is followed step by step in a tab that
  only watches, through "Pausing" to its end and through a whole run to
  "Finished"; a dropped connection catches up; the list line is not rebuilt
  while a run only advances; the log keeps its scroll; another user's page is
  sent nothing of the run, and an administrator sees another user's job
  appear, change and go. Not pressed: the Pause button in Telegram with the
  page open (it calls the same function as the page's Pause, which was).

Left as they are, on purpose:

- **No job-id tags on the burrow's pictures** (§9.4). The burrow already
  drops a picture that no claim has listed for its retention time, which is
  the "long unused" half; nothing tells it that a job was deleted.
- **The half-second pause after each queue-status edit stays** (bot
  `24f92b26`). §9.10 item 3 had it go, and it was taken out for a few hours;
  owner, 2026-10-10: "the bot has per user and also global rate limits. You
  can't edit more than about 3 messages per second… Just put the sleep back."
  What did go for good is the re-sending of unchanged text.

Not built yet: parallel component reads and early encoding (§9.8 items 5 and
6). Not yet tested: a masked run through its children; the video rules with
a real video; a run moved between two burrows.
