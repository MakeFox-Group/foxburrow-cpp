# SDXL UNet CUDA graphs that keep the allocator's budget exact

Status: **not worth building: step 0 measured, 2026-10-28.** Nothing below is implemented. Keep this design
for a future card or workload where step 0 comes out differently.

**Measured on maltose, 2026-10-28** (production traffic plus the canonical set's SDXL jobs, on the gpu-unlocked
4070 Ti and 4070 SUPERs and on the 5070s):

1. **Native CUPTI trace** (`server.kernel_profile_path`, 1.32 M kernel records, 0 dropped):
   - inside 15 SDXL base-denoise compute windows, 67.7 s in all, the GPU was busy 98.1 % of the time;
   - per-card idle medians were 1.0-2.7 %, and 4.7 % on small images;
   - gaps under 10 µs (what a graph replay removes) were 0.8 % of denoise time;
   - nearly half the idle time was host pauses of more than 1 ms between steps, which a graph of the UNet
     step leaves in place.
2. **Clock test**, Chewy (4070 SUPER) locked at 1260 MHz (about half) for 5 minutes of production-shaped load:
   - Chewy: 279 ms per step-megapixel, against 175-181 on the other 4070 SUPERs in the same window, and
     its own 167-169 at full clock;
   - so halving the clock made it 1.6-1.7× slower. A launch-bound step would barely move. The part
     that doesn't scale is memory-bound kernels (the memory clock was not locked), since the trace shows
     the GPU busy.

Graphs would gain at most about 1-2 % of SDXL denoise time, against the allocator risks in section 2.

## Why

SDXL denoise launches every UNet kernel eagerly, thousands per step, through libtorch. If the card waits
on the CPU between launches, capturing one step as a CUDA graph and replaying it would remove that wait.
CUDA graphs already run in training, LTX and the Gemma 4 LLM, but not in SDXL inference.

The owner's concern is real: graphs have broken the allocator's budgeting before (section 2). This design
keeps a kept-between-jobs SDXL graph inside the budget: every byte it holds is computed or measured,
charged, and released together with the model it belongs to.

## 0. Gate: measure before building anything

Graphs only help if the GPU is idle waiting for launches. The 2026-09-18 kernel timeline (2048 px, four
lanes on a 5090) found denoise windows 97-99.9 % covered by kernels and concluded graphs "cannot be
justified as the primary fix" (`docs/performance/SDXL_20260917.md:341-357`). That measurement had lanes
filling each other's gaps. The gpu-unlock trial (2026-10-28) also showed 25-41 % gains on maltose's Ada
cards from tensor throughput alone, so a large part of each step is GPU arithmetic.

Measure, with the daemon's own `kernel_profile_path` diagnostic, on a card that is not serving:

1. GPU idle fraction inside a single lane's denoise window, at 1024² and at smaller production shapes.
2. Host enqueue time per step against GPU time per step.

**If idle is under about 5 % at production shapes, stop here.**

## 1. What exists today

All file paths are relative to the repo root.

**`CudaGraphSession`** (`src/cuda_graph_session.cpp`)
- **Pool:** its own arena pool, `Lifetime::Pool`, in the durable band. Pool blocks stay charged past the
  execution claim (`vmm_space.cpp:2787`).
- **Driver bytes:** measured at instantiation as a `cudaMemGetInfo` delta. This is device-wide, so other
  lanes skew it, and it can read 0-30 MiB when the driver reuses a destroyed graph's memory. The session
  charges nothing itself.
- **Capture gate:** process-wide, not per card. Capture runs in thread-local mode (f553912a).
- **Retirement:** `retire_now()` (synchronous) or deferred release through the reaper.

| User | How the pool is charged | How driver bytes are charged | Lifetime |
|---|---|---|---|
| Training | `graph_storage_bytes`, Meta-trace high-water (durable) | `claim_external`, measured per key; **128 MiB configured default when unmeasured** | One segment; `retire_now`; 256-build cap per card, private to training |
| LTX DiT (off by default) | Published as its own residency row, subkind `cuda_graph`, held via `retained_components` | **Not charged** | Owned by the module instance, cleared on geometry change |
| Gemma 4 LLM | Unmanaged card, no arena | n/a | Captured once at startup, kept |

## 2. What went wrong before

| When | Failure | Cause | Fix |
|---|---|---|---|
| 2026-10-06 22:21 (e8afdf99) | Glucose down: `cuModuleGetFunction` OOM, cuBLAS internal error, exit 75 | Graph driver memory undeclared; lazily retired graphs piled up | Driver bytes declared as external; synchronous `retire_now`; shape cap |
| 2026-10-07 05:05 (f553912a) | Another card poisoned, exit 75 | Global capture mode made a sync on another card's lane illegal | Thread-local capture |
| 2026-10-07 (f553912a) | Driver free memory fell 0.55 MiB per graph built and destroyed | Driver residue after destroy | `cuda_graph_lifetime` cap (re-measured 0-0.33 MiB on 10-08) |
| 2026-10-07 (a3d41816) | SDXL training's graph plan needed 31 GiB, fit no card | One pool per shape beside the eager workspace | One pool per segment |
| 2026-10-07 10:55 (ca8678b0) | Tag stage refused with 29 GiB free while another card captured | The process-wide gate blocks granule mapping on every card | Allocations wait out a foreign capture |
| 2026-10-08 15:05 | Two image jobs failed during a training capture | Convolution plan creation needs a driver call | Waits out the capture |

The lessons from these failures:

1. **Every driver byte must be charged.** Uncharged driver memory comes out of the boot-sealed fence
   (`fb_arena_reserve_mib`), which cuBLAS, cuDNN and module loads also need.
2. **Retire synchronously.** Deferred retirement lets graphs pile up.
3. **Capture rarely.** While any capture is open, every card's new-granule allocations, reclaim during
   admission, deferred frees and host pinning wait. The cost scales with how often captures happen.

## 3. Design

### 3.1 Ownership: the graph belongs to the UNet copy it reads

- **Object:** a `UnetGraphSet` hangs off the resident UNet device copy (the module instance, not the
  content hash: a slot refill makes a new module even at the same addresses). It holds one
  `CudaGraphSession` per graph key.
- **Residency row:** each graph is published as its own row (subkind `cuda_graph`, as LTX does), with
  payload = weights key + graph key. It can be evicted alone, cheapest first.
- **Eviction:**
  - A graph row refuses eviction while it is replaying.
  - Evicting or dropping the UNet copy destroys its graphs **synchronously first** (`retire_now`).
    Today `drop_copy_slot_idx` destroys the module, which would hand the sessions to deferred retirement:
    the 10-06 failure.
- **Weights stay put:** the weights cannot move or be freed while a graph lives, because graph and weights
  are evicted as one owner tree.
- **Eviction price:** the price of a UNet row includes the bytes of its graph rows.

### 3.2 Pool memory: computed, charged as durable

- **Capture plan alternative:**
  - durable `graph_storage_bytes` = Meta trace of one UNet forward in its own pool, plus the fixed
    input/output buffers (sizes from shapes);
  - plus the eager workspace for warmup and the first step;
  - plus `external_bytes` (3.3).
- **Replay plan alternative:**
  - the graph key goes in `retained_components`, so the resident pool counts as held;
  - workspace covers only the sampler's temporaries;
  - external is 0 (already charged);
  - `operator_invocations` = steps.
- **Choice:** the scheduler picks graph or eager on measured cost, as it does for LTX and training.
  `observe_stage_resource_cost` already keeps graph plans out of per-operator pricing
  (`stage_resource_plan.cpp:211`).
- **Check:** pool bytes measured after capture are compared against the Meta trace. A mismatch is a
  planner defect and is logged.

### 3.3 Driver memory: measured, never guessed

- **Split `capture_end` from instantiation.** Before instantiating, `claim_external` the **measured**
  figure for this key, and pass the claim id to the session. `close()` releases the charge only after the
  executable is actually destroyed. A charge can outlive the execution claim that took it
  (`vmm_space.cpp:2775-2788`; precedent: the tagger seat's standing claim).
- **Key:** measured figures are keyed by GPU model, driver version, UNet layout hash, shape key and graph
  node count, and persisted across restarts.
- **No graph alternative is offered for a key that has never been measured.** First figures come from a
  separate tool binary on a card that is not serving (allowed by the no-raw-CUDA-in-daemon rule), never
  from a configured default.
- **After every instantiation:** if the measured figure exceeds the claim, top up the charge at once, or
  destroy the graph if the card can't fund it.
- **Same rule for training:** apply it to training too (retire its 128 MiB `cuda_graph_unmeasured_mib`
  default) and to LTX (which charges nothing today).

### 3.4 When graphs are built, and the caps

- **Never on a key's first job.** Capture only when the key's measured reuse justifies it (the plan cost
  model already prices this), so the process-wide gate is held rarely.
- **Through the gate:** capture goes through `try_capture_begin`; a step runs eagerly while the gate is
  busy.
- **Per-card instantiation cap:** one counter shared by training, LTX and SDXL, moved into
  `CudaGraphSession` (today training's counter is private). This bounds driver residue against the fence.
- **Per-card resident cap:** a limit on resident graph rows per card, least recently used evicted first.

### 3.5 What a graph is keyed on

- card + UNet module instance;
- latent H×W, batch (2 for CFG; 2·N for fused cohorts), chunk count (77 × chunks);
- dtype, attention tile and backend, convolution plan set, `workspace_grant`, TF32/deterministic flags;
- lane, or the exclusive owner (3.7).

Seed, sigma, CFG scale and prompt text are inputs, not keys.

### 3.6 Making the step capturable

- **Fixed inputs:** x, timestep (today rebuilt with `torch::full` each step, `pipeline.cpp:1460`),
  context and added conditioning are copied into fixed buffers before each replay, as LTX and training do.
- **Warmup:** on the capturing thread, so per-thread convolution executables exist and their
  `ConvolutionPlan`s are owned by the graph. Conv and cuBLASLt workspaces come from the session pool.
- **Excluded (these run eagerly):**
  - fp8: its per-lane scale cache is rebuilt each stage epoch, and calibration does a host `.item()`;
  - DeepCache;
  - regional attention and advanced conditioning;
  - the streamed UNet.
- **Stays eager between replays:** the sampler's host work (sigmas, noise, progress, cancel, the NaN
  check at stage end).

### 3.7 Lanes

SDXL lanes run the shared UNet concurrently, and a session allows one replay at a time. Two options:

- **(A)** One graph per lane per key. Pool storage multiplies by the lane count.
- **(B)** One graph per key per card, behind an exclusive replay guard. This serialises SDXL denoise on
  that card, as the other families already are.

Pick by measurement (step 4 in section 5).

## 4. Risks

1. **Graphs may buy nothing** (section 0).
2. **LoRA churn:** every baked LoRA stack is a new `UnetModel` with its own storage, so each stack means a
   new graph, instantiation, gate hold and residue. Only clean checkpoints and repeated stacks benefit.
3. **Many keys:** resolutions are any multiple of 8 and cohort widths vary, so pools could be stranded
   across many keys (`docs/research/2026-09-18-runtime-research.md:113-115`). This needs the resident
   cap and reuse gating.
4. **Lanes:** exclusive replay (B) may cost more than graphs save.
5. **Parity:** SDXL output is checked by exact fingerprint. Graph replay must be bit-identical, or a
   tolerance must be agreed with the owner.
6. **Residue:** 0-0.55 MiB per destroyed graph is real and only bounded by the cap.
7. **Untested idea:** `cudaGraphExecUpdate` could repoint a kept executable at a re-baked UNet without a
   new instantiation. Worth a separate measurement.

## 5. Order of work

0. **Gate:** idle fraction and host enqueue time per step (section 0). Stop if under about 5 %.
1. **Tool binary, card not serving:** per card class and resolution, measure
   - graph pool bytes against the Meta trace;
   - driver bytes and node count;
   - residue per build/destroy cycle;
   - capture duration (how long the gate is held);
   - replay against eager output parity.
2. **Shared plumbing:** the instantiation counter, synchronous-retire-on-drop, and the measured driver
   charge with a claim id held by the session. Also apply the measured charge to training and LTX.
3. **SDXL:** fixed inputs, capture and replay plan alternatives, the `UnetGraphSet` residency rows, and
   the exclusions.
4. **Lane choice (A or B):** measure on maltose-class 12 GB cards.
5. **Test:** the canonical testset unchanged first, then `--repeat 2` or more (300-700 images minimum).
   0 NaN, 0 `[nan-retry]`, 0 `[execution-plan]` refusals, fingerprint parity.
