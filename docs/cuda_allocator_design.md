# foxburrow CUDA Allocator — execution plan

**Status: executed, with two named exceptions.** See §0.8 for exactly what is
done, what is not, and why. The original status line follows, kept because the
rest of the document is still written as instructions to someone about to start.

**Status (original): ready to execute.** Design complete, all open questions
answered (§8 — nothing blocks any step), not yet implemented. This document replaces the
earlier design note of the same name and is intended to be executed without
re-deriving anything. Every torch fact below was verified by reading
`~/libtorch/include` or by disassembling `~/libtorch/lib/*.so` (libtorch
**2.13.0+cu132**, `~/libtorch/build-version`); every foxburrow fact was verified
by reading the tree at `~/dev/foxburrow-cpp`. Line numbers are given for both.

**Thesis:** foxburrow owns every byte of VRAM. libtorch asks; we answer. No
library policy remains — not because we disable it, but because the algorithms it
parameterises are ones we no longer run.

---
## §0 NON-NEGOTIABLES — read before touching anything

These are requirements, not preferences. Each one is here because it was
violated during execution and cost real debugging time. If an implementation
choice contradicts anything in this section, the implementation is wrong.

### §0.1 ONE loading path. Every engine. No exceptions.

There is exactly **one** function that gives a module its device storage, and
every engine calls it. Not "SDXL's version and Z-Image's version". Not "a
special one for the streamer". One.

This was violated and it generated bugs directly:

- `zimage_pipeline.cpp` had a private copy of `allocate_storage_on` that opened
  neither `LifetimeScope(Weights)` nor `WeightTenantScope`. Its weights inherited
  the enclosing stage's Transient lifetime and were reset at the next stage
  boundary while the module still pointed at them, and its slot could not be
  named, pinned, or refilled. Black frames.
- `VAECache::materialise` called the shared function but opened no tenant scope,
  so the VAE occupied an ANONYMOUS slot — unpinnable, unrecognisable on refill,
  and reaped underneath live tensors. Black frames.
- `BlockPrefetcher::allocate_storage_` is a third copy.

A per-family loader is not a shortcut; it is a guarantee that the next invariant
added to the shared path silently does not apply to that family.

### §0.2 Streaming is a property of the ALLOCATOR, not of an engine

Any component of any engine can be streamed: an SDXL UNet, an LTX DiT, a text
encoder, **a VAE**. On a 2 GB card SDXL streams its UNet, and nothing about that
is an SDXL feature — it is the allocator answering "this does not fit resident"
the same way it would for any other module.

Consequences, all mandatory:

- `RingSlot` (§1.13) is the single streaming mechanism, reachable from the shared
  loading path, keyed by layout — not by family, not by component kind.
- Resident-vs-streamed is decided **by fit**, from the arena's own capacity
  figures. It is never hardcoded per engine and never inferred from the model's
  name. `always_stream` remains only as a debugging override.
- No engine implements block windows, prefetch depth, or per-block allocation
  itself. Depth is a `SizeClass` property; the window is a ring.

### §0.3 Eviction is type-agnostic. Evict until it fits.

We control the entire VRAM space. **The type of the object is never a factor.**
A model that no live stage is using is evictable — whatever engine it belongs
to, whichever loader created it, whichever cache is holding it, resident or
streamed, same family or different.

The only things that protect bytes:

1. a **stage pin** — a live forward is reading them right now;
2. a **policy pin** — configuration says keep this resident and nothing releases
   it.

Nothing else. Not "it is a different family", not "a cache still references it",
not "the pipeline has not been shed". If a request does not fit, evict — largest
first, repeatedly — until it does, and only then report failure.

This was violated: `plan_reclaim` named **slot occupants only**, which in
practice meant SDXL only, because the block-streamed families are band-backed.
Z-Image, Anima and Flux2 were invisible to reclaim, accumulated until the card
was full, and a job OOMed with gigabytes of idle models resident.

### §0.4 Configuration is INI. Always.

No environment variables — not for tunables, not for diagnostics, not
temporarily during a bisect. No command-line test flags. No "test modes" built
into the binary. `[defaults]` in the INI, or it does not exist.

### §0.5 Testing is over the WS API, as the bot drives it

The daemon is exercised the way production exercises it: a WS client submitting
jobs. Not a REST-only harness, not a CLI entry point, not a self-test binary.
Diagnostics needed by a test are passed through the API or read from the log.

And test the REAL configurations, which are multi-lane. A 5090 runs four
parallel lanes — e.g. `sdxl:4 anima:2 ltx:1 h3:1`. Single-job, single-lane
testing does not exercise the arena the way production does: concurrent stages
on one card are what make pins, reclaim and lane bands load-bearing.

### §0.5.1 Video is NOT reachable from the burrow's own API

Established by reading `src/http_server.cpp` after `submit_video` was rejected
with `unknown_kind`:

- REST `/jobs/<kind>` accepts `generate`, `img2img`, `upscale`, `bgremove`,
  `caption`. No video.
- WS `submit_<kind>` accepts the same set. **There is no `submit_video`.**
- `job_kinds.video` appears only in the burrow's ADVERTISEMENT to the bot
  (`http_server.cpp:2093,3842,5169`) — it says "I can do video", not "you may
  ask me here".

Video arrives through the PULL workqueue: the bot wins the assignment CAS and
sends `{"type":"claim", …}` (`http_server.cpp:3427`), which carries the same
params payload as a submit plus `attempt_epoch`, and the daemon runs feasibility
and submits without the lane gate.

**Consequence for testing LTX, H3 and Wan:** `wsgen.py` cannot reach them, and
neither can curl. Exercising those engines end to end needs either the bot
driving a real queue, or a harness that speaks the `claim` protocol. This is a
harness gap, not an allocator gap — but it means no claim about those three
engines under the arena can be made from anything run so far.

### §0.5.2 Multi-lane result (Glucose, 2026-08-09)

Card 1 run the way production runs: parallel_stages = 4, max_parallel =
sdxl:4, anima:2, ltx:1, h3:1, deny list narrowed so the 5090 carries SDXL and
Anima beside the video engines. Four workers register on cuda:1.

- 6 concurrent SDXL jobs across the four lanes — all six rendered.
- 4 concurrent MIXED jobs — SDXL 1024 (5.0 s), Anima 1024 (15.8 s), LTX video
  (159.6 s, 121 frames), SDXL 1536 (6.1 s) — all four produced real output.
- Zero arena misses, zero allocator OOM throws, no card taken offline.

Note the config is in foxburrow.ini, which is gitignored: this section is the
only record that the shape was ever exercised.

**A near-miss worth keeping.** The first attempt chained several background
subshells after one `cd`, and `&&` binds only to the first — so three of the
four jobs never ran, wsgen.py was not found in the other cwd. The check grepped
for an "error" key, found no file at all, and reported OK. *Absence of an error
is not evidence of a result.* Assert on something the work must have produced —
a wall time, an output file — not on the failure string being missing.

### §0.7 Wan is to be removed entirely

Decided 2026-08-09: Wan does not work, is not needed, and should go rather than
be carried through the abstraction work. It is already denied on both cards, so
it is dead weight rather than a hazard, and nothing below is urgent.

Scope, measured rather than estimated:

- **Delete:** `src/wan_dit.cpp`, `src/wan_pipeline.cpp`, `src/wan_vae.cpp`,
  `include/foxburrow/wan_dit.hpp`, `include/foxburrow/wan_pipeline.hpp`,
  `include/foxburrow/wan_vae.hpp`.
- **Edit (217 references):** `src/stage_decomposers.cpp` (104 — the Wan stage
  classes and their decomposer), `src/http_server.cpp` (48),
  `src/dispatcher.cpp` (43), `src/ltx_pipeline.cpp` (8),
  `include/foxburrow/runtime_tuning.hpp` (8 — `WanTuning`, `WanFp8Mode`),
  `include/foxburrow/pipeline.hpp` (6).
- Also: the `wan` row in the scheduler's gate table, `kWanDitGateBpp` /
  `kWanDitReserveBytes` in `cost_model.hpp`, the `[dirs] wan` and `[tokenizers]
  umt5` INI keys, and `assets/umt5_tokenizer`.

Do it as ONE commit that builds, not incrementally: a partial removal leaves
stage decomposers referencing deleted headers, and the tree does not compile in
between.

### §0.6 A diagnostic that syncs is not a diagnostic

Probes that read tensor values call `.item()`, which synchronises — and a
race does not survive a sync. Value-reading probes reported healthy weights and
healthy activations at every point of a corrupted Z-Image forward, and sent the
investigation downstream three times: to the block stack, to the DiT return, to
the stage bus, to the sampler. Every one of those conclusions was an artifact of
the measurement.

Diagnostics inside a suspected race must be **device-side**: OR a flag into a
tensor and read it once, after the work, where a sync happens anyway.

---

**What changed from the first draft, and why.** Four recon passes over libtorch
and the tree, and six per-engine simulations against production data, invalidated
five load-bearing claims in the original note. They are corrected in place below
and called out here so nobody implements the old version from memory:

| original claim | reality | where |
|---|---|---|
| `Gpu → one CudaAllocator → one Arena` | there is exactly **one** `CUDAAllocator*` for the process, and `allocate()` has no device parameter | §1.1 |
| "Transients are perfectly LIFO" | one SDXL hires UNet step is 1,790 allocations, **760 MiB live, 62.32 GiB LIFO extent, zero edge retreats** — every eager op is `h = f(h)`, so every free is an interior free | §1.5 |
| loader walks "safetensors index order" | `SafetensorsFile::index_` is a `std::unordered_map` and `keys()` is documented *"in unspecified order"* (`include/foxburrow/safetensors.hpp:43-44,150`). The real ordering source is `named_parameters()` then `named_buffers()` | §1.4 |
| three lifetimes (Weights / Transient / Foreign) | **seven** are needed; four of them (Workspace, Pool, Job, Retained) have real, measured, unavoidable users in this tree | §1.3 |
| unimplemented slots throw a named error | slots 30/31/32/33/34 are called unconditionally by `at::cuda::MemPool`, which `src/tagger_cache.cpp:75` constructs per tagger-capable device. Throwing there is a **first-tag hard failure on every card** that passes a quiet smoke test | §2 |

**Second correction pass — six more, all verified against the tree.** These were
introduced by the expansion itself, so they are *not* in the table above and are
the ones most likely to be implemented from stale memory:

| claim as written | reality | where |
|---|---|---|
| cuBLAS workspaces are "immortal" | `clearCublasWorkspaces()` / `clearCublasWorkspacesForStream()` are public (`ATen/cuda/CUDAContextLight.h:90-91`) and both workspace maps are directly reachable (`:97-98`). The band is a **legitimate eviction target**. The word is also reserved in this tree for describing leaks | §1.3 |
| `scalar_type_size` is dead, delete at step 0 | 4 live callers in `cost_model.cpp`, inside four `cost_formulas::*` functions that have **9 live call sites** across `pipeline.cpp`, `sdxl_helpers.cpp`, `ltx_pipeline.cpp`. Deleting it breaks the build at step 0 in three TUs | §4.A |
| `setAllocatorSettings` "configures nothing", remove at step 4 | it calls `parseArgs` → stores `max_split_size_` (`AllocatorConfig.h:342`, read at `:180-181`) plus a device hook. It tunes stock's block splitting — and step 4's own text says **weights still come from stock**. Moves to step 5 | §4.B2 |
| fragmentation subsystem removed at step 5 | G10 arms at the **carve** (step 4), not the weight swap: one partially-allocated arena segment inverts `PoolTruth` (`gpu_ledger.cpp:955-961`) regardless of weights. Moves *earlier*, to step 4 | §5 G10, §4.C |
| Q1 blocks steps 2/5/6 pending a `StagePeakMeter` measurement | **withdrawn entirely.** It asked whether a measurement this design no longer takes was lane-contaminated. There is no transient-reserve table, no forecast, and no `StagePeakMeter`; the pathology it chased is closed structurally by `cacheInfo` never returning the free pool. Nothing blocks steps 5 or 6, and step 2 is deleted | §1.15, §8 Q1 |
| the allocator predicts demand (reserve tables, peak measurement, `max(measured, formula)` ratchet) | **deleted in full.** We own the allocator: a request arrives, we make room, we serve it. Prediction is what an allocator does when it cannot evict on demand | §1.15 |
| left/right placement is a hard partition | it is a **bias**. Any request that fits any hole gets it, including a workspace in a weight-side hole. The only hard rule is that nothing *unbounded-lifetime* may sit in the middle | §1.6 |
| `SlotGroup{rotating}` is needed for LTX/H3 to carve | **removed.** It was a workaround for rigid pre-carve; flexible placement plus demand-driven eviction produce the same behaviour without a construct that can drift out of sync. Its one real datum — which components never co-reside — is derived from the stage DAG as `family_working_set(F)` | §1.7 |
| the NVENC carve term is per-card | **per-PROCESS.** `SessionGate` is a function-local static with a system-wide silicon cap of 8. Per-card subtraction throws away `(N−1)×6×320 MiB` — **13.1 GiB on an 8-card burrow** | §1.6, §8 Q6 |
| a 24–30 GiB carve may be slow enough to need threading | **measured: 25.1 ms for 21.2 GiB** (≈1.2 ms/GiB). Nine devices serialized ≈324 ms, once. Carve serially and keep it simple | §5 G9, §8 Q5 |
| evicting a component invalidates its CUDA graph | **not under fixed slots.** A graph bakes pointer arguments at capture; a reloaded component returns to the identical address, so evict+reload — and even a checkpoint swap — leave the graph valid. This is what lets `ltx_vae_decode` keep both its exclusive grant and its graph. Requires graph static I/O to be placed deterministically too | §1.8, §8 Q4 |
| `Placement::eviction_plan`/`score` need build-verification before deletion | **confirmed write-only.** Six consumers, all reading `gpu_index` only. The 120-line eviction-plan build runs on every production placement and is discarded | §4.F, §8 Q7 |
| "at-output LoRA factors" is one lifetime | **two.** `A`/`B` are `Job`; the per-call `xa`/`delta` products are `Transient`. Conflating them leaks ~10–14k allocations per forward × 30 steps | §1.3, §8 Q9 |
| audit suite unaffected | five tests `require_grep` symbols this plan deletes. They fail *silently* — after the build is green | §4.H2 |

---

### §0.8 What is actually done — and the two things that are not

Written at the end of execution so the next person does not have to reconstruct
it from `git log`. Everything below was verified over the WS API against the
real daemon on Glucose, not by reading the code.

**Done.**

- **§0.1** One loading path. `allocate_storage_on` serves every family that can
  be laid out by a uniform module walk. The two that cannot — LTX and H3, whose
  checkpoints are mixed fp8/NVFP4/bf16 — keep their own loops, which is correct,
  but no longer keep their own *lifetime and naming*: `ComponentStore::
  materialise` opens the `Weights` lifetime and the `WeightTenantScope` for
  every family, on both the cold-load and the host-master-restore path.
- **§0.2** Resident-vs-streamed is one function, `stream_component()`, asked of
  the arena against the ceiling. SDXL is deliberately not wired to it.
- **§0.3** Eviction is type-agnostic. `plan_reclaim` names slot occupants;
  `set_evictable_lister` covers band-backed tenants; neither asks what family.
- **§0.7** Wan is gone, including `ModelFamily::Wan`, the three `ModelKind`
  rows, umT5, the `[wan]` section and the `wan` capability. The classifier still
  RECOGNISES all three file types and returns `Unknown` — deleting the detectors
  would make a Wan VAE classify as an Anima one.
- **Step 6** All seven queries exist. `can_host` is `Gpu::host_pixels` +
  `can_ever_fit`; `slot_tenant` / `slot_for` / `switch_cost` / `would_need` /
  `all_pinned` are on `Arena`, exposed via `Gpu::arena()`.
- **Step 7** The ladders are gone: OOM recovery, the admission ladder,
  eviction-to-make-room, `estimate_eviction`, `honest_floor`, and the
  budget/fence/offpool accessors. `/vram` prints the arena's own map.
- **Step 8** Layout affinity is in the ranker, with both guards: a hysteresis
  dwell sized against the ASYMMETRY (the cost of undoing the rotation, not of
  making it) and a starvation term keyed to `Schedulable::wait_ms`.

**NOT done — 1: `Stage::expected_vram_cost` is not rewritten.**

Step 8 asks for every one of the ~60 overrides to become "which `ClassKey` does
this stage need" instead of `weights + bpp × pixels`. That needs a populated
`LayoutPlan` to look the `ClassKey` up in, and **nothing in the tree calls
`build_layout_plan`** — the size-class machinery from step 1 exists and has no
runtime producer. Writing the overrides against an empty table would make every
one of them return zero, which is worse than the formula: the gate would admit
everything. The prerequisite is a real observer that records each component's
layout as it loads. `GenerateJob`'s eight-literal fallback table IS deleted.

**NOT done — 2: `deny_capabilities` is still a scheduling gate.**

Step 8 says to retire it to meaning physical incapability only. Deliberately not
done, because the code contains a measured counter-example added AFTER this plan
was written (`src/config.cpp`, the capability-fence comment): a 4070S configured
`deny_capabilities = anima` ran `anima_dit_sample` twice anyway, because the
deny only stopped the card being *advertised* and all-stage mobility placed the
stage there regardless. Retiring the gate reinstates exactly that. If it is to
go, the replacement has to be a physical fence, not the absence of one.

---

## 0. What this replaces, and why the win is not the one we first claimed

Today three subsystems approximate from outside what one owning allocator knows
directly:

| subsystem | what it does today | after |
|---|---|---|
| `CUDACachingAllocator` | hands out bytes; knows nothing of models | replaced |
| `GpuLedger` | tracks residency, **estimates** demand, evicts ahead of time | residency half absorbed; estimation deleted |
| scheduler placement | guesses whether a card can be cleared | reads the map |

They communicate through estimates, and every estimate is a defect waiting.
Measured, on the live fleet:

- `kH3DitGateBpp = 340` — a per-token constant calibrated at one geometry; the
  engine that owns it has already replaced it in-place with
  `MinimaxH3Config::activation_bytes` (`src/minimax_h3_dit.cpp:506-562`) because
  it was wrong by ~50% at 41,472 tokens. The constant survives only at
  `src/scheduler.cpp:536`.
- `available_bytes()` (`src/gpu_ledger.cpp:1479-1568`) reconstructs one number
  from four sources — `cudaMemGetInfo`, the registry, `reserved_bytes_`,
  `trapped_bytes_` — and has **33 call sites**.
- Sucrose's `/api/v1/vram` reported `resident_bytes` of **44,377 MiB** and, minutes
  later, **52,503 MiB**, on a card whose `cudaMemGetInfo` total is 32,147 MiB and
  whose `nvidia-smi used` was 8,154 MiB. `reclaimable_bytes` reported 70,722 MiB.
- One Maltose log window contains 58,197 `pool reclaim (bloat)`, 87,746
  `placement DEFER`, 84,453 fragmentation lines and 47,679 OOM lines.

### 0.1 The honest statement of the win

The first draft sold **fragmentation**. The simulations say the real wins are, in
order of measured value:

1. **Peak occupancy becomes a compile-time constant.** Maltose cuda:6 (4070S,
   11,517 MiB budget) peaks at **8,283.6 MiB resident** during an SDXL checkpoint
   switch, because the new checkpoint's CLIPs load *before* the old UNet is
   evicted, producing a 3,583.7 MiB deficit that then evicts **three**
   components. Under fixed slots the same switch is one eviction at a constant
   6,940 MiB. On a 12 GiB card that headroom difference is the product.
2. **Structural elimination of pathological reclaim.** The 100× cliff recorded at
   `src/anima_pipeline.cpp:350-355` — *"every activation alloc/free degrades to a
   raw cudaMalloc/cudaFree syscall … the job-223 '12-minute DiT_SAMPLE' that
   never OOM'd and never tripped the fence"* — cannot occur when the arena is one
   `cudaMalloc` and there is no `cudaFree` after init.
3. **Residency becomes a fact rather than an inference.** `src/ltx_pipeline.cpp`
   records three separate production incidents (job 30890266 CONNECT completing
   in 19 ms with no load and garbage context; job 30886666 VAE_DECODE in 35 ms
   with no reload; job 30892616 EVICT of `ltx:ltx_tae` *into* its own encode)
   all caused by a handle being treated as a residency answer. Under an owning
   allocator that is a per-byte check.
4. **Elimination of intra-job self-eviction.** Sucrose 18:47:01.243 evicted
   `LTX-VAE` (1,394.9 MiB) and reloaded it at 18:47:14.513 — 13.3 s apart, inside
   one job. A dedicated slot removes it: 489 ms/job, 23 s/hr.

What it does **not** buy, and the plan must not claim: on a 32 GiB card running
LTX, the weight traffic is a capacity fact, not an allocator fact. LTX's five
components measure 24,902 MiB and SDXL's four measure 6,821 MiB against a
30,524 MiB arena — 31,723 MiB, over by 1,199 MiB *before any transient*. Nothing
in this design changes that. See §7.6.

### 0.2 Deleted outright once this lands

- the OOM retry ladder (`gpu_runner.cpp` rungs, `include/foxburrow/oom_recovery.hpp`)
- `reserve_for`, `admit_activation`, `reserve_aux`, `reserve_stage_run`,
  `reserve_for_stage`, every `ensure_vram_for_stage`
- `trapped_bytes`, `refresh_trapped_bytes`, `sample_fragmentation`, `pool_truth`,
  the defrag escalation, `hard_teardown`
- `physically_clearable` / the `PRESSING ON` gamble
- every compiled demand constant, and the per-job STREAM/RESIDENT fit tests
- `StagePeakMeter`, unconditionally and with no ordering constraint. Two earlier
  drafts held it back — first as "the sole source of the transient-reserve
  table", then gated on §8 Q1. There is no such table and no such forecast
  (§1.15): the allocator services requests instead of predicting them, so the
  meter has no successor to wait for.

**Why we can be smaller than PyTorch:** it is general because it must be —
arbitrary graphs, unknown shapes, unknown streams, no idea what a tensor *is*. We
have ten pipelines, static shapes known before step 0, a known lane count, and we
know at allocation time whether a byte is a weight or scratch. Every mechanism we
drop exists to serve a case we do not have.

---

## 1. Design

### 1.1 Layering — corrected

There is exactly **one** `c10::cuda::CUDAAllocator*` for the process: one atomic
(`~/libtorch/include/c10/cuda/CUDACachingAllocator.h:302`) and one registry slot
(`c10::allocator_array[kCUDA]`, `libc10.so` bss `0x12b380`). `allocate(size_t)`
takes no device — the device is read *inside* the call via
`c10::cuda::GetDevice()` (verified: stock `NativeCachingAllocator::allocate` at
`libc10_cuda.so 0x47a54`). And `emptyCache(MempoolId_t)` takes **no**
`DeviceIndex` and walks every device (`libc10_cuda.so 0x3b6d0`, loop at
`0x3b777`).

A per-`Gpu` object therefore cannot be the thing installed. The correct shape
mirrors stock exactly:

```
process
 └── FbCudaAllocator          ONE object, static lifetime, never destroyed.
      │                       Implements c10::cuda::CUDAAllocator (55 slots).
      │                       Dispatches on c10::cuda::GetDevice() or on an
      │                       explicit DeviceIndex argument.
      ├── ArenaTable           immutable after carve: sorted [base,end) → Arena*
      │                        (≤16 entries, lock-free binary search)
      └── std::array<Arena, kMaxDevices>
           │  LEFT edge, ascending — long-lived:
           ├── SlotTable       weight slots, one per SizeClass
           ├── RingTable       block-streaming rings (live INSIDE their slot)
           │
           │  ...... MIDDLE: free. Owned by nobody. Both sides grow into it .....
           │
           │  RIGHT edge, descending — short-lived:
           ├── PoolArena       graph pools + tagger MemPools (sub-arenas)
           ├── JobBand         StageBus payloads, graph static I/O, LoRA factors
           ├── LaneBand[N]     one transient band per lane
           └── WorkspaceBand   cuBLAS/cuBLASLt/cuDNN — outermost, reclaimable
Gpu                            holds a NON-OWNING Arena* — never a member object
```

`Gpu` must not own the allocator. `~/libtorch/include/c10/core/Allocator.h:277-279`
requires static lifetime and `SetAllocator` explicitly does not take ownership;
and the deleter frozen into every `DataPtr` is a bare `void(*)(void*)`
(`~/libtorch/include/c10/util/UniqueVoidPtr.h:12`) that is never re-resolved, so
pointers we minted keep calling our free function forever — including from static
destructors. See §5.1.

`GpuLedger` and `VramLedger` are **deleted as subsystems** (§4.I). Residency
stops being a *record about* memory and becomes the memory itself: a slot is
occupied or it is not. Allocation and ownership collapse into one fact instead of
two records that have to be kept in agreement — and the entire class of bug where
they disagree (the ledger says 6.8 GiB live, the driver says 8.7 GiB reserved,
neither is wrong) stops existing. The estimation half, the eviction engine, and
the fragmentation sampler are deleted outright, not ported (§4.C, §4.I).

### 1.2 The address table and free routing

`raw_delete(void*)` gives us **nothing** — no device, no stream, no size, no
context (verified: `libc10_cuda.so 0x36390` resolves everything from
`get_allocated_block(ptr, /*remove=*/true)`). Its callers include
`at::cuda::ThrustAllocator` (`~/libtorch/include/ATen/cuda/ThrustAllocator.h:11-22`),
which drives all of `thrust::sort/unique/find/scan` and all of
`at::cuda::cub::*`, plus the cuDNN v7 benchmark path. And half the freeing
threads never set the current device: the WorkQueue reaper frees CUDA tensors on
the SchedulerDriver thread (`src/work_queue.cpp:170,570,716`), `StageBus::clear_stages`
frees them on whatever thread cancelled (`src/stage.cpp:648`), and
`on_job_failed` frees them on the EventBus dispatcher thread
(`src/http_server.cpp:5795`).

**Therefore free must be ADDRESS-routed, process-wide, before any lock is taken.**

```cpp
struct ArenaSpan { void* base; void* end; Arena* arena; };
// Built once at carve, sorted by base, NEVER mutated. ≤16 entries.
// region_of(p): linear scan (≈5 ns) → binary search inside the arena.
```

If free reads `GetDevice()` to pick an arena, a job cancelled from a WS handler
frees `cuda:3` tensors into `cuda:0`'s map — best case a throw from an HTTP
thread, worst case the same VA is handed out twice.

The deleter is **one** file-static free function, `fb_cuda_free(void*)`, because
`DeleterFnPtr` has no captures and no `this`, and because
`raw_deleter()` (slot 4) *"MUST always return the same BoundDeleter"*
(`~/libtorch/include/c10/core/Allocator.h:203-204`).

`ctx == data` in every `DataPtr` we hand out. Attaching a `Region*` as context is
the obvious optimisation and it breaks three things: `raw_allocate`'s
`AT_ASSERT(dptr.get() == dptr.get_context())` (`Allocator.h:210`);
`c10::Allocator::is_simple_data_ptr`, whose default body is literally `ctx == data`
(`libc10.so 0x39310`, and the stock CUDA allocator does **not** override it —
its vtable slot 3 at `libc10_cuda.so 0x748c0` is an `R_X86_64_64` reloc to the
libc10 symbol); and, silently, COW — `c10::impl::cow::lazy_clone_storage` returns
`nullptr` when `ctx != data` (`~/libtorch/include/c10/core/impl/COW.h:14-25`) and
the caller just does an eager copy with no error anywhere. The address resolver
is required regardless because of `raw_delete`, so the context channel buys a
pointer chase and costs a silent semantic change.

### 1.3 Lifetime — seven classes, all forced by measured users

```cpp
enum class Lifetime : uint8_t {
    Bootstrap,  // pre-carve, direct cudaMalloc/cudaFree. Must be empty at carve.
    Weights,    // slot bump arena, low end. Reset on evict.
    Ring,       // block-streaming ring entry. FIFO. Lives INSIDE its model's slot.
    Workspace,  // cuBLAS/cuBLASLt/cuDNN. Pre-placed at carve. Reclaimable.
    Pool,       // graph pool / tagger MemPool sub-arena. Freed at releasePool.
    Job,        // StageBus payloads, graph static I/O, at-output LoRA factors.
    Transient,  // per-lane band. Freed at stage boundary.
};
```

**`Workspace` is reclaimable and nothing in this design may assume otherwise.**
An earlier draft called this band "immortal". That is false, and the word is
reserved in this tree for a *defect* — every existing use of it in the source
names a leak (`device_module_cache.hpp:17,25,222` "an off-ledger immortal
module"; `component_model.hpp:663` "a store with no drop path is a store whose
entries are immortal"; `model_base.hpp:219`; `dispatcher.cpp:1575`). A lifetime
class we deliberately design must never share a name with a bug class.

torch exposes three handles on this band, all public in
`~/libtorch/include/ATen/cuda/CUDAContextLight.h`:

- `clearCublasWorkspaces()` (line 90) — drops every cached workspace.
- `clearCublasWorkspacesForStream(cudaStream_t)` (line 91) — drops one stream's,
  which is the per-lane granularity we actually want.
- `cublas_handle_stream_to_workspace()` (line 97) and
  `cublaslt_handle_stream_to_workspace()` (line 98) — the two
  `WorkspaceMapWithMutex` objects themselves, so we can size and inspect the
  band rather than infer it. Note there are **two** maps, keyed
  `(handle, stream)`; a reclaim pass that walks only the cuBLAS one leaves the
  Lt workspaces resident.

The map value is `std::pair<at::DataPtr, size_t>` (line 93). That `DataPtr` was
minted by whoever was the allocator at the time, so post-install every entry in
both maps carries our deleter — erasing an entry routes the free through our own
path by construction, with no cooperation from torch required.

Consequences for the design: the band is *pre-placed* at carve so it never
fragments the arena, but it is a legitimate eviction target under pressure —
`clearCublasWorkspacesForStream` on the lanes we are not running, then re-grant
via `setChosenWorkspaceSize` on the next allocation. Because we own the
allocator, the memory returns through our own free path and lands back in the
band, not in a torch cache we cannot see. Any step below that reasons about
"memory we cannot get back" must exclude this band.

`Foreign` from the first draft is dropped: all 25 `from_blob` sites in the tree
are CPU-side (verified by grep), so the class is empty for VRAM today. If a
device-side `from_blob` ever appears, its `DataPtr` carries
`c10::deleteInefficientStdFunctionContext` and simply never reaches us.

**Lifetime is a property of the ALLOCATION, never inherited from the enclosing
scope.** This is the single most important structural rule in the document and it
is forced independently by five engines:

- **Anima fp8 promotion.** `AnimaDiTImpl::quantize_fp8` (`src/cosmos_dit.cpp:592-611`)
  runs inside the `anima_dit_sample` stage bracket, after the bf16 load, and for
  each of 224 Linears builds `w32 = weight.to(kFloat32)` (2×), `.abs().max()`,
  `w32/scale`, `.clamp()`, `.to(kFloat8_e4m3fn)` — ~272 MiB peak for
  `mlp.layer1`, 224 times. Inherited-from-scope means `Weights`, which overflows
  the slot before step 0.
- **LTX NVFP4 dequant on pre-Blackwell.** `src/ltx_dit.cpp:551-571` uploads a
  packed U8 weight and materialises a 4× larger bf16 tensor plus device-side
  scale staging, inside a `ComponentLoadScope`.
- **FBCache.** `tokens - in0` and `tokens - after0` (`src/cosmos_dit.cpp:530,542`)
  are ordinary expressions inside a `Transient`-tagged stage that must live for
  three more steps.
- **StageBus publishes.** `PreDecodeResult`, `HiresEncodeResult` etc. are
  produced by ordinary forwards and must outlive the stage.
- **At-output LoRA — the fifth site, and the one where getting it wrong is
  unbounded** (§8 Q9). Within a single Linear, `include/foxburrow/no_init_layers.hpp:265-300`
  touches two lifetimes at once: `l.A`/`l.B` are the LoRA weights, chosen per
  request and live across every step (`Job`); `xa = mm(in2, A.T)` and `delta` are
  per-call products that die at the end of that module's forward (`Transient`).
  Inheriting one lifetime for both is not a mis-tagging, it is a leak: an 8-LoRA
  job makes ~10,000–14,000 such products per forward, ×30 steps, and if they take
  `Job` lifetime none of them is ever freed.

Mechanism: an RAII `LifetimeScope` that *restores* the previous value (never
set-and-leave), plus explicit `fb::alloc_as(Lifetime, ...)` helpers at the
handful of sites that need to override mid-scope. `OwnerTag` is an interned
`uint32_t`, interned once at scope entry, never a `std::string` copy per
allocation (§5.4).

**The untagged rule, corrected.** The first draft said *"anything untagged is a
leak, by definition."* That fires on every Thrust temp buffer, every cuDNN
benchmark workspace and every `aoti_torch_cuda_caching_allocator_raw_alloc` —
`ThrustAllocator::allocate` is called from inside template instantiations with no
foxburrow frame to hook. The rule is scoped to: **an allocation on a thread with
no active stage scope, that is not from the `raw_alloc` family, is unattributed
and is reported.** `raw_alloc`/`raw_alloc_with_stream` inherit the thread-local
owner if one exists and are otherwise charged to `Unattributed{thread_id}`.

### 1.4 `SizeClass` and `Slot` — what makes a slot refillable

```cpp
struct ClassKey {                    // NOT just `Family`
    Family        family;            // SDXL, LTX, Anima, MinimaxH3, Wan, ZImage, Flux2
    SubKind       subkind;           // unet, clip_g, clip_l, vae, dit, text_encoder, connector, tae
    LayoutHash    layout;            // hash of the ordered (name, device_dtype, sizes) walk
    GpuClass      gpu_class;         // sm_86 / sm_89 / sm_120 — changes the device tensor set
};

struct SizeClass {
    ClassKey     key;
    std::size_t  slot_bytes;         // max over installed inventory for this key
    std::size_t  tensor_count;       // reserve the region vector to this
    int          count;              // how many such slots this card holds
    // (no `rotating` flag — SlotGroup is removed, see §1.7 item 3)
    RingSpec     ring;               // non-null if this class streams blocks
};

struct Slot {
    void*        base;               // FIXED for the life of the LAYOUT
    std::size_t  capacity;
    std::size_t  bump;               // reset to 0 on evict
    ContentKey   tenant;             // ComponentPayloadHash — NOT a label, NOT a stem
    Token        token;
    std::uint32_t pins;
    bool         unloading;          // single-shot reclaim claim (see §1.9)
    std::vector<WeightRegion> regions;  // address-ordered by construction
};
```

A UNet is ~2,500 tensors, not one allocation. A slot is therefore a **bump
arena**: loading walks the module in order and bump-allocates each tensor;
evicting resets the pointer.

**The determinism invariant, stated correctly.** The ordering source is
`module.named_parameters(/*recurse=*/true)` followed by
`module.named_buffers(/*recurse=*/true)` — torch registration order, fixed by the
C++ module constructor, **independent of the file**. That is what
`allocate_storage_on` walks (`include/foxburrow/module_load.hpp:28-42`) and what
`Weights::load_into` walks (`src/weights.cpp:139-163`).

> **Never iterate `SafetensorsFile::keys()` on any path that allocates device
> memory.** `include/foxburrow/safetensors.hpp:150` stores the header in
> `std::unordered_map<std::string, TensorEntry> index_` and `:43-44` documents
> `keys()` as *"in unspecified order"*. File order is discarded at parse time and
> cannot be recovered. libstdc++ rehashes on load factor, so bucket order is a
> function of element **count** — and CLIP-L key counts across the 53 installed
> SDXL checkpoints are 196/197/198, CLIP-G 389/390/391/392. A `keys()`-driven
> bump loader is stable within one file and reorders across checkpoints.
> `sampled_payload` already sorts for exactly this reason
> (`include/foxburrow/weights.hpp:224-225`).

**Where the invariant genuinely holds, measured.** Across all 53 installed SDXL
checkpoints the UNet slice is exactly **1,680 tensors / 4,897.0 MiB** at fp16
with **zero** shape-differing keys, and the embedded VAE is exactly 248 tensors /
319.1 MiB. Reconstructing the `named_parameters()` order from `src/unet.cpp` and
bump-laying it out for `novaFurryXL_V160`, `yiffymix_v52XL` and
`bananaSplitzXL_v6` gives identical 1,680 offsets:
total `4897.101 MiB` at 512-byte alignment. File-level variance is real
(2,513–2,518 total tensors, F16/BF16/F32 mixes) and is entirely absorbed, because
`allocate_storage_on` takes shapes from the module and normalises every floating
tensor to `inference_dtype`.

> **VERIFIED IN CODE, and one detail here was wrong.** `tools/layout_check.cpp`
> (built by default, run it any time) walks the real `SDXLUNetImpl` and confirms
> **1,680 tensors / 4,897.101 MiB** — the total matches this paragraph exactly,
> which is the claim that matters. But the *offsets* cited by an earlier draft
> were **file-order**, not module-order: it named
> `model.diffusion_model.input_blocks.0.0.weight` at `+0x000DEAC00` and
> `out.2.weight` at `+0x132114200`. The actual `named_parameters()` walk — the
> one `allocate_storage_on` performs and therefore the one that defines the
> layout — starts at **`time_embed.0.weight` @ +0x0** and ends at
> **`out.2.bias` @ +0x132119a00**. Use those. The discrepancy is precisely the
> file-order-vs-module-order distinction this section exists to insist on, so
> quoting file offsets for a module-ordered layout was self-undermining.
>
> The other figures from the same run, at fp16: `clip_g` 389 tensors /
> 1,324.958 MiB, `clip_l` 196 / 234.719 MiB, `vae` (with encoder) 248 /
> 159.569 MiB. The 248-tensor count matches; the **319.1 MiB** quoted above for
> the VAE is its **fp32** size (159.569 × 2), so it is a file-dtype figure rather
> than a device figure at `inference_dtype`.

**Where it does NOT hold, and why `Family` alone is the wrong key.** Two LTX 2.3
NVFP4 checkpoints in `models/ltx23` — `sulphur-2-ltx-2.3-distill-nvfp4` (8,635
tensors) and `sulphur_dev_nvfp4` (9,643) — share **112 keys whose dtype AND shape
differ**: `transformer_blocks.*.attn1.to_{q,k,v}.weight` is `U8 (4096,2048)` in
one and `BF16 (4096,4096)` in the other. `put_lin` dispatches **per tensor**
(`src/ltx_dit.cpp:516-518` says so verbatim: *"the file is mixed, block 0 is bf16
while block 10 is nvfp4 — so the dispatch is per tensor, never per file"*), and
the branch changes the allocation **count** per Linear: native NVFP4 = packed U8
+ F8_E4M3 block scale + F32 global scale + a zero-size bf16 sentinel (4 device
tensors); plain bf16 = 1. The bump cursor diverges at the first mixed module.

Worse, the *same file* produces a different device tensor set on different cards
in the same host: `src/ltx_dit.cpp:527` gates the packed branch on
`foxburrow::nvfp4::has_nvfp4_tensorcores(device)`
(`src/nvfp4_native.cpp:141-144`). On the 5090 an NVFP4 Linear stays packed; on a
4070 SUPER the same tensor takes the dequant-to-bf16 branch and allocates ~4×.
Hence `GpuClass` in the key.

**Slot sizing.** `slot_bytes` is `max` over installed inventory **for that
`ClassKey`**, computed at inventory time from the **module walk**, never from a
file prefix sum. `sdxl_component_bytes_on_device`
(`include/foxburrow/sdxl_component_owner.hpp:58-62`) prefix-sums the file and
over-counts `novaFurryXL_V120` — 18,123 jobs in 7 days — by **120.6 MiB**,
because it carries a duplicate `…embeddings.token_embedding.wrapped.weight` under
both CLIP prefixes that no module registers. Header sum says CLIP-G 1,445.6 MiB /
CLIP-L 307.1; live prod residency says 1,325.0 / 240.7.

Recomputed on the inotify model-install path
(`project_model_install_no_restart`), so a newly dropped checkpoint resizes the
class rather than overflowing it.

**`reset(S)` zeroes the slot.** `cudaMemsetAsync` over `capacity`, ~5 ms for
5 GiB at ~1 TB/s. Required because `Weights::load_into` pushes a missing name
onto `stats.missing` and *continues* (`src/weights.cpp:142-146`), and
`allocate_storage_on`'s storage is `at::empty`. Under the caching allocator a
missing parameter read noise; under a fixed layout it reads the **previous
tenant's tensor at that exact offset** — plausible weights from a related model,
reproducible, changing only when the slot's previous tenant changes, which looks
like a scheduling bug. Additionally: `stats.missing` and `stats.shape_mismatches`
become **fatal** for weight-slot loads (they are logged today at
`include/foxburrow/module_load.hpp:74-88`).

`src/anima_pipeline.cpp:305-306` and `src/ltx_dit.cpp:495-496` need the stronger
fix — they `continue`/`return` *before* allocating, so a missing param shifts
every subsequent VA in the slot rather than just corrupting its own contents.

**Refill: a weight swap allocates NOTHING.** This is the point of fixed slots and
an earlier draft never stated it, describing only evict → memset → reload. Two
checkpoints of the same `ClassKey` produce byte-identical offsets (measured above:
1,680 tensors, `input_blocks.0.0.weight` at `+0x000DEAC00`, `out.2.weight` at
`+0x132114200`, identical across `novaFurryXL_V160`, `yiffymix_v52XL`,
`bananaSplitzXL_v6`). Therefore swapping A for B is:

```
for each region r in slot.regions:          // already address-ordered
    cudaMemcpyAsync(r.addr, host(B, r.name), r.bytes, H2D, stream)
```

and that is the entire operation. No `cudaMalloc`. No `cudaFree`. No bump reset.
No `at::empty`. No new `Storage`. The `regions` vector is **reused as-is** — it
is a property of the ClassKey, not of the tenant. Only `Slot::tenant` and
`Slot::token` change.

Three consequences, all of which are the reason to do this at all:

1. **There is no 2× peak during a model swap.** Under the caching allocator,
   loading B while A is still referenced needs both resident simultaneously —
   4,897 MiB × 2 for an SDXL UNet — which is a first-order cause of the OOMs
   this work started from. Here B's bytes land on A's bytes. Peak occupancy
   during a swap equals steady-state occupancy.
2. **No memset on the same-class path.** §1.4's `cudaMemsetAsync` over
   `capacity` (~5 ms per 5 GiB) defends against a *missing* parameter exposing
   the previous tenant's bytes at that offset. But this plan also makes
   `stats.missing` / `stats.shape_mismatches` **fatal** for weight-slot loads —
   and a load that cannot miss overwrites every byte by definition. The memset is
   therefore required only when a slot **changes ClassKey** (a layout change,
   §1.7), never on a refill. Keeping it on the hot path is ~5 ms of pure waste per
   swap on the busiest cards in the fleet.
3. **Content addressing skips regions, not just files.** `ComponentPayloadHash`
   already lets a slot decide "B's CLIP-L is byte-identical to A's, do not
   re-transfer" (§4.I). With a fixed layout that decision is per-**region**: the
   memcpy loop skips any region whose payload hash matches, so a swap between two
   merges that share a text encoder moves only the tensors that actually differ.

The cost of a swap becomes exactly `sum(bytes of differing regions) / PCIe
bandwidth`, with no allocator involvement at all. That number is knowable before
the swap starts, which is what makes it schedulable (§1.12).

### 1.5 The transient band — the biggest correction in this document

The first draft asserted transients are perfectly LIFO. **They are not, and it is
not close.**

Transcribing the exact op sequence of `SDXLUNetImpl::forward`
(`src/unet.cpp:672-775`) and replaying the tape through both models, for one
hires step at latent 256×256, B=2:

| model | live peak | extent | edge retreats |
|---|---|---|---|
| free-list | **760 MiB** | 760 MiB | n/a |
| LIFO bump, mark-dead + coalesce-at-top | 760 MiB | **62,320 MiB** | **0** |

Base step (latent 128×128): 190 MiB live vs 15,610 MiB extent, also zero
retreats. The ratio is ~84× at every geometry (1536²: 427 MiB vs 35,900;
640×768: 89 MiB vs 7,500).

The cause is structural, not exotic. Every eager op is `h = f(h)`: the new tensor
is allocated **before** the old one is released, so the old one is always at a
higher address than the live edge, so **every free is an interior free and the
edge never retreats.** One `ResBlockImpl::forward` (`src/unet.cpp:106-113`):

```
...| rb.gn | rb.silu | rb.conv | rb.+emb | rb.gn2 | rb.silu2 | rb.conv2 | rb.res | <- edge
     DEAD     DEAD      DEAD      DEAD      DEAD     DEAD       DEAD      LIVE
    80 MiB   80 MiB    80 MiB    80 MiB    80 MiB   80 MiB     80 MiB    80 MiB
```
8 allocations, 7 dead, 640 MiB consumed, 80 MiB retained, **0 bytes reclaimable
at the edge.**

Tiling is the only thing that ever makes the edge retreat inside a stage, and it
does not bound the peak: in the 2048² SDXL decode the edge retreats 28 times
(once per tile group, because the group's `img_group` is the last live allocation
of the group), but intra-group extent is 13.4 GiB against 449 MiB live. Shrinking
the tile shrinks the absolute number, not the ratio.

**Decision.** The high end is **not** a stack. It is:

```cpp
class LaneBand {                 // one per lane, per device, carved at init
    void*        base;
    std::size_t  capacity;       // (middle_free - job_band - pool_reserve) / lanes
    std::size_t  bump;           // fast path: pure bump
    FreeList     free;           // segregated fit, 8 size buckets, intrusive
    std::size_t  live, peak;     // maintained; getDeviceStats reads these
    // reset_to_empty() at every stage boundary: bump = 0, free.clear()
};
```

Fast path is a bump; a free that is not at the edge goes on a size-bucketed
intrusive free list; an allocation checks the bucket before bumping. **The band
is reset to empty at every stage boundary**, so fragmentation cannot accumulate
across stages — which is what preserves the property §1.6 needs.

This does not reintroduce what §1.4 deletes. What the original design abolishes
is *weights and transients sharing a segment*; that survives intact and is the
entire mechanism behind the production symptom this work started from:

```
pool reclaim (bloat): driver-free 6611->6611 MiB; returned ~1902 MiB
                      (reserved 8742 / live 6840)
```
1.9 GiB free to the allocator, zero returned, because every hole sat behind a
live block. That is structurally impossible here.

**Bands are per LANE, not per card.** `parallel_stages` puts N runner threads on
one card, each on its own CUDA stream (`include/foxburrow/lane.hpp:64-70`), and
the tagger is explicitly the sole op allowed to overlap a busy GPU
(`src/scheduler.cpp:441-450`). Two concurrent pushers on one band means lane A
can coalesce past lane B's live top. Sucrose runs `parallel_stages = 4` with
`max_parallel = ltx:1, anima:2` and measured **9 concurrent jobs** in one hour.

**`Retained` allocations live at the bottom of their lane's band.** FBCache
(§7.3) is 8 tensors of `[B, L, D]` bf16, allocated at step k and freed at step
k+3 from the middle. Rather than a lifetime class, it is a **sub-band**:
`LaneBand::retained_reserve` bytes at the far (deepest) end, allocated by the
same free list but never coalesced against the working set. It drains with the
band at the stage boundary.

**Alignment: 512 bytes, unconditionally.** Measured on `novaFurryXL_V160` at real
device dtypes: 2,516 tensors, 6,775.8 MiB raw vs 6,775.9 MiB padded to 512 B —
**0.06 MiB total, 0.0009%**. Exactly one UNet tensor of 1,680 is under 512 B.
Do not build a small-object pool for this. Under-aligning is not free in the
other direction: `at::_scaled_mm` `TORCH_CHECK`s outright (so fp8 families fail
loudly while bf16 ones merely get 10–30% slower from cuBLASLt declining
TMA/tensor-core kernels), and SageAttention's `cp.async.cg.shared.global`
(`src/sage/cp_async.cuh`) requires 16-byte alignment and corrupts or faults
without it.

### 1.6 `Arena` — the full layout, and the carve equation

**The geometry is the whole design. Two ends, nothing in the middle.**

```
 base                                                                    end
  |                                                                       |
  | WEIGHTS ->                     <- FREE ->                 <- SCRATCH  |
  |                                                                       |
  [ slot 0 | slot 1 | ... | slot N ]......................[ pools | job | lanes | ws ]
  ^                              ^                        ^                       ^
  base                    weight_high                 scratch_low               end
        grows RIGHT, long-lived                          grows LEFT, short-lived
```

```cpp
class Arena {
    void*        base;            // ONE cudaMalloc'd span
    std::size_t  capacity;

    // ---- LEFT edge, ascending. Long-lived. Never moves within a layout. ----
    SlotTable    slots;           // weight slots (rings live inside their slot)
    std::size_t  weight_high;     // end of the last slot == left frontier

    // ---- RIGHT edge, descending. Short-lived. Reset at stage boundaries. ----
    WorkspaceBand workspace;      // cuBLAS/cuBLASLt/cuDNN — outermost right
    LaneBand      lanes[kMaxLanes];
    JobBand       job;            // outlives a stage, dies with the job
    PoolArena     pools;          // graph pools + tagger MemPools, refcounted
    std::size_t   scratch_low;    // lowest byte the right side has claimed

    // ---- MIDDLE: free. Owned by nobody. The only place either side grows. ----
    std::size_t free_middle() const { return scratch_low - weight_high; }
};
```

**Why this exact arrangement, and why an earlier draft's was wrong.** That draft
put `WorkspaceBand` on the **low** end adjacent to the weights, and `PoolArena`
in the **middle**. Both are defects, and the second is the serious one:

- **A pool in the middle is the wedge this design exists to eliminate.** A graph
  pool or tagger MemPool is refcounted and outlives individual stages — it is
  precisely an immovable object of unpredictable lifetime. Placed mid-arena it
  pins the two frontiers apart: the weight side cannot grow past it even when
  every lane band is empty, and the scratch side cannot descend past it even when
  every slot is free. That is the *same* failure the production log shows —
  1.9 GiB free to the allocator, zero returned, because every hole sat behind a
  live block — reproduced by construction in our own arena. Nothing whose
  lifetime is not bounded by a stage may ever be placed in the middle.
- **Workspace belongs at the far right, not the left.** It is scratch. Putting it
  beside the weights means the weight frontier can never advance past it, so a
  layout change or a larger checkpoint is blocked by cuBLAS handle scratch that
  has nothing to do with weights. At the right edge, and outermost, it is behind
  everything else that might want to grow left — and since it is reclaimable
  (`clearCublasWorkspacesForStream`, §1.3) it is also the first thing to give
  back when the middle runs thin.

**Left and right are a BIAS, not a fence.** This is the rule, and it is
deliberately weaker than an earlier draft's:

> Placement *prefers* a side based on lifetime. It is never *restricted* to one.
> If a hole exists anywhere in the arena and the request fits it, the request
> gets it. Refusing a request that fits somewhere is not discipline, it is a
> bug — it is exactly the "free memory the allocator would not hand out"
> behaviour this project exists to delete.

So the allocation order for any request is:

1. Try the preferred side for its lifetime (weights left, scratch right).
2. Failing that, try any hole large enough, anywhere — including a weight-side
   hole for a workspace, or the middle for anything.
3. Only then is the request short, and only then does anything get evicted.

**The one thing the bias actually buys** is not a guarantee, it is a tendency:
long-lived things cluster low, short-lived things cluster high, so the *typical*
free region is one contiguous middle rather than N scattered gaps. That is worth
having. It is not worth enforcing at the cost of failing an allocation.

**The one real constraint** — and the reason the earlier draft's pool placement
was wrong — is about *what* you leave in the middle, not *whether* you use it:

> Anything placed in the middle must have a bounded lifetime. A transient, a
> workspace, a lane band: all fine, they are gone by the next stage boundary.
> A graph pool or a refcounted MemPool is **not** fine, because its lifetime is
> unbounded and it becomes a wedge that pins both frontiers apart while the card
> as a whole has room.

So: use the middle freely for anything that dies on a schedule. Never park
something there that outlives a stage.

`weight_high` and `scratch_low` remain the two frontiers and `free_middle()`
remains exact, but they now describe where allocations *tend* to be, not where
they are *allowed* to be.

The carve equation. **This is missing from the first draft and three of its four
subtractive terms are load-bearing.**

```
capacity = free_post                                    // cudaMemGetInfo AFTER prewarm
         - nvenc_reserve_for(this_card)                  // NVENC is outside torch
         - vram_safety_margin_mib
```

where `free_post` is the anchor already captured at `src/main.cpp:967`, measured
*after* the prewarm at `src/main.cpp:918-955` has created the CUDA primary
context and the cuBLAS/cuBLASLt/cuDNN handle scratch.

- **Do not use `budget_bytes`.** Measured on Maltose cuda:6: `card_total` 11,773
  MiB, `free_post` 11,465, context+foreign 307, current `budget_bytes` (=
  `card_total − 256`) **11,517** — 52 MiB *larger* than what the driver will hand
  out. Carving at `budget_bytes` fails at startup on every card.
- **Handle scratch cannot be interposed.** `include/foxburrow/config.hpp:296-305`
  records it as **measured at 259–423 MiB per card**, with the note that without
  it *"the first GEMM on a card already filled to the fence fails with
  CUBLAS_STATUS_ALLOC_FAILED at cublasCreate"*. `vram_prewarm`
  (`config.hpp:304`, default true) becomes a **hard prerequisite of the carve**,
  not a telemetry nicety. Every card must be prewarmed (including the fp8 handle
  family) before any carve.
- **NVENC allocates via `cuMemAllocPitch` on the primary context** plus its own
  DPB (`src/video_encoder.cpp:371-378`), and it does so at the **end** of a video
  job, after 50–90 s of denoise. `src/stage_decomposers.cpp:2564-2565` already
  carries `kNvencSessionFloor = 320 MiB`, deliberately excluded from torch
  accounting, and `src/stage_decomposers.cpp:2870-2889` records the production
  symptom of under-reserving: a 5090 at 30,568/32,607 MiB returning
  `NV_ENC_ERR_UNSUPPORTED_DEVICE`.

- **The NVENC term is PER-PROCESS, not per-card — an earlier draft got this
  wrong and it costs real VRAM on every multi-card burrow.** `SessionGate` is a
  function-local static (`src/video_encoder.cpp:262-264`): **one gate for the
  whole daemon**, with `limit_ = nvenc_max_sessions` (default 6, two below the
  GeForce silicon cap of 8 concurrent encode sessions **per system**). Writing
  the term as `nvenc_max_sessions × kNvencSessionFloor` per device therefore
  over-subtracts by `(N−1) × 6 × 320 MiB` — **13.1 GiB thrown away on an 8-card
  burrow**, spread across every card, for sessions that cannot exist
  simultaneously.

  `nvenc_reserve_for(card)` divides the one process budget
  (`nvenc_max_sessions × kNvencSessionFloor`) across the cards that can actually
  encode — i.e. those whose `deny_capabilities` does not exclude video, since
  NVENC memory is allocated on whichever card runs the encode. On a burrow where
  only some cards do video, the non-encoding cards reserve **zero**.

  Do **not** "fix" this by making `SessionGate` per-card: the cap is silicon and
  system-wide, so 8 cards × 6 sessions would hit
  `NV_ENC_ERR_OUT_OF_MEMORY` — which the gate's own comment notes looks exactly
  like a VRAM problem and is a great way to waste an afternoon. See §8 Q6.

Worked example, Sucrose (5090, `cudaMemGetInfo` total 32,147 MiB, measured
`offpool0_bytes` 727 MiB):

```
  free_post                                     31,420 MiB
  - NVENC 2 sessions × 320                         -640
  - vram_safety_margin_mib                         -256
  = arena capacity                              30,524 MiB
```

**The WorkspaceBand is not optional and it is not on the stack.**
`at::cuda::cublas_handle_stream_to_workspace()` (`libtorch_cuda.so 0x3be4300`) is
a Meyers singleton whose object registers **no `__cxa_atexit`** — deliberately
never destroyed — holding
`std::map<tuple<void*,void*>, pair<at::DataPtr,size_t>>`
(`~/libtorch/include/ATen/cuda/CUDAContextLight.h:92-98`). Each `(handle, stream)`
pair allocates one workspace through **our** `allocate()`
(`at::cuda::setWorkspaceForHandle`, `libtorch_cuda.so 0x3be6640 → 0x3be6700` =
vtable slot 2) and holds it for process lifetime. A workspace created mid-stage
sits permanently at the top of any stack and the clean-edge criterion fails on
the first GEMM.

Mitigation, executed at carve time and **before any stage runs**: call
`at::cuda::setChosenWorkspaceSize()` and `at::cuda::setCUDABlasLtWorkspaceSize()`
(both exported: `libtorch_cuda.so 0x3be4730` / `0x3be4750`), then touch every
`(device, lane stream)` and `(device, pooled capture stream)` pair once. Sizing:
`lanes × 2 handles × 32 MiB`, plus `cudnn_workspace_mib` (default 256,
`config.hpp:275`) as the cuDNN grant. Afterwards, an allocation whose size
matches the workspace size arriving outside carve is **logged loudly** — it means
a stream escaped the prewarm.

### 1.7 Fragmentation — every class, and which ones survive the geometry

Fragmentation is the reason this project exists, so it gets enumerated rather
than asserted. There are six ways a VRAM allocator can fragment. The two-ended
geometry (§1.6) eliminates five of them **by construction** — not by policy, not
by a sweeper, not by a heuristic — and the sixth is a deliberate trade whose cost
is known at carve time.

| # | class | status | why |
|---|---|---|---|
| 1 | **Driver/segment fragmentation** | eliminated | One `cudaMalloc` for the life of the process. There are no segments to strand, nothing is ever returned to the driver, so `cudaMalloc` can never fail after the carve. The production symptom — *1.9 GiB free to the allocator, 0 returned, every hole behind a live block* — has no analogue here because there is no second allocator between us and the driver. |
| 2 | **Weights interleaved with transients** | eliminated | The single largest cause today. Nothing short-lived is ever placed left of `scratch_low`, and nothing long-lived right of `weight_high`. A transient physically cannot land between two weight tensors. |
| 3 | **Immovable objects mid-arena** | eliminated by rule | The rule is about *lifetime*, not *location*: anything unbounded (graph pools, refcounted MemPools) is barred from the middle, because it wedges the two frontiers apart while the card has room. Bounded-lifetime things — transients, workspaces, lane bands — may use the middle freely and are encouraged to (§1.6). |
| 4 | **Intra-band, across stages** | eliminated | Every lane band is `reset_to_empty()` at the stage boundary: `bump = 0`, free list cleared. Fragmentation cannot accumulate past a stage because the band ceases to exist and is re-created. |
| 5 | **Intra-band, within a stage** | bounded, measured | Interior frees are the norm (`h = f(h)` — 1,790 allocations, 760 MiB live against a 62.32 GiB LIFO extent, zero edge retreats), so the free list is doing real work. But the band is a fixed capacity sized from measurement, and the failure mode is a clean "band full" at a known point, not a slow degradation. |
| 6 | **Weight-side holes** | **REMAINS** | The only one. Detailed below. |

**Why the middle is the whole trick.** Both frontiers consume one shared pool of
slack. A card that is running SDXL all day pushes `weight_high` right and leaves
the lanes a large middle; a card doing 2048² decodes pushes `scratch_low` left
and leaves less. Neither side has to be sized correctly in advance, because
neither side has a private reserve that the other cannot reach. This is the
property that a per-region partition — the arrangement an earlier draft
described — destroys: four fixed regions means four separate ways to be full
while the card as a whole has room.

**What the middle costs.** `free_middle()` is exact, always, with no sampling and
no driver query. It is the number every admission decision is made against, and
it is a subtraction of two integers we wrote ourselves. There is no
`cudaMemGetInfo`, no snapshot walk, no reconciliation, and therefore no
possibility of the ledger and the driver disagreeing.

#### The one that remains: holes on the weight side

Slot bases are fixed **for the life of a layout**. That is what preserves the
same-VA property. But a released slot at a low base leaves a **hole**, not more
middle: `weight_high` only falls if the released slot is the topmost one. On a
mixed card the slot the scheduler most wants to release under pressure is the
SDXL UNet at `base+0`, with five slots above it. Freeing it yields 5,056 MiB the
transient bands at the high end cannot reach.

**Decision, stated so nobody has to guess:**

1. Within a layout, slot bases never move. `reset(S)` sets `bump = 0`, zeroes,
   clears `tenant`. The hole stays a hole and is available only to the same
   `ClassKey`.
2. A **layout change** re-carves the entire low end. It is scheduler-initiated,
   requires the card to be quiesced (**every** slot `pins == 0`, no lane band
   non-empty, no live pool, no live Job region), is logged with the before/after
   table, and invalidates all warmth on the card. Between layouts nothing is warm
   anyway, so nothing is lost.
3. **`SlotGroup` is removed.** An earlier draft introduced
   `SlotGroup { rotating: true }` — one slot sized at `max(member slot_bytes)`,
   members taking turns — for families whose components run strictly in sequence
   and cannot co-reside. That draft already conceded it was "a bump pointer with
   a name, not a layout win," and it does not survive contact with the two rules
   above it:

   - Placement is a bias, not a fence, so a component no longer needs a
     pre-reserved home to be loadable. Any hole that fits will take it.
   - Eviction is demand-driven (§1.10): loading LTX's DiT after its text encoder
     evicts the text encoder because the DiT asked for room, not because a
     rotation policy said it was that component's turn.

   Rotation was a workaround for rigid pre-carve. With flexible placement it
   describes something that happens anyway, and a construct that only restates
   the default is a construct that will drift out of sync with it.

   **What was genuinely encoded in it, and where that goes.** One real fact
   lives inside `rotating: true`: *these components are never live at the same
   time.* The allocator cannot derive that from the allocation stream — it looks
   identical to "these happen to not overlap right now." But the **stage DAG
   already knows it**, because it is exactly what the DAG's edges say. So it
   becomes a derived quantity, not a declaration:

   ```
   family_working_set(F) = max over concurrent-stage-sets S of
                             sum(component bytes live in S)
   ```

   For a strictly sequential family that is `max(component)`; for one that holds
   its text encoder across the denoise it is a sum. It is computed from the DAG,
   not asserted in a config, so it cannot be wrong in the direction that matters
   (declaring components non-co-resident when they overlap, which under the old
   scheme silently undersized the slot and failed at load).

   This is the number the scheduler asks "can this card run LTX at all?" — see
   §1.11. It is a *scheduling* input. The allocator itself needs no concept of a
   group.

**Is a hole actually fragmentation?** Mostly no, and the distinction matters.
A hole is a region reserved for one `ClassKey`, sitting empty. When the next
SDXL job arrives it is *exactly* the right size — that is the point of fixed
slots, and the refill costs no allocation at all (§1.4). It only becomes real
waste when the workload **mix** shifts: a card laid out for SDXL that spends an
hour serving LTX is holding 5,056 MiB it cannot use for anything.

So the cost is bounded by, and only by, layout-vs-workload mismatch — which is a
**scheduling** problem, not an allocator problem, and it is answered where
scheduling problems belong (§1.11 layout affinity: keep a card on the family it
is laid out for; make switching expensive; let cards drift toward the engines
that are busiest). The allocator's job is to make the cost *visible and exact* —
`free_middle()` and per-slot occupancy are both precise — so the scheduler can
act on a number instead of a guess.

Two things this explicitly does **not** do, and both are deliberate:

- **No compaction.** Never. Moving a live weight tensor means every `Storage`
  pointing at it is stale, and we do not control every reference torch holds.
  The layout re-carve in (2) is the only relayout, it requires a quiesced card,
  and it is honest about invalidating warmth.
- **No background defragmenter.** There is nothing to defragment. A sweeper is
  what you build when you cannot predict your own layout; this design's whole
  claim is that we can.

### 1.8 Pools and the Job band

`beginAllocateToPool(device, id, filter)` routes; it does not capture.
`markCaptureBegin/End` are a per-device nesting counter and nothing else
(verified: `libc10_cuda.so 0x23350` is lock/`++captures_underway_`/unlock;
`0x232a0` is lock/`TORCH_INTERNAL_ASSERT(>0)`/`--`/unlock). The two are
explicitly distinct (`CUDACachingAllocator.h:156-160`), and foxburrow's tagger is
exactly the non-capture user the comment names.

The **verified** call ordering, which decides everything:

```
capture_begin (libtorch_cuda.so 0xf89910):
    0xf89a04  create_allocate_filter<cudaStream_t>()
    0xf89a2c  slot 26 beginAllocateToPool(capture_dev_, mempool_id_, filter)
    0xf89b05  cudaStreamBeginCapture
    0xf89b3b  slot 28 markCaptureBegin
capture_end (0xf86890):
    0xf868e7  cudaStreamEndCapture     (return code stashed, NOT checked yet)
    0xf86908  slot 29 markCaptureEnd
    0xf86a55  slot 27 endAllocateToPool   ← runs even if endCapture FAILED
reset (0xf88900):
    0xf88c60  at::cuda::clearCublasWorkspacesForStream(capture_stream_)
    0xf88c84  slot 30 releasePool
    0xf88cb8  cudaGraphDestroy / 0xf88cd9 cudaGraphExecDestroy
    — reset() contains NO cudaStreamEndCapture.
replay (0xf871d0): NEVER touches the allocator.
```

Consequences that must be built in:

- Routing keys off the `(device, id, filter)` **stack**, never off the capture
  counter: allocations exist on both sides of the counter while routing is
  active.
- The filter is `std::function<bool(cudaStream_t)>` and must be **evaluated on the
  allocating thread at allocation time**, with the actual allocating stream.
  The real graph filter (`libtorch_cuda.so 0xf84e00`) matches by **capture id**,
  not stream identity, so side streams forked into the same capture route too;
  the tagger's filter (`src/tagger_cache.cpp:104-111`) ignores its stream
  argument entirely and compares `std::this_thread::get_id()`. Never reduce
  either to a stream comparison, never memoise per stream.
- Multiple pools can be open on one device at once — Sucrose's tagger holds one
  open on a card where a generate may be capturing — so it is a stack, walked in
  reverse install order, first accepting filter wins. `endAllocateToPool` removes
  **its own** entry by identity, never by clearing the slot.
- **`endAllocateToPool` frees nothing.** Between it and `releasePool` the pool's
  memory is fully live: for a graph that is the entire window in which `replay()`
  happens, and `reset()` may never happen at all in a long-lived process.
  Reclaiming at `endAllocateToPool` corrupts every replay.
- Pool VAs are recycled only when `use_count == 0` **and** no live region remains.
  Several graphs can share one `MempoolId_t`
  (`~/libtorch/include/ATen/cuda/CUDAGraph.h:115-127`); refcount via
  `createOrIncrefPool` / `getPoolUseCount`.
- **Pool regions must never come from a lane band.** `forward_av`'s intermediates
  are allocated *and freed inside* the capture (`src/ltx_dit.cpp:1558-1562`); on a
  lane band they would be reclaimed at the next stage boundary and the next
  stage's tensors would land at those exact VAs. Every subsequent
  `graph_->replay()` then writes the DiT's intermediates over live tensors, and
  **both jobs produce plausible-looking output.**

**The Job band** holds what crosses stage boundaries:

- StageBus payloads (`include/foxburrow/stage_bus.hpp:1-10` — refcounted by
  declared consumer count). The largest measured instance is the H3 decoded clip,
  `[124,3,768,768]` fp32 = **838 MiB**, published by `h3_vae_decode` and consumed
  by `h3_encode_video` with `h3_audio_decode` running in between. LTX's is 816.75
  MiB. Every SDXL DAG handoff, by contrast, is host memory (`.detach().cpu()` at
  `include/foxburrow/sdxl_pipeline.hpp:455`, `src/pipeline.cpp:1933,2200`), which
  is a property of the **SDXL decomposer**, not of the arena — promote it to a
  stated requirement, because a family that hands a device tensor across a
  boundary silently breaks the clean-edge criterion.
- CUDA-graph **static I/O**: `g_x_` `[1,9216,4096]` bf16 = 72.0 MiB, `g_ctx_` 8.0,
  `g_actx_` 4.0, `g_ax_`, `g_pos_`, `g_sig_` — allocated at
  `src/ltx_dit.cpp:1513-1536`, *before* `capture_begin`, on the default stream,
  inside the `ltx_dit_sample` bracket. They are **ordinary regions**, not pool
  regions, and they must live until `~CUDAGraph`. Popping them at the stage
  boundary puts `ltx_vae_decode`'s tensors on their VAs.

  > **These must be placed DETERMINISTICALLY — same offsets on every capture.**
  > New requirement, from §8 Q4. A CUDA graph bakes kernel parameters — pointer
  > arguments included — into its nodes at capture, and replay uses those exact
  > pointers. Fixed weight slots mean an evicted-and-reloaded component returns
  > to identical addresses, so **eviction no longer invalidates a captured
  > graph**; that is what lets `ltx_vae_decode` keep its exclusive grant *and*
  > its graph, a trade the current design cannot make. The win is lost if the
  > graph's static I/O wanders — the graph then dies on the transient side
  > instead of the weight side, same cause, less obvious symptom. Give graph
  > static I/O a fixed sub-region of the `JobBand`, keyed by
  > `(family, geometry)` exactly as slots are keyed by `ClassKey`.

- At-output LoRA factors — **two lifetimes, not one** (§8 Q9). `l.A`/`l.B` are
  `Job`; the per-call products `xa`/`delta` inside each Linear are `Transient`
  and must be tagged as such explicitly. Band sizing is
  `Σ(rank × (in+out) × elem)` over active LoRAs — rank-sized, tens of MiB at 8
  LoRAs, not gigabytes. Mechanism: `lin->loras.push_back` (`src/lora.cpp:719-737,837-871`)
  attached after the slot is filled, cleared at `loras.clear()` (`:894-916`),
  count and per-tensor size varying per request (rank × up to 8 LoRAs).
- Stage input caches: `LtxDitSampleStage`, `LtxVaeDecodeStage`,
  `LtxConnectStage`, `LtxImageEncodeStage` all return `retriable() == true` and
  take inputs via `take_or_cached`, i.e. a second job-lifetime copy.

### 1.9 Reclaim, pins, and the stream rule

**Reclaim is verified, not trusted.** A component's unload hook drops its
tensors; the frees flow back through us and we watch the exact regions return.
Today a hook can drop a handle while the module stays alive and the ledger still
believes it evicted — that is how the H3 text encoder came to need a special
hard-release. Here it is a per-byte check: `reset(S)` is conditional on
`regions_returned == regions_expected`.

Three behaviours must be **ported verbatim** from `GpuLedger::unload`, not
re-derived:

- **Single-shot claim.** `src/gpu_ledger.cpp:417` sets an `unloading` flag under
  the lock before running the hook. Without it, the runner and a peer both call
  reclaim on one slot, the hook fires twice, and a single-owner module is
  double-dropped (UAF).
- **Throw handling.** `src/gpu_ledger.cpp:438-448` catches, clears the claim, and
  rethrows. Without it a throwing hook strands `unloading = true` and the slot is
  permanently unreclaimable — a slow VRAM leak that wedges placement.
- **Decline is a normal outcome.** `src/gpu_ledger.cpp:450-459` /
  `UnloadOutcome::Declined` — a shared content-addressed payload whose last
  holder has not gone (`include/foxburrow/component_model.hpp:444-466`
  `holders_on() > 0`; `include/foxburrow/device_module_cache.hpp:228-233`
  `use_count > 1`). `reset(S)` must be conditional on the hook returning true;
  a decline leaves bump/tenant/token untouched and the scheduler picks another
  card.

**The hook must run OUTSIDE the arena lock.** This is already the rule and it is
already written in the tree, at `src/gpu_ledger.cpp:417-431`: *"Hook runs OUTSIDE
the lock so it can do heavy work (CUDA frees, empty_cache) + take the owning
cache's mutex without lock-order inversion against get()/register."*
`DeviceModuleCache`'s unload erases the last `shared_ptr` **under its own write
lock** (`include/foxburrow/device_module_cache.hpp:214-241`), so the module
destructor's CUDA frees run with `cache mu_` held; a concurrent
`DeviceModuleCache::get()` holds `cache mu_` and then allocates H2D. If reclaim
ever runs with the arena lock held, the cycle closes and the card wedges with no
log line.

**Pins are the ONE veto.** Port `Gpu::pin_hold` (`src/gpu.cpp:670-688`) and the
counted-pin unwind at `src/gpu_ledger.cpp:1390-1420` verbatim — a blanket unpin
drops pins another holder owns.

**The stream rule — the first draft's version is insufficient.** `Region` carried
a single `StreamId last_stream` + `EventId retire`. A region can legitimately
carry N distinct stream uses:

- `src/shared_module_guard.cpp:140-150` `record_module_stream()` walks
  `parameters(recurse)+buffers(recurse)` and records each against a **consuming
  peer lane's** stream. Sucrose ships `max_parallel = anima:2`: two lanes share
  one content-keyed Anima DiT module.
- `src/ltx_dit.cpp:1141-1152` records a prefetched block filled on the **copy**
  stream and read on the **compute** stream.

Collapsing them keeps only the second and leaves the first lane's reads unfenced.
`include/foxburrow/no_init_layers.hpp:545-560` documents exactly this bug already
fixed once: NVFP4 weights held as loose members were invisible to the walk, *"the
allocator never learned lane B's stream was reading them, and it handed the
memory out mid-GEMM — two identical forwards diverge with a peer running and are
bit-exact alone."*

**The corrected rule:**

```
A region is reusable when  pins == 0
                     AND   for EVERY recorded stream use S,
                           the event recorded on S AT FREE TIME has completed.
```

Two sub-rules that are silent-corruption bugs if missed:

1. **The event is recorded at FREE time, not at `recordStream` time.** Recording
   at `recordStream` time captures a point in the consumer stream *before* the
   consumer's kernels are enqueued; the region looks retired while reads are
   pending. Stock defers to free for exactly this reason.
2. **No retirement while `captures_underway_ > 0` on that device.**
   `cudaEventRecord` inside a capture creates a graph **node**, not a
   host-queryable event; querying it returns stale state and the region looks
   free immediately. Stock avoids this with
   `insert_events_deferred_until_no_capture` (`libc10_cuda.so 0x314c0`, reached
   from `process_events` at `0x31600`). Take the blunt rule.

Storage: attach the stream-use set to the **Slot** for weight regions rather than
to each of ~2,500 regions — a shared module is one tenancy, not 2,500
independent lifetimes. Events come from a recycled pool; never
`cudaEventCreate` on a free path (~5–10 µs × 118 params per LTX block = 50–100 ms
per block).

### 1.10 Who evicts, and when

**There are two eviction paths and conflating them is a design error.** The
distinction is not where the code sits, it is **what restoring the victim costs**:

| | **weight tenancy** | **scratch** |
|---|---|---|
| victim | a loaded model in a slot | cuBLAS/cuDNN workspace, an idle lane's band, a released slot |
| cost to restore | seconds of H2D over PCIe | nothing — it is regenerated on next use |
| who decides | the **scheduler**, ahead of dispatch | **`allocate()` itself**, synchronously |
| why | reloading is a scheduling decision with a measurable cost; making it inside a kernel launch is how you get a 3-second stall attributed to a `conv2d` | there is nothing to decide — dropping a workspace is free and instantaneous |

**Path A — weight slots: ahead of dispatch, never from inside `allocate()`.**
Not because it cannot be made to work, but because it is unnecessary: the
scheduler already knows what it is about to dispatch, and slot sizes are fixed
per `ClassKey`. It makes room *before* the job starts, and the reset executes
**on the runner thread, between stages** — never on the SchedulerDriver thread,
which has no gate at all.

**Path B — scratch: inside `allocate()`, on demand.** This is the path §1.15
describes and it is required, not optional. When libtorch asks for a workspace we
do not consult a forecast and we do not fail: we take the room. In order —
1. any free region anywhere (§1.6 — the bias is not a fence);
2. `clearCublasWorkspacesForStream()` on lanes that are not running (§1.3 — this
   is why the workspace band being reclaimable matters);
3. drained bands of idle lanes;
4. free (untenanted) weight slots, which cost nothing to give up.

Only if all four are exhausted is the request genuinely unservable, and that is a
hard error naming the exact shortfall — not a retry ladder, not a gamble. Path B
never evicts a *loaded* tenant, because that would silently convert an allocation
into a multi-second reload; if the arena is that tight, the scheduler placed the
job on the wrong card and the fix belongs in Path A.

```
scheduler (driver thread, read-only):
    for each candidate card C:
        if !C.arena.can_host(demand):        continue      // structural
        cost = C.arena.switch_cost(demand)                 // §1.11
    pick argmax(value − cost)
    LEASE the slots the winner needs, atomically, under C's arena lock

runner (owns the lane):
    for each leased slot S with tenant != demand.content_key:
        if !S.reclaim():  release lease; report Declined; re-place
        C.arena.reset(S)                                   // bump=0, memset
    convert lease -> pins
    dispatch stage
torch: allocate(weights)   ← the slot already exists; this cannot fail
torch: allocate(scratch)   ← Path B: served, or room taken, then served
```

**The lease is required.** `GpuLedger::admit_activation_pinned`
(`src/gpu_ledger.cpp:1380-1420`) pins every stage token under `admission_mu_` in
the *same* critical section that admits. Splitting "decide" (driver thread) from
"pin" (runner thread) reopens that window: two lanes' placements pick the same
slot in one scheduler tick and the second lane's reclaim tears down weights the
first loaded 40 ms earlier. Symptom is doubled cold-load counts and saturated
PCIe with no eviction-pressure signal, because every decision was individually
correct. An unconverted lease expires after a bounded interval so a failed
dispatch cannot strand a slot.

**The reset gate is per-SLOT, not card-wide.** Gating on `Gpu::quiesce_mu()`
looks right — it is what the defrag escalation uses
(`src/gpu_runner.cpp:823-828`: exclusive `try_lock` AND `inflight_stages()==0`
AND `foreign_aux_inflight()==0`) — but `Gpu::ForeignScope` holds it **shared for
the duration of an entire foreign forward** (`src/image_ops.cpp:114`). On a
tagger-heavy host the exclusive `try_lock` never succeeds, slot resets silently
stop happening, the card stays laid out for the wrong family indefinitely, and
the only evidence is per-family queue depth climbing — because a failed
`try_lock` is a legitimate "defer to next boundary". Gate on `slot.pins == 0`
plus a per-slot reader count, and **count** deferred resets so a permanently
failing gate is visible.

Keep `ForeignScope` and re-point it at the slot-reset gate: it is not purely a
defrag artefact, it is the marker that a foreign thread is mid-forward.

**Allocation never fails, so there is no failure path to be inside.** The one
residual condition — every region in the band `pins > 0` — is a named error that
prints the map. It must not hold the arena lock while doing so: the callback
registered at `src/main.cpp:1010` is pure logging precisely to avoid the
allocator-lock → registry-lock inversion its own comment at `:1005-1009` reasons
about.

**Exclusive transient grants.** Two measured stages demand more transient than
any static per-lane band can hold:

| stage | demand | lane band (measured card) |
|---|---|---|
| SDXL `denoise_hires` 6.29 Mpx | 7,680 MiB | 4,525 MiB (Maltose 4070S, 1 lane) |
| LTX `vae_decode` 768²×121f | 10,445 MiB | 6,278 MiB (Glucose 5090, 1 lane) |

Today both work only because the ledger evicts other components to make room —
the exact eviction §1.10 deletes. **Decision:** `Demand` carries
`exclusive_transient`. A stage that declares it is admitted only when the
scheduler can grant the whole middle **plus** reset every non-pinned slot the
grant requires, atomically, at placement. That keeps "allocation cannot fail"
true. Tiling remains the fallback when even an exclusive grant is short, and the
tile must be **chosen at placement against the granted band**, not inside the
stage against a `cudaMemGetInfo` reading that the arena has made a constant
(§5.3).

### 1.11 Scheduler: layout affinity

```cpp
struct Demand {
    Family                       family;      // from a Stage VIRTUAL, never an op_tag prefix
    StageClass                   stage;
    std::span<const ContentKey>  keep;        // Stage::keep_set(g) — exists today
    Geometry                     geom;        // Stage::footprint_pixels/edge — exist today
    bool                         exclusive_transient;
    // weight_bytes is NOT supplied by the caller: it comes from the SizeClass
    // table, keyed by ClassKey. There is NO transient_reserve field — see below.
};

struct SwitchCost {
    std::size_t evict_bytes;    // slot_bytes whose tenant must change (bookkeeping only)
    std::size_t reload_bytes;   // demand weight bytes − resident_bytes(keep)
    Millis      estimate;       // per (family, subkind) MEASURED rate — see below
};
```

Six queries, all foxburrow surface (none is a c10 vtable slot), all `const`,
all lock-cheap, all answerable for a card that is **not** the current CUDA device
(`src/scheduler.cpp:549` and `:806` both query every candidate without a
`CUDAGuard`):

| query | replaces |
|---|---|
| `bool can_host(const Demand&)` | `gpu_pixel_capacity`/`card_fits`/`card_fits_when_idle` (`src/scheduler.cpp:549-607`) **and** `DriverFeasibilityPredicate::stage_feasible_at_D` (`src/scheduler_driver.cpp:40-75`) — the two gates stop being able to disagree |
| `ContentKey slot_tenant(SlotId)` / `optional<SlotId> slot_for(ClassKey)` | every `EntrySnapshot` label/family/subkind comparison |
| `size_t resident_bytes(span<const ContentKey>)` | `Gpu::warm_bytes` (`src/gpu.cpp:472`), `m_payload_bytes`, `resident_request_bytes` (`src/scheduler.cpp:815-838`) |
| `SwitchCost switch_cost(const Demand&)` | the 120-line eviction-plan build at `src/scheduler.cpp:861-981` |
| `Deficit would_need(const Demand&)` | `effective_cost > free_b` → `plan.sufficient()` → `physically_clearable` |
| `bool all_pinned()` / `PinView pins()` | `unevictable_b` |

`can_host` is **structural and occupancy-independent**: does this card's layout
contain the `ClassKey`, and is `capacity − Σ(slot_bytes that must stay) −
family_working_set(F) ≥ 0`. That is what collapses today's `card_fits` /
`card_fits_when_idle` pair into one answer.

> **There is no `transient_reserve`, and no measured transient peak anywhere in
> this design.** An earlier draft carried a per-`(ClassKey, StageClass, Geometry)`
> reserve table, seeded by `StagePeakMeter`, and made step 6 wait on it. That
> whole apparatus is deleted — see §1.15. We are the allocator; we do not
> predict our own future requests, we service them. The scheduling number above
> is `family_working_set(F)` from §1.7, derived from the stage DAG, and it is a
> *coarse admission gate*, not a forecast: it answers "could this card ever run
> this family", not "how many bytes will step 17 want".

**`SwitchCost::estimate` must be per-`(family, subkind)` and must NOT use the
link rate.** Measured effective host-cache→device rates on Sucrose in one traced
window: `ltx_dit` 2,535 MiB/s, `ltx_gemma` 3,012, `ltx_connector` 3,499,
`sdxl_unet` 5,284, `sdxl_clip_g` 6,625 — a **2.6× spread**, against an advertised
`h2d_gbps` of 31.504. A `SwitchCost` built on the link rate is 10× optimistic and
makes every rotation look free; one built on a single measured switch rate is
2.6× wrong depending on family. The existing broker feed
(`src/sdxl_components.cpp:250-257`, `measured/load_ms` →
`broker_instance().switch_raw_low(sw)`) is the right source but is one number per
PCIe switch; it must become one per `(family, subkind)`. Reuse
`weight_load_ms` / `transfer_ms` / `card_pcie_gbps` (`src/scheduler.cpp:59-111`)
as the body — do not rewrite the PCIe model.

Validation datapoint: Maltose cuda:6 measured loads — CLIP-L 234.7 MiB in
56–77 ms, CLIP-G 1,325.0 in 228–278, UNet 4,897.1 in 1,127–1,654, standalone VAE
159.6 in 29–50. A full SDXL switch is 6,457 MiB / ~1.5–2.0 s of transfer plus
0.1–1.1 s of allocator housekeeping that becomes **zero**.

Cards then **drift** toward whatever is busiest without being pinned. Two guards
it needs: **hysteresis**, so a card commits for a dwell period rather than
flipping on every arrival, and a **starvation term**, so queue age eventually
outweighs switch cost. Size the hysteresis against the **asymmetry**, not the
mean: Sucrose measures LTX→SDXL at 1,242 ms and SDXL→LTX at 4,629 ms — 3.7×.

**Honest scope limit.** `§1.11` presumes a card where two families' weight sets
both fit. Sucrose (32 GiB, SDXL+LTX) is not that card: the two slot tables do not
co-fit (31,723 > 30,524) and SDXL's four slots do not tile into LTX's five. There
is exactly one feasible layout, so `SwitchCost` has nothing to choose between and
hysteresis guards a flip that cannot happen. Layout affinity is a win on
12–16 GiB image-only cards and on ≥48 GiB mixed cards. Do not sell it on 32 GiB
with video in the mix. See §7.6.

### 1.12 Region types — sized for the call rate

Measured allocation counts, which set the budget:

| population | count | note |
|---|---|---|
| SDXL UNet forward | **1,790** | ~1 allocation per kernel launch |
| SDXL 30-step denoise | **~53,700** | at ~100–200 ms/step ⇒ ~26,000 alloc/s **per lane** |
| + 8 at-output LoRAs | **×4–5** | 743 Linears × 1–2 extra allocations each |
| LTX resident DiT load | **~8,300** | of which **1,344 are zero-size sentinels** |
| SDXL checkpoint | **2,516** tensors | median 2,560 B; 48% of UNet tensors ≤ 4 KiB |
| LTX streamed forward | **5,664** weight allocs | 48 blocks × 118 params, **per forward** |

**Budget: ≤300 ns per alloc+free pair, zero host malloc on the path, one
uncontended lock.** At 9 devices × 4 lanes that is up to ~234,000 calls/s
process-wide; every 1 µs added costs 2.6 ms/step ≈ 1.3–2.6% end-to-end, spread
across 1,790 call sites so it will not show as a hot spot in a profile.

That forces the types:

```cpp
struct TransientRegion {        // 32 bytes, POD, in a reserved std::vector
    void*         base;
    std::uint32_t size_shift;   // 512B units
    std::uint32_t owner_id;     // INTERNED at scope entry. Never a std::string.
    std::uint16_t pins;
    std::uint16_t flags;        // dead / retained / bucket
};

struct WeightRegion {           // richer; ~2,500 per slot, allocated once per load
    void*         base;
    std::size_t   size;
    std::uint32_t owner_id;
    std::uint32_t reclaim_idx;  // index into a side table. NEVER an inline std::function.
    SteadyTime    last_used;
    std::uint16_t pins;
};
```

`Region` as first drafted — `OwnerTag owner` + `Reclaim reclaim` — costs two host
mallocs and a string copy per allocation if those are `std::string` and
`std::function`. At up to 420,000 transient allocations per LoRA-heavy SDXL job
that is ~800,000 jemalloc round-trips per job inside the eager launch path, and
it works directly against the `dirty_decay_ms:10000` purge policy the daemon
ships (`src/jemalloc_conf.cpp:20-22`).

`getDeviceStats`'s three consumed scalars are maintained as relaxed atomics on
the alloc/free path so the query never takes the lock (§2, slot 9).

### 1.13 Ring slots — block streaming

`BlockPrefetcher::allocate_storage_` (`include/foxburrow/block_prefetcher.hpp:104-140`,
`src/block_prefetcher.cpp:223-238`) allocates **fresh** GPU storage per parameter
per block on a copy stream, and `wait_for_next()` pops the **oldest** — FIFO, the
exact inverse of LIFO. Measured per-block shape:

| family | blocks | params/block | bytes/block |
|---|---|---|---|
| LTX | 48 | 118 | 760 MiB |
| MiniMax-H3 | 52 | 22 | 208 MiB |
| Z-Image | 30 | 23 | 189 MiB |
| Flux2 | 32 | 12 | 416 MiB |

A streaming LTX forward is 5,664 weight allocations + 5,664 frees; over ~50
sampler steps, ~283,000 alloc/free pairs of ~6.4 MiB median per job, interleaved
with each block's own compute transients. On a lane band the frees arrive out of
order by construction (block *k+2* is allocated before block *k* is freed) and on
the wrong stream. In a bump slot the slot must be sized for the whole model,
defeating streaming entirely.

**This is the ONLY streaming mechanism in the tree** (§0.2), and it is not
specific to the four families in the table above. Those are merely the ones that
stream *today*. The ring is keyed by layout and reachable from the shared
loading path, so an SDXL UNet on a 2 GB card streams through exactly this, as
does a text encoder, as does a VAE. Any engine that grows its own block window
is a bug.

**Decision: a `RingSlot` of `lookahead+1` fixed sub-slots**, sized at the largest
block's device footprint, indexed `(block_index % ring_depth)`, with the block's
params bump-allocated into the ring entry in `named_parameters()` order. That
turns 283,000 alloc/free pairs per LTX job into **zero allocations** and makes the
streamed footprint exactly `ring_depth × max_block_bytes` — genuinely
deterministic, which is what the design wants and cannot get from a bump cursor.
`prefetch_depth` becomes a static `SizeClass` property, which is also what
`src/block_prefetcher.cpp:108-190`'s free-VRAM net-benefit scan is being deleted
in favour of.

The ring's retire event must come from `copy_stream_`
(`src/block_prefetcher.cpp:296-304`), **not** the current stream, and the compute
stream must be added via `recordStream` — `ltx_record_compute_stream`
(`src/ltx_dit.cpp:1141-1152`) exists for exactly this and must keep working.

### 1.14 Zero-size allocations

`allocate(0)` and `raw_alloc(0)` return a `DataPtr` with a **null data pointer**
carrying the correct CUDA device, enter **no** map entry, and **do not advance
any bump cursor**. This is what stock does and torch relies on zero-size DataPtrs
carrying a device.

It is not a corner case here: every native-NVFP4 and every prequantised-fp8
Linear sets `l->weight.set_data(at::empty({0}, …device(device)…))` as a sentinel
(`src/ltx_dit.cpp:541,590`; `src/minimax_h3_dit.cpp:648-651`;
`src/gemma3_encoder.cpp:257,287`) — **1,344 per LTX resident DiT load**, 200 per
H3 DiT, plus the encoders'. A bump allocator that returns `base+bump` without
advancing hands the same VA to 1,344 distinct regions and the address-keyed map
collides; one that advances makes the bump cursor a function of how many modules
took the quantised branch, so the layout shifts between two checkpoints that
differ only in quantisation coverage.

Exclude zero-size from the step-1 shadow comparison, or they read as divergence.

---
### 1.15 Demand-driven servicing — why there is no prediction anywhere

An earlier draft was built around forecasting: measure every stage's transient
peak, build a per-`(ClassKey, StageClass, Geometry)` reserve table, pin
`cacheInfo` to that constant, and make admission a comparison against the
forecast. That is deleted in full. It was solving a problem that only exists for
an allocator that does not own its memory.

**The model, in one line:** a request arrives, we make room, we serve it.

```
allocate(n, lifetime):
    1. try the preferred region for `lifetime`            (bias, §1.6)
    2. try any free region large enough, anywhere         (holes are fair game)
    3. evict until step 2 succeeds                        (§1.10)
    4. serve
```

There is no step where we consult a table of what we thought this call would ask
for. **We are the allocator.** The size is in our hand at the moment we need it;
predicting it is strictly worse than reading it.

**Workspaces work exactly the same way.** When cuBLAS or cuDNN wants scratch, it
asks. We evict until we can satisfy the ask, and we hand it over. The only
subtlety is that `cacheInfo` is a *question*, not a request — cuDNN asks how much
is available and then picks an algorithm to fit the answer (§2). So we answer it
with a policy number: **what we are willing to make available**, which includes
what we would evict to get there. Not "what happens to be free right now", which
is what makes the chosen algorithm a function of unrelated activity on the card;
and not a pre-measured constant, which is what the forecasting draft did. A
number we choose, that we can always honour, because we control eviction.

**What this deletes, concretely:**

- `StagePeakMeter` in its entirety, and its 10 `Probe` / 11 `predicted_max`
  sites. Not "after it seeds a table" — there is no table.
- `SizeClass::transient_reserve` (§1.11).
- Step 2 of §3, whose only purpose was to produce that table.
- §8 Q1 — *"is `StagePeakMeter` lane-isolated, and where does 13,163 MiB come
  from?"* The question is moot. It asked whether a measurement we no longer take
  is contaminated. Note the *underlying* fact it was chasing stays interesting
  and is now answered structurally rather than by measurement: the 13,163 MiB
  figure came from cuDNN being handed the free pool by `cacheInfo` and keeping a
  multi-GiB plan. Under this design `cacheInfo` never returns the free pool, so
  the pathology cannot recur — which is why nobody needs to measure it.
- The `max(measured, formula)` ratchet in `vram_cost::resolve`, which could
  never be walked back down once a bad measurement landed.

**What it does not delete.** Two numbers survive because the *scheduler* needs
them, and both are structural rather than forecast:

| number | source | used for |
|---|---|---|
| `family_working_set(F)` | the stage DAG (§1.7) | "can this card ever run this family" |
| `SwitchCost::estimate` | measured per-`(family, subkind)` H2D rates | ranking placements |

Neither is on the allocation path. If either is wrong, a job goes to a
suboptimal card; nothing OOMs, because admission at the arena is exact.

## 2. Exact torch interface — the contract

`class FbCudaAllocator final : public c10::cuda::CUDAAllocator`.

**Vtable layout, VERIFIED.** `nm -C libc10_cuda.so` gives
`vtable for c10::cuda::CUDACachingAllocator::Native::NativeCachingAllocator` at
file offset **`0x74898`**; `0x74898` is offset-to-top, `0x748a0` is typeinfo, slot
*n*'s function pointer is at **`0x748a8 + 8n`**. **55 slots (0–54)**; `0x74a60`
onward is the next object. Recovered by reading `R_X86_64_RELATIVE` addends from
`readelf -W -r` and mapping to `nm --defined-only`, then cross-checked against 8
real indirect call sites. The vtable is a **single linear chain** —
`c10::Allocator` virtuals (0–5), then `c10::DeviceAllocator`'s new virtuals
(6–12), then `c10::cuda::CUDAAllocator`'s new virtuals (13–54). No multiple
inheritance, no secondary vtable, no thunks. `final` on our class lets the
compiler devirtualize internally and changes nothing torch sees.

Declaration order in `~/libtorch/include/c10/cuda/CUDACachingAllocator.h:126-295`
**is** the vtable order, so that header is the authoritative override checklist.

Call-site counts below are **lower bounds**: two independent disassembly scans of
`libtorch_cuda.so`'s `.text` resolved 1,074 of 1,170 allocator-GOT reference
sites (91.8%); the register-tracking scan missed slots 26/28/29/31/32/33/34 that
targeted disassembly then proved exist. "Zero callers" means "zero observed
across both scans of `libtorch_cuda.so` plus targeted scans of `libc10_cuda.so`,
`libtorch_cuda_linalg.so` and `libtorch_nvshmem.so`". **The zero-caller set
depends on `libtorch_python.so` not being present in `~/libtorch/lib`** — it is
not, and foxburrow is a C++ daemon. Slots 40–45 and 51/52 are dead *only* because
of that. Re-run the vtable-offset xref on every torch bump; it is one `objdump`
pipe and takes minutes.

### 2.0 The whole table

| # | off | signature (`CUDACachingAllocator.h` / `Allocator.h` / `CachingDeviceAllocator.h`) | base | libtorch callers | fox callers | **our action** |
|---|---|---|---|---|---|---|
| 0 | 0x00 | `~CUDAAllocator()` [complete] | dflt | — | — | real dtor, tears arena down |
| 1 | 0x08 | `~CUDAAllocator()` [deleting] | dflt | — | — | **must never execute** — static lifetime |
| 2 | 0x10 | `DataPtr allocate(size_t)` `Allocator.h:184` | **pure** | **1,225** sites / 523 fns; +27 in linalg | all | IMPLEMENT — the hot path |
| 3 | 0x18 | `bool is_simple_data_ptr(const DataPtr&) const` `Allocator.h:199` | virt, out-of-line dflt | 3 sparse-CSR fns | 0 | **do NOT override** — satisfy by `ctx==data` |
| 4 | 0x20 | `DeleterFnPtr raw_deleter() const` `Allocator.h:205` | dflt → `nullptr` | CUDAGraph, rpc, sparse | 0 | OVERRIDE → one constant `&fb_cuda_free` |
| 5 | 0x28 | `void copy_data(void*,const void*,size_t) const` `Allocator.h:226` | **pure** | c10d symm-mem, AccumulationBuffer; 2 in nvshmem | 0 | `cudaMemcpyAsync` D2D on current stream |
| 6 | 0x30 | `bool initialized()` `CachingDeviceAllocator.h:224` | **pure** | `changeCurrentAllocator` | 0 | true once `init()` ran |
| 7 | 0x38 | `void emptyCache(MempoolId_t = {0,0})` `:228` — **no DeviceIndex** | **pure** | cuDNN `findAlgorithms` ×3, `run_single_conv`, `~MemPool` | **38** | IMPLEMENT, no-op wrt live |
| 8 | 0x40 | `void recordStream(const DataPtr&, c10::Stream)` `CUDACachingAllocator.h:142-145` | non-pure adapter | c10d, `_segment_reduce` | — | **do NOT override** — inherit |
| 9 | 0x48 | `DeviceStats getDeviceStats(DeviceIndex)` `:237` | **pure** | none | **13** | IMPLEMENT, O(1), lock-free |
| 10 | 0x50 | `void resetAccumulatedStats(DeviceIndex)` `:241` | **pure** | TunableOp, c10d; 1 nvshmem | 0 | trivial clear |
| 11 | 0x58 | `void resetPeakStats(DeviceIndex)` `:244` | **pure** | TunableOp | 3 | IMPLEMENT — meter depends on it |
| 12 | 0x60 | `pair<size_t,size_t> getMemoryInfo(DeviceIndex)` | **CONCRETE** `:288-294` | CUDAGraph, c10d | 0 | **MUST OVERRIDE** — see 2.1 |
| 13 | 0x68 | `void* raw_alloc(size_t)` `:128` | **pure** | **180** sites / 132 fns; +4 nvshmem | — | IMPLEMENT |
| 14 | 0x70 | `void* raw_alloc_with_stream(size_t, cudaStream_t)` `:129` | **pure** | cuDNN, TunableOp | 0 | IMPLEMENT — stream from ARG |
| 15 | 0x78 | `void raw_delete(void*)` `:130` | **pure** | **203** sites / 118 fns | — | IMPLEMENT |
| 16 | 0x80 | `void init(int device_count)` `:131` | **pure** | `CUDAHooks::init` | 1 | idempotent, **does not carve** |
| 17 | 0x88 | `double getMemoryFraction(DeviceIndex)` `:132` | **pure** | none | 0 | return last set, default 1.0 |
| 18 | 0x90 | `void setMemoryFraction(double, DeviceIndex)` `:133` | **pure** | none | 1 | record + log once; caller deleted |
| 19 | 0x98 | `vector<StreamSegmentSize> getExpandableSegmentSizes(DeviceIndex)` `:134` | **pure** | `end_capture_to_conditional_node` | 0 | return `{}` |
| 20 | 0xa0 | `void enable(bool)` `:136` | **pure** | cuDNN (inferred, 3) | 0 | throw if `false`; no-op if `true` |
| 21 | 0xa8 | `bool isEnabled() const` `:137` | **pure** | internal to stock `raw_deleter` | 0 | **`true`, unconditionally** |
| 22 | 0xb0 | `void cacheInfo(DeviceIndex, size_t* largestBlock)` `:138` | **pure** | 5 fns, all cuDNN/cuSPARSELt | 1 | IMPLEMENT — see 2.2 |
| 23 | 0xb8 | `void* getBaseAllocation(void*, size_t*)` `:139` | **pure** | `is_cuda_caching_allocator_tensor` | 0 | one map lookup |
| 24 | 0xc0 | `void recordStream(const DataPtr&, CUDAStream)` `:141` | **pure** | `CUDAGuardImpl::recordDataPtrOnStream`, `record_stream_cuda`, c10d, rpc | 4 | IMPLEMENT — see 2.3 |
| 25 | 0xc8 | `SnapshotInfo snapshot(MempoolId_t={0,0}, bool traces=true)` `:146` | **pure** | `_memory_snapshot_pickled` (py), c10d | 2 | IMPLEMENT **coalesced** — see 2.4 |
| 26 | 0xd0 | `void beginAllocateToPool(DeviceIndex, MempoolId_t, function<bool(cudaStream_t)>)` `:149` | **pure** | `CUDAGraph::capture_begin`, `begin_capture_to_if_node`, c10d | 1 | IMPLEMENT — filter stack |
| 27 | 0xd8 | `void endAllocateToPool(DeviceIndex, MempoolId_t)` `:153` | **pure** | `capture_end`, c10d | 1 | stop routing ONLY. Free nothing. |
| 28 | 0xe0 | `void markCaptureBegin(DeviceIndex)` `:161` | **dflt `{}`** | `capture_begin` | via LTX | IMPLEMENT — freeze retirement |
| 29 | 0xe8 | `void markCaptureEnd(DeviceIndex)` `:162` | **dflt `{}`** | `capture_end` | via LTX | IMPLEMENT — unfreeze, assert >0 |
| 30 | 0xf0 | `void releasePool(DeviceIndex, MempoolId_t)` `:163` | **pure** | `~MemPool`, `CUDAGraph::reset`, c10d | — | **MANDATORY** — decref |
| 31 | 0xf8 | `int getPoolUseCount(DeviceIndex, MempoolId_t)` `:164` | **dflt THROW** | `MemPool::use_count` | — | **MANDATORY** |
| 32 | 0x100 | `void createOrIncrefPool(DeviceIndex, MempoolId_t, shared_ptr<CUDAAllocator> = nullptr)` `:173` | **dflt THROW** | `MemPool::MemPool` | 1 | **MANDATORY**; reject non-null 3rd arg |
| 33 | 0x108 | `void setUseOnOOM(DeviceIndex, MempoolId_t, bool)` `:183` | **dflt THROW** | `MemPool::MemPool`, `~MemPool` | — | **MANDATORY** — record, no-op |
| 34 | 0x110 | `void setNoSplit(DeviceIndex, MempoolId_t)` `:193` | **dflt THROW** | `MemPool::MemPool` | — | **MANDATORY** — accepted no-op |
| 35 | 0x118 | `bool checkPoolLiveAllocations(...)` `:202` | dflt THROW | none | 0 | named throw |
| 36 | 0x120 | `ShareableHandle shareIpcHandle(void*)` `:212` | **pure** | none | 0 | named throw |
| 37 | 0x128 | `shared_ptr<void> getIpcDevPtr(string)` `:213` | **pure** | none | 0 | named throw |
| 38 | 0x130 | `bool isHistoryEnabled()` `:214` | dflt THROW | none | 0 | override → `false` |
| 39 | 0x138 | `shared_ptr<GatheredContext> getContextForPointer(const void*)` `:221` | dflt `nullptr` | none | 0 | inherit |
| 40 | 0x140 | `void recordHistory(bool, CreateContextFn, size_t, RecordContext, bool, const vector<string>&)` `:225` | **pure** | `_record_memory_history` (py only) | 0 | named throw |
| 41 | 0x148 | `void recordAnnotation(const vector<pair<string,string>>&)` `:232` | dflt `{}` | py only | 0 | inherit |
| 42 | 0x150 | `void pushCompileContext(string&)` `:234` | dflt `{}` | py only | 0 | inherit |
| 43 | 0x158 | `void popCompileContext()` `:235` | dflt `{}` | py only | 0 | inherit |
| 44 | 0x160 | `void setUserMetadata(const string&)` `:236` | dflt `{}` | none | 0 | inherit |
| 45 | 0x168 | `string getUserMetadata()` `:237` | dflt `""` | none | 0 | inherit |
| 46 | 0x170 | `void attachOutOfMemoryObserver(OutOfMemoryObserver)` `:240` | **pure** | none | 1 | store; must not throw |
| 47 | 0x178 | `void attachOomRejectionObserver(OomRejectionObserver)` `:241` | **pure** | none | 1 | store; must not throw |
| 48 | 0x180 | `void attachAllocatorTraceTracker(AllocatorTraceTracker)` `:243` | **pure** | `c10d::attachAllocatorHooks` | 0 | store, never invoke |
| 49 | 0x188 | `void enablePeerAccess(DeviceIndex, DeviceIndex)` `:251` | **pure** | **inside libc10_cuda.so** | — | IMPLEMENT |
| 50 | 0x190 | `cudaError_t memcpyAsync(void*,int,const void*,int,size_t,cudaStream_t,bool)` `:266` | **pure** | `copy_device_to_device` | — | **IMPLEMENT** — see 2.5 |
| 51 | 0x198 | `shared_ptr<AllocatorState> getCheckpointState(DeviceIndex, MempoolId_t)` `:274` | **pure** | none | 0 | named throw |
| 52 | 0x1a0 | `CheckpointDelta setCheckpointPoolState(DeviceIndex, shared_ptr<AllocatorState>)` `:277` | **pure** | none | 0 | named throw |
| 53 | 0x1a8 | `DataPtr allocateWithAddress(size_t, void*)` `:280` | dflt THROW | `resize_bytes_cuda_with_addr` | 0 | implement (trivial in a bump arena) |
| 54 | 0x1b0 | `string name()` `:287` | **pure** | libc10_cuda ×2; interpolated into every defaulted `TORCH_CHECK` | — | return `"foxburrow"` |

**Not vtable slots, but part of the surface:**

- `c10::Allocator::clone` (`Allocator.h:195`) and
  `raw_allocate`/`raw_deallocate` (`:208-217`) are **non-virtual** and built on
  slots 2/4/5. Get those right and these follow. `raw_allocate` hard-asserts
  `dptr.get() == dptr.get_context()` at `:210`.
- `c10::CachingAllocator::setAllocatorSettings`
  (`~/libtorch/include/c10/core/AllocatorConfig.h:372`, re-exported at
  `~/libtorch/include/c10/cuda/CUDAAllocatorConfig.h:229`) is a **free function on
  a global config singleton**, not a slot. `src/main.cpp:169` and `:445` call it;
  after the swap it keeps parsing strings into an object nobody reads. **Delete
  both call sites and the INI key in the same commit as the swap** — do not try
  to intercept it.
- `c10::cuda::CUDACachingAllocator::get()` (`:304-306`) plus the 46 inline
  wrappers at `:309-532` are the only entry points and every one re-reads the
  atomic.

### 2.1 The swap — TWO stores, not one

`BackendStaticInitializer::BackendStaticInitializer()` (`libc10_cuda.so 0x29180`)
registers the allocator **twice**:

```
0x292ca  mov  $0x1,%edx                      ; priority = 1
0x292d2  call c10::SetAllocator@plt           ; → c10::allocator_array[kCUDA]
0x292df  mov  <GOT>,%rax
0x292e6  xchg %rbx,(%rax)                     ; → CUDACachingAllocator::allocator (0x75800)
```

`c10::GetAllocator(kCUDA)` and `c10::getDeviceAllocator(kCUDA)`
(`~/libtorch/include/c10/core/CachingDeviceAllocator.h:256-265`, which also
`dynamic_cast`s to `DeviceAllocator*`) read the **registry**, not the atomic.
Storing only the atomic leaves two allocators live, each believing it owns the
card.

```cpp
// SINGLE-THREADED, before any worker thread exists.
c10::SetAllocator(c10::DeviceType::CUDA, &fb_allocator(), /*priority=*/1);  // registry FIRST
c10::cuda::CUDACachingAllocator::allocator.store(&fb_allocator());          // atomic SECOND
TORCH_CHECK(c10::GetAllocator(c10::DeviceType::CUDA) == &fb_allocator());   // assert + LOG
```

Registry first because it has no readers yet; `c10::SetAllocator` is two plain
non-atomic stores (`libc10.so 0x39480`) and `Allocator.h:283-284` states *"this is
not thread-safe, and we assume this function will only be called during
initialization."* Priority 1 is the minimum that satisfies the unsigned `>=` test
at `libc10.so 0x3948e`.

**`libtorch_cpu.so` has NO relocation for the atomic** — verified: exactly four
shared objects do (`libc10_cuda.so` GOT `0x74f30`, `libtorch_cuda.so`
`0x17ce14b8` with **1,170** references, `libtorch_cuda_linalg.so` `0x24e9f10`
with 32, `libtorch_nvshmem.so` `0x3b4db0` with 5). `libtorch_cpu.so` imports only
`c10::GetAllocator`. That is the concrete reason the registry half is not
theoretical: `Storage::create_legacy`
(`~/libtorch/include/c10/core/Storage.h:93`),
`TensorImpl::raw_mutable_data`'s null-allocator fallback (`TensorImpl.h:2318`)
and all of `at::accelerator::*`
(`~/libtorch/include/ATen/DeviceAccelerator.h:87-114`) go through it.

**Do NOT use `torch::cuda::CUDAPluggableAllocator::changeCurrentAllocator`.**
Verified at `libtorch_cuda.so 0x3c9af00`: it opens with
`TORCH_CHECK(!allocator.load()->initialized(), "Can't swap an already
initialized allocator")` (string at `.rodata 0x48920a0`,
`CUDAPluggableAllocator.cpp:394`), and `initialized()` is true the moment
`CUDAHooks::init` has run. It also never calls `c10::SetAllocator`.

**`getMemoryInfo` (slot 12) is the single most missable slot** because it is
neither pure nor empty — the base class implements it concretely as `CUDAGuard +
cudaMemGetInfo` (`CUDACachingAllocator.h:288-294`). Inherit it and, once we own
the card, it reports near-zero free forever. Return
`{arena_free_for_device, arena_capacity_for_device}`.

### 2.2 `cacheInfo` (slot 22) is a budget grant, and it is a promise

`at::native::get_available_workspace()` (`libtorch_cuda.so 0xfed490`) is
literally, in full:

```
movq $0x0,0x8(%rsp)        ; largest = 0
<load allocator atomic>
call *0xb0(%rax)           ; cacheInfo(device, &largest)
mov  0x8(%rsp),%rax        ; return largest
ret
```

Its consumers, **verified complete — 5 functions**: `get_available_workspace`,
`at::native::generate_and_filter_plans(...)` [cuDNN v8 frontend],
`at::native::algorithm_search<cudnnConvolution{Fwd,BwdData,BwdFilter}AlgoPerfStruct>::findAlgorithms`
[cuDNN v7], and `at::native::_cslt_compress(const Tensor&)` [cuSPARSELt]. The
frontend's plan filter is compiled in — the strings
`"[cudnn_frontend] Error: Skipping plan since workspace violation. Requires "`,
`"Workspace size is too large."` and `"No valid execution plans built."` are all
present in `libtorch_cuda.so`.

**Contract:**

- Must **write** `*largestBlock`. An early return, an exception, a non-CUDA
  device — anything that leaves it at zero — makes cuDNN filter out *every* plan
  as a workspace violation and the convolution **throws** (`no engine config
  found`); it does not fall back to a smaller plan. With the OOM ladder deleted
  there is nothing behind it.
- Must be a **stable number we choose**, not live occupancy — and not a measured
  peak either. This is the one slot where torch asks a *question* rather than
  making a *request* (§1.15), so we answer with policy: **the workspace budget we
  are willing to honour for this family/stage**, which we can always honour
  because we control eviction. `cudnn_workspace_mib` (default 256) is that
  number today and stays that number; it does not come from a `StagePeakMeter`
  table, because there isn't one.
  cuDNN takes the **largest** plan that fits under the answer, and (crucially)
  `at::globalContext().setBenchmarkCuDNN(false)` (`src/main.cpp:308-317`) means
  the v8 heuristic path runs **once per unique conv shape** and the chosen plan
  is **cached for the process lifetime**. Answer with live occupancy and the
  first 1024² VAE decode that happens while a sibling lane holds 8 GiB locks in a
  low-workspace tactic **forever** — a permanent conv regression on that card,
  no error, no log line, no correlation to anything.
- The granted bytes must be **honourable on demand**, so the grant is a promise
  the very next `allocate()` from the same stage can collect. Two ways to keep
  that promise and both are legitimate: physically reserve it in the band up
  front, or leave it unreserved and evict to cover it when the request arrives
  (§1.15). Reserving is simpler and is the default; evicting-to-cover is what
  makes a large grant safe on a tight card. What is **not** allowed is answering
  with a number we have no plan to honour, because cuDNN treats a short
  allocation as a workspace violation and throws.
  `cudnn_workspace_mib` (default 256, `config.hpp:275`, per-card overridable)
  moves home from a reservation addend (`src/gpu.cpp:361 kCudnnWs`,
  `include/foxburrow/sdxl_pipeline.hpp:414`) to being what `cacheInfo` returns.
- "We run transformers, not convs" is **not** an escape: `_cslt_compress` is on
  the same path, and the LTX/H3/Wan/Anima video VAEs are conv3d stacks.

The parallel lever for cuBLAS/cuBLASLt is **not** `cacheInfo` — it is
`at::cuda::setChosenWorkspaceSize(size_t)` and
`at::cuda::setCUDABlasLtWorkspaceSize(size_t)`, both exported
(`libtorch_cuda.so 0x3be4730` / `0x3be4750`), read by `getNewWorkspace()` /
`getNewCUDABlasLtWorkspace()` (`0x3be6600` / `0x3be65c0`) immediately before they
call our `allocate()`. So foxburrow dictates **three** library workspace budgets
through **two** mechanisms.

**Live evidence this already misfires.** `StagePeakMeter` has committed
**13,163 MiB** for the key `('sdxl:vae_decode', hash_shape({96,2}))` — the log
shows `hold=13419 MiB [act=13163+cudnn=256]` for a 2048² decode — against a tile
selector predicting 1,286 MiB and an allocation trace measuring 1,795 MiB live.
Two candidate causes, both of which matter: `get_available_workspace` returned the
free pool and cuDNN kept a multi-GiB plan; **or** `StagePeakMeter::Probe`
(`src/stage_peak_meter.cpp:104-127`) subtracts a baseline from a **device-wide**
`allocated_bytes[0].peak` with no lane isolation, so a peer lane's allocation is
attributed to the VAE decode. An earlier draft raised this as blocking open
question **Q1**; it is now **withdrawn** (§8). Neither cause needs
disambiguating, because neither survives: `cacheInfo` no longer returns the free
pool (so cuDNN cannot select a multi-GiB plan by accident), and there is no
`transient_reserve` for a contaminated measurement to seed (§1.15). The figure is
retained here only as the worked example of what `cacheInfo` must never do.

### 2.3 `recordStream` (slot 24) — the data-corruption slot

Stock body, **verified** at `libc10_cuda.so 0x32b30`:

```
0x32b3x  if (!ptr.get()) return;
0x32b45  lea local_raw_delete,%rdx
0x32b54  if (ptr.get_deleter() != &local_raw_delete) return;   ← SILENT no-op
0x32b73  block = get_allocated_block(ptr);
0x32b7e  TORCH_INTERNAL_ASSERT(block, "No allocated block can be found");
0x32bcc  if (stream == block->stream) return;
0x32bd2  block->stream_uses.insert(stream);
0x32bde  if (captures_underway_) { if (is_capture_context()) → deferred map }
```

Highest-volume caller is invisible in the source:
`c10::cuda::impl::CUDAGuardImpl::recordDataPtrOnStream`
(`~/libtorch/include/c10/cuda/impl/CUDAGuardImpl.h:248-252`), which fires for
**every** `DataPtr` crossing a stream through the `DeviceGuardImplInterface`
surface, far beyond the four explicit foxburrow sites
(`src/minimax_h3_dit.cpp:1309`, `src/s3_dit.cpp:437`,
`src/shared_module_guard.cpp:146`, `src/video_encoder.cpp:1264`). Also
`ivalue::Future::synchronizeWithCurrentStreams`
(`~/libtorch/include/ATen/core/ivalue_inl.h:1207-1222`).

**Our contract:**

```
compare BEFORE you resolve:
  1. null pointer                        → return
  2. pointer outside every arena span    → THROW, naming pointer + owner tag
  3. stream == region's only stream use  → return
  4. otherwise                           → add (stream) to the use set of the
                                            REGION for transients, or of the SLOT
                                            for weight regions
```

Rule 2 is the deliberate divergence from stock. Stock's `deleter != mine →
silent return` would make every foxburrow cross-lane guard degrade to a no-op
with **no log line**, and the failure mode is the already-diagnosed one at
`include/foxburrow/no_init_layers.hpp:549-556`. In an allocator that owns every
byte, a foreign device pointer arriving here is by definition unattributed.

Per-`SLOT` use sets are not an optimisation, they are a requirement:
`record_module_stream` walks 685 params + 224 `weight_fp8` + 224 `weight_scale` =
**1,133** calls per Anima stage entry, and an LTX DiT is 9,643. Provide a batch
entry point that takes the arena lock **once** for the whole walk.

Event recording is at **free** time (§1.9). No retirement at all while
`captures_underway_ > 0` on that device.

### 2.4 `snapshot` (slot 25) — must be COALESCED

Payload types: `SegmentInfo` / `BlockInfo` at
`~/libtorch/include/c10/core/CachingDeviceAllocator.h:84-110`; `SnapshotInfo` at
`~/libtorch/include/c10/cuda/CUDACachingAllocator.h:80-85`.

Fields **actually read** in this tree (`src/gpu_ledger.cpp:941-982`):
`seg.device`, `seg.owner_private_pool_id.{first,second}`, `seg.is_expandable`,
`seg.total_size`, `seg.allocated_size`, `seg.blocks[].{allocated,size}`. Nothing
reads `address`, `requested_size`, `active_size`, `stream`, `is_large`,
`registration_counter`, `block.requested_size`, `block.gc_counter`,
`block.active`, `context_when_allocated`, `device_traces`,
`external_annotations` or `config_metadata`.

Three hard requirements:

1. **`blocks` must be an address-ordered, gap-free partition of the segment.**
   `src/gpu_ledger.cpp:962-973` computes the largest contiguous free run by
   accumulating `b.size` across consecutive non-allocated blocks and resetting at
   every allocated one. Any other order silently produces a wrong
   `largest_free`, which feeds the contiguity-wall predicate that triggers
   `hard_teardown`.
2. **Private pools must carry a non-`{0,0}` `owner_private_pool_id`.**
   `src/gpu_ledger.cpp:943-944` skips them and the comment at `:916-919` explains
   that folding them in trips a phantom teardown that frees nothing.
   `src/tagger_cache.cpp:80-81` already asserts the pool id is never `{0,0}`.
3. **Coalesce.** An SDXL card is ~3,000 weight regions; an LTX card is 9,643;
   × 9 devices is up to ~40,000 `BlockInfo` synthesized into a fresh vector at
   every job boundary (`pool_truth` is reached from `sample_fragmentation` at
   `src/gpu_runner.cpp:814`). Emit **one `SegmentInfo` per Slot** with
   `allocated_size = bump` and a **two-entry** `blocks[]` (used, free), plus one
   per lane band and one per pool. Never one `BlockInfo` per tensor. Otherwise
   snapshot gets *more* expensive the better the model cache is working, which
   reads as a cache bug.

`include/foxburrow/gpu_ledger.hpp:255-273` already documents that the existing
walk *"spans thousands of SegmentInfo and takes each device allocator's mutex"*
and *"must never be added to a path that today early-returns without one"*.

**Modelling the arena as ONE segment INVERTS `PoolTruth`** — see §5.2. This is a
hard sequencing constraint, not a nicety.

### 2.5 `memcpyAsync` (slot 50) and `enablePeerAccess` (slot 49)

`at::native::copy_device_to_device(TensorIterator&, bool, bool)` routes **every**
cross-device tensor copy in the process through slot 50 (verified:
`libtorch_cuda.so 0x1a5a1c1` loads the atomic, `0x1a5a1e1` is `call *0x190(%r10)`).
Throwing there breaks every cross-card stage handoff in the fleet.

The header matrix at `CUDACachingAllocator.h:255-265`:

```
                       cudaMalloc   cudaMallocAsync/cuMemMap
  cudaMemcpyAsyncPeer  works        works
  cudaMemcpyAsync      works        error          (P2P disabled)
```

Because our arena **is** plain `cudaMalloc`'d, plain `cudaMemcpyAsync` is legal
in every cell; use `cudaMemcpyPeerAsync` when `p2p_enabled` is false. **This
correctness argument dies if the arena ever moves to VMM/`cuMemMap`** — that is
a second, independent reason for the `expandable_segments` ban (§9), and it must
be written where the ban is, because the ban currently reads as a fragmentation
argument only. The decision must still be made from **our** map, because `src`
or `dst` may be a foreign pointer.

Slot 49 is **not** zero-caller: it is called from inside `libc10_cuda.so` itself
(1 site through its own GOT at `0x74f30`). Implement as
`cudaDeviceEnablePeerAccess` with the already-enabled error swallowed.

### 2.6 `init` (slot 16) — torch calls it first, and it must not carve

Verified: `at::detail::empty_cuda` (`libtorch_cuda.so 0xfa5780`) →
`at::globalContext()` → `at::detail::getCUDAHooks()` → `CUDAHooks::init()`
(`0xfa6b80`), which behind a `__cxa_guard` (`0xfa6b9d`) calls
`c10::cuda::device_count_ensure_non_zero()` then reloads the atomic and does
`call *0x80(%rax)` = slot 16. **Once per process, ever.**

The first CUDA tensor in foxburrow is `torch::randn({256,256}, cuda)` at
`src/main.cpp:911` — the `vram_prewarm` block. `Gpus::init` is at
`src/main.cpp:1082`; `set_ceiling` (the first point where a budget exists) is at
`src/main.cpp:1337`. So torch calls `init()` **171 lines before any budget and
426 before any `Gpu`.**

Worse, which call arrives first flips on an INI boolean: `vram_prewarm`
(`include/foxburrow/config.hpp:304`, default `true`, INI-overridable at
`src/config.cpp:1085`). With prewarm ON, torch's init fires at `:911` and the
explicit `CUDACachingAllocator::init(dev_count)` at `:994` is second; with it
OFF, `:994` is first and torch's fires later inside the Dispatcher ctor
(`:1145` → `src/dispatcher.cpp:337`). And `:994` exists **only** so that
`set_ceiling`'s `setMemoryFraction` does not throw *"Allocator not initialized for
device"* (`src/main.cpp:981-989`) — whose caller this plan deletes, so it looks
like obvious dead code.

**Contract:**

- `init(device_count)` sizes a per-device vector of **empty** `Arena` handles and
  does nothing else. Idempotent, re-entrant, logs its caller on first entry.
- Carving is a **separate, explicitly called** foxburrow entry point
  `fb::arena_carve_all()`, placed after `src/main.cpp:1337`.
- Keep `src/main.cpp:994` and retitle its comment to *"pins first allocator init
  to a known line"*. If it is ever deleted, it must be in the same commit that
  adds `arena_carve_all()`, and `arena_carve_all()` must assert `init()` already
  ran.
- Carve **only** for devices in `enabled_cuda_index` (built at
  `src/main.cpp:852-854`). `init()` and `Gpus::init` both enumerate every
  *visible* device (`src/gpus.cpp:51-66,78`), and `src/main.cpp:1094-1098`
  documents two supported startup paths that skip the `CUDA_VISIBLE_DEVICES`
  rewrite at `:629-687`. An arena carved per-visible-device takes the entire VRAM
  of a card the operator excluded, at startup, every time, with no error.
  `allocate()` on a device with no arena is a named throw:
  `foxburrow: cuda:N is not an enabled device` — never a lazy carve.

### 2.7 Bootstrap mode — between swap and carve

The swap is pinned to process start (before the first CUDA touch), but the carve
cannot happen until budgets exist. Between them, `allocate()` must work: the
prewarm at `src/main.cpp:911-955` is 45 lines of `torch::randn` / `torch::mm` /
`torch::conv2d` / fp8 whose entire purpose is to create the CUDA context and the
cuBLAS/cuBLASLt/cuDNN handle scratch.

**Bootstrap mode:** before `arena_carve_all()`, `allocate` / `raw_alloc` serve
from a direct `cudaMalloc` and free with `cudaFree`, tracked in the map with
`Lifetime::Bootstrap`. At carve, **assert every device's bootstrap set is
empty** — the prewarm block explicitly `emptyCache()`es and then measures
`free_post` at `src/main.cpp:967`, so it is. This makes `free_post` an honest
capacity anchor and removes the whole class of "the stock allocator already owns
GBs we cannot see" problems that a mid-run swap creates.

### 2.8 `emptyCache` (slot 7) — no DeviceIndex, called mid-forward

`CachingDeviceAllocator.h:228` is `emptyCache(MempoolId_t = {0,0})` — **process
wide**. Stock iterates the whole `device_allocator` vector (`libc10_cuda.so
0x3b6d0`, loop `0x3b777`).

Callers that matter:

- `at::native::run_single_conv` and all three
  `algorithm_search<...>::findAlgorithms` call it **from inside their own
  allocation catch, on the same thread** — i.e. mid-forward, mid-benchmark.
- `at::cuda::MemPool::~MemPool` calls it **unconditionally** with the pool id
  (`libtorch_cuda.so 0xfa5d24`).
- 38 foxburrow sites, all wrapping it in a per-device `CUDAGuard` as though it
  were scoped, which it is not.

**Contract:** no-op with respect to anything live. Iterate devices in ascending
index order, **lock/act/unlock per device — never hold two arena locks at once.**
When `mempool_id != {0,0}`, resolve the owning device from the pool table and
touch only that one. Must not throw on a healthy device
(`src/gpu_ledger.cpp:1123-1131` already treats a throw as "sticky error state").
Must never disturb a weight slot, a ring, the workspace band, or a lane band's
watermark.

**Re-entrancy:** a thread-local flag; entering `emptyCache` while this thread
already holds an arena lock is a named throw. **Do not** make the mutex
recursive — that converts a deadlock into a silently inconsistent map.

Blast radius is real even on cards that look isolated: Glucose `cuda:1` (5090)
denies `tag`/`vlm`, but `cuda:0` is tagger-capable and holds a retained
`at::cuda::MemPool` (`src/tagger_cache.cpp:75`), whose destructor reaches every
device including the 5090's arena mid-denoise.

### 2.9 `getDeviceStats` (slot 9) — three scalars, O(1), no lock

Only three fields are read **anywhere** in the tree, verified by negative grep
(no reference to `num_ooms`, `num_alloc_retries`, `oversize_*`, `inactive_split*`,
`requested_bytes`, `active*`, `segment`, `num_device_*`, `num_sync_all_streams`,
`max_split_size`, `reserved_bytes_by_private_pools`; nothing reads `SMALL_POOL`
or `LARGE_POOL`):

| field | meaning under the arena | fox readers |
|---|---|---|
| `allocated_bytes[0].current` | live weight + ring + job + transient bytes | `src/gpu_ledger.cpp:92`, `:117`; `include/foxburrow/module_bytes.hpp:46`; `src/stage_peak_meter.cpp:21`; `src/wan_vae.cpp:787,837`; `src/image_ops.cpp:121,147`; `src/dispatcher.cpp:371` |
| `allocated_bytes[0].peak` | high-water since last `resetPeakStats` | `src/stage_peak_meter.cpp:30`; `src/wan_vae.cpp:807` |
| `reserved_bytes[0].current` | **arena capacity for that device — a CONSTANT** | `src/gpu_ledger.cpp:118`; `src/wan_vae.cpp:841`; `src/image_ops.cpp:120,146`; `src/dispatcher.cpp:365` |

Index 0 is `StatType::AGGREGATE` (`Allocator.h:383-390`).

Requirements: **must not require the caller's current device to match**
(`src/gpu_ledger.cpp:96-111` relies on this explicitly, `src/wan_vae.cpp:787`
calls it with no guard at all); called from foreign asio threads concurrently
with the runner; must be cheap — `src/stage_peak_meter.cpp:17` asserts *"no
syscall (it's a struct read)"* and the meter brackets **every** stage; and
`src/gpu_ledger.cpp:117-118` takes `reserved` and `allocated` from **one** call
specifically so a concurrent allocation cannot slip between them.

Implementation: three relaxed atomics per device, updated on the alloc/free
path, published from one seq-cst snapshot. **Peak is `max()`'d on push, never
derived at read time** — a peak computed at read time reports a flat line, and
anything reading `allocated_bytes[0].peak` (torch's own printers, external
profilers, our own logging) silently gets a lie. This is telemetry only; nothing
in this design consumes it as an input. Zero everything else, but set
`max_split_size` to 0 and leave `reserved_bytes_by_private_pools` empty rather
than garbage; torch's own printers read them.

---
## 3. Ordered implementation steps

Rules for the whole sequence:

- **Shadow before ownership.** Nothing is deleted before its replacement is
  measured.
- **Every step compiles and runs on Glucose under real load before Maltose sees
  it.** Glucose 10.0.2.216 is local; Maltose 10.0.2.192 is production.
- **"Revertible" means "stop serving new allocations", never "unload".** The
  deleter is frozen into each `DataPtr` at allocation time and never
  re-resolved, so pointers we minted keep calling **our** free function forever.
  That is what makes the revert *safe* (no double-free, no cross-allocator free)
  and it means the allocator object and its arena can never be torn down after a
  revert. Correct the first draft's §6 claim of "independently revertible" to
  this weaker, true sense.

New files (all steps): `include/foxburrow/cuda_allocator.hpp`,
`src/cuda_allocator.cpp`, `src/cuda_arena.cpp`, `src/cuda_slot_table.cpp`,
`include/foxburrow/size_class.hpp`, `src/size_class.cpp`.

---

### Step 0 — free deletions (no allocator code)

**Add:** nothing.

**Remove — already dead, zero callers, verified by repo-wide grep:**

| symbol | decl | def |
|---|---|---|
| `GpuLedger::available_reuse` | `include/foxburrow/gpu_ledger.hpp:564` | `src/gpu_ledger.cpp:1573-1584` |
| `GpuLedger::reserve_activation` | `include/foxburrow/gpu_ledger.hpp:583-586` | `src/gpu_ledger.cpp:2023-2035` |
| `honest_floor::PollGeneration` / `poll_generation()` | `include/foxburrow/honest_floor.hpp:56-77` | bumped at `src/gpu_ledger.cpp:1511`, **read by nothing** — its own header says so at `:47-55` |
| `MeasurementStore` / `CostKey` / `CostKeyHash` / `resolve_activation_bytes` | `include/foxburrow/cost_model.hpp:369-419` | `src/cost_model.cpp:70-236` — **`MeasurementStore::init` has no caller anywhere**, so `initialised()` is permanently false and `resolve_activation_bytes` has *always* taken the formula branch. `cost_model.hpp:1-16` says the opposite. |
| `StagePeakMeter::predicted` (the EWMA) | `include/foxburrow/stage_peak_meter.hpp:21` | `src/stage_peak_meter.cpp:48-59` — zero callers; only `predicted_max` is used |

~400 lines, zero risk, and it shrinks every later diff.

**Test:** build green; full SDXL + Anima + LTX smoke on Glucose.
**Revert:** `git revert`.

---

### Step 1 — the SizeClass table and the layout hash (no allocator code)

This is a **prerequisite** of everything and is deliberately separated so it can
be validated on its own.

**Add:**

- `include/foxburrow/size_class.hpp`, `src/size_class.cpp`:
  `ClassKey{family, subkind, layout_hash, gpu_class}`, `SizeClass`, and
  `LayoutPlan` (the per-card slot list). **No `SlotGroup`** — §1.7 item 3. The
  co-residency information it carried is derived from the stage DAG as
  `family_working_set(F)` and belongs to the scheduler, not the allocator.
- `LayoutHash fb::layout_hash(torch::nn::Module&, c10::ScalarType)` — hashes the
  ordered sequence of `(name, device_dtype, sizes)` from
  `named_parameters(recurse)` then `named_buffers(recurse)`. **This is the
  enforcement mechanism for §1.4** and gives step 5 an acceptance criterion that
  needs no allocator introspection.
- `fb::size_class_table_for(const GpuClass&)` — built at inventory time from the
  **module walk** for every installed checkpoint, refreshed on the inotify
  install path.
- Promote `FamilyTraits::keep_estimate` (`include/foxburrow/family_traits.hpp:66`,
  `src/family_traits.cpp:56-156`) into it: it is already per-family **and**
  per-`GpuClass`, which is exactly the shape needed and the shape the flat
  `vram_coeff` constants cannot express. Fold in the weight constants at
  `src/stage_decomposers.cpp:333-336,339-341,360-362,1678-1680` and the resident
  constants at `include/foxburrow/cost_model.hpp:157-341`.

**Remove:** nothing.

**Test:** a read-only tool (or a `--dump-size-classes` mode — note: **no CLI
selftests that exercise generation**; this only reads headers) prints the table
per card and asserts (a) every installed checkpoint of a `ClassKey` has the same
`layout_hash`, and (b) `slot_bytes ≥` every member's measured device bytes.
Expected result on Glucose: all 53 SDXL checkpoints share one `layout_hash` per
subkind; the two LTX 2.3 NVFP4 checkpoints have **different** hashes (they differ
in 112 keys); the 5 Anima checkpoints share a DiT hash (685 tensors in all five)
but differ in which extra components ride along.

**Revert:** the table has no consumers yet.

---

### Step 2 — DELETED

This step used to be *"transient-reserve measurement (blocks step 6)"*: build a
`transient_reserve` per `(ClassKey, StageClass, Geometry)`, fix `StagePeakMeter`'s
lane isolation, run a release with the measurement live, and hold step 6 until
the table existed.

**It is gone, along with the entire forecasting model it fed (§1.15).** We own
the allocator; we do not predict our own requests, we service them. Nothing
blocks step 6.

The evidence gathered for this step stays useful as *justification*, so it is
recorded here rather than lost:

- Nothing in the tree ever measured a transient peak. Every `ensure_vram`
  reservation on Maltose cuda:6 is exactly `kSdxlUnetGateBpp(1280 B/px) × pixels`
  — `act=1280` ×14,578 (1024²), `600` ×7,599 (640×768), `960` ×3,612, `1000`
  ×1,713, `720` ×1,294, `710` ×804. **Not one non-formula value appears**, so
  `vram_cost::resolve`'s measured branch never once exceeded its seed.
- `src/stage_decomposers.cpp:325-331` says outright that 1280 B/px is a **gate**,
  not a peak: *"The transient activation peak above this is absorbed by the
  caching allocator + the OOM-recovery escalation, NOT by inflating the gate."*
  Both the gate and the escalation it leans on are deleted by this plan.
- The gate is 5–10× conservative where it was checkable (SDXL hires: 760 MiB live
  against 7,680 reserved) — i.e. the old system was paying for a forecast that
  was both unmeasured and wrong.

**Two formulas are worth keeping, but as engine code, not as an allocator input.**
Neither gates anything; both are just accurate self-descriptions that an engine
uses to size its own buffers:

- `MinimaxH3Config::activation_bytes` (`src/minimax_h3_dit.cpp:506-562`) — derived
  term-by-term from the checkpoint's own widths at the job's token count. Its
  comment records that it replaced *both* the per-token calibration *and* the
  StagePeakMeter EWMA after both failed at 41,472 tokens.
- FBCache's closed form `8·L·D·elem`, `L = (W/16)(H/16)` — exactly 128 B/px for
  Anima at `D=2048, elem=2`, verified at 60.00 MiB (640×768), 128.00 (1024²),
  288.00 (1536²), 450.00 (1920²). H3 already carries the equivalent as
  `fbcache_hist = 4·S·H·E` (`:555-561`).

---

### Step 3 — shadow mode: arena + map, forwarding to stock

**Add:** `FbCudaAllocator` implementing all 55 slots. Every slot **forwards to the
stock allocator** (`c10::cuda::CUDACachingAllocator::get()` captured once at
construction, before the swap) and maintains our map alongside. Install via the
two-store swap (§2.1), pinned to process start — **before** `src/main.cpp:911`.
Bootstrap mode (§2.7) covers the window before `arena_carve_all()`; in this step
there is no carve at all, so bootstrap mode is the whole step.

**Also instrument, because three of this plan's decisions rest on it:**

1. **Allocation/free ORDER per stage.** Count out-of-order frees, and for each
   record `(bytes freed below the edge, live bytes at that moment)`. This is the
   measurement that either confirms or refutes §1.5's 84× figure on real jobs.
   Expected, from the SDXL tape: ~1,780 of 1,790 frees per UNet forward are
   interior.
2. **Per-lane concurrency.** How many lanes are simultaneously inside a stage on
   one device, and what each one's live-byte peak is. This sizes `LaneBand`.
3. **Retained/Job/Pool populations.** Count and total bytes of allocations that
   are still live at a stage boundary, tagged by the stage that made them. This
   sizes `JobBand` and `retained_reserve`.
4. **Workspace census.** Log every `(handle, stream)` cuBLAS/cuBLASLt workspace
   allocation with its stream and the stage that was running. Confirms the
   §1.6 pre-placement list is complete.

**Remove:** nothing.

**Test / acceptance:** see §6, step 3. **The comparison must be stated in
SEGMENT-LEVEL TOTALS** (`DeviceStats.allocated_bytes` / `reserved_bytes`), never
per-region: `SegmentInfo.blocks` is only meaningfully populated when history
recording is on, and `src/gpu_ledger.cpp:964` already carries a
`seg.blocks.empty()` special case. **Compare PER POOL ID** — the tagger's
retained `MemPool` will otherwise show as a permanent false positive on every
tagger-capable card and the check gets muted, defeating the step.

**Revert:** do not perform the swap (one `#if` / INI flag
`[defaults] fb_allocator = off`). Because the swap is at process start and
bootstrap mode is the only allocation path, reverting is a restart with the flag
off.

---

### Step 4 — own transients: carve, lane bands, workspace band, pools

**Add:**

- `fb::arena_carve_all()` after `src/main.cpp:1337`, with the §1.6 equation and a
  bounded retry loop (§5.1) that names the still-resident PID on failure.
- One `cudaMalloc` per enabled device. `ArenaSpan` table built and frozen.
- `LaneBand` (bump + segregated free list, reset-to-empty at stage boundary),
  `JobBand`, `PoolArena`, `WorkspaceBand`.
- Workspace pre-placement: `setChosenWorkspaceSize` / `setCUDABlasLtWorkspaceSize`
  then touch every `(device, lane stream)` and `(device, pooled capture stream)`
  pair.
- `cacheInfo` returns the per-`(family, StageClass)` constant and physically
  reserves it in the lane band.
- All the capture/pool machinery: slots 26–34, honouring the verified ordering in
  §1.8.
- Slot 12 `getMemoryInfo` override → arena headroom.
- **Convert the recovery probe** (`src/gpu.cpp:840-900`) from
  `emptyCache(); cudaMalloc(16 MiB); cudaFree` to an arena liveness check. This
  is not cleanup; it is the difference between a self-healing fleet and one that
  needs restarts (§5.1).

Weights still come from stock in this step: `Lifetime::Weights` allocations fall
through to the forwarded path. That keeps the step small and keeps a working
oracle (§5.2).

**Remove, in the SAME commit — the ghosts that keep succeeding while doing
nothing:**

> **`setAllocatorSettings` and `cuda_alloc_conf` are NOT in this list.** An
> earlier draft removed them here on the rationale *"free function on a config
> singleton we do not read; configures nothing."* That rationale is false, and
> the step contradicts itself two paragraphs above: **weights still come from
> stock in step 4.** `setAllocatorSettings`
> (`~/libtorch/include/c10/core/AllocatorConfig.h:372`) calls
> `AcceleratorAllocatorConfig::instance().parseArgs(env)`, which stores
> `max_split_size_` (`:342`), read back through the accessor at `:180-181`, and
> then fires `callDeviceConfigParserHook(env)` into the CUDA-specific parser. Our
> `main.cpp:169` sets `max_split_size_mb:512`, which is precisely what governs
> how stock splits blocks — for the 12 GiB of weight allocations still flowing
> through it at this step. Deleting it here silently re-tunes the stock allocator
> during the single riskiest window of the migration, and does so invisibly,
> because the symptom would be fragmentation attributed to our new arena.
> **These move to step 5**, in the same commit that takes weights off stock —
> which is the first moment the word "ghost" is actually true.

| what | where | why now |
|---|---|---|
| `attachOutOfMemoryObserver` body text | `src/main.cpp:1010-1019` | it promises *"runner backstop will hard-evict + retry"*; that ladder is deleted in step 7. Keep the registration (slot 46 must not throw), rewrite the message. |
| `attachOomRejectionObserver` body text | `src/main.cpp:1030-1039` | same; note the arg order differs from slot 46 and `:1020-1029` documents a past bug from assuming they matched |

**Remove, in the SAME commit — the entire fragmentation subsystem (§4 group C).**
This is the hardest ordering constraint in the plan and it belongs *here*, at the
carve, not at the weight swap. The instant `arena_carve_all()` runs and our
`snapshot()` reports the arena, `PoolTruth`'s walk
(`src/gpu_ledger.cpp:955-961`) sees one permanently-partially-allocated segment,
reports `trapped` = the whole free arena and `releasable` = 0 forever, pins
`fragmentation_ratio` at ~1.0, and fires `AllocatorFragmented` continuously into
the escalation at `src/gpu_runner.cpp:816` — a `hard_teardown` at every job
boundary on a perfectly healthy card. It does **not** wait for weights. See §5,
G10, including the per-region-`snapshot()` alternative if group C ever has to
survive this step.

Note this also removes the uncommitted `PoolTruth` work currently in the tree
(`src/gpu_ledger.cpp`); it is superseded, not merged.

**Test / acceptance:** §6, step 4. Add explicitly: run one full job cycle and
assert **zero** `AllocatorFragmented` events and zero `hard_teardown`
schedules — this is the signal G10 predicts, and it is silent in a build that
merely compiles.

**Revert:** INI flag; restart. Note the arena's `cudaMalloc` is not returned on
revert — see the "revertible" rule above.

---

### Step 5 — own weights: slots, bump arenas, rings

**Add:**

- `SlotTable` from the step-1 `LayoutPlan`. `Slot::reset` = `bump=0` +
  `cudaMemsetAsync` + clear tenant, conditional on a verified reclaim.
- `RingSlot` for the block-streamed families (§1.13); `BlockPrefetcher::allocate_storage_`
  and `LtxDiTImpl::load_block` bind into ring entries instead of allocating.
- `LifetimeScope` and `fb::alloc_as`, wired at the four sites §1.3 names:
  Anima fp8 promotion (`src/cosmos_dit.cpp:592-611`), LTX/H3 NVFP4 dequant
  (`src/ltx_dit.cpp:551-571`, `src/minimax_h3_dit.cpp:1258-1280`), FBCache
  residual production (`src/cosmos_dit.cpp:530,542`), StageBus publishes.
- `stats.missing` / `stats.shape_mismatches` become fatal for weight-slot loads
  (`include/foxburrow/module_load.hpp:74-88`); `src/anima_pipeline.cpp:305-306`
  and `src/ltx_dit.cpp:495-496` must allocate-then-fail rather than `continue`.
- The **pinned-workspace carve-out becomes a real Slot.** This is a prerequisite
  of this step, not a follow-up: `src/dispatcher.cpp:365-379` sizes the tagger's
  reservation from a `reserved_bytes` **delta** plus a `cudaMemGetInfo` free
  delta, and once the arena is carved both are constants, so `pool_bytes == 0`,
  the `if (pool_bytes > 0)` guard at `:377` never fires, and the reservation is
  **silently never made**. `src/image_ops.cpp:117-160` is the same measurement on
  the lazy-load path and additionally only freezes on an "uncontaminated window"
  that will now never arrive, so it retries forever. Both must be rewritten to
  **ask the arena for the pool's slot size**.

**Remove — the stock-allocator tuning, which becomes a ghost only now** (moved
from step 4; see the note there for why removing it earlier is a live behaviour
change). The fragmentation subsystem is **not** removed here — it moved *earlier*,
to step 4, because G10 arms at the carve and not at the weight swap (§5, G10):

| what | where |
|---|---|
| `setAllocatorSettings` ×2 | `src/main.cpp:169`, `src/main.cpp:445` |
| `[defaults] cuda_alloc_conf` | `include/foxburrow/config.hpp:456`, `src/config.cpp:1116` |
| the rationale comment block, incl. the `cudaMallocAsync` ban | `src/main.cpp:107-150`, `:118-120` |

Order within the commit matters: weights must be served from slots *before* the
`max_split_size_mb:512` setting is dropped, otherwise there is a window — however
brief, and it spans process startup — where stock serves weights untuned. Since
both land in one commit this is a code-ordering constraint inside `main.cpp`, not
a scheduling one: the removal sits after `arena_carve_all()` and after the slot
table is live.

**Config compatibility:** deleting the INI key is a hard-fail for any deployment
that still sets it — this is exactly the class of break that took prod down when
`checkpoint_gib` was retired. `cuda_alloc_conf` must be **accepted and ignored
with a warning** for one release, not removed from the parser. Grep every
deployed `foxburrow.ini` (Maltose, Sucrose, Glucose) before this step, not after.

**Test / acceptance:** §6, step 5.

**Revert:** INI flag drops back to step-4 behaviour (transients ours, weights
stock).

---

### Step 6 — the six scheduler queries, shadowed then cut over

**Add:** `Gpu::arena()` exposing `can_host` / `slot_tenant` / `slot_for` /
`resident_bytes` / `switch_cost` / `would_need` / `all_pinned`. Log them
**beside** the existing `card_fits` / `evict_ms` per placement and diff for one
release before cutting over.

Then cut over in this order, each its own commit:

1. `src/scheduler.cpp:549-607` (`gpu_pixel_capacity`, `card_fits`,
   `card_fits_when_idle`) → `can_host`. **Point
   `src/scheduler_driver.cpp:47-74` at the same `can_host` in the same commit**
   or the two independent VRAM gates diverge again.
2. Delete `GateFam` and its four parallel switch tables
   (`src/scheduler.cpp:497-537`) — and note the comment at `:488-496` documenting
   the wedge this shape already caused (`anima_*` fell through to
   `GateFam::Sdxl` and got a 5 GiB phantom-UNet reserve). **`Demand::family` must
   come from a `Stage` virtual, never an op_tag string prefix** — the prefix
   derivation exists in seven independent places (`src/scheduler.cpp:348-354`,
   `:499-505`, `:676-682`, plus the tables, plus `stage_decomposers`' own
   switches), and moving it into the arena makes a mis-typed prefix pick the
   wrong **physical slot**.
3. `warm_bonus` / `m_payload_bytes` / `resident_request_bytes` / the audit
   fallback (`src/scheduler.cpp:150,633-640,815-838,1303-1348`) →
   `resident_bytes(keys)` / `slot_tenant`. The audit's "by label" fallback branch
   (`:1308-1330`) is **deleted, not ported** — under tenancy there is no
   label-vs-content gap left to report.
4. `src/scheduler.cpp:861-981` + `:1014-1089` → `switch_cost` + `would_need`.
   Keep `weight_load_ms` / `transfer_ms` (`:70-111`) as `SwitchCost::estimate`'s
   body. Delete `Placement::eviction_plan` (`include/foxburrow/scheduler.hpp:96`)
   and `Placement::score` (`:97`) — both **confirmed write-only** (§8 Q7): all
   six consumers in `src/scheduler_driver.cpp` read `gpu_index` only. This is
   mechanical; no build-verification gate needed beyond the compile itself.
   Note what it implies about today's system: the 120-line plan build at
   `:861-981` executes on every production placement and is thrown away.
5. **Net-new plumbing, and the only piece of it in the whole plan:** `place()`
   must return the `SlotId`s to lease, and `SchedulerDriver` must hand them to
   the runner, which executes `reclaim()` + `reset(S)` **on the runner thread
   before dispatch**. There is nothing to repurpose: `scheduler_driver.cpp` reads
   only `pl->gpu_index` (`:425,477,588-591,978,1041,1123-1148`).
6. `co_resident_admit` (`src/scheduler_driver.cpp:108-171`) regains a byte gate
   sourced from `can_host`. Its own comment at `:109-131` justifies **not**
   predicting bytes on the grounds that *"every heavy stage already reserves
   through reserve_stage_run / ltx_ensure_vram at the moment it runs, with LIVE
   numbers"* — step 7 removes exactly that, so the justification inverts.
7. **Recompute — do not delete —** `Dispatcher::worker_pixel_ceiling_locked`
   (`src/dispatcher.cpp:2553-2610`) from `can_host`. `pixel_limits` is on the
   bot's welcome frame (`src/http_server.cpp:1478,1677,2099,3845,4211,5161`).

**Remove:** the `vram_coeff` gate/reserve constants and their non-scheduler
consumers (§4 group J), once every consumer is converted.

**Test / acceptance:** §6, step 6.
**Revert:** each cut-over is one commit; revert individually.

---

### Step 7 — delete the ladders

Leaf-inward, in this exact order so every intermediate state compiles.

**7a — OOM ladder.** `src/gpu_runner.cpp:484-493` (`is_oom` lambda) and rungs
`:540-743`; the 8 `with_oom_recovery` call sites reduced to bare `body()` calls;
the `drop_all_pipelines` hook installer `src/dispatcher.cpp:244-251`;
`include/foxburrow/oom_recovery.hpp` and its 10 `#include`s;
`recover_one_oom` / `has_evictable`. **Preserve `is_cuda_oom` somewhere** —
`src/ltx_pipeline.cpp:6` includes the header **only** for that predicate, which
drives the tiled-VAE shrink loop and is not an OOM-recovery mechanism.
**Preserve** the requeue/fail/`record_error`/`go_offline` plumbing at
`src/gpu_runner.cpp:707-760` — that is WorkQueue policy, not VRAM policy.
**Add** the one new handler §1.10 names: the all-regions-pinned condition, which
prints the map.

**7b — OOM-shaped tile ladders** (not recovery, shrink-on-throw):
`src/sdxl_helpers.cpp:249,338,653` (`reduce_config`) and
`src/ltx_pipeline.cpp:2048`. Must go at the same time as `is_cuda_oom` or they
lose their predicate. Replace each with a tile chosen up front against the
granted band.

**7c — admission ladder**, leaf-inward: the 15 `ensure_vram_for_stage` call sites
and three per-family definitions → `reserve_stage_run` (13 sites) and
`reserve_for_stage` (2) → `Gpu::reserve`/`try_reserve` →
`admit_activation_pinned` → `admit_activation` → `reserve_aux` (3 sites) →
`AdmissionResult`/`AdmissionStatus` → `VRAMReservation` replaced by a pins-only
hold at all ~50 declaration sites.

Order **within 7c** matters: Z-Image + Flux2 first (they share
`reserve_for_stage`), then Wan/Anima/decomposers (`reserve_stage_run`), then LTX
and H3, then **SDXL last** — it has the most call sites (12) and the only
variant-change case (`src/sdxl_component_owner.cpp:808-814`).

**7d — eviction-to-make-room:** `Gpu::evict_for` (10 sites) → `reserve_for` (both
overloads, 330 lines) → `estimate_eviction` → the scheduler's per-candidate plan
construction → `physically_clearable` / `PRESSING ON`. **Keep
`foxburrow::eviction::*`** (`include/foxburrow/eviction_planner.hpp`,
`src/eviction_planner.cpp`) — it becomes the slot-victim chooser and the
`SwitchCost` input, and `scripts/audit/tests/test_3_2_two_tier_reserve.sh:5-6`
asserts both files exist.

**7e — the denominator:** `available_bytes` (33 sites — the widest fan-out, and
the one most likely to be a compile break in a file nobody was looking at) →
`capacity_if_idle` → `reclaimable_bytes` → `cached_available_bytes` +
`refresh_drv_free_` → `honest_floor.hpp` entire → `reclaim_pool_if_tight` (10
sites) → `log_vram_breakdown` → `set_ceiling` + `setMemoryFraction` + the
budget/fence/offpool0/card_total members and accessors → the `/vram` JSON fields
at `src/http_server.cpp:4867-4876`, replaced by `map()`.

Do the 33 `available_bytes` sites **first** within 7e; everything else is
downstream.

**7f — the blind reads.** Convert the **89 `cudaMemGetInfo` call sites across 34
files** and the two silent-orphan delta measurements. This is the largest
mechanical surface and it **must complete before step 8**, because a
pipeline-local wrong answer produces a wrong **tile count** — degraded output,
not a placement log line. See §5.3.

**7g — the measurement half:** `StagePeakMeter` and its 10 `Probe` sites and 11
`predicted_max` sites, `Gpu::peaks()`/`GpuLedger::peaks_`, `hash_shape`, and
`vram_cost::resolve` (including its `max(measured, formula)` ratchet). **No
ordering constraint** — the two earlier drafts gated this on step 2 producing a
`transient_reserve` table; step 2 and the table are both deleted (§1.15), so
there is nothing to wait for.

**`cost_formulas::*` is NOT in this list** — it survives the plan intact, along
with its leaf helper `scalar_type_size` (4 internal callers, 9 external call
sites across `pipeline.cpp`, `sdxl_helpers.cpp`, `ltx_pipeline.cpp`; see §4.A).
It computes seed estimates for the *scheduler*, which is upstream of allocation.

**Test / acceptance:** §6, step 7.
**Revert:** each sub-step is a commit; they are strictly ordered so reverting in
reverse order is clean.

---

### Step 8 — scheduler layout affinity

`SwitchCost` into the ranker with the two guards (hysteresis dwell keyed to the
**asymmetry**, starvation term keyed to `Schedulable::wait_ms` / broker urgency,
`src/scheduler.cpp:1196`). Retire `deny_capabilities` as a scheduling hint
(`install_gpu_op_allowed`, `src/scheduler.cpp:32-37`) and return it to meaning
physical incapability only.

Then, and only then, retire `Job::expected_vram_cost`
(`include/foxburrow/job.hpp:127` + 6 overrides) and `Stage::expected_vram_cost`
(`include/foxburrow/stage.hpp:136` + ~51 overrides in
`src/stage_decomposers.cpp`). **Rewritten, not deleted** — the signature survives
as the scheduler's `Demand` input; every body becomes "which `ClassKey` does this
stage need", not `weights + bpp × pixels`. Deleting the pure virtual breaks the
build in one file with ~60 overrides; deleting the constants without rewriting
the overrides does the same. `GenerateJob`'s no-decomposer literal fallback table
(`src/job.cpp:437-451`, the 3/4/6/7/14/15/16/24 GiB literals) **is** deleted.

**Keep** `DemandTracker` (`include/foxburrow/demand_tracker.hpp`,
`src/demand_tracker.cpp`) and `value_scorer` — they track request **popularity**,
not VRAM demand, and feed the slot LRU.

---

## 4. Removal plan

Each entry: symbol, `file:line` for declaration and definition, callers, and
**what must exist first**.

### A. Already dead — remove at step 0

| symbol | decl | def | prerequisite |
|---|---|---|---|
| `GpuLedger::available_reuse` | `gpu_ledger.hpp:564` | `gpu_ledger.cpp:1573-1584` | none |
| `GpuLedger::reserve_activation` | `gpu_ledger.hpp:583-586` | `gpu_ledger.cpp:2023-2035` | none |
| `honest_floor::PollGeneration`, `poll_generation()` | `honest_floor.hpp:56-77` | bump at `gpu_ledger.cpp:1511` | none |
| `MeasurementStore`, `CostKey`, `CostKeyHash`, `canonical_shape_hash`, `resolve_activation_bytes` | `cost_model.hpp:369-419` | `cost_model.cpp:70-236` | none — `init()` has no caller, and no reference to any of these exists outside `cost_model.*` |

**`scalar_type_size` does NOT go with them.** An earlier draft folded it into the
row above on the strength of `MeasurementStore::init()` being uncalled. It is a
leaf helper of a layer that *survives this entire plan*: 4 live callers at
`cost_model.cpp:253,275,292,304`, one in each of the four `cost_formulas::*`
activation-bytes formulas — and those formulas have 9 live call sites outside
the file:

| formula | live callers |
|---|---|
| `sdxl_unet_activation_bytes` | `pipeline.cpp:188` |
| `sdxl_vae_decode_activation_bytes` | `sdxl_helpers.cpp:111,583`; `pipeline.cpp:1746,1751,2643` |
| `ltx_vae_decode_activation_bytes` | `ltx_pipeline.cpp:1914` |
| `clip_text_encode_activation_bytes` | `pipeline.cpp:204,205` |

Deleting the row as written breaks the build at step 0 in three translation
units. `scalar_type_size` and the whole `cost_formulas` namespace
(`cost_model.hpp:427-445`) are **retained, unmodified, for the life of this
plan** — they compute *seed* activation estimates for the scheduler, which is
upstream of allocation and orthogonal to who owns the arena. The general lesson,
which applies to every row in this section: a symbol's liveness must be
established for *that symbol*, not inherited from the cluster it was listed with.
| `StagePeakMeter::predicted` | `stage_peak_meter.hpp:21` | `stage_peak_meter.cpp:48-59` | none |

### B. The ghosts — two different steps, and the split is load-bearing

**B1 — remove at step 4 (transient swap):**

| symbol | site | why it is a ghost at step 4 |
|---|---|---|
| OOM-observer message text | `src/main.cpp:1010-1019`, `:1030-1039` | names a ladder that step 7a deletes. Registration stays (slots 46/47 must not throw). |

**B2 — remove at step 5 (weight swap), NOT step 4:**

| symbol | site | why it is a ghost only at step 5 |
|---|---|---|
| `CUDACachingAllocator::setAllocatorSettings` | `src/main.cpp:169`, `:445` | it is **not** a no-op: `AllocatorConfig.h:372` → `parseArgs` stores `max_split_size_` (`:342`), read at `:180-181`, plus a device parser hook. It tunes stock's block splitting, and stock still serves weights until step 5. |
| `[defaults] cuda_alloc_conf` | `config.hpp:456`, `src/config.cpp:1116`, doc block `src/main.cpp:107-150` | same — it parameterises the allocator that is still live for weights at step 4. Keep the key **parsed-and-ignored with a warning** for one release; do not delete it from the parser. |
| `cudaMallocAsync` ban rationale | `src/main.cpp:118-120` | moot only once nothing reaches stock |

### C. Fragmentation subsystem — remove with step 4, as ONE unit

Its pieces are mutually referential and the ordering is load-bearing (§5.2).

| symbol | decl | def | callers |
|---|---|---|---|
| `GpuLedger::sample_fragmentation`, `ledger::FragSample` | `gpu_ledger.hpp:255-274`, `vram_ledger.hpp:128-135` | `gpu_ledger.cpp:1016-1155` | `gpu.cpp:219` ← `gpu_runner.cpp:814` |
| defrag escalation block | — | `gpu_runner.cpp:806-876` | (quiesce try-lock `:845`, `set_defragging` `:860/:872`, `hard_teardown` `:863`, `record_nuke` `:871`) |
| `GpuLedger::pool_truth`, `ledger::PoolTruth` | `gpu_ledger.hpp:647`, `vram_ledger.hpp:115-126` | `gpu_ledger.cpp:928-983` | `:987`, `:1746` |
| `GpuLedger::walk_default_pool` | `gpu_ledger.hpp:654-655` | `gpu_ledger.cpp:985-1007` | `:1012`, `:1022`, `:1137` |
| `GpuLedger::refresh_trapped_bytes`, `trapped_bytes()`, `trapped_bytes_` | `gpu_ledger.hpp:281,287-289,729` | `gpu_ledger.cpp:1009-1014` | `:809,:1784,:1906,:2001`; read at `:1527,:1612` |
| `Gpu::trapped_bytes`, `Gpu::sample_fragmentation`, `Gpu::set_frag_ratio`, `frag_ratio_` | `gpu.hpp:141-142,289,399,556` | `gpu.cpp:219-222,597-600` | `gpu_runner.cpp:815` |
| `GpuLedger::record_nuke`, `teardown_interval_elapsed`, `last_nuke_ns_` | `gpu_ledger.hpp:353-354,772` | `gpu_ledger.cpp:1157-1171` | `gpu_runner.cpp:849,:871` |
| `events.hpp::AllocatorFragmented` + subscriber | `include/foxburrow/events.hpp:419-426` | — | `src/http_server.cpp:5881` |
| residency-policy knobs | `vram_ledger.hpp:231,237-239,243,252,256-267,272` | `gpu_ledger.cpp:198,202,206,210,216,228,235-252` | `src/main.cpp:1454-1470,1613` |
| INI keys | `config.hpp:312,315,318,321,324,326,346,353,354,355,295` | `src/config.cpp` | — |

**Prerequisite:** the weight arena (step 5) must land in the same commit **or
after** this deletion. Never before.

**Keep and re-purpose:** `Gpu::defragging()` / `set_defragging()`
(`gpu.hpp:150-151`) — its 11 readers (`scheduler_driver.cpp:54`,
`scheduler.cpp:710`, `dispatcher.cpp:774,2103,2205,2256,2310,2328,2366,2420`) are
a generic "card temporarily out of placement" gate, which is exactly what the
slot-reset path wants. Delete only the defrag **caller**.

**Keep and re-point:** `Gpu::ForeignScope` / `foreign_aux_inflight`
(`gpu.hpp:299,308-321`, `gpu.cpp:239-242,251-259`) — it marks "a foreign thread
is mid-forward on this card", which still matters for the slot-reset gate. Delete
`frag_quiesce_mu`'s defrag caller only.

### D. OOM ladder — step 7a

| symbol | decl / def | callers |
|---|---|---|
| `include/foxburrow/oom_recovery.hpp` (whole file, 277 lines) | `:1-277` | includers: `anima_pipeline.cpp:37`, `dispatcher.cpp:9`, `esrgan_common.cpp:3`, `image_ops.cpp:12`, `ltx_pipeline.cpp:6`, `pipeline.cpp:18`, `sdxl_component_owner.cpp:12`, `sdxl_helpers.cpp:6`, `upscale_op.cpp:11`, `gpu_runner.cpp:7` |
| `with_oom_recovery<F>()` | `oom_recovery.hpp:112-274` | `esrgan_common.cpp:50`, `image_ops.cpp:234,333`, `pipeline.cpp:1519,1574,1588,2590`, `sdxl_helpers.cpp:216,316` |
| `is_cuda_oom` | `oom_recovery.hpp:56-69` | **PRESERVE** — `ltx_pipeline.cpp:2048`, `sdxl_helpers.cpp:249,338,653`, `image_ops.cpp:138` |
| `detail::drain_cache`, `drop_all_pipelines_hook`, `drop_all_pipelines` | `oom_recovery.hpp:74-78,92-99` | installer `dispatcher.cpp:244-251`; callers `oom_recovery.hpp:199`, `gpu_runner.cpp:739` |
| `GpuLedger::recover_one_oom` / `Gpu::` | `gpu_ledger.hpp:237` / `gpu.hpp:286` | `gpu_ledger.cpp:891-926` / `gpu.cpp:204-207` ← `oom_recovery.hpp:152` |
| `GpuLedger::has_evictable` / `Gpu::` | `gpu_ledger.hpp:240` / `gpu.hpp:287` | `gpu_ledger.cpp:1250-1258` / `gpu.cpp:209-212` ← `oom_recovery.hpp:147` |
| `GpuLedger::hard_teardown` / `Gpu::` | `gpu_ledger.hpp:252` / `gpu.hpp:288` | `gpu_ledger.cpp:1173-1248` / `gpu.cpp:214-217` ← `oom_recovery.hpp:173`, `gpu_runner.cpp:616,863`, `minimax_h3_pipeline.cpp:1386` |
| runner rungs | `gpu_runner.cpp:484-493, 540-648, 637-684, 695-722, 730-743` | — |
| `Stage::oom_attempts` / `note_oom_attempt` / `kStageOomRetryCap` | — | `gpu_runner.cpp:658-664` — **keep `Stage::retriable()`**, it gates the non-OOM requeue |

**Prerequisite:** step 4 (transients ours) — until then a stock `allocate()` can
still throw.

### E. Admission ladder — step 7c

| symbol | decl | def | call sites |
|---|---|---|---|
| `SDXLPipeline::ensure_vram_for_stage[_adm]` | `sdxl_pipeline.hpp:246,255` | `sdxl_component_owner.cpp:756-911` | `sdxl_helpers.cpp:161,373,601`; `pipeline.cpp:635,1326,1836,2081,2339,2518,2649,2817` |
| `ZImagePipeline::ensure_vram_for_stage` | `zimage_pipeline.hpp:94` | `zimage_pipeline.cpp:834-870` | `zimage_pipeline.cpp:1028,1273` |
| `Flux2Pipeline::ensure_vram_for_stage` | `flux2_pipeline.hpp:87` | `flux2_pipeline.cpp:930-968` | `flux2_pipeline.cpp:787,862` |
| `ltx_ensure_vram` | — | `ltx_pipeline.cpp:423-470` | `:771,1062,1267,1336,1411` |
| `h3_ensure_vram` | — | `minimax_h3_pipeline.cpp:79-140` | `:535,749,949,1020` |
| `reserve_stage_run` | `gpu.hpp:646-649` | `gpu.cpp:310-350` | `wan_pipeline.cpp:750,758,797,808,885,896,1022,1049`; `anima_pipeline.cpp:875,1361,1773,1831`; `stage_decomposers.cpp:2581,2901,3319` |
| `reserve_for_stage`, `StageComponent` | `gpu.hpp:630,650-654` | `gpu.cpp:352-388` | `zimage_pipeline.cpp:869`, `flux2_pipeline.cpp:968` |
| `Gpu::reserve` / `try_reserve` | `gpu.hpp:447-451,464-469` | `gpu.cpp:700-707,709-722` | `sdxl_component_owner.cpp:899` |
| `GpuLedger::admit_activation_pinned` | `gpu_ledger.hpp:484-492` | `gpu_ledger.cpp:1380-1421` | `gpu.cpp:718` |
| `GpuLedger::admit_activation` | `gpu_ledger.hpp:595-601` | `gpu_ledger.cpp:1818-2021` | `gpu_ledger.cpp:1403,2031` |
| `GpuLedger::reserve_aux` / `Gpu::` | `gpu_ledger.hpp:606` / `gpu.hpp:457-458` | `gpu_ledger.cpp:2037-2083` / `gpu.cpp:690-694` | `image_ops.cpp:307`, `upscale_op.cpp:132`, `anima_pipeline.cpp:1586` |
| `AdmissionStatus` / `AdmissionResult` | `vram_ledger.hpp:213-218` | — | above |
| `VRAMReservation` (`Gpu::Hold`) | `vram_ledger.hpp:162-201`, alias `gpu.hpp:433` | `release()` at `gpu_ledger.cpp:2160-2191` | ~50 declaration sites across 15 files |
| `GpuLedger::release_reservation`, `reserved_bytes_`, `reserved_bytes()` | `gpu_ledger.hpp:629,693,495` | `gpu_ledger.cpp:2139-2158,1428-1431` | `VRAMReservation::release`; `http_server.cpp:4872` |

**Prerequisite:** step 6 must have cut `can_host` over, and `reserve_stage_run`'s
throw at `gpu.cpp:338-347` must be replaced first — it is the **only** won't-fit
signal 13 call sites have, and 8 of them are `wan_pipeline`, which the user tests
by hand.

**Prerequisite for `reserve_aux` specifically:** its three callers are
**off-ledger consumers on foreign threads** — the VLM caption
(`image_ops.cpp:307`, 9 GiB), cross-GPU ESRGAN tiles (`upscale_op.cpp:132`), and
Anima aux (`anima_pipeline.cpp:1586`) — plus the tagger, which shares a card with
a running generation by design. §1.10's "scheduler makes room before dispatch"
has no answer for a consumer the scheduler did not dispatch. **They get a
permanent AUX `SizeClass`** on every card that advertises those capabilities;
that slot must exist before `reserve_aux` is deleted. Also: `esrgan_tiled_upscale`'s
`budget` parameter (`include/foxburrow/esrgan_common.hpp:50`) is computed three
different ways on purpose by its three callers — redesign it to take a granted
band, not a number.

### F. Eviction-to-make-room — step 7d

| symbol | decl | def | callers |
|---|---|---|---|
| `GpuLedger::reserve_for` (both overloads) | `gpu_ledger.hpp:210-213,217-220` | `gpu_ledger.cpp:559-889` (330 lines) | `gpu.cpp:201`; `gpu_ledger.cpp:1879,1932,1963,2072` |
| `Gpu::evict_for` | `gpu.hpp:279-282` | `gpu.cpp:196-202` | `minimax_h3_pipeline.cpp:111,112,978`; `ltx_pipeline.cpp:458,460,1114,1369,1993`; `dispatcher.cpp:682`; `gpu.cpp:325` |
| `GpuLedger::estimate_eviction`, `ledger::EvictionEstimate` | `gpu_ledger.hpp:227-231`, `vram_ledger.hpp:87-92` | `gpu_ledger.cpp:510-557` | `block_prefetcher.cpp:167` |
| `Gpu::estimate_eviction` | `gpu.hpp:331-334` | `gpu.cpp:266-273` | above |
| scheduler candidate/plan build | — | `scheduler.cpp:865-980` | — |
| `physically_clearable` + `PRESSING ON` + the defer branch | — | `scheduler.cpp:1010-1089` | — |
| `SchedContext::eviction_plan`, `Placement::eviction_plan`, `Placement::score` | `scheduler.hpp:96,97` | written `scheduler.cpp:1215-1216,1256-1257` | **write-only — CONFIRMED, not "verify by build"** (§8 Q7) |

> **Q7 is settled: they are write-only.** All six `Placement` consumers read
> `gpu_index` and nothing else — `src/scheduler_driver.cpp:424-425`, `:476-477`,
> `:588-591`, `:978`, `:1041`, `:1123`, `:1146-1148`. So the ~120-line
> eviction-plan build at `scheduler.cpp:861-981` runs on **every placement
> decision in production today** and its result is discarded; the runner
> re-derives eviction independently. Deleting these two fields is unobservable,
> and it removes the last consumer of the two-tier planner, which makes that
> deletion clean rather than partial.

**KEEP — but much less than an earlier draft kept.** §4.I deletes the eviction
engine outright, because fixed slots make the victim the slot's occupant rather
than a search result. What survives is `eviction_horizon.hpp` /
`eviction_tier.hpp` / `demand_tracker` for the one residual decision: **which of
the N interchangeable slots of a `count > 1` class to displace**, which is LRU
over N, not a scored subset search. `plan`, `pick_min_byte_subset` and
`estimate_reload_ms` go with the engine.

### G. Honest-Floor denominator — step 7e

| symbol | decl | def | call sites |
|---|---|---|---|
| `GpuLedger::available_bytes` / `Gpu::` | `gpu_ledger.hpp:557` / `gpu.hpp:191` | `gpu_ledger.cpp:1479-1568` / `gpu.cpp:176-179` | **33**: `scheduler.cpp:806`; `scheduler_driver.cpp:232`; `gpu.cpp:324,337,383`; `sdxl_component_owner.cpp:865`; `ltx_pipeline.cpp:453,463,1112,1116,1367,1945,1996`; `upscale_op.cpp:124`; `minimax_h3_pipeline.cpp:105,134,139,845,976`; `sdxl_helpers.cpp:478,479`; `sdxl_components.cpp:230`; `wan_pipeline.cpp:937,938`; `zimage_pipeline.cpp:1218,1219`; `block_prefetcher.cpp:136,137`; `dispatcher.cpp:968,1108`; `anima_pipeline.cpp:628,1581`; `http_server.cpp:4868`; internal `gpu_ledger.cpp:836,1660,1874,1907,1933,1964,2052,2064` |
| `cached_available_bytes`, `refresh_drv_free_`, `drv_free_cached_bytes_`, `drv_free_stamp_ns_` | `gpu_ledger.hpp:612,746-747,778` | `gpu_ledger.cpp:1586-1627,1456-1477` | `http_server.cpp:4869` |
| `capacity_if_idle` | `gpu_ledger.hpp:622-623` | `gpu_ledger.cpp:1629-1644` | `gpu_ledger.cpp:1938` |
| `reclaimable_bytes` / `Gpu::` | `gpu_ledger.hpp:533` / `gpu.hpp:394` | `gpu_ledger.cpp:1651-1668` / `gpu.cpp:592-595` | `http_server.cpp:4870` |
| `include/foxburrow/honest_floor.hpp` (whole file, 79 lines) | `:26-41,56-77` | — | orphaned by `available_bytes` |
| `GpuLedger::reclaim_pool_if_tight` / `Gpu::` | `gpu_ledger.hpp:369` / `gpu.hpp:269` | `gpu_ledger.cpp:1703-1799` / `gpu.cpp:653-655` | `minimax_h3_pipeline.cpp:103,133,844,979`; `ltx_pipeline.cpp:462,1115,1370,1994`; `anima_pipeline.cpp:1748,1799`; `gpu.cpp:332` |
| `GpuLedger::log_vram_breakdown` / `Gpu::log_breakdown` | `gpu_ledger.hpp:362` / `gpu.hpp:290` | `gpu_ledger.cpp:1670-1701` / `gpu.cpp:224-227` | `gpu_runner.cpp:615,617` → replaced by `map()` |
| `GpuLedger::set_ceiling` / `Gpu::` + `setMemoryFraction` fence | `gpu_ledger.hpp:429` | `gpu_ledger.cpp:1293-1373` (call at `:1358`) | `src/main.cpp:1337` |
| budget/fence members + accessors | `gpu_ledger.hpp:450,495,507,515-516,519,626,692,701,707,730-733,737-738` | `gpu_ledger.cpp:1375-1454,1646-1649` | `gpu.cpp:186-189,602-620`; `http_server.cpp:4867-4876` |
| `free_vram`/`total_vram`, `device_free_phys` | `gpu_ledger.hpp:633-634` | `gpu_ledger.cpp:1275-1291,129-137` | `http_server.cpp:4859-4860` → replaced by slot 12 `getMemoryInfo` |
| `reserve_pinned_workspace`, `pinned_workspace_bytes`, `pinned_workspace_bytes_` | `gpu_ledger.hpp:544-545,695` | `gpu_ledger.cpp:1801-1816` | `dispatcher.cpp:377`; read `http_server.cpp:4871` — **replaced by a real Slot in step 5** |

### H. Demand constants — step 8

`include/foxburrow/cost_model.hpp` — delete: `:65,66,90,91,92,100,115,118,119,120,126,127,149,154,246,267,269,296,308,315`.
**Promote to SizeClass** (do not delete): `:157-158,174-189,197,217,220,234,242,249-250,254-255,270-274,278,286,325,326,332,333,341`.
**Keep as exact geometry** (not estimates): `:70,80,81,89` (per-tile-pixel VAE
coefficients and the fp32 accumulator), `ltx_clip_bytes` / `wan_clip_bytes` /
`h3_clip_bytes` (`stage_decomposers.cpp:2272,2296,3067`), the NVENC floors
(`stage_decomposers.cpp:2564,2884,3303`).

File-local constants to delete: `stage_decomposers.cpp:320-331` (gate bpp +
`kPeakMultiplier`) and `activation_bytes_for` at `:364-370` (~14 call sites);
`ltx_dit_activation_bytes` `:2292`; `wan_dit_activation_bytes` `:2318`;
`src/wan_vae.cpp:758,771,853` (the 1.75 / 2.05 / 0.92 fudge factors — they exist
only to survive an allocator we no longer run);
`vram_prefetch_reserve_bytes` (`config.hpp:329`, `src/config.cpp:1095`,
`gpu_ledger.cpp:220-226`, `src/main.cpp:1463`) and
`BlockPrefetcher::configure_lookahead`'s net-benefit scan
(`src/block_prefetcher.cpp:108-190`) — the prefetch window becomes a RingSlot.

### H2. The audit suite — five tests fail, and they fail SILENTLY

The plan deletes symbols that `scripts/audit/tests/` asserts the *presence* of.
These are `require_grep` assertions, so they do not break the build — they break
the audit run, after the fact, and an earlier draft did not mention them at all.
Each must be updated **in the same commit as the deletion it tracks**, never as
follow-up cleanup:

| test | asserts | dies at | becomes |
|---|---|---|---|
| `test_4_4_producers.sh:13` | `AllocatorFragmented` has a producer | step 4 | drop the event from the producer list |
| `test_4_3_event_catalog.sh:14` | `AllocatorFragmented` is in the catalog | step 4 | drop from catalog list |
| `test_4_5_ws_forwarders.sh:11` | a WS forwarder exists for it | step 4 | drop; see wire note below |
| `test_3_3_oom_recovery_layers.sh:10` | `require_grep "hard_teardown"` in `oom_recovery.hpp` | step 7a | the 3-layer ladder is gone; the test must assert the *new* contract — that admission cannot fail — or be deleted with the ladder |
| `test_3_1_lazy_eviction.sh` | eviction is demand-driven, via `ensure_vram_for_stage` | step 7d | rewrite against the arena's own admission path |

**Wire note.** `AllocatorFragmented` is published (`src/gpu_ledger.cpp:1045`),
declared (`include/foxburrow/events.hpp:419`), and forwarded to WS
(`src/http_server.cpp:5881`) — but **no consumer exists in the bot** (verified by
grep over `~/dev/bot/src`). Removing it is therefore a wire-schema removal with
zero subscribers, not a protocol break, and needs no bot-side coordination. This
is the one deletion in the plan that looked like a compatibility problem and is
not; do not let that generalise to `cuda_alloc_conf` (§4.B2), which is
config-facing and *does* need a deprecation release.

**Standing rule.** Before every deletion commit, run
`grep -rl "<symbol>" scripts/audit/ tests/` alongside the `src/ include/` grep.
Section §6's per-step "Pass" greps only cover `src include`, which is exactly why
this class of breakage survived two drafts.

### I. The ledger and the eviction engine come OUT

The stated goal is that foxburrow does all of this **directly with the
allocator**. An earlier draft under-delivered on that: it wrote *"`GpuLedger`
does not disappear"* and then listed most of the eviction subsystem as
surviving. That is backwards. State it plainly:

**`GpuLedger` and `VramLedger` are deleted as subsystems.** There is no separate
object tracking residency, because the Arena *is* residency — a slot is occupied
or it is not, and that is not an estimate, a sample, or a reconciliation against
the driver. Every "how much is on this card" question is answered by walking a
fixed table we wrote ourselves.

**The eviction engine is deleted outright.** `eviction_planner`, `score_entry`,
`recency_factor`, `frequency_factor`, `reload_cost_factor`, the whole
cost-resolver and min-subset machinery: gone. Not ported, not re-expressed. The
reason is structural, and it is the single largest simplification the slot model
buys:

> With fixed per-`ClassKey` slots, **the eviction decision no longer exists.**
> Admitting ClassKey K does not search the card for a cheapest-subset of victims
> across heterogeneous tenants. It looks at the slots of class K. If one is free,
> nothing is evicted. If none is free, the victim *is* the occupant — there is no
> choice to make and therefore no policy to compute. `Arena::admit()` returns the
> answer by table lookup, in constant time, with no scoring.

What is left of "policy" is one narrow case: a `SizeClass` with `count > 1` holds
N interchangeable tenants of the same class, so something must pick which of the
N to displace. That is **LRU over N slots** — a timestamp compare, not a scored
search over the card. `Entry::access_count` and a `last_used` stamp are the only
survivors of the scoring code, and they exist to order N same-class slots,
nothing more.

**Also deleted, because the questions stop being asked:** the Honest-Floor
denominator, the admission ladder, the retry-and-shrink ladder, the OOM recovery
cascade, `sample_fragmentation` / `PoolTruth` / `trapped_bytes` (§4.C), and every
`cudaMemGetInfo`-derived headroom estimate. An allocator that owns the whole span
does not estimate its own headroom; `free_middle()` is exact.

**What genuinely moves into the Arena** — this is a much shorter list than the
draft's, and every item is a data structure, not a policy:

- **Entry table:** `ledger::Entry` (`vram_ledger.hpp:34-66`),
  `GpuLedger::InternalEntry` (`gpu_ledger.hpp:659-682`) → `Slot::tenant` +
  `WeightRegion`. The `unloading` guard (`:667`) and `pin_count` (`:681`) come
  across **unchanged** — both encode fixed bugs.
- **Tokens:** `Token`/`kInvalidToken` (`vram_ledger.hpp:30-31`),
  `register_entry`, `set_bytes`, `touch`, `forget`, `is_resident`, `snapshot`,
  `bytes_resident`, `resident_bytes_for`, `store_id`. Token identity stays
  monotonic-never-recycled (`gpu_ledger.hpp:99-107` records why churn breaks
  pin/unpin pairing).
- **Pins:** `pin`, `is_pinned`, `pinned_tokens`, `Gpu::pin_hold` — verbatim.
- **Unload:** `Entry::unload` hook, `GpuLedger::unload`, `UnloadOutcome`
  (`vram_ledger.hpp:141-149`) → `Slot::reclaim`, strengthened by per-byte
  verification.
- **Scoring — almost none of it.** `Entry::access_count` and a `last_used` stamp
  survive, and ONLY to order the N interchangeable slots of a `count > 1`
  SizeClass. `recency_factor`, `frequency_factor`, `reload_cost_factor`,
  `score_entry` (`gpu_ledger.cpp:51-68`), `Entry::evict_priority` and all of
  `eviction_planner` are **deleted** — they answer a question (which subset of
  unlike tenants is cheapest to drop) that fixed slots make unaskable.
- **Content addressing:** `ComponentPayloadHash`, `Entry::payload`,
  `Gpu::key_matches_entry`, `tokens_for`, `warm_bytes` — this is how a slot
  decides "the next checkpoint's CLIP-L is byte-identical, do not re-transfer",
  and it is directly load-bearing for §1.4.
- **Commitments:** `Gpu::commit_job` / `release_job` / `family_committed` /
  `model_committed` / `committed_bytes` / `set_max_parallel` /
  `max_parallel_for` (`gpu.hpp:216-262`) — re-expressed in slot units.
- **Contention clock:** `contended_ms()` and `bump_inflight` survive as
  telemetry, but the **trigger moves**: `inflight_` is bumped today by
  `admit_activation`/`reserve_aux` and decremented by `~VRAMReservation`. It must
  be re-driven from the stage bracket, or every `queue_stages` duration row
  silently reverts to un-billed.

---
## 5. Gotchas

Grouped by kind. Every one has a verified source and a concrete mitigation.

### 5.1 Lifecycle — startup, shutdown, and the things that only fail at the edges

**G1 — torch calls `init()` before any budget exists.**
*Symptom:* if `init()` carves, it carves against nothing (capacity comes out as
the whole card or as zero, and `vram_safety_margin_mib` is never consulted). If
it does not carve, `Arena::base` is null when `torch::randn` on
`src/main.cpp:911` calls `allocate()` and the daemon segfaults at startup on a
line whose comment says it is a telemetry prewarm.
*Mitigation:* §2.6 + §2.7 — `init()` sizes empty handles only; carving is
`fb::arena_carve_all()` after `src/main.cpp:1337`; bootstrap mode covers the
window. Log the first `init()` **with its caller** so the ordering is visible in
every boot log rather than inferred.

**G2 — which call reaches `init()` first flips on an INI boolean.**
*Symptom:* works on Glucose (prewarm on, taggers eager), faults on a burrow with
`vram_prewarm = false` and no pinned/preload models — a config that exists
precisely on the big multi-GPU workers. Then someone deletes `src/main.cpp:994`
as an obvious orphan of the deleted fence and first-init relocates from `:994` to
`:1145`, *after* `Gpus::init`.
*Mitigation:* never let correctness depend on which arrives first. Keep `:994`,
retitle its comment, make `init()` unconditionally idempotent.

**G3 — carving per *visible* device takes a card the operator excluded.**
*Symptom:* on a shared box the daemon boots and takes the entire VRAM of an
unconfigured card, evicting a sibling `foxburrowd` — at startup, every time, with
no error, because under the stock allocator this was invisible (allocation was
lazy).
*Mitigation:* carve only `enabled_cuda_index` (`src/main.cpp:852-854`).
`allocate()` on a device with no arena is a named throw, never a lazy carve.

**G4 — `Gpus` destructs BEFORE two things that free CUDA tensors.**
*Symptom:* segfault at exit inside `~UniqueVoidPtr`, or a throw out of
`~MemPool` during unwind — the `terminate called recursively` / `no active
exception` signature that `src/main.cpp:208-240` was written to diagnose and
which historically left corrupt cores. Also segfaults any test binary calling
`Gpus::reset_for_tests()` (`src/gpus.cpp:118`).
*Evidence:* function-local statics destruct in reverse construction order.
Construction: `PinnedStagingRing` (`main.cpp:1052`) → `global_vae_cache()::inst`
(`:1070`, `src/vae_cache.cpp:358-361`) → `Gpus::instance_holder()::ptr`
(`:1082`, `src/gpus.cpp:42-44`) → `ModelCache::holder()::h` (`:1143`). So `Gpus`
dies **before** `global_vae_cache`, which holds per-device CUDA modules. And
`g_tagger_pools` (`src/tagger_cache.cpp:67`) is **file-scope**, constructed in
`.init_array` before `main`, so it destructs last of all — and `~MemPool`
unconditionally calls slots 33 → 30 → 7 → 31.
*Mitigation:* §1.1 — the allocator object has static storage duration and is
**never destroyed**; `Gpu` holds a non-owning pointer. Slot 1 (deleting dtor)
must never execute.

**G5 — you will never observe G4, because the normal stop path skips static
destruction.**
*Symptom:* the UAF sits latent through weeks of `bash bin/restart_burrow.sh` and
every production restart, then fires the first time someone stops the daemon
cleanly, presenting as an unrelated intermittent crash with a corrupt core.
*Evidence:* `bin/restart_burrow.sh:19` is `pkill -x foxburrowd` = SIGTERM;
`include/foxburrow/crash_context.hpp:227-231` re-raises with default disposition;
`src/main.cpp:1644-1660` states the shutdown semantics *"do NOT drain in-flight
work or run the graceful teardown below"*. Only `server.run(); return 0;`
(`:1662-1676`) runs the destructors.
*Mitigation:* a deliberate clean-exit run is part of **step 3** acceptance, not
step 7. Additionally, latch a process-is-ending flag from an `atexit` registered
at carve time: after it is set, frees become logged no-ops instead of map
mutations, so a late free is a log line rather than a fault.

**G6 — free-path CUDA calls during static destruction hit an unloading driver.**
*Symptom:* exit-time abort with `terminate called after throwing an instance of
'c10::Error'` and nothing else — no `what()`, no backtrace, because the throw
happened inside a destructor mid-unwind.
*Evidence:* `libcudart.so.13` carries a `DT_FINI_ARRAY`, so late CUDA calls can
return `cudaErrorCudartUnloading` / `cudaErrorDeinitialized`, and every
`C10_CUDA_CHECK` converts that to a `c10::Error`.
*Mitigation:* every driver call reachable from free / `emptyCache` /
`releasePool` / the allocator dtor is `noexcept` and swallows those two errors
**by name**. Never `C10_CUDA_CHECK` in the reclaim path.

**G7 — the recovery probe can never succeed again.**
*Symptom:* a card that trips one sticky fault stays Offline until a daemon
restart, with `recovery probe: 16 MiB alloc failed (out of memory); retrying`
every 10 s — which reads as genuine VRAM pressure, so the operator investigates
something that does not exist. Fleet capacity silently drops by a card.
*Evidence:* `src/gpu.cpp:840-900` — `CUDAGuard; emptyCache(); cudaMalloc(&p, 16
MiB)` on a 10 s tick, calling `go_online()` only on `cudaSuccess`. It is the only
automatic path back from `Gpu::go_offline` (`src/gpu.cpp:729`), reached by e.g.
the sticky-fault exclusion at `src/pinned_staging.cpp:49-65`.
*Mitigation:* convert to an arena liveness check in **step 4**, the same commit
that carves. Secondary hazard: that periodic `cudaFree` also invalidates any
`cudaStreamCaptureModeGlobal` capture in flight on another lane.

**G8 — the restart wait is too short and looks at one GPU.**
*Symptom:* the new daemon launches while the old CUDA context is still draining,
its carve fails, and the failure surfaces as a bare `cudaMalloc: out of memory`
at a line with nothing to do with any model — a routine restart becomes a manual
recovery.
*Evidence:* `bin/restart_burrow.sh:25-30` polls
`nvidia-smi --query-gpu=memory.used | tail -1` for `< 500` MiB, capped at
60 × 0.5 s = 30 s, then relaunches regardless. `tail -1` means only the **last**
GPU is polled. Today's many-segment pattern releases incrementally; one whole-card
`cudaMalloc` is released as one unit at process death.
*Mitigation:* carve with a bounded retry loop and a named failure that reports the
still-resident PID (this promotes the existing "~20 s after kill" rule from
advisory to load-bearing). Update the script to poll **every enabled** GPU and
raise the cap.

**G9 — carving nine multi-GiB arenas is a serialized driver operation.**
*Symptom:* a 24–30 GiB `cudaMalloc` × 9 devices, serialized, turns a ~3 s restart
into tens of seconds — and it lands on the restart-after-every-change development
loop, degrading the ability to iterate on the allocator itself.
*Evidence:* `include/foxburrow/pinned_staging.hpp:15-22` records a per-model
`cudaHostAlloc`/`cudaMalloc` pattern that *"was serializing every GPU's cudaMalloc
on the driver allocation lock"*.
*Mitigation:* **none needed — measured, and the premise is false** (§8 Q5).
On this box, with the daemon running: **21,189 MiB carved in 25.1 ms** on the
5090, 3,696 MiB in 3.6 ms on the 4070 SUPER — ≈1.18 µs/MiB, near-linear across a
5.7× size range. A 30 GiB carve is ~36 ms; **nine devices serialized is ~324 ms,
once, at startup.** That is not "tens of seconds" and does not degrade the
restart loop. Carve serially, on one thread, and keep the code simple.

The `pinned_staging.hpp` evidence remains true but does not generalise: it
describes a **per-model, repeated** `cudaHostAlloc`/`cudaMalloc` pattern
contending on the driver lock during steady-state operation. This is **one**
allocation per device at startup, which is the opposite workload.

What *does* survive from G9 is its last sentence, and it is unconditional:
whatever ordering is chosen must complete **before any lane can capture a CUDA
graph**, since `capture_begin()` with `cudaStreamCaptureModeGlobal` makes any
later driver allocation on any thread fatal.

Two further measurements from the same probe, both useful elsewhere: reported
free memory dropped by *exactly* the bytes requested (23,828 − 21,189 = 2,639
after), so there is **no per-allocation driver overhead** to budget at this
granularity; and first-touch is cheap — 13.1 ms to memset 21 GiB — which
independently confirms §1.4's ~5 ms-per-5 GiB `reset(S)` figure and makes zeroing
the whole arena at carve affordable.

### 5.2 Sequencing — where a wrong order produces a running, destructive system

**G10 — modelling the arena as ONE segment INVERTS `PoolTruth`.**
*Symptom:* not a compile break — a card that schedules a `hard_teardown` at
**every job boundary**, forever, on a healthy system. Shadow mode melts down and
the cause looks like the allocator.
*Evidence:* `src/gpu_ledger.cpp:955-961` — a segment with
`0 < allocated_size < total_size` contributes its **whole remainder** to
`trapped`, and only `allocated_size == 0` contributes to `releasable`. One
always-partially-allocated arena segment therefore reports `trapped` = the entire
free arena and `releasable` = 0 **permanently**, pinning `fragmentation_ratio`
near 1.0, firing `AllocatorFragmented` (`include/foxburrow/events.hpp:420`)
continuously, and triggering the escalation at `src/gpu_runner.cpp:816`.
*When it fires:* **step 4, not step 5.** Two drafts have now mis-dated this, in
opposite directions, so state the trigger precisely: G10 fires the first moment
*our* `snapshot()` (slot 40) reports the carve as a segment. That is step 4 —
`arena_carve_all()` runs there, and from step 4 the transient path is ours, so
what `PoolTruth` walks is our segment list. It is **not** gated on weights: an
arena holding nothing but lane bands still satisfies
`0 < allocated_size < total_size` on essentially every sample, which is the
inverting condition. Step 3 is safe only because shadow mode forwards `snapshot()`
straight through to stock and the arena does not exist yet.

*Mitigation:* **the fragmentation subsystem (§4 group C) must be deleted no later
than the same commit that carves the arena — step 4. Never after.** This is the
single hardest ordering constraint in the plan. Note this pulls group C one step
earlier than §4.C's own heading says; §4.C is corrected to match. If for any
reason group C must outlive step 4, the only safe alternative is for our
`snapshot()` to report **per-region** segments (one per slot, per lane band, per
pool) rather than one arena-wide segment — in which case the walk stays honest
and G10 never arms. That is a real option, and it is cheaper than it sounds
because the region table already exists; it is not the default only because it
commits us to keeping a subsystem the plan otherwise deletes.

**G11 — the shadow-mode oracle disappears exactly when it is needed.**
*Symptom:* step 5's comparison is against `snapshot()`, but after step 4 the code
being compared against **is us**.
*Mitigation:* the oracle for steps 4–5 is `cudaMemGetInfo` (the base class's
`getMemoryInfo`, still reachable as a raw driver call) plus the **stock**
allocator's residual snapshot, not ours. And per-region agreement is not
checkable at all: `SegmentInfo.blocks` is only meaningfully populated with
history recording on, and `src/gpu_ledger.cpp:964` already special-cases
`seg.blocks.empty()`.

**G12 — a mid-run swap leaves a permanent invisible stock residue.**
*Symptom:* the arena over-subscribes and the **first** large weight load after
the swap fails at `cudaMalloc`, at startup, before any job, on the card with the
most pre-swap activity.
*Evidence:* every `StorageImpl` caches the raw `Allocator*` at creation
(`~/libtorch/include/c10/core/StorageImpl.h:398`) and
`at::native::resize_bytes_cuda` re-allocates through it
(`libtorch_cuda.so 0xfb6374` → vtable slot 2), **never** through the atomic. So a
tensor alive across the swap that is later `resize_`d allocates stock bytes our
budget cannot see and our `emptyCache` cannot return.
*Mitigation:* pin the swap to process start (§2.1/§2.7). This is the reason the
swap is not "live" in the rollout even though it *can* be.

**G13 — deleting `reserve_stage_run` before `can_host` is authoritative.**
*Symptom:* a clean *"CUDA out of memory: … working set does not fit on cuda:N"*
becomes an arena assert mid-forward, on the video families — exactly the ones the
user tests by hand.
*Evidence:* `src/gpu.cpp:338-347` is the **only** won't-fit signal that
`wan_pipeline` (8 sites), `anima_pipeline` (4) and `stage_decomposers` (3) have.
*Mitigation:* step 6 before step 7c, strictly.

**G14 — deleting `available_bytes` before its 89 blind consumers are converted.**
*Symptom:* a wrong **tile count**, not a wrong schedule. Degraded output quality
and 3–5× slower decodes, with no error and no log line.
*Mitigation:* step 7f before step 8; and see §5.3, which is the same hazard
stated per-site.

### 5.3 Silent orphans — code that keeps running and stops meaning anything

Every one of these computes a **delta** or a **fraction** of a number the arena
turns into a constant. None of them errors when the answer becomes zero.

| site | what it computes | what it becomes | consequence |
|---|---|---|---|
| `src/dispatcher.cpp:365-379` | tagger pinned-workspace reservation = `max(cudaMemGetInfo free delta, reserved_bytes delta)`, guarded by `if (pool_bytes > 0)` at `:377` | **0** — `reserved_bytes` never moves, driver-free never moves | the reservation is **never made**, silently, no log line |
| `src/image_ops.cpp:117-160` | same, on the lazy-load path, freezing on an "uncontaminated window" | never freezes | retries forever |
| `src/wan_vae.cpp:829-845` `decode_budget_bytes` = `driver_free + (reserved − allocated)` | drives the tile ladder at `:940-1001` (`kBudgetFraction 0.92`, `kTileLadderLatent`) | constant | picks a tile count for a card it believes is full |
| `src/sdxl_helpers.cpp:85-86` | `pick_vae_tile_decode(card.ledger_free_vram())` — the comment says *"DRIVER truth (cudaMemGetInfo)"* | ~0 | `gather_evict_candidates` (`src/vae_tile_selector.cpp:251-275`) skips pinned + the active VAE + hot components, leaving only the 31.9 MiB upscaler; `options` comes out empty, the warn at `:388` fires, and the LAST-RESORT fallback at `:394-399` returns **tile=32, tile_batch=1, evict-everything**. At 2048² that is 121 tiles of 256 px instead of 9 of 768 px — the selector's own model predicts **~5.8 s vs 1.838 s** — and it evicts the RealESRGAN weights the next hires job needs. **78,750 jobs of exactly this shape in 30 days.** |
| `src/sdxl_helpers.cpp:477-486` | ESRGAN budget = `available_bytes()`, fallback `cudaMemGetInfo × 0.85` | ~0 | `pick_rrdbnet_tile_size` (`src/realesrgan.cpp:416-455`) exhausts {1024,512,256,128} and returns the hardcoded 128. At 1024² that is 64 tiles of 148 px in 32 batched groups instead of ONE untiled 1044² forward — launch-bound, and 128 px tiles at `tile_pad=10` will show seams the current path does not have |
| `src/anima_pipeline.cpp:1581-1590` | ESRGAN budget = `(avail + evictable) × 0.90` behind a `reserve_aux` hold | ~0 | same |
| `src/zimage_pipeline.cpp:1218-1219` | tile choice from `available_bytes` | constant | same class |
| `src/block_prefetcher.cpp:136-142` | prefetch depth from `available_bytes` + headroom | constant | replaced by RingSlot in step 5 |
| `src/anima_pipeline.cpp:1814` | `pick_vae_tile_decode(card.ledger_free_vram())` | ~0 | same class |
| `src/gpu_ledger.cpp:130-137` `device_free_phys` | the Honest-Floor **denominator**, upstream of every placement number | ~0 | must be converted **before** step 6, not after step 7 |

Total: **89 `cudaMemGetInfo` call sites across 34 files** (`gpu_ledger.cpp` ×15,
`gpu_ledger.hpp` ×12, `dispatcher.cpp` ×9, `sdxl_helpers.cpp` ×5, `main.cpp` ×4,
`zimage_pipeline.cpp` ×3, `sdxl_component_owner.cpp` ×3, `lora.cpp` ×3,
`http_server.cpp` ×3, `gpu.hpp` ×3, `wan_vae.cpp` ×2, `video_encoder.cpp` ×2,
`scheduler_driver.cpp` ×2, `scheduler.cpp` ×2, `gpu.cpp` ×2,
`block_prefetcher.cpp` ×2, and one each in 8 more), plus 13 `getDeviceStats`
readers.

**Mitigation:** enumerate and convert **all** of them in step 7f. The ledger-side
consumers are on the deletion list; the **pipeline-local** ones are not, and
those are where a wrong answer is a wrong tiling decision inside a running stage.

### 5.4 Concurrency

**G15 — the thread inventory is ~25×, not 1.**
Concurrent allocator-touching threads on **one** card: N `GpuRunner` threads
(one per Lane, `include/foxburrow/lane.hpp:1-40`; `active_job_` is per-**lane**,
`src/scheduler_driver.cpp:206`, so one-active-job does **not** serialize a card);
8 `tagger_pool` asio threads; `http_pool` (default 8) for
`/tag`,`/bgremove`,`/upscale`,`/caption`; `ws_handler_pool`
(`hardware_concurrency`); `io_context` threads (4); the `SchedulerDriver` thread
(`reap_terminal` frees CUDA tensors); **unbounded detached prep threads** running
`bake_component_gpu` with multi-GiB f32 device allocations and no stage bracket
(`src/scheduler_driver.cpp:873`); the EventBus dispatcher thread
(`GpuOffline` → `on_job_failed` → `StageBus::clear_stages` → CUDA frees); per-card
NVML + recovery-probe threads. `ModelRegistry` hashers/watch are CPU-only and are
the only listed thread that is not a concern.
*Symptom:* a design reasoned as "one runner thread per card, everything else is
telemetry" is wrong by a factor of ~25, and the bugs present as *"two identical
forwards diverge only when a peer lane is running"* — invisible on an idle
bring-up.
*Mitigation:* treat "reachable from a foreign thread?" as a required field on
every slot. Concretely: slots 2, 7, 9, 13, 14, 15, 24 are reachable from **every**
thread above.

**G16 — the arena lock must be a LEAF lock.**
*Symptom:* two runner threads on one card wedged forever with no log line; the
card stops accepting work, the scheduler keeps placing on it because
`busy_status` never clears, and the fleet drains into a stall. Reproduces only
when a reclaim and a cold load of a different key overlap.
*Evidence:* `include/foxburrow/device_module_cache.hpp:214-241` erases the last
`shared_ptr` **under its own write lock**, so module destructor CUDA frees run
with `cache mu_` held; a concurrent `get()` holds `cache mu_` then allocates H2D.
The existing rule is stated verbatim at `src/gpu_ledger.cpp:417-431`.
*Mitigation:* **while the arena lock is held you may not** call a reclaim hook,
`spdlog`, `EventBus::publish`, any `GpuLedger`/`ModelPool`/`DeviceModuleCache`
method, `cudaMalloc`/`cudaFree`, or any H2D. Copy `GpuLedger::unload`'s shape:
claim under the lock, run the hook outside, re-lock to commit. Thread-local depth
counter, `assert(depth == 0)` at the top of every hook invocation in debug builds.

**G17 — nothing may be logged or published from inside the map lock.**
*Symptom:* `allocate()` latency acquires `spdlog`'s sink mutex and, on a slow log
disk, its write latency. A future `/vram` subscriber that renders `map()`
self-deadlocks the card on the first event.
*Evidence:* this exact bug is already fixed once, verbatim at
`src/gpu_ledger.cpp:264-272`: *"the spdlog write, the `g_vram_event_bus_mu`
acquisition and the publish — which runs arbitrary subscriber callbacks — all
executed while holding the registry's exclusive lock … Every
`available_bytes()`/`snapshot()` reader blocked behind a subscriber, and any
subscriber that reached back into this ledger would self-deadlock."* Live
subscribers that read back: `src/http_server.cpp:5881` and the `/vram` handler.
*Mitigation:* copy out under the lock, unlock, then log/publish — the
`register_entry` shape at `src/gpu_ledger.cpp:274-302`. Better: push region events
into a lock-free ring drained by the existing EventBus dispatcher thread, so the
allocator never touches `spdlog` at all.

**G18 — cuDNN re-enters the allocator from inside an allocation attempt, on the
same thread.** See §2.8. *Mitigation:* thread-local re-entrancy flag; never a
recursive mutex.

**G19 — `emptyCache` grabbing all N arena locks is a fleet-wide convoy.**
*Symptom:* a tagger MemPool teardown on GPU 3, or one convolution's OOM retry on
GPU 0, stalls a generation on GPU 5 for the lock hold. On a 9-GPU host this is a
periodic multi-hundred-ms hiccup that shows as unexplained stage-duration
variance and gets misattributed to PCIe.
*Mitigation:* §2.8 — never hold two arena locks at once, ever, anywhere.

**G20 — scheduler-side `reset(S)` races a peer lane on the same card.**
*Symptom:* lane B is mid-forward with UNet weights live; the scheduler resets that
slot for lane A; lane B's next kernel reads bump-reallocated bytes. No fault, no
OOM — a plausible-looking wrong image, reproducible only with a peer lane running.
*Mitigation:* §1.10 — reset on the **runner** thread, gated on `slot.pins == 0`
plus a per-slot reader count, with the lease claimed atomically at placement.

**G21 — the reset gate silently never fires on a tagger-heavy host.** See §1.10.
*Mitigation:* per-slot gate, not card-wide; **count** deferred resets.

**G22 — `recordStream` on a shared module is ~2,500 lock acquisitions on the
cross-lane hot path.**
*Symptom:* a cross-lane module handoff goes from microseconds to tens of
milliseconds and the peer lane's `allocate()` is starved for the whole walk —
per-stage jitter that scales with lane count and looks like PCIe contention.
*Mitigation:* §2.3 — batch entry point, per-**slot** use sets, event pool.

**G23 — the tagger's pool filter is thread-keyed and installed from an 8-thread
pool; only a per-device mutex currently makes "one filter per (device, id)" safe.**
*Symptom:* the day `src/image_ops.cpp:96,106`'s `TagDevState::fwd_mu` is removed
or a second concurrent tag path appears, thread B's `begin` overwrites thread A's
filter and thread A's `end` removes routing while B is still allocating — B's
activations land on a lane band and are reclaimed at a stage boundary that is not
theirs, or a generation's tensors are routed into the walled-off tagger pool
where `emptyCache` can never reach them.
*Mitigation:* §1.8 — a **stack** of `(id, filter)` per device, walked in reverse
install order, evaluated on the allocating thread; `endAllocateToPool` removes its
own entry by identity.

**G24 — holding the arena lock across a slot fill is a seconds-long priority
inversion.**
*Symptom:* lane B's single 4 MiB transient `allocate()` blocks for the entire cold
load of lane A's 20 GiB LTX DiT. The card looks hung; `StagePeakMeter` attributes
40 s to lane B's "compute". And if a reclaim path ever acquires a
`model_loader_gate` permit while holding an arena lock, the daemon-wide deadlock
`include/foxburrow/model_loader_gate.hpp` warns about becomes real (2–3 permits
**process-wide**, re-entrant per thread for exactly that reason).
*Mitigation:* split the locks — a slot's bump cursor advances under a per-slot
lock (or a plain atomic `fetch_add` on the slot's own cursor); the card-wide lock
covers only slot allocation/reset and the band edges. **Hard rule: never hold any
arena lock across an H2D, a `cudaMemcpy`, a loader-gate acquire, or a disk read.**

**G25 — the swap's registry half is documented init-time-only and every point
where capacity is knowable already has threads running.**
*Symptom:* not a crash — a torn window. Anything reaching
`c10::GetAllocator(kCUDA)` between the two stores gets the stock allocator;
anything reading the atomic gets ours. Bytes allocated in that window free
correctly into the stock allocator and are invisible to our map forever,
presenting later as an unattributed leak reported against the wrong subsystem.
*Mitigation:* the swap is at process start, before the first CUDA touch and
before any worker thread exists (§2.7). Assert
`c10::GetAllocator(kCUDA) == ours` and **log** it — that one assertion is the
only protection against a future torch bump routing an allocation through the
registry.

### 5.5 Capture and pools

**G26 — putting graph-pool allocations on a lane band.** The single most likely
way this design breaks LTX. See §1.8. *Symptom:* every `graph_->replay()` writes
the DiT's intermediates over the current stage's live tensors and reads garbage
back; **both jobs produce plausible-looking output.**

**G27 — freeing a graph pool at `endAllocateToPool` instead of `releasePool`.**
*Evidence:* `capture_end` runs `endAllocateToPool` at `libtorch_cuda.so 0xf86a55`
while `replay()` (`0xf871d0`) happens arbitrarily later and `reset()`/`releasePool`
(`0xf88c84`) may never happen at all in a long-lived process.
`~/libtorch/include/ATen/core/CachingHostAllocator.h:249-252` states the rule
explicitly: VAs stay alive *"for the duration of a graph's existence."*

**G28 — using `markCaptureBegin`/`End` as the routing bracket.** Verified
ordering (§1.8) puts allocations on both sides of the counter while routing is
active. *Mitigation:* route off the filter stack; the counter is only for
event/retirement gating.

**G29 — `markCapture*` are defaulted to empty and are therefore the easiest slots
in the whole vtable to forget.** `CUDACachingAllocator.h:161-162`. They are also
the ones that must freeze retirement.

**G30 — resetting a bump pointer on a SHARED graph mempool.**
`~/libtorch/include/ATen/cuda/CUDAGraph.h:118-126` — several graphs can share one
`MempoolId_t`. *Mitigation:* refcount via `createOrIncrefPool`/`getPoolUseCount`;
reset only at `use_count == 0` **and** no live region.

**G31 — a cuBLAS/cuBLASLt workspace created DURING a capture.** It lands in the
graph pool but the pointer is cached forever in the global `(handle, stream)` map;
after `releasePool` it is a dangling pointer the next `cublasSetWorkspace` hands
to the driver. torch's only defence is `clearCublasWorkspacesForStream` inside
`reset()` — which never runs if the graph is kept alive. **This is why the three
warmup forwards at `src/ltx_dit.cpp:1549-1554` are load-bearing.** Any change that
removes or reduces that warmup, or captures on a stream whose workspace does not
yet exist, reintroduces it. *Mitigation:* pre-place workspaces at carve for every
pooled stream too; refuse to serve a workspace-sized allocation into a graph pool
and log it loudly.

**G32 — `~CUDAGraph` frees a cuBLAS workspace belonging to a stream other work now
owns.** `CUDAGraph::reset()` calls
`clearCublasWorkspacesForStream(capture_stream_)` at `libtorch_cuda.so 0xf88c60`,
and `capture_stream_` came from `at::cuda::getStreamFromPool`
(`src/ltx_dit.cpp:1544`) and went back into the 32-deep round robin the moment
capture finished. *Mitigation:* workspace regions are refcounted or
stream-retired, never freed by identity of a pooled stream. **Never key anything
off "the capture stream"** — key off the capture id and the mempool id.

**G33 — `allocate()` throwing during capture poisons a pooled stream forever.**
`src/ltx_dit.cpp:1587-1590` catches and calls `graph_.reset()` → `~CUDAGraph` →
`reset()`, and **verified: `reset()` contains no `cudaStreamEndCapture`.** The
stream is left `cudaStreamCaptureStatusActive/Invalidated` and poisons every later
op that draws it from the pool. *Mitigation:* pre-reserve the capture pool at
`beginAllocateToPool`, before the first intra-capture `allocate()`.

**G34 — `markCaptureEnd` underflow.** Stock asserts `captures_underway_ > 0`
(`libc10_cuda.so 0x232df`). Keep the assert: a fire means a capture path failed
halfway, and continuing turns it into silent corruption downstream.

**G35 — the four "defaulted to `TORCH_CHECK(false)`" MemPool slots are
mandatory.** `src/tagger_cache.cpp:75` constructs an `at::cuda::MemPool` per
tagger-capable device **on first tag**. Verified: ctor calls slot 32
(`libtorch_cuda.so 0xfa5e2d`) and 33 (`0xfa5eff`), with 34 (`0xfa5ec3`) guarded by
a bool; dtor calls 33 (`0xfa5cf6`), 30 (`0xfa5d0f`), 7 (`0xfa5d24`), 31
(`0xfa5d59`). *Symptom:* a **first-tag hard failure on every card**, not a startup
failure — it passes a quiet smoke test and dies in production.

### 5.6 Correctness of the allocation itself

**G36 — `DataPtr` ctx MUST equal data.** See §1.2. The `ctx = Region*` shortcut
buys a pointer chase and costs a silent COW downgrade.

**G37 — `raw_delete` is not LIFO and gives you nothing.** 203 sites including
Thrust/CUB temp storage and cuDNN benchmark workspaces. *Mitigation:* address
resolver + free list, never pop-assert.

**G38 — `raw_alloc_with_stream` mixes device and stream sources.** Verified: it
takes the stream from the caller but the **device** from `GetDevice()`
(`libc10_cuda.so 0x4783b`). *Symptom:* a Region in the wrong Arena and a
retire-event comparison against the wrong lane — silent corruption under load and
nothing at all in testing. *Mitigation:* decide explicitly and document it. **Use
`CUDAStream::device_index()`** — trust the stream, because the work runs there.

**G39 — `raw_alloc` allocations have no owner and cannot get one.**
`ThrustAllocator::allocate` (`~/libtorch/include/ATen/cuda/ThrustAllocator.h:15`)
is called from inside template instantiations with no foxburrow frame.
*Mitigation:* §1.3's scoped rule + an explicit exemption class.

**G40 — `OwnerTag` inherited from a stale thread-local.** `set_owner` is
thread-local and the scopes are RAII, but allocations from asio pool threads and
detached prep threads arrive on threads that never entered a scope. *Symptom:* an
asio thread that once ran a stage tags a later tagger forward as
`sdxl_unet_gamma`; the map lies about who owns 1 GiB and the victim chooser evicts
the wrong tenant. *Mitigation:* `LifetimeScope`/`OwnerScope` **restore** the
previous value; every thread defaults to a distinct `Unattributed{thread_id}`;
assert the tag is empty at asio task boundaries.

**G41 — `raw_deleter` must return ONE constant.** `Allocator.h:204`. The stock
implementation violates the spirit by branching on `isEnabled()`
(`libc10_cuda.so 0x1e8d0`) — do not treat it as a model.

**G42 — `enable(false)` / `isEnabled()` are reachable and meaningful.** Stock's
`enable(false)` makes `allocate()` fall back to raw `cudaMalloc` with
`uncached_delete` (`libc10_cuda.so 0x12d20`), and stock's `raw_delete`
devirt-checks `isEnabled` first and tail-jumps to `uncached_delete` when disabled
(`0x363aa-0x363cd`). *Symptom:* returning `false` from `isEnabled` while still
owning the pointers sends frees down a `cudaFree` path on arena-interior addresses
— immediate corruption. *Mitigation:* hard-code `isEnabled() → true`; make
`enable(false)` **throw**.

**G43 — `stats.missing` is silently non-fatal, and a fixed layout upgrades garbage
to plausible.** See §1.4. *Mitigation:* zero on reset **and** make missing fatal
for weight slots.

**G44 — allocating from the file's shape/dtype instead of the module's.**
`src/anima_pipeline.cpp:307-317` sizes from `entry->shape` and, for buffers, takes
the **file's dtype**; `src/ltx_dit.cpp:497-498` does the same. *Symptom:* a
checkpoint one element off, or a buffer saved fp32 where the module wants bf16,
silently resizes that region; the forward may still run, and the bump cursor is
now off by the difference for **every remaining tensor in the slot**, so the
divergence is attributed to whatever tensor is examined last. *Mitigation:*
allocate from the module; promote `stats.shape_mismatches` to a throw. Two
deliberate exceptions: the packed NVFP4 weight (`U8 [out, in/2]`) and its block
scale are legitimately file-shaped because the module cannot declare them
(`src/ltx_dit.cpp:524-537`, and `include/foxburrow/no_init_layers.hpp:66-77`
explains why: libtorch's Variable infrastructure rejects a `set_data()` that
changes dtype to fp8) — derive their expected shapes from the module's logical
shape plus the quant format, and check them.

**G45 — host-side materialisation is parallel and unordered; device-side must not
be.** `src/sdxl_checkpoint_loader.cpp:196-208` partitions by
`materialise_threads()` = `min(hardware_concurrency, 8)` (an **INI key**) and
merges into an `unordered_map` (`src/weights.cpp:110`). This is currently harmless
because the device side is module-driven. *Symptom of getting it wrong:* wasted
investigation when shadow mode shows host key order differing between Glucose and
a smaller box; and a genuine hazard if a future "optimisation" fuses materialise
and upload into the worker loop, making device VAs a function of
`[caches] materialise_threads` across a heterogeneous fleet. *Mitigation:* write
the rule as a comment at `src/sdxl_checkpoint_loader.cpp:206` and
`include/foxburrow/module_load.hpp:24`; compare the ordered
`(name, dtype, sizes)` sequence in shadow mode, never the host key order.

### 5.7 Performance

**G46 — any `cudaFree` on a hot path reproduces a measured 100× cliff.**
`src/anima_pipeline.cpp:350-355` and `src/wan_pipeline.cpp:268-272`. *Symptom:* a
50 s stage takes 12 minutes, with no OOM, no exception and no log line — and with
the OOM ladder deleted there is nothing left that would even notice.
*Mitigation:* the carve is the only `cudaMalloc` and there is **no `cudaFree` at
all** after init. `emptyCache`/`releasePool`/`Slot::reset` are pure bookkeeping.
**Enforce it:** a process-wide counter of driver allocation calls, asserted equal
to `device_count` once init completes and surfaced on `/vram`.

**G47 — the arena cannot take the whole card.** See §1.6. *Symptom:* the first
GEMM on a **new** `(device, thread)` cuBLAS handle fails with
`CUBLAS_STATUS_ALLOC_FAILED` — hours after startup, the first time an asio pool
thread runs a tagger on GPU 7. It is a library error the OOM path would not have
caught anyway.

**G48 — NVENC allocates outside torch, at the END of a video job.** See §1.6.
*Symptom:* a 90 s H3 or LTX denoise completes, then
`NvEncOpenEncodeSessionEx` returns `NV_ENC_ERR_OUT_OF_MEMORY` at the encode stage
and the whole job is lost. `src/video_encoder.cpp` calls it out as *"exactly like
a VRAM problem and a great way to waste an afternoon."*

**G49 — `snapshot()` gets 50–500× more expensive.** See §2.4.

**G50 — the 8-LoRA path is the benchmark, not a bare checkpoint.**
`include/foxburrow/no_init_layers.hpp:265-300`: the fused branch allocates
`xa = at::mm(in2, A.T)`; the unfused branch allocates two matmul results plus an
optional dtype conversion. The SDXL UNet has **743** 2-D weights. So an 8-LoRA job
makes ~10,000–14,000 transient allocations per forward instead of ~1,790 —
~300,000–420,000 per 30-step job — and the extra allocations are **tiny** rank
tensors, so a size-class free list built for the 288 MiB mode does its worst work
exactly there. *Mitigation:* benchmark against 8 LoRAs; a bump band serves a 4 KiB
push at the same cost as a 288 MiB one.

**G51 — the GPU LoRA bake stages up to 2 GiB of f32 inside a `Weights` scope and
its only release valve is `emptyCache()`.** `src/lora.cpp:1181-1198,1222-1228`,
invoked from `src/sdxl_components.cpp:224-226`, budget from
`g.available_bytes()` at `:230-236`. Two failures at once: the staging lands in
the UNet slot and overflows it on the first baked generation (24.5% of UNet
registry entries carry a `#bake=` tag); and the `emptyCache()` flush the bake was
tuned around becomes a no-op. *Mitigation:* explicit `TransientScope`; replace the
budget with the lane band's headroom (the same number `cacheInfo` grants) and drop
the flush entirely.

**G52 — `parallel_stages × slot_bytes` can exceed capacity and the design does not
say what `SizeClass::count` is.** Two lanes on a 12 GiB card would want two UNet
slots: 2 × 4,898 = 9,796 MiB, which does not fit alongside the CLIPs inside an
11,465 MiB arena. **Decision:** `count` is 1 for weight classes; concurrency is
expressed in the **lane bands**, not in duplicate weight slots. Two lanes running
the same family share the one slot (which is correct — they share the module) and
two lanes running *different* families on one card require both families' classes
to co-fit, checked at layout time.

---

## 6. Acceptance criteria

Each step: the **exact** log line or measurement that proves it, and what failure
looks like.

### Step 0 — free deletions
- **Pass:** build green; `grep -rn "available_reuse\|reserve_activation\|PollGeneration\|MeasurementStore\|StagePeakMeter::predicted\b" src include` returns nothing; SDXL + Anima + LTX smoke on Glucose produce visually correct output (view the images — MD5 proves "same", not "correct").
- **Pass, inverted — these must still be PRESENT:** `grep -rn "scalar_type_size\|cost_formulas::" src include` returns its full pre-existing set (4 internal callers + 9 external call sites). `scalar_type_size` was wrongly listed for deletion in an earlier draft; it is a live leaf of the surviving formula layer (§4.A).
- **Fail:** any compile error means the grep-based dead-code claim was wrong; re-verify before proceeding.

### Step 1 — SizeClass table
- **Pass:** `fb-size-classes --card <uuid>` prints, for every `ClassKey`,
  `layout_hash` and `slot_bytes`, and asserts one hash per key across installed
  inventory. Expected:
  `sdxl/unet  layout=0x… slot=4897.1 MiB tensors=1680 members=53 hashes=1`
  and `ltx/dit  … members=2 hashes=2` (the two NVFP4 checkpoints differ in 112 keys).
- **Pass:** `slot_bytes` computed from the module walk equals the live
  `vram-registry: +` figure to within 0.1%, and is **smaller** than
  `sdxl_component_bytes_on_device` for `novaFurryXL_V120` by ~120.6 MiB.
- **Fail:** more than one `layout_hash` for `sdxl/unet` across the 53 checkpoints
  ⇒ the walk is not deterministic; do not proceed to step 5.

### Step 2 — DELETED
No acceptance criteria: the step does not exist (§1.15). Nothing is measured,
nothing is tabulated, and nothing downstream waits on it.

### Step 3 — shadow mode
- **Pass:** at every stage boundary, on every device, for every pool id:
  `fb-shadow dev=N pool={a,b} ours_alloc=<B> torch_alloc=<B> delta=0 ours_reserved=<B> torch_reserved=<B> delta=0`
  for ≥ 24 h of mixed production-shaped load, excluding pre-swap allocations and
  zero-size allocations.
- **Pass:** `c10::GetAllocator(kCUDA) == ours` logged once at startup.
- **Pass:** the instrumentation reports, per family:
  `alloc-order family=sdxl stage=denoise interior_frees=1780/1790 (99.4%) max_below_edge=63 MiB`
  — confirming or refuting §1.5 on real jobs. **If interior frees are < 50%, §1.5
  is wrong and the transient design must be revisited before step 4.**
- **Pass:** a deliberate **clean exit** (HTTP-driven, `server.run(); return 0;`)
  completes with no abort, no `c10::Error`, no corrupt core.
- **Fail:** any nonzero `delta` that is not explained by a named category.
  A permanent constant delta on tagger-capable cards means the per-pool split was
  not applied — fix the check, do not mute it.

### Step 4 — own transients
- **Pass:** `fb-carve dev=N base=0x… capacity=<MiB> free_post=<MiB> nvenc=<MiB> safety=<MiB> lanes=<n> band=<MiB> workspace=<MiB>` at startup for every enabled device, and **no** line for a disabled device.
- **Pass:** `fb-driver-allocs total=<device_count>` at end of init, and **unchanged for the process lifetime**. This is G46's enforcement.
- **Pass:** `fb-band dev=N lane=L stage=<s> peak=<MiB> residual_at_boundary=0` for every stage boundary — the corrected clean-edge criterion, **per stage, not per step** (SDXL's denoise carries `x`/`context_batch`/`sigmas` for all 30 steps by construction; `src/pipeline.cpp:898-899`, `src/sampler.cpp:466`).
- **Pass:** `cacheInfo` returns the identical value for the same
  `(family, stage_class)` on an idle and a fully loaded card. Log it:
  `fb-cacheinfo dev=N family=sdxl stage=vae_decode grant=268435456`.
- **Pass:** a conv-heavy job (SDXL VAE decode, Anima VAE decode, LTX TAE) runs to
  completion, and `nvidia-smi` shows no growth beyond the carve.
- **Pass:** first tag on every tagger-capable card succeeds — this exercises slots
  30/31/32/33/34 (G35).
- **Pass:** LTX with `[ltx] cuda_graph = true` captures, verifies and replays:
  `[ltx-dit] CUDA graph captured + verified (max|delta|=…)`.
- **Pass:** the fragmentation subsystem is gone **in this commit** (moved here
  from step 5 — G10 arms at the carve, not at the weight swap):
  `grep -rn "PoolTruth\|sample_fragmentation\|trapped_bytes\|AllocatorFragmented" src include scripts/audit` returns nothing.
  Note `scripts/audit` in that grep — three audit tests assert this event's
  *presence* and must be updated in the same commit (§4.H2).
- **Pass:** one full job cycle emits **zero** `AllocatorFragmented` events and
  schedules **zero** `hard_teardown`s on a healthy card.
- **Fail loudly:** `hard_teardown` scheduled at every job boundary ⇒ G10; the
  fragmentation subsystem outlived the carve. This is the failure mode that
  produces a destructive running system rather than a compile break.
- **Fail:** `no engine config found` from any conv ⇒ `cacheInfo` returned zero.
  `CUBLAS_STATUS_ALLOC_FAILED` ⇒ the carve took the handle scratch.
  `NV_ENC_ERR_OUT_OF_MEMORY` ⇒ the NVENC term is wrong or `SessionGate` is
  process-wide across cards (Q6).

### Step 5 — own weights
- **Pass, and this is the headline test:** load checkpoint A into slot S, log
  `fb-slot-layout dev=N slot=S key=sdxl/unet hash=<h> n=1680 first=time_embed.0.weight@+0x0 last=out.2.bias@+0x132119a00 bump=4897.101MiB`;
  evict; load checkpoint B; the **identical** line, byte for byte, for all 53
  installed SDXL checkpoints.
- **Pass:** `fb-slot-reset dev=N slot=S reclaimed=<n>/<n> bytes=<B> zeroed=<B>` —
  the per-byte verification of §1.9. Any `reclaimed < expected` is a Declined or a
  leaked holder and must be named.
- **Pass:** `fb-ring dev=N model=ltx/dit depth=17 entry_bytes=<B> allocations_per_forward=0`.
- **Pass:** tagger pinned-workspace reservation is made from the slot size, not a
  delta: `fb-aux-slot dev=N bytes=<B> source=size_class` (not `source=measured`).
- **Fail:** differing `first=`/`last=` offsets between two checkpoints of one
  `ClassKey` ⇒ the loader took a `keys()` path or hit a missing/shape-mismatched
  param.
- **Pass:** `grep -rn "setAllocatorSettings\|cuda_alloc_conf" src include` returns
  nothing **except** the deprecation shim that accepts-and-warns on the INI key
  (§4.B2). A clean zero here means the key was deleted outright and the next
  deployment with that key set will hard-fail at startup.

### Step 6 — scheduler queries
- **Pass:** one release of shadow rows,
  `fb-place-shadow gpu=N old_fits=<0|1> new_can_host=<0|1> old_evict_ms=<m> new_switch_ms=<m>`,
  with `old_fits == new_can_host` in ≥ 99.9% of decisions and every disagreement
  hand-explained.
- **Pass:** after cut-over, `placement DEFER` count drops to **zero** on a healthy
  fleet (baseline: 87,746 in one Maltose window).
- **Pass:** `SwitchCost::estimate` predicts a measured switch within 20%. Maltose
  validation set: CLIP-L 234.7 MiB / 56–77 ms, CLIP-G 1,325.0 / 228–278, UNet
  4,897.1 / 1,127–1,654, VAE 159.6 / 29–50. Sucrose: full SDXL cold set 6,732 MiB
  predicted 1,270 ms, measured 1,174 ms (**8%**).
- **Pass:** `pixel_limits` on the welcome frame is unchanged for every existing
  card (it is recomputed, not deleted).
- **Fail:** a card that `can_host` admits and that then throws mid-forward ⇒ the
  structural gate and the transient reserve disagree.

### Step 7 — deletions
- **Pass:** on a full production-shaped week on Glucose, all four counters at
  **zero**: `pool reclaim (bloat)`, `placement DEFER`, fragmentation lines, OOM
  lines. Baseline from one Maltose window: 58,197 / 87,746 / 84,453 / 47,679.
  This is a far better acceptance test than "the same tensor lands at the same
  VA" and, unlike it, needs no allocator introspection.
- **Pass:** `grep -rn "cudaMemGetInfo" src include | wc -l` goes from **89** to a
  documented, enumerated residual (the carve, the recovery probe's replacement,
  and `/vram`'s `total_vram_bytes`).
- **Pass:** tiling decisions are unchanged: `vae-tile-selector (decode): chose
  tile=96 (96x96 latent, 9 tiles) batch=2 peak=1286 MiB predicted decode=1838 ms`
  for a 2048² SDXL decode, **and the same line after step 7f**.
- **Fail:** any tile selector choosing `tile=32 tile_batch=1` or any
  `pick_rrdbnet_tile_size` returning 128 ⇒ §5.3, a blind consumer was missed.

### Step 8 — layout affinity
- **Pass:** on a 99%-SDXL host, layout changes per hour → **0** after warmup.
- **Pass:** on a mixed host, `fb-layout-change gpu=N from=<f> to=<g> switch_ms=<m> queue_depth=<...> dwell_ms=<m>` and no card changes layout more than once per dwell period.
- **Pass:** no family is starved: max queue age per family bounded.
- **Fail:** oscillation ⇒ the hysteresis is sized against the mean rather than the
  asymmetry (Sucrose: 1,242 ms one way, 4,629 the other).

---
## 7. Per-engine walkthroughs

Each is a real card, a real configuration and a production-modal geometry, walked
stage by stage. Every finding is either folded into §1–§6 above or listed in §8.

---

### 7.1 SDXL txt2img — Maltose cuda:6 (RTX 4070 SUPER, 12 GiB)

**Card.** `card_total` (cudaMemGetInfo) 11,773 MiB; `free_post` 11,465;
context+foreign 307; current `budget_bytes` 11,517 (**52 MiB larger than
`free_post`** — G-note in §1.6). `parallel_stages` not set ⇒ **1**
(`include/foxburrow/config.hpp:828`). `cudnn_workspace_mib = 256`,
`vae_tile_batch = 2`, `[vae] sdxl = sdxl-vae-fp16-fix` at bf16,
`inference_dtype = kHalf`.

**Geometry.** Prod DB, TXT2IMG, 14 d: 640×768@20 ×90,864; **1024×1024@20
×82,017**; 1024×1024@30 ×44,455. Sampler 7 d: **euler_a 139,910/179,871 = 78%**.
`hires_enabled` 50,672/179,871 = **28%**. LoRA-bearing prompts 20.6%; 24.5% of
UNet registry entries carry a `#bake=` tag.

**Measured device bytes (all 53 checkpoints).** UNet 1,680 tensors / 4,897.0 MiB,
identical in 53/53. CLIP-G 1,325.0. CLIP-L 234.7. Standalone VAE 250 tensors /
159.6. Working set **6,616.3 MiB**.

**Arena, laid out for SDXL.** capacity 11,465; slots
S0 UNet 4,898 / S1 CLIP-G 1,326 / S2 CLIP-L 236 / S3 VAE 160 / W workspace 320;
`weight_high` = **6,940**, transient = **4,525**.

```
  MiB      VA                    ┌──────────────────────────────────────────┐
     0  A+0x000000000  ────────► │ S0  sdxl/unet   cap 4898  bump 4897.101  │ weights
                                 │   input_blocks.0.0.weight  @ A+0x000DEAC00│  grow UP
                                 │   middle_block.1.tb.9.ff.proj @ A+0x08E2A5800
                                 │   output_blocks.1.1.tb.4.to_k @ A+0x0DB835200
                                 │   out.2.weight             @ A+0x132114200│
                                 │   ── identical in 53/53 checkpoints ──   │
  4898  A+0x132200000  ────────► ├──────────────────────────────────────────┤
                                 │ S1 sdxl/clip_g  1326 / live 1325.0  (390)│
  6224  A+0x185000000  ────────► ├──────────────────────────────────────────┤
                                 │ S2 sdxl/clip_l   236 / live  234.7  (196)│
  6460  A+0x193C00000  ────────► ├──────────────────────────────────────────┤
                                 │ S3 sdxl/vae      160 / live  159.6  (250)│
                                 │   SHARED by every checkpoint — never reset│
  6620  A+0x19DC00000  ────────► ├──────────────────────────────────────────┤
                                 │ W  WORKSPACE BAND  320                    │
                                 │   cuDNN grant 256 (= what cacheInfo says) │
                                 │   + cuBLAS/cuBLASLt (handle,stream)       │
                                 │   pre-placed at carve. NOT on the band.   │
  6940  A+0x1B1C00000  ────────► ├══════════════════════════════════════════┤
                                 │       LANE BAND 0   4525 MiB              │
                                 │       (1 lane ⇒ the whole middle)         │
                                 │   ▼ grows down, bump + free list          │
 11465  A+0x2CC900000  ────────► └──────────────────────────────────────────┘
```

**Trace, job B = `yiffymix_v52XL`, 1024², 20 steps, euler_a, no LoRA.**

| T | stage | arena action | measured |
|---|---|---|---|
| T0 | at rest | S0–S3 hold `iffymixXL_V60`'s trio + the shared VAE | live 6,940 (constant) |
| T1 | `sdxl_load` | CPU prep lane, `expected_vram_cost = 0` | zero allocator traffic |
| T2 | place `sdxl_text_encode` | `would_need` = table lookup: S1, S2 exist, reserve 118 MiB, headroom 4,525 ⇒ deficit **0** | today: `available_bytes()` = 4,035 reconstructed from 4 sources |
| T3 | reset S2, S1 | 2 verified reclaims (196 + 390 regions), `bump=0`, memset. **No `cudaFree`, no `emptyCache`, no sync.** | today: the 1,079 ms gap at 19:11:56.832→57.911 |
| T4/T5 | load CLIP-L, CLIP-G | 196 + 390 bump allocations | 56–77 ms / 228–278 ms |
| T6 | encode forward | band descends 118 MiB; cuBLAS workspaces served from **W**, not the band | — |
| T7 | boundary | band → 0. Outputs are `.detach().cpu()` (`src/pipeline.cpp:2871-2876`) | **clean edge holds** |
| T8 | place `denoise` | S0 exists, reserve 1,280 (today's seed; true peak ~190 — see below), headroom 4,525 ⇒ 0 | today: `deficit 3863.7 MiB` → evict **three** components |
| T9/T10 | reset+load S0 | 1,680 bump allocations ending exactly at `A+0x132119C00` = 4,897.101 MiB, slack 0.9 | 1,127–1,654 ms |
| T11 | prelude | `x`, `context_batch`, `added_cond`, `sigmas`, euler_a's `x_init.clone()` ≈ **2 MiB, held for all 20 steps** | this is why the clean edge is **per stage, not per step** |
| T12–13 | 20 steps | **1,790 allocations / step**, 190 MiB live peak, 9 skips held ≈102 MiB (3× 20.97 at 320ch/128²/B=2). ~35,800 alloc/free pairs | zero `cudaMalloc`/`cudaFree`/`emptyCache` |
| T15–16 | VAE decode | S3 **not reset** — same content key. Selector picks T=0 whole-frame, ~1,054 MiB | today: `+ vae:standalone 161.3` then `- vae:standalone` 1–2 s later, **nearly every job** |
| T18 | next job | 3 slot resets (S0, S1, S2), 2,266 bump refills, S3 and W untouched, occupancy a constant 6,940 | today: peak 8,283.6 |

**Findings folded in:**

1. §2.2's identical-layout claim is **proven** for SDXL and is the reason the
   invariant is stated in §1.4 as a `named_parameters()` walk, not a file walk.
2. **euler_a and the U-Net skips break perfect LIFO on the modal job.** `x` is
   rebound twice per step (`src/sampler.cpp:477,480`) and every skip is freed
   mid-stack by `torch::cat({h, skip})` (`src/unet.cpp:720-732`) — 78% of
   production. Folded into §1.5.
3. **Nothing has ever measured this stage.** Every reservation is exactly
   `1280 B/px × pixels`. → §8 **Q1**.
4. **The tile selector goes blind on the modal path** — folded into §5.3.
5. **Baked-LoRA tenancy is ambiguous in the original §4 pseudocode.** 24.5% of
   entries carry `#bake=`. If `slot_tenant()` compares a checkpoint stem, a LoRA
   request against a resident clean UNet reports a false hit and denoises with
   **unmodified weights** — a silent wrong-output bug. Folded into §1.4:
   `Slot::tenant` is a `ContentKey`/`ComponentPayloadHash`, never a label.
6. `budget_bytes` is 52 MiB larger than `free_post` — folded into §1.6.
7. **`SizeClass` sized from `sdxl_component_bytes_on_device` over-counts the #2
   production model by 120.6 MiB** — folded into §1.4.
8. Today's residency numbers for one checkpoint span 4,959.6–4,965.2 MiB across
   loads, because `src/sdxl_components.cpp` uses
   `max(delta_bytes, module_bytes)`. The bump arena makes it a hard 4,897.101.

---

### 7.2 SDXL + hires — the transient overflow, on the same card

**DAG** (`src/stage_decomposers.cpp:1108-1170`): `load → text_encode →
denoise(base) → vae_decode(base) → esrgan → vae_encode(hires) → denoise(hires) →
vae_decode(hires) → finalize`. Confirmed **pixel**, not latent: the bot forces
`hires_upscaler = "RealESRGAN_x2plus"` (`~/dev/bot/.../FoxBurrowWorker.cs:3505-3507`)
and prod shows `hires_upscaler` NULL for all 517,821 hires rows in 60 days.

**Modal shape:** 1024² → 2048², n = 78,750 in 30 days, steps 30, hires_steps 15,
`hires_denoising_strength` 0.33.

Measured per-stage, free-list high end vs LIFO extent:

| stage | allocs | live peak | LIFO extent | edge retreats |
|---|---|---|---|---|
| denoise base (128² latent) | 1,790 | **190 MiB** | 15,610 MiB | **0** |
| vae_decode base (T=96, tb=2, 4 tiles) | 260 | 1,747 | 14,850 | 12 |
| esrgan 1024→2048 (untiled 1044²) | 1,011 | 1,618 | **24,110** | 0 |
| vae_encode hires (T=64 hardcoded, tb=2) | 1,291 | 540 | 3,810 | 76 |
| **denoise hires (256² latent)** | 1,790 | **760 MiB** | **62,320 MiB** | **0** |
| vae_decode hires (T=96, tb=2, 9 tiles) | 636 | **1,795** | 14,900 | 28 |

The decode figures are calibrated: the live log says
`vae-tile-selector (decode): chose tile=96 (96x96 latent, 9 tiles) batch=2
peak=1286 MiB predicted decode=1838 ms`, and `pick_rrdbnet_tile_size`'s own model
says 1,668 MiB for the ESRGAN stage against a traced 1,618.

**This is the evidence for §1.5.** One hires UNet step, drawn to scale (1 char ≈
128.7 MiB) against the 4,525 MiB band:

```
(A) free-list:   [S0 unet][S1][S2][S3][W]|  free 3765 MiB          |760MiB|
(B) LIFO bump:   [############ 62,320 MiB — 5.4× THE ENTIRE CARD ############]
                 transient_low would have to reach −50,740 MiB.
                 It crosses weight_high at allocation #~140 — inside
                 input_block 4's FIRST SpatialTransformer, 3% into step 1 of 15.
```

**The overflow.** Today's reservation for `denoise_hires` at the measured mean
hires area (3.10 Mpx) is **7,680 MiB** (`hold=7936 MiB [act=7680+cudnn=256]`,
2,020 occurrences on cuda:6, 2,331 on cuda:2) against a 4,525 MiB band. That
works today **only** because the ledger evicts CLIP-G + CLIP-L + VAE — the exact
eviction this plan deletes.

Resolved in §1.10 as `Demand::exclusive_transient`: the scheduler grants the whole
middle plus resets non-pinned slots, atomically, at placement. With S1+S2+S3
reset the band is 4,525 + 1,722 = 6,247 MiB — and the **true live set is
760 MiB**. The 7,680 MiB was never a peak; it was `1280 B/px × pixels`, a gate
nothing ever measured against (§3, step 2). Under demand-driven servicing there
is no gate at all: the stage asks for what it actually needs, allocation by
allocation, and 760 MiB fits the band with room to spare without any exclusive
grant. **This is the single largest capacity win in the plan, and it is gated on
nothing** — an earlier draft made it contingent on Q1 producing a measurement,
which is exactly the dependency §1.15 removes.

Tiling is the fallback and it must be **chosen at placement**: a LIFO band would
force T=64/tb=1 (3.36 GiB extent / 450 MiB live) over the selector's T=96/tb=2,
costing 2,192 ms vs 1,838 by the selector's own model.

**Findings folded in:** §1.5 (the whole section), §1.10 (exclusive grants), §5.3
(both blind tile selectors), §1.15 (why the 7,680 MiB gate has no successor), Q2.

---

### 7.3 Anima (Cosmos-Predict2-2B) — FBCache, and fp8 inside a bump slot

**Config** (`foxburrow.ini:212-222`): `sage=true, fp8=true, cfg_interval=true,
fbcache=true, thr=0.15, warmup=4, max_consec_skips=2, taylor_order=1`. Walked
against the production fleet (Anima is denied on both Glucose cards today):
4070 SUPER, 1024×1024, 30 steps, er_sde, cfg 5.0.

**Measured component bytes** (headers in `models/anima`): DiT
`model.diffusion_model.*` = **685 tensors / 3,988.4 MiB** bf16, identical count
and total in all 5 installed checkpoints. Qwen3-0.6B text encoder = 310 tensors /
1,136.9 MiB, **shared** across every anima checkpoint. Qwen-Image VAE = 194
tensors / 242.0 MiB on disk, loaded **fp32** (`src/anima_pipeline.cpp:715-717`:
*"The Wan2.1 VAE is ALWAYS fp32"*) = **484 MiB** resident, also shared.

#### 7.3.1 The fp8 hole — a bump slot holding dead weights beside live ones

`quantize_fp8` (`src/cosmos_dit.cpp:592-611` → `quantize_to_fp8`,
`include/foxburrow/no_init_layers.hpp:465-500`) runs **after** the full bf16 load,
per card per arch. For each of **224** Linears it releases the bf16 storage via
`weight.set_data(torch::empty({0}))` and appends `weight_fp8` + `weight_scale`.
Measured exactly from `novaFurryAM_v30`'s header: **3,136.0 MiB bf16 released,
1,568.0 MiB fp8 + 224 fp32 scalars appended.**

```
  +0      block0.self_attn.q_proj.weight    8.0 MiB  bf16  [DEAD]
  +8      block0.self_attn.k_proj.weight    8.0 MiB  bf16  [DEAD]
  +16     block0.self_attn.v_proj.weight    8.0 MiB  bf16  [DEAD]
  +24     block0.self_attn.output_proj      8.0 MiB  bf16  [DEAD]
  +32     block0.self_attn.q_norm/k_norm    512  B   bf16   LIVE   ← live beside dead
  +32     block0.cross_attn.q_proj.weight   8.0 MiB  bf16  [DEAD]
  +40     block0.cross_attn.k_proj.weight   4.0 MiB  bf16   LIVE
  +44     block0.cross_attn.v_proj.weight   4.0 MiB  bf16   LIVE
  +48     block0.cross_attn.output_proj     8.0 MiB  bf16  [DEAD]
  +56     block0.mlp.layer1.weight         32.0 MiB  bf16  [DEAD]
  +88     block0.mlp.layer2.weight         32.0 MiB  bf16  [DEAD]
  +120    block0.adaln_modulation_* ×3     12.0 MiB  bf16   LIVE
  ...     ×28 blocks = 3,696 MiB (3,136 DEAD / 560 LIVE), 112:20 MiB per block ...
  +3988  ── bump cursor after load_resident ──
  +3988   224× weight_fp8               1,568.0 MiB  e4m3   LIVE
  +5556  ── final bump cursor: 5,556 held, 2,420 live, 3,136 DEAD-IN-PLACE ──
```

§2.3 of the first draft says *"no segment ever holds a live weight beside a dead
scratch buffer."* Here a **weight slot** holds 3,136 MiB of dead **weights**
interleaved at 4–32 MiB granularity with 560 MiB of live ones — and it is the
engine, not the allocator, that put them there. A bump pointer cannot recover any
of it.

Sizing S0 at 3,988 (the load) overflows at +5,556. Sizing at 2,420 (the resting
state) overflows at +3,988 during the load. Sizing at 5,632 works and wastes
3,136 MiB — **9.7% of a 32 GiB arena** — on every anima-laid-out card.

**Decision (folded into §1.4 + step 5):** quantise **per tensor during the load
walk**, so only the fp8 form is ever bump-allocated and the slot is 2,420 MiB.
The transients of the quantise (~272 MiB peak for `mlp.layer1`) go to the lane
band via `fb::alloc_as(Lifetime::Transient, …)`. If the per-tensor rewrite is
deferred, the slot is sized at 5,632 and the waste is documented, not hidden.

**And it forks the SizeClass three ways in one fleet.** `finish` is skipped when
`!fp8::has_fp8_tensorcores(dev)` and skipped entirely for LoRA-baked DiTs
(`src/anima_pipeline.cpp:657-668`). The prod anima fleet contains a **3090Ti
(sm_86, no fp8)** alongside 5070/5080/5090 (sm_120) and 4070S/4070Ti (sm_89). So
`Family::Anima` has three live layouts: clean+fp8 (5,556 held / 2,420 live),
clean bf16 (3,988 / 3,988), LoRA-baked bf16 (3,988 / 3,988). **This is the
concrete proof that `ClassKey` must carry `GpuClass` and a payload hash** (§1.4).

#### 7.3.2 FBCache — the deterministic non-LIFO free

`FBCache` is a **stack local** of `run_dit_sampler` (`src/anima_pipeline.cpp:1414`)
under an `FBCacheScope` (`:1526`), and `stage_dit_sample_hires` builds a second,
independent one. So it does **not** cross a stage boundary — §2.3's clean-edge
claim survives. What fails is *perfect LIFO*.

`FBCacheBranch::push_computed` (`include/foxburrow/fbcache.hpp:35-41`) shifts a
3-deep history. `warmup_steps = 4` forces steps 0–3 to be full computes, so **the
first out-of-order free lands at step 3 of 30 on the cond branch of every anima
generation ever run.** The uncond branch repeats it at its own step 8 once
`cfg_interval` opens. Separately, `decide_skip` (`src/fbcache.cpp:30`) replaces
`prev_first_residual` on **every** forward.

```
step 3:  push_computed(r3):  hist[2]=hist[1]; hist[1]=hist[0]; hist[0]=r3
         → r0's last reference drops. r0 is FREED.

  band, at the instant of the free (grows down):
   | pre-loop retained ~8 MiB (x, ctx_pos, ctx_neg, sigmas, rope)   |
   |  prev_first (step 2)  16.0  LIVE                               |
   |  r0 (step 0)          16.0  ←── FREED HERE   *** HOLE ***      |
   |  r1 (step 1)          16.0  LIVE  (now hist[2])                |
   |  r2 (step 2)          16.0  LIVE  (now hist[1])                |
   |  r3 (step 3)          16.0  LIVE  (now hist[0])                |
   | live forward: tokens 16, first_residual 16, block temps …      |

  A pop-assert LIFO stack ABORTS here. There is no configuration in which
  this does not fire.
```

**The retained set is exactly 128 bytes per output pixel, resolution-independent:**
`8 · L · D · elem / (W·H)` with `L = (W/16)(H/16)`, `D = 2048`, `elem = 2` ⇒
`8·2048·2/256 = 128 B/px`. Verified: 60.00 MiB (640×768), **128.00 (1024²)**,
288.00 (1536²), 450.00 (1920²). Against the measured 264–348 B/px at
`src/anima_pipeline.cpp:1352`, **the retained cache is 37–48% of Anima's entire
DiT activation budget**, and `hist_r[2]` alone is 32 B/px (12%) and is
**write-only** at the shipped `taylor_order = 1`. After `cfg_interval` closes at
`frac > 0.75`, branch 1's four tensors (64 MiB at 1024², 225 at 1920²) are read by
nothing for the last 27% of the run but are never freed.

**Folded in:** §1.5's `retained_reserve` sub-band, sized by the closed form; §2's
step-2 measurement uses this formula rather than a meter. It is not one special
case — `er_sde` keeps `old_denoised`/`old_denoised_d` and rotates them every step
(`src/sampler.cpp:558,590`), regional prompting holds `region_embeds` across every
forward, and H3 already budgets `fbcache_hist = 4·S·H·E` explicitly
(`src/minimax_h3_dit.cpp:555-561`).

#### 7.3.3 The arena, steady state

```
MiB   +0                    +5632        +6784   +7296                    +11776
      |=====================|============|=======|.........................|
      | S0 anima_dit  5632  | S1 qwen3   |S2 vae | lane band 4480          |
      | (or 2420 if per-    |    1152    |  512  |                         |
      |  tensor quantised)  |            |       |                         |
      |=====================|============|=======|.........................|
                                                  ^ retained ring 128 MiB
                                                    at the deep end
                                                  ^ LIFO working set 143-231
```

**The win, measured.** Qwen3-0.6B and the Qwen-Image VAE are byte-identical across
all five installed anima checkpoints, yet 7 days of `queue_stages` on one 4070S
shows **336 `LOAD_TEXT_ENCODER` and 263 `LOAD_VAE` against 388 `DIT_SAMPLE`** —
87% and 68% of jobs cold-reloading a payload that never changed, at 597 ms and
313 ms. The entire 40-line comment block at
`src/anima_pipeline.cpp:1291-1339`, the `unload_qwen(); unload_vae();` holder
drop, and the 184 EVICT rows exist to negotiate a shortage that fixed slots
remove outright.

**Hires (1536²→1920², 1,422 prod jobs/month).** `stage_esrgan_upscale`
(`src/anima_pipeline.cpp:1572-1595`) loads a RealESRGAN RRDBNet onto the
anima-laid-out card **mid-job** and sizes its tile budget as
`(available_bytes + evictable) × 0.90` behind `reserve_aux`. So one job needs
anima DiT + anima VAE + anima Qwen3 **and** an ESRGAN slot simultaneously.
Folded into §4 group E: **AUX gets a permanent `SizeClass`.** The job runs
`dit_sample` at 1536² (ring 288, LIFO 322–520) and `dit_sample_hires` at 1920²
(ring 450, LIFO 503–812). An earlier draft used exactly this spread to argue that
`transient_reserve` had to be keyed per-`(ClassKey, StageClass, Geometry)`. It
does not need keying at all: the two stages simply ask for different amounts when
they run, and the band serves whichever is asking (§1.15). The geometry spread is
an argument *against* a reserve table, not for a finer-grained one.

**Also:** Anima captures **no** CUDA graphs, so slots 26–30 and the graph-pool
question do not arise here. It does have a hard host sync per forward
(`decide_skip` calls `.item<float>()`, `src/fbcache.cpp:25`), which is neutral for
the allocator but gives the retained ring an unambiguous single-stream retire
point.

---
### 7.4 MiniMax-H3 fl2va — Glucose cuda:1 (RTX 5090, 32,607 MiB)

**DAG** (`src/stage_decomposers.cpp:3338-3381`), six stages, one lane
(`parallel_stages = 1`), so they serialise:

```
h3_text_encode  ─┐
h3_image_encode ─┴→ h3_dit_sample ─┬→ h3_vae_decode   ─┐
                                   └→ h3_audio_decode ─┴→ h3_encode_video
```

Every stage names its **own** component as `ModelRef` and its own `keep_set()`, so
the ledger evicts **between** stages by design.

**Measured component bytes** (headers on Glucose; the 5090 is sm_120 with
`has_nvfp4_tensorcores()` true, so NVFP4 stays packed and nothing dequantises):

| component | bytes | tensors |
|---|---|---|
| Qwen3-VL-32B text encoder (nvfp4) | **14,956 MiB** | 1,954 |
| DiT (fl2va pruned nvfp4) | **11,948 MiB** | 1,132 (`blocks.*` 10,420 over 50 layers = 208.4/block; token_refiner 1,475; remainder 53) |
| video VAE (fp16) | **4,967 MiB** | 562 |
| audio VAE (fp32) | **577 MiB** | 917 |
| **sum** | **32,448 MiB** | vs budget **32,351** |

**The four components are 97 MiB over the card with zero activation.** No arena,
no slot table and no fragmentation fix changes that. This is the honest headline
for H3.

**Geometry** (prod: `images` media_type=VIDEO 768×768 ×5,021;
`video_user_settings` 5 s ×212 — the modal request). `geometry_for(768×768, 121f)`:
frames snap to **124**, `lat_t = 37`, `lat_h = lat_w = 48`, patched 24×24,
`video_tokens = 21,312`, `audio_t = 207`, `act_rows = 23,774`. 20 steps.

`MinimaxH3Config::activation_bytes(23774, 2, sage=false)`
(`src/minimax_h3_dit.cpp:506-562`) — checkpoint-derived, term by term:

```
  state      = 3·S·H·E                 =   731.3 MiB
  attn_arm   = 8·S·I·E + S·H·E         = 2,843.8
  attn_ws    = S·I·E/2  (dense)        =   162.5
  mlp_arm    = 2·S·F·E + S·H·E         = 1,543.8
  block_peak = state + max(arms)       = 3,737.6
  fbcache_hist = 4·S·H·E               =   975.0
  fixed                                =   256.0
  TOTAL                                = 4,969 MiB
```

**Layout B — the only shape that carves.** `SlotGroup{rotating}` holds ONE of
{encoder, DiT} at `max(14,956, 11,948)`:

```
  +0      S0 "H3-Big"  cap 15,000   ← Qwen3-VL 14,956  XOR  DiT 11,948
  14,960  S1 "H3-VideoVAE"  4,970
  19,930  S2 "H3-AudioVAE"    580
  20,510  ──────────────────────────────── weight_high
          JobBand + lane band  11,031 MiB
  31,541  ──────────────────────────────── arena end
  outside: 400 ctx/handle scratch, 256 safety, 410 NVENC (1 session)
```

**Trace, modal job:**

| T | event | new design | today |
|---|---|---|---|
| T1 | `h3_text_encode` needs Qwen3-VL | `slot_tenant(S0)` = "H3-DiT" ⇒ reclaim + reset + load 14,956 MiB (~3.4 s at the measured 4.4 GB/s; the source records **3,793 ms** for exactly this load, *"EVERY generation"*, `src/minimax_h3_pipeline.cpp:792`) | `unload_dit()` + `unload_vvae()` + `h3_ensure_vram(16000)` trips **both** gates → `reclaim_pool_if_tight` + `evict_for` clears everything + stream sync + reclaim again |
| T2 | encode | 1,954 `recordStream` calls in one burst; states `[1,L,5120]` bf16 ≈20 MiB → **JobBand**, `pins=1` | same encode, 0.64 s |
| T3 | `h3_image_encode` needs video VAE | `slot_tenant(S1)` already matches ⇒ **no reload** | T1's `unload_vvae()` dropped it ⇒ cold 4,967 MiB, ~510 ms |
| **T4** | **the pivot** | reclaim S0 (verified: exactly 1,954 frees return), reset, bump-load 1,132 DiT tensors incl. **200 zero-size sentinels** | `unload_text()` + `emptyCache()` + a `cudaMemGetInfo` "PROVE IT CAME BACK" probe + `release_vvae()` + `release_avae()` + `h3_ensure_vram(15,548)` → **eight operations, one of which walks every device** |
| T4b | **critical** | the text states published at T2 **must survive `reset(S0)`** — they were produced by the encoder's forward, on the encoder's thread, inside the slot being torn down | — |
| T5 | fit test | **deleted** — `stream_blocks` becomes a static `SizeClass` property | `fit_need = 11,948 + 4,969 = 16,917` vs `available_bytes()` |
| T6 | 20 steps × 50 blocks | band peak **5,050 MiB** of 11,031: block_peak 3,738 (pushed/popped 50×/step) + FBCache 975 live all loop + fixed 256 + refined text/rope/sampler ~80 + `h3_probe`'s fp32 copies ~31/step | ~50 s |
| T7 | `h3_vae_decode` | S1 matches ⇒ **no-op** | `load_vvae()` takes the `if (!vvae_)` branch and calls **`unload_text(); unload_dit();` unconditionally** — dropping the 11,948 MiB DiT on a card with ~19 GiB free that needs 4,967. One line later `h3_ensure_vram(4967)` correctly concludes nothing needed evicting (`freed = 0`) |
| T8 | decode | 8 temporal chunks × 9 spatial tiles = **72 `decode_chunk` calls**. The conv3d ladder is the **only cuDNN in the whole H3 job** ⇒ the sole `cacheInfo` consumer. `dec` accumulator `[1,3,124,768,768]` 439 MiB fp16 → 878 fp32 → a 5-op out-of-place chain at 838 MiB each → **838 MiB clip into the JobBand** | peak ~2,355 MiB transient |
| T9 | `h3_audio_decode` | S2 matches (577 MiB) ⇒ no-op. **The 838 MiB clip is still live in the JobBand throughout this stage** — the transient band cannot pop to a clean edge here and never could | `avae_` null but the store is a HIT, ~49 ms |
| T10 | `h3_encode_video` | `keep_set()` empty **by design**; NVENC allocates via `cuMemAllocPitch` **outside the arena** — which is why 410 MiB came off the top at carve, before any job ran | today it still calls `reserve_stage_run(1247)` purely to stop the ledger handing that memory away |

**Per-job weight traffic:** new **26,904 MiB** (encoder + DiT) vs today **31,871**
(the video VAE is dropped at T1 and reloaded at T3). Saving **4,967 MiB/job ≈ 1.1 s,
15.6%**. On a **re-roll** — the case the host embedding cache exists to serve,
where `stage_text_encode` returns before `load_text()` and S0 is never touched —
today's T7 `unload_dit()` costs a gratuitous 11,948 MiB reload (**2.7 s**) that
slot tenancy removes entirely.

**Findings:**

1. **§1.7's `SlotGroup{rotating}` exists because of this engine.** The design
   must be honest that a rotating slot is a bump pointer with a name; §2.2's
   identical-layout payoff accrues to **nothing** here, because S0's consecutive
   tenants are two unrelated architectures.
2. **3,052 MiB — 9.7% of the arena — is stranded inside the union slot whenever
   the DiT is tenant**, i.e. during the 50-second stage that is 90% of the job.
3. **T4b is the concrete case for §1.3's lifetime-not-inherited rule.**
   `src/minimax_h3_pipeline.cpp:1100-1104` already documents the failure mode:
   *"the DiT happily samples its unconditional prior from garbage context and
   returns a clean, coherent video of the wrong thing."*
4. **Three live demand numbers for one stage, spanning 2,502 MiB (16%):** 15,548
   (pipeline reservation), 18,050 (`H3DitSampleStage::expected_vram_cost`), 16,917
   (the BuildFn fit test). `MinimaxH3Config::activation_bytes` says 4,969.
   **Delete all three gates.** An earlier draft promoted `activation_bytes` into
   a step-2 reserve table; step 2 is deleted (§1.15) and no gate replaces them —
   the stage asks for what it needs and the band serves it. `activation_bytes`
   survives as *engine* code, where H3 uses it to size its own buffers, and its
   comment records that it replaced *both* the per-token calibration *and* the
   StagePeakMeter EWMA after both failed at 41,472 tokens. That history is why it
   stays: it is an accurate self-description, not a forecast anyone gates on.
5. **`cacheInfo` is easy here and that is worth stating** — the tile size is a
   fixed config value, not a function of free VRAM, so the per-call conv3d working
   set is a constant and the grant is trivially honourable. `cudnn_workspace_mib =
   256` is already the number; it only changes home. H3 is the proof the
   discipline is achievable.
6. **`release_vvae()`/`release_avae()` (`src/minimax_h3_pipeline.cpp:700-718`)
   exist ONLY because the eviction ladder can decline** — the file records
   *"DECLINED eviction because a live holder still references them"*, 5,214 MiB
   pinned through a sample, a 10-second clip in an OOM-retry loop. Under §1.9 the
   whole decline path goes away — but if the ladder is deleted and these releases
   are left in, the VAEs get dropped and cold-reloaded (~510 ms / ~49 ms) every
   job for nothing. **Remove them in the same change.** Same shape at
   `src/anima_pipeline.cpp:1305-1314`.
7. **The real fix is a streaming ring the first draft could not express** (§1.13).
   Stream the DiT's 50 blocks (10,420 MiB, 208.4 MiB each) through a 17-entry ring
   and the resident DiT drops to 5,089 MiB. Then
   14,960 + 1,536 + 3,553 + 4,970 + 580 = **25,599 MiB** — **all four components
   co-resident**, zero alternation, zero per-job weight reload, 5,942 MiB left for
   a 4,969 MiB transient. The transfer hides behind compute exactly as
   `src/minimax_h3_pipeline.cpp:789-794` measured (240 MiB/block ≈ 55 ms transfer
   vs ~95 ms compute). **This is the single largest available win for H3 and it is
   §8 Q3.**
8. **NVENC's carve reserve is unbounded per card** — `SessionGate` is
   process-wide with `limit_ = 6`, so a worst case is ~2.4 GiB on one card. §8 Q6.

---

### 7.5 LTX-2.3 image-to-video — Glucose cuda:1 (RTX 5090), with `cuda_graph = true`

**DAG** (`src/stage_decomposers.cpp:2907-2967`), i2v because video is always i2v:

```
ltx_text_encode  ─┐
                  ├→ ltx_connect → ltx_dit_sample → ltx_vae_decode → ltx_encode_video
ltx_image_encode ─┘
```

No upsample stage: `geometry_for` sets `blh=lh, blw=lw`
(`src/ltx_pipeline.cpp:547-563`) — single-stage distilled blueprint.

**Card.** `parallel_stages = 1`, `max_parallel = ltx:1`, `[ltx] sage = true`,
`ltx_tiled_decode` **not set** ⇒ `false`
(`include/foxburrow/config.hpp:243`; `src/ltx_pipeline.cpp:498-504`:
*"Default FALSE: prefer eviction over a softer clip"*). `[ltx] cuda_graph` is not
in the INI ⇒ `false` (`config.hpp:574`) — **this walk forces it true**, which is
legal because `ltx_graph_try_capture_` additionally requires
`!cfg_.stream_blocks`, satisfied on a 32 GiB card.
`[cache-2] size_gib = 48, types = ltx, wan` — LTX reloads come from **host RAM**,
not disk.

**Measured device residency** (from this box's `foxburrowd.log`
`component-model: loaded …`): `ltx_gemma` 8,845.4 MiB (Gemma3-12B-NVFP4 + the
2.153 GiB projection); `ltx_connector` 3,075.7; `ltx_audio_connector` 769.8;
`ltx_dit` RESIDENT **10,826.3** (log: *"blocks 9.8 GiB … vs need 12.8 GiB"*),
STREAMING 815.3; `ltx_tae` 1,384.9. **Union 24,902 MiB — never co-resident.**

**Geometry** (prod: 768×768 ×5,021; 5 s ×208). frames `5×25 = 125` → `8N−7` =
**121**, `lt = 16`, `lh = lw = 24` (`kSpatialScale = 32`), tokens = **9,216**.
Distilled ⇒ cfg 1.0 ⇒ batch 1, **8 steps**. `job_act_bytes =
max(9216×200KiB + 64MiB, kLtxDitResidentActReserve) = max(1,864, 3,072) = 3,072`.
Untiled VAE decode = `121×768×768 px × 180 B/px` = **12,251 MiB**. Output clip
`[121,3,768,768]` fp32 = **816.75 MiB**.

**Arena, capacity 31,307 MiB.** Five weight slots, sized from installed inventory:

```
  +0      S0 LtxGemma        8,890
  8,890   S1 LtxConnector    3,092
  11,982  S2 LtxAudioConn      774
  12,756  S3 LtxDit         10,881
  23,637  S4 LtxTae          1,392
  25,029  ───────────────── weight_high;  middle free 6,278 MiB
```

**And that is already the problem: `ltx_vae_decode` needs 12,251 MiB in one piece
and the static layout leaves 6,278.**

**Trace:**

| T | event | arena |
|---|---|---|
| T3 | `ltx_image_encode` | fill S4 (1,392, 170 tensors), `pins=1`. Guide latent 288 KiB → **JobBand** (`kSlotLtxCond`) |
| T4 | `ltx_text_encode` | fill S0 (8,845 + the projection, ~1,900 tensors). 49-state hidden stack ≈385 MiB; declared `kLtxTextActBytes` 2,048. Output `[1,T,6144]` bf16 = 12.0 MiB → JobBand |
| T5 | `ltx_connect` | fill S1 + S2 (258 tensors). `load_conn()` calls `unload_text()` **first** (`src/ltx_pipeline.cpp:773`) — an explicit residency discipline written for a 16 GiB card. Under fixed slots that becomes a handle drop; S0 stays tenanted unless the scheduler resets it |
| T6 | `ltx_dit_sample` load | fill S3: 48 blocks × ~170 device allocations = **~8,160 bump allocations**, of which **1,344 are `at::empty({0})` sentinels** (§1.14) |
| **T7** | **capture** | (a) allocate static I/O — `g_x_` `[1,9216,4096]` bf16 = **72.0 MiB**, `g_ctx_` 8.0, `g_actx_` 4.0, `g_ax_`, `g_pos_`, `g_sig_` ≈ **84 MiB** — on the **default** stream, **before** `capture_begin`, inside the stage bracket ⇒ **JobBand**, not the lane band; (b) sync; (c) `getStreamFromPool` + `CUDAStreamGuard`; (d) **three warmup `forward_av`** — this is what creates the cuBLAS/cuBLASLt workspace for `(handle, capture_stream)` **before** capture and is load-bearing (G31); (e) `capture_begin()` no args ⇒ fresh MempoolId, `cudaStreamCaptureModeGlobal`; (f) `forward_av` under capture ⇒ every intermediate and `g_v_out_` (72.0 MiB) into the **PoolArena**; (g) `capture_end`; (h) one replay + eager diff at 1e-2 |
| T8 | steps 1–7 | `copy_()` into the static buffers on the **current** stream, `replay()` (torch touches the allocator **not at all**), then `g_v_out_.clone()`/`g_a_out_.clone()` — two 72 MiB transients/step. Latent `[1,16,128,24,24]` bf16 = 2.25 MiB → JobBand |
| **T9** | `ltx_vae_decode` | **the collision.** `full_cost = 12,251` vs middle 6,278 ⇒ deficit **5,973 MiB**. `ltx_tiled_decode = false` and `decode_ceiling > full_cost`, so today's code **evicts rather than tiles**, deliberately, because a tiled clip is visibly softer (`src/ltx_pipeline.cpp:1962-1971`) |
| T10 | | resetting S3 destroys the `LtxDiT` DeviceCopy ⇒ `~LtxDiTImpl` ⇒ `~CUDAGraph` ⇒ `reset()` ⇒ `clearCublasWorkspacesForStream(capture_stream_)` **on a pooled stream that went back into the 32-deep round robin at T7** (G32), then `releasePool`, then `cudaGraphDestroy` |
| T11 | `ltx_encode_video` | `keep_set()` **empty by design**; takes the 816.75 MiB clip from the JobBand and hands it to NVENC, outside the arena |

**Resolution of T9, per §1.10.** `Demand::exclusive_transient` on
`ltx_vae_decode`: the scheduler resets S0+S1+S2+S3 (23,637 MiB, non-pinned by
then) at placement, leaving 29,915 MiB for a 12,251 MiB untiled decode. That
matches what the code does today via `evict_for`, but it is decided **before**
dispatch, so allocation still cannot fail.

**Consequence, and it must be stated:** the graph is captured **and destroyed on
every job**, so its cost never amortises. Capture costs 1 eager + 3 warmup + 1
capture + 1 verify replay = **6 step-equivalents against 8 real steps**. If the
answer to T9 is instead "tile", the graph survives across jobs and the capture
amortises — **a real, previously unstated argument for tiling** that must be
weighed against the measured softness at ≤14-latent tiles
(`src/ltx_pipeline.cpp:1934-1938`: *"a 20-latent tile looked right, a 14-latent
tile was visibly softer"*; the decoder's convs use `padding({0,1,1})` — zero
**spatial** padding — so every tile computes its border against zeros). **§8 Q4.**

**Findings folded in:** §1.7 (`SlotGroup`), §1.8 (all of it — the capture ordering
was derived here), §1.14 (zero-size), §5.5 (G26–G34), §1.10 (exclusive grants),
§1.4 (`ClassKey` needs `LayoutHash` — the two LTX NVFP4 checkpoints differ in 112
keys — and `GpuClass` — the same file dequantises on Ada), §1.6 (NVENC + handle
scratch), §5.1 G7 (the recovery probe), §5.3 (the tile selectors).

**One more, specific to LTX and worth its own line:** every LTX placement in the
log reads `cold (0 MiB resident) | warm cards=0`, **including back-to-back jobs on
the identical checkpoint**, because LTX registers entries under literal labels
(`"LTX-DiT"`, `"LTX-Gemma3"`) while placement matches the request model name — the
same defect `src/ltx_pipeline.cpp:1040-1060` documents for `keep_set`.
`slot_tenant(S)` **must** compare `ComponentPayloadHash`, or the new scheduler is
as blind as the old one.

---

### 7.6 Mixed card — Sucrose (worker 45, single RTX 5090), SDXL + Anima + LTX

Not hypothetical: SDXL was enabled alongside LTX on this box, and in the two hours
17:00–19:00 it ran **95 LTX video jobs (1 checkpoint) and 508 SDXL image jobs (32
distinct checkpoints)**.

**Live hardware** (`/api/v1/vram`): sm_120, `card_total_bytes` 33,708,376,064 =
**32,147 MiB**, `offpool0_bytes` 762,511,360 = **727 MiB**, advertised
`h2d_gbps` 31.504. `parallel_stages = 4`; `max_parallel = ltx:1, anima:2`;
**max concurrent jobs observed in one hour: 9.**

**Traffic, 17:00–18:00:** 205 jobs, **52 family switches (one every 69 s)**, 87
SDXL checkpoint switches, and **60 of 203 jobs (30%) overlap a job of the other
family**. The card is not laid out for a family; it holds two layouts at once.

**Carve:** `32,147 − 727 (ctx) − 640 (2 NVENC) − 256 (cuBLAS/Lt) = 30,524 MiB`.

**Layout A — the first draft as literally written. INFEASIBLE:**

```
  SDXL stack   4,897 + 1,446 + 307 + 171            =  6,821 MiB
  LTX stack    8,845 + 3,076 + 770 + 10,826 + 1,385 = 24,902 MiB
  ───────────────────────────────────────────────────────────────
  both resident                                       31,723 MiB  > 30,524
                                                      OVER by 1,199, before
                                                      one byte of transient
```

**Layout B — the only shape that carves**, using §1.7's `SlotGroup{rotating}` for
LTX (its five components are used strictly in sequence, and the pipeline itself
evicts each as it goes: `src/ltx_pipeline.cpp:672,770,964-972,1297`):

```
  +0      S0 SDXL_UNET    5,056        +7,296  S5 LTX_VAE     1,472
  +5,056  S1 SDXL_CLIPG   1,536        +8,768  S6 LTX_ROT    11,072  ← ONE of
  +6,592  S2 SDXL_CLIPL     320                                        gemma |
  +6,912  S3 SDXL_VAE       192                                        conn+aconn |
  +7,104  S4 AUX            192                                        dit
  ────────────────────────────────────────── weight_high = 19,840
                     free middle 10,684 MiB, shared by 4 lanes
```

Per-lane band if split four ways: **2,671 MiB**. Measured stage peaks against it:

| stage | peak | vs 2,671 |
|---|---|---|
| sdxl_text_encode | 118 | fits |
| sdxl_denoise 640×768 | 600 | fits |
| sdxl_vae_decode | 1,112 | fits |
| sdxl_denoise 1024² | 1,280 | fits |
| ltx_text_encode / ltx_connect | 2,048 | fits |
| ltx_dit_sample | 3,072 | **1.2×** |
| sdxl_denoise hires (3.10 Mpx mean) | 3,784 | **1.4×** |
| ltx_vae_decode (this job) | 4,148 | **1.6×** |
| sdxl_esrgan 1024 | 4,394 | **1.6×** |
| **ltx_vae_decode 768²×121f** | **10,445** | **3.9×** |

Worst concurrent demand actually observed:
`10,445 + 3,784 + 2×600 = 15,429 MiB` against **10,684**.

**Trace of one real S6 rotation** (18:47:00.015 → 18:47:14.5):

```
T+0.00  ltx_text_encode DONE (4,300 ms).  S6 = LTX-Gemma3 8,845 of 11,072
        → 2,227 MiB of the slot is dead capacity no other tenant can use.
T+0.94  reset S6, load connectors 3,846 of 11,072 → 7,226 MiB (24% of the
        arena) stranded inside a slot sized for the DiT.
        SwitchCost{evict 8,845, reload 3,846, est 1,099 ms @ 3,499 MiB/s}
        — today: "reserve_for need=6008.0 MiB" evicted Gemma as [STALE].
        IDENTICAL outcome, identical cost.
T+1.23  reset S6, load DiT 9,432 of 11,072.
        SwitchCost{evict 3,846, reload 9,432, est 3,721 ms @ 2,535 MiB/s}
        — today ALSO evicted LTX-VAE: "stale entries exhausted (freed 0.0 of
        13083.0 MiB) — now evicting same-model component".
        NEW: S5 is dedicated, so that second eviction does not happen.  ← THE WIN
T+7.49  reset S6.  LTX-VAE already in S5 → decode starts immediately.
        Today the VAE was evicted at 18:47:01.243 and reloaded at 18:47:14.513
        — 1,394.9 MiB, 13.3 s apart, INSIDE ONE JOB.  Saved 489 ms/job.
T+7.50  ltx_vae_decode pushes 4,148 MiB with S6 empty.
        At 18:47:49 the same stage at 768²×121 needed 10,445 vs 10,684 —
        it fits by 239 MiB, and ONLY because S6 happens to be empty.
T+19.5  SDXL cold: S0-S3 = 6,732 MiB.  Predicted 1,270 ms, measured 1,174 (8%).
T+21.5  three consecutive jobs on one checkpoint, zero slot churn:
        denoise 1,740 → 809 → 861 ms (the delta is cuDNN/cuBLAS warmup).
T+23.7  checkpoint switch (87/hr): reset S0-S3, refill 6,732 MiB.
        Reset cost ~0 because the UNet slice is identical in all 53 checkpoints.
        Reload cost 1,270 ms — UNCHANGED from today.
```

**Verdict, stated honestly:** on this card the design **degenerates to today's
behaviour** — one big rotating slot reset four times per video job — because the
binding constraint is capacity, not policy. Hourly weight movement: LTX 23,518
MiB/job × 48 = 1,102 GiB/hr at 2.9 GiB/s = **380 s/hr**; SDXL 6,732 × 87 = 572
GiB/hr at 5.3 GiB/s = **108 s/hr**. **Total 488 s/hr = 13.6% of one card-hour.**
The design recovers the LTX-VAE round trip (**23 s/hr, 0.6%**). The big prize —
keeping Gemma warm across consecutive LTX jobs, worth **143 s/hr = 4.0%** — needs
a second 8,960 MiB slot: 28,800 MiB of weights leaves a 1,724 MiB middle against a
3,072 MiB DiT activation. **Arithmetically unreachable while SDXL is resident.**

**Findings folded in:** §1.7 (rotating groups, and the hole rule — resetting S0 at
`base+0` frees a hole *below* five slots, not more middle); §1.5 (bands are
per-lane and the transient demand does not fit a static split — hence exclusive
grants); §1.11's honest scope limit; §5.4 G15 (the 9-concurrent-jobs measurement);
§1.11's per-`(family, subkind)` rate requirement (the 2.6× spread was measured
here).

**Also measured here, and it is the strongest single argument for the whole
project:** the ledger is live-wrong by **5.2×** right now — two samples of
`/api/v1/vram` minutes apart reported `resident_bytes` 44,377 then 52,503 MiB on a
32,147 MiB card whose `nvidia-smi used` was 8,154 then 10,138, with
`reclaimable_bytes` 70,722. The log carries
`vram-registry: + ltx:ltx_gemma (8845.4 MiB) — resident now 33922.8 MiB`.

**And the phantom UNet sizes:** the live table shows SDXL UNet entries at 4,897.0
/ 4,995.7 / 5,007.7 / **8,587.2 / 9,996.8** MiB for checkpoints whose
file-derived UNet is uniformly 4,897.0. Cause: `src/sdxl_components.cpp:245-248`
uses `max(getDeviceStats delta, module_bytes)` and the **GPU LoRA bake**
(`bake_backend = gpu` on both boxes) stages up to 2 GiB of f32 inside the same
`ComponentLoadScope`. Folded into §5.7 G51.

---

### 7.7 Wan, Z-Image, Flux2 — the short form

These were not simulated end to end; what is known and load-bearing:

- **Wan's module is built from the checkpoint.** `src/wan_dit.cpp:588-616`
  derives `num_layers`, `dim`, `ffn_dim`, `text_dim`, `in_dim`/`out_dim` and even
  `cond_mode` from tensor shapes via an `f.keys()` max-scan. A Wan 5B TI2V and a
  Wan A14B I2V are the same `Family::Wan` and are **different architectures with
  different layer counts**. `src/ltx_dit.cpp:661-686` (`LtxDiTImpl::config_from`)
  is the same. **This is why `ClassKey` carries a `LayoutHash` computed at
  inventory time** (§1.4). The `f.keys()` scans themselves are harmless — they
  take a max, order-independent — but do not copy the pattern into anything that
  allocates.
- **Wan's `kWanDitBytesFp16`/`kWanDitBytesFp8` fork** (`cost_model.hpp:157-158`)
  is a SizeClass choice, not a per-job fit test. Same for
  `kLtxGemmaBytes{Fp8,Nvfp4,Nvfp4OnAda}` (`:174-184`) and
  `kH3Text{,Streamed}ResidentBytes` (`:234,242`) — every one of these two-valued
  constants is the STREAM/RESIDENT fork that §1.4 collapses into one
  `(ClassKey, GpuClass)` answer.
- **`wan_vae.cpp` carries a private cost model** — `kCacheBytesPerLatentPx`,
  `kActBytesPerLatentPx`, `kReservationFactorUntiled = 1.75`,
  `kReservationFactorTiled = 2.05`, `kBudgetFraction = 0.92`, `kTileLadderLatent`.
  The two per-latent-px coefficients and the ladder are **inputs to tile sizing**
  and survive; the three fudge **factors** exist only to survive an allocator we
  no longer run and are deleted (§4 group H).
- **Z-Image and Flux2 share `reserve_for_stage`** (`src/gpu.cpp:352-388`), so
  they are removed together in step 7c. Z-Image's `BlockPrefetcher` (30 blocks ×
  189 MiB) and Flux2's (32 × 416 MiB) become RingSlots (§1.13).
- **Flux2 is non-deterministic** — never MD5-gate it; only SDXL base is
  reproducible. Acceptance for those families is visual and byte-count, not hash.

---
## 8. Questions — all answered

Every question in this section has been resolved: from the tree, from what prod
actually runs, from libtorch/CUDA semantics, or by direct measurement on this
box. **Nothing here blocks any step.** Where an answer rests on a measurement,
the measurement and its conditions are recorded so it can be re-checked rather
than re-litigated.

---

### Q1 — `StagePeakMeter` lane isolation / the 13,163 MiB figure → WITHDRAWN

It asked whether a measurement this design no longer takes was lane-contaminated.
There is no transient-reserve table, no forecast, and no `StagePeakMeter`
(§1.15).

The pathology it chased is real and is closed **structurally**: 13,163 MiB was
committed for a 2048² VAE decode against a tile selector predicting 1,286 MiB and
a trace measuring 1,795 MiB live, because `at::native::get_available_workspace`
handed cuDNN the free pool and `generate_and_filter_plans` kept the largest plan
that fit. Under this design `cacheInfo` never returns the free pool (§2.2), so a
multi-GiB plan cannot be selected by accident. The `max(measured, formula)`
ratchet that made the bad figure unwalkable-back is deleted with the cost model.

---

### Q2 — Retained-dead bound of the free-list band → ANSWERED: use segregated fit; the bound is not a fence

Two facts settle this.

**The bound is small.** The retained-dead set in an SDXL UNet forward is the
three level-0 skip connections held across the up path: ~63 MiB at 1024²/B=2,
read off the module tree. Against a 760 MiB live peak that is ~8%.

**It is no longer load-bearing.** Under §1.6 a band's capacity is a starting
size, not a fence — a lane that outgrows it takes from the middle. An
under-estimate costs contiguity, not a failed job. So this is sized from the
estimate, logged, and refined from running traffic.

**What it does force:** the free list must be the **segregated 8-bucket
intrusive** structure §1.5 specifies, not a linear best-fit scan. See Q8.

---

### Q3 — Should the H3 and LTX DiTs stream by default? → ANSWERED: no, and it is already per-job

**This is already decided in prod, correctly, and the plan must not regress it.**
`[defaults] always_stream` is commented out, and its comment records why: H3
decides per **job** (weights + that clip's activation vs the budget), which is
the rule LTX already used. A short clip keeps its weights resident and pays no
per-step PCIe; a long one streams and holds ~1.7 GiB instead of 12.0. Forcing it
on makes a 512×512 clip re-transfer ~10 GiB per step for nothing.

**Something must stream, because neither family fits.** Measured from the
installed inventory on this box:

| family | components (nvfp4) | sum |
|---|---|---|
| H3 | DiT 11,948 + Qwen3VL-32B 14,957 + video VAE 4,967 + audio VAE 577 | **32,449 MiB** |
| LTX 2.3 | DiT 18,611 + Gemma3-12B 11,574 + text_proj 2,205 + video VAE 1,385 | **33,775 MiB** |

Both exceed the 5090's 32,110 MiB. Full residency is not an option for either,
which is why `family_working_set(F)` (§1.7) is a sum over *concurrent* stages and
not over components.

**The DiT is the right thing to stream, and the encoder is the wrong thing** —
also already measured, in `[minimax_h3] stream_text_encoder = false`: streaming
the encoder moved `LOAD_TEXT_ENCODER` 3,931 ms → 513 ms but pushed `TEXT_ENCODE`
639 ms → 7,871 ms, because 15.5 GiB relocated into the forward and pipelined
*worse* there (~2.0 GB/s vs ~4.0 GB/s bulk). At 393 tokens a layer is a few ms of
compute against ~70 ms of transfer — there is nothing to hide the copy behind.
The DiT's transfer hides behind ~32 s of denoise.

**The one number in this area that this plan invalidates.** The headline
comparison — *streamed 48,778 ms vs resident 86,155 ms* (5090, H3 nvfp4, 768²,
20 steps) — is **contaminated by the pathology this plan deletes**. Its own
comment says so: *"The 37 s gap was NOT load time — it was allocator churn, four
`pool reclaim (bloat)` events in one job."* With foxburrow owning the arena there
is no pool reclaim and no bloat, so the resident figure should fall sharply.
**Re-run this A/B after step 5**, and expect the per-job fit test's crossover to
move toward residency. Do not carry the 48.8 vs 86.2 numbers forward as
justification for anything.

---

### Q4 — `ltx_vae_decode`: exclusive-grant-and-evict, or tile? → ANSWERED: evict, and the CUDA-graph objection dissolves

**Evict. It is already the default and it is right.** `ltx_tiled_decode_allowed`
returns **false** unless a card opts in (`src/ltx_pipeline.cpp:498-504`:
*"prefer eviction over a softer clip"*), and `:1924-1938` explains the reasoning:
at decode time the DiT, connectors and text encoder are **all finished with the
job**, so the decode reserves the full untiled working set and lets those dead
components fund it. One untiled pass — what ComfyUI does at this resolution —
instead of tiny 8-latent tiles. The small-tile path runs 10×+ the VAE forwards
plus blend passes and is far slower than the reload it "saves". Quality agrees:
a 20-latent tile looked right, a 14-latent tile was visibly softer, because the
decoder's convs use `padding({0,1,1})` — zero **spatial** padding — so every tile
computes its border against zeros.

**The counter-argument was that evicting destroys the CUDA graph every job, so
capture never amortises. Under fixed slots that is no longer true.** A CUDA graph
bakes kernel parameters — including pointer arguments — into its nodes at
capture, and replay uses those exact pointers. Today eviction invalidates the
graph because a reloaded component lands wherever the caching allocator puts it.
With a fixed layout it lands at the **identical address** (§1.4, verified
byte-identical across all 53 SDXL checkpoints), so:

> Evicting a component and reloading it does **not** invalidate a captured graph.
> Neither does swapping the checkpoint: the graph replays against whatever
> weights now occupy those addresses, which is exactly the refill semantics of
> §1.4 and is *desirable*.

This turns Q4 from a trade-off into "take both". **It does impose one
requirement, which §1.8 must honour:** the graph's static I/O must also be placed
deterministically — same offsets in the `JobBand`/`PoolArena` on every capture —
or the graph dies on the transient side instead of the weight side. That is a
constraint on where we put graph static I/O, and it is cheap to satisfy because
we choose the address.

**Consequences:** `exclusive_transient` stays set on `ltx_vae_decode`; the
`[defaults] ltx_tiled_decode = false` default stands; tiling remains the opt-in
escape for cards that genuinely cannot hold an untiled decode.

**The one thing that must change at this call site.** `src/ltx_pipeline.cpp:1900-1922`
sizes the decode through `vram_cost::resolve(*vreg, k, seed, kLtxTaeBytes)` with a
`StagePeakMeter::Key` — machinery §1.15 deletes. The replacement is smaller, not
bigger: `cost_formulas::ltx_vae_decode_activation_bytes` **survives** (§4.A) and
remains the estimate used to decide *whether to tile*; it is compared against an
exact `arena.free_middle()` instead of a guessed `available_bytes()`. The
ordering hazard the current comment warns about — *"reading available_bytes()
before eviction sees a card still full of about-to-be-freed weights and mis-sizes
the decode to the floor tile when 15+ GiB frees moments later"* — **disappears**,
because slots are released at the stage boundary before the decode begins and
`free_middle()` is exact at every instant.

---

### Q5 — How long does a 24–30 GiB `cudaMalloc` take, ×N devices? → ANSWERED: ~1.2 ms/GiB. It is a non-issue.

**Measured on this box**, daemon running, against real available memory:

| device | total | free | carve | `cudaMalloc` | first-touch memset | `cudaFree` |
|---|---|---|---|---|---|---|
| RTX 5090 | 32,110 MiB | 23,828 MiB | 21,189 MiB | **25.1 ms** | 13.1 ms | 10.7 ms |
| RTX 4070 SUPER | 11,876 MiB | 4,392 MiB | 3,696 MiB | **3.6 ms** | 8.1 ms | 1.7 ms |

≈ **1.18 µs/MiB**, i.e. ~1.2 ms per GiB, near-linear across an 5.7× size range.
A 30 GiB carve is ~36 ms; an 8-GPU box carving serially is under 300 ms of
startup, once. This does not need to be parallelised, staged, or made lazy.

**Two secondary facts worth having.** Free memory dropped by *exactly* the amount
requested (23,828 − 21,189 = 2,639 reported after), so there is no per-allocation
driver overhead to budget for at this granularity. And first touch is cheap —
13.1 ms to memset 21 GiB — so zeroing the arena at carve is affordable and the
`reset(S)` memset in §1.4 is likewise ~5 ms/5 GiB as claimed.

**G8/G9 are downgraded accordingly:** a slow carve is not a real failure mode.
What remains real is a *failed* carve (someone else holds the memory), which is
handled by the bounded retry that names the resident PID (§5.1).

---

### Q6 — Is `SessionGate` per-process or per-card? → ANSWERED: per-PROCESS, and the carve equation is wrong because of it

`SessionGate::instance()` is a function-local static
(`src/video_encoder.cpp:262-264`) — **one gate for the whole daemon**, not one
per card. Its limit is `[defaults] nvenc_max_sessions`, default **6**, chosen two
below the GeForce silicon cap of **8 concurrent encode sessions per SYSTEM**.

**This breaks the carve equation as written.** §1.6 subtracts
`nvenc_max_sessions × kNvencSessionFloor` from **every** device's capacity. Since
the 6 sessions are shared across the whole process, an N-card box over-subtracts
by `(N−1) × 6 × kNvencSessionFloor` — on an 8-card burrow that is 7× the NVENC
reserve given away for nothing, on every card.

**Correct term:** the reserve is a **per-process budget**, not a per-card one. It
must be subtracted from the cards that can actually encode, and its total across
the box must not exceed `nvenc_max_sessions × kNvencSessionFloor`. The simplest
correct form, and the one to implement: divide the process budget across
encode-capable cards, or (better) subtract the full budget only from cards whose
`deny_capabilities` does not exclude video, since NVENC memory is allocated on
whichever card runs the encode.

**Not worth changing:** making the gate per-card. The cap is silicon and
system-wide; a per-card gate would let 8 cards open 6 sessions each and hit
`NV_ENC_ERR_OUT_OF_MEMORY`, which the gate's own comment says looks exactly like
a VRAM problem and wastes an afternoon.

---

### Q7 — Are `Placement::eviction_plan` and `Placement::score` write-only? → ANSWERED: CONFIRMED write-only

`Placement` has three fields (`include/foxburrow/scheduler.hpp:94-98`).
`eviction_plan` and `score` are written at `src/scheduler.cpp:1215-1216` and
`:1256-1257`. **Every consumer reads only `gpu_index`** — six sites across
`src/scheduler_driver.cpp` (`:424-425`, `:476-477`, `:588-591`, `:978`, `:1041`,
`:1123`, `:1146-1148`), and not one touches either field.

So the ~120-line eviction-plan build at `src/scheduler.cpp:861-981` runs on
**every placement decision in production** and its result is discarded; the
runner re-derives eviction independently. That is dead computation on the hot
scheduling path today.

**Both fields are deleted with `eviction_planner` (§4.I).** Nothing observes the
change. This also removes the last consumer of the two-tier planner, so its
deletion is clean rather than partial.

---

### Q8 — 8-LoRA jobs at ~10,000–14,000 allocations/forward → ANSWERED: sizing is moot; the free list must be segregated

**The sizing half is dead.** Bands are not a fence (§1.6) and nothing forecasts a
peak (§1.15), so a job that wants more simply gets more.

**The throughput half is real and it constrains the data structure.** The SDXL
UNet has 743 2-D weights and at-output LoRA adds 1 (fused) or 2 (unfused)
allocations per Linear per active LoRA (`include/foxburrow/no_init_layers.hpp:265-300`),
so an 8-LoRA forward is ~10,000–14,000 allocations against 1,790 — a 6–8×
increase in calls through `allocate()`, ×30 steps.

**Therefore a linear best-fit scan over the block list is not acceptable.** At
~14,000 live blocks an O(n) search per allocation is O(n²) per forward. §1.5's
**segregated fit, 8 size buckets, intrusive** is a hard requirement, not a
stylistic preference, and this is the workload that proves it. Budget: allocation
must be O(1) amortised and small — at 14,000 × 30 = 420,000 calls per job, even
1 µs per call is 0.42 s of pure allocator time.

**Mitigating fact:** `kFusedLoraAddmm = true` is the default and takes the fused
path — one `[M, r]` product per Linear via `addmm_`, accumulating inside cuBLAS
with no temporary. The unfused path materialises a full `[tokens, out_features]`
delta *and* a second full-size out — ~2.6 GiB of transients per module on H3's
`mlp.fc1`, which OOM-looped the card at 8 steps. The fused path is what keeps the
allocation count at ~10,000 rather than the byte volume at gigabytes.

---

### Q9 — Where does the at-output LoRA factor lifetime end? → ANSWERED: "factors" is two different things with two different lifetimes

The question is ambiguous as posed, and the ambiguity is the answer.

| thing | what it is | lifetime | region |
|---|---|---|---|
| `l.A`, `l.B` | the LoRA weight tensors themselves | the **job** — selected per request, live across all steps | `Job` |
| `xa = mm(in2, A.T)`, `delta` | per-call products inside one Linear's forward | dead at the end of that module's forward | `Transient` |

`src/.../no_init_layers.hpp:265-300`: the fused path allocates `xa` — `[M, r]`,
rank-sized — and accumulates through `out2.addmm_(...)`. The unfused path
allocates `delta` at `[..., row_size]`, i.e. layer-sized.

**So §1.8's "at-output LoRA factors → JobBand" is correct but under-specified,
and taken literally it is dangerous:** if the per-call products inherited `Job`
lifetime they would accumulate for the whole job — 14,000 allocations × 30 steps
never freed. This is exactly the case §1.3 exists for. **Lifetime is a property
of the allocation, not of the enclosing scope**, and the LoRA path is a fifth
site (alongside Anima fp8 promotion, LTX/H3 NVFP4 dequant, FBCache residuals and
StageBus publishes) where an explicit `alloc_as` is required: `A`/`B` as `Job`,
products as `Transient`.

**JobBand sizing:** `Σ(rank × (in+out) × elem)` over active LoRAs — rank-sized,
so tens of MiB even at 8 LoRAs, not gigabytes.

## 9. Deliberately out of scope

- **Host allocation (jemalloc).** No VRAM problem, and the terminal failure is the
  OOM-killer, not a catchable throw. Measure read-only; do not own. Note §1.12's
  budget makes the *rate* of host allocation from the CUDA path a first-class
  concern even though the host allocator itself is out of scope.
- **Pinned host.** A real hole — call sites bypass `PinnedStagingRing` — but it
  needs event-deferred reclaim reimplemented exactly or weights corrupt silently.
  Separate project, sequenced after this.
- **NVIDIA library internals.** cuBLAS/cuDNN handle state is not interposable at
  any layer we control (`config.hpp:296-305`: **measured 259–423 MiB per card**).
  Measured and charged in the carve equation, never modelled. What *is* in scope
  is dictating their **workspace** budgets, through `cacheInfo` (§2.2) and
  `setChosenWorkspaceSize` / `setCUDABlasLtWorkspaceSize` (§1.6).
- **`cudaMalloc`/`cudaFree`.** Correct at the granularity they are for: whole
  segments, rarely. `cudaFree`'s device sync only hurts if called per tensor —
  and after the carve we never call it at all (§5.7 G46).
- **`expandable_segments` / VMM.** Banned for **two independent reasons**, and
  both must be written here because the first alone reads as a fragmentation
  argument: (1) the both-ends layout makes fragmentation structurally absent, so
  page remapping solves a problem we no longer have; and (2) **slot 50
  `memcpyAsync`'s correctness argument is conditional on `cudaMalloc`** —
  `~/libtorch/include/c10/cuda/CUDACachingAllocator.h:255-265` states that memory
  not from `cudaMalloc` cannot cross devices with plain `cudaMemcpyAsync` when P2P
  is disabled, and `at::native::copy_device_to_device` routes **every** cross-GPU
  `.to()` in the fleet through that slot. Independently,
  `reference_expandable_segments_incompat` records that it corrupts pinned-host
  loads. `getExpandableSegmentSizes` (slot 19) returns `{}`.
- **Python interop.** Slots 40–45 and 51/52 are dead **only** because
  `libtorch_python.so` is not in `~/libtorch/lib`. If anything ever embeds Python,
  they stop being dead and the named throws become live crashes.

---

## Appendix A — quick reference

**Verified addresses** (libtorch 2.13.0+cu132; file offsets in `~/libtorch/lib/`):

| what | where |
|---|---|
| `NativeCachingAllocator` vtable | `libc10_cuda.so 0x74898`; slot *n* at `0x748a8 + 8n`; **55 slots** |
| the allocator atomic | `libc10_cuda.so 0x75800`; GOT `0x74f30` |
| `at::cuda::getCUDADeviceAllocator` | `libtorch_cuda.so 0xf7cf50` — 3 instructions, pure atomic load, no caching |
| GOT for the atomic in `libtorch_cuda.so` | `0x17ce14b8`, **1,170** `.text` references |
| `BackendStaticInitializer` (the double registration) | `libc10_cuda.so 0x29180`; `SetAllocator` at `0x292d2`, `xchg` at `0x292e6` |
| stock `allocate` | `libc10_cuda.so 0x47a20`; `GetDevice` `0x47a54`, stream `0x47a81`, DataPtr fill `0x47b19-0x47b2b`, deleter `0x47b67` |
| `Native::local_raw_delete` | `libc10_cuda.so 0x1c920` — hardcodes `&Native::allocator` at `0x1c94d`; **does not read the atomic** |
| stock `raw_alloc` / `raw_alloc_with_stream` / `raw_delete` | `0x478c0` / `0x47780` / `0x36390` |
| stock `recordStream(CUDAStream)` | `libc10_cuda.so 0x32b30` (guards at `0x32b45`, `0x32bcc`) |
| stock `emptyCache` | `libc10_cuda.so 0x3b6d0`, device loop `0x3b777` |
| `markCaptureBegin` / `End` | `libc10_cuda.so 0x23350` / `0x232a0` — a nesting counter, nothing else |
| `CUDAGraph::capture_begin` / `capture_end` / `reset` / `replay` | `libtorch_cuda.so 0xf89910` / `0xf86890` / `0xf88900` / `0xf871d0` |
| the graph allocate filter (matches by **capture id**) | `libtorch_cuda.so 0xf84e00` |
| `at::cuda::MemPool` ctor / dtor / `use_count` | `libtorch_cuda.so 0xfa5db0` / `0xfa5cd0` / `0xfa5d40` |
| `at::native::get_available_workspace` | `libtorch_cuda.so 0xfed490` |
| `at::cuda::setWorkspaceForHandle` / `getNewWorkspace` / `getNewCUDABlasLtWorkspace` | `0x3be6640` / `0x3be6600` / `0x3be65c0` |
| `setChosenWorkspaceSize` / `setCUDABlasLtWorkspaceSize` | `0x3be4730` / `0x3be4750` |
| `cublas_handle_stream_to_workspace()` (Meyers singleton, **no `__cxa_atexit`**) | `libtorch_cuda.so 0x3be4300`; Lt at `0x3be43b0` |
| `at::detail::empty_cuda` → `empty_generic` | `libtorch_cuda.so 0xfa5780` → `libtorch_cpu.so 0x183c560` (slot 2 at `0x183caf1`) |
| `CUDAHooks::init` → slot 16 | `libtorch_cuda.so 0xfa6b80`, `__cxa_guard` at `0xfa6b9d` |
| `at::native::copy_device_to_device` → slot 50 | `libtorch_cuda.so 0x1a59c50`, call at `0x1a5a1e1` |
| `changeCurrentAllocator` (refuses) | `libtorch_cuda.so 0x3c9af00`; message at `.rodata 0x48920a0` |
| `at::native::resize_bytes_cuda` (uses the **cached** `StorageImpl::allocator_`) | `libtorch_cuda.so 0xfb6360` |
| `c10::SetAllocator` / `GetAllocator` | `libc10.so 0x39480` / `0x394a0`; arrays at bss `0x12b380` / `0x12b360` |
| `c10::Allocator::is_simple_data_ptr` default (`ctx == data`) | `libc10.so 0x39310` |

**`DataPtr` binary layout, verified:** `+0x00` data, `+0x08` **deleter**,
`+0x10` ctx, `+0x18` DeviceType (u8), `+0x19` DeviceIndex (i8),
`sizeof == 0x20`. The deleter sits **before** the context because libstdc++
`std::tuple` reverses element order.

**Measured component bytes, device-side** (the SizeClass seed table):

| family / subkind | bytes | tensors | note |
|---|---|---|---|
| sdxl / unet | 4,897.0 MiB | 1,680 | **identical in 53/53 checkpoints** |
| sdxl / clip_g | 1,325.0 | 390 | file range 1,325.0–1,445.6 (unregistered dupes) |
| sdxl / clip_l | 234.7 | 196 | file range 234.7–307.1 |
| sdxl / vae (standalone bf16) | 159.6 | 250 | shared by every checkpoint |
| anima / dit (bf16 load) | 3,988.4 | 685 | identical in 5/5; **5,556 held after fp8 promotion** |
| anima / qwen3 | 1,136.9 | 310 | shared |
| anima / vae (fp32) | 484 | 194 | shared |
| ltx / gemma | 8,845.4 | ~1,900 | incl. the 2.153 GiB projection |
| ltx / connector | 3,075.7 | 129 | |
| ltx / audio_connector | 769.8 | 129 | |
| ltx / dit (resident nvfp4) | 10,826.3 | ~8,300 | **1,344 zero-size sentinels**; streamed 815.3 |
| ltx / tae | 1,384.9 | 170 | |
| h3 / text_encoder (nvfp4) | 14,956 | 1,954 | |
| h3 / dit (fl2va nvfp4) | 11,948 | 1,132 | 50 blocks × 208.4 |
| h3 / video_vae (fp16) | 4,967 | 562 | |
| h3 / audio_vae (fp32) | 577 | 917 | |
| upscaler / rrdbnet (x2plus) | 31.9 | — | |

**Measured load rates** (host cache → device, Sucrose, one traced window):
`ltx_dit` 2,535 MiB/s · `ltx_gemma` 3,012 · `ltx_connector` 3,499 ·
`sdxl_unet` 5,284 · `sdxl_clip_g` 6,625. Advertised `h2d_gbps` **31.504** —
5–12× optimistic. Use per-`(family, subkind)` measured rates.

**Production baselines to drive to zero** (one Maltose log window):
`pool reclaim (bloat)` **58,197** · `placement DEFER` **87,746** ·
fragmentation lines **84,453** · OOM lines **47,679** ·
`<emptyCache>` evict rows **17,124**.






