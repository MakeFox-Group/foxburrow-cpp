# The Burrow Engine — full VRAM / scheduling / concurrency redesign

Status: PLAN. Nothing in this document is built yet unless a phase below is
explicitly marked DONE. Where this document and the code disagree, **the code
is reality and this document is intent** — but every defect cited here was
verified at the quoted `file:line` on 2026-08-10, so if a cite no longer
matches, assume the code moved and re-verify before building on it.

This document is deliberately self-sufficient: it contains the environment,
the baseline measurements, the complete verified defect ledger, the target
design, the build order, and a glossary of the legacy system's vocabulary.
A reader with no other context should be able to resume the work from here.

---

## 0. Ground rules (non-negotiable, from repo policy)

1. **The code is the only spec.** Never trust any `.md` (including this one)
   over the source. Cite `file:line` for every claim you act on. If a cite in
   this plan no longer matches the tree, re-derive it from the code before
   proceeding.
2. **No tool or assistant attribution anywhere.** No generated-by footers, no
   co-author trailers, no tool names in commit messages, PR text, comments,
   or docs. The commit-msg hook rejects them; write clean messages from the
   start.
3. **Never open, download, or view image files from the moderation system.**
   Metadata only. (Bot-repo rule; applies when touching the daemon/bot
   contract.)
4. This is a production system with real users. Phases land behind per-card
   config switches; the old path stays runnable until its replacement has
   soaked (see §8).

---

## 1. Environment and operations (verified 2026-08-10)

### 1.1 Hardware / topology

- Host `glucose`, Fedora 42, 32 cores, 251 GiB RAM, NVMe ~900 GiB (88% full).
- **dev 0** = RTX 4070 SUPER, 12,282 MiB VRAM (11,876 usable), Ada cc=8.9.
  One lane (lane 0, whole card). Denied all video/LTX/H3/zimage/flux2/tag
  capabilities (`foxburrow.ini` `[GPU-521d36e6-…]` `deny_capabilities`).
- **dev 1** = RTX 5090, 32,607 MiB VRAM (32,111 usable), Blackwell cc=12.0.
  **Four lanes** (lanes 1–4, `parallel_stages = 4`), per-type caps
  `max_parallel = ltx:1, h3:1, anima:1, video:1`.
- Both cards **PCIe 3.0 x16** — theoretical 15.76 GB/s, measured sustained
  ~5.7 GB/s (`src/scheduler.cpp:45`), warm-cache effective ~10 GB/s
  (`src/vae_tile_selector.cpp:16-51`). Uplinks are private (no shared switch
  contention on this box). H2D is expensive; reload avoidance is a first-order
  performance concern.
- CUDA 13.2, driver 595.71.05. libtorch 2.13 (`~/libtorch` symlink).

### 1.2 Processes and ports

- `foxburrowd` — this repo's daemon, HTTP/WS API on **:15888**. Run from repo
  root: `./build/foxburrowd --config foxburrow.ini`.
- `makefoxsrv` — the Telegram bot (`~/dev/bot`, .NET 9, port 5555) is the
  only client. It dispatches against the daemon's advertised capacity and
  reroutes on refusals.

### 1.3 Logs and observation

- **Live log**: the daemon's stdout/stderr is piped to
  `~/dev/tmp/run<N>.log`, N incrementing per restart. Find the current one
  via `ls -t ~/dev/tmp/run[0-9]*.log | head -1` or
  `/proc/$(pgrep -x foxburrowd)/fd/1`. The file `foxburrowd.log` in the repo
  root is a stale artifact of the old fixed-name scheme — ignore it.
- **Crash log**: `foxburrowd.crash.log` (repo root) — fatal-signal reports
  with in-flight work and backtraces. SIGTERM entries are restarts, not
  faults.
- **Thermal trace**: `logs/gpu_thermal.csv`.
- **Restart**: `bin/restart_burrow.sh` (condition-based; picks the next
  `run<N>.log`, waits for CUDA teardown and for the API to answer).
- **Status**: `curl -s http://127.0.0.1:15888/api/v1/status` (includes
  staging-ring stats, slots table, VRAM figures).
- Build: standard CMake tree, `cmake --build build -j32` from repo root.

### 1.4 The fleet (verified reachable 2026-08-10, key `~/.ssh/id_ed25519`)

| Host | IP | Hardware | Role |
|---|---|---|---|
| glucose | (this box) | RTX 5090 32G + 4070S 12G, 251 GiB RAM | dev + prod (video-capable) |
| **sucrose** | 10.0.2.219 | RTX 5090 32G | prod, video-capable; log `~/foxburrow-cpp/logs/foxburrowd.log` (265 MB, 55,100 OOM lines) |
| **maltose** | 10.0.2.192 | **9 GPUs**: 3090Ti 23G, 5080 16G, 2× 5070 12G, 4070Ti 12G, 4× 4070S 12G; 503 GiB RAM (379 used) | prod, ~90% of SDXL + anima; log 4.3 GB with **151,275 OOM lines** |

Both remote burrows run build `01135eb` — **pre-dating the custom CUDA
allocator entirely** (no fb-alloc, no arena, no fb-trace/rtt): they run on
the stock torch caching allocator. Three consequences:

1. **Their logs are the stock-era control group**, not more samples of
   glucose's disease. 151,275 OOMs on Maltose under pure stock is the
   measured proof that the problem pre-dates the arena — the arena was the
   first attempted cure, and glucose is the only box running it. Compare
   regimes, never merge their counts.
2. **The fleet's upgrade path skips the current arena.** Sucrose/Maltose
   go straight from `01135eb` to the redesigned engine when its phases
   prove out on glucose — never through the current broken intermediate.
   Glucose is the pathfinder box for every phase; the fleet is the
   payoff, not the testbed.
3. **The P1 Profiler reaches the fleet as a backport, not a deploy**: a
   small, allocator-independent instrument (stage brackets + torch
   allocator stats + duration rows) grafted onto `01135eb`, so Maltose's
   seven distinct card classes populate StageProfiles without importing
   the arena's defects onto the box that does 90% of production. Stock's
   `getDeviceStats` peak-bytes per stage bracket is cruder than fb-trace
   but honest, and it is exactly the decomposed-transient measurement the
   reservation design needs across GpuClasses.

**Prod database**: MariaDB at 10.0.2.30, db `makefoxbot` (creds in
`~/dev/bot/conf/settings.ini`; test db is `makefoxbot_test`). Read-only
use. `queue` = 30.9 M lifetime jobs, ~1,272/hour current. **`queue_stages`
records every stage execution fleet-wide** — stage enum, model, gpu_uuid,
started_at/ended_at (ms), duration_ms — i.e. the replay harness's trace
source and a fleet-wide duration profile already exist in production.
What it lacks is exactly what the Profiler adds: VRAM working sets.

### 1.5 Baseline to beat (run38.log, 2026-08-10 05:11–05:31, ~19 min of prod)

| Metric | Value |
|---|---|
| Stock-allocator OOM warnings | 1,777 (806 dev0 / 971 dev1) |
| `[error]` ALLOCATOR OOM lines | ~970 |
| Reclaim events (`[fb-alloc] … reclaimed`) | 1,202 |
| `settled from deferred frees` | **0 MiB in every single event** |
| SDXL RTT vs 4,000 ms budget | 15,081–27,458 ms (all `<<< SLOW`) |
| Largest observed `pending-free` | 8,518 MiB in 618 blocks (dev0) |
| Stage address extent vs live peak | up to **40.8×** (anima VAE decode) |
| Repeating pathology | 4,898 MiB tenant evicted for 264 MiB asks, reloaded, evicted again; LTX `ltx_vae_decode` evict-loop at ~140 ms period |
| **Host**: file refaults (8 d uptime) | 2.29 B (~8.5 TiB re-read after kernel eviction) |
| **Host**: major faults / swap traffic | 47.6 M / ~50 GiB written through 8 GiB swap |
| **Host**: kswapd+kcompactd CPU | ~5.5 hours; daemon VmHWM 118 GiB; oom_score 894 |

Any phase that cannot demonstrate improvement against this baseline (or a
fresh one captured the same way) is not done.

---

## 2. Why the current engine cannot be patched into correctness

The system has **four decision-makers with four private models of VRAM, none
of which is the truth**:

1. The **scheduler** prices placement from static per-family constants
   (`include/foxburrow/cost_model.hpp:43-322`) and keeps a parallel residency
   model (`src/scheduler.cpp:939-962`, `:770-777`), while three of the five
   arena placement queries built for it have zero callers.
2. The **arena** accounts bands, slots, and rings by three different rules;
   its headline number `admissible_bytes()` cannot see released slot spans,
   pending frees, or contiguity.
3. The **reclaim ladders** measure progress against that blind arithmetic,
   so their guards are dead and any small request can strip the card.
4. The **engines** self-schedule: LTX/H3 hand-place tensors outside the slot
   system, the VAE tile selector runs a private eviction market
   (`src/vae_tile_selector.cpp:280-434`), and the LTX decode path does its own
   reachability arithmetic against the wrong denominator
   (`src/ltx_pipeline.cpp:1954`).

Meanwhile the daemon **measures the exact truth and discards it**: per-stage
live peaks (`src/cuda_arena.cpp:243-300` — computed, printed, unread),
per-job RTTs (`src/work_queue.cpp:737-745` — "Nothing is enforced. This is a
diagnostic"), and a fully-written bandwidth-reservation ledger with zero
callers (`include/foxburrow/bandwidth_ledger.hpp:21-143`).

Four models of one scarce resource is the disease. Every log symptom is this
disease presenting somewhere. The fix is one model, one owner, and every
other party reduced to a client of it.

---

## 3. The seven invariants

Everything in this plan exists to make these true. A change that breaks one
is wrong even if it "works".

- **I1 — One ledger.** Every byte of VRAM on a card is owned by exactly one
  `Tenant` recorded in exactly one `Ledger`. No fallback allocator in steady
  state, no slot/band/ring accounting trichotomy, no scheduler-side shadow
  model, and no engine-side private eviction.
- **I2 — No blind admission.** A stage executes only under a granted
  `Reservation` sized from a measured `WorkingSet`. A granted reservation
  cannot fail to allocate — the ledger holds the bytes before the stage
  starts. A reservation that cannot be granted never starts the stage. OOM
  becomes a planning fault with a name, not a runtime event.
- **I3 — Eviction is a purchase.** Price = reload cost × heat. The evictor
  buys the cheapest sufficient set. Nothing is evicted unpriced.
- **I4 — Measurement closes the loop.** Every stage updates its
  `StageProfile`; every transfer updates the link model. Predictions are
  `max(measured-p95, seed)`; hand constants survive only as cold-start seeds.
- **I5 — Decisions are made once.** Resident-vs-streamed, placement, victim
  selection, tiling: one decision point each (the `Planner`); executors obey
  the `Plan` they are handed.
- **I6 — The hot path is lane-local.** A lane allocating/freeing transients
  takes no device-wide lock and calls no driver function under any shared
  lock. Device-wide exclusion exists only for planned topology changes.
- **I7 — Syncs are stream-scoped.** No steady-state path synchronizes a
  device. Cross-stream ordering is events; cross-lane exclusion is ledger
  generations.

---

## 4. The abstract model — nine nouns

No engine-specific or model-specific classes are introduced anywhere in this
plan. A family that cannot express itself in these nouns gets rewritten until
it can. (This is deliberate: the current pathology map shows that nearly
every defect lives in a special case — band-backed vs slot-backed tenants,
families that bypass the loader, per-family constant tables.)

### 4.1 `Gpu`
A physical card: one `Ledger`, N `Lane`s, one `Link` descriptor (PCIe gen ×
width, measured bandwidth distribution), one `GpuClass` (arch, dtype caps).
Exists today (`src/gpu.cpp`); keeps its role; loses its parallel accounting
(`committed_bytes`, per-family byte tables).

### 4.2 `Lane`
One execution context on a `Gpu`: **one compute stream, one copy stream, one
lane-local transient heap**. A lane never touches another lane's streams or
heap. Today: lanes exist (`src/lane.cpp`) but have no copy stream (resident
loads run on the compute stream, `include/foxburrow/module_load.hpp:213-216`)
and no private heap (lane bands exist but are tiny, fleet-min sized, and lane
identity is a sticky thread-local set only on the Stage branch,
`src/gpu_runner.cpp:498` — the tagger pool and whole-Job branch run as
lane 0).

### 4.3 `Component`
An identifiable set of weights: `Checkpoint`, `Model<UNet>`,
`Model<TextEncoder>`, `Model<VAE>`, `Model<DiT>`, `Model<Upscaler>`, …
Identity = **payload hash** (exists:
`include/foxburrow/weights.hpp:~222-247` `sampled_payload()` — samples every
tensor's head so byte-identical components collide on purpose and LoRA bakes
don't false-match). Attributes: bytes, layout, dtype plan, host-master state.
**Every family expresses its parts as Components and loads through the one
loader path.** The families that today hand-place mixed-dtype tensors (LTX
`put_lin`, H3 `load_block`) are rewritten to declare Components with
composite layouts. Hand-placement is abolished — it is why "band-backed
tenants" exist, and band-backed tenants are why reclaim has two victim paths.

### 4.4 `Tenant`
A `Component` resident on a `Gpu` — or a stage-transient occupancy, a
workspace grant, a streaming window, or the foreign reserve (§5.1.4). **The
single unit of accounting, pinning, and eviction.**

- **One pin counter**, owned by the Tenant, shared by ledger and residency
  views. (Today two counters are kept in step by convention —
  `src/residency.cpp:295-318` — and their drift is the prime suspect for the
  `seatable_bytes()` freeze, `src/scheduler_driver.cpp:294-296`.) Each pin
  carries an owner tag + stage lifetime; a pin outliving its stage is a
  named, logged fault.
- **Placement form** is a Tenant attribute assigned by the Planner:
  `Resident` (all bytes on card, address-stable across refills),
  `Streamed{depth}` (striped stable window — today's ring — depth from
  measured gain curves), `Absent` (host master or disk only).
- Stability (today's slot property) and striping (today's ring property)
  become **attributes of a Tenant's extent**, not separate allocation systems.
  A streamed Tenant's window is evictable through the same interface as any
  Tenant, gated on residency holders (`holders_on` exists) — closing the
  "rings are unreclaimable" hold (`src/cuda_allocator.cpp:141-169`,
  `if (false)` at `src/cuda_arena.cpp:1550`) without reintroducing the
  aliasing corruption that motivated it (black 3,129-byte PNG at HTTP 200).

### 4.5 `WorkingSet`
What one stage needs: the Components it pins, transient peak, workspace
grant, output bytes. Sourced from `StageProfile`, never from per-family
constant tables (`kGateProfiles` at `src/scheduler.cpp:618-625` is deleted;
family keep-lists become WorkingSet declarations).

### 4.6 `StageProfile`
The measured record for **(stage kind, geometry bucket, dtype, GpuClass)**:
live-peak percentiles, duration percentiles, H2D bytes, sample count.
**Persisted across restarts** (suggested location: `data/profiles/`, JSON or
binary rows; loaded at boot, appended by the Profiler). Seeded by today's
formulas at zero samples. This resurrects the deleted "measured half" of the
cost model (`include/foxburrow/cost_model.hpp:324-332` records that
`MeasurementStore` was deleted because its init had no caller — the new
design puts the profile write in the stage-completion path itself so it
cannot silently never-run). Geometry bucketing keys on **all** cost drivers —
the LTX audio-token omission (`include/foxburrow/ltx_pipeline.hpp:193` counts
video tokens only; H3 counts audio at
`src/stage_decomposers.cpp:2839-2842`) disappears because the bucket is
derived from the full measured geometry, not a hand formula.

### 4.7 `Reservation`
A granted claim: {gpu, bytes, component set, contiguity class, stage
lifetime}. RAII on the happy path, **derived from the queue every tick** for
the unhappy ones — the reconciliation pattern that already proved itself for
job commitments (`src/scheduler_driver.cpp:926-965`: iterate holders, ask
"is this job still live", release if not; never maintain a counter you can
instead derive). The disabled byte gate is not re-enabled — it is replaced;
its failure mode (deferral against a number that can never rise) is
impossible when the number is a reservation total that provably releases
with its stage.

### 4.8 `Ledger`
The allocator. Full contract in §5.1. **The Ledger abstraction instantiates
per memory *domain***: one per card's VRAM, one for host anonymous RAM, one
for host-pinned pages. Same nouns everywhere — Tenants, Reservations,
priced eviction — because the host side has the same disease as VRAM had
(see §5.8 and defects D42–D50): budgets validated against nothing, an
unbounded cache with no evictor, and allocation failure bypassing every
recovery path. VRAM is merely where the disease was noticed first.

### 4.9 `Plan`
The Planner's output for a job DAG: per stage — {gpu, lane, reservation,
placement form for every Component, tiling decision, prefetch directives}.
Executors execute plans. The plan is the **only** channel by which
placement/tiling/streaming decisions reach an engine.

---

## 5. Subsystem designs

### 5.1 Ledger

#### 5.1.1 Relationship to the existing custom allocator — READ THIS FIRST

The daemon already interposes on every libtorch allocation via
`fb::FbCudaAllocator`, a full subclass of
`c10::cuda::CUDACachingAllocator::CUDAAllocator` installed by a two-store
swap (`src/cuda_allocator.cpp:53-80`: store into the public atomic
`tc::allocator` + `c10::SetAllocator`; instance deliberately leaked because
`raw_deleter()` is frozen into every DataPtr). That file is **two layers**:

- **The binding** — install/swap, DataPtr minting, free-by-address through
  the frozen `ArenaTable`, `recordStream` interception routed by address
  (`:536-556`), `cacheInfo` pinned to fixed workspace grants for determinism
  (`:484-497`). This layer is correct and hard-won. **It stays.** It is the
  periscope through which every torch tensor already reaches us.
- **The policy** — everything `Arena` (`src/cuda_arena.cpp`): bands, slots,
  rings, `admissible_bytes`, `plan_reclaim`, `settle_pending`, deferred
  frees. **This is what the Ledger replaces.** Same carve, same address
  space, new brain. `FbCudaAllocator::allocate()` keeps being the front
  door; behind it, `Arena` becomes `Ledger`.

#### 5.1.2 Total-control audit — every route by which VRAM is allocated

Invariant I1 demands nothing allocates GPU memory without going through us.
The complete route inventory and each route's fate:

| Route | Today | Target |
|---|---|---|
| torch tensor allocs | us → **stock fallback on miss** (`src/cuda_allocator.cpp:402`) | us, **no fallback**; a miss is a named reservation bug |
| `raw_alloc` / `raw_alloc_with_stream` | **forwarded to stock** (`:451-467`), traced only | served from the Ledger |
| graph-capture / MemPool APIs | **forwarded to stock** (`:578-614`) | Ledger pool extents, or hard-refused until graphs are needed |
| `emptyCache` | forwarded to stock (`:530`) | no-op (no cache that isn't ours) |
| cuBLAS/cuDNN workspaces | through torch → us; sizes pinned via `cacheInfo` grants (`src/main.cpp:1497-1517`) | unchanged, but as Workspace tenants with owners |
| our carve / staging / events | direct CUDA, ours | unchanged — that *is* us |
| CUDA context (~260–715 MiB) | driver-level, un-interceptable | fenced (below) |
| **NVENC encode surfaces** | driver-level, **outside torch entirely** (`src/cuda_allocator.cpp:744-746`) | fenced (below) |

#### 5.1.3 The foreign fence

The context and NVENC allocate at driver level; no userspace allocator can
intercept them. The design does something stronger: **starves them into a
fence.** The carve takes the whole card minus a measured reserve, so the
driver has nothing to hand out beyond that reserve — an oversized foreign
allocation fails in the foreign code, never in ours. Concretely:

- The bootstrap reserve is measured at startup per card class (context +
  NVENC worst case; the 3%-of-card scaling exists at
  `src/cuda_allocator.cpp:738-769` with the measured evidence for why a flat
  256 MiB starved a video card).
- The Ledger records the reserve as a permanent `foreign` Tenant — it
  appears in every accounting view.
- A watchdog on the existing NVML probe thread (`src/gpu.cpp:929`)
  reconciles `cudaMemGetInfo` against Ledger arithmetic; drift beyond the
  reserve is a loud named alarm, not silent shrinkage.

Maximum control physics allows: everything interceptable goes through us;
everything non-interceptable is fenced, sized, accounted, alarmed.

#### 5.1.4 Ledger contract

- **Total knowledge.** Every allocation tagged {tenant, lane, stream,
  lifetime} at mint. The always-on shadow Tracer with its per-op mutex maps
  (`src/cuda_allocator.cpp:76` enables it unconditionally, contradicting its
  own header `include/foxburrow/cuda_arena.hpp:1073`) is deleted; the Ledger
  *is* the tracer.
- **Contiguity first-class.** Queries answer `free_total` **and**
  `free_contiguous(n)`; every admission/reclaim check uses the contiguous
  form. (Today every gate tests a two-band sum — `src/cuda_arena.cpp:1859-1870`
  — while a request needs one block; measured: 1,400 MiB "free" refusing a
  1,153 MiB tile 32 times in one second.)
- **Pending frees are visible state.** A free parked behind a stream event is
  queryable as `claimable_after(event)`; the Planner may *choose* a bounded
  wait, priced against the alternative eviction. This turns the invisible
  8.5 GiB `pending-free` pool into schedulable capacity and deletes
  `settle_pending()` (structurally zero — see D5 in §6) and the whole
  deferred-free guessing game.
- **Eviction returns proof.** `evict(tenant)` →
  `{bytes, available: now | after(event)}`. Reclaim arithmetic is over
  proofs. The dead-progress-guard class (D1) cannot be rebuilt against this
  interface.
- **Elastic regions, one accounting.** Weights grow from one end, transients
  from the other, stable extents between — as *policy inside one extent
  tree*, not five `Band` objects with fleet-minimum static sizes (run38
  carve: dev1 weights band 3,530 MiB on a card whose LTX stages peak at
  14.7 GiB live). Region boundaries move by plan (§5.5).
- **No fallback.** Stock serves nothing in steady state. (Today 900–1,150 MiB
  transients fall into a ~600 MB stock remainder that structurally cannot
  hold them — that is most of the 1,777 baseline OOMs.)
- **Device loss is a first-class transition.** Today `go_offline` flips an
  atomic and frees nothing (`src/gpu.cpp:711-737`); the carve is a one-way
  latch with no un-carve (`src/cuda_arena.cpp:1321,1383` — no destructor,
  no post-carve `cudaFree` anywhere), residency rows and `Model::copies_`
  survive with dangling device pointers, and the deferred-free drain treats
  a sticky-context error as "event retired" and **recycles blocks a dying
  DMA may still touch** (`src/cuda_arena.cpp:1717-1719`). The Ledger — as
  the only component that knows every outstanding pointer — gets
  `abandon_device()`: quiesce lanes, unfreeze/invalidate the address table
  (`src/cuda_allocator.cpp:817-820`, currently frozen-immutable), retire
  all tenants, drop device copies, discard pending events *without
  querying them*, then free the carve. Recovery probing becomes a Ledger
  query — the current probe's 16 MiB raw `cudaMalloc`
  (`src/gpu.cpp:865`) can never succeed once a full-card carve exists.
- **Graph capture is modelled, not forwarded.** `src/ltx_dit.cpp:1572`
  really captures (gated by `[ltx] cuda_graph`, default false —
  `include/foxburrow/config.hpp:678`); capture-time allocations become
  graph-lifetime extents released on `releasePool`, never
  stage-boundary-resettable transients, and event retirement freezes while
  a capture is underway. The prior allocator doc specifies this correctly
  (`docs/cuda_allocator_design.md:1107-1200`, `:1277-1284`); either
  implement that or delete the LTX graph path and its INI key before P2 —
  do not carry it half-modelled.

Sketch of the interface (abstract; names final at implementation):

```
Ledger (one per Gpu)
  // hot path (lane-local, lock-free; see §5.4)
  alloc(bytes, lifetime, lane, stream) -> Extent          // must be inside a Reservation
  free(extent)                                            // same-stream: immediate; cross-stream: claimable_after

  // tenants
  create_tenant(component, form, contiguity) -> Tenant
  evict(tenant) -> Proof{bytes, now|after(event)}         // runs unload hook; hook declines are surfaced, never swallowed
  refill(tenant) -> StableExtent                          // address-stable, generation-bumped
  pin(tenant, owner, stage) / unpin                       // single counter, audited

  // queries (all O(log n) or better, no driver calls, no long locks)
  free_total() ; free_contiguous(n) ; claimable(n) -> {now, after[events]}
  price_eviction(bytes, contiguity) -> [{tenants, price, proof}]   // the market, §5.3
  occupancy() -> full tagged map                          // replaces occupancy()/fb-trace/slot_report
```

### 5.2 Planner — the clairvoyant scheduler

One authority replacing the four-layer stack (accept gate → co-resident
admit → score_and_pick → per-stage reserve). Inputs: the whole queue (not
just heads), StageProfiles, each card's tenant map + reservation book, the
Link model, demand heat (`src/demand_tracker.cpp` — well built, kept as-is).

- **Admission.** Grant iff Σ(co-resident reservations) + working set fits
  **and** the contiguity class is satisfiable. Refusals carry the reason and
  an earliest-feasible estimate so the bot reroutes informed. (Baseline
  failure: job 31124112 bounced defer→fail→re-admit twice in 37 s and died.)
- **Placement.** Minimize `E[t] = compute(profile) + transfer(missing_bytes /
  link) + Σ eviction_prices`. Warm-bytes credit by payload hash exists
  (`src/scheduler.cpp:~140`) and becomes exact once the Ledger is the truth.
  Layout-affinity dwell (`src/scheduler.cpp:~150-200`, with its measured
  3.7× rotation asymmetry) survives as a price term, not a mechanism.
- **Placement form decided once**, against granted bytes — not guessed at
  accept against the card ceiling and re-decided at load against
  free-that-instant (D13; the pair disagrees by 10×).
- **Tiling in the Plan.** Tile/no-tile priced like eviction (tile cost vs
  eviction price vs bounded wait), with reachability computed against
  **achievable** bytes = total − pinned co-resident reservations — never
  against `arena_total_vram()` (D16, the LTX livelock).
- **Lookahead.** Queue-visible prefetch: idle link + absent components for a
  queued stage ⇒ TransferEngine backfills ahead of need. Clairvoyance is
  having already moved the bytes.
- **Advertisement** derived from the same feasibility arithmetic, per family
  (replaces the SDXL-coefficient ceiling speaking for every family, D14).
- **Priority classes** on reservations replace the video-preemption special
  case (a video OOM today arms a burrow-wide advertisement stop and destroys
  peers, `src/gpu_runner.cpp:744-774` — under I2 a video stage that was
  admitted cannot OOM; what remains is priority at *admission*, expressed in
  one place).

### 5.3 Eviction — a market, not a ladder

One scorer for every evictor (card reclaim, host-pool reclaim, placement
pricing):

```
price(tenant)  = reload_ms(tenant) × heat(tenant) + churn_penalty(tenant)
reload_ms      = fixed + bytes / measured_link_bw     // host-master present → link speed
                                                      // absent → disk + parse (much dearer)
heat           = demand_tracker score                  // measured request rate
churn_penalty  = recency-of-load term                  // never re-buy what you just paid for
```

Selection is **minimal-cover**: the cheapest tenant set whose proofs cover
the deficit in the required contiguity class. Largest-first dies (D6). The
write-only `evict_priority` / idle ages (D7) become inputs. `switch_cost`
(`src/cuda_arena.cpp:1208-1249` — the one existing correct displacement
pricer, currently scheduler-only) is the scorer's seed. The same scorer runs
the host RAM pools (D26: today a 9.6 GiB master that needs disk+parse scores
the same as a 234 MiB one that restores in a blink).

### 5.4 TransferEngine — every byte over the link, one owner

- **Per-lane copy streams**: a resident load overlaps its own lane's compute
  and nobody else's (D24: today resident loads run *on* the compute stream;
  the only overlap in the system is the block prefetcher).
- **Coalescing**: uploads packed into staged super-blocks, not one DMA per
  named tensor (D25: a DiT block is hundreds of tensors, each paying
  memcpy + DMA + event today).
- **Staging leases**: pinned buffers leased per transfer from a pool whose
  depth is validated by its own stats (`RingStats` exists, explicitly
  unvalidated: `include/foxburrow/pinned_staging.hpp:76-96`); the stale
  single-writer-per-device assumption (`pinned_staging.hpp:25-27`) dies with
  the lease model. Keep NUMA-local first-touch allocation
  (`src/pinned_staging.cpp:97-126`).
- **Bandwidth admission**: transfers debit the `SwitchBandwidthLedger`
  demand half — fully written, zero callers (D22) — so concurrent loads are
  scheduled against the link instead of discovering each other by halving.
  The Planner reads transfer ETAs from the same book.
- **Universal calibration**: every transfer emits bytes/ms. (D23: today only
  host-master restores are sampled; streaming — the largest H2D volume in
  the system — feeds no samples.)
- The **streamed path keeps its shape** — striped stable windows, copy-stream
  overlap, per-shape ring sizing, measured depth curves saturating at D=2
  (`src/block_prefetcher.cpp:112-119`, `:184-291`) — re-expressed as
  `Streamed` Tenants fed by the TransferEngine.
- **Host masters are the backbone and are kept**: capture-once at cold load
  (`include/foxburrow/weights.hpp:144-183`), restore = pure H2D, pageable
  RAM pools (~132 GiB configured across pools; `src/model_cache.cpp:409-452`)
  with single-flight, reserve-pending accounting, and the
  family-shares-pool-with-bakes rule. `POSIX_FADV_DONTNEED` stays removed
  (`src/safetensors.cpp:369-382` — re-adding it once turned a 2 s H2D into
  83 s).

### 5.5 Concurrency — lane-local fast path, planned slow path

- **Lane transient heap**: lane-owned region, thread-local free lists, zero
  shared locks and zero driver calls on alloc/free (I6). Same-stream reuse
  needs no events (stream ordering suffices); cross-lane hand-off of
  transients stops existing by definition.
- **Ledger mutations** (tenant create/evict/refill/region-move): short
  device-level lock, **never wrapping a driver call**. Event record/retire
  moves to a per-stream reaper fed by a lock-free MPSC queue — deleting
  today's `cudaEventRecord`-under-`mu_` on every free
  (`src/cuda_arena.cpp:1804-1818`) and the O(n) free-list rebuild inside the
  device lock (`:496-541`, whose "the hot path is alloc" justification is
  wrong at 4 lanes).
- **Generations everywhere**: refill-under-pin detection exists
  (`src/residency.cpp:435-445`); generalize to every stable extent, validate
  on acquire. `SharedModuleGuard`'s process-global event mutex
  (`src/shared_module_guard.cpp:24`) shrinks to per-tenant reader/writer
  generations (keep its measured purpose: exclusive forwards for the giant
  DiTs — degraded-denoise 47%→23% with the guard).
- **Profiler lock-free** (per-lane ring buffers drained off-thread),
  replacing the always-on Tracer mutexes (D18).
- **Stream-scope conformance sweep**: replace the ~40 surviving
  `torch::cuda::synchronize(device)` whole-card barriers in engines with
  lane-stream syncs or events — the `b503a1d` fix finished everywhere. Known
  sites (verify with
  `grep -rn "torch::cuda::synchronize" src/ include/`):
  `src/sdxl_helpers.cpp` (10 sites), `src/zimage_pipeline.cpp` (6),
  `src/flux2_pipeline.cpp` (3), `src/image_ops.cpp` (3),
  `src/upscale_op.cpp` (2), `src/dispatcher.cpp` (4, VLM/eager paths),
  `src/stage.cpp:554`, `src/pipeline.cpp:1891,2599`, `src/unet.cpp:785,794`,
  `src/vae_cache.cpp:142,144`, `src/tagger_cache.cpp:156,200`,
  `src/birefnet.cpp:475`, `src/qwen25_vl_caption.cpp:127`,
  `include/foxburrow/device_module_cache.hpp:200`.
- **Lane identity**: `fb::set_lane` today has one caller (Stage branch only,
  `src/gpu_runner.cpp:498`); the tagger thread-pool and whole-Job branch run
  as lane 0 (D31). Under the redesign lane identity travels with the
  execution context (set at every entry that runs CUDA work: stage, job,
  tagger, prep), and an unset lane is an assert, not a silent 0.
- **Keep the cuBLAS warm-up serialization** (`src/gpu_runner.cpp:212-259`):
  `getCurrentCUDABlasHandle()` races a process-global unlocked map and two
  lanes once shared a workspace pointer (measured wrong results). Startup-only
  cost; do not "optimize" it away.

### 5.6 The bot contract — makefoxsrv conformance

The bot (`~/dev/bot`, C#) is the daemon's only client and half of this
system. Its entire daemon-facing surface is four files:
`FoxBurrowWorker.cs` (WS client), `FoxBurrowLedger.cs` (fleet snapshot),
`FoxQueue.Dispatch.cs` (placement), `FoxQueue.cs` (`SetError` retry policy).
The two repos ship in a single release (standing policy).

**Governing principle: a capacity refusal is routing information, never a
job failure.** When a burrow says "not here, not now," the bot must burn no
retry budget, must actually try other burrows, and must never surface a
capacity refusal to the user as a cancellation. Only "this job fits nowhere,
structurally" may terminalize — with an honest message.

Verified bot-side facts the daemon design must respect (all cites verified
2026-08-10):

- The bot parses **only** `type`/`req_id`/`code` from claim replies
  (`FoxBurrowWorker.cs:3592-3628`). Unknown codes hit a default branch
  treated as "lost the race": re-offer every 500 ms, **no backoff**
  (`:3624`) — a new refusal code ships as a busy-spin.
- `wont_fit` / `model_not_ready` at claim time are the safe refusals: 3 s
  affinity backoff, no retry burn (`FoxQueue.Dispatch.cs:328-334`).
- Mid-run failures ride `error_class`: `oom_hard` = infinite cap-exempt
  retry with **no user message** (`FoxQueue.cs:2426-2429`, `:2578-2582`);
  `retryable`/absent = 5 attempts then **user-visible CANCEL**
  (`:2578-2601`). Same daemon prose, three different user outcomes
  depending on channel and class.
- After an `oom_hard` requeue the dispatcher re-offers to the **same**
  residency-sorted best burrow (`FoxQueue.Dispatch.cs:145`) — "try
  else-burrow" does not actually happen today.
- The claim ACK deadline is **8 s**, and missing it downs the *entire
  burrow* (`FoxBurrowWorker.cs:3836-3849`). Admission must refuse fast;
  it must never block on a reservation decision.
- The bot's dispatch clock is `slots.idle` (`free = min(idle+ovp,
  (total+ovp)−MyInFlight)`, `FoxBurrowWorker.cs:3977-3981`). `busy`/`queued`
  are deliberately distrusted.
- Jobs absent from `active_jobs[]` for >20 s are re-queued as orphans
  (`FoxBurrowWorker.cs:2566-2604`).
- Lane names are hard-coded and load-bearing (`main_lane`, `<family>`,
  `<family>_hires`, `ltx`, `h3`, `tag`, `upscale`, `bgremove`, …); only
  `pixel_limits.generate`/`.generate_hires` are read; cancels are
  fire-and-forget and will arrive for terminal jobs forever.

**Daemon-side contract obligations (P2):**

- Speak exactly one refusal vocabulary on both channels:
  `wont_fit_now` (transient capacity; carries `retry_after_ms`) and
  `wont_fit_forever` (structural: exceeds every card's ceiling; carries the
  human reason). Until the bot parses the new codes, transient refusals
  keep the literal code `wont_fit` (backward-compatible), with the new
  fields added alongside.
- Refuse at **claim time** whenever possible — it is strictly cheaper for
  the user than accept-then-fail (3 s backoff and no retry budget vs the
  mid-run classes).
- Every refusal answered in milliseconds (the 8 s ACK is a burrow-death
  signal, not a courtesy).
- `slots.idle` keeps meaning "dispatchable right now" under reservations —
  a reserved-but-not-runnable lane is not idle; a reservation-feasible lane
  is. `active_jobs[]` includes reserved-but-not-yet-running jobs.
- Mid-run capacity refusals (which become rare under I2 but exist during
  migration) are classed `oom_hard` until the bot's new class lands, then
  `capacity`.
- Lane names, `pixel_limits` keys, `attempt_epoch` dedup semantics, and
  cancel tolerance are frozen unless the bot change lands first.

**Bot-side changes (B-list; land with or before daemon P2):**

- **B1 — Kill the unknown-code hot loop.** Default branch of
  `OnClaimResult` (`FoxBurrowWorker.cs:3624`) → treat unknown codes as
  `AffinityStale` (3 s backoff) with a parity warning, instead of
  `AlreadyClaimed` (no backoff). This future-proofs the vocabulary.
- **B2 — Honor refusal ETAs.** Parse `retry_after_ms` from `claim_error`
  and from failure `job_event`s; set `job.RetryDate` from it. The hooks
  exist (`FoxQueue.Dispatch.cs:318, 331` — currently a fixed 3 s). This
  alone eliminates the 500 ms/3 s offer churn.
- **B3 — Actually try else-burrow.** On any capacity refusal, record a
  per-(job, burrow) cooldown and exclude that burrow from the candidate
  list (`FoxQueue.Dispatch.cs:140-149`) until expiry, so the
  residency-sorted ordering (`:145`) cannot re-offer to the burrow that
  just refused while others are eligible. Refusal is routing information.
- **B4 — A `capacity` error class.** Add to the hand-maintained mirror
  (`ErrorClass.cs:36-46`): semantics = no `RetryCount++`, requeue
  preserving position, apply B3 cooldown, never user-visible on its own.
  Deploy in lockstep with the daemon emitting it (the `welcome`
  `error_classes[]` parity check at `FoxBurrowWorker.cs:2051-2071` guards
  drift).
- **B5 — An honest terminal for the truly unfittable.** Today the only
  "too large" exit is the 180 s zero-candidate watchdog
  (`FoxQueue.Dispatch.cs:187-207`), which never fires while any burrow is
  merely busy. Map `wont_fit_forever` from **every** eligible burrow →
  terminalize promptly with the daemon-provided reason, instead of
  retrying forever in silence or cancelling with a generic message.
- **B6 — Ledger honesty under reservations.** Verify `PublishLedger`'s
  free computation (`FoxBurrowWorker.cs:3958-4066`) still holds when
  `idle` reflects reservation state; adjust only if the daemon-side
  semantics of `idle` change (they should not — see obligations above).
  **VERIFIED 2026-08-10:** the bot derives free as
  `min(Idle + max(0, ovp − Queued), (Total + ovp) − max(Busy, MyInFlight))`
  with `Idle` as the GPU-truth ceiling and no local accumulation
  (`FoxBurrowWorker.cs:85-99`). The formula survives reservations
  unchanged **iff** the daemon reports a GPU holding a granted
  reservation as NOT idle — which is the natural Planner semantics
  ("can accept work now" = no stage running AND no grant outstanding).
  This is now a hard obligation on the P2 Planner's status_update path.

### 5.7 The host memory domain — the second disease

The 2026-08-10 audit found host RAM in the same state VRAM was: budgets
that bound nothing, caches with no evictor, allocation failure outside
every recovery path — **and the box already in active failure**: over the
current 8-day uptime, ~14.6 TiB reclaimed by kswapd, **2.29 billion file
refaults (~8.5 TiB of page cache re-read after eviction)**, 47.6 M major
faults, ~50 GiB written through an 8 GiB swap, 5.5 CPU-hours burned in
kswapd/kcompactd, daemon `VmHWM` 118 GiB — with the 40 GiB `[cache-4]` H3
pool **never yet populated** this run. `models/` is 655 GiB against
251 GiB RAM; page cache cannot hold the working set.

Verified structural facts:
- **No global host budget exists and the daemon never reads machine RAM**
  (zero `sysinfo`/`meminfo`/`_SC_PHYS_PAGES` calls in the tree). Four pool
  integers summing to 132 GiB are validated against nothing
  (`src/config.cpp:868-897`).
- **The LTX masters are mmap page-cache views charged as owned RAM**:
  `capture_file_to_host` with `ready=false` produces `from_blob` tensors
  over the mmap (`include/foxburrow/component_model.hpp:56-72`,
  `src/safetensors.cpp:314-333`; taken by `src/ltx_pipeline.cpp:692,1183` —
  live: 29 GiB of pool 2's 34.6 GiB "resident" is file-backed). The
  kernel can reclaim those pages at will, making the "HOST-MASTER RESTORE
  … no disk read" log line a lie under pressure — the restore
  major-faults the model back from disk at page granularity. The budget is
  wrong in both directions: page cache charged as spent, real anon
  pressure under-counted.
- **`ready_` is unbounded with no evictor**: keyed `key@dtype`, never
  erased, no size accessor (`src/safetensors.cpp:335-387`); the FileCache
  LRU that used to bound file lifetimes is deleted. Worst case
  (`ready=true` capture, `src/flux2_*`/zimage) holds a component **twice**
  in anon RAM.
- **Host `bad_alloc` bypasses all recovery**: `is_oom()` string-matches
  CUDA messages only (`src/gpu_runner.cpp:687-697`), so `std::bad_alloc`
  terminalizes the job with no reclaim, no requeue — already observed in
  production logs. `capture_module_to_host` has no failure path at all,
  and its zero-numel tripwire warns instead of throwing → silently
  incomplete masters.
- **The kernel's last line of defense targets us**: daemon `oom_score` 894
  (highest on the box), `oom_score_adj` untouched. Host exhaustion means
  the OOM-killer shoots the daemon.
- **Cross-domain coupling is unpriced in both directions**: host-pool
  eviction cascades into VRAM eviction (`src/model_cache.cpp:154-159`),
  and VRAM eviction pricing (`warm_bonus`, `src/scheduler.cpp:147-152`)
  unconditionally assumes a host master exists — pricing a disk+parse
  reload (one to two orders of magnitude dearer) as a PCIe copy.
  `materialise` silently falls to the disk loader when the master is gone
  (`component_model.hpp:295`), indistinguishable from a first load.
- **The documented NUMA affinity term does not exist**: `home_node` is
  captured (sometimes; module-captured masters hardcode −1) and consumed
  by nothing in the scheduler. One master serves every card, homed to
  whichever thread first touched it; node0 (62.6 GiB) starves long before
  node1 (189 GiB).

Design (same nouns, host domain):
- **A HostLedger with a global budget read from the machine**, holding all
  host Tenants: masters (with an honest `anon` vs `file-backed` class —
  file-backed masters are *reclaimable-by-kernel* and either get pinned
  into anon by policy or are priced as disk-speed, never charged as owned),
  the staging pool, `ready_` (absorbed into the TransferEngine as a
  bounded, evictable staging cache), bake scratch, and a measured
  process-overhead reserve.
- **Admission for host allocations**: populating a pool (e.g. H3's first
  load), capturing a master, or opening a bake reserves against the global
  budget; refusal falls back to streaming-from-disk *by decision*, not by
  OOM-killer.
- **The eviction market runs cross-domain**: evicting VRAM checks the
  master exists (or prices the disk reload honestly); evicting a host
  master checks its device copies' heat (never drop the master of a hot
  component); both sides use the one scorer.
- **Host failure is a first-class class**: `bad_alloc` and allocation-site
  failures map to a `host_capacity` outcome that reclaims (host eviction
  market) and retries before failing a job; `oom_score_adj` set so the
  kernel prefers reaping something recoverable.
- **NUMA policy decided once**: masters homed to the node of their primary
  consumer card at capture; the scheduler's affinity term either
  implemented from `home_node` or the field and its false documentation
  deleted (I5 — no ghost mechanisms).

### 5.8 Defragmentation — planned, not suffered

With one extent tree and host masters for every resident Component, a
relocation is: reserve target extent → restore from master (or D2D move) →
swap tenant address under generation bump → release source. The Planner
schedules relocations on idle lanes/link like prefetch. Fixes the 6–41×
extent-vs-live-peak wander and lets region boundaries follow workload.

---

## 6. The verified defect ledger

Every entry verified in-tree on 2026-08-10. This is the complete list the
redesign must extinguish; each names the invariant that kills it.

### Eviction / accounting (→ I1, I3)
- **D1** Dead progress guard: `admissible_bytes()` cannot rise during the
  loop (slot spans return only via `reap_free_slots()` after it), so every
  planned victim is always taken. `src/cuda_allocator.cpp:126-129`, span
  facts at `src/cuda_arena.cpp:650-656` (release keeps span) and
  `:1017-1019` (reap frees it).
- **D2** `freed_est` never credited: `take(v, 0)` in the allocate-miss ladder
  ⇒ fallback wave always runs ⇒ a 264 MiB ask can strip the card.
  `src/cuda_allocator.cpp:319-336`.
- **D3** `admissible_bytes()` = sum over two bands; blind to released slots,
  pending frees, contiguity. `src/cuda_arena.cpp:1859-1870`.
- **D4** Contiguity never consulted by reclaim: `largest_free_block()`
  exists (`include/foxburrow/cuda_arena.hpp:215-225`), unused; measured
  1,400 MiB "free" refusing 1,153 MiB ×32 in 1 s.
- **D5** `settle_pending()` structurally 0: slot evictions produce no
  deferred frees (`record_use`/`deallocate` early-return for slot spans,
  `src/cuda_arena.cpp:1641-1646`, `:1766-1771`); band frees were already
  waited on by the failed `allocate()` step 4 (`:1572-1623`); drain is
  non-blocking front-only (`:1712-1715`); and the log prints `settled=0`
  even when never called (`src/cuda_allocator.cpp:344-354`).
- **D6** Largest-first victim selection, both stages.
  `src/cuda_arena.cpp:1076-1086`; fallback sort desc at
  `src/cuda_allocator.cpp:133-134`, `:330-331`.
- **D7** `evict_priority` / `idle_s` / `age_s` write-only: set by every
  family, never copied into snapshots, never read by selection.
  `src/residency.cpp:271-274`.
- **D8** `switch_cost` + `slot_tenant` + `slot_for` have zero callers;
  scheduler keeps a parallel model instead.
  `src/cuda_arena.cpp:1187-1294`; parallel model at
  `src/scheduler.cpp:939-962`, `:770-777`, `:199-211`.
- **D34** `evict_tenant`'s return discarded — a slot whose release fails
  keeps a stale tenant name, unreapable, while the module is already gone.
  `src/cuda_allocator.cpp:124`, `:322`.
- **D35** Unload hooks may decline (`holders_on > 0`) and callers assume
  success. `include/foxburrow/component_model.hpp:491-492`.
- **D28** Ring reclaim compiled out (`if (false)`,
  `src/cuda_arena.cpp:1528-1570`); `release_unused_rings()` orphaned
  (`:896-926`); rings evictable only via owner destructor.

### Admission / scheduling (→ I2, I4, I5)
- **D9** Byte gate disabled after wedging (`seatable_bytes()` frozen at a
  constant for 10 min — unresolved pin-lifetime bug); commitments carry
  bytes=0; **nothing bounds the sum of working sets**.
  `src/scheduler_driver.cpp:244-313`.
- **D10** Static constant cost tables, provenance mixed, one deliberately
  wrong 10×; measured half deleted as never-ran.
  `include/foxburrow/cost_model.hpp:43-322`, `:324-332`.
- **D11** Exact live peaks measured and discarded (`[fb-trace]`,
  `src/cuda_arena.cpp:243-300`); RTT diagnostic-only
  (`src/work_queue.cpp:737-745`).
- **D12** LTX activation ignores audio tokens
  (`include/foxburrow/ltx_pipeline.hpp:193` vs H3's correct handling at
  `src/stage_decomposers.cpp:2839-2842`).
- **D13** Resident-vs-streamed decided twice against different denominators
  (`src/stage_decomposers.cpp:2460-2469` vs
  `include/foxburrow/cost_model.hpp:165-171`).
- **D14** Advertisement uses the SDXL coefficient for every family
  (`src/dispatcher.cpp:2578`); `max_concurrent_for_capability` missing the
  running-subtraction that `total_for_capability` got (`:2143-2178` vs
  `:2341-2380`).
- **D16** LTX untiled-decode reachability vs whole-card ceiling ⇒ evict-loop
  livelock (`src/ltx_pipeline.cpp:1954-1975`).
- **D15** Structural stock fallthrough: arena carves ~97%, stock keeps
  ~600 MB, transients of 900–1,150 MiB land there and cannot succeed
  (`src/cuda_allocator.cpp:366-402`; carve at `:706-821`).
- Ghost fence: comment claims `admit_activation` re-checks downstream; it was
  deleted (`src/scheduler.cpp:826-831` vs
  `include/foxburrow/gpu.hpp:495-505`).

### Concurrency (→ I6, I7)
- **D17** One device-wide `Arena::mu_` (~45 entry points) holding O(n)
  `Band::free` rebuild (`src/cuda_arena.cpp:496-541`) and a
  `cudaEventRecord` per free (`:1804-1818`); 3 locks per alloc, 2 per free.
- **D18** Tracer enabled unconditionally in Own mode
  (`src/cuda_allocator.cpp:76`) contradicting its shadow-only header
  (`include/foxburrow/cuda_arena.hpp:1073`): a second device-wide mutex +
  hash mutation on every alloc/free, in production, by accident.
- **D19** ~40 device-wide syncs inside engines (list in §5.5).
- **D20** `PinnedStagingRing` single-writer-per-device assumption false at
  4 lanes (`include/foxburrow/pinned_staging.hpp:25-27`); a lane can
  `cudaEventSynchronize` on a peer's DMA.
- **D21** Global 2-permit loader gate serializes cold loads fleet-wide
  (`include/foxburrow/model_loader_gate.hpp`, ini `max_parallel_loads = 2`).
- **D27** Dual pin counters (row + slot) kept in step by convention;
  `band_pins_` written never read (`src/cuda_arena.cpp:1127`, `:1141-1143`);
  `TenancyPins::adopt` skips generation records so refill detection silently
  misses adopted (LoRA) pins (`src/residency.cpp:409-419`).
- **D31** Lane identity set only on the Stage branch
  (`src/gpu_runner.cpp:498`); tagger pool + Job branch alias lane 0.
- **D32** `stream_uses_` entries for ring addresses never erased
  (`src/cuda_arena.cpp:1776` returns before the `:1780` erase path) —
  monotonic growth + per-alloc hash insert under `mu_`.
- **D33** `SharedModuleGuard` fences via one process-global mutex
  (`src/shared_module_guard.cpp:24`).

### Transfer / H2D (→ I3, I4)
- **D22** `SwitchBandwidthLedger` demand half (admit/release/envelope/
  worst-case share) fully written, zero callers
  (`include/foxburrow/bandwidth_ledger.hpp:21-143`).
- **D23** Only host-master restores feed bandwidth samples; streaming (the
  dominant H2D volume) feeds none
  (`include/foxburrow/component_model.hpp:~412-435`).
- **D24** Resident loads run on the lane's compute stream — no overlap
  (`include/foxburrow/module_load.hpp:213-216`, `src/weights.cpp:165-168`).
- **D25** No coalescing: one `copy_h2d` per named tensor
  (`src/weights.cpp:132-175`).
- **D26** Host-pool eviction has no reload-cost term
  (`src/model_cache.cpp:136-142`).
- **D29** `ContentKey` is path+size+mtime, not content — a re-copied
  identical file cold-loads (`src/content_key.cpp:18-25`). Acceptable,
  documented; revisit only if churn shows up in profiles.

### Total-control violations (→ I1; from the allocation-route audit)
- **D36** NVENC allocates driver-side VRAM the daemon cannot see or bound:
  raw `nvEncodeAPI` sessions (`src/video_encoder.cpp:405`), `cuMemAllocPitch`
  surfaces (`:372`), 4 bitstream buffers (`:514`), up to 6 concurrent
  sessions (`:286-294`), backed only by hardcoded guesses
  (`kNvencSessionFloor = 320 MiB`, `src/stage_decomposers.cpp:2600-2605`,
  `:2979-2984`) and the 3%-of-card carve reserve. A 5090 at 30,568/32,607
  MiB was measured refusing to open a session (`video_encoder.cpp:407-436`).
  Target: measure real session+surface costs per resolution into profiles;
  NVENC demand becomes part of the video stage's WorkingSet against the
  foreign fence.
  **MEASURED (2026-08-10, sucrose, 2,837 encode windows over 2.7 h of real
  prod video, 50 ms nvidia-smi trace against `ltx_encode_video` stage
  boundaries):** the overwhelming majority of encode windows show ZERO
  driver-memory movement at MiB resolution; the one cleanly isolated window
  measured ~17–19 MiB released exactly at session close. **Marginal
  driver-side session cost at ~0.8 MP is bounded ≤ 20 MiB** — the 320 MiB
  `kNvencSessionFloor` is ~16× over. Input surfaces are torch-owned (NV12
  in place; NVENC reads our tensor directly), so the driver share is session
  state + DPB + bitstream buffers only. The REAL foreign-region risk is not
  the session but the STOCK CACHE hoarding the driver pool (measured on
  glucose: 12 MiB driver-free at session init while the arena had 16 GiB) —
  fixed by the encoder's release valve (emptyCache below 512 MiB driver-free
  before session open) + OOM-retriable encode. Keep the declared per-stage
  figure conservative (~32 MiB/session + per-pixel surface term) until hi-res
  H3 is measured; DPB scales with frame size.
- **D37** CUDA graph capture is live and unmodelled (see §11 item 5).
- **D38** `Lifetime::Bootstrap` is an unbounded escape hatch: every
  unbracketed thread (HTTP/asio taggers, upscalers, bgremover, VLM
  forwards, recovery probe, SchedulerDriver) defaults to Bootstrap
  (`src/cuda_arena.cpp:36`) and falls through the serve predicate
  (`src/cuda_allocator.cpp:209-215`). Target: lane/lifetime identity set at
  every CUDA-touching entry; an unbracketed device allocation asserts.
- **D39** Pinned host memory bypasses the interposer entirely: the staging
  ring (`src/pinned_staging.cpp:106`, 2 GiB/device) plus nine
  `.pin_memory()` sites (`src/ltx_dit.cpp:500,970,1248,1266`,
  `src/ltx_vae.cpp:410`, `src/gemma3_encoder.cpp:238,264,292`,
  `src/qwen3_encoder.cpp:459`) via torch's CachingHostAllocator, which
  retains segments forever. The claim at `src/main.cpp:1056-1064` that the
  ring is the only pinned memory is false. Dead-but-reachable:
  `SafetensorsFile::pin_host` would `cudaHostRegister` a whole model file
  (`src/safetensors.cpp:231`, zero callers). Target: host-pinned becomes a
  TransferEngine-owned budget.
- **D40** Pre-carve allocations permanently escape the arena and are
  charged as "reserve" rather than tracked: `vram_prewarm` handle scratch
  (`src/main.cpp:909-957`) and the Dispatcher ctor's eager tagger loads +
  warm forwards (`src/main.cpp:1147`, acknowledged `:1611-1614`) both run
  before `carve_all` (`:1598`), violating the Bootstrap-empty-at-carve
  contract (`include/foxburrow/cuda_arena.hpp:52`). Target: startup order
  moves carve before any model load; taggers load post-carve as ordinary
  Components.
- **D41** cuBLAS/cuBLASLt workspace grants (256 MiB,
  `src/main.cpp:1512-1513`) exceed the arena's workspace band (≤128 MiB,
  `:1483`) — guaranteed band miss into the shared middle; and on
  unbracketed threads the workspace allocation lands in stock. Also:
  `raw_alloc`/`raw_alloc_with_stream` forwarded to stock (`src/cuda_allocator.cpp:451-467`);
  16 MiB raw recovery probe post-carve (`src/gpu.cpp:865-866`); NVSHMEM
  linked but inert (`CMakeLists.txt:128-136`) — refuse initialization.

### Host memory domain (→ I1, I2, I3; full narrative in §5.7)
- **D42** No global host budget; daemon never reads machine RAM; pool
  integers validated against nothing (`src/config.cpp:868-897`).
- **D43** File-backed (mmap) masters charged as owned RAM; "no disk read"
  restore guarantee false under reclaim pressure
  (`include/foxburrow/component_model.hpp:56-72`,
  `src/safetensors.cpp:314-333`, `src/ltx_pipeline.cpp:692,1183`).
- **D44** `ready_` unbounded, unaccounted, no evictor since the FileCache
  deletion (`src/safetensors.cpp:335-387`); `ready=true` captures hold
  components twice.
- **D45** Host `bad_alloc` not classified as OOM → bypasses every recovery
  ladder, no reclaim, no requeue (`src/gpu_runner.cpp:687-697`); observed
  in production. `capture_module_to_host` throw discards a completed GPU
  load (`include/foxburrow/weights.hpp:144-184`); zero-numel tripwire
  warns → silently incomplete masters (`:163-176`).
- **D46** VRAM eviction pricing assumes a host master exists
  (`src/scheduler.cpp:147-152`); master presence never checked; master-miss
  cold loads indistinguishable from first loads
  (`component_model.hpp:295`). Dangling reference to deleted
  `eviction_planner::estimate_reload_ms` (`src/scheduler.cpp:44`).
- **D47** Host-pool eviction silently cascades into VRAM unloads
  (`src/model_cache.cpp:154-159`); `would_overflow()` has zero callers
  (`include/foxburrow/model_cache.hpp:77-81`); `reserve_host()` protects
  SDXL only (`src/sdxl_components.cpp:410`); masters with
  `host_bytes()==0` are immortal to the byte evictor
  (`src/model_cache.cpp:131`).
- **D48** Host-pool eviction has no reload-cost term (supersedes D26's
  note): `priority × age_rank` only (`src/model_cache.cpp:136-142`).
- **D49** NUMA affinity term documented but nonexistent; `home_node`
  unconsumed; module-captured masters hardcode −1
  (`include/foxburrow/weights.hpp:149`, `include/foxburrow/safetensors.hpp:101-105`);
  one master serves every card from whichever node first touched it.
- **D50** `oom_score` 894 (highest on box), `oom_score_adj` untouched; no
  `mlock`/`madvise` strategy; the OOM-killer's first target is the daemon.

### Failure surfaces & lifecycle (from the edge audit)
- **D51** No device-loss teardown anywhere: `go_offline` frees/retires
  nothing (`src/gpu.cpp:711-737`); carve un-freeable
  (`src/cuda_arena.cpp:1321,1383`); three independent offline authorities
  share only an atomic (`src/gpu_runner.cpp:1012`,
  `src/pinned_staging.cpp:57`, `src/gpu.cpp:872`); sticky faults are
  wire-classified as `ParamInvalid` before `GpuFault`
  (`include/foxburrow/events.hpp:128-144`), so clients never learn a
  device died.
- **D52** `drain_pending_locked_` treats any non-`NotReady` event error as
  retired and releases the block — corruption-by-recycling on a poisoned
  context (`src/cuda_arena.cpp:1717-1719`).
- **D53** `Worker::Health::Quarantined` is written nowhere, read in 15
  places — all dead guards; `/status` always says healthy
  (`include/foxburrow/dispatcher.hpp:427`, deleted body at
  `src/dispatcher.cpp:1974-1979`). Delete or make the Ledger the single
  authority.
- **D54** `reap_stalled`'s gap regime force-fails any admitted job parked
  >300 s between stages (`src/work_queue.cpp:936-943`) — a
  reservation-queued stage would be reaped as stuck, classified Retryable,
  re-claimed by the bot, and run twice (nothing interrupts a runner
  mid-stage). Reservation waiting needs its own watchdog regime with its
  own liveness stamp.
- **D55** Video stages under-reserve by design: `expected_vram_cost`
  declares the post-tiling cost, not the peak
  (`src/stage_decomposers.cpp:2532-2545`, `:2890-2898`) — an exact-grant
  reservation is wrong for every video decode. The Plan's tiling decision
  (§5.2) must set the reservation to the *planned* execution's true peak,
  with an explicit in-stage escalation path if the tiler deviates.
- **D56** `shared_ev_map()` never erases entries: unbounded growth, one
  leaked CUDA event per evicted component, and an address-reuse ABA that
  hands a fresh component a dead tenant's writer fence and active count
  (`src/shared_module_guard.cpp:30-33`, `:116-121`). Priced eviction makes
  this hot; tenant-retire must forget module events.
- **D57** `restart_burrow.sh` polls context teardown on `tail -1` — the
  last GPU only; on a multi-GPU box `carve_all` can measure a
  still-draining predecessor and permanently under-size arenas
  (`bin/restart_burrow.sh:50-54`, `src/cuda_allocator.cpp:733-737`).
- **D58** Nothing validates `[defaults] cuda_alloc_conf`: an operator can
  set `expandable_segments:True` today and the daemon applies it
  (`src/main.cpp:445-447`) despite the documented cross-GPU corruption
  (`src/main.cpp:114-121`). Add a hard guard.
- **D59** No SIGTERM drain, by explicit decision (`src/main.cpp:1864-1881`);
  the last restart killed 5 in-flight jobs. Recovery is bot-side lease +
  epoch fence only (`src/http_server.cpp:110-119`, `:1571-1589`). A
  graceful drain (stop admitting, finish or checkpoint in-flight, then
  exit) becomes cheap once reservations exist and is a P4 deliverable.
- **D60** Misc leaks/staleness: `event_pool_` events never destroyed
  (`src/cuda_arena.cpp:1658-1672`); staging `poisoned` set never cleared so
  a recovered card's second fault is swallowed
  (`src/pinned_staging.cpp:41-47`); the deleted fragmentation watchdog
  documents that "unreclaimable memory" telemetry inverts under a single
  carve (`src/gpu_runner.cpp:1039-1072`) — a new drift alarm must not
  reproduce it.
- **D61** LoRA semantics the Ledger must encode: `clear_loras_all()`
  deliberately does not free the physical factors — accounting and bytes
  decoupled (`src/sdxl_component_owner.cpp:179-205`); clean and baked
  UNets share one host master — do not double-charge
  (`src/sdxl_components.cpp:190-197`); both GPU-bake sites size staging
  from `g.available_bytes()` (`src/sdxl_components.cpp:222-233`,
  `src/anima_pipeline.cpp:623-631`) — the reservation redesign changes
  that number's meaning and must define it (it becomes "this stage's
  granted headroom").

### The pin-lifetime bug, resolved (→ I1, I5; narratives in §11.1)

**FIXED AND VALIDATED 2026-08-10** on the live daemon (run40.log), commits
`483f7d4` (D62), `0fd70ee` (D63), `25d298f` (D64), `bd9dc0c` (pin-landed
refinement). Validation, all through `wsgen.py` per §10 doctrine: clean →
LoRA-bake → concurrent-displacement sequence; the baked slot read `pins=0`
after its stage (was frozen ≥1 forever), and its later eviction logged
`1 tenant(s) evicted, 4898 MiB of slot span returned` — the full span,
where the bug's signature was `0 MiB`. Zero firings of the new tripwires
(unpin-NO-ROW, forget-grew-pins, refill-detector) across 16 jobs incl. 6-way
concurrency. First run also caught a benign-case flaw in my own tripwire:
guards recorded pins that never landed (stale tokens are a normal hand-in),
fixed by `pin()` returning whether it landed and guards recording only
landed pins — that is `bd9dc0c`.

- **D62** `rename_tenant` changes a slot's name without moving `pins_`;
  pin/unpin resolve by name → deterministic permanent slot pin on the
  LoRA-bake path (`src/cuda_arena.cpp:1155-1161`,
  `src/sdxl_components.cpp:258-268`, pin-before-load ordering at
  `src/pipeline.cpp:1319-1323`). *Fix:* `CardResidency::rename_tenant`
  renames the row in place keeping token+pins; arena rename merges
  `band_pins_`; bake site renames both layers, so `register_model`
  replaces the renamed row instead of minting a duplicate.
- **D63** `forget()` erases a row without re-checking `pins` after the
  unlocked hook window (`src/residency.cpp:153`); `pin()` ignores
  `retiring` (`:306-318`); `unpin` returns early when the row is gone,
  never reaching the arena (`:326`) → stuck slot pin under 4-lane
  concurrency. *Fix:* `pin()` refuses retiring rows; `forget()` re-checks
  pins post-hook (guard, provably unreachable now); missing-row unpin is
  a loud tripwire instead of a silent return.
- **D64** The refill detector is dead: `TenancyPins::operator=` doesn't
  move `gens_` (`include/foxburrow/residency.hpp:236-241`) and every
  stage guard is move-assigned; `adopt` also skips generations
  (`src/residency.cpp:409-419`). *Fix:* `gens_` travels on move and
  `adopt` snapshots the generation, so the `PINNED TENANT WAS REFILLED`
  check is live in every stage guard.
- **D65** `plan_fill` allows a refill into a *pinned* slot when the tenant
  name matches (`src/cuda_arena.cpp:768`) — the LoRA bake rewrites weights
  a peer's pin protects (black-render class, independent of the wedge).
- **D66** Policy pins don't reach `policy_pins_`: `Gpu::pin_model` pins
  with `policy=false` (`src/gpu.cpp:690-693`, `src/residency.cpp:317`), so
  `max_admissible_bytes` ignores permanently-pinned taggers/upscalers;
  `adopt` skips the policy pin when the row pre-exists
  (`src/residency.cpp:90-96`); the "MiB of slot span returned" metric
  reports slot reap only, so healthy band-backed evictions read as
  failures (`src/cuda_allocator.cpp:187-190`) — the false trail that led
  to `settle_pending`.
- **D67** No idle eviction exists: every reclaim entry point is downstream
  of an admitted stage (complete list verified — `src/gpu.cpp:341,397`,
  `src/sdxl_component_owner.cpp:922`, allocate-miss, refill forget,
  OOM teardown). Admission gates over current holdings therefore latch;
  the Planner must own an idle-eviction/housekeeping path.

### Stale documentation in headers (fix as touched)
- **D30** `settle_pending` header says "BLOCKING, deliberately"
  (`include/foxburrow/cuda_arena.hpp:749-768`) — impl non-blocking since
  `5ea4f0f`. `release_unused_rings` doc advertises disabled behavior
  (`:706-714`). Tracer "shadow-only" claim (`:1073`).

---

## 7. Historical incidents — the tripwire museum

Every one of these was a real production corruption or wedge. The redesign
keeps every tripwire that caught them, and the replay harness (§9) encodes
each as a regression test. When touching related code, re-read the cited
narrative first.

| Incident | Cause | Where documented |
|---|---|---|
| Black 3,129-byte PNG at HTTP 200, 3-of-4 interleaved | ring reclaimed while cached module's tensors pointed into it | `src/cuda_allocator.cpp:145-169`, `src/cuda_arena.cpp:1528-1549` |
| All-NaN latent → black render | free returned to any stream while copy in flight (no stream affinity / dropped `recordStream`) | `src/cuda_allocator.cpp:222-267`, `:536-556` |
| Rainbow noise, no error | OOM teardown keep-set matched request labels, not component labels; freed the running stage's own weights | `src/gpu_runner.cpp:776-840` |
| Stage RTT 119 s for 2.7 s of work | device-wide sync at stage boundary waited on all peers | `src/gpu_runner.cpp:503-544` |
| Load throughput 0.32 vs 4.98 GiB/s | device-wide sync on the load path | `include/foxburrow/component_model.hpp:311-348` |
| Burrow wedge: 883 deferrals, 0 stages, 10 min | byte gate deferred against a frozen figure (pin leak) | `src/scheduler_driver.cpp:272-297` |
| Wrong DiT outputs under concurrency | two lanes raced cuBLAS's unlocked workspace map | `src/gpu_runner.cpp:212-235` |
| 2 s H2D became 83 s | `FADV_DONTNEED` dropped warm pages under the ready-tensor cache | `src/safetensors.cpp:369-382` |
| Black frames from streamed families | per-block slot claims: every block hashes identically, each claim overwrote live bytes | `include/foxburrow/module_load.hpp:74-97` |
| Cross-lane ring/slot fill corruption | fill state was a member, not thread-local | `src/cuda_arena.cpp:819-840`, `:941-964` |
| 5090 arena sized by fleet minimum stranded 21 GiB | per-fleet carve figure on a heterogeneous box | `src/cuda_allocator.cpp:720-733` |
| 1,058 OOMs with 9 GiB free in arena | flat 256 MiB out-of-arena reserve starved NVENC + context | `src/cuda_allocator.cpp:738-769` |
| LTX 0% completion, DiT loaded 19× in 7 min | stages declared keeps but never pinned nor made room | `src/gpu.cpp:310-343`, `src/stage_decomposers.cpp:2472-2496` |

Standing tripwires to preserve through every phase: NaN/black-image checks,
PNG-size floor, crash-log fatal handler, `PINNED TENANT WAS REFILLED UNDER A
LIVE STAGE` (`src/residency.cpp:435-445`), the cuBLAS warm-up serialization,
and the model-loader gate's re-entrancy (until each is subsumed by its
replacement).

---

## 8. What is kept, what is rewritten

### Kept / promoted (working machinery the redesign builds on)
- `FbCudaAllocator` binding layer (§5.1.1) — the interposition itself.
- Host-master capture/restore + pageable RAM pools + single-flight +
  reserve-pending accounting (`src/model_cache.cpp`, `src/weights.cpp`).
- Payload-hash identity (`sampled_payload`) and `ContentKey` subkind scheme.
- `demand_tracker` (heat), `PcieTopology` (link), `SwitchBandwidthLedger`
  (both halves — demand half finally consumed).
- Block-prefetch streaming shape: striped windows, copy-stream overlap,
  per-shape sizing, measured depth curves.
- Queue-derived reconciliation pattern (`scheduler_driver.cpp:926-965`).
- Occupancy generations (`residency.cpp:390-450`) — generalized.
- NUMA-local staging allocation; staging-ring stats.
- `switch_cost` displacement pricing — seed of the eviction scorer.
- The stage-bracket measurement points (they become Profiler feeds).
- Warm-bytes credit and layout-affinity dwell in placement.
- cuBLAS warm-up serialization; loader-gate re-entrancy discipline.

### Rewritten to conform / deleted with its disease
| Current | Disposition |
|---|---|
| `Arena` (bands/slots/rings, all of `src/cuda_arena.cpp` policy) | → `Ledger` (§5.1) |
| Both reclaim ladders (`src/cuda_allocator.cpp:99-364`) | → eviction market (§5.3) |
| `settle_pending` + deferred-free bookkeeping | → claimable-after ledger state |
| Stock fallback + OOM observer + runner OOM backstop + video preemption (`src/gpu_runner.cpp:726-989`) | deleted; I2 makes them unreachable; priority moves to admission |
| `seatable_bytes`, zero-byte commitments, accept-gate remnants (`AcceptGate` "write-only, fences nothing", `accept_gate.hpp:54-58`; `install_pin` reserves nothing, `:100-138`) | → `Reservation` (§4.7) |
| Static tables: `cost_model.hpp` constants, `kGateProfiles`, family keep-lists, `family_traits` keep-estimates | → StageProfile seeds (§4.6) |
| Dual pin counters, `band_pins_` | → single Tenant pin, audited |
| LTX/H3 hand-placement (`put_lin`/`load_block`), VAE tile selector's private eviction, LTX decode reachability | → Components/WorkingSets; tiling+eviction in the Plan |
| Two-place resident-vs-streamed decision | → one decision in the Plan |
| Always-on Tracer, write-only `[fb-trace]`/`[rtt]` | → Profiler with consumers |
| SDXL-coefficient advertisement | → Planner-derived, per family |
| Per-device single staging ring | → TransferEngine leases |
| Engine device-wide syncs (~40) | → stream-scoped |
| `Dispatcher` legacy worker layer (eager-load/VLM paths with device syncs, `src/dispatcher.cpp:294-385`) | conformed in P5; capability advertisement moves to Planner |

---

## 9. Build order — six phases

Ordering is by dependency, not risk. Each phase lands whole behind a
**per-card** config switch (the 4070 can run a phase ahead of the 5090),
coexisting with the old path until soaked. Every phase has measurable exit
criteria against §1.4 (or a freshly captured equivalent baseline — capture
one before starting each phase).

### P1 — Ledger + Profiler (shadow mode)
Build the extent tree with tagged allocations, contiguity queries,
claimable-after, eviction proofs, single pin authority with owner audit, the
foreign-fence watchdog (cheap: a `cudaMemGetInfo` reconcile on the NVML
probe thread), and the lock-free Profiler persisting StageProfiles to
`data/profiles/`. The old arena keeps serving; the Ledger **shadows** every
alloc/free/evict through the existing binding hooks and reconciles.

Deliverables:
1. Ledger core + unit tests (extent tree, contiguity, proofs, generations).
2. Shadow hook: every `FbCudaAllocator` mint/free double-entered; divergence
   between arena arithmetic and ledger arithmetic logged with full context.
3. Profiler: stage-bracket live peaks + durations + H2D bytes → persisted
   profiles; RTT rows become profile rows.
4. Foreign-fence watchdog + measured per-card bootstrap reserve.
5. Pin-owner audit running against production traffic — the freeze culprit
   is now KNOWN (D62–D64, §11.1); the audit runs as regression proof that
   the three mechanisms are extinct, not as a hunt. The audit's first
   companion commits are the surgical fixes for D62 (rename moves pins),
   D63 (retire re-checks pins; unpin always reaches the arena), and D64
   (gens_ moves with the guard) — small, independently testable, and they
   validate the pin model this whole design rests on.
6. **HostLedger instrumentation** (shadow, like the VRAM side): global
   budget read from the machine; every host consumer tagged (masters with
   anon/file-backed class, staging, `ready_`, bake scratch); refault and
   swap counters sampled into the Profiler so host pressure is a measured
   input, not a surprise. `bad_alloc` classified as `host_capacity`
   (D45's misclassification fixed here — it is small and load-bearing).

Exit: 24 h of production with zero unexplained shadow divergence (both
domains); profiles populated for every stage kind seen; the pin-leak
question answered with a named cause; host accounting reconciles against
`/proc` ground truth.

### P2 — Planner + Reservations (daemon) + bot conformance (B1–B6)

**MILESTONE 2026-08-10 ~11:30 — the OOM storm is dead on glucose.** Dense
prod-mix soak (14 jobs, 4-parallel, 15 SDXL checkpoints + anima + LTX video
incl. the 2048² hires tail): **14/14 complete, 0 allocator OOMs, 0 arena
misses, 0 shadow divergences, 0 corruption tripwires, 30/30 gated
admissions granted.** Baseline this morning was ~1,800 OOMs/19 min. The
decisive fixes beyond the earlier entries: the all-events settle escalation
in allocate step 4 (head-only sync freed one block per stream; the deficit
spanned dozens), and the H3 cross-lane handle release (stages hop lanes;
each lane's pipeline held its own handle to the shared 14.7 GiB Qwen3VL
master, making every eviction decline silently — found in minutes by the
new owner-object VRAM map). H3 now completes RESIDENT (33 s, same as
streamed, sage=true required) — policy honored. The VRAM map itself
(owner-approved): every extent named off its live owner object, job-tagged
scratch, stage progress readable, on every OOM/wont_fit and via
/api/v1/vram.

**Progress 2026-08-10.** The bot B-list is COMPLETE (B1 52f2544, B2
addb7c8, B3 d96033e, B4 7eea579, B5 ea71e28; B6 verified — the free
formula survives reservations iff the Planner reports reservation-held
GPUs as NOT idle, now a hard obligation). Daemon-side: the refusal
vocabulary is live (retry_after_ms on transient refusals; wont_fit_forever
on structural — dormant against pre-B5 bots, which pre-filter pixels),
D57 and D58 landed. Three BRIDGE mitigations restored video service on
glucose ahead of the Planner (each is subsumed by P2/P3 proper): the LTX
untiled ceiling now uses achievable-after-eviction, carve bands are sized
per card (carve_all was handing Arena::carve the shared request — only
capacity survived via the Span), and the decode tiles when eviction
demonstrably fails to clear the untiled room instead of entering the
OOM-requeue loop. Validated end-to-end: the 768×448×121f LTX job that
livelocked since run38 completes, healthy output, zero shadow
divergences.
Admission, placement, placement-form, and tiling decisions from profiles +
reservations; queue-derived reconciliation; Planner-derived advertisement;
Ledger becomes authoritative for allocation (stock fallback off, per card).
The refusal vocabulary (`wont_fit_now` + `retry_after_ms` /
`wont_fit_forever` + reason) lands daemon-side, and the makefoxsrv B-list
(§5.6) lands with it — B1 (unknown-code backoff) and B3 (else-burrow
cooldown) BEFORE any new daemon code is emitted; B2/B4/B5 in the same
release. Contract freezes (lane names, `pixel_limits` keys, 8 s ACK,
`slots.idle` semantics, `active_jobs[]` completeness) verified by a
contract test that replays recorded `welcome`/`status_update`/claim
exchanges.

P2 additionally lands the lifecycle prerequisites the reservation system
depends on: a **reservation-wait watchdog regime** in `reap_stalled` (D54 —
a job parked awaiting a grant stamps liveness and is bounded by queue
depth, not the 300 s gap clock); **video reservations sized to the planned
execution's peak** (D55); the `cuda_alloc_conf` hard guard (D58); and the
`restart_burrow.sh` all-GPUs teardown poll (D57).

**D54 SATISFIED BY CONSTRUCTION (verified 2026-08-10):** the authority
gate waits inside a RUNNING stage, whose reap bound is
`max(kStallRunningStageFloor = 1800 s, 5× observed p95)` — never the
300 s gap clock — and the gate wait is bounded at 120 s, a 15× margin.
A job whose first stage is gate-parked also reads as running (the wait
happens inside `stage.run`). Re-verify if either bound changes.
**D55 SATISFIED via profiled reservations (2026-08-10):** every reserve
asks for `max(declared, measured p95)` and the eviction ask uses the
same figure, so a post-tiling under-declaration is corrected the moment
one measured sample exists (H3/LTX rows now populate from completed
runs). Residual: the first-ever geometry on a fresh burrow still trusts
the declared figure — that is §11.4's cold-start seeding, P2-Planner
proper. D57 and D58 landed same day.

Exit: zero stock-allocator OOMs over 24 h; zero granted-reservation
allocation misses; LTX livelock class extinct (no evict-loop signatures in
the log); advertisement and admission answer from the same arithmetic;
**zero hot-loop re-offers** (a refused job is not re-offered to the refusing
burrow before its ETA or cooldown expires); **zero user-visible
cancellations caused by capacity refusals** while other burrows remain
eligible; structurally-unfittable jobs get an honest terminal message within
one dispatch sweep, not 180 s of silence; **zero watchdog reaps of
reservation-queued jobs**.

### P3 — Eviction market + TransferEngine

**Authoritative churn baseline (queue_stages, 7 days to 2026-08-10):**
650,132 EVICT stages fleet-wide — ~3,870 evictions/hour, avg 94 ms each —
against 509,853 DENOISE_BASE. Roughly one eviction per denoise: the fleet
re-buys its working set continuously. This is the number the ≥5× exit
criterion is measured against. Same window: hires = 29% of denoises
(146,204/509,853), BAKE_LORA rides 29% of jobs (145,982), tiled decode
outnumbers untiled 7:1 (611,897 vs 85,706), video DIT_SAMPLE = 44,039
(~260/hour).
Priced minimal-cover eviction on card and host pools; per-lane copy streams;
coalesced uploads; staging leases; bandwidth admission (wire the demand
half); universal calibration.

Exit: reload bytes/hour under saturating mixed load ≥ 5× lower than
baseline; no eviction of a tenant hotter than the components of the stage it
was evicted for; transfer ETAs within ±25% of actual (calibration check).

### P4 — Concurrency hardening + lifecycle
Lane transient heaps; event reaper (no driver calls under shared locks);
generation-based shared-module fencing (retiring `shared_ev_map` and its
ABA hazard, D56); lane identity at every CUDA entry; Tracer deleted;
engine sync sweep (the ~40 sites in §5.5). Plus the lifecycle work that
needs the Ledger's total knowledge: `abandon_device()` (D51/D52) with a
single offline authority, and the graceful SIGTERM drain (D59).

Exit: zero device-wide syncs in steady state (interposer-asserted);
allocator fast-path p99 < 1 µs (bench); 4-lane 5090 aggregate throughput
≥ 3.5× single-lane on the mixed suite; no lock held across any driver call
(wrapper-asserted in debug).

### P5 — Family conformance
LTX, H3, Z-Image, Flux2, Anima, SDXL, VAEs, taggers, upscalers, VLM,
bgremovers all express Components/WorkingSets and obey Plans; hand-placement
and private eviction deleted; `Dispatcher` legacy paths conformed.

Exit: grep-provable — no engine file calls an allocation, eviction, sync, or
placement primitive outside the abstract interfaces; the streamed families
render byte-identical outputs vs P4 (golden-image check on fixed seeds).

### FUTURE (owner directive 2026-08-11): shared-GPU machines

Some fleet machines run OTHER GPU work outside the burrow engine. Two
tiers:

- **Small cohabitants (Plex NVENC/NVDEC etc.): ALREADY SERVED.** Set
  `fb_arena_reserve_mib` (the reserve floor; carve takes
  max(floor, 3%, measured-ctx + 512 MiB)) to leave the cohabitant a
  couple of GB outside the carve. The fence, watchdog and admission
  arithmetic all hold unchanged — the reserve is simply larger.
- **Heavyweight cohabitants: a real dynamic-alloc mode, later.** Design
  honestly when built — dynamic mode surrenders the foreign fence's
  guarantees (no fixed reserve, driver-pool competition returns, the
  [FOREIGN DRIFT] watchdog's arithmetic no longer closes), so it is a
  second mode with its own admission story, not a flag on the carve.

### STATUS LEDGER (2026-08-10, binding — nothing below the MUST list is optional)

**FINISHED (live, unconditional, verdict-gated on glucose):**
- Ledger authority: map, slot pins/occupancy/generation, transient
  placement (LaneHeap §5.5), ring arithmetic (RingModel). Transition
  flags DELETED (fb_map_source/fb_tracer/fb_alloc_source/fb_slot_pins).
- Eviction market (§5.3) as the only card-displacement policy.
- abandon_device quiesce sequence, demonstrated live.
- GrantUnwind leak closure (both reserve sites); grant-exclusion
  placement gate (§5.2 priority-at-admission miniature).
- [stock-oom]/pending_free forensics; window_verdict as the flip gate
  (12 hard gates); saturation-event taxonomy recorded.
- Ring binding proven on real zimage streaming (run172/175).

**MUST BE FINISHED (in order; none may be dropped):**
1. DONE (1dde76f): shadow_unsettled_bytes(dev) — freed-but-unsettled
   measurement via the settle-notify hook. (Strict settle-time led
   mirroring was tried and REVERTED same-hour: the arena's evict paths
   return bytes without a deallocate settle, so a waiting shadow
   double-books — run176 measured 24 unknown-frees/4 overlaps in
   minutes. The placer discounts by the scalar instead.)
2. DONE (2a e075103, 2b 5dc69cb, 2c 5496127, slot-authority deletion
   f1d8c84, search deletion 081d419, settle-truth rebuild e3ee538 per
   SETTLE_TRUTH_REBUILD.md): serve = Band::place + claim_at under one
   lock (claimability is the band's constitutional question); the led
   keeps admission (settle-discounted) and naming. run197 measured
   ZERO OOM/dead/miss/divergence/NaN across the gate — better than
   the pre-deletion baseline, every deletion intact.
3. DONE: measured bootstrap reserve (d3d6b5d — max(floor, 3%%, carve-time
   measured ctx + 512 MiB); dev=1 fence grew 292 MiB, the margin runs
   168-170 lacked); NVENC session floor 320→32 MiB per measurement
   (2da7d0a); foreign-fence watchdog [FOREIGN DRIFT] reconcile
   (be54138); D37 capture-window Transient→Pool promotion (39a1714).
4. §5.2 planner — VERIFIED substantially live (2026-08-11 audit):
   E[t] placement IS the existing value_8term scorer (scheduler.cpp
   ~1198: affinity + capability-scaled speed + eviction setup +
   pcie/input transfer + queue-wait spill + keeper protect, signed-ms
   argmax); per-family advertisement (D14) IS
   planner_measured_feasible_pixels folded with the formula per card
   (dispatcher.cpp:2663); priority classes LIVE (780b49e). TRUE
   Whole-queue CLASS ordering LIVE (9a1c0bf: the accept sweep
   considers the ready snapshot video-class-first — the same order the
   book's pump grants, so the two authorities see the queue
   identically; serving clean on run182). Lookahead AUDITED
   (2026-08-11): within-job load-ahead EXISTS — decomposers insert
   Prep-role cpu_load stages (disk read/parse in the bounded off-GPU
   lane ahead of the GPU chain, stage_decomposers.cpp:434-480) and the
   block prefetcher covers streaming. CROSS-JOB audit
   (2026-08-11): queued jobs' Prep-role load stages dispatch in the
   bounded off-GPU lane while earlier jobs' GPU stages wait — the
   parse already overlaps other jobs' compute. ITEM 4 COMPLETE: every
   §5.2 bullet has a live mechanism (admission w/ settle-discount,
   E[t] argmax, form-once, priced tiling, within+cross-job lookahead,
   measured advertisement, priority classes, whole-queue class order).
   Post-plan polish only: full job_value_ms tick ordering; a codified
   producer registry.
   HONEST SLOTS SUPERSESSION (2026-08-11, see
   .claude/plans/reactive-skipping-truffle.md): prod traffic proved the
   per-capability count advertisement (D14) cannot meet the owner's
   requirements (advertise only what admission grants; ≤2s wait then
   bounce; no starvation). REPLACED by wire v2 slot-groups —
   Dispatcher::slot_groups() advertises one accept-gated opening per
   card whose caps are the families whose typical footprint fits live
   book headroom; the 2s gate now BOUNCES (ErrorClass::Capacity) instead
   of a legacy-net fallthrough; a 500ms hold-down + AIMD learner
   ([slot-learn]) correct over/under-promises from measured bounces; bot
   demand hints drive a drain rule ([slot-drain]) so a starving family
   is never left queued while a capable card churns other work. The old
   per-cap `slots` object stays emitted ALONGSIDE slots_v2 until the
   fleet consumes v2; then the legacy path (build_slots_json per-family
   entries, bot BurrowFreeSlots* overloads) is deleted. This makes
   job_value_ms tick-ordering moot: the BOT holds the queue now, so
   whole-queue value ordering is the bot's dispatch sort, not the
   burrow's — CLOSED on the burrow side.
   2d UNBLOCK NOTE: the 'fleet on flags first' precondition is
   OBSOLETE — the flags are deleted, no fb_alloc_source=arena box can
   exist. 2d's gate is now ONLY clean placer windows (run183 PASS,
   run184 banking); execute the deletions when 2-3 consecutive PASS
   windows stand under the settle-discounted gate.
5. DONE (ba92be8): host-pool eviction score carries restore cost —
   prio x age_rank x log2(1 + bytes/64MiB).
6. DONE: §5.4 TransferEngine — D24 (42f41cb: load_into rides a pool
   copy stream) + D25 (c37114e: small tensors pack into 32 MiB slabs,
   one H2D + device-side scatter). MEASURED on run183: 4.9 GB UNet
   (1680 tensors) loads in 1427 ms vs 1871-2253 ms direct — ~25%
   faster, zero missing/mismatched, clean render.
7. §10 replay harness — FIRST VERSION LIVE (b9df349,
   tools/replay_harness.cpp, default build target): trace-file +
   synthetic prod-mix replay against the REAL book+ledger at ~50000x
   realtime; GRANT-LEAK / OVER-ADMISSION / PRIORITY-CLASSES /
   0-SETTLED frozen as named regressions; conservation invariants.
   Finding RESOLVED same-session (book exonerated, 221,891 checks).
   REAL-TRACE EXPORT DONE: tools/trace_from_runlog.py exports run-log
   stage records (real arrivals/concurrency/durations); run170 — the
   saturation-storm log with three dead jobs — replays 207/207
   complete, zero deadline misses: the class-ordered admission absorbs
   what the live racing admission dropped. ITEM 7 COMPLETE (per-stage
   DB peak export is a refinement, not a gap).
(Item 8 removed from this ledger by owner directive 2026-08-11:
   rollout beyond this box is out of the plan's scope.)

### P6 — Demolition
Old arena policy, ladders, backstops, byte-gate remnants, tracer, static
tables, and every P1–P4 config switch removed. One path.

Exit: acceptance suite (§10) green for one production week.

**P6 state (2026-08-10, measured — glucose runs the end-state stack):**
- UNCONDITIONAL since 2026-08-10 (flags DELETED, not just defaulted):
  ledger map (Tracer rendering branch deleted), Tracer per-op
  accounting off at startup, LaneHeap the only lane-transient path
  (Band lane-serve deleted), all three slot reads Ledger-authoritative
  on ONE unified key space. fb_map_source / fb_tracer /
  fb_alloc_source / fb_slot_pins no longer exist; fleet INIs naming
  them load unchanged (unknown keys ignored), so the next fleet
  rollout is out of scope. Orphan sweep: map-ab comparator
  (tautology), slot_report, Tracer::address_map deleted. First full
  verdict on the demolition build: all twelve gates PASS (run175).
  REMAINING in P6: slot-struct deletion + arena placement search
  (step d — needs Ledger-as-placer with the settle-discount from the
  saturation taxonomy below).
- ABSORBED semantically: slot refills mirror as wholesale
  retire_tenant + full tombstoning, scored WHOLESALE-EXACT live.
- RING BINDING DONE (2026-08-10, run172): RingSlot's inline cursor
  deleted; RingModel — the twin that scored 3072/0 against it — IS
  the arithmetic. Proven on real zimage streaming (deny-line lift,
  z-image-turbo-fp8-e4m3fn): rings minted 3-deep at 337/345 MiB,
  two renders through the same rings (second reused, no re-mint),
  zero NaN, zero ENTRY EXHAUSTED. The [ring-ab] probe retired with
  the cursor it checked.
- GATES: place-ab, peak-ab, map-ab (persistence-filtered), slot-ab,
  derive-ab (×3), alloc-outcomes (+ledger_would_fit, want_peak),
  laneheap serve score — all self-scoring in the daemon log;
  `bin/window_verdict.sh` encodes the flip criteria as one exit code
  (first live run: PASS, all gates green).
- DELETIONS remain window-gated by this plan's own doctrine: Band
  after the LaneHeap window, slot machinery/arena after the
  derived-state window, both judged by window_verdict; the deletion
  commits also require the FLEET on the flags first (removing the
  arena path breaks `fb_alloc_source=arena` boxes).
- (Rollout beyond this box removed from scope by owner directive
  2026-08-11.)
- SATURATION-EVENT TAXONOMY (2026-08-10 soaks, runs 167–170; the live
  motivation for §5.2 priority classes, each with [stock-oom]
  forensics):
  1. *Driver-starved under video grant* — video + concurrent
     checkpoint loads pack a card to single-digit driver-free MiB;
     in-flight SDXL transients (144–160 MiB asks) OOM against an
     arena largest-run of ~20 MiB while the ledger claims GiB
     (parked frees behind running kernels + band-boundary
     coalescing). Repeats ~once per saturation window. Worst case:
     job ws-205935-763622213631048 stalled unplaceable ≥30 s,
     destroyed by video preemption on dev 1, re-ran on gpu 3 into
     the same storm, died non-retriable on attempt 2 — user-visible
     failure. Retriable video stages recover in place; non-retriable
     denoise (inputs consumed) is the casualty class.
  2. *Transient peak vs momentary fragmentation* — 1153 MiB VAE
     decode refused; 2151 MiB run servable 20 ms later; decode's
     tile ladder absorbed it (tile=96, job delivered).
  - MEASURED at real events: settle-before-stock rescues ZERO — the
    parked frees at true saturation instants are event-UNREADY
    (kernels still running), confirming settle_pending's
    refuted-hypothesis note at this call site too. The [settle-rescue]
    block self-deletes per its contract if it stays at zero.
  - `pending_free` on [alloc-outcomes] decomposes the
    ledger-vs-arena contiguity gap: dynamic component = unsettled
    frees (converges to EXACT agreement when queue drains); static
    component = band-boundary coalescing (the ledger models the
    post-Band-deletion geometry, so it disappears with the bands).
    A future Ledger-as-placer must discount unsettled frees or it
    re-creates these OOMs by admission.

---

## 10. Verification

- **Replay harness**: job traces from **prod `queue_stages`** (per-stage
  fleet-wide records with model, gpu, ms timings — §1.4) plus run logs for
  the allocator-level detail, replayed against a mock-kernel executor —
  ledger/planner logic exercised at 1000× real time, no GPUs, against the
  *real* workload mix of a 30.9 M-job history and three burrow
  topologies (1-card, 2-card split-lane, 9-card heterogeneous). Every §7
  incident and every §6 defect becomes a named regression test (the
  264 MiB strip, the 0-settled loop, the LTX livelock, the seatable
  freeze, the advertisement double-dispatch, the ring-alias corruption…).
- **Load & correctness doctrine (owner-mandated).** Every end-to-end test
  drives the daemon **through the WebSocket API exactly as the bot does** —
  `~/dev/tmp/wsgen.py` is the sanctioned harness (its own docstring: "the
  ONLY sanctioned test path: no CLI entrypoints, no binary self-tests";
  video rides `claim`, not `submit_*`). **Never** test via env vars,
  binary self-tests, or special command-line parameters — a test that
  doesn't enter through the bot's door isn't testing the system the bot
  uses. Existing harnesses to keep and extend: `scripts/regression.sh`,
  `scripts/stress_allocator.sh`, `scripts/test_parallel_gen.sh`,
  `scripts/soak/` (incl. `determinism_check.py`).
  - **Dense simulated prod load**: job mixes drawn from the prod
    `queue`/`queue_stages` distributions (§1.4) — real model popularity,
    size/hires mix, video share — driven at saturation so all lanes run
    parallel GPU ops, **with LTX and H3 video jobs running concurrently
    with SDXL/anima image work**: the co-residency patterns that break
    the engine are the test, not an afterthought.
  - **Correctness checks on every output**: fixed-seed golden references
    with hash comparison where the path is deterministic; statistical
    checks otherwise. Flawless 1:1 reproduction is NOT required — the
    red-flag standard is obvious corruption: **black or near-black
    frames, solid-color output, NaN/Inf anywhere in the tensor path,
    anomalously tiny output files, or gross deviation from reference.
    Any red flag stops the line and gets investigated — never rerun
    until green.** (History justifies this: every silent-corruption
    incident in §7 shipped a valid-looking HTTP 200.)
  - **Video-specific checks**: decode the produced clips and inspect
    frames — per-frame luma variance (black-frame detector), NaN scans,
    frame-to-frame delta sanity (frozen/torn clip detector), and audio
    stream presence for audio-video jobs.
- **Invariant asserts** (debug + soak builds): every byte attributed (I1);
  every allocation inside its stage's reservation (I2) — an excess is a
  named fault carrying the stage and profile row, which is exactly the
  signal that retrains the profile; no driver call under a shared lock (I6,
  wrapper instrumentation); no device sync (I7, interposer).
- **Acceptance (P6 exit)**, over one production week: zero allocator OOMs;
  zero memory-failed stages; SDXL p95 RTT within budget under saturating
  load; reload volume within 10% of plan-optimal; no black-image tripwire
  hits; idle-VRAM under load < 5% per card.

---

## 11. Open questions (resolve during P1, record answers here)

1. **RESOLVED 2026-08-10 — the pin-lifetime bug is three verified
   mechanisms, all live in the tree** (full narratives in D62–D66):
   - **Structural latch:** `seatable_bytes()` cannot rise on its own —
     band-backed residency (H3/LTX/VAE, the video card's majority) is
     invisible to it (`src/cuda_arena.cpp:1872-1888`), and **no eviction
     path exists outside an admitted stage** (no janitor, no idle sweep —
     every reclaim entry point is downstream of admission). Refusing
     admission freezes the card byte-for-byte, which is why the figure was
     *constant*, not merely non-increasing. Any admission gate over
     current-holdings is a latch until idle eviction exists.
   - **Deterministic pin orphan:** `rename_tenant` (LoRA-bake path,
     `src/sdxl_components.cpp:258-268`) changes the slot's name without
     moving `pins_` (`src/cuda_arena.cpp:1155-1161`); the stage pinned
     under the old name, unpin resolves by name and misses. Slot pinned
     forever; ~4,989 MiB — exactly one SDXL UNet slot — vanishes from
     every accounting view, and every later "evict" of it logs
     `1 tenant(s) evicted, 0 MiB of slot span returned`. No race needed.
   - **Race erase:** `forget()` drops the lock for the unload hook, then
     erases the row without re-checking `pins` (`src/residency.cpp:153`),
     while `pin()` has no `retiring` check; a peer lane that pinned during
     the hook window then finds the row gone at unpin and returns before
     ever reaching the arena (`src/residency.cpp:326`). Slot pin stuck.
   - **And the detector built to catch all this is dead:**
     `TenancyPins::operator=` fails to move `gens_`
     (`include/foxburrow/residency.hpp:236-241`) and every stage guard in
     the daemon is move-assigned, so the `PINNED TENANT WAS REFILLED`
     check can never fire.
   The Ledger design absorbs the fixes natively: pins key on tenant
   identity that renames cannot invalidate; retire re-checks pins under
   one lock; unpin caches its target at pin time and always reaches the
   ledger; the Planner schedules idle eviction so gates cannot latch.
   P1's audit still runs — as regression proof, not as a hunt.
2. **Region elasticity**: live relocation only, or re-carve on an idle card?
   Decide from P1 shadow data on how often workload shape actually shifts.
3. **Reservation granularity for atomic multi-stage jobs** (video): max
   stage, sum, or staged escalation with guaranteed next-stage credit.
   Decide from replayed traces — sum starves co-residents, max reintroduces
   mid-job misses.
4. **Profile cold start**: seed-formula floor + conservatism margin decaying
   with sample count; tune the schedule on replay so first-of-a-kind
   geometries neither OOM nor reserve half a card.
5. **Graph capture — REQUIRED design item, not optional.** The earlier
   assumption that graphs are unused is FALSE: `src/ltx_dit.cpp:1572`
   captures with `at::cuda::CUDAGraph` on a pool stream inside a stage
   bracket, so the arena serves the capture's allocations as ordinary
   transients while `beginAllocateToPool`/`endAllocateToPool`/`releasePool`
   are blind pass-throughs to stock (`src/cuda_allocator.cpp:578-599`) that
   own none of it. `src/tagger_cache.cpp:100-118` uses a private
   `at::cuda::MemPool` with the same split-brain. The Ledger must model
   capture pools natively: graph-private extents with graph lifetime,
   released on `releasePool`, never treated as stage-boundary-resettable
   transients. Design this in P1, migrate the two call sites in P2/P5.

---

## 12. Glossary of legacy vocabulary (for reading old code and commits)

- **arena** — the current per-card allocator policy (`src/cuda_arena.cpp`):
  one big carve subdivided into bands. Replaced by the Ledger.
- **carve** — the startup `cudaMalloc` taking ~97% of a card
  (`src/cuda_allocator.cpp:706-821`), subdivided into bands.
- **band** — a fixed sub-range of the carve with one lifetime class:
  `weights`, `middle`, `ws` (workspace), `job`, `pool`, plus 4× per-lane
  transient bands. Sized at carve from fleet-minimum proportions.
- **middle** — the largest band; transients grow from one end ("High"),
  weighty lifetimes from the other ("Low").
- **slot** — an address-stable extent for one weight layout (keyed by layout
  hash); refill = memcpy over the same bytes, no alloc. Slot-backed tenants
  load via `allocate_storage_on`.
- **band-backed tenant** — a component whose tensors were hand-placed into
  bands (LTX/H3/VAEs), invisible to slot-based reclaim; the split this plan
  abolishes.
- **ring** — a striped stable extent for streamed blocks (one per block
  shape, depth × entry); block k always lands on stripe k mod depth.
- **tenant** — a named occupant (string `"<checkpoint>.<component>"`); the
  unit of pinning/eviction. Plan §4.4 promotes it to the single accounting
  unit.
- **lifetime** — thread-local allocation tag routing to a band: Transient /
  Job / Workspace / Pool / Weights / Ring / Bootstrap
  (`src/cuda_arena.cpp:36-44`).
- **lane** — one execution context on a card; the 5090 has 4, the 4070 has 1
  (`devices: cuda:0, cuda:1, cuda:1, cuda:1, cuda:1` in startup logs means
  lane→device mapping, not five cards).
- **admissible_bytes / seatable_bytes / max_admissible_bytes** — three
  different "how much fits" sums, none contiguity-aware; see D3/D9.
- **make_room / plan_reclaim / reap_free_slots / settle_pending** — the
  reclaim ladder verbs; see D1–D6.
- **stage reserve** — `reserve_stage_run`/`reserve_for_stage`
  (`src/gpu.cpp:301-425`): make_room + pin at stage entry; the order
  (room **before** pin) is load-bearing.
- **host master** — the CPU-RAM captured copy of a loaded component; makes
  eviction cost an H2D instead of disk+parse.
- **burrow** — this daemon/host as a unit of capacity the bot dispatches to.
- **bake** — a checkpoint with LoRAs merged; shares its base's pool by rule.
- **fb-trace / rtt** — the write-only telemetry lines; become Profiler feeds.
- **stock** — libtorch's native CUDACachingAllocator, currently the fallback
  (`fallback_`), target: init-only.
