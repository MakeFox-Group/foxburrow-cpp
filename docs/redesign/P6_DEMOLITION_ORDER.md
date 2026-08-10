# P6 — arena demolition order (Ledger takes placement authority)

Status: INVENTORY/ORDER. Starts after Tracer→Ledger step d completes (map
flipped permanently, D18 mutexes retired). Code is the spec; verify each row.

## What the arena still owns that the Ledger only mirrors

1. **Placement choice** — bands (weights/middle/lanes/job/pool/workspace),
   grow directions, the placement ladder in allocate(). The shadow claims at
   arena-chosen offsets; P6 inverts this: Ledger::alloc() (best-fit today)
   gains the band/policy placement the plan §5.2 specifies, arena becomes a
   claim executor, then dies.
2. **Slots** — fixed per-layout weight spans with bump/refill/pin. Ledger has
   tenants+pins+generations (D62-D64 already keyed right); slot refill maps
   to claim-over-freed with mark_refilled. The in-place refill mirror in
   shadow_mint is the proof this mapping already works.
3. **Rings** — BlockPrefetcher spans. Same treatment as slots; owner-pinned
   Workspace lifetime.
4. **Event discipline** — pending frees per stream (park_free/settle already
   model it; the reaper already drives settle_pending). The per-stream MPSC
   reaper of §5.5 replaces cudaEventRecord-under-mu_.
5. **Stock fallback** — dies with D15 (carve serves everything; the 8 MiB
   stock term measured in step c is the residue to eliminate, not keep).

## Order (each shippable behind the same shadow-first pattern)

a. **Placement parity shadow**: Ledger computes its OWN placement for every
   mint (not claim-at-arena-offset) in a second pass; divergence = the two
   allocators disagree about WHERE. Gate: zero meaningful divergence (offsets
   may differ; fragmentation/contiguity metrics must not regress).
   MEASURED (2026-08-10, probes armed in shadow_mint): offset agreement is
   1% whole-carve-directional, 2.2% band-bounded — and Band::alloc is
   FREE-LIST-FIRST (bucketed best-fit over interior frees, 84.7% of frees
   are interior; bump is the fallback), so offset-parity is unreachable
   without reimplementing Band and is hereby the WRONG gate. The OUTCOME
   gate stands alone: the authority flip (b) compares fit rate, stock
   fallthrough count, fragmentation (extent/live ratio) and free_contiguous
   under identical load — the probes' offset ratio stays only as a
   curiosity metric.
b. **Authority flip behind config** (fb_alloc_source = arena|ledger): the
   allocate path asks the Ledger first, arena executes the returned extent as
   a claim. Arena's own search becomes dead code.
c. **Slot/ring absorption**: begin_fill/refill/release re-expressed as Ledger
   tenant ops; slot_report retired for occupancy().
d. **Arena file deletion**; Tracer already gone (step d). cuda_allocator
   keeps: carve/abandon lifecycle, CUDA glue, the Ledger binding.

## Invariants that must survive (the session's hard-won ones)

- Owner-object attribution + approved map format (owner directive).
- The eviction market (price_cover) as the only displacement policy.
- abandon_device sequence (quiesce → hook-less retire → unqueried discard).
- Stream-event park/settle discipline for every cross-stream free.
- The A/B gate pattern itself: every authority transfer ships shadow-first
  with a measurable agreement window before the flip.

## Lane transient heap — build blueprint (§5.5, sized by this session's data)

The measured facts that shape it: Band::alloc is free-list-first (84.7%
interior frees) with bump fallback; per-lane bands cost contiguity the
Ledger view doesn't pay (ledger free_contig exceeded arena max_contiguous
by 1.3-3GB under load); stock falls are pressure-peak small-fry that no
placer eliminates (ledger_would_fit=0 measured).

Shape:
- One `LaneHeap` per (device, lane): a Ledger-granted REGION (Weights-band
  arithmetic does NOT apply — the region is a Stage-lifetime tenant in the
  Ledger, so the map shows `lane<N>_heap=<size>` with the lane's live
  detail one level down).
- Inside the region: thread-local operation, zero shared locks (I6) —
  bucketed free lists (the measured 84.7% interior-reuse says buckets pay),
  bump tail, whole-region reset at the stage boundary the runner already
  brackets (TraceBracket dtor → today's drain path).
- Region size: start from the carve's current lane-band sizing (per-card
  block), grow by Ledger re-grant when a stage's transients exceed it
  (replaces today's middle-spill), shrink at reset when the profiler's
  p95 for the lane's traffic says so.
- Cross-stream frees: park on the region tenant's events (park_free), the
  reaper settles — same discipline, one authority.
- Migration: LaneHeap shadows first (per this doc's pattern), scored by
  the SAME outcome metrics ([alloc-outcomes]); flip per-lane behind
  fb_alloc_source once fit/fragmentation don't regress.

What this deletes when done: Band (both free-list and bump halves), the
per-lane band carve arithmetic, middle-spill routing, and the last
device-lock on the transient hot path (D18's remaining cousin).
