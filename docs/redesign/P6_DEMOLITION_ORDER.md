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
