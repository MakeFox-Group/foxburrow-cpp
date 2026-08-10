# abandon_device — lane-quiesce design (D51/D52 completion)

Status: DESIGN, agreed prerequisites landed (D52 quarantine 5aca441, poison→offline
wire 2ff4d61). Implementation is the next P4 block. Code is authoritative; this
file records the ORDER and the reasons, not the API letter.

## Why quiesce must come first

Abandoning a carve while lanes still forward into it recreates the exact
corruption D52 closed: the teardown frees address ranges a live kernel or DMA is
touching. The D52 lesson generalizes — on a dying context, *never* reuse or free
bytes any in-flight work may reference until that work is provably off the card.

## Trigger

`Arena::poisoned_bytes() > 0` (the one unambiguous dying signal) OR an explicit
operator/admin request. The reaper already turns poison into
`Gpu::go_offline(announce=true)`; abandon is the SECOND stage, entered only
after quiesce completes.

## Sequence (all steps idempotent, each logged)

1. **Stop admissions.** Card offline (already done by the wire). Planner
   authority refuses new grants for the device; scheduler stops placing stages.
2. **Quiesce lanes.** For each lane on the device: wait for the current stage to
   reach its boundary (stage boundaries already sync the lane stream — D19), with
   a hard deadline (suggest 30 s, video 120 s). A stage that cannot finish on a
   poisoned context will error out through the existing retriable path; the
   deadline exists because a wedged kernel never returns. On deadline: mark the
   lane abandoned-dirty and proceed — the context is dying anyway, and the
   job is re-queued via the bot's oom_hard/structural vocabulary.
3. **Retire tenants (Ledger/residency).** For every resident tenant: run NO
   unload hooks that touch the device (no frees, no syncs — they would enqueue
   onto a dead context). Drop rows and host-side handles only; masters stay in
   the host pool (that is the point of the host masters — recovery is an H2D).
4. **Discard pending events WITHOUT querying.** cudaEventQuery on a poisoned
   context can hang or lie. Drop the handles; do not pool, do not destroy
   (context teardown reclaims). Zero pending_bytes_/poisoned_bytes_ under mu_.
5. **Invalidate the address table.** FbCudaAllocator's frozen table entries for
   the device flip to a poisoned sentinel: any late deallocate() answers
   "handled, dead" (never routes to a band, never falls to cudaFree).
6. **Free the carve, best-effort.** One cudaFree of the span, errors swallowed
   and logged. Then `carved_=false` behind an `abandoned_` flag so allocate()
   answers no-arena and diagnostics can tell "never carved" from "abandoned".
7. **Recovery probe.** Becomes a Ledger question (can_ever_fit on a re-carve),
   NOT the current raw 16 MiB cudaMalloc — which can never succeed while a
   full-card carve exists (plan §, D51). Re-carve + go_online is operator-gated.

## What is deliberately NOT here

- No attempt to salvage in-flight outputs from a poisoned device.
- No automatic re-carve: flapping hardware must not oscillate the fleet.
- Wan-style per-family teardown hooks: retirement is generic (host masters),
  families that need device-side goodbye work don't get it on a dead context.

## Test plan

Host-side: Ledger/arena abandon unit-tested in ledger_check (steps 4–6 are pure
state). Device-side: fault injection is impractical on healthy hardware — the
quiesce path gets a test hook (config `[debug] simulate_poison_device`) that
sets poisoned_bytes_ artificially on an idle device and asserts the full
sequence runs, admissions stop, and /status + WS announce the death.
