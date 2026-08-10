# Tracer → Ledger migration — consumer inventory (P4/P6 prerequisite)

Status: INVENTORY. The plan's endpoint is "Tracer deleted" (§9 P4 exit) with
the Profiler and the Ledger absorbing its consumers. This file lists what the
Tracer actually provides TODAY and where each consumer moves, so the deletion
is a sequence of consumer migrations, not a big-bang rewrite. Verify each row
against code before acting on it — code is the spec.

## What Tracer provides today (src/cuda_arena.cpp Tracer, ~21 touch points)

1. **Owner attribution** — LiveBlock{lane, lt, bytes, seq, owner-interned,
   obj weak_ptr<AllocOwner>}; thread-local AllocOwnerScope; name resolution
   live-object → interned string → EXPIRED_OWNER_LEAK.
   → Ledger: Tag already carries {tenant, lane, stream, lifetime}. Owner
   OBJECT pointers (the owner-approved map's "point at the REAL THING") need
   a Ledger-side extension: tenant registry rows gain weak_ptr<AllocOwner>.
   This is the largest semantic transfer and gates everything below.
2. **live_breakdown / address_map (MapExtent)** — the approved VRAM map
   (gpu.cpp vram_map_lines, log_vram_inventory, /vram REST + WS).
   → Ledger::occupancy() already answers extents+tags; map rendering moves to
   a Ledger walk once (1) lands. KEEP output format IDENTICAL — the owner
   approved this exact format ("Love it").
3. **Stage brackets** — TraceBracket tag=op_tag[job N]; [fb-trace] per-stage
   allocs/frees/interior/edge/live_peak/extent/trapped/residual lines; feeds
   StageProfiler live_peak (the planner's measured working sets!).
   → Profiler with consumers (plan table): per-lane ring buffers drained
   off-thread (§5.5), live_peak computed from Ledger generation deltas.
   MUST NOT lose journal continuity — profiles feed admission; a gap
   re-opens D14's cold start.
4. **on_free_range / slot-reap ghost accounting** — keeps the map honest
   across wholesale span reaps.
   → dies with Tracer once the map reads Ledger extents (Ledger frees are
   exact by construction).
5. **pending_spans** — pending_free rendering in the map.
   → Ledger claimable()/Parked state already models this.
6. **D18**: all of the above run under always-on mutexes in Own mode — the
   4-lane contention cost. The migration IS the D18 fix.

## Order of migration (each step shippable, soak-gated)

a. Ledger tenant rows gain owner object pointers (weak AllocOwner) + name
   resolution parity (EXPIRED_OWNER_LEAK semantics preserved).
b. vram_map_lines switches to Ledger occupancy walk behind a config flag
   ([defaults] fb_map_source = tracer|ledger), A/B-diffed in a soak: byte-for
   byte identical maps = flip default.
c. Stage live_peak from Ledger per-lane generation/watermark instead of
   Tracer bracket; A/B against journal rows for a soak (values within noise).
d. Tracer mutex paths become no-ops behind the same flag; delete after the
   24 h soak criterion passes on ledger source.

## Blockers / couplings

- Shadow-mode Ledger currently mirrors the ARENA's placements; authority over
  placement (P6) is NOT required for (a)-(c) — the mirror already has every
  extent. That is what makes this migration P4-startable.
- StageProfiler journal format must not change (fleet backport 356af6d
  consumes it; profile keys feed live admission).
- The eviction market's quote logging reads residency snapshots, not Tracer —
  unaffected.
