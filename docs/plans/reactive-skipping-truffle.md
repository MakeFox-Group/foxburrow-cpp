# Honest Slots: advertisement/admission redesign + old-plan remainder

## Context

Real prod traffic broke the burrow's admission story within minutes three
different ways (gate lockup, green video, bounced jobs), and the owner has
issued binding requirements that the current per-capability slot-count
advertisement cannot meet:

1. Advertise only what admission will actually grant — if another job
   can't fit, don't say it can.
2. Nothing may hold work in a wait queue longer than ~2 seconds.
3. A job that can't execute within that timeout is sent BACK to the bot
   for reassignment, with our availability updated first (≈500 ms
   hold-down) so it doesn't boomerang.
4. A learning layer tunes the advertisement over time: never leave work
   on the table, never let GPUs sit unsaturated, never let work rot in a
   burrow while other burrows starve.
5. Advertisement becomes SLOT-OBJECTS, not per-capability counts:
   "1 slot available: [sdxl, anima, ltx, h3]" — aggregated as
   `{count, caps[]}` groups when sets are identical (maltose: "8 slots:
   [sdxl, anima]"). A card reveals ONE slot beyond its committed work,
   always — the next slot appears only after an accept (accept-gated
   reveal). Full wire redesign is allowed; makefoxsrv is updated in
   lockstep; no prod compatibility needed.
6. Starvation fix (owner-ratified): the bot sends per-family DEMAND
   HINTS (queued depths); the burrow DRAINS a capable card toward a
   starving family (stops revealing other-family slots on it) only when
   that family is actually waiting.

Both codebases were mapped by exploration agents; findings below are
file:line-accurate as of HEAD (foxburrow-cpp 6573201+, bot 73a2c49).

## Part A — Wire protocol v2 (both repos, lockstep)

New `slots` shape in welcome + status_update + /api/v1/status
(daemon: `build_slots_json`, src/http_server.cpp:218; consumers at
:2052, :3811, :5172):

```json
"slots": [ {"count": 2, "caps": ["sdxl","anima","upscale","bgremove"]},
           {"count": 1, "caps": ["sdxl","anima","ltx","h3","upscale","bgremove"]} ],
"tag_slots": 1
```

- Each group = `count` independent admission promises, each honoring one
  job from `caps`. `tag` stays separate (bot derives HasActiveTagger
  from it; FoxBurrowWorker.cs:1818).
- New bot→daemon message `demand` (send on queue-depth change, throttled
  ~1 s): `{"type":"demand","families":{"ltx":3,"sdxl":12}}`.
- New daemon ErrorClass `Capacity` (include/foxburrow/events.hpp:~40 +
  to_string; classification rule for the bounce message inserted BEFORE
  the `cuda` catch-all at events.hpp:146). Bot already speaks the
  `capacity` wire string (ErrorClass.cs:46-57) and treats it cap-exempt
  with a ≥5 s per-(job,burrow) reassignment cooldown
  (FoxQueue.cs:2425-2443 → NoteCapacityRefusal) — no bot change needed
  for bounce semantics beyond keeping that path.

## Part B — Daemon (foxburrow-cpp)

### B1. Slot-group builder (replaces build_slots_json's per-cap table)
New `Dispatcher::slot_groups()` consumed by http_server:
- Per card (same worker filter as total_for_capability,
  dispatcher.cpp:2337-2346): `committed = Gpu::committed_jobs().size()`
  (gpu.hpp:248; commits added at scheduler_driver.cpp:311, reconciled at
  :962). **Advertised openings = 1 if committed < effective_lane_cap
  else 0** — the accept-gated reveal in stateless form (idle card shows
  1; each accept raises `committed`, and the NEXT status frame shows the
  next slot if it fits).
- The opening's `caps` = capabilities passing ALL of: card capability +
  deny lists (`gpu_allows_op` of the family's defining stage,
  FamilyTraits at family_traits.hpp:37-53); per-type/group caps not
  exhausted (`max_parallel_for` + kVideoFamilies group,
  scheduler_driver.cpp:190-243 logic); **book headroom fits the
  family**: `planner_headroom(dev) ≥ family_ws(family)` — new helpers in
  planner_shadow.{hpp,cpp} exposing the discounted ceiling−granted and
  `profiled_working_set` (currently file-static at
  planner_shadow.cpp:69; replicate both guards from :154-183 — residue
  drop and the 3×-declared contamination cap); **drain rule** (B4) not
  vetoing; **hold-down** (B3) not active for that family.
- Aggregate identical cap-sets into `{count, caps}`.
- Empty caps ⇒ omit the group. `tag_slots` = total_for_kind("tag").
- Cadence: add `JobAccepted`/`JobAssigned` to StatusBroadcaster's dirty
  triggers (http_server.cpp:5601-5801 list — they're missing today, so
  reveals would lag the 5 s heartbeat) with a ~250 ms debounce in the
  broadcaster loop (:2253) so accept bursts coalesce.

### B2. Gate timeout → bounce (replaces "legacy net" fallthrough)
planner_shadow.cpp:216-234 timeout branch: instead of falling through,
throw `capacity: no grant within 2s on cuda:N — reassign` (message must
avoid GpuFault substrings — see gpu_runner.cpp:1129 hazard; `is_oom()`
must not match it either). Propagation is the existing chain:
Stage::run → gpu_runner.cpp:1087 on_stage_failed →
work_queue.cpp:484-588 job-fail + classify → JobFailed wire frame with
`error_class:"capacity"` (http_server.cpp:5741-5768). The GrantUnwind
RAII at gpu.cpp:543 and sdxl_component_owner.cpp:1032 already release
the queued reservation on throw. Keep the legacy-net fallthrough ONLY
for `allow_wait=false` sites and for when fb_planner ≠ authority.
Bounced-job GPU state: the runner's existing failure path already
handles teardown; verify no pins leak (stage pins are RAII).

### B3. 500 ms hold-down
On a bounce, record `(device, family, until=now+500ms)`; slot_groups()
excludes that family from that device's caps until expiry. Purpose: the
refreshed advertisement reaches the bot before the bounced job could be
re-offered to us (bot's own ≥5 s cooldown covers the same job; the
hold-down covers OTHER queued jobs of the same family racing in).

### B4. Demand hints + drain rule
- http_server: handle `demand` message → store per-family depths with a
  ~5 s staleness expiry (`Dispatcher::set_demand()`).
- Drain rule in slot_groups(): if demand[F] > 0, no current group
  advertises F, and card C could serve F when idle (static capability +
  per-type cap), then C is DRAINING for F: C's opening advertises **only
  families that fit alongside the eventual F need**, which in practice
  means: if `planner_headroom(C) < family_ws(F)`, advertise NOTHING on C
  (let commits finish); once headroom fits F, the F-bearing slot
  appears. Multiple starving families: drain the smallest-capable card
  set first (only the 5090 can serve video here, so it drains; the
  4070S keeps eating sdxl).

### B5. AIMD learner ("300% intelligent", measured not guessed)
Per (device, family): reveal budget starts at the static answer.
- Every bounce of family F on device D ⇒ multiplicative decrease of D's
  effective headroom estimate for F (inflate `family_ws(F)` by ×1.5,
  decay back over ~10 min) — we over-promised; stop.
- Sustained (≥5 s) `demand[F]>0` while D idle and F not advertised and
  no drain in progress ⇒ additive recovery (deflate the inflation one
  step) — we under-promised; reclaim the work.
- Log every adjustment as `[slot-learn]` so the behavior is auditable;
  keep state in-memory (drift re-learns in minutes after restart).

### B6. Old-plan §5.2 remainder folded in (same subsystem, do here)
- Whole-queue value ordering: after this redesign the bot holds the
  queue, so `job_value_ms` tick-ordering inside the burrow shrinks to
  the class-order already live — mark CLOSED in the plan ledger with
  that rationale.
- Cross-job prefetch registry: when a `demand` hint names a family whose
  checkpoint isn't warm and a drain is underway, kick the existing
  cpu_load prep path for the likely model (bot can include top queued
  model labels in the demand hint — add `"models":["x","y"]` to the
  message) — this is the lookahead item, now demand-driven.

## Part C — Bot (makefoxsrv, ~/dev/bot) in lockstep

Change map from exploration (dependency order):
1. `ParseSlotsTable` FoxBurrowWorker.cs:1770 → parse the group list into
   a new `SlotGroup{Count, Caps[]}` model; `LaneStats`/`BurrowSlots`
   (FoxBurrowLedger.cs:20-32, FoxBurrowWorker.cs:98) replaced.
   `HasActiveTagger` from `tag_slots`.
2. `PublishLedger` (FoxBurrowWorker.cs:4016-4124) → snapshot carries the
   group list; `FreeSlots/SupportsLane/TryReserve/Release`
   (FoxBurrowLedger.cs:84-227) become group-aware: `SupportsFamily(f) =
   any group with f ∈ caps ∧ count>0`; `TryReserve(f)` decrements the
   best matching group (fewest-caps-first, so a video-capable slot isn't
   burned on sdxl when a narrower slot exists).
3. Dispatch filter/sort (FoxQueue.Dispatch.cs:157-166, 263, 314):
   `SupportsLane(lane)` + `FreeSlots(main_lane)>0` →
   `SupportsFamily(family)`; reserve/release via groups. Keep tier /
   warm ordering.
4. Demand hints: emit from the dispatch loop — per-family counts of
   RetryDate-eligible queued jobs + top model labels, throttled 1 s, to
   every connected burrow (`SendDemand` beside SendClaim,
   FoxBurrowWorker.cs:~3701).
5. Delete/stub the dead per-cap math: `BurrowFreeSlots*` overloads
   (FoxBurrowWorker.cs:666-758), FoxQueueScheduler.cs:435/457/493 dead
   gates, `EffSlots` (FoxQueue.cs:3423) → derive display from groups.
   Update the leak sites list (miner tag sum FoxModerationMiner.cs:83,
   status page FoxQueue.cs:3410-3456, vlm/caption lookups :1077,
   MaxConcurrentForKind :395, logs 2092/4111).
6. Fix two latent quirks while there: refresh capabilities on
   status_update (welcome-only today, :2031), and run PublishLedger on
   welcome too (:2078) so capacity doesn't lag to the first status.

## Part D — Old-plan remainder (verification debt, unchanged scope)

Carried from SOAK_RUNBOOK "what testing still owes": long-horizon churn
past 2.5 h (compaction boundary), few-hundred-job NaN exposure with
arena_verify armed, tile-ladder throw-rate under saturation,
fb_arena_weights extended soak, dozens of video storms, re-baselined
timings under power caps. These run CONCURRENTLY with Part A-C
development as monitored soaks (Sonnet shift agents per the runbook).
Future shared-GPU dynamic-alloc mode stays recorded in
BURROW_ENGINE_PLAN (not in this plan's scope).

## Sequencing

1. B2 bounce + new ErrorClass (daemon) — smallest, kills the worst
   failure mode; verify with wsmix (bounced jobs re-route or retry).
2. B1 slot-groups + wire v2 (daemon) with `slots_v2` field EMITTED
   ALONGSIDE the old `slots` for one commit, then C1-C3 (bot) consuming
   v2, then delete old `slots` both sides. Test bot on glucose is the
   integration target (owner sanctioned restarts).
3. B3 hold-down + B4 demand/drain (daemon) + C4 (bot demand emission).
4. B5 learner; B6/C5/C6 cleanups.
5. Part D soaks continuously; runbook updated with new counters
   ([slot-learn], bounce rate, drain events).

## Verification

- Unit: replay_harness gains a slot-group regression (advertise→accept→
  reveal sequence against the book; bounce path returns Capacity).
- Integration on glucose: restart test makefoxsrv (sanctioned) against
  the new daemon; drive wsmix mixed load; assert via logs: no job waits
  >2 s at the gate (grep gate waits), bounces classified `capacity` and
  re-dispatched elsewhere/later, slot counts in status frames never
  exceed what admission grants (zero co-residency refusals at accept —
  the "28-on-9" class), video jobs run under sustained sdxl pressure
  within one drain period (starvation test: wsmix sdxl-flood + one ltx
  job), GPUs stay saturated (util + rtt throughput vs run203 baseline).
- Monitored shifts watch [slot-learn]/bounce/drain counters; fix-as-
  they-arise rule applies.
