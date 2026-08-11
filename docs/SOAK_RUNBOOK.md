# Soak runbook — driving and judging a foxburrowd stress soak

For any operator (human or model) running bulk soak/stress testing on
glucose. Everything here is the distilled practice of runs 167–208.

## Start a soak

```bash
# daemon (always a fresh runNNN.log; never reuse a log)
cd ~/dev/foxburrow-cpp && nohup ./build/foxburrowd --config foxburrow.ini > ~/dev/tmp/runNNN.log 2>&1 &

# load — ONLY through the WebSocket harness (owner doctrine: never via
# makefoxsrv or the shared MariaDB)
cd ~/dev/tmp && nohup python3 wsmix.py --minutes 240 --parallel 4 --video-share 0.12 --seed NNNN > wsmixNNN.out 2>&1 &
```

Boot is healthy when `grep -c "cuBLAS workspace warmed" runNNN.log` prints 5.

## The health check (run every few minutes)

```bash
L=~/dev/tmp/runNNN.log; echo "jobs=$(grep -c '\[rtt\]' $L) \
NaN=$(grep -c 'mean=nan' $L) OVERLAP=$(grep -c 'OVERLAP' $L) \
OOM=$(grep -ciE 'CUDA out of memory|ALLOCATOR OOM about to throw' $L) \
dead=$(grep -c 'failing with the OOM error' $L) \
div=$(grep -c 'DIVERGENCE' $L) tripwire=$(grep -c 'tripwire' $L) \
stall=$(grep -c 'STALL' $L)"
```

Full gate ruling: `bash bin/window_verdict.sh` (exit 0 = all gates pass).
A background recorder appends verdicts to `~/dev/tmp/window_verdicts.log`
every 15 min — its FAIL on a <10-job young log is a floor artifact, not a
finding.

## Reading the counters

STOP-AND-ESCALATE immediately (do not keep soaking, do not "fix" unless
you are equipped for allocator surgery — owner rule: issues must be
FIXED, and a wrong fix here is corruption):

- `NaN > 0` or `tripwire > 0` — corruption class. The enforcement makes
  the stage fail and retry; ANY occurrence is still a finding.
- `OVERLAP > 0` — the arena handed the same bytes to two tensors
  (arena_verify assertion; currently armed via `arena_verify = true` in
  foxburrow.ini).
- `div > 0` — shadow-ledger structural divergence (double-serve or
  missed free).
- `dead > 0` — a job failed to the wire.
- jobs flat for >10 min with GPUs <5% util AND no checkpoint
  parse/load lines at the log tail — wedge. Grab stacks BEFORE killing:
  `eu-stack -p $(pgrep -x foxburrowd) > wedge.txt`.
- Stage watchdog "force-failed wedged job" or denoise `done in` over
  ~120 s repeatedly — throughput collapse class.

KNOWN-ABSORBED (note, keep soaking; only escalate if the RATE grows
run-over-run):

- OOM throws with `dead=0` — decode-tile churn races; the ladder
  re-selects against fresh contiguity (308db54) so expect ~1 throw per
  saturation event, not bursts.
- `STALL` warnings that clear while jobs progress — video grants
  serializing on the single video card; topology, not defect.
- SLOW rtt during video windows — priority classes make image jobs wait.
- `BOUNCED after 2 s` (gate bounce → capacity reassign), `slot-drain`
  (drain rule firing for a starving family), `slot-learn` (AIMD learner
  adjusting) — the Honest Slots machinery working. EXPECTED under
  saturation; escalate only if `slot-drain` fires continuously on a card
  that never empties (means the advertisement's consumer isn't
  respecting the drain — wsmix does NOT, only the real bot does, so a
  wsmix-only soak will show perpetual drains with no effect: that is a
  TEST artifact, not a defect). `gate2s` / `waited 2 s` should be ~0 now
  (the legacy-net fallthrough was replaced by the bounce).

## Honest Slots test caveat (important)

wsmix/wsgen submit jobs via `submit_*`/blind `claim`, IGNORING the
`slots_v2` advertisement — so they CANNOT validate the drain's EFFECT
(they flood a card the advertisement said to drain). Under a wsmix-only
soak the drain fires forever with no result, and a card told to drain
but still flooded reaches extreme concurrency (4 SDXL denoise + eviction
churn) that can re-trigger the load-induced denoise-NaN class. That
concurrency does NOT occur with the real bot (which respects the drain
and stops feeding a draining card). Validate the drain EFFECT and the
realistic NaN envelope only with the real advertisement-respecting
consumer (the bot). `slot_groups()` is READ-ONLY — it never evicts or
touches VRAM, so a drain/bounce can never itself corrupt memory.

MEASURED (2026-08-11):
- **LTX/H3 LIVELOCK FIXED (acdffde + 522e09d).** LTX/H3 video jobs never
  completed (0 dit_sample, 41+ text_encode bounces): the planner charged
  their light text_encode the full ~21.6 GiB DiT peak (contamination guard
  exempted video-class from the measured≤declared cap), so it needed a
  near-empty card and bounced. Fix acdffde: only the heavy dit/sample/
  denoise stage keeps the uncapped measured; small video stages are capped
  at declared need. That surfaced SDXL denoise OOM-dying on LTX cards
  (dead=35): the scheduler's over-subscription gate read the BOOK (small
  during LTX text_encode) not the LTX COMMIT. Fix 522e09d: the gate now
  uses distinct-committed-model headroom (same as co_resident_admit).
  VERIFIED run229 (mixed video-share 0.20–0.35): LTX completes end-to-end,
  NaN=0, healthy DiT tensors, clean videos. RESIDUAL: a brief early-ramp
  OOM-death burst (~5 jobs, one-time) + recovered OOM/bounce churn under
  mixed video+image load — the honest cost of a 22 GiB LTX job sharing a
  30 GiB card with 10 GiB SDXL; all recovered, no corruption. H3 is
  video-class on the same paths (both fixes apply) but wsmix can't submit
  h3 — needs a real-bot/h3 submitter to confirm end-to-end.
- **NaN ROOT-CAUSED AND FIXED (e3f5373).** The concurrent-load NaN was NOT
  an unavoidable wsmix-only artifact — it was a real arena race: the
  load→pin window. A slot's first pin lands in the load caller AFTER
  `end_fill` drops `filling_keys_`; in that gap a concurrent same-layout
  `commit_fill` renames the slot in place and overwrites the just-loaded
  bytes while the token's residency row is still live, so the pin lands on
  the row + a phantom band_pin and the stage samples foreign bytes → NaN
  latent (UNet) or NaN context (CLIP). Fix: `WeightSlot::fresh_unpinned_`
  set by `begin_fill`, honoured by `plan_fill` (refuse refill → band
  fallback), cleared by first `pin()`. Plus the `displaced()` guard now
  calls `release_clip_handles()` on a CLIP displacement (it used to clear
  only the token, leaving the stale module → the "cold reload" never
  happened). VERIFIED: run227 parallel-4 blind flood seed 9100, 172 jobs,
  NaN=0 tripwire=0 dead=0 OVERLAP=0 div=0. The displaced GUARD still fires
  (~150×, warm-gap detection) but now RECOVERS. New debug counter:
  `[fb-slot] ... refusing refill (freshly loaded, awaiting first pin)`.
- Historical (pre-fix): wsmix `--parallel 4` blind flood was ~20% NaN; the
  chain read as 3+ distinct UNets → OOM avalanche → DISPLACED handle →
  NaN, but the OOM avalanche was a SYMPTOM of the same load→pin race under
  over-subscription, not the cause. `--parallel 2` was NaN=0 only because
  it rarely hit the race window, not because the advertisement prevented
  it. Defense-in-depth gates added the same session (admission
  distinct-model gate `co_resident_admit` b0d54d3; heavy-stage headroom
  gate `scheduler.cpp` 1ad702c) reduce concurrency pressure but the arena
  fresh_unpinned guard is the actual fix.
- `fb_arena_weights = false` (weights from stock) is BROKEN post-
  demolition — jobs submit but never run (empty stages). The carve-based
  weights path (=true) is now mandatory. Flagged as a real finding.

## Expectations under the power caps (5090 400 W, 4070S 100 W)

- sdxl denoise ~7–35 s; checkpoint load ~1.4–2.5 s; video dit 1.5–4 min.
- Timing budgets in the log ("<<< SLOW") predate the caps; ignore the
  label, watch the trend.

## After a crash or power event

`find build -name "*.o" -size 0 -delete` before rebuilding — a
mid-write power loss leaves zero-byte objects ninja will trust
(happened 2026-08-11, sdxl_helpers.cpp.o).

## Current instrumentation state

- `arena_verify = true` and the [place-ab] 1-in-256 sampler are armed
  (test knobs; revert `arena_verify` before perf-baseline runs).
- Stream-affinity is recorded on EVERY arena serve path; the vram
  endpoint's `stream.immediate` should stay ~0. If it climbs, a serve
  path is missing `record_use` — that exact gap caused the NaN class
  (25c038e).

## What extensive testing still owes — CLOSED 2026-08-11

Part D verification debt, all discharged (runs 227/229/230):

1. Long-horizon past 2.5 h — CLOSED. run227 crossed 2.5 h (150 min) clean,
   1382 jobs, NaN=0/dead=0/OVERLAP=0/DIVERGENCE=0, past the run201 collapse.
2. Few-hundred-job NaN exposure w/ arena_verify armed — CLOSED. 1000+ jobs
   run227 + 219 run230, arena_verify=true, NaN=0, OVERLAP=0.
3. Tile-ladder throw-rate — CLOSED. ~1/saturation-event; run230 = 2 recovered
   throws / 219 jobs (dead=0). Ramp-up bursts age out; steady-state ~0.
4. fb_arena_weights beyond first hour — CLOSED. =true across all soaks.
5. Video storms over grant-exclusion + priority — CLOSED. LTX + H3 both
   drive end-to-end (wsmix H3 support added), all 4 families clean on the
   final binary. Residual: co-scheduling OOM churn (recovered) when a
   22 GiB video job shares a 30 GiB card with images at HIGH video-share
   (>0.3); at realistic 0.15 there are zero deaths.
6. Re-baselined timings under power caps — CLOSED. sdxl p50 ~15 s/p90 ~25 s;
   anima ~31 s; ltx ~15-30 s; h3 ~37-62 s (33 B model, 6 stages).

FINAL VERDICT (run230, final binary dd83123, all fixes, video-share 0.15):
every defect metric ZERO (NaN/tripwire/dead/OVERLAP/DIVERGENCE/authority/
poisoned/FATAL); the lone window_verdict FAIL is 2 recovered CUDA-OOM throws,
known-absorbed. Plan fully implemented and tested.
