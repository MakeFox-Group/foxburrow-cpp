# Settle-truth rebuild — the last open engineering in the plan

The 2d deletions made the Ledger the placer. Five controlled experiments
then established that the shadow's free discipline cannot answer
placement correctly by mirroring alone. This document fixes the design
before any further code does.

## The measured record (all commits on main, all runs in ~/dev/tmp)

| run | shadow free discipline                     | result |
|-----|--------------------------------------------|--------|
| 176 | strict settle-time led frees               | 24 unknown-frees, 4 overlaps in minutes (evict paths return bytes with no per-address settle) |
| 186 | (death-time; searches deleted, lazy led)   | boot OOM cascade — led lazily minted on first serve, which no longer existed; fixed by eager init (4fc00a9) |
| 188–191 | death-time frees + hinted claims       | 848k hint-claim miss iterations: hints point into the death-to-settle window; claims refuse; ladder serves; OOM tail |
| 192 | park_free at death / settle on notify      | 224 OOM, 85 divergences, 5 dead in 8 jobs — span-shaped returns (slot reap, ring release) never settle |
| 194 | death-time + hint-side unsettled subtraction | hints starve during churn (settle_wait large); 289 OOM in 10 jobs |
| 195 | park + span-notify FORCE-FREEING live extents | CORRUPTION: 4 NaN + tripwire in 10 jobs — hints re-served bytes residual readers held. Pulled within minutes. |
| 196 | death-time frees, span notify bookkeeping-only (f045c76, CURRENT) | zero corruption, zero divergence; recoverable OOM rate + miss spin — the accepted interim |

## The root, precisely

Two truths live in two owners and neither alone can place:

- **Claimability truth** is the band's: a byte is servable when its block
  is freed (settled) band-side. The arena's byte-return paths are
  per-address (deallocate immediate/deferred → settle-notify: covered)
  AND span-shaped (slot reap, ring release, evict, heap reset: a span
  returns wholesale, with no per-extent event).
- **Naming truth** is the led's: tenants, lifetimes, owner audit,
  eviction pricing. The led learns frees at DataPtr death — earlier than
  claimability for deferred blocks, later than claimability for
  span-returns whose interior extents die after the span was re-served.

Every mirroring strategy fails on one side of that asymmetry:
settle-time waits for events that span-paths never emit; death-time
over-promises inside the settle window; force-reconciling the two at
span boundaries (run195) hands out bytes still being read.

## The design that follows from the data

**Split the question.** Placement asks claimability; only the band can
answer it. Naming asks identity; only the led can answer it. Stop making
one answer both.

- `Band::place(bytes, low) -> offset` — a NEW, small, lock-held method
  answering "where would a claim land RIGHT NOW": first-fit over the
  freed list + virgin gap, direction-aware. This is not the deleted
  search returning: it is O(buckets + 1) probe answering an offset, with
  claim_at still the only executor, and it is the arena answering the
  one question that is constitutionally its own. The led's
  peek_alloc_window remains for admission arithmetic (sums, contiguity
  classes) where the settle window is priced by the unsettled discount —
  already live at the gate.
- The place-hint hook then consults `Band::place` FIRST and the led's
  peek as the cross-check tripwire (disagreement = a named [place-ab]
  log, not a serve decision). Hints stop missing by construction because
  the answerer and the executor share one state under one lock.
- The led keeps death-time frees (the measured optimum for its role) and
  the settle_wait scalar keeps discounting admission.

This preserves every 2d deletion: no bucket best-fit search re-enters
the serve path as AUTHORITY — the led still governs admission and
naming; the band answers position, executes the claim, and the [place-ab]
tripwire scores the led's placement opinion for the day its free model
earns the seat.

## Step plan — EXECUTED 2026-08-11

1. DONE (e3ee538): `Band::place(bytes, low)`.
2. DONE (e3ee538): every serve rung asks place, claim_at executes,
   same lock.
3. MEASURED (run197): 10 jobs, ZERO OOM / dead / claim-miss /
   divergence / NaN / tripwire — better than the pre-deletion
   baseline. Windows banking under the verdict recorder.
4. DONE (c69445f): [place-ab] tripwire — the led's placement opinion
   sampled 1-in-256 against the band's, logged, never served.

## Convergence: the allocator's cost and fragmentation bills (runs 198-204)

Making the band the placer moved TWO properties the deleted search had
been carrying silently. Both were found by soak and closed forward:

| run | symptom | cause | fix |
|-----|---------|-------|-----|
| 198–200 | ready-pool stalls, 120 s gate timeouts on an idle card | `live_peak_carve` measures co-resident carve live, so text_encode "measured" 12.4 GiB vs 1.9 declared and book-filled the card | image-class measured ws capped at 3x declared (6acfe47); video keeps uncapped (D55) |
| 199 | same stalls under long video | uncapped settle-discount collapsed the admission budget for a video stage's whole runtime | discount capped at ¼ card (7825d2e) |
| 201 | denoise 79–568 s, watchdog-failed job | `Band::place` scanned every freed block in every bucket, and `rebuild_index_` ran O(blocks_) per free over a vector that only grew | first-fit (ddd81e6), then compaction when tombstones dominate (40642a0) |
| 202 | 65 OOM throws in 10 jobs, middle's largest run down to 450 MiB | pure first-fit fragments — best-fit was what kept runs whole | bounded best-fit, ≤32 candidates (4a03de5) |
| 203 | absorbed OOM bursts at saturation, 135+ jobs at the session's best throughput | decode tiles ~10 MiB short while gigabytes sat parked behind running kernels | death-door blocking settle for ≥256 MiB asks (08fb5d0) |
| 204 | — | — | 37+ jobs, ZERO OOM, zero dead, zero divergence, zero rescues needed |

The lesson worth keeping: a search that is deleted still has to have its
PROPERTIES re-implemented. Best-fit was fragmentation policy; the
per-free index rebuild was affordable only while the block vector was
bounded. Both were invisible until the thing that bounded them was gone.
