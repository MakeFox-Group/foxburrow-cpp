# Why maltose reloads SDXL UNets so often: research, 2026-10-28

Research only: nothing here is implemented. Two read-only investigations, one of the burrow's placement and
eviction, one of the bot's routing and cache map. Both are measured against the maltose burrow log (about
26 h, 30,861 denoise placements) and the prod bot log (about 5.2 days). The replay simulator and scratch
files are outside the repo (`/tmp/maltose_place/`, `/tmp/coldres/` on glucose).

## The facts

| Measure | Value |
|---|---|
| Cold base placements, by idle lanes (4+ / 2-3 / ≤1) | 60 % / 80 % / 89 % |
| UNet loads, maltose | 3.5 card-hours in 26 h, against 42.9 card-hours of denoise compute (about 8 %) |
| UNet load time | median 677 ms (p90 981); alone 656 ms, with 2 others in flight 829, with 3 others 956 |
| Distinct UNets per hour | 45-106, for 7 cards that hold one UNet each |

**Why base placements went cold:**

| Idle lanes | Warm hit | Model on no card | Warm only on a busy lane | Warm idle lane passed over |
|---|---|---|---|---|
| 4+ | 40 % | 47 % | 10 % | 2 % |
| 2-3 | 20 % | 57 % | 22 % | 1 % |
| ≤1 | 11 % | 60 % | 28 % | 0 % |

**Waiting for the busy warm lane rarely pays.** For 3,170 cold placements whose only warm copy was on a busy
lane, that lane freed after a median 3.81 s (p25 1.4, p90 7.7). Only 16.9 % freed within one load time.
Going cold was the faster choice in most of these cases.

**The real limit is capacity.** A replay with perfect-foresight eviction cuts misses by only about 22 %.
Most misses are a model that is on no card at all, because 7 single-UNet cards serve 45-106 UNets an hour.

## Faults found

1. **Baked UNets have zero heat (bug, burrow).** Heat is recorded under the bare checkpoint name at claim
   (`http_server.cpp:3114-3118`, `work_queue.cpp:177-178`). Residency, placement and eviction use the
   `#bake=` label. Every baked UNet therefore looks cold and is evicted first:
   - 6,849 bake evictions had mean heat 0.083, against 7.57 for plain UNets;
   - `plantMilk_walnut#bake=b7f5…` was evicted 149 times at heat about 0.07.
2. **A job's next stage loses its own UNet.** 15 % of hires stages went cold:
   - 258 because the UNet was evicted in the ~1 s gap after its base stage;
   - 711 because the base lane was taken by another job's denoise;
   - 268 because it was taken by a light stage.

   Eviction does not see an in-flight job's upcoming stages (only the VAE stages declare their components).
3. **Eviction ignores future need.** Victim choice uses a 15-minute demand window and fixed constants
   (`B=0.6, F=0.8, keeper_floor=45000`, `heat_to_ms=2000`, 60 s half-life), not queued, forecast or
   in-flight demand. Evicted UNets were needed again within 5 s / 10 s / 30 s / 60 s in 13 / 21 / 42 / 56 %
   of cases. The keeper's "evict last" is only a placement bonus, and `eviction_tier.hpp` is unused.
4. **Bus contention is not priced.** `SwitchBandwidthLedger::admit` has no callers. Overlapped loads cost
   1,317 s in 26 h on the shared gen-3 switches.
5. **The bot judges warmth burrow-wide.** `Tier()` counts a model as hot if it is on any card, busy or not,
   and a baked variant is reported under its plain checkpoint name. Per-card residency (`GpuLoadedUnets`)
   and card-pinned claims exist but routing doesn't use them. The tier-2 load-cost bucket mixes warm and
   cold landings, which likely explains why 769 of 1,417 computed holds waited about 1.6 s and then went to
   the free burrow anyway.
6. **The bot never weighs "wait for the warm card on the same burrow".** The mode-2 search skips any
   burrow with a free slot (`FoxQueue.Dispatch.cs:1812`).
7. **The forecast channel is dead at both ends.** The bot's `SendLookahead` has no callers and the burrow
   does not subscribe to `LookaheadUpdated`. The cache map is host-RAM only (K = 30, capped by
   `CacheMapTopK`) and changes about every 10 s.
8. **Holds can exceed the owner's 8 s ruling.** With mode 2 live, the 60 s cold hold and the 8 s computed
   hold can stack.
9. **Minor: tie bias.** Ties fall to the lowest lane index, so lane 0 takes about half of the light stages
   (VAE decode, finalize).

## Proposals, ranked by replayed gain

| # | Change | Replay (UNet misses) | Note |
|---|---|---|---|
| — | today | 15,035 | |
| 1 | Two UNet slots per card | 11,138 (−26 %) | fp8 UNet (3,205 MiB), or two fp16 UNets with CLIP, VAE and ESRGAN workspace kept off those cards. fp8 quality is the owner's decision. |
| 2 | Bot routes by model: revive lookahead, concentrate models per burrow and card | not quantified, likely the largest | With 0 overprovision the burrow cannot choose which jobs it receives. |
| 3 | Measured re-use probability instead of fixed heat constants; a duplicate copy costs ~0 to evict | ceiling −22 % (perfect foresight) | Uses inter-arrival times `RetentionHeat` already tracks. |
| 4 | Price in-flight next uses into eviction, and keep light stages off a lane whose UNet a hires stage needs next | −3.6 % with #5 | Exact queue state, no constants. |
| 5 | Fix the bake-heat key | −1.7 % | Correctness bug, and a prerequisite for any heat-based policy. |
| 6 | Take a busy warm lane only when its predicted free time (accurate: median ratio 0.999) is under the measured load time | −5.3 % with #4-5 | Contradicts the 08-31 ruling that deleted the look-ahead; needs the owner. |
| 7 | Among equal cold choices, prefer the switch with the fewest loads in flight | up to 1,317 s per 26 h | Wire the ledger's `admit`/`release`. |
| 8 | Bot: tier = "a free card holds the exact payload"; record whether each claim landed warm | calibration | Needed for any bot-side warm decision. |

**Validation:** score each policy on the replay simulator first (seconds), then a 10-minute
production-shaped testset run, comparing UNet loads and the share of evicted UNets needed again within 60 s.
