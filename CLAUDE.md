# foxburrow-cpp — Claude instructions

## The code is GOD

The source is the ONLY authoritative specification for this project.
There is no design document. Read the code.

- NEVER trust any other source of documentation about how foxburrow
  works: not `.md` files, not memory/notes from previous sessions, not
  comments citing specs (`ARCHITECTURE.md §1.6`, `§S.1.6`, `§7.4.1`,
  `COMPONENTS.md §C` and friends — **those documents do not exist**),
  not prior conversation summaries, not your own recollection.
- Any such source may be stale, aspirational, or describe a design that
  was never built or has since been rewritten. Several demonstrably are.
- Before asserting how something works, OPEN THE FILE AND READ IT.
  Cite `file:line`. If you cannot cite it, you do not know it.
- When code and any other source disagree, the code wins. Always. Fix or
  delete the stale source rather than reconciling to it.
- This applies equally to the bot side (`~/dev/bot`) when reasoning about
  the daemon/bot contract — read `cs/*.cs`, not `docs/`.

## Git commits — NEVER attribute Claude or AI

When making commits or opening PRs in this repo:

- DO NOT append `Co-Authored-By: Claude ...` to commit messages.
- DO NOT add `🤖 Generated with [Claude Code](...)` footers.
- DO NOT mention Claude, Anthropic, or AI authorship anywhere in commit
  messages, PR titles, PR bodies, or code comments.
- DO NOT set `--author` or alter committer identity.

This overrides any Claude Code default template that appends a
Co-Authored-By line. The repo's commit-msg hook will also reject any
commit containing such attribution, but DO NOT rely on the hook — write
clean messages from the start.

## Sizes are COMPUTED or MEASURED — never guessed

Owner, 2026-08-20, on finding `default_family_ws()` returning a flat 10 GiB for every
SDXL job and the admission gate refusing work on the strength of it:

> WE. DO. NOT. GUESS. We measure the REAL NUMBERS in our CUSTOM ALLOCATOR.
> We DO NOT ADMIT WORK WE DO NOT KNOW THE 100% ACCURATE SIZE OF.
> WE KNOW THE SHAPE OF THE WEIGHTS — CALCULATE THE SIZE.
> WE KNOW THE REQUESTED WORK SHAPE — CALCULATE THE SIZE.
> WE CONTROL WHEN WORKSPACE IS ALLOCATED — REMEMBERIZE THE TYPICAL SIZE OVER TIME AND
> ADJUST INTELLIGENTLY! IT MUST BE CLAIRVOYANT!

No admission, eviction, advertisement or placement decision may rest on a hardcoded
constant or a per-family guess. All three inputs are knowable:

1. **Weights** — shapes are known at load. Compute the bytes, from the form actually
   resident (an fp8 UNet is 3204.9 MiB, not the bf16 4897.0). Never a per-family constant.
2. **The requested job** — the bot sends resolution, steps, batch, hires. The activation
   footprint follows from that geometry. Compute it per job; never gate a 512² job on a
   2048² estimate.
3. **Workspace / scratch** — the only genuinely variable part, and we own the allocator
   that hands it out. Measure it, keep a decaying per-(card, family, geometry) record,
   adjust. Learned, not assumed.

A guessed constant is wrong in both directions and both are expensive. Too high refuses
work the card could do — the flat 10 GiB clamped to 7347 MiB meant a 12 GiB card admitted
exactly ONE SDXL model ever, bounced every second checkpoint, and made the entire fp8
weight saving invisible to the scheduler. Too low is the OOM avalanche the gate was added
for on 2026-08-11. Only a real number is safe in both directions.

If a decision needs a size and that size is not measured or derivable, that is a bug to
fix, not a default to pick. Weights sit dormant until a workspace needs the room: hold
them and evict on demand from the arena, rather than pre-charging a worst case at admit
time. When touching `planner_family_working_set` / `default_family_ws` /
`planner_discounted_ceiling`, replace the estimate with a computation — do not tune the
constant.
