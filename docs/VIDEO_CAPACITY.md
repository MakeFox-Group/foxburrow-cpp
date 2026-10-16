# Video capacity changes (owner rulings, 2026-10-16)

Prod video waited up to 15 minutes at peak although both RTX 5090s averaged
about 40% busy over a day. Same-shape jobs cost what they always did; the
demand mix moved to Medium (about 1 MP) and 10-20 s clips after Oct 13, H3 is
78% of video GPU time and only the 5090s run it, and long jobs block a card
for up to 5.5 minutes each. These are the owner's rulings and where each is
implemented. Written, audited and compiled 2026-10-16 evening; deployed and
tested only after midnight (owner: the burrows cannot go offline before).

1. **H3 Medium renders two-pass.** `[minimax_h3] two_pass_above_pixels`
   (default 768x1024): above it a request that names no pass count renders a
   half-size pass, the trained 2x latent upscaler, and an 8-step refine at full
   size conditioned on the full-size guide frames. (a7ff3c1b)
2. **Pricing** (bot, `FoxVideoPriceCalc`): H3 at or under Small's pixels keeps
   its linear price; above, the linear price times max(1, GPU-cost factor of
   the pass count the burrow uses) times (size / Small 5 s)^0.1. LTX at half
   its benchmark. The same settings always give the same price: nothing
   depends on load. (bot a247bd0a, c07a4fa4)
3. **Jobs no card can ever run are refused permanently.** The placement's
   structural refusal (every allowed card too small, none busy, none offline)
   is the new error class `wont_fit_forever`; the bot never re-offers the job
   to a burrow that said so, and ends it at once (refund, "exceeds every
   worker") when every capable burrow has.
4. **Never place a job where its DiT can never fit.** A per-card record of
   the smallest complete DiT plan by latent tokens (learned from every plan
   build, monotone, compared to the card's placeable VRAM at use) keeps the
   video drain, the plan builds and placement off cards that can never hold the
   job's DiT, so prep stages and reservations land where the DiT will run.
5. **Shortest video first, with aging** (bot dispatch): among waiting videos,
   start the cheapest (GPU-seconds estimate from engine, pixels, frames,
   passes) first; a job's priority deadline is its age plus a bounded
   handicap, so the longest are strongly deprioritised but start within a
   bounded time.
6. **5090s yield to waiting video as fast as possible**: in-flight work
   finishes, nothing is cancelled, but no new non-video work starts on a card a
   video is waiting for.
7. **The 5080 may stream the LTX DiT only when clearly best**: per-card
   `stream_when_best = ltx_dit_sample` replaces `resident_stages`; a streamed
   plan there is used only when no waiting work needs a capability only that
   card has (training), and streaming beats waiting for a card that runs it
   resident by a margin.
