# Video capacity changes (owner rulings, 2026-10-16)

Prod video waited up to 15 minutes at peak although both RTX 5090s averaged
about 40% busy over a day. Same-shape jobs cost what they always did; the
demand mix moved to Medium (about 1 MP) and 10-20 s clips after Oct 13, H3 is
78% of video GPU time and only the 5090s run it, and long jobs block a card
for up to 5.5 minutes each. These are the owner's rulings and where each is
implemented. Written, audited and compiled 2026-10-16 evening (fixes from
three audit rounds: d44b0858, b6d17e49; bot 9b0d90c0, 5724b45d); the owner
then asked for it to be tested on glucose and the test bot that evening.

1. **H3 Medium renders two-pass.** `[minimax_h3] two_pass_above_pixels`
   (default 768x1024): above it a request that names no pass count renders a
   half-size pass, the trained 2x latent upscaler, and an 8-step refine at full
   size conditioned on the full-size guide frames. (a7ff3c1b)
2. **Pricing** (bot, `FoxVideoPriceCalc`): H3 at or under Small's pixels keeps
   its linear price; above, the linear price times max(1, GPU-cost factor of
   the pass count the burrow uses) times (size / Small 5 s)^0.1. A one-pass
   render's cost is capped at the smallest two-pass render of its length, so
   price never falls as pixels grow. LTX at half its benchmark. The same
   settings always give the same price: nothing depends on load. (bot
   a247bd0a, c07a4fa4)
3. **Jobs no card can ever run are refused permanently.** The placement's
   structural refusal (every allowed card too small, none busy, none offline)
   is the new error class `wont_fit_forever`; the bot never re-offers the job
   to a burrow that said so (until that burrow's daemon is a new one), and
   ends it at once (refund, "exceeds every worker") when every capable online
   burrow has, unless one seen online since the bot started and able to run it
   is away (it then waits on the structural clock), or it is a training run's
   own job (held).
4. **Never place a job where its DiT can never fit.** A per-card record of
   the smallest complete DiT plan by latent tokens, per setup (everything but
   the picture's size that sizes the plan, prompts included; videos with
   reference pictures are not recorded), compared to the card's placeable VRAM
   at use and forgotten on a config reload, keeps the video drain, the plan
   builds and the claim off cards that can never hold the job's DiT. Its other
   stages are steered toward where the DiT runs, never refused for it.
5. **Shortest video first, with aging** (bot dispatch): among waiting videos,
   start the cheapest (GPU-seconds estimate from engine, pixels, frames,
   passes) first; a job's priority deadline is its age plus a bounded
   handicap, so the longest are strongly deprioritised but start within a
   bounded time.
6. **5090s yield to waiting video as fast as possible**: in-flight work
   finishes, nothing is cancelled, but no new non-video work starts on a card a
   video is waiting for (EMBEDs on a card also held for EMBED excepted: the
   hold waits on them; new EMBED holds prefer cards not draining). A video
   with a stage Ready to place may wait 20 minutes before the gap watchdog
   reaps it.
7. **The 5080 may stream the LTX DiT only when clearly best**: per-card
   `stream_when_best = ltx_dit_sample` replaces `resident_stages`; a streamed
   plan there is used only when no waiting work needs that card (allowed on no
   other online card as large: training, say), and streaming beats waiting for
   a card that runs it resident by 1.25x. `[stream-decision]` log lines say
   each verdict when it changes. The video drain still goes to the 5080 first
   for LTX (small LTX fits it resident: 13.7 s for Small 5 s on glucose); while
   its verdict on the job's next DiT is not in yet, the best card that runs the
   DiT resident is held too (`[video-drain] ... holds cuda:N`), so a video the
   gate sends there finds that card already draining (59b0da64..ffecfc84).

## Tested on glucose, 2026-10-16 evening

- Prices quoted and charged on the test bot match the formula (H3 Medium
  3/5/10 s: 9/15/33; Large 3/5 s: 19/32; LTX Small 5/20 s: 2/5, Medium
  5/10/20 s: 4/7/14, Large 5/20 s: 8/30; H3 Small unchanged).
- H3 Medium 10 s rendered two-pass: 3 min 26 s of GPU (the one-pass curve
  predicts about 320 s), full-resolution frames clean.
- The stream gate: prod LTX got "wait" (streamed 121 s x 1.25 >= cuda:0 free
  in 31-70 s); the test LTX Small 5 s got "stream" (33 s x 1.25 < 65 s) and
  ran on the 5080 in 13.7 s.
- Not tested live: shortest-video-first (one test account may queue one
  request at a time) and an impossible job's refusal.
