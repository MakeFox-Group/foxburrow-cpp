# One plan system for every family (design, 2026-12-16, third version: INCOMPLETE, see Q-H)

**Status: INCOMPLETE. The questions in "Open questions" below are not yet answered by measurement; the
design is not presented to the owner until every one is. Nothing here is built. No code is written until
the owner signs off.** Every discovery is written into this file the moment it is made (owner, 2026-12-16).

## Open questions (each answered here, with its measurement, as it is settled)
Asked of the 420 whole traces of the plan-paths test (logs/plan_traces, 2026-12-16) unless a run is named.
- **Q-A Attribution.** Is every allocation the storage of a tensor the allocating operator returns, so its
  formula can come from that tensor's layout (§5.3)? Which allocations are not, and from which operators?
  **ANSWERED 2026-12-16: yes, every one.** `prove.py qa` over all 420 traces: 7,330,000 allocations across
  31 ops (every SDXL, Anima, MOSS, H3 and LTX op traced, the ESRGAN upscalers, background removal), and
  **every allocation is `align512(elements x item size)` of a tensor returned by the operator that made it,
  or by an operator enclosing it** (a temporary a composite makes and returns from an inner call). None is
  unexplained: no workspace, no hidden scratch. §5.3's attribution through the returned tensor's layout
  therefore covers every allocation the engine makes on Meta today, including our own Meta kernels'
  temporaries (they are created through `at::empty` and returned by it).
- **Q-B Formulas for every op.** Is every allocation of every op (not only SDXL denoise) a formula in the
  §5.1 language of the job's sizes?
- **Q-C Prediction at an unseen size.** Formulas taken from some sizes, evaluated at a held-out size, and the
  simulation replayed on them: is the peak never under the traced peak and at most 32 MiB over?
- **Q-D Loops.** Are the repeated stretches (sampling steps, tile groups, row chunks, time windows) balanced
  (live bytes equal at each repetition's start and end), as `plan_repeat` requires (§5.2a)?
- **Q-E Branches.** Is each local branch's condition a formula of the sizes (e.g. a row count modulo the
  kernel tile)?
  **ANSWERED 2026-12-16: yes, for every branch the traces show** (read in the code each split leads to):
  - **NVFP4 row padding** (nvfp4_native.cpp: the scale layout pads when `rows != ceil(rows/128) x 128`),
    the commonest branch in the LTX and H3 DiT traces (§1: 1,151 `zeros` stretches): the condition is
    `rows mod 128 != 0`, a modular fact the analyzer holds (§5.1).
  - **H3 row chunks** (minimax_h3_dit.cpp, `kH3RowChunk = 8192`): `rows <= 8192` runs whole, otherwise a
    loop of `ceil(rows / 8192)` passes with a shorter last one: a comparison guard and a loop count.
  - **The MOSS DiT's split at 1536x1024 and 2048x2048** is the first-block cache's chunked mean
    (fbcache.cpp `mean_abs`): `step = max(1, floor(2^24 / per_row))` (5,461 rows at width 3,072), chunked
    only when `rows > step` (1024x1024 has 4,120 rows), `ceil(rows / step)` passes with a shorter last
    one; its `count / rows` weight is a value read (`Dim::scalar()`).
  - **Tiling candidates:** the list is computed by plain code per job (§5.2a).
  - **Library kernel choices** (which attention kernel, how many key splits: attention_plan.cpp picks
    splits by occupancy in floating point, from the card's SM count) are made inside the operator's
    preparation for the exact geometry; their allocations come from the prepared operator (§5.5), never
    from a formula. This is also why traces differ between the 5080 and the 5090 (card model in the key).
  - **Veda** is the one exception: its plan choice is floating point and sets shapes, so it is served by
    the exact tier (above).
- **Q-F Evaluation time.** Does evaluating the largest template and replaying its simulation take at most
  2 ms (§12)?
- **Found while answering (2026-12-16):**
  - **The trace analysers matched every free to the wrong allocation.** The Meta allocator numbers its
    allocations from 1 (lora.cpp: the count is raised before the `Allocation` takes it as its index), the
    hand-written plans (ResourceLiveness) from 0, and analyse.py read both from 0. A replay therefore freed the
    next allocation's bytes: the 12-step SDXL denoise trace replayed to 54.2 GB live against its recorded
    230.8 MB peak. Fixed in tools/testset/plan_paths/traces.py (one parser for every tool); with it the same
    trace replays to exactly 230,812,672 bytes and ends with nothing live. **§1's "replaying each trace's
    allocations gave its traced peak exactly" was checked with the wrong numbering on traces without a graph
    pool only; it is being re-verified on all 420 traces (Q-C).**
  - **The asked bytes are already rounded up to 512** (the allocator's alignment), so a tensor's
    allocation is `align512(elements x item size)`; Q-A compares with that.
  - **The sampling loop is visible in the trace:** the 12-step SDXL denoise (xavier_v10, 768 high) repeats
    one stretch of 26,696 events 11 times; the 12th step differs from the others (Q-D).
  - **Settings that leave a trace identical, event for event** (SDXL denoise, xavier_v10 640x768, 53,902
    events): CFG 4 against CFG 1, no negative prompt against a short one, and the base pass of a job with
    hires against one without. Longer prompts, BREAK and AND change the trace (more text chunks or
    conditionings), as the key's structure has them. (An earlier comparison said these differed; that was
    the analysis tool hashing with Python's per-process randomised string hash. Fixed: signatures are now
    stable digests.)
  - **The allocator replay is exact, for every op:** `prove.py qsim` replays the engine's Meta allocator
    (512 alignment, best-fit graph-pool slots, lora.cpp) from the traced sizes and reproduces the recorded
    peak AND pool of all 420 traces, every op, to the byte. (This replaces §1's earlier claim, which was
    checked with the wrong free numbering.)
  - **Determinism:** 86 stages were planned on both of Glucose's cards. 61 pairs are identical event for
    event; all 25 that differ are 5080 against 5090, and differ in card-dependent workspace sizes (e.g. a
    128 MiB against a 64 MiB workspace `empty`) and LTX's streaming choice. The card model is in `PlanKey`
    (§5.6), so these are separate keys, as designed. (No pair on one card model differed.)
  - **Loops, as they are in the traces** (`prove.py ql`): repeated stretches are of three kinds. Balanced
    (every pass leaves live bytes unchanged); growing by the same bytes every pass (outputs kept: tile
    results, saved hidden states, per-block caches), common in the VAEs (e.g. SDXL VAE decode: 280 growing
    against 435 balanced) and LTX; and structural repeats whose passes allocate different sizes (different
    blocks of one shape, streamed weights), which are not loops and are simply replayed. **§5.2a's
    `plan_repeat` needs a second form, a growing repeat** (each pass leaves the same bytes live, so live and
    peak rise by a formula per pass); this is added to §5.2a.
  - **The exact loop shortcut (Q-F):** the allocator's state at a pass boundary (live bytes, peak, pool,
    the free-slot multiset and the live allocations' sizes) stops changing after 1 to 3 passes of a
    balanced loop. From there every further pass is the same transition, so the evaluator replays passes
    until the state repeats and skips the rest, freeing a skipped pass's allocations as the last pass that
    ran, the passes lined up from the loop's end (a pass may free the allocation of one or more passes
    back: LTX DiT's loops free two passes back). **Verified EXACT (peak and pool to the byte against the
    whole trace) on every trace of every op where a loop settles: 0 failures** (`prove.py qfix`, all 420
    traces; the first run's 2 LTX failures were the check mapping a two-passes-back free to the wrong pass). It leaves 41% (SDXL 12 steps), 5.6% (H3 DiT), 11.7% (LTX DiT)
    and 11.5% (H3 VAE decode) of the events to replay: from the timings above, about 0.7, 0.5, 1.4 and 3.5 ms.
  - **Q-F first measurement: evaluation time with NO loop shortcut** (tools/testset/plan_paths/evalbench.cpp,
    Glucose, -O2; every allocation's size from a three-node formula, then the engine's allocator replayed
    over the whole event list; median of 20):

    | Largest trace of | Allocations | Engine's linear slot scan | Ordered multiset of slots |
    |---|---|---|---|
    | SDXL denoise (12 steps) | 31,173 | 1.8 ms | 2.1 ms |
    | Anima DiT | 30,784 | 1.4 ms | 1.4 ms |
    | MOSS VAE decode | 10,910 | 0.38 ms | 0.52 ms |
    | LTX VAE decode | 2,423 | 0.07 ms | 0.09 ms |
    | H3 DiT | 124,386 | 47.6 ms | 9.7 ms |
    | LTX DiT | 171,784 | 11.8 ms | 13.6 ms |
    | H3 VAE decode | 668,838 | 42.5 ms | 30.1 ms |

    Against today's 0.3-6 s full trace every row is 20x to 4,000x faster, but the video ops miss §12's 2 ms
    without a loop shortcut. Being tested next: whether a loop's passes can be skipped EXACTLY once the
    allocator's state (live bytes and the free-slot multiset) repeats from one pass to the next.
  - **Value reads (a gap in S1, found reading the H3 DiT, 2026-12-16).** Model code reads sizes to compute
    tensor VALUES as well as shapes: `frame_grid` (minimax_h3_dit.cpp) takes `sqrt(h x w)` to place RoPE
    coordinates, and RoPE frequencies, timestep tables and scales do the same. As S1 was written, any read
    of a size as a plain number records an equality guard, so these value-only reads would pin the H3 DiT
    to one size although its memory does not depend on them. Added to S1 and §5.2: **`Dim::scalar()`**
    returns the number with NO guard, for a size that only becomes an operator's scalar argument or a
    tensor's contents. It is sound because on Meta a tensor has no contents and a scalar argument never
    changes an output's shape (the shape rules of §6 take sizes only from shape arguments); a scalar read
    that reached a shape argument would be caught by R1/R2 (the produced layout or allocation would not
    match its formula), never silently.
  - **Veda (H3 sparse attention) picks its tile plan with floating-point arithmetic** (h3_veda.cpp: the
    plan nearest the grid's log aspect ratio, a floored budget, rounded fractions per row), and the chosen
    plan sets the sparse index tensors' shapes. That cannot be a formula, so **Veda models are served by
    the exact tier** (`templated()` false for a key with Veda on) unless its planner is rewritten in integer
    arithmetic. Veda is configured on Glucose only (`veda_models`, one model); Sucrose and Maltose do not
    run it, and the plan-paths test did not include it.
  - **Library workspaces are not formulas, and need not be:** in SDXL denoise, 30 of the 36 allocations
    whose sizes fit no formula are one-dimensional byte buffers (`aten::empty`, uint8) whose size jumps
    between sizes (10.5 MB, then 0 at the largest sizes): a kernel needing scratch at some geometries and
    another needing none at others. §5.5 already takes a workspace from the operator prepared for the
    job's exact geometry, as execution does; these are `Workspace(operator use)` atoms (§5.1), not
    formulas. Q-B counts them separately.
  - **Q-B, SDXL denoise:** with the search covering §5.1's language (products of up to three size terms,
    each a size or its floor or ceiling division, then an integer multiple plus a constant, or a ceiling or
    floor division of the product), 5,187 of 5,223 allocations have every dimension a formula across 8
    sizes; e.g. the fused group norm's per-chunk statistics `[B, 32, ceil(C/32 x H x W / 4096), 3]`. The
    rest are the byte workspaces above.
  - **Q-B, every op (2026-12-16, the 420 traces of the first run):** every dimension a formula, apart from
    library workspaces, for LTX DiT (16,378 allocations, 49 structures), LTX connect, LTX VAE decode, MOSS VAE
    decode, MOSS text encode and SDXL denoise. LTX text encode: 0.7% unfitted (a token count of 15 or 201:
    prompt length, a symbol the fit did not have). **Not yet answered, and why:**
    - *MOSS and Anima DiT* (67% and 3% unfitted): the values are image tokens PLUS text tokens. Checked by
      hand on MOSS's 13 sizes and prompts: the cond sequence is **`LH x LW + T_pos - 10`** exactly (1048 at
      512x512, 2578 with the long prompt, 5127 at 1008x1296), and the uncond sequence `LH x LW + T_neg - 10`
      (1930 = 1920 + 10 for the empty negative). The fit missed it for two reasons, neither the design's:
      it only tried one product plus a constant (now widened to `a x P + b x t + c`, `fit_value`'s
      `_fit_sum`), and the trace header shows only the PACKED text tensor (41 = 34 positive + 7 negative),
      not each prompt's length. The right symbols are the per-prompt token counts that §7 already lists for
      MOSS and Anima ("tokens per prompt"), declared by the family's `spec()`. **Lesson for §13: the
      symbols must be the family's real inputs (each prompt's tokens, each reference's grid), not whatever
      sizes a trace header happens to show.**
    - *Tiled ops* (SDXL, Anima and H3 VAE decode, upscale): the unfitted values are tile edges (138, 202,
      394, 522), computed per job by the tiling code (§5.2a: candidates are plain code). And the tool
      groups traces by their exact operator sequence, so a different tile COUNT splits the group: every
      H3 VAE decode size is its own group. Folding the outer loop alone merges lengths (536x536 at 121
      and 241 frames fold to one structure); the inner tile loop needs nested folding, as §5.2a describes.
      The tool is being extended to fold nested loops.
    - *H3 DiT*: only one structure at 4 or more sizes. **H3 and LTX were not traced at enough sizes**:
      H3 fl2va nvfp4 at 6 sizes, ref2va at 3, every other H3 and LTX model at 1. A video coverage run
      from prod's shapes is being traced (`coverage_video.jsonl`: H3 fl2va nvfp4 and LTX nvfp4 at 10 sizes at
      121 frames plus 241 and 481 frames, ref2va at 8). Prod in the shape snapshot: H3 3,026 videos, LTX
      1,401; lengths mostly 121, 241 and 481 frames.
  - **Q-C, SDXL denoise (xavier_v10, 8 sizes, 512x512 to 2048x2048 and 1000x1304), leave one size out**
    (`prove.py qc`): formulas fitted on 7 sizes, the 8th predicted and the allocator replayed on the
    prediction. **7 of 8 held-out sizes: the predicted peak equals the traced peak to the byte** (41,784
    allocations predicted, none unpredicted; byte workspaces taken from the operator, §5.5). The 8th,
    1000x1304, is 27.4 MiB under: it is the only size whose latent (125x163) is not a multiple of 8, so
    from the other seven a ceiling division and a floor division give the same numbers (e.g. the group
    norm's chunk count) and the fit cannot tell them apart. This is a limit of fitting, which the design
    does not do: its formulas come from the operator rules, which know which rounding the code uses. R3
    also covers it (the first job bringing a new value is traced in full and compared). A second model
    with only 3 sizes (willysNoobRealism) cannot be judged this way (two points fit too many formulas).
    **With the coverage run's 4 more sizes (12 in all, 4 of them with latents that are not multiples of 8):
    12 of 12 held-out sizes predicted to the byte, 1000x1304 included** (62,676 allocations, none
    unpredicted): given sizes that separate them, the fit picks the right rounding, confirming the miss
    above was missing evidence, not a formula the language cannot hold.
    Every op: being run.
- **Q-H The H3 VAE decode is not covered by §5.8 (found 2026-12-16 while testing H3; OPEN).** §5.8 models
  the three tiled loops that keep every tile identical and blend through a canvas (tiled_vae.cpp, LTX's
  `decode_tiled`, the upscaler). The H3 video VAE (minimax_h3_vae.cpp) tiles differently:
  - `decode_tiles` runs a 2-D grid whose tile body **depends on the tile's position**: a tile blends with
    the row above only when `i > 0` and with its left neighbour only when `j > 0`, and stashes tails (clones)
    for the next row and next tile only when it is not the last row or column. That is up to 9 position
    kinds (corner, edge, interior), branches on loop indices.
  - `split_tiles` makes **unequal overlaps**: it spreads the slack over the seams in whole latent cells, so
    the first `units mod (N - 1)` seams are one cell (8 pixels) wider than the rest. The stashed tails and
    the blends therefore differ in size from seam to seam, and passes of the "interior" body are NOT
    identical in shape: `plan_repeat`'s requirement fails.
  - Row tails stay live across the whole next row (a set that is rebuilt each row), and `decode_temporal`
    wraps the grid in a temporal chunk loop (with two splits per chunk when `token_drop > 0`).
  - It is the op with the most allocations (2.1 M over the test) and the one over the 2 ms evaluation bar
    (about 3.5 ms with loops skipped, Q-F).
  Measured: folding nested exact repeats merges lengths and same-shaped sizes (536x536 at 121, 241 frames;
  664x440 with 720x400) but leaves 14,000-129,000 events unfolded per trace, growing with the picture: the
  position kinds and unequal seams.
  **Two ways to close it, to be decided with the owner:**
  1. *Model it as it is:* the grid as nested loops of position kinds (first, middle, last; per row and per
     column), each a body, with the seam overlap as a per-pass binding taking two values (`ov` and
     `ov + 8`), i.e. two loop runs per axis (the wider seams, then the narrower). §5.2a then needs "a body
     whose shapes take a per-pass binding from a short list", and the evaluator replays each run. Output
     pixels unchanged.
  2. *Move it onto §5.8's one `tile_starts` model* (equal stride, every tile identical). Simpler template
     and faster evaluation, but the seams move: decoded pixels change near seams, so it needs a visual A/B
     against today's output before it could be accepted.
  Until it is closed, the H3 VAE decode would be served by the exact tier (a full trace per new key), which
  is what happens today.
  **OWNER DECISION 2026-12-16: way 2 ("b is acceptable if visual testing shows no quality loss").** The H3
  VAE decode moves onto §5.8's `tile_starts` model (equal stride, every tile identical) IF a visual A/B of
  decoded videos, today's tiling against equal-stride tiling at the same seeds, shows no quality loss
  (seams included). If it does show a loss, way 1 is used instead.
- **Q-G Coverage.** Every model and op in its common shapes: the test's failures (MOSS and Anima at
  1000x1304, ref2va before 0a304c2e) and the ops not traced (tagger, embedder, Z-Image, training) answered.
  - **2026-12-16, coverage run** (`tools/testset/plan_paths/coverage.jsonl`, run e09c9c3c, Glucose, tracing
    on): **16 of 16 jobs passed, 53 traces.** It covered SDXL at 776x1048, 1008x1296, 880x1168 and 1040x720
    (latents that are not multiples of 8, where ceiling and floor divisions differ); MOSS and Anima at
    1008x1296, 880x1168 and 1040x720 (they serve them; the earlier 1000x1304 failure was that size not being
    a multiple of 16, the test's request, not the plan); ref2va text, video and image-to-video at 416x512,
    536x536 and 640x352 (0a304c2e confirmed on Glucose); LTX at 640x352 and 768x448. Still not traced:
    tagger, embedder, Z-Image, training.
  - **2026-12-16, video coverage run** (`tools/testset/plan_paths/coverage_video.jsonl`, run 6ea2e3a1, from
    prod's shapes): **41 of 41 jobs passed.** H3 fl2va nvfp4 at 10 prod sizes (416x704 to 1008x1008 and
    936x1096) at 121 frames, 4 of them at 241 and 3 at 481; LTX nvfp4 at 10 prod sizes (488x592 to 1280x720
    and 944x1280) at 121, 3 at 241 and 3 at 481; ref2va at 8 sizes. Q-B and Q-C on every H3 and LTX op:
    being run.
  - **Video results so far (2026-12-16):**
    - *Exact at every held-out size*: LTX DiT (every structure seen at 24 sizes: 1,178 held-out predictions,
      to the byte), LTX connect (50 of 50), LTX VAE decode's main structure (23 sizes), LTX text encode's
      first and third traces (23 sizes), H3 audio decode (5 of 5). Q-B: LTX DiT 61,334 allocations fit, 192
      not (0.3%); LTX VAE, LTX connect, H3 audio 100% (workspaces apart).
    - *Groups with 3 to 5 sizes* gave misses both ways (LTX VAE decode's later traces, three LTX DiT
      groups): with 3 sizes a held-out fit has 2 points. The tool no longer judges a group under 5 sizes;
      those structures need more sizes, not a verdict.
    - *H3 DiT: the first result was empty.* The H3 DiT's plans are "ahead" plans whose first trace is empty,
      and the prediction test counted those as passes. Fixed: an empty trace proves nothing. The real
      trace's unfitted sizes (2929, 3484, 1708, ...) are **H3's 8,192-row chunk loop's last pass, `rows mod
      8192`**, checked at all 19 H3 sizes and lengths (e.g. 11,121 rows -> 2,929). The rows are video tokens +
      audio tokens (414, 810, 1,604 at 121, 241, 481 frames) + text tokens (14). Sizes of 1008x1008 and over
      run two passes (base and refine), each by the same rule. All of it is §5.1's language (a floor
      division); the fit missed it because the trace header shows only the text input, not the row count,
      and the divisors stopped at 64. Fixed in the tool: symbols also come from the shapes entering the
      trace's first operators, and divisors include code-sized ones up to 8,192. (A first version dropped
      repeated values from those symbols, which shifted positions between square and non-square sizes; they
      are now kept in position.)
    - **H3 DiT, rerun: Q-B 22,984 of 22,984 allocations a formula** (workspaces apart). **Q-C: fl2va nvfp4,
      11 of 11 held-out sizes predicted to the byte (152,592 allocations); ref2va, 7 of 8 to the byte and
      the 8th 10.4 MiB over (safe, inside the bar).** These are the 121-frame structures (the only ones at 5
      or more sizes); 241 and 481 frames were traced at 4 and 3 sizes, so prediction ACROSS lengths at one
      structure still needs more lengths per size.


Owner's orders, 2026-12-16:
- "Re-assess the entire plan system as it exists now across all families."
- "The entire plan system should become a single unified class or set of classes, abstracted enough that it
  can be used for all families we support."
- "Plan big, run small > I don't like this, don't do this. The whole point is to minimize H2Ds by allowing to
  keep small weights on cards, and jobs have to fit in tight constraints on limited, cheap consumer GPUs."
- "Always build the BEST version, regardless of your personal cost or development cost."
- "It doesn't have to be EXACT exact just like, within a few dozen mb."
- "Don't make it runtime dynamic or it'll get really weird." (Nothing in this design is tuned at run time.)
- "Very well, so we build it ourselves."
- "WRITE the DESIGN. THE WHOLE DESIGN, WITH NO OPEN QUESTIONS, PENDING RESEARCH ITEMS, BUILT ONLY FROM THE
  BEST BLEEDING EDGE SCIENCE."

This design replaces section 1 of plan-builds-loader-2026-12-16.md.

## Contents
0. Duplication search
1. What exists and what it costs (measured)
2. Research and measurements behind the design
3. The mechanism
4. Soundness: why a wrong plan cannot be used
5. The components
6. Shape rules: every operator the engine calls
7. Every family
8. Kept on disk
9. What is deleted
10. Decisions and their reasons
11. Order of writing
12. Tests and acceptance
13. How to run the proofs, and what a new family needs

## What the plan system is for
For one stage on one card, a plan lists the ways the stage can run (weights resident, streamed, tiled) and
what each costs: durable bytes, workspace bytes, H2D bytes, compute. The scheduler picks a card and a way from
those numbers, and the stage then runs exactly the way that was picked. Today each answer costs a full trace
of the model, 0.3-6 s, for nearly every job, on the placement path. This design makes the answer an
evaluation of formulas, with the bytes never under a full trace and at most 32 MiB over.

---

## 0. Duplication search (the design includes searching every bit of code for duplication and correcting it)

Every resource-plan site in src/ was read on 2026-12-16
(`grep -n "shared_resource_plans(\|cached_resource_plans(\|shared_model_plans("`), and the tracers, the Meta
kernels and the tiled loops beside them.

**Two caches doing one job.**
- The burrow-wide `ResourcePlanCache` (`shared_resource_plans`, `shared_model_plans`) has 10 sites:
  - sdxl_resource_plan.cpp:787 (denoise template), stage_decomposers.cpp:1245 (VAE template);
  - h3_resource_plan.cpp:340, ltx_resource_plan.cpp:387;
  - image_family_resource_plan.cpp:279 and :350 (Anima/MOSS, only when the job exists);
  - bgremover, embedder, text_embedder, tagger, upscaler.
- The per-attempt `Stage::resource_cache_` (`cached_resource_plans`), thrown away with the attempt, has 19 sites:
  - stage_decomposers.cpp:828 (SDXL CLIP), :952 (the SDXL denoise wrapper around the shared template),
    :1213 (the SDXL VAE path not shared);
  - image_family_resource_plan.cpp:350 (Anima/MOSS with no job);
  - all 12 training sites (train_stages.cpp:2199, 2291, 3145, 3378, 3800, 4045, 4279, 4369, 4613, 4867, 5065, 5260).

**About eight key builders, each written by hand in its own style.**
- Styles: ostringstream (H3, LTX, image family), `DenoiseTemplateKey` (SDXL denoise), string concatenation
  (SDXL CLIP/VAE, training, upscaler), `ContentDigest` (`generate_plan_signature`), `shared_model_plans`' own
  suffix.
- Each one repeats the card, workspace grant, cuDNN determinism and TF32, prefetch depth and stream settings
  by hand.

**Two tracers doing one job, each with its own copy of the simulation.**
- `MetaAllocationTraceScope` (lora.cpp:55): runs the real model code on meta tensors and counts allocations at
  the Meta allocator. 17 files use it.
- `ResourceLiveness` (resource_liveness.hpp): shape arithmetic written by hand beside the model code. 7 files
  use it (SDXL CLIP, qwen3, Sage, MOSS, tagger, text embedder, image family text).
- The live/peak count and the best-fit graph-pool simulation exist twice (lora.cpp:87-106 and
  resource_liveness.hpp:54-60).

**Two "trace one tile group, skip the identical rest" mechanisms, and one loop with neither.**
- tiled_vae.cpp:202-210 and :418-426 (the `replay` skip in the SDXL-class tiled decode and encode).
- ltx_vae's `decode_tiled` has no such skip: its plan traces every tile of every candidate (§1).

**Three post-lookup "attach the owners" copies.**
- `shared_model_plans` (prepared models, retained components);
- diffusion_text_resource_plans (LoRA factors);
- the image family's host-owner attachment.

**The same `finish_trace` arithmetic** (output bytes, pool bytes, activation = peak − output − library) is
written in h3_resource_plan.cpp:88 and again in bgremover_resource_plan.cpp:45, anima_pipeline.cpp:1905,
image_family_resource_plan.cpp:205, gemma4_vision.cpp:629 and the other builders.

**One ad-hoc plan path outside any cache scheme:** `prewarm_h3_dit_resource_plan` (std::async in
H3TextEncodeStage::run).

All of the above become the components of section 5. Section 9 lists what is deleted.

---

## 1. What exists and what it costs (measured)

### What wrongly enters the keys

| Site | Wrongly in the key | What the plan actually reads |
|---|---|---|
| SDXL denoise (sdxl_denoise_template_key) | prompt text, negative prompt, CFG value, denoise strength, hires settings, steps | latent shape, encoded text shapes, UNet layout, sampler class, forward count |
| LTX, every op (ltx_resource_plans) | `generate_plan_signature` (model name, steps, CFG, sampler…), LoRA contents, every bundle source | that op's inputs and weights layout |
| Anima/MOSS, every op (:279/:350) | `generate_plan_signature` | the same |
| Every family | steps (they set only `forward_count`: ltx:279, h3:595, sdxl:183/231, image:182) | — |
| Every family | the card's index or UUID | the card model and workspace grant |

### Measured cost

Sucrose, old binary, last ~12 h of its log, 2026-12-16:

| Op | Builds | Total build time |
|---|---|---|
| H3 templates | 96,012 | 18,866 s |
| SDXL denoise_base | 101,576 | 9,133 s |
| LTX VAE decode | 1,329 × 5.8 s | 7,718 s |
| H3 VAE decode | 10,187 × 756 ms | 7,704 s |
| LTX DiT | 12,334 × 296 ms | 3,657 s |

Glucose's earlier runs: MOSS VAE decode built 3,503 times (2,329 s).

**Where a build's time goes** (Glucose log, `[ltx-vae-plan]` timestamps, 2026-12-15): the LTX VAE builder
traces every tile of every tiling candidate. A candidate with no tiles or large tiles takes 40-130 ms, and
that includes preparing every convolution of the VAE on first sight. A candidate with 1-latent tiles takes
2.3-3.7 s. Build time follows the number of operators traced. Preparing a whole model's library operators
costs at most ~0.1 s, once per geometry per process.

### How many code paths a plan takes (measured, and being measured)
A formula set (§3) covers one code path, so the number of paths per op decides how the design must hold them.
- **Measured from Glucose's log, 2026-12-16:** SDXL-class VAE decode, 17 sizes, 6 different whole-plan
  structures (9, 11, 12, 13, 14 or 15 tiling candidates). LTX VAE decode, 6 shapes, 4 structures (1, 3, 4 or 20
  candidates). A plan's number of tiling candidates changes with the picture size.
- **The plan-paths test, run 2026-12-16 on Glucose** (tools/testset/plan_paths; 142 jobs, 25 models, every
  architecture and weight format on the burrow; 8 minutes; whole traces with every operator's shapes and every
  allocation, analysed by analyse.py, diff.py and converge.sh). Replaying each trace's allocations gave its
  traced peak exactly, for every trace.

  | Op | Shapes | Code paths |
  |---|---|---|
  | SDXL denoise | 8 sizes, 4 weight formats | **one** at every size and format |
  | Anima DiT | 7 | **one** |
  | Text encoders (SDXL, MOSS, LTX), LTX connect, H3 audio decode, MOSS init latent | 3-8 each | **one** each |
  | MOSS DiT | 8 | one for 6 sizes; 1536x1024 and 2048x2048 take a branch |
  | H3 DiT | 7 | 3 sizes share one; the rest differ by items 1 and 2 below |
  | LTX DiT | 5 | differ only by local branches (item 2) |
  | Tiled VAE decodes (SDXL, Anima, MOSS, LTX, H3) | 5-8 each | differ in the NUMBER of tiling candidates |

  What the splits are, read from the traces:
  1. **Loops whose count is a size or a setting.** The SDXL denoise plan traces EVERY sampling step (32,174
     events at 2 steps, 191,604 at 12), so today's plan cost grows with the step count. The H3 DiT runs its
     row-wise operations in 8,192-row chunks when the sequence is longer (`kH3RowChunk`; 536x536 does four
     `narrow`s of 8,192 rows, 416x512 none). Both are repeat loops (§5.2a).
  2. **Local branches that recur in every block.** Aligned with GNU diff, the LTX DiT at two sizes differs in
     1,728 short stretches (7% of 232,360 events): the commonest is a `zeros` padding buffer present at one
     size only (1,151 times), and five others occur 96 times each (once per block): the NVFP4 activation path
     pads the token rows when their count is not a multiple of the kernel's tile. One branch per code site,
     taken the same way in every block (§5.2a, branches keyed by site).
  3. **The number of alternatives** (tiling candidates) changes with the size (§5.2a: the list is computed by
     plain code per job, and each candidate is its own region).
  Checked further: the MOSS DiT's branch at 1536x1024 is 132 of 22,000 events in 6 short `narrow`/`slice`
  stretches (a chunked operation above a size: a loop count); the H3 DiT at 121 against 241 frames differs by
  the same two per-block patterns as item 2 plus the row chunks; the MOSS and LTX VAE candidates at two sizes
  differ only by repeated stretches that each begin with a tile or time-window cut (`narrow`), and the LTX
  trace doubles from 121 to 241 frames: tile and window loop counts, as §5.8 has them.
  **Every allocation is a formula of the sizes.** SDXL denoise, 8 sizes, 5,223 allocations: 1,214 constant;
  3,881 are `K x product(level size^e)` with the latent's per-level sizes (`ceil(h/8/2^k)`); the other 128
  are all `align512(1.875 x roundup(h x w, 128))`, NVFP4's scale buffer with its rows padded to 128 (the same
  padding as item 2). All are in the expression language of §5.1 (floor division gives ceil and round-up).
  Settings: CFG 1 and a short negative prompt leave the SDXL denoise structure unchanged; longer prompts,
  BREAK and AND change it (more text chunks or conditionings: symbols and counts in the key).
- **What the design does with it:** every split found is one of the three kinds §5.2a holds inside one
  template (a loop count, a local branch, the alternatives list); none needs a second template.

### Prod traffic

Last 150k queue rows, finished jobs, read 2026-12-16.
- **Steps:** TXT2IMG has 31 distinct values (20/30/50/40 are 93%). Hires is always 15. Video is always 8.
- **Image sizes:** SDXL-class 211 distinct, MOSS 84, Anima 19. 1024×1024 and 640×768 are 60% of TXT2IMG.
- **Video:** H3 115 distinct sizes, LTX 115. Frames are 121/241/361/481 for over 99%.
- **H3 text tokens:** continuous, about 280-760 by a chars/4 estimate. Sizes × frames × tokens never repeat
  often enough for a cache keyed on exact shapes to serve the H3 DiT.

---

## 2. Research and measurements behind the design

### The science the design is built from
Numbers in brackets are the Sources list at the end of this file.

| Idea | Source | Where it is used here |
|---|---|---|
| Symbolic shapes: trace once with sizes as symbols; guards record shape-dependent decisions; other shapes are evaluated | PyTorch `ShapeEnv` / dynamic shapes [1]; TVM Relax, symbolic shapes and symbolic memory planning (2023) [2]; SoD2, covers Stable Diffusion (ASPLOS 2024) [3] | §3, §5.1-5.4 |
| Per-operator memory as symbolic expressions | BladeDISC++ (NeurIPS 2024 workshop) [4] | §5.4 |
| Concolic execution: run on real values while carrying symbolic expressions beside them, recording a path condition at each branch | DART (Godefroid, Klarlund, Sen, PLDI 2005) [5] | §3: the trace is concrete, the formulas ride beside it |
| 0/1 specialisation: sizes 0 and 1 are constants, symbols are assumed ≥ 2 | PyTorch dynamic shapes [1], [6] | §4 S3 |
| Value ranges and modular facts about symbols, used to prove a guard always true and drop it | PyTorch `ValueRanges` [1]; TVM `arith::Analyzer` (ConstIntBound, ModularSet) [7] | §5.1 |
| Translation validation: check each produced result against the source instead of proving the producer correct | Pnueli, Siegel, Singerman (TACAS 1998) [8] | §4 S5-S7 |
| Differential testing of each operator rule against the real library | standard compiler-testing practice (as in [8]) | §12 |
| Keep size-dependent loops and branches INSIDE the program; specialising and guarding "has to recompile whenever the size changes", and unrolled loops grow with the iteration count | PyTorch control-flow operators (`cond`, `while_loop`, `scan`) [9]; Tempo (2025: loop and if nodes with symbolic bounds) [10] | §5.2a |
| Split the program where shapes stop being predictable into regions analysed independently | SoD2 §4.3 [3] | §5.2a regions |
| Grow a branch's other side the first time it is taken, attached where the paths part | trace trees: Gal and Franz (2006) [11]; TraceMonkey (PLDI 2009) [12] | §5.2a arms |
| A fixed limit on specialised versions, then the slow correct path | PyTorch `recompile_limit` (8 per function, then uncompiled) [13]; polymorphic inline caches (Hölzle, Chambers, Ungar, ECOOP 1991) [14] | §5.6 |
| The peak comes from replaying the allocator over the trace, not from a closed formula | xMem (2025) [15] and VeritasEst (2025) [16]: allocator simulation over a recorded trace, 5-10% error; SoD2 §4.4.1 [3]: the memory plan is generated at run time once sizes are known | §5.4 evaluate |
| A shape-only run of a diffusion model predicts its memory, because operator order and tensor shapes are set by the architecture and the shape, not the prompt | Xema (2026) [17]: one shape-only execution per (model, H, W, frames) template, planned offline, kept in a plan table the serving runtime reads | §3. Xema confirms the premise; it plans each template separately and does not handle a shape it has not planned, which is the gap this design's formulas close |
| Estimators that do not replay the real code under-estimate | 2026 comparison of Horus (analytic), PyTorch FakeTensor and GPUMemNet (learned) [18]: FakeTensor "consistently underestimates" (P50 error 1.16 GB, P99 6.82 GB over 2,030 models) because it misses allocator reservations and intermediate buffers; learned estimators fail on unseen layers | §3: the design traces the engine's real code with its own Meta kernels and allocator hook, and replays the graph-pool simulation, rather than estimate from a model description |
| Static address planning can beat the caching allocator (58-89% utilisation on diffusion) | Xema [17] | not used: §10, static offset planning changes the arena's behaviour, which is outside this design |

Rejected by the owner, and absent from this design: buckets (vLLM, SGLang, NVIDIA CUDA Graph guidance) and
planning at an upper bound (Nimble [20], TensorRT profiles, ExecuTorch). Both reserve more than the job needs.

### Tiled decoding: nobody publishes a memory model, so the design has its own
Searched 2026-12-16 [19]: ComfyUI and diffusers set a fixed tile size by hand, ComfyUI-TiledDiffusion picks one from
a table by VRAM size, and others decode whole and tile after an out-of-memory error. None predicts the memory
of a tiled decode. The engine already does better (it traces the real tiled decode, candidate by candidate),
and §5.8 turns that into a model evaluated per job.

### Probe 1: LibTorch's own symbolic sizes do not work in C++ (measured)
A throwaway program (scratchpad, not in the repo) on our pinned LibTorch 2.13: a C++ `c10::SymNodeImpl`,
symbolic-sized meta tensors, 84 operator calls. **10 passed, 74 failed.** Failing, among others: add, mul,
silu, linear, matmul, reshape, flatten, cat, chunk, softmax, sum, mean, conv2d, pad, interpolate, embedding
and `size()` itself ("TensorIterator does not support symbolic shapes; please implement this operator in
torch/_refs", "PyTorch was compiled without Python support"). LibTorch's C++ kernels hand symbolic shapes to
Python. **c10's symbolic layer is not used anywhere in this design.**

### Probe 2: LibTorch's C++ operator observer works (measured)
`at::RecordFunction` thread-local callbacks (the profiler's hook, a supported C++ API) report every operator
the dispatcher runs on meta tensors, nested ones included, with inputs and outputs:
`linear` → `view`, `t` → `transpose` → `as_strided`, `addmm`, `view`. The observer only observes; LibTorch's
kernels keep computing every result.

### Read in LibTorch 2.13's headers
A run-time hook for size reads on ordinary tensors exists only through the Python interpreter slot
(`TensorImpl::matches_python_custom` asserts the Python dispatch key). It is not used. Size reads in our model
code are controlled at build time (§4 S1).

### Read in our code
- **The Meta allocator hook** (lora.cpp:70-117) returns a `DataPtr` whose context is its own `Allocation`
  object. A tensor's storage therefore identifies exactly which allocation backs it.
- **The engine installs its own Meta kernels** (meta_operator_plan.cpp:324-335: resize_, convolution,
  index_select, reflection_pad2d, flip, native_layer_norm, native_group_norm, relu, abs.out, pow.Scalar,
  nan_to_num.out) so a Meta trace allocates in the same order as CUDA, temporaries included.
- **Execution requires each operator's plan to match its exact geometry** (convolution_plan.cpp:844,
  attention_plan.cpp:533/:569, nvfp4_native.cpp:229).
- **Training plans replay complete optimizer steps** (forward, loss, backward, update) on Meta with autograd
  (train_stages.cpp:2976-3030).
- **A plan has a part that does not depend on the job's shape** (weights: resident bytes, streaming ring,
  layouts, from the model's layout) and a part that does (the forward trace: peak, pool, outputs).
  `modes()` (h3_resource_plan.cpp:118) derives the resident and streamed alternatives from both.

---

## 3. The mechanism

**Trace once per code path, with every size carrying its formula. Evaluate per job.**

1. **The trace stays a real, concrete trace.** The model code runs on ordinary meta tensors at the job's real
   shape, exactly as today. LibTorch's kernels, our Meta kernels, our managed operators and the Meta allocator
   work unchanged.
2. **A shadow layout rides beside each tensor:** its sizes, strides and offset as expressions in the job's
   symbols. The operator observer applies one **shape rule** per operator to carry the layout from inputs to
   outputs (§6).
3. **Every allocation gets a formula.** Each allocation the Meta allocator makes is tied, through the storage
   it backs, to a tensor with a shadow layout, and recorded as `align(elements × item size)` in expressions.
4. **Every shape-dependent decision becomes a guard:** a recorded condition on the symbols (§4).
5. **The result is a template:** the ordered allocations (formula sizes) and frees, the library operators'
   geometries (formulas), the plan's fields (formulas over the trace's results), and the guards.
6. **Per job:** bind the symbols, check the guards, evaluate the formulas, replay the live-bytes and
   graph-pool simulation on the evaluated sizes, fetch the library operators for the evaluated geometries.
   No model code runs.
7. **Loops and branches live inside the template** (§5.2a). A loop whose count depends on the shape is one
   body and a count formula. A decision that depends on the shape is a branch whose other side is added the
   first time a job takes it. One template per op therefore serves every shape; a new trace is needed only
   for a side of a branch no job has taken yet.

**There are no buckets.** Every job gets its own numbers. Steps, batch, tokens, frames and sizes are all
just symbols.

---

## 4. Soundness: why a wrong plan cannot be used

A template is wrong in exactly two ways: a size that should be a formula was recorded as a constant, or a
decision that depends on a size was taken without a guard. S1-S4 stop both where they would arise. S5-S7
validate every template against real traces anyway.

**S1. Model code cannot read a size as a plain number without it being recorded.** ("Model code" means the
engine's C++ sources that implement the models, not the safetensors files, which this design never touches.)
- Traced code reads sizes only through `fb::dim` / `fb::shape` / `fb::numel` (they return `Dim`, which keeps
  the formula) or `fb::raw_size` (returns a plain number and records the guard "this size equals this value").
- **Enforced at build time** by an AST check (clang-query over compile_commands.json): in every engine source
  outside an explicit list of non-model files, a call of `at::Tensor::size`, `sizes`, `numel`, `nbytes`,
  `dim` on a tensor fails the build. The matcher is typed, so `std::vector::size()` is untouched. It runs as a
  CMake target beside the existing bus.take tripwire (CMakeLists.txt:646) wherever clang-query exists, which
  includes the dev host every commit is built on.
- Turning a `Dim` into a plain integer (`Dim::value()`), comparing two `Dim`s, or looping to a `Dim` records
  the guard at that moment.
- **`Dim::scalar()`** returns the number with no guard, for a size used only as an operator's scalar
  argument or a tensor's contents (coordinates, frequencies, scales). Sound on Meta: contents do not exist
  and scalar arguments never set a shape; misuse into a shape is caught by R1/R2.

**S2. An operator given plain integers where its inputs are symbolic is handled soundly.** The rule treats the
integers as constants, and records as guards whatever equalities the shapes then require (in a `view`, the
element counts of input and target must be equal).

**S3. 0/1 specialisation.** A symbol is never bound to 0 or 1. A size that is 0 or 1 on a job is a constant,
and which sizes are constants is part of the key's structure. Every symbol carries the range guard `≥ 2`.
Broadcasting, squeezing and contiguity then cannot change behaviour between two jobs of one template.

**S4. Decisions inside LibTorch that depend on size values are ported into the rules.** Whether a `reshape`
aliases or copies, whether `contiguous` copies, how many pieces `chunk` returns: the rule decides on the
shadow layout with the same algorithm LibTorch uses and records each comparison as a guard. §6 classifies
every composite operator the engine calls as "own rule" or "transparent: its decomposition reads ranks and
dtypes only".

**S5. Every rule is checked on every trace (R1).** The rule's output layout, evaluated at the trace's numbers,
must equal the layout LibTorch actually produced. A mismatch is an error: no template is made.

**S6. Every allocation must be explained (R2).** Each allocation must be tied to a formula that evaluates to
exactly its bytes at the trace's numbers. An unexplained allocation means no template is made.

**S7. Every template is validated against full traces (R3, R4).**
- **R3.** A template is never used along a dimension it has not been verified along. The first time a job
  brings a new value for a symbol, that job is ALSO traced in full before the template's answer is used, and
  the two are compared. After a symbol has varied and passed, checks are deferred and periodic (every 64th
  use, through the existing DeferredPlanChecks).
- **R4.** The comparison is one-sided: the template must never be under the full trace, and at most
  **32 MiB** over, for every byte field of every alternative; the numbers of events and of alternatives must
  be equal.

**S8. Any failure is loud and safe (R5).** The template is discarded, an error names the first differing
event and its operator, and that key is served by exact traces from then on (§5.6).

**An operator with no rule** makes the trace produce no template; its key is served by exact traces and the
log names the operator. A LibTorch upgrade that adds or renames operators therefore fails safe.

---

## 5. The components

### 5.1 `SizeExpr`: the expression engine
- **Values:** 64-bit integers, checked for overflow. Real-valued expressions for the cost fields.
- **Nodes:** constant; symbol; sum; product; floor division; modulo; min; max; the trace-result atoms
  `Peak(body)`, `Pool(body)`, `Slot(body, k)` and `Workspace(operator use)` (§5.4).
  Ceiling division and align-up are built from floor division.
- **Hash-consed:** equal sub-expressions are one node, and an evaluation computes each node once.
- **Normal form:** constants folded; sums and products flattened and sorted; a sum of products with integer
  coefficients over atoms. It exists for compactness and for recognising equal guards.
  **Correctness never depends on simplification:** evaluation is a tree walk.
- **Symbols** carry what the family declares: a name, a lower bound (≥ 2), an upper bound, and a modulus and
  residue (a latent height from a picture height that is a multiple of 8, a frame count of the form 8k+1).
- **The analyzer** proves a relation always true or always false from the symbols' bounds (interval
  arithmetic) and modular facts. A guard it proves true is dropped; one it proves false makes the trace an
  error. Everything else is kept as a guard and evaluated per job.

### 5.2 `Dim`, `Quantity` and the accessors: how code carries formulas
- **`Dim`** is a size: its value, and its `SizeExpr` (null when constant or outside a trace). Arithmetic on
  `Dim` builds expressions. Outside a trace it is plain integer arithmetic with no allocation.
- **`Quantity`** is the same for bytes, counts and costs. The plan builders' arithmetic is done in it.
- **Reading sizes:** `fb::dim(t, i)`, `fb::shape(t)`, `fb::numel(t)` return `Dim`s from the shadow layout.
  `fb::raw_size(t, i)` returns a plain integer and records the equality guard.
- **Shape-taking operators** have thin wrappers that take `Dim`s and hand the formulas to the trace:
  `fb::view`, `reshape`, `expand`, `empty`, `zeros`, `ones`, `full`, `arange`, `narrow`, `slice`, `pad`,
  `interpolate`, `repeat`, `unflatten`, `randn`. Called with plain integers they behave as S2 describes.
- **Decisions:** comparing `Dim`s returns a plain `bool` from the values and records the guard.
  `Dim::value()` records an equality guard. `fb::min` / `fb::max` build min/max nodes and record nothing.

### 5.2a Loops, regions and branches inside a template
The research is plain that a template per code path is the weak form (§2). A template holds its control flow.

- **Loops: `fb::plan_repeat(count, body)`**, for a loop whose iterations are identical in shape. The sampling
  loop of every family is one (its count the step count), and so is H3's 8,192-row chunking (§1).
  - The body is traced once and stored once, with `count` as a formula. Two kinds are accepted, both
    measured in the traces (Open questions, Q-D): a **balanced** body (live bytes equal before and after a
    pass) and a **growing** body (every pass leaves the same allocations live: a tile's result, a saved
    hidden state). A body whose passes leave different amounts live is an error.
  - **Evaluation replays passes until the allocator's state repeats, then skips the rest exactly.** The
    state is live bytes, peak, pool, the free-slot multiset and the live allocations' sizes. Best-fit slot
    reuse makes the first passes differ (a balanced pass can take different slots than the one before it),
    so replaying one pass and multiplying is NOT exact; the traces show the state settles after 1 to 3
    passes, after which every pass is the same transition. A free of an allocation made in a skipped pass
    frees the corresponding allocation of the replayed passes, lined up from the loop's end (the last
    skipped pass is the last replayed pass, the one before it the replayed pass before that). For a growing body the per-pass rise of live,
    peak and pool is measured once settled and extrapolated over the remaining passes (live and pool rise
    by the kept bytes per pass). Operator invocations and compute are multiplied by `count`. Verified exact
    on the largest SDXL, H3 DiT and H3 VAE decode traces (Q-F).
  - A loop with a different last iteration is two calls: the full iterations, then the remainder.
- **Regions: `fb::plan_region(name, body)`**, a stretch of the trace that is planned on its own.
  - Each alternative of a plan (each tiling candidate, each query-tile setting) is a region, and so is each
    part of a forward that a decision can change (a decode's tile loop, a DiT's one step).
  - A region's interface is what is live when it starts and when it ends (which allocations, with their
    formulas). The trace records it.
  - Decisions inside a region produce variants of THAT region only. Two regions with two variants each are
    four combinations served by four stored variants, not four templates.
- **Branches.** A shape-dependent decision (S1's recorded comparisons, S4's alias-or-copy) inside a region
  is a branch point. A branch point is identified by its code site (the accessor's or rule's caller), so a
  branch that recurs in every block of a model (the NVFP4 row padding, §1) is one decision, not one per block.
  - The traced side is stored as one arm with its condition. A job whose numbers take the other side is
    traced, and the new arm is attached at the branch point (a trace tree). The stretch before the branch is
    shared.
  - An arm must leave the region with the same interface as its siblings. If it does not, the region is not
    separable there, and the arm is stored as a variant of the enclosing region.
- **The list of alternatives is computed per job by the same plain code as today** (the tile candidates of a
  size, the batch sizes to try). It is arithmetic, it needs no trace, and each alternative it names is looked
  up as its own region with the tile size and batch as bindings. A size with 9 candidates and a size with 15
  use the same stored regions.
- These replace the two `replay` skips in tiled_vae.cpp, and give LTX's `decode_tiled` and the upscaler the
  same.

### 5.3 `PlanTrace`: the one tracer
One scope that owns the Meta allocator hook, the operator observer, the shadow-layout table, the event list,
the guards, and the one copy of the live/peak/graph-pool simulation.

- **Shadow layouts** are kept per tensor (keyed by its `TensorImpl`, validated by a weak reference so a reused
  address is never mistaken for a live tensor). A tensor with no entry (a weight, a constant) is all constants.
- **The observer** is an `at::RecordFunction` thread-local callback, installed for the scope, needing inputs
  and outputs. At an operator's start it records the inputs' layouts; at its end it applies the rule to the
  outputs and performs R1.
  - The outermost operator that has its own rule owns the call; operators nested inside it are not ruled
    again.
  - A transparent composite (§6) is passed through, and its nested operators are ruled.
- **Allocation attribution.** The allocator records each allocation with a sequence number. At the end of the
  operator that made it, each output tensor's storage context names its allocation, and the allocation's
  formula is `align(elements of the tensor's layout × item size)` (for `resize_`, the grown output's layout).
  - Our own Meta kernels and managed operators create their outputs and temporaries through `fb::empty` and
    the other wrappers, so each is its own ruled operator.
  - A library workspace (`MetaOperatorPlanningScope::workspace`) is recorded as `Workspace(operator use)`.
  - R2 is checked at each operator's end.
- **Frees** are recorded when the `Allocation` object is destroyed, as today.
- **Library operators** (convolution, attention, Sage, NVFP4, fused kernels) record an **operator use**: the
  kind, the geometry as formulas, and the flags. Their output layouts come from their own code, now in `Dim`.
  **Every allocation a library operator makes while it plans or runs** (its workspace, flash attention's
  split-KV buffers, cuBLASLt scratch) is recorded as the operator use's, and at evaluation comes from the
  operator prepared for the evaluated geometry (§5.5), not from a formula: those sizes follow the kernel's
  own choices (occupancy, SM count), which are made in floating point and per card.
- **The simulation** (live, peak, best-fit graph pool, slot sizes) runs online during the trace, as today, and
  again per job on the evaluated event list. It is the same function.
- `MetaAllocationTraceScope` and `ResourceLiveness` both become thin uses of `PlanTrace`. The hand-written
  plans (`ResourceLiveness::tensor(shape, dtype)`) record events directly with `Dim` shapes.

### 5.4 `PlanDraft` and `PlanTemplate`
- **`PlanDraft`** is what a family's trace code fills in place of `StageResourcePlan`: the same fields, with
  every byte, count and cost field a `Quantity`. The builders' existing arithmetic carries over
  (`finish_trace`: output bytes; pool = `Pool(body)`; activation = `Peak(body)` − output − library workspace).
  One `finish_trace` in `PlanTrace` replaces the copies in every builder.
- **A body** is one traced region: its events, repeat regions and operator uses. Alternatives that share a
  forward (resident and streamed depths from `modes()`) share a body. Each tiling candidate has its own.
- **`PlanTemplate`** holds: the symbols; the regions, each with its arms and their conditions (§5.2a); one
  draft per kind of alternative (constant fields as values, shape-dependent fields as expressions over the
  symbols and the regions' atoms); for each symbol, whether it has been verified (R3).
- **`evaluate(bindings)`**:
  1. checks the range and modular facts, and walks each region's branch conditions to pick its arms (an arm
     not yet stored means this job is traced, and its trace adds the arm);
  2. evaluates the operator uses' geometries, and takes their prepared operators and workspace bytes from the
     process-wide operator cache (§5.5);
  3. evaluates the events and replays the simulation over them (loops replayed until their state repeats,
     then skipped exactly, §5.2a), giving `Peak`, `Pool`, `Slot`;
  4. evaluates each alternative's fields into a `StageResourcePlan`.
  The result has the same fields a full trace produces, operator plans included.

### 5.5 The operator cache
- `prepare_convolution`, `prepare_attention`, `prepare_linear` and `prepare_sage_attention` already cache per
  exact geometry, through weak references kept alive by the plans that use them.
- They get one process-wide strong LRU (4,096 entries per kind) in front, so a prepared operator outlives the
  plans that used it.
- An evaluated geometry not yet in the cache is prepared on the plan worker that evaluated it, once per
  process. Preparing a whole VAE's convolutions measured at most ~0.1 s (§1).
- Execution is unchanged: the committed plan carries operators for the job's exact geometry.

### 5.6 `PlanKey` and `PlanCache`
**`PlanKey`** is built from typed fields only.
- Added by PlanKey itself: the family and op; the card's MODEL (`kernel_tuning::card_model`, not its index or
  UUID, so identical cards share); the workspace grant; cuDNN determinism and TF32, cuBLAS TF32; the weights'
  LAYOUT hash (names, shapes, dtypes; LoRA factor shapes included; never contents or labels).
- Added by the family through typed setters (`flag`, `choice`, `count`, `layout`): the settings that change
  which code runs, and the job's structure (how many prompts, references and keyframes; which sizes are 1).
- Sizes are not in the key; they are the bindings. There is no free-text setter. `generate_plan_signature`
  is deleted.

**`PlanCache`** is one burrow-wide cache with two tiers.
- **Template tier:** key → one template. Each of its regions holds at most 8 arms (PyTorch's own limit for
  specialised versions of one function, §2). A region that would need a 9th logs an error naming it, and that
  key is served by the exact tier. With loops and branches held inside the template this limit is an alarm
  for a size that got pinned to one value, not a working budget.
- **Exact tier:** key + bindings → the plans of a full concrete trace (today's behaviour, with correct keys).
  It serves training, any key whose template failed S5-S8, and any key past the arm limit.
- **Memo:** key + bindings → evaluated plans (4,096 entries), so a repeated shape skips even the evaluation.
- One build per key and bindings at a time (the shared-future scheme `ResourcePlanCache` has now).
- Holds R3's verification and the periodic checks (`DeferredPlanChecks`, already written).

### 5.7 `PlanFamily`: one interface for every family
```
class PlanFamily {
    // The typed key; the symbols with their values, bounds and moduli; the stage inputs as layouts.
    virtual PlanSpec spec(const Stage&, const Gpu&, const std::vector<torch::Tensor>& inputs) const = 0;
    // Runs the model code once inside a PlanTrace and fills one PlanDraft per alternative.
    virtual void trace(const PlanSpec&, PlanTrace&, std::vector<PlanDraft>&) const = 0;
    // The per-job parts: retained components, prepared models, LoRA factor owners, host owners.
    virtual void finish(std::vector<StageResourcePlan>&, const Stage&) const;
    // false: this family is served by the exact tier only.
    virtual bool templated() const { return true; }
};
std::vector<StageResourcePlan> plan_stage(const PlanFamily&, const Stage&, const Gpu&, inputs);
```
- `plan_stage` is the only entry point: spec → memo → template (guards, evaluate, R3) or trace → finish.
- `finish` replaces the three "attach the owners" copies.

---

### 5.8 The memory model of a tiled decode (ours; none is published)
Three loops tile today, each with its own tile arithmetic: the SDXL-class decode and encode (tiled_vae.cpp),
LTX's `decode_tiled` (ltx_vae.cpp:342) and the upscaler (upscaler_cache.cpp:433). All three already keep
every tile the same shape, edges included. They move onto one model.

- **One tile-start function, `fb::tile_starts(extent, tile, overlap, minimum stride)`,** used by all three.
  It returns the starts and their count as a formula:
  `1` when the tile covers the extent, otherwise `1 + ceil((extent − tile) / stride)` with
  `stride = max(minimum stride, tile − overlap)`. The trace checks the formula against the list it built.
- **A tiled decode is four parts**, each a region:
  1. the canvas (the accumulator and the blend weights, or the result tensor), sized by the whole picture;
  2. the full tile groups: one body of `tile batch` tiles, repeated `floor(tiles / tile batch)` times;
  3. the last, smaller group when `tiles mod tile batch` is not zero: one more body;
  4. the finish (the division by the weights, the crop).
- **A tile group's body depends on the tile size and the batch, never on the picture size**, because every
  tile has the same shape. So one stored body serves every picture that uses that tile size, and its
  convolutions are the same prepared operators.
- **The peak** is the replay of those parts in order: the canvas stays live under the tile body's own peak.
- **LTX's windows in time** (ltx_vae.cpp, `decode_window_frames`) are a second loop inside each layer: the
  window length is `max(2^30 bytes / bytes of one frame, 4 × halo)`, a formula of the shape, and "the clip
  fits one window" is a branch. Both are held as §5.2a describes.
- **What the scheduler gets** is unchanged: one alternative per candidate tile size and batch, each with its
  durable and workspace bytes, from which it picks the largest tile that fits the card.

## 6. Shape rules: every operator the engine calls

The inventory is from the 62 model and pipeline sources (39,463 lines): 86 LibTorch free functions and 101
tensor methods, plus the arithmetic operators. Rules are written per class. Each rule is a few lines over
layouts; R1 checks it on every trace and §12's differential test checks it against LibTorch over random
shapes.

| Class | Rule | Operators |
|---|---|---|
| Elementwise, one input | output layout = input layout | silu gelu sigmoid tanh sin cos exp log sqrt rsqrt abs neg floor ceil round reciprocal square relu leaky_relu softplus acos isnan isfinite logical_not nan_to_num clamp clamp_min clamp_max pow(scalar) softmax, and their in-place forms |
| Elementwise, broadcasting | sizes broadcast dimension by dimension; two different non-constant expressions meeting record an equality guard | add sub mul div pow where addcmul masked_fill logical_and logical_or bitwise_and bitwise_right_shift eq gt, the arithmetic operators, and their in-place and `_out` forms (an `_out` form grows the output through `resize_`) |
| Reductions | reduced dimensions removed or kept as 1 | sum mean std amax max min median norm linalg_vector_norm any all argmax cumsum cumprod aminmax topk (its `k` a constant) |
| Matrix products | `[..., n, m] × [..., m, p]`, batch dimensions broadcast, inner sizes guarded equal | mm bmm addmm baddbmm matmul linear outer einsum (own rule from its equation) _scaled_mm |
| Joining and splitting | sum along the joined dimension, others guarded equal; pieces from the split size | cat stack split unbind chunk (own rule: its piece count is a guard) |
| Views | sizes, strides and offset computed as expressions; no allocation | view view_as reshape (own rule, below) flatten unflatten squeeze unsqueeze transpose t permute movedim expand expand_as narrow slice select as_strided detach real |
| Indexing | the output's sizes from the index layouts | index index_select index_put_ index_copy_ gather scatter_ put masked_select and nonzero (data-dependent: no rule, never in a traced path) |
| Copies and casts | output layout = input layout, contiguous; a no-op when LibTorch aliases | to clone contiguous (own rule) copy_ |
| Factories | sizes from the wrapper's `Dim`s | empty zeros ones full randn arange linspace eye tensor from_blob empty_like zeros_like ones_like full_like randn_like empty_strided |
| Padding and resampling | each padded side added; output size from the given size or scale | pad constant_pad_nd reflection_pad2d upsample_nearest2d upsample_bilinear2d avg_pool2d pixel_shuffle pixel_unshuffle roll flip repeat repeat_interleave (with an integer count) meshgrid |
| Normalisation | output = input; our Meta kernels' scratch tensors through `fb::empty` | layer_norm group_norm native_layer_norm native_group_norm native_batch_norm |
| Library operators (ours) | output layout and an operator use, from our own `Dim` code | convolution conv1d conv2d conv3d conv_transpose1d, managed attention (flash, efficient, math, Sage), NVFP4 linear, FP8 fused kernels |
| Scalar readers | never in a traced path; an error if reached | item equal searchsorted linalg_cholesky cholesky_inverse result_type |

**Composites with their own rule** (their decomposition reads size values): `reshape` and `flatten` (alias or
copy, decided by LibTorch's `computeStride` algorithm on the shadow layout, each comparison a guard),
`contiguous`, `chunk`, `einsum`, `repeat_interleave`.
**Transparent composites** (their decomposition reads ranks, dtypes and optional arguments only; their nested
operators are ruled): linear, matmul, softmax, split, stack, meshgrid, where, clamp, to, expand_as, view_as,
movedim, std, norm, pad, layer_norm and group_norm (ours), and the arithmetic operators.

**Backward operators** (autograd nodes) are not ruled. Training is served by the exact tier (§7).

---

## 7. Every family

Symbols are declared by each family's `spec()` with bounds and moduli. A size of 1 is a constant and part of
the key's structure (S3). "Structure" below means typed key fields.

| Family and op | Symbols | Structure in the key | Notes |
|---|---|---|---|
| **SDXL** text encode | chunks per prompt `C` | number of prompts, emphasis mode | hand-written plan moved to `Dim` |
| **SDXL** denoise (base, hires) | latent `LH`, `LW`; batch width `B`; chunks `C`; steps `S` | sampler class, cache interval on/off, regional prompt count, UNet layout, fp8 settings, query-tile alternative | the two attention query-tile alternatives stay two bodies |
| **SDXL** VAE decode/encode | latent or pixel `H`, `W`; tile batch | VAE layout, tile size and overlap settings | each tiling candidate is a body; tiles through `plan_repeat` |
| **SDXL** upscale (ESRGAN) | input `H`, `W`; batch | RRDB layout, tile pad, tile override, channels-last | tiles through `plan_repeat` |
| **Anima** text encode | Qwen tokens and T5 tokens per prompt | number of prompts, schedule and region structure | |
| **Anima** DiT | latent `LH`, `LW`; text tokens; steps `S` | DiT layout, Sage/fused/cfg-interval/fbcache settings, regions | |
| **Anima** VAE, hires encode, init latent | pixel or latent `H`, `W` | VAE layout, tile settings | as SDXL VAE |
| **MOSS** text encode | tokens per prompt | number of prompts, reference count | |
| **MOSS** DiT (base, hires) | latent `LH`, `LW`; text tokens; each reference's `RH`, `RW`; steps `S` | DiT layout, reference count, LoRA factor layout | |
| **MOSS** VAE decode, hires encode, ref encode, init latent, ESRGAN | `H`, `W` | VAE layout, tile settings | the 3,503-build op of §1 |
| **H3** text encode | text tokens `T` | encoder layout, cached-embedding flag, stream setting | resident and streamed bodies |
| **H3** image encode | each keyframe's and reference's `H`, `W` | counts of keyframes and references, refine pass | |
| **H3** DiT (first pass, refine) | `LT`, `LH`, `LW`; text tokens `T`; audio length `A`; each reference grid; steps `S` | DiT layout, keyframe and reference counts, refine flag, VDN/Sage/veda/fbcache settings, LoRA factor layout | `h3_vdn_min_frames` and the "≤ 5 s stays resident" rule are guards on `LT` |
| **H3** VAE decode, audio decode | latent `LT`, `LH`, `LW`; audio `A` | VAE layout | |
| **LTX** text encode, connect | context tokens `T` | negative-prompt flag, encoder layout | the five output-projection alternatives (resident, or streamed in 512/256/128/64 rows) stay five alternatives over one body |
| **LTX** DiT | `LT`, `LH`, `LW`; context tokens `T`; audio length; steps `S` | negative-prompt flag, I2V flag, DiT layout, Sage/eta/fbcache/schedule settings, resident and stream lists, LoRA factor layout | |
| **LTX** VAE decode/encode, image encode | `LT`, `LH`, `LW` | VAE layout | spatial and temporal tiles through `plan_repeat`: the 5.8 s op of §1 |
| **LTX / H3** video encode (NVENC) | — | — | not a cached plan today (it reads the live NVENC pool); unchanged |
| **Tagger** | grid `GH`, `GW` | JTP-3 layout | the seat sizing evaluates the template per grid in place of ~5,000 traces |
| **Embedder** (Gemma vision) | patch grid `PH`, `PW` | layout | |
| **Text embedder** (Qwen3) | batch `B`, tokens `T` | layout | |
| **Background remover** | none (fixed 1024×1024) | layout | one exact plan |
| **Training** (SDXL and Anima: segment, text, latents, preview, validate) | — | batch shapes of the segment, adapter type and rank, checkpointing, graph and micro-batch modes, optimizer | **exact tier** (`templated()` false) |

**Why training is on the exact tier.** Its plans replay forward, loss, backward and update with autograd.
Backward operators are LibTorch's derivative formulas, which pass concrete sizes between themselves; ruling
them would mean rules for every backward operator. Training's sizes are the trainer's fixed aspect buckets
(`bucket_shapes`, train_dataset.cpp:97) and repeat exactly from segment to segment, so the exact tier with a
correct key reuses every plan after its first build. Today every segment rebuilds.

---

## 8. Kept on disk
- **Where:** `<cache dir>/plans/<build hash>/`. At startup every other directory under `<cache dir>/plans/` is
  removed.
- **The build hash** is ONE SHA-256 over the burrow binary, every file mapped into the process (from
  /proc/self/maps: path, size, modification time, inode) and the CUDA runtime, cuDNN, cuBLASLt and driver
  versions. It is computed once at startup and kept for the whole run.
- **Files:** per key, `<key digest>.tpl` (its templates and their verification state) and
  `<key digest>.exact` (its exact-tier plans that have been reused at least once).
- **Format:** a header (magic `FBPL`, format version, payload length), the payload, and the payload's
  SHA-256. The payload is length-prefixed fields in the canonical little-endian encoding `ContentDigest`
  already uses:
  - the key's text (compared on load: a digest collision is detected, not trusted);
  - the symbols (name, bounds, modulus, residue);
  - the expression nodes in dependency order;
  - the bodies (events, repeat regions, operator uses);
  - the alternatives' drafts; the guards; the verified symbols.
- **Writes** go to a temp file, then rename. A file that fails its length, checksum or version is ignored and
  rewritten.
- **Read** lazily, the first time a key is asked for. A loaded template keeps its verification state and gets
  the periodic checks.
- Prepared library operators are not stored: they hold live library objects and cost at most ~0.1 s per
  model per process.

---

## 9. What is deleted
- `ResourcePlanCache`, `shared_resource_plans`, `shared_model_plans`, `Stage::resource_cache_`,
  `cached_resource_plans`: replaced by `PlanCache` and `plan_stage`.
- `generate_plan_signature`, `DenoiseTemplateKey`, `sdxl_denoise_template_key` and every per-site key:
  replaced by `PlanKey`.
- `MetaAllocationTraceScope`'s and `ResourceLiveness`' own simulations: one copy in `PlanTrace`.
- The per-builder `finish_trace` arithmetic: one in `PlanTrace`.
- The two `replay` skips in tiled_vae.cpp: `plan_repeat`.
- The three copies of tile-start arithmetic (tiled_vae.cpp `compute_tile_starts`, ltx_vae.cpp `decode_tiled`,
  upscaler_cache.cpp): one `fb::tile_starts` (§5.8).
- `prewarm_h3_dit_resource_plan` and its std::async: the DiT's plan is an evaluation.
- Commit 85ad69c6's bucket logic (`kH3DitTextBucket`, `kLtxDitContextBucket`, the padded inputs). Its
  `h3_build_pack` de-duplication stays.
- Commit 93ed4f6c's `plan_cache_store.hpp` (a header with no implementation): replaced by the store of §8,
  which keeps its definition of the build hash. The `ConvolutionPlan::workspace_limit()` / `tuned()` and
  `LinearPlan::workspace_limit` fields it added are removed: operators are prepared from evaluated
  geometries, never restored from disk.

---

## 10. Decisions and their reasons

| Decision | Reason |
|---|---|
| Our own symbolic layer; c10's is not used | Probe 1: 74 of 84 operators fail in C++ without Python |
| The trace stays concrete, with formulas beside it | every LibTorch kernel, Meta kernel and allocator path keeps working; every formula is checked against a real number as it is made (S5, S6) |
| Size reads enforced at build time, not hooked at run time | LibTorch's only run-time hook needs the Python dispatch key. The owner kept the build check (2026-12-16); it costs build time only |
| 0/1 specialisation | removes the guards broadcasting and contiguity would otherwise need (PyTorch's own choice) |
| Tolerance: never under, at most 32 MiB over | the owner's "within a few dozen MB"; one-sided so a template can never cause an OOM |
| R3: verify before use along each new dimension | a template has proved itself on real traces before the scheduler relies on it |
| Loops and branches inside the template, regions planned independently | the research (§2): specialise-and-guard recompiles on every size change; PyTorch, Tempo and SoD2 all keep the control flow in the program |
| 8 arms per region, then the exact tier | PyTorch's `recompile_limit` default; a region that splits more often has a size pinned to a value |
| Our own memory model for tiled decoding (§5.8) | none is published (§2); the engine's traced tiled decode is already exact, and the model keeps it exact per job |
| Training on the exact tier | §7 |
| Prepared operators cached in the process, not on disk | they are live library objects; ~0.1 s per model per process |
| Card model in the key, not the card index | identical cards share templates and plans |
| Static offset planning is not part of the plan system | it changes how the arena places tensors at run time, which is the arena's design; this design leaves the arena's behaviour exactly as it is, with the same sizes arriving in the same order |
| LibTorch stays at 2.13 for this work | an upgrade is its own task; an unknown operator fails safe (§4) |

---

## 11. Order of writing (one pass with the rest of the plan, after sign-off)
1. `SizeExpr` and its analyzer; `Dim`, `Quantity`, the accessors and wrappers; the AST check.
2. `PlanTrace`: observer, shadow layouts, allocation attribution, the one simulation, repeat regions; the
   shape rules of §6; our Meta kernels and managed operators moved to `Dim`.
3. `PlanDraft`, `PlanTemplate` and its evaluation; the operator cache's LRU.
4. `PlanKey`, `PlanCache` (both tiers, the memo, R3 and the periodic checks), the disk store, `PlanFamily`,
   `plan_stage`.
5. Every site of §0 moved onto `PlanFamily`, and everything in §9 deleted.
6. Model code moved to `Dim`, family by family, in the order of §1's measured cost: H3 (text, DiT, VAE
   decode), SDXL (denoise, VAE, CLIP), LTX (VAE decode, DiT, text), MOSS, Anima, upscaler, tagger, embedders.
   The AST check is switched on for a family's files as that family is moved.
   Scale: about 3,600 lines in src/ call a size-like method (`size`, `sizes`, `numel`, `nbytes`, `dim`),
   container calls included; the ones on tensors in traced code are the ones changed.

Every family is correct at every step: a family not yet moved is served by the exact tier with its new key.

---

## 12. Tests and acceptance (in plan section 5, after the audit)
- **No cost when a job runs:** outside a trace the accessors return the plain number and no observer is
  installed. Accepted: the testset's per-stage run times within noise of the current build.
- **Rules, differential:** a unit tool runs every rule of §6 against LibTorch on meta tensors over random
  shapes and compares layouts. Seconds of CPU.
- **Expressions:** the analyzer's proofs and the evaluator against brute force over small ranges.
- **Agreement:** for each family, template answers against full traces across §1's prod distributions of
  size, frames, tokens and steps. Accepted: never under, at most 32 MiB over, equal event and alternative
  counts, on every sample.
- **Reuse:** traces per op over a testset run and a prod-shaped run. Accepted: a trace only on a new code path
  or a symbol's first variation; for each templated op, one template per key and at most 8 arms in any region.
- **Time:** stage Ready to plan, per op, against §1. Accepted: a template evaluation takes at most 2 ms at the
  99th percentile for every op, measured on Glucose.
- **Safety:** a size read through `Dim::value()` pins its template; a raw `Tensor::size` in a model file fails
  the build; a rule deliberately broken is caught by R1; an operator with no rule sends its key to the exact
  tier.
- **Disk:** a restart reloads templates with their verification state; a changed binary removes the old
  directory.
- **End to end:** the canonical testset unchanged; no OOM; no stage reserves more than 32 MiB over what the
  current build reserves for the same job.

## 13. How to run the proofs, and what a new family needs

Every answer in "Open questions" was measured with the tools below. They must be rerun, and pass, whenever a
family is added or a family's model code changes, before that family is templated. The tools live in
`tools/testset/plan_paths/`.

### 13.1 Capturing traces (Glucose)

1. Turn tracing on: add `plan_trace_dir = /home/makefoxbot/dev/foxburrow-cpp/logs/plan_traces` under
   `[scheduler]` in `conf/foxburrow.ini`. With it set, every plan build writes its whole trace there
   (`PlanStructureScope`, lora.cpp). It is off in normal service: remove the line afterwards.
2. `sudo -n systemctl restart foxburrow.service`, then **wait until `http://127.0.0.1:15888/` answers**
   (about 20 s) before sending jobs. Started too early, every job fails with "connection refused"
   (2026-12-16, run 4f97b4a2).
3. Run the job set: `python3 tools/testset/run_testset.py --config <ini>`. The config is passed with
   `--config`, not as a bare argument. `plan_paths.ini` runs `fb_plan_paths.jsonl`; copy it and change `set =`
   to run another job set (e.g. `coverage.jsonl`). `run_deadline_s` must cover the set.
4. Remove the `plan_trace_dir` line and restart again.

One background command does all four steps (the wait is the `curl` loop):
```
sed -i '/^\[scheduler\]$/a plan_trace_dir = /home/makefoxbot/dev/foxburrow-cpp/logs/plan_traces' conf/foxburrow.ini &&
sudo -n systemctl restart foxburrow.service &&
for i in $(seq 1 120); do curl -s -o /dev/null -m 2 http://127.0.0.1:15888/ && break; sleep 5; done;
python3 tools/testset/run_testset.py --config <ini>;
sed -i '/^plan_trace_dir = /d' conf/foxburrow.ini && sudo -n systemctl restart foxburrow.service
```

A trace file is named `testset-<run>-<job index>~<stage>.<op>.cuda<N>.trace`. The tools find each trace's
job (model, width, height, frames, steps) in `logs/testset/<run>/selected_jobs.jsonl`, which the runner
writes, so traces from any number of runs and job sets can share one directory. The file format (`T`, `E`,
`D`, operator ids, `a<asked>/<charged>`, `f<n>`, `r`/`q`, `g<t>.<n>`) is documented in
`include/foxburrow/meta_allocation_trace.hpp`.

**Traps found while building the tools** (each once gave a wrong answer):
- Meta allocations are numbered **from 1** (`++trace.allocations` runs before the index is taken);
  ResourceLiveness allocations (`r`/`q`) from 0.
- The `asked` bytes are already rounded up to 512. A tensor's bytes are `align512(numel x itemsize)`.
- `traces.py` caches parsed traces in the temp directory keyed by `PARSER_VERSION`, path, size and mtime.
  **Bump `PARSER_VERSION` on any parser change**, or the old parse is served.
- A trace's structure signature is a blake2b digest: Python's `hash()` of strings changes between processes.
- Traces differ between card models (5080 vs 5090: workspace sizes and LTX streaming). Compare traces of one
  card model only; the card model is in the key.

### 13.2 The questions (`prove.py <trace dir> <question> [file-name substring]`)

The substring picks an op or a model (e.g. `sdxl_denoise_base.cuda`, `ltx_dit_sample`). Python buffers the
output when it is redirected to a file, so a long run prints nothing until it finishes. Runs over every op
take up to about 50 minutes: run them in the background.

| Question | What it checks | Passes when | Result 2026-12-16 |
|---|---|---|---|
| `qa` | Every allocation is the storage of a tensor that its operator, or an operator enclosing it, returns | 0 unexplained | 7.33 M allocations, 31 ops: 0 unexplained |
| `qsim` | The replica of the engine's Meta allocator (512 alignment, best-fit graph-pool slots) reproduces each trace's peak and pool | equal to the byte on every trace | 420 of 420 |
| `qdet` | The same stage at the same sizes gives the same trace | identical within one card model | 61 of 86 pairs identical; all 25 differences are 5080 vs 5090 |
| `qb` | Within one structure seen at 4 or more sizes, every dimension of every allocated tensor is a formula in §5.1's language | everything fits except library byte workspaces (§5.5) | SDXL denoise: 5,187 of 5,223, the other 36 workspaces; every op: being run |
| `qc` | Leave one size out: fit on the other sizes, predict the held-out size, replay the allocator, compare peaks. `--why` lists mispredicted allocations | never under, at most 32 MiB over | SDXL denoise: 12 of 12 to the byte |
| `qfix` | Exact loop skipping: the allocator state settles after 1-3 passes, and skipping the rest gives the same peak and pool | 0 "SKIP CHANGED THE RESULT" | 0 failures on every op; prints the share of events still replayed |
| `qd`, `ql` | Earlier loop reports | (superseded by `qfix`: `ql`'s two-pass column cut passes by age and is invalid) | |
| `dump` | Writes the largest trace of each named file as events for `evalbench` | | |

Evaluation time: `prove.py <dir> dump <trace files>` writes `<name>.events` to the temp directory; build
`g++ -O2 -std=c++20 tools/testset/plan_paths/evalbench.cpp -o evalbench` and run `evalbench <events
files>`. It times formula evaluation plus allocator replay on the whole event list (no loop skipped, the
worst case), with the engine's linear slot scan and with an ordered multiset. Multiply by the share of events
`qfix` says are still replayed. The bar is 2 ms (§12).

Other tools: `analyse.py` (live answers while a run is going), `report.py` (code paths per op from the
daemon's `[plan-structure]` lines), `diff.py` and `converge.py`/`converge.sh` (where two traces split, and
whether the split is local).

**What the fit needs as symbols:** the family's real inputs as `spec()` declares them (§7): each prompt's
token count, each reference's grid, frames, steps. `symbols_of` takes the job's width, height, frames and
steps plus every integer in the trace header, and a header can hide a symbol (MOSS packs the positive and
negative prompts into one text tensor, so neither prompt's own length appears). When a value fails to fit,
first check by hand whether a real input is missing before concluding the formula does not exist.

**What the fit needs from the job set:** two sizes fit too many formulas, so `qc` needs **at least 8 sizes**
per model and op. Rounding is only visible at sizes that separate it: include sizes whose latents are **not
multiples of 8** (in pixels, not multiples of 64), or a ceiling and a floor division give the same numbers and
the fit may pick the wrong one. With 8 sizes all multiples of 64, SDXL's 1000x1304 was predicted 27 MiB under;
with 4 such sizes added, it was predicted to the byte.

### 13.3 Adding a new model family

**In the code** (§5 and §6):
1. The family's model code reads sizes only through `Dim` (S1). A raw `Tensor::size` in a model file fails the
   build. A size used only as an operator's scalar argument or a tensor's contents (RoPE coordinates,
   frequencies, timestep tables, scales) is read with `Dim::scalar()`, which records no guard. Every other
   read records its guard.
2. Every operator it calls has a shape rule in §6, checked by the differential unit tool. An operator with no
   rule sends the family's keys to the exact tier.
3. Library operators (kernels, cuBLASLt, attention, NVFP4, convolution) record an operator use, and their
   allocations come from the operator prepared for the evaluated geometry (§5.5). Never write a formula for a
   library workspace.
4. Every branch on a size is a condition the analyzer holds: a comparison, a modular fact, or a loop count
   (Q-E). **Any shape decision made in floating point** (a `log`, `sqrt`, `round` or occupancy ratio that
   chooses a shape) cannot be a formula: rewrite it in integer arithmetic, or the family's keys go to the
   exact tier, as Veda's do.
5. `spec()` declares its symbols with bounds and moduli, and its structure fields (§7). Add its row to §7.

**In the job set** (add to `make_set.py`'s output, or a set like `coverage.jsonl`):
- at least 8 sizes per op, from the smallest prod size to the largest, both orientations, including sizes
  whose latents are not multiples of 8, and every size the family snaps to (multiples of 16, of 32 and so on);
- every weight format it ships in (bf16, fp8, NVFP4, int8 and so on);
- every setting that changes which code runs: prompt length (chunks), negative prompt, CFG 1, LoRA, cache
  interval, img2img or reference inputs, hires; for video, each length class and the largest prod shape;
- run on both card models (the trace differs per card model; each must pass on its own).

**Then** capture traces (13.1) and run, for the family's ops: `qa` (0 unexplained), `qsim` (every trace exact),
`qdet` (identical within a card model), `qb` (everything but workspaces fits), `qc` (never under, at most 32
MiB over, on every held-out size), `qfix` (0 failures), and `evalbench` (under 2 ms with the loops skipped).
Record each result in "Open questions" when it is measured. An op that fails any of them stays on the exact
tier until the failure is understood and fixed.

## Sources
1. PyTorch dynamic shapes (ShapeEnv, guards, ValueRanges, 0/1 specialisation):
   https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_dynamic_shapes.html
2. TVM Relax: Composable Abstractions for End-to-End Dynamic Machine Learning (2023): https://arxiv.org/abs/2311.02103
3. SoD2: Statically Optimizing Dynamic Deep Neural Network Execution (ASPLOS 2024): https://arxiv.org/abs/2403.00176
4. BladeDISC++: Memory Optimizations Based On Symbolic Shape (2024): https://arxiv.org/abs/2412.16985
5. DART: Directed Automated Random Testing (PLDI 2005): https://web.eecs.umich.edu/~weimerw/590/reading/p213-godefroid.pdf
6. PyTorch 0/1 specialisation: https://docs.pytorch.org/docs/main/compile/dynamic_shapes_zero_one_specialization.html
7. TVM arith Analyzer: https://tvm.apache.org/docs/reference/api/doxygen/analyzer_8h_source.html
8. Pnueli, Siegel, Singerman, Translation Validation (TACAS 1998): https://doi.org/10.1007/BFb0054170
9. PyTorch control-flow operators: https://docs.pytorch.org/docs/main/higher_order_ops/index.html
10. Tempo (2025): https://arxiv.org/abs/2501.05408
11. Gal and Franz, Incremental Dynamic Code Generation with Trace Trees (UC Irvine, 2006):
    https://static.aminer.org/pdf/PDF/000/286/022/profile_driven_generation_of_trace_samples.pdf
12. Gal et al., Trace-based Just-in-Time Type Specialization for Dynamic Languages (PLDI 2009):
    https://doi.org/10.1145/1542476.1542528
13. PyTorch recompilation limits:
    https://docs.pytorch.org/docs/main/user_guide/torch_compiler/compile/programming_model.recompilation.html
14. Hölzle, Chambers, Ungar, Polymorphic Inline Caches (ECOOP 1991): https://doi.org/10.1007/BFb0057013 ,
    https://jnamaral.github.io/CDOL/papers/HolzleECOOP91.pdf
15. xMem (2025): https://arxiv.org/abs/2510.21048
16. VeritasEst (2025): https://arxiv.org/abs/2504.03887
17. Xema: Efficient Diffusion Serving through Fine-Grained Memory Management and Auto-Configuration (2026):
    https://arxiv.org/abs/2607.11136
18. GPU Memory and Utilization Estimation for Training-Aware Resource Management (2026):
    https://arxiv.org/abs/2602.17817
19. Tiled decoding elsewhere (no memory model): https://docs.comfy.org/built-in-nodes/VAEDecodeTiled ,
    https://huggingface.co/docs/diffusers/optimization/memory
20. Nimble (MLSys 2021), the upper-bound approach not used:
    https://proceedings.mlsys.org/paper_files/paper/2021/file/5b47430e24a5a1f9fe21f0e8eb814131-Paper.pdf
