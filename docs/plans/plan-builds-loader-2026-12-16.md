# Plan builds, the unified loader, and the build/test list (2026-12-16)

Owner's orders, 2026-12-16. HOW IT IS RUN (owner): once the plan is written, write THE WHOLE THING
in one pass, without stopping, compiling or testing. At least one set of audit passes must look at ALL
the changes. Then build and test everything in one go (section 5).

## 0. Duplication search (done before any design; repeated for each item)
Before writing an item, search every part of the code for duplicates of what it touches, and
correct every case found, not only the files being edited. Duplicates found so far:
- Copied prep after-edge code: fixed (cacefac2).
- Four "one host copy per file version" loaders: merged (354eaa04, b0e0efbc).
- Seven Model<> loaders, each with its own materialise: item 2.
- The H3 DiT plan prewarm, a one-off std::async in H3TextEncodeStage::run: it must use the same
  bucketed key as the stage (item 1a).

## 1. Plan builds (owner: "focus on minimizing those")
Already written and audited:
- e71b1dee, 9f9f687b: a shared plan's guard check runs after the stage has its plan. It used to
  rebuild before the stage could start, 330-560 ms per H3 DiT key on first reuse.

### 1a. Token buckets in the DiT plan keys
Measured on Glucose on 2026-12-16 with testset runs. The prompts were exact token counts from
the model tokenizers; everything else was fixed.

| Prompt tokens | H3 DiT peak (480x608, 25f) | LTX DiT peak (640x768, 25f) |
|---|---|---|
| 60 | 1,713 MiB | 315.1 MiB |
| 600 | 1,897 MiB | 315.1 MiB (same plan; LTX pads to ~1,024) |
| 1,500 | 2,386 MiB | 321.1 MiB |
| 3,000 | 3,284 MiB | 348.1 MiB |
| 6,000 | 4,395 MiB | 484.4 MiB |

- **H3 DiT** (text tokens are part of the joint sequence, ~0.35-0.6 MiB per token): the key uses
  the token count rounded up to a multiple of **128**. The builder pads the text inputs (states,
  tags) to that length before tracing. Worst case over-reserves ~64 MiB, about 32 MiB on average.
- **LTX DiT** (the text is cross-attention context, ~0.034 MiB per token above the padding): the
  key uses the context length rounded up to a multiple of **1,024**, with the builder padding to
  match.
- **Text-encoder plans keep exact keys.** They are cheap: H3 builds in ~15 ms, max 49 ms; SDXL is
  already chunked to 77 tokens; LTX and MOSS each have a handful of builds over 250 ms.
- The step itself always runs at its real length. Only the plan, and so admission, uses the bucket.
- The H3 prewarm uses the same rounding. The guard check rebuilds with the same bucket, so a
  correct key always matches.
- Prod sample (5.4k VIDEO rows, estimated at 4 characters per token): about 90% of prompts are
  ~280-760 tokens. The real counts are likely higher because tag syntax and the chat template add
  tokens.

### 1b. Plan cache kept on disk
- The cache is memory-only today (ResourcePlanCache in stage_resource_plan.cpp). That breaks the
  "never memory-only storage" rule, and every restart rebuilds every plan.
- Persist each entry's plans, keyed, with every field written, component identities included.
  Also persist the unshared ("never share") key list.
- **One hash per cache file:** a single digest over the burrow binary, every shared library it
  loaded (from /proc/self/maps), and the driver version. It is computed ONCE at startup and kept
  for the whole run. A file whose hash differs is ignored and rebuilt.
- Writes go to a temp file and are then renamed, so a crash can't leave a half-written cache.
  Loaded entries still go through the guard check on first reuse.

### 1c. Audit; fix every in-scope finding

## 2. One unified loader (owner: minimize tech debt)
"THE RESOURCE MUST BE BUILT TO BE THE FULLY FEATURED, COMPLETE AND PERFECT, BEST VERSION OF ALL
EXISTING LOADERS."

### 2a. Design file
It opens with the duplication search, followed by a complete feature inventory of every
existing loader:

| Loader | Features to carry over |
|---|---|
| ComponentModel / ComponentStore | host-master capture (D2H), VMM tenancy, evict priority, streaming and prefetch depth, keep sets, load billing (ComponentLoadScope), LoRA paths, refresh_loader |
| SDXL Clip/Unet (sdxl_components) | LoRA bake, per-architecture fp8 |
| VaeModel | |
| UpscalerModel | per-card PinPredicate; produce_host_master adopting a master built under the prep stage's Preparation funding |
| BgremoverModel, EmbedderModel, TextEmbedderModel | |
| TaggerModel | the tagger seat and its standing reservation (the tagger is its own entity) |

### 2b. Audit passes
Run 2-3 Sonnet audit passes against the code and past decisions, using transcripts, code and
real prod logs only; do not trust docs.

### 2c. Build and migrate
Build the one resource, move all seven outliers onto it, and move the families already on
ComponentModel too, so exactly one loader remains.

### 2d. Audit; fix every in-scope finding

## 3. Remove the cotenancy_trial switch (cbc0d702)
The T2/T3 tests answered "off". Remove the switch and its config handling.

## 4. Leftovers
- Owed from the audit of 216f106b:
  - scheduler.cpp stage_waiting_since should use WorkQueue::get_job_for_stage(member->id()) and
    skip a member whose job is gone, with no fallback;
  - optional: restart_wait() in requeue_stage;
  - NITs.
- Bot: the image info message runs over 4,096 characters (CallbackCmdInfo, MESSAGE_TOO_LONG on
  prod). Trim or split it.

## 5. Build and test, after ALL of the above
1. Build the engine (`ninja -j16` in build; check the exit status, not a grep) and the bot.
   Restart Glucose and the test bot.
2. Run the canonical testset unchanged.
3. Prod-shaped tests on Glucose:
   - **Encode overlap (#2, engine through 488839a9, bot through e3ed9995), never tested yet:** the
     next video starts during the previous one's encode; the lane is kept for the encode; NVENC
     stays open; the bot's ledger is correct.
   - **Plan builds:** time from stage Ready to plan; DiT plans reused within a bucket; deferred
     checks run after placement.
   - **Disk plan cache:** restart Glucose; plans load without rebuilding; a changed binary
     invalidates them.
   - **Unified loader:** every family loads, evicts, streams and reloads; no new OOMs and no
     slower loads than before.
4. Too-small video refusal, tested through Arden.
5. Report the results to the owner.

## Settled earlier today (kept here; the scratch plan files are deleted)
- Prefetch, three audit passes:
  - VRAM loading ahead of the claim is ruled out: free VRAM on prod is ~0 and the device identity
    depends on the plan chosen at the claim.
  - Loading as a separately scheduled stage is ruled out: no overlap, it costs a placement pass,
    and it breaks SDXL cohort fusion.
  - Disk to host is already its own stage (GenerateStageStoragePrep).
  - Lookahead prep is NOT built: ~0.04 s per H3 DiT on Glucose, and it needs four new mechanisms.
- Co-tenancy tests T2/T3 (Glucose 5090):
  - SDXL beside H3: video +40%, capacity +10%, under the 20% rule, so OFF.
  - Two H3 videos at once: -6%, so OFF.
  - VMM 2 MiB pages solve physical fragmentation.
- Planning from header meta weights was tried and reverted: meta sources change what the meta
  trace measures (transfer_prepared_tensor passes a meta source through; casts allocate meta
  temporaries).

## Owner only
- Prod bot pull and restart.
- Sucrose and maltose engine rollout.
