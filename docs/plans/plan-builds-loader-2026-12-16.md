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
- The H3 DiT plan prewarm, a one-off std::async in H3TextEncodeStage::run: deleted by item 1 (the plan
  becomes an evaluation).

## 1. Plan builds: ONE plan system for every family
**The design is docs/plans/design-unified-plan-system-2026-12-16.md (third version). The owner ordered the build on 2026-12-16 (one pass, audits at milestones);
the code is written in §11's order and the binary built when it is finished.**

In short: one trace per code path with every size carrying its formula (our own symbolic layer over the
concrete meta trace), evaluated per job; no buckets, never under and at most 32 MiB over a full trace; one
PlanCache (templates, plus exact traces as the fallback tier), typed keys, one PlanFamily interface, kept on
disk under one startup build hash.

Already written and audited:
- e71b1dee, 9f9f687b: deferred guard checks (kept; they become PlanCache's periodic checks).
Written, to be undone or reused by the design:
- 85ad69c6 (H3 128 / LTX 1,024 token buckets): the owner rejected planning at a larger size, and the bucket
  plan's operator geometry would not match the job's. The bucket logic is removed; h3_build_pack stays.
- 93ed4f6c: the plan_cache_store header is replaced by the design's section 8 store; the
  ConvolutionPlan/LinearPlan "prepared with" fields are removed (design section 9).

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
   - **Plan builds:** time from stage Ready to plan; the design's section 12 acceptance list.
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
