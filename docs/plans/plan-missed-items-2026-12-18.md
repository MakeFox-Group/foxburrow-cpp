# Missed items: the plan (started 2026-12-18)

**This design includes searching every part of the code (engine and bot) for duplicates of what each item
touches, and correcting every case found, not only the files being edited.** The search is repeated for each
item before its code is written, and its findings are recorded under that item.

Source list: `~/claude-fable/missed-items-2026-12-18.md` (transcript review 12-10 to 12-18, 49 verified items
plus unverified and owner-pending ones). The owner and I go through that list one item at a time; each item's
agreed result is written here as it is settled. Nothing is built until the owner is satisfied with the plan
for every item. Status of each item: DISCUSSING, SETTLED (plan agreed, checks owed listed), or DONE.

## Item 3 (list D.24): a LoRA that is not hashed and ready does not exist

Status: SETTLED 2026-12-18 (owner), two checks owed before the code is written (below).

### What is wrong today
- `src/dispatcher.cpp:1147-1158` (and the same pattern at `:1701`): a job naming a LoRA whose registry entry
  is Pending, Hashing or `classification_stale` makes the dispatcher wait up to two minutes
  (`ModelRegistry::await_ready`), then fail the job with "SDXL lora is not ready or compatible". A wait after
  acceptance, and a failure of an accepted job for the burrow's own backlog.
- "Not ready" is not training or downloading. The file is on the burrow's disk and the burrow has not
  finished its own intake: the sha256 and header read (Pending, Hashing), or a re-read by this build's
  classifier of an entry an older build classified (`classification_stale`).
- The same error text also covers a ready LoRA of another model family, which is a different, permanent refusal.
- The bot picks a burrow by the LoRA hashes the burrow advertises. `include/foxburrow/model_registry.hpp:247`
  says a stale entry stays advertised as Ready (to be confirmed in the advertisement code: check 2).

### The rule (owner)
A LoRA that is not hashed and ready is, to everything outside the burrow's own intake work, a LoRA that does
not exist. The user never learns what "ready" means.

### Burrow
1. A job naming a LoRA that is not hashed and ready is rejected at intake, at once, with the SAME rejection
   as a job naming a LoRA the burrow has never seen. No new reason type; the job-event format is unchanged.
2. On that rejection the burrow moves the file to the front of its hashing queue (`ModelRegistry::prioritize`),
   silently.
3. No wait anywhere: the dispatcher's `await_ready` calls for LoRAs are removed.
4. The burrow advertises as available only LoRAs that are hashed and ready. An entry waiting for a re-read
   (`classification_stale`) is not ready and is not advertised until it is done.
5. "On disk, not hashed" is reported separately, only for the places that ask exactly that (install, sync,
   copy-to-burrow checks).
6. No failed state is tracked for the bot: a file that never hashes is never ready and never gets work.
7. A ready LoRA of the wrong model family keeps a refusal of its own, apart from "unknown LoRA".

### Bot
1. "Available" means hashed and ready on at least one online burrow. ONE function answers it, and every place
   that reads a burrow's LoRA list goes through it: job assignment, request acceptance, the LoRA lists and
   search, the web pages, the chatbot's tools, the trainer's "your LoRA is ready" step. (Duplication search:
   every reader of `FoxBurrowWorker` LoRA sets and of `FoxLORAs` availability is found and converted.)
2. The few places that mean "is the file there" ask that question by name.
3. A request naming a LoRA no burrow has ready is refused at request time exactly as an unknown LoRA is: the
   same text, no job made, nothing charged, no new strings.
4. A LoRA no burrow has ready is absent from lists, search, web pages and the chatbot's tools.
5. The bot never holds a job waiting for a LoRA.
6. The bot never strips a LoRA from a request (standing rule): the request is refused, not altered.

### The race: accepted while ready, not ready when it reaches the burrow
(A burrow restarted on a new build, or a file replaced on disk.) The burrow rejects it as an unknown LoRA and
the bot handles that as it does today. Owed: read what the bot does with that rejection now (another burrow
that has the LoRA, or the job failed) and report it; if it fails the job without a refund, or without trying
a burrow that has the LoRA ready, that is fixed here.

### Owner rulings 2026-12-18 (after the first draft)
- **The burrow never waits for its LoRAs before serving.** It goes online at once and serves the work it can
  as soon as it can; LoRAs join the advertised set one by one as each is hashed and read. (My proposal to
  finish a re-read before going online is rejected.)
- **Staleness is the cache's version number, never the build.** A cached LoRA record is current when it was
  made under the current version number, whatever binary made it; a new build with the same number re-reads
  nothing. The code already works by a number: `kClassifierRevision` (15, `model_registry.hpp:214`), compared
  with the record's `classification_revision` when the cache is loaded (`model_registry.cpp:2037-2076`). To
  verify in the code pass: that nothing else (build hash, binary time) can mark a record stale, and that the
  number is raised only when the classifier's answers can change.

### Checks owed before this item's code
1. Whether a burrow still advertises its not-yet-re-read LoRAs today (`model_registry.hpp:247` says so).
2. That every LoRA directory's files are named by their hash (private and freshly trained ones included),
   for the "on disk, not hashed" report of Burrow 5.
3. What the bot does today with an "unknown LoRA" rejection of an already-accepted job (see the race above).
4. Web research (owner rule: before any recommendation is final): how other serving systems gate work on
   artifact readiness (advertise-when-verified), cited here.
5. For the record only (no gate): how long a full re-read takes per burrow after the version number is
   raised, since during it those LoRAs do not exist for users.

### Models are treated as LoRAs are (owner 2026-12-18)
"LoRAs and models should be basically treated the same. We don't want a user waiting on burrow A to hash
shit if burrow B could have taken the work."
- Every rule above applies to the model file: a model that is not hashed and ready does not exist. The
  burrow rejects a job naming it at intake as an unknown model, does not advertise it, and never waits: the
  dispatcher's five-minute `await_ready` calls (`dispatcher.cpp:1105`, `:1646`) are removed with the LoRA ones.
- The bot's one availability function answers for models too; assignment only considers burrows that have
  the model ready, so the work goes to burrow B while burrow A hashes.
- Duplication search for this item therefore covers every `await_ready` caller and every reader of a
  burrow's model list in the bot, as well as the LoRA ones.

### Every component, one system (owner 2026-12-18)
"We should really unify all of these to the same load-hash-check system, and the bot should never queue
work to a burrow that doesn't have ALL components ready."
- ONE registry path for every file a job can use: found, hashed, header read, classified, then ready. Models,
  LoRAs, VAEs, upscalers, embeddings, and each family's own parts (text encoders, video VAEs, audio parts,
  taggers, background removers) all go through it; none keeps a readiness rule of its own. Duplication
  search: every place a file is discovered, hashed or checked for presence today (to be listed here file by
  file before the design of this part is written).
- A burrow advertises a thing only when it and everything it needs are ready. Proposed split of who checks what:
  - the BURROW knows what a model needs that a request does not name (its family's text encoder, VAE and
    other fixed parts): a model is advertised ready only when all of those are ready too, and a capability
    (a family, hires, video) only when its fixed parts are;
  - the BOT checks everything the request names (model, each LoRA, VAE override, upscaler, each embedding)
    against one burrow's ready sets, and only a burrow that has ALL of them is a candidate. No burrow with
    all of them: the request is refused as naming something unknown, as above.
- Intake on the burrow applies the same test to the whole job and rejects at once when any part is not ready.
- Relation to list item 1 (the unified loader): that item is how a ready file is LOADED; this one is how a
  file BECOMES ready and is advertised. They share the registry's identity of a file (its content hash), and
  are designed together so there is one identity and one state per file.

### Who checks what: SETTLED (owner 2026-12-18)
"Don't make the bot check the detailed things, that's fine. Realistically we don't allow users to change
most of those internal things, so we don't need to get picky about them."
- The BOT checks only what a user can choose: the model and each LoRA (and each embedding the prompt names,
  which users also choose; to confirm in the code pass which of these the bot can see per burrow today).
- Everything else (VAEs, upscalers, text encoders, video and audio parts, and any other internal file) is
  the BURROW's: folded into whether it advertises the model or the capability at all. The bot gets no new
  lists for them and makes no per-part check.
- The burrow's intake still tests the whole job and rejects at once when any part is not ready.

## Priorities and rulings from the discussion list (owner 2026-12-18)

- **Unified loader (list A.1):** agreed and important, LOW on the to-do list. Designed together with the
  readiness system above (one identity and one state per file).
- **Plans not kept on disk (list C.17, `plan_store.cpp:102` storable()):** to be FIXED, HIGHER on the list:
  plans carrying retained components, component transfers or prepared models become storable, so their
  templates (MOSS among them) survive a restart.
- **Accepted audit findings in the plan system (list C.23):** HIGH on the list. Each is checked for whether it
  is still a valid concern in today's code, and fixed where it is; none stays "accepted".
- **Typed values, not string matching (list D.25, D.26):** a LONG-TERM goal, LOWER on the list. Everything
  becomes a type or an enum where it can: error classes (today matched in message text, `events.hpp:168`),
  job kinds (loose strings in `http_server.cpp`, `dispatcher.cpp`), and every like case the duplication
  search finds. String matching stays fine for model names.
- **Capped periodic checks (list C.22):** NOT a separate item. What I offered on 12-18 was "ask for fewer
  distinct values before a template is trusted", which is E19 (two values, built and under proof).

- **Scheduling gaps (list D.33): TOP of the list (owner: "these sound urgent").**
  - Encode memory: when a video's weighted stages are done and it is only encoding, the next job is admitted
    (`work_queue.cpp:748-760`, `Job::weights_done`), but the finished video's decoded clip and the encoder
    session are not reserved when that next job is admitted. To fix: the encode's footprint is reserved
    before the next job is admitted (audit 12-16, F5).
  - Total wait: each stage's patience is counted from when THAT stage became ready
    (`scheduler.cpp:601-631`, own_waiting_since), so a job of several stages can wait its budget once per
    stage. SETTLED (owner 2026-12-18: "It should be 12 total seconds"): the budget is per JOB. A job's
    waiting time is the sum of the time its stages spent ready and unplaced, never the time a stage spent
    running (which keeps the 12-15 fix: an LTX decode charged its DiT's 57 s run as waiting). A stage is
    forced when its job's total waiting reaches the budget (premium 12 s, free 180 s). Research pass (web
    and code: how the escalation reads the wait, fused cohorts, requeues) before the code is written.
- **Cold plan cost (list C.14): HIGHER on the list (owner: "if there's a better way, it MUST do it the best
  way").** A stage's verification traces of its independent alternatives run together on the plan pool's
  threads instead of one after another, and the next stage of a running job is planned ahead from its
  request-derived input shapes (the training segments' ahead replay, extended to every family), so the cold
  cost leaves the job's path. Research pass (web and code) before its design is written.

## Bot rulings (owner 2026-12-18)

- **MOSS sampler menu (list F.41): DROPPED.** A design decision: during MOSS's preview phase the user's
  sampler choices are ignored on purpose. Revisited after the preview phase, if at all. No work.
- **Wait estimates (list F.42): REMOVE the feature (owner, confirmed 2026-12-18).** The user sees the
  existing "adding to queue" and "waiting in queue" messages, whose wording is NOT changed; only the
  estimated-wait language is taken out of them. `WaitEstimator.cs`, every caller, the estimate's strings
  (5 languages) and settings go with it (remove unused functions). Duplication search: every place a wait
  or ETA figure is computed or shown (Telegram status, web pages, API replies, the chatbot's tools).
- **Animate button on pictures too small to animate (list F.43): NO CHANGE.** Buttons do not move with
  context (owner: "I don't like interface buttons that move with context"); the press is refused, as now.
- **A claim reply after the bot gave up (list F.45, `FoxBurrowWorker.cs:6530-6537`): the bot CANCELS it on
  the burrow.** Today a late reply is dropped and the burrow may run the job for nothing. The code's own
  comment gives the reason it was left: the abandoned claim and a re-dispatched copy share the SAME job id on
  the SAME burrow, so a cancel by job id could kill the legitimate re-dispatch. So the cancel must name the
  ATTEMPT (the attempt epoch the job frames already carry), never the job id alone; the burrow cancels only
  that attempt. OWNER 2026-12-18: "we don't want to kill the good copy, so go with the safest route that
  wastes the least work. If we're not confident we can cancel without ruining a potentially good job, just
  let it do what it does now." So: the research pass on the burrow's cancel path and attempt identity comes
  first; the cancel is built ONLY if it is proven that a cancel naming an attempt can never touch another
  attempt of the same job (code read and a targeted test). Otherwise this stays as it is, and the reason is
  recorded here.

## Answers to the pending questions (owner 2026-12-18)

- **novaFurryXL_V120 "NaN weights" (list H): MY REPORT WAS A FALSE ALARM. No file to replace.** Checked
  12-18: the model is enabled on prod (model_info id 4113, not premium); its sha256 4b7db59d...b0e5 is the
  same in the prod DB, on glucose, sucrose and maltose, and is CivitAI's own hash for the file
  (model version 2268972, NovaFurryILV12.safetensors, by-hash lookup). So the non-finite values are in the
  author's upload, and the hash check was right to say nothing. They are in CLIP-L's LAST layer
  (`encoder.layers.11...`), which SDXL never runs: the encoders' forward returns the penultimate layer
  (`sdxl_resource_plan.cpp:430`, return_layer = -2). At least eight served models have the same
  (novaFurryXL_V160, loxsFurryLandXL_v40, xavier_v10, mysticsWonders_V20, bananaSplitz..., yiffInHell...).
  WORK: the bake's warning "already contains non-finite clean weights" fires on every bake of such a model
  (5,082 lines in glucose's log) for weights that are never used. It is made silent for tensors the
  family's forward does not read, and stays for any tensor it does read. (Research pass first: confirm in
  the bake code that layer 11 is only skipped, never baked into an output; cite the known cause upstream.)
- **A withdrawn job's errors (list H): FIX.** "If a job is being cancelled we don't really care what
  happens to it. The card should just be cleaned up and returned to normal ops." A job the bot has
  withdrawn that then fails (an out-of-memory error included) does not run the failure ladder and charges
  the card nothing: its resources are released and the card returns to normal operation. Where
  `gpu_runner.cpp:1048` rethrows as a card fault is the starting point of the code read.
- **The "5 s" figure (list H): not a gate, and about memory planning only.** Owner: a loose goal carried
  from the old planner, which finished within about 3 s on the worst H3 requests but ran on EVERY request.
  The new system may be a little slower on the occasions it traces, because it traces only until a
  template is verified and then answers in milliseconds. (That reading of the new system is correct.) It was
  never about the models' own work stages. No work item.
- **SDXL text encode (list H): LEFT AS IT IS.** Checked for the owner's tech-debt point: it is not on an old
  system. It already goes through the one plan cache (`sdxl_resource_plan.cpp:377`, PlanRequest/PlanKey
  "sdxl"/"text_encode"), with its sizes as key fields because every chunk is 77 tokens. Moving it to
  symbolic sizes would remove no code and add verification traces for nothing.

- **The bake's non-finite warning (above): FIX it if it is not a valid concern** (owner 12-18).
- **Eden's "#7" (12-10: his `/tags` change and chatbot held-job handling, not ported):** remains a
  "discuss later" item (owner 12-18). No work.
- **Prod LoRA 40352 (Kolors test LoRA): REMOVED 12-18 on the owner's order** ("remove, eradicate it from all
  burrows and from the prod DB"). Burrows: no copy of the file (hash 28c5be1a...b033, name
  kolors-anime-slider-cfg-1000) was on glucose, sucrose, maltose, carbohydrate or the LLM VM (searched every
  filesystem by hash and by name). Prod DB, one transaction, by primary key: civitai_model_images 9 rows
  (cid 39955), civitai_model_files 1, civitai_model_info id 39955, civitai_models id 26626, lora_edits 12
  rows, lora_filenames id 69172, lora_info id 40352. After: 0 Kolors LoRAs in lora_info. The running prod
  bot may still hold the row in memory until its catalogue next reloads; no burrow has the file, so it
  cannot be used. Cause, for the work list: a LoRA the TEST bot installs on a shared burrow is registered by
  the PROD bot within seconds (both bots watch the same burrows): to be designed out.
- **MOSS enhance strength: SETTLED (owner 12-18: "go with 0.6 for MOSS, distilled or not").** The distilled
  branch's hires/enhance denoise becomes 0.6, through the one constant the full model uses
  (`MossEnhanceDenoise`), so there is one figure. Its CFG stays 1 (a distilled model runs guidance-free);
  the full model's enhance stays CFG 2. Research and the code as found:
  Code today: a distilled (8-step) MOSS model's hires/enhance pass keeps denoise 0.33
  (`FoxGenerate.cs:2664`; `FoxQueue.cs:2384-2396` sets only steps, CFG 1, Euler), while a full MOSS model's
  enhance was raised to 0.6 at CFG 2 (`FoxQueue.cs:2419-2426`; owner 12-15) because 0.33 of 12 steps was
  the "thin pass" the owner rejected on 11-26. Our engine truncates the schedule as other img2img
  implementations do, so 0.33 of 8 steps is 2-3 denoising steps. Research: Diffusers documents that
  img2img runs int(steps x strength) steps and the product must be at least 1
  (https://huggingface.co/docs/diffusers/using-diffusers/sdxl_turbo); few-step models show blur and
  artifacts under about 4 steps (https://www.baseten.co/blog/comparing-few-step-image-generation-models/);
  strength on distilled flow models starts the model part-way down its schedule
  (https://runware.ai/docs/learn/image-to-image). No source gives a tested enhance strength for an 8-step
  distilled model, so the figure must come from an A/B on our own model. Recommendation: 0.6 as for the
  full model (5 of 8 steps), confirmed by a small A/B on glucose (0.33, 0.5, 0.6 on the same sources) before
  it is set.

## Second round of answers (owner 2026-12-18). THIS FILE IS AN ACTION PLAN: nothing below is done yet.

Facts were checked 12-18 against the code, the prod and test databases and the burrows before each was asked.

- **MOSS LoRAs on glucose: DO IT ("fix it and copy it").** Found: prod catalogue 116 MOSS LoRAs; maltose
  holds 116, sucrose 115, glucose 19 (97 missing). Prod `lora_servers` id 2 (Glucose) has
  `install_base_dirs` NULL; Sucrose's row has `moss`. Actions: (1) set glucose's row to `moss` (a prod row
  change, ordered here); (2) copy the missing MOSS LoRA files from maltose's `loras/moss` to glucose's
  (read from maltose only; never a restart: glucose picks files up live); (3) verify by hash that glucose
  then holds every catalogue MOSS LoRA, and find sucrose's one missing file. Also to answer in this item:
  why the install path let glucose fall behind silently (ties to the readiness design above).
- **8-step MOSS: SET ASIDE** ("we don't use 8-step MOSS. We might consider it later"). No work. For the
  day it is picked up: `kromoss8step` is the OPD-priming checkpoint merged with a LoRA distilled from
  another checkpoint (`conf/foxburrow.ini:368`); `mossImage_sft8step` is a pairing the model card does not
  list; both are on glucose and maltose only, `enabled = 0` on prod.
- **Default negatives: SETTLED (owner 12-18).** One default for both bots: prod's list, with the embeddings
  test's list had put back in, written with MODERN names (owner: "go ahead with modern names in the list"),
  not the old SD1.5 names that only work through aliases. Found: prod `lazyloli, bad anatomy, bad quality,
  low quality, signature, watermark, patreon, username, (human)`; test `lazyloli,
  boring_e621_fluffyrock_v4, deformityv6, easynegative, bad-hands-5, bad anatomy, low quality, signature,
  logo, watermark`. The four old names' aliases as read 12-15 (to be re-read before the change):
  boring_e621_fluffyrock_v4 -> boring_sdxl_v1 (every SDXL family); deformityv6 ->
  Stable_Yogis_Anatomy_Negatives_V1-neg (Illustrious/NoobAI), deep_negative_pony (Pony), DeepNegative_xl_v1
  (other SDXL); easynegative -> lazyneg, zPDXL3, negativeXL_D; bad-hands-5 -> lazyhand, NEGATIVE_HANDS,
  NEGATIVE_HANDS. Actions:
  1. Choose the modern names for the list (those real on our main families, Illustrious/NoobAI first) and
     make sure each has alias rows for the other SDXL families, so one list resolves everywhere; the exact
     list is shown to the owner before it is set.
  2. Verify every target embedding file is hashed and ready on EVERY burrow that serves SDXL (under the
     readiness rule a default naming a missing embedding would make that burrow ineligible for nearly every
     SDXL job).
  3. Confirm that for families with no embeddings (MOSS, Anima, video) the embedding names are removed from
     the negative, the default included (bot 2762d583, whose re-audit is owed: list B.8), so none reaches
     those models as a literal word.
  4. Set the value on test, test it, then on prod (a settings row; the bot re-reads settings live).
- **Prompt Assist LoRA limits: REMOVE** the instructions that limit the number of LoRAs or their total
  weight (`conf/moss_assist_prompt.txt:173`, `:181`, and every other line and worked example that states
  or applies them; every assist prompt file is searched for the same rule). Prompt Assist is edited only
  for this named change.
- **Admin queue search timeouts: LEFT UNADDRESSED for now (owner 12-18: "it's a known limitation and I
  don't want to create a ton of text indexes").** No work. Known: an all-users "contains" filter scans the
  whole queue table and hits the 30 s limit (`FoxWebQueue.cs:171`); the monitor treats these lines as known.
- **Repeat "Yes" on an old Animate price question: FINE AS IT IS.** No work.
- **NuGet packages: UPDATE all where safe without major code rewrites; minor fixes for new versions are
  fine.** Found 12-18 (`dotnet list package --vulnerable`): SixLabors.ImageSharp 3.1.12 (4 high, 2
  moderate), System.Text.Json 10.0.0 (2 high), MySqlConnector 2.5.0 (1 moderate). Latest: ImageSharp 4.1.4,
  System.Text.Json 11.0.1, MySqlConnector 3.0.0 (all major steps). Action: for every package, the newest
  release that clears its advisories within what the code can take (a patched release of the current major
  first; a major step only where its changes are minor for us), build with warnings as errors, test on the
  test bot. Research each package's release notes first.
- **Output image check override: admins only is CORRECT. Leave it.** No work.
- **Backups: NOT OURS TO TOUCH** (owner: "you don't fuck with these things. If there's a sysadmin problem,
  the proper agent will deal with it. If the bot is having trouble because of the backups, the bot is the
  problem, not the backups."). Two action items instead:
  1. Find out why the database strains under that load (12-17 20:00: MariaDB's I/O stall averaged 6.5% for
     five minutes during five parallel ZFS sends and the hourly snapshots; a website query timed out and
     group menus slowed). The hardware should be more than capable: investigate MariaDB's configuration and
     the bot's queries (buffer pool, flush settings, what the slow queries were), read-only.
  2. The bot recovers gracefully from short SQL server outages and delays: every database call path is
     reviewed for what it does on a timeout or a lost connection (retry where safe, a clear message to the
     user, never a dropped website connection or a lost job). Duplication search: every place a
     MySqlException or a command timeout is handled today.
- **Housekeeping: CLEAN UP.**
  1. Delete the stray `ithp` at the engine repo root (an untracked 2,647-line copy of one header, 12-16).
  2. `~/claude-fable`'s old plan files: remove those fully implemented or no longer relevant
     (design-per-job-lock-2026-11-23, decisions-2026-12-09-assist-build, plan-six-items-2026-11-23,
     design-lora-tag-blacklist-2026-11-30, moss-prompt-assist-research: each skimmed first);
     plan-video-models-2026-12-14 stays (below).
  3. **`docs` in both repositories: an action item of reading and discussing, not done now.** Skim every
     file, decide what is worth keeping, and remove design plans and documentation that are no longer
     directly relevant (most have not been touched in three months). The proposal of what goes and what
     stays is put to the owner before anything is deleted.
- **Video models plan (`~/claude-fable/plan-video-models-2026-12-14.md`): LEFT as it is.** It is the next
  major task in the coming days, taken up on the owner's word.

## Items still to discuss
Every other item of the source list, in the owner's order.
