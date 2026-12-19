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
1. ANSWERED 12-18: yes. A stale entry STAYS Ready and on the lists while it waits for its re-read
   (`model_registry.cpp:2022`, `:2390-2400`), so it is advertised and the bot sends work for it. Under this
   design it leaves the advertised set until re-read: a behaviour change, on purpose.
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
    forced when its job's total waiting reaches the budget the bot sends (premium 120 s, free 180 s: see the
    12-18 correction at the head of DESIGN 1.2). Research pass (web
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

## THE TO-DO LIST (ordered; each item is marked WRITTEN, IN PROGRESS or DONE with its date and commit the
moment its state changes; every item of the source list is here or under "No work")

Draft order, for discussion with the owner. "List X.n" is the item's number in
`~/claude-fable/missed-items-2026-12-18.md`. Each action starts with its own research pass (code, then web
where a choice is made) and its duplication search, and ends with a Sonnet audit and a targeted test.
Work is engine-first within a tier so one build and one test round cover as much as possible.

### Tier 0: already running (the standing goal)
- 0.1 Plan system P3: the readings on glucose close work items 3, 4, 5, 8, 9, 11, 12; then the design
  file's header loses INCOMPLETE (list C.11). E19 is done (list C.10).
- 0.2 Design-file loose ends closed with P3: the two stale OPEN markers (C.15: DONE 12-18, 0e8d334c); the H3 decode's planned peak
  and time recorded (C.16); the behaviour-change list (design 3505-3521) given to the owner (C.21).

### Tier 1: urgent (owner: top of the list)
- 1.1 Encode memory reserved before the next job is admitted (list D.33a).
- 1.2 The force budget counted per job, waiting time only (list D.33b).
- 1.3 A withdrawn job's failure charges the card nothing and runs no failure ladder (list H).

- 1.4 WRITTEN 12-18 (found 12-18 by the revived `video_encoder_check`; NOT built): **a clip of one flat
  colour is encoded and delivered.** The refusal was added after the owner's incident of 2026-08-11 (an
  all-green clip delivered; commit 6573201d, "output tripwire WITH TEETH") and REMOVED by the refactor
  66ccecc9 (2026-09-14), which kept only a non-finite check; docs/VRAM_REDESIGN.md:987 still says constant
  clips "were correctly rejected", and the check tool still tests it, but the tool had not linked since
  12-07, so nothing said so. Restored, in the form today's rules ask (the old one copied each chunk to fp32
  inside the stage: an allocation of the chunk's size no plan names): `rgb_moments_launch` (rgb_to_nv12.cu)
  adds each chunk's sum and sum of squares, where the chunk lies and normalised as the conversion reads it
  (uint8 over 255, floats as they are, not clamped), into ONE 16-byte tensor a clip on the card, which the
  encode's plan counts; `finish` reads it once and fails the encode when the whole clip's standard deviation
  is under 0.002 (the old bound; an exact constant is 0) with the old error text. A failed encode fails the
  stage and the job: it is not delivered, and the engine does not run it again (what follows is the bot's).
  The tensor goes at finish, at a session's retire and at its setup for the next clip. Float chunks keep
  their one read-back a chunk (the non-finite flag, as before); uint8 chunks have none. Test: the check
  tool's "constant clip disguised by mixed representations" case, and one ordinary video on glucose (its
  `[video-stats]` line back in the log).
  - **AUDITED 12-18 (Sonnet on 1acedf14): no HIGH; 2 MEDIUM, 4 LOW, 3 NIT; all FIXED in the next commit.**
    MEDIUM: the per-chunk totals tensor was an allocation the encode's plan did not name (0 bytes planned
    for uint8 chunks): the two totals are now ONE 16-byte tensor a clip, made at its first chunk, added to
    on the card by every chunk, read ONCE by `finish()` (no read-back a chunk: the uint8 path keeps no
    sync), dropped at finish / retire / the next clip's setup, and `video_encoder_resource_plan` counts it
    for every dtype. MEDIUM: "the job runs again" was not true: a failed encode fails the stage and the
    job (gpu_runner requeues only memory and card faults; what follows is the bot's, which has no case for
    this text): comments, log and error text now say "is not delivered". LOW: samples are no longer
    clamped (the conversion clamps Y/Cb/Cr, not R/G/B: a clip varying only above 1.0 is not flat when
    encoded); each block folds its threads' totals and adds once (was two atomics a thread), up to 1024
    blocks; judged over the whole clip, which is the form 3d7f2d49 left (the first form judged a chunk);
    the totals' stream is ordered before finish's read.
  - **RE-AUDITED 12-18 (Sonnet on the rework): no HIGH; 1 MEDIUM (this item's text, rewritten above), 3 LOW,
    2 NIT. FIXED:** a chunk sent on another stream than the one before is ordered after it (only the last
    stream was waited on at finish); finish's read is inside the encoder's context scope; the comment names
    the caller's current stream. ANSWERED: the variance's rounding error is about 1e-16 of the mean squared,
    so it reaches the 4e-6 bound only at sample values near 2e5, which are no pixels; `workspace_bytes()`
    includes `activation_bytes` (checked).
  - **BUILT AND TESTED 12-18 15:37 (glucose on the build of 6340cb6d + the check's fix):
    `video_encoder_check` PASSED** (exit 0, about 2 s with glucose stopped 17 s): 8 flat clips refused
    ("DEGENERATE VIDEO OUTPUT ... std=0.000000, a constant clip"), the varied clips encoded
    (`[video-stats] ... std=0.2174`), the earmark cases of 1.1 T1 in it, the pool closed and 0 sessions
    left. The tool's own faults fixed on the way: its arena (256 to 1024 MiB), the staging rings, the pool
    closed before exit (it hung in the encoder library's exit handler) and before the session count.
    **1.1 T1 PASSED** with it. Owed: one prod video's `[video-stats]` line on glucose (to read).

### Tier 2: high (plan system correctness and cost)
- 2.1 Every "accepted" audit finding checked against today's code and fixed where still valid (list C.23,
  and the plan audits' unanswered LOW/NIT items of list G: audits 11, 12, 40, 60 F3, 83 F2, 92, B17, the
  transition-reuse tests, the skip() invariant).
- 2.2 The two discards with no closure: SDXL VAE decode tile=0 at 1024x680 (C.12) and the H3 VAE decode
  bmm allocation (C.13): shown fixed by a targeted run, or investigated and fixed.
  NEW 12-18 08:21:52 (found by the prod monitor, inside the P3 reading window, so P3 does NOT close clean):
  glucose discarded the template of family=upscale op=rrdb batch=1 1632x1280 on both cards ("verification:
  nonzero allocations: template 19250811, trace 19250815 ... first differing allocation 6900: 100270080
  bytes by aten::empty_strided against 50135040 by aten::empty ... 39436 allocations against 39440",
  variant 2/2, reason "R3: a loop count class: loop count class 7 of loop 1"). The key is served by exact
  traces since; the job ran. Goes with this item.
- 2.2a, 2.2b CLOSED 12-18 by the design's reading (to be re-read by me before it is called DONE): (a) fixed
  by 8d38d78b / 0ea8fabb, periodic checks at 1024x680 tile=0 passed on both cards 07:03:24; (b) fixed by A1,
  template+verify and template+check passed since 06:50, no "no output's storage" line.
- 2.2d OPEN 12-18 09:21 (design file E20): `h3_dit_sample`'s template was discarded on glucose at 09:06 at
  its ninth variant: three owned loops' pass-count classes (`h3_qkv_owned`, `sage3_heads_owned`, `h3_head`)
  and guard 40 each split the key into variants, and their product passes the limit of 8. To read: what value
  drives those pass counts, why a new pass count makes a variant and not a class inside one, what guard 40
  compares. Fix with the next build, before the P3 window is restarted.
- 2.2c ROOT CAUSE FOUND 12-18 (DESIGN 2.2 below): `Tensor::contiguous()` aliases or copies before any
  operator is dispatched, so the trace holds no guard; the RRDB crop aliases only when the tile divides both
  sides. Fix designed: rule S9 (`plan::layout_facts`, layout flags guarded at first use and checked against
  LibTorch's on every trace), the RRDB tiling made uniform (tiles written into the output canvas, no crop),
  and a second defect it found, R3 never checking that a tile divides a side (plan store format 8).
  Confirming run T0 owed BEFORE the code: two MOSS enhance jobs, RealESRGAN_x2plus, 768x1024 then 800x1056;
  confirmed if the second discards naming aten::empty_strided (48·H·W) against aten::empty (24·H·W), 3
  allocations apart.
  - **2.2c AUDITED 12-18** (Sonnet, on da4da1ec / ec267acc / 7e7bfbcd: no compile error found, 1 MEDIUM,
    7 LOW, 2 NIT; all fixed in the S9 audit-fix commit except the two NITs, which are answered: the store
    format stays 8 because no built binary ever wrote format 8, and the per-operator cost is a hash lookup).
    MEDIUM: a `.contiguous()` alias followed by a view left the source's flags unguarded: views now record
    their base and a settle walks the bases. LOW: view-only composites no longer ask (RuleKind
    TransparentView); a repeated `fb::` query in the scope it was settled in records nothing; a fresh output
    is settled only with contiguous strides; guards settle a tensor for the trace pass they were recorded
    in, not for good; `contiguous(Preserve)` on a contiguous input is the alias LibTorch returns; the
    upscaler's canvas is in the net's dtype during the forwards and converted once (an fp16 net under an
    fp32 caller held twice the canvas beside every forward); the as_strided trials are 40000. Tests added:
    the crop through a view (4 asks).
  - **2.2c WRITTEN 12-18** (engine da4da1ec part 2, ec267acc part 1, 7e7bfbcd parts 3 and the guard set,
    the tests in tools/plan_rules_check.cpp, the unified design's S9 / S3 / S4 / R3 / C3). Differences from
    the design, each on purpose: a layout of constants is settled without evaluation (nothing in it can
    differ between bindings); an in-place operator returning its own input keeps that input's settled
    state; the guards of an operator's inputs are named for the outermost call (aten::to, where the design
    wrote aten::_to_copy); the division offsets are computed in PlanVariant::index (one place for compile
    and the store's reader); store format 8 is shared with E20 (neither has been built). OWED: the audit,
    the build, T1-T4.
  - **T0 RUN 12-18 10:13 (glucose, build 1ef234eb, tools/testset/round42_rrdb_t0.ini): CONFIRMED.** Both
    cards discarded the 13-alternative key at 800x1056: "first differing allocation 18732: 40550400 bytes by
    aten::empty_strided = 48HW against 20275200 by aten::empty = 24HW; 36478 allocations against 36482".
    The counts are 4 apart, not 3: the variant that answered was variant 1 of 2, made earlier today at
    another size (the 768x1024 job itself was refused by "guard 25 at rule aten::contiguous" and traced
    variant 2), so the number of crops that alias in it and copy at 800x1056 is its own. The first
    difference is the one predicted. The key is exact-only on this build from here; the fix is Part 2
    (written, da4da1ec) and S9.
- 2.2c (the steps as first written) (owner 12-18: "if you know about a defect, fixing it MUST be part of the todo
  plan"): the upscale rrdb template discard above. Steps: (1) root cause from the design agent's file
  (`design-discards-2026-12-18.md`, rolled in here when it lands); (2) the fix written, for the whole class
  of defect it belongs to, with every other operator or family exposed to it converted; (3) audit; (4) one
  targeted run on glucose of the same key (upscale 1632x1280, both cards) showing template+verify with no
  discard; (5) the P3 reading window restarted on the fixed build, since this discard voids the current one.
- 2.3 Plans with retained components, transfers or prepared models kept on disk (C.17).
- 2.4 Cold plan cost: alternatives verified in parallel, the next stage planned ahead (C.14).
  - **2.4 DONE 12-18 20:02 (DESIGN 2.4 below; built, tested, audited: the last entries of this item).** WRITTEN, steps 1 to 4:
    - step 1 (55d582cf): `plan::plan_each`, `PlanTaskGroup`, `install_plan_fanout`; the asker's thread
      context carried to a pool thread, every `thread_local` of the engine classified in the comment above
      `PlanThreadContext` (plan_cache.cpp); `DeferredPlanChecks` locked; a pool thread's book and structure
      records merged in request order; the comparison under `plan_trace_dir`; `fanout_tasks` /
      `fanout_inline` per op in GET /plan. Found on the way: the asker's operator observer rides
      `at::ThreadLocalState`, so a pool thread's `PlanStructureScope` adds none (`Carried`), else every
      operator would be counted twice. `preparation_ms` is read only as a difference inside one call: not
      merged (the design asked for it; nothing reads it across calls).
    - step 2 (9b80b6e8): `PlanTaskClass` and one class-ordered queue; `may_run_locked`; the plan workers
      are the fan-out's pool (`submit_plan_group`). A replay AHEAD is asked only on a card that takes the
      job (it was queued in the background otherwise, as ahead and background at once: two meanings one
      class cannot hold; a training segment's card always takes it).
    - step 3 (3a to 3e): SDXL VAE, SDXL UNet (one request per query tile, key count
      `attention_query_tile`), LTX VAE decode, MOSS and Anima (one request per (tile, batch); `vae_tiles` /
      `vae_tile.N` and `ImageTemplate::tiles` deleted; `tile_candidates` the one batch ladder,
      `TileCandidate`), the upscaler (`shared_model_request`; `alternatives` list keying, `max_tile_batch`
      and `tile_override` out of the key: they only choose candidates). NOT as the design said, each for a
      reason: (a) the SDXL tiled-attention alternative was offered only where it needs less workspace than
      the native one, decided INSIDE the one trace on plain numbers (a branch no template guard showed);
      now decided per job from the native answer's attention plans, outside both traces, so each request
      always has the same alternatives. Cost to MEASURE in T2: the tiled request is now always planned
      (in parallel), where a dominated one was skipped. (b) MOSS's and Anima's builders keep a loop over
      a candidate list, for the size sweeps (`stage_decomposers.cpp:2509, 3186`) and training
      (`component_plans`), which take every candidate's plans as they are; a plan request traces its one
      candidate (`only`). (c) H3's VAE decode has one request: left on `plan_stage` (plan_each with one
      request is the same call). (d) Z-Image and Flux2 (exact tier, sizes in the key) are not in the
      design's list and are unchanged.
    - step 4: one trace flight per card model and bindings; a waiting card's plans are the new variant
      evaluated on its own device when that agrees with the trace, else its own trace; outcome
      `trace-shared` in the log.
    - step 5 WRITTEN: `PlannedOutput` / `StageResourcePlan::outputs`, `DraftOutput`, `fb::finish_trace`
      records them (`record_outputs`; the storage formula is `output_bytes`' own, `output_storage_bytes`),
      templates evaluate them, R4 (`compare_plans`) compares them exactly, store format 9. Slots named
      (`PlanRequest::output_slots`): SDXL denoise `{0}`; image text `{0}` (Anima `{0,1,2}`); MOSS and Anima
      stages `{0,1,2}` (an inpaint-encode `{-1,1,2}`), Z-Image and Flux2 `{0}`; H3 `{0}` / `{0,1}`; LTX `{0}`.
      NOT as designed: the dtype is an `int` (the header has no torch); a slot below 0 or an undefined
      tensor publishes nothing (MOSS / Anima finish with three tensors of which an op publishes some); a
      traced layout that is not the tensor's refuses the template (`trace->fail`) and never throws.
      NOT DECLARED (their consumers are counted `producer_outputs_undeclared` and planned when ready, as
      before): every stage that publishes something other than what its trace finishes with: the SDXL
      VAE decode and the upscaler (a CPU image), SDXL VAE encodes, the SDXL text encoder (side channel),
      cohorts, H3's cached text. 2.4-a PARTLY DONE 12-18: `PlannedOutput::host` and
      `declare_image_output` (stage_decomposers.cpp): the three stages that publish a host picture
      (`sdxl_vae_decode_final`, `sdxl_enhance_source`, `sdxl_esrgan`) declare it on every plan from the
      sizes they are built with, so `sdxl_esrgan` and the hires encode are planned ahead; checked at
      publish like every forecast. STILL OPEN 2.4-a: the SDXL VAE encodes' latent (a shared-model
      trace of the VAE alone, whose stage output is made after it) is not declared, so
      `sdxl_denoise_hires` is planned when ready. Its declaration needs the encode's published layout
      read from one real run (the `[plan] undeclared output:` debug line `check_forecast` now writes for a
      plan that declares nothing gives it). Also merged: the Anima and MOSS upscale
      stages' two identical planners into `device_image_upscale_plans`.
    - step 6 WRITTEN: `plan::check_forecast` in `StageBus::publish`; per stage op `checks` / `misses` in
      GET /api/v1/plan `forecasts`; a miss is logged at its first and at each doubling. NOT as designed:
      counted per stage op tag, not on the plan-key op record (the publish knows the stage, not the key).
    - step 7 WRITTEN: `fb::phantom_input`, `PlanAheadScope` + `AheadAllocationRefused` (refused in
      `FbCudaAllocator::allocate`, carried to plan_each's pool threads), the forecast asks in
      `start_plan_builds`, `PlanTask::forecast`, GET /plan `ahead` (per stage op: asked, built, no_plan,
      allocation_refused, failed, producer_not_placed, producer_outputs_undeclared). NOT as designed:
      (a) the forecast is made in the driver, not `Stage::forecast_inputs` (it needs the job's stages);
      (b) a forecast build ends in the state the code already had for a replay made ahead that did not
      succeed (`ahead_failed`: not made ahead again, asked in the ordinary way at Ready), whatever it
      ended with: that is "its result is never committed"; (c) a forecast task still queued when its
      stage becomes ready is dropped, so placement never waits for a build that only warms;
      (d) `PlanAheadScope` covers forecast builds only: a training segment's replay ahead uses real
      inputs and is left as it was.
    - AUDIT 1 (Sonnet, steps 1 to 4, 12-18): 2 HIGH, 5 MEDIUM, 5 LOW, 3 NIT. FIXED, all but F10 and F12:
      F1 `plan_candidates` declared before `ComponentPlanRequest` (compile error); F2 the worker asked its
      class after `--plan_idle_`, one stricter than the wait's predicate, so a worker ended with its
      Background or Ahead task queued and the tick started another, each pass; F3 a deterministic training
      job's encode stage reaches `plan_each` under `train::DeterministicScope`, now carried (my list said
      training never reaches it: wrong, corrected); F4 with flights shared across cards, two waiters each
      added the same variant object; F5 a warm `plan_each` queued Fanout entries and woke workers and the
      tick for memo hits: every request remembered is now answered in turn (`remembered`), and a finished
      group's entries are dropped (`PlanFanout::retire`); F6 a queued Ahead replay of a stage that became
      ready is promoted to Placement; F7 the SDXL domination test prepared every attention geometry on
      every call, the scheduler's too: the verdict is remembered per request identity, and a dominated
      tiled request is not asked again; F8 a group task never throws; F9 the fan-out comparison traces as
      the pool's trace was made (template or exact); F11 the fan-out is removed by its owner only; nits.
      F12 (a pool thread's device claim can fail while a device is being abandoned where the asker's nested
      one would not): no change, the build fails either way and is asked again.
    - OPEN 2.4-c (audit 1 F10): a build's candidate requests each repeat the constant work of their key
      (MOSS and Anima measure their weights, LTX and the upscaler build their shape module, once per
      candidate): at once, so no slower in wall time, but N times the CPU on a cold stage. The SDXL VAE
      shares one module (`SharedShape`), proven read-only on Meta; the others need the same proof first
      (the upscaler's `channels_last` path, MOSS's and Anima's Meta pipelines), then one measurement
      shared by the build's requests. T1's comparison under `plan_trace_dir` is the check.
    - step 8 PARTLY WRITTEN (8a): the binding history `plan_bindings.tsv` (counted on plan workers' builds
      only: placement's reads of the same request are not jobs), `plan::would_trace` (a variant's guards
      and R3 with no operator prepared: `PlanVariant::evaluate(..., coverage_only)`), `PlanProbe` /
      `PlanProbeScope` with the guards in `plan_stage` (key_differs, inputs_follow_symbols,
      bindings_differ, exact_tier), probe targets in a build's book (`PlanBook::Answer::probe_key`), GET
      /plan `probes`. NOT as designed: a probe carries EVERY key its stage's build asked (the SDXL
      denoise asks two, one per attention tiling): a request of any other key refuses the probe.
      FOUND: the designed explicit-params refactor of the MOSS / Anima / Z-Image / H3 / LTX sampling
      planners cannot make their probes run: each reads its latent input at sizes that are symbols, so
      guard 2 refuses them (`inputs_follow_symbols`) whatever the entry point. OPEN 2.4-b: such a probe
      needs inputs of the probed size: the producer's own template evaluated at the probe's sizes
      (`PlannedOutput`), as a phantom. Until then B covers those stages (their producers' run is their
      window) and probes cover the SDXL base pass, which has no input and no producer to wait for.
    - step 8b WRITTEN: `Stage::probe_support` / `probe_resource_plans` (the SDXL first pass from noise:
      width, height and steps by symbol name; the pixel-ceiling ask is left to the job's own build),
      `resource_plans_for_inputs(..., probe)` (no book, nothing returned), the scheduler's Probe tasks:
      queued by the ordinary build that traced, one per uncovered tuple of the history, deduplicated
      (`probe_queued_`), run only while the job lives, its card answers, no training segment captures and
      a job of those sizes would still be traced; a refused probe stops its stage's (`probe_refused_`).
    - AUDIT 2 (Sonnet, steps 5 to 7, 12-18): 2 HIGH (both compile errors: the `ask` lambda's bare
      `return;` beside `return queued_here;`; `PlanAheadScope` / `AheadAllocationRefused` unqualified
      inside `namespace fb` in cuda_allocator.cpp), FIXED; 1 LOW (whether a build from phantoms leaves
      anything a real build would not): no change, a forecast build writes only what an ordinary build of
      the same input layouts writes (the memo, template and store are keyed by the layouts read), never
      the stage's committed plan or `build.cards`; publish checks each forecast. The audit lost its
      notes for the slot mappings, the store symmetry and the scheduler sequences at a compaction and
      reports them only as "no defect recorded": T1, T4 and the store round trip are their check.
    - AUDIT 3 (Sonnet, step 8 and audit 1's fixes, 12-18): audit 1's fixes all confirmed correct. Step
      8: 1 compile error, 1 HIGH, 4 MEDIUM, 6 LOW, 1 NIT, ALL FIXED:
      main.cpp lacked plan_cache.hpp; the choice of probes ran inside the Placement build before it was
      reported, unbounded in the history: now its own Probe-class task (`PlanTask::select`), at most 64
      probes a build; a refusal of one size (`key_differs`: a width's residue of 8 is in the key;
      `bindings_differ`; `exact_tier`) silenced the whole stage: only `no_explicit_planner`,
      `unknown_symbol`, `not_plannable` and a failure do now, and every probe that ran is remembered
      (`probe_done_`), so a size whose tile key the planner does not ask is probed once, not after every
      traced build; `would_trace` passed when ANY variant was covered where `plan_stage` uses the FIRST
      that applies (the design's C2 text had the same gap): now that variant's R3 alone, under the
      entry's lock with no copy, returning a bool; the work queue was asked under `plan_mu_`: removed;
      a failing probe warned per size: once, then the stage is probed no more; the history counted per
      request (a job's size once or twice by its tile verdict, and again by a build made ahead): now
      once per ordinary build, by the plan worker, only for a stage that can be probed
      (`plan::note_bindings`), 4,096 sizes kept per op; one probe runs at a time (`probes_running_`);
      a probe is dropped for a failed or cancelled stage; the history file is not rewritten when it
      holds another version's lines.
    - AUDIT 4 (Sonnet, audit 3's fixes, 2.4-a, the hit/retraced counters, 12-18): locks, counters, the
      host-output layouts and the phantoms confirmed; 2 MEDIUM, 7 LOW, 2 NIT, ALL FIXED: the 64-probe cap
      was spent on sizes already run or queued, so sizes past the 64th of the history were never
      reached (now skipped before they count); a queued probe held its stage and inputs after its job
      ended (the tick drops the Probe tasks of ended jobs); nothing thrown in either Probe branch can
      end the worker or leave `probes_running_` standing; `would_trace` evaluates outside the entry's
      lock again (plan_stage takes it on every call); a stage's sizes are counted once a stage, not once
      a card and background build (`bindings_noted_`); the history evicts the size asked longest ago,
      and is trimmed to 4,096 an op at start; the undeclared-output line is built only at debug level
      and for a tensor with storage; `sdxl_enhance_source` reads the request as its run does and
      declares nothing for a job no longer queued. NOT changed: `would_trace` cannot see a variant
      refused at operator preparation (no operator is prepared there): such a size is traced by its own
      job, as without probes.
    - BUILD 12-18: the first build failed on one file (`moss_template` / `anima_template` still took a
      width and height they no longer read: removed).
    - BUILT 12-18 (fae5f1d5), glucose restarted 18:25 with `plan_trace_dir` set.
    - T1 PASSED 12-18 18:25-18:31 (`round43_fanout.ini`: SDXL, SDXL hires, Anima, MOSS, LTX, H3, upscale,
      beside prod traffic): 7 of 7 jobs, 0 `fanout differs` lines, settle differences 0.
    - FOUND at T1, FIXED (not built yet):
      (1) every forecast of an output whose storage is not a multiple of 512 bytes missed
      (`h3_text_encode`, `h3_dit_sample`, `h3_audio_decode`, `anima_text_encode`: planned 12,800,
      published 12,368): `record_outputs` took the allocation's formula, the bytes asked of the
      allocator rounded up to the trace's alignment, where the bus holds the storage's own bytes: now
      the tensor's span when it spans its storage (`output_storage_bytes(..., published)`).
      (2) builds made ahead FAILED for `moss_dit_sample` (7), `h3_dit_sample` (3), `ltx_dit_sample` (2),
      `ltx_connect` (2), `anima_dit_sample` (1), `h3_audio_decode` (1): "planning preceded weight
      preparation" / "model source reached execution before host preparation". A stage was asked ahead
      on its inputs' producers alone: now only when every control dependency (`Stage::after`, what
      prepares it) is Done; and a planner that still meets unprepared weights (prepared by a running
      producer's own work) throws the typed `PlannedBeforePreparation`: GET /plan ahead `not_prepared`,
      no warning, and no unverified template answer kept for it (`plan_stage` rethrows under
      `PlanAheadScope`: before, ltx_connect and h3_audio_decode were answered by a template whose
      verification trace had failed, with a warning).
      (3) "asked" was counted once a stage and "built" once a card: both once a card now.
      OPEN to read after the next build: `sdxl_esrgan` ahead `no_plan` 2 (its planner returned nothing
      while the decode ran).
    - REGRESSION FOUND 12-18 18:39, on prod's jobs on glucose (build fae5f1d5, 18:25 to 18:39): SDXL jobs
      waited 19 s at the median (77 ms in the hour before); `denoise_base` plan builds took 14 to 127 s
      (1.2 to 4 s before). Cause: step 3 (and audit 1's F7 rewrite) asked the tiled-attention request
      beside the native one at every new size (`plan_each`), where the old code traced it only when
      tiling the attention saves workspace; its trace is 0.7 to 2.0 million operators against 0.2 to
      0.5 million. `plan_trace_dir` (set for T1) added its inline re-trace on top. FIXED: native first,
      the verdict from its answer, the tiled request only if it can win; both at once only where the
      verdict is already "offered". Glucose restarted 18:39 without `plan_trace_dir`; the fix is in the
      second build. LESSON for 2.4 A: fan-out is for alternatives that are all offered; an alternative
      that is usually dropped is asked after the one that decides it.
    - SECOND BUILD 12-18 (3797e96c), glucose restarted 18:47. First four minutes of prod traffic, cold
      store: `denoise_base` plan builds 1.3 to 3.1 s (6), SDXL waits 1.5 to 5.1 s (3), no error, no
      forecast miss, no failed build ahead, settle 0 / 0 / 0; ahead `sdxl_vae_decode_final` 6 of 6 hit,
      `sdxl_finalize` 4 of 4 hit; probes queued 21, traced 7, covered 1, dropped 13 (job ended first).
      Between 18:39 and 18:47 (first build, no `plan_trace_dir`) the builds were still 16 to 29 s: the
      trace directory was not the cause.
    - SECOND BUILD, tests 18:51 to 19:00 (`round43_fanout.ini` 7 of 7, `round43_probes.ini` 6 of 6, beside
      prod): no error, settle 0 / 0 / 0, 176 forecast checks with 1 miss (`h3_dit_sample`, to read).
      Ahead: `sdxl_vae_decode_final` 14 of 14 hit, `sdxl_finalize` 16 of 16, `sdxl_vae_encode_hires` 5
      of 5 (2.4-a's declared picture); `sdxl_denoise_hires` 5 `producer_outputs_undeclared` (2.4-a's open
      half). Probes: queued 113, traced 51, covered 4, dropped 58 (the job ended first).
      `denoise_base` builds: 15, mean 1.36 s, max 1.74 s.
      FOUND: no MOSS, Anima, H3 or LTX stage was asked ahead at all: the control-dependency rule of the
      T1 fix required every `after` stage Done, and a chain stage is an `after` of the next
      (`h3_vae_decode` was then built when ready, 9 s). FIXED (third build): a preparation (role Prep)
      must be Done; a chain stage may be running.
    - T5 (first reading, same run, prod's SDXL traffic): probes `sdxl_denoise_base` queued 12, traced 9.
    - THIRD BUILD, test 19:00 (`round43_fanout.ini` 7 of 7): settle 0 / 0 / 0. Ahead still SDXL only
      (`sdxl_vae_decode_final` 4 of 4 hit, `sdxl_finalize` 3 of 3, `sdxl_vae_encode_hires` 1 of 1).
      CAUSE: every family stage has its own `GenerateStageStoragePrep` (role Prep), which is
      `declare_after_target`: held until the stage's producers are done. "Every preparation Done" is
      therefore never true while a producer runs. Probes: queued 120, traced 29, covered 6, dropped 85.
    - WRITTEN for the fourth build (eefdefb3, f6a1c73c; not built, not audited yet):
      - Ahead gate: no rule on control dependencies. A planner that needs what its storage prep
        publishes throws `PlannedBeforePreparation` (outcome `not_prepared`, quiet; the stage is
        planned when ready as before); one that needs only cached sources is planned ahead.
      - `h3_dit_sample` forecast miss (planned 7,292,416, published 7,292,160): a tensor made by a
        planned allocation has the asked (aligned) bytes as its Meta storage; `output_storage_bytes`
        now returns the span when the allocation is that tensor's own and the difference is under
        the alignment.
      - 2.4-a DONE (written): `sdxl_vae_resource_plans(..., published_slot)`: both SDXL encode stages
        declare their latent at slot 0 (in the key); training callers pass none.
      - 2.4-b DONE (written): a probe carries the asking job's shape (`Job::probe_shape`: width,
        height, steps of an SDXL, MOSS or Anima job without a source picture; `PlanProbe::shape`,
        stored with each tuple in `plan_bindings.tsv` version 2). `apply_probe_shape` gives it to
        every planner's read of the request (`params_copy_for`, `image_family_resource_plans`), so
        the stage's ordinary planner runs as that job's would; a templated MOSS or Anima stage whose
        inputs are its own job's is planned from phantoms of the probed sizes (`fb::phantom_like`,
        under `PlanAheadScope`). The `inputs_follow_symbols` refusal is gone; a key outside the
        build's keys is allowed when the probe has a shape (a tiling candidate only that size has).
        `Stage::probe_support` removed (default probe = the stage's planner). No pixel-ceiling ask
        under a probe. A stage whose probes are refused for their sizes three times in a row is
        probed no more. Not probed, by design: jobs with a source picture (their prepared pixels are
        the job's own) and the video families (their plans read the prompt's token runs and the
        host-prepared noise).
      - 2.4-c DONE (written) where the work is shareable: the upscaler's RRDB shape module is one for
        a build's candidates (`call_once`; its forward writes no member), and MOSS's weights
        measurement is one per stage (`MossPipeline::PlanMeasurement`). NOT shared, with the reason:
        Anima's and MOSS's replay modules (the replay's loaders rebind their parameters, per
        candidate) and LTX's VAE module (its forward is not shown safe across threads,
        ltx_resource_plan.cpp).
    - FOURTH BUILD (f6a1c73c, glucose restarted 19:18), tests 19:18 to 19:24 (`round43_fanout.ini` 7 of
      7, `round43_probes.ini` 6 of 6, beside prod): no error, settle 58 / 0 / 0 / 0, 0 discards.
      T4 (ahead, every family): `anima_vae_decode`, `anima_finalize`, `moss_finalize`, `h3_vae_decode`
      (2), `h3_encode_video`, `h3_audio_decode`, `ltx_vae_decode` (2), `ltx_encode_video` (2) built
      ahead; `sdxl_vae_decode_final` 3 of 3 hit, `sdxl_finalize` 1 of 1 hit, `h3_dit_sample` 2 built,
      1 hit. `not_prepared` (as designed, the stage planned at its turn): `moss_dit_sample`,
      `ltx_connect`, `ltx_dit_sample`, `h3_dit_sample` 3 of 5 (2 of 5 planned ahead: an earlier job had
      left the source resident). HONEST LIMIT: a stage whose plan reads weights its own storage
      preparation loads cannot be planned ahead, since that preparation is held until the stage's
      producers are done (`declare_after_target`, so host memory is taken no earlier than the stage
      could start); its ahead ask costs one task of 0 to 46 ms, once a stage and card. The stages that
      gain are the ones after a denoise (decode, finalize, encode, audio), which were the long cold
      builds (`h3_vae_decode` 9.4 s on the job's path in the third build, now built while the DiT runs).
      FOUND: `anima_dit_sample` ahead `failed` ("Anima plan lost prepared DiT ownership", an untyped
      throw); the `h3_dit_sample` forecast still missed (the published tensor is a [1,24,72,26,40]
      float VIEW, 7,188,480 bytes, of a 7,292,160-byte storage: neither the span nor the aligned
      allocation); every `not_prepared` logged an info "failed" line.
      T5 (probes): `sdxl_denoise_base` queued 31, traced 14, covered 6, dropped 11; MOSS probes for
      the first time: `moss_dit_sample` 2 traced of 2, `moss_init_latent` 2 of 2, `moss_text_encode`
      2 of 2, `moss_vae_decode` 1 of 1.
      Plan builds on a job's path: `h3_dit_sample` 1.5 s mean, `h3_vae_decode` 4.6 s (one, a stage
      not asked ahead), `ltx_dit_sample` 3.4 s; SDXL preparation p50 60 ms, max 415 ms.
    - STEP 9 FIRST READING (key fragmentation, MOSS): `moss_vae_decode` 53 keys from 4 stages: one
      key per tile candidate (tile x batch, 7 to 13 a size) and card, each traced once ("no variant
      yet" 53 of 53, 97 to 178 ms each, in parallel). Not a job-level fragmentation: no key carries a
      job's own value; too few MOSS jobs in a window to show reuse. To prove in the fifth build: the
      same test set twice, the second run answered by templates.
    - AUDIT 5 (Sonnet, eefdefb3, f6a1c73c and the three commits before): no crash or hang; 5 MEDIUM,
      7 LOW, 2 NIT. ALL FIXED (04bba972, 59684919), in the fifth build:
      - A flight's waiter got its leader's exception: an ahead build's `PlannedBeforePreparation`
        could fail another job's ordinary build of the same key. `Cache::once` now loops: a waiter
        not itself ahead asks again after a leader's ahead-only error.
      - Untyped "not prepared" throws typed: `prepared_upscaler_for`, `prepared_picture`
        (anima_image.cpp), the LTX text plan, Anima's DiT ownership, and seven stage sources in
        job.cpp.
      - MOSS and Anima probes compared the whole binding tuple (prompt token counts included): a
        probe with a shape now needs the same symbol names only; the symbols the shape does not
        decide are the probing job's own.
      - A probed `*_vae_decode` read "hires" off the probed sizes against the real latent and planned
        the wrong variant: what each input is comes from the job's unprobed template; the sizes are
        the probe's; a stage it cannot do this for refuses (`not_plannable`).
      - `exact_tier` again one size's refusal, not the stage's. `phantom_like` sizes checked.
        `call_once` bodies build from nothing. No pixel-ceiling work under a probe. `not_prepared`
        logs no failure line.
      - The published storage bytes of a view: `TraceAllocation::span` (the unaligned bytes
        `explain()` saw the allocation made for), returned when it equals the storage's bytes.
      Not changed, with the reason: probes run under `PlanAheadScope` (a planner that allocates on the
      device cannot be probed: the same limit as a stage planned ahead).
    - AUDIT 6 (Sonnet, 04bba972 and 59684919): nothing critical or high; 2 MEDIUM, 3 LOW, 3 NIT. FIXED
      (bc8e89e4): a failed flight is erased before its waiters hear of it (a waiter asking again could
      turn on the cache's lock); every waiter asks again after a leader's not-prepared or
      allocation-refused (the leader's own state, never a waiter's); a shaped probe that plans the
      job's own sizes again is refused (`PlanProbe::own`: a planner the shape does not move); stale
      comments; MOSS's measurement resets its DiT config. Not changed, with the reason: the probe
      path's second copy of the request (only jobs without a source picture are probed: small).
    - FIFTH BUILD (bc8e89e4, glucose restarted 19:35), tests 19:35 to 19:37 beside prod:
      `round43_fanout.ini` twice (7 of 7, 7 of 7), `round43_probes.ini` 6 of 6, `round43_steady.ini`
      20 of 20. No `[error]`, no `[plan]` warning, no failed plan build, 0 discards, settle 106 / 0 / 0
      / 0, 0 forecast misses (the `h3_dit_sample` view is right).
      - T2 (alternatives at once): fan-out tasks on plan workers `sdxl vae_decode` 529 (2076 inline),
        `upscale rrdb` 34, `sdxl vae_encode` 29, `anima_vae_decode` 20, `moss_vae_decode` 11,
        `ltx_vae_decode` 6. Cold builds on a job's path over 250 ms: `anima_vae_decode` 363 ms,
        `moss_vae_decode` 328 ms (23 and 15 candidates), `sdxl_vae_decode_final` 509 ms,
        `h3_vae_decode` 1.1 s, `ltx_dit_sample` 0.7 s, `sdxl_denoise_base` mean 1.6 s (max 4.0 s, a
        new size: native then tiled).
      - T3 (flights): 0 failures; no waiter failed by another's build.
      - T4 (ahead): `sdxl_vae_decode_final` 27 of 27 hit, `sdxl_finalize` 14 of 14,
        `sdxl_denoise_hires` 1 of 1 and `sdxl_vae_encode_hires` 1 of 1 (2.4-a: the encode's declared
        latent), `anima_vae_decode` 2 built (1 hit), `h3_vae_decode` 1 of 1 hit, `ltx_vae_decode` 2 of
        2 hit, `ltx_encode_video` 1 of 1 hit, `ltx_connect` 2 built, `ltx_dit_sample` 1 built,
        `moss_finalize` 3, `anima_finalize` 2, `h3_audio_decode`, `h3_encode_video`,
        `moss_vae_decode` built. `not_prepared` (the stated limit): `anima_dit_sample` 1 (typed now),
        `moss_dit_sample` 1, LTX 5. Not asked: `h3_dit_sample` 1 `producer_outputs_undeclared` (H3's
        cached text publishes no planned output: the documented exclusion).
      - T5 (probes): `moss_dit_sample` 12 traced of 12, `moss_init_latent` 12 of 12,
        `moss_text_encode` 12 of 12, `moss_vae_decode` 1 traced, 11 dropped (the job ended first);
        `sdxl_denoise_base` queued 46, traced 17, covered 2, dropped 27. No probe refused or failed.
      - T6 (steady): 20 of 20 while probes ran; no job failed or waited on a probe (one probe at a
        time, lowest class).
      - T7 (typed refusals): every ahead miss is a named outcome (`not_prepared`,
        `producer_outputs_undeclared`, `producer_not_placed`); none `failed`.
      - STEP 9 PROOF: the same set a second time made 0 new keys and 0 new traces on every image,
        H3 and LTX op (`moss_vae_decode` 15 -> 15, `anima_vae_decode` 23 -> 23, `ltx_vae_decode` 8 ->
        8; `anima_dit_sample` 1 -> 2: the other card). Keys are candidates x cards, never a job's.
    - T8 (the full test set once, fifth build, 19:37 to 19:53 beside prod): 278 of 278 ok, 0 tripwires,
      0 `[error]`, 0 discards, settle 1505 / 0 / 0 / 0, 0 forecast misses, 0 failed ahead builds
      (`anima_vae_decode` 23 built ahead, 12 hit, 1 retraced). Probes: `sdxl_denoise_base` queued 298,
      traced 132, covered 2, dropped 164; `anima_vae_decode` 15 of 15 traced; MOSS as T5;
      `anima_text_encode` 1 `bindings_differ` (its plan does not follow the canvas: refused, as meant).
      FOUND: `anima_dit_sample` probes 13 traced, 4 FAILED ("Anima prepared text layout or schedule
      disagrees with execution"): Anima's prepared text carries the job's step schedule, so its
      denoise can be planned at the job's own steps only. FIXED (ba17e8b1 and the commit after): an
      Anima job's shape is its canvas alone, and a probe takes from a history entry's shape only what
      the probing job's own shape names (old entries with steps move nothing). Also: a not-prepared
      ahead build that took over 250 ms was logged "failed" (`h3_audio_decode`, 331 ms): logged as
      "ahead of its preparation".
    - AUDIT 7 (Sonnet, bc8e89e4, ba17e8b1 and the commit after): nothing critical or high. FIXED
      (97314714): MOSS's prepared schedule is the job's steps too, with no check (a probe of another
      step count would have planned a sigma schedule of the probe's steps around the job's forwards):
      MOSS's shape is its canvas alone, as Anima's; SDXL keeps steps (its schedule is parsed from the
      request). A shaped probe's own sizes are compared per key. The failed flight's erase cannot
      leave the promise unset.
    - SIXTH BUILD (97314714, glucose restarted 20:00), tests 20:00 to 20:02 beside prod:
      `round43_anima.ini` (5 Anima and 3 MOSS jobs across sizes and step counts) 8 of 8,
      `round43_fanout.ini` 7 of 7. No `[error]`, no plan warning, no failed probe, no failed ahead
      build, 0 discards, settle 201 / 0 / 0 / 0, 0 forecast misses. Probes: `anima_dit_sample` 34
      traced (40 dropped, the job ended first), `anima_vae_decode` 13, `moss_dit_sample` 23,
      `moss_init_latent` 40, `moss_text_encode` 40, `moss_vae_decode` 2, `sdxl_denoise_base` 5;
      `anima_text_encode` 9 `bindings_differ` (its plan does not follow the canvas: refused before
      any trace, the stage dropped at three).
    - **2.4 DONE 12-18 20:02** (2.4-a, 2.4-b, 2.4-c, T1 to T8, step 9, audits 1 to 7 fixed in full).
      Glucose runs it; the fleet has it at the owner's rollout. Limits stated above and kept: a stage
      whose plan reads weights its own storage preparation loads is not planned ahead
      (`not_prepared`); jobs with a source picture and the video families are not probed; MOSS and
      Anima are probed across canvases, not step counts; replay modules of Anima, MOSS and the LTX
      VAE are per candidate.
- 2.5 Stream depth above 4 (C.18); the stage-input flag not stored with a variant (C.19); the "built plan
  not remembered" rate read and its cause fixed (C.20).
  - **2.5b (C.19) DONE 12-18** with item 2.3: `ProgramSite::input` is stored (plan_store.cpp, read with
    its check at decode); a loaded variant reads the same symbols as a fresh one.
  - **2.5c (C.20) WRITTEN 12-18 (3ba7e6d1; not built).** READ on glucose, 20:00 to 21:27 (build
    97314714): 24 lines, all `cohort_hires`, 6 cohorts of SDXL hires denoises (4 lines each: one per
    candidate of the pass). No single stage's plan was ever "not remembered". CAUSE: a cohort's
    composite exists only from the pass that forms it, so its plan can never be built before that pass;
    the first cohort of every key (the UNet with its LoRAs, the hires steps and denoise, the member
    count, the latents' layout: in prod nearly every cohort) misses, a worker builds it (320 to 610 ms)
    and the cohort narrows to singles meanwhile, by design (nothing waits). Of 6 hires cohorts 1 was
    placed as a cohort; 4 composite builds were read by nobody. FIX (no wait added): the cohort's
    barrier, the time it already waits for its peers (0.65 s in the case read), is when its plan is
    built: `SchedulerDriver::plan_cohort_ahead` asks the composite at the width it waits for and at
    the width ready now, on the lane's card, once a cohort and card; a peer not ready yet stands in
    with a likeness of the first member's inputs (`fb::phantom_like`: the fusion rules give every
    member the first's sizes), so the build runs under `PlanAheadScope`, in the Ahead class, and is
    never counted as a miss of its key. GET /plan ahead `sdxl_cohort`: asked, built, hit (the pass
    that formed the cohort read the book). A cohort whose members are all ready at once has no
    barrier and is planned as before. The placement line for a cohort now says "the cohort's plan is
    not built yet" instead of "built plan not remembered".
    Test: `round44_cohort.ini` (two rounds of three alike hires jobs at once): cohorts placed as
    cohorts, `sdxl_cohort` hits.
  - **2.5a (C.18) CLOSED 12-18: not a defect; the note it came from was wrong.** The note (design, audit
    27) said a streamed stack's last `depth` passes issue no prefetch, so a depth above 4 compiles the
    stack exact. Read again with audit 8 (F1): no planning trace runs a streamed stack.
    `StreamedBlockSequence` needs a CUDA device and a host source and throws without them
    (block_prefetcher.cpp:308); a `PlanTrace` exists only in the plan cache's Meta traces, where the
    stack runs resident through `run_blocks(nullptr, ...)`, every pass alike, and the ring is priced by
    arithmetic (`streaming_ring_bytes(layouts, depth)`, `stream_blocks`). So the depth is a number in the
    plan, never a shape of the traced loop, and any configured depth compiles the same one middle body.
    A fix written first (738eb15e: `fb::plan_repeat` tail_reach) had no caller a trace reaches and was
    withdrawn (7b64d69a), with its rules-check case.
  - **AUDIT 8 (3ba7e6d1, 738eb15e) 12-18: 0 CRITICAL, 0 HIGH; 4 MEDIUM, 5 LOW, 4 NIT, all closed.**
    F1 (tail_reach inert): withdrawn, above. Fixed in 2.5c: F2 the formed cohort's own build now takes
    the place of one made ahead still queued, in the Placement class (it waited behind the Ahead class
    with no priority); F3/F9 a cohort that could not be asked (its key being built for another cohort,
    a peer not prepared) is asked again after 50 ms, not marked asked for good nor tried at every pass,
    and "asked" is counted only when a build was queued; F4 every member stands in a build made ahead
    as a likeness (no latent kept alive by a queued task; a non-contiguous input stands in itself, its
    layout being part of the key); F5 the asked entry names the members in id order; F6 a job's end no
    longer forgets every cohort asked (entries age out); F7 a key's book keeps the other cohorts'
    answers beside a build's own (64 at most) instead of being replaced; F8 "built" only when plans
    came back ("no_plan" otherwise) and "hit" only when no ordinary build of the key came between; NITs
    (comments, the outcome list in plan_cache.hpp). A build that ended ahead of a peer's preparation
    is asked again after 100 ms.
  - **AUDIT 9 (3bbb4cf5) 12-18: 0 CRITICAL, 0 HIGH; 1 MEDIUM, 5 LOW, 3 NIT, all fixed.** The supersede
    path, the likenesses and the book merge held. MEDIUM: a build made ahead that ends with no plan
    for a reason that stays was asked again every 100 ms for the whole barrier, with an info line each
    time: now asked again after 100 ms doubled each time (100, 200, ... 1600) and then no more, the
    line at debug. LOW: the formed cohort's build is queued before the one made ahead is taken out (a
    failure between could strand the key); the book's merge is copied outside the lock and its comment
    says what is kept; asked entries drop a minute after first asked, not by their retry time; a build
    dropped for a card not answering is asked again; a key given up until read is not asked every
    50 ms (`DetachedAsk::Refused`). NIT: "unshared" said for a build none of whose answers a formed
    cohort reads; "asked" counted before a worker can count the outcome; `build_detached` holds its
    lock once.
  - **AUDIT 10 (4399e87e) 12-18: 0 CRITICAL, 0 HIGH, 0 MEDIUM; 3 LOW, 2 NIT, all fixed.** A task not
    queued is let go outside the lock; a key's book that changed while a build's merge was copied is
    read again where it is replaced; a cohort refused because its key is given up until read is asked
    again after a second; the task's id held in a local; a failed merge said and the build's own
    answers kept.
  - **AUDIT 11 (ab20be34) 12-18: 1 MEDIUM, 2 LOW, 1 NIT, fixed.** The replaced book's last holder was
    let go under the lock (now beside `replaced`, unlocked); the second merge ran under the lock (now
    a loop: copy unlocked, compare and exchange locked); the retry code is one lambda. Not changed:
    a cohort whose key is given up builds its composite once a second while it waits (the only cause
    of Refused that reaches there; no lane and a stopped planner return before the composite is made).
  - **TEST 1 (build 0f4c2350, glucose 22:00, round44_cohort) 6/6 jobs, settle 0 differences, but the fix
    did not reach the case:** 4 cohorts formed (2 base, 2 hires), each with all three members ready in
    one pass (`ready=3 potential=3 target=4`, window past): no barrier, so nothing was asked ahead
    (`ahead` empty), each missed at width 3 and at 2 and ran as singles, the composites built after
    (879/906 ms base, 522/586 ms hires). The barrier is the rarer case. FIX WRITTEN: the cohort is
    asked where it can first be seen, in the pass that plans pending stages ahead of their inputs
    (plan 2.4 B): the pending SDXL denoises whose producers run are known there with the inputs each
    will get; every pair that fuses (`sdxl_denoise_fusion_compatible`, remembered once true) makes a
    cohort, asked through the same `plan_cohort_ahead` on each card that batches, at every width from
    all of them down to two (what the placing pass tries as it narrows). The barrier call stays.
    A hires cohort has the base denoise and the upscale to be built in; a base cohort only its text
    encode (its members' prompts must be encoded before they fuse), so a first base cohort of a key
    may still narrow once.
  - **TEST 2 (build a24c4b26, glucose 22:07, round44_cohort) 6/6, settle 0 differences; asked 2,
    built 2, hit 0: seen too late.** The first round's hires cohort was asked ahead at widths 3 and 2
    and both built (485/490 ms), 16 ms AFTER the cohort formed (22:07:54.264 against .280): the pass
    plans one level ahead, so a hires denoise was seen coming only while its encode ran. The second
    round's was not seen at all (its encodes did not overlap). FIX WRITTEN: planning ahead goes down
    the job's chain. A producer not placed yet says what it will publish by the plans its own build
    left in its book (`planned_output_of`: the output every plan of every answer declares alike, on
    the job's card first), so each stage is planned a pass after the one before it and a hires denoise
    is seen from the base denoise's start: seconds, not the encode's fraction of one. Every family
    gains it (the decode and finalize stages of a job are planned while it samples).
  - **TEST 3 (build 25fd2075, glucose 22:15) 6/6, settle 0 differences, forecasts 36 checks 0 misses;
    the chain works (decode 17 asked 15 hit, encode 12/9, hires denoise 10/6, finalize 8/8) but stops
    at the upscaler:** `sdxl_esrgan` 10 asked, 10 `not_prepared` (its model is prepared only once its
    producers are done), so it left no plan to read and the hires denoise was still seen only from the
    upscaler's run on: its cohort asked at width 2 only, built 32 ms after the first round formed and
    11 ms before the second (which then missed at width 3, never asked, and at 2). FIX WRITTEN: a stage
    that publishes a picture says so without a plan (`Stage::declared_output`: the SDXL final decode
    and the upscaler, from the same `image_output` their plans declare), and `planned_output_of`
    reads that first: the encode after the upscaler is planned in the base denoise's first pass.
  - **TEST 4 (build 957caf6c, glucose 22:23) 6/6, settle 0 differences, forecasts 37 checks 0 misses;
    sdxl_cohort asked 4 built 4 hit 0.** The second round's hires cohort was built ahead at widths 3
    and 2 (626/730 ms) 50 and 160 ms BEFORE it formed, and still was not read: width 3 "no complete
    plan yet", width 2 "cohort_hires is not built for these sizes". So the key a build made ahead
    answers is not the key the formed cohort asks. Not known which part differs: FIX WRITTEN to say
    it (a plan not built names its key and what its book held of it, a composite's build the keys it
    answered: `plan::key_tag`), and the one difference found by reading closed: a likeness was made
    contiguous with a storage of exactly its elements (`fb::phantom_like`), not the tensor's own
    strides, offset and storage (`fb::likeness`, new, used for every member and for what the pass
    remembers). Also found: the hires encode, now asked in the job's first pass, threw an untyped
    "VAE resource planning preceded prepared component metadata" (10 `failed`): typed
    (`PlannedBeforePreparation`), and a build that ends ahead of the job's preparation is asked ahead
    again (100, 200, 400, 800 ms; 5 asks), since the metadata is published a moment after the job's
    first stage starts; before, it was never asked ahead again.
  - **TEST 5 (build 06c28249, 22:34) 6/6: the keys are the same.** Round 1's build made ahead answered
    key b5c4c5660ae223f0 and the formed cohort asked b5c4c5660ae223f0, 48 ms before the build ended
    (the likeness fix, or it always was: test 4's lines named no key). Still seen only from the
    encode's placement on.
  - **TEST 6 (build 0d92d9be, 22:41) 6/6, settle 0 differences, forecasts 0 misses: built in time, and
    refused for another reason.** Round 1's cohort plans were built ahead at widths 3 and 2 (470/514
    ms) 73 and 35 ms before the cohort formed, and it narrowed to single jobs with no plan missed:
    "no complete plan yet" was the placement gate that a composite is read only on a card where EVERY
    member's own plan is built, and one member's own build (asked the moment it became ready) was
    still a worker's. FIX WRITTEN: on a card every member was asked for (none the workers passed
    over, which is what the gate is for), a cohort whose own key has a built book is read without the
    members' own plans. Also read: hires denoise `producer_plans_differ` 6: the encode's plans lay its
    latent out differently between themselves, so the chain still stops at the encode and the cohort
    is seen about 0.5 s ahead; which two layouts is now said once a producer. Round 2's cohort was not
    asked ahead at all, with no line: to be read with the next run.
  - **TEST 7 (build df1e0345, 22:46) 6/6, settle 0 differences, forecasts 0 misses: THE FIRST COHORT
    PLACED FROM A PLAN BUILT AHEAD.** Round 1: asked ahead 22:47:06.952, built at widths 2 and 3
    (593/576 ms) by 07.547, formed 07.549, `[sdxl-cohort] physical_stage=...#7 width=3 cuda=0
    pass=hires`, `sdxl_cohort` hit 1. Round 2: asked 450 ms ahead at width 2 only and built 50 ms
    late; it narrowed. The reason the cohort is seen so late, said by the new line: the encode's
    alternatives lay its latent out differently (untiled row-major `strides=[122880,30720,160,1]`,
    tiled channels-last `[122880,1,640,4]`). FIX WRITTEN: an answer's output is its first
    alternative's that declares the slot, the one placement prefers; only two REQUESTS that differ
    stop the chain. A forecast that turns out the other alternative is a miss, counted, as any.
  - **TEST 8 (build 0fc874d3, 22:51) 6/6, settle 0 differences, forecasts 0 misses; cohort hit 0.** The
    chain still stopped at the encode: its two layouts are two ANSWERS of its book (one request per
    alternative), not two plans of one answer, and a book has no order. FIX WRITTEN: each build records
    the outputs of the plan it made first (`PlanBuild::planned_outputs`, per card; plans come in the
    order placement prefers), and a pending producer's output is read from that, not from its book.
  - **AUDIT 16 (06c28249..0fc874d3) 12-18: 0 CRITICAL, 0 HIGH; 2 MEDIUM, 3 LOW, 3 NIT.** Confirmed: a
    cohort's run reads nothing of its members' single plans (claim, reservation, fit, release), so the
    new gate is memory-safe; cards the workers passed over are never in `plan_asked_`. Fixed: the gate
    drops a card a member's build was given up on; "the first plan is placement's choice" was false
    (placement picks by priced cost, the simpler between equals), so the recorded output is the plan
    neither streamed nor tiled and the comments say what it is; the loop wakes at the earliest
    `ahead_again_at` and a stage ready meanwhile is asked at once; stale comment; include order.
    Left, noted in the code: the gate tests that the composite key has a book, not that the book
    answers this cohort's sizes (the read is that test; a miss is the same build the old gate reached
    after the members' builds, bounded by `composite_misses_`).
  - **TEST 9 (build 9d32d595, 22:58) 6/6, settle 0 differences, forecasts 0 misses: BOTH HIRES COHORTS
    PLACED AT WIDTH 3 FROM PLANS BUILT AHEAD.** `sdxl_cohort` asked 6, built 6, hit 2. Round 1: asked
    22:58:21.895, built by 22.439, formed and placed 22.484. Round 2: asked 27.569 (1.9 s ahead, down
    the chain from the encode's recorded output), built by 28.625, placed 29.461. No "not built yet"
    line in the run. Base cohorts still have no head start (stated limit: nothing precedes them).
  - **AUDIT 17 (825a2a67, 9d32d595) 12-18: 0 CRITICAL, 0 HIGH; 2 MEDIUM, 4 LOW, 3 NIT.** Fixed: an
    output is recorded only by a build that made plans (an ordinary build with none overwrote a
    forecast's record with nothing) and the lookup takes the job's card, else the lowest card whose
    record declares the slot; the worker wakes the pass whenever it sets a time to ask again (it woke
    it only as the stage's last build); the recorded plan is the least of {streamed, tiled}, the
    selector's own tie-break; comments, include order. Not defects (traced by the audit): one spare
    wake for a time already taken up; the end-of-pass erase.
  - **TEST 10 (build 0387ff59, 23:02, a prod video running beside it) 6/6, settle 0 differences,
    forecasts 0 misses; `sdxl_cohort` hit 2: round 2 placed at width 3, round 1 at width 2.** Round 1's
    width 3 was built ahead (key e51dab3face03709) and the formed cohort asked b43646f3f5a4c058: one
    member's encode had run on cuda 1, so its latent arrives from the other card, which is part of the
    key, and the build ahead gave every pending member the leader's likeness. FIX WRITTEN: each member
    is planned from its own forecast inputs; the cards they arrive from are part of what was asked (so
    a change asks again); a likeness made from a producer not yet placed is worked out once more when
    its producers are placed. Limit, stated: a cohort whose members arrive from different cards has a
    key per ORDER of its members, and one order is built ahead.
  - **TEST 11 (build 150ed318, 23:09) 6/6, settle 0 differences, forecasts 0 misses: both hires
    cohorts placed at width 3 from plans built ahead** (`sdxl_cohort` asked 7, built 7, hit 2). Round
    2 shows the correction at work: asked 1.9 s ahead from chained likenesses (keys 9092.., 9761..),
    asked again when the encodes were placed (474b76.., 85469f..: the keys the cohort then read).
  - **AUDIT 18 (be7d9f4e, 0387ff59, 150ed318) 12-18: 0 CRITICAL, 0 HIGH; 2 MEDIUM, 4 LOW, 1 NIT.**
    Fixed: what was remembered of a stage stays, and is still offered to the cohort pass, until the
    new likeness is worked out (it was erased first: a recompute that found a producer's plan not yet
    committed dropped the stage from its cohort); only a cohort's candidate is worked out again; the
    arrivals in what was asked are those of the members at that width, sorted with their ids; the
    sources are kept as likenesses (no latent held through the function); comments.
  - **AUDIT 19 (868b70fb) 12-18: 0 CRITICAL, 0 HIGH, 0 MEDIUM; 2 LOW, 1 NIT.** Fixed: a remembered
    stage offered on a failed recompute is kept through the pass's end by the offer itself (it rested
    on `plan_asked_`); the arrival card is read from the tensor, before its likeness is made; the path
    where a stage fuses no longer is commented.
  - **TEST 12 (build be899dfa, 23:13) 6/6, settle 0 differences, forecasts 0 misses; `sdxl_cohort`
    hit 1: round 2's hires cohort placed at width 2, its width 3 built ahead under another key.** The
    members' likenesses, chained from encodes not placed yet, stood on the card each encode's plan
    happened to be recorded for; the encodes all ran on cuda 0; the correction is possible only from
    the encode's placement on, 180 ms before the cohort forms, and the build takes 500 ms (test 11's
    correction came in time by luck). FIX WRITTEN: a chained member's device inputs are forecast as
    arriving from the cohort's own card (`fb::likeness_on`); a member whose producer is then placed
    elsewhere is asked again from there, as before.
  - **TEST 13 (build 78dea2e9, 23:22; the set run twice, 12 jobs) 12/12, settle 0 differences,
    forecasts 0 misses: ALL FOUR HIRES COHORTS PLACED AT WIDTH 3 FROM PLANS BUILT AHEAD, no "not built
    yet" line for a hires cohort.** `sdxl_cohort` asked 19, built 19, hit 5 (the second run's builds
    were answers already held: elapsed 0 ms). **2.5c DONE 12-18 23:25; item 2.5 DONE** (2.5a closed
    not a defect, 2.5b done). Limits, stated: a base cohort has no head start (nothing precedes it:
    it misses once per key and narrows); a cohort whose members' latents arrive from different cards
    has a key per order of its members, and one order is built ahead; a job's first cohort after its
    model is prepared is asked from the encode's placement on (about 0.5 s; test 13's first cohort
    was built 25 ms before it formed). Audit 20 of the last commit runs.
  - **TEST 14 (build 4d2e8517 with audit 20's fixes, 23:32) 6/6, settle 0 differences, forecasts 0
    misses; `sdxl_cohort` asked 10, built 10, hit 1. The two stated limits, seen, no new defect.**
    Round 1, the first hires cohort after the restart: asked 540 ms before it formed (from the encodes'
    placement: the encode cannot be planned ahead until the model's prepared metadata exists, so
    nothing chains before it), built in 627 and 673 ms, 93 and 135 ms late; narrowed to single jobs.
    Test 13's same cohort was 25 ms early: this one is a race the build wins or loses by a tenth of a
    second, once per model after a restart. Round 2: asked 1.3 s ahead, built in time; the third
    job's encode ran 0.8 s after the others, the barrier did not wait for it, and the two ready
    members were placed as a cohort of 2 from the plan built ahead (the hit). NOT DONE, on purpose:
    holding a formed cohort for a build known to be a tenth of a second from done is a scheduling
    decision (an accepted job waiting), which belongs to the parked scheduler redesign, not here.
  - **AUDIT 20 (78dea2e9) 12-18: 0 CRITICAL, 0 HIGH, 0 MEDIUM; 2 LOW, 2 NIT.** Confirmed: a wrong
    forecast of the arrival card is another key, never a plan run. Fixed: which inputs are chained is
    kept per input (every device input of a member with one chained input was re-stood); a throw
    while a cohort's inputs are made is counted. Kept, stated: an offer of what was remembered stays a
    forecast "from this card" while its producers' plans cannot be read (a few ms); a cohort on
    another card than its members' jobs is built ahead only from the producers' placement on.
  - **AUDIT 15 (91354290, 957caf6c) 12-18: 0 CRITICAL, 0 HIGH; 1 MEDIUM, 3 LOW, 2 NIT.** Confirmed: the
    three declared pictures equal what their stages publish. Fixed: a stage remembered as asked ahead
    still has its cards asked every pass (a card that refused then, or was offline, was never asked);
    likenesses are exact (`is_meta()` was false for a phantom, so each was remade contiguous); pairs
    apart are dropped when due; the source-picture stage reads its request once. Left: likenesses are
    kept for every remembered stage (the ask needs them now); `check_forecast` compares a published
    tensor with the plan's output, which the declared one equals by construction (one helper).
  - **AUDIT 14 (25fd2075) 12-18: 0 CRITICAL, 0 HIGH; 3 MEDIUM, 5 LOW, 2 NIT.** Confirmed safe: a plan
    built from a chained likeness is never run on other sizes (a forecast marks no card built; the ready
    stage is built from its real inputs; placement answers an exact key only). Fixed: F1 a host picture
    was never in a book (declared after the plan is made), so the chain stopped at every decode and
    upscale: `Stage::declared_output`, written with test 3, and the source-picture stage too; F2 what was
    asked ahead is kept through the pass between two of a job's stages (it was dropped whenever none
    ran, and with it the builds the chain reads); F3 a stage asked ahead is not worked out again every
    pass (`asked_ahead_`: its likenesses kept, a cohort candidate offered from them), the fusion tests
    compare pass and size before copying a request (all three), a pair found apart is compared again
    after 100 ms; F5 a stage is in a set only once a card was asked for it; F7 no "unavailable" count
    for a stage already asked; F9 a likeness that cannot be made leaves the stage for its turn. Stated,
    not changed: F4 a book that holds forecasts of differing outputs says nothing (the chain stops
    there; safe); F6 the asked entry is by members, so a set that changes is asked again and the two
    askers may each queue a build of one key (a memo hit); F8 a likeness on another card than the real
    input's is a miss.
  - **AUDIT 13 (a24c4b26, 0f4c2350) 12-18: 0 CRITICAL, 0 HIGH; 3 MEDIUM, 5 LOW, 1 NIT.** Fixed: F1 the
    width asked ahead is no wider than the card's lanes and no card a member ran out of memory on is
    asked; F2 the candidate test cannot end the pass; F3 one set of the stages that fuse is asked at
    each width (a cohort's plan is keyed by structure, not by members), not one per leader; F4 the
    barrier and the pass ahead keep separate asked entries; F5 a pair is compared once a pass; F6 the
    merge remembers the keys it took instead of copying the build's answers; NIT the card is marked
    asked only when a set of two or more was made on it. Stated, not changed: F7 a base cohort has no
    head start (its members fuse only once their prompts are encoded, and are ready a pass later);
    F8 a peer whose latent arrives on another card than the leader's is another key (a miss, not a
    wrong plan).
  - **AUDIT 12 (a9380cd0) 12-18: 2 LOW fixed** (a newer book's answers now win over the older book's
    in a full merge; the merge loop ends after four changes of the book), 1 NIT left (a harmless reset).
- 2.6 NEW 12-18 (found by design 2.2d, outside its scope): Sage3's `head_chunk` (sage3_glue.cu:91-97) cuts the
  head loop so a chunk's `delta_s` stays under a fixed 768 MiB. The plan charges the real bytes, so admission
  is not guessed; but the chunk is a fixed number where the stage's own activation budget exists (rule: no
  fixed values), and it sets the pass count class of `sage3_heads_owned`. To do: read what the constant was
  measured for (git history, the H3 10 s stack notes), then either make the chunk one of the stage's planned
  alternatives (as the VAE tile ladder is: the scheduler picks the largest that fits) or show the constant is
  the kernel's own limit and say so in the code. After the current build.
  - **2.6 DONE 12-18 23:55: the constant is a tile size, named and explained in the code
    (`kDeltaChunkBytes`); neither of the item's two endings as written.** Read: it was chosen with the
    10 s fix stack (2026-08-16: delta_s whole was one 3.1 GiB ask at 44,330 tokens, 56 heads; "under
    ~768 MB, identical math"), not measured against anything. It is not the kernel's limit, and it is
    not an admission guess: every chunk's bytes are traced from the same formulas. What it trades is
    launches for transient bytes (a chunk = a bmm, a cast, one mha_fwd; 50 blocks a forward). The
    three number-free designs, each worked through and rejected:
    (a) a ladder the scheduler picks from, as the VAE tiles and the SDXL query tile: every
    alternative is one more trace of the whole sampler per key, 1.2 to 3.6 s each on glucose tonight
    (`[plan-build] op=h3_dit_sample`), on the job's path at a new size; the SDXL query tile asked
    beside its native request took prod's cold denoise builds from 1.2 s to 14-127 s (12-18), and the
    rule that fixed it there ("offered only where it needs less") has no number-free form here: one
    head always needs less.
    (b) one head a chunk always (least memory): 55 more chunks a block, 50 blocks a forward, at every
    size; at a few microseconds a launch (NVIDIA forum figures, 2.5 to 7 us a null launch) and three
    library calls a chunk that is tenths of a second a forward on clips whose delta_s is kilobytes.
    (c) the chunk bounded by the attention's own output ([1, H, L, D] bf16, what it must hold
    anyway): heads = 458752 / L, the same as today at 10 s (10 heads against 12) but growing with the
    sequence: 3 heads, 2 GiB, at 146k tokens where the tile gives one head, 666 MiB. Wrong way for the
    20 s target.
    Sources: SageAttention3, arXiv 2505.11594 (the FP4 attention this glue runs; upstream computes
    delta_s whole); NVIDIA developer forum on launch overhead (forums.developer.nvidia.com/t/350194);
    NVIDIA CUDA Graphs introduction. Seen on the way, not changed: the 481-frame trace's reuse pool
    holds 3 blocks of 592 MiB and 2 of 672, these chunks and their casts. No build needed for the
    behaviour (a named constant of the same value); compiled with the next build.
- 2.7 NEW 12-18 (same source): sdxl `denoise_base` had 64 "no variant applies" refusals in the 06:50-09:19
  window, read as cuDNN choosing a different workspace per convolution geometry (a real allocation
  difference). To do: read the refusing guards on the next build's window, count variants per key against
  the limit of 8, and confirm no key approaches it; if one does, it is E20's class (a count or a pad
  splitting variants) and is fixed the same way.
  - **2.7 DONE 12-18 21:27 (read on glucose, build 97314714, window from 20:00).** `denoise_base`: 68
    keys, 136 variants (2.00 a key), 68 "no variant applies" traces, 0 discards, none at the variant
    limit. The refusing guards, from the log's reasons: a convolution making a different number of
    workspaces at the new geometry than at the trace (55 of 68: cuDNN's own choice per geometry, a real
    allocation difference, so a new variant is the right answer), the step loop's pass class (11), an
    attention operator's workspace count (2). No reason lists more than two refusing variants: no key
    holds more than three of the limit's eight. `denoise_hires` 22 keys, 34 variants; `moss_dit_sample`
    31 / 62; `ltx_vae_decode` the highest at 2.9 a key (40 / 116), still under half the limit. Not E20's
    class: nothing to fix. Coverage probes (item 2.4) now trace these geometries off the job's path.

### Tier 3: the readiness system (engine and bot together)
- Tier 3 IN DESIGN 12-18 23:59: two design agents run (Opus 5.5, medium), one file each, rolled in here
  when done: `design-3.1-engine-readiness.md` (ROLLED IN 12-19 00:10 as "DESIGN 3.1 (engine readiness), second pass" at the end of this file; the engine: the duplication search of every discovery, hash,
  header read and presence test; the advertisement and intake paths; the one path) and
  `design-3.2-bot-availability.md` (ROLLED IN 12-19 00:25; the bot: every reader of a burrow's sets, the one availability function,
  the accepted-job race of 3.3, the test-bot registration of 3.4).
- 3.1 One found-hashed-read-ready path for every file a job can use; nothing advertised before it is ready;
  intake rejects at once; every dispatcher wait removed (list D.24; the "Item 3" section above).
- 3.2 Bot: one availability function for models and LoRAs (and embeddings a prompt names); a thing no burrow
  has ready is unknown everywhere; assignment only to a burrow with all of it ready.
- 3.3 The accepted-job race: what the bot does with an "unknown LoRA/model" rejection, fixed if it fails
  without a refund or without trying a burrow that has it.
- 3.4 A LoRA the TEST bot installs on a shared burrow is registered by the PROD bot: designed out.
- 3.5 DONE 12-18: 97 files copied from maltose to glucose's `loras/moss`, 0 hash mismatches; prod
  `lora_servers` id 2 `install_base_dirs` set to `moss`; sucrose given its missing file (60aeb616...9a4b,
  hash verified). Glucose advertises 117 MOSS LoRAs, sucrose 116. Glucose's LoRA disk: 25 GiB free (92%
  used). Was: MOSS LoRAs on glucose: install row set to `moss`, the 97 files copied from maltose, verified by hash;
  sucrose's one missing file found (operational; can be done as soon as the owner says go).

### Tier 4: audits and tests owed (cheap; audits run in the background beside other tiers)
- 4.1 DONE 12-18 as audits (findings and their fixes: "Findings of the owed audits" below): audits never run: bot c44ee15c, 0ad1e368, 2da59648, bcecf365; bot 2762d583 re-audit; engine
  e71b1dee, 488839a9, cacefac2 (list B.7-9). Every finding fixed.
- 4.2 Tests never run: encode overlap under load; the too-small-video refusal through Arden; the canonical
  testset at the milestone (list A.2); non-owner Animate refusal and the two 12-14 bot rounds (F.49).
- 4.3 The offline config comparison promised 12-14 (A.5).

- 4.x AUDITED 12-18 (Sonnet): engine af530eb5 and bot 4c6f021a, the two commits that had none. No HIGH or
  MEDIUM. Fixed: "a emb, BREAK b" left a comma before the BREAK (bot cd64fa7c); a redundant null test in
  the failed-job frame (engine). Answered: the served figure cannot double-count across claims, because
  every claim makes a new engine job with its own clock (http_server.cpp's submit handlers; job.cpp:100),
  now said where the bot keeps the figure; a blank line the user typed after a removed word's line stays,
  as intended.

### Tier 5: bot behaviour changes the owner settled
- 5.1 DONE 12-18 on test (bot e911f85c, b8bbeffc; audited clean; test job 990011679, an Enhance on
  mossImage_sft8step through Arden: 8 steps, denoise 0.60 on both fields, FINISHED; prod gets it with its
  next update): MOSS enhance denoise 0.6, distilled or not, one constant.
- 5.2 DONE 12-18 (bot e911f85c; audited clean; the file is re-read when it changes, live on the test bot;
  prod gets it with its next update): Prompt Assist: the LoRA count and total-weight instructions removed.
- 5.3 DONE on test 12-18 (bot e5e900fc, leftovers 1a723056; Arden: the status message reads
  "⏳ Adding to queue..." with no estimate and the picture arrived; audit: only leftovers, removed; prod
  gets it at the owner's next bot update): wait estimates removed; the queue messages' wording unchanged.
- 5.4 DONE 12-18: one default negative on both databases:
  `lazyloli, boring_e621_fluffyrock_v4, deformityv6, easynegative, bad-hands-5, bad anatomy, bad quality,
  low quality, signature, watermark, patreon, username, (human)`.
  The four added words are the ALIAS names, on purpose: an alias is the one mechanism that picks the modern
  embedding per SDXL family (EasyNegative -> lazyneg on Illustrious/NoobAI, zPDXL3 on Pony, negativeXL_D on
  other SDXL; bad-hands-5 -> lazyhand / NEGATIVE_HANDS; deformityv6 -> Stable_Yogis_Anatomy_Negatives_V1-neg
  / deep_negative_pony / DeepNegative_xl_v1; boring_e621_fluffyrock_v4 -> boring_sdxl_v1). A modern name
  written directly means that one family's file on every SDXL model (`FoxEmbeddings.Resolve`: an
  embedding's own name wins wherever its type matches), and a modern name cannot be aliased.
  Checked: all ten target files are on glucose, sucrose and maltose (carbohydrate serves no SDXL). Proven on
  the test bot (job 990011682, xavier_v10: embedding_stats shows lazyhand, lazyneg, lazyloli,
  Stable_Yogis_Anatomy_Negatives_V1-neg, boring_sdxl_v1; job 990011683, mossImage_sft: none). Prod's
  setting is written; the prod bot reads settings at start or on the admin reload command.
  With it (bot 6b444981, awaiting its audit): the embedding-removal defects C1-C4 fixed; a type with no
  embedding at all removes every catalogued name by rule.
- 5.5 A claim reply after the bot gave up: cancelled on the burrow by attempt, only if proven safe for the
  good copy; otherwise left, with the reason recorded (list F.45a).
- 5.6 NuGet packages updated where safe.

### Tier 6: smaller fixes (each still a valid finding in today's code)
Engine:
- 6.1 The bake's non-finite warning silent for weights the family never reads.
- 6.2 `/loras/classify` parsed off the connection thread (D.27).
- 6.3 `job.cpp:1241` hires size through the one formula (D.28).
- 6.4 REPLACED 12-18 by DESIGN 1.1's check (c92bd84b): the flag is never cleared, and `Gpu::try_claim_stage`
  throws for a weighted stage of a weights-done job, which fails that stage loudly (D.29).
- 6.5 `gemma3_encoder.cpp:166` argument check not classed as a card fault (D.30).
- 6.6 `ltx_pipeline.cpp:443` stock-cache emptying revisited (D.31).
- 6.7 `moss_distill_space()` follows its file; LTX step-cache settings in the INI; `restart_wait()` state
  check; the tagger cache's static; the CCCL path (D.32).
Bot:
- 6.8 AUDITED 12-18 (Sonnet, on a4aa791f / cd64fa7c: no HIGH; 3 MEDIUM, 4 LOW, 2 NIT). FIXED in bot
  d1433d53 (built, test bot restarted on it): the resent message no longer becomes the job's message. It is
  recorded in its own table `queue_resends` (qid, msg_id, tele_id, tele_chatid, date_sent; created on TEST;
  **to create on PROD before the bot update**), so replies and votes on the first message still find the
  picture and the job (`images_tg_info` and `queue.msg_id` are untouched), and those on the resent one find
  them through `FoxQueue.IdByResentMessage`; an admin's press records the admin's chat, never the owner's
  job; the follow-up (`then`) fails to its caller when the result is there at once; presses for different
  things on one old message each wait (the notice's name carries the purpose). `ReadMessageIDAsync` and
  `NoteResultMessageAsync` are removed again. Answered, not changed: the pressed old message cannot be
  redrawn (that is why the result is resent); a follow-up notice raised while its resend drains waits one
  turn of the chat's pending queue. NIT "a,emb, BREAK b" gives "a,BREAK b": to fix with the next bot change.
- 6.8 RE-AUDITED 12-18 (Sonnet on d1433d53: no HIGH; 2 MEDIUM, 4 LOW, 2 NIT). FIXED in bot aded544e
  (built, test bot restarted): a job's message id is used only in the job's own chat
  (`FoxSendQueue.ResultMessageInAsync`), so an admin's press from another chat neither compares nor answers
  a foreign id; a resend whose record cannot be written still serves the press; waiting resends are per
  user; plain insert. `queue_resends` CREATED ON PROD 12-18 (new table, before the update). Kept: a failed
  lookup in `FetchByMessage` is logged and reads as no picture, as its first query's failure always did.
- 6.8 WRITTEN 12-18 (bot a4aa791f; its audit is running; the bot build is running). A result sent again
  becomes the job's message (`SetMessageID`), so a later press on the old message finds a result message
  with a later id and gives it the buttons, or answers it, with no upload; one resend of a job at a time
  (a keyed gate); where the chat takes no message (a flood wait, a group's slow mode) the resend waits
  in the chat's pending notices (`FoxTelegram.SendWhenTakenAsync`: a notice whose message its poster
  makes) and uploads only when it is posted. No new string, no schema change, no callback change.
  TEST owed (Arden, test bot): a press on a result older than the test bot's addressable window, twice
  (one upload, the second press edits the resent message); the same in a slow-mode group.
  `ResendResultAsync` re-uploading on every press, and slow mode (F.44).
- 6.9 WRITTEN 12-18 (bot, awaiting build and audit): the liveness stamp's attempt check (F.45b); the frame's
  attempt is parsed once for its three readers.
- 6.10 (WRITTEN 12-18, bot 3c3c60a2: one `FoxTelegram.SendReplyOrPlainAsync` for the two reply-or-plain
  copies; the callbacks' copy resends the result first, a different act, and `ShowScreenAsync` already owns
  the edit case. CLOSED 12-18: the flagged-image rule is already one function, `FoxImage.RequireUsable`;
  the other sites flag an upload or skip a training image, which are different acts. The stand-in
  messages: WRITTEN 12-18, bot 2b3391f6: fourteen sites, one
  function; the two that also fill the sender or the peer are different shapes and stay.) Duplication: MESSAGE_ID_INVALID handling (four places), the flagged-image rule (four places), the
  eight stand-in `TL.Message` objects (F.46).
- 6.11 WRITTEN 12-18 (bot 0299a3e6; build and audit with the next bot round). An upload's item now carries
  its model type row (`CivitaiInfoItem.ModelTypeId`), and the eight sites that asked `FoxModelTypes` with the
  item's name ask the item (`KnownModelType`, `ResolveModelTypeAsync`, `LearnModelTypeAsync`). CLOSED as
  already fixed, read 12-18: embedding aliases are scoped by a model type row (`embedding_aliases.model_type_id`,
  `FoxEmbeddings` compares the row's type and base, no CivitAI string), and LoRA links carrying `BaseModel`
  names are resolved to rows (`FoxWebLoras` list filter). Was: CivitAI base model carried as a name; alias match on raw Base, "SDXL 1.0" links (F.47).
- 6.12 (the broad catch: WRITTEN 12-18, bot 980f95b3, a typed FoxJobNotChargeableException. CLOSED as not
  defects, checked 12-18: the boot sweep's clocks are one clock, FoxClock, and `date_added` is datetime(3);
  the uca1400 collation is on `embedding_stats` alone, which has no text column, on MariaDB 12.3 both
  sides; type names match ignoring case as the table's own collation does.) The broad catch at `FoxGenerate.cs:1723`; the boot sweep's two clocks; the collation in two SQL
  files; type names matched ignoring case (F.48).
- 6.11 / 6.13 / 6.8 AUDITED 12-18 (Sonnet on the bot round: no HIGH; 1 MEDIUM, 2 LOW, 2 NIT; FIXED in
  bot 9826dfac, built, test bot restarted). A job with no family stored is the server's default family on
  the page as on the server (`Options.DefaultFamily`, from `StoredFamily`); the family's fields are set
  again once the options arrive; no space after `[`; the details log names a resend only where there was
  one. 6.8's resend path was NOT reached by Arden's first test (the test bot still addresses its old
  messages); second test asked 12-18 14:35: long details under a deleted picture.
- 6.8 TEST 12-18 (Arden, three tries, test bot 9826dfac): NOT REACHED, and not reachable by use on the test
  bot. Proven by them: nothing of the ordinary paths changed (Change / Back on an old message; `/tags` on
  the first picture still finds it; details of about 6,000 characters are edited into the pressed message
  as a rich message, picture deleted or not). The resend runs only when Telegram answers MESSAGE_ID_INVALID
  for the pressed message, which the test bot's message box never does (it does on prod many times an hour:
  the prod log's `Messages_EditMessage ... MESSAGE_ID_INVALID` lines). OPEN: its first real run is on prod
  after the owner's update; to read then: `queue_resends` rows, the "its result was sent again" log lines,
  one upload a job and not one a press. (Owner question list: whether to give the test bot a way to refuse
  a message id on purpose.)
- 6.13 WRITTEN 12-18 (bot 7fcf7105, built, test bot restarted; audited, see above). No family is written in
  the page any more: each family's starting values, each kind's values on it, the settings only it has, its
  preview guidance and its seconds a picture are `FoxLoraTraining.FamilyProfile`, sent in
  `LoraTraining:Options`; the page shows what is sent (`familyInfo`, `startingValues`, fields shown by the
  family's `Fields`), a new job starts on the first family listed. TEST owed: the page on the test bot (an
  SDXL and an Anima job: the same starting values as before, the family's fields shown). Was: the LoRA
  trainer page's hard-coded families (A.3).
- 6.14 A sync PR to MakeFox-Group/makefoxbot when a batch of bot work is finished (A.6; outward-facing: on
  the owner's word each time).

### Tier 7: unused code and housekeeping
- 7.1 WRITTEN 12-18 (7f93683e; audited clean; the engine build is held until P3's 13:03 closing reading): remove `UseTotals`, LTX `stream_depth` and `stream_path_`, the rules check's dead `valid` field (E.34-36).
- 7.2 WRITTEN 12-18 (the design text naming `evalbench.cpp`: 0e8d334c; the three tools' `Tensor::norm` calls are `at::linalg_vector_norm` as the engine's are: to compile with the tools round; prove.py's two messages read 12-18 and say what the code does, `folded_groups(5)` and "parts under 5 sizes are not judged": closed). Was: design text naming files that do not exist; prove.py wording; tools calling `Tensor::norm` (E.39).
- 7.3 DONE 12-18: my prod monitor no longer reports user-limit notices or admin queue-search timeouts (E.40).
- 7.4 DONE 12-18 (7f93683e): `ithp` deleted; `__pycache__` ignored (E.37).
- 7.5 DONE 12-18: `~/claude-fable`'s old plan files. Removed: design-per-job-lock (built: `FoxQueue.LockJobAsync`),
  design-lora-tag-blacklist (built; prod has its table), plan-six-items (dead; leftovers in 7.7),
  decisions-2026-12-09 (moved to 7.8), two empty files. Kept: plan-video-models (the next major task),
  moss-prompt-assist-research (research, not a plan).
- 7.6 `docs` in both repositories: skim every file, propose to the owner what goes and what stays, then
  remove what is no longer directly relevant.

- 7.7 READ 12-18: (b) CLOSED, already so: a ring that cannot be made is classed as capacity and re-routed
  (`events.hpp` classify_error names both `block_prefetcher.cpp` messages; a ring entry the arena will not
  hand out stays a fault, as a guard or an abandoned arena is). (c) CLOSED, already so: the terminal outbox
  keeps a record only for a session whose hello declares it (`http_server.cpp`, the 11-23 carbohydrate
  finding). (a) stays OPEN and is done with Tier 3.3 (one hand-back, bot and engine). (d) is the owner's
  (question list).
- 7.7 (original text) Left over from the 11-23 six-item plan (its file removed 12-18; the scheduler redesign items 4b, 4c,
  4d stay PARKED in memory `todo-scheduler-redesign`). Each checked against today's code, then fixed or
  closed: (a) the bot accepting a "handed back / unplaceable" from a burrow and placing the job elsewhere
  at once, and the engine handing back a stage it cannot place within seconds (`scheduler.cpp`
  at_rest_refusal; with Tier 3.3, the same hand-back); (b) a streaming ring that cannot be made
  (`block_prefetcher.cpp`, `cuda_arena.cpp` ensure_ring) is a retryable refusal, not a hard failure;
  (c) the terminal outbox kept only for sessions whose hello declares it; (d) carbohydrate's log rotation
  (`/etc/logrotate.d/netconsole`, `~/bot/logs/output.txt`): a system administration matter, told to the
  owner, not done by me.
- 7.8 Decisions I made without the owner in the Prompt Assist queue build (12-09; its file removed 12-18).
  Never shown. Each is checked against today's code, then put to the owner:
  1. **No LLM slot is held back for the chatbot.** Rewrites and chat share a card's slots first
     come, first served. Why: the owner's rulings are "count the slots" and "reaching the max
     never refuses work, it waits"; a reserve for chat was never asked for, and prod's card has
     32 slots. Risk: a burst of rewrites can fill the card and a chat message gets "no burrow can
     take this now" until one finishes. Reverse: have Phase A leave N slots free per card.
  2. **A picture's encoding wait (at most 15 s) is spent holding the LLM slot.** Why: the slot
     is taken at hand-out so it cannot be lost; the encoding is asked for when the job is made,
     so the wait is rare. Reverse: encode before the hand-out.
  3. **Prompt Assist's instruction file is not frozen in the row.** A retry after the file was
     edited sends the edited text. (Told to the owner 12-09; no answer yet.)
  4. **Video stays paid for premium members.** The audit found three "generation is free" tests
     (admin or premium group) I had listed as copies of the premium test; they stay as they
     are, as one function of their own. Only the Prompt Assist fee becomes free for members.
  5. **A content warning in a slow-mode group** is posted as a pending notice; its 10 minutes
     count from when the notice is actually posted. A notice still waiting at a bot restart is
     lost; the hold then times out and is refunded without the user having seen the card.
  6. **Chain fall-through kept**: when a model gives nothing usable the job goes to the chain's
     next model (as today); cancelled only when none is left. On prod (one model) that is at once.
  7. **A warned request keeps its Prompt Assist and its fee** (today a WARN switched Prompt
     Assist off for that request). Follows the owner's "WARN is charged; Continue then rewrites".
  8. **At low balance the charge question comes before the content warning.** The user confirms
     the 2 tokens, and only then sees that the request is flagged (then Continue / Cancel, with a
     refund on Cancel or timeout). Follows the owner's two rulings together. Reverse: show the
     warning first, then the question.
  9. **"Typing…" is not shown during a rewrite** beside a status message (owner rule 11-30);
     only for a job with no status message. The design had said "typing"; the owner's rule won.
  10. **The give-up text when no LLM is available for 10 minutes** is the bot's existing fatal
      wording ("Encountered a fatal error. Task Cancelled. Error: No available worker has the
      Prompt Assist model."), as for a GPU job nothing can take. Softer wording is a string change.
  11. **A request whose size cannot be counted by the card is sent anyway** and the card decides
      (the alternative was to wait for ever on an estimate).

- 7.8 OPEN (found 12-18 at the build): **check targets that no longer compile.** The check tools are outside
  the ordinary build (EXCLUDE_FROM_ALL), so they rot unseen: `video_encoder_check` had not linked since
  f291c75a (12-07; fixed 12-18, the native residency source is the core library's, 68a7783f);
  `job_lifetime_check` does not compile (`tests/job_lifetime_test.cpp`: `JobResult` has a field more, and
  `assign_stage` / `jobs_on_execution_lane` take a `Lane`, not a number). To do: build EVERY such target
  once (`ninja -k 0` over the list CMake gives), repair each against today's types or remove the ones whose
  subject is gone, and add a target `checks` that builds them all, built with every engine build so the next
  rot is a build error.

### Tier 8: the unverified section, SETTLED 12-18 (each checked; what is left is an action here or above)
Closed, nothing to do:
- The 12-16 04:09-04:22 "restarts" of maltose, carbohydrate and the LLM VM were whole-machine reboots
  (maltose: clean shutdown 04:18, boot 04:21; carbohydrate boot 04:08:57; the LLM VM follows maltose; new
  kernels). A system administration matter, not a burrow fault.
- FILE_WRITE_FAILED (11 sends on prod today): Telegram's HTTP 500 on SendMedia; the bot resends the stored
  picture 5 s later without regenerating it and the job finishes ("previously generated but not sent.
  Resending."). Handled. (It is logged at ERROR with a stack: lowered to a warning in 6.12.)
- MEDIA_CAPTION_TOO_LONG (4 on prod today): caught, and the details are sent as a new message
  (`FoxCallbacks.cs:740`). Handled.
- "indigoFurryMixXL_noobaiEPS11": no such model (prod has _cknEPS11 and _naiEPS10 enabled, _noobaiEPS and
  _naiEPS3 disabled): a name the chatbot made up. The refusal text it got ("no workers available") is
  wrong for an unknown model: fixed with Tier 3.2 (unknown is unknown everywhere).
- The `?arch=` filter on stale entries: the listing has no arch filter any more (`http_server.cpp:6455-6512`);
  nothing in the bot or docs uses one. Stale.
- The maltose "stuck job" (12-15 06:21), the unknown shutdown signal on the test bot (12-15 06:09), the
  earlier 5090 outages against forced moves, and reports built on time-of-day searches of the multi-run log:
  the evidence is gone or cannot be separated from later runs (maltose's log is one 39.9 GB multi-run file).
  Closed as unrecoverable; see 8.4 for the log itself.
- Eden's deadlock retry and PID-file fixes: both in the bot (`FoxCivitaiRequest.cs:205`, `FoxMain.cs:716`).
New or folded actions:
- 8.1 `bake-prep stage sdxl_load failed: stage cancelled` is logged at ERROR on maltose (259 lines): a
  cancelled stage is not an error. Find what cancels it and log it for what it is (with Tier 1.3).
- 8.2 Claims proven by a targeted check each (with Tier 2.1): streamed-DiT masters per depth share one
  host storage (the component payload hash differs per depth, `moss_pipeline.cpp:1568`: measure host RAM
  with one master used at two depths on glucose's two cards); LoRA work under Meta replay (prod traffic
  with LoRAs on glucose shows 0 discards since 06:50: to be recorded with the P3 reading);
  dpmpp_sde / dpmpp_2m_sde step loops (not in the settle sets: add both samplers to one targeted run);
  the cuSOLVER and amax/cumsum/cholesky scratch assumptions; MOSS host tensors entering traces at plain
  sizes; the size scan's "never traced" files (design line 110); the tagger's R3 value traces.
- 8.3 ref2va picture quality was claimed without looking: one ref2va sample made on glucose and shown to
  the owner (with Tier 4.2).
- 8.4 The engine's log is never rotated: maltose's is 39.9 GB in one file, and reading it is itself a load
  on a prod machine. Rotation by size with a kept history, in the engine's logger (research: spdlog's
  rotating sink, what the log readers and the testset's log window expect).
- 8.5 The 12-14 model-types audit's LOW and NIT items still in today's code (each re-read, then fixed):
  the compatibility paths with no removal trigger (`FoxBurrowWords.cs:258` IsRetired, `FoxModelTypes`
  OldEngineClassifies: every burrow now runs an engine past them, to confirm, then delete); the bot's own
  adapter-suffix list beside the engine's (`FoxLoraUploadValidation.cs:83`); `Supported` reported from a
  static RunsHere flag, not "some burrow advertises it" (`FoxWebModelTypes.cs:44`; with Tier 3.2);
  "Labelled Unknown" cannot be set; an upload retry re-hashes the whole file; the prod bot lists LoRAs of
  architectures nothing runs (glucose advertises `wan` and `zimage` LoRAs); `UnknownWords` undocumented.
  The library re-read cost and the stale tail's batch: answered inside Tier 3.1's design.

### Findings of the owed audits (run 12-18; Tier 4.1 is DONE as audits, their fixes are actions)
Engine, encode overlap (488839a9), with Tier 1.1:
- A1 HIGH: the encode's NVENC session, surfaces and scratch are not reserved between "weights done" and the
  encode's own claim (`gpu.cpp:1383`, `video_encoder.cpp:1767-1807`, `work_queue.cpp:757-767`); the decoded
  clip is counted only as a retained input. A refused encode drops its kept lane, waits with its clip
  pinned, and nothing caps how many jobs can be in that state on a card. Fix outline (auditor): at the
  mark, plan the encode for the card holding the clip and take an execution claim for its workspace and
  external bytes, handed to the encode's own claim and released on terminal, requeue or migration; where the
  claim cannot be made, the job keeps its lane and slot.
- A2 MEDIUM: two encodes of one size on one card are both planned against the same idle session
  (`video_encoder.cpp:1617`, `:1799`); the second opens a session outside any claim.
- A3 MEDIUM: training admission and the other `weights_done` exemptions ignore a pending encode's clip
  (`gpu.cpp:2410-2413`, `:1208`, `:1254`, `:1265`, `:1280`, `:2504`): an encode can starve behind a long
  training segment.
- A4 LOW: a reservation inserted just after the mark keeps `takes_lane` (`gpu.cpp:1774`, `:1337`): the flag
  is re-read under the claim lock.
- A5 LOW: `weights_done` is never cleared; safe today (a weighted stage cannot be requeued after the mark:
  `work_queue.cpp:784`), enforced by nothing: a check at the claim (replaces 6.4).
- A6 LOW: a deferred plan check that finds a mismatch corrects the book only for later stages
  (`scheduler_driver.cpp:1771-1800`). A7 NIT: `declare_after(vector)` with an aliased argument.
Bot, LoRA handling (c44ee15c, 0ad1e368, 2da59648, bcecf365):
- (B1, B3, B4 WRITTEN 12-18, bot 6efd6840 and 5cecf021, built on the test bot, audit running; B5 not a
  defect: the file's checks are each a bare block.)
- B1 MEDIUM: a LoRA tag in the user's or a style's NEGATIVE prompt is lost when Prompt Assist rewrites the
  negative (`FoxGenerate.cs:418-423`, `PromptAssist/Image.cs:143`): the bot strips a LoRA. The negative
  goes through the same merge as the positive.
- B2 LOW: a style's LoRA tag the model leaves out is not put back (`Image.cs:392-425`): OWNER QUESTION
  (11-27 ruling "nothing of a style is added by code" against "never strip a LoRA").
- B3 LOW: a saved step count above the user's limit is refused on edits and distilled MOSS, which run a
  fixed count anyway (`FoxGenerate.cs:2148-2160`). B4 LOW: the API reports 20 default steps for full MOSS,
  which runs at least 30 (`FoxModel.cs:116`). B5 NIT: a leftover bare block.
Bot, embedding removal (2762d583), with Tier 5.4:
- C1 MEDIUM: a removed word with a bare weight leaves the weight on its neighbour
  (`a, easynegative:1.2, b` becomes `a:1.2, b`; `FoxEmbeddings.cs:588`).
- C2 MEDIUM: on a family with no embeddings, an embedding's name is removed only if an alias removal row
  exists for that word (`:297-309`): removal becomes a rule of the family, not of hand-kept rows.
- C3 MEDIUM: an `<emb:X>` tag that resolves to nothing usable is left as the literal text `emb:X`
  (`:440-461`, `:728-790`).
- C4 LOW: a trailing `.` or `-` hides the word (`:326`, `:488`); nested or unclosed groups leave `()` or
  `(:1.2` (`:576-590`); video resolves removal against the running checkpoint, placement against the
  setting's name (`FoxBurrowWorker.cs:6240`, `:6931`); variant-scoped aliases miss a checkpoint left on the
  general SDXL row (`:260`, `:311`). NIT: a trailing separator.
- Confirmed sound: the default negative goes through the removal on every job path (one place,
  `FoxBurrowWorker.cs:506-533`), and the stored prompt is untouched.

### Tier 9: low and long-term
- 9.1 The unified loader (A.1), designed with Tier 3's file identity.
- 9.2 Typed values in place of string matching: error classes, job kinds, and every like case (D.25, D.26).

### Parked by the owner (no work until the owner raises it)
- Eden's "#7" (his `/tags` change and chatbot held-job handling).
- 8-step MOSS.
- The video models plan (`~/claude-fable/plan-video-models-2026-12-14.md`, list A.4): the next major task,
  on the owner's word.
- Admin queue search by text (a known limitation; no text indexes).

### Known pending issues (owner 12-18: left as known, NOT addressed in this to-do list)
- The database strains during the nightly backups, and the bot does not ride out short SQL outages or
  delays gracefully (was item 5.7).

### Design agents (owner 12-18: up to three at a time, Opus 5.5 at medium effort, one research item each;
### each writes ONE design file and does no work; when an agent finishes, its design is rolled into THIS
### file and its own file is deleted)
- 1.1 (with audit findings A1-A5): DESIGNED 12-18, rolled in below ("DESIGN 1.1: encode memory reserved before the next job is admitted (with audit findings A1-A5)").
- 1.2 ENGINE AUDITED 12-18 (Sonnet): no compile error found, stage.hpp's restore confirmed exact, T1/T2's
  expectations traced by hand. All findings FIXED in the commit "Wait-clock audit": HIGH, Stage::set_state
  tells the clock after its CAS, so two threads' calls can arrive in the other order, and the clock threw
  and lost a count (a job stuck "served", never forced): the clock no longer refuses anything, its counts
  are plain sums and a count at or below zero reads as zero (T1 (i) now tests the two orders); MEDIUM, the
  retry cache was cleared after the stage frame's guards unwound (cleared in the frame again, by the one
  `drop_retry_cache`); MEDIUM, the prep lane took any cancel signal as "withdrawn" and left a live stage
  Running (only a withdrawn stage now; another is failed as before); LOW: a cohort had no urgency in the
  pass order or the [starving] line (its job is the one it names, as placement takes it); `queued_ms_ago`
  unclamped (a year at most); the freeze now inside the job's terminal section; the classifier reads the
  failure's first line, not a backtrace; NITs (comments, include order, `served_ms` and `attempt_epoch`
  on the failed and cancelled job_events). DECIDED, recorded here: the REST submits read the budget and
  the earlier wait as a claim does (one reader; REST is the same LAN-bound door, and tests set a budget by
  it). The composite-rollback finding (a composite's set_state throwing) cannot occur now: nothing in
  set_state throws.
- Bot fixes RE-AUDITED 12-18 (d6efd228, 54522b4c, 0662ff85): no HIGH; all FIXED in the bot's next commit
  ("The job's served time is the burrow's own figure"): MEDIUM, a late result frame of a burrow that lost
  the job, naming no attempt, was credited to the new attempt (only the burrow that has the job is heard
  now); LOW, the served time was worked out from the bot's receive clock, which grows while a terminal is
  shown again (the engine now says `served_ms` on every terminal delivery and progress frame, and the bot
  keeps the largest figure said: no bot clock); `a, emb,\nb` joined two lines; `a emb, b` gave `a b`;
  `a BREAK emb BREAK` left a BREAK; the menu's name choice rested on attribute order and case. The removal
  loop run by itself: 81 cases, 0 differ. NOT changed, recorded: full-width `：（）` are not weights or
  groups to a burrow either, so they are left as written.
- 1.2 audit fixes RE-AUDITED 12-18 (3702f5b8, 85b1dc9b): no compile error found, no HIGH or MEDIUM. Six LOW,
  all FIXED in "Wait-clock re-audit": a dead card or sticky fault named below a wrapper's first line was
  taken as a plain cancel (those two are read from the whole text again); the priority-hold loop did not
  use the cohort's owner the pass order uses (one `stage_owner`); progress frames carried `waited_ms`
  without `served_ms` (both now, through frame_for's own arguments); a prep's cancel signal arriving
  between the job's end and its stages' marking was logged as a failure (a cancel signal whose job has
  ended is the withdrawal); tests added for the year clamp, the freeze, and a rollback told before its
  claim beside a running stage; `clear_input_cache` is noexcept (it runs inside a catch). KEPT, the
  design's own: while two transitions are in flight in the other order the job can read as waiting for
  the microseconds between the two calls; the sums are exact once both have arrived.
- 1.1 AUDITED 12-18 (Sonnet): no compile error, no hold destroyed under the claim lock, no earmark leak
  found. All findings FIXED in the commit "Encode-hold audit": F1 the encoder check never configured the
  pool nor sealed the budget (it does both now, and waits only for a busy session); F2 a job's end let a
  hold go under WorkQueue::mu_ (set aside now, let go by the scheduler's next pass, asked for at once); F3
  the pool's shutdown left earmarks naming deleted sessions (cleared); F4 a card whose every session was
  lost to an encoder fault refused every encode for ever, silently (NvencSessionsLost now fails the encode
  that asks, as the old "no free session" did); F5 two completions at the mark at once (one at a time:
  Job::begin_encode_mark); F6 a second hold for an encode already claimed inline (refused); F7 a replaced
  session lost its closing mark (kept; the closer is woken when an earmark is released); F8 the unused
  `closed_cv` and three stale comments (removed, the header's usage text rewritten); F9 "not taken" release
  lines every pass (said only of a hold taken whole); F10 the sweep's false "defect" for a job just ended
  (ended videos still listed count as live); F11 the ordinary claim's retire path left unestablished rows
  (it rolls back as every refusal); F12 the mark without cards (marks and publishes as before); NITs
  (unused figures for an encode, the zero-member throw, unused earmark fields, comments).
- 1.2, 1.3, 8.1 (DESIGN 1.2): ENGINE WRITTEN 12-18, steps 1-6, not yet built; audit running. Commits: 488a252b
  (the clock), cd3a12f0 (wired in), 4d407f40 (the scheduler reads it; D3, D9, D11; restores stage.hpp, of
  which cd3a12f0 removed 140 lines by a mistaken edit of mine), eaf8d4ba (waited_ms / served_ms on every
  terminal delivery; `queue_ms`/`exec_ms` renamed on job_event and in the testset), 65ada070 (1.3 and 8.1:
  `stage_failure`, the ladder's withdrawn checks, the prep lane), e3ba6421 (D8, D15: one urgency model),
  38e90348 (`tests/wait_clock_check`, T1 and T2). Departures from the design text: the runner's inner
  cancel handler is removed and one `drop_retry_cache` serves every cancel path (no second copy); the
  force predicate is `waited >= budget` itself (the pressure formula gave the same answer but for float
  rounding at the boundary). STILL OWED: step 7 (bot), steps 8-9 (tests T3-T8, marks).
- 1.1: WRITTEN 12-18, steps 1-11, not yet built or audited (6283d255, 748631e6, 0fbd1bc9, 9e45a8ec, 6938231f,
  c92bd84b, 0daaee1c, 76d5b1b5, 9be98040 and the commit that follows them: the encoder check, the comments).
  Departures from the design text, each deliberate: `job_attempt_key` is in gpu.hpp (job.hpp includes gpu.hpp);
  `reserve_encode` takes the job as a shared pointer (stage_allowed_on wants one); `encode_hold_plan` returns
  a shared plan and the execution (gpu.hpp does not see StageResourcePlan whole); `release_job_reservation` and
  `mark_job_reservation_terminal` are one function (`end_job_reservation_`); a hold in a row for another stage
  of the same job is released as a defect ("superseded") in place of blocking the card's one session; every
  encode is ranked first in the pass, held at the mark or not. 6.4 is replaced by the weighted-stage check in
  `try_claim_stage`. Owed: the audit, one build, glucose restart, tests T1-T7 of DESIGN 1.1.
- 1.2 (with 1.3 and 8.1): DESIGNED 12-18, rolled in below ("DESIGN 1.2 with 1.3 and 8.1: force budget per job, a withdrawn job charges nothing, the sdxl_load cancel line").
- 2.3 (with 2.5's stored-variant defect): DESIGNED 12-18, rolled in below ("DESIGN 2.3 with 2.5's stored-variant defect: every plan kept on disk, the store's own defects").
  - **2.3 AUDITED 12-18** (Sonnet: 3 MEDIUM, 6 LOW, NITs; all FIXED in engine c6d54cc6, re-audit running).
    The build id is now the executable plus its DT_NEEDED closure (what was mapped at the moment of asking
    differed from start to start, so a build would not have found its own templates); `.fpcache.<pid>.<n>.tmp`
    is no model file and is swept; a pass a readable count rules out is not refused for an unreadable one
    (`Runs` No / Yes / Unreadable); atom nodes fail into the same list; division class 4 "not evaluated";
    a shared body is deleted only when the file itself does not read; the tally survives a failed startup
    sweep; one UTF-8 trim; key records range-checked; a body hashed once. Kept, with the reason written at
    the site: `load` waits for a sweep under its entry (shorter than the trace a miss costs).
  - **Fix-audit round 3, 12-18** (Sonnet on a43b94e3: 2 HIGH in the new test, 1 MEDIUM, 2 LOW; FIXED in
    debd9e36, itself audited: nothing above LOW). A division that itself cannot be evaluated is classed "not
    evaluated" (`tainted[d]`; before, a non-positive divisor shared class 0 with a real "not a multiple");
    a cell replaced by its tensor's new layout drops its tensor reference; the tally is counted again after
    any failed sweep; the test's floor is 2 passes. Answered LOWs: a cell replaced though its numbers were
    unchanged loses only the extra comparison with LibTorch, not its guards; a store whose directory cannot
    be listed warns at every save, which is the fault being said.
  - **BUILD 12-18 14:20-:** first run failed on `work_queue.cpp` (an unread snapshot) and `gpu.cpp` (the
    reservation's encode hold with no default); second on `video_encoder.cpp` (the closer's wake private to
    the earmark's release) and `safetensors_writer.cpp` (a name pointer added to a string). Fixed in debd9e36
    and 1fc0ac0c; third run failed the S1 size check on Gemma's argument check (92c11940: read inside
    TORCH_CHECK, said again plain); fourth run PASSED 14:32, glucose restarted on it 14:33 (build id
    15be21de12400235, 42 files, 0 without a build id; the old build's templates removed, 88 kept anew).
  - **Audit of the build fixes (Sonnet, 12-18): no HIGH; 1 MEDIUM, 2 LOW, 3 NIT; FIXED 68a7783f** (the native
    residency source in the core library, where every check reaches it; Gemma's failure says the sizes it got
    and its comment the true reason, the classifier reads text and not the type; the rules check's draw loop
    and its "skipped" wording). Rebuilt, glucose restarted on it 15:2x.
  - **plan_rules_check on the new build: PASSED 12-18** (218 cases, 5205 comparisons, 0 failures). Three test
    faults of mine found on the way, none the engine's: 7.1 had removed the `valid` field though the reflect
    pad case sets it (restored); the step and row symbols were declared from 1 (a symbol's floor is 2, S3);
    the nested case's short chunk left an inner piece of 1 row, its own guard (now 2 rows). E20 T1 and T2
    (chunk loops, six shapes, traced at their least and at 6 passes, exact at every count from each floor to
    8, whole chunks and short), 2.2c T1 (layout facts, dropped base), the "unevaluated" class: all in it.
  - **wait_clock_check: PASSED 12-18** (1.2 T1 and T2).
  - **TESTS ON GLUCOSE 12-18 14:46-14:59 (build f16cfbb2a42008aa = 68a7783f; ordinary prod traffic beside
    them; 0 `[error]` lines, 0 "template discarded" in the whole window):**
    - **E20 T4 PASSED** (`round42_h3classes.ini`, 6 of 6 jobs ok): the h3_dit_sample key holds 2 variants
      (8 or more on 1ef234eb). Lines: 576x576 trace "no variant yet"; 544x544 trace; 480x608 trace "loop
      sage3_heads_owned runs 4 passes; its bodies serve 2" (the second variant, as T4 allows for (b));
      then every job `template+verify` on "R3: a division entry" or "R3: a loop count class"; 0 discards.
    - **E20 T5 PASSED** (`round42_ltxpads.ini`, 3 of 3 ok): no refusal names to_blocked or
      ltx_feed_forward_tokens. SEEN, to read in 2.6: 768x640x121 was refused by the 536x536 variant with
      "operator nvfp4_linear makes 0 workspaces at this geometry, 1 at the trace" (a second variant, not a
      discard; whether the workspace count should be a class of one variant is the question).
    - **2.2c T2 PASSED** (`round42_rrdb_t0.ini` 2 of 2, `round42_rrdb_t2.ini` 3 of 3: 1024x1536, 1280x1632,
      1808x1152): first size of a dtype traces, every later one `template+verify variant=1/1`; rrdb
      `discards {}`. **2.2c T3 PASSED by the LTX jobs:** ltx_vae_decode 58 "no variant yet", 16 "no variant
      applies: guard N does not hold" (a guard, never a discard), 0 "R1: layout facts".
    - **1.1 T2 PASSED, T5 seen:** 17 `[encode-hold]` take / commit / release triples (11 session=open, 6
      reuse), every release `claim-ended`; 2 `action=refused` ("all 1 NVENC session(s) of cuda:1 are
      leased, earmarked or being closed (it keeps its lane and slot until its encode is done)"), the job's
      encode then placed and the job finished ok. T1 (video_encoder_check), T3 (three H3 overlapping), T4
      (cancel in the window): OWED.
    - **1.1 T3 PASSED by prod traffic, 14:33-15:27** (three videos at once cannot be sent by one tester: the
      bot allows a user one video at a time; Arden's try 15:26 had its second and third refused by that
      rule, its two pictures finished while the first video rendered). Read from the log instead: 43 holds
      taken, 43 released (`claim-ended`), none left open; held for 218 ms at the median, 687 ms at most; in
      10 of them another job's stage was placed on the same card inside the hold (ltx_dit_sample,
      h3_text_encode, h3_image_encode, moss_text_encode, sdxl_text_encode); 0 "NVENC has no free session";
      11 `[starving]` lines, none an encode (each a new video's first stages behind the running video's
      whole-job reservation on the 5090, as before this build).
    - **1.2 seen:** `[urgency] job=... spent its budget: waited 12964 ms of 12000 ms`, once a job, then
      `[force]` lines for its later stages with the job's waited time (16864 ms), not a stage's; `[rtt]`
      prints waited and served apart. Embeds say "of 1 ms": the bot sends 1 for them by design
      (FoxBurrowWorker.cs:6870). T3 (pinned), T4 (idle, alone), T5-T7: OWED.
    - **2.3 T3 (part), T8 PASSED:** the store's `k/` holds 474 files and `v/` 567, GET /plan says keys 474,
      variants 567; no `[plan-store]` warning; the build id line says "42 files, 0 without a build id"; each
      rebuild made a new directory and removed the last.
    - **2.3 DEFECT FOUND 15:53, FIXED (not built):** `[plan] family=bgremove op=birefnet ...: template
      discarded ...: no template: alternative 0 (birefnet-fp16) holds library operators planned without an
      operator use`, once a start (the job is served by its exact trace). Cause: 2.3 made every
      shared-model key a template (so its plan is stored), and birefnet's builder was still the exact form:
      it traced into a local plan and returned `plan::drafts_of` of a moved copy, a draft that names no
      traced plan, so none of the operator uses recorded in the trace belonged to it. Now as its siblings
      (gemma4_vision, qwen3_text, tagger): the plan lives in `traced` and its own draft is returned. T3's
      "birefnet appears as a templated key (keys 1, variants 1)" was the check that would have said so; it
      had not been read. To test after the next build: one background removal, the key answered `template`
      after a restart.
      AUDITED (Sonnet on 7a466f5a): no HIGH or MEDIUM; LOW, the module's construction and weight restore
      ran with the trace recording (the siblings pause it): FIXED, paused as theirs; LOW, BiRefNet's
      sources (`birefnet*.cpp`) are not under the S1 size check and read sizes plainly: safe while both
      sides are key counts, said in a comment at the shape; putting them under S1 is with 7.8's sweep.
      **BUILT AND TESTED 12-18 16:34 (glucose on e9408eff): PASSED.** `round42_bgremove` (1 job) after
      each of two restarts: first `outcome=trace ... reason="no variant yet"` with no discard, then after
      the restart `outcome=template ms=203.803 eval_ms=1.590 variant=1/1` (answered from the store, no
      trace). The 204 ms beside a 1.6 ms evaluation is the operators' preparation after a start: for 2.6
      to read. On the way: the utilities set's background removal sent `height`/`width`, which the
      request refuses (fixed, d5301003), and the runner classed a job cut off by the whole-run stop as an
      error (the websocket library's assertion in a cancelled receive; now `interrupted`).
    - **2.3 T4 PASSED 15:00** (restart on the same binary; build id and directory the same, nothing removed):
      `round42_rrdb_t0` and `round42_ltxpads` again, 5 of 5 ok. Of 80 plan lines after the restart: 39
      `template`, 15 `template+verify` (R3 coverage is the process's, not the store's: a stored variant is
      verified again at each new class, as designed), 26 `trace`, every one a key not seen before ("no
      variant yet") or a refusal with its rule. Read to the end: moss_hires_encode 1600x2112 traced again
      though it had run before the restart. NOT the store: the two runs are two keys (`input.0.contiguous`
      1 against a permuted layout, key_layout): RRDB's output reaches the encode contiguous or as a
      permuted view, by which alternative ran. Noted for 2.6 (whether the encode should take one layout).
    - **2.3 T5 PASSED for a key file, NOT REACHED for a body (15:12):** one byte flipped in a key file and one
      in another key's body, burrow stopped. Boot: `[plan-store] ...57c01299....key ignored (checksum):
      removed; its key is traced again when next asked`, then "removed 1 variant body no key names"; the 5
      jobs after it ok. The flipped body (`v/ec73eb79...`, of key `bb2d1b95...`, the 5080's permuted-input
      hires encode) is read only when its key is asked, and no job asked it: its file stands. TO READ: the
      body's warning when prod traffic asks that key (grep `[plan-store]` warnings). T6, T7 OWED.
    - **convrot_check PASSED 15:09** (glucose stopped: the tools need a card's memory, the daemon holds it).
    - **1.1 T1 NOT YET RUN: `video_encoder_check` is stale in two more ways** (it had not linked since
      12-07): its 256 MiB arena left the new execution claims no budget (now 1024, f6e8dca2), and it never
      made the staging rings the encode's frames cross ("pinned_staging: device has no boot-allocated
      staging buffers"; added). It also HANGS after a failure until killed (both runs ended by timeout,
      3.5 minutes of glucose down the second time): to find and fix before it is run again.
  - **Fix-audit round 2, 12-18** (Sonnet on 7ea78a70 / c6d54cc6: no compile error; 2 MEDIUM, 5 LOW, 1 NIT;
    all FIXED in a43b94e3, re-audit running beside the build). The dropped-base test now drops the base; a
    live base is compared with LibTorch's flags again; chains are cut when settled for good and freed link
    by link; a view rule's copy is told by its storage; `list_store` throws so the tally is kept; fields
    without atoms are refused before the replay; new test case "unevaluated" (division class 4, loop not
    reached). Answered: the `Runs` Unreadable-beside-Yes path cannot be reached through `evaluate` (a
    reached loop with an unreadable count refuses in the loops' pass first), so it has no test of its own.
  - **2.2c fix audit 12-18** (Sonnet on 420c0bc6: 1 HIGH compile error, 1 MEDIUM dead base, LOWs): FIXED in
    7ea78a70 (views share their base's layout cell; a fresh non-contiguous output is settled by proof).
    To read on the first run: whether `pool.prove` discharges the channels-last comparisons.
  - 2.3 / 2.5b WRITTEN 12-18 (engine 89c06207 shared helpers, c91fcff1 the store, plus the budget key and
    the tests in tools/plan_rules_check.cpp: check_round_trip, check_store_form). Steps 1-10 done. Differences
    from the design, each on purpose:
    (1) `[caches] plan_disk_cache_gib` is ON at 4 GiB when the key is absent (the design had absent = off, as
    its two siblings). The store is on with no cap today on every burrow; absent = off would have switched
    it off on sucrose and maltose at the next rollout, whose INIs I may not edit, and "every plan kept on
    disk" is the item. -1 still switches it off, and the startup line says which.
    (2) The build id counts ELF files only (the binary and its libraries). The design hashed every mapped
    regular file with no build id whole: a mapped model or locale file is no part of the build, and which
    data files are mapped at that moment is chance, so the id would have changed between starts.
    (3) A key file names its bodies by the 64-character hex digest, not 32 raw bytes (a few bytes a variant;
    the name is then the file's name as written).
    (4) The sweep gives each key file its share of the bodies it names and repeats until the store fits,
    through the shared reap_oldest_used.
    (5) A load holds gc.lock shared, so a sweep in this process cannot remove a key's bodies under a reader.
    OWED: the audit, the build, T1-T8 (T3/T6 need no INI edit on glucose: the default is on).
- 2.4: DONE 12-18 20:02 (built, tested, audited; see item 2.4). DESIGNED 12-18, rolled in below ("DESIGN 2.4: cold plan cost (alternatives in parallel, next stage planned ahead, coverage probes, plan queue classes)").
- 3.1-3.4: DESIGNED 12-18, rolled in below ("DESIGN 3.1-3.4: readiness (one ready path, one advertised list, no waits, one availability function, test/prod isolation)").
- 2.2 (with the 12-18 upscale discard): DESIGNED 12-18, rolled in below ("DESIGN 2.2: the template discards (a and b already fixed; c: layout facts rule S9, uniform RRDB tiling, R3 divisibility)").
- 5.5: DESIGNED 12-18, rolled in below ("DESIGN 5.5: late claim reply (cancel by attempt, engine fence, claim deadline, reconcile by attempt)").
- 5.6: DESIGNED 12-18, rolled in below ("DESIGN 5.6: NuGet and the .NET runtime (advisories, .NET 10, ImageSharp licence, unused references)").
- 8.4: DESIGNED 12-18, rolled in below ("DESIGN 8.4: engine log rotation (SegmentSink, stdout and stderr follow, kept history by size, one log reader)").
- 9.1: DESIGNED 12-18, rolled in below ("DESIGN 9.1: the unified loader (one Model<> materialise, LoadSpec and LoadRecipe, the six caches removed)").
- 9.2: DESIGNED 12-18, rolled in below ("DESIGN 9.2 (and 6.5b): typed values in place of strings (ErrorReason, one classify_failure, shared enums, StageOp table)").
- 2.2d (E20, the H3 ninth variant): DESIGNED 12-18, rolled in below ("DESIGN 2.2d (E20): the H3 ninth variant (pads made branch-free, loop outputs allocated before the loop, count classes)").
  - 2.2d AUDITED 12-18 (Sonnet, on 70342bd0 / 86ec7e02 / 440ad838: 1 HIGH, 2 MEDIUM, 3 LOW, 2 NIT; fixed
    in e7654060). HIGH: two plain `.size()` reads the S1 tripwire refuses (LTX VAE's window check, the int8
    pad rows) now compare formulas. MEDIUM: `created_by` and the limit's message carry every variant's
    refusal cause, the newest first, the same cause once; an evaluation reads only what the job runs (a
    node of an absent pass that cannot be evaluated, or an operator of one choosing another kernel, no
    longer refuses a count the loop serves). LOW: "not reached" is count class 11, its own; tests for a
    loop nested in a middle and for a growing body. `pad128` copying an aligned contiguous input it used to
    alias is KEPT, as the design's point: the alias was the branch on "is L a multiple of 128" that split
    plans, and the copy is one [B, H, L, D] tensor beside the delta_s chunk the head loop is sized by.
    The NVFP4 padded-scales check (T3's second half) is `check_scale_tiles` in tools/convrot_check.cpp.
  - 2.2d WRITTEN 12-18 (engine 70342bd0, 86ec7e02, 440ad838; design file amended: E20's CAUSE and FIX,
    §4 R3's classes, §5.2a's loops and the arms decision, §5.6's message). Steps 1-9 of the design done, with
    these differences, each recorded in the code: `bound_free` also raises a loop's floor for a free a middle
    pass makes of what is not a middle pass's (found while proving the lowered floor: without it a job with
    no middle pass would leave such an allocation live); a loop nested in a middle body carries
    `runs_when` and is not asked for its count on a job with no middle pass; the NVFP4 quantiser makes its
    block scales at whole tiles itself (`ScaleTiles`), so there is one swizzle and no padded copy;
    `pad128` is one allocation (a 0-row `at::pad` of a strided input would have copied twice);
    plan_rules_check's step-loop test now runs from each loop's floor (it started at 8 steps), and a new
    chunk-loop test covers T1 and T2. OWED before the build: the audit's findings (launched), T3's
    bit-equality check in a tool, the T4/T5 job files.
- Bot commit 3d4cb149 AUDITED 12-18: no LoRA is ever stripped, the loop ends on every input; one MEDIUM
  (`(emb: 1.2)` leaves `(1.2)`), six LOW (`(- emb)` -> `()`; `(emb,)` -> `()`; `emb :3` eats the `:3`
  emoticon; debris from `emb:style`, `emb : b`, `(emb -)`; the menu lists aliases separately where
  /commands groups them; `weighed` unset after a group removal), three NIT (full-width punctuation, BREAK,
  an empty description would fail the whole menu call). ALL FIXED 12-18 (bot d6efd228, 54522b4c, 0662ff85,
  "BREAK" commit): the removal loop was run by itself on 72 written cases (the audit's among them), 0
  differ; a word alone on its line now takes the line, and a BREAK left with nothing on one side goes
  too. The test bot builds (exit 0). Re-audit launched. (5.3 needed no design: owner 12-18.)
- Bot commit e99b66bf (the job's wait clock, bot side) AUDITED 12-18. FIXED in d6efd228: MEDIUM, the
  cancelled job_event did not record the attempt's wait (now every frame of the job's burrow that carries
  `waited_ms` is taken, in one place); LOW, a burrow lost mid-job counted its whole attempt as waiting
  (the engine's progress frames now carry `waited_ms`, engine 85b1dc9b, so only what followed the
  burrow's last word counts, and the line is logged at INFO with the burrow named); a job claimed anew
  while its attempt was unsettled lost that attempt (settled first now); the FORCED band's comments said
  "longest-starved" where the order is the queue slot (DateQueued), which is what is wanted: a job keeps
  its slot. OPEN, for the owner (question 30): UPSCALE and BGREMOVE claims now send the tier, the budget
  and the wait as every other kind does, so a free user's go as "free" where the engine took them as
  premium before.

### No work (decided)
- MOSS sampler menu (F.41); the Animate button on small pictures (F.43); repeat "Yes" on an old Animate
  price question; the output image check override (admins only); SDXL text encode's plans; the "5 s" figure;
  capped periodic checks (it was E19); novaFurryXL_V120's file (a false alarm); prod LoRA 40352 (removed
  12-18); backups (not ours).

## QUESTIONS FOR THE OWNER (all of them, to be asked at once when the designs are in)

Each is answered with a recommendation where there is one; none holds any work that does not depend on it.

1. Force budget (design 1.2): does time in the bot's own queue, before any burrow has the job, count toward
   the budget (120 s premium, 180 s free)? Recommended: yes.
2. Plan store (design 2.3): the value of `[caches] plan_disk_cache_gib` per burrow. Recommended: 4 on every
   burrow.
3. Plan store: maltose's plan store moved out of the hourly-snapshotted dataset (a sysadmin change, the
   owner's or the sysadmin agent's to make). Recommended: yes.
4. Bot LoRA finding B2: when Prompt Assist's rewrite leaves out a LoRA that a chosen style carries, is it put
   back?
5. The eleven Prompt Assist decisions of 12-09 never shown to the owner (item 7.8), each checked against the
   code first.
6. The plan build's behaviour-change list (item 0.2 / C.21): to be read by the owner, not a question unless
   one of them is unwanted.
7. Telegram command menu: the full list is restored on the test bot (bot 1a723056, 36 commands in a private
   chat, 34 in a group, the eight tap commands first). Keep it, or the short menu?
8. Encode reservation (design 1.1): no decision; one behaviour to know: when a card's single NVENC session is
   still busy with the previous video's encode, the next video does not overlap and keeps its card.
9. Readiness (design 3.1-3.4): the offline LoRA rescue (`LoraRescueGraceSec`, 900 s) conflicts with the
   "online burrows only" rule. Recommended: delete its offline half; requests naming library-only LoRAs are
   refused while the library burrow restarts.
10. Readiness: an accepted job whose only holder went offline. Recommended: keep the one-hour wait
    (owner 10-09) for that case only; a job whose item no burrow holds at all ends at once, refunded.
11. Readiness: a catalogued embedding no online burrow holds. Recommended: refuse with one new string,
    `Generate.EmbeddingMissing`, in all five languages (the alternative keeps it as a plain word, logged).
12. Readiness: files the test bot already put in shared LoRA directories. Recommended: moved into `ns/test/`
    from a list shown to the owner first; prod catalogue rows they created are the owner's to keep or remove.
13. Readiness: the unknown-model text. Recommended: `Generate.ModelUnavailable` for an unknown and an unready
    model; `Generate.ModelDisabled` stays for models an admin switched off.
14. Readiness findings to know: 174 of glucose's 2,925 LoRA files are not named by their hash (renamed
    offline by the design; maltose and sucrose to be checked); the test DB's `lora_servers` rows install into
    glucose's and maltose's live LoRA directories (the 12-18 leak's cause); withdrawing stale entries takes
    a library's LoRAs off the list while they are re-read (maltose has seen about 970 s at startup).
15. Cold plan cost (design 2.4): coverage probes. While a job is running, idle plan threads would verify the
    same plan key at the sizes this burrow has served before (no VRAM, nothing loaded, each an ordinary verified
    plan). Requirement 17 gives demand anticipation to the bot, but plans are internal to a build and not
    visible to it. Recommended: yes, on the burrow, gated on the measurement that probes do not slow running jobs.
16. Cold plan cost: SDXL base plan keys carry `hires_*` and (for txt2img) `denoising_strength`, which may not
    be read by the base pass and so split keys. Recommended: keep them (removing rests on an unproven claim);
    the design measures how much they split, and a separate base-pass request type would be the owner's call.
17. Late claim reply (design 5.5): no decision asked; two behaviour changes to know. A slow claim no longer
    takes a burrow down (the bot cancels that one attempt and sends the job elsewhere; the session stays up).
    A burrow still running a job the bot had given up on is asked to deliver it (when the job is still
    waiting) or told to stop it. It needs 3.4's session namespace, so it ships with or after the readiness build.
18. NuGet (design 5.6): apply for the free Six Labors Community licence key for assembly `makefoxsrv`?
    ImageSharp 3.2.1 fixes six advisories (three reachable from user uploads, one a heap out-of-bounds write
    in the TIFF decoder) but will not build in Release without a key; the key is free for non-profits.
    Recommended: yes. If not: stop decoding TIFF everywhere, which leaves one advisory open.
19. NuGet: move the bot to .NET 10 (LTS to 2028-11-14)? .NET 9 left support on 2026-11-10 and the runtime in
    use has at least 10 advisories that will not be fixed. It needs the dotnet-10 packages on glucose and on
    carbohydrate BEFORE the change reaches master, or prod's pull will not build. Recommended: yes.
20. NuGet: PDFsharp stays on 6.2.4, the last MIT release (6.5 is AGPL or paid). Recommended: stay.
21. NuGet: the deprecated PayPalCheckoutSdk is kept (replacing it rewrites the PayPal flows). Recommended:
    keep for now; its own item if PayPal announces an end date.
22. NuGet: the admin GUI moves to .NET 10 and Websocket.Client 5.5.1, which only the owner can build and
    check, on Windows. Recommended: after the bot's move.
23. Log rotation (design 8.4): the existing huge logs (maltose 39.9 GB, glucose 27.6 GB; sucrose and
    carbohydrate not measured). The new engine only renames an old log aside; it never deletes it. Recommended
    operator step, by the owner or on order: keep the last 14 days (`tail -c`), compress that, delete the rest.
24. Log rotation: kept history, `[server] log_keep_gib`, default 8 on every burrow (about 21 days on maltose,
    17-50 on glucose; 16 would give about 6 weeks on maltose). Recommended: 8.
25. Log rotation: the `StandardOutput=append:` lines are removed from the burrows' systemd units (the engine
    opens its own log). A change on prod machines. Recommended: yes, with the binary's staggered rollout.
26. Log rotation: no compression in the engine (glucose's ZFS already compresses this log about 12x);
    maltose's filesystem is to be read (`findmnt`, read-only) before question 24 is settled. Recommended: none.
27. Unified loader (design 9.1): H3's text encoder, video VAE and audio VAE are weighted 0.4, 0.5 and 0.35 for
    eviction on the card but 1.0 on the host today. Recommended: keep the three figures as named defaults in
    the code, applied on host and card alike (what the H3 card has always run with), overridable by
    `[type-*]`; switching to 1.0 would change H3's eviction order with no measurement behind it. (This bears
    on the owner's 12-18 ruling that eviction weights are code defaults.) The loader cannot start before
    readiness E1 and E3 are written.
28. Typed values (design 9.2): turn compiler warning CS8524 off in the bot's `.editorconfig` so that CS8509
    catches a forgotten enum value in a switch. Recommended: yes, one line (CS8524 is not a nullability
    warning, and the only way to satisfy it, a `_ =>` arm, hides exactly the forgotten value). If refused:
    `_ => throw` arms plus a test that runs every enum value through every mapping.
29. Typed values (design 9.2): when to build it. Recommended: after Tiers 1-8 and after designs 1.2 and
    3.1-3.4 are built (it rewrites the same functions); the bot's legacy text rules are deleted only after
    the next fleet rollout. Two small parts can go with any batch: the REST error-class words, and the
    bot's dead text rules.
(Further questions are added here as each remaining design comes in.)
30. Wait clock, bot side (design 1.2): an upscale's and a background removal's claim now carries the user's
    tier and budget like every other job's, so a free user's upscale is "free" to the burrow (it was
    always premium there, because the bot sent no tier). Recommended: keep it (one rule for every kind;
    both are a second or two of work and neither holds a card). Say if they are to stay premium for all.

## Glucose config overrides (owner 12-18: "If glucose has weird stuff in its config, like overrides for budgets and such, remove them")

- DONE in the file 12-18 (conf/foxburrow.ini is not in git; it is read at the engine's next start, which is
  the pending build's restart): `[scheduler] urgency_premium_budget_ms = 12000` and
  `urgency_free_budget_ms = 180000` removed. Effect: a job the bot sends without a budget (video and
  training claims today, and the testsets) takes the compiled 120 s premium / 300 s free on glucose as on
  every other burrow, instead of 12 s / 180 s. To prove after the restart: `/api/v1/config` or the boot log
  shows the compiled figures.
- DONE in the file 12-18 (owner: "Glucose should mostly match Sucrose for overprovisioning slots. The model
  behavior settings that match the defaults should be removed"): `[defaults] overprovision_resident = 0`
  removed (sucrose sets none, so both take the compiled 2; `overprovision_slots = 0` stays, sucrose and
  maltose have the same); removed because equal to the compiled default: `cache_interval`,
  `cache_branch_id`, `hires_cache_interval`, `job_stall_deadline_seconds`, `[moss] fbcache_taylor_order`,
  `[ltx] sage`, `[ltx] sched_stretch`, and `[training] segment_steps`, `segment_target_seconds`,
  `max_images`, `dataset_max_mib`, `cuda_graph`, `cuda_graph_shapes`. All read at glucose's next start.
- 6.15 WRITTEN 12-18 (engine, the commit after 9f4d187b's docs: "Eviction weights: the tuned defaults live
  in the code"; not built; audit running): eviction weights. Research: a bake and a LoRA master already
  took 0.10 by default through a second lookup in the dispatcher (so glucose's `[type-sdxl-loras] = 0.10`
  changed nothing); the standalone VAE's 2.00 was glucose's alone, with the reasoning in model_type.hpp and
  the example INI; no other burrow sets a type section. Now one function, `ModelCache::policy_for`: a
  section if present, else bake/LoRA = `sdxl_baked_evict_priority` (0.10), standalone VAE = 2.0, the rest
  1.0 (owner 12-18: "these sound like reasonable defaults that should be written into the code"); the
  dispatcher's duplicate lookup and its copy of the type map removed; glucose's two sections removed from
  its INI. To prove after the build: glucose's boot with no [type-*] section, and an eviction pass in the
  log that takes a bake before a clean checkpoint and leaves the VAE.
  Audit (12-18): one MEDIUM (an embedded VAE shares the type and took 2.0 on the host), two LOW, two NIT;
  all fixed in bf5882f1 and the commit after: the weight is asked of the model (`ModelBase::evict_priority()`,
  VaeModel answers 1.0 for an embedded VAE), the pool's lookup callback removed, a section without the key
  no longer resets a type, the figure a named constant. Second audit owed with the next batch.
- 6.5 WRITTEN 12-18 (engine, the commit after b52f6f01, not built): gemma3_encoder's argument check throws
  std::invalid_argument. 6.5b OPEN, the same defect everywhere (fix-all rule): 208 other TORCH_CHECK calls in
  src/ (cuda_allocator 29, nvfp4_native 24, meta_operator_plan 24, video_encoder 18, ltx_pipeline 14,
  qwen3_encoder 10, flux2_dit 10, ltx_text 9, ...), each to be read: one that checks a caller's argument or
  an invariant becomes a plain exception; one that reports the device or the library stays. Best done
  with the error classing rework (item D.26: classing by message text), so the class is carried by the
  exception's type, not chosen call by call.
- 6.2 CLOSED 12-18, no defect: `/loras/classify` runs on the dedicated synchronous HTTP pool
  (http_server.cpp:9245), as every plain HTTP request does; the io_context threads that carry the bot's
  websocket are not touched by it.
- 6.7 12-18 (engine a14f72cd, not built): `moss_distill_space()` WRITTEN (the versioned file cache, as the
  tokenizer); the CCCL directory WRITTEN (`FB_TORCH_CCCL` to CMake, the old path the default); "LTX
  step-cache settings have no INI" CLOSED, stale: `[ltx] fbcache*` is parsed and applied (config.cpp:1498,
  main.cpp:1191), only a comment said otherwise (fixed); the tagger cache's function static CLOSED as its
  own item: the four other caches are the same singleton, and all six go with the unified loader (9.1);
  `restart_wait()` is replaced by DESIGN 1.2's job clock. 6.4 is replaced by DESIGN 1.1 (A5).
- 6.6 OPEN: `LtxPipeline::release_free_vram` empties the allocator's stock cache; whether it still costs
  anything is a measurement (the stock cache's size and refill around an LTX job in glucose's log), to be
  read with the next LTX run.
- 6.1 OPEN: the bake's "already contains non-finite clean weights" warning (lora.cpp:1831) for tensors the
  family never reads: needs the list of tensors each family reads; with 3.1's header classification.
- 6.3 WRITTEN 12-18 (engine bf5882f1, not built): the Z-Image / Flux2 hires size goes through
  `hires_ratio_size(…, 16)` (nearest 16, as Anima and MOSS; it was floor-16), held inside the 8192 edge.
- `[training] pool_trace` / `pool_trace_mib` (the TEMPORARY 10-13 diagnostic) removed from glucose's INI 12-18.
- Glucose's `urgency_premium_budget_ms = 12000` / `urgency_free_budget_ms = 180000` RESTORED 12-18 (owner:
  "If those values for the budgets were in the prod burrows, they should remain in glucose"; sucrose has
  both). The earlier "DONE: removed" entry above is undone.
- Still in glucose's file and differing from the defaults (machine facts or recorded decisions):
  `overprovision_slots = 0`, `video_mode_dwell_ms = 1500`, `video_oom_reclaim_ms = 2000`,
  `fb_arena_reserve_mib = 256`, `[moss] fbcache` (on, threshold 0.035, warmup 6, max skips 1), `[ltx] eta`
  and `sched_*`, `[anima] fp8 = false`, `vae_tile_batch = 2`.
- Trace settings: `[defaults] thermal_trace` (a CSV of each card's temperature and power, written
  continuously: logs/gpu_thermal.csv, 4.5 MB) and `[training] pool_trace = true`, `pool_trace_mib = 600`
  (marked TEMPORARY 2026-10-13 in the file: logs the call stack of every memory pool growth of 600 MiB or
  more; removed 12-18). Sucrose still has `urgency_premium_budget_ms = 12000` and `urgency_free_budget_ms = 180000`, maltose
  `urgency_free_budget_ms = 180000`: prod burrows, not touched (owner's to order).

## Bot work of 12-18 not under a numbered item

- Embedding removal and the negative-LoRA merge (findings B1, B3, B4, C1-C4): WRITTEN through bot
  611c9ffa, 491d7c94 (third audit's findings), 1a723056 (fourth audit's); fifth audit running. The
  removal shapes are proven by audit hand-traces only: no run can show the wire text (the engine does not log
  prompts, by rule).
- Telegram command menu (owner report 12-18, "many commands are missing"): cause is b8a8530c (12-11, the
  interface rework), which cut the menu to the 8 commands with a menuPosition; prod has had it since its
  12-14 22:13 pull. WRITTEN 1a723056: every top-level command that is not hidden or admin-only and has a
  description (36 in a private chat, 34 in a group; the audit listed them), the eight first. On the test bot; Arden reading the menu; prod at the owner's update.
- Owner decisions the force-budget design leaves (see its section): (1) does the bot's own queue time count
  toward the budget (recommended: yes). (Its second, the budget figure, is settled: see DESIGN 1.2's head.)

# DESIGNS (each written by a design agent 12-18 and rolled in here; the agent's own file is deleted)

## DESIGN 1.1: encode memory reserved before the next job is admitted (with audit findings A1-A5)

### Design: encode memory reserved before the next job is admitted (action plan 1.1, 2026-12-18)

This design includes searching every bit of code for duplication and correcting it.

Status: DESIGN COMPLETE, not built. It covers the five audit findings A1-A5 recorded in
`docs/plans/plan-missed-items-2026-12-18.md` ("Findings of the owed audits", engine, encode overlap 488839a9)
and replaces action 6.4 (`Job::weights_done` cleared on a requeue) with the claim-time check A5 asks for.
Engine only (C++). No wire, database or bot change.

#### Summary

Today a video job that has finished its last weighted stage (decode) is marked `weights_done`
(`work_queue.cpp:746-766`); it gives up its lane, its video slot and its main-lane slot, and the next job is
admitted at once. Nothing is reserved for the encode that is still to run: its NVENC session, surface ring,
conversion scratch and first-run code are claimed only when the encode itself is claimed, and by then the
next job may hold the room (A1). Two encodes of one size are both planned against one idle session (A2);
training and the other exemptions see no pending encode, so an encode can wait behind a long stage (A3);
the lane flags are read before the claim lock (A4); nothing enforces that a weights_done job never runs
weights again (A5). The design: at the mark, the job takes an **encode hold** on the card holding its
decoded clip: an NVENC session **earmark** (an idle session, or a session slot to open) plus an ordinary
ledger execution claim sized from the encode's exact plan for that earmark. Only once the hold is taken
is the job marked weights_done. The encode's claim commits the hold as the tagger's stages commit their
seat (no new planning, no new claim); every exit releases it through one RAII owner. A job that cannot
take a hold keeps its lane and slot. At most the card's NVENC session count of jobs is in its encode.

#### What the code does today

All references are to the tree at 96cc5300 (2026-12-18).

##### The mark
- `src/work_queue.cpp:677-782` `WorkQueue::on_stage_complete`: for a video job not yet weights_done it
  collects the job's unfinished stages (`:734-744`); if at least one non-Prep stage is left and none uses
  model weights (`Stage::uses_model_weights`, false only for `LtxEncodeVideoStage`
  `stage_decomposers.cpp:3702` and `H3EncodeVideoStage` `:4089`), it sets `Job::mark_weights_done()`
  (`include/foxburrow/job.hpp:196-197`), calls `Gpus::mark_job_reservations_weights_done`
  (`src/gpus.cpp:138-141` -> `Gpu::mark_job_reservation_weights_done` `gpu.cpp:2626-2634`: sets the row's
  `weights_done = true`, `takes_lane = false`) and publishes `JobWeightsDone` (`:762-765`). Nothing is
  reserved.
- It runs on the lane's runner thread after the decode's claim was already released
  (`gpu_runner.cpp:465` `release_stage_claim` precedes `:497-505` `on_stage_complete`).
- `Job::counts_toward_main_lane()` (`job.hpp:187-189`) is false once weights_done: the job leaves
  `main_lane_in_flight` and `live_lane_counts` (`work_queue.cpp:1639-1641`); the bot stops counting it
  (`FoxBurrowWorker.cs:346-347`, `:4507-4511`, `:5164-5174`, via the `weights_done` job_event).

##### What a weights_done row exempts (`src/gpu.cpp`)
- `try_claim_stage` (`:1044-1576`): `encoding_only` (`:1134-1136`) bypasses the tagger seat (`:1172`), the
  image-family limit (`:1249`), the video/image exclusion (`:1263-1273`) and max_parallel (`:1274-1294`).
  Weights_done rows of other jobs are skipped by training admission (`:1207-1211`), the image-family limit
  (`:1254`), the exclusion (`:1265`) and max_parallel (`:1280`).
- `accepts_training_job` (`:2404-2414`) ignores weights_done rows; `accepts_job_family` (`:2503-2504`)
  answers true at once for the job's own weights_done row, and skips other weights_done rows (`:2551`,
  `:2559`); `job_reservation_count` (`:1730-1735`), `video_stages_active` (`:1842-1854`) and
  `family_active_jobs` (`:1855-1861`) leave them out.

##### The lane kept for the encode
- `try_claim_stage:1137-1164` reads, before the claim lock, which weights_done jobs here have an encode
  Ready or Pending that may run on this card; `:1295-1331` then refuses any other stage that would take the
  card's last idle lane ("a lane is kept for a finished video's encode").
- `EncodeRefusalNote` (`:1048-1074`) notes, on the way out of a claim of the encode that "tried for room" and
  failed, `note_encode_refused` (`:2636-2644`), which sets `JobReservation::encode_refused`
  (`include/foxburrow/gpu.hpp:1058-1060`): the keep ends, and the encode then waits, unreserved, for room.
- `scheduler_driver.cpp:2447-2462` sorts a weights_done job's weightless stage first in every pass, and
  `:3122-3125` wakes another pass once it is claimed.

##### The encode's claim and its memory
- The encode is planned like any stage: `Stage::resource_plans_for_inputs` (`stage_resource_plan.cpp:503-635`)
  calls `ltx_resource_plans` / `h3_resource_plans`, which return `video_encoder_resource_plan`
  (`ltx_resource_plan.cpp:264-266`, `h3_resource_plan.cpp:160-162`). That plan
  (`video_encoder.cpp:1767-1807`) has `external_bytes` = the 4-surface NV12 ring at the clip's geometry
  (`video_encoder_surface_bytes` `:973-981`) plus, when `VideoEncoderPool::has_idle` (`:1617-1627`) finds no
  idle session that holds the video, the measured session bytes (`native_measure(device,
  "nvenc_session_bytes_per_mpx")` x megapixels). `activation_bytes` covers the int32 NaN flag for
  floating frames, a contiguous copy of strided frames, and the CUDA audio waveform's D2H staging. The
  decoded clip itself is a funded allocation of the decode (counted in the ledger's `held`), added to the
  plan only as `retained_input_bytes` (not part of the claim budget: `stage_resource_plan.hpp:177-196`).
  `resource_plans_for_inputs` adds the first-run code forecast to `external_bytes`.
- `try_claim_stage:1456-1464` claims `{durable, workspace, external}` with `Arena::claim_execution`
  (reclaim on refusal, `vmm_space.cpp:2785-2819`), settles once, tries again; else refuses
  ("execution storage and commitments require capacity").
- At run time the encode opens or borrows a session inside its execution scope
  (`gpu_runner.cpp:517` `ExecutionScope(stage_execution_owner)`): `VideoEncoderSession` ctor
  (`video_encoder.cpp:2196-2238`) -> `VideoEncoderPool::acquire` (`:1480-1593`). Opening allocates the four
  surfaces through `PitchedSurface::initialize` (`:480-500`, `claim_external` against the current execution)
  and charges what the driver took beyond them as a standing charge (`open` `:1409-1436`,
  `VmmSpace::charge_standing` `vmm_space.cpp:3007-3029`), which lowers the budget and is not part of any
  claim. A reused session's surfaces stay charged as external under the execution that opened them.
- Each card's pool count is set at boot to `min(lanes that may encode, max_parallel video)`
  (`main.cpp:2550-2573`): **1 on glucose's 5090 and 5080** (glucose log 2026-12-18 06:50:14
  "NVENC cuda:0: up to 1 session(s)"; sessions measured 9.9-21.5 MiB beyond their surfaces, same log
  07:52-08:10). `acquire` throws "NVENC has no free session" when the count is reached with no idle session
  and none being closed (`:1510-1526`).
- `reconcile_video_demand` keeps a weights_done job's idle session open by adding its size to
  `video_needs` and its card to `encoding_cards` (`scheduler_driver.cpp:647-658`, used at `:844-850`).

##### The exits
- Terminal (done, failed, cancelled, withdrawn): `Job::set_state` / `Job::fail` (`job.cpp:156-171`,
  `:202-215`) -> `Gpus::mark_job_reservations_terminal` -> `Gpu::mark_job_reservation_terminal`
  (`gpu.cpp:2605-2624`): erased now if no claim names the job, else marked terminal and erased by
  `release_stage_claim` (`:1634-1652`).
- Migration: `scheduler_driver.cpp:3119-3121` `Gpus::move_job_reservation` -> `Gpu::release_job_reservation`
  (`gpu.cpp:2580-2603`) on every other card.
- Requeue: `gpu_runner.cpp:481-494` -> `WorkQueue::requeue_stage` (`work_queue.cpp:784-834`): the stage is
  Ready again with the card in its `oom_devices`; only `H3EncodeVideoStage` among the encodes is
  `retriable()` (`stage_decomposers.cpp:4099`).

##### Findings, restated against this code
- **A1 (HIGH)**: between the mark and the encode's claim, the encode's workspace and external bytes are
  in no claim. The next job is admitted in that window, and its claims may take the room; the encode is
  then refused, `encode_refused` ends its kept lane, and it waits with its clip pinned for as long as the
  next job's stage runs. Nothing caps how many jobs can be in that state on one card.
- **A2 (MEDIUM)**: `has_idle` is a read, not a claim: two encodes on one card each plan without session
  bytes against the same idle session; the second opens a session outside any claim (or, at a count of 1,
  `acquire` throws).
- **A3 (MEDIUM)**: training admission and every other weights_done exemption are blind to the pending
  encode; a training segment claimed in the window takes lane and memory for minutes.
- **A4 (LOW)**: `member_lanes_` reads `takes_lane` / `weights_done` before the claim lock (`gpu.cpp:1764-1775`)
  and the row inserted at `:1337-1348` carries those values; a row inserted just after the mark keeps
  `takes_lane = true` for the rest of the job.
- **A5 (LOW)**: `weights_done` is never cleared and nothing checks that a weights_done job's claimed stage is
  weightless (safe today only because `requeue_stage` cannot re-run a weighted stage after the mark).

#### Owner rulings that bind this item

- "I can't think of any good reason we shouldn't be starting the next job once all the weights are no
  longer in use." (owner 2026-12-16 07:57, transcript chunk007.txt:2210, the origin of 0911b15e). The
  overlap stays; this design makes it safe.
- "Scheduling gaps (list D.33): TOP of the list (owner: 'these sound urgent')" and "the encode's footprint
  is reserved before the next job is admitted (audit 12-16, F5)" (plan-missed-items, "Priorities and rulings",
  lines 142-147).
- REQUIREMENTS 7: "Coordinate checking and committing so another lane cannot spend the same capacity in
  between." REQUIREMENTS 9: "One authoritative system accounts for memory ... No hidden engine allocations."
  REQUIREMENTS 12 and memory `no-waiting-after-acceptance`: "Once work has been accepted by a burrow it
  CANNOT wait; a card MUST be selected and space evicted IMMEDIATELY." REQUIREMENTS 14: ownership survives
  cancellation and retries.
- REQUIREMENTS 33 ("video:1 ... spans all stages and the gaps between them") was relaxed by the owner for the
  weightless tail only (ruling above); the hold is what keeps the relaxation honest: the encode's room is a
  commitment, not a hope.
- Memory `no-guessed-sizes-in-admission`: every byte from shapes or measurement. Memory
  `arena-no-fixed-no-reserve`: "No memory may sit reserved for a component that is not currently using
  it." The hold is not a standing reserve: it lives from the mark until the encode ends (normally well under
  a second, glucose sucrose figures 0.06-0.43 s, chunk007.txt:2214), sized for that one encode.
- Memory `lazy-kernels-nvenc-video-keep-2026-12-08` (owner 12-08): "create it sized on the job. If the next
  job is the same size or smaller, reuse it. Bigger, destroy it and recreate it" and the session stays open
  "until such time the scheduler decides it's going to work on jobs of a different type"
  (`video_encoder.cpp:1097-1106`). The earmark keeps both rules.
- Memory `arena-shadow-lock-order` and the code's own rule (`gpu.cpp:1593-1594`): the arena is never asked
  under `stage_claim_mu_`. Every release below runs after the card lock is let go.
- Brief rules: no environment tunables, no silent fallback, unused code removed, nothing guessed.

#### Research

- NVIDIA Video Codec SDK 13.0, NVENC Programming Guide
  (https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/nvenc-video-encoder-api-prog-guide/index.html):
  input/output buffers "at least (1 + N_B)" for synchronous use, more recommended "to avoid resource hazards";
  CUDA input must be `cuMemAlloc` memory registered with NV_ENC_REGISTER_RESOURCE; `nvEncReconfigureEncoder`
  changes resolution within the `maxEncodeWidth/Height` set at session creation without a new session.
  Supports: the surface ring (4 buffers, no B-frames: `video_encoder.cpp:984-988`) is fixed by geometry, and a
  session sized to the largest video is reusable by smaller ones, so an idle session plus its existing
  surfaces is a complete, exact resource for a smaller encode (the earmark's "reuse" case needs zero new
  NVENC bytes).
- NVENC Application Note 12.2/13.x (https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/nvenc-application-note/):
  concurrent sessions on non-qualified (GeForce) GPUs limited per system (8 in 12.2+). Supports: the session
  is a scarce, countable resource and must be admitted like memory; `SessionGate` and the per-card pool count
  already bound it; the earmark makes the per-card count an admission fact instead of a run-time throw.
- NVIDIA developer forum, "Reducing NVENC Memory Usage"
  (https://forums.developer.nvidia.com/t/reducing-nvenc-memory-usage/165325): a session initialised at
  2880x1800 took about 130 MB before any frame. No official per-resolution table exists. Supports keeping
  the session's bytes MEASURED per card model and megapixel (`nvenc_session_bytes_per_mpx`), never a constant;
  glucose's own figures (9.9 MiB at 488x592, 21.5 MiB at 832x1216) agree in scale.
- NVIDIA forum, "What is the recommended way to deal with NV_ENC_ERR_OUT_OF_MEMORY"
  (https://forums.developer.nvidia.com/t/what-is-the-recommended-way-to-deal-with-nv-enc-err-out-of-memory/319472):
  OUT_OF_MEMORY under VRAM pressure is memory, not session count. Supports reserving the session's memory,
  not only its count.
- Kubernetes scheduling framework, Reserve/Unreserve/Permit
  (https://kubernetes.io/docs/concepts/scheduling-eviction/scheduling-framework/): "The Reserve phase happens
  before the scheduler actually binds ... It exists to prevent race conditions while the scheduler waits for
  the bind to succeed"; Unreserve "must be idempotent and may not fail" and runs on every later failure.
  Supports the shape here: a reservation taken before capacity is handed to anyone else, consumed by the
  binding step (the encode's claim), and an idempotent, non-failing release on every other path (RAII
  owner whose destructor cannot throw).
- vLLM v1 KV cache manager (https://docs.vllm.ai/api/vllm/v1/core/kv_cache_manager.html): `reserved_blocks`
  are "free blocks that must be left available for other in-flight sequences to complete", and "the actual
  allocation is only made if it fits within (free blocks - reserved_blocks)". Supports reserving an in-flight
  job's tail before admitting new work, rather than admitting and preempting; PagedAttention
  (https://arxiv.org/pdf/2309.06180) shows the alternative (preempt and recompute) costs work, which the
  owner forbids here ("no waiting after acceptance").
- Reactive Streams specification (https://github.com/reactive-streams/reactive-streams-jvm/blob/master/README.md):
  "all buffer sizes are to be bounded and these bounds must be known and controlled"; a publisher never
  emits beyond demand. Supports the backpressure rule: a job enters the overlap only when a hold (a bounded
  slot) is granted, so the number of jobs in their encode per card is bounded by a known figure, and when
  none is granted the upstream (the next job's admission) waits by the job keeping its lane, never by an
  unbounded pending set.
- Where the web and the requirements differ: the web's common answer to a full tail is preemption
  (vLLM) or rejection (Kubernetes deny); the requirements forbid both for accepted work, so the design never
  preempts or refuses a held encode, and a job that cannot get a hold simply keeps the lane it already holds
  (no new waiting is created).

#### The duplication search

Searched both repositories (`grep` over `src`, `include`, `tools`, `tests` of the engine and
`src/makefoxsrv` of the bot) for mechanisms that do what this item needs: a reservation that outlives a
stage, a claim handed to a later stage, a "claim, settle, claim again" sequence, idle-session predicates,
job@attempt keys, "does any claim name this job" scans, and weights_done handling.

| Found | Where | What the design does |
|---|---|---|
| A standing execution claim that later stages commit into: the tagger's seat | `gpu.cpp:2065-2167` `claim_tagger_seat`, `:2316-2375` `claim_tag_stage` (commits the seat's plan, `claim.execution = tagger_execution_`, no claim of its own), `:2178-2193` `release_tagger_seat` | **Reused as the pattern**: the encode hold is the same idea (claim held by an owner name, a stage commits its precomputed plan under that owner). The shared parts are factored out (next two rows); the hold is a field of the existing `JobReservation`, not a new map. |
| "claim_execution; settle_wait_all; claim_execution again" | `gpu.cpp:1456-1464`, `gpu.cpp:2101-2107`, `tensor_transfer.cpp:65-69` | **Generalised** into `Arena::claim_execution_settled(owner, budget, shared)` (`cuda_arena.hpp`, beside `claim_execution`); all three sites and the new hold call it. |
| StageClaim construction (stage, execution, job, attempt, members, family, op, model, inputs, empty-member refusal) | `gpu.cpp:1112-1128` (`try_claim_stage`), `gpu.cpp:2325-2338` (`claim_tag_stage`) | **Generalised** into `Gpu::make_stage_claim_(const Stage&, std::string family, const std::vector<torch::Tensor>&, std::shared_ptr<const std::string> execution, std::string& reason) -> std::optional<StageClaim>`; both sites and the hold's commit use it. |
| "does any stage claim name job@attempt" scans | `gpu.cpp:1311-1316` (keep), `:1639-1645` (`release_stage_claim`), `:2585-2591` (`release_job_reservation`), `:2610-2616` (`mark_job_reservation_terminal`) | **One helper** `Gpu::job_claimed_locked_(const std::string& job, std::uint64_t attempt, const std::string* except_stage = nullptr) const`; all four sites use it. |
| Idle reusable session predicate (healthy, not leased, not tearing_down, not discard, big enough) | `video_encoder.cpp:1494-1500` (`acquire`), `:1622-1625` (`has_idle`), `:1638-1643` (`close_idle`), `:1473` (`await_slot`), `:1513-1515` (replacement choice) | **One predicate** `VideoEncoderPool::idle_locked_(const Impl&)` (healthy, `!leased`, `!tearing_down`, `!discard`, `!earmark`) plus `holds_(const Impl&, w, h)`; every site uses them. |
| Keeping a weights_done job's idle session open | `scheduler_driver.cpp:647-658` (`encoding_cards`, `video_needs`), `:844-845` | **Deleted**: the earmark itself protects the session (`close_idle` skips an earmarked session). The weights_done branch becomes `continue`. |
| The refusal note that ends the kept lane | `gpu.cpp:1048-1074` `EncodeRefusalNote`, `:1357` / `:1552` `tried_for_room`, `:2636-2644` `note_encode_refused`, `gpu.hpp` `encode_refused` field and declaration | **Deleted**: a held encode is never refused for room, and an unheld one is the general claim path. |
| `has_idle` as a plan input | `video_encoder.cpp:1799` | **Replaced**: the plan reads the earmark of the current execution (exact); without one (placement's estimate) it uses `has_idle` with earmarked sessions excluded. |
| job@attempt key strings built by hand | `gpu.cpp` (16 sites: `:1186`, `:1231`, `:1314`, `:1339`, `:1638`, `:1770`, `:1848`, `:2405`, `:2475`, `:2582`, `:2607`, `:2628`, `:2638` and the rest found by `grep '"@" + std::to_string' src/gpu.cpp`), `scheduler_driver.cpp:457, 659, 995, 999, 1220, 1242, 2273`, `dispatcher.cpp:3036, 3237`, `scheduler.cpp:1263`, `train_stages.cpp:624` | **One function** `foxburrow::job_attempt_key(std::string_view job, std::uint64_t attempt)` in `include/foxburrow/job.hpp`; every listed site converts. (Not converted, different keys: `dit_fit_record.cpp:100`, `safetensors.cpp:442,1084`, `moss_pipeline.cpp:250`, `train_state.cpp:834`, `model_type.cpp:90`, `stage_decomposers.cpp:2929,3731`, `s3_dit.cpp:768`, `scheduler_driver.cpp:1516`.) |
| Standing charge that does not know the execution it belongs to | `video_encoder.cpp:1423` -> `vmm_space.cpp:3007` | **Extended**, not duplicated: `charge_standing` takes the execution owner and draws the bytes out of that claim's unspent external plan (see design 4). |
| Periodic retirement of per-card job records by live keys | `gpu.cpp:2399-2402` `retain_training_misfits`, called at `scheduler_driver.cpp:1066` | **Reused**: the hold leak sweep is `retain_encode_holds(live_keys)` beside it, fed by the same `live_keys` set. |
| Bot's weights_done handling | `FoxQueue.cs` `WeightsDone`, `FoxBurrowWorker.cs:346-347, 4507-4511, 5164-5174` | **Unchanged**: the frame still means "holds no slot here"; it is now sent only after a hold is taken. |

No second reservation system exists anywhere else in either repository (searched `reserve`, `hold`,
`earmark`, `standing`, `claim_execution`, `ExecutionScope`).

#### Alternatives considered and why each lost

1. **Do not overlap; revert 0911b15e.** Loses the owner's ruling (start the next job once the weights are no
   longer in use) and 0.3-1 s per video (chunk007.txt:2214).
2. **Keep the lane until the encode has claimed (no hold).** Safe but gives up the overlap on every video,
   because the encode's host prep must finish first; and a 1-lane card would still serialise. Lost to the
   ruling.
3. **Reserve only bytes (the auditor's outline) without an NVENC earmark.** Fixes A1's memory, not A2: the
   session itself is a counted resource (count 1 on glucose); two holds could both plan "reuse" of one idle
   session, and the second's encode would open outside its plan or throw at `acquire` (`:1525`).
4. **Take the hold on the scheduler thread in the next pass instead of in `on_stage_complete`.** Works (the
   job keeps its lane until then) but delays the overlap by one pass, and needs a new "pending mark" state.
   The runner thread is a CUDA thread of the card, the encode plan is a closed formula (no trace), and the
   hold's claim reclaims exactly as a stage claim does; doing it at completion is simpler and earlier.
5. **A separate `encode_holds_` map on Gpu.** A sibling of `job_reservations_` keyed the same way, with its own
   erase sites to keep in step; lost to a field on `JobReservation`, whose every erase site already exists.
6. **Re-plan the encode at its claim and only "credit" the hold.** Two plans for one stage that can differ
   (an earmark taken in between); the tagger's precedent (commit the seat's plan) is exact and cheaper.
7. **Take a new hold after a requeue or migration.** Adds nothing: the job no longer holds a lane anywhere,
   its encode is placed first in every pass, so its next claim is the first to see any room; a reservation
   cannot create room that no card has (reasoning in design 7).
8. **Raise each card's NVENC count to video concurrency + 1** so a second hold can always earmark. Not
   needed: an encode runs in tenths of a second and the next video's decode is tens of seconds away, so one
   session per video card serves the overlap; and the count also bounds the system-wide GeForce session
   limit (`main.cpp:2568`). Raising it would hold more driver memory for nothing. A job refused a hold
   because the session is busy keeps its lane: that is the intended backpressure.

#### The design

##### 1. Data structures

`include/foxburrow/video_encoder.hpp`:

```cpp
// A card's NVENC session promised to one encode (its execution owner) until that encode
// leases it or the promise is released. reuse: an idle open session at least the video's
// size, its surfaces already charged; otherwise a session slot to open at exactly the
// video's size (replacing an idle smaller one at the card's count when `replaces`).
struct NvencEarmark {
    std::uint64_t id = 0;
    int device = -1, width = 0, height = 0;
    bool reuse = false, replaces = false;
};
// Earmarks a session for `execution` (the hold's owner name) or says why none can be:
// every session of the card is leased or earmarked (count reached), or the video exceeds
// the card's NVENC cap. Never blocks.
std::optional<NvencEarmark> earmark_video_encoder(int device, int width, int height,
                                                  const std::string& execution, std::string& reason);
void release_video_encoder_earmark(std::uint64_t id) noexcept;   // idempotent
```

`VideoEncoderPool` (in `video_encoder.cpp`) gains `struct Earmark { int device; std::string execution;
Impl* session /* reuse */; Impl* replaced /* open at count */; int width, height; }`,
`std::map<std::uint64_t, Earmark> earmarks` and `std::uint64_t next_earmark = 0`, all under `pool.mutex`;
`Impl` gains `std::uint64_t earmark = 0` (the earmark that holds it; for a reuse earmark the session, for an
open-at-count earmark the idle session it will replace).

`include/foxburrow/gpu.hpp`, private:

```cpp
// A finished video's encode, held on this card from the mark until its claim ends
// (design-encode-reservation-2026-12-18). Owns a ledger execution claim and an NVENC
// earmark; its destructor gives back both and cannot throw. Destroyed only outside
// stage_claim_mu_ (the arena is never asked under it).
struct EncodeHold {
    fb::Arena* arena = nullptr;
    std::shared_ptr<const std::string> execution;   // "encode:<job@attempt>@cuda:<n>#<seq>"
    fb::VmmSpace::ExecutionBudget budget{};
    StageResourcePlan plan;                         // the encode's plan for this earmark
    NvencEarmark earmark;
    std::string stage;                              // the encode stage's id
    EncodeHold() = default;
    EncodeHold(EncodeHold&&) noexcept;              // leaves the source empty
    EncodeHold& operator=(EncodeHold&&) noexcept;
    ~EncodeHold();                                  // release_video_encoder_earmark, release_execution
};
```

`JobReservation` gains `std::optional<EncodeHold> encode_hold;` (unconsumed hold) and loses
`encode_refused`. `StageClaim` gains `std::optional<EncodeHold> encode_hold;` (the consumed hold: the claim
owns it, so `release_stage_claim` releases it when the claim's node is destroyed). `MemberLane` gains
`std::shared_ptr<const Job> job` (for the re-read under the lock, A4).

Public on `Gpu`:

```cpp
// The mark (WorkQueue::on_stage_complete): takes the encode hold for `encode` here and, only
// then, marks the job weights_done (row and Job, under this card's claim lock). False with a
// reason when it cannot: the job then keeps its lane and slot.
bool reserve_encode(const Stage& encode, Job& job, const std::vector<torch::Tensor>& inputs,
                    std::string& reason);
// The plan an unconsumed hold here will commit for `stage`, for placement (Scheduler::place).
std::optional<std::pair<StageResourcePlan, std::shared_ptr<const std::string>>>
    encode_hold_plan(const std::string& stage) const;
// Releases holds whose job@attempt is not in `live` (a defect if any is found).
void retain_encode_holds(const std::set<std::string>& live);
```

##### 2. What is reserved, computed from what

For the encode stage `E` of job `J`, on card `C`, with `inputs = E.retained_inputs(stage_bus)` (the decoded
clip, and for H3 the waveform):

1. **NVENC**: `earmark_video_encoder(C, width, height, owner)` where width/height are read from
   `inputs.front()` exactly as `video_encoder_resource_plan` reads them (`:1773-1774`). Decision, under
   `pool.mutex`, in this order:
   - the smallest session of `C` with `idle_locked_` and `holds_(w, h)`: **reuse** (`session->earmark = id`);
   - else if `open_now + opening + open_earmarks(C) < count`: **open** (a free slot);
   - else the first `idle_locked_` session of `C` (smaller than the video): **open, replaces** it
     (`session->earmark = id`, so no other earmark or video takes it);
   - else refuse: "all <count> NVENC session(s) of cuda:<C> are leased or earmarked"
     (or "... one is being closed" when a session is `tearing_down`).
   `open_earmarks(C)` counts open earmarks that do not replace a session (a replacing one reuses a slot).
2. **Plan**: `E.resource_plans_for_inputs(C, inputs)` run inside `fb::ExecutionScope(owner)`.
   `video_encoder_resource_plan` looks up the earmark of `(device, ExecutionScope::current())`:
   - reuse: `external_bytes` gets **no** NVENC bytes (the session and its surfaces exist and are charged);
   - open (with or without replace): `external_bytes` = `video_encoder_surface_bytes(w, h, device)` + measured
     session bytes (`nvenc_session_bytes_per_mpx` x w x h / 1e6) when a measure exists for the card model;
   - no earmark (placement's estimate for a card that holds none): today's formula, with `has_idle`
     excluding earmarked sessions.
   `activation_bytes` is unchanged (NaN flag, strided copy, audio staging). `resource_plans_for_inputs` adds
   `input_copy_bytes` (zero: the clip is on `C`), `retained_input_bytes` (the clip, not in the budget) and
   the first-run code forecast. The budget is `{plan.durable_bytes(), plan.workspace_bytes(),
   plan.external_bytes}`, exactly what `try_claim_stage` would claim (`:1383-1384`).
   The first session ever opened on a card model has no measure yet: its session bytes are not in the plan
   and are taken from the budget by the standing charge when the session is measured (as today, and as the
   first run of any kernel is, `native_kernel_residency`); the measure is recorded at once in
   `<cache>/native_code.tsv` (`record_native_measure`), so every later plan has it.
3. **Ledger**: `arena->claim_execution_settled(owner, budget, {})` (reclaim, settle, retry). This is an
   ordinary `ExecutionClaim` (`vmm_space.hpp:1010-1020`): its unspent bytes count in every
   `execution_held_locked_` (`vmm_space.cpp:2505-2537`), so every other claim, every `project_execution`
   in placement and every training claim sees the encode's room as taken.

The hold therefore reserves exactly the encode's own new bytes: its workspace, its new NVENC surfaces and
session when one must be opened, its first-run code, and the NVENC session itself (by count). The clip and a
reused session's memory are already charged in the ledger as funded allocations and are not charged twice.

##### 3. When it is taken (the mark), and the order of operations

`WorkQueue::on_stage_complete` (`work_queue.cpp:746-766`) becomes:

1. Collect the job's unfinished stages as today. If at least one non-Prep stage is left and none uses weights:
   find the single non-Prep weightless stage `E`. More than one is a decomposer defect: log
   `[encode-hold] job=... has N weightless stages; it keeps its lane` at error and do not mark.
2. `inputs = E->retained_inputs(*stage_bus_)`. The clip's card `C` = `inputs.front().device().index()`
   (must be CUDA; else log warn and do not mark).
3. Candidate cards: `C`, then (if different) the card holding the job's row
   (`Gpus::card_holding_job(job, attempt)`, a scan of `has_job_reservation`). For each, call
   `card.reserve_encode(*E, job, inputs, reason)`; stop at the first success.
4. On success: `Gpus::instance().mark_job_reservations_weights_done(job, attempt)` (rows of this job on other
   cards, if any, stop holding lanes), `Gpus::instance().move_job_reservation(job, attempt, held_card)`
   (other cards' rows are released or marked moved, as at a migration), publish `JobWeightsDone`.
5. On failure: `spdlog::warn("[encode-hold] action=refused job={} attempt={} cuda={} reason={} (it keeps
   its lane and slot until its encode is done)")`. No mark, no event: the job holds its lane, video slot
   and main-lane slot as before 0911b15e, and its encode is claimed through the inline hold (section 6).
   Exceptions from planning are caught here and handled the same way, with the exception's text as reason.

`Gpu::reserve_encode(E, J, inputs, reason)`:

1. Refuse (no lock) when: card not Online, arena missing or `failed_completion()`, `!stage_allowed_on(E, *this,
   J)` (`stage_placement`'s shared predicate: policy, pin, arena), `E.oom_devices()` contains this card.
2. `take_encode_hold_(E, inputs, reason)` (private): builds the owner name
   `"encode:" + job_attempt_key + "@cuda:" + n + "#" + seq` (a fresh name each time, as the tagger's seat,
   `gpu.cpp:2082-2087`, because ledger usage rows are keyed by name), earmarks, plans in the owner's
   `ExecutionScope` under `PlanNoTraceScope` (the encode plan is a formula; nothing is traced), claims. Any
   step's failure releases what was taken (the `EncodeHold` destructor) and returns `std::nullopt`.
   Logged at info: `[encode-hold] action=take job= attempt= cuda= session=reuse|open|open-replacing WxH
   workspace_mib= external_mib=`.
3. Under `stage_claim_mu_`:
   - if `J.state()` is terminal: move the hold to a local (destroyed after the lock), refuse "job ended".
     (Ordering: `Job::set_state` stores the terminal state before `mark_job_reservations_terminal` takes
     each card's lock, so either we see it here, or the terminal mark runs after us and releases the hold.)
   - find the row `job_attempt_key(J)`; if absent, insert `JobReservation{job, attempt, family,
     established = true, terminal = false, moved = false, takes_lane = false, weights_done = true}` (the H3
     case where the clip's card lost the job's row to the audio decode's card), subject to the same rules a
     card applies to an encode it has no row for: refuse if `training_owner_` names another job,
     `embed_exclusive()`, or `video_awaited_by_` is non-empty without this job.
   - an existing row that already has an `encode_hold` is a defect: refuse (logged error).
   - set `row.encode_hold = std::move(hold)`, `row.weights_done = true`, `row.takes_lane = false`, and
     `J.mark_weights_done()` **inside the lock** (A4, section 8).
4. Return true. After the lock: `StatusBroadcaster` is notified by the caller's event as today.

##### 4. How it passes to the encode's claim

`Gpu::try_claim_stage` (`gpu.cpp:1044`), for a stage `S`:

1. **A5 check** (first, after `member_lanes_`): for every member with `job && job->weights_done()`, if
   `S.uses_model_weights()` throw `std::logic_error("stage <id> (<op>) runs model weights for job <key>, whose
   weights are done")`. The scheduler's catch (`scheduler_driver.cpp:3150-3157`) fails the stage with that
   text: loud, never silent. This replaces action 6.4.
2. **The hold path.** If `S` is weightless and its single member job's row here holds an `encode_hold` with
   `hold.stage == S.id()`: build the claim with `make_stage_claim_(S, family, inputs, hold.execution, reason)`,
   set `claim.budget = hold.budget`; under the lock re-check `stage_claims_.count(S.id())` ("stage already
   claimed") and that the row still holds the hold; move the hold from the row into `claim.encode_hold`;
   mark other claims `alone = false`; emplace. After the lock: `S.commit_resource_plan(cuda, hold plan)`.
   No admission rule but those two applies (the job was admitted here when its hold was taken; the hold is
   its commitment), no planning, no `claim_execution`. Logged `[encode-hold] action=commit`. The runner then
   runs `S` under `ExecutionScope(claim.execution)` (`gpu_runner.cpp:517`), so its allocations draw on the
   hold's claim; its `VideoEncoderSession` finds the earmark by the same owner name.
3. **Held elsewhere.** If `S` is weightless and its job's row on another card holds an unconsumed hold for
   `S`, and that card is Online with a working arena and not in `S.oom_devices()`: refuse here, transient,
   "its encode is held on cuda:<n>". The pass excludes this card and re-places at once
   (`scheduler_driver.cpp:3095-3102`), so it lands on the hold's card.
4. **Inline hold (an encode with no hold anywhere usable).** Everything up to the claim block is as today
   (admission checks with `encoding_only`). In place of the plan selection and `claim_execution` block
   (`:1356-1464`), a weightless stage calls `take_encode_hold_(S, inputs, reason)` on this card (refusal:
   reason from the earmark or the ledger, transient), inserts the row as today (flags re-read, section 8)
   and commits the hold exactly as step 2. So **every** encode, held at the mark or not, runs under an
   earmark and a hold: one path. (The general plan selection is not needed for the encode: it has one
   plan, `ltx_resource_plans` returns it alone.)

`VideoEncoderPool::acquire(params, device)`: looks up the earmark whose `(device, execution)` equals
`(device, *fb::ExecutionScope::current())`. None: `TORCH_CHECK(false, "NVENC session acquired without an
earmark")` (every encode is claimed through a hold; the two callers, `ltx_pipeline.cpp:1312` and
`minimax_h3_pipeline.cpp:1569`, run only inside encode claims; `tests/video_encoder_check.cpp` is changed to
take an earmark and an execution claim, step 10). Reuse earmark: lease that session (`earmark = 0`,
`leased = true`), `begin_job`. Open earmark: close `replaced` first if any, then `open` + `begin_job`, counting
in `opening` as today. The earmark entry is erased when leased. The `await_slot` loop in the
`VideoEncoderSession` ctor stays only for the case a replacing earmark's session is being closed by the
card's closer (it cannot be: `close_idle` skips earmarked sessions, see below), so `await_slot` and its
`closed_cv` waits are **deleted** with `acquire`'s null return; `acquire` then never returns null.

Opening a session inside a hold: `open` calls `arena->charge_standing(bytes, name, *ExecutionScope::current())`.
`VmmSpace::charge_standing(bytes, owner, const std::string& execution)` (the one overload; the ownerless form
is deleted: its only caller is `open`) lowers the budget by `taken` as today and, under the same `mu_`,
lowers the named claim's `budget.bytes[2]` by `min(taken, remaining external)`. Held and budget then fall by
the same amount for the part that was planned: the session's bytes are counted once (as a standing charge),
not twice (as a standing charge and as the claim's unspent plan). `release_standing` is unchanged.

`close_idle` and the replacement choice use `idle_locked_`, which is false for an earmarked session: an
earmarked session is never marked for closing and never replaced by another video. `has_idle` (placement
estimate) uses `idle_locked_` too.

##### 5. How it is released, on every exit

All releases destroy an `EncodeHold` outside `stage_claim_mu_`: the site extracts the row's node or moves the
optional into a local, unlocks, and lets it go. `~EncodeHold` calls `release_video_encoder_earmark(id)`
(idempotent: an earmark already consumed by `acquire` is gone; a reuse earmark clears `session->earmark`; an
open-replacing earmark clears `replaced->earmark`) then `arena->release_execution(*execution)` (idempotent:
`execution_claims_.erase` of an absent key). Neither throws.

| Exit | Where | What happens |
|---|---|---|
| Encode finishes | runner -> `release_stage_claim` (`gpu.cpp:1605`) | The claim's node is extracted (owns `encode_hold`); native code is charged (`account_native_code`, unchanged order); `arena()->release_execution(*claim.execution)` (changed from `release_execution(stage)`: for ordinary claims the two names are equal); the node is destroyed after the lock, its hold's destructor finding both already released. Then `Job::set_state(Done)` -> terminal -> the row is erased. |
| Encode fails (not retried) | same, then `on_stage_failed` -> job Failed | Same as above; terminal erases the row. |
| Encode retried (H3 is `retriable()`), OOM requeue | runner `release_stage_claim`, then `requeue_stage` | The hold was consumed by the claim and is released with it. The requeued encode carries the card in `oom_devices`; it is placed first in every pass and claimed elsewhere through an inline hold (section 4 step 4). |
| Cancelled, withdrawn, failed elsewhere, stall watchdog (before the encode is claimed) | `Job::set_state` / `Job::fail` -> `mark_job_reservation_terminal` | No claim names the job: the row's node is extracted and destroyed after the lock (releasing the hold). |
| Cancelled while the encode runs | same | The row is marked terminal; the hold is in the claim; released at `release_stage_claim`, which then erases the row. |
| Migration (hold card offline, arena failed, or the encode refused there for good) | scheduler `move_job_reservation` after the encode's claim on another card | `release_job_reservation` on the hold card: no claim names the job there, so the row is extracted and destroyed after the lock (releasing the hold; on a failed arena the release is a map erase). |
| A claim of the encode rolled back after taking an inline hold | `try_claim_stage` catch (`:1551-1563`) and `ClaimRollback` (`scheduler_driver.cpp:3126-3147`) | `release_stage_claim` releases it as above; the inserted row, not established, is erased as today. |
| Burrow restart | process exit | The hold, like the jobs and the arena, does not outlive the process (accepted policy: a restart ends running jobs). Nothing needs to survive. |
| Any hold left on a row whose job@attempt is no longer live (a defect) | `retain_encode_holds(live_keys)` beside `retain_training_misfits` (`scheduler_driver.cpp:1066`) | Released, logged at error `[encode-hold] action=release reason=swept (defect: a hold outlived its job)`. |

Each release logs `[encode-hold] action=release job= attempt= cuda= reason=claim-ended|terminal|moved|swept`.

##### 6. When it cannot be taken

- **At the mark**: the job is not marked weights_done. It keeps its lane, its video slot and its main-lane
  slot, so the next job is not admitted on that lane (backpressure, exactly the pre-overlap behaviour); the
  bot keeps counting it (no `weights_done` frame). Logged at warn with the reason (section 3). Its encode,
  when Ready, takes an inline hold at its claim on the card it runs on (section 4 step 4); a refusal there
  (session still leased by the previous encode, or no room) is transient, and the encode is retried first in
  every pass; the reasons it could be refused (another encode's session, or a stage of this card's other
  jobs) end within one encode or one stage of jobs admitted before the mark. No new waiting is created:
  without a hold the job still owns the lane it held all along.
- **At an inline claim**: a transient refusal with the earmark's or the ledger's reason, as any claim.

##### 7. Requeue and migration take no new hold

After a requeue or a migration the job holds no lane anywhere, and its encode is sorted first in every pass
(`scheduler_driver.cpp:2447-2462`). A hold taken then on card B would need the same room the encode's own
claim needs on B in the same pass; it cannot create room that B does not have. So the inline hold at the
claim is the reservation, taken at the first moment it can be. The lane keep (section 9) applies only to the
hold's card, and only while its hold is unconsumed, so a requeued encode no longer holds back its old card's
last lane (the chunk008.txt:138 finding).

##### 8. Locking and the flag race (A4)

- The row's `weights_done`/`takes_lane` and the Job's `weights_done` are set together inside the hold card's
  `stage_claim_mu_` (section 3 step 3), Job first.
- `member_lanes_` keeps its pre-lock read for `lanes_admit_locked_` (a stale `takes_lane = true` only makes
  that check stricter), and records `entry.job`. The row insertion (`gpu.cpp:1337-1348`) re-reads, **under
  the lock**, `takes_lane = !entry.job || entry.job->counts_toward_main_lane()` and `weights_done =
  entry.job && entry.job->weights_done()`. A claim on card B that inserts after the hold card's lock was
  released sees the Job's store (it happened before that release, and B's insertion follows in the job's own
  ordering through the work queue); a row inserted before is fixed by step 4 of section 3
  (`mark_job_reservations_weights_done` on every card after the hold).
- Lock order: `stage_claim_mu_` is never held across `take_encode_hold_` (earmark: `pool.mutex`; plan; ledger:
  `VmmSpace::mu_`), nor across any hold's destruction. `pool.mutex` and `VmmSpace::mu_` are never nested in
  either order by the new code (`charge_standing` is called from `open` with no pool lock held, as today).

##### 9. The lane keep, re-keyed

`try_claim_stage:1137-1164` and `:1295-1331` keep their logic, keyed on `reservation.encode_hold.has_value()`
instead of `weights_done && !encode_refused`. The `encodes_ready` scan stays (Ready or Pending, allowed here,
not out of memory here). Since a held encode is never refused for room, the keep lasts from the mark until
the encode's host prep has run and its claim is made: milliseconds plus one pass. It applies to every
incoming stage, training included (the keep check is generic), which with the hold answers A3.

##### 10. Training and the other exemptions (A3)

- Memory: the hold's claim is in `execution_held_locked_`, so a training segment's `claim_execution`
  (`try_claim_stage` for `family == "train"`), every image job's claim and placement's `project_execution`
  see the encode's room as taken. A training segment that needs the whole card is refused while the hold
  exists and is claimed in the next pass after the encode ends (tenths of a second); the encode can no
  longer wait behind training.
- Lane: the keep (section 9) refuses a training stage that would take the card's last idle lane while an
  encode is held and not yet claimed.
- `accepts_training_job` (`:2410-2412`), `try_claim_stage:1207-1211`, `:1254`, `:1265`, `:1280`,
  `accepts_job_family:2503-2504, 2551, 2559` keep skipping weights_done rows: what those rules protect
  (lanes, video/image exclusion, family caps) is not what a weightless encode needs; its memory and its
  session are now the hold's. Comments at each site are updated to say so ("its memory is its encode hold").
- `image_family_excluded` (`:2655-2665`) counts only image rows; a video row is never image: unchanged.

##### 11. How many jobs may be in their encode on one card

At most `video_encoder_session_capacity(card)` (the pool's count, `main.cpp:2550-2573`): every job in its
encode holds an earmark or a leased session of that card, and the earmark refuses beyond the count. On
glucose's two cards and sucrose's that is 1. Across the burrow the boot check keeps the sum within
`[defaults] nvenc_max_sessions` (`main.cpp:2568`), under the GeForce per-system limit. The comment at
`main.cpp:2550-2554` is rewritten to say the count is also the number of jobs that may be in their encode on
the card.

##### 12. Placement of a held encode

`Scheduler::place` `plans_for` (`scheduler.cpp:688-705`): if `card.encode_hold_plan(stage.id())` returns a plan,
`plans_for` returns `{that plan}` for that card. `select_stage_resource_plan` gains a final parameter
`const std::shared_ptr<const std::string>& credited_execution = nullptr`, pushed into `completed` before the
first projection (`stage_resource_plan.cpp:972-976`): the hold's own claim is not counted against its own
plan, so the hold's card always projects a fit with no eviction. Callers: `scheduler.cpp:946`, `:1094` pass the
hold's execution when the card has one; `scheduler.cpp:260` and `gpu.cpp:1363/1377` pass nothing (the
latter is no longer reached by encodes).

##### 13. What is deleted

`EncodeRefusalNote`, `tried_for_room`, `claimed_here` (`gpu.cpp:1048-1074`, `:1357`, `:1548`, `:1552`);
`Gpu::note_encode_refused` and its declaration; `JobReservation::encode_refused`; the weights_done branch of
`reconcile_video_demand` (`scheduler_driver.cpp:647-658`) and `encoding_cards` (`:529`, `:844`);
`VideoEncoderPool::await_slot` and the null return of `acquire` (`video_encoder.cpp:1459-1479`, `:1516-1524`,
the ctor loop `:2224-2235` becomes one `acquire`); the ownerless `charge_standing`; the three hand-written
"claim, settle, claim" sequences; the hand-built job@attempt strings listed above; action 6.4 in the plan.

##### 14. Compatibility during the rollout

Engine-internal. The `weights_done` job_event and the welcome resync keep their shape and meaning ("holds no
slot here"); the bot needs no change, and a bot that predates `weights_done` ignores it as today. Burrows on
different versions differ only in whether a video's tail overlaps the next job. No INI key is added or
removed.

#### Step-by-step implementation plan

Each step is committed and pushed as written (repository rule); the build happens once at the end.

1. `include/foxburrow/job.hpp`: `job_attempt_key(std::string_view, std::uint64_t)`; convert every listed site
   (gpu.cpp, scheduler_driver.cpp, dispatcher.cpp, scheduler.cpp, train_stages.cpp).
2. `include/foxburrow/cuda_arena.hpp`: `Arena::claim_execution_settled`; convert `gpu.cpp:1456-1464`,
   `gpu.cpp:2101-2107`, `tensor_transfer.cpp:65-69`.
3. `vmm_space.hpp/.cpp`, `cuda_arena.hpp`: `charge_standing(bytes, owner, execution)` drawing from the claim's
   unspent external plan; delete the ownerless form.
4. `video_encoder.hpp/.cpp`: `NvencEarmark`, `earmark_video_encoder`, `release_video_encoder_earmark`;
   pool `earmarks`; `Impl::earmark`; `idle_locked_`/`holds_` and their five uses; `acquire` by earmark (no
   null return); `await_slot` and the ctor loop removed; `open` charges standing against the execution;
   `video_encoder_resource_plan` reads the current execution's earmark. Update the comment block at
   `:1097-1106`.
5. `gpu.hpp/.cpp`: `EncodeHold` (move-only RAII); `JobReservation::encode_hold`, `StageClaim::encode_hold`,
   `MemberLane::job`; `make_stage_claim_` (used by `try_claim_stage`, `claim_tag_stage`, the hold commit);
   `job_claimed_locked_` (four sites); `take_encode_hold_`, `reserve_encode`, `encode_hold_plan`,
   `retain_encode_holds`; `try_claim_stage`: A5 check, hold path, held-elsewhere refusal, inline hold,
   flag re-read at insertion, keep re-keyed; `release_stage_claim` releases `*claim.execution`;
   `release_job_reservation`, `mark_job_reservation_terminal`, `release_stage_claim` extract nodes and destroy
   them after the lock; deletions of section 13; comments at the exemption sites.
6. `gpus.hpp/.cpp`: `Gpus::card_holding_job(job, attempt)` (returns `Gpu*`).
7. `work_queue.cpp`: `on_stage_complete` per section 3 (needs `stage_bus_`, already a member).
8. `scheduler.cpp`, `stage_resource_plan.hpp/.cpp`: `plans_for` returns the hold plan; `credited_execution`.
9. `scheduler_driver.cpp`: delete the weights_done session-keep branch and `encoding_cards`; call
   `retain_encode_holds(live_keys)` beside `retain_training_misfits`.
10. `tests/video_encoder_check.cpp`: before each encode, claim an execution (`claim_execution_settled`) and
    an earmark under that owner, run inside its `ExecutionScope`, release both after; add the earmark cases of
    test T1 below.
11. `main.cpp:2550-2554` comment; `job.hpp:191-197` comment ("never cleared; enforced at the claim:
    Gpu::try_claim_stage refuses a weighted stage of such a job").
12. Plan file: mark 1.1 WRITTEN with the commits; remove 6.4 (replaced by A5's check).
13. Sonnet audit of all of it (background), fix every finding, then one build (`ninja -j16` in `build`, exit
    status checked), restart glucose, run the tests below.

#### Tests

All on glucose; each proves one point in seconds to minutes. No fault injection on a prod-serving burrow:
every test uses ordinary jobs and reads the log lines this design adds.

- **T1, earmark rules (seconds, `video_encoder_check`, GPU)**: with a card count of 1: earmark A (open) ->
  earmark B refused ("all 1 NVENC session(s) ... leased or earmarked"); encode A under its earmark; after it,
  earmark B at a smaller size -> reuse; earmark C refused while B is held; release B -> C reuses; an earmark
  at a larger size with one idle smaller session -> open, replaces; `close_idle` with no videos leaves an
  earmarked session open. Pass = every case as stated, and `[execution-fit]` for each encode shows external
  `peak <= planned`.
- **T2, one LTX video alone (about 30 s)**: log order `[encode-hold] action=take ... session=open|reuse` ->
  `[job-reservation] action=weights-done` -> `[encode-hold] action=commit` -> `[execution-fit]
  owner=encode:...` with no `[execution-overdraft]` -> `action=release reason=claim-ended` -> job Done.
  A second identical video then shows `session=reuse` and `external_mib` without surface or session bytes.
- **T3, overlap under load (minutes; this is plan item 4.2's "encode overlap under load")**: three H3 videos
  and two SDXL jobs queued together for glucose's 5090. Pass: each video's next job claims its first GPU stage
  after `action=take` and before that video's `action=release`; no `[starving]` line for any encode; no
  `NVENC has no free session`; the bot's ledger for glucose never counts more jobs than lanes (test bot log).
- **T4, cancel in the window (seconds)**: cancel an LTX video from the test bot right as its decode ends
  (cancel on the `weights_done` job_event). Pass: `[encode-hold] action=release reason=terminal`, and
  `/api/v1/vram` execution reservations list no `encode:` owner afterwards.
- **T5, refusal path (natural, read from T3's log)**: if any `[encode-hold] action=refused` appears, the same
  job shows no `weights-done` line, its encode takes an inline hold, and it finishes. If none appears in T3,
  this path is covered by T1's refusal cases.
- **T6, the A5 check (code reading in the audit)**: no weighted stage can reach a claim with weights_done in
  normal service; the audit confirms the throw is reachable only through a defect and that the message
  names stage and job.
- **Milestone**: the canonical testset once, at the end, with prod traffic alongside (plan Tier 4.2).

#### Risks

- **A hold leaks and strands memory.** Prevented by RAII ownership on every path (section 5) and detected by
  the per-pass sweep, which logs at error. T4 checks the cancel path.
- **The runner thread is delayed at completion by the hold's reclaim.** The hold is tens of MiB; reclaim runs
  only when the card is committed past it, and then evicts as any claim does. `[tick-slow]`-style timing is
  not on this path; the hold logs its own duration if it exceeds 250 ms (`[encode-hold] action=take ...
  took_ms=`), so a slow take is visible.
- **The overlap is lost more often than expected** (holds refused because the single session is still leased).
  Visible as `action=refused` lines; measured in T3. The cost is the pre-overlap behaviour, never a failure.
- **First session on a new card model**: its bytes are not forecast; the standing charge lowers the budget when
  measured, possibly leaving another claim briefly over budget (as today). Recorded at once; happens once per
  card model and cache.
- **acquire without an earmark throws**: any future caller of `VideoEncoderSession` outside an encode claim
  fails loudly at once (by design: the earmark is the admission). Only two callers exist; the check tool is
  converted in step 10.
- **Placement credit bug** (a hold's card projected as infeasible or another card preferred): the held-elsewhere
  refusal sends the encode to its hold's card in the same pass regardless; T2/T3 show the encode claimed on
  the hold's card.
- **Lock order**: no new nesting (section 8); the audit checks every new lock site against
  `arena-shadow-lock-order`.

#### Owner decisions

None. Every choice above is technical and follows the owner's 12-16 ruling and the requirements. The one
behaviour the owner may notice: when a video cannot take its hold (its card's NVENC session still busy with
the previous video's encode), it does not overlap and keeps its card until its encode is done, logged as
`[encode-hold] action=refused`.

## DESIGN 1.2 with 1.3 and 8.1: force budget per job, a withdrawn job charges nothing, the sdxl_load cancel line

**CORRECTION, OWNER 12-18 (binds over every "12 s" / "12000" below):** the budget figures are NOT changed by
this item. Premium 120 s and free 180 s, the bot's FoxSettings defaults (f98e9bed, 07-18; the engine's own
compiled premium default since 8177e9d3, 06-25), are correct as written and stay. The "12 s" in this design
came from `urgency_premium_budget_ms = 12000` in glucose's conf/foxburrow.ini, a stage-level tuning value
that reaches only jobs sent with no budget (the bot sends its own with every claim); I quoted it to the
owner as the premium budget, and the "12 total seconds" answer was to that misquote. So: the step that sets
the bot defaults to 12000 is STRUCK; step 0 (read prod's row) is done (no row on prod or test: the defaults
apply); tests T3 and T7 use the budget the test bot sends, or a test-DB row set low for the test only and
removed after; every "12 s" in the risks reads "the budget". What this item still does: the wait clock is
per JOB (total waiting, never running), one function sets tier, budget and queued_ms_ago on every claim
kind, and 1.3 and 8.1 as designed. Still to explain when it is built: glucose's log shows stages marked
urgent after about 12.5 s of waiting (`ltx_text_encode urgent (waited 12522ms)`); whether those were jobs
with no budget (the testsets) is to be read from the log before the code is written.


### Design: the force budget counted per job, waiting time only (plan items 1.2, 1.3, 8.1), 2026-12-18

This design includes searching every bit of code for duplication and correcting it.

STATUS: DESIGN COMPLETE, NOTHING BUILT. Items: 1.2 (list D.33b), 1.3 (list H), 8.1 of
`docs/plans/plan-missed-items-2026-12-18.md`. Engine `/home/makefoxbot/dev/foxburrow-cpp` at 79e067f7, bot
`/home/makefoxbot/dev/bot` as of 2026-12-18. Line numbers are from those trees.

#### Summary

- Today a stage's patience is counted from when THAT stage became ready (`scheduler.cpp:600-633`), so a job
  of n stages can wait n budgets in total without ever being forced. The owner ruled the budget is per JOB,
  total waiting only, running never counts ("It should be 12 total seconds").
- The design gives every job one wait clock (`JobWaitClock`), shared by all its stages and moved only by
  stage state transitions: it runs while the job has a stage Ready and none Assigned or Running, and never
  otherwise. It starts at the bot's figure for time already waited (`queued_ms_ago`), survives requeues and
  card moves (a requeued stage simply becomes Ready again), and freezes when the job ends.
- The scheduler reads one function (`stage_urgency`) in both places that read urgency today. Force works as it
  does now (sorted first, heat ignored, F1 time-to-progress pick, never refused while a card is feasible),
  but it is now monotone per job: once the job's waiting reaches its budget, every later stage is forced.
- The engine reports the attempt's waiting (`waited_ms`) on every terminal frame. The bot subtracts the time
  an earlier attempt spent being served, so its FORCED band and the `queued_ms_ago` it sends count waiting
  only. One bot function builds the scheduling fields for every claim kind; video and training lacked them.
- 1.3: a withdrawn job's failure (out of memory included) is its cancel. It gets no ladder, no eviction, no
  torch, no requeue and no health charge. Only a genuine card fault keeps the card's own fault path. 8.1:
  a withdrawn prep stage logs at info, naming its job, not at ERROR.

#### What the code does today

##### The urgency clock (item 1.2)

- `src/scheduler.cpp:600-606` `own_waiting_since`: a stage that follows others (inputs, `after` edges, or
  `wait_restarted()`) counts from `Stage::ready_since()`. A root stage counts from `job.timings().enqueued_at`,
  which `Job::set_enqueued_ms_ago` (`job.cpp:237-240`) back-dates by the bot's `queued_ms_ago`.
- `src/scheduler.cpp:608-633` `stage_waiting_since`: a composite (SDXL cohort, text-embed batch) takes its
  earliest live member's anchor.
- `Stage::ready_since_` is set by the first Ready (`stage_dag.cpp:31-39`). `Stage::restart_wait()`
  (`stage_dag.cpp:25-28`) resets it on an OOM requeue (`work_queue.cpp:824`). The result is per-stage
  patience, the 12-15 fix ("it shouldn't count UNTIL it actually GETS TO that stage", `scheduler.hpp:211-215`).
- The same wait is computed twice, separately:
  - `Scheduler::place` (`scheduler.cpp:684-687`) puts it in `Schedulable::wait_ms`, and `score_and_pick`
    turns it into urgency (`scheduler.cpp:1435`) with `stage.service_tier()` and `stage.urgency_budget_ms()`,
    which are copies stamped onto stages (`job.cpp:1301-1302`, `work_queue.cpp:270-271`,
    `train_stages.cpp:5720-5721`).
  - The driver's sort (`scheduler_driver.cpp:2453-2462`) computes it again from the job's tier and budget.
- The composite wrappers copy the tier (`stage_decomposers.cpp:985`, `job.cpp:859`) but not the budget. So a
  cohort's placement falls back to the INI budget (`scheduler.cpp:676` reads nullopt), while the driver's
  sort uses the member job's bot budget. The two disagree.
- What urgency does (`urgency.hpp`, `broker.hpp:82-107`): pressure rises linearly to `forcing_floor` exactly
  at the budget. `force` is the same as waited >= budget. Forced placement:
  1. is sorted first in the pass, after encodes and priority jobs (`scheduler_driver.cpp:2463`);
  2. runs `argmax_value` with `forced=true`, so heat is ignored (`scheduler.cpp:1453-1464`);
  3. is re-picked by the F0-F4 forced ladder on F1 time-to-progress (`scheduler.cpp:1479-1515`);
  4. is never refused while any card is feasible (the "FORCING CONSTRAINT").
  Before forcing, `bonus_ms` ranks the sort, and `wait_ms` forgives a card's layout dwell over a fixed
  `kLayoutStarveMs = 30000` (`scheduler.cpp:475, 506-518`).
- Budgets: the bot sends `urgency_budget_ms` on image claims only (`FoxBurrowWorker.cs:6366`). It comes from
  `UrgencyPremiumBudgetMs`/`UrgencyFreeBudgetMs`, compiled defaults 120000/180000 (`FoxSettings.cs:220-221`).
  The test DB has no row (read 12-18), so the test bot runs premium at 120 s. The engine INI's
  `urgency_premium_budget_ms = 12000`, `urgency_free_budget_ms = 180000` (`conf/foxburrow.ini:668-676`)
  apply only to a job without the field. Video claims (`BuildVideoParams`, `FoxBurrowWorker.cs:6219-6330`)
  and training claims (`FoxLoraTraining.ClaimParameters`) send neither `urgency_budget_ms` nor
  `queued_ms_ago`. Glucose's log shows forces at 12.5-25 s waits on prod traffic (12-16 20:19
  `ltx_text_encode urgent (waited 12522ms)`), so prod's settings row is very likely 12000. Step 0 confirms it.
- The bot's own clock: `DateQueued` is stamped on first entry and on unpause, and restamped when the slow lane
  ends (`FoxQueue.cs:426-445`). It is kept on a requeue after a failure (`FoxQueue.cs:1178-1182`, `:4312`;
  PLAN.md Q4: the user keeps their slot). It is restamped in memory by a bot restart (`EnqueueOldItems`,
  `FoxQueue.cs:1749`). It drives `queued_ms_ago` (three copies: `FoxBurrowWorker.cs:6375`, `:6878`, `:6898`)
  and the FORCED band (`FoxQueue.Dispatch.cs:52`). On a retry it counts the failed attempt's running time as
  waiting.
- Telemetry: `JobDone.queue_ms` (`work_queue.cpp:1097-1119`, `events.hpp:442`) is "submit to first stage
  start", sent as `queue_ms` on the done job_event (`http_server.cpp:8502, 8873`). The bot reads it nowhere
  (grep of `src/makefoxsrv` 12-18).

##### A withdrawn job's failure (item 1.3)

- `gpu_runner.cpp:1033-1053` `run_and_finish` (engine 73b329cd..ca2a78b4, 12-15) turns a non-c10
  `std::exception` on withdrawn work into `CancelledSignal`. It rethrows every `c10::Error` first. A CUDA OOM
  (`c10::OutOfMemoryError` from the arena, `cuda_allocator.cpp:612-619`) is a `c10::Error`, so a withdrawn
  job's OOM still runs the whole ladder at `gpu_runner.cpp:1175-1797`:
  1. the VRAM inventory and the hard teardown that unloads every unpinned tenant on the card (`:1250-1373`);
  2. the in-place retries (`:1395-1436`);
  3. the R2 torch, which kills peer jobs (`:1471-1547`);
  4. the requeue or capacity bounce (`:1650-1736`);
  5. `record_error()` (`:1740`) and `record_execution_failure` (`:1765`).
  `work_withdrawn` (`gpu_runner.cpp:137-143`) is asked once, before the ladder, and never again, so a cancel
  that lands during the ladder still lets it torch and requeue.
- `work_withdrawn` covers Cancelled (the bot's cancel) and Failed (the job failed elsewhere, or a torch or
  preempt killed it).

##### The ERROR line for a cancelled prep (item 8.1)

- Found on glucose:
  ```
  [13:56:49.764] [info] [cancel] received for job 35364998 — marked Cancelled, ...
  [13:56:51.664] [error] bake-prep stage sdxl_load failed: stage cancelled
  ```
- The bot's `cancel` frame (`FoxBurrowWorker.cs:5749`) marks the job Cancelled while its SDXL load runs on a
  CPU lane. That frame comes from the user's cancel, from `FinishErrorAsync` abandoning an attempt
  (`FoxQueue.cs:3641`), or from a worker removed during promotion (`FoxBurrowWorker.cs:7100`).
  `PreparedSdxlModel::prepare` (`prepared_sdxl_model.cpp:185-189`) or `Dispatcher` `require_live`
  (`dispatcher.cpp:1079-1083`) throws `CancelledSignal` ("stage cancelled"). `run_prep_on_cpu`'s
  `catch (const std::exception&)` (`scheduler_driver.cpp:3246-3250`) logs it at ERROR, without the job id,
  and calls `on_stage_failed`, which does nothing for a terminal stage (`work_queue.cpp:864-871`).
- The same text also appears for a job that turned Failed because another of its stages failed; that
  failure is logged where it happens. On maltose the 259 lines have the same shape. Their causes are
  attributable once the new line names the job (test T6).

#### Owner rulings that bind this item

- "Yes, your suggestion is good on item 7. It should be 12 total seconds." (owner, 2026-12-18 13:10, session
  63c5b533). The suggestion it accepted (13:08): "count per job, but only time spent actually waiting, never
  time spent running. That keeps the 12-15 fix and closes the gap, so '12 seconds' means what a premium user
  would expect it to mean." Recorded in the plan (`plan-missed-items-2026-12-18.md:148-155`): "A job's waiting
  time is the sum of the time its stages spent ready and unplaced, never the time a stage spent running ...
  A stage is forced when its job's total waiting reaches the budget the bot sends (premium 120 s, free 180 s: see the
    12-18 correction at the head of DESIGN 1.2). Research pass
  (web and code: how the escalation reads the wait, fused cohorts, requeues)".
- 12-16: "it shouldn't count UNTIL it actually GETS TO that stage" (`scheduler.hpp:211`): the 12-15 incident
  (an LTX decode charged its DiT's 57 s run as waiting) must not come back.
- 1.3: "If a job is being cancelled we don't really care what happens to it. The card should just be cleaned
  up and returned to normal ops." (plan `:198-201`).
- 8.1: "a cancelled stage is not an error. Find what cancels it and log it for what it is" (plan `:481-482`).
- Hold budget, 2026-09-03 (memory `scheduler-owner-rulings`): "~8s TOTAL per job lifetime, never per
  appearance; cumulative ledger, re-arms cannot extend it". This is the same principle, ruled before.
- No waiting after acceptance, and residency never prevents work (memory `no-waiting-after-acceptance`):
  forcing is the mechanism by which a waiting job overrides retention. Admin jobs get no scheduling
  privilege (`admin-no-scheduling-privilege`): the clock and the budget are the same for admins; only the
  tier (premium or free) and the bot-sent budget differ.
- Free slow lane (`free-slow-lane-design`): its hold is deliberate and is not the fleet keeping the user
  waiting. Today it never reaches the engine (`DateQueued` is restamped at release). That stays.
- One job per lane and video exclusivity (`job-control-one-job-per-lane`, REQUIREMENTS 33, 37): force never
  overrides them. The "feasible" set is still gated.
- Scheduler redesign PARKED (`todo-scheduler-redesign`): this stays inside today's scheduler. No fleet
  timeline, no cross-burrow move.
- Slow jobs are bugs (`slow-jobs-are-bugs`); seconds count (`seconds-count-always-forward`).
- REQUIREMENTS 19 (telemetry separates waiting from computation), 25 (no env tunables), 26 (replace obsolete
  code completely). The brief: no silent fallback, no magic values, unused code removed.

#### Research

- **Aging** ([Wikipedia: Aging (scheduling)](https://en.wikipedia.org/wiki/Aging_(scheduling))): "Aging is
  used to gradually increase the priority of a task, based on its waiting time in the ready queue." The
  measure is time in the ready queue, not time since arrival. That is the definition used here, applied to
  the job.
- **Least slack time / laxity** ([Wikipedia: Least slack time
  scheduling](https://en.wikipedia.org/wiki/Least_slack_time_scheduling)): laxity is the deadline minus the
  remaining computation. Running reduces remaining work, so it does not consume slack the way waiting does.
  This supports "running never counts": only waiting consumes the budget. A full LST scheduler would need
  each job's remaining work predicted across cards, which is the parked fleet-timeline redesign. It is not
  adopted.
- **Cumulative versus per-step deadlines**, "Tokens in the Bank" ([arXiv
  2612.10091](https://arxiv.org/abs/2612.10091), Dec 2026): per-step deadlines measured from the previous
  step "discard the slack a request accumulates", and a running cumulative schedule from the start keeps
  it. Our per-stage clock fails the same way in the other direction: each stage gets a fresh budget, so the
  job's lateness is forgotten at every stage boundary. A per-job cumulative ledger fixes it.
- **vLLM metrics** ([v1 metrics design](https://docs.vllm.ai/en/v0.9.2/design/v1/metrics.html)): the queue
  interval is "between QUEUED and most recent SCHEDULED", and a preempted request goes back to WAITING. Read
  that way, the queue interval includes running time before a preemption. Our owner's rule is stricter, so
  the requirement wins: an attempt's or stage's running time before a requeue is never waiting.
- **Kubernetes** (KEP-3521, [Pod Scheduling Readiness](https://www.kubernetes.dev/resources/keps/3521/)):
  `pod_scheduling_sli_duration_seconds` "excludes the time spent during PreEnqueue", where scheduling gates
  hold the pod. A deliberate hold is not counted against the scheduling SLI. Our slow lane is the same case.
  The scheduling queue's activeQ, backoffQ and unschedulable pool ([scheduling
  framework](https://kubernetes.io/docs/concepts/scheduling-eviction/scheduling-framework/)) keep a pod's
  attempts as one queued item across retries: one clock per item, not per attempt.
- **Clockwork** (OSDI 2020, [paper](https://www.usenix.org/conference/osdi20/presentation/gujarati)) and
  **Shepherd** (NSDI 2023, [paper](https://www.usenix.org/conference/nsdi23/presentation/zhang-hong)): both
  hold a deadline per request from arrival and act on predicted execution times. Shepherd shows that
  preemption is needed for guaranteed goodput. Both give one deadline per request, not per operator. Neither
  excludes service time from the deadline, because a request there is one execution. Our jobs are DAGs of
  stages that run minutes apart, and the owner excludes running, so their absolute deadline is not adopted.
  Their per-request (here per-job) granularity is adopted.
- **Multi-stage pipelines** (InferLine, [arXiv 1812.01776](https://arxiv.org/pdf/1812.01776v1.pdf)): an
  end-to-end SLO is planned over the whole pipeline, and per-stage budgets are a provisioning tool, not the
  user's promise. Here the user's promise is end to end (per job), which matches the ruling.
- **Fork-join accounting** (reasoning, standard in queueing): a job's response time splits into time with at
  least one task in service and time with none. Splitting "waiting" this way never counts a second
  concurrent wait twice, and never counts waiting that overlaps the job's own service. That is the
  definition chosen below.

Where these and the requirements differ: the requirement wins. Running never counts, even though vLLM's
interval and Clockwork's deadline include it. Bot queue time counts, as K8s counts the queue but not gates.

#### The duplication search

Searched in both repositories: every computation of a job or stage wait, every urgency or budget read,
every place the bot computes a wait or sends one, and every withdrawn or cancel classification on the
failure paths.

| # | Found (file:line) | What the design does |
|---|---|---|
| D1 | `scheduler.cpp:600-633` `own_waiting_since`, `stage_waiting_since`; `scheduler.hpp:211-215` | Replaced by `stage_urgency` (one function, per-job clock) |
| D2 | Wait and urgency computed twice: `scheduler.cpp:684-687` + `:1435`, and `scheduler_driver.cpp:2453-2462` | Both call `stage_urgency`; the driver computes keys once per pass, not per comparison |
| D3 | Tier and budget copied onto stages: `stage.hpp:107-111, 428-429`; `job.cpp:1301-1302`; `work_queue.cpp:270-271`; `train_stages.cpp:5720-5721`; `stage_decomposers.cpp:985`; `job.cpp:859` | Copies deleted; `stage_urgency` reads the owning job's `scheduling_snapshot()` (fixes the cohort budget mismatch) |
| D4 | `Stage::ready_since_`, `restarted_`, `restart_wait()`, `wait_restarted()`: `stage.hpp:290-299, 438-439`; `stage_dag.cpp:25-40`; `work_queue.cpp:824` | Deleted; the clock gets the transitions instead |
| D5 | `JobTimings::enqueued_at`, `Job::set_enqueued_ms_ago`: `job.hpp:101-104, 222-226`; `job.cpp:100-102, 237-240`; comments `work_queue.cpp:118-121, 136` | Deleted; `JobWaitClock::set_waited_before` |
| D6 | Claim field parsing in three copies: `http_server.cpp:2467-2476` (WS generate), `:3325-3334` (train/other kinds), `:6958-6960` (REST, tier only) | One helper `read_scheduling_fields(q, job, default_tier)` used by all three |
| D7 | `JobDone.queue_ms`/`exec_ms` (`events.hpp:442`, `work_queue.cpp:1097-1119, 1143-1148`), `[rtt]` line | Replaced by the clock's figures: queue = waited here, exec = served |
| D8 | Two urgency models in `urgency.hpp`: `UrgencyParams`, `two_phase_urgency`, `urgency_premium()`, `urgency_free()` (`:25-59`), `BrokerConfig::urgency` (`broker.hpp:35`), plus unused `UrgencyClassConsts::k_soft`, `UrgencyModel::force_imminent`, `UrgencyInput` fields and `Lifecycle::InFlight/Reclaim`, `job_value_ms` (`value_scorer.hpp:73`) | Deleted (no caller: grep 12-18; re-grep before deleting) |
| D9 | At-rest refusal budget reads the premium budget by calling `urgency(refused_ms, Premium).force` (`scheduler.cpp:1617`); stale comment `:1589-1596` | `refused_ms >= broker_instance().config().urgency_premium.budget`, comment fixed; it stays a per-stage refusal clock (another purpose, kept) |
| D10 | Layout dwell forgiveness on fixed `kLayoutStarveMs = 30000` (`scheduler.cpp:475, 506-518`) | Forgiven by the job's own urgency fraction, so it is fully forgiven when the job is forced |
| D11 | `[starving]` 20 s log in two copies (`scheduler_driver.cpp:2971-2979`, `:3086-3093`) | One helper `log_starving(item, stage, reason_text)`, adding the job's waited and budget |
| D12 | Withdrawn tests: `gpu_runner.cpp:1047-1048` (once, non-c10 only), none in the ladder; prep path none (`scheduler_driver.cpp:3246`) | One classifier `withdrawn_failure()` in `gpu_runner.cpp`, also used by the prep path |
| D13 | Bot `queued_ms_ago` in three copies (`FoxBurrowWorker.cs:6375, 6878, 6898`), missing for video and training; `urgency_budget_ms` in three (`:6366, 6877, 6897`); `tier` in four (`:6268, 6355, 6896`, `FoxLLMTextEmbeddings.cs:229`) | One `ApplySchedulingFields(params, q, now)` in `SendClaim`, for every kind |
| D14 | Bot wait-as-age: `FoxQueue.Dispatch.cs:52` (FORCED band), `FoxQueue.cs:5082` (monitor `WaitOf`) | `FoxQueue.WaitedMs(now)` |
| D15 | Stale budget comments: `FoxSettings.cs:212-221`; `FoxBurrowWorker.cs:6358-6366` ("until foxburrow-cpp honours"); `urgency.hpp:5-9, 79-82`; `broker.hpp:80-81`; `job.hpp:120-123`; `http_server.cpp:2467-2468, 3323`; `conf/foxburrow.ini:668-676` | Rewritten to the per-job rule |

Similar clocks found and deliberately kept, because each serves a different purpose:
- `ReadyPool` `enqueued_at` (`ready_pool.hpp:31, 62, 232`): the staleness reaper and the cohort window
  (`scheduler_driver.cpp:2686`).
- `at_rest_refused_ms` (D9).
- The stall watchdog on `submitted_at`.
- The bot's `WaitingSince` (the "Took" line, `FoxQueue.cs:258-260`), `FoxColdWait.HeldMs` (its own backstop),
  `FoxPlacement`'s judged-unplaceable clock, and the position score `GetDispatchScore`
  (`FoxQueueScheduler.cs:773`, queue position by `DateQueued`, Q4 slot).
None of these decides forcing.

#### Alternatives considered and why each lost

1. **Sum each stage's Ready time (literal "sum").** Two stages ready at once (an SDXL text encode beside its
   CPU load, LTX image and text encodes) would count each second twice, so 12 s of budget would run out in
   6 s of the user's time. Also, a stage ready behind its own job's running stage (a video's second encoder
   waiting for the one lane its job holds) would count the job's own running as waiting. That is the 12-15
   failure in a new form. Lost.
2. **Union of Ready intervals (any stage ready).** No double counting, but it still counts waits that
   overlap the job's own service (case above). Lost to the chosen rule, which is the union minus the time
   the job is being served.
3. **Keep per-stage clocks and add a per-job cap.** Two clocks for one promise, and the per-stage one is
   the defect. Lost.
4. **Absolute deadline from arrival (Clockwork style).** Counts running, against the ruling. Lost.
5. **The bot shifts `DateQueued` forward by served time instead of a separate figure.** One field, but it
   moves a retried job back in FIFO, against PLAN.md Q4 ("re-queue on worker failure must NOT punish the
   user with a back-of-line position", `FoxQueue.cs:1178-1182`). Lost. Ordering stays on `DateQueued`.
6. **Persist the bot's served time in a new column.** Not needed: the figure is relative to the in-memory
   `DateQueued` anchor, which a bot restart restamps (`EnqueueOldItems`). Both reset together, so a column
   would store a figure whose anchor is gone. Lost (and it would need a prod schema step).
7. **Clock ticks while stage is Ready, even while plans build.** Chosen, not lost. Counting plan building
   as waiting is right for the user's promise; item 2.4 removes the cold cost.
8. **For 1.3, skip the ladder for withdrawn work even on card faults.** A sticky context or hardware fault
   is the card's state, not the job's. Ignoring it leaves a poisoned card online for the next job, the
   opposite of "returned to normal ops". Lost. Faults keep the offline gate, but no retry or requeue.

#### The design

##### 1. Definition of waiting (engine)

A job is WAITING at an instant if and only if:
- at least one of its admitted stages is Ready (inputs satisfied, not yet claimed by a GPU lane or a CPU
  prep lane), or the job is submitted and not yet decomposed; and
- none of its stages is Assigned or Running (GPU or CPU).

Its waited time is the bot's figure for time already waited before this claim (`queued_ms_ago`, W0) plus
the measure of the WAITING instants since submit, frozen when the job turns terminal.

What counts, and why:
- **Queued before admission.** Two parts:
  - In the bot: through W0. The free slow lane never reaches the engine; `DateQueued` restarts at release.
  - Submit to decomposition: an admission token, below.
- **A ready stage not yet claimed**, for any cause: no lane free, the job-control lane gates, video
  exclusivity, a busy-card "wait rather than stream" (`scheduler.cpp:191-291`), plans still building, an SDXL
  cohort window, a priority job holding lanes.
- **A stage requeued after an OOM, a refusal or a rolled-back claim.** It is Ready again, so it counts
  again. The run before the requeue does not.
- **A prep (CPU load) Ready behind a full load lane or a host-memory deferral**, when no stage of its job is
  being served.

What never counts:
- A stage Running or Assigned, GPU or CPU: running, loading its own model, baking, encoding.
- A stage Pending on its own job's earlier stage. If that earlier stage runs, the job is served. If it is
  itself Ready, its wait is counted once.
- Any instant at which some stage of the job is being served, even with another ready. The job is
  progressing; that wait starts counting the moment service stops.
- The bot's slow-lane hold and any pause or content-warning hold (bot side, `DateQueued` null or restamped).

Sequential pipelines (all families today, apart from the parallel encoders) get exactly "the sum of the
time its stages spent ready and unplaced", as the plan says. Where stages overlap, the rule gives the
user's own waiting time, which is what "12 total seconds" promises.

##### 2. `JobWaitClock` (engine; new file pair `include/foxburrow/job_wait_clock.hpp`, `src/job_wait_clock.cpp`)

```cpp
class JobWaitClock {
public:
    using clock = std::chrono::steady_clock;
    explicit JobWaitClock(clock::time_point submitted);      // starts WAITING: one admission token
    void set_waited_before(std::chrono::milliseconds w0);    // at submit, before the job is published
    void on_transition(StageState from, StageState to, clock::time_point now);
    void admitted(clock::time_point now);                    // after admit_stage_dag readied the roots
    void freeze(clock::time_point now);                      // job terminal; idempotent
    std::chrono::milliseconds waited(clock::time_point now) const;       // W0 + here
    std::chrono::milliseconds waited_here(clock::time_point now) const;  // this attempt, W0 excluded
    std::chrono::milliseconds served(clock::time_point now) const;       // Assigned/Running union, this attempt
private:
    void settle_locked(clock::time_point now);   // close/open intervals when the predicate flips
    mutable std::mutex mu_;                      // leaf lock: calls nothing while held
    int ready_ = 1;                              // the admission token counts as one ready unit
    int serving_ = 0;
    bool frozen_ = false;
    clock::time_point since_;                    // start of the current waiting or serving interval
    clock::duration waited_{}, served_{};
    std::chrono::milliseconds before_{0};
};
```

- **The state predicate** `waiting = !frozen_ && ready_ > 0 && serving_ == 0`, and `serving = !frozen_ &&
  serving_ > 0`. Each mutator first adds `now - since_` to the interval that was open (`waited_` or
  `served_`), applies its change, then sets `since_ = now`. Readers add the open interval without mutating.
  `now` is a parameter, so the logic is testable with a fake clock (test T1). Production passes
  `steady_clock::now()`.
- **`on_transition(from, to)`.** `ready_ += (to == Ready) - (from == Ready)`, `serving_ += is_serving(to) -
  is_serving(from)`, where serving means Assigned or Running. A negative count is a logic error: it throws
  `std::logic_error` in the transition's caller, which the runner and driver nets log. That can only
  happen through a bug; the counts are exact by construction (one call per successful CAS).
- **Freeze.** `freeze` closes the open interval and makes every later call a no-op, so lingering stage
  records (kept for metadata TTL) never move a finished job's figure.
- **Ownership.** `Job` owns `std::shared_ptr<JobWaitClock> wait_clock_`, made in the `Job` constructor from
  `submitted_at`. `Stage` holds a copy (`std::shared_ptr<JobWaitClock> wait_clock_`), so a stage record that
  outlives the job's map entry stays safe.

##### 3. Wiring the transitions

- **`Stage::set_state`** (`stage_dag.cpp:31-50`). After the successful `compare_exchange_weak(cur, s)`, if
  `wait_clock_` is set, call `wait_clock_->on_transition(cur, s, steady_clock::now())`. This is the only
  place stage state changes: grep finds no other write of `state_`, and all 85 `Stage` subclasses inherit
  it. The `ready_since_` CAS block is deleted (D4).
- **`Stage::attach_wait_clock(std::shared_ptr<JobWaitClock>)`.** Throws `std::logic_error` unless the
  stage is Pending, so a stage can never join a clock mid-life with a count the clock did not see.
  `WorkQueue::admit_stage_dag` (`work_queue.cpp:257-334`) attaches the job's clock to every stage before
  the root-marking loop (`:327-333`), then calls `job.wait_clock().admitted(now)` after the roots are Ready.
  `admit_stage_dag` is the only admission path; training segments come through `decompose`
  (`train_stages.cpp:5717-5723`).
- **Composite wrappers** (`SdxlDenoiseComposite`, `TextEmbedComposite`) get no clock. Their members carry
  their own jobs' clocks and move through `assign_stage_cohort` and `start_stage_cohort`, which use member
  `set_state`. A wrapper's own Ready and Running therefore never double-count, and an abandoned wrapper can
  never leave a clock running.
- **`Job::set_state`** to Done, Failed or Cancelled calls `wait_clock_->freeze(now)`. Decomposition failure
  (`scheduler_driver.cpp:383-385` → `on_job_failed`) freezes through the same door, so the admission token
  never leaks.
- **Refloat** (a re-submit of a live job id, `work_queue.cpp:127-148`): the original job and its clock
  survive; the fresh job and its clock are dropped. The old comment about not re-anchoring `enqueued_at`
  goes with D5. Nothing needs re-anchoring, because the clock lives on the surviving job.
- **OOM requeue** (`WorkQueue::requeue_stage`): Running → Ready through `set_state`. The run stops counting
  as served and the wait resumes. `restart_wait()` is deleted. Moving to another card is just this: the
  stage was Ready, then Assigned on the new lane. A card going offline cancels the stages and the bot
  re-claims; that is a new attempt with a new W0 (section 6).

##### 4. The scheduler reads it

```cpp
struct StageUrgency {
    Urgency urgency;        // force, bonus_ms, phase: from the broker
    double  waited_ms = 0;  // the governing job's waited()
    double  budget_ms = 0;  // its effective budget (bot's, else this daemon's tier budget)
    std::string job_id;     // the job whose clock governs (a composite's most urgent member's)
};
StageUrgency stage_urgency(const Stage& stage, const Job& job, std::chrono::steady_clock::time_point now);
```

- This is declared in `scheduler.hpp` and replaces `stage_waiting_since` (D1). A plain stage uses
  `job.wait_clock().waited(now)` and `job.scheduling_snapshot()`'s tier and budget, through `Broker::urgency`.
  A composite computes this for each live member by its own current job (`get_job_for_stage`, as today).
  `force` is the OR of the members', and `bonus_ms` and `waited_ms` take the members' maximum; `job_id` and
  `budget_ms` are the member that forces first (the largest `waited_ms / budget_ms`).
- `Broker` gets `double budget_ms(ServiceTier, std::optional<double> override) const`. It is the same
  selection `urgency()` makes today, factored out so that the log, the layout dwell and D9 read the same
  figure.
- **`Schedulable`.** `wait_ms`, `tier` and `urgency_budget_ms` are replaced by `StageUrgency urgency`.
  `score_and_pick` uses `sch.urgency.urgency` and no longer recomputes it (D2).
  `layout_dwell_penalty_ms(gpu, fam, const StageUrgency&)` forgives by `1 - min(1, waited/budget)`
  (D10; `kLayoutStarveMs` deleted). The `[force]` line prints `job=<id> waited=<ms> of budget=<ms>`.
- **The driver's sort.** Before `stable_sort`, it builds one key per pending item: (encode, priority,
  force, bonus + waited), from `stage_urgency(..., now)` with one `now` for the pass. It then sorts on the
  keys. Today `get_job_for_stage` and `Broker::urgency` run inside the comparator, O(n log n) times per pass.
- **Budget spent, once per job.** The first time a job's `stage_urgency` reports `force`, the scheduler logs
  one info line: `[urgency] job=<id> spent its budget: waited <w> ms of <b> ms (tier <t>; stage <op>)`. The
  latch is an `std::atomic<bool>` on the clock (`exchange(true)`), so concurrent passes cannot log twice.
  This is the evidence line for tests and for the slow-job monitor.

##### 5. What force does when the budget is spent

Force is unchanged in kind. It changes in that it is now monotone per job, because the clock never runs
backward:
1. The job's stages sort first in every pass, after finished-video encodes and priority jobs, as today.
2. `value()` ignores heat (retention yields: `no-waiting-after-acceptance`).
3. The forced ladder picks the card with the least F1 time to progress (eviction + transfer + queue + its
   own run; the 12-15 fix keeps the slower card from winning).
4. A stage is never refused while any card is feasible.
5. The layout dwell is fully forgiven.

Every later stage of the job is forced from the moment it is Ready.

Force still never overrides the lane gates, video exclusivity, family slots, bans or the tagger seat. Those
define "feasible". Taking a lane another job holds would break REQUIREMENTS 33 and 37 and the job-control
rule. A job past its budget that still finds no feasible card stays Ready, and its clock keeps running. The
`[starving]` line then shows the job's waited time and budget. Handing such a job back to the bot is item
7.7(a). This clock gives that item its measure, and nothing here pre-empts its design.

##### 6. Reporting and the bot's view

**Engine to bot.**
- Every terminal delivery carries `waited_ms`: this attempt's `waited_here()` at freeze, an integer, W0
  excluded. It goes on:
  - the `result_ready` meta in all three cases, ok, failed and cancelled (`http_server.cpp:2147-2195`);
  - the terminal `job_event` frames: done through `frame_for`, failed in the hand-built frame
    (`:8916-8925`), and cancelled;
  - the terminal outbox record (`TerminalRecord`, `:364-368`, and its serialisation).
- `job_event`'s `queue_ms` and `exec_ms` become `waited_ms` and `served_ms` (D7). No reader exists in the
  bot, so the rename is free. The `[rtt]` line prints `waited=` and `served=` from the clock, which meets
  REQUIREMENTS 19 better than "submit to first start".

**Bot** (`src/makefoxsrv/cs`). The figure is relative to `DateQueued`:
- `FoxQueue` gets `private long _servedMs` ("time since `DateQueued` that this job spent with a burrow
  serving it rather than waiting"), plus the current attempt's `_attemptEpoch`, `_attemptSentAt` and
  `_attemptWaitedMs` (long?).
- The `DateQueued` setter (`FoxQueue.cs:242-251`) resets `_servedMs = 0` on every assignment. Every
  assignment is a new anchor: a fresh enqueue, an unpause, the end of the slow lane, the restart restamp. A
  requeue that keeps the slot does not assign. No persistence is needed: the anchor is restamped in memory
  by a restart, so both reset together (alternative 6).
- `internal long WaitedMs(DateTime now) => DateQueued is DateTime d ? Math.Max(0, (long)(now -
  d).TotalMilliseconds - _servedMs) : 0;`
- `internal void NoteAttemptSent(Epoch epoch, DateTime now)` is called in `SendClaim`
  (`FoxBurrowWorker.cs:6642`) as the envelope is built. `internal void NoteAttemptWaited(Epoch epoch, long
  ms)` is called wherever a terminal for this job arrives with a matching epoch: `OnResultReady` (reads
  `epoch_gen`/`epoch_seq` and `waited_ms`), the terminal outbox handler (`FoxBurrowWorker.cs:4681-4800`) and
  the failed `job_event`.
- In `FinishErrorAsync`, on the requeue branch, just before `Enqueue(this, preserveQueuePosition: true)`
  (`FoxQueue.cs:4312`):
  1. `span = now - _attemptSentAt`.
  2. If `_attemptWaitedMs` is known, add `max(0, span - waited)` to `_servedMs`.
  3. If not (a burrow lost mid-attempt, an old engine), add nothing, so the whole attempt counts as waiting
     (today's behaviour, never fewer forces). Log one line, not silently: `[wait] job <id> attempt <epoch>:
     no waited_ms from burrow <n>; its <span> ms counted as waiting`.
  4. Clear the attempt fields.
- **One scheduling-fields function** (D13), `ApplySchedulingFields(JsonObject p, FoxQueue q, DateTime now)`,
  is called in `SendClaim` for every kind after `paramsObj` is built:
  - `tier`: today's rule, premium or free by access level. TRAIN keeps "free", the engine's default today.
  - `urgency_budget_ms`: by tier from `UrgencyPremiumBudgetMs`/`UrgencyFreeBudgetMs`; for TRAIN, the
    training budgets `DispatchBudgets()` already defines (`FoxQueue.Dispatch.cs:21-25`), so engine and bot
    use one figure. An embed that a reply waits on keeps 1, as today, set by the caller before the call; the
    function does not overwrite a budget already present.
  - `queued_ms_ago = q.WaitedMs(now)`. The wire name is kept: old engines read it as "already waited",
    which it is.
  The three inline copies and `FoxLLMTextEmbeddings.cs:229`'s tier go; video and training gain the fields.
- `DispatchRank` (`FoxQueue.Dispatch.cs:52`) and the monitor's `WaitOf` (`FoxQueue.cs:5082`) use
  `WaitedMs(now)`. Ordering (`ThenBy(DateQueued)`) and the position score stay on `DateQueued` (Q4).
- **`FoxPlacement`**: unchanged. It reads no wait clock (grep 12-18). Its eligibility rules do not depend on
  urgency.
- **Free slow lane**: unchanged. The hold sets `DateQueued` null and the release stamps it, so the hold is
  never in `WaitedMs` and never reaches the engine.
- **Budget defaults**: `FoxSettings.cs` defaults become 12000 (premium) and 180000 (free), the owner's stated
  figures, after step 0 confirms prod's row. The stale comments go (D15).

##### 7. Item 1.3: a withdrawn job's failure (engine, `src/gpu_runner.cpp`)

A classifier, beside `work_withdrawn`:

```cpp
enum class WithdrawnFailure { NotWithdrawn, Cancel, CardFault };
WithdrawnFailure withdrawn_failure(const Stage* work, const std::string& what) {
    if (!work || !work_withdrawn(*work)) return WithdrawnFailure::NotWithdrawn;
    if (dead_card_text(what) || foxburrow::is_sticky_gpu_fault(what)
        || foxburrow::classify_error(what) == foxburrow::ErrorClass::GpuFault
        || (cuda_failure_text(what) && !is_oom_text(what)))
        return WithdrawnFailure::CardFault;
    return WithdrawnFailure::Cancel;   // OOM, byte-gate, capacity, validation, preparation unwound, anything else
}
```

- **OOM text.** `is_oom` (`:1073-1092`) becomes the free function `is_oom_text(const std::string&)` used by
  both. `CUBLAS_STATUS_ALLOC_FAILED` and `CUDNN_STATUS_ALLOC_FAILED` are OOM-class and match
  `cuda_failure_text` too, so the `!is_oom_text` clause keeps them as Cancel.
- **`run_and_finish`** catches `c10::Error` and `std::exception` alike (one handler on `std::exception`;
  `c10::Error` derives from it). `NotWithdrawn` rethrows. `Cancel` logs `[gpu-N] stage <op> of withdrawn job
  <id> (<Cancelled|Failed>) ended with "<head of text>": taken as its cancel` at info, then throws
  `CancelledSignal`. `CardFault` rethrows to the fault path with the flag below. The head is cut at the
  first newline, so a c10 backtrace never lands in an info line.
- **The ladder's catch** computes `withdrawn_now()` (a lambda over `withdrawn_failure(w, cls_msg)`) at the
  top and again before each rung:
  1. before the inventory and hard teardown;
  2. before the in-place retry;
  3. before the torch request;
  4. before the requeue and capacity bounce.
  `Cancel` at any check sets `cancelled_in_retry = true` and leaves the ladder. That makes the existing
  gates skip the torch and the terminal block, so there is no requeue, no `fail_execution_members`, no
  `record_error`, no `record_execution_failure` and no torch. The original catch already proves this flag
  safe (`:1550`).
- **A withdrawn `CardFault`** skips the inventory, the teardown, the retries, the torch and the requeue. It
  runs only the card-health tail: `record_error()`, `record_execution_failure(cls_msg)` and the offline gate
  (`:1740-1797`). The card did fault, and the next job must not get a poisoned card. That is what "returned
  to normal ops" requires.
- **Clean up.** The outer `catch (const CancelledSignal&)` (`:1094-1121`) clears the stage's or members'
  input caches (`clear_input_cache`, idempotent with `WorkQueue::cancel`'s own at `work_queue.cpp:247`). A
  cancel converted after the inner run's handler (`:893-918`) otherwise keeps its retry cache until reap.
  The claim, the lane and the torch grant are released by the per-iteration tail, as today.
- Behaviour for live (not withdrawn) jobs is unchanged.

##### 8. Item 8.1: a withdrawn prep logs as what it is (`src/scheduler_driver.cpp` `run_prep_on_cpu`)

- A new `catch (const CancelledSignal&)` comes before `catch (const std::exception& e)` (`:3246`). It logs at
  info: `[prep] stage <id> (<op>, job <job>) ended: its job was withdrawn (<state>)`. Here `<state>` is
  `Cancelled` (the bot's cancel frame), or `Failed: <job error head>` when another stage's failure ended the
  job. It does not call `on_stage_failed`, which is a no-op on a terminal stage anyway.
- In the `std::exception` handler, `withdrawn_failure(s.get(), e.what()) != NotWithdrawn` logs the same
  info line with the text, because a prep touches no card. Otherwise it keeps the ERROR line, now with the
  stage id and job id: `bake-prep stage <op> (<id>, job <job>) failed: <text>`.
- `withdrawn_failure` and `work_withdrawn` move from `gpu_runner.cpp`'s anonymous namespace to
  `include/foxburrow/stage_failure.hpp` / `src/stage_failure.cpp`, with `cuda_failure_text`,
  `dead_card_text` and `is_oom_text`, so both callers share one copy.

##### 9. Locking and ordering

- **Lock order.** `JobWaitClock::mu_` is a leaf. It is taken inside `Stage::set_state` (which callers invoke
  with or without `WorkQueue::mu_`), inside `Job::set_state` (under `Job::mu_` or not), and by readers in
  `place()` and the driver's key build. It calls nothing while held, so it adds no edge to any lock order.
- **Stage CAS versus clock update.** The stage CAS and the clock update are two steps. A reader between them
  sees the clock a few microseconds behind the stage. That is harmless: the figure is read for a decision
  that tolerates far more, and the counts are exact once both steps finish.
- **Composite readers.** `stage_urgency` on a composite takes each member's job via `get_job_for_stage`
  (`WorkQueue::mu_`), then that job's clock. That is the same order as today's `stage_waiting_since`.

##### 10. Wire compatibility during a rollout

| Engine | Bot | Result |
|---|---|---|
| new | old | `queued_ms_ago` = `DateQueued` age, as today: W0 counts an earlier attempt's run (retries only). `waited_ms` is ignored (`TryGetProperty`). Video and training claims still use the INI budget. Correct otherwise. |
| old | new | `waited_ms` is absent, so the bot logs and counts the attempt as waiting (today's behaviour). Video and training claims gain `urgency_budget_ms` and `queued_ms_ago`, which old engines already read: video gets the bot's budget and W0, as images do today. |
| new | new | Full design. |

Rollout order: the engine on glucose first, then the bot on test, then the fleet and the prod bot on the
owner's order (prod rules unchanged).

#### Step-by-step implementation plan

0. **Read-only checks, main session.**
   - (a) Prod settings rows `UrgencyPremiumBudgetMs` and `UrgencyFreeBudgetMs` (one indexed `SELECT` by
     key). If premium is 12000, set the bot defaults to match. If it differs, the owner's "12 seconds" stands
     against the row: tell the owner, and set the defaults to 12000/180000 anyway.
   - (b) Re-grep every symbol D8 deletes.
   - (c) Re-read the lines cited here; they may have moved.
1. **Engine, the clock.** `job_wait_clock.hpp/.cpp` (CMake source list); `Job` member and accessor;
   `Job::set_state` freeze; `Stage::attach_wait_clock` and the `set_state` hook; delete D4 and D5;
   `admit_stage_dag` attach plus `admitted()`; `read_scheduling_fields` (D6) calling `set_waited_before`.
2. **Engine, the readers.** `StageUrgency` and `stage_urgency`; `Broker::budget_ms`; `Schedulable` change;
   `score_and_pick`; `layout_dwell_penalty_ms`; the `[force]` and `[urgency]` lines; the driver key build;
   D3 deletions; D9; D11.
3. **Engine, reporting.** `waited_ms` on result_ready, the terminal job_events and the outbox record;
   `JobDone`'s `waited_ms` and `served_ms` (D7); the `[rtt]` line.
4. **Engine, 1.3 and 8.1.** `stage_failure.hpp/.cpp`; `run_and_finish`; the ladder's re-checks and the
   withdrawn card-fault branch; the outer cancel cleanup; `run_prep_on_cpu`.
5. **Engine, dead code and comments.** D8, D15 (engine side), `conf/foxburrow.ini:668-676` comment: "per
   job, total waiting time; running never counts".
6. **Engine tests** T1 and T2 (the `tests/wait_clock_check.cpp` tool), then a code audit. Commit and push
   each step as written (repo rule); build once, when 1-6 are complete.
7. **Bot.** `FoxQueue` fields, setter reset, `WaitedMs`, `NoteAttemptSent`, `NoteAttemptWaited`, the
   `FinishErrorAsync` step; `ApplySchedulingFields` and the deletions (D13); D14; the defaults and D15. Build
   with warnings as errors; audit.
8. **Glucose and test-bot tests** T3-T8, per the testing rules (targeted; one testset at the end of the
   tier).
9. **Plan file.** Mark items 1.2, 1.3 and 8.1 with their commits; record T6's attribution of maltose's
   lines.

#### Tests

Each test proves one point. The engine tests run on glucose with its daemon on the new build (deployed per
the project's restart rules); the bot tests run on the test bot through Arden.

- **T1, clock logic** (`tests/wait_clock_check.cpp`, fake `now`, under a second). Each case asserts
  `waited_here` and `served` to the millisecond:
  - (a) A sequential 3-stage job: Ready 2 s, Running 5 s, Ready 3 s, Running 4 s, Ready 1 s, Running 1 s.
    Expect waited 6 s, served 10 s.
  - (b) Two stages Ready together for 4 s: waited 4 s, not 8 s.
  - (c) A stage Ready while its sibling Runs for 5 s, then Ready alone for 2 s: waited 2 s.
  - (d) An OOM requeue (Running → Ready → Assigned → Running): the second Ready counts, the run does not.
  - (e) A claim rollback (Ready → Assigned → Ready): continuous waiting, minus the Assigned instant.
  - (f) Freeze: later transitions change nothing.
  - (g) The admission token: submit at 0, `admitted()` at 0.3 s with a root Ready: waited counts from 0.
  - (h) W0 = 7 s: `waited` = 7 s + here, `waited_here` excludes it.
  - (i) A negative count throws.
- **T2, failure classifier** (same tool). Each case gives a text and the stage state (live, or withdrawn
  Cancelled or Failed) and expects one answer:
  - the arena OOM text with `[fb-class=capacity]` and with `[fb-class=byte-gate]`;
  - `CUBLAS_STATUS_ALLOC_FAILED`;
  - `CUDA error: an illegal memory access`;
  - the dead-card text;
  - a sticky-fault text;
  - `SDXL GPU execution preceded CPU preparation`;
  - a TORCH_CHECK argument text.
  Expected: live gives NotWithdrawn; withdrawn gives Cancel for the OOM, capacity, validation and
  preparation texts, and CardFault for the illegal access, dead-card and sticky texts.
- **T3, per-job budget on glucose** (premium, budget 12000). Steps:
  1. Pin a long job to the 5080 (one lane), for example an LTX video at its largest resident size via
     `?gpu=1`.
  2. At once submit two premium SDXL hires jobs pinned to `gpu=1`.
  Expected: the second SDXL job logs `[urgency] job=<id> spent its budget` with waited ≈ 12 s, counted
  across its stages, not from one stage's ready time. Every stage after that logs a forced placement:
  `[force]` when the pick differs from `value()`, otherwise the `[urgency]` line's stage. Its `[rtt]` line
  shows `waited` equal to the sum of its stages' waits within 100 ms. Failure: either job's waited exceeding
  12 s without the `[urgency]` line.
- **T4, running never counts.** A single LTX job (or H3 5 s) on an otherwise idle glucose. Expected: no
  `[urgency]` line although rtt is well above 12 s; `[rtt] waited` = submit-to-first-claim plus plan builds
  only (a few hundred ms warm). This is the 12-15 regression check.
- **T5, 1.3 reproduction** (the maltose 12-15 shape). Steps:
  1. Through Arden, an SDXL Enhance on glucose.
  2. Press Cancel within the first second of its hires VAE encode, when `[gpu-N] stage sdxl_hires_encode`
     starts in the log.
  Expected: the log shows `taken as its cancel` or `stage CANCELLED mid-run`; no `runner: work failed`, no
  `OOM on stage` ladder lines, no `torch`, no `taking GPU offline`, and every card's `health`, `healthy` and
  `health_reason` in `GET http://127.0.0.1:15888/api/v1/status` the same before and after.
  (`Gpu::error_count()`, `gpu.hpp:139`, is not exposed by any endpoint, as grep shows, so the evidence is
  the absent ladder lines plus the health fields.) Repeat 3 times. An OOM on withdrawn work is covered by T2: an OOM cannot be
  induced on demand without fault injection, which prod-serving burrows forbid.
- **T6, 8.1.** Through Arden, an SDXL job with an uncached LoRA, cancelled within a second of submit, while
  the `sdxl_load` prep runs. Expected: `[prep] stage ... (sdxl_load, job <id>) ended: its job was withdrawn
  (Cancelled)` at info, no ERROR line. Then (main session, read-only) count maltose's 259 old lines against
  the `[cancel] received for job` line just before each. That records how many were the bot's cancels; the
  rest are Failed jobs, whose cause is the job's own failure line.
- **T7, bot waiting and served time.** On the test bot (with a test-DB settings row of 12000 if step 0 sets
  no default):
  - (a) A job that fails once on glucose and is requeued. Induce it without fault injection: submit
    a job naming a LoRA hash the burrow does not have, which is refused and requeued (Tier 3.3 territory;
    use whatever refusal is requeueable at the time). The bot log shows the attempt's waited and served,
    and the next claim's `queued_ms_ago` (logged at debug by `ApplySchedulingFields`) equals
    `WaitedMs` = bot queue time plus the attempt's waited, not plus its run.
  - (b) A video claim now carries `urgency_budget_ms` and `queued_ms_ago` (the engine's submit log line
    prints W0 and budget).
  - (c) A slow-lane job: `queued_ms_ago` counts from release.
- **T8, end of tier.** The canonical testset once, at the tier's milestone (memory
  `targeted-tests-not-full-testset`). Expected: no new failures, and `[urgency]` lines only on jobs that
  waited 12 s.

#### Risks

- **More jobs forced on prod.** Jobs that today wait several sub-12 s stretches will now force. Forced
  placement ignores heat and may evict a warm model, so reloads may rise. That is the owner's ruling; F1
  includes the job's own run, so it does not pick the slower card. Detection: count `[urgency] spent` lines
  per hour per burrow and reloads (`reserve evict` lines) for a day before and after on glucose.
- **The bot's W0 makes jobs arrive already forced** when the fleet was full for 12 s. That is true today for
  images (the current anchor is the same `DateQueued` age), so it is not new. Video and training gain it
  with the new bot. See owner decision 1.
- **A counting bug leaves a clock running** and forces everything for that job. Prevented by: one hook at
  the one state-change site, Pending-only attach, no clock on wrappers, freeze at terminal, and the
  negative-count throw. T1 covers every transition shape. Detection: the `[urgency]` line shows waited and
  budget per job, so an absurd waited is visible at once.
- **Composite budget change.** Cohorts now use each member job's budget. Today they use the INI budget
  through the missing copy. On prod both are probably 12 s; on the test bot the cohort forced at 12 s and
  now forces at the member's budget. Step 0 aligns the figures.
- **Layout dwell for free jobs** is now forgiven at 180 s instead of 30 s, so free work flips card layouts
  less. Premium work is forgiven at 12 s instead of 30 s, so it flips more. That is consistent with the
  tier promises; if flips are measured to rise, that is evidence for the scheduler redesign, which is
  parked.
- **1.3 hides a real fault.** Prevented: CUDA-class, sticky, GpuFault and dead-card texts are CardFault and
  keep the offline gate. T2 proves the table.
- **1.3 leaves memory pinned after a converted cancel.** Prevented by the outer handler's
  `clear_input_cache`. The arena guards are RAII, as today.
- **Mixed versions** (section 10). The worst case is today's behaviour.
- **The bot's attempt fields race a late terminal for an older attempt.** Prevented: `NoteAttemptWaited`
  matches the epoch. A mismatched epoch is ignored, with a debug line.

#### Owner decisions

1. **Does time a job waits in the bot's queue, before a burrow has it, count toward its 12 s?**
   - Recommendation: yes. It is the user's waiting, it is what the engine counts today through
     `queued_ms_ago`, and the bot's FORCED band already counts it.
   - Evidence: the ruling says "12 total seconds" of waiting, and K8s counts queue time while excluding only
     deliberate holds, which the slow lane already is here.
   - The other reading ("ready and unplaced" stages only) would let a job wait in the bot, then 12 s more in
     the burrow.
   - The design is built for yes. No would mean the bot sends `queued_ms_ago = 0` (one line in
     `ApplySchedulingFields`).
2. **The budget figure on prod.** The bot's compiled default is 120 s premium, while the owner and the
   engine's INI say 12 s. Step 0 reads prod's settings row. The design sets the default to the owner's
   12 s, and the owner is told if the row differs.

## DESIGN 2.3 with 2.5's stored-variant defect: every plan kept on disk, the store's own defects

### Design: every plan kept on disk, and the stored variant's stage-input flag (items 2.3 and 2.5b, 2026-12-18)

This design includes searching every bit of code for duplication and correcting it.

Status: DESIGN, nothing built. Items: 2.3 of `docs/plans/plan-missed-items-2026-12-18.md` (list C.17) and the
stored-variant half of 2.5 (list C.19). Builds on `design-unified-plan-system-2026-12-16.md` §8 (the store),
which this design replaces where they differ (§8's text is to be updated in step 11).

#### Summary

1. The premise of C.17 is stale. `storable()` (src/plan_store.cpp:101) refuses nothing in today's code: since
   81f77fca (12-17) every family attaches retained components and prepared models per job in `finish`, after
   the cache, and component transfers are attached after `plan_stage`. Measured on glucose 12-18: 890 keys /
   1302 variants in memory, the same 890 / 1302 on disk, MOSS included. The guard is deleted and replaced by an
   invariant at the one place per-job parts could enter a shared plan (`plans_of`), which fails loudly.
2. What is really not on disk: zero-symbol standalone-model keys (birefnet) and the exact tier. The first
   become zero-symbol templates (the SDXL text encoder already is one) and are stored; the rest are explained.
3. The store's real defects are measured and fixed: each verification rewrites the key's whole file (5.57 GB
   written in 83 min for a 1.75 GB store), 8-byte fields (5.45x larger than varints), the writer's encoding
   cache (about 1.75 GB of host RAM), no pruning, a build identity based on file times and inodes. New layout:
   immutable content-addressed variant bodies written once plus small key files; varint fields; LRU pruning
   to an INI budget through the shared disk-cache reaper; build identity from ELF build IDs.
4. Item 2.5b: `ProgramSite::input` is stored (format 8), so a loaded variant reads the same symbols as a fresh one.

#### What the code does today (file:line, read 12-18)

- `src/plan_store.cpp`
  - :34 `kFormat = 7`. :38-97 `Writer`/`Reader`: every integer is a fixed 8-byte little-endian field.
  - :101-103 `storable()`: false when a plan has retained components, component transfers or prepared models.
  - :105-135 `write_plan`/`read_plan`: the integer `PlanField`s, the flags and the work figures. It writes no
    component, no transfer, no prepared model and no operator plan.
  - :153-172 `frame`/`unframe`: `FBPL`, format, length, payload, SHA-256 of the payload.
  - :174-203 `compute_build_hash`: SHA-256 over `/proc/self/exe`'s path, and for every path in
    `/proc/self/maps` (device nodes included, e.g. `/dev/nvidia0`) its size, mtime and inode; plus the CUDA
    runtime, driver API, cuDNN and cuBLASLt version numbers.
  - :222-235 `encoded()`: the encoding of every variant written, kept while the variant lives. It is pruned
    only of dead variants, and only when the map has doubled.
  - :237-279 `write_now`: the WHOLE key (every variant body plus its verification state), written to the
    fixed name `<digest>.tpl.tmp`, then renamed. Variants with a non-storable draft are dropped.
  - :281-298 one detached writer thread, latest state per key.
  - :304-353 / :355-529 `encode_variant` / `decode_variant`. Sites are written at :317 as bytes, sim, use and
    workspace: NOT `maker`, NOT `input`. Decode validates every index the replay walks.
  - :533-567 `configure`: `<cache>/plans/<build hash>/`, a shared `flock`, and removal of every other build's
    directory whose lock can be taken. :575-593 `load`: lazy, on the first ask for a key. A bad file is logged
    at warn ("ignored (...): it will be rewritten"), and the key starts empty. :627-640 `save`.
- `src/plan_cache.cpp`
  - :705-716 `plans_of`: throws if a traced draft carries prepared models.
  - :767-775 `persist`: called from `discard_template` (:782), on a verification gain (:1425) and on a new
    variant (:1440).
  - :919-933: the entry's first ask loads the store.
  - :385 `variant_state` caches `read_symbols(true)`, read by `templated_memo_key` (:813-833) and by
    `r3_missing`'s reason text (:444).
  - :691-693, :718 (`kTemplateEntries` 2048): in-memory LRUs. An evicted entry is reloaded from disk when it
    is next asked for.
- `src/plan_template.cpp:1146-1166` `read_symbols`: a site with `input` set (a stage input's own storage,
  set at compile from `plan_trace.cpp:537` via `plan_template.cpp:758`) does not count as a read.
- `src/stage_resource_plan.cpp`
  - :280-328 `shared_model_plans` clears the three fields in `trace` and attaches them in `finish`.
  - :308 `request.templated = symbols && !request.symbols.empty()`: a standalone model with no symbol is
    exact-tier (86184160, 12-16).
- Every family's `finish` attaches components: sdxl_resource_plan.cpp:271, :411, :835, :930; h3_resource_plan.cpp:210-217;
  ltx_resource_plan.cpp:340, :361, :472, :508-512; image_family_resource_plan.cpp:600-616, :805-811, :836-841,
  :860-864. MOSS's replay plan (moss_pipeline.cpp:2741-2749) carries prepared models only inside the trace's
  own scope, never in the draft. Component transfers: stage_resource_plan.cpp:570-582, after `plan_stage`.
- Training (train_stages.cpp:510-521): `templated = false`, `per_stage = true`, keyed by stage id and card
  uuid. Never stored, and could never be reused after a restart. Its drafts DO carry retained components
  (train_stages.cpp:2397).
- `src/weight_disk_cache.cpp`: the shared disk cache of derived weights. Its budget comes from INI `[caches] *_disk_cache_gib` (absent or -1: off;
  0: no limit; N: GiB). On a hit it touches the entry's mtime (:252-264). `reap()` (:187-217) deletes the
  oldest-used entries to the budget. Stale temps (`.<pid>.<n>.tmp`) of dead processes are removed (:132-151).

#### Measurements (glucose, build 967893a3, burrow up since 06:50; read-only: GET /api/v1/plan, the store's files parsed by
a read-only script in the scratchpad, `/proc/<pid>/io`, the log)

- M1. Memory against disk, op by op: identical (e.g. image/moss_dit_sample 32 keys/38 variants both sides,
  moss_text_encode 30/36, moss_vae_decode 46/54, sdxl/vae_decode 364/594). Totals 890/1302 = 890/1302.
- M2. Plan outcomes this run: 1416 traces, 2529 template+verify, 685 template+check, 142 template, ONE exact
  (bgremove birefnet, 225 ms, "exact: a new binding"). The tagger shows one exact binding in GET /plan.
- M3. Bytes written by the process: 5.57 GB (wchar) in 83 min. Of that the log grew 27 MB and
  compute_fits.tsv is 61 KB, so the store wrote about 5.5 GB. At the end the store held 1025 files and 1.75 GB
  apparent (115 MB allocated: ZFS compression), median 308 KB, largest 39 MB (h3_vae_decode).
- M4. Of the 1.75 GB, the verification state (what changes when a key gains a verification) is 1.3 MB. Every
  variant body is distinct (1446 of 1446): there is no sharing to gain across keys.
- M5. Section sizes of the variant bodies: pool nodes 29%, refs 22%, bodies 10%, uses 10%, sites 9%, args 9%.
  Re-encoded as LEB128 varints (zigzag for signed): 1752 MB -> 321 MB (5.45x). Reachable pool nodes: 94.2% (pruning the pool is not worth it).
- M6. The size of each op's files: sdxl/denoise_base 519 MB (72 keys), moss_vae_decode 275 MB, h3_vae_decode
  179 MB (12 keys).
- M7. Every one of the 54 regular files mapped into the process has an ELF build ID (readelf -n). Together
  they are 4.07 GB, so hashing their contents at boot would cost seconds, while reading their build IDs costs
  milliseconds.

#### Owner rulings that bind this item

- "Plans not kept on disk (list C.17, plan_store.cpp:102 storable()): to be FIXED, HIGHER on the list: plans carrying
  retained components, component transfers or prepared models become storable, so their templates (MOSS
  among them) survive a restart." (plan-missed-items-2026-12-18.md:131-133). Met today for templates (M1). This design
  keeps it met by construction and extends it to every shareable plan.
- "BEST does not always mean fastest ... consider ALL our requirements" (brief, owner verbatim).
- Never memory-only storage (memory never-memory-only-storage, owner 12-09). That ruling is about state a user waits on. A plan
  cache is not such state, but the owner asked for every plan to be on disk (above).
- Never a silent fallback (owner 11-25). Every store failure is logged with what is rebuilt.
- Disk caches must not fill a pool through snapshots (memory moss-bake-disk-cache-off-2026-12-05: maltose's
  rpool filled because of a churning cache under hourly snapshots; maltose's `[dirs] cache` is in that dataset).
- Every disk cache is a per-host budget in INI `[caches]`, off unless asked for (config.hpp:195-220).
  "No environment-variable tunables" (REQUIREMENTS 25).
- Remove unused code; replace obsolete code completely (REQUIREMENTS 26). One mechanism, never a sibling (memory, owner rule #2).
- Plan system: finish the plan before speed (memory plan-system-finish-before-speed). This item fixes correctness and
  churn, not evaluation speed.
- Requirement 16 (host memory and data movement) and 30 (slow production CPUs): the encoding cache's RAM and
  the rewrite churn count.

#### Research (sources and what each gave)

- Bazel remote caching, action cache plus CAS: https://bazel.build/remote/caching and
  https://cacm.acm.org/practice/using-remote-cache-service-for-bazel/ . A lookup key (hash of the inputs)
  maps to a small action result, which names outputs by content digest. Outputs live in a content-addressed
  store, written once. The two stores are evicted independently, and a miss in either means "run it again".
  This is the model for the split below: key files are the action cache, variant bodies the CAS.
- ccache manual (https://ccache.dev/manual/4.12.html): a `max_size` limit in configuration (0 means no
  limit). Cleanup removes the least recently used files until under the limit. Matches the engine's own
  WeightDiskCache convention, which is reused here.
- LLVM ThinLTO cache pruning (https://llvm.org/doxygen/CachePruning_8h_source.html;
  https://rocm.docs.amd.com/projects/llvm-project/en/develop/LLVM/clang/html/ThinLTO.html): pruning by size
  (bytes, or a percentage of free space), by expiry (default one week) and by file count, with a scan
  interval. Taken: a size bound by LRU, enforced after writes. Not taken: a time expiry (a fixed number, and
  an LRU over the budget already ages entries out) and a percentage of free space (a pool shared with
  snapshots makes "free space" move under the cache; the engine's existing convention is an explicit GiB).
- JAX persistent compilation cache (https://docs.jax.dev/en/latest/persistent_compilation_cache.html): the
  key is the program, the jaxlib version, relevant XLA flags and the device configuration (for GPUs only the
  device name). `jax_compilation_cache_max_size` -1 means no limit. Confirms that a compiled artefact is keyed
  by toolchain version plus device model, as our key (card model) and build identity are.
- PyTorch Inductor FX graph cache (https://raw.githubusercontent.com/pytorch/pytorch/main/torch/_inductor/codecache.py,
  `FxGraphHashDetails`, `CacheBase.get_system`, `write_atomic`): the key holds the graph, a torch key that
  changes with code, system info (GPU name, CUDA version), the whole inductor config, deterministic-algorithm
  and matmul settings. Writes are a temp file plus rename, with no fsync. Taken: temp plus rename without
  fsync, integrity checked on read. Not taken: hashing the whole configuration. Inductor's graphs carry no
  configuration, so it must hash its config. Our PlanKey names each setting a planner reads as a typed field
  (e.g. image_family_resource_plan.cpp:643-651, :762-780). A whole-INI hash would repeat the key, discard
  every template on any INI edit, and still not cover the in-memory cache after a live reload (Risks R5).
- TensorRT engine compatibility and weight-stripped engines
  (https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-compatibility.html;
  https://developer.nvidia.com/blog/maximum-performance-and-minimum-footprint-for-ai-apps-with-nvidia-tensorrt-weight-stripped-engines/):
  - Engines are tied to the TensorRT version and the GPU unless compatibility is opted into.
  - A weight-stripped engine keeps the structure; the weights are supplied (refit) at load. This is the
    same split as our variants: structure from layouts, contents attached per job.
- torch.export (https://docs.pytorch.org/docs/main/user_guide/torch_compiler/export/api_reference.html): an
  ExportedProgram lifts parameters and buffers to graph inputs. The graph holds no weights, and
  `graph_signature` says which inputs are parameters. This is the relocation pattern: the artefact names
  slots, and the live objects are bound at call time. Our `finish` is that binding step, so a stored variant
  needs no durable identity for components or prepared models (Design §1).
- SQL Server parameter-sensitive plans (https://learn.microsoft.com/sql/relational-databases/performance/parameter-sensitive-plan-optimization):
  one dispatcher, several cached variants chosen by runtime values, rebuilt on significant change. It is the
  analogue of our variants plus guards plus R3/R4. Nothing to change. The engine's periodic check plays the
  role of the rebuild trigger.
- GNU ld build ID (binutils ld/ldbuildid.c, https://sources.debian.org/src/binutils/2.46-2/ld/ldbuildid.c;
  https://fedoraproject.org/wiki/Releases/FeatureBuildId): the linker computes the build ID over the output's
  contents (style sha1: 160 bits) as its last step. It is a matching identifier for identical builds. It is
  the proven content identity of every mapped ELF file, at the cost of reading one note (M7).
- Where the web and the requirements disagree: every surveyed cache treats a miss as "rebuild silently". Ours
  logs every store failure with the key and what is rebuilt (owner rule).

#### The duplication search (both repositories; what each found is and what the design does)

- D1. Four copies of "write a temp file, then rename":
  - safetensors_writer.cpp:132-191: a unique temp per writer (pid plus counter), optional fsync of the file
    and the directory, and the reason a shared temp name corrupts (:136-150);
  - fp8_calib_cache.cpp:162-187: a unique temp (pid plus thread hash);
  - fp_cache.cpp:184-201: a FIXED `<file>.tmp`;
  - plan_store.cpp:265-278: a FIXED `<digest>.tpl.tmp`. Two processes of one build sharing a directory (same
    binary started twice) can tear a key file this way. The checksum catches it, but it is the bug
    safetensors_writer.cpp:136-150 describes.

  Design: one `publish_file(path, write_fn, durable)` in a new `include/foxburrow/file_publish.hpp` /
  `src/file_publish.cpp`, made from safetensors_writer's code. All four call it. Stale temps of dead
  processes are removed by one `remove_stale_temps(dir, prefix)`, taken from weight_disk_cache.cpp:132-151.
  WeightDiskCache and the plan store both call it.
- D2. Two LRU-to-budget reapers: weight_disk_cache.cpp:187-217 is the only one. The plan store needs the
  same thing. Design: the reaper becomes `reap_oldest_used(entries, budget, tag)` in `file_publish.hpp`
  (entries: path, bytes, last use), called by `WeightDiskCache::reap` and by the plan store. One policy, one
  log format.
- D3. Two INI budget conventions? No: `[caches] fp8_disk_cache_gib` and `moss_bake_disk_cache_gib` share one
  parse (config.cpp:1067-1086). The new `plan_disk_cache_gib` uses the same parse, and the three are folded
  into one `parse_disk_cache_gib(section, name)` helper (today the parse is written twice).
- D4. Varint codecs: gemma3_tokenizer.cpp:27-37 (`varint()`, a protobuf reader). The store gets a writer and
  reader. Design: one `include/foxburrow/varint.hpp` (`put_varint`, `get_varint` with overflow and truncation
  errors, plus zigzag). The spiece reader calls it.
- D5. Build or library identity: only plan_store.cpp:174-203. `build_hash()` in plan_store.hpp:41 has no
  caller outside plan_store.cpp: it leaves the header.
- D6. Content digests: `ContentDigest` (content_digest.hpp) is the one SHA-256. The store already uses it,
  and the blob names use it.
- D7. "Attach per-job parts in finish": already one mechanism (PlanRequest::finish). The only leftover is
  the dead `storable()` filter: deleted (Design §1). The three clears in shared_model_plans
  (stage_resource_plan.cpp:315-318) stay: they are the builder-to-cache boundary for builders that fill the
  fields.
- D8. Bot repository (`/home/makefoxbot/dev/bot`): no plan store, no build identity, no engine file format.
  Nothing to change. (Checked: the bot reads GET /plan only in the monitor; the format of those fields is
  unchanged.)
- D9. `encode_variant`/`decode_variant` in plan_store.hpp:53-55 ("for tests") have no test caller. Step 9
  gives them one (plan_rules_check's round trip), so they stay public.

#### Alternatives considered and why each lost

- A1. Make `storable()` accept plans with components by storing durable identities: ContentKey, transfer
  demands, and the registry key of each prepared model, resolved at load. LOST: it is WRONG, not just
  unneeded. A template is shared by every job of its key. The key holds layouts, not contents: two
  checkpoints of one architecture share their plans (stage_resource_plan.cpp:292-294). A stored ContentKey
  would bind every later job to the first job's checkpoint (false residency credit, REQUIREMENTS 15). A
  prepared model is a live host object owned per attempt. The same holds in memory, which is why `finish`
  exists.
- A2. Keep `storable()` as a filter "in case". LOST: a draft carrying per-job parts is already wrong in
  memory (A1), so the failure belongs where the draft enters the cache, loudly, not in the store as a silent
  drop.
- A3. A `.exact` file per exact-tier key (§8's promise). LOST for what it would hold:
  - An exact plan's library operators (convolution, attention, nvfp4, sage plans) are live objects. With no
    program to prepare them again from, the stored numbers would come without the operators they were
    measured with: an unproven plan.
  - The keys that can be stored are stored as zero-symbol templates (Design §3), which re-prepare their
    operators from the stored uses.
  - What stays exact (out-of-facts bindings; keys whose trace cannot compile, whose verdict IS stored;
    training) is explained in §3.
- A4. Keep whole-file rewrites and only debounce them. LOST: the bytes are the problem (M3, M4). Debouncing
  trades lost verifications at a crash for fewer writes. The split removes the rewrites of the large bodies
  entirely.
- A5. Compress with zstd instead of varints. LOST:
  - ZFS already compresses at rest (M3: 15x).
  - What matters is the bytes written through the page cache, the ARC and the snapshots. Varints cut those
    5.45x with no new dependency (no vendoring, and no zstd link today).
  - A second compression layer under ZFS gains little and costs CPU on slow production cores
    (REQUIREMENTS 30).
- A6. Store only the reachable pool. LOST: 94.2% is reachable (M5).
- A7. Build identity by hashing every mapped file's contents. LOST: 4.07 GB at each boot (M7). Build IDs
  give the same proof in milliseconds.
- A8. Hash the whole effective INI into the build directory (Inductor-style). LOST: see Research (Inductor) and Risk R5.
- A9. Eager load of every stored key at boot. LOST: up to the budget's bytes read and decoded before any
  job, for keys that may never be asked. Lazy load is what JAX and Inductor do, and what the engine does
  now.
- A10. Re-verify every loaded template once after a restart (a deferred check on its first use). LOST: one
  meta trace per key per restart (890 keys x 0.2-1 s, M2) on the plan workers, competing with real builds on
  slow production CPUs. Loaded templates keep exactly the checks they had in memory: R3 state, the periodic
  check every 64 uses, R4. Nothing a restart changes is outside what the key, the build identity or the
  format already validates (§4).

#### The design

##### 1. Per-job parts never enter a shared plan (C.17 closed by construction)

- Delete `storable()` (plan_store.cpp:101-103) and its use in `write_now` (:248-253). Every variant of an
  entry is written.
- `plans_of(const std::vector<PlanDraft>&, bool per_stage)` (plan_cache.cpp:705) throws `std::logic_error`
  ("plan: a traced plan carries per-job parts (<representation>): retained components / component transfers
  / prepared models; they are attached in finish") when any draft's plan has a non-empty
  `retained_components`, `component_transfers` or `prepared_models`, unless `per_stage`. Callers:
  `template_trace` (:731) and `exact_trace` (:764) pass `request.per_stage`.
  - Training (per_stage, train_stages.cpp:2397) keeps its retained components in its own per-stage memo, as
    now.
  - The logic_error propagates as every planner logic_error does: the job fails with the message. It is a
    programming fault, never a quiet miss.
- What the three parts are and how each is identified (for the record, and for the rule above):
  - `retained_components`: `ContentKey` = `ModelRef` (descriptive) + `ComponentPayloadHash` (the
    identifying digest of base weights, LoRA stack and representation; content_key.hpp). It is durable by
    construction, but per job.
  - `component_transfers`: `ComponentTransferDemand` (its `resident_key` ContentKey and byte and forward
    counts). Derived per stage from `Stage::component_transfer_demand()` after planning.
  - `prepared_models`: `shared_ptr<ModelBase>`, live host owners (masters, LoRA factors), per attempt.
  - The variant stores the layouts these were traced at (in the key text) and the slots (`finish` fills
    them). Nothing of the three is stored, because nothing of them is the template's.

##### 2. The stored form (format 8)

Directory `<[dirs] cache>/plans/<build id>/` (build id: §4):

- `k/<sha256(key text)>.key`: the KEY FILE (the action-cache entry). It is small and rewritten as
  verification grows. Frame `FBPK`, format 8, payload length, payload, SHA-256(payload). Payload, varint
  encoded (D4):
  - key text (compared on load: a digest collision is detected);
  - `exact_only`, `reason`;
  - per variant: the blob digest (32 raw bytes), `division_seen`, `class_seen`, `verified` (each set:
    count, then ascending values as zigzag deltas).
- `v/<hex sha256(body)>.var`: a VARIANT BODY (CAS). Written once, never rewritten, named by the SHA-256 of
  its payload. Frame `FBPV`, format 8, payload length, payload, SHA-256(payload) (equal to the name: both
  checked). The payload is `encode_variant` with every integer a varint and every signed one zigzag. Sites
  gain `input` (item 2.5b, §6).
- `lock`: the shared flock (unchanged), plus `gc.lock` (§5).
- One framing function `frame(magic, payload)` / `unframe(magic, file)` serves both kinds (as today's
  single frame).
- `kFormat` = 8. It still matters only as belt and braces: the directory is per build (§4), so files of
  another format are never in it. There is no wire or cross-version format and no rollout compatibility:
  each burrow's store is its own and is rebuilt per build.

Writer (`write_now`, the one detached thread, unchanged scheduling: latest state per key wins):
1. For each variant, its body digest:
   - `PlanVariant::stored_digest()` returns the digest once known. The digest is set once through
     `std::once_flag` on the variant: by decode (the verified file name), or by the writer after encoding.
   - If no digest is set yet, the writer encodes the variant, hashes the bytes, sets the digest and
     publishes `v/<digest>.var` unless that file exists. A writer that finds the file existing does not
     read it back: §5's GC lock and §7's corruption handling cover a bad existing body.
   - The encoding is dropped after the write. `encoded()` and its map (plan_store.cpp:218-235) are deleted.
     That frees about 1.75 GB of host RAM (M3) and closes the C.23 accepted finding "the encoding cache
     keeps dead entries".
2. Publish `k/<digest>.key` through `publish_file` (D1), `durable = false` (§7 says why).
3. Both writes are done holding `gc.lock` LOCK_SH (flock), released after the key file is published.

Bytes written, from M3-M5: each variant body once (about 321 MB per 1.75 GB-equivalent of today's store),
plus key files of a few KB each per verification gain. Instead of about 5.5 GB per 83 min it is about
0.33 GB for the same work, a 17x cut.

##### 3. Which plans are stored, and which stay exact (every plan accounted for)

- Every templated key: its variants and verification state (as now, minus the dead filter).
- Standalone models with no symbol (birefnet today, any shape whose sizes are all key counts):
  `shared_model_plans` sets `request.templated = true` always (stage_resource_plan.cpp:308). The flag
  `sized_by_symbols` stays keyed with its meaning (whether any size is a symbol).
  - A zero-symbol template is a compiled trace, answered by evaluation, its operators re-prepared from its
    uses, R4-checked, and stored. The cache already serves these: sdxl/text_encode is templated with no
    symbol (sdxl_resource_plan.cpp:407-408; 48 keys / 48 variants on disk, M1).
  - 86184160's reason for "templated only with a symbol" was that a size of 0 or 1 becomes a key count.
    That stays true: the key is the same, only the tier changes.
  - A trace that cannot compile is discarded to exact-only with its error log, and its verdict is stored
    (as every family's is).
- Stays exact, not stored, each for a stated reason:
  - Training (per_stage): keyed by stage id and card uuid. No later process has that stage.
  - A binding outside a symbol's facts (plan_cache.cpp:908-915), and keys whose template was discarded
    (`exact_only`, verdict stored):
    - their plans come from a trace that has no compiled program;
    - so their library operators cannot be re-prepared from anything stored (A3);
    - each such trace is already logged at info with outcome=exact and its reason (plan_cache.cpp:904),
      so nothing is silent.
  - Sweeps with `memoize = false` (the tagger seat's sizing): never remembered, by design (plan_cache.hpp:126-128).

##### 4. What is validated so a stored plan is never served against another model file, card, build or configuration

- Model file:
  - The key text holds the layouts (names, shapes, dtypes) of every weights source, LoRA stack and master
    the trace reads (`key_source`, `key_loras`, `layout(...)`). Nothing else of a file can change a plan's
    bytes, because sizes come from shapes.
  - Contents never enter a variant: §1's invariant, and the families' keys never name contents
    (image_family_resource_plan.cpp:652-653).
  - On load the full key text is compared with the asked key (plan_store.cpp:587, kept). A file is served
    only to a byte-identical key.
- Card:
  - The key holds the card model with its SM count (e.g. "NVIDIA GeForce RTX 5090 sm120 x170"), the
    workspace grant and the library settings.
  - The memo is per cuda index (plan_cache.cpp:799-805).
  - Library operators are prepared again at each evaluation for the asking card, and a different kernel
    choice or workspace count makes the variant not apply (`ProgramUse::choice`, `workspace_count`) and
    trace afresh.
- Build: the directory is named by the BUILD ID (replaces `compute_build_hash`). It is a SHA-256 over:
  - "foxburrow-plan-build-v2";
  - for every REGULAR file mapped at configure time (S_ISREG; device nodes and anonymous maps are skipped),
    in path order, its path and its ELF NT_GNU_BUILD_ID note bytes. They are read from the file's program
    headers (PT_NOTE) with plain reads: no libelf (no vendoring). A mapped regular file with no build ID
    note has its contents hashed instead, and an info line names it (none today: M7);
  - the CUDA runtime, driver API, cuDNN and cuBLASLt version numbers (as now);
  - the first line of `/proc/driver/nvidia/version` (the kernel driver's full version: a driver update
    within one CUDA API version changes the identity. Today it does not).

  This drops mtime and inode. A rebuild that produces the same bytes keeps the store. A changed library
  under the same name, size and mtime can no longer keep a stale store. A device node's boot-time mtime
  can no longer discard the store at every reboot (today `/dev/nvidia*` are hashed by stat when mapped).
- Configuration: every setting a planner reads is a typed PlanKey field, so a changed setting is a
  different key, in memory and on disk alike.
  - The store adds no exposure beyond the in-memory cache's: a setting missing from a key (an omission) is
    as wrong after a live reload as after a restart. It is caught by the same audits and the periodic check
    (Risks R5).
  - No whole-configuration hash (A8).
- Format: frame magic and format number, the length, the payload checksum (and for a body, its name), then
  the decoder's full validation (plan_store.cpp:355-529, kept), then `ExprPool::restore`'s checks
  (plan_expr.cpp:565-595).

##### 5. Pruning and eviction

- INI `[caches] plan_disk_cache_gib`, the same convention and the same parser as fp8 and MOSS bake (D3):
  absent or -1 means the store is off, logged at startup as "[plan-store] DISABLED ([caches]
  plan_disk_cache_gib unset): templates are kept in memory only"; 0 means on with no limit; N means on,
  capped at N GiB of the store's apparent bytes (file sizes, as WeightDiskCache counts).
  - Read at startup, as the other two are (main.cpp:1079-1115 configures them once; neither reloads live).
    One rule for the three, so a changed budget takes effect at the next restart.
  - The rollout sets it in every burrow's INI (step 12; the value is an owner decision below).
- Least recently used, by key file mtime:
  - A load (the first ask for a key in a process) sets the key file's mtime, as WeightDiskCache's hit does
    (weight_disk_cache.cpp:252-264). Each rewrite also sets it.
  - Bodies carry no recency: they live while a key file references them.
- Enforcement, on the writer thread after each publish when the running total exceeds the cap (the total is
  kept in memory from a scan at configure, and adjusted per write):
  1. Take `gc.lock` LOCK_EX (writers of any process sharing the directory hold LOCK_SH around a body plus
     key pair, so the sweep sees every body either referenced by a published key file or orphaned).
  2. Rescan the key files.
  3. `reap_oldest_used` over the key files (D2), until (key bytes + referenced body bytes) is at most the
     cap.
  4. Mark and sweep: read the remaining key files (small: KBs), collect the referenced digests, and delete
     every body not referenced.
  5. Release the lock.

  Both reaps are logged in the shared format ("[plan-store] reaped <file> (<n> MiB, least recently used)",
  then a total line).
- A reaped key that is still live in memory is simply written again at its next persist. A reaped key not in
  memory is traced again when next asked. Both are logged above.
- `configure` at boot:
  - removes other builds' directories whose lock can be taken (kept);
  - removes stale temps of dead processes (D1's `remove_stale_temps`);
  - runs one sweep (step 4 above) under LOCK_EX if it can be taken without waiting. If not, another live
    process uses this directory and the sweep is left to the cap-driven path.
  - The sweep runs on the writer thread, started by configure, so boot does not wait for it.
- The in-memory LRUs (memo 4096, templates 2048) are unchanged: the disk holds what memory evicted, up to its
  own budget.

##### 6. Item 2.5b: `ProgramSite::input` stored

- Effect today, exactly:
  - `read_symbols` (plan_template.cpp:1146-1166) skips the bytes of input-storage sites only when `input`
    is set, and `input` is false on every decoded site. So for a variant loaded from disk, every symbol
    reached only through a stage input's own storage size counts as READ; a fresh compile counts it unread.
  - `variant_state` caches `read_symbols(true)` (plan_cache.cpp:385). That vector decides two things only:
    (a) `templated_memo_key` (plan_cache.cpp:813-833) writes such a symbol as `*` for a fresh variant and
    as its value for a loaded one; (b) the "(unread)" word in R3's reason text (plan_cache.cpp:444; R3's
    decision does not depend on it, plan_cache.cpp:409-425).
  - So after a restart, jobs that differ only in such a symbol's value each get their own memo entry and
    pay a template evaluation (milliseconds plus operator preparation) instead of a memo hit, and the memo's
    4096 entries fill sooner.
  - Never a different plan: evaluation, guards, R3's decision and R4 do not read the vector. C2
    (plan_cache.cpp:741-748) runs only on a fresh compile.
  - The symbols affected are family sizes that shape an input through `key_layout` and an
    `ImageTemplate` (MOSS and Anima). C2 already guarantees every symbol declared through
    `PlanRequest::tensor` is read elsewhere.
- Fix:
  - `encode_variant` writes `input` per site; `decode_variant` reads it (format 8).
  - plan_template.hpp:99-101's comment becomes "a stage input's own storage (fb::meta_input):
    read_symbols does not count its size as a read. Stored with the variant." (`maker` stays unstored:
    diagnostics only, 5 M strings, M5.)
  - Decode checks `input` only on an allocation site (`use == kNoIndex`), else it throws (a corrupt file).

##### 7. Failure handling (every case logged; what is rebuilt)

- Every log line names the path, the cause and the consequence.
- Key file unreadable, or bad magic, format, length, checksum, decode, or key text: warn "[plan-store] <path>
  ignored (<cause>): removed; key <family>/<op> is traced again". The file is deleted (so a stale bad file
  cannot shadow the rewrite) and the key starts empty.
- A referenced body missing or bad (frame, checksum, name mismatch, decode): warn "[plan-store] variant
  <digest> of <path> ignored (<cause>): removed; that variant is traced again". The body is deleted. The
  key's other variants load with their state, and the key file is rewritten at once, without the dropped
  variant.
- A write failure (open, write, rename): warn "[plan-store] writing <path> failed (<cause>): the template
  stays in memory and is written again at its next change" (as today, plus the consequence).
- Directory cannot be created or locked: warn, and the store is off for the run (as today, worded the same as
  the DISABLED line).
- Why no fsync (`durable = false`):
  - A crash before the data reaches disk leaves either the old file (rename not yet durable) or a file
    whose checksum fails.
  - Both are caught on load (above) and cost one trace. A wrong plan is impossible: the checksum covers
    every payload byte, and a body is checked against its name.
  - fsync per write would add ZIL writes on ZFS for no correctness gain. Inductor does the same (Research).
  - WeightDiskCache's `durable` exists because a safetensors file has no checksum; ours do.

##### 8. Cost at boot and at first use

- configure:
  - one directory listing and stat per key file (thousands: milliseconds);
  - build ID notes of about 54 files (a few reads each: milliseconds);
  - the boot sweep on the writer thread (key files total about 1.3 MB plus framing at M4's size: tens of
    milliseconds), off the startup path.
- First ask for a key: read the key file (KBs) and each body. With varints a body is about 5.45x smaller
  than today: the largest, 39 MB, becomes about 7 MB. Then SHA-256 and decode. This happens on the plan
  worker that asks first: placement does not read the store before a worker built the key, PlanBook,
  stage_resource_plan.hpp:234-251.
- RAM: minus the encoding cache (about 1.75 GB, M3).

#### Step-by-step implementation plan (one batch, then one build)

1. `include/foxburrow/varint.hpp` (+ inline implementation): `put_varint(std::string&, uint64_t)`,
   `put_zigzag(std::string&, int64_t)`, `get_varint(std::string_view, size_t&)` (throws on truncation or
   more than 10 bytes), `get_zigzag`. gemma3_tokenizer.cpp:27-37 calls `get_varint`.
2. `include/foxburrow/file_publish.hpp` / `src/file_publish.cpp`:
   - `publish_file(path, std::function<void(std::ostream&)>, bool durable)`, safetensors_writer.cpp:132-191's
     body moved here;
   - `remove_stale_temps(dir, prefix, tag)`, from weight_disk_cache.cpp:132-151;
   - `struct UsedFile { path; bytes; used; }` and `reap_oldest_used(std::vector<UsedFile>, cap, tag)`, from
     weight_disk_cache.cpp:187-217, returning the bytes freed.

   Convert safetensors_writer, fp8_calib_cache (:162-187), fp_cache (:184-201) and WeightDiskCache
   (configure, reap) to them. Delete the copies.
3. config.hpp/config.cpp: `parse_disk_cache_gib` (D3) used by the two existing keys and the new
   `[caches] plan_disk_cache_gib` (`int plan_disk_cache_gib = -1`, commented as its siblings are, with the
   measurement of M3/M5). Read at startup like its two siblings.
4. plan_template.hpp/.cpp:
   - `PlanVariant` gains `std::once_flag digest_once_` and `std::string digest_` with
     `const std::string* stored_digest() const` (null until set) and `void set_stored_digest(std::string)
     const` (call_once).
   - Its copy constructor is not used; it is deleted if the once_flag makes it ill-formed. Checked: variants
     are made by make_shared in compile and decode only.
   - The `ProgramSite::input` comment is updated (§6).
5. plan_store.cpp, rewritten around the same entry points (`configure`, `load`, `save`, `read_file`,
   `encode_variant`, `decode_variant`):
   - `Writer`/`Reader` on varints;
   - `frame`/`unframe` taking the magic;
   - `compute_build_id` (§4) replacing `compute_build_hash`; the ELF note reader is local (PT_NOTE scan,
     note type 3 "GNU");
   - `k/` and `v/` layout; `write_now` per §2; `load` per §7; the budget, reap and sweep per §5 with
     `gc.lock`;
   - sites with `input`; `kFormat` 8;
   - delete `storable`, `encoded`, the fixed temp name, and `build_hash()` from the header (D5).

   `read_file(path)` takes a key file path and resolves bodies in `../v/` (plan_eval_bench's use).
   plan_store.hpp's header comment is rewritten to §2-§7.
6. plan_cache.cpp: `plans_of(drafts, per_stage)` (§1); both callers. `persist` unchanged in when it is called.
7. stage_resource_plan.cpp:308: `request.templated = true;` the key flag `sized_by_symbols` keeps
   `!request.symbols.empty()`; the comment says why (§3).
8. main.cpp:1150-1153: `store::configure(cdir, budget)` with the parsed budget; the DISABLED or enabled line
   as the weight caches log theirs (main.cpp:1079-1100 pattern).
9. tools/plan_rules_check.cpp: a ROUND-TRIP part. Every variant the existing cases compile (:686, :726, :835,
   :937) goes through `decode_variant(encode_variant(v))`, and the check compares:
   - `read_symbols(false)` and `read_symbols(true)`;
   - the program, pool, guards, drafts and divisions, field by field;
   - an evaluation at the case's bindings: plans equal and `applies` equal.

   Add one case whose trace makes an input with `fb::meta_input` at symbolic sizes and reads one family
   size only through it, so a site has `input` set (the 2.5b regression).
10. tools/plan_eval_bench.cpp:112, :139: read key files under `k/` (via `read_file`).
11. Docs:
    - design-unified-plan-system §8 is replaced by a pointer to this file's §2-§8, and the `.exact` promise is
      removed (A3);
    - plan-missed-items 2.3 and 2.5 are marked with the commit;
    - C.17's note is corrected ("stale since 81f77fca; storable() removed; store re-laid").
12. INI: `[caches] plan_disk_cache_gib = <owner value>` in conf/foxburrow.ini and, on the owner's word, in
    every burrow's INI. The store directory location on maltose is raised with the owner (Owner decisions 2).

#### Tests (targeted; glucose only; in this order after the one build)

- T1 (host, seconds): `plan_rules_check`. Pass means every round trip is equal, including the new input case
  (2.5b), and the existing parts still pass.
- T2 (host, seconds): a varint/frame unit check inside plan_rules_check's round-trip part. Boundaries
  0, 127, 128, 2^63, INT64_MIN and INT64_MAX round-trip. A truncated varint, an 11-byte varint, a flipped
  payload byte, and a body whose name is not its hash all throw with their own message.
- T3 (burrow): start glucose's burrow with `plan_disk_cache_gib` set and run one SDXL job, one MOSS job and
  one birefnet job. Then:
  - `k/` and `v/` hold one key file per GET /plan key, and the bodies number GET /plan's variants;
  - birefnet appears as a templated key (keys 1, variants 1);
  - `/proc/<pid>/io` wchar minus the log's growth is within 10% of the sum of the `v/` sizes plus the key
    files' rewrite count times their sizes (counted from a debug line per write);
  - no "[plan-store]" warn.
- T4 (restart, same binary): restart the burrow and repeat the same three jobs. Every plan line for those
  keys is outcome=template or memo (no trace, no exact), GET /plan keys and variants equal T3's, and the
  build id directory is the same one.
- T5 (corruption): with the burrow stopped:
  - flip one byte in one key file and one byte in one referenced body (of another key), and start again;
  - the two warn lines of §7 appear with their consequences, the bad files are gone, and the first key is
    traced again while the second keeps its other variants;
  - no job fails.
- T6 (budget): set `plan_disk_cache_gib` to a value below T3's total and restart. The boot sweep and the next write log
  reaps, the total falls under the cap, and no body is left unreferenced (a check script lists the `v/`
  digests absent from every key file: none).
- T7 (2.5b on the burrow): on a MOSS key whose variant has a family size read only through an input, GET
  /plan's memo-key behaviour is the same before and after a restart: the same job sizes give memo hits after
  the restart (debug lines outcome=memo) where they did before.
- T8 (identity): the build id line at startup lists the file count and "0 files without a build id". The
  same binary after `touch build/foxburrowd` (mtime only) keeps the same directory. A rebuild changes it.
- Final: the canonical testset once, at the milestone (memory foxburrow-testset), with the store on.

#### Risks

- R1. A family later attaches a component inside its trace. Detected: `plans_of` throws on the first job,
  with the representation named. Prevented from becoming wrong silently in memory or on disk.
- R2. The zero-symbol template for a standalone model fails to compile. The key goes exact-only with an
  ERROR line naming why (as any discard), and its verdict is stored. Seen in T3; fixed as a trace defect.
- R3. Snapshot churn on maltose (prod), where `[dirs] cache` is in an hourly-snapshotted dataset.
  - Bounded by the budget and by write-once bodies: about 17x fewer bytes than today (M3-M5).
  - Each new build still drops its predecessor's directory (held by snapshots until they expire). The worst
    case per build is the budget (apparent; less allocated after compression).
  - Owner decision 2 recommends a dataset without snapshots for `[dirs] cache/plans`.
- R4. Two processes of one build share a directory: unique temps (D1), and LOCK_SH/LOCK_EX on `gc.lock`
  (§5) keep bodies and key files consistent. A lost race costs one rewrite.
- R5. A planner setting missing from its key: the same exposure in memory after a live reload as on disk
  after a restart. It is caught by the periodic check (every 64 uses: R4 compares a fresh trace, plan_cache.cpp)
  and by the key audits. The store neither adds nor hides it.
- R6. A build ID collision would serve another build's templates. SHA-1 build IDs, with the CUDA, cuDNN,
  cuBLASLt and kernel driver versions also hashed: not a practical risk. The decode validation still bounds
  any damage to an exception, never an out-of-range read.
- R7. A budget too small for the working set: keys are reaped and traced again, each logged. It shows as
  reaps while the same keys reappear. Raise the budget (INI, at the next restart).
- R8. Format 8 bodies cannot be read by older binaries: never needed. Each build has its own directory and
  removes the others when free.

#### Owner decisions

1. `[caches] plan_disk_cache_gib`, the value per burrow. Recommendation: 4 on every burrow. Evidence:
   - glucose's test traffic made 1.75 GB apparent in 83 min in today's format, which is about 0.32 GB in
     format 8 (M3, M5);
   - prod traffic over a build's life adds keys for new layouts (LoRA stacks, sizes), and 4 GiB holds about
     12x today's store;
   - the LRU keeps what is used.

   Following the sibling convention, absent means off. Without the INI line a burrow keeps templates in
   memory only and says so at startup.
2. Where maltose's (and every snapshotted host's) plan store lives. Recommendation: `[dirs] cache` (or a
   plans subdirectory on its own dataset) outside hourly snapshots, as the MOSS bake incident taught
   (memory moss-bake-disk-cache-off-2026-12-05). A system-administration change, made only on the owner's
   word. The design bounds the churn either way (R3).

## DESIGN 3.1-3.4: readiness (one ready path, one advertised list, no waits, one availability function, test/prod isolation)

### Design: the readiness system (action plan 3.1-3.4, 2026-12-18)

This design includes searching every bit of code for duplication and correcting it.

Status: COMPLETE (design only; nothing in it is implemented). Engine HEAD fbc7dc80, bot HEAD 1a723056.

#### Summary

Today a file becomes usable in eleven separate ways. The registry has Pending/Hashing/Ready/Failed plus a
`classification_stale` flag. EmbeddingStore has its own watcher, index and hasher. Upscalers, taggers,
background removers, vision embedders, text embedders and VAEs are found by directory listings that never
hash. The burrow advertises stale entries and models whose fixed parts are missing, then makes accepted jobs
wait 2 to 5 minutes in `await_ready`. On the bot, three different functions answer "is this available",
plus an offline-inventory "rescue", and they give three different refusal texts.

The design:
- One registry path for every file a job can use: found, hashed, header read, classified, ready. Folded into
  it: embeddings, upscalers, taggers, bgremovers, vision and text embedders, and standalone VAEs.
- One `ready_inventory()` snapshot, used by every advertisement and gate. A model or LoRA appears in it only
  when its family's fixed parts are ready too, found by the same bundle resolver the job uses.
- Intake refuses at once with the existing unknown rejection plus a typed `missing` list, and asks for the
  file to be hashed first (`prioritize`). `await_ready` is deleted.
- The bot gets ONE availability function (FoxPlacement). A claim or run that says "missing" moves the job at
  once to another burrow that has the file ready, or ends it refunded with the unknown text.
- Path namespaces on the burrow (`<lora dir>/ns/<name>/`) keep the test bot's installs invisible to the prod
  bot.

#### What the code does today

##### Engine: how a file becomes usable

- `include/foxburrow/model_registry.hpp`:
  - `:180` `HashStatus {Pending, Hashing, Ready, Failed}`.
  - `:214` `kClassifierRevision = 15`.
  - `:253` `ModelEntry::classification_stale`. Comment: "Ready, advertised... A job that names the file has
    it read first (prioritize + await_ready). In memory only."
  - `:491` `await_ready(path, timeout = 5 min)`; `:499` `prioritize`.
  - `:402-426` private LoRAs: `kPrivateLoraDirName = "private"`, `is_private_lora`, `private_loras()`.
- `src/model_registry.cpp`, discovery and hashing:
  - `scan_directory` `:1777-2170`.
  - The settle gate (5 s since mtime) applies to sweep files only.
  - `.fpcache` v3 rows are bound to `FileVersion {dev, inode, size, mtime, ctime}`
    (`include/foxburrow/versioned_file_cache.hpp`).
  - `:1973-2037` decide whether a row is classifier-current through a chain of per-revision "untouched_by_N"
    rules (9, 10, 11, 13, 15). The rules are kind and arch based; a row's `cv` is compared with
    `kClassifierRevision`. **Check owed (owner 12-18):** nothing else marks a record stale. Verified:
    `classification_stale` is set only at `:2073`, from that comparison, and only cleared elsewhere
    (`:2138`, `:2435`, `:2444`, `:2497`, `:2546`, `:2774`, `:2886`).
  - `:2057-2078` restore a complete row from an older classifier as **Ready, advertised,
    classification_stale = true**, then queue it to the stale tail (`:2161-2168`).
  - A cache hit publishes `ModelReady` at once (`:2103`).
  - `publish_name_locked` (`:965-982`) publishes the NAME of every entry that is not Failed, Pending
    included (`:2151`). So the name maps also hold unready entries.
  - `hasher_loop` `:2183-2241`.
  - `process_entry` `:2383-2658`:
    - A reread keeps the entry Ready and listed (`:2389-2406`).
    - A failed reread with an I/O error keeps it listed and stale (`kept_stale`).
    - A changed FileVersion withdraws the entry and re-hashes it.
    - A reread publishes no per-file event unless the kind changed (`:2624-2635`).
  - `await_ready` `:2953-2975` treats `Ready && !stale` or `Failed` as done.
  - The list accessors `:3018-3134` filter on Ready. `list_zimage_dits` / `list_flux2_dits` /
    `list_anima_dits` (`:3192`, `:3230`, `:3268`) do NOT.
  - `stats()` `:3001` counts the catalogue LoRAs; glucose reports `loras_total` 371.
- `src/dispatcher.cpp`, waits after acceptance:
  - SDXL `resolve_seed`: a checkpoint that is Pending or Hashing → `prioritize` + `await_ready(5 min)`
    (`:1102-1106`). A LoRA that is Pending, Hashing or stale → `await_ready(2 min)` (`:1147-1152`), then
    throws "SDXL lora is not ready or compatible" (`:1155-1158`).
  - Generic resolve `:1580-1737`:
    - "accept: model scan still running" bounce (`:1639`, classified Capacity).
    - Checkpoint `await_ready(5 min)` `:1643-1653`; LoRA `await_ready(2 min)` `:1698-1708`.
    - Arch mismatch `:1712-1725`.
  - `ckpt_resolve_cache_` `:1598-1622` is a second resolve cache, validated by size+mtime only.
  - `:2368-2377` walks `vaes_dir` on its own.
- `src/content_digest.cpp:105` `file_content_identity`: a process-wide, lazy, per-path full-file hasher
  used on the JOB path for files outside the registry. `include/foxburrow/model_source.hpp`
  `ModelSource::content_tag()` hashes lazily and throws if the file changed.
- `src/prompt_embeddings.cpp` (629 lines), EmbeddingStore, a whole second registry:
  - its own inotify watch;
  - its own `sha256<TAB>size<TAB>time<TAB>path` index file;
  - its own sweep and hashing;
  - `has()` / `snapshot()` / `load()`, and its own clip_l/clip_g validity test.
- Directory listings with no hash or header check:
  - `available_names()` in `upscaler_cache.cpp:229`, `tagger_cache.cpp:257`, `bgremover_cache.cpp:182`,
    `embedder_cache.cpp:204` and `text_embedder.cpp:485`;
  - `vae_cache.cpp:270` (`content_tag`).
  - Each walks the directory on EVERY call and tests only that files exist.
- `src/host_warmer.cpp:167-172`, `:267-272`, `:361`, `:548-552`: its own Pending/Hashing → prioritize checks.

##### Engine: what is advertised

- `build_ops_advertisement` (`dispatcher.cpp` ~`:3580-3847`):
  - `models_available` groups come from per-kind registry lists plus the five side-cache listings.
  - `job_kinds` is derived from those: Generate needs any image model; Hires needs any upscaler; Video needs
    LTX or H3 checkpoints; Edit needs `moss_edit_available()`.
  - Comment there: "VLMs and standalone VAEs don't have an enumerable cache".
- `src/config_runtime.cpp`:
  - `model_groups_for` (`:17-118`) REPEATS the same per-kind enumeration for card gates.
  - `apply_gpu_model_gates` (`:143-290`) drops "h3" only when no H3 DiT exists. It checks the DiT only, not
    its text encoder or VAEs, and only after `discovery_complete()`.
- `src/http_server.cpp`:
  - `ws_push_inventory` `:1938-2061`: checkpoints, LoRAs paged at 4000, then `inventory_done` with
    `private_loras` and `embeddings`. `limits.upscalers` comes from `available_names()`.
  - `InventoryDeltaBroadcaster` `:1573-1872`:
    - coalesces at 500 ms;
    - looks up each CHANGED NAME and adds it if Ready, else removes it;
    - broadcasts to topic `status`, the same frame for every session (`:1840`).
  - The status frame repeats `models_available` (`:3743-3765`).
  - welcome `~:6178-6440`.
- Glucose live (GET `/api/v1/status`, 12-18):
  - `job_kinds` true for every kind;
  - 2,925 `.safetensors` under `~/models/loras`: 370 catalogue files and 2,555 under `private/`.

##### Engine: intake

- `validate_models_ready` (`http_server.cpp:4882-4921`):
  - Refuses a checkpoint or LoRA whose status is not Ready, with code `model_not_ready` (`:2393`, `:2836`;
    training `:3004`; REST `:7117`).
  - Does NOT look at `classification_stale`, so a stale LoRA passes intake and then waits 2 min in the
    dispatcher.
  - Resolves `sha256=HEX` and checks `model_sha256`.
  - The same code and text are used for "unknown" and "not finished hashing" ("is not available (unknown
    or not finished hashing)"). The rejection is already ONE rejection.
- `resolve_prompt_embeddings` `:4930-5000` asks `EmbeddingStore::has`.
- `events.hpp` `classify_error`: "unknown checkpoint", "unknown lora", "lora failed", "not found" and
  "no text encoder" → `ModelNotFound` (`:263-273`); "accept: ..." → `Capacity`.

##### Bot: availability readers (every one found)

- `FoxPlacement.cs`: "The one answer to 'can a burrow, or the fleet, run this job'". Contains `Needs.Of`,
  `LackOn` (Worker, Model, Embed encoder, TextEncoder, Loras, Embeddings, Size), `CanRun`, `LackAmong`,
  `LorasNeverServed`, `AwayMayRun`, `ImageSizeNeverServed`. It reads `FoxBurrowLedger.BurrowSnapshot`:
  - `HoldsModelFor` `:260` (pictures via `FoxModel.IsServedBy`);
  - `HasAllLoras` `:291`;
  - `HasAllEmbeddings` `:294`.
- `FoxQueue.cs:1260-1440` `CheckWorkerAvailability` + `UnavailableComponents`: a SECOND copy of the same
  test, written on `AvailableLoras`. Its only caller is `FoxGenerate.EnsureWorkerAvailable`
  (`FoxGenerate.cs:32-50`), called from `:2061`, `:2835` and `CmdGenerate.cs:282`. It refuses with
  `Generate.LorasNotColocated` / `NoWorkersForTaskDetail` / `NoWorkersForTask`.
- `FoxModel.cs`:
  - `IsServedBy` `:194`; `IsAvailable` `:442`; `HasOnlineWorker` `:447`; `GetWorkersRunningModel` `:450`;
    `GetAvailableModels` `:501`.
  - `_workersRunningModel` is a DUPLICATE state, kept by `RegisterFromBurrowInventory` / `UnregisterWorker`
    / `WorkerWentOffline`, and read only by the ReloadModels prune (`:861`).
- `FoxGenerate.cs`:
  - `:2244-2263`: an unknown model, or one with no online server → `Generate.NoWorkers` ("There are no
    workers available..."). This is the Tier 8 defect: an invented model gets the "no workers" text.
  - `:2402-2550` prompt half, in order:
    - `NormalizeLoraTags` → missing;
    - `Generate.LoraIncompatible`;
    - the **LoRA rescue** `:2478-2510`: admits LoRAs held by an online burrow's `AvailableLoras` OR an
      OFFLINE burrow's `LastKnownLoras` within `LoraRescueGraceSec` (900 s; commit 44e0efbc, 2026-09-01);
    - `Generate.LoraMissing` ("❌ The following LORAs are not available: {MissingNames}.{Suggestions}"), the
      unknown-LoRA text.
  - `:1994-2012` video: `FoxPlacement.LorasNeverServed` → `NoWorkersForTaskDetail`.
- Lists and search:
  - `FoxLORAs.cs:1997-2008`: suggestions pool from online workers' `AvailableLoras` on
    `GetWorkersRunningModel`;
  - `:2366-2378`: did-you-mean over all workers' `AvailableLoras`, offline ones included;
  - `web/FoxWebLoras.cs:41`: online ? `AvailableLoras` : `LastKnownLoras`. This is "which burrows hold it",
    shown marked offline; a legitimate file-presence reader;
  - `:112` and `:305`: "Available";
  - `web/FoxWebModels.cs:20`, `LLM/functions/GetModels.cs:29`, `commands/CmdModels.cs:90/379/608`: all use
    `GetAvailableModels` / `IsAvailable`;
  - `web/FoxWebModelTypes.cs:44`: `Supported = RunsHere`, a static flag.
- Trainer:
  - `FoxLoraTraining.cs:724` `IsServedBy`;
  - `FoxLoraTraining.Spread.cs:350` `HoldsLora && AvailableLoras.Contains` (the "ready" step);
  - `:438` `HasPrivateLora || HoldsLora` (presence, for sync);
  - `:1044` `AvailableLoras.Contains`.
- Presence ("is the file there") readers:
  - `FoxBurrowWorker.HoldsLora` / `LoraFileStemFor` (live, else last known);
  - `FoxLORAs.IsHeldAnywhere` `:2548`, used for the CivitAI re-key;
  - `FoxWebLoras.cs:501`, `:792` (install state per server).
- `FoxBurrowWorker.AddressEmbeddingsByContent` `:506`: an embedding this burrow turns out not to hold is
  SENT AS WORDS with a log warning. That is a silent fallback at the user.

##### Bot: the accepted-job race today (3.3)

1. Claim refused with `model_not_ready`. `OnClaimResult` (`FoxBurrowWorker.cs:6550`) maps it to
   `AffinityStale`. The job gets a 3 s cooldown on that burrow (`DispatchAffinityBackoffSec`) and other
   candidates are tried (`FoxQueue.Dispatch.cs:1622-1636`). When every candidate declines, it backs off 3 s
   and is offered again, forever, while the burrow still advertises the item (`:1780-1794`). It never ends.
2. If the item leaves every advertisement, the job is unplaceable. The structural timer
   (`StructuralFailSecFor`, `:166`) is an hour for pictures (owner 2026-10-09) or 120 s for EMBED. Then
   `GiveUpUnplaceableAsync` (`:134`) → `SetError(..., ModelNotFound)` → FATAL → cancelled and refunded
   (`FoxQueue.cs:3828-3846`, refund `:4216-4232`). The text is Lack-specific ("No available worker has the
   required LoRA(s): ..."), not the unknown text.
3. A run-time failure (the dispatcher's `await_ready` times out, or "unknown lora" at resolve) arrives as a
   job event classified `ModelNotFound` → FATAL at once, refunded. No other burrow is tried, even when one
   holds the file ready. **This is the defect the plan asked about: it fails without trying a burrow that
   has the file.**

##### 3.4 today

- Both bots connect to the same five burrows. Test `workers` rows 38/40/41/43/47 and prod rows 41/42/43/45/47
  point at the same URLs (read 12-18).
- **Test DB `lora_servers`:**
  - row 2, "Silver (local)", 127.0.0.1, `lora_path = /home/makefoxbot/models/loras`, worker 38 (glucose),
    `lora_default = 1`;
  - row 1, maltose's live `/usr/foxburrow/models/loras`, worker 40, enabled.
  - So every test-bot install is written into the directories that glucose and maltose serve to PROD.
- **Prod `lora_servers`:**
  - row 1, maltose (`lora_default = 1`);
  - row 2, glucose (`install_base_dirs = moss`);
  - row 3, sucrose (`moss`).
- The prod bot registers every LoRA a burrow advertises:
  - `FoxBurrowWorker.EnrichLorasInBackground` (`:4088-4120`) → `FoxLORAs.RegisterDetectedLoraAsync`
    (`FoxLORAs.cs:1335`), which writes a `lora_info` row when CivitAI knows the hash. That is how prod LoRA
    40352 (Kolors) appeared.
  - Checkpoints go through `FoxModel.RegisterFromBurrowInventory` (`:636-749`, rows created disabled).
- **Check 2 owed (every LoRA file named by hash):** NOT true on glucose. 174 of the 2,925 files are not
  `<64 hex>.safetensors`: 47 in `sdxl/pony`, 46 in `sdxl`, 31 at the root, 22 in `sdxl/nai`, 16 in `other`,
  5 in `sdxl/other`, 3 in `zimage`, 2 in `wan` and 2 in `sdxl/illustrious`. `private/` is all hashed.

#### Owner rulings that bind this item

All from `docs/plans/plan-missed-items-2026-12-18.md`, Item 3 (lines 12-125), unless marked.

**Burrow rules:**
- "Reject at intake with the SAME rejection as an unknown LoRA; no new reason type; the job-event format is
  unchanged."
- "Call `prioritize` silently."
- "Remove the dispatcher's `await_ready` for LoRAs and models."
- "Advertise only hashed-and-ready entries; a `classification_stale` entry is not advertised."
- "Report 'on disk, not hashed' separately, only for install, sync and copy checks."
- "Track no failed state for the bot."
- "A ready LoRA of the wrong family keeps its own refusal."

**Bot rules:**
- Available = hashed and ready on at least one ONLINE burrow, answered by ONE function used by every reader:
  job assignment, request acceptance, lists and search, web pages, the chatbot's tools, the trainer's
  "ready" step.
- Places that mean "is the file there" ask that question by name.
- Refuse at request time exactly as for an unknown LoRA: same text, no job made, nothing charged, no new
  strings.
- Absent from lists.
- Never hold a job waiting for a LoRA.
- Never strip a LoRA.

**Owner 12-18:**
- "The burrow never waits for its LoRAs before serving." LoRAs join one by one.
- "Staleness is the cache's version number, never the build." The number rises only when the classifier's
  answers change.
- "Models are treated as LoRAs": "We don't want a user waiting on burrow A to hash shit if burrow B could
  have taken the work." Remove `dispatcher.cpp:1105`, `:1646`.
- "We should really unify all of these to the same load-hash-check system, and the bot should never queue
  work to a burrow that doesn't have ALL components ready."
- **Who checks what, SETTLED:** "Don't make the bot check the detailed things... we don't allow users to
  change most of those internal things". The bot checks only the model, each LoRA and each prompt
  embedding. The burrow folds VAEs, upscalers, text encoders and video/audio parts into whether it
  advertises the model or capability. Burrow intake still tests the whole job.
- **Unified loader (A.1 / 9.1):** designed with this one, one identity and one state per file. This design
  gives the identity and the state; the loader consumes them.

**Memory (binding):**
- `bot-never-strips-loras`; `never-fall-back-silently`; `no-waiting-after-acceptance`.
- `bot-residency-authority`: additive wire only.
- `lora-files-hash-only-name-rule`; `lora-content-addressing`: glucose's `~/models/loras` is prod's too, and
  test installs leak into the prod catalogue.
- `same-models-all-burrows`; `fix-models-offline-not-runtime`; `never-memory-only-storage`;
  `bot-never-detects-schema-state`; `callback-shapes-never-change`; `plural-strings-need-every-language`.

**Owner 2026-10-09 (`FoxQueue.Dispatch.cs:155-158`):** an unplaceable job waits an hour, because "burrows
that go down in just the wrong way ... are put right within the hour far more often than not".

**Brief rules:** no silent fallback, no env-var tunables, no guessed sizes, no magic values, unused code
removed, nothing memory-only that must survive a restart, admin jobs get no privilege, warnings are errors,
no `!`.

#### Research

**Content-addressed stores, and publishing only what is complete:**
- **containerd content store.**
  - https://pkg.go.dev/github.com/containerd/containerd/v2/core/content : "until ingestion is complete, its
    content is not visible through Provider or Manager". `Commit` verifies the expected size, and the
    digest when one is given. An in-progress ingest is visible only through `Status`/`ListStatuses`.
  - This is the model for "Ready = visible; Pending = known only to install/sync checks" (burrow rule 5).
- **containerd namespaces.**
  - https://containerd.io/docs/2.2/namespaces/ : "Namespaces allow multi-tenancy within a single daemon";
    names and metadata are separate per namespace, and content is "still shared via content addresses".
    Namespaces are "an administrative construct that is not meant to be used as a security feature".
  - Its "shared" vs "isolated" content modes (containerd ops docs, https://containerd.io/docs/main/ops/ ):
    in isolated mode a namespace must supply the bytes before the blob is visible to it.
  - This is the model for 3.4: per-namespace visibility over one content-addressed directory tree, chosen
    by the client's declared namespace. The requirement is isolation of catalogues between two cooperating
    bots, not security, which matches containerd's stated scope.
- **Bazel Remote Execution API.**
  - https://github.com/bazelbuild/remote-apis/blob/main/build/bazel/remote/execution/v2/remote_execution.proto
    : the client "must first upload all of the inputs" before `Execute` names them. A server returning an
    ActionResult "SHOULD ensure that any blobs referenced ... are available". `FindMissingBlobs` answers
    which digests are absent.
  - This is the model for the bot asking ONE question ("which of these hashes are missing?") and for the
    burrow's typed `missing` list.
  - Bazel caching overview: https://bazel.build/remote/caching (CAS keyed by the SHA-256 of the contents).
- **git objects.** https://git-scm.com/book/en/v2/Git-Internals-Git-Objects : an object is named by the
  hash of its header and content. This supports the owner's hash-only file names: the name is the identity,
  so a rename can never change what a job gets.
- **Nix.** https://nix.dev/manual/nix/2.28/store/store-object/content-address : a content-addressed path's
  digest "is solely computed from the file system object graph", and verification recomputes it. A path is
  registered valid only after its references are valid (Lix `registerValidPath`,
  https://git.lix.systems/puck/lix/raw/commit/59682e618805701f9c249736514df6db457895f9/src/libstore/store.cc
  : "It would be a violation of the store invariants if we registered info.path as valid while some of its
  references are invalid").
  - This is the model for "a model is advertised only when its fixed parts are ready": a store object is
    valid only with its references.
- **IPFS pinning.** https://docs.ipfs.tech/concepts/persistence/ : pinned data is kept from garbage
  collection; a node shares what it stores. Supports advertising only held, complete content.

**Change detection and re-hash policy:**
- **git racy-git.** https://git-scm.com/docs/racy-git : git trusts cached stat data (mtime, ctime, size,
  inode, uid, gid, mode) to skip re-hashing. A file modified within the same timestamp tick as the index
  write ("racily clean") is re-checked by content. `st_dev` is NOT compared by default because it "is not
  stable on network filesystems".
  - The registry's FileVersion already includes ctime (which a user cannot set) and dev.
  - Its 5 s settle gate for sweep-found files plays the racy-git role: a file still being written is not
    hashed until it is quiet.
  - The design keeps both. It adds nothing, since the existing stamp is at least git's.
- **fs-verity.** https://docs.kernel.org/filesystems/fsverity.html : a constant-time file digest
  (`FS_IOC_MEASURE_VERITY`) on ext4, f2fs and btrfs only; the file becomes read-only.
  - The burrows' model trees are on ZFS (memory `sucrose-zfs-root`, `glucose-zfs-arc-tuning`), which the
    page does not list. Rejected, so the requirement wins.
  - dm-verity is block-device level and read-only, which does not fit a library that grows. Rejected for
    the same reason.
- **BLAKE3 / Bao.** https://github.com/BLAKE3-team/BLAKE3 : "an order of magnitude faster than ...
  sha256sum", a Merkle tree, verified streaming with Bao.
  - Rejected as the identity: the whole fleet, the CivitAI hashes and `lora_info.hash` are SHA-256
    (`FoxLORAs.cs:2472`, "the same value as CivitAI's SHA256"). A second digest would be a second identity,
    against "one identity per file".

**Readiness and service discovery:**
- **Kubernetes probes.** https://kubernetes.io/docs/concepts/configuration/liveness-readiness-startup-probes/
  : "Readiness probes determine when a container is ready to accept traffic". A failed one removes the Pod
  from the EndpointSlices, and a not-ready pod receives no traffic. Readiness is separate from liveness, and
  never a restart.
- **EndpointSlices.** https://kubernetes.io/docs/concepts/services-networking/endpoint-slices/ :
  `ready` = serving and not terminating. Routing reads that one condition.
  - This is the model for: one state per file; routing (the bot) reads only Ready; a re-reading file is
    "not ready", not "dead" (the bot keeps no failed state).
- **Envoy xDS.** https://www.envoyproxy.io/docs/envoy/latest/api-docs/xds_protocol : "Since Envoy's xDS APIs
  are eventually consistent, traffic may drop briefly during updates". Make-before-break order: dependencies
  (clusters) first, then what refers to them, then removal of stale ones. ACK/NACK name the version a client
  is on.
  - This is the model for the delta order: a part becoming ready publishes the dependants after it. A part
    going away withdraws the dependants in the SAME frame. The bot's view converges, and the race that is
    left is answered by a typed refusal (3.3), not by waiting.

**The lookup-then-use race in schedulers and model servers:**
- **Omega.** https://research.google/pubs/omega-flexible-scalable-schedulers-for-large-compute-clusters/ :
  "parallelism, shared state, and lock-free optimistic concurrency control". A scheduler acts on its copy of
  the state, and the commit is validated against the truth; on conflict it re-plans. Optimistic concurrency
  in general (https://en.wikipedia.org/wiki/Optimistic_concurrency_control): a validation failure rolls back
  and restarts.
  - This is exactly the bot (scheduler) with its copy of the inventories, and the claim (commit) validated
    by the burrow's intake. On conflict: refresh the copy (drop the item from that burrow's view) and
    re-place AT ONCE, not after a cooldown.
- **Ray.** https://docs.ray.io/en/latest/ray-core/scheduling/index.html : Ray "prefers available nodes that
  have a task's large arguments stored locally"; otherwise "Ray might run the task somewhere else". This is
  locality as a preference. Here it is a hard requirement (a burrow without the LoRA cannot run it at all),
  so it is a filter, never a fallback.
- **Triton.** https://github.com/triton-inference-server/server/blob/main/docs/user_guide/model_management.md
  : models that fail to load are "UNAVAILABLE" and "will not be available for inferencing". When a reload
  fails, "the already loaded model will be unchanged". In-flight requests on a removed version complete. POLL
  mode "is not recommended for use in production environments".
  - The repository index API
    (https://github.com/triton-inference-server/server/blob/main/docs/protocol/extension_model_repository.md)
    reports `state` and `reason` per model and can be filtered to "ready".
  - This supports: unready never serves; a job already running on a file keeps its opened mapping (the
    registry's ModelSource FileVersion check already makes a changed file a fresh identity).
- **KServe ModelMesh.** https://github.com/kserve/modelmesh : copies of a model are placed by recency and
  load, and a failed load is retried on a different pod (Alibaba's ModelMesh documentation,
  https://www.alibabacloud.com/help/en/asm/sidecar/multi-model-inference-service-using-model-service-mesh ).
  This supports the 3.3 rule: a burrow that cannot serve the item hands the job to another holder at once.

**Where the web and the requirements disagree (the requirements win):**
- Kubernetes lets a terminating-but-serving endpoint take traffic when nothing else can.
- ModelMesh loads on demand.
- The owner's rulings forbid both here: never wait for hashing; never route to a burrow without the file.

#### The duplication search

Every separate "is this file usable" state machine, and what the design does with it:

| # | Mechanism (file:line) | What it decides | Design |
|---|---|---|---|
| 1 | ModelRegistry `HashStatus` + `classification_stale` (`model_registry.hpp:180,253`) | checkpoints, LoRAs, family parts | KEPT as THE state; the flag becomes the state `Rereading` |
| 2 | EmbeddingStore watcher/index/sweep/hash (`prompt_embeddings.cpp`) | embeddings | DELETED; registry kind `Embedding`; the store keeps only `load()` of vectors |
| 3 | `UpscalerCache::available_names` (`upscaler_cache.cpp:229`) | upscalers | DELETED; registry kind `Upscaler` |
| 4 | `TaggerCache::available_names` (`tagger_cache.cpp:257`) + `resolve` layout probe | taggers | listing DELETED; registry kind `Tagger`; layout probe becomes its classifier |
| 5 | `BgremoverCache::available_names` (`bgremover_cache.cpp:182`) | bg removers | DELETED; kind `BgRemover` |
| 6 | `EmbedderCache::available_names` (`embedder_cache.cpp:204`) | vision embedders | DELETED; kind `VisionEmbedder` |
| 7 | `TextEmbedderCache::available_names` (`text_embedder.cpp:485`) | text embedders | DELETED; kind `TextEmbedder` |
| 8 | `vaes_dir` walk (`dispatcher.cpp:2368-2377`) + `resolve_vae_path` | standalone VAEs | DELETED; kind `StandaloneVAE` |
| 9 | `file_content_identity` lazy hash (`content_digest.cpp:105`) | identity of non-registry files | job-path hashing DELETED; identity is the registry entry's sha256 |
| 10 | `ckpt_resolve_cache_` (`dispatcher.cpp:1598-1622`) | checkpoint resolve, size+mtime | DELETED; the registry lookup is the cache |
| 11 | `host_warmer.cpp:167,267,361,548` status checks | warm hints | replaced by `registry.is_ready()` + `prioritize` |
| 12 | `await_ready` (`model_registry.cpp:2953`, callers `dispatcher.cpp:1105,1151,1646,1701`) | waits after acceptance | DELETED with every caller |
| 13 | `validate_models_ready` (`http_server.cpp:4882`) + `resolve_prompt_embeddings` | intake | becomes `check_job_ready`, which reads the same state as advertising |
| 14 | `list_zimage/flux2/anima_dits` (`model_registry.cpp:3192,3230,3268`) | lists not filtered on Ready | fixed by #16 (they go through it) |

Every advertisement list, and what the design does with it:

| # | List (file:line) | Design |
|---|---|---|
| 15 | `build_ops_advertisement` `models_available` + `job_kinds` (`dispatcher.cpp:~3580-3847`) | built from ONE `ReadyInventory` |
| 16 | `model_groups_for` (`config_runtime.cpp:17-118`) | DELETED; card gates read the same `ReadyInventory` groups |
| 17 | `apply_gpu_model_gates` h3/moss/embed erasures (`config_runtime.cpp:143-290`) | h3 and embed erasures DELETED (folded readiness); the sm_89 MOSS card rule stays (a card property, not a file) |
| 18 | `ws_push_inventory` checkpoints/LoRAs/private/embeddings/`limits.upscalers` (`http_server.cpp:1938-2061`) | built from `ReadyInventory` for the session's namespace |
| 19 | `InventoryDeltaBroadcaster` per-name lookups (`http_server.cpp:1573-1872`) | becomes a DIFF of two `ReadyInventory` snapshots per namespace |
| 20 | status `models_available` (`http_server.cpp:3743-3765`) | same snapshot |
| 21 | welcome lists (`http_server.cpp:~6178-6440`) | same snapshot |
| 22 | REST `/api/v1/models`, `/api/v1/loras` | same snapshot |
| 23 | `moss_offered_checkpoints` (`http_server.cpp:~120`) | same snapshot (MOSS DiT + parts via the bundle resolver) |

The bot's duplicates:

| # | Mechanism (file:line) | Design |
|---|---|---|
| 24 | `FoxQueue.CheckWorkerAvailability` + `UnavailableComponents` (`FoxQueue.cs:1260-1440`), `FoxGenerate.EnsureWorkerAvailable` (`:32-50`) | DELETED; FoxPlacement's request check |
| 25 | `FoxModel._workersRunningModel` + its three writers | DELETED; the prune reads `IsServedBy` |
| 26 | `FoxModel.HasOnlineWorker` / `IsAvailable` / `GetAvailableModels` | re-pointed at FoxPlacement (one function) |
| 27 | LoRA rescue (`FoxGenerate.cs:2478-2510`) | the online half becomes the one function's name→hash step; the offline half is DELETED (see Owner decision 1) |
| 28 | `FoxLORAs.cs:1997-2008`, `:2366-2378` suggestion pools over `AvailableLoras` | re-pointed at the one function |
| 29 | `FoxWebLoras.cs:112,305`, `FoxWebModels.cs:20`, `GetModels.cs:29`, `CmdModels.cs:90,379,608`, `FoxWebModelTypes.cs:44` | re-pointed at the one function |
| 30 | `FoxLoraTraining.Spread.cs:350,1044`, `FoxLoraTraining.cs:724` | the one function per burrow |
| 31 | `HoldsLora` / `LoraFileStemFor` / `IsHeldAnywhere` / `FoxWebLoras.cs:41,501,792` / `Spread.cs:438` | kept as presence readers, renamed to say so (`HasLoraFile`), fed the burrow's pending list |
| 32 | eight burrow `HttpClient`s: `BurrowResultClient.cs:17`, `FoxLoraTraining.cs:76`, `FoxBurrowWorker.cs:782,833,1112`, `LLM/BurrowLlm.cs:548`, `FoxLoraArchive.cs:268`, `web/FoxWebLoraTrainingModule.cs:166` | ONE `FoxBurrowHttp` (needed to stamp the namespace header everywhere; see 3.4) |
| 33 | refusal texts `Generate.NoWorkers`, `NoWorkersForTaskDetail` (user LoRAs), `LorasNotColocated` vs `LoraMissing` | unknown/unready model → `Generate.ModelUnavailable`; unknown/unready LoRA → `Generate.LoraMissing`. `NoWorkers` and `LorasNotColocated` are deleted from all five resx. `NoWorkersForTask` and `NoWorkersForTaskDetail` stay ONLY for the bot's own turbo LoRA |
| 34 | `AddressEmbeddingsByContent` sending unheld embeddings as words (`FoxBurrowWorker.cs:506`) | the silent fallback is DELETED: the claim is withdrawn from that burrow and re-placed |

The engine's error classification already folds "unknown checkpoint / unknown lora / lora failed / not found /
no text encoder" into one class (`events.hpp:263-273`). The design adds a typed `missing` field instead of
more string rules, so no new string matching appears (brief: prefer typed values).

#### Alternatives considered and why each lost

1. **Keep the side caches and add a hash to each `available_names()`.** That is six more hashers beside the
   registry: exactly the duplication the owner ruled out ("unify all of these to the same load-hash-check
   system"). Lost.
2. **Keep stale entries advertised (today's design, `model_registry.cpp:2057-2062`).** Its reason is real: a
   classifier bump on maltose would otherwise withdraw ~37,000 LoRAs for the length of the re-read. But the
   owner ruled "a `classification_stale` entry is not advertised" and "LoRAs join one by one". Lost.
   Mitigated instead:
   - a per-revision table so a bump re-reads only the kinds whose answers changed;
   - a re-read queue served before full hashes;
   - ordering by last use (design E2).
3. **Burrow waits briefly for a hash that is nearly done.** Forbidden ("never waits", "models are treated as
   LoRAs"). Lost.
4. **3.4 on the bot only: the prod bot ignores LoRAs it did not install.** A hash-named file says nothing
   about who installed it. Hand-dropped files (the A1111 convention `RegisterDetectedLoraAsync` exists for)
   would vanish. The old prod bot would keep the leak until it is rebuilt. Lost.
5. **3.4 by giving the test bot its own burrows.** The owner's arrangement is that the test bot shares the
   production burrows (memory `test-bot-cache-map-contradicts-prod`). A second fleet doubles the GPUs. Lost.
6. **3.4 by advertising every LoRA with a `namespace` field and letting each bot filter.** Simpler on the
   burrow, but a prod bot still on old code would keep registering test installs until it is updated, and
   intake would accept a foreign hash. Burrow-side filtering isolates at once on burrow rollout, with no
   prod-bot change at all (the prod bot sends no header, and sees the default namespace only). Lost to the
   burrow-enforced design.
7. **The namespace in the WebSocket `hello`.** The burrow pushes welcome and the first inventory before
   hello is read (`http_server.cpp:100` comment, `:5377`), so the first inventory would be unfiltered. Lost
   to a request header read at the upgrade and on every REST call.
8. **BLAKE3 or fs-verity identities.** See Research: a second identity, or not on ZFS. Lost.
9. **Bot holds an accepted job for a burrow that is hashing the file (the prioritized one).** Forbidden
   ("never hold a job waiting for a LoRA"). Lost.

#### The design

##### E1. One state per file (engine, `model_registry.hpp/.cpp`)

**Data.**
```cpp
enum class HashStatus { Pending, Hashing, Rereading, Ready, Failed };
```
- `Rereading` replaces `ModelEntry::classification_stale`. The field is deleted.
- An entry is USABLE iff `status == Ready`. Rereading entries carry their sha256 and old classification
  (for logs only) and are not advertised, not resolvable by a job, and not counted Ready.
- New `ModelKind`s, each with its directory role in `ModelRegistry::Config`:
  - `Embedding` ← `[dirs] embeddings`;
  - `Upscaler` ← `upscalers` (`.pth`, `.pt`, `.safetensors`, as `is_upscaler_file`);
  - `Tagger` ← `taggers`;
  - `BgRemover` ← `bgremovers`;
  - `VisionEmbedder` ← `embedders`, when not `is_qwen3_dir`;
  - `TextEmbedder` ← `embedders`, when `is_text_embedder_dir`;
  - `StandaloneVAE` ← `vaes`.
- For these roles the kind comes from the directory role, and the classifier step is the cache's existing
  validity test, moved into the registry's classify step:
  - EmbeddingStore's clip_l/clip_g test;
  - the tagger layout probe (`tagger_cache.cpp:215-243`), PILOT2 needing `tags.json`;
  - `model.safetensors` + `tokenizer.json` for text embedders.
- `.pth` upscalers are hashed and kind-by-role, with no safetensors header read. Their loader already parses
  them at load.
- **Multi-file units.** The registered entry is the weight file. Its `name` is the unit's name (the
  directory name for `<dir>/<name>/model.safetensors`, else the stem). Its sidecars (`tags.json`,
  `tokenizer.json`) are listed in `ModelEntry::sidecars` with their FileVersions.
  - A watcher event on a sidecar sets the owning entry back to Pending (classification redone, hash kept
    when the weight file's FileVersion is unchanged).
  - A missing sidecar makes the classification Unknown, with the reason, so the unit is not offered. This is
    the existing silent-drop log path for Unknown.
- **The revision table** replaces the `untouched_by_N` chain (`:1977-2037`):
  ```cpp
  struct RevisionChange { int revision; bool (*touches)(const CachedRow&); };
  constexpr RevisionChange kRevisionChanges[] = { {9, ...}, {10, ...}, {11, ...}, {13, ...}, {14, ...}, {15, ...} };
  ```
  - A row with `cv = c` is current iff no entry with `c < revision <= kClassifierRevision` touches it.
  - The predicates are the existing ones, moved verbatim: 9 = LoRA with arch anima; 10 = Unknown / Z-Image
    LoRA / MossDiT / under a moss dir; 11 = Unknown; 13 = Unknown or LoRA; 14 and 15 = Unknown or LoRA.
  - A future bump adds ONE row. This writes down the owner's "the number rises only when the classifier's
    answers change", and a reviewer can check a bump against its row.
- **Last use, persisted.** The `.fpcache` row gains `lu` (the UTC day number of the last job that resolved
  the file). It is written by `note_used(path)` from `check_job_ready` at most once per file per UTC day
  (compare the in-memory `last_used_day` with today, `floor<days>(system_clock::now())`, UTC by
  definition in C++20). It rides the
  existing fpcache flush, so no new file and no new write path.

**Order of work (`hasher_loop`).** Three queues, in strict order: `prioritized_` (from `prioritize`), then
`reread_` (Rereading entries, sorted by `lu` descending, then path), then `fresh_` (Pending). The stale tail
`stale_tail_` is deleted, because `reread_` is it.
- Re-reads come first because each is a header read (`process_entry` re-hashes nothing when `sha256` is set,
  `:1971-1972`), and each one returns an item to the advertisement. A fresh hash of a 6 GB checkpoint would
  hold dozens of re-reads back.
- `fire_inventory_settled` keeps its meaning: discovery done and `fresh_` empty.

**Scan restore (`scan_directory` `:2057-2078`).** A complete older row is restored with `status = Rereading`
(not Ready), its name NOT published, and queued to `reread_`. A current row is restored Ready and published
as today.

**`publish_name_locked` (`:965-982`)** publishes names only for Ready entries. Pending, Hashing and
Rereading entries live in `by_path_` only.
- `find_checkpoint` / `find_lora` / `find_lora_by_sha256` therefore return only usable entries, as the old
  comment at `http_server.cpp:4882` claimed and did not do.
- A new `find_any_by_stem(kind, stem)` serves the "on disk, not hashed" report.

**`process_entry`.**
- A reread runs with `status = Rereading`.
- On success: Ready, and the name is published, which fires `ModelReady` (it is now an advertisement change).
- On an I/O failure it stays Rereading and is retried by the sweep (it is never advertised meanwhile: no
  `kept_stale`).
- On a content defect: Failed.

**Deleted:** `await_ready`, `ready_cv_`, `classification_stale`, `stale_tail_`, the `untouched_by_N` chain,
and the unfiltered list helpers (replaced by E3).

##### E2. Re-read cost on a classifier bump (answered, with a measurement step)

- **What is withdrawn.** A bump withdraws only the rows its `kRevisionChanges` entry touches. A bump that
  changes LoRA answers (13, 14, 15 did) withdraws every LoRA, and they rejoin in last-use order, so the
  LoRAs people use come back first.
- **Duration.** Owed by the plan ("re-read duration, for the record only"). It is measured by Test T2 on
  glucose:
  - 2,925 LoRA files; per-file header-read time times file count gives the window;
  - maltose's window is that per-file time times its LoRA count (~37,000), on maltose's own I/O. The 970 s
    startup class in the `:2043-2048` comment is the upper bound already seen there.
- **No burrow waits.** Jobs for LoRAs not yet back go to burrows that have them ready (3.3). With
  `same-models-all-burrows` there is normally another. A bump is rolled one burrow at a time (prod-ops
  stagger) for that reason, and the rollout note says so.

##### E3. One readiness snapshot, with folded parts (engine)

**`ReadyInventory`** (new, `include/foxburrow/ready_inventory.hpp`, built by
`ModelRegistry::ready_inventory(const Namespace&)` under the registry's shared lock):
```cpp
struct ReadyItem { std::string name; std::string sha256; ModelKind kind; std::optional<ModelFamily> lora_arch;
                   bool v_pred, ztsnr; std::optional<int> steps; };
struct ReadyInventory {
  std::uint64_t generation;                       // registry_generation_ at build time
  std::vector<ReadyItem> checkpoints;             // only those whose bundle resolves (below)
  std::vector<ReadyItem> loras;                   // catalogue LoRAs whose arch's pipeline is advertised
  std::vector<std::string> private_lora_hashes;
  std::vector<std::string> embedding_hashes;      // Ready Embedding entries passing the clip test
  std::map<std::string, std::vector<std::string>> model_groups;  // today's models_available group names
  JobKindSet job_kinds;                           // typed enum set, rendered to today's JSON map
  std::vector<std::string> pending_stems;         // Pending/Hashing/Rereading LoRA + embedding stems (rule 5)
};
```

**Folded parts: one resolver per family, shared with the job.** The dispatcher's bundle resolution (the code
behind `first_*_vae`, `first_*_text_encoder`, the LTX four files, H3 TE + video VAE + audio VAE + tokenizer,
MOSS TE + Flux2VAE + tokenizer + distillation) becomes one function:
```cpp
std::expected<Bundle, MissingPart> resolve_bundle(const ModelRegistry::ReadView&, const ModelEntry& dit);
```
`MissingPart { ModelKind kind; std::string why; }`.
- `ready_inventory` lists a DiT or checkpoint only when `resolve_bundle` succeeds.
- The dispatcher calls the SAME function at load. The advertisement and the job cannot disagree about which
  parts a model needs (the Nix "valid only with its references" rule).
- An SDXL checkpoint's bundle is itself plus the `[vae]` override when one is configured.
- A LoRA is listed only when the family of its `lora_arch` has at least one listed model. A `wan` or
  orphan-arch LoRA (Tier 8.5) is then absent everywhere, and the bot never shows it.
- Job kinds:
  - Generate needs any listed image model;
  - Hires needs a Ready `Upscaler`;
  - Upscale needs a Ready `Upscaler`;
  - Tag needs a Ready `Tagger`;
  - BgRemove needs a Ready `BgRemover`;
  - Embed needs a Ready `VisionEmbedder`;
  - TextEmbed needs a Ready `TextEmbedder`;
  - Video needs a listed LTX or H3 model;
  - Edit needs MOSS's edit bundle, via `moss_edit_available()` rewritten on `resolve_bundle`.

**Consumers, all switched to the snapshot (#15-#23):**
- `build_ops_advertisement` takes `const ReadyInventory&`. The per-card gates (`expand_into`,
  allow/deny) filter its `model_groups` exactly as they filter `model_groups_for` today, which is deleted.
- `apply_gpu_model_gates` keeps only card properties: MOSS needs sm_89. The h3 and embed erasures are
  deleted; folded readiness covers them.
- `ws_push_inventory`, welcome, status `models_available`, REST `/api/v1/models` and `/api/v1/loras`, and
  `limits.upscalers` all read the snapshot.

**Deltas: snapshot diff, make-before-break (`InventoryDeltaBroadcaster`).**
- On any registry change (the existing coalesced callback, 500 ms), it builds `ready_inventory(ns)` for each
  namespace that has a connected session, and diffs it with that namespace's previous snapshot:
  - added/removed checkpoints and LoRAs (by name, with sha256 as today);
  - `renamed` (same sha256, new name: today's rename semantics);
  - `private_loras` and `embeddings` (full lists when changed, as today);
  - `pending` adds and removes (new, additive).
- A part becoming ready adds its dependants in the same frame. A part going away removes them in the same
  frame (Envoy make-before-break; no frame ever lists a model whose part is gone).
- The frame goes to each session of that namespace via a new
  `WSManager::broadcast_by_namespace(topic, std::function<std::optional<std::string>(const Namespace&)>)`.
  It replaces `broadcast({"status"}, f)` at `:1840`. Sessions are grouped by namespace, and the frame is
  rendered once per namespace.
- Cost: one walk of `by_path_` (glucose ~3,000 entries) per namespace per coalesced change. That is
  microseconds against the 500 ms coalesce window; Test T6 records it.

##### E4. Intake refuses at once (engine, `http_server.cpp`)

`validate_models_ready` + `resolve_prompt_embeddings` become one function:
```cpp
struct MissingItem { MissingKind kind; std::string name; std::string sha256; };   // kind: Model|Lora|Embedding|Part
std::optional<Refusal> check_job_ready(ModelRegistry&, const Namespace&, GenerateParams&);
// Refusal { std::string text; std::vector<MissingItem> missing; }
```
For each item it checks the following, under one shared lock:
- **Model.** `find_checkpoint` (Ready only, after E1); `sha256_is_requested`; visible to the session's
  namespace; and `resolve_bundle` succeeds.
- **LoRA.** A name or `sha256=HEX` resolves to a Ready, visible entry. The wrong-arch refusal stays where it
  is and keeps its own text (rule 7).
- **Embedding.** Each `<emb:HEX>` is a Ready, visible `Embedding` entry.

On a miss it does three things:
1. `prioritize(path)` silently for every entry that exists on disk but is not Ready (`find_any_by_stem` /
   by sha);
2. `note_used` is not called;
3. it returns the refusal with code **`model_not_ready`** and the same text family as today ("... is not
   available (unknown or not finished hashing)"), plus the additive JSON field
   `"missing": [{"kind":"lora","name":"...","sha256":"..."}]`.

There is no new code and no new reason type, as ruled. `sha256` is empty for a name the burrow does not
know at all. Old bots ignore the field.
- Callers: WS claim (`:2836`), REST generate (`:2393`), training (`:3004`) and REST (`:7117`), each now
  passing the session's or request's namespace.
- On success `check_job_ready` calls `note_used` for each item.

##### E5. No waiting after acceptance (engine, `dispatcher.cpp`)

- **Deleted:** `:1102-1106`, `:1147-1152`, `:1643-1653`, `:1698-1708` (the `await_ready` blocks), the
  "accept: model scan still running" bounce at `:1639`, and `ckpt_resolve_cache_` (`:1598-1622`).
- At resolve time the item can only be absent if it changed after intake (file replaced or deleted). The
  resolver throws:
  ```cpp
  struct MissingItemError : std::runtime_error { MissingItem item; };
  ```
  Its message starts "unknown lora: " / "unknown checkpoint: " / "unknown embedding: ", so
  `classify_error` gives `ModelNotFound` as today: an unchanged event format for old bots.
- The job-event failure frame gains the additive field `missing` (same shape as E4), filled from
  `MissingItemError`.
- `resolve_bundle` failing at load throws `MissingItemError{Part, ...}` the same way.

##### E6. Namespaces (3.4, engine)

**Path rule (generalises `is_private_lora`).** Under any LoRA or embedding directory:
- `<dir>/ns/<name>/...` belongs to namespace `<name>`;
- everything else to the default namespace (empty name);
- `private/` keeps its meaning inside either (`<dir>/private/...`, `<dir>/ns/<name>/private/...`).

```cpp
struct Visibility { std::string ns; bool is_private; };
Visibility visibility_of(const std::filesystem::path&) const;   // prefix tests on strings built once
```
`<name>` matches `[a-z0-9_-]{1,32}`. A directory under `ns/` that does not match is logged once at scan and
its files are not registered: a visible refusal, never a silent one. `is_private_lora` becomes
`visibility_of(p).is_private`, with one implementation.

**Session namespace.**
- Read from the HTTP request header `X-Foxburrow-Namespace` at the WebSocket upgrade (`:6150`) and on every
  REST request, by one helper `request_namespace(const Request&) -> std::expected<Namespace, std::string>`.
  An invalid value gets HTTP 400 (REST) or a refused upgrade with the reason. Absent means default.
- Stored in `WSSession` beside `result_rest_support`.
- A session of namespace N sees default + N. A default session sees default only. `ready_inventory(ns)`
  applies exactly that filter, and so does `check_job_ready`. A foreign item is "unknown", with the same
  refusal.

**Writes.** `PUT /api/v1/loras/private/<sha256>` from a session of namespace N writes under
`<primary>/ns/N/private/`. Delete requests act only on files visible to the requester's namespace.

**Logs.** `ws hello` logs the session's namespace. One line per connection; the log is how an operator sees
which bot is which.

##### E7. "On disk, not hashed" (rule 5)

`inventory_done` and deltas carry `pending` = the stems of Pending, Hashing and Rereading LoRA and Embedding
entries visible to the session. For installs, stems are sha256 (E8 renames the rest).
- The bot uses it ONLY in the presence readers (#31).
- No Failed list is sent (rule 6).

##### E8. Hash-only names (check 2, offline fix)

The 174 non-hash-named LoRA files on glucose are renamed to `<sha256>.safetensors` while the burrow keeps
serving:
- `relocate_path` keeps an entry whose inode, size and mtime are unchanged (`model_registry.cpp:2706`);
- the bot's catalogue names LoRAs by hash (`FoxLORAs.cs:1350-1357`).

The sha256 comes from GET `/api/v1/loras`. The same check runs on maltose and sucrose by the owner's order
(no ssh from a design agent). This is an operations step under `fix-models-offline-not-runtime`, with no code
change.

##### B1. One availability function (bot, `FoxPlacement.cs`)

FoxPlacement already says it is "the one answer". It becomes literally that, over the ledger snapshots of
ONLINE burrows (`FoxBurrowLedger.BurrowSnapshot`):
```csharp
internal enum ItemKind { Model, Lora, Embedding }
internal readonly record struct ItemRef(ItemKind Kind, string Key, string? Sha256);   // Key: model name / LoRA hash / embedding hash
internal static bool IsReadyOn(int burrowId, ItemRef item);                            // that burrow, online, holds it ready
internal static bool IsAvailable(ItemRef item);                                        // any online burrow
internal static IReadOnlySet<string> AvailableLoraHashes();                            // for lists and search
internal sealed record Unavailable(string? Model, IReadOnlyList<string> Loras, IReadOnlyList<string> Embeddings);
internal static Unavailable? CheckRequest(Needs needs);                                // null = one online burrow holds ALL
```
- `CheckRequest` uses `LackAmong(onlineSnapshots, needs)` (existing) and names what the BEST burrow (the one
  holding the most) lacks. This is today's `LorasNotColocated` logic, moved into FoxPlacement so there is
  one copy.
- **Model identity:** name plus file hash, exactly `IsServedBy`'s rule (`FoxModel.cs:194`), now read from the
  snapshot's `ModelsByGroup` + `CheckpointHashes`.
- **LoRA identity:** sha256. The online half of the old rescue becomes the name→hash step: a typed LoRA
  name resolves through the catalogue, OR through an online burrow's file name (`TranslateLoraFiles`).
  Today's admitting of uncatalogued files held by an online burrow stays.
- **Callers switched:**
  - `FoxModel.IsAvailable` = `IsEnabled && FoxPlacement.IsAvailable(model)`.
  - `HasOnlineWorker`, `GetAvailableModels`, `GetWorkersRunningModel` delegate to it.
  - `_workersRunningModel` and its writers are deleted; the ReloadModels prune (`:861`) reads `IsServedBy`.
  - Every reader in #26-#30.
  - `FoxWebModelTypes.cs:44`: `Supported` = some online burrow advertises a model of that type.
- **Request time (`FoxGenerate`):** `EnsureWorkerAvailable` becomes `RequireAvailable(user, needs)`, which
  throws `FoxUserException` with:
  - an unknown or unavailable model → `Generate.ModelUnavailable` (no `{ModelName}` argument; existing
    string);
  - unknown or unavailable LoRAs → `Generate.LoraMissing` with `MissingNames` and the existing `LoraDidYouMean`
    suggestions, which now read only available LoRAs.
  - It replaces `:2244-2263` (the `model is null || !HasOnlineWorker` branch) and the separate `LoraMissing`
    branch, so unknown and unready are one code path.
  - It runs before any charge (today's order: availability is tested before the token charge in
    `EnqueueAsync`). No job row, no charge.
- **Video:** `CheckVideoLoras` keeps `NoWorkersForTask(Detail)` ONLY for the bot-added turbo LoRA. A user's
  own LoRA goes through `RequireAvailable` like a picture's.
- **Strings deleted from all five resx:** `Generate.NoWorkers`, `Generate.LorasNotColocated`. No string is
  added.
- **Presence readers renamed:** `HoldsLora` → `HasLoraFile(sha)`, true for ready OR pending on that burrow
  (pending from E7); `LoraFileStemFor` likewise. Callers: install, sync, copy, re-key and the edit card.
  `FoxWebLoras.cs:41` keeps showing offline burrows' last-known holdings, marked offline. That is a
  presence view, and it says so.

##### B2. Embeddings named in a prompt

`FoxEmbeddings.RequiredHashes` looks names up only among embeddings `FoxPlacement.IsAvailable`. See Owner
decision 3 for what a catalogued name held by no online burrow becomes. `AddressEmbeddingsByContent` no longer
sends an unheld embedding as words: if `notHeld` is non-empty, the claim on this burrow is withdrawn with
outcome `Absent` (B3) and the job re-placed. That cannot strand a job, because placement required the
embedding.

##### B3. The accepted-job race (3.3, bot)

**New typed claim outcome** `ClaimOutcomeKind.Absent` (`FoxBurrowWorker.OnClaimResult`):
- `model_not_ready` WITH a non-empty `missing` array → `Absent(missing)`;
- `model_not_ready` WITHOUT it (an old burrow) → `AffinityStale` as today, for rollout compatibility.

**On `Absent` (`FoxQueue.Dispatch`):**
1. `worker.NoteAbsent(items, inventorySeq)`. Each item is removed from that burrow's live held sets
   (`_loraFiles` via `PublishLoraFiles`, `CheckpointHashes`, `_embeddingHashes`) and the ledger snapshot is
   republished.
   - This is the Omega "refresh the copy". Every job, not only this one, now avoids that burrow for the
     item.
   - The burrow re-adds the item in a later delta when it becomes Ready (it was prioritized by intake). A
     re-add is accepted only if its delta sequence is newer than the one recorded at `NoteAbsent`, so a
     delta already in flight cannot undo the absence.
2. The job is re-placed IN THE SAME PASS: no cooldown, because the burrow is now structurally excluded.
3. If no online burrow holds all items ready, go to the terminal rule below.

**Run-time `missing` (job-event failure with class `ModelNotFound` and a `missing` field), in `SetError`:**
- The same `NoteAbsent`.
- Then re-queued at once, uncounted (`RetryDate = now`, the `WontFitForever` pattern at `FoxQueue.cs:3780`),
  so the dispatcher places it on a holder.
- Without the field (an old burrow): FATAL, as today.

**Terminal rule (one place, `FoxQueue.Dispatch` unplaceable path).** When the job's lack is Model, Loras or
Embeddings:
- **No burrow holds it, online or last known:** `GiveUpUnplaceableAsync` at once, with the unknown text
  (`Generate.LoraMissing` with the names, or `Generate.ModelUnavailable`) and class `ModelNotFound` →
  FATAL → cancelled and refunded (`FoxQueue.cs:4216-4232`). The job never waits for a hash.
- **Only an offline or away burrow's last-known inventory holds it:** the existing structural timer (the
  owner's hour, 2026-10-09). That is waiting for a BURROW, not for a LoRA. See Owner decision 2.

**Never strips a LoRA:** placement only filters burrows. The prompt, the LoRA list and the stored job are
never edited.

**Failure modes, each with its handling:**
1. *The advertisement says ready; intake says missing (the race).* `Absent` → re-placed at once elsewhere,
   or ended refunded with the unknown text.
2. *Every holder answers missing.* Each answer removes that holder; when none is left, terminal, refunded.
   It is bounded by the number of burrows; no loop.
3. *A burrow re-advertises and refuses again (flapping file).* Each refusal is a new `NoteAbsent`; each
   re-add needs a newer delta. A job is offered at most once per re-add, so the loop runs at the speed of
   the file's real changes, never at the 3 s cooldown.
4. *The file is deleted while the job runs.* A run-time `MissingItemError` → `missing` → re-queued
   uncounted → another holder.
5. *A model file is replaced under the same name (a new sha).* The intake sha check gives `missing`
   (Model, new sha); `NoteAbsent` drops the old hash. The delta carries the new sha256, which
   `FoxModel.IsServedBy` compares against the catalogue hash, so the burrow stays excluded for that model
   until the catalogue agrees.
6. *A foreign-namespace hash* (a prod job naming a test-installed LoRA by hash). Intake says missing, so
   handled as in 1.
7. *A claim reply after the bot gave up.* Out of scope here; Tier 5.5.
8. *The burrow goes offline mid-claim.* The existing offline path; the held sets are wiped by
   `OnOfflineCleanup`.
9. *An old burrow during rollout.* No `missing` field, so the old behaviour (AffinityStale / FATAL). No
   regression.

##### B4. 3.4 on the bot

- **Setting.** `FoxSettings` key `BurrowNamespace` (the database settings table, read live as every setting;
  never an environment variable). Test DB: `test`. Prod DB: absent, meaning default.
- **One burrow HTTP client** (`FoxBurrowHttp.cs`, new; it replaces the eight in #32):
  - one `SocketsHttpHandler`, so connection pooling and HTTP/1.1 are as today;
  - per-call timeouts through a linked `CancellationTokenSource`, carrying each caller's current timeout
    unchanged;
  - `Send(FoxBurrowWorker, HttpRequestMessage, TimeSpan timeout, CancellationToken)` adds
    `X-Foxburrow-Namespace` when the setting is set;
  - `BurrowLlm` keeps its per-burrow handler settings by passing them through `FoxBurrowHttp.ClientFor`.
- The WebSocket: `ClientWebSocket.Options.SetRequestHeader` at `FoxBurrowWorker.cs:2358`.
- **Install target (data, test DB only, done by the main session):**
  - `lora_servers` row 2 `lora_path = /home/makefoxbot/models/loras/ns/test`;
  - row 1 `lora_path = /usr/foxburrow/models/loras/ns/test`.
  - The SFTP install (`FoxLoraServer.UploadFileAsync`) is unchanged.
- **Migration of files already leaked (one-off, operations):**
  - Candidate list: hashes in the test DB's `lora_info` whose `lora_edits` ADD (an install) came from the
    test bot, and that have NO prod `lora_info` row (read-only queries on both, prod narrow and indexed by
    `hash`).
  - Each candidate file under the shared directory is moved into `ns/test/`, and the owner decides about
    the prod rows such files created (40352 is already removed).
  - The burrow's `relocate_path` keeps the hash; the delta removes the LoRA from prod and adds it to test.

##### Wire and rollout compatibility

| Change | Old bot + new burrow | New bot + old burrow |
|---|---|---|
| `missing` in claim_error / failure event | ignored; old AffinityStale/FATAL | absent field → old path |
| `pending` in inventory / delta | ignored | absent → presence readers use ready only (as today's live set) |
| stale entries unadvertised, folded parts | bot simply sees fewer items; placement already honours lists | n/a |
| namespace header | prod bot sends none → default; isolation immediate | test bot's header ignored by old burrow → behaves as today until the burrow is updated |
| intake refuses stale at once | old bot: AffinityStale loop until the delta re-adds it (bounded by the reread) | n/a |

No callback data shape changes. No database schema changes. The test DB setting and `lora_servers` rows are
data.

#### Step-by-step implementation plan

Order: engine first (every change is additive or a tightening on the wire), then the bot, then the data
moves. Commit and push after each step is written (owner rule); no build until the whole engine part is
written.

1. **E1 state.**
   - `HashStatus::Rereading`; delete `classification_stale`.
   - `publish_name_locked` publishes Ready only.
   - Scan restore → Rereading.
   - `process_entry` reread path; three queues; `kRevisionChanges`.
   - `.fpcache` `lu` + `note_used`.
   - Delete `await_ready`, `ready_cv_`, `stale_tail_`.
2. **E1 kinds.**
   - New ModelKinds and Config dirs; role classifiers moved from the caches; sidecars.
   - Delete EmbeddingStore's watcher, index, sweep and hasher (keep `load()`, fed by registry paths).
   - Delete the five `available_names()` and the `vaes_dir` walk.
   - Caches resolve through the registry.
   - Delete `file_content_identity`'s job-path hashing; `content_tag` uses the entry sha256.
   - `host_warmer` via `is_ready`.
3. **E3.**
   - `resolve_bundle` per family, shared by the dispatcher.
   - `ReadyInventory` + `ready_inventory(ns)`.
   - Switch #15-#23; delete `model_groups_for` and the h3/embed gates.
   - `InventoryDeltaBroadcaster` as a snapshot diff + `broadcast_by_namespace`.
4. **E4 + E5.**
   - `check_job_ready` (typed `missing`), with its four callers.
   - Delete the dispatcher waits, the scan bounce and `ckpt_resolve_cache_`.
   - `MissingItemError` → failure event `missing`.
5. **E6 + E7.**
   - `visibility_of`; `request_namespace` at the upgrade and on REST; `WSSession` namespace.
   - Private writes under `ns/N`; delete scoped.
   - `pending` in the inventory and deltas.
6. **Engine audit, build, glucose tests T1-T8** (one build, when steps 1-5 are complete). Restart glucose
   (owner rule: always restart glucose after a build).
7. **Bot B1.**
   - FoxPlacement API; `RequireAvailable`; delete #24, #25 and the offline rescue.
   - Switch #26-#30; the presence renames (#31).
   - Strings deleted from the five resx.
8. **Bot B2 + B3.** `Absent` outcome, `NoteAbsent` with the delta sequence, the same-pass re-place, the
   run-time `missing` in SetError, the terminal rule, and the `AddressEmbeddingsByContent` change.
9. **Bot B4.** `FoxBurrowHttp` (#32 consolidated); WS header; the `BurrowNamespace` setting.
10. **Bot audit, build, test bot restart, tests T9-T14.**
11. **Data (main session):**
    - test `lora_servers` rows to `ns/test`;
    - the `BurrowNamespace = test` setting in the test DB;
    - the leaked-file migration list and the moves (shared directories: the owner names the time);
    - the E8 renames on glucose.
12. **Rollout** (owner's order, prod-ops stagger glucose → sucrose → maltose, one burrow at a time). Tell the
    owner the prod bot commits to restart; the prod bot needs no change for 3.4 isolation.

#### Tests

All engine tests run on glucose with the running daemon (GET-only checks plus targeted jobs from the test
bot); bot tests on the test bot. Each proves one point.

- **T1 Stale is not advertised, and rejoins.**
  - Set: during the step-6 restart of glucose (daemon stopped), lower one LoRA row's `cv` in that
    directory's `.fpcache` by one (back up the file first; restore it after the test).
  - Pass: GET `/api/v1/loras` lacks the hash right after start, and lists it after its reread. The log shows
    one reread.
  - A job naming it in that window gets `model_not_ready` with `missing` and no wait.
- **T2 Re-read duration (for the record, plan check 5).** Measure for the record only.
  - On glucose, restart with a build whose `kClassifierRevision` row touches LoRAs (a test build, never
    deployed).
  - Record: time from start to the last LoRA Ready, and the per-file mean, from the log's reread lines.
  - Extrapolate to maltose's count, and write both into this file's Risks.
- **T3 Folded parts.**
  - Rename glucose's H3 audio VAE away (`mv`, same filesystem), then back.
  - Pass: the H3 checkpoints leave `models_available.h3_checkpoints` and `job_kinds.video` reflects LTX only,
    in ONE delta; both return in one delta after the rename back.
- **T4 Intake, no wait.**
  - Copy a new LoRA (a copy of an existing one with one byte changed in the metadata, giving a new hash) into
    the LoRA dir and submit a test-bot job naming it within the hashing window.
  - Pass: an immediate `model_not_ready` + `missing`, and the log shows `prioritize`. No dispatcher wait line
    exists any more (grep `await_ready`: no matches in the source).
- **T5 Side kinds.**
  - Pass: GET status lists upscalers, taggers, bgremovers, embedders and text embedders identically to
    before (diff against the pre-build capture).
  - A non-safetensors junk file named `x.safetensors` in `upscalers/` is Unknown, logged, and not listed.
- **T6 Delta cost.** A log line on each delta build: entries walked and microseconds. Pass: under 1 ms on
  glucose.
- **T7 Namespaces.**
  - Place a LoRA copy under `~/models/loras/ns/test/`.
  - Pass: a WS client sending no header (curl upgrade with a GET-only inventory read) does not list it; one
    with `X-Foxburrow-Namespace: test` does.
  - A default-namespace job naming its hash gets `model_not_ready` + `missing`.
- **T8 Run-time missing.**
  - Pick a LoRA L held by glucose and one other burrow. Submit a test-bot job naming it, routed to glucose
    (the other burrow busy), and `mv` L's file out of the tree on glucose as soon as the claim is logged,
    before the resolve stage.
  - Pass: the failure event carries `missing`, and the job finishes on another burrow holding L.
- **T9 Request-time refusal.**
  - Test bot: request with a nonexistent LoRA name, then with a LoRA held only by an offline burrow, then a
    nonexistent model via the chatbot.
  - Pass: the texts are `LoraMissing`, `LoraMissing` and `ModelUnavailable`; no queue row; no token change.
- **T10 Absent re-place.**
  - With two burrows holding L, make glucose's copy unready (T4 method) after the bot has it listed.
  - Pass: the job lands on the other holder in the same pass (log: `Absent`, no 3 s cooldown).
- **T11 Absent terminal.** As T10 with only one holder. Pass: cancelled at once, refunded (token balance
  restored), and the text is `LoraMissing`.
- **T12 Embedding not held.** Pass: a job whose placement chose a burrow that has since dropped the embedding
  is re-placed, not sent as words (log: no "sent as words").
- **T13 3.4.**
  - Test-bot install of a CivitAI LoRA.
  - Pass: the file lands under `ns/test/`; the test bot lists it; a default-namespace inventory (curl, no
    header) does not; the prod catalogue gets no row (prod read-only query by hash).
- **T14 Lists.**
  - Pass: web LoRA page "Available", the chatbot GetModels, `/models` and `FoxWebModelTypes.Supported` agree
    with `FoxPlacement.IsAvailable` for a sample of 20 items (a log dump from the test bot's admin command).
- **Final:** one full testset run on glucose at the end (memory `foxburrow-testset`).

#### Risks

1. **A classifier bump withdraws a library's LoRAs for the length of the re-read** (maltose: up to the 970 s
   class).
   - Prevention: the revision table re-reads only touched kinds; re-reads go first and in last-use order;
     the rollout is staggered so other burrows serve meanwhile.
   - Detection: the registry logs the Rereading count at start and when it reaches 0. T2 gives the number.
2. **A folded-part mistake hides a whole family** (for example, `resolve_bundle` demands a part the job does
   not need).
   - Prevention: the advertisement and the job share `resolve_bundle`, so a wrong demand also fails the job
     path, which the testset catches.
   - Detection: T3 and T5 diffs against the pre-build capture.
3. **Namespace header missing on one bot code path** (a REST call outside `FoxBurrowHttp`).
   - Prevention: all eight clients are deleted, and a grep for `new HttpClient` in burrow code is part of the
     audit.
   - Detection: the burrow logs each request's namespace at debug level, and test-bot jobs on `ns/test` LoRAs
     fail visibly (`missing`), never silently.
4. **`NoteAbsent` removes an item the burrow really has** (a burrow intake bug). The next delta re-adds it
   only when newer, so a lying burrow keeps refusing while others serve. Detection: the bot logs each
   `Absent` with burrow, item and sequence; repeated pairs are visible.
5. **Delta diff cost on maltose (~37,000 LoRAs)** per namespace. One walk per coalesced change, two
   namespaces. T6 gives glucose's per-entry time; maltose's cost is its entry count times that.
   - The bar is 1% of the 500 ms coalesce window (5 ms) on maltose's count.
   - If T6's per-entry time puts maltose above that bar, step 3 is changed BEFORE rollout. The registry
     then keeps each namespace's `ReadyInventory` up to date entry by entry, in the same place it publishes
     names (`publish_name_locked` and its removal twin), instead of rebuilding it.
   - Either way it is one implementation, chosen by the measurement, never both.
6. **Leaked test files moved while prod users use them.** A test-installed LoRA a prod user found and used
   disappears from prod. The migration list is shown to the owner before any move (Owner decision 4).
7. **Old prod bot + new burrow during rollout:** stale items refused at intake trigger the old AffinityStale
   3 s loop until the reread re-adds them. This is bounded by the reread, which is the old behaviour's
   worst case anyway.

#### Owner decisions

1. **The offline LoRA rescue** (`FoxGenerate.cs:2478-2510`, commit 44e0efbc, `LoraRescueGraceSec` 900 s).
   - Your 12-18 rule says available means ready on an ONLINE burrow. The rescue admits LoRAs held only by a
     burrow that has been offline for up to 15 minutes, so users were not refused through a library burrow's
     restart.
   - **Recommendation: delete the offline half, as ruled.** Requests naming library-only LoRAs are then
     refused while the library burrow restarts.
   - Evidence: `same-models-all-burrows` makes that case rare, and the ruling is explicit and newer.
2. **An accepted job whose only holder went offline.**
   - **Recommendation: keep your hour (2026-10-09)** for that case only. It waits for a burrow, not a hash.
   - Every case where no burrow holds the item at all (online or last known) ends at once, refunded, with the
     unknown text.
3. **A catalogued embedding that no online burrow holds.**
   - The burrow's rule for an unknown embedding name is that it stays a word ("a name nothing knows is
     text", `http_server.cpp:4928`). Treating "held nowhere" exactly as unknown makes it a word, silently.
   - Refusing needs a text, and no existing string fits (`LoraMissing` says "LORAs"). Adding one breaks "no
     new strings" and needs all five languages.
   - **Recommendation: refuse, with one new string `Generate.EmbeddingMissing` in all five languages**, since
     a silent word breaks "never fall back silently". If you keep "no new strings", the design treats it as
     an unknown word and logs it.
4. **Files the test bot already put in the shared LoRA directories.** **Recommendation: move them into
   `ns/test/` from a list shown to you first**, because a prod user may already use one. Prod catalogue rows
   they created are yours to keep or remove, as with 40352.
5. **The unknown-model text.** There are two existing candidates; no new string either way.
   - **Recommendation: `Generate.ModelUnavailable`** ("The selected model is not available right now. Please
     try a different /model."), because it reads right both for a model that never existed (Tier 8's
     chatbot case) and for one no burrow has ready.
   - `Generate.ModelDisabled` ("no longer available") stays for a model an admin switched off.

## DESIGN 2.2: the template discards (a and b already fixed; c: layout facts rule S9, uniform RRDB tiling, R3 divisibility)

### Design 2.2: the plan-template discards with no root cause (2026-12-18)

This design includes searching every bit of code for duplication and correcting it.

#### Summary

- (a) SDXL VAE decode tile=0 1024x680 (R4) and (b) H3 VAE decode R2 "7 MiB aten::bmm" are already fixed
  (8d38d78b, and A1's Meta linear bias path); the current build 1ef234eb confirms both with live checks.
  Nothing to build for them.
- (c) the 08:21:52 upscale discard has a proven root cause. LibTorch's `Tensor::contiguous()` decides
  "alias or copy" in inline header code BEFORE any operator is dispatched. When the tensor is already
  contiguous, no `aten::contiguous` runs, so no rule runs and no guard is recorded. The RRDB crop is a
  full-extent view exactly when the tile divides both sides. So the variant traced at 1536x1024 (no copy in 6
  alternatives) was taken at 1632x1280, where 4 of those alternatives copy.
- This is a class: any decision LibTorch makes from a tensor's cached layout flags (contiguity,
  channels-last, non-overlapping-and-dense, stride order), whether in model code, in header code or inside a
  kernel, is invisible to the trace unless a rule ports it. The fix is one new rule, S9: a tensor whose flags
  could differ at another binding has its flags derived symbolically and recorded as guards when something
  uses it. It is checked against LibTorch's real flags (R1).
- It also covers: the uniform RRDB program (canvas at the output's size, no crop), fb::is_contiguous's missing
  stride guards, and R3's division entries, which never test ceildiv exactness.

#### What the code does today (file:line, read 12-18 on HEAD 0a2efa3f; engine source unchanged since 1ef234eb
#### except 7f93683e, which removes unused code)

##### (c) the discard, step by step
- The log, glucose, run started 06:50:09 (line 178,999,233 of the 27.6 GB multi-run log), every line for the
  key `family=upscale op=rrdb batch=1 dtype=6 tile_pad=10 max_tile_batch=1 tile_override=0 channels_last=0
  alternatives=14 (tile 0, 768, 512, 384, 256, 192, 128, 96, 64, 48, 32, 24, 16, 12; grid 6 then 121)`:
  - 07:57:38 height=1152 width=1808, both cards: `trace "no variant yet"` (variant 1).
  - 08:01:11 height=1536 width=1024: `trace "no variant applies: variant 1: guard 25 does not hold at rule
    aten::contiguous"` (variant 2).
  - 08:21:52 height=1632 width=1280: `template+verify variant=2/2 reason="R3: a loop count class: loop count
    class 7 of loop 1"`, then at ERROR: "template discarded, the key is served by exact traces: verification:
    nonzero allocations: template 19250811, trace 19250815 [replays: first differing allocation 6900:
    100270080 bytes by aten::empty_strided = 512*floor((511 + 32HW + 8W + 8W(2H-1))/512) against 50135040
    by aten::empty = 512*floor((4W + 511 + 16HW + 4W(2H-1))/512); pools part after allocation 6903: 36224000
    against 609971200; 39436 allocations against 39440]".
  - 08:27:30/32: `exact-memo+check "exact: periodic check"` (the key is exact-only since).
  - The stage was `moss_esrgan` (MOSS enhance, caller fp32, contiguous): `inputs=[1x3x1632x1280]`,
    `traces=15`. The job chose tile=0, which both programs share, so it ran with a correct plan. The danger is
    a tiled choice (below, Risks).
- Simplified: 32HW + 8W + 8W(2H-1) = 48HW, which is the fp32 output of a 2x net (3 * 2H * 2W * 4 bytes).
  16HW + 4W + 4W(2H-1) = 24HW, the same picture in fp16. 48*1632*1280 = 100,270,080 and
  24*1632*1280 = 50,135,040, exactly the logged numbers.
- The forward, `rrdbnet_tiled_forward` (src/realesrgan.cpp:278-335). The canvas is
  `out_padded = fb::empty({B, C, y.count*y.core*scale, x.count*x.core*scale}, compute dtype, mem_format)`
  (:307), where `count = ceildiv(side, tile)` (rrdb_tile_grid :238-275). The end is
  `fb::narrow(fb::narrow(out_padded, 2, 0, H*scale), 3, 0, W*scale).contiguous().to(caller_dtype)` (:334).
  - When tile | H and tile | W, the two narrows span the whole canvas. The view is then contiguous and
    `contiguous()` returns `*this`. `.to(fp32)` reaches `_to_copy`, whose Preserve branch makes
    `empty_strided(self.strides)` for a non-overlapping, dense input: **aten::empty_strided, 48HW**.
  - Otherwise the view is strided. `contiguous()` dispatches `aten::contiguous` → clone → **aten::empty,
    fp16, 24HW**, then `_to_copy` → empty_strided 48HW.
- LibTorch 2.13 (the required version, CMakeLists.txt:148-158),
  `/home/makefoxbot/libtorch-2.13/include/ATen/core/TensorBase.h:136-142`:
  `TensorBase contiguous(MemoryFormat mf) const { if (is_contiguous_or_false(mf)) return *this; else return
  __dispatch_contiguous(mf); }`. `expect_contiguous` does the same (TensorBody.h:5464-5470,
  TensorBase.h:1030-1036). The flag is a cached TensorImpl field, recomputed from concrete sizes and strides
  in `_refresh_contiguous` (c10/core/TensorImpl.h:2719-2765; the algorithm is in c10/core/Contiguity.h).
- The trace sees only dispatched operators (`on_begin`/`end_operator`, src/plan_trace.cpp:259-386). The
  `aten::contiguous` rule (src/plan_rules.cpp:747-761) does decide symbolically (`symbolic_contiguous`
  :737-745, each stride compared with `call.decide`), but it **runs only when LibTorch copies**. That is why
  variant 1 (traced at 1152x1808: the 512 alternative copied) has "guard 25 at rule aten::contiguous", which
  fails at 1536x1024 where the 512 tile divides both sides. Variant 2 (1536x1024) recorded nothing for its
  six aliasing crops, because nothing was dispatched.
- Which alternatives alias. At 1536x1024 the tile divides both sides for {512, 256, 128, 64, 32, 16}. At
  1632x1280 (1632 = 32*51, 1280 = 32*40) only for {32, 16}. The difference is {512, 256, 128, 64}: 4 crops
  copy in the trace and not in the template. That is the logged "39436 allocations against 39440" and
  19250811 against 19250815. The first difference is the 512 alternative (alternative 2), after alternatives
  0 and 1, at replay index 6900. Every other tile copies, or does not, the same way at both sizes (768, 384,
  192, 96, 48, 24 and 12 divide 1536 but not 1024, and not 1280).
- Corroboration from the same build: the `channels_last=1 dtype=5` RRDB keys (the SDXL hires/upscale path)
  had 26 R3 verifications and periodic checks today with no discard. With a channels-last canvas, the crop's
  default-format `contiguous()` always copies (NCHW-contiguity is false for C = 3), so their program never
  depends on divisibility. Only the contiguous key could alias, and only it discarded.
- Why R3 did not separate the two sizes earlier. R3's division entry records, per FloorDiv/Mod node,
  `floor_mod(dividend, divisor) == 0` (src/plan_template.cpp:2077-2082). `ceildiv(a, b)` is built as
  `floordiv(a + b - 1, b)` (src/plan_expr.cpp:256; align_up :269-273 likewise). The entry for `ceildiv(W, 512)`
  therefore asks whether W = 1 (mod 512), never whether 512 | W. For even sides it is always "not a multiple",
  so the exactness that changes the program is never an R3 entry. The verification ran here only because the
  512 alternative's loop went from 6 to 12 passes (a new count class). Had that class been seen before, the
  wrong template would have answered unverified.
- `fb::is_contiguous` (src/plan_access.cpp:128-135), the sanctioned way for traced code to ask (the S1 query
  refuses raw `is_contiguous` reads, tools/plan_size_check/size_reads.query:5), guards only whether each
  symbolic size is 1. It does not guard the stride equalities, so it has the same hole for any strided view.
  Its traced callers are src/plan_access.cpp:314 (topk's dense flag), :569 (linear's flatten path), unet.cpp:188
  and :746, moss_dit.cpp:54, sdxl_components.cpp:827/865/1009/1099 (weights: constant layouts, unaffected), and
  anima_pipeline/ltx_text/moss_pipeline (host sources, constant).
- Other unguarded flag reads inside rules: the contiguous rule for ChannelsLast/ChannelsLast3d copies
  LibTorch's alias decision without deciding it (plan_rules.cpp:752-756). `fresh()` (plan_rules.cpp:47-62)
  takes the output's stride ORDER from LibTorch's tensor, and its comment says "R3's verification against full
  traces is what catches that". `clone_like` covers `_to_copy`, whose empty_strided-or-empty_like choice is
  read from the actual output (plan_rules.cpp:763). Also the linear rule's `input.is_contiguous()`
  (plan_access.cpp:555) and `fb::interpolate`'s area stand-in `t.suggest_memory_format()` (plan_access.cpp:537).

##### (a) SDXL VAE decode tile=0 at 1024x680 (design-unified-plan-system 12-16 testset 2 (e), :3359)
- Root cause found 12-16 (design :3549-3564): `torch interpolate` with a scale factor computed the output size
  in the C++ frontend (`_interp_output_size`), so the trace got plain integers and the upsample output was a
  constant (31,457,280 bytes at every size). Fixed in 8d38d78b (fb::interpolate with {2H, 2W} at every
  model-forward site). The class was closed in 0ea8fabb, where the S1 query refuses every other frontend
  call (design C1 :2117-2131, verified 12-17 as the plan_size_check target in ALL). The 12-16 crossing-off is
  at design :560-561 (target_sdxl_vae.ini, which includes 1024x680, 12/12 with no discard).
- Current build: `07:03:24 family=sdxl op=vae_decode cuda=0/1 width=1024 height=680 tile=0 batch=1
  outcome=template+check variant=1/1 reason="periodic check"` passed on both cards (a periodic check traces
  and compares with R4). `width=680 height=1024 tile=0` was answered at 07:01:06. GET /api/v1/plan:
  `sdxl vae_decode discards {}` over 5,635 answers and 700 variants. **Closed; no work.**

##### (b) H3 VAE decode R2 "7 MiB aten::bmm is no output's storage" (design :3363)
- Root cause found 12-16 (design A1 :1136-1152): Meta tensors count as tensor-subclass-like, so LibTorch's
  linear adds the bias out of place on Meta (`at::add`) and in place on CUDA (`add_`). The bmm result freed
  inside linear is Meta-only. fb::linear reproduces CUDA's decomposition. The class (A2) was enumerated over
  every isTensorSubclassLike use. A1 was verified 12-17 (target_h3_vae rounds 19 and 27, both streamed and
  resident).
- Current build: no "no output's storage" line since 06:50. The h3_vae_decode lines include two
  template+verify (608x512, 672x448) and one template+check (576x576), all passing. GET /plan:
  `h3 h3_vae_decode discards {}`. **Closed; no work.**

#### Owner rulings that bind this item
- "Any discard is a defect: fix it at once, audit, record." (owner's standing P3 check, repeated verbatim in
  the 12-17/12-18 transcripts, tx/chunk0xx).
- Plan item 2.2 (plan-missed-items-2026-12-18.md:341-349): the two old discards "shown fixed by a targeted run,
  or investigated and fixed". The 12-18 discard "goes with this item", and "P3 does NOT close clean" because of
  it.
- Governing law (docs/REQUIREMENTS.md:14): "work never OOMs; work always fits". A template that leaves out an
  allocation under-funds a stage.
- MEMORY: never fall back silently; no guessed sizes (bytes computed from shapes); fix all known issues before
  the next build; targeted tests per fix; research and reuse existing mechanisms; remove unused code; no
  env-var tunables; no vendoring (so no patched LibTorch).
- Owner 12-16: targeted tests, not the full set per fix (design :3566).

#### Research

- LibTorch 2.13 local headers (the engine's required version): TensorBase.h:136-142 (`contiguous` decides
  before dispatch), :269-289 (`is_contiguous`, `is_contiguous_or_false`), TensorBody.h:5464 and TensorBase.h:1030
  (`expect_contiguous`), TensorImpl.h:2719-2765 (`_refresh_contiguous`: rank 4 sets contiguous,
  channels-last-contiguous, strides-like-channels-last and non-overlapping-and-dense; rank 5 adds the 3d
  forms; any other rank sets contiguous and non-overlapping-and-dense), c10/core/Contiguity.h
  (`_compute_contiguous`: size-1 dimensions skipped, each stride compared with the running product). These are
  the exact algorithms S9 ports.
- PyTorch `_to_copy` and `to_will_alias`
  (https://raw.githubusercontent.com/pytorch/pytorch/main/aten/src/ATen/native/TensorConversions.cpp,
  ~356-402 and ~431-447). Preserve with `is_non_overlapping_and_dense()` gives `empty_strided(self.strides)`,
  else `suggest_memory_format()` then `empty_like`/`empty`. `to()` aliases when dtype and device match and
  the format is Preserve or equals `suggest_memory_format()`. This supports the empty_strided-against-empty
  reading of the log, and shows that `to` itself branches on flags (another consumer S9 must cover).
- PyTorch SymBool work ("Implement SymBool (#92149)",
  https://app.semanticdiff.com/gh/strisunshinewentingwang/pytorch/commit/5c6f5439b7e6a5e63a68b36b4cf093a00d46e8be;
  follow-up https://github.com/pytorch/pytorch/pull/94431): contiguity logic branches on sizes. PyTorch's answer for symbolic tensors is to make the
  flags symbolic and **guard only when contiguity is actually accessed**. That is S9's lazy rule, the proven
  design point. PR 157472 (https://github.com/pytorch/pytorch/pull/157472) adds `is_contiguous_or_false`:
  where a guard is not allowed, `contiguous()` assumes "not contiguous" and clones.
- PyTorch dev log "Guard-Free Dynamic Shapes"
  (https://docs.pytorch.org/devlogs/dynamic_shapes/2025-07-08-guard-free-dynamic-shapes/):
  `guard_or_false(stride == expected_stride)` means "take the general path" (copy) rather than specialise.
  "Usually not harmful". This supports making the RRDB program itself uniform (one general path) where the
  code is ours. Where it is LibTorch's, guards are the only sound option, as Dynamo does for backed symbols.
- PyTorch troubleshooting for data-dependent guards
  (https://docs.pytorch.org/docs/main/user_guide/torch_compiler/compile/dynamic_shapes_troubleshooting_guardon_errors.html):
  contiguity, reshape and broadcasting are the framework decisions that need symbolic treatment. That matches
  the set this design checks (reshape and broadcasting already decide symbolically: plan_rules.cpp:76-104,
  :381-409).
- Tracing compilers in general. TorchScript's `torch.jit.trace` records only the executed path and warns that
  control flow on values is frozen (https://docs.pytorch.org/docs/stable/generated/torch.jit.trace.html). JAX
  jit treats shapes as static and retraces per shape
  (https://docs.jax.dev/en/latest/jit-compilation.html). Both are the "no guards" extreme. The plan system
  sits between them, so every branch must be either a guard or keyed. Loop specialisation by trip-count class
  (the classes here, count_class plan_template.cpp:1910-1925) is the same idea as loop versioning: one code
  version per runtime condition, chosen by a runtime check (https://llvm.org/docs/Passes.html, "loop-versioning-licm": a
  versioned loop guarded by runtime checks of the assumptions it was specialised on). The condition must cover every fact the versions differ in, which is exactly
  what was missing here.
- Real-ESRGAN tiled inference (https://raw.githubusercontent.com/xinntao/Real-ESRGAN/master/realesrgan/utils.py,
  `tile_process`). Edge tiles are clamped with `min(ofs + tile, width)` (non-uniform), the canvas is
  `new_zeros` at exactly `scale *` the input size, each tile's core is copied in, and there is no final crop of
  the tile grid (only mod/pre-pad crops). The engine's uniform padded tiles are kept, because a group of tiles
  stacks on the batch axis. But writing straight into an output-sized canvas, as upstream does, removes the
  divisibility-dependent crop altogether.

#### The duplication search

Searched both repositories for every mechanism that decides or reads layout facts:

| Found | file:line | What the design does |
|---|---|---|
| `symbolic_contiguous` (contiguous, default format) | src/plan_rules.cpp:737-745 | Replaced by the one port `plan::layout_facts`; deleted. |
| `fb::is_contiguous` (size-1 guards only) | src/plan_access.cpp:128-135 | Becomes a call to `layout_facts` with guards; the size-1 loop deleted. |
| `is_one` (a derived size equal to 1, guarded) | src/plan_rules.cpp:74-77 | Kept; `layout_facts` uses it for the size-1 skip (one helper). |
| contiguous rule, channels-last path reading LibTorch's alias | src/plan_rules.cpp:752-756 | Decided from `layout_facts` for every format; the "decision differs" check is kept as part of the R1 facts check. |
| `order_of` / `fresh` (stride order read from LibTorch) | src/plan_rules.cpp:38-62 | Kept (the order of a settled input is structural); the comment is corrected: an unsettled input's order is guarded by S9 at the consumer. |
| `bias_fusable` / `linear_diverges_on_meta` raw `is_contiguous` | src/plan_access.cpp:548-556 | `input.is_contiguous()` → `fb::is_contiguous(input)` (bias is a weight: constant layout, kept). |
| area stand-in `t.suggest_memory_format()` | src/plan_access.cpp:537 | → new `fb::suggest_memory_format(t)` (from `layout_facts`, guarded). |
| `input_layout` dense test on stage inputs | src/plan_access.cpp:346-365 | Not traced (declared inputs, real tensors): unchanged. |
| `weight_dense` | src/plan_access.cpp:250 | Weights: constant layouts: unchanged. |
| R1 sizes/strides/offset check | src/plan_trace.cpp:333-352 | Extended (same failure path, `state->fail("R1: ...")`) to the facts check. |
| Guard recording `compare` / `RuleCall::decide` / `AskingRule` | src/plan_dim.cpp:130-138, src/plan_trace.cpp:912-922 | Reused: S9's comparisons go through `compare` under `AskingRule(op, false)`, so a failed guard names its consumer ("guard N does not hold at rule aten::_to_copy"). |
| Guard de-duplication by linear `std::find` | src/plan_template.cpp:983 | Replaced by a hash set over (lhs, rhs, rel) during compile (S9 adds guards; O(G^2) would grow). |
| R3 division entry (`division_zero`, `division_seen`) | plan_template.cpp:2077-2082, plan_cache.cpp:376-455, plan_store.cpp:257/610 | Generalised to two facts per node (jump, exactness); store format 7 → 8. |
| The S1 AST query (raw layout reads refused) | tools/plan_size_check/size_reads.query:5 | Kept as is. `contiguous()`/`expect_contiguous()` are NOT added: S9 covers their effect wherever it reaches an operator or an output (below), and refusing ~250 call sites would add churn and no cover. |
| A sibling crop pattern in our own code | realesrgan.cpp:147 (net's own pad crop), :334 | :334 replaced by the output-sized canvas. :147 is structural (pad keyed by residue: `2H0+2 ≠ 2H0` proves), so it is unchanged. |
| Bot repository | /home/makefoxbot/dev/bot | No plan-template code. Nothing found. |

No second implementation of the contiguity port remains after the change. `layout_facts` is the only one.

#### Alternatives considered, and why each lost

1. **Convert every raw `.contiguous()` to an `fb::contiguous` and refuse the raw form in the S1 query.** About
   250 call sites. It still misses decisions inside kernels (`_to_copy`'s Preserve branch, `to_will_alias`,
   TensorIterator's output order, the channels-last contiguous rule), and `fb::is_contiguous` itself was
   wrong. It covers part of the class at a high cost. Lost.
2. **Guard every tensor's flags at every operator.** Sound, but traces run up to ~3M operators (h3_vae_decode
   06:51:49 `operators=2977927`). Even 2 µs each adds seconds per trace. It would also guard views whose flags
   nothing reads, splitting variants for no reason. Lost to the lazy, unsettled-only form (PyTorch's own
   choice, PR 92149).
3. **Guard at view creation** (narrow/slice decide "length equals the extent"). Over-specialises (views whose
   flags never matter, such as a narrow feeding another narrow), and misses fresh layouts whose derived sizes
   may be 1. Lost.
4. **Key the RRDB alternatives by divisibility** (add "tile divides H/W" bits to `alternative.N.grid`,
   upscaler_cache.cpp:431-434). Fixes one family, multiplies keys, and leaves the class open. Lost. Making
   the program uniform does better for the family, and S9 closes the class.
5. **A custom Meta TensorImpl with a CustomStrides policy, to intercept `is_contiguous`.** ATen's factories
   make plain TensorImpls. Intercepting would need a patched LibTorch (no vendoring). Lost.
6. **Leave it to R3/R4.** That is what happened: a discard. Worse, an already-seen count class would have
   served the wrong template. The owner forbids tolerating discards. Lost.

#### The design

##### Part 1: S9, layout facts are guarded where they are used (the class rule)

**1a. One port of LibTorch's flags**, in src/plan_rules.cpp (namespace foxburrow::plan, declared in
include/foxburrow/plan_rules.hpp next to `Layout`):

```cpp
struct LayoutFacts {
    bool contiguous = false;               // c10 compute_contiguous
    bool channels_last_contiguous = false; // rank 4 (compute_channels_last_contiguous_2d)
    bool channels_last_3d_contiguous = false; // rank 5
    bool channels_last = false;            // strides like channels-last (rank 4/5, c10 is_channels_last_strides_*)
    bool channels_last_3d = false;
    bool non_overlapping_and_dense = false; // c10 compute_non_overlapping_and_dense (+ the rank shortcuts)
    c10::MemoryFormat suggested() const;   // c10 suggest_memory_format for a strided tensor
};
using Decide = function_ref<bool(const Dim&, Relation, const Dim&)>;
LayoutFacts layout_facts(const Layout& l, Decide decide);
```

- The body follows TensorImpl.h:2719-2765 and Contiguity.h line for line: the same order of tests, the same
  size-1 skips (through `is_one`-equivalent `decide(size, EQ, 1)` for a symbolic size, plain for a constant),
  the same `numel == 0` short-cut (a constant 0 only: S3), and the same sort of dimensions by stride for
  non-overlapping-and-dense. Every stride or size comparison goes through `decide`, never `traced_value()`, so
  each one that the pool cannot prove becomes a guard. A structural layout (contiguous_strides,
  dense_strides_in_order) gives identical interned expressions, so `prove` returns True and no guard is made
  (plan_dim.cpp:134).
- The comment on top lists the LibTorch 2.13 lines it ports. When LibTorch is upgraded, those lines are
  re-read (the same convention as A2's Linear.cpp citations).

**1b. Settled and unsettled layouts.** `LayoutEntry` (plan_trace.cpp:67-70) gains `bool settled`.
- In `end_operator` (:331-372), an output whose storage was allocated by this operator (the
  `frame.pending` hit at :356-369) is **settled** when every symbolic size is proven ≠ 1
  (`pool.prove({size, 1, NE}) == True`; plain symbols are, by S3). Otherwise it is unsettled.
- Every other output (a view or an alias of existing storage) is **unsettled**. The R1 fallback
  `constant_layout` is settled (constants).
- `bind_input` (:470-477): unsettled, so the first use evaluates the declared layout (cheap, and nothing to
  guard for a dense one). `explain_internal` (:488-499): settled by the same rule as a fresh output.
  `set_layout` (:486): unsettled.

**1c. Where facts are evaluated** (each evaluation records guards, runs the R1 facts check, then marks the
entry settled, so it happens once per tensor):
- `on_begin` (plan_trace.cpp:259-292), for a frame that is NOT Owned (Owner or Transparent: the outermost call
  of a composite, whose own body may branch on flags, as `aten::to` does), touches a Meta tensor, and is not a
  **view rule**: for each tensor input whose entry is unsettled. View rules compute their result from the
  input's Dims and read no flag. They are registered with a new `RuleKind::View` (the table, plan_rules.cpp:1069,
  gets `viewed({...}, fn)`, otherwise as `ruled`): narrow, slice, select, as_strided, unfold, split, chunk, view,
  _unsafe_view, reshape (its copy decision is already symbolic, S4), flatten, squeeze, unsqueeze, transpose, t,
  permute, expand, expand_as, detach, alias. `rule_kind` callers treat View as Ruled for ownership.
  `apply_rule` accepts both.
- `fb::finish_trace`: for each unsettled output (a stage output's layout is read by its consumer:
  copy_stage_tensor/input_layout).
- `fb::is_contiguous(t, format)`, the new `fb::suggest_memory_format(t)` and a new
  `fb::is_non_overlapping_and_dense(t)`: always (settled or not), from `layout_facts`. The return value is the
  fact's traced value, so it equals LibTorch's by the R1 facts check.
- The guards are recorded under `AskingRule(op_name, false)` (plan_trace.cpp:654-657), with the consuming
  operator's name. A refusal then reads e.g. "variant 2: guard 31 does not hold at rule aten::_to_copy". Model
  code's fb:: queries record the caller's code location, as `compare` does today.

**1d. R1 facts check.** At each evaluation, the facts at the traced numbers must equal the TensorImpl's:
`t.is_contiguous()`, `t.is_contiguous(ChannelsLast)` (rank 4), `t.is_contiguous(ChannelsLast3d)` (rank 5),
`t.is_non_overlapping_and_dense()` and `t.suggest_memory_format()`. A difference calls
`state->fail("R1: layout facts of <op> input <i> differ from LibTorch's: <fact> rule <x> LibTorch <y>")`, so no
template is made (never a silent fallback). This proves the port on every trace, the way R1 proves every shape
rule. The contiguous rule's "copy decision differs from LibTorch's" check (plan_rules.cpp:760) folds into this
check: the rule takes `facts.contiguous` (or the channels-last facts for those formats) and fails the same way
if it disagrees with `aliases`.

**1e. Why this covers the whole class** (written into §4 of the unified design as S9, replacing S3's sentence
"Broadcasting, squeezing and contiguity then cannot change behaviour", which is false for sub-extent views).
LibTorch's layout-dependent branches read only the cached flags and the strides. The strides are layout
formulas already. The flags are functions of (sizes, strides) that can differ between two bindings of one
template only for an unsettled layout. Any branch on a flag (in model code, in a header such as
`Tensor::contiguous`, or in a kernel) changes the program only through some later operator, or through the
stage's output. At the first such use S9 pins every flag of that tensor, so the variant applies only where
every flag, and with it every branch, is the same. What escapes is a flag read whose result reaches neither
an operator nor an output. That is a pure host decision about a tensor never used again, and S1 already
refuses raw flag queries in traced sources.

**1f. Exposed sites today** (each covered by S9 with no code change; listed for the audit and the test):
realesrgan.cpp:334 (this incident; Part 2 also removes it); ltx_vae.cpp:371 (tile window narrow then
contiguous), :445/:447/:463/:503 (temporal windows: `window_end` equals T for a single or last window);
ltx_dit.cpp:94; h3_vdn.cpp:340; tiled_vae.cpp:82-93 (canvas narrows into copy_ and add_); the contiguous
rule's channels-last path; `_to_copy`/`clone`/`empty_like` through clone_like/like_factory; topk's dense flag
(plan_access.cpp:314); linear (plan_access.cpp:555/569); unet.cpp:188/:746; moss_dit.cpp:54; the area stand-in
(plan_access.cpp:537). Image preprocessing crops (pipeline.cpp:126-173, anima_image.cpp, ltx_pipeline.cpp:819,
minimax_h3_pipeline.cpp:269) use request-constant sizes (no symbols), so S9 is a no-op there.

##### Part 2: the uniform RRDB program (realesrgan.cpp:300-334)
- `out_padded` is replaced by `canvas = fb::empty({B, C, H*scale, W*scale},
  img.options().dtype(caller_dtype))`, contiguous, the output's own size and dtype (as Real-ESRGAN's
  `tile_process`).
- Each cell's core copy is clipped to the image. Per axis, the core length is
  `last ? (side - (count - 1) * core) * scale : core * scale`, using the `TileStep::last` flag that
  plan_tile_groups' cells already carry (plan_access.cpp:955-970). For a single axis it is `side * scale`
  (`count` = 1). The source `narrow(out, 0..)` takes the same length. `copy_` converts fp16 to the caller dtype
  in place (the same per-element conversion as `.to()`, so bit-identical output), with no temporary.
- The function returns `canvas`. The final narrow/contiguous/to is deleted. The untiled path (:295-298) is
  unchanged.
- Effects: the program no longer depends on divisibility (one variant serves all sizes of a key, with no S9
  guard at the crop). The end-of-forward peak drops from compute canvas + crop copy + caller-dtype output
  (6 + 6 + 12 bytes per output pixel at fp32 callers) to the caller-dtype canvas (12), and for fp16 callers
  from 12 to 6. The loop-phase holding rises by the difference between the canvases (fp32 callers only). The
  plan computes all of this from shapes, as always.
- plan_tile_groups' contract ("a group's allocations follow its length, never its tiles' positions",
  plan_access.cpp:996-999) still holds, because the clipped copies allocate nothing. The `upscaler_resource_plans`
  trace (upscaler_cache.cpp:483-512) runs the same function, so plan and run stay one code path. Its trailing
  `output.contiguous()` stand-in for the encoder (:506) is unchanged.

##### Part 3: R3 division entries see exactness (plan_template.cpp:2077-2082, plan_cache.cpp:376-455)
- `Signature::division_zero` (plan_template.hpp:277) becomes `division_class`: 2 bits per node.
  - Bit 0: the jump, `dividend mod d == 0` (today's fact).
  - Bit 1: exactness of the variable part, `(dividend - c) mod d == 0`, where c is the dividend's constant term.
  The pool's Add node keeps constants as one operand. `ExprPool::constant_term(id)` returns it, or 0; it is
  computed when compiling and stored per division node in a new `division_offsets_` vector beside
  `divisions_`.
  - For `ceildiv(W, d)` = floor((W + d - 1)/d), bit 1 is d | W. For `align_up` it is d | bytes.
- `VariantState::division_seen` goes from 2 bits to 4 bits per node (one per class value). `r3_missing`
  (plan_cache.cpp:433-435) asks for the job's class. `note` (:453) records it. The text stays
  "division entry N". GET /plan's reason stays "R3: a division entry".
- Store: plan_store.cpp kFormat 7 → 8 ("8: division classes, two facts a node"). Older files fail the format
  check and are re-traced (plan_store.cpp:166). The store identity hashes /proc/self/exe (:185-195), so a new
  binary starts afresh anyway. The bump makes the change explicit, and stays correct if design 2.3 lets a
  store outlive a build. If 2.3 lands in the same build, one bump covers both.
- Cost: one verifying trace per new class per variant, bounded (≤ 4 classes per node, each filled once). It
  is measured in test T4.

##### Part 4: documentation in the unified design file (same commit as the code)
- §4: add S9 (text of 1e). Correct S3's contiguity sentence, S4's "whether contiguous copies" (now: "decided
  where the copy is dispatched, and its facts guarded where its result is used"), and R3's division entry
  (two facts).
- Mark build-progress items 12-16 testset 2 (e) and testset 3 (c) as closed, with this file's evidence lines
  ((a) closed by 8d38d78b/0ea8fabb and the 07:03:24 checks; (b) closed by A1 and today's checks).
- Record the 12-18 08:21:52 discard as a C-section item (C3: "a decision LibTorch takes before dispatch
  (Tensor::contiguous) recorded no guard"), with root cause, fix commits and the T2/T3 evidence.
- plan-missed-items 2.2 is then marked DESIGNED and rolled in, per the design-agent rule.

#### Step-by-step implementation plan (one build at the end; commit as written)
1. plan_rules.hpp/.cpp: `LayoutFacts`, `layout_facts`; delete `symbolic_contiguous`; the contiguous rule
   decides every format from the facts; `RuleKind::View` and `viewed(...)` in the table; `fresh()` comment
   corrected.
2. plan_trace.cpp: `LayoutEntry::settled`; settled/unsettled assignment in `end_operator`, `bind_input`,
   `explain_internal`, `set_layout`; the evaluation in `on_begin` (non-Owned, non-View, Meta-touching frames),
   under `AskingRule`; the R1 facts check; a `PlanTrace::use_layout_facts(const at::Tensor&)` entry for fb::
   (one function: evaluate and settle, then return the facts).
3. plan_access.cpp/.hpp: `fb::is_contiguous` from `use_layout_facts`; new `fb::suggest_memory_format`,
   `fb::is_non_overlapping_and_dense`; `linear_diverges_on_meta` and the area stand-in use them;
   `fb::finish_trace` evaluates unsettled outputs.
4. plan_template.cpp: the guard set in `compile` (hash of (lhs, rhs, rel)); `division_offsets_` and the
   two-fact class in `evaluate`; plan_template.hpp `division_class`; plan_expr `constant_term`.
5. plan_cache.cpp: 4-bit `division_seen`; plan_store.cpp kFormat 8 and the reader's size check.
6. realesrgan.cpp: Part 2.
7. tools/plan_rules_check.cpp: T1's cases.
8. The unified design file and the plan file (Part 4).
9. Sonnet audit of the diff (owner's per-item rule), fix its findings, then the build, then T2-T4 on glucose.

#### Tests (glucose for engine runs; each proves one point; no full set until the milestone)
- **T0, the one confirming run of the root cause, on the CURRENT build (before any change; for the owner or
  main session to run).** The incident key is quarantined to exact on this build. So use a fresh key of the
  same shape: MOSS enhance (the `moss_esrgan` path: fp32 caller, channels_last=0) with RealESRGAN_x2plus,
  minimum steps, two jobs in order: picture width 768 height 1024, then width 800 height 1056 (longest side in
  1024-1535: the ladder 512..12, 13 alternatives, all `grid=121` for both).
  - At 1024x768 the tile divides both sides for {256, 128, 64, 32, 16}; at 1056x800 only for {32, 16}.
  - The second job must verify ("R3: a symbol's range", since 1056 lies above the verified 1024).
  - CONFIRMED if: a "template discarded" line whose first difference is `aten::empty_strided` (48HW) against
    `aten::empty` (24HW), and whose allocation counts differ by exactly 3.
  - Any other first difference refutes this cause.
- **T1 (host, seconds): tools/plan_rules_check.** A synthetic trace:
  canvas `empty({1, 3, ceildiv(H,8)*8, ceildiv(W,8)*8})`, crop by two narrows, raw `.contiguous()`, `.to(kFloat)`.
  - Traced at H=16, W=24 (alias), evaluate at H=18: refused, "guard … at rule aten::_to_copy".
  - Traced at 18 (copy), evaluate at 16: refused at rule aten::contiguous.
  - Plus an exhaustive comparison of `layout_facts` against LibTorch's flags over every sizes/strides pair for
    ranks 1-5 with sizes {1, 2, 3} and strides drawn from permutations, expansions and narrows (thousands of
    cases, under a second).
  - Plus `fb::is_contiguous` on the crop records a guard.
- **T2 (glucose, after the build): T0's two jobs, then the incident sizes** (width 1024 height 1536, then 1280x1632,
  then 1808x1152).
  - Pass: no "template discarded" line.
  - The second job of each pair answers `template+verify` and passes. With Part 2, no guard is needed at the
    crop, and the program is the same for all sizes.
  - GET /api/v1/plan `upscale rrdb discards {}`.
- **T3 (glucose): S9 without Part 2.** The LTX VAE temporal windows (ltx_vae.cpp:445-503) exercise the
  window_end = T coincidence. Run one LTX job whose frame count gives a single window, then one with two
  windows, using the target_plan_p1 LTX entries.
  - Pass: either a variant answers or "no variant applies … at rule …" (a guard, never a discard).
  - The R1 facts check never fails ("R1: layout facts" lines: 0).
- **T4 (glucose): cost.** Every plan trace's `ms`, and GET /plan's guard/evaluation phases (`values_guards`),
  before and after, over target_sdxl_vae.ini and target_h3_vae.ini.
  - Bar: trace time within +3%, `values_guards` p50 within +5%.
  - Record the new "R3: a division entry" counts. They must fall to zero within the run's repeats per key
    (bounded classes).
- **Milestone:** the P3 reading window after the build shows 0 discards. Only then does P3 close.

#### Risks
- **A wrong template served unverified (today's risk, the reason this matters).** Here a tiled alternative's
  template left out the fp16 crop copy (50 MB at 1632x1280) and changed the pool (36 MB against 610 MB at the
  parting point). A stage choosing that alternative would be funded short, which the governing law forbids.
  S9 removes the class, Part 3 makes R3 verify across exactness, and the R1 facts check stops a mistake in the
  port itself from making templates.
- **Variant growth from new guards.** Guards appear only for unsettled tensors at real uses, and fail only at
  real coincidences (a sub-extent equal to its extent, or a derived size equal to 1), where the program truly
  differs. Each split costs one trace, once per variant, and is persisted. T4 measures it; the RRDB program is
  made uniform so the busiest exposed family gains none.
- **Always-true guards the interval analysis cannot prove** (e.g. HW > W). They cost one compare per
  evaluation and never refuse. They are deduplicated by the new hash set. T4's `values_guards` bound covers
  them.
- **Port drift on a LibTorch upgrade.** The R1 facts check fails loudly on the first trace that differs, and no
  template is made. The port cites its LibTorch lines.
- **Rollout.** Engine only: no wire or database change, and no bot change. Store format 8 re-traces plans once
  (as every new binary does already).

#### Owner decisions
None. Every choice above is technical and settled by the evidence. Making the RRDB program uniform changes
memory use only for the better, and leaves the output bits unchanged.

## DESIGN 2.4: cold plan cost (alternatives in parallel, next stage planned ahead, coverage probes, plan queue classes)

### Design: cold plan cost off the job's path (item 2.4, list C.14), 2026-12-18

This design includes searching every bit of code for duplication and correcting it.

Status: BUILT, TESTED AND AUDITED 12-18 20:02 (the record is item 2.4 above). Item 2.4 of `docs/plans/plan-missed-items-2026-12-18.md` (list C.14). It builds on
`design-unified-plan-system-2026-12-16.md` (§4 R3/R4, §5.2a, §5.6, E19) and assumes item 2.3 (every plan kept
on disk, the plan store) exists as designed in `plan-missed-items-2026-12-18.md` "DESIGN 2.3".

#### Summary

1. Cold plan cost is measured, and it is on the job's path. A stage is planned only when it is Ready, so every
   miss is waited out by the job. On a fresh store, glucose spent 310 s on SDXL `denoise_base` plan builds in
   one run (n=222, p50 1.1 s, p90 2.4 s). Downstream stages added more: `moss_vae_decode` 146 s, `h3_vae_decode`
   p50 4.4 s (max 8.2 s), `ltx_vae_decode` up to 9.1 s, `sdxl_vae_decode_final` p90 0.9 s.
2. 66-70% of `denoise_base` traces are a known key meeting a new size (R3 or "no variant applies").
3. **A. Alternatives in parallel.** One batch entry, `plan::plan_each`, runs whole `plan_stage` calls on the
   plan pool's own threads, with the calling thread helping. Every family's candidates become one request each:
   SDXL's two attention tiles, and the VAE and upscaler ladders, which were keyed as one list. Identical card
   models share one trace flight.
4. **B. The next stage planned ahead.** A producer's plan records its outputs' layouts, as formulas from its own
   trace. Once the producer is placed, its consumers are planned on the plan pool from phantom inputs (fake
   tensors with no data), as cache warming only. The real build at Ready still runs, and it hits the memo.
5. **C. Coverage probes.** After a job's plan, idle plan threads verify the same key at the sizes this burrow
   serves (a persisted history) where R3 or a variant does not cover them yet. Each probe is an ordinary
   verified `plan_stage` call, so a template is never served unverified.
6. The plan queue gets typed priority classes: Placement > Ahead > Background > Probe.

#### What the code does today (file:line, read 12-18)

##### How a plan is answered

- `src/plan_cache.cpp:876-1458` `plan_stage(request)`. Lookup order: memo, then template (guards, evaluation,
  R3 coverage `r3_missing` :431, settle check :1171-1270), then a full trace with R4 `compare_plans` (:313). A key
  that fails becomes exact-tier.
  - Single flights `once()` :559-582. `trace_flights` and `exact_flights` are keyed by memo key, which
    includes the cuda index (`memo_key_of` :802).
  - `template_trace` :719, `exact_trace` :761, `persist` :768, `discard_template` :777. `finished()` :842
    records into `PlanBookRecording`.
- `include/foxburrow/plan_cache.hpp`:
  - :115 `PlanRequest`: key, symbols, bindings, templated, memoize, alignment, graph_pool, trace, finish, detail.
  - :159 `plan_stage`, :172 `kR3Values = 2`, :184 `kMaxVariants = 8`, :185 `kCheckInterval = 64`.
- `VariantState` :374 holds R3 state per symbol, not per binding tuple: `verified` value sets,
  `division_seen`, `class_seen`. `TemplateEntry` :389 has a mutex per key.
- A trace runs at the job's own values only. `fb::meta_input` (`src/plan_access.cpp:401`) throws when the
  declared shape differs from the job's tensor. So a request cannot be re-bound to another size: a size probe
  must be a request built by the family's own code (part C).
- E19 owner rulings and the settle test results: `design-unified-plan-system-2026-12-16.md:405-522`.

##### Where a stage is planned

- `src/stage_resource_plan.cpp:503-628` `Stage::resource_plans_for_inputs(card, inputs)`:
  - It takes the arena `device_claim`, calls `attach_cuda_thread`, and opens `PlanInputArrival` over each
    input's `input_device`.
  - On a plan worker it records a `PlanBook` per card. :541-543: an ahead replay merges the existing book.
  - Placement reads under `PlanNoTraceScope` and never traces.
  - It then adds the retained and copy bytes from the real inputs' storage, and the native code forecast.
- `src/scheduler_driver.cpp`:
  - :1093-1131 constants: `kPlanReplayGrace` 20 ms, `kPlanReplayAttempts`, `kPlanWorkerIdle`,
    `kAheadReplayAfterPct` 25.
  - :1133 `start_plan_builds`. :1203-1271 `ask(stage, owner, ahead)` queues one `PlanTask` per card the
    stage may run on, with the stage's real `retained_inputs(bus_)`. Its only `ahead=true` caller is the
    training loop :1281-1339: a segment reads nothing a stage before it publishes, so it can be replayed early.
  - :1344-1348 thread limit `max(2, min(hardware threads, 4 × cards))`. Plan threads are long-lived because a
    thread that planned on a card keeps its library handles.
  - :1497 `background_may_run_locked`: a background task (a card that refuses the job now) never takes the last
    free worker.
  - :1519 `build_detached` builds composites (cohorts).
  - :1570-1804 `plan_worker` (:1660-1700 the stage build): `wanted` means Ready, or Pending when ahead;
    `set_ahead_plan_replay`; `DeferredPlanChecks` run after the build is reported.
  - :2278 `rebuild_plan`: placement missed a key, so it is rebuilt.
- `include/foxburrow/stage.hpp:181-215`: `resource_plans`, `input_device` (default: the card;
  `src/job.cpp:482` and `src/stage_decomposers.cpp:1319,1388,1491` use CPU), `commit_resource_plan`,
  `committed_resource_plan(cuda)`.
- `StageResourcePlanScope::current()` (`src/stage_resource_plan.cpp:1083-1087`) is the running stage's plan
  on the executing thread.
- `src/stage.cpp:858` `StageBus::publish` calls `fingerprint_stage_output(stage_id, slot, tensor)` on every
  publish.

##### How families build their alternatives

| Family | Where | How |
|---|---|---|
| SDXL denoise | `src/sdxl_resource_plan.cpp:617-700` `sdxl_unet_alternatives` | Both query-tile alternatives (0 and 128) one after the other in ONE trace. Called at :842 (denoise) and :936 (cohort). |
| SDXL VAE | `src/sdxl_resource_plan.cpp:157-349` | One request per (tile, batch) candidate. Shared mutable state: a lazy `model_shape()` and a `plan` captured by reference per iteration. |
| LTX VAE decode | `src/ltx_resource_plan.cpp:505-550` | One request per candidate. Shared `model()` and `traced` deque. |
| H3 VAE decode | `src/h3_resource_plan.cpp:255-300` | One candidate. The module is built inside each trace. |
| MOSS / Anima VAE | `src/image_family_resource_plan.cpp:717-719` keys `vae_tiles` and every tile; `src/moss_pipeline.cpp:2622-2685` loops tiles × batches | The WHOLE list keyed into one request and traced in one trace. |
| Upscaler | `src/upscaler_cache.cpp:410-460` | The whole list in one request. |

- Because the list is in the key, every size whose list differs is a new key: `moss_vae_decode` has 72 keys,
  72 "no variant yet" traces of 114, p50 1.3 s.
- Families look up their job with `WorkQueue::get_job_for_stage(stage.id())`:
  `src/image_family_resource_plan.cpp:670`, `src/h3_resource_plan.cpp:165`, `src/ltx_resource_plan.cpp:271`.
- The SDXL denoise planner is fully parameterised: `sdxl_denoise_resource_plans(prepared, conditioning, request,
  card, hires, width, height, inputs, tokenizer)` :730.
- Its key (:736-830):
  - sampler, scheduler, and steps as a symbol when the run is plain (`steps_symbol`).
  - The hires fields, `denoising_strength` as a real, the prompt chunk counts and the inpaint flags.
  - The sizes `width` and `height` (modulus 8), and the input latent's sizes for img2img.
- It returns `{}` when `conditioning.valid()` is false: conditioning arrives through a side channel, not the bus.

##### Threads, and what is thread-local in planning

- Prod already traces on many threads at once: each plan worker traces a different stage. The Meta allocator
  is process-global but dispatches on the thread-local `active_meta_trace` (`src/lora.cpp:95`).
- `prepare_convolution` (`src/convolution_plan.cpp:348-540`):
  - A process-wide cache mutex, futures per key, and a per-device `driver_claim`.
  - It waits out foreign graph captures (:367-371).
  - The cuDNN device-property descriptor is built once per device for the process (:223-245). Built per plan,
    it leaked 101,127 modules and forced a restart (2026-09-22).
- Thread-locals the plan machinery reads (grep 12-18). Those set INSIDE a `plan_stage` call:
  - `plan_trace.cpp`: :153 `active_trace`, :154 `recording_state`, :159-160 stashed shapes and dims, :635
    `known`, :655-657 `asking_rule` and `asking_precondition`.
  - `plan_dim.cpp:12` `active_context`. `meta_operator_plan.cpp:72` `active`.
  - `plan_access.cpp`: :224 `forward_sums`, :667 `repeat_counts`.
  - `plan_operator.cpp:140` `once_work_depth`. `lora.cpp:95` `active_meta_trace`.
- Thread-locals set by the CALLER around a plan:
  - `stage_resource_plan.cpp`: :215-217 `plan_worker`, `plan_no_trace`, `deferred_checks`; :228-229
    `plan_book_recording` and `plan_book_reading`.
  - `plan_access.cpp:334` `current_arrival`. `train_stages.cpp:5546` `replaying_ahead`.
  - `vmm_space.cpp:2098` `DeviceClaim::active_`. `lora.cpp:1192` `active_plan_structure`.
  - `lora.cpp:99,224,226` `resident_bake_planning`, `t_plan_mirrors`, `t_plan_mirror_cast`.
  - `plan_operator.cpp:86` `preparation_ms`.
  - LibTorch's own: grad mode (`NoGradGuard`), dispatch key TLS and RecordFunction (`at::ThreadLocalState`,
    `libtorch-2.13/include/ATen/ThreadLocalState.h:19-80`).
- `include/foxburrow/host_parallel.hpp:29` `host_parallel_for` starts fresh threads for each pass.

##### Measured (glucose, read-only; GET /api/v1/plan and the run logs)

- GET /plan (build 1ef234eb): 4,964 traces, 1,082 keys, 1,513 variants; 3,037 settle checks, 0 differences.
- Full traces by reason:

  | Op | Traces | R3 | No variant applies | No variant yet | Periodic |
  |---|---|---|---|---|---|
  | `denoise_base` | 248 | 104 | 60 | 78 | 6 |
  | `vae_decode` | 3,160 | 1,931 | 238 | 399 | 592 |
  | `moss_vae_decode` | 114 | 34 | 8 | 72 | 0 |
  | `moss_dit_sample` | 100 | 38 | 4 | 58 | 0 |
  | `h3_dit_sample` | 29 | 16 | 7 | 3 | 3 |
  | `ltx_vae_decode` | 96 | 20 | 12 | 48 | 16 |

- Run from 06:50, fresh store, the settle test plus prod-shaped jobs. Plan-build wall time per stage:

  | Op | Cost |
  |---|---|
  | `sdxl_denoise_base` | n=222, p50 1,105 ms, p90 2,357 ms, 310 s total |
  | `moss_vae_decode` | p50 1,336 ms, 146 s total |
  | `h3_vae_decode` | p50 4,398 ms, max 8,226 ms |
  | `ltx_dit_sample` | p50 2,692 ms |
  | `moss_hires_encode` | p50 1,270 ms |
  | `h3_dit_sample` | p50 1,235 ms |
  | `anima_dit_sample` | p50 1,074 ms |
  | `sdxl_esrgan` | p50 638 ms |
  | `sdxl_vae_decode_final` | p50 406 ms, p90 927 ms |
  | `sdxl_denoise_hires` | p50 402 ms |
  | `ltx_vae_decode` | max 9,125 ms |

- One trace costs:
  - `denoise_base`: 1,066 ms p50.
  - Text encoders: SDXL 86 ms, MOSS 107 ms, H3 257 ms, LTX 416 ms, Anima 784 ms.
  - SDXL VAE: about 12 ms per candidate.
- Run 03:56-06:27, `denoise_base` traces by reason: R3 169, no variant yet 102, no variant applies 74,
  periodic 1. Their hours: 1 at 04:xx, 272 at 05:xx, 67 at 06:xx, which is the decay as keys fill.
- Glucose traces the same key on cuda0 and cuda1 at the same moment. Its cards are two different models, so
  that is legitimate there.
- Prod, read-only (`SET STATEMENT max_statement_time=5`, queue index `idx_queue_times_cover`), last 6 hours,
  FINISHED jobs: 6,322. Gap from `date_queued` to `date_worker_start`: under 1 s for 5,605 (89%), 1-5 s for
  97, over 5 s for 620.
  - Almost every job reaches its burrow at once, so there is no bot-side queue wait for planning to hide in.
  - The window for planning a stage ahead is its producer's own run time inside the burrow.
- Prod sizes (`tools/testset/plan_paths/prod_shapes_2026-12-16.tsv`): Illustrious 80,612 jobs, 193 distinct
  sizes. Top 5 sizes: 63% of jobs; top 10: 75%; top 20: 85%; top 50: 95%. Steps are 20/30/40/50 or fixed by
  the model (owner, E19).

#### Owner rulings that bind this item

- Item C.14 (`plan-missed-items-2026-12-18.md:155-159`): "HIGHER on the list (owner: 'if there's a better way,
  it MUST do it the best way'). A stage's verification traces of its independent alternatives run together on
  the plan pool's threads instead of one after another, and the next stage of a running job is planned ahead
  from its request-derived input shapes (the training segments' ahead replay, extended to every family), so the
  cold cost leaves the job's path. Research pass (web and code) before its design is written."
- E19 (`design-unified-plan-system-2026-12-16.md:405-408`), owner 12-18: "1.2s on the first few SDXL images is
  fine, so long as it's once per build. We usually go weeks on a single build on prod." "you'll only ever see
  20, 30, rarely 40 and sometimes 50. If you're waiting for more, they will not come."
- Owner 12-18 (design :1579): "a trace's own cost is fine as it is; what remains is the cold cost on the job's
  path".
- 12-17 REVISED (design :1627-1632): step skipping by a declared pass class was withdrawn. "a declared class is
  a second description beside the code, which drifts ... slower-but-proven beats faster-but-asserted (the
  owner's rule: never fall back silently, never guess)".
- Memory `plan-system-finish-before-speed` (OWNER 12-17): "Work on completing the larger items and the entire
  plan before nitpicking speed." The 2 ms bar was this project's assistant's number, never the owner's. This
  design sets no self-invented threshold. Every acceptance number below is a measurement that decides between
  outcomes, and each is named as such.
- REQUIREMENTS 17: "Host preparation does not authorize speculative VRAM prewarming." Nothing in this design
  allocates device memory speculatively, and part B enforces that (below).
- REQUIREMENTS 13 (concurrency) and 30 (prod CPUs are slower than glucose's): parallel planning must not starve
  the CPU work of running jobs. The priority classes and the keep-one-free rule below cover this.
- Brief: never a silent fallback, no env-var tunables, no guessed sizes, no fixed magic values, no memory-only
  state that must survive a restart, no waiting after acceptance, admin jobs get no privilege.

#### Research (sources and what each gave)

Background and tiered compilation:

- HotSpot tiered policy. Compile queues are priority queues ordered by each method's event rate, and stale
  entries are dropped
  (https://android.googlesource.com/platform/libcore/+/6a85e1454d4/src/hotspot/share/compiler/tieredThresholdPolicy.hpp;
  https://devblogs.microsoft.com/java/how-tiered-compilation-works-in-openjdk/). Basis for typed priority
  classes, and for dropping probes whose job ended.
- V8. Optimising compilation moved to a background thread in 2014, so execution continues during it
  (https://blog.chromium.org/2014/02/compiling-in-background-for-smoother.html;
  https://v8.dev/blog/background-compilation). The same split as B: the slow work runs beside the job and
  the job takes the result.
- .NET tiered compilation. The optimising tier runs in the background, and call counting waits until startup
  JIT activity is over (https://github.com/dotnet/runtime/blob/main/docs/design/features/tiered-compilation.md;
  https://learn.microsoft.com/dotnet/core/runtime-config/compilation). Basis for running probes only when no
  placement work is queued.
- Umbra and HyPer adaptive execution (Kohn, Leis, Neumann, ICDE 2018,
  https://db.in.tum.de/~leis/papers/adaptiveexecution.pdf). The query starts at once and compilation finishes
  in the background. Here the analogue is impossible: there is no "interpreted" plan to start with, since a
  template is never served unverified. So only the background half applies: plan before the job needs it.

Ahead-of-time warming:

- Julia PrecompileTools. A declared workload is compiled ahead, and its weak point is invalidation
  (https://julialang.github.io/PrecompileTools.jl/stable/;
  https://julialang.github.io/PrecompileTools.jl/dev/explanations). Supports rejecting synthetic boot
  workloads (S2 below): a hand-declared workload is a second description that drifts. This project's store is
  already invalidated per build, by design (2.3).
- PyTorch compile caches: compile threads, FX graph cache and Mega-Cache, used to warm caches ahead
  (https://pytorch.org/tutorials/_sources/recipes/torch_compile_caching_tutorial.rst.txt;
  https://dev-discuss.pytorch.org/t/how-to-bring-compile-time-down-to-zero-our-plans-and-direction-may-14th-edition/2089).
  Persisting across restarts is 2.3's part. Across builds the store is cold by design.

Symbolic shapes and memory planning:

- torch.compile dynamic shapes (https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_dynamic_shapes.html):
  - On a recompile, the dimensions that changed are marked dynamic.
  - A branch on a size is specialised and guarded.
  - Recompiles stop at a cache limit (8 by default).
  - This is this project's model (a symbol per size, guards, `kMaxVariants` = 8). It confirms there is no
    shortcut around a guard flip: a new variant needs a new trace, which C moves off the path.
- ONNX symbolic shape inference, TVM Relax (https://arxiv.org/pdf/2311.02103, ASPLOS 2025;
  https://discuss.tvm.apache.org/t/rfc-relax-static-memory-planning-and-discontiguous-tensors/15732), IREE and
  XLA:
  - They plan memory for symbolic shapes against an upper bound, or with symbolic expressions that reuse
    storage.
  - Planning to an upper bound is a guessed size by this project's rules: bytes must be computed from the
    job's shapes. So the requirements win over the web here, and planning to an upper bound is rejected.
  - Their symbolic expressions are what this plan system already derives from a trace.
- FakeTensor (https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_fake_tensor.html;
  https://docs.pytorch.org/torchdistx/latest/fake_tensor.html):
  - A meta tensor that reports a real device, so code that inspects device and layout behaves as with the real
    input, while no data exists.
  - The basis of B's phantom inputs, built in C++ from a Meta-keyed `TensorImpl` over a storage on the producer's
    device with no data (`libtorch-2.13/include/c10/core/TensorImpl.h:525-571`; `is_cuda()` reads the device,
    :1150-1157).
  - The docs' caveat: an op with no meta kernel runs on real zero-filled tensors and can allocate. B guards
    against that by refusing any device allocation on an ahead thread.

Coverage and incremental analysis:

- DART / concolic testing (https://en.wikipedia.org/wiki/Concolic_testing;
  https://www.cs.purdue.edu/homes/xyzhang/fall07/Papers/dart.pdf). Pick the next input to cover the branch not
  yet taken. C picks probe bindings for the coverage R3 still lacks.
- Facebook Infer's compositional summaries and incremental mode
  (https://engineering.fb.com/2017/09/06/android/finding-inter-procedural-bugs-at-scale-with-infer/). Reusing a
  verified result is sound only where it is keyed by what it depends on. That is why sharing across keys
  ("identity-linked verification") is rejected: a key is what a plan depends on.

Thread safety:

- LibTorch `at::ThreadLocalState` and `ThreadLocalStateGuard` (local header `ATen/ThreadLocalState.h:19-80`):
  - They carry dispatch key TLS, autograd and grad mode, and RecordFunction across threads.
  - "at::parallel_for doesn't preserve TLS". The plan fan-out must carry it explicitly.
- Concurrent `forward` on one module (https://discuss.pytorch.org/t/is-inference-thread-safe/88583;
  https://discuss.pytorch.org/t/is-evaluating-the-network-thread-safe/37802). There is no guarantee unless
  `forward` mutates nothing. Each parallel request therefore builds its own shape module and shares only
  immutable masters.
- oneTBB `task_group::wait`. The waiting thread joins the work; nested stealing can deadlock when a waiter
  steals an unrelated outer task
  (https://community.intel.com/t5/Intel-oneAPI-Threading-Building/Using-task-arena-to-prevent-deadlock-due-to-task-stealing/td-p/1057298).
  So in the fan-out the caller helps only with its OWN group's tasks, never others'.

#### The duplication search

Searched: both repositories (the bot has no plan code; `grep -rn "plan_stage\|PlanRequest" /home/makefoxbot/dev/bot`
finds nothing). In the engine, every candidate loop, ahead path, queue class, input forecast, publish hook,
thread-context hand-off and thread pool.

| Found (file:line) | What it duplicates | What the design does |
|---|---|---|
| Candidate loops: `src/sdxl_resource_plan.cpp:233-347`, `src/ltx_resource_plan.cpp:526-547`, `src/image_family_resource_plan.cpp:717-719` + `src/moss_pipeline.cpp:2622-2685`, `src/upscaler_cache.cpp:410-460`, and the alternative loop `src/sdxl_resource_plan.cpp:622` | Five loops that turn a candidate list into requests, two of them as one list-keyed request | One helper, `plan::plan_each` (A). Every site makes one request per candidate. The list-keyed MOSS, Anima and upscaler requests are converted and their list keying deleted. |
| Training ahead loop `src/scheduler_driver.cpp:1281-1339`, `set_ahead_plan_replay` / `replaying_ahead` (`src/train_stages.cpp:5546`), book merge `src/stage_resource_plan.cpp:541-543` | The only "plan ahead" path | Generalised. `ask` takes a `PlanTaskClass` and an inputs source. Training segments become one case of `Ahead` (their forecast is their real retained inputs); image stages are another (phantom inputs). One book-merge rule. |
| Ordinary and background queues, `background_may_run_locked` (`src/scheduler_driver.cpp:1411,1497`) | Two priority levels coded as two flags | One class-ordered queue with typed `PlanTaskClass`. The keep-one-free rule applies to every class but Placement. |
| `ImageTemplate::inputs` (`src/image_family_resource_plan.cpp:100-250`) predicts a MOSS/Anima stage's input shapes from the request | A request-derived input forecast for two families | Kept for what it is: the consumer's own symbolic input declaration, needed to trace, and checked against the real inputs at every build (:700-708). It is NOT used as the ahead forecast. Ahead uses the producer's own traced output layouts for every family, so there is one forecast mechanism and no second description. |
| `fingerprint_stage_output` in `StageBus::publish` (`src/stage.cpp:880`) | The one per-publish hook | The forecast check (B) attaches there. No new hook. |
| `StageResourcePlanScope::current()` (`src/stage_resource_plan.cpp:1087`) | The running stage's plan on the executing thread | The publish check reads the forecast outputs from it. |
| `host_parallel_for` (`include/foxburrow/host_parallel.hpp:29`) | A fork-join over fresh threads | Not reused for planning. Fresh threads would rebuild cuDNN and cuBLAS handles per pass (the comment at `src/scheduler_driver.cpp:1341-1343`), and its fixed `kHostParallelMaxWorkers` is a host-copy limit. The fan-out uses the plan pool. Nothing is deleted: its own callers (bounce copies) are a different job. |
| `measurement_table` (`include/foxburrow/measurement_table.hpp`), used by `compute_fits.tsv`, `kernel_tuning.tsv`, `native_code.tsv` | Persisted per-host tables | C's binding history is one more table, `plan_bindings.tsv`, through the same `read` / `append` / `rewrite`. No new store. |
| `install_gpu_placement_preference` hook pattern (`include/foxburrow/scheduler.hpp:175`) | A lower layer calling up into the scheduler | The fan-out executor is installed the same way: `plan::install_plan_fanout`. `plan_cache` does not depend on `SchedulerDriver`. |
| Per-card trace flights keyed by memo key (`src/plan_cache.cpp:802`, flights :559-582) | Two cards of one model tracing one key twice | One flight per template key and bindings (A3). |
| `PlanBook` per-thread recording (`src/stage_resource_plan.cpp:228`), `DeferredPlanChecks` (`:236-280`) | Single-thread assumptions | Made fan-out safe (below). No sibling types. |

Also seen and left alone, as not duplication:

- Composite (cohort) builds (`build_detached`). They are their own key space; the ahead path declares them
  `AheadUnavailable::Composite`.
- The A6 deferred-check mismatch (`src/scheduler_driver.cpp:1771-1800`) belongs to item A6, not this one.

#### Alternatives considered and why each lost

Savings are estimated from the measured numbers above. Each verdict is judged against the owner's rules.

1. **Parallel alternatives, inside one trace** (split a trace's alternatives across threads mid-trace). Lost:
   - Every trace thread-local in the list above is per trace, and a trace is one recording.
   - Splitting it means making `PlanTrace`, `ExprContext` and `MetaOperatorPlanningScope` concurrent. That is
     a large redesign of the recorder for a gain the whole-request fan-out gives anyway.
   - Chosen instead: fan out whole `plan_stage` calls (A).
2. **A fresh thread pool for the fan-out** (`host_parallel_for`, `std::async`). Lost: cuDNN and cuBLAS handles
   are per thread and the plan pool's threads keep them for the card. A second pool is the sibling the owner
   forbids.
3. **Planning ahead from request-derived shapes written per family** (what C.14's text literally says). Lost:
   - It is a second description of each producer's output beside its code, exactly what the 12-17 ruling
     rejects ("drifts").
   - Chosen instead: the producer's own trace records its output layouts as formulas, evaluated like every
     other plan field.
   - This keeps C.14's intent: the consumer's inputs are derived from the request, through the producer's plan
     at the request's bindings, with no hand-written shape code.
4. **Phantom inputs as plain Meta tensors.** Lost:
   - Planners read `is_cuda()` and the device. `src/video_encoder.cpp:1788` adds scratch only when an input
     is on the card, and `input_layout` (`src/plan_access.cpp:346-356`) decides contiguity from the input's
     device.
   - A Meta input would plan a different answer under the same key, a silently wrong plan.
   - The fake-device phantom (B) matches every non-data property.
5. **Phantom inputs as CUDA tensors with a null data pointer.** Lost: any kernel that reads one is an illegal
   address, which is sticky and kills the context. Meta dispatch makes every read either a Meta kernel or a
   throw.
6. **Ahead answers as the job's plan** (skip the Ready build). Lost: the Ready build with real inputs is what
   proves the forecast. Kept: it runs and hits the memo in milliseconds, so a wrong forecast costs only the
   wasted ahead work and is counted.
7. **Boot-time and model-ready warming from a declared workload** (S2: prod shapes TSV × recipes). Lost:
   - It needs synthetic jobs: prompt structures (chunk counts) and host-prepared weights for models nobody
     asked for.
   - REQUIREMENTS 17 gives the bot, not the burrow, the say over host preparation.
   - The owner accepted a once-per-build first-job cost (E19 quote).
   - Prod jobs arrive within a second (89% under 1 s) and would race it.
   - A declared workload drifts (Julia's invalidation lesson).
   - C covers the same ground: it probes only keys real jobs brought, only while their job lives, at sizes real
     jobs used.
8. **Cheaper traces: Kept steps, symbolic step loops, one pass plus proof.** Lost by ruling: "a trace's own cost
   is fine as it is" (12-18), and declared pass classes were withdrawn (12-17).
9. **Deriving one alternative's plan from another's by proof** (attention tile 128 from tile 0). Lost: the
   relation between two alternatives' workspaces and activations is a formula nobody traced, a second
   description again. A traces both, in parallel.
10. **Reusing verification across keys** (identity-linked keys share R3 state). Lost:
    - R3's guarantee is per key, because the key is everything the trace depends on (Infer's lesson).
    - Linking keys asserts two keys trace alike, which is the claim a verification trace exists to check.
11. **Planning to an upper bound** (Relax, Halide-style bound memory planning). Lost: a guessed size by the
    project's rules.
12. **Probing by re-binding the job's own request to other sizes.** Lost:
    - `fb::meta_input` checks the declared shape against the job's tensor.
    - Plain integers (`width`, `height` passed to `sdxl_denoise_metadata_forward`, :858) would mix the old size
      into a new one.
    - A probe is a request the family's own code builds at the probe's size (C).
13. **Probes kept alive after their job ends.** Lost: holding the stage keeps its prepared host weights pinned
    against the host cache's eviction, which is policy the bot directs (REQUIREMENTS 17). Probes are bound to
    their job's life. Each later job of the key continues them.
14. **Lower OS priority for probe threads** (nice 19 or `SCHED_IDLE` per thread). Lost:
    - A starved probe can hold the per-device `driver_claim` during convolution preparation, or a
      `TemplateEntry` mutex, and stall placement or a capture: priority inversion.
    - Class order plus keep-one-free bounds probes to idle plan threads instead. Their CPU impact is measured
      (T6).
15. **Removing key fields that look unread** (SDXL base keys `hires_*` and `denoising_strength` for txt2img,
    :775-779, :810).
    - It would shrink keys, but the base trace is given the whole request (`traced_request = request`, :851),
      so "unread" is an assertion.
    - Canonicalising the request before the trace would make the plan provably independent of those fields,
      but the real run still reads the real request. The plan could then differ from what runs, with nothing
      to detect it.
    - Not done. Step 9 measures how much these fields fragment keys and records the evidence for the owner.

#### The design

##### A. Alternatives and candidates planned in parallel

###### A1. `plan::plan_each`, the one batch entry (`include/foxburrow/plan_cache.hpp`, `src/plan_cache.cpp`)

```cpp
// Answers each request as plan_stage would, in order. Requests run concurrently on the plan pool's threads
// when a fan-out is installed and this thread is a plan worker; the calling thread runs requests too, so the
// call never waits on a pool that is full. Results in request order; an exception from any request is
// rethrown after every started request has ended (the first by request order).
std::vector<std::vector<StageResourcePlan>> plan_each(std::vector<PlanRequest> requests);

// The executor plan_each hands tasks to (SchedulerDriver installs it at start). `run` queues the tasks as
// one group and returns; each task is a whole plan_stage call wrapped with its thread context.
struct PlanFanout { std::function<void(std::shared_ptr<PlanTaskGroup>)> submit; };
void install_plan_fanout(PlanFanout fanout);
```

`PlanTaskGroup`, defined in `plan_cache.hpp`:

- A vector of tasks; an atomic `next` index; an atomic `done` count; one `std::exception_ptr` per task; a
  mutex and condition variable for completion.
- Pool threads and the caller all take tasks with `next.fetch_add`.
- The caller runs tasks itself until none is left, then waits for `done == size`.
- The caller only ever runs its own group's tasks, never others' (the oneTBB deadlock).
- The pool can never deadlock the caller, because the caller alone can finish the group.

Serial path, chosen by type and never silently:

- When no fan-out is installed (tools, tests), or `PlanNoTraceScope` is active, `plan_each` runs the requests
  in order on the caller.
- Placement only reads memos, so there is nothing to parallelise there.
- It logs nothing: the outcome is the same and the cause is structural.
- The `[plan]` op records count `fanout_tasks` and `fanout_inline` in GET /plan, so the split is visible.

Diagnostic re-trace, test runs only, with no new switch:

- It runs when `PlanStructureScope::tracing()` is true, that is when `[scheduler] plan_trace_dir` is set, the
  existing diagnostics key that only test runs set.
- `plan_each` takes every request a pool thread answered with a full trace and traces it again on the caller,
  through `exact_trace` (:761, which writes no cache entry).
- It compares the two answers with `compare_plans` at zero tolerance and logs any difference as an ERROR (T1).
- Same key and bindings give the same trace, so any difference is a context the fan-out failed to carry.

###### A2. Thread context: `PlanThreadContext` (`include/foxburrow/stage_resource_plan.hpp`, `src/stage_resource_plan.cpp`)

```cpp
// What a plan_stage call needs from the thread that asked for it, captured there, installed on the thread
// that runs it, and restored after. One list: a thread-local the plan path reads that is set by a CALLER
// belongs here (the audit table in this design); one set inside plan_stage does not.
class PlanThreadContext {
public:
    static PlanThreadContext capture();   // on the asking thread
    class Installed;                      // RAII on the running thread
    Installed install() const;
private:
    at::ThreadLocalState torch_;          // grad mode, dispatch keys, RecordFunction
    bool worker_, ahead_, probe_, resident_bake_planning_;
    int cuda_index_;                      // attach_cuda_thread + CUDAGuard + its own DeviceClaim
    const PlanInputArrival* arrival_;     // installed as the running thread's current_arrival
    DeferredPlanChecks* checks_;          // the asker's, now internally locked
    const std::unordered_set<const Weights*>* plan_mirrors_;
    std::optional<c10::ScalarType> plan_mirror_cast_;
};
```

What each running thread does with the caller-set thread-locals:

- **`PlanBookRecording`.** Each task records into its own `PlanBook`. After the group ends, the caller merges
  the answers into its own recording, by `emplace`, in request order. This is deterministic: keys are unique per
  memo key.
- **`DeferredPlanChecks`.** `note` and `take` lock a new `std::mutex mu_`. `run` stays on the asker: it replays
  the whole stage, and that replay fans out again with the same object installed.
- **`PlanStructureScope`.** Each task has its own. After the join, its records are appended to the caller's
  in request order, so trace files stay ordered.
- **`preparation_ms`.** Each task's delta is added to the caller's after the join. `plan_stage`'s own
  per-call timing is unaffected.
- **`DeviceClaim`.** Each task takes its own `arena->device_claim()`. It is a shared per-device gate, and the
  lock order of `vmm_space.hpp:531-560` is kept: capture admission, then the device driver gate, then the
  space mutex.
- **`t_bake_mirrors`, `t_read_factors`, `t_bake_device`, `t_bake_mirror`, `t_stage_ctx` and the `stage.cpp`
  load counters.** Not read on the plan path (they are bake and run state). The audit table in step 1 records
  each as "not propagated, reason".

The audit rule, which step 1 carries out and records in the code comment above the class:

- Every `thread_local` the plan path reads is listed as per-trace (set inside `plan_stage`), propagated, or
  not on the plan path.
- T1 proves the result: serial and fanned traces must be identical.

###### A3. Self-contained requests

`plan_each` runs requests concurrently, so a request's `trace` and `finish` must own their state. Each converted
site:

- **SDXL VAE (:157-349).** `model_shape()` is computed once before the requests are made, and each request
  captures it by value (`std::shared_ptr<const ...>`). The per-iteration `plan` is owned by the request's
  lambda (`std::make_shared<StageResourcePlan>()` captured by value). `draft_of` keeps working, because the
  draft points at the request's own plan object.
- **LTX VAE (:505-550).** The `traced` deque becomes one `shared_ptr<StageResourcePlan>` per request. `model()`
  is built per request inside the trace. Concurrent `forward` on one module is not proven safe (research), so
  only the immutable master is shared.
- **SDXL denoise (:617-700, :842, :936).** `sdxl_unet_alternatives` becomes `sdxl_unet_alternative(index)`, one
  request per query tile. The key gains `.count("attention_query_tile", 0|128)`. The two requests go through
  `plan_each`, and the results are concatenated in alternative order: what placement saw before, in the same
  order.
- **MOSS / Anima VAE (`image_family_resource_plan.cpp:717-719`, `moss_pipeline.cpp:2622-2685`).** The key loses
  `vae_tiles` and `vae_tile.N`. One request per (tile, batch) candidate, with `.count("tile", t)` and
  `.count("batch", b)`, like SDXL VAE. `ImageTemplate::tiles` stays the candidate source. `moss_pipeline.cpp`'s
  tile × batch loop becomes a single-candidate trace body. Its loop is deleted.
- **Upscaler rrdb (`upscaler_cache.cpp:410-460`).** The same: one request per tile candidate, and the list
  keying is deleted.
- **H3 VAE decode.** Already one candidate, built per trace. It goes through `plan_each` with its one request,
  so one entry serves every family.

###### A4. One trace flight per card model (`src/plan_cache.cpp`)

- `trace_flights` is keyed by `templated_memo_key` (:813) without the cuda index: the template key (it holds
  the card model) plus the bindings. `exact_flights` stays per cuda, because exact plans hold device-prepared
  operators.
- A waiter on another card of the same model gets the flight's new variant. It then evaluates that variant for
  its own cuda (`used->evaluate(bindings, cuda, ...)`, operator preparation for its device), and memoises under
  its own memo key.
- If the flight threw, each waiter retries with its own trace, so a throw never spreads to the other card (the
  rule at :1180: a throw proves nothing of the template).
- Savings: on hosts with identical cards, one trace instead of N for each new key or size. It saves CPU and
  plan threads, not wall time (today both cards trace at once). Glucose's cards differ (T3).

###### A savings (from the numbers above)

- `denoise_base`: two alternatives traced one after the other become two parallel traces. The wall time of a
  cold build drops toward half of 1.1 s. T2 measures it, accepting ≤ 0.65 × the serial p50 at the same keys. That
  acceptance number is mine, and T2's result replaces it.
- `sdxl_vae_decode_final`: about 30 candidates at about 12 ms. 406 ms divided by free threads, toward 100 ms
  on glucose. B also hides it.
- MOSS VAE: 72 keys collapse to a few candidate keys, which remove most of its 72 "no variant yet" traces. That
  is most of 146 s.

##### B. The next stage planned ahead, from the producer's own plan

###### B1. Output layouts in the plan (`include/foxburrow/plan_template.hpp`, `src/plan_access.cpp`, `src/plan_template.cpp`, `include/foxburrow/stage_resource_plan.hpp`)

```cpp
// One published output as the plan predicts it: what the bus will hold at `slot` when the stage ends.
struct PlannedOutput {
    int slot;
    std::vector<std::int64_t> sizes, strides;
    std::int64_t storage_offset;
    std::int64_t storage_bytes;          // the storage's bytes (output_bytes' formula, unaligned)
    c10::ScalarType dtype;
};
// StageResourcePlan gains:  std::vector<PlannedOutput> outputs;   (empty: not declared, see B4)
```

- A trace records the formulas: `PlanDraft` gains `std::vector<DraftOutput> outputs`. Each `DraftOutput` holds
  a slot, the `ExprId`s of every size and stride and of the storage offset and bytes, and the dtype.
  `finish_trace` (:932) fills it from `trace->layout_of(t)` and the storage formula that `output_bytes` (:847)
  already computes. The storage formula is shared with `output_bytes`, not copied.
- Template evaluation evaluates them like every `PlanField`, so a memo or template answer carries outputs at the
  job's bindings.
- Which traced output is which bus slot: `PlanRequest` gains `std::vector<int> output_slots`. The family sets
  it where the trace body's returned tensors are the stage's published outputs, in order (SDXL denoise:
  `{0}`, the latent).
- `finish_trace` throws `std::logic_error` when `output_slots` is set and its size differs from the output
  count. A family that does not set it records no outputs: its consumers get typed `AheadUnavailable`, counted.
- Exact-tier plans record the traced numbers.
- Format: the 2.3 store's variant body gains the output expressions. `kFormat` is bumped to 9, after 2.3's 8,
  in the same release as 2.3 if both land together. The store directory is per build (2.3 §4), so there is no
  cross-version reading and no rollout compatibility to keep. No wire format and no bot change.

###### B2. The forecast check at publish (`src/stage.cpp:858`, `src/stage_output_fingerprint.cpp`)

- In `StageBus::publish`, next to `fingerprint_stage_output`: when `StageResourcePlanScope::current()` has
  outputs, the planned output for `slot` is compared with the published tensor's sizes, strides, offset,
  dtype and storage bytes.
- A difference is a WARN `[plan] forecast: stage=<id> op=<op> slot=<n> planned=<...> published=<...>`. It
  increments `forecast_misses` on the op record (GET /plan).
- This is a check on the plan's own claim. It never changes the job: the published tensor is what it is.
- A miss means the consumer's ahead build was keyed on a wrong forecast, so it planned under other bindings,
  and its Ready build traces as today. A miss costs time, never correctness.

###### B3. Phantom inputs (`include/foxburrow/plan_access.hpp`, `src/plan_access.cpp`)

```cpp
// A tensor with every property of the input the bus will hold (device, dtype, sizes, strides, offset, storage
// bytes) and no data: Meta-dispatched, its storage on `device` with a null DataPtr and no allocator. Any op on
// it runs a Meta kernel (a data read throws); nothing can launch on the device.
at::Tensor phantom_input(const PlannedOutput& output, at::Device device);
```

How it is built:

- `c10::Storage(c10::Storage::use_byte_size_t(), output.storage_bytes, c10::DataPtr(nullptr, device), nullptr,
  false)`.
- A `c10::TensorImpl` with that storage, `DispatchKeySet(DispatchKey::Meta)` and the dtype's `TypeMeta`.
- Then `set_sizes_and_strides` and `set_storage_offset`.

Ahead guard: `PlanAheadScope` (thread-local, in `stage_resource_plan.hpp`).

- While it is active, `FbCudaAllocator`'s allocation path (`src/cuda_allocator.cpp`) throws
  `AheadAllocationRefused`.
- Planning never allocates device memory: traces use the Meta allocator. So an allocation on an ahead thread is
  a planner touching a phantom's data through an op with no meta kernel, as the FakeTensor docs warn.
- The ahead build then fails as `AheadUnavailable::PlannerTouchesInputData`, logged with the op and counted.
- This is what makes REQUIREMENTS 17 enforced, not assumed: no ahead work can take VRAM.

###### B4. Asking ahead (`src/scheduler_driver.cpp`, `include/foxburrow/stage.hpp`)

```cpp
enum class AheadUnavailable : std::uint8_t {
    ProducerNotPlaced,          // a producer has neither a committed plan nor a published output
    ProducerOutputsUndeclared,  // a producer's plan has no PlannedOutput for the slot (B1)
    SideChannelInput,           // the planner returned no plan: it reads a product not on the bus (SDXL denoise)
    PlannerTouchesInputData,    // B3's guard refused
    Composite,                  // cohort builds plan as one; not ahead
};
// Stage: the inputs its plan would read on `card` now, for an ahead build: each input published already is
// the real retained tensor; each still being made is a phantom from its producer's committed plan.
std::variant<std::vector<torch::Tensor>, AheadUnavailable> forecast_inputs(const StageBus& bus) const;
```

- `forecast_inputs` walks `inputs()` (`OutputRef.producer_stage_id`, slot).
  - Published: `bus.retained` as today.
  - Not published: the producer's `committed_resource_plan(producer_cuda)`, then the `PlannedOutput` for the
    slot, then `phantom_input(planned, producer device)`.
  - The device is the producer's card. That is what the real input will be on, and `input_layout` then decides
    contiguity exactly as for the real one.
- `start_plan_builds`: after the Ready loop, for every live job, each `Pending` stage whose every producer is
  Running or Done is asked with `ask(stage, owner, PlanTaskClass::Ahead, forecast)`.
  - One level deep only: the window is the producer's run time. A stage two levels down has no committed
    producer plan yet.
  - A forecast that is `AheadUnavailable` records the reason once per stage (`ahead_unavailable_[reason]`,
    GET /plan) and asks nothing.
- The training loop (:1281-1339) keeps its own gating (`state_exists`, `kAheadReplayAfterPct`: graph captures
  read what the replay would race). It asks through the same `PlanTaskClass::Ahead`, with
  `retained_inputs` as its forecast. Its `ask(..., /*ahead=*/true)` call becomes the class form, and the
  separate `bool ahead` parameter is deleted.
- `plan_worker` (:1660-1700):
  - `wanted` for an Ahead task stays "Pending, and owner live". The build runs under `PlanAheadScope`.
  - An empty plan, or a typed failure, goes to `ahead_failed` (the existing path: asked again at Ready as
    ordinary, :1206-1215).
  - The book merge at `stage_resource_plan.cpp:541-543` applies to every ahead build, not training only. It
    keys on the task class, not a training flag.
- An ahead build's retained and copy bytes, computed from phantoms, are discarded. Its result is never
  committed. Only the plan cache (memo, templates) and the stage's book are warmed.
- At Ready the ordinary build runs with the real inputs. With a correct forecast it is a memo hit in
  milliseconds, plus `kPlanReplayGrace`.

###### B savings

When the producer runs longer than the consumer's plan takes, all of the consumer's cold cost leaves the path.
That holds for every stage after a sampling stage:

- `sdxl_vae_decode_final` (p50 406, p90 927 ms), `sdxl_denoise_hires` (402), `sdxl_esrgan` (638).
- `moss_vae_decode` (p50 1,336; 146 s in one run), `moss_hires_encode` (1,270).
- `h3_vae_decode` (p50 4,398, max 8,226), `ltx_vae_decode` (max 9,125).

It does not help a job's first sampling stage. Its producer is the text encoder, whose run is about 0.1-0.4 s,
and SDXL denoise reads its conditioning through a side channel (`SideChannelInput`). C and A cover that stage.

##### C. Coverage probes for the stage that cannot be planned ahead

###### C1. Binding history (`src/plan_cache.cpp`, a `measurement_table`)

- `plan_bindings.tsv` in the cache dir. Line: `binding \t 1 \t <family> \t <op> \t <symbol names joined by ,>
  \t <values joined by ,> \t <count> \t <UTC last seen>`.
- Appended when a non-probe request's bindings are first seen for that (family, op, symbol names). Appended
  again each time its count reaches a power of two, so lines grow with log2 of uses and need no fixed cap.
- Read whole at start; a later line wins. Rewritten compacted at start through `measurement_table::rewrite`.
- The history does not depend on the build, so a new build, cold in the 2.3 store, still knows the sizes this
  burrow serves. That is the case that matters most.
- Sizes are user choices about the image, not prompt text. No user text is stored.

###### C2. When probes are made

- After `plan_worker` reports an ordinary stage build, the stage's probes are queued when `Stage::probe_support`
  is `Supported` and the plan was a full trace or template+verify for key K.
- Candidates: the history's tuples for K's (family, op, symbol names), in descending count, then most recent.
  A tuple already covered is dropped.
- "Covered" is the new `PlanCache::would_trace(request_key, bindings)`. It takes the template entry under its
  mutex and finds the first variant whose guards and R3 pass, without preparing operators. It returns
  `std::optional<std::string>`, the reason, exactly the text `plan_stage` would give.
- Each candidate becomes a `PlanTaskClass::Probe` task on one card of K's card model. It reuses the
  ordinary build's `PlanTask` with a `PlanProbe` in place of inputs.
- A probe task is `wanted` while its owner job is live and not terminal: the existing check, unchanged.
- Probe tasks of a stage are dropped when its job ends (HotSpot's stale entries).

###### C3. What a probe runs (`include/foxburrow/stage.hpp`, each family)

```cpp
struct PlanProbe { std::vector<std::int64_t> bindings; };     // in K's symbol order
enum class ProbeSupport : std::uint8_t { Supported, InputsFollowSymbols, NoExplicitPlanner };
virtual ProbeSupport probe_support() const { return ProbeSupport::NoExplicitPlanner; }
virtual void probe_resource_plans(const Gpu& card, const std::vector<torch::Tensor>& inputs,
                                  const PlanProbe& probe) const;
```

- The family builds its request with its own code at the probe's sizes, from a copy of the job's parameters
  with only the probed size fields replaced. For SDXL denoise base that is `width`, `height` and `steps`, the
  symbols the planner declared, by their indices. The call is `sdxl_denoise_resource_plans(prepared,
  conditioning, request', card, false, w, h, inputs, tokenizer)`.
- Mechanical guards in `plan_stage`, under a thread-local `PlanProbeScope`:
  1. The probe request's key text must equal K's. Otherwise: `ProbeKeyDiffers`, logged and counted, with no
     trace. This proves the probe is the same key.
  2. No declared input tensor may have a dimension that is a probed symbol. Otherwise:
     `InputsFollowSymbols`, recorded on the stage so it is not asked again. The probe has no input at that
     size. This holds for SDXL txt2img base denoise, whose inputs are empty.
  3. `memoize` is forced false, and the probe adds nothing to `uses` (`kCheckInterval` counts real uses) or to
     the PlanBook.
- Why a probe's verification is valid for real jobs: a probe is an ordinary `plan_stage` call, with template
  evaluation, a verification trace, R4 `compare_plans` and discards on disagreement.
  - It is a real trace of K at the probe's bindings. A real job at those bindings with key K would trace exactly
    that: the premise the memo and the templates already rest on.
  - So no template is ever served unverified, R2/R3/R4 and the settle check (E19) apply unchanged, and no size
    is guessed.
- Families in this design:
  - SDXL denoise base, txt2img (`Supported`).
  - MOSS / Anima / Z-Image DiT. Their planner gets an explicit-params entry (`image_family_resource_plans(...,
    const GenerateParams& params)`): the `get_job_for_stage` lookup at :670 moves to the caller, and
    `probe_resource_plans` passes the copy.
  - H3 and LTX DiT: the same refactor at `h3_resource_plan.cpp:165` and `ltx_resource_plan.cpp:271`.
  - Every other stage stays `NoExplicitPlanner`. They are stages B hides, whose window is their producer's run.

###### C savings

- `denoise_base`: R3 plus "no variant applies" is 164 of 248 traces (GET /plan) and 243 of 346 (run 03:56),
  so 66-70%.
- Probes run during each job's remaining run time. A SDXL job runs several seconds and a probe takes about 1 s
  per free plan thread, so the top sizes are covered after a key's first few jobs.
- Upper bound: about 200 of the 06:50 run's 310 s leave the path. T5 measures the real share.
- The remainder is the key's first job ("no variant yet", 78 of 248), which the owner accepted (E19), at half
  cost after A.

##### D. Priority classes (`include/foxburrow/scheduler_driver.hpp:286-352`, `src/scheduler_driver.cpp`)

```cpp
enum class PlanTaskClass : std::uint8_t { Fanout, Placement, Ahead, Background, Probe };  // dequeue order
```

- `plan_queue_` becomes one queue ordered by class, then FIFO. `PlanTask::background` and `PlanTask::ahead`
  are replaced by `PlanTaskClass klass`.
- `Fanout` tasks (A1's group tasks) come first: they belong to a build already running.
- `background_may_run_locked` becomes `may_run_locked(PlanTaskClass)`: any class after `Placement` may not take
  the last free plan thread. A placement build then always has a thread.
- Running tasks are never pre-empted. A probe holds a thread for at most one trace (about 1 s), and the free
  thread covers that time.
- The thread limit is unchanged.
- Admin jobs get no class of their own: the class comes from the task, never the job.

##### Failure paths (all typed, none silent)

| Failure | Handling |
|---|---|
| A fan-out task throws | The group waits for all its tasks, then rethrows the first by request order, as the serial loop would. |
| Phantom forecast wrong | B2 WARN and counter. The ahead work is wasted and the Ready build traces as today. |
| Ahead refused | `AheadUnavailable` reason counted per op. The stage is asked at Ready as an ordinary build. |
| Probe key differs, or inputs follow the symbols | Typed, counted. The stage's `probe_support` is cached false for that reason. |
| Probe trace fails or disagrees | Exactly `plan_stage`'s existing handling (discard, exact tier). |
| Job ends with tasks queued | The `wanted` check drops them (existing). |

GET /plan gains, per op: `fanout_tasks`, `fanout_inline`, `forecast_misses`, `ahead_builds`,
`ahead_hits` (Ready builds answered by memo after an ahead build of the same stage), `ahead_unavailable{reason}`,
`probes`, `probe_traces`, `probe_refused{reason}`.

##### What is deleted

- The list keying `vae_tiles` / `vae_tile.N`, `moss_pipeline.cpp`'s candidate loop, and the upscaler list
  keying.
- `sdxl_unet_alternatives`' loop.
- `PlanTask::ahead` and `PlanTask::background`, and `background_may_run_locked`.
- The `bool ahead` parameter of `ask`.
- The training-only condition in the book merge.

#### Step-by-step implementation plan

Commit and push each step the moment it is written (owner rule). There is one build, at the end, before the
tests.

1. **`PlanThreadContext`, `PlanTaskGroup`, `plan_each`, `install_plan_fanout`.**
   - Write the thread-local audit table as the class comment: every `thread_local` of the grep above,
     classified. Add the diagnostic re-trace.
   - Lock `DeferredPlanChecks::note` and `take`. Merge rules for `PlanBook`, `PlanStructureScope` and
     `preparation_ms`.
   - Files: `plan_cache.hpp/.cpp`, `stage_resource_plan.hpp/.cpp`, `lora.cpp` (the structure scope's append).
2. **`PlanTaskClass` and the one class-ordered queue.** The `Fanout` class and its submit, `may_run_locked`,
   and `SchedulerDriver` installing the fan-out at start. Files: `scheduler_driver.hpp/.cpp`.
3. **Self-contained requests and per-candidate keying, through `plan_each`.** Sites in this order: SDXL
   denoise alternatives, SDXL VAE, LTX VAE, H3 VAE, MOSS / Anima VAE, upscaler. Delete the list keying.
4. **One trace flight per card model** (`plan_cache.cpp` flights, the waiter's evaluation for its own cuda).
5. **`PlannedOutput`, `DraftOutput`, `output_slots`, evaluation, store `kFormat` 9.**
   - Set `output_slots` in every family whose trace returns the stage's outputs.
   - Read each `finish_trace` call (26 sites, `grep -rn "finish_trace(" src`). Where the returned vector is not
     the bus outputs, leave `output_slots` unset: the consumer then reads `ProducerOutputsUndeclared`.
6. **The publish forecast check** (`stage.cpp`) and its GET /plan counters.
7. **`phantom_input`, `PlanAheadScope`, the allocator refusal, `forecast_inputs`, `AheadUnavailable`**, the
   ahead asks in `start_plan_builds`, the training loop on the class form, and the book merge by class.
8. **`plan_bindings.tsv`, `would_trace`, `PlanProbe` / `ProbeSupport` / `probe_resource_plans`.**
   - The `PlanProbeScope` guards in `plan_stage`, probe queueing after an ordinary build, and dropping a
     stage's probes when its job ends.
   - SDXL base denoise first, then the explicit-params refactor of the image-family, H3 and LTX planners.
9. **Key fragmentation, measurement only, no code.** From GET /plan after T5, count SDXL `denoise_base` keys that
   differ only in `hires_*` or `denoising_strength` (txt2img). Write the numbers into this file and the plan, as
   owner decision 2's evidence.
10. **Build once**, restart glucose (memory rule: always restart glucose after a build), and run T1-T7. One full
    test set at the end (T8).

#### Tests (glucose only, short, each proves one point)

- **T1: Fan-out gives the same plans.**
  - Run: `[scheduler] plan_trace_dir` set (the existing test-only diagnostics switch), fresh store, one job per
    converted family from `tools/testset/fb_plan_paths.jsonl`.
  - With tracing on, `plan_each` re-traces inline on the caller, after the group ends, every request that a pool
    thread answered with a full trace (A1, "diagnostic re-trace"). It compares the two with `compare_plans` at
    zero tolerance and writes `[plan] fanout differs: <op> <detail> <diff>` as an ERROR on any difference.
  - Pass: no such line. Any line names the request whose context the audit missed. A previous build is not run:
    no previous binaries are kept (owner rule).
- **T2: Parallel alternatives cost less wall time.**
  - Run: the 06:50 settle set's SDXL subset (`make_settle_set.py`, pass A), fresh store.
  - Pass: `denoise_base` plan-build p50 ≤ 0.65 × 1,105 ms. That number is mine, stated as such, and T2's
    result is recorded in its place.
  - If it is not met: the per-trace CPU contention is read from `[plan-build]` elapsed per task, and the step
    stays in, because parallel is never slower than serial in wall time. The finding is recorded.
- **T3: One flight per card model.** Glucose has no two cards of one model (5090 and 5080), so T3 proves the
  part glucose can show.
  - Run: one new key submitted to both cards at once, on a fresh store.
  - Pass: two traces, one per model, and neither waits on the other's flight. Flight keys hold the card model,
    so different models never share a flight.
  - Run: two jobs of one new key pinned to cuda0 at once.
  - Pass: one trace. The second answer is the flight's result, as today.
  - On a host with identical cards, the saving shows in GET /plan as one trace per key and model instead of one
    per card. It is read there, read-only, after a rollout the owner orders.
- **T4: Ahead hides downstream planning.**
  - Run: 10 SDXL hires jobs, 5 MOSS jobs and 2 H3 videos at sizes new to a fresh store.
  - Pass: for each stage after a sampling stage, the Ready build is a memo hit (`ahead_hits` = its builds) and
    `forecast_misses` = 0. Its `[plan-build] stage=... elapsed_ms` line is absent: the line is logged only over
    250 ms (`scheduler_driver.cpp` after :1697). Before this change those stages logged their 0.4-8 s there.
  - Also check: no `AheadAllocationRefused` and no `AheadUnavailable::PlannerTouchesInputData` for any stage
    in the set.
- **T5: Probes cover new sizes.**
  - Run: on a fresh store with a seeded `plan_bindings.tsv` (the top 20 Illustrious sizes from the prod TSV),
    one txt2img key at 1024×1024, then the same key at 5 other top sizes, 10 s apart.
  - Pass: the 5 later jobs answer by template with no trace on their path. `probe_traces` > 0. The settle and
    R4 counters show 0 differences.
- **T6: Probes do not slow running jobs.**
  - Run: 20 SDXL jobs back to back with probes queued, then the same 20 with a fresh store and an empty
    `plan_bindings.tsv`.
  - Pass: the jobs' denoise `it/s` p50 within the run-to-run spread of two runs without probes, measured in
    the same session.
  - If it fails: the measurement goes to the owner (owner decision 1).
- **T7: Typed refusals.**
  - Run: one SDXL txt2img job. It must report `ahead_unavailable{SideChannelInput}` for `denoise_base`.
  - Run: one img2img job. Its probe must report `InputsFollowSymbols`.
  - Pass: each reason appears once per stage, with no trace.
- **T8: The full test set** (`tools/testset`), once, at the end.

#### Risks

- **A missed thread-local in the fan-out gives different plans.**
  - Prevented by the audit table in step 1. Detected by T1, an exact trace diff.
  - In prod: R4 and the settle check compare traces within a key. A context error that changes every fanned
    trace alike would escape them, so T1 is the gate before any rollout.
- **Fan-out starves placement.** `Fanout` belongs to an already-running build, and the caller helps. Ahead and
  Probe never take the last free thread. Placement keeps a thread.
- **CPU contention on prod's slower CPUs (REQUIREMENTS 30).**
  - Probe and Ahead work runs only on free plan threads, and the thread limit is unchanged.
  - T6 measures the effect. Owner decision 1 covers what happens if prod shows otherwise.
- **The phantom reaches device code.** Meta dispatch means any op is a Meta kernel or a throw. `PlanAheadScope`
  refuses device allocation (REQUIREMENTS 17). T4 checks memory is unchanged.
- **Wrong forecast.** B2 counts it per op. It costs only wasted ahead work. The Ready build is unchanged.
- **Ahead holds the driver gate during a capture.** It is the same exposure as today's Ready builds on a busy
  card: preparation waits out foreign captures (`convolution_plan.cpp:367-371`). Training's settling rule stays.
  T4's job timings would show a stall.
- **More keys from per-candidate requests** (the SDXL attention tile, VAE candidates).
  - Every key is smaller and shared across sizes, so the count falls for MOSS and the upscaler. SDXL denoise
    doubles its keys, each with half the work.
  - The 2.3 store's LRU budget covers it, and GET /plan shows keys per op.
- **Probes hold the job's host objects.** Only while the job lives, as the stage already does.
- **`plan_bindings.tsv` grows.** One line per distinct tuple plus log2 of its uses. It is compacted at start.

#### Owner decisions

1. **Coverage probes are burrow-side, from the burrow's own history of sizes.** REQUIREMENTS 17 says "the bot
   anticipates demand". Here the burrow anticipates, but only in planning, which the bot cannot see: plans are
   build-specific and internal.
   - Probes use no VRAM, load nothing, and run only during a live job of the same key.
   - Recommended: yes, as designed, gated on T6.
   - Evidence: 66-70% of `denoise_base` traces are this case (GET /plan; run 03:56). The top 20 sizes are 85% of
     prod's Illustrious jobs.
2. **SDXL base key fields that may be unread** (`hires_*`, and `denoising_strength` for txt2img).
   - Recommended: keep them in the key. Removing them is an assertion the code does not prove (alternative 15).
   - Step 9's measurement shows what they cost in keys. If it is large, the proven fix is a separate item: a
     base-pass request type that does not carry those fields at all, for the plan or the run. That would be the
     owner's call.

## DESIGN 5.5: late claim reply (cancel by attempt, engine fence, claim deadline, reconcile by attempt)

### Design: claim hand-off between bot and burrow; a claim reply after the bot gave up (plan 5.5, list F.45a)

2026-12-18. Design only; nothing here is built.

This design includes searching every bit of code for duplication and correcting it.

#### Summary

Today a claim whose answer the bot does not get can leave an accepted, running attempt on a burrow that no bot
tracks. It ends as wasted card time, and its result is thrown away (`ClaimForDeliveryLocked` accepts only
the current attempt). The list item is out of date in three ways. The wait is 8 s, not 30 s. A timeout cuts
the whole session (`MarkBurrowDown`), so the late reply is almost never even read. And the same orphan is
left by every lost acknowledgement: the 5 s no-frames watchdog, a network drop, a bot restart between send
and reply.

The engine's cancel by attempt is already exact. It cancels only when the job's ACTIVE fence equals the named
epoch, under the same per-job mutex every accept path takes. This design proves that by code read and by test
T1, then builds the full protocol on it, in four parts:
1. **A fence in the engine.** A cancel naming an attempt the burrow has not seen yet fences it. The engine
   also refuses a claim it starts after the bot's deadline. And it says what each cancel did, as a typed
   outcome.
2. **Cancel at the timeout, without waiting.** At a timeout the bot cancels that attempt and does not wait
   for the answer. The job goes elsewhere at once. The session stays up; the burrow only gets no new claims
   until its frames are answered again.
3. **Reconciliation by attempt.** The bot reconciles against an epoch-bearing list of the attempts the burrow
   holds. It adopts an untracked attempt it still needs, with no re-run, and cancels one it does not.
4. **Claims off the session strand.** Claims leave the session's serial frame strand, so no frame of the
   session waits behind another.

#### What the code does today (read 12-18)

##### Bot (`~/dev/bot/src/makefoxsrv/cs`)

**`FoxBurrowWorker.SendClaim`** (`FoxBurrowWorker.cs:6640-7105`):
- It registers a `ClaimPublication(job, epoch)` (`:6478-6501`) and a waiter in `_claimWaiters` keyed by
  `req_id`.
- It builds the frame and sends it under `_wsWriteMu`.
- It waits `claimWaitSeconds = TRAIN ? 180 : 8` (`:6673`, `:6990`).
- On a timeout or a send failure (`:6992-7005`), it calls `MarkBurrowDown("claim N: no claim-ACK within 8 s")`
  and returns `AlreadyClaimed`.
- On `Won`, it calls `SetAttemptEpochAsync` (`:7013`), then promotes the job (`PromoteToWorkerAsync`,
  `:7082`).

**`OnClaimResult`** (`:6524-6603`): a reply whose waiter is gone is dropped. Its comment (`:6528-6534`) gives
the reason no cancel is sent: a cancel by job id could kill a re-dispatch on the same burrow.

**`FailPendingClaims`** (`:6507`): a disconnect completes every waiter as not won. It does not record whether
the frame had already gone out.

**`MarkBurrowDown`** (`:2328`) closes the socket. The teardown (`:2118-2206`) then re-queues every PROCESSING
job of the burrow: pictures go elsewhere at once; videos are held for the burrow for 240 s
(`VideoHeldForBurrow`).

**Epochs.** `FoxQueue.NextOfferEpoch` (`FoxQueue.Dispatch.cs:61`) mints a new epoch for each offer. `Gen` is
the bot's boot time in unix seconds and `Seq` is a process-wide counter. So epochs increase strictly within a
process and from one restart to the next. `CurrentAttemptEpoch` (`FoxQueue.cs:~505`) is published only after
a `claim_ok`.

**Cancel senders.** All go through `CancelOverWs(jobId, epoch, keep)` (`:5740`), which always names the epoch:
- `CancelTaskLocal` (`:1087`), with a REST fallback `DELETE /api/v1/jobs/<id>?epoch_gen&epoch_seq`;
- `TrySendCancelToBurrow` (`:1161`);
- the removal give-back (`:2264`);
- the removal during promotion (`:7096`).

The engine answers every cancel with `ack of=cancel ok reason`. `OnAck` (`:5884`) does not read that answer.

**What the burrow says it has.** `NoteWhatBurrowHas` (`:4465`) reads the welcome's `in_flight`, the status
frame's `active_jobs` and `kept_results` (job ids only, no epochs) into `_burrowHas`. The dispatcher uses
`_burrowHas` only to decide jobs held for that burrow (`FoxQueue.Dispatch.cs:705-751`: "found again" →
`SendClaim` there).

**Orphan reconcile** (`:4606-4674`) runs in ONE direction only: a job the bot thinks is PROCESSING on the
burrow, but which the burrow has not listed for 20 s, is re-queued. Nothing handles the reverse case: an
attempt the burrow holds that the bot does not track there.

**Frames that already drop other attempts:**
- the terminal outbox consumer (`:4728-4748`, epoch compare);
- REST results (`QueueRestResult` `:5430`, exact attempt);
- delivery (`ClaimForDeliveryLocked` `FoxQueue.cs:984`: exact epoch, worker and PROCESSING);
- job_event liveness and weights_done (`:5152-5180`; 6.9 parses the attempt once).

**Restart holds** (`FoxQueue.cs:1690-1730`): a row that was PROCESSING with a `WorkerID` when the bot
restarted is held for that burrow (`HoldFor`). A row that was mid-claim (still PENDING) is not held.

##### Engine (`src/http_server.cpp`, `src/work_queue.cpp`)

**Fence** (`:157-207`):
- `g_claim_fence[job]` holds the ACCEPTED epoch of the live attempt.
- `g_retired_claim_fence` holds the epoch after the terminal. It is bounded at 65,536, oldest out first.
- `highest_claim_epoch_locked` returns the active value if there is one, else the retired one.
- `g_durable_terminal_jobs` (`:310-322`) is a separate set: jobs claimed by a session that declared
  `result_rest_v1`.
- All of it is in memory. A burrow restart loses it, together with every job and every claim frame in
  flight.

**`cancel_job_attempt`** (`:225-248`). Under `job_delivery_mutex(id)` and then `g_claim_fence_mu`, it cancels
only if `g_claim_fence[id] == epoch`. Otherwise it answers the single text "attempt_epoch does not match the
active claim", whether the attempt is older, newer, ended or never seen. `WorkQueue::cancel(expected)`
(`work_queue.cpp:185`) cancels only that `Job` object (`jobs_[id].get() == &expected`).

**`ws_handle_claim`** (`:2583-3439`), in order:
1. the superseded pre-check (`:2653-2673`);
2. `take_up_existing` (`:2697-2751`): a claim for a job already here, running or with its result kept, ADOPTS
   it. The fence moves to the new epoch, the submitter is re-pointed, and nothing re-runs (logged
   `[reclaim]`);
3. the refusals (`:2762-3321`);
4. `acquire_admission` (`:3172`);
5. `take_up_existing` again;
6. `job_delivery_mutex` (`:3337`) and the fence re-check (`:3346-3374`);
7. `WorkQueue::submit`, `register_submitter`, the fence commit (`:3410-3415`) and `claim_ok`.

The superseded `claim_error` JSON is written out by hand three times.

**Frame strand.** Each session's frames run in FIFO order on ONE serial strand (`WSSession::on_read`
`:850-877`, `ws_handler_pool()` `:2230`, hardware_concurrency threads shared by all sessions):
- A slow frame blocks every later frame of that session (head-of-line).
- `dispatch_frame` (`:879`) skips frames once the session is closing.
- A handler that is already running finishes. A claim being handled when the socket dies is still accepted,
  with a dead session as its submitter.

**Session close** (`WSManager::remove` `:1025`) leaves the session's jobs running. The welcome's `in_flight`
(`:6279-6307`) and the status frame's `active_jobs` (`append_ownership_snapshot` `:385`) list them, with no
epoch, and are built by two different loops.

**Every path that installs a bot job id takes `job_delivery_mutex(id)`:** the claim accept (`:3329`),
`take_up_existing` (`:2693`), the push submit (`:2480`, local id) and the REST submit (`:6971`). The terminal
callbacks retire the fence under it (`:8856-8947`). Local embeds use their own `llm-embed-N` ids
(`embed_local.cpp:22`).

The welcome advertises `epoch_cancel_v1` (`:6338`).

##### Evidence (logs and databases, read-only)

**Claim timeouts are rare.** The prod `log` table, kept since 2026-11-18, holds 0 "no claim-ACK" warnings and
0 `MarkBurrowDown` lines; the test DB holds none either.

**Session cuts open the window.** "no frames received for 5 s" cuts, in 31 days:
- prod: 28 (workers 41, 42, 43, 45, 47);
- test: 27.

Each one fails every claim in flight on that session. Lost acknowledgements therefore come mostly from
session cuts and restarts, not from slow replies.

**Glucose's log** (last 4 GB, `grep -a`):
- 413 `ws hello` lines;
- 254 `[cancel] received` lines, about 40 of them logged at WARNING as "NOT cancelled: attempt_epoch does not
  match the active claim". Most are cancels after the job had already ended, where the fence is retired. One
  text covers four different cases, at the wrong level.
- 7 `[reclaim]` adoptions, such as "job 35483572 claimed again while it runs here: kept as it is" and "job
  35480817 claimed again: re-delivering its kept result, no re-run". Adoption works in production today.

**No timing exists anywhere** for how long a claim takes to be answered. No line on either side measures it.

#### Owner rulings that bind this item

- Plan, "Bot rulings" (`plan-missed-items-2026-12-18.md:173-183`), OWNER 2026-12-18:
  > "we don't want to kill the good copy, so go with the safest route that wastes the least work. If we're
  > not confident we can cancel without ruining a potentially good job, just let it do what it does now."

  The cancel must name the ATTEMPT, never the job id alone. It is built only if it is proven that it can
  never touch another attempt (by a code read and a targeted test). Otherwise the reason is recorded.
- `no-waiting-after-acceptance`: accepted work never waits, and no refusal loops. At a timeout the bot never
  received an acceptance, so the job must not sit waiting for the burrow's answer while another burrow could
  take it.
- `no-draining-burrows`: never make a burrow wait for in-flight work. Nothing here drains or pauses
  admission.
- `never-fall-back-silently`: every outcome is typed and logged; nothing is dropped without a line.
- `job-control-one-job-per-lane`: an adopted attempt keeps the lane it already holds, so no second copy runs.
- `withdrawn-job-cancel-2026-12-15` and DESIGN 1.3: a cancelled orphan's stage failure is its cancel. It
  charges the card nothing, so cancelling an orphan cannot hurt the card's health.
- `websocket-reconnect-invisible` is about the bot's web pages. It does not bind here. Its spirit is kept: a
  slow claim no longer cuts a healthy session.
- `callback-shapes-never-change`: no Telegram callback is touched.
- Brief rules: no environment tunables; no magic numbers where a computed value exists; unused code removed;
  typed values rather than string matching; no `!` in C#; warnings are errors.
- REQUIREMENTS 14 ("Old attempts cannot modify a replacement job"), 26 (no compatibility path left after its
  rollout), 25 (settings only in INI/API; none added).

#### Research (sources and what each gave)

1. **Kleppmann, "How to do distributed locking"** (2016,
   https://martin.kleppmann.com/2016/02/08/how-to-do-distributed-locking.html).
   - A lease or timeout alone cannot stop a client that does not know it expired (pauses, delayed packets of
     up to 90 s). "You simply cannot make any assumptions about timing."
   - Safety needs a monotonically increasing fencing token that the RESOURCE checks, rejecting any token
     lower than the highest it has seen.
   - Our attempt epoch is that token, and the burrow is the resource. So the timeout is never what makes
     this safe; the burrow's check is.
   - It also gives the tombstone rule: a token the resource has seen as "cancelled" must be refused later.
2. **Google Borg** (Verma et al., EuroSys 2015, https://research.google.com/pubs/archive/43438.pdf, §3.3):
   > "If a Borglet does not respond to several poll messages its machine is marked as down and any tasks it
   > was running are rescheduled on other machines. If communication is restored the Borgmaster tells the
   > Borglet to kill those tasks that have been rescheduled, to avoid duplicates. A Borglet continues normal
   > operation even if it loses contact with the Borgmaster."

   This is exactly our reconcile: the agent keeps running; on contact the scheduler kills only the copies it
   has replaced.
3. **Apache Mesos, task reconciliation** (https://mesos.apache.org/documentation/latest/reconciliation).
   - Messages between scheduler and master "may be dropped", so the scheduler reconciles explicitly and
     periodically, and after every failover or re-registration.
   - "When an unknown task is encountered, the scheduler should kill or recover the task."
   - This is the adopt-or-cancel rule, and the reason to run it on every ownership list rather than only at
     a timeout.
4. **HashiCorp Nomad, `disconnect` block**
   (https://developer.hashicorp.com/nomad/docs/job-specification/disconnect).
   - The allocations of a disconnected client become "unknown" and are replaced.
   - On reconnect, `reconcile` chooses which copy survives (`keep_original`, `keep_replacement`,
     `longest_running`).
   - Our choice is keep-what-the-scheduler-tracks when a replacement exists, and keep-the-original
     (adoption) when none does. That is "least work wasted": the original is the furthest along.
5. **Temporal activity task tokens**
   (https://docs.temporal.io/activity-execution;
   https://community.temporal.io/t/activity-timeout-and-temporal-server-connectivity-issue/8869).
   - A token is per attempt. After a timeout the server refuses a late completion from the old attempt, and
     the activity code is not stopped by the timeout itself.
   - This is the same as our "results of another attempt are never delivered". Cancellation reaches the
     worker only through its heartbeat; ours reaches it through the cancel frame.
6. **gRPC deadlines and cancellation** (https://grpc.io/blog/deadlines/, https://grpc.io/docs/guides/cancellation/).
   - `DEADLINE_EXCEEDED` does not tell the client whether the server ran the call; a call can succeed on the
     server and fail on the client.
   - Deadlines are propagated so that the server can stop work the client has given up on.
   - Two consequences here: the claim frame carries the bot's deadline, and the engine refuses to START or
     COMMIT a claim past it. The cancel still covers the rest.
7. **Raft client sessions** (Ongaro's dissertation ch. 6.3, as taught in Stanford CS190,
   https://web.stanford.edu/~ouster/cs190-winter24/lectures/raft; MIT 6.824 notes,
   https://pdos.csail.mit.edu/6.824/notes/l-spinnaker.txt).
   - Exactly-once comes from the server tracking the latest serial number per client and answering
     duplicates from the record.
   - Our fence is that per-job record. `take_up_existing` is the "answer from the record" of a repeated
     claim. It needs no change.
8. **Kubernetes node leases and StatefulSet at-most-once**
   (https://kubernetes.io/docs/concepts/architecture/leases/;
   https://github.com/kubernetes/design-proposals-archive/blob/main/storage/pod-safety.md).
   - An unreachable node's pods cannot be replaced while at-most-once is required, until the node is
     fenced.
   - Here the requirement is weaker. A duplicate attempt costs card time but cannot corrupt anything,
     because delivery is exact per attempt. Re-dispatch at once and fence afterwards is therefore right.
     Waiting, as StatefulSets do, would break `no-waiting-after-acceptance`.
9. **Celery `acks_late` / `task_reject_on_worker_lost`, SQS visibility timeout, Sidekiq reliable fetch**
   (https://docs.celeryq.dev/en/main/userguide/tasks.html;
   https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/sqs-visibility-timeout.html;
   https://github.com/sidekiq/sidekiq/wiki/Reliability).
   - All three resolve a lost acknowledgement by redelivery: at-least-once, with idempotent work.
   - Sidekiq keeps an in-progress list per worker and recovers it on restart. Our burrow's ownership list is
     that list.
   - SQS refuses the late delete of an old receipt handle, the same per-attempt token idea as Temporal.
10. **The two-generals impossibility** (any distributed-systems text; e.g. Kleppmann, *Designing
    Data-Intensive Applications*, ch. 8). No finite exchange can make both sides certain of the outcome of
    the last message. A protocol must therefore be safe under an unknown outcome and converge through later
    reconciliation. That is why this design never depends on the claim reply arriving, or on the cancel's
    acknowledgement arriving.

**Where the web and our requirements differ.** Nomad and Kubernetes can wait or keep both copies. Our owner
rules forbid waiting after acceptance and value the least wasted work, so the design picks immediate
re-dispatch, plus adoption where there is no replacement.

#### The duplication search (both repositories)

| Found (file:line) | What it does | What this design does with it |
|---|---|---|
| Engine `http_server.cpp:2653-2673`, `:2704-2717`, `:3346-3374` | the same superseded check and the same hand-built `claim_error` three times | One helper `refuse_superseded_locked(session, req_id, job_id, epoch, Where)`, called three times. `Where` is an enum used for the log line (`precheck`, `take_up`, `commit`). |
| Engine `:250-257` `cancellation_epoch` and `:5854-5872` (the claim's own epoch parse) | two parsers of one wire shape `{gen,seq}` | One `parse_wire_epoch(const json&) -> std::optional<Epoch>`, used by cancel, claim and REST DELETE (`:7410`). |
| Engine `:310-322` `g_durable_terminal_jobs` beside `g_claim_fence` | a second record of the same accepted claim | Folded into the fence record (`AcceptedClaim::durable`). The set and `note_claim_durability` are deleted, and `take_claim_durability` reads the record. |
| Engine `:6279-6307` (welcome `in_flight`) and `:385-392` (`append_ownership_snapshot`) | two builders of "what this burrow has" | One `ownership_json(const Namespace&)` builds the `attempts` list. During the rollout it also writes the two old lists, from the same walk. |
| Engine `:225-248` `cancel_job_attempt`, called by WS cancel `:5468` and REST DELETE `:7410` | already one function, but it answers in free text | Kept as the ONE cancel, returning `CancelOutcome`. Both callers map the enum to the wire (WS `outcome`; REST 200 or 409). |
| Bot `FoxBurrowWorker.cs:4606-4674` (reconcile, bot → burrow) and the missing reverse | two directions of one question | One `ReconcileAttempts(...)` decides both directions from the epoch list. The id-only orphan loop is deleted once every burrow speaks the feature (rollout step). |
| Bot epoch readers: job_event `:5152-5158` (`attempt_epoch{gen,seq}`), terminal outbox `:4739-4741` and REST result `:5434-5444` (`epoch_gen`/`epoch_seq`) | three parsers of two spellings of one value | One `BurrowWords.TryReadAttempt(JsonElement, out Epoch)` that reads either spelling. 6.9's parse-once helper becomes this one (6.9 is WRITTEN, not built: it is folded in before its build). |
| Bot `HoldFor` / dispatch "found again" (`FoxQueue.cs:674`, `FoxQueue.Dispatch.cs:705-751`) | re-claims a job on the burrow that still has it | Reused for adoption: no new adoption path. |
| Bot `ClaimPublication` (`:6478`) | marks (job, epoch) claims in flight on this worker | Reused as "a claim is in flight", through a static `FoxBurrowWorker.ClaimInFlight(jobId)` over all workers. No new set. |
| Bot cancel senders (`:1087`, `:1161`, `:2264`, `:7096`) | all already use `CancelOverWs` | Unchanged. `OnAck` gains the cancel branch they all share. |
| Bot `MarkBurrowDown` callers (`:5540` REST streak, `:7003` claim, GPU fault `:2350`) | burrow-down triggers | Only `:7003` changes: it becomes the stall escalation (below). |
| Bot claim waits (`claimWaitSeconds`) | one value per kind | Reused for the stall escalation window, so no second constant. |
| Engine stale comments: `:161` ("reconstructed from the bot's HELLO watermark": no such watermark exists), `:2519-2522` ("will key the fence as that unit lands", "Slice scope"); bot `:6528-6534`, `:6666-6672` (training: "cuts the connection, so a burrow that accepts late is not left training", which is false: a claim being handled finishes after the cut), `:2313-2317` (lists the claim timeout) | wrong documentation | Rewritten to describe the new protocol. |

The search covered:
- every `attempt_epoch`, `epoch_gen`, `cancel`, `claim_ok`, `claim_error`, `active_jobs`, `in_flight`,
  `kept_results`, `MarkBurrowDown`, `FailPendingClaims`, `HoldFor` and `ClaimPublication` site in both
  repositories;
- `src/*.cpp` for `job_delivery_mutex`, `g_claim_fence` and `WorkQueue::submit` callers.

Nothing else re-implements the fence, the cancel or the ownership list.

#### Alternatives considered and why each lost

1. **Leave it as it is (the owner's fallback).**
   - It loses because the cancel is provably safe (proof below).
   - Today's response, `MarkBurrowDown` on a slow claim, wastes far more than one claim: it re-queues EVERY
     picture running on the burrow and leaves each of them running there untracked.
2. **Cancel by job id.** It can kill a re-dispatch on the same burrow (the bot's own comment, round-2 #8).
   Rejected, as the owner ruled.
3. **Wait for the claim reply, or for the cancel's ack, before re-queueing.**
   - The bot never received an acceptance, so the job would wait an unbounded time (as long as the burrow's
     frame takes) while other burrows could run it.
   - It breaks `no-waiting-after-acceptance` in spirit.
   - The two-generals result means the wait would sometimes be forever.
4. **Keep `MarkBurrowDown` at the timeout and add only the reverse reconcile.** It still throws away the
   burrow's whole running set over one slow frame, and the reconcile then has to clean up the mess.
5. **Adopt the late `claim_ok` instead of cancelling it.**
   - The cancel is processed right behind the claim (same session), within milliseconds of the accept, so
     the work it discards is about zero.
   - Adopting would mean holding the job for that burrow until the reply. That is the wait of alternative 3.
6. **Persist unsettled attempts in the bot's database.**
   - Not needed. The burrow's attempt list is the durable truth across a bot restart (rule: memory-only state
     is wrong only when it must survive a restart).
   - The bot's in-memory set only speeds up settling within one bot process.
7. **Engine-side lease** (an attempt the bot does not renew is cancelled by the burrow itself).
   - The burrow would need a renewal stream per job, and would cancel good work whenever the bot is busy,
     restarting or partitioned.
   - Borg and Nomad deliberately keep running without the master. Rejected.
8. **Keep claims on the serial strand** and only add the fence.
   - Safe, but head-of-line blocking remains. One slow frame or slow claim (a training claim reads its whole
     picture list) delays every later claim to that burrow past the 8 s wait.
   - The tombstone makes reordering harmless, so taking claims off the strand costs no safety.

#### The design

##### 0. The proof that a cancel naming attempt E can never touch another attempt (the owner's condition)

Claim: `cancel_job_attempt(J, E)` changes only the job object whose ACCEPTED attempt is E. It never changes
an attempt F ≠ E of J, on this burrow or any other.

1. **Other burrows.** A cancel is sent on one burrow's socket or REST address. Another burrow's process is
   never reached. The good copy elsewhere is untouched by construction.
2. **This burrow, the live attempt is F ≠ E.**
   - `cancel_job_attempt` holds `job_delivery_mutex(J)` for its whole body, and reads the active fence under
     `g_claim_fence_mu`.
   - The active fence changes only in two places: the accept commit (`:3410-3415`) and `take_up_existing`
     (`:2735-2740`). Both run with `job_delivery_mutex(J)` held (`:3329` / `:3337`, `:2693` / `:2701`).
   - The fence is retired only by the terminal callbacks, also under that mutex (`:8856-8947`).
   - So while the cancel runs, the fence cannot move. If it equals F, the comparison with E fails and nothing
     is done.
3. **The fence equals E.** The cancel then calls `WorkQueue::get_job(J)` and `WorkQueue::cancel(*job)`.
   - `cancel` changes `jobs_[J]` only if it is the same object (`work_queue.cpp:197`). Nothing else changes.
   - The job object behind fence E can only be E's:
     - every path that installs a bot job id into `jobs_` (claim accept `:3401`, REST submit `:6973`) runs
       under `job_delivery_mutex(J)`;
     - `take_up_existing` adopts the existing object and sets the fence to the new epoch, under the same
       mutex.
   - So, under the mutex, "fence == E" and "`jobs_[J]` is the object E accepted or adopted" are one fact.
4. **Bot epochs never repeat.**
   - `Gen` is the boot time and `Seq` a strictly increasing counter, so an abandoned attempt E is older than
     every later attempt of that job.
   - The bot cancels E only once E is abandoned (no `claim_ok` was processed for it), or once it is strictly
     older than the job's current attempt (rule R2 below). So a cancel never names a current attempt.
   - The one way epochs could repeat across restarts is a host clock that steps backwards past the previous
     boot's `Gen`. That case is closed in §6, which keeps `Gen` from going backwards.
5. **The new fence floor (§1).** It only REFUSES future claims at or below E. It never cancels anything that
   exists. A current attempt is newer than E, so it is never refused by it.

What remains of the owner's condition is test T1, which shows this on glucose (`Tests`).

##### 1. Engine: the fence, typed cancel outcomes, the deadline

**Data** (`src/http_server.cpp`, replacing `g_claim_fence`, `g_retired_claim_fence`, `g_durable_terminal_jobs`):
```cpp
struct AcceptedClaim {            // the live attempt of a job here
    foxburrow::Epoch epoch;
    foxburrow::Namespace ns;      // the claiming session's namespace (DESIGN 3.4, E6)
    bool durable = false;         // the claiming session declared result_rest_v1 (was g_durable_terminal_jobs)
};
struct ClaimFloor {               // what this burrow refuses for a job with no live attempt, or beside one
    foxburrow::Epoch through;     // every claim at or below this epoch is refused as superseded
    bool accepted = false;        // true: `through` is the epoch of an attempt that was accepted here (retired
                                  // at its terminal); false: a cancel fenced it before any claim was seen
    foxburrow::Namespace ns;  bool durable = false;   // of the accepted attempt (kept results are listed by owner)
    std::uint64_t serial = 0;     // eviction order
};
std::unordered_map<std::string, AcceptedClaim> g_claim_accepted;
std::unordered_map<std::string, ClaimFloor>    g_claim_floor;     // bounded: kClaimFloorCap = 65536, oldest out
```

**Highest epoch.** `highest_claim_epoch_locked(J) = max(accepted.epoch, floor.through)` over the entries
present. It used to be "active, else retired". Taking the max is what lets a floor stand beside a live older
attempt.

**`retire_claim_fence(J)`** moves the accepted record into the floor as
`{through = max(epoch, existing floor), accepted = (epoch >= existing floor), ns, durable}`.

**`kept_results_json` / attempts.** A job counts as a bot's only while it has an accepted record, or a floor
with `accepted == true` and an epoch equal to the kept job's attempt. A floor from a tombstone alone never
lists a job.

**The commit sites** (`:2737`, `:3412`) write `g_claim_accepted[J] = {epoch, session ns, durable}`. They do
NOT erase the floor. `max()` keeps it harmless, and keeping it means a floor raised by a cancel above the new
epoch still refuses claims below it. A floor at or below the new epoch is erased, since it is redundant.

**Typed outcome.**
```cpp
enum class CancelOutcome : std::uint8_t {
    Cancelled,   // the named attempt was the live one here; it is cancelled
    Released,    // the named attempt had finished here and its result was kept; the kept result is released
    Fenced,      // no claim at or above this epoch was seen; claims at or below it are refused from now on
    Superseded,  // a newer attempt of the job is live or was accepted here; nothing is touched
    Ended,       // the named attempt ended here (done and collected, failed or cancelled); nothing is touched
};
std::string_view to_wire(CancelOutcome);   // "cancelled","released","fenced","superseded","ended"
```

**`CancelOutcome cancel_job_attempt(J, std::optional<Epoch> epoch, bool keep_training_state)`.** With
`job_delivery_mutex(J)` and then `g_claim_fence_mu` held (`scope=current`, i.e. no epoch, keeps today's
operator meaning: it cancels the live attempt or answers `Ended`):
1. An accepted record exists with `epoch == E`. The job is fetched and `WorkQueue::cancel(*job)` called:
   - true → `Cancelled`, and the training files are released unless `keep_training_state`, as today;
   - false (it reached a terminal between) → `Ended`.
2. An accepted record exists with epoch > E, or the floor is above E → `Superseded`.
3. The floor has `through == E`:
   - `accepted == true`, the job is Done and its result is kept: `WorkQueue::release_result(J, current
     revision)` (the same call `result_ack` makes, `:5714`) and `release_training_files` → `Released`.
     Otherwise → `Ended`.
   - `accepted == false` → `Fenced` again (idempotent).
4. Otherwise E is above everything this burrow has seen for J (including when there is no record at all, or
   an accepted record OLDER than E is live: an orphan F < E). The floor is set to
   `{through = E, accepted = false}` → `Fenced`. The live older attempt F, if any, is NOT touched. It has its
   own cancel (§3).

The ack (`:5482-5497`) adds `"outcome": "<wire>"`, keeps `ok` (true for cancelled, released and fenced) and
`reason` (the outcome's human text), and logs one INFO line:
`[cancel] job=<id> attempt=<g.s> outcome=<o>`. All of them are info; the WARNING for normal outcomes is
removed.

REST DELETE (`:7410`) maps the outcome:
- Cancelled, Released, Fenced → 200 `{"outcome":...}`;
- Superseded, Ended → 409 `cancel_too_late` with the outcome. The bot's REST fallback already logs 409 as
  definite.

**Why the floor needs no persistence.** It fences claim frames still being handled or not yet handled. Those
cannot outlive the burrow process, so losing the floor at a restart loses nothing it protects. The cap of
65,536 is the existing retired-fence bound. A frame is handled within its session's life (seconds), so
eviction after 65,536 newer terminals never meets a live frame.

**The deadline (gRPC-style propagation).**
- The bot adds `"reply_within_ms": <claimWaitSeconds*1000>` to the claim frame. It is additive; an old
  burrow ignores it, because `unread_params_refusal` reads only `params`.
- `InFrame` gains `std::chrono::steady_clock::time_point arrived`, stamped in `on_read` (`:853`). For a claim
  with a binary part it is the binary frame's arrival, since the bot starts its wait after both sends. It is
  passed into `ws_handle_claim` as `deadline = arrived + reply_within_ms` (none if the field is absent).
- `ws_handle_claim` tests `now >= deadline`:
  - at entry, before any work;
  - inside the commit section, after the fence re-check and before `WorkQueue::submit`;
  - and in `take_up_existing`, before the fence move.

  A claim past its deadline is answered `claim_error code=expired`, with nothing submitted, no fence moved
  and nothing held, and logs WARNING
  `[claim] expired job=<id> attempt=<g.s> queued_ms=<q> handled_ms=<h> deadline_ms=<d>`.
- This only narrows the window. The bot's cancel (§2) remains the guarantee, because the bot's timer and the
  engine's clock are not the same clock (Kleppmann).

**Timing on every claim reply.** `claim_ok` and `claim_error` gain `queued_ms`, from arrival to the start of
handling, and `handled_ms`. A claim whose total exceeds its deadline logs the `expired` line above. A claim
answered in time logs nothing new.

##### 2. Engine: claims leave the session's serial strand

`ws_dispatch_frame` keeps on the strand only the work that order needs:
- parsing;
- the text/binary pairing (`set_pending_submit` / `take_pending_submit`);
- the `train_picture` store.

It then runs `ws_handle_claim` on `ws_handler_pool()`.

```cpp
// WSSession: run one frame's work off the strand; the frame's inbound bytes stay counted until it completes.
void run_detached(std::size_t bytes, std::function<void()> work);
```
`on_read` (`:869-875`) currently releases the inbound budget when `dispatch_frame` returns. For a detached
frame the release (and the `do_read` kick) happens when `work` completes. So the read-pause bound still covers
every claim in progress, and a session cannot flood the pool beyond its inbound byte and frame budget.

`dispatch_frame` returns `Detached{bytes}` or `Done` to say which. The session's `shared_from_this()` is held
by the task, so a closing session's claim finishes as it does today, with its replies discarded by
`push_frame`.

**Why this is safe:**
1. `ws_handle_claim` is already run concurrently by different sessions, and is written for it:
   - the admission lease;
   - the fence re-check at commit;
   - `take_up_existing` asked twice, "two concurrent claims for one job".
2. What reordering can happen on one session:
   - Claims of different jobs: independent.
   - A claim and a later cancel of the same attempt: the cancel either finds the accepted record
     (`Cancelled`) or sets the floor (`Fenced`), and the claim's commit re-check then refuses it.
   - A claim and an earlier frame (hint, cache_map, train_picture): those are handled before the claim's
     frame is dequeued, so they still come first.
3. Replies are matched by `req_id` on the bot.

##### 3. Engine: one ownership list, with epochs and owners

`ownership_json(const foxburrow::Namespace& ns)` builds:
```json
"attempts": [ {"job_id":"35483572","gen":1797000000,"seq":4123,"state":"active","weights_done":true},
              {"job_id":"35483586","gen":1797000000,"seq":4125,"state":"kept"} ]
```
- It covers every job in `active_job_ids()` (Queued, Assigned, Running) with an accepted record whose
  `ns == ns && durable`, and every `kept_result_ids()` entry whose accepted record or accepted floor has
  `ns == ns && durable`.
- A job claimed by another namespace's bot, or by a session without `result_rest_v1` (testsets, tools), is
  never listed to this bot. That is what keeps the prod and test bots out of each other's jobs.
- During the rollout the same walk also writes the old lists: `active_jobs` (ids), `in_flight` (welcome:
  objects with phase, progress, weights_done) and `kept_results`. Their removal is step 12.

Where it is sent:
- **welcome** (`:6279-6307`), rendered for the new session's namespace;
- **status_update** (`:3969-3972`): the snapshot is built once, then sent through DESIGN 3.4's
  `WSManager::broadcast_by_namespace`, which adds each namespace's `attempts` part to the shared body.

The cost is one walk of the live jobs and kept results per namespace per frame: tens of entries.

The welcome's features gain `"claim_attempts_v1"`. It means: `attempts` lists, typed cancel outcomes, the
floor, `reply_within_ms`, and claims off the strand.

**Dependency.** This needs DESIGN 3.4's session namespace (`WSSession::ns`, `X-Foxburrow-Namespace`). Without
it the prod and test bots share the default namespace and would see each other's numeric job ids. So 5.5's
engine step lands in the same build as 3.4 or after it, and the bot enables reconciliation only when the
burrow advertises `claim_attempts_v1`, which only a namespace-aware build does.

##### 4. Bot: what happens at a claim timeout

`SendClaim`'s timeout branch (`:6992-7005`), for a claim whose frame went out (`claimSent`):
1. **Cancel the attempt.** Call `CancelOverWs(jobKey, attemptEpoch, keepTrainingState: q.Type == TRAIN)` on
   the SAME socket. It runs on the burrow's strand. With claims detached (§2) or not, the claim is then
   either refused (expired, superseded or fenced) or accepted and cancelled at once. Before §2 is deployed,
   FIFO order on the strand gives the same result.
2. **Remember it until answered.**
   `_unsettled[(jobKey, attemptEpoch)] = new Unsettled(Kind: q.Type, Since: now, KeepTrainingState: ...)` on
   the worker, a `ConcurrentDictionary`. Its entries are settled by the cancel's ack (§6). They are re-sent
   on the next session if this one ends first (§5).
3. **Stall the burrow for new claims, not the session.**
   - `ClaimsStalledSince = now`. `PublishLedger()` carries it into `BurrowSnapshot` as
     `bool ClaimsStalled`.
   - The dispatcher's candidate set skips a stalled burrow. That filter sits in ONE place: where the pass
     takes its online burrows from the ledger, beside the `Online` test.
   - Running jobs on the burrow are untouched and keep reporting: results and events are pushed by the event
     bus, not by the strand.
4. **Return the new typed outcome** `ClaimOutcomeKind.Unanswered`.
   - The dispatcher treats it as "try the next candidate in this pass". The burrow is already excluded by
     the stall, so this costs no backoff and no retry budget.
   - The job stays PENDING, exactly as it was. It was never promoted, so nothing re-queues.
5. **Clearing the stall.**
   - ANY reply that comes from this session's handlers clears `ClaimsStalledSince`: a `claim_ok` or
     `claim_error` (late or not), or an `ack of=cancel`. Then the ledger is published and dispatch is woken.
   - If none has arrived after a further `claimWaitSeconds` (one constant, read from the same expression;
     180 s for a training claim), the session is cut: `MarkBurrowDown("frames unanswered for <n> s after
     claim <job> attempt <g.s> timed out")`. That is today's teardown, which puts the burrow in a new session
     with a fresh strand.
   - The check is a `Task.Delay` tied to the session's token (`_wsLinked`). It is cancelled when the stall
     clears or the session ends.
   - So a merely slow frame never cuts a healthy session, and a wedged one is still recovered as today.

**DESIGN 1.2.** The force budget sees this as follows. `NoteAttemptSent` has run for the unanswered attempt,
but nothing adds to `_servedMs`, which grows only on a requeue after a served attempt in `FinishErrorAsync`.
So the unanswered attempt's time counts as waiting, as it should: no burrow served the job. The cancelled
orphan's terminal, if it ever reports, carries its own epoch, and `NoteAttemptWaited` ignores a mismatched
epoch.

**A late reply** (`OnClaimResult`, waiter gone) logs at INFO:
`late claim reply for job <id> attempt <g.s>: <type/code>; its cancel follows it on this session`. It clears
the stall and does nothing else. The cancel already sent settles the attempt. The comment at `:6528-6534` is
replaced by this account.

**Disconnect mid-claim.** `FailPendingClaims` completes each waiter as not won, as today, but each waiter now
records `ClaimSent` (set where `claimSent = true`, `:6977`). For a sent claim it adds
`_unsettled[(job, epoch)]`. The bot cannot know whether the burrow handled it.

**Training claims** follow the same path, with `keep_training_state = true`, so a run that is tried again
keeps what the burrow saved.

The trainer's own requeue (`FoxLoraTraining`) sees the outcome `Unanswered` where it saw `AlreadyClaimed`.
Its handling is the same: the run goes back to its queue. The false comment at `:6666-6672` is rewritten.

##### 5. Bot: a new session settles what the old one left

In the session start, after the welcome has been read and before `Online` is set and the ledger published
(so no new claim can go out first), the bot sends `CancelOverWs(job, epoch, keep)` for every `_unsettled`
entry.

On the new session these cancels may arrive while the OLD session's handler is still running that claim:
- if that claim has committed, the outcome is `Cancelled`;
- if it has not, the outcome is `Fenced`, and the old handler's commit re-check refuses the claim.

Either way the attempt is dead, and no other attempt is touched (§0).

##### 6. Bot: the cancel's answer

`OnAck` gains `of == "cancel"`. The job id and epoch come from the ack through the one
`TryReadAttempt` helper; `outcome` is parsed into `enum BurrowCancelOutcome { Cancelled, Released, Fenced,
Superseded, Ended }`. An unknown word is logged once per word per minute and treated as settled.

The ack then:
- removes `_unsettled[(job, epoch)]`;
- clears the stall (§4.5);
- logs at DEBUG.

An old burrow sends no `outcome`. It is then read as settled, because the old engine's answer is final
either way: a "does not match" means the attempt is not live there now.

Every cancel sender benefits, because the ack is matched by (job, epoch), whoever sent the cancel.

##### 7. Bot: reconciliation by attempt

`ReconcileAttempts(IReadOnlyList<BurrowAttempt> listed)` replaces the id-only orphan loop (`:4606-4674`). It
runs on the receive loop for every welcome and status frame that carries `attempts`. It does no I/O on the
loop: side effects go through `EnqueueJobSideEffect`, and cancels go through `CancelOverWs`, which never
throws. `BurrowAttempt` is `record struct (ulong JobId, Epoch Epoch, bool Kept, bool WeightsDone)`.

`NoteWhatBurrowHas` reads the same list: `_burrowHas` is the set of listed job ids. The old lists are read
only when `attempts` is absent (an old burrow).

For each listed attempt (J, E), with `q = FoxQueue.Cache` lookup (`ResolveJob`):

- **R0 (settling).** A claim for J is in flight on any worker (`ClaimInFlight(J)`), or
  `_unsettled[(J, E)]` exists → skip; that claim or cancel settles it. This also covers the instant between
  `claim_ok` and promotion: `ClaimPublication` lives until `SendClaim` returns.
- **R1 (tracked).** `q.Worker?.ID == ID && q.CurrentAttemptEpoch == E` → tracked; clear the missing-since
  clock.
- **R2 (replaced: cancel).** `q` is live, and its current attempt E' (on any worker) is strictly greater than
  E → `CancelOverWs(J, E, keep: q.Type == TRAIN)`. The good copy is E' and the engine cannot touch it (§0).
- **R3 (needed and not running anywhere: adopt).** `q` is waiting (PENDING or ERROR, in the dispatch list, no
  worker), not `InAssistPhase`, and not held for another burrow:
  - `q.HoldFor(ID, FoxClock.Now + FoxQueue.RestartHeldForBurrow, overWhenUnreachable: true)`;
  - a retry date set by an earlier refusal elsewhere is cleared to now, through the same field the
    `WontFitForever` pattern sets (`FoxQueue.cs:~3780`);
  - `FoxQueue.Wake()`.

  The dispatch pass's existing held branch claims J on this burrow with a fresh epoch. `take_up_existing`
  adopts the running attempt, or re-delivers its kept result. There is no re-run and no capacity check. The
  copy that is furthest along is kept: the least work wasted.

  TRAIN rows are left to `FoxLoraTraining.AdoptRunsAsync`, the trainer's existing adoption, and are not held
  here.
- **R4 (no longer wanted: cancel).** `q` is terminal (FINISHED, CANCELLED, or SENDING for another attempt) →
  cancel E, which either cancels it or releases its kept result.
- **R5 (unknown to this process).** `q` is null. A side effect reads the row by id (one indexed SELECT on
  `queue.id`):
  - a terminal row → cancel E;
  - a live row that is not in the cache → WARNING `job <id> listed by burrow <n> attempt <g.s> is live in the
    database but not loaded here; left as it is` (this cannot happen by construction: every unfinished row is
    loaded at boot);
  - no row → WARNING `... not a job of this bot; left as it is`, once per (job, session).
- **R6 (cannot happen: leave).** `q` is live and E ≥ its current attempt E', but R1 does not apply (a newer
  attempt on the burrow than the bot's own) → WARNING, once per (job, session), and nothing is done. The
  owner's rule: when not certain, do not cancel.

**The other direction** (tracked here, not listed). `q.Worker?.ID == ID`, PROCESSING, not `InAssistPhase`,
and no listed attempt (J, `q.CurrentAttemptEpoch`) → the existing 20 s grace (`BurrowReconcileGraceSeconds`),
then re-queue as orphaned, exactly as `:4644-4672` does today. It now matches by epoch instead of id.

**Each cancel from R2, R4 or R5 is sent at most once per (job, epoch, session)**, through
`_reconcileCancelsSent`, which is cleared at session start. A frame built before an attempt's commit can list
a stale epoch for a moment. The resulting cancel is fenced (`Superseded`) and costs one frame.

##### 8. Locking and ordering, both sides

**Engine.** There is no new lock. The order is `job_delivery_mutex` → `g_claim_fence_mu`, as today, and
`WorkQueue::cancel` / `release_result` take `mu_` inside it, as `take_up_existing`'s `reclaim` already does.
`run_detached` holds no lock across the pool post.

**Bot.**
- `_unsettled`, `_reconcileCancelsSent` and `ClaimsStalledSince` are per worker, concurrent or volatile.
- `ReconcileAttempts` runs only on the receive loop. Holds are written through the existing `Volatile` and
  `Interlocked` writes.
- The session-start cancels are sent under `_wsWriteMu` before `Online = true`.

##### 9. Failure paths

- **The cancel frame cannot be sent** (`CancelOverWs` returns false). The entry stays in `_unsettled` and goes
  out on the next session (§5). If the session is in fact alive, the stall escalation cuts it, and §5 sends
  it then.
- **The burrow restarted.** The orphan died with it; the cancel answers `Fenced`, or `Ended` (no record). It
  is settled.
- **The bot restarted.** `_unsettled` is gone. The first welcome's `attempts` drive R2 to R5. An orphan whose
  job is still PENDING in the database is adopted; one whose job went elsewhere is cancelled.
- **Epoch clock regression on a bot restart.** `Gen` is the boot time in seconds. A clock stepped back past
  the previous boot would mint epochs below ones the burrows still hold. Today the result is a run of
  `superseded` refusals (no harm, a delay); with R2 it could look like "newer on the burrow" (R6, left).
  `NextOfferEpoch` is changed to `Gen = max(boot seconds, last Gen + 1)`, where the last Gen is the highest
  `gen` seen in any welcome's `attempts` before the first offer. That costs nothing, and it makes epochs
  monotonic even across a clock step.

##### 10. Wire and rollout compatibility

| Bot \ burrow | burrow without `claim_attempts_v1` | burrow with it |
|---|---|---|
| bot without 5.5 | today | The new fields are ignored and `outcome` is ignored. Claims run off the strand: an old bot cancels only after a win, so nothing reorders against it. No `reply_within_ms`, so no expiry check. Behaves as today. |
| bot with 5.5 | The timeout sends the cancel. A claim already committed is cancelled; a claim the old engine has not handled yet is refused by its FIFO strand order (the cancel is handled after it, cancelling it if accepted). The stall and escalation work (old burrows ack every cancel). No `attempts`, so reconciliation falls back to today's id-only orphan loop. | the full protocol |

**Removal trigger** (REQUIREMENTS 26). Once every burrow in the fleet and both bots run the feature, the old
lists (`active_jobs`, `in_flight`, `kept_results`) and the bot's id-only fallback are deleted. That is step
12, run at the fleet rollout that completes it, on the owner's rollout order.

#### Step-by-step implementation plan

One engine batch and one bot batch, after DESIGN 3.4's namespace step. Each step's duplication item is
included.

1. Engine: `parse_wire_epoch` replaces `cancellation_epoch` and the claim's own parse (`:250-257`,
   `:5854-5872`, REST `:7410`).
2. Engine:
   - add `AcceptedClaim` and `ClaimFloor`;
   - rewrite `highest_claim_epoch_locked` and `retire_claim_fence`, and the commit sites `:2735-2740` and
     `:3410-3415`;
   - delete `g_durable_terminal_jobs`, `note_claim_durability` and `g_retired_claim_*`;
   - `take_claim_durability` reads the record;
   - `kept_results_json` keeps the accepted-only rule.
3. Engine: `refuse_superseded_locked(...)` replaces the three hand-built refusals.
4. Engine: `CancelOutcome` and the new `cancel_job_attempt` body (§1); the WS ack's `outcome`, info logging,
   REST mapping.
5. Engine: `InFrame::arrived`, `PendingSubmit::arrived`, `reply_within_ms` read in the claim frame handler
   (not in params), the three expiry checks, `queued_ms`/`handled_ms` on replies, the `[claim] expired` line.
6. Engine: `WSSession::run_detached`, the `dispatch_frame` result, claims detached at both call sites
   (`:5322`, `:5900`).
7. Engine: `ownership_json(ns)`, used by the welcome and by status through `broadcast_by_namespace`. The
   feature word `claim_attempts_v1`. The stale comments (`:161`, `:2519-2522`) rewritten.
8. Bot:
   - `BurrowWords.TryReadAttempt` replaces the three epoch parsers (job_event, terminal outbox, REST result),
     folding in 6.9's helper;
   - `ClaimOutcomeKind.Unanswered` and its dispatcher handling (try the next candidate);
   - `BurrowSnapshot.ClaimsStalled` and the one candidate filter.
9. Bot `SendClaim` timeout branch (§4), the `ClaimSent` flag, `FailPendingClaims` → `_unsettled`, the stall
   escalation task, the late-reply log, `reply_within_ms` in the envelope, and the rewritten comments
   (`:6528-6534`, `:6666-6672`, `:2313-2317`).
10. Bot: session-start cancels (§5), `OnAck` cancel branch (§6), `NextOfferEpoch` monotonic `Gen` (§9).
11. Bot: `ReconcileAttempts` (§7). `NoteWhatBurrowHas` reads `attempts`. The id-only orphan loop is kept
    only as the fallback for a burrow without the feature.
12. (At the completing fleet rollout, on the owner's order.) Delete `active_jobs`, `in_flight` and
    `kept_results` from both frames, and the bot's fallback readers.
13. Audits:
    - one adversarial audit of the engine batch: lock order, the §0 proof re-checked against the code as
      built, the detached-frame budget;
    - one of the bot batch: R0 to R6, no I/O on the receive loop, no `!`.

    Every finding is fixed, then the one build (engine on glucose, then the test bot).

#### Tests (targeted; glucose and the test bot only; in this order after the one build)

The engine tests use a small WebSocket workload driver: the existing python testset client's connection code,
sending real claims of a real SDXL model at 832x1216 (seconds per job). It is a client, not a simulated
engine (REQUIREMENTS 29). Each test proves one point.

- **T1. A cancel naming an older attempt never touches the current one** (the owner's condition).
  1. Session A claims J at E1 → `claim_ok`.
  2. Session B (same namespace, `result_rest_v1`) claims J at E2 > E1 → `claim_ok` and the log line
     `[reclaim] job J claimed again while it runs here`.
  3. A sends `cancel J E1`.

  Pass: ack `outcome=superseded`; J keeps running and B receives `result_ready` with epoch E2.

  Also, in the same run: cancel J at E2 from A → `outcome=cancelled`, and J ends cancelled. That shows the
  same session's cancel reaches only the named attempt.
- **T2. Fence before claim.** `cancel J3 E5` for a job never claimed → `fenced`. Then claim J3 at E5 →
  `claim_error superseded`. Then claim J3 at E6 → `claim_ok`, and it runs.
- **T3. Claim and cancel back to back on one session** (detached claims). Twenty jobs, each claim followed at
  once by its cancel.

  Pass: every pair ends as `claim_error superseded` + `fenced`, or `claim_ok` + `cancelled`. No job reaches
  Running for more than one step boundary, and `/api/v1/jobs` lists none of them live afterwards.
- **T4. Kept result released.** Run J4 at E7 to Done without collecting it. `cancel J4 E7` → `released`.
  Then claim J4 at E8 → runs afresh (no `[reclaim] ... re-delivering`).
- **T5. Deadline.** Claim with `reply_within_ms = 1` while the driver holds the session busy with a 40 MB
  `train_picture` frame sent just before.

  Pass: `claim_error expired`, the `[claim] expired` line with `queued_ms` greater than 1, no job submitted.
  (This uses real frames, not fault injection.)
- **T6. Bot: lost acknowledgement → cancel, no burrow down.** On the test bot, under `FOX_DEBUG`, prompt
  marker `INJ_LOSTACK`. This follows the existing injection convention (`FoxBurrowWorker.cs:6629-6653`): the
  waiter is removed before the reply is read, so the timeout path runs against the real glucose.

  Pass, through Arden:
  - glucose logs `[cancel] job=<id> ... outcome=cancelled` or `fenced`;
  - the test bot logs the late reply and no `MARK BURROW DOWN`;
  - the job runs exactly once to completion on a burrow and the picture arrives;
  - glucose's other running jobs keep running.
- **T7. Bot: adopt.** `INJ_LOSTACK_KEEP`, which also skips the timeout cancel, and glucose the only eligible
  burrow (the job names a glucose-only model).

  Pass: the next status frame triggers R3: the test bot logs `found again on burrow ... taken up there`, and
  glucose logs `[reclaim] ... kept as it is`. One run, the picture delivered.
- **T8. Bot: cancel a replaced orphan.** The same as T7, but the job is eligible on two burrows (glucose and
  the test bot's second burrow, if online; otherwise a second glucose session is not possible, and T1 already
  covers the engine side).

  Pass: R2 cancel logged, `outcome=cancelled` on the orphan's burrow, the other copy delivered.
- **T9. Isolation.** While the prod bot is connected to glucose, the test bot's welcome `attempts` holds none
  of the prod bot's ids (35xxxxxx). Checked from the test bot's debug line, which logs the count and the
  first ids.
- **T10. Bot restart mid-claim.** Restart the test bot during T7's injected state (the attempt accepted, the
  job PENDING).

  Pass: after the restart, the welcome drives R3 adoption and the picture is delivered once.

At the end, the canonical testset runs once (Tier 4.2 milestone). In that run, `[cancel]` lines must all be
INFO, and no `claim` reply may carry `handled_ms` above 1,000. A value above that is a finding to fix (slow
claims are bugs), with the phase found from the reply's timings.

#### Risks

- **A burrow stalled for claims never recovers while its session stays healthy.** This is bounded: the
  escalation cuts the session after one further wait window. The `MARK BURROW DOWN — frames unanswered`
  line makes it visible.
- **Detached claims exhaust the handler pool.** Each session is bounded by its inbound byte and frame budget,
  now held until each claim completes. The pool is shared, as today. A claim that blocks (the admission
  lease during a live policy reload) blocks one pool thread, not the session.
- **Reconcile cancels a job the bot wants.**
  - R2 cancels only attempts strictly older than the bot's current attempt.
  - R4 and R5 cancel only for terminal jobs.
  - R6 leaves anything uncertain.
  - The engine re-checks under its mutex (§0).

  The worst case is a cancel that comes back `superseded`.
- **Prod and test bots on one burrow see each other's jobs.** They cannot: `attempts` is filtered by
  namespace and `durable`. This is why the feature is advertised only by a namespace-aware build. T9 checks
  it.
- **Floor eviction fences too little.** It would need 65,536 terminals while one claim frame is still being
  handled. Not reachable; the same bound already protects the retired fence today.
- **Old burrows during the rollout.** The matrix above: no regression. The cancel at the timeout is already
  an improvement on old burrows, thanks to FIFO order.
- **Job id collisions across namespaces** (two databases issuing the same id). They already share
  `g_claim_fence` today. This design does not make that worse: the fence is per id and the list is per
  namespace. Test and prod ids are far apart (990M vs 35M). It is noted in case a database is ever re-seeded.
- **The adopted hold delays a job whose burrow then refuses the re-claim.** It is one try, then normal
  placement, as for restart holds today. The hold limit is `RestartHeldForBurrow` (60 s) with
  `overWhenUnreachable`.

#### Owner decisions

None. Every choice above is technical, and follows the owner's 12-18 ruling: safest, least work wasted, and
cancel only where proven. Behaviour the owner will notice:
- A claim that is not answered in time no longer takes the whole burrow down. The burrow only stops getting
  new claims until it answers, and its running jobs keep running. The session is cut, as before, only if the
  burrow then answers nothing for another wait window.
- A burrow that is still running a job the bot had given up on is either asked to deliver it (when no other
  burrow has the job), or told to stop it (when another burrow does).

## DESIGN 5.6: NuGet and the .NET runtime (advisories, .NET 10, ImageSharp licence, unused references)

### Design: NuGet packages and the .NET runtime (action plan item 5.6), 2026-12-18

This design includes searching every bit of code for duplication and correcting it.

#### Summary

The bot (`~/dev/bot`, makefoxsrv, `net9.0`) has nine NuGet advisories open on direct packages: ImageSharp 3.1.12
(4 high, 2 moderate), System.Text.Json 10.0.0 (2 high) and MySqlConnector 2.5.0 (1 moderate). It also has two on a
transitive package, System.Security.Cryptography.Pkcs 8.0.1 (1 high, 1 moderate). The larger exposure is one no
package scan shows. **.NET 9 went out of support on 2026-11-10.** Glucose runs runtime 9.0.18, which has at least
10 published runtime/ASP.NET Core advisories against it (Aug-Nov 2026). The December 2026 Kestrel and runtime fixes
(10.0.16) will never be made for 9. The best version of "update where safe" is therefore:
(1) security-patch releases inside each current major, now, on net9.0;
(2) move makefoxsrv to **net10.0 (LTS, supported to 2028-11-14)**, with the small, named fixes this needs: one renamed
local, an explicit SIGTERM handler, and direct references the framework now supplies taken out;
(3) the remaining safe majors (MySqlConnector 3, Stripe.net 53, Tiktoken 3, AsyncKeyedLock 8);
(4) remove the eight package references nothing uses.
Two packages are held for licence reasons, not for code: PDFsharp 6.5 (AGPL) and ImageSharp 4 (needs the Drawing 3
rewrite). ImageSharp 3.2.1 needs a free Six Labors community key, which only the owner can apply for (Owner decisions).

#### What the code does today (read 2026-12-18)

Projects in the bot repo (every `*.csproj`):

| Project | TFM | PackageReferences |
|---|---|---|
| `src/makefoxsrv/makefoxsrv.csproj` | net9.0, `FrameworkReference Microsoft.AspNetCore.App` | 30 (table below) |
| `src/wtelegramclient-multipath/src/WTelegramClient.csproj` (fork) | net8.0 | none |
| `src/wtelegramclient-multipath/generator/MTProtoGenerator.csproj` (fork) | netstandard2.0 | CodeAnalysis.Analyzers 3.3.4, CodeAnalysis.CSharp 4.4.0, System.Collections.Immutable 6.0.0 |
| `src/admingui/admingui.csproj` (owner's Windows GUI) | net8.0-windows | Websocket.Client 5.1.2 |
| `tools/prompt-rules-check/PromptRulesCheck.csproj` | net9.0 | none |
| `tools/lora-enrichment-check/DeadlineCheck.csproj` | net9.0 | none |

- `makefoxsrv.csproj:12-13`: `TreatWarningsAsErrors` with `WarningsNotAsErrors NU1902;NU1903`. Its comment records the
  owner's 2026-10-09 decision to stay on ImageSharp 3.1.12 because "its only fixed release (4.1.2 and later) checks
  for a Six Labors licence at build time". That fact is now out of date: 3.2.0 (2026-10-09) also fixes all six
  advisories, and it enforces the licence too (see Research).
- Test-bot build: `cd ~/dev/bot/src/makefoxsrv && dotnet build -c Release -r linux-x64 --no-self-contained`. The test
  bot runs `src/makefoxsrv/bin/Release/net9.0/linux-x64/makefoxsrv` (memory test-bot-restart-on-every-change). The
  csproj also has `PublishSingleFile` + `SelfContained` with `PublishDir ../../bin`. `~/dev/bot/bin/makefoxsrv` is a
  May 2026 single-file publish that bundles runtime 9.0.15.
- Prod bot: carbohydrate, `~/bot`. The owner pulls, builds and restarts it (prod-bot-never-touch). Its SDK/runtime
  and whether it runs `dotnet build` or the single-file publish cannot be read from here: my brief forbids ssh. Step
  0 of the plan reads them.
- Glucose (`dotnet --list-sdks/--list-runtimes`, `rpm -qa`): SDK 9.0.119 and 10.0.110; runtimes NETCore/AspNetCore
  9.0.18 and 10.0.10 (Fedora 44 RPMs). No `global.json`, so SDK 10.0.110 builds today, with the net9.0 targeting
  pack. `dnf list --available`: Fedora `updates` offers dotnet-runtime-9.0 9.0.23 (the last 9 release),
  dotnet-runtime-10.0 10.0.15 and dotnet-sdk-10.0 10.0.115. Bodhi shows Fedora ships each monthly patch about 1 week
  after Microsoft and marks it stable about 9 days later. 10.0.16 (Microsoft, 2026-12-08) is not yet submitted for
  F44.

##### Every package: current, latest, advisory, verdict

Source: `dotnet list ... package --no-restore --outdated / --highest-minor / --highest-patch / --vulnerable
--include-transitive / --deprecated` (run 2026-12-18, saved in the scratchpad `nuget/`), the nuget.org registration
API (dependency groups per TFM), and `gh api /advisories/<id>` for every advisory.

| Package | Now | Latest (same major) | Latest | Advisory on current | Used at | Verdict |
|---|---|---|---|---|---|---|
| SixLabors.ImageSharp | 3.1.12 | 3.2.1 | 4.1.4 | 6, see below; all fixed in 3.2.0 | 19 files; untrusted decode at `FoxImage.cs:1091-1096` (NormalizeIngestImage: every non-PNG/JPEG upload, TIFF included, is decoded), `FoxImage.cs:359,370,402,500,1020,1417,1668,1682`, `FoxSendQueue.cs:922`, `FoxBurrowWorker.cs:1940-1951,6145,6184`, `FoxLoraUploads.cs:856-860`, `FoxLoraTraining.cs:1242`, `CivitAI/FoxCivitai.cs:1744`, `web/FoxWebLoras.cs:1343`, `web/FoxWebChatMediaModule.cs:319`, `FoxWatermark.cs:130` | **3.2.1 with a community licence key** (batch B). Hold 4.x: Drawing 3 replaced the extension-method drawing API with `DrawingCanvas` (a rewrite of `FoxWatermark.cs`, `FoxStickerify.cs`, `FoxGenerate.cs` drawing) |
| SixLabors.ImageSharp.Drawing | 2.1.7 | 2.2.0 | 3.1.3 | none | `FoxWatermark.cs:6,113`, `FoxStickerify.cs:8,378-382,495`, `FoxGenerate.cs:21` | 2.2.0 with ImageSharp (it requires ImageSharp >= 3.2.0, Fonts 2.2.0) |
| SixLabors.Fonts | 2.1.3 | 2.2.0 | 3.2.1 | none | only `using SixLabors.Fonts.Tables.AdvancedTypographic;` `FoxContentFilter.cs:21`, no type from it found | delete the using and the direct reference (Drawing 2.2.0 brings Fonts 2.2.0). If the compile shows the using was needed, keep a direct 2.2.0 |
| System.Text.Json | 10.0.0 | 10.0.16 | 11.0.1 | GHSA-jhxf-6qff-p2jg (CVE-2026-128145, high, JSON/CBOR validation CPU DoS), GHSA-mr7c-36pq-2g89 (CVE-2026-136570, high, unbounded property-name cache memory DoS); both fixed 10.0.16 | 61 files | 10.0.16 now (batch A). On net10.0 the reference is removed (framework supplies it; NU1510) |
| MySqlConnector | 2.5.0 | 2.6.2 | 3.0.0 | GHSA-473q-m89c-ghf8 (moderate; password to a MITM only with `SslMode=VerifyCA/VerifyFull` and no `SslCa`), fixed 2.6.1 | 97 files; connection string `FoxMain.cs:246-258` sets no SslMode (default Preferred), so **not exposed** | 2.6.2 now (batch A); 3.0.0 in batch D |
| Microsoft.Extensions.Caching.Memory | 10.0.0 | 10.0.16 | 11.0.1 | none | `OpenAI/FoxEmbedding.cs:1,23` | 10.0.16 (A); removed on net10 (in Microsoft.AspNetCore.App) |
| Microsoft.Extensions.DependencyInjection | 10.0.0 | 10.0.16 | 11.0.1 | none | `FoxMain.cs:16`, `web/FoxWeb.cs:19` | same |
| Microsoft.Extensions.Configuration | 10.0.0 | 10.0.16 | 11.0.1 | none | none (the only `ConfigurationBuilder` is Config.Net's, `FoxMain.cs:242`) | **remove** (C) |
| Microsoft.Extensions.Configuration.Binder | 10.0.0 | 10.0.16 | 11.0.1 | none | none | **remove** (C) |
| Microsoft.Extensions.Diagnostics | 10.0.0 | 10.0.16 | 11.0.1 | none | none | **remove** (C) |
| Microsoft.Extensions.Http | 10.0.0 | 10.0.16 | 11.0.1 | none | none (no IHttpClientFactory / AddHttpClient) | **remove** (C) |
| System.Configuration.ConfigurationManager | 10.0.0 | 10.0.16 | 11.0.1 | none | none in our code; lifts Config.Net 5.2.1's (>=8.0.1) and Stripe's dependency | 10.0.16, kept as the lift (not in either shared framework, so no NU1510) |
| System.Diagnostics.PerformanceCounter | 10.0.0 | 10.0.16 | 11.0.1 | none | none (Windows-only API; added 2024-07-20 for /info, use since removed) | **remove** (C) |
| System.Drawing.Common | 10.0.0 | 10.0.16 | 11.0.1 | none | dead `using System.Drawing;` `FoxGenerate.cs:11`, `FoxGroupAdmin.cs:11`, `using System.Drawing.Imaging;` `FoxSendQueue.cs:19`. No System.Drawing type used; it throws PlatformNotSupportedException on Linux since .NET 7 anyway | **remove** package and the 3 usings (C) |
| System.Numerics.Tensors | 10.0.0 | 10.0.16 | 11.0.1 | none | none (commit 342abecc "Uhhh... I don't remember") | **remove** (C) |
| System.Security.Permissions | 10.0.0 | 10.0.16 | 11.0.1 | none | none (CAS stubs) | **remove** (C) |
| System.Windows.Extensions | 10.0.0 | 10.0.16 | 11.0.1 | none | none (Windows-only) | **remove** (C) |
| Newtonsoft.Json.Schema | 4.0.1 | 4.0.2 | 4.0.2 | none | none; and it is **AGPL-3.0** or commercial (LICENSE.md in the nupkg) | **remove** (C) |
| Newtonsoft.Json | 13.0.4 | 13.0.4 | 13.0.4 | none | 25 files | current |
| Castle.Core | 5.2.1 | 5.2.1 | 5.2.1 | none | dead `using Castle.Core.Smtp;` `FoxMain.cs:24`; Config.Net needs it (>=5.1.1) | delete the using; keep 5.2.1 as the lift, with a comment |
| Config.Net | 5.2.1 | 5.2.1 | 5.2.1 (5.3.0-pre only) | none | `FoxMain.cs:13,242` | current |
| AsyncKeyedLock | 7.1.8 | - | 8.1.7 | none listed; 8.1.1 fixes a rare pooling race "under extreme load", 8.1.4 a pooled-releaser comparer bug | 11 lockers, all `new AsyncKeyedLocker<T>()` + `LockAsync(key[, ct])` (`FoxTokens.cs:124`, `FoxLoraUploads.cs:22-23`, `FoxLoraTraining.cs:62,64`, `FoxUser.cs:69,275,1049`, `FoxCache.cs:237`, `FoxQueue.cs:793`, `LLM/FoxLLMUserSettings.cs:304`, `LLM/FoxLLMRound.cs:123`) | 8.1.7 (D). 8.0 dropped only the non-generic constructors and sealed the classes; `AsyncKeyedLocker<TKey>()` is still there (source read) |
| OpenCvSharp4 + official.runtime.linux-x64 | 4.13.0.20260627 | 4.14.0.20261127 | 4.14 (5.x is OpenCV 5, separate line) | none | `FoxVideoTagger.cs:1,150,199,204` (VideoCapture, Cv2.Resize, Cv2.ImEncode) | 4.14.0.20261127 (A), the two together |
| PDFsharp | 6.2.1 | 6.2.4 (last MIT) | 6.5.1 | none on itself; it pulls Pkcs 8.0.1 | `payments/FoxDonationReceiptPdf.cs:8-11,245-354` | **6.2.4** (A). Hold 6.5.x: from 6.5.0 code must call `PdfSharpLicense.SetAgplLicense()` (AGPL) or load a commercial key |
| SmartFormat | 3.6.1 | 3.7.0 | 3.7.0 | none | `FoxLocalization.cs:18,299,315`; dead `using SmartFormat.Core.Extensions;` `FoxCommands.cs:7` | 3.7.0 (A). Only behaviour change: plural category from \|n\| (affects negative counts only) |
| SSH.NET | 2026.0.0 | 2026.0.1 | 2026.0.1 | 2026.0.1 hardens ScpClient (GHSA-h4g8-5qcx-7ccw, not yet in the global DB). We use only SshClient/SftpClient (`FoxLoraServer.cs:117-363`) | 2026.0.1 (A); "Breaking changes: None known" |
| Stripe.net | 47.2.0 | 47.4.0 | 53.3.0 | none | `payments/FoxStripe.cs:44-118`, `payments/FoxDonations.cs:597-612`, `payments/FoxPayments.cs:47,57`, `FoxMain.cs:433`; dead `using Stripe.FinancialConnections/Forwarding` in 6 files | 53.3.0 (D, own sub-batch) |
| Tiktoken | 2.2.0 | - | 3.1.5 | none | `LLM/BurrowLlm.cs:132,436,455`, `LLM/FoxLLMConversation.cs` (ModelToEncoder.For / CountTokens, 30 sites), `LLM/Models.cs:323-324`, `using Tiktoken.Core` `FoxCallbackHandler.cs:8` | 3.1.5 (D). v3 is a performance release; `ModelToEncoder.For`, `Encoder.CountTokens` and the `Tiktoken.Core` namespace are unchanged (README + 3.1.5 nupkg read) |
| PayPalCheckoutSdk | 1.0.4 | 1.0.4 | deprecated ("Legacy", alternative PayPalServerSDK) | none | 7 files (`payments/FoxPayPal.cs`, `FoxDonations.cs:640+`, ...) | **hold**: the replacement SDK has a different API, so moving means rewriting every PayPal call. No advisory |
| Websocket.Client (admingui) | 5.1.2 | 5.5.1 | 5.5.1 | none | `admingui/WebSocketManager.cs:6-34` | 5.5.1 + retarget net10.0-windows (batch F). Built and tested on the owner's Windows machine only |
| Fork generator: CodeAnalysis.* 3.3.4/4.4.0, Immutable 6.0.0 | | | 5.13.0 / 11.0.1 | none | Roslyn generator | **unchanged**: upstream wiz0u master pins exactly these (read via gh). The fork follows upstream (fork-acts-like-upstream, wtelegramclient-fork-upstream-sync) |

Transitive packages with advisories:

| Transitive | Pulled by | Advisory | Lift |
|---|---|---|---|
| System.Security.Cryptography.Pkcs 8.0.1 | PDFsharp 6.2.1/6.2.4 (`>= 8.0.1`) | GHSA-846f-f764-76mx (CVE-2026-84008, high, `SignedCms.CheckSignature` quadratic CPU), GHSA-2fmv-rv2c-59x7 (moderate, Windows-only `EnvelopedCms.Decode`); fixed 8.0.2 / 9.0.21 / 10.0.13 | Not exploitable here: we never parse CMS (the receipt PDF is unsigned). At run time the framework's copy is used: Microsoft.AspNetCore.App ships `System.Security.Cryptography.Pkcs.dll`, read in `/usr/lib64/dotnet/shared/Microsoft.AspNetCore.App/9.0.18/`, and its version beats the package's. But 9.0.18's own copy is in the vulnerable range (fixed 9.0.21), which is another reason for .NET 10. **On net9.0 (batch A):** a direct `System.Security.Cryptography.Pkcs` 10.0.16, a lift with a comment. **On net10.0 (batch C):** NuGet pruning removes the transitive package (SDK 10 prunes packages the shared frameworks supply), and the direct lift is deleted with the other framework-supplied references |

Advisories on ImageSharp 3.1.12 (all `>= 2.x/3.0, < 3.2.0`, patched 3.2.0; 4.x patched 4.1.1/4.1.2):
GHSA-v76p-62qx-wwq2 (CVE-2026-106118, high, tiled fax TIFF **heap out-of-bounds write** on decode),
GHSA-j3p4-wp97-rph4 (high, HistogramEqualization; we never call it), GHSA-j9gm-c75j-xc9q and GHSA-jjfr-hcj7-qf5w
(high, TIFF T4/T6 *encoder*; we never encode TIFF), GHSA-gwg2-r3hj-4w44 (moderate, ICC CLUT allocation ~115 MB from
200 bytes on decode), GHSA-wmxv-xphr-5c9g (moderate, BigTIFF IFD loop pins a thread). Three are reachable from
user uploads today: v76p, gwg2 and wmxv. `FoxImage.NormalizeIngestImage` decodes every non-PNG/JPEG upload with the
default configuration, which includes TIFF. 3.2.1 (2026-11-24) adds four more fixes under advisories still embargoed
(GHSA-728h-j83x-rx28 BMP colour table, GHSA-hh64-22wf-5398, GHSA-29m3-m8cq-vcwf, GHSA-44ch-5xxf-8g8f), so 3.2.1,
not 3.2.0.

#### Owner rulings that bind this item

- Plan line 287 (owner 12-18): "NuGet packages: UPDATE all where safe without major code rewrites; minor fixes for
  new versions are fine. ... for every package, the newest release that clears its advisories within what the code
  can take (a patched release of the current major first; a major step only where its changes are minor for us),
  build with warnings as errors, test on the test bot. Research each package's release notes first."
- warnings-are-errors-explicit-nullability (10-09): every warning is an error; no `NoWarn`, no pragma, no `!`.
  So NU1510 on net10 must be answered by removing the reference, never by suppressing it. The existing
  `WarningsNotAsErrors NU1902;NU1903` is deleted once no advisory remains, so that a new advisory stops the build.
- no-vendoring-libraries: no library source copied in. Licence workarounds by forking ImageSharp 3.1.x are out.
- fork-acts-like-upstream / wtelegramclient-fork-upstream-sync: the fork's own dependencies change only when
  upstream's do. Upstream's generator pins are identical to ours, so the fork is unchanged.
- prod-bot-never-touch / prod-pulls-latest-master / restart-go-must-be-unmissable: the owner deploys master. Any
  change that needs a new SDK/runtime on carbohydrate must be on master only after the owner has installed it.
- 10-09 decision recorded in `makefoxsrv.csproj:9-11` (stay on 3.1.12 pending the licence). The 12-18 ruling
  supersedes it in direction ("update where safe"), but the licence key itself is the owner's to obtain.
- test-bot-restart-on-every-change: the exact test-bot build command; restart without asking.
- remove-unused-functions / the brief's "unused code is removed": unused package references and dead usings go.

#### Research (sources)

- .NET support policy, https://dotnet.microsoft.com/en-us/platform/support/policy/dotnet-core : .NET 9 and 8 end of
  support 2026-11-10 (last 9.0.23); .NET 10 LTS and .NET 11 STS both supported to 2028-11-14; latest 10.0.16 and
  11.0.1 (2026-12-08).
- GitHub Advisory DB (`gh api /advisories?ecosystem=nuget&affects=...`): runtime advisories against 9.0.18 fixed in
  9.0.19-9.0.23 (GHSA-9mr8-pwpw-3j2w, GHSA-m93f-wj8c-rp8p, GHSA-w6wh-p4g7-mpj2, GHSA-2j93-m82w-73j2,
  GHSA-wxxw-5cvc-53j7, GHSA-3rxq-g8rj-r2cf, GHSA-87vj-4hqv-22p9, GHSA-mc4q-93x5-f6hj, GHSA-p3jp-9v83-76w9 Brotli
  OOB write, GHSA-3g4v-f5gv-c7xf; ASP.NET Core GHSA-wr8v-9x5q-ggcm, GHSA-67wp-ghc2-fw2g EoP, GHSA-x33c-w48q-qrgc).
  December 2026 ASP.NET Core / runtime advisories fixed only in 10.0.16/11.0.1 (GHSA-fq9x-gv3c-8fxr,
  GHSA-c35g-x539-955v, GHSA-rqwp-67g9-2w53, GHSA-h75v-rcgg-854x EoP, GHSA-qq45-j3hf-6c4j, GHSA-v6gj-8rrw-2vg5, ...).
  None of these will be fixed for .NET 9. The per-package advisories in the tables come from the same API.
- NuGet pruning, https://learn.microsoft.com/en-us/nuget/consume-packages/package-references-in-project-files#prunepackagereference :
  on by default for net10.0 with SDK 10; covers direct framework references (Microsoft.AspNetCore.App); direct
  references the framework supplies get NU1510; pruning also removes false NuGetAudit hits.
- .NET 10 breaking changes, https://learn.microsoft.com/en-us/dotnet/core/compatibility/10 . The items that apply here:
  "runtime no longer provides default termination signal handlers"
  (https://learn.microsoft.com/en-us/dotnet/core/compatibility/core-libraries/10.0/sigterm-signal-handler : on
  SIGTERM, ProcessExit is no longer raised; replicate it with `PosixSignalRegistration.Create(SIGTERM,
  _ => Environment.Exit(0))`); "single-file apps no longer look for native libraries in executable directory"
  (https://learn.microsoft.com/en-us/dotnet/core/compatibility/interop/10.0/native-library-search : default
  DllImport search still includes the app directory, so OpenCvSharp's default P/Invoke is unaffected); "System.Text.
  Json checks for property name conflicts" (only `$type/$id/$ref` with polymorphism or reference preservation; we
  use neither, grep: no `JsonPolymorphic`, `JsonDerivedType`, `ReferenceHandler.Preserve`); NU1510.
- ASP.NET Core 10 breaking changes, https://learn.microsoft.com/en-us/aspnet/core/breaking-changes/10/overview :
  cookie redirects, WithOpenApi, IExceptionHandler, IActionContextAccessor, IPNetwork/KnownNetworks, WebHostBuilder.
  None used (`web/FoxWeb.cs:129-149` uses `WebApplication.CreateEmptyBuilder` + `UseKestrelCore`).
- C# 14 compiler breaking changes,
  https://learn.microsoft.com/en-us/dotnet/csharp/whats-new/breaking-changes/compiler%20breaking%20changes%20-%20dotnet%2010 :
  `field` is a keyword inside property accessors (a local named `field` there is error CS9272). Array `.Reverse()`
  is unaffected on net10.0, which added `Enumerable.Reverse(this T[])` (our two array uses are `web/FoxWeb.cs:1711,
  1740`). `extension`, `scoped` and `partial` break only as type names or lambda parameters; ours are locals.
- ImageSharp releases (gh api repos/SixLabors/ImageSharp/releases): v3.2.0 "Backport v3 security fixes and license
  enforcement" (PR 3208); v3.2.1 more fixes. Fonts 2.2.0 and Drawing 2.2.0 "with license enforcement".
- The 3.2.1 nupkg itself (downloaded to the scratchpad, read): `build/SixLabors.ImageSharp.targets` runs
  `ValidateLicenseTask` before CoreCompile, takes `$(SixLaborsLicenseKey)`, `$(SixLaborsLicenseFile)` or a
  `**/sixlabors.lic`, fails Release builds without one (Debug continues). Licence: Six Labors Split License 1.0,
  Apache-2.0 for non-profits / registered charities and companies under USD 1M revenue. Fonts and Drawing use the
  same task and public key, so one key covers all three.
- https://sixlabors.com/pricing/ and https://licensing.sixlabors.com/ : the Community licence is free, by
  application, for non-profits and companies under USD 1M. Keys are scoped to exact `AssemblyName`s (here
  `makefoxsrv`), an assembly-scoped key may be committed, renewal is possible in the last 90 days, and an expired key
  stops builds, not running binaries. The bot is run by a registered US non-profit
  (`payments/FoxDonationReceiptPdf.cs:269-271,320`), so it qualifies.
- PDFsharp history, https://docs.pdfsharp.net/General/History.html : 6.2.4 swaps Logging for Logging.Abstractions; 6.5.0
  breaking: "your code must select the type of license", AGPL via `SetAgplLicense()` or a commercial key. The 6.5.1
  nuspec adds a dependency on `empira.License`.
- MySqlConnector version history, https://mysqlconnector.net/overview/version-history/ : 2.6.0 behaviour changes
  (EnableResultSetHeaderEvent opt-in, DI APIs moved, negative DATETIME ticks rejected, BINARY no longer read as Guid,
  stricter parameter validation); 2.6.1 the advisory fix; 2.6.2 adds an option. 3.0.0: net9 target dropped (uses the
  net8.0 build), experimental OTel conventions removed, VARBINARY(16) no longer Guid with Binary16, ChangeDatabase/USE
  reselect, TransactionScope XA defaults SERIALIZABLE, schema `tables` long to ulong.
- Stripe.net CHANGELOG (raw from github, read for 48.0.0-53.3.0): all ⚠️ removals; none touches the members we use
  (see batch D). 51.0.0 switched internal JSON to System.Text.Json. 53.0.0 dropped .NET 6. API pin moves 2024-12
  acacia → 2026-12-16.endive.
- AsyncKeyedLock releases and `AsyncKeyedLocker`1.cs` on master (constructors listed); SmartFormat v3.7.0 / v3.6.2
  release notes; SSH.NET 2026.0.1 release ("Breaking changes: None known"); OpenCvSharp 4.14.0.20261127 release
  notes (no API removals); Tiktoken v3.0.0 notes and README.
- Fedora Bodhi JSON API (`/updates/?packages=dotnet10.0&releases=F44`): 10.0.115 stable 2026-11-26, cadence ~1 week
  to submit, ~9 days to stable.

#### The duplication search

Searched both repositories for every mechanism this item touches:

- Version declarations: each csproj declares its own versions; there is no `Directory.Packages.props` or
  `Directory.Build.props`. Only makefoxsrv carries real dependencies; the fork must stay upstream-shaped and the
  admingui is a separate Windows app. Central Package Management would therefore manage one project, so it buys
  nothing and it is not added.
- The Microsoft.* 10.0.x family is repeated as 14 lines that must move in lockstep. The design removes 8 of them as
  unused and, on net10, removes the 6 the framework supplies. One lockstep line remains:
  System.Configuration.ConfigurationManager, plus the Pkcs lift on net9 only.
- Duplicate capability: three JSON stacks (System.Text.Json in 61 files, Newtonsoft.Json in 25 files, and
  Newtonsoft.Json.Schema with no users). The unused one is removed. Merging Newtonsoft into STJ is a rewrite, not a
  package update: out of scope, listed for the owner. Two imaging stacks: ImageSharp (used) and
  System.Drawing.Common (unused and inoperative on Linux); the latter is removed.
- Dead `using` directives that keep packages looking used: `FoxMain.cs:24` (Castle.Core.Smtp), `FoxGenerate.cs:11`,
  `FoxGroupAdmin.cs:11`, `FoxSendQueue.cs:19` (System.Drawing*), `FoxContentFilter.cs:21` (SixLabors.Fonts),
  `FoxCommands.cs:7` (SmartFormat.Core.Extensions), and `using Stripe.FinancialConnections;` / `Stripe.Forwarding` in
  `FoxGroupAdmin.cs:21`, `FoxCommands.cs:9`, `payments/FoxStripe.cs:16,22`, `web/FoxWebPayments.cs:17`,
  `payments/FoxPayPal.cs:16`. Each is deleted. The compiler proves each deletion: a needed using fails the build.
- Shutdown handling: one `ProcessExit` handler in `FoxMain.cs:501-514` and one in `FoxLog.cs:410`. The SIGTERM
  registration added for .NET 10 calls `Environment.Exit(0)`, which raises the existing ProcessExit handlers. It
  reuses them instead of adding a second shutdown path.

#### Alternatives considered

1. **Stay on net9.0 and only bump packages.** This clears every NuGet warning, but leaves an unsupported runtime
   with known, never-to-be-fixed Kestrel and runtime CVEs on an internet-facing web server (behind Cloudflare and
   nginx, still reachable). It fails "where safe". Lost.
2. **net11.0 (STS).** Same end date as 10 (2028-11-14), but 11.0.0 is a month old, Fedora 44 does not package it,
   and the owner's fleet rule is to pick toolchains the whole fleet has. Lost to 10 LTS.
3. **ImageSharp 4.1.4.** Clears everything, but needs the licence key too, and Drawing 3's canvas API rewrites every
   draw call. Lost to 3.2.1 (same fixes in-major).
4. **Stay on ImageSharp 3.1.12 and block TIFF.** Pass a `DecoderOptions.Configuration` without the TIFF format
   everywhere we decode. This removes the three reachable advisories without a key. Rejected as the design: it is a
   workaround, it leaves the moderate ICC one (any format carries ICC), it keeps the advisory warnings, and it means
   touching ~20 decode sites. It is the recorded fallback only if the owner declines the free key (Owner decisions).
5. **PDFsharp 6.5.x with `SetAgplLicense()`.** AGPL obliges a network service to offer its source to users. That is
   a product/licence decision for the owner, and nothing in 6.5 fixes anything we need. Lost to 6.2.4 (MIT).
6. **Self-contained publish pinned to runtime pack 10.0.16** (`RuntimeFrameworkVersion`), to get the December fixes
   before Fedora ships them. This changes how the test bot and possibly prod are built and run. Fedora's 10.0.16
   will land within about two weeks by its cadence. Lost; the gap is stated under Risks.

#### The design

##### Batch A: security and in-major updates on net9.0 (no code change)

`src/makefoxsrv/makefoxsrv.csproj` ItemGroup becomes:
- `Microsoft.Extensions.Caching.Memory`, `Microsoft.Extensions.DependencyInjection`,
  `System.Configuration.ConfigurationManager`, `System.Text.Json`: `10.0.16`.
- `MySqlConnector` `2.6.2`; `OpenCvSharp4` and `OpenCvSharp4.official.runtime.linux-x64` `4.14.0.20261127`;
  `PDFsharp` `6.2.4`; `SmartFormat` `3.7.0`; `SSH.NET` `2026.0.1`; `Stripe.net` `47.4.0` (in-major; batch D takes it
  to 53); `Newtonsoft.Json.Schema` is not bumped (removed in C).
- Add `<PackageReference Include="System.Security.Cryptography.Pkcs" Version="10.0.16" />` with the comment "lifts
  PDFsharp 6.2.x's 8.0.1 (GHSA-846f-f764-76mx); removed when the project targets net10.0, where the framework
  supplies it".
- The other Microsoft.* 10.0.0 lines that C removes are left alone in A, so each batch stays independent.

MySqlConnector 2.6.0's behaviour changes against our code: no `GuidFormat`, BINARY(16) or Binary16 is used (Guids
are CHAR(36): `pay_donations.uuid`, `lora_upload_batches.id`, `llm_rounds.round_uuid` and others, read from the
test DB's information_schema; CHAR(36) → Guid is unchanged); no ResultSetHeader event; no `AddMySqlDataSource`.
"Stricter parameter validation" is runtime-only, so the batch-A test exercises the main write paths.

After A, ImageSharp is the only advisory left. `WarningsNotAsErrors` stays until batch B.

##### Batch B: ImageSharp 3.2.1 (needs the owner's community key)

- `SixLabors.ImageSharp` `3.2.1`, `SixLabors.ImageSharp.Drawing` `2.2.0`. Delete the `SixLabors.Fonts` reference and
  `FoxContentFilter.cs:21`'s using. If that using turns out to be needed, keep `SixLabors.Fonts` `2.2.0`.
- Licence key: the key text goes in `src/makefoxsrv/sixlabors.lic` (assembly-scoped to `makefoxsrv`, committed;
  Six Labors states such a key may be committed). The targets file searches `**/sixlabors.lic` from the project
  directory. Exactly one such file must exist ("Multiple license files" is an error), so no other copy is made.
  The `tools/burrow-integration` and `tools/crypto-integration` harness builds compile the same project (same
  AssemblyName), so the same file covers them.
- Delete `WarningsNotAsErrors` and its comment from `makefoxsrv.csproj:9-13`; keep `TreatWarningsAsErrors`.
  From here a new advisory stops the build. That is the owner's warnings-are-errors rule applied to NuGet as well.
- Key expiry: an expired key stops Release builds (not running binaries). The expiry date is written as a comment in
  the csproj next to `TreatWarningsAsErrors`. Six Labors accepts renewals in the last 90 days.

##### Batch C: net10.0 and removal of unused references (named small fixes)

`makefoxsrv.csproj`:
- `<TargetFramework>net10.0</TargetFramework>`. Same in `tools/prompt-rules-check/PromptRulesCheck.csproj` and
  `tools/lora-enrichment-check/DeadlineCheck.csproj`, which compile files of the bot.
- Remove, as supplied by Microsoft.NETCore.App / Microsoft.AspNetCore.App 10 (else NU1510 = error):
  `Microsoft.Extensions.Caching.Memory`, `Microsoft.Extensions.DependencyInjection`, `System.Text.Json`,
  `System.Security.Cryptography.Pkcs` (the A lift).
- Remove as unused: `Microsoft.Extensions.Configuration`, `Microsoft.Extensions.Configuration.Binder`,
  `Microsoft.Extensions.Diagnostics`, `Microsoft.Extensions.Http`, `System.Diagnostics.PerformanceCounter`,
  `System.Drawing.Common`, `System.Numerics.Tensors`, `System.Security.Permissions`, `System.Windows.Extensions`,
  `Newtonsoft.Json.Schema`.
- Keep `System.Configuration.ConfigurationManager` `10.0.16` and `Castle.Core` `5.2.1` (lifts; one-line comment each).
- Delete the dead usings listed in the duplication search.

Code fixes, exact:
1. `src/makefoxsrv/cs/FoxLoraBlockRules.cs`, property `Term.Text` getter, lines 50, 70, 74: rename the local
   `field` to `fieldText` (`string fieldText = Field switch ...`, `return mode + fieldText + compare + ...`, `return
   mode + fieldText + Value.Replace(...)`). C# 14 error CS9272 otherwise. It is the only `field` local inside a property
   accessor that the grep found. The other `field` names are method parameters or locals of methods
   (FoxLoraBlockRules.cs:216-306, FoxDB.cs:488/572, FoxBurrowWorker.cs:517/3159, FoxLORAs.cs:2396,
   SearchLORAs.cs:163, FoxLLMRequest.cs:733, FoxWebStats.cs:54-64). Any other the compiler reports is renamed the same
   way.
2. `src/makefoxsrv/cs/FoxMain.cs`, after the `ProcessExit` registration (line 514): register SIGTERM so .NET 10 keeps
   .NET 9's behaviour, i.e. ProcessExit runs `cts.Cancel()`, `FoxWebAccessLog.Stop(2 s)` and `FoxLog.Flush()`:
   ```csharp
   // .NET 10 no longer turns SIGTERM into ProcessExit (it kills the process at once); this restores what .NET 9 did,
   // so the access log closes its rows and FoxLog writes its last lines on every systemctl stop / kill.
   _sigterm = PosixSignalRegistration.Create(PosixSignal.SIGTERM, _ => Environment.Exit(0));
   ```
   with `private static PosixSignalRegistration? _sigterm;` on the class: the registration must live as long as the
   process; a disposed registration unregisters. `using System.Runtime.InteropServices;`. Leaving `ctx.Cancel` false
   keeps the default; `Environment.Exit(0)` runs the ProcessExit handlers exactly as .NET 9's runtime handler did.
   This is behaviour-preserving, not the open "graceful SIGTERM" question (memory bot-sigterm-skips-shutdown), which
   stays the owner's.
3. Launch path: the test-bot binary moves to `src/makefoxsrv/bin/Release/net10.0/linux-x64/makefoxsrv`. The main
   session updates the memory note test-bot-restart-on-every-change (a memory edit, not a repo edit). Nothing in the
   repo hard-codes `net9.0` (grep of *.sh, *.md, *.service, *.json); `bin/restart_testbot.sh` uses `dotnet run`.
4. GC settings (`ServerGarbageCollection`, `ConcurrentGarbageCollection`, `GarbageCollectionAdaptationMode 1`,
   `ConserveMemory 5`) are valid on 10; no change.
5. The fork stays `net8.0` (upstream-shaped). A net8.0 library loads on the 10 runtime. Its `NoWarn` already
   holds NETSDK1138 (out-of-support TFM), so it builds clean under SDK 10. It already compiles with
   `LangVersion latest`, i.e. C# 14 under SDK 10.

Host prerequisites (owner, before C reaches master): on glucose and carbohydrate, `dnf upgrade
dotnet-sdk-10.0 dotnet-runtime-10.0 aspnetcore-runtime-10.0` to at least 10.0.115/10.0.15 now, and to 10.0.116/10.0.16
when Fedora ships it. Optionally `dnf remove dotnet-sdk-9.0 dotnet-runtime-9.0 aspnetcore-runtime-9.0` afterwards,
so nothing runs on 9 by accident.

##### Batch D: safe majors (each its own sub-batch, testable alone)

- D1 `MySqlConnector` `3.0.0`. Breaking items checked against the code. No `ChangeDatabase` or `USE`, no
  `TransactionScope`, no `GetSchema`, no OTel `ActivitySource` consumer, no `UseCompression`, no
  `ConnectionReset`, no Binary16 Guids. 29 `BeginTransactionAsync` sites use explicit isolation levels or the
  default, which is not XA. Its dependency floors of Microsoft.Extensions.*.Abstractions 10.0.15 are supplied by
  the framework on net10. Requires C first (on net9 it would fall back to the net8.0 asset, which works, but C
  removes the question).
- D2 `Stripe.net` `53.3.0`. The members we call survive every ⚠️ removal from 48.0.0 to 53.3.0:
  `ChargeCreateOptions{Amount,Currency,Description,Source}`, `Charge{Captured,Status,Id,FailureMessage}`,
  `CustomerCreateOptions.Email`, `PriceCreateOptions{UnitAmount,Currency,Recurring{Interval,IntervalCount},
  ProductData.Name}`, `SubscriptionCreateOptions{Customer,Items}`, `SubscriptionItemOptions.Price`,
  `Subscription.Id`, `StripeException.StripeError{Type,Message}`, `StripeConfiguration.ApiKey`. The removals touch
  Coupon/PromotionCode/BillingThresholds on customers/subscriptions, `Invoice.Charge`, `PriceRecurring.AggregateUsage`
  and `Charge.Invoice`, none of which we use. No webhooks (no `EventUtility`), so the pinned API version never meets
  a dashboard endpoint version. The dead `Stripe.FinancialConnections` / `Stripe.Forwarding` usings are deleted in
  C, so a namespace move cannot break the build.
- D3 `Tiktoken` `3.1.5` (adds p50k/r50k/Tokenizer encoding packages as dependencies; API unchanged).
- D4 `AsyncKeyedLock` `8.1.7`.

##### Batch F: admingui (owner's Windows machine)

`src/admingui/admingui.csproj`: `net8.0-windows` → `net10.0-windows`, `Websocket.Client` `5.1.2` → `5.5.1`. The
API we use (`new WebsocketClient(uri)`, `MessageReceived`, `DisconnectionHappened`) is unchanged across 5.x. It
cannot be built or tested on glucose (WinForms). The main session commits it after batch C, and the owner builds
it on Windows and connects it to the test bot's websocket.

##### Not changed (held), with exposure

- PDFsharp 6.5.x (AGPL/commercial): no advisory on 6.2.4; the Pkcs transitive is lifted (A) or pruned (C).
- ImageSharp/Drawing/Fonts 4.x/3.x: 3.2.1 carries every fix.
- PayPalCheckoutSdk (deprecated, no advisory): replacing it is a rewrite of the PayPal flows; listed for the owner.
- Fork generator packages: upstream-pinned.
- Out of scope, noticed: the fork is at layer 229 while upstream is at 233 (a fork sync, its own item).

#### Step-by-step implementation plan

Each batch: edit, commit and push the moment the code is written (owner rule); build with the exact test-bot
command in the background; read the **full** warning list; restart the test bot (kill the exact pid from `pgrep -u
makefoxbot -x makefoxsrv`); run the batch's test; send the code-audit agent the diff; fix its findings; only then
the next batch. Each batch is a separate master state the owner can deploy.

0. Read-only facts (main session, allowed by prod-bot-never-touch as a read-only look):
   `ssh 10.0.2.30 'dotnet --list-sdks; dotnet --list-runtimes; ls -la ~/bot/bin/makefoxsrv; ps -o args= -C makefoxsrv'`.
   This settles whether prod has SDK 10 and whether it runs the build output or the single-file publish. If it runs
   the publish, batch C's single-file native-library check (test C5) applies to prod's binary too.
1. Batch A (now). Build, restart, tests A1-A4.
2. Batch C on glucose (the SDK and runtime are already installed). The owner first upgrades carbohydrate's dotnet-10
   packages and glucose's to 10.0.15+ (Owner decision 2). Build, restart, tests C1-C5. Tell the owner, at the top of
   the reply, that prod needs SDK 10 before it pulls this master.
3. Batch B, when the owner has the key (it can come before C if the key arrives first; the order between B and C
   does not matter).
4. D1, D2, D3, D4, one at a time.
5. F (owner builds).
6. When Fedora ships 10.0.16: the owner upgrades glucose and carbohydrate; the main session restarts the test bot
   and checks that `dotnet --list-runtimes` shows 10.0.16 and that the running process maps it:
   `grep -m1 Microsoft.NETCore.App /proc/<pid>/maps`.
7. At the end: `dotnet list src/makefoxsrv/makefoxsrv.csproj package --vulnerable --include-transitive` shows none;
   one full test-bot pass of the owner's usual flows.

#### Tests (each proves one point; test bot on glucose, Arden as the Telegram user, web via https://test.makefox.bot)

- Build gate for every batch: exit 0 with zero warnings. The full log is read, not grepped for errors.
- A1 (MySqlConnector 2.6.2, STJ 10.0.16): Arden sends `/start`, a `/generate` with a prompt, then presses a result
  button. Pass: the image arrives and the queue row and its `queue_*` rows are written in the test DB (SELECT by
  uid 125). Then an LLM chat message: an `llm_rounds` row with a CHAR(36) `round_uuid` and token counts. This
  exercises the Guid read path.
- A2 (OpenCvSharp 4.14): send a short MP4 to the bot as an admin-moderated upload (or run the video-tag path via
  `/admin` on an existing video). Pass: `FoxVideoTagger` logs frames sampled and tags written, no
  DllNotFoundException.
- A3 (PDFsharp 6.2.4): make a test-mode donation on https://test.makefox.bot donate page (Stripe test card 4242 4242
  4242 4242, any future date). Pass: the receipt PDF is produced and opens, with text and the EIN line.
- A4 (SmartFormat 3.7, SSH.NET 2026.0.1): a localized plural string (Arden's `/start` in ru via language setting).
  Then one LoRA-server SFTP operation the admin LoRA tools trigger (`FoxLoraServer.cs`; an admin LoRA install on the
  test bot). Pass: correct plural; SFTP upload succeeds.
- B1 (ImageSharp 3.2.1 + licence): the Release build passes the `SixLabors_ValidateLicense` target. The build log
  shows "Six Labors license validated". If the key file is removed the build fails, which proves the gate is real.
- B2: Arden sends a PNG, a JPEG, a WebP and a TIFF as documents, plus a sticker. Pass: each is stored and
  `/img2img` or `/edit` on each works. TIFF/WebP go through `NormalizeIngestImage` to PNG. Then watermark and
  stickerify (Drawing): a free-user output carries the watermark; a sticker reply renders.
- B3 (advisory regression): send the 24-byte BigTIFF from GHSA-wmxv's report as a document. Pass: rejected at once
  ("not a readable picture"), no thread pinned (the bot answers the next message within a second).
- C1 (net10 runs): `dotnet --info` in the process (`/proc/<pid>/maps` shows `shared/Microsoft.NETCore.App/10.0.x`).
  A1's flows pass again.
- C2 (SIGTERM fix): `kill -TERM <pid>` of the test bot. Pass: `~/dev/tmp/testbot.log` ends with "System termination
  detected. Initiating shutdown..." and the access log's open rows are closed (FoxWebAccessLog). Without the fix
  that line is missing on .NET 10.
- C3 (web on Kestrel 10): load https://test.makefox.bot/ pages, the membership page, the LoRA browser and a gallery
  image, and open a websocket (web chat). Pass: all 200, websocket connects and reconnects invisibly.
- C4 (removed packages): the build is the proof (nothing references them). Plus `/info` admin command still
  answers (PerformanceCounter was once used there).
- C5 (only if prod runs the single-file publish, step 0): a second copy of the bot must never run against the test
  bot's Telegram session, so this test does not start the bot. Instead: stop the test bot, `dotnet publish -c Release
  -r linux-x64` into the scratchpad (never `~/dev/bot/bin`), start that published single-file binary in place of the
  test bot, and repeat A2 (video tagging, the only native-library load besides libc). Then restart the normal
  test-bot build. Pass: tags are written, no DllNotFoundException for OpenCvSharpExtern.
- D1 (MySqlConnector 3.0): A1 again, plus a LoRA upload batch (`FoxLoraUploads.cs:208`, ReadCommitted transaction)
  and a token purchase in Stripe test mode (`FoxTokens` + payment transaction). Pass: rows committed, no
  InvalidCastException.
- D2 (Stripe 53.3): on https://test.makefox.bot/membership.html pay with 4242 4242 4242 4242. Pass: the charge
  succeeds, `pay_charges.status` complete, membership days granted. Then card 4000 0000 0000 0002. Pass: the buyer
  sees the issuer's decline text (`FoxPayments.cs:47`). If the UI offers a subscription plan, one subscription in
  test mode. Pass: `pay_subscriptions` row ACTIVE.
- D3 (Tiktoken 3): an LLM chat round with memory. Pass: reply arrives, `llm_rounds` token columns non-zero, and the
  memory condense path logs its token counts as before. Also a one-line check in a scratch console: "Hello, World!"
  with gpt-4o (o200k) counts 4, as in 2.2.0 (a few milliseconds, allowed).
- D4 (AsyncKeyedLock 8): two parallel `/generate` from Arden and a payment, which exercise `FoxTokens._uidLocks`
  and `FoxUser.PaymentLocks`. Pass: both complete, token balance correct in the DB.
- Final: one full pass of the owner's usual test flows on the test bot.

#### Risks

- **The Fedora gap for 10.0.16.** Until Fedora ships 10.0.116, the hosts run 10.0.15. That fixes everything through
  November, but not the December ASP.NET Core/runtime DoS advisories. Detection: step 6 checks the runtime the
  process actually maps. This is still strictly better than 9.0.18, which will never get them.
- **Prod without SDK 10.** If master moves to net10 before carbohydrate has SDK 10, the owner's pull fails to
  build. Prevented: batch C goes to master only after the owner confirms the install (step 0 reads it), and the
  restart go names the requirement.
- **Licence key loss or expiry** stops Release builds. Mitigated: the key is committed; expiry is in the csproj
  comment; renewal opens 90 days ahead.
- **Stripe API pin jump** (acacia → endive) could change a response field we read. Mitigated: only `Captured`,
  `Status`, `Id`, `FailureMessage` and `StripeError.Type/Message` are read, all present in endive; D2 runs real
  test-mode charges, success and decline, before master.
- **Hidden runtime-only breaks** (MySqlConnector stricter parameter validation; STJ 10 behaviours). Detected by the
  per-batch tests over the main DB write paths. Every batch can be reverted alone, because batches never share a
  line of the csproj except the TFM.
- **A removed reference was used through reflection or config.** None of the removed packages is loaded by name
  anywhere (grep of type names and assembly names). Config.Net's dependency on ConfigurationManager is kept.
- **SIGTERM fix changes shutdown.** No: it restores exactly the pre-10 behaviour (ProcessExit on SIGTERM). The
  owner's open question about a graceful drain is untouched.

#### Owner decisions

1. **Six Labors Community licence key** (free, non-profit). Recommendation: apply at https://licensing.sixlabors.com/
   for assembly name `makefoxsrv` with the org's email; give the key to the main session for
   `src/makefoxsrv/sixlabors.lic`. Evidence: three advisories reachable from user uploads, including a heap write on
   TIFF decode; 3.2.1 fixes all, in-major, no code change. If declined, the fallback is alternative 4 (decoders
   without TIFF on every decode site), which leaves the ICC advisory open.
2. **Move the bot to .NET 10 LTS** and upgrade the dotnet-10 RPMs on glucose and carbohydrate (now 10.0.115/10.0.15;
   10.0.116/10.0.16 when Fedora ships it). Optionally remove the 9.0 RPMs. Recommendation: yes. .NET 9 has been out
   of support since 2026-11-10, with known unpatched runtime/Kestrel CVEs. The code changes are one renamed local,
   one SIGTERM line, and references removed.
3. **PDFsharp stays on 6.2.4 (MIT)** rather than 6.5 (AGPL or paid). Recommendation: stay; revisit only if a 6.2.x
   advisory appears.
4. **PayPalCheckoutSdk (deprecated)**: keep for now. Moving to PayPalServerSDK is a rewrite of the PayPal flows,
   outside "without major code rewrites". Recommendation: a separate item if PayPal announces the end of the v2
   Orders API used by the old SDK.
5. **admingui** retarget to net10.0-windows: the owner builds and checks it on Windows (batch F).

## DESIGN 8.4: engine log rotation (SegmentSink, stdout and stderr follow, kept history by size, one log reader)

### Design 8.4: the engine's log, rotated by size, with a kept history, searchable by run (2026-12-18)

This design includes searching every bit of code for duplication and correcting it.

#### Summary

- Today the engine never opens a log file. spdlog's default logger writes each line to stdout and flushes it. systemd
  redirects stdout and stderr with `StandardOutput=append:` to one file per burrow, and nothing ever rotates it.
  Glucose's file is 27.6 GB, about 178 M lines, owned by root, holding many runs. Maltose's is 39.9 GB.
- Eleven readers in the tools assume that file is one append-only file whose byte offsets never reset. Three of them
  are near-copies of one "log window" routine. Two refuse a rotated window, and the others would silently read
  the wrong bytes.
- The design: the engine owns its log. It uses its own spdlog sink, `SegmentSink`, which writes size-bounded
  segment files named by run and sequence, for example `logs/foxburrowd-20261218T125009Z-0001.log`. Every process
  start begins a new segment. The sink points fds 1 and 2 at the live segment with `dup2`, so library output, CUDA,
  libtorch warnings and the crash handler's raw writes rotate with it.
- A relative symlink `logs/foxburrowd.log` always names the live segment. Closed segments are never renamed again.
  The oldest closed segments are deleted to a byte budget (`[server] log_keep_gib`, default 8). The segment size is
  derived from the budget (budget / 32).
- One Python reader module replaces the three window copies and every ad-hoc offset reader. It follows a window
  across rotations by segment name and fails loudly if a segment it needs was already deleted.
- The legacy giant files are not touched by the engine except by one rename. Deleting or compressing them is an
  owner decision.

#### What the code does today

##### Logger setup (engine)
- No sink is configured. spdlog's registry creates the default logger as `stdout_color_mt`
  (`build/_deps/spdlog-src/include/spdlog/details/registry-inl.h:43-45`). The ansicolor sink calls `fflush` after
  every message (`sinks/ansicolor_sink-inl.h:62,68`). So today every line reaches the file through one `write(2)`
  before `spdlog::info` returns. That per-line durability against a crash must be kept.
- Pattern: `src/main.cpp:303`, `"[%Y-%m-%d %H:%M:%S.%e] [%^%l%$] %v"`. The time is local, and the full date was added
  because "the log appends across runs" (comment at `main.cpp:301-302`). Colour codes are off because stdout is not
  a tty.
- Level: `[server] log_level` (`config.hpp:71`, `config.cpp:789-796`), applied at `main.cpp:910`.
- The CUDA driver log callback holds `spdlog::default_logger()` for the process lifetime
  (`main.cpp:915-930`, `cuLogsRegisterCallback`). It keeps a `shared_ptr` to the default logger *object*. The design
  therefore must replace the default logger's sinks *in place*, or install the new logger before this point.
  Installing it earlier is what the design does.
- spdlog is vendored at v1.15.3 through FetchContent (`CMakeLists.txt:286-309`). The distro also ships 1.15.3, which
  is not used.
- `tools/gemma4_forward_check.cpp:53` sets its own stderr logger. That is a standalone tool and is unaffected.

##### Who chooses the path
- The path is chosen only by systemd. On glucose, `/etc/systemd/system/foxburrow.service` has
  `StandardOutput=append:/home/makefoxbot/dev/foxburrow-cpp/logs/foxburrowd.log`, and the same for StandardError.
  The repository template `conf/foxburrow.service.in:20-22` has the same lines.
- systemd opens the file as root with `O_APPEND` (systemd >= 240; see Research R7). That is why glucose's file is
  `root root 644`. The engine, running as makefoxbot, **cannot write to that file itself**.
- Per host (`docs/OPERATIONS.md:31-37`, memory `burrow-live-log-paths`): glucose
  `~/dev/foxburrow-cpp/logs/`, maltose `/usr/foxburrow/logs/`, sucrose and carbohydrate `~/foxburrow-cpp/logs/`.
  On every host this is `<WorkingDirectory>/logs/`. The template documents WorkingDirectory as load-bearing for
  `data/profiles` and the crash log (`foxburrow.service.in:15-16`).
- journald gets nothing today: both streams go to the file.

##### Other writers to the same file
- `fd 2` (stderr) gets several kinds of output:
  - libtorch `TORCH_WARN` lines such as `[W... OperatorEntry.cpp:N] Warning: ...` (87 in the last 300 MB on glucose);
  - the terminate handler and the fatal-signal handler (`main.cpp:699-746`, `crash_context.hpp:88-93`), which use
    raw `write(STDERR_FILENO)` and `backtrace_symbols_fd`;
  - glibc abort text;
  - sage3 `printf` (`src/sage/sage3/api.cu`, `cuda_utils.h`).
- Multi-line spdlog messages, such as c10::Error texts carrying `frame #N:` backtraces, are one spdlog call each.
  That matters: a rotation can never split one of them across files.
- `foxburrowd.crash.log` in the working directory (`main.cpp:759`, `crash_context.hpp:74-86`) is a second,
  append-only, never-rotated file that gets a copy of every crash report. It is 1.48 MB on glucose after months of
  use. Its stated reason is "launched as `foxburrowd | tee`, which captures stdout only", which is obsolete under
  systemd.
- The engine has no child processes (`fork`/`popen`/`system` do not appear in `src/`).

##### Sizes and growth (measured 2026-12-18, read-only)
- Glucose: 27,619,534,754 bytes apparent and 2.1 GB on disk. The dataset is `rpool/makefox/development`, zstd-3,
  about 12.6x on this file. The dataset is 93% full, with 25 GB free.
- Glucose growth: the first 12-15 line is 614 MB before the end and the first 12-17 line is 223 MB before the end,
  so about 160-180 MB/day on current traffic. The plan measured 27 MB in 83 min under a soak, about 470 MB/day
  (plan M3, `plan-missed-items:2196`).
- Maltose: 2.94 GB on 09-13 (`OPERATIONS.md:124-125`) and 39.9 GB on about 12-16, so **about 385 MB/day** averaged
  over 95 days.
- Lines carry dates only since the pattern change. The head of glucose's file reads `[11:42:15.520]`, with no date
  (memory `foxburrow-log-is-multi-run`).

##### Every reader

| Reader | How it reads | What rotation breaks |
| --- | --- | --- |
| `tools/testset/run_testset.py:573-606` | Opens the path, keeps the fd, `seek(0,2)`, records inode and offset, reads the fd to EOF at the end, and checks inode equality and size > offset | A rotation during a run makes the check fail loudly ("telemetry window is invalid"), so the run is wasted. With the fd kept, the read itself gets the old segment only. |
| `tools/testset/run_lifecycle.py:251-301` | `stat` before, reopens the path at the end, `seek(before.st_size)`, and fails if the inode changed or the file shrank | Fails loudly. It would read the new file from the old offset if the inode check were absent. |
| `tools/testset/run_recovery.py:177-216` | The same as lifecycle (a copy) | The same |
| `tools/testset/warm_h2d.py:27,69-80` | The path, `getsize`, `seek(off)` | **Silent**: it reads the new segment from an old offset (nothing, or the wrong bytes) |
| `tools/testset/h3_modes_bench.py:41,83-91` | The same as warm_h2d (a copy) | **Silent** |
| `tools/llm/burst_check.py:62-133` | The path given as an argument, the size as a mark, a 4 KiB "head" check, inode and size compared | Detects and refuses ("ROTATED or truncated") |
| `tools/llm/workload_driver.py:602,679-681` | `--log`: the size, then `seek` | **Silent** |
| `tools/llm/block_test.sh:13,24,38` | `wc -l` line marks, then `tail -n +L` | **Silent** (line numbers apply to the new file) |
| `tools/llm/post_matrix.sh:23` and `workload_matrix.sh:24` | Pass `logs/foxburrowd.log` to the above | Inherit the same breakage |
| `bin/window_verdict.sh:6` | Defaults to `ls -t ~/dev/tmp/run*.log` (dead: those files were last written 08-10), then greps the whole file | Already broken today. It should grade one run. |
| `bin/restart_burrow.sh` | Launches with `> ~/dev/tmp/run<N>.log` | Dead: it uses `pkill`, `--config foxburrow.ini` (moved to `conf/` 08-19) and a bypassed systemd. Its last commit was 08-10. |
| `scripts/audit/lib_common.sh:91-92` and `tests/*.sh` | `$FOXBURROW_LOG` or `/tmp/foxd.log` | Dead (05-26). The daemon now aborts at boot on any `FOXBURROW_*` env var (`main.cpp:273-291`), so the env-var input is against the rules. |
| Humans and agents | `grep`/`tail` on the path; "cut to the last `Gpus: lane #0`" (memory `foxburrow-log-is-multi-run`) | `tail -F` follows a symlink retarget (R8). Whole-file grep becomes per-segment. Run scoping becomes a file name. |

- The bot repository has no reader of burrow logs (grep of `/home/makefoxbot/dev/bot`). Its `FoxLog.LogRotator`
  (`FoxLog.cs:584-652`) rotates a *database table*, and its file log `../logs/output.txt` (`FoxLog.cs:516`) is
  carbohydrate's sysadmin item 7.7(d). Neither is reusable C++.
- No HTTP endpoint serves or tails the engine log (grep of `src/http_server.cpp`).

#### Owner rulings that bind this item
- "NO ENV VARS ... INI tunes ONLY!" (memory `no-env-var-tunables`; REQUIREMENTS 25). `FOXBURROW_LOG` is named there
  as grandfathered, but `main.cpp:286` now refuses every `FOXBURROW_*` variable, so the script-side use is removed
  too.
- "We never fall back silently when something fails, EVER." (memory `never-fall-back-silently`, 11-25)
- A setting that matches its default needs no INI line (task brief; the `get_or` convention in `config.cpp`).
- "Same model files on all burrows" (memory `same-models-all-burrows`) and REQUIREMENTS: the same behaviour
  everywhere. The template unit is the one unit.
- Nothing memory-only (memory `never-memory-only-storage`).
- Remote machines are read-only (REQUIREMENTS 27): the design touches no prod log. The prod files are an operator step
  and an owner decision.
- "Replace obsolete code completely" (REQUIREMENTS 26) and "remove unused functions" (memory): the three window
  copies, the dead launcher and the dead audit env var all go.
- The plan item itself (`plan-missed-items:538-540`): "Rotation by size with a kept history, in the engine's logger".
- Production CPUs are slower (REQUIREMENTS 30): nothing in the logging hot path may add work per line.

#### Research
- R1. spdlog v1.15.3 `rotating_file_sink`, read from the vendored source
  (`build/_deps/spdlog-src/include/spdlog/sinks/rotating_file_sink-inl.h`; upstream
  https://github.com/gabime/spdlog/blob/v1.15.3/include/spdlog/sinks/rotating_file_sink-inl.h). Its rotation:
  - It renames `log -> log.1 -> ... -> log.N` on every rotation. Every closed file's name changes every time, so no
    reader can name a segment stably.
  - **When a rename fails it sleeps 100 ms under the sink mutex** (every logging thread stalls), retries once, then
    **truncates the live file** (`file_helper_.reopen(true)`) and throws. That throw goes to the logger's error
    handler, which prints to stderr. Result: silent data loss.
  - It writes through its own `FILE*`, so stderr writers (libtorch, the crash handler, CUDA) would keep writing into
    the systemd-opened file, which never rotates.
  - It does not flush per line unless `flush_on` is set.
  - `rotate_on_open` renames the previous run's file instead of starting a new file.
  - `max_files` counts files beyond the base. 0 means the history is truncated away, not "unlimited" (see the source
    loop; a third-party explainer contradicts the Rust port's docs, and the source settles it).
  - Known issue: "failed renaming ... permission denied" https://github.com/gabime/spdlog/issues/3091. A full disk
    led to the "rotate only if real size > 0" change, issue #2261 cited in the source comment
    (https://github.com/gabime/spdlog/issues/2261).
- R2. spdlog `daily_file_sink` and `hourly_file_sink` (same source tree): they rotate by time only. A log storm still
  produces one unbounded file, and `max_files` counts days, not bytes. Rejected: the item asks for size.
- R3. logrotate `copytruncate` loses the lines written between the copy and the truncate. This is documented in
  Red Hat KB https://access.redhat.com/solutions/646903, analysed at
  https://incoherency.co.uk/blog/stories/logrotate-copytruncate-race-condition.html, and in the Fedora devel thread
  https://lists.fedoraproject.org/pipermail/devel/2013-June/184530.html. Grafana's Promtail docs recommend
  rename-and-create for loss-free scraping: https://grafana.com/docs/loki/next/send-data/promtail/logrotation/.
- R4. journald: messages beyond `RateLimitBurst` (default 10000 per 30 s per service) are **discarded**, and only a
  count is logged: https://man.archlinux.org/man/journald.conf.5. A burrow log storm (the plan's `spam-1142.log`,
  74 MB) would lose lines. Maltose's journal was "unavailable to the SSH user" (`OPERATIONS.md:118-119`). Rejected as
  the primary store; the design uses it only for the few lines before the sink opens.
- R5. PostgreSQL's `logging_collector` is the closest production precedent: the server itself captures stderr and
  rotates by `log_rotation_size` and `log_rotation_age`, and it "is designed to never lose messages"
  (https://www.postgresql.org/docs/17/static/runtime-config-logging.html). The design follows that model: the daemon
  owns rotation and captures its own stderr. It avoids PostgreSQL's extra collector process by using `dup2` within
  the process.
- R6. POSIX `dup2` atomically closes and replaces the target descriptor, so a concurrent `write(2)` on fd 2 lands
  wholly in the old file or the new one: https://pubs.opengroup.org/onlinepubs/9799919799/functions/dup2.html.
  `O_APPEND` makes each `write` an atomic seek-to-end-and-write, so threads sharing the fd never interleave inside one
  write: https://pubs.opengroup.org/onlinepubs/9799919799/functions/open.html.
- R7. systemd `StandardOutput=append:` opens the file `O_WRONLY|O_APPEND` as the manager (root), since systemd 240:
  https://lists.freedesktop.org/archives/systemd-devel/2019-September/043386.html and the patch
  https://git.centos.org/rpms/systemd/blob/c8/f/SOURCES/0373-Add-support-for-opening-files-for-appending.patch.
  The process cannot reopen it, and after an external rename systemd's fd keeps writing to the renamed file.
- R8. GNU `tail -F` (`--follow=name --retry`) re-opens when the name comes to refer to a different file, which
  covers a symlink retarget: https://www.gnu.org/software/coreutils/manual/html_node/tail-invocation.html.
- Where research and the project disagree: common practice is to name rotated files `x.log.1`, and the shift scheme
  is what most tools expect. The project's readers need stable names (window tracking, run scoping), so the
  requirements win and names are never shifted.

#### The duplication search
- Log-window readers (offset captured, read the remainder): three near-identical copies in run_testset, run_lifecycle
  and run_recovery, two more in warm_h2d and h3_modes_bench (`log_size` + `restores_since`/`slice_since`, copied),
  one in burst_check, one in workload_driver, and line-number marks in block_test.sh. **All are replaced by one
  module `tools/testset/daemon_log.py`** (below). Its CLI serves the shell scripts.
- Live-log path resolution: four hard-coded `logs/foxburrowd.log` (warm_h2d, h3_modes_bench, post_matrix,
  block_test), 56 testset INIs with `daemon_log = ../../logs/foxburrowd.log`, `lib_common.sh`'s env var, and
  `window_verdict.sh`'s `run*.log`. The INIs keep their key: it now names the symlink, which the module resolves.
  The other forms are converted to the module's default path. The two `acceptance-*.log` INIs
  (`release_*`/`round*` pinned to fixed historical files) remain valid inputs (a plain file is accepted by the
  module as a one-segment log).
- Oldest-first reaping to a byte budget: `WeightDiskCache::reap` (`weight_disk_cache.cpp:187-217`) is the only one.
  Design 2.3 (D2, `plan-missed-items:2294-2297`) already turns it into `reap_oldest_used(entries, budget, tag)` in
  `include/foxburrow/file_publish.hpp`. **The log's retention calls that same function.** If 8.4 is built before
  2.3's D2, 8.4 builds that function exactly as D2 specifies and 2.3 then reuses it. The log needs one difference
  from the cache: the reaper's logging must not happen inside the log sink's lock. `reap_oldest_used` therefore
  returns the list of removed entries and logs nothing itself; each caller logs the result. WeightDiskCache logs its
  two existing lines from the returned list, unchanged in wording.
- Owned-files-only scan: `WeightDiskCache::scan_entries` (`:69-87`) matches its own prefix and extension so that it
  never deletes a neighbour's files. The log scanner follows the same rule (name pattern below) and never touches
  `acceptance-*.log`, `gpu_thermal.csv`, `plan_snapshots/` or any other file in `logs/`.
- Append-open helpers: `crash::open_crash_log` (`crash_context.hpp:83-86`, `O_WRONLY|O_CREAT|O_APPEND|O_CLOEXEC`)
  and the new segment open use the same flags. The segment open adds `O_EXCL` and a log line, so they share no code
  beyond the flags. Writing a helper for one `open(2)` call would add indirection without removing anything, so none
  is written.
- A second permanent crash file: `foxburrowd.crash.log` duplicates crash reports that now land in the segment through
  fd 2. It is **kept**, with its rationale rewritten, because it is the one record of crashes that outlives log
  retention, and it is tiny. It moves into the log directory, so that one setting governs all of the engine's logs.
- GiB-budget INI parse: `[caches] *_disk_cache_gib` (`config.cpp:1067-1086`, D3 helper `parse_disk_cache_gib`)
  uses "absent = off". The log budget cannot be off (a log with no history bound is the defect), so it uses a plain
  `get_or<int>` with default 8 and the same GiB-to-bytes conversion. The convention difference is deliberate, and
  the INI example documents it.
- Bot: nothing to unify (see Every reader).

#### Alternatives considered and why each lost
1. **spdlog `rotating_file_sink`** (the item's starting hint). It loses for five reasons, all in R1:
   - rename-failure truncation (silent loss) and a 100 ms sleep under the logging mutex;
   - shifted names, which defeat window tracking and run scoping;
   - stderr writers miss rotation, which leaves two logs;
   - no per-line flush by default;
   - "rotation on open" renames instead of starting a run file.

   Wrapping it would still need the dup2 and naming work, which is the whole of the custom sink.
2. **`daily_file_sink`**: rotates by time, not size (R2).
3. **External logrotate with copytruncate**: loses lines (R3). It needs per-host config outside the repository
   (a sysadmin item, as for carbohydrate's 7.7(d)). It checks size only when its timer fires, so a storm overshoots.
4. **logrotate rename + SIGHUP reopen**: possible only if the engine owns the path. It still needs a timer per host
   and a signal handler, and it has the same overshoot. The engine's own size check at each write is strictly better
   and needs nothing outside the repository.
5. **journald as the store**: rate-limit drops (R4), shared and capped storage, a different read tool, multi-line
   splitting, and no access for the SSH user on maltose. It also loses the testset's byte windows.
6. **Engine compression of closed segments (zstd)**:
   - Glucose's and sucrose's ZFS already compresses this text about 12x for free.
   - Readers would need `zstdcat`, and grep costs CPU on slower prod CPUs.
   - A reader holding an fd on a segment being replaced by its `.zst` would lose its place.

   The budget counts apparent bytes, which is what a reader pays, so compression would not change the
   history-to-read-cost ratio. Rejected. (Owner decision 4 covers maltose's filesystem.)
7. **Rename-the-current-file scheme** (write `foxburrowd.log`, rename it to a dated name at rotation). A reader of
   the path is fine, but the live file's name differs from its final name, so the reader module would need two
   names for one segment. The legacy regular file at that path also collides. Writing directly to the final name
   plus a symlink is simpler for every reader.

#### The design

##### 1. Files and names
- Directory: `[server] log_dir` (string, default `logs`, relative to the working directory, the same convention as
  `data/profiles` at `main.cpp:308`). The boot line prints the absolute path. The directory is created if missing
  (`create_directories`). Failing to create it or write to it is fatal at boot (below).
- Segment name: `foxburrowd-<RUN>-<SEQ>.log`.
  - `RUN` is the process start time in UTC, `YYYYmmddTHHMMSSZ`, taken once in `main`.
  - `SEQ` is a 4-digit decimal starting at `0001` and growing by one per rotation in this run.
  - If a run ever passed 9999 segments (2.5 TB at the default), the field widens: the reader parses it as an
    integer, not a fixed width.
  - UTC makes names sort strictly in time order across daylight-saving changes. Line times stay local, as today.
    Each segment's first line states the UTC offset so the two can be related (see 3).
- Regular expression owned by the engine and the reader alike: `^foxburrowd-(\d{8}T\d{6}Z)-(\d{4,})\.log$`. Files
  not matching it are never read as segments by the reader, never counted, and never deleted.
- Live pointer: `<log_dir>/foxburrowd.log` is a **relative** symlink to the live segment's file name, so it stays valid
  if the tree is moved.
  - It is retargeted atomically: `symlinkat(target, dirfd, ".foxburrowd.log.<pid>.tmp")`, then
    `renameat(".foxburrowd.log.<pid>.tmp", "foxburrowd.log")`.
  - A stale `.foxburrowd.log.<pid>.tmp` from a dead pid is removed at boot. The rule is the same as
    `weight_disk_cache.cpp:132-151`: kill(pid,0) fails with ESRCH.
- Crash log: `<log_dir>/foxburrowd.crash.log` (moved from the working directory). It is never rotated and never
  reaped. The comment at `crash_context.hpp:74-80` and `main.cpp:754-758` is rewritten: the reason is now that the
  file outlives log retention.
- Collision: the segment is opened with `O_EXCL`. EEXIST on `-0001` means two daemons started in the same second on
  one log directory, which is itself a fault. The process exits 2 with "log segment X already exists: another
  foxburrowd started in this second on this log directory". EEXIST on a later `SEQ` cannot happen within a run.

##### 2. `SegmentSink` (new `include/foxburrow/log_sink.hpp`, `src/log_sink.cpp`)
- Class `foxburrow::log::SegmentSink final : public spdlog::sinks::sink`. It derives from `sink` directly, not from
  `base_sink`, because `base_sink::log` is final and holds the lock across `sink_it_`. This class must release its
  lock before reaping and before logging about a rotation.
- Members:
  - `std::mutex mu_`;
  - `std::unique_ptr<spdlog::formatter> formatter_`;
  - `int dirfd_` (an `O_DIRECTORY|O_CLOEXEC` fd of log_dir, so every `*at()` call is immune to a cwd change);
  - `std::string run_`; `unsigned seq_`;
  - `std::uint64_t segment_bytes_` (bytes written to the live segment, counted, never `fstat`ed per line);
  - `std::uint64_t segment_cap_`; `std::uint64_t keep_bytes_`;
  - `std::atomic<std::uint64_t> lost_lines_`, `lost_bytes_`; `int last_errno_`;
  - `std::atomic<bool> reap_due_`.
- **The live segment's only descriptors are fds 1 and 2.** The sink writes with `::write(STDOUT_FILENO, ...)`, looping
  on short writes and EINTR. This keeps today's guarantee (one `write(2)` per line, in the kernel before the call
  returns, no user-space buffer to lose in a crash). Every raw writer to fd 2 rotates for free.
- `log(msg)`:
  1. Lock, then format into a local `memory_buf_t` with the one `formatter_`. The formatter is not thread-safe, and
     spdlog's own `base_sink` formats under its lock in the same way, so the cost is unchanged from today.
  2. If `segment_bytes_ > 0 && segment_bytes_ + size > segment_cap_`, call `rotate_locked_()`. One message is
     never split, so a segment can exceed the cap by at most one message.
  3. `write` the buffer. On success, `segment_bytes_ += size`. On failure (ENOSPC, EIO), `lost_lines_++`,
     `lost_bytes_ += size`, `last_errno_ = errno`.
  4. On the first success after a loss, write one line first (formatted directly, not through spdlog):
     `[log] N line(s), M bytes lost before this line: <strerror>`. Then the counters are reported and kept. They are
     cumulative and shown in status (see 6), so a loss is never silent.
  5. Unlock. If `reap_due_.exchange(false)`, call `reap_()`, which is outside the lock and may log.
- `flush()`: a no-op. Every line is already in the kernel. Durability against power loss is not promised today
  either; `fsync` per line would cost a disk round trip per line on prod.
- `rotate_locked_()`:
  1. `seq_ + 1`. `openat(dirfd_, name, O_WRONLY|O_CREAT|O_EXCL|O_APPEND|O_CLOEXEC, 0644)`.
  2. On failure: no rotation. The sink keeps writing to the current segment (it can still exceed the cap) and counts
     a rotation failure. The first line of each failed attempt says
     `[log] cannot open next segment X: <strerror>; writing on in Y`. Attempts are retried only when another cap's
     worth has been written, so a full disk does not cost an `openat` per line.

     This is not a silent fallback: the line is written, and status shows `rotation_failures`. The only alternative,
     dropping lines, is worse.
  3. Write the segment header (see 3) to the new fd. Then `dup2(newfd, 1)` and `dup2(newfd, 2)`, and close `newfd`.
  4. Retarget the symlink. If that fails, write a `[log] warning` line into the new segment and count it in status.
     The segment is still correct, and only `tail -F` users would lag.
  5. Write a footer to the *old* segment before the dup2 (step 3 is ordered after this): `[log] segment continues
     in <new name>`. Then `segment_bytes_ = header size` and `reap_due_ = true`.

  A concurrent raw `write(2)` on fd 2 by another thread lands wholly in the old or the new file (R6). Lines from
  libtorch or the crash handler are never torn by rotation.
- `reap_()`:
  1. Scan `dirfd_` for the pattern, excluding the live segment by name. The entries are path, bytes (`fstatat`
     `st_size`, apparent bytes) and mtime.
  2. Call `reap_oldest_used(entries, keep_bytes_ - live segment bytes, "log")`. It sorts by mtime, which for closed
     segments is their close time, oldest first.
  3. For each removed entry, `spdlog::info("[log] removed {} ({} MiB, oldest; kept {} MiB of {} MiB)")`.

  `unlink` of a large file can take milliseconds on ext4, which is why reaping runs outside the lock: no logging
  thread waits for it. Two threads cannot reap at once (the `exchange`). A reap that races a reader is safe because a
  reader holding an fd keeps the inode alive (the same reasoning as `weight_disk_cache.cpp:187-190`).
- Budget arithmetic:
  - `keep_bytes_ = log_keep_gib << 30`.
  - `segment_cap_ = keep_bytes_ / 32`, which is 256 MiB at the default.
  - **Why /32:** deletion then removes 1/32 (about 3%) of the history at a time, the history stays between 31/32 and
    32/32 of the budget, and the cap scales with the budget instead of being a second guessed number. 256 MiB greps in
    about 0.3 s from cache, which bounds the cost of "read the newest segment".
  - `log_keep_gib = 0` means no limit (the explicit "keep everything", as the caches use) and no reaping. The budget
    then gives no segment size, so the cap is the default budget's 256 MiB; the INI comment states this. Negative
    values are rejected by name at parse.
- Per-line cost against today: one `write(2)` per line, the same as now, plus an uncontended mutex. The old
  ansicolor sink also held a mutex. No regression on prod CPUs.

##### 3. Segment header and run identity
- The first line of every segment, written by the sink with the normal pattern:
  `[...] [info] [log] segment <SEQ> of run <RUN> pid=<pid> host=<hostname> exe=<path> exe_mtime=<UTC>
  utc_offset=<+hh:mm> previous=<name or none> log_keep_gib=<n> segment_cap_mib=<n>`.
- The binary carries no git hash. `plan_store.cpp:174` `compute_build_hash()` calls CUDA and reads
  `/proc/self/maps`, so it is unusable before CUDA initialises and too heavy for a per-segment header. The header
  therefore identifies the binary by `readlink /proc/self/exe` plus that file's mtime (one `stat`), which is what an
  operator needs to tell builds apart. No build value is invented. Design 2.3's D5 (`build_hash()` leaves the header)
  is unaffected.
- At boot, after opening `-0001`, one line reports the kept history: total bytes kept, the oldest segment's name, and
  so the time span covered. That makes "how many days do we keep" observable on every burrow without reading any file.
- Searching by run: `ls logs/foxburrowd-<RUN>-*` is one run. The current run is the symlink's `RUN`. Searching by time:
  segment names give start times in UTC, and lines carry full dates. The "cut to the last `Gpus: lane #0`" recipe is
  no longer needed. Memory `foxburrow-log-is-multi-run` is updated by the main session after the build (memory is
  not this design's to write).

##### 4. Boot order (`src/main.cpp`)
1. The env-var refusal stays first (`:270-291`). Its one line goes to the inherited stderr, which is the journal
   under the new unit. That is acceptable: the process exits 2 at once.
2. **The argv parse moves up** from `:801-841` to directly after the env check. It is pure (no library state). This
   gives `config_path` early.
3. `foxburrow::log::open(config_path, start_time)` reads `[server] log_dir` and `log_keep_gib` with a new
   `load_log_config(path)` in `config.cpp`. That function uses the same `parse_ini`/`find_section`/`get_or` path and
   a shared `parse_log_keys(section, ServerConfig&)` that `load_config_from_ini` also calls, so the keys are parsed in
   one place. Then:
   - **Legacy handling:** if `<log_dir>/foxburrowd.log` exists and is not a symlink, it is renamed with
     `renameat` to `foxburrowd-legacy-<its mtime UTC>.log`. That name is outside the segment pattern, so it is never
     reaped and never read as a segment. A warning is logged with its size. Rename is O(1), and a root-owned file can
     be renamed in a makefoxbot-owned directory without the sticky bit (glucose: `logs/` is `makefoxbot 755`). If
     the rename fails (EACCES on another host's layout), the daemon exits 2 with the reason: it never deletes it and
     never writes beside it.
   - Open `-0001`, write the header, `dup2` onto 1 and 2, retarget the symlink, and open the crash log in log_dir.
   - Build the logger: `spdlog::set_default_logger(std::make_shared<spdlog::logger>("", sink))`, then apply the
     pattern (moved here from `:303`) and the level. This happens before `main.cpp:915`, so the CUDA driver callback
     captures the new logger.
   - Any failure here (directory not creatable or not writable, open failure, dup2 failure) exits 2 with one
     stderr line. **There is no fallback to stdout.**
4. `main.cpp:759` (`open_crash_log("foxburrowd.crash.log")`) is replaced by the step above.
5. The rest is unchanged, except that `main.cpp:910` (`set_level`) is deleted. Step 3 already set the level from
   `load_log_config`, so the level is applied in one place, early enough that the boot lines honour it.
   `log_level`'s parse moves into the shared `parse_log_keys` along with the two new keys.
- Shutdown: nothing to do. The fds close at exit. Static-destruction writes to fd 2 still land in the segment.

##### 5. Settings (`include/foxburrow/config.hpp` `ServerConfig`, `src/config.cpp`)
- `std::string log_dir = "logs";`, `int log_keep_gib = 8;`, each with a comment.
- Validation by name: empty `log_dir` is rejected; `log_keep_gib < 0` is rejected.
- Not reloadable live: read once at start, the same as the disk caches (`plan-missed-items:2492-2493`).
- `conf/foxburrow.ini.example` `[server]`: both keys are documented, commented out, with their defaults. No burrow's
  INI needs a line, so the same behaviour holds everywhere by default.

##### 6. Status
- `status_snapshot_json` (`src/http_server.cpp:3608`) gains a `log` object: `dir` (absolute), `run`, `segment`,
  `segment_bytes`, `kept_bytes`, `keep_bytes`, `segments`, `lost_lines`, `lost_bytes`, `rotation_failures`,
  `symlink_failures`. The values are read from the sink's atomics. `kept_bytes`/`segments` come from the last reap
  scan, not a scan per status call.
- The bot ignores unknown status keys today (it reads named fields). This is additive and safe in any rollout order.

##### 7. The unit file (`conf/foxburrow.service.in`, and each host's installed unit)
- Delete the two `StandardOutput=append:`/`StandardError=append:` lines and their comment. The systemd default
  (journal) then receives only the few pre-sink lines (step 4.1) and any failure to open the log.
- Rewrite the WorkingDirectory comment to name the log directory.
- If a host keeps the old lines, the design still works: systemd opens the symlink's target (the previous run's last
  segment) and the pre-sink lines land there. That is harmless but mislabelled, so the unit change is part of every
  host's rollout (owner decision 3, because prod units are remote changes).

##### 8. The reader module `tools/testset/daemon_log.py` (replaces every reader's own code)
- `resolve(path)` accepts:
  - the symlink: the live segment's directory is the log directory;
  - a segment file;
  - a legacy or plain file such as `acceptance-*.log`, treated as a one-segment log with no successors.
- `Mark = (directory, segment_name, offset, fd)`. `mark(path)` opens the live segment through the symlink, keeps the
  fd open, and records `offset = fstat size`. Keeping the fd means the marked segment cannot vanish under the reader
  even if reaped.
- `read_since(mark) -> str`:
  1. Read the marked fd from the offset to its EOF.
  2. List segments matching the pattern, sorted by (RUN, int(SEQ)), whose sort key is greater than the mark's.
  3. Read each whole, in order, up to and including the current symlink target.

  If any segment between the mark's and the current one is **missing** (reaped), it raises `WindowLost` naming the
  missing segments: the window is invalid, loudly. A window that crosses a restart crosses runs. That is correct for
  the testset (it reads "everything appended since the mark") and is visible because the header lines are in the
  text.
- `current_run(path) -> str`: every segment of the symlink's RUN, concatenated. This is `window_verdict`'s input.
- CLI for shell scripts:
  - `python3 tools/testset/daemon_log.py mark [path]` prints a mark token `segment:offset`;
  - `... since <token> [path]` prints the text;
  - `... run [path]` prints the current run.

  The default path is `<repo>/logs/foxburrowd.log`, found relative to the module file, never from an env var.
- Converted callers (each loses its own copy):
  - `run_testset.py:573-606`: mark at start, `read_since` at end. `valid_log` becomes "no `WindowLost` and the window
    is non-empty". The inode check is deleted, because rotation is now normal.
  - `run_lifecycle.py:251-301` and `run_recovery.py:177-216`: the same, and their inode/size checks are deleted.
  - `warm_h2d.py` and `h3_modes_bench.py`: `log_size`/`restores_since`/`slice_since` are deleted and replaced by
    mark/read_since.
  - `tools/llm/burst_check.py:62-133`: the mark replaces the size and 4 KiB head check. The "ROTATED" message becomes
    the `WindowLost` message.
  - `tools/llm/workload_driver.py:602,679-681`: `--log` takes the path, and mark/read_since are used.
  - `tools/llm/block_test.sh:24,38`: `wc -l`/`tail -n +` are replaced by the CLI `mark`/`since`.
  - `bin/window_verdict.sh:6`: the default input becomes `daemon_log.py run`. An explicit file argument still works.
  - `scripts/audit/lib_common.sh:91-92` and the audit tests: `daemon_log` returns the default symlink path, and the
    `FOXBURROW_LOG` variable is deleted along with its mention in `scripts/audit/README.md:59` and the allow-list in
    `tests/test_14_1_ini_runtime.sh:6`.
- `bin/restart_burrow.sh` is deleted (dead, against the pkill rule, wrong config path, bypasses systemd). Its
  references in `docs/redesign/BURROW_ENGINE_PLAN.md:72` get a one-line note that the burrow is restarted with
  `systemctl restart foxburrow`.

##### 9. What happens at each edge
- Reader holding an offset at rotation: the old segment is never renamed or truncated, so the offset stays valid.
  The module continues into the next segment by name.
- A crash mid-line: at most the one `write(2)` in progress is affected, the same as today.
- A crash mid-rotation:
  - before the dup2, the new empty or header-only segment exists and the old one is complete;
  - after it, the symlink may still name the old segment until the next start, whose boot retargets it.

  The reader sorts by name, not by the symlink, except to find the end. If the symlink lags, the module reads up to
  the newest segment of the newest run. The design specifies this: the end is the greatest segment by sort key, and
  the symlink is only the default entry point.
- Disk full: lines are counted as lost and reported when writing works again, and reaping still frees old segments.
  The engine never deletes anything outside its pattern.
- Clock stepping backwards: names come from the start time and a sequence, not from the clock at rotation, so the
  order within a run is unaffected. Across runs, a start after a backwards step could sort before the previous run.
  Reaping uses mtime and might then delete the newer run's closed segment first. This is accepted: chrony runs on
  every host (`/etc/logrotate.d/chrony` exists on glucose), and the effect is bounded to one segment.
- Multi-threaded logging: one mutex around rotate+write. Raw fd-2 writers do not take it, and dup2 atomicity covers
  them (R6).

#### Step-by-step implementation plan
1. `config.hpp`/`config.cpp`: add `log_dir` and `log_keep_gib`, the shared `parse_log_keys`, and
   `load_log_config(path)`, with validation by name. Document them in `conf/foxburrow.ini.example`.
2. `file_publish.hpp`/`.cpp`: `reap_oldest_used(entries, budget, tag) -> std::vector<Entry>` (removed entries), as
   design 2.3 D2 defines it but returning instead of logging. Convert `WeightDiskCache::reap` to call it and log the
   same two lines. If 2.3 has already built it, change only its return or logging as described.
3. `log_sink.hpp`/`log_sink.cpp`: `SegmentSink` and `foxburrow::log::open(...)`, `status_json()`. Each item is in
   section 2 (names, rotation, symlink, legacy rename, header, reap, loss counters).
4. `main.cpp`:
   - move the argv parse up;
   - call `log::open` after the env check;
   - delete `:303` (the pattern moves into `log::open`), `:759` (crash-log open moves) and `:910` (the level is set
     once in `log::open`);
   - rewrite the crash-log comments at `:754-758` and `crash_context.hpp:74-80`.
5. `http_server.cpp:3608`: the `log` status object.
6. `conf/foxburrow.service.in`: delete the append lines and rewrite the comments.
7. `tools/testset/daemon_log.py` and the conversions of section 8. Delete `bin/restart_burrow.sh` and the audit
   env var.
8. Docs: `docs/OPERATIONS.md:31-37` "Live log" column becomes `<dir>/logs/foxburrowd.log (symlink to the live
   segment)`, plus a paragraph on segments, runs and the budget. `tools/testset/README.md`'s log-window text is
   updated.
9. Commit each step as written (repository rules). There is one build at the end, then the tests below, then an
   adversarial audit of the diff.
10. Glucose's installed unit: remove the append lines (a local change, authorized), `daemon-reload`, restart.
    Prod hosts: owner decisions 1-3.

#### Tests (glucose only; each proves one point, seconds to minutes)
- T1, boot (about 1 min, the ordinary restart after the build):
  - expected: `logs/foxburrowd.log` is a symlink to `foxburrowd-<RUN>-0001.log`;
  - the old 27.6 GB file is renamed to `foxburrowd-legacy-<mtime>.log` with a warning line;
  - the header line is present;
  - `/proc/<pid>/fd/1` and `fd/2` point at the segment;
  - `GET /api/v1/status` shows `log.run`, `segment`, and `lost_lines 0`.
- T2, rotation under load, with a small budget (about 2 min):
  - setup: a test INI copy with `log_keep_gib = 1` (32 MiB segments) and `log_level = debug`; run
    `tools/testset/run_testset.py --config tools/testset/<an existing short ini> --filter upscale` (10 jobs);
  - expected: several segments; each closed one ends with "continues in" and is at most cap + one message; the next
    begins with a header naming the previous; the run passes with a valid window spanning rotations;
  - restore the INI afterwards and restart.
- T3, reaping: in the same run, once more than 32 segments exist, the oldest are removed with `[log] removed` lines.
  Total apparent bytes of pattern files are at most the budget plus one segment. The legacy file, `acceptance-*.log`,
  `gpu_thermal.csv` and `plan_snapshots/` are untouched (`ls -la` before and after).
- T4, stderr rotates: a libtorch `[W ...]` warning appears in the live segment after a rotation, checked with
  `grep -c '^\[W'` across segments. If none occurs naturally, use the crash path below.
- T5, lost window is loud: mark, then delete by hand (`rm` of one literal segment path) a segment after the mark on
  the test copy. `daemon_log.py since` raises `WindowLost` naming it.
- T6, crash report placement: read from the next natural crash, never injected (no fault injection on serving
  burrows; glucose serves prod traffic). Instead, `foxburrowd --config <ini with an invalid key>` run by hand in the
  scratchpad copy exits 2, and its config error is in a new run's segment, not in the journal.
  `journalctl -u foxburrow` shows only pre-sink lines.
- T7, no hot-path cost: compare per-stage timing lines of the T2 run with the previous testset run of the same
  filter. Expected: no difference beyond run-to-run noise. The sink does one `write(2)` per line, as before.
- At the end, the canonical testset runs once (the milestone run). Its window spans at least one rotation at the
  default budget only if the run writes more than 256 MiB. That is not required; T2 proved the crossing.

#### Risks
- **Legacy rename on a prod host fails** (different ownership or sticky directory): the daemon refuses to start, with
  the reason in the journal. Prevented by owner decision 1's operator step, done before the new binary starts.
  Detected at once (the burrow does not come up; prod redirects traffic).
- **Old unit left on a host**: the pre-sink lines append to the previous run's last segment. Harmless, and listed in
  the rollout.
- **Tools outside the repository** reading the old path (memory snippets, ad-hoc `grep` of `logs/foxburrowd.log`):
  the symlink keeps them working for the live segment. Whole-history greps now need `logs/foxburrowd-*.log`. The
  memory note update covers agents.
- **Disk**: on glucose (93% full) the budget is bounded at 8 GiB apparent, which is less than 1 GiB on disk at zstd-3.
  The 27.6 GB legacy file remains until decision 1.
- **History shorter than wanted**: at maltose's 385 MB/day, 8 GiB keeps about 21 days, and glucose keeps 17-50 days.
  The boot line reports the span, so a burrow whose span is short is visible. Decision 2 is the knob.
- **A segment open failing repeatedly** (EMFILE, permissions changed underneath): the sink writes on in the old
  segment, with a line and a status counter each cap's worth. That is never silent.

#### Owner decisions
1. **The existing huge files on the prod burrows** (maltose 39.9 GB, sucrose and carbohydrate unmeasured) and
   glucose's 27.6 GB.
   - The engine only renames the file to `foxburrowd-legacy-<mtime>.log`, outside the budget, so nothing is lost
     and nothing is reaped. The operator step per host, done by hand while the old daemon still runs or just before
     the new one starts: `mv logs/foxburrowd.log logs/foxburrowd-legacy-$(date -u +%Y%m%dT%H%M%SZ).log`.
   - The question is what then happens to that file: (a) delete it; (b) keep its last N GB (`tail -c`) and delete the
     rest; (c) compress it with `zstd -19 --rm` at idle priority (`nice -n19 ionice -c3`); (d) keep it as is.
   - **Recommended: (b) with N = the last 14 days' worth (about 5.4 GB on maltose), then (c) on that tail.** The
     older content is the multi-run, undated part the plan already closed as unrecoverable
     (`plan-missed-items:521-524`). Its reading cost is the stated problem.
   - Every step is a remote change, done only on the owner's order.
2. **`log_keep_gib` default.** Recommended **8** on every burrow, with no INI line anywhere: about 21 days on
   maltose's measured rate and 17-50 on glucose's, with 256 MiB segments. The alternative is 16, for about 6 weeks
   on maltose.
3. **Removing the `append:` lines from prod units** (a remote change). Recommended: yes, in the same rollout as the
   binary, staggered glucose -> sucrose -> maltose (memory `prod-ops-directives`).
4. **Maltose's filesystem compression.** If maltose's `/usr/foxburrow` is not on a compressing filesystem, the 8 GiB
   budget costs 8 GiB of disk there. Recommended: no engine compression (alternative 6). The main session should
   read `findmnt -T /usr/foxburrow` on maltose (read-only) before decision 2, and if the disk is tight choose a
   smaller budget rather than compression.

## DESIGN 9.1: the unified loader (one Model<> materialise, LoadSpec and LoadRecipe, the six caches removed)

### Design: the unified loader (action plan 9.1, list A.1), 2026-12-18

This design includes searching every bit of code for duplication and correcting it.

Status: COMPLETE (design only; nothing in it is implemented). Engine HEAD 47ec6422. It depends on DESIGN 3.1-3.4
(readiness) steps E1 and E3 being written first; section D.7 says exactly what it takes from them and the one
field it adds to E1.

#### Summary

- Today ten classes each write their own device load: `ComponentModel` (24 call sites through 20 function-static
  `ComponentStore` instances), `VaeModel`, `UpscalerModel`, `BgremoverModel`, `EmbedderModel`,
  `TextEmbedderModel`, `TaggerModel`, `ClipModel<L/G>`, `UnetModel`. Beside them sit six process-singleton caches
  (`global_*_cache()`, function statics) with five copies of the same disk listing, pin set, `is_warm`,
  "find my prepared master in the plan" loop and `pin_model`, and the tagger's seat records in a function static.
- The ten device loads agree on the skeleton and disagree on the details, and three of the disagreements are
  defects: the upscaler and the tagger publish no writer fence; the card's eviction weight differs from the host's
  for every `ComponentModel` and every auxiliary model (only `VaeModel` asks `evict_priority()` on the card); the
  VAE, CLIP and UNet feed the PCIe bandwidth ledger build-inclusive times that `ComponentModel` documents as wrong.
- The design makes `Model<Module>` (model_base.hpp) THE loader: one `materialise` written once, driven by a typed
  `LoadSpec` and a `LoadRecipe<Module>` whose hooks exist only where kinds truly differ (master production, module
  shape, pour, per-card finish, a card-capability check). Every subclass above is deleted; `ComponentStore`, the six
  caches and their singletons are deleted; one set of free functions (`model_loader.hpp`) is the door.
- Files come only from the readiness registry (a Ready `ModelEntry`: its sha256 is the identity, no hashing on the
  job path); policy pins live on `Gpu`; the tagger seat keeps its own state machine and moves its records into `Gpu`.

#### What the code does today

##### The shared core that already exists (kept, generalised)

- `include/foxburrow/model_base.hpp`
  - `DeviceCopy` `:105-257`: module, resident bytes, Form Full/Streamed, ledger token, mutation guard, applied LoRA
    signature, weight-tear stamp, `fresh`, handoff lease.
  - `ModelBase` `:266-430`: identity (`ContentKey`), `host_bytes()`, `evict_priority()` `:310` (added 12-18),
    `streamed()`, `plan_master()`, `needs_private_copy()`, `for_each_host_alloc`, the five device-residency virtuals,
    warmth (`touch`, `access_count`, `idle_s`).
  - `HostOnlyModel` `:447-462`: masters with no device copy.
  - `Model<Module>` `:636-1056`: copies per `ResidencySlot{card, lane}`, `copy_on` with per-slot single flight
    (`ensure_locked_` `:949-1032`, `loading_` set + `loading_cv_`), stale-token re-materialise (`:988-998`),
    `drop_copy` / `drop_copy_slot_idx` that decline while loading, handed off or adopted (`:680-694`, `:816-842`),
    `install_master_once` (`:743-752`, lock order `master_build_mu_ -> master_mu_`), `try_copy_on`, `copies_on`.
    `materialise(Gpu&)` is pure virtual (`:854`): each subclass writes it.
- `include/foxburrow/model_cache.hpp` / `src/model_cache.cpp`: `ModelPool` (per-key single-flight
  `get_or_produce` / `get_or_prepare` with `Preparation` funding `:144-150`, `:311-330`; host domain ledger;
  `evict_to_fit_`, `emergency_release`, `reap_dead`, `trim_to_budget`; `producing`, `producing_keys`; wanted lookup;
  on_insert/on_evict) and `ModelCache` (`system()` singleton, `pool_for(ModelType)`, `evict_priority_for` `:982-987`,
  `find`). `ModelBase::evict_priority()` `src/model_cache.cpp:990-992` returns the type's figure.
- `include/foxburrow/residency.hpp:59-99` `ComponentTenancy` (label, family STRING, subkind STRING, tenant,
  payload, copy_lane, bytes, evict_priority, pinned_by_policy, unload hook returning "bytes gone").

##### The ten device loaders (each one's own `materialise`)

| Loader (file:line) | Master: produced how | Identity (ContentKey) | Device pour | Row (`register_model`) |
|---|---|---|---|---|
| `ComponentModel` `component_model.hpp:77-646`, materialise `:210-564` | caller's `HostFn` (read from file, streamed) or D2H capture of the cold `LoadFn` result when a `BuildFn` is given (`:406-410`); else none | `ComponentStore::key_for` `:868-884`: caller's `ComponentPayloadHash`, else `content_tag(src)` (a job-path hash), + dtype + subkind string; ref subkind `Unknown` | `builder_` + `restore_module_from_host` (restore path) or the caller's `LoadFn` | family/subkind strings from the caller, tenant `component_tenant + ":payload=hex" + lane`, `evict_priority_` from the CALLER (H3 0.4/0.5/0.35, others 1.0), `drop_copy_slot_idx` |
| `VaeModel` `vae_cache.cpp:103-235` | given (`prepared`, the funded inference-dtype bag) | `vae_residency_payload` `:31-36` over checkpoint vae_payload / `component_payload` / `content_tag()+":vae"` (`:265-274`) + streamed variant `:39-42` | streamed bind to meta + `stream_host`, or `load_module_from_weights` | family "vae", `evict_priority()` (the ONLY aux loader that asks it), writer fence, `drop_copy_slot_idx` |
| `UpscalerModel` `upscaler_cache.cpp:32-203` | `produce_host_master(Preparation&)` `:52-102`: `.pth` geometry inspect, one funded peak, fp16 channels-last slab | `payload_hash_of(file_content_identity(path).sha256 + ":rrdbnet:fp16:channels-last")` `:281-283` (not `component_representation_hash`) | `load_into` `:142-157` | family "upscaler", NO writer fence, NO evict_priority (1.0 on the card), `pinned_by_policy` predicate, `drop_copy_idx` |
| `BgremoverModel` `bgremover_cache.cpp:31-147` | `produce_host_master` `:50-79` (safetensors `materialize_ready` to dtype) | `component_representation_hash(payload_hash_of(content_tag()), dtype, "birefnet")` `:238` | `restore_module_from_host` | family "bgremover", fence, no evict_priority, pin predicate, `drop_copy_idx` |
| `EmbedderModel` `embedder_cache.cpp:39-125` | `produce_host_master` `:48-76` + encoder identity digest | same formula, "gemma4_vision" `:246` | restore | family "embedder", fence, no evict_priority, pin predicate |
| `TextEmbedderModel` `text_embedder.cpp:183-317` | `produce_host_master` `:201-258`: tokenizer sidecar, INT8 ConvRot detection, identity | same formula, int8 or bf16 tag `:526-528` | restore + `hold_int8_transposed` finish; int8-tensor-core card check `:268-269` | family "embedder" (SAME string as the vision tower), fence, pin predicate |
| `TaggerModel` `tagger_cache.cpp:292-344` | in the constructor: blueprint (PILOT2 / JTP-3 / Hydra 3.5) built from the file, parameters retained as master | `payload_hash_of(content_tag + ":" + tags.json sha)` `:367-368` | `Tagger::restore` | family "tagger", NO writer fence, `ComponentLoadScope(LOAD_CHECKPOINT, stage_model_or(label))` `:319` (wrong stage kind), `drop_copy_idx` |
| `ClipModel<L/G>` `sdxl_components.cpp:75-180` | given (checkpoint slice) | checkpoint component payload (+ streamed variant) | streamed bind or `load_module_from_weights` | family "sdxl", fence, caller's evict_priority (bake 0.10) |
| `UnetModel` `sdxl_components.cpp:1015-1175` | given (representation) or block manifest | `unet_content_key` (payload + bake sig + dtype) | own fill (`begin_weight_fill`, `load_into`), fp8 expand finish on non-fp8 cards | family "sdxl", fence, caller's evict_priority |

Also `Model<>` subclasses that are not device loaders: `PreparedFileModel` `src/safetensors.cpp:54-67` derives
`Model<SafetensorsFile>` and throws in `materialise` (a second spelling of `HostOnlyModel`); `LoraMasterModel`,
`PreparedLoraFactors`, the `HostOnlyModel` family (`SdxlCheckpointModel`, `PreparedMossWeights`,
`PreparedAnimaWeights`, `KvHostSegment`, `LtxPreparedTextModel`, `LtxPreparedImageModel`, `AnimaBoxModel`,
`AnimaImageModel`) are host masters and stay as they are.

##### The six caches around the auxiliary loaders (process singletons, function statics)

`global_vae_cache` `vae_cache.cpp:330`, `global_upscaler_cache` `upscaler_cache.cpp:382`,
`global_bgremover_cache` `bgremover_cache.cpp:322`, `global_embedder_cache` `embedder_cache.cpp:303`,
`global_text_embedder_cache` `text_embedder.cpp:588`, `global_tagger_cache` `tagger_cache.cpp:467`. Each holds:

- file discovery: `set_dirs`/`dirs`/`available_names`/`resolve` (walks the directory on every call, no hash):
  `upscaler_cache.cpp:219-254`, `tagger_cache.cpp:210-290`, `bgremover_cache.cpp:157-199`,
  `embedder_cache.cpp:133-219`, `text_embedder.cpp:324-500`;
- the empty-name default, three different rules: "RealESRGAN_x2plus" else first (`upscaler_cache.cpp:260-265`),
  "JTP-3" else first (`tagger_cache.cpp:357-362`), first (bgremover, embedder, text embedder);
- `prepare(name)`: resolve, identity, `pool_for(type).get_or_produce/get_or_prepare`;
- `is_warm(name)`: four of them read `prepared_keys_` (the key last prepared, so a name never prepared since boot is
  cold), the upscaler's re-derives the key from `known_file_content_identity` (`:297-320`);
- `get(name, device)`: the same loop over `StageResourcePlanScope::current()->prepared_models`
  (`bgremover_cache.cpp:276-288`, `embedder_cache.cpp:276-286`, `text_embedder.cpp:561-571`,
  `tagger_cache.cpp:424-440`, `upscaler_cache.cpp:322-346`, which instead FALLS BACK to `prepare()` outside a plan
  scope: a silent cold disk read on a GPU thread);
- pins: a `pinned_` set of "name|device", `pin_model` (insert, then walk the residency snapshot matching
  `family == "<string>" && label == name`), `is_pinned`, and a pin predicate captured into each master;
- `VAECache` instead holds `key_index_` (a pointer-identity index for `has_entry`) and the `[vae]` dtypes.

Unused today: `UpscalerCache::has`, `UpscalerCache::get`, `BgremoverCache::bytes_on_device`,
`TaggerCache::bytes_on_device`, `is_pinned` of upscaler/bgremover/embedder/text embedder outside their own pin
predicates, and the whole of `include/foxburrow/device_module_cache.hpp` (382 lines, included by nothing).

##### The tagger's seat

`Gpu` holds the seat state machine (`TaggerSeat` `gpu.hpp:294`, `claim_tagger_seat` `:327`, guarded by
`stage_claim_mu_` `:1063`). `src/tagger_cache.cpp` holds the rest: `SeatRecord` `:754-761` in the function static
`seat_records()` `:768-771` under `seat_mutex` `:762`; `failed_sizings` `:776`; `tagger_seat_budget` `:822-944`
(sweeps every token grid through `shared_model_plans`); `tagger_seat_plan`, `tagger_seat_sized_for`;
`load_seated_tagger` `:958-1035` (copy_on under the seat's execution scope, one largest forward, then
`loaded = true`); `unload_seated_tagger` `:1044-1093` (matches rows by `family == "tagger" && label == name`,
releases the policy pin, `unload_model`, re-pins on decline; a namespace-static `decline_said` map);
`release_tagger_seats` `:813-820` called from main's teardown. `SchedulerDriver::size_tagger_seat` /
`seat_taggers` (`scheduler_driver.cpp:1817-2140`) call `global_tagger_cache().prepare(card.tagger_model())`.

##### Plan hooks

Every auxiliary kind already plans through ONE function, `shared_model_plans` (`stage_resource_plan.hpp:395`,
`src/stage_resource_plan.cpp:280`): `upscaler_resource_plans` `upscaler_cache.cpp:387-470`,
`bgremover_resource_plan` `bgremover_resource_plan.cpp:19`, `embedder_resource_plan` `embedder_cache.cpp:157-192`,
`text_embedder_resource_plan` `text_embedder.cpp:415-478`, `tagger_grid_plan` `tagger_cache.cpp:716-735`. They read
the master through `ModelBase::plan_master()` / `Model<>::master()`. Nothing to unify there; the hooks keep their
signatures and lose their `dynamic_pointer_cast<XxxModel>`.

##### Readiness and advertising

Covered in DESIGN 3.1-3.4 ("Engine: how a file becomes usable", duplication table rows 3-9): the five
`available_names()` listings and the VAE `content_tag` feed `build_ops_advertisement`, `ws_push_inventory`,
`model_groups_for`, `/taggers` `/bgremovers` `/upscalers` (`http_server.cpp:8074-8140`), `embed_local.cpp:19`,
`http_server.cpp:555`, `:1516`, `:1542`, `:1949`, `:6233`, `dispatcher.cpp:2334-2340`, `:3312`, `:3729-3747`.
That design moves all of them onto registry kinds and `ReadyInventory`.

##### Error handling and threads today

- `prepare()` runs on CPU preparation lanes (the `*_load` prep stages in `job.cpp` and `stage_decomposers.cpp`) and,
  for taggers, on the tagger lane / a startup `std::async` (`scheduler_driver.cpp:1996-2000`); each throws
  `std::logic_error` inside a GPU execution scope. Disk reads are bounded by `model_loader_gate` (explicitly in the
  upscaler `:289`; through `ModelSource::read` -> `safetensors.cpp:178` for the others).
- `materialise` runs on the GPU runner thread holding the stage claim, or on the tagger lane thread
  (`load_seated_tagger`). A throw rolls back the slot (`model_base.hpp:1015-1022`).
- `Dispatcher::warm_pinned_models` (`dispatcher.cpp:296-345`) swallows every listing failure with
  `try { ... } catch (...) {}` (`:302-307`): a silent fallback.

##### Callers, and what each needs

| Caller (file:line) | Needs |
|---|---|
| `sdxl_component_owner.cpp:637`, `:641` (`get` / `get_embedded`) | VAE device copy (module, token, label) from a prepared bag |
| `dispatcher.cpp:702` (`has_entry`) | "is this VAE resident on card X" for the handoff picker |
| `dispatcher.cpp:1127`, `main.cpp:1718` | the `[vae]` dtypes |
| `upscale_op.cpp:42`, `sdxl_helpers.cpp:107`, `anima_pipeline.cpp:1553`, `moss_pipeline.cpp:2412` (`get_slot`) | RRDB net + token + tenant on a card, from the stage's prepared master |
| `stage_decomposers.cpp:332`, `:356`, `:370`; `job.cpp:1045`, `:1051` | upscaler `prepare`, `is_warm` |
| `image_ops.cpp:31`, `:58`; `job.cpp:540`, `:709` | tagger / bgremover / tower / text embedder device copy from the plan |
| `job.cpp:393`, `:399`, `:455`, `:461`, `:573`, `:595`, `:946`, `:955` | `is_warm` + `prepare` per kind |
| `scheduler_driver.cpp:1821`, `:1940`, `:1996`, `:2134` | tagger `prepare` for the seat |
| `dispatcher.cpp:160-238` | `set_dirs`, listings, per-card `pin_model` routing |
| `dispatcher.cpp:296-345`, `:357-380` | warm pinned/preload aux sources, `pinned_taggers` |
| `http_server.cpp:8078-8140` | lists + `is_pinned` + `resident_bytes_for("<family string>")` |
| 24 `*_cache().get(...)` sites (anima 2, diffusion_text_model 1, flux2 2, image_ops 2, job 2, ltx 5, h3 4, moss 3, sdxl_component_owner 1, zimage 2) | `ComponentStore::get` / `resident_copy` / `drop` |

#### Owner rulings that bind this item

- 12-16 (transcript chunk008 :2400; `plan-builds-loader-2026-12-16.md` item 2): "The seven loaders not on the shared
  loader > For the sake of minimizing tech debt, they should be unified to one resource that does all the work. THE
  RESOURCE MUST BE BUILT TO BE THE FULLY FEATURED, COMPLETE AND PERFECT, BEST VERSION OF ALL EXISTING LOADERS." 2c:
  "move all seven outliers onto it, and move the families already on ComponentModel too, so exactly one loader
  remains." The 2a table lists the features to carry: host-master capture (D2H), VMM tenancy, evict priority,
  streaming and prefetch depth, keep sets, load billing (ComponentLoadScope), LoRA paths, refresh_loader; LoRA bake
  and per-architecture fp8 (SDXL); the upscaler's per-card PinPredicate and its Preparation-funded master; the
  tagger seat and its standing reservation.
- 12-18 (plan, "Priorities"): "Unified loader (list A.1): agreed and important, LOW on the to-do list. Designed
  together with the readiness system above (one identity and one state per file)." Item 3: "that item is how a ready
  file is LOADED; this one is how a file BECOMES ready ... They share the registry's identity of a file (its content
  hash)".
- 12-18 (plan 6.7): "the tagger cache's function static CLOSED as its own item: the four other caches are the same
  singleton, and all six go with the unified loader (9.1)".
- 12-18 (plan 6.15): eviction weights: "one function, `ModelCache::policy_for` ... (owner 12-18: 'these sound like
  reasonable defaults that should be written into the code')"; "the weight is asked of the model
  (`ModelBase::evict_priority()`)".
- REQUIREMENTS 40 (tagger): "Its weights and workspace are loaded on startup for every card marked tagging"; "It
  must still be aware of the memory being used by the tagger, and it must be aware that it can never have it";
  "We will not ship shit temporary fixes."
- REQUIREMENTS 9 (one authoritative accounting), 13 (no host-wide serialisation), 14 (ownership through async), 15
  (reuse by exact contents), 16 (no disk rereads), 17 (cold disk loading must not occupy a GPU lane), 26 (replace
  obsolete code completely).
- Memory: `research-fully-reuse-existing` ("PREFER TO REDESIGN SOMETHING THAT MULTIPLE THINGS CAN USE"; 12-09:
  "generally abstracted functions on existing classes. Avoid creating new classes"), `remove-unused-functions`,
  `never-fall-back-silently`, `no-guessed-sizes-in-admission`, `retention-doctrine-no-ordered-pins` (policy pins
  only on utility cards and taggers), `tagger-is-its-own-entity`, `no-waiting-after-acceptance`.

#### Research

| Source | What it gives this design |
|---|---|
| NVIDIA Triton, Model Management: https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_management.html | One repository, one load/unload path for every backend; a model that fails to load is "UNAVAILABLE" and gets no traffic; a reload that fails leaves the current version serving; unload lets in-flight requests finish while new ones fail. Taken: one door for every kind; a failed materialise publishes nothing (already `ensure_locked_`'s rollback); drop declines while a holder is in flight (already `drop_copy`). Not taken: Triton's polling of the repository; files are found by the readiness registry. |
| ComfyUI `comfy/model_management.py`: https://raw.githubusercontent.com/comfyanonymous/ComfyUI/master/comfy/model_management.py | ONE `LoadedModel` wrapper and one `load_models_gpu` / `free_memory` for every model type (UNet, CLIP, VAE, upscalers, ControlNets), victims chosen in one place by one key (offloaded memory, refcount, size). Confirms the shape: a single loaded-model record type whose weight in eviction is one figure, not one per caller. Where it differs (it measures free VRAM with the driver; it adds a 1.1x margin) our requirements win: bytes come from the arena's own accounting and the plan (REQUIREMENTS 8, 9). |
| llama.cpp server router mode (`--models-max`, LRU unload): https://deepwiki.com/ggml-org/llama.cpp/6.3-router-mode-and-model-management and issue https://github.com/ggml-org/llama.cpp/issues/20137 | A recent single-door model manager; the issue reports concurrent requests bypassing the cap because the LRU unload runs outside the mutex. Lesson kept: the check and the commit must be one step (our per-slot latch and the pool's per-key latch already are; the design keeps every check-then-act inside them and adds none outside). |
| vLLM sleep mode: https://docs.vllm.ai/en/latest/features/sleep_mode/ | Level 1 offloads weights to host RAM and wakes the same model by an H2D restore. Same idea as our host master + `restore_module_from_host`: a VRAM eviction costs an H2D, not a disk read. Confirms making the host master the normal source of every device load (today four families still cold-load through `LoadFn`). |
| TorchServe Management API: https://docs.pytorch.org/serve/management_api.html | Register / scale / unregister per model through one API over one model store. Supports a single typed door; nothing more taken (its workers are processes). |
| PipeSwitch (OSDI '20): https://www.usenix.org/conference/osdi20/presentation/bai | Splits a model switch into cleaning, initialisation, memory allocation and PCIe transmission, and pipelines transmission. Taken: the loader times build, allocation and transfer separately and feeds only the transfer to the bandwidth ledger (`ComponentModel`'s restore path already does; VAE, CLIP, UNet do not). |
| Clockwork (OSDI '20): https://www.usenix.org/conference/osdi20/presentation/gujarati | Predictability from owning all GPU memory and preloading weights into host RAM; workspace precomputed. Supports: one loader that always charges the arena under one tenant and lifetime, and plans computed from shapes (already `shared_model_plans`). |
| ServerlessLLM (OSDI '24): https://www.usenix.org/conference/osdi24/presentation/fu | Multi-tier checkpoint loading with a cost model per tier. Supports pricing reloads from the tier the master is in (host hit = H2D only), which is REQUIREMENTS 3; the loader's job is to report the tier honestly (`freshly_materialised`, the restore log line, the broker sample). |

Where they disagree with the requirements: Triton and llama.cpp load on demand from a repository; here a job never
waits for a file (readiness design E5) and VRAM is never prewarmed speculatively (REQUIREMENTS 17), so the door
loads only for a committed stage or the tagger seat.

#### The duplication search

Searched: every `public Model<`, `public HostOnlyModel`, `public ModelBase` (src, include); every
`register_model(`; every `ComponentStore<`; every `global_*_cache()`; every `available_names`, `resolve`,
`pin_model`, `is_pinned`, `is_warm`, `prepared_keys_`, `bytes_on_device`; every `family == "` on residency rows;
every `evict_priority` argument; every `component_tenant(`; every `publish_writer_fence`; every
`broker_instance().add_switch_sample`; every `ComponentLoadScope(`; every `model_loader_gate()`. Bot repository:
no loader code (it sees only the advertised lists, which DESIGN 3.1-3.4 covers).

| # | Duplicate (file:line) | Design |
|---|---|---|
| 1 | Ten `materialise` bodies (table above) | ONE `Model<Module>::materialise` (D.2); subclasses deleted |
| 2 | Six singleton caches + their listings, `resolve`, empty-name defaults | DELETED; registry kinds (readiness E1) + `ModelRegistry::default_ready(kind)` (D.7) |
| 3 | Five `pinned_` sets, pin predicates, `pin_model` loops, `is_pinned`; dispatcher's per-card routing `dispatcher.cpp:197-238` | ONE `Gpu::policy_pinned(label)` (D.5) |
| 4 | Five `is_warm` (`prepared_keys_` x4, `known_file_content_identity` x1) | ONE `prepared_is_warm(const LoadRequest&)` (D.4) |
| 5 | Six "find the prepared master in the plan" loops (+ the upscaler's silent `prepare()` fallback) | ONE `prepared_from_plan(ModelSubkind, label)` that throws when absent (D.4) |
| 6 | Five `produce_host_master` bodies that walk a module's parameters and `materialize_ready` each tensor (`bgremover_cache.cpp:64-77`, `embedder_cache.cpp:57-66`, `text_embedder.cpp:223-236`, `tagger_cache.cpp:296-306`, `component_model.hpp:59-74` `capture_file_to_host`) | ONE `master_from_file(const SafetensorsFile&, Module& shape, dtype rule)` in `weights.hpp`, beside `capture_module_to_host`; `capture_file_to_host` folds into it |
| 7 | 20 function-static `ComponentStore` instances (`flux2_pipeline.cpp:124-140`, `minimax_h3_pipeline.cpp:59-69`, `ltx_pipeline.cpp:391-408`, `moss_pipeline.cpp:1569-1571`, `anima_pipeline.cpp:278-284`, `zimage_pipeline.cpp:170-220`) existing only to remember a subkind string | DELETED; the subkind is typed in the key (`ModelSubkind`), so `find` needs no memory (D.4) |
| 8 | Three tenant formulas (`component_model.hpp:259-260`, `vae_cache.cpp:176-178` / `sdxl_components.cpp:103-105` / `:1037-1039`, aux `component_tenant(label, "x")`) and the upscaler slot re-deriving its tenant (`upscaler_cache.cpp:345`) | ONE formula in `materialise`; `DeviceCopy::tenant()` carries it to every reader |
| 9 | Three unload hooks (`drop_copy_idx` vs `drop_copy_slot_idx`) | ONE: `drop_copy_slot_idx(idx, copy_lane)` (lane -1 is the shared copy) |
| 10 | Two eviction weights per model: host `evict_priority()` vs card `re.evict_priority` (caller's figure in `ComponentModel` and SDXL; absent, so 1.0, in five aux loaders) | ONE: the row takes `evict_priority()` (D.6); `ComponentStore::get`'s `evict_priority` parameter and the H3 literals deleted |
| 11 | Broker bandwidth samples: restore-only pure H2D (`component_model.hpp:496-503`) vs build-inclusive (`vae_cache.cpp:192-200`, `sdxl_components.cpp:132-140`, `:1129-1137`) | ONE sample, transfer time only (D.2 step 8) |
| 12 | `ComponentLoadScope` kinds: substring inference on the subkind (`component_model.hpp:276-279`), `LOAD_CHECKPOINT` for the tagger, `stage_model_or(label)` in four (the VAE's comment `vae_cache.cpp:154-158` says LOAD rows name the component) | ONE typed `StageKind` per `LoadSpec`, label direct |
| 13 | Residency rows matched by family STRING (`upscaler_cache.cpp:365`, `:378`, `bgremover_cache.cpp:297`, `:314`, `tagger_cache.cpp:447`, `:458`, `:1063`, `embedder_cache.cpp:295`, `text_embedder.cpp:580` (same "embedder" string for two kinds), `scheduler_driver.cpp:442`, `http_server.cpp:8089`, `:8110`, `:8130`) | `ComponentTenancy::kind` (typed `ModelSubkind`) and `ResidentComponent::kind`; every in-engine match converted; the JSON strings unchanged |
| 14 | `PreparedFileModel` `safetensors.cpp:54-67` (`Model<SafetensorsFile>` whose materialise throws) | becomes a `HostOnlyModel` |
| 15 | `device_module_cache.hpp` (382 lines, unused) | DELETED |
| 16 | `seat_records()` function static, `failed_sizings`, `decline_said` (`tagger_cache.cpp:762-776`, `:1039-1042`) | moved into `Gpu` (D.8) |
| 17 | Job-path hashing: `ComponentStore::key_for` fallback `content_tag(src)` (`component_model.hpp:873-877`), `VAECache` `source.content_tag()` (`vae_cache.cpp:270`), `file_content_identity` in upscaler/tagger `prepare` | DELETED; identity is the Ready entry's sha256 (D.7; readiness duplication row 9) |
| 18 | `warm_pinned_models` `try { } catch (...) {}` x5 (`dispatcher.cpp:302-307`) | DELETED with the listings; the Ready inventory cannot throw there |
| 19 | `UpscalerCache::has/get`, `Bgremover/TaggerCache::bytes_on_device`, four unused `is_pinned` | DELETED (unused) |
| 20 | `VAECache::key_index_` (a second map from pointer identity to key) | DELETED; `has_entry` takes the ContentKey the caller can compute (D.4) |

Mechanisms checked and found NOT duplicated (kept): `ModelPool` single flight and `Preparation` (one
implementation for every kind); `Model<>::ensure_locked_` slot latch; `shared_model_plans` (already the one plan
hook); `restore_module_from_host` / `load_module_from_weights` / `Weights::load_into` (three pour primitives that do
different things: module walk with conversion, prefix-aware fill, pinned-ring copy; the recipe chooses one);
`LoraScope` and the mutation guard (SDXL and component LoRA paths both use it).

#### Alternatives considered and why each lost

1. **Keep the subclasses, share a helper for the tail.** Leaves ten `materialise` overrides that can each forget the
   fence or the weight, which is exactly how three of them did. The owner ordered "exactly one loader remains".
   Lost.
2. **A new `ModelLoader` class beside `Model<>` that owns models.** A second owner of masters beside `ModelPool`;
   the 12-09 rule is "generally abstracted functions on existing classes". Lost: the loader is `Model<Module>`
   itself, the door is free functions over `ModelPool` and `Gpus`.
3. **Virtual hooks on a per-kind subclass (template method).** Still one class per kind (ten classes kept), and
   `ComponentModel`'s per-job loader refresh (`refresh_loader`, LTX's activation reserve) cannot be a virtual. Lost
   to data hooks (`LoadRecipe`), which are plain values and cover both.
4. **Type-erase the module (`Model<void>`).** Loses the typed `copy.as<Module>()` checks and the inner-holder
   refcount test (`adopted_holders_` reads `Module::ptr()`), the decline rule that stops a mid-forward free. Lost.
5. **Unify the host master too: every kind produced by one function.** Upscaler `.pth` geometry, tagger blueprints,
   text-embedder tokenizer and INT8 layout, SDXL bake and fp8 representation are genuinely different reads. One
   producer would be a switch over kinds. Lost: one hook, `produce`, with the common safetensors walk as a library
   function (duplication row 6).
6. **Keep the H3 per-call eviction literals at the call sites.** Two answers per model again. Lost (Owner decision 1
   settles their values; the mechanism is one either way).

#### The design

##### D.1 Types (`include/foxburrow/model_base.hpp`)

```cpp
// What a loaded model IS, typed. One per kind; every field is a fact of the kind, never of the job.
struct LoadSpec {
    ModelFamily   family  = ModelFamily::Unknown;   // pool membership via ModelType::of (unchanged)
    ModelSubkind  subkind = ModelSubkind::Unknown;  // typed; ComponentStore masters get a real one (D.4)
    std::string   label;                            // display / row label (file stem, unit name, checkpoint)
    c10::ScalarType dtype = c10::kHalf;             // the device module's dtype
    StageKind     load_stage = StageKind::LOAD_CHECKPOINT;   // the LOAD_* row this load bills
    std::size_t   stream_total_bytes = 0;           // >0: may stream; Form follows the measurement (unchanged rule)
    bool          private_copy = false;             // one copy per lane (unchanged meaning)
    bool          policy_pinnable = false;          // a [gpu] `pinned` entry may hold it (tagger, upscaler,
                                                    // bgremover, embedders: the utility-card exception)
};

template <class Module> struct LoadRecipe {
    // REQUIRED. The module's structure on `dev`, no weights (ShapeModuleConstructionScope inside).
    std::function<void(Module&, torch::Device, c10::ScalarType)> build;
    // How the master reaches the module. Default (unset): restore_module_from_host. Families that bind a streamed
    // module to meta tensors, fill by prefix, or use the pinned ring set this.
    std::function<LoadStats(Module&, const Weights&, torch::Device, c10::ScalarType)> pour;
    // Cold load straight from the file, for a family with no host master yet (today: the families that pass no
    // BuildFn/HostFn). Per job: replaced on every request (refresh rule below).
    std::function<void(Module&, torch::Device, c10::ScalarType, const std::shared_ptr<const Weights>&)> cold_load;
    // Per card, after the master is captured, never entering it (fp8/nvfp4 quantise, int8 transpose, fp8 expand).
    std::function<void(Module&, torch::Device, c10::ScalarType)> finish;
    // Per card, before anything is allocated: throws when this card cannot run the kind (INT8 without int8 tensor
    // cores). A refusal, never a fallback.
    std::function<void(const Gpu&)> admit;
    // Caller-known resident floor (LTX's resident DiT): kept, refreshable, as ComponentModel's min_bytes.
    std::shared_ptr<std::size_t> min_bytes;
};

// Facts a kind derives once from its master and its callers read (no subclass needed to hold them).
struct EmbedderFacts     { std::string identity; };
struct TextEmbedderFacts { std::shared_ptr<const Qwen3Tokenizer> tokenizer; std::int64_t end_token;
                           TextEmbedderShape shape; std::string identity; };
struct TaggerFacts       { std::shared_ptr<Tagger> blueprint; };
struct UpscalerFacts     { int scale, num_feat, num_block, num_grow_ch; };
struct SdxlUnetFacts     { SdxlTuning tuning; std::shared_ptr<const HostBlockManifest> blocks; };
using ModelFacts = std::variant<std::monostate, EmbedderFacts, TextEmbedderFacts, TaggerFacts, UpscalerFacts,
                                SdxlUnetFacts>;
```

`Model<Module>` becomes `final` and concrete:

- constructor `Model(ContentKey key, LoadSpec spec, LoadRecipe<Module> recipe, ModelFacts facts = {})`;
- `streamed()` = `spec.stream_total_bytes > 0`; `needs_private_copy()` = `spec.private_copy` (set-once atomic, as
  `ComponentModel::set_private_copy`);
- `alloc_owner_name()` = `component_tenant(spec.label, to_string(spec.subkind))` (one spelling: the residency
  composition, as ComponentModel and ClipModel already insist);
- `evict_priority()` stays `ModelBase`'s (type's figure) with the two model-level answers moved into
  `ModelCache::evict_priority_for` as rules on the KEY, not on a subclass: an embedded VAE (`VaeOverride` subkind
  whose representation tag is "embedded") answers 1.0; a bake answers through its role (already). So no override
  remains anywhere;
- `refresh(const LoadRecipe<Module>& per_job)` replaces `cold_load` and `min_bytes` only, under `load_mu_`
  (ComponentModel's `refresh_loader` invariant, text kept: build/pour/finish/admit are properties of the content and
  are never refreshed);
- `facts()` returns `const ModelFacts&` (immutable after `produce`); `facts_of<T>(const std::shared_ptr<ModelBase>&)`
  is the one accessor (throws `std::logic_error` naming the key when the kind does not carry `T`).

`DeviceCopy` gains `const std::string& tenant() const` (set by `materialise`, shared by every handout).
`ComponentTenancy` and `ResidentComponent` gain `ModelSubkind kind`; `family`/`subkind` strings stay for the JSON
and logs, rendered from one table `residency_strings(ModelSubkind)` (today's exact strings: "upscaler"/"rrdbnet",
"bgremover"/"birefnet", "embedder"/"gemma4_vision", "embedder"/"qwen3_text_embedder", "tagger"/"pilot2|jtp3",
"vae"/"standalone|embedded", "sdxl"/"clip_l|clip_g|unet", and each ComponentStore registration's family/subkind),
so `/vram`, `/taggers` and the status frames are byte-identical.

##### D.2 The one `materialise` (`Model<Module>::materialise`, replacing all ten)

In this order (each step is today's best version, named by where it comes from):

1. `fb::AllocOwnerScope` (all), `fb::LifetimeScope(Weights)` (ComponentModel's reasons `:229-256`).
2. `recipe.admit(g)` if set (text embedder `:268-269`).
3. Tenant: `component_tenant(label, to_string(subkind)) + ":payload=" + key().hash.digest.hex()` +
   (`copy_lane < 0 ? "" : ":lane=N"`), under `fb::WeightTenantScope`. ComponentModel's formula, now for every kind,
   because it is the only one that cannot collide (two dtypes or a streamed and a resident form of one label are
   different payloads). Stored on the copy (`DeviceCopy::tenant`) and in the row's `tenant`, so arena slot, row and
   every reader (the upscaler's corrupt-copy retire, block prefetchers' `stream_tenant`) read the same string.
4. `ComponentLoadScope(spec.load_stage, spec.label)` (label direct, the VAE's rule).
5. Host master present? If the kind produces its master in preparation (all aux kinds, VAE, CLIP, UNet) it must be
   (`std::logic_error` naming the key if not: the prep stage did not run). If the kind has a `HostFn`-style master
   built on first device use (streamed ComponentStore families), `install_master_once` under a
   `ComponentLoadScope` opened only when absent (ComponentModel `:263-289`, verbatim).
6. Pour: `build(module, dev, dtype)` timed as build; `pour` (or `restore_module_from_host`) timed by its own
   `LoadStats` (`alloc_ms`, `bytes_copied`); current-stream synchronize (never device-wide, ComponentModel
   `:318-335`). With no master and a `cold_load`: run it, synchronize, and when the kind captures (a `build` exists
   and no streamed master) D2H-capture the master into the pool's allocator (ComponentModel `:406-410`).
7. `finish` if set.
8. Measure: `resident_module_bytes`; the streamed-meta exact zero; the device delta only when the walk sees nothing;
   the `min_bytes` floor with its log line (ComponentModel `:414-480`, verbatim). Broker sample ONLY when bytes
   crossed from a host master: `bytes_copied / xfer_ms` where `xfer_ms` excludes build and allocation (the rule of
   `component_model.hpp:308-350`, now also for VAE, CLIP, UNet, upscaler, bgremover, embedders, tagger). A cold
   disk load is not sampled.
9. One log line: `loader: {subkind} '{label}' on {dev} {restored|cold} {MiB} MiB in {ms} ms (build {b}, alloc {a},
   H2D {x} = {GB/s} [{pct}% of link]) payload={hex12}`; the restore detail of `:373-386` kept in it.
10. `DeviceCopy(module, measured, stream_total > measured ? Streamed : Full, stream_total)`; tenant set.
11. `publish_writer_fence(copy.mutation_mu_ptr(), dev)` BEFORE registration (every kind; the upscaler and the tagger
    gain it). For kinds whose module carries the guard (VAE's `mutation_mu`) the recipe's `build` wires it.
12. If `g.has_residency()`: `ComponentTenancy{ kind = spec.subkind, family/subkind = residency_strings(...), label,
    tenant, payload = key().hash, copy_lane, bytes = measured, evict_priority = evict_priority(),
    pinned_by_policy = spec.policy_pinnable && g.policy_pinned(spec.label),
    unload = [weak self, idx, copy_lane]{ return !self || self->drop_copy_slot_idx(idx, copy_lane); } }`;
    `copy.set_token(g.register_model(...))`.

Failure paths: any throw before step 12 leaves nothing registered and the slot rolled back (`ensure_locked_`
`:1015-1022`); a throw in step 12 cannot happen after `register_model` returns (nothing follows it). A bad master
(`missing` or `shape_mismatches` non-empty) throws `std::runtime_error` naming the first tensor (today's texts).

##### D.3 Host masters: the one `produce` path

Every kind's master is made in preparation (CPU, `cpu_load` prep lanes, never inside an `ExecutionScope`; the check
`fb::ExecutionScope::current()` -> `std::logic_error` is in the door, once). The kind supplies
`std::function<Produced(ModelPool::Preparation&, const LoadRequest&)> produce` returning `{ContentKey, LoadSpec,
LoadRecipe, ModelFacts, std::shared_ptr<const Weights> master}`:

| Kind | `produce` (moved verbatim from) | Representation tag in the key |
|---|---|---|
| Upscaler | `UpscalerModel::produce_host_master` `upscaler_cache.cpp:52-102` (planned peak through `Preparation`) + `UpscalerFacts` | `"rrdbnet:fp16:channels-last"` |
| Bgremover | `master_from_file` over `BiRefNet()` at dtype | `"birefnet"` + dtype |
| Vision embedder | `master_from_file` over `Gemma4VisionTower`, bf16, + `EmbedderFacts{vision_encoder_identity}` | `"gemma4_vision"` |
| Text embedder | tokenizer (sidecar) + end-token check + `master_from_file` + INT8 pairs `text_embedder.cpp:201-258` + facts | `"qwen3_text_embedder[_int8]"` |
| Tagger | blueprint selection `tagger_cache.cpp:383-397` + retained parameters `:296-306` + `TaggerFacts` | `"tagger"` + dtype, payload includes `tags.json` sha |
| VAE, CLIP, UNet | the caller passes the funded master it already prepared (`sdxl_component_owner`); `produce` only wraps it | unchanged (`vae_residency_payload`, checkpoint component payloads, `unet_content_key`) |
| ComponentStore families | no preparation master (they build on first device use through `HostFn`, or capture after `cold_load`) | unchanged (`component_representation_hash(payload, dtype, subkind)`) |

The common safetensors walk is ONE library function in `weights.hpp`:

```cpp
// Every tensor `shape` names, read from `file` at `dtype_of(name, stored)` (floating -> the target dtype; scales and
// integer tensors kept), storage retained, finalized. Throws naming the first missing or mis-shaped tensor.
Weights master_from_file(const SafetensorsFile& file, torch::nn::Module& shape, std::string label,
                         std::function<c10::ScalarType(const std::string&, c10::ScalarType)> dtype_of);
```

`capture_file_to_host` (`component_model.hpp:59-74`, a prefix walk without a shape) becomes the overload with a
prefix and no module, in the same file, so streamed hosts use the same reader.

##### D.4 The door (`include/foxburrow/model_loader.hpp`, free functions; no singleton, no state)

```cpp
struct LoadRequest {                          // what a caller names
    ModelSubkind kind;                        // typed
    const ModelEntry* file = nullptr;         // the Ready registry entry (aux kinds); null for slices of a bag
    std::string label;                        // the name to display / match a plan
    c10::ScalarType dtype;
};
std::shared_ptr<ModelBase> prepare_model(const LoadRequest&);           // CPU prep: get_or_prepare + produce
bool prepared_is_warm(const LoadRequest&);                              // pool.get(key) || pool.producing(key)
std::shared_ptr<ModelBase> prepared_from_plan(ModelSubkind, std::string_view label);   // throws when absent
template <class Module> struct Loaded { Module module; TenantId token; std::string tenant;
                                        std::shared_ptr<std::shared_mutex> mu; std::shared_ptr<std::string> sig;
                                        bool fresh; };
template <class Module> Loaded<Module> device_copy(const std::shared_ptr<ModelBase>&, Gpu&, int lane_slot = 0);
// The ComponentStore door, same arguments minus the subkind string and the evict_priority:
template <class Module> Loaded<Module> component_on(const ComponentPayloadHash&, torch::Device, c10::ScalarType,
                                                    LoadSpec, LoadRecipe<Module>, int lane_slot = 0);
template <class Module> DeviceCopy resident_component(const ComponentPayloadHash&, torch::Device,
                                                      c10::ScalarType, ModelSubkind, int lane_slot = 0);
void drop_component(const ComponentPayloadHash&, torch::Device, c10::ScalarType, ModelSubkind);
bool resident_on(const ContentKey&, const Gpu&);                         // VAECache::has_entry's replacement
```

- `prepare_model`: `ExecutionScope` check; key from the request (`component_representation_hash(payload_hash_of(
  entry.sha256 [+ ":" + sidecar sha256 in name order]), dtype, tag)`, no file read, no hash); `pool_for(type)
  .get_or_prepare(key, produce)`; the disk read inside `produce` takes `model_loader_gate` through `ModelSource::read`
  (the `.pth` path takes it explicitly, as now). A missing `file` for a kind that needs one is `MissingItemError`
  (readiness E5), never a lookup by directory.
- `prepared_is_warm`: computes the same key (cheap, the sha is in the entry) and asks the pool; it therefore answers
  correctly for a name never prepared since boot (today's four `prepared_keys_` say "cold" until the first prepare,
  which mis-routes the first job's prep onto the `cpu_load` lane).
- `prepared_from_plan`: one loop over `StageResourcePlanScope::current()->prepared_models` by typed subkind and label
  (empty label = the single prepared model of that kind); no plan scope or no match is `std::logic_error`. The
  upscaler's fallback to `prepare()` is deleted (a disk read on a GPU thread, REQUIREMENTS 17). Its four callers
  (`upscale_op.cpp:42`, `sdxl_helpers.cpp:107`, `anima_pipeline.cpp:1553`, `moss_pipeline.cpp:2412`) run inside GPU
  stages whose prep stage put the upscaler in `owners` (`stage_decomposers.cpp:332`, `:370`; `job.cpp:1051`);
  implementation step 6 proves it per caller before the fallback goes (a caller found outside a plan scope gets its
  prep stage fixed in the same commit, never the fallback kept).
- `component_on`: the body of `ComponentStore::get` (`component_model.hpp:682-799`) with the key built from the
  typed subkind (so the 20 static stores and `remember_slot`/`slot_` go), `refresh(per_job)` on a hit, `copy_on`,
  `trim_to_budget(&key)`, `touch_model`. The `content_tag(src)` fallback is deleted: an invalid payload throws
  `std::invalid_argument` (the 24 callers all pass a payload computed from the bag or the Ready entry).
- Handles returned to the pipelines keep today's shapes (`LoadedVAE`, `UpscalerSlot` and the pipelines' `Loaded`
  fields) built from `Loaded<Module>`, so no pipeline logic changes beyond the call.

##### D.5 Policy pins (`Gpu`)

`Gpu::set_policy_pins(std::set<std::string> labels)` is called once per card in `main.cpp` beside `mark_tagger`
(`:2421-2429`), before `warm_pinned_models` and before any runner exists, from `GpuConfig::pinned_models`.
`Gpu::policy_pinned(std::string_view) const` reads the immutable set without a lock (written before the runner
threads start; `std::set` is never modified afterwards; the INI reload handler does not reload `pinned`, as today).
Deleted: the five `pinned_` sets, `PinPredicate`s, `pin_model`, `is_pinned`, the dispatcher routing loop
`dispatcher.cpp:197-238`. `/taggers` `pinned_on` reads `card.policy_pinned(name)`. A pinned name that is not a
Ready entry of a `policy_pinnable` kind is warned once at startup by `warm_pinned_models` (today's warning text).

##### D.6 One eviction weight

The row's `evict_priority` is `this->evict_priority()`, which is `ModelCache::evict_priority_for(key)`:
`[type-*]` section if present, else bake/LoRA = `sdxl_baked_evict_priority`, standalone VAE = 2.0, embedded VAE =
1.0 (moved from `VaeModel`), the H3 component defaults (Owner decision 1), else 1.0. The function's signature widens
from `ModelType` to `const ContentKey&` so it can see the subkind and the VAE's tag; callers that ask by type only
(none outside `ModelBase::evict_priority`, `src/model_cache.cpp:336`) are converted. Deleted: `ComponentStore::get`'s
`evict_priority` parameter and the 24 call sites' literals; `ClipModel`/`UnetModel`'s `evict_priority_` and the
three `evp` computations in `sdxl_component_owner.cpp:252`, `:360`, `:456` (the bake answers through its role).

##### D.7 Joining the readiness design (one identity, one state, one ready path)

- The loader never finds files. Every aux `LoadRequest` carries the Ready `ModelEntry` the caller got from the
  registry (`find_ready(kind, name)`, readiness E1/E3); intake already checked it (`check_job_ready`, E4), so at
  prep time a missing entry means the file changed after intake: `MissingItemError` (E5), typed, no wait.
- Identity = the entry's `sha256` (+ sidecars). This needs ONE addition to readiness E1's `ModelEntry::sidecars`:
  each sidecar records `{path, FileVersion, sha256}`; the registry hashes a sidecar (tags.json, tokenizer.json:
  kilobytes to a few MiB) in the classify step. The tagger's key keeps the labels' content in it, as today.
- The empty-name defaults become `ModelRegistry::default_ready(ModelSubkind)` (Upscaler: "RealESRGAN_x2plus" if
  Ready else the first Ready by name; Tagger: "JTP-3" likewise; others: first Ready by name), called at INTAKE, so
  the job carries a concrete name and prep cannot resolve to a different file than intake checked.
- `ReadyInventory` (E3) is the only list; `warm_pinned_models`, `pinned_taggers`, `/taggers` etc. read it.

##### D.8 The tagger's seat and the embedders

- The seat stays a policy of its own: `Gpu`'s `TaggerSeat` state machine, the standing claim in the arena ledger,
  the seat sweep (`tagger_seat_budget`), the tagger lane. Only its LOADING joins the loader: `load_seated_tagger`
  gets its device copy from `device_copy<Tagger>(prepared, card)` (so it gains the writer fence and the typed row),
  `prepared` from `prepare_model({Tagger, find_ready(Tagger, card.tagger_model()), ...})`.
- The seat's records leave the function static: `struct TaggerSeatRecord { std::string source; std::pair<int,int>
  largest; std::shared_ptr<const StageResourcePlan> plan; bool loaded; std::string failed_source;
  steady_clock::time_point decline_said; }` becomes a `Gpu` member guarded by a new leaf `tagger_record_mu_` (never
  held across any call into the arena, pool, residency or another `Gpu` lock; `stage_claim_mu_` is not used for it
  because the sweep and the load write it from the tagger lane while claims run). `release_tagger_seats()` becomes
  `Gpus::release_tagger_records()` at the same point in main's teardown (the 12-17 reason, CUDA still alive, kept).
- `unload_seated_tagger` matches rows by `kind == ModelSubkind::Tagger && payload == prepared key's hash` instead of
  `family == "tagger" && label == name`.
- Embedders: `embedder_identity(prepared)` = `facts_of<EmbedderFacts>(prepared).identity`;
  `text_embedder_identity/width/tokens` read `TextEmbedderFacts`. The two embedder kinds share the "embedder" row
  family string on the wire but differ in `kind`, so the cross-pin by name between them (`text_embedder.cpp:580`
  vs `embedder_cache.cpp:295`) cannot happen.

##### D.9 Lock order (existing, and what the loader may take)

Existing order, as found (outer first; "leaf" = nothing taken under it):
1. `stage_claim_mu_` (`gpu.hpp:997`): the arena and the encoder pool are never asked under it (`gpu.cpp:1647`,
   `gpu.hpp:1006`); claim member standing is read before it (`gpu.hpp:1092`).
2. Pool: per-key `Latch` (waited on, not held across produce); the host-domain `mu` -> wanted lookup
   (`model_cache.hpp:200`) and -> warmer `mu_` (`host_warmer.cpp:163`); released around device unloads
   (`retire_locked_` unlocks at `src/model_cache.cpp:365`, calls `unload_model`, relocks).
3. Model: `master_build_mu_ -> master_mu_` (`model_base.hpp:737`); `copies_mu_` never held across `materialise`
   (`:1006`) or `on_copy_dropped` (`:838-840`); `load_mu_` leaf.
4. Residency `DeviceState::mu` leaf: the unload hook and the arena are called outside it (`residency.cpp:154`,
   `:219-233`, `:535-543`); residency orders before the arena on the pin path (`cuda_allocator.cpp:256`).
5. VMM: capture admission -> device driver gate -> space mutex (`vmm_space.hpp:556`, `vmm_space.cpp:2418`).
6. `seat_mutex` leaf (becomes `tagger_record_mu_`, leaf).

The loader keeps all of it and adds no nesting: `prepare_model` holds no lock of its own (the pool latch is a wait,
the registry entry is copied out of the registry's shared lock before `produce` runs); `materialise` runs with no
loader lock held, takes the arena (allocation, under the stage claim's execution scope), the residency row lock
(inside `register_model`), the broker, never the pool `mu`, never `stage_claim_mu_`; `policy_pinned` takes none;
`refresh` takes `load_mu_` alone. So no cycle can form through the loader.

##### D.10 Thread model (unchanged in kind, now stated once)

- Preparation: CPU prep lanes and the tagger lane; single flight per key in the pool; disk bounded by the loader gate.
- Device copy: the GPU runner thread holding the stage's claim (or the tagger lane for the seat); single flight per
  slot in `Model<>`; different cards and different lanes of a streamed model load concurrently.
- Eviction: any thread through the residency row's hook (`drop_copy_slot_idx`, declines while loading, handed off or
  adopted) or the pool's retirement.

##### D.11 What is deleted

`ComponentModel`, `ComponentStore`, `capture_file_to_host` (folded), `VaeModel`, `VAECache` (the `[vae]` dtypes move
to `DispatcherConfig::vae_standalone_dtype` / `vae_embedded_dtype` and one `vae_dtype(bool standalone,
optional override)` free function), `UpscalerModel`, `UpscalerCache`, `BgremoverModel`, `BgremoverCache`,
`EmbedderModel`, `EmbedderCache`, `TextEmbedderModel`, `TextEmbedderCache`, `TaggerModel`, `TaggerCache` (the
`Tagger` hierarchy, the seat functions and the tagger plans stay, in `tagger_kind.cpp`), `ClipModel`, `ClipStore`, `UnetModel`, `UnetStore`,
`PreparedFileModel`'s `Model<>` base, `device_module_cache.hpp`, the six `global_*_cache()` and twenty
`*_cache()` statics, `seat_records()`, `failed_sizings`, `decline_said`, the unused functions of duplication row 19.
Files: `src/vae_cache.cpp`, `src/upscaler_cache.cpp`, `src/bgremover_cache.cpp`, `src/embedder_cache.cpp` keep only
their plan functions and kind recipes (renamed `*_kind.cpp`: `vae_kind.cpp`, `upscaler_kind.cpp`, ...; headers
likewise), `component_model.hpp` is removed (its `ComponentLoadScope` billing and capture live in `model_base.hpp` /
`model_loader.cpp`).

##### D.12 Compatibility during a rollout

Engine only; no wire format changes (row strings preserved by `residency_strings`; inventory is the readiness
design's). Aux ContentKey digests change once (upscaler formula aligned with the others; the sha now from the
registry, same bytes): their masters are re-read once after the restart. Nothing persisted is keyed by them: the plan
store keys plans by layout and representation (`stage_resource_plan.hpp:393`), the host warmer's loading advert keys
SDXL checkpoints by label (`host_warmer.cpp:828-834`).

#### Step-by-step implementation plan

Prerequisite: readiness E1 (registry kinds, sidecars with the sha256 field of D.7) and E3 (`ReadyInventory`,
`find_ready`) written. Each step is one commit, written to compile on its own (the tree is built once at the end,
per the owner's build rules).

1. `model_base.hpp`: `LoadSpec`, `LoadRecipe`, `ModelFacts`, `facts_of`, `DeviceCopy::tenant`, the one
   `materialise` as `Model<Module>::load_common_()` (protected, not yet the override), `refresh`. `residency.hpp`:
   `ComponentTenancy::kind`, `ResidentComponent::kind`, `residency_strings`. `weights.hpp`: `master_from_file`
   (+ prefix overload). `model_cache`: `evict_priority_for(const ContentKey&)` with the moved rules.
   `Gpu::set_policy_pins` / `policy_pinned`; main sets them. Delete `device_module_cache.hpp`.
2. `model_loader.hpp/.cpp`: the door (D.4). `PreparedFileModel` -> `HostOnlyModel`.
3. ComponentStore families: `component_on` / `resident_component` / `drop_component`; convert the 24 sites (typed
   subkind per registration: `LtxGemma`, `LtxConnector` x2 distinct subkinds (add `LtxAudioConnector = 93`, a new
   number, never reused), `LtxDit`, `LtxTae`/video VAE, `H3Text`, `H3Dit`, `H3VideoVae`, `H3AudioVae`, `MossText`,
   `MossDit`, `MossVae`, `AnimaDit`, `AnimaVae`, `ZImageS3Dit`, `ZImageVae`, `ZImageQwen3`/`Flux2Qwen3`/
   `AnimaQwen3` for `qwen_module_cache` by family, `Flux2Dit`, `Flux2Vae`, and the diffusion_text_model/job/image_ops
   users); delete the evict literals, the 20 statics, `ComponentModel`, `ComponentStore`.
4. Upscaler kind; callers (`stage_decomposers`, `job.cpp`, the four `get_slot` sites with `UpscalerSlot` from
   `Loaded`, tenant from the copy); delete `UpscalerModel`/`UpscalerCache`.
5. Bgremover, vision embedder, text embedder kinds (three commits); callers; delete their classes.
6. Prove the `prepared_from_plan` callers (D.4) by reading each call path to its prep stage; record the trace in the
   commit message; fix any prep stage that does not put the model in `owners`.
7. Tagger kind; seat records into `Gpu`; `load_seated_tagger`/`unload_seated_tagger` converted; scheduler driver and
   `/taggers` converted; delete `TaggerModel`/`TaggerCache`, the statics.
8. VAE kind (standalone, embedded, streamed); `sdxl_component_owner` converted; `has_entry` -> `resident_on(key)` at
   `dispatcher.cpp:702`; `[vae]` dtypes into `DispatcherConfig`; delete `VaeModel`/`VAECache`.
9. CLIP kind (L, G; streamed binding as `pour`); delete `ClipModel`/`ClipStore`.
10. UNet kind (fill through `begin_weight_fill` + `load_into` as `pour`; block manifest from `SdxlUnetFacts`; fp8
    expand as `finish`); delete `UnetModel`/`UnetStore`.
11. Make `materialise` the final override (`load_common_` renamed), remove the pure virtual; every residency
    `family == "..."` match converted to `kind` (duplication row 13); `warm_pinned_models` and `pinned_taggers` on
    `ReadyInventory`; delete the rest of D.11.
12. Duplication re-search (the greps of the search section) on the finished tree; record the result here.
13. Audit (Sonnet, background, all commits); fix every finding; then the one build and the tests below.

#### Tests (glucose; each proves one point; minutes)

Run through the real daemon and the testset runner / test bot, read the log and `GET /vram`, `GET /api/v1/status`.

| # | What | Pass |
|---|---|---|
| T1 | Boot: tagger seat on the tagging card | `[tagger] seat cuda=N ... grids sized` then loaded; `/taggers` `pinned_on` lists the card; the row's `kind` is Tagger, `pinned_by_policy` true |
| T2 | One job of each kind: tag, bgremove, upscale, vision embed, text embed, SDXL with standalone VAE and hires, Anima, MOSS, LTX, H3 5 s | every job FINISHED; one `loader:` line per first load with the typed subkind; no `std::logic_error` |
| T3 | Reload from host master: SDXL A, B, A on one card (A's UNet/CLIP/VAE evicted by B) | A's second load logs `restored` with an H2D rate and build/alloc split; no disk read for A |
| T4 | One eviction weight | for every row in `/vram`, `evict_priority` equals the model's `evict_priority()` printed at registration (standalone VAE 2.0, bake 0.10, embedded VAE 1.0, H3 per Owner decision 1) |
| T5 | Upscaler writer fence | two hires jobs started together on two lanes of the 5090 with a cold upscaler: both images correct (inspect full res), no "corrupt copy" retire |
| T6 | Not ready, never a wait | a job naming an upscaler that is not on disk: refused at intake at once, `missing` lists it; no prep-time wait |
| T7 | Cold-start key | first upscale after a restart: `prepared_is_warm` false only until the master is pooled; the second job's prep does not take the `cpu_load` slot |
| T8 | Load times | LOAD_* rows per kind against the last week's medians in glucose's log: none slower by more than 5% |
| T9 | Milestone | the canonical testset once, unchanged |

#### Risks

- **Tenant strings change for VAE, CLIP, UNet and aux kinds** (payload suffix). A reader that recomputes a tenant
  instead of reading the row would miss its slot (the "unpin found NO slot" class). Prevented: `DeviceCopy::tenant`
  is the only source; step 12's grep lists every `component_tenant(` outside the loader (today:
  `sdxl_checkpoint_loader.cpp:248-259` names Weights bags, not slots; `upscaler_cache.hpp:31` comment); detected by
  T2/T3 (`unpin found NO slot` lines must be zero).
- **Eviction ranking shifts** where the card's weight changes: H3 components (Owner decision 1), and nothing else
  in practice (aux types default 1.0 on both sides). Detected by T4 and the H3 run in T2.
- **SDXL UNet/CLIP conversion** touches fp8 promote, the block manifest and per-lane streamed copies: converted last
  (steps 9-10), after every other kind, with T3 and the SDXL parallel-lane test of T5's shape run on both cards.
- **ComponentStore subkinds** become typed: a wrong mapping would put two components on one key. Prevented: the key
  collision check of `component_model.hpp:750-758` is kept in `component_on` (`dynamic_pointer_cast` to
  `Model<Module>` must succeed), LTX's two connectors get distinct subkinds.
- **Seat records in `Gpu`**: teardown order. Kept: released explicitly at the same teardown point as today.
- **A prep stage that did not own its model** (D.4's deleted upscaler fallback) would now fail the stage instead of
  reading from disk on the GPU thread; step 6 finds any such path before the build.

#### Owner decisions

1. **H3's per-component eviction weights (text encoder 0.4, video VAE 0.5, audio VAE 0.35, today passed only on
   the card, `minimax_h3_pipeline.cpp:456`, `:643`, `:733`; the host uses 1.0 for all three).** Recommended: keep the
   three figures as named defaults in `ModelCache::evict_priority_for` (beside the standalone VAE's 2.0), applied on
   the host and the card alike, overridable by `[type-*]` as every default is. Evidence: they are the only weights
   the H3 card has been running with since they were written; dropping them to 1.0 would change which H3 component
   leaves first under pressure on the 5090 with no measurement behind it. The design is written for this.

## DESIGN 9.2 (and 6.5b): typed values in place of strings (ErrorReason, one classify_failure, shared enums, StageOp table)

### Design 9.2: typed values in place of string matching (error classes, job kinds, and every like case)

This design includes searching every bit of code for duplication and correcting it.

Item 9.2 of `docs/plans/plan-missed-items-2026-12-18.md` (list D.25, D.26), with item 6.5b (the TORCH_CHECK
sites to classify). Written 2026-12-18 from the engine at `0daaee1c` and the bot at `3d4cb149`. Every file:line
below was read on those commits.

#### Summary

- Today a failure's class is chosen from its message text, at the very end of its path: `classify_error`
  (`include/foxburrow/events.hpp:163-384`, 79 substring tests) runs on the text that `WorkQueue` publishes. To
  steer it, the runner and the torch REWRITE messages so the right words appear ("capacity: card could not seat
  this stage now", "won't fit on cuda:N ... torched": `gpu_runner.cpp:1722-1731`, `torch.cpp:200-206`).
  "cancel" anywhere in a message means Cancelled (`events.hpp:195`). Five more text classifiers sit beside it
  (`gpu_runner.cpp:111-130,1069-1090`, `gpu_recovery.hpp:52-62`, `train_stages.cpp:1206`), and the bot
  classifies the same failures by text a second time (`FoxQueue.cs:895-898,3573-3589,3729,3896,3960-3969`,
  `FoxBurrowWorker.cs:5269-5271`).
- Job kinds, op tags, policy families, hint states, health, job states, refusal codes and features are strings
  compared in many places in both programs, and some are typed values turned into strings and parsed back
  (`scheduler_driver.cpp:1070-1084` → `gpu.cpp:1203,1230,1250`; `host_warmer.cpp:292-315` →
  `http_server.cpp:2923`).
- The design carries a typed `ErrorReason` from the throw to the bot (one table gives each reason its wire word,
  its coarse `ErrorClass`, its card effect and its runner action), parses every program-produced word ONCE at
  the boundary into an enum shared by both programs (`wire_words.hpp` / `FoxBurrowWords.cs`, which already hold
  four such vocabularies), makes op tags a typed `StageOp`, and makes every enum switch exhaustive (no
  `default`, warnings are errors). The wire only GAINS fields; every existing word and frame stays.

#### What the code does today

##### A. Error classes (engine)

**The one wire vocabulary.** `ErrorClass` (`events.hpp:54-67`) with `to_string` (`:69-82`, a `default:` arm that
hides a missing case from `-Wswitch`). Mirrored by hand in the bot, `ErrorClass.cs:20-46` (a dictionary,
`:53-65`, and a linear-scan `Parse`, `:71-77`), checked against the engine's `welcome.error_classes`
(`http_server.cpp:6306-6317`, `FoxBurrowWorker.cs:3662-3680`).

**Where the class is chosen.** Every failure travels as a `std::string`:
- `gpu_runner.cpp` catches, keeps `e.what()` (`:1174-1211`), and calls `fail_execution_members(stage,
  string)` (`:145-162`) → `WorkQueue::on_stage_failed(StageId, std::string)` (`work_queue.cpp:884`,
  `work_queue.hpp:172`); 30 call sites of `on_stage_failed`/`on_job_failed`/`fail_execution_members`.
- At the job's terminal, `classify_error(text)` picks the class: `work_queue.cpp:1020`, `:1273`, `:1589`;
  `JobFailed{job, text, class, attempt}` (`events.hpp:447-452`).
- `ws_push_result_ready` classifies the same text AGAIN (`http_server.cpp:2155`), so the two frames for one
  failure come from two calls of the classifier (equal only while the text is unchanged).
- The REST path writes words that are not in the vocabulary at all: `"bad_params"` (`http_server.cpp:6911`),
  `"wont_fit"` (`:6930`, `:6963`, `:7046`), `"op_denied"` (`:7206`); `bad_param` at `:7185`.
- The terminal outbox keeps the class as a string (`TerminalRecord::error_class`, `http_server.cpp:289`).

**The classifier itself** (`events.hpp:163-384`). Order-dependent substring rules; real defects found:
- `"cancel"` anywhere → Cancelled (`:195`). Real producers whose text contains "cancel" and are not the user's
  cancel: `embed_local.cpp:44` "image encoding was cancelled" (a correct match, but by luck),
  `host_block_source.cpp:227,323,390` "host block source cancelled" (a preparation torn down by its owner, which
  may be a torch or an eviction: classed as the user's cancel, so the bot drops the job, `ErrorClass.cs:93`).
  The comment at `:165-183` records that a LoRA named `cancel_style` was misclassified until the accept rule
  was moved above it: the defect class remains for every other text that interpolates a name.
- Dead rules (no producer in `src/`, checked by grep): "gate admission timeout" (`:200`, only a comment at
  `gpu_runner.cpp:1564`), "exceeds max_output_edge" (`:248`), "no such model" (`:285`), "cold_infeasible" as a
  thrown text (`:257`; only comments in `main.cpp:2035`, `cost_model.hpp:110,165`).
- Rules that match only text the runner itself wrote to be matched: "card could not seat this stage now"
  (`:208` ← `gpu_runner.cpp:1729-1731`), "context died" (`:254` ← `gpu_runner.cpp:1726`), "host pool could not
  seat" (`:212` ← `gpu_runner.cpp:1133`, `train_stages.cpp`), "won't fit on cuda" (`:271` ← `torch.cpp:204`,
  whose comment says "OOM-worded so the bot's capacity route re-queues").
- Overbroad rules: "not found" (`:286`) and "driver" (`:309`) match any text that names a file or "driver";
  "OOM" (`:262`) matches any capital OOM in a label; the CUDA catch-all (`:349-350`) makes every text with
  "cuda" in it (a device name "cuda:1") ParamInvalid, terminal at the user.
- The same failure gets different classes in different places: `is_sticky_gpu_fault` texts are ParamInvalid on
  the wire (`:296-302`) and a sticky fault in the runner (`gpu_runner.cpp:1674-1677`).

**The other text classifiers in the engine** (all on the same failure texts):
| Function | Where | Decides |
|---|---|---|
| `is_sticky_gpu_fault` | `events.hpp:118-161` | card offline + process recreation |
| `cuda_failure_text` | `gpu_runner.cpp:111-124` | forensics, dead-card override, withdrawn rule |
| `dead_card_text` | `gpu_runner.cpp:128-130` | capacity bounce |
| `is_oom` / `is_byte_gate` | `gpu_runner.cpp:1069-1090`; the arena WRITES the tag `[fb-class=...]` into its OOM text at `cuda_allocator.cpp:613-619` so the runner can read it back | evict-retry ladder, torch |
| `GpuRecovery::execution_error` | `gpu_recovery.hpp:52-62` | card recovery count (`gpu.cpp:3308-3315`) |
| text test | `train_stages.cpp:1206` "exceeds its committed resource plan" | training retry |
| text test | `cuda_graph_session.cpp:217`, `cuda_allocator.cpp:1554` "not currently recording to mempool_id" | torch's own text (foreign) |
| `classify_error(..) == GpuFault` | `gpu_runner.cpp:1048,1675,1772-1775`, `shared_module_guard.cpp:106` | card offline, withdrawn rule |
| class read back | `http_server.cpp:8936-8939` | release a training run's files |

**Exception types the engine already has.** `CancelledSignal` (`progress.hpp:64`), `HostCapacityUnavailable`
(`model_cache.hpp:80`), `QueueUnavailable` (`work_queue.hpp:31`), `NonFiniteConditioning` (`sdxl_pipeline.hpp:41`),
`TrainPicturesMissing` (`train_job.hpp:380`), `PlanNotBuilt`, `SdxlCohortUnavailable`, `RuleUnsupported`,
`TemplateUnsupported`, `ValidationUnavailable`, `MossStoredBakeRejected`, `NoEncoder`, `GpusError`, `ApiError`,
`BadParamError`. All but the first five are caught where they are thrown (checked: each one's `catch` sites)
and never reach a job's terminal. The code throws `std::logic_error` 869 times, `std::runtime_error` 791 times
and `std::invalid_argument` 358 times; `invalid_argument` is used both for request values
(`stage_decomposers.cpp:69-73`, video size) and for invariants (`stage_decomposers.cpp:980`).

**What libtorch 2.13 gives by type** (read in `~/libtorch-2.13/include`): `c10::OutOfMemoryError`,
`c10::AcceleratorError` with `get_error_code()` = the `cudaError_t` (`c10/util/Exception.h:332-341`; thrown by
`C10_CUDA_CHECK`/`AT_CUDA_CHECK`/`C10_CUDA_KERNEL_LAUNCH_CHECK`: `libc10_cuda.so` exports its vtable),
`at::cuda::CuDNNError` (`ATen/cuda/Exceptions.h:25`, text "cuDNN error: <status>"). cuBLAS failures are a plain
`c10::Error` with the text "CUDA error: CUBLAS_STATUS_<X> when calling ..." (`TORCH_CUDABLAS_CHECK`,
`Exceptions.h:63-70`), and `AT_CUDA_DRIVER_CHECK` a plain `c10::Error` "CUDA driver error: <n>" (`:200-206`).
The engine has 47 `C10_CUDA_CHECK`/`AT_CUDA_CHECK` uses, and throws its own CUDA failures as text in
`sdxl_fp8_gemm.cu:363,373,470`, `video_encoder.cpp:2036`, `native_kernel_residency.cpp`.

**TORCH_CHECK.** 377 calls: 208 in `src/*.cpp`, 157 in `src/*.cu`/`.inc`, 11 in headers, one
`TORCH_CHECK_WITH(OutOfMemoryError, ...)`. Each is listed in Appendix A with its class.

##### B. Error classes (bot)

- `OnJobEvent` (`FoxBurrowWorker.cs:5259-5275`) parses `error_class`, then OVERRIDES it from text for daemons
  before engine `1718f9d` (2026-08-15): `err.Contains("cold_infeasible") || err.Contains("failed: accept: ")`.
  Every burrow runs a build from 2026-11-30 or later (fleet rollout cfcdb487), so this branch is dead.
- `SetError` (`FoxQueue.cs:3371`) receives the failure as `new Exception(text)` plus `ErrorClass? daemonClass`
  (`FoxBurrowWorker.cs:4768-4772`), then:
  - `IsDisplacementError(text)` (`:895-898`) to find the engine's "displaced during load" (thrown at
    `sdxl_component_owner.cpp:282,327,380,410,488,555,658`), which the engine classes `retryable`: the bot
    turns it into a silent paced re-queue (`:3742-3772`);
  - `"NaN decode output" || "non-finite weights"` (`:3729`) to add a LoRA hint; the first text no longer has a
    producer (only comments in `cuda_arena.cpp:1202,1215`);
  - `oomErrors`, `silentErrors`, `fatalErrors` (`:3573-3589`, used at `:3896,3960,3969`): most are texts from
    the Python era ("object is not callable", "expected all tensors to be on", "ould not convert string to
    float"); "connection refused"/"could not connect to server"/"error occurred while sending" are the bot's
    own `HttpRequestException` texts; "CHANNEL_PRIVATE"/"CHAT_SEND_PHOTOS_FORBIDDEN" are Telegram error codes.
  - `LocalizeKnownError` (`:290-358`): the bot writes its OWN errors in English (`FoxQueue.cs:4452`,
    `FoxQueue.Dispatch.cs:1446-1506`, `FoxQueue.Assist.cs`), then parses them back with 13 regexes to find the
    string key it should have kept.
- `OnClaimResult` (`FoxBurrowWorker.cs:6539-6603`) maps `claim_error.code` by a string switch; the engine emits
  `no_init_lora` (`http_server.cpp:3078`), which the switch does not know, so a training continuation whose
  LoRA is not on the burrow is retried every 3 s as `AffinityStale` with a "vocabulary drift" warning
  (`:6608-6622`), never ended.

##### C. Job kinds

- Engine: `JobKind` (`job.hpp:45-53`, words `job.cpp:48-55`), `SchedulingClass` (`job.hpp:59-67`),
  `AdvertisedJobKind` (`wire_words.hpp:41-67`), `TrafficKind` with TWO word lists (`traffic_stats.hpp:64-66` and
  `traffic_stats.cpp:12-20`). The claim's kind is never parsed: `kind_str` is compared 40 times in
  `http_server.cpp` (`:2317-2420`, `:2713-3104`, `:3319`, `:3430`, `:5798`, `:5833-5941`, `:6839-7230`). The job
  is built in FOUR copies, one per path: WS submit (`:2317-2387`), WS claim (`:2760-3081`), REST (`:7052-7160`),
  and `train_picture` smuggled as `kind_str` (`:5798`). `"img2img"` is mapped to `"generate"` twice
  (`:2420`, `:6879`). `submit_<kind>` frames carry the kind inside the frame type (`:5895-5898`,
  `type.substr(7)`). `kKindOp` (`:7190-7193`) maps kind words to gate ops by hand. The REST `/jobs?kind=`
  filter parses kind words a second time (`:7283-7290`) beside `to_string(JobKind)`.
- `stage_policy_family` (`scheduler_driver.cpp:1070-1084`) turns `JobKind` into "train"/"tag"/"upscale"/
  "bgremove"/"embed" or a family word, and `Gpu::try_claim_stage` takes it as `const std::string& family`
  (`gpu.cpp:1045`), parses it with `family_from_string` (`:1203`) and compares `family == "train"` (`:1230`,
  `:1250`) and `family == "embed"` (`:1250`). `family_active_jobs`, `resident_bytes_for`, `warm_model_bytes`,
  `policy_pinned_bytes` take the same string (`gpu.cpp:1907,2944,2949,2954`).
- Bot: `ClaimKind` and `AdvertisedJobKind` are already typed (`FoxBurrowWords.cs:22-44`); `QueueType` is an
  enum. The job event's `kind` is not read.

##### D. Op tags, stage roles, stage kinds, gate ops (engine) and stage kinds (bot)

`OpTag = std::string` (`stage.hpp:42`). About 80 tags are spelled as literals at the stage constructors
(`stage_decomposers.cpp`, `train_stages.cpp`, `job.cpp`), and derived tags are made by appending
(`stage_decomposers.cpp:216` `+ "_load"`; `_xfer`, `_bake`, `_gpu_bake`). Decisions taken on the tag's text:
- `classify_stage` (`stage_role.hpp:11-27`): Prep/Head/Denoise/TailDrain/Atomic by substring.
- `stage_kind_from_op_tag` (`stage.cpp:705-815`) and `op_tag_is_sampling` (`stage.cpp:699-702`).
- `canonical_gate_op` (`config.cpp:124-157`, "ORDER MATTERS" by substring), `gpu_allows_op` (`:160-232`),
  `training_capability_of` (`:93-101`).
- Progress bands by substring: `http_server.cpp:8367-8397`, `:8578`.
- 108 comparisons in 15 files (`op_tag() ==`, `op ==`, `.find("dit_sample")`, `ends_with("_segment")`, ...):
  `anima_pipeline.cpp:1786,1828-1830`, `moss_pipeline.cpp:2533-2534,2607`,
  `image_family_resource_plan.cpp:627,635`, `scheduler_driver.cpp:1192,1312,2387,2556`,
  `stage_decomposers.cpp:219,242,254,263,328`, `dispatcher.cpp:3567`, `fp_cache.cpp`, `h3_resource_plan.cpp`,
  `job.cpp`, `plan_rules.cpp`, `flux2_pipeline.cpp`, `ltx_resource_plan.cpp`, `zimage_pipeline.cpp`,
  `stage.cpp`. An audit of 12-16 (transcript chunk008:539) found `<op>_xfer` misclassified by these matches and
  sent to the bot as `UNKNOWN`.
- `main.cpp:2561-2562` and `dispatcher.cpp:2426-2427` ask `gpu_allows_op(..., "h3_encode_video")` by literal.
- Bot: the stage kind is a string (`FoxQueueStages.cs:33`); `FoxDispatchStats.cs:231-232` decides "is a load"
  by `StartsWith("LOAD_")`.

##### E. Other vocabularies on the wire or in configuration

| Concept | Producer | Consumer (string decisions) | Crosses |
|---|---|---|---|
| Job state words | `JobState` (`job.hpp:69-76`); words written at `http_server.cpp:7243-7248`, `:6285-6287`, `frame_for` calls (`:8896-8950`), outbox `state` strings (`:288`) | REST filter parses them again (`:7274-7281`); bot `newSt == "running"/"failed"/"cancelled"` (`FoxBurrowWorker.cs:5184,5195,5234,5237,5247,5398`), outbox `state == "failed"` (`:4768`) | WS, REST |
| Refusal codes | `err("...")` literals: 9 codes, 49 sites (`http_server.cpp`), `superseded` (`:2660,2704,3360`), `code.rfind("wont_fit",0)` (`:2622`) | bot `OnClaimResult` switch (`:6545-6574`), `submit_error` handling | WS |
| Hint ack / cold states | `ProbeKind` (`host_warmer.cpp:292-315`) turned into words; read back by the engine itself `hk.state == "host_full"/"failed"` (`http_server.cpp:2923`) | bot `switch (state)` (`FoxBurrowWorker.cs:5932-5942`), `FoxColdWait` | WS |
| GPU health | `dispatcher.cpp:764` "quarantined"/"healthy" | engine itself `wst.health != "quarantined"` (`http_server.cpp:3454`); bot `== "quarantined"` (`FoxBurrowWorker.cs:3436,3554`) | WS |
| Features | welcome `features` (`http_server.cpp:~6178-6440`) | bot `Features.Contains("lora_sha256")` etc. (`FoxBurrowWorker.cs:514,1003,1183,3626-3627,6318,6708-6725`) | WS |
| Frame types | every frame's `type` | engine if-chain (`http_server.cpp:5370-5946`); bot one switch (`FoxBurrowWorker.cs:2564-2733`), and `type == "claim_ok"` again (`:6539,6595,6599`) | WS |
| `error` frame `of` | engine `unknown_command` | bot `of == "cache_map"` plus `msg.Contains("'cache_map'")` (`FoxBurrowWorker.cs:2724-2727`) | WS |
| Stage kind | `to_string(StageKind)` (`stage.cpp`) | bot DB enum and `StartsWith("LOAD_")` | WS, DB column `queue_stages.stage` |
| Policy / parallel keys | INI `max_parallel = ltx:1, video:1, image_families:1` → `std::map<std::string,int>` (`config.hpp:303,1332`) | `max_parallel_.find("image_families")`/`"video"` (`gpu.cpp:1278,2583,2608,2874`), `caps.find("tag")`, `caps.find("video")` (`dispatcher.cpp:369,2430`), `key == "video"`/`"tag"` (`config.cpp:712,724`) | INI |
| Sampler, scheduler | `Sampler` and `SigmaScheduler` enums exist (`sampler.hpp:39-40,161`) but the request keeps strings (`sampler.hpp:66`) | re-parsed per pipeline: `anima_pipeline.cpp:1369` (`value_or(Euler)`), `minimax_h3_pipeline.cpp:835,1017,1307,1322`, `ltx_pipeline.cpp:322` (`find("ancestral")`) | request params |
| Plan discard reasons | text built in plan code | `plan_cache.cpp:796,1227-1232` buckets them by prefix | log/telemetry |
| Bot queue status | DB `queue.status` | `rowStatus == "PROCESSED"` (`FoxQueue.cs:3046`) | DB |

##### F. Strings that stay strings (foreign text, user input, names)

Matching these is a decision on text the program did NOT produce, and stays: model, LoRA and checkpoint names
(owner: "string matching is fine for model names"), including `dispatcher.cpp:1806-1807,1877` and
`FoxBurrowWorker.cs:6112`; tensor names in safetensors files (`tagger.cpp:183-207`, `zimage_pipeline.cpp:87-111`,
`lora.cpp`, `sdxl_components.cpp`, ...); `/proc` and sysfs lines (`gpu_runner.cpp:1150,1157`, `cpu_meter.cpp`,
`numa.cpp`); HTTP paths and query keys; JSON member names; LLM provider texts (`LLM/*`); Telegram error codes
(`RpcException.Message`, e.g. `FoxSendQueue.cs:52,212,687`); MySQL connector texts (`FoxDB.cs:460-470`); torch's
own texts (`cuda_graph_session.cpp:217`, cuBLAS/cuDNN status words inside a `c10::Error`); Telegram callback
data (frozen, parsed once by `FoxCallbackHandler.Dispatch`; the owner rule forbids changing its shape). Each
FOREIGN text that is classified is classified in ONE function per source (below), never at the use site.

#### Owner rulings that bind this item

- "**Typed values, not string matching (list D.25, D.26):** a LONG-TERM goal, LOWER on the list. Everything
  becomes a type or an enum where it can: error classes (today matched in message text, `events.hpp:168`), job
  kinds (loose strings in `http_server.cpp`, `dispatcher.cpp`), and every like case the duplication search
  finds. String matching stays fine for model names." (plan, lines 136-139, owner 2026-12-18)
- 6.5b: "208 other TORCH_CHECK calls ... each to be read: one that checks a caller's argument or an invariant
  becomes a plain exception; one that reports the device or the library stays. Best done with the error
  classing rework (item D.26), so the class is carried by the exception's type, not chosen call by call."
  (plan, lines 728-733)
- Callback shapes never change (memory `callback-shapes-never-change.md`, owner 2026-08-16): a `[BotCallable]`
  parameter list is a frozen wire format. This design changes no callback.
- Warnings are errors; no `!` (memory `warnings-are-errors-explicit-nullability.md`, owner 2026-10-09):
  "never ignore or suppress nullability". Bot: `TreatWarningsAsErrors` (`makefoxsrv.csproj:12`); engine:
  `-Wall -Wextra -Wpedantic -Werror` (`cmake/Warnings.cmake:10`).
- Never fall back silently (memory, owner 2026-11-25); remove unused functions; replace obsolete code completely
  and remove compatibility paths (REQUIREMENTS 26) — with the staggered rollout below as the only bound on when.
- Prod: the bot and the burrows are restarted only on the owner's order (memory `prod-bot-never-touch.md`,
  `no-burrow-restarts-without-explicit-order.md`); during a rollout engines and bots of two versions talk.
- DESIGN 1.2 item 7 (plan lines 1915-1975) designs `withdrawn_failure` and `stage_failure.hpp` on the text
  predicates; DESIGN 3.1-3.4 (plan lines 3411, 3538-3560) adds a typed `missing` list to `claim_error` and to a
  failed job event. This design builds on both and keeps both wire shapes.

#### Research

| Source | What it gives this design |
|---|---|
| Google AIP-193, Errors, https://google.aip.dev/193 | A coarse canonical code plus an `ErrorInfo` with a machine `reason` unique within a domain, and request details in `metadata`, "so machine actors do not need to parse error messages". Reasons are stable; metadata keys are only added; once clients may parse a message its text "is implicitly part of the API contract". Here: `error_class` stays the coarse code, a new `error_reason` is the machine reason, `missing` (3.1-3.4) is metadata, and the message text stays unchanged during the rollout because old bots still parse it. AIP-193 spells reasons UPPER_SNAKE; this protocol's words are lower_snake (`wire_words.hpp`), and consistency with the existing wire wins. |
| gRPC error handling, https://grpc.io/docs/guides/error/ | Status code + message, and the richer model: typed detail messages beside the code. Confirms the split: a small fixed code set every peer understands, and details only newer peers read. |
| Protobuf enum behaviour, https://protobuf.dev/programming-guides/enum ; best practices https://protobuf.dev/best-practices/dos-donts/ | "Open" enums keep an unknown value instead of failing, which proto3 adopted to make adding values safe. Here: every parser returns "unknown word" (never throws, never guesses), the receiver logs it once and takes a defined safe action; a sender never sends a new word to a peer that did not advertise it when that word would change behaviour. |
| C++ `std::error_code` / `std::error_condition`, https://en.cppreference.com/w/cpp/error/error_condition | A fine-grained code compared against coarse portable conditions through its category's `default_error_condition`. The same idea as reason → class here, done with a constexpr table instead (the engine uses exceptions, and the mapping must also yield card and runner actions, which `error_condition` cannot carry). |
| C++23 `std::expected`, https://en.cppreference.com/w/cpp/utility/expected | A typed error in the return value. The engine is C++20 (`CMakeLists.txt:84`) and every pipeline reports failure by exception through libtorch; switching to return values would touch every stage for no gain over a typed exception. Not used. |
| Rust `#[non_exhaustive]`, RFC 2008, https://rust-lang.github.io/rfcs/2008-non-exhaustive.html ; `std::io::ErrorKind`, https://doc.rust-lang.org/std/io/enum.ErrorKind.html | Inside the defining crate a match must be exhaustive; outside it a wildcard is required because values will be added. Here: inside each program every switch over its own enum is exhaustive with no default (a new value fails the build); at the WIRE boundary the parser has the wildcard ("unknown word"), because the peer may be newer. |
| C# pattern-matching warnings CS8509/CS8524, https://learn.microsoft.com/dotnet/csharp/language-reference/compiler-messages/pattern-matching-warnings ; roslyn discussion https://github.com/dotnet/csharplang/discussions/2671 | A switch expression over an enum that lists every named member still raises CS8524 (unnamed values such as `(E)42`); adding `_ =>` silences it and also silences CS8509, so a forgotten member compiles. The way to get exhaustiveness over named members is CS8509 as error with CS8524 off. Owner decision 1. |
| C# 15 union types (.NET 11), https://devblogs.microsoft.com/dotnet/csharp-15-union-types/ | Closed unions with exhaustive switches. The bot targets net9.0 (`makefoxsrv.csproj:5`; design 5.6 moves it to .NET 10), so unions are not available; enums + exhaustive switch expressions + sealed exception types do the job now. |
| C# exception filters, https://learn.microsoft.com/dotnet/csharp/language-reference/statements/exception-handling-statements | `catch (E e) when (...)` lets the bot act on a typed failure without unwinding through a generic handler; used for `BurrowJobFailure` in `SetError`'s callers. |
| PyTorch `c10::AcceleratorError`, https://docs.pytorch.org/cppdocs/api/classc10_1_1_accelerator_error.html ; header read locally | CUDA runtime failures arrive with their `cudaError_t` as an integer: the card classifier switches on the code (700 illegal address, 2 allocation, 999 unknown, ...) instead of `cudaGetErrorString` text. |

#### The duplication search

Searched: every `find("`/`rfind("`/`starts_with`/`ends_with`/`regex` in `src/` and `include/foxburrow/` (374
hits, listed in the scratch file and grouped in sections A-F), every `== "`/`.Contains("`/`StartsWith`/
`case "` in the bot's `cs/` (top files counted per file), every enum that has a word list, every function that
turns a typed value into a string, and every place a string from the peer is compared.

| Found | Where | What the design does |
|---|---|---|
| Six engine text classifiers of one failure | `events.hpp:118-384`, `gpu_runner.cpp:111-130,1069-1090`, `gpu_recovery.hpp:52-62`, `train_stages.cpp:1206` | ONE `classify_failure(std::exception_ptr)` in `failure.cpp`; the six are deleted. |
| Failure classified twice for one job | `work_queue.cpp:1020,1273,1589` and `http_server.cpp:2155` | The class is computed once, at the catch, and stored on the job. |
| Messages rewritten to steer the classifier | `gpu_runner.cpp:1133,1162,1722-1731`, `torch.cpp:200-206`, `cuda_allocator.cpp:613-619` (`[fb-class=...]`) | Each throws or fails with a typed reason; the message text is left as it is today (old bots read it). |
| Bot's own errors re-parsed by regex | `FoxQueue.cs:290-358` | `FoxUserError` carries the string key and its arguments; the regex table is deleted. |
| Bot classifies engine failures by text a second time | `FoxQueue.cs:895-898,3573-3589,3729,3896,3960-3969`, `FoxBurrowWorker.cs:5269-5271` | Acts on `error_reason`; text rules kept only for a burrow without the feature, deleted at the last step. Python-era and dead rules deleted at once. |
| Two hand-kept mirrors of `ErrorClass` | `events.hpp:54-82`, `ErrorClass.cs` | `ErrorClass` moves into `wire_words.hpp` and `FoxBurrowWords.cs`, beside the other shared words; `ErrorClass.cs` is deleted. |
| Four job builders | `http_server.cpp:2317-2387`, `:2760-3081`, `:7052-7160`, `:5798` | One `build_job(ClaimKind, ...)`. |
| Two `TrafficKind` word lists | `traffic_stats.hpp:64-66`, `traffic_stats.cpp:12-20` | `job_kind_str` deleted; one `to_wire(TrafficKind)`. |
| JobState words in four places | `http_server.cpp:7243-7248,7274-7281,6285-6287`, outbox | One `to_wire(JobState)`/`job_state_from_wire`. |
| JobKind words in two places | `job.cpp:48-55`, `http_server.cpp:7283-7290` | One pair. |
| Typed → string → parsed back | `stage_policy_family` → `Gpu::try_claim_stage`; `ProbeKind` → `hk.state`; health | Typed end to end; words only on the wire. |
| Op-tag substring rules in ~20 places | section D | One `kStageSteps` table. |
| Unknown-word handling | `UnknownClaimCode` (`FoxBurrowWorker.cs:6608-6622`), `IsRetired` (`FoxBurrowWords.cs:257`), engine `unknown_command` | One `FoxBurrowWords.NoteUnknown(concept, word, worker)` (generalised from `UnknownClaimCode`, same 60 s rate limit). |
| Vocabulary parity checks | `error_classes` in welcome (`http_server.cpp:6306-6317`, `FoxBurrowWorker.cs:3662-3680`) | Generalised: the welcome lists every vocabulary (`vocabularies` object), checked by one bot function. |
| Existing typed words (reused, not duplicated) | `wire_words.hpp` (`AdvertisedJobKind`, `Capability`, `ModelGroup`, `ModelFamily`), `FoxBurrowWords.cs`, `FoxModelTypes` registry, `StageKind`, `Sampler`, `SigmaScheduler`, `ProbeKind` | The home of every new vocabulary. `ModelFamily`/`FoxModel.ModelType` (one table, `model_family.hpp`, `FoxModelTypes`) stay the one family registry. |

#### Alternatives considered and why each lost

1. **Keep text classification, tidy the patterns.** Loses: the text is assembled from names and library output
   the program does not control, so any rule can be hit by a name (the `cancel_style` case), and rules depend on
   order. It is what D.26 asks to remove.
2. **Replace `error_class` words with new, finer words.** Loses: an older bot maps an unknown class to Unknown
   (`ErrorClass.cs:71-77`) and retries once, so a staggered rollout would change behaviour for every failure.
   Additive `error_reason` keeps old bots exactly as today.
3. **Classify by exception type only (`logic_error` = invariant, `invalid_argument` = request).** Loses:
   `invalid_argument` is used for both (section A). The reason must be chosen where the meaning is known, with
   the std type as the default for sites that throw nothing more specific.
4. **Convert all 377 TORCH_CHECKs to plain exceptions (6.5b as first written).** Loses: TORCH_CHECK in
   torch-facing code is idiomatic, gives the source location, and its type (`c10::Error`, not
   `AcceleratorError`/`OutOfMemoryError`/`CuDNNError`) already says "a checked condition failed". Once the
   classifier reads TYPES, a plain `c10::Error` is an invariant, never a card fault, which is the defect 6.5b
   was about. Only the 26 sites whose meaning is NOT an invariant are converted (Appendix A).
5. **`std::expected` / error codes in return values.** Loses: C++20, libtorch throws, every stage would change.
6. **One status integer per failure instead of words on the wire.** Loses: every other value on this wire is a
   word; logs and the test tools read words.
7. **A separate "words" header per concept.** Loses: `wire_words.hpp` already is the one place both programs
   mirror; splitting it would make a second registry.

#### The design

##### 1. The error model (engine)

**New header `include/foxburrow/failure.hpp`, source `src/failure.cpp`.** Replaces the classifier half of
`events.hpp` and DESIGN 1.2's `stage_failure.hpp` text predicates (the withdrawn rule moves here, typed).

```cpp
enum class ErrorReason : std::uint8_t {   // order = wire order of the welcome list; append only
    Unclassified,        // a plain std::runtime_error / std::exception with no reason: today's fall-through
    Invariant,           // std::logic_error family, or a plain c10::Error (a TORCH_CHECK): an engine defect
    RequestInvalid,      // the request's own values cannot be run
    ModelUnknown,        // a name this burrow has never seen
    ModelAbsent,         // known but not hashed and ready (3.1-3.4; carries `missing`)
    ModelUnusable,       // the file's content cannot be used (missing tensor, wrong layout)
    LoraFamilyMismatch,  // a ready LoRA of another family (3.1-3.4 Burrow 7)
    BakeNonFinite,       // a LoRA bake overflowed the model dtype (lora.cpp:1834,2221)
    ConditioningNonFinite, // NonFiniteConditioning (sdxl_pipeline.hpp:41, pipeline.cpp:656)
    OutputNonFinite,     // a stage produced non-finite values (image_ops.cpp:34,64, ltx_pipeline.cpp:552, video_encoder.cpp:2114)
    VideoEncoderRefused, // NVENC refused the video's settings (video_encoder.cpp nv_check)
    AcceptRefused,       // whole-DAG accept refusal ("accept: ..."): routing
    CardFull,            // the runner's ladder could not seat the stage; tensor_transfer.cpp:65
    HostFull,            // HostCapacityUnavailable, std::bad_alloc
    PlanOverdraft,       // a stage outgrew its committed resource plan (cuda_allocator.cpp:483)
    StreamRingUnfunded,  // block_prefetcher / cuda_arena ring materialisation
    CardContextDead,     // poisoned / abandoned arena (cuda_allocator.cpp:470,664,788,813)
    CardUnavailable,     // the stage's device claim failed (card going offline or capturing)
    Torched,             // a peer killed by the torch (torch.cpp:204)
    TooLargeHere,        // placement: no card of this burrow now ("won't fit on cuda:N (resolution too large)")
    WontFitForever,      // every allowed card structurally too small (scheduler.cpp place)
    VideoTooLargeForEncoder, // stage_decomposers.cpp require_encodable
    OpDenied,            // a lane refuses an op it does not run ("denies op")
    ScheduleStall,       // reap: between stages / never started (work_queue.cpp)
    RunStall,            // reap: a RUNNING stage exceeded its deadline ("has been running >")
    Displaced,           // SDXL component displaced during load (sdxl_component_owner.cpp)
    DeviceOom,           // c10::OutOfMemoryError not from the arena; cuBLAS/cuDNN ALLOC_FAILED; NVENC headroom
    ArenaRefusalCapacity,// ArenaOutOfMemory, VmmSpace::Reason budget / driver_shortfall / va_exhausted
    ArenaRefusalByteGate,// ArenaOutOfMemory, any other VmmSpace::Reason (none included)
    CudaTransient,       // cudaErrorUnknown (999): the measured transient launch failure
    CudaStickyFault,     // 700, 710, 716, 719, 702, 714, 715, 717, 718
    CudaJobFault,        // any other cudaError_t from the job's work (invalid configuration, argument, ...)
    HardwareFault,       // device lost, ECC uncorrectable, no device, Xid (cudaErrorDevicesUnavailable, 46/100/214/...)
    LibraryInternal,     // CUBLAS/CUDNN INTERNAL_ERROR, EXECUTION_FAILED
    LibraryDriverExec,   // CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER
    TrainPicturesMissing,// TrainPicturesMissing (train_job.hpp:380)
    SchedulerDown,       // "scheduler unavailable" (scheduler_driver.cpp:153)
    Cancelled,           // CancelledSignal; the user's cancel
};
```

**One table** (the `kCapabilityWords` pattern of `wire_words.hpp:110-138`):

```cpp
enum class CardEffect : std::uint8_t { None, CountError, CountExecutionFailure, OfflineSticky, OfflineHardware, Quarantine };
enum class RunnerAction : std::uint8_t { FailNow, EvictAndRetry, Bounce, Cancel };
struct ErrorReasonRow { ErrorReason reason; std::string_view word; ErrorClass wire_class; CardEffect card; RunnerAction runner; };
inline constexpr std::array<ErrorReasonRow, kErrorReasonCount> kErrorReasons{{ ... }};
static_assert(every_reason_once(kErrorReasons));   // consteval: each enumerator exactly once, in order
constexpr std::string_view to_wire(ErrorReason);
constexpr ErrorClass wire_class(ErrorReason);
constexpr CardEffect card_effect(ErrorReason);
constexpr RunnerAction runner_action(ErrorReason);
constexpr std::optional<ErrorReason> error_reason_from_wire(std::string_view);
```

The rows (word = the enumerator in lower_snake). `wire_class` is what `classify_error` gives the same failure
today, so an old bot behaves exactly as it does now, except where the "today" column says otherwise:

| Reason | wire_class | card | runner | Today |
|---|---|---|---|---|
| unclassified | retryable | CountError | FailNow | same (fall-through) |
| invariant | retryable | None | FailNow | was ParamInvalid if the text held "invalid"/"must"/"cuda"..., else retryable, and the ladder evicted the card first |
| request_invalid | param_invalid | None | FailNow | same |
| model_unknown, model_absent, model_unusable | model_not_found | None | FailNow | same (model_unusable was param_invalid or retryable by text) |
| lora_family_mismatch, bake_non_finite, video_encoder_refused | param_invalid | None | FailNow | same |
| conditioning_non_finite, output_non_finite | retryable | None | FailNow | same |
| accept_refused, card_full, plan_overdraft, stream_ring_unfunded, card_context_dead, card_unavailable, op_denied, schedule_stall, cuda_transient | capacity | None (card_context_dead: the arena already took the card down) | Bounce | same |
| host_full | capacity | None | Bounce | `bad_alloc` was retryable (its text matched nothing) |
| torched, too_large_here | oom_hard | None | Bounce | same |
| wont_fit_forever, video_too_large_for_encoder | wont_fit_forever | None | Bounce | same |
| run_stall | retryable | CountError | FailNow | same |
| displaced | retryable | None | FailNow | same (the bot's text rule; new bots use the reason) |
| device_oom, arena_refusal_capacity, arena_refusal_byte_gate | (never terminal: the ladder's input; its end is card_full or torched) | CountError | EvictAndRetry | same |
| cuda_sticky_fault | param_invalid | OfflineSticky | FailNow | same (audit B3: never GpuFault on the wire) |
| cuda_job_fault | param_invalid | CountError | FailNow | same |
| hardware_fault | gpu_fault | OfflineHardware | FailNow | same |
| library_internal | retryable | CountExecutionFailure | FailNow | same |
| library_driver_exec | capacity | Quarantine | Bounce | same |
| train_pictures_missing | (intake refusal `missing_pictures`, never terminal) | None | FailNow | same |
| scheduler_down | retryable | None | FailNow | same |
| cancelled | cancelled | None | Cancel | same |

**Carrier types.**
```cpp
struct Failure {                       // what travels from the catch to the bot
    ErrorReason reason = ErrorReason::Unclassified;
    std::string message;               // the text the user and the logs see: unchanged from today
    std::vector<MissingItem> missing;  // 3.1-3.4's metadata (empty for every other reason)
};
class JobFailure : public std::runtime_error {      // thrown where the reason is known
public:
    JobFailure(ErrorReason r, std::string message);
    ErrorReason reason() const noexcept;
};
class RequestInvalid final : public JobFailure { ... };                 // reason RequestInvalid
class ArenaOutOfMemory final : public c10::OutOfMemoryError {           // stays an OutOfMemoryError for torch
    VmmSpace::Reason refused_by;                                        // capacity or byte-gate from the table at cuda_allocator.cpp:610-612
};
class LibraryFailure final : public JobFailure { Library library; int status; };   // cuBLAS / cuBLASLt / NVENC / cuDNN status
Failure classify_failure(std::exception_ptr) noexcept;   // THE classifier
Failure failure_of(const std::exception&) noexcept;      // the same, from a caught reference
```
`HostCapacityUnavailable`, `CancelledSignal`, `NonFiniteConditioning` and `TrainPicturesMissing` derive from
`JobFailure` with their fixed reason; their existing `catch` sites (listed in section A) keep working because
each catches the derived type first.

**`classify_failure` order** (by type, most derived first; text appears ONLY in the foreign-text adapter):
1. `JobFailure` → its reason (`LibraryFailure` → its status through `library_status_reason`).
2. `ArenaOutOfMemory` → `ArenaRefusalCapacity` or `ArenaRefusalByteGate` by `refused_by`.
3. `c10::OutOfMemoryError` → `DeviceOom`.
4. `c10::AcceleratorError` → `cuda_error_reason(get_error_code())`: a `switch` over `cudaError_t`:
   `cudaErrorMemoryAllocation` (2) → DeviceOom; `cudaErrorUnknown` (999) → CudaTransient (as
   `events.hpp:121-129,325-334` measured); `cudaErrorIllegalAddress` (700), `LaunchTimeout` (702), `Assert`
   (710), `HardwareStackError` (714), `IllegalInstruction` (715), `MisalignedAddress` (716),
   `InvalidAddressSpace` (717), `InvalidPc` (718), `LaunchFailure` (719) → CudaStickyFault (today's
   `is_sticky_gpu_fault` list); `DevicesUnavailable` (46), `NoDevice` (100), `InvalidDevice` (101),
   `DeviceUninitialized` (201), `ECCUncorrectable` (214), `NvlinkUncorrectable` (220), `Contained` (226),
   `SystemNotReady` (802) → HardwareFault (today's device-lost / ECC / no-device / driver words);
   `ContextIsDestroyed` (709) → CudaJobFault (`events.hpp:137-140`: it also means "not yet initialised"); every
   other enumerator → CudaJobFault. Numbers read from the local CUDA 13.1 `driver_types.h`; the switch lists
   every enumerator by name, so `-Wswitch` checks it against whichever CUDA the build uses.
5. `at::cuda::CuDNNError` and a plain `c10::Error` → `foreign_library_reason(what)`: the ONE place library text
   is read. It looks only for the library's own status tokens: `CUBLAS_STATUS_ALLOC_FAILED`,
   `CUDNN_STATUS_ALLOC_FAILED` → DeviceOom; `CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER` → LibraryDriverExec;
   `CUBLAS_STATUS_INTERNAL_ERROR`, `CUDNN_STATUS_INTERNAL_ERROR`, `*_EXECUTION_FAILED` → LibraryInternal;
   "CUDA driver error: <n>" → `cuda_error_reason` of the driver code mapped through `cuGetErrorName`'s enum;
   no token → Invariant (a TORCH_CHECK). This replaces `cuda_failure_text`, `is_oom`'s library half and
   `GpuRecovery::execution_error`.
6. `std::bad_alloc` → HostFull.
7. `std::logic_error` (with `invalid_argument`, `out_of_range`, `domain_error`, `length_error`) → Invariant.
8. anything else → Unclassified, and one WARN per distinct throw site (`spdlog` with the first line of the text,
   rate-limited by a `std::unordered_set` of text heads, cap 256) so the remaining sites are found and given a
   reason.

**Where a reason is attached instead of a text** (each replaces a text rule; the message text stays):
| Site | Becomes |
|---|---|
| `dispatcher.cpp:1100,1143,1621,1676` "unknown checkpoint/lora" | `JobFailure(ModelUnknown, same text)` (3.1-3.4 then turns the not-ready ones into ModelAbsent with `missing`) |
| `dispatcher.cpp:1619,1645,1674` and `scheduler_driver.cpp:1039,1043` "accept: ..." | `AcceptRefused` (`on_job_failed` takes a `Failure`) |
| `dispatcher.cpp:1397,1404,1412,1812,1813` "missing a required component", "no VAE/text encoder in registry" | `ModelUnusable` / `ModelAbsent` (3.1-3.4 decides which: an internal part not ready is absent) |
| `lora.cpp:1834,2221` "non-finite weights" | `BakeNonFinite` |
| `video_encoder.cpp` nv_check refusal (`:307` comment) | `VideoEncoderRefused`; NVENC status codes as `LibraryFailure{Nvenc, status}` |
| `stage_decomposers.cpp:61-73` require_encodable | `VideoTooLargeForEncoder` |
| `scheduler.cpp` place: "fits any card's arena on this burrow" / "won't fit on cuda:N (resolution too large" / "denies op" | `WontFitForever` / `TooLargeHere` / `OpDenied` |
| `torch.cpp:204` | `Torched` (text unchanged) |
| `work_queue.cpp` reap texts | `ScheduleStall` / `RunStall` |
| `sdxl_component_owner.cpp:282-658` | `Displaced` |
| `cuda_allocator.cpp:470,483,613,664,788,813` | Appendix A |
| `block_prefetcher.cpp` / `cuda_arena.cpp` ring | `StreamRingUnfunded` |
| `gpu_runner.cpp:1133,1162,1722-1731` (rewritten capacity texts) | `HostFull` / `HostFull` / `CardContextDead`, `CardFull`; the texts keep today's wording |
| `scheduler_driver.cpp:153` | `SchedulerDown` |
| `scheduler_driver.cpp:384` "decompose failed: " + inner | the inner exception's `Failure`, message prefixed as today |
| `image_ops.cpp:34,64`, `ltx_pipeline.cpp:552`, `esrgan_common.cpp:75`, `prompt_embeddings.cpp:128` | `OutputNonFinite` |
| `host_block_source.cpp:227,323,390` "host block source cancelled" | These unwind a preparation whose owner tore it down, and today read as the user's cancel. `HostBlockSource::cancel` gains the reason it was cancelled for (`cancel(ErrorReason why)`, stored beside the existing `cancelled_` flag); the three throws become `JobFailure(why, same text)`, and `CancelledSignal` when `why == Cancelled` (the job was withdrawn). |
| `embed_local.cpp:44` | `CancelledSignal` |
| `train_stages.cpp:1206` | reads `failure_of(error).reason == PlanOverdraft` |
| Every `throw` in request parsing (`http_server.cpp` `parse_generate_query`, `validate_*`, `BadParamError`) | caught at intake as today (`err("bad_params", ...)`); no change needed: the boundary types them. |
| Every other `throw std::runtime_error` in execution code whose text today matches one of the generic rules ("invalid", "must be", "required", "doesn't match", "multiple of", "out of range", "not found", "no VAE") | step E3's script lists them; each becomes `RequestInvalid` when its condition reads a request field (`GenerateParams`, `JobParams`, `TrainParams` members), `ModelUnusable` when it reads a file's tensors or header, and `std::logic_error` otherwise. |

**The path from the catch to the wire.**
- `WorkQueue::on_stage_failed(const StageId&, Failure)` and `on_job_failed(const Job&, Failure)` replace the
  string forms (`work_queue.hpp:172,192`); all 30 callers pass a `Failure` (`failure_of(e)` at a catch, or a
  literal `Failure{reason, text}`). `fail_execution_members(stage, Failure)` likewise.
- `Job` keeps the `Failure` (`Job::set_failure`, replacing `set_error`; `error_message()` reads
  `failure.message`; `TerminalSnapshot` gains `ErrorReason reason`).
- `JobFailed{job_id, Failure failure, attempt_id}` (the `error`/`error_class` members go; `wire_class(reason)`
  is computed where a frame is written).
- `ws_push_result_ready` (`http_server.cpp:2151-2156`) reads the snapshot's reason: no second classification.
- `TerminalRecord` keeps `ErrorReason` (not two strings); the outbox entry writes both words.
- `http_server.cpp:8936-8939` (`release_training_files`) asks `wire_class(reason)` as today.
- The REST answers write `error_class` from the same table: `bad_params` → `param_invalid` with
  `error_reason: request_invalid`, `wont_fit` → `capacity` with `too_large_here`, `op_denied` → `capacity` with
  `op_denied` (`http_server.cpp:6911,6930,6963,7046,7185,7206`), and the test tools that read the old words
  (`tools/testset/run_lifecycle.py`, `run_testset.py`, `run_recovery.py`, `warm_h2d.py`,
  `tools/train/gen_images.py`, `tools/llm/text_embed_check.py`, `scripts/audit/tests/test_8_3_error_class.sh`)
  are updated in the same commit. Only the test tools use REST jobs; the bot does not.

**Wire, additive.** `job_event{new_state:"failed"}` (`http_server.cpp:8904-8916`), `result_ready{ok:false}`
(`:2151-2156`) and the outbox terminal (`:406`) gain `"error_reason": "<word>"` beside the unchanged `error`
and `error_class`. The welcome's `features` gains `"error_reason_v1"`, and the welcome gains
`"vocabularies": {"error_classes": [...], "error_reasons": [...], "refusal_codes": [...], "job_states":
[...], "hint_states": [...], "gpu_health": [...], "stage_kinds": [...]}`; `error_classes` stays as it is for
older bots.

**The runner** (`gpu_runner.cpp:1041-1800`) reads one `Failure` per attempt (`cls` replaces `cls_oom`,
`cls_byte_gate`, `cls_msg`, `cls_dead`):
- `runner_action(cls.reason)`: `FailNow` fails at once with NO hard teardown, NO in-place retry and NO torch
  (today an invariant or a request error first evicted every unpinned tenant of the card and re-ran the stage:
  pure reload cost, since the same input fails again); `EvictAndRetry` runs today's ladder; `Bounce` fails
  members with the reason (no ladder); `Cancel` is the `CancelledSignal` path.
- The torch gate: `reason == ArenaRefusalCapacity || reason == DeviceOom` (byte-gate never torches, the
  owner rule recorded at `gpu_runner.cpp:1056-1068`).
- The dead-card override (`:1211-1243`, `:1600-1610`): a card already Offline turns a `DeviceOom`,
  `ArenaRefusal*`, or any `Cuda*`/`Library*` reason into `CardContextDead`.
- The end of the ladder: an OOM-origin failure that exhausts its requeues is `CardFull` (today's
  "capacity: card could not seat this stage now" text, reason attached).
- `card_effect(reason)` drives `record_error`, `record_execution_failure(const Failure&)` (`gpu.cpp:3308`, its
  `GpuRecovery::execution_error` text test replaced by `card_effect == CountExecutionFailure`), and the offline
  gate (`:1772-1797`: `OfflineSticky` → poison + local offline + supervised restart; `OfflineHardware` →
  announce + probe; `Quarantine` → the restart-required gate).
- DESIGN 1.2's `withdrawn_failure(const Stage*, const Failure&)`: `CardFault` when `card_effect(reason)` is
  `OfflineSticky`, `OfflineHardware` or `Quarantine`, or the reason is `CudaJobFault`/`LibraryInternal`;
  `Cancel` otherwise. `run_and_finish` (`:1041-1054`) uses it instead of its text tests; its `catch (const
  c10::Error&) { throw; }` goes (a plain c10::Error is an invariant, and on a withdrawn job it is its cancel).
- `scheduler_driver.cpp` `run_prep_on_cpu` (DESIGN 1.2 item 8) uses the same function.

**The arena's OOM.** `throw_oom` (`cuda_allocator.cpp:589-620`) throws `ArenaOutOfMemory{reason}`; the
`[fb-class=...]` tag is removed from the text and the log line at `gpu_runner.cpp:1460-1475` prints
`refused_by` instead. Torch callers that `catch (c10::OutOfMemoryError&)` still catch it (it is derived), and
exceptions keep their dynamic type through ATen's rethrows (`throw;` and `std::exception_ptr`); test T3 proves it.

##### 2. Refusal codes (claim_error, submit_error, error frames)

`enum class RefusalCode { BadParams, MissingPayload, MissingPictures, ModelNotReady, NoInitLora, UnknownKind,
WontFit, WontFitForever, ColdModel, Superseded, HostFull, UnexpectedBinary, PayloadSizeMismatch, BadJson,
BadFrame, SubmitInflight, UnknownCommand }` with `to_wire` / `refusal_code_from_wire` in `wire_words.hpp`
(words unchanged). `err()` in `ws_handle_submit`/`ws_handle_claim` takes a `RefusalCode`; `code.rfind(
"wont_fit", 0)` (`http_server.cpp:2622`) becomes `code == WontFit || code == WontFitForever`.

Bot: `FoxBurrowWords.ParseRefusal(string?) → RefusalCode?`; `OnClaimResult` maps with an exhaustive switch
expression over `RefusalCode` (CS8509 enforced, owner decision 1), and an unknown word goes through
`NoteUnknown` to `AffinityStale` as today. `NoInitLora` → `ClaimOutcomeKind.AffinityStale` (the outcome it
gets today by falling through as an unknown word, so the retry loop is unchanged), and the claim path calls
`FoxLoraTraining.RestoreForWaitingJob(job)` (`FoxLoraTraining.Spread.cs:836`, today called only for an
unplaceable job, `FoxQueue.Dispatch.cs:1468`) so the LoRA the run continues from is sent to the burrows again
before the next offer. The "vocabulary drift" warning it raises today goes, because the word is known. `ClaimReply.RawCode` (string) becomes `RefusalCode? Code`; its readers switch on the enum.

##### 3. Job kinds

Engine, `wire_words.hpp`: `enum class ClaimKind { Generate, Img2Img, Upscale, BgRemove, Embed, Train, Tag }`
(the bot's `ClaimKind` plus `Tag`, which only `submit_tag` uses; the bot adds `Tag` too so the two stay member
for member) with `to_wire`/`claim_kind_from_wire`, `constexpr JobKind job_kind_of(ClaimKind)` (Img2Img →
Generate), `constexpr std::optional<std::string_view> gate_op_of(ClaimKind)` (replaces `kKindOp`).
- The frame dispatcher parses `kind` once (`http_server.cpp:5833-5834`, `:5898`: `submit_<kind>` read through
  `claim_kind_from_wire(type.substr(7))`); an unknown word answers `unknown_kind` as today. `kind_str`
  disappears from every signature (`ws_handle_submit`, `ws_handle_claim`, the pending-binary record at `:798`).
- **One builder**: `JobBuild build_job(ClaimKind, const QueryMap&, EncodedImageBytes, const BuildContext&)`
  returning `std::variant<std::shared_ptr<Job>, Refusal>` (`Refusal{RefusalCode, std::string message}`).
  `BuildContext{Dispatcher&, JobId id, IntakePath path, Epoch attempt}`; `IntakePath { Submit, Claim, Rest }`
  selects the only parts that differ today: the claim's cold-model/host-cache gate (`:2884-2955`, claim only),
  the training kind (claim only; a submit or REST `train` is `unknown_kind` as today), and the job id stem.
  The tag availability refusal, payload checks, `validate_*`, `unread_params_refusal` and the `gpu` pin are
  written once. The REST path (`:7035-7160`) calls it with `Rest`.
- `train_picture` (`:5798`) gets its own frame handler; it never was a job kind.
- `/jobs?kind=` (`:7283-7290`) uses `job_kind_from_wire` (new, beside `to_string(JobKind)` → renamed
  `to_wire`); `/jobs?state=` uses `job_state_from_wire`.
- `TrafficKind`: `job_kind_str` (`traffic_stats.cpp:12-20`) deleted; `to_wire(TrafficKind)` reads
  `kTrafficKindWords`.

**Policy class** (replaces the family string of `Gpu`):
```cpp
struct WorkClass { JobKind kind; ModelFamily family; };   // family Unknown for tag/upscale/bgremove/embed/train
WorkClass work_class_of(const Job&, const Stage&);         // was stage_policy_family
```
`Gpu::try_claim_stage(const Stage&, WorkClass, ...)`, `family_active_jobs(WorkClass)`, `resident_bytes_for`,
`warm_model_bytes`, `policy_pinned_bytes` take it; `family == "train"` becomes `wc.kind == JobKind::Train`,
`family == "embed"` `wc.kind == JobKind::Embed`, `family_from_string(family)` goes.

**Parallel limits** (`max_parallel`): the INI words are parsed once in `parse_max_parallel` (`config.cpp:~690-
730`) into `enum class ParallelKey { Family(ModelFamily), Video, ImageFamilies, Tag, ... }` represented as
`struct ParallelKey { ParallelGroup group; ModelFamily family; }`; `std::map<ParallelKey,int>` replaces
`std::map<std::string,int>` (`config.hpp:303,1332`); `gpu.cpp:1278,2583,2608,2874` and `dispatcher.cpp:369,
2430` look keys up by value; `to_wire(ParallelKey)` writes the INI word back for `/api/v1/config`. The INI is
unchanged.

##### 4. Op tags → `StageOp`

```cpp
enum class StageStep : std::uint8_t {   // one per distinct suffix in use (step S1 lists them from the constructors)
    TextEncode, InitLatent, DenoiseBase, DenoiseHires, DitSample, DitSampleHires, VaeDecode, VaeDecodeFinal,
    VaeEncode, VaeEncodeHires, HiresLatent, HiresEncode, EnhanceSource, EnhanceEncode, InpaintEncode, RefEncode,
    ImageEncode, Connect, EncodeVideo, AudioDecode, Esrgan, Finalize, Bake, GpuBake, Load,
    TrainCacheText, TrainCacheContext, TrainCacheLatents, TrainEncodeLatents, TrainSegment, TrainPreview,
    TrainPreviewDecode, TrainValidate, TrainExport, TrainSnapshot,
    Upscale, Tag, BgRemove, Embed,
};
enum class StageModifier : std::uint8_t { None, Load, Xfer };
struct StageOp { ModelFamily family; StageStep step; StageModifier modifier = StageModifier::None; bool training = false; };
struct StageStepRow {
    StageStep step; std::string_view suffix; StageKind kind; StageRole role; GateOp gate;
    bool sampling; ProgressBand band;   // band: the 0-100 span http_server.cpp:8367-8397 gives today
};
inline constexpr std::array<StageStepRow, kStageStepCount> kStageSteps{{ ... }};
std::string op_tag(const StageOp&);   // "<family>_<suffix>[_load|_xfer]", "train_<family>_<suffix>", or the bare suffix
std::optional<StageOp> stage_op_from_tag(std::string_view);   // for the INI's deny_stages / prefer_stages only
```
- `Stage(JobId, StageOp, SchedulingClass, ModelRef)` replaces the `OpTag` constructor; `op_tag()` returns the
  string made once at construction (logs, `deny_stages`, the wire's `op_tag` fields keep the same words).
- `Stage::op()` returns the `StageOp`; `role()` reads the row (deleting `classify_stage`,
  `stage_role.hpp:11-27`, and its `component_group`, which returns its argument and has no caller that needs
  it: grep in step S1); `stage_kind_from_op_tag` and `op_tag_is_sampling` (`stage.cpp:699-815`) read the row.
- `GateOp` enum (`ClipLEncode, ClipGEncode, UnetSample, VaeEncode, VaeDecode, Esrgan, Bicubic, VideoEncode,
  Tag, BgRemove, Embed, TrainStep, None`) replaces `known_op_tags()`'s strings and `canonical_gate_op`;
  `op_groups()` becomes a table of `GateOp` sets; `allow_ops`/`deny_ops` are parsed into `std::set<GateOp>` at
  config load (unknown word: today's startup error). `gpu_allows_op(const GpuConfig&, const StageOp&)`;
  `training_capability_of(op)` is `op.training ? Capability::train_of(op.family) : none`; the family fence
  reads `op.family`; `kAux` matches `op.step`. `deny_stages`/`prefer_stages` keep raw tags (operator words)
  and compare `op_tag()` as today.
- The 108 comparisons become reads of `op.step`/`op.family`/`op.modifier` (e.g. `scheduler_driver.cpp:1192`
  `op.step == StageStep::TrainSegment`; `stage_decomposers.cpp:219` `op.family == LTX && op.step ==
  ImageEncode`; `anima_pipeline.cpp:1828-1830` read `op.step`).
- Progress bands (`http_server.cpp:8367-8397,8578`) read `row.band` (base and hires spans as today).
- `main.cpp:2561-2562`, `dispatcher.cpp:2426-2427`: `gpu_allows_op(g, StageOp{family, EncodeVideo})`.
- Bot: `enum StageKind` in `FoxBurrowWords.cs` (members = engine's, words = the DB enum's), parsed once in
  `OnStageTiming`; `FoxQueueStages._stage` keeps the word for the DB (the column is a MariaDB ENUM; its words
  do not change); `FoxDispatchStats` asks `kind is StageKind.LoadCheckpoint or ... or StageKind.BakeLora`
  through `StageKinds.IsLoad(kind)`, one function. An unknown word is stored as `UNKNOWN` as the engine does.

##### 5. The other vocabularies

| Concept | Engine | Bot |
|---|---|---|
| Job state | `to_wire(JobState)`/`job_state_from_wire`; every writer (`http_server.cpp:6285,7243,frame_for`, outbox `state`) and the REST filter use them; `TerminalRecord::state` is a `JobState` | `enum JobEventState { Queued, Assigned, Running, Done, Failed, Cancelled }`, parsed once in `OnJobEvent` and the outbox handler; `newSt ==` comparisons become enum compares |
| Hint / cold state | `enum class HintState { Warm, Loading, Queued, HostFull, Failed, UnknownModel, NotReady, Unsupported, BadArgs, Cancelled, Unknown }`; `HintAck::state` is a `HintState`; `http_server.cpp:2923` compares the enum; `cold_model`'s `state` written from it | `FoxBurrowWords.ParseHintState`; `FoxColdWait.NoteAck/NoteHintDeclined` take `HintState` |
| GPU health | `enum class GpuHealth { Healthy, Quarantined }` (`dispatcher.cpp:764`, `http_server.cpp:3454,3462`) | parsed in the status handler (`FoxBurrowWorker.cs:3436,3554`) |
| Features | `enum class BurrowFeature` with `kFeatureWords`; the welcome writes the table | `BurrowFeature` flags parsed once at welcome into `ImmutableHashSet<BurrowFeature>`; `Features.Contains("x")` → `Has(BurrowFeature.X)`; an unknown word is kept in a log line only |
| Frame types | `enum class FrameType` with words; the receive chain dispatches on the parsed value; `submit_<kind>` parsed into (Submit, ClaimKind) | `enum FrameType`; the receive switch is over the enum; `OnClaimResult` gets the enum (no `type == "claim_ok"`) |
| `error` frame | `of` written from `FrameType` | `of` parsed to `FrameType`; the `msg.Contains("'cache_map'")` fallback deleted (every engine since cache_map's introduction sends `of`; verified in step B0 against each burrow's welcome features) |
| Sampler / scheduler | `GenerateParams::sampler`/`scheduler` become `Sampler`/`SigmaScheduler` (and the video families' `VideoSampler`/`VideoScheduler` enums: euler, ancestral variants; beta schedules), parsed once in `parse_generate_query` (`http_server.cpp:4751-4760` already validates); `anima_pipeline.cpp:1369` `value_or` (a silent fallback) goes; `minimax_h3_pipeline.cpp:835,1017,1307,1322` and `ltx_pipeline.cpp:322` read the enum | unchanged (the bot sends the user's words; the engine parses them at intake, which is where user input is converted) |
| Plan discard reasons | `enum class DiscardReason` set where the reason is made; `plan_cache.cpp:796,1227-1232` read it; the text stays in the log | — |
| Queue status (DB) | — | `Enum.Parse<QueueStatus>` once at read (`FoxQueue.cs:3041`) |

##### 6. The bot's failure handling

- `FoxBurrowWords.cs` gains `ErrorClass` (moved from `ErrorClass.cs`, which is deleted; `ShouldRetry` becomes
  an exhaustive switch expression without `_`) and `ErrorReason` (members and order = the engine's), with
  `ToWire`/`ParseErrorClass`/`ParseErrorReason` as switch expressions.
- `sealed class BurrowJobFailure : Exception { ErrorClass Class; ErrorReason? Reason; IReadOnlyList<MissingItem>
  Missing; }` is built in `OnJobEvent`, `OnResultReady` (ok:false) and the outbox handler
  (`FoxBurrowWorker.cs:4768-4772`) and passed to `SetError` instead of `new Exception(text)` + `daemonClass`.
  `SetError(Exception ex, ...)`'s `daemonClass` parameter goes; it reads `ex as BurrowJobFailure`.
- `SetError` decides from the reason when present, with ONE exhaustive switch expression
  `ErrorReason → BotOutcome { Displaced, Capacity, NeverHere, Fatal, FatalLoraHint, Retry, BurrowDown, Cancelled }`
  (`Displaced` for `Displaced`; `Capacity` for every `capacity`/`oom_hard` reason; `NeverHere` for
  `wont_fit_forever`, `video_too_large_for_encoder`; `FatalLoraHint` for `bake_non_finite`,
  `conditioning_non_finite`; `Fatal` for the other `param_invalid`/`model_not_found` reasons; `BurrowDown` for
  `hardware_fault`; `Retry` for `unclassified`, `invariant`, `run_stall`, `library_internal`,
  `output_non_finite`, `scheduler_down`; `Cancelled` for `cancelled`). `model_absent` with `missing` follows
  3.1-3.4 (NoteAbsent + uncounted re-queue). The existing branches for each outcome are kept as they are; only
  their selection changes.
- Without a reason (a burrow without `error_reason_v1`): `ErrorClass` as today, plus the two text rules that
  still match a live engine text (`IsDisplacementError`, the "non-finite weights" hint), both moved into one
  method `LegacyReasonFromText(string)` returning `ErrorReason?`, called only when the burrow lacks the
  feature. Deleted at step B5.
- Deleted at once (dead or foreign-by-type): the `cold_infeasible` override (`FoxBurrowWorker.cs:5269-5271`),
  "NaN decode output", the Python-era strings, "ould not convert string to float". The bot's own transport
  failures are recognised by type (`HttpRequestException`, `SocketException`, `IOException` from the stream
  copy) in the one `catch` that makes them, which already knows what failed; the two Telegram codes stay as
  `RpcException` filters (`catch (RpcException rex) when (rex.Message is "CHANNEL_PRIVATE" or
  "CHAT_SEND_PHOTOS_FORBIDDEN")`) in a single `FoxTelegramErrors.IsUndeliverable(RpcException)` beside
  `FoxSendQueue.IsSlowModeWait` (`FoxSendQueue.cs:52`), the existing home of such tests.
- **The bot's own errors**: `sealed class FoxUserError : Exception { string Key; object? Args; }` with the
  English text as `Message` (stored in `error_str` as today). `FoxQueue.Dispatch.cs:1446-1506`,
  `FoxQueue.cs:4452`, `FoxQueue.Assist.cs` throw/pass it; `SetError` shows `strings.Get(Key, Args)`; the 13
  regexes and `LocalizeKnownError` are deleted. No string is added or changed in any resx.

##### 7. Exhaustiveness

- Engine: no `default:` in any switch over a project enum (`events.hpp:79` is the first to go); `-Wswitch` is
  already an error through `-Wall -Werror`. Every table has a `consteval` check that each enumerator appears
  exactly once (as `kTrafficKindWords`' `static_assert` does, `traffic_stats.hpp:66`), so an enumerator added
  without a row fails the build. Parsers return `std::optional` (never a default value).
- Bot: every `switch` over a shared enum is a switch expression with no `_` arm; CS8509 is an error; CS8524 off
  (owner decision 1). Parsers return `T?`; the caller handles null through `NoteUnknown` and a stated safe
  default per concept.
- Parity: the welcome's `vocabularies` object; the bot's one `CheckVocabularies(JsonElement)` (generalised from
  `FoxBurrowWorker.cs:3662-3680`) warns once per burrow per concept naming the words on either side.

##### 8. Rollout compatibility (engines and bots of two versions)

| Engine | Bot | Result |
|---|---|---|
| new | old | Every frame and word the old bot reads is unchanged: `error`, `error_class` (computed by the table, equal to today's class for every reason but `invariant`/`model_unusable`/`host_full`, whose changes are in the "Today" column and are corrections), `code`, `state`, `kind`, `features`. Added fields (`error_reason`, `vocabularies`) are ignored (`TryGetProperty`). The REST words change only for the test tools, updated with the engine. |
| old | new | No `error_reason_v1` feature: the bot uses `error_class` and `LegacyReasonFromText`, i.e. today's behaviour. |
| new | new | Full design. |

Order: engine on glucose; bot on the test bot; then the fleet and the prod bot on the owner's order; step B5
(delete the legacy text path) only after every burrow's welcome shows `error_reason_v1` (the bot logs the
burrows that lack it at each welcome, so the condition is read, not assumed).

#### Step-by-step implementation plan

Each step builds (engine: the normal build on glucose when the batch is complete, per the owner's build rules;
bot: `dotnet build` with warnings as errors) and leaves both programs compatible. Commit and push each step as
written. Item 9.2 is low on the list: it starts after Tiers 1-8 and after DESIGN 1.2 (1.3) and 3.1-3.4 are
built, because it rewrites the same functions.

**Engine**
- E0. Re-read every file:line here (they move). Run the scratch extractor again (Appendix A method) and
  regenerate the table if sites moved.
- E1. `failure.hpp/.cpp`: `ErrorReason`, the table, `Failure`, `JobFailure`, `RequestInvalid`,
  `ArenaOutOfMemory`, `LibraryFailure`, `classify_failure`, `cuda_error_reason` (switch written from the CUDA
  13.3 `driver_types.h`), `foreign_library_reason`. `ErrorClass` moves to `wire_words.hpp` (no `default`).
- E2. `Failure` through `WorkQueue` (`on_stage_failed`, `on_job_failed`, 30 callers), `Job`, `JobFailed`,
  `TerminalSnapshot`, `TerminalRecord`, the frames (`error_reason`, `vocabularies`, feature), REST words and
  the test tools.
- E3. Typed throws: the "reason attached" table, Appendix A's 26 converted sites, `HostCapacityUnavailable`/
  `CancelledSignal`/`NonFiniteConditioning`/`TrainPicturesMissing` on `JobFailure`. The script (`grep` of every
  `throw` in execution code whose text matches one of `classify_error`'s generic words) produces the list for
  the RequestInvalid / ModelUnusable / logic_error decision, each read and converted.
- E4. The runner, `Gpu::record_execution_failure`, the offline gate, `withdrawn_failure`, `run_prep_on_cpu`;
  delete `classify_error`, `is_sticky_gpu_fault`, `cuda_failure_text`, `dead_card_text`, `is_oom`,
  `is_byte_gate`, `GpuRecovery::execution_error`, the `[fb-class=]` tag, the texts' "rewritten to be matched"
  comments.
- E5. `RefusalCode`, `ClaimKind`, `build_job`, the frame parser, `train_picture` handler, REST filters,
  `TrafficKind` words.
- E6. `WorkClass`, `ParallelKey`, `HintState`, `GpuHealth`, `BurrowFeature`, `FrameType`, `JobState` words.
- E7. `StageOp`, `StageStep` table, `GateOp`, the 108 comparisons, progress bands; delete `classify_stage`,
  `canonical_gate_op`, `known_op_tags`, `stage_kind_from_op_tag`'s substring code.
- E8. `Sampler`/`SigmaScheduler`/video enums in `GenerateParams`; `DiscardReason`.
- E9. Code audit (the owner's rule: audit at stopping points), fixes, then the one build.

**Bot**
- B0. Read each burrow's welcome (test DB / logs, read-only) to confirm every live engine sends `of` on
  `unknown_command` and has 1718f9d (both facts the deletions rest on).
- B1. `FoxBurrowWords.cs`: `ErrorClass`, `ErrorReason`, `RefusalCode`, `JobEventState`, `HintState`,
  `GpuHealth`, `BurrowFeature`, `FrameType`, `StageKind`, `ClaimKind.Tag`; `NoteUnknown`; `CheckVocabularies`;
  delete `ErrorClass.cs`; `.editorconfig` per owner decision 1.
- B2. `BurrowJobFailure`, `SetError`'s reason switch, `LegacyReasonFromText`, `FoxUserError`; delete
  `_knownErrors`, the dead text rules, the `cold_infeasible` override.
- B3. `OnClaimResult` on `RefusalCode`; `ClaimReply.Code`; `NoInitLora`.
- B4. The parsed frame type, states, features, health, stage kinds.
- B5. (after the fleet rollout, on the owner's order) delete `LegacyReasonFromText` and every
  "burrow lacks error_reason_v1" branch.

#### Tests

Engine tests run on glucose with its daemon on the new build; bot tests on the test bot through Arden.

- **T1, the table** (`tests/failure_check.cpp`, under a second): each `ErrorReason` has one row; `to_wire` and
  `error_reason_from_wire` round-trip every reason; an unknown word gives `nullopt`; `wire_class` of each reason
  equals the "Today" column.
- **T2, the classifier** (same tool): one case per branch of `classify_failure`: a `JobFailure` of each reason;
  `ArenaOutOfMemory` with `budget` → capacity and with `map_failed`/`none` → byte-gate; a
  `c10::OutOfMemoryError`; `c10::AcceleratorError` with codes 2, 700, 710, 999, 46, 9 (invalid configuration);
  a `c10::Error` with "CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`", with
  "CUBLAS_STATUS_INTERNAL_ERROR", with "CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER"; a plain `TORCH_CHECK(false,
  "x")` → invariant; `std::bad_alloc` → host_full; `std::invalid_argument` → invariant; `std::runtime_error`
  → unclassified; a `JobFailure` whose message is "cancel_style.safetensors: unknown lora" → model_unknown (the
  text no longer matters).
- **T3, the type survives torch.** A case in `tests/failure_check.cpp` run on glucose: with a small private
  arena budget (the existing arena test harness under `tests/` builds one), allocate a tensor larger than the
  budget through an ATen op (`at::empty` then `at::add` into it) and again inside `at::parallel_for`; catch at
  the top. Pass: the dynamic type is `ArenaOutOfMemory` and `refused_by` is `budget`; and
  `classify_failure(std::current_exception())` gives `arena_refusal_capacity`. Fail on either path: the
  thread-local slot of the Risks section is then the path's carrier, and the case is repeated to prove it.
- **T4, a non-OOM failure takes no ladder.** Fault injection on a prod-serving burrow is forbidden (owner rule),
  so this is proven in two parts: (a) a unit case in `tests/failure_check.cpp` calls the runner's decision
  function (`runner_action`) for every reason and checks that only `device_oom` and `arena_refusal_*` give
  `EvictAndRetry`; (b) on glucose, after the final testset run, grep the log: every `OOM on stage ...
  hard-evicted` line is preceded, for the same stage, by a failure whose reason word is `device_oom` or
  `arena_refusal_*` (the runner logs the reason word with each failure).
- **T5, wire on glucose.** A job naming an unknown LoRA through Arden on the test bot: the job event carries
  `error_class: model_not_found`, `error_reason: model_unknown`, unchanged `error` text; the test bot fails it
  FATAL as today. The welcome shows `error_reason_v1` and `vocabularies`.
- **T6, old bot, new engine.** Before B1, the test bot (old build) against the new glucose: the same job and a
  cancelled job behave exactly as before (log lines compared with the same test on the old engine).
- **T7, new bot, old engine.** The new test bot against sucrose's welcome replayed from its log into the bot's
  parser (a unit test of `CheckVocabularies` and `LegacyReasonFromText` on recorded frames; no connection to
  prod): no reason present → `ErrorClass` path; displacement text → `Displaced`.
- **T8, refusal codes.** Unit test of `OnClaimResult` over every `RefusalCode` word plus one unknown word
  (outcome `AffinityStale`, one warning in 60 s).
- **T9, job kinds.** Through the testset driver on glucose: one job of each kind by WS submit, WS claim and REST;
  each is accepted and finishes; a bad kind answers `unknown_kind` on all three paths.
- **T10, op tags.** At boot, a self-check (debug log) prints `op_tag(op)` for every row and family that has a
  pipeline, and asserts `stage_op_from_tag(op_tag(op)) == op`; the testset's stage_timing rows carry the same
  `stage` words as the previous build (compare one run's `queue_stages` rows on the test DB, read-only), and no
  `UNKNOWN` appears.
- **T11, gate ops.** On glucose, a card with `deny_ops = vae_decode` in a scratch INI loaded by the config unit
  tool (no daemon restart): `gpu_allows_op` refuses every VAE-decode step of every family and allows the rest;
  the same table as `canonical_gate_op` gave before (printed by the old build's tool for comparison).
- **T12, user errors localized.** On the test bot with Arden's language set to German: a job no burrow can run
  shows the German `Queue.Err.NoWorkerForUpscale` exactly as before the change.
- At the end of the tier: one testset run on glucose.

#### Risks

- **A reason's class differs from today's class** and changes what the bot does. Prevented: T1 checks every row
  against the "Today" column; the three intended changes are listed (`invariant` now always retryable,
  `model_unusable` now always model_not_found, `host_full` now capacity).
- **A throw site left without a reason** falls to `unclassified` (retryable, as today's fall-through) — never to
  a worse class — and logs one WARN with its text head, so the remaining ones are found on glucose and given a
  reason.
- **Torch wraps an exception and loses its type** (a library that catches and throws a new `c10::Error`).
  Detected by T3; if a path does it, that path's OOM is still `c10::OutOfMemoryError` (class device_oom, which
  takes the same ladder), so the worst case is that a byte-gate refusal on that path may torch. To close that
  case too, the arena also records `refused_by` in a thread-local slot at the throw (cleared at each stage
  start by the runner); `classify_failure` reads it when the caught type is only `c10::OutOfMemoryError`.
- **The cuda error switch misses a device-lost code** and calls it a job fault. Prevented: the switch is
  written from `driver_types.h` with every enumerator listed (no `default`: `cudaError_t` is a C enum, so
  `-Wswitch` checks it too).
- **Op tag words change by accident** and the bot's DB enum or an INI `deny_stages` stops matching. Prevented:
  T10 (round-trip and DB words compared), and `op_tag()` is built from the same suffixes the literals had.
- **Removing the runner's ladder for non-OOM failures** hides a real OOM that arrived as plain text. Prevented:
  every OOM path is typed (arena, `c10::OutOfMemoryError`, `AcceleratorError` code 2, cuBLAS/cuDNN ALLOC tokens,
  NVENC headroom as `LibraryFailure{Nvenc, NV_ENC_ERR_OUT_OF_MEMORY}` → DeviceOom).
- **An old bot meets a new refusal or reason word.** Reasons are additive and ignored by old bots; no new
  refusal code is sent (the enum lists today's words only).

#### Owner decisions

1. **C# exhaustiveness: turn CS8524 off so CS8509 catches a forgotten enum member.** The owner's rule is that
   every warning is an error and nullability is never suppressed. CS8524 is not a nullability warning; it fires
   on every enum switch expression that lists all named members (because `(E)42` is possible), and the only way
   to satisfy it, a `_ =>` arm, also silences CS8509, so a member added later compiles silently. Recommendation:
   `dotnet_diagnostic.CS8524.severity = none` in the bot's `.editorconfig` (one line, commented with this
   reason), CS8509 stays an error. Evidence: Microsoft's warning reference and the Roslyn discussion cited in
   Research. If refused: keep `_ => throw new UnreachableException()` arms and add a unit test that runs every
   enum value through every mapping (exhaustiveness at test time instead of build time). The design is written
   for the recommendation.
2. **Order of work.** The owner ranked 9.2 low and long-term. Recommendation: build it after Tiers 1-8, in the
   order E1-E9 / B1-B4, with B5 after the next fleet rollout; parts E2's REST words and B2's deletion of dead
   text rules are small and may go with any earlier engine or bot batch if the owner prefers.

#### Appendix A: every TORCH_CHECK, what it checks, and its class

Method. Each call was extracted with its condition and message by a parser that matches parentheses outside
string literals (scratch `tc/extract.py`), then classed by these rules, in order, with the overrides named:
1. `TORCH_CHECK_WITH(OutOfMemoryError, ...)` → **ArenaOom** (becomes `ArenaOutOfMemory`).
2. Message names a poisoned device → **CardDead** (`JobFailure(CardContextDead)`).
3. Message "exceeds its committed resource plan" → **PlanOverdraft**.
4. Condition tests a CUDA, cuBLAS(Lt) or NVENC status → **LibraryStatus**: `C10_CUDA_CHECK` for a
   `cudaError_t` (typed `AcceleratorError`), `LibraryFailure{CuBlasLt, status}` for cuBLASLt.
5. Condition is the stage's device claim, or the message says the device is unavailable → **CardUnavailable**.
6. Read by hand, the condition is about a model FILE's content → **ModelUnusable**
   (`bgremover_resource_plan.cpp:30`, `ltx_vae_resource_plan.cpp:23`, `ltx_text.cpp:268`,
   `upscaler_cache.cpp:147`, `nvfp4.cpp:37`, `flux2_dit.cpp:375`); a stage's own output is non-finite →
   **OutputNonFinite** (`video_encoder.cpp:2114`); the source card cannot fund a transfer → **CardFull**
   (`tensor_transfer.cpp:65`).
7. Everything else → **Invariant**: the tensors, plans, scopes and states one engine part hands another, the
   meta kernels that mirror ATen's own checks (`meta_operator_plan.cpp`), kernel argument contracts in `.cu`
   files, and boot configuration of the NVENC pool. These STAY `TORCH_CHECK`: a plain `c10::Error` is classed
   `invariant` by its type, never a card fault. Read by hand for request-derived conditions: the only
   candidates were `flux2_pipeline.cpp:71,74` (width/height multiple of 16), which intake guarantees by rounding
   every size to 64 (`http_server.cpp:4095-4097`), so they are invariants too. No TORCH_CHECK checks a request
   value.

Totals: 377 sites; Invariant 351, LibraryStatus 7, ModelUnusable 6, CardUnavailable 5, CardDead 4,
PlanOverdraft 1, ArenaOom 1, CardFull 1, OutputNonFinite 1.

| Site | What it checks (its message) | Class |
|---|---|---|
| `src/anima_fused.cu:358` | "anima fused: modulate tensor must be [B, 1, D] in the activation dtype" | Invariant |
| `src/anima_fused.cu:407` | "anima fused: expected a [B, L, D] activation" | Invariant |
| `src/anima_fused.cu:409` | "anima fused: too many rows for one launch" | Invariant |
| `src/anima_fused.cu:419` | "anima fused: the residual's update must match x" | Invariant |
| `src/anima_fused.cu:444` | "anima fused: unsupported dtype " input.scalar_type() | Invariant |
| `src/anima_fused.cu:493` | "residual_layer_norm_backward: the carried gradient must match x" | Invariant |
| `src/anima_fused.cu:503` | "residual_layer_norm_backward: stats do not belong to this input" | Invariant |
| `src/anima_fused.cu:523` | "residual_layer_norm_backward: unsupported dtype " input.scalar_type() | Invariant |
| `src/anima_fused.cu:548` | "layer_norm_mod_backward_mod: stats do not belong to this input" | Invariant |
| `src/anima_fused.cu:566` | "layer_norm_mod_backward_mod: unsupported dtype " input.scalar_type() | Invariant |
| `src/anima_fused.cu:591` | "qk_norm_rope: unsupported input" | Invariant |
| `src/anima_fused.cu:596` | "qk_norm_rope: too many rows for one launch" | Invariant |
| `src/anima_fused.cu:598` | "qk_norm_rope: weight must be [Dh]" | Invariant |
| `src/anima_fused.cu:602` | "qk_norm_rope: cos/sin must be [L, Dh]" | Invariant |
| `src/anima_fused.cu:644` | "qk_norm_rope: unsupported dtype " in.x.scalar_type() | Invariant |
| `src/anima_fused.cu:657` | "qk_norm_rope_backward: grad must be [B, H, L, Dh]" | Invariant |
| `src/anima_fused.cu:694` | "qk_norm_rope_backward: unsupported dtype " in.x.scalar_type() | Invariant |
| `src/anima_pipeline.cpp:1332` | "Anima inpaint denoise requires staged clean latent and keep mask" | Invariant |
| `src/anima_pipeline.cpp:1334` | "Anima inpaint conditioning disagrees with the denoise input" | Invariant |
| `src/bgremover_cache.cpp:100` | "bgremover '" label_ "': host master is absent -- produce_host_master() did not run before m... | Invariant |
| `src/bgremover_resource_plan.cpp:30` | "BiRefNet prepared source does not match its module" | ModelUnusable |
| `src/block_prefetcher.cpp:50` | "BlockPrefetcher: prepared host source is required" | Invariant |
| `src/block_prefetcher.cpp:124` | "BlockPrefetcher: prepared host source is missing" | Invariant |
| `src/block_prefetcher.cpp:132` | "prefetch: missing prepared tensor " *mapped | Invariant |
| `src/block_prefetcher.cpp:133` | "prefetch: prepared tensor representation differs from module: " *mapped | Invariant |
| `src/block_prefetcher.cpp:145` | "BlockPrefetcher: prepared host source is required" | Invariant |
| `src/cuda_allocator.cpp:470` | "fb: device " dev " memory is poisoned (dying context) — job must reroute, device is going o... | CardDead |
| `src/cuda_allocator.cpp:483` | "stage allocation exceeds its committed resource plan on device " dev " (requested " n " byt... | PlanOverdraft |
| `src/cuda_allocator.cpp:613` | "CUDA out of memory. Tried to allocate " n >> 20 " MiB on device " dev " (fb arena: budget "... | ArenaOom |
| `src/cuda_allocator.cpp:624` | "fb: allocate() with no fallback allocator" | Invariant |
| `src/cuda_allocator.cpp:664` | "fb: device " dev " memory is poisoned (dying context) — job must reroute, device is going o... | CardDead |
| `src/cuda_allocator.cpp:788` | "fb: device " dev " memory is poisoned (dying context) — job must reroute, device is going o... | CardDead |
| `src/cuda_allocator.cpp:813` | "fb: device " dev " memory is poisoned (dying context) — job must reroute, device is going o... | CardDead |
| `src/cuda_allocator.cpp:867` | "fb: stock allocator returned an already-live address" | Invariant |
| `src/cuda_allocator.cpp:909` | "fb: raw_alloc_with_stream with no fallback" | Invariant |
| `src/cuda_allocator.cpp:1077` | "fb: no live arena allocation contains " ptr | Invariant |
| `src/cuda_allocator.cpp:1243` | "fb: invalid private pool routing scope" | Invariant |
| `src/cuda_allocator.cpp:1251` | "fb: cannot acquire private pool reference" | Invariant |
| `src/cuda_allocator.cpp:1253` | "fb: no allocator for private pool" | Invariant |
| `src/cuda_allocator.cpp:1273` | "fb: invalid pool device" | Invariant |
| `src/cuda_allocator.cpp:1274` | "fb: unmatched private pool routing end" | Invariant |
| `src/cuda_allocator.cpp:1282` | "fb: invalid capture device" | Invariant |
| `src/cuda_allocator.cpp:1286` | "fb: capture requires session admission" | Invariant |
| `src/cuda_allocator.cpp:1289` | "fb: lost owned capture admission" | Invariant |
| `src/cuda_allocator.cpp:1300` | "fb: capture counter underflow" | Invariant |
| `src/cuda_allocator.cpp:1315` | "fb: private pool reference underflow" | Invariant |
| `src/cuda_allocator.cpp:1337` | "fb: a private external allocator cannot own carved arena VA" | Invariant |
| `src/cuda_allocator.cpp:1338` | "fb: cannot acquire private pool reference" | Invariant |
| `src/cuda_allocator.cpp:1349` | "fb: unknown private pool" | Invariant |
| `src/cuda_allocator.cpp:1359` | "fb: unknown private pool" | Invariant |
| `src/cuda_allocator.cpp:1404` | "fb: missing native allocator for pool resource" | Invariant |
| `src/cuda_allocator.cpp:1422` | "fb: native allocation resource ownership requires its DataPtr" | Invariant |
| `src/cuda_allocator.cpp:1611` | "fb: VRAM is not shared across processes" | Invariant |
| `src/cuda_allocator.cpp:1615` | "fb: VRAM is not shared across processes" | Invariant |
| `src/cuda_allocator.cpp:1704` | "fb: allocateWithAddress is not supported on a VMM-carved device" | Invariant |
| `src/cuda_allocator.cpp:1708` | "fb: allocateWithAddress with no fallback" | Invariant |
| `src/embedder_cache.cpp:87` | "embedder '" label_ "': host master is absent" | Invariant |
| `src/flux2_dit.cpp:45` | "rope_axis: dim must be even" | Invariant |
| `src/flux2_dit.cpp:61` | "flux2 rope: stacked tensor has no dimensions" | Invariant |
| `src/flux2_dit.cpp:92` | "apply_rope: tensor has no dimensions" | Invariant |
| `src/flux2_dit.cpp:94` | "apply_rope: last dim must be even" | Invariant |
| `src/flux2_dit.cpp:226` | "qkv_split: bad inner dim" | Invariant |
| `src/flux2_dit.cpp:375` | "Flux2DiT: sum(axes_dim) (" std::accumulate(params_.axes_dim.begin(), params_.axes_dim.end()... | ModelUnusable |
| `src/flux2_dit.cpp:468` | "Flux2DiT: guidance required when use_guidance_embed" | Invariant |
| `src/flux2_dit.cpp:483` | "flux2-dit: streaming requires a prepared host master" | Invariant |
| `src/flux2_dit.cpp:501` | "Flux2DiT: double_blocks[" index "] not a DoubleStreamBlock" | Invariant |
| `src/flux2_dit.cpp:509` | "Flux2DiT: single_blocks[" index - doubles "] not a SingleStreamBlock" | Invariant |
| `src/flux2_pipeline.cpp:71` | "Flux2: width must be a positive multiple of " kVaeStride " (got " width ")" | Invariant |
| `src/flux2_pipeline.cpp:74` | "Flux2: height must be a positive multiple of " kVaeStride " (got " height ")" | Invariant |
| `src/flux2_pipeline.cpp:499` | "Flux2 text execution requires prepared tokens" | Invariant |
| `src/flux2_vae.cpp:516` | "Flux2VAE::encode: encoder output spatial dims must be even (got " mean.size(2) "x" mean.siz... | Invariant |
| `src/flux2_vae.cpp:527` | "flux2_unpatch: z must have C divisible by 4 (got " z.size(1) ")" | Invariant |
| `src/fp8_native.cpp:59` | "FP8 metadata hardware query requires a native planning scope" | Invariant |
| `src/fp8_native.cpp:81` | "fp8_scaled_linear: input must have rank >= 2 (..., K)" | Invariant |
| `src/fp8_native.cpp:82` | "fp8_scaled_linear: weight must be 2-D (N, K)" | Invariant |
| `src/fp8_native.cpp:83` | "fp8_scaled_linear: weight_scale must be scalar per-tensor" | Invariant |
| `src/fp8_native.cpp:87` | "fp8_scaled_linear: weight in-dim must match input last dim" | Invariant |
| `src/fp8_quant.cu:201` | "fp8 quantise: input must be CUDA" | Invariant |
| `src/fp8_quant.cu:202` | "fp8 quantise: input must be bf16 or fp16, got " x.scalar_type() | Invariant |
| `src/fp8_quant.cu:410` | "fp8 LayerNorm: contiguous fp16 input" | Invariant |
| `src/fp8_quant.cu:413` | "fp8 LayerNorm: rows of 8k <= 2048 halves" | Invariant |
| `src/fp8_quant.cu:415` | "fp8 LayerNorm: rows of 8k <= 2048 halves" | Invariant |
| `src/fp8_quant.cu:417` | "fp8 LayerNorm: fp16 affine parameters of the row's width" | Invariant |
| `src/fp8_quant.cu:433` | "fp8 LayerNorm: 16-byte aligned input" | Invariant |
| `src/fp8_quant.cu:548` | "s8 rows: contiguous fp16 input" | Invariant |
| `src/fp8_quant.cu:551` | "s8 rows: rows of 8k <= 2048 halves" | Invariant |
| `src/fp8_quant.cu:553` | "s8 rows: rows of 8k <= 2048 halves" | Invariant |
| `src/fp8_quant.cu:556` | "s8 LayerNorm rows: fp16 affine parameters of the row's width" | Invariant |
| `src/fp8_quant.cu:567` | "s8 rows: 16-byte aligned input" | Invariant |
| `src/fp8_quant.cu:606` | "fp8 quantise: amax must be one fp32 on the input's device" | Invariant |
| `src/fp8_quant.cu:664` | "fp8::decode_e4m3: expected an e4m3 tensor" | Invariant |
| `src/fp8_quant.cu:665` | "fp8::decode_e4m3: unsupported dtype " dtype | Invariant |
| `src/fp8_quant.cu:669` | "fp8::decode_e4m3: expected a CUDA tensor" | Invariant |
| `src/fp8_quant.cu:686` | "fp8::scale_inplace: the scale must be one fp32 value" | Invariant |
| `src/fp8_quant.cu:689` | "fp8::scale_inplace: expected contiguous CUDA values and a scale on the same card" | Invariant |
| `src/fp8_quant.cu:702` | "fp8::scale_inplace: unsupported dtype " values.scalar_type() | Invariant |
| `src/fused_norm.cu:215` | what ": unsupported dtype " dtype | Invariant |
| `src/fused_norm.cu:239` | "rms_norm_mod_fused: CUDA only" | Invariant |
| `src/fused_norm.cu:253` | "rms_norm_mod_fused: row_map must be int32 [rows] on device" | Invariant |
| `src/fused_norm.cu:255` | "rms_norm_mod_fused: scale/shift width mismatch" | Invariant |
| `src/fused_norm.cu:257` | "rms_norm_mod_fused: weight width mismatch" | Invariant |
| `src/fused_norm.cu:259` | "rms_norm_mod_fused: geometry out of range" | Invariant |
| `src/fused_norm.cu:292` | "rms_norm_backward: CUDA or Meta only" | Invariant |
| `src/fused_norm.cu:293` | "rms_norm_backward: the gradient is not of the input's shape" | Invariant |
| `src/fused_norm.cu:307` | "rms_norm_backward: weight width mismatch" | Invariant |
| `src/fused_norm.cu:308` | "rms_norm_backward: the modulate's scale or row map does not fit the rows" | Invariant |
| `src/fused_norm.cu:312` | "rms_norm_backward: geometry out of range" | Invariant |
| `src/fused_norm.cu:447` | "geglu_fused_backward: expected h [..., 2*ffn] and grad [..., ffn]" | Invariant |
| `src/fused_norm.cu:450` | "geglu_fused_backward: CUDA or Meta only" | Invariant |
| `src/fused_norm.cu:478` | "geglu_fused_backward: unsupported dtype " h.scalar_type() | Invariant |
| `src/fused_norm.cu:486` | "geglu_fused: expected [..., 2*ffn] tensor" | Invariant |
| `src/fused_norm.cu:517` | "geglu_fused: unsupported dtype " h.scalar_type() | Invariant |
| `src/fused_norm.cu:528` | "SwiGLU shape mismatch" | Invariant |
| `src/fused_norm.cu:532` | "swiglu_fused: expected [..., 2*ffn] CUDA tensor" | Invariant |
| `src/fused_norm.cu:555` | "swiglu_fused: input has no dimensions" | Invariant |
| `src/fused_norm.cu:562` | "swiglu_fused_backward: expected h [..., 2*ffn] and grad [..., ffn]" | Invariant |
| `src/fused_norm.cu:564` | "swiglu_fused_backward: CUDA or Meta only" | Invariant |
| `src/fused_norm.cu:589` | "rms_norm_w_fused: CUDA tensors only" | Invariant |
| `src/fused_norm.cu:598` | "rms_norm_w_fused: weight width mismatch" | Invariant |
| `src/fused_norm.cu:601` | "rms_norm_w_fused: rows too wide for the narrow form" | Invariant |
| `src/fused_norm.cu:603` | "rms_norm_w_fused: geometry out of range" | Invariant |
| `src/gemma4_attention.cu:1094` | "gemma4 attention: prompt keys are formed in bf16" | Invariant |
| `src/gemma4_attention.cu:1120` | "gemma4 attention: more splits than the merge holds" | Invariant |
| `src/group_norm_nhwc.cu:572` | "NHWC group norm: the block form needs groups of one tile" | Invariant |
| `src/group_norm_nhwc.cu:621` | "NHWC group norm backward: the block form needs groups of one tile" | Invariant |
| `src/group_norm_nhwc.cu:669` | "NHWC group norm backward requires the forward's channels-last input and a gradient of its s... | Invariant |
| `src/group_norm_nhwc.cu:676` | "invalid NHWC group norm backward geometry" | Invariant |
| `src/group_norm_nhwc.cu:680` | "NHWC group norm backward geometry exceeds kernel index range" | Invariant |
| `src/group_norm_nhwc.cu:684` | "invalid NHWC group norm backward affine parameter" | Invariant |
| `src/group_norm_nhwc.cu:688` | "NHWC group norm backward: statistics do not belong to this input (dense fp32 [N, groups, 2]... | Invariant |
| `src/group_norm_nhwc.cu:739` | "NHWC group norm (fp8 out) requires rank-four CUDA/meta FP16/BF16 channels-last input" | Invariant |
| `src/group_norm_nhwc.cu:745` | "invalid NHWC group norm geometry" | Invariant |
| `src/group_norm_nhwc.cu:748` | "NHWC group norm geometry exceeds kernel index range" | Invariant |
| `src/group_norm_nhwc.cu:752` | "invalid NHWC group norm affine parameter" | Invariant |
| `src/group_norm_nhwc.cu:779` | "NHWC group norm requires rank-four CUDA/meta FP16/BF16 channels-last input" | Invariant |
| `src/group_norm_nhwc.cu:785` | "invalid NHWC group norm geometry" | Invariant |
| `src/group_norm_nhwc.cu:788` | "NHWC group norm geometry exceeds kernel index range" | Invariant |
| `src/group_norm_nhwc.cu:792` | "invalid NHWC group norm affine parameter" | Invariant |
| `src/h3_vdn_kernels.cu:427` | "dwconv5x5_nhwc: x [F,gh,gw,C] bf16" | Invariant |
| `src/h3_vdn_kernels.cu:429` | "dwconv5x5_nhwc: w must be [C,25]" | Invariant |
| `src/h3_vdn_kernels.cu:450` | "tconv_act: x [F,L,C] bf16" | Invariant |
| `src/h3_vdn_kernels.cu:452` | "tconv_act: head_dim must be a multiple of 32" | Invariant |
| `src/h3_vdn_kernels.cu:454` | "tconv_act: C != heads*head_dim" | Invariant |
| `src/h3_vdn_kernels.cu:455` | "tconv_act: nothing to produce" | Invariant |
| `src/h3_vdn_kernels.cu:463` | "tconv_act: scale must be [F*L, H]" | Invariant |
| `src/h3_vdn_kernels.cu:467` | "tconv_act: w_tm must be [C,5]" | Invariant |
| `src/h3_vdn_kernels.cu:498` | "epilogue: readout [F,H,L,d] bf16" | Invariant |
| `src/h3_vdn_kernels.cu:501` | "epilogue: gate_pre [F*L, H*d]" | Invariant |
| `src/h3_vdn_kernels.cu:528` | "gather_bridge: lap [F+1,H,dk]" | Invariant |
| `src/h3_vdn_kernels.cu:531` | "gather_bridge: out dtype must be f32 or bf16" | Invariant |
| `src/h3_vdn_kernels.cu:555` | "spd_inverse_i_plus: [..., d, d] fp32" | Invariant |
| `src/h3_vdn_kernels.cu:557` | "spd_inverse_i_plus: d must be 128" | Invariant |
| `src/h3_vdn_kernels.cu:575` | "affine_scan_both: T [F,H,dk,dk], I [F,H,dv,dk], start [H,dv,dk]" | Invariant |
| `src/h3_vdn_kernels.cu:576` | "fp32" | Invariant |
| `src/h3_vdn_kernels.cu:577` | "affine_scan_both: d must be 128" | Invariant |
| `src/h3_vdn_kernels.cu:599` | "bf16_gemm_tn_f32: xs [N,L,dk], ys [N,L,dv]" | Invariant |
| `src/h3_vdn_kernels.cu:601` | "bf16 inputs" | Invariant |
| `src/inpaint_common.cpp:20` | "CPU mask resize requires float32 storage" | Invariant |
| `src/inpaint_common.cpp:55` | "CPU mask feather received a device tensor" | Invariant |
| `src/inpaint_common.cpp:155` | "crop region mask does not match its declared geometry" | Invariant |
| `src/int8_convrot.cu:362` | "int8-convrot: expected a 2-D activation, got " x.dim() "-D" | Invariant |
| `src/int8_convrot.cu:363` | "int8-convrot: only group size " kGroupSize " is implemented, got " group_size | Invariant |
| `src/int8_convrot.cu:366` | "int8-convrot: input features " K " not divisible by group size " group_size | Invariant |
| `src/int8_convrot.cu:456` | "int8-convrot: weight must be int8 [N, K]" | Invariant |
| `src/int8_convrot.cu:473` | "int8-convrot: weight must be int8, got " weight.scalar_type() | Invariant |
| `src/int8_convrot.cu:475` | "int8-convrot: weight must be [N, K]" | Invariant |
| `src/int8_convrot.cu:485` | "int8-convrot: transposed weight " weight.size(0) "x" weight.size(1) " does not belong to a ... | Invariant |
| `src/int8_convrot.cu:489` | "int8-convrot: input features " input.size(-1) " != weight K " K | Invariant |
| `src/int8_convrot.cu:580` | "int8-convrot: weight scale must be scalar or per-output-channel, got " cs.numel() " for N=" N | Invariant |
| `src/int8_convrot.cu:634` | "int8-convrot: Hadamard size must be a power of two, got " size | Invariant |
| `src/int8_convrot.cu:638` | "int8-convrot: Hadamard size must be a power of FOUR, got " size | Invariant |
| `src/int8_convrot.cu:654` | "int8-convrot: weight must be [N, K]" | Invariant |
| `src/int8_convrot.cu:657` | "int8-convrot: K " K " not divisible by group size " group_size | Invariant |
| `src/int8_convrot.cu:744` | "grouped int8: qdata must be CUDA int8 [N, K*bits/8]" | Invariant |
| `src/int8_convrot.cu:746` | "grouped int8: s_rel must be CUDA float8_e4m3fn [N, K/group]" | Invariant |
| `src/int8_convrot.cu:749` | "grouped int8: group_size must be even (two columns of one byte share a group)" | Invariant |
| `src/int8_convrot.cu:753` | "grouped int8: s_rel rows mismatch" | Invariant |
| `src/int8_convrot.cu:757` | "grouped int8: packed width " cols " holds K=" k " at neither 4 nor 6 bits" | Invariant |
| `src/int8_convrot.cu:759` | "grouped int8: 6-bit K=" k " is not a multiple of 4" | Invariant |
| `src/int8_convrot.cu:761` | "grouped int8: 6-bit storage is uniform and takes no codebook" | Invariant |
| `src/ltx_dit.cpp:897` | "ltx-dit: streamed execution requires a prepared host master" | Invariant |
| `src/ltx_dit.cpp:936` | "ltx-dit load_block: no source" | Invariant |
| `src/ltx_dit.cpp:1674` | "LTX graph " output " presence mismatch" | Invariant |
| `src/ltx_dit.cpp:1676` | "LTX graph " output " representation mismatch" | Invariant |
| `src/ltx_dit.cpp:1685` | "LTX graph " output " verification failed: maximum difference " difference " exceeds " toler... | Invariant |
| `src/ltx_pipeline.cpp:266` | "ltx_patchify expects [B,T,C,h,w]; got dim=" latent.dim() | Invariant |
| `src/ltx_pipeline.cpp:287` | "ltx_unpatchify expects [B,L,C]" | Invariant |
| `src/ltx_pipeline.cpp:289` | "ltx_unpatchify: tokens " fb::sizes_text(tokens) " are not T*h*w" | Invariant |
| `src/ltx_pipeline.cpp:362` | "LTX text representation has no selected plan" | Invariant |
| `src/ltx_pipeline.cpp:651` | "LTX connector has no prepared source" | Invariant |
| `src/ltx_pipeline.cpp:657` | "LTX connector requires prepared host weights" | Invariant |
| `src/ltx_pipeline.cpp:674` | "LTX audio connector has no prepared source" | Invariant |
| `src/ltx_pipeline.cpp:680` | "LTX audio connector requires prepared host weights" | Invariant |
| `src/ltx_pipeline.cpp:695` | "LTX DiT requires a committed execution plan" | Invariant |
| `src/ltx_pipeline.cpp:697` | "LTX DiT has no prepared source" | Invariant |
| `src/ltx_pipeline.cpp:707` | "LTX DiT requires prepared host weights" | Invariant |
| `src/ltx_pipeline.cpp:782` | "LTX connector requires its declared stage input" | Invariant |
| `src/ltx_pipeline.cpp:1031` | "ltx: packed guide size mismatch" | Invariant |
| `src/ltx_pipeline.cpp:1260` | "LTX graph owner requires its weight identity" | Invariant |
| `src/ltx_pixel_norm.cu:49` | "invalid LTX normalization padding" | Invariant |
| `src/ltx_pixel_norm.cu:51` | "LTX PixelNorm metadata requires contiguous NCDHW input" | Invariant |
| `src/ltx_pixel_norm.cu:59` | "LTX PixelNorm requires contiguous CUDA NCDHW input" | Invariant |
| `src/ltx_pixel_norm.cu:65` | "LTX PixelNorm has no physical device arena" | Invariant |
| `src/ltx_pixel_norm.cu:67` | "LTX PixelNorm device is unavailable" | CardUnavailable |
| `src/ltx_pixel_norm.cu:80` | "unsupported LTX PixelNorm dtype" | Invariant |
| `src/ltx_resource_plan.cpp:234` | "LTX block ownership exceeds resident representation" | Invariant |
| `src/ltx_resource_plan.cpp:272` | "LTX stage lost its admitted generation attempt" | Invariant |
| `src/ltx_resource_plan.cpp:303` | "LTX text plan requires CPU-prepared embeddings" | Invariant |
| `src/ltx_resource_plan.cpp:350` | "LTX connectors require one context" | Invariant |
| `src/ltx_resource_plan.cpp:370` | "LTX DiT plan takes a context and an optional guide" | Invariant |
| `src/ltx_tae.cpp:156` | "LtxTinyAE::encode expects [B,T,3,H,W]; got dim=" x.dim() | Invariant |
| `src/ltx_tae.cpp:175` | "LtxTinyAE::decode expects [B,T,128,h,w]; got dim=" z.dim() | Invariant |
| `src/ltx_tae.cpp:189` | "LtxTinyAE::decode needs > " trim " output frames to trim; got " out.size(1) | Invariant |
| `src/ltx_text.cpp:45` | "LTX projection requires a committed resource plan" | Invariant |
| `src/ltx_text.cpp:52` | "LTX resident projection has no resident weights" | Invariant |
| `src/ltx_text.cpp:68` | "LTX projection streaming requires final contiguous CPU rows" | Invariant |
| `src/ltx_text.cpp:71` | "LTX streamed projections require their stage-owned ring" | Invariant |
| `src/ltx_text.cpp:265` | "LTX text load requires its selected projection representation" | Invariant |
| `src/ltx_text.cpp:268` | "missing LTX text projection: " key | ModelUnusable |
| `src/ltx_text.cpp:299` | "ltx-text: expected [B,states,T,H]" | Invariant |
| `src/ltx_text.cpp:343` | "ltx-text: no audio_aggregate_embed loaded" | Invariant |
| `src/ltx_text.cpp:344` | "ltx-text: encode_audio needs encode()'s hidden stack" | Invariant |
| `src/ltx_vae.cpp:216` | "ltx-vae encode: expected [B,T,3,H,W]" | Invariant |
| `src/ltx_vae.cpp:353` | "ltx-vae: invalid tiled decode geometry" | Invariant |
| `src/ltx_vae.cpp:554` | "ltx-vae: expected [B,T,C,h,w]" | Invariant |
| `src/ltx_vae.cpp:569` | "ltx-vae: the last stage is windowed in its own frames" | Invariant |
| `src/ltx_vae_resource_plan.cpp:23` | "LTX VAE prepared storage does not match its module" | ModelUnusable |
| `src/meta_operator_plan.cpp:52` | "metadata storage growth has no allocator" | Invariant |
| `src/meta_operator_plan.cpp:107` | "nan_to_num requires matching input and output dtypes" | Invariant |
| `src/meta_operator_plan.cpp:124` | "absolute value cannot cast its result to the output dtype" | Invariant |
| `src/meta_operator_plan.cpp:184` | "Boolean inputs not supported for relu" | Invariant |
| `src/meta_operator_plan.cpp:188` | "Boolean inputs not supported for relu" | Invariant |
| `src/meta_operator_plan.cpp:197` | "group norm channels must be divisible by groups" | Invariant |
| `src/meta_operator_plan.cpp:198` | "group norm weight must have one value per channel" | Invariant |
| `src/meta_operator_plan.cpp:200` | "group norm bias must have one value per channel" | Invariant |
| `src/meta_operator_plan.cpp:202` | "native CUDA group norm requires contiguous input" | Invariant |
| `src/meta_operator_plan.cpp:203` | "group norm input geometry is inconsistent" | Invariant |
| `src/meta_operator_plan.cpp:204` | "native CUDA group norm requires floating-point input" | Invariant |
| `src/meta_operator_plan.cpp:207` | "native CUDA group norm requires affine tensors matching its input dtype" | Invariant |
| `src/meta_operator_plan.cpp:272` | "1D tensors expected, but got " self.dim() "D and " other.dim() "D tensors" | Invariant |
| `src/meta_operator_plan.cpp:274` | "dot : expected both vectors to have same dtype, but found " self.scalar_type() " and " othe... | Invariant |
| `src/meta_operator_plan.cpp:276` | "inconsistent tensor size, expected tensor [" self.numel() "] and src [" other.numel() "] to... | Invariant |
| `src/meta_operator_plan.cpp:282` | "flip does not support packed quantized input" | Invariant |
| `src/meta_operator_plan.cpp:290` | "reflection_pad2d requires rank three or four and four padding values" | Invariant |
| `src/meta_operator_plan.cpp:295` | "reflection_pad2d requires nonempty channel and spatial dimensions" | Invariant |
| `src/meta_operator_plan.cpp:297` | "reflection_pad2d padding must be smaller than its input dimension" | Invariant |
| `src/meta_operator_plan.cpp:302` | "reflection_pad2d output dimensions are invalid" | Invariant |
| `src/meta_operator_plan.cpp:315` | "index_select: index must be a vector or scalar" | Invariant |
| `src/meta_operator_plan.cpp:316` | "index_select: index must have int32 or int64 dtype" | Invariant |
| `src/meta_operator_plan.cpp:319` | "index_select: dimension out of range" | Invariant |
| `src/meta_operator_plan.cpp:323` | "index_select: scalar input requires one index" | Invariant |
| `src/minimax_h3_dit.cpp:1786` | "h3-dit: streamed execution requires a prepared host master" | Invariant |
| `src/minimax_h3_vae.cpp:524` | "minimax-h3 vae spatial tile must be non-negative" | Invariant |
| `src/minimax_h3_vae.cpp:528` | "minimax-h3 vae requires its trained spatial window geometry" | Invariant |
| `src/minimax_h3_vae.cpp:622` | "minimax-h3 vae tile must align to the latent grid" | Invariant |
| `src/moss_dit.cpp:401` | "MOSS reference keys are not in the dtype their storage was laid out in" | Invariant |
| `src/moss_kernels.cu:273` | who ": unsupported dtype " type | Invariant |
| `src/moss_kernels.cu:280` | "causal_conv_silu: x must be bf16 [T, C] with unit column stride" | Invariant |
| `src/moss_kernels.cu:282` | "causal_conv_silu: the weight must be [C, ...]" | Invariant |
| `src/moss_kernels.cu:285` | "causal_conv_silu: kernel width 4 over the first channels" | Invariant |
| `src/moss_kernels.cu:290` | "causal_conv_silu: CUDA tensors on one device" | Invariant |
| `src/moss_kernels.cu:308` | "gated_delta_prefill: conv must be bf16 [T, C]" | Invariant |
| `src/moss_kernels.cu:310` | "gated_delta_prefill: conv width does not hold q, k and v" | Invariant |
| `src/moss_kernels.cu:312` | "gated_delta_prefill: ab must be bf16 [T, 2*Hv]" | Invariant |
| `src/moss_kernels.cu:314` | "gated_delta_prefill: z must be [T, Hv*Dv]" | Invariant |
| `src/moss_kernels.cu:316` | "gated_delta_prefill: value heads must be a multiple of key heads" | Invariant |
| `src/moss_kernels.cu:317` | "gated_delta_prefill: head width 128 only" | Invariant |
| `src/moss_kernels.cu:321` | "gated_delta_prefill: CUDA tensors on one device" | Invariant |
| `src/moss_kernels.cu:339` | "situ: expected [..., 2F]" | Invariant |
| `src/moss_kernels.cu:345` | "situ: CUDA only" | Invariant |
| `src/moss_kernels.cu:365` | "qk_norm_rope: x must be [N, >= col + H*128] with unit column stride" | Invariant |
| `src/moss_kernels.cu:367` | "qk_norm_rope: head width 128 only" | Invariant |
| `src/moss_kernels.cu:369` | "qk_norm_rope: cos/sin must be fp32 [N, 64]" | Invariant |
| `src/moss_kernels.cu:376` | "qk_norm_rope: CUDA tensors on one device" | Invariant |
| `src/moss_kernels.cu:398` | "rms_norm_modulate: x must be contiguous [N, C]" | Invariant |
| `src/moss_kernels.cu:400` | "rms_norm_modulate: weight/scale/shift must hold C values" | Invariant |
| `src/moss_kernels.cu:406` | "rms_norm_modulate: CUDA tensors on one device" | Invariant |
| `src/nvfp4.cpp:37` | "nvfp4: blocked scale has " stored.numel() " elements, expected " padded_rows * padded_cols ... | ModelUnusable |
| `src/nvfp4_native.cpp:29` | "invalid BLASLt planning device" | Invariant |
| `src/nvfp4_native.cpp:32` | "BLASLt planning handle was not initialized before boot budget seal" | Invariant |
| `src/nvfp4_native.cpp:39` | "invalid BLASLt planning device" | Invariant |
| `src/nvfp4_native.cpp:45` | "BLASLt planning handle initialization failed: " at::cuda::blas::_cublasGetErrorEnum(status) | LibraryStatus |
| `src/nvfp4_native.cpp:58` | "nvfp4: " operation " failed: " at::cuda::blas::_cublasGetErrorEnum(status) | LibraryStatus |
| `src/nvfp4_native.cpp:118` | "nvfp4: invalid planned GEMM geometry" | Invariant |
| `src/nvfp4_native.cpp:129` | "nvfp4: planning requires a managed physical arena" | Invariant |
| `src/nvfp4_native.cpp:131` | "nvfp4: algorithm planning device is unavailable or capturing" | CardUnavailable |
| `src/nvfp4_native.cpp:154` | "nvfp4: algorithm selection failed for cuda:" device  m "x" n "x" k " bias=" with_bias " wor... | LibraryStatus |
| `src/nvfp4_native.cpp:157` | "nvfp4: no supported planned GEMM algorithm for " m "x" n "x" k | LibraryStatus |
| `src/nvfp4_native.cpp:197` | "NVFP4 metadata hardware query requires a native planning scope" | Invariant |
| `src/nvfp4_native.cpp:215` | "NVFP4 metadata execution requires a native planning scope" | Invariant |
| `src/nvfp4_native.cpp:232` | "nvfp4: input must be a CUDA bf16 tensor of rank >= 2" | Invariant |
| `src/nvfp4_native.cpp:236` | "nvfp4: packed weights must be contiguous and on the input device" | Invariant |
| `src/nvfp4_native.cpp:239` | "nvfp4: blocked scales must be contiguous e4m3 on the input device" | Invariant |
| `src/nvfp4_native.cpp:242` | "nvfp4: global scale must be a scalar on the input device" | Invariant |
| `src/nvfp4_native.cpp:245` | "nvfp4: inconsistent packed dimensions" | Invariant |
| `src/nvfp4_native.cpp:247` | "nvfp4: empty matrix" | Invariant |
| `src/nvfp4_native.cpp:248` | "nvfp4: weight scale storage is smaller than the padded block layout" | Invariant |
| `src/nvfp4_native.cpp:261` | "nvfp4: GEMM geometry was omitted from the committed stage plan" | Invariant |
| `src/nvfp4_native.cpp:264` | "nvfp4: GPU stage has no committed resource plan" | Invariant |
| `src/nvfp4_native.cpp:269` | "nvfp4: execution requires a managed physical arena" | Invariant |
| `src/nvfp4_native.cpp:271` | "nvfp4: execution device is unavailable" | CardUnavailable |
| `src/nvfp4_native.cpp:283` | "nvfp4: inconsistent bias" | Invariant |
| `src/nvfp4_quant.cu:186` | "quant_activation_cuda: input must be bf16" | Invariant |
| `src/nvfp4_quant.cu:189` | "quant_activation_cuda: K=" K " must be a multiple of " kBlock | Invariant |
| `src/nvfp4_quant.cu:266` | "NVFP4 dequantization requires its exact packed layout" | Invariant |
| `src/nvfp4_quant.cu:269` | "NVFP4 dequantization requires its exact packed layout" | Invariant |
| `src/nvfp4_quant.cu:275` | "NVFP4 block-scale storage has the wrong padded layout" | Invariant |
| `src/nvfp4_quant.cu:278` | "NVFP4 dequantization has no managed arena" | Invariant |
| `src/nvfp4_quant.cu:280` | "NVFP4 dequantization device is unavailable" | CardUnavailable |
| `src/nvfp4_w4a16.cu:309` | "nvfp4_w4a16: CUDA only" | Invariant |
| `src/nvfp4_w4a16.cu:310` | "nvfp4_w4a16: weight must be 2-D" | Invariant |
| `src/nvfp4_w4a16.cu:317` | "nvfp4_w4a16: x inner " x_bf16.size(-1) " != weight K " K | Invariant |
| `src/nvfp4_w4a16.cu:319` | "nvfp4_w4a16: K=" K " must be a multiple of " kPerThr | Invariant |
| `src/nvfp4_w4a16.cu:321` | "nvfp4_w4a16: scale must be [N, K/16] and UNswizzled" | Invariant |
| `src/qwen3_encoder.cpp:90` | "qwen3 stream: prepared host master is missing" | Invariant |
| `src/qwen3_encoder.cpp:99` | "qwen3 stream: prepared host master is missing" | Invariant |
| `src/qwen3_encoder.cpp:355` | "Qwen3 FP8 scale was not prepared as one Float32 value" | Invariant |
| `src/qwen3_encoder.cpp:375` | "Qwen3 direct weight was not prepared in its execution representation: " file_key | Invariant |
| `src/qwen3_encoder.cpp:548` | "Qwen3 stream layout requires a Meta device" | Invariant |
| `src/qwen3_encoder.cpp:559` | "diffusion text materialization requires a prepared host source" | Invariant |
| `src/qwen3_encoder.cpp:691` | "encode_concat_layers: layer idx " idx " out of range [0, " N ")" | Invariant |
| `src/qwen3_encoder.cpp:708` | "encode_concat_layers: layer " wanted[j] " not captured" | Invariant |
| `src/qwen3_encoder.cpp:725` | "encode_embeds_mrope: embeds must be [B, T, H]" | Invariant |
| `src/qwen3_encoder.cpp:734` | "encode_embeds_mrope: deepstack features without a visual mask" | Invariant |
| `src/qwenimage_vae.cpp:358` | "QwenImageVAE::decode expects a 4D or 5D latent; got dim=" z.dim() | Invariant |
| `src/qwenimage_vae.cpp:379` | "QwenImageVAE::encode expects a 4D or 5D image; got dim=" x.dim() | Invariant |
| `src/regional.cpp:312` | "build_region_masks: regions empty" | Invariant |
| `src/regional.cpp:365` | "RegionalAttnState: region_masks not set" | Invariant |
| `src/s3_dit.cpp:808` | "s3-dit: streaming requires a prepared host master" | Invariant |
| `src/sdxl_components.cpp:499` | "SDXL fp8 conv quantise needs a contiguous 4-D weight" | Invariant |
| `src/sdxl_components.cpp:658` | "SDXL fp8 host quantise: `into` must match the matrix" | Invariant |
| `src/sdxl_components.cpp:673` | "SDXL fp8 host quantise needs a contiguous source" | Invariant |
| `src/sdxl_components.cpp:831` | "SDXL s8 linear quantise needs a contiguous half/bf16/float weight: " name | Invariant |
| `src/sdxl_components.cpp:847` | "SDXL fp8 conv quantise needs a contiguous half/bf16/float weight: " name | Invariant |
| `src/sdxl_components.cpp:884` | "SDXL fp8 host quantise needs a contiguous source: " name | Invariant |
| `src/sdxl_fp8_gemm.cu:476` | "GEGLU interleave needs 2W rows with W a multiple of " group | Invariant |
| `src/stage_resource_plan.cpp:506` | "stage resource planning requires a managed physical device" | Invariant |
| `src/stage_resource_plan.cpp:508` | "stage resource planning device is unavailable" | CardUnavailable |
| `src/stage_resource_plan.cpp:511` | "could not query stage planning CUDA context" | Invariant |
| `src/tensor_transfer.cpp:58` | "cross-card tensor normalization requires a managed source arena" | Invariant |
| `src/tensor_transfer.cpp:65` | "source card cannot fund strided cross-card transfer normalization" | CardFull |
| `src/text_embedder.cpp:269` | "text embedder '" label_ "': host master is absent" | Invariant |
| `src/unet.cpp:276` | "CrossAttention: inner_dim mismatch (" inner " vs " H * D ")" | Invariant |
| `src/unet.cpp:345` | "Regional: no uncond text embeds and no uncond region embeds" | Invariant |
| `src/upscaler_cache.cpp:124` | "upscaler '" label_ "': host master is absent -- produce_host_master() did not run before ma... | Invariant |
| `src/upscaler_cache.cpp:147` | "upscaler host source missing " parameter.key() | ModelUnusable |
| `src/upscaler_cache.cpp:152` | "upscaler '" label_ "': host master is missing " st.missing.size() " tensor(s), first '" st.... | Invariant |
| `src/video_encoder.cpp:1343` | "NVENC boot input initialization failed" | LibraryStatus |
| `src/video_encoder.cpp:1354` | "NVENC boot conversion initialization failed" | LibraryStatus |
| `src/video_encoder.cpp:1364` | "NVENC boot floating conversion initialization failed" | LibraryStatus |
| `src/video_encoder.cpp:1377` | "NVENC request exceeds its initialized geometry envelope" | Invariant |
| `src/video_encoder.cpp:1379` | "NVENC pool entry still has pending work" | Invariant |
| `src/video_encoder.cpp:1431` | "NVENC session count must be positive" | Invariant |
| `src/video_encoder.cpp:1432` | "NVENC geometry cap must be positive" | Invariant |
| `src/video_encoder.cpp:1442` | "NVENC session requires the physical arena" | Invariant |
| `src/video_encoder.cpp:1497` | "NVENC pool is shutting down" | Invariant |
| `src/video_encoder.cpp:1499` | "NVENC is not configured on cuda:" device | Invariant |
| `src/video_encoder.cpp:1503` | "NVENC session acquired without an earmark on cuda:" device " (every encode is claimed throu... | Invariant |
| `src/video_encoder.cpp:1505` | "the video is larger than the NVENC session earmarked for it on cuda:" device | Invariant |
| `src/video_encoder.cpp:1552` | "NVENC could not close a smaller idle session on cuda:" device | Invariant |
| `src/video_encoder.cpp:1825` | "video encoder plan requires decoded frames" | Invariant |
| `src/video_encoder.cpp:1827` | "video encoder plan expects nonempty NCHW or NHWC RGB frames" | Invariant |
| `src/video_encoder.cpp:1832` | "video encoder requires positive even geometry in the native dimension range" | Invariant |
| `src/video_encoder.cpp:1839` | "video geometry exceeds the NVENC cap" | Invariant |
| `src/video_encoder.cpp:2114` | "video encoder input contains non-finite pixels" | OutputNonFinite |
| `src/zimage_pipeline.cpp:616` | "Z-Image text execution requires prepared tokens" | Invariant |
| `include/foxburrow/no_init_layers.hpp:264` | "linear metadata execution requires a native planning scope" | Invariant |
| `include/foxburrow/no_init_layers.hpp:276` | "grouped int8 linear wiring: input K=" input.size(-1) " vs qdata [" weight_w4.size(0) "," we... | Invariant |
| `include/foxburrow/no_init_layers.hpp:1831` | "use_int8_gemm needs an INT8 ConvRot linear" | Invariant |
| `include/foxburrow/no_init_layers.hpp:1832` | "the hand-written INT8 GEMM reads the weight as stored, not transposed" | Invariant |
| `include/foxburrow/no_init_layers.hpp:1847` | "hold_int8_transposed needs a resident, untransposed INT8 weight" | Invariant |
| `include/foxburrow/no_init_layers.hpp:1849` | "the hand-written INT8 GEMM reads the weight as stored, not transposed" | Invariant |
| `include/foxburrow/no_init_layers.hpp:1851` | "hold_int8_transposed needs a per-output-channel scale" | Invariant |
| `include/foxburrow/plan_access.hpp:51` | "a kernel launch's geometry read from a Meta tensor (fb::launch_*): a traced path reads size... | Invariant |
| `include/foxburrow/shape_module_construction.hpp:21` | "inference tensor binding requires defined tensors" | Invariant |
| `include/foxburrow/shape_module_construction.hpp:22` | "inference tensor binding requires dense strided tensors" | Invariant |
| `include/foxburrow/shape_module_construction.hpp:25` | "shape storage binding cannot run with autograd enabled" | Invariant |

## DESIGN 2.2d (E20): the H3 ninth variant (pads made branch-free, loop outputs allocated before the loop, count classes)

### Design: h3_dit_sample's ninth variant (E20, action plan 2.2d), 2026-12-18

This design includes searching every bit of code for duplication and correcting it.

#### Summary

On glucose (build 1ef234eb) one `h3/h3_dit_sample` key grew to 8 variants between 07:08 and 09:01. At 09:06 a
ninth discarded its template. No size was pinned: the discard message's guess was wrong. Every split was
legitimate and came from values of the request. They were (1) the pass counts of three row/head chunk loops at
counts 1-3, which the template compiler makes EXACT, so each count is a new variant; (2) "pad or not" branches on
alignment (the int8 GEMM's 32-row pad, guard 40; the FP4 path's 128-token pad) that allocate differently; (3) a
size-1 broadcast test in `fb::matmul` inside the Sage3 head loop. The splits are independent, so their product
(hundreds of combinations) far exceeds 8. The design removes the splits at their sources (pads made
branch-free, the size-1 test removed, the loops' outputs allocated before the loop). The compiler gets a sound
extension: a loop whose middle was verified also serves counts down to head + tail, and guards are scoped to the
bodies that run. R3 verifies each new count class by a full trace, as it does for the SDXL step loop. One key then
needs about 2-4 variants. The limit of 8 stays as an alarm, and its message now names the splits.

#### What the code does today (file:line on 1ef234eb; HEAD has no change in these files)

##### The three loops and what drives their counts (question 1)
- `h3_qkv_owned`: src/minimax_h3_dit.cpp:494, `fb::plan_chunks("h3_qkv_owned", s, kH3RowChunk, ...)`.
  - `s = fb::dim(x, 0)` (:483) is the packed sequence: S = text + cond + audio + video rows.
  - `kH3RowChunk = 8192` (:242). Count = ceil(S / 8192).
  - The first pass allocates q, k, v (`if (!q.defined())`, :496-501), so pass 0 differs from the middle passes.
    The last piece is the remainder, so the last pass differs too.
- `h3_out_owned` (:525) and `h3_rows` (`h3_by_rows`, :249) count the same ceil(S / 8192). Each allocates its
  output in pass 0 (:529, :251).
- `h3_head`: :1707. Count = ceil(V / 8192), where V = video rows only.
  - The loop runs only when `rows > kH3RowChunk` (:1706). Below that a direct path runs (a branch).
  - Pass 0 allocates `result` (:1709).
- `sage3_heads_owned`: src/sage/sage3/sage3_glue.cu:279. Count = ceil(H / hc), where H = 56 heads and
  hc = `head_chunk` (:91-97) = max(1, min(floor(805306368 / (512·G²)), H)), with G = ceil(S / 128).
  - The output is allocated before the loop (:278). Pass 0 is therefore the same as a middle pass: head 0.
- S comes from `MinimaxH3Pack::build`, src/minimax_h3_dit.cpp:1350-1408:
  - `total = text_len + cond_rows + audio_rows + video_rows`
  - `audio_rows = 2·A`
  - `video_rows = lat_t · frame_rows`
  - `frame_rows = floor(LH/2)·floor(LW/2)`
- The template's symbols are declared in src/h3_resource_plan.cpp:556-583 and :704-716:
  - text tokens `states.1` (T)
  - text run ends
  - latent `video.2/3/4` (LT, LH, LW)
  - audio `audio.3` (A)
  - reference grids
- **Answer to question 1:** every pass count is a formula of the template's symbols. The values are the prompt's
  token count, the video length (LT and A follow the duration), and the picture size. They are request values,
  never card state:
  - `head_chunk`'s 768 MiB is a constant. It is not free memory, and nothing reads the card.
  - The plan does not depend on anything outside the request.
  - The counts are neither in the key nor symbols themselves. They are derived expressions of symbols, as they
    should be.
- Proven from the live store (`plan_eval_bench --guards` on glucose's key 55f08003..., read-only):
  - guard 26 `16384 <= states.1 + 2·audio.3 + video.2·floor(video.4/2)·floor(video.3/2)` [rule aten::narrow]
    (the head-pass precondition of the S loop);
  - guard 48 `video.2·floor(video.4/2)·floor(video.3/2) > 8192` (the head branch);
  - guard 72 `max(1, min(56, floor(805306368 / (512·G·G)))) != 1` (Sage3's hc).
- One size meets different counts on different jobs. The log's "DiT plan traced" lines
  (`tail -c 400000000 logs/foxburrowd.log | grep -a "DiT plan traced"`) show 124, 243, 362 and 481 engine frames
  (5, 10, 15 and 20 s), so LT is 37, 72, 107 or 142.
- Worked example, 576x576 at 10 s: S = T + 810 + 72·324 = 24138 + T. Then `h3_qkv_owned` runs 3 passes for
  T ≤ 438 and 4 for longer prompts, while V = 23328 keeps `h3_head` at 3. That is exactly the 09:01 refusal:
  "variant 1: loop h3_qkv_owned runs 4 passes; its bodies serve 3; variant 2: loop h3_head runs 3 passes; its
  bodies serve 4 or more".
- At 416x608 and 384x640 at 10 s, S ≈ 18.6k + T and 18.1k + T, so G ≤ 167 and hc = 56: Sage3 runs 1 pass. That is
  the 07:48 and 08:57 refusal "sage3_heads_owned runs 1 passes; its bodies serve 2".

##### Why a count outside the bodies makes a NEW variant (question 2)
- `decide()` (src/plan_template.cpp:612-666) takes a middle only when the trace holds at least two middle passes:
  `if (t > 4 || h + t + 2 > n) continue`.
- It sets the least served count to h + t + 2 ("at least two middle passes, as the trace had", :641-648).
- `compile_loop` (:885-886) sets `count_lo = exact ? n : max(d.lo, bounds.lo)` and `count_hi = n` for an exact
  loop.
- `evaluate` (:2066-2074) refuses any count outside [count_lo, count_hi]: "loop X runs n passes; its bodies serve
  ...". A refusal by every variant is "no variant applies" (src/plan_cache.cpp:1226). The trace then becomes a new
  variant (:1436-1440), and at the ninth the template is discarded (:1433-1435).
- For a plan_chunks loop with a distinct first pass (h = 1) and a remainder tail (t = 1), counts 1, 2 and 3 are
  each exact, and 4 or more is one class. With h = 0 (Sage3), counts 1 and 2 are exact and 3 or more is one class.
- The SDXL step loop (`sampler_steps`, src/sampler.cpp:478 and following) runs 8-50 passes, always at or above
  h + t + 2. So every count it meets lies inside the variant's range. Its differences are R3 count classes
  (`count_class`, :1915-1924: 4 plus settle periods) inside one variant ("R3: a loop count class"), verified once
  each by a full trace.
- **The two kinds of loop do not differ in declaration.** Both use `plan_repeat` or `plan_chunks`. They differ in
  where their counts fall relative to h + t + 2. The H3 loops run 1-6 passes, inside the exact zone.
- Two things make that zone wider than it needs to be:
  - (a) Four of the loops allocate their outputs lazily in pass 0, which forces h = 1.
  - (b) The floor h + t + 2 is conservative. A count of h + t or h + t + 1 is a subset of what the trace showed (the
    replay already handles any n ≥ head + tail, `body_for` :948-954 and `run_loop` :1638-1700). Only two things
    prevent it: guards recorded in the represented middle pass are checked even when no middle pass runs, and the
    middle pass's narrow precondition holds only when the middle runs (guard 26 above).
- A count below the middle threshold also reaches the guards before the loop check. Guards are checked first
  (:2058-2064), so a loop-count split can be reported as "guard N does not hold at rule aten::narrow". That is
  the 07:24 creation of variant 3 at 576x576 (5 s, count 2, against variants traced at 3 and at 6).

##### Guard 40 at foxburrowd+0x150f7af (question 3)
- `addr2line -f -C -i -e build/foxburrowd 0x150f7ae` resolves to `int8cr::int8_convrot_linear`,
  src/int8_convrot.cu:564: `if (dim_mp != dim_m || Kp != K) qa = fb::pad(...)`, where
  `dim_mp = align_up(dim_m, 32)` (:559).
- The cuBLASLt `_int_mm` path (H3's W4A8 linears: include/foxburrow/no_init_layers.hpp:273-291, expanded W4 into
  int8, `weight_transposed = held`) pads M to a multiple of 32 by allocating a padded copy. When M is already a
  multiple of 32 it does not.
- The guard is "align32(M) != M" over a row count. The store shows two such sites in a live H3 key:
  - guard 4 `(32·floor((states.1 + 31)/32)) != states.1`, the text refiner's rows T;
  - guard 32, the last S-chunk's rows, `≡ S mod 32`.
- A job whose T or S is a multiple of 32 (about 1 in 16 jobs) fails it. The padded copy and the narrow and copy
  after it (:575-577) then do not happen, a different allocation list, so a new variant is made.
- It splits variants because the build has no branch arms. §5.2a's "separable branch points compose" was
  designed but not built: "Whole-trace variants (at most 8) stand in for regions/arms for now" (design file,
  build progress, line 2865).
- The same class of split, from the same live store:
  - guards 67 and 71, `align128(S) > S` (the FP4 pad zeroing, minimax_h3_dit.cpp:497-500) and `S != align128(S)`
    (Sage3's K-mean rescale, sage3_glue.cu:230-233, which allocates); about 1 in 128 jobs;
  - guards 72 and 79 at `fb::matmul` (0x77ebc1): "hc != 1" and "last head piece != 1". These come from
    `fb::matmul`'s broadcast test `*x == 1` (src/plan_access.cpp:640) on the narrowed batch dimension. 704x416 at
    10 s (S ≈ 21.4k + T, G = 168, hc = 55, last piece 56 − 55 = 1) hit it at 06:57.

##### What the ninth variant actually was
- The key was created at 07:08:46 (544x544, 10 s; "no variant yet").
- Its variants, with the reasons the log gives (lines `[plan] family=h3 op=h3_dit_sample`, 07:08-09:06):
  - v2 480x608 20 s (qkv 6 against 3);
  - v3 576x576 5 s (narrow guard = count 2);
  - v4 544x544 (guard 40, int8 pad);
  - v5 416x608 10 s (Sage3 1 against 2; qkv 3 against 4+);
  - v6 544x544 20 s (guard 40);
  - v7 384x640 10 s (Sage3 1; qkv 3);
  - v8 576x576 10 s (qkv 4 against 3; head 3 against 4+);
  - ninth 576x576 10 s (guard 40).
- The independent splits for this one key:
  - S-loop class: 4 values;
  - head: 4 (the branch plus 2, 3, 4+);
  - Sage3: 3;
  - int8 pad on T and on S: 2 × 2;
  - FP4 pad: 2;
  - Sage3 last piece of 1: 2.
- That is up to 768 combinations, of which prod traffic produced 9 in two hours.

##### Evaluation cost against variant count (for question 5)
- GET /api/v1/plan (glucose, 09:29), `h3_dit_sample`:
  - answered p50 6.5 ms, max 15.5 ms;
  - unanswered (every variant refused) p50 0.15 ms, max 0.33 ms with up to 8 variants;
  - phase means: values and guards 0.07, uses 0.27, replay 5.0, plans 0.53 ms.
- A variant that does not apply stops at its guards and loop checks, about 0.02-0.04 ms each. Evaluation time
  therefore grows by about 0.03 ms per variant tried, and the replay (once, for the variant that applies)
  dominates.
- The cost of many variants is not CPU. It is:
  - (1) a full trace per new variant (1.0-1.6 s each on the plan worker);
  - (2) R3 coverage fragmented across variants: each variant restarts its symbol ranges. 15 of the window's 47
    traces were "R3: a symbol's range";
  - (3) the discard at 9, after which the key is served by exact traces (196-473 ms each) for the build's life.

##### Other ops (question 6; reasons from the log, 06:50-09:22)
Command: `tail -c 400000000 logs/foxburrowd.log | grep -a outcome=trace | grep -a "no variant applies"`; addresses
resolved by addr2line.
- **ltx_dit_sample** (17): shares the cause.
  - 17 refusals at `nvfp4::to_blocked` (src/nvfp4_native.cpp:99-112): `if (rows != padded_rows || ...)` pads the
    NVFP4 block scales to 128 rows (the store's guards 12/18/24/43: `lt·lh·lw`, text and audio rows, and the last
    token chunk, each `!= align128`). This is the int8 pad's sibling.
  - 2 refusals are the loop `ltx_feed_forward_tokens` (src/ltx_dit.cpp:93; output allocated in pass 0, :95) at
    3 passes against 2.
  - 9 are `rule aten::view` guards `16384 < 16384·ceil(audio/128)`: the block-scale view's row-block count of 1
    against more than 1, an S3 size-1 test downstream of the same pad. The branch-free pad leaves it (a 1-block
    scale tensor is a genuine size-1 case; it flips only at audio ≤ 128 rows, i.e. by duration, not per job).
- **vae_decode** (278): shares the loop cause in part.
  - 31 are `vae_tile_groups` (src/tiled_vae.cpp:77) "runs 2 passes; its bodies serve 3 or more" (h + t + 2 = 3).
    The compiler change serves them.
  - The rest are 109 narrow preconditions and the tile decisions in `tiled_vae_decode_impl` (0xe858d6,
    0xe85901: tile counts per axis, real decisions) and 91 at `fb::is_contiguous` (0x777c1f): the layout class
    that action 2.2c's rule S9 owns. Those are not this cause.
- **denoise_base** (64): does NOT share it. All 64 are "operator convolution makes 1 workspaces at this geometry,
  0 at the trace" (and the reverse) and attention 4 against 2. That is cuDNN's per-geometry kernel choice, a real
  difference in what is allocated (plan_template.hpp ProgramUse::workspace_count).
- **ltx_vae_decode** (54): `causal_conv` (0x126bb6e) and `LtxVideoVAEImpl::decode` (0x128726d) decisions plus 2
  workspace choices. Its time-window loops are `plan_time_windows`, whose first pass is the head by
  construction. Not this cause, except that the compiler change also serves its windows at head + tail.

#### Owner rulings that bind this item (quoted)
- "If you know about a defect, fixing it MUST be part of the todo plan" (owner 12-18, plan-missed-items line 365).
- 2.2d: "Fix with the next build, before the P3 window is restarted" (plan-missed-items:353-357).
- The common brief: "BEST does not always mean fastest ... consider ALL our requirements and ALL existing code".
  "Never a silent fallback. No environment-variable tunables. No guessed sizes. No fixed magic values where a
  computed one exists. Unused code is removed."
- MEMORY: "fix ALL findings IN SCOPE; list out-of-scope ones for the owner"; "FIX ALL KNOWN ISSUES before the next
  build"; "convert EVERY case, not only touched files"; "remove unused functions".
- Design §4 R3 (binding): "A template is never used along a dimension it has not been verified along ... for each
  loop count and tile count, its class: 1, 2, 3 or 4-or-more". §5.6: the 8-variant limit "is an alarm for a size
  that got pinned to one value, not a working budget". A fix may not weaken R3 or R4.
- REQUIREMENTS 18 (the requested result is preserved) and 35 (H3 performance): the source changes below are
  bit-identical in output and remove work; none adds work on the common path.

#### Research (sources and what each gives this design)
- PyTorch Dynamo recompilation and its limits
  [docs.pytorch.org/docs/main/user_guide/torch_compiler/compile/programming_model.recompilation.html],
  [docs.pytorch.org/docs/main/torch.compiler.config.html]:
  - `recompile_limit` 8 per function and `accumulated_recompile_limit` 256. At the limit the function runs eagerly
    (our exact tier).
  - `automatic_dynamic_shapes` (default True): after a recompile caused by a changed size, Dynamo marks that
    dimension dynamic and generalises rather than adding another specialisation.
  - What it gives this design: (1) 8 is the established alarm, kept; (2) the right response to a split along a
    value that varies is to generalise inside one compiled artefact (here: serve every count class from one
    variant, verified per class), never to multiply specialisations.
- PyTorch dynamic-shapes core concepts (already the design's source for E14)
  [docs.pytorch.org/docs/main/compile/dynamic_shapes_core_concepts.html]:
  - A guard selects a specialisation; a check (`torch._check`) only validates and does not recompile.
  - Gives this design: a branch whose arms allocate the same thing (the FP4 pad zeroing) must not be a guard at
    all. A precondition is kept only where its body runs.
- TorchScript profiling executor, `torch.jit.set_fusion_strategy`
  [docs.pytorch.org/docs/2.7/_modules/torch/jit/_fuser.html]: a depth bounds specialisations, STATIC then
  DYNAMIC, "before giving up on recompiling and falling back to a completely un-fused, un-specialized
  implementation"; the bailout depth was set to 20 (#45710)
  [app.semanticdiff.com/gh/strisunshinewentingwang/pytorch/commit/a0d08b2199660cd595121926a231ebb85aaabc5f].
  It is the same shape: a few specialisations, then a general form, then the fallback. The general form here is
  a variant serving all counts.
- JAX jit [docs.jax.dev/en/latest/201/jit.html], [docs.jax.dev/en/latest/debugging/slow_tracing_compilation.html]:
  - Every new shape is a new trace, with no limit. `jax_explain_cache_misses` logs WHY each miss happened.
  - Gives this design: the discard must name the splits (the 09:06 message's guess, "a size is pinned", was
    wrong, and the reasons had to be reconstructed by hand from the log).
- TVM Relax, first-class symbolic shapes (Lai et al., ASPLOS 2025) [arxiv.org/abs/2311.02103]:
  - Symbolic shape expressions are tracked across operators and library calls, with "a dynamic fallback
    otherwise".
  - Gives this design: derived counts (ceil(S/8192), ceil(H/hc)) are expressions of symbols, not new symbols or
    key fields. Putting them in the key would undo the symbolic design.
- V8 inline caches: a polymorphic IC holds at most 4 maps (`kMaxPolymorphicMapCount = 4`), then goes megamorphic
  to a global stub cache [codereview.chromium.org/2728293005/diff/1/src/ic/ic.h],
  [mrale.ph/blog/2015/01/11/whats-up-with-monomorphism.html]. Gives this design: a small flat polymorphism
  limit works when the cases are few and independent of input values. A site that sees many shapes needs a
  different, general mechanism, not a bigger limit. This supports keeping 8 and removing the splits, not raising
  the limit.
- Where the web and the requirements disagree: Dynamo falls back to eager silently, with a warning. Our rule
  "never fall back silently" keeps R5's error line and adds the split list.

#### The duplication search
Searched both repositories (the bot has no plan system: no match for plan_chunks, variant or kMaxVariants in
/home/makefoxbot/dev/bot/src).
- **Outputs allocated in a loop's first pass** (`if (!X.defined()) X = fb::empty(...)` inside plan_chunks):
  - src/minimax_h3_dit.cpp:251 (`h3_rows`), :297 (`h3_qkv`), :496 (`h3_qkv_owned`), :529 (`h3_out_owned`), :1709
    (`h3_head`);
  - src/ltx_dit.cpp:95 (`ltx_feed_forward_tokens`);
  - src/ltx_vae.cpp:373 (`ltx_vae_tile_rows`).
  - The design hoists every one of them (step 3).
- **Alignment pads that branch** on a symbolic row count:
  - src/int8_convrot.cu:564-577 (int8, 32 rows);
  - src/nvfp4_native.cpp:105-108 (`to_blocked`, 128 rows and 4 columns);
  - src/minimax_h3_dit.cpp:497-500 (FP4 q/k/v pad zeroing);
  - src/sage/sage3/sage3_glue.cu:230-233 (K-mean rescale when tokens != keys) and :99-104 (`pad128`,
    `if (pad == 0) return x.contiguous()`, used by the non-owned `attention`).
  - Also scanned: `grep -rn "align_up(" src --include=*.cpp --include=*.cu` followed by a `!=` comparison.
    nvfp4_w4a16.cu:343's `M <= 64` is a kernel choice, a real decision (E10), and is kept.
  - All four pads are converted to one rule (step 2).
- **Size-1 broadcast in a loop over a narrowed batch dimension:** sage3_glue.cu:179 and :280 (`fb::matmul` on
  4-D narrowed views). Converted to `at::bmm` on 3-D views (bmm's rule, src/plan_rules.cpp:298-303, requires
  equal batches and has no size-1 test).
- **Existing mechanisms that answer "a count that splits"**, and what the design does with each:
  - E14's keyed exact tile counts (src/h3_resource_plan.cpp:258, `key.count("tile_rows"/"tile_columns")`): kept.
    Those loops are pinned by the row tails (bound_free), so the compiler change does not serve them. Keying stays
    right there.
  - `PlanRepeatCount` (plan_access.hpp:215-233): the step-count symbol. Not applicable: the chunk counts are
    already formulas.
  - R3's `count_class` (plan_template.cpp:1910-1924) with `class_seen` (plan_cache.cpp:437-455, a uint16 mask):
    REUSED, extended with two classes (step 5).
  - E14's precondition drop in folded middles (`in_folded_middle`, plan_template.cpp:288-304, :970-972): REUSED and
    generalised into one scope rule for every guard recorded in a middle pass (step 4).
  - The refusal text gathered for the outcome line (plan_cache.cpp:1081-1110): REUSED as each variant's
    "created because" record (step 6). No second formatter.
- No sibling mechanism is added. §5.2a's arms are NOT built (alternatives, below). That design text is amended
  to say so (step 9).

#### Alternatives considered and why each lost
1. **Raise kMaxVariants, or a per-split limit (2^k for k independent splits).**
   - Evaluation cost would barely move (about 0.03 ms per variant tried). But every variant costs a full trace
     plus its own R3 coverage, and the product here is 768. Hundreds of traces per key is the exact tier's cost
     with extra steps.
   - A per-split limit needs the splits enumerated, which only arms would provide.
   - The alarm would also stop catching frozen sizes, the defect class it exists for (E9, E10).
   - Lost.
2. **Put the counts in the key** (as E14 did for the VAE tiles). Each class combination becomes a cold key with
   its own traces and coverage. It is about 40 keys for H3's durations and sizes, and it does nothing for the pad
   and size-1 splits. Lost, except where a loop is pinned (E14, kept).
3. **Make the counts symbols.** They are already expressions of symbols. A separate symbol would need a
   consistency guard tying it to S, which is the same split. Lost.
4. **Remove a run-time dependence.** There is none (question 1). Nothing to remove.
5. **Build §5.2a's branch arms and regions** (separable branches compose).
   - It is the general answer to pad-type splits, but a large compiler feature: trace trees, per-arm R3,
     interface checks.
   - After the source fixes there is no pad-type split left in H3 or LTX, and arms would leave the loop-count
     splits untouched (a loop count is not an arm).
   - Its cost buys nothing now. Lost, recorded as the mechanism for a future genuine pad that cannot be made
     branch-free.
6. **Accept a middle from ONE middle pass** (so a count-2 trace generalises). It extrapolates a repetition the
   trace never showed. A wrong extrapolation fails R4 at the next class, and R5 then discards the whole key.
   Lost: the compiler keeps requiring two middle passes to create a middle.
7. **Make H3's `rows <= 8192` branches uniform** (always chunked).
   - Kept for the MLP and `h3_by_rows` (guard 41, E14's guard 39): uniform would add an [S, 5120] bf16 copy per
     call at S ≤ 8192. It is one legitimate split along one threshold.
   - Done for `h3_head` (step 3): its copy is [V, 96] fp32, at most 3 MiB, and it removes the V ≤ 8192 split.
8. **Sage3 head chunks as divisors of H** (so no last piece of 1). Choosing a divisor of a formula needs
   threshold guards, which are new splits. Lost to the bmm change, which removes the size-1 test itself.

#### The design

##### 1. Pads made branch-free (one rule: a pad that only aligns never decides)
- **int8_convrot_linear** (src/int8_convrot.cu):
  - `rotate_and_quantize_rows(x2d, group, align)` gains `align` (32 for the cuBLASLt path, 1 for the hand-written
    GEMM; a per-path constant). It allocates `q` as `[align_up(M, align), K]` and `rs` as `[M, 1]`.
  - On a real tensor it zeroes the pad rows with one `cudaMemsetAsync` of (Mp − M)·K bytes on the current stream,
    before the quantise kernel (which writes rows < M only). On Meta, nothing.
  - In the cuBLASLt path, `qa = q` with no M pad. `if (Kp != K)` remains, a constant of the weight with no guard.
  - `acc` is always `[Mp, Np]`, then `acc = fb::narrow(acc, 0, 0, dim_m)` unconditionally (a view), and
    `if (Np != N)` (constant) narrows the columns.
  - `acc.contiguous()` then aliases for every M (strides [Np, 1]: dim 0's stride does not depend on M; S9's
    layout rule, action 2.2c, must not guard it, which its test checks).
  - The hand-written path keeps `q` at M rows (align 1).
  - Deleted: the `dim_mp != dim_m` comparisons at :564 and :575.
  - Effect: one allocation and one copy fewer whenever M is unaligned, nothing more when it is aligned; output
    bit-identical (zero rows contribute nothing, as today).
- **nvfp4 `to_blocked`** (src/nvfp4_native.cpp:99-112):
  - `quant_activation_cuda` (src/nvfp4_quant.cu:170-215) allocates its block scales as
    `[align_up(rows, 128), align_up(blocks, 4)]` and zeroes the pad (memset of the pad rows and columns).
  - The activation path calls `to_blocked_padded(scales)`, the same swizzle without the pad branch, asserting
    that the input is padded.
  - `to_blocked` (weights, constant shapes: no guard) calls `to_blocked_padded` after its constant pad. One
    swizzle body, two entry points.
  - Effect: removes a zeros allocation and a copy per unaligned activation GEMM (LTX: about 7,700 per video).
- **FP4 q/k/v pad zeroing** (minimax_h3_dit.cpp:497-500): moved before the loop (step 3), run only on a real
  tensor: `if (!q.is_meta() && length.value() > s.value())`.
  - zero_ allocates nothing and is not a library use, so a Meta trace needs none.
  - Precedent: sage3_glue.cu:237-239, "a job: plain numbers" under `!q.is_meta()`. `Dim::value()` records no
    guard when no trace is active.
- **Sage3 K-mean rescale** (sage3_glue.cu:230-233): unconditional, ratio `keys / tokens` (1.0 when equal; x·1.0 is
  exact in fp32 and the cast back is exact). Three kernels on [1, 56, 1, 128].
- **Sage3 `pad128`** (:99-104): `pad == 0 → x.contiguous()` against `fb::pad`. Always `fb::pad` (a 0-row pad
  copies once, as `.contiguous()` of a non-contiguous input already does). Used by the non-owned `attention`,
  the int8 first and last steps' sibling.

##### 2. Size-1 test removed from the Sage3 head loops
- In both loops (sage3_glue.cu:179, :280), with B == 1 (the key's structure: `head_chunk` returns H when B != 1,
  and the owned path is B = 1):
  `delta_c = at::bmm(fb::narrow(qm.select(0, 0), 0, h0, hn), fb::narrow(k.select(0, 0), 0, h0, hn).transpose(1, 2))`
  followed by `.to(kFloat32).contiguous().unsqueeze(0)` (mha_fwd's [1, hn, G, L]).
- bmm's rule only requires equal batches (proven: the same expression). Effect: guards "hc != 1" and "last piece
  != 1" disappear. Arithmetic is the same GEMM (matmul's own path reshaped to this bmm).

##### 3. Loop outputs allocated before the loop (head 0)
For each first-pass allocation in the duplication list:
- `h3_qkv_owned`: q, k, v as `fb::empty({1, heads_, length, head_dim_}, x.options())` (the W4A8 linear's output
  dtype is its input's: int8_convrot.cu:585).
- `h3_qkv`: q, k, v `[s, inner]`.
- `h3_out_owned`: `out` `[s, hidden_]`.
- `h3_rows`: `h3_by_rows(x, width, op)` gains the output width. Callers: the MLP (fc2: `hidden_`) and project_out
  (out_proj: `hidden_`).
- `h3_head`: `result` `[rows, out->out_features]` fp32. The `rows <= kH3RowChunk` direct path is removed: the head
  always runs `plan_chunks` (count 1 when V ≤ 8192).
- `ltx_feed_forward_tokens` (ltx_dit.cpp:95): `[B, tokens, out width]`.
- `ltx_vae_tile_rows` (ltx_vae.cpp:373): its result at the full output geometry before the loop.
- Each body then writes into the pre-made tensor. Every pass is alike except the remainder tail: h = 0, t = 1.

##### 4. The compiler: a verified middle serves counts down to head + tail (plan_template.cpp)
- **`decide()`:** the middle is still created only from two or more traced middle passes. The served floor
  becomes h + t (`LoopDecision{h, t, true, false, h + t, {}}`; was h + t + 2). `bound_free`'s reference bounds
  (`bounds.lo`) still raise it: `count_lo = max(h + t, bounds.lo)`. Pinned or exact loops are unchanged.
- **Why the replay is exact at counts h + t and h + t + 1:**
  - `body_for` and `run_loop` already map passes for any n ≥ head + tail.
  - Rel references from tail into middle are bounded by `bound_free` (:575-581).
  - FromStart and FromEnd name head or tail passes, which exist.
  - A Range level covers [k, n−1−k2] with k ≤ h and k2 ≤ t (it "must cover the whole middle", :834-835), so its
    length n − k − k2 ≥ 0. A zero-length range frees nothing, and there are no middle allocations then.
  - A growing body's kept allocations are multiplied by m = 0 or 1 middle passes.
- **Guard scopes** (generalising `in_folded_middle`):
  - Each kept guard gets a scope: the conjunction, over the loops enclosing its event, of "count ≥ p + t + 1" for
    every level where the event lies in middle pass p (represented or folded). Head and tail passes impose
    nothing beyond count_lo.
  - A guard recorded at several events keeps the alternatives (it is required where any alternative holds).
    Unscoped, if any occurrence is unscoped.
  - Folded-middle preconditions are still dropped (E14). The represented middle pass's precondition (guard 26's
    kind) becomes scoped to count ≥ h + t + 1, which is exactly when that pass exists.
  - Data:
    - `struct GuardScope { std::vector<std::vector<std::pair<std::uint32_t, std::int64_t>>> any; }`, i.e.
      (loop node, least count). Empty means unconditional.
    - `PlanVariant::guard_scope_` runs parallel to `guards_`.
    - A raw loop maps to its compiled node by its structural position (`loop_position_`, :517-536), the node
      compiled for the represented body at that position.
  - Stored with the variant (step 8).
- **`evaluate()` order:**
  - evaluate `guard_nodes_` (they include loop counts);
  - check every loop's count against [count_lo, count_hi] first (the reason names the loop, never a disguised
    narrow guard);
  - then each guard whose scope holds at the evaluated counts.
  - Cost: one comparison per scoped guard.
- **Soundness under R3** (the dimension rule): a count class the variant has not passed is an R3 entry (step 5),
  so its first job is traced in full and compared by R4 before any template answer at that class is used.
  - Dropping a scoped guard where its body does not run can only change which jobs apply. Each newly reachable
    class is verified before use.
  - What remains is R3's stated conjunction gap (§4), unchanged.

##### 5. R3 count classes for the new shapes (plan_template.cpp `count_class`)
- n < 4: n (as today; for a given loop h and t are fixed, so 1, 2, 3 identify the coincidence pattern).
- n ≥ 4 without a middle: 4.
- With a middle and m = n − h − t:
  - m = 0: class 9;
  - m = 1: class 10;
  - m ≥ 2: 4 + settle periods (4..8, as today).
- `class_seen` is a uint16 mask (plan_cache.cpp:438), so 9 and 10 fit. Signature::count_class's comment
  (plan_template.hpp) is updated.

##### 6. The limit: 8 stays, and its message names the splits
- `VariantState` gains `created_by` (std::string, bounded at 240 bytes): the `refusals` text of the trace that
  made the variant, plus, for the first variant, "first". Set at plan_cache.cpp:1436-1440 and persisted.
- The ninth's discard reads: "a ninth variant (the limit is 8); the variants split on: 2: <created_by>; 3: ...;
  9: <refusals>". A frozen size shows as the same guard site repeating with a constant (E9's signature); a
  legitimate split shows its loop or site. Nothing else changes: R5 semantics stay (exact tier, loud error).
- The words "a size is pinned to a value" are deleted (a guess the evidence contradicted).

##### 7. plan_eval_bench `--guards` output bounded
- `PlanVariant::guard_text` prints a guard's expression tree in full. One live H3 key's dump was 2.2 GB, written by
  this item's reading and deleted. Shared sub-expressions are now named once (`e17 = floor((S+127)/128)`) and
  each line is capped at 2,000 characters with an elision mark.
- The pool is hash-consed, so the names are its ExprIds. Used by the outcome line too.

##### 8. Store format
- `plan_store.cpp`'s format number goes up by one. Two new fields: per variant `created_by`, and per guard its
  scope (count of alternatives, then (node, least) pairs as varints).
- Each build writes its own directory (by build hash), so no old file is read by a new build. A mismatched format
  is refused by the decoder (`validated decode`), loudly.

##### 9. Design file amendments (docs/plans/design-unified-plan-system-2026-12-16.md)
- §5.2a: loops serve counts from head + tail with body-scoped guards. Arms are not built: whole-trace variants
  plus branch-free pads stand in, and the reason is given.
- §4 R3: the count classes 9 and 10.
- §5.6: the limit's message names the splits.
- E20 entry: CAUSE and FIX.

#### Step-by-step implementation plan (one build; the order matters only for review)
1. Source pads (§1): `rotate_and_quantize_rows(align)`, `int8_convrot_linear`; `quant_activation_cuda` padded
   scales, `to_blocked_padded`; the FP4 zeroing and the Sage3 rescale and `pad128`. All in
   FB_PLAN_CHECKED_SOURCES already (E10-E12); the S1 check runs.
2. Sage3 bmm (§2), both loops.
3. Loop outputs hoisted (§3), all seven sites; `h3_by_rows` width parameter; `h3_head` direct path removed.
4. Compiler (§4): `decide` floor, guard scopes, evaluation order. `in_folded_middle` becomes `scope_of(event)`,
   one walk returning the scope (the folded-precondition drop is its special case).
5. `count_class` (§5).
6. `created_by` and the limit message (§6); plan_cache.cpp:1433-1440.
7. `guard_text` naming (§7).
8. Store format (§8).
9. plan_rules_check additions (Tests, T1-T3), and the design amendments (§9).
10. Audit (Sonnet, adversarial: the scope rule, Range refs at m = 0, the int8 pad rows, the bmm shapes), every
    finding fixed, then the build, then the tests below.

#### Tests (glucose only; each proves one point)
- **T1, plan_rules_check (seconds).** A synthetic `plan_chunks` body with pre-made output (h = 0, t = 1), traced
  at count 3 and at 6. Every count 1-8 evaluates and equals a full trace (R4 equal). Then the same with a pass-0
  allocation (h = 1): counts ≥ 2 served, 1 refused.
- **T2, plan_rules_check.** A loop whose tail frees the allocation one pass back. `bounds.lo` still refuses counts
  where it would free a head allocation (the lowered floor must not bypass it).
- **T3, plan_rules_check.** int8 and nvfp4 GEMM traces at M = 8191, 8192, 8193 (aligned and not): one variant
  serves all three, with no guard at int8_convrot.cu or to_blocked. Plus a real-tensor equality check of
  `int8_convrot_linear` at M = 8192 against 8193's first 8192 rows (bit-equal).
- **T4, the reproduction (minutes; one key).** Through tools/testset (a new `round41_h3classes.ini` /
  `fb_round41_h3classes.jsonl`, modelled on round39_h3lcm.ini): H3 LCM, 8 steps, the prod model, in this order:
  - (a) 544x544 10 s, short prompt (S-loops 3, head 3, Sage3 2);
  - (b) 480x608 20 s (S-loops 6, head 4+);
  - (c) 576x576 5 s (S-loops 2);
  - (d) 416x608 10 s (Sage3 1);
  - (e) 576x576 10 s with a long prompt pushing T past 438 tokens (S-loops 4, head 3);
  - (f) 704x416 10 s with a prompt putting S in 21377-21632 (Sage3 last piece 1 on today's build);
  - (g) a prompt whose token count is a multiple of 32 at 544x544 10 s (guard 40's case);
  - (h) a prompt making S a multiple of 128.
  - Token counts are read from the trace (`states.1` in `plan_eval_bench --guards` on the key) and the prompt
    adjusted, since words-to-tokens is the tokenizer's.
  - On build 1ef234eb this sequence makes 8 or more variants: (a) through (h) each refused by the earlier ones,
    as on 12-18.
  - Pass on the fixed build: the key holds at most 2 variants; (c)-(h) are "R3: a loop count class" or "R3: a
    symbol's range" traces, never "no variant applies" except (b) if (a)'s S-loop count was below 3; 0 discards;
    every job FINISHED.
- **T5, LTX (minutes).** Three LTX jobs at 536x536, 768x640 and 1440x1440 (the 12-18 refusals' sizes). No refusal
  names to_blocked or `ltx_feed_forward_tokens`.
- **T6, performance guard.** One 5 s and one 10 s H3 job at 576x576. Stage time within run-to-run noise of 12-18's
  (the changes remove allocations; a regression means a hoist placed a tensor badly).
- **Milestone.** The P3 reading window restarts on this build (plan 2.2d), with a discard count of 0 for
  h3_dit_sample and ltx_dit_sample.

#### Risks
- **The scope rule drops a guard whose decision outlives its body** (state set in a middle pass and read after the
  loop). Prevented: R3 traces the first job of every new count class and R4 compares in full. The worst case is a
  loud R5 discard, never a wrong plan used unverified. The audit checks the H3 and LTX bodies for such state
  (`if (!q.defined())` was the only kind; step 3 removes it).
- **Pad rows not zeroed on a real run** would change GEMM outputs: T3's bit-equality check. The memset is on the
  same stream before the quantise kernel.
- **bmm layout:** `select(0, 0)` and narrow views are strided; bmm accepts strided batches. The `.contiguous()`
  after `.to(kFloat32)` is unchanged. Covered by T4's (d) and (f), which run the real kernels.
- **More count classes to verify:** at most 9 classes per loop, each one full trace once per variant. That is fewer
  traces than today's per-variant coverage restarts (window: 14 "no variant applies" plus 15 range traces).
- **Other families' loops** now serve counts at head + tail (SDXL `vae_tile_groups`, LTX time windows, the
  upscaler's tile groups). Each new class is R3-verified before use, so the change can only add served jobs,
  never unverified answers. The plan monitor's discard count is the detector.

#### Out-of-scope findings for the owner (not fixed here)
- `head_chunk`'s 768 MiB cap (sage3_glue.cu:96) is a fixed size where the stage's computed activation budget
  exists (rule: no fixed magic values). It decides only the chunking, never admission (the trace plans the real
  bytes), so it is listed rather than changed here.
- denoise_base's 64 refusals are cuDNN's per-geometry workspace choices (a real allocation difference), and
  vae_decode's `fb::is_contiguous` refusals belong to action 2.2c (rule S9).

#### Owner decisions
None. Every choice above is technical and settled by the code and the evidence. Keeping the limit at 8 follows
the design's own §5.6 ruling.

## DESIGN 3.1 (engine readiness), second pass 12-19: written against 4d2e8517, rolled in 12-19 00:10

(The design agent's file, whole. Where it differs from the earlier engine design of Tier 3 in this file, THIS
one holds: it was checked claim by claim against today's code. Its open questions Q1-Q8 are answered under
"Tier 3 decisions" when the bot design is rolled in.)

## Design 3.1 (engine): one found-hashed-read-ready path, nothing advertised before it is ready, intake rejects at once, no dispatcher waits

This design includes searching every bit of code for duplication and correcting it.

Status: DESIGN ONLY (nothing implemented). Engine HEAD 4d2e8517 (2026-12-18). Bot read-only at the same date.
Scope: the ENGINE half of Tier 3.1 (`docs/plans/plan-missed-items-2026-12-18.md` lines 1079-1080). The owner
rulings of "Item 3 (list D.24)" (plan lines 12-126) are SETTLED and this file designs to them; it does not
re-open them. Bot work (3.2), the accepted-job race on the bot (3.3) and test/prod isolation (3.4) are not
designed here, except where the engine must give them something.

Relation to the earlier "DESIGN 3.1-3.4" (plan lines 3777-4815, written at HEAD fbc7dc80): this file
re-verifies every engine claim at HEAD 4d2e8517 and replaces that design's engine part (E1-E8) where the two
differ. The differences, each argued below:
- **No wire field is added.** The earlier design added a typed `missing` list to `claim_error` and to the failed
  job event, and a pushed `pending` list to `inventory_done`/`inventory_delta`. The owner ruled "No new reason
  type; the job-event format is unchanged" (plan line 34). This design changes no frame: the rejection is today's
  `model_not_ready` with today's text, the bot learns readiness from the inventory it already reads, and "on
  disk, not hashed" is answered on request by an existing REST flag (section 4.8).
- **Deltas stay per name** (today's `InventoryDeltaBroadcaster`), not a snapshot diff: the existing coalescer is
  kept and taught dependants; no rebuild of a 37,000-entry snapshot per change.
- **Seven registry functions are unused today** and are deleted, not "fixed" (section 1, row R7).
- **Four more duplicates the earlier design missed**: `check_moss_full_precision`'s detached hasher, the MOSS
  header reader with its own `VersionedFileCache`, the `exists()`-based file preferences of H3/LTX/MOSS, and the
  duplicated status/welcome advertisement rendering (section 1).
- The 9.2 design's two reasons `ModelUnknown` / `ModelAbsent` (plan line 8911-8912) contradict "the SAME
  rejection as a never-seen file"; they must be one (open question Q2).

Contents: 1 duplication search; 2 today's state machine and advertisement; 3 today's intake; 4 the design;
5 open questions; 6 tests; 7 web research.

---

### 1. The duplication search (every place a job-usable file is discovered, hashed, read, classified or tested)

Search method: read `model_registry.{hpp,cpp}`, `dispatcher.cpp`, `host_warmer.cpp`, `http_server.cpp`,
`config_runtime.cpp`, every `*_cache.cpp`, `text_embedder.cpp`, `prompt_embeddings.cpp`, `content_digest.cpp`,
`moss_pipeline.cpp`, `ltx_pipeline.cpp`, `minimax_h3_pipeline.cpp`; then `grep -rn` over `src include tools tests`
for `filesystem::exists`, `directory_iterator`, `available_names`, `file_content_identity`, `HashStatus`,
`classification_stale`, `await_ready`, `prioritize`, `find_checkpoint`, `find_lora`, `list_checkpoints_of_kind`,
`"unknown lora"`, `"unknown checkpoint"`, `not finished hashing`, `sha256`. Nothing in `tools/` or `tests/` touches
the registry's readiness API (grep: no hits).

#### 1.1 The registry itself (`include/foxburrow/model_registry.hpp`, `src/model_registry.cpp`)

| # | Where | What it does | Duplicate of / defect |
|---|---|---|---|
| R1 | hpp:180-185 `HashStatus {Pending, Hashing, Ready, Failed}`; hpp:246-257 `status`, `classification_stale`, `classification_revision` | the state of one file | a fifth state hidden in a bool: "Ready but read by an older classifier" |
| R2 | hpp:261-263 `ModelEntry::wire_lora_arch()`, hpp:291-292 `ModelIdentity::wire_lora_arch()` | hides a stale entry's arch from the wire | exists only because stale entries are advertised; 10 call sites |
| R3 | hpp:336-353 eight `*_dirs` vectors in `Config`; cpp:1211-1228 walk tiers; cpp:1318 seed; cpp:1745-1753 sweep | where files are found | the same list repeated per family; side kinds (upscalers, taggers, bgremovers, embedders, embeddings, standalone VAEs, `[moss-full-precision]` files) are not in it at all |
| R4 | cpp:1777-2170 `scan_directory`: `.safetensors` only (:1837), fpcache restore (:1925-2108), revision chain `untouched_by_9/10/11/13/15` (:1977-2037), restore as Ready + stale (:2057-2078), name published for every non-Failed entry (:2151) | discovery + cache restore | the revision chain is a hand-written per-revision rule list; Pending entries own names |
| R5 | cpp:2172-2241 `enqueue_locked`, `hasher_loop`, `Queued{stale, at_tail}`, `stale_tail_`, `fresh_pending_` | hash queue | two classes of work in one deque by index arithmetic |
| R6 | cpp:2383-2658 `process_entry`: hash (:2564-2582), header validity (:2520-2540), `classify` (:2549), reread kept Ready (:2389-2406), `kept_stale` (:2431-2433), reread publishes nothing per file (:2624-2635) | hash + header + classify | the one real ready path; the reread branch keeps unready files advertised |
| R7 | cpp:3150 `find_zimage_dit`, :3192 `list_zimage_dits`, :3204 `find_flux2_dit`, :3230 `list_flux2_dits`, :3242 `find_anima_dit`, :3268 `list_anima_dits`, :3071 `lora_names` | lookups | **UNUSED** (grep over src/include/tools/tests: only their own definitions). Also unfiltered on Ready. Delete |
| R8 | cpp:3159, 3169, 3212, 3221, 3250, 3259 `first_zimage_vae`, `first_zimage_text_encoder(pref)`, `first_flux2_vae`, `first_flux2_text_encoder`, `first_anima_vae`, `first_anima_text_encoder` | "a Ready file of kind K" | six copies of one loop over `by_path_` |
| R9 | cpp:3024 `checkpoint_names()`; callers dispatcher.cpp:1093, :1561 | "empty model name = first checkpoint" | the default chosen twice, at resolve time, after intake |
| R10 | cpp:2953-2975 `await_ready` + `ready_cv_` (hpp:669) | blocks a lane thread up to 2-5 min | forbidden by the owner; callers dispatcher.cpp:1105, :1151, :1625, :1680 |
| R11 | cpp:2660-2683 `find_checkpoint` (MOSS distilled variant via `moss_distill_available()` + `moss_variant_offered()` header read, :2670-2681); cpp:2685 `find_lora`; cpp:2693 `find_lora_by_sha256` | name/hash lookup | return Pending/Hashing/stale entries (names are published for them); callers must re-test status (6 places) |
| R12 | cpp:3001 `stats`, :3046 `private_loras`, :3060 `private_lora_files`, :3081 `list_checkpoints_of_kind`, :3104 `list_loras_of_arch`, :3117 `list_lora_identities_of_arch`, :3136 `list_all` | listings | each filters `status == Ready` itself; stale entries pass every one of them |
| R13 | cpp:1964, :2585 `remember_file_content_identity` | seeds content_digest's process cache from the registry | a second identity store fed by the first (see C1) |

#### 1.2 Family parts resolved outside the registry

| # | Where | What it does | Defect |
|---|---|---|---|
| F1 | `minimax_h3_pipeline.cpp:285-320` `h3_dit_path`, `h3_text_path` (INI name), `h3_video_vae_path` (`exists(int8)` preference, :301-303), `h3_audio_vae_path`, `h3_adaln_curve_grid_path`, `h3_tokenizer_path` | H3's four weight files + tokenizer by configured path | the registry classifies these files (`H3TextEncoder`, `H3VideoVAE`, `H3AudioVAE`) but the job never asks it; an unhashed or missing TE is found at run time |
| F2 | `dispatcher.cpp:1840-1848` TE override: `exists(h3_text_dir()/override)`; :1855-1856 VAEs; :1857-1864 VDN branch/adapter with `content_tag()` (lazy hash on the job path); :1865-1869 adaLN grid `exists()` + `content_tag()` | H3 bundle | per-request part tested by `exists()` at run time; hashing on the job path |
| F3 | `ltx_pipeline.cpp:372-384` `ltx_proj_path`, `ltx_vae_path`, `ltx_dit_path` (`exists(nvfp4)`), `ltx_gemma_path` (`exists(nvfp4)`); used `dispatcher.cpp:1892-1898` | LTX's four files | same as F1 |
| F4 | `moss_pipeline.cpp:102-106` `moss_path`; :108-115 `moss_distill_available` (three `exists()`); :255-272 `moss_edit_available` (`exists()` + its own once-per-cause log set); used `dispatcher.cpp:1758-1797`, `:3805`, `http_server.cpp:134`, `:1805`, `:1831` | MOSS TE, VAE, distill files, edit adapter | presence by `exists()`, asked on every status frame |
| F5 | `moss_pipeline.cpp:274-284` `moss_baked_steps` (header `__metadata__` read); :286-321 `moss_offered_steps` (own `VersionedFileCache<int>` + own "reported" map); :323-336 `moss_offered_names`, `moss_variant_offered` | MOSS DiT classification extra (baked step count; unreadable = not offered) | a second header reader and a second per-version cache beside the registry's classify step |
| F6 | `moss_pipeline.cpp:147-243` `adopt_full_precision_identity`, `hash_full_precision_identity`, `check_moss_full_precision` (own recursive walk of `[dirs] moss`, own DiT test `layers.0.proj.qkv.weight` dtype I8 (:207-208), own `FpCache` reads/writes, a DETACHED hashing thread (:234-242)) | `[moss-full-precision]` sources | **a third hasher** with its own cache writes; files live outside every scanned dir (`conf/foxburrow.ini:361-364`, `/home/makefoxbot/models/moss-ref/`) |
| F7 | `dispatcher.cpp:1798-1831` Z-Image/Flux2/Anima bundles via R8; TE preference by name substring "bf16"/"fp16" (:1801-1810) | fixed parts | correct source (registry) but chosen at run time, after intake, and a missing part fails the accepted job ("no VAE file in registry") |
| F8 | `dispatcher.cpp:1919-1920`, `:1943-1944`, `moss_pipeline.cpp:349-357` tokenizers (`qwen_tok_`, `t5_tok_` loaded at boot, `main.cpp:1503-1513`; MOSS tokenizer lazily by path) | family tokenizers | a family is advertised even when its tokenizer is absent; the job fails at preparation ("Anima tokenizers are not initialized") |
| F9 | `dispatcher.cpp:3649-3662` `weakly_canonical` of each `moss_dirs` entry, compared with each Flux2VAE's parent | "is this VAE MOSS's" | a directory-role test written inline in the advertisement |

#### 1.3 Side kinds with their own listing (no hash, no header, `exists()` per call)

| # | Where | Listing | Resolve | Default name |
|---|---|---|---|---|
| S1 upscalers | `upscaler_cache.cpp:231-243` `available_names` | :246-255 `resolve` (own extension list) | :262-266 and again :301-305 ("RealESRGAN_x2plus" else first); claim default `http_server.cpp:2809`; `FoxBurrowWorker.cs:6410` | |
| S2 taggers | `tagger_cache.cpp:257-288` | :210-245 `resolve_tagger` (a SECOND copy of the PILOT2/JTP-3 layout rules) | `dispatcher.cpp:3306-3318` ("JTP-3") | |
| S3 bg removers | `bgremover_cache.cpp:182-198` | :157-167 | :207, :261; claim default "RMBG-2.0" `http_server.cpp:2820` | |
| S4 vision embedders | `embedder_cache.cpp:204-218` | :133-142 | :225, :261; `http_server.cpp:1575-1577`; `embed_local.cpp:19-24` | |
| S5 text embedders | `text_embedder.cpp:485-502` | :324-336 | :506, :546; `http_server.cpp:1549-1551` | |
| S6 standalone VAEs | `dispatcher.cpp:2350-2360` (inline walk of `vaes_dir`) | `config.cpp:1680-1692` `resolve_vae_path` (path built, never tested) | `[vae] sdxl` | |
| S7 embeddings | `prompt_embeddings.cpp` (629 lines): `EmbeddingStore` with its own walker thread, inotify, sweep, index file and sha256 (:311-552), `has` :581, `snapshot` :587 | own clip_l/clip_g validity test | n/a | |

Readers of those listings (all switch to the registry): `dispatcher.cpp:162-193` (startup log), `:208-237`
(pins by name), `:297-307` (`warm_pinned_models`), `:357-361` (`pinned_taggers`), `:2334-2340`
(`non_registry_model_groups`), `:3728-3749` (advertisement, each wrapped in `catch (...) {}` that would hide a
throw silently), `http_server.cpp:579`, `:1549`, `:1575`, `:1982` (`limits.upscalers`), `:6260` (welcome
`limits.upscalers`, a second copy), `:8113` (`/taggers`), `:8136` (`/bgremovers`).

#### 1.4 Hashing on the job path (after acceptance)

| # | Where | What |
|---|---|---|
| C1 | `content_digest.cpp:62-171` `FileDigests` cache, `file_content_identity` (full-file sha256 on first use), `known_file_content_identity`, `file_content_identity_in_flight`, `remember_file_content_identity` | process-wide lazy hasher keyed by canonical path |
| C2 | callers: `dispatcher.cpp:1020`, `:1111-1112`, `:1160-1161`, `:1478`, `:1484`; `lora_master.cpp:22-23`; `sdxl_checkpoint_loader.cpp:121`; `upscaler_cache.cpp:283`, `:314-315`; `tagger_cache.cpp:368`; `component_id.hpp:96` (`directory_content_identity`); `model_source.hpp:90`, `:103` (`content_tag`, 59 call sites); `moss_pipeline.cpp:176` | registry files get a hit (seeded by R13); every side-kind file and every `content_tag()` of a non-registry part is hashed on a job's preparation thread: a wait after acceptance |

#### 1.5 Readiness tests and waits outside the registry

| # | Where | What |
|---|---|---|
| D1 | `dispatcher.cpp:1102-1106` SDXL checkpoint Pending/Hashing → `prioritize` + `await_ready(5 min)` | wait |
| D2 | `dispatcher.cpp:1147-1158` SDXL LoRA Pending/Hashing/stale → `await_ready(2 min)` → "SDXL lora is not ready or compatible: X" | wait; text classifies `Retryable` (no rule in `events.hpp:139-348` matches it) |
| D3 | `dispatcher.cpp:1577-1602` `ckpt_resolve_cache_` (second resolve cache, size+mtime) | duplicate of the registry lookup |
| D4 | `dispatcher.cpp:1618-1620`, `:1673-1675` "accept: model scan still running" bounces (`discovery_complete`) | a routing bounce after acceptance |
| D5 | `dispatcher.cpp:1622-1632` checkpoint `await_ready(5 min)`; `:1677-1687` LoRA `await_ready(2 min)`; "timed out waiting for ..." (`Retryable`) | wait |
| D6 | `dispatcher.cpp:1633-1635` "checkpoint failed", `:1688-1690` "lora failed" | Failed tested at run time |
| D7 | `dispatcher.cpp:1691-1704` LoRA family mismatch ("arch=... doesn't match" → `ParamInvalid`; "is of no architecture this burrow recognises" → **`Retryable`**, no rule matches) | the wrong-family refusal, after acceptance |
| D8 | `dispatcher.cpp:1644-1646` model sha re-check ("accept: checkpoint ... is now file") | intentional run-time check, kept (file replaced after intake) |
| D9 | `host_warmer.cpp:166-173`, `:265-272`, `:361`, `:534-553` | its own Pending/Hashing → `prioritize`, Ready tests; `set_hint` answers `not_ready` distinct from `unknown_model` |
| D10 | `config_runtime.cpp:188-197` erase "h3" only when no H3 DiT is Ready and `discovery_complete()` | readiness of one part (the DiT) of one family, in the card gates |
| D11 | `http_server.cpp:4901-4940` `validate_models_ready`; `:3022-3028` training's own copy of the checkpoint test and its text; `:4980` `EmbeddingStore::has` | intake |
| D12 | `http_server.cpp:2793-2794` tag (`tagging_available`), `dispatcher.cpp:3306-3318` `resolve_tagger_name`, `http_server.cpp:1549-1584` embed (`wont_fit_forever`); upscale `:2802-2813` and bgremove `:2814-2823` check NOTHING at intake (a missing upscaler fails at run: "upscaler not found", `upscaler_cache.cpp:269`) | per-kind intake rules |

#### 1.6 Advertisement builders (each enumerates kinds on its own)

| # | Where | Kinds it lists |
|---|---|---|
| A1 | `dispatcher.cpp:3551-3823` `build_ops_advertisement` | 20 `list_checkpoints_of_kind` calls + five side caches; job kinds from group emptiness |
| A2 | `config_runtime.cpp:17-118` `model_groups_for` + `dispatcher.cpp:2328-2361` `non_registry_model_groups` | the same groups again, for card gates |
| A3 | `http_server.cpp:1963-2086` `ws_push_inventory` | SDXL, ZImage, Flux2, Anima, MOSS, LTX checkpoints (NOT SD15, NOT H3); LoRAs; private; embeddings; `limits.upscalers` |
| A4 | `http_server.cpp:1598-1897` `InventoryDeltaBroadcaster` | per changed name: `find_checkpoint`/`find_lora` + Ready test + MOSS variant re-derivation (:1801-1835) |
| A5 | `http_server.cpp:3759-3776` status frame and `:6396-6412` welcome | the same rendering of A1 written twice |
| A6 | `http_server.cpp:6583-6660` REST `/models` (no LTX, no H3), `/models/all` (all), per-family routes | a third and fourth kind list |
| A7 | `http_server.cpp:122-142` `moss_offered_checkpoints` | MOSS DiTs + variants; used by A3, A6 |

The family checkpoint kinds have ONE definition already: `checkpoint_kind()` (`model_registry.hpp:301-306`). A1,
A2, A3 and A6 do not use it, which is how A3 lost SD15 and H3 and A6 lost LTX and H3.

---

### 2. Today's state machine and what is advertised

#### 2.1 States of one entry

```
             scan (no row / row at another FileVersion)                  hasher: hash + header + classify
  (file) ───────────────────────────────────────────────> Pending ──> Hashing ──────────────────────────> Ready
     │                                                       ^           │ content defect / I/O error        │
     │ scan, row at this FileVersion, cv current             │           v                                   │
     └──────────────────────────────────────────> Ready      │        Failed (defect_version parks it)       │
     │ scan, row at this FileVersion, cv older               │                                               │
     └──────────────────────────────────────────> Ready + classification_stale ──(reread on queue tail)──────┘
                                                             │                       │ FileVersion moved
                                                             └───────────────────────┘ (back to Pending, :2481-2511)
```

- `classification_stale` is set at exactly one place, `model_registry.cpp:2073`, from `classifier_current`
  (`:2036-2037`). It is cleared at `:2138`, `:2435`, `:2444`, `:2497`, `:2546`, `:2774`, `:2886`.
- **Verified (owner check): nothing but the version number can mark a record stale.** `classifier_current` reads
  only the row's `cv`, its cached `kind`, `lora_arch` and the scan root's MOSS-ness (`:1973-2037`) against
  `kClassifierRevision` (`model_registry.hpp:214`, 15). The only other things that send a cached row back are the
  file's own content stamp (`FileVersion`, device not compared, `stamp_without_device` `:247`) and the fpcache row
  schema `v` = 3 (`:261`, `:1937`): both describe the file and the cache format, not the binary. The ELF build id
  exists in the tree only for the plan store (`plan_store.cpp:232`, `:326`, `:1047`), never the registry.
  `kClassifierRevision` is otherwise read only by the welcome and the classify answer (`http_server.cpp:6206`,
  `:7574`).
- Whether the number is raised only when answers change: the history comment (`model_registry.hpp:202-213`) shows
  each of 12-15 changed answers. Not mechanically checkable today; the revision table of 4.1 makes it reviewable.

#### 2.2 What is advertised today, and whether unready entries appear

| Path | File:line | Pending/Hashing | Stale (classification_stale) | Fixed parts checked |
|---|---|---|---|---|
| `inventory` / `inventory_loras` / `inventory_done` (welcome-time and `fetch_inventory`, `push_inventory_all` on settle) | `http_server.cpp:1963-2086`, `:1093-1112`, `:9127` | no (`list_*` filter Ready) | **YES**, listed, `arch` omitted | no |
| `inventory_delta` added/removed | `http_server.cpp:1794-1842` | no (removed until Ready) | **YES** (`lora_ready` tests status only, `:1816`) | no |
| `inventory_done.private_loras`, delta `private_loras` | `:2079`, `:1757`, `:1858` | no | **YES** (`private_loras` `model_registry.cpp:3051`) | no |
| `embeddings` | `:2083`, `:1846-1863` | EmbeddingStore's own rules (listed only after its walk hashed it) | n/a | n/a |
| status `models_available` + `job_kinds` | `:3759-3776` via A1 | no | **YES** (`kGroupLoras` from `list_checkpoints_of_kind(LoRA)`, `dispatcher.cpp:3722`) | **no**: H3 DiT listed whether or not its TE/VAEs exist; `job_kinds.video` true with only the DiT |
| welcome `models_available`, `job_kinds`, `limits.upscalers` | `:6396-6412`, `:6260` | no | **YES** | no |
| REST `/api/v1/models*`, `/api/v1/loras*` | `:6583-6680` | only with `?include_unhashed=1` | **YES** | no |
| card gates (`allow_models`/`deny_models` groups, h3 erasure) | `config_runtime.cpp:17-118`, `:188-197` | no | **YES** | DiT only |
| side kinds (upscalers, taggers, bgremovers, embedders) | A1 `:3728-3749` | listed the moment the file EXISTS, before any hash (C2 hashes it on the job path) | n/a | n/a |

Answer to plan check 1 (still true at 4d2e8517): a stale entry is advertised everywhere a Ready one is.

---

### 3. Today's intake

#### 3.1 Where a job is accepted

| Door | File:line | Check | Code / text |
|---|---|---|---|
| REST `/generate` family | `http_server.cpp:2421-2423` | `validate_models_ready` | `model_not_ready` |
| WS `claim` generate/img2img | `:2853-2856` | `validate_models_ready` | `model_not_ready` |
| WS `claim` train | `:3022-3028` | own copy | `model_not_ready`; family mismatch `bad_params` |
| REST `/api/v1/jobs/<kind>` | `:7133-7141` | `validate_models_ready` | `{"code":"model_not_ready"}` |
| WS claim tag | `:2793-2801` | `tagging_available`, `resolve_tagger_name` | `wont_fit`; thrown `invalid_argument` |
| WS claim embed (both) | `:1500-1586` via `:2826`, `:2392` | model in `available_names()` | `wont_fit_forever` "embed: this burrow has no text embedder 'X'" / "... vision encoder 'X'" |
| WS claim upscale / bgremove | `:2802-2823` | nothing | (fails at run, `ModelNotFound`) |

#### 3.2 The unknown texts (frozen; unchanged by this design)

`validate_models_ready` (`http_server.cpp:4901-4940`):
- `checkpoint 'NAME' is not available (unknown or not finished hashing)` (`:4907-4908`)
- `checkpoint 'NAME' on this burrow is file SHA, not the requested SHA` (`:4913-4914`)
- `lora 'sha256=HEX' is not available on this burrow` (`:4929`)
- `lora 'NAME' is not available (unknown or not finished hashing)` (`:4935-4936`)
- `embedding 'sha256=HEX' is not available on this burrow` (`resolve_prompt_embeddings`, `:4981`)

All go out as `claim_error` with `code: "model_not_ready"` (the bot maps it to `AffinityStale`,
`FoxBurrowWorker.cs:6545`). The unknown and the unhashed cases are ALREADY one rejection; the gap is that a
stale entry passes it (the test is `status == Ready` only) and then waits in the dispatcher.

Run-time texts (job event, `classify_error`, `events.hpp:263-273`): `unknown checkpoint: X`, `unknown lora: X`,
`lora failed: X`, `no VAE ...`, `no text encoder ...`, `... not found` → `ModelNotFound`. Wrong family:
`lora 'X' arch=A doesn't match B` → `ParamInvalid` (`:338-347`).

---

### 4. The design

Rules it implements (plan lines 33-43, 64-72, 87-125): a file that is not hashed and ready does not exist to
anything outside the burrow's own intake work; nothing waits; advertisement shows only ready things and a model
only with its family's fixed parts ready; intake tests the whole job and rejects at once with the never-seen
rejection, prioritizing silently; "on disk, not hashed" is a separate answer for install/sync/copy checks; a
ready LoRA of the wrong family keeps its own refusal; staleness is the cache's number, never the build.

#### 4.1 E1: one state per file (`model_registry.hpp/.cpp`)

**State.** Extend the existing enum (R1); no new type:
```cpp
enum class HashStatus { Pending, Hashing, Rereading, Ready, Failed };
```
- `Rereading` = hashed, cached classification from an older `cv`, waiting for this classifier. It replaces
  `ModelEntry::classification_stale` (deleted) and the reread special case in `process_entry` (R6: `reread`,
  `in_flight = Ready`, `kept_stale`).
- **Usable iff `status == Ready`.** That one predicate is the readiness rule everywhere.
- `wire_lora_arch()` (both, R2) is deleted: a Ready entry's `lora_arch` is always this classifier's; its 10
  callers read `lora_arch`. `ModelIdentity::lora_arch` keeps its comment minus the stale clause.

**Names belong to Ready entries only.** `publish_name_locked` (`:965-982`) publishes a checkpoint/LoRA name only
when `status == Ready`; every other status withdraws (the existing `withdraw_name_locked` path, which already
prefers a Ready successor). Consequences:
- `find_checkpoint`, `find_lora`, `find_lora_by_sha256`, `find_by_hash` return usable entries only; the six
  caller re-tests of `status` (`dispatcher.cpp:1107`, `:1155`, `:1622-1636`, `:1677-1690`, `http_server.cpp:4906`,
  `:4928`, `:4934`, `:3023`, `:2891`, `host_warmer.cpp:167`, `:267-272`, `:361`, `:548-552`) are deleted.
- `by_sha256_` already holds Ready only; it stays.
- One new read, `find_known(std::string_view stem_or_sha) -> std::optional<ModelEntry>` over `by_path_` (any
  status). What exists: `by_path_` lookup in `prioritize` (`:2981`) and the debug filter over `list_all()`
  (`http_server.cpp:6513-6527`). It is the only door to unready entries, used by exactly two callers: intake's
  silent `prioritize` (4.5) and the "on disk, not hashed" answer (4.8). `list_all()` is folded into it (its only
  caller is that debug filter).

**Scan restore** (`:2057-2078`): a complete row with a current classification is restored Ready and published (as
today). A complete row from an older classifier is restored `Rereading`, its name NOT published, and queued on the
reread queue. A cache hit still publishes `ModelReady` only when Ready.

**The revision table replaces the `untouched_by_N` chain** (`:1977-2037`). Same predicates, moved verbatim,
written once:
```cpp
struct ClassifierRevisionChange { int revision; bool (*rereads)(const CachedRowFacts&); };
inline constexpr ClassifierRevisionChange kClassifierRevisionChanges[] = {
  {9,  /* LoRA cached arch=anima */}, {10, /* Unknown | Z-Image LoRA | MossDiT | under a moss dir */},
  {11, /* Unknown */}, {13, /* Unknown | LoRA */}, {14, /* Unknown | LoRA */}, {15, /* Unknown | LoRA */},
  {16, /* MossDiT (4.1 MOSS steps below) */}};
// a row with cv = c is current iff no change with c < revision <= kClassifierRevision rereads it
```
`kClassifierRevision` becomes `kClassifierRevisionChanges.back().revision` (one source). A row with no `cv`
(`cvit == end`) is not current (as today). Raising the number now means appending one row whose predicate names
what changed: the owner's "the number rises only when the classifier's answers change", reviewable line by line.

**MOSS baked steps join classification (F5).** `classify()` already reads the header; it also reads
`__metadata__.foxburrow_moss_steps` for a `MossDiT` into `ModelEntry::moss_steps` (the field exists, hpp:277) with
`moss_baked_steps`' validation (1..64; AS BUILT 12-19: an invalid value makes the file Failed with that reason,
parked until it changes; the row's field is `moss_steps`).
Revision 16 rereads MossDiT rows only (a handful per burrow). Deleted: `moss_offered_steps` and its
`VersionedFileCache` + `reported` map; `moss_baked_steps(ModelSource)` (`dispatcher.cpp:1768`, `:1927` read
`entry.moss_steps` instead).

**Queues.** `hasher_loop` serves three queues in strict order, replacing `queue_` + `Queued{stale, at_tail}` +
`stale_tail_` (R5):
1. `prioritized_` (from `prioritize`),
2. `reread_` (Rereading; ordered by last use, then path),
3. `fresh_` (Pending).
Rereads first: each is a header read (no re-hash, `process_entry` skips hashing when `sha256` is set, `:2564`),
and each returns a file to the advertised set; a fresh 6 GB hash would hold hundreds of them back.
`prioritize(path)` moves the entry from `reread_` or `fresh_` to `prioritized_` (same O(n) walk as today, now of
one queue; it runs only on an intake miss). `fresh_pending_` keeps its meaning; `fire_inventory_settled` fires when
`fresh_` drains (gates) and again when everything drains (as `report_hash_progress` does now, `:2317-2331`).

**Last use (persisted, for reread order).** The fpcache row gains extra `lu` (UTC day number,
`floor<days>(system_clock::now())`). Intake records the day in memory per entry when a job resolves the file; the
hasher thread writes changed `lu` values through the existing `put_keeping` row write in batches (no write on the
HTTP thread, no new file, no schema file: fpcache extras are an open key map). A crash loses at most the unwritten
batch, which only reorders rereads.

**`process_entry`.** One path for both kinds of work: Pending → Hashing, Rereading stays Rereading while owned.
Success → Ready, name published, `ModelReady` published (a reread's completion is now an advertisement change, so
the "reread says nothing per file" rule `:2624-2635` is deleted). I/O failure on a Rereading entry: stays
Rereading, re-queued by the next sweep (never advertised meanwhile). Content defect: Failed (as today). Changed
FileVersion: Pending, hashed like a new file (as today, `:2481-2511`).

**Roots: one list instead of eight `*_dirs` (R3), with the side kinds added.**
```cpp
struct RegistryRoot { std::filesystem::path path; ModelKind hint; bool single_file = false; };
std::vector<RegistryRoot> roots;   // replaces checkpoint_dirs ... moss_dirs
```
What exists: the eight vectors and three loops over them (`:1211-1228` walk tiers, `:1318` watch seeding,
`:1745-1753` sweep), each repeating the family list. Tier order (checkpoints, family dirs, side kinds, LoRAs
last) is the order of `roots`, built once in `Dispatcher` (`dispatcher.cpp:140-150`) from the config. New hints:
- `Upscaler` ← `upscaler_dirs`: `.pth`, `.pt`, `.safetensors` (today's `is_upscaler_file`); hashed; a `.pth/.pt`
  has no safetensors header, so its classification is the role (the loader parses it at load, as today).
- `Tagger` ← `tagger_dirs`; `BgRemover` ← `bgremover_dirs`; `VisionEmbedder`, `TextEmbedder` ← `embedder_dirs`
  (told apart by today's `is_qwen3_dir` / `is_text_embedder_dir` tests, moved into classification);
  `StandaloneVAE` ← `vaes_dir`; `Embedding` ← `[dirs] embeddings` (classification = EmbeddingStore's clip_l
  [n,768] + clip_g [n,1280], 1 <= n <= 75 test, moved).
- `single_file = true` roots for the parts named by path outside every scanned dir: each `[moss-full-precision]`
  weight and LoRA file (F6). Watched through its parent directory (the watch code already watches directories,
  `add_watch_locked` `:1328`); only the named file is registered.
- **Multi-file units.** The registered entry is the weight file; its `name` is the unit's (the directory name for
  `<dir>/<name>/model.safetensors`, else the stem). Sidecars (`tags.json`, `tokenizer.json`) are listed in
  `ModelEntry::sidecars` as `{path, FileVersion, sha256}` (the field DESIGN 9.1 D.7 asks for, plan line
  8475-8477), hashed in the classify step (kilobytes). A missing sidecar makes the unit Unknown with that reason;
  a watcher event on a sidecar puts the owning entry back to Pending (weight hash kept when its FileVersion is
  unchanged). This replaces S2's two copies of the PILOT2/JTP-3 layout rules with one classifier.
- Directory roles replace F9: an entry's role comes from its root, so "a Flux2VAE under a moss root is MOSS's"
  is the entry's hint, not a `weakly_canonical` comparison per advertisement.

**Deleted by E1:** `await_ready`, `ready_cv_`, `classification_stale`, `wire_lora_arch` (2), `Queued::stale`,
`Queued::at_tail`, `stale_tail_`, `enqueue_locked(stale)`, the `untouched_by_N` chain, `list_all`, and the unused
R7 functions `find_zimage_dit`, `list_zimage_dits`, `find_flux2_dit`, `list_flux2_dits`, `find_anima_dit`,
`list_anima_dits`, `lora_names`. `EmbeddingStore` keeps only `load(sha256)` of vectors, fed the path by the
registry (its walker thread, inotify, sweep, index file, `has`, `snapshot`, `generation`, `set_on_change` go).

#### 4.2 E2: one way to find a ready file of a kind

Generalise R8/R9 instead of adding siblings:
```cpp
std::optional<ModelEntry> find_ready(ModelKind kind, std::string_view name) const;      // by name, Ready only
std::optional<ModelEntry> first_ready(ModelKind kind, ReadyPick pick = ReadyPick::ByName) const; // Smallest|Largest|ByName
std::optional<ModelEntry> default_ready(ModelKind kind) const;
```
- `find_checkpoint` stays the name for checkpoint kinds (MOSS variant logic intact, but `moss_variant_offered`
  reads `entry.moss_steps` and the distill parts' readiness, no header read); `find_ready` serves the side kinds.
- `first_ready` replaces the six `first_*` (R8). The Z-Image TE preference ("bf16"/"fp16" in the DiT name →
  Largest) moves with the bundle resolver (4.3).
- `default_ready(kind)` (the name DESIGN 9.1 D.7 uses) is the one empty-name rule: Upscaler "RealESRGAN_x2plus"
  if Ready else first Ready by name; Tagger "JTP-3" likewise (and permitted by `tagger_model_available`); every
  other kind, first Ready by name (SDXL checkpoint: replaces `checkpoint_names().front()`, R9). Called at INTAKE,
  so the accepted job carries a concrete name and preparation cannot pick a different file than intake checked.
  Deleted: `checkpoint_names`, the claim's literal defaults `"RealESRGAN_x2plus"` (`http_server.cpp:2809`) and
  `"RMBG-2.0"` (`:2820`), the cache-side defaults (S1-S5), `resolve_tagger_name`'s default half.

#### 4.3 E3: "ready" for a model includes its family's fixed parts (one resolver, shared with the job)

One function decides which files a job of a model uses, and the advertisement asks the same function:
```cpp
struct BundleParts { std::vector<ModelEntry> parts; };               // every file, each a Ready entry
struct PartMissing { ModelKind kind; std::string what; };            // for the log and the refusal text
std::expected<BundleParts, PartMissing> resolve_bundle(const ModelRegistry::ReadView&,
                                                       const ModelEntry& model, const BundleAsk& ask);
// BundleAsk: the request's own part choices (vae_override, text_encoder_override, hires_upscaler,
// has_loras, has_ref_images, distilled variant); empty for the advertisement's question
```
What exists: the per-family file choice inside `resolve_generate_host_` (`dispatcher.cpp:1757-1908`), the H3/LTX/
MOSS path functions (F1-F4), `moss_edit_available`/`moss_distill_available` (F4), `moss_full_precision_of` (F6)
and the advertisement's own per-kind lists (A1). `resolve_bundle` is that file choice extracted, reading registry
entries instead of paths; the dispatcher's bundle build keeps everything that is not file choice (ModelSource
selection prefixes, step overrides, prepared text) and takes its files from the result.

Per family (each part must be a Ready registry entry; "preference" means the preferred file if Ready else the
other, decided by registry state, never by `exists()`):
- SDXL / SD15: the checkpoint; the `[vae] sdxl` default when configured (StandaloneVAE); `ask.vae_override` when
  given (not "embedded").
- Z-Image / Flux2 / Anima: DiT + `first_ready(VAE kind)` + `first_ready(TE kind, pick)`; the family tokenizer
  object loaded (F8: a startup object, see Q4).
- LTX: DiT + Gemma (NVFP4 preferred, `kGemmaFileNvfp4`) + projection + TAE, all Ready entries under the LTX root.
- H3: DiT + TE (`[minimax_h3] text_encoder`, or `ask.text_encoder_override`, both found as Ready `H3TextEncoder`
  entries by file name under the H3 root, replacing `exists()` at `dispatcher.cpp:1842`) + video VAE (int8 file
  preferred) + audio VAE + tokenizer; VDN branch and adapter when `h3_vdn` is on; the adaLN grid when
  `ask.has_loras` and the grid file is known to the registry (Q6).
- MOSS: DiT + TE + VAE (`[moss]` names) + tokenizer; the three distill files for the distilled variant name;
  the edit adapter when `ask.has_ref_images`; the `[moss-full-precision]` entries of this DiT when
  `ask.has_loras` (`moss_bakes_dit_loras`).

Advertisement asks with an empty `BundleAsk`: a model is listed only when its fixed parts resolve. Variants and
capabilities that depend on optional parts ask for them explicitly: the MOSS distilled name only when the distill
files are Ready; `job_kinds.edit` only when a MOSS model resolves with `has_ref_images`. This replaces
`moss_edit_available()` and `moss_distill_available()` (and the edit adapter's own once-per-cause log: the
registry already logs a missing or Unknown file once).

`check_moss_full_precision` keeps only its configuration check (every MOSS DiT has a `[moss-full-precision]`
entry naming files that exist: a startup configuration error, kept as a throw); its walk-and-DiT-test reads the
registry's MossDiT entries; its hashing thread, `adopt_full_precision_identity` and `hash_full_precision_identity`
are deleted (those files are registry roots now, F6).

#### 4.4 E4: one readiness snapshot for every advertisement

```cpp
struct ReadyInventory {
  std::uint64_t generation;                                 // registry change counter at build
  std::vector<ModelIdentity> checkpoints;                   // every checkpoint_kind() entry whose bundle resolves
                                                            // (+ MOSS variants; moss_steps on each)
  std::vector<ModelIdentity> loras;                         // Ready catalogue LoRAs whose family has a listed model
  std::vector<std::string> private_lora_hashes, private_lora_names;
  std::vector<std::string> embedding_hashes;
  ModelGroups model_groups;                                 // today's models_available / gate groups
  std::set<AdvertisedJobKind> job_kinds_models;             // the model half of each job kind
};
ReadyInventory ModelRegistry::ready_inventory() const;      // one shared-lock pass over by_path_
```
What it replaces, one function for all: `model_groups_for` + `non_registry_model_groups` (A2), the per-kind lists
and `add_if_allowed` sources of `build_ops_advertisement` (A1), `ws_push_inventory`'s lists (A3),
`moss_offered_checkpoints` (A7), the REST lists (A6), `private_loras()` and `EmbeddingStore::snapshot()`
(R12, S7). Checkpoint kinds come from `checkpoint_kind()` (hpp:301), so every list has every family (fixes A3's
missing SD15/H3 and A6's missing LTX/H3; the bot already ignores unknown families by kind word).

Consumers:
- `build_ops_advertisement(const ReadyInventory&)`: ops union unchanged; `models_available` = the snapshot's groups
  through the per-card `gpu_allows_model` probe (unchanged); job kinds = ops test AND `job_kinds_models`.
  Generate: any listed image checkpoint; GenerateHires/Upscale: a Ready Upscaler; Tag: a Ready Tagger that
  `tagger_model_available`; BgRemove, Embed, TextEmbed: their kind; Video: a listed LTX or H3 checkpoint (bundle
  resolved, so a DiT without its TE no longer advertises video); Edit: MOSS with the edit adapter. The five
  `catch (...) {}` around side-cache listings (`dispatcher.cpp:3728-3749`) go with the caches (they hid throws
  silently).
- The status frame and the welcome render through ONE `advertisement_json(const OpsAdvertisement&)` (A5's two
  copies, `http_server.cpp:3759-3776` and `:6396-6412`, become calls). Same JSON.
- `apply_gpu_model_gates` keeps card properties only (MOSS sm_89, `config_runtime.cpp:199-215`); the h3 erasure
  (D10) is deleted: a card is not offered H3 work unless the snapshot lists an H3 checkpoint, which already
  implies its parts. The `discovery_complete()` guard goes with it.
- `ws_push_inventory`, `limits.upscalers` (both copies), `/taggers`, `/bgremovers`, REST lists: the snapshot.

Cost: one walk of `by_path_` (glucose ~3,000; maltose ~37,000 entries), copying identities only (as
`list_lora_identities_of_arch` does today). The advertisement is built per status frame (5 s) today with ~20
locked list calls; one walk replaces them. T6 measures it.

#### 4.5 E5: deltas, unchanged in shape, taught dependants

`InventoryDeltaBroadcaster` (`http_server.cpp:1598-1897`) keeps its per-name coalescing (500 ms) and frame shape.
Changes:
- A changed name is added iff `find_checkpoint`/`find_lora` returns it (Ready-only after E1) AND, for a
  checkpoint, its bundle resolves (the same `resolve_bundle`). The MOSS variant re-derivation (`:1797-1835`)
  reads `moss_steps` and the distill parts' readiness instead of `moss_offered_steps` + `exists()`.
- **Dependants.** When a fixed-part entry (any non-checkpoint, non-LoRA kind) becomes Ready or leaves Ready, the
  registry publishes `ModelReady`/`ModelRemoved` for every checkpoint name of that family (one loop over the
  checkpoint name map, under the same lock as the state change). They land in the same coalesced frame, so the
  bot never sees a model listed in a frame where its part is gone. When a model family loses its last listed
  model, its LoRAs leave too (same loop, LoRAs of that `lora_arch`).
- `private_loras` and `embeddings` keep their whole-set-when-changed rule, read from `ready_inventory()`.
- `send_embeddings_if_changed` keys on the registry's generation instead of the EmbeddingStore's.

Alternative rejected: rebuild `ready_inventory()` per coalesced change and diff. Simpler to reason about, but a
37,000-entry rebuild per 500 ms window during a reread, and it rewrites a broadcaster whose name semantics
(renames, private moves, untyped removal) are already right.

#### 4.6 E6: intake tests the whole job and rejects at once

One function replaces `validate_models_ready`, `resolve_prompt_embeddings`' store test, the training copy
(D11), and the side-kind model tests (D12):
```cpp
std::optional<IntakeRefusal> check_job_ready(ModelRegistry&, JobIntake& job);   // IntakeRefusal{code, text}
```
For a generate (all under one `ReadView`):
1. Model: empty → `default_ready` (written back into the params). `find_checkpoint`; `sha256_is_requested`;
   `resolve_bundle(model, ask)` with the request's VAE override, TE override, hires/enhance upscaler, LoRAs,
   reference pictures.
2. Each LoRA: `sha256=HEX` → `find_lora_by_sha256` and rewrite to its name (as today); else `find_lora`.
3. Each `<emb:HEX>` → `find_ready(Embedding, hex)`; vectors loaded now (as today, `:5007-5016`).
4. **Wrong family (owner rule 7)** for a READY LoRA: the dispatcher's two tests (`dispatcher.cpp:1691-1704`)
   move here, with their texts unchanged, code `bad_params` (the code training already uses for a family
   mismatch, `http_server.cpp:3029-3031`; the bot maps it to `PermanentReject`, which is right: a hash has one
   family on every burrow of one classifier revision). The SDXL path's merged "SDXL lora is not ready or
   compatible" (D2) is deleted: not-ready is (5), wrong family is this one.
5. **Any miss** (model, part, LoRA, embedding not Ready): `find_known(name or hash)`; if the file is known and
   not Ready, `prioritize(path)`, silently. Then the refusal is today's code and today's text for that item,
   chosen by item kind, exactly as a never-seen name gets it (3.2). A missing PART is refused with the model's
   text (`checkpoint 'NAME' is not available (unknown or not finished hashing)`): to the client the model is
   not there. The part is named only in the burrow's log line.
For the other kinds, each keeps the rejection a never-seen name gets today, now fed by `find_ready`:
embed `wont_fit_forever` (`:1549-1584`), tag `wont_fit`; upscale and bgremove gain an intake test with
`model_not_ready` and `upscaler 'NAME' is not available (unknown or not finished hashing)` /
`background remover 'NAME' ...` (an existing code and the existing text pattern; today a never-seen upscaler is
accepted and fails at run with `ModelNotFound`, so this is the same answer given at the door instead of after
acceptance). Training: steps 1, 5 and its existing family `bad_params`.

Callers: `http_server.cpp:2421`, `:2855`, `:3022`, `:7134`, the four side-kind claim branches, and REST
`/generate`. `ReadView` is copied out before any `prioritize` (registry lock not held across it: the queue lock
order `mu_` → `q_mu_` is kept by releasing `mu_` first, as `prioritize` itself does at `:2979-2985`).

The hint door (D9): `HostWarmer::set_hint` answers `unknown_model` for a known-unready stem (and prioritizes);
the `not_ready` state word is no longer sent. The bot already treats the two alike (`FoxColdWait.cs:40`, `:242`;
`FoxBurrowWorker.cs:5946`). `host_warmer.cpp:166-173`, `:534-553` use `find_checkpoint` (Ready-only) plus one
`prioritize_known(stem)`.

#### 4.7 E7: no wait after acceptance (`dispatcher.cpp`)

Deleted: D1 (`:1102-1106`), D2's wait and merged text (`:1145-1158`), D3 `ckpt_resolve_cache_` + `ckpt_resolve_mu_`
(`:1577-1602`, `:1636-1639`), D4 both bounces (`:1603-1620`, `:1669-1675`), D5 (`:1622-1632`, `:1677-1687`),
D6 (`:1633-1635`, `:1688-1690`), D7 (moved to intake), `checkpoint_names()` defaults (`:1091-1096`, `:1559-1564`).
Kept: D8 (the file under the name changed after intake: `accept:` → Capacity, the bot re-routes).

At resolve the entry can only be absent if the file was removed or replaced after intake. Then the resolver throws
today's texts (`unknown checkpoint: X`, `unknown lora: X`, and for a part `unknown model: <part file>`), which
`classify_error` already maps to `ModelNotFound` (`events.hpp:268-273`). No new field, no new class.

Job-path hashing (C1/C2): every file a job opens comes from a Ready entry whose `sha256` is its identity.
`ModelSource` gains a constructor from a `ModelEntry` (path + FileVersion + sha256, plus sidecars); its
`content_tag()` returns that and `require_current()` checks the FileVersion (the existing changed-file
protection). `file_content_identity` / `known_` / `_in_flight` / `remember_` / `directory_content_identity` and
the `FileDigests` cache are deleted when their last caller is converted (DESIGN 9.1 converts the cache classes
that hold most of them; this design converts `dispatcher.cpp:1020`, `:1111`, `:1160`, `:1478`, `:1484`,
`lora_master.cpp:22`, `sdxl_checkpoint_loader.cpp:121`, `moss_pipeline.cpp:176`, `component_id.hpp:96`, and the
upscaler `is_warm` probe, which becomes "pool has the key built from the entry's sha256").

#### 4.8 E8: "on disk, not hashed", only for the places that ask

No pushed list. The existing REST flag `?include_unhashed=1` (`http_server.cpp:6480-6527`, full form with
`status`) is the answer, extended to the existing detail route: `GET /api/v1/loras/detail?keys=<sha256|stem>
&include_unhashed=1` resolves each key through `find_known` (any status) and returns the full form with
`status` ∈ today's words (`pending` for Pending and Rereading, `hashing`, `ready`, `failed`; no new word). The
private upload already answers `"status":"present"` for a file on disk (`:5210-5214`): an install check, kept.
Install, sync and copy checks call these; no routing reader may (3.2's concern). Rule 6 holds: no failed state is
sent anywhere routing reads.

Why pull, not push (the earlier design's `pending` list): the owner limited it to "the places that ask exactly
that"; a pushed list goes to every session, changes the inventory frames, and for maltose's tens of thousands of
files during a reread would be most of the traffic.

#### 4.9 Threading and locking

- Registry: `mu_` (FairSharedMutex, non-recursive) guards entries and name maps; `q_mu_` the three queues; order
  `mu_` → `q_mu_` (as today, `fail_or_retry` `:2422-2441`). `ready_inventory()` and `resolve_bundle` run under
  ONE shared hold through a private `ReadView` (no public locking method is called under it: that would
  self-deadlock behind a later ticket). No file I/O under `mu_`: MOSS steps are now an entry field, so the
  advertisement reads no header (today `moss_offered_steps` reads headers on the status thread).
- Dependant publication (4.5) collects names under the exclusive hold and publishes after unlocking (the existing
  `promoted` pattern, `publish_name_promotions` `:1029`).
- `lu` writes happen on hasher threads through the fpcache's own lock (`caches_mu_` is a leaf).
- Intake: copies entries out, releases `mu_`, then `prioritize` (`mu_` shared, release, `q_mu_`).
- EmbeddingStore's thread and the MOSS full-precision thread are gone: one fewer detached thread.

#### 4.10 What could regress, and its handling

1. **A classifier bump withdraws the files it rereads** until each is read. With revision 15 that is every LoRA.
   The burrow never waits (owner ruling); LoRAs rejoin one by one, last-used first, rereads ahead of fresh hashes;
   bumps roll one burrow at a time so others serve (same-models-all-burrows). Logged: Rereading count at start
   and at zero. T2 measures the window.
2. **A burrow just restarted**: warm rows at the current number are Ready at scan time exactly as today; only
   stale rows and new files are absent, and the burrow serves at once.
3. **First start after this build**: side kinds are hashed once (upscalers tens of MB; embedders and text
   embedders several GB). Until then Upscale/Hires/Embed/TextEmbed/Tag are not advertised on that burrow (minutes;
   persisted afterwards in fpcache). Revision 16 rereads MossDiT rows only.
4. **A folded-part mistake hides a family.** Prevention: advertisement and job share `resolve_bundle`; detection:
   T3, T5 diff the advertisement against a capture taken before the build.
5. **An `exists()`-based preference becomes a state-based one** (H3 int8 VAE, LTX NVFP4 Gemma): while the
   preferred file hashes, the other is used if Ready. Identity follows the sha, so masters never mix.
6. **Old bot + new burrow**: no frame changes. The bot sees fewer items (stale LoRAs, part-less models); a claim
   that races a removal gets `model_not_ready` → `AffinityStale` as today (the 3.3 design decides more).
7. **Intake now refuses upscale/bgremove names and wrong-family LoRAs** that used to fail after acceptance:
   earlier, same answers.

#### 4.11 Edits per file (summary)

- `include/foxburrow/model_registry.hpp`: `HashStatus::Rereading`; delete `classification_stale`, both
  `wire_lora_arch`, `await_ready`, `ready_cv_`, `Queued` stale fields, `stale_tail_`, R7 functions, `lora_names`,
  `checkpoint_names`, six `first_*`, `list_all`; add `RegistryRoot`, `ModelEntry::sidecars`, `find_known`,
  `find_ready`, `first_ready`, `default_ready`, `ready_inventory`, `ReadView`, `kClassifierRevisionChanges`;
  new `ModelKind`s `Upscaler`, `Tagger`, `BgRemover`, `VisionEmbedder`, `TextEmbedder`, `StandaloneVAE`,
  `Embedding` (with `family_of` → Unknown and `model_kind_word` → "unknown", as other parts).
- `src/model_registry.cpp`: scan restore, revision table, three queues, `process_entry` single path,
  `publish_name_locked` Ready-only, dependants, roots, side-kind classification, sidecars, MOSS steps, `lu`.
- `include/foxburrow/ready_inventory.hpp` (new, the snapshot struct) or inside `model_registry.hpp`.
- `src/bundle_resolve.cpp` (new home of `resolve_bundle`, extracted from `dispatcher.cpp:1757-1908`).
- `src/dispatcher.cpp`: E7 deletions; bundle via `resolve_bundle`; `build_ops_advertisement(ReadyInventory)`;
  delete `non_registry_model_groups`; pins and `warm_pinned_models`/`pinned_taggers` read the snapshot (a pin is
  a name policy: it applies when the file is Ready; `warm_pinned_models` re-runs on settle).
- `src/config_runtime.cpp`: delete `model_groups_for`, the h3 erasure; `model_gate_groups` takes the snapshot.
- `src/http_server.cpp`: `check_job_ready` and its callers; `ws_push_inventory`, REST, `limits.upscalers`,
  `/taggers`, `/bgremovers` from the snapshot; one `advertisement_json`; delta dependants; `moss_offered_checkpoints`
  deleted; detail `include_unhashed`.
- `src/host_warmer.cpp`: Ready-only lookups, `unknown_model` for unready.
- `src/moss_pipeline.cpp`: delete `moss_offered_steps`, `moss_baked_steps`, `moss_distill_available`,
  `moss_edit_available`, the full-precision hashing; keep config validation.
- `src/ltx_pipeline.cpp`, `src/minimax_h3_pipeline.cpp`: path functions keep only the configured names that
  `resolve_bundle` looks up (no `exists()`).
- `src/upscaler_cache.cpp`, `tagger_cache.cpp`, `bgremover_cache.cpp`, `embedder_cache.cpp`, `text_embedder.cpp`:
  delete `available_names`, `resolve`, `resolve_tagger`, defaults; `prepare` takes a Ready entry (DESIGN 9.1
  later deletes the classes themselves).
- `src/prompt_embeddings.cpp`: keep `load`; delete the store's discovery.
- `src/content_digest.cpp`: delete the lazy hasher once its callers are converted.
- `src/config.cpp`: `resolve_vae_path` deleted (StandaloneVAE by name via `find_ready`).
- `include/foxburrow/events.hpp`: no rule added; "timed out waiting", "SDXL lora is not ready", "checkpoint failed"
  texts no longer exist, so nothing depends on their (wrong) Retryable fall-through.

---

### 5. Open questions (could not be settled from the code)

- **Q1. A machine-readable "what was missing" for the bot (3.3).** The earlier design's typed `missing` field
  contradicts "job-event format unchanged". This design adds nothing; the bot can learn from the inventory delta
  (the removal is sent in the same coalescing window) and the item is named in the existing text. Checked:
  `FoxBurrowWorker.cs:6518-6570` maps codes only. If 3.3 needs the item typed, that is an owner call on the wire.
- **Q2. DESIGN 9.2's `ModelUnknown` vs `ModelAbsent`** (plan lines 8911-8912) would make unready distinguishable
  from unknown on the wire, against Item 3 rule 1. Recommend one reason. Checked the 9.2 enum text only.
- **Q3. LoRA-shaped files in `[dirs] moss`** (distill `lora.safetensors`, the edit adapter, any LoRA kept beside
  the DiTs): `scan_directory` walks the moss root with hint Unknown and `publish_name_locked` has no root test, so
  such a file classified as a MOSS LoRA would be listed as a catalogue LoRA named "lora"/"adapter_model". Not
  verifiable without the disk (no ssh from a design agent). Check: `GET /api/v1/loras` on glucose for those names.
  The roles of 4.1 fix it either way (files under a family root are parts, never catalogue LoRAs).
- **Q4. Tokenizers.** CLIP vocab/merges, Qwen3 and T5 tokenizers are boot assets (`main.cpp:1488-1513`); the H3
  and MOSS tokenizers are files under family roots (`h3_tokenizer_path`, `[moss] tokenizer`). Recommendation:
  family tokenizers under a family root become part files (hashed, no header: role kind `Tokenizer`), boot assets
  stay boot validation, and `resolve_bundle` requires the loaded object. Owner to confirm the split.
- **Q5. The LLM** (`[llm] dir`, `config.cpp:844-856`) is one model loaded by its service at start, never a user
  choice. Left outside the registry; its readiness is the service's. Confirm.
- **Q6. H3 adaLN grid** is "optional: absent means adapters skipped loudly" (`minimax_h3_pipeline.cpp:308-316`).
  Present but not yet Ready: this design refuses H3 LoRA jobs at intake until it is Ready (never a silent quality
  change). Alternative: treat as absent (logged). Owner pick; recommendation as designed.
- **Q7. Reread window per burrow after a bump** (plan check 5, for the record): measured by T2 on glucose and
  extrapolated to maltose's count; not knowable from code.
- **Q8. `prioritize` is an O(n) walk** of one queue under `q_mu_`; on maltose's ~37,000-entry reread queue that is
  per intake miss. Fine at today's miss rate; if T4's timing shows otherwise, index the queues by entry.

---

### 6. Test plan (quick, targeted; glucose with the running daemon; minutes each)

- **T1 Stale not advertised, rejoins.** Daemon stopped for the build restart: back up one LoRA dir's `.fpcache`,
  lower one row's `cv` by one. Start. Pass: `GET /api/v1/loras` lacks the hash at once; a claim naming it gets
  `model_not_ready` with today's text, immediately (no dispatcher line); the log shows `prioritize` and the reread;
  the hash appears in the next delta. Restore the file.
- **T2 Reread duration (record only).** A test build with one appended revision row touching LoRAs, never
  deployed: start-to-zero Rereading time and per-file mean from the log; extrapolate to maltose; write here.
- **T3 Folded parts.** `mv` the H3 audio VAE out (same filesystem) and back. Pass: H3 checkpoints leave
  `models_available.h3_checkpoints` and `job_kinds.video` follows LTX only, in one delta; both return in one delta.
- **T4 Intake, no wait.** Copy a LoRA with one metadata byte changed (new hash) and claim it within the hash
  window. Pass: immediate `model_not_ready`, `prioritize` logged, Ready within seconds after. `grep -rn
  await_ready src include` empty.
- **T5 Side kinds.** Capture `/api/v1/status` `models_available` and `limits.upscalers` before the build; after:
  identical sets once hashed. A junk `x.safetensors` in the upscaler dir: Unknown, logged once, not listed.
- **T6 Snapshot cost.** Debug line per `ready_inventory()` (entries walked, microseconds). Pass under 1 ms on
  glucose; maltose estimate from its count.
- **T7 Wrong family.** Claim an SDXL checkpoint with a Ready Z-Image LoRA. Pass: `bad_params` with the existing
  "arch=... doesn't match" text at the claim, no job started.
- **T8 Run-time removal.** Claim with a LoRA, `mv` it out before resolve (between claim log and stage start).
  Pass: job event `unknown lora: X`, classified `ModelNotFound` (unchanged class), no wait line.
- **T9 Presence report.** `GET /api/v1/loras/detail?keys=<new hash>&include_unhashed=1` during hashing: `status`
  `pending`/`hashing`; without the flag: absent.
- **T10 Unused code gone.** `grep` for every deleted symbol of 4.11: no matches.
- Final: the canonical testset once, at the milestone (memory `foxburrow-testset`).

---

### 7. Web research: gating work on artifact readiness

- **Kubernetes readiness.** "Readiness probes determine when a container is ready to accept traffic"; on failure
  "the EndpointSlice controller removes the Pod's IP address from the EndpointSlices of all Services". Startup
  probes hold readiness checks off "allowing the application time to finish its initialization".
  https://kubernetes.io/docs/concepts/configuration/liveness-readiness-startup-probes/ .
  Applies: readiness decides routing only; an unready thing is simply not in the endpoint set (not advertised),
  and is never killed or reported failed for it. Differs: Kubernetes gates a whole process at start; here the
  burrow is online at once and each file joins individually (owner ruling), i.e. readiness per artifact.
- **Triton model repository.** Models that cannot load are "UNAVAILABLE" and "will not be available for
  inferencing"; "When reloading a model fails, the already loaded model will be unchanged"; POLL mode "is not
  recommended for use in production environments".
  https://github.com/triton-inference-server/server/blob/main/docs/user_guide/model_management.md . The repository
  index carries per-model `state` and `reason` and a `ready` filter that returns "only models ready for
  inferencing". https://github.com/triton-inference-server/server/blob/main/docs/protocol/extension_model_repository.md .
  Applies: one state per model, routing lists filtered to ready, an unfiltered status view for operators (our
  `include_unhashed`, 4.8). The "failed reload keeps the old" rule does NOT apply to a stale classification: the
  owner ruled the old answer unusable.
- **Open Inference Protocol (KServe v2).** "The 'model ready' health API indicates if a specific model is ready
  for inferencing"; "server ready" means all models are, usable "directly to implement the Kubernetes
  readinessProbe". https://github.com/kserve/open-inference-protocol/blob/main/specification/protocol/inference_rest.md .
  Applies: per-model readiness is the routing primitive; server readiness is a union we deliberately do not
  require (the burrow serves what is ready).
- **TorchServe.** With `initial_workers` 0, "TorchServe will not run inference until there is at least one work
  assigned"; synchronous registration returns only after workers are adjusted.
  https://docs.pytorch.org/serve/management_api.html . Applies: a registered model is not servable until its
  runtime parts exist, the analogue of "ready includes the family's fixed parts".
- **Service discovery, advertise when verified.** Consul checks start critical, which "prevents services from
  registering as `passing` and entering the service pool before their health is verified".
  https://developer.hashicorp.com/consul/docs/services/usage/checks . containerd: "until ingestion is complete,
  its content is not visible through Provider or Manager". https://pkg.go.dev/github.com/containerd/containerd/v2/core/content .
  Applies: new files start unadvertised (Pending) and become visible only on a completed, verified ingest
  (hash + header + classify), exactly E1.

Where these systems and the owner's rules differ, the rules win: several of them load or wait on demand
(TorchServe's synchronous registration, Triton's explicit load), and the owner forbids any wait after
acceptance and any route to a burrow that does not have the file ready.

## DESIGN 3.2-3.4 (bot availability), second pass 12-19: read at bot 9826dfac, rolled in 12-19 00:25

(The design agent's file, whole. Where it differs from the bot part of "DESIGN 3.1-3.4: readiness" above, THIS
one holds.)

## Design 3.2-3.4 (bot side): one availability function, the accepted-job race, test-bot isolation

This design includes searching every bit of code for duplication and correcting it.

Status: DESIGN ONLY, nothing implemented. Written 2026-12-18 against bot HEAD `9826dfac` and engine HEAD
`8188bdd3`. Every file:line below was read at those commits. Bot paths are relative to
`~/dev/bot/src/makefoxsrv/cs/`, engine paths to `~/dev/foxburrow-cpp/`.

Binding rulings (SETTLED, not reopened): `plan-missed-items-2026-12-18.md` "Item 3" (lines 12-126) and
Tier 3.2-3.4 (lines 1078-1090). In short:
- "Available" = hashed and ready on at least one ONLINE burrow, answered by ONE function.
- A thing no burrow has ready is unknown everywhere. The request is refused exactly as an unknown one: same
  text, no job made, nothing charged, no new strings.
- A job is assigned only to a burrow that has ALL its user-chosen parts ready (model, each LoRA, each
  embedding). Everything else is the burrow's to fold into its advertisement.
- The bot never holds a job waiting for a LoRA and never strips a LoRA.

The engine half (one ready path, nothing advertised before it is ready, intake refuses at once, no
`await_ready`) is design 3.1 (`design-3.1-engine-readiness.md`, written in parallel). This file depends on
three engine contracts, C1-C3 in section 4.7. Each is marked where it is used.

A previous combined draft exists in the plan file ("DESIGN 3.1-3.4", lines 3782-4820, bot HEAD
`1a723056`). This file re-reads the code at today's HEAD, keeps what still holds, and changes three of its
choices, each with the reason:
1. No new string (the draft proposed `Generate.EmbeddingMissing`). The brief forbids one.
2. The race fix needs no new wire field. The draft needed a typed `missing` array and a delta sequence
   number. Frame order on one WebSocket is enough (4.5).
3. The trainer's "ready" step and `NotePrivateLora` are covered. The draft did not cover them.

---

### 1. The duplication search

Every place that keeps a burrow's model, LoRA or embedding sets, or reads them, or reads LoRA/model
availability. Each is classified as one of three things:
- **A**: an availability reader. It means "hashed and ready on an online burrow" and goes through the ONE
  function.
- **P**: a presence reader. It means "is the file on that burrow's disk". It is kept, under a name that says
  so.
- **I**: internal. It concerns a part the user does not choose, so it is the burrow's (owner: "who checks
  what"). It is left alone.

#### 1.1 Where the sets live (the state)

| # | State (file:line) | What it holds | Design |
|---|---|---|---|
| S1 | `FoxBurrowWorker.AvailableCheckpoints`, `CheckpointsOf`, `ListsCheckpoint` (`FoxBurrowWorker.cs:47-63`) | listed checkpoints per family | kept as the parse result. `ListsCheckpoint` is deleted: its only caller is S-dup D4 |
| S2 | `FoxBurrowWorker.CheckpointHashes` (`:68`), read live by `FoxModel.IsServedBy` (`FoxModel.cs:194-208`) | name -> sha256 | copied into `BurrowSnapshot` (new field `CheckpointHashes`). The model rule then reads the snapshot like every other rule (today it reads the live worker while LoRAs read the snapshot: two sources for one decision) |
| S3 | `ModelsAvailable` (worker) / `BurrowSnapshot.ModelsByGroup` (`FoxBurrowLedger.cs:137`) | `models_available` groups | kept; snapshot only for decisions |
| S4 | `_loraFiles`, `_lastKnownLoraFiles`, `LoraHashes`, `_loraFileByHash`, `AvailableLoras`, `LastKnownLoras` (`FoxBurrowWorker.cs:426-440`, `:709-727`; `FoxWorker.cs:73-86`) | LoRA files, hashes, translated names | kept. `AvailableLoras`/`LastKnownLoras` stop being read outside FoxBurrowWorker (every reader is converted below) |
| S5 | `_privateLoraHashes`, `HasPrivateLora`, `NotePrivateLora`, `ForgetPrivateLora` (`:451`, `:578-618`) | private LoRA hashes | kept in the set. `HasPrivateLora` is split into A or P per caller (1.3, 1.4). `NotePrivateLora`: see 4.6 (C2) |
| S6 | `_embeddingHashes` / `EmbeddingHashes` (`:457-496`) | embedding sha256s | kept; snapshot only for decisions |
| S7 | `BurrowSnapshot.Loras`, `.Embeddings` (`FoxBurrowWorker.cs:7199-7200`, `FoxBurrowLedger.cs:147-151`) | the copies decisions read | THE source of the one function. Today a page of LoRAs (`AppendLoraPage`, `:4038-4086`) calls `PublishLoraFiles` but not `PublishLedger`, so the snapshot lags the live set until the next status frame (the comment at `FoxCacheMapPolicy.cs:300-303` works around exactly this). Fix: `PublishLoraFiles` and `TakeEmbeddings` publish the ledger themselves, as one step |
| S8 | `FoxPlacement._lastKnown` (`FoxPlacement.cs:301`) | last online snapshot per burrow | kept for sizes (`ImageSizeNeverServed`) and `AwayMayRun` only (4.5) |
| S9 | `FoxModel._workersRunningModel` (`FoxModel.cs:72`; writers `:604-608`, `:733`, `:754-756`; reader `:861`) | a SECOND model->burrow map | DELETED. Its only reader, the ReloadModels prune (`:861`), asks the one function |
| S10 | `FoxLORAs._reportedByBurrows` (`FoxLORAs.cs:2558`) | every hash any burrow ever reported | P (CivitAI re-key safety); kept |

#### 1.2 Duplicated decision code (the same test written more than once)

| # | Duplicate (file:line) | Same test as | Design |
|---|---|---|---|
| D1 | `FoxPlacement.LackOn` / `CanRun` / `LackAmong` (`FoxPlacement.cs:158-229`) via `BurrowSnapshot.HoldsModelFor` / `HasModel` / `HasAllLoras` / `HasAllEmbeddings` (`FoxBurrowLedger.cs:253-294`) | (the original) | KEPT as the core. The three holding tests move from `BurrowSnapshot` into `FoxPlacement.IsReadyOn` (4.1), so there is one home |
| D2 | `FoxPlacement.LorasNeverServed` (`:237-295`): reads worker `AvailableLoras` plus `_lastKnown`, answers "empty" while any burrow is unknown or away | D1, over another source | DELETED; replaced by `FoxPlacement.CheckChosen` (4.1) |
| D3 | `FoxQueue.CheckWorkerAvailability` (`FoxQueue.cs:1328-1405`): kind, caps, `ListsCheckpoint`, `IsServedBy`, `AvailableLoras`, `EmbeddingHashes`, pixel limits, all on WORKER objects | D1 entirely | DELETED |
| D4 | `FoxQueue.UnavailableComponents` (`FoxQueue.cs:1415-1510`): the "best burrow lacks" naming, with `GetWorkersRunningModel` | D1 + `LackAmong` | DELETED; its best-burrow naming moves into `CheckChosen` |
| D5 | `FoxGenerate.EnsureWorkerAvailable` (`FoxGenerate.cs:32-51`), callers `:2061`, `:2835`, `commands/CmdGenerate.cs:282` | wrapper of D3/D4 | DELETED; replaced by `FoxGenerate.RequireAvailable` (4.3) |
| D6 | LoRA rescue (`FoxGenerate.cs:2476-2515`): online `AvailableLoras` OR offline `LastKnownLoras` within `LoraRescueGraceSec` (900 s) | D1 over a third source | DELETED. Online half: an uncatalogued name held by an online burrow is available by the one function anyway. Offline half: contrary to "online burrows only"; see Q1 |
| D7 | `FoxModel.IsAvailable` / `HasOnlineWorker` / `GetWorkersRunningModel` / `GetAvailableModels` (`FoxModel.cs:442-451`, `:501-506`) | D1's model rule over the live worker | re-pointed: `IsAvailable` = `IsEnabled && FoxPlacement.IsAvailable(Item.ModelOf(this))`; `GetWorkersRunningModel` becomes `FoxPlacement.ReadyOn(...)`; `HasOnlineWorker` DELETED (its two callers move to the function) |
| D8 | `FoxBurrowWorker.RunnableLoraNames` (`:1328-1335`, "the single definition of available": union of online, enabled burrows' `AvailableLoras`) | D1's LoRA rule over the live worker | DELETED; replaced by `FoxPlacement.AvailableLoraNames()` over the same snapshots as placement |
| D9 | `FoxLORAs.SubstituteRandomLoras` pool (`FoxLORAs.cs:1997-2008`): `AvailableLoras` of the model's workers | D1 | converted: `IsReadyOn` per burrow that has the model ready |
| D10 | `FoxLORAs.SuggestSimilarLoras` (`:2373-2378`): `AvailableLoras` of ALL workers (disabled ones too) | D8 | converted to `AvailableLoraNames()` |
| D11 | Trainer `BurrowsHolding` (`FoxLoraTraining.Run.cs:3338-3347`) → `LoraBurrows` (`:3424-3426`) and checkpoint `Available` (`:3440`): the trainer's "your LoRA is ready" step | D1 on `HasPrivateLora` | converted: `FoxPlacement.ReadyOn(Item.Lora(sha))` |
| D12 | Trainer `ServedPublicly` (`FoxLoraTraining.Spread.cs:349-350`): `HoldsLora && AvailableLoras.Contains(name)` | D1 | converted: `IsReadyOn(snapshot, Item.Lora(name))` |
| D13 | Trainer restore `Serves` + `HasPrivateLora` (`Spread.cs:917-927`) and `target.AvailableLoras.Contains(name)` (`Spread.cs:1044`) | D1 | converted: `IsReadyOn` |
| D14 | Trainer `CanTrain` (`FoxLoraTraining.cs:705-725`): `ModelsAvailable` + `IsServedBy` for the base model (user-chosen) | D1's model rule | converted: `IsReadyOn(snapshot, Item.ModelOf(baseModel))` after the structural cap test |
| D15 | `FoxCacheMapPolicy.cs:292`, `:313`, `:316` (`HasModel`, `HasAllLoras` on snapshots, for demand attribution) | D1 | converted to `IsReadyOn` (same snapshots; one rule) |
| D16 | Refusal texts for the same fact: an invented model → `Generate.NoWorkers` (`FoxGenerate.cs:2257-2262`, the Tier 8 defect); a model gone by the prompt half → `Generate.ModelUnavailable` (`:2378-2379`, `:2668-2674`, `:2844-2850`); a catalogued LoRA held nowhere → `Generate.NoWorkersForTaskDetail` (via D5) but an uncatalogued unknown → `Generate.LoraMissing` (`:2517-2548`); `/model` for a known model nobody serves → `Models.NoWorkers` (`commands/CmdModels.cs:379-385`) but an unknown → `Models.NoMatch` (`:96-101`) | one fact, five texts | one text per kind of thing (4.4); `Generate.NoWorkers` and `Models.NoWorkers` become unused and are deleted from all five resx files |
| D17 | `FoxBurrowWorker.AddressEmbeddingsByContent` (`:506-530`): an embedding the chosen burrow turns out not to hold is SENT AS A WORD, with a warning | a second, silent outcome of D1 | the silent fallback is DELETED: the offer is withdrawn as `Absent` (4.5) |

#### 1.3 Availability readers converted (every one; "A")

Request acceptance (every command reaches one of these):
- `/generate`, `/img2img`, `/inpaint`, `/edit`, the web generator, the chatbot's `GenerateImage`, a resend:
  all go through `FoxGenerate.Generate` → `Check` (`FoxGenerate.cs:2046-2062`) or the assisted path
  (`:2828-2843`). Entry points found: `FoxGenerate.cs:230`, `:2725`, `FoxCallbacks.cs:415`,
  `commands/CmdInpainting.cs:51`, `:112`, `web/FoxWebGenerate.cs:212`, `:378`,
  `LLM/functions/GenerateImage.cs:76`. `commands/CmdGenerate.cs:282` calls D5 directly.
- Prompt Assist rewrite: `FoxGenerate.cs:405-436` (`CheckVideoLoras`, `CheckPromptHalf` on the rewrite).
- Video: `CheckVideo` → `CheckVideoLoras` (`FoxGenerate.cs:1966-2014`).
- Model check in `CheckRequest` (`FoxGenerate.cs:2244-2263`).
- `/model`: `commands/CmdModels.cs:90` (partial-name matches), `:379` (`SelectIfAvailable`), `:577`
  (worker count shown), `:608` (menu pages).

Lists and search:
- `web/FoxWebLoras.cs:111-114` (list filter), `:305` (`Available`), `:856` (category counts), `:936`
  (detail `Available`).
- `web/FoxWeb.cs:852`, `:882` (`info:loras`).
- `web/FoxWebModels.cs:20`, `:37`, `:83`.
- `web/FoxWebModelTypes.cs:44` (`Supported` = the static `RunsHere` flag, which Tier 8 lists with 3.2).

The chatbot's tools:
- `LLM/functions/SearchLORAs.cs:42`; `LLM/functions/GetModels.cs:29`.
- `GenerateImage` goes through `FoxGenerate.Generate` (above).

Placement: `FoxQueue.Dispatch.cs:829`, `:883`, `:1418`, `:1421`, `:1477` (D1, unchanged callers).

The trainer: D11-D14.

Others: D9, D10, D15; `FoxLORAs.cs:3298-3299` (rename log line, diagnostic, converted for consistency).

#### 1.4 Presence readers kept ("P"; renamed to say so)

| Reader (file:line) | Why it is presence |
|---|---|
| `FoxBurrowWorker.LoraFileStemFor` / `HoldsLora` (`:765-774`) | live file, else last known. Renamed `LoraFileStemOnDisk` / `HasLoraFile` |
| `FoxLORAs.IsHeldAnywhere` (`FoxLORAs.cs:2548-2551`), `AdoptionStillStands` (`:2759-2764`), `RekeyToRealFileAsync` (`:2644`), `AdoptAsMislistedAsync` (`:2877`) | "is there a file to lose" before a re-key |
| `web/FoxWebLoras.cs:501` (`Installed` per server), `:792` (`CopyToServerAsync` "already has"), `:827` (`RemoveFromServerAsync` file stem), `:35-50` (`LoraBurrows`, offline burrows shown marked offline) | install, copy, remove, the manager's view |
| `FoxLoraArchive.cs:263` (`PullFromBurrowAsync`) | fetch the file |
| `FoxLoraTraining.Spread.cs:362` (take back what it has), `:435-438` (send only what it lacks) | sync |
| `FoxLoraTraining.Run.cs:321`, `:1317`, `:1516`, `:2491`, `:3344`; `FoxLoraTraining.Publish.cs:179`, `:300`; `FoxLoraTraining.cs:1914` (`HasPrivateLora` used to find who has the file to continue from, fetch or publish) | file holder. These callers move to a new `HasPrivateLoraFile` (same set, P name) |
| `FoxBurrowWorker.LoraHashFor` (`:975-990`), used by `AddressLorasByContent` (`:6336`) | maps a name to the hash on THAT burrow for the wire copy; runs only after placement chose the burrow |

"Pending" files (on disk, not hashed) are reported by the burrow only for these readers (Item 3, Burrow rule
5). If design 3.1 adds a `pending` list to the inventory, `HasLoraFile` reads ready ∪ pending ∪ last known.
Without it, `HasLoraFile` reads ready ∪ last known, as today. See Q4.

#### 1.5 Internal, left alone ("I")

- `LLM/FoxLLMTextEmbeddings.cs:81` (`AnyCanEmbed`, text embedder).
- `FoxPlacement.cs:174-184` (vision encoder, video text encoder).
- `FoxBurrowWorker.PickVideoModel` (`:6102-6125`, the video checkpoint chosen at claim time). It does fall
  back to the configured or any distilled checkpoint when the row's model is absent. That is out of this
  item's scope and noted in Q6.

#### 1.6 Registration from what a burrow advertises (3.4)

| Path (file:line) | Writes |
|---|---|
| `AppendLoraPage` (`FoxBurrowWorker.cs:4038-4086`) and `OnInventoryDelta` (`:4429`) → `EnrichLorasInBackground` (`:4094-4120`) → `FoxLORAs.RegisterDetectedLoraAsync` (`FoxLORAs.cs:1335-1426`) → `CatalogueNewAsync` (`:3190`) + `ApplyCivitaiMetadataAsync` | a new `lora_info` row (+ names, images) for ANY advertised hash CivitAI knows |
| `RegisterDetectedLoraAsync` → `AdoptAsMislistedAsync` (`:2845-2917`) → `RekeyToRealFileAsync` (`:2628-2690`) | RE-KEYS an existing row's hash to an advertised file |
| `OnInventory` checkpoints (`FoxBurrowWorker.cs:3841-3858`) and delta `FireRegisterCheckpoint` (`:4130-4146`) → `FoxModel.RegisterFromBurrowInventory` | a `model_info` row (created disabled) |

---

### 2. What the burrow tells the bot today

Engine `src/http_server.cpp`:
- **`inventory`** (`ws_push_inventory`, `:1963-2066`):
  - `instance_id`, `capabilities`, `limits{max_output_edge, max_input_edge, upscalers[]}`, `max_concurrent`;
  - `checkpoints[]` (SDXL, Z-Image, Flux2, Anima, MOSS offered, LTX), each `entry_fill_identity`
    (`:4253-4275`): `name`, `sha256`, `short_hash`, `kind`, SDXL `v_pred`/`ztsnr`, MOSS `steps`;
  - `loras_total`, then `loras[]` paged at 4000 (`name`, `sha256`, `short_hash`, `kind`, `arch` only when
    the current classifier found it), `loras_more`.
- **`inventory_loras`**: the further pages (`:2058-2072`).
- **`inventory_done`** (`:2074-2085`): `loras_total`, `private_loras[]` (sha256, Ready only:
  `model_registry.cpp:3046-3057`), `embeddings[]` (sha256, from EmbeddingStore).
- **`inventory_delta`** (`:1840-1866`, and `:1674-1684` for embeddings alone): `added[]` (entry identity),
  `removed[]` (names), `renamed[]` (`old_name`, `new_name`, `sha256`), `private_loras` (always the whole
  set), `embeddings` (the whole set, only when changed). There is NO sequence number on any inventory frame.
- **welcome / status**: `job_kinds`, `models_available` groups (`:3755-3771`, `:6388-6402`), slots and
  readiness.
- **Intake**: `validate_models_ready` (`:4901-4946`) refuses a checkpoint or LoRA not Ready, by name or
  `sha256=`, and a model whose file is not `model_sha256`. `resolve_prompt_embeddings` (`:4949-5020`)
  refuses an `<emb:HEX>` the store lacks. The claim answer is `claim_error` with code `model_not_ready`
  (`:2423`, `:2856`, training `:3024`/`:3027`, REST `:7141`). The same code covers "unknown" and "not
  finished hashing".
- **Run time**: `classify_error` (`include/foxburrow/events.hpp:263-273`) folds "unknown checkpoint",
  "unknown lora", "lora failed", "not found", "no VAE" and "no text encoder" into `model_not_found`. The
  dispatcher's "SDXL lora is not ready or compatible" (`src/dispatcher.cpp:1158`, after a 2-minute
  `await_ready`) matches none of these and falls to `Retryable` (`events.hpp:349`).

Bot parsing: `OnInventory` (`FoxBurrowWorker.cs:3740-3880`), `AppendLoraPage` (`:4038`), `OnInventoryDone`
(`:4197-4232`), `OnInventoryDelta` (`:4238-4436`), `TakePrivateLoras` (`:631-660`), `TakeEmbeddings`
(`:468-496`).

**Can the bot see per-burrow embeddings? Yes.**
- Each burrow's `embeddings` sha256 list is kept per burrow (`_embeddingHashes`, `:457`) and copied into
  `BurrowSnapshot.Embeddings`.
- Placement already requires them (`FoxPlacement.cs:191`, `HasAllEmbeddings`).
- The wire copy uses them only when the burrow advertises the `embeddings_sha256` feature (`:514`).
- Embeddings are known to the bot by catalogue (`FoxEmbeddings`, the DB tables `embeddings` and
  `embedding_aliases`) and to the burrow by hash. A prompt word names an embedding through the catalogue
  (`FoxEmbeddings.RequiredHashes`, `FoxEmbeddings.cs:541-588`).

Check 1 of Item 3 (plan line 75) found that today a `classification_stale` entry stays Ready and is
advertised (`model_registry.cpp:2022`, `:2390-2400`). Under 3.1 it leaves the advertisement. The bot needs
no change for that: it sees fewer items.

---

### 3. Today's behaviour

#### 3.3 An accepted job refused by a burrow for an unknown LoRA or model

**A. At claim time (intake says `model_not_ready`).**
1. `OnClaimResult` maps `model_not_ready` to `ClaimOutcomeKind.AffinityStale` (`FoxBurrowWorker.cs:6545`),
   the same kind as `wont_fit` and `host_full` (`ClaimOutcome.cs:8-9`).
2. The dispatch pass puts a cooldown on that (job, burrow) pair: `DispatchAffinityBackoffSec`, 3 s, or the
   burrow's `retry_after_ms` (`FoxQueue.Dispatch.cs:1652-1666`). It tries the other candidates in the same
   pass.
3. When every candidate declines, the job gets `RetryDate = now + 3 s` (`:1810-1823`). No retry is counted
   and nothing is terminal.
4. While the burrow keeps advertising the item, the job is offered and refused every ~3 s with no end. No
   refund is needed (it never ran), but it never ends and the user waits.
5. When the item leaves every online burrow's advertisement, the job has no candidates. It goes to the
   structural path (`:1412-1550`):
   - the timer `StructuralFailSecFor` (`:195-199`): one hour (owner 2026-10-09), 120 s for EMBED;
   - then `GiveUpUnplaceableAsync` (`:163-169`) → `SetError(..., ModelNotFound)` → FATAL → CANCELLED and
     refunded (`FoxQueue.cs:3969-3987`, refund `:4354-4371`);
   - the text is the Lack text "No available worker has the required LoRA(s): ..." (`:1522-1526`) or
     "... the model '...' loaded." (`:1512-1516`), not the unknown text.

So it does try burrows that have it, and it refunds in the end. But it waits up to an hour for a LoRA,
which breaks "never hold a job waiting for a LoRA". It loops for as long as a burrow advertises what it
refuses. And it ends with a different text.

**B. At run time, "unknown lora: X" / "unknown checkpoint: X"** (the resolve after intake: file removed or
replaced between intake and resolve).
- `classify_error` gives `model_not_found`. `OnJobResult` passes it on (`FoxBurrowWorker.cs:5677-5708`).
- `SetError` makes it FATAL (`FoxQueue.cs:3969-3987`): cancelled and refunded at once.
- **No other burrow is tried, even one that has the file ready. This is the defect the plan asked about.**

**C. At run time, "SDXL lora is not ready or compatible"** (after the dispatcher's 2-minute wait).
- `Retryable`, so the job is retried with `NoteFailedOnBurrow` steering away (`FoxQueue.cs:3988-4008`).
  That is a preference, so another holder is tried when one exists.
- After `MaxRetries` (default 4) it ends with `Queue.ErrorMaxRetries`, FATAL and refunded
  (`FoxQueue.cs:4166-4180`).
- It waited 2 minutes on the burrow per attempt. 3.1 removes this case entirely (no wait; the wrong-family
  case gets its own refusal).

**D. Embeddings.** A job placed on a burrow that has since dropped an embedding is sent with the embedding
as a WORD (`FoxBurrowWorker.cs:525-529`). The job runs with a different prompt: a silent change of the
result.

#### 3.4 A LoRA the test bot installs on a shared burrow is registered by the prod bot

1. Both bots connect to the same burrows. The test DB's `lora_servers` rows install into glucose's and
   maltose's live LoRA directories. This was read from the DBs on 12-18 and recorded in the plan,
   lines 3976-3993; not re-read here (no DB access for this agent).
2. The install (`FoxLoraServer.UploadFileAsync`, SFTP, as `<arch folder>/<sha256>.safetensors`,
   `web/FoxWebLoras.cs:799`) lands in a directory the burrow serves to every session.
3. The burrow hashes the file and pushes `inventory_delta` `added` to EVERY session: `broadcast({"status"},
   f)`, `http_server.cpp:1866`.
4. The prod bot's `OnInventoryDelta` → `EnrichLorasInBackground` (`FoxBurrowWorker.cs:4429`, `:4094-4120`)
   → `RegisterDetectedLoraAsync` (`FoxLORAs.cs:1335`):
   - the hash has no prod row, so it asks CivitAI by hash (`:1362`);
   - CivitAI knows it, so `CatalogueNewAsync` writes a prod `lora_info` row, names and gallery
     (`:1405-1425`). That is how prod LoRA 40352 appeared (plan, line 3991);
   - had CivitAI not known it, `AdoptAsMislistedAsync` (`:1367`) could have RE-KEYED an existing prod row
     to the test file (`:2915`).
5. The same holds for checkpoints: `RegisterFromBurrowInventory` writes a disabled prod `model_info` row
   (`FoxBurrowWorker.cs:3848`, `:4137`).
6. And for the test bot's trained LoRAs: a training save or a `PUT /api/v1/loras/private/<sha>`
   (`FoxLoraTraining.Run.cs:1625-1642`) goes into the shared `private/` directory, which the prod bot then
   routes by hash (`private_loras`).

---

### 4. The design

#### 4.1 The one function (`FoxPlacement.cs`)

FoxPlacement already calls itself "the one answer" (`FoxPlacement.cs:12-17`). It becomes that for
availability too. It reads ONE source, the ledger snapshots of ONLINE burrows
(`FoxBurrowLedger.OnlineSnapshot()`), which are what the dispatch pass places by:

```csharp
public enum ItemKind { Model, Lora, Embedding }

/// <summary>A part of a job its user chose. Model: a model's name (and, through the catalogue, its file
/// hash). Lora: the name a job uses for it (a catalogue name, an uncatalogued file's name, or a private
/// LoRA's hash or short hash: the names BurrowSnapshot.Loras holds). Embedding: its sha256.</summary>
public readonly record struct Item(ItemKind Kind, string Key, ModelGroup? Group = null)
{
    public static Item ModelOf(FoxModel model) => new(ItemKind.Model, model.Name);
    public static Item VideoModel(string name, FoxModel.ModelType engine)
        => new(ItemKind.Model, name, ModelGroup.CheckpointsOf(engine));
    public static Item Lora(string name) => new(ItemKind.Lora, name);
    public static Item Embedding(string sha256) => new(ItemKind.Embedding, sha256);
}

/// <summary>THE availability test, for one burrow: it is online and its advertisement lists the item.
/// A burrow advertises only what is hashed and ready (design 3.1, C1), so listed means ready.
/// Every reader of "can this burrow use X" asks this, and nothing else.</summary>
public static bool IsReadyOn(BurrowSnapshot burrow, Item item);

/// <summary>Hashed and ready on at least one online burrow.</summary>
public static bool IsAvailable(Item item);

/// <summary>The online burrows that have it ready (trainer page, worker counts).</summary>
public static IReadOnlyList<BurrowSnapshot> ReadyOn(Item item);

/// <summary>Every LoRA name some online burrow has ready: one set per call, for lists and search.</summary>
public static IReadOnlySet<string> AvailableLoraNames();

/// <summary>What the user chose that keeps a job from every online burrow; null when one online burrow
/// that runs this kind of job has ALL of it ready.</summary>
public static Unavailable? CheckChosen(Needs needs);

public sealed record Unavailable(
    Lack Lack,                                // Worker, Model, Loras, Embeddings (Size is RequireServedSize's)
    IReadOnlyList<string> LorasNowhere,       // ready on no online burrow at all: unknown
    IReadOnlyList<string> EmbeddingsNowhere,  // catalogued, ready on no online burrow (names)
    IReadOnlyList<string> NotTogether);       // each ready somewhere, never all on one: what the best lacks
```

**Rules inside `IsReadyOn`** (moved, not rewritten):
- Model, picture or edit: the catalogue row's file is the burrow's file under the name. This is
  `FoxModel.IsServedBy`'s rule (`FoxModel.cs:194-208`: a row without a hash runs by name), now applied to
  the snapshot's new `CheckpointHashes`.
- Model with `Group` set (video checkpoint, text embedder): `ModelsByGroup[group]` contains it (today's
  `HasModel`).
- Lora: `burrow.Loras.Contains(key)` (catalogue names, uncatalogued file names, private hashes and short
  hashes: `TranslateLoraFiles`, `FoxBurrowWorker.cs:666-699`).
- Embedding: `burrow.Embeddings.Contains(sha)`, when the burrow has `embeddings_sha256`.
- An item removed by `NoteAbsent` (4.5) is not ready on that burrow.

`BurrowSnapshot.HoldsModelFor`, `HasModel`, `HasAllLoras` and `HasAllEmbeddings` (`FoxBurrowLedger.cs:
253-294`) are DELETED. `LackOn` (`FoxPlacement.cs:158-202`) asks `IsReadyOn` for the model, each LoRA and
each embedding. The order of `Lack` is unchanged.

**`CheckChosen`.**
- Over online snapshots, with the job kind and lane tests of `LackOn` first, it finds:
  - Worker, when none runs the kind;
  - Model, when none has the model ready;
  - otherwise the LoRAs and embeddings no online burrow has ready (`LorasNowhere`, `EmbeddingsNowhere`).
- When everything exists somewhere but no one burrow has it all, it names what the burrow holding the most
  lacks (`NotTogether`). This is the naming rule of `UnavailableComponents` (`FoxQueue.cs:1454-1476`, owner
  incident 2026-09-01), moved here.
- It never looks at capacity, as today.

**Cost.**
- One pass over the online snapshots (5 burrows) per request.
- `AvailableLoraNames()` builds a union of the snapshots' `Loras` sets. That is the same work as
  `RunnableLoraNames` today (maltose ~37,000 names), done once per web list call, as today.

#### 4.2 Every call site converted

| Site | Becomes |
|---|---|
| `FoxGenerate.Check` `:2061`, assisted `:2835`, `CmdGenerate.cs:282` (D5) | `RequireAvailable(user, FoxPlacement.Of(imgType, settings, enhanced))` |
| `FoxGenerate.CheckRequest` `:2244-2263` | model null → `Generate.ModelUnavailable` (no other check reads a null model); disabled → `Generate.ModelDisabled` (kept: an admin's switch); then `RequireAvailable(user, needs with { Loras = ∅, Embeddings = ∅ })`, so an unavailable model is refused before Prompt Assist or any charge, as today's `:2257` is |
| `FoxGenerate.CheckPromptHalf` `:2476-2548` | the rescue is deleted. The `missingLoras` out-parameter of `NormalizeLoraTags` is used only by `RestoreForPromptAsync` (trained LoRAs sent back from the bot's copy, `:2473`); the refusal is `RequireAvailable` at the end of `Check` (`:2061`), which covers catalogued and uncatalogued names alike |
| `FoxGenerate.CheckVideoLoras` `:1977-2014` | `RequireAvailable` on the video's needs (model as `Item.VideoModel`). The bot's own turbo LoRA keeps `NoWorkersForTask(Detail)` (it is not the user's) |
| `FoxGenerate.cs:2668-2674`, `:2844-2850` | unchanged (catalogue-null check, already `ModelUnavailable`) |
| `CmdModels.cs:90`, `:608` | `FoxModel.GetAvailableModels()` (re-pointed, D7) |
| `CmdModels.cs:75-81`, `:379-385` | a typed or pressed model that is enabled but not available is treated as unknown: `Models.NoMatch` with its name (the existing unknown text for `/model`). Disabled keeps `Generate.ModelDisabled`. `Models.NoWorkers` becomes unused and is deleted |
| `CmdModels.cs:577`, `web/FoxWebModels.cs:37`, `:83` | `FoxPlacement.ReadyOn(Item.ModelOf(m)).Count` |
| `web/FoxWebModels.cs:20`, `LLM/functions/GetModels.cs:29` | `GetAvailableModels()` |
| `web/FoxWebModelTypes.cs:44` | `Supported = RunsHere && GetAvailableModels().Any(m => m.Type == row.Type)` (some online burrow has a model of that architecture ready; `FoxModel.Type` is `ModelTypeRow.Type`, `FoxModel.cs:86`) |
| `web/FoxWebLoras.cs:27`, `:111`, `:856`, `:936`; `web/FoxWeb.cs:852`, `:882`; `LLM/functions/SearchLORAs.cs:42` | `FoxPlacement.AvailableLoraNames()` |
| `FoxLORAs.cs:1997-2008` (D9) | `ReadyOn(Item.ModelOf(model))`, then each burrow's ready LoRAs through `IsReadyOn` |
| `FoxLORAs.cs:2373-2378` (D10) | `AvailableLoraNames()` |
| `FoxLORAs.cs:3298-3299` | `ReadyOn(Item.Lora(newStem))` |
| `FoxLoraTraining.Run.cs:3338-3347`, `:3424-3426`, `:3440` (D11) | `ReadyOn(Item.Lora(sha256))` names; checkpoint `Available = IsAvailable(Item.Lora(sha))` |
| `FoxLoraTraining.Spread.cs:350`, `:917-927`, `:1044` (D12, D13) | `IsReadyOn` |
| `FoxLoraTraining.cs:705-725` (D14) | `IsReadyOn(snapshot, Item.ModelOf(baseModel))` (Anima's base models are in its components group, `:770`: `Item` with that group) |
| `FoxCacheMapPolicy.cs:292`, `:313`, `:316` (D15) | `IsReadyOn` |
| `FoxModel.cs:861` (ReloadModels prune, S9) | `ReadyOn(Item.ModelOf(m)).Count == 0` |
| `FoxQueue.Dispatch.cs:829` (`samplerGated`) | `IsReadyOn(b, model item)` |
| `FoxPlacement.LorasNeverServed` (D2), `FoxQueue.CheckWorkerAvailability`/`UnavailableComponents` (D3, D4), `FoxGenerate.EnsureWorkerAvailable` (D5), `FoxBurrowWorker.RunnableLoraNames` (D8), `FoxBurrowWorker.ListsCheckpoint` (S1), `FoxModel.HasOnlineWorker` and `_workersRunningModel` (S9), `LoraRescueGraceSec` reads | DELETED (rule: remove unused functions). The setting row `LoraRescueGraceSec` is left for the main session to delete as data |

#### 4.3 The refusal path (`FoxGenerate.RequireAvailable`)

```csharp
/// <summary>Refuses a request whose chosen model, LoRAs or embeddings no online burrow has ready, with the
/// text an unknown one gets. Asked before the job is made or charged.</summary>
internal static void RequireAvailable(FoxUser user, FoxPlacement.Needs needs, string? botLora = null)
```

It throws `FoxUserException`. Order and texts, every key existing in all five resx files
(`lang/Strings.resx`, `.de-DE`, `.es-ES`, `.fr-FR`, `.ru-RU`, each checked):

| `Unavailable` | Key | English text today |
|---|---|---|
| Lack.Worker | `Generate.NoWorkersForTask` | "❌ No workers are available to process this task." (unchanged: no burrow does this kind of job at all) |
| Lack.Model | `Generate.ModelUnavailable` | "❌ The selected model is not available right now. Please try a different /model." |
| `LorasNowhere` non-empty | `Generate.LoraMissing` + `Generate.LoraDidYouMean` | "❌ The following LORAs are not available: {MissingNames}.{Suggestions}" / "Did you mean:" (suggestions from `AvailableLoraNames()` only) |
| `EmbeddingsNowhere` non-empty | `Generate.NoWorkersForTaskDetail` | "❌ These models are currently unavailable: ..." (today's text for a missing embedding, via D4; see Q3) |
| `NotTogether` non-empty | `Generate.LorasNotColocated` | "❌ No single worker has all the required LoRAs together. ..." (unchanged) |

- **Why `Generate.ModelUnavailable` for the model.** It is already the bot's text for "a model the bot does
  not know" (`FoxGenerate.cs:2376-2379`, `:2668-2674`). It reads right for an invented model (Tier 8's
  chatbot case, plan line 1313) and for a model no burrow has ready. `Generate.NoWorkers`
  ("no workers available ...") is the text Tier 8 found wrong. It becomes unused and is DELETED from all five
  resx files. No string is added anywhere.
- **No job, no charge.** `Check` and the assisted branch run before `FoxQueue.Add` and before any token
  charge, as today (`FoxGenerate.cs:2828-2843`; the comment there: "anything is made or charged"). A
  refusal ends the request before both.
- **Never strips a LoRA.** The function only reads. The prompt, its LoRA tags and the stored settings are
  not edited.

#### 4.4 Assignment filter

Assignment already uses `FoxPlacement.CanRun` (`FoxQueue.Dispatch.cs:883`, `:1418`). With `IsReadyOn`
inside `LackOn`, a burrow is a candidate only when it has the model, every LoRA and every embedding ready
(the owner's "never queue work to a burrow that doesn't have ALL components ready").

`CanRun` also excludes a (job, burrow) pair under `Absent` (4.5), next to the existing `NeverFits` filter
(`:1418-1419`).

#### 4.5 The race fix (3.3)

**Principle** (Omega-style optimistic concurrency; research recorded in the plan, lines 4130-4155). The
bot places by its copy of the advertisements, and the burrow's intake validates. On a conflict, the bot
refreshes its copy for that burrow and places again AT ONCE, never after a timed wait.

**New claim outcome `ClaimOutcomeKind.Absent`** (`ClaimOutcome.cs`; `OnClaimResult`
`FoxBurrowWorker.cs:6545`): `"model_not_ready" => ClaimOutcomeKind.Absent`. The XML doc of the enum names
it. This is not a callback shape and not a DB shape. It is an internal enum.

**Why no new wire field.** Inventory frames, deltas and claim replies of one burrow arrive in order on one
WebSocket and are handled in order by its receive loop. So "after the refusal" is simply "a later frame on
the same connection".
- `FoxBurrowWorker` keeps `InventoryGeneration` (a `long`, incremented by every inventory, page, done,
  delta and reconnect: in `PublishLoraFiles`, `TakeEmbeddings`, the checkpoint updates and
  `OnOfflineCleanup`).
- It is copied into `BurrowSnapshot.InventoryGeneration`.

**On `Absent` (claim time, `FoxQueue.Dispatch.cs` beside `:1652`):**
1. `NoteAbsent(job.ID, b.WorkerId, generation)`. The pair is excluded while that burrow's snapshot still
   has the same `InventoryGeneration`. A real change on that burrow (the file arrives, is replaced or
   leaves) ends the exclusion, so the job is offered there again at most once per real change: bounded,
   never a 3 s loop.
2. The same pass offers the job to the next candidate (the loop already continues). No cooldown and no
   `RetryDate`.
3. When no candidate is left, the terminal rule below runs in the same pass.

**At run time (`SetError`, `FoxQueue.cs:3969`).** `ModelNotFound` stops being FATAL at once. It is handled
like `WontFitForever` (`:3916-3923`):
- `NoteAbsent(this.ID, worker, generation)`;
- `errorType = OOM` (the uncounted re-queue path);
- `RetryDate = FoxClock.Now`;
- the burrow's text is kept as the job's `LastAbsentReason`.

The dispatch pass then places it on another burrow that has everything ready, or ends it by the terminal
rule. `ParamInvalid` stays FATAL as today.

**Embeddings (D17).** In `AddressEmbeddingsByContent`, `notHeld` non-empty means the offer is not sent. The
offer builder returns `ClaimOutcomeKind.Absent`, with the same `NoteAbsent`. "Sent as words" is deleted.

**Terminal rule** (one place: the zero-candidate branch, `FoxQueue.Dispatch.cs:1412-1550`). When no online
burrow can run the job because of its chosen parts (lack Model, Loras or Embeddings, or every capable
burrow is `Absent` for it):
- If `FoxPlacement.CheckChosen(needs)` says the model or a LoRA is ready nowhere online, end it AT ONCE:
  `GiveUpUnplaceableAsync(job, text, ErrorClass.ModelNotFound)` → FATAL → cancelled and refunded
  (`FoxQueue.cs:4354-4371`).
  - The text is the unknown text in the job user's language: `Generate.LoraMissing` (names, no suggestions)
    or `Generate.ModelUnavailable`, inside the existing `Queue.ErrorFatal` frame.
  - When every capable burrow was `Absent` but all still advertise the items, the text is the last
    burrow's `LastAbsentReason`.
- The one exception is waiting for a BURROW, not a LoRA. When `AwayMayRun(needs, ...)` says a burrow that is
  away (restarting) last had ALL of it ready, the existing structural timer runs (the owner's hour,
  2026-10-09). See Q2.

**Every failure mode and its handling:**

| # | Case | Handling |
|---|---|---|
| 1 | Advertised ready, intake refuses (file replaced, burrow restarted on a new build) | `Absent`: next holder in the same pass, else ended at once and refunded with the unknown text |
| 2 | Every holder refuses | each becomes Absent; when none is left, terminal. Bounded by the number of burrows |
| 3 | A burrow flaps (re-advertises, refuses again) | one offer per real inventory change on it; no timed loop |
| 4 | File deleted after intake, before resolve | run-time `ModelNotFound` → re-queued uncounted → another holder, or terminal |
| 5 | Model replaced under the same name (new sha) | intake refuses (sha check); the delta carries the new sha, which `IsReadyOn` compares against the catalogue hash, so the burrow stays excluded for that model until the catalogue agrees |
| 6 | A deterministic `ModelNotFound` with another cause ("not found" in some message) | hops at most once per burrow, then terminal with the burrow's own text: bounded |
| 7 | Old burrow (before 3.1) during rollout | `model_not_ready` also means "still hashing" there. `Absent` still ends the pair's exclusion at that burrow's next delta, which is exactly when the hash completes (the delta announces it). It needs no version switch |
| 8 | Burrow goes offline mid-claim | existing offline path; its snapshot leaves `OnlineSnapshot` |
| 9 | Training run's own job (`QueueSource.TRAINING`) | held as today (`:1465-1469`), never ended by this rule |

Memory needed:
- `_absent`: `ConcurrentDictionary<(ulong Job, int Burrow), long Generation>`. It is pruned with
  `ForgetUnplaceable` and the job's terminal, as `_neverFits` is.
- It is not kept across a restart. After a restart the next refusal records it again; nothing is lost but
  one round trip (rule `never-memory-only-storage` concerns state that must survive; this does not).

#### 4.6 The trainer's "ready" step and `NotePrivateLora` (contract C2)

`NotePrivateLora` (`FoxBurrowWorker.cs:588-600`) makes a private LoRA routable on the bot's word.
- It is called after `PUT /loras/private/<sha>` returns (`FoxLoraTraining.Run.cs:1642`), after a training
  save (`FoxLoraTraining.cs:1719`, `:1739`) and after a final result (`Run.cs:2097`).
- Today's engine answers the PUT once the file is LINKED into place (`http_server.cpp:5268-5284`, status
  `stored`). The registry hashes it later (Pending), so the bot calls it routable before the burrow has it
  ready. That is a bot-side "available" the rule forbids.

Design:
- **With C2** (the engine registers a file it wrote itself, whose sha256 it has just verified, as Ready
  before it answers): `NotePrivateLora` is the burrow's own word and stays, renamed `NoteBurrowSaidReady`.
- **Without C2**: `NotePrivateLora` is DELETED. Availability comes only from the inventory delta, and
  `RestoreOnceAsync` (`Spread.cs:1044`) reads `IsReadyOn` after the delta.
- `ForgetPrivateLora` narrows availability, never widens it, so it stays either way.

The trainer page shows `LoraBurrows` and `Available` from `ReadyOn` (D11).

#### 4.7 Engine contracts this design needs (for design 3.1)

- **C1.** Every advertised checkpoint, LoRA, private LoRA and embedding is hashed and ready (Item 3, Burrow
  rule 4). A removal is announced by a delta.
- **C2.** A file the burrow wrote and verified itself (a PUT of a private LoRA, a training save) is Ready
  when the burrow says it is saved. Otherwise 4.6's "without C2" applies.
- **C3** (3.4). A per-session namespace, chosen by a request header at the WebSocket upgrade and on every
  REST call:
  - a session of namespace N sees default + N; a session without the header sees default only;
  - intake treats a foreign item as unknown (`model_not_ready`);
  - a PUT, a training save and a delete from N act under N's directory;
  - the prior draft's E6 (plan lines 4450-4478: `<dir>/ns/<name>/`, header `X-Foxburrow-Namespace`) is one
    concrete form. The bot needs only the header and the visibility rule.

#### 4.8 The 3.4 fix (bot)

**Cause:** section 3.4. The prod bot registers whatever any session caused to appear. The fix is that the
prod bot never SEES the test bot's files. A hash-named file says nothing about who installed it, so a
bot-side filter cannot tell them apart (the draft's alternative 4, plan line 4231, rejected for that
reason).

1. **Setting `BurrowNamespace`** (DB `settings` row, read through `FoxSettings.Get<string>` at each use;
   never an environment variable).
   - Test DB: `test`. Prod DB: no row, meaning default.
   - Live reload: each burrow session remembers the namespace it connected with. The status-frame handler
     compares it with the setting, and on a difference closes the socket so the existing reconnect path
     reconnects with the new header.
2. **The header on every burrow request.**
   - WebSocket: `ClientWebSocket.Options.SetRequestHeader` before connect (`FoxBurrowWorker.cs:2358`).
   - REST: ONE burrow HTTP client, `FoxBurrowHttp` (new). It replaces the seven `HttpClient`s that talk
     to burrows (a duplication found by this search):
     - `BurrowResultClient.cs:17`;
     - `FoxLoraTraining.cs:76`;
     - `FoxBurrowWorker.cs:782`, `:833`, `:1112`;
     - `FoxLoraArchive.cs:268` (a client per call);
     - `web/FoxWebLoraTrainingModule.cs:166`.
   - `LLM/BurrowLlm.cs:548` keeps its own handler settings but takes its client from
     `FoxBurrowHttp.ClientFor(handlerSettings)`, so the header is stamped in one place.
   - Each caller keeps its timeout, passed per call (linked `CancellationTokenSource`).
3. **Install target (data, test DB, by the main session):** the test `lora_servers` rows' `lora_path`
   point into the burrows' test namespace directory (`.../loras/ns/test` under C3's E6 form). The SFTP
   install itself is unchanged.
4. **Nothing changes in the prod bot's code for isolation.** It sends no header and sees default only, so
   `RegisterDetectedLoraAsync`, `AdoptAsMislistedAsync` and `RegisterFromBurrowInventory` never see a test
   file. Isolation starts when the burrow with C3 is rolled out.
5. **Already leaked files:** an operations step, from a list shown to the owner first (Q5).

#### 4.9 Bot rules checked

- Warnings are errors, nullability explicit, no `!`: every signature above is nullable where it can be
  absent (`ModelGroup?`, `Unavailable?`).
- Callback shapes: none changes. The `/model` buttons and their data are as today; only the text of a
  refused press changes.
- Settings reload live: `BurrowNamespace` (4.8). `LoraRescueGraceSec` is no longer read.
- The bot never strips a LoRA: 4.3, 4.5 (filters burrows, refuses requests, never edits a prompt).
- The bot never detects schema state: no schema read or change.
- No user-facing limits: none added.
- Queue table only through FoxQueue: re-queue and terminal go through `SetError` /
  `GiveUpUnplaceableAsync`.
- One DB write path: no new writes.
- UTC via FoxClock: `RetryDate = FoxClock.Now`. The exclusion uses generations, not time.
- Plural strings / five languages: no string added. Two are deleted (`Generate.NoWorkers`,
  `Models.NoWorkers`) from all five files together.

---

### 5. Open questions (each with what was checked)

- **Q1. The offline half of the LoRA rescue.** It was added on 2026-08-31 so that maltose's ~30 s restarts
  did not refuse library LoRAs.
  - Checked: commit comment at `FoxGenerate.cs:2486-2500`; the setting `LoraRescueGraceSec` (900 s);
    `same-models-all-burrows` (memory).
  - The 12-18 ruling says online only, so the design deletes it. Requests naming LoRAs held only by a
    restarting library burrow are then refused for those seconds. Owner to confirm (already plan question
    9).
- **Q2. An accepted job whose only holders are away.**
  - Checked: `AwayMayRun` (`FoxPlacement.cs:375-393`) and the owner's hour (`FoxQueue.Dispatch.cs:
    183-188`).
  - The design keeps the hour only when an away burrow last had ALL of it ready (waiting for a burrow).
    Every other case ends at once. Is waiting for a restarting burrow allowed under "never hold a job
    waiting for a LoRA"? (Plan question 10.)
- **Q3. A catalogued embedding no online burrow has ready.**
  - Checked: `FoxEmbeddings` (`:1-40`: "a word that names nothing usable on that checkpoint is ordinary
    prompt text, as in A1111"); today's request refusal through D4 (`FoxQueue.cs:1480-1505`); the engine
    (`http_server.cpp:4945-4950`: a name nothing knows is text).
  - "Exactly as unknown" would make it a plain word. That changes the user's result silently, against
    `never-fall-back-silently`, and it would differ between request time and dispatch time, because
    `RequiredHashes` is catalogue-based.
  - The design keeps today's refusal text `Generate.NoWorkersForTaskDetail` naming it (an existing string).
    The alternatives: a word, or a new string (forbidden by the brief). Owner to choose. (Plan question 11
    asked about a new string; with no new strings this is the remaining choice.)
- **Q4. "On disk, not hashed" for the presence readers.**
  - Checked: the engine's inventory has no pending list today (`http_server.cpp:1963-2085`).
  - Without one, `HasLoraFile` sees a file the burrow is still hashing as absent. The copy-to-server check
    (`web/FoxWebLoras.cs:792`) would then re-upload a file that is already there; the burrow's
    publish-without-clobber (`http_server.cpp:5272`, EEXIST) makes that harmless but wasteful.
  - Does design 3.1 add `pending` (Item 3, Burrow rule 5)? If yes, it is read only in 1.4's readers.
- **Q5. Files the test bot already installed in shared directories, and the prod rows they made.**
  - Checked: plan lines 3976-3993 and 4625-4631. The DBs were not read by this agent.
  - Move them into the test namespace from a list shown to the owner first; the prod rows are the owner's
    to keep or remove. (Plan question 12.)
- **Q6. Video checkpoints as "user-chosen".**
  - Checked: `FoxVideoEngine.ModelNameFor` (`FoxVideoEngine.cs:61-64`; the bot's own settings
    `VideoModel*`); `PickVideoModel` (`FoxBurrowWorker.cs:6102-6125`, which falls back to another checkpoint
    when the row's is absent).
  - The user chooses the engine, not a file. The design refuses a video whose checkpoint no online burrow
    has ready with `Generate.NoWorkersForTask`, the existing video refusal (`FoxGenerate.cs:2010`), and
    leaves `PickVideoModel`'s fallback for a separate item, since it is silent and out of 3.2's scope.
- **Q7. Embeddings not together with LoRAs.** `Generate.LorasNotColocated` says "LoRAs". A job whose
  embeddings and LoRAs are each ready somewhere but never together gets that text with the embedding names
  in its list. Acceptable, or say the list without that text (`NoWorkersForTaskDetail`)?
- **Q8. C2.** Whether the engine registers its own verified writes as Ready synchronously decides whether
  `NotePrivateLora` stays (4.6). For design 3.1 to answer.

---

### 6. Test plan (quick, targeted; the TEST bot only, never the prod bot)

The burrows are shared with prod. Every file manipulation happens only under the test namespace directory
once C3 is in, so prod never sees it. Before C3, only checks that need no file changes are run (T1-T5).
Queue-row and token checks are read by the main session from the test DB.

| # | Check | Pass |
|---|---|---|
| T1 | Test bot: `/generate <lora:no_such_lora_zz:1> fox` | `Generate.LoraMissing` naming it; no queue row; token balance unchanged |
| T2 | A test-catalogue LoRA whose file is on no burrow (pick one from the test web page with Available = false) | `Generate.LoraMissing` (was `NoWorkersForTaskDetail`) |
| T3 | Chatbot on the test bot asked to use model `indigoFurryMixXL_noobaiEPS11` (Tier 8's invented name) | `Generate.ModelUnavailable`; no row |
| T4 | `/model <exact name of an enabled model no burrow lists>` | `Models.NoMatch` with the name |
| T5 | Admin dump (one log line) of `AvailableLoraNames().Count`, the web list's count with OnlyAvailable, SearchLORAs' pool size, `GetAvailableModels().Count` | all agree |
| T6 | Claim race (after C3): copy a LoRA into glucose's test namespace, wait until the test bot lists it, `mv` it out while a test job naming it is queued behind a busy lane | log shows `Absent` from glucose, no 3 s cooldown lines; job ended at once, refunded, `Generate.LoraMissing` text |
| T7 | Run-time missing (after C3): as T6, but `mv` the file right after `claim_ok` and before the resolve stage | failure `model_not_found` → re-queued uncounted (log) → terminal at once with the unknown text and a refund (single holder). A two-holder variant needs a second burrow's test namespace and so the owner's permission for that burrow |
| T8 | Embedding drop (after C3): an embedding only in glucose's test namespace, removed after placement | no "sent as words" log line; the offer is withdrawn as `Absent` |
| T9 | 3.4: test-bot install of a CivitAI LoRA | file lands under `ns/test/`; the test bot lists it; `curl` GET `/api/v1/loras` on glucose without the header does not list it; the main session's read-only prod query by hash finds no row |
| T10 | Live setting: change the test DB's `BurrowNamespace` and reload settings | each burrow session reconnects once; the burrow's `ws hello` log shows the new namespace |
| T11 | Trainer: a short test training run on glucose | the page's `LoraBurrows` fills only when glucose's delta lists the hash (or at the save, with C2) |
| T12 | Build gate | `dotnet build` with warnings as errors; `grep -rn "AvailableLoras\|LastKnownLoras\|RunnableLoraNames\|HasOnlineWorker\|CheckWorkerAvailability\|LoraRescueGraceSec" cs/` shows only FoxBurrowWorker's own state and the presence readers |


## Tier 3 decisions (mine, 12-19 00:25; the owner may overrule any; none stops the work)

Engine questions (DESIGN 3.1 second pass, 5):
- Q1 (the missing item typed on the wire): NO field. The owner ruled the job-event format unchanged; the bot's
  `Absent` outcome needs none (frames on one WebSocket arrive in order, so the inventory delta that withdrew
  the item is read before the refusal).
- Q2 (9.2's ModelUnknown and ModelAbsent): ONE reason. Unready is unknown to everything outside intake.
- Q3 (LoRA-shaped files under `[dirs] moss`): settled by the roles of 4.1 (a file under a family root is a
  part, never a catalogue LoRA); glucose's `/api/v1/loras` is read for those names when E1 is built.
- Q4 (tokenizers): family tokenizers under a family root become part files; boot assets stay boot checks.
- Q5 (the LLM): outside the registry.
- Q6 (H3 adaLN grid on disk, not hashed): H3 LoRA jobs are refused at intake until it is ready. Never a silent
  quality change.
- Q7: measured by T2 and written here. Q8: indexed only if T4's timing asks for it.
Bot questions (DESIGN 3.2-3.4 second pass):
- Q1: the offline half of the LoRA rescue is deleted (a LoRA no online burrow has ready does not exist).
- Q2: the one-hour wait is kept only where a burrow that is away last had ALL the job's parts (the owner's
  wait is for a burrow coming back, not for a thing nobody has).
- Q3: a catalogued embedding no burrow has ready is refused with today's text (the bot never alters a
  request: the standing rule for LoRAs applied alike; no new string).
- Q4: no pushed "pending" list; install and copy checks ask `?include_unhashed=1` (engine E8).
- Q5: the files the test bot already left and the prod rows they made are LISTED for the owner, not removed
  (prod DB: no write without an order).
- Q6: video checkpoints are user-chosen (a user picks the model): checked as models are.
- Q7: today's refusal text; no new wording.
- Q8: answered when E1 is read (whether a verified private write is Ready at once).

Order of work: engine stage 1 = E1 (Rereading, names of Ready entries only, find_known, the revision table,
three queues), E6 for models, LoRAs and embeddings, E7 (every await_ready and bounce gone). Stage 2 = roots and
side kinds, resolve_bundle, ready_inventory, deltas' dependants, E8. Then the bot (one FoxPlacement function,
the Absent outcome, the namespace). Each stage: written whole, audited, one build, targeted tests T1-T10.

## Tier 3 stage 1: WRITTEN 12-19 (commits 0e..21d416b1), build 70 and AUDIT 21 running

Done in code (not yet built or tested):
- E1: `HashStatus::Rereading` replaces `classification_stale`; a name and a hash index belong to a Ready entry
  only; `await_ready`, `ready_cv_`, `wire_lora_arch` gone; `kClassifierRevisionChanges` +
  `classification_stands` replace the `untouched_by_N` chain (one difference kept on purpose: none; a row of
  12, of a revision below 8 or above this build's is read again, as before); three queues (`prioritized_`,
  `reread_` by last use then path, `fresh_`); `lu` (last-use day) noted at intake, written by a hasher;
  seven uncalled lookups removed. `find_known` was NOT added: its one stage 1 caller is `prioritize_known`,
  which walks `by_path_` itself (a name can be a checkpoint's and a LoRA's; all are moved). E8 adds the read.
- E6 (models, LoRAs): `validate_models_ready` returns `IntakeRefusal{code, text}`; a miss moves the file to the
  front silently and refuses with today's text; a LoRA of another family is refused at intake, `bad_params`,
  by `lora_family_refusal`, the one test the two resolvers keep for a file replaced after intake.
- E7: the dispatcher's four waits, both scan bounces and `ckpt_resolve_cache_` are gone. D8 kept.
- Hint door: `not_ready` no longer sent (`unknown_model` + prioritize).
- Also: a file moved onto other bytes under the SAME name now tells the lists the name is gone until hashed
  (it said nothing before); a Rereading file keeps its cache row across a move.
Left for stage 2 (as planned): roots and side kinds, `resolve_bundle`, `default_ready`, `ready_inventory`,
MOSS steps in classification (revision 16), embeddings in the registry, job-path hashing (C1/C2), E8.

Tests owed for stage 1 (glucose, after build 70 + restart): T-a a job naming an unknown model/LoRA is refused
at once with the old text; T-b a LoRA file touched to an older `cv` in a scratch dir goes Rereading, is not
listed, is refused, then listed after its reread, and the second ask runs; T-c a wrong-family LoRA is refused
`bad_params` at intake; T-d a normal round (round44_cohort.ini) still 6/6.

### Tier 3 stage 1, TEST 1 (build 70, glucose restarted 23:55:27; `tier3_refusals.ini`, then `round44_cohort.ini`)
- Start: 3065 files, 3065 cached, 0 to hash, 0 to read again, in 194 ms. No error line.
- T-a PASS: unknown model and unknown LoRA refused at intake with today's texts.
- T-c PASS: a Z-Image LoRA on an SDXL job refused at intake: `lora '...' arch=zimage doesn't match sdxl`.
- A ready LoRA job ran (ok). T-d PASS: round44 6/6, 0 tripwires.
- T-b (a Rereading file) OWED: needs a cache row of an older revision; run with AUDIT 21's fixes.
- Found: the scan's summary line still says files of an older classifier are "listed"; fix with the audit's.

### Tier 3 stage 1, AUDIT 21 (Sonnet, of 415de097..21d416b1): no state-corrupting bug; all findings fixed (build 71)
- F1 (medium): card allow/deny lists hold names expanded at a settle; a file made ready during a long backlog
  was outside them until the drain. FIXED: gates settled every 5 s while a backlog is worked
  (`kBacklogSettleMs`; a refresh cadence, not a capacity number). The early-settle branch, dead once rereads
  go first, is removed.
- F2 (medium): `prioritize_known` walked every file per miss. FIXED: one comparison when nothing is queued or
  in a hasher; no allocation per entry otherwise.
- F3: fresh files wait behind rereads. BY DESIGN (4.1: a reread is one header read and returns a file to the
  lists; a job naming a fresh file moves it to the front). Comments corrected.
- F4: a file that leaves Ready between intake and the run fails `ModelNotFound`. BY DESIGN (4.7); the bot's
  3.3 fix re-queues it without counting a retry. Until the bot change ships the job is refunded, as an
  unknown model is today.
- F5 reread key collision: FIXED (multimap). F6 status read outside the lock: FIXED.
- F7 last-use: dead merge removed; a skipped day is noted again; a use noted during the row rewrite is
  written after it. F8 comment. F9 MOSS variant name moves its base file. F10 the warmer's pump asks for an
  unready map stem (the bot treats `unknown_model` and `not_ready` alike: FoxColdWait.cs:40, :242).
- F11: a moved file that is no longer Ready is announced removed, never renamed with an empty hash.
- F12: comments, the scan summary, the move log line, the gate warning's text.
- Equivalence of the revision table with the old chain: confirmed by the audit for every `cv` class.

### Tier 3 stage 1, TEST 2 (build 71 = audit 21 fixes; glucose restarted 12-19 00:06:38)
- T-b PASS: `papercut_sdxl`'s cache row was patched to `cv` 14 before the restart. At the start it was
  restored from the cache, read again by this classifier and listed (`/api/v1/loras` holds it, arch sdxl);
  its row was rewritten at `cv` 15 with its `lu` (last-use day, 20806, written by test 1's job) kept. The
  whole reread fell inside the 273 ms walk, so the window in which it was unlisted could not be asked into
  on a prod-serving burrow (no fault injection); that refusal is the unknown-name path T-a proved.
- Start clean: 3065 ready from the cache, 0 to hash, 0 waiting; no error line.
- The refusal set re-run on build 71: see below when it reports.
STAGE 1 state: written, audited (21), fixed, built, on glucose. Next: stage 2.

## Tier 3 stage 2: order of work and state (kept current)

- [x] 2.1 `first_ready(kind, pick)` replaces six `first_*`; `default_checkpoint()` at intake, written into the
      request; the dispatcher's two defaults removed. WRITTEN, in build 72.
- [x] 2.2 Roots: `Config::roots` of `RegistryRoot{path, RootRole}` (walk, watch seed, sweep). Side kinds
      `Upscaler`, `Tagger`, `BgRemover`, `VisionEmbedder`, `TextEmbedder`, `StandaloneVAE` found as units by
      `scan_units` (the ONE copy of each layout rule), hashed with their sidecars (row extra `sc`),
      `find_ready` / `ready_names` / `unit_names`; changed units re-registered, gone units dropped by the
      sweep; watcher events under a side root ask for the sweep. WRITTEN, in build 72.
      NOT in 2.2 (moved): `Embedding` (EmbeddingStore) and the `[moss-full-precision]` single files: 2.3b.
- [x] 2.3 The five side caches ask `ready_unit` / `ready_unit_names` / `default_unit_name` and walk nothing;
      side roots walked before `start()` returns (pins, tagging cards from `unit_names`); upscale and
      bgremove refused at intake when their unit is not ready. WRITTEN, in build 72. AUDIT 22 running.
      Known consequence: the FIRST start after this build hashes every side unit once (no cache row yet);
      until each is hashed its kind is refused there (seconds to a minute; the tagger seat retries itself).
- [x] 2.3b The prompt embeddings are the registry's (kind `Embedding`, root role `Embeddings`): units found
      by the sweep, hashed and kept in the cache rows like every file, checked by `check_prompt_embedding`
      in the hasher (a file that fails is parked until it changes), listed by `embeddings()` (hashes + a
      stamp of the set) and found by `find_embedding(sha256)`; `EmbeddingsChanged` on the bus wakes the
      inventory delta. DELETED: `EmbeddingStore` (walker thread, inotify, sweep timer, index file, sha256
      bookkeeping, `set_on_change`), about 430 lines; `prompt_embeddings.cpp` keeps the check and the load.
      A side root that is missing is now an empty walk (its units are dropped), said once.
      WRITTEN, NOT built. Rollout note: the first start hashes every embedding once (glucose: 1072 small
      files); `<cache>/embeddings_index.tsv` is no longer read or written (left on disk, owner may delete).
      The `[moss-full-precision]` files (F6) move to 2.4 with the other MOSS parts.
- [x] 2.4a `resolve_bundle(registry, model, ask)` (new `src/bundle_resolve.cpp`): the ONE choice of a
      model's files, each a Ready registry entry. Asked by intake (a part not ready = refused with
      `model_not_ready`, the part hashed first; the parts are noted as used) and by the dispatcher's
      bundle build, which takes its files from the answer (Z-Image/Flux2/Anima VAE + TE; LTX Gemma,
      projection, VAE; H3 TE or the request's, video VAE, audio VAE, VDN branch + adapter, adaLN table;
      MOSS TE, VAE, distillation files, edit adapter, full-precision weights + LoRAs).
      Registry: `ready_file(path)` (Ready, any kind), `known_file(path)` (registered: which of two files
      a burrow holds is asked of the registry, not of `exists()`: H3 int8 VAE, LTX NVFP4 Gemma, MOSS
      distill + edit adapter). F6: every `[moss-full-precision]` file outside the walked directories is a
      root of its own (`RootRole::Files`, kind `NamedFile`); `adopt_full_precision_identity`,
      `hash_full_precision_identity` and the detached hashing thread are DELETED;
      `check_moss_full_precision` keeps the configuration check (a named file that is not there).
      Unused `ltx_dit_path` and its constants removed. WRITTEN, NOT built.
- [x] 2.4b (BUILT 12-19, build 79, tested: TEST 6) MOSS steps in classification (revision 16: `ModelEntry::moss_steps`, no header read at
      advertisement); a Flux2 VAE under a MOSS root is MOSS's and not Flux2's `first_ready` (F9); the
      pipelines' own `bundle_.x ? bundle_.x : ModelSource(path())` fallbacks removed (a daemon pipeline
      always has its bundle).
- [ ] 2.5 (a, b, c WRITTEN 12-19, in build 80; T6 the snapshot's cost is to be measured) `ready_inventory()`: one snapshot for the ops advertisement, the card gates, `ws_push_inventory`,
      REST lists, welcome and status; delta dependants (E5).
- [ ] 2.6 Job-path hashing removed (C1/C2): `ModelSource` from an entry; `content_digest` cache deleted.
- [ ] 2.7 E8: `find_known`, `/loras/detail?include_unhashed=1`; `list_all` folded in.
Each step: written whole, committed, then ONE build per two or three steps, audit, targeted test on glucose.

### Tier 3 stage 2, TEST 1 (build 72 = steps 2.1-2.3; glucose restarted 12-19 00:20:39)
- First start: 3074 files, 3067 ready from the cache, 7+2 side units hashed in 8 s (2 upscalers, 3 taggers,
  RMBG-2.0, gemma4-vision, qwen3-embedding-0.6b, the standalone VAE). The tagging card's first seat found
  JTP-3 unready (one error line, expected on a first start) and seated itself at 00:21:16.
- Refusal set: 3 refused with the same texts, the ready-LoRA job ok. Cohort round (hires, uses the
  upscaler through the registry): 6/6, 0 tripwires, 0 error lines after the seat.
- Prod monitor 00:26: no problem; the two jobs the restart cut were re-queued.

### AUDIT 22 (steps 2.1-2.3): 12 findings, all fixed, in build 73
- F1 a side unit copied in was skipped by the 5 s settle gate and not looked at again until the periodic
  sweep: the gate now asks for the next sweep itself (remaining settle time + 0.5 s).
- F2 a side root nested in a whole-tree root was re-registered by that walk as a checkpoint: the whole-tree
  walk skips every side root's subtree; `unit_changed` is asked for side scans only.
- F3 the claim path took the job's family before intake wrote the default model: intake first.
- F4 an embedder on disk and still hashing was answered `wont_fit_forever`: that code only when the burrow
  does not have it on disk; otherwise the unready-unit refusal (`resolve_side_unit`).
- F5 `embed` was erased from a card's capabilities before the scan was whole: guarded by
  `discovery_complete()` as H3 is.
- F6 a side root's prune could drop another role's units: only its role's kinds (`role_makes`), nothing
  under another side root nested in it.
- F7 side units are no longer indexed by content hash (the same bytes can be a family part).
- F8 `side_units_`, the side entries in path order: `find_ready` / `ready_names` / `unit_names` read it,
  not the whole tree; `first_ready` ties go to the lower path.
- F9 a unit's files are stat'ed outside the registry lock.
- F10 the hires upscaler is checked once, at intake (SDXL, Anima, MOSS with a named pixel upscaler); the
  three later defaults were dead code (an upscaler stage exists only for a named one) and are removed.
- F11 a sweep that drops a unit or lists a file from its cache row delivers the settle (`sweep_changed_`).
- F12 the start-time side walk catches non-std exceptions. Stale comments corrected.
- Left as it was (same as before the change): a PILOT2 directory caught before its tags.json arrives is
  listed as a single-file tagger until the next sweep sees the sidecar.
- For 2.5: the side-unit groups are still filled by the Dispatcher (`non_registry_model_groups`); they
  move into the one readiness snapshot there.

### Tier 3 stage 2, TEST 2 (build 73 = audit 22 fixes; glucose restarted 12-19 00:36:25)
- Warm start: 3074 files, all ready from the cache, 0 to hash (the side units' rows from build 72 were
  used); JTP-3 seated at its first attempt, 4 s after the restart; 0 error lines.
- Refusal set: 3 refused + 1 ok (as expected). Cohort round: 6/6, 0 tripwires. (A first run started
  within a second of the restart found the daemon not yet listening and is not counted.)
- AUDIT 23 (of the fixes) running.

### AUDIT 23 (of the audit 22 fixes): 10 findings + 2 nits, fixed; in the next build
- A1 a sweep that changed the listing ran the gates but pushed nothing to the bots: it also publishes
  `RegistryInventorySettled{"sweep"}` (gates, then the push, as at the hash drain).
- A2 + A7 the family checks (`validate_init_image_support`, `validate_enhance_upscaler`) ran before intake
  wrote the default model on two of three submit paths, and after `note_used` on the third: both are now
  called INSIDE `validate_models_ready`, once, with the family of the model the job runs, before anything
  is noted as used. The three submitters' own copies are gone.
- A3 the settle gate asked for a sweep of the WHOLE library every few seconds while a side unit was being
  written: side-unit requests (the gate's and the watcher's) now sweep the side roots only
  (`request_reconcile(defer, full=false)`, `reconcile(why, full)`).
- A4 `embed` is advertised by what the burrow has ON DISK (`unit_names`, known from the start), not by
  what is hashed: no window in either direction; a job before the hash is refused at intake.
- A5 the hires test was `> 1.001f` in some places and `> 1.001` (double) in others: ONE predicate,
  `GenerateParams::wants_hires()`, at all 27 sites.
- A6 BY DESIGN, not changed: an upscaler this burrow does not have is answered `model_not_ready` like a
  checkpoint or LoRA it does not have (one code for "not usable here now"; the bot's `Absent` outcome,
  bot item 3.3, reads it). Embed keeps its older `wont_fit_forever` for "no such embedder on disk".
- A8 with no ready unit of a kind and none named, the ones on disk are moved to the front of the queue.
- A9 MOVED to 2.5: `first_ready` scans the whole map (0.2 to 2 ms at 37k files); it reads the one
  readiness snapshot when that exists.
- A10 a model directory configured INSIDE a side directory is not walked and is said as an error at start.
- Nits: the nested-side-root test is asked of directories only; a side unit met by the start's walk
  passes the settle gate too.

### Tier 3 stage 2, TEST 3 (build 75 = audit 23 fixes + 2.3b + 2.4a; glucose restarted 12-19 00:52:36)
- (Build 74 failed at link: `bundle_resolve.cpp` was not in the core library's source list. Added.)
- Start: 4149 files (1072 embeddings and 3 `[moss-full-precision]` files are new to the registry), 3127
  ready from the cache, 1022 hashed within about 2 s, 0 failed; all 1072 embedding rows written. The
  three full-precision files (outside `[dirs] moss`, each a root of its own) ready 2 s after the start.
  JTP-3 seated at its first attempt.
- New set `tier3_families.ini`: Anima and MOSS jobs ran with their parts taken from `resolve_bundle`; an
  SDXL job naming an embedding ran; an unknown embedding and an unknown hires upscaler were refused at
  intake with `model_not_ready` and the expected texts.
- FOUND, not of this change (OPEN, to fix): the set's Z-Image job was ACCEPTED and then failed with
  "lane 4 (cuda:1) denies op zimage_init_latent". A job whose ops no lane of the burrow allows must be
  refused at intake, not after acceptance. Goes with 2.5: the one readiness snapshot lists a model only
  where a lane may run its family, and intake refuses a model that is not listed.
- Refusal set 3 + 1 as expected; cohort round 6/6, 0 tripwires.

### AUDIT 24 (2.3b, 2.4a, audit 23 fixes): 14 findings + nits; fixed, in build 76
- B1 HIGH, LIVE ON GLUCOSE FROM 00:52 UNTIL BUILD 76: `[moss] edit_adapter` lies outside every walked
  directory, so it was never a registry file and MOSS /edit (reference pictures) was off on glucose.
  Fix: `moss_named_files()`: EVERY file the [moss] settings name (text encoder, VAE, the three
  distillation files, the edit adapter, the full-precision files) that no whole-tree root walks is a
  root of its own. (B14: lying under a directory of side units is not being walked.)
- B2 a part gone between intake and the run failed the job in words the error classifier did not read as
  a missing model: the dispatcher's throw is "model part not found: ...".
- B3 a side unit whose bytes are no safetensors file was read again at every sweep: parked until it
  changes. A hash run or a sweep that held only embeddings no longer re-runs the gates and pushes the
  whole inventory to every bot (`drain_changes_lists_`; their set goes by `EmbeddingsChanged`).
- B4 a side root that is missing (a mount gone) drops its units but KEEPS their cache rows: when it is
  back nothing is hashed again.
- B5 embedding files are found by extension in any case, as before.
- B6 a sweep asked for during the start's walk is kept and run after it.
- B7 `find_checkpoint` reads the [moss] settings only for a name that missed (never on a hit).
- B8 a single-file root prunes its own path only.
- B9 only a file whose own bytes say it is no embedding (`NotAPromptEmbedding`) is parked; a failed read
  is tried again.
- B10 the ini comment said the daemon refuses to start for a DiT with no `[moss-full-precision]` line:
  corrected (the start checks that every NAMED file is there; a DiT with no line takes no LoRAs and no
  references, refused at intake).
- B11 the last two literal hires tests use `wants_hires()`. B12 a new directory under a side root asks
  for the side sweep only. B13 refusal texts name files, not server paths.
- Nits: comments, the FNV basis, an unused include.
- BY DESIGN (said): a burrow that holds the preferred file of a pair (H3 int8 VAE, LTX NVFP4 Gemma)
  refuses that family while the file is being hashed, not silently running its twin.

### Tier 3 stage 2, TEST 4 (build 76 = audit 24 fixes; glucose restarted 12-19 01:04:23)
- Start: 4150 files, 4149 ready from the cache (every embedding and side unit by its row), 1 to hash:
  the MOSS edit adapter, now a root of its own, ready 4 s after the start. `job_kinds.edit` true again
  (it was false on glucose from 00:52 to 01:04, builds 75 only).
- `tier3_families.ini` (Z-Image case removed: glucose's cards deny it, see the open item; a MOSS job
  with a reference picture added): Anima, MOSS, MOSS + reference (edit adapter and full-precision
  files through `resolve_bundle`) and SDXL + embedding all ran; the two refusals as expected.
- Refusal set 3 + 1; cohort round 6/6, 0 tripwires. AUDIT 25 (of the fixes) running.

### AUDIT 25 (of the audit 24 fixes): 10 findings + nits; fixed, in build 77
- C1 the "model part not found" words made a part that IS here but being read again a terminal
  failure: the words go only on a part the burrow does not have; "not ready yet" is tried again.
- C2 a side unit whose header could not be READ (would not open, changed under the read, a failed
  read) was parked like one whose bytes are wrong: `read_safetensors_header` says which (`unread`).
- C3/C7 a file the [moss] settings name under a LoRA directory was made a root of its own as well:
  the walked test covers the LoRA directories and asks for the .safetensors extension.
- C4 a root found EMPTY (a mount gone, its mountpoint left) keeps its cache rows as a missing one does.
- C5 a single-file root's prune compares the path as the configuration spells it (the key).
- C6 `drain_changes_lists_` is set under the registry's lock and taken under the run's lock at its end.
- C8 `moss_named_files()` with no [dirs] moss still gives the full-precision files.
- C9 only the reader's own words about the bytes (and a JSON error) make `NotAPromptEmbedding`; one
  size check, in `read_file`.
- C10 `conf/foxburrow.ini.example` carries the corrected [moss-full-precision] comment (the live ini is
  not in the repository).
- Nits: a missing named FILE is said as a file; an empty [moss] part setting is "not configured"; a
  named file's directory is watched (for that file only), so one copied in is seen at once.
- NOT fixed, by design: `wants_hires()` (above 1.001) is the one hires test, scheduling class included.
  A named file reached only through a symlinked directory under a walked root, or under a model root
  nested in a side root (already an error at start), is not found: the configuration's fault, said.

### Tier 3 stage 2, TEST 5 (build 77 = audit 25 fixes; glucose restarted 12-19 01:16:51)
- Start: 4150 files, all 4150 ready from the cache, 0 hashed; JTP-3 seated at once; `edit` offered.
- Family set 4 ok (Anima, MOSS, MOSS + reference picture, SDXL + embedding) + the 2 expected refusals;
  refusal set 3 + 1; cohort round 6/6, 0 tripwires; 0 error lines. AUDIT 26 (of the fixes) running.

### Tier 3 stage 2.4b as written (12-19, build 78)
- Classifier revision 16: a MOSS DiT's baked step count is read when the file is classified and kept
  in its cache row (`moss_steps`), `ModelEntry::moss_steps`. Rows of MOSS DiTs are read again once
  (header only). A file naming a count outside 1..64 is Failed with its reason and parked until it
  changes (it was "not offered", warned per listing). `moss_baked_steps`, `moss_offered_steps` (its
  per-version cache and its header read on every status frame and inventory) and
  `moss_variant_offered` are deleted; `moss_offered_names(entry)`; the dispatcher takes the fixed
  steps from the entry.
- F9: `first_ready(kind)` never answers a file under a [dirs] moss root (`under_moss_root`, the one
  test: the dispatcher's own canonical-path comparison is replaced by it, and config_runtime's Flux2
  component list, which had no such test, uses it).
- The LTX and H3 pipelines' `bundle_.x ? bundle_.x : ModelSource(path())` fallbacks are gone
  (`Pipeline::Bundle::part` throws for a bundle without the part; stage rows name the bundle's file);
  `h3_dit_path()` deleted.

### AUDIT 26 (of the audit 25 fixes): 7 low findings + 2 nits; fixed, in build 78
- D1/D2 `BundleParts::retry` says a missing part may yet be ready: a named file being hashed, read
  again, or whose READ failed (`known_file` counts it: it is tried again); a part found by kind when
  none is ready while any model file is still being read (`reading_files()`). Only a part the burrow
  does not have fails a job for good.
- D3 a header read cut short because the file changed under it is of the reading, not of the bytes.
- D4/D5 the drain flag is set in the transaction that makes a file Ready (and when a MODEL file
  fails): a side unit that cannot be read and is tried at every sweep pushes no inventory, and the
  flag cannot be taken by an earlier run's end before its file is Ready.
- D6 a named file's directory is compared with the roots by where they are (canonical), not spelling.
- D7 the dispatcher's walked test matches as the walk keys files (the directory as spelled, a plain
  path below); a file spelled any other way is a root of its own by that spelling.
- Nits: C8 changes nothing reachable ([moss] settings exist only with [dirs] moss): harmless, kept;
  the example ini says the distilled variant needs no full-precision line.

### Tier 3 stage 2, TEST 6 (build 79 = 2.4b + audit 26 fixes; build 78 failed to compile on two stray
### lines; glucose restarted 12-19 01:28:02)
- Start: every file from the cache; the MOSS DiT rows (classifier 15) were read again once and listed
  within the start. `/api/v1/models`: kromoss, kromoss8step (steps 8), mossImage_sft,
  mossImage_sft8step (steps 8): as before, the counts now from the entries.
- Family set 4 ok + 2 expected refusals; refusal set 3 + 1; cohort round 6/6, 0 tripwires.
- New set `tier3_video.ini` (one H3 and one LTX job, the pipelines whose file fallbacks are gone): both
  ok (H3 44 s first load, LTX 22 s). 0 error lines. AUDIT 27 (2.4b + the fixes) running.

### FIXED 12-19 (in the next build): a job no lane may run was accepted, then failed at its first stage
- Found by TEST 3: a Z-Image job on glucose (every card: `deny_capabilities = zimage`) was accepted and
  failed with "lane 4 (cuda:1) denies op zimage_init_latent". Intake never asked whether any lane may
  run the job's capability.
- Fix: `Dispatcher::capability_runnable(cap)` (a live lane holds the capability and its op rules allow
  the family's defining stage); `job_capability(job)` is the one answer for a job's capability and
  model (the training hold read its own copy of it); `refused_no_lane` at the three intakes (pushed
  submit, claim, REST) refuses with `wont_fit_forever`, "no card on this burrow is allowed '<cap>'":
  the code the bot already reads as "never this burrow, send it elsewhere".
- Test: `tier3_families.ini` has the Z-Image case again, now an expected refusal (4 ok + 3 errors).
- Still for 2.5: such a model is not LISTED where no lane runs its family.

### AUDIT 27 (2.4b + the audit 26 fixes): 1 medium, 7 low, nits; fixed, in the next build
- E1 MEDIUM `known_file` counted every Failed file with no defect as known, and a model file with a
  garbage header had none: an unreadable preferred LTX Gemma or H3 VAE would have blocked its family
  ("still being hashed", falsely). Now: `known_file` is as it was (not Failed); every file whose own
  bytes are no safetensors header carries its defect (parked until it changes), so Failed with no
  defect means the READ failed; `read_failed_file` says so for a named part, and only then is the job
  tried again, in true words ("could not be read ... it is tried again").
- E2 a MOSS row read again for its steps alone keeps a revision below this build's, so a move or rename
  meanwhile cannot write it as a plain DiT that stands.
- E3 `under_moss_root` also compares where the paths are (canonical), as the dispatcher's own test did.
- E4 `reading_files(kind)`: only a file that may be that part (read again and of that kind, or not yet
  read and of no known kind) makes a part found by kind "not ready yet".
- E5 the H3 pipeline's releases never throw for a bundle without the part.
- E6 a walked root that is itself a link has no watch: a named file under it gets its own.
- E7 (with 2.5) every non-MOSS-DiT file under a MOSS root is MOSS's own in the lists too.
- E8 BY DESIGN: after a classifier change a file read again is on no list until read (MOSS DiTs for the
  seconds of the revision-16 upgrade); a job naming one meanwhile is refused `model_not_ready`.
- Nits: the dead `[minimax_h3] dit` setting is removed (nothing read it; no ini of ours sets it);
  comments and the start line's wording.

### Tier 3 stage 2.5a as written (12-19, not built)
- `ReadyParts` is what `resolve_bundle` asks; the registry answers it live and `ReadySnapshot` (ONE
  pass under the registry's lock: Ready non-LoRA files whole, catalogue LoRAs by identity, private
  LoRAs, what is known but not ready) answers it for one moment. `first_ready`'s rule is one function
  (`ready_pick_prefers`) for both; over a snapshot it scans a few hundred entries, not the map (A9).
- `ready_inventory(registry)` (`ready_inventory.hpp/.cpp`): checkpoints (a family's only when its
  fixed parts resolve, once per family; MOSS variants beside their base), LoRAs, private hashes,
  embeddings, and THE groups. Deleted for it: `model_groups_for`, `model_gate_groups`,
  `finalize_gpu_model_gates`, `Dispatcher::non_registry_model_groups`, the advertisement's 25 list
  calls and five `catch (...) {}`, `moss_offered_checkpoints`, `moss_offered_names`,
  `ModelRegistry::list_checkpoints_of_kind`, `list_lora_identities_of_arch`.
- Readers: `finalize_model_gates` / `reload_gpu_policy` (card gates), `build_ops_advertisement`,
  `ws_push_inventory`, the REST lists.
- The advertisement lists a family's groups only where a lane may run the family
  (`capability_runnable`): glucose no longer lists Z-Image files it denies on every card.
- The h3 capability is erased when discovery is done, nothing is still being read, and no H3 DiT
  WITH ITS PARTS is listed (it was: no H3 DiT file).
- E7 (audit 27): no component group lists a file under a MOSS root.
- KEPT AS IT WAS, said: the session inventory's `checkpoints` carries the image families and LTX, not
  SD15 or H3 (the design would add them; the bot adds every name of that list to its model names
  before it reads the kind, so widening it is the bot's change to make first: Tier 3 bot work).
- OPEN in 2.5: (b) deltas: a checkpoint is added only when its family's parts resolve, and a part
  becoming ready or leaving takes its family's checkpoints with it in the same frame; `/taggers`,
  `/bgremovers`, `limits.upscalers` read the inventory; one `advertisement_json` for the status frame
  and the welcome; T6 (the snapshot's cost, measured).

### Tier 3 stage 2.5b as written (12-19, not built): the deltas' dependants
- `InventoryDeltaBroadcaster`: a changed checkpoint name is added only when its family's parts resolve
  (`resolve_bundle` on the live registry, once per family per frame; `ModelRegistry::ready_checkpoints`).
- A family whose parts became ready or stopped being since the last frame: every checkpoint of it (a
  plain MOSS DiT's run-time variant with it) is added or removed in the same frame. A part's own
  ModelReady / ModelRemoved is what wakes the loop; a part that is a single named file (no such event)
  is followed by the settle's full inventory, and the next frame's comparison is then a no-op.
- `/taggers`, `/bgremovers`, `/upscalers`, `limits.upscalers`: these already read the registry's Ready
  units (stage 2.2); nothing to change. One `advertisement_json` and T6: still open.
- 2.5c WRITTEN 12-19, not built: `write_advertisement_json` is the one writer of ops / models / job
  kinds / pixel limits / samplers for the status frame and the welcome (two copies deleted).

### TEST 7 (build 80 = audit 27 fixes + the no-lane refusal + 2.5a/b/c; glucose restarted 12-19 01:45:53)
- Families 4 ok + 3 refused as written (the Z-Image job refused at intake: no lane may run it);
  refusals 3 + 1; cohort 6/6; video 2/2 (H3, LTX); 0 error lines since the start.
- The advertisement no longer lists Z-Image or FLUX.2 files (glucose denies both on every card); MOSS
  lists kromoss, kromoss8step, mossImage_sft, mossImage_sft8step; every job kind true.

### AUDIT 28 (2.5a/b/c + the audit 27 fixes): 2 medium, 5 low, nits; fixed, in the next build
- F1 MEDIUM `inventory.reading` was true for ANY file being hashed (a hot-dropped LoRA), which kept
  "h3" advertised on a burrow with no H3 weights for as long as anything hashed. Now per family:
  `reading(family)` = a file read again that was of the family, or a not-yet-read file of no kind (those
  lie under a family's directory; a checkpoint's or a LoRA's carries its directory's kind).
- F2 MEDIUM the snapshot held no LoRA-kind file, and a part may be one (the H3 VDN adapter, MOSS's edit
  adapter and full-precision LoRAs): the snapshot would call it absent where the live registry finds it.
  Now a LoRA-kind file outside the LoRA directories, or one the configuration names
  (`Config::named_files`), is among the snapshot's files; it is in no group.
- F3 SAID: SD15 is listed nowhere in the advertisement (no card derives its capability: it cannot run).
- F4 a dependants removal never names a live LoRA; a variant's removal never a real file.
- F5 the distillation's files becoming ready or leaving adds or removes every listed plain MOSS DiT's
  variant in that frame (`distill_listed_`).
- F6 cost: the LoRA identities are moved, not copied, and the name set is filled in order. T6 stays
  open (one inventory per status frame; a registry change stamp to reuse it is the fix if measured).
- F7 the MOSS root prefixes are read when asked (a link made or turned after the start counts), once
  per pass, not once per file.
