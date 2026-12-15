# Plan: one `model_types` table, ONE architecture enum, typed engine words, and LoRAs reported as what they are

> **RULE OF THIS DESIGN (owner, 2026-12-14).** This design INCLUDES searching EVERY BIT OF CODE, in every
> repository it touches, for duplication, and correcting it as part of this work. Before it names any new
> function, list, table, enum, queue, setting or helper, the code is searched for what already does that
> job; what was found is recorded here with file and line, and the existing thing is extended, never
> joined by a sibling. Duplication already in the code this design touches is listed and removed in the
> same work.

2026-12-14, rewritten the same day after the first build. **This file is the whole design.** It replaces
the earlier text of this file in full; nothing outside it overrides it.

Contents: 0 Status, and what went wrong · 1 Why, and the rules · 2 The table · 3 Its rows ·
4 Columns that change · 5 The bot: model types · 6 LoRA compatibility · 7 The bot: typed engine words ·
8 The web API and the website · 9 foxburrow · 10 The prod cutover · 11 DUPLICATION REGISTER ·
12 AUDIT FINDINGS REGISTER · 13 Order of work · 14 Tests · 15 What changes for users ·
16 Decisions taken here that the owner may overrule · 17 Evidence

**How finished work is marked.** Every section heading and every table row that names work carries one
of:

- **[DONE]** built, in the commit named, and it stays as built.
- **[DONE, CHANGES]** built, and this design changes it; the change is written in the same place.
- **[REMOVE]** built, and it was wrong or a duplicate; it is deleted. Section 11 says what replaces it.
- **[TO DO]** not built.

Line references: bot = local commit `9f0c9ade` (on `8a569752`, NOT pushed); engine = `4384215c`
(pushed) plus the uncommitted working tree of 2026-12-14 18:13.

---

## 0. Status, and what went wrong

### 0.1 Where everything is

| Thing | State |
|---|---|
| Bot commit `9f0c9ade` | [DONE, CHANGES] local, not pushed (prod pulls master on a restart and this build refuses to start before the cutover). Test bot runs it. |
| Engine commit `4384215c` (typed words) | [DONE, CHANGES] pushed; wire identity verified on glucose and confirmed by audit. |
| Engine working tree | Rewritten as section 9 says (2026-12-14 evening): uncommitted until built and tested. Glucose RUNS the 17:53 interim build (the 2-a-second pass, revision 12) until that restart. |
| Test database | [DONE, CHANGES] cut over (old columns dropped, keys added, backups in `model_types_cutover_backup_*`). Needs the enum and row changes of sections 2-3. |
| Prod database, prod bot, maltose, sucrose, carbohydrate, the LLM VM | untouched. |
| Research | `/home/makefoxbot/claude-fable/research-model-types-2026-12-14/` (section 17). |

### 0.2 What I got wrong (so the rewrite cannot repeat it)

1. **The first version of this file prescribed its own duplicates.** It gave the bot a second enum
   (`ModelFamily`) beside `FoxModel.ModelType` and said "not to be confused with"; it named a "background
   pass" beside the registry's existing queue; it left de-duplication to an audit after the build.
2. **I designed from memory of the engine, not from reading it.** Three family lists were added 40 lines
   from the two that exist; a pass was invented without reading `hasher_loop`, `prioritize` or
   `report_hash_progress`.
3. **A limit was invented without measurement** (two headers a second), then replaced, on correction, by a
   second queue and a second copy of `process_entry` instead of going back to the existing path.
4. **Files of families with no pipeline were "declined as unknown".** The owner's order is that a burrow
   reports the CORRECT family for them.
5. **No Sonnet audit ran on the code all day** (the agent file had drifted to Opus/low), and the plan's
   three audits were briefed on a narrow scope. Both corrected: the agent is Sonnet 5.5 medium; an audit
   brief is never scoped (section 13).
6. **Smaller misses**, each in section 11 or 12: SQL fixes made after the test run and not re-run; the
   offline configuration comparison and the 39,000-header comparison not run; a HunyuanDiT LoRA reported
   as H3 (found by the research, an old test); LyCORIS SD 1.5 / SD 2 files stamped `sdxl`.

---

## 1. Why, and the rules

**The bug that started it.** Two LoRAs (catalogue ids 38999 and 39938) are Anima files that their
creator labelled "Illustrious" on CivitAI. The bot decided what a LoRA fits from that label alone,
so with an Anima model it refused them and with an SDXL model the burrow failed on them. Nobody could
correct the label, because the base model dropdown was a list of nine names typed into JavaScript.

**What was underneath it.** No list of the model types the system knows. The same knowledge written out
by hand in more than twenty places, in three vocabularies that did not agree: the engine's family words,
the bot's `ModelType`, and free text in `lora_info.base_model` (39 spellings on prod).

**The rules (the owner's):**

- ONE table, `model_types`, describes every known model type and base model.
- Every table that had a type or base ENUM, or a base model text column, has ONE id into it.
- Wrong spellings are corrected in the data at the switchover. An alias row exists only for a name that
  will keep arriving. A name nobody has seen is learned as a new, visible row. No admin page.
- makefoxsrv never changes the schema. I cut prod over myself; I never restart prod.
- A real API call serves the list. The website holds no list.
- No loose strings for a family, a capability, a job kind, a model group, a model type or a base model,
  in the bot or the engine: an enum where the thing is one of a list, a struct where it is made of
  parts. **No look-alike enums: an architecture is ONE enum on each side, with the same members in the
  same order.** The engine's words appear only where the wire is read or written.
- **A burrow reports the correct architecture of every LoRA it holds**, including architectures no burrow
  can run. It never stamps a default.
- The engine's finding, kept in memory from the burrows' inventories, is used ONLY when the bot checks
  whether a LoRA fits a model. It never alters the catalogue.
- The burrows' API does not change for a running client: prod's bot and the test bot share them.
  Additions only.
- **No new limits.** Files are read by the registry's existing hasher threads under the existing
  `[server] hasher_threads`.
- **Existing pathways only** (the rule at the top of this file). Section 11 is the proof.
- The engine is compiled only after everything is written, then built and tested on glucose. The other
  burrows get it on the owner's order.
- A Sonnet 5.5 (medium) audit runs after every change, beside every build and after every fix, with an
  unscoped brief. Every finding is fixed.
- Tests are short: the smallest sample that answers the question.

---
## 2. The table [DONE on the test database; CHANGES]

```sql
CREATE TABLE IF NOT EXISTS `model_types` (
  `id`           smallint(5) unsigned NOT NULL AUTO_INCREMENT COMMENT 'Row id; what model_type_id columns hold. 1 is Unknown',
  `name`         varchar(255) NOT NULL COMMENT 'The name it arrives under (CivitAI''s baseModel) and is matched on',
  `display_name` varchar(100) DEFAULT NULL COMMENT 'The name people see; NULL = name',
  `description`  text DEFAULT NULL COMMENT 'What this model type is, in words that may be shown to people; NULL = none',
  `note`         text DEFAULT NULL COMMENT 'Admin notes about this row; never shown to users',
  `type`         enum('UNKNOWN','SDXL','SD15','ZIMG','FLUX2','ANIMA','LTX','H3','MOSS','SD2','FLUX','QWEN','HIDREAM','WAN','HUNYUAN','SD3','HUNYUAN_DIT','AURAFLOW','LUMINA','PIXART','MOCHI','OTHER')
                 NOT NULL DEFAULT 'UNKNOWN' COMMENT 'Architecture: what compatibility and routing are decided by (FoxModel.ModelType, same names)',
  `model_base`   enum('UNKNOWN','OTHER','BASE','ILLUSTRIOUS','PONY','NOOBAI','LIGHTNING','HYPER','LCM','TURBO','V0_9','V1_4','V2_1_768','DEV','SCHNELL','KREA','KONTEXT','CHROMA','KLEIN_4B','KLEIN_9B','KLEIN_9B_BASE','T2V_1_3B','T2V_14B','I2V_480P','I2V_720P','TI2V_5B','T2V_A14B','I2V_A14B','V2','V2_3')
                 NOT NULL DEFAULT 'UNKNOWN' COMMENT 'Variant within the architecture (FoxModel.ModelBase, same names). UNKNOWN = the architecture in general; OTHER = a variant with no value of its own',
  `alias_of`     smallint(5) unsigned DEFAULT NULL COMMENT 'This row is only another spelling of that row; NULL for a real entry',
  `lora_suffix`  varchar(8) DEFAULT NULL COMMENT 'Tag that tells two same-named LoRAs apart (IL, Pony); NULL = the bot''s default (FoxLoraNames.DefaultSuffix)',
  `lora_weight`  decimal(3,2) NOT NULL DEFAULT 1.00 COMMENT 'Weight a LoRA tag of this architecture is given when it states none; read from the architecture''s general row',
  `trainable`    tinyint(1) NOT NULL DEFAULT 0 COMMENT '1 = the LoRA trainer offers this architecture',
  `hidden`       tinyint(1) NOT NULL DEFAULT 0 COMMENT '1 = left out of dropdowns and filters',
  `sort_order`   smallint(5) unsigned NOT NULL DEFAULT 0 COMMENT 'Position in dropdowns and filters; ties by name',
  `date_added`   datetime NOT NULL COMMENT 'When the row was added, UTC (FoxClock.Now)',
  PRIMARY KEY (`id`),
  UNIQUE KEY `uq_name` (`name`),
  KEY `idx_alias_of` (`alias_of`),
  CONSTRAINT `fk_model_types_alias` FOREIGN KEY (`alias_of`) REFERENCES `model_types` (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci
  COMMENT='Every model type and base model the bot knows: the one list (FoxModelTypes)';
```

It follows the existing tables' conventions: lower snake case, `date_added`, a comment on every
column and on the table, `utf8mb4_general_ci`, InnoDB, `uq_`/`idx_`/`fk_` key names.

**Why each column is there**

| Column | Reason |
|---|---|
| `name` | What an arriving base model is matched on. It is CivitAI's exact spelling where CivitAI has one, so an import matches with no alias. 255 long because `lora_info.base_model` is. |
| `display_name` | CivitAI's spellings are not always fit to show ("ZImageTurbo"). Empty means `name` is shown. |
| `description`, `note` | Ordered by the owner. `description` may be shown; `note` is for admins only. Both empty on every seeded row. |
| `type`, `model_base` | The two enums, kept here and nowhere else in the database. Compatibility, routing, folders and the trainer are decided from them. |
| `alias_of` | One name that will keep arriving under another spelling (section 3). |
| `lora_suffix` | Replaces a hand-written switch (`FoxLoraNames.cs:267-277`). |
| `lora_weight` | Replaces the constant that gives an H3 LoRA tag half weight (`FoxLORAs.cs:1746`) and its copy in JavaScript. |
| `trainable` | Which architectures the LoRA trainer offers; replaces `{ "sdxl", "anima" }` written three times. |
| `hidden`, `sort_order`, `date_added` | Ordered by the owner; `sort_order` also fixes each row's colour on every page. |

What is deliberately NOT a column: the engine's wire word, the lane, the folder and whether it is video.
They follow from `type` (and `model_base`) and live in ONE table in the bot (section 5.0), because they are
facts of the code (what the engine calls it, where the dispatcher sends it), not of the catalogue.

### Rules the rows follow

- **Exactly one general row per architecture**: the row whose `model_base` is `UNKNOWN`. It means
  "this architecture, variant not known or not applicable". A checkpoint a burrow reports (type
  only), an upload a burrow classified (type only) and an embedding alias for "any SDXL" all point
  at it. The bot checks at load that every one of the 22 types has exactly one (alias rows not
  counted) and refuses to start otherwise.
- **`lora_weight` is read from the general row of a LoRA's EFFECTIVE architecture** (section 11, B20), by the bot and, through the API, by the website: one rule.
- **Variant rows** exist where real variants exist (SDXL, SD15, SD2, ZIMG, FLUX, FLUX2, WAN, LTX).
- **A named thing with no variant value of its own** ("Krea 2", and every learned row) has
  `model_base = 'OTHER'`, so it never claims to be a general row. Several rows may share a
  (type, OTHER) pair.
- **An alias row** has `name`, `alias_of` and `date_added`; its other columns keep their defaults
  and are never read. Every query for real rows filters `alias_of IS NULL`.
- **A learned row** (an unseen name) is inserted visible, `model_base = 'OTHER'`, with `note` saying
  where it arrived from and when, and with its `type` inferred from the name by the prefixes
  today's code already matches on (section 5.1, `InferType`, the ONLY copy); UNKNOWN when the name says
  nothing. Rows are learned by the bot, never by the SQL fill.
  Without the inference an unseen "Wan Video …" would be learned as UNKNOWN and pass the check on
  an image model, which is the bug `FoxModel.cs:487-491` was written to stop.

---

**Changes to what is on the test database** (by hand, section 13 step 4): the `type` enum as above
(CHROMA out; SD3, HUNYUAN_DIT, AURAFLOW, LUMINA, PIXART, MOCHI in; the order is the engine's);
`model_base` gains CHROMA; the two column comments.

---

## 3. The rows it is filled with [DONE on the test database; CHANGES]

Ids are fixed (inserted in this order, with explicit ids) so that the test and prod tables are
identical and `1` is always Unknown. "prod LoRAs" is how many `lora_info` rows land on the row
(2026-12-14; they add up to 39,199).

| id | name | display_name | type | model_base | suffix | weight | train | prod LoRAs |
|---|---|---|---|---|---|---|---|---|
| 1 | Unknown | | UNKNOWN | UNKNOWN | | 1 | | 45 (no value 39, "Unknown" 6) |
| 2 | Other | | OTHER | UNKNOWN | | 1 | | 49 |
| 3 | SDXL | | SDXL | UNKNOWN | XL | 1 | yes | 0 |
| 4 | SDXL 1.0 | | SDXL | BASE | XL | 1 | | 573 |
| 5 | SDXL 0.9 | | SDXL | V0_9 | XL | 1 | | 1 |
| 6 | SDXL Other | | SDXL | OTHER | XL | 1 | | 0 |
| 7 | Illustrious | | SDXL | ILLUSTRIOUS | IL | 1 | | 29,786 |
| 8 | Pony | | SDXL | PONY | Pony | 1 | | 5,885 |
| 9 | NoobAI | | SDXL | NOOBAI | nai | 1 | | 950 |
| 10 | SDXL Lightning | | SDXL | LIGHTNING | XL | 1 | | 5 |
| 11 | SDXL Hyper | | SDXL | HYPER | XL | 1 | | 4 |
| 12 | SDXL 1.0 LCM | SDXL LCM | SDXL | LCM | XL | 1 | | 2 |
| 13 | SDXL Turbo | | SDXL | TURBO | XL | 1 | | 0 |
| 14 | SD 1.5 | | SD15 | UNKNOWN | | 1 | | 1,005 |
| 15 | SD 1.4 | | SD15 | V1_4 | | 1 | | 6 |
| 16 | SD 2.1 | | SD2 | UNKNOWN | | 1 | | 2 |
| 17 | SD 2.1 768 | | SD2 | V2_1_768 | | 1 | | 1 |
| 18 | Anima | | ANIMA | UNKNOWN | Anima | 1 | yes | 482 |
| 19 | MOSS Image | MOSS-Image | MOSS | UNKNOWN | MOSS | 1 | | 95 |
| 20 | ZImage | Z-Image | ZIMG | UNKNOWN | ZIT | 1 | | 0 |
| 21 | ZImageTurbo | Z-Image Turbo | ZIMG | TURBO | ZIT | 1 | | 36 |
| 22 | ZImageBase | Z-Image Base | ZIMG | BASE | ZIT | 1 | | 1 |
| 23 | MiniMax H3 | | H3 | UNKNOWN | | 0.5 | | 37 |
| 24 | LTX | | LTX | UNKNOWN | | 1 | | 0 |
| 25 | LTXV2 | LTX 2 | LTX | V2 | | 1 | | 1 |
| 26 | LTXV 2.3 | LTX 2.3 | LTX | V2_3 | | 1 | | 12 |
| 27 | Flux | Flux.1 | FLUX | UNKNOWN | | 1 | | 1 |
| 28 | Flux.1 D | Flux.1 Dev | FLUX | DEV | | 1 | | 182 |
| 29 | Flux.2 | | FLUX2 | UNKNOWN | | 1 | | 0 |
| 30 | Flux.2 Klein 9B | | FLUX2 | KLEIN_9B | | 1 | | 1 |
| 31 | Flux.2 Klein 9B-base | Flux.2 Klein 9B Base | FLUX2 | KLEIN_9B_BASE | | 1 | | 1 |
| 32 | Chroma | | FLUX | CHROMA | | 1 | | 15 |
| 33 | Qwen | | QWEN | UNKNOWN | | 1 | | 5 |
| 34 | HiDream | | HIDREAM | UNKNOWN | | 1 | | 2 |
| 35 | Hunyuan Video | | HUNYUAN | UNKNOWN | | 1 | | 2 |
| 36 | Wan Video | | WAN | UNKNOWN | | 1 | | 0 |
| 37 | Wan Video 1.3B t2v | Wan 2.1 T2V 1.3B | WAN | T2V_1_3B | | 1 | | 2 |
| 38 | Wan Video 14B t2v | Wan 2.1 T2V 14B | WAN | T2V_14B | | 1 | | 4 |
| 39 | Wan Video 14B i2v 480p | Wan 2.1 I2V 480p | WAN | I2V_480P | | 1 | | 1 |
| 40 | Wan Video 14B i2v 720p | Wan 2.1 I2V 720p | WAN | I2V_720P | | 1 | | 2 |
| 41 | Wan Video 2.2 TI2V-5B | Wan 2.2 TI2V 5B | WAN | TI2V_5B | | 1 | | 1 |
| 42 | Wan Video 2.2 I2V-A14B | Wan 2.2 I2V A14B | WAN | I2V_A14B | | 1 | | 1 |
| 43 | Krea 2 | | OTHER | OTHER | | 1 | | 1 |
| 45 | SD 3 | | SD3 | UNKNOWN | | 1 | | 0 |
| 46 | Hunyuan 1 | Hunyuan DiT | HUNYUAN_DIT | UNKNOWN | | 1 | | 0 |
| 47 | AuraFlow | | AURAFLOW | UNKNOWN | | 1 | | 0 |
| 48 | Lumina | Lumina 2 | LUMINA | UNKNOWN | | 1 | | 0 |
| 49 | PixArt a | PixArt | PIXART | UNKNOWN | | 1 | | 0 |
| 50 | Mochi | | MOCHI | UNKNOWN | | 1 | | 0 |

`sort_order` follows this order. `trainable` is on the two general rows the trainer trains today.

Alias row (the only one):

| id | name | alias_of | where it comes from |
|---|---|---|---|
| 44 | MOSS Image Standard | 19 (MOSS Image) | CivitAI's name for that base model |

Rows 45-50 are the general rows of the six architectures added in section 5.0; their names are CivitAI's
spellings. (The test database has a learned row at id 45 from a test import; it is deleted there and its
one LoRA set back to never-labelled, so that test and prod ids agree.) A LoRA with no value is no longer
put on row 1: it stays NULL, "never labelled" (section 12, B-5); row 1 then holds the 6 labelled "Unknown".

Enum values with no row yet, so a row can be added later without an `ALTER`: SCHNELL, KREA, KONTEXT,
KLEIN_4B, T2V_A14B.

**Why some rows have no LoRAs.** Rows 3, 20, 24, 29, 36 are general rows that checkpoints and
uploads need. Row 6 ("SDXL Other") is where the 2 checkpoints and 199 embeddings stored today as
SDXL with base OTHER go. Row 13 exists because TURBO is a base the old enum allowed for SDXL.

**Spellings corrected in the data at the switchover** (no alias: they cannot arrive again, because
the editors and the upload form become dropdowns and the bot's own detector, which wrote some of
them, is deleted):

| Old text | Where | Becomes |
|---|---|---|
| "Illustriou" | 1 LoRA, 1 request | Illustrious (7) |
| "Illustrious XL" | 2 LoRAs, 3 requests | Illustrious (7) |
| "MOSS" | 1 LoRA, 1 request | MOSS Image (19) |
| "SDXL" | 13 requests | SDXL (3) |
| "LTX" | 1 request | LTX (24) |
| "Unknown" | 6 LoRAs | Unknown (1) |
| no value | 39 LoRAs | NULL (never labelled) |
| the old upload detector's words: "ZImage", "Anima", "H3", "SD 1.5" | upload requests | ZImage (20), Anima (18), MiniMax H3 (23), SD 1.5 (14) |

---

## 4. Columns that change [DONE on the test database; CHANGES]

| Table | Rows (prod) | Loses | Gains |
|---|---|---|---|
| `model_info` | 132 | `type` ENUM, `model_base` ENUM | `model_type_id` NOT NULL DEFAULT 1 |
| `embeddings` | 1,072 | `type` ENUM, `model_base` ENUM | `model_type_id` NOT NULL DEFAULT 1 |
| `embedding_aliases` | 17 | `type` ENUM, `model_base` ENUM | `model_type_id` DEFAULT NULL (NULL = every architecture) |
| `lora_info` | ~39,200 | `base_model` varchar(255) | `model_type_id` DEFAULT NULL (NULL = never labelled; CHANGE, section 12 B-5) |
| `lora_requests` | ~38,500 | `base_model` varchar(100), `architecture` varchar(32) | `model_type_id` DEFAULT NULL (38,290 CivitAI requests have none: their base model is in `civitai_model_info`) |

Nine columns go, five come. The new column, the same on all five tables but for its default (NULL on
`lora_info`, `lora_requests` and `embedding_aliases`; 1 on `model_info` and `embeddings`):

```sql
`model_type_id` smallint(5) unsigned NOT NULL DEFAULT 1 COMMENT 'This row''s entry in model_types (1 = Unknown)',
CONSTRAINT `fk_<table>_model_type` FOREIGN KEY (`model_type_id`) REFERENCES `model_types` (`id`)
```

**Why a default of 1 and not a bare NOT NULL.** The bot that is running when the column appears does
not know it. Its saves are `INSERT … ON DUPLICATE KEY UPDATE` over the columns it maps
(`FoxDB.SaveObjectAsync`), and an insert that leaves out a NOT NULL column with no default fails.
With the default its new rows are simply Unknown until the switch.

**`embedding_aliases`.** The unique key `uk_alias_family (alias, type, model_base)` becomes
`(alias, model_type_id)`. The scope an alias has today is kept (`FoxEmbeddings.Resolve`,
`FoxEmbeddings.cs:281-304`): NULL = every architecture; a general row = every variant of that
architecture; a variant row = that variant only. Today's columns can also say one thing the new
column cannot: `(type, 'UNKNOWN')`, an alias only for checkpoints of that type whose base is
unknown. Prod has none (its 17 are SDXL with no base 6, ILLUSTRIOUS 4, NOOBAI 4, PONY 3); the
cutover stops if it finds one.

**What `architecture` was.** The word the bot's own file detector gave an upload (prod: SDXL 207,
Anima 10, H3 4, LTX 3, SD 1.5 1, ZImage 1, Unknown 1). The same word was written into `base_model`
at the same moment, where the uploader or CivitAI could then correct it. The detector is deleted
(section 5.6), so the column has no writer and no reader.

**Left alone**

| Thing | Why |
|---|---|
| `civitai_model_info.base_model` | Our copy of CivitAI's own record. It is translated through `model_types.name` when a LoRA or model is imported. |
| `lora_edits` | 6,115 history rows with `parameter = 'base_model'` and old and new text stay as history. New edits are recorded as `model_type_id` with ids. |
| `queue_video_settings.engine` ENUM('LTX','H3') | The video engine a job ran on; it is read into `ModelType` by its wire word, without case (section 11, B15). |
| `lora_servers.install_base_dirs` ('moss' on Sucrose) | Holds folder names; the derived folder function produces exactly today's strings. |
| `user_lora_block_rules.rule` | One prod rule names a base model (`base:sd_1.5`). Rules are matched on the folded `name`, and "SD 1.5" keeps its name. |

Nothing else in the schema refers to the nine columns: no view, trigger, generated column or index
(checked in `sql/` and in every SQL string in the bot).

---

## 5. The bot: model types

### 5.0 THE ONE ENUM [TO DO]

**Searched for:** every type in the bot that names an architecture. **Found:** `FoxModel.ModelType`
(`cs/FoxModel.cs:236-245`, existed before this work; stored by name in `model_types.type` and carried by
name in `/model` callback data) and `ModelFamily` (`cs/FoxBurrowWords.cs:24`, ADDED by the first build,
269 uses in 23 files). They are the same idea written twice, joined by two switches
(`FoxModelTypes.FamilyOf` `:388`, `TypeOf` `:402`).

**Design: `ModelFamily` is deleted from the bot. `FoxModel.ModelType` is the architecture, everywhere.**

- Its members are the engine's `ModelFamily` members, in the engine's order, plus one the engine has no
  use for (`OTHER`, a catalogue label meaning "known to be something else"), last:

  | # | Bot `ModelType` | Engine `ModelFamily` | Wire word | Runs here | Notes |
  |---|---|---|---|---|---|
  | 0 | `UNKNOWN` | `Unknown` | `unknown` (never written to the wire or a cache in place of "none") | | |
  | 1 | `SDXL` | `SDXL` | `sdxl` | image | |
  | 2 | `SD15` | `SD15` | `sd15` | image (traits registered; no pipeline ships) | |
  | 3 | `ZIMG` | `ZImage` | `zimage` | image | |
  | 4 | `FLUX2` | `Flux2` | `flux2` | image | no LoRA loader |
  | 5 | `ANIMA` | `Anima` | `anima` | image | |
  | 6 | `LTX` | `LTX` | `ltx` | video | |
  | 7 | `H3` | `MinimaxH3` | `h3` | video | |
  | 8 | `MOSS` | `Moss` | `moss` | image | |
  | 9 | `SD2` | `SD2` | `sd2` | no | new in the engine |
  | 10 | `FLUX` | `Flux1` | `flux1` | no | new in the engine; Chroma is a variant of it (section 16.2) |
  | 11 | `QWEN` | `Qwen` | `qwen` | no | new in the engine |
  | 12 | `HIDREAM` | `HiDream` | `hidream` | no | new in the engine |
  | 13 | `WAN` | `Wan` | `wan` | no | back in the engine as a LABEL only (section 16.1) |
  | 14 | `HUNYUAN` | `HunyuanVideo` | `hunyuan_video` | no | new in the engine |
  | 15 | `SD3` | `SD3` | `sd3` | no | new on both sides |
  | 16 | `HUNYUAN_DIT` | `HunyuanDiT` | `hunyuan_dit` | no | new on both sides |
  | 17 | `AURAFLOW` | `AuraFlow` | `auraflow` | no | new on both sides |
  | 18 | `LUMINA` | `Lumina2` | `lumina2` | no | new on both sides |
  | 19 | `PIXART` | `PixArt` | `pixart` | no | new on both sides |
  | 20 | `MOCHI` | `Mochi` | `mochi` | no | new on both sides |
  | 21 | `OTHER` | (none) | (none) | no | bot only |

  `CHROMA` leaves `ModelType` and becomes `ModelBase.CHROMA` under `FLUX` (section 16.2). The bot's
  members keep the spellings the database and the frozen callback data already hold; the engine's keep
  theirs (541 uses in 69 files); the wire word is the join (section 16.3).
- The order of `ModelType` changes. FoxDB stores enums by name (`FoxDB.cs:1073-1077`) and the code has
  no numeric cast of it (searched: none), so nothing depends on the order.
- **ONE table holds everything that was a switch.** `FoxModelTypes.Architectures`: one row per
  `ModelType` with `{ WireWord, Lane, IsVideo, LoraFolder, RunsHere, Registered, Listed, PerCheckpoint }`
  (`RunsHere`: the engine has a pipeline; `Registered`: a reported checkpoint is recorded and has a
  `/model` page; `Listed`: it is also listed for generation; `PerCheckpoint`: a model per checkpoint). Every one of the
  following reads it and is otherwise deleted (section 11, B1-B12): `FamilyOf`, `TypeOf`, `ToWire`,
  `ParseFamily`, `RoutingFamily`, `IsVideo`, `LoraFolder`'s family arm, `Detectable`,
  `Capability.BuildWords`'s two family lists, `FoxVideoEngine.Allowed`, `ClassifyInventoryKind`'s
  `Listed` set.
- Hires and training are NOT columns: a burrow says them. `Capability.Parse` knows the SHAPE
  `<word>_hires` / `<word>_train` for every image architecture that runs here; whether a burrow has
  the capability is what its welcome says (7.1). The trainer offers what `model_types.trainable` marks.

### 5.1 `cs/FoxModelTypes.cs` [DONE, CHANGES]

| Member (line) | Status | What it is, and what changes |
|---|---|---|
| `FoxModelType` | [DONE] | A row of the table. |
| `LoadAsync` `:100`, `Build` `:149`, `RequireEnumAsync` `:167` | [DONE, CHANGES] | Loads the table; checks the two ENUM lists against `ModelType`/`ModelBase` as sets; checks one general row per architecture. CHANGE (audit B-15): a row deleted in the database is dropped at the next load; only rows learned since the last load are carried over. |
| `All` `:206`, `Unknown` `:209`, `ById` `:212`, `RealById` `:216`, `GeneralOf` `:225` | [DONE] | Lookups. |
| `ResolveAsync` `:231`, `Known` `:263`, `ResolveOrLearnAsync` `:288`, `Adopt` `:338` | [DONE, CHANGES] | CHANGE (audit B-15): a name longer than the column is refused without a query; a learned row is inserted VISIBLE (owner's rule) and that is stated in its `note`. |
| `InferType` `:359` | [DONE, CHANGES] | The type a learned row gets. CHANGE: it is the ONLY copy. The two SQL copies go (section 11, B13): the SQL fill no longer learns rows; the bot learns them at its first start after the cutover, through this function. The prefixes are matched on a word boundary, so "Wander…" is not WAN (audit B-14). |
| `FamilyOf` `:388`, `TypeOf` `:402` | [REMOVE] | One enum: nothing to bridge. |
| `RoutingFamily` `:421` | [DONE, CHANGES] | Becomes `LaneOf(ModelType)`: the `Lane` column of the one table (ZIMG, ANIMA, MOSS, SD15 their own; every other type SDXL, exactly today's answer). |
| `IsVideo` `:431` | [DONE, CHANGES] | The `IsVideo` column: H3, LTX, WAN, HUNYUAN, MOCHI. |
| `LoraFolder` `:438` | [DONE, CHANGES] | The folder column; SDXL's four variant folders stay a switch on `ModelBase`, which is what they are. New types get `other`. |
| `Detectable` `:467` | [REMOVE] | Section 6: not needed once an engine says what it finds. |
| `EffectiveType` `:480`, `NoteDisagreement` `:525`, `Compatible` `:540`, `Comparable` `:552` | [DONE, CHANGES] | Section 6. |

`LoraFolder` reproduces the old `FoxLORAs.GetBaseModelSubdir`; the rehearsal compared them for prod's 39
spellings (two differ, both corrections: "Illustriou" and "Illustrious XL" now give `sdxl/illustrious`).

Line numbers in 5.2-5.4 are those of the code BEFORE the first build (bot `82027285`), where each change
was made; all of it is built. What this rewrite changes in these files is in sections 11 and 12.

### 5.2 `cs/FoxModel.cs` [DONE]

| Lines | Change |
|---|---|
| 228-243 | `ModelType` is the list of section 5.0 (CHANGE: reordered to the engine's order, CHROMA moved to `ModelBase`, six members added); `ModelBase` gains the new values. No existing name changes, so `/model` callback data, which carries a type's name, keeps working, and FoxDB stores enums by name (`FoxDB.cs:1073-1077`). |
| 41-42, 62-63, 84, 89 | `[DbColumn("type")] _type` and `[DbColumn("model_base")] _modelBase` become one `[DbColumn("model_type_id")]`, starting at `FoxModelTypes.Unknown.Id`; `Type` and `Base` read through the row. |
| 481-537 | `GetModelTypeForBaseModel`, `IsVideoBaseModel`, `MapCivitaiBaseModel`: deleted. |
| 567-582 | `LookupCivitaiAsync` resolves CivitAI's `baseModel` with `ResolveOrLearnAsync`, and still only fills a model that is Unknown. |
| 661-773 | `RegisterFromBurrowInventory`: a burrow's type sets the type's general row when the model is Unknown; the "burrow says X, database says Y" warning stays. |
| 850-860 | The reload from the database. Today "a burrow's classification is kept unless the row has one", because a burrow's type is set in memory only (741-748 never write an existing row). The same rule on ids: a database row on Unknown leaves the in-memory row as it is; any other database row replaces it. Taking the database id unconditionally would turn a burrow-typed Anima checkpoint back to Unknown at the first settings reload and send its jobs to the SDXL lane. |
| 98-113 | `MaxDimension`, `MaxNativePixels`: unchanged, they read `Type`. |

### 5.3 `cs/FoxLORAs.cs` [DONE]

| Lines | Change |
|---|---|
| 226, 231-232 | `BaseModel` (text) becomes `[DbColumn("model_type_id")]` and `ModelType` (the row); `BaseKey` is the folded `ModelType.Name`. A new `LoraInfo` starts on Unknown (1361; also `CmdAdminLoras.cs:1083`). |
| 459, 1571-1573 | The CivitAI backfill sets the type with `ResolveOrLearnAsync` when the LoRA's is Unknown and no person edited it. |
| 1244 | "Needs metadata" tests NULL (never labelled), as before the first build (CHANGE, B-5). |
| 1366 | A new catalogue row takes the resolved row. |
| 1380-1430 | `GetBaseModelSubdir`: deleted; callers use `LoraFolder`. |
| 1469-1471 | `CuratedByPeopleAsync` looks in `lora_edits` for a person's edit of `base_model` to decide whether CivitAI may overwrite it. The list gains `'model_type_id'` beside `'base_model'`; without it the bot would start overwriting hand corrections. |
| 1741-1746, 1755-1790 | `H3BaseModel` and `H3DefaultWeight`: deleted. `KeepH3LoraTags` keeps a tag when the LoRA's `EffectiveType` is H3 and writes `DefaultTagWeight(lora)` (CHANGE, section 11 B20). |
| 2023-2038 | The random LoRA picker's own copy of the compatibility check becomes `Compatible`. |
| 3179, 3218 | `FoxLoraNames.Candidates` is given the row. |
| 290 (`SaveAsync`) | The audit records `model_type_id` old and new ids for people's edits. |

### 5.4 Other files [DONE]

| File | Lines | Change |
|---|---|---|
| `cs/FoxMain.cs` | after 472 | `FoxModelTypes.LoadAsync()` runs right after the settings load and before the Telegram connection, so a mismatched enum stops the bot at once. Everything that reads the tables starts later (`FoxModel.Initialize` at 561, then embeddings, the web server, LoRAs, workers, cron). |
| `cs/FoxGenerate.cs` | 2365-2415 | The prompt's compatibility check uses `Compatible`. The refusal's text and its `details` payload are unchanged: the type's enum name, or the base model's shown name for a video LoRA (2386, 2396, 2400-2414). |
| `cs/FoxGenerate.cs` | 76 | The sampler's architecture from the lane (`LaneOf`, section 5.1). |
| `cs/FoxGenerate.cs` | 74, 313-317, 345-347, 1850, 2374, 2882 | Unchanged logic; they read `model.Type`. |
| `cs/PromptAssist/Image.cs` | 398, 418 | Both keep their own rules (section 6); only where the type comes from changes. |
| `cs/FoxLoraNames.cs` | 267-277 | `BaseModelSuffix(string)`: deleted; `Candidates` takes the row and uses `lora_suffix` (FB when empty, as today). |
| `cs/FoxLORAs.Tags.cs` | 220 | The base term's spelling is the row's shown name. |
| `cs/FoxLoraBlockRules.cs` | 82, 263, 380 | Unchanged; `BaseKey` now comes from the row. |
| `cs/FoxEmbeddings.cs` | 31-47, 117, 171-265, 281-304, 495 | Rows read `model_type_id`. An embedding fits a checkpoint when their rows' TYPES are equal, as today (never when their ids are). The alias scope is as in section 4. The loader's guard against two rows of one alias with the same scope (259-265) is kept, on ids; a scope that is an alias row or a learned row is refused at load. The resolve cache's key carries the checkpoint's row id. |
| `cs/FoxLoraTraining.cs` | 735-738, 846, 873, 2010-2013 | `GroupOf` and the `{ "sdxl", "anima" }` lists come from the trainable rows (CHANGE: section 11 B10). |
| `cs/FoxLoraTraining.Spread.cs` | 605-714 | `TrainedLoraModelTypesAsync`, `_trainedTypes`: a trained LoRA's type is its job's stored architecture (one enum; the stored word read through the table). |
| `cs/FoxLoraTraining.Publish.cs` | 186, 221-229, 295 | A LoRA trained here is classified by nobody: its type is its job's family's general row. The insert writes `model_type_id`; the folder from `LoraFolder`. |
| `cs/CivitAI/FoxCivitaiRequest.cs` | 291, 409, 516 | 409 and 516 read `model_type_id`; `UploadInfo` fills the CivitAI-shaped item's `BaseModel` from the row's name. 291 has only CivitAI's text: `Candidates` is given `Resolve(text)`. |
| `cs/CivitAI/FoxCivitai.cs` | 358, 534-1928 | Unchanged: `civitai_model_info.base_model` stays CivitAI's text. |
| `cs/commands/CmdAdminLoras.cs` | 970, 1048, 1083-1090 | Folder from `LoraFolder`; a new catalogue row takes the resolved row; 970 uses the upload inspection for the hash only and follows its changed result. |
| `cs/commands/CmdModels.cs` | 21-28, 623-660 | The labels come from the general rows' shown names. Which types the menu offers stays a list of types in code: that is behaviour, not description. |
| `cs/web/FoxWebLoras.cs` | 764 | `CopyToServerAsync`: folder from `LoraFolder`. |
| `cs/LLM/functions/SearchLORAs.cs` | 130, 183 | Search text is the row's shown name. |
| `cs/LLM/FoxLLMLoraMetadata.cs` | 246 | [REMOVE the change] The first build rebuilt the prompt's "must not contain" words from the table; that changed the prompt for every architecture name that is also a subject word ("Anima", "Chroma"). The literal list is restored: it is prompt wording, not a list of what exists (section 12, B-8). |
| `lang/Strings*.resx` | `Models.TypeSD15` | Kept: the "obsolete" label is translated. |

Not changed, checked: `FoxLoraDownloadHeader.cs` (kohya's metadata vocabulary inside a file),
`FoxFreeLimits.cs:102`, `FoxLoraServer.cs`.

### 5.5 Where a new row or a new id comes from [DONE]

| Event | What happens |
|---|---|
| A LoRA or checkpoint is linked to CivitAI | `ResolveOrLearnAsync(CivitAI's baseModel)`. |
| A burrow reports a new checkpoint | The general row of the family it reports. |
| An upload | The architecture a burrow gives for its header (section 5.6); the uploader may then pick any row. |
| A LoRA trained here | Its training job's family's general row. |
| A person edits a LoRA | Any real row, from the dropdown. |

### 5.6 Uploads: a burrow classifies the header [DONE, CHANGES]

The bot's own C# detector (`FoxLoraUploadValidation.cs`, old lines 226-248) is deleted [DONE]; the
header is sent to a burrow before the archive import [DONE]; an upload no burrow can answer waits in the
persisted `Retry` state and is retried when a burrow connects [DONE].

| Change (audit B-12) | Where |
|---|---|
| A burrow's HTTP 400 about a header is the burrow's verdict on THAT header only when its `classifier_revision` is the fleet's highest; a 400 from a lower one is "try the next burrow", never `Invalid`. | `FoxBurrowWorker.ClassifyHeaderAsync`, `FoxLoraUploads.cs` ~530 |
| The message stored when every burrow failed says so ("no burrow could answer"), and is not the "no burrow is online" text. The retry query selects on the upload's STATE and a reason enum column value, not on `last_error` text. | `FoxLoraUploads.RetryUnclassifiedAsync` |
| The validator slot is released before the HTTP calls; a retry reads and hashes the file again (AS BUILT: the hash is written with the classification and is the retry's marker; keeping it apart needs a column, not added). | `FoxLoraUploads.cs` |
| The answer is an architecture for EVERY LoRA now (section 9.3), so the uploader is asked to pick only when the burrow found none. | same |

---

## 6. LoRA compatibility [DONE, CHANGES]

**The catalogue is not altered by detection.** A LoRA's `model_type_id` is its label. It changes when a
person edits it, or when CivitAI fills one that has never been labelled (audit B-5: "never labelled" is
no longer the same thing as the label `Unknown`; see section 12).

**What the bot keeps.** Each burrow's inventory carries, for every LoRA it holds, the architecture the
engine found in the file (`arch`). The bot keeps it in memory with that burrow's inventory
(`FoxBurrowWorker.LoraFindings`), replaced when the inventory is, kept as last known while the burrow is
offline. It is not written to the database. CHANGES (audit B-13): a `removed` delta removes the finding;
the map is published once per inventory cycle, not once per page; a delta that arrives during a cycle is
applied to the cycle's map as well. AS BUILT `LoraFindings` asks each burrow's own hash → finding map (one
dictionary lookup per burrow per LoRA); the one fleet-wide index was not built, and with four burrows is not needed.

**What an engine says, by its `classifier_revision`** (sent in `welcome`):

| Engine | `arch` present | `arch` absent |
|---|---|---|
| revision ≥ 13 (this design; `FoxBurrowWorker.FoundRevision`) | a test found that architecture: BELIEVED | no test knows the file, OR the file still waits to be read again by this classifier (9.4): nothing is known |
| no revision (today's engines) | believed only if it is not `sdxl` (that engine's default stamp) and the label is one of the eight architectures that engine has tests for, or Unknown/Other | nothing is known |

So there is no `arch_found` field: with the default stamp gone, "present" means "found". [REMOVE]
`arch_found` from the wire, the cache and the bot (it was added by the first build, never shipped
beyond glucose).

**`EffectiveType(lora)`**, in this order:

| # | Condition | Answer |
|---|---|---|
| 1 | Revision ≥ 13 burrows hold the file and agree | that architecture |
| 2 | They disagree | the label; logged once as an error |
| 3 | Only older engines hold it and their findings pass the rule above and agree | that architecture |
| 4 | Anything else | the label's type |

Row 3 and the old-engine row of the table above are deleted from the bot when every burrow runs
revision ≥ 13. (12 is not used: glucose's uncommitted interim build of 2026-12-14 sent it and wrote
it into its cache with another meaning; rows of 12 are read again like any older row.)

Kolors cannot be told from SDXL in a LoRA. Nothing special is done: the engine says `sdxl`, the file
fits SDXL models and no others, and its card keeps the label a person or CivitAI gave it.

**The three rules that use it** [DONE]: `Compatible(lora, checkpointType)` (video never fits a picture
model; UNKNOWN or OTHER on either side passes; else equal types), used by the prompt check and the
random LoRA picker; Prompt Assist's two rules as before.

**Measured.** With today's engines the rule changes the check for 62 prod LoRAs, 59 correctly. With
revision 13 on a burrow every file in section 17's samples gets its real architecture: on the library
host's 1,877 off-label files, 483 Anima, 95 MOSS, 1,060 SD 1.5, 26 Z-Image and 4 LTX stay as they are,
and 197 Flux.1, 7 Z-Image (kohya), 4 Wan and 1 Qwen stop being `sdxl`, `ltx` or `anima`.

---

## 7. The bot: typed engine words [DONE, CHANGES]

The wire does not change. In the bot each word is turned into a typed value where it is read from the
wire and back into its word where it is written. In between, no architecture, capability, job kind or
model group is a string.

### 7.1 The types (`cs/FoxBurrowWords.cs`)

| Type | Status | What it is |
|---|---|---|
| `ModelFamily` (enum, `:24`) | [REMOVE] | Section 5.0. Every `ModelFamily` below and in the code becomes `FoxModel.ModelType`. |
| `AdvertisedJobKind` (enum, `:38`) | [DONE] | The nine kinds of work a burrow advertises under `job_kinds`. |
| `CapabilityUse` (enum, `:55`), `Capability` (struct, `:77`) | [DONE, CHANGES] | What a card may do and the lanes slots are counted in: an architecture and a use. CHANGE: `BuildWords` (`:105-141`) loses its two hand lists of families (hires: six; train: two). A word `<w>_hires` or `<w>_train` parses when `<w>` is an architecture's wire word; whether a burrow HAS the capability is what its welcome says, as it always was. `OfFamily` [REMOVE] (no caller). |
| `ModelGroupPart` (enum, `:165`), `ModelGroup` (struct, `:179`) | [DONE, CHANGES] | The groups a burrow lists its models under. `OfFamily` [REMOVE] (no caller). |
| `FoxBurrowWords.ToWire(ModelFamily)` `:254`, `ParseFamily` `:268` | [REMOVE] | The wire word is a column of the one table (5.0): `FoxModelTypes.WireWord(type)`, `FoxModelTypes.FromWire(word)`. |
| `DisplayName` `:282` | [DONE, CHANGES] | `GeneralOf(type).Shown`. It changed two texts the first build did not declare ("SD1.5" → "SD 1.5", "Flux 2" → "Flux.2" in `/sampler`); they are declared in section 15. |
| `IsRetired` `:290` | [DONE, CHANGES] | Only `wan_components` remains (an old engine's empty group). `wan` is an architecture's word again. |
| `ToWire(AdvertisedJobKind)` `:295`, `ParseJobKind` `:310` | [DONE] | |
| A claim's `kind` (`generate`, `img2img`, `upscale`, `bgremove`, `embed`, `train`), written at `FoxBurrowWorker.cs:6499-6705` and tested at `:507` | [TO DO] (audit B-3) | The engine parses these into its `JobKind` enum (`job.hpp:45`). The bot gets the same enum, `ClaimKind`, same members, with one `ToWire`; the header comment of `FoxBurrowWords.cs:8-10`, which claims no word is a string elsewhere, becomes true. |
| `pixel_limits` keys (`FoxBurrowWorker.cs:2958-2959`) | [TO DO] (audit B-3) | They are `AdvertisedJobKind` words: read through `ParseJobKind`. |

**An inventory entry's `kind`** is parsed once (`ClassifyInventoryKind`, `FoxBurrowWorker.cs:3866`)
[DONE, CHANGES]: its `Listed` set (SDXL, ZIMG, ANIMA, MOSS) is the "runs here, image, offered in the
menu" fact and comes from the one table, not from a literal.

### 7.2 A word the bot does not know [DONE]

The engine can advertise a capability, lane or group whose word fits none of the shapes. `Parse`
then gives no value. The bot logs the word once per burrow as an error and keeps the raw word in a
separate list on the burrow's snapshot, used only to show it on the stats page and in the log line
that prints a burrow's lanes (`FoxDispatchStats.cs:342`, `FoxBurrowWorker.cs:6918`). No decision is
made on it. Today an unknown word sits silently in the same set as the known ones.

### 7.3 Places where a string is two things at once (a rewrite, not a change of type) [DONE]

- **`MaxConcurrentForKind(string kind)`** (`FoxBurrowWorker.cs:484-492`) is given a lane's key by
  some callers and a job kind or capability by others. It becomes two functions, one per meaning.
- **`MapCapToBurrowEndpoint`** (`:349-357`) answers `"generate"` for sdxl, zimage and sd15 and hands
  any other capability straight back; `BurrowAccountingBucket` then only asks whether it is `tag`.
  The pair becomes one function from a `Capability` to the two buckets there are.
- **`ResidentModels`** (`:6860-6866`) holds checkpoint names and family words in one set. It becomes
  two sets, and `Tier` and `WarmKey` ask the right one.
- **`ModelsByKind`** (`FoxBurrowLedger.cs:139-141`, "job-kind / family") is keyed by `ModelGroup`.
- **`FoxPlacement.Needs.Family`** (`FoxPlacement.cs:93-137`) is a capability, not a family: it is
  `upscale`, `bgremove` or `embed` for those jobs. It is typed `Capability`.
- **The four per-architecture checkpoint lists** (`AvailableSDXLModels`, `AvailableZImageModels`,
  `AvailableAnimaModels`, `AvailableMossModels`: 47 occurrences on 31 lines in `FoxBurrowWorker.cs`,
  `FoxQueue.cs`, `FoxCacheMapPolicy.cs`) become one dictionary keyed by `ModelType`, with the four
  sets of locals that fill them.

### 7.4 The model check in placement: fixed and made one [DONE]

`FoxPlacement.LackOn` (155-169), repeated in `FoxQueue.Dispatch.cs:760-811`, asks two things in a
row:

1. `burrow.HasModel(needs.ModelGroup, needs.Model)`: is the model in the burrow's list for this
   group? For a video the group is real (`ltx_checkpoints`, `h3_checkpoints`) and this is the check.
   For a picture the "group" is the bare family word, which no burrow lists, and a missing list is
   taken as "no restriction", so the call always answers yes (`FoxBurrowLedger.cs:249-252`; the code
   says so itself at `FoxQueue.Dispatch.cs:765-768`).
2. `FoxModel.IsServedBy` (pictures only, `FoxModel.cs:187-201`): does the burrow hold this model's
   own file, by hash? This is the check that decides for pictures.

So pictures are checked correctly today, by the second call; the first is idle for them. It is
fixed, not carried over (owner, 2026-12-14). One function, `BurrowSnapshot.HoldsModelFor(needs)`,
with each kind of job's rule written out once:

| Job | Rule |
|---|---|
| a picture, an edit | `FoxModel.IsServedBy` |
| a video | the checkpoint is in the engine's checkpoint group |
| an upscale, a tag, a background removal | no model to hold |

`HasModel` no longer treats a missing list as yes: asked for a group the burrow does not list it
answers no, and no caller asks about a group that does not exist (`FoxCacheMapPolicy.cs:322` asks
about `"sdxl"` in the same idle way and goes too). Both copies call the one function. For pictures
and videos the outcome is the same as today. Two cases are read when the code is written, because
today they also pass through the idle call: an image `EMBED` (checked separately by its encoder,
`FoxPlacement.cs:171-177`) and a text `EMBED`, whose comment says its embedder "is its Model,
checked above" although the idle call checks nothing (`FoxLLMTextEmbeddings.cs:81` has a real check
against `text_embedders`).

### 7.5 Where the words are read and written (the only places they remain) [DONE]

- Read: the `welcome`, `status_update` and inventory parsers in `FoxBurrowWorker.cs` (2990-3009 job
  kinds; 3040 pixel limits by capability; 3340-3346 loaded models; 3637-3676 and 3988-4016
  inventory kinds; 3770-3800 LoRA entries; 6894 capabilities).
- Written: the claim and submit builders in `FoxBurrowWorker.cs`; the trainer's request
  (`FoxLoraTraining.cs:2010`, `FoxLoraTraining.Run.cs:130`); `FoxWebStats.cs`, where a lane's word
  is shown.
- Stored text that holds a word is parsed where it is read: a training job's `Settings.Family`, and
  `queue_video_settings.engine`.
- `"TrainingPriceRate." + family` (`FoxLoraTrainingPrice.cs:48, 90`) builds a SETTINGS KEY from the
  family's word. It is built from the family's wire word, so the existing settings rows still match.

Not part of this: the names of wire messages (`welcome`, `inventory`, `job_event`, …). They are the
protocol's message types, switched on in one place, and are none of the four vocabularies.

### 7.6 Files [DONE]

| File | What changes |
|---|---|
| `cs/FoxBurrowWords.cs` | The enums and two structs of 7.1 (no architecture enum of its own), with `Parse` and `ToWire` for each. |
| `cs/FoxQueue.cs` | `GetBurrowCapabilityForType/ForTask/For` return `Capability?`; `TaskUsesCapability(t, Capability)` (4944-4972); `RequiredJobKind` returns `AdvertisedJobKind`; 1293-1305 `genCap`/`hiresCap`; 4894-4914 `BurrowFamilyForModelType` and `BurrowFamilyDisplayName` deleted (moved to `FoxModelTypes`); 5192-5201 lane lookups. |
| `cs/FoxBurrowWorker.cs` | `CanRunJobKind(AdvertisedJobKind)`; `HasModel(ModelGroup, …)`; `IsBurrowModelAvailable` (1665); the functions of 7.3; `GetSamplersForFamily(ModelType)`; `UnetResidentGpuCount(ModelType, …)`; `MaxPixelsByCapability` and `Capabilities` typed; `ModelsAvailable` keyed by `ModelGroup`; the nine `JobKind…` bools become one set; the two inventory `switch` copies become one function; the LoRA `arch` kept (section 6). |
| `cs/FoxBurrowLedger.cs` | `Lanes`, `StructuralCaps`, `SlotGroup.Caps`, `JobKinds`, `ModelsByKind`, `SamplersByFamily`, `MaxPixelsByCapability`, `VideoKinds`, the drain-family set: keyed by the types. `HasModel`, `HasSampler`, `OffersSamplerExplicitly`, `WarmKey`, `Tier`, `FreeSlotsForCap`, `CanRunKind` take them. `HoldsModelFor` (7.4). |
| `cs/IWorker.cs` (27-31), `cs/FoxWorker.cs` (58, 321) | `HasModel`, `CanRunJobKind`, `FitsPixelLimit(jobKind, pixels, capability)`, `MaxConcurrentForKind`, `IsBurrowJobKindAvailable`, `IsBurrowModelAvailable`, `Capabilities`. (`FoxBurrowWorker` is the only worker class.) |
| `cs/FoxPlacement.cs` | `Needs.Family`, `Needs.Lane`, `Needs.Kind`, `Needs.ModelGroup` typed (93-140); `LackOn` (155-190); 414-444. |
| `cs/FoxQueue.Dispatch.cs` | 425, 589, 760-811, 860-924, 948, 1061, 1121. |
| `cs/FoxDispatchStats.cs` | Lane and family keys (117-120, 342, 444-449). |
| `cs/FoxCacheMapPolicy.cs` | 207-210, 293-349. |
| `cs/FoxSampler.cs` | `GetAvailableFor(ModelType)` (230). |
| `cs/FoxVideoEngine.cs` | The `Ltx`/`H3` string constants become `ModelType.LTX`/`H3`; `Allowed`, `Default`, `Normalize`, `IsValid`, `EngineForModel`, `CheckpointsKeyFor` typed. |
| `cs/FoxVideoPriceCalc.cs`, `cs/FoxVideoSettings.cs` | Their own `Engine { Ltx, H3 }` and `VideoEngineKind` enums are gone; they take `ModelType`. |
| `cs/FoxLoraTraining.cs`, `.Run.cs`, `.Spread.cs`, `cs/FoxLoraTrainingPrice.cs` | The trainer's family; `GroupOf`; `CanTrain` (`family + "_train"`, 712); `CanMask` (731); `ModelsOf`. |
| `cs/web/FoxWebGenerate.cs` (38-44), `cs/commands/CmdGenerate.cs` (39), `cs/FoxGenerate.cs` (76) | The sampler family; the web copy of the switch is deleted. |
| `cs/commands/CmdBGRemove.cs` (17, 61), `cs/commands/CmdImageActions.cs` (193, 248) | `IsBurrowJobKindAvailable(AdvertisedJobKind.…)`. |
| `cs/LLM/FoxLLMTextEmbeddings.cs` (81) | `HasModel(ModelGroup TextEmbedders, …)`. |
| `cs/web/FoxWebStats.cs` | Lanes and capabilities are sent to the page as their words, from the types. |

This is the largest part of the bot's work and all of it is dispatch code. Apart from 7.4 it changes
no behaviour: every comparison that was made on two strings is made on two typed values.

---

## 8. The web API and the website [DONE, CHANGES]

Written from the code (`FoxWebLoras.cs` read in full, and the other modules' functions), not from
the API docs.

### 8.1 New

**`ModelTypes:List`** (no login; REST `GET /api/modeltypes/list`), in a new
`cs/web/FoxWebModelTypes.cs`. It returns every real, non-hidden row in order:

`{ Id, Name, DisplayName, Description, Type, ModelBase, Family, IsVideo, Supported, Trainable,
LoraWeight, SortOrder }`

`DisplayName` is the shown name. `Family` is the architecture's wire word. `Supported` means some
burrow advertises that architecture's capability (CHANGE: it was a code list). `IncludeHidden: true` (ADMIN) adds hidden rows and each
row's `Note`; `Note` is sent to nobody else.

### 8.2 Changed

| Command | Code | Change |
|---|---|---|
| `Loras:Search` | `FoxWebLoras.cs:76, 113-119` | Filter parameter `ModelType`: a comma list of ids. `BaseModel` (names) is still accepted and resolved through the table, so shared links with `bm=Illustrious` keep working. |
| `Loras:Search` | `:229-231` | Sort key `base_model` sorts by the row's order. |
| `Loras:Search` | `:283` | Each item gains `ModelTypeId` and `DefaultWeight` (CHANGE, B20); `BaseModel` stays, as the shown name. Hidden rows are left out for a caller who is not an admin (CHANGE, B-1). |
| `Loras:Get`, `Update`, `Names`, `Rename`, `RunLlmClean`, `ReorderImages` | `BuildLoraDetail`, `:865` | Gain `ModelTypeId`; `BaseModel` is the shown name. |
| `Loras:BaseModels` | `:807-841` | Counts per table row: `[{ Id, Name, Type, Count }]` in the list's order, not 39 raw strings. |
| `Loras:Update` | `:1004-1008, 1031` | Takes `ModelTypeId`, which must be a real row. Free-text `BaseModel` is refused, with a message naming the new field. |
| `Loras:ResolveCivitai` | `:1085-1091` | Each version gains `ModelTypeId` (resolved, never learned) beside CivitAI's `BaseModel` text. |
| `info:loras` | `FoxWeb.cs:860` | Gains `ModelTypeId`; `BaseModel` is the shown name. |
| `LoraRequests:List` | `FoxWebLoraRequests.cs:101` | Gains `ModelTypeId`; `BaseModel` is the shown name (CivitAI's text for a CivitAI request). |
| `LoraUploads:GetBatch` | `FoxLoraUploads.cs:272` | `BaseModel` and `Architecture` are replaced by `ModelTypeId`. |
| `LoraUploads:Update` | `FoxLoraUploads.cs:853-855` | Takes `ModelTypeId`. |
| `LoraUploads:Submit` | `FoxLoraUploads.cs:900` | "Base model required" means an id that is not Unknown. |
| `Models:List`, `Models:Get` | `FoxWebModels.cs:30, 74` | Gain `ModelTypeId` and `Base`; `Type` is unchanged. |
| `LoraTraining:Options` | `FoxLoraTraining.cs:840-866` | `Families` keys come from the trainable rows; each gains `Name`. |
| `Generate:GetSamplers` | `FoxWebGenerate.cs:38-44` | Same output; the family from the one map. |

### 8.3 Website, tests and tools [DONE; the changes are section 11 B19-B23 and section 12 B-1, B-4]

| File | Change |
|---|---|
| `wwwroot/js/theme.js` | `BASE_MODELS` (15) deleted. It gains the one client module: it fetches `ModelTypes:List` once, then `options(selectedId)`, `name(id)`, `hue(id)` (CHANGE: no `weight(id)`; each LoRA item carries `DefaultWeight` from the server). The hue is by list order, so a type has the same colour on every page. |
| `wwwroot/css/theme.css` | The comment at 11-25 names the removed function. |
| `wwwroot/lora-viewer.html` | `BASE_MODELS` (1485), `baseModelHue` (1203), `baseModelOptions` (1487) deleted; the editor dropdown (1919, 2129), the filter (2495-2530, 2553), the sort option (926), the badges (2508, 2656, 3284) and the URL state (3061, 3078) use ids and the module. |
| `wwwroot/admin/loras.html`, `wwwroot/js/admin-loras.js` | The base model select and sort option (html 32, 36); `BASE_MODELS` and `baseModelOptions` (js 30-46) deleted; filter (162, 633-650), card (205), editor (331, 503). |
| `wwwroot/js/lora-examples.js` | `syntax()` takes the weight from the module (148). |
| `wwwroot/js/lora-upload.js` | The base model becomes a dropdown from the module (371-379, 426); the "SDXL" to "SDXL 1.0" patch goes. |
| `wwwroot/js/admin-lora-requests.js` | Badge and search use the shown name and the module's hue (85, 137, 157). |
| `wwwroot/lora-trainer.html`, `wwwroot/js/lora-trainer.js` | Family options and names built from `LoraTraining:Options` (html 152-153; js 138, 349, 416, 458, 606, 1578, 1901-1904, 2312, 2612). What stays in the script, keyed by the family's word as the API sends it: the per-family training numbers (51-95), the two form sections shown per family (427-428) and the sample CFG (668, 2699). They are the trainer's own settings and layout, not a list of what exists. |
| `wwwroot/js/websocket.js` | `getModelTypes()`; `ModelTypes` added to the read-only command pattern (445); the JSDoc of `searchLoras`, `updateLora`, `getLoraBaseModels`. |
| `src/tests/test_websocket.py` (111-118, 173-177), `src/tests/test_stress.py` (65-68), `tools/lora-upload-check.py`, `tools/lora-upload-audit-check.py`, `tools/lora-upload-race-check.py` | They send `BaseModel` text and assert the old `Loras:BaseModels` shape; updated to ids and the new shape. |
| `docs/web/api/` | `loras.md`, `info.md`, `models.md`, `client-js.md`, `pages.md` rewritten from the code after the change; a new `model-types.md`. |
| `sql/` | `2026-12-14_model_types_1_ahead.sql`, `…_2_cutover.sql` [DONE, CHANGES: section 10]. |

---

## 9. foxburrow

Written with the rest, compiled only after everything is written, then built and tested on glucose
(allowed although it serves prod). The other burrows get it on the owner's order.

### 9.1 The API does not change for a running client [DONE, CHANGES]

- Every existing message, field, word and HTTP call keeps its name, type, meaning and position, and the
  ORDER of every list (capability sets are ordered by wire word). Verified on glucose for `4384215c` and
  confirmed by the audit: the only differences are the removed `wan` sampler list and `wan_components`
  group.
- `tags` stays a word of its own beside `tag`.
- **A LoRA's `arch`.** Today: a family word, or absent. After: the word of the architecture a test found,
  which may be one of the new words (`flux1`, `wan`, …), or absent when no test knows the file. It is
  never a default. Prod's bot does not read `arch` at all (searched `origin/master`: no reader), so a new
  word or an absence cannot affect it.
- The engine's own job gate (`dispatcher.cpp:1159`, `:1715`) refuses a LoRA whose `arch` is set and is
  not the job's family, and lets an unset one through. After: unchanged code, new outcome for two
  groups. (a) A Flux, Wan, Qwen or SD 2 LoRA on an SDXL job is now refused with "arch=flux1 doesn't
  match" instead of being baked as nothing. (b) A file no test knows is unset; it is let through on an
  SDXL or SD 1.5 job only, which is exactly where the old `sdxl` stamp let it through. That one
  condition is added at the two lines.
- Additions only: `classifier_revision` in `welcome`; `POST /api/v1/loras/classify`.
  [REMOVE] `arch_found` (section 6) and `welcome.model_families` (a fourth family list; the bot has no
  use for it: it knows the words from its own table and learns what a burrow runs from its capabilities).
- The configuration file is read as now.

### 9.2 The same types as the bot [DONE, CHANGES]

| Type | Status | Notes |
|---|---|---|
| `ModelFamily` (`model_family.hpp:15`) | [DONE, CHANGES] | Gains the members of section 5.0 in that order. Its header comment ("a family is a coherent generation pipeline … Wan is REMOVED") is rewritten: a member is an ARCHITECTURE; `family_has_pipeline(f)` says whether this daemon runs it. |
| `family_has_pipeline(f)` | [TO DO], no new list | `family_is_image(f) \|\| family_is_video(f)`: the two existing lists (`model_family.hpp:65`, `:75`). |
| `AdvertisedJobKind`, `CapabilityUse`, `Capability`, `ModelGroupPart`, `ModelGroup` (`wire_words.hpp`) | [DONE, CHANGES] | Section 11, E3-E6. |

**Every place that turns a WORD into a family, and what a label-only member does there.** Adding
members widens `family_from_string` (`model_family.hpp:95`). Its 14 callers, each read:

| Caller | Word comes from | Action |
|---|---|---|
| `gpu.cpp:704, 1158, 1236, 1246, 1260, 1777, 2474, 2483, 2565` | the daemon's own residency records | none: only words it wrote itself |
| `component_model.hpp:881`, `model_type.hpp:146` | the daemon's own model references | none |
| `model_registry.cpp:234` (`arch_from_cache`) | the classification cache | none: any architecture is valid there |
| `dispatcher.cpp:2901, 2948` | sampler menu keys from the configuration | require `family_has_pipeline` |
| `http_server.cpp:5601` | a bot's `demand` frame | require `family_has_pipeline`; any other key is skipped as an unknown one is today |
| `wire_words.hpp:289` (`model_group_from_wire`) | configuration and wire | require `family_has_pipeline`: there is no `flux1_checkpoints` group |

Capability words cannot widen: they come from the registered families' own lists (E4).

### 9.3 LoRA detection: every file reported as what it is [REMOVE the "declined" tests; TO DO]

**Searched for** what already recognises a LoRA key: `comfy_lora_key_to_kohya` and its suffix list
(`lora_keys.hpp:40`, `:81`); `lora_module_stems` and `kAdapterSuffixes` (`lora.cpp:1023`, `:1008`);
`canon`, `lora_base`, `find_up` (`ltx_dit.cpp:1375-1400`); `h3_canon`, `h3_lora_base`, `h3_find_up`
(`minimax_h3_dit.cpp:1761-1790`); `stems_of` (`moss_dit.cpp:115`); `build_module_cands`
(`lora.cpp:947`); `zimage_block_lora_targets` (`s3_dit.cpp:51`). **Found:** the classifier
(`model_registry.cpp:395-800`) repeats each loader's spellings by hand as substring tests, and the
loaders repeat each other: `canon` and `h3_canon` are one function with two prefix lists; `lora_base`
and `h3_lora_base`, `find_up` and `h3_find_up` are the same functions; the two suffix lists are one list
written twice.

**Design. One reading of a key, used by the classifier AND the loaders** (`lora_keys.hpp`, extended):

- `kAdapterSuffixes` moves to `lora_keys.hpp` and is THE suffix list; `kSuffixes` (`:81`) is deleted and
  `comfy_lora_key_to_kohya` reads the one list.
- `lora_stem(key)` (the key without its adapter suffix) is what `lora_module_stems` already computes per
  key (`lora.cpp:1026-1029`); it is lifted out and both use it.
- `lora_canon_module(key)`: the stem with a known root removed (`model.diffusion_model.`,
  `diffusion_model.`, `transformer.`, `base_model.model.`, `unet.`, `lora_unet_`, `lycoris_`,
  `lora_transformer_`) and reduced to lower-case letters and digits. This is `canon`/`h3_canon` with the
  union of their prefix lists; both are deleted and the LTX and H3 loaders call it, as do `lora_base` /
  `find_up` in one copy. The principle the header already states (`lora_keys.hpp:26`): "what the registry
  accepts is exactly what the bakers can find".
- `lora_down_width(header entry)`: the input width of a module's down factor (`lora_down`, `lora_A`,
  `hada_w1_b`/`hada_w2_b`), read with the existing `shape_at` (`model_registry.cpp:140`).

**The rule: a test is module NAMES plus WIDTH.** Names alone are what failed (Flux read as LTX, Wan as
Anima, HunyuanDiT as H3). `classify()` keeps its shape (one pass that sets facts, then one ladder); the
LoRA part of the ladder becomes one table of tests in this order, the first that matches wins:

| Architecture | Module names (canonical) | Width / count that must hold | Evidence |
|---|---|---|---|
| SDXL | SD UNet blocks | a second text encoder, OR cross-attention 2048, OR a transformer depth index ≥ 1 | library; all 11 local "default" files |
| SD 1.5 | SD UNet blocks | cross-attention 768, or single text encoder 768 wide | library 1,060 |
| SD 2.x | SD UNet blocks | cross-attention 1024, or text encoder 1024 wide | library 2, Hugging Face 11 |
| (unset) | SD UNet blocks | none of the above (a UNet-only file with no cross-attention and depth 0) | |
| MOSS | `layers.N.proj.{q,k,v,o,qkv,ffn_up_gate,ffn_down}` | 3072 | local 19, library 95 |
| Z-Image | `layers.N.{attention.to_q/k/v/out, attention.qkv, attention.out, feed_forward.wN, adaLN_modulation.0}` | 3840 | library 33 (7 kohya), Hugging Face 21 |
| Lumina 2 | `layers.N.attn.to_*`, `feed_forward.linear_N` | 2304 | Hugging Face 6 |
| HiDream | `double_stream_blocks`, `single_stream_blocks` | 2560 | CivitAI 6, Hugging Face 9 |
| AuraFlow | `double_layers` / `single_layers`; or diffusers joint ≤ 4 + single ≤ 32 with `attn.to_out.0` | 3072 | Hugging Face 3 |
| Hunyuan Video | `double_blocks`/`single_blocks` with `mlp.fc1/fc2`, `mod.linear`, or 20 / 40 blocks | 3072 | CivitAI 8, Hugging Face 5 |
| Flux.2 | `double_blocks`/`single_blocks`, or diffusers with `to_qkv_mlp_proj` / `ff.linear_in` | 4096, 6144, or 3072 with a 9216 MLP | CivitAI 24, Hugging Face 20 |
| Flux.1 (and Chroma) | `double_blocks`/`single_blocks` (19 / 38), or `single_transformer_blocks` | 3072 | library 197, Hugging Face 33 |
| SD3 | `transformer_blocks.N.attn.{to_k,add_k_proj}` | 1536 or 2432 | Hugging Face 12 |
| Qwen | the same names, `img_mlp`/`txt_mlp`/`img_mod`/`txt_mod`, 60 blocks | 3072 | library 1, Hugging Face 21 |
| LTX | `transformer_blocks.N.{attn1,attn2,audio_*,ff.net}` | 4096 (video) / 2048 (audio); 2048 alone for LTX-Video 0.9 | local 10, library 4, Hugging Face 20 |
| Mochi | `transformer_blocks.N.attn1` | 3072 | Hugging Face 3 |
| PixArt | `transformer_blocks.N.attn1/attn2` | 1152 | Hugging Face 3 |
| H3 | `blocks.N.attn.{qkv_proj,out_proj}`, `blocks.N.mlp.fc1/fc2`, `token_refiner`, `adaln_proj` | 5376 (when a width can be read) | local 46 |
| HunyuanDiT | `blocks.N.attnN.{Wqkv,q_proj,kv_proj,out_proj}`, `mlp.fcN` | 1408 | CivitAI 4 |
| Wan | `blocks.N.{self_attn,cross_attn}.{q,k,v,o}`, `ffn.N`; diffusers `blocks.N.attn1/attn2.to_*`, `ffn.net` | (5120, 1536 or 3072; not required) | library 4, local 2, CivitAI 11, Hugging Face 41 |
| Anima | `blocks.N.{self_attn,cross_attn}.{q,k,v,output}_proj`, `mlp.layerN`, `adaln_modulation`; `lora_te_layers_` | (2048; not required: the Anima test stays structural on purpose, `model_registry.cpp:780-795`) | local 194, library 483 |
| (unset) | anything else | | |

Known gap, stated in `docs/LORA_CLASSIFIER.md`: XLabs' Flux format (`…processor.qkv_lora1.down.weight`)
has no adapter suffix the readers know and stays `Unknown` (1 file in 304 Hugging Face samples, none in
the library).

Open cases the tests are written against, a handful of headers each (they are in section 17's files):
a Hunyuan Video diffusers file with attention only (read as Flux.1 by the prototype, 2 files); OmniGen 2
(read as Lumina 2, 3 files); HunyuanImage (read as Wan, 1 file); six `runwayml/stable-diffusion-v1-5`
adapter files with no width. None is in the library. Each either gains a width test or stays unset; none
may be given a wrong family.

**What is deleted from the working tree:** the four flags `wan_kohya_lora`, `flux_lora_keys`,
`qwen_lora_keys`, `zi_kohya_lora` and the "declined on purpose" block (`model_registry.cpp:868-893`),
the `decline_foreign` parameter and its `is_private_lora` test, the `lora_arch_found` field and cache
key, and the old "Wan … declined on purpose" outcome for a Wan LoRA (`:860-866`: a Wan DiT, VAE or text
encoder is still declined; a Wan LoRA is a LoRA of architecture `wan`). The existing "transformer family
with no supported key layout" outcome (`:967-971`) goes too: those files now get their architecture.

**A file stays `ModelKind::LoRA` whatever architecture a test finds in it.** It is listed and
advertised with its `arch`; the bot's rule and the engine's gate refuse it where it does not fit.
Private and trained LoRAs are not special-cased any more. An adapter NO test knows is a LoRA (with no
architecture) only when it is at least an SD family's (a UNet's blocks, a CLIP text encoder): it goes
where the old default let it, an SDXL or SD 1.5 job. Any other unrecognised adapter (a language
model's, a ControlNet's) is `Unknown` and not offered: listed, it would reach a job and do nothing.

**Z-Image in kohya's spelling** [TO DO] (7 library files, musubi's `networks.lora_zimage`:
`lora_unet_layers_N_attention_qkv`, `_attention_out`, `_feed_forward_wN`, with `lora_down`/`lora_up`).
The Z-Image applier (`s3_dit.cpp:81-340`) reads only `<block>.<suffix>.lora_A.weight` /
`.lora_B.weight` for its eight targets (`:51-62`) and SKIPS a block whose keys it does not find, without
an error (`:164-168`). Reporting these files as `zimage` without teaching the applier would give
pictures with no LoRA, silently. So in the same change the applier loses its own reading of a LoRA altogether. For each target it
finds the stem the file uses (three spellings: dotted under `diffusion_model.`, bare dotted, kohya's
`lora_unet_layers_N_…`) and hands that stem and the target's rows (the whole weight, or its third of the
fused `qkv`) to the shared reader, `reconstruct_lora_delta` (`lora.hpp:34`), exactly as the CLIP-G
text encoder's fused `in_proj` is handled (`lora.cpp:1804-1817`). Every adapter type the shared reader
reads therefore applies to Z-Image: low-rank in any spelling, LoHa, LoKr, DoRA, a full diff. It gains
the two native targets (`attention.qkv` whole, `attention.out`). What stays the applier's own is WHEN
a weight may be touched: all of a block's targets or none, and the guards against the block streamer
re-seating a weight mid-apply. Its old fp8 at-output branch, which no load path reached, is gone; a
block that runs from an fp8 weight is refused loudly. A LoRA the applier can take nothing from FAILS
the job (`zimage_lora_has_targets`, which reads stems the same way): never a picture without it.
(My first version of this kept a private reader and said the shared one "cannot express row slices".
That was wrong; the owner asked why, and it was rebuilt.)

**`classifier_revision`** is ONE constant: `inline constexpr int kClassifierRevision = 13`
(`model_registry.hpp`). The cache writes it as text (`cv`), the welcome sends it as a number.
[REMOVE] `kClassifierVersion` the string beside `kLoraClassifierRevision` and
`classifier_version_number()` (`model_registry.cpp:216-224`, `:1012`). Compared as a number, so `9` no
longer sorts after `11`. The two comments that contradicted each other are replaced by one.

### 9.4 The re-read: ONE path, the existing one [REMOVE the pass; TO DO]

**Searched for** how a cached row with an old classification is read again. **Found, all in
`src/model_registry.cpp`:** the cache ladder in `scan_directory` (`:2030-2200`): a row whose `cv` is not
current and that no `untouched_by_N` rule excuses is left not-ready with its hash kept and pushed on
`queue_` (`:2247-2252`); `hasher_loop` (`:2258`) hands it to `process_entry` (`:2585`), which, seeing the
hash, re-reads only the header (`:2660`), classifies, commits under one lock (`:2740-2752`), writes the
cache row (`:2764`) and publishes `ModelReady`; `note_hash_enqueued` / `report_hash_progress`
(`:2445`, `:2465`) count the batch, print progress and, when it drains, run the model gates and publish
ONE `RegistryInventorySettled` (its own comment: "a bulk hashing/reclassification pass just drained",
`:2526`); `prioritize(path)` (`:3085`) moves a file a job needs to the front of `queue_`. The number of
threads is `[server] hasher_threads` (`config.hpp:77`; maltose has 2). `discovery_complete()` means the
WALK is done and does not wait for the queue (`model_registry.hpp:377`), so a long queue blocks no job.

**The one thing the existing path lacks:** an entry on it is `Pending`/`Hashing`, so it is not
advertised until its turn comes. On the library host that would take every LoRA away from every job for
the length of the re-read.

**Design: the existing path, with one mode added.** No pass, no second queue, no pacing, no setting.

1. `ModelEntry` gains `bool classification_stale` (in memory only) and `int classification_revision`
   (the revision its classification was made under; it is what the cache row's `cv` is written from,
   so a stale entry that is renamed or moved keeps a row that is read again).
   **While an entry is stale its `arch` is NOT sent** (`wire_lora_arch`): the old answer may be the old
   default, and a bot of revision ≥ 13 believes any `arch` it is sent. The file itself stays listed
   (owner: still visible by the old data).
2. `scan_directory`: a row with an old `cv` that the ladder does not excuse is restored `Ready` from the
   row exactly as a current row is (same block, `:2143-2190`), marked stale, and pushed on `queue_`
   through the one helper of step 5. It is advertised with its old answer meanwhile.
3. `process_entry` (`:2591`): accepts an entry that is `Pending`, OR `Ready` and stale. For the stale one
   it does not set `Hashing` (the entry stays advertised); everything after is the same code: version
   check, header read, the offset validation (`:2663-2680`, which the removed sibling skipped),
   `classify`, the commit, the cache row, `ModelReady`, the settle. `fail_or_retry` already handles a
   file that vanished or changed.
4. `untouched_by_13` (the ladder's next rung): a cached row stands unread only when it is NOT a LoRA
   and not Unknown. EVERY LoRA row and every Unknown row is read once at this start, whatever it was
   cached as (owner, 2026-12-14: all of them; no rule may leave a LoRA reported by an answer the
   current tests did not give).
4a. **A job that names a stale LoRA has it read first**: both job gates (`dispatcher.cpp`, the SDXL
   identity path and the generic one) treat stale like not-yet-hashed (`prioritize`, then
   `await_ready`, which now waits for "Ready and not stale"); a LoRA still stale when the wait runs
   out is not used by its old answer.
4b. **No event per file** during the re-read unless the file's KIND changed; what every LoRA turned
   out to be reaches the bots in the one inventory sent when the queue drains. When the last file
   that still had to be HASHED is done while headers wait, the settle a drained queue gives is fired
   at once (one counter of such files, `fresh_pending_`), so card gates and bots do not wait hours
   for a new file.
4c. A re-read that hits a read error (nothing proven about the bytes) leaves the entry listed and
   stale, to be read again at the next start; a file proven bad, gone or changed goes the way any
   such file goes (a changed one is taken off the lists and hashed like a new one).
5. **New and wanted files first.** The six places that push on `queue_` (`:1515`, `:2250`, `:2617`,
   `:2881`, `:2992`, and the stale push of step 2) become one `enqueue_locked(e)`: a file with no hash
   goes ahead of the stale ones (which sit together at the tail; the tail's length is kept, so no
   walk), a stale one goes to the back.
   `prioritize` is unchanged and still puts a job's file at the very front.
6. Progress and the end: the existing counters and `report_hash_progress`. One settle, one inventory,
   when the queue drains.

[REMOVE] from the working tree: `reclassify_pass`, `reclassify_entry`, `reclassify_done`,
`reclassify_queue_`, `reclassify_left_/read_/declined_`, the second branch and second exception net in
`hasher_loop` (`:2264-2296`), the `RegistryInventorySettled{"the re-read of LoRA headers"}` text and the
`events.hpp:700` comment change, the stale comments at `:1383-1386` and `:207-215`.

**Rolling back to an older engine** after this one has rewritten rows as `cv=12`: the older engine sees
every such row as stale and takes them off its lists until re-read (its own, unmodified path). That is
how every classifier bump has behaved; it is stated here so it is known before a rollback, not
discovered.

### 9.5 Classify a header [DONE, CHANGES]

`POST /api/v1/loras/classify`: the body is a safetensors header's JSON text; nothing is stored; the
answer is `{ "kind", "arch"?, "reason"?, "classifier_revision" }`.

**Searched for** what already reads and limits a header: `read_safetensors_metadata` and
`SafetensorsMetadataLimits` (`safetensors_metadata.hpp:17-40`), `read_safetensors_header`
(`model_registry.cpp:110`). Changes:

- [REMOVE] `HeaderClassification` (`model_registry.hpp:281`): it repeats three fields of `ModelEntry`.
  `classify()` writes into one small struct, `Classification { kind, sdxl_v_pred, sdxl_ztsnr, lora_arch }`,
  which `ModelEntry` IS (it derives from it, so every `e.kind` in the engine reads on unchanged) and the
  route returns; the reason for an Unknown is its own out-parameter, as it was. One set of fields, one writer.
- [REMOVE] the fake-file trick in `classify_safetensors_header_bytes` (`model_registry.cpp:1024-1040`),
  which rebuilds an 8-byte length prefix to feed a file reader. `read_safetensors_metadata` is split at
  its existing seam into "read the length and the bytes" and "parse and check these bytes under the
  limits"; the file path calls both, the route calls the second. Same limits, one parser, parsed once
  (audit E-17: it was parsed twice).
- [REMOVE] the tool's own header reader and its `100'000'000` literal (`tools/lora_classify.cpp:48-60`):
  it calls `read_safetensors_header`. Its `--headers` mode goes through the same checked parse as the
  route (audit E-16), so its answer is a burrow's answer.
- `model_kind_word` (`model_registry.hpp:268`) [DONE, CHANGES]: its list of eight checkpoint kinds is
  the same list as `checkpoint_kind` (`model_registry.cpp:303`); one of them is derived from the other
  (`family_of(kind) != Unknown && kind is that family's checkpoint`).

**Which burrow the bot asks** [DONE]: the online burrow with the highest `classifier_revision`; among
equals the LoRA library burrow, then the lowest id; the next one on failure or after 10 seconds; none →
the upload waits. Until other burrows are updated only glucose can answer.

### 9.6 How the engine is checked [TO DO]

- **The types** (`4384215c`): done on glucose (wire saved before and after, compared). The offline
  comparison over the `conf/` examples is still owed and is run once: old binary and new, each card's
  derived capabilities, the known-capability list, the error text for a bad word.
- **Detection**: the tool over `/home/makefoxbot/claude-fable/research-model-types-2026-12-14/` (the
  library's 1,877 off-label headers, 52 CivitAI, 304 Hugging Face) and glucose's 2,812 local files. Pass:
  the same answers as the prototype's table in section 17, every local file that is `sdxl`, `anima`,
  `h3`, `ltx`, `moss` or `zimage` today still is, and no file has a family its header does not show.
- **The re-read**, on glucose, short: 30 cached rows are marked old by hand in a COPY of the cache used
  by a second registry instance in the tool (not the daemon's cache); it must list all 30 throughout and
  end with their new answers. Then the daemon is restarted once; its log must show the stale count, one
  "hashing complete" line and one settle, and `/api/v1/models` must list every LoRA at every moment of
  the re-read (sampled a few times, in the background).
- Then prod's log is read for glucose's prod jobs.

### 9.7 Files

| File | Status | What changes |
|---|---|---|
| `include/foxburrow/wire_words.hpp`, `wire_words_json.hpp` | [DONE, CHANGES] | Section 11, E3-E7. |
| `include/foxburrow/config.hpp`, `src/config.cpp`, `src/config_runtime.cpp`, `src/dispatcher.*`, `src/work_queue.*`, `src/scheduler_driver.cpp`, `src/family_traits.*`, `src/sampler.*`, `src/traffic_stats.*`, pipelines | [DONE, CHANGES] | Typed words as built; the family lists of E1-E2; the loose kind strings of E11; the stale comments of section 12. |
| `include/foxburrow/model_family.hpp` | [DONE, CHANGES] | New members; `family_has_pipeline`; [REMOVE] `kModelFamilies`. |
| `include/foxburrow/lora_keys.hpp`, `src/lora.cpp`, `src/ltx_dit.cpp`, `src/minimax_h3_dit.cpp`, `src/s3_dit.cpp` | [TO DO] | One suffix list, one stem, one canonical module (9.3); the Z-Image applier. |
| `src/model_registry.cpp`, `include/foxburrow/model_registry.hpp` | [REMOVE] / [TO DO] | The table of tests; `Classification`; one revision constant; the stale mode; `enqueue_locked`; everything listed for removal in 9.3-9.5. |
| `src/http_server.cpp` | [DONE, CHANGES] | The classify route on the shared parse; no `arch_found`, no `model_families`; the two gate lines in `dispatcher.cpp`. |
| `include/foxburrow/safetensors_metadata.hpp` | [TO DO] | The parse split of 9.5. |
| `tools/lora_classify.cpp`, `CMakeLists.txt` | [DONE, CHANGES] | 9.5. `tools/llm/__pycache__/` is not committed. |

### 9.8 The repository's own rules

- `docs/REQUIREMENTS.md` 26 (no compatibility paths kept beside the new): kept against it, on the
  owner's order that running clients keep working: the `tags` word, and the bot's rule for engines with
  no `classifier_revision` (deleted when every burrow has one).
- Requirements 16/17 (job-driven loads are not starved): the re-read uses the hasher threads the owner
  already sized per host and yields the front of the queue to any file a job names (`prioritize`).
- `AGENTS.md` says review is done in the checkout without sub-agents; the auditors only read, on the
  owner's standing order.

---
## 10. The prod cutover [SQL DONE and run on test; REWRITTEN before prod]

makefoxsrv makes no schema change. The whole script is rehearsed on the test database first, timed,
with the test bot, and it can be run twice without harm: `CREATE TABLE IF NOT EXISTS`,
`ADD COLUMN IF NOT EXISTS`, rows inserted with their fixed ids and `INSERT IGNORE`, the fills
written so that a second run changes nothing.

### 10.1 Ahead of time (harmless to the running bot)

0. **How the two files are rewritten** (section 11 B13-B14, section 12 B-2, B-5, B-6, B-17). One
   temporary table, `model_types_cutover_map`, is filled once with every old value and its row: each
   (old type, old base) pair, each old name and misspelling, each word the old upload detector wrote.
   Every fill is a JOIN on it; no `CASE` is written twice. The SQL learns no rows: a name with no row in
   the map stops the script and names it (I add the row or the mapping and run again). Each step first
   tests whether its own work is already done (a column that is gone, a key that exists), so a run
   stopped half way is resumed by running the file again. `uk_alias_family` is found by its columns in
   `information_schema`, not by name. The join on names states `COLLATE utf8mb4_general_ci`.
1. Create `model_types` and insert the 50 rows of section 3.
2. Add `model_type_id` to the five tables as in section 4. It is an instant change; with its default
   the running bot, which does not know the column, goes on inserting rows as before.
3. A first fill (the statements of step 6), to find every value with no destination now and not at
   the cutover.

### 10.2 What the old bot does once its columns are gone

This is why the cutover is done with the old bot stopped.

- **Its saves fail**: it writes columns that no longer exist.
- **Its loads do not fail, and that is worse.** It reads rows with `SELECT *` and fills only the
  columns it finds. With `type` gone, every embedding loads as type UNKNOWN at its next five-minute
  reload (`FoxEmbeddings.cs:125, 152`), silently; with `base_model` gone every LoRA loads with no
  base model and passes the compatibility check.

So the old bot must not run between the drop and the new bot's start. **The owner stops the prod
bot, I run the script (seconds), the owner starts the new build.** I do not restart prod.

### 10.3 The script (I run it, with the prod bot stopped)

4. Copy the nine old columns, with their primary keys, into `model_types_cutover_backup_*` tables
   (created only if they do not exist, so a second run cannot overwrite them with filled data).
5. Stop if any `embedding_aliases` row has a type with base `'UNKNOWN'` (section 4), or a base and no
   type (the old bot left such a row out; it must not become "every architecture").
6. Fill every `model_type_id`:

   **`model_info`, `embeddings`, and `embedding_aliases` rows that have a base**, from the pair:

   | Old type | Old base | Row |
   |---|---|---|
   | SDXL | ILLUSTRIOUS / PONY / NOOBAI / LIGHTNING / TURBO | 7 / 8 / 9 / 10 / 13 |
   | SDXL | OTHER | 6 (SDXL Other) |
   | SDXL | UNKNOWN | 3 (SDXL) |
   | ZIMG | TURBO | 21 (ZImageTurbo) |
   | any other pair | | the general row of the old type |

   The last line covers, among prod's values, SD15 with OTHER or UNKNOWN (10 checkpoints) → 14;
   ANIMA with either (11) → 18; MOSS (6) → 19; UNKNOWN (1) → 1. The old enums cannot tell
   "SDXL 1.0" from other SDXL bases (both were stored as OTHER), so those 2 checkpoints and 199
   embeddings go to "SDXL Other".

   **`embedding_aliases` rows with no base**: no type stays NULL; a type alone becomes that type's
   general row.

   **`lora_info`, `lora_requests`**: by name against `model_types.name`, through the alias row, with
   the corrections of section 3. A `lora_info` or `lora_requests` row with no value stays NULL.
7. Check, and stop on any failure:
   - no row of any of the five tables had a non-empty old value and has ended on NULL, or on
     Unknown without its old value being Unknown;
   - the number of `lora_info` rows on each row of `model_types` equals the "prod LoRAs" column of
     section 3, allowing for rows added since;
   - every `lora_requests` row that has an `architecture` also has a `base_model` (so dropping
     `architecture` loses nothing).
8. Add the five foreign keys; replace `uk_alias_family` on `embedding_aliases` by
   `(alias, model_type_id)`.
9. Drop the nine old columns.

Then the owner starts the new build. Before step 9 everything can be put back by dropping the new
columns; after it, from the backup tables, which are dropped on the owner's word.

**Lock risk.** Every statement touches tables of at most about 39,000 rows; `lock_wait_timeout=1`.
Adding a foreign key checks every row of its table; on these sizes that is well under a second, and
the rehearsal gives the measured times.

---

## 11. DUPLICATION REGISTER

Every duplicate this work created or found, where both copies are, and the one thing that remains.
"Mine" = added by the first build of this design. "Old" = was in the code before it.

### 11.1 Engine (`/home/makefoxbot/dev/foxburrow-cpp`)

| # | Duplicate (whose) | Copy A | Copy B (what existed) | What remains |
|---|---|---|---|---|
| E1 | Lists of the families (mine) | `kModelFamilies` `model_family.hpp:31`; `kStageFamilies` `config.cpp:93`; `kHiresFamilies` `config.cpp:98`; `main_lane_generate_families()` `config.cpp:455` (a copy of `kStageFamilies`) | `kImageFamilies` `model_family.hpp:75`, `kVideoFamilies` `:65`, `FamilyRegistry::families()` `family_traits.cpp:87` | The two existing lists. `kStageFamilies` = image then video; `kHiresFamilies` = `kImageFamilies`; both and `kModelFamilies` are deleted. (`kStageFamilies`' order, image families then video, is the order the old literal list had, so no order changes.) |
| E2 | `welcome.model_families` (mine) | `http_server.cpp:6183-6192` | the capability lists a welcome already carries | Deleted (9.1). |
| E3 | Sixteen family rows of the capability word table (mine) | `kCapabilityWords` `wire_words.hpp:140-156` | each family's own list, `FamilyTraits::capabilities` `family_traits.cpp:16-45`; the two training families at `config.cpp:86-87` | AS BUILT, the other direction (the traits header already includes the words header, and the word functions are `constexpr`): `kCapabilityWords` is THE list, and `FamilyTraits::capabilities` is filled from it (`family_capabilities(family)`); the trainable families, the hires test and the training-stage prefixes in `config.cpp` (`training_capabilities()`, `family_has_hires`, `trains_any`) all read the table too. |
| E4 | Aliases (mine) | Kept after reading their callers: `to_wire(ModelFamily)` (the generic list writer `wire_array` calls it for a card's drain families; deleting it broke the build), `wire_key` (19 callers need the word as an owning JSON key) and `arch_to_cache`/`arch_from_cache` (they turn "no architecture" into the cache's empty string and back, which `family_to_string` does not) | `family_to_string` / `family_from_string` `model_family.hpp:36`, `:95` | The originals. An unset architecture is written as the empty string by the one caller that writes the cache row (`fingerprint_row`, `:276`). |
| E5 | Unused members (mine) | `Capability::of_family()` `wire_words.hpp:108`; `ModelGroup::of_family()` `:243` | | Deleted. |
| E6 | Capability ordering scans a table per comparison (mine) | `operator<` `wire_words.hpp:193`, `:297` | | Compared by a rank looked up by (family, use) in a table worked out at compile time from the words; no scan, no string. `ModelGroup` is compared by its word's two parts without building the word. |
| E7 | The classifier's revision in two forms (mine) | `kClassifierVersion` (text) `model_registry.cpp:216`; `classifier_version_number()` `:220`; `kLoraClassifierRevision` `:1012` | | One `constexpr int` (9.3). |
| E8 | A second way to process a file (mine) | `reclassify_entry` `model_registry.cpp:2352-2431` | `process_entry` `:2585-2790` | `process_entry` with the stale mode (9.4). |
| E9 | A second queue, counters, settle and exception net (mine) | `reclassify_queue_`, `reclassify_left_/read_/declined_` `model_registry.hpp:641-649`; `reclassify_pass` `.cpp:2326`; `reclassify_done` `:2433`; `hasher_loop` second branch `:2264-2296` | `queue_`, `note_hash_enqueued` `:2445`, `report_hash_progress` `:2465`, `fire_inventory_settled` `:2550`, `hasher_loop`'s net `:2299-2322` | The existing ones (9.4). |
| E10 | Six separate pushes on the queue (old) | `model_registry.cpp:1515, 2250, 2617, 2881, 2992` | | One `enqueue_locked` (9.4 step 5). |
| E11 | Job-kind words still loose (old, left by mine) | `dispatcher.cpp:2582, 2608-2614, 2680, 2686, 2797, 2815-2821, 2856`; `http_server.cpp:541, 1962, 3674, 6204, 6269`; `scheduler_driver.cpp:1953` (`"cpu_load" : "cpu_bake"` beside `kLaneCpuLoad`/`kLaneCpuBake`) | `AdvertisedJobKind` and `kAdvertisedJobKinds` `wire_words.hpp:39-52`; the lane constants `:125-127` | `max_concurrent`, `total_for_kind` and the comparisons take `AdvertisedJobKind`; the two hand-written kind lists iterate `kAdvertisedJobKinds`; the lane literal uses the constants. (`config.cpp:1601`, the deliberate error for the retired capability word `wan`, stays.) |
| E12 | The fields a classification has, twice (mine) | `HeaderClassification` `model_registry.hpp:281` | `ModelEntry` `:229-235` | One `Classification` struct (9.5). |
| E13 | A header reader, twice more (mine) | `tools/lora_classify.cpp:48-60` (own reader, own 100 MB literal); `classify_safetensors_header_bytes` `model_registry.cpp:1024-1040` (fake file) | `read_safetensors_header` `:110`; `read_safetensors_metadata`, `SafetensorsMetadataLimits` `safetensors_metadata.hpp:17-40` | The existing reader and the split parse (9.5). |
| E14 | Kind → word lists (mine + old) | `model_kind_word` `model_registry.hpp:268-280` | `checkpoint_kind` `model_registry.cpp:303`; `kKindTokens` `:237` (the cache's own tokens: a different vocabulary, kept) | One list of the checkpoint kinds (9.5). |
| E15 | The classifier's hand copies of each loader's spellings (old; mine added four more) | substring tests `model_registry.cpp:395-800`, the four new flags `:402-408`, `:630-660` | the loaders' own readers: `canon` `ltx_dit.cpp:1375`, `h3_canon` `minimax_h3_dit.cpp:1761`, `stems_of` `moss_dit.cpp:115`, `build_module_cands` `lora.cpp:947`, `zimage_block_lora_targets` `s3_dit.cpp:51` | One canonical module function used by the classifier's table and by the LTX, H3 and Z-Image loaders (9.3). |
| E16 | One function, two prefix lists (old) | `canon` `ltx_dit.cpp:1375-1386` | `h3_canon` `minimax_h3_dit.cpp:1761-1771` | `lora_canon_module` in `lora_keys.hpp`. |
| E17 | Same two helpers twice (old) | `lora_base`, `find_up` `ltx_dit.cpp:1389-1400` | `h3_lora_base`, `h3_find_up` `minimax_h3_dit.cpp:1773-1790` | One pair in `lora_keys.hpp`. |
| E18 | Two lists of adapter suffixes (old) | `kSuffixes` `lora_keys.hpp:81-93` | `kAdapterSuffixes` `lora.cpp:1008-1019` | One, in `lora_keys.hpp`. |
| E19 | A LoRA applier beside the shared one (old) | the Z-Image applier's own factor and alpha reading `s3_dit.cpp:157-170` | `reconstruct_lora` `lora.cpp:545`, public as `reconstruct_lora_delta` `lora.hpp:34`; already used on a slice of a fused weight at `lora.cpp:1804-1817` | DONE: the applier reads every adapter through `reconstruct_lora_delta` on the target's rows (9.3). |

Not merged, and why: `stems_of` (`moss_dit.cpp:115`) and `build_module_cands` (`lora.cpp:947`) GENERATE
candidate spellings for a known module, the opposite direction from canonicalising a key; they stay, and
the classifier's table is checked against them by the tests of 9.6. `JobKind`, `SchedulingClass`,
`TrafficKind` (`job.hpp:45`, `:59`, `traffic_stats.hpp:51`) are three different things.

### 11.2 Bot (`/home/makefoxbot/dev/bot/src/makefoxsrv`)

| # | Duplicate (whose) | Copy A | Copy B (what existed) | What remains |
|---|---|---|---|---|
| B1 | A second architecture enum (mine) | `ModelFamily` `cs/FoxBurrowWords.cs:24` (269 uses, 23 files) | `FoxModel.ModelType` `cs/FoxModel.cs:236` | `ModelType` (5.0). |
| B2 | Two switches between them (mine) | `FamilyOf` `cs/FoxModelTypes.cs:388`; `TypeOf` `:402` | | Deleted. |
| B3 | Wire word ↔ value, two switches (mine) | `ToWire` `FoxBurrowWords.cs:254`; `ParseFamily` `:268` | | A column of the one table (5.0), one dictionary built from it for the reverse. |
| B4 | "Which lane" (old, moved by mine) | `RoutingFamily` `FoxModelTypes.cs:421` | | The `Lane` column. |
| B5 | "Is it video" twice (mine) | `IsVideo` `FoxModelTypes.cs:431` | `FoxVideoEngine.Allowed` `cs/FoxVideoEngine.cs:25` | The `IsVideo` column. `FoxVideoEngine.Allowed` is the rows that are video AND have a lane (LTX, H3), read from the table, not a literal. |
| B6 | Folder words (old, moved by mine) | `LoraFolder` `FoxModelTypes.cs:438-461` | | The folder column; SDXL's variant folders stay on `ModelBase`. |
| B7 | "Has a test in today's engine" (mine) | `Detectable` `FoxModelTypes.cs:467` | | The architectures an engine with no revision has tests for are the rows that have a lane or are video-with-a-lane (the eight that run here), read from the table; the function is deleted, and the rule with it when every burrow has a revision. |
| B8 | Hires and train family lists (mine) | `Capability.BuildWords` `FoxBurrowWords.cs:117-127` | the engine's welcome, which says what each burrow has | No list (7.1). |
| B9 | "Offered in the menu" list (old, moved by mine) | `ClassifyInventoryKind` `cs/FoxBurrowWorker.cs:3866-3890` | `CmdModels.cs:623-660` (the menu's own list of types) | One column, read by both. |
| B10 | Trainable, said twice (mine) | `TrainableFamilies()` `cs/FoxLoraTraining.cs:737` (the table's flag AND `Capability.TrainOf(f).Exists`) | `model_types.trainable` | The table's flag says the trainer OFFERS it; whether a burrow can do it is its advertised capability, asked where a job is placed. No code list. |
| B11 | Two near-identical parse loops (mine) | `ParseCapabilities` `FoxBurrowWorker.cs:2987`; `ParseFamilies` `:3017` | | One generic `ParseWords<T>(json, what, parse)`. |
| B12 | The same lane expression three times (mine) | `Capability.Of(FoxModelTypes.RoutingFamily(...))` at `cs/FoxPlacement.cs:413`, `cs/FoxQueue.cs:1297`, `:4832` | | AS BUILT: each is one call of the one function `FoxModelTypes.LaneOf` (the table's column); the two callers that need the lane for BOTH its plain and its hires capability keep the lane and build the two from it. Nothing is repeated. |
| B13 | Name → type inference three times (mine) | `InferType` `FoxModelTypes.cs:359-384`; the `CASE` at `sql/2026-12-14_model_types_1_ahead.sql:101-117` and `…_2_cutover.sql:36-52` | | `InferType` only (5.1). |
| B14 | The (type, base) → id `CASE` six times; the spelling fixes four times (mine) | `…_1_ahead.sql:143-175` and `…_2_cutover.sql:78-110` (three each); `…_1_ahead.sql:130-137`, `…_2_cutover.sql:65-72` | | One temporary table `model_types_cutover_map (old_type, old_base, old_name, id)` filled once, joined by every fill (section 10). |
| B15 | The video engine in three spellings (old + mine) | `FoxVideoSettings.cs:47-60` (`"LTX"`/`"H3"` for the DB enum); `FoxVideoEngine.Of`/`Stored` `:46-50` (`"ltx"`/`"h3"`); `web/FoxWebVideoSettings.cs:10` (stores the lower-case word) | the one table's wire word | The property is `ModelType?` everywhere; each stored form is converted in ONE place, by the table's word, compared without case (the two columns keep the values they hold). |
| B16 | id → name → id (mine) | `CivitAI/FoxCivitaiRequest.cs:520` turns the id into a name; `commands/CmdAdminLoras.cs:1048` resolves the name back | | NOT changed: the item is CivitAI's record shape (`CivitaiInfoItem`, shared with real CivitAI requests, saved by its own writer) and carries a base model NAME; an upload's row name round-trips through the unique `name` without loss. Adding an id to that shape for uploads alone would put a second meaning on it. |
| B17 | The same lookup twice per row (mine) | `web/FoxWebLoraRequests.cs:103-104` | | One local. |
| B18 | The default suffix in two places (mine) | `FoxLoraNames.cs:267` `DefaultSuffix = "FB"`; the column comment "NULL = FB" | | The constant; the comment says "NULL = the bot's default (FoxLoraNames.DefaultSuffix)". |
| B19 | C# logic repeated in the page (mine) | `wwwroot/lora-viewer.html:2487` `baseModelIdsFromNames` | `web/FoxWebLoras.cs:124-135` (the server already resolves names) | NOT a duplicate after reading it: the page needs the ids to tick its own filter boxes from an old `?bm=Name` link, and takes them from the one list; it holds no list of its own. Kept. |
| B20 | The LoRA tag weight in C# and in JS, with different rules (mine + old) | `FoxLORAs.cs:1745` (H3 only, by `EffectiveType`); `wwwroot/js/theme.js` `weight()` and `js/lora-examples.js:148` (every type, by label) | `model_types.lora_weight` | ONE function on the server, `FoxLORAs.DefaultTagWeight(lora)` = the `lora_weight` of the row of `EffectiveType(lora)`'s general row; used by `KeepH3LoraTags` AND sent with each LoRA as `DefaultWeight`. `theme.js` loses `weight()`. The column then means what its comment says, for every type. |
| B21 | Three HTML escapers (mine added one) | `theme.js:30` `escapeHtml` | `lora-viewer.html:1163` `escHtml`; `js/admin-loras.js` `esc` | AS BUILT: the site already had ONE (`FoxApp.escapeHtml`, `js/common.js:248`), which every page with the theme script loads; the copy I added to `theme.js` is deleted and `theme.js` calls it. The viewer's own `escHtml` also escapes quotes (it is used inside attributes) and is a different function, kept. |
| B22 | Two ways to fetch the list (mine) | `theme.js:39` (`fetch("/cs/api/modeltypes/list")`) | `js/websocket.js:1163` `getModelTypes()` | AS BUILT: `theme.js`'s one fetch is the loader; `getModelTypes()` had no caller and is deleted from `websocket.js` and the docs. |
| B23 | Family words in the trainer page (old, left by mine) | `js/lora-trainer.js:367, 445-446, 686, 1598, 1921, 2632, 2719`; `lora-trainer.html:252-254` | `LoraTraining:Options`, which sends the families | NOT changed: these are the trainer page's own recipes (learning rates per family), its two form sections and its sample CFG, keyed by the family's wire word as `LoraTraining:Options` sends it, and the default `"sdxl"` mirrors the server's own rule for a job stored before there was a choice (`StoredFamily`). Moving the trainer's recipes to the server is a change to the trainer, not to this list, and cannot be tested without training runs. A third trainable family needs its recipe written here; that is stated in the file. |

---

## 12. AUDIT FINDINGS REGISTER

Two Sonnet 5.5 audits ran on 2026-12-14 (engine: 22 findings; bot: 19 and a duplication list). Every
finding, and what is done about it. Duplication findings are in section 11 and only named here.

### 12.1 Engine

| # | Finding | Fix |
|---|---|---|
| E-1, E-2 | `reclassify_entry` and the second queue duplicate the existing path | 11: E8, E9 |
| E-3 | The whole-library re-read is unpaced, and comments say "slowly" | No pacing is added (owner: no new limits). It runs on the existing hasher threads behind every unhashed and every job-named file (9.4). The comments go with the code. |
| E-4 | Two comments about the revision contradict each other | 11: E7 |
| E-5 | Family and capability lists written by hand | 11: E1, E3 |
| E-6 | The tool's own reader | 11: E13 |
| E-7 | `welcome.model_families` includes `sd15`, which runs nowhere | 11: E2 (deleted) |
| E-8 | Stale comment at the `start()` call | Deleted with the pass. |
| E-9 | Dead `file_version` branch and a comment about a check not made | Deleted with `reclassify_entry`. |
| E-10 | The re-read skipped the offset validation | Gone: one path (9.4 step 3). |
| E-11 | Rollback: an older engine treats `cv=12` rows as stale | Stated in 9.4; inherent in any bump. |
| E-12 | Unused `of_family()` ×2 | 11: E5 |
| E-13 | Ordering functions scan or allocate per comparison | 11: E6 |
| E-14 | Loose kind strings remain | 11: E11 |
| E-15 | Comments describing removed code | `dispatcher.cpp:2764-2766`, `work_queue.hpp:265-288` (the removed `lane_admit`), `dispatcher.cpp:3715` (`wan_components`), `model_registry.hpp:180-184` (a string architecture): rewritten to what the code does. |
| E-16 | The tool's `--headers` mode skips the checks the route applies | 9.5 |
| E-17 | The route parses the body twice, synchronously | 9.5 (once). It stays on its connection's own thread, as every route does. |
| E-18 | Nits: `<thread>` include out of order (`model_registry.cpp:18`); a blank indented line (`:2415`); `json_fwd` include placement (`model_registry.hpp:7`); the tool lacks `<stdexcept>` and does not escape tabs in a name; no digit check on the version text; `to_wire(ModelFamily)` alias; `4384215c`'s message says "the classifier is not touched" though it retyped assignments in it | Each fixed where the line still exists; the alias is E4; the version text is gone (E7); the next engine commit's message says what `4384215c` really touched. |

Verified by the audit and kept: no wire, order, key-presence, log or error-text difference in
`4384215c` apart from the declared `wan` removals; admission, placement and counting unchanged.

### 12.2 Bot

| # | Finding | Fix |
|---|---|---|
| B-1 | `Loras:BaseModels` (`web/FoxWebLoras.cs:848`) and `Loras:Search` show hidden rows to anyone | A hidden row is left out of both for a caller who is not an admin; a LoRA on a hidden row shows its row's name on its own card only. |
| B-2 | The alias fill turns "base but no type" into "every architecture", and the check misses it | The cutover stops on such a row (prod has none: checked 2026-12-14). |
| B-3 | The header comment claims no word is a string elsewhere; claim kinds and `pixel_limits` keys are | 7.1 (`ClaimKind`; `ParseJobKind`); `FoxLoraTraining.Spread.cs:663` and `FoxLoraTraining.cs:1561` read the stored family through the table's word. |
| B-4 | `lora_weight`: the column, the page and C# disagree | 11: B20 |
| B-5 | The label `Unknown` now means "never labelled": such LoRAs are re-queued for CivitAI at every scan and a deliberate Unknown is overwritten | `lora_info.model_type_id` becomes NULLABLE: NULL = never labelled (what the old NULL text meant), 1 = labelled Unknown. `needsMetadata` (`FoxLORAs.cs:1272`) and `LabelFromCivitaiAsync` test NULL. The fill maps old NULL → NULL and old "Unknown" → 1. `ModelType` on a LoRA with NULL reads as the Unknown row. |
| B-6 | An old upload word (`H3`) would be learned as a duplicate row | The mapping table of section 10 names every word the old detector wrote (`ZImage`, `Anima`, `H3`, `LTX`, `SDXL`, `SD 1.5`, `Unknown`) with its row. (Prod has no `H3`; `LTX` and `SDXL` exist and already match.) |
| B-7 | New CivitAI links file "SDXL 1.0" under BASE while migrated checkpoints and embeddings sit on "SDXL Other", so a variant-scoped alias stops matching | Aliases and embeddings match on the TYPE and, for SDXL, on the four variants the old enum had (Illustrious, Pony, NoobAI, Lightning); every other SDXL row counts as "other" for that match. WITHDRAWN, never built (see 12.4 item 8): `FoxEmbeddings.Resolve` matches on (type, base) exactly. `FoxModel.cs:523` resolves a CivitAI name without learning when the model is already typed. |
| B-8 | The LLM title-cleaning prompt's word list grew to the whole table ("Anima", "Chroma" are also subject words) | The literal list at `LLM/FoxLLMLoraMetadata.cs:246` is restored as it was: it is prompt wording, not a list of what exists. |
| B-9 | `/sampler` texts changed ("SD1.5" → "SD 1.5", "Flux 2" → "Flux.2") | Kept (one name per type) and declared in section 15. |
| B-10 | `QueueType.TAG` now maps to the Tag kind in `FoxPlacement.cs:128` | Removed: tags are not placed through that path; the switch is as it was. |
| B-11 | A restore with no model name is now served by nothing (`FoxLoraTraining.Spread.cs:919`) | `HoldsModelFor` answers yes for a need that names no model, as `Serves` did. |
| B-12 | Upload classification failure modes | 5.6 |
| B-13 | The findings store: republished per page, never removed, a delta lost mid-cycle, per-LoRA enumeration | Section 6 |
| B-14 | Prefix inference misreads names | 5.1 (`InferType`, word boundary) |
| B-15 | The loader resurrects deleted rows; unbounded learning; throws inside a reload | 5.1. A failed reload keeps the catalogue it had and logs the error; only the first load at start is fatal. |
| B-16 | A block rule's base key is the row's `Name`; the suggestion shows `Shown` | A rule's base term matches the folded `Name` OR the folded `Shown`, and the old texts in section 3's correction list; suggestions show `Shown`. |
| B-17 | SQL: the index name is assumed; a second run after a partial failure cannot resume; a possible collation mix | Section 10: the index is found by its columns; each step tests whether its own work is already done; the join names its collation. |
| B-18 | Family words hard-coded in the trainer page | 11: B23 |
| B-19 | Docs | `model-types.md` example matches the seed; `models.md` gains `Base`, `ModelTypeId`; `_overview.md` and `pages.md` gain `ModelTypes`; `UnknownWords` is NOT documented (the admin live-burrows message it rides in has no page in `docs/web/api` at all: a gap older than this work); `loras.md` describes the `base_model` sort. |
| nits | Unused usings in `FoxBurrowWords.cs`; `ModelGroup.OfFamily`; a stale comment in `FoxBurrowWorker.cs` ("like the Available*Models lists"); over-long comment lines at `FoxBurrowLedger.cs:9-11`, `FoxBurrowWorker.cs:~92-95`; two blank lines in `FoxModel.cs`; the redundant null test in `FoxLoraUploads.cs` | Each fixed. |

Left from the first audit of the bot and still true: `samplerGated` uses `HoldsModelFor`; `Serves` is
strict for an unlisted group; `Supported` is true for FLUX2 (it has an engine family and no picture
lane): AS BUILT `Supported` is the table's `RunsHere` (the engine has a pipeline for it), which is what `model-types.md` says; it does not follow which burrows are online.

Not yet shown anywhere: the stats page receives `UnknownWords` and does not display it [TO DO, one line
in the burrow's card].

### 12.3 The audit of this design (Sonnet 5.5, unscoped, 2026-12-14)

| # | Finding | What was done |
|---|---|---|
| F1 | A stale row's old `arch` (possibly the old default) would be believed by a revision-12 bot | A stale entry sends no `arch` (9.4 step 1). |
| F2 | Revision 12 was already used by glucose's interim build | The revision is 13; rows of 12 are read again. |
| F3 | A job naming a stale LoRA would run on the stale answer | 9.4 step 4a. |
| F4 | The stale mode did not fit `process_entry`'s Hashing-only checks | Built with explicit rules: 9.4 steps 3, 4c. |
| F5 | A `ModelReady` per re-read file: tens of thousands of frames | 9.4 step 4b. |
| F6 | The cost of the whole-library re-read was not measured | Still not measured on the library host (it is a read of every LoRA header there, on the existing two hasher threads). It is measured on glucose in the tests; maltose's is seen when the owner orders that rollout. |
| F7 | E3's direction would make an include cycle | Built the other way (11, E3). |
| F8 | `ModelType::parse`, `ModelType::all()` and the trainer's family parse were missed | All three guarded or derived (`model_type.hpp`, `train_dataset.cpp`). |
| F9 | `Capability.OfFamily` has callers | Kept (only `ModelGroup.OfFamily` and the engine's two were unused and are deleted). |
| F10 | The one table lacked columns its own register needed | 5.0: `RunsHere`, `Registered`, `Listed`, `PerCheckpoint`. |
| F11 | `InferType` did not know the new types; known CivitAI names not seeded | Both done (5.1; rows 51-56). |
| F12 | The cutover check counted NULL rows on row 1; old type CHROMA had no destination | The check compares NULL with "no old value"; the pairs table maps CHROMA to row 32 (section 10). |
| F13 | Ahead-of-time ALTERs and fills on existing prod tables need the owner's order | Part 1 is run on prod only on the owner's word, like part 2. |
| F14 | Cached `zimage` rows are not exact | No LoRA row is exempt any more. |
| F15 | Negative controls missing | Mochi and PixArt need their block counts; a text-encoder-1-only file is not SD 1.5; unrecognised adapters are `Unknown`. |
| F16 | "Same order" cannot be checked once `model_families` is gone | The join is the wire word; the bot refuses to start when its table lacks a row for an enum member. |
| F17 | Smaller mismatches | "Seven" old-engine tests (`OldEngineDetects`); the gate texts; `PerCheckpoint` in the table. |
| F18 | The design lives outside the repositories | `docs/LORA_CLASSIFIER.md` is in the engine repository; this file is copied to `docs/plans/` there with the commit. |

### 12.4 The audit of the engine rewrite (Sonnet 5.5, unscoped, 2026-12-14)

| # | Finding | What was done |
|---|---|---|
| 1-3 | Three compile errors (a missed `max_concurrent` caller; a leftover use of the deleted suffix list; an incomplete type) | Fixed; the second by ONE `lora_module_stem` both stem readers use. |
| 4 | A stale classification written back as current by a rename or a move | `classification_revision` (9.4 step 1). |
| 5 | "No architecture" let any unrecognised adapter onto SDXL jobs | Unrecognised adapters that are not an SD family's are `Unknown` (9.3). |
| 6 | A stale LoRA was used after the wait timed out | Rejected (9.4 step 4a). |
| 7 | The Z-Image check accepted spellings the applier cannot read | The check uses the applier's own reading (9.3). |
| 8 | The text-encoder width was read from the wrong modules | Projections and the first MLP layer only. |
| 9 | The settle for new files waited for the end of the re-read | 9.4 step 4b. |
| 10 | Trainable-family and family-prefix lists still written by hand in `config.cpp` | Derived from the table and `kImageFamilies`. |
| 11 | XLabs' format | Known gap (9.3). |
| 12-21 | UNet roots by prefix; widths for MOSS, Z-Image and Lumina 2; the `?arch=` filter by what is sent; two roots stripped; a read error keeps the entry listed; the tail's length kept; ordering by table lookup; docs in the repository; includes and comments | Each done. The classifier's sample headers are not committed (megabytes of other people's file headers); `docs/LORA_CLASSIFIER.md` says where they are. |

### 12.5 The audit of the bot rewrite (Sonnet 5.5, unscoped, 2026-12-14)

| # | Finding | What was done |
|---|---|---|
| 1 (high) | With the label's column on a private FIELD, a change of label was no longer written to `lora_edits` | It is a private PROPERTY (`ModelTypeIdDb`), as `TriggerWordsDb` is: the edit history and the "a person set it" test see it again. |
| 2 | Any edit form turned "never labelled" into "labelled Unknown" | `Loras:Update` changes the label only when the id sent differs from the one shown. |
| 3 | An old engine's `wan` sampler list was registered as a real family | Samplers, and a card's video and drain families, are taken only for architectures that run (`RunsHere`). |
| 4 | The cutover could not resume after the first drops | The marker is `model_info.type`, the first column dropped (section 10). |
| 5 | Upload retry: fired for burrows that cannot answer; selected rows by an error's wording; re-hashes | Fires for revision ≥ 13 only; rows are found by their state (`Retry`, no hash yet). NOT changed: a retried upload is inspected (validated and hashed) again; the inspection's result is not stored, and storing the file before a burrow accepted its header is what an earlier audit had removed. |
| 6 | The rewritten SQL had never been run | Rehearsed on the test database (section 14): both files twice, every row back on its id. One statement MariaDB refuses inside a block (`DROP PROCEDURE`) was found there and removed. |
| 7 | `OldEngineDetects` was a second list | A column of the one table (`OldEngineClassifies`). |
| 8 | `AliasScopeOf` (B-7) was never built | Withdrawn: prod has no alias scoped to "SDXL Other" (checked 2026-12-14); a model already typed no longer re-reads its type from CivitAI, which was the source of the drift. |
| 9-16 | A found "unknown" overriding a label; the no-model shortcut too broad; hidden trainable rows offered; `Supported` wording; variant pairs written by hand in the SQL; backups without keys; Chroma checkpoints on the SDXL page; a removal not applied to an inventory still arriving; stale comments; two redundant locals; the dashboard not showing unknown words | Each done. `Supported` means "the engine has a pipeline for it" (the table's `RunsHere`), and the docs say so. |

### 12.6 What the tests showed (2026-12-14)

- Glucose on the new engine: 2,820 LoRA headers read again in 5 seconds on its 8 hasher threads, every file listed throughout; 267 public LoRAs, each with a found architecture (the two Wan files as `wan`); no error.
- The built classifier against the prototype on 286 sample headers: 275 the same; the other 11 are not LoRAs (checkpoints and ControlNets in the Hugging Face sample, XLabs' format, OmniGen 2 now unrecognised).
- Arden, round MT2 on the test bot: `/model`, an SDXL picture with a LoRA, `/sampler`, a Wan LoRA refused on SDXL by name, the Anima file labelled Illustrious refused on SDXL and made on Anima, MOSS, an H3 video with its LoRA tag at 0.5, an LTX video, upscale and background removal: all pass.
- Z-Image "No workers are available": NOT a defect of this work. No burrow of the test fleet both has the Z-Image capability and takes picture jobs: glucose holds three Z-Image models and its configuration does not allow the family; maltose-gpuvm allows it and advertises only `embed` and `text_embed` jobs. The Z-Image loader change (a kohya-spelled LoRA) is therefore UNTESTED.
- The cutover SQL's resume after a stop among the drops is reasoned (one marker), not rehearsed.

---

## 13. Order of work

Nothing is built while anything here is still being discussed. Then:

1. **This file is audited** (Sonnet 5.5, medium, unscoped brief: "this is the design I am about to
   build; make sure it fits and is the best possible version seen as part of the whole of both
   repositories", with the paths of the repositories, this file and section 17's folder). Findings are
   written into this file, not appended as overrides.
2. **Engine, all of it, no build in between:** 9.2 → 9.3 (keys, the table of tests, the Z-Image
   applier) → 9.4 → 9.5 → section 11 E1-E19 → section 12.1.
3. **Bot, all of it, no build in between:** 5.0 (the enum merge: mechanical, every `ModelFamily` use)
   → section 11 B1-B23 → section 12.2 → the SQL of section 10 rewritten.
4. **Test database**, by hand: the enum and row changes of sections 2-3, `lora_info.model_type_id`
   nullable with the NULLs restored from the backup table.
5. **Build once each.** Bot build; engine build (`pgrep -x ninja-build` first). A Sonnet audit is
   launched beside each build (the brief of step 1, with "this is what I changed"). The tool's checks of
   9.6 run while the audit runs.
6. Restart glucose's burrow; restart the test bot. The short tests of section 14.
7. Every audit finding fixed; audit again after each fix; until an audit returns nothing.
8. Commit by file name and push the engine. The bot is committed and NOT pushed until the cutover.
9. The owner reviews. The prod cutover (section 10): the owner stops the prod bot, I run the two files,
   I push the bot, the owner starts it. A burrow prod can reach must run this engine first, or uploads
   wait at the classify step.
10. On the owner's order: the other burrows. Then the bot's old-engine rule and `wan_components` are
    deleted. A sync PR to Eden's repository.

---

## 14. Tests (short)

Each is the smallest case that answers its question; long runs go to the background.

**Engine, with the tool, no daemon:** the sample files of section 17 (seconds). One file per row of
9.3's table must come out as that row; the eleven local "default" files as SDXL; a HunyuanDiT file not
as H3.

**Engine, on glucose:** 9.6's re-read check; one picture with an SDXL LoRA, one with an Anima LoRA, one
Z-Image picture with a kohya-spelled Z-Image LoRA (it must change the picture; and with a LoRA of
another architecture the job must fail with the architecture named); one H3 and one LTX video with a
LoRA each.

**Bot, through Arden** (round MT is the record of what already passed on `9f0c9ade`; only what this
rewrite touches is run again): `/model` menu; an SDXL picture with a LoRA; the Anima file labelled
Illustrious refused on SDXL and accepted on Anima; a Flux.1 LoRA refused on SDXL with "Flux.1" named;
an H3 LoRA tag kept at 0.5 in an H3 video; `/sampler` header; an upload of one SDXL and one Flux LoRA
(types filled by the burrow); the Z-Image "no workers" failure seen in round MT is diagnosed and fixed
or shown to be the test fleet's configuration.

**Website, through https://test.makefox.bot:** the type list, filter by id and by an old `?bm=` link,
the editor dropdown, a hidden row invisible when logged out, a LoRA's default weight shown the same as
the bot writes it, the trainer page with no family word in its script.

**Database:** the two SQL files run on a fresh copy of the pre-cutover test tables (kept in the backup
tables), twice, the second run changing nothing; then once more after being stopped half way.

---

## 15. What changes for users (everything else behaves as today)

| Change | Why |
|---|---|
| The base model dropdowns, the upload form and the viewer's filter show the real list. | The purpose of the work. |
| A LoRA whose file is of another architecture than its label is checked by the file. | Section 6. |
| SD 2.x, Flux.2, HiDream and video LoRAs are refused with a picture model of another type; Flux, Chroma, Qwen and Wan ones already were by label and are now also by file. | They never worked; the burrow failed or baked nothing. |
| A LoRA of an architecture nothing here runs stays LISTED, shows its real type, and is refused in a prompt with that type named. | The owner's order: correct families, nothing hidden. |
| A kohya-spelled Z-Image LoRA works on Z-Image. | 9.3 |
| The `/model` menu says "Z-Image", not "Z-Image Turbo"; `/sampler` says "SD 1.5" and "Flux.2". | One name per type. |
| An upload's type comes from a burrow, and waits if none can answer. | The bot's copy of the detector is gone. |
| Chroma is shown as a variant of Flux.1. | 16.2 |

---

## 16. Decisions taken here that the owner may overrule

1. **Wan returns to the engine's enum as a label.** `model_family.hpp:20-22` records that Wan was
   removed "so there is nothing for the label to name". Reporting a Wan LoRA as what it is needs the
   word. It gets no pipeline, stage, capability or group, and `family_has_pipeline` keeps it out of
   everything that runs.
2. **Chroma is a variant of Flux.1, not a type.** All 35 Chroma LoRAs sampled (14 library, 21 Hugging
   Face) are tensor-for-tensor Flux.1 in structure; the only difference is that a Chroma file never has
   modulation keys, and many Flux.1 files lack them too. An engine that said "chroma" would be reading
   trainer metadata, which half the files do not carry. So the engine says `flux1`, the catalogue row
   "Chroma" (id 32) becomes type FLUX with base CHROMA, and the label keeps the finer name, as "Pony"
   does under SDXL.
3. **Member names are not made identical across the two languages.** Same members, same order, joined
   by the wire word. The bot's names are stored in the database and in frozen callback data; the
   engine's are used 541 times in 69 files. Making them identical means renaming the engine's (a
   mechanical change of that size); it is not in this plan unless ordered.
4. **Six architectures with no file in the library get members and tests** (SD3, HunyuanDiT, AuraFlow,
   Lumina 2, PixArt, Mochi), because the order was to add every type I know. Each costs one enum member
   on each side, one row, one test. They can be dropped without touching anything else.
5. **A LoRA of an architecture nothing runs stays listed** rather than hidden (the first build hid it).
6. **`lora_info.model_type_id` becomes nullable** to keep "never labelled" apart from "Unknown" (B-5).
7. **Kolors** cannot be told from SDXL in a LoRA (same UNet, same widths). The engine says `sdxl`; a
   label of a type the engine cannot tell from its finding wins (section 6, last row).

---

## 17. Evidence

`/home/makefoxbot/claude-fable/research-model-types-2026-12-14/`:

| File | What it is |
|---|---|
| `research7.jsonl.gz` | 317 headers from the library host: every LoRA whose label and engine finding disagree, or of a family nothing runs (names, shapes, trainer metadata). |
| `maltose_headers.jsonl.gz` | 1,877 headers from the library host with the engine's current answer in each name. |
| `classify_glucose.tsv`, `classify_maltose.tsv` | What the first build's classifier said of glucose's 2,812 local files and of the 1,877. |
| `civitai_headers.jsonl` | 52 headers from CivitAI by base model (its download endpoint rate-limited further reads). |
| `huggingface_headers.jsonl.gz` | 304 headers from Hugging Face by declared base model (labels there are noisy: repositories mix files). |
| `comfyui_lora.py`, `comfyui_utils.py` | ComfyUI's key mapping per architecture, the reference for spellings. |
| `proto.py`, `proto_all.txt` | The rules of 9.3 as a prototype, and its answers over all of the above. Result: no regression on any real SDXL, SD 1.5, Anima, LTX, H3, MOSS or Z-Image file; every LoRA-shaped sample placed except the open cases named in 9.3; what stays unset is not a LoRA (embeddings, ControlNets, checkpoints). |
| `civ_fetch.py`, `hf_fetch.py` | How the two sets were fetched (headers only, by range request). |

Prod data read on 2026-12-14 (read-only): `lora_info` labels (40 spellings), `lora_requests` labels,
`embedding_aliases` scopes (SDXL with no base 6, ILLUSTRIOUS 4, PONY 3, NOOBAI 4), `model_info` and
`embeddings` type/base pairs. Prod's bot reads no `arch` from a burrow.

## 18. Audits of 2026-12-14 evening (after the build), and what was done

Two Sonnet 5.5 audits: the whole of both working trees (17 findings), and the Z-Image applier rework (14).

| Finding | Done |
|---|---|
| CivitAI's base model overwrote what the burrow found on an upload draft | `ExecuteDraftUpdateAsync`: CivitAI's row is taken only for a draft with no type, or as a base model OF the architecture the burrow found. The lookup no longer learns rows. |
| Hunyuan Video in diffusers' spelling was called Flux.1 (and its double blocks alone, Qwen) | Count test in the diffusers branch (20 + 40 against 19 + 38); blocks 0..19 with no single stream stay unnamed. |
| A file the engine calls no LoRA, or an adapter of no known architecture, was accepted as an upload | The newest classifier's non-LoRA answer rejects the upload with the engine's reason. |
| `?arch=` listings filtered on a stale entry's old answer | Both use `wire_lora_arch()`. |
| "Labelled Unknown" could not be set | CivitAI's "Unknown" labels; the edit forms send the base model only when touched, and the server then labels. |
| Z-Image applier: threw inside the streamed forward; held every delta of a block at once; ran a block without the LoRA on failure; looked names up per block per step; read fewer spellings than the classifier | Never throws there, records the failure and the pipeline fails the job after the forward; one delta at a time; stems resolved once per job through `lora_canon_module`. Untested: no burrow runs Z-Image, and the owner has set it aside (2026-12-14). Refiner-block modules are left out and counted in the log. |
| Shared reader: element-count-only shape check; LyCORIS `.scalar` listed and never read; a full-size device allocation per module only to carry a shape | Exact shape for a matrix (finalize and `.diff`); the shape carrier is a meta tensor (no storage). `.scalar` was applied for an hour and TAKEN BACK OUT: ComfyUI does not read it, and the plain fast paths (SDXL bake, LTX, H3, MOSS full precision) never did, so one file would have had two strengths. It stays a known suffix, not applied. |
| `baseModelHue` alias in the viewer | Deleted. |

NOT changed, and why:
- A job naming a LoRA still unread by the current classifier waits up to 2 minutes and then fails: the same
  wait a LoRA not yet hashed has always had, on the one path (9.4).
- The re-read marks a LoRA with a damaged header Failed (it was listed before): intended (E-10).
- Prod, through glucose, now sees two Wan LoRAs as LoRAs that glucose used to decline; on an SDXL job
  the engine refuses them by architecture. Gone at the cutover (the new bot reads `arch`).
- OFT's GPU sync per module in the shared reader; the bot's own adapter-suffix list in the upload
  validator (it must judge a file before any burrow is asked); upload retry re-hashes.

Third audit (after those fixes), and what was done:

| Finding | Done |
|---|---|
| The Hunyuan rule changed the classifier's answers without a new revision | `kClassifierRevision` 14. The bot's `FoundRevision` stays 13 (it compares with >=). |
| The upload validator refused `.lora_A.default.weight` / `.lora_B.default.weight` and `.scalar` | Accepted. |
| Installing from CivitAI with a blank base model labelled the LoRA Unknown for good | Left unlabelled. |
| The SQL fill labelled a LoRA whose old text is "Unknown" (6 on prod) | Left unlabelled (`m.id <> 1`). |
| A Hunyuan Video LoRA on few blocks is reported as Flux.1 | Stated in `docs/LORA_CLASSIFIER.md` as the one known wrong-family case. |
| `telegram.session.bak-*` not ignored by git | `.gitignore`: `telegram.session*`. |

NOT changed: Z-Image leftovers (a key with no adapter suffix is not counted, a block number past the
model's, a DiT that does not stream; no admission term for the adapter workspace): Z-Image is set aside
by the owner. The duplicate check of an upload runs after its classification. Two burrows reporting
one new LoRA at once: the second logs "already catalogued" (older than this work). No fixture tests
for the exact-shape check or the Z-Image resolve.

Also 2026-12-14, apart from model types: the site's generate page had its own step caps (20/40/60)
under the bot's (30/50/60, `FoxGenerate.MaxSteps`). `Generate:GetSettings` now sends the user's limits
from the same functions Telegram uses and the page keeps no numbers of its own.

## 19. The cutover AS IT STANDS (2026-12-14, 21:00; replaces section 10 where they differ)

Owner, 2026-12-14: the bot may be down about 2 minutes AT MOST, one chance; no backups in the
downtime; whatever else is needed runs afterwards with the bot UP, safely, within minutes.

Three files (`sql/2026-12-14_model_types_{1_ahead,2_cutover,3_finish}.sql`):

| Part | Bot | Does | Measured on the test database (37,907 LoRA rows; prod 39,250) |
|---|---|---|---|
| 1 ahead | up | new table and its rows, `model_type_id` columns (instant), helper tables, the fill procedure, a first fill | 1.4 s |
| 2 cutover | STOPPED | the fill again on the rows as they are, the checks, the alias key of a 17-row table, the marker table `model_types_cutover_done`. Drops nothing, copies nothing. Runs once (refuses a second run). | 0.3 s |
| 3 finish | up | five foreign keys, the old columns dropped, the helpers dropped | 0.9 s with the keys really created |

Not measured: prod's `lora_requests` has 38,000 rows against the test database's 264.

Order on the day: part 1 on the owner's word (it adds columns to existing prod tables) → a burrow
prod reaches runs this engine (glucose does) → owner stops the prod bot → part 2 → I push the bot →
owner starts it → the bot is seen to run → part 3 on the owner's word.

Way back, until part 3 has run: start the old bot. The old columns are intact (the new bot does not
write them, so labels changed after the switch would be the old ones again).

Rehearsed 2026-12-14 20:58: old columns put back on the test database, parts 1 and 2 run with the
test bot stopped, every id equal to what it was, part 2 refused a second run, the test bot started
on the new build WITH the old columns present (55 model types loaded), part 3 run with it up.
There are no backup tables any more (the old columns are the backup until part 3).

## 20. Fifth audit round and the Anima step cache (2026-12-14, evening)

Audit of bot 78bdf4fa / engine f04334a2 (Sonnet, unscoped). Fixed:

- **HIGH, cutover:** part 1 ends with a call to the fill, and could be run again between parts 2 and 3,
  putting the old columns' labels over what the new bot had written. The fill procedure itself now
  does nothing once `model_types_cutover_done` exists.
- **Cutover, old alias key:** part 2 dropped the old unique key of `embedding_aliases` before the new
  one was known to be addable, and left the old bot (which may be started again) without it. The old
  key now stays until part 3, which drops it before the columns; part 2 names a duplicate
  `(alias, model_type_id)` before trying the new key.
- **Cutover, forward after going back:** written at the head of part 2: stop the bot, drop
  `model_types_cutover_done`, run part 2 again (the old columns are the truth again after the old bot
  has run).
- **Web, flagged images:** the video first frame, video reference pictures and the img2img mask were
  not checked against the content filter's flag (and the mask not against being a video). One loader,
  `FoxImage.LoadStillInput`, for every image a web request names for a job.
- **Web limits:** `Generate:GetSettings` gives the caller's limits (not those of a user an admin reads);
  the page's markup has no limit numbers left; a saved size the account may no longer use snaps to the
  nearest allowed; dead `isPremium` / `userAccessLevel` removed. `Image:Put` takes Telegram's 20 MB.
- **Classifier 15:** more than forty single blocks is Flux.2 (a Flux.2 Dev LoKr was Hunyuan Video).
- **Uploads:** a duplicate is found before a burrow is asked; the draft's CivitAI suggestion is matched
  through `ResolveAsync`; "ZImage…" names are Z-Image whatever follows; retry comments corrected.
- **Z-Image failure slot** under a lock.

NOT changed, and why:

- `FoundRevision` stays 13: it is the revision from which an engine names an architecture only where a
  test found it, not "the newest". Two burrows of different revisions disagreeing is logged and falls
  back to the label.
- The several `HttpClient`s for burrow calls (LoRA detail, classify, archive, training) stay separate:
  they differ in timeout and lifetime, and joining them touches the trainer and the archive, which
  this work does not otherwise change.
- The CFG slider spans the bot's own 0 to 99.
- UI order follows the engine's enum order; `FoxSampler.IsPremium` is always false (older than this work).

**Anima step cache.** The incoherent Anima picture with `anima_furry_domain6` at weight 1 on glucose was
the First Block Cache: with the cache off the same seed is clean. `decide_skip` moved its baseline on
every step, so at threshold 0.15 it skipped every step the cap allowed (10 of 20); it now measures
against the last computed step (engine 1bfb1123), as ComfyUI's First Block Cache, EasyCache and TeaCache
do. Owner, 12-14: the saving (about 0.4 s a picture) is not worth it; the Anima step cache is OFF on
every burrow and for every job. Off by default in the engine (27d95af3) and in the configuration files
of glucose, Maltose and Sucrose (the latter two take effect at their next restart).

## 21. DONE ON PROD (2026-12-14, 22:13 to 22:25 CST); what changed after section 19

Section 19's order held, with these differences:

- Part 2 keeps the old alias key and only adds the new one; part 3 drops the old key with the old
  columns. Part 2 run after part 3 says the cutover is finished. The fill names every unmapped
  value at once.
- `model_types.lora_allow_request` (owner, 12-14; default 1): `/request` and an upload's Submit
  decline a LoRA whose base model's row has 0 (not a LoRA trained here). Read from the real row.
- Owner, 12-14: the bot does NOT look at the database's schema or the cutover's state, and never
  refuses to run in the middle of an update. `RequireCutoverAsync` (added on an audit's word) and
  the start-up ENUM comparison were both removed. Guards live in the SQL files only.
- Prod had one base model name the file lacked, `Kolors` (a test install on glucose that the prod
  bot registered by itself: prod `lora_info` 40352). Row 57 was added to part 1.

Prod, measured: part 1 0.6 s (bot up), part 2 0.37 s (bot stopped, marker 04:13:34 UTC), bot
started 22:14:41 CST on `d8415817` ("Model types: 56 loaded"), part 3 2.4 s (bot up). After it:
no old column, no helper table, 5 foreign keys, `uk_alias_scope` only. Owner: part 3 is run
straight after the bot is seen up, without waiting for a second word.

Engine `4787983c` on all five burrows the same evening, each checked by the running binary's
hash: glucose 21:52, sucrose 22:03, maltose 22:06, carbohydrate 22:09, LLM VM 22:31. The Anima
step cache is off on all of them (configuration, and the request field no longer turns it on).

Open for the owner: prod LoRA 40352 (the test install) to remove or keep; an unknown base model's
LoRA runs where the engine finds it fits, with no warning (designed fallback).
