# Local LLM in foxburrow — design

Status (2026-10-16): **design only; nothing below is implemented in foxburrow
yet.** The model is in production use today through vLLM on maltose-gpuvm (§3),
which stays live, and serves as the reference, until foxburrow replaces it.
Statements about foxburrow's present code were read from the source at commit
`fc2f12e0` and are cited `file:line`. Statements about the model were read from
its `config.json`, `processor_config.json` and `tokenizer.json`.

## 0. Owner decisions (2026-10-16)

- The chat model is **Gemma 4 26B-A4B** (the QAT q4_0 "unquantized" heretic
  build, converted to our own lossless int4, §2). Qwen is abandoned, including
  the small model. The architecture is **hard-coded** for now; we will
  fine-tune it ourselves for our niche use, so the weights change while the
  architecture does not.
- The **RTX 3090 Ti on maltose-gpuvm is LLM-only, 24/7.** Sharing one of the
  RTX 5090s between video and the LLM is a later topic, not part of this work.
- **API:** a fully OpenAI-shaped endpoint on the existing burrow HTTP server,
  with new INI settings and a **single shared API key for LLM requests**
  (separate from `api_token`).
- **Pre-encoded images:** the bot can send an image's vision encoding instead
  of the original PNG/JPEG when it has one. The bot grows a new
  **`VISION_ENCODER` queue type**, so images are encoded on any burrow. It then
  assembles the conversation and sends it to the normal LLM endpoint.
- **Encodings** are stored by the bot as blobs in a new table (§6.4). That
  table:
  - is kept forever and never pruned;
  - is partitioned automatically like `log` and `web_access_log`;
  - is keyed by the image's `sha1hash`, not its id;
  - has no user ownership. An encoding conceptually lives as long as any image
    with that hash does, but nothing is ever deleted, so no deletion is
    implemented.
- **Structured output uses xgrammar** until we design our own engine.
- **The queue type is `EMBED`.** The schema changes in §6.4 are agreed.
- **Images per message stay at 4.**
- **Raw images at the LLM endpoint:**
  - If that burrow has an encoder card defined, it encodes them there.
  - If it has none, the request is rejected.
  - The encode waits behind whatever that card is already processing, unless
    it fits and finishes in parallel without interrupting the current job.
- **Context: 64K**, adjustable in INI per card. The bot routes each
  conversation to whichever LLM card can handle it (§4.4).
- **The old captioning/VLM code is removed** ("never worked right"). The
  removal happens when implementation starts.
- **Schema changes are acceptable.** The queue type's name is too long; a
  shorter one is proposed in §6.3, along with every schema change.
- **Design only for now:** no implementation until the owner says so.
- Earlier requirements for this work, same day:
  - Quality first, speed second; then "ULTIMATE SPEED": 3-4 conversations in
    parallel at 24-32K context, custom kernels "no matter the cost".
  - Native vision; strong tool calling; structured output; no refusals; it must
    understand furry sexual vocabulary.
  - Images at `max_soft_tokens = 1120`. At 280 or 560 the model misreads male
    anatomy.
  - No queue: a request the local model cannot start at once is refused at
    once, so the bot falls over to its cloud models (busy hours spill to
    Venice/OpenRouter).
  - Vision encoding is a task any GPU can run, sharing cards with image
    generation. The bot dispatches it, optionally fanning one conversation's
    images out over several burrows (a setting), and caches each encoding with
    the image id so later conversations need no encoding and the bot never asks
    the LLM card whether something is cached.

## 1. Scope

In: one hard-coded model family (Gemma 4 26B-A4B text and vision); the serving
engine (continuous batching, paged KV, prefix caching, chunked prefill, CPU KV
tier, admission without queueing); the OpenAI chat API with streaming, tool
calls, structured output and reasoning; the vision encoder as its own job; the
bot's side (queue type, embedding cache, assembling requests); custom CUDA
kernels for the 3090 Ti (sm_86).

Out, for now: other LLM architectures; tensor or pipeline parallelism (the
VM's cards sit on PCIe 3.0 x8 behind a switch, no NVLink); audio (the
checkpoint has an audio tower; the bot sends no audio); training (separate
work; it must produce weights this engine loads unchanged).

The existing captioning/VLM code is unused in production (REQUIREMENTS 31) and
is removed completely (owner, 2026-10-16), together with everything that
serves only it. That covers `joycaption.cpp`, `qwen25_vl*.cpp`, `llama3.cpp`,
`llama3_tokenizer.cpp`, `llava_projector.cpp`, `siglip2.cpp`, `vlm_model.hpp`,
the `submit_caption` path, `[dirs] vlm` and the bot's `vlm` lane. Exactly what
is caption-only is established from the source at removal time. This engine is
new code and does not build on that code.

## 2. The model

From `config.json` (text_config / vision_config):

| | |
|---|---|
| Layers | 30: 25 sliding-window (window 1024), 5 global (indices 5, 11, 17, 23, 29) |
| Hidden | 2816; 16 query heads |
| Sliding layers | 8 KV heads × 256; RoPE theta 1e4 |
| Global layers | 2 KV heads × 512, `attention_k_eq_v` (K and V share one projection); RoPE theta 1e6, `proportional`, `partial_rotary_factor` 0.25 |
| MLP per layer | a dense MLP (intermediate 2112) and 128 experts (intermediate 704), top-8 routed |
| Vocabulary | 262,144; embeddings tied to the LM head; final logit soft-cap 30 |
| Vision tower | `gemma4_vision`: 27 layers, hidden 1152, patch 16, 3×3 pooling; variable resolution up to `max_soft_tokens` |
| Image tokens | `boi` 255999, image 258880, `eoi` 258882 |

Gemma-family details that silently produce plausible garbage when missed are
already documented for Gemma 3 in `include/foxburrow/gemma3_encoder.hpp:12-31`:
`(1 + weight)` RMSNorm gains, embedding × sqrt(hidden), norms on the way into
and out of each branch, and alternating attention schemes. Each must be
re-verified for Gemma 4, not assumed.

**Weights.** These are our conversion of
`llmfan46/gemma-4-26B-A4B-it-qat-q4_0-unquantized-uncensored-heretic`, made by
`~/quant/q4_0_convert.py` on maltose-gpuvm. It produces compressed-tensors
W4A16: symmetric int4, groups of 32, bf16 scales.
- **Lossless:** the QAT checkpoint already sits on a learned int4 grid, which
  the script recovers per group: the scale is max/k for k = 1..8, refined by
  least squares. 99.5% of groups are exactly on the grid.
- **Kept full precision:** linears that heretic moved off the grid (`o_proj` in
  layers 11-23), plus the routers, vision tower, embeddings and norms.
- About 16.7 GB on disk.

The engine loads this format and repacks it at load into the kernels' layout
(§7). A fine-tuned model goes through the same conversion. Fine-tuning that
touches the language model breaks the "on the grid" property, so the
conversion then becomes a real quantisation and needs its own quality check.

**Tokenizer.** `tokenizer.json` is a BPE model with 262,144 pieces, 514,906
merges and byte fallback; there is no SentencePiece `.model`. foxburrow already
has a Gemma 3 SentencePiece-BPE tokenizer (`include/foxburrow/gemma3_tokenizer.hpp`,
parsed from a `spiece_model` proto, merges driven by piece scores). Gemma 4
needs a loader for `tokenizer.json` (merge ranks), with token-for-token parity
against the reference tokenizer on real conversations. No new library is
needed. The special and user-defined tokens (turn markers, tool-call markers,
image markers, the thinking channel) come from `tokenizer.json` and
`chat_template.jinja`.

**Chat template.** `chat_template.jinja` (23 KB) is ported by hand to C++ for
this one model: system turn, tool declarations, tool calls and tool results,
images, and the thinking channel. Byte-for-byte parity with the Jinja render
on every message shape the bot sends is a hard requirement. A template that is
"close" degrades tool calling without any error.

## 3. Today's stopgap (vLLM on maltose-gpuvm) and what it taught

maltose-gpuvm (10.0.2.120) has an RTX 3090 Ti (24 GB) and an RTX 5070 (12 GB)
on PCIe 3.0 x8 behind a switch, no NVLink, and 62 GB of RAM (the owner offered
about 200 GB).

| Piece | What it is |
|---|---|
| `vllm@gemma26b-mainoff` (3090 Ti, :8002) | Our int4 weights, fp8_e5m2 KV, no vision tower (the tower is skipped in an EC consumer), 32 GiB CPU KV tier |
| `vllm@gemma26b-enc` (5070, :8001) | Encoder-only: writes each image's embedding to `/dev/shm/ec` for the main instance |
| `epd-proxy` (:8000) | Sends image requests to the encoder first, then everything to main; 503 when vLLM has anything queued |

Measured on the 3090 Ti (2026-10-16). **These are the numbers to beat:**

- **KV pool:** 152,867 tokens (4.67 × 32K) at fp8_e5m2, with the tower off the
  card.
- **Decode:** 146 tok/s single stream; 4 streams at once, 113 tok/s each;
  8 streams at once, 745 tok/s in total.
- **Cold prompt read:**
  - 15K tokens: 2.9 s (5,180 tok/s);
  - 27K: 6.5 s;
  - 30K: 7.6 s (3,970 tok/s).
- **Same prompt re-read from the prefix cache:** 0.23-0.39 s.
- **Image encode on the 5070:** about 1.5 s per image, 4 images in 5.8 s. The
  first image after a start is about 15-20 s of JIT.

Patches we had to make to vLLM 0.31 (`~/quant/patch_fp8_e5m2.py`):
- **fp8_e5m2 KV on Ampere.** Upstream refuses any fp8 below sm_89. The patch
  also has to keep the query in bf16.
- **Smaller attention tiles for the 512-wide global heads.** At tile 32 they
  need 112 KB of shared memory against sm_86's 99 KB, so the patch uses a
  16-wide tile and two stages. **This is the slow path the prompt-read kernel
  in §7 replaces.**
- **Skip the vision tower** in an encoder-cache consumer.
- **Publish the KV pool layout**, so the router can admit by exact block cost.

Lessons:
- **An encoder must hold every image of a request at once, or it can wait
  forever.** vLLM sizes its encoder cache to `--max-num-batched-tokens`; at the
  default 2,496, a 3-image request waited forever and every image request
  behind it waited too. Here a vision encode is a job of its own with a computed
  plan (§6), and must never wait on its own size.
- **Hybrid sliding-window caches hold far more cached prefix than the headline
  token count.** Admission and eviction must count blocks per group (§5.3),
  not tokens.
- **The CPU KV tier is bounded by host RAM, and by the per-user /dev/shm quota**
  that systemd ≥ 258 sets at 80% of the tmpfs size. Here it is pinned host
  memory owned by the burrow (§5.4), not a /dev/shm file.
- **Lossless PNG instead of JPEG quality 60 made no difference** to what the
  model read (owner, 2026-10-16). Vision quality is Gemma's own limit, which
  fine-tuning addresses, not the transport.

## 4. Where it lives in foxburrow

### 4.1 The LLM card

- **Configuration.** A `[llm]` INI section names the model directory, the card
  (GPU uuid) and the limits. The card's `[GPU-<uuid>]` section gets a new role:
  `role = llm`, extending `GpuRole { Primary, Aux, Mixed }` at
  `include/foxburrow/config.hpp:1114`.
- **An `llm` card runs nothing else.** Like the tagger (REQUIREMENTS 40) it is
  its own entity, not a lane stage.
- **Memory is one standing reservation in the arena's own ledger**
  (REQUIREMENTS 9): weights, the KV block pool, the CUDA-graph pool, and
  workspaces sized from the exact batch geometry. Nothing is allocated behind
  the arena's back.
- **The KV pool is whatever is left** after weights, graphs and workspace, with
  no fixed fraction. Its size in blocks is reported, as vLLM's
  `kv_cache_size_tokens` is today.
- **Loading at startup.** The card is loaded and graph-captured at startup and
  never evicted. A failed card goes through the existing recovery
  (REQUIREMENTS 39).

### 4.2 API

OpenAI-shaped, under the existing `/api/v1/` prefix gate. Base URL
`http://<burrow>:<port>/api/v1/llm`:

- `POST /api/v1/llm/chat/completions`: streaming (SSE) and non-streaming.
- `GET /api/v1/llm/models`.
- `POST /api/v1/llm/tokenize`: same shape as vLLM's, for tests.
- `PUT /api/v1/llm/embeds/<sha256>`: uploads a pre-encoded image (§6.3).

**Authentication.** `[llm] api_key` is accepted as `Authorization: Bearer`,
like `api_token`. Today the auth gate checks `api_token` on every request
before the body is read (`src/http_server.cpp:5442`, `auth_ok` at :3911). It
must instead choose the key by path: the LLM routes take `[llm] api_key` only;
everything else takes `api_token` only.

**Body size.** The ordinary 64 MiB body cap (`src/http_server.cpp:5479`)
applies.

**Streaming.** Each connection is served by a blocking per-connection loop
(`handle_one_request`, `src/http_server.cpp:5389`) with a deadline on each
read and write (`SocketDeadline`). SSE is a sequence of bounded writes on that
loop, one per batch of tokens. A client that disconnects or stalls aborts its
sequence and frees its blocks at once.

**Request fields** (the ones the bot uses, and what vLLM accepts):
- messages (text, `image_url` data URLs, `image_embeds`);
- `tools` and `tool_choice`;
- `response_format` (`json_object`, `json_schema`);
- `max_tokens` / `max_completion_tokens`;
- `temperature`, `top_p`, `top_k`, `seed`, `stop`, `stream`,
  `stream_options.include_usage`;
- reasoning on/off and effort;
- `user`.

**Response.** vLLM's shapes, including `reasoning_content` and streamed
`tool_calls` deltas. Usage reports prompt, cached-prompt and completion tokens.

### 4.3 Request path

1. Parse the request and validate it against the model's limits.
2. Images:
   - **`image_embeds` by reference:** look up the embedding by content hash in
     the LLM burrow's embedding store. A miss answers 409 `embedding_unknown`;
     the bot uploads it and resends.
   - **Inline `image_embeds`:** decode and check the shape and encoder
     identity.
   - **Raw image** (fallback, when the bot has no encoding yet), owner rule:
     - It is encoded on this burrow's encoder card if one is defined (the 5070
       on maltose-gpuvm), never on the `llm` card.
     - With no encoder card the request is rejected (400 `no_encoder`).
     - The encode is an ordinary `embed` job on that card. It waits behind
       whatever the card is running, unless its plan fits and runs in
       parallel without interrupting that work.
     - Its token count is known before encoding (from the image size and
       `max_soft_tokens`), so admission does not wait for it.
3. Render the chat template and tokenize; image placeholders are expanded to
   each embedding's exact token count.
4. Admission (§5.3): admitted (its blocks reserved) or refused at once. A
   request waiting on a raw-image encode holds its reservation, so nothing
   admitted after it can take its space.
5. The engine runs it; output is parsed (reasoning, tool calls) and streamed.

### 4.4 Context size and routing

- **Context per card.** Each `llm` card's context limit is set in its
  `[GPU-<uuid>]` section: `llm_context = 65536` (owner: 64K). It is the most
  one conversation may hold on that card. The KV pool is still everything left
  over, shared by all its conversations.
- **What each burrow reports per `llm` card** in its status: the context limit,
  the free blocks, the free sequence slots, and the block layout (so the bot
  can compute a request's exact cost the same way the card does).
- **How the bot routes:**
  - It sends a conversation to the burrow whose card can admit it now: its
    tokens are within that card's limit, and its blocks and a slot are free.
  - When no card can, the request goes to the cloud chain at once.
  - The card's own admission (§5.3) stays the final word. A request refused
    there because another bot request got in first moves on just the same.

## 5. The serving engine

### 5.1 Batching

- **Continuous batching:** every step runs the decode of all active sequences
  plus prompt-read chunks of new ones, up to a per-step token budget.
- **The budget is a measured setting:** prompt-read speed against the decode
  stall it causes for others.
- **Decode steps replay CUDA graphs** captured per batch size. Graph memory is
  arena-owned (REQUIREMENTS 9, 14).

### 5.2 KV cache

- **Blocks, two groups:**
  - **Sliding** (25 layers): a request holds at most window + in-flight tokens;
    blocks that fall out of the window are recycled.
  - **Global** (5 layers, K = V): one tensor per block, half of K+V.
- **fp8_e5m2 storage** (Ampere has no native e4m3), read and widened inside
  the attention kernels; the query stays bf16. Whether e4m3 converted in
  software reads better than e5m2 at the same size is to be measured.
- **Prefix caching:** a hash chain over full blocks, per group. A new turn of a
  conversation reuses everything up to its first changed block.

### 5.3 Admission: refuse at once, never queue

A request's cost is computed exactly, per group:

`min(ceil(tokens / block_size), per-request cap)`

where `tokens` = the prompt (template, tools, image tokens) + `max_tokens`, and
the cap is the sliding window plus the in-flight tokens for the sliding group.

- **Admitted** if a sequence slot is free and the blocks fit beside the
  requests already admitted. The blocks are reserved at that moment, so no
  later step can run out and no sequence is ever preempted. Prefix-cache hits
  reduce the cost only by blocks actually shared.
- **Refused at once with 503** otherwise; the body says which limit was hit.
  This is the bot's cue to move down its model chain.

The rule is the one prototyped in `~/vllm/conf/epd_proxy.py` on
maltose-gpuvm, which is not yet deployed there.

### 5.4 CPU KV tier

- Evicted prefix blocks go to **pinned host memory owned by the burrow**, sized
  in INI. A later turn's prefix comes back over PCIe instead of being read
  again.
- **What it costs is computed from the block layout, not estimated:** global
  blocks for every token of the prefix, sliding blocks only for its last
  window. Restore time is measured as part of validation.
- **Its pages must stay resident.** The owner offered about 200 GB of RAM on
  this VM.
- **Store and load are asynchronous** and overlap computation (REQUIREMENTS 16).

### 5.5 Sampling and stopping

- **Sampling:** temperature, top-p, top-k and seed on the GPU; logit soft-cap
  30 first.
- **Stopping:** end-of-turn, `max_tokens`, `stop` strings, and grammar
  completion.

### 5.6 Tool calls, structured output, reasoning

- **Tool calls.**
  - The parser for Gemma 4's tool-call syntax, which is defined by the
    template, turns it into OpenAI `tool_calls`, streamed as deltas.
  - **"Strong":** once the model opens a tool call, its arguments are
    constrained to that tool's JSON schema, so a malformed call cannot be
    produced.
- **Structured output.**
  - `response_format` `json_object` / `json_schema` constrain decoding with a
    token mask per step.
  - The mask is computed on the CPU while the GPU runs the step, then applied
    with the soft-cap.
  - **The engine is xgrammar** (owner, 2026-10-16), until we design our own.
    - It is Apache-2.0, a C++ core, and vLLM's default backend.
    - It compiles a schema into a byte-level pushdown automaton, precomputes
      the allow/deny answer for the roughly 99% of tokens that depend only on
      the grammar position, and checks the rest against the parser stack each
      step (about 40 µs per token).
    - **Its weakness:** a schema feature it does not support can leave the
      output under-constrained without any error. So every schema the bot uses
      (its tools and response formats) is compiled and checked when the burrow
      starts, and an unsupported feature fails loudly there.
    - XGrammar-2's tag-triggered grammar switching (a tool-call tag switches to
      that tool's argument schema) is the mechanism for strong tool calls.
- **Reasoning.** The thinking channel is returned as `reasoning_content` (vLLM
  shape), and the bot's effort setting is honoured.

## 6. Vision encoding as its own job

### 6.1 The job

A new job kind, `embed` (bot queue type `EMBED`, §6.3), in a model of its own.

**On the burrow:**
- Its stages are **preprocess** (CPU: resize, patchify, exactly as
  `Gemma4ImageProcessor`) and **encode** (GPU: tower + projector).
- **Placement** is on any card the INI permits for it, with exact resource
  plans like every stage (REQUIREMENTS 1, 2, 8).
- **The tower and projector are 573M parameters** (summed from the checkpoint's
  `vision` tensors), about 1.15 GB in bf16. It is a small resident model that
  shares cards with image generation.
- **No `llm` card ever runs it.**

**Over the wire:**
- It goes over the existing WebSocket submit path: `submit_<kind>` with params
  and one binary payload (`src/http_server.cpp:5307-5311`); the bot side today
  is `FoxBurrowWorker.SubmitTagAsync`, `FoxBurrowWorker.cs:1658`.
- The request carries the image bytes and `max_soft_tokens`.
- **The result** is one binary frame: the embedding, bf16
  `[tokens, 2816]`, about 6 MB for an image at 1120 soft tokens. A JSON
  envelope gives its shape, dtype, the preprocessing used and the encoder
  identity.

### 6.2 Encoder identity

An embedding is valid only for the encoder weights and preprocessing that made
it. **Identity** = digest of the tower and projector weights + `max_soft_tokens`
and processor version.
- The bot's cache key is (`images.sha1hash`, encoder identity). Every image row
  with the same bytes shares one encoding.
- After a fine-tune changes the tower, old encodings stop matching and are
  re-encoded on demand. They are never fed to the wrong encoder's LLM.
- The LLM burrow checks each embedding's identity against its own model.

### 6.3 The bot (`makefoxsrv`)

- **A new queue type, proposed name `EMBED`.**
  - Why that name: it is one word like `TAG`, `UPSCALE` and `VIDEO`, it names
    what the job produces (an image embedding, sent to the LLM as
    `image_embeds`), and it can't be confused with video encoding (NVENC),
    which "ENCODE" would be.
  - It goes in `QueueType` (`FoxQueue.cs:45-59`) and is dispatched like `TAG`:
    to the least-loaded burrow card permitted to embed.
  - Optional fan-out: one conversation's images go to several burrows at once,
    by a setting.
  - Queue-table access goes through `FoxQueue` only.
- **The encoding cache:** the table `images_embeddings` below, keyed by
  (`sha1hash`, encoder identity). The bot alone knows what is encoded.
- **Assembling a request:** each image that has an encoding is sent as
  `image_embeds`, by reference after a one-time `PUT /api/v1/llm/embeds/<sha256>`
  upload. Otherwise the original JPEG is sent.
  - Sending by reference avoids resending about 6 MB (8 MB as base64) per image
    on every turn.
  - The LLM burrow keeps uploaded embeddings in a bounded, content-addressed
    host-RAM store.
- **A new provider entry** for the foxburrow endpoint in the bot's model chain.
  A 503 from admission advances the chain at once, as it does for vLLM's router
  today.

### 6.4 Schema changes (bot database, MariaDB 12.3.3)

Read from the test database on 2026-10-16. Each change is applied to test and
prod, on the owner's order only, with every column commented.

**1. `queue.type`: append `'EMBED'`.**
- Today it is `enum('UNKNOWN','TXT2IMG','IMG2IMG','UPSCALE','BGREMOVE','TAG','VIDEO','TRAIN')`.
- Appending at the end of an ENUM is a metadata-only change in MariaDB. Run it
  with `ALGORITHM=INSTANT, LOCK=NONE` so it fails instead of silently rebuilding
  prod's very large `queue` table.
- The one risk is the metadata lock: the ALTER waits for running transactions
  on `queue`, and new queries queue behind it while it waits. Run it with a
  short `lock_wait_timeout` (a few seconds) and retry rather than stall prod.
- Inserting the value anywhere but last forces a full table rebuild. Never.

**2. A new table `images_embeddings`**, one row per (image bytes, encoder),
kept forever:

| Column | Type | Meaning |
|---|---|---|
| `sha1hash` | char(40), defined exactly like `images.sha1hash` | the image bytes encoded; joins to every `images` row with that hash |
| `encoder` | binary(32) | encoder identity (§6.2): sha256 of tower + projector weights and the preprocessing settings |
| `date_added` | datetime | when it was encoded, UTC (FoxClock); **the partition key** |
| `tokens` | int unsigned | rows of the embedding (soft tokens) |
| `dims` | smallint unsigned | width of each row (2816) |
| `dtype` | enum('BF16') | element type |
| `data` | longblob | the embedding, `tokens × dims` elements, row-major |
| `sha256` | binary(32) | of `data`: integrity check and the key for the LLM burrow's by-reference upload |

**Partitioning** works like `log`, `queue_stages` and `web_access_log`:
- `PARTITION BY RANGE (TO_DAYS(date_added))`, listed in
  `FoxDB.PartitionConfig` (`FoxDB.cs:52-59`) with no retention drop.
- Partitions are added ahead by the startup check and the hourly cron
  (`FoxDB.cs:102-179`).
- **Granularity: monthly, not daily.** A lookup by hash cannot be narrowed to
  one partition (the partition key is the date, not the hash), so it probes
  every partition's index. Monthly keeps that to 12 probes a year; daily would
  be 365.

**What partitioning rules out (MariaDB):**
- **No foreign keys.** MariaDB does not allow foreign keys on partitioned
  InnoDB tables. So `sha1hash` is a plain column with no FK to `images`, as the
  owner allowed. (`images.sha1hash` is indexed but not unique; an FK to it
  would have been possible on an unpartitioned table.)
- **No unique key on (`sha1hash`, `encoder`) alone.** Every unique key must
  include the partition column, so the primary key is
  `(sha1hash, encoder, date_added)`. That is also the lookup index: its first
  two columns are the cache key.
  - The database therefore cannot stop two rows for the same image and encoder
    in different months. The bot does: it encodes each (`sha1hash`, encoder)
    at most once at a time, and checks for an existing row before queueing an
    `EMBED` job.
  - A duplicate that still gets in is harmless: both rows hold the same
    encoding, and a lookup takes either.

**Lookup cost.**
- The primary-key B-trees stay tiny. In the DYNAMIC row format each 6.3 MB
  `data` value lives off-page, so a leaf entry holds only the key, the small
  columns and a 20-byte pointer: roughly 100-150 bytes a row, about 150 MB of
  index for a million encodings. That stays in the buffer pool.
- A point lookup on (`sha1hash`, `encoder`) is then one in-memory B-tree
  descent per partition: about 12 a year, still under a millisecond in total.
- **Existence checks select only the small columns** (`tokens`, `sha256`), never
  `data`. Reading `data` pulls the 6.3 MB off-page chain, and happens only when
  an encoding is actually sent.
- The bot also keeps the (`sha1hash`, encoder) pairs it knows exist in memory,
  so the turns of one conversation don't query the table at all (§6.5).
- If probing every partition ever shows up in measurements, the remedy is a
  small unpartitioned table mapping (`sha1hash`, `encoder`) to `date_added`.
  It gives a lookup that touches exactly one partition and a real unique key.
  It isn't needed at this size.

Other notes:
- `longblob` rather than `mediumblob`: an encoding at 1120 soft tokens is
  6.3 MB, and `mediumblob` stops at 16 MB.
- `max_allowed_packet` is 1 GB, so rows of this size pass.
- **Size: about 6.3 MB per encoded image; 1,000 distinct images are about
  6.3 GB** in the database, binary logs and snapshots, kept forever.
- **No user column:** an encoding belongs to the bytes, not to whoever sent
  them. Rows are never deleted.

**3. `llm_providers`: say how a provider is reached.**
- Today a provider is one fixed `api_url` with one `access_token`. The
  foxburrow endpoint has no fixed URL: the bot picks the burrow per request
  (§4.4).
- Add `kind enum('OPENAI','BURROW') NOT NULL DEFAULT 'OPENAI'`. For `BURROW`,
  `api_url` is unused and `access_token` is the shared `[llm] api_key`.
- It is a small table, so the ALTER takes no meaningful lock.
- `llm_models` / `chatbot_llm_models` need no change: the local model is one
  more row, sorted into the chain like the others.

### 6.5 What the bot remembers in memory

One in-process map, filled and read through FoxDB (the one DB path):

`(sha1hash, encoder) → { tokens, sha256 }`

- **Positive only.** An entry means "this row exists". It is added when an
  `EMBED` job's result is written, or when a table lookup finds a row.
- **It can never go stale.**
  - Rows are never deleted.
  - The encoder identity is part of the key, so a fine-tuned encoder simply
    misses and gets new encodings.
  - A miss always falls back to the table.
- **Never the 6.3 MB `data`:** about 150 bytes an entry, so it can hold every
  encoding there is (a million entries is about 150 MB) without eviction.
  It starts empty at each restart and refills as images come up.
- **Encodes in progress:** a second map, (`sha1hash`, encoder) → the pending
  `EMBED` job. A conversation needing an image that is already being encoded
  waits on that job instead of queueing another, which is how duplicate rows
  are prevented (§6.4).
- **Uploads to LLM burrows:** a third map, (burrow, `sha256`) → uploaded. That
  burrow's embedding store is RAM only, so after a burrow restart its 409
  `embedding_unknown` clears the entries for that burrow; the bot reads `data`
  from the table, uploads it again and resends.
- **Assembling one turn:**
  1. Look up the conversation's images (at most 4) in the first map; ask the
     table only for misses.
  2. Queue `EMBED` jobs for images still not encoded, or join ones already
     pending, or send those images raw (§4.3).
  3. Read `data` only for encodings this burrow doesn't have yet.

## 7. Kernels (sm_86, RTX 3090 Ti)

Ordered by expected gain. Each is measured against §3's numbers before and
after, on the real endpoint (REQUIREMENTS 29).

1. **Prompt-read attention for the 512-wide global heads.** A FlashAttention-2
   style kernel that splits the head dimension across warps so the tiles fit
   in 99 KB of shared memory at full width. It reads fp8_e5m2 K/V blocks
   directly from the paged cache.
   - Replaces vLLM's tile-16 fallback, which is the likely cause of prompt-read
     speed falling from 5.2K to 4.0K tok/s as prompts grow.
   - The sliding layers (256-wide heads, window 1024) get their own instance.
2. **int4 W4A16 GEMM for dense layers** (q/k/v/o, dense MLP): Marlin-style
   mma.sync with cp.async pipelining, weights repacked at load.
   `src/nvfp4_w4a16.cu` and the vendored SageAttention primitives
   (`src/sage/mma.cuh`, `cp_async.cuh`) are existing starting points in the
   tree.
3. **Fused MoE int4.**
   - Router top-8, token permutation, then a grouped GEMM over the 128
     experts (gate/up fused with GeGLU, down with the weighted un-permute).
   - Decode at 1-16 sequences is limited by memory reads: the routed experts
     plus the dense layers, roughly 4B active parameters at int4 per step.
4. **Decode attention** over the paged fp8 cache, split along the sequence for
   long contexts (flash-decoding), one kernel per group type.
5. **Fusions:** RMSNorm (`1 + w`) with residual add; RoPE (partial,
   proportional) with the K/V cache write; soft-cap with sampling;
   embedding × sqrt(hidden).

Profiling first decides the order between 1-3: a per-kernel timeline of a cold
27K prompt read and of an 8-stream decode.

## 8. Validation

- **Tokenizer:** token-for-token against the reference tokenizer on 10,000
  real bot prompts (test DB), including tool and image turns.
- **Template:** byte-for-byte against the Jinja render for every message shape
  the bot sends.
- **Forward pass:** per-layer activations and final logits against the vLLM
  reference on fixed prompts. Greedy decodes must match token for token over
  the first 256 tokens, and top-5 logits must agree within the dtype's
  tolerance.
- **Vision:** embeddings against vLLM's for the same image (the
  `/dev/shm/ec` files are a ready reference), then the owner's test images
  through the whole path.
- **Tools and structured output:** a suite built from real bot conversations:
  every call parses, every argument set validates against its schema, and
  `response_format` outputs always validate.
- **Admission:** no request ever waits; refusals happen exactly when the
  blocks or slots are exhausted; no preemption under a 16-stream burst.
- **Performance:** §3's table, on the endpoint, through the bot (the real
  workload).

## 9. Open decisions (owner)

Decided on 2026-10-16 (§0):
- encodings stored as blobs in a new table;
- raw images encoded on the burrow's encoder card, or rejected if it has none;
- 64K context, per card in INI;
- the captioning/VLM code removed;
- schema changes allowed.

Also decided later the same day:
- xgrammar, until we design our own engine;
- the name `EMBED` and the §6.4 schema changes;
- 4 images per message;
- encodings kept forever in a monthly auto-partitioned table, keyed by
  `sha1hash`.

Nothing is open for now. New questions are added here as the design goes on.

## 10. Work order

Not started: the owner's order is design only for now.

0. Remove the captioning/VLM code (§1).
1. Weights loader + repack; tokenizer and template with parity; text-only
   forward pass with simple correct kernels; logit parity with vLLM.
2. Engine: paged KV (two groups), prefix cache, continuous batching, chunked
   prompt read, CUDA graphs, admission, CPU tier; the OpenAI endpoint with
   streaming and the `[llm]` key.
3. Tool calls, reasoning, structured output.
4. `embed` job, embedding store and upload route; the bot's `EMBED` queue
   type, `images_embeddings`, request assembly and routing by card capacity.
5. Kernels, in the order profiling gives.
6. Side by side with vLLM on maltose-gpuvm, then the bot switches over; vLLM
   is removed only after foxburrow matches it on quality and beats it on speed.
