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
- **Encodings live only in the bot's RAM, for a few hours (§6.4).** This
  replaces the earlier decision for a database table.
  - Re-encoding is cheap, and a table could not stop duplicate rows once it was
    partitioned.
  - Burrows don't hold them: burrow RAM is needed for model weights, and any
    burrow may encode while any other runs the conversation.
  - The key is the image's `sha1hash` (plus the encoder identity), with no user
    ownership.
- **Structured output uses xgrammar** until we design our own engine.
- **The queue type is `EMBED`.** The schema changes in §6.5 are agreed.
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

**Authentication.** `[llm] api_key` is accepted as `Authorization: Bearer`,
like `api_token`. Today the auth gate checks `api_token` on every request
before the body is read (`src/http_server.cpp:5442`, `auth_ok` at :3911). It
must instead choose the key by path: the LLM routes take `[llm] api_key` only;
everything else takes `api_token` only.

**Body size: no fixed cap on the LLM route** (owner, 2026-10-16: it must carry
a full 64K context, with room for 256K on better hardware).
- Every other route keeps the ordinary 64 MiB cap
  (`src/http_server.cpp:5479`). The LLM route gets its own body path, as LoRA
  upload already does (`src/http_server.cpp:5451-5477`).
- **Where the bytes are.** Text is small: 64K tokens is about 0.25 MB of JSON,
  256K about 1 MB. Inline image embeddings are what is big: the encoder's
  native 1152 bf16 values per image token (§6.1), 2.3 KB raw, 3.1 KB in
  base64.
- **The limit is computed, not fixed.** It is the body of a request whose
  every token, up to the largest `llm_context` of this burrow's cards, is an
  inline image token, plus the text and JSON around it:
  - at 64K, about 150 MB raw, about 200 MB as base64;
  - at 256K, about 600 MB raw, about 800 MB as base64.

  The bot itself sends at most 4 images (about 14 MB), so it never comes near
  this limit; it bounds a broken or hostile client, nothing more.
- **The burrow never holds the whole body.**
  - The JSON is parsed as it arrives: nlohmann's SAX interface over the socket
    stream.
  - Each `image_embeds` string is base64-decoded into its pinned staging buffer
    as soon as it is complete, then dropped. At most one image's string (3.4 MB)
    is held at a time, plus the text.
  - Staging comes from the arena-owned pinned pool (REQUIREMENTS 9, 16).
  - Admission (§5.3) runs once the body is parsed, since text after the last
    image counts too. A refused request releases its staged embeddings at once.
    That is why the bot sends images by reference first (§6.4): a request that
    is going to be refused has not carried their bytes.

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
2. Images. The LLM burrow keeps no embeddings beyond the request that brought
   them.
   - **`image_embeds` by reference** (`sha256` and token count only): usable
     only if the card's prefix cache (§5.2) already holds that image's
     positions in this conversation. That is the normal case for every turn
     after an image first appears.
     - If any referenced image is not covered, the burrow answers **409
       `embeddings_needed`** at once, listing the missing hashes, before
       admission reserves anything.
     - The bot resends the same request with those embeddings inline.
   - **Inline `image_embeds`:** the bytes in the request, base64 as in vLLM's
     shape: about 3.4 MB per image, 14 MB for four (body size: §4.2). The
     burrow decodes them as they arrive, checks shape and encoder identity, and
     frees them once that request's prompt has been read.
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
  - **Image positions must be part of the hash.** Every image's placeholder
    tokens are the same token id, so a block holding image tokens hashes that
    image's embedding `sha256` along with the token ids. Without that, two
    different images in the same place would share cached KV.
  - This is also what lets a later turn refer to an image by hash alone
    (§4.3).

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
  `Gemma4ImageProcessor`) and **encode** (GPU: the vision tower and its 3×3
  pooler, plus the tower's standardisation when the config enables it).
- **The encoder stops at the tower's native width, 1152** (owner,
  2026-10-16). It does not run the projector.
  - Gemma 4's projector (`Gemma4MultimodalEmbedder` in vLLM's `gemma4_mm.py`)
    is an RMSNorm without weights followed by one linear 1152 → 2816.
  - A linear map adds no information, so its 2816-wide output carries nothing
    the 1152-wide input lacks. It is 3.2M parameters.
  - **The projector belongs to the LLM card**, which applies it to every
    embedding it receives.
  - This cuts what is sent and cached from 6.3 MB to 2.6 MB per image.
- **What widening on the LLM card costs:**
  - **Compute:** about 7.3 GFLOP per image (1,120 × 1152 × 2816 × 2), roughly
    0.1-0.3 ms on the 3090 Ti, about 1 ms for four images including the norm
    and launch. Against the roughly 0.2 s per image the model then spends
    reading those 1,120 tokens, that is about 0.1%.
  - **VRAM:** 6.5 MB of resident projector weights, about 170 tokens of KV
    cache out of 152,867. Per image in flight there is a 2.6 MB narrow input
    beside the 6.3 MB wide output the LLM needs anyway, freed once that image's
    prompt is read.
  - **It runs only when the card first sees an image.** Later turns hit the
    prefix cache by hash (§5.2) and project nothing.
- **It is also what the slow bus wants.**
  - maltose-gpuvm's cards share PCIe 3.0 x8 through a congested switch, which
    tops out around 6-6.5 GB/s and is less in practice. Only the narrow 2.6 MB
    crosses it; the 6.3 MB wide form is made on the card and never travels.
  - Even at a pessimistic 2-3 GB/s that is about 1 ms an image, against 2-3 ms
    wide.
  - The heavy user of that bus is the CPU KV tier (§5.4), restoring tens to
    hundreds of MB per conversation, not images.
  - The real bandwidth through the switch has not been measured. It is
    measured during validation (§8), and the KV tier's transfers are planned
    from that measurement, not from these figures.
- **And what the network wants:** the bot sends 3.4 MB of base64 per image
  instead of 8.4 MB. On 1 GbE that is about 27 ms against 67 ms per image.
- **Placement** is on any card the INI permits for it, with exact resource
  plans like every stage (REQUIREMENTS 1, 2, 8).
- **The vision tensors total 573M parameters** (summed from the checkpoint),
  about 1.15 GB in bf16; all but the projector's 3.2M is the tower. It is a
  small resident model that shares cards with image generation.
- **No `llm` card ever runs the tower.**

**Over the wire:**
- It goes over the existing WebSocket submit path: `submit_<kind>` with params
  and one binary payload (`src/http_server.cpp:5307-5311`); the bot side today
  is `FoxBurrowWorker.SubmitTagAsync`, `FoxBurrowWorker.cs:1658`.
- The request carries the image bytes and `max_soft_tokens`.
- **The result** is one binary frame: the embedding at the tower's native
  width, bf16 `[tokens, 1152]`, 2.6 MB for an image at 1120 soft tokens. A
  JSON envelope gives its shape, dtype, the preprocessing used and the encoder
  identity.

### 6.2 Encoder identity

An embedding is valid only for the encoder weights and preprocessing that made
it. **Identity** = digest of the tower weights (with its pooler and
standardisation parameters) + `max_soft_tokens` and processor version.
- The bot's cache key is (`images.sha1hash`, encoder identity). Every image row
  with the same bytes shares one encoding.
- The projector was trained against one tower. So the LLM model declares the
  encoder identity its projector accepts, and the LLM burrow refuses an
  embedding with any other identity.
- After a fine-tune changes the tower, old encodings stop matching and are
  re-encoded on demand. A fine-tune that changes only the projector changes the
  LLM model, not the encoder, and the cached encodings stay valid.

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
- **The encoding cache** is in the bot's RAM (§6.4). The bot alone knows what
  is encoded.
- **A new provider entry** for the foxburrow endpoint in the bot's model chain.
  A 503 from admission advances the chain at once, as it does for vLLM's router
  today.

### 6.4 The bot's encoding cache (RAM only)

**Why RAM only:**
- Re-encoding is cheap. Measured on the 5070 through vLLM: about 1.4 s per
  full-size image, 5.8 s for four on one card, about 1.5 s with the four fanned
  out to four cards. A few dozen images an hour is under a minute of encoder
  time.
- A stored table brought duplicate rows it could not prevent, once partitioned.
- Burrow RAM is for model weights.
- The encoding burrow and the LLM burrow are usually different machines, so
  the bot is the one place both sides meet.

**What it holds:**

`(sha1hash, encoder) → { data (bf16 [tokens, 1152]), tokens, sha256, last used }`

- `sha1hash` is `images.sha1hash`: every image row with the same bytes shares
  one entry. There is no user ownership.
- **Two settings in the `FoxSettings` table**, reloadable live, named in its
  PascalCase style:
  - **`LLMEmbedCacheHours`, default 12:** an entry expires 12 hours after its
    last use. An active conversation's images never expire.
  - **`LLMEmbedCacheMB`, default 8192 (8 GiB):** a hard cap on the cached
    bytes. When it is reached, the least recently used entry goes first. At
    about 2.6 MB per image, 8 GiB holds about 3,300 images. The default will
    be adjusted from measurements of the prod bot host's RAM; the prod bot has
    had memory-growth trouble before, so the cap is never exceeded.
  - The cap is in MiB so the value fits the int settings the table already
    carries (`FoxSettings.Get<int>`).
- **Nothing is persisted.** A restart starts empty, and images are re-encoded
  as they come up.

**Encodes in progress:** a second map, (`sha1hash`, encoder) → the pending
`EMBED` job. A conversation needing an image already being encoded waits on
that job instead of queueing another.

**Assembling one turn:**
1. For each of the conversation's images (at most 4), look up the cache.
   For a miss, queue an `EMBED` job, or join one already pending; with fan-out
   on, the misses go to different burrows at once.
2. Send the request with every image **by reference** (`sha256` and token
   count). On a later turn of the same conversation the LLM card's prefix cache
   already covers them, so no image bytes cross the network.
3. On **409 `embeddings_needed`**, resend at once with the listed images inline
   from the cache.
   - That happens for an image the LLM card has not seen yet, or after its
     cached KV was evicted or the burrow restarted.
   - If one has meanwhile left the bot's cache, it is re-encoded first.
4. The bot also remembers which images it has sent to which LLM burrow (a
   small map, cleared for a burrow on its restart). An image's first turn on a
   burrow goes inline straight away, with no bounce.

### 6.5 Schema changes (bot database, MariaDB 12.3.3)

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

**2. `llm_providers`: say how a provider is reached.**
- Today a provider is one fixed `api_url` with one `access_token`. The
  foxburrow endpoint has no fixed URL: the bot picks the burrow per request
  (§4.4).
- Add `kind enum('OPENAI','BURROW') NOT NULL DEFAULT 'OPENAI'`. For `BURROW`,
  `api_url` is unused and `access_token` is the shared `[llm] api_key`.
- It is a small table, so the ALTER takes no meaningful lock.
- `llm_models` / `chatbot_llm_models` need no change: the local model is one
  more row, sorted into the chain like the others.

## 6A. Integration with foxburrow's scheduler, arena and host memory

Read from the source at `fc2f12e0`.

### 6A.1 EMBED is an ordinary job

**Stages.** One `embed` job:
- **preprocess** on the CPU: decode, resize, patchify;
- **encode** on the GPU: the vision tower and pooler (§6.1).

The encode stage is placed like an SDXL stage:

- **Plans.** It offers `StageResourcePlan` alternatives with exact bytes
  (`stage_resource_plan.hpp:76-176`):
  - `resident_weights_bytes`: the tower, about 1.15 GB in bf16;
  - workspace from this image's patch count, never a constant;
  - `retained_components`: the tower's `ContentKey`.

  A batched alternative carries several images in one pass.
- **Placement and eviction.** `score_and_pick` / `select_stage_resource_plan`
  price:
  - the tower's upload when it is not resident;
  - the eviction it forces: bytes × heat per victim, re-buy cost weighted by
    measured demand (`eviction_market.hpp`).

  A card with room, or with the tower already on it, wins over displacing a
  hot checkpoint.
- **Residency.** The tower is an ordinary resident component with its own
  heat. It stays warm on cards that embed often and is evicted like any
  component when accepted work needs the space (REQUIREMENTS 11). Its host
  master lives in a `[cache-N]` pool under a new model type.
- **Priority.** The bot supplies the tier and an urgency budget like every
  job (`Schedulable::tier`, `urgency_budget_ms`, `wait_ms`, `scheduler.hpp:46-58`).
  - A conversation is waiting on it, so the budget is short, and the existing
    forcing rule applies once the wait crosses its threshold.
  - Its own `SchedulingClass::Embed` (`job.hpp:58`). `Caption` leaves with the
    VLM code.
- **Overlap (owner, 2026-10-16).**
  - EMBED overlaps other work on a card **only when that card has parallel
    slots configured** (`parallel_stages` > 1), within its combined plans
    (REQUIREMENTS 21), under its own `max_parallel` type cap (`embed`,
    `gpu.hpp:462-473`).
  - On a single-slot card it waits its turn like any job: the smaller 12 GB
    cards struggle to do useful work with one task, and EMBED must not make
    that worse.
  - This is the owner's raw-image rule of §4.3 as well.
- **Output.** Copied off the card through the pinned staging ring's
  device-to-host path (`PinnedStagingRing::copy_d2h`, `pinned_staging.cpp:487`)
  and returned as one binary WebSocket frame.

### 6A.2 The LLM card: a seat, shaped to share later

**Now: an LLM seat, modelled on the tagger's seat** (`gpu.hpp:246-280`).
- At startup a `role = llm` card takes one standing execution claim in the
  allocator's own ledger (`VmmSpace::claim_execution`, `vmm_space.hpp:312`).
  It covers:
  - durable: the weights, the CUDA graphs, the KV pool;
  - workspace: the largest batch's, from the plans.
- It loads the weights, captures the graphs and runs one warm-up step.
- It runs on its own lane thread and CUDA streams, beside the card's scheduler
  slots.
- Every projection, `/vram` figure and headroom number counts the claim;
  nothing can evict it; the card's stage scheduler places nothing else there.

**How video shares a card today:**
- A per-card job reservation holds `video:1` from text encode through denoise,
  decode and NVENC (`gpu.hpp:910-925`).
- H3 unloads its text encoder before loading the DiT.
- A foreign video DiT is evicted before a DiT loads.
- A video OOM triggers the stop-advertising → grace → destroy → retry sequence
  (`video_preemption.hpp`).

**Shape now, for sharing a card with video later** (not built until the
custom API):
1. **The KV pool is a separate, resizable claim**, built of granule-aligned
   segments (2 MiB VMM granules) the engine can return to the arena.
   - The engine exposes a capacity setting, in blocks. To shrink it:
     - drops cached-only blocks (to the RAM tier);
     - refuses new conversations that would not fit;
     - releases each segment once no running sequence uses it.
   - An admitted sequence is never cancelled (REQUIREMENTS 12); new work spills
     to the cloud while the memory is lent.
2. **No allocation outside the seat's claims**, ever (REQUIREMENTS 9). That is
   what makes resizing a policy, not a rewrite.
3. **Admission reads its capacity from the card**, not a constant. Today that
   is the whole card. Later it is the card less what a video job reservation
   holds.
4. **Decode runs on a high-priority CUDA stream**, so on a shared card the
   GPU interleaves short decode kernels between long DiT kernels.
5. **The weights sit in an ordinary resident slot**, pinned for now. A later
   shared-card policy may make them evictable, priced by the eviction market
   at their 15 GB re-upload.

With the custom API, LLM requests arrive as jobs with urgency, and the burrow
can arbitrate between the LLM and video.

### 6A.3 Memory: card, RAM, staging

Foxburrow's host caches are pageable RAM in one host memory domain: pool sizes
are retention preferences, and cache yields to accepted work
(`model_cache.hpp:1-5`, `config.hpp:126-153`). **The only page-locked memory
is each card's staging ring** (`config.hpp:231-244`). The LLM keeps to that:

- **LLM weights live only on the card (owner, 2026-10-16).**
  - The card is dedicated and its weights never unload, so no host master is
    retained.
  - They are read from disk through the staging ring at load, and the host
    copy is released as each tensor reaches the card.
  - A GPU recovery (REQUIREMENTS 39) reloads them from disk. That is slower,
    and accepted in exchange for about 15.5 GB of host RAM.
- **The vision tower's host master stays in a `[cache-N]` pool**, because any
  permitted card may need to load it.
- **GPU KV pool and prefix cache:** inside the seat's claim (§5.2).
- **RAM KV tier (owner, 2026-10-16):** a new host pool type (`llm_kv`) in the
  existing host memory domain.
  - It is pageable, sized as a retention preference, and yields to accepted
    work like every cache (REQUIREMENTS 10).
  - Blocks move both ways through the LLM card's staging ring; that card has no
    other traffic.
  - Restoring a 32K-token conversation moves about 270 MB: every token of the
    5 global layers, plus the last 1,024-token window of the 25 sliding layers,
    if K = V is stored once. That is about 45 ms over x8 Gen3, plus a pipelined
    copy into the staging buffers, against about 8 s to re-read it.
  - A dedicated pinned tier (no CPU copy, but RAM that cannot yield or be
    swapped) is reconsidered only if measurement shows the staging ring is the
    limit. The first remedy then is a deeper ring on that card, which is the same
    mechanism.
- **Incoming image embeddings** are staged through the same ring per request
  and freed after the prompt is read.
- **No `/dev/shm`, no files.** vLLM needed them only because it is several
  processes (a shared offload mmap between workers, an encoder-to-main
  handoff). The burrow is one process.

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
- **Bus:** host↔card bandwidth for each card on maltose-gpuvm through its PCIe
  switch, alone and with both cards busy. The CPU KV tier and embedding staging
  are planned from these numbers.

## 9. Open decisions (owner)

Decided on 2026-10-16 (§0):
- encodings stored as blobs in a new table;
- raw images encoded on the burrow's encoder card, or rejected if it has none;
- 64K context, per card in INI;
- the captioning/VLM code removed;
- schema changes allowed.

Also decided later the same day:
- xgrammar, until we design our own engine;
- the name `EMBED` and the §6.5 schema changes;
- 4 images per message;
- encodings cached only in the bot's RAM for a few hours, keyed by `sha1hash`
  and encoder identity, never on burrows and never in the database. This
  replaced a forever table, which could not stop duplicate rows once
  partitioned.

Also decided: EMBED overlaps other work only on cards with parallel slots; LLM
weights live only on the card, with no host master (§6A).

Also decided: the RAM KV tier is a pageable `llm_kv` host pool in the existing
host memory domain, moved through the LLM card's staging ring (§6A.3).

Nothing is open for now.

## 10. Work order

Not started: the owner's order is design only for now.

0. Remove the captioning/VLM code (§1).
1. Weights loader + repack; tokenizer and template with parity; text-only
   forward pass with simple correct kernels; logit parity with vLLM.
2. Engine: paged KV (two groups), prefix cache, continuous batching, chunked
   prompt read, CUDA graphs, admission, CPU tier; the OpenAI endpoint with
   streaming and the `[llm]` key.
3. Tool calls, reasoning, structured output.
4. `embed` job; `image_embeds` by reference and inline with the 409
   `embeddings_needed` exchange; the bot's `EMBED` queue type, its RAM
   encoding cache, request assembly and routing by card capacity.
5. Kernels, in the order profiling gives.
6. Side by side with vLLM on maltose-gpuvm, then the bot switches over; vLLM
   is removed only after foxburrow matches it on quality and beats it on speed.
