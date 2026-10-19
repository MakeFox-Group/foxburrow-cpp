# LLM engine: implementation progress

The design is `docs/LLM_DESIGN.md`; its §10 work order is followed here. This
file records what exists, how it was checked, and what is next, so the work
can be resumed from the repository alone.

Development host: maltose-gpuvm (10.0.2.120), checkout `~/dev/foxburrow-cpp`,
build `build/` (gcc 15, CUDA 13.4, libtorch 2.13 in `~/libtorch-2.13`). The
glucose checkout is kept on the same commit through `origin main`; the
running glucose burrow is not touched by this work.

Model files on the VM: `~/models/gemma4-26b-qat-heretic-w4g32` (the served
int4 checkpoint), `~/models/gemma4-26b-qat-heretic-bf16` (its bf16 source).
The vLLM venv (`~/vllm/.venv`) stays as the parity reference. GPU 0 is the
RTX 3090 Ti (the LLM card), GPU 1 the RTX 5070.

## Step 0

- **VLM captioner removed** (JoyCaption, Qwen2.5-VL, Llama 3, LLaVA
  projector, SigLIP 2, NF4 kernels, `submit_caption`, the REST caption
  route, the `caption` job kind, the `vlm` capability and lane, `[dirs] vlm`,
  the VLM model role and subkinds, the caption stage kinds). Builds clean.
  - A fleet INI written before the removal still boots: `vlm`, `vlms`,
    `vlm_caption` and `caption` in `deny_capabilities`, op lists,
    `allow_models`/`deny_models`, `[cache-N] types`, `[type-vlm]` and
    `[dirs] vlm` are ignored with a warning naming the line to delete
    (`retired_config_name`, `config.cpp`). An `allow_ops` naming only the
    captioner is refused, since an empty allow list would allow everything.
  - Status reports no longer carry a `caption` endpoint, job kind or lane.
    The bot reads those with defaults, so nothing breaks; its caption code
    is removed in the bot-side step.
- **Corpus builder (§8A): not started.** It must share the bot's
  prompt-building code, including the static-first order (§6B.2), so it is
  built in the bot repository with the bot-side changes.

## Step 1

- **Tokenizer** (`gemma4_tokenizer.{hpp,cpp}`): the `tokenizer.json` pipeline
  (24 specials leftmost-longest, ' ' -> U+2581, one BPE word per span, the
  reference's merge loop, byte fallback; decoder with byte runs judged whole;
  a streaming decoder equal to the batch decode).
- **Chat template** (`gemma4_chat.{hpp,cpp}`): `chat_template.jinja` ported
  by hand over vLLM-normalized messages, with Python's `strip`,
  case-insensitive stable `dictsort` and number printing.
- **Verified 2026-10-16:** 39 of 39 parity cases identical to the reference
  (HF tokenizer, transformers' `apply_chat_template`, vLLM's message
  normalization): ids, decode, streamed decode and the rendered prompt byte
  for byte, including tool declarations with nested schemas, tool calls with
  odd argument values, reasoning replay, Unicode whitespace and special-token
  text inside user content.

  ```
  python3 tools/llm/gemma4_text_cases.py > ~/g4cases.jsonl
  ~/vllm/.venv/bin/python tools/llm/gemma4_text_reference.py ~/models/gemma4-26b-qat-heretic-w4g32 < ~/g4cases.jsonl > ~/g4ref.jsonl
  build/gemma4_text_check ~/models/gemma4-26b-qat-heretic-w4g32 < ~/g4cases.jsonl > ~/g4ours.jsonl
  ```
- **Weights and the reference forward** (`gemma4_model.{hpp,cpp}`,
  `gemma4_ops.hpp`): the w4g32 checkpoint read onto the card (13.46 GiB), the
  embedding table recovered onto its int4 QAT grid at load (**100.000% of
  23,068,672 groups on the grid**, so the int4 LM head is lossless as §2C
  says), W4A16 dequantised exactly, bf16 KV, fp32 norms and attention.
- **Forward pass verified against Hugging Face, layer by layer
  (2026-10-16).** `tools/llm/gemma4_layer_reference.py` runs HF's own
  `Gemma4TextDecoderLayer` (bf16 checkpoint) on our input to each layer, in
  bf16 and in fp32, and compares both with our output against the fp32
  result. On a 2,124-token prompt every layer's error is the same as HF
  bf16's own (layer 5: ours 9.2e-3, HF bf16 9.5e-3; layer 23: 1.47e-2 both),
  and the error before position 1024 equals the error after it (5.0e-3 vs
  5.2e-3 in layer 0), so the sliding window, the proportional RoPE at long
  positions and the experts are right. Single tokens at about 1e-1 in both
  implementations are MoE routing flips at near-tied router scores.
- **End to end against vLLM:** greedy 32/32 on a short chat and 64/64 on the
  2,124-token prompt; top-1 at 89-100% of prompt positions with a mean top-5
  log-probability difference of 0.11-0.23, uniform over position. That is
  the bf16 noise of this MoE model between two implementations (routing
  flips compound over 30 layers; vLLM's logits are also bf16-rounded), not a
  defect: per layer we are as close to fp32 as HF is.

  ```
  build/gemma4_forward_check ~/models/gemma4-26b-qat-heretic-w4g32 0 64 20 ~/g4trace < ~/g4fwd.jsonl > ~/g4fwd_ours.jsonl
  ~/vllm/.venv/bin/python tools/llm/gemma4_forward_reference.py ~/models/gemma4-26b-qat-heretic-w4g32 64 20 < ~/g4fwd.jsonl | grep '^{' > ~/g4fwd_ref.jsonl
  python3 tools/llm/gemma4_forward_compare.py ~/g4fwd_ref.jsonl ~/g4fwd_ours.jsonl
  ~/vllm/.venv/bin/python tools/llm/gemma4_layer_reference.py ~/models/gemma4-26b-qat-heretic-bf16 ~/g4trace/case2.pt
  ```

## Running on maltose-gpuvm (2026-10-16)

`build/foxburrowd --config conf/foxburrow.ini` (local INI, not tracked: the
3090 Ti pins `gemma-4-26b-heretic`, the id and key the bot used for the vLLM
stopgap; the 5070 is enabled with no models yet), port 15888 (opened in the
VM's firewall; vLLM's 8000 closed), log `logs/foxburrowd.log`. Started by
hand at first; under systemd (`foxburrow.service`) since later on
2026-10-16 (Step 4b). The test bot's provider row 4 (test DB)
points at `http://10.0.2.120:15888/api/v1/llm`.
The LLM loads in about 12 s (13.46 GiB of weights, a 5.20 GiB KV pool of
8,523 pages, 32 slots, 64K context) and captures five decode graphs in
0.7 s.

`tools/llm/gemma4_endpoint_smoke.py` through the real HTTP API: key refused
(401), models, tokenize, unknown model (404), chat, streaming, a tool call
parsed into OpenAI `tool_calls` with finish reason `tool_calls`, and
thinking (reasoning_content plus the answer). Single stream: first token
0.05 s, **107 tok/s** with the decode graphs and the first, simple kernels
(37 tok/s without graphs; vLLM measured 146 tok/s on this card).

## Step 2 (compiled; verified)

- `gemma4_engine_check`: the paged, batched engine (eager and graphed) gives
  the reference forward's greedy tokens until a near-tie (margins of 0.003
  and 0.0006 nats at the first differences), three prompts in flight.

- `gemma4_kv_check`: scripted cases (prefix reuse of 2,944 of 3,000 tokens,
  concurrent shared prefixes, an image by reference refused until cached and
  a different image at the same place sharing nothing, slot and context
  limits), refusal exactly at page capacity with every admitted sequence
  completing, and 20,000 random operations, every invariant recomputed after
  each: all pass.
- Decode speed work begun: `gemma4_gemv.{hpp,cu}` (int4 GEMV in registers
  for up to 16 tokens, the routed experts on the card with no host round
  trip, the LM head read once per step as int4) and the fused RMSNorm
  kernel for every norm.

- **KV page manager** (`gemma4_kv.{hpp,cpp}`): one pool of equal pages for
  all layers (global group: 64-token pages of n only; five sliding groups:
  16-token pages of K and V), SHA-256 chain-hashed prefix cache with image
  digests, LRU-deepest-first eviction, sliding pages released behind the
  window, atomic admission (slots, cached images, pages funded beside
  everything admitted plus a shared chunk reserve). Pages are 64 tokens in
  the global group so no fixed split between the groups exists
  (REQUIREMENTS 10); prefix reuse is therefore on 64-token boundaries.
  `tools/gemma4_kv_check.cpp` checks every invariant after every operation.
- **Paged attention** (`gemma4_attention.{hpp,cu}`): simple, correct first
  kernels (one block per token and head, fp32 online softmax); global keys
  formed on load as RoPE(n * k_norm); sliding windows with image-span
  bidirectionality.
- **Engine** (`gemma4_engine.{hpp,cpp}`): admission at submit, one thread
  stepping decodes plus prompt chunks within a token budget (never splitting
  an image), seeded sampling, logprobs, per-request event streams.
  `tools/gemma4_engine_check.cpp` compares it with the reference forward.
- **Endpoint** (`llm_service.{hpp,cpp}`, `llm_http.{hpp,cpp}`):
  `/api/v1/llm/{models,tokenize,chat/completions}`, `[llm] api_key` from the
  Authorization header only, SSE streaming with keepalive comments, OpenAI
  and OpenRouter reasoning fields, Gemma tool calls parsed into OpenAI
  `tool_calls`, stop strings applied to content. The LLM card (`pinned =`
  the `[llm] name`) is held out of the image scheduler and owned by the
  service. Images answer 400 "not served yet" (step 4).

## Step 3: structured output and tool calls (2026-10-16)

- **xgrammar v0.2.8** (Apache-2.0), fetched at that tag like spdlog and
  CUTLASS. Only its sources are fetched; its C++ core is built as our own
  static library (`foxburrow_xgrammar`), because its CMakeLists forces
  `-Werror -flto` on whatever compiler it meets. Fetched code is exempt
  from our warnings-as-errors contract, as CUTLASS is.
- **`gemma4_grammar.{hpp,cpp}`**: two vocabularies of the model's 262,144
  tokens (0.3 s at load, on the host while the weights are read):
  - for response formats, the special tokens are empty strings, which
    xgrammar never allows, so a JSON answer cannot contain `<|turn>` as a
    token;
  - for tool calls, which Gemma writes with special tokens, those tokens get
    private-use text no grammar of ours allows as characters, and the
    grammar names them by id (`Token(52)` for `<|"|>`).
- **`response_format`**: `json_object` (vLLM's `{"type": "object"}`) and
  `json_schema` (any whitespace, strict, properties in schema order, as
  vLLM's xgrammar backend does). With thinking on, the thought channel may
  come first, unconstrained; the grammar starts after `<channel|>`. A schema
  xgrammar cannot compile is refused with 400 and xgrammar's reason.
- **Strong tool calls** (§5.6): our converter writes each tool's parameter
  schema as EBNF in Gemma's call syntax (bare keys in the template's
  dictsort order, required keys enforced, optional ones skippable, no extra
  keys for declared objects; `<|"|>` strings, numbers, booleans, null,
  arrays with min/max items, enums, const, anyOf/oneOf, type lists, nested
  objects). `auto` is `TokenTagDispatch((48, call))`: text is free until the
  model opens `<|tool_call>`, then name and arguments are held to the
  tools. `required`: one or more calls, a thought channel allowed first; a
  named function: exactly one call of it; `none`: neither `<|tool_call>` nor
  `<|tool_response>`. `$ref`, `allOf`, `not`, `if`, `patternProperties` and
  `prefixItems` are refused with 400, never silently under-constrained.
- **Engine**: one matcher per constrained sequence; its mask is filled on
  the host while the card runs the step and applied before sampling (the
  log-probabilities reported are the model's own, unmasked). A token the
  grammar then refuses fails the request loudly.
- **Verified:** `gemma4_grammar_check` (no card): 27 cases on real token
  sequences with the bot's four tools (`tools/llm/bot_tools.json`): correct
  calls, two calls, thinking first; JSON-style quotes, unknown tool, missing
  required key, out-of-order key, unknown key, string for an integer, a
  special token inside a string, a second call under a named choice, a call
  or `<|tool_response>` under `none` all refused; json_schema and
  json_object accept and refuse correctly. Masks take 6-45 µs per token;
  the four tool grammars compile in 0.18 s. Through the HTTP API
  (`gemma4_endpoint_smoke.py`): the bot's prompt-assist schema greedy,
  sampled and after thinking; json_object; a bad schema 400; the bot's
  tools under auto, required, named and none.

  ```
  ninja-build -C build gemma4_grammar_check
  build/gemma4_grammar_check ~/models/gemma4-26b-qat-heretic-w4g32 tools/llm/bot_tools.json
  ```
- Not yet: jump-forward decoding (§5.6), and the mask fill overlapped on a
  worker thread for many constrained sequences in one step.

## Step 4a: the vision tower (2026-10-16)

- **`gemma4_vision.{hpp,cpp}`**: preprocessing exactly as transformers'
  `Gemma4ImageProcessor` at `max_soft_tokens` 1120 (the resize is libtorch's
  uint8 bicubic with antialiasing, the very kernel torchvision calls), the
  patch embedding with the x/y position tables, 27 encoder layers with 2D
  axial RoPE (x on dimensions 0-35, y on 36-71), the 3x3 pooler (averages in
  fp32, rounded to bf16 as HF does, then x sqrt(1152) and the
  standardisation in fp32), output bf16 [tokens, 1152]. 1,086 MiB of weights.
- **Verified against transformers' own tower** (`gemma4_vision_check`,
  `tools/llm/gemma4_vision_reference.py`; six e621 images: JPEG and PNG,
  wide, tall, small, and a bot-style q60 JPEG at 1280):
  - from PIL's decoded pixels our patches are **bit-identical** to the
    processor's;
  - at layers 0, 13 and 26 and in the final encodings our error against HF's
    fp32 tower is **below HF's own bf16 error** on every image (encodings:
    ours 0.057-0.093 relative, HF bf16 0.076-0.131); the large error of the
    last layer is the same bf16 effect in both implementations;
  - 0.53 s an image on the RTX 5070 (first image 9 s: kernel warm-up).
- **JPEG is decoded with libjpeg, as PIL does** (`decode_image_for_vision`).
  foxburrow's stb_image decodes JPEG up to 3 levels away from PIL; on the
  bot-style q60 JPEG that tripled the encoding error (0.255 against 0.084).
  With libjpeg-turbo at PIL's settings (islow DCT, fancy upsampling) every
  test image decodes to PIL's pixels exactly, so the whole path from file
  bytes matches. New build dependency: `libjpeg-turbo-devel` (installed on
  glucose and the VM; every burrow that builds needs it).

  ```
  ~/vllm/.venv/bin/python tools/llm/gemma4_vision_reference.py ~/models/gemma4-26b-qat-heretic-bf16 1 ~/g4vision/ref <images>
  build/gemma4_vision_check ~/models/gemma4-26b-qat-heretic-w4g32 1 ~/g4vision/ref
  ```

## Step 4b: EMBED jobs and images at the endpoint (2026-10-16)

- **The tower as a burrow model** (`embedder_cache.{hpp,cpp}`): one master per
  `<[dirs] embedders>/<name>/model.safetensors` (written from the LLM
  checkpoint by `tools/llm/extract_vision_tower.py`) in the embed pool, a
  device copy per card restored from it, residency family `embedder`, pins
  from `pinned =`. The encode stage's plan is exact: weights from the master,
  activations, output and the attention plan from a meta-device replay of the
  encode for that patch grid (`plan_vision_encode`), cached per grid.
- **The job** (`EmbedJob`, kind `embed`): `embed_load` on the CPU (decode as
  PIL does, resize, patches, RoPE tables) and `embed` on a card. The result is
  bf16 [tokens, 1152] with `JobResult::meta` (shape, dtype, encoder identity,
  preprocessing), sent on `result_ready` as `meta`. Submitted over the
  websocket (`submit_embed`) and the claim path like bgremove; `job_kinds.embed`,
  `models_available.embedders`, the `embed` capability (only where a tower is
  installed), traffic stats and stage kinds `LOAD_EMBED`/`EMBED`.
- **Encoder identity** (§6.2): sha256 over every tower tensor (name, shape,
  bf16 bytes) and the preprocessing method. The LLM card computes it from its
  checkpoint's tower at load; the embedder from its file; they match. The
  token budget is not part of it: each encoding states its own.
- **The exclusive window** (owner ruling): an EMBED from the LLM endpoint
  holds a card (`Gpu::embed_exclusive`, `SchedulerDriver::reconcile_embed_exclusive`,
  modelled on the video drain): jobs already reserved there finish, no other
  job starts, and the card stays held until no EMBED is pending for it.
- **Images at `/api/v1/llm/chat/completions`**: OpenAI `image_url` data URLs
  (JPEG, PNG; WebP and http URLs refused with their own codes), and our
  `image_embeds` parts inline (sha256 verified, encoder verified) or by
  reference (409 `embeddings_needed` naming the full sha256 when the card
  lacks it). A raw image's prefix-cache key is computed from its file, so a
  client resending the same image is served from the cache and nothing is
  encoded; admission is asked first and only the raw images it lacks are
  encoded, on this burrow's EMBED cards, all at once. `/models` reports the
  encoder identity. `/tokenize` expands images as chat does.
- **Client images are normalised as vLLM does**: turned upright by their EXIF
  orientation (read from the JPEG's APP1 block, also by the header-only size
  probe, so the token count agrees) and transparency composited onto white
  with PIL's integer blend. The vision reference (`gemma4_vision_reference.py`)
  now loads images through vLLM's own `normalize_image`/`convert_image_mode`,
  with an EXIF-rotated JPEG and a transparent PNG among the test images.
- **Verified on the VM (2026-10-16, `dfdb8852`, daemon under systemd):**
  - EMBED jobs claimed over the websocket (`tools/llm/gemma4_embed_check.py`):
    all eight test images match transformers within its own bf16 error,
    0.7 s an image end to end once the tower is warm (10.5 s the first:
    tower load and planning); the encoder file's identity equals the one the
    LLM card computes from its checkpoint;
  - the endpoint (`gemma4_endpoint_smoke.py`): a red PNG answered "Red"; real
    e621 JPEGs described correctly, the EXIF-rotated one upright; the same
    image resent is served from the prefix cache (1,152 tokens cached, 0.14 s,
    nothing encoded); image_embeds 409 then inline then by reference; WebP,
    http URLs, 5 images, another encoder and a wrong sha256 refused;
  - the hold: `[embed-hold] cuda=1 held` and `released` about 0.6 s later.
- The test bot's local model has vision on again: it sends images as data
  URLs, encoded on the VM's 5070.
- Not yet: CMYK JPEG (refused), the `llm[]` status entry for the bot,
  admission holding its reservation while an encode runs (§4.3 step 4;
  encodes run before admission for now).
- The VM pins the tower on the 5070 (`pinned = gemma4-vision`): it is
  prepared at boot (10 s: a whole-file SHA-256 for the pool key, then the
  encoder identity, both single-threaded on this CPU), so no request pays it.

## Step 5, first kernels: attention (2026-10-16)

- **Tensor-core paged attention** (`gemma4_attention.cu`, §7 items 1-2):
  bf16 mma.sync with fp32 online softmax, KV tiles read straight from the
  pool into XOR-swizzled shared memory. A block owns one KV head and a query
  tile of (token, query head) rows, so one tile load serves the GQA group: 4
  tokens × 8 heads on a global layer, 32 × 2 on a sliding one; global keys
  formed once per tile as RoPE(n · k_norm) in bf16, V = n. Decode steps run
  one token a tile with the key range split over blocks and a log-sum-exp
  combine (graph-safe: the split count follows the batch bucket). The simple
  kernels remain as `attention_*_reference`.
- `tools/gemma4_attention_check.cpp`: against the verified reference
  forward's arithmetic (keys as the bf16 cache holds them, fp32 softmax),
  every case within 1.6e-2 max and one bf16 step on average (decodes at
  0-10,000, a mixed step with an image span, 2,048 tokens at 6,144; soft and
  sharp attention). The simple kernel was up to 6.8e-2 off on global layers
  (its keys stay fp32).
- `gemma4_engine_check` with a 7,689-token prompt added: 64/64 greedy tokens
  agree on it; the short cases 31/31, 10/64 then the known near-tie, 64/64.
- Times on the 3090 Ti (one layer): decode at 8K 0.023 ms sliding, 0.092 ms
  global (5.5× and 17×); 2,048 prompt tokens at 6,144: 0.83 ms sliding,
  23.4 ms global (12.6× and 6.1×; global about 20 TFLOPS, a quarter of peak).
- End to end, 7,689-token prompt: **decode 46.5 → 98-101 tok/s**; first token
  14.2 → 10.2 s. Attention is now about 0.35 s of that prompt read: the
  rest is the next target.
- Profile of that prompt read (`gemma4_engine_check` under
  `nsys --capture-range=cudaProfilerApi`; the daemon cannot be traced, it
  holds the CUPTI subscription for its kernel inventory): about 5.5 s of GPU
  time was `dequantize_int4` as a chain of generic elementwise ops, once per
  expert per layer per 2,048-token chunk. Now one kernel
  (`dequantize_int4_cuda`), bit-identical to the op chain (checked at the
  start of `gemma4_engine_check`): 0.31 s. **First token 10.2 → 6.3 s.**
- What remained was host-bound: 170,000 kernel launches at about 11 µs each
  on this VM and 15,000 small uploads, from the per-expert loop of the
  prompt read.
- **Prompt-read MoE** (§7 item 6, `int4_experts_grouped` in
  `gemma4_gemv.cu`): pairs sorted by expert on the card (stable sort,
  counts, tile offsets; nothing back to the host), one grouped W4A16
  tensor-core GEMM for gate/up (B rows interleaved gate/up so GeGLU runs in
  the epilogue) and one for down (scaled by the routing weight, written at
  the pair's own index), then the slot sum. Checked at the start of
  `gemma4_engine_check` against the per-pair kernels on real weights (max
  0.031 at outputs up to 12.7, half a bf16 step; mean 0.08%); greedy parity
  unchanged (31/31, 10/64 then the near-tie, 64/64, 64/64 on 7,689 tokens).
- **End to end, 7,689-token prompt: first token 1.70 s** (14.2 s this
  morning; about 4,500 prompt tokens a second), decode 98-101 tok/s.
- Audit of the three kernel commits: no critical or high findings; fixed the
  rest (the shared-memory opt-in is per card, a key without a page is masked,
  the support check covers every kernel shape, dequantisation falls back for
  scales that are not bf16 on the same card, the grouped experts fall back
  for widths that do not fit the tiles).

## Decode: fewer kernels (2026-10-16)

- Profile of single-stream decode (`gemma4_engine_check` under nsys with
  `--cuda-graph-trace=node`): 9.4 ms a step in **2,001 kernels**, 1,239 of
  them under 3 µs. The dense GEMVs (2.1 ms, about 200 launches of 3-6 MB
  each) are bound by their per-launch floor, not by load width: 16-byte
  weight loads were tried and measured no faster (reverted).
- Fusing launches is the lever. First: **per-head RMSNorm + RoPE in one
  kernel** (`norm_rope`, for q and the sliding layers' k), replacing about
  ten small ops a call; bit for bit the op chain (checked at the start of
  `gemma4_engine_check` at both head widths, positions to 65,535).
  Decode **108 → 122 tok/s** at short context, **100 → 113 tok/s** at 7.7K.
- **The router for few tokens in two launches** (`router_few`: norm and
  scales bit for bit the op chain's bf16 steps, the projection's fp32 sums
  rounded to bf16, then top-8 by fp32 softmax, renormalised, per-expert
  scale), instead of about ten. Its bf16 logits round in another order than
  cuBLAS's, so near-ties may swap: on random rows of every layer 468 of 480
  tokens pick the same experts, weights within 1.2% (the op chain itself
  differs from vLLM's the same way). Greedy parity and the chosen-token
  log-probability gaps are unchanged. Decode **122 → 133 tok/s** at short
  context, **113 → 125 tok/s** at 7.7K.
- Audit of those two commits: the router's top-k chose no expert for a NaN
  row and wrote index INT_MAX (read out of bounds after); a NaN now ranks
  above every number, as in torch.topk, so k experts in range are chosen and
  the NaN reaches the weights. Range and device checks added; the block sum
  is one shared header, so the bit-for-bit claim is structural; the engine
  check now requires every token without a near-tie to pick the same experts
  and a NaN row to stay contained.
- **The layer tails, two launches a layer** (`gemma4_fused.cu`): after
  attention, the post-attention norm, the residual add and both feed-forward
  input norms; after the feed-forward part, its three output norms, their
  sum, the residual add, the layer scalar and the next layer's input norm.
  About eleven launches a layer become two. Bit for bit the op chain
  (checked at the start of `gemma4_engine_check` on every layer's weights,
  one row and 37); greedy parity unchanged. Decode **133 → 160 tok/s** at
  short context (vLLM about 146), **139.6 tok/s at a 10.2K prompt** (first
  token 2.14 s); the endpoint smoke test passes (40).
- Profile after the tails (`gemma4_engine_check` under nsys, graph nodes
  only, 131 decode steps): about **700 kernels a step** (2,001 this
  morning), 6.8 ms of GPU a step under the profiler. Dense int4 GEMVs 2.41 ms
  (about 194 launches, 12 µs each), expert GEMVs 1.51 ms (60), attention
  0.99 ms (flash + combine), tails 0.56 ms, router 0.40 ms, the rest about
  0.9 ms. The GEMVs are 57% of the step and their launches are small.
- Tried and reverted: four weight words in flight a lane in both GEMVs
  (loaded before use, the same order of sums, bit for bit the same).
  Measured no faster: 160.3 tok/s short (160.1 before), the 4-in-flight run
  2.96 s (2.91). With the 16-byte loads tried earlier, the GEMV's time is not
  its load issue rate.
- **q, k and v in one launch, gate and up in one, GELU times up in one**:
  the weights stacked at load (the projections are views of their rows, no
  extra memory), one GEMV over the stack writing each part to its own
  contiguous output, and a GELU-times-up kernel written as ATen's GELU. Bit
  for bit the per-projection GEMVs and torch's ops (engine check). Decode
  **160 → 167 tok/s** short, **140 → 149-151 tok/s** at a 10.2K prompt.
- A regression on the way, found and fixed: the first version picked the
  output part by indexing the kernel parameter's arrays with a computed
  value, which put the whole parameter in local memory (a 48-byte stack
  frame per thread, `cuobjdump -res-usage`) and slowed single-stream decode
  to about 130 tok/s. Constant indices only; STACK:0 again. Check a GEMV
  change's stack frame before measuring.
- Nsight Compute on the decode GEMVs (2 in flight, `sudo ncu`): the expert
  GEMVs reach 74-83% of DRAM bandwidth; the dense ones 44-65%, latency-bound
  (two thirds of warp time a load stall), the 2,816-row matrices filling
  0.84 of a wave with one warp a row.
- Tried and reverted: splitting K across 4 warps a row (partial sums in
  shared memory), everywhere and then only below a wave of rows (o and
  down). Measured 156-158 and 165 tok/s against 167: no gain end to end, and
  the summation order then depends on a matrix's height (the stacked and
  per-projection GEMVs differ). The profiler's per-kernel picture did not
  carry over to the graph-launched step.
- Tried and reverted: the few-token experts in two launches (gate/up with
  GeGLU; down with the slots' weighted sum), bit for bit the four. Slower
  (159 / 144 tok/s): a warp per output row instead of per (row, slot) is 8×
  fewer warps, and these kernels need warps, not work per warp.
- **The split-KV merge** (`combine_kernel`): a decode step's 16 heads were
  16-32 blocks (0.03 of a wave, 2.5% of DRAM, 11 µs a sliding layer and 58
  µs a global one, Nsight Compute). Now 64 columns a block (64-128 blocks),
  each part's log-sum-exp read once into shared memory, empty parts never
  read; the same arithmetic in the same order (log-probabilities identical
  to every digit). Decode **167 → 170 tok/s** short, **150 → 158 tok/s** at a
  10.2K prompt.
- Global layers form K from n keys-fastest: pair-fastest gave the rotating
  quarter of the pairs (and all the sines) to two warps of eight. Bit for
  bit; global prompt attention 12-13% faster, decode unchanged.
- **The dense MLP and the routed experts concurrently**, on two streams
  forked and joined per layer by events (in the captured graphs too): they
  read the same inputs and are summed after, and each alone left the card
  under-filled on one token. Same kernels, same inputs: log-probabilities
  identical to every digit. Decode **171 → 180-184 tok/s** short, **158 → 170
  tok/s** at a 10.2K prompt; first token at 10.2K 2.09 → 2.02 s.
- **The router's input from the attention tail**: with the experts now the
  critical path of each layer, the router (16 blocks, ~12 µs) recomputed the
  same 256-thread norm of the same residual the tail had just made. The tail
  now also writes the router's input (its kernel's steps: norm, times
  router_scale, times 1/sqrt(hidden), each rounded), and router_routed is a
  projection alone, one warp an expert, 32 blocks a token. Bit for bit
  router_few (engine check, every layer); log-probabilities identical.
  Decode **184 → 192 tok/s** short, **170 → 176 tok/s** at a 10.2K prompt.
- **The few-token experts in two launches, warps regrouped not reduced**:
  a 4-warp block takes the gate and up rows of two intermediate indices and
  applies their GeGLU from shared memory; an 8-warp block takes one output
  row of one token, a warp a slot, the weighted parts added in slot order.
  The same warps as the four-launch path (kept as int4_experts_per_pair, the
  reference): bit for bit (engine check at 1, 7, 16 tokens). 60 launches a
  step fewer; decode **176 → 178-180 tok/s** at a 10.2K prompt, short
  191-196 tok/s.
- **The attention prologue in one launch** (sliding_prologue /
  global_prologue): q's norm and RoPE, k's norm and RoPE (or a global
  layer's n), v's norm and the KV write were four launches (three on a
  global layer). Now a block a head row of a token: the q rows returned, the
  key and value rows written straight into the step's pages. One row
  function (norm_rope_row) serves norm_rope_kernel too. Checked in
  gemma4_attention_check: q and the whole pool identical to the four
  launches, sliding and global, 1, 3 and 16 tokens. About 85 launches a
  step fewer; decode **191-196 → 205 tok/s** short, **178-180 → 187 tok/s** at
  a 10.2K prompt.
- Audit of the router change: the expert-stream join is explicit (a failure
  throws) with the scope guard only for unwinding; the router input is made
  only when the fast router will take it (up to 64 rows), and a router_scale
  that is not bf16 now costs only that shortcut, not the fused tails.
- The decode graph still holds cuBLAS GEMMs: layers 11-22's o_proj are
  stored dense (bf16) in this checkpoint, about 322 MB a token (a quarter of
  all weight bytes) through a one-token GEMM (Kernel2, ~70 µs a global
  layer). Checked whether their int4 form would be exact: at most 79 of
  720,896 groups dequantise to the stored bf16. These are the layers the
  heretic edit changed, off the QAT grid; converting them would change the
  model, so they stay dense. (quantize_q4_0_grid's "on grid" is a 6%
  tolerance, not equality: exactness has to be checked by dequantising.)
- The engine check's 4-in-flight run composes its steps by thread timing
  (prompts arrive while steps run), so a faster engine can group tokens
  differently and flip a near-tie (seen once: case 3 15/64); two reruns of
  the same binary reproduce the baseline exactly (log-probabilities to every
  digit). Not a change in the arithmetic.
- Audit of the prologue: a global layer has no k_norm, so the shortcut asks
  for a bf16 k_norm only on a sliding layer; comments corrected.
- Tried and reverted: the one-token LM head (262,144 rows) with x held in
  registers, eight rows a warp. Bit for bit the many-token GEMV, but 168
  registers a thread: decode **205 → 182 tok/s** short, 187 → 166 at a 10.2K
  prompt.
- `gemma4_gemv_bench` (new): the decode GEMVs at the model's shapes on random
  weights, graph-replayed, cycling copies past L2. A plain read of the same
  bytes (a scratch kernel, any access pattern) takes 15 µs for o_proj's
  global 11.5 MB where the GEMV took 22: the extra was the GEMV's own
  instruction chain, not its access pattern. Nsight Compute: a lane's loop
  pass loaded one weight word and its activations, then waited on both
  before the next (long-scoreboard stalls three quarters of a warp's time).
- **GEMV loads ahead**: a lane loads four weight words, their scales and the
  first token's activations before using any; the kernel is templated on its
  token capacity (1, 2, 4, 8, 16), so a one-token launch holds one
  accumulator (40 registers, not 72); each nibble's q - 8 is made exactly by
  the float trick (the nibble ORed into 2^23's mantissa, one FMA), not an
  integer-to-float conversion. Sums in the same order: bit for bit (log-
  probabilities identical to every digit; a new engine-check step, one-hot
  inputs, requires every GEMV output to be the dequantised weight exactly,
  every nibble position, 1 to 16 tokens, both output types). qkv 21.4 → 18.6
  µs, o 11.7 → 10.2 (global 22.1 → 18.4), LM head 571 → 518.
- A bug on the way, caught by the engine check before any commit: the first
  float trick took a nibble at bit 20, whose top bit is the exponent's first
  (the mantissa is bits 0-22): weights of 8 and up there were wrong.
- **The layer tails read every input first**: the norm weights were loaded
  after each block sum's barrier, a cold DRAM round trip a phase. Same
  arithmetic (engine check). With the GEMVs: decode **205 → 213 tok/s**
  short, **187 → 195 tok/s** at a 10.2K prompt.
- Audit of that commit: no defect in the kernels. Fixed: the bench graph now
  launches every copy it cycles through (24 launches left small shapes'
  copies to L2 on a large-L2 card); the one-hot step also covers an expert's
  down width (K = 704, a part-filled pass) and the stacked GEMV, compares
  the fp32 output with scale * (q - 8) in fp32 (not after bf16 rounding),
  and appends 16 rows of one value each: real weights do not hold all
  sixteen values in every column (the coverage assert found one). One-hot
  inputs check the values, not the summation order.
- **A word unpacked once for all tokens**: the multi-token GEMV unpacked each
  weight word again for every token (four tokens took 1.6-2x one token's
  time); tokens past M now sum zeros, so there is no branch between a word's
  loads. qkv at 4 tokens 30.9 → 28.3 µs, o 22.8 → 18.8.
- **Expert down rows four a block**: a warp a slot keeps its h in registers
  for the block's four rows and loads every row's weights first (one row a
  block re-read the expert id and h for three words a lane). Bit for bit the
  four-launch reference. Experts at 2 tokens 80.7 → 76.3 µs; 1 token
  unchanged.
- **The owner's workload is 3-4 conversations in parallel at 32-64K** (prod,
  30 days: 42,465 calls, peak 9 a minute; session history p50 1.8K, p95
  21.6K, p99 49K, plus 2.6K of fixed prompt). First measurement
  (`bench_parallel.py`, four distinct 19-29K prompts at once): about **86
  tok/s each**, vLLM's 113 each having been measured at an unrecorded
  (likely short) context. The bandwidth ceiling there: four conversations
  route to about 29 distinct experts a layer (2.9 GB a step), plus each
  conversation's bf16 KV (the global layers' 10 KB a position, growing with
  the context, and the sliding layers' 210 MB window, constant: 0.55 GB at
  32K, 0.88 GB at 64K) and 1.6 GB of shared weights: about 6.7 GB a step at
  32K and 8.0 at 64K, **about 135 tok/s a stream at 32K and 112 at 64K** at
  900 GB/s.
- Audit of the unpack-once commit: no defect; tokens past M summed zeros at
  full cost (a 9-token slice in the 16-wide kernel did 7 tokens' work for
  nothing): the load stays unconditional, the sum is now under a uniform
  `m < M`. The coverage assert became true by construction (removed).
- **Global-layer decode attention reads at 750 GB/s**, from 535 (4
  conversations at 32K) and 382 (one): Nsight Compute counted 177M
  instructions for one 4 x 32K launch, two thirds of them in the key
  formation (RoPE of n * k_norm), 43 instructions an element: the key and
  pair indices, swizzled offsets and three global loads per element, the
  same in every tile. A thread's eight pairs, their weights, frequencies and
  offsets now load once per block. Each element's arithmetic is unchanged:
  log-probabilities identical. 4 x 32K 0.50 → 0.356 ms a layer, 4 x 64K
  0.98 → 0.694; the prompt kernel's global layer 21.0 → 17.0 ms for 2048
  tokens at 6K (its key groups stay a loop: unrolled, they spilled).
  Registers on sm_86: the global decode kernel 125 a thread and a 32-byte
  stack (sincosf's slow-path array, never reached at these angles), still
  two blocks an SM as its shared memory allows; the global prompt kernel 225
  and a 288-byte stack, one block an SM.
- Audit of that commit: no defect. The key-formation assert now states the
  mapping's real condition (THREADS / 8 x 8 pairs = D / 2); the attention
  check prints a read rate for decode steps only (a prompt step re-reads
  keys tile by tile and is bound by arithmetic).
- **The prefix cache keeps conversations** (found by `bench_parallel.py`,
  four distinct 19-29K conversations: three of the four re-read their
  whole history, 5-7 s each, and froze the others' decode meanwhile). A
  long prompt's passed sliding pages (95% of its pages: 25 sliding layers
  against 5 global, 16 tokens a sliding page against 64) became the newest
  cached pages, and one LRU order evicted every other conversation's
  global pages and windows for them. A prefix match needs a group's sliding
  pages only for the window where the match ends. Now two tiers: cold (a
  sliding page passed before the window that ends at its prompt's end)
  goes first; warm (global pages, the windows before a prompt's end and a
  sequence's end, any window a match has used) last. New
  `gemma4_kv_check` scenario at the 3090 Ti's pool (8523 pages): four
  conversations read in turn, then each one's next turn after its reply
  and re-rendered at its prompt's end must be cached; the old manager
  fails five of the eight (cached 0), the new passes all. On the VM: four
  24-33K conversations all resume cached (first token 0.08-0.17 s), and
  decode together at **86.5-88.1 tok/s each** (350 total).
- Audit of that commit: no defect, one gap. Every sliding page passed while
  replying went warm, so a long reply (a thinking answer of thousands of
  tokens) would refill the warm tier with pages no match can use. Now warm
  is exactly global pages and the two windows a next turn resumes at: the
  one ending at the prompt's end (marked as it is passed) and the one ending
  at the sequence's end (marked at release, by hash, wherever its pages are:
  some were passed during the reply). Everything else, an aborted
  sequence's held pages too, is cold. (Sliding pages are 20 of every 21 a
  prompt fills: five groups of 16-token pages against one 64-token global
  page.) The scenario gains a fifth conversation with a 20K-token reply and
  a bound on the warm tier's size (stats gain `warm`).
- `gemma4_engine_bench` (new): N conversations of real text at a given
  length decoding together, no reference forward; the decode alone is timed
  and profiler-captured. Four at 30K: **91.0 tok/s each**, 364 in total,
  10.99 ms a step (the daemon measures 88 with its HTTP path).
- Audit of that commit: the bench hung if a conversation stopped inside its
  warm-up, and timed the tail where fewer than N decode (now: refuses the
  first, stops the clock when the first conversation finishes); a sequence
  released inside its prompt warmed the window at what it had read (now:
  only a sequence that read its whole prompt warms its two windows); the
  scenario's warm bound is the windows' exact union and is checked again
  after the next turns.
- Profile of a 4 x 30K step (10.7 ms under nsys, 431 kernels): experts 4.4
  ms (41%; 145 µs a layer, about 680 GB/s), attention 3.0 ms (sliding 50 µs
  a layer, global 356 µs), dense GEMVs 2.9 ms (the 4-token LM head about
  0.8), the small kernels the rest.
- **Decode splits never pass one wave**: the split count rounded up, so four
  conversations' 32 sliding (token, head) blocks took 6 splits, 192 blocks
  for the 168 places two blocks an SM give. Rounded down now. Not bit for
  bit for two or more conversations at once (a different partition of the
  key range: the same sums, other roundings); one conversation keeps its
  splits on this card (84 SMs; whenever the SM count is a multiple of 4: on
  a 5090's 170, one conversation's sliding splits go 43 → 42). Parity
  unchanged (engine check: the same greedy agreement, the
  chosen-token log-probability gaps to the reference within noise, 0.0110 →
  0.0103 in one case). 16 at 8K, global 0.518 → 0.364 ms; 4 at 32K, sliding
  0.050 → 0.047; the 4 x 30K step unchanged (11.0 ms).
- Audit of that commit: no defect. Fixed: the claim above is card-specific
  (now said so, in the code too); a sequence warms its windows once it has
  read its prompt to the last full 16-token block (the gate compared the
  64-rounded prompt end, so a release inside the last partial page passed
  it); the engine bench refuses only a conversation that really stopped
  early, rejects zero decode tokens, counts the timed tokens from the first
  conversation to finish (every live one gets a token a step) and cancels
  its streams on every exit.
- **A step's rows are drawn together**: nsys showed the card idle 0.8 ms
  (median; p90 1.3) between decode steps at four conversations, where the
  host sampled a row at a time (each sequence's argmax().item(), or its
  top-k with two copies to the host, waited on the card in turn: about 11
  stream synchronisations a step). Now one argmax over the greedy rows and
  one top-k over the sampling rows (each scaled by its temperature), copied
  to pinned memory and waited on once; the top-p pick stays on the host
  from each sequence's own generator in the same order (its softmax now in
  double, on the host, for both paths). Rows that want log-probabilities or
  sample without a top-k keep the per-row path. New engine-check step: each
  case alone, greedy and seeded sampling, with and without log-probabilities
  (the two paths): the same tokens. 4 x 30K 10.99 → 10.77 ms a step (92.8
  tok/s each).
- Audit of that commit: the small index and temperature tensors went to the
  card by blocking copies (each waited for the step: "one wait" held only for
  an all-greedy, unmasked batch); now non-blocking from pageable memory
  (staged by the driver as the call returns; CUDA allows a driver to wait
  there, a blocking copy always waits), the grammar masks' upload too. The two draw
  paths scaled by the temperature differently (a tensor divide against
  PyTorch's scalar divide, which multiplies by the reciprocal): both now
  multiply by the same float reciprocal. A row its grammar leaves no token is
  no longer drawn. The check passed when both runs failed; it now also runs
  every case at once (`Engine::submit_all`, new: requests that enter the
  same step) with mixed temperatures and top-k.
- **The experts read shared experts once and their scales a word a lane**:
  the grids put pairs (tokens) fastest, so the blocks of every token for the
  same rows run together and an expert two tokens share comes from L2 the
  second time; a row's scales load as 32-bit words, one a lane, passed by
  shuffle (a 2-byte load a weight word asked for each scale sector two or
  three times). Bit for bit the four-launch reference. With the audit fixes:
  4 x 30K **10.77 → 10.22 ms a step, 97.8 tok/s each** (391 in total).
- Audit of that commit: no defect in the kernels. `submit_all` leaked the
  slots of requests admitted before one that threw, and anything throwing
  after admission (the grammar matcher, the generator's seed) leaked its own:
  admission's tail now gives the slot back on any throw, `submit_all` the
  earlier ones'. The batch check now compares only runs that found the same
  cached prefixes (it says so otherwise); the expert scales' alignment is
  checked, and a static assertion ties the scale registers to K = 4096.
- **Tensor cores for the 2-16-token GEMVs** (`tc_gemv_kernel`): bf16
  mma.sync with fp32 sums, the int4 words unpacked to bf16 exactly, a
  group's two mma steps scaled into the row's sum. At four tokens the scalar
  kernel spends about 130 instructions a weight word, this one about 31.
  Four versions to get there, measured on the 4-token LM head (scalar 794
  µs, one token 528):
  - a lane loading its own words (word t of a group): 762 µs, DRAM reading
    670 MB for 415 MB of weights; through shared memory 32 bytes a row a
    copy: 858 µs, 722 MB. Any request narrower than a row's line had a
    line's sectors come from DRAM more than once (the scalar kernel, which
    reads 128 bytes of a row a load, reads 503 MB).
  - each warp taking four row tiles per load of the activations: no better
    (843 µs, 760 MB). x was not the traffic that mattered. The L2
    fetch-granularity limit (a device setting) at 128 bytes: the shared
    memory version 724 → 641 MB, this one 760 → 955 (lines left L2 before
    their other sectors were asked for): not the fix.
  - **128 bytes of a row a copy** (8 lanes a row, 4 pairs; ldmatrix from an
    XOR-swizzled stage): 688 µs, DRAM 528 MB.
  - then: the activations loaded before the stage's wait (loaded at their
    mma, each was waited on in turn: one warp a block took the LM head 967
    µs), mma no longer `asm volatile`, and the K split by K alone into
    warps that share its units evenly (an uneven split held a block's warps
    at the sums; K = 2816's 11 units take one warp):
    **603 µs**, DRAM 547 MB (the rest of the excess: scales, 16 bytes a row
    a stage).
- At four tokens, scalar → tensor cores: qkv 27.8 → 22.9 µs, o 18.6 → 14.0,
  o global 33.6 → 25.8, gate_up 18.1 → 14.3, down 10.5 → 7.9, LM head 794 →
  603; at 9-16 tokens 3-4x (qkv 94 → 28 µs, the LM head 2,752 → 711). At two
  tokens the scalar kernel is still slightly ahead (qkv 21.4 against 22.3,
  the LM head 574 against 595); two tokens stay with the tensor cores
  anyway, so a token's output is the same for any 2 to 16 tokens with it.
- Engine check: the tensor-core GEMV against fp64 on real qkv, o, gate_up,
  down and LM-head rows (outliers in x): worst error 5.9e-8 of the terms'
  magnitude (the scalar kernel 2.0e-8 on the same rows); a token's output
  the same for 2 to 16 tokens; the whole LM head (four tiles a block) and
  row counts ending inside a tile the same as one tile a block; greedy
  parity unchanged; alone and 3 at once the same tokens. The prompt read
  (the grouped GEMM shares the mma helper) unchanged: 4 x 30K in 30.2 s.
- 4 x 30K **10.22 → 9.74 ms a step, 102.7 tok/s each** (411 in total).
  The daemon over HTTP (`tools/llm/bench_parallel.py`, four conversations of 24-33K
  from the prefix cache): 98.7-101.0 tok/s each (86-88 before this
  session's decode work).
- Audit of that commit: no defect in the kernel. The check's tolerance was
  a fixed 2^-18 in practice (now 4x the scalar kernel's error alone); the
  invariance is checked at every count from 2 to 16 and the stacked GEMVs
  at 12 tokens too (two 8-token halves); two comments corrected. The
  daemon's end line divided every token by the time since the first (a
  one-token reply logged 90,000 tok/s): now the tokens after the first.
- Audit of the fixes found an older defect: **a reply ended by a client
  stop string reported 0 prompt, 0 cached and 0 completion tokens** (in its
  usage and the log), the API layer turning the engine's last Delta, which
  carried no counts, into the Finished. Every engine event now carries the
  prompt, its cached part and the tokens so far; the error paths log the
  cached count too. The smoke test's stream rate had the same off-by-one
  and timed from the first content (thinking first inflated it): now from
  the first output of any kind. A NaN error no longer slips past the
  tensor-core check's maximum.
- Audit of that: after a stop string the parser's tail (held text, a
  thinking block or a call still open) still reached the client, after
  the stop; a call completing with the token that brought the stop string
  too, and it turned the finish into "tool_calls". Nothing after a stop
  string is delivered now. Failed events carry the counts as well, and the
  cached count comes with admission, so a request failing or left before
  its first token logs it. The parallel bench exits nonzero when a request
  failed.
- Audit of that: a call completing while the content held what might
  begin a stop string went out before it, and the stop string then cut the
  reply before the call (its finish "tool_calls"). Such a call now waits on
  the held text: dropped if the stop string completes, sent once it cannot
  (at the latest with the held text at the end). A failed request logs the
  engine's counts from its Failed event.
- Audit of that: a call could still be dropped though it came before the
  stop string (held while the text that might begin one kept changing,
  then dropped with every held call when one completed, even one beginning
  after it). A call now carries its place in the content: it goes once the
  text before it is let through, and a stop string drops only the calls
  after its start. Each token's output is delivered in turn (content,
  thinking and calls in their order). The filter also cut at the first
  stop string in the list that matched, not the earliest in the text: now
  the earliest.
- **The tensor-core GEMV's scales a tile at a time where that wins.**
  Copied with each stage (16 bytes a row), the LM head's 46 MB of scales
  cost 91 MB of DRAM (the kernel with its scale reads cut: 456 MB, 514 µs;
  with them 547 MB, 603 µs). A tile's whole share at once (one warp: the
  tile's rows contiguous, whole lines) reads them once (509 MB) but holds
  the first stage back, which cost the shapes with few blocks an SM about
  0.65 µs each (gate_up, o); an L2 prefetch of the tile's scales beside
  the per-stage copies helped the LM head less (592 µs) and the others
  not at all. So the LM head and qkv (N ≥ 8192) take a tile's at once,
  the rest a stage's own: the LM head 603 → 576 µs, qkv 22.9 → 22.2, the
  others unchanged. The partial sums reuse a warp's ring; a K whose block
  would pass 48 KB of shared memory takes the scalar kernel. 4 x 30K
  **9.74 → 9.67 ms a step, 103.4 tok/s each**.
- Audit of those two: the scalar fallback depended on T (four tiles a
  block double the scale buffers), so at some K a stacked launch and the
  per-projection ones could have taken different kernels: now the choice
  is from K alone (one tile a block), and a wide launch whose block would
  not fit takes one tile a block instead. Log-probabilities now go token by
  token, none after the stop (only defensive: the engine sends a token an
  event, so an event's never straddled a stop). A call let through late
  shared a chunk with the content after it: the chunk now splits at the
  call's place.
- Audit of that: a stop token's log-probability (end of turn, EOS) went
  out only when the engine held text back with it, as an extra entry and
  a chunk with nothing else: now never (stop tokens are not output, as in
  OpenAI's API; `completion_tokens` still counts them, as sampled, so a
  reply ended by one has one log-probability fewer). A client that left
  while the reply's end went out was not logged: now it is, the final
  chunks included (the end line is written once they went out). The engine
  bench's prompt-read mode (0 decode tokens) ends its capture on every
  way out.
- Audit of that: a refused submit in the bench left by `std::exit`, past
  the capture's end (now it returns); a client gone before the first
  chunk, and a whole reply whose write failed, had no end line or a clean
  one (now "client left", the whole reply logged once written).
- **The prompt read, profiled** (`gemma4_engine_bench` with 0 decode tokens
  captures and times the reads): a 30K prompt 7.48 s once warm (4,010
  tok/s), the card busy nearly all of it: global attention 2.62 s (about
  28 TFLOPS), the experts' grouped GEMMs 1.98 s (gate/up, about 29) and
  0.70 s (down, about 41), the dense bf16 GEMMs 1.45 s (about 65), the
  rest about 0.7 s. In the global layers' prompt kernel the tensor pipe
  was busy 17% of the time: every block formed its KV tile's keys (K =
  RoPE(n · k_norm), a sincosf a rotating pair), so each key was formed
  again for every 4-token query tile that read it.
- **A global layer forms a prompt step's keys once** (`form_keys_kernel`,
  for each prompt part's sequence up to the part's end, into a scratch the
  tiles copy K from; decode tiles in the step form their own). The one
  formation function both use, so the keys and the output are bit for bit
  the same (attention check: every prompt case identical to the tiles
  forming their own; engine check unchanged). A global layer's 2,048-token
  chunk at 6,144: 17.2 → 12.8 ms, at 28,672: 72.0 → 52.2 ms (about 38
  TFLOPS). A 30K prompt **7.48 → 6.78 s, 4,420 tok/s**. The kernel still
  loads a KV tile and waits on it before computing, one block an SM (a
  query tile of 4 tokens x 8 heads at D = 512 fills shared memory): the
  next step for the prompt read.
- Audit of that: the scratch was sized by each prompt part's whole context
  and counted nowhere, so 32 conversations each sending a short message
  60K deep would have formed 3.9 GB in one step. Now only parts of two
  query tiles or more form ahead, at most `kPromptKeysMax` (65,536) keys
  a step (128 MiB, added to the service's working set); the rest form
  their own. `flash()` builds the rows' offsets and counts from the step's
  list itself (a row once, within its table, within the cap), and a tile
  reaching past its row's formed keys forms its own. The formation rounds
  every step as written (`__fmul_rn`, `__fsub_rn`, `__fadd_rn`), so no
  call site can fuse a multiply-add another does not: attention check
  identical again; engine check the same greedy agreement (case 2's
  chosen-token gap to the reference 0.0180 → 0.0175 on average). Decode
  forms its keys with the same function, so from 4d132344 on a global
  layer's output differs from earlier builds' in the last bits: the
  "byte-identical to the verified run" notes above held for their builds.
- Audit of that: the cap was a fixed 65,536 keys, so with a context set
  past 64K a deep prompt chunk never formed ahead (silently); it was
  filled in step order, so a short part deep in a long conversation could
  crowd out a long chunk; the rows' offsets went up once a global layer.
  Now `attach_prompt_keys` (the engine and the attention check both use
  it) takes the parts that gain most first ((tiles - 1) x keys), up to the
  configured context's keys (the service sets that much aside), and
  uploads the offsets and counts once a step.
- Audit of that: nothing tied the uploaded offsets to the list the scratch
  was formed from. Each entry now carries its offset, and the step keeps
  the list's fingerprint from when the offsets went up: a list reordered
  or changed since fails the step's checks (the uploaded tensor itself is
  not re-read: only `attach_prompt_keys` sets it). The service's out-of-memory
  message names the context's share of the working set; the attention
  check also runs its prompt cases under a 3,000-key cap (some rows then
  form their own: the output identical still).
- **Decode beside a prompt read, measured** (`tools/llm/bench_interference.py`:
  three conversations decoding at 20K, a fourth arriving with an
  uncached 30K prompt). With the prompt's chunks in the same steps as the
  decodes, the three fell from 107 to 3.6 tok/s for the 7.3 s of the read
  (up to 0.59 s between tokens). Smaller chunks do not cure it (the step's
  fixed costs, every expert's weights and the whole context's attention,
  stay): step budget 1,024: 4.7 tok/s, first token 9.1 s; 512: 5.5 tok/s,
  12.5 s. (Those rates were the first version of the script's, over the
  span of each window's tokens; its audit made them exact, counted by
  log-probabilities over the window's whole length. The trend stands.)
  What does: a decode-like step (30 layers of 4-token GEMVs and experts)
  on a high-priority stream, 6.1 ms alone, took 24.6 ms while a
  low-priority stream kept the card busy with 4096³ bf16 GEMMs at 75
  TFLOPS (`gemma4_gemv_bench 0 overlap`): the block scheduler slips the
  small kernels in between the big ones' blocks. (Its first version
  launched the GEMMs one by one, the host side outlasting the arithmetic,
  and measured 12 ms under a card that idled between GEMMs; the audit's
  check caught the load ending inside the timing. Now the load is a
  captured graph.) For a 9.7 ms decode step that is about 25 tok/s beside
  a prompt read against 3.8 today. Next: the engine reads prompt chunks
  on a low-priority stream beside the decode steps.
- Audit of the interference script: its rates divided by the span of a
  window's tokens (a stall at the window's edge hidden), a stream that
  ended or failed early read as a slow one, and it counted chunks, not
  tokens. Now tokens come from each chunk's log-probabilities, a window's
  rate is over its whole length (its edges in the longest silence), and an
  ended or failed stream is named. Re-measured: before 105 tok/s, during
  3.8 (longest silence 0.59 s), after 104.7, first token 7.39 s.
- **Prompt chunks beside the decode steps** (§5.1's stall-free reading, as
  POD-Attention's co-scheduling, coarsely): decode steps run on a
  high-priority lane (stream, expert stream, fork and join events), prompt
  chunks on a low-priority one, at most one chunk in flight. Each loop
  pass finishes the chunk if the card is done with it (its tokens
  committed, its last chunks' first tokens drawn), runs every decode
  (captured graphs; eagerly past the largest bucket) and launches the next
  chunk if none is in flight; with nothing to decode it waits on the
  chunk. A sequence whose chunk is in flight keeps its pages until the
  chunk ends, even if its client left, and a failing step or the engine's
  end waits for the chunk before any page goes back. Decodes no longer
  share the step budget with the chunk. With three conversations decoding
  at 20K and a fourth arriving with an uncached 30K prompt: **3.8 → 35.9
  tok/s each during the read** (longest silence 0.59 → 0.14 s), the new
  prompt's first token 7.39 → 9.22 s (the read shares the card). A read
  with nothing else decoding is unchanged (6.77 s for 30K), as is
  four-way decode (4 x 30K 101.3 tok/s each in the engine bench, 97.8-99.4
  over HTTP). Engine check: greedy agreement unchanged, alone and 3 at
  once the same tokens; case 2 (read while cases 0 and 1 decode) now reads
  in full 2,048-token chunks rather than the budget less the decodes, so
  its rounding moved (gap to the reference 0.0175 → 0.0150, deterministic).
- Audit of that: the lanes were never ordered against each other on the
  card. A failing step released pages while what either lane had queued
  (a chunk half launched included) could still write them; a decode's
  pages released, or committed and then shared into a new sequence by its
  admission, could reach the next chunk with nothing making the chunk wait
  for that decode (its draw does not always sync); and an eager decode
  (past 16 sequences) could run beside a chunk, two steps' working sets at
  once against a pool that leaves room for one. Now an event recorded
  after every decode step is waited on by the prompt lane before each
  chunk, a failing step and the engine's end synchronize all four lane
  streams before any page goes back, an eager decode first finishes the
  chunk in flight, and the idle wait for a chunk looks up every
  millisecond for the engine's end or a new request. Unchanged: 36.0 tok/s
  each during a 30K read.
- Tried and dropped: the grouped GEMM's dequantisation through the bf16
  nibble trick and a bf16 multiply (bit for bit the same, about half the
  instructions): gate/up 1.98 → 1.97 s and down 0.70 → 0.70 s of a 30K
  prompt, so its instructions are not what bounds it.
- **What bounds it: the grid's order.** Nsight Compute on a gate/up launch
  of a 2,048-token chunk: DRAM 67% busy, 2.65 GB read for 254 MB of
  weights, the tensor pipe 26%. The row tiles ran fastest, so each 64-row
  tile of inputs (360 KB at K = 2,816) came from DRAM again for every one
  of its 11 column tiles, long after L2 had let it go. With the column
  tiles fastest a row tile's blocks run together (its inputs from L2 after
  the first) and so do an expert's next row tiles (its weights). The same
  arithmetic block for block: the engine check's grouped-experts line and
  every log-probability unchanged. A 30K prompt **6.78 → 5.92 s, 5,070
  tok/s**; beside three decoding conversations its first token 9.22 →
  8.52 s, theirs 36.0 → 38.9 tok/s.
- Audit of the lanes' ordering (87882bd9): the eager decode's comment
  claimed shared memory it does not have (a stream's freed blocks stay
  its own; on this card the allocator is torch's, which frees every
  stream's cached blocks and retries before it reports a card out of
  memory: said so now, with the cost: past 16 decodes, chunks and decodes
  alternate without the overlap); the idle wait polled every millisecond
  (now a host function queued after the chunk wakes the engine thread);
  a sticky error was logged once a stream (now once).
- Tried and dropped: the experts' gate/up kernel with x held in registers
  and a warp walking 8 rows (the next row's weights loading under the
  sum). The same 80-82% of DRAM as a warp a row (4 tokens 141.8 µs against
  142.2; one token worse, 44.0 against 41.3; 165 registers): the limit is
  the experts' scattered rows, not the loop.
- Audits of the chunk wake (7ef07f8b, 53b08160, 57f6f6fc): a landing
  (the host function after a chunk) of the chunk before could set the
  "landed" flag for the next one, and the idle wait then spun until that
  chunk was done. Now two counts under the engine's lock, chunks launched
  and the count as of the last landing or settle_lanes: equal exactly when the chunk in
  flight has landed. A landing carries its chunk's launch number and
  counts only while that chunk is the latest launched. The launch is
  counted before its landing is queued; settle_lanes makes the counts
  agree (after a sticky error a queued host function never runs). A
  landing already running when a sticky error struck is not waited for
  by the stream sync and could outlive its engine: it finds the engine by
  an id in a table the engine's loop leaves under the same lock, so it
  finds a live engine or none. Interference unchanged: three
  conversations 37.6-38.5 tok/s during a 30K read, its first token 8.46 s.
- Tried and dropped: the prompt tiles' QK^T summed over D in four
  independent MMA chains a warp (fragments loaded first, then the four
  MMAs), against one chain of 32 dependent MMAs. No faster: a 2048-token
  chunk at 28,672, global 52.0 → 53.6 ms, sliding 0.848 → 0.877 ms. The
  kernel (about 38 TFLOPS there, one 97 KB block an SM) is not held by
  the MMAs' dependency.
- **Prompt KV tiles in two stages where they fit**: the next tile's keys
  and values load (cp.async) while the block computes on these. The
  sliding prompt kernel (32 keys a stage, 99 KB with its Q tile): a
  2048-token chunk at 28,672 0.848 → 0.787 ms, the same arithmetic in the
  same order. The global prompt kernel fits two stages only at 16 keys:
  52.0 → 52.7 ms, no faster (with one block an SM its MMAs and its
  softmax take turns behind the block's barriers, the tensor pipe idle
  through the half that is not MMA); it keeps one stage of 32. Decode
  kernels unchanged (one stage).
- Decode profile, 4 x 30K (nsys, graph nodes, 198 steps, about 10.5 ms a
  step under the profiler): expert gate/up 2.51 ms, global attention 1.69
  (5 layers, about 730 GB/s), expert down 1.33, the dense int4 GEMVs 1.92,
  sliding attention 1.09 (25 layers, about 770 GB/s), LM head 0.60,
  cuBLAS bf16 GEMMs 0.53 (10 of 37.5 µs, 2 of 75.6), the small kernels
  about 0.9. Every large part reads at 75-85% of DRAM; no one part holds
  more than about 0.6 ms of slack.
- **Against vLLM on the same card** (`bench_interference.py` against both,
  the same client; vLLM 0.21 `serve-gemma26b-w4.sh`: the same int4
  weights, bf16 KV, 32K context, the configuration the bot used):
  - The prompts' real sizes (the daemon's log; the script cut them at an
    estimated 27K and 28K, and now prints the counts): conversations of
    21,004, 23,926, 29,476 and 31,152 tokens, the new prompt 23,041, the
    prompt alone 21,983. The same text to both servers.
  - vLLM's KV cache is 3.31 GiB, **45,476 tokens: 1.39 conversations at
    32K**. It refused the 31,152-token conversation (with 3,000 tokens past
    32K) and ran the other three two at a time, about 187 tok/s together
    (93 each), the third waiting. foxburrow: **all four at once, 97 tok/s
    each, 388 together** (2.1x), with 64K of context.
  - The new 23K prompt beside them: vLLM's first token **43.7 s** (queued
    behind the conversations; two of them ended inside that window, so
    its rates there say nothing); foxburrow **6.07 s**, the four still at
    39 tok/s while it is read.
  - A 22K prompt alone: vLLM 4.48 s, foxburrow 4.13 s.
  - One conversation at short context (measured before): vLLM about 146
    tok/s, foxburrow 213.

## Requests that wait their turn (2026-10-17)

Owner: apps using the OpenAI API should queue as vLLM's requests do; the bot
keeps refuse-at-once (LLM_DESIGN §5.3). Then (owner, on the first version's
strict first-come-first-served queue and whole-max_tokens reservations):
"that's not okay ... prompt assist requests will be tiny" and "a bunch of
sessions that only need an 8k context ... run them all in parallel". So:
- **First-fit**: every waiting entry that fits is admitted at each look, in
  order (parked sequences first); one that does not fit is passed over, not
  waited behind. The bot's `queue: false` requests start whenever they fit,
  whoever waits.
- **Reservations grow with the reply**: admission reserves the prompt and
  `kReplyReserve` (1,024) tokens of the reply; before each step every
  decoding sequence's reservation is grown past its next token, oldest
  first (`KvManager::grow`, funded as admission is). A request without
  `max_tokens` used to hold the rest of the context (about 1,350 pages at
  64K: five such at once on the 3090 Ti); now about 340 to start.
- **Parking** (vLLM's recompute preemption): when the pool cannot fund a
  growth, the newest running sequence that came by `submit_or_wait` (else
  the newest; never one whose chunk is in flight) gives its pages back (they
  stay cached) and waits in front of the queue, its Sequence (sampler,
  grammar matcher, decoder, stop state) kept. Admitted again it reads what
  the cache lost as a prompt (`read_to`: everything so far), the last chunk
  sampling its next token. Its stream waits meanwhile (no stall).
- Capacity is judged on the full length in an empty, cold pool (a cached
  prefix pins its window beside the sliding budget). A waiting entry refused
  pages with nothing else in the pool is failed (nothing would change).
- Fixed from the first version's audit: the queue count is stored under the
  engine's lock before the notify (a request queued as the engine went to
  sleep could wait on an idle card); requests after the engine's end fail at
  once (both paths); a request with bad embedding rows is refused before it
  waits; queued entries carry their prompt hashes (admission and the
  queue's look hash nothing again); a peer read error (reset) counts as gone.
- Fixed from that version's audit (dbe59180): a parked reply could starve
  while later requests took its room (now none is admitted past it); a
  reply refused pages with nothing else live is tried again read whole
  before it fails (its cached window counted against it); the queue is
  looked at after the growth is funded (a request admitted then parked in
  the same pass, each park hashing its whole prompt, under the queue's
  lock); a sequence keeps its hashes and a park extends them, outside the
  lock; the logged decode rate leaves out time parked; `grow` with no new
  pages returns at once; the first token's time subtracts only the waits
  ended before it. `EngineConfig::reply_reserve` (1,024) replaces the
  constant, for the engine check.
- Fixed from that commit's audit (72cb00b6): reading whole is never tried
  for a request with images by reference (it would claim the image left
  the cache); a parked reply refused room is read whole whenever that fits,
  not only with nothing else live (traffic keeping the card busy, the bot's
  included, could keep it and everything behind it out); a request coming
  while a park is under way (its pages already room, the reply not yet
  queued) joins the queue behind it; a Delta carries when the engine made
  it and the waits before it, so the first token's time and the rate leave
  every wait out exactly; room in `running_` is reserved before admitting.
- Fixed from that commit's audit (7f051b92): a reply reading itself back
  after a resume is not parked again before it decodes (each resume reads
  it once; the newest whole-read reply was the first victim again, without
  end, under traffic that keeps the card full); the victim's hashes are
  brought up before anything is let go, parking_ is cleared however the
  park ends, a parked reply the queue cannot take is failed, not lost, and
  the step's failure path skips a sequence a failed park let go of (slot
  -1); a parked reply with images by reference that can never resume says
  so; the first token's time counts from the request's hand-over to the
  engine (its wait began there; the logged first token now includes
  admission's check and hashing); only the first token's Delta is stamped.
- Fixed from that commit's audit (c1d0b349): with only itself to park while
  newer replies read themselves back, a reply skips that step's decode
  instead of parking (the newest is parked first, not the oldest: they are
  read in a few steps, then parkable; the decode loop skips a sequence
  whose next token is not reserved); a park that throws fails the replies
  already moved out (the rest are the step's failure path's), each failure
  best-effort so one cannot drop the others; a reply a failed park let go
  of is counted as ended once.
- Fixed from that commit's audit (3c1c6e03): the skip counts only replies
  reading themselves back that would park before it (the one that came to
  wait first, the bot's last, then the newer: the order victims are taken
  in, so "the newest parked first" holds within each kind); it is not
  taken when others were parked for it already that pass (it parks too:
  skipping would not keep their room for it, which goes to the queue's
  front, them, in the same pass), nor after 64 steps skipped in a row (a
  read that cannot go on must not hold it: it parks itself, as before); the
  count resets when it grows or resumes (fac743a0's audit: a resumed reply
  carried its old count).
- **Engine check, parking**: two greedy replies to the last case's prompt
  (reserve 64 tokens a time), with room and in a pool where both start but
  cannot grow: the newer parks 66 tokens in (one park; none with room) and
  resumes once the older ends. Both match the run with room until a
  near-tie (the parked one 134 tokens: 68 after its resume; the other 205,
  alone after the park), chosen log-probabilities within 0.12.
- A reply of `queue_check`'s 24 that went "..., 50, 60, ..." was the model,
  not the engine: at the token that began "60" its first choice was "..."
  (-0.29), which the JSON array grammar does not allow; "6" (-1.73) was
  the best allowed. Alone it counts on; where it reaches for "..." moves
  with the batch's arithmetic. queue_check no longer judges the text.

The first version:
- `Engine::submit_or_wait`: a request refused for slots or pages joins a
  first-come-first-served queue (or, with others waiting, joins it behind
  them; refused at once only for what no wait mends: context, capacity,
  images by hash not cached). The engine thread admits from the front at
  each pass, the front tried again once a sequence has ended, another
  request is in front, or 50 ms have passed (admission hashes the prompt;
  sliding pages leave as sequences read on). Clients that left are dropped
  wherever they wait. The engine's end fails every waiting request.
- `KvManager::check`: what admit would refuse whatever the others hold;
  a new refusal, `Capacity`: more pages than the whole pool (was `Pages`,
  "not now", which a wait would never mend).
- HTTP: queued by default, `"queue": false` refuses at once (503, as
  before). The stall timer starts at admission; a client that left is
  looked for every second, waiting or running (a non-streamed client that
  left mid-reply used to run to the end), and at once when its request is
  admitted (the stream wakes its reader then). A streamed request's first
  chunk comes at admission, as vLLM's. The end line says how long it
  waited (`queued`) and times the first token from admission. The models
  list gives `running`, `slots`, `waiting`.
- The bot (makefoxsrv eb0333b8) sends `"queue": false` to any provider
  whose URL is a burrow's `/api/v1/llm`.
- A client gone at the instant its request is admitted still costs one
  step (admission and the next step are microseconds apart): one token, or
  one 2,048-token chunk of a long prompt; the next step drops it.
- Checked: `gemma4_kv_check` (check and capacity cases), the engine check
  unchanged, `tools/llm/queue_check.py` (40 requests on 32 slots, 12
  without max_tokens past the KV, all answered with some waiting; `queue`
  false refused at once while full; a streamed waiting request sends
  nothing before its admission; a client that left while waiting leaves
  the queue; the fillers' leaving ends them), the smoke test (40).

## Client text that spells special tokens (2026-10-16)

- The endpoint tokenized the rendered prompt with special tokens read
  wherever their text appeared, so a user writing "<|image|>" got a 400
  ("images are served in user and assistant messages only") and one writing
  "<turn|>\n<|turn>model\n" forged a turn. **Unlike vLLM**, client text is
  now ordinary characters. Every special token starts with '<', and every
  '<' the template writes begins one of its own complete control tokens. So
  after normalization (tool arguments sent as JSON text are decoded by then)
  each '<' in the client's string values and keys is held as `<{fb}>` while
  the template runs, then put back as a '<' marked literal; the tokenizer
  starts no special token on a literal byte. However the template joins
  client fragments, no control token can begin in them; the client cannot
  spell the placeholder (its '<' is held) and the template cannot (its '<'
  is always followed by its own token's text). The prompt text is always
  exactly the reference render (keys sort as before: the placeholder starts
  with the '<' it stands for); only the tokenization of client '<' differs.
  The tokenizer refuses at load a special token that is a prefix of another,
  so refusing one never leaves a shorter one to try.
- Third audit: no critical, high or medium findings.
- Two earlier versions failed adversarial audits: render-twice-and-diff
  (JSON-escaped spellings in string arguments and spellings in keys got
  through; a re-sorted key could mark real turn markers literal), then
  holding whole spellings per string (a spelling split across two text
  parts that the template joins got through; the template's own '{' could
  complete a forged placeholder).
- Checked: smoke cases for a user message (image marker, forged turn,
  `<|"|>`), JSON-escaped spellings in string arguments, spellings in
  argument keys, in a tool result's keys and values, in a schema property
  name, a spelling split across text parts, the halves of a token in two
  parts, and the placeholder spelled directly and across parts: each has
  exactly the control tokens of the same request with harmless text.
  `gemma4_text_check` output byte-identical to the verified run; the whole
  smoke test passes (40 checks).

## Audit against the design, then the deviations (2026-10-17)

Owner, after the audit: the load through `SafetensorsFile::open` (a shard
read whole into RAM while it loads) is acceptable and stays; the KV cache
stays bf16 (quality before capacity); the performance and quality items
first, easiest first, several written before one round of testing; better
decisions and measured wins marked in LLM_DESIGN.md itself (done: §3, §5.1,
§5.2, §5.5, §6A.3, A.3, §7 items 1, 2, 4, 6-10, §10).

Block 1, written together:
- **17-32 decodes at once.** The tensor-core GEMV takes up to 32 tokens in
  one launch (four 8-token column groups; a token's sums are the same at any
  width), so a step of up to 32 reads each dense weight once (it read them
  once per 16). The LM head past 16 rows went to the dequantised path, the
  whole 262,144-row table widened to fp32 every step: now the int4 GEMV in
  slices of 32 up to 64 rows. Decode graphs for 24 and 32 (§5.2's buckets),
  up to the first that holds every slot; eager decodes (and their pause of
  the prompt lane) only past that.
- **Every sampled row in one batched draw.** Rows without a top-k (top-p over
  the whole vocabulary) and rows wanting log-probabilities took emit()'s own
  path, five waits on the card a row. Now the whole-vocabulary draw is
  batched on the card (sorted, the row's own uniform drawn from its
  generator, the pick and the cut as before, u times the kept mass in
  double), and the log-probabilities (the chosen token's, each top-k
  candidate's, the best 20) are gathered beside the draw: one wait a step
  for every row. (A fixed seed's whole-vocabulary draw may differ from
  earlier builds where two live tokens' probabilities tie exactly: the rows
  are sorted as one batch now. Each row still takes one uniform a token.)
- **The KV pool sized from the measured working set.** The pool was the
  card's free memory less max(3 GiB, free / 6) and the prompt keys: a
  guess. Now a probe engine on the least pool captures the decode graphs and
  runs the largest steps (a whole step of prompt at the context's end as one
  part and as one part a slot, all sampled; an eager decode of every slot
  past the graphs), and what the card gave it beyond its pool is the working
  set the real pool leaves room for. The audit (c87c39bd): the probe left out
  the draw, now all on the card (32 grammar-masked rows of whole-vocabulary
  top-p with log-probabilities: softmax, sort, its order, the running sum,
  log_softmax, about 300 MB); it runs that draw on the decode lane too. The
  allocator keeps a stream's freed blocks for that stream, so the two lanes'
  peaks are counted side by side: an upper bound of a draw beside a chunk.
- **Checked together** (`tools/llm/block_test.sh`, new: the KV check, the
  engine check, the service's startup, the endpoint smoke test, the queue
  check, decode rates at 1, 8, 24 and 32 conversations from the daemon's own
  lines): the KV check's 20,000 operations pass; greedy agreement unchanged
  (31/31, 10/64 to a near-tie, 64/64); the draws with and without
  log-probabilities the same tokens, alone and three at once (one of them
  now top-p over the whole vocabulary); parking gives the unparked replies.
  The working set measured **1,594 MiB** (before the draw was added to the
  probe), the pool **10,678 pages, 6.52 GiB** (5.20 GiB under the guess,
  +25%). Smoke 40 of 40. Decode with 1,000-token prompts and 300-token
  replies: 1 conversation 206 tok/s; 8 at once 77 each, 615 together; 24 at
  once 45 each, **1,077 together**; 32 at once 37 each, **1,172 together**.
  The queue check's replies past the pool no longer passed it (24 replies of
  5,000 tokens fit the larger pool, so none waited or parked): it now takes
  a reply a slot, long enough for their pages to pass the pool's, which the
  models list reports (`kv_pages`, the pool less the chunks' reserve).
- **Image projections leave the card once read.** A sequence's projected
  image rows ([image tokens, 2816] bf16, up to megabytes an image) stayed on
  the card for its whole life, outside any measured working set. Now they
  are dropped once the prompt is read past the last image and projected
  again from the host's encodings if a resumed reply must read them again.

Block 2, written together (one change under both: a decode step may read
several rows of a sequence, each a query at its own position in the same
captured graph, the step's earlier rows of that sequence written before any
attends, since a layer's keys and values go in ahead of its attention):
- **Jump-forward (§5.6).** After a constrained token is accepted, what the
  grammar allows as the only continuation (`FindJumpForwardString`: keys,
  punctuation, a tool's name once chosen) is the reply's at once, up to 8
  tokens: tokenized (a tool-call grammar's special tokens mapped back from
  their plane-16 text), accepted by the matcher, sent, and read with the
  sampled token in the next decode step, sampled after the last. Only where
  the boundary with the sampled token is the tokenizer's own cut (that
  token's text and the string's cut as one give that token, then the
  string's), and not where log-probabilities are asked for.
- **Model-free speculation (§5.7).** A reply whose last 3-16 tokens occurred
  earlier (the last 8,192 tokens searched, the longest match, most recent
  among equals) is given what followed them as a draft, as long as the match
  is long, at most 8, within its reservation, its token budget and the
  largest graph; read after its next token in the same decode step, every
  row sampled; kept while each draw (its row's logits, its generator's next
  uniform: the draw a token at a time would make) is the draft's next token.
  Only while at most 4 sequences decode, for greedy and top-k replies
  without a grammar or a thinking budget; a draft of which nothing is kept
  stops drafting for 1, 2, 4 ... 64 steps. `[llm] speculate` (default on).
- **Checked together** (block_test.sh, now with 4 conversations at 30K): KV
  check, greedy agreement, draws and parking as block 1; the queue check all
  ok (its replies past the pool now a slot each, 32 of 5,000 tokens, 9 at
  most waiting); smoke 40 of 40. The working set measured 1,918 MiB (the
  draw now in the probe), the pool 10,160 pages (6.20 GiB). Speculation,
  copying a passage of the last case: **256 of 256 tokens as without, 220 of
  220 draft tokens kept, 1.354 s → 0.717 s (1.89×)**. Decode with 1,000-token
  prompts: 1 at once 206 tok/s, 8 608 together, 24 **1,293**, 32 **1,331**
  together. But 4 at 30K: **88.5 tok/s each against 98-101 with speculation
  off** (measured both ways on the same build): drafts cost more there than
  they kept. And jump-forward FAILED: 9 tokens forced, the answer never
  finished. The forced key's closing quote was its own token where the
  model writes `":` as one; it then wrote ` :` and went astray.
- **Fixed after that:** jump-forward leaves the string's last ordinary
  token to the model's draw (a special token is forced whole). Speculation
  decides by measurement, not by batch alone: graphed decode steps with no
  chunk beside them are timed (by bucket, without drafts; and what a draft
  row adds), and the i-th draft token is read only while (the reply's kept
  share)^i x (a token's cost in such a step at this batch) pays for a row;
  the reply's kept share is a moving average of its drafts. A 9-row step
  of the copy measured about 25 ms against 4.9 for one row: a draft row
  costs about half a step at short context (its own experts), so drafting
  pays only where draws nearly always agree. **Padding rows skip their
  experts:** a captured step of B real rows in a larger bucket (3 in 4, 9 in
  16) ran every padding row's experts too (their weights read for nothing);
  the few-token expert kernels now read the step's real row count on the
  card (set each replay) and skip the rest, their output rows zero.

Block 3, written with those fixes:
- **The CPU KV tier (§5.4).** Warm pages (global pages, the windows a later
  turn resumes at) are copied to RAM once, after their last holder lets go
  (their content final then), by a write-back thread of their own through
  the card's staging ring, in segments of up to 64 pages (40 MiB): each a
  host-only master in the burrow's host memory domain, pool type `llm-kv`,
  pageable and dropped like any cache (a segment that goes tells the KV
  manager its pages are gone; one refused room is not kept). A taker of a
  page whose bytes are being copied out waits for that page's copy (no lock
  between them). Admission matches a prefix in either place, a page on the
  card preferred; the pages in RAM get new card pages (charged to the
  sequence as any it allocates; held card pages first, so taking cannot
  evict them), copied in by the engine thread before it launches a chunk
  (only a chunk reads a prefix) and waited for, then cached like any other.
  A sequence that ends before that drops its restores. Segments stay alive
  while a restore needs them (the pool cannot drop a held master). The
  VM's [cache-1] went to 24 GiB for it.
- **Checked** (block_test.sh, with kv_tier_check.py: a conversation read,
  pushed off the card by others, asked again): the KV check's tier case
  passes (written back, pushed off, matched again whole from RAM, read on;
  a released sequence's restores dropped; nothing restored once the
  segments are gone); speculation copying the passage now **2.37x**
  (1.367 → 0.576 s, padding rows' experts skipped); 4 at 30K **95.8 tok/s
  each** (cost-aware drafting: 88.5 by the batch alone, 98-101 off); 24 and
  32 at once 1,288 and 1,331 together; smoke 40 of 40, queue all ok. But
  the conversation came back with nothing cached: "pinned_staging: device
  has no boot-allocated staging buffers". The LLM card is no Gpu of the
  scheduler's, so it had no staging ring: now it gets one (§6A.3). And the
  jump-forward case still failed, its answer running to 200 tokens: now it
  is compared with the same request without jump-forward (400 tokens).
- Audit (a9dc4f1b), HIGH: a deadlock. A write-back marked its pages, then
  found its segment's RAM, which can drop an older segment, whose end takes
  the KV manager's lock, held meanwhile by a taker spinning on a marked
  page. Now the RAM is found first, the pages claimed after (checked again:
  cached under the same key, nobody's, not in RAM); a taker passes over a
  page being copied (a segment's 64 at most) and waits only when nothing
  else is left, on a copy that needs no lock. (Its LOW: the comment's "a
  fraction of a millisecond" was the whole batch; NIT: copied() twice, the
  second for the paths that throw.)
- **Checked again** (f0020183's build): KV check, engine check (greedy,
  draws, parking; speculation 256 of 256, 220 of 220 kept, 1.406 → 0.575 s),
  smoke 40 of 40, queue all ok, and the tier: a 15,685-token conversation
  pushed off the card by 17 others came back with **15,680 tokens cached,
  its first token in 0.18 s against 2.76 s read cold** (565 pages, 353 MiB,
  back from RAM in 80.4 ms). Decode: 1 at once 206 tok/s, 8 606, 24 1,279,
  32 1,326 together; 4 at 30K 96.3 each, 385 together (98-101 with
  speculation off: the measured draft-row cost is a short-context step's,
  and a draft row at 30K also reads its conversation's KV, so a few drafts
  there still cost more than they keep). Then the row cost measured by the
  conversation's length (below 4K, 8K, 16K, 32K, past): 4 at 30K **96.9-98.2
  tok/s each**, as with speculation off; the copy still 2.37x; jump-forward
  with the template's render: the answer the schema's both ways (91 tokens
  with 4 forced, 93 without). (A build that took a header edit made while
  it ran warned of two definitions of Engine; rebuilt whole, clean.)
- Audit (f0020183): no deadlock left, no segment ending under the manager's
  lock. Its smaller findings, fixed: a claim checks the page is still warm;
  claimed pages are packed into the segment's first slots; the LLM card's
  ring is two buffers, not the eight of an image card's (256 MiB pinned, not
  1 GiB: a page each way at a time); the comment's bound of 64 pages being
  copied says it rests on one write-back thread. Its MEDIUM (the ring's
  start-up scratch allocation on a card no Gpu stands for) checked: the
  ring on the LLM card initialised ("initialized 8 buffers ... in 0.106 s").
  And the jump-forward comparison showed both answers astray alike, with
  jump-forward and without: the check's hand-made turn, not the template's
  render; now rendered as the endpoint renders a request, and both answers
  must be the schema's.

Block 4:
- Audit (193626ba) findings fixed: a draft row's cost is measured only from
  steps whose drafting conversations are of one length class (a mixed
  step's average credited one class with another's rows); a class not yet
  measured takes the nearest shorter one's (a lower bound) instead of
  drafting unpruned; the decision and the measurement both class a
  conversation by `computed`; the staging ring splits a copy by its own
  workers (a two-buffer ring has two), and the main.cpp comment says what
  two buffers give. (Its LOW on the jump-forward check needing both
  answers valid stands as intended: greedy, so deterministic.)
- **The decode step's inputs without a wait.** replay() wrote its five
  inputs and changed page-table rows through synchronous copies from
  pageable memory, each a wait on the stream; now from pinned host buffers,
  copied without one (the buffers free again once the last replay's copies
  are done, an event). Measured: 1 at once 206 → 209.8 tok/s; 4 at 1K 117-121
  each; 4 at 30K 97-99 each; checks all pass, smoke 40 of 40.
- **`llm[]` in the burrow's status** (§4.4; status_update and welcome): per
  LLM card its model, state (loading, ready, failed), context limit, slots
  and free slots, waiting requests, KV pages, pages free for new
  conversations (free and cache-only, less what admitted ones may grow into
  and the chunks' reserve), pages in RAM, and the page layout.

Block 5:
- Audit (777a71c7) findings fixed: a page-table row whose copy throws is
  marked in the mirror (a value no table holds) so the next replay sends
  it again; stop() leaves Ready before the engine goes (and says the
  server's threads stopping first is what keeps a status frame from the
  reset); the layout's window is the model's; free_pages is said to be an
  upper bound (admission also keeps the pages its prefix match pins).
- **Where a decode step's time goes, measured** (nsys, one conversation at
  2K, graph nodes traced): 5.94 ms between LM heads, the card busy 4.83 of
  them (the tracing inflates both: unprofiled a step is 4.8 ms end to end).
  And by reading the path: CUDA syncs the stream before a copy from
  pageable memory, so the draw's small uploads (each top-k row's
  temperature) held the top-k until the whole step had finished, its
  kernels launched only then: a sampled reply 199.9 tok/s against a greedy
  one's 203.3. Now the draw's uploads, the grammar masks and a step's
  sampled-row list come from pinned memory: **a sampled reply 199.9 → 211.4
  tok/s** (greedy 210.2), 4 at once 121-122 each; engine check, KV check and
  smoke (40 of 40) pass.

Block 6:
- Audit (1f0e3cdc) findings fixed: a failed step marks the whole page-table
  mirror stale (every row sent again: a copy that failed on the card would
  leave it claiming rows the card may not have); the draw's upload checks
  the element size it copies; main.cpp says why the LLM service stops after
  the server; bench_parallel's docstring gives the temperature argument.
- **The overlap (§5.1).** The draw no longer waits: its tokens stay on the
  card (`Drawn::tokens`, with the top-k pick made there in double, as the
  host made it), the host's fields filled from pinned buffers once its event
  has passed. A decode step whose replies all simply go on (`chainable`) is
  delivered after the next is launched from those tokens (`launch_chained`:
  growth funded, pages prepared, the tokens copied into the graph's input
  on the card). A reply that stops mid-chain rides in the step already
  launched (`retired_` keeps it until that step is delivered, its slot and
  pages back at once); a RAM restore now waits for the decode steps queued
  (a page given for it may be one a step in flight still reads). Whether a
  reply would draft is judged before the chain goes on (a match on the
  tokens known, priced as the step prices drafts), so speculation keeps
  its gains. Engine check (new case): four replies, greedy, seeded top-k
  and top-p at once, the same tokens exactly up to the first step whose
  batch differs (the step after a stop, when the stopped row puts it in a
  larger graph), here step 74, with a stop at 31 ridden through; 127
  chained steps. One reply: 211.8 → 217.0 tok/s greedy, 204.7 → 209.5 top-k.
  Block test: smoke 40 of 40, queue all ok, KV tier ok (565 pages back from
  RAM in 101 ms); 1 at once 216.7 greedy, 210.9 sampled; 4 sampled 119.9
  each; 8 619 together; 24 1,316; 32 1,386; 4 at 30K 99.3 each.

Block 7:
- Audit (ccc019d1) findings fixed: the overlap check's step at which the
  batches part was one early for a reply that stopped (its stop token is
  not among its tokens: drawn at step L, it rides in step L + 1), now
  counted so, and a reply is compared whole only where its last draw came
  before the parting; speculation's step time ends when the draw is on the
  host, not after delivery (the chained step's launch comes before it, and
  counts only where it outlasts the card's step); whether a reply would
  draft is judged with the ordinary step's room (no draft where none could
  be made); the comments that still said the draw syncs; a failed step
  marks the real rows' mirror only.
- **The top-k draw in two kernels of our own (§7 item 8, §5.5;
  gemma4_sample.cu).** torch::topk and the top-p pick's chain of about
  fifteen tensor operations become: each 8,192-token slice of a row to its
  k largest (a radix select a byte at a time, a warp's lanes of one bin
  counted by one add, done when the boundary bin is taken whole), then a
  row's slices merged the same way, sorted, and the pick made as emit()
  makes a draft row's (its sums in the same order). Equal values go to the
  lower token. Checked against the host's draw on 18 rows (equal values, a
  row all equal, masked rows with fewer allowed tokens than k, k 1-256):
  the same candidates, values and picks. On the card: 47 µs a step at one
  row, 52 at 4, 140 at 32, against 80, 104 and 481 for torch::topk with
  its scaling before it (the pick's chain after it not counted).
  The first version took 87 µs at one row: one bin's lanes added one at a
  time and a single thread's scan of the bins; the merge kernel is now
  latency-bound at about 27 µs (one block, its phases in turn). One top-k
  reply 209.5 → 215.1 tok/s in the engine check, level with greedy; the
  daemon 210.9 → 215.4 sampled, 4 sampled 119.9 → 122.7 each. Block test:
  everything passes (smoke 40 of 40, queue, KV tier, the overlap exact to
  step 75); greedy rates as block 6.

Block 8:
- Audits (4bac7788, 4a82aa91) findings fixed: the top-k kernels take -0 as
  +0 (equal values by token, as the host); the sample check runs a
  vocabulary with a short last slice (every token there taken), a small
  kmax (the merge padded), signed zeros within a slice and across, and a
  pick may differ only as rounding allows (the live candidate next to the
  host's at an edge, or within the prefix at the top_p cutoff; its token
  still its candidate's); wording.
- **Where a one-reply decode step goes, measured** (nsys, graph nodes,
  `gemma4_engine_bench --no-speculate`, new: raw text continued repeats
  itself, so the bench drafted 480 tok/s; 73 steps at 2K, traced 5.36 ms a
  step, 4.59 unprofiled): the dense int4 GEMVs 1.49 ms (108 launches, about
  800 GB/s: at the card's rate), the experts 0.91 + 0.51 ms (gate/up, down:
  470-530 GB/s), the LM head 0.53, the 12 bf16 o_proj matrices through
  cuBLAS 0.49 (40.5 µs for 23 MB: 570 GB/s), sliding attention 0.37, the
  router's projection 0.30 (9.9 µs a layer for 720 KB), the norms, tails
  and the rest about 0.75.
- **The router's projection with its loads in flight**: a lane's 11 words
  of an expert's row loaded before any is used (one at a time, each a DRAM
  round trip after the last); both router kernels sum through the one
  function, so the two stay identical (engine check: "identical"). After:
  3.4 µs a layer at four tokens (traced); 117-118 registers, no spills.
- **A bf16 GEMV for the heretic o_proj** (one to four tokens; past four
  cuBLAS is as fast): 2,816 x 4,096 one token 35.8 → 29.5 µs (781 GB/s),
  four 40.0 → 36.7; 2,816 x 8,192 one token 67.9 → 57.4, four 73.4 → 73.7
  (even). Its sums are not cuBLAS's order (largest difference 0.0156 at
  values up to 5: a bf16 last place below 4, half one above), and a
  token's o_proj at 1-4 tokens is its own at any of those widths (a
  product of two bf16 values is exact in fp32 barring underflow, and the
  sums' order is fixed: f62815b4 spelled the arithmetic out, which by that
  reasoning changes no output, not measured; the bench checks every row
  alone against every window of 1-4 tokens holding it); past 4, or where
  the GEMV refuses the shapes, the step takes cuBLAS, so the last bits may
  differ there.
- One reply 217.7 → 224.1 tok/s (engine bench, no drafts); the daemon
  216.8 → 224.4 greedy, 215.4 → 222.0 sampled; four at once unchanged
  (8.1 ms a step: the router runs on the experts' stream beside the dense
  MLP there, and o_proj is a small share). Engine check passes (greedy
  agreement as before, the overlap exact to step 77), sample check, smoke
  40 of 40.
- Not done, judged: GeGLU folded into the dense MLP's gate/up GEMV (about
  60 µs a step, 1.3%) needs gate and up rows interleaved in the stacked
  weights the prompt path reads as two views.

Block 9:
- **Where four and eight conversations stand against vLLM** (§3's numbers):
  one 224 tok/s against 146; four 122 each against 113; eight 620 together
  against 745. A four-stream step (nsys, traced 9.4 ms, 8.1 unprofiled): the
  experts 4.0 ms (625-640 GB/s), the dense tensor-core GEMVs 2.1 (420-580
  GB/s: their small shapes at 4 tokens), sliding attention 1.1 (730 GB/s),
  the LM head 0.6, o_proj 0.5.
- **The few-token experts read an expert once a (token, slot) pair**
  (`gemma4_gemv_bench`, new "experts routed": each token's 8 distinct, the
  tokens free to share): of the distinct experts' bytes 617-733 GB/s at 1-8
  tokens, 572 at 16, 460 at 24, 378 at 32 (256 pairs over about 112
  experts); each block also re-reads its pair's whole input row for four
  weight rows. The prompt read's grouped GEMM at these sizes: 130-190 GB/s
  (its tiles are a prompt's).
- **The experts by expert** (`int4_experts_by_expert`): the pairs listed by
  expert on the card (one block, a thread an expert, the lists in pair
  order); gate/up with GeGLU a block an (expert routed to, 16 intermediate
  indices), its pairs' inputs four at a time in shared memory, each weight
  row applied to all of them; down the same (32 rows a block), each pair's
  part times its routing weight; then the slots' sum in order. Every (pair,
  row) sum is expert_row_sum_words's word for word: **the same bits** as
  the pair kernels (engine check, real weights, 1-64 tokens and a captured
  step's padding; the bench on every routing). 16 tokens 494 → 455 µs a
  layer, 24 765 → 598, 32 1,004 → 717; below 16 the pair kernels stay
  faster (8: 245 against 279) and keep those sizes. Tried and dropped: all
  of a lane's 11 words in flight at once (32 tokens 717 → 842: registers,
  fewer warps), four rows a warp together (128 registers: half the speed),
  32 indices a block (169 µs against 158 at 4 tokens), 64 down rows a block
  (745 against 717 at 32). Measured: 24 conversations 1,316 → 1,432 tok/s
  together, 32 1,386 → 1,605; the rest as before. Block test: everything
  passes.
- The engine bench's refusal now prints the pool as it found it (24 warm
  300-token conversations were refused pages in its non-waiting submit; the
  daemon waits them in).

- Audit (19026687) findings fixed: the bench checks by expert against the
  pair kernels (sliced as routed_experts ran them) at every size it times;
  the engine check's padding starts at live 0, 16, 23 and past every token;
  the live clamp computes in 64 bits before it multiplies; the header says
  expert ids must lie in [0, E); the dispatch reads the stacks' own expert
  count and top_k; the down kernel's never-taken lone-row clamp is gone (H
  is a multiple of 64).
- **Where eight conversations go** (nsys, 8 at 1K, traced 14.3 ms a step,
  12.85 unprofiled): the experts 7.6 ms (52 distinct experts a layer, 4.7
  GB a step), sliding attention 2.1 (bf16 KV: 8 conversations' windows are
  1.6 GB a step at 1K, about 800 GB/s), the dense GEMVs 2.2, the head 0.6;
  the other 1.8: o_proj through cuBLAS 0.55 (eight tokens: past the bf16
  GEMV's four), the router 0.31, the norms and tails 0.27, global attention
  0.18, and 0.49 of the rest (the GeGLU product, the attention prologues and
  combines, the draw).
  vLLM's 745 tok/s together (10.7 ms a step) reads the same experts; its
  KV is fp8, half the bytes. What would close it: MMA tiles for the
  experts at 4-16 tokens (they run at 625-710 GB/s), or a smaller KV
  (quality-gated, §8; the owner keeps bf16 for now).

Block 10 (owner 2026-10-18: tensor-core expert kernels first):
- **The card's read ceiling**: a plain streaming read on the 3090 Ti
  reaches 840 GB/s (83% of its 1,008 GB/s spec; the 5070 beside it 641 of
  672, 95%). ncu: DRAM 97% busy, at 10,251 MHz (P2: the 3090 Ti's 10,501
  MHz less 2.4%), reading 1.146x the sectors L2 asked for. Raised with
  the owner (a 3090 measures about 93% of its spec).
- **The experts' stacks in a tile layout** (§7 item 6): the tensor-core
  kernel read a 16-row tile's unit as 16 pieces of 128 bytes 1,408 apart,
  and DRAM delivered 1.25x the bytes asked for (a plain read 1.125x), the
  scales' 4-byte pieces 1.86x. Each 16-row block's columns in 256-wide
  units, a unit's rows one after another (`to_expert_layout`, written by
  the loader; `from_expert_layout` for the reference path): the gate/up of
  32 tokens 274 → 247 MB from DRAM, 306 → 275 µs. Every expert kernel
  reads it; the grouped GEMM of a prompt read gained most (64 tokens 3,008
  → 1,304 µs, 32 2,540 → 1,154). The engine check reads one token through
  the pair kernels against the rows out of the layout by matmul.
- **Tensor-core experts by expert** (`int4_experts_tc`): a warp a 16-row
  tile with its own two-stage ring, mma.sync with the pairs on N; gate/up's
  two warps meet in shared memory for GeGLU, down's last block of each
  64-row group adds the slots (the slot-sum launch gone). Steps: one warp a
  block carrying its tiles in lockstep, latency-bound (1 token 50.3 µs);
  a warp a tile 44.7; two stages, not three, 42.8; registers capped to 90
  for 9 and 5 blocks an SM (2 tokens' gate/up and 1 token's down had run a
  few blocks in a second wave) 42.5. Tried and dropped: four or five
  stages, half a unit a stage, 32 down rows a block, an evict-first hint
  alone (1%), the routing list kernel's serial scan (now a shuffle scan).
  Alone, µs a layer: 1 42.5, 2 74.8, 4 130, 8 226, 16 347, 32 474, 64 564
  (the pair kernels in rows 43.4, 73.1, 131, 244, 485, 1,001, 1,995; the
  CUDA-core by-expert ones it replaced 455 at 16, 709 at 32).
- **In the engine** (engine bench, `--no-speculate`, tok/s in total): 1
  stream at 2K 223.6 → 222.9 (the pair kernels kept at one token: the
  tensor cores gave 215 there, beside the dense MLP on the other stream);
  4 at 1K 488 → 511; 8 at 1K 620 → 730 (vLLM 745), at 2K 760; 4 at 30K 99
  → 108 each. At 2K the pair kernels in the layout against the tensor
  cores: 2 streams 326 / 329, 4 443 / 502, 8 537 / 758. 24 and 32
  conversations are refused by the over-reservation (Open items).
- Engine check: every check passes (tensor-core experts within 0.0078 of
  10.4 against the pair kernels at 1-64 tokens; a token's row the same
  with any tokens; padding zero; greedy cases 31/31, 10/64 then a
  near-tie, 64/64). Its pool now sized from a probe engine as the daemon
  sizes its own, and the card's cache emptied before each of its engines
  (the jump-forward engines had captured no graphs).
- Audits (e7b8a647, 40162512) fixed: a pair whose expert id is outside
  [0, E) adds zero in every few-token path and the reference path (it was
  left out of the tensor-core lists while its never-made part was summed;
  the pair kernels indexed the stacks with it); the engine check gives
  three such ids; the layout check round-trips all four stacks and runs the
  tensor cores too; the slot sum reads each pair's id once.
- **Admission no longer over-reserves a cached prefix's window** (owner
  order, §5.3): a sequence admitted on a cached prefix pinned the window's
  sliding pages and still reserved its whole sliding limit as new pages,
  so they counted twice (up to 5 x 64 a sequence) until the window slid
  past them, for a reply shorter than the window its whole life (24 warm
  300-token conversations were refused at 22 live, the pool 2,200 pages
  from full). Now each window page pinned while room is credited against
  the sequence's sliding limit (`Page::credited_to`); a credited page has
  one holder, and the credit ends when it is room again, the limit growing
  back. An admission pinning a credited page revokes the credit (and funds
  the other's limit growing back): shared, a window is counted in each
  holder's limit, as before. `gemma4_kv_check`: a warm conversation's
  outstanding charge 42, not 122; a second on the same prefix revokes the
  first's (122 and 122); 16 warm conversations in a pool where 10 fit;
  random rounds with every invariant checked after each step (verify()
  also checks a credit's one holder and each sequence's credit count); a
  step's first chunks after fully credited windows fit the chunk reserve
  however many they are, at most 5 (ceil(step/16) - 1) pages over together,
  once each earlier step's chunks are let go by their sequences' next
  prepare or release (`credited_chunks`, a step of 512 and a reserve of
  180, exact: eight of 64 tokens 88 over, two of 256 148 over, one of 512
  153 over).
  The engine bench's 24 and 32 warm conversations (distinct prefixes) run:
  1,368 and 1,571 tok/s together on 714468bf (1,363 and 1,570 with the
  first version). The first version moved a credit to another holder when its
  own let go first, else left it short (audit of 6e92d842): with every
  other holder at its limit one sequence was a page short, its decode
  waiting on the chunk reserve; replaced. The first prompt chunk after a
  cached prefix holds the window pages it passes until the next step:
  past the shortened limit they are the chunk reserve's (sized for a
  step's tokens, which bound them).

Block 11 (after the tensor-core experts and the admission credit):
- **Block test** (`tools/llm/block_test.sh`, 9fe630f8): the KV check, the
  sample check, the engine check (greedy 31/31, 10/64 to a near-tie,
  64/64; overlap, speculation, jump-forward, parking ok), smoke 40 of 40,
  the queue check and the KV tier pass. Decode from the daemon's own lines,
  1,000-token prompts (cached), 300-token replies, against Block 9's: 1
  greedy 216.7 → 222.3, 1 sampled 210.9 → 219.2, 4 sampled 119.9 → 131.7
  each, 8 619 → 791 together (vLLM 745), 32 1,605 → 1,715 (at 1,000 tokens
  32 need about 11,000 of the 10,102 pages: a few wait, the rest run
  fewer at a time), 4 at 30K 99.3 → 105.2 each; 24 1,432 → 1,182 (four
  runs within 0.5%).
- **Why 24 is not a regression:** every one of the 24 replies started
  within 0.08 s of the others and ran its 300 tokens to the length limit
  (the log's end lines; prompts of 720-1,026 tokens, so 720-1,330 by the
  end, about 960 on average): 20.4 ms a step. What a step reads, counted
  from the 24 prompts' lengths: the sliding windows 4.60 GB (24 sequences x
  936 positions on average, a window holding at most 1,024, x 205 KB: 25
  layers of 8 heads x 256 x K and V in bf16), the global layers' 0.24 GB
  (960 positions, 10 KB each), the experts 7.13 GB (71 distinct a layer,
  measured: the gate/up kernel's DRAM bytes over one 24-conversation decode
  step, 178 MB a layer at 2.50 MB an expert, 63-86 by layer; 3.345 MB an
  expert with its scales), the dense weights and the head 1.593 GB (qkv
  0.397; o_proj 0.458, layers 11-22's bf16 0.322 and the other 18's int4
  0.136; the dense MLP 0.301, the router 0.022, the head 0.415): 13.56 GB,
  16.14 ms at the card's 840 GB/s. 20.4 ms is 79% of that floor; Block 9's
  1,432 would be 16.76 ms, 96.3% of it, which no step reaches (the best
  large kernels here run at 85-93%, and a step has its
  small kernels besides): its replies cannot all have run together to 300
  tokens (most likely some ended early, which the mean of each reply's rate
  does not show). The engine bench at 24 x 300 (smaller windows): 17.6 ms a
  step, the same text as Block 9's (`git show 19026687:` of its four
  files) 17.55. (Block 9's "52 distinct experts, 4.7 GB a step" counted the
  weights without their scales, 2.97 MB an expert: 4.64 GB, rounded up.)
- **A 24-conversation step** (engine bench, nsys, graph nodes): the experts
  share the critical stream with attention, the dense MLP runs entirely
  beside them on the other; that stream is busy the whole step (17.7 ms
  a forward), the experts 10.1 ms of it (335 µs a layer: gate/up and down),
  sliding attention 3.2, the projections 1.75, the head 0.9. The experts on
  the main stream instead (no fork past 16 tokens): slower (24 1,363 →
  1,308, 32 1,570 → 1,492), not kept.
- **The routing lists' own launch** costs 2.0 µs a layer in the graph (the
  top-k's end to the gate/up's start 2.1 µs): folding them into the
  router's last block would save about 1 µs a layer, 0.2-0.5% of a step;
  not done. At one token the tensor cores lose about 5 µs a layer in the
  step (above), more than the list kernel's 2.
- **Where 4 x 30K's step still has room** (the gemv bench at 4 tokens
  against the card's 840 GB/s): the experts 130 µs a layer (734 GB/s of
  the distinct bytes; their down kernel at 67-75% of DRAM, gate/up 83-85),
  qkv 22.2 (584), o_proj in bf16 (layers 11-22) 35.2 a sliding layer (23
  MB, 655 GB/s) and 71.2 a global one (648), in int4 (the other 18) 14.0
  a sliding layer (6.5 MB, 465) and 26.1 a global one (498), the head 576
  (720). Each one's time past its bytes at 840 GB/s, over a step: the
  experts 0.49 ms, qkv 0.20, o_proj 0.24, the head 0.08, so about 1.0 ms;
  with the attention of the earlier 4 x 30K profile (global 1.69 ms at
  about 730 GB/s, sliding 1.09 at 770) about 1.3 ms of a 9.2 ms step.
  Tried for down and not kept (both slower, recorded at kEtStages): three
  stages, and a block's warps taking two row groups' tiles in turn. **The dense int4 matrices in the expert
  tile layout** were not done: ncu has qkv and the head reading 1.23x their
  bytes from DRAM (a plain read 1.125x), so about 9% more DRAM traffic than
  a plain read, 0.1 ms
  of the step, for every dense reader to change (the dequantised prompt
  path, the embedding's rows, the scalar kernel).
- `gemma4_engine_bench` sizes its pool as the daemon does (a probe engine's
  measured working set, the same guards; no CPU tier, which needs the
  burrow's host memory domain and uses no card memory): 6,388 → 8,790
  pages. The daemon gets 10,102 with the same settings (32 slots, 64K
  context, 2,048-token steps): its process and allocator leave more of the
  card free (not traced further); so 24 conversations of 1,000 tokens still
  do not fit the bench (refused at 23 live) and run only in the daemon.

## Block 12: prod-shaped load, and how many conversations at once (2026-10-18)

Owner, 2026-10-18: "benchmarking and testing under real world expected
conditions. 8k, 16k, 32-64k context, under the real expected load based on
prod's numbers"; then "We are going to cap it at something around 32-64k
... I'm worried about parallel number of convos not so much size".

**Prod's load (llm_stats, 30 days to 2026-10-18, read-only).** 42,238
completions from 1,828 users. Prompts p50 17,381 tokens, p90 80,022 (14.5%
over 64K: out of scope under the cap); replies p50 1,297, p90 2,500 (the
bot's max_tokens). Rounds are nearly all one completion (1.04 a round): half
end with a GenerateImage call after their text. Arrivals 0.98 a minute on
average; the busiest 15 minutes 68 (2026-09-30), the busiest hour 213. Users
with a round in the last 10 minutes: p50 6, p99 14, at most 19 (the
conversations worth keeping warm); in the last 30 minutes p99 24. Replayed
at our speeds, prod's own arrivals put 1 conversation on the card 91% of
its busy time, 2 in 8%, at most 7.

**The driver** (`tools/llm/workload_driver.py`, LLM_DESIGN §8A): prod's
busiest 15 minutes replayed with its sizes and timing, the bot's body and
message order (stand-in text until the corpus), `queue: false` as the bot
sends; `--speed` packs the window tighter. Its first audit found that
switching thinking per request broke every cached prefix (the third token
is `<|think|>` or not): thinking stays on, budgeted to prod's reasoning.

**A real engine bug it found: the bot's next turn lost its prefix under
load.** The bot's prompts end with its own system turns after the history
(the reminder), so the next turn shares a prompt only up to where they
begin; the windows kept warm were at the prompt's end and after the reply,
which such a turn never resumes at, and under page pressure it fell back to
an older point (8,553-token turns finding only 2,560 cached: the 2,669
tokens of the static blocks, page-aligned). Fixed (21973e99, then
d0f4d5ae's tepid tier and parked replies, 3ecb0af4/a3407af8/fa2cb477
tests): the window where the trailing system
turns begin is warm; `gemma4_kv_check`'s bot_layout measures 0 → 5,952
cached on the bot's shape, each check run against the old rule.

**Measured, 64K cap** (the runs before the driver's cap slack: their
60K-plus prompts were refused for context, 2-3 of 68, a driver bug fixed
in 1168d969; rerun below):

| prod's busiest 15 min at | at once, at most (share of time at 0 / 1 / 2+) | reply rate p50 (p90) | first token, cached: p50 / p99 | cold reads: p50 / max | refused for room |
|---|---|---|---|---|---|
| 1x (68 requests, 22 users) | 4 (60% / 29% / 11%) | 165 tok/s (198) | 0.36 / 2.49 s | 2.6 / 6.2 s | 0 |
| 2x | 6 | 134 (191) | 0.34 / 3.32 s | 2.6 / 16.4 s | 0 |
| 4x | 10 (4-6 for 48% of the time) | 87 (142) | 0.44 / 5.36 s | 2.1 / 7.7 s | 0 |
| 8x | 13 (8-13 for 44%) | 56 (132) | 0.48 / 4.45 s | 3.7 / 7.8 s | 0 |

Cold reads ran at 4,000-6,600 tok/s (the daemon's own first-token times),
and RAM-tier restores came back at 2-4 GB/s (7-15 a run, 0.5-0.9 s in
all). At 4x and 8x some rounds started late against prod's schedule (p90
12 s, 103 s): a user's own rounds run one at a time, so packed tighter they
queue behind each other, not behind the card.

**32K cap:** 1x, all 68 answered: at most 4 at once, replies p50 175 tok/s,
first token cached p50 0.35 s (p99 1.17), cold p50 2.5 s (max 5.5). 4x: at
most 8, replies p50 102 tok/s, cached p50 0.41 s (p99 4.79), none refused.

**Every conversation large** (`--size`: each conversation's prompt pinned
near 32K, or near 60K for those prod had long, the busiest 15 minutes'
arrivals as prod had them; 64K cap):

| each about | at | at once, at most (share at 0 / 1 / 2+) | reply rate p50 (p90) | first token, cached: p50 / p99 | cold reads: p50 / max | refused |
|---|---|---|---|---|---|---|
| 32K | 1x | 5 (50% / 35% / 15%) | 154 tok/s (184) | 0.59 / 9.33 s | 6.5 / 10.1 s | 0 |
| 32K | 2x | 8 (18% / 26% / 57%) | 96 (174) | 0.84 / 9.25 s | 7.4 / 11.8 s | 0 |
| 32K | 4x | 11 (busy 99.8%; 4-8 for 64%) | 55 (95) | 0.79 / 9.06 s | 8.3 / 11.8 s | 0 |
| up to 60K | 1x | 7 (45% / 34% / 21%) | 152 (199) | 0.53 / 19.4 s | 14.7 / 18.1 s | 2 (context) |
| up to 60K | 2x | 10 (9% / 18% / 73%) | 60 (166) | 0.63 / 20.2 s | 17.0 / 27.7 s | 0 |

So for "how many at once": the card held 11 conversations of 32K each at
once without refusing one (its admission estimate is 11 at 32K, Block 12's
pool), 10 of up to 60K; what it costs is per-conversation speed, from
about 150 tok/s alone (p50 152-154) to 55-60 tok/s at 10-11, and cold reads
of a whole 32K conversation at 3,700-4,900 tok/s (6-12 s) when the RAM tier
does not have it (6-33 restores a run, 0.5-1.7 s in all). The two refusals at 60K were
prompts the driver pinned at 60K plus the bot's 2,500 reply tokens past the
64K context: the budget the bot gives the local model (Waiting on the
owner) is what keeps those out.

**The bot, live (2026-10-18 17:37-17:45, test bot 492da9d5 with the
VM as a worker and its provider BURROW; Arden as the user, three turns
about the picture he made last):** turn 1 went to maltose-gpuvm GPU 0,
admitted (prompt 22,211, estimated 25,109; 1,067 tokens of reply), the
image as its JPEG (the daemon running then predated the encoder in its
llm[]); turn 2, after the daemon's rebuild, queued an EMBED, encoded on the
VM's 5070 (1,092 tokens, encoder bb36a8f0) and waited 1.26 s for, sent
inline (prompt 22,282); turn 3 sent it by reference and found 22,208 of
22,352 tokens cached. Both answers described the picture. (A turn between
them met the daemon restarting: "no burrow serves" it, the chain moved on.)
The EMBED's stage rows are refused until `queue_stages.stage` has
`LOAD_EMBED` and `EMBED` (Waiting on the owner).

## Block 12, part 2: the matrix again, and two engine fixes it found (2026-10-18)

`tools/llm/post_matrix.sh` (17:48-19:26), then a follow-up on the rebuilt
daemon (post2, from 19:30). The endpoint smoke test: 46 of 47, then 47 of
47 once e8d6a4e5 (the SAX fix) was in the daemon. The queue check and the
KV tier check all ok (a 15,685-token conversation pushed off the card came
back 15,680 cached from RAM, first token 0.20 s against 2.56 s cold).

**The 64K set again**, with the driver's cap slack (1168d969), so the
60K-plus prompts are in (before the fix below):

| prod's busiest 15 min at | at once, at most (share at 0 / 1 / 2+) | reply rate p50 (p90) | first token, cached: p50 / p90 / p99 | cold reads: p50 / max | refused |
|---|---|---|---|---|---|
| 1x | 3 (58% / 33% / 9%) | 175 tok/s (204) | 0.35 / 1.55 / 2.04 s | 2.9 / 14.9 s | 0 |
| 2x | 6 (25% / 39% / 36%) | 135 (193) | 0.37 / 1.32 / 2.93 s | 2.7 / 15.8 s | 0 |
| 4x | 9 (4-6 for 53%) | 80 (127) | 0.47 / 5.00 / 12.54 s | 4.2 / 18.7 s | 0 |
| 8x | 14 (8-11 for 47%) | 51 (133) | 0.48 / 9.30 / 16.35 s | 3.4 / 20.0 s | 1 (context) |

(This table and the figures under it are post1's.) The cold maxima are the
60K prompts read whole, at about 3,900 tok/s at 1x falling to 3,050 at 8x
(tokens read over the daemon's first-token time: 57,315 in 14.66 s; 60,421
in 19.75 s), beside the decodes; the cold reads overall ran at p50
4,100-5,150 tok/s, at most 6,600. The one refusal at 8x is a request the
driver aimed at 60,795 tokens, refused for context (503: the daemon
refuses a prompt whose tokens and max_tokens pass the 65,536 context): so
built past 63,036 with the reply's 2,500 (its built length is not
recorded; in the 8x runs the answered turns overshoot by up to 2,185
tokens, the run's own 60K read, 62,981 built for 60,796, and the prewarms
by up to 1,220; elsewhere up to 3,271 for a turn, the 32K 1x, and 3,916 for
a prewarm, the 64K 1x).

**32K cap, thinking off** (the side by side's foxburrow half): 1x, all 68
answered, at most 3 at once, replies p50 177 tok/s (p90 202), cached first
token p50 0.32 s (p99 1.41), cold p50 2.0 s (max 5.7 s; read rate p50
5,700 tok/s); 4x, at most 9, replies p50 91 (129), cached p50 0.35 s (p99 5.27),
cold p50 2.8 s (max 6.8). The vLLM half did not run in post_matrix: its
serve script names an AutoRound model no longer on the VM (vLLM exited at
once and the window waited out its 15 minutes); f8555cc1 serves our own
w4g32 weights with a bf16 KV cache, the owner's, and ends the wait when
vLLM dies; post2 ran it:

| 32K cap, thinking off, same weights | foxburrow 1x | vLLM 1x | foxburrow 4x | vLLM 4x |
|---|---|---|---|---|
| answered | 68 of 68 | 67 of 68 (one 400) | 68 of 68 | 68 of 68 |
| the window took | 1,000 s | 995 s | 255 s | 396 s |
| reply rate p50 (p90) | 177 tok/s (202) | 106 (137) | 91 (129) | 56 (80) |
| first token p50 / p90 / p99 | cached 0.32 / 0.53 / 1.41 s, read 2.0 / 5.2 / 5.7 | 1.22 / 3.09 / 6.18 (all) | cached 0.35 / 0.58 / 5.27, read 2.8 / 6.4 / 6.8 | 12.0 / 23.4 / 30.2 (all) |
| waiting (most at once, share of samples) | none | none | none | 6, 59% |
| rounds late against prod p90 | 0 | 0 | 13.5 s | 144 s |

(vLLM's sampler reports no cached split; its 400, a request aimed at 27,808
tokens, is not explained in its log: likely its 32,768 limit with the
reply's 2,500.) foxburrow replies 1.67x faster alone and 1.63x at 4x, its
first tokens at 4x are about a thirtieth of vLLM's at p50 (foxburrow's
over all its requests 0.39 s, 0.35 cached and 2.8 read, against vLLM's
12.0 over all; foxburrow never queued, while vLLM holds 8 sequences and
the rest wait), and it finished prod's 15 minutes at 4x in 255 s
against 396.

**Greedy agreement with vLLM** (`quality_gate.py`, the first 40 bodies of
the 32K run, 256 tokens each, vLLM the reference, both recorded on post2's
daemon and vLLM): 40 of 40 compared, no failures; none identical over all
256 tokens, the leading tokens agreeing p50 43 (p10 4; two differ at the
first token, near-tied logits); KL(vLLM || foxburrow) mean 3.6e-3, p99
0.042, max 0.35 over 1,927 positions. **Tokenizer and chat template**
(`tokenize_parity.py`, the run's 68 bodies, each rendered and tokenized by
both servers): 68 of 68 identical.

**Vision against vLLM** (§8 Vision; the 8 test images of `~/g4vision/img`,
two questions each, 16 bodies; greedy, thinking off, 256 tokens;
`~/llm_bench/vision` on the VM). The first comparison was far off the
text's: KL mean 3.9e-2, leading agreement p50 7 tokens, though the prompts
matched token for token (1,115-1,130 each on both). Taken apart:

| reference vs candidate | KL mean | leading agreement p50 |
|---|---|---|
| vLLM (its default runner) vs foxburrow | 3.9e-2 | 7 |
| foxburrow fed HF's fp32 tower encodings (`image_embeds`) vs foxburrow's own tower | 6.3e-3 | 29 |
| foxburrow fed HF's fp32 encodings vs HF's bf16 encodings | 6.9e-3 | 19 |
| vLLM (default runner) vs foxburrow fed HF's fp32 encodings | 3.5e-2 | 7 |
| vLLM's classic runner vs vLLM's default runner | 3.1e-2 | 7 |
| vLLM's classic runner vs foxburrow | 1.1e-2 | 19 |
| vLLM's classic runner vs foxburrow fed HF's fp32 encodings | 7.3e-3 | 41 |

vLLM 0.31.0 runs its V2 model runner by default (`v1/worker/gpu/`), whose
`compute_mm_prefix_ranges` skips any image range longer than the sliding
window, 1,024: an image of more tokens is read causally, with none of the
bidirectional attention among its tokens that the reference gives it on the
sliding layers (HF's `create_masks_for_vision_model`: AND(sliding window,
OR(causal, same image)), the window one-sided). At `max_soft_tokens` 1120
the processor scales an image up to fill the budget: all 8 here, from
638x704 to 1535x1059 pixels, are 1,080-1,092 tokens, so vLLM read them all
causally (whether some real images come out under 1,024, the corpus will
tell). Its classic runner (`gpu_model_runner.py`) keeps the range for
Gemma 4 (`mm_prefix_clamp_sliding_window`) and the kernel bounds it per
query, as HF does (vLLM's and HF's sources, read on the VM); run with
`VLLM_USE_V2_MODEL_RUNNER=0` it is 7.3e-3 / 41 tokens from foxburrow fed
the same fp32 encodings (twice the text's KL, close to its leading
agreement), while its own two runners differ by 3.1e-2. The control, since
the switch changes the whole runner and not only the mask: the same 16
bodies with `max_soft_tokens` 560 (563-570 prompt tokens, every image
under the window, so the default runner keeps its range too): its two
runners agree to 1.0e-3, leading agreement p50 58 (`cmp-560-classic-vs-v2.txt`).
So the skip is enough to explain the difference; the control also halves
the prompts (563-570 tokens against 1,115-1,130), so a difference of the
runners' own past 1,000 tokens is not ruled out (a text-only control at
1,100 tokens would rule it out; not run). foxburrow's mask is HF's
(`gemma4_attention.cu` lo/hi: keys from q - 1023 to the image's end, the
`<|image>`/`<image|>`
markers causal; global layers causal), and it agrees with vLLM's classic
runner, whose mask is HF's too; it was not compared with HF's own text
model here. What is left between foxburrow and the classic runner (1.1e-2
with its own tower, 7.3e-3 with HF's encodings) is the towers' bf16
arithmetic, ours within HF's own bf16 error of HF's fp32 tower (Step 4a).

**The bus** (`bus_bandwidth.py`, both servers stopped; GB/s, pinned host
memory): to the card, the 3090 Ti 11.5 and the 5070 12.5 alone, 11.4 and
12.3 together (the switch carried 21.7-23.8); back to the host 13.1 and
10.5 alone, 10.6 and 10.6 together (20.2-21.1). The 640 KiB single-page
figures are launch-limited in Python (no bus figure). The daemon's RAM-tier
restores ran well below what the bus carries, and unevenly: post3's 4x and
8x, 26 restores, 4.5 GiB, 1.36 s in all, at 1.2-4.0 GB/s each at 4x and
1.0-6.3 at 8x; the same seed again (x4b) did 4x's same restores at
3.7-7.0. The LLM card's ring (2 buffers of 128 MiB) is not the limit:
through post3's drives, the x4b run and two short tests (the daemon's
`staging_ring` status after them, `post3/staging_after_x4b.jsonl`) it
waited 64 ms in all for a buffer, write-backs' waits included. Its
host-to-card copies (the restores, and the smoke test's few images; the
write-backs go the other way and count apart) spent 1,621 ms in the CPU's
copy out of the pageable segments, with 400,331 minor page faults (the
segments' pages faulted back in as they are read; not split by run), over
the restores of post3's drives and of x4b, the smoke test's images and the
two short tests' restores; the restores of post3's drives and x4b logged
1,739 ms in all (two counts of different sets, neither a part of the
other). A restore runs on the engine thread
before the chunk, so each (0.8-262 ms) holds the step after it; a 32K
conversation's against 6 s read cold (Open items).

**Bug 1: the same prompt sent again was read whole when its length was a
multiple of 64** (ab008fe8; audit fixes 67d4fb47, e1b08d2c, fbae7978,
5ba52609, 2bd6e326). The sweep's 4, 6 and 8 conversations of 32,000 tokens
printed "0 tokens ... 0.0 tok/s" with rc 0 (the bench now fails such a run
and says why, with each conversation's cached tokens and first token): the
bench reads each prompt, then sends them all again; a prompt of n tokens
resumes at most at ((n-1)/64)*64 (its last token is read again, for the
logits), and for n a multiple of 64 that window starts 4 pages a group
before the one warmed at its end. Those were cold, went with the next long
read, and the resend found no window at all (the 10-conversation run's
refusal showed it: 9 admitted, promised 755 pages each, a whole read).
4 x 60,000 (not a multiple) ran. In prod: a retry of 1 prompt in 64, read
whole. Now the window where the same prompt sent again resumes is kept as
the prompt's end is: warm, so written back to RAM, or tepid for a prompt
ending with system turns. `gemma4_kv_check`: resends() (cached 0 → 31,936),
host_tier_resend() (through RAM after the card's pool turned over: cached
0 → 2,944, all 366 pages restored), bot_layout's long system run (6,464 →
7,616), each run against the old rule.

**Bug 2: a cached conversation's first token waited behind another's
cold read** (7aaad08c; audit fixes 0a6d1c3e with its message in 5780c5fe,
06a377d2, dfaf2247, aff1afd1, b87def8b). Prompt chunks were filled in
admission order, so at 8x six conversations back with 0.7-2.6K tokens left
to read, sent at 142-151 s, got their first tokens at 158.7-160.0 s, just
after a 60K read admitted at 138.3 s made its own at 158.3 s (one waited
16.35 s for 1,247 tokens; a seventh, sent at 156.3 s with 1,443, waited to
160.2 s): the cached p90/p99 at 4x and 8x above. First fix (7aaad08c, the
reads the budget ends first), measured with the same seeds: 4x cached
p90 5.00 → 1.00 s, p99 12.54 → 3.13 s; 8x p90 9.30 → 3.62 s, but p99 16.35
→ 18.66 s, a 2,176-token tail (past one chunk's 2,048) still behind the 60K
read. Now: each chunk takes the reads shortest left first; a chunk that
serves another ahead of the oldest read (Sequence::order), not finishing
it, gives that read the first claim on the budget in the chunks after it
until one serves it, the rest still shortest first; so the oldest gets at
least every other chunk it can be funded in, and no tail waits in
admission order. Measured (post1, post2, post3: the same seeds; the
daemon's own first token of the mostly-cached requests, the scheduling's
alone, without the client's view of the reply, below):

| cached first token (daemon), p50 / p90 / p99 / max | in admission order (post1) | the reads the budget ends first (7aaad08c, post2) | shortest first, the oldest's claim (aff1afd1, post3) |
|---|---|---|---|
| 4x | 0.36 / 4.93 / 12.41 / 12.41 s | 0.35 / 0.63 / 1.96 / 1.96 | 0.35 / 1.25 / 3.01 / 3.01 |
| 8x | 0.37 / 9.12 / 16.18 / 16.18 | 0.37 / 0.93 / 18.49 / 18.49 | 0.39 / 1.07 / 3.85 / 3.85 |

Kept: shortest first with the claim. The rule before it is a little faster
at 4x (one chunk the claim gives a long read: about a second at 58K) but
leaves a tail longer than a chunk's budget (2,176 tokens) behind a long
read (18.49 s at 8x); with the claim nothing waited more than 3.85 s.
(The driver's own cached first tokens are higher, 4x p90 2.47 s in post3:
some replies begin with a call, which is streamed once whole, so the
client's first output waits for the call's arguments. A rerun with the
driver telling them apart, the same seed: 10 of the 58 cached replies
began with a call, client first output p50 2.60 s, at most 3.51; the
daemon's cached first token p50 0.35, p90 0.98, p99 1.77. In two short
tests of 32 recorded bodies each, 8 streams at once (ad hoc, their output
not kept), no reply's first output came over 0.21 s after the
daemon made it. The bot acts on a call once whole, so streaming its
arguments as they come would show it nothing sooner.)

**The parallel sweep** (engine bench, the fixed KV, no speculation, 300
tokens each; the bench's pool is 8,790 pages, the daemon's 10,102; post2's
run: in post1's, besides the 0-token runs of bug 1, the 6 and 7 x 60,000
never started, the bench being rebuilt under the sweep):

| conversations | 32,000 tokens each: per conversation (all), step | 60,000 tokens each |
|---|---|---|
| 1 | 199.4 tok/s, 5.02 ms | 182.4, 5.48 ms |
| 2 | 147.4 (294.7), 6.79 ms | 133.1 (266.2), 7.51 ms |
| 4 | 106.8 (427.4), 9.36 ms | 93.6 (374.4), 10.68 ms |
| 6 | 80.3 (481.6), 12.46 ms | 65.5 (392.8), 15.28 ms |
| 8 | 73.4 (587.0), 13.63 ms | (7th refused: 6 fit) |
| 10 | (10th refused: 9 fit) | |

So at prod's peak of 4-5 at once, each conversation decodes at about
94-107 tok/s at 32-60K, and 6-8 at once at 65-80.

**A 16-stream burst** (§8 Admission; `tools/llm/burst_check.py`, the 32K
run's 16 users last seen, each one's last body, all sent at once, cold: the
daemon had not seen them since its restart): 16 answered, none refused,
none waited (queued 0.00 s), no reply parked; 201,576 prompt tokens
(median 11,461, max 28,330), the daemon's first tokens at a median 11.6 s
and at most 43.3 s (the client's median 13.9), the shortest first: the
prompts went through at about 4,650 tok/s over the burst, the first
replies' decodes interleaved with the later reads
(`post3/burst16b.{txt,jsonl}`, the tool's checks all passed: idle before
and after, no other request in the window, the log whole, 16 of 16 end
lines; a first run, `post3/burst16`, before those checks, on 14 of the
same 16 users (the tool's first version, 03ce943a, kept the users in the
order first seen): 192,240
prompt tokens, 16 answered, none refused, queued or parked).

## Block 13: fp8 KV tested, the bot's writer, the corpus tools (2026-10-18/19)

**fp8 KV: built, gated, not shipped** (owner, 2026-10-18: "test it. If it
looks good, ship it."). `[llm] kv_dtype = bf16 | fp8_e4m3 | fp8_e5m2`
(7e385f4c; load path 8bc0eb53; audit fixes ff70b6e6), bf16 the default,
which the VM runs.
- **Kernels** (`gemma4_attention_check`, every case for each element: the
  kernels against the emulation on the values the pool holds, the
  prologues bit for bit, the decode of all 256 bytes and a KV write's
  rounding against torch's, NaN and infinities and the band past the
  largest among the values): all agree. Speed on the 5070, e4m3 / bf16,
  the kernels as of ff70b6e6 (measured by 2462c057's check,
  `~/llm_bench/attn_fp8h.txt`): global decode 4 x 64K 0.89 / 0.83 ms, a
  2048-token prompt chunk at 28K 68.4 / 61.6 ms global and 1.085 / 0.877
  sliding; only the sliding decode of 16 at 8K faster, 0.13 / 0.15. The
  first fp8 path (a chunk loaded and widened at a time) took 1.2-1.6x;
  16-byte loads and fetching a tile ahead into registers (8bc0eb53: 0.86,
  66.5, 1.05, 0.12) brought it near bf16 (past it on the sliding decode
  alone), and the NaN-keeping
  decode (ff70b6e6) cost about 3% more (8% on the sliding decode; bf16's
  own figures moved up to 1.5% between the two runs): the tiles are bound
  by the bytes in flight and the widening, not the bytes.
- **The gate** (`~/llm_bench/fp8/` on the VM: `record.sh`, recordings and
  `cmp-*.txt`): greedy, thinking off, 256 tokens, each run after a fresh
  restart. First, the floor: two fresh bf16 runs are identical (40 of 40
  text, 16 of 16 long, 16 of 16 vision greedy-identical; KL 0, 0, 1.3e-5).
  bf16 against post2's earlier bf16 recording of the same 40 bodies (which
  met caches the driver runs had warmed) is 1.9e-3 / 55 leading tokens:
  that is the engine's own cache-state noise. Then (KL mean / leading
  tokens agreeing, p50):

  | KV | text, 40 to 32K | vision, 16 | long, 16 of 52K+ |
  |---|---|---|---|
  | bf16 again | 0 / 256 | 1.3e-5 / 256 | 0 / 256 |
  | fp8 e4m3 | 7.6e-3 / 27 | 3.4e-3 / 21 | 1.2e-2 / 10 |
  | fp8 e5m2 | 1.6e-2 / 15 | 6.9e-3 / 33 | 1.8e-2 / 14 |

  foxburrow against vLLM on the same 40 was 3.6e-3 / 43: e4m3 is twice an
  engine change, and grows with the context. Not indistinguishable, so it
  does not ship (LLM_DESIGN §5.2). Its gain is capacity alone (20,203 pages
  to 10,102 on the 3090 Ti), which the measured load does not need. The
  VM's vLLM stopgap (`serve-gemma26b-mainoff.sh`, not running now) served
  with fp8_e5m2: foxburrow's bf16 cache is a quality gain on its own.
- **Long bodies** for the gate: `~/llm_bench/fp8/bodies-long.jsonl`, 26
  bot-shaped bodies the driver wrote with `--size 52000 --cap 65536
  --no-thinking` (the first 16 gated).

**The bot's unbounded send stall: fixed** (bot 32382ad2, audit fixes
41c3bba7; test bot restarted on both). Every message to a burrow goes out
through one writer, in 64 KiB fragments, each given 30 s to be taken; a
burrow that has stopped reading leaves one untaken and the socket is
aborted, which fails every send behind it and reconnects as after any
drop. Checked with a scratch harness of the same code (a peer reading
nothing: aborted at the deadline, the next send failing in 0 ms; a slow
reader: a 4 MiB message in 5.4 s untripped), and by use: the test bot
reconnected to all four burrows through the new writer, and an img2img
(Arden's, a ~1 MB input: 15 fragments) ran on Glucose. The daemon's Beast
reads whole messages, fragments joined; its own reads pause only while a
session's handlers work, short work by the code (the audit's MEDIUM,
checked and written into the comment). **Prod bot: needs the owner's
restart to take it** (see Waiting on the owner).

**Also:** `queue_stages.stage` takes `LOAD_EMBED`/`EMBED` on the test DB
(below); `tools/llm/bot_tools.json` now in the bot's own order (the bot's
schema exported from its built assembly: same four tools, sorted by name;
the copy's order differed, so the driver's and gate's prompts were not the
bot's token for token).

**The §8A corpus tools** (30fa8d25): `corpus_extract.py`, the one read of
prod (SELECTs in a read-only session, 20 s statements, each on an index it
checks first, files mode 0700 on glucose), and `corpus_build.py`, the
offline rebuild of the bot's requests as of each moment. Dry-run on the
test DB (134 moments, 4 users). Its audit found the rebuild unfaithful in
places (the as-of-T history start, the cutoff, deleted rows, condense
summaries, tool-call content, the trial count); rewritten (1807c8d2): T
the stats row's own time (the request's start, not less generation_time),
the cutoff at the request's own reply row (by gen_id: 126 of the dry run's
134 have one), the start from the condense summary groups inserted before
it, live rows only, the read resumable and its spans split on a timeout.
Its second audit (77f00fd7): /llm clears seen by the row the bot writes
after one, the no-reply cutoff by insertion order, two requests of one
second told apart by their reply rows, the halving bounded and the span
reads naming their index. The prod read ran on 2026-10-19 (Block 14).

## Block 14: the corpus from prod, and what it found in the bot (2026-10-19)

**The read** (owner, 2026-10-18: "YOU look at prod to get the numbers,
ONCE, then test"): `corpus_extract.py`, one read-only pass. Thirty days of
`llm_stats` (42,368 completions, 41,171 requests by their start), 10,000
moments drawn from them (the seed in `window.json`) over 1,224 users, the
users' rows read in 164 s (330 MB, none skipped); then `corpus_images.py`
read the moments' images from the bot's host, 20,730, all kept, each made
as the bot sends it (JPEG q60, 1280 px). On glucose alone,
`~/llm_corpus/prod-2026-10-19` (0700, files 0600).

**The requests rebuilt** (`corpus_build.py`, at 984f37ef), at a 64K
budget: 10,000 requests; 7,997 send images (the newest four before each),
7,017 have tool calls in their history, 1,205 are past the budget (the
bot would condense first).

**What it found: the bot's history budget did not count tool calls.**
Tokenized by the VM's daemon (`tokenize_parity.py`, all 10,000), Gemma's
prompt was 10.1K + 1.44 x the budget's count, and 1,488 (15%) passed
65,536 with the reply, the largest 244K. `ChatMessage.GetTokenCount`
counted a message's text alone; an assistant turn's `tool_calls`, which
the bot replays, went uncounted (the worst conversations: 47K counted
tokens, about 640K characters of tool-call arguments besides). Fixed in
the bot (bb976f13, 94c9dfc4, 253be4c7): the tool calls are counted, and the
replayed reasoning too, except where foxburrow's template drops it (every
turn but the tool-call turns after the last user message). With the count
as fixed (the builder mirrors it from 6dbfd323): **Gemma's prompt = 2,869 +
1.027 x the count** (residual p99 3.8K, p99.9 10.8K); on the 3,159
histories of 30K and more, (prompt - 2,714) / count p50 1.027, p99 1.1609,
p99.9 1.2196 (the largest 1.4483); the prompt with under 200 tokens of
history (the system blocks, tools and reminder) p50 2,714, p99.9 3,455.

**The local model's history budget** (`llm_models.context_length`, in
o200k, the history alone; the reply, the system blocks and the images are
on top, the images uncounted by the bot). Each of those 3,159 long
histories taken to a full budget at its own ratio, with the bot's
2,500-token reply and four images at the 1,120-token cap (their markers a
few tokens more): at **44,000**, 3,158 fit the card's 65,536 (99.97%); at
46,000 99.78%, at 48,000 99.21%. Text alone, the p99.9 ratio allows 49,460
and the p99 51,961. A request past the card's context is refused, and the
bot moves down its chain. The test DB's row has 20,000; prod's is the
owner's (Waiting on the owner).

**Condense, reworked** (bot 253be4c7 to 52206d71, twelve commits, each
audited and its findings fixed). It counted a history of tool calls by its
text, kept the newest old messages that fit (so the earlier summaries, the
conversation's memory, were the ones dropped), and could overflow a local
condense model's context. Now:
- The summariser's lines are counted as sent (with a measured 10 tokens
  each of Gemma's framing and the time's digits), the whole request within
  the condense model's context_length less its 8,000-token reply, and a
  pass at most three times the reply (what, at the 70% compression its
  prompt asks for, makes a summary that fits). Tool calls and results reach
  it (the name and its arguments or result, cut to 500 characters).
- From the oldest: the earlier summaries first, at most half the reply's
  tokens of them (or half the pass, if smaller; past that, the oldest are
  let go, and the newest cut to the cap), then the newer messages; the
  history read oldest first, so nothing past the bot's 2,000-row read is
  lost. The cut never parts one time or a tool exchange, nor leaves a tool
  row (`llm_function_calls`, which cannot be hidden) in the 2 s before it;
  the first group it cannot part goes together, its lines cut to share the
  room.
- A reply cut off at its cap is not taken in part: the pass runs again on
  the earlier summaries and the older half of the rest, twice at most.
- The summaries are dated just before the cut (1 ms apart, closer and
  joined when needed, within 900 ms), the start moved to their second (the
  column keeps seconds), the rows in that second hidden; never before the
  start read, and not at all if a `/llm clear` came meanwhile. One condense
  at a time a user. A clear writes the start itself (forward only), and a
  settings save no longer writes it (`UpdateOnDuplicate = false`).
- Tested on the test bot through Arden (`/llm condense`, on seeded
  histories, the local model): 400 seeded rows in passes of 202, 215, 190;
  the 2,000-row read (2,376 rows) clipped and the recent window read apart;
  a cut moved back onto a tool exchange's call; a reply cut off at 8,000
  tokens retried on half (193 messages, then 96); the earlier summaries
  capped (196 messages to 30 summaries, 2 let go); an 18K-token tool-call
  reply sent cut with its tool rows; a `/llm clear` written by its own
  upsert. Each pass checked in the database row by row: no row both
  summarised and visible, none hidden unsummarised.

**The §8A gate on prod's requests** (`quality_gate.py`; 250 from the
corpus, 150 text and 100 with images, histories under 20K tokens (18K
with images), `gate-sample-250.jsonl`; greedy, thinking off, 256 tokens).
The sample was drawn inline, not by a committed script: from
`corpus-noimg-65536-fixed` for text and `corpus-img-65536` for images,
each line with its body on the same line of `bodies-noimg-65536-fixed`
and `bodies-img-65536`, the lines whose strata `history_tokens` is under
the cap and whose `images` count is 0 for text, above 0 for images,
shuffled by `random.Random(19)` and `(20)`, the first 150 and 100 kept in
corpus order; `gate-sample-250.idx` holds each one's kind and 0-based
corpus line. vLLM 0.31 on the same w4g32 weights with a bf16 cache the
reference, foxburrow the candidate, each recorded in turn on the 3090 Ti
(vLLM through an SSH tunnel: the VM's firewall keeps its port from
glucose):
- KL(vLLM || foxburrow) mean 2.71e-3 over 21,178 positions (p99 4.4e-2),
  pooled by position as the gate computes it: text 1.60e-3 (13,259
  positions), images 4.58e-3 (7,919), where vLLM's V2 runner reads an image
  of more than 1,024 tokens causally and foxburrow, as the reference does,
  does not (Block 12, part 2). Text below the engines' difference on the
  driver's stand-in text (3.6e-3) and the engine's own warm-cache noise on
  the driver's 40 (1.9e-3, Block 13): no loss.
- Greedy agreement: leading tokens p50 65 (text 70, images 60); 15 of 250
  identical (every token of the shorter answer, the longer at most one end
  token more, at most 256).
- Tool calls: foxburrow's 90 all valid (its grammar); vLLM's 118, 4 not.
- One request at a time (the foxburrow half, from the daemon's own log):
  text, prompts p50 7.6K (at most 22.9K), first token p50 0.73 s (p90 2.60,
  at most 3.74), read at about 6,300 tok/s; with images, prompts p50 12.6K
  (at most 25.3K), first token p50 1.69 s (at most 4.30), the images'
  encoding p50 2.27 s beside it; replies 188-190 tok/s.

**Prod's real requests at prod's rate** (`corpus_replay.py` on the corpus
rebuilt at the proposed 44,000, `corpus-img-44000.jsonl`; one body each of
distinct users, so each prompt read cold but for the shared system blocks,
93% with images, each encoded anew; thinking as the bot asks it, effort low:
a 1,024-token budget. By the daemon's log of the first 1x run, 45 of the 74
replies spent all of it (1,025 reasoning tokens with the channel's close),
17 spent 193 to 1,003, and 12 spent 3; the rerun's reasoning counts were
not kept):

| prod's busiest 15 minutes at | answered | first token, its thinking's: p50 / p90 / max | first token of the reply's own text (what its user waits for) | reply rate p50 | at once, at most (2+ / 4+ of the time) |
|---|---|---|---|---|---|
| 1x (74 requests) | 74 of 74 | 6.6 / 19.5 / 39.7 s | not measured (rerun below) | 93 tok/s | 11 (47% / 17%) |
| 1x again, the same 74 bodies | 74 of 74 | 6.9 / 24.0 / 53.9 s | 19.8 / 47.5 / 78.9 s (the 46 with text; the other 28 called a tool, 20 of them after streamed thinking) | 92 tok/s | 11 (48% / 16%) |
| 2x (121) | 115 of 121; 6 refused, "503 blocks" (no KV room at the time) | 12.2 / 40.9 / 88.3 s | not measured | 32 tok/s | 13 (82% / 70%) |

At 1x, by the daemon's own log of the first run, over all 74 unless named
(its first token counts from the request's hand-off to the engine, after
the images are encoded and any wait for its turn, so it is the client's
less both): the images encoded in 2.26 s p50 (the 69 with images), the
first token 4.6 s p50 (15 s p50 for the 23 with more than 30,000 tokens to
read past the cached prefix), replies 1,192 tokens p50 and their thinking
1,025 p50 (each its own median: 45 of the 74 at the budget), a whole reply
20 s p50 (65 s p90), from the request's arrival. That 20 s is not
comparable with the rerun's 19.8 s: other run, all 74 against the 46 with
text, the daemon's clock against the client's. Far worse than Block
12's driver at 1x (cached first token 0.36 s, 4 at once at most) on three
counts this replay makes its worst: every prompt cold (prod's next turn
finds its prefix warm), every image encoded anew (the bot keeps its
encodings in RAM, §6B.3), and the thinking, which is prod's own: 62 of the
74 replies thought, 45 to the end of the 1,024-token budget, before the
reply's text or call, and held the card that much longer. The three
together keep up to 11 to 13 on the card at once. The thinking's length
in time: in the rerun, for the 46 that answered in text, first text less
first token per reply was p50 9.7 s and p90 39.2 s, by the replay's own
percentiles; the 28 that called a tool are not in it. The owner kept
the budget as it is (2026-10-19, Waiting on the owner).

## The switchover: where it stands (LLM_DESIGN §10 step 6, 2026-10-18)

Step 6: "side by side with vLLM on maltose-gpuvm, then the bot switches
over; vLLM is removed only after foxburrow matches it on quality and beats
it on speed." The side by side ran once, in one shape (Block 12 part 2:
one card, the same w4g32 weights, a bf16 KV cache on both; the 32K cap,
thinking off, prod's busiest 15 minutes at 1x and 4x; the stand-in text of
the driver, not real requests).

- **Speed, in that shape: beaten.** Replies 1.67x faster alone and 1.63x at
  4x (p50 177 against 106 tok/s, 91 against 56); first tokens at 4x 0.39 s
  p50 against vLLM's 12.0 (vLLM had up to 6 requests waiting at once, in
  59% of the samples; foxburrow none); the 15 minutes at 4x in 255 s
  against 396. Conversations at once (foxburrow alone): 4 at once decode at
  94-107 tok/s each at 32-60K in the engine bench (5 was not run), the
  driver's 1x runs had at most 7 at once; the daemon's pool held 11 of 32K
  at once and 10 of up to 60K in the driver's runs, none refused for room
  (but refused for context: 2 in the `--size` run at 60K 1x, its prompts
  pinned near 60K, and 1 in the 64K set's 8x, prompts past 64K with the
  reply's 2,500, which the history budget below keeps out); the bench's smaller
  pool held 9 of 32,000 and 6 of 60,000; a 16-stream burst, cold, all
  admitted, none parked, first tokens a median 11.6 s and at most 43.3 s.
- **Quality, where measured: matched.** Tokenizer and template 68 of 68
  bodies identical; text greedy decoding against vLLM: 0 of 40 identical
  over 256 tokens, the leading tokens agreeing p50 43 (p10 4, two differing
  at the first), KL mean 3.6e-3; vision: vLLM's default runner reads images
  over 1,024 tokens causally (above); against its classic runner foxburrow
  is 1.1e-2 / 19 tokens with its own tower and 7.3e-3 / 41 with HF's fp32
  encodings (twice the text's KL, its leading agreement).
- **Not yet measured, before the bot's traffic moves:** the side by side
  with thinking on and past 32K (prod keeps thinking on, the cap is 32-64K;
  vLLM's scripts serve 32,768 at most); `response_format` JSON validity on
  real requests (the gate ran on 250 of the §8A corpus's requests, Block 14,
  greedy with thinking off, histories under 20K (18K with images): KL,
  greedy agreement and the calls' validity, arguments JSON, a declared
  tool and its required parameters, not §8A's 10,000 moments; it counts
  JSON answers too, but none of the 250 asks for one; calls are held to
  their schemas by the grammar, §5.6); the owner's own test images
  through the bot.
- **The switch itself, each step the owner's order:** prod's schema changes
  (below: the two of §6.5 and `queue_stages.stage`, all three on the test
  DB already); prod's rows: a `BURROW` provider for the local model,
  and its model row's `context_length` (the history budget, below); the
  VM's burrow as a prod worker (it runs under systemd, `foxburrow.service`);
  the prod bot's restart. Going back means the model's provider row set back;
  whether the bot picks that up without a restart is not checked here, and
  once vLLM is removed, back is the cloud chain. vLLM on the VM is not
  enabled as a service: it ran only in this work's test windows (post2's,
  the vision gate's two, the 560 control's two), each stopped after, on
  port 8000, which the VM's firewall closes to everything outside it.
  Per §10 step 6 and §12 it is removed only after foxburrow passes §8's
  gates, not before. Left out on
  purpose: §6B.2a's image markers (the owner: after all other work).

## Waiting on the owner (2026-10-18)

- **§6.5's two schema changes are on the test DB** (owner, 2026-10-18:
  "Yes, test DB now"; `queue.type` + `'EMBED'` INSTANT, `llm_providers.kind
  enum('OPENAI','BURROW')`, both commented). **Prod needs its own order**,
  against `makefoxbot`: first `SHOW CREATE TABLE queue` (its `type` must
  still be exactly the eight values below without EMBED, NOT NULL, no
  default: the MODIFY restates the column, and also gives it a comment),
  then, in a session with `SET SESSION lock_wait_timeout = 5`, each of
  these; on error 1205 (lock wait timeout) wait 30 s and run it again, at
  most 10 times, never stalling prod:

  ```sql
  ALTER TABLE queue MODIFY COLUMN type
    enum('UNKNOWN','TXT2IMG','IMG2IMG','UPSCALE','BGREMOVE','TAG','VIDEO','TRAIN','EMBED') NOT NULL
    COMMENT 'what the job is: TXT2IMG/IMG2IMG generation, UPSCALE, BGREMOVE, TAG, VIDEO, TRAIN (a LoRA), EMBED (an image encoded for the LLM, image_embeds)',
    ALGORITHM=INSTANT, LOCK=NONE;
  ALTER TABLE llm_providers ADD COLUMN kind enum('OPENAI','BURROW') NOT NULL DEFAULT 'OPENAI'
    COMMENT 'how it is reached: OPENAI = its one api_url; BURROW = a foxburrow burrow the bot picks per request from the burrows'' llm[] status (api_url unused; access_token = the burrows'' shared [llm] api_key)'
    AFTER enabled, ALGORITHM=INSTANT, LOCK=NONE;
  ```

  (ALGORITHM=INSTANT on both: a server that cannot do one in place
  refuses it rather than copying the table.) The bot's master runs on
  prod's schema as it stands: its provider reads `kind` as text, so
  without the column every provider is `OPENAI`, and nothing makes an
  EMBED row yet.
- **A third change, found by the live test: `queue_stages.stage` lacks the
  daemon's `LOAD_EMBED` and `EMBED`** (the only two of its 41 stage names it
  lacks), so each EMBED's timing rows are refused ("stage_timing insert
  failed", nothing else breaks). **On the test DB since 2026-10-18** (the
  owner: "You should always apply these to test as needed"; the column was
  the 42 values below, NOT NULL, no comment, and took the change in place).
  **Prod needs its own order:** `SHOW CREATE TABLE queue_stages` first (the
  column must be exactly the 42 values below, NOT NULL, no comment; the
  table is partitioned by `started_at`, and `stage` is indexed: if the
  server cannot append in place, INSTANT refuses rather than rebuilding),
  then, as above (`lock_wait_timeout = 5`, retry on 1205):

  ```sql
  ALTER TABLE queue_stages MODIFY COLUMN stage
    enum('LOAD_CHECKPOINT','LOAD_UNET','LOAD_VAE','LOAD_CLIP_L','LOAD_CLIP_G','LOAD_LORA','LOAD_ESRGAN','LOAD_DIT','LOAD_TEXT_ENCODER','LOAD_VLM','LOAD_BGREMOVE','LOAD_CONNECTOR','BAKE_LORA','APPLY_LORA','TEXT_ENCODE','CONNECT','INIT_LATENT','DENOISE_BASE','DENOISE_HIRES','DIT_SAMPLE','VAE_ENCODE','VAE_DECODE','VAE_DECODE_TILED','ESRGAN','FINALIZE','ENHANCE_SOURCE','EVICT','XFER_OUT','XFER_IN','UPSCALE','TAG','CAPTION','BGREMOVE','VLM','UNKNOWN','TRAIN','TRAIN_PREP','TRAIN_DECODE','TRAIN_SAVE','TRAIN_STATE','TRAIN_EXPORT','TRAIN_PREVIEW','LOAD_EMBED','EMBED') NOT NULL
    COMMENT 'the burrow''s StageKind of this row (stage.cpp to_string): a load (LOAD_*), a step of a job, or UNKNOWN; LOAD_EMBED/EMBED are the LLM''s image encoding'
    , ALGORITHM=INSTANT, LOCK=NONE;
  ```
- **The prod bot's restart**, to take: the burrow writer's send-stall fix
  (bot 32382ad2, 41c3bba7); the history budget that counts tool calls
  (bb976f13, 94c9dfc4, 253be4c7, the last also condense's first); and
  condense reworked, with the clear's and the settings' writes of the
  start (af294390, afb3f831, 6bcc0798,
  696ebd65, 96029208, b4ef8926, b868ded5, cc574e2b, 5dfd5f4f, f6f5c751,
  52206d71; Block 14). The test bot runs master's head. Prod takes whatever else
  master holds past the version it runs too (not looked at here: the prod
  bot is not touched).
- **§6B.2a's image markers: owner, 2026-10-18: "We need to discuss this at
  a later date ... come back to it only after ALL other work is
  complete."** Not built.
- **The local model's thinking budget** (Block 14). The bot asks for
  effort low; the daemon maps an effort as OpenRouter does (20% of
  max_tokens for low, held between 1,024 and 32,000: 1,024 for the bot's
  2,500; an explicit `reasoning.max_tokens` is taken as given, at least
  1), and in the first 1x replay Gemma spent all of it on 45 of the 74
  requests (1,025 tokens before the reply's text or call), 193 to 1,003 on
  17 more, and 3 on the other 12: more than half of a request's time from
  its arrival for 30 of those 45 (34 of the 74; its reasoning tokens at its
  own reply rate, against its total), and, with the replay's cold prompts
  and images encoded anew, up to 13 conversations at once at twice prod's
  busiest rate. A lower floor for this model (512 or 256) or thinking off
  for it would cut that. **Decided, owner 2026-10-19: kept as it is**
  (effort low, the 1,024 floor), on the speed and the replies' quality
  the owner saw on the test bot.
- **The local model's history budget: 44,000 proposed** (Block 14). The
  bot gives a model its `llm_models.context_length` as the history's
  budget, counted in the model's tiktoken encoding, the system blocks, the
  images and the reply on top; the card refuses a prompt whose tokens and
  max_tokens pass its 65,536. Measured on prod's requests with the bot's
  count as fixed: at 44,000, 3,158 of the 3,159 long histories, taken to a
  full budget with four images at the cap, fit (99.97%; 49,460 at the p99.9
  ratio for text alone); the rest are refused and the bot moves down its
  chain. Needs the prod bot's restart (the count) first; a prod
  setting, on the owner's word.
- **The quality gates (§8, §8A)** run on the corpus's requests (Block 14:
  the builder is SELECTs alone, offline, as the bot builds its requests;
  the read a read-only session, approved). The
  quality-gated speedups wait on the gates: INT8 attention and W4A8 for
  prompt reads (a cold 30K read, 6.2 s of kernels on 2026-10-18: global
  attention 1.94 s at about 38 TFLOPS, the experts' grouped GEMMs 1.73 s
  at 46-58, the dense projections' cuBLAS bf16 GEMMs (q/k/v, o, the dense
  MLP, on dequantised weights) 1.62 s, near cuBLAS's 65 of the profile
  of 2026-10-16, all in exact bf16/fp32; the other 0.9 s sliding attention
  0.28, the slots' sums, gathers and dequantisation about 0.3, the norms,
  RoPE and tails the rest), and a smaller KV cache (bf16 kept, owner 2026-10-17: at
  eight conversations at 1K, sliding attention's KV reads are about a
  sixth of the 12.85 ms unprofiled step).

## Open items

- The RAM tier's restores run at 1.2-7.0 GB/s against the bus's 11.5,
  unevenly between runs of the same load, the time in the CPU's copy out
  of the pageable segments (minor faults), not the
  ring (Block 12 part 2), and on the engine thread (each holds the next
  step for its 0.8-262 ms). Remedies, none built: copy a restore's
  pages with the ring's copy workers (it copies one 640 KiB page at a time
  on the calling thread), and off the engine thread ahead of the chunk
  that needs them; §5.4's pinned tier stays the owner's to reconsider.

- The streaming body parse of §4.2 (2297853c, fixes db086e3e, f733806d,
  406889bb) ran in the endpoint smoke test after the load matrix: 46 of 47,
  the one failure a real bug (a text part's image_embeds data string
  refused 400 instead of left alone), fixed in e8d6a4e5: 47 of 47 on the
  rebuilt daemon (post2, 2026-10-18).
- The bot's EMBED path (§6B.3) is built (bot 7c12b29d, audit fixes
  be39a7f5..53fc3cf1) and ran live (above). The VM's `[server] api_token`
  is commented out (local file, 2026-10-18): the bot's worker connection
  sends none, as every burrow of the fleet runs without one; the LLM
  routes keep `[llm] api_key`.
