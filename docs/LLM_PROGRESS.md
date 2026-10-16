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
stopgap; the 5070 is enabled with no models yet), port 15888, log
`logs/foxburrowd.log`. Started by hand; a systemd unit is still to do.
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
  service. Images, `response_format` json and forced `tool_choice` answer
  400 "not served yet".

## Open items

- The KV pool's working-set margin in `llm_service.cpp` is a provisional
  bound; it becomes the step's computed plan with the seat API (A.2).
- The request body is read whole up to the computed limit; the SAX
  streaming parse of §4.2 replaces that with images.
- Weights load through `SafetensorsFile::open` (a host copy per shard while
  loading); the seat loader through the staging ring (A.3) replaces it.
