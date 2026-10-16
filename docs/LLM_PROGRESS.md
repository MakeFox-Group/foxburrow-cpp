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
- **Logit parity with vLLM, first result:** on a 19-token chat, top-1 agrees
  at every prompt position and all 32 greedy tokens agree; on a 33-token
  prompt, 32 of 33 positions agree and the greedy text diverges at token 10,
  where vLLM itself has a near-tie (its logits are bf16-rounded). The mean
  top-5 log-probability difference is 0.11, larger than rounding should
  give, so each layer is being checked against Hugging Face's own decoder
  layer (`tools/llm/gemma4_layer_reference.py`) before this is called done.

## Step 2 (written, not yet compiled or run)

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
