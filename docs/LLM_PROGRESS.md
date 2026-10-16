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
The vLLM venv (`~/vllm/.venv`) stays as the parity reference.

## Step 0

- **VLM captioner removed** (JoyCaption, Qwen2.5-VL, Llama 3, LLaVA
  projector, SigLIP 2, NF4 kernels, `submit_caption`, the REST caption
  route, the `caption` job kind, the `vlm` capability and lane, `[dirs] vlm`,
  the VLM model role and subkinds, the caption stage kinds).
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
- **Burrow on the VM (§12): not started.**

## Step 1

- **Tokenizer** (`gemma4_tokenizer.{hpp,cpp}`): the `tokenizer.json` pipeline
  (24 specials leftmost-longest, ' ' -> U+2581, one BPE word per span, the
  reference's merge loop, byte fallback; decoder with byte runs judged whole;
  a streaming decoder that equals the batch decode).
- **Chat template** (`gemma4_chat.{hpp,cpp}`): `chat_template.jinja` ported
  by hand over vLLM-normalized messages (`normalize_chat_messages`), with
  Python's `strip`, case-insensitive stable `dictsort` and number printing.
- **Parity harness:** `tools/gemma4_text_check.cpp` (C++) against
  `tools/llm/gemma4_text_reference.py` (HF tokenizer + transformers'
  `apply_chat_template` + vLLM's `_postprocess_messages`), fed by
  `tools/llm/gemma4_text_cases.py` (template and tokenizer corner cases).

  ```
  python3 tools/llm/gemma4_text_cases.py > ~/g4cases.jsonl
  ~/vllm/.venv/bin/python tools/llm/gemma4_text_reference.py ~/models/gemma4-26b-qat-heretic-w4g32 < ~/g4cases.jsonl > ~/g4ref.jsonl
  build/gemma4_text_check ~/models/gemma4-26b-qat-heretic-w4g32 < ~/g4cases.jsonl > ~/g4ours.jsonl
  diff ~/g4ref.jsonl ~/g4ours.jsonl
  ```
- Not started: weights loader and repack, forward pass, logit parity.
