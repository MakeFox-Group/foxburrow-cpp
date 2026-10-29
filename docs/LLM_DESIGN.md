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
- **Raw images at the LLM endpoint** (ordinary OpenAI `image_url` parts, so
  the endpoint serves any OpenAI client; owner, 2026-10-16, superseding the
  earlier "waits behind the card" rule):
  - They are encoded on any card of that burrow that can run EMBED, never on
    the LLM card; several images spread over the cards that can take them.
  - That card **finishes the request it is processing, then takes exclusive
    use: it runs only EMBED jobs until every pending EMBED is finished**, and
    only then returns to its other work.
  - If the burrow has no card that can run EMBED, the request is rejected.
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
    Venice/OpenRouter). (Owner, 2026-10-17: for the bot. Other apps using the
    OpenAI API wait their turn, as vLLM's requests do: §5.3.)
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
documented for Gemma 3 in `include/foxburrow/gemma3_encoder.hpp:12-31`. They
were re-verified for Gemma 4 in §2A, and **Gemma 4 differs**: its RMSNorm
multiplies by the weight directly, not `(1 + weight)`.

**Weights.** These are our conversion of
`llmfan46/gemma-4-26B-A4B-it-qat-q4_0-unquantized-uncensored-heretic`, made by
`~/quant/q4_0_convert.py` on maltose-gpuvm. It produces compressed-tensors
W4A16: symmetric int4, groups of 32, bf16 scales.
- **Lossless:** the QAT checkpoint already sits on a learned int4 grid, which
  the script recovers per group: the scale is max/k for k = 1..8, refined by
  least squares. 99.5% of groups are exactly on the grid.
- **Kept full precision:** linears that heretic moved off the grid (`o_proj` in
  layers 11-22, per the converted model's ignore list), plus the routers, vision
  tower, embeddings and norms.
- **The engine's own conversion also takes the embedding table (= LM head) to
  int4.** It is 100% on the QAT grid (§2C).
- **The routers stay bf16** even though they are on the grid as well. They
  choose the experts, so the tiny rounding of a recovered scale could flip a
  top-8 choice; at 22 MB they cost nothing to keep exact.
- The vision tower and projector stay bf16.
- **"Lossless" means within bf16 rounding,** not bit-exact. The recovered
  scale is refined by least squares and stored in bf16, so each dequantised
  weight equals the checkpoint's bf16 value to within bf16 rounding. §8's
  parity checks measure the result end to end.
- About 16.7 GB on disk.

The engine loads this format and repacks it at load into the kernels' layout
(§7). A fine-tuned model goes through the same conversion. Fine-tuning that
touches the language model breaks the "on the grid" property, so the
conversion then becomes a real quantisation and needs its own quality check.

**The engine is built for this exact model as it is today (owner, 2026-10-16).**
Per tensor:
- **int4, lossless within bf16 rounding:** every text linear on the grid, and
  the embedding / LM head;
- **bf16:** the 12 heretic-edited `o_proj` matrices (layers 11-22). Ten are
  4096 → 2816 sliding-layer ones; two are 8192 → 2816 global-layer ones
  (layers 11 and 17). They are served by a bf16 GEMM path beside the int4
  kernels.
- **bf16:** the routers, the norms, the per-layer scalars, the vision tower
  and projector.

So the engine supports a per-matrix choice between int4 and bf16, not one
precision for the whole model. Improving the model itself is later work
(§2D), and the engine loads its output unchanged.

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

## 2A. Model specification (verified 2026-10-16)

Read from the reference implementation: Hugging Face transformers
`models/gemma4/modeling_gemma4.py` and `modeling_rope_utils.py` (the version in
the maltose-gpuvm vLLM venv, generation config `transformers_version 5.10.2`),
cross-checked against vLLM 0.31's `gemma4.py` / `gemma4_mm.py` and this
checkpoint's `config.json` and tensors. The engine implements exactly this;
§8's parity checks prove it.

### Text model

- **Embedding.** `x = E[token] × sqrt(2816)`, with the scale computed in the
  weight dtype. E is tied to the LM head.
  - No per-layer embeddings: `hidden_size_per_layer_input = 0`.
  - No KV-shared layers: `num_kv_shared_layers = 0`.
  - `use_double_wide_mlp = false`.
- **RMSNorm** (every norm): `y = x · (mean(x²) + 1e-6)^-0.5 · w`, computed in
  fp32 and cast back.
  - **The weight multiplies directly. This is not Gemma 3's `(1 + w)`.**
  - Some norms have no weight at all (`with_scale = false`): `v_norm`, the
    router's norm, and the vision projector's pre-norm.
- **One decoder layer** (`Gemma4TextDecoderLayer`), with `r` the residual:
  1. `h = attn(input_layernorm(x))`; `x = x + post_attention_layernorm(h)`.
  2. `r = x`.
  3. Dense MLP:
     `d = post_feedforward_layernorm_1(mlp(pre_feedforward_layernorm(r)))`,
     where `mlp(u) = down(gelu_tanh(gate(u)) · up(u))` and the intermediate
     size is 2112.
  4. **Experts, in parallel with the dense MLP, on the same `r`:**
     - router on `r`:
       `s = proj(rmsnorm_noweight(r) · scale · 2816^-0.5)`;
       `p = softmax_fp32(s)`;
       take the top 8;
       renormalise them to sum 1;
       multiply by `per_expert_scale[expert]`.
     - experts on `pre_feedforward_layernorm_2(r)`: each expert is
       `down(gelu_tanh(gate(u)) · up(u))` with intermediate size 704; outputs
       are summed with the routing weights.
     - then `post_feedforward_layernorm_2`.
  5. `x = r + post_feedforward_layernorm(d + experts)`.
  6. **`x = x · layer_scalar`**: a learned per-layer scalar read from the
     checkpoint, for example 0.0986 (layer 0), 0.660 (layer 5), 0.193
     (layer 29). It applies to the whole residual stream after the layer and
     cannot be folded into the weights; it is fused into the residual add.
- **Attention.**
  - Common to both layer types:
    - `q = q_norm(Wq·x)` (RMSNorm with weight, per head), then RoPE;
    - **scaling is 1.0**: the q/k norms replace `1/sqrt(d)`;
    - **no attention-logit soft-cap**;
    - no bias anywhere.
  - **Sliding layers** (25):
    - 16 query heads / 8 KV heads × 256 (GQA 2:1), window 1024;
    - `k = RoPE(k_norm(Wk·x))`, `v = v_norm(Wv·x)` (v_norm has no weight);
    - RoPE theta 10,000 over all 256 dimensions, in the `rotate_half` layout
      (dimension i pairs with i+128).
  - **Global layers** (5: indices 5, 11, 17, 23, 29):
    - 16 query heads / 2 KV heads × 512 (GQA 8:1), full causal;
    - **`attention_k_eq_v`: there is no Wv.** With `t = Wk·x`:
      `k = RoPE(k_norm(t))`, `v = v_norm(t)`.
    - So K and V are *different* tensors derived from one projection. Let
      `n = t / rms(t)`, unit RMS. Then `v = n` and `k = RoPE(n ⊙ w_k)`.
      **The cache stores only `n`**, half of K+V, and the attention kernel
      forms K on load (§7 item 1).
    - vLLM instead loads Wk into both the K and V slots, computes the
      projection twice and caches both tensors.
    - **"Proportional" RoPE,** theta 1,000,000, partial factor 0.25:
      - only 64 of the 256 frequency pairs rotate;
      - their inverse frequencies are `θ^(-2i/512)` for i in 0..63, with
        exponents over the full head width;
      - the other 192 pairs have frequency 0, so they are not rotated;
      - with `rotate_half` pairing, the rotated dimensions are 0-63 and
        256-319.
- **Masks**, exactly as the reference composes them
  (`create_masks_for_vision_model`). For a query at position q and a key at
  position k:
  - **global layers:** allowed iff `k ≤ q`, strictly causal, images included
    (Gemma 4 differs from Gemma 3 here);
  - **sliding layers:** allowed iff
    `(k ≤ q OR (q and k are in the same image span)) AND (q − k < 1024)`;
    - "the same image span" is the run of image soft tokens of one image,
      found by block ids from the token types; the `<|image>` / `<image|>`
      markers are ordinary causal tokens;
    - so inside an image, a token also sees *later* tokens of the same image,
      still within the window;
  - padding positions are masked out.
  - Consequences:
    - a chunk boundary must never split an image's span (as vLLM's prefix-LM
      rule also enforces);
    - the sliding-window kernels must take the bidirectional term from
      per-token span ids, not from the causal position alone.
- **Output.** `final norm → logits = h · Eᵀ → 30 · tanh(logits / 30)` (final
  soft-cap 30).
- **Generation defaults** (`generation_config.json`): temperature 1.0, top-k 64,
  top-p 0.95; stop ids 1 `<eos>`, 106 `<turn|>`, 50 `<|tool_response>`.

### Vision tower (runs on EMBED cards, §6.1)

1. **Preprocessing** (`Gemma4ImageProcessor`):
   - RGB, `max_patches = max_soft_tokens × 9 = 10,080`.
   - **Resize rule** (`get_aspect_ratio_preserving_size`):
     - `f = sqrt(10,080·256 / (H·W))`;
     - `H' = floor(f·H / 48)·48` and `W' = floor(f·W / 48)·48`;
     - if one side rounds to 0, it becomes 48 and the other becomes
       `min(floor(long/short)·48, (10,080/9)·48)`;
     - an error if both are 0 or the product exceeds the budget.
   - **The resize itself is torchvision's** `resize(..., BICUBIC,
     antialias=True)`, the processor's own call. Our C++ path must match it
     numerically; a different bicubic kernel or no antialiasing changes the
     encodings. §8's vision parity test checks this.
   - Rescale by 1/255, no mean/std normalisation.
   - Cut into 16×16 patches, row-major, each flattened (py, px, c) to 768
     values, with (x, y) patch coordinates. Padding patches have position
     (-1, -1).
   - `max_soft_tokens` must be one of 70/140/280/560/1120; we use 1120.
2. **Patch embed:** `Linear(768 → 1152, no bias)` applied to `2·(pixel − 0.5)`,
   plus learned 2D position embeddings (separate x and y tables, 10,240 entries
   each, summed). Padding patches get zero position embedding.
3. **27 encoder layers,** Gemma-style:
   - pre/post norms around attention and around the MLP;
   - 16 heads × 72;
   - q/k norms with weight, v norm without;
   - scaling 1.0;
   - **non-causal** with a padding mask;
   - **2D axial RoPE**, theta 100 (`compute_axial_rope_parameters`,
     `apply_multidimensional_rope`):
     - the head's 72 dimensions split into two 36-wide parts, dimensions 0-35
       for the patch's x position and 36-71 for its y position;
     - each part uses the same 18 inverse frequencies `100^(-2i/36)`, i in
       0..17;
     - each part is rotated with `rotate_half` *within its 36*, pairing i with
       i+18.
     - Padding patches have position (-1, -1); the RoPE inputs are clamped
       like the position-embedding lookup.
   - The MLP is gated GELU-tanh with intermediate size 4304.
   - "Clippable" linears are off (`use_clipped_linears = false`).
4. **Pooler, in fp32:**
   - zero the padding;
   - average each 3×3 block of patches by position: the block index is
     `floor(x/3) + (max_x+1)/3 · floor(y/3)`, and the weights are a one-hot
     matrix divided by 9, applied as an fp32 matmul;
   - this gives `H·W / 48²` soft tokens (at most 1120);
   - then multiply by `sqrt(1152)`, still in fp32. The scaled values can exceed
     the fp16 range, which is why the reference keeps them in fp32.
5. **Standardise, in fp32:** `(h − std_bias) · std_scale`, from checkpoint
   buffers. Only then cast to the model dtype (bf16).
6. **This is the encoder's output at native width 1152** (§6.1). The LLM card
   applies the projector: `Linear(1152 → 2816)` on `rmsnorm_noweight(h)`.
7. **Prompt layout:** each image becomes `<|image>` (255999), then N ×
   `<|image|>` (258880) whose embeddings are the projected soft tokens, then
   `<image|>` (258882). N = (H/16 · W/16) / 9.

## 2B. Chat template and token protocol (verified 2026-10-16)

From this checkpoint's `chat_template.jinja`. The C++ renderer reproduces it
byte for byte (§8).

**Prompt format**
- **Start:** `<bos>`.
- **The system turn** is emitted if `enable_thinking`, tools, or a leading
  system/developer message exist:
  - `<|turn>system\n`;
  - `<|think|>\n` if thinking is enabled;
  - the first system message, trimmed (a list of content parts is joined with
    spaces);
  - each tool as `<|tool>declaration:NAME{...}<tool|>`;
  - `<turn|>\n`.
- **Other turns:** `<|turn>ROLE\n … <turn|>\n`, where `assistant` is rendered
  as `model`.
  - Message text is trimmed.
  - An image part becomes `<|image|>`, expanded as in §2A step 7.
  - Later `system` messages render as ordinary turns with role `system`.

**Gemma's own value syntax** (not JSON) is used in tool declarations, tool
calls and tool responses:
- **strings** are wrapped in the special token `<|"|>` (id 52), never `"`;
- **object keys are bare** in calls and responses, and `<|"|>`-wrapped in
  declarations;
- **keys are emitted sorted** (`dictsort`);
- **types are upper-cased**: `type:<|"|>STRING<|"|>`;
- `true` / `false` / `null`;
- arrays `[a,b]`.

**Tool calls, responses and thinking**
- **A tool call (the model's output):**
  `<|tool_call>call:NAME{key:value,...}<tool_call|>`.
  - Several may follow each other.
  - After its tool calls the model emits `<|tool_response>` (id 50, a stop
    token) and generation stops there.
  - The engine's parser turns each call into an OpenAI `tool_calls` entry with
    JSON `arguments`, converting Gemma's value syntax to JSON. The structured
    decoding grammar (§5.6) is written in Gemma's syntax, not JSON.
- **A tool response,** rendered inside the same model turn and not as a new
  turn: `<|tool_response>response:NAME{key:value}<tool_response|>`. A
  non-object body becomes `{value:...}`.
  - OpenAI `role: tool` messages are matched to their call by
    `tool_call_id`.
- **Thinking:**
  - The model's reasoning appears as `<|channel>thought\n…\n<channel|>` and is
    returned as `reasoning_content`.
  - When thinking is disabled, the generation prompt ends with an empty
    `<|channel>thought\n<channel|>`, so the model skips it.
  - Earlier reasoning is replayed only for turns that made tool calls.
- **The generation prompt** is `<|turn>model\n` (unless a tool call or response
  is pending), followed by the empty thought channel when thinking is off.

**Special tokens**
- `<pad>` 0, `<eos>` 1, `<bos>` 2;
- `<|tool>` 46, `<tool|>` 47, `<|tool_call>` 48, `<tool_call|>` 49,
  `<|tool_response>` 50, `<tool_response|>` 51, `<|"|>` 52;
- `<|think|>` 98, `<|channel>` 100, `<channel|>` 101;
- `<|turn>` 105, `<turn|>` 106;
- `<|image>` 255999, `<|image|>` 258880, `<image|>` 258882;
- audio and video ids exist but are unused.

**Traps the C++ renderer must reproduce exactly** (each one checked byte for
byte against the Jinja render, §8):
- **Trimming:** every message's text is `trim`med. A system message given as a
  list of parts is joined as `part.trim + ' '` per part, leaving a **trailing
  space** before the tool declarations.
- **Only the first system/developer message** goes into the system turn. Later
  system messages (the bot sends several) render as `<|turn>system\n…<turn|>\n`
  turns of their own.
- **The system turn exists only if** thinking is enabled, tools exist, or the
  first message is system/developer. Otherwise the prompt starts directly with
  the first turn.
- **Consecutive assistant messages continue one model turn:** no new
  `<|turn>model`, and the previous one ends with `\n` instead of `<turn|>`.
- **Tool responses go inside the model turn.** A turn that made tool calls and
  has following `role: tool` messages renders them as `<|tool_response>…`
  blocks, matched to calls by `tool_call_id`. If a call has **no** response
  yet, the turn ends with a bare `<|tool_response>`, and the generation prompt
  then adds no `<|turn>model`.
- **Tool-call arguments** given as a JSON *string* are emitted verbatim, not
  converted. Given as an object, they are rendered in Gemma syntax with
  `dictsort`ed keys.
- **Tool declarations** sort properties (`dictsort`) and upper-case types, emit
  `required` lists, and render nested `items` / `properties` recursively, with
  the exact comma rules of the macros.
- **Thinking:**
  - `enable_thinking` defaults to false;
  - `preserve_thinking` defaults to true, so reasoning on *every* earlier
    tool-call turn is replayed, not only the latest;
  - the generation prompt's empty thought channel is added only when thinking
    is off and no tool call is pending.
- **Images inside tool responses** (content parts) render as `<|image|>`
  *after* the response block, and are expanded like any image.

**Stop tokens** are 1, 106 and 50. A generation that stops on 50 is a tool
call awaiting its response, not an end of turn.

## 2C. Model choice and quantization-aware training (2026-10-16)

### Using QAT fully

Measured on our checkpoint (`qat_grid_check.py` on maltose-gpuvm, read-only):
the fraction of 32-wide groups lying exactly on Google's learned int4 grid.

| Tensor | On grid | Consequence |
|---|---|---|
| Attention and MLP linears (control) | 100% | int4, lossless within bf16 rounding (as built) |
| **`embed_tokens`, which is also the LM head (tied)** | **100%** | **int4, lossless within bf16 rounding.** Our build and vLLM both kept it bf16 |
| Expert routers | 100% | **kept bf16 anyway:** they pick the experts, and at 22 MB exactness is free (§2) |
| Vision tower (layers 0 and 26, patch embed) | 0% | not QAT-trained: stays bf16 (EMBED cards) |
| Vision projector | 0% | stays bf16 |
| Heretic-edited `o_proj`, layers 11-22 (12 matrices) | below 99.9% | abliteration moved them off the grid: they stay bf16 |

**The embedding / LM head at int4 is the largest decode win in this design, and
it is lossless within bf16 rounding.**
- Every decode step reads the LM head: 1.48 GB in bf16, 0.42 GB in int4
  including its scales.
- It **replaces §7 item 8's quality-gated INT8 head**: no gate is needed for
  what QAT already trained.
- The embedding lookup dequantises only the rows it reads.
- It frees about 1.06 GB of VRAM for the KV pool.

**What QAT does not cover** for this model:
- Google's QAT trains the 26B-A4B's *weights* only (`q4_0`: symmetric int4,
  groups of 32).
- Activations and the KV cache were not quantisation-trained; only the mobile
  E2B/E4B builds get KV and activation work.
- So INT8 attention, W4A8 prompt reading and INT8/fp8 KV stay quality-gated
  (§8).
- The q4_0 format matches the kernels exactly: group 32, symmetric.

### Which Gemma 4 model, now that we own the engine

The Gemma 4 family (<https://ai.google.dev/gemma/docs/core>) is E2B, E4B, 12B
(dense, encoder-free vision), 26B-A4B (MoE) and 31B (dense). All have
`attention_k_eq_v`, a 1024-token sliding window and 512-wide global heads.
Layer counts are from each model's `config.json` (`layer_types`), read
2026-10-16.

**Per-conversation KV** in *our* layout (global layers storing only `n`,
sliding layers holding only the window), sized here in fp8 as first planned;
the cache built and shipped is bf16 (§5.2), twice these bytes:

| Model | Global bytes / token | Sliding window per conversation | 32K conversation | 64K conversation |
|---|---|---|---|---|
| 26B-A4B (30 layers: 5 global of 2×512, 25 sliding of 8×256) | 5,120 | 105 MB | 0.27 GB | 0.44 GB |
| 12B (48 layers: 8 global of 1×512, 40 sliding of 8×256) | 4,096 | 168 MB | 0.30 GB | 0.44 GB |
| 31B (60 layers: 10 global of 4×512, 50 sliding of 16×256) | 20,480 | 419 MB | 1.09 GB | 1.76 GB |

**On this VM's 3090 Ti.** It reports 23,028 MiB, and vLLM sees 22.11 GiB
usable, not 24 GiB.
- These are estimates; exact numbers come from the seat's plans.
- After graphs and workspace (about 1.5 GB), about 22.2 GB remains for weights
  and KV.
- Weights on card (int4 at 0.5625 bytes/parameter with scales, plus the bf16
  parts):
  - 26B-A4B: about 15.0 GB (including the 12 bf16 heretic `o_proj`, 0.32 GB);
  - 12B: about 6.7 GB (about 10.9B linear parameters + embedding);
  - 31B: about 17.3 GB (about 29.3B linear parameters + embedding).
- **Decode ceilings include reading the conversation's own cache**, at about
  900 GB/s of effective bandwidth.

| Model | KV room | Conversations at 32K | Conversations at 64K | Bytes per decode token at 32K | Single stream at 32K | 16 streams at 32K |
|---|---|---|---|---|---|---|
| **26B-A4B** | ~7.2 GB | **~27** | **~17** | ~2.67 GB (experts 0.80 + dense int4 0.84 + bf16 `o_proj` 0.32 + bf16 routers 0.02 + int4 head 0.42 + KV 0.27) | **~335 tok/s** (~375 at short context) | ~1,000 tok/s (~64% of experts touched + 16 caches) |
| 12B dense | ~15.5 GB | ~51 | ~35 | ~7.0 GB | ~128 tok/s | ~1,250 tok/s |
| 31B dense | ~4.9 GB | ~4 | ~2 | ~18.4 GB | ~49 tok/s | (only 4 fit: ~165 tok/s) |

For comparison, today's vLLM fits 4.67 conversations at 32K and measures
146 tok/s single-stream.

(These figures are fp8's, as planned. With the bf16 cache built (§5.2) the
conversation counts halve, and the KV bytes in each decode token's reads
double (0.27 GB at 32K becomes about 0.54), lowering those ceilings
accordingly. Measured, the daemon's pool of 10,102 pages held 11
conversations of 32K at once and 10 of up to 60K in the driver's runs, none
refused for room: LLM_PROGRESS, Block 12.)

**Decision: keep 26B-A4B.**
- It is by far the fastest per conversation (about 2.6× the 12B, 7× the 31B),
  and per-conversation speed is what users feel.
- With our KV layout it holds about 27 conversations at 32K or 17 at 64K, far
  beyond the owner's goal of 3-4.
- It sits close to the 31B in quality at a fraction of the bytes per token, and
  its heretic build and vision were already validated by the owner (§0).
- **The 12B** would hold about twice as many conversations but at about 40% of
  the per-conversation speed and lower quality. Its encoder-free vision would
  also make EMBED nearly unnecessary. It is the fallback only if concurrency
  ever matters more than quality and speed.
- **The 31B** fits only 2-4 conversations, at about 49 tok/s.

## 2D. Later: improving the model itself (notes only, not implemented)

**Owner rule (2026-10-16):** behaviour changes are made offline in the
weights, never as run-time patches. The engine runs whatever checkpoint it is
given, in the same format.

**Why improve it:**
- llmfan46's heretic edit moved `o_proj` in layers 11-22 off the QAT grid:
  12 bf16 matrices, about 0.23 GB of extra reads per token (about 9% of decode
  traffic at 32K), and the one place the int4 conversion is not lossless.
- Its refusal rate and KL divergence on our own use are unknown.
- Vision is Gemma's own weak point on furry anatomy (§3).

**The pipeline, when it is built:**
1. **Start from Google's base QAT checkpoint**
   (`google/gemma-4-26B-A4B-it-qat-q4_0-unquantized`, about 49 GB in bf16).
   It is not on maltose-gpuvm yet, and the VM has 58 GB free, so the download
   needs planning.
2. **Our own abliteration,** using the same directional-ablation recipe
   heretic applies. Its strength is tuned on our own refusal set for the lowest
   refusal rate at the smallest KL divergence from the base.
3. **Snap the edited matrices back onto each group's int4 grid** (Google's
   learned scales or re-fitted ones). Every text weight is then exactly int4
   again: no bf16 matrices, the 0.23 GB per token saved, and the conversion
   lossless throughout.
4. **Gates:** the snapped model against the unsnapped one, on the refusal set
   and on §8's quality gates (KL, greedy agreement, tools, vision images).
5. **If snapping costs anything measurable:** a short QAT-style fine-tune
   (fake int4 quantisation in the forward, straight-through gradients), so the
   change is trained onto the grid instead of rounded onto it.
6. **The same QAT-style training carries the owner's planned fine-tunes:**
   - furry vocabulary and roleplay quality from hand-picked data;
   - **the vision encoder (option A):** tower + projector on curated furry
     image/description pairs, the language model frozen or trained QAT-style.
     A new tower changes the encoder identity (§6.2), so the bot's cached
     encodings re-key themselves.
7. **Optional, after the engine runs:** an EAGLE-3 draft head trained on the
   final model's hidden states (§5.7).

**What the engine needs from this:** nothing new. The output is the same
checkpoint layout, int4 groups of 32 plus bf16 where needed, so it loads
through the same path and passes the same §8 gates before it serves.

## 3. Today's stopgap (vLLM on maltose-gpuvm) and what it taught

(As it stood on 2026-10-16. Its units are not running now: the VM's card
runs foxburrow, and vLLM ran since only in this work's test windows.)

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

**Measured against this stopgap, 2026-10-17** (the same card, the same int4
weights, bf16 KV in both, the same client, `tools/llm/bench_interference.py`;
docs/LLM_PROGRESS.md has the runs). Wins to keep:
- Four conversations of 21,004-31,152 tokens: vLLM held 1.39 conversations
  of 32K (45,476 tokens of KV), refused the one past 32K and ran the others
  two at a time, about 187 tok/s together; foxburrow ran all four at once,
  97 tok/s each, **388 together (2.1×)**, with 64K of context.
- A new 23K prompt beside them: first token **43.7 s** in vLLM (queued),
  **6.07 s** in foxburrow, the four still decoding at 39 tok/s.
- A 22K prompt alone: 4.48 s against 4.13 s. One conversation at short
  context: about 146 tok/s against 213.

## 4. Where it lives in foxburrow

### 4.1 The LLM card

- **Configuration (owner, 2026-10-16).**
  - The card's `[GPU-<uuid>]` section names the LLM model in `pinned`, exactly
    as a tagging card names its tagger (`pinned = JTP-3`). That makes it an
    **LLM card**.
  - `role` is NOT used: it is a descriptive label that routes nothing
    (`conf/foxburrow.ini.example:678-681`; unknown values become `mixed`,
    `config.cpp:1315-1321`).
  - A `[llm]` section carries the model directory, the shared API key and the
    engine settings. `llm_context` is per card (§4.4).
- **An LLM card runs nothing else.** Like the tagger (REQUIREMENTS 40) it is its
  own entity, not a lane stage. Today every enabled card gets at least one
  scheduler lane, a dispatcher worker and a runner (`main.cpp:1320`,
  `gpus.cpp:47-117`). So an LLM card must also:
  - refuse every ordinary stage in `try_claim_stage` / `accepts_*`;
  - advertise no lanes or capabilities (`slot_openings`, `slot_capabilities`,
    `total_main_lane`).

  That refusal is the one switch a later video-sharing policy relaxes
  (Appendix A.5).
- **Memory is held as standing reservations in the arena's own ledger**
  (REQUIREMENTS 9): weights, the KV block pool, the CUDA-graph pool, and
  workspaces sized from the exact batch geometry. Nothing is allocated behind
  the arena's back. The claims and the APIs they need are in Appendix A.2.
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

**Authentication.** Today the gate checks `api_token` on every request before
the body is read (`src/http_server.cpp:5442`, `auth_ok` at :3911).
- It accepts **any** request when the token is empty (dev mode).
- It also takes the token from the URL (`?apikey=`, `extract_api_token`,
  `:3890-3906`).

The LLM routes are stricter:
- **`[llm] api_key` is required:** with the key empty, the LLM routes are not
  served, and the burrow says so at startup.
- **Header only** (`Authorization: Bearer`), never from the URL, where it would
  end up in logs and proxies. Constant-time compare.
- The gate chooses the key by path: the LLM routes take `[llm] api_key` only;
  everything else keeps `api_token` and today's behaviour.
- **Every JSON string in a request is capped**, except `image_embeds` data:
  - a single text field is capped at the byte bound of the card's
    `llm_context`;
  - message counts and nesting depth are capped too.

  A hostile body cannot make the burrow allocate without limit before the
  streaming parse can refuse it.

**Connections (owner, 2026-10-16).**
- Each HTTP connection is served synchronously by one thread of the handler
  pool for the whole life of a keep-alive connection. The pool is
  `io_threads × 8` threads, 32 by default, with up to 4× that many queued
  (`http_server.cpp:7543-7549`, `7593`, `8400-8415`).
- A streamed reply holds its thread for the whole generation, so the pool grows
  by the burrow's total LLM sequence slots: `io_threads × 8 + llm_slots`.
- **The bot never lets its HTTP client queue a request.**
  - .NET's `MaxConnectionsPerServer` makes extra requests *wait* for a free
    connection, which would be a hidden queue against the refuse-at-once rule.
  - So the bot counts its own in-flight requests per LLM burrow. At `llm_slots`
    it treats that burrow as full and moves down the chain without sending.
  - `MaxConnectionsPerServer` is set a little above `llm_slots`, only as a
    backstop that is never reached.
  - Today it is one unlimited pooled client per provider
    (`Providers.cs:589-607`).
- An idle keep-alive connection is released by the 30 s per-read deadline
  (`kSocketIoTimeoutSeconds`, `http_server.cpp:3631`).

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
(`handle_one_request`, `src/http_server.cpp:5389`) with a 30 s deadline on
each read and write (`SocketDeadline`).
- The only streamed response today is the LoRA download, which writes a header
  with a known `Content-Length` and then raw chunks (`:6144-6175`). SSE has no
  length, so it needs a new writer using Beast's chunked transfer encoding
  (`response_serializer` with `chunked(true)` + `make_chunk`). Each write is
  bounded by the same deadline, one per batch of tokens.
- A client that disconnects or stalls past the deadline aborts its sequence and
  frees its blocks at once.
- The bot's limits on its side are 60 s to the first chunk, 180 s idle and a
  5 min cap (`Providers.cs:160-168`).

**Request fields** (the ones the bot uses, and what vLLM accepts):
- messages (text, `image_url` data URLs, `image_embeds`);
- `tools` and `tool_choice`;
- `response_format` (`json_object`, `json_schema`);
- `max_tokens` / `max_completion_tokens`;
- `temperature`, `top_p`, `top_k`, `seed`, `stop`, `stream`,
  `stream_options.include_usage`;
- `logprobs` / `top_logprobs` (OpenAI shape). The quality gates (§8) need them,
  and any general-purpose client may use them. They come from the logits after
  the soft-cap.
- **Reasoning on/off, in the shapes clients actually send.**
  - The bot sends OpenRouter's `reasoning: {enabled, effort}`
    (`Models.cs:404`).
  - vLLM-style clients send `chat_template_kwargs.enable_thinking`.
  - Both map to the template's `enable_thinking`.
  - Only an integer `reasoning.max_tokens` budgets the thinking
    (`llm_http.cpp` `thinking_budget`): as given (at least 1, not clamped; one
    that is not an integer is passed over, one past INT64_MAX reads as 1).
    When it is spent the channel is closed and the answer follows; a budget
    at or past max_tokens leaves no room for an answer. An effort alone sets
    no budget: Gemma has no effort levels, and the cloud copies of this model
    (Venice, OpenRouter's providers) take an effort as a hint, so the model
    thinks until it is done, within max_tokens. Nor does the vLLM-style
    `chat_template_kwargs` switch.
  - **Changed 2026-10-29 (owner).** Until then an effort was given
    OpenRouter's share of max_tokens (low and minimal 20%, high 80%, else
    50%, held between 1,024 and 32,000): the bot's chat "low" was 1,024
    tokens, and from 10-28 09:10 to 10-29 01:30 51% of chat replies (1,084
    of 2,115) spent all of it -- thinking cut off mid-thought, and replies
    that went astray where the cloud copies, thinking freely, did not. The
    bot's chat cap went from 2,500 to 4,000 output tokens at the same time,
    room for full thinking and the answer (answers alone: median 278
    tokens, 99th percentile about 1,040). The history below is of the old
    rule.
  - The bot's "low" was thus 1,024 tokens, and on prod's requests Gemma spent
    all of it on 45 of the 74 requests of the first 1x replay, 193 to 1,003
    on 17 more, and 3 on the other 12 (LLM_PROGRESS Block 14). The owner
    kept it as it is (2026-10-19), on the speed and the replies' quality
    seen on the test bot.
- **Earlier reasoning on input assistant messages:** `reasoning_content`
  (vLLM), `reasoning` and the bot's `reasoning_details` array
  (`[{type, text}]`, which it stores and replays, `Models.cs:44, 67`) all map to
  the template's reasoning. The template replays it only for turns that made
  tool calls (§2B).
- `user`.

**Response.**
- vLLM's shapes, including `reasoning_content` and streamed `tool_calls`
  deltas.
- **Reasoning is also returned as `reasoning_details`**
  (`[{type: "reasoning.text", text}]`), the field the bot reads
  (`Models.cs:436`).
- Usage reports prompt, cached prompt
  (`prompt_tokens_details.cached_tokens`), completion and
  `completion_tokens_details.reasoning_tokens` (which the bot reads,
  `Models.cs:455`).

### 4.3 Request path

1. Parse the request and validate it against the model's limits.
2. Images. The LLM burrow keeps no embeddings beyond the request that brought
   them.
   - **Our own wire format.** vLLM's Gemma 4 does not support embedding input
     at all (it asserts so, `gemma4_mm.py:1198`), so there is no shape to copy.
     The content part is:

     ```
     {"type": "image_embeds",
      "image_embeds": {
        "encoder": "<64-hex encoder identity, §6.2>",
        "dtype":   "bf16",
        "shape":   [N, 1152],
        "sha256":  "<64-hex>",
        "data":    "<base64>"}}     // omitted when sent by reference
     ```

     - `data` is the raw tensor: bf16, little-endian, row-major, exactly
       `N × 1152 × 2` bytes, with no header and no framing (§6.1).
     - **`sha256` covers exactly those raw bytes**, after base64 decoding.
     - **The burrow never trusts a client's hash:** it hashes the bytes it
       received and refuses a mismatch (400). Only the hash it computed
       itself enters the prefix cache's block hashes (§5.2). So a client
       cannot place different bytes under another image's hash and poison
       other requests' cached KV.
     - `encoder` must equal the identity the card's projector was trained
       with, or 400 `encoder_mismatch`.
   - **By reference** (no `data`): usable only if the card's prefix cache
     already holds that image's positions *under a hash the burrow computed
     itself* from earlier bytes.
     - If any referenced image is not covered, the burrow answers **409
       `embeddings_needed`** at once, listing the missing hashes, before
       admission reserves anything.
     - The bot resends the same request with those embeddings inline.
     - Covered images are pinned atomically at admission (§5.3).
   - **Inline:** about 3.4 MB of base64 per image, 14 MB for four (body size:
     §4.2). The burrow decodes and hashes them as they arrive, checks shape,
     dtype and encoder identity, and frees them once that request's prompt has
     been read.
   - **Raw image** (an ordinary OpenAI `image_url` data URL, from any client,
     or the bot's fallback when it has no encoding yet), owner rule
     (2026-10-16):
     - It is encoded on any card of this burrow that can run EMBED (the 5070
       on maltose-gpuvm), never on the `llm` card. A request's images spread
       over every such card.
     - The encode is an ordinary `embed` job. The chosen card **finishes the
       request it is processing, then is held exclusively for EMBED: it starts
       nothing else until every pending EMBED on it is finished** (the bot's
       queued EMBEDs that arrive meanwhile run in that window too), and only
       then returns to its other work.
     - With no card that can run EMBED the request is rejected (400
       `no_encoder`).
     - Its token count is known before encoding (from the image size and
       `max_soft_tokens`), so admission does not wait for it.
3. Render the chat template and tokenize; image placeholders are expanded to
   each embedding's exact token count.
4. Admission (§5.3): admitted (its blocks reserved) or refused at once. A
   request waiting on a raw-image encode holds its reservation, so nothing
   admitted after it can take its space.
5. The engine runs it; output is parsed (reasoning, tool calls) and streamed.

### 4.4 Context size and routing

- **Context per card.** Each LLM card's context limit is set in its
  `[GPU-<uuid>]` section: `llm_context = 65536` (owner: 64K). It is the most
  one conversation may hold on that card. The KV pool is still everything left
  over, shared by all its conversations.
- **What each burrow reports per LLM card** in its status: the context limit,
  the free blocks, the free sequence slots, and the block layout.
  - **Built (2026-10-17):** `llm[]` in the status (and the WS welcome): gpu,
    model, state, context, slots, free_slots, waiting, kv_pages, free_pages
    (free and cache-only pages, less what admitted conversations may grow
    into and the chunks' reserve), host_pages (in RAM), encoder (the vision
    encoder identity its image_embeds must come from, §6.2; added
    2026-10-18), and the layout (64-token global pages, 16-token sliding
    pages, 5 sliding groups, window 1024). The bot parses it
    (`BurrowLlmCard`, bot d04dacc1; the encoder since its commit of
    2026-10-18 evening, for the EMBED path, not yet used).
- **The bot cannot compute the card's exact cost,** and does not try.
  - It counts tokens with gpt-4o's tiktoken (`EffectiveTiktokenModel`,
    `FoxLLMRequest.cs:694`), not Gemma's tokenizer and template, and image
    token counts depend on the card's preprocessing.
  - **The card's own admission (§5.3) is the only authority.** The bot's
    figure is only a routing estimate:
    - its tiktoken count plus a safety margin (measured from the corpus, §8A,
      as the distribution of Gemma tokens / tiktoken tokens), plus about 1,122
      tokens per image;
    - or, when a decision is close, an exact count from the burrow's
      `/api/v1/llm/tokenize`.
- **How the bot routes:**
  - It sends a conversation to a burrow whose card looks able to admit it now:
    its estimated tokens are within that card's limit, and blocks and a slot
    look free.
  - When none looks able, the request goes to the cloud chain at once.
  - A request the card refuses (503), because the estimate was off or another
    request got in first, moves on just the same.

## 5. The serving engine

### 5.1 Batching

- **Continuous batching:** every step runs the decode of all active sequences
  plus prompt-read chunks of new ones, up to a per-step token budget (Orca's
  iteration-level scheduling, Sarathi-Serve's stall-free chunked prompt
  reading).
- **The budget is a measured setting:** prompt-read speed against the decode
  stall it causes for others.
- **Built and kept (measured 2026-10-17): decode and prompt lanes.** Decode
  steps run on a high-priority stream (with its own expert stream), prompt
  chunks on a low-priority one beside them, at most one chunk in flight,
  ordered on the card where pages change hands. Sharing one step, three
  conversations decoding at 20K fell to 3.8 tok/s during an uncached 30K
  read, and smaller step budgets did not cure it (a step's fixed costs, every
  expert and the whole context's attention, stay); with the lanes they keep
  36-39 tok/s each, and a new 23K prompt beside four conversations reaches its
  first token in 6.07 s (vLLM on the same card: 43.7 s). Do not merge the
  lanes back into one step.
- **Built (2026-10-18): prompt chunks shortest read first.** Each chunk
  takes the reads with the least left to read first, so a conversation back
  with most of its prompt cached is not held behind a cold read admitted
  before it (in admission order, at 8x prod's busiest 15 minutes, six such
  waited for one 60K read, up to 16 s). A chunk that serves another ahead of
  the oldest read (by admission) without finishing it gives that read the
  first claim on the budget in the chunks after it until one serves it, the
  rest still shortest first: the oldest gets at least every other chunk it
  can be funded in (LLM_PROGRESS, Block 12 part 2).
- **The CPU never stalls the GPU** (SGLang's zero-overhead scheduler, NanoFlow,
  TensorRT-LLM's overlap scheduler).
  - The engine runs one step ahead on the CPU: scheduling, block allocation,
    attention metadata, grammar masks and detokenisation for step n+1 happen
    while the GPU runs step n.
  - The sampled tokens of step n reach step n+1 as device-side "future"
    references, never through a host sync.
  - **Except for grammar-constrained sequences** (structured output, an open
    tool call).
    - Their next mask depends on the token just sampled, which the CPU must
      see first.
    - Such a sequence's mask for step n+1 is computed when step n's token
      arrives, while the GPU starts step n+1's other sequences, and is applied
      at its sampling stage.
    - Constrained sequences therefore lose the one-step lead; unconstrained
      ones keep it.
  - This matters doubly here: production CPUs are slower than the development
    host (REQUIREMENTS 30).
  - **Built (2026-10-17), narrower than written, kept.** When every reply
    decoding simply goes on (one row each, no grammar, no thinking budget,
    no draft wanted, none at its last token), the next decode step is
    launched from the step before's tokens on the card (copied into the
    graph's input there) before the host delivers that step: the host's
    delivery, the queue and the prompt chunks run while the card decodes.
    Any other step (a grammar mask, a draft, a reply that finished its
    prompt or stopped, a growth the pool cannot fund) is the ordinary step,
    and the chain starts again after it. A reply that stops mid-chain rides
    in the step already launched, its row dropped; its pages go back at
    once (every later writer is ordered after the decode steps queued: the
    decode stream itself, a chunk after `decoded_`, a RAM restore after
    `decoded_` too). Drawn tokens are the same as without it, exactly,
    wherever the batches are alike (engine check, seeded top-k and top-p).
    Measured: one reply 211.8 → 217.0 tok/s greedy, 204.7 → 209.5 top-k (the
    gap between graphs was 0.2-0.3 ms unprofiled, not the 0.57 ms the traced
    profile showed); 32 at once 1,326-1,331 → 1,386 together, 24 1,279-1,293 →
    1,316, 4 at 30K 97-98 → 99.3 each. Grammar-constrained replies still
    take the ordinary step (their mask needs the token: not worth a second
    path at their share of the traffic); a top-k reply's draw kernels are
    on the card between steps either way (§7 item 8 is what shortens that).
- **Decode steps replay CUDA graphs** captured per batch-size bucket, padded to
  the bucket. Attention metadata is planned on the CPU and only read inside the
  graph (FlashInfer's plan/run split). Graph memory is arena-owned
  (REQUIREMENTS 9, 14).

### 5.2 KV cache

- **Block and slot sizes:**
  - **A block is 16 tokens** in both groups. One block in fp8 (as first
    planned; bf16, built, is twice these) is:
    - global: 16 × 2 heads × 512 = 16 KiB per layer, 80 KiB for the 5 layers;
    - sliding: 16 × 8 × 256 × 2 = 64 KiB per layer, 1.6 MiB for the 25 layers.
  - **Built differently, kept (a better decision, 2026-10-16):** one pool of
    equal pages for every layer, in six groups of five layers: the global
    group's pages hold 64 tokens of `n`, the five sliding groups' 16 tokens of
    K and V, both 640 KiB in bf16. Equal pages give one pool with no split
    between global and sliding memory fixed in advance (REQUIREMENTS 10);
    16-token blocks in both groups differ in size twentyfold and would need
    two pools or a two-size allocator. The cost: prefix reuse moves in steps
    of 64 tokens, so a new turn re-reads at most 63 more tokens (about
    10 ms). Do not go back to 16-token global blocks.
  - **Blocks are allocated in 2 MiB-aligned segments** (A.2), so the KV claim
    can later be resized.
  - **Sequence slots:** `llm_slots` per card in INI, default 32, above the
    roughly 27 conversations that fit at 32K. Decode CUDA graphs are captured
    for batch buckets 1, 2, 4, 8, 16, 24 and 32 (built 2026-10-17, up to the
    first bucket that holds every slot; the tensor-core GEMV serves up to 32
    tokens in one launch, so a step of 32 reads each dense weight once).
  - Admission (§5.3), not the slot count, is what normally limits
    concurrency.
- **Two groups:**
  - **Sliding** (25 layers): a sequence *uses* only the last 1024 tokens' blocks
    plus its in-flight chunk.
    - **Blocks behind the window are not freed on the spot**: they stay as
      evictable prefix cache, unpinned and reclaimable.
    - Freeing them immediately would destroy shared prefixes. A later turn of
      the same conversation, or another conversation with the same prefix,
      needs the sliding blocks at the point where its new text begins.
  - **Global** (5 layers, K = V): one tensor per block, the unit-RMS
    `n = t / rms(t)` (§2A), half of K+V. K is formed from it on load.
- **Chunked prompt reading never splits an image's token span,** because
  sliding layers attend bidirectionally inside it (§2A).
- **The cache's element: bf16, as built and as shipped.** fp8 is an option
  (`[llm] kv_dtype = fp8_e4m3 | fp8_e5m2`, built 2026-10-18, 7e385f4c ..
  ff70b6e6): each value rounded once as it is written, widened to bf16
  inside the attention kernels (sm_86 has no fp8 arithmetic), twice the
  pages in the same memory.
  - **Owner, 2026-10-17: the cache stays bf16 as built; 2026-10-18: "test
    it. If it looks good, ship it."** Tested, and it does not ship: by the
    gate (§8) fp8 is not indistinguishable from bf16. Greedy, thinking off,
    each server fresh, KL(bf16 || fp8) and the leading tokens agreeing (p50):
    e4m3 7.6e-3 / 27 on 40 bot-shaped bodies up to 32K, 3.4e-3 / 21 on the
    16 vision bodies, 1.2e-2 / 10 on 16 bodies of 52K and more; e5m2 1.6e-2
    / 15, 6.9e-3 / 33, 1.8e-2 / 14. For scale: bf16 against itself fresh is
    0 / 256 (40 of 40 identical); bf16 with a warm prefix cache against a
    fresh run 1.9e-3 / 55; foxburrow against vLLM 3.6e-3 / 43. So e4m3 moves
    the model twice as far as changing the engine does, and more the longer
    the context. (The VM's vLLM stopgap, `serve-gemma26b-mainoff.sh`, served
    with an fp8_e5m2 cache.)
  - **Mostly not faster on this card:** an fp8 tile is half the bytes, but
    the kernels are bound by the bytes in flight and the widening. With the
    tiles loaded 16 bytes at a time and fetched a tile ahead (8bc0eb53) and
    the NaN-keeping decode (ff70b6e6), e4m3 on the 5070, against bf16: the
    global decode at 4 x 64K 0.89 to 0.83 ms; a 2048-token prompt chunk at
    28K 68.4 to 61.6 ms (global) and 1.085 to 0.877 (sliding); only the
    sliding decode of 16 at 8K faster, 0.13 to 0.15.
  - **What it gives is capacity:** 20,203 pages on the VM's 3090 Ti to
    bf16's 10,102, which the measured load does not need (bf16's pool held
    11 conversations of 32K at once and 10 of up to 60K in the driver's
    runs, and admitted a burst of 16 cold ones: LLM_PROGRESS, Block 12 and
    its part 2's admission check). It stays an option for a capacity crunch,
    at its measured quality cost.
- **Prefix caching:** a hash chain over full blocks, per group. A new turn of a
  conversation reuses everything up to its first changed block.
  - **Image positions must be part of the hash.** Every image's placeholder
    tokens are the same token id, so a block holding image tokens hashes that
    image's embedding `sha256` along with the token ids. Without that, two
    different images in the same place would share cached KV.
  - This is also what lets a later turn refer to an image by hash alone
    (§4.3).
  - **The index is a radix tree over block hashes** (SGLang's RadixAttention),
    spanning both the card and the RAM tier:
    - longest-prefix match in one walk;
    - least-recently-used eviction of leaves, so a shared trunk such as the
      bot's system prompt is the last thing to go;
    - cache-aware ordering of admissions, so requests that share a cached
      prefix are admitted together.
  - **Built as hash chains, kept (2026-10-16):** a SHA-256 chain hash per
    full block per group (image digests included), looked up block by
    block: the same longest-prefix match as the radix walk, and eviction
    least-recently-used deepest first, so a shared trunk goes last, as the
    radix tree's leaf-first eviction (vLLM's prefix cache is built this
    way). What only the tree was to add is built on the hashes: spanning the
    RAM tier comes with §5.4. Cache-aware reordering of admissions is not
    applied: §5.3's queue is first fit in arrival order (owner,
    2026-10-17), which reordering would break.
- **Any shared prefix is stored once**, for any client. The endpoint is a
  general-purpose OpenAI endpoint for many tasks (owner), so nothing here is
  bot-specific.
  - Requests that begin with the same blocks share them by reference through
    the radix index above.
  - **Bot change (owner, 2026-10-16: yes):** the bot puts everything static
    first (rules, then the tool definitions) and everything per-user after it,
    including the persona. All its conversations then share that prefix in
    the cache and every cold read is shorter (§6B.2).
  - **How much of the bot's history is reused between turns is limited by how
    the bot builds it** (§6B.2a: images spliced in by date, history
    condensing, reasoning not replayed). The real hit rate is measured on the
    corpus (§8A), not assumed.
  - **Where the bot's next turn resumes (built 2026-10-18).** Its prompts end
    with system messages of its own after the history (the reminder, a
    notice), so the next turn shares a prompt only up to where the first of
    them begins. The KV manager finds that point by the prompt's trailing
    `<|turn>system` turns and keeps the sliding window ending there warm,
    instead of the windows at the prompt's end and after the reply, which
    such a turn never resumes at. That point is often a global page or more
    before the prompt's end, and the window's extra pages were cold: under
    page pressure the turn fell back to an older point (0 of 5,952 cached in
    `gemma4_kv_check`'s bot layout; 2,560 of 8,553 under the workload
    driver). Each such conversation now holds one window warm, not two; the
    windows at its prompt's end and after its reply are tepid, a third tier
    evicted after every cold page and kept on the card only (for a client
    that keeps such a system turn and goes on after the reply). A parked
    reply's window at its end is warm whatever the prompt. A prompt without
    trailing system turns (any other client) keeps both windows warm.
  - Cascade attention over shared prefixes (§7 item 12) is **deferred**
    (owner).

### 5.3 Admission: refuse at once (the bot), or wait (other apps)

**Owner, 2026-10-17:** apps using the OpenAI API get vLLM's behaviour: a
request the card cannot take now (every slot in use, or the KV cache full)
waits, and is admitted once room frees. The bot does not wait: its requests
say `"queue": false` and are refused at once as below, so it moves down its
model chain; they are never refused because others wait (owner: "prompt
assist requests will be tiny"; "a bunch of sessions that only need an 8k
context ... run them all in parallel").
- **Every request that fits runs.** The queue is first-fit in arrival order:
  one that does not fit holds back no smaller one behind it.
- **A reservation is what the reply uses, not what `max_tokens` allows:** the
  prompt and the reply's first 1,024 tokens, grown 1,024 at a time as the
  reply reaches them. When the pool cannot fund a decoding sequence's growth,
  the newest running sequence that came to wait (the bot's last) is
  **parked**: its pages go back (they stay in the prefix cache), and it
  resumes from the cached prefix with its sampling, grammar and stop state,
  reading what the cache lost as a prompt. (vLLM's recompute preemption; the
  prefix cache makes it cheap.)
- **A parked reply goes before new requests:** it waits at the front of the
  queue (oldest parked first), and while it does not fit, no request that
  came later is admitted past it (it would take the room the reply needs, as
  vLLM takes nothing new while a preempted request waits). The bot's
  `queue: false` requests still start whenever they fit.
- Each look at the queue comes after the running replies' growth is funded,
  so a request admitted is not parked in the pass that admits it (a later
  pass's growth may park it, the newest, before its prompt is read).
- A parked reply refused for want of room is read whole instead when that
  fits (no cached window pinned beside its budget; a whole re-read, as
  vLLM's recompute), so traffic that keeps the card busy cannot keep it out.
- No bound on the queue and no wait limit (as vLLM's defaults); a client that
  leaves leaves the queue. Refused at once still: what can never fit
  (context; more KV than the card's whole pool, empty and cold) and images
  by hash the cache lacks.
- A waiting request's stall timer starts at its admission; a streamed one
  sends its first chunk then (keepalive comments meanwhile), as vLLM's.
- The models list reports the card's load: `running`, `slots`, `waiting`.

The rest of this section is the first design (everything reserved at
admission, nothing preempted); its accounting is unchanged, applied to the
reservation as it grows.

**A request's cost is computed exactly by the card itself**, from its own
tokenizer and template. `tokens` = the prompt (template, tools, image tokens)
+ `max_tokens`.
- **Global group:** `ceil(tokens / 16)` blocks.
- **Sliding group:** `ceil(min(tokens, 1024) / 16) + 1` blocks of window
  residency.
- **In-flight sliding blocks are bounded once for the whole card, not per
  conversation.** A step reads at most the per-step token budget (§5.1) of new
  prompt tokens across all sequences, so the card holds one shared reserve of
  `ceil(budget / 16)` blocks for it.
  - Reserving a full prompt chunk per conversation, as vLLM's admission cap
    does, would cut capacity to about 12-17 conversations at 32K.

**Admission is one atomic step, under the KV manager's lock.** It checks:
1. a sequence slot is free;
2. every image the request refers to by hash (§4.3) is still in the prefix
   cache;
3. the request's new blocks fit beside the reservations already held.

Then, in the same step, it **pins** the prefix blocks it relies on (images
included), so no eviction can take them, and **reserves** its new blocks.
- Without this, a request could pass the cached-image check and then lose those
  blocks to eviction before it runs.
- Nothing admitted can later run out, and no sequence is ever preempted.
- Prefix-cache hits reduce the cost only by blocks actually pinned.
- **Built (2026-10-18; a fix, kept): a pinned window is not counted twice.**
  A cached prefix's window pages that were room when pinned are credited
  against the request's sliding residency (the window it fills is blocks it
  will not take until it slides past them); a credited block has one holder,
  and the credit ends with its return to room. An admission that pins a
  credited block revokes the credit (it funds the other's limit growing
  back): a shared window is counted in each holder's limit, as before. A
  300-token conversation back for its turn: 42 blocks reserved beside the
  84 it pins, not 122; 16 such fit a 2,300-block pool where 10 did
  (`gemma4_kv_check`), and the engine bench's 24 and 32 warm conversations
  (distinct prefixes), refused before, run. A revoked credit is not given
  back when the block again has one holder (capacity, not safety). (Moving a
  credit to another holder when its own let
  go first, tried first, could leave one sequence a block short with the
  others at their limits: a decode waiting on the chunk reserve.)

**Refused at once with 503** otherwise; the body says which limit was hit
(slots, blocks, context). This is the bot's cue to move down its model chain.

The rule was first prototyped in `~/vllm/conf/epd_proxy.py` on maltose-gpuvm,
which is not deployed there. That prototype counted with vLLM's tokenizer, and
the card's own count is the authority here.

### 5.4 CPU KV tier

- Evicted prefix blocks go to the **pageable `llm_kv` host pool** in the
  burrow's host memory domain, moved through the LLM card's staging ring
  (owner, §6A.3; mechanism A.3). A later turn's prefix comes back over PCIe
  instead of being read again.
- **What it costs is computed from the block layout, not estimated:** global
  blocks for every token of the prefix, sliding blocks only for its last
  window. Restore time is measured as part of validation.
- **It yields to accepted work** like every host cache. The owner offered about
  200 GB of RAM on this VM.
- **Store and load are asynchronous** and overlap computation (REQUIREMENTS 16).
- **Policies borrowed from SGLang HiCache (§11.2):**
  - write-back (a block is copied to RAM when it leaves the card, not on every
    step);
  - prefetch at admission (a conversation whose prefix is in RAM starts loading
    it while its new tokens are tokenized and admitted);
  - one prefix index spanning both tiers.
- **Built (2026-10-17), measured:** warm pages (global pages, the windows a
  later turn resumes at) are written back once their last holder lets go,
  by a thread of their own through the LLM card's own staging ring (two
  buffers), in segments of up to 64 pages, each a host-only master in a
  `[cache-N]` pool of type `llm-kv`; admission matches a prefix in either
  tier (the card's page first) and the pages in RAM are copied back onto new
  card pages before the chunk that reads them. A 15,685-token conversation
  pushed off the card by 17 others came back with 15,680 tokens cached, its
  first token in **0.18 s against 2.76 s read cold**: 565 pages (353 MiB)
  from RAM in 80 ms. Restores are copied on the engine thread (waited for)
  rather than prefetched beside admission: simple and safe, at about 80 ms
  of that thread for a 16K conversation.

### 5.5 Sampling and stopping

- **Sampling:** temperature, top-p, top-k and seed on the GPU; logit soft-cap
  30 first.
  - **Built (2026-10-17):** every sampled row of a step is drawn in one
    batched pass on the card with one wait (greedy argmax; top-k; top-p over
    the whole vocabulary, sorted, with the row's own uniform; the
    log-probabilities of the rows that want them), the top-p pick among a
    top-k row's at most 64 candidates on the host. A row at a time, each
    waited on the card in turn, left it idle 0.8 ms between decode steps at
    four conversations.
  - **Since, kept (2026-10-17):** nothing waits (§5.1's overlap); a top-k
    row's top-k and its top-p pick are two kernels of our own (§7 item 8),
    the pick made as the host makes a draft row's. Not FlashInfer's
    sorting-free rejection sampling, by decision: a seeded reply draws one
    uniform a token, the same on the card and on the host (a draft's rows
    are picked on the host, a row at a time, so a draft rejected takes no
    uniform), and rejection sampling takes a varying number; the top-k
    select costs about 47 µs a step at one row, 140 at 32, against
    torch::topk's 80 and 480 with its scaling (the pick's chain after it
    not counted).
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
    - **xgrammar has no Gemma 4 tool-call format.** Its built-in structural
      tags dropped Gemma 4's format, whose strings are wrapped in `<|"|>`
      (`builtin_structural_tag.py:2302`).
    - So **we write our own converter: a tool's JSON schema → a grammar in
      Gemma's value syntax** (§2B):
      - bare keys (any order the schema allows; the template's sorting applies
        only when rendering past calls), `<|"|>`-wrapped strings, numbers,
        `true`/`false`/`null`, nested objects and arrays, enums, required keys;
      - compiled with xgrammar's general grammar engine;
      - switched on when the model emits `<|tool_call>call:NAME{` (TagDispatch,
        or the same switch done by the engine).
    - **It is prototyped against the bot's real tool schemas before "strong"
      tool calls are relied on.** Until then, tool calls are parsed but not
      constrained.
    - **Jump-forward decoding** (SGLang's compressed state machine, supported
      by xgrammar): wherever the grammar allows exactly one continuation, such
      as a JSON key, punctuation or a tool name already chosen, those tokens
      are appended without a model step.
    - **Built (2026-10-17):** the forced string's tokens (a tool-call
      grammar's special tokens mapped back from their text) are the reply's
      at once, up to 8, read as extra rows of the next decode step (sampled
      after the last). Both ends must be the tokenizer's own cut: the start
      with the token just drawn, and the string's last ordinary token is
      left to the model's draw, measured necessary: forcing a key's lone
      closing quote, where the model writes `":` as one token, sent the
      answer astray. Not where log-probabilities are asked for.
- **Reasoning.** The thinking channel is returned as `reasoning_content` (vLLM
  shape). An explicit `reasoning.max_tokens` is a hard budget; an effort
  alone is a hint and sets none (§ the reasoning switch above, 2026-10-29).

### 5.7 Speculative decoding

Measured 2026-10-16: Google's stock draft model for this checkpoint raised one
stream from 146 to 168 tok/s, but cut 4 streams from 113 to 64 tok/s each.
- Its mean acceptance was only 2.26 against our heretic model.
- Verification also touches more experts per step on an MoE.

So speculation here must be **cheap, well-matched and adaptive**:
- **Model-free first:** suffix-tree speculation over the prompt and earlier
  outputs (SuffixDecoding; prompt-lookup as its simplest form).
  - It costs no model and no VRAM.
  - It speculates long only where the match is strong: repeated tool-call JSON,
    re-quoted user text, the model echoing its own phrasing.
  - Published: up to 5.3× on agentic, repetitive workloads.
- **A trained EAGLE-3 head, later:** trained on *our* heretic model's hidden
  states over our own conversation logs (SpecForge / Speculators), so its
  acceptance is not capped by the stock-model mismatch.
- **Adaptive per step:** speculation is used only while the batch is small
  enough that the extra verification work is cheaper than the steps it saves.
  The crossover is measured per batch size, not assumed.
- Every speculated token is still verified by the full model, so the output is
  exactly what the model would have produced.
- **Built, model-free (2026-10-17):** prompt lookup: the most recent earlier
  occurrence of the longest suffix (3-16 tokens, the last 8,192 searched),
  what followed it as long as the match, at most 8, read with the next token
  as extra rows of the same captured decode step (each a query at its own
  position), every row drawn with the reply's own next uniform and kept
  while the draw is the draft's token: the tokens a token at a time would
  give. Adaptive, measured: decode steps are timed (by bucket, without
  drafts; and what a draft row adds), and a draft token is read only while
  (the reply's kept share)^i x (a token's cost at this batch) pays for its
  row. Measured: copying a passage, the same 256 tokens 2.37x faster (220
  of 220 draft tokens kept); a draft row costs about half a one-row step at
  short context (its own experts), so drafting by the batch alone cost 10%
  at 4 x 30K; padding rows of a captured step skip their experts (a win for
  every batch between buckets too). `[llm] speculate`.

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
  - It goes in `QueueType` (`FoxQueue.cs:45-59`).
  - **EMBED is pull-dispatched like BGREMOVE, not like tagging (owner,
    2026-10-16):**
    - a `queue` row per encode;
    - a `claim` with the bot's job id and `attempt_epoch`;
    - the binary image payload (`needsBinary`, as BGREMOVE does in the claim
      builder, `bot:FoxBurrowWorker.cs:~5880-6018`);
    - retries and reassignment like any queued job, timed in `queue_stages`.
  - The result comes back on the claim path's `result_ready` text + binary
    pair, with the embedding's metadata in the new `JobResult` meta (A.1).
  - **Priority:** the bot orders EMBED rows ahead of other work in its
    dispatch, and sends each with a near-zero `urgency_budget_ms`, so the
    burrow sorts it first (§6A.1). The goal is a wait under 3 s.
  - **In practice carbohydrate becomes the EMBED worker** and handles about 99%
    of them, keeping the tower resident there.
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
  - **Waiting (owner, 2026-10-16).**
    - EMBED never interrupts the scheduler's natural order: it never preempts
      a running stage.
    - It never waits long either. The burrow accepts it into an
      **overprovision slot** when no lane is idle: the existing per-lane
      `ovp_resident` / `ovp_cold` budget that the accept gate adds on top of
      idle lanes (`http_server.cpp:423-468`; `[defaults]
      overprovision_resident/cold`).
    - It is then **the next stage that card runs**, at the next stage
      boundary, ahead of other queued work, including like-kind work for the
      SDXL model already resident there.
    - Its switch is priced like any model switch: tower upload plus eviction,
      bytes × heat.
    - **Target: an EMBED waits under 3 s.**
  - **How the existing machinery gives that:**
    - the bot sends a near-zero `urgency_budget_ms`, so the stage is in the
      forcing phase from its first pass and sorts first (stable sort by
      `urgency.force`, then bonus + wait, `scheduler_driver.cpp` tick);
    - the lane gate still keeps it from preempting.
    - `ovp_cold` defaults to 0, so a card where the tower is not resident takes
      it only on an idle lane. The bot therefore prefers burrows with the tower
      warm (carbohydrate).
  - Raw images at the LLM endpoint go further (§4.3, owner 2026-10-16): the
    card finishes its current request, then runs only EMBED until none is
    pending.
  - **Video:** EMBED is exactly the same kind of job as SDXL, bgremove and
    upscale (owner). It gets no rule of its own: like bgremove and upscale it
    is not an image family (`family_is_image`, `model_family.hpp:65-69`), so
    it may share a card with video when a lane and its memory are free, unless
    that card's `max_parallel` says otherwise.
- **Output.** Copied off the card through the pinned staging ring's
  device-to-host path (`PinnedStagingRing::copy_d2h`, `pinned_staging.cpp:487`)
  and returned as one binary WebSocket frame.

### 6A.2 The LLM card: a seat, shaped to share later

**Now: an LLM seat, modelled on the tagger's seat** (`gpu.hpp:246-280`).
- At startup a card that pins an LLM (`pinned = <LLM model>`, §4.1) takes
  standing execution claims in the allocator's own ledger
  (`VmmSpace::claim_execution`, `vmm_space.hpp:312`).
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
  - It costs nothing on recovery either. A GPU recovery restarts the whole
    process through systemd (`GpuRecovery`, `main.cpp:131-153`, `_Exit(75)`),
    which loses every host pool anyway, so a reload is from disk in either
    case. It saves about 15.5 GB of host RAM.
  - The load path is in Appendix A.3.
  - **Owner, 2026-10-17: reading into RAM during load is acceptable; the
    load uses the existing `SafetensorsFile::open` and stays as built.** Each
    shard is read whole into RAM while it loads and released once its
    tensors are on the card. Verified 2026-10-17 on the running daemon: no
    copy of the weights stays in RAM after the load (the only memory under
    the weight buffers' NUMA placement is the vision tower's master). The
    staging-ring loader of A.3 item 1 is not to be built.
- **The vision tower's host master stays in a `[cache-N]` pool**, because any
  permitted card may need to load it.
  - **Built (owner, 2026-10-17: it must be cached alongside any other model
    in a standard cache pool):** `EmbedderCache::prepare` makes it a master
    in `ModelCache::system().pool_for(...)` (the `embed` type, in whichever
    `[cache-N]` claims it), and its copy on a card is an ordinary resident
    component that can be unloaded like any other.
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

## 6B. Bot-side specification (`makefoxsrv`)

Read from the bot at `939837b9`. The bot uses the endpoint like any OpenAI
provider. The parts below are what is new.

### 6B.1 Provider and routing

- **Database.** `llm_providers.kind = 'BURROW'` (§6.5) marks the local engine.
  - Its `access_token` is the shared `[llm] api_key`.
  - Its `api_url` is unused.
  - Its model is one ordinary `llm_models` row in `chatbot_llm_models`, sorted
    into the failover chain like the cloud models
    (`ChatBot.ModelChain.FailoverAsync`, `FoxLLMRequest.cs:328`).
- **Per request:** a `BURROW` provider picks a burrow from the `llm[]` status
  arrays (§4.4), using **an estimate, never an exact count**:
  - the bot's tiktoken count with the measured safety margin, plus about 1,122
    tokens per image (or the burrow's `/tokenize` when the decision is close);
  - that estimate is within the card's `llm_context`, and blocks and a slot
    look free;
  - ties go to the card already holding this conversation's prefix: the bot
    remembers which burrow served each user last.
  - When no card looks able, it throws the same `LLMException` a 503 does, and
    the chain moves on at once. The card's admission remains the authority.
- **Connections:**
  - one pooled `HttpClient` per burrow;
  - **an in-flight counter per burrow**: at `llm_slots` the burrow counts as
    full, so the client's connection limit never queues a request (§4.2);
  - `MaxConnectionsPerServer` a little above `llm_slots`, as a backstop only.
  - Today it is one unlimited client per provider (`Providers.cs:589-607`).
- **Timeouts stay as they are:** 60 s to the first chunk, 180 s idle, 5 min cap
  (`Providers.cs:160-168`).
- **Built (bot d04dacc1..4dcc81ec, 2026-10-18; test DB has `kind`):**
  `Provider.Kind` (read as text: a database without the column, as prod's
  until its schema change, leaves every provider `OPENAI`);
  `FoxBurrowWorker.LlmCards` from every welcome and status_update;
  `BurrowRouter` (`LLM/BurrowLlm.cs`): the cards serving the model and
  ready, judged on the estimate (tiktoken × 1.25 until the corpus measures
  the ratio, + 1,122 an image), max_tokens within the context, a free slot
  (the card's, and the bot's own in flight per card, taken by
  compare-and-swap), the prompt and the reply's first 1,024 tokens within
  its free pages; past 85% of a limit the burrow's `/tokenize` counts it,
  once a request; the card that served the user last first, then the most
  free pages; none able, a 503 `LLMException`. One pooled client per burrow
  (64 connections, a backstop). A card's refusal (503 blocks, slots,
  context, capacity) does not mark the provider errored. A response is
  logged with the burrow and card ("LLM burrow:"): admitted, with the
  prompt's and the cached tokens, the estimate and the completion; or an
  error status, with the estimate and the error body. A timeout, a
  transport failure, an error inside a 200 (whole or mid-stream), a stream
  that ends unfinished or a whole body that does not parse names the burrow
  and card in its error (and its timing line); a streamed chunk that does
  not parse is skipped, as for any provider.

### 6B.2 Static-first prompt (owner, 2026-10-16: yes)

**Today** `BuildMessagesAsync` (`FoxLLMRequest.cs:690-767`) sends, in order:
1. a system message from `BuildSystemPromptAsync` (`:956-1077`): core
   definition, **the user's selected persona**, then the static behaviour,
   tool, image, tagging, anatomy and ethics text;
2. user details;
3. language;
4. the history;
5. the trial notice (free users only);
6. the reminders.

Gemma's template puts the tool declarations right after the first system
message's text (§2B). So the persona, which differs by user setting, ends the
shared prefix before the static text and before every tool declaration.

**New order:**
1. **First system message: only the text that never varies.** The core
   definition, behaviour, tools guidance, image generation, tag weighting,
   model selection, tagging rules, anatomy, ethics. Then the tool declarations
   follow in the template.
   - **`BuildToolSchema()` must emit tools in a fixed order** (sorted by name).
     Today it iterates `_registry` (`FoxLLMFunctionHandler.cs:82-`), whose
     order is not guaranteed.
2. A second system message: `Personality:` + the persona.
3. User details, then language, then the history, the trial notice and the
   reminders, as today.

Effect: every conversation, whatever its persona, shares one cached prefix
through the end of the tool declarations. A cold read starts after it.
The wording does not change, but for one pointer line (below); only its
position moves, so behaviour on every provider is otherwise unchanged.

**Built (bot 0b237995):** `BuildSystemPrompt()` is the text that never
varies, `BuildPersonaPromptAsync()` the second system message
(`Personality:` + the persona), then user details, language, history, trial
notice and reminders as before, and after them, as before, the request's
extra messages (a tool call's follow-up) and a rejected reply's corrections;
`BuildToolSchema()` emits the tools sorted by name (ordinal). One line of
wording was added, so the static text can refer to what moved: "Your
personality is given in the system message that follows these
instructions." (The persona's own message is `Personality:\n` + the
persona, trimmed: the blank line before it and the newline after it, from
its old place inside the one prompt, are gone.)

### 6B.2a What else breaks reuse between turns (measured; the bot change proposed, not built)

A conversation's next turn reuses its cached prefix only up to the first
change. The bot's history changes more than §5.2 first assumed:

1. **Images are spliced into the history by date.**
   - `FetchConversationAsync` takes the user's 4 most recent images
     (`LIMIT 4`) and sorts them in among the messages by `date_added`
     (`FoxLLMConversation.cs:200-261`).
   - When a fifth image arrives, the oldest one disappears from the middle of
     the history, and everything after it changes. A cold read of almost the
     whole conversation follows.
2. **History condensing rewrites it.** When a history exceeds the model's
   context, `FetchConversationAsync` condenses and retries (`:304-323`), so the
   condensed text replaces older turns.
3. **Past thinking is not replayed** except for turns that made tool calls
   (§2B). A turn's own thinking is not part of the next turn's prefix, which is
   expected, not a bug.

**Bot change (with the static-first prompt): give images a stable place.**
- Replacing an image in place would still change the history at that point,
  and everything after it. So the long history must not contain the image
  tokens at all.
- **In the history,** each image is a short fixed text marker at the turn
  where it was sent (for example `[image #12 from the user]`). It never
  changes, so the history prefix stays identical turn after turn.
- **After the history,** just before the per-turn reminders, one image block:
  the most recent 4 images, each introduced by its marker (`image #12:`).
- **Cost per turn:**
  - with no new image, nothing is re-read;
  - with a new image, only that block (at most about 4.5K tokens) and what
    follows it.
  - Today the bot pays a cold read of almost the whole conversation in both
    cases.

**The real hit rate is measured** on the corpus (§8A) by replaying consecutive
turns of the same conversations, before and after this change, rather than
assumed.

### 6B.3 EMBED dispatch, encoding cache, sending images

- **`QueueType.EMBED`** rows are made by the request path, one per image not
  in the RAM cache (§6.4).
  - `FoxQueue` is the only access path.
  - They are dispatched first, with a near-zero `urgency_budget_ms`, only to
    burrows advertising an idle lane or overprovision room for `embed`
    (§6A.1, A.4).
  - The claim builder adds an EMBED case: `needsBinary`, the image bytes, and
    `max_soft_tokens = 1120`.
- **The RAM cache** (§6.4):
  - keyed by (`images.sha1hash`, encoder identity) → bf16 `[tokens, 1152]` +
    sha256;
  - `LLMEmbedCacheMB` (8192, least recently used out first) and
    `LLMEmbedCacheHours` (12 from last use) in `FoxSettings`;
  - a second map of encodes in progress, so concurrent requests join one job;
  - a third map of (burrow, sha256) already sent, cleared for a burrow when it
    reconnects.
- **Assembling a request** for a `BURROW` provider:
  - images as `image_embeds`, by reference when that burrow has them and inline
    (base64) on first send;
  - a 409 `embeddings_needed` is answered by resending inline at once;
  - if an image is still encoding when the request is ready, the request waits
    for that EMBED result, which is the < 3 s target.
  - **Cloud providers** keep receiving the JPEG exactly as today
    (`GetImageAsJpeg(60, 1280)`).
- **Cloud fallback inside one conversation:** if the chain moves to a cloud
  model, that request carries JPEGs. The encodings stay cached for the next
  local turn.
- **Built (bot 7c12b29d, 2026-10-18):** `QueueType.EMBED`, burrow-only, kind
  and capability `embed` (the welcome's `job_kinds.embed`); the claim sends
  the JPEG the cloud models get, `max_soft_tokens` 1120, tier premium and a
  1 ms forcing deadline; the bot dispatches it in a band of its own above
  all others, FIFO, never held by its user's limits nor counted in them.
  The result's `meta` reaches the binary handler on both transports; the
  encoding (its shape, dtype, byte count and encoder checked) goes to
  `FoxLLMEmbeddings` (`LLM/FoxLLMEmbeddings.cs`), the row finished with
  nothing saved or sent. The cache is as §6.4; encodes in progress are keyed
  by `sha1hash` alone (the encoder is the encoding burrow's, which its
  result names), and one older than two minutes is not waited on. A
  request waits at most 15 s for its encodings, then sends those it lacks
  as JPEGs (the raw-image path of §4.3); a cancelled or failed row tells its
  waiter at once. The sent map is per card (burrow, GPU), cleared when the
  burrow's daemon is a new one. Chat images carry their stored image as a
  Newtonsoft annotation on their `image_url` part (never serialized), so
  only the BURROW provider's send sees it: encodings are made for the
  encoder the cards serving the model accept before a card is picked (no
  slot held meanwhile), then sent by reference where the chosen card has
  read them; a 409 is answered once, at once, inline.

### 6B.4 Settings and telemetry

- New `FoxSettings`: `LLMEmbedCacheMB`, `LLMEmbedCacheHours`.
- Per request, the existing LLM timing log line gains the burrow, the admission
  outcome (admitted, or refused: blocks, slots or context), the prefix-cache
  hit tokens (from `usage.prompt_tokens_details.cached_tokens`), and the EMBED
  wait.
- **Built:** the timing line names the burrow and card; the "LLM burrow:"
  line says admitted (prompt, cached and estimated tokens, completion) or
  the error status and body, and how the images went (inline, by
  reference, as JPEG) with the wait for their encodings; an EMBED result
  logs its tokens, encoder and the cache's size.

## 7. Kernels: hand-written CUDA for sm_86 (RTX 3090 Ti)

**Every hot-path kernel is hand-written CUDA for this card and this model**:
mma.sync tensor-core MMA, cp.async multi-stage pipelines, ldmatrix and swizzled
shared memory, register-resident accumulators. That is the point of owning the
engine.
- Libraries do not cover Gemma 4 on Ampere. FlashAttention-2 stops at 256-wide
  heads; FlashInfer supports 64/128/256; vLLM's Triton path needed our tile-16
  patch; a hd512 prompt read runs at a fifth of roofline even on Hopper
  (§11 sources).
- Libraries are not the bar either: each kernel targets its roofline on this
  card, measured.

**The card's real ceilings decide the designs.** GeForce Ampere tensor-core
rates differ from the datacenter parts:

| Path on the 3090 Ti | Dense peak |
|---|---|
| FP16 MMA with FP32 accumulate | about 80 TFLOPS (half rate on GeForce) |
| FP16 MMA with FP16 accumulate | about 160 TFLOPS |
| INT8 MMA | about 320 TOPS |
| Memory bandwidth | about 1 TB/s |

So:
- **Decode** (1-16 sequences) is memory-bound: bytes per step decide it.
- **Prompt reading** is compute-bound: the INT8 path has 4× the FP32-accumulate
  peak.

**Bytes per decode step under vLLM today** (single stream):
- 8 of 128 experts: about 0.8 GB at int4 with scales;
- dense attention and MLP: about 0.9 GB;
- the 12 heretic bf16 `o_proj` matrices: about 0.32 GB;
- **the LM head: the tied 262,144 × 2,816 embedding read in bf16, 1.48 GB**,
  over 40% of the weight traffic;
- the conversation's own KV: about 0.27 GB at 32K.

That is about 3.7 GB per token at 32K. At our measured 146 tok/s it is about
half the card's bandwidth. With the LM head at int4 (§2C, lossless within bf16
rounding), it becomes about 2.67 GB per token at 32K: a ceiling of about
335 tok/s, or about 375 tok/s at short context.

**The kernels**, each measured against §3 before and after, on the real
endpoint (REQUIREMENTS 29), with its roofline stated:

1. **Global-layer attention, hd512.**
   - **Prompt read:** FlashAttention-2-style online softmax. The 512-wide head
     dimension is split across warp groups so the Q/K/V tiles fit in 99 KB of
     shared memory at full width, reading the paged cache's blocks directly
     (bf16, built; fp8, an option widened as it is read, §5.2; INT8, item 7).
   - **K = V is exploited.** The global layers have one projection `t` for
     both (§2A), and the cache holds only `n = t / rms(t)`. One tile load of
     `n` serves both products:
     - PV uses `n` directly;
     - QK uses `RoPE(n ⊙ w_k)`, formed in registers. Only 128 of the 512
       dimensions rotate.

     That halves the KV traffic, shared memory and cache size against vLLM,
     which caches K and V separately. Because `n` has unit RMS, it also
     quantises well to fp8/INT8 with a fixed scale.
   - **Decode:** split-KV flash-decoding, with all 8 query heads of a KV head
     processed on one KV load (16 q / 2 kv heads), as TensorRT-LLM's XQA does.
   - Replaces vLLM's tile-16 fallback, the likely cause of prompt-read speed
     falling from 5.2K to 4.0K tok/s as prompts grow.
   - **Built (2026-10-16/17).** Prompt read: tensor-core online softmax
     with `n` loaded once for QK and PV, global keys formed once a step per
     sequence (a 2,048-token chunk at 28,672: 72.0 → 52.2 ms a global
     layer). Decode: split-KV, 8 query heads on one KV load; at 4 × 30K the
     global layers read at about 730 GB/s. Measured and dropped, not to be
     retried as they were: two cp.async stages in the global prompt kernel
     (they fit only at 16 keys: 52.0 → 52.7 ms) and QKᵀ in four independent
     MMA chains (52.0 → 53.6 ms). Open: the global prompt kernel runs at
     about 38 of 80 TFLOPS.
2. **Sliding-layer attention, hd256, window 1024:** the same two kernels
   specialised for the window, with a bounded KV range. Blocks behind the
   window stay as evictable prefix cache (§5.2).
   - **Built (2026-10-16/17)**, the prompt kernel with two cp.async stages
     (a win, kept: 0.848 → 0.787 ms a 2,048-token chunk at 28,672); decode
     at about 770 GB/s at 4 × 30K.
3. **INT8 attention for prompt reads** (SageAttention-style):
   - QKᵀ in INT8 MMA, with per-block K smoothing;
   - PV in FP16 with FP16 accumulation;
   - 2-3× FlashAttention-2 on consumer cards in the published results.

   **Quality gate:** used only if §8's logit and eval parity holds. Foxburrow
   already vendors SageAttention's primitives (`src/sage/`).
4. **Dense W4A16 GEMM** (QKV fused into one GEMM, O, dense MLP). For the
   current model's 12 bf16 heretic `o_proj` matrices (§2), a bf16 GEMM through
   cuBLASLt, or our own kernel if profiling shows the launch or shape matters.
   They disappear with the later model (§2D).
   - Marlin-style: int4 dequantised in registers, cp.async multi-stage
     pipeline, FP32 accumulate. Near the 4× ideal over FP16 up to batch 16-32.
   - Weights repacked at load into the kernel's interleaved layout.
   - `src/nvfp4_w4a16.cu` and `src/sage/{mma,cp_async,permuted_smem}.cuh` are
     the in-tree starting points.
   - **Built for decode (2026-10-16/17):** a tensor-core int4 GEMV for 2-32
     tokens (mma.sync m16n8k16, weights by 128-byte rows through cp.async,
     ldmatrix, a token's sums the same at any batch width), q/k/v and
     gate/up each one launch over their stacked rows, the scalar kernel for
     one token. The bf16 `o_proj` through our own GEMV for one to four
     tokens (2026-10-18: 35.8 → 29.5 µs for one token, cuBLAS's GEMM read
     it at 570 GB/s), through cuBLAS past that. Prompt chunks past 64
     tokens dequantise then multiply in cuBLAS: the Marlin-style prompt GEMM
     is still to do.
5. **Prompt-read GEMMs in W4A8** (QServe-style):
   - per-token INT8 activations, int4 weights widened to int8, INT8 MMA at 4×
     the FP32-accumulate peak; QServe reports +61-70% prompt-read throughput
     on Ampere.
   - **Quality gate as item 3.** Decode stays W4A16, where bytes, not math,
     decide.
6. **MoE, two layouts** (one fused kernel does not suit both regimes):
   - **Decode, weight-major persistent kernel** (as MonoMoE): the step's tokens
     sit on the MMA N dimension and CTAs are partitioned over expert weight
     tiles. One launch fuses router top-8, gate/up, GeGLU, down and the weighted
     reduction.
   - **Prompt read:** token permutation into expert groups, a grouped GEMM, and
     a persistent down projection with the un-permute fused.
   - **Built (2026-10-16/17):** prompt read as a grouped tensor-core GEMM
     routed on the card, GeGLU in the gate/up epilogue, the routing weight in
     down's, its grid ordered column tiles first so a row tile's inputs come
     from L2 (a win, kept: a 30K prompt 6.78 → 5.92 s). Decode as two
     launches (gate/up with GeGLU; down with the slots' weighted sum), each
     at 75-85% of DRAM at 4 × 30K. The one-launch persistent decode kernel
     is still to do.
   - **Weight-major on the tensor cores for 2-64 tokens, built (2026-10-18;
     a win, kept):** the pairs listed by expert on the card; a block a
     (routed expert, 16 intermediate indices or 64 down rows), a warp a tile
     of 16 rows; mma.sync m16n8k16 with the step's pairs on N (8 a pass),
     the int4 weights unpacked to bf16 in registers, fp32 sums; GeGLU in
     gate/up's epilogue, the slots' weighted sum in down's last blocks
     (three launches). A pair's result depends on its row, its input and K
     only, never on the batch. A layer at random routing, alone: 8 tokens
     244 → 226 µs, 32 1,001 → 474 (788 GB/s of the distinct experts' bytes,
     of the card's 840), 64 1,995 → 564. In the engine: 8 conversations at
     1K 620 → 730 tok/s together (760 at 2K; vLLM 745), 4 at 1K 488 → 511,
     4 at 30K 99 → 108 each. One token stays on
     the pair kernels: alone the tensor cores are faster (42.5 against 46.2
     µs), but beside the dense MLP on the other stream the step was slower
     (1 stream 223 against 215 tok/s). It replaced the CUDA-core
     weight-major kernels of 16-64 tokens (bit for bit the pair kernels', as
     busy computing as reading: 32 tokens 717 µs).
   - **The experts' stacks in a tile layout (2026-10-18; a win, kept):**
     each 16-row block's columns in 256-wide units, a unit's 16 rows one
     after another (gemma4_gemv.hpp, to_expert_layout; the loader writes
     it). A tensor-core stage is then one contiguous 2 KB read: rows whole,
     DRAM delivered 1.25x the bytes asked for, 1.125x (a plain read's own) in
     the layout (the gate/up of 32 tokens 306 → 275 µs). The prompt read's
     grouped GEMM gained more: 64 tokens 3,008 → 1,304 µs. The pair kernels
     lost a little alone (1 token 43.4 → 46.2 µs) and nothing in the
     engine's step (223.6 → 223.3 tok/s).
   - Still to do: the one-launch persistent kernel (the routing lists in
     the router's last block, then gate/up and down without the launches
     between; the routing kernel is 2.7 µs of a 1-token step's 43), which
     may also take one token.
7. **KV quantisation and the cache write:** RoPE (partial, proportional),
   quantisation and the paged write fused into one kernel.
   - **INT8 KV with per-token, per-head scales**, the same size as fp8 and
     more precise (and it feeds item 3's INT8 MMA directly), gated as fp8
     was: against the bf16 cache (§8), shipping only if indistinguishable.
     fp8 was not (§5.2).
   - **Built for bf16 (2026-10-16):** a decode layer's prologue, q's norm and
     RoPE and the step's keys and values (sliding: K normed and rotated, V
     normed; global: `n`) into their pages, in one launch, bit for bit the op
     chain. With an fp8 pool (2026-10-18) the write rounds as it stores.
     INT8 KV is not built: the measured load does not need the room (§5.2),
     and it waits on that need.
8. **LM head:**
   - **int4, lossless, from QAT** (§2C): the embedding table is 100% on the
     learned grid. 1.48 GB → 0.42 GB per step, about 30% of decode traffic,
     with **no quality gate needed.**
   - The same int4 table serves the embedding lookup, which dequantises only
     the rows it reads.
   - A skinny-M int4 GEMV/GEMM over the 262,144-row vocabulary.
   - Fused with soft-cap, temperature and **sorting-free top-k/top-p
     rejection sampling** (FlashInfer's method), so the logits never round-trip
     memory.
   - **Built (2026-10-16):** the int4 head, lossless (100.000% of 23,068,672
     groups on the QAT grid), through the tensor-core GEMV (about 576 µs a
     step); the embedding lookup dequantises only its rows.
   - **Sampling built (2026-10-17), as two kernels, not fused into the
     head, kept:** a top-k row's scaled logits to its k largest (a radix
     select per 8,192-token slice, then the slices merged, equal values to
     the lower token) and the top-p pick in double, as emit() makes it, in
     two launches where torch::topk and the pick's chain took about
     seventeen: 47 µs a step at one row (torch::topk with its scaling 80,
     the pick's chain not counted), 140 at 32 (480); one top-k reply 209.5 →
     215.1 tok/s, level with greedy.
     Checked against the host's draw (gemma4_sample_check: equal values,
     signed zeros, masked rows, k 1-256, a vocabulary with a short last
     slice, a small kmax). Not fused with the head: the head's GEMV writes
     each row's logits once (1 MB a row) and the select reads them back from
     L2; a fused epilogue would save that read, a few µs, at the cost of the
     GEMV's simplicity. Not sorting-free rejection sampling: §5.5 says why.
9. **Small-op fusions:**
   - RMSNorm (weight applied directly, §2A) with the residual add, the
     `layer_scalar` multiply, and the next GEMM's input where the layout
     allows;
   - the router (weightless norm, scale, projection, fp32 softmax, top-8,
     renormalise, per-expert scale) as one kernel feeding item 6;
   - embedding × sqrt(hidden) fused into the lookup;
   - the vision projector (1152 → 2816, §6.1) fused with its RMSNorm.
   - **Built (2026-10-16/17):** the norms and residual adds between a
     layer's matrix work in two launches a layer (the attention tail, which
     also makes the router's input; the feed-forward tail, which also makes
     the next layer's input norm), bit for bit the op chain; the router in
     two launches, its projection's loads all in flight (2026-10-18: 9.9 µs
     a layer for 720 KB before, one DRAM round trip after another).
10. **Launch overhead:**
    - the decode step is CUDA-graph replayed per batch-size bucket (built:
      37 → 107 tok/s on the first kernels; buckets 1-32 since 2026-10-17);
    - **per-layer persistent fused kernels next, then a whole-step megakernel**
      (as MPK and Hazy Research's megakernels) once the parts are proven.
      Kernel-per-operator dispatch is about 15% of decode time in published
      measurements, and this model launches roughly 30 layers × 10 kernels per
      step.
11. **Hybrid-batch attention** (POD-Attention): prompt-read chunks and decode
    tokens of different requests in one attention launch, co-scheduled on the
    same SMs (up to 59% faster attention in hybrid batches).
12. **Shared-prefix (cascade) attention** (FlashInfer cascade / Hydragen):
    **deferred (owner, 2026-10-16)**. The endpoint is general-purpose first.
    Prefix *storage* is still shared through the radix cache (§5.2); only the
    specialised attention kernel waits.

**Order:** profiling decides it, using a per-kernel Nsight timeline of a cold
27K prompt read and of an 8- and 16-stream decode. Expected first: 1 and 6
(prompt read and decode), 8 (the LM head), 4, then the quality-gated 3/5/7.

**Every kernel also provides:**
- a Meta-tensor path for plan replay (A.6);
- an exact resource-plan type;
- a `*_supported(device)` gate;
- a correctness check against a reference implementation on real activations
  before it is used.

## 8. Validation

- **Tokenizer:** token-for-token against the reference tokenizer on the
  10,000-request corpus (§8A), including tool and image turns.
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
- **Quality gates** for every precision-lowering option:
  - **fp8 KV against the bf16 cache: run 2026-10-18, failed** (§5.2: e4m3
    KL 7.6e-3 at up to 32K, 1.2e-2 past 52K, against 1.9e-3 for bf16's own
    cache-state noise); the cache is bf16;
  - INT8 attention, W4A8 prompt reading and INT8 KV (§7 items 3, 5, 7).

  The int4 LM head needs no gate: it is lossless from QAT within bf16 rounding
  (§2C). Each option is compared against this engine's full-precision
  reference path (bf16 KV, bf16 attention, W4A16) on:
  - KL divergence of next-token distributions over the 10,000-request corpus
    (§8A);
  - greedy-decode agreement;
  - tool-call and structured-output validity;
  - the owner's furry vision test images.

  "Quality first" (owner): an option ships only if it is indistinguishable on
  these, otherwise it stays off.
- **Rooflines:** each kernel reports achieved bandwidth or FLOPS against §7's
  card ceilings, so "fast" means a percentage of the hardware, not a
  comparison with vLLM alone.

## 8A. Test corpus and workload driver

**The corpus (read-only, built once and refreshed when the bot changes).**
- **Source:** prod's `llm_conversations` (`user_id`, `role`, `content`,
  `tool_calls`, `reasoning_details`, `created_at`, indexed by
  `(user_id, created_at)`) plus the images the conversations attached.
  - Reads only, through the indexed columns (prod DB rules).
- **Sampling:** 10,000 request moments (user, time) drawn across the last 30
  days in proportion to real traffic.
- **Each one is rebuilt by a read-only "as of time T" builder.** It mirrors
  `FetchConversationAsync` + `BuildMessagesAsync` and writes the exact OpenAI
  request JSON instead of sending it.
  - It **never condenses.** The normal path condenses an over-long history and
    *writes* the result to `llm_conversations` (`FoxLLMConversation.cs:304-323`),
    which on prod would be a production write.
  - It reads only rows with `created_at ≤ T` (and images with
    `date_added ≤ T`), so it sees the conversation as it was at that moment.
  - Where the real path would have condensed, the builder records "would
    condense" and keeps the request as the trim leaves it; those requests are
    reported as their own stratum.
  - It shares the prompt-building code with the bot (static-first order,
    §6B.2; image placement, §6B.2a; tools; trimming), so the corpus matches
    what the bot sends.
  - Up to 4 images are saved as files beside the JSON.
- **Stored on the development host,** never published; it is real user data.
- **Strata kept for reporting:** with/without images, with/without tool calls,
  history length buckets (p50 1.8K … p99 49K tokens, measured), thinking
  on/off.

**The driver** (a client of the real endpoint, REQUIREMENTS 29):
- **Replays the corpus** at measured production arrival patterns (Poisson
  arrivals at the observed 5-9 calls/min, plus bursts scaled up to saturate 16
  slots) through the bot's real `BURROW` provider path, or directly with the
  same JSON.
- **Measures:**
  - time to first token, tok/s per stream and in total, prompt-read tok/s;
  - prefix-cache hit tokens, RAM-tier restores;
  - refusals by reason (they must occur exactly at capacity, §8);
  - EMBED wait.
- **Quality gates** (§8): each request runs once on the reference path
  (bf16 KV cache, bf16 attention, W4A16, the int4 LM head) with `logprobs` /
  `top_logprobs = 20`,
  then on the candidate path. The driver reports:
  - mean and p99 KL divergence of next-token distributions;
  - greedy agreement over the first 256 tokens;
  - tool-call parse and schema validity;
  - JSON validity of `response_format` outputs.
- **Comparisons:** the same driver runs against today's vLLM stack, so every
  number in §3 is re-measured under identical load, never quoted.
- **Built (2026-10-18), before the corpus: `tools/llm/workload_driver.py`**
  replays a window of prod's `llm_stats` (each completion's time, user,
  round, prompt and reply size; ids renumbered, the file on the
  development hosts) with public-domain text of those sizes, each user one
  growing conversation in the bot's message order, so turns meet their
  cached prefix or the RAM tier as the bot's do; the bot's body (its tools,
  temperature 0.7, max_tokens 2,500, `queue: false`), thinking budgeted to
  prod's reasoning; tool chains as calls and results; prod's shrinks and
  the bot's condense past the cap; `--speed` compresses the window,
  `--size` starts every conversation long, `--prewarm` reads what the card
  would hold. `tools/llm/workload_matrix.sh` runs the set (LLM_PROGRESS);
  the corpus builder's real requests replace the stand-in text.

## 9. Open decisions (owner)

Decided on 2026-10-16 (§0):
- encodings stored as blobs in a new table (superseded the same day: RAM only,
  below);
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

Decided from the state-of-the-art audit (§11.3, owner 2026-10-16):
1. **Yes:** build the quality-gated precision options (INT8 attention, W4A8
   prompt reading, INT8 KV; the LM head went int4 losslessly instead, §2C),
   each enabled only if it passes §8's
   gates.
2. **Yes:** the bot puts everything static first in the prompt.
3. **Later:** a trained EAGLE-3 head.
4. **Deferred:** cascade attention for shared prefixes. The endpoint stays a
   general-purpose OpenAI endpoint first.

Nothing is open for now.

## 10. Work order

Started 2026-10-16; what is built and measured is in docs/LLM_PROGRESS.md.
**Owner, 2026-10-17:** the performance and quality items first, easiest
first, several at a time with the testing done once a block of them is
written; a better decision or a measured win is marked where the design
describes it, so a later audit does not undo it.

0. Remove the captioning/VLM code (§1). Build the test corpus and the driver
   (§8A) first, since every later step is measured with them. Install the burrow
   on maltose-gpuvm (§12).
1. Weights loader + repack; tokenizer and template with parity (§2B);
   text-only forward pass exactly as §2A, with simple correct kernels; logit
   parity with vLLM.
2. Engine: paged KV (two groups), prefix cache, continuous batching, chunked
   prompt read, CUDA graphs, admission, CPU tier; the OpenAI endpoint with
   streaming and the `[llm]` key.
3. Tool calls, reasoning, structured output.
4. `embed` job; `image_embeds` by reference and inline with the 409
   `embeddings_needed` exchange; the bot side of §6B: the `BURROW` provider and
   routing, the static-first prompt with a fixed tool order, the `EMBED` queue
   type, the RAM encoding cache, request assembly.
5. The hand-written kernel program (§7), in the order profiling gives.
   - Each kernel is checked against the reference path and its roofline.
   - The quality-gated ones are enabled only after §8's gates.
   - Model-free speculation (§5.7) and the overlap scheduler (§5.1) belong
     here too, if not already in step 2. (Both built, 2026-10-17: see each.)
6. Side by side with vLLM on maltose-gpuvm, then the bot switches over; vLLM
   is removed only after foxburrow matches it on quality and beats it on speed.
7. Later: per-layer persistent kernels, then a whole-step megakernel (§7
   item 10); POD hybrid attention (item 11); a trained EAGLE-3 head (§5.7).

## 11. State-of-the-art audit (2026-10-16)

The whole design was checked against current inference engines and papers
(sources at the end). This section records what changed and what each engine
contributes.

### 11.1 What the audit changed

- **§7 rewritten as a hand-written CUDA program** built on the card's real
  ceilings: FP32-accumulate FP16 MMA is half rate on GeForce Ampere, and INT8
  MMA has 4× its peak.
- **The LM head was 40% of decode weight traffic** (1.48 GB bf16 per step). The
  model-choice review (§2C) then found the embedding table 100% on the QAT
  grid, so it goes int4 losslessly (0.42 GB), the largest single decode win
  (§7 item 8).
- **Gemma 4's global layers share K and V**, so one tile load serves both QK
  and PV (§7 item 1). No general library exploits this. Hd512 is supported by
  neither FlashAttention-2 nor FlashInfer on Ampere, so this kernel is ours
  regardless.
- **Overlap scheduling** added (§5.1): the CPU prepares step n+1 during step n.
- **The prefix index is a radix tree spanning both tiers**, with cache-aware
  admission ordering and HiCache's write-back and prefetch (§5.2, §5.4).
- **Shared-prefix storage and cascade attention** for the bot's static prompt
  (§5.2, §7 item 12). This needs a bot change (§11.3).
- **Jump-forward decoding** for structured output (§5.6).
- **Speculative decoding** redesigned around measured MoE behaviour (§5.7):
  model-free suffix speculation first, a trained EAGLE-3 head later, adaptive
  by batch size.
- **Quality gates and rooflines** added to validation (§8).
- Two stale statements corrected:
  - §5.4 now matches the owner's pageable `llm_kv` decision;
  - §9's first decision is marked superseded.

Kept, as already the best available:
- **Our lossless QAT int4 weights.** They are on Google's learned grid, so no
  post-training method (AWQ, GPTQ, EXL3/QTIP trellis) can improve quality.
- **Exact block reservation with immediate refusal** (§5.3). SGLang-style
  estimated output reservation would admit more conversations, but then needs
  preemption or pausing when estimates are wrong, which breaks the owner's
  rules (no waiting after acceptance, refuse instead of queue).
- **xgrammar** for structured output (owner).

### 11.2 What each engine contributes

| Source | Concept taken | Where |
|---|---|---|
| vLLM | paged KV blocks; hybrid KV groups with sliding-window recycling; block-hash prefix caching; CUDA-graph buckets; Marlin integration; xgrammar backend | §5.1-5.3 |
| SGLang | RadixAttention prefix tree; cache-aware scheduling; zero-overhead overlap scheduler; jump-forward (compressed FSM); HiCache GPU/host tiers with write-back and prefetch | §5.1, 5.2, 5.4, 5.6 |
| TensorRT-LLM | in-flight batching; overlap scheduler; XQA-style grouped-query decode attention; INT8 KV with per-head scales | §5.1, §7 items 1, 7 |
| FlashInfer | plan/run split for graph-safe attention metadata; cascade (shared-prefix) attention; sorting-free rejection sampling | §5.1, §7 items 8, 12 |
| FlashAttention-2 / Flash-Decoding | online-softmax tiling; split-KV decode | §7 items 1, 2 |
| POD-Attention | prompt-read and decode attention fused in one SM-co-scheduled launch | §7 item 11 |
| Sarathi-Serve, Orca | stall-free chunked prompt reading; iteration-level batching | §5.1 |
| NanoFlow | intra-device overlap of compute, memory and CPU work | §5.1 |
| Marlin (IST-DASLab) | W4A16 GEMM with in-register dequantisation and async pipelines, near 4× up to batch 16-32 | §7 item 4 |
| QServe | W4A8 on INT8 tensor cores for compute-bound prompt reading | §7 item 5 |
| SageAttention | INT8 QKᵀ with smoothing, FP16 PV with FP16 accumulation; already vendored | §7 item 3 |
| MonoMoE; layout study (ICML 2026) | weight-major persistent MoE decode kernel; separate decode and prompt-read MoE layouts | §7 item 6 |
| MPK; Hazy Research megakernels | persistent per-layer and whole-step kernels to remove launch overhead | §7 item 10 |
| Hydragen | shared-prefix attention decomposition | §7 item 12 |
| llama.cpp, ExLlamaV2/V3, LMDeploy TurboMind | consumer-GPU quantised kernels and their measured Gemma 4 numbers as reference points (llama.cpp about 119-128 tok/s single stream on a 3090) | §3 comparisons |
| SuffixDecoding; EAGLE-3 (SpecForge, Speculators) | model-free adaptive suffix speculation; a draft head trained on our own model | §5.7 |
| xgrammar / XGrammar-2 | token masks overlapped with the GPU; TagDispatch for per-tool schemas | §5.6 |

### 11.3 Owner decisions this audit raises

Answered 2026-10-16:
1. yes;
2. yes;
3. later.

Cascade attention (§7 item 12) is deferred, so the endpoint stays
general-purpose first.

1. **The quality-gated precision options** (INT8 attention, W4A8 prompt
   reading, INT8 KV): build them and enable each only if §8's
   quality gates show no difference. Recommended: yes. Each is a large speed
   win, and the gate protects "quality first".
2. **A bot change: the prompt with everything static first** (rules, then
   tool definitions), then everything per user, the persona included (§6B.2).
   That makes the shared prefix cacheable once for all conversations; it would
   also enable cascade attention, now deferred. Recommended: yes. It also
   shortens every cold read.
3. **A trained EAGLE-3 head** later, on our own conversation logs (§5.7). It
   needs the logs as training data and a few GPU-hours of training. Recommended
   after the engine runs.

### 11.4 Sources

- FlashAttention hd512 for Gemma 4: <https://github.com/Dao-AILab/flash-attention/issues/2427>, <https://github.com/Dao-AILab/flash-attention/issues/2581>
- vLLM Triton tuning for hd≥512: <https://github.com/vllm-project/vllm/pull/43257>
- FlashInfer hd512 (SM120 only): <https://github.com/flashinfer-ai/flashinfer/pull/3684>
- hd512 prompt read at a fifth of Hopper roofline: <https://github.com/pegainfer-project/pegainfer/issues/1051>
- Marlin: <https://arxiv.org/html/2408.11743v1>
- SGLang zero-overhead scheduler: <https://www.lmsys.org/blog/2024-12-04-sglang-v0-4>
- TensorRT-LLM overlap scheduler: <https://nvidia.github.io/TensorRT-LLM/1.2.0/torch/features/overlap_scheduler.html>
- POD-Attention: <https://arxiv.org/abs/2410.18038>
- NanoFlow: <https://arxiv.org/abs/2408.12757>
- SGLang HiCache: <https://lmsys.org/blog/2025-09-10-sglang-hicache>
- Compressed FSM / jump-forward: <https://www.lmsys.org/blog/2024-02-05-compressed-fsm>
- XGrammar: <https://arxiv.org/pdf/2411.15100>
- FlashInfer sampling: <https://docs.flashinfer.ai/api/sampling.html>
- Hydragen: <https://arxiv.org/abs/2402.05099>
- SageAttention / SageAttention2: <https://arxiv.org/abs/2410.02367>, <https://arxiv.org/abs/2411.10958>
- QServe: <https://arxiv.org/abs/2405.04532>
- FP8 KV state in vLLM: <https://vllm.ai/blog/2026-04-22-fp8-kvcache>
- MonoMoE: <https://arxiv.org/abs/2609.04244>
- MoE layout trade-offs: <https://icml.cc/virtual/2026/75111>
- Mirage Persistent Kernel: <https://arxiv.org/abs/2512.22219>
- SuffixDecoding: <https://arxiv.org/abs/2411.04975>
- EAGLE-3 training: <https://arxiv.org/pdf/2603.18567>, <https://vllm.ai/blog/2025-12-13-speculators-v030>
- GA102 rates (GeForce FP16/FP32-accumulate path): <https://forums.developer.nvidia.com/t/rtx-3090-peak-performance/198049>
- Gemma 4 26B-A4B on a 3090: <https://markaicode.com/benchmarks/vllm-gemma-benchmark/>

## 12. Deployment on maltose-gpuvm

**The host** (read 2026-10-16):
- Fedora 44, glibc 2.43: the same as glucose, the build host.
- NVIDIA driver 615.71.09; CUDA toolkit 13.4 installed (runtime use is through
  libtorch's own CUDA libraries).
- 8 vCPUs, 62 GB RAM (the owner offered up to about 200 GB).
- 58 GB free on `/` (199 GB).
- RTX 3090 Ti at 41:00.0, RTX 5070 at 42:00.0, on PCIe 3.0 x8 behind a switch.

**Install,** following the fleet's existing recipe (binary built on glucose,
copied to the burrow):
1. **libtorch:** glucose's `~/libtorch` (2.13.0+cu132, the reviewed build hash,
   `CMakeLists.txt:317-321`) copied to the VM. The driver supports the CUDA 13.2
   runtime it bundles.
2. **foxburrowd:** built on glucose. The arch list already includes sm_86
   (3090 Ti) and sm_120 (5070) (A.6). A systemd unit from
   `conf/foxburrow.service.in`.
3. **INI:**
   - `[server]` with `io_threads` sized for the HTTP pool rule (§4.2), and no
     `api_token`, as every burrow of the fleet: the bot's worker connection
     sends none (found 2026-10-18, the VM's first connection as the test bot's
     worker: a 401). The LLM routes keep their own `[llm] api_key`.
   - `[llm]`: the model directory (`~/models/gemma4-26b-qat-heretic-w4g32`, our
     int4 build), `api_key`, engine settings.
   - `[dirs] embed` for the vision tower, read from the same checkpoint's
     `vision` tensors. Its encoder identity is their digest (§6.2).
   - `[GPU-<3090 Ti uuid>]`: `pinned = <LLM model>`, `llm_context = 65536`.
   - `[GPU-<5070 uuid>]`: `allow_ops = embed` at first, so it is the burrow's
     own encoder card for raw images (§4.3). Whether it also takes ordinary
     image work is a later owner call.
   - `[cache-N]`: the vision tower's master pool and the `llm_kv` pool, sized
     to the VM's RAM.
4. **The bot:**
   - a `workers` row for the burrow, in the test DB first; prod only on the
     owner's order;
   - the `BURROW` provider and model rows (§6B.1).

**Living beside vLLM until the switch** (§10 step 6):
- **The 5070 can join first.** foxburrow's EMBED on it can be tested while
  vLLM's main instance keeps the 3090 Ti; vLLM's encoder on the 5070 is stopped
  for that window.
- **The 3090 Ti is used by one engine at a time.** foxburrow's LLM seat is
  tested in windows with `vllm@gemma26b-main*` stopped (owner's go each time,
  since the test bot uses it).
- **The bot's chain during side-by-side running:** foxburrow (`BURROW`), then
  the vLLM router, then the cloud models. So either local engine being down
  costs nothing but speed.
- **vLLM leaves only after** foxburrow passes §8's gates and beats §3's numbers
  on the §8A driver.

## Appendix A. Implementation reference

Read from the source on 2026-10-16: foxburrow at `a9c550ec`, bot at
`939837b9`. Paths are relative to the foxburrow root; `bot:` means
`dev/bot/src/makefoxsrv/cs/`. Every item lists what exists, the rules it
enforces, and the **new API** this design needs. Statements marked
(inference) were reasoned from the code, not traced end to end.

### A.1 Jobs, stages and a new kind

**What exists**
- **`Job`** (`job.hpp:106-280`): `Job(JobId, JobKind, SchedulingClass)`.
  - Implements `primary_model()` and
    `decompose(const StageDecomposerCtx&) → vector<shared_ptr<Stage>>`.
  - Request storage: `fund_request_storage` / `release_request_storage`.
  - `JobKind` (`:44-52`); `SchedulingClass` (`:58-66`).
  - The wire name comes from `to_string(JobKind)`, `job.cpp:38-48`.
- **`Stage`** (`stage.hpp:71-432`): `Stage(JobId, OpTag, SchedulingClass, ModelRef)`.
  - Implements `keep_set(const Gpu&)` and `run(Lane&, StageBus&)`.
  - Usually overrides `resource_plans(card, inputs)`.
  - Optional overrides: `role()`, `prep_is_warm()`, `input_device()`,
    `retriable()`, `prepare_for_claim()`.
  - Declares edges with `declare_input`, `declare_after` and `declare_output`.
  - The final stage calls `set_job_result(JobResult)`.
- **DAG admission** (`work_queue.cpp:255-334`):
  - `SchedulerDriver::loop` calls `decompose`, then
    `WorkQueue::admit_stage_dag` (`scheduler_driver.cpp:346-363`).
  - Admission mints the stage ids `<job>~<attempt>.<gen>#<i>`.
  - A producer must precede its consumer.
  - Root stages become Ready.
- **Outputs:** `StageBus::publish(id, slot, tensor, device)` /
  `take(...)`, ref-counted and event-fenced (`stage_bus.hpp:229-300`).
  - Consumers must use `take_or_cached` (`stage_dag.cpp:77-123`), so an
    in-place OOM retry can reuse its inputs.
  - A build tripwire forbids `bus.take` inside `run`.
- **Roles:** `classify_stage(op_tag)` by substring (`stage_role.hpp:12-25`):
  - `_load` / `bake` → Prep;
  - `sample` / `denoise` → Denoise;
  - `text_encode` / `clip` / `encode_prompt` → Head;
  - `decode` / `vae_encode` / `finalize` → TailDrain;
  - anything else → Atomic.
  - A Prep stage whose tag contains `_load` runs on the `cpu_load` lane;
    other Prep stages run on `cpu_bake`. A warm prep takes no lane
    (`scheduler_driver.cpp:1491-1497`).
- **Templates:** Tag (prep `tag_load` + GPU `tag`, `job.cpp:298-397`);
  Bgremove (prep + GPU + CPU finalize, `:502-579`); Upscale (`:581-659`).

**Rules**
- A plan with `complete = false` is dropped before admission
  (`gpu.cpp:1050-1053`).
- Compute cost is learned per `(card, plan.representation)` by least squares
  over operations and kernel launches (`stage_resource_plan.cpp:40-42`,
  `198-223`), so `representation` must be stable.

**Checklist for `embed`**
- **Enums:** `JobKind::Embed`, `SchedulingClass::Embed` (and `Caption` removed
  with the VLM code), plus `to_string`.
- **The placement family:** `stage_policy_family` must return `"embed"`
  (`scheduler_driver.cpp:670-684`). Today unknown kinds fall through to
  `"unknown"`. This string is the `max_parallel` key and the job-reservation
  family; `parse_max_parallel` already accepts `embed:N`
  (`config.cpp:631-674`).
- **Op-tag registry** in `config.cpp`: `known_op_tags` (21-41), `op_groups`
  (43-66), the capability lists (170-176, 313-317, 355-370, 397-421).
  - **The op tags must avoid the substrings `encode`, `decode`, `sample` and
    `clip`.** `canonical_gate_op` maps any tag containing `encode` to
    `vae_encode` (line 122), and returns "" (ungated, beyond allow/deny) for a
    tag not in `known_op_tags` (lines 123, 191).
  - So: prep `embed_load`, GPU `embed`.
- **Also update:**
  - the op gate map (`main.cpp:2363-2366`);
  - dispatcher `slot_openings` (3313-3317) and `job_kinds` (3800-3830;
    `http_server.cpp:3305-3310`);
  - `WorkQueue` `rtt_family_name` / `TrafficKind` / `live_lane_counts`
    (`work_queue.cpp:943-950`, `1014-1020`, `1572-1574`);
  - `StageKind::EMBED` (`stage_kind.hpp:12-49`) together with the bot's
    `queue_stages.stage` ENUM;
  - a `ModelRole` / `ModelSubkind` for the tower (`model_type.hpp:69-169`,
    `model.hpp:35-98`) and its `[cache-N]` coverage.

**New API**
- **`JobResult` metadata.** Today it is `{bytes, content_type, revision,
  secret}` (`job.hpp:77-92`), and `result_ready` builds `meta` only from
  `content_type` / `bytes` / `result_token`. An embedding must carry its shape,
  dtype, preprocessing and encoder identity. Add a `nlohmann::json meta` field,
  copied into `result_ready`.

### A.2 Arena, claims and the LLM seat

**What exists**
- **`VmmSpace`** (`vmm_space.hpp:135`) is one per card.
  - It reserves virtual addresses at 4× the physical budget and maps 2 MiB
    granules on demand.
  - Two bands, `Band { durable, workspace }` (`:197`), never share a granule.
  - **Spans inside a band are byte-packed, not granule-aligned**
    (`:188-196`, `vmm_space.cpp:486-523`).
  - The budget is sealed once at boot (`seal_boot_budget`, `:254`;
    `main.cpp:2445-2510`).
- **The execution ledger is the single admission authority**
  (`vmm_space.hpp:279-331`):
  - `claim_execution(owner, ExecutionBudget{durable, workspace, external},
    shared)`, `project_execution`, `release_execution`, `execution_usage`,
    `claim_external`.
  - "Held" = funded spans + external + every live claim's unspent remainder.
  - A claim is admitted only if held ≤ budget, after one reclaim pass that
    evicts unpinned residents (`vmm_space.cpp:2496-2717`).
  - Allocations fund the current `ExecutionScope` owner. An overdraft is
    allowed only if every other commitment still holds, and is logged
    `[execution-overdraft]`.
  - Owners compare by pointer, so a seat mints a fresh owner name
    (`tagger@cuda:N#k`) every time it is seated.
- **`Arena`** (`cuda_arena.hpp:537`) adds the rest.
  - **Lifetimes:** Weights, Ring and Pool go to the durable band; everything
    else to workspace (`:948-953`).
  - **Weight slots:** `plan_fill`, then evict through
    `residency_of(dev).forget_label`, then `commit_fill` / `end_fill`
    (`:1068-1086`). The loader recipe is `allocate_storage_on`
    (`module_load.hpp:58-235`).
  - **Per-owner execution workspace pools,** used when a
    `StageResourcePlanScope` carries `workspace_reuse_bytes`
    (`cuda_arena.cpp:3034-3064`). Sized by replaying the forward on Meta
    tensors (`sdxl_resource_plan.cpp:185-204`).
  - **Stream-ordered deferred frees,** with `settle_wait` /
    `settle_wait_all` (`:1210-1219`).
- **cuBLAS/cuDNN workspaces** are arena Workspace spans through `raw_alloc`
  (`cuda_allocator.cpp:901-955`). Their handles are created per lane stream
  before the seal (`gpu_runner.cpp:259-288`).
- **`CudaGraphSession`** (`cuda_graph_session.hpp:14-68`) owns a private
  durable pool and a capture stream.
  - **The capture gate is process-wide** (`vmm_space.hpp:447-469`): while any
    capture is open, an allocation needing a fresh driver granule fails on
    every card.
  - The instantiated graph's driver memory is measured by `cudaMemGetInfo`
    delta. Only training charges it, through `claim_external`
    (`train_stages.cpp:1325-1330`).
- **Template: the tagger seat.**
  - `tagger_seat_budget` takes the per-kind maximum over all plans
    (`tagger_cache.cpp:792-836`).
  - `Gpu::claim_tagger_seat` rounds the budget to granules, claims, settles,
    retries once, then calls `set_standing_reservation(workspace + external)`
    (`gpu.cpp:1747-1849`).
  - `load_seated_tagger` runs on the tagger lane's thread under
    `ExecutionScope(seat)`: `copy_on`, one largest forward, sync
    (`tagger_cache.cpp:838-889`).
  - Resizing is a full cycle: leave, release, claim again (`gpu.cpp:1735`,
    `1888-1903`).
  - The state machine is `TaggerSeat` (`gpu.hpp:274-280`), with "tagger first"
    gates in `try_claim_stage` / `accepts_*` (`gpu.cpp:1077-1080`, 2104,
    2122).
  - `placeable_vram` subtracts only the tagger (`gpu.cpp:1957-1996`).

**New API**
1. **`VmmSpace::resize_execution(owner, ExecutionBudget)`** with an `Arena`
   passthrough, under `mu_`.
   - **Shrink:** `budget = max(new, usage)`, granule-aligned.
   - **Grow:** held + Δ ≤ budget, with the same one-shot reclaim as a claim.
   - **Why it is needed:** no partial shrink or regrow exists
     (`ExecutionClaim::budget` has one writer). Release-then-reclaim would open
     a window where another stage takes the memory, and a failed reclaim would
     leave the KV pool unfunded.
2. **Granule-aligned durable segments:** for example
   `Arena::allocate_segment(bytes, owner)` plus a stream-fenced release, so a
   freed KV segment returns whole granules. Byte packing would leave shared
   edge granules.
3. **Two owners per LLM seat:** `llm@cuda:N#k` for weights, graphs and
   workspace, and `llm-kv@cuda:N#k` for the KV pool, so the KV claim can be
   resized alone.
4. **An additive standing reservation.** `set_standing_reservation` is one
   scalar per arena, overwritten (`cuda_arena.hpp:1039`; only the tagger sets
   it). A tagger and an LLM seat on one card would overwrite each other. Make it
   per seat (additive), or make "never on the same card" a hard rule. The
   ceiling also counts only slot policy pins (`cuda_arena.cpp:4115-4135`).
5. **The LLM seat on `Gpu`,** mirroring the tagger: a state enum,
   `mark_llm(model)`, `claim_llm_seat`, `llm_seated`, `release_llm_seat`,
   `llm_execution()`, `llm_reserved_bytes()`, and `llm_seat_due_locked_()` in
   the claim gates.
   - `placeable_vram` / `whole_vram` subtract the seat.
   - `Gpus::add_llm_lane` (like `add_tagger_lane`, `gpus.cpp:196-212`, which
     throws on a card with no scheduler slot) and `SchedulerDriver`
     `llm_runners_`.
   - Seating after the seal, as `seat_taggers` does (`main.cpp:2567`).
   - **Every place that enumerates tagger lanes must also enumerate the LLM
     lane:** `torch.cpp:79`, `main.cpp:221`, `main.cpp:2169`,
     `gpu_runner.cpp:517, 605-635, 831`, `dispatcher.cpp:2664`,
     `scheduler_driver.cpp:321`.
6. **Graphs:**
   - capture every decode graph at seat load, so the process-wide capture gate
     is only up at startup;
   - charge `CudaGraphSession::driver_bytes()` through `claim_external` against
     the seat, generalising the training helper.
7. **Streams:**
   - the seat's streams, including a **high-priority** decode stream (lane
     streams are `getStreamFromPool(false)` today, `lane.cpp:24-25`), get their
     cuBLAS/cuBLASLt/cuDNN handles before the seal;
   - `fb::set_lane` indices stay below `kMaxLanes = 8`.
8. **Exempt the seat from `torch_card`.** The final "torch the card" step
   strips all residency, policy pins included (`torch.cpp:242`). Seat-owned
   weights with no host master must not be stripped as evictable rows.
9. **Fault routing:** CUDA errors on the seat's thread go to
   `record_execution_failure` / `go_offline` / `poison_device`, as `GpuRunner`
   does, so that a sticky fault triggers recovery.

### A.3 Loading, host memory and the staging ring

**What exists**
- **Host masters.** `ModelBase` (`model_base.hpp:266`): `host_bytes()`,
  `copy_on(Gpu&) → DeviceCopy`.
  - `Model<T>` installs one master per `ContentKey` and builds per-card copies
    through `materialise` under a per-(model, card) latch (`:629-853`).
  - The tagger's load recipe is in `tagger_cache.cpp:282-330`.
  - Masters live in a `[cache-N]` `ModelPool`. `get_or_produce` is
    single-flight per key; it must not run under an `ExecutionScope`.
- **Disk reads:**
  - `SafetensorsFile` (`open`, `open_selected`, `open_header`), and
    `SafetensorsReadSession::read_into(key, dst, window)` for bounded `pread`
    (`safetensors.hpp:45-242`).
  - `HostBlockSource::bounded(manifest, slots, window, ...)` streams blocks
    through CPU workers under `model_loader_gate()`, with leases that must be
    kept through their H2D fence (`host_block_source.hpp:41-136`). It is used
    live for SDXL UNet streaming.
  - Every disk read takes `model_loader_gate()`.
- **The host memory domain** (`model_cache.hpp`):
  - its hard limit is the sum of the `[cache-N]` sizes;
  - eviction runs across pools over `ModelBase` masters only, skipping masters
    in use;
  - `reserve_host` / `adopt_existing_host` storage is never a victim;
  - `HostCapacityUnavailable` means defer, not fail;
  - pool memory is pageable (`posix_memalign`, NUMA-placed, no `mlock`).
- **`PinnedStagingRing`** (`pinned_staging.hpp:21-144`):
  - one global geometry (8 × 128 MiB per card, 4 NUMA-bound copy threads);
  - `copy_h2d` is asynchronous on the caller's stream and pipelined;
  - **`copy_d2h` is synchronous and serial**: per buffer it does an async D2H,
    then `cudaEventSynchronize`, which waits for everything queued on that
    stream, then a memcpy. No overlap (`pinned_staging.cpp:487-556`);
  - a CUDA failure quarantines the card's ring for the life of the process.
- **Model types:**
  - `ModelType = (ModelFamily, ModelRole)` (`model_type.hpp:89`);
  - every type must belong to exactly one pool or to the default pool, or
    loading throws;
  - new directories go under `[dirs]` (`DirsConfig`, `config.hpp:80`).

**New API**
1. **LLM weights with no host master.** *(Superseded, owner 2026-10-17: the
   weights load through `SafetensorsFile::open`, a shard at a time, and no
   master is kept; this streamed loader is not to be built. See §6A.3.)*
   - `Model<T>`/`ModelPool` assume a master; one with zero bytes is reaped
     (`model_cache.hpp:348`).
   - The LLM weights are therefore a seat-owned module outside `ModelPool`:
     a per-layer / per-expert `HostBlockManifest` from `open_header`, streamed
     with `HostBlockSource::bounded`, a few slots funded by a pool's
     `storage_allocator`.
   - The int4 repack happens in `HostBlockTransform::apply` on the CPU workers
     (or on the GPU inside the seat's workspace).
   - Each block is `copy_h2d`'d into durable storage under
     `ExecutionScope(seat)` + `LifetimeScope(Weights)`, and its lease is
     dropped after the fence.
   - Optional: a staging API that lends a pinned buffer for `pread` directly,
     removing the pageable copy.
2. **The vision tower:** an ordinary master + resident component, like the
   tagger (new `ModelRole` / `ModelSubkind`, `[dirs] embed`, its own cache
   class).
3. **The `llm_kv` pool type:**
   - a role with `name`/`parse`/`all` and pool coverage;
   - evictable units are `ModelPool` entries: a `HostOnlyModel` subclass per
     coarse prefix segment, keyed by the prefix-chain hash (image hashes
     included), created with `get_or_produce` using `storage_allocator` slabs;
   - per-pool `set_on_evict` tells the engine's prefix index what left;
   - an offload refused with `HostCapacityUnavailable` drops the block;
   - **segments stay coarse**, because the victim scan walks every pool's LRU
     on slow production CPUs (REQUIREMENTS 30);
   - slabs are placed on the LLM card's NUMA node (`AllocSteer`, or a node
     argument to `HostWeightSlab::make`).
4. **Staging-ring work for two-way KV traffic:**
   - per-card geometry (a deeper ring on the LLM card);
   - an **asynchronous, pipelined, batched `copy_d2h`** on the KV copy stream
     that completes through an event, never a host sync of the decode stream;
   - a batched scatter/gather `copy_h2d` for many blocks per call.
5. **Metering (REQUIREMENTS 19):** a distinct `IoPhase` (or a flag on
   `H2DTransferScope`) for KV traffic. Today every `copy_h2d` counts as weight
   upload and every `copy_d2h` as module capture.

### A.4 Scheduler, lanes, capacity and the protocol

**What exists**
- **Lanes.** Each enabled card has `max(1, parallel_stages)` lanes
  (`main.cpp:1320`), each run by a `GpuRunner` thread
  (`gpu_runner.hpp:26-88`).
- **Each scheduler pass** (`scheduler_driver.cpp:306-396`, tick at
  `1444-2063`):
  - ready Prep stages go to the CPU;
  - Tag stages go to the tagger lanes (`place_tag_stage`, 1347-1433);
  - everything else is sorted by urgency + wait, then
    `place → try_claim_stage → ready_pool.try_claim → try_push`.
- **`score_and_pick`** (`scheduler.cpp:422-946`):
  - **gates:** online, op/model allowed, family accepted, output edge, a
    plan that fits;
  - **the lane gate** is busy or queued work → transient reject (726-730);
  - **job reservations are not consulted at placement;**
  - **score:** eviction + compute + demand H2D + producer wait + transfer +
    heat;
  - forcing picks the least time-to-progress among candidates that already
    pass every gate.
- **`Gpu::try_claim_stage`** (`gpu.cpp:1039-1386`):
  - policy gates, tagger first, training owner, video / image-family
    exclusivity;
  - `max_parallel` counted per **job reservation** of the family;
  - then each plan alternative: select with a bounded peer-completion wait →
    pin residents → `claim_execution` (one settle-and-retry) → commit.
  - A job reservation lasts across the gaps between stages until the job is
    terminal.
- **Advertising.** The burrow reports `slots` / `slots_v2` /
  `total_main_lane` / `total_caps` / `taggers` / `job_kinds` in welcome and
  `status_update` (`http_server.cpp:3159-3220`, `405-585`), every 5 s and on
  change.
  - `slot_openings` is lanes free minus accepted-but-unplaced jobs, per
    capability, clamped by `max_parallel` (`dispatcher.cpp:3175+`).
  - The bot parses these with `ParseSlotsTable` / `ParseTaggers` /
    `ApplyTaggers` (`bot:FoxBurrowWorker.cs:2735-2962`).
- **The WebSocket protocol:**
  - `submit_<kind>` (`http_server.cpp:5307-5355`, `ws_handle_submit`
    1882-2107): a text frame with `payload_bytes`, then exactly one binary
    frame, then `submitted` or `submit_error{code}`. It takes `params.tier`,
    `queued_ms_ago` and `urgency_budget_ms`. It has **no main-lane cap**.
  - `claim` (pull dispatch with the bot's job id and an `attempt_epoch`,
    5215-5306) has a main-lane cap.
  - `result_ready` carries a text frame, then the binary frame as an atomic
    pair for byte results up to 64 MiB (1736-1821). `result_ack` frees it;
    unacknowledged results are reaped after 120 s.
- **The bot.**
  - **TAG never makes queue rows.** It runs on a direct path:
    `RequestTagsDirectAsync` → `submit_tag`, least-loaded tagger, 1 s / 5 s
    windows (`bot:FoxBurrowWorker.cs:1483-1729`).
  - The claim builder refuses TAG as "not a pull-dispatched kind" (6014-6017).
  - The direct-result path (4817-4826) handles only inline JSON. A binary
    result fails it, and the binary frame is logged as unexpected
    (2546-2550).

**What this means for EMBED**
- **"Overlap only on cards with parallel slots" is already how the lane gate
  works.** One stage per lane; sibling lanes overlap under their combined
  claims.
- **Stage boundaries are where EMBED goes next.** Placement checks only
  whether the lane is busy, not job reservations, so a queued EMBED takes the
  lane at the next stage boundary, including between two stages of another
  job. That is the owner's rule (A.9 B): next at a natural boundary, never
  preempting.
- **`embed` is neither an image family nor video,** exactly like bgremove and
  upscale, so it may run beside video when a lane and memory are free. Only
  `max_parallel embed`, training ownership and tagger-first constrain it
  (A.9 C: intended).
- **The main-lane cap on `claim`** (`http_server.cpp:2788-2797`) refuses with
  `retry_after_ms = 5000`. A refused EMBED would therefore wait at least 5 s,
  against the 3 s target. The bot must send EMBED only where the advert shows
  an idle lane or overprovision room, and the accept gate must count EMBED
  inside the overprovision budget.

**New API**
- **Burrow:**
  - the `embed` capability in `slot_capabilities`; `job_kinds.embed`;
    `slot_openings` and `live_lane_counts` cases; the encoder model group in
    `models_available`;
  - an `embed` branch in `ws_handle_claim` (pull dispatch, A.9 A): refuse with
    `wont_fit` when no permitted encoder card exists; accept into an idle lane
    or an overprovision slot;
  - an `llm[]` status array built like `build_taggers_json` (§4.4: the context
    limit, free blocks, free slots, block layout);
  - LLM cards excluded from every lane and capability advert (§4.1).
- **Bot:**
  - `JobKindEmbed` and `CanRunJobKind("embed")`;
  - a parser for `llm[]`;
  - `QueueType.EMBED` (appended last) and
    `GetBurrowCapabilityForType(EMBED) → "embed"`;
  - an EMBED case in the claim builder (`needsBinary`, like BGREMOVE), sent
    first in dispatch order with a near-zero `urgency_budget_ms`, only to
    burrows advertising an idle lane or overprovision room for `embed`;
  - reading the result's metadata (shape, dtype, encoder identity) from
    `result_ready` into the RAM encoding cache (§6.4).

### A.5 Sharing an LLM card with video later

What the seat must already be shaped for (§6A.2), now pinned to code:
- **The KV pool is the separately resizable `llm-kv` claim**, built from
  granule-aligned segments (A.2 items 1-3).
- **The seat's refusal of ordinary stages is a single gate** in
  `try_claim_stage` / `accepts_*` and the adverts (§4.1). A sharing policy
  replaces it with "the card minus the seat's current claims".
- **Video holds the card per job, not per stage** (`JobReservation`,
  `gpu.hpp:910-925`). The seat's admission reads that reservation to size its
  KV capacity.
- **The decode stream is high priority** (A.2 item 7).

### A.6 Kernels

**What exists**
- **Build:** every `.cu` is compiled into `foxburrow_core` (`CMakeLists.txt:329-522`).
  - The arch list is `86-real 89-real 120-real 120-virtual`, reasserted after
    `find_package(Torch)` strips its own `-gencode` flags (`:21-35`,
    `163-188`). Torch once silently built for the build box's GPU only, and
    Ampere/Ada cards had no kernel image.
  - Our sources build under `-Werror`; vendored CUTLASS and sage3 are exempt.
- **Kernel code memory** is loaded by `preload_registered_cuda_kernels` before
  the seal, so it falls into the boot-measured context
  (`native_kernel_residency.hpp:24-27`, `main.cpp:2467`). New `.cu` files are
  covered automatically; JIT/NVRTC code would need explicit preloading.
- **Conventions,** with `nvfp4_w4a16.cu:301-391` as the model:
  - `TORCH_CHECK` on shapes;
  - **a Meta-tensor path that returns correctly shaped Meta outputs**, so
    planning replays the exact allocation sequence and sizes
    `workspace_reuse_bytes`;
  - `CUDAGuard` + `getCurrentCUDAStream`;
  - temporaries kept alive past the launch;
  - `C10_CUDA_KERNEL_LAUNCH_CHECK()`.
- **Existing pieces:**
  - plan objects carry exact workspace and output bytes into
    `StageResourcePlan` (`attention_plan.hpp`, `sage_resource_plan.hpp`);
  - vendored `src/sage/{mma.cuh,cp_async.cuh,permuted_smem.cuh}` are usable
    building blocks;
  - `sage_fp8_supported` gates FP8 tensor-core code to sm_89+. Dispatching it
    on Ampere caused a sticky context fault.

**New API:** the §7 kernels for sm_86 (int4 W4A16 with mma.sync, fused MoE,
paged attention over the bf16 cache, fp8 an option, §5.2, for prompt reads and
decode), each with:
- a Meta path;
- an exact plan type that feeds the seat budget;
- a `*_supported(device)` gate in the style of `sage_fp8_supported`.

### A.7 Configuration and settings

- **INI parsing:**
  - one struct per section in `config.hpp`;
  - `get_or<T>(section, key, default)` (`config.cpp:599-614`);
  - `find_sections_with_prefix(ini, "GPU-")` for cards;
  - ranges in `validate_numeric_ranges` (`:678+`);
  - retired keys are hard errors;
  - every key is documented in `conf/foxburrow.ini.example`.
- **Capabilities:**
  - opt-in ones (`allow_capabilities`, `opt_in_capabilities`, `:372`);
  - conditional ones are published only where a card has them, as H3 is
    (`:378-`). **`llm` is conditional:** only burrows with an LLM card publish
    it.
- **Deep-module settings:** a struct in `runtime_tuning.hpp`, populated once
  from the INI, and registered in `tuning_manifest.hpp` with its lints. The
  LLM engine's settings go in an `LlmTuning`.
- **No environment variables, ever** (REQUIREMENTS 25).
- **Bot settings** live in `FoxSettings`, reloadable live:
  `LLMEmbedCacheMB`, `LLMEmbedCacheHours`.

### A.8 Recovery, telemetry, tests

- **Recovery:** `GpuRecovery::request` → close admission → `_Exit(75)` →
  systemd restart (`gpu_recovery.hpp:14-63`, `main.cpp:131-153`). Seats are
  rebuilt by the normal boot path (mark, lane, seal, seat).
- **Telemetry:**
  - `StageProfiler` writes one JSONL row per stage;
  - `StageTimingRecord` events;
  - `io_meter` counters;
  - `/api/v1/vram` already lists every execution reservation
    (`http_server.cpp:7134-7216`), so the seat's claims appear there
    automatically.
  - **New:** per-engine-step and per-request profiler rows (LLM steps are not
    stages); a `/vram` seat block (KV claim size, blocks in use, RAM-tier
    bytes); the KV `IoPhase` (A.3).
- **Workload drivers** (REQUIREMENTS 28-29):
  - `scripts/soak/wall_time_benchmark.py` (a production mix through
    `/api/v1/jobs`), `scripts/regression.sh` (determinism) and
    `scripts/soak/*`.
  - **The LLM needs its own driver:** real bot conversations from the test
    database replayed through `/api/v1/llm/chat/completions` at production
    concurrency, measuring §3's numbers and the refusals.

### A.9 Decisions this reference raised (all answered, 2026-10-16)

- **A. Dispatch:** EMBED is pull-dispatched with queue rows like BGREMOVE,
  not a direct path like tagging (§6.3).
  - Needed: the `claim` branch in `ws_handle_claim`, and the bot's claim
    builder case.
  - The `queue.type` value `EMBED` stays.
  - The direct-path binary waiter is not needed.
- **B. Waiting:**
  - an overprovision slot, then the next stage on its card at the next stage
    boundary, ahead of like-kind work;
  - never preempting;
  - switch pricing as for any model switch;
  - a target wait under 3 s;
  - carbohydrate as the EMBED worker (§6A.1).
  - The bot sends a near-zero `urgency_budget_ms` and orders EMBED first.
- **C. Video:** no special rule. The same as bgremove and upscale (§6A.1).
