# What a LoRA file is: the registry's classifier

The registry classifies every safetensors file from its header alone (`classify()` in
`src/model_registry.cpp`). This page is about the LoRA part of it: what is reported, how it is
decided, and what happens when the rules change.

## What is reported

- A file is a **LoRA** when it has an adapter's factor tensors (a low-rank pair, a LoHa / LoKr
  factor, a `diff`) and no `model.diffusion_model.*` tensors of its own.
- Its **architecture** (`ModelEntry::lora_arch`, the wire's `arch`) is the `ModelFamily` a test
  FINDS in the file. There is no default. `ModelFamily` has members for architectures this daemon
  runs and for ones it does not (Flux.1, Flux.2, Qwen, Wan, SD 2, SD 3, Hunyuan, HiDream, ...): a LoRA
  of any of them is listed with what it is, and refused by the job gate where it does not fit
  (`dispatcher.cpp`, "arch=... doesn't match").
- A LoRA with **no architecture** is an adapter of an SD family (a UNet's blocks, a CLIP text
  encoder) that nothing tells apart further. It is allowed on SDXL and SD 1.5 jobs only.
- An adapter that is none of this is `Unknown` ("an adapter of no architecture a test here knows")
  and is not offered.

## How it is decided

One rule: **a family is told by its modules' names and their width** (the input width of a
module's down factor). Names alone were not enough: a Flux LoRA in the diffusers spelling was once
read as LTX, a Wan one in kohya's as Anima, a HunyuanDiT one as H3.

Every key is read through `lora_canon_module` (`include/foxburrow/lora_keys.hpp`), the function the
LTX, H3 and Z-Image loaders find a module by, so a spelling a loader reads is a spelling the
classifier knows. `LoraFacts` keeps, per root (the name in front of a block's number), the highest
block number and each module name with its width; `lora_family()` is the table of tests over it,
in order, first match wins:

| Architecture | Module names | Width / count |
|---|---|---|
| SDXL | SD UNet blocks | a second text encoder, or cross-attention 2048, or a transformer depth above 1 |
| SD 1.5 / SD 2 | SD UNet blocks | cross-attention 768 / 1024, or the single text encoder's width |
| MOSS | `layers.N.proj.*` | 3072 |
| Z-Image | `layers.N.attention.*`, `feed_forward.wN` | 3840 |
| Lumina 2 | `layers.N.attn.to_*`, `feed_forward.linear_N` | 2304 |
| HiDream | `double_stream_blocks`, `single_stream_blocks` | |
| AuraFlow | `double_layers` / `single_layers`; diffusers 4 joint + 32 single | |
| Hunyuan Video | `double_blocks` / `single_blocks` with `mlp.fc1`, `mod.linear`, or 20 / 40 blocks | 3072 |
| Flux.2 | `double_blocks` / `single_blocks`; diffusers `to_qkv_mlp_proj`, `ff.linear_in` | 4096, 6144, or 3072 with a 9216 MLP |
| Flux.1 (and Chroma) | `double_blocks` / `single_blocks` (19 / 38); `single_transformer_blocks` | 3072 |
| SD 3 | `transformer_blocks.N.attn.*` | 1536 or 2432 |
| Qwen | the same names, `img_mlp` / `txt_mlp`, 60 blocks | 3072 |
| LTX | `transformer_blocks.N.attn1/attn2/audio_*` | 4096 (2048 for LTX-Video 0.9) |
| Mochi / PixArt | `transformer_blocks.N.attn1` | 3072 with 43-48 blocks / 1152 with at most 28 |
| H3 | `blocks.N.attn.qkv_proj`, `mlp.fc1`, `token_refiner` | 5376 |
| HunyuanDiT | `blocks.N.attnN.Wqkv`, `kv_proj` | |
| Wan | `blocks.N.self_attn.q` ..., `ffn.N`; diffusers `blocks.N.attn1.to_*` | |
| Anima | Cosmos module names, or kohya's flat `lora_unet_blocks_N` | |

Chroma is Flux.1 in a LoRA: the same tensors. A file is not told apart from Flux.1.

Known gaps: XLabs' Flux format (`...processor.qkv_lora1.down.weight`) has no adapter suffix the
readers know and is `Unknown`; Kolors cannot be told from SDXL (the same UNet).

The Z-Image applier (`src/s3_dit.cpp`) takes a main block's targets in every spelling of the stem the
classifier reads (both go through `lora_canon_module`), resolved once when
a LoRA is installed for a job (`zimage_resolve_lora`), and reads what hangs on each with the shared
reader (`reconstruct_lora_delta`), so every adapter type that reader knows applies: low-rank, LoHa,
LoKr, DoRA, a full diff. The bake is in the weight's own bf16, as it always was. A LoRA the applier
can take nothing from, or that fails on any block, FAILS the job: it is never run as a picture
without the LoRA. Modules of a file that name nothing a LoRA is applied to here (the refiner blocks,
norms) are left out, and the log says how many.

## The revision, and reading the library again

`kClassifierRevision` (`include/foxburrow/model_registry.hpp`) is raised with every change to what
`classify()` makes of a file. It is written with each row of the classification cache (`cv`) and
sent in a welcome as `classifier_revision`.

At start, a cached row of an older revision that the cache ladder does not excuse (every LoRA row
and every Unknown row older than 13, and every row of 12 or 13, which only glucose's cache holds) is restored and LISTED with its old classification, marked
`classification_stale`, and put on the registry's one hash queue. The hasher threads
(`[server] hasher_threads`, the only limit) read each header again through `process_entry`, behind
every file that still has to be hashed. While an entry is stale its `arch` is not sent. A job that
names a stale LoRA has it read first (`prioritize`) and waits for it. When the queue drains, one
inventory tells the bots what every LoRA turned out to be.

A build older than a revision treats that revision's rows as stale too, and takes them off its
lists until it has read them (its own, older path). That holds for a revision that rereads nothing
(17, which only marks that the classify answer carries `structure_error`): after a rollback, the
files read under 17 are read again once.

## Asking about a header

`POST /api/v1/loras/classify`, body = the header's JSON text (what is in the file after its 8-byte
length). Nothing is stored. Answer: `{ "kind", "arch"?, "reason"?, "structure_error"?, "classifier_revision" }`. It is
parsed by the parser and under the limits a file's header is (`parse_safetensors_metadata`).
`structure_error` appears only for a LoRA whose modules do not fit together
(`adapter_structure_error`, `src/lora_structure.cpp`: THE structure check of an uploaded LoRA,
the bot's former rules); it gives one reason (a key that is no adapter tensor first, then the
first module by name that does not fit), naming the key or module where there is one, and the bot
refuses the upload with it. Files already listed are not judged by it.

`tools/lora_classify` gives the same answers offline, `structure_error` included: for files, or
for a stream of `{"name", "header"}` lines (`--headers`).

The evidence the table was written from (sample headers from the fleet's library, CivitAI and
Hugging Face, and a prototype of the rules run over all of them) is not in this repository; it is
kept at `/home/makefoxbot/claude-fable/research-model-types-2026-12-14/` on glucose, with the
design (`plan-model-types-2026-12-14.md` beside it).

## Hunyuan Video against Flux.1

The two share their module names and their width (3072), in the native spelling and in diffusers'.
They are told by block counts alone: 20 joint + 40 single blocks against Flux.1's 19 + 38. A Hunyuan
Video LoRA trained on few enough blocks that its highest index fits Flux.1 is therefore reported as
Flux.1: the one place where a file can be given a family that is not its own. Joint blocks 0..19 with
no single stream (Hunyuan Video's twenty, or the first third of Qwen's sixty) are left unnamed.
More than forty single blocks is Flux.2 (Dev has 48), which is how a Flux.2 file with no measurable
width (a LoKr) is told from Hunyuan Video. A Flux.1 LoKr has neither a width nor a count of its own
and is left unnamed.

LyCORIS' `.scalar` is recognised as part of a module's stem and is not applied (ComfyUI does not read it).
