# Video and audio input for MiniMax-H3 — design

Status: DESIGN ONLY (owner, 2026-12-08: "Write a design for this, but start no
work on it"). Nothing here is built.

Owner rules for this work: whatever we write is fully ours — existing code may
be copied but is rewritten in our style and to our needs; readily available
C++ libraries are used where they help and fit (system packages, never a
vendored fork).

## 1. What the model takes (as trained)

From the reference implementation (ComfyUI `comfy_extras/nodes_minimax_h3.py`,
our checkout `~/dev/comfyui-ref`):

**ref2va** (`MiniMaxH3ReferenceToVideo`) — reference media conditioning:

| input | limits | prompt tag | encoding |
|---|---|---|---|
| pictures | up to 9 (with videos) | `<Picture i>` | video VAE, own size (≤ 2048 short edge) — **we have this** |
| videos | up to 3, 24 fps, 2–15 s, ≥ 5 frames, cut to 17k+5 frames | `<Video k>` | video VAE at an adapted canvas (768 short edge, ≤ 768·1344 px, /32); Qwen sees it at 2 fps with timestamps |
| a video's soundtrack | paired with its video | `<Audio j>`, before its `<Video k>` | audio VAE |
| standalone audio | up to 3 | `<Audio j>` | audio VAE (resampled to the VAE's 32 kHz) |

Each becomes a reference block (`image`, `video`, `video_audio`, `audio`) that
rides along through every sampling step, never denoised.

**fl2va** (`MiniMaxH3AddGuide`) — anchors at a frame index of the output:
a single frame, or a **clip** (≥ 5 frames, cut to 17k+5) encoded as a
multi-frame keyframe, plus optional audio starting at the same index. Anchoring
the tail of an existing clip at frame 0 is **continuation**: the new video
carries on the old one's motion and sound.

Which of our models are trained for it:
- the stock `minimax_h3_ref2va_*` and the **10Eros-Max ref2va Orthfix**
  (`tenErosMaxRef2va_v10`, on glucose): reference videos and audio; LokkenJP's
  workflows also use its continuation mode.
- the stock `minimax_h3_fl2va_*`: clip anchors (continuation).
- the **10Eros-Max hybrid** (`tenErosMaxCompact_v10`, the default): built on
  fl2va with a little of the reference timestep; its card names pictures,
  first/last frames and reference audio ("vocal timbres") — not reference
  videos. Video references go to the ref2va build.

## 2. What we have, and what is missing

Have: the H3 video VAE encoder (`MinimaxH3Vae::encode`, causal 3D, used for
keyframes and reference pictures); ref2va with pictures end to end; fl2va with
a first frame; the audio VAE **decoder**; NVENC (dlopen, primary context) with
our MP4 writer on `minimp4`; `fdk-aac` (system) for the AAC encode; the bot's
reference-picture plumbing (`queue_inputs`, `<Picture N>`, `Image:Put`).

Missing:
1. getting frames and sound out of an uploaded file;
2. the audio VAE **encoder**;
3. video / video_audio / audio reference blocks in the ref2va conditioning, and
   their tags in the text encode;
4. multi-frame (clip) keyframes and keyframe audio at a frame index in fl2va;
5. resource plans for all of it;
6. the bot: uploads, storage, limits, prompting, pricing, the wire.

## 3. Design

### 3.1 Media in (engine) — NVDEC, nothing decoded on the CPU but sound

Same rule as the encoder: raw frames never cross PCIe.

- **Container:** the bot hands the burrow an **MP4** (see 3.6). The engine
  reads it with `minimp4`'s demuxer (`MP4D_*`), already in `third_party` for
  the writer — our own reader class around it (`Mp4Reader`), in our style:
  tracks, codec, frame rate, the video samples as an elementary stream, the
  audio samples.
- **Video:** NVDEC (`libnvcuvid`, loaded by dlopen at runtime exactly as
  NVENC is, on the card's primary context; headers `nvcuvid.h` /
  `cuviddec.h` from the same Video Codec SDK as `nvEncodeAPI.h`). H.264, HEVC,
  AV1 and VP9 — every fleet card (Ampere, Ada, Blackwell) decodes all four.
  Our own `VideoDecoderSession` mirroring `VideoEncoderSession`: parser →
  decoder → mapped NV12 surfaces.
- **NV12 → RGB + resize on the GPU:** a kernel beside `rgb_to_nv12.cu`
  (BT.709 limited, the inverse of ours; full range when the stream says so),
  resizing straight to the target canvas, writing `[T, 3, H, W]` in [-1, 1]
  into an arena tensor. Frames at the source rate are resampled to 24 fps by
  frame selection (nearest presentation time), as the model was trained at 24.
- **Sound:** AAC decoded with `fdk-aac`'s decoder (`aacdecoder_lib.h`, already
  installed with the encoder), resampled to 32 kHz (our own polyphase
  resampler, one small function), on the CPU — it is small.
- **Memory:** decoder sessions are driver allocations like NVENC's: charged to
  the arena while open (`VmmSpace::charge_standing`, measured as for NVENC),
  opened in the stage that decodes, closed with it (decoding is one-shot per
  job; no pool needed at first).

### 3.2 Audio VAE encoder

The encoder half of the audio VAE we decode with: ported from the reference
(`comfy/ldm/minimax` audio VAE `encode`), rewritten into
`minimax_h3_audio_vae.cpp` beside the decoder, same weights file, same
representation rules (fp32 per `h3_prepared_host_weights`). Output
`[1, 32, 2, T]`, T at 40 latent frames per second. Checked against the
reference on the same waveform before anything uses it.

### 3.3 Reference blocks (ref2va)

- `PreparedH3Inputs` gains typed references: `{kind, video latent [1,24,t,h,w]
  or picture latent, audio latent [1,32,2,t], tag index}` replacing the bare
  `references` vector (pictures become the `image` kind — one path).
- The text encode builds the reference items in the trained order
  (`<Audio j>` before its `<Video k>`), with the video's 2 fps frames and
  timestamps given to Qwen as the reference does.
- The DiT's reference conditioning takes video and audio blocks as the model
  does: their rows join the condition sequence every step; condition noise per
  block as for pictures.
- Canvas for a reference video: `adapt_canvas` (768 short edge, ≤ 768·1344,
  /32), not the output size — the comment at `minimax_h3_pipeline.cpp:353`
  already names it.

### 3.4 Clip anchors and continuation (fl2va)

- Keyframes become `{frame index, latent (1 or 17k+5 frames), optional audio
  latent}`; the existing first-frame path is the 1-frame, index-0 case.
- Continuation = the last 17k+5 frames (default 22, ~0.9 s) and the matching
  sound of the previous clip anchored at frame 0; the new clip's length is the
  request's. Long videos are then made clip by clip (the bot's "continue"
  button on a finished video), each paid separately.

### 3.5 Planning and memory

References ride through every step, so their tokens multiply the DiT's
sequence. Resource plans (`h3_resource_plan.cpp`) count every block's rows
exactly from its shape (no guessed sizes); the bot's limits (3.6) keep the
worst case inside what the 5090 places resident; the per-card fit records
(`dit_fit_record`) and the stream gate treat a long reference set like any
other large DiT. The decode, the VAE encodes and the audio encode are their
own stages (`h3_media_decode`, then the existing image-encode stage extended
to video/audio), so each has its own plan and card choice, and the decode's
NVDEC session never shares a stage with the DiT.

### 3.6 Bot

- **Uploads:** Telegram video, animation, video note, audio, voice; web upload.
  Stored like pictures (an `images` row with `media_type` VIDEO/AUDIO — the
  column exists), referenced from `queue_inputs` with a kind.
- **Normalising** before storage, with ffmpeg on the bot host: remux to MP4
  with the video stream copied (no re-encode) when it is H.264/HEVC/AV1/VP9;
  re-encode the video only when it is anything else; sound transcoded to AAC
  (voice notes are Opus/OGG). Length cut to the model's limit (15 s per
  reference video; continuation reads only the tail).
- **Limits** (owner to set; no user-facing limit without asking): references
  per video (model: 3 videos + 3 audio within 9 total), seconds per reference,
  resolution.
- **Prompting:** `<Video N>` / `<Audio N>` alongside `<Picture N>`, the same
  caption flow; Prompt Assist told about them (owner writes the text).
- **Pricing:** by the reference tokens they add (they cost every step).
- **Routing:** a job with video references runs on the ref2va model
  (`VideoModelH3Ref2va`); continuation on the fl2va/hybrid model.
- **Wire:** the burrow claim carries the MP4 bytes as a binary input with its
  kind, like pictures now.

## 4. Order of work (when started)

1. Audio VAE encoder + checked against the reference (unlocks reference audio,
   which the default hybrid model takes).
2. `Mp4Reader` + `VideoDecoderSession` (NVDEC) + NV12→RGB kernel + AAC decode.
3. Clip anchors → continuation (smallest useful video feature).
4. ref2va video / video_audio / audio blocks + text tags.
5. Resource plans for all stages; fit records.
6. Bot: uploads, normalising, `queue_inputs` kinds, prompting, pricing,
   continuation button; DB: new columns/enums created on prod before the bot
   update.
7. Tests: deploy to glucose, prod-shaped jobs through the test bot (real
   uploads of each kind and length), logs and results judged; audits at every
   stopping point.

## 5. Risks

- Audio VAE encoder correctness — no reference for our port except ComfyUI's.
- Memory of long references (every step) — plans must be exact before the bot
  allows long ones.
- NVDEC session limits on consumer cards (driver-dependent) — decode is
  one-shot and short; sessions closed per job.
- Telegram's own re-encoding of uploads (resolution, bitrate) — the reference
  quality users get is what Telegram kept.
