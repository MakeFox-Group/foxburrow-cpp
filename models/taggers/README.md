# models/taggers/

WD14 / JTP-style image tagger weights (`.safetensors`).

Tagger usage is gated **per-GPU explicitly**: a tagger only runs on a
card that names it in `[GPU-…] pinned = <tagger_name>`. The daemon
keeps pinned taggers VRAM-resident (so the first tag request doesn't
pay a load cost) and refuses tag jobs entirely on cards without a
pinned tagger.

If no enabled GPU pins any tagger, `POST /api/v1/jobs/tag` returns 503
with `tagging not available on this server`.

Tag jobs run on a dedicated CUDA stream per worker, concurrent with the
main SDXL/Z-Image generation lane. A central FIFO routes new tag
requests to the least-active GPU among the tag-capable ones.
