# models/vae/

Standalone VAE weights that can override the bundled VAE in any
checkpoint. Referenced by:

- `[vae]` INI section — per-family default (e.g. `sdxl = sdxl-vae-fp16-fix`).
- `?vae=<stem>` query param at request time (overrides the INI default).
- `?vae=embedded` to force the checkpoint's own bundled VAE.

Bare stems are looked up as `<vae_dir>/<stem>.safetensors`. Absolute
paths are taken as-is.

Common files to drop here:
- `sdxl-vae-fp16-fix.safetensors` (madebyollin) — fixes NaN issues in
  the original SDXL VAE at fp16.
