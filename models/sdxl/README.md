# models/sdxl/

Drop SDXL checkpoint `.safetensors` files in this directory.

Files are classified automatically by reading the safetensors header
(no full-file read needed). The daemon detects:

- SDXL vs SD 1.5 (presence of `conditioner.embedders.1.*` and/or
  `model.diffusion_model.label_emb.*`).
- v-pred / ZTSNR flags from the forge-style `v_pred` / `ztsnr` keys.

Recursive scanning is supported — feel free to organize by family /
style / origin. Each containing directory gets its own `.fpcache`.
