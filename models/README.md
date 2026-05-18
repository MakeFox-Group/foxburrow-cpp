# models/

Model weights live here. The directory layout is tracked in git but the
weight files themselves are not — `.gitignore` excludes `*.safetensors`,
`*.ckpt`, `*.pt`, `*.bin`, etc.

Each subdirectory is mapped to a `[dirs]` key in `foxburrow.ini`:

| Subdir | INI key | Contents |
|---|---|---|
| `sdxl/` | `[dirs] checkpoints` | SDXL `.safetensors` checkpoints |
| `loras/` | `[dirs] loras` | LoRA `.safetensors` files (recursive; categorize by subdir) |
| `zimage/` | `[dirs] zimage` | Z-Image-Turbo DiT + VAE + Qwen3 text encoder split files |
| `upscalers/` | `[dirs] upscalers` | RealESRGAN `.pth` weights and their TRT engine cache |
| `taggers/` | `[dirs] taggers` | JTP / WD14 tagger `.safetensors` |
| `bgremovers/` | `[dirs] bgremovers` | RMBG / BiRefNet checkpoints |
| `vae/` | `[dirs] vaes` | Standalone VAE overrides (e.g. `sdxl-vae-fp16-fix.safetensors`) |
| `vlm/` | `[dirs] vlm` | JoyCaption VLM weights |

`.fpcache` files are written into each subdirectory that contains
`.safetensors` files — they hold the cached A1111/Forge full-file
SHA-256, the kohya/AddNet data-section SHA-256, and the kohya
`__metadata__` blob (for LoRAs). They're regenerated automatically and
are gitignored.
