# models/zimage/

Z-Image-Turbo split files live here. The classifier recognises three
distinct file kinds by safetensors-header signature:

| Kind | Detected by | Examples |
|---|---|---|
| `ZImageDiT` | `x_embedder.weight` / `noise_refiner.*` keys | `z_image_turbo_bf16.safetensors`, `z-image-turbo-fp8-e4m3fn.safetensors` |
| `ZImageVAE` | top-level `decoder.conv_in.weight` with latent_ch=16 (Flux VAE) | `ae.safetensors` |
| `ZImageTextEncoder` | `model.embed_tokens.weight` with vocab=151936 (Qwen3-4B) | `qwen_3_4b.safetensors`, `qwen_3_4b_fp8_mixed.safetensors` |

The DiT short-name is what the user picks via `?model=`. The pipeline
auto-discovers the VAE and text-encoder from the same directory.

When multiple text-encoder variants are present (e.g. bf16 + fp8_mixed),
the pipeline chooses based on the DiT's bit-width hint (`bf16`/`fp16` in
the DiT name selects the larger TE; otherwise the smallest fp8 TE).
