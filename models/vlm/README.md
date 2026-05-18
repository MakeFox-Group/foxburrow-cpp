# models/vlm/

Vision-language model weights for the caption endpoint
(`POST /api/v1/jobs/caption`).

Currently supported: **JoyCaption**, sharded NF4-quantized layout. Expect
files like:

```
vlm/
  model-00001-of-00002.safetensors
  model-00002-of-00002.safetensors
  config.json
  ...
```

The runtime uses a fused NF4 GEMV kernel built multi-arch for sm_89
(Ada / 4070 / 4060 Ti) and sm_120 (5070 / Blackwell). A single caption
takes ~10 s on a 4070 SUPER; consider this an expensive endpoint and
gate it behind `[GPU-…] capabilities = …, vlm` only on cards with enough
free VRAM for the resident weights.
