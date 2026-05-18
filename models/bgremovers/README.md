# models/bgremovers/

Background-removal models. Two families are supported:

- **RMBG-2.0** (BiRefNet-Swin variant). Layout:
  `bgremovers/RMBG-2.0/model.safetensors`.
- **BiRefNet-Deform** variants. Drop the `.safetensors` directly under
  `bgremovers/` (or in a named subdirectory).

The classifier reads the safetensors header to pick the right
backbone (Swin-Large vs deformable encoder). RMBG sits behind
`POST /api/v1/jobs/bgremove` and consumes raw PNG/JPEG/WEBP bytes.
