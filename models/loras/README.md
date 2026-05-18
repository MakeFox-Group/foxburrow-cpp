# models/loras/

Drop LoRA `.safetensors` files in here. Recursive — categorize freely
with subdirectories (e.g. `loras/style/`, `loras/character/`,
`loras/zimage/`). Each subdirectory gets its own `.fpcache`, so moving
a category subtree never invalidates fingerprints in other subtrees.

LoRA architecture is auto-detected by inspecting the cross-attention
context dimension in the safetensors header:

- **2048** → SDXL
- **768**  → SD 1.5
- Z-Image LoRAs use a distinct `diffusion_model.layers.N.<target>.lora_A/B`
  key prefix and are tagged `arch=zimage`.

A request that asks for a LoRA whose arch doesn't match the chosen
checkpoint returns a 500 error (no silent fallback). A request that
references a LoRA not yet hashed bumps it to the front of the hash queue
and waits only that one request out; everything else continues unaffected.
