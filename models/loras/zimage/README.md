# models/loras/zimage/

Z-Image LoRAs. Per-subdirectory `.fpcache` keeps these fingerprints
independent from the SDXL LoRAs in the parent directory.

Z-Image LoRA classification is automatic: the loader looks for
`diffusion_model.layers.N.<target>.lora_A/B.weight` key prefixes
(no SDXL `lora_unet_*` prefix, no `model.diffusion_model.*` UNet keys)
and tags the entry `arch=zimage`.

A request that targets a Z-Image checkpoint can use these LoRAs; a
request that targets SDXL cannot (the dispatcher errors out on the
arch mismatch).
