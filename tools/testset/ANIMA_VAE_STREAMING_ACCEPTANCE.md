# Anima VAE streaming acceptance

Source implemented; compilation and real workload validation are pending. QwenImageVAE uses the existing T=1 Anima image graph. It does not implement video temporal caches or expand H3/LTX VAE support.

Use `release_anima_vae_streaming.ini` against resident execution, then repeat identical requests under a temporary original-INI copy incorporating `anima_vae_streaming_daemon_overrides.ini`. Preserve original configuration and precision. The fixture runs untiled and tiled decoding, pixel-upscaled hires encode/decode, and initial img2img encode, with concurrent repeated requests. Pixel hires explicitly selects RealESRGAN_x2plus; latent upscale would not exercise encoding.

```
python3 tools/testset/verify_streaming.py --family anima --component vae RESIDENT_EVIDENCE STREAMED_EVIDENCE
```

The verifier requires actual encode/decode plan evidence, identical explicit tile geometry and batch, successful ordinary daemon assertions, unchanged artifacts, identical requests, and exact decoded-pixel parity. Shared tiled metadata records actual tile-group counts even when metadata replay compresses repeated groups; multiple encodes add their counts. Branch-specific shared rings retain exact prepared FP32 host storage and release bindings under an exclusive event-fenced guard before the stage claim expires.

Cancellation, pressure, and recovery remain separate workload gates. Do not claim these or other video VAE streaming complete from image parity alone.
