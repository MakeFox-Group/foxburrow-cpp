# SDXL VAE streaming acceptance

Source implemented; compilation and workload acceptance are pending. This covers the SDXL AutoencoderKL only, not the H3, LTX, or Anima VAEs.

Run `release_vae_streaming.ini` against the local daemon using its original configuration, then repeat the identical fixture against a temporary copy with `vae_streaming_daemon_overrides.ini` applied. Never edit the original configuration. Keep both evidence directories and compare:

```
python3 tools/testset/verify_streaming.py --family sdxl --component vae RESIDENT_EVIDENCE STREAMED_EVIDENCE
```

The real generation requests cover untiled decode, tiled decode, hires encode/decode, and tiled hires encode, with concurrent repeated jobs. The verifier requires exact decoded pixel equality, intact artifact hashes, successful job results, and per-job VAE plan telemetry proving the requested representation. Explicit tile sizes keep resident and streamed geometry equal for parity comparison. Normal scheduling remains free to select the cheapest feasible representation and tile geometry.

The implementation uses immutable prepared inference-dtype host weights, stage-scoped shared block streaming, and separate encode/decode block layouts. Each candidate's H2D cost includes every actual tile-batch forward observed during metadata replay. Resident weights use shared guards; streamed bindings use exclusive guards and are released before the stage-funded ring expires.

Pressure, cancellation, and clean recovery need separate real daemon workload evidence; pixel parity alone does not establish those gates. Other VAE families remain incomplete for universal weight streaming.
