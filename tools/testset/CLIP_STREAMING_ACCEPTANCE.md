# SDXL CLIP resident and streamed execution acceptance

This unexecuted fixture uses real daemon generation and model weights. It covers CFG, CFG=1, DeepCache, baked LoRA, and a prompt spanning multiple CLIP chunks. Two workers and repetition exercise shared copies and subsequent-stage cleanup.

Run under original settings, retain the evidence, then run identical requests with a temporary daemon INI copy incorporating `clip_streaming_daemon_overrides.ini`. Preserve the original INI and all precision settings. This forces only `always_stream = sdxl_clip`; ordinary admission prices resident weights against the shared transformer-block executor. Both encoder embeddings, final norms, and the pooled projection remain resident.

```sh
python3 tools/testset/run_testset.py --config tools/testset/release_clip_streaming.ini
python3 tools/testset/verify_streaming.py --family sdxl --component text RESIDENT_EVIDENCE STREAMED_EVIDENCE
```

Both workloads must pass daemon assertions. The verifier checks identical requests, per-job text-encode representation telemetry, artifact integrity, and exact decoded-pixel parity. Restore the original configuration afterward. This is a correctness gate; separate resident SDXL performance gates remain unchanged.

This closes transformer-block streaming for both SDXL CLIP encoders when validated. It does not implement VAE weight streaming. SDXL uses AutoencoderKL, Anima uses QwenImageVAE, and H3/LTX have their own video/audio VAE graphs; those require separate exact resource and execution integration.
