# SDXL resident and streamed execution acceptance

These fixtures use the real daemon, real model weights, and production claim/result protocol. They have not been run. Four cases cover CFG, CFG=1, DeepCache, and CPU-baked LoRA; two workers and repetition exercise safe sharing and subsequent stages.

Run the fixture under the original settings, preserve the evidence, then safely restart the local daemon with a temporary copy of the original INI incorporating `sdxl_streaming_daemon_overrides.ini`. Preserve all precision and calibration settings in both runs. Do not replace the original INI. The override forces `always_stream = sdxl_unet`; ordinarily the scheduler prices full residency against block streaming and attention tiling.

```sh
python3 tools/testset/run_testset.py --config tools/testset/release_sdxl_streaming.ini
python3 tools/testset/verify_streaming.py --family sdxl RESIDENT_EVIDENCE STREAMED_EVIDENCE
```

Both runs must pass their daemon assertions. The verifier requires identical requests, correct per-job denoise representation telemetry, unchanged received artifacts, and exactly equal decoded pixels. Restore the original daemon configuration afterwards. Forced streaming correctness does not relax the separate resident SDXL throughput goals.

Native FP8 and dense host representations stream without precision changes. An FP8 host representation on a GPU lacking native FP8 support retains the existing resident expansion path; streamed expansion is not implemented. CLIP streaming now has a separate source implementation and unexecuted acceptance fixture. VAE weight streaming remains outstanding. This fixture does not claim universal streaming completeness.
