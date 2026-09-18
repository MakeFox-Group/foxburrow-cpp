# Anima resident and streamed execution acceptance

These fixtures run the actual daemon with real model weights through the
production claim/result protocol. They have not been executed yet. They cover
guided and unguided sampling, composable prompts, baked LoRA weights, and two
concurrent workers pinned to the same permitted GPU. Repetition exercises warm
reuse; no performance requirement is weakened by this correctness fixture.

Run `release_anima_streaming.ini` first with the original daemon settings and
`[anima] fp8 = false`. Preserve the resulting evidence directory. Then safely
restart the local daemon with a temporary copy of the original INI incorporating
`anima_streaming_daemon_overrides.ini` and run the identical fixture again.
Do not replace the original INI. Keep all other settings identical, including
FBCache and the configured prefetch depth. The override uses the existing
`[defaults] always_stream` control; it forces only the Anima DiT representation.
The resident run must actually select resident execution, which the verifier
checks per job rather than assuming it from the available capacity.

    python3 tools/testset/run_testset.py --config tools/testset/release_anima_streaming.ini
    python3 tools/testset/verify_streaming.py --family anima RESIDENT_EVIDENCE STREAMED_EVIDENCE

The verifier requires both workload summaries to pass all ordinary daemon
assertions, identical submitted requests, successful results, per-job
representation telemetry, unchanged received artifacts, and exactly equal
decoded image pixels. Successful nonuniform images alone are insufficient.
Retain both directories and verifier output. Restore the original daemon
configuration afterwards. A failing comparison is a defect, not justification
for silently relaxing output precision or tolerances.

These cases do not establish universal streaming for every component. Anima
text encoding already has shared Qwen block streaming; this batch adds DiT
block streaming. Anima VAE weight streaming and requested FP8 DiT resource plans
remain incomplete. Existing VAE spatial tiling does not close either gap.
