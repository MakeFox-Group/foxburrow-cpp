# Local workload validation

All settings are in INI files. Execute only on the development host after a
substantial implementation batch. The workload client rejects remote endpoints.

```sh
python3 tools/testset/run_testset.py --config tools/testset/testset.ini
build/vmm_check --config tools/testset/vmm_check.ini
```

The workload runner uses the burrow's WebSocket claim protocol, stable job IDs,
attempt epochs, binary attachments, and result acknowledgements. It forwards
every fixture parameter without converting values through command-line text.
It requires Python with websockets, NumPy, and Pillow; no external client script
or environment settings are used.

The canonical `fb_testset_v1.jsonl` contains 278 fixed jobs: 220 SDXL, 24 Anima,
12 LTX, 6 H3, 10 upscale and 6 background removal. Preserve this set. The default
run uses four image workers and two video workers concurrently; each pool
consumes its jobs in fixture order after one representative of each model in
the INI's `first_models` list. This exposes the restored families early while
preserving every fixture and its original result index. The manifest records
this ordering setting. This is not a globally sequential run.
Input-image operations use reproducible synthetic fixtures by default. A private
replay fixture can specify `_input_file` to attach an original input image,
including image-conditioned video requests with `kind=img2img`; the path is
never sent as a job parameter. `generate` ignores binary inputs on the wire, so
the client rejects that combination instead of silently testing text-only work.

Start with the unchanged canonical set. Longer confirmation runs use repeat
in the INI; report the actual sample size. A single canonical run is not proof
of sustained reliability. Filter, worker counts, deadline, local endpoint,
log path and output location are also INI settings.

Every selected job must complete. An exception, timeout, invalid response,
missing result, or failed accepted job fails the run. Only explicit readiness
refusals before acceptance can be resubmitted within the original deadline.
Execution failures are not retried into a passing result. `run_deadline_s` bounds
the entire run. A deadline or SIGINT/SIGTERM cancels this run's active claims,
saves partial evidence, and distinguishes interrupted jobs from unsubmitted
fixtures; either status prevents a passing result.
The INI's `max_errors` also stops the run after that many errors, retaining
all failures and marking unsubmitted work explicitly. Zero disables this bound.
`max_errors_per_model` is a diagnostic bound on accepted failures for an exact
model name. The current value of one leaves queued fixtures for a failed model
as `not_run`, recording the failed job IDs, while other models continue. Jobs
already submitted remain active and retain their actual results. Readiness
refusals and failures before acceptance do not consume this bound. Every
canonical fixture still has a result record, and errors or `not_run` records
still fail the run. Set this bound to zero for complete confirmation workloads.

Each run writes a manifest, per-job records, summary, daemon log window and
tripwire matches under logs/testset. The window begins at the mark (segment
and offset) captured immediately before submission and is read across the
daemon's log segments by `daemon_log.py`, the one reader; a segment removed
before it was read, or an empty window, invalidates the evidence.
NaN retries, degenerate latents, invalid granule transitions, failed unmaps and
device faults fail the run even if results were delivered. Review the saved
window for other failures; the matcher is not exhaustive.

The standalone VMM suite exercises pinned-host transfers, concurrent allocation
and reclamation, fences, quarantine, budget accounting, and mapped reuse on
the devices selected in its INI. Stop the local burrow before running it so
it has exclusive test capacity. This suite does not establish scheduler,
engine, streaming, tiling, or whole-job correctness.

The separate `tagger.ini` workload submits twelve JTP-3 jobs across square,
landscape and portrait input shapes on the same real protocol. It validates
model identity, label/count structure, finite ordered confidence values and
the requested threshold/top-k limits. Successful outputs from both workloads
are retained in each run's `results` directory with their content digest.

SDXL aggregate throughput uses the client monotonic interval from the first
request start through the last complete result payload. It includes readiness
waiting and result delivery; it does not infer completion from stage telemetry
or include post-result image validation/WebSocket close handshakes. Summary
JSON records batch elapsed time, seconds per image, and individual result
latencies separately. Aggregate seconds per image is not individual job latency.

`release_sdxl_hires.ini` adds the production TXT2IMG stage structure: 20 base
steps at 768x1024, RealESRGAN x2, and a separate 15-step hires schedule at
strength0.33, with explicit 1536x2048 output assertions. This complements the
unchanged full-resolution fixture; it does not lower its performance target.
Hires fixtures declare `_output_width` and `_output_height` explicitly.

`run_lifecycle.py --config tools/testset/lifecycle.ini` drives the actual local
daemon, cancels at selected stage notifications, reconnects to verify retained
terminal identity, rejects replay of the cancelled epoch, and completes a new
attempt with the same job ID. It then completes an independent job to check
continued progress. This covers the selected boundaries only; it does not
simulate GPU faults or prove all transfer/encoder interruption points.

SDXL stage-concurrency and throughput assertions require `sdxl_models` in the
`[testset]` INI section: a comma-separated list of exact checkpoint names included
in the measurement. This avoids silently excluding non-Nova checkpoints from
performance results. Per-job latency failures do not exclude successful results
from aggregate timing; all ceilings remain independent acceptance requirements.

The focused LTX temporal comparison uses the real VAE checkpoint and compares
full-context output with two overlapping temporal window sizes. Run it only
with the local daemon stopped: `build/ltx_temporal_check --config
tools/testset/ltx_temporal_check.ini`. It checks decoder numerics, not protocol
execution or performance; the production-shaped daemon replay remains required.
