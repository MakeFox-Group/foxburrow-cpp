#!/bin/bash
# 8.1 — gpu_offline frame published + recovery probe started after OOM exhaustion.
# Spec §8: "Any error on a GPU advertises the GPU offline → re-queues
# → self-corrects → advertises online when probe passes."
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon

# Producer exists.
grep -qE 'publish\(GpuOffline|GpuOffline\{' "$REPO_ROOT/src/gpu.cpp" \
    || flunk "no GpuOffline producer in gpu.cpp"

LOG=$(daemon_log)
mark=$(log_mark) || flunk "cannot mark the daemon log"

# Force an OOM by pinning SDXL hires-fix to cuda:0 (the 12 GiB card).
# We don't care if the job succeeds — we care that IF it OOMs, the
# daemon advertises the GPU offline + starts a recovery probe.
curl -s --max-time 90 -o /dev/null -X POST \
    "${BASE}/jobs/generate?wait_timeout=60000&gpu=0&model=xavier_v10&width=1536&height=1536&steps=8&cfg=3.5&seed=$$&prompt=fox&hires_upscale=2&hires_steps=8&hires_denoise=0.45&hires_upscaler=RealESRGAN_x2plus" 2>/dev/null || true

window=$(log_since "$mark") || flunk "the daemon log's window is not whole"
delta=$(count_grep 'OOM phase-3: HARD TEARDOWN' <(printf '%s\n' "$window"))
if [ "$delta" -eq 0 ]; then
    skip "no OOM triggered this run (4070S handled the hires); test inconclusive — pin to a smaller card to provoke"
fi

# Did the daemon mark the GPU offline + start the probe?
offline_evt=$(count_grep 'marking GPU offline' <(printf '%s\n' "$window"))
probe_started=$(count_grep 'recovery probe: started' <(printf '%s\n' "$window"))
[ "$offline_evt" -gt 0 ] || flunk "OOM cascade fired ${delta}× but daemon never marked GPU offline (spec §8 violation)"
[ "$probe_started" -gt 0 ] || flunk "GPU marked offline but no recovery probe started (spec §8: 'advertises online when probe passes')"

pass "${delta} OOM(s) → ${offline_evt} GPU-offline mark(s) → ${probe_started} recovery probe(s) started"
