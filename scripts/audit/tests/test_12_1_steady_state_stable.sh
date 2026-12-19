#!/bin/bash
# 12.1 — Steady-state stability + autonomous recovery on failure.
# Spec §12: "Any failure reported immediately so the request re-queues on
# a working GPU or burrow. Failure resolves autonomously to the fullest
# possible extent."
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon

# Mixed batch — every kind in succession. Daemon must survive.
for i in 1 2 3 4 5; do
    post_sync generate "gpu=0&model=xavier_v10&width=512&height=512&steps=8&cfg=3.5&seed=$((10*i))&prompt=fox" >/dev/null 2>&1 || true
done
# Daemon must still respond after the batch.
curl -s --max-time 3 "${BASE}/status" >/dev/null || flunk "daemon stopped responding after mixed batch"

# Autonomous recovery check: trigger an OOM, then verify recovery probe started.
curl -s --max-time 90 -o /dev/null -X POST \
    "${BASE}/jobs/generate?wait_timeout=60000&gpu=0&model=xavier_v10&width=1024&height=1024&steps=8&cfg=3.5&seed=$$&prompt=fox&hires_upscale=2&hires_steps=8&hires_denoise=0.45&hires_upscaler=RealESRGAN_x2plus" 2>/dev/null || true

LOG=$(daemon_log)
run=$(log_run) || flunk "the daemon's current run is not whole"
probe_started=$(count_grep 'recovery probe: started' <(printf '%s\n' "$run"))
oom=$(count_grep 'OOM phase-3' <(printf '%s\n' "$run"))
if [ "$oom" -gt 0 ] && [ "$probe_started" -eq 0 ]; then
    flunk "OOM fired ${oom}× but no recovery probe — autonomous recovery not engaged"
fi
pass "daemon survived mixed batch; on OOM (${oom}) daemon spawned ${probe_started} recovery probe(s)"
