#!/bin/bash
# 2.2 — Weight bytes derived from safetensors header (ComponentSizes::real_size_for).
source "$(dirname "$0")/../lib_common.sh"

# real_size_for or equivalent header inspection.
hit=$(grep -rlE 'real_size_for|safetensors.*header|tensor_count.*bytes|size_from_header' \
      "$REPO_ROOT/include" "$REPO_ROOT/src" 2>/dev/null | head -3)
[ -n "$hit" ] || flunk "no header-derived weight-byte path found"

# Live evidence: ModelLoaded events in daemon log carry real bytes.
LOG=$(daemon_log)
found=$(log_run_grep 'vram-registry: \+ .* \(.*MiB\)') || flunk "the daemon's current run is not whole"
if [ -n "$found" ]; then
    pass "header-derived weight sizing present; vram-registry log shows real bytes (e.g. UNet 5152 MiB)"
fi
flunk "header sizing code present but no live ModelLoaded with bytes observed in log"
