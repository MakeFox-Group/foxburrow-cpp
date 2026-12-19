#!/bin/bash
# 3.4 — VAE decode/encode tile selector + pre-flight eviction + tile-halve fallback.
source "$(dirname "$0")/../lib_common.sh"

TS="$REPO_ROOT/src/vae_tile_selector.cpp"
require_file "$TS"
require_grep "tile" "$TS"

# Live: foxd.log shows "VAE decode OOM after recovery — fallback to tile=" line
# from the SDXL 1024² bench earlier.
LOG=$(daemon_log)
found=$(log_run_grep 'VAE decode OOM after recovery — fallback to tile=') || flunk "the daemon's current run is not whole"
if [ -n "$found" ]; then
    pass "vae_tile_selector + tile-halve fallback observed live in daemon log"
fi
mixed "tile selector declared; no live tile-halve fallback this session"
