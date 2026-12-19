#!/bin/bash
# 9.2 — BlockPrefetcher (D=2 default), for Z-Image/Flux2 DiT streaming.
source "$(dirname "$0")/../lib_common.sh"
require_file "$REPO_ROOT/include/foxburrow/block_prefetcher.hpp"
require_file "$REPO_ROOT/src/block_prefetcher.cpp"

# Live: previous Z-Image run logged "BlockPrefetcher[cuda:X]: lookahead=2".
LOG=$(daemon_log)
found=$(log_run_grep 'BlockPrefetcher\[cuda:[01]\]: lookahead=2') || flunk "the daemon's current run is not whole"
if [ -n "$found" ]; then
    pass "BlockPrefetcher engaged with D=2 observed in daemon log"
fi
mixed "BlockPrefetcher present; no D=2 log line in this session"
