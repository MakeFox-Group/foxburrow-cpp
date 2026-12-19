#!/bin/bash
# 2.4 — CUDA context + cuDNN workspace accounted (Gpu::reserved_vram_bytes).
source "$(dirname "$0")/../lib_common.sh"

# Code: Gpu::set_reserved_overhead exists and is called from dispatcher init.
require_grep "set_reserved_overhead" "$REPO_ROOT/include/foxburrow/gpu.hpp"
grep -qE 'set_reserved_overhead' "$REPO_ROOT/src/main.cpp" "$REPO_ROOT/src/dispatcher.cpp" \
    || flunk "set_reserved_overhead not called in main.cpp or dispatcher.cpp"

# Live: daemon log must record the per-GPU reserved overhead.
LOG=$(daemon_log)
run=$(log_run) || flunk "the daemon's current run is not whole"
require_grep "reserved overhead: cuDNN=" <(printf '%s\n' "$run")
require_grep "CUDA ctx=" <(printf '%s\n' "$run")

pass "Gpu::set_reserved_overhead wired; cuDNN + CUDA-ctx logged at init"
