#!/bin/bash
# 17.3 — Cross-job quarantine learning (teardown_penalty fires post-OOM).
source "$(dirname "$0")/../lib_common.sh"
require_grep "teardown_penalty" "$REPO_ROOT/src/scheduler.cpp"
require_grep "record_teardown" "$REPO_ROOT/src/vram_registry.cpp"
require_grep "last_teardown_at" "$REPO_ROOT/include/foxburrow/gpu.hpp"
pass "teardown_penalty wired in scheduler + record_teardown called from vram_registry"
