#!/bin/bash
# 17.1 — Pinned mirror producer (demand-driven H→H + event emit).
source "$(dirname "$0")/../lib_common.sh"
require_grep "PinnedMirrorAdded" "$REPO_ROOT/src/pinned_host_cache.cpp"
require_grep "register_primary" "$REPO_ROOT/src/safetensors.cpp"
pass "pinned-host mirror producer wired (register_primary + PinnedMirrorAdded publish)"
