#!/bin/bash
# 5.8 — Per-card allow_ops / deny_ops / allow_models / deny_models / deny_capabilities.
source "$(dirname "$0")/../lib_common.sh"
CFG="$REPO_ROOT/src/config.cpp"
require_file "$CFG"
for key in allow_ops deny_ops allow_models deny_models deny_capabilities; do
    grep -qE "\"${key}\"|${key}\\b" "$CFG" || flunk "config key '$key' missing"
done
pass "per-card allow/deny ops + models + capabilities all parsed in config.cpp"
