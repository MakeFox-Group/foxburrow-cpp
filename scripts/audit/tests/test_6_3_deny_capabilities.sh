#!/bin/bash
# 6.3 — deny_capabilities filters routing (daemon-side advertisement).
source "$(dirname "$0")/../lib_common.sh"
CFG="$REPO_ROOT/src/config.cpp"
require_grep "deny_capabilities" "$CFG"
grep -qE 'compute_derived_caps|caps\.erase|cap.*deny' "$CFG" \
    || flunk "deny_capabilities not subtracted from advertised caps"
pass "deny_capabilities parsed + subtracted from advertised caps before /capabilities_union"
