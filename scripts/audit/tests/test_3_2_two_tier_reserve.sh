#!/bin/bash
# 3.2 — Two-tier reserve_for (hard_active vs soft_active) preserved.
source "$(dirname "$0")/../lib_common.sh"

E="$REPO_ROOT/include/foxburrow/eviction_planner.hpp"
S="$REPO_ROOT/src/eviction_planner.cpp"
require_file "$E"; require_file "$S"
require_grep "hard_active" "$E"
require_grep "soft_active" "$E"
pass "EvictionPlanner: hard_active + soft_active tiers declared"
