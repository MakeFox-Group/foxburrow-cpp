#!/bin/bash
# 14.2 — No over-engineered startup wiring.
# Heuristic: main.cpp should be inline init, not delegated to helper classes
# named *Bootstrapper, *ModuleInitializer, *StartupRegistrar, etc.
source "$(dirname "$0")/../lib_common.sh"
M="$REPO_ROOT/src/main.cpp"
require_file "$M"
bad=$(grep -nE 'Bootstrapper|ModuleInitializer|StartupRegistrar|register_all_modules' "$M" 2>/dev/null | head)
[ -z "$bad" ] || flunk "over-engineered startup pattern in main.cpp: $bad"
pass "main.cpp uses inline init; no helper-class boostrapper patterns"
