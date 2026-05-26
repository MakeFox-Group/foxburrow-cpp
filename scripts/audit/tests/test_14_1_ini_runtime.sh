#!/bin/bash
# 14.1 — INI/API first-class; env vars only as bench shortcuts.
source "$(dirname "$0")/../lib_common.sh"
# Spot-check: every env var referenced in src/ has a corresponding INI key
# OR is a logging-only shortcut.
allowed=(FOXBURROW_LOG FOXBURROW_PREFETCH_DEPTH)
envs=$(grep -rh 'std::getenv' "$REPO_ROOT/src" 2>/dev/null | grep -oE '"[A-Z_]+"' | sort -u | tr -d '"')
for e in $envs; do
    case " ${allowed[*]} " in *" $e "*) continue ;; esac
    grep -qE "${e,,}|$e" "$REPO_ROOT/conf/foxburrow.ini.example" \
        || flunk "env var $e has no INI equivalent in foxburrow.ini.example"
done
pass "every env-var knob also exposed via INI/API (or in allow-list of bench-only shortcuts)"
