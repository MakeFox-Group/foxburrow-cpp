#!/bin/bash
# 13.3 — Seed sentinel: only -1 means random (every other negative is a valid signed seed).
source "$(dirname "$0")/../lib_common.sh"
# Verify daemon's pipeline interprets seed correctly.
require_grep "seed == -1" "$REPO_ROOT/src/pipeline.cpp"
# Anti-pattern: any path that flips user-submitted seed because it's negative
# (must NEVER happen — every negative-but-not-(-1) is a valid signed seed).
# The legitimate `if (seed < 0) seed = -seed;` inside the `seed == -1` random-pick
# block only acts on the randomly-generated seed, not on req.seed. Look only
# for unconditional req.seed flips.
bad=$(grep -nE 'if\s*\(\s*req\.seed\s*<\s*0\s*\)|if\s*\(\s*req->seed\s*<\s*0\s*\)' \
      "$REPO_ROOT/src/pipeline.cpp" "$REPO_ROOT/src" -r 2>/dev/null | head)
[ -z "$bad" ] || flunk "found user-seed-flip pattern: $bad"
pass "seed=-1 is the only random sentinel; user-submitted negative seeds preserved"
