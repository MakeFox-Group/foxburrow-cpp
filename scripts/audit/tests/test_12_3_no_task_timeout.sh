#!/bin/bash
# 12.3 — No task timeouts (by design per EXPECTATIONS §17).
# Verify: JobTimeout type EXISTS as a reserved struct but no producer.
source "$(dirname "$0")/../lib_common.sh"
require_grep "struct JobTimeout" "$REPO_ROOT/include/foxburrow/events.hpp"
prod_cnt=$(count_grep 'publish\(\s*(\w+::)*JobTimeout' "$REPO_ROOT/src")
prod_cnt2=0
for f in "$REPO_ROOT/src"/*.cpp; do
    awk -v ev="JobTimeout" 'BEGIN{n=0} /publish/{p=1} p && $0 ~ ev {n++; p=0} END{exit (n==0)}' "$f" 2>/dev/null && prod_cnt2=$((prod_cnt2+1))
done
[ "$prod_cnt2" -eq 0 ] || flunk "JobTimeout has a producer (spec §17: no producer by design)"
pass "JobTimeout type reserved, no producer (matches spec §17 'no task timeout')"
