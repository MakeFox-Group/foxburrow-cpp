#!/bin/bash
# 13.2 — DB schema additive only (no destructive migrations this redesign).
source "$(dirname "$0")/../lib_common.sh"
SQL="$(dirname "$REPO_ROOT")/bot/sql"
[ -d "$SQL" ] || skip "bot sql dir not present"
# This redesign should not have added new ALTER TABLE migration files.
new=$(find "$SQL" -name '*.sql' -newer "$REPO_ROOT/docs/redesign/EXPECTATIONS.md" 2>/dev/null)
[ -z "$new" ] || flunk "post-EXPECTATIONS migration files exist: $new"
pass "no destructive migrations added since EXPECTATIONS draft; legacy onnx_worker_migration.sql unchanged"
