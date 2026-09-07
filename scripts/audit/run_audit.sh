#!/bin/bash
# run_audit.sh — master harness that runs every test_*.sh under tests/
# and rolls the results into a single AUDIT-ready table.
#
# Usage:
#   ./run_audit.sh                # run all
#   ./run_audit.sh 1.1 8.1        # run only specific rows
#   ./run_audit.sh '^5\.'         # run all §5.x (regex match against id)
#
# Per-test scripts live in tests/test_<id>.sh and source lib_common.sh.
# Exit codes (per lib_common.sh):
#   0 = PASS              (✅)
#   1 = MAJOR FUCKUP      (❌)
#   2 = UNVERIFIED        (⚠)
#   3 = PARTIAL           (~)
#
# Output: prints a single-line summary per test PLUS a final table.

set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/tests" || exit 1

# Pretty status icon for a numeric exit code.
ICON(){ case "$1" in 0) echo "PASS ";; 1) echo "FUCKUP";; 2) echo "UNVRFY";; 3) echo "PARTL";; *) echo "?$1";; esac; }
COLR(){ case "$1" in 0) echo 32;; 1) echo "1;31";; 2) echo 33;; 3) echo 35;; *) echo 37;; esac; }

# Build the list of tests to run.
declare -a all=()
for f in test_*.sh; do
    [ -f "$f" ] && all+=("$f")
done

if [ "$#" -gt 0 ]; then
    declare -a filtered=()
    for f in "${all[@]}"; do
        # extract id from filename: test_1_1_gpu.sh → 1.1
        id=$(echo "$f" | sed -E 's/^test_([0-9]+)_([0-9]+)_.*/\1.\2/')
        for pat in "$@"; do
            if [[ "$id" == "$pat" ]] || echo "$id" | grep -qE "$pat"; then
                filtered+=("$f")
                break
            fi
        done
    done
    all=("${filtered[@]}")
fi

if [ "${#all[@]}" -eq 0 ]; then
    echo "no tests selected"
    exit 2
fi

declare -A statuses
declare -A summaries

echo "=== audit run: ${#all[@]} tests ==="
for f in "${all[@]}"; do
    id=$(echo "$f" | sed -E 's/^test_([0-9]+)_([0-9]+)_.*/\1.\2/')
    LOG=$(mktemp)
    bash "$f" >"$LOG" 2>&1
    rc=$?
    summary=$(tail -1 "$LOG")
    statuses["$id"]=$rc
    summaries["$id"]="$summary"
    code_color=$(COLR "$rc")
    printf "  %-6s \033[%sm%-6s\033[0m  %s\n" "$id" "$code_color" "$(ICON $rc)" "$summary"
    rm -f "$LOG"
done

echo
echo "=== AUDIT roll-up (paste into AUDIT.md columns) ==="
echo "| id  | status        | observed (from test run) |"
echo "|-----|---------------|--------------------------|"
for id in $(printf '%s\n' "${!statuses[@]}" | sort -V); do
    rc=${statuses[$id]}
    case $rc in
        0) status="PASS" ;;
        1) status="MAJOR MASSIVE FUCKUP" ;;
        2) status="UNVERIFIED" ;;
        3) status="PARTIAL" ;;
        *) status="ERROR-$rc" ;;
    esac
    printf "| %s | %s | %s |\n" "$id" "$status" "${summaries[$id]}"
done

# Failures and unexpected exits take precedence over incomplete verification.
# Preserve skip/partial statuses instead of reporting incomplete work as passing.
exit_code=0
for rc in "${statuses[@]}"; do
    case "$rc" in
        0) ;;
        2) [ "$exit_code" != 1 ] && exit_code=2 ;;
        3) [ "$exit_code" = 0 ] && exit_code=3 ;;
        *) exit_code=1 ;;
    esac
done
exit "$exit_code"
