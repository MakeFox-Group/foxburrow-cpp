#!/usr/bin/env bash
# Runs the S1 size-read matcher over one traced source; fails (printing every read) when it finds one.
# usage: check_size_reads.sh <build dir with compile_commands.json> <query file> <source>
set -euo pipefail
build="$1"; query="$2"; source="$3"
out="$(clang-query -p "$build" --extra-arg=-Wno-error -f "$query" "$source" 2>&1)" || {
    echo "$out" >&2; echo "plan size check: clang-query failed on $source" >&2; exit 1; }
matches="$(printf '%s\n' "$out" | grep -c ': note: "root" binds here' || true)"
if [ "$matches" -ne 0 ]; then
    printf '%s\n' "$out" | grep -A2 ': note: "root" binds here' >&2
    echo "plan size check: $source reads $matches tensor size(s) outside fb:: (S1)" >&2
    exit 1
fi
