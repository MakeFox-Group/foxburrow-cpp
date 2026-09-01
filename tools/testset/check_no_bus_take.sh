#!/usr/bin/env bash
# Build tripwire (universal-retry series): no Stage::run body may consume a
# bus slot directly. Every consumed input must go through take_or_cached so a
# mid-run OOM can re-run the stage in place, on another card, or bounce the
# job — retriability is universal (owner ruling: no job can be non-retryable).
# Comment references are the only allowed hits.
set -u
repo="$(cd "$(dirname "$0")/../.." && pwd)"
hits="$(grep -nE '\bbus\.take\(' "$repo/src/stage_decomposers.cpp" "$repo/src/job.cpp" \
        | grep -vE ':\s*//' || true)"
if [ -n "$hits" ]; then
    echo "TRIPWIRE: direct bus.take() in a run body — use take_or_cached:" >&2
    echo "$hits" >&2
    exit 1
fi
echo "check_no_bus_take: OK"
