#!/bin/bash
# 6.1 — A1111 + burrows share Worker interface (§M Worker subclass split).
source "$(dirname "$0")/../lib_common.sh"

BOT_CS="$(dirname "$REPO_ROOT")/bot/src/makefoxsrv/cs"
[ -d "$BOT_CS" ] || skip "bot dir not present"
for f in FoxWorker.cs A1111Worker.cs BurrowWorker.cs BurrowWorker.WireV2.cs IWorker.cs; do
    [ -f "$BOT_CS/$f" ] || flunk "missing bot file: $f"
done
grep -qE 'public abstract class FoxWorker' "$BOT_CS/FoxWorker.cs" \
    || flunk "FoxWorker is not abstract (§M demands abstract base + concrete subclasses)"
grep -qE 'class A1111Worker.*: FoxWorker' "$BOT_CS/A1111Worker.cs" \
    || flunk "A1111Worker does not inherit FoxWorker"
grep -qE 'class BurrowWorker.*: FoxWorker' "$BOT_CS/BurrowWorker.cs" \
    || flunk "BurrowWorker does not inherit FoxWorker"
skip "§M structural split present in source; runtime not validated (bot service stale)"
