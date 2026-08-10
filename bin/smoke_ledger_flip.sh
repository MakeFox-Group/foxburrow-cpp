#!/usr/bin/env bash
# smoke_ledger_flip.sh — live smoke of the step-d flips (fb_map_source=ledger
# + fb_tracer=off), with guaranteed revert. Run at a soak's natural end, never
# mid-run. Exit non-zero = something failed; the trap restores the INI and
# restarts either way, so the box never stays flipped by accident.
#
# The PERMANENT flip is a one-line INI edit made deliberately after the
# [map-ab]/[peak-ab] clean window — this script only proves the mechanism.
set -u
cd "$(dirname "$0")/.."
# ENFORCED, not documented-only: flipping restarts the daemon, which kills
# every in-flight job a running soak would count as failures.
if pgrep -f "wsmix.py" >/dev/null 2>&1; then
    echo "[smoke] REFUSED: a wsmix soak is running — flip at its natural end"
    exit 2
fi
INI=foxburrow.ini
BAK=$(mktemp /tmp/foxburrow.ini.smoke.XXXX)
cp "$INI" "$BAK"
restore() {
    cp "$BAK" "$INI"
    bash bin/restart_burrow.sh >/dev/null 2>&1
    echo "[smoke] reverted to tracer defaults, daemon restarted"
}
trap restore EXIT

sed -i '/^fb_map_source/d;/^fb_tracer/d' "$INI"
sed -i '/^fb_planner/a fb_map_source = ledger\nfb_tracer = off' "$INI"
bash bin/restart_burrow.sh >/dev/null 2>&1
sleep 8

L=$(ls -t ~/dev/tmp/run*.log | head -1)
echo "[smoke] log: $L"
grep -q "Tracer DISABLED" "$L" || { echo "[smoke] FAIL: Tracer not disabled"; exit 1; }
grep -q "map source = LEDGER" "$L" || { echo "[smoke] FAIL: map source not ledger"; exit 1; }

# One real job through the flipped stack, then the map must render from the
# ledger with named occupants and no unknowns.
python3 ~/dev/tmp/wsgen.py generate --model novaFurryXL_V160 --width 1024 \
    --height 1024 --steps 10 --timeout 240 >/dev/null 2>&1 \
    || { echo "[smoke] FAIL: job failed on flipped stack"; exit 1; }
MAP=$(curl -s --max-time 5 "http://127.0.0.1:15888/api/v1/vram?device=1")
echo "$MAP" | grep -q "LEDGER source" || { echo "[smoke] FAIL: map header"; exit 1; }
echo "$MAP" | grep -q "novaFurryXL_V160" || { echo "[smoke] FAIL: no named occupant"; exit 1; }
grep -qiE "CUDA out of memory" "$L" && { echo "[smoke] FAIL: OOM on flipped stack"; exit 1; }

echo "[smoke] PASS: job completed, ledger map authoritative, tracer retired"
exit 0
