#!/usr/bin/env python3
"""trace_from_runlog — export a replay_harness trace from a daemon run log.

The §10 harness replays `<t_start_ms> <device> <family> <stage> <ws_mib>
<dur_ms> [prio]` lines. This exporter reads the REAL thing the box already
has — a run log's `[gpu-N] stage X done in Yms` records — so the harness
replays the exact arrival pattern, concurrency and durations a soak
actually produced (runs 167+ carry every saturation incident).

Working sets come from the measured stage-class table below (the same
figures the profiles carry); the wire format leaves room to swap in
per-stage measured peaks when the queue_stages DB export lands.

    tools/trace_from_runlog.py ~/dev/tmp/run170.log > run170.trace
    ./build/replay_harness run170.trace
"""

import re
import sys

# Measured p95-class working sets (MiB) — see BURROW_ENGINE_PLAN §5.2 /
# the profile store. Prefix-matched, first hit wins.
WS_MIB = [
    ("ltx_dit",        22000), ("ltx_text",  9000), ("ltx_vae",   2200),
    ("ltx_",            2000), ("anima_dit",  9900), ("anima_",   2000),
    ("h3_",            16000),
    ("sdxl_denoise",    9300), ("sdxl_text",   800), ("sdxl_vae", 1200),
    ("sdxl_",            600),
    ("zimage_dit",      4500), ("zimage_",     900),
    ("flux2_",          9000),
]
VIDEO_FAMILIES = ("ltx", "anima", "h3")

DONE = re.compile(
    r"\[(\d+):(\d+):(\d+)\.(\d+)\]\s+\[\w+\]\s+\[gpu-(\d+)\]\s+stage\s+"
    r"([A-Za-z0-9_]+)\s+done in\s+(\d+)ms")


def ws_for(stage: str) -> int:
    for prefix, mib in WS_MIB:
        if stage.startswith(prefix):
            return mib
    return 512


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    day_offset = 0
    last_ms = None
    rows = []
    with open(sys.argv[1], errors="replace") as f:
        for line in f:
            m = DONE.search(line)
            if not m:
                continue
            h, mi, sec, ms, gpu, stage, dur = m.groups()
            t = ((int(h) * 60 + int(mi)) * 60 + int(sec)) * 1000 + int(ms)
            if last_ms is not None and t + day_offset < last_ms - 3_600_000:
                day_offset += 24 * 3600 * 1000     # log crossed midnight
            t += day_offset
            last_ms = t
            fam = stage.split("_", 1)[0]
            dur_i = int(dur)
            rows.append((max(0, t - dur_i), int(gpu), fam, stage,
                         ws_for(stage), dur_i,
                         0 if fam in VIDEO_FAMILIES else 1))
    if not rows:
        print("no stage records found", file=sys.stderr)
        return 1
    rows.sort()
    t0 = rows[0][0]
    print(f"# exported from {sys.argv[1]}: {len(rows)} stages")
    for t, dev, fam, stage, ws, dur, prio in rows:
        print(f"{t - t0} {dev} {fam} {stage} {ws} {dur} {prio}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
