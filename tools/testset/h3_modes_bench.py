#!/usr/bin/env python3
"""H3 fast/high-quality mode bench — full wall clock, broken out by stage.

WHAT THIS IS FOR. Two product modes are being priced against a single
reference: prod's current fast 5 s clip, 704x416 at 40 steps, which takes
~30 s. Fast is billed 1 token per second of video; high quality is billed
"up to" 6 per second and the algorithm picks a frame size. Neither number can
be set without knowing what the stages actually cost, and the cost is NOT a
simple function of length: attention is quadratic in the packed sequence, and
the sequence is jointly frames x area.

    S = lat_t * (W/32) * (H/32) + 2*audio_t + 2048
    lat_t = ((frames-5)/17)*5 + 2          frames snapped to n = 5 (mod 17)
    audio_t = round(frames/24 * 40)        H3 is 24 fps, fixed

SO THE FRAME SIZE IS NOT FREE TO CHOOSE. High quality holds S roughly constant
at the largest value proven to run (44,264 -- 20 s at 704x416, measured), which
means the area falls as the length rises. Those are the sizes in HQ below; they
are not round numbers because they are the largest /32 landscape grid that fits
the token budget at each length.

Fast holds 704x416 at every length, which is what prod serves today, so its S
GROWS with length -- 8,584 at 3 s to 44,264 at 20 s. That is the number to
watch: 3.4x the tokens against a quadratic term is why fast may not stay
affordable past 5 or 10 s, which is the question this bench exists to answer.

STAGE BREAKDOWN, NOT JUST WALL CLOCK. At 3 s the encode and decode are a large
share of the job and the sampler is not; at 20 s the reverse. A single total
hides which one to attack and makes short clips impossible to predict from a
per-step fit.

Usage:
    python3 tools/testset/h3_modes_bench.py                # everything
    python3 tools/testset/h3_modes_bench.py --mode hq
    python3 tools/testset/h3_modes_bench.py --reps 3
"""
import argparse, json, os, re, subprocess, sys, time

import daemon_log   # the engine log across its segments (this directory)

HERE = os.path.dirname(os.path.abspath(__file__))
WSGEN = os.path.expanduser("~/dev/tmp/wsgen.py")
LOG = daemon_log.DEFAULT_PATH

# frames are the SNAPPED values (n = 5 mod 17) for each requested length at
# 24 fps, written out so the bench cannot disagree with the daemon about which
# clip it measured.
LENGTHS = [
    # label, frames, lat_t, audio_t
    ("3s",   73,  22,  122),
    ("5s",  124,  37,  207),
    ("8s",  192,  57,  320),
    ("10s", 243,  72,  405),
    ("15s", 362, 107,  603),
    ("20s", 481, 142,  802),
    ("25s", 600, 177, 1000),
]

# HQ frame per length: the largest /32 landscape grid inside the proven token
# budget. Derived, not chosen -- see the module docstring.
HQ_FRAME = {
    "3s": (1856, 1024), "5s": (1408, 800), "8s": (1152, 640),
    "10s": (1024, 544), "15s": (832, 448), "20s": (704, 416),
    "25s": (640, 352),
}

MODES = {
    "fast": dict(model="minimax_h3_fl2va_pruned_w4a8_mixed",
                 text_encoder="qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                 fbcache="true", steps=40, frame=lambda L: (704, 416)),
    "hq":   dict(model="minimax_h3_fl2va_pruned_bf16",
                 text_encoder="qwen3vl_32b_minimax_h3_bf16.safetensors",
                 fbcache="false", steps=20, frame=lambda L: HQ_FRAME[L]),
}

# Stage timings come from the daemon, not from the client: the client sees one
# wall clock and the queue's own stage rows are what the bot bills against.
STAGE = re.compile(r"\[gpu-\d+\] stage (h3_\w+) done in (\d+)ms")
LOADS = re.compile(r"\[load\] (LOAD_\w+) '[^']*' in (\d+)ms")
ACT   = re.compile(r"DiT activation: (\d+) MiB computed for (\d+) tokens")
FIT   = re.compile(r"h3_dit fit:.*-> (RESIDENT|STREAM)")
FBC   = re.compile(r"fbcache: skipped (\d+)/(\d+) steps")


def run_one(mode, label, frames, timeout=1800):
    cfg = MODES[mode]
    w, h = cfg["frame"](label)
    args = [sys.executable, WSGEN, "generate",
            "--model", cfg["model"], "--text_encoder", cfg["text_encoder"],
            "--fbcache", cfg["fbcache"], "--steps", str(cfg["steps"]),
            "--width", str(w), "--height", str(h), "--frames", str(frames),
            "--out", "/dev/null"]
    off = daemon_log.mark(LOG)
    t0 = time.time()
    p = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    wall = time.time() - t0
    try:
        info = json.loads(p.stdout)
    except Exception:
        info = {}
    try:
        blob = daemon_log.read_since(off)
    except daemon_log.WindowLost as lost:
        print(f"  ! daemon log window lost ({lost}): this run's log figures are not read")
        blob = ""

    stages = {}
    for m in STAGE.finditer(blob):
        stages[m.group(1)] = stages.get(m.group(1), 0) + int(m.group(2))
    loads = {}
    for m in LOADS.finditer(blob):
        loads[m.group(1)] = loads.get(m.group(1), 0) + int(m.group(2))
    a = ACT.search(blob)
    f = FIT.search(blob)
    c = FBC.search(blob)
    return dict(
        mode=mode, label=label, frames=frames, w=w, h=h,
        steps=cfg["steps"],
        ok=("error" not in info), err=info.get("error", "")[:70],
        wall=round(info.get("wall_s", wall), 1),
        act_mib=int(a.group(1)) if a else 0,
        tokens=int(a.group(2)) if a else 0,
        fit=f.group(1) if f else "-",
        skipped=(f"{c.group(1)}/{c.group(2)}" if c else "-"),
        stages=stages, loads=loads)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["all", "fast", "hq"])
    ap.add_argument("--reps", type=int, default=2,
                    help="runs per cell; the FIRST is discarded as cold")
    ap.add_argument("--out", default="/tmp/h3_modes_bench.jsonl")
    a = ap.parse_args()

    modes = ["fast", "hq"] if a.mode == "all" else [a.mode]
    rows = []
    with open(a.out, "w") as fh:
        for mode in modes:
            for label, frames, _lt, _at in LENGTHS:
                # 25 s is an HQ-only probe: fast is capped at 704x416 and the
                # token budget there is already spent by 20 s.
                if mode == "fast" and label == "25s":
                    continue
                for rep in range(a.reps):
                    r = run_one(mode, label, frames)
                    r["rep"] = rep
                    fh.write(json.dumps(r) + "\n"); fh.flush()
                    tag = "cold(discard)" if rep == 0 else f"rep{rep}"
                    print(f"{mode:5} {label:4} {r['w']}x{r['h']:<5} {tag:14} "
                          f"{'OK ' if r['ok'] else 'FAIL'} wall={r['wall']:7.1f}s "
                          f"tok={r['tokens']:6} act={r['act_mib']:6}MiB "
                          f"{r['fit']:8} fb={r['skipped']}", flush=True)
                    if rep > 0 and r["ok"]:
                        rows.append(r)

    if not rows:
        print("\nno warm rows"); return 1

    print(f"\n{'mode':5} {'len':4} {'frame':>10} {'tok':>6} {'TE':>7} {'DiT':>8} "
          f"{'vVAE':>7} {'aVAE':>7} {'enc':>6} {'loads':>7} {'WALL':>8}")
    print("-" * 84)
    for r in rows:
        s = r["stages"]
        print(f"{r['mode']:5} {r['label']:4} {r['w']}x{r['h']:<5} {r['tokens']:6} "
              f"{s.get('h3_text_encode',0)/1000:6.1f}s {s.get('h3_dit_sample',0)/1000:7.1f}s "
              f"{s.get('h3_vae_decode',0)/1000:6.1f}s {s.get('h3_audio_decode',0)/1000:6.1f}s "
              f"{s.get('h3_encode_video',0)/1000:5.1f}s "
              f"{sum(r['loads'].values())/1000:6.1f}s {r['wall']:7.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
