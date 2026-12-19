#!/usr/bin/env python3
"""Warm-restore H2D saturation probe.

WHAT THIS MEASURES, and why it is not the testset. A cold load is disk-bound
(read + parse + quantise + page-lock) and tells you nothing about the link. The
only pure RAM->VRAM path in the daemon is the HOST-MASTER RESTORE: the host
master is already built, already page-locked, already owned, so a restore is
exactly `cudaMemcpyAsync(pinned -> device)` and nothing else. That is the number
that has to approach the card's PCIe ceiling.

HOW IT FORCES ONE. A restore only happens when a component is evicted from VRAM
and then wanted again, so this cycles a working set that is deliberately too big
for the card but comfortably small for the host pool: every model displaces the
previous one, and coming back round to it restores from RAM instead of disk. The
first pass over the cycle is the cold one and is discarded; everything after it
is warm.

Usage:
    python3 tools/testset/warm_h2d.py                 # both cards, default cycle
    python3 tools/testset/warm_h2d.py --rounds 4
    python3 tools/testset/warm_h2d.py --family sdxl
"""
import argparse, os, re, subprocess, sys, time, collections

import daemon_log   # the engine log across its segments (this directory)

HERE = os.path.dirname(os.path.abspath(__file__))
WSGEN = os.path.expanduser("~/dev/tmp/wsgen.py")
LOG = daemon_log.DEFAULT_PATH

# Cycles chosen so the working set exceeds VRAM (forcing eviction) while every
# host master still fits in the sysRAM pool (so the return trip is a restore,
# not a re-read). Small step counts: this probe is about the load, not the
# denoise, and a long sample only adds wall-clock.
CYCLES = {
    # Twelve SDXL checkpoints, not six. Six fp8 UNets are ~19 GiB and simply FIT
    # on a 32 GiB 5090 alongside their encoders, so the cycle never evicted and
    # the probe measured nothing at all ("0 restores" on every warm pass). The
    # working set has to exceed the LARGEST card for a restore to exist.
    "sdxl": [dict(kind="generate", model=m, width=1024, height=1024, steps=4)
             for m in ("xavier_v10", "molKeunMix_XL", "yiffymix_v52XL",
                       "bananaSplitzXLNEWXXL_V11", "zukiNewCuteILL_newV20",
                       "novaFurryXL_V20", "bananaSplitzXL_v6",
                       "bananastrikeXL_v10", "3wolfmondaiSDG_v10",
                       "nova3DCGXL_illlustriousV50", "molKeunMix_deepnavyV2EPS",
                       "Lattes_yiffymixXIffymix")],
    "anima": [dict(kind="generate", model=m, width=1024, height=1024, steps=4)
              for m in ("homosimileAnima_v10", "indigoVoidFurryAnima_betav10",
                        "iLikeFurries_v40Anima", "novaFurryAM_v30")],
    "video": [dict(kind="generate", model="sulphur-2-ltx-2.3-distill-nvfp4",
                   width=704, height=416, frames=49, steps=4),
              dict(kind="generate", model="minimax_h3_fl2va_pruned_nvfp4",
                   width=704, height=416, frames=49, steps=4)],
    # Z-Image was the last engine this burrow serves that nothing had ever
    # measured -- it is a separate DiT family with its own loader, so "SDXL and
    # H3 are fine" says nothing about it. All three flavours, because they are
    # different weight formats (fp8 / MXFP8 / bf16) and so different transfer
    # shapes. (Flux2 has files under models/flux2 but is not configured on this
    # burrow -- no flux2 checkpoint is advertised -- so it cannot be exercised
    # here.)
    "zimage": [dict(kind="generate", model=m, width=1024, height=1024, steps=4)
               for m in ("z-image-turbo-fp8-e4m3fn", "z_Image_Turbo_MXFP8",
                         "z_image_turbo_bf16")],
}

REST = re.compile(
    r"component-model: (\S+) '([^']*)' HOST-MASTER RESTORE on (cuda:\d+) — "
    r"([\d.]+) MiB H2D in (\d+) ms = ([\d.]+) GB/s(?: \[(\d+)% of ([\d.]+) link\])?")


def restores_since(mark):
    out = []
    for raw in daemon_log.read_since(mark).splitlines():
        m = REST.search(raw)
        if m:
            out.append(dict(kind=m.group(1), label=m.group(2), dev=m.group(3),
                            mib=float(m.group(4)), ms=int(m.group(5)),
                            gbps=float(m.group(6)),
                            pct=int(m.group(7)) if m.group(7) else None,
                            ceil=float(m.group(8)) if m.group(8) else None))
    return out


def run(job, deadline=900):
    args = [sys.executable, WSGEN, job["kind"]]
    for k, v in job.items():
        if k != "kind":
            args += [f"--{k}", str(v)]
    args += ["--out", "/dev/null"]
    t0, wait = time.time(), 2.0
    while time.time() - t0 < deadline:
        p = subprocess.run(args, capture_output=True, text=True, timeout=1800)
        if p.returncode == 0:
            return True
        if '"error_class": "capacity"' in (p.stdout + p.stderr):
            time.sleep(wait); wait = min(wait * 1.5, 20.0); continue
        return False
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3,
                    help="passes over the cycle AFTER the discarded cold pass")
    ap.add_argument("--family", default="all", choices=["all"] + list(CYCLES))
    # BOTH CARDS OR THE RESULT IS HALF A MEASUREMENT. Serial submission lets the
    # scheduler put everything on whichever card is idle -- in practice the big
    # one -- so a serial run reports the 5090 and says nothing about the 5070.
    # Concurrent submission is also the prod shape.
    ap.add_argument("--parallel", type=int, default=3)
    a = ap.parse_args()

    fams = list(CYCLES) if a.family == "all" else [a.family]
    jobs = [j for f in fams for j in CYCLES[f]]
    print(f"[warm-h2d] {len(jobs)} models x {a.rounds + 1} passes "
          f"(pass 0 is cold and discarded)")

    samples = []
    for rnd in range(a.rounds + 1):
        off = daemon_log.mark(LOG)
        t0 = time.time()
        if a.parallel <= 1:
            for j in jobs:
                if not run(j):
                    print(f"  ! {j['model']} failed")
        else:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=a.parallel) as ex:
                for j, ok in zip(jobs, ex.map(run, jobs)):
                    if not ok:
                        print(f"  ! {j['model']} failed")
        try:
            got = restores_since(off)
        except daemon_log.WindowLost as lost:
            print(f"  ! daemon log window lost ({lost}): pass {rnd} not counted")
            continue
        tag = "COLD (discarded)" if rnd == 0 else f"warm pass {rnd}"
        print(f"[pass {rnd}] {tag}: {len(got)} restore(s) in {time.time()-t0:.0f}s")
        if rnd > 0:
            samples += got

    if not samples:
        print("\nNO RESTORES OBSERVED — every model stayed resident, so nothing "
              "was measured. Widen the cycle (more models) so the working set "
              "exceeds VRAM.")
        return 1

    by = collections.defaultdict(list)
    for s in samples:
        by[(s["dev"], s["kind"], s["label"])].append(s)

    print(f"\n{'device':8} {'component':26} {'MiB':>9} {'GB/s':>7} {'% link':>7} {'n':>4}")
    print("-" * 66)
    worst = []
    for (dev, kind, label), v in sorted(by.items()):
        mib = sum(x["mib"] for x in v) / len(v)
        # Bytes-weighted, not a mean of ratios: a 40 MiB VAE and a 3 GiB UNet
        # are not equally informative about link saturation.
        gbps = sum(x["mib"] for x in v) / sum(x["ms"] for x in v) * 1048.576 / 1000
        pct = next((x["pct"] for x in v if x["pct"] is not None), None)
        ceil = next((x["ceil"] for x in v if x["ceil"] is not None), 15.76)
        pct = 100.0 * gbps / ceil
        name = f"{kind}/{label}"[:26]
        print(f"{dev:8} {name:26} {mib:9.1f} {gbps:7.2f} {pct:6.1f}% {len(v):4}")
        worst.append((pct, dev, name, gbps))

    print("-" * 66)
    tot_mib = sum(s["mib"] for s in samples)
    tot_ms = sum(s["ms"] for s in samples)
    agg = tot_mib / tot_ms * 1048.576 / 1000
    print(f"aggregate: {tot_mib:.0f} MiB over {tot_ms} ms = {agg:.2f} GB/s "
          f"({100.0*agg/15.76:.1f}% of 15.76)")
    worst.sort()
    print("\nfurthest from saturation:")
    for pct, dev, name, gbps in worst[:5]:
        print(f"  {pct:5.1f}%  {gbps:5.2f} GB/s  {dev} {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
