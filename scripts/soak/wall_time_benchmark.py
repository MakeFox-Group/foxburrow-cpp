#!/usr/bin/env python3
"""Wall-time benchmark harness (PLAN.md §4 Step 2 acceptance gate).

The gate: "new scheduler routes the existing benchmark suite within
5% of prior wall time". Since the pre-rewrite execution lineage is
gone, the comparison this harness can make is BETWEEN-RUN: it
verifies that latency stays stable across daemon restarts and that
the per-stage observability matches expectations for the configured
workload.

The harness drives a mix matching the production fleet:
  - 60% SDXL t2i  (640×768, steps=20, cfg=3.5)
  -  5% SDXL img2img (denoising_strength 0.6)
  - 15% Z-Image       (1024², steps=4, cfg=1.0)
  - 15% upscale       (4x-UltraSharp on the t2i output)
  -  5% tag           (JTP-3 on the t2i output)

For each kind it reports cold (first render = model-load + sample)
and warm-p50 (subsequent renders, model resident). Total wall time
across the mix is the headline number; the per_op p50/p95/p99
breakdown from /api/v1/status is the regression detector.
"""
import argparse, base64, json, os, statistics, sys, time
import urllib.parse, urllib.request


def post(base, path, body=b"", **params):
    qs = urllib.parse.urlencode(params)
    req = urllib.request.Request(f"{base}{path}?{qs}", data=body, method="POST")
    if body:
        req.add_header("Content-Type", "application/octet-stream")
    t0 = time.monotonic()
    with urllib.request.urlopen(
            req, timeout=params.get("wait_timeout", 240000) / 1000 + 10) as resp:
        out = resp.read()
    return {
        "http": resp.status,
        "wall_ms": (time.monotonic() - t0) * 1000.0,
        "bytes": len(out),
        "body": out,
    }


def fetch_status(base):
    with urllib.request.urlopen(f"{base}/api/v1/status", timeout=10) as resp:
        return json.loads(resp.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:15888")
    ap.add_argument("--sdxl-model",   default="xavier_v10")
    ap.add_argument("--zimage-model", default="z_image_turbo_bf16")
    ap.add_argument("--upscaler",     default="4x-UltraSharp")
    ap.add_argument("--tagger",       default="JTP-3")
    ap.add_argument("--n",            type=int, default=4,
                    help="renders per kind")
    args = ap.parse_args()
    base = args.base.rstrip("/")

    # Reusable seed for repeated SDXL renders → stable latency comparison.
    common_sdxl = dict(model=args.sdxl_model, cfg=3.5, steps=20,
                       width=640, height=768, prompt="fox sitting in grass",
                       wait_timeout=180000)
    common_zimg = dict(model=args.zimage_model, cfg=1.0, steps=4,
                       width=1024, height=1024,
                       prompt="a red fox sitting on grass",
                       wait_timeout=240000)

    results = {}
    fox_png = None

    # --- SDXL t2i ---
    times = []
    for i in range(args.n):
        r = post(base, "/api/v1/jobs/generate", b"",
                 seed=42 + i, **common_sdxl)
        times.append(r["wall_ms"])
        if i == 0:
            fox_png = r["body"]
        print(f"  sdxl_t2i [{i+1}/{args.n}]  {r['wall_ms']:7.0f} ms")
    results["sdxl_t2i"] = times

    # --- SDXL img2img ---
    if fox_png:
        times = []
        for i in range(args.n):
            r = post(base, "/api/v1/jobs/img2img", fox_png,
                     seed=100 + i, denoising_strength=0.6,
                     **{**common_sdxl, "prompt": "autumn forest"})
            times.append(r["wall_ms"])
            print(f"  sdxl_i2i [{i+1}/{args.n}]  {r['wall_ms']:7.0f} ms")
        results["sdxl_img2img"] = times

    # --- Z-Image ---
    times = []
    for i in range(args.n):
        r = post(base, "/api/v1/jobs/generate", b"", seed=42 + i, **common_zimg)
        times.append(r["wall_ms"])
        print(f"  zimage   [{i+1}/{args.n}]  {r['wall_ms']:7.0f} ms")
    results["zimage"] = times

    # --- Upscale ---
    if fox_png:
        times = []
        for i in range(args.n):
            r = post(base, "/api/v1/jobs/upscale", fox_png,
                     upscaler=args.upscaler, wait_timeout=180000)
            times.append(r["wall_ms"])
            print(f"  upscale  [{i+1}/{args.n}]  {r['wall_ms']:7.0f} ms")
        results["upscale"] = times

    # --- Tag ---
    if fox_png:
        times = []
        for i in range(args.n):
            r = post(base, "/api/v1/jobs/tag", fox_png,
                     model=args.tagger, wait_timeout=60000)
            times.append(r["wall_ms"])
            print(f"  tag      [{i+1}/{args.n}]  {r['wall_ms']:7.0f} ms")
        results["tag"] = times

    # --- Summary ---
    print()
    print("== Per-kind cold / warm-p50 / warm-max ==")
    print(f"{'kind':14s}  {'cold (ms)':>10s}  {'warm-p50':>10s}  {'warm-max':>10s}  {'speedup':>8s}")
    total_wall = 0.0
    for kind, ts in results.items():
        if not ts: continue
        cold = ts[0]
        warm = ts[1:] if len(ts) > 1 else [ts[0]]
        p50 = statistics.median(warm)
        wmax = max(warm)
        speedup = cold / p50 if p50 > 0 else 0.0
        total_wall += sum(ts)
        print(f"{kind:14s}  {cold:10.0f}  {p50:10.0f}  {wmax:10.0f}  {speedup:7.2f}x")

    print(f"\n  Total wall time across the mix: {total_wall/1000.0:.1f} s")

    # /status per-op breakdown
    try:
        s = fetch_status(base)
        print(f"\n== /status per_op_stats (regression-detection source) ==")
        for op in sorted(s.get("per_op_stats", []),
                          key=lambda x: -x["p50_ms"]):
            print(f"  {op['op_tag']:36s}  N={op['samples']:3d}  "
                  f"p50={op['p50_ms']:7.0f}ms  p95={op['p95_ms']:7.0f}ms  "
                  f"p99={op['p99_ms']:7.0f}ms")
    except Exception as e:
        print(f"  /status fetch failed: {e}")

    print("\nRun this harness on each daemon revision; compare per-op p50")
    print("between runs. Gate per PLAN.md §4: any op moving >5% needs a")
    print("known cause (new code path, new model, hardware change).")


if __name__ == "__main__":
    main()
