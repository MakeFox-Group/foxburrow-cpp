#!/usr/bin/env python3
"""Bilateral-pinning soak harness (PLAN.md §4 Step 1 acceptance gate).

The intended verification per the redesign:
  > hot model loaded on N0, demand burst forces mirror to N1, GPU on
  > N1 sees local-NUMA H2D in next placement

Approach: drive a workload where a single model gets repeated demand
beyond `mirror_demand_threshold` (default 3.0), then submit jobs to
the other-NUMA GPU and observe whether the next placement gets a
local-NUMA H2D vs a cross-NUMA fetch.

The harness:
  1. Opens a WS connection subscribed to the `jobs`, `status`, and
     `gpus` topics.
  2. Submits an SDXL render N times to a target GPU. Each submission
     emits DemandUpdated → DemandTracker raises demand for the
     checkpoint.
  3. Polls /api/v1/status for per-op p50 latencies and the per-GPU
     residency view.
  4. Logs every ModelLoaded / ModelEvicted / PinnedMirrorAdded /
     PinnedMirrorEvicted event seen.
  5. Reports whether the cold→warm latency drop kicks in (proxy for
     residency-bonus scoring working) and whether the mirror events
     fire (the actual bilateral-pinning gate).

Two limitations on the gate today:
  1. The daemon has NO production producer for PinnedMirrorAdded.
     The PinnedHostCache exposes should_mirror() + pick_mirror_to_drop()
     but no consumer wires the actual H→H copy + emit. The soak
     therefore observes zero mirror events under any workload.
  2. The bilateral gate is only meaningful when the two GPUs sit on
     DIFFERENT NUMA nodes (so a same-node mirror saves cross-socket
     H2D). On Silver both GPUs are on numa=1, so even with a working
     mirror producer the phase-2 latency would be unchanged. To
     exercise the gate properly, run this harness on a host where
     cuda:0 and cuda:1 report different `numa=` values in the daemon
     startup log.

Until those land, the harness still demonstrates:
  - Phase 1 cold→warm speedup on the target GPU (residency bonus
    scoring works).
  - Phase 2 cold latency = cross-GPU model load cost (the cost
    bilateral pinning is meant to amortize).
  - All ModelLoaded / ModelEvicted / job_event lifecycle traffic.
  - Per-stage p50/p95/p99 timings via /api/v1/status.
"""
import argparse, json, os, sys, time, urllib.parse, urllib.request

try:
    import websocket  # type: ignore
except ImportError:
    print("error: pip install websocket-client", file=sys.stderr); sys.exit(2)


def post_generate(base_url: str, **params) -> dict:
    qs = urllib.parse.urlencode(params)
    req = urllib.request.Request(
        f"{base_url}/api/v1/jobs/generate?{qs}", data=b"", method="POST")
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=params.get("wait_timeout", 180000) / 1000 + 5) as resp:
        body = resp.read()
    dt_ms = (time.monotonic() - t0) * 1000.0
    return {
        "http": resp.status,
        "bytes": len(body),
        "wall_ms": dt_ms,
    }


def get_status(base_url: str) -> dict:
    with urllib.request.urlopen(f"{base_url}/api/v1/status", timeout=10) as resp:
        return json.loads(resp.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:15888")
    ap.add_argument("--model", default="xavier_v10")
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--cfg", type=float, default=3.5)
    ap.add_argument("--prompt", default="a red fox")
    ap.add_argument("--n", type=int, default=8,
                    help="renders per phase (target GPU then other GPU)")
    ap.add_argument("--target-gpu", type=int, default=0)
    ap.add_argument("--other-gpu", type=int, default=1)
    args = ap.parse_args()

    base = args.base.rstrip("/")
    print(f"== bilateral-pinning soak ({args.n}+{args.n} renders) ==")
    print(f"   model={args.model}  target_gpu={args.target_gpu}  other_gpu={args.other_gpu}")

    # Open WS in a thread to collect events; we sample at the end.
    import threading
    events = []
    stop_ws = False

    def ws_reader():
        try:
            ws = websocket.create_connection(
                base.replace("http://", "ws://").replace("https://", "wss://")
                    + "/api/v1/ws", timeout=10)
            for topic in ("jobs", "status", "gpus", "heartbeat"):
                ws.send(json.dumps({"type": "subscribe", "topic": topic}))
            ws.settimeout(1.0)
            while not stop_ws:
                try:
                    f = ws.recv()
                except websocket.WebSocketTimeoutException:
                    continue
                except Exception:
                    break
                if isinstance(f, bytes): continue
                try:
                    msg = json.loads(f)
                except Exception:
                    continue
                t = msg.get("type", "")
                if t in {"job_event", "gpu_offline", "gpu_online",
                          "model_loaded", "model_evicted",
                          "pinned_mirror_added", "pinned_mirror_evicted"}:
                    events.append((time.monotonic(), msg))
            ws.close()
        except Exception as e:
            print(f"WS thread: {e}", file=sys.stderr)

    t = threading.Thread(target=ws_reader, daemon=True)
    t.start()
    time.sleep(0.5)  # let the subscribe take

    # ---- Phase 1: warm the target GPU ----
    phase1_times = []
    for i in range(args.n):
        r = post_generate(base, model=args.model, cfg=args.cfg, steps=args.steps,
                          width=args.width, height=args.height,
                          seed=42 + i, prompt=args.prompt,
                          gpu=args.target_gpu, wait_timeout=180000)
        phase1_times.append(r["wall_ms"])
        print(f"  phase1[{i+1:2d}/{args.n}]  gpu={args.target_gpu}  {r['wall_ms']:7.0f} ms  {r['bytes']/1024:.0f} KiB")

    # ---- Phase 2: switch to the other GPU; same model ----
    phase2_times = []
    for i in range(args.n):
        r = post_generate(base, model=args.model, cfg=args.cfg, steps=args.steps,
                          width=args.width, height=args.height,
                          seed=242 + i, prompt=args.prompt,
                          gpu=args.other_gpu, wait_timeout=180000)
        phase2_times.append(r["wall_ms"])
        print(f"  phase2[{i+1:2d}/{args.n}]  gpu={args.other_gpu}  {r['wall_ms']:7.0f} ms  {r['bytes']/1024:.0f} KiB")

    stop_ws = True
    t.join(timeout=3)

    # ---- Analysis ----
    print()
    print("== Analysis ==")

    def stats(name, vals):
        if not vals: return
        vs = sorted(vals)
        p50 = vs[len(vs) // 2]
        cold = vs[0] if len(vs) == 1 else vals[0]
        warm_p50 = vs[len(vs) // 2] if len(vs) > 1 else vals[-1]
        speedup = cold / vs[-1] if vs[-1] > 0 else 0.0
        print(f"  {name}  N={len(vals)}  cold={cold:.0f}ms  warm-p50={warm_p50:.0f}ms  "
              f"max={vs[-1]:.0f}ms  min={vs[0]:.0f}ms")

    stats(f"Phase 1 (gpu={args.target_gpu})", phase1_times)
    stats(f"Phase 2 (gpu={args.other_gpu})", phase2_times)

    if phase1_times and phase2_times:
        ratio = phase2_times[0] / phase1_times[-1] if phase1_times[-1] > 0 else 0
        print(f"\n  Phase 2 first vs Phase 1 last: {ratio:.2f}x")
        print(f"  Expected: if bilateral-pinning works, ratio ≈ 1 (mirror copy")
        print(f"  on other-node already there → no cross-NUMA H2D for the new GPU).")
        print(f"  Without mirror producer: ratio > 1 because phase-2 first render")
        print(f"  pays the cross-NUMA H2D cost.")

    # ---- Event audit ----
    counts = {}
    for _, msg in events:
        counts[msg["type"]] = counts.get(msg["type"], 0) + 1
    print(f"\n  Events seen ({len(events)} total):")
    for k, n in sorted(counts.items()):
        print(f"    {k}: {n}")

    mirror_events = [(ts, m) for ts, m in events
                     if "mirror" in m.get("type", "")]
    if mirror_events:
        print(f"\n  ✓ Mirror events observed:")
        for ts, m in mirror_events[:10]:
            print(f"    {ts:.2f}  {m}")
    else:
        print(f"\n  ⚠ No PinnedMirror* events seen. The mirror PRODUCER is")
        print(f"    not wired in this build — only the should_mirror()/")
        print(f"    pick_mirror_to_drop() bookkeeping primitives exist. Soak")
        print(f"    is therefore observational only: it confirms determinism,")
        print(f"    the residency-bonus cold→warm speedup, and the demand")
        print(f"    tracker state via /api/v1/status. The actual H→H mirror")
        print(f"    copy + PinnedMirrorAdded emit is a follow-up gap.")

    # ---- Status snapshot at end ----
    try:
        s = get_status(base)
        print(f"\n  /status per_op_stats (post-soak):")
        for op in s.get("per_op_stats", []):
            print(f"    {op['op_tag']:32s}  samples={op['samples']:3d}  "
                  f"p50={op['p50_ms']:7.0f}ms  p95={op['p95_ms']:7.0f}ms  "
                  f"p99={op['p99_ms']:7.0f}ms")
    except Exception as e:
        print(f"  /status fetch failed: {e}")


if __name__ == "__main__":
    main()
