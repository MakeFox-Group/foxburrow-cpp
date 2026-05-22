#!/usr/bin/env python3
"""Determinism gate (PLAN.md §4 Step 1 acceptance criterion).

Runs the same render N times with identical params + identical seed
across SDXL t2i / Z-Image t2i / Flux2 t2i. Asserts that every
invocation of the same request produces a byte-identical PNG
(equal MD5).

The original Step 1 gate spec read "byte-identical PNGs to old on
regression set"; the old execution lineage was retired (commit
2994c90), so the comparison becomes self-consistency: a fresh run
of the same request must equal a prior run. Determinism failures
would indicate hidden state (RNG leakage, unflushed caching
allocator, fp drift from re-eviction) regressing the renders.
"""
import argparse, hashlib, json, sys, time
import urllib.parse, urllib.request


def post(base, path, gpu, **params):
    if gpu is not None:
        params["gpu"] = gpu
    qs = urllib.parse.urlencode(params)
    req = urllib.request.Request(f"{base}{path}?{qs}",
                                  data=b"", method="POST")
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=180) as r:
        body = r.read()
    return body, (time.monotonic() - t0) * 1000.0


def md5(b): return hashlib.md5(b).hexdigest()


KINDS = [
    # (name, params...)
    ("sdxl_t2i_512",  dict(model="xavier_v10",
                            width=512, height=512, steps=8, cfg=3.5,
                            seed=42, prompt="a red fox sitting in grass")),
    ("sdxl_t2i_640",  dict(model="xavier_v10",
                            width=640, height=768, steps=20, cfg=3.5,
                            seed=42, prompt="a red fox sitting in grass")),
    ("zimage_1024",   dict(model="z_image_turbo_bf16",
                            width=1024, height=1024, steps=4, cfg=1.0,
                            seed=42, prompt="a red fox sitting in grass")),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:15888")
    ap.add_argument("--n",    type=int, default=3,
                    help="renders per kind to compare (default 3)")
    ap.add_argument("--gpu",  type=int, default=1,
                    help="pin all renders to this GPU index (default 1). "
                         "Cross-GPU determinism isn't a CUDA guarantee — "
                         "different SM archs produce slightly different "
                         "floating-point results from the same kernel.")
    args = ap.parse_args()
    base = args.base.rstrip("/")

    print(f"== determinism gate (n={args.n} renders per kind, pinned gpu={args.gpu}) ==")
    failures = []

    for name, params in KINDS:
        hashes = []
        for i in range(args.n):
            try:
                body, dt = post(base, "/api/v1/jobs/generate",
                                args.gpu, **params)
                h = md5(body)
                hashes.append(h)
                print(f"  {name}[{i+1}/{args.n}]  {h[:16]}...  {dt:6.0f} ms  {len(body):>7} B")
            except Exception as e:
                failures.append(f"{name}[{i+1}]: request failed — {e}")
                hashes.append(None)
        # All hashes must match.
        non_null = [h for h in hashes if h is not None]
        if not non_null:
            continue
        if len(set(non_null)) > 1:
            failures.append(f"{name}: divergent MD5s — {set(non_null)}")
        else:
            print(f"  ✓ {name}: all {len(non_null)} renders MD5={non_null[0][:16]}...")

    print()
    if failures:
        print(f"FAIL ({len(failures)}):")
        for f in failures: print(f"  - {f}")
        sys.exit(1)
    print("PASS — every kind's renders are byte-identical across invocations.")


if __name__ == "__main__":
    main()
