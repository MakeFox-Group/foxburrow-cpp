#!/usr/bin/env python3
"""Per-SLOT LRU test — scores eviction the way the arena decides it.

The model-level test could not settle this. Eviction is per LAYOUT: each layout
key has its own set of slots and its own least-recently-used victim, so evicting
the coldest clip_g while a colder clip_l survives is CORRECT and reads as a miss
when scored at model level. That ambiguity is what "2/9 wrong" was.

This scores the real decision. Before each job, snapshot every slot with its
layout key and the arena's own last_use stamp. After, any slot whose tenant
changed was a victim; the question is whether it was the lowest last_use among
the UNPINNED slots OF THAT LAYOUT at that moment. A newly carved slot is not an
eviction at all and is reported separately.
"""
import json, subprocess, sys, time, collections

API = "http://127.0.0.1:15888/api/v1"

def get(path):
    out = subprocess.run(["curl", "-s", "-m", "15", f"{API}{path}"],
                         capture_output=True, text=True).stdout
    return json.loads(out) if out.strip().startswith(("{", "[")) else None

def slots():
    """{(dev, base): slot} — base is the stable per-slot identity."""
    m = get("/vram/map") or []
    out = {}
    for c in m:
        for s in c["slots"]:
            out[(c["device"], s["base"])] = dict(s, device=c["device"])
    return out

def gen(model):
    t0 = time.time()
    r = subprocess.run(
        ["curl", "-s", "-m", "600", "-o", "/dev/null", "-w", "%{http_code}",
         f"{API}/generate?model={model}&prompt=fox&width=768&height=768&steps=6"],
        capture_output=True, text=True)
    return r.stdout.strip(), time.time() - t0

MODELS = sys.argv[1:]
ok = bad = carved = 0
detail = []

before = slots()
for i, model in enumerate(MODELS, 1):
    code, secs = gen(model)
    after = slots()

    # A slot whose TENANT changed was refilled: its old occupant was evicted.
    victims = []
    for k, s in before.items():
        if (k in after and after[k]["tenant"] != s["tenant"] and s["tenant"]
                # SAME LAYOUT ONLY. A reaped slot's span can be re-carved as a
                # DIFFERENT layout at the same base -- a 1326 MiB clip_g hole
                # becoming a 160 MiB VAE slot is hole reuse, not an eviction
                # within a layout, and scoring it as one blames the LRU for a
                # decision it never made.
                and after[k]["layout_key"] == s["layout_key"]):
            victims.append((k, s, after[k]["tenant"]))
    carved += sum(1 for k in after if k not in before)

    for k, s, newten in victims:
        dev, _ = k
        # Candidates: unpinned slots of the SAME layout on the SAME device,
        # as they stood before this job.
        cands = [t for kk, t in before.items()
                 if kk[0] == dev and t["layout_key"] == s["layout_key"]
                 and t["pins"] == 0 and t["tenant"]]
        if not cands:
            continue
        coldest = min(c["last_use"] for c in cands)
        hit = (s["last_use"] == coldest)
        ok, bad = (ok + 1, bad) if hit else (ok, bad + 1)
        detail.append(
            f"  step {i:2d} cuda:{dev} layout=0x{s['layout_key']:x} "
            f"evicted '{s['tenant']}' last_use={s['last_use']} "
            f"(coldest of {len(cands)} = {coldest}) "
            f"{'OK' if hit else 'NOT THE LRU'} -> '{newten}'")
    print(f"[{i:2d}] {model:32s} http={code} {secs:5.1f}s "
          f"slots={len(after)} victims={len(victims)}")
    before = after

print(f"\nnew slots carved: {carved}")
print(f"evictions scored PER LAYOUT: {ok+bad}")
for d in detail:
    print(d)
print(f"\nper-slot LRU-correct: {ok}/{ok+bad}" if ok + bad else "\nno evictions")
