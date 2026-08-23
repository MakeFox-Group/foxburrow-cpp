#!/usr/bin/env python3
"""Deterministic prod-shaped soak for foxburrowd.

FIRST RUN IS ALWAYS THE CANONICAL SET, unchanged: fb_testset_v1.jsonl, in file
order, at --parallel 3. Only once that passes may it be reshaped or resized
(--parallel / --repeat / --filter). The set is DATA, not a generator: the
original seed_prod_mix.py depended on /tmp/prod_sample.tsv and
/tmp/local_models.txt, both of which vanished, so "deterministic seed" bought
nothing. The jobs are frozen on disk instead.

Pass criteria (all must hold):
    NaN generations      == 0
    degenerate tripwires == 0
    nan-retry events     == 0     <- a retry means the fault fired and was
                                     merely survived; it is NOT a pass
    every job completes (capacity bounces are retried, not counted as failure)
"""
import argparse, json, os, subprocess, sys, tempfile, threading, collections, time

HERE = os.path.dirname(os.path.abspath(__file__))
WSGEN = os.path.expanduser("~/dev/tmp/wsgen.py")

# ---------------------------------------------------------------- input images
#
# SYNTHESISED, NOT GENERATED AND NOT COMMITTED. upscale/bgremove need a real
# image to work on. Producing one by asking the burrow to generate it would make
# every upscale row depend on SDXL succeeding first -- a test that cannot
# distinguish "upscale is broken" from "generate is broken" -- and committing a
# binary fixture puts an opaque blob in the repo that nothing can regenerate if
# it is lost. This draws one deterministically from a fixed seed instead: same
# bytes on every machine, every run, no model and no network.
#
# Content matters a little: a flat colour is not a fair upscale input (nothing to
# reconstruct) and bgremove needs a foreground that is actually separable from a
# background. So: a smooth gradient ground, a hard-edged off-centre subject, and
# fine noise so there is real high-frequency detail for the 2x pass to work on.
_fixtures, _fixture_lock = {}, threading.Lock()

def fixture(w, h):
    key = (int(w), int(h))
    with _fixture_lock:
        if key in _fixtures: return _fixtures[key]
    import numpy as np
    from PIL import Image
    w, h = key
    rng = np.random.default_rng(20260822)   # fixed: same noise on every machine
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3), np.float32)
    img[..., 0] = xx / max(w - 1, 1)                      # horizontal ramp
    img[..., 1] = yy / max(h - 1, 1)                      # vertical ramp
    img[..., 2] = 0.5
    cx, cy, r = w * 0.42, h * 0.55, min(w, h) * 0.28      # off-centre subject
    disc = ((xx - cx) ** 2 + (yy - cy) ** 2) <= r * r
    img[disc] = (0.95, 0.35, 0.15)
    img += rng.normal(0.0, 0.03, img.shape).astype(np.float32)
    path = os.path.join(tempfile.gettempdir(), f"fb_testset_fixture_{w}x{h}.png")
    Image.fromarray(np.clip(img * 255.0, 0, 255).astype(np.uint8)).save(path)
    with _fixture_lock:
        _fixtures[key] = path
    return path

def run_job(j, deadline_s=900):
    """True=ok, False=NaN, None=other.

    A capacity bounce is a QUEUE WAIT, not a failure. Video is the case that
    matters: with three SDXL jobs holding the card an LTX request comes back
    `capacity: accept: cold_infeasible` until they drain, and prod simply
    re-queues it. Giving up after a fixed few tries (the first version waited
    16 s) meant the LTX and H3 rows never ran at all and were tallied as
    errors, so the mixed-family set silently degraded into an SDXL-only one --
    exactly the blind spot it exists to remove. Retry with backoff until the
    deadline instead.
    """
    args = [sys.executable, WSGEN, j["kind"]]
    # KINDS THAT TAKE AN INPUT IMAGE MUST BE GIVEN ONE. Without --in the daemon
    # answers `{"error": "upscale: expected binary attachment", "code":
    # "missing_payload"}` and the job can never pass -- 16 rows of this set (10
    # upscale, 6 bgremove) were failing that way on every run. They are also the
    # only rows that exercise the upscale/bgremove admission path, so their
    # absence hid that half of the fleet entirely.
    if j["kind"] in ("upscale", "bgremove", "img2img", "tag"):
        args += ["--in", fixture(j.get("width", 1024), j.get("height", 1024))]
    # HIRES AND IMG2IMG KEYS FORWARDED TOO. wsgen passes any --key verbatim,
    # but this list decided what reached it, and it had no hires or strength
    # key -- so a set could NAME a hires job and silently run it as plain
    # txt2img. Measured: 0 of 678 churn-set jobs exercised the hires denoise,
    # which is a separate code path with its own UNet pin site, and every
    # "pass=hires/late" in the NaN reports was the sigma>8 label, never a
    # real hires pass. Prod traffic has hires-fix jobs.
    for k in ("model","width","height","steps","seed","cfg","frames","fps",
              "hires_upscale","hires_steps","hires_denoise","hires_upscaler",
              "denoising_strength"):
        if k in j: args += [f"--{k}", str(j[k])]
    if "sampler" in j: args += ["--sampler", str(j["sampler"])]
    if "prompt"  in j: args += ["--prompt",  str(j["prompt"])]
    args += ["--out", "/dev/null"]
    t0, wait = time.time(), 2.0
    while time.time() - t0 < deadline_s:
        p = subprocess.run(args, capture_output=True, text=True, timeout=1800)
        blob = p.stdout + p.stderr
        if "NaN" in blob or "degenerate" in blob: return False
        if p.returncode == 0: return True
        if '"error_class": "capacity"' in blob:
            time.sleep(wait); wait = min(wait * 1.5, 20.0); continue
        # KEEP THE REASON. This used to return a bare None, so an "err" in the
        # summary was a number with no cause attached and the only way to find
        # out was to go grep the burrow log for the same window -- which does not
        # work when the failure never reached the burrow at all. Two errors in a
        # 556-job run cost an hour of that.
        return _why(blob, p.returncode)
    return _why("deadline exceeded bouncing on capacity", -1)

class _why(str):
    """A failure reason. Falsy like the old None so every `is not True` /
    truthiness check downstream keeps behaving, but it carries the text."""
    def __new__(cls, blob, rc):
        line = ""
        for pat, cut in (('"error": "', '"'), ('"message": "', '"'),
                         ("error: ", "\n"), ("Error: ", "\n")):
            i = blob.find(pat)
            if i >= 0:
                line = blob[i + len(pat):].split(cut)[0][:160]
                break
        if not line:
            line = (blob.strip().split("\n") or [""])[-1][:160]
        return super().__new__(cls, f"rc={rc} {line}")
    def __bool__(self): return False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default=os.path.join(HERE, "fb_testset_v1.jsonl"))
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--filter", default="", help="substring match on kind/model")
    a = ap.parse_args()

    jobs = [json.loads(l) for l in open(a.set)]
    if a.filter:
        jobs = [j for j in jobs if a.filter in j["kind"] or a.filter in j.get("model","")]
    jobs = jobs * a.repeat
    print(f"[testset] {len(jobs)} jobs, parallel={a.parallel}, set={os.path.basename(a.set)}", flush=True)

    # VIDEO GETS ITS OWN WORKER, and that is not a reshape of the set.
    #
    # An LTX/H3 request is refused with `capacity: accept: cold_infeasible`
    # until the SDXL jobs holding the card drain, which is correct scheduler
    # behaviour and can take minutes. With one shared pool those waits sit on
    # worker slots and the whole run starves — measured, it stalled at 25/556.
    # Splitting the pools keeps the canonical set and its order intact while
    # letting images flow past a queued video job.
    vid   = [j for j in jobs if "frames" in j]
    still = [j for j in jobs if "frames" not in j]
    print(f"[testset]   {len(still)} image jobs on {a.parallel} workers, "
          f"{len(vid)} video jobs on 1", flush=True)

    res, lock = collections.Counter(), threading.Lock()
    fails = []
    def make_worker(queue):
        idx = [0]
        def worker():
            while True:
                with lock:
                    if idx[0] >= len(queue): return
                    i = idx[0]; idx[0] += 1
                run_one(queue[i])
        return worker, idx
    def run_one(j):
        r = run_job(j)
        with lock:
            # `r` is True (ok), False (NaN/degenerate) or a _why reason object.
            # Identity checks, not truthiness: _why is deliberately falsy so it
            # cannot be mistaken for a pass, which makes `r == False` unsafe.
            res["ok" if r is True else "NaN" if r is False else "err"] += 1
            if r is not True:
                fails.append((j.get("kind"), j.get("model"), j.get("width"),
                              j.get("height"),
                              "NaN/degenerate" if r is False else str(r)))
            done = sum(res.values())
            if done % 25 == 0:
                print(f"  {done}/{len(jobs)} {dict(res)}", flush=True)

    iw, _ = make_worker(still)
    vw, _ = make_worker(vid)
    ts = [threading.Thread(target=iw) for _ in range(a.parallel)]
    if vid: ts.append(threading.Thread(target=vw))
    [t.start() for t in ts]; [t.join() for t in ts]

    print(f"[testset] RESULT {dict(res)}", flush=True)
    for f in fails[:10]: print(f"  FAIL {f}", flush=True)
    sys.exit(0 if res["NaN"] == 0 and res["err"] == 0 else 1)

main()
