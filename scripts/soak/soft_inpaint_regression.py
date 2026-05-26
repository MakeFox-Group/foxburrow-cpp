#!/usr/bin/env python3
"""Soft-inpaint regression gate (PLAN.md §8 Q11 acceptance).

Submits the same inpaint request twice — once with binary mask blend
(soft_inpainting=0), once with Forge-style per-step latent_blend
(soft_inpainting=1) — and asserts:

  1. Both succeed (no error).
  2. Their outputs DIFFER (proves the soft path is actually engaged;
     a silent regression that ignored the flag would produce the same
     bytes either way).
  3. Each output md5 matches the golden recorded in
     evidence/soft_inpaint_baseline.json — i.e. byte-identical to the
     last release's output. First-ever run writes the golden; later
     runs verify against it.

PLAN.md Q11 originally framed the acceptance as "byte-similar to Forge".
Forge reference bytes aren't preserved on the bench fleet, so the
practical gate is byte-identical *to our prior release*. A future
change that shifts soft-inpaint output (kernel rewrite, formula
adjustment, …) re-runs this script with `--accept` to update the
golden after the operator has eyeballed the new output.

Pre-conditions
--------------
- foxburrowd running on $PORT (default 15888).
- An SDXL checkpoint named in MODEL is loaded.
- python3 with stdlib only.

Exit 0 on pass; non-zero on any failure (with details to stderr).
"""

from __future__ import annotations

import argparse, base64, hashlib, json, os, sys, time
import urllib.parse, urllib.request


REPO   = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GOLDEN = os.path.join(REPO, "docs", "redesign", "evidence", "soft_inpaint_baseline.json")

MODEL  = "xavier_v10"
SEED   = 1337
SIZE   = 512
STEPS  = 8
CFG    = 3.5
PROMPT = "a red fox sitting in grass, detailed fur"

# Two soft-inpaint parameter rows.
CASES = {
    "binary": dict(soft_inpainting=0),
    "soft":   dict(soft_inpainting=1,
                   soft_mask_blend_power=1.0,
                   soft_mask_blend_scale=1.0,
                   soft_inpaint_detail_preservation=4.0),
}


def md5(b: bytes) -> str: return hashlib.md5(b).hexdigest()


def post(base: str, path: str, params: dict, body: bytes = b"") -> bytes:
    qs = urllib.parse.urlencode(params)
    url = f"{base}{path}?{qs}"
    req = urllib.request.Request(url, data=body, method="POST")
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read()


def poll(base: str, jid: str, timeout_s: int = 180) -> str:
    deadline = time.time() + timeout_s
    last = ""
    while time.time() < deadline:
        with urllib.request.urlopen(f"{base}/jobs/{jid}", timeout=10) as r:
            d = json.loads(r.read())
        s = d.get("state", "?")
        last = s
        if s == "done":      return "done"
        if s == "failed":    raise RuntimeError(f"job {jid} failed: {d.get('error_message')}")
        if s == "cancelled": raise RuntimeError(f"job {jid} cancelled")
        time.sleep(0.2)
    raise TimeoutError(f"job {jid} stuck in {last} after {timeout_s}s")


def fetch_result(base: str, jid: str) -> bytes:
    with urllib.request.urlopen(f"{base}/jobs/{jid}/result", timeout=30) as r:
        return r.read()


def generate_input_and_mask(base: str) -> tuple[bytes, bytes]:
    """Produce a deterministic input image + a centred-square mask."""
    # Input: deterministic SDXL t2i so the regression isn't sensitive
    # to whatever happens to be on disk.
    p = dict(model=MODEL, prompt=PROMPT, seed=SEED,
             width=SIZE, height=SIZE, steps=STEPS, cfg=CFG)
    body = post(base, "/jobs/generate", p, b"")
    jid = json.loads(body)["job_id"]
    poll(base, jid)
    inp = fetch_result(base, jid)

    # Mask: an 8-bit single-channel PNG, 256-px white square in the
    # centre of SIZE×SIZE black background. Hand-rolled so the script
    # has no external deps.
    import zlib, struct
    w = h = SIZE
    pixels = bytearray()
    cx0, cx1 = (w - 256) // 2, (w + 256) // 2
    cy0, cy1 = (h - 256) // 2, (h + 256) // 2
    for y in range(h):
        row = bytearray([0])  # filter type 0
        for x in range(w):
            row.append(255 if cx0 <= x < cx1 and cy0 <= y < cy1 else 0)
        pixels.extend(row)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data))
                + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    sig  = b"\x89PNG\r\n\x1a\n"
    ihdr = chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
    idat = chunk(b"IDAT", zlib.compress(bytes(pixels), 9))
    iend = chunk(b"IEND", b"")
    return inp, sig + ihdr + idat + iend


def run_case(base: str, name: str, img: bytes, mask: bytes) -> str:
    extra = CASES[name]
    params = dict(model=MODEL, prompt=PROMPT, seed=SEED,
                  width=SIZE, height=SIZE, steps=STEPS, cfg=CFG,
                  denoising_strength=0.75,
                  inpaint_full_res=0, mask_blur=4, inpaint_fill=0,
                  mask_b64=base64.b64encode(mask).decode(),
                  **extra)
    body = post(base, "/jobs/img2img", params, img)
    jid = json.loads(body)["job_id"]
    poll(base, jid)
    return md5(fetch_result(base, jid))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.getenv("PORT", "15888")))
    ap.add_argument("--accept", action="store_true",
                    help="OVERWRITE evidence/soft_inpaint_baseline.json "
                         "with the current run's hashes. Use after an "
                         "intentional output change.")
    args = ap.parse_args()
    base = f"http://127.0.0.1:{args.port}/api/v1"

    img, mask = generate_input_and_mask(base)
    print(f"[soft-inpaint-regression] base image md5={md5(img)} mask md5={md5(mask)}",
          file=sys.stderr)

    observed = {name: run_case(base, name, img, mask) for name in CASES}
    print(json.dumps(observed, indent=2))

    if observed["binary"] == observed["soft"]:
        print("FAIL: soft-inpaint output equals binary-inpaint output — "
              "soft path is not engaged.", file=sys.stderr)
        return 2

    if args.accept or not os.path.exists(GOLDEN):
        os.makedirs(os.path.dirname(GOLDEN), exist_ok=True)
        with open(GOLDEN, "w") as f:
            json.dump({"version": 1, "golden": observed}, f, indent=2)
        print(f"[soft-inpaint-regression] wrote golden → {GOLDEN}", file=sys.stderr)
        return 0

    with open(GOLDEN) as f:
        golden = json.load(f)["golden"]
    diffs = [n for n in CASES if golden.get(n) != observed[n]]
    if diffs:
        print(f"FAIL: drift vs golden for {diffs}: "
              f"expected={ {n:golden.get(n) for n in diffs} } "
              f"observed={ {n:observed[n] for n in diffs} }",
              file=sys.stderr)
        return 3
    print("[soft-inpaint-regression] PASS — both cases byte-identical to golden",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
