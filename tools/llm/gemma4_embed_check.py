#!/usr/bin/env python3
"""EMBED jobs through a running burrow, against transformers' own tower (the
references gemma4_vision_reference.py wrote): the burrow's planned encode path
(managed attention, its own resource plan) as a client sees it.

    gemma4_embed_check.py <foxburrow.ini> <reference dir>

Claims one `embed` job per reference image over the burrow's websocket, the
way the bot does, and compares each encoding with the fp32 reference beside
the reference's own bf16 error. Needs the `websockets` package (the vLLM venv
has it).
"""

import asyncio
import configparser
import json
import sys
import time
import uuid
from pathlib import Path

import numpy
import websockets


def bf16_to_f32(data):
    raw = numpy.frombuffer(data, dtype=numpy.uint16).astype(numpy.uint32) << 16
    return raw.view(numpy.float32)


def relative(a, ref):
    return float(numpy.linalg.norm(a - ref) / numpy.linalg.norm(ref))


async def claim(url, token, image):
    job_id = "embedcheck-" + uuid.uuid4().hex[:12]
    async with websockets.connect(url, max_size=64 * 1024 * 1024,
                                  additional_headers={"Authorization": "Bearer " + token}) as ws:
        await ws.send(json.dumps({"type": "subscribe", "topic": ["job:" + job_id]}))
        await ws.send(json.dumps({"type": "unsubscribe", "topic": "all"}))
        await ws.send(json.dumps({"type": "claim", "req_id": uuid.uuid4().hex, "job_id": job_id, "kind": "embed",
                                  "params": {"max_soft_tokens": 1120}, "attempt_epoch": {"gen": 1, "seq": 1},
                                  "payload_bytes": len(image)}))
        await ws.send(image)
        meta = None
        while True:
            frame = await asyncio.wait_for(ws.recv(), 300)
            if isinstance(frame, bytes):
                if not meta or not meta.get("ok"):
                    raise RuntimeError("binary result without a successful result_ready")
                await ws.send(json.dumps({"type": "result_ack", "job_id": job_id, "result_token": meta["result_token"]}))
                return meta, frame
            event = json.loads(frame)
            if event.get("type") in ("claim_error", "error", "submit_error"):
                raise RuntimeError(f"refused: {event}")
            if event.get("type") == "result_ready" and event.get("job_id") == job_id:
                if not event.get("ok"):
                    raise RuntimeError(f"failed: {event.get('error') or event.get('reason')}")
                meta = event


async def main():
    ini, refs = sys.argv[1], Path(sys.argv[2])
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.read(ini)
    port = cfg["server"].get("port", "15888")
    token = cfg["server"].get("api_token", "")
    url = f"ws://127.0.0.1:{port}/api/v1/ws"
    ok, n = True, 0
    while (refs / f"{n}.json").exists():
        info = json.loads((refs / f"{n}.json").read_text())
        image = Path(info["image"]).read_bytes()
        t0 = time.time()
        meta, data = await claim(url, token, image)
        seconds = time.time() - t0
        described = meta.get("meta", {})
        tokens = info["tokens"]
        shape_ok = described.get("shape") == [tokens, 1152] and len(data) == tokens * 1152 * 2
        ref32 = numpy.fromfile(refs / f"{n}.ref32.f32", dtype=numpy.float32)
        ref16 = numpy.fromfile(refs / f"{n}.ref16.f32", dtype=numpy.float32)
        ours = bf16_to_f32(data) if shape_ok else None
        ours_rel = relative(ours, ref32) if shape_ok else float("nan")
        hf_rel = relative(ref16, ref32)
        good = shape_ok and numpy.isfinite(ours).all() and ours_rel <= 2 * hf_rel + 1e-3
        ok = ok and good
        print(f"{'ok  ' if good else 'FAIL'} {Path(info['image']).name}: {tokens} tokens in {seconds:.2f} s; "
              f"burrow {ours_rel:.4f}, HF bf16 {hf_rel:.4f}; encoder {str(described.get('encoder'))[:16]}...", flush=True)
        n += 1
    if n == 0:
        print(f"no references in {refs}")
        ok = False
    print("all encodings match" if ok else "SOME ENCODINGS DIFFER")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    asyncio.run(main())
