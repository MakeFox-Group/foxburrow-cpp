#!/usr/bin/env python3
"""Text EMBED jobs through a running burrow, against transformers' own model:
the burrow's planned path (its tokenizer, managed attention, resource plan) as
a client sees it.

    text_embed_check.py <foxburrow.ini> <reference model dir> [burrow model name] [least cosine]

Claims one `embed` job per test text over the burrow's websocket (params
`text` and `model`, no binary), the way the bot does, and compares each vector
with a reference computed on the CPU in fp32 by transformers the way
sentence-transformers and Arden's embedder pool Qwen3-Embedding: the text's
tokens, <|endoftext|> appended, the last token's last hidden state,
L2-normalised. Also checks the token count, the shape and the unit length.
The reference is the full-precision model; the burrow's may be its INT8
build (name it, and give the least cosine it must reach: 0.999 by default).
Needs `websockets`, `torch` and `transformers` (the vLLM venv has them).
"""

import asyncio
import configparser
import json
import sys
import time
import uuid
from pathlib import Path

import numpy
import torch
import websockets
from transformers import AutoModel, AutoTokenizer

END_TOKEN = 151643
MAX_TOKENS = 3072

TEXTS = [
    "Pepper chewed through my headphone cable again. Third time this month.",
    "The Professor explained tip 0 on long lenses: keep your distance, use a 300mm lens, shoot at dawn.",
    "Je suis allergique aux fruits de mer, s'il te plaît ne l'oublie pas.",
    "Мой день рождения 3 мая, запомни это.",
    "ok",
    # Past the 3,072-token cap: cut to 3,071 tokens and the end token.
    " ".join(f"word{i} fox burrow lantern" for i in range(1500)),
]


def reference(model, tokenizer, text):
    ids = tokenizer(text, add_special_tokens=False)["input_ids"][:MAX_TOKENS - 1] + [END_TOKEN]
    with torch.no_grad():
        hidden = model(input_ids=torch.tensor([ids])).last_hidden_state[0, -1].float()
    return (hidden / hidden.norm()).numpy(), len(ids)


async def claim(url, token, text, model):
    job_id = "textembedcheck-" + uuid.uuid4().hex[:12]
    async with websockets.connect(url, max_size=64 * 1024 * 1024,
                                  additional_headers={"Authorization": "Bearer " + token}) as ws:
        await ws.send(json.dumps({"type": "subscribe", "topic": ["job:" + job_id]}))
        await ws.send(json.dumps({"type": "unsubscribe", "topic": "all"}))
        await ws.send(json.dumps({"type": "claim", "req_id": uuid.uuid4().hex, "job_id": job_id, "kind": "embed",
                                  "params": {"text": text, "model": model}, "attempt_epoch": {"gen": 1, "seq": 1},
                                  "payload_bytes": 0}))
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
    ini, model_dir = sys.argv[1], Path(sys.argv[2])
    name = sys.argv[3] if len(sys.argv) > 3 else model_dir.name
    least = float(sys.argv[4]) if len(sys.argv) > 4 else 0.999
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.read(ini)
    port = cfg["server"].get("port", "15888")
    token = cfg["server"].get("api_token", "")
    url = f"ws://127.0.0.1:{port}/api/v1/ws"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModel.from_pretrained(model_dir, dtype=torch.float32).eval()
    ok = True
    for text in TEXTS:
        ref, ref_tokens = reference(model, tokenizer, text)
        t0 = time.time()
        meta, data = await claim(url, token, text, name)
        seconds = time.time() - t0
        described = meta.get("meta", {})
        ours = numpy.frombuffer(data, dtype=numpy.float32)
        pre = described.get("preprocessing", {})
        shape_ok = described.get("shape") == [ref.size] and ours.size == ref.size and described.get("dtype") == "f32"
        tokens_ok = pre.get("tokens") == ref_tokens
        cosine = float(numpy.dot(ours, ref)) if shape_ok else float("nan")
        length = float(numpy.linalg.norm(ours)) if shape_ok else float("nan")
        good = shape_ok and tokens_ok and numpy.isfinite(ours).all() and abs(length - 1) < 1e-3 and cosine > least
        ok = ok and good
        print(f"{'ok  ' if good else 'FAIL'} {ref_tokens:5d} tokens (burrow {pre.get('tokens')}, truncated "
              f"{pre.get('truncated')}) in {seconds:.2f} s: cosine to fp32 {cosine:.6f}, length {length:.6f}; "
              f"{text[:40]!r}", flush=True)
    print("all vectors match" if ok else "SOME VECTORS DIFFER")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    asyncio.run(main())
