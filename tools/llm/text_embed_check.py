#!/usr/bin/env python3
"""Text EMBED jobs through a running burrow, against transformers' own model:
the burrow's planned path (its tokenizer, managed attention, resource plan) as
a client sees it.

    text_embed_check.py <foxburrow.ini> <reference model dir> [burrow model name] [least cosine]
    text_embed_check.py --bench <foxburrow.ini> <burrow model name> <tokens per text> <texts per request>...

Claims one `embed` job per test text over the burrow's websocket (params
`text` and `model`, no binary), the way the bot does, and compares each vector
with a reference computed on the CPU in fp32 by transformers the way
sentence-transformers and Arden's embedder pool Qwen3-Embedding: the text's
tokens, <|endoftext|> appended, the last token's last hidden state,
L2-normalised. Also checks the token count, the shape and the unit length.
Then the same texts as one request's `texts` (one [N, width] result), and as
concurrent single-text requests (which the burrow may fuse into shared
forwards). The reference is the full-precision model; the burrow's may be its
INT8 build (name it, and give the least cosine it must reach: 0.999 by
default). Needs `websockets`, `torch` and `transformers` (the vLLM venv has
them).

--bench: requests of N texts of about the given tokens each, one after
another, for each N given; prints texts per second (the forwards' own shapes
and times are in the burrow's log, [text-embed]).

    text_embed_check.py --priority <foxburrow.ini> <busy model> <other model>

--priority: a long `texts` request on the busy model holds the card; ordinary
requests on the other model then wait behind it, and a `priority` request on
the busy model comes last. It must finish right after the long one, ahead of
every ordinary one.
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


async def claim(url, token, params):
    job_id = "textembedcheck-" + uuid.uuid4().hex[:12]
    async with websockets.connect(url, max_size=256 * 1024 * 1024,
                                  additional_headers={"Authorization": "Bearer " + token}) as ws:
        await ws.send(json.dumps({"type": "subscribe", "topic": ["job:" + job_id]}))
        await ws.send(json.dumps({"type": "unsubscribe", "topic": "all"}))
        meta = None
        claimed = False
        while not claimed:
            await ws.send(json.dumps({"type": "claim", "req_id": uuid.uuid4().hex, "job_id": job_id, "kind": "embed",
                                      "params": params, "attempt_epoch": {"gen": 1, "seq": 1},
                                      "payload_bytes": 0}))
            claimed = True
            while True:
                frame = await asyncio.wait_for(ws.recv(), 300)
                if isinstance(frame, bytes):
                    if not meta or not meta.get("ok"):
                        raise RuntimeError("binary result without a successful result_ready")
                    await ws.send(json.dumps({"type": "result_ack", "job_id": job_id,
                                              "result_token": meta["result_token"]}))
                    return meta, frame
                event = json.loads(frame)
                if event.get("type") in ("claim_error", "error", "submit_error"):
                    # (a full burrow: claimed again when it says to, as the bot does)
                    if event.get("code") == "wont_fit" and event.get("retry_after_ms"):
                        await asyncio.sleep(event["retry_after_ms"] / 1000)
                        claimed = False
                        break
                    raise RuntimeError(f"refused: {event}")
                if event.get("type") == "result_ready" and event.get("job_id") == job_id:
                    if not event.get("ok"):
                        raise RuntimeError(f"failed: {event.get('error') or event.get('reason')}")
                    meta = event


def judge(label, ours, ref, ref_tokens, pre, least, seconds):
    shape_ok = ours.size == ref.size
    cosine = float(numpy.dot(ours, ref)) if shape_ok else float("nan")
    length = float(numpy.linalg.norm(ours)) if shape_ok else float("nan")
    good = (shape_ok and pre.get("tokens") == ref_tokens and numpy.isfinite(ours).all() and abs(length - 1) < 1e-3
            and cosine > least)
    print(f"{'ok  ' if good else 'FAIL'} {label:8s} {ref_tokens:5d} tokens (burrow {pre.get('tokens')}, truncated "
          f"{pre.get('truncated')}) in {seconds:.2f} s: cosine to fp32 {cosine:.6f}, length {length:.6f}", flush=True)
    return good


def connection(ini):
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.read(ini)
    port = cfg["server"].get("port", "15888")
    return f"ws://127.0.0.1:{port}/api/v1/ws", cfg["server"].get("api_token", "")


async def bench(ini, name, tokens, counts):
    url, token = connection(ini)
    # ~1 token a word; numbered, so no two texts are the same
    words = max(1, tokens - 1)
    for count in counts:
        texts = [" ".join(f"w{i}x{j}" for j in range(words // 3 or 1)) for i in range(count)]
        t0 = time.time()
        meta, data = await claim(url, token, {"texts": texts, "model": name})
        seconds = time.time() - t0
        pre = meta.get("meta", {}).get("preprocessing", {})
        mean = sum(t["tokens"] for t in pre.get("texts", [])) / max(1, len(pre.get("texts", [])))
        print(f"{count:5d} texts of ~{mean:.0f} tokens: {seconds * 1000:8.1f} ms, {count / seconds:8.1f} texts/s, "
              f"{count * mean / seconds:9.0f} tokens/s", flush=True)


async def priority(ini, busy, other):
    url, token = connection(ini)
    finished = {}

    async def timed(label, params, delay):
        await asyncio.sleep(delay)
        await claim(url, token, params)
        finished[label] = time.time()

    long_texts = [" ".join(f"w{i}x{j} fox burrow lantern" for j in range(1500)) for i in range(12)]
    await claim(url, token, {"text": "warm", "model": busy})
    await claim(url, token, {"text": "warm", "model": other})
    await asyncio.gather(
        timed("long", {"texts": long_texts, "model": busy}, 0),
        *(timed(f"ordinary{i}", {"text": f"ordinary request {i}", "model": other}, 0.3) for i in range(3)),
        timed("priority", {"text": "Arden asks", "model": busy, "priority": True}, 0.6))
    order = sorted(finished, key=finished.get)
    start = min(finished.values())
    print("finish order: " + ", ".join(f"{label} {finished[label] - start:+.2f} s" for label in order))
    good = order[0] == "long" and order[1] == "priority"
    print("priority ran right after the running job" if good else "PRIORITY DID NOT RUN NEXT")
    sys.exit(0 if good else 1)


async def main():
    if sys.argv[1] == "--priority":
        await priority(sys.argv[2], sys.argv[3], sys.argv[4])
        return
    if sys.argv[1] == "--bench":
        await bench(sys.argv[2], sys.argv[3], int(sys.argv[4]), [int(n) for n in sys.argv[5:]])
        return
    ini, model_dir = sys.argv[1], Path(sys.argv[2])
    name = sys.argv[3] if len(sys.argv) > 3 else model_dir.name
    least = float(sys.argv[4]) if len(sys.argv) > 4 else 0.999
    url, token = connection(ini)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModel.from_pretrained(model_dir, dtype=torch.float32).eval()
    refs = [reference(model, tokenizer, text) for text in TEXTS]
    ok = True
    for text, (ref, ref_tokens) in zip(TEXTS, refs):
        t0 = time.time()
        meta, data = await claim(url, token, {"text": text, "model": name})
        described = meta.get("meta", {})
        ok &= described.get("shape") == [ref.size] and described.get("dtype") == "f32"
        ok &= judge("single", numpy.frombuffer(data, dtype=numpy.float32), ref, ref_tokens,
                    described.get("preprocessing", {}), least, time.time() - t0)
    # One request's `texts`: [N, width], each text's preprocessing in order.
    t0 = time.time()
    meta, data = await claim(url, token, {"texts": TEXTS, "model": name})
    seconds = time.time() - t0
    described = meta.get("meta", {})
    width = refs[0][0].size
    shape_ok = described.get("shape") == [len(TEXTS), width]
    ok &= shape_ok
    print(f"{'ok  ' if shape_ok else 'FAIL'} texts    shape {described.get('shape')}", flush=True)
    ours = numpy.frombuffer(data, dtype=numpy.float32).reshape(-1, width)
    for row, ((ref, ref_tokens), pre) in enumerate(zip(refs, described.get("preprocessing", {}).get("texts", []))):
        ok &= judge(f"texts[{row}]", ours[row], ref, ref_tokens, pre, least, seconds)
    # Concurrent single-text requests: fused when ready together.
    t0 = time.time()
    results = await asyncio.gather(*(claim(url, token, {"text": text, "model": name}) for text in TEXTS))
    seconds = time.time() - t0
    for row, ((meta, data), (ref, ref_tokens)) in enumerate(zip(results, refs)):
        ok &= judge(f"fused[{row}]", numpy.frombuffer(data, dtype=numpy.float32), ref, ref_tokens,
                    meta.get("meta", {}).get("preprocessing", {}), least, seconds)
    print("all vectors match" if ok else "SOME VECTORS DIFFER")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    asyncio.run(main())
