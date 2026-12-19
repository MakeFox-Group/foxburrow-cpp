#!/usr/bin/env python3
"""Generate images through the burrow's claim protocol and save them with captions.

Input: a JSON-lines file, one object per image:
  {"name": "img001", "caption": "text saved beside the image", ...generate params...}
Every other key is sent as a generate parameter (model, prompt, negative_prompt,
width, height, steps, cfg, sampler, seed, ...). Output: <out>/<name>.png and
<out>/<name>.txt. Used to build training datasets and to render comparison
images for trained adapters.
"""
import argparse
import asyncio
import json
import sys
import re
import time
from pathlib import Path


async def generate(url: str, job: dict, out: Path, deadline_s: float) -> bool:
    import websockets
    name = job["name"]
    params = {k: v for k, v in job.items() if k not in ("name", "caption")}
    # (a claim's job id is letters, digits and -_.: up to 64: the name is folded into that)
    job_id = f"gen-{re.sub(r'[^A-Za-z0-9._:-]', '_', name)[:40]}-{int(time.time() * 1000)}"
    req_id = "req-" + job_id
    started = time.monotonic()
    metadata = None
    async with websockets.connect(url, max_size=512 * 1024 * 1024, close_timeout=2) as ws:
        await ws.send(json.dumps({"type": "subscribe", "topic": ["job:" + job_id]}))
        await ws.send(json.dumps({"type": "unsubscribe", "topic": "all"}))
        await ws.send(json.dumps({"type": "claim", "req_id": req_id, "job_id": job_id,
                                  "kind": "generate", "params": params,
                                  "attempt_epoch": {"gen": 1, "seq": 1}, "payload_bytes": 0}))
        while True:
            frame = await asyncio.wait_for(ws.recv(), deadline_s - (time.monotonic() - started))
            if isinstance(frame, bytes):
                (out / f"{name}.png").write_bytes(frame)
                if "caption" in job:
                    (out / f"{name}.txt").write_text(job["caption"] + "\n")
                await ws.send(json.dumps({"type": "result_ack", "job_id": job_id,
                                          "result_token": metadata["result_token"]}))
                print(f"{name}: ok {time.monotonic() - started:.1f}s", flush=True)
                return True
            event = json.loads(frame)
            kind = event.get("type")
            if kind in ("claim_error", "error"):
                if event.get("code") in ("wont_fit", "cold_model"):
                    return False   # caller retries
                print(f"{name}: {kind} {event.get('code')} {event.get('message')}", flush=True)
                raise SystemExit(2)
            if str(event.get("job_id", "")) != job_id:
                continue
            if kind == "result_ready":
                if event.get("ok") is not True:
                    print(f"{name}: FAILED {event.get('error', event.get('reason'))}", flush=True)
                    return False
                metadata = event


async def main_async(args) -> int:
    jobs = [json.loads(line) for line in args.jobs.read_text().splitlines() if line.strip()]
    args.out.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(args.parallel)
    failures = 0

    async def one(job):
        nonlocal failures
        if (args.out / f"{job['name']}.png").exists():
            return
        async with semaphore:
            for attempt in range(40):
                try:
                    if await generate(args.url, job, args.out, args.deadline):
                        return
                except (OSError, asyncio.TimeoutError) as error:
                    print(f"{job['name']}: {type(error).__name__} {error}", flush=True)
                await asyncio.sleep(5)
            failures += 1

    await asyncio.gather(*(one(job) for job in jobs))
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("jobs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--url", default="ws://127.0.0.1:15888/api/v1/ws")
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument("--deadline", type=float, default=900)
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
