#!/usr/bin/env python3
"""Drive a LoRA training job through the burrow's real protocol.

  pack   <image-dir> <out.fbds> [--reg <dir>]   build a dataset container from images + captions
  run    <dataset.fbds> <params.json> [--url ...] [--out result.safetensors]

A caption for image `x.png` is read from `x.txt` (one caption per line; several
lines are alternative captions); natural-language captions from
`x.natural.txt` the same way, and a timestep offset from `x.offset`. `run` uploads the dataset by content hash,
claims a `train` job over the WebSocket, prints progress events and saves the
result.
"""
import argparse
import asyncio
import hashlib
import json
import struct
import sys
import time
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from urllib.error import HTTPError

MAGIC = b"FBDS1\n"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def pack(image_dir: Path, out: Path, regularisation_dir: Path | None = None) -> str:
    from PIL import Image
    images, blob = [], bytearray()
    sources = [(path, False) for path in sorted(image_dir.iterdir())]
    if regularisation_dir:
        sources += [(path, True) for path in sorted(regularisation_dir.iterdir())]
    for path, regularisation in sources:
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        data = path.read_bytes()
        with Image.open(path) as picture:
            width, height = picture.size
            fmt = picture.format
        if fmt not in ("PNG", "JPEG", "BMP"):
            # The burrow decodes PNG/JPEG/BMP; re-encode anything else losslessly.
            import io
            buffer = io.BytesIO()
            Image.open(path).convert("RGB").save(buffer, format="PNG")
            data = buffer.getvalue()
        caption_file = path.with_suffix(".txt")
        captions = [line.strip() for line in caption_file.read_text().splitlines() if line.strip()] \
            if caption_file.exists() else [""]
        entry = {"offset": len(blob), "length": len(data), "width": width,
                 "height": height, "captions": captions}
        natural_file = path.with_suffix(".natural.txt")
        if natural_file.exists():
            entry["natural"] = [line.strip() for line in natural_file.read_text().splitlines() if line.strip()]
        offset_file = path.with_suffix(".offset")
        if offset_file.exists():
            entry["timestep_offset"] = float(offset_file.read_text().strip())
        if regularisation:
            entry["regularisation"] = True
        images.append(entry)
        blob.extend(data)
    if not images:
        raise SystemExit(f"no images in {image_dir}")
    manifest = json.dumps({"images": images}, separators=(",", ":")).encode()
    content = MAGIC + struct.pack("<Q", len(manifest)) + manifest + bytes(blob)
    out.write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    print(f"packed {len(images)} images, {len(content) / 1048576:.1f} MiB, sha256 {digest}")
    return digest


def upload(dataset: Path, http_base: str) -> str:
    content = dataset.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    try:
        with urlopen(Request(f"{http_base}/api/v1/datasets/{digest}"), timeout=30) as response:
            if json.loads(response.read().decode()).get("present"):
                print("upload: dataset already present")
                return digest
    except HTTPError as error:
        if error.code != 404:
            raise SystemExit(f"dataset query failed: {error.code} {error.read().decode()}")
    request = Request(f"{http_base}/api/v1/datasets/{digest}", data=content, method="PUT",
                      headers={"Content-Type": "application/octet-stream"})
    try:
        with urlopen(request, timeout=600) as response:
            print("upload:", response.status, response.read().decode())
    except HTTPError as error:
        raise SystemExit(f"upload failed: {error.code} {error.read().decode()}")
    except OSError as error:
        # A dataset that is already present is answered before the body is
        # read, which closes the connection under the upload. The claim that
        # follows is refused if the dataset really is missing.
        print(f"upload: connection closed early ({error}); assuming the dataset is already present")
    return digest


async def train(url: str, params: dict, out: Path, job_id: str, deadline_s: float) -> int:
    import websockets
    endpoint = urlparse(url)
    http_base = f"http://{endpoint.netloc}"
    req_id = "train-" + job_id
    started = time.monotonic()
    metadata = None
    async with websockets.connect(url, max_size=1024 * 1024 * 1024, close_timeout=2) as ws:
        await ws.send(json.dumps({"type": "subscribe", "topic": ["job:" + job_id]}))
        await ws.send(json.dumps({"type": "unsubscribe", "topic": "all"}))
        await ws.send(json.dumps({"type": "claim", "req_id": req_id, "job_id": job_id,
                                  "kind": "train", "params": params,
                                  "attempt_epoch": {"gen": 1, "seq": 1}, "payload_bytes": 0}))
        last_stage = None
        preview = None
        try:
            while True:
                frame = await asyncio.wait_for(ws.recv(), deadline_s - (time.monotonic() - started))
                elapsed = time.monotonic() - started
                if isinstance(frame, bytes):
                    if preview:
                        # The binary frame after a train_preview is that image.
                        directory = out.parent / (out.stem + "_previews")
                        directory.mkdir(parents=True, exist_ok=True)
                        (directory / preview["name"]).write_bytes(frame)
                        print(f"[{elapsed:8.1f}s] preview {preview['tag']} sample {preview['sample']} "
                              f"step {preview['step']} -> {directory / preview['name']}")
                        preview = None
                        continue
                    if not metadata:
                        raise SystemExit("binary frame without result metadata")
                    out.write_bytes(frame)
                    await ws.send(json.dumps({"type": "result_ack", "job_id": job_id,
                                              "result_token": metadata["result_token"]}))
                    print(f"[{elapsed:8.1f}s] result: {len(frame)} bytes -> {out}")
                    return 0
                event = json.loads(frame)
                kind = event.get("type")
                if kind in ("claim_error", "error"):
                    print(f"[{elapsed:8.1f}s] {kind}: {event.get('code')} {event.get('message')}")
                    return 2
                if str(event.get("job_id", "")) != job_id:
                    continue
                if kind == "claim_ok":
                    print(f"[{elapsed:8.1f}s] accepted")
                elif kind == "train_preview":
                    preview = event
                elif kind == "train_validation":
                    by_level = " ".join(f"{level:g}:{loss:.5f}" for level, loss
                                        in zip(event.get("levels", []), event.get("losses", [])))
                    print(f"[{elapsed:8.1f}s] validation {event.get('tag')} step {event.get('step')} "
                          f"images {event.get('images')} loss {event.get('loss'):.5f} ({by_level})")
                elif kind == "job_event":
                    stage = event.get("stage") or event.get("new_state")
                    progress = event.get("progress_pct")
                    line = f"{stage} {progress}%" if progress is not None else str(stage)
                    extra = {k: event[k] for k in ("step", "total_steps", "epoch", "loss_ema", "lr",
                                                   "samples_per_s") if k in event}
                    if line != last_stage or extra:
                        print(f"[{elapsed:8.1f}s] {line} {extra if extra else ''}")
                        last_stage = line
                elif kind == "result_ready":
                    if event.get("ok") is not True:
                        print(f"[{elapsed:8.1f}s] FAILED: {event.get('error', event.get('reason'))} "
                              f"class={event.get('error_class')}")
                        return 1
                    if event.get("transport") == "rest":
                        token = event["result_token"]
                        request = Request(f"{http_base}/api/v1/jobs/{job_id}/result?token={token}")
                        with urlopen(request, timeout=600) as response:
                            out.write_bytes(response.read())
                        await ws.send(json.dumps({"type": "result_ack", "job_id": job_id,
                                                  "result_token": token}))
                        print(f"[{elapsed:8.1f}s] result (rest) -> {out}")
                        return 0
                    metadata = event
        except BaseException:
            try:
                await asyncio.wait_for(ws.send(json.dumps(
                    {"type": "cancel", "job_id": job_id,
                     "attempt_epoch": {"gen": 1, "seq": 1}})), 2)
            except Exception:
                pass
            raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pack")
    p.add_argument("image_dir", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reg", type=Path, default=None, metavar="DIR",
                   help="regularisation (prior-preservation) images, captioned the same way")
    r = sub.add_parser("run")
    r.add_argument("dataset", type=Path)
    r.add_argument("params", type=Path)
    r.add_argument("--url", default="ws://127.0.0.1:15888/api/v1/ws")
    r.add_argument("--out", type=Path, default=Path("trained.safetensors"))
    r.add_argument("--job-id", default=None)
    r.add_argument("--deadline", type=float, default=6 * 3600)
    r.add_argument("--resume", default=None, metavar="JOB",
                   help="continue from the committed state of this job id")
    args = parser.parse_args()
    if args.command == "pack":
        pack(args.image_dir, args.out, args.reg)
        return 0
    endpoint = urlparse(args.url)
    digest = upload(args.dataset, f"http://{endpoint.netloc}")
    params = json.loads(args.params.read_text())
    params["dataset_sha256"] = digest
    if args.resume:
        params["resume"] = {"job": args.resume}
    job_id = args.job_id or f"train-{int(time.time())}"
    return asyncio.run(train(args.url, params, args.out, job_id, args.deadline))


if __name__ == "__main__":
    sys.exit(main())
