#!/usr/bin/env python3
"""Run the frozen workload through the local burrow's claim protocol."""
import argparse
import math
import hashlib
import asyncio
import collections
import configparser
import io
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import struct
import sys
from fractions import Fraction
import tempfile
import threading
import time
import uuid
import zlib

import daemon_log   # the engine log across its segments (this directory)
from urllib.parse import urlparse
from urllib.request import urlopen

import websockets

HERE = Path(__file__).resolve().parent
_fixtures, _fixture_lock = {}, threading.Lock()
FIXTURE_DIR = None
RESULT_DIR = None
TRIPWIRE = re.compile(
    r"\[nan-retry\]|(?:mean|std|min|max)\s*[:=]\s*[-+]?nan\b|"
    r"NaN (?:decode|latent)|degenerate latent|ILLEGAL GRANULE TRANSITION|"
    r"MemUnmap FAILED|illegal memory access|device-side assert|"
    r"(?:CUBLAS|CUDNN)_STATUS_(?:INTERNAL_ERROR|ALLOC_FAILED)|"
    r"CUDA error: unknown error|\[fb-ring\].*ENTRY EXHAUSTED|"
    r"\[execution-plan\].*requested=|stage allocation refused by the execution plan|"
    r"workspace is absent from committed stage plan", re.IGNORECASE)

def fixture(w, h, image_format="png"):
    key = (int(w), int(h), image_format)
    with _fixture_lock:
        if key in _fixtures: return _fixtures[key]
    import numpy as np
    from PIL import Image
    w, h, image_format = key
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
    pixels = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    picture = Image.fromarray(pixels)
    suffix = ("jpg" if image_format.startswith("jpeg") else
              "bmp" if image_format.startswith("bmp") else
              "tga" if image_format.startswith("tga") else
              "pnm" if image_format in ("ppm", "pgm", "pgm16") else
              "gif" if image_format.startswith("gif") else
              "psd" if image_format.startswith("psd") else
              "hdr" if image_format.startswith("hdr") else
              "pic" if image_format.startswith("pic") else "png")
    path = os.path.join(FIXTURE_DIR, f"fb_testset_fixture_{w}x{h}_{image_format}.{suffix}")
    if image_format == "png-adam7":
        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        scanlines = bytearray()
        for x, y, dx, dy in ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8),
                              (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)):
            if x >= w or y >= h:
                continue
            for row in pixels[y::dy, x::dx]:
                scanlines.extend(b"\0" + row.tobytes())
        Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" +
            chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 1)) +
            chunk(b"IDAT", zlib.compress(scanlines)) + chunk(b"IEND", b""))
    elif image_format in ("png", "png-gray", "png-rgba", "png-palette", "png16"):
        if image_format == "png-gray": picture = picture.convert("L")
        elif image_format == "png-rgba": picture = picture.convert("RGBA")
        elif image_format == "png-palette": picture = picture.quantize(colors=64)
        elif image_format == "png16": picture = Image.fromarray(pixels[..., 0].astype(np.uint16) * 257)
        picture.save(path, format="PNG")
    elif image_format in ("jpeg", "jpeg-progressive", "jpeg-cmyk"):
        if image_format == "jpeg-cmyk": picture = picture.convert("CMYK")
        picture.save(path, format="JPEG", quality=90, progressive=image_format == "jpeg-progressive")
    elif image_format in ("bmp", "bmp-palette", "bmp-rgba"):
        if image_format == "bmp-palette": picture = picture.quantize(colors=64)
        elif image_format == "bmp-rgba": picture = picture.convert("RGBA")
        picture.save(path, format="BMP")
    elif image_format in ("tga", "tga-rle", "tga-palette"):
        if image_format == "tga-palette": picture = picture.quantize(colors=64)
        picture.save(path, format="TGA", compression="tga_rle" if image_format == "tga-rle" else None)
    elif image_format in ("ppm", "pgm"):
        if image_format == "pgm": picture = picture.convert("L")
        picture.save(path, format="PPM")
    elif image_format == "pgm16":
        samples = (pixels[..., 0].astype(np.uint16) * 257).astype(">u2")
        Path(path).write_bytes(f"P5\n{w} {h}\n65535\n".encode("ascii") + samples.tobytes())
    elif image_format in ("gif", "gif-transparent"):
        picture = picture.quantize(colors=64)
        picture.save(path, format="GIF", **({"transparency": 0} if image_format == "gif-transparent" else {}))
    elif image_format in ("psd", "psd16", "psd-rle"):
        depth = 16 if image_format == "psd16" else 8
        header = b"8BPS" + struct.pack(">H6sHIIHH", 1, bytes(6), 3, h, w, depth, 3) + bytes(12)
        if image_format == "psd-rle":
            rows = []
            for channel in range(3):
                for row in pixels[..., channel]:
                    encoded = bytearray()
                    for start in range(0, w, 128):
                        block = row[start:start + 128].tobytes()
                        encoded.extend(bytes([len(block) - 1]) + block)
                    rows.append(bytes(encoded))
            payload = struct.pack(">H", 1) + b"".join(struct.pack(">H", len(row)) for row in rows) + b"".join(rows)
        else:
            samples = (pixels.astype(np.uint16) * 257).astype(">u2") if depth == 16 else pixels
            payload = bytes(2) + b"".join(samples[..., channel].tobytes() for channel in range(3))
        Path(path).write_bytes(header + payload)
    elif image_format in ("hdr-flat", "hdr-rle"):
        # RGBE with a shared exponent encodes deterministic nonnegative input.
        # Byte mantissas represent values below 1; native HDR gamma is exercised.
        rgbe = np.concatenate((pixels, np.full((h, w, 1), 128, dtype=np.uint8)), axis=2)
        # First flat pixel must not resemble the native RLE marker.
        rgbe[0, 0, :3] = (128, 64, 32)
        header = f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n".encode("ascii")
        if image_format == "hdr-rle":
            if not 8 <= w < 32768: raise ValueError("HDR RLE fixture width outside native range")
            payload = bytearray()
            for row in rgbe:
                payload.extend(bytes((2, 2, w >> 8, w & 255)))
                for channel in range(4):
                    for start in range(0, w, 128):
                        block = row[start:start + 128, channel].tobytes()
                        payload.extend(bytes([len(block)]) + block)
        else:
            payload = rgbe.tobytes()
        Path(path).write_bytes(header + payload)
    elif image_format in ("pic", "pic-rgba"):
        header = bytearray(104)
        header[:4] = b"\x53\x80\xf6\x34"
        header[88:92] = b"PICT"
        header[92:96] = struct.pack(">HH", w, h)
        rgba = image_format == "pic-rgba"
        samples = np.concatenate((pixels, np.full((h, w, 1), 255, dtype=np.uint8)), axis=2) if rgba else pixels
        packet = bytes((0, 8, 0, 0xf0 if rgba else 0xe0))
        Path(path).write_bytes(header + packet + samples.tobytes())
    else:
        raise ValueError("unsupported input fixture format: " + image_format)
    with _fixture_lock:
        _fixtures[key] = path
    return path


def validate_tag_result(result, job):
    if not isinstance(result, dict) or not isinstance(result.get("tags"), list):
        raise ValueError("tagger result has no tag array")
    tags = result["tags"]
    if result.get("count") != len(tags) or len(tags) > int(job.get("top_k", 250)):
        raise ValueError("tagger result count differs from requested limit")
    if job.get("model") and result.get("model") != job["model"]:
        raise ValueError("tagger result belongs to another model")
    previous = float("inf")
    for tag in tags:
        if not isinstance(tag, dict) or not isinstance(tag.get("tag"), str) or not tag["tag"]:
            raise ValueError("tagger returned an invalid label")
        score = tag.get("score")
        if not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("tagger returned an invalid confidence")
        if score > previous or score < float(job.get("threshold", 0.2)):
            raise ValueError("tagger confidences violate threshold or ordering")
        previous = score
    if float(job.get("threshold", 0.2)) == 0 and not tags:
        raise ValueError("tagger returned no scores at zero threshold")


def save_result(job_id, payload, content_type):
    suffix = ".png" if content_type == "image/png" else ".mp4" if content_type == "video/mp4" else ".json" if content_type == "application/json" else ".bin"
    target = RESULT_DIR / (job_id + suffix)
    target.write_bytes(payload)
    return {"artifact": str(target), "sha256": hashlib.sha256(payload).hexdigest()}


def validate_video_result(path, job, timeout):
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-count_frames", "-show_entries",
        "stream=codec_type,width,height,nb_read_frames,r_frame_rate,sample_rate,channels",
        "-of", "json", str(path)], capture_output=True, text=True, timeout=timeout)
    if probe.returncode or probe.stderr.strip():
        raise ValueError("video decode failed: " + probe.stderr.strip()[:1000])
    streams = json.loads(probe.stdout).get("streams", [])
    video = [stream for stream in streams if stream.get("codec_type") == "video"]
    if len(video) != 1:
        raise ValueError("result does not contain exactly one video stream")
    stream = video[0]
    if (stream.get("width"), stream.get("height")) != (job["width"], job["height"]):
        raise ValueError("video dimensions differ from the request")
    if int(stream.get("nb_read_frames", 0)) != job["frames"]:
        raise ValueError("decoded video frame count differs from the request")
    if Fraction(stream["r_frame_rate"]) != Fraction(str(job.get("fps", 24))):
        raise ValueError("video frame rate differs from the request")
    if job.get("_audio_sample_rate"):
        audio = [entry for entry in streams if entry.get("codec_type") == "audio"]
        if len(audio) != 1 or int(audio[0].get("sample_rate", 0)) != job["_audio_sample_rate"]:
            raise ValueError("video audio stream or sample rate differs from the request")
        if audio[0].get("channels") != job.get("_audio_channels", 2):
            raise ValueError("video audio channel count differs from the request")
    return {"decoded_streams": streams}


def validate_binary_result(job, job_id, frame, content_type, deadline):
    # Decoding and artifact writes must not block other clients receiving
    # results or issuing work on the shared event loop.
    artifact = save_result(job_id, frame, content_type)
    if content_type.startswith("image/"):
        from PIL import Image
        with Image.open(io.BytesIO(frame)) as image:
            image.load()
            if image.width == 0 or image.height == 0:
                raise ValueError("empty decoded image")
            if job["kind"] in ("generate", "img2img"):
                expected_size = (job.get("_output_width", job["width"]),
                                 job.get("_output_height", job["height"]))
                if float(job.get("hires_upscale", 1)) > 1.001 and (
                        "_output_width" not in job or "_output_height" not in job):
                    raise ValueError("hires fixture must declare expected output dimensions")
                if image.size != expected_size:
                    raise ValueError("generated image dimensions differ from the request")
                if all(low == high for low, high in image.convert("RGB").getextrema()):
                    raise ValueError("generated image is uniform; output correctness failed")
    if job["kind"] == "tag":
        validate_tag_result(json.loads(frame), job)
    if content_type == "video/mp4":
        artifact.update(validate_video_result(artifact["artifact"], job,
                                              max(0.1, deadline - time.monotonic())))
    return artifact


def run_job_prefix(run_id):
    """Every job id of the run starts with this (and no other run's does)."""
    return f"testset-{run_id}-"


def run_job_id(run_id, i):
    return run_job_prefix(run_id) + str(i)


def job_mention(job_id):
    """Matches the job's id and not a longer one it prefixes (job 1 is not job 10)."""
    return re.compile(re.escape(job_id) + r"(?!\d)")


def validate_inline_result(job, job_id, result):
    if job["kind"] == "tag":
        validate_tag_result(result, job)
    return save_result(job_id, json.dumps(result).encode(), "application/json")


async def attempt(job, url, job_id, req_id, deadline, payload, on_accepted=None):
    params = {k: v for k, v in job.items() if k != "kind" and not k.startswith("_")}
    epoch_gen, epoch_seq = int(job.get("_attempt_gen", 1)), int(job.get("_attempt_seq", 1))
    stages, events, stage_timings, accepted, metadata = [], [], [], False, None
    async with websockets.connect(url, max_size=512 * 1024 * 1024,
                                  open_timeout=max(0.1, deadline - time.monotonic()),
                                  close_timeout=2) as ws:
        await ws.send(json.dumps({"type": "subscribe", "topic": ["job:" + job_id]}))
        await ws.send(json.dumps({"type": "unsubscribe", "topic": "all"}))
        await ws.send(json.dumps({
            "type": "claim", "req_id": req_id, "job_id": job_id,
            "kind": job["kind"], "params": params,
            "attempt_epoch": {"gen": epoch_gen, "seq": epoch_seq},
            "payload_bytes": len(payload)}))
        if payload:
            await ws.send(payload)
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("job deadline exceeded")
                frame = await asyncio.wait_for(ws.recv(), remaining)
                received_ns = time.monotonic_ns()
                if isinstance(frame, bytes):
                    if metadata is None or metadata.get("ok") is not True:
                        raise ValueError("binary result without successful metadata")
                    if len(frame) == 0 or len(frame) != metadata.get("bytes"):
                        raise ValueError("binary result size mismatch")
                    content_type = metadata.get("content_type", "")
                    artifact = await asyncio.to_thread(
                        validate_binary_result, job, job_id, frame, content_type, deadline)
                    await ws.send(json.dumps({
                        "type": "result_ack", "job_id": job_id,
                        "result_token": metadata["result_token"]}))
                    return {"status": "ok", "bytes": len(frame), "stages": stages,
                            "events": events, "stage_timings": stage_timings,
                            "result_received_ns": received_ns, **artifact}
                event = json.loads(frame)
                kind = event.get("type")
                if kind in ("claim_error", "error"):
                    if event.get("req_id") not in (None, "", req_id):
                        continue
                    return {"status": "error", "accepted": accepted,
                            "error": event.get("message", event.get("code", "protocol error")),
                            "code": event.get("code"), "stages": stages,
                            "stage_timings": stage_timings,
                            "retry_after_ms": event.get("retry_after_ms", 1000)}
                if str(event.get("job_id", "")) != job_id:
                    continue
                if kind == "claim_ok":
                    accepted = True
                    if on_accepted is not None:
                        await on_accepted()
                elif kind == "job_event":
                    events.append({"recv_monotonic_ns": time.monotonic_ns(), **event})
                    stage = event.get("stage_kind") or event.get("stage")
                    if stage:
                        stages.append(stage)
                elif kind == "stage_timing":
                    stage_timings.append({"recv_monotonic_ns": time.monotonic_ns(), **event})
                elif kind == "result_ready":
                    if event.get("req_id") != req_id:
                        raise ValueError("result belongs to another request")
                    if event.get("epoch_gen") != epoch_gen or event.get("epoch_seq") != epoch_seq:
                        raise ValueError("result belongs to another attempt")
                    if event.get("ok") is not True:
                        return {"status": "error", "accepted": True,
                                "error": event.get("error", event.get("reason", "job failed")),
                                "error_class": event.get("error_class"),
                                "error_reason": event.get("error_reason"), "stages": stages}
                    if event.get("result") is not None:
                        artifact = await asyncio.to_thread(
                            validate_inline_result, job, job_id, event["result"])
                        await ws.send(json.dumps({
                            "type": "result_ack", "job_id": job_id,
                            "result_token": event["result_token"]}))
                        return {"status": "ok", "stages": stages, "events": events,
                                "stage_timings": stage_timings,
                                "result_received_ns": received_ns, **artifact}
                    if event.get("transport") == "rest":
                        raise ValueError("unexpected REST handoff without negotiation")
                    metadata = event
        except BaseException:
            # Only this run's stable claim ID is cancelled. Never resubmit a
            # timed-out accepted job and disguise the lost attempt as success.
            try:
                await asyncio.wait_for(ws.send(json.dumps(
                    {"type": "cancel", "job_id": job_id,
                     "attempt_epoch": {"gen": epoch_gen, "seq": epoch_seq}})), 2)
            except Exception:
                pass
            raise


async def run_job(job, url, job_id, deadline_s, on_accepted=None):
    payload = b""
    if job.get("_input_file"):
        if job["kind"] == "generate":
            raise ValueError("input attachments require kind=img2img; generate ignores them")
        payload = Path(job["_input_file"]).read_bytes()
    elif job["kind"] in ("upscale", "bgremove", "img2img", "tag", "caption", "embed") and not (
            job["kind"] == "embed" and ("text" in job or "texts" in job)):   # (a text embed takes no attachment)
        path = fixture(job.get("_input_width", job.get("width", 1024)),
                       job.get("_input_height", job.get("height", 1024)),
                       job.get("_input_format", "png"))
        payload = Path(path).read_bytes()
    # Synthetic input construction is client setup, not burrow execution.
    started_ns = time.monotonic_ns()
    start = started_ns / 1e9
    deadline = start + deadline_s
    refused = 0
    while True:
        req_id = uuid.uuid4().hex
        result = await asyncio.wait_for(
            attempt(job, url, job_id, req_id, deadline, payload, on_accepted),
            max(0.1, deadline - time.monotonic()))
        # A readiness refusal before acceptance is queueing. Any execution
        # failure, including capacity, is a defect even if a retry could pass.
        retryable = result.get("code") in (
            "cold_model", "cold_infeasible", "capacity", "wont_fit", "draining")
        if result["status"] == "ok" or result.get("accepted") or not retryable:
            return {**result, "wall_s": round(time.monotonic() - start, 3),
                    "request_started_ns": started_ns,
                    "input_bytes": len(payload), "input_sha256": hashlib.sha256(payload).hexdigest(),
                    "readiness_refusals": refused}
        refused += 1
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("readiness deadline exceeded")
        await asyncio.sleep(min(remaining, max(
            0.01, float(result.get("retry_after_ms", 1000)) / 1000)))


async def run(jobs, cfg, output, run_id, status_records=None, host_records=None):
    results = [None] * len(jobs)
    error_limit = cfg.getint("max_errors", fallback=0)
    model_error_limit = cfg.getint("max_errors_per_model", fallback=0)
    model_failures = {}
    error_count = 0
    entries = list(enumerate(jobs))
    # Exercise an early representative of each requested model without
    # altering fixtures, their stable indexes, or the remaining workload.
    first = []
    for model in cfg.get("first_models", "").split(","):
        model = model.strip()
        if not model:
            continue
        for position, entry in enumerate(entries):
            if entry[1].get("model") == model:
                first.append(entries.pop(position))
                break
    entries = first + entries
    still = [(i, j) for i, j in entries if "frames" not in j]
    video = [(i, j) for i, j in entries if "frames" in j]
    queues = [asyncio.Queue(), asyncio.Queue()]
    for queue, entries in zip(queues, (still, video)):
        for entry in entries:
            queue.put_nowait(entry)

    async def worker(queue):
        nonlocal error_count
        while not queue.empty() and not stopped.is_set():
            i, job = queue.get_nowait()
            job_id = run_job_id(run_id, i)
            model = job.get("model")
            cancelled = False
            failed = model_failures.get(model, []) if model else []
            if model_error_limit and len(failed) >= model_error_limit:
                result = {"status": "not_run", "accepted": False,
                          "error": "diagnostic accepted-failure limit reached for this model before submission",
                          "blocked_by_jobs": list(failed)}
            else:
                try:
                    result = await run_job(job, cfg["url"], job_id,
                                           cfg.getfloat("job_deadline_s"))
                except asyncio.CancelledError:
                    result = {"status": "interrupted", "error": "whole-run deadline or stop request"}
                    cancelled = True
                except Exception as exc:
                    # (a receive cancelled inside a fragmented message ends in the websocket library's own
                    # assertion, not CancelledError: under the whole-run stop that is the stop, not the job)
                    if asyncio.current_task().cancelling():
                        result = {"status": "interrupted",
                                  "error": f"whole-run deadline or stop request ({type(exc).__name__}: {exc})"}
                        cancelled = True
                    else:
                        result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            result.update(index=i, job_id=job_id, kind=job["kind"], model=job.get("model"),
                          case=job.get("_case"), assertions={k: v for k, v in job.items()
                                                           if k.startswith("_")})
            results[i] = result
            with output.open("a") as stream:
                stream.write(json.dumps(result) + "\n")
            done = sum(r is not None for r in results)
            print(f"[testset] {done}/{len(jobs)} {job_id} {result['status']}", flush=True)
            if result["status"] == "error":
                error_count += 1
                if model and result.get("accepted") is True:
                    model_failures.setdefault(model, []).append(job_id)
                if error_limit and error_count >= error_limit:
                    print(f"[testset] stopping after {error_count} errors", flush=True)
                    stopped.set()
            queue.task_done()
            if cancelled:
                return

    stopped = asyncio.Event()
    tasks = [asyncio.create_task(worker(queues[0]))
             for _ in range(cfg.getint("image_workers"))]
    if video:
        tasks += [asyncio.create_task(worker(queues[1]))
                  for _ in range(cfg.getint("video_workers"))]
    async def capture_status():
        try:
            async with websockets.connect(cfg["url"], max_size=64 * 1024 * 1024,
                                          close_timeout=2) as ws:
                await ws.send(json.dumps({"type": "subscribe", "topic": ["status"]}))
                await ws.send(json.dumps({"type": "unsubscribe", "topic": "all"}))
                while not stopped.is_set():
                    try:
                        frame = await asyncio.wait_for(ws.recv(), 1.0)
                    except asyncio.TimeoutError:
                        continue
                    if isinstance(frame, bytes):
                        continue
                    event = json.loads(frame)
                    if event.get("type") == "status_update":
                        status_records.append(
                            {"recv_monotonic_ns": time.monotonic_ns(), **event})
        except asyncio.CancelledError:
            raise

    async def capture_host_capacity():
        endpoint = urlparse(cfg["url"])
        host_url = "http://" + endpoint.netloc + "/api/v1/host_cache"
        def snapshot():
            with urlopen(host_url, timeout=5) as response:
                return json.load(response)
        while not stopped.is_set():
            try:
                value = await asyncio.to_thread(snapshot)
                host_records.append({"recv_monotonic_ns": time.monotonic_ns(), **value})
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                host_records.append({"error": str(exc)})
            try:
                await asyncio.wait_for(stopped.wait(), cfg.getfloat("host_sample_interval_s", 1.0))
            except asyncio.TimeoutError:
                pass

    host_task = (asyncio.create_task(capture_host_capacity())
                 if host_records is not None and cfg.getboolean("assert_host_capacity", False) else None)
    status_task = (asyncio.create_task(capture_status())
                   if status_records is not None else None)
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stopped.set)
    completion = asyncio.gather(*tasks)
    stop_wait = asyncio.create_task(stopped.wait())
    try:
        finished, _ = await asyncio.wait(
            (completion, stop_wait), timeout=cfg.getfloat("run_deadline_s"),
            return_when=asyncio.FIRST_COMPLETED)
        if completion not in finished:
            for task in tasks:
                task.cancel()
        await completion
    finally:
        stopped.set()
        stop_wait.cancel()
        await asyncio.gather(stop_wait, return_exceptions=True)
        for observer in (status_task, host_task):
            if observer is not None:
                observer.cancel()
                await asyncio.gather(observer, return_exceptions=True)
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(sig)
    # Never call unsubmitted fixtures failed executions or silently omit them.
    for i, result in enumerate(results):
        if result is not None:
            continue
        result = {"status": "not_run", "index": i,
                  "job_id": run_job_id(run_id, i), "kind": jobs[i]["kind"],
                  "model": jobs[i].get("model"),
                  "error": "whole-run deadline or stop request before submission"}
        results[i] = result
        with output.open("a") as stream:
            stream.write(json.dumps(result) + "\n")
    return results


def main():
    global FIXTURE_DIR, RESULT_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=HERE / "testset.ini")
    args = parser.parse_args()
    config = configparser.ConfigParser(interpolation=None)
    if not config.read(args.config):
        parser.error("test configuration does not exist")
    cfg = config["testset"]
    sdxl_models = {name.strip() for name in cfg.get("sdxl_models", "").split(",")
                   if name.strip()}
    if (any(cfg.getfloat(key, fallback=0) > 0 for key in
            ("min_sdxl_stage_concurrency", "min_sdxl_denoise_concurrency",
             "max_sdxl_seconds_per_image")) and not sdxl_models):
        raise ValueError("SDXL stage/performance assertions require INI sdxl_models")
    endpoint = urlparse(cfg["url"])
    if endpoint.scheme != "ws" or endpoint.hostname not in ("127.0.0.1", "::1", "localhost"):
        parser.error("workload execution is restricted to this host")
    if min(cfg.getint("image_workers"), cfg.getint("video_workers"),
           cfg.getint("repeat"), cfg.getfloat("job_deadline_s"),
           cfg.getfloat("run_deadline_s")) <= 0:
        parser.error("workers, repeat and deadline must be positive")
    if min(cfg.getint("max_errors", fallback=0),
           cfg.getint("max_errors_per_model", fallback=0)) < 0:
        parser.error("error limits must be nonnegative")
    root = args.config.resolve().parent
    jobs = [json.loads(line) for line in (root / cfg["set"]).read_text().splitlines()
            if line.strip()]
    match = cfg.get("filter", "")
    jobs = [j for j in jobs if match in j["kind"] or match in j.get("model", "")]
    jobs *= cfg.getint("repeat")
    if not jobs:
        parser.error("test selection contains no jobs")
    run_id = uuid.uuid4().hex
    directory = root / cfg["output_dir"] / run_id
    directory.mkdir(parents=True)
    (directory / "selected_jobs.jsonl").write_text(
        "".join(json.dumps(job, sort_keys=True) + "\n" for job in jobs))
    RESULT_DIR = directory / "results"
    RESULT_DIR.mkdir()
    log_mark = daemon_log.mark(root / cfg["daemon_log"])
    manifest = {"run_id": run_id, "jobs": len(jobs), "config": dict(cfg),
                "log_mark": log_mark.token,
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
    with tempfile.TemporaryDirectory(prefix="fb-testset-") as fixtures:
        FIXTURE_DIR = fixtures
        status_records, host_records = [], []
        results = asyncio.run(run(jobs, cfg, directory / "jobs.jsonl", run_id,
                                  status_records, host_records))
        (directory / "host_capacity.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in host_records))
        with (directory / "status.jsonl").open("w") as stream:
            for record in status_records:
                stream.write(json.dumps(record) + "\n")
    # Read only this run's window, across the log's segments (daemon_log.py). A segment removed inside the window
    # invalidates the evidence instead of silently producing a clean count; so does an empty window: every accepted
    # daemon job emits lifecycle and RTT telemetry, and a daemon logging elsewhere used to produce an empty window
    # that appeared valid and reported zero tripwires and zero streaming.
    try:
        log = daemon_log.read_since(log_mark)
        valid_log = bool(log)
    except daemon_log.WindowLost as lost:
        print(f"daemon log window lost: {lost}", file=sys.stderr)
        log, valid_log = "", False
    (directory / "daemon.log").write_text(log)
    tripwires = [line for line in log.splitlines() if TRIPWIRE.search(line)]
    assertion_failures = []
    if not valid_log:
        assertion_failures.append(
            "daemon log did not append after the captured offset; telemetry window is invalid")
    if cfg.getboolean("assert_status", fallback=False) and not status_records:
        assertion_failures.append("status assertions requested but no status_update was captured")
    if cfg.getboolean("assert_host_capacity", False):
        if not host_records:
            assertion_failures.append("host capacity requested but no snapshots captured")
        borrowed = set()
        expected_limit = cfg.getint("host_domain_limit_bytes", 0)
        for position, record in enumerate(host_records):
            pools = record.get("pools")
            if record.get("error") or not isinstance(pools, list) or not pools:
                assertion_failures.append(f"host snapshot {position}: invalid or failed response")
                continue
            for pool in pools:
                keys = ("domain_limit_bytes", "domain_resident_bytes", "domain_pending_bytes",
                        "resident_bytes", "pending_bytes", "retention_target_bytes")
                if any(not isinstance(pool.get(key), int) or pool[key] < 0 for key in keys):
                    assertion_failures.append(f"host snapshot {position}: missing capacity fields")
                    continue
                limit = pool["domain_limit_bytes"]
                if not limit or pool["domain_resident_bytes"] + pool["domain_pending_bytes"] > limit:
                    assertion_failures.append(f"host snapshot {position}: physical host capacity exceeded")
                if expected_limit and limit != expected_limit:
                    assertion_failures.append(f"host snapshot {position}: unexpected domain limit {limit}")
                if pool["resident_bytes"] + pool["pending_bytes"] > pool["retention_target_bytes"]:
                    borrowed.add(str(pool.get("id")))
        required = {value.strip() for value in cfg.get("host_borrow_pools", "").split(",") if value.strip()}
        if not required.issubset(borrowed):
            assertion_failures.append(f"host retention borrowing not observed for {sorted(required - borrowed)}")
    for position, status in enumerate(status_records):
        advertised = collections.Counter()
        for group in status.get("slots_v2", []) or []:
            caps = tuple(sorted(str(cap) for cap in group.get("caps", [])))
            count = group.get("count", 0)
            if caps and isinstance(count, int) and count >= 0:
                advertised[caps] += count
        # Readiness describes each card's capability UNION. Family limits
        # split its seats into narrower groups; no individual seat must carry
        # that entire union. Match advertised seats to capable physical lanes.
        lanes = []
        for card in status.get("readiness", []) or []:
            caps = frozenset(str(cap) for cap in card.get("caps", []))
            count = card.get("lanes_free", 0)
            if caps and isinstance(count, int) and count >= 0:
                lanes.extend([caps] * count)
        seats = [frozenset(caps) for caps, count in advertised.items() for _ in range(count)]
        assigned = {}
        def match(seat, visited):
            for lane, caps in enumerate(lanes):
                if lane in visited or not seats[seat].issubset(caps):
                    continue
                visited.add(lane)
                if lane not in assigned or match(assigned[lane], visited):
                    assigned[lane] = seat
                    return True
            return False
        if len(seats) != len(lanes) or any(not match(seat, set()) for seat in range(len(seats))):
            assertion_failures.append(
                f"status_update {position}: advertised slot groups cannot map to readiness lanes")
        for cap in {cap for seat in seats for cap in seat}:
            scalar = status.get("slots", {}).get("tag" if cap == "tags" else cap, {})
            # Scalar free also subtracts accepted jobs awaiting placement;
            # grouped openings and readiness describe physical idle seats.
            limit = scalar.get("idle")
            if isinstance(limit, int) and sum(cap in seat for seat in seats) > limit:
                assertion_failures.append(
                    f"status_update {position}: grouped {cap} seats exceed scalar idle capacity")
    successful_ids = {result["job_id"] for result in results
                      if result.get("status") == "ok"}
    kinds_by_id = {result["job_id"]: result.get("kind") for result in results}
    # A non-empty window can still belong to an unrelated process. Each
    # successful daemon job must identify itself in its own telemetry window.
    for job_id in sorted(successful_ids):
        if not job_mention(job_id).search(log):
            assertion_failures.append(
                f"{job_id}: absent from daemon telemetry window")
    for job, result in zip(jobs, results):
        if result.get("status") != "ok":
            continue
        case = job.get("_case", result["job_id"])
        terminal = [event for event in result.get("events", [])
                    if event.get("new_state") == "done"]
        if len(terminal) != 1:
            assertion_failures.append(
                f"{case}: expected exactly one terminal done event, observed {len(terminal)}")
            terminal_event = {}
        else:
            terminal_event = terminal[0]
            waited_ms = terminal_event.get("waited_ms")
            served_ms = terminal_event.get("served_ms")
            if (not isinstance(waited_ms, (int, float)) or not math.isfinite(waited_ms)
                    or waited_ms < 0 or not isinstance(served_ms, (int, float))
                    or not math.isfinite(served_ms) or served_ms < 0):
                assertion_failures.append(
                    f"{case}: terminal timing is absent, non-finite, or negative")
        # Warmups must still prove correctness, placement, reservations and
        # streaming policy. They are exempt only from performance ceilings.
        if not job.get("_warmup") and "_max_wall_s" in job:
            started_ns, received_ns = result.get("request_started_ns"), result.get("result_received_ns")
            if (not isinstance(started_ns, int) or not isinstance(received_ns, int)
                    or received_ns < started_ns):
                assertion_failures.append(f"{case}: missing client request/result timing for wall ceiling")
            else:
                elapsed_s = (received_ns - started_ns) / 1e9
                if elapsed_s > float(job["_max_wall_s"]):
                    assertion_failures.append(
                        f"{case}: request/result wall {elapsed_s:.3f}s exceeds {job['_max_wall_s']}s")
        if not job.get("_warmup") and "_max_exec_s" in job:
            exec_s = terminal_event.get("served_ms", float("inf")) / 1000.0
            if exec_s > float(job["_max_exec_s"]):
                assertion_failures.append(
                    f"{case}: execution {exec_s:.3f}s exceeds {job['_max_exec_s']}s")
        gpu_names = {str(event.get("gpu_name")) for event in result.get("events", [])
                     if event.get("gpu_name") not in (None, "")}
        gpu_uuids = {str(event.get("gpu_uuid")) for event in result.get("events", [])
                     if event.get("gpu_uuid") not in (None, "", "CPU")}
        if job.get("_required_gpu_name") and job["_required_gpu_name"] not in gpu_names:
            assertion_failures.append(
                f"{case}: required GPU {job['_required_gpu_name']} absent; observed {sorted(gpu_names)}")
        if job.get("_required_gpu_name"):
            unexpected = gpu_names - {job["_required_gpu_name"], "CPU"}
            if unexpected:
                assertion_failures.append(
                    f"{case}: stages escaped required GPU onto {sorted(unexpected)}")
        if job.get("_forbidden_gpu_name") and job["_forbidden_gpu_name"] in gpu_names:
            assertion_failures.append(
                f"{case}: forbidden GPU {job['_forbidden_gpu_name']} executed a stage")
        if job.get("_required_gpu_uuid") and job["_required_gpu_uuid"] not in gpu_uuids:
            assertion_failures.append(
                f"{case}: required GPU UUID {job['_required_gpu_uuid']} absent; "
                f"observed {sorted(gpu_uuids)}")
        if job.get("_required_gpu_uuid"):
            unexpected = gpu_uuids - {job["_required_gpu_uuid"]}
            if unexpected:
                assertion_failures.append(
                    f"{case}: stages escaped required GPU UUID onto {sorted(unexpected)}")
        if job.get("_forbidden_gpu_uuid") and job["_forbidden_gpu_uuid"] in gpu_uuids:
            assertion_failures.append(
                f"{case}: forbidden GPU UUID {job['_forbidden_gpu_uuid']} executed a stage")
        gpu_events = [event for event in result.get("events", [])
                      if event.get("gpu_index", -1) >= 0]
        if gpu_events and any(not event.get("gpu_uuid") for event in gpu_events):
            assertion_failures.append(f"{case}: GPU stage event omitted stable GPU UUID")
        if cfg.getboolean("assert_host_block_sources", False):
            source_rows = re.findall(r"\[host-block-source\] job=" + re.escape(result["job_id"])
                + r" attempt=(\d+) family=sdxl represented_bytes=(\d+) funded_bytes=(\d+) slots=(\d+) host_limit_bytes=(\d+)", log)
            if not source_rows:
                assertion_failures.append(f"{case}: no bounded host source publication")
            for attempt, represented, funded, slots, limit in source_rows:
                represented, funded, slots, limit = map(int, (represented, funded, slots, limit))
                if represented <= limit or not 0 < funded <= limit or slots < 1:
                    assertion_failures.append(f"{case}: invalid bounded source funding or model fits whole domain")
                expected_slots = cfg.getint("host_block_slots", 0)
                if expected_slots and slots != expected_slots:
                    assertion_failures.append(f"{case}: expected {expected_slots} host slots, observed {slots}")
        if job.get("_forbid_log_regex"):
            pattern = re.compile(str(job["_forbid_log_regex"]), re.IGNORECASE)
            mention = job_mention(result["job_id"])
            matching = [line for line in log.splitlines()
                        if mention.search(line) and pattern.search(line)]
            if matching:
                assertion_failures.append(f"{case}: forbidden log pattern matched {len(matching)} lines")
    # weights-done: a video job's weighted work is over and only its encode is held on the card (it holds no lane
    # or slot; 0911b15e, c92bd84b): from then on the next job may start beside it, so it no longer counts toward
    # the video/image exclusion, but its release is still owed.
    reservation_re = re.compile(
        r"\[job-reservation\] action=(acquire|release|weights-done) job=(\S+) attempt=(\d+) family=(\S+) "
        r"cuda=(\d+)")
    if cfg.getboolean("assert_reservations", fallback=False):
        own_prefix = run_job_prefix(run_id)
        active = collections.defaultdict(dict)
        acquisitions = collections.Counter()
        releases = collections.Counter()
        seen = 0
        peak_sdxl = collections.Counter()
        for line in log.splitlines():
            match = reservation_re.search(line)
            if not match:
                continue
            action, job_id, attempt_id, family, cuda = match.groups()
            key = (job_id, attempt_id)
            # (the burrow serves real jobs beside the run: one whose acquire came before the window opened is seen
            # here only by its later lines, which judge nothing, and is not held, so a run job beside it in the
            # window's first moments is not judged against it -- the log holds no acquire to judge by; the run's
            # own jobs are judged in full, a real job's own lines judge nothing of the run)
            own = job_id.startswith(own_prefix)
            if (action != "acquire" and key not in active[cuda] and not own):
                continue
            if action == "weights-done":
                if active[cuda].get(key) != family:
                    if own:
                        assertion_failures.append(
                            f"weights-done without a held {family} reservation for {job_id}@{attempt_id} on cuda:{cuda}")
                    elif key in active[cuda] and not active[cuda][key].startswith("encode:"):
                        # (a real job's weighted work is over whatever family its line names: it leaves the exclusion)
                        active[cuda][key] = "encode:" + active[cuda][key]
                else:
                    active[cuda][key] = "encode:" + family
                continue
            if action == "acquire":
                # (the run's own telemetry: a real job beside the run must not stand in for it)
                if own:
                    seen += 1
                acquisitions[job_id] += 1
                held = active[cuda]
                # (the run is judged, not the burrow's other traffic: an overlap counts when the run's own job is
                #  on either side of it -- a real job acquired beside a run job, or a run job beside a real job
                #  still held, is the burrow breaking the exclusion and fails the run whichever came first; two
                #  real jobs beside each other are not this run's finding)
                judged = {held_key: value for held_key, value in held.items()
                          if own or held_key[0].startswith(own_prefix)}
                if key in held and own:
                    assertion_failures.append(
                        f"duplicate reservation acquire for {job_id}@{attempt_id} "
                        f"on cuda:{cuda}: held {held[key]}, acquired {family}")
                videos = {"h3", "ltx"}
                images = {"sdxl", "sd15", "zimage", "flux2", "anima"}
                if family in videos and any(value in videos for value in judged.values()):
                    assertion_failures.append(
                        f"cuda:{cuda}: overlapping video reservations at {job_id}")
                if ((family in videos and any(value in images for value in judged.values()))
                        or (family in images and any(value in videos for value in judged.values()))):
                    assertion_failures.append(
                        f"cuda:{cuda}: overlapping video/image reservations at {job_id}")
                if (cfg.getboolean("assert_image_family_exclusion", False)
                        and family in images
                        and any(value in images and value != family for value in judged.values())):
                    assertion_failures.append(
                        f"cuda:{cuda}: overlapping image families at {job_id}")
                held[key] = family
                # (the run's own concurrency: a real SDXL job beside it must not meet the floor for it)
                peak_sdxl[cuda] = max(peak_sdxl[cuda],
                                      sum(value == "sdxl" and held_job.startswith(own_prefix)
                                          for (held_job, _), value in held.items()))
            else:
                releases[job_id] += 1
                prior = active[cuda].get(key)
                if prior is not None and prior.startswith("encode:"):
                    prior = prior[len("encode:"):]
                if prior is None:
                    assertion_failures.append(
                        f"reservation release without acquire for {job_id}@{attempt_id} on cuda:{cuda}")
                elif prior != family and own:
                    assertion_failures.append(
                        f"reservation release mismatch for {job_id}@{attempt_id}: "
                        f"held cuda:{cuda}/{prior}, released cuda:{cuda}/{family}")
                # (a release ends the hold whatever it names: a mismatch is recorded above, and a held entry left
                #  behind would be judged against every later run job on the card)
                active[cuda].pop(key, None)
        if not seen:
            assertion_failures.append("reservation assertions requested but no telemetry was emitted")
        # (the run's own jobs have all finished, so each owes its release inside the window; a real job served
        #  beside the run may still be running when the window closes, and stays in `active` only so the
        #  exclusions above judge the run's jobs against it)
        leaked_rows = [
            (job, attempt, family, cuda)
            for cuda, held in active.items()
            for (job, attempt), family in held.items()
            if job.startswith(own_prefix)
        ]
        if leaked_rows:
            leaked = ", ".join(
                f"{job}@{attempt}={family}/cuda:{cuda}"
                for job, attempt, family, cuda in sorted(leaked_rows))
            assertion_failures.append("unreleased job reservations at end of run: " + leaked)
        for job_id in sorted(successful_ids):
            # (a tag job runs on its card's seated tagger, whose standing reservation is the seat's own: the
            # dispatcher runs a tagger only where a GPU section pins it, so no tag job takes a job reservation)
            if acquisitions[job_id] == 0 and kinds_by_id.get(job_id) != "tag":
                assertion_failures.append(
                    f"{job_id}: successful GPU job emitted no reservation acquire")
            if acquisitions[job_id] != releases[job_id]:
                assertion_failures.append(
                    f"{job_id}: reservation acquire/release count differs "
                    f"({acquisitions[job_id]}/{releases[job_id]})")
        minimum = cfg.getint("min_sdxl_concurrency", fallback=0)
        if minimum and max(peak_sdxl.values(), default=0) < minimum:
            assertion_failures.append(
                f"peak SDXL reservation concurrency {max(peak_sdxl.values(), default=0)} is below {minimum}")
    for setting, denoise_only in (("min_sdxl_stage_concurrency", False),
                                  ("min_sdxl_denoise_concurrency", True)):
        minimum_stage = cfg.getint(setting, fallback=0)
        if not minimum_stage:
            continue
        edges = []
        for job, result in zip(jobs, results):
            if job.get("model") not in sdxl_models:
                continue
            if denoise_only and (job.get("_warmup") or result.get("status") != "ok"):
                continue
            for timing in result.get("stage_timings", []):
                if timing.get("gpu_name") != "5090-1":
                    continue
                if denoise_only and timing.get("stage") not in ("DENOISE_BASE", "DENOISE_HIRES"):
                    continue
                start, end = timing.get("started_at_ms"), timing.get("ended_at_ms")
                if isinstance(start, int) and isinstance(end, int) and end > start:
                    edges.append((start, 1, result["job_id"]))
                    edges.append((end, -1, result["job_id"]))
        active_jobs, peak = collections.Counter(), 0
        for _, delta, job_id in sorted(edges, key=lambda edge: (edge[0], edge[1])):
            if delta > 0:
                active_jobs[job_id] += 1
            else:
                active_jobs[job_id] -= 1
                if active_jobs[job_id] <= 0:
                    active_jobs.pop(job_id, None)
            peak = max(peak, len(active_jobs))
        if peak < minimum_stage:
            cohort = "measured denoise" if denoise_only else "stage"
            assertion_failures.append(
                f"peak simultaneous SDXL {cohort} execution {peak} is below {minimum_stage}")
    minimum_cohort = cfg.getint("min_sdxl_cohort_width", fallback=0)
    if minimum_cohort:
        cohort_rows = re.findall(
            r"\[sdxl-cohort\] physical_stage=\S+ width=(\d+) cuda=(\d+) pass=(base|hires)",
            log)
        required_passes = {
            value.strip() for value in cfg.get("required_sdxl_cohort_passes", "").split(",")
            if value.strip()
        }
        observed = collections.defaultdict(list)
        for width, cuda, pass_name in cohort_rows:
            observed[pass_name].append((int(width), int(cuda)))
        passes = required_passes or set(observed)
        if not passes:
            assertion_failures.append("SDXL cohort width requested but no cohort execution was logged")
        for pass_name in sorted(passes):
            widest = max((width for width, _ in observed.get(pass_name, [])), default=0)
            if widest < minimum_cohort:
                assertion_failures.append(
                    f"widest SDXL {pass_name} cohort {widest} is below {minimum_cohort}")
    max_sdxl_spi = cfg.getfloat("max_sdxl_seconds_per_image", fallback=0.0)
    performance = {}
    if max_sdxl_spi > 0:
        batch = []
        for job, result in zip(jobs, results):
            if (job.get("model") not in sdxl_models or job.get("_warmup")
                    or result.get("status") != "ok"):
                continue
            start = result.get("request_started_ns")
            end = result.get("result_received_ns")
            if isinstance(start, int) and isinstance(end, int) and end >= start:
                batch.append((start, end))
            else:
                assertion_failures.append(
                    f"{result.get('case')}: missing client request/result timing")
        if not batch:
            assertion_failures.append(
                "SDXL aggregate performance requested but no successful timed jobs were observed")
        else:
            elapsed_s = (max(end for _, end in batch) - min(start for start, _ in batch)) / 1e9
            seconds_per_image = elapsed_s / len(batch)
            performance = {"sdxl_images": len(batch), "sdxl_batch_elapsed_s": elapsed_s,
                           "sdxl_seconds_per_image": seconds_per_image,
                           "sdxl_result_latency_s": [(end - start) / 1e9 for start, end in batch]}
            if seconds_per_image > max_sdxl_spi:
                assertion_failures.append(
                    f"SDXL aggregate {seconds_per_image:.3f}s/image exceeds {max_sdxl_spi}s/image "
                    f"({len(batch)} images in {elapsed_s:.3f}s)")
    counts = collections.Counter(r["status"] if r else "missing" for r in results)
    success = (counts["ok"] == len(jobs) and valid_log and not tripwires
               and not assertion_failures)
    summary = {"passed": success, "expected": len(jobs), "counts": dict(counts),
               "valid_log_window": valid_log, "tripwires": len(tripwires),
               "assertion_failures": assertion_failures, **performance}
    (directory / "summary.json").write_text(json.dumps(summary, indent=2))
    (directory / "tripwires.log").write_text("\n".join(tripwires))
    print(f"[testset] RESULT {json.dumps(summary)}; evidence={directory}", flush=True)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
