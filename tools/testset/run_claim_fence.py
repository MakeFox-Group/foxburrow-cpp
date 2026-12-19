#!/usr/bin/env python3
"""Plan 5.5 engine tests T1-T5 against the local real daemon: the claim fence, typed cancel outcomes,
detached claims and the claim deadline.

Each test proves one point with real SDXL claims (a WebSocket client, not a simulated engine). The sessions
use their own namespace (X-Foxburrow-Namespace: fencetest) and declare durable delivery (result_rest_v1), so
their attempts are listed only to themselves and no bot sees them. Exits non-zero on the first failed test.

    python3 tools/testset/run_claim_fence.py [--url ws://127.0.0.1:15888/api/v1/ws] [--only T1,T2]
"""
import argparse
import asyncio
import hashlib
import json
import random
import sys
import time
import uuid
from urllib.request import urlopen

import websockets

import daemon_log   # the engine log across its segments (this directory)

NAMESPACE = "fencetest"
JOB = {"model": "novaFurryXL_V160", "prompt": "a red fox sitting in snow, detailed fur", "negative": "blurry",
       "width": 832, "height": 1216, "steps": 12, "cfg": 6, "sampler": "euler_a", "scheduler": "normal",
       "seed": 5505}
GEN = 1_900_000_000   # (above any real bot gen, and its own: nothing of a bot's is near it)
# Every check reads what the daemon wrote since this script started, across the log's segments (daemon_log.py):
# the mark is taken in main and advanced at each read, the text read so far kept.
LOG = {"mark": None, "text": ""}


def log_lines(needle, *also):
    """The daemon log's lines since the start holding every one of the words. A window that is not whole fails
    the check (AssertionError, as every other check)."""
    try:
        text, LOG["mark"] = daemon_log.advance(LOG["mark"])
    except daemon_log.WindowLost as lost:
        raise AssertionError(f"the daemon log's window is not whole: {lost}")
    LOG["text"] += text
    return [line for line in LOG["text"].splitlines() if needle in line and all(a in line for a in also)]


def job_state(job_id):
    with urlopen("http://127.0.0.1:15888/api/v1/jobs", timeout=10) as response:
        for job in json.loads(response.read()):
            if str(job.get("job_id")) == job_id:
                return job.get("state")
    return None


class Session:
    def __init__(self, ws, name):
        self.ws, self.name, self.frames = ws, name, []

    async def send(self, frame):
        await self.ws.send(json.dumps(frame))

    def forget(self):
        """Frames read so far and not taken are dropped (a later wait sees only what comes after)."""
        self.frames.clear()

    async def until(self, predicate, timeout=120):
        """The next frame the predicate takes (frames read on the way are kept)."""
        for frame in self.frames:
            if predicate(frame):
                self.frames.remove(frame)
                return frame
        deadline = time.monotonic() + timeout
        while True:
            raw = await asyncio.wait_for(self.ws.recv(), max(0.001, deadline - time.monotonic()))
            if isinstance(raw, bytes):
                continue
            frame = json.loads(raw)
            if predicate(frame):
                return frame
            self.frames.append(frame)


async def connect(url, name):
    ws = await websockets.connect(url, max_size=512 * 1024 * 1024, close_timeout=2,
                                  additional_headers={"X-Foxburrow-Namespace": NAMESPACE})
    session = Session(ws, name)
    await session.send({"type": "hello", "client": "claim-fence-test", "features": ["result_rest_v1"]})
    return session


def claim(job_id, seq, req=None, **extra):
    frame = {"type": "claim", "req_id": req or f"{job_id}-{seq}", "job_id": job_id, "kind": "generate",
             "params": dict(JOB), "attempt_epoch": {"gen": GEN, "seq": seq}, "payload_bytes": 0}
    frame.update(extra)
    return frame


def cancel(job_id, seq):
    return {"type": "cancel", "job_id": job_id, "attempt_epoch": {"gen": GEN, "seq": seq}}


def is_reply(req):
    return lambda f: f.get("req_id") == req and f.get("type") in ("claim_ok", "claim_error")


def is_cancel_ack(job_id, seq):
    return lambda f: (f.get("type") == "ack" and f.get("of") == "cancel" and f.get("job_id") == job_id
                      and f.get("attempt_epoch", {}).get("seq") == seq)


def is_end(job_id):
    return lambda f: str(f.get("job_id", "")) == job_id and (
        f.get("type") == "result_ready" or (f.get("type") == "job_event" and f.get("new_state") in ("failed", "cancelled")))


def epoch_of(frame):
    if "attempt_epoch" in frame:
        return frame["attempt_epoch"].get("gen"), frame["attempt_epoch"].get("seq")
    return frame.get("epoch_gen"), frame.get("epoch_seq")


def check(cond, what):
    if not cond:
        raise AssertionError(what)
    print(f"    ok: {what}")


async def claim_accepted(session, frame, timeout=120):
    """Sends the claim until it is accepted (a readiness refusal can come first); the accept."""
    deadline = time.monotonic() + timeout
    while True:
        await session.send(frame)
        reply = await session.until(is_reply(frame["req_id"]), timeout)
        if reply["type"] == "claim_ok":
            return reply
        if reply.get("code") not in ("cold_model", "wont_fit", "host_full", "model_not_ready") or time.monotonic() > deadline:
            raise AssertionError(f"claim {frame['job_id']} refused: {reply}")
        await asyncio.sleep(max(0.2, reply.get("retry_after_ms", 1000) / 1000))
        frame = dict(frame, req_id=frame["req_id"] + "r")


async def t1(url, run):
    """A cancel naming an older attempt never touches the current one."""
    j = f"fence-{run}-t1"
    a, b = await connect(url, "A"), await connect(url, "B")
    await claim_accepted(a, claim(j, 1))
    ok = await claim_accepted(b, claim(j, 2))
    check(ok["attempt_epoch"]["seq"] == 2, "session B took the job up at attempt 2")
    check(bool(log_lines("[reclaim] job " + j, "while it runs here")), "the daemon took the running job up (log)")
    await a.send(cancel(j, 1))
    ack = await a.until(is_cancel_ack(j, 1))
    check(ack.get("outcome") == "superseded" and ack.get("ok") is False, f"cancel of attempt 1: {ack.get('outcome')}")
    check(job_state(j) in ("queued", "assigned", "running"), f"the job runs on after it ({job_state(j)})")
    end = await b.until(is_end(j), 180)
    check(end.get("type") == "result_ready" and epoch_of(end) == (GEN, 2), f"B got the result of attempt 2: {epoch_of(end)}")
    await b.send(cancel(j, 2))   # (its kept result released)
    await b.until(is_cancel_ack(j, 2))

    j2 = f"fence-{run}-t1b"
    await claim_accepted(a, claim(j2, 1))
    await claim_accepted(b, claim(j2, 2))
    await a.send(cancel(j2, 2))
    ack = await a.until(is_cancel_ack(j2, 2))
    check(ack.get("outcome") in ("cancelled", "released"), f"A's cancel naming attempt 2 reached it: {ack.get('outcome')}")
    if ack.get("outcome") == "cancelled":
        end = await b.until(is_end(j2), 120)
        check(end.get("type") == "job_event" and end.get("new_state") == "cancelled", "the job ended cancelled")
    await a.ws.close()
    await b.ws.close()


async def t2(url, run):
    """A cancel before any claim raises the floor; the claim at it is refused, the next runs."""
    j = f"fence-{run}-t2"
    a = await connect(url, "A")
    await a.send(cancel(j, 5))
    ack = await a.until(is_cancel_ack(j, 5))
    check(ack.get("outcome") == "fenced", f"cancel of a job never claimed: {ack.get('outcome')}")
    await a.send(claim(j, 5))
    reply = await a.until(is_reply(f"{j}-5"))
    check(reply.get("code") == "superseded", f"claim at the fenced attempt: {reply.get('code') or reply['type']}")
    await claim_accepted(a, claim(j, 6))
    end = await a.until(is_end(j), 180)
    check(end.get("type") == "result_ready" and epoch_of(end) == (GEN, 6), "attempt 6 ran to its result")
    await a.send(cancel(j, 6))
    await a.until(is_cancel_ack(j, 6))
    await a.ws.close()


async def t3(url, run):
    """Claim and cancel back to back on one session (detached claims): every pair ends one of two ways."""
    a = await connect(url, "A")
    jobs = [f"fence-{run}-t3-{i}" for i in range(20)]
    for j in jobs:
        await a.send(claim(j, 1))
        await a.send(cancel(j, 1))
    pairs = {}
    for j in jobs:
        reply = await a.until(is_reply(f"{j}-1"))
        ack = await a.until(is_cancel_ack(j, 1))
        pairs[j] = (reply.get("code") or reply["type"], ack.get("outcome"))
    # (a claim refused for readiness fences nothing, and its cancel then raises the floor: fenced as well)
    allowed = {("superseded", "fenced"), ("claim_ok", "cancelled"), ("claim_ok", "released")}
    readiness = {"cold_model", "wont_fit", "host_full", "model_not_ready"}
    odd = {j: p for j, p in pairs.items() if p not in allowed and not (p[0] in readiness and p[1] == "fenced")}
    seen = sorted(set(pairs.values()))
    check(not odd, f"every pair is superseded+fenced or claim_ok+cancelled: {seen}{' ODD ' + str(odd) if odd else ''}")
    await asyncio.sleep(5)
    with urlopen("http://127.0.0.1:15888/api/v1/jobs", timeout=10) as response:
        listed = json.loads(response.read())
    live = [x.get("job_id") for x in listed
            if str(x.get("job_id") or "").startswith(f"fence-{run}-t3-")
            and x.get("state") not in ("done", "failed", "cancelled")]
    check(not live, f"none of them live afterwards ({len(live)} live)")
    ran = [j for j in jobs if log_lines("job " + j, "step")]
    print(f"    (claims accepted then cancelled: {sum(1 for p in pairs.values() if p[0] == 'claim_ok')}; "
          f"jobs with a step line in the log: {len(ran)})")
    await a.ws.close()


async def t4(url, run):
    """A finished attempt's kept result is released by its cancel; the next attempt runs afresh."""
    j = f"fence-{run}-t4"
    a = await connect(url, "A")
    await claim_accepted(a, claim(j, 7))
    end = await a.until(is_end(j), 180)
    check(end.get("type") == "result_ready", "attempt 7 finished, its result kept (not collected)")
    await a.send(cancel(j, 7))
    ack = await a.until(is_cancel_ack(j, 7))
    check(ack.get("outcome") == "released", f"cancel of the finished attempt: {ack.get('outcome')}")
    a.forget()
    await claim_accepted(a, claim(j, 8))
    progress = await a.until(lambda f: str(f.get("job_id", "")) == j and f.get("type") == "job_event"
                             and f.get("new_state") in ("running", "assigned"), 120)
    check(progress.get("new_state") in ("running", "assigned"), "attempt 8 runs afresh (a new run's job events)")
    end = await a.until(is_end(j), 180)
    check(end.get("type") == "result_ready" and epoch_of(end) == (GEN, 8), "attempt 8 delivered")
    check(not log_lines("[reclaim] job " + j, "re-delivering"), "no kept result was re-delivered (log)")
    await a.send(cancel(j, 8))
    await a.until(is_cancel_ack(j, 8))
    await a.ws.close()


async def t5(url, run):
    """A claim that reaches its deadline before it is handled is refused `expired`, nothing submitted."""
    j = f"fence-{run}-t5"
    a = await connect(url, "A")
    # (the same bytes every run: one stored picture, not one more per run)
    picture = random.Random(5505).randbytes(40 * 1024 * 1024)
    await a.send({"type": "train_picture", "req_id": f"{j}-pic", "sha256": hashlib.sha256(picture).hexdigest(),
                  "payload_bytes": len(picture)})
    await a.ws.send(picture)
    await a.send(claim(j, 1, reply_within_ms=1))
    reply = await a.until(is_reply(f"{j}-1"))
    check(reply.get("code") == "expired", f"the claim answered {reply.get('code') or reply['type']}")
    check(reply.get("queued_ms", 0) >= 1, f"it waited {reply.get('queued_ms')} ms behind the picture")
    check(bool(log_lines("[claim] expired job=" + j)), "the daemon logged it expired")
    with urlopen("http://127.0.0.1:15888/api/v1/jobs", timeout=10) as response:
        listed = json.loads(response.read())
    check(not any(str(x.get("job_id")) == j for x in listed), "no job was submitted")
    await a.ws.close()


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="ws://127.0.0.1:15888/api/v1/ws")
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    run = uuid.uuid4().hex[:10]
    tests = [("T1", t1), ("T2", t2), ("T3", t3), ("T4", t4), ("T5", t5)]
    wanted = {t.strip() for t in args.only.split(",") if t.strip()}
    for name, test in tests:
        if wanted and name not in wanted:
            continue
        print(f"{name}: {test.__doc__}")
        started = time.monotonic()
        await test(args.url, run)
        print(f"{name} PASSED in {time.monotonic() - started:.1f} s")


if __name__ == "__main__":
    LOG["mark"] = daemon_log.mark()
    try:
        asyncio.run(main())
    except AssertionError as failed:
        print(f"FAILED: {failed}")
        sys.exit(1)
