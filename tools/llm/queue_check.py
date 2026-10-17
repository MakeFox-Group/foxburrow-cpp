"""Requests past what the card takes at once wait their turn (Engine::submit_or_wait):
- more requests than slots, all answered;
- requests that leave max_tokens out (each holds the rest of the context in KV), more than the KV holds,
  all answered, some after waiting;
- `"queue": false` while the card is full: refused at once (503);
- a client that leaves while waiting leaves the queue.
The card's load is read from the models list (running, slots, waiting). The key comes from the INI's
[llm] api_key and is never printed.

    queue_check.py <base url> <ini>"""
import configparser
import json
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

base, ini = sys.argv[1], sys.argv[2]
cfg = configparser.ConfigParser(strict=False, interpolation=None)
cfg.read(ini)
key, model = cfg["llm"]["api_key"], cfg["llm"]["name"]
failures = 0


def check(ok, what):
    global failures
    print(("ok   " if ok else "FAIL ") + what, flush=True)
    failures += 0 if ok else 1


def body(content, max_tokens=None, queue=None, stream=False, endless=False):
    b = {"model": model, "messages": [{"role": "user", "content": content}], "temperature": 0}
    if max_tokens is not None:
        b["max_tokens"] = max_tokens
    if queue is not None:
        b["queue"] = queue
    if stream:
        b["stream"] = True
    if endless:   # (a reply that cannot end for minutes: 5,000 numbers at least)
        b["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "numbers", "schema": {"type": "array", "items": {"type": "integer"}, "minItems": 5000}}}
    return json.dumps(b).encode()


def post(b, timeout=900):
    req = urllib.request.Request(base + "/api/v1/llm/chat/completions", data=b,
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def load():
    req = urllib.request.Request(base + "/api/v1/llm/models", headers={"Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=30) as r:
        m = json.load(r)["data"][0]
    return m["running"], m["slots"], m["waiting"]


def batch(n, make, peak):
    """n requests at once; the most waiting seen while they run goes in peak[0]."""
    results = [None] * n

    def one(i):
        results[i] = post(make(i))

    threads = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        peak[0] = max(peak[0], load()[2])
        time.sleep(0.2)
    return results


running, slots, waiting = load()
check(waiting == 0, f"idle: {running} running of {slots} slots, {waiting} waiting")

# More requests than slots.
peak = [0]
n = slots + 8
res = batch(n, lambda i: body(f"Request {i}: count from 1 to 20.", max_tokens=64), peak)
check(all(s == 200 for s, _ in res), f"{n} requests on {slots} slots all answered (statuses {sorted(set(s for s, _ in res))})")
check(peak[0] > 0, f"some waited their turn (most waiting at once: {peak[0]})")

# Without max_tokens a request may grow to the rest of the context, but holds only what its reply uses: twelve
# short ones run at once (holding the rest of the context each, five did on the 3090 Ti).
peak = [0]
res = batch(12, lambda i: body(f"Request {i}: say hello in one word."), peak)
check(all(s == 200 for s, _ in res), f"12 requests without max_tokens all answered (statuses {sorted(set(s for s, _ in res))})")
check(peak[0] == 0, f"all 12 ran at once (most waiting at once: {peak[0]})")

# While the card is full: queue false is refused at once; a client that leaves while waiting leaves the queue.
# The fillers cannot end for minutes (their grammar wants 5,000 numbers: none ends inside the windows below)
# and are streamed on sockets this script closes at the end: their leaving ends them.
u = urllib.parse.urlparse(base)


def open_raw(b):
    s = socket.create_connection((u.hostname, u.port or 80))
    s.sendall((f"POST /api/v1/llm/chat/completions HTTP/1.1\r\nHost: {u.hostname}\r\nAuthorization: Bearer {key}\r\n"
               f"Content-Type: application/json\r\nContent-Length: {len(b)}\r\n\r\n").encode() + b)
    return s


fillers = [open_raw(body(f"Filler {i}: list the numbers from 1 to 5000 as a JSON array.", stream=True, endless=True))
           for i in range(slots + 4)]
deadline = time.time() + 60
while load()[2] == 0 and time.time() < deadline:
    time.sleep(0.2)
full_waiting = load()[2]
check(full_waiting > 0, f"card full ({full_waiting} waiting)")
t0 = time.time()
status, payload = post(body("Refuse me.", queue=False), timeout=60)
check(status == 503 and time.time() - t0 < 5, f"queue false while full: {status} in {time.time() - t0:.2f} s")

streamed = open_raw(body("I stream while waiting.", stream=True))
streamed.settimeout(3)
got = b""
try:
    while True:
        part = streamed.recv(65536)
        if not part:
            break
        got += part
except socket.timeout:
    pass
streamed.close()
check(got.startswith(b"HTTP/1.1 200") and b"data:" not in got,
      "a streamed request waiting its turn: headers, no chunk before its admission")

leaver = open_raw(body("I will leave while waiting."))
time.sleep(2)
before = load()[2]
leaver.close()
time.sleep(3)   # the server looks for a waiting request's client every second
after = load()[2]
check(after == before - 1, f"a client that left while waiting left the queue ({before} waiting before it left, {after} after)")
for s in fillers:
    s.close()
deadline = time.time() + 60
while load()[:3:2] != (0, 0) and time.time() < deadline:
    time.sleep(0.5)
check(load()[:3:2] == (0, 0), "the fillers' leaving ended them: nothing running or waiting")

# Replies that grow past the pool: each reserves its prompt and a part of its reply, grown as it goes; when the
# pool cannot fund an older one's growth the newest is parked and resumes from the prefix cache. Held by their
# grammar to max_tokens, together they need more pages than the pool has (on the 3090 Ti: 24 x 404 against
# about 7,860): all finish whole.
peak = [0]
n, length = 24, 5000
res = batch(n, lambda i: body(f"Long {i}: list the numbers from 1 to 5000 as a JSON array.", max_tokens=length,
                              endless=True), peak)
done = [json.loads(p) for s, p in res if s == 200]
whole = [d for d in done if d["usage"]["completion_tokens"] == length and d["choices"][0]["finish_reason"] == "length"]
check(len(whole) == n, f"{n} replies of {length} tokens past the pool all finished whole ({len(whole)} of {n})")


def counts_on(text):
    """The reply is the start of [1, 2, 3, ...]: no number lost or repeated where a parked reply resumed.
    Where one breaks, its text there is printed."""
    items = [x.strip() for x in text.strip().lstrip("[").split(",")][:-1]   # (the last may be cut off)
    for k, x in enumerate(items):
        if x != str(k + 1):
            at = text.find(", " + x + ",") if k else 0
            print(f"     breaks at item {k} ({x!r} for {k + 1}): {text[max(0, at - 60):at + 60]!r}", flush=True)
            return False
    return len(items) > 100


counted = [d for d in whole if counts_on(d["choices"][0]["message"]["content"])]
check(len(counted) == len(whole), f"every one counts on without a gap or repeat ({len(counted)} of {len(whole)})")
check(peak[0] > 0, f"some waited or were parked meanwhile (most waiting at once: {peak[0]})")
check(load()[:3:2] == (0, 0), "nothing running or waiting after them")

print("\nall ok" if failures == 0 else f"\n{failures} FAILED")
sys.exit(1 if failures else 0)
